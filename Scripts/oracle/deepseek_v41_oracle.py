#!/usr/bin/env python3
"""Tiny PyTorch-to-Metal golden oracle for DeepSeek-V4.1-Flash-1214.
Imports the official `inference/{model,engram,vision,image_processor}.py` with pure-PyTorch
CPU FP32 shims for CUDA `kernel.py`, packs to QWP1 (`hq8_g32`) + `dspark.qwp` + Engram,
reloads exact dequantized QWP1 weights back into PyTorch to isolate Metal runtime parity
from quantization error, and writes layer-by-layer + DSpark + Vision goldens to `oracle.json`.
"""
from __future__ import annotations

import argparse, importlib.util, json, math, sys, types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "Scripts" / "quantize"))

from deepseek_v41_adapter import (  # noqa: E402
    build_compressed_token_map_from_tokenizer,
    quantize_deepseek_v41_model,
)
from hq_blocks import dequant_hq_blocks  # noqa: E402
from verify import read_header  # noqa: E402

DEFAULT_SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214"
    / "snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522"
)


def _install_cpu_kernel_shim(simulate_act_quant: bool = False) -> None:
    """Register pure-PyTorch CPU FP32 shims matching `inference/kernel.py`."""
    mod = types.ModuleType("kernel")

    def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
        if inplace:
            return x
        s = x.new_ones(*x.shape[:-1], x.size(-1) // block_size, dtype=torch.float32)
        return x, s

    def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
        if inplace:
            return x
        s = x.new_ones(*x.shape[:-1], x.size(-1) // block_size, dtype=torch.float32)
        return x, s

    def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
        return F.linear(a.float(), b.float()).to(a.dtype)

    def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
        return F.linear(a.float(), b.float()).to(a.dtype)

    def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
        # q: [B, M, H, D], kv: [B, N, D], attn_sink: [H], topk_idxs: [B, M, K]
        b, m, h, d = q.shape
        out = torch.zeros_like(q, dtype=torch.float32)
        qf, kvf, sinkf = q.float(), kv.float(), attn_sink.float()
        for bi in range(b):
            for mi in range(m):
                idxs = topk_idxs[bi, mi]
                valid = idxs >= 0
                safe_idxs = idxs.clamp_min(0).long()
                k_sel = kvf[bi, safe_idxs]  # [K, D]
                scores = torch.matmul(qf[bi, mi], k_sel.t()) * softmax_scale  # [H, K]
                scores = scores.masked_fill(~valid.unsqueeze(0), -float("inf"))
                mx = scores.amax(dim=-1, keepdim=True)
                mx = torch.where(torch.isfinite(mx), mx, torch.full_like(mx, -1e30))
                ex = torch.exp(scores - mx)
                ex = ex.masked_fill(~valid.unsqueeze(0), 0.0)
                denom = ex.sum(dim=-1, keepdim=True) + torch.exp(sinkf.unsqueeze(-1) - mx)
                probs = ex / denom
                out[bi, mi] = torch.matmul(probs, k_sel)
        return out.to(q.dtype)

    def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
        b, s, _ = mixes.shape
        mf = mixes.float()
        sc = hc_scale.float()
        bs = hc_base.float()
        pre = torch.sigmoid(mf[..., :hc_mult] * sc[0] + bs[:hc_mult]) + eps
        post = 2.0 * torch.sigmoid(mf[..., hc_mult:2 * hc_mult] * sc[1] + bs[hc_mult:2 * hc_mult])
        comb = (mf[..., 2 * hc_mult:] * sc[2] + bs[2 * hc_mult:]).unflatten(-1, (hc_mult, hc_mult))
        comb = comb.softmax(dim=-1) + eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
        for _ in range(sinkhorn_iters - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
        return pre, post, comb

    mod.act_quant = act_quant
    mod.fp4_act_quant = fp4_act_quant
    mod.fp8_gemm = fp8_gemm
    mod.fp4_gemm = fp4_gemm
    mod.sparse_attn = sparse_attn
    mod.hc_split_sinkhorn = hc_split_sinkhorn
    sys.modules["kernel"] = mod


def _load_snapshot_modules(snapshot_dir: Path):
    inf_dir = snapshot_dir / "inference"
    if str(inf_dir) not in sys.path:
        sys.path.insert(0, str(inf_dir))
    _install_cpu_kernel_shim()
    import engram as ds_engram
    import image_processor as ds_img
    import model as ds_model
    import vision as ds_vision
    return ds_model, ds_engram, ds_vision, ds_img


def _write_tiny_tokenizer(dst: Path, vocab_size: int) -> int:
    from tokenizers import Tokenizer, models, pre_tokenizers
    vocab = {
        "<｜begin▁of▁sentence｜>": 0,
        "<｜end▁of▁sentence｜>": 1,
        "<｜▁pad▁｜>": 2,
        "<｜deepseek_image｜>": vocab_size - 1,
    }
    for i in range(3, vocab_size - 1):
        vocab[f"Tok_{i}" if i % 2 == 0 else f" tok_{i - 1}"] = i
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<｜▁pad▁｜>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(dst / "tokenizer.json"))
    (dst / "tokenizer_config.json").write_text(json.dumps({
        "bos_token": "<｜begin▁of▁sentence｜>", "eos_token": "<｜end▁of▁sentence｜>",
    }))
    _, csz = build_compressed_token_map_from_tokenizer(dst)
    return csz


def _read_qwp_tensor_f32(qwp_path: Path, hdr: dict, name: str) -> torch.Tensor:
    e = hdr["tensors"][name]
    shape = e["shape"]
    with qwp_path.open("rb") as f:
        if "raw_off" in e:
            kind = e.get("kind", "bf16")
            n_el = math.prod(shape)
            f.seek(e["raw_off"])
            if kind == "f32":
                arr = np.frombuffer(f.read(n_el * 4), dtype="<f4").copy().reshape(shape)
                return torch.from_numpy(arr)
            u16 = np.frombuffer(f.read(n_el * 2), dtype="<u2").copy()
            arr = (u16.astype(np.uint32) << np.uint32(16)).view("<f4").reshape(shape)
            return torch.from_numpy(arr)
        if "hq8_off" in e:
            from hq_blocks import dequant_hq8_g32_m5
            n = math.prod(shape[:-1])
            k = shape[-1]
            f.seek(e["hq8_off"])
            qs = np.frombuffer(f.read(n * k), dtype=np.int8).copy().reshape(n, k)
            f.seek(e["hq8_s_off"])
            sc = np.frombuffer(f.read(n * (k // 32) * 2), dtype="<f2").copy().reshape(n, k // 32)
            w = dequant_hq8_g32_m5(qs, sc).reshape(shape)
            return torch.from_numpy(np.asarray(w, dtype=np.float32))
        hq = e.get("hq") or {"bits": 4, "group": 32}
        bits, group = int(hq["bits"]), int(hq["group"])
        is_m5 = (e.get("hq") is None)
        from shvq import any_block_bytes, dequant_any_blocks
        is_shvq = hq.get("vq") == "shvq1"
        bb = any_block_bytes(bits, group, is_m5=is_m5, is_shvq=is_shvq)
        n = math.prod(shape[:-1])
        nb = shape[-1] // group
        f.seek(e["hq4_off"])
        blocks = np.frombuffer(f.read(n * nb * bb), dtype=np.uint8).copy().reshape(n, nb, bb)
        w = dequant_any_blocks(blocks, bits=bits, group=group, is_m5=is_m5, is_shvq=is_shvq).reshape(shape)
        return w.to(torch.float32) if isinstance(w, torch.Tensor) else torch.from_numpy(np.asarray(w, dtype=np.float32))


def _load_dequant_pack_into_model(model, main_qwp: Path, dspark_qwp: Path, engram_sd: dict[str, torch.Tensor], args):
    """Reload exact dequantized QWP1 tensors into `inference/model.py` Transformer (BF16/FP32)."""
    hdr, _ = read_header(main_qwp)
    dhdr, _ = read_header(dspark_qwp)
    dt = torch.float32

    def load_p(param, tensor_f32):
        with torch.no_grad():
            param.copy_(tensor_f32.to(param.dtype))

    def load_q(qwp, h, name):
        return _read_qwp_tensor_f32(qwp, h, name)

    load_p(model.embed.weight, load_q(main_qwp, hdr, "model.embed_tokens.weight"))
    load_p(model.norm.weight, load_q(main_qwp, hdr, "model.norm.weight"))
    load_p(model.head.weight, load_q(main_qwp, hdr, "lm_head.weight"))

    for l, layer in enumerate(model.layers):
        p = f"model.layers.{l}."
        load_p(layer.attn_norm.weight, load_q(main_qwp, hdr, p + "input_layernorm.weight"))
        load_p(layer.ffn_norm.weight, load_q(main_qwp, hdr, p + "post_attention_layernorm.weight"))
        load_p(layer.hc_attn_fn, load_q(main_qwp, hdr, p + "mhc_attn.weight"))
        load_p(layer.hc_attn_base, load_q(main_qwp, hdr, p + "mhc_attn.bias"))
        load_p(layer.hc_attn_scale, torch.ones(3))
        load_p(layer.hc_ffn_fn, load_q(main_qwp, hdr, p + "mhc_ffn.weight"))
        load_p(layer.hc_ffn_base, load_q(main_qwp, hdr, p + "mhc_ffn.bias"))
        load_p(layer.hc_ffn_scale, torch.ones(3))

        fused_in = load_q(main_qwp, hdr, p + "self_attn.fused_in_proj.weight")
        qr, hd = args.q_lora_rank, args.head_dim
        load_p(layer.attn.wq_a.weight, fused_in[:qr])
        load_p(layer.attn.wkv.weight, fused_in[qr:qr + hd])
        if layer.attn.compressor is not None:
            load_p(layer.attn.compressor.wkv.weight, fused_in[qr + hd:qr + 2 * hd])
            if layer.attn.compressor.compress_ratio > 1:
                load_p(layer.attn.compressor.wgate.weight, fused_in[qr + 2 * hd:qr + 3 * hd])
            load_p(layer.attn.compressor.norm.weight, load_q(main_qwp, hdr, p + "self_attn.comp_norm.weight"))
        load_p(layer.attn.q_norm.weight, load_q(main_qwp, hdr, p + "self_attn.q_norm.weight"))
        load_p(layer.attn.kv_norm.weight, load_q(main_qwp, hdr, p + "self_attn.kv_norm.weight"))
        load_p(layer.attn.wq_b.weight, load_q(main_qwp, hdr, p + "self_attn.q_up_gate_proj.weight"))
        load_p(layer.attn.wo_a.weight, load_q(main_qwp, hdr, p + "self_attn.wo_a.weight"))
        load_p(layer.attn.wo_b.weight, load_q(main_qwp, hdr, p + "self_attn.o_proj.weight"))
        load_p(layer.attn.attn_sink, load_q(main_qwp, hdr, p + "self_attn.attn_sink"))
        if layer.attn.indexer is not None:
            load_p(layer.attn.indexer.wq_b.weight, load_q(main_qwp, hdr, p + "self_attn.indexer.wq_b.weight"))
            load_p(layer.attn.indexer.weights_proj.weight, load_q(main_qwp, hdr, p + "self_attn.indexer.weights_proj.weight"))
            if layer.attn.indexer.owns_k:
                load_p(layer.attn.indexer.wk.weight, load_q(main_qwp, hdr, p + "self_attn.indexer.wk.weight"))
                load_p(layer.attn.indexer.k_norm.weight, load_q(main_qwp, hdr, p + "self_attn.indexer.k_norm.weight"))
        if layer.engram is not None:
            load_p(layer.engram.wkv.weight, load_q(main_qwp, hdr, p + "engram.wkv.weight"))
            load_p(layer.engram.q_weight, load_q(main_qwp, hdr, p + "engram.qk_weight"))
            load_p(layer.engram.k_weight, torch.ones_like(layer.engram.k_weight))
            load_p(layer.engram.embed.weight, engram_sd[f"layers.{l}.engram.embed.weight"])
            load_p(layer.engram.embed.scale, engram_sd[f"layers.{l}.engram.embed.scale"])
        load_p(layer.ffn.gate.weight, load_q(main_qwp, hdr, p + "mlp.gate.weight"))
        load_p(layer.ffn.gate.bias, load_q(main_qwp, hdr, p + "mlp.gate.e_score_correction_bias"))
        if layer.ffn.gate.bias_vl is not None:
            load_p(layer.ffn.gate.bias_vl, load_q(main_qwp, hdr, p + "mlp.gate.e_score_correction_bias_vl"))
        load_p(layer.ffn.shared_experts.w1.weight, load_q(main_qwp, hdr, p + "mlp.shared_experts.gate_proj.weight"))
        load_p(layer.ffn.shared_experts.w3.weight, load_q(main_qwp, hdr, p + "mlp.shared_experts.up_proj.weight"))
        load_p(layer.ffn.shared_experts.w2.weight, load_q(main_qwp, hdr, p + "mlp.shared_experts.down_proj.weight"))
        gu = load_q(main_qwp, hdr, p + "mlp.experts.gate_up_proj")
        dn = load_q(main_qwp, hdr, p + "mlp.experts.down_proj")
        mi = args.moe_inter_dim
        for e in range(args.n_routed_experts):
            load_p(layer.ffn.experts[e].w1.weight, gu[e, :mi])
            load_p(layer.ffn.experts[e].w3.weight, gu[e, mi:])
            load_p(layer.ffn.experts[e].w2.weight, dn[e])

    if model.vision is not None:
        load_p(model.vision.patch_embed.proj.weight, load_q(main_qwp, hdr, "vision.patch_embed.proj.weight"))
        load_p(model.vision.patch_embed.proj.bias, load_q(main_qwp, hdr, "vision.patch_embed.proj.bias"))
        load_p(model.vision.norm.weight, load_q(main_qwp, hdr, "vision.norm.weight"))
        for vl, blk in enumerate(model.vision.blocks):
            vp = f"vision.blocks.{vl}."
            load_p(blk.norm1.weight, load_q(main_qwp, hdr, vp + "norm1.weight"))
            load_p(blk.norm2.weight, load_q(main_qwp, hdr, vp + "norm2.weight"))
            load_p(blk.attn.wqkv.weight, load_q(main_qwp, hdr, vp + "attn.wqkv.weight"))
            load_p(blk.attn.wqkv.bias, load_q(main_qwp, hdr, vp + "attn.wqkv.bias"))
            load_p(blk.attn.wo.weight, load_q(main_qwp, hdr, vp + "attn.wo.weight"))
            load_p(blk.attn.wo.bias, load_q(main_qwp, hdr, vp + "attn.wo.bias"))
            load_p(blk.mlp.w1.weight, load_q(main_qwp, hdr, vp + "mlp.w1.weight"))
            load_p(blk.mlp.w2.weight, load_q(main_qwp, hdr, vp + "mlp.w2.weight"))
        load_p(model.aligner.w1.weight, load_q(main_qwp, hdr, "aligner.w1.weight"))
        load_p(model.aligner.w1.bias, load_q(main_qwp, hdr, "aligner.w1.bias"))
        load_p(model.aligner.w2.weight, load_q(main_qwp, hdr, "aligner.w2.weight"))
        load_p(model.aligner.w2.bias, load_q(main_qwp, hdr, "aligner.w2.bias"))
        load_p(model.image_start, load_q(main_qwp, hdr, "vision.image_start"))
        load_p(model.image_end, load_q(main_qwp, hdr, "vision.image_end"))
        load_p(model.image_newline, load_q(main_qwp, hdr, "vision.image_newline"))

    # DSpark MTP layers
    load_p(model.mtp[0].main_proj.weight, load_q(dspark_qwp, dhdr, "dspark.main_proj.weight"))
    load_p(model.mtp[0].main_norm.weight, load_q(dspark_qwp, dhdr, "dspark.main_norm.weight"))
    last = len(model.mtp) - 1
    load_p(model.mtp[last].norm.weight, load_q(dspark_qwp, dhdr, "dspark.norm.weight"))
    load_p(model.mtp[last].markov_head.embed.weight, load_q(dspark_qwp, dhdr, "dspark.markov_w1.weight"))
    load_p(model.mtp[last].markov_head.head.weight, load_q(dspark_qwp, dhdr, "dspark.markov_w2.weight"))
    load_p(model.mtp[last].confidence_head.proj.weight, load_q(dspark_qwp, dhdr, "dspark.confidence_head.weight"))
    for i, mblk in enumerate(model.mtp):
        dp = f"dspark.layers.{i}."
        load_p(mblk.attn_norm.weight, load_q(dspark_qwp, dhdr, dp + "input_layernorm.weight"))
        load_p(mblk.ffn_norm.weight, load_q(dspark_qwp, dhdr, dp + "post_attention_layernorm.weight"))
        load_p(mblk.hc_attn_fn, load_q(dspark_qwp, dhdr, dp + "mhc_attn.weight"))
        load_p(mblk.hc_attn_base, load_q(dspark_qwp, dhdr, dp + "mhc_attn.bias"))
        load_p(mblk.hc_attn_scale, torch.ones(3))
        load_p(mblk.hc_ffn_fn, load_q(dspark_qwp, dhdr, dp + "mhc_ffn.weight"))
        load_p(mblk.hc_ffn_base, load_q(dspark_qwp, dhdr, dp + "mhc_ffn.bias"))
        load_p(mblk.hc_ffn_scale, torch.ones(3))
        load_p(mblk.attn.wq_a.weight, load_q(dspark_qwp, dhdr, dp + "self_attn.linear_q_down_proj.weight"))
        load_p(mblk.attn.wkv.weight, load_q(dspark_qwp, dhdr, dp + "self_attn.linear_kv_proj.weight"))
        load_p(mblk.attn.q_norm.weight, load_q(dspark_qwp, dhdr, dp + "self_attn.q_norm.weight"))
        load_p(mblk.attn.kv_norm.weight, load_q(dspark_qwp, dhdr, dp + "self_attn.kv_norm.weight"))
        load_p(mblk.attn.wq_b.weight, load_q(dspark_qwp, dhdr, dp + "self_attn.q_up_gate_proj.weight"))
        load_p(mblk.attn.wo_a.weight, load_q(dspark_qwp, dhdr, dp + "self_attn.wo_a.weight"))
        load_p(mblk.attn.wo_b.weight, load_q(dspark_qwp, dhdr, dp + "self_attn.o_proj.weight"))
        load_p(mblk.attn.attn_sink, load_q(dspark_qwp, dhdr, dp + "self_attn.attn_sink"))
        load_p(mblk.ffn.gate.weight, load_q(dspark_qwp, dhdr, dp + "mlp.gate.weight"))
        load_p(mblk.ffn.gate.bias, load_q(dspark_qwp, dhdr, dp + "mlp.gate.e_score_correction_bias"))
        load_p(mblk.ffn.shared_experts.w1.weight, load_q(dspark_qwp, dhdr, dp + "mlp.shared_experts.gate_proj.weight"))
        load_p(mblk.ffn.shared_experts.w3.weight, load_q(dspark_qwp, dhdr, dp + "mlp.shared_experts.up_proj.weight"))
        load_p(mblk.ffn.shared_experts.w2.weight, load_q(dspark_qwp, dhdr, dp + "mlp.shared_experts.down_proj.weight"))
        gu = load_q(dspark_qwp, dhdr, dp + "mlp.experts.gate_up_proj")
        dn = load_q(dspark_qwp, dhdr, dp + "mlp.experts.down_proj")
        mi = args.moe_inter_dim
        for e in range(args.dspark_n_routed_experts):
            load_p(mblk.ffn.experts[e].w1.weight, gu[e, :mi])
            load_p(mblk.ffn.experts[e].w3.weight, gu[e, mi:])
            load_p(mblk.ffn.experts[e].w2.weight, dn[e])


def generate_oracle(out_dir: Path, snapshot_dir: Path = DEFAULT_SNAPSHOT, seed: int = 2026) -> Path:
    ds_model, ds_engram, ds_vision, ds_img = _load_snapshot_modules(snapshot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = out_dir / "hf_tiny"
    hf_dir.mkdir(parents=True, exist_ok=True)

    vocab, h, moe_i = 512, 256, 128
    q_heads, head_dim, rope_dim, q_rank, o_groups, o_rank = 16, 512, 64, 128, 4, 64
    idx_h, idx_d, idx_topk = 8, 128, 6
    n_layers, n_mtp, n_exp, dspark_exp, hc_mult = 6, 2, 32, 32, 4
    engram_layers = (1, 4)
    engram_rows = (512, 544)
    engram_dim, engram_ng, engram_nh = 64, 4, 2
    comp_vocab = _write_tiny_tokenizer(hf_dir, vocab_size=vocab)

    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2, "image_token_id": vocab - 1,
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": vocab, "hidden_size": h, "moe_intermediate_size": moe_i,
            "num_hidden_layers": n_layers, "num_attention_heads": q_heads, "num_key_value_heads": 1,
            "head_dim": head_dim, "qk_rope_head_dim": rope_dim, "q_lora_rank": q_rank,
            "o_lora_rank": o_rank, "o_groups": o_groups, "hidden_act": "silu",
            "swiglu_limit": 10.0, "rms_norm_eps": 1e-20, "tie_word_embeddings": False,
            "max_position_embeddings": 1024, "rope_theta": 10000,
            "rope_scaling": {"rope_type": "yarn", "factor": 4, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 256},
            "n_routed_experts": n_exp, "n_shared_experts": 1, "num_experts_per_tok": 4,
            "scoring_func": "sqrtsoftplus", "topk_method": "noaux_tc", "norm_topk_prob": True,
            "routed_scaling_factor": 1.5, "sliding_window": 8,
            "compress_ratios": [0, 0, 2, 2, 1, 1, 0, 0], "compress_rope_theta": 40000,
            "kv_source_layer_ids": [2, 4], "index_source_layer_ids": [2, 4, 5],
            "index_n_heads": idx_h, "index_head_dim": idx_d, "index_topk": idx_topk,
            "candidate_source_layer_id": 4, "candidate_topk_blocks": 3, "candidate_block_size": 4,
            "hc_mult": hc_mult, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
            "engram_layer_ids": list(engram_layers), "engram_num_embeddings": list(engram_rows),
            "engram_max_ngram_size": engram_ng, "engram_vocab_size": 16,
            "engram_n_heads": engram_nh, "engram_head_dim": engram_dim,
            "engram_pad_token_id": 2, "engram_compressed_vocab_size": comp_vocab,
            "num_nextn_predict_layers": n_mtp, "dspark_block_size": 5, "dspark_noise_token_id": 10,
            "dspark_target_layer_ids": [3, 4, 5], "dspark_markov_rank": 64,
            "dspark_n_routed_experts": dspark_exp, "dspark_num_experts_per_tok": 3,
        },
        "vision_config": {
            "model_type": "deepseek_v41_vision", "num_hidden_layers": 2, "hidden_size": 64,
            "num_attention_heads": 4, "intermediate_size": 128, "patch_size": 14,
            "rope_theta": 10000, "downsample_ratio": 3, "max_image_tokens": 64, "min_pixels": 1764,
        },
    }
    (hf_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    # Build BF16/FP32 deterministic weights (realistic Xavier scale ~0.04 so FP16 Metal stays in range)
    g = torch.Generator().manual_seed(seed)
    sd: dict[str, torch.Tensor] = {
        "embed.weight": (torch.randn((vocab, h), generator=g) * 0.04).to(torch.bfloat16),
        "norm.weight": (torch.ones(h) + torch.randn((h,), generator=g) * 0.05).to(torch.bfloat16),
        "head.weight": (torch.randn((vocab, h), generator=g) * 0.04).to(torch.bfloat16),
        "image_start": (torch.randn((h,), generator=g) * 0.03).to(torch.bfloat16),
        "image_end": (torch.randn((h,), generator=g) * 0.03).to(torch.bfloat16),
        "image_newline": (torch.randn((h,), generator=g) * 0.03).to(torch.bfloat16),
        "vision.patch_embed.proj.weight": (torch.randn((64, 3 * 14 * 14), generator=g) * 0.03).to(torch.bfloat16),
        "vision.patch_embed.proj.bias": (torch.randn((64,), generator=g) * 0.01).to(torch.bfloat16),
        "vision.norm.weight": (torch.ones(64) + torch.randn((64,), generator=g) * 0.05).to(torch.bfloat16),
        "aligner.w1.weight": (torch.randn((h, 64 * 9), generator=g) * 0.03).to(torch.bfloat16),
        "aligner.w1.bias": (torch.randn((h,), generator=g) * 0.01).to(torch.bfloat16),
        "aligner.w2.weight": (torch.randn((h, h), generator=g) * 0.03).to(torch.bfloat16),
        "aligner.w2.bias": (torch.randn((h,), generator=g) * 0.01).to(torch.bfloat16),
    }
    for vl in range(2):
        vp = f"vision.blocks.{vl}."
        sd[vp + "norm1.weight"] = (torch.ones(64) + torch.randn((64,), generator=g) * 0.05).to(torch.bfloat16)
        sd[vp + "norm2.weight"] = (torch.ones(64) + torch.randn((64,), generator=g) * 0.05).to(torch.bfloat16)
        sd[vp + "attn.wqkv.weight"] = (torch.randn((192, 64), generator=g) * 0.04).to(torch.bfloat16)
        sd[vp + "attn.wqkv.bias"] = (torch.randn((192,), generator=g) * 0.01).to(torch.bfloat16)
        sd[vp + "attn.wo.weight"] = (torch.randn((64, 64), generator=g) * 0.04).to(torch.bfloat16)
        sd[vp + "attn.wo.bias"] = (torch.randn((64,), generator=g) * 0.01).to(torch.bfloat16)
        sd[vp + "mlp.w1.weight"] = (torch.randn((256, 64), generator=g) * 0.04).to(torch.bfloat16)
        sd[vp + "mlp.w2.weight"] = (torch.randn((64, 128), generator=g) * 0.04).to(torch.bfloat16)

    def add_blk(pfx: str, ratio: int, is_kv: bool, is_idx: bool, ne: int, has_vl: bool):
        sd[pfx + "attn_norm.weight"] = (torch.ones(h) + torch.randn((h,), generator=g) * 0.05).to(torch.bfloat16)
        sd[pfx + "ffn_norm.weight"] = (torch.ones(h) + torch.randn((h,), generator=g) * 0.05).to(torch.bfloat16)
        for sub in ("attn", "ffn"):
            sd[f"{pfx}hc_{sub}_fn"] = torch.randn((24, hc_mult * h), generator=g, dtype=torch.float32) * 0.02
            sd[f"{pfx}hc_{sub}_scale"] = torch.tensor([0.3, 0.4, 0.5], dtype=torch.float32)
            sd[f"{pfx}hc_{sub}_base"] = torch.randn((24,), generator=g, dtype=torch.float32) * 0.1
        for k, r, c in (
            ("attn.wq_a.weight", q_rank, h), ("attn.wkv.weight", head_dim, h),
            ("attn.wq_b.weight", q_heads * head_dim, q_rank),
            ("attn.wo_a.weight", o_groups * o_rank, (q_heads // o_groups) * head_dim),
            ("attn.wo_b.weight", h, o_groups * o_rank),
            ("ffn.shared_experts.w1.weight", moe_i, h),
            ("ffn.shared_experts.w3.weight", moe_i, h),
            ("ffn.shared_experts.w2.weight", h, moe_i),
        ):
            sd[pfx + k] = (torch.randn((r, c), generator=g) * 0.04).to(torch.bfloat16)
        sd[pfx + "attn.q_norm.weight"] = (torch.ones(q_rank) + torch.randn((q_rank,), generator=g) * 0.05).to(torch.bfloat16)
        sd[pfx + "attn.kv_norm.weight"] = (torch.ones(head_dim) + torch.randn((head_dim,), generator=g) * 0.05).to(torch.bfloat16)
        sd[pfx + "attn.attn_sink"] = torch.randn((q_heads,), generator=g, dtype=torch.float32) * 0.2
        if is_kv and ratio > 0:
            sd[pfx + "attn.compressor.norm.weight"] = (torch.ones(head_dim) + torch.randn((head_dim,), generator=g) * 0.05).to(torch.bfloat16)
            sd[pfx + "attn.compressor.wkv.weight"] = (torch.randn((head_dim, h), generator=g) * 0.04).to(torch.bfloat16)
            if ratio > 1:
                sd[pfx + "attn.compressor.wgate.weight"] = (torch.randn((head_dim, h), generator=g) * 0.04).to(torch.bfloat16)
        if is_idx:
            sd[pfx + "attn.indexer.wq_b.weight"] = (torch.randn((idx_h * idx_d, q_rank), generator=g) * 0.04).to(torch.bfloat16)
            sd[pfx + "attn.indexer.weights_proj.weight"] = (torch.randn((idx_h, h), generator=g) * 0.04).to(torch.bfloat16)
            if is_kv:
                sd[pfx + "attn.indexer.wk.weight"] = (torch.randn((idx_d, head_dim), generator=g) * 0.04).to(torch.bfloat16)
                sd[pfx + "attn.indexer.k_norm.weight"] = (torch.ones(idx_d) + torch.randn((idx_d,), generator=g) * 0.05).to(torch.bfloat16)
        sd[pfx + "ffn.gate.weight"] = (torch.randn((ne, h), generator=g) * 0.04).to(torch.bfloat16)
        sd[pfx + "ffn.gate.bias"] = torch.randn((ne,), generator=g, dtype=torch.float32) * 0.05
        if has_vl:
            sd[pfx + "ffn.gate.bias_vl"] = torch.randn((ne,), generator=g, dtype=torch.float32) * 0.25
        for e in range(ne):
            sd[f"{pfx}ffn.experts.{e}.w1.weight"] = (torch.randn((moe_i, h), generator=g) * 0.04).to(torch.bfloat16)
            sd[f"{pfx}ffn.experts.{e}.w3.weight"] = (torch.randn((moe_i, h), generator=g) * 0.04).to(torch.bfloat16)
            sd[f"{pfx}ffn.experts.{e}.w2.weight"] = (torch.randn((h, moe_i), generator=g) * 0.04).to(torch.bfloat16)

    for l in range(n_layers):
        add_blk(f"layers.{l}.", [0, 0, 2, 2, 1, 1][l], l in (2, 4), l in (2, 4, 5), n_exp, True)
    engram_sd: dict[str, torch.Tensor] = {}
    for idx, lid in enumerate(engram_layers):
        ew = (torch.randn((engram_rows[idx], engram_dim), generator=g) * 0.05).clamp(-448, 448).to(torch.float8_e4m3fn)
        es = torch.full((engram_rows[idx], engram_dim // 32), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
        sd[f"layers.{lid}.engram.embed.weight"] = ew
        sd[f"layers.{lid}.engram.embed.scale"] = es
        engram_sd[f"layers.{lid}.engram.embed.weight"] = ew
        engram_sd[f"layers.{lid}.engram.embed.scale"] = es
        sd[f"layers.{lid}.engram.wkv.weight"] = (torch.randn(((hc_mult + 1) * h, (engram_ng - 1) * engram_nh * engram_dim), generator=g) * 0.04).to(torch.bfloat16)
        sd[f"layers.{lid}.engram.q_weight"] = (torch.ones((hc_mult, h)) + torch.randn((hc_mult, h), generator=g) * 0.1).to(torch.bfloat16)
        sd[f"layers.{lid}.engram.k_weight"] = (torch.ones((hc_mult, h)) + torch.randn((hc_mult, h), generator=g) * 0.1).to(torch.bfloat16)

    sd["mtp.0.main_proj.weight"] = (torch.randn((h, 3 * h), generator=g) * 0.04).to(torch.bfloat16)
    sd["mtp.0.main_norm.weight"] = (torch.ones(h) + torch.randn((h,), generator=g) * 0.05).to(torch.bfloat16)
    for i in range(n_mtp):
        add_blk(f"mtp.{i}.", 0, False, False, dspark_exp, False)
    sd[f"mtp.{n_mtp - 1}.norm.weight"] = (torch.ones(h) + torch.randn((h,), generator=g) * 0.05).to(torch.bfloat16)
    sd[f"mtp.{n_mtp - 1}.markov_head.embed.weight"] = (torch.randn((vocab, 64), generator=g) * 0.04).to(torch.bfloat16)
    sd[f"mtp.{n_mtp - 1}.markov_head.head.weight"] = (torch.randn((vocab, 64), generator=g) * 0.04).to(torch.bfloat16)
    sd[f"mtp.{n_mtp - 1}.confidence_head.proj.weight"] = (torch.randn((1, h + 64), generator=g) * 0.04).to(torch.bfloat16)

    save_file(sd, str(hf_dir / "model-00001-of-00001.safetensors"))

    pack_hq8 = out_dir / "pack_hq8"
    if pack_hq8.exists():
        import shutil
        shutil.rmtree(pack_hq8)
    quantize_deepseek_v41_model(
        hf_dir, pack_hq8, dense_quant="hq8_g32", expert_quant="hq8_g32", expert_down_quant="hq8_g32",
        head_quant="hq8_g32", dspark_dense_quant="hq8_g32", dspark_expert_quant="hq8_g32",
        dspark_expert_down_quant="hq8_g32", dspark_markov_w2_quant="hq8_g32",
        ngram_quant="hf_stream", device="cpu",
    )
    pack_qngram = out_dir / "pack_qngram_bf16"
    if pack_qngram.exists():
        import shutil
        shutil.rmtree(pack_qngram)
    quantize_deepseek_v41_model(
        hf_dir, pack_qngram, dense_quant="hq8_g32", expert_quant="hq8_g32", expert_down_quant="hq8_g32",
        head_quant="hq8_g32", dspark_dense_quant="hq8_g32", dspark_expert_quant="hq8_g32",
        dspark_expert_down_quant="hq8_g32", dspark_markov_w2_quant="hq8_g32",
        ngram_quant="bf16", device="cpu",
    )

    # Instantiate official Transformer on CPU in float32 (exact numerical reference)
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast(tokenizer_file=str(hf_dir / "tokenizer.json"))
    args = ds_model.ModelArgs(
        max_batch_size=1, max_seq_len=128, temperature=0.0, dtype="bf16", expert_dtype=None,
        vocab_size=vocab, dim=h, moe_inter_dim=moe_i, n_layers=n_layers, n_mtp_layers=n_mtp,
        n_heads=q_heads, n_routed_experts=n_exp, n_shared_experts=1, n_activated_experts=4,
        score_func="sqrtsoftplus", gate_temp=1.0, norm_topk_prob=True, route_scale=1.5, swiglu_limit=10.0,
        q_lora_rank=q_rank, head_dim=head_dim, rope_head_dim=rope_dim, norm_eps=1e-20,
        o_groups=o_groups, o_lora_rank=o_rank, window_size=8,
        compress_ratios=(0, 0, 2, 2, 1, 1, 0, 0), kv_source_layers=(2, 4), index_source_layers=(2, 4, 5),
        compress_rope_theta=40000.0, original_seq_len=256, rope_theta=10000.0, rope_factor=4,
        beta_fast=32, beta_slow=1, index_n_heads=idx_h, index_head_dim=idx_d, index_topk=idx_topk,
        candidate_source_layer=4, candidate_topk_blocks=3, candidate_block_size=4,
        hc_mult=hc_mult, hc_sinkhorn_iters=20, hc_eps=1e-6,
        engram_layer_ids=engram_layers, engram_num_embeddings=engram_rows,
        engram_max_ngram_size=engram_ng, engram_vocab_size=16, engram_n_heads=engram_nh,
        engram_head_dim=engram_dim, engram_pad_id=2, engram_compressed_vocab_size=comp_vocab,
        vision_n_layers=2, vision_dim=64, vision_n_heads=4, vision_inter_dim=128,
        vision_patch_size=14, vision_rope_theta=10000.0, vision_downsample_ratio=3,
        vision_max_n_token=64, vision_min_pixels=1764, image_token_id=vocab - 1,
        dspark_block_size=5, dspark_noise_token_id=10, dspark_target_layer_ids=(3, 4, 5),
        dspark_markov_rank=64, dspark_n_routed_experts=dspark_exp, dspark_n_activated_experts=3,
    )
    def promote_to_f32(m):
        for mod in m.modules():
            for name, p in list(mod._parameters.items()):
                if p is not None and p.dtype == torch.bfloat16:
                    mod._parameters[name] = torch.nn.Parameter(p.float(), requires_grad=False)
            for name, b in list(mod._buffers.items()):
                if b is not None and b.dtype == torch.bfloat16:
                    mod._buffers[name] = b.float()

    ds_model.linear = lambda x, w, b=None, scale_fmt=None: F.linear(
        x.float(), w.float(), b.float() if b is not None else None
    ).to(w.dtype)
    torch.set_default_dtype(torch.bfloat16)
    model = ds_model.Transformer(args, tokenizer=tok)
    promote_to_f32(model)
    _load_dequant_pack_into_model(model, pack_hq8 / "model.qwp", pack_hq8 / "dspark.qwp", engram_sd, args)

    # 1. Text Prefill (24 tokens) + 4 Decode steps + DSpark B=5
    prompt = [0, 5, 12, 17, 23, 31, 42, 55, 67, 73, 81, 95, 102, 114, 127, 139, 145, 158, 163, 177, 191, 204, 219, 233]
    inp = torch.tensor([prompt], dtype=torch.long)
    out_id, prefill_logits, main_hidden = model(inp, start_pos=0)
    # Seed DSpark KV cache with prefill taps (`forward_spec` returns None on start_pos=0)
    model.forward_spec(out_id, main_hidden, start_pos=0)

    decode_tokens, decode_logits, dspark_steps = [], [], []
    cur_tok = int(out_id[0].item())
    for step in range(4):
        pos = len(prompt) + step
        tok_t = torch.tensor([[cur_tok]], dtype=torch.long)
        nxt_id, d_logits, mh = model(tok_t, start_pos=pos)
        spec_ids, spec_logits, spec_conf = model.forward_spec(nxt_id, mh, start_pos=pos)
        decode_tokens.append(int(nxt_id[0].item()))
        decode_logits.append(d_logits[0].float().tolist())
        dspark_steps.append({
            "pos": pos,
            "anchor_token": int(nxt_id[0].item()),
            "draft_ids": spec_ids[0].tolist(),
            "draft_logits": spec_logits[0].float().tolist(),
            "confidence": spec_conf[0].float().tolist(),
        })
        cur_tok = int(nxt_id[0].item())

    # 2. Multimodal Vision + bias_vl + engram_mask parity (fresh model state)
    model_mm = ds_model.Transformer(args, tokenizer=tok)
    promote_to_f32(model_mm)
    _load_dequant_pack_into_model(model_mm, pack_hq8 / "model.qwp", pack_hq8 / "dspark.qwp", engram_sd, args)
    # 56x70 image -> n_vit_h=4, n_vit_w=5 (non-divisible by 3!) -> n_llm_h=2, n_llm_w=2 -> 8 tokens: [START, I, I, NL, I, I, NL, END]
    patches = (torch.randn((20, 3, 14, 14), generator=g, dtype=torch.float32) * 0.5).clamp(-1, 1)
    types_t = ds_img.image_token_types(2, 2)
    vis_embed_raw = model_mm.encode_image(patches, 4, 5)
    # Assemble exact delimited embeddings matching model_mm._embed_tokens
    delim_rows = [model_mm.image_start.float()]
    for br in range(2):
        for bc in range(2):
            delim_rows.append(vis_embed_raw[br * 2 + bc].float())
        delim_rows.append(model_mm.image_newline.float())
    delim_rows.append(model_mm.image_end.float())
    vis_delimited = torch.stack(delim_rows, dim=0)
    mm_prompt = [0, 7, 13] + [vocab - 1] * 8 + [21, 35, 48]
    mm_types = [ds_img.TEXT, ds_img.TEXT, ds_img.TEXT] + types_t.tolist() + [ds_img.TEXT, ds_img.TEXT, ds_img.TEXT]
    img_in = ds_img.ImageInput(start=3, patches=patches, n_vit_h=4, n_vit_w=5, types=types_t)
    mm_out, mm_logits, _ = model_mm(
        torch.tensor([mm_prompt], dtype=torch.long), start_pos=0,
        images=[[img_in]], token_types=torch.tensor([mm_types], dtype=torch.long),
    )

    oracle = {
        "pack_hq8": str(pack_hq8),
        "pack_qngram_bf16": str(pack_qngram),
        "prompt_tokens": prompt,
        "prefill_argmax": int(out_id[0].item()),
        "prefill_logits": prefill_logits[0].float().tolist(),
        "decode_argmax": decode_tokens,
        "decode_logits": decode_logits,
        "dspark_steps": dspark_steps,
        "vision": {
            "n_vit_h": 4, "n_vit_w": 5, "n_llm_h": 2, "n_llm_w": 2,
            "patches": patches.flatten().tolist(),
            "aligner_output": vis_embed_raw.float().flatten().tolist(),
            "delimited_output": vis_delimited.flatten().tolist(),
            "mm_prompt_tokens": mm_prompt,
            "mm_image_start": 3, "mm_image_count": 8,
            "mm_argmax": int(mm_out[0].item()),
            "mm_logits": mm_logits[0].float().tolist(),
        },
    }
    oracle_path = out_dir / "oracle.json"
    oracle_path.write_text(json.dumps(oracle))
    print(f"Wrote {oracle_path}: prefill_argmax={oracle['prefill_argmax']}, decode={decode_tokens}, mm_argmax={oracle['vision']['mm_argmax']}, dspark0={dspark_steps[0]['draft_ids']}")
    return oracle_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "out" / "deepseek_v41_oracle")
    ap.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    args = ap.parse_args()
    generate_oracle(args.out_dir, snapshot_dir=args.snapshot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
