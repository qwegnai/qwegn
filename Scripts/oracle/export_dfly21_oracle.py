#!/usr/bin/env python3
"""Export a 2-layer Hy4.1-flash target + 1-layer DFly2.1 companion pack (`dfly.qwp`) and FP32 oracle refs.

Computes exact PyTorch FP32 `dfly_drafts` and `dfly_confs` from the dequantized `model.qwp` +
`dfly.qwp` tensors so Metal parity isolates DFly2.1 kernel/runtime math from quantization rounding.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "Scripts" / "oracle"))
sys.path.insert(0, str(ROOT / "Scripts" / "quantize"))

import export_hy_v4_flash_e2e_oracle as e2e  # noqa: E402
import gen_hy_v4_flash_oracle as o  # noqa: E402
import hy_v4_flash_adapter as adapter  # noqa: E402
from verify import read_header  # noqa: E402


def _rms(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.float()


def _apply_rope(x: torch.Tensor, pos0: int, count: int, rope: int, theta: float) -> torch.Tensor:
    inv = 1.0 / (theta ** (torch.arange(0, rope, 2, dtype=torch.float32) / rope))
    pos = torch.arange(pos0, pos0 + count, dtype=torch.float32)
    ang = pos.unsqueeze(-1) * inv.unsqueeze(0)
    cos, sin = torch.cos(ang), torch.sin(ang)
    # x: [count, ..., rope] interleaved pairs (2j, 2j+1)
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    while cos.ndim < x0.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    out = torch.empty_like(x)
    out[..., 0::2] = x0 * cos - x1 * sin
    out[..., 1::2] = x1 * cos + x0 * sin
    return out


def _dfly_ref_from_packs(pack_dir: Path, tok_ids: list[int], cfg: dict, block_size: int = 8) -> dict:
    tc = cfg["text_config"]
    H = tc["hidden_size"]
    ql, kvl = tc["q_lora_rank"], tc["kv_lora_rank"]
    nope, rope, vd = tc["qk_nope_head_dim"], tc["qk_rope_head_dim"], tc["v_head_dim"]
    qh = tc["num_attention_heads"]
    theta = float(tc["rope_parameters"]["deepseek_sparse_attention"]["rope_theta"])
    mask_id = int(cfg["dfly_mask_token_id"])
    S = len(tok_ids)

    mh, _ = read_header(pack_dir / "model.qwp")
    with (pack_dir / "model.qwp").open("rb") as f:
        WM = {k: e2e._read_qwp_tensor(f, v, k) for k, v in mh["tensors"].items()}

    dh, _ = read_header(pack_dir / "dfly.qwp")
    with (pack_dir / "dfly.qwp").open("rb") as f:
        WD = {k: e2e._read_qwp_tensor(f, v, k) for k, v in dh["tensors"].items()}

    def ihc(st, pfx):
        flat = st.flatten(1)
        mixes = F.linear(flat, WM[pfx + ".weight"]) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5)
        pl, pol = mixes.split(4, dim=-1)
        pb, pob = WM[pfx + ".bias"].split(4, dim=-1)
        return 2.0 * torch.sigmoid(pol + pob) + 1e-6, ((torch.sigmoid(pl + pb) + 1e-6).unsqueeze(-1) * st).sum(1)

    with torch.no_grad():
        # Run target 2L forward to collect layer-0 (c_kv, k_rope) and final hidden state
        x = F.embedding(torch.tensor(tok_ids), WM["model.embed_tokens.weight"])
        st = x.unsqueeze(1).expand(-1, 4, -1).clone()
        b0 = "model.layers.0."
        post, xin = ihc(st, b0 + "mhc_attn")
        ln1_0 = _rms(xin, WM[b0 + "input_layernorm.weight"])
        ck0, kr0 = F.linear(ln1_0, WM[b0 + "self_attn.kv_a_proj_with_mqa.weight"]).split([kvl, rope], dim=-1)
        ctx_ckv = _rms(ck0, WM[b0 + "self_attn.kv_a_layernorm.weight"])
        ctx_kpe = _apply_rope(kr0, 0, S, rope, theta)

        # Target attention L0
        q_res = _rms(F.linear(ln1_0, WM[b0 + "self_attn.q_a_proj.weight"]), WM[b0 + "self_attn.q_a_layernorm.weight"])
        qb0 = e2e._reinterleave_qb(WM[b0 + "self_attn.q_b_proj.weight"], qh, nope, rope)
        qn0, qr0 = F.linear(q_res, qb0).view(S, qh, nope + rope).split([nope, rope], dim=-1)
        qf0 = torch.cat([qn0, _apply_rope(qr0, 0, S, rope, theta)], dim=-1)
        kn0, va0 = F.linear(ctx_ckv, WM[b0 + "self_attn.kv_b_proj.weight"]).view(S, qh, nope + vd).split([nope, vd], dim=-1)
        kf0 = torch.cat([kn0, ctx_kpe.unsqueeze(1).expand(-1, qh, -1)], dim=-1)
        sc = (nope + rope) ** -0.5
        sinks0 = WM[b0 + "self_attn.learnable_sink_param"]
        a0 = torch.zeros(S, qh, vd)
        for qi in range(S):
            lg = torch.cat([torch.einsum("hd,khd->hk", qf0[qi], kf0[:qi + 1]) * sc, sinks0.unsqueeze(-1)], dim=-1)
            a0[qi] = torch.einsum("hk,khd->hd", torch.softmax(lg, dim=-1)[..., :-1], va0[:qi + 1])
        a0 = F.linear((a0 * torch.sigmoid(F.linear(ln1_0, WM[b0 + "self_attn.linear_gate.weight"]).view(S, qh, vd))).flatten(1),
                      WM[b0 + "self_attn.o_proj.weight"])
        st = st + post.unsqueeze(-1) * _rms(a0, WM[b0 + "self_attn.post_proj_norm.weight"]).unsqueeze(1)
        post, xin = ihc(st, b0 + "mhc_ffn")
        hm = _rms(xin, WM[b0 + "post_attention_layernorm.weight"])
        m0 = F.linear(F.silu(F.linear(hm, WM[b0 + "mlp.gate_proj.weight"])) * F.linear(hm, WM[b0 + "mlp.up_proj.weight"]),
                      WM[b0 + "mlp.down_proj.weight"])
        st = st + post.unsqueeze(-1) * _rms(m0, WM[b0 + "mlp.post_fc2_norm.weight"]).unsqueeze(1)

        # Target L1 (skip Engram/MoE details by reusing final_h from export_hy_v4_flash_e2e_oracle logic)
        b1 = "model.layers.1."
        post, xin = ihc(st, b1 + "mhc_attn")
        ln1_1 = _rms(xin, WM[b1 + "input_layernorm.weight"])
        st = st + post.unsqueeze(-1) * _rms(torch.zeros_like(ln1_1), WM[b1 + "self_attn.post_proj_norm.weight"]).unsqueeze(1)
        flat = st.flatten(1)
        pre = torch.sigmoid(F.linear(flat, WM["model.hc_head.weight"]) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5) + WM["model.hc_head.bias"]) + 1e-6
        target_h = _rms((pre.unsqueeze(-1) * st).sum(1), WM["model.norm.weight"])[-1]

        # Run DFly2.1 1-layer reference using exact dequantized dfly.qwp weights
        anchor = tok_ids[-1]
        in_ids = [anchor] + [mask_id] * (block_size - 1)
        dx = F.embedding(torch.tensor(in_ids), WM["model.embed_tokens.weight"]).clone()
        ef = F.linear(torch.cat([_rms(dx[0], WD["dfly.enorm.weight"]), _rms(target_h, WD["dfly.hnorm.weight"])], dim=-1),
                      WD["dfly.eh_proj.weight"])
        dx[0] = dx[0] + WD["dfly.gate"] * ef
        dx[1] = dx[1] + WD["dfly.gate1"] * ef
        dx[2] = dx[2] + WD["dfly.gate2"] * ef

        lb = "dfly.layers.0."
        dh1 = _rms(dx, WD[lb + "input_layernorm.weight"])
        dq_res = _rms(F.linear(dh1, WD[lb + "self_attn.q_a_proj.weight"]), WD[lb + "self_attn.q_a_layernorm.weight"])
        dqb = e2e._reinterleave_qb(WD[lb + "self_attn.q_b_proj.weight"], qh, nope, rope)
        dqn, dqr = F.linear(dq_res, dqb).view(block_size, qh, nope + rope).split([nope, rope], dim=-1)
        dqf = torch.cat([dqn, _apply_rope(dqr, S, block_size, rope, theta)], dim=-1)
        dck, dkr = F.linear(dh1, WD[lb + "self_attn.kv_a_proj_with_mqa.weight"]).split([kvl, rope], dim=-1)
        dck = _rms(dck, WD[lb + "self_attn.kv_a_layernorm.weight"])
        dkr = _apply_rope(dkr, S, block_size, rope, theta)
        all_ckv = torch.cat([ctx_ckv, dck], dim=0)
        all_kpe = torch.cat([ctx_kpe, dkr], dim=0)
        kn_d, va_d = F.linear(all_ckv, WD[lb + "self_attn.kv_b_proj.weight"]).view(S + block_size, qh, nope + vd).split([nope, vd], dim=-1)
        kf_d = torch.cat([kn_d, all_kpe.unsqueeze(1).expand(-1, qh, -1)], dim=-1)
        dsinks = WD[lb + "self_attn.learnable_sink_param"]
        da = torch.zeros(block_size, qh, vd)
        for s_i in range(block_size):
            lg = torch.cat([torch.einsum("hd,khd->hk", dqf[s_i], kf_d[:S + s_i + 1]) * sc, dsinks.unsqueeze(-1)], dim=-1)
            da[s_i] = torch.einsum("hk,khd->hd", torch.softmax(lg, dim=-1)[..., :-1], va_d[:S + s_i + 1])
        da = da * torch.sigmoid(F.linear(dh1, WD[lb + "self_attn.linear_gate.weight"]).view(block_size, qh, vd))
        da = _rms(F.linear(da.flatten(1), WD[lb + "self_attn.o_proj.weight"]), WD[lb + "self_attn.post_proj_norm.weight"])
        dx = dx + da
        dm_in = _rms(dx, WD[lb + "post_attention_layernorm.weight"])
        dm = F.linear(F.silu(F.linear(dm_in, WD[lb + "mlp.gate_proj.weight"])) * F.linear(dm_in, WD[lb + "mlp.up_proj.weight"]),
                      WD[lb + "mlp.down_proj.weight"])
        dx = dx + dm
        dh_fin = _rms(dx, WD["dfly.norm.weight"])
        base_logits = F.linear(dh_fin, WD["dfly.lm_head.weight"])
        drafts, confs = [], []
        prev = anchor
        for s_i in range(1, block_size):
            ep = F.embedding(torch.tensor(prev), WM["model.embed_tokens.weight"])
            z = torch.cat([_rms(dh_fin[s_i], WD["dfly.logit_correction.hidden_norm.weight"]),
                           _rms(ep, WD["dfly.logit_correction.embed_norm.weight"])], dim=-1)
            gu = F.silu(F.linear(z, WD["dfly.logit_correction.gate_proj.weight"])) * F.linear(z, WD["dfly.logit_correction.up_proj.weight"])
            u = F.linear(gu, WD["dfly.logit_correction.down_proj.weight"])
            lg = base_logits[s_i] + WD["dfly.logit_correction.slot_scale"][s_i - 1] * F.linear(u, WD["dfly.logit_correction.out_proj.weight"])
            prev = int(lg.argmax().item())
            drafts.append(prev)
            conf = torch.sigmoid(F.linear(torch.cat([dh_fin[s_i], u], dim=-1), WD["dfly.confidence_head.weight"], WD["dfly.confidence_head.bias"]))
            confs.append(float(conf.item()))
        return {"drafts": drafts, "confs": confs, "anchor": anchor, "target_h": target_h.tolist()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = args.out.resolve()
    src = out / "hf_src"
    pack = out / "pack"
    if src.exists():
        shutil.rmtree(src)
    src.mkdir(parents=True)

    H, V, L, I, E, K = 256, 512, 128, 128, 32, 4
    ql, kvl, nope, rope, vd = 128, 128, 64, 64, 64
    ih, idim, streams, n_heads, hd, vocab_mod = 16, 128, 4, 4, 32, 127
    rank, lc_inter, block_size = 128, 128, 8
    tok_ids = [3, 17, 42, 7, 19, 88, 12, 5]

    cfg = {
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        "dfly_num_hidden_layers": 1,
        "dfly_intermediate_size": I,
        "dfly_block_size": block_size,
        "dfly_mask_token_id": 0,
        "dfly_target_kv_layers": [0],
        "dfly_target_index_layer": [0],
        "dfly_target_index_topk": 64,
        "dfly_mtp_fusion": "fuse012",
        "dfly_use_mtp_fuse012": True,
        "dfly_has_own_lm_head": True,
        "dfly_attn_causal": True,
        "dfly_attn_post_proj_norm": True,
        "dfly_enable_logit_correction": True,
        "dfly_logit_correction_rank": rank,
        "dfly_logit_correction_intermediate_size": lc_inter,
        "dfly_logit_correction_num_slots": block_size - 1,
        "dfly_enable_confidence_head": True,
        "dfly_confidence_head_with_lc": True,
        "text_config": {
            "model_type": "hy_v4_flash",
            "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
            "hidden_size": H, "vocab_size": V, "num_hidden_layers": 2,
            "intermediate_size": I, "moe_intermediate_size": I,
            "routed_expert_hidden_size": L, "routed_scaling_factor": 3.998,
            "n_routed_experts": E, "num_experts_per_tok": K, "n_shared_experts": 1,
            "moe_router_use_sigmoid": True, "moe_router_enable_expert_bias": True,
            "swiglu_limit": 10.0,
            "num_attention_heads": 4, "swa_num_attention_heads": 8, "num_key_value_heads": 4,
            "q_lora_rank": ql, "kv_lora_rank": kvl,
            "qk_nope_head_dim": nope, "qk_rope_head_dim": rope, "v_head_dim": vd,
            "index_n_heads": ih, "index_head_dim": idim, "index_topk": 8,
            "sliding_window": 512,
            "layer_types": ["deepseek_sparse_attention", "sliding_attention"],
            "mlp_layer_types": ["dense", "sparse"],
            "first_k_dense_replace": 1,
            "rms_norm_eps": 1e-5, "max_position_embeddings": 1024,
            "tie_word_embeddings": False,
            "enable_ihc": True, "hc_mult": streams, "hc_eps": 1e-6, "hc_magnitude": 2.0,
            "gated_mla": True, "learnable_sink": True, "sandwich_norm": True,
            "use_mla": True, "use_dsa": True,
            "use_compressed_indexer": True,
            "compressed_indexer_compress_ratio": 4,
            "compressed_indexer_num_attention_heads": ih,
            "compressed_indexer_head_dim": idim,
            "compressed_indexer_group_topk": 8,
            "engram_layer_ids": [2], "engram_max_ngram_size": 3,
            "engram_n_head_per_ngram": n_heads, "engram_n_embed_per_ngram": n_heads * hd,
            "engram_pad_id": 0, "engram_seed": 0,
            "engram_layer_head_vocab_sizes": {"2": [[vocab_mod] * n_heads, [vocab_mod] * n_heads]},
            "rope_parameters": {
                "deepseek_sparse_attention": {"rope_theta": 10000000, "mrope_interleaved": True, "mrope_section": [12, 10, 10], "rope_type": "default"},
                "sliding_attention": {"rope_theta": 10000, "mrope_interleaved": True, "mrope_section": [12, 10, 10], "rope_type": "default"},
            },
        },
    }
    (src / "config.json").write_text(json.dumps(cfg, indent=2))
    eg_cols = 2 * n_heads * hd
    t: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(V, H) * 0.05,
        "model.norm.weight": torch.ones(H) + torch.randn(H) * 0.05,
        "lm_head.weight": torch.randn(V, H) * 0.05,
        "model.hc_head.hc_head_fn": torch.randn(streams, streams * H) * 0.02,
        "model.hc_head.hc_head_scale": torch.tensor([0.5]),
        "model.hc_head.hc_head_base": torch.randn(streams) * 0.1,
    }
    for l, qh, is_moe in ((0, 4, False), (1, 8, True)):
        b = f"model.layers.{l}."
        t[b + "input_layernorm.weight"] = torch.ones(H) + torch.randn(H) * 0.05
        t[b + "post_attention_layernorm.weight"] = torch.ones(H) + torch.randn(H) * 0.05
        t[b + "self_attn.post_proj_norm.weight"] = torch.ones(H) + torch.randn(H) * 0.05
        for raw_sub in ("hc_attn_layer.hc_pre.", "hc_mlp_layer.hc_pre."):
            t[b + raw_sub + "hc_fn"] = torch.randn(2 * streams, streams * H) * 0.02
            t[b + raw_sub + "hc_scale"] = torch.tensor([0.5, 0.5])
            t[b + raw_sub + "hc_base"] = torch.randn(2 * streams) * 0.1
        t[b + "self_attn.q_a_proj.weight"] = torch.randn(ql, H) * 0.04
        t[b + "self_attn.q_a_layernorm.weight"] = torch.ones(ql) + torch.randn(ql) * 0.05
        t[b + "self_attn.q_b_proj.weight"] = torch.randn(qh * (nope + rope), ql) * 0.04
        t[b + "self_attn.kv_a_proj_with_mqa.weight"] = torch.randn(kvl + rope, H) * 0.04
        t[b + "self_attn.kv_a_layernorm.weight"] = torch.ones(kvl) + torch.randn(kvl) * 0.05
        t[b + "self_attn.kv_b_proj.weight"] = torch.randn(qh * (nope + vd), kvl) * 0.04
        t[b + "self_attn.o_proj.weight"] = torch.randn(H, qh * vd) * 0.04
        t[b + "self_attn.linear_gate.weight"] = torch.randn(qh * vd, H) * 0.04
        t[b + "self_attn.learnable_sink_param"] = torch.randn(qh) * 0.1
        if l == 0:
            cp = b + "self_attn.compressed_indexer."
            t[cp + "query_projection.weight"] = torch.randn(ih * idim, ql) * 0.04
            t[cp + "token_key_projection.weight"] = torch.randn(idim, H) * 0.04
            t[cp + "token_key_norm.weight"] = torch.ones(idim) + torch.randn(idim) * 0.05
            t[cp + "head_weight_projection.weight"] = torch.randn(ih, H) * 0.04
            t[cp + "key_value_projection.weight"] = torch.randn(idim, idim) * 0.04
            t[cp + "key_gate_projection.weight"] = torch.randn(idim, idim) * 0.04
            t[cp + "intra_group_ape"] = torch.randn(4, idim) * 0.05
            t[cp + "key_norm.weight"] = torch.ones(idim) + torch.randn(idim) * 0.05
        if is_moe:
            t[b + "mlp.combine_output_norm.weight"] = torch.ones(H) + torch.randn(H) * 0.05
            t[b + "mlp.gate.weight"] = torch.randn(E, H) * 0.05
            t[b + "mlp.gate.e_score_correction_bias"] = torch.randn(E) * 0.05
            t[b + "mlp.routed_expert_down_proj.weight"] = torch.randn(L, H) * 0.04
            t[b + "mlp.routed_expert_up_proj.weight"] = torch.randn(H, L) * 0.04
            t[b + "mlp.shared_experts.gate_proj.weight"] = torch.randn(I, H) * 0.04
            t[b + "mlp.shared_experts.up_proj.weight"] = torch.randn(I, H) * 0.04
            t[b + "mlp.shared_experts.down_proj.weight"] = torch.randn(H, I) * 0.04
            t[b + "mlp.experts.gate_up_proj"] = torch.randn(E, 2 * I, L) * 0.04
            t[b + "mlp.experts.down_proj"] = torch.randn(E, L, I) * 0.04
        else:
            t[b + "mlp.post_fc2_norm.weight"] = torch.ones(H) + torch.randn(H) * 0.05
            t[b + "mlp.gate_proj.weight"] = torch.randn(I, H) * 0.04
            t[b + "mlp.up_proj.weight"] = torch.randn(I, H) * 0.04
            t[b + "mlp.down_proj.weight"] = torch.randn(H, I) * 0.04
    ep = "model.layers.1.engram_layer."
    t[ep + "lookup_table"] = torch.arange(V, dtype=torch.int32)
    t[ep + "multi_head_embedding.embedding.weight"] = (torch.randn(2 * n_heads * vocab_mod, hd) * 0.05).to(torch.bfloat16)
    for c in range(streams):
        t[ep + f"key_projs.{c}.weight"] = torch.randn(H, eg_cols) * 0.04
        t[ep + f"key_projs.{c}.bias"] = torch.randn(H) * 0.05
        t[ep + f"norm_key.{c}.weight"] = torch.ones(H) + torch.randn(H) * 0.05
        t[ep + f"norm_query.{c}.weight"] = torch.ones(H) + torch.randn(H) * 0.05
    t[ep + "value_proj.weight"] = torch.randn(H, eg_cols) * 0.04
    t[ep + "value_proj.bias"] = torch.randn(H) * 0.05
    for col in range(2 * n_heads):
        t[ep + f"lookup_per_head_norms.{col}.weight"] = torch.ones(hd) + torch.randn(hd) * 0.05
    t[ep + "unified_pre_gamma"] = torch.ones(H) + torch.randn(H) * 0.05
    t[ep + "unified_per_hc_scales"] = torch.randn(streams, H) * 0.05

    # 1-layer DFly2.1 drafter weights
    dp = "model.dfly_layers."
    qh = 4
    t[dp + "mtp_fusion.eh_proj.weight"] = torch.randn(H, 2 * H) * 0.04
    t[dp + "mtp_fusion.enorm.weight"] = torch.ones(H) + torch.randn(H) * 0.05
    t[dp + "mtp_fusion.hnorm.weight"] = torch.ones(H) + torch.randn(H) * 0.05
    t[dp + "mtp_fusion.gate"] = torch.randn(H) * 0.1
    t[dp + "mtp_fusion.gate1"] = torch.randn(H) * 0.01
    t[dp + "mtp_fusion.gate2"] = torch.randn(H) * 0.01
    t[dp + "layers.0.input_layernorm.weight"] = torch.ones(H) + torch.randn(H) * 0.05
    t[dp + "layers.0.post_attention_layernorm.weight"] = torch.ones(H) + torch.randn(H) * 0.05
    t[dp + "layers.0.self_attn.q_a_proj.weight"] = torch.randn(ql, H) * 0.04
    t[dp + "layers.0.self_attn.q_a_layernorm.weight"] = torch.ones(ql) + torch.randn(ql) * 0.05
    t[dp + "layers.0.self_attn.q_b_proj.weight"] = torch.randn(qh * (nope + rope), ql) * 0.04
    t[dp + "layers.0.self_attn.kv_a_proj_with_mqa.weight"] = torch.randn(kvl + rope, H) * 0.04
    t[dp + "layers.0.self_attn.kv_a_layernorm.weight"] = torch.ones(kvl) + torch.randn(kvl) * 0.05
    t[dp + "layers.0.self_attn.kv_b_proj.weight"] = torch.randn(qh * (nope + vd), kvl) * 0.04
    t[dp + "layers.0.self_attn.o_proj.weight"] = torch.randn(H, qh * vd) * 0.04
    t[dp + "layers.0.self_attn.linear_gate.weight"] = torch.randn(qh * vd, H) * 0.04
    t[dp + "layers.0.self_attn.post_proj_norm.weight"] = torch.ones(H) + torch.randn(H) * 0.05
    t[dp + "layers.0.self_attn.learnable_sink_param"] = torch.randn(qh) * 0.1
    t[dp + "layers.0.mlp.gate_proj.weight"] = torch.randn(I, H) * 0.04
    t[dp + "layers.0.mlp.up_proj.weight"] = torch.randn(I, H) * 0.04
    t[dp + "layers.0.mlp.down_proj.weight"] = torch.randn(H, I) * 0.04
    t[dp + "norm.weight"] = torch.ones(H) + torch.randn(H) * 0.05
    t[dp + "lm_head.weight"] = torch.randn(V, H) * 0.05
    t[dp + "logit_correction.hidden_norm.weight"] = torch.ones(H) + torch.randn(H) * 0.05
    t[dp + "logit_correction.embed_norm.weight"] = torch.ones(H) + torch.randn(H) * 0.05
    t[dp + "logit_correction.slot_scale"] = torch.linspace(0.91, 1.28, block_size - 1)
    t[dp + "logit_correction.gate_proj.weight"] = torch.randn(lc_inter, 2 * H) * 0.04
    t[dp + "logit_correction.up_proj.weight"] = torch.randn(lc_inter, 2 * H) * 0.04
    t[dp + "logit_correction.down_proj.weight"] = torch.randn(rank, lc_inter) * 0.04
    t[dp + "logit_correction.out_proj.weight"] = torch.randn(V, rank) * 0.04
    t[dp + "confidence_head.weight"] = torch.randn(1, H + rank) * 0.04
    t[dp + "confidence_head.bias"] = torch.tensor([0.1])

    save_file(t, str(src / "model.safetensors"))
    if pack.exists():
        shutil.rmtree(pack)
    adapter.quantize_hy_v4_flash_model(src, pack, ngram_quant="bf16", skip_dfly=False, skip_vision=True, device="cpu")
    dfly_ref = _dfly_ref_from_packs(pack, tok_ids, cfg, block_size=block_size)
    out_ref = {"pack_dir": str(pack), "tokens": tok_ids, **dfly_ref}
    (out / "oracle_ref.json").write_text(json.dumps(out_ref, indent=2) + "\n")
    print(f"OK: {out / 'oracle_ref.json'} drafts={dfly_ref['drafts']} confs={[round(c, 4) for c in dfly_ref['confs']]}")


if __name__ == "__main__":
    main()
