#!/usr/bin/env python3
"""Export a 2-layer synthetic Hy4.1-flash HF checkpoint, pack to QWP1, and emit exact FP32 oracle refs.

Uses exact Tile16-aligned dimensions matching real Hy4.1's `rope_dim=64`, `idx_heads=16`,
`idx_dim=128`, `mrope_section=[12,10,10]`, heterogeneous `dsa_qh=4 / swa_qh=8`, Sinkhorn-free
`iHC`, `Engram`, and `LatentMoE` (`E=32, K=4, L=128, I=128`).
Reference logits are computed from the exact dequantized QWP1 tensors so Metal parity isolates
kernel/runtime math from quantization rounding.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "Scripts" / "oracle"))
sys.path.insert(0, str(ROOT / "Scripts" / "quantize"))

import gen_hy_v4_flash_oracle as o  # noqa: E402
import hy_v4_flash_adapter as adapter  # noqa: E402
from hq_blocks import dequant_hq_blocks_rot  # noqa: E402
from verify import read_header  # noqa: E402
from w4a8_tile16 import dequant_tile16_w4a8, dequant_tile16_w8a8  # noqa: E402


def _read_qwp_tensor(f, entry: dict, name: str) -> torch.Tensor:
    shape = list(entry["shape"])
    if "raw_off" in entry:
        f.seek(entry["raw_off"])
        kind = entry.get("kind", "bf16")
        n_el = int(np.prod(shape))
        if kind == "f32":
            arr = np.frombuffer(f.read(n_el * 4), dtype="<f4").copy().reshape(shape)
            return torch.from_numpy(arr)
        if kind == "bf16":
            u16 = np.frombuffer(f.read(n_el * 2), dtype="<u2").copy()
            f32 = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(shape)
            return torch.from_numpy(f32.copy())
        raise ValueError(f"unsupported raw kind {kind} for {name}")

    hq = entry.get("hq") or {}
    vq = hq.get("vq")
    bits, grp = int(hq.get("bits", 4)), int(hq.get("group", 32))
    f.seek(entry["hq4_off"])
    if len(shape) == 3:
        e, n, k = shape
        per = int(entry["e_hq4"])
        raw = np.frombuffer(f.read(e * per), dtype=np.uint8)
        mats = []
        for ei in range(e):
            slab = raw[ei * per:(ei + 1) * per]
            if vq == "w4a8":
                mats.append(dequant_tile16_w4a8(slab, n, k, grp, rotated=False))
            elif vq == "w8a8":
                mats.append(dequant_tile16_w8a8(slab, n, k, grp, rotated=False))
            else:
                raise ValueError(f"unexpected 3D vq={vq} for {name}")
        return torch.from_numpy(np.stack(mats, axis=0))
    n, k = shape
    if vq == "w8a8":
        nbytes = (n // 16) * (k // grp) * ((grp // 32) * 512 + 64)
        blob = np.frombuffer(f.read(nbytes), dtype=np.uint8)
        return torch.from_numpy(dequant_tile16_w8a8(blob, n, k, grp, rotated=False).copy())
    if vq == "w4a8":
        nbytes = (n // 16) * (k // grp) * ((grp // 32) * 256 + 64)
        blob = np.frombuffer(f.read(nbytes), dtype=np.uint8)
        return torch.from_numpy(dequant_tile16_w4a8(blob, n, k, grp, rotated=False).copy())
    if vq == "aq":
        from hq_blocks import hq_block_bytes
        bb = hq_block_bytes(bits, grp)
        nbytes = n * (k // grp) * bb
        blob = np.frombuffer(f.read(nbytes), dtype=np.uint8).reshape(n, k // grp, bb)
        return torch.from_numpy(dequant_hq_blocks_rot(blob, bits=bits, group=grp, is_m5=False).astype(np.float32))
    raise ValueError(f"unsupported hq={hq} for {name}")


def _reinterleave_qb(qb_planar: torch.Tensor, q_heads: int, nope: int, rope: int) -> torch.Tensor:
    rank = qb_planar.shape[1]
    qn = qb_planar[:q_heads * nope].reshape(q_heads, nope, rank)
    qr = qb_planar[q_heads * nope:].reshape(q_heads, rope, rank)
    return torch.cat([qn, qr], dim=1).reshape(q_heads * (nope + rope), rank)


def _forward_from_qwp(pack_dir: Path, tok_ids: list[int], cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    tc = cfg["text_config"]
    H = tc["hidden_size"]
    L = tc["routed_expert_hidden_size"]
    I = tc["moe_intermediate_size"]
    E = tc["n_routed_experts"]
    ql, kvl = tc["q_lora_rank"], tc["kv_lora_rank"]
    nope, rope, vd = tc["qk_nope_head_dim"], tc["qk_rope_head_dim"], tc["v_head_dim"]
    ih, idim = tc["index_n_heads"], tc["index_head_dim"]
    S = len(tok_ids)
    pos3d = torch.arange(S).unsqueeze(0).expand(3, -1)
    ple_mask = torch.ones(S, dtype=torch.bool)

    hdr, _ = read_header(pack_dir / "model.qwp")
    ts = hdr["tensors"]
    with (pack_dir / "model.qwp").open("rb") as f:
        W = {k: _read_qwp_tensor(f, v, k) for k, v in ts.items()}

    # Load packed engram table (BF16)
    import struct as _struct
    eg_meta = json.loads((pack_dir / "engram_router.json").read_text())
    eg_info = eg_meta["tables"]["1"]
    with (pack_dir / eg_info["file"]).open("rb") as nf:
        head = nf.read(4096)
        _ver, _res, _dt, nrows, hd, rb, _seed = _struct.unpack_from("<HHIQHHI", head, 8)
        rps = 4096 // rb
        nsec = (nrows + rps - 1) // rps
        eg_rows = np.empty((nrows, hd), dtype=np.float32)
        for s_i in range(nsec):
            sec = nf.read(4096)
            base = s_i * rps
            for j in range(min(rps, nrows - base)):
                u16 = np.frombuffer(sec, dtype="<u2", count=hd, offset=j * rb)
                eg_rows[base + j] = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    eg_table = torch.from_numpy(eg_rows)

    def lin(x, name):
        return F.linear(x, W[name])

    def rms(x, name, eps=1e-5):
        xf = x.float()
        return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * W[name].float()

    def ihc_step(streams, pfx):
        flat = streams.flatten(1)
        rstd = torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5)
        mixes = F.linear(flat, W[pfx + ".weight"]) * rstd
        pre_l, post_l = mixes.split(4, dim=-1)
        pre_b, post_b = W[pfx + ".bias"].split(4, dim=-1)
        pre = torch.sigmoid(pre_l + pre_b) + 1e-6
        post = 2.0 * torch.sigmoid(post_l + post_b) + 1e-6
        return post, (pre.unsqueeze(-1) * streams).sum(dim=1)

    def mla_step(x, blk, qh, theta, with_idx, swa):
        cos, sin = o.build_interleaved_mrope(pos3d, rope, theta, (12, 10, 10))
        q_res = rms(lin(x, blk + "self_attn.q_a_proj.weight"), blk + "self_attn.q_a_layernorm.weight")
        qb_w = _reinterleave_qb(W[blk + "self_attn.q_b_proj.weight"], qh, nope, rope)
        q = F.linear(q_res, qb_w).view(S, qh, nope + rope)
        qn, qr = q.split([nope, rope], dim=-1)
        qf = torch.cat([qn, o.apply_interleaved_rope(qr, cos, sin)], dim=-1)
        c_kv, kr = lin(x, blk + "self_attn.kv_a_proj_with_mqa.weight").split([kvl, rope], dim=-1)
        c_kv = rms(c_kv, blk + "self_attn.kv_a_layernorm.weight")
        kr = o.apply_interleaved_rope(kr, cos, sin)
        kn, va = lin(c_kv, blk + "self_attn.kv_b_proj.weight").view(S, qh, nope + vd).split([nope, vd], dim=-1)
        kf = torch.cat([kn, kr.unsqueeze(1).expand(-1, qh, -1)], dim=-1)
        selected = None
        if with_idx:
            iq = lin(q_res, blk + "self_attn.indexer.wq_b.weight").view(S, ih, idim)
            iqp, iqr = iq.split([idim - rope, rope], dim=-1)
            iq = torch.cat([iqp, o.apply_interleaved_rope(iqr, cos, sin)], dim=-1)
            tk = rms(lin(x, blk + "self_attn.indexer.wk.weight"), blk + "self_attn.indexer.k_norm.weight")
            ng = S // 4
            if ng > 0:
                cp = blk + "self_attn.compressed_indexer."
                grp = tk[:ng * 4].view(ng, 4, idim)
                gv = lin(grp, cp + "value_proj.weight")
                gg = lin(grp, cp + "gate_proj.weight") + W[cp + "position_bias"]
                pooled = rms((gv * gg.softmax(dim=1)).sum(dim=1), cp + "norm.weight")
                pkp, pkr = pooled.split([idim - rope, rope], dim=-1)
                pk = torch.cat([pkp, o.apply_interleaved_rope(pkr, cos[0:ng * 4:4], sin[0:ng * 4:4])], dim=-1)
                iw = lin(x, blk + "self_attn.indexer.weights_proj.weight") * (ih ** -0.5) * (idim ** -0.5)
                sc = (iw.unsqueeze(-1) * F.relu(torch.einsum("shd,gd->shg", iq, pk))).sum(dim=1)
                prior_budget = max(0, tc["index_topk"] - 4)
                selected = []
                for qi in range(S):
                    own_g = qi // 4
                    row_s = sc[qi].clone()
                    row_s[own_g:] = -float("inf")
                    valid_g = min(own_g, prior_budget // 4)
                    picks = []
                    if valid_g > 0:
                        for g in torch.topk(row_s, k=valid_g).indices.tolist():
                            picks.extend(range(g * 4, (g + 1) * 4))
                    picks.extend(range(own_g * 4, qi + 1))
                    selected.append(picks)
        sinks = W[blk + "self_attn.learnable_sink_param"]
        scale = (nope + rope) ** -0.5
        out = torch.zeros(S, qh, vd)
        for qi in range(S):
            if selected is not None:
                idxs = torch.tensor(selected[qi], dtype=torch.long)
            elif swa is not None:
                idxs = torch.arange(max(0, qi - swa + 1), qi + 1)
            else:
                idxs = torch.arange(0, qi + 1)
            logits = torch.einsum("hd,khd->hk", qf[qi], kf[idxs]) * scale
            logits = torch.cat([logits, sinks.unsqueeze(-1)], dim=-1)
            probs = torch.softmax(logits, dim=-1)[..., :-1]
            out[qi] = torch.einsum("hk,khd->hd", probs, va[idxs])
        gate = torch.sigmoid(lin(x, blk + "self_attn.linear_gate.weight").view(S, qh, vd))
        return lin((out * gate).flatten(1), blk + "self_attn.o_proj.weight")

    with torch.no_grad():
        x = F.embedding(torch.tensor(tok_ids), W["model.embed_tokens.weight"])
        streams = x.unsqueeze(1).expand(-1, 4, -1).clone()

        # L0: DSA + dense
        b0 = "model.layers.0."
        post, xin = ihc_step(streams, b0 + "mhc_attn")
        a0 = mla_step(rms(xin, b0 + "input_layernorm.weight"), b0, 4, 1e7, True, None)
        streams = streams + post.unsqueeze(-1) * rms(a0, b0 + "self_attn.post_proj_norm.weight").unsqueeze(1)
        post, xin = ihc_step(streams, b0 + "mhc_ffn")
        hm = rms(xin, b0 + "post_attention_layernorm.weight")
        m0 = lin(F.silu(lin(hm, b0 + "mlp.gate_proj.weight")) * lin(hm, b0 + "mlp.up_proj.weight"), b0 + "mlp.down_proj.weight")
        streams = streams + post.unsqueeze(-1) * rms(m0, b0 + "mlp.post_fc2_norm.weight").unsqueeze(1)

        # L1: Engram + SWA + LatentMoE
        ep = "model.layers.1.engram_layer."
        tmap = np.fromfile(pack_dir / "engram_token_map.bin", dtype="<i4")
        mults = eg_meta["multipliers"][0]
        primes = [p for ng in eg_meta["primes"][0] for p in ng]
        offs = eg_meta["offsets"][0]
        pad_c = eg_meta["compressed_pad_id"]
        c_toks = [int(tmap[ti]) for ti in tok_ids]
        ids_rows = []
        for t_i in range(S):
            n3 = [c_toks[t_i], c_toks[t_i - 1] if t_i >= 1 else pad_c, c_toks[t_i - 2] if t_i >= 2 else pad_c]
            mixed = [n3[j] * mults[j] for j in range(3)]
            r = []
            col = 0
            for order in (2, 3):
                mx = mixed[0]
                for j in range(1, order):
                    mx ^= mixed[j]
                for _ in range(tc["engram_n_head_per_ngram"]):
                    r.append(offs[col] + (mx % primes[col]))
                    col += 1
            ids_rows.append(r)
        emb = o.fp8_round_trip(eg_table[torch.tensor(ids_rows, dtype=torch.long)])
        n_hash = len(primes)
        emb = torch.stack([rms(emb[:, col], f"{ep}lookup_per_head_norms.{col}.weight") for col in range(n_hash)], dim=1)
        flat_e = emb.flatten(1)
        gates = []
        for c in range(4):
            k = rms(F.linear(flat_e, W[f"{ep}key_projs.{c}.weight"], W[f"{ep}key_projs.{c}.bias"]), f"{ep}norm_key.{c}.weight")
            q = rms(streams[:, c], f"{ep}norm_query.{c}.weight")
            g = (k * q).sum(-1) * (H ** -0.5)
            gates.append(torch.sigmoid(torch.sqrt(g.abs().clamp_min(1e-6)) * g.sign()))
        gv = F.linear(flat_e, W[f"{ep}value_proj.weight"], W[f"{ep}value_proj.bias"])
        gv_u = gv * torch.rsqrt(gv.square().mean(-1, keepdim=True) + 1e-5)
        main = W[f"{ep}unified_pre_gamma"] * gv_u
        per_hc = torch.stack([W[f"{ep}unified_per_hc_scales.{c}"] for c in range(4)], dim=0)
        delta = (torch.stack(gates, dim=1).unsqueeze(-1) * main.unsqueeze(1) + per_hc.unsqueeze(0) * main.unsqueeze(1)) * ple_mask.float().view(-1, 1, 1)
        streams = streams + delta

        b1 = "model.layers.1."
        post, xin = ihc_step(streams, b1 + "mhc_attn")
        a1 = mla_step(rms(xin, b1 + "input_layernorm.weight"), b1, 8, 1e4, False, 512)
        streams = streams + post.unsqueeze(-1) * rms(a1, b1 + "self_attn.post_proj_norm.weight").unsqueeze(1)
        post, xin = ihc_step(streams, b1 + "mhc_ffn")
        xm = rms(xin, b1 + "post_attention_layernorm.weight")
        scores = torch.sigmoid(lin(xm, b1 + "mlp.gate.weight"))
        choice = scores + W[b1 + "mlp.gate.e_score_correction_bias"]
        top_idx = torch.topk(choice, k=tc["num_experts_per_tok"], dim=-1).indices
        tw = scores.gather(1, top_idx)
        tw = (tw / (tw.sum(-1, keepdim=True) + 1e-20)) * tc["routed_scaling_factor"]
        zin = lin(xm, b1 + "mlp.routed_expert_down_proj.weight")
        zout = torch.zeros_like(zin)
        for ti in range(S):
            for ki in range(tc["num_experts_per_tok"]):
                ei = int(top_idx[ti, ki].item())
                g_e, u_e = F.linear(zin[ti], W[b1 + "mlp.experts.gate_up_proj"][ei]).chunk(2, dim=-1)
                g_e = g_e.clamp(max=10.0)
                u_e = u_e.clamp(-10.0, 10.0)
                zout[ti] += tw[ti, ki] * F.linear(F.silu(g_e) * u_e, W[b1 + "mlp.experts.down_proj"][ei])
        routed = lin(zout, b1 + "mlp.routed_expert_up_proj.weight")
        sh = lin(F.silu(lin(xm, b1 + "mlp.shared_experts.gate_proj.weight")) * lin(xm, b1 + "mlp.shared_experts.up_proj.weight"),
                 b1 + "mlp.shared_experts.down_proj.weight")
        m1 = rms(routed + sh, b1 + "mlp.combine_output_norm.weight")
        streams = streams + post.unsqueeze(-1) * m1.unsqueeze(1)

        # Exit head + norm + lm_head
        flat = streams.flatten(1)
        rstd = torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5)
        pre = torch.sigmoid(F.linear(flat, W["model.hc_head.weight"]) * rstd + W["model.hc_head.bias"]) + 1e-6
        fh = rms((pre.unsqueeze(-1) * streams).sum(dim=1), "model.norm.weight")
        logits = lin(fh, "lm_head.weight")
        return logits.numpy(), logits[-1].numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = args.out.resolve()
    src = out / "hf_src"
    pack = out / "pack"
    src.mkdir(parents=True, exist_ok=True)

    H, V, L, I, E, K = 256, 512, 128, 128, 32, 4
    ql, kvl, nope, rope, vd = 128, 128, 64, 64, 64
    ih, idim = 16, 128
    streams = 4
    n_heads, hd = 4, 32
    eg_cols = 2 * n_heads * hd  # 256 (multiple of 128)
    vocab_mod = 127
    tok_ids = [3, 17, 42, 7, 19, 88, 12, 5]  # M=8 for exact M=1 vs M=8 parity

    cfg = {
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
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

    save_file({k: (v.to(torch.bfloat16) if (v.is_floating_point() and "hc_" not in k and "compressed_indexer" not in k and "engram_layer" not in k and "sink" not in k and "gate." not in k) else v)
               for k, v in t.items()}, str(src / "model.safetensors"))

    if pack.exists():
        import shutil
        shutil.rmtree(pack)
    adapter.quantize_hy_v4_flash_model(src, pack, ngram_quant="bf16", skip_dfly=True, skip_vision=True, device="cpu")
    all_logits, last_logits = _forward_from_qwp(pack, tok_ids, cfg)
    ref = {
        "pack_dir": str(pack),
        "tokens": tok_ids,
        "expected_last_logits": last_logits.tolist(),
        "expected_argmax": int(np.argmax(last_logits)),
        "expected_all_argmax": [int(np.argmax(row)) for row in all_logits],
    }
    (out / "oracle_ref.json").write_text(json.dumps(ref, indent=2) + "\n")
    print(f"OK: {out / 'oracle_ref.json'} argmax={ref['expected_argmax']} all_argmax={ref['expected_all_argmax']}")


if __name__ == "__main__":
    main()
