#!/usr/bin/env python3
"""2-layer synthetic PyTorch-to-Metal golden oracle for tencent/Hy4.1-flash-INT4 + DFly2.1 + ViT.

Emits FP32 reference fixtures covering:
  - L0 dense (I=128, post_fc2_norm) + DSA MLA (4h, q_lora=128, kv_lora=128, nope=64, rope=32, kpool=4 KeyCompressor)
  - L1 LatentMoE (E=32, K=4, L=128, I=128, shared I=128, post-sigmoid bias, swiglu_limit=10, combine_output_norm)
    + SWA-512 MLA (8h, theta=1e4) + Engram (head_dim=32, _fp8_round_trip, per-head norms, biased key/value, branch scales)
  - 4-stream iHC (Sinkhorn-free, 8 rows, hc_magnitude=2.0, hc_eps=1e-6) + hc_head exit head
  - DFly2.1 1-layer drafter (KV Share + Index Share, fuse012, logit_correction rank=32, confidence_head)
  - 2-layer SigLIP2-style ViT + vit.perceive (RMSNorm + 2x2 merge + 2L MLP + image_newline)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNormF32(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, affine: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return y * self.weight.float() if self.weight is not None else y


def fp8_round_trip(x: torch.Tensor) -> torch.Tensor:
    info = torch.finfo(torch.float8_e4m3fn)
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
    q = (x / scale).clamp(-info.max, info.max).to(torch.float8_e4m3fn).to(x.dtype) * scale
    return q


def build_interleaved_mrope(
    positions_3d: torch.Tensor, rope_dim: int, theta: float, section: tuple[int, int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    half = rope_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
    # Interleaved pattern cycling 0,1,2 within section counts matching HF HYV4FlashRotaryEmbedding
    axis_map: list[int] = []
    rem = list(section)
    while len(axis_map) < half:
        progressed = False
        for ax in (0, 1, 2):
            if rem[ax] > 0 and len(axis_map) < half:
                axis_map.append(ax)
                rem[ax] -= 1
                progressed = True
        if not progressed:
            break
    freqs = torch.zeros(positions_3d.shape[1], half, dtype=torch.float32)
    for j, ax in enumerate(axis_map):
        freqs[:, j] = positions_3d[ax].float() * inv_freq[j]
    emb = freqs.repeat_interleave(2, dim=-1)
    return emb.cos(), emb.sin()


def apply_interleaved_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [S, H, D] or [S, D]
    c = cos.unsqueeze(1) if x.ndim == 3 else cos
    s = sin.unsqueeze(1) if x.ndim == 3 else sin
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    rot = torch.stack((-x2, x1), dim=-1).flatten(-2)
    return x * c + rot * s


class ToyIHC(nn.Module):
    def __init__(self, hidden: int, hc_mult: int = 4, mag: float = 2.0, hc_eps: float = 1e-6, rms_eps: float = 1e-5):
        super().__init__()
        self.hc_mult = hc_mult
        self.mag = mag
        self.hc_eps = hc_eps
        self.rms_eps = rms_eps
        self.fn = nn.Parameter(torch.randn(2 * hc_mult, hc_mult * hidden) * 0.02)
        self.base = nn.Parameter(torch.zeros(2 * hc_mult))
        self.scale = nn.Parameter(torch.full((2,), 0.05))

    def forward(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # streams: [S, C, H]
        flat = streams.float().flatten(1)
        rstd = torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.rms_eps)
        mixes = F.linear(flat, self.fn.float()) * rstd
        pre_l, post_l = mixes.split(self.hc_mult, dim=-1)
        pre_b, post_b = self.base.float().split(self.hc_mult, dim=-1)
        pre = torch.sigmoid(pre_l * self.scale[0].float() + pre_b) + self.hc_eps
        post = self.mag * torch.sigmoid(post_l * self.scale[1].float() + post_b) + self.hc_eps
        out = (pre.unsqueeze(-1) * streams.float()).sum(dim=1)
        return post, out


class ToyIHCHead(nn.Module):
    def __init__(self, hidden: int, hc_mult: int = 4, hc_eps: float = 1e-6, rms_eps: float = 1e-5):
        super().__init__()
        self.hc_eps = hc_eps
        self.rms_eps = rms_eps
        self.hc_fn = nn.Parameter(torch.randn(hc_mult, hc_mult * hidden) * 0.02)
        self.hc_base = nn.Parameter(torch.zeros(hc_mult))
        self.hc_scale = nn.Parameter(torch.tensor([0.05]))

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        flat = streams.float().flatten(1)
        rstd = torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.rms_eps)
        mixes = F.linear(flat, self.hc_fn.float()) * rstd
        pre = torch.sigmoid(mixes * self.hc_scale.float() + self.hc_base.float()) + self.hc_eps
        return (pre.unsqueeze(-1) * streams.float()).sum(dim=1)


class ToyEngram(nn.Module):
    def __init__(self, hidden: int, head_dim: int = 32, n_heads: int = 4, hc_mult: int = 4, seed: int = 0, layer_id_1b: int = 2):
        super().__init__()
        self.hidden = hidden
        self.head_dim = head_dim
        self.n_heads = n_heads
        self.hc_mult = hc_mult
        self.engram_size = 2 * n_heads * head_dim  # orders 2 and 3
        self.vocab_mod = 127
        half_bound = max(1, np.iinfo(np.int64).max // 256 // 2)
        rng = np.random.default_rng(seed + 10007 * layer_id_1b)
        self.multipliers = (rng.integers(0, half_bound, size=3, dtype=np.int64) * 2 + 1).tolist()
        self.table = nn.Parameter(torch.randn(2 * n_heads * self.vocab_mod, head_dim) * 0.05)
        self.per_head_norms = nn.ModuleList([RMSNormF32(head_dim, eps=1e-5) for _ in range(2 * n_heads)])
        self.value_proj = nn.Linear(self.engram_size, hidden, bias=True)
        self.key_projs = nn.ModuleList([nn.Linear(self.engram_size, hidden, bias=True) for _ in range(hc_mult)])
        self.norm_key = nn.ModuleList([RMSNormF32(hidden, eps=1e-5) for _ in range(hc_mult)])
        self.norm_query = nn.ModuleList([RMSNormF32(hidden, eps=1e-5) for _ in range(hc_mult)])
        self.unified_rmsnorm = RMSNormF32(hidden, eps=1e-5, affine=False)
        self.unified_pre_gamma = nn.Parameter(torch.ones(hidden))
        self.unified_per_hc_scales = nn.Parameter(torch.randn(hc_mult, hidden) * 0.02)

    def hash_ids(self, tok_ids: list[int], pad_id: int = 0) -> torch.Tensor:
        out = []
        for t in range(len(tok_ids)):
            n3 = [tok_ids[t], tok_ids[t - 1] if t >= 1 else pad_id, tok_ids[t - 2] if t >= 2 else pad_id]
            mixed = [n3[i] * self.multipliers[i] for i in range(3)]
            row = []
            for order in (2, 3):
                mix = mixed[0]
                for j in range(1, order):
                    mix ^= mixed[j]
                for h in range(self.n_heads):
                    col = (order - 2) * self.n_heads + h
                    row.append(col * self.vocab_mod + (mix % self.vocab_mod))
            out.append(row)
        return torch.tensor(out, dtype=torch.long)

    def forward(self, streams: torch.Tensor, tok_ids: list[int], ple_mask: torch.Tensor) -> torch.Tensor:
        ids = self.hash_ids(tok_ids)
        emb = fp8_round_trip(self.table[ids].float())  # [S, 2*nH, d]
        emb = torch.stack([self.per_head_norms[h](emb[:, h]) for h in range(2 * self.n_heads)], dim=1)
        flat = emb.flatten(1)
        gates = []
        for c in range(self.hc_mult):
            k = self.norm_key[c](self.key_projs[c](flat))
            q = self.norm_query[c](streams[:, c])
            g = (k * q).sum(-1) * (self.hidden ** -0.5)
            g = torch.sqrt(g.abs().clamp_min(1e-6)) * g.sign()
            gates.append(torch.sigmoid(g))
        gates_t = torch.stack(gates, dim=1).unsqueeze(-1)  # [S, C, 1]
        main = self.unified_pre_gamma * self.unified_rmsnorm(self.value_proj(flat))
        delta = gates_t * main.unsqueeze(1) + self.unified_per_hc_scales.unsqueeze(0) * main.unsqueeze(1)
        return delta * ple_mask.float().view(-1, 1, 1)


class ToyMLA(nn.Module):
    def __init__(
        self, hidden: int, q_heads: int, q_lora: int, kv_lora: int, nope: int, rope: int, v_dim: int,
        theta: float, mrope_sec: tuple[int, int, int], sliding_window: int | None = None,
        with_indexer: bool = False, idx_heads: int = 4, idx_dim: int = 64, kpool: int = 4, topk: int = 8,
    ):
        super().__init__()
        self.q_heads, self.q_lora, self.kv_lora = q_heads, q_lora, kv_lora
        self.nope, self.rope, self.v_dim = nope, rope, v_dim
        self.qk_dim = nope + rope
        self.theta, self.mrope_sec = theta, mrope_sec
        self.sliding_window = sliding_window
        self.with_indexer = with_indexer
        self.idx_heads, self.idx_dim, self.kpool, self.topk = idx_heads, idx_dim, kpool, topk
        self.q_a = nn.Linear(hidden, q_lora, bias=False)
        self.q_a_norm = RMSNormF32(q_lora, eps=1e-5)
        self.q_b = nn.Linear(q_lora, q_heads * self.qk_dim, bias=False)
        self.kv_a = nn.Linear(hidden, kv_lora + rope, bias=False)
        self.kv_a_norm = RMSNormF32(kv_lora, eps=1e-5)
        self.kv_b = nn.Linear(kv_lora, q_heads * (nope + v_dim), bias=False)
        self.linear_gate = nn.Linear(hidden, q_heads * v_dim, bias=False)
        self.o_proj = nn.Linear(q_heads * v_dim, hidden, bias=False)
        self.sinks = nn.Parameter(torch.zeros(q_heads))
        if with_indexer:
            self.idx_q = nn.Linear(q_lora, idx_heads * idx_dim, bias=False)
            self.idx_k = nn.Linear(hidden, idx_dim, bias=False)
            self.idx_k_norm = RMSNormF32(idx_dim, eps=1e-5)
            self.idx_w = nn.Linear(hidden, idx_heads, bias=False)
            self.comp_v = nn.Linear(idx_dim, idx_dim, bias=False)
            self.comp_g = nn.Linear(idx_dim, idx_dim, bias=False)
            self.comp_ape = nn.Parameter(torch.zeros(kpool, idx_dim))
            self.comp_norm = RMSNormF32(idx_dim, eps=1e-5)

    def forward(
        self, x: torch.Tensor, pos3d: torch.Tensor,
        ext_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        ext_topk: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor | None]:
        s = x.shape[0]
        cos, sin = build_interleaved_mrope(pos3d, self.rope, self.theta, self.mrope_sec)
        q_res = self.q_a_norm(self.q_a(x))
        q = self.q_b(q_res).view(s, self.q_heads, self.qk_dim)
        q_nope, q_rope = q.split([self.nope, self.rope], dim=-1)
        q_rope = apply_interleaved_rope(q_rope, cos, sin)
        q_full = torch.cat([q_nope, q_rope], dim=-1)

        kv_raw = self.kv_a(x)
        c_kv, k_rope = kv_raw.split([self.kv_lora, self.rope], dim=-1)
        c_kv = self.kv_a_norm(c_kv)
        k_rope = apply_interleaved_rope(k_rope, cos, sin)
        if ext_kv is not None:
            c_kv_all = torch.cat([ext_kv[0], c_kv], dim=0)
            k_rope_all = torch.cat([ext_kv[1], k_rope], dim=0)
        else:
            c_kv_all, k_rope_all = c_kv, k_rope

        tkv = c_kv_all.shape[0]
        kv_exp = self.kv_b(c_kv_all).view(tkv, self.q_heads, self.nope + self.v_dim)
        k_nope, v_all = kv_exp.split([self.nope, self.v_dim], dim=-1)
        k_full = torch.cat([k_nope, k_rope_all.unsqueeze(1).expand(-1, self.q_heads, -1)], dim=-1)

        selected = ext_topk
        if self.with_indexer and selected is None:
            iq = self.idx_q(q_res).view(s, self.idx_heads, self.idx_dim)
            iq_p, iq_r = iq.split([self.idx_dim - self.rope, self.rope], dim=-1)
            iq = torch.cat([iq_p, apply_interleaved_rope(iq_r, cos, sin)], dim=-1)
            tk = self.idx_k_norm(self.idx_k(x))
            n_groups = s // self.kpool
            if n_groups > 0:
                grp = tk[: n_groups * self.kpool].view(n_groups, self.kpool, self.idx_dim)
                gv = self.comp_v(grp)
                gg = self.comp_g(grp) + self.comp_ape
                pooled = self.comp_norm((gv * gg.softmax(dim=1)).sum(dim=1))
                g_cos = cos[0 : n_groups * self.kpool : self.kpool]
                g_sin = sin[0 : n_groups * self.kpool : self.kpool]
                pk_p, pk_r = pooled.split([self.idx_dim - self.rope, self.rope], dim=-1)
                pk = torch.cat([pk_p, apply_interleaved_rope(pk_r, g_cos, g_sin)], dim=-1)
                w = self.idx_w(x) * (self.idx_heads ** -0.5) * (self.idx_dim ** -0.5)
                sc = (w.unsqueeze(-1) * F.relu(torch.einsum("shd,gd->shg", iq, pk))).sum(dim=1)
                prior_budget = max(0, self.topk - self.kpool)
                picks = []
                for qi in range(s):
                    own_g = qi // self.kpool
                    row_s = sc[qi].clone()
                    row_s[own_g:] = -float("inf")
                    valid_g = min(own_g, prior_budget // self.kpool)
                    idx_list: list[int] = []
                    if valid_g > 0:
                        topg = torch.topk(row_s, k=valid_g).indices.tolist()
                        for g in topg:
                            idx_list.extend(range(g * self.kpool, (g + 1) * self.kpool))
                    for p_tok in range(own_g * self.kpool, qi + 1):
                        idx_list.append(p_tok)
                    picks.append(idx_list)
                selected = torch.full((s, max(len(r) for r in picks)), -1, dtype=torch.long)
                for qi, r in enumerate(picks):
                    selected[qi, : len(r)] = torch.tensor(r, dtype=torch.long)

        scale = self.qk_dim ** -0.5
        out = torch.zeros(s, self.q_heads, self.v_dim)
        ctx_len = tkv - s if ext_kv is not None else 0
        for qi in range(s):
            if selected is not None:
                idxs = selected[qi]
                valid = idxs >= 0
                if ext_kv is not None:
                    # ext_topk lists target positions + causal block positions
                    blk = torch.arange(ctx_len, ctx_len + qi + 1)
                    idxs = torch.cat([idxs[valid], blk])
                else:
                    idxs = idxs[valid]
            elif self.sliding_window is not None:
                lo = max(0, ctx_len + qi - self.sliding_window + 1)
                idxs = torch.arange(lo, ctx_len + qi + 1)
            else:
                idxs = torch.arange(0, ctx_len + qi + 1)
            ks = k_full[idxs]  # [K, H, D]
            vs = v_all[idxs]
            logits = torch.einsum("hd,khd->hk", q_full[qi], ks) * scale
            logits = torch.cat([logits, self.sinks.unsqueeze(-1)], dim=-1)
            probs = torch.softmax(logits, dim=-1)[..., :-1]
            out[qi] = torch.einsum("hk,khd->hd", probs, vs)

        gate = torch.sigmoid(self.linear_gate(x).view(s, self.q_heads, self.v_dim))
        return self.o_proj((out * gate).flatten(1)), (c_kv, k_rope), selected


class ToyLatentMoE(nn.Module):
    def __init__(self, hidden: int, latent: int, inter: int, experts: int = 32, topk: int = 4, limit: float = 10.0, scale: float = 3.998):
        super().__init__()
        self.experts, self.topk, self.limit, self.scale = experts, topk, limit, scale
        self.gate_w = nn.Parameter(torch.randn(experts, hidden) * 0.02)
        self.e_bias = nn.Parameter(torch.randn(experts) * 0.01)
        self.pre_proj = nn.Linear(hidden, latent, bias=False)
        self.post_proj = nn.Linear(latent, hidden, bias=False)
        self.gu = nn.Parameter(torch.randn(experts, 2 * inter, latent) * 0.03)
        self.dn = nn.Parameter(torch.randn(experts, latent, inter) * 0.03)
        self.sh_g = nn.Linear(hidden, inter, bias=False)
        self.sh_u = nn.Linear(hidden, inter, bias=False)
        self.sh_d = nn.Linear(inter, hidden, bias=False)
        self.combine_norm = RMSNormF32(hidden, eps=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.shape[0]
        scores = torch.sigmoid(F.linear(x.float(), self.gate_w.float()))
        choice = scores + self.e_bias.float()
        idx = torch.topk(choice, k=self.topk, dim=-1).indices
        w = scores.gather(1, idx)
        w = (w / (w.sum(-1, keepdim=True) + 1e-20)) * self.scale
        zin = self.pre_proj(x)
        zout = torch.zeros_like(zin)
        for ti in range(s):
            for ki in range(self.topk):
                e = int(idx[ti, ki].item())
                g, u = F.linear(zin[ti], self.gu[e]).chunk(2, dim=-1)
                g = g.clamp(max=self.limit)
                u = u.clamp(-self.limit, self.limit)
                zout[ti] += w[ti, ki] * F.linear(F.silu(g) * u, self.dn[e])
        routed = self.post_proj(zout)
        shared = self.sh_d(F.silu(self.sh_g(x)) * self.sh_u(x))
        return self.combine_norm(routed + shared)


class ToyDFly21(nn.Module):
    def __init__(self, hidden: int, vocab: int, rank: int = 32, lc_inter: int = 128, block_size: int = 8):
        super().__init__()
        self.block_size = block_size
        self.enorm = RMSNormF32(hidden, eps=1e-5)
        self.hnorm = RMSNormF32(hidden, eps=1e-5)
        self.eh_proj = nn.Linear(2 * hidden, hidden, bias=False)
        self.gate = nn.Parameter(torch.randn(hidden) * 0.1)
        self.gate1 = nn.Parameter(torch.randn(hidden) * 0.01)
        self.gate2 = nn.Parameter(torch.randn(hidden) * 0.01)
        self.layer_norm = RMSNormF32(hidden, eps=1e-5)
        self.attn = ToyMLA(hidden, 4, 128, 128, 64, 32, 64, 1e7, (6, 5, 5))
        self.post_proj_norm = RMSNormF32(hidden, eps=1e-5)
        self.final_norm = RMSNormF32(hidden, eps=1e-5)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.lc_hnorm = RMSNormF32(hidden, eps=1e-5)
        self.lc_enorm = RMSNormF32(hidden, eps=1e-5)
        self.lc_g = nn.Linear(2 * hidden, lc_inter, bias=False)
        self.lc_u = nn.Linear(2 * hidden, lc_inter, bias=False)
        self.lc_d = nn.Linear(lc_inter, rank, bias=False)
        self.lc_out = nn.Linear(rank, vocab, bias=False)
        self.slot_scale = nn.Parameter(torch.linspace(0.9, 1.3, block_size - 1))
        self.conf = nn.Linear(hidden + rank, 1, bias=True)

    def forward(
        self, embed: nn.Embedding, anchor_id: int, mask_id: int, target_h: torch.Tensor,
        ctx_kv: tuple[torch.Tensor, torch.Tensor], ctx_pos: int, topk: torch.Tensor,
    ) -> dict:
        ids = torch.tensor([anchor_id] + [mask_id] * (self.block_size - 1), dtype=torch.long)
        x = embed(ids).float()
        f = self.eh_proj(torch.cat([self.enorm(x[0]), self.hnorm(target_h.float())], dim=-1))
        x[0] = x[0] + self.gate * f
        x[1] = x[1] + self.gate1 * f
        x[2] = x[2] + self.gate2 * f
        pos = torch.arange(ctx_pos, ctx_pos + self.block_size)
        pos3d = pos.unsqueeze(0).expand(3, -1)
        attn_out, _, _ = self.attn(self.layer_norm(x), pos3d, ext_kv=ctx_kv, ext_topk=topk)
        h = self.final_norm(x + self.post_proj_norm(attn_out))
        base_logits = self.lm_head(h)
        drafts, confs = [], []
        prev_tok = anchor_id
        for s in range(1, self.block_size):
            e_prev = embed(torch.tensor(prev_tok)).float()
            z = torch.cat([self.lc_hnorm(h[s]), self.lc_enorm(e_prev)], dim=-1)
            u = self.lc_d(F.silu(self.lc_g(z)) * self.lc_u(z))
            logits = base_logits[s] + self.slot_scale[s - 1] * self.lc_out(u)
            prev_tok = int(logits.argmax().item())
            drafts.append(prev_tok)
            confs.append(float(torch.sigmoid(self.conf(torch.cat([h[s], u], dim=-1))).item()))
        return {"drafts": drafts, "confs": confs, "base_logits_s1": base_logits[1].detach().tolist()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    H, V, L, I = 256, 512, 128, 128
    tok_ids = [3, 17, 42, 7, 19, 88, 12, 5, 9]
    S = len(tok_ids)
    pos3d = torch.arange(S).unsqueeze(0).expand(3, -1)
    ple_mask = torch.ones(S, dtype=torch.bool)

    embed = nn.Embedding(V, H)
    engram = ToyEngram(H, head_dim=32, n_heads=4, hc_mult=4, seed=0, layer_id_1b=2)
    l0_ahc, l0_fhc = ToyIHC(H), ToyIHC(H)
    l0_in_norm, l0_post_attn, l0_post_norm = RMSNormF32(H), RMSNormF32(H), RMSNormF32(H)
    l0_mla = ToyMLA(H, 4, 128, 128, 64, 32, 64, 1e7, (6, 5, 5), with_indexer=True, idx_heads=4, idx_dim=64, kpool=4, topk=8)
    l0_g, l0_u, l0_d = nn.Linear(H, I, bias=False), nn.Linear(H, I, bias=False), nn.Linear(I, H, bias=False)
    l0_post_fc2 = RMSNormF32(H)

    l1_ahc, l1_fhc = ToyIHC(H), ToyIHC(H)
    l1_in_norm, l1_post_attn, l1_post_norm = RMSNormF32(H), RMSNormF32(H), RMSNormF32(H)
    l1_mla = ToyMLA(H, 8, 128, 128, 64, 32, 64, 1e4, (6, 5, 5), sliding_window=512)
    l1_moe = ToyLatentMoE(H, L, I, experts=32, topk=4)

    hc_head = ToyIHCHead(H)
    final_norm = RMSNormF32(H)
    lm_head = nn.Linear(H, V, bias=False)
    dfly = ToyDFly21(H, V, rank=32, lc_inter=128, block_size=8)

    with torch.no_grad():
        x = embed(torch.tensor(tok_ids))
        streams = x.unsqueeze(1).expand(-1, 4, -1).clone()

        # L0 dense + DSA
        post, xin = l0_ahc(streams)
        a0, kv0, sel0 = l0_mla(l0_in_norm(xin), pos3d)
        streams = streams + post.unsqueeze(-1) * l0_post_attn(a0).unsqueeze(1)
        post, xin = l0_fhc(streams)
        h_m = l0_post_norm(xin)
        m0 = l0_post_fc2(l0_d(F.silu(l0_g(h_m)) * l0_u(h_m)))
        streams = streams + post.unsqueeze(-1) * m0.unsqueeze(1)

        # L1 Engram + SWA + LatentMoE
        streams = streams + engram(streams, tok_ids, ple_mask)
        post, xin = l1_ahc(streams)
        a1, _, _ = l1_mla(l1_in_norm(xin), pos3d)
        streams = streams + post.unsqueeze(-1) * l1_post_attn(a1).unsqueeze(1)
        post, xin = l1_fhc(streams)
        m1 = l1_moe(l1_post_norm(xin))
        streams = streams + post.unsqueeze(-1) * m1.unsqueeze(1)

        final_h = final_norm(hc_head(streams))
        logits = lm_head(final_h)
        argmax_ids = logits.argmax(-1).tolist()

        dfly_topk = torch.arange(S).unsqueeze(0).expand(8, -1)
        dfly_out = dfly(embed, tok_ids[-1], 0, final_h[-1], kv0, S, dfly_topk)

    assert len(argmax_ids) == S and all(math.isfinite(v) for v in logits[-1].tolist())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema": "hy_v4_flash_oracle_v1",
        "dims": {"H": H, "V": V, "L": L, "I": I, "E": 32, "K": 4, "S": S},
        "tokens": tok_ids,
        "argmax": argmax_ids,
        "l0_indexer_tail_picks": sel0[-1].tolist() if sel0 is not None else [],
        "dfly_drafts": dfly_out["drafts"],
        "dfly_confs": dfly_out["confs"],
    }
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"OK: wrote {args.out} argmax={argmax_ids} dfly_drafts={dfly_out['drafts']}")


if __name__ == "__main__":
    main()
