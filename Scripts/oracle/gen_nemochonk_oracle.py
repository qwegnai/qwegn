#!/usr/bin/env python3
"""Generate deterministic 4-block WideResidual + MTP + Pixtral pack & PyTorch golden oracle."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Scripts" / "quantize"))
sys.path.insert(0, str(ROOT / "Scripts"))

from hq4 import fwht32_ortho  # noqa: E402
from hq_blocks import dequant_hq_blocks_rot, dequant_mxfp4_blockwise  # noqa: E402
from nemochonk_adapter import quantize_nemochonk_model  # noqa: E402

_H32 = torch.from_numpy(fwht32_ortho(np.eye(32, dtype=np.float32)).copy())


def _rot_f16(x: torch.Tensor) -> torch.Tensor:
    return (x.float().view(*x.shape[:-1], -1, 32) @ _H32).reshape_as(x).to(torch.float16).float()


def _rot_linear(x: torch.Tensor, w_rot: torch.Tensor) -> torch.Tensor:
    return F.linear(_rot_f16(x), w_rot)


def make_oracle_params() -> dict:
    return {
        "dim": 64,
        "n_layers": 7,
        "head_dim": 32,
        "hidden_dim": 128,
        "n_heads": 2,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 256,
        "tied_embeddings": False,
        "max_position_embeddings": 1024,
        "nope": "nope",
        "dsa": {"topk": 16, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6},
        "moe": {
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "routed_scale": 3.16,
            "expert_hidden_dim": 64,
            "num_shared_experts": 1,
            "expert_latent_dim": 64,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "router_bias_space": "score",
        },
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "spatial_merge_size": 2,
            "hidden_size": 64,
            "num_channels": 3,
            "image_size": 28,
            "max_image_size": 28,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": True,
            "adapter_bias": False,
            "projector_gelu_tanh_approximate": True,
        },
        "mtp": {"n_layers": 1, "depth": 3, "norm_strategy": "megatron", "shortcut_moe": True},
        "hybrid_layer_pattern": "M-ME*EM",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 32,
            "v_head_dim": 32,
            "conv_kernel_size": 4,
            "num_householder": 2,
        },
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
    }


def _populate_checkpoint(params: dict, seed: int = 2026) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    h, v = params["dim"], params["vocab_size"]
    hd, nh_q, nh_kv = params["head_dim"], params["n_heads"], params["n_kv_heads"]
    dense_i = params["hidden_dim"]
    gdp = params["gdp"]
    n_h, n_vh = gdp["num_householder"], gdp["n_v_heads"]
    qk_d, v_d, k_conv = gdp["qk_head_dim"], gdp["v_head_dim"], gdp["conv_kernel_size"]
    qk_c, v_c = gdp["n_qk_heads"] * qk_d, n_vh * v_d
    idx_h, idx_d = params["dsa"]["n_heads"], params["dsa"]["head_dim"]
    e, moe_i, lat = params["moe"]["num_experts"], params["moe"]["expert_hidden_dim"], params["moe"]["expert_latent_dim"]
    t: dict[str, torch.Tensor] = {}

    def bf(shape, std=0.02):
        return (torch.randn(shape, generator=g, dtype=torch.float32) * std).to(torch.bfloat16)

    def ones_bf(shape):
        return (torch.ones(shape, dtype=torch.float32) + torch.randn(shape, generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    t["tok_embeddings.weight"] = bf((v, h), 0.08)
    t["wide_residual_readout.read_logit"] = bf((3,), 0.3)
    t["norm.weight"] = ones_bf((h,))
    t["output.weight"] = bf((v, h), 0.025)

    def add_conn(p: str):
        t[f"{p}.reader.read_logit"] = bf((3,), 0.3)
        t[f"{p}.writer.write_logit"] = bf((3,), 0.3)
        t[f"{p}.writer.discount.retention_logit"] = bf((3,), 0.5)

    def add_gdp(p: str):
        t[f"{p}.attention.wq.weight"] = bf((qk_c, h))
        t[f"{p}.attention.wk.weight"] = bf((n_h * qk_c, h))
        t[f"{p}.attention.wv.weight"] = bf((n_h * v_c, h))
        t[f"{p}.attention.wo_gate.weight"] = bf((v_c, h))
        t[f"{p}.attention.q_conv1d.weight"] = bf((qk_c, k_conv), 0.1)
        t[f"{p}.attention.k_conv1d.weight"] = bf((n_h * qk_c, k_conv), 0.1)
        t[f"{p}.attention.v_conv1d.weight"] = bf((n_h * v_c, k_conv), 0.1)
        t[f"{p}.attention.w_decay.weight"] = bf((n_vh, h))
        t[f"{p}.attention.w_beta.weight"] = bf((n_vh * n_h, h))
        t[f"{p}.attention.decay.A_log"] = (torch.randn((n_vh,), generator=g) * 0.2 - 1.5).to(torch.bfloat16)
        t[f"{p}.attention.decay.dt_bias"] = bf((n_vh,), 0.1)
        t[f"{p}.attention.o_norm.weight"] = ones_bf((v_c,))
        t[f"{p}.attention.wo.weight"] = bf((h, v_c))

    def add_smqa(p: str):
        t[f"{p}.attention.wq.weight"] = bf((nh_q * hd, h))
        t[f"{p}.attention.wk.weight"] = bf((nh_kv * hd, h))
        t[f"{p}.attention.wv.weight"] = bf((nh_kv * hd, h))
        t[f"{p}.attention.wo.weight"] = bf((h, nh_q * hd))
        t[f"{p}.attention.indexer.q_input_norm.weight"] = ones_bf((h,))
        t[f"{p}.attention.indexer.q_input_norm.bias"] = bf((h,), 0.02)
        t[f"{p}.attention.indexer.wq_b.weight"] = bf((idx_h * idx_d, h))
        t[f"{p}.attention.indexer.wk.weight"] = bf((idx_d, h))
        t[f"{p}.attention.indexer.weights_proj.weight"] = bf((idx_h, h))
        t[f"{p}.attention.indexer.k_norm.weight"] = ones_bf((idx_d,))
        t[f"{p}.attention.indexer.k_norm.bias"] = bf((idx_d,), 0.02)

    def add_moe(p: str, sc_logit: bool):
        if sc_logit:
            t[f"{p}.shortcut_moe_reader.read_logit"] = bf((3,), 0.3)
        t[f"{p}.shortcut_moe_pre_norm.weight"] = ones_bf((h,))
        t[f"{p}.gate.weight"] = bf((e, h), 0.1)
        t[f"{p}.router_biases"] = torch.randn((e,), generator=g, dtype=torch.float32) * 0.05
        t[f"{p}.routed_expert_down_proj.weight"] = bf((lat, h))
        t[f"{p}.routed_expert_norm.weight"] = ones_bf((lat,))
        t[f"{p}.routed_expert_up_proj.weight"] = bf((h, lat))
        t[f"{p}.shared_experts.w1.weight"] = bf((moe_i, h))
        t[f"{p}.shared_experts.w2.weight"] = bf((h, moe_i))
        for ei in range(e):
            t[f"{p}.experts.{ei}.w1.weight"] = torch.randint(0, 256, (moe_i, lat // 2), generator=g, dtype=torch.uint8)
            t[f"{p}.experts.{ei}.w1.weight_scale"] = torch.randint(119, 124, (moe_i, lat // 32), generator=g, dtype=torch.uint8)
            t[f"{p}.experts.{ei}.w2.weight"] = torch.randint(0, 256, (lat, moe_i // 2), generator=g, dtype=torch.uint8)
            t[f"{p}.experts.{ei}.w2.weight_scale"] = torch.randint(119, 124, (lat, moe_i // 32), generator=g, dtype=torch.uint8)

    # Pattern "M-ME*EM": (0=GDP,1=Dense), (2=GDP+MoE), (4=SMQA+MoE), (6=GDP)
    add_conn("layers.0.attention_connection")
    t["layers.0.attention_norm.weight"] = ones_bf((h,))
    add_gdp("layers.0")
    add_conn("layers.1.ffn_connection")
    t["layers.1.ffn_norm.weight"] = ones_bf((h,))
    t["layers.1.ffn.ffn.w1.weight"] = bf((dense_i, h))
    t["layers.1.ffn.ffn.w2.weight"] = bf((h, dense_i))

    for li, is_smqa in ((2, False), (4, True)):
        add_conn(f"layers.{li}.attention_connection")
        t[f"layers.{li}.attention_norm.weight"] = ones_bf((h,))
        (add_smqa if is_smqa else add_gdp)(f"layers.{li}")
        add_conn(f"layers.{li}.ffn_connection")
        t[f"layers.{li}.ffn_norm.weight"] = ones_bf((h,))
        add_moe(f"layers.{li}", True)

    add_conn("layers.6.attention_connection")
    t["layers.6.attention_norm.weight"] = ones_bf((h,))
    add_gdp("layers.6")

    t["mtp_norm_e.weight"] = ones_bf((h,))
    t["mtp_norm_h.weight"] = ones_bf((h,))
    t["mtp_norm.weight"] = ones_bf((h,))
    t["mtp_linear.weight"] = bf((h, 2 * h))
    t["mtp_layers.0.attention_norm.weight"] = ones_bf((h,))
    t["mtp_layers.0.ffn_norm.weight"] = ones_bf((h,))
    add_smqa("mtp_layers.0")
    add_moe("mtp_layers.0", False)

    vd, vm = 64, 128
    t["vision_encoder.patch_conv.weight"] = bf((vd, 3, 14, 14), 0.03)
    t["vision_encoder.ln_pre.weight"] = ones_bf((vd,))
    t["vision_encoder.transformer.layers.0.attention_norm.weight"] = ones_bf((vd,))
    t["vision_encoder.transformer.layers.0.attention.wq.weight"] = bf((vd, vd))
    t["vision_encoder.transformer.layers.0.attention.wk.weight"] = bf((vd, vd))
    t["vision_encoder.transformer.layers.0.attention.wv.weight"] = bf((vd, vd))
    t["vision_encoder.transformer.layers.0.attention.wo.weight"] = bf((vd, vd))
    t["vision_encoder.transformer.layers.0.ffn_norm.weight"] = ones_bf((vd,))
    t["vision_encoder.transformer.layers.0.feed_forward.w1.weight"] = bf((vm, vd))
    t["vision_encoder.transformer.layers.0.feed_forward.w2.weight"] = bf((vd, vm))
    t["vision_encoder.transformer.layers.0.feed_forward.w3.weight"] = bf((vm, vd))
    t["pre_mm_projector_norm.weight"] = ones_bf((vd,))
    t["patch_merger.merging_layer.weight"] = bf((vd, 4 * vd))
    t["vision_language_adapter.w_in.weight"] = bf((h, vd))
    t["vision_language_adapter.w_out.weight"] = bf((h, h))
    return t


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()


def _bf(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def _f16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float16).float()


def _clamped_relu2(x: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.relu(scale * torch.tanh(x.float() / scale)).square()


class MiniReferenceModel:
    def __init__(self, params: dict, t: dict[str, torch.Tensor], *, weights_rotated: bool = False):
        self.p = params
        self.t = t
        self.f = {k: v.float() if v.dtype != torch.uint8 else v for k, v in t.items()}
        self.weights_rotated = weights_rotated
        self.h = params["dim"]
        self.eps = params["norm_eps"]
        self.max_forget = params["residual"]["wide_residual"]["retention"]["max_forget"]
        self.clamp_scale = params["squared_relu_tanh_clamp_scale"]

    def _rlin(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if not self.weights_rotated:
            w = (w.float().view(w.shape[0], -1, 32) @ _H32).reshape_as(w)
        return F.linear(_rot_f16(x), w)

    def _read_normed(self, streams: torch.Tensor, read_logit: torch.Tensor, norm_w: torch.Tensor) -> torch.Tensor:
        w = torch.sigmoid(read_logit)
        mix = (streams * w.view(1, 3, 1)).sum(dim=1)
        return _bf(_rms_norm(mix, norm_w, self.eps))

    def _write_streams(self, streams: torch.Tensor, upd: torch.Tensor, pfx: str) -> torch.Tensor:
        wr = 2.0 * torch.sigmoid(self.f[f"{pfx}.writer.write_logit"]).view(1, 3, 1)
        ret = (1.0 - self.max_forget * torch.sigmoid(-self.f[f"{pfx}.writer.discount.retention_logit"])).view(1, 3, 1)
        return streams * ret + _bf(upd).unsqueeze(1) * wr

    def _run_gdp(self, x: torch.Tensor, pfx: str, conv_state: torch.Tensor, ssm_state: torch.Tensor) -> torch.Tensor:
        g = self.p["gdp"]
        nqk, nv, qkd, vd, ck, nh = g["n_qk_heads"], g["n_v_heads"], g["qk_head_dim"], g["v_head_dim"], g["conv_kernel_size"], g["num_householder"]
        q_dim = nqk * qkd
        k_dim = nqk * nh * qkd
        v_dim = nv * nh * vd
        wqkv_w = torch.cat([self.f[f"{pfx}.wq.weight"], self.f[f"{pfx}.wk.weight"], self.f[f"{pfx}.wv.weight"]], dim=0)
        qkv_raw = _bf(self._rlin(x, wqkv_w))
        z = _bf(self._rlin(x, self.f[f"{pfx}.wo_gate.weight"]))
        conv_w = torch.cat([self.f[f"{pfx}.q_conv1d.weight"], self.f[f"{pfx}.k_conv1d.weight"], self.f[f"{pfx}.v_conv1d.weight"]], dim=0)
        decay_logits = _bf(F.linear(x, self.f[f"{pfx}.w_decay.weight"]))
        beta_logits = _bf(F.linear(x, self.f[f"{pfx}.w_beta.weight"]))
        neg_exp_a = -torch.exp(self.f[f"{pfx}.decay.A_log"])
        dt_bias = self.f[f"{pfx}.decay.dt_bias"]
        q_scale = qkd ** -0.5

        outs = []
        for row in range(x.shape[0]):
            conv_buf = _bf(torch.cat([conv_state[:, 1:], qkv_raw[row : row + 1].T], dim=1))
            conv_state.copy_(conv_buf)
            silu_qkv = _bf(F.silu((conv_buf * conv_w).sum(dim=1)))
            q_vec, k_vec, v_vec = torch.split(silu_qkv, [q_dim, k_dim, v_dim])
            q_h = q_vec.view(nqk, qkd)
            k_h = k_vec.view(nqk, nh, qkd)
            v_h = v_vec.view(nv, nh, vd)

            sp = F.softplus(decay_logits[row] + dt_bias, threshold=20.0)
            dec = torch.exp(neg_exp_a * sp).view(nv, 1, 1)
            ssm_state.mul_(dec)

            b_row = torch.sigmoid(beta_logits[row]).view(nv, nh)
            for u in range(nh):
                ku = F.normalize(k_h[:, u, :], dim=-1, eps=1e-6)
                pred = torch.einsum("hvk,hk->hv", ssm_state, ku)
                delta = b_row[:, u : u + 1] * (v_h[:, u, :] - pred)
                ssm_state.add_(torch.einsum("hv,hk->hvk", delta, ku))

            qn = F.normalize(q_h, dim=-1, eps=1e-6) * q_scale
            o_h = torch.einsum("hvk,hk->hv", ssm_state, qn).reshape(nv * vd)
            outs.append(o_h)
        o_flat = torch.stack(outs, dim=0)
        gated = (o_flat * F.silu(z)).view(-1, nv, vd)
        normed = _rms_norm(gated, self.f[f"{pfx}.o_norm.weight"].view(1, nv, vd), self.eps).reshape(-1, nv * vd)
        return _bf(self._rlin(normed, self.f[f"{pfx}.wo.weight"]))

    def _run_smqa(self, x: torch.Tensor, pfx: str, kv_cache: dict) -> torch.Tensor:
        nq, hd = self.p["n_heads"], self.p["head_dim"]
        idx_h, idx_d, topk = self.p["dsa"]["n_heads"], self.p["dsa"]["head_dim"], self.p["dsa"]["topk"]
        idx_eps = self.p["dsa"]["norm_eps"]
        q = _bf(self._rlin(x, self.f[f"{pfx}.wq.weight"])).view(x.shape[0], nq, hd)
        k_new = _bf(self._rlin(x, self.f[f"{pfx}.wk.weight"]))
        v_new = _bf(self._rlin(x, self.f[f"{pfx}.wv.weight"]))

        q_in = F.layer_norm(x, (self.h,), self.f[f"{pfx}.indexer.q_input_norm.weight"], self.f[f"{pfx}.indexer.q_input_norm.bias"], idx_eps)
        idx_q = _bf(self._rlin(q_in, self.f[f"{pfx}.indexer.wq_b.weight"])).view(x.shape[0], idx_h, idx_d)
        idx_k_raw = _bf(F.linear(x, self.f[f"{pfx}.indexer.wk.weight"]))
        idx_k_new = _f16(F.layer_norm(idx_k_raw, (idx_d,), self.f[f"{pfx}.indexer.k_norm.weight"], self.f[f"{pfx}.indexer.k_norm.bias"], idx_eps))
        idx_w = _bf(F.linear(x, self.f[f"{pfx}.indexer.weights_proj.weight"])) * ((idx_d * idx_h) ** -0.5)

        pos0 = kv_cache["k"].shape[0]
        kv_cache["k"] = torch.cat([kv_cache["k"], _f16(k_new)], dim=0)
        kv_cache["v"] = torch.cat([kv_cache["v"], _f16(v_new)], dim=0)
        kv_cache["idx_k"] = torch.cat([kv_cache["idx_k"], idx_k_new], dim=0)

        k_all, v_all, ik_all = kv_cache["k"], kv_cache["v"], kv_cache["idx_k"]
        scale = hd ** -0.5
        outs = []
        for r in range(x.shape[0]):
            pos = pos0 + r
            valid_k = k_all[: pos + 1]
            valid_v = v_all[: pos + 1]
            if pos + 1 > topk:
                scores = (torch.relu(torch.einsum("hd,jd->hj", idx_q[r], ik_all[: pos + 1])) * idx_w[r].unsqueeze(1)).sum(dim=0)
                sel = torch.topk(scores, k=topk).indices
                valid_k = valid_k[sel]
                valid_v = valid_v[sel]
            logits = torch.einsum("qd,jd->qj", q[r], valid_k) * scale
            probs = torch.softmax(logits, dim=-1)
            outs.append(torch.einsum("qj,jd->qd", probs, valid_v).reshape(nq * hd))
        return _bf(self._rlin(torch.stack(outs, dim=0), self.f[f"{pfx}.wo.weight"]))

    def _run_moe_parts(self, shared_in: torch.Tensor, routed_in: torch.Tensor, pfx: str) -> tuple[torch.Tensor, torch.Tensor]:
        k_top = self.p["moe"]["num_experts_per_tok"]
        routed_scale = self.p["moe"]["routed_scale"]

        scores = torch.sigmoid(F.linear(routed_in, self.f[f"{pfx}.gate.weight"]))
        top_ids = torch.topk(scores + self.f[f"{pfx}.router_biases"].unsqueeze(0), k=k_top, dim=-1).indices
        top_w = scores.gather(1, top_ids)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True) * routed_scale

        lat_x = _bf(self._rlin(routed_in, self.f[f"{pfx}.routed_expert_down_proj.weight"]))
        comb = torch.zeros_like(lat_x)
        for row in range(routed_in.shape[0]):
            for slot in range(k_top):
                eid = int(top_ids[row, slot].item())
                w1 = dequant_mxfp4_blockwise(self.t[f"{pfx}.experts.{eid}.w1.weight"], self.t[f"{pfx}.experts.{eid}.w1.weight_scale"])
                w2 = dequant_mxfp4_blockwise(self.t[f"{pfx}.experts.{eid}.w2.weight"], self.t[f"{pfx}.experts.{eid}.w2.weight_scale"])
                act = _bf(_clamped_relu2(_bf(F.linear(lat_x[row : row + 1], w1)), self.clamp_scale))
                comb[row] += top_w[row, slot] * _bf(F.linear(act, w2))[0]
        routed_out = _bf(self._rlin(_rms_norm(comb, self.f[f"{pfx}.routed_expert_norm.weight"], self.eps), self.f[f"{pfx}.routed_expert_up_proj.weight"]))
        sh_act = _clamped_relu2(_bf(self._rlin(shared_in, self.f[f"{pfx}.shared_experts.w1.weight"])), self.clamp_scale)
        sh_out = _bf(self._rlin(sh_act, self.f[f"{pfx}.shared_experts.w2.weight"]))
        return routed_out, sh_out

    def _run_moe(self, shared_in: torch.Tensor, routed_in: torch.Tensor, pfx: str) -> torch.Tensor:
        routed_out, sh_out = self._run_moe_parts(shared_in, routed_in, pfx)
        return routed_out + sh_out

    def new_state(self) -> dict:
        g = self.p["gdp"]
        qkv_c = g["n_qk_heads"] * g["qk_head_dim"] + g["n_qk_heads"] * g["num_householder"] * g["qk_head_dim"] + g["n_v_heads"] * g["num_householder"] * g["v_head_dim"]
        conv_k = g["conv_kernel_size"]
        return {
            "gdp": {li: (torch.zeros((qkv_c, conv_k)), torch.zeros((g["n_v_heads"], g["v_head_dim"], g["qk_head_dim"]))) for li in (0, 2, 6)},
            "smqa": {4: {"k": torch.empty((0, self.p["head_dim"])), "v": torch.empty((0, self.p["head_dim"])), "idx_k": torch.empty((0, self.p["dsa"]["head_dim"]))}},
            "mtp": {"k": torch.empty((0, self.p["head_dim"])), "v": torch.empty((0, self.p["head_dim"])), "idx_k": torch.empty((0, self.p["dsa"]["head_dim"]))},
        }

    def forward(self, tokens: list[int], state: dict) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.f["tok_embeddings.weight"][torch.tensor(tokens, dtype=torch.long)]
        streams = emb.unsqueeze(1).repeat(1, 3, 1).contiguous()

        # Block 0: layers.0 (GDP) + layers.1 (Dense)
        x0 = self._read_normed(streams, self.f["layers.0.attention_connection.reader.read_logit"], self.f["layers.0.attention_norm.weight"])
        o0 = self._run_gdp(x0, "layers.0.attention", *state["gdp"][0])
        streams = self._write_streams(streams, o0, "layers.0.attention_connection")
        f1_in = self._read_normed(streams, self.f["layers.1.ffn_connection.reader.read_logit"], self.f["layers.1.ffn_norm.weight"])
        d1_act = _clamped_relu2(_bf(self._rlin(f1_in, self.f["layers.1.ffn.ffn.w1.weight"])), self.clamp_scale)
        d1_out = _bf(self._rlin(d1_act, self.f["layers.1.ffn.ffn.w2.weight"]))
        streams = self._write_streams(streams, d1_out, "layers.1.ffn_connection")

        # Block 1 & 2: layers.2 (GDP + MoE), layers.4 (SMQA + MoE)
        for li, is_smqa in ((2, False), (4, True)):
            attn_in = self._read_normed(streams, self.f[f"layers.{li}.attention_connection.reader.read_logit"], self.f[f"layers.{li}.attention_norm.weight"])
            routed_in = self._read_normed(streams, self.f[f"layers.{li}.shortcut_moe_reader.read_logit"], self.f[f"layers.{li}.shortcut_moe_pre_norm.weight"])
            a_out = self._run_smqa(attn_in, f"layers.{li}.attention", state["smqa"][li]) if is_smqa else self._run_gdp(attn_in, f"layers.{li}.attention", *state["gdp"][li])
            streams = self._write_streams(streams, a_out, f"layers.{li}.attention_connection")
            sh_in = self._read_normed(streams, self.f[f"layers.{li}.ffn_connection.reader.read_logit"], self.f[f"layers.{li}.ffn_norm.weight"])
            streams = self._write_streams(streams, self._run_moe(sh_in, routed_in, f"layers.{li}"), f"layers.{li}.ffn_connection")

        # Block 3: layers.6 (GDP only)
        x6 = self._read_normed(streams, self.f["layers.6.attention_connection.reader.read_logit"], self.f["layers.6.attention_norm.weight"])
        o6 = self._run_gdp(x6, "layers.6.attention", *state["gdp"][6])
        streams = self._write_streams(streams, o6, "layers.6.attention_connection")

        mix = (streams * torch.sigmoid(self.f["wide_residual_readout.read_logit"]).view(1, 3, 1)).sum(dim=1)
        hidden = _rms_norm(mix, self.f["norm.weight"], self.eps)
        return self._rlin(hidden, self.f["output.weight"]), _bf(hidden)

    def forward_mtp_step(self, next_tok: int, prev_hidden: torch.Tensor, state: dict) -> tuple[torch.Tensor, torch.Tensor]:
        emb = _bf(self.f["tok_embeddings.weight"][next_tok : next_tok + 1])
        cat_in = torch.cat([_rms_norm(emb, self.f["mtp_norm_e.weight"], self.eps), _rms_norm(_bf(prev_hidden).unsqueeze(0), self.f["mtp_norm_h.weight"], self.eps)], dim=-1)
        resid = _bf(self._rlin(cat_in, self.f["mtp_linear.weight"]))
        a_in = _bf(_rms_norm(resid, self.f["mtp_layers.0.attention_norm.weight"], self.eps))
        r_in = _bf(_rms_norm(resid, self.f["mtp_layers.0.shortcut_moe_pre_norm.weight"], self.eps))
        smqa_upd = self._run_smqa(a_in, "mtp_layers.0.attention", state["mtp"])
        resid = _bf(resid + smqa_upd)
        sh_in = _bf(_rms_norm(resid, self.f["mtp_layers.0.ffn_norm.weight"], self.eps))
        routed_out, sh_out = self._run_moe_parts(sh_in, r_in, "mtp_layers.0")
        resid = _bf(_bf(resid + routed_out) + sh_out)
        out_h = _rms_norm(resid, self.f["mtp_norm.weight"], self.eps)
        return self._rlin(out_h, self.f["output.weight"])[0], _bf(out_h)[0]


def _pixtral_reference(t: dict[str, torch.Tensor], params: dict) -> list[float]:
    vcfg = params["vision_encoder"]
    d, ps, merge, theta = vcfg["hidden_size"], vcfg["patch_size"], vcfg["spatial_merge_size"], vcfg["rope_theta"]
    img_sz = vcfg["image_size"]
    f = {k: v.float() for k, v in t.items()}
    img = torch.linspace(-0.5, 0.5, 3 * img_sz * img_sz, dtype=torch.float32).view(1, 3, img_sz, img_sz)
    x = F.conv2d(img, f["vision_encoder.patch_conv.weight"], stride=ps).flatten(2).transpose(1, 2)[0]
    gh, gw = img_sz // ps, img_sz // ps
    x = _rms_norm(x, f["vision_encoder.ln_pre.weight"], 1e-5)

    p = "vision_encoder.transformer.layers.0"
    n_h = vcfg["num_attention_heads"]
    hd = d // n_h
    n_tok = gh * gw
    nx = _rms_norm(x, f[f"{p}.attention_norm.weight"], 1e-5)
    q = F.linear(nx, f[f"{p}.attention.wq.weight"]).view(n_tok, n_h, hd)
    k = F.linear(nx, f[f"{p}.attention.wk.weight"]).view(n_tok, n_h, hd)
    v = F.linear(nx, f[f"{p}.attention.wv.weight"]).view(n_tok, n_h, hd)

    pos_y = torch.arange(gh).repeat_interleave(gw).float()
    pos_x = torch.arange(gw).repeat(gh).float()
    quarter = hd // 4
    inv_h = 1.0 / (theta ** (torch.arange(0, quarter).float() * 4.0 / hd))
    inv_w = 1.0 / (theta ** ((torch.arange(0, quarter).float() * 4.0 + 2.0) / hd))
    angles = torch.cat([pos_y[:, None] * inv_h[None, :], pos_x[:, None] * inv_w[None, :]], dim=-1)
    cos, sin = torch.cos(angles).unsqueeze(1), torch.sin(angles).unsqueeze(1)

    def apply_rope(u):
        u0, u1 = u[..., 0::2], u[..., 1::2]
        return torch.stack([u0 * cos - u1 * sin, u0 * sin + u1 * cos], dim=-1).flatten(-2)

    q, k = apply_rope(q), apply_rope(k)
    attn_scores = torch.einsum("ihd,jhd->hij", q, k) * (hd ** -0.5)
    attn_out = torch.einsum("hij,jhd->ihd", torch.softmax(attn_scores, dim=-1), v).reshape(n_tok, d)
    x = x + F.linear(attn_out, f[f"{p}.attention.wo.weight"])
    fn = _rms_norm(x, f[f"{p}.ffn_norm.weight"], 1e-5)
    ff = F.linear(F.silu(F.linear(fn, f[f"{p}.feed_forward.w1.weight"])) * F.linear(fn, f[f"{p}.feed_forward.w3.weight"]), f[f"{p}.feed_forward.w2.weight"])
    x = x + ff

    x = _rms_norm(x, f["pre_mm_projector_norm.weight"], 1e-5)
    merged = x.view(gh // merge, merge, gw // merge, merge, d).permute(0, 2, 4, 1, 3).reshape(-1, d * merge * merge)
    proj = F.linear(merged, f["patch_merger.merging_layer.weight"])
    adap = F.gelu(F.linear(proj, f["vision_language_adapter.w_in.weight"]), approximate="tanh")
    patches = img[0].view(3, gh, ps, gw, ps).permute(1, 3, 0, 2, 4).reshape(n_tok, 3 * ps * ps).flatten().tolist()
    return patches, F.linear(adap, f["vision_language_adapter.w_out.weight"]).flatten().tolist()


def generate(out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir, pack_dir = out_dir / "src", out_dir / "pack"
    src_dir.mkdir()

    params = make_oracle_params()
    (src_dir / "params.json").write_text(json.dumps(params, indent=2))
    (src_dir / "tekken.json").write_text(json.dumps({
        "config": {"pattern": ".+", "num_vocab_tokens": 256, "default_vocab_size": 256, "default_num_special_tokens": 32, "version": "v15"},
        "vocab": [{"rank": i, "token_bytes": "YQ==", "token_str": f"t{i}"} for i in range(224)],
        "special_tokens": [{"rank": i, "token_str": s, "is_control": True} for i, s in enumerate(["<unk>", "<s>", "</s>"])],
    }))
    tensors = _populate_checkpoint(params, seed=2027)
    save_file(tensors, str(src_dir / "consolidated-00001-of-00001.safetensors"))
    (src_dir / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in tensors}})
    )
    quantize_nemochonk_model(src_dir, pack_dir, dense_quant="hq8_g32")

    # Evaluate PyTorch oracle on the exact packed QWP1 weights (HQ8 dequantized + verbatim MXFP4)
    # while checking BF16->HQ8 fidelity via cosine similarity > 0.999.
    from verify import read_header
    from shvq import dequant_any_blocks

    hdr, _ = read_header(pack_dir / "model.qwp")
    deq_t = dict(tensors)
    with (pack_dir / "model.qwp").open("rb") as f:
        def ld_hq8(qwp_name: str) -> torch.Tensor:
            e = hdr["tensors"][qwp_name]
            n, k = e["shape"]
            blk = 36
            f.seek(e["hq4_off"])
            raw = np.frombuffer(f.read(n * (k // 32) * blk), dtype=np.uint8)
            arr = dequant_hq_blocks_rot(raw.reshape(n, k // 32, blk), bits=8, group=32, is_m5=False, f16_round=False).copy()
            return torch.from_numpy(arr)

        deq_t["output.weight"] = ld_hq8("lm_head.weight")
        deq_t["layers.1.ffn.ffn.w1.weight"] = ld_hq8("model.layers.0.mlp.w1.weight")
        deq_t["layers.1.ffn.ffn.w2.weight"] = ld_hq8("model.layers.0.mlp.w2.weight")
        deq_t["mtp_linear.weight"] = ld_hq8("mtp.linear.weight")
        for src_p, bi in (("layers.0", 0), ("layers.2", 1), ("layers.6", 3)):
            w = ld_hq8(f"model.layers.{bi}.gdp.wqkv_gate.weight")
            q, k, v, g = torch.split(w, [64, 128, 128, 64], dim=0)
            deq_t[f"{src_p}.attention.wq.weight"] = q
            deq_t[f"{src_p}.attention.wk.weight"] = k
            deq_t[f"{src_p}.attention.wv.weight"] = v
            deq_t[f"{src_p}.attention.wo_gate.weight"] = g
            deq_t[f"{src_p}.attention.wo.weight"] = ld_hq8(f"model.layers.{bi}.gdp.o_proj.weight")
        for src_p, dst_p in (("layers.4", "model.layers.2"), ("mtp_layers.0", "mtp.0")):
            w = ld_hq8(f"{dst_p}.self_attn.qkv_proj.weight")
            q, k, v = torch.split(w, [64, 32, 32], dim=0)
            deq_t[f"{src_p}.attention.wq.weight"] = q
            deq_t[f"{src_p}.attention.wk.weight"] = k
            deq_t[f"{src_p}.attention.wv.weight"] = v
            deq_t[f"{src_p}.attention.wo.weight"] = ld_hq8(f"{dst_p}.self_attn.o_proj.weight")
            deq_t[f"{src_p}.attention.indexer.wq_b.weight"] = ld_hq8(f"{dst_p}.self_attn.indexer.wq_b.weight")
        for src_p, dst_p in (("layers.2", "model.layers.1"), ("layers.4", "model.layers.2"), ("mtp_layers.0", "mtp.0")):
            deq_t[f"{src_p}.routed_expert_down_proj.weight"] = ld_hq8(f"{dst_p}.moe.routed_down_proj.weight")
            deq_t[f"{src_p}.routed_expert_up_proj.weight"] = ld_hq8(f"{dst_p}.moe.routed_up_proj.weight")
            deq_t[f"{src_p}.shared_experts.w1.weight"] = ld_hq8(f"{dst_p}.moe.shared.w1.weight")
            deq_t[f"{src_p}.shared_experts.w2.weight"] = ld_hq8(f"{dst_p}.moe.shared.w2.weight")

    orig_model = MiniReferenceModel(params, tensors, weights_rotated=False)
    model = MiniReferenceModel(params, deq_t, weights_rotated=True)
    prefill_cases = {}
    for t_len in (1, 17, 70):
        toks = [((i * 17 + 5) % 200) + 32 for i in range(t_len)]
        l_orig, _ = orig_model.forward(toks, orig_model.new_state())
        logits, _ = model.forward(toks, model.new_state())
        cos = F.cosine_similarity(l_orig[-1].unsqueeze(0), logits[-1].unsqueeze(0)).item()
        assert cos > 0.999, f"T={t_len} BF16->HQ8 cosine similarity {cos} too low"
        prefill_cases[str(t_len)] = {
            "tokens": toks,
            "last_logits": logits[-1].tolist(),
            "greedy_token": int(logits[-1].argmax().item()),
        }

    # Decode chain + MTP step 0 check across sparse boundary (> topk=16)
    st_dec = model.new_state()
    prompt_20 = [((i * 13 + 7) % 200) + 32 for i in range(20)]
    logits_p, hid_p = model.forward(prompt_20, st_dec)
    nxt = int(logits_p[-1].argmax().item())
    mtp_st = model.new_state()
    mtp_l0, _ = model.forward_mtp_step(nxt, hid_p[-1], mtp_st)
    dec_steps = []
    cur = nxt
    for s in range(4):
        l_dec, _ = model.forward([cur], st_dec)
        g_tok = int(l_dec[0].argmax().item())
        dec_steps.append({"step": s, "token_in": cur, "greedy_token": g_tok, "logits": l_dec[0].tolist()})
        cur = g_tok

    pix_patches, pix_out = _pixtral_reference(tensors, params)
    oracle = {
        "pack_dir": str(pack_dir),
        "prefill_cases": prefill_cases,
        "decode_prompt": prompt_20,
        "decode_steps": dec_steps,
        "mtp_step0_token": nxt,
        "mtp_step0_greedy": int(mtp_l0.argmax().item()),
        "mtp_step0_logits": mtp_l0.tolist(),
        "pixtral_patches": pix_patches,
        "pixtral_out": pix_out,
    }
    (out_dir / "oracle.json").write_text(json.dumps(oracle))
    print(f"Generated NemoChonk oracle at {out_dir}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "nemochonk_oracle")
    generate(ap.parse_args().out)
