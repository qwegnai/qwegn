#!/usr/bin/env python3
"""2-layer PyTorch reference oracle for ministral3 NemotronForDecision (BF16/FP32).

Generates a deterministic 2-layer Safetensors checkpoint (H=256, I=512, 2Q/1KV, D=128)
matching Nemotron-3.5-Decision-8B math: pre-RMSNorm, untied lm_head, YaRN (mscale=1.0),
Q-only Llama-4 query position scaling, and all 3 attention layouts
(state_sees_own_question, state_sees_no_questions, state_sees_all_questions).
"""

import json
import math
import struct
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def compute_yarn_inv_freq(head_dim: int, theta: float, factor: float, orig_max: int,
                          beta_fast: float = 32.0, beta_slow: float = 1.0):
    pos_freqs = theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    inv_freq_extrap = 1.0 / pos_freqs
    inv_freq_interp = 1.0 / (factor * pos_freqs)

    def find_corr_dim(num_rot):
        return (head_dim * math.log(orig_max / (num_rot * 2.0 * math.pi))) / (2.0 * math.log(theta))

    low = max(math.floor(find_corr_dim(beta_fast)), 0)
    high = min(math.ceil(find_corr_dim(beta_slow)), head_dim // 2 - 1)
    if low == high:
        high += 0.001
    linear = (torch.arange(head_dim // 2, dtype=torch.float32) - low) / (high - low)
    ramp = torch.clamp(linear, 0.0, 1.0)
    # HF Llama/Ministral YaRN: ramp=0 -> extrap (high freq), ramp=1 -> interp (low freq).
    inv_freq = inv_freq_interp * ramp + inv_freq_extrap * (1.0 - ramp)
    return inv_freq


def apply_rope_indexed(x: torch.Tensor, pos_ids: torch.Tensor, inv_freq: torch.Tensor,
                       llama4_beta: float = 0.0, orig_max_pos: int = 16384):
    # x: [S, H, D], pos_ids: [S]
    angles = pos_ids.float()[:, None] * inv_freq[None, :]  # [S, D/2]
    cos = torch.cos(angles)[:, None, :]
    sin = torch.sin(angles)[:, None, :]
    half_d = x.shape[-1] // 2
    x0 = x[..., :half_d]
    x1 = x[..., half_d:]
    out = torch.cat([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1)
    if llama4_beta > 0.0:
        q_scale = 1.0 + llama4_beta * torch.log(1.0 + torch.floor(pos_ids.float() / float(orig_max_pos)))
        out = out * q_scale[:, None, None]
    return out


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5):
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps)) * weight.float()


def forward_2layer(weights: dict, input_ids: list[int], pos_ids: list[int],
                   group_ids: list[int], layout: str, cfg: dict):
    s = len(input_ids)
    h_dim = cfg["hidden_size"]
    q_heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    d = cfg["head_dim"]
    eps = cfg["rms_norm_eps"]
    rp = cfg["rope_parameters"]
    inv_freq = compute_yarn_inv_freq(
        d, rp["rope_theta"], rp["factor"], rp["original_max_position_embeddings"],
        rp["beta_fast"], rp["beta_slow"]
    )
    beta = rp["llama_4_scaling_beta"]
    orig_max = rp["original_max_position_embeddings"]

    tok_t = torch.tensor(input_ids, dtype=torch.long)
    pos_t = torch.tensor(pos_ids, dtype=torch.long)
    grp_t = torch.tensor(group_ids, dtype=torch.long)

    # Build exact boolean mask [S, S]
    if layout == "state_sees_own_question":
        mask = torch.ones((s, s), dtype=torch.bool)
    elif layout == "state_sees_no_questions":
        mask = (grp_t[None, :] == 0) | (grp_t[:, None] == grp_t[None, :])
    elif layout == "state_sees_all_questions":
        mask = (grp_t[:, None] == 0) | (grp_t[None, :] == 0) | (grp_t[:, None] == grp_t[None, :])
    else:
        raise ValueError(layout)

    x = weights["model.embed_tokens.weight"][tok_t].float()
    for l in range(cfg["num_hidden_layers"]):
        lp = f"model.layers.{l}."
        xn = rms_norm(x, weights[lp + "input_layernorm.weight"], eps)
        q = F.linear(xn, weights[lp + "self_attn.q_proj.weight"].float()).view(s, q_heads, d)
        k = F.linear(xn, weights[lp + "self_attn.k_proj.weight"].float()).view(s, kv_heads, d)
        v = F.linear(xn, weights[lp + "self_attn.v_proj.weight"].float()).view(s, kv_heads, d)

        q = apply_rope_indexed(q, pos_t, inv_freq, llama4_beta=beta, orig_max_pos=orig_max)
        k = apply_rope_indexed(k, pos_t, inv_freq, llama4_beta=0.0, orig_max_pos=orig_max)

        gqa = q_heads // kv_heads
        k_exp = k.repeat_interleave(gqa, dim=1)  # [S, qH, D]
        v_exp = v.repeat_interleave(gqa, dim=1)

        scores = torch.einsum("qhd,khd->hqk", q, k_exp) / math.sqrt(d)
        scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = torch.einsum("hqk,khd->qhd", attn, v_exp).reshape(s, q_heads * d)
        x = x + F.linear(out, weights[lp + "self_attn.o_proj.weight"].float())

        fn = rms_norm(x, weights[lp + "post_attention_layernorm.weight"], eps)
        gate = F.linear(fn, weights[lp + "mlp.gate_proj.weight"].float())
        up = F.linear(fn, weights[lp + "mlp.up_proj.weight"].float())
        act = F.silu(gate) * up
        x = x + F.linear(act, weights[lp + "mlp.down_proj.weight"].float())

    x = rms_norm(x, weights["model.norm.weight"], eps)
    logits = F.linear(x, weights["lm_head.weight"].float())
    return logits


def write_safetensors(path: Path, tensors: dict[str, torch.Tensor]):
    header = {}
    chunks = []
    offset = 0
    for name in sorted(tensors.keys()):
        t = tensors[name].to(torch.bfloat16).contiguous()
        raw = t.view(torch.uint16).numpy().tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, sort_keys=True).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def main():
    if len(sys.argv) < 2:
        print("usage: nemotron_decision_2layer_oracle.py <out_dir>", file=sys.stderr)
        return 2
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    h, inter, qh, kvh, d, vocab, layers = 256, 512, 2, 1, 128, 256, 2
    cfg = {
        "architectures": ["NemotronForDecision"],
        "model_type": "ministral3",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": qh,
        "num_key_value_heads": kvh,
        "head_dim": d,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 262144,
        "model_max_length": 131073,
        "is_causal": False,
        "mask_token_id": 100,
        "state_end_token_id": 101,
        "tie_word_embeddings": False,
        "eos_token_id": 2,
        "bos_token_id": 1,
        "hidden_act": "silu",
        "rope_parameters": {
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "factor": 16.0,
            "llama_4_scaling_beta": 0.1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 16384,
            "rope_theta": 5000000.0,
            "rope_type": "yarn",
            "type": "yarn",
        },
    }
    decision_json = {
        "decision_attention_layout": "state_sees_own_question",
        "labels": {
            "choice": ["A", "B", "C", "D"],
            "noul": ["A", "B"],
            "score": ["A", "B", "C", "D"],
        },
        "noul_options": ["false", "true"],
        "readout_token_id": 100,
        "state_end_token_id": 101,
        "max_input_tokens": 131072,
        "max_questions": 512,
        "max_candidates_per_read": 1024,
        "temperature": {"choice": 1.0, "noul": 1.0, "score": 1.0},
    }

    def rand_w(*shape, scale=0.06):
        return (torch.randn(*shape, dtype=torch.float32) * scale).to(torch.bfloat16)

    weights = {
        "model.embed_tokens.weight": rand_w(vocab, h, scale=0.25),
        "model.norm.weight": (torch.ones(h, dtype=torch.float32) + 0.05 * torch.randn(h)).to(torch.bfloat16),
        "lm_head.weight": rand_w(vocab, h, scale=0.15),
    }
    for l in range(layers):
        lp = f"model.layers.{l}."
        weights[lp + "input_layernorm.weight"] = (torch.ones(h) + 0.05 * torch.randn(h)).to(torch.bfloat16)
        weights[lp + "post_attention_layernorm.weight"] = (torch.ones(h) + 0.05 * torch.randn(h)).to(torch.bfloat16)
        weights[lp + "self_attn.q_proj.weight"] = rand_w(qh * d, h)
        weights[lp + "self_attn.k_proj.weight"] = rand_w(kvh * d, h)
        weights[lp + "self_attn.v_proj.weight"] = rand_w(kvh * d, h)
        weights[lp + "self_attn.o_proj.weight"] = rand_w(h, qh * d)
        weights[lp + "mlp.gate_proj.weight"] = rand_w(inter, h)
        weights[lp + "mlp.up_proj.weight"] = rand_w(inter, h)
        weights[lp + "mlp.down_proj.weight"] = rand_w(h, inter)

    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (out_dir / "decision.json").write_text(json.dumps(decision_json, indent=2) + "\n")
    write_safetensors(out_dir / "model.safetensors", weights)

    cands = [65, 66, 67, 68]
    state_ids = [10, 12, 15, 22, 33, 44, 55, 66, 77, 88, 99, 101]  # len=12
    q1_ids = [20, 21, 22, 23, 24, 100]  # len=6
    q2_ids = [30, 31, 32, 33, 34, 35, 100]  # len=7
    q3_ids = [40, 41, 42, 100]  # len=4

    packed_ids = state_ids + q1_ids + q2_ids + q3_ids
    s_len = len(state_ids)
    packed_pos = (
        list(range(s_len))
        + list(range(s_len, s_len + len(q1_ids)))
        + list(range(s_len, s_len + len(q2_ids)))
        + list(range(s_len, s_len + len(q3_ids)))
    )
    packed_grp = [0] * s_len + [1] * len(q1_ids) + [2] * len(q2_ids) + [3] * len(q3_ids)
    packed_marks = [s_len + len(q1_ids) - 1, s_len + len(q1_ids) + len(q2_ids) - 1, len(packed_ids) - 1]
    q_spans = [
        [s_len, s_len + len(q1_ids)],
        [s_len + len(q1_ids), s_len + len(q1_ids) + len(q2_ids)],
        [s_len + len(q1_ids) + len(q2_ids), len(packed_ids)],
    ]

    own_ids = state_ids + q1_ids
    own_pos = list(range(len(own_ids)))
    own_grp = [0] * s_len + [1] * len(q1_ids)

    # High-position case (> 16384) to verify exact YaRN + Q-only llama_4_scaling_beta.
    high_pos = [20000 + p for p in own_pos]

    # Exact-FP32-accumulated GEMV (S <= 8) cases for strict <= 1e-3 parity on every layout + YaRN/Llama4.
    s_short = [10, 22, 101]  # len=3
    sq1 = [20, 100]          # len=2
    sq2 = [30, 100]          # len=2
    s_pack = s_short + sq1 + sq2  # len=7 (< 9)
    s_pos = [0, 1, 2, 3, 4, 3, 4]
    s_grp = [0, 0, 0, 1, 1, 2, 2]
    s_marks = [4, 6]
    s_spans = [[3, 5], [5, 7]]
    s_own = s_short + sq1  # len=5
    s_own_pos = [0, 1, 2, 3, 4]
    s_own_high = [20000 + p for p in s_own_pos]
    s_own_grp = [0, 0, 0, 1, 1]

    cases = {}
    for name, ids, pos, grp, layout, marks, spans, exact_gemv in [
        ("gemv_own", s_own, s_own_pos, s_own_grp, "state_sees_own_question", [4], [[3, 5]], True),
        ("gemv_isolated", s_pack, s_pos, s_grp, "state_sees_no_questions", s_marks, s_spans, True),
        ("gemv_coupled", s_pack, s_pos, s_grp, "state_sees_all_questions", s_marks, s_spans, True),
        ("gemv_high_pos_yarn_llama4", s_own, s_own_high, s_own_grp, "state_sees_own_question", [4], [[3, 5]], True),
        ("nax_own", own_ids, own_pos, own_grp, "state_sees_own_question", [len(own_ids) - 1], [[s_len, len(own_ids)]], False),
        ("nax_isolated", packed_ids, packed_pos, packed_grp, "state_sees_no_questions", packed_marks, q_spans, False),
        ("nax_coupled", packed_ids, packed_pos, packed_grp, "state_sees_all_questions", packed_marks, q_spans, False),
        ("nax_high_pos_yarn_llama4", own_ids, high_pos, own_grp, "state_sees_own_question", [len(own_ids) - 1], [[s_len, len(own_ids)]], False),
    ]:
        logits = forward_2layer(weights, ids, pos, grp, layout, cfg)
        mark_logits = []
        mark_probs = []
        for m in marks:
            row = logits[m, cands]
            mark_logits.append([float(v) for v in row.tolist()])
            mark_probs.append([float(v) for v in torch.softmax(row, dim=-1).tolist()])
        cases[name] = {
            "input_ids": ids,
            "position_ids": pos,
            "state_end_pos": 3 if exact_gemv else s_len,
            "question_spans": spans,
            "marks": marks,
            "candidate_ids": cands,
            "layout": layout,
            "exact_gemv": exact_gemv,
            "logits": mark_logits,
            "probs": mark_probs,
        }

    (out_dir / "expected.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(f"wrote 2-layer Nemotron Decision oracle to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
