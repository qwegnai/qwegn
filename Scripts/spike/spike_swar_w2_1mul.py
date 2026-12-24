#!/usr/bin/env python3
"""Gate 2.0 (Law 32): 1-mul SWAR_W2 cold-DRAM M=1 BW and 8-layer d1-2B KL spike."""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Scripts" / "quantize"))

SWAR_ENC_MM = ROOT / "Scripts" / "quantize" / "swar_metal_enc.mm"

BW_BENCH_MM = Path(__file__).with_name("spike_swar_w2_bw.mm").read_text(encoding="utf-8")

def compile_swar_enc():
    src_sha = hashlib.sha256(SWAR_ENC_MM.read_bytes()).hexdigest()[:16]
    dylib = ROOT / ".build" / f"swar_metal_enc_{src_sha}.dylib"
    dylib.parent.mkdir(parents=True, exist_ok=True)
    if not dylib.is_file():
        subprocess.run(
            ["clang++", "-O3", "-std=c++17", "-shared", "-fPIC", "-ObjC++",
             str(SWAR_ENC_MM), "-framework", "Metal", "-framework", "Foundation",
             "-o", str(dylib)],
            check=True,
        )
    lib = ctypes.CDLL(str(dylib))
    lib.swar_metal_init.restype = ctypes.c_int
    lib.swar_metal_encode_block.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.swar_metal_encode_block.restype = ctypes.c_int
    rc = lib.swar_metal_init()
    if rc != 0:
        raise RuntimeError(f"swar_metal_init failed: {rc}")
    return lib

def run_bw_bench():
    with tempfile.TemporaryDirectory(prefix="qwg-swar-w2-bw-") as td:
        mm = Path(td) / "bench.mm"
        exe = Path(td) / "bench"
        mm.write_text(BW_BENCH_MM, encoding="utf-8")
        subprocess.run(
            ["clang++", "-O3", "-std=c++17", "-ObjC++", str(mm),
             "-framework", "Metal", "-framework", "Foundation", "-o", str(exe)],
            check=True,
        )
        out = subprocess.check_output([str(exe)], text=True).strip()
        return json.loads(out)

def fwht32_torch(x):
    import torch
    s = x.shape
    y = x.reshape(*s[:-1], s[-1] // 32, 32).clone()
    h = 1
    while h < 32:
        a = y[..., 0::2 * h]
        # Clean vectorized butterfly
        yv = y.view(*y.shape[:-1], 32 // (2 * h), 2, h)
        u = yv[..., 0, :]
        v = yv[..., 1, :]
        y = torch.stack([u + v, u - v], dim=-2).reshape(*y.shape)
        h <<= 1
    return (y * (1.0 / math.sqrt(32.0))).reshape(s)

def fwht32_np(x: np.ndarray) -> np.ndarray:
    s = x.shape
    y = x.astype(np.float32).reshape(*s[:-1], s[-1] // 32, 32)
    h = 1
    while h < 32:
        yv = y.reshape(*y.shape[:-1], 32 // (2 * h), 2, h)
        u = yv[..., 0, :]
        v = yv[..., 1, :]
        y = np.stack([u + v, u - v], axis=-2).reshape(*y.shape)
        h <<= 1
    return (y * np.float32(1.0 / math.sqrt(32.0))).reshape(s)

def load_d1_2b_8l(pack_dir: Path):
    import torch
    from w4a8_tile16 import dequant_tile16_w4a8, dequant_tile16_w8a8
    qwp = pack_dir / "model.qwp"
    cfg = json.loads((pack_dir / "config.json").read_text())["text_config"]
    with qwp.open("rb") as f:
        f.seek(4)
        sz = int.from_bytes(f.read(8), "little")
        f.seek(-sz, 2)
        hdr = json.loads(f.read(sz))
        ts = hdr["tensors"]

        def load_raw(name):
            e = ts[name]
            off = e["raw_off"]
            n_el = math.prod(e["shape"])
            f.seek(off)
            if e.get("kind") == "bf16":
                arr = np.frombuffer(f.read(n_el * 2), dtype=np.uint16).astype(np.uint32) << 16
                return torch.from_numpy(arr.view(np.float32).reshape(e["shape"]).copy())
            arr = np.frombuffer(f.read(n_el * 4), dtype=np.float32)
            return torch.from_numpy(arr.reshape(e["shape"]).copy())

        def load_lin(name):
            e = ts[name]
            if "raw_off" in e:
                return load_raw(name)
            n, k = e["shape"]
            hq = e["hq"]
            b_per_tile = (hq["group"] // 32) * (512 if hq["bits"] == 8 else 256) + 64
            n_bytes = (n // 16) * (k // hq["group"]) * b_per_tile
            f.seek(e["hq4_off"])
            buf = np.frombuffer(f.read(n_bytes), dtype=np.uint8).copy()
            if hq["bits"] == 8:
                w = dequant_tile16_w8a8(buf, n, k, group_size=hq["group"], rotated=False)
            else:
                w = dequant_tile16_w4a8(buf, n, k, group_size=hq["group"], rotated=False)
            return torch.from_numpy(w.copy())

        weights = {
            "embed": load_raw("model.language_model.embed_tokens.weight"),
            "embed_norm": load_raw("model.language_model.embedding_norm.weight"),
            "layers": [],
        }
        for l in range(8):
            pfx = f"model.language_model.layers.{l}."
            lt = cfg["layer_types"][l]
            ld = {
                "type": lt,
                "op_norm": load_raw(pfx + "operator_norm.weight"),
                "post_op_norm": load_raw(pfx + "post_operator_norm.weight"),
                "ffn_norm": load_raw(pfx + "ffn_norm.weight"),
                "post_ffn_norm": load_raw(pfx + "post_ffn_norm.weight"),
                "w1": load_lin(pfx + "feed_forward.w1.weight"),
                "w2": load_lin(pfx + "feed_forward.w2.weight"),
                "w3": load_lin(pfx + "feed_forward.w3.weight"),
            }
            if lt == "conv":
                ld["conv_w"] = load_raw(pfx + "conv.conv.weight")
                ld["in_proj"] = load_lin(pfx + "conv.in_proj.weight")
                ld["out_proj"] = load_lin(pfx + "conv.out_proj.weight")
            else:
                ld["q_proj"] = load_lin(pfx + "self_attn.q_proj.weight")
                ld["k_proj"] = load_lin(pfx + "self_attn.k_proj.weight")
                ld["v_proj"] = load_lin(pfx + "self_attn.v_proj.weight")
                ld["o_proj"] = load_lin(pfx + "self_attn.o_proj.weight")
                ld["q_norm"] = load_raw(pfx + "self_attn.q_norm.weight")
                ld["k_norm"] = load_raw(pfx + "self_attn.k_norm.weight")
                gp = pfx + "self_attn.gate_proj.weight"
                ld["gate_proj"] = load_lin(gp) if gp in ts else None
            weights["layers"].append(ld)
    return cfg, weights

def rms_norm(x, w, eps):
    import torch
    v = x.float()
    return (v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)) * w.float()

def apply_rope(q, k, pos, theta, partial_factor, head_dim):
    import torch
    rope_angles = int(partial_factor * head_dim) // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / head_dim))
    if head_dim // 2 - rope_angles > 0:
        inv_freq = torch.cat([inv_freq, torch.zeros(head_dim // 2 - rope_angles, dtype=torch.float32)])
    freqs = pos[:, None].float() * inv_freq[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos()[None, None, :, :]
    sin = emb.sin()[None, None, :, :]

    def rot_half(t):
        d = t.shape[-1] // 2
        return torch.cat([-t[..., d:], t[..., :d]], dim=-1)

    return q * cos + rot_half(q) * sin, k * cos + rot_half(k) * sin

def forward_8l(cfg, weights, x_tokens, q_overrides=None, a8_rot=False, dev="cpu"):
    import torch
    import torch.nn.functional as F

    eps = cfg["norm_eps"]
    hd = cfg["head_dim"]
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    n_rep = nh // nkv
    scale = hd ** -0.5

    def lin(x, w, key=None):
        wm = q_overrides[key] if (q_overrides is not None and key in q_overrides) else w
        if a8_rot and key is not None:
            xr = fwht32_torch(x.float())
            amax = xr.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            sc = (amax / 127.0).to(torch.float16).float()
            xq = torch.clamp(torch.round(xr / sc), -127.0, 127.0) * sc
            return xq @ wm.T
        return x.float() @ wm.T

    B, T = x_tokens.shape
    h = weights["embed"][x_tokens].float()
    pos = torch.arange(T)
    causal = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
    hooks = {}

    for l in range(8):
        ld = weights["layers"][l]
        res = h
        hn = rms_norm(h, ld["op_norm"], eps)
        if ld["type"] == "conv":
            hooks[(l, "in_proj")] = hn.reshape(-1, hn.shape[-1]).detach()
            bcx = lin(hn, ld["in_proj"], (l, "in_proj")).transpose(-1, -2)
            b_t, c_t, x_t = bcx.chunk(3, dim=-2)
            u = b_t * x_t
            cw = ld["conv_w"].float()
            if cw.ndim == 2:
                cw = cw.unsqueeze(1)
            u_out = F.conv1d(u, cw, padding=cw.shape[-1] - 1, groups=u.shape[1])[..., :T]
            y = (c_t * u_out).transpose(-1, -2).contiguous()
            hooks[(l, "out_proj")] = y.reshape(-1, y.shape[-1]).detach()
            out = lin(y, ld["out_proj"], (l, "out_proj"))
        else:
            hooks[(l, "qkv")] = hn.reshape(-1, hn.shape[-1]).detach()
            q = rms_norm(lin(hn, ld["q_proj"], (l, "q_proj")).view(B, T, nh, hd), ld["q_norm"], eps).transpose(1, 2)
            k = rms_norm(lin(hn, ld["k_proj"], (l, "k_proj")).view(B, T, nkv, hd), ld["k_norm"], eps).transpose(1, 2)
            v = lin(hn, ld["v_proj"], (l, "v_proj")).view(B, T, nkv, hd).transpose(1, 2)
            rp = cfg["rope_parameters"][ld["type"]]
            q, k = apply_rope(q, k, pos, rp["rope_theta"], rp.get("partial_rotary_factor", 1.0), hd)
            k = k.repeat_interleave(n_rep, dim=1)
            v = v.repeat_interleave(n_rep, dim=1)
            scores = (q @ k.transpose(-2, -1)) * scale + causal
            if ld["type"] == "sliding_attention":
                sw = cfg["sliding_window"]
                idx = torch.arange(T)
                sw_mask = (idx[:, None] - idx[None, :]) >= sw
                scores = scores.masked_fill(sw_mask, float("-inf"))
            attn = F.softmax(scores, dim=-1) @ v
            if ld["gate_proj"] is not None:
                gate = torch.sigmoid(lin(hn, ld["gate_proj"])).unsqueeze(-1)
                attn = attn.transpose(1, 2) * gate
            else:
                attn = attn.transpose(1, 2)
            attn = attn.reshape(B, T, nh * hd).contiguous()
            hooks[(l, "o_proj")] = attn.reshape(-1, attn.shape[-1]).detach()
            out = lin(attn, ld["o_proj"], (l, "o_proj"))
        h = res + rms_norm(out, ld["post_op_norm"], eps)

        fn_in = rms_norm(h, ld["ffn_norm"], eps)
        hooks[(l, "w13")] = fn_in.reshape(-1, fn_in.shape[-1]).detach()
        g = lin(fn_in, ld["w1"], (l, "w1"))
        u = lin(fn_in, ld["w3"], (l, "w3"))
        m = F.silu(g) * u
        hooks[(l, "w2")] = m.reshape(-1, m.shape[-1]).detach()
        ff = lin(m, ld["w2"], (l, "w2"))
        h = h + rms_norm(ff, ld["post_ffn_norm"], eps)

    hn = rms_norm(h, weights["embed_norm"], eps)
    logits = hn @ weights["embed"].float().T
    return logits, hooks

def quant_swar_ldlq_matrix(lib, w_np: np.ndarray, h_in: np.ndarray | None, bits: int, beam: int):
    N, K = w_np.shape
    w_rot = fwht32_np(w_np.astype(np.float32))
    # Initialize sRow from row std.
    std = np.std(w_rot, axis=1)
    div = 5.5 if bits == 3 else 4.3
    s_row = np.where(std > 1e-12, np.maximum(std / div, 1e-8), 0.0).astype(np.float32)

    n_tiles = N // 16
    q_all = np.zeros((N, K), dtype=np.float32)
    st_state = np.zeros(n_tiles * 32, dtype=np.uint32)
    w_work = w_rot.copy()
    k_blk = 64

    # Exact causal block-64 GPTQ/LDLQ feedback: factor H = U @ U.T (upper U).
    # Note: reversing H turns lower Cholesky into upper Cholesky.
    H_inv_chol = None
    if h_in is not None:
        h_rot = fwht32_np(h_in.astype(np.float32))
        H = (h_rot.T @ h_rot) / max(1, h_rot.shape[0])
        diag = np.diag(H)
        damp = 0.01 * max(float(np.mean(diag)), 1e-8)
        H[np.arange(K), np.arange(K)] += damp
        try:
            # GPTQ/LDLQ block update: H_inv = U^T @ U (upper U).
            # H_inv[b,b]^-1 H_inv[b,rest] = U[b,b]^-1 U[b,rest] = -H[b,rest] H[rest,rest]^-1.
            H_inv = np.linalg.inv(H)
            H_inv_chol = np.linalg.cholesky(H_inv).T.astype(np.float32)
        except np.linalg.LinAlgError:
            H_inv_chol = None

    tile_words = 96 if bits == 3 else 64
    tile_buf = np.zeros(n_tiles * tile_words, dtype=np.uint32)
    q_blk = np.zeros((N, k_blk), dtype=np.int8)
    st_out = np.zeros(n_tiles * 32, dtype=np.uint32)

    for c0 in range(0, K, k_blk):
        c1 = c0 + k_blk
        w_blk = np.ascontiguousarray(w_work[:, c0:c1], dtype=np.float32)
        rc = lib.swar_metal_encode_block(
            w_blk.ctypes.data, s_row.ctypes.data, st_state.ctypes.data,
            tile_buf.ctypes.data, q_blk.ctypes.data, st_out.ctypes.data,
            N, k_blk, beam, bits,
        )
        if rc != 0:
            raise RuntimeError(f"swar_metal_encode_block rc={rc}")
        q_f = q_blk.astype(np.float32)
        q_all[:, c0:c1] = q_f
        st_state[:] = st_out
        if H_inv_chol is not None and c1 < K:
            err_b = w_blk - q_f * s_row[:, None]
            hbb = H_inv_chol[c0:c1, c0:c1]
            hbr = H_inv_chol[c0:c1, c1:]
            scaled = np.linalg.solve(hbb.T, err_b.T).T
            w_work[:, c1:] -= scaled @ hbr

    # 1 closed-form global sRow refit.
    num = np.sum(w_rot * q_all, axis=1)
    den = np.sum(q_all * q_all, axis=1)
    s_refit = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0).astype(np.float32)
    return q_all * s_refit[:, None]

def main():
    import torch
    import torch.nn.functional as F

    print("=== Gate 2.0 Part A: 1-mul SWAR_W2 M=1 Cold-DRAM BW (48-slot ring) ===", flush=True)
    bw = run_bw_bench()
    print(json.dumps(bw, indent=2), flush=True)

    print("=== Gate 2.0 Part B: 8-layer d1-2B KL Oracle (Block-64 LDLQ + sRow refit) ===", flush=True)
    lib = compile_swar_enc()
    pack_dir = Path.home() / ".qwg/models/d1-2B-QWP_8"
    cfg, weights = load_d1_2b_8l(pack_dir)

    rng = np.random.default_rng(42)
    # 4 deterministic token sequences of length 128 for calibration + eval.
    seqs = torch.from_numpy(rng.integers(100, 32000, size=(4, 128), dtype=np.int64))
    with torch.no_grad():
        ref_logits, hooks = forward_8l(cfg, weights, seqs, q_overrides=None, a8_rot=False)
        ref_logp = F.log_softmax(ref_logits, dim=-1)
        ref_p = ref_logp.exp()

    def run_variant(name: str, bits: int, beam: int):
        q_ov = {}
        for l in range(8):
            ld = weights["layers"][l]
            hk_in = "in_proj" if ld["type"] == "conv" else "qkv"
            for pname in (["in_proj", "out_proj", "w1", "w2", "w3"] if ld["type"] == "conv"
                          else ["q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3"]):
                h_key = (l, "in_proj" if pname == "in_proj" else
                         "out_proj" if pname == "out_proj" else
                         "qkv" if pname in ("q_proj", "k_proj", "v_proj") else
                         "o_proj" if pname == "o_proj" else
                         "w13" if pname in ("w1", "w3") else "w2")
                h_np = hooks[h_key].numpy()
                w_np = ld[pname].numpy()
                dq_rot = quant_swar_ldlq_matrix(lib, w_np, h_np, bits=bits, beam=beam)
                q_ov[(l, pname)] = torch.from_numpy(dq_rot.copy())
        with torch.no_grad():
            q_logits, _ = forward_8l(cfg, weights, seqs, q_overrides=q_ov, a8_rot=True)
            q_logp = F.log_softmax(q_logits, dim=-1)
            kl = float((ref_p * (ref_logp - q_logp)).sum(dim=-1).mean().item())
        fid = 100.0 * math.exp(-kl)
        print(f"  {name}: KL={kl:.5f} Fid={fid:.2f}%", flush=True)
        return kl

    kl_w3 = run_variant("SWAR_W3 (beam=8, LDLQ+sRow)", bits=3, beam=8)
    kl_w2 = run_variant("SWAR_W2 (beam=64, 1-mul, LDLQ+sRow)", bits=2, beam=64)

    best_w2_gbs = max(
        bw[k]["peak_gbs"] for k in ("w2_4sg_serial", "w2_4sg_ilp", "w2_2sg_ilp", "w2_1sg_ilp")
    )
    passed = (best_w2_gbs >= 345.0) and (kl_w2 <= 0.32)
    summary = {
        "bw": bw,
        "best_w2_gbs": best_w2_gbs,
        "kl_swar_w3_b8": kl_w3,
        "kl_swar_w2_b64": kl_w2,
        "gate_2_0_pass": passed,
    }
    print("GATE_2_0_SUMMARY:", json.dumps(summary), flush=True)
    if not passed:
        print("GATE_2_0_DECISION: REJECT SWAR_W2 (ship SWAR_W3 only)", flush=True)
    else:
        print("GATE_2_0_DECISION: ADMIT SWAR_W2 + SWAR_W3", flush=True)

if __name__ == "__main__":
    main()
