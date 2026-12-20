#!/usr/bin/env python3
"""2-layer PyTorch-to-Metal oracle for Muse-Glimmer-1.5 (text + ViT + DFlash-2)."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "Scripts" / "quantize"))
from muse_glimmer_adapter import quantize_muse_glimmer_model  # noqa: E402
from pack_dflash import quantize_dflash_model  # noqa: E402


def rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float, plus_one: bool = False) -> torch.Tensor:
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + eps)
    if w is not None:
        scale = (1.0 + w.float()) if plus_one else w.float()
        y = y * scale
    return y


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_rope_1d(q: torch.Tensor, k: torch.Tensor, pos: torch.Tensor, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    hd = q.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    freqs = pos.float()[:, None] * inv[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()[:, None, :]
    sin = emb.sin()[:, None, :]
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def text_forward_full(
    sd: dict[str, torch.Tensor],
    cfg: dict,
    *,
    input_ids: list[int] | None = None,
    inputs_embeds: torch.Tensor | None = None,
) -> torch.Tensor:
    tc = cfg["text_config"]
    h_dim = tc["hidden_size"]
    heads = tc["num_attention_heads"]
    kv_heads = tc["num_key_value_heads"]
    hd = tc["head_dim"]
    rep = heads // kv_heads
    eps = tc["rms_norm_eps"]
    post_eps = tc["post_norm_eps"]
    qk_scale = tc["qk_scale_factor"]
    out_mult = tc["output_multiplier"]
    softcap = tc["final_logit_softcapping"]
    sw = tc["sliding_window"]
    pfx = "model.language_model."

    if inputs_embeds is None:
        assert input_ids is not None
        ids = torch.tensor(input_ids, dtype=torch.long)
        x = rms_norm(sd[f"{pfx}embed_tokens.weight"][ids].float(), None, eps)
    else:
        x = inputs_embeds.float()

    seq = x.shape[0]
    pos = torch.arange(seq, dtype=torch.long)
    for li in range(tc["num_hidden_layers"]):
        bp = f"{pfx}layers.{li}."
        normed = rms_norm(x, sd[f"{bp}input_layernorm.weight"], eps, plus_one=True)
        q = F.linear(normed, sd[f"{bp}self_attn.q_proj.weight"].float()).view(seq, heads, hd)
        g = F.linear(normed, sd[f"{bp}self_attn.gate_proj.weight"].float())
        k = F.linear(normed, sd[f"{bp}self_attn.k_proj.weight"].float()).view(seq, kv_heads, hd)
        v = F.linear(normed, sd[f"{bp}self_attn.v_proj.weight"].float()).view(seq, kv_heads, hd)

        q = rms_norm(q, None, eps) * qk_scale
        k = rms_norm(k, None, eps)
        theta = float(tc["layer_rope_theta"][li])
        if theta > 0.0:
            q, k = apply_rope_1d(q, k, pos, theta)

        k_exp = k.repeat_interleave(rep, dim=1)
        v_exp = v.repeat_interleave(rep, dim=1)
        scores = torch.einsum("shd,thd->hst", q, k_exp) * (hd ** -0.5)
        is_swa = tc["layer_types"][li] == "sliding_attention"
        qi = pos[:, None]
        ki = pos[None, :]
        mask = ki > qi
        if is_swa:
            mask = mask | ((qi - ki) >= sw)
        scores = scores.masked_fill(mask[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn = torch.einsum("hst,thd->shd", probs, v_exp).reshape(seq, heads * hd)
        attn = attn * torch.sigmoid(g)
        attn_out = F.linear(attn, sd[f"{bp}self_attn.o_proj.weight"].float())
        attn_out = rms_norm(attn_out, sd[f"{bp}post_attention_layernorm.weight"], post_eps, plus_one=True)
        x = x + attn_out

        mlp_in = rms_norm(x, sd[f"{bp}pre_feedforward_layernorm.weight"], eps, plus_one=True)
        gate = F.silu(F.linear(mlp_in, sd[f"{bp}mlp.gate_proj.weight"].float()))
        up = F.linear(mlp_in, sd[f"{bp}mlp.up_proj.weight"].float())
        mlp_out = F.linear(gate * up, sd[f"{bp}mlp.down_proj.weight"].float())
        mlp_out = rms_norm(mlp_out, sd[f"{bp}post_feedforward_layernorm.weight"], post_eps, plus_one=True)
        x = x + mlp_out

    assert x.shape[-1] == h_dim
    x = rms_norm(x, sd[f"{pfx}norm.weight"], eps, plus_one=False)
    logits = F.linear(x, sd["lm_head.weight"].float())
    logits = softcap * torch.tanh((logits * out_mult) / softcap)
    return logits


def vision_forward(sd: dict[str, torch.Tensor], cfg: dict, patches_raster: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    vc = cfg["vision_config"]
    d = vc["hidden_size"]
    heads = vc["num_attention_heads"]
    hd = d // heads
    eps = vc["layer_norm_eps"]
    merge = vc["merge_size"]
    pos_side = vc["pos_emb_height"]
    vp = "model.vision_tower."

    # Bilinear align_corners=False, padding=zeros over [1, d, pos_side, pos_side]
    table = sd[f"{vp}patch_embedder.position_embedding_table.weight"].float().view(pos_side, pos_side, d)
    grid_y = ((torch.arange(gh, dtype=torch.float32) + 0.5) / gh * 2.0) - 1.0
    grid_x = ((torch.arange(gw, dtype=torch.float32) + 0.5) / gw * 2.0) - 1.0
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1).unsqueeze(0)
    pos_emb = F.grid_sample(
        table.permute(2, 0, 1).unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )[0].permute(1, 2, 0).reshape(gh * gw, d)

    x = F.linear(patches_raster.float(), sd[f"{vp}patch_embedder.patch_embedding.weight"].float()) + pos_emb
    x = F.layer_norm(x, (d,), sd[f"{vp}ln_pre.weight"].float(), sd[f"{vp}ln_pre.bias"].float(), eps)

    # Window ordering matching get_vision_window_index(spatial_merge_size=1, vit_merger_window_size=pos_side)
    order: list[int] = []
    cu_win = [0]
    for wh in range(math.ceil(gh / pos_side)):
        for ww in range(math.ceil(gw / pos_side)):
            r0, r1 = wh * pos_side, min(gh, (wh + 1) * pos_side)
            c0, c1 = ww * pos_side, min(gw, (ww + 1) * pos_side)
            for r in range(r0, r1):
                for c in range(c0, c1):
                    order.append(r * gw + c)
            cu_win.append(len(order))
    order_t = torch.tensor(order, dtype=torch.long)
    rev_t = torch.argsort(order_t)
    cu_full = [0, gh * gw]

    # position_ids.flip(-1) + 1 -> [w + 1, h + 1]
    coords_h = torch.arange(gh).repeat_interleave(gw)
    coords_w = torch.arange(gw).repeat(gh)
    pos_ids = torch.stack((coords_w + 1, coords_h + 1), dim=-1)[order_t].float()
    spatial_dim = hd // 2
    inv = 1.0 / (float(vc["rope_parameters"]["rope_theta"]) ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))
    freqs = (pos_ids[:, :, None] * inv[None, None, :]).flatten(1)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()[:, None, :]
    sin = emb.sin()[:, None, :]

    x = x[order_t]
    for li in range(vc["num_hidden_layers"]):
        lp = f"{vp}layers.{li}."
        n1 = F.layer_norm(x, (d,), sd[f"{lp}norm1.weight"].float(), sd[f"{lp}norm1.bias"].float(), eps)
        q = F.linear(n1, sd[f"{lp}attn.q_proj.weight"].float(), sd[f"{lp}attn.q_proj.bias"].float()).view(gh * gw, heads, hd)
        k = F.linear(n1, sd[f"{lp}attn.k_proj.weight"].float(), sd[f"{lp}attn.k_proj.bias"].float()).view(gh * gw, heads, hd)
        v = F.linear(n1, sd[f"{lp}attn.v_proj.weight"].float(), sd[f"{lp}attn.v_proj.bias"].float()).view(gh * gw, heads, hd)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        cu = cu_full if vc["layer_types"][li] == "full_attention" else cu_win
        out_segs = []
        for s0, s1 in zip(cu[:-1], cu[1:]):
            sc = torch.einsum("qhd,khd->hqk", q[s0:s1], k[s0:s1]) * (hd ** -0.5)
            pr = torch.softmax(sc, dim=-1)
            out_segs.append(torch.einsum("hqk,khd->qhd", pr, v[s0:s1]).reshape(s1 - s0, d))
        ao = torch.cat(out_segs, dim=0)
        x = x + F.linear(ao, sd[f"{lp}attn.proj.weight"].float(), sd[f"{lp}attn.proj.bias"].float())

        n2 = F.layer_norm(x, (d,), sd[f"{lp}norm2.weight"].float(), sd[f"{lp}norm2.bias"].float(), eps)
        h_mlp = F.gelu(F.linear(n2, sd[f"{lp}mlp.fc1.weight"].float(), sd[f"{lp}mlp.fc1.bias"].float()), approximate="none")
        x = x + F.linear(h_mlp, sd[f"{lp}mlp.fc2.weight"].float(), sd[f"{lp}mlp.fc2.bias"].float())

    x = x[rev_t]
    x = F.layer_norm(x, (d,), sd[f"{vp}ln_post.weight"].float(), sd[f"{vp}ln_post.bias"].float(), eps)
    # pixel_shuffle -> [n_tok, d * merge^2] in [d, sub] order
    x = x.view(gh // merge, merge, gw // merge, merge, d).permute(0, 2, 1, 3, 4).reshape(-1, merge * merge, d)
    x = x.permute(0, 2, 1).reshape(-1, d * merge * merge)
    a1 = F.gelu(F.linear(x, sd["model.vision_adapter.fc1.weight"].float()), approximate="none")
    a2 = F.gelu(F.linear(a1, sd["model.vision_adapter.fc2.weight"].float()), approximate="none")
    proj = F.linear(a2, sd["model.vision_projection.weight"].float())
    return rms_norm(proj, None, cfg["text_config"]["rms_norm_eps"])


def build_synthetic_weights(gen: torch.Generator, cfg: dict) -> dict[str, torch.Tensor]:
    def rn(shape: tuple[int, ...], std: float = 0.06) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * std).to(torch.bfloat16)

    def nw(dim: int, center: float = 0.0) -> torch.Tensor:
        return (center + torch.randn((dim,), generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    tc, vc = cfg["text_config"], cfg["vision_config"]
    h, inter, v = tc["hidden_size"], tc["intermediate_size"], tc["vocab_size"]
    qh, kvh, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    pfx = "model.language_model."
    sd: dict[str, torch.Tensor] = {
        f"{pfx}embed_tokens.weight": rn((v, h), 0.15),
        f"{pfx}norm.weight": nw(h, 1.0),
        "lm_head.weight": rn((v, h), 0.08),
    }
    for i in range(tc["num_hidden_layers"]):
        bp = f"{pfx}layers.{i}."
        for ln in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            sd[f"{bp}{ln}.weight"] = nw(h, 0.0)
        sd[f"{bp}self_attn.q_proj.weight"] = rn((qh * hd, h), 0.05)
        sd[f"{bp}self_attn.gate_proj.weight"] = rn((qh * hd, h), 0.05)
        sd[f"{bp}self_attn.k_proj.weight"] = rn((kvh * hd, h), 0.05)
        sd[f"{bp}self_attn.v_proj.weight"] = rn((kvh * hd, h), 0.05)
        sd[f"{bp}self_attn.o_proj.weight"] = rn((h, qh * hd), 0.05)
        sd[f"{bp}mlp.gate_proj.weight"] = rn((inter, h), 0.05)
        sd[f"{bp}mlp.up_proj.weight"] = rn((inter, h), 0.05)
        sd[f"{bp}mlp.down_proj.weight"] = rn((h, inter), 0.05)

    vd, vmlp, vpos = vc["hidden_size"], vc["intermediate_size"], vc["pos_emb_height"] * vc["pos_emb_width"]
    pc = vc["patch_temporal"] * 3 * vc["patch_size"] ** 2
    vp = "model.vision_tower."
    sd[f"{vp}patch_embedder.patch_embedding.weight"] = rn((vd, pc), 0.08)
    sd[f"{vp}patch_embedder.position_embedding_table.weight"] = rn((vpos, vd), 0.05)
    for ln in ("ln_pre", "ln_post"):
        sd[f"{vp}{ln}.weight"] = nw(vd, 1.0)
        sd[f"{vp}{ln}.bias"] = rn((vd,), 0.02)
    for i in range(vc["num_hidden_layers"]):
        lp = f"{vp}layers.{i}."
        for ln in ("norm1", "norm2"):
            sd[f"{lp}{ln}.weight"] = nw(vd, 1.0)
            sd[f"{lp}{ln}.bias"] = rn((vd,), 0.02)
        for p in ("q_proj", "k_proj", "v_proj", "proj"):
            sd[f"{lp}attn.{p}.weight"] = rn((vd, vd), 0.06)
            sd[f"{lp}attn.{p}.bias"] = rn((vd,), 0.02)
        sd[f"{lp}mlp.fc1.weight"] = rn((vmlp, vd), 0.06)
        sd[f"{lp}mlp.fc1.bias"] = rn((vmlp,), 0.02)
        sd[f"{lp}mlp.fc2.weight"] = rn((vd, vmlp), 0.06)
        sd[f"{lp}mlp.fc2.bias"] = rn((vd,), 0.02)
    ah = cfg["projector_hidden_size"]
    merged = vc["merge_size"] ** 2 * vd
    sd["model.vision_adapter.fc1.weight"] = rn((ah, merged), 0.06)
    sd["model.vision_adapter.fc2.weight"] = rn((ah, ah), 0.06)
    sd["model.vision_projection.weight"] = rn((h, ah), 0.06)
    return sd


def build_synthetic_dflash(gen: torch.Generator, out_dir: Path, cfg: dict) -> Path:
    tc = cfg["text_config"]
    h, inter, v = tc["hidden_size"], tc["intermediate_size"], tc["vocab_size"]
    qh, kvh, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    k, g_sz, rank = 2, 16, 32
    dcfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": qh,
        "num_key_value_heads": kvh,
        "head_dim": hd,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "vocab_size": v,
        "max_position_embeddings": 1024,
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
        "is_causal": False,
        "num_target_layers": tc["num_hidden_layers"],
        "bos_token_id": 1,
        "eos_token_id": [2],
        "pad_token_id": 0,
        "dflash_config": {
            "block_size": 4,
            "mask_token_id": 500,
            "target_layer_ids": [0, 1],
            "conv_kernel_size": k,
            "conv_group_size": g_sz,
            "selector_rank": rank,
            "selector_top_k": 4,
        },
        "dtype": "bfloat16",
        "sliding_window": 2048,
        "use_sliding_window": True,
        "max_window_layers": 1,
        "layer_types": ["sliding_attention"],
        "use_cache": False,
    }
    def rn(shape: tuple[int, ...], std: float = 0.05) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * std).to(torch.bfloat16)

    dsd = {
        "fc.weight": rn((h, h * 2)),
        "hidden_norm.weight": (1.0 + rn((h,), 0.05)).to(torch.bfloat16),
        "norm.weight": (1.0 + rn((h,), 0.05)).to(torch.bfloat16),
        "candidate_selector.hidden_projection.weight": rn((rank, h)),
        "candidate_selector.predecessor_codebook": rn((v, rank)),
        "candidate_selector.successor_codebook": rn((v, rank)),
        "layers.0.input_layernorm.weight": (1.0 + rn((h,), 0.05)).to(torch.bfloat16),
        "layers.0.post_attention_layernorm.weight": (1.0 + rn((h,), 0.05)).to(torch.bfloat16),
        "layers.0.attention_conv.base_kernel": rn((k, 2, h), 0.1),
        "layers.0.attention_conv.kernel_projection.weight": rn(((h // g_sz) * k * 2, h)),
        "layers.0.mlp_conv.base_kernel": rn((k, 2, h), 0.1),
        "layers.0.mlp_conv.kernel_projection.weight": rn(((h // g_sz) * k * 2, h)),
        "layers.0.self_attn.q_proj.weight": rn((qh * hd, h)),
        "layers.0.self_attn.k_proj.weight": rn((kvh * hd, h)),
        "layers.0.self_attn.v_proj.weight": rn((kvh * hd, h)),
        "layers.0.self_attn.o_proj.weight": rn((h, qh * hd)),
        "layers.0.self_attn.q_norm.weight": (1.0 + rn((hd,), 0.05)).to(torch.bfloat16),
        "layers.0.self_attn.k_norm.weight": (1.0 + rn((hd,), 0.05)).to(torch.bfloat16),
        "layers.0.mlp.gate_proj.weight": rn((inter, h)),
        "layers.0.mlp.up_proj.weight": rn((inter, h)),
        "layers.0.mlp.down_proj.weight": rn((h, inter)),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(dcfg, indent=2))
    save_file(dsd, str(out_dir / "model.safetensors"))
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "dtype": "bfloat16",
        "image_token_id": 502,
        "video_token_id": 503,
        "model_type": "muse_glimmer",
        "out_hidden_size": 256,
        "projector_hidden_act": "gelu",
        "projector_hidden_size": 128,
        "text_config": {
            "model_type": "muse_glimmer_text",
            "attention_bias": False,
            "bos_token_id": 1,
            "eos_token_id": [2],
            "pad_token_id": 0,
            "final_logit_softcapping": 20.0,
            "head_dim": 64,
            "hidden_activation": "silu",
            "hidden_size": 256,
            "intermediate_size": 512,
            "layer_rope_theta": [500000.0, 0],
            "layer_types": ["sliding_attention", "full_attention"],
            "max_position_embeddings": 1024,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "num_key_value_heads": 2,
            "output_multiplier": 0.19611613513818404,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "sliding_window": 4,
            "tie_word_embeddings": False,
            "use_cache": True,
            "vocab_size": 512,
        },
        "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_act": "gelu",
            "hidden_size": 64,
            "intermediate_size": 128,
            "layer_norm_eps": 1e-5,
            "layer_types": ["window_attention", "full_attention"],
            "max_position_embeddings": 16,
            "merge_size": 2,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "patch_size": 2,
            "patch_temporal": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "use_ij_pos_encoding": True,
            "video_compression_ratio": 4,
        },
    }

    gen = torch.Generator(device="cpu").manual_seed(20261219)
    sd = build_synthetic_weights(gen, cfg)
    hf_src = out / "hf_src"
    hf_src.mkdir(parents=True, exist_ok=True)
    (hf_src / "config.json").write_text(json.dumps(cfg, indent=2))
    save_file(sd, str(hf_src / "model.safetensors"))

    dflash_src = build_synthetic_dflash(gen, out / "dflash_src", cfg)
    pack_hq8 = out / "pack_hq8"
    pack_shvq4 = out / "pack_shvq4"
    dflash_hq8 = out / "dflash_hq8"
    quantize_muse_glimmer_model(hf_src, pack_hq8, flat_root=True, quant="hq8_g32")
    quantize_muse_glimmer_model(hf_src, pack_shvq4, flat_root=True, quant="shvq4_g64")
    quantize_dflash_model(dflash_src, dflash_hq8, flat_root=True, quant="hq8_g32")

    # Dequantize pack_hq8 linear weights so Metal-vs-PyTorch oracle isolates numerical
    # accuracy from HQ8_G32 quantization noise (exact same weights loaded by Metal).
    import numpy as np
    from shvq import dequant_any_blocks
    from verify import read_header
    hdr, _ = read_header(pack_hq8 / "model.qwp")
    raw_qwp = (pack_hq8 / "model.qwp").read_bytes()
    sd_eval = dict(sd)
    qh = cfg["text_config"]["num_attention_heads"]
    hd = cfg["text_config"]["head_dim"]
    h_dim = cfg["text_config"]["hidden_size"]
    for name, entry in hdr["tensors"].items():
        if "hq4_off" not in entry:
            continue
        bits, group = entry["hq"]["bits"], entry["hq"]["group"]
        bbytes = 2 + 2 + (group * bits + 7) // 8
        n_rows, k_cols = entry["shape"]
        nbytes = n_rows * (k_cols // group) * bbytes
        blk = np.frombuffer(raw_qwp, dtype=np.uint8, count=nbytes, offset=entry["hq4_off"]).reshape(n_rows, k_cols // group, bbytes)
        dq = torch.from_numpy(dequant_any_blocks(blk, bits=bits, group=group, is_m5=False, is_shvq=False))
        if name.endswith("self_attn.q_proj.weight"):
            qv = dq.view(qh, 2 * hd, h_dim)
            sd_eval[name] = qv[:, :hd, :].reshape(qh * hd, h_dim)
            sd_eval[name.replace("q_proj", "gate_proj")] = qv[:, hd:, :].reshape(qh * hd, h_dim)
        else:
            sd_eval[name] = dq

    prefill_prompt = [1, 5, 12, 33, 7, 19, 42]
    logits_p = text_forward_full(sd_eval, cfg, input_ids=prefill_prompt)
    last_l = logits_p[-1]
    next_tok = int(last_l.argmax().item())
    decode_steps = []
    seq = list(prefill_prompt)
    cur = next_tok
    for step in range(4):
        seq.append(cur)
        step_logits = text_forward_full(sd_eval, cfg, input_ids=seq)[-1]
        greedy = int(step_logits.argmax().item())
        decode_steps.append({"step": step, "token_in": cur, "greedy_token": greedy, "logits": step_logits.tolist()})
        cur = greedy

    verify_prefix = [1, 5, 12, 33]
    verify_tokens = [7, 19, 42, 11, 25, 63, 8, 99]
    v_logits = text_forward_full(sd_eval, cfg, input_ids=verify_prefix + verify_tokens)[len(verify_prefix):]
    v_greedy = [int(v_logits[r].argmax().item()) for r in range(len(verify_tokens))]

    gh, gw = 6, 6
    patches = (torch.randn((gh * gw, 24), generator=gen, dtype=torch.float32) * 0.4).to(torch.float16).float()
    vis_out = vision_forward(sd_eval, cfg, patches, gh, gw)
    pos_raster = []
    for r in range(gh):
        for c in range(gw):
            pos_raster.extend([r, c])

    mm_prompt = [1, 5] + [502] * 9 + [19, 42]
    mm_ids = torch.tensor(mm_prompt, dtype=torch.long)
    mm_emb = rms_norm(sd_eval["model.language_model.embed_tokens.weight"][mm_ids].float(), None, cfg["text_config"]["rms_norm_eps"])
    mm_emb[2:11] = vis_out
    mm_last = text_forward_full(sd_eval, cfg, inputs_embeds=mm_emb)[-1]

    oracle = {
        "pack_hq8_dir": str(pack_hq8),
        "pack_shvq4_dir": str(pack_shvq4),
        "dflash_hq8_dir": str(dflash_hq8),
        "prefill_prompt": prefill_prompt,
        "prefill_last_logits": last_l.tolist(),
        "prefill_greedy_token": next_tok,
        "decode_steps": decode_steps,
        "verify_prefix": verify_prefix,
        "verify_tokens": verify_tokens,
        "verify_logits": v_logits.reshape(-1).tolist(),
        "verify_greedy_tokens": v_greedy,
        "vision_patches_raster": patches.reshape(-1).tolist(),
        "vision_pos_ids_raster": pos_raster,
        "vision_out": vis_out.reshape(-1).tolist(),
        "mm_prompt_tokens": mm_prompt,
        "mm_last_logits": mm_last.tolist(),
        "mm_greedy_token": int(mm_last.argmax().item()),
    }
    (out / "oracle.json").write_text(json.dumps(oracle))
    print(f"wrote {out / 'oracle.json'}")


if __name__ == "__main__":
    main()
