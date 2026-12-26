"""Built-in DFly2.1 speculative drafter packer (`dfly.qwp`) for Hy4.1-flash.

Emits a sibling pure `.standard`-basis QWP1 pack for `model.dfly_layers.*`:
  - Dense Gated-MLA layers (`qHeads=32`): `kv_b_proj` as `AQ8_G128`, projections as `Tile16_W8A8_G128`,
    de-interleaved `q_b_proj` (`[nope; rope]`), norms `BF16`, `learnable_sink_param` `F32`.
  - `mtp_fusion` (`eh_proj`, `enorm`, `hnorm`, `gate`, `gate1`, `gate2`).
  - `dfly.lm_head` as `Tile16_W4A8_G128` (lossless if CT INT4 packed, else quantized).
  - `logit_correction` (`gate_proj`/`up_proj`/`down_proj` lossless `Tile16_W4A8_G128`, `out_proj`
    lossless `Tile16_W4A8_G128` when packed else `BF16`/`AQ8_G32`, `slot_scale`, norms).
  - `confidence_head` (`weight`/`bias` in `F32`).
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

from ernie55_adapter import _make_emitter
from hq_blocks import quant_hq_blocks
from pack import pack_file, sha256
from verify import audit_pack
from w4a8_tile16 import quant_f32_to_tile16_w4a8, tile16_eligible

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "oracle"))
from emit_pack_identity import MODEL_ID, geo_v2  # noqa: E402


def _emit_w4a8_or_bf16(reader, emit, key_base: str, out_name: str, group: int, swizzle_ct_fn):
    """Emit lossless Tile16_W4A8_G{G} from CT INT4 `*_packed`/`*_scale` or quantize FP/BF16."""
    packed_k = f"{key_base}.weight_packed"
    scale_k = f"{key_base}.weight_scale"
    w_k = f"{key_base}.weight"
    if reader.has(packed_k) and reader.has(scale_k):
        p = reader.get_raw(packed_k)
        s = reader.get_raw(scale_k)
        shape = [int(p.shape[0]), int(p.shape[1]) * 8]
        if tile16_eligible(shape, group):
            blob = swizzle_ct_fn(p, s, group_size=group)
            meta = {"bits": 4, "group": group, "vq": "w4a8"}
            return emit(out_name, blob, ("prepacked_hq4", shape, meta), shape=shape, fmt=f"w4a8_g{group}")
        import torch
        from hy_v4_flash_adapter import unpack_ct_int4_to_u8
        q_u8 = unpack_ct_int4_to_u8(p).astype("float32") - 8.0
        sc = s.detach().to(torch.float32).cpu().numpy()
        w = torch.from_numpy(q_u8 * sc.repeat(group, axis=-1))
        return emit(out_name, w, "bf16", shape=shape, fmt="bf16")
    w = reader.get(w_k)
    shape = list(w.shape)
    if tile16_eligible(shape, group):
        blob = quant_f32_to_tile16_w4a8(w, group_size=group)
        meta = {"bits": 4, "group": group, "vq": "w4a8"}
        return emit(out_name, blob, ("prepacked_hq4", shape, meta), shape=shape, fmt=f"w4a8_g{group}")
    return emit(out_name, w, "bf16", shape=shape, fmt="bf16")


def _emit_lc_out_proj(reader, emit, key_base: str, out_name: str, group: int, lc_out_quant: str, swizzle_ct_fn):
    packed_k = f"{key_base}.weight_packed"
    scale_k = f"{key_base}.weight_scale"
    if reader.has(packed_k) and reader.has(scale_k):
        return _emit_w4a8_or_bf16(reader, emit, key_base, out_name, group, swizzle_ct_fn)
    import torch
    w = reader.get(f"{key_base}.weight")
    shape = list(w.shape)
    mode = lc_out_quant.strip().lower()
    if mode.startswith("aq") and "_g" in mode:
        b_s, g_s = mode[2:].split("_g", 1)
        bits, grp = int(b_s), int(g_s)
        if shape[1] % grp == 0:
            payload, eff_g = quant_hq_blocks(w.to(torch.float32), bits=bits, group=grp, is_m5=False, rotate=False)
            meta = {"bits": bits, "group": eff_g, "vq": "aq"}
            return emit(out_name, payload, ("prepacked_hq4", shape, meta), shape=shape, fmt=f"aq{bits}_g{eff_g}")
    return emit(out_name, w, "bf16", shape=shape, fmt="bf16")


def _find_dfly_prefix(reader) -> str:
    for pfx in ("model.dfly_layers.", "dfly_layers."):
        if any(k.startswith(pfx) for k in reader.tensor_to_file):
            return pfx
    raise KeyError("no model.dfly_layers.* or dfly_layers.* tensors found in checkpoint")


def pack_dfly_qwp(
    reader,
    source: Path,
    files: list[Path],
    config: dict,
    out_qwp: Path,
    *,
    kv_b_quant: str = "aq8_g128",
    lc_out_quant: str = "aq8_g32",
    group_size: int = 128,
    source_id: str | None = None,
    helpers: dict,
) -> dict:
    """Pack `model.dfly_layers.*` into a standalone sibling `dfly.qwp` QWP1 file."""
    import torch
    tc = config["text_config"] if "text_config" in config else config
    d_layers = int(config.get("dfly_num_hidden_layers") or tc.get("dfly_num_hidden_layers", 0))
    if d_layers <= 0:
        raise ValueError("config has no positive dfly_num_hidden_layers")
    q_heads = int(tc["num_attention_heads"])
    nope = int(tc["qk_nope_head_dim"])
    rope = int(tc["qk_rope_head_dim"])
    pfx = _find_dfly_prefix(reader)

    emit_linear = helpers["emit_linear"]
    emit_kv_b_aq = helpers["emit_kv_b_aq"]
    deinterleave_qb = helpers["deinterleave_q_b_proj"]
    swizzle_ct = helpers["swizzle_ct_int4_to_tile16_w4a8"]

    mt = tc.get("model_type") or config.get("model_type", "hy_v4_flash")
    geo_str = geo_v2(tc, parent_mt=config.get("model_type"), parent_cfg=config)
    h_src = hashlib.sha256()
    for p in files:
        h_src.update(f"{p.name}:{p.stat().st_size}\n".encode())

    expected_shapes: dict[str, list[int]] = {}
    stats: dict[str, int] = {}
    emit = _make_emitter(stats, expected_shapes)

    def _first(cands: list[str]) -> str | None:
        return next((c for c in cands if reader.has(c)), None)

    def stream_dfly():
        # 1. mtp_fusion (`fuse012`)
        fp_cands = [f"{pfx}mtp_fusion.", pfx]
        fp = next((c for c in fp_cands if reader.has(f"{c}eh_proj.weight")), pfx)
        yield emit_linear(emit, "dfly.eh_proj.weight", reader.get(f"{fp}eh_proj.weight"), group_size)
        for nm in ("enorm.weight", "hnorm.weight"):
            k = _first([f"{fp}{nm}", f"{pfx}{nm}"])
            if k is not None:
                yield emit(f"dfly.{nm}", reader.get(k), "bf16")
        for gnm in ("gate", "gate1", "gate2"):
            k = _first([f"{fp}{gnm}", f"{pfx}{gnm}", f"{fp}{gnm}.weight"])
            if k is not None:
                yield emit(f"dfly.{gnm}", reader.get(k).to(torch.float32).reshape(-1), "f32")

        # 2. Dense Gated-MLA decoder layers (`0..<d_layers`)
        for l in range(d_layers):
            src_b = reader.first_present(f"{pfx}layers.{l}.input_layernorm.weight", f"{pfx}{l}.input_layernorm.weight")
            lb = src_b.rsplit("input_layernorm.weight", 1)[0]
            ob = f"dfly.layers.{l}."
            yield emit(f"{ob}input_layernorm.weight", reader.get(f"{lb}input_layernorm.weight"), "bf16")
            if reader.has(f"{lb}post_attention_layernorm.weight"):
                yield emit(f"{ob}post_attention_layernorm.weight", reader.get(f"{lb}post_attention_layernorm.weight"), "bf16")
            sa = f"{lb}self_attn."
            osa = f"{ob}self_attn."
            yield emit_linear(emit, f"{osa}q_a_proj.weight", reader.get(f"{sa}q_a_proj.weight"), group_size)
            yield emit(f"{osa}q_a_layernorm.weight", reader.get(f"{sa}q_a_layernorm.weight"), "bf16")
            qb = deinterleave_qb(reader.get(f"{sa}q_b_proj.weight"), q_heads, nope, rope)
            yield emit_linear(emit, f"{osa}q_b_proj.weight", qb, group_size)
            if reader.has(f"{sa}kv_a_proj_with_mqa.weight"):
                yield emit_linear(emit, f"{osa}kv_a_proj_with_mqa.weight", reader.get(f"{sa}kv_a_proj_with_mqa.weight"), group_size)
            if reader.has(f"{sa}kv_a_layernorm.weight"):
                yield emit(f"{osa}kv_a_layernorm.weight", reader.get(f"{sa}kv_a_layernorm.weight"), "bf16")
            if reader.has(f"{sa}kv_b_proj.weight"):
                yield emit_kv_b_aq(emit, f"{osa}kv_b_proj.weight", reader.get(f"{sa}kv_b_proj.weight"), kv_b_quant)
            yield emit_linear(emit, f"{osa}o_proj.weight", reader.get(f"{sa}o_proj.weight"), group_size)
            if reader.has(f"{sa}linear_gate.weight"):
                yield emit_linear(emit, f"{osa}linear_gate.weight", reader.get(f"{sa}linear_gate.weight"), group_size)
            if reader.has(f"{sa}post_proj_norm.weight"):
                yield emit(f"{osa}post_proj_norm.weight", reader.get(f"{sa}post_proj_norm.weight"), "bf16")
            if reader.has(f"{sa}learnable_sink_param"):
                yield emit(f"{osa}learnable_sink_param", reader.get(f"{sa}learnable_sink_param").to(torch.float32), "f32")
            for k in ("gate_proj", "up_proj", "down_proj"):
                if reader.has(f"{lb}mlp.{k}.weight"):
                    yield emit_linear(emit, f"{ob}mlp.{k}.weight", reader.get(f"{lb}mlp.{k}.weight"), group_size)
            if reader.has(f"{lb}mlp.post_fc2_norm.weight"):
                yield emit(f"{ob}mlp.post_fc2_norm.weight", reader.get(f"{lb}mlp.post_fc2_norm.weight"), "bf16")

        # 3. Final norm + dfly.lm_head (`Tile16_W4A8_G128`)
        fn_k = _first([f"{pfx}final_norm.weight", f"{pfx}norm.weight"])
        if fn_k is not None:
            yield emit("dfly.norm.weight", reader.get(fn_k), "bf16")
        if reader.has(f"{pfx}lm_head.weight_packed") or reader.has(f"{pfx}lm_head.weight"):
            yield _emit_w4a8_or_bf16(reader, emit, f"{pfx}lm_head", "dfly.lm_head.weight", group_size, swizzle_ct)

        # 4. Sequential 7-slot logit_correction
        lc = f"{pfx}logit_correction."
        if reader.has(f"{lc}hidden_norm.weight"):
            yield emit("dfly.logit_correction.hidden_norm.weight", reader.get(f"{lc}hidden_norm.weight"), "bf16")
            yield emit("dfly.logit_correction.embed_norm.weight", reader.get(f"{lc}embed_norm.weight"), "bf16")
            if reader.has(f"{lc}slot_scale"):
                yield emit("dfly.logit_correction.slot_scale", reader.get(f"{lc}slot_scale").to(torch.float32).reshape(-1), "f32")
            for k in ("gate_proj", "up_proj", "down_proj"):
                yield _emit_w4a8_or_bf16(reader, emit, f"{lc}{k}", f"dfly.logit_correction.{k}.weight", group_size, swizzle_ct)
            yield _emit_lc_out_proj(reader, emit, f"{lc}out_proj", "dfly.logit_correction.out_proj.weight", group_size, lc_out_quant, swizzle_ct)

        # 5. Confidence head (`F32` exact dot product)
        ch = f"{pfx}confidence_head."
        ch_w = _first([f"{ch}proj.weight", f"{ch}weight"])
        ch_b = _first([f"{ch}proj.bias", f"{ch}bias"])
        if ch_w is not None:
            yield emit("dfly.confidence_head.weight", reader.get(ch_w).to(torch.float32), "f32")
            if ch_b is not None:
                yield emit("dfly.confidence_head.bias", reader.get(ch_b).to(torch.float32).reshape(-1), "f32")

    out_qwp.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out_qwp.parent, prefix=".dfly-", suffix=".qwp", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        pack_file(stream_dfly(), tmp_path, {
            "model_id": MODEL_ID[mt],
            "geometry_digest": hashlib.sha256(geo_str.encode()).hexdigest(),
            "source": source_id or str(source),
            "sha256_source": h_src.hexdigest(),
            "quant_recorded": f"dfly21__dense_w8a8_g{group_size}__head_w4a8_g{group_size}__kvb_{kv_b_quant}__lcout_{lc_out_quant}",
            "dense_quant": f"w8a8_g{group_size}",
            "head_quant": f"w4a8_g{group_size}",
            "role": "dfly21_drafter",
        })
        audit_pack(tmp_path, expected_shapes=expected_shapes)
        tmp_path.replace(out_qwp)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    out_qwp.with_name(out_qwp.name + ".sha256").write_text(f"{sha256(out_qwp)}  {out_qwp.name}\n")
    return {"dfly_qwp": str(out_qwp), "stats": stats, "layers": d_layers}
