"""Lossless HF INT4/INT8 (MLX-affine, compressed-tensors, w8a8_int8, AWQ, AutoRound/GPTQ) -> QWP1."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hf_import_common import (  # noqa: F401
    AQ_KEEP_SUBSTRS,
    EXPERT_PROJ_RE,
    F32_SUBSTRS,
    GDN_AB_SUFFIXES,
    MAGIC,
    QKV_RE,
    QWP1Writer,
    RAW_SUBSTRS,
    SWITCH_MLP_RE,
    ShardReader,
    _f32_to_bf16_u16,
    _tensor_to_np,
    is_f32_base,
    is_ple_embedding_key,
    is_raw_base,
    is_zero_centered_rmsnorm_key,
    normalize_base_name,
    run_staged_import,
    safe_offset_from_bias,
    sha256_file,
    should_subtract_unit_rmsnorm,
)
from hq_blocks import quant_hq_blocks
from w4a8_tile16 import (
    W4A8_VALID_GROUPS,
    W8A8_VALID_GROUPS,
    mlx_u8_to_w8a8_tile16,
    pack_q_to_aq_blocks,
    swizzle_q4_to_tile16_w4a8,
    swizzle_q8_to_tile16_w8a8,
)

# AWQ GEMM packs 8 4-bit values per int32 in column order [0, 2, 4, 6, 1, 3, 5, 7].
AWQ_REVERSE_SHIFTS = np.array([0, 16, 4, 20, 8, 24, 12, 28], dtype=np.int32)
_IGNORED_QUANT_SUFFIXES = (".weight_shape", ".k_scale", ".v_scale", ".input_scale", ".input_zero_point")


def unpack_mlx_affine(weight_u32: np.ndarray, bits: int) -> np.ndarray:
    w = np.ascontiguousarray(weight_u32).view(np.uint32)
    if bits == 6:
        b = w.view(np.uint8)
        n_groups = b.shape[-1] // 3
        bg = b.reshape(*b.shape[:-1], n_groups, 3)
        b0, b1, b2 = bg[..., 0], bg[..., 1], bg[..., 2]
        v0 = b0 & np.uint8(0x3F)
        v1 = ((b0 >> np.uint8(6)) | (b1 << np.uint8(2))) & np.uint8(0x3F)
        v2 = ((b1 >> np.uint8(4)) | (b2 << np.uint8(4))) & np.uint8(0x3F)
        v3 = (b2 >> np.uint8(2)) & np.uint8(0x3F)
        return np.ascontiguousarray(np.stack([v0, v1, v2, v3], axis=-1).reshape(*w.shape[:-1], n_groups * 4), dtype=np.uint8)
    if bits not in (2, 4, 8):
        raise ValueError(f"Unsupported MLX affine bits={bits}")
    per_word = 32 // bits
    mask = (1 << bits) - 1
    shifts = np.arange(per_word, dtype=np.uint32) * bits
    unpacked = (w[..., :, None] >> shifts) & np.uint32(mask)
    return np.ascontiguousarray(unpacked.reshape(*w.shape[:-1], w.shape[-1] * per_word), dtype=np.uint8)


def unpack_ct_pack_quantized(weight_packed: np.ndarray, weight_shape: tuple[int, int] | None = None, bits: int = 4) -> np.ndarray:
    wp = np.ascontiguousarray(weight_packed).view(np.uint32)
    per_word = 32 // bits
    mask = (1 << bits) - 1
    shifts = np.arange(per_word, dtype=np.uint32) * bits
    q = ((wp[..., :, None] >> shifts) & np.uint32(mask)).reshape(wp.shape[0], wp.shape[1] * per_word)
    if weight_shape is not None:
        q = q[: weight_shape[0], : weight_shape[1]]
    return np.ascontiguousarray(q, dtype=np.uint8)


def unpack_awq_gemm_q4(qweight: np.ndarray) -> np.ndarray:
    qw = np.ascontiguousarray(qweight).view(np.uint32)
    k, n_words = qw.shape
    unpacked = ((qw[:, :, None] >> AWQ_REVERSE_SHIFTS.astype(np.uint32)) & np.uint32(0xF)).reshape(k, n_words * 8)
    return np.ascontiguousarray(unpacked.T, dtype=np.uint8)


def unpack_awq_gemm_qzeros(qzeros: np.ndarray) -> np.ndarray:
    qz = np.ascontiguousarray(qzeros).view(np.uint32)
    kg, n_words = qz.shape
    unpacked = ((qz[:, :, None] >> AWQ_REVERSE_SHIFTS.astype(np.uint32)) & np.uint32(0xF)).reshape(kg, n_words * 8)
    return np.ascontiguousarray(unpacked.T, dtype=np.uint8)


def unpack_gptq_qweight_q4(qweight: np.ndarray) -> np.ndarray:
    qw = np.ascontiguousarray(qweight).view(np.uint32)
    k_words, n = qw.shape
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    unpacked = ((qw[:, None, :] >> shifts[None, :, None]) & np.uint32(0xF)).reshape(k_words * 8, n)
    return np.ascontiguousarray(unpacked.T, dtype=np.uint8)


def unpack_gptq_qzeros_q4(qzeros: np.ndarray, add_one: bool | None = None) -> np.ndarray:
    qz = np.ascontiguousarray(qzeros).view(np.uint32)
    kg, n_words = qz.shape
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    raw = ((qz[:, :, None] >> shifts) & np.uint32(0xF)).reshape(kg, n_words * 8)
    if add_one is None:
        uniq = np.unique(raw)
        add_one = not (uniq.size == 1 and int(uniq[0]) == 8)
    return np.ascontiguousarray((raw + (1 if add_one else 0)).T, dtype=np.uint8)


def dequant_to_f32(q_u8: np.ndarray, scales: np.ndarray, biases: np.ndarray) -> np.ndarray:
    g = q_u8.shape[-1] // scales.shape[-1]
    sc = scales.astype(np.float32)[..., None]
    bi = biases.astype(np.float32)[..., None]
    qf = q_u8.astype(np.float32).reshape(*q_u8.shape[:-1], scales.shape[-1], g)
    return (qf * sc + bi).reshape(q_u8.shape)


def quant_f32_to_aq8(w: np.ndarray, group_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, k = w.shape
    wg = w.astype(np.float32).reshape(n, k // group_size, group_size)
    amax = np.max(np.abs(wg), axis=-1)
    scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(wg / scale[..., None]) + 128.0, 0.0, 255.0).astype(np.uint8).reshape(n, k)
    sc_f16 = scale.astype(np.float16)
    bias = (-128.0 * sc_f16.astype(np.float32)).astype(np.float16)
    return q, sc_f16, bias


def quant_f32_to_w4a8(w: np.ndarray, group_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, k = w.shape
    wg = w.astype(np.float32).reshape(n, k // group_size, group_size)
    amax = np.max(np.abs(wg), axis=-1)
    scale = np.where(amax > 0, amax / 7.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(wg / scale[..., None]) + 8.0, 0.0, 15.0).astype(np.uint8).reshape(n, k)
    return q, scale.astype(np.float16), np.full(scale.shape, -8.0, dtype=np.float16)


def _ct_weight_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    qc = cfg.get("quantization_config") or {}
    cgs = qc.get("config_groups") or {}
    if not cgs:
        return {}
    return (next(iter(cgs.values())) or {}).get("weights") or {}


def detect_format(cfg: dict[str, Any], key_names: set[str]) -> str:
    qc = cfg.get("quantization_config") or cfg.get("quantization") or {}
    qm = qc.get("quant_method")
    if qm in ("w8a8", "w8a8_int8"):
        return "w8a8_int8"
    if qm == "compressed-tensors":
        wcfg = _ct_weight_cfg(cfg)
        if int(wcfg.get("num_bits", 4)) == 8 or (
            not any(k.endswith(".weight_packed") for k in key_names)
            and any(k.endswith(".weight_scale") for k in key_names)
        ):
            return "w8a8_int8"
        return "compressed_tensors"
    if any(k.endswith(".weight_packed") for k in key_names):
        return "compressed_tensors"
    if any(k.endswith(".weight_scale") for k in key_names) and not any(k.endswith(".weight_packed") for k in key_names):
        return "w8a8_int8"
    if qm == "awq":
        if qc.get("version", "gemm") != "gemm":
            raise ValueError(f"Unsupported AWQ version: {qc.get('version')!r} (only 'gemm')")
        return "awq_gemm"
    if qm in ("gptq", "auto-round") or "autoround_version" in qc or any(k.endswith(".qweight") for k in key_names):
        return "autoround_gptq"
    if qc.get("mode") == "affine" or any(k.endswith(".biases") for k in key_names):
        return "mlx_affine"
    raise ValueError(f"Could not detect supported INT4/INT8 format from config keys={sorted(qc.keys())}")


def _mlx_entry_meta(cfg: dict[str, Any], raw_base: str) -> tuple[int, int]:
    qc = cfg.get("quantization_config") or cfg.get("quantization") or {}
    override = qc.get(raw_base)
    if isinstance(override, dict) and "bits" in override:
        return int(override["bits"]), int(override.get("group_size", qc["group_size"]))
    return int(qc["bits"]), int(qc["group_size"])


def _emit_mlx_linear(
    writer: QWP1Writer, reader: ShardReader, raw_base: str, out_name: str,
    bits: int, group: int, promote_bits: int | None = None,
) -> None:
    w_u32 = reader.get(f"{raw_base}.weight")
    sc = reader.get(f"{raw_base}.scales").astype(np.float32)
    bi = reader.get(f"{raw_base}.biases").astype(np.float32)
    q = unpack_mlx_affine(w_u32, bits)
    eff_bits = promote_bits if (promote_bits is not None and promote_bits > bits) else bits
    shape = list(q.shape)
    if is_raw_base(out_name):
        w_f32 = dequant_to_f32(q, sc, bi)
        writer.write_raw(out_name, w_f32, kind="f32" if is_f32_base(out_name) else "bf16")
        return
    keep_aq = any(tok in out_name for tok in AQ_KEEP_SUBSTRS)
    aligned_2d = q.ndim == 2 and q.shape[0] % 16 == 0 and q.shape[1] % group == 0
    if eff_bits == 4 and group in W4A8_VALID_GROUPS and not keep_aq and aligned_2d:
        off = safe_offset_from_bias(sc, bi).astype(np.float16)
        payload = swizzle_q4_to_tile16_w4a8(q, sc.astype(np.float16), off, group_size=group)
        writer.write_quant(out_name, shape, payload, {"bits": 4, "group": group, "vq": "w4a8"})
        return
    if eff_bits == 8 and group in W8A8_VALID_GROUPS and not keep_aq and aligned_2d:
        if bits < 8:
            w_f32 = dequant_to_f32(q, sc, bi)
            q, sc_h, bi_h = quant_f32_to_aq8(w_f32, group)
            sc, bi = sc_h.astype(np.float32), bi_h.astype(np.float32)
        payload = mlx_u8_to_w8a8_tile16(q, sc, bi, group_size=group)
        writer.write_quant(out_name, shape, payload, {"bits": 8, "group": group, "vq": "w8a8"})
        return
    if eff_bits in (4, 6, 8) and q.shape[-1] % group == 0:
        payload = pack_q_to_aq_blocks(q, sc.astype(np.float16), bi.astype(np.float16), bits=eff_bits, group_size=group)
        writer.write_quant(out_name, shape, payload, {"bits": eff_bits, "group": group, "vq": "aq"})
        return
    writer.write_raw(out_name, dequant_to_f32(q, sc, bi), kind="bf16")


def import_mlx_affine(reader: ShardReader, cfg: dict[str, Any], writer: QWP1Writer, skip_ple: bool = False) -> None:
    keys = [k for k in sorted(reader.weight_map.keys()) if not (skip_ple and is_ple_embedding_key(k))]
    keep_vision_tower = any("spatial_conv" in k for k in keys)
    subtract_unit_rmsnorm = should_subtract_unit_rmsnorm(reader, cfg, keys)
    quant_bases = {k[:-len(".biases")] for k in keys if k.endswith(".biases")}

    qkv_groups: dict[str, dict[str, tuple[str, int, int]]] = {}
    for qb in quant_bases:
        m = QKV_RE.match(normalize_base_name(qb, keep_vision_tower=keep_vision_tower))
        if m:
            qkv_groups.setdefault(m.group(1), {})[m.group(2)] = (qb, *_mlx_entry_meta(cfg, qb))
    promote_map: dict[str, int] = {}
    for parts in qkv_groups.values():
        if len(parts) == 3 and len({v[1] for v in parts.values()}) > 1:
            max_b = max(v[1] for v in parts.values())
            for qb, _, _ in parts.values():
                promote_map[qb] = max_b

    switch_groups: dict[str, dict[str, str]] = {}
    for qb in sorted(quant_bases):
        norm = normalize_base_name(qb, keep_vision_tower=keep_vision_tower)
        sm = SWITCH_MLP_RE.match(norm)
        if sm:
            switch_groups.setdefault(sm.group(1), {})[sm.group(2)] = qb
            continue
        bits, group = _mlx_entry_meta(cfg, qb)
        _emit_mlx_linear(writer, reader, qb, f"{norm}.weight", bits, group, promote_bits=promote_map.get(qb))

    for mlp_prefix, parts in sorted(switch_groups.items()):
        gb, ub, db = parts["gate_proj"], parts["up_proj"], parts["down_proj"]
        g_bits, g_grp = _mlx_entry_meta(cfg, gb)
        qg = unpack_mlx_affine(reader.get(f"{gb}.weight"), g_bits)
        sg = reader.get(f"{gb}.scales").astype(np.float32)
        bg = reader.get(f"{gb}.biases").astype(np.float32)
        qu = unpack_mlx_affine(reader.get(f"{ub}.weight"), g_bits)
        su = reader.get(f"{ub}.scales").astype(np.float32)
        bu = reader.get(f"{ub}.biases").astype(np.float32)
        q_gu, s_gu, b_gu = np.concatenate([qg, qu], axis=1), np.concatenate([sg, su], axis=1), np.concatenate([bg, bu], axis=1)
        _emit_mlx_expert(writer, f"{mlp_prefix}.experts.gate_up_proj", q_gu, s_gu, b_gu, g_bits, g_grp)
        del qg, qu, sg, su, bg, bu, q_gu, s_gu, b_gu

        d_bits, d_grp = _mlx_entry_meta(cfg, db)
        qd = unpack_mlx_affine(reader.get(f"{db}.weight"), d_bits)
        sd = reader.get(f"{db}.scales").astype(np.float32)
        bd = reader.get(f"{db}.biases").astype(np.float32)
        _emit_mlx_expert(writer, f"{mlp_prefix}.experts.down_proj", qd, sd, bd, d_bits, d_grp)

    consumed = {f"{qb}.{sfx}" for qb in quant_bases for sfx in ("weight", "scales", "biases")}
    for k in keys:
        if k in consumed:
            continue
        norm = normalize_base_name(k, keep_vision_tower=keep_vision_tower)
        arr = reader.get(k)
        if norm.endswith(".conv.conv.weight") and arr.ndim == 3 and arr.shape[-1] == 1:
            arr = np.ascontiguousarray(arr[..., 0])
        elif norm.endswith(".spatial_conv.weight") and arr.ndim == 4 and arr.shape[-1] == 1:
            arr = np.ascontiguousarray(np.transpose(arr, (0, 3, 1, 2)))
        if subtract_unit_rmsnorm and is_zero_centered_rmsnorm_key(norm):
            arr = arr.astype(np.float32) - 1.0
        writer.write_raw(norm, arr, kind="f32" if is_f32_base(norm) else "bf16")


def _emit_mlx_expert(
    writer: QWP1Writer, name: str, q: np.ndarray, sc: np.ndarray, bi: np.ndarray, bits: int, grp: int
) -> None:
    e = q.shape[0]
    if bits == 4 and grp in W4A8_VALID_GROUPS and q.shape[1] % 16 == 0:
        off = safe_offset_from_bias(sc, bi).astype(np.float16)
        pay = swizzle_q4_to_tile16_w4a8(q, sc.astype(np.float16), off, group_size=grp)
        writer.write_quant(name, list(q.shape), pay, {"bits": 4, "group": grp, "vq": "w4a8"}, experts=e)
    elif bits == 8 and grp in W8A8_VALID_GROUPS and q.shape[1] % 16 == 0:
        pay = mlx_u8_to_w8a8_tile16(q, sc, bi, group_size=grp)
        writer.write_quant(name, list(q.shape), pay, {"bits": 8, "group": grp, "vq": "w8a8"}, experts=e)
    else:
        pay = pack_q_to_aq_blocks(q, sc.astype(np.float16), bi.astype(np.float16), bits, grp)
        writer.write_quant(name, list(q.shape), pay, {"bits": bits, "group": grp, "vq": "aq"}, experts=e)


def _broadcast_int8_scale(ws: np.ndarray, n: int, k: int, cfg_group: int | None) -> tuple[np.ndarray, int]:
    sc = np.ascontiguousarray(ws, dtype=np.float32)
    if sc.ndim == 1:
        sc = sc[:, None]
    if sc.shape[0] != n:
        raise ValueError(f"w8a8_int8 scale rows {sc.shape[0]} != weight rows {n}")
    if sc.shape[1] == 1:
        grp = cfg_group if cfg_group in W8A8_VALID_GROUPS and k % cfg_group == 0 else (128 if k % 128 == 0 else 64)
        return np.broadcast_to(sc, (n, k // grp)).copy(), grp
    grp = k // sc.shape[1]
    if k % sc.shape[1] != 0 or grp not in W8A8_VALID_GROUPS:
        raise ValueError(f"Unsupported w8a8_int8 group={grp} for shape=({n}, {k}), scale={sc.shape}")
    return sc, grp


def import_w8a8_int8(reader: ShardReader, cfg: dict[str, Any], writer: QWP1Writer) -> None:
    wcfg = _ct_weight_cfg(cfg)
    raw_grp = wcfg.get("group_size")
    cfg_group = int(raw_grp) if isinstance(raw_grp, int) and raw_grp > 0 else None
    keys = sorted(reader.weight_map.keys())
    scale_bases = {k[:-len(".weight_scale")] for k in keys if k.endswith(".weight_scale")}
    consumed: set[str] = set()
    seen_groups: set[int] = set()

    for sb in sorted(scale_bases):
        norm = normalize_base_name(sb)
        ws = reader.get(f"{sb}.weight_scale")
        if reader.has(f"{sb}.weight_packed"):
            wp = reader.get(f"{sb}.weight_packed")
            wshape = tuple(int(x) for x in reader.get(f"{sb}.weight_shape").tolist()) if reader.has(f"{sb}.weight_shape") else None
            q_u8 = unpack_ct_pack_quantized(wp, wshape, bits=8)
            consumed.update((f"{sb}.weight_packed", f"{sb}.weight_scale"))
            sc, grp = _broadcast_int8_scale(ws, q_u8.shape[0], q_u8.shape[1], cfg_group)
            if reader.has(f"{sb}.weight_zero_point"):
                zp = reader.get(f"{sb}.weight_zero_point").astype(np.float32)
                if zp.shape != sc.shape:
                    zp = np.broadcast_to(zp if zp.size == 1 else zp.reshape(q_u8.shape[0], -1), sc.shape)
                bi = -zp * sc
                consumed.add(f"{sb}.weight_zero_point")
            else:
                bi = -128.0 * sc
            q_i8 = (q_u8.astype(np.int16) - 128).astype(np.int8)
            bi_prime = bi + 128.0 * sc
        else:
            w_raw = reader.get(f"{sb}.weight")
            if w_raw.dtype != np.int8:
                raise ValueError(f"{sb}.weight expected int8 for w8a8_int8, got {w_raw.dtype}")
            q_i8 = np.ascontiguousarray(w_raw, dtype=np.int8)
            consumed.update((f"{sb}.weight", f"{sb}.weight_scale"))
            sc, grp = _broadcast_int8_scale(ws, q_i8.shape[0], q_i8.shape[1], cfg_group)
            if reader.has(f"{sb}.weight_zero_point"):
                zp = reader.get(f"{sb}.weight_zero_point").astype(np.float32)
                zp_b = np.broadcast_to(zp if zp.size == 1 else zp.reshape(q_i8.shape[0], -1), sc.shape)
                bi_prime = -zp_b * sc
                consumed.add(f"{sb}.weight_zero_point")
            else:
                bi_prime = np.zeros_like(sc, dtype=np.float32)

        for opt in (".weight_shape", ".input_scale", ".input_zero_point"):
            if reader.has(f"{sb}{opt}"):
                consumed.add(f"{sb}{opt}")

        seen_groups.add(grp)
        if not is_raw_base(norm) and not any(t in norm for t in AQ_KEEP_SUBSTRS) and q_i8.shape[0] % 16 == 0 and q_i8.shape[1] % grp == 0:
            pay = swizzle_q8_to_tile16_w8a8(q_i8, sc.astype(np.float16), bi_prime.astype(np.float16), group_size=grp)
            writer.write_quant(f"{norm}.weight", list(q_i8.shape), pay, {"bits": 8, "group": grp, "vq": "w8a8"})
        else:
            q_u8_out = (q_i8.astype(np.int16) + 128).astype(np.uint8)
            bi_u8 = (bi_prime - 128.0 * sc).astype(np.float16)
            pay = pack_q_to_aq_blocks(q_u8_out, sc.astype(np.float16), bi_u8, bits=8, group_size=grp)
            writer.write_quant(f"{norm}.weight", list(q_i8.shape), pay, {"bits": 8, "group": grp, "vq": "aq"})

    fallback_grp = cfg_group if cfg_group in W8A8_VALID_GROUPS else (sorted(seen_groups)[0] if seen_groups else 128)
    for k in keys:
        if k in consumed or k.endswith(_IGNORED_QUANT_SUFFIXES):
            continue
        norm = normalize_base_name(k)
        arr = reader.get(k)
        if (
            not is_raw_base(norm)
            and norm != "lm_head.weight"
            and not any(t in norm for t in AQ_KEEP_SUBSTRS)
            and fallback_grp in W8A8_VALID_GROUPS
            and arr.ndim == 2
            and arr.shape[0] % 16 == 0
            and arr.shape[1] % fallback_grp == 0
        ):
            q_u8, sc_h, _ = quant_f32_to_aq8(arr, fallback_grp)
            q_i8 = (q_u8.astype(np.int16) - 128).astype(np.int8)
            bi_zero = np.zeros_like(sc_h, dtype=np.float16)
            pay = swizzle_q8_to_tile16_w8a8(q_i8, sc_h, bi_zero, group_size=fallback_grp)
            writer.write_quant(norm, list(arr.shape), pay, {"bits": 8, "group": fallback_grp, "vq": "w8a8"})
        else:
            writer.write_raw(norm, arr, kind="f32" if is_f32_base(norm) else "bf16")


def import_compressed_tensors(reader: ShardReader, cfg: dict[str, Any], writer: QWP1Writer) -> None:
    grp_cfg = _ct_weight_cfg(cfg)
    group = int(grp_cfg["group_size"])
    sym = bool(grp_cfg.get("symmetric", True))
    keys = sorted(reader.weight_map.keys())
    packed_bases = {k[:-len(".weight_packed")] for k in keys if k.endswith(".weight_packed")}
    consumed: set[str] = set()
    for pb in sorted(packed_bases):
        norm = normalize_base_name(pb)
        wp = reader.get(f"{pb}.weight_packed")
        ws = reader.get(f"{pb}.weight_scale").astype(np.float16)
        wshape = tuple(int(x) for x in reader.get(f"{pb}.weight_shape").tolist()) if reader.has(f"{pb}.weight_shape") else None
        q = unpack_ct_pack_quantized(wp, wshape)
        consumed.update((f"{pb}.weight_packed", f"{pb}.weight_scale"))
        if reader.has(f"{pb}.weight_shape"):
            consumed.add(f"{pb}.weight_shape")
        if reader.has(f"{pb}.weight_zero_point"):
            consumed.add(f"{pb}.weight_zero_point")
            zp_raw = reader.get(f"{pb}.weight_zero_point")
            zp = unpack_ct_pack_quantized(zp_raw, (q.shape[0], q.shape[1] // group)).astype(np.float32) if zp_raw.dtype in (np.int32, np.uint32) else zp_raw.astype(np.float32)
            off = (-zp).astype(np.float16)
        elif sym:
            off = np.full(ws.shape, -8.0, dtype=np.float16)
        else:
            raise ValueError(f"{pb}: asymmetric compressed-tensors tensor missing weight_zero_point")
        if not is_raw_base(norm) and not any(t in norm for t in AQ_KEEP_SUBSTRS) and q.shape[0] % 16 == 0 and q.shape[1] % group == 0:
            payload = swizzle_q4_to_tile16_w4a8(q, ws, off, group_size=group)
            writer.write_quant(f"{norm}.weight", list(q.shape), payload, {"bits": 4, "group": group, "vq": "w4a8"})
        else:
            bias = (ws.astype(np.float32) * off.astype(np.float32)).astype(np.float16)
            payload = pack_q_to_aq_blocks(q, ws, bias, bits=4, group_size=group)
            writer.write_quant(f"{norm}.weight", list(q.shape), payload, {"bits": 4, "group": group, "vq": "aq"})

    for k in keys:
        if k in consumed or k.endswith(_IGNORED_QUANT_SUFFIXES):
            continue
        norm = normalize_base_name(k)
        base = norm[:-len(".weight")] if norm.endswith(".weight") else norm
        arr = reader.get(k)
        if base.endswith(GDN_AB_SUFFIXES) and arr.ndim == 2 and arr.shape[0] % 16 == 0 and arr.shape[1] % group == 0:
            q, sc, off = quant_f32_to_w4a8(arr, group)
            payload = swizzle_q4_to_tile16_w4a8(q, sc, off, group_size=group)
            writer.write_quant(norm, list(arr.shape), payload, {"bits": 4, "group": group, "vq": "w4a8"})
        elif norm.startswith("mtp.") and not is_raw_base(norm) and arr.ndim == 2 and arr.shape[1] % group == 0:
            q8, sc8, bi8 = quant_f32_to_aq8(arr, group)
            pay8 = pack_q_to_aq_blocks(q8, sc8, bi8, bits=8, group_size=group)
            writer.write_quant(norm, list(arr.shape), pay8, {"bits": 8, "group": group, "vq": "aq"})
        else:
            writer.write_raw(norm, arr, kind="f32" if is_f32_base(norm) else "bf16")


def _import_awq_or_gptq(reader: ShardReader, cfg: dict[str, Any], writer: QWP1Writer, fmt: str) -> None:
    qc = cfg["quantization_config"]
    group = int(qc["group_size"])
    keys = sorted(reader.weight_map.keys())
    qw_bases = {k[:-len(".qweight")] for k in keys if k.endswith(".qweight")}
    raw_bases = {k[:-len(".weight")] for k in keys if k.endswith(".weight") and k[:-len(".weight")] not in qw_bases}
    unpack_w = unpack_awq_gemm_q4 if fmt == "awq_gemm" else unpack_gptq_qweight_q4
    unpack_z = unpack_awq_gemm_qzeros if fmt == "awq_gemm" else unpack_gptq_qzeros_q4
    sym = bool(qc.get("sym", False))

    def load_q4(base: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = unpack_w(reader.get(f"{base}.qweight"))
        sc = np.ascontiguousarray(reader.get(f"{base}.scales").T, dtype=np.float16)
        if reader.has(f"{base}.qzeros"):
            off = (-unpack_z(reader.get(f"{base}.qzeros")).astype(np.float32)).astype(np.float16)
        elif sym:
            off = np.full(sc.shape, -8.0, dtype=np.float16)
        else:
            raise ValueError(f"{base}: missing qzeros on non-symmetric {fmt}")
        return q, sc, off

    expert_quant: dict[str, dict[int, dict[str, str]]] = {}
    expert_raw: dict[str, dict[int, dict[str, str]]] = {}
    consumed: set[str] = set()
    for qb in sorted(qw_bases):
        norm = normalize_base_name(qb)
        m = EXPERT_PROJ_RE.match(norm)
        consumed.update(f"{qb}.{s}" for s in ("qweight", "scales", "qzeros", "g_idx") if reader.has(f"{qb}.{s}"))
        if m:
            expert_quant.setdefault(m.group(1), {}).setdefault(int(m.group(2)), {})[m.group(3)] = qb
            continue
        q, sc, off = load_q4(qb)
        if not is_raw_base(norm) and group in W4A8_VALID_GROUPS and q.shape[0] % 16 == 0 and q.shape[1] % group == 0 and not any(t in norm for t in AQ_KEEP_SUBSTRS):
            writer.write_quant(f"{norm}.weight", list(q.shape), swizzle_q4_to_tile16_w4a8(q, sc, off, group_size=group), {"bits": 4, "group": group, "vq": "w4a8"})
        else:
            bias = (sc.astype(np.float32) * off.astype(np.float32)).astype(np.float16)
            writer.write_quant(f"{norm}.weight", list(q.shape), pack_q_to_aq_blocks(q, sc, bias, bits=4, group_size=group), {"bits": 4, "group": group, "vq": "aq"})

    for rb in sorted(raw_bases):
        m = EXPERT_PROJ_RE.match(normalize_base_name(rb))
        if m:
            expert_raw.setdefault(m.group(1), {}).setdefault(int(m.group(2)), {})[m.group(3)] = f"{rb}.weight"
            consumed.add(f"{rb}.weight")

    for prefix, by_e in sorted(expert_quant.items()):
        e_ids = sorted(by_e.keys())
        gu_q, gu_s, gu_o, d_q, d_s, d_o = [], [], [], [], [], []
        for eid in e_ids:
            qg, sg, og = load_q4(by_e[eid]["gate_proj"])
            qu, su, ou = load_q4(by_e[eid]["up_proj"])
            gu_q.append(np.concatenate([qg, qu], axis=0))
            gu_s.append(np.concatenate([sg, su], axis=0))
            gu_o.append(np.concatenate([og, ou], axis=0))
            qd, sd, od = load_q4(by_e[eid]["down_proj"])
            d_q.append(qd); d_s.append(sd); d_o.append(od)
        q_gu, s_gu, o_gu = np.stack(gu_q, 0), np.stack(gu_s, 0), np.stack(gu_o, 0)
        writer.write_quant(f"{prefix}.gate_up_proj", list(q_gu.shape), swizzle_q4_to_tile16_w4a8(q_gu, s_gu, o_gu, group_size=group),
                           {"bits": 4, "group": group, "vq": "w4a8"}, experts=len(e_ids))
        q_d, s_d, o_d = np.stack(d_q, 0), np.stack(d_s, 0), np.stack(d_o, 0)
        writer.write_quant(f"{prefix}.down_proj", list(q_d.shape), swizzle_q4_to_tile16_w4a8(q_d, s_d, o_d, group_size=group),
                           {"bits": 4, "group": group, "vq": "w4a8"}, experts=len(e_ids))

    aq8_grp = 32 if fmt == "autoround_gptq" else group
    for prefix, by_e in sorted(expert_raw.items()):
        e_ids = sorted(by_e.keys())
        gu = np.stack([np.concatenate([reader.get(by_e[e]["gate_proj"]), reader.get(by_e[e]["up_proj"])], axis=0) for e in e_ids], 0).astype(np.float32)
        d = np.stack([reader.get(by_e[e]["down_proj"]) for e in e_ids], 0).astype(np.float32)
        gu_slabs = [quant_hq_blocks(gu[i], 8, aq8_grp) for i in range(len(e_ids))]
        writer.write_quant(f"{prefix}.gate_up_proj", list(gu.shape), np.concatenate([b for b, _ in gu_slabs], axis=0),
                           {"bits": 8, "group": gu_slabs[0][1]}, experts=len(e_ids))
        d_slabs = [quant_hq_blocks(d[i], 8, aq8_grp) for i in range(len(e_ids))]
        writer.write_quant(f"{prefix}.down_proj", list(d.shape), np.concatenate([b for b, _ in d_slabs], axis=0),
                           {"bits": 8, "group": d_slabs[0][1]}, experts=len(e_ids))

    for k in keys:
        if k in consumed or k.endswith(".g_idx"):
            continue
        norm = normalize_base_name(k)
        arr = reader.get(k)
        if not is_raw_base(norm) and arr.ndim == 2 and arr.shape[1] % aq8_grp == 0 and not any(t in norm for t in AQ_KEEP_SUBSTRS):
            blk, eff_grp = quant_hq_blocks(arr, 8, aq8_grp)
            writer.write_quant(norm, list(arr.shape), blk, {"bits": 8, "group": eff_grp})
        else:
            writer.write_raw(norm, arr, kind="f32" if is_f32_base(norm) else "bf16")


def import_hf_int4(
    source: Path,
    destination: Path,
    source_id: str | None = None,
    reuse_ngram_from: Path | None = None,
    geometry_digest_from: Path | None = None,
) -> dict[str, Any]:
    cfg = json.loads((source / "config.json").read_text())
    reader = ShardReader(source)
    fmt = detect_format(cfg, set(reader.weight_map.keys()))
    qc = cfg.get("quantization_config") or cfg.get("quantization") or {}
    is_w8 = fmt == "w8a8_int8" or (fmt == "mlx_affine" and int(qc.get("bits", 4)) == 8)
    prefix = "tile16_w8a8" if is_w8 else "tile16_w4a8"
    prov: dict[str, Any] = {
        "source": source_id or str(source),
        "format_imported": fmt,
        "quant_recorded": f"{prefix}_{fmt}",
    }
    if geometry_digest_from is not None:
        from verify import read_header

        ref_h, _ = read_header(Path(geometry_digest_from) / "model.qwp" if Path(geometry_digest_from).is_dir() else geometry_digest_from)
        for pk in ("geometry_digest", "geometry_hash", "model_id"):
            if pk in ref_h.get("provenance", {}):
                prov[pk] = ref_h["provenance"][pk]

    def body(writer: QWP1Writer) -> None:
        if fmt == "mlx_affine":
            import_mlx_affine(reader, cfg, writer, skip_ple=(reuse_ngram_from is not None))
        elif fmt == "w8a8_int8":
            import_w8a8_int8(reader, cfg, writer)
        elif fmt == "compressed_tensors":
            import_compressed_tensors(reader, cfg, writer)
        else:
            _import_awq_or_gptq(reader, cfg, writer, fmt)

    res = run_staged_import(source, destination, prov, reuse_ngram_from, geometry_digest_from, body)
    return {"format": fmt, **res}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source-id", default=None)
    ap.add_argument("--reuse-ngram-from", type=Path, default=None)
    ap.add_argument("--geometry-digest-from", type=Path, default=None)
    args = ap.parse_args()
    print(json.dumps(import_hf_int4(args.model, args.out, args.source_id, args.reuse_ngram_from, args.geometry_digest_from), sort_keys=True))


if __name__ == "__main__":
    main()
