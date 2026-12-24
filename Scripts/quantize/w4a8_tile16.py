"""Tile16_W4A8_G{64,128,256} and Tile16_W8A8_G{64,128} swizzlers and direct BF16 quantizers."""
from __future__ import annotations

import re
import numpy as np

LANE_FM = np.array([((lane >> 2) & 4) | ((lane >> 1) & 3) for lane in range(32)], dtype=np.intp)
LANE_FN = np.array([((lane >> 2) & 2) | (lane & 1) for lane in range(32)], dtype=np.intp)
W4A8_VALID_GROUPS = (64, 128, 256)
W8A8_VALID_GROUPS = (64, 128)
_TILE16_RE = re.compile(r"^(hq|w)([48])a8(?:_g(\d+))?$")
_W4A8_CLIP_ALPHAS = (1.0, 0.96, 0.92, 0.88, 0.84, 0.80)


def is_tile16_spec(spec) -> bool:
    """Return True if spec names a Tile16_W{4,8}A8 or rotated Tile16_HQ{4,8}A8 container."""
    return isinstance(spec, str) and bool(_TILE16_RE.match(spec.strip().lower()))


def is_rotated_tile16_spec(spec) -> bool:
    """Return True if spec names a rotated Tile16_HQ{4,8}A8 container."""
    if not isinstance(spec, str):
        return False
    m = _TILE16_RE.match(spec.strip().lower())
    return bool(m and m.group(1) == "hq")


def parse_tile16_spec(spec: str, default_group: int | None = None) -> tuple[int, int]:
    """Parse `(hq|w){4,8}a8[_g{64,128,256}]` into `(bits, group)`."""
    m = _TILE16_RE.match(spec.strip().lower())
    if not m:
        raise ValueError(f"Invalid Tile16 quant spec: {spec!r}")
    bits = int(m.group(2))
    valid = W4A8_VALID_GROUPS if bits == 4 else W8A8_VALID_GROUPS
    grp = int(m.group(3)) if m.group(3) else (default_group if default_group is not None else (256 if bits == 4 else 64))
    if grp not in valid:
        raise ValueError(f"Unsupported W{bits}A8 group_size={grp}; expected {valid}")
    return bits, grp


def format_tile16_spec(bits: int, group: int, rotated: bool = False) -> str:
    prefix = "hq" if rotated else "w"
    return f"{prefix}{bits}a8_g{group}"


def tile16_eligible(shape, group: int) -> bool:
    """Return True if 2D `[N,K]` or 3D `[E,N,K]` shape satisfies Tile16 alignment."""
    if len(shape) == 2:
        return int(shape[0]) > 0 and int(shape[1]) > 0 and int(shape[0]) % 16 == 0 and int(shape[1]) % group == 0
    if len(shape) == 3:
        return int(shape[0]) > 0 and int(shape[1]) > 0 and int(shape[2]) > 0 and int(shape[1]) % 16 == 0 and int(shape[2]) % group == 0
    return False


def resolve_any_or_tile16_spec(spec: str, default_group: int | None = None):
    """Parse a SWAR, Tile16, or legacy HQ/SHVQ/AQ spec into `(fmt_str, pack_spec)`."""
    from swar import format_swar_spec, is_swar_spec, parse_swar_spec
    if is_swar_spec(spec):
        bits, grp = parse_swar_spec(spec, default_group=default_group)
        fmt = format_swar_spec(bits, grp)
        return fmt, fmt
    if is_tile16_spec(spec):
        bits, grp = parse_tile16_spec(spec, default_group=default_group)
        fmt = format_tile16_spec(bits, grp, rotated=is_rotated_tile16_spec(spec))
        return fmt, fmt
    from shvq import format_any_quant_spec, parse_any_quant_spec
    parsed = parse_any_quant_spec(spec, default_group=default_group)
    return format_any_quant_spec(*parsed), parsed


def validate_tile16_basis_consistency(*specs) -> None:
    """Reject mixing standard-basis Tile16 specs with rotated HQ/SHVQ/HQ*A8 specs in one pack."""
    active = [s for s in specs if s is not None]
    if not active:
        return
    std_flags = [is_tile16_spec(s) and not is_rotated_tile16_spec(s) for s in active]
    if any(std_flags) and not all(std_flags):
        raise ValueError(f"cannot mix Tile16 standard-basis and rotated HQ/SHVQ bases in one pack: {active!r}")


def _to_f32_np(t) -> np.ndarray:
    try:
        import torch
        if isinstance(t, torch.Tensor):
            return np.ascontiguousarray(t.detach().to(torch.float32).cpu().numpy(), dtype=np.float32)
    except ImportError:
        pass
    return np.ascontiguousarray(t, dtype=np.float32)


def _quant_w4a8_2d_chunk(wc: np.ndarray, group_size: int, clip_search: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, k = wc.shape
    kg = k // group_size
    wg = wc.reshape(rows, kg, group_size)
    lo = wg.min(axis=-1, keepdims=True)
    hi = wg.max(axis=-1, keepdims=True)
    mid = 0.5 * (lo + hi)
    alphas = _W4A8_CLIP_ALPHAS if clip_search else (1.0,)
    best_q = np.zeros_like(wg, dtype=np.uint8)
    best_sc = np.zeros((rows, kg), dtype=np.uint16)
    best_off = np.zeros((rows, kg), dtype=np.uint16)
    best_mse = np.full((rows, kg), np.inf, dtype=np.float32)
    for alpha in alphas:
        lo_a = mid + alpha * (lo - mid)
        hi_a = mid + alpha * (hi - mid)
        raw_sc = (hi_a - lo_a) / 15.0
        # Guard offset = lo_a / scale against Float16 overflow (> 65504).
        sc_raw = np.maximum(raw_sc, np.abs(lo_a) / 32768.0)
        sc_f16 = sc_raw.astype(np.float16)
        sc_f32 = sc_f16.astype(np.float32)
        nz = sc_f32 > 0.0
        sc_safe = np.where(nz, sc_f32, 1.0)
        off_raw = np.where(nz, lo_a / sc_safe, 0.0)
        off_f16 = np.clip(off_raw, -65504.0, 65504.0).astype(np.float16)
        off_f32 = off_f16.astype(np.float32)
        qf = np.where(nz, np.clip(np.rint(wg / sc_safe - off_f32), 0.0, 15.0), 0.0)
        dq = (qf + off_f32) * sc_f32
        mse = np.mean((wg - dq) ** 2, axis=-1)
        better = mse < best_mse
        if np.any(better):
            best_mse = np.where(better, mse, best_mse)
            best_q = np.where(better[..., None], qf.astype(np.uint8), best_q)
            best_sc = np.where(better, sc_f16[..., 0].view(np.uint16), best_sc)
            best_off = np.where(better, off_f16[..., 0].view(np.uint16), best_off)
    return best_q.reshape(rows, k), best_sc, best_off


def _quant_w4a8_2d(w: np.ndarray, group_size: int, clip_search: bool, chunk_rows: int) -> np.ndarray:
    n, k = w.shape
    if not tile16_eligible((n, k), group_size):
        raise ValueError(f"Tile16_W4A8_G{group_size} requires N%16==0 and K%{group_size}==0, got ({n}, {k})")
    cr = max(16, (chunk_rows // 16) * 16)
    parts = []
    for r0 in range(0, n, cr):
        r1 = min(n, r0 + cr)
        q, sc_u16, off_u16 = _quant_w4a8_2d_chunk(w[r0:r1], group_size, clip_search)
        parts.append(_swizzle_q4_2d(q, sc_u16, off_u16, group_size))
    return parts[0] if len(parts) == 1 else np.ascontiguousarray(np.concatenate(parts, axis=0))


def quant_f32_to_tile16_w4a8(w, group_size: int = 64, clip_search: bool = False, chunk_rows: int = 512) -> np.ndarray:
    """Quantize BF16/FP32 `[N,K]` or `[E,N,K]` weights directly into `Tile16_W4A8_G{G}`."""
    if group_size not in W4A8_VALID_GROUPS:
        raise ValueError(f"Unsupported W4A8 group_size={group_size}; expected {W4A8_VALID_GROUPS}")
    arr = _to_f32_np(w)
    if arr.ndim == 2:
        return _quant_w4a8_2d(arr, group_size, clip_search, chunk_rows)
    if arr.ndim == 3:
        slabs = [_quant_w4a8_2d(arr[i], group_size, clip_search, chunk_rows) for i in range(arr.shape[0])]
        return np.ascontiguousarray(np.concatenate(slabs, axis=0))
    raise ValueError(f"w must be 2D or 3D, got {arr.shape}")


def _quant_w8a8_2d(w: np.ndarray, group_size: int, chunk_rows: int) -> np.ndarray:
    n, k = w.shape
    if not tile16_eligible((n, k), group_size):
        raise ValueError(f"Tile16_W8A8_G{group_size} requires N%16==0 and K%{group_size}==0, got ({n}, {k})")
    cr = max(16, (chunk_rows // 16) * 16)
    kg = k // group_size
    parts = []
    for r0 in range(0, n, cr):
        r1 = min(n, r0 + cr)
        wg = w[r0:r1].reshape(r1 - r0, kg, group_size)
        amax = np.abs(wg).max(axis=-1, keepdims=True)
        sc_f16 = (amax / 127.0).astype(np.float16)
        sc_f32 = sc_f16.astype(np.float32)
        nz = sc_f32 > 0.0
        sc_safe = np.where(nz, sc_f32, 1.0)
        q_i8 = np.where(nz, np.clip(np.rint(wg / sc_safe), -127.0, 127.0), 0.0).astype(np.int8)
        bi_u16 = np.zeros((r1 - r0, kg), dtype=np.uint16)
        parts.append(_swizzle_q8_2d(q_i8.reshape(r1 - r0, k), sc_f16[..., 0].view(np.uint16), bi_u16, group_size))
    return parts[0] if len(parts) == 1 else np.ascontiguousarray(np.concatenate(parts, axis=0))


def quant_f32_to_tile16_w8a8(w, group_size: int = 64, chunk_rows: int = 512) -> np.ndarray:
    """Quantize BF16/FP32 `[N,K]` or `[E,N,K]` weights symmetrically into `Tile16_W8A8_G{G}`."""
    if group_size not in W8A8_VALID_GROUPS:
        raise ValueError(f"Unsupported W8A8 group_size={group_size}; expected {W8A8_VALID_GROUPS}")
    arr = _to_f32_np(w)
    if arr.ndim == 2:
        return _quant_w8a8_2d(arr, group_size, chunk_rows)
    if arr.ndim == 3:
        slabs = [_quant_w8a8_2d(arr[i], group_size, chunk_rows) for i in range(arr.shape[0])]
        return np.ascontiguousarray(np.concatenate(slabs, axis=0))
    raise ValueError(f"w must be 2D or 3D, got {arr.shape}")


def dequant_tile16_w4a8(blob: np.ndarray, n: int, k: int, group_size: int, rotated: bool = False) -> np.ndarray:
    """Dequantize 2D `Tile16_{W,HQ}4A8_G{G}` packed byte buffer into float32 `[N, K]`."""
    kg, subs, tiles_n = k // group_size, group_size // 32, n // 16
    qs_b = subs * 256
    t_b = qs_b + 64
    tiles = np.ascontiguousarray(blob, dtype=np.uint8).reshape(tiles_n, kg, t_b)
    qs = tiles[:, :, :qs_b].reshape(tiles_n, kg, subs, 32, 2, 4)
    sb = np.ascontiguousarray(tiles[:, :, qs_b:]).view(np.float16).reshape(tiles_n, kg, 16, 2)
    sc = sb[:, :, :, 0].transpose(0, 2, 1).astype(np.float32)
    off = sb[:, :, :, 1].transpose(0, 2, 1).astype(np.float32)
    q = np.empty((tiles_n, 2, 8, kg, subs, 2, 4, 4), dtype=np.float32)
    for lane in range(32):
        fm, fn = int(LANE_FM[lane]), int(LANE_FN[lane])
        b = qs[:, :, :, lane, :, :]
        q[:, :, fm, :, :, 0, fn, :] = (b & 0x0F).transpose(0, 3, 1, 2, 4).astype(np.float32)
        q[:, :, fm, :, :, 1, fn, :] = (b >> 4).transpose(0, 3, 1, 2, 4).astype(np.float32)
    q = q.reshape(n, kg, group_size)
    if rotated:
        from hq4 import fwht32_ortho
        w_rot = (q * sc.reshape(n, kg, 1) + off.reshape(n, kg, 1)).reshape(n, k)
        return fwht32_ortho(w_rot)
    return ((q + off.reshape(n, kg, 1)) * sc.reshape(n, kg, 1)).reshape(n, k)


def dequant_tile16_w8a8(blob: np.ndarray, n: int, k: int, group_size: int, rotated: bool = False) -> np.ndarray:
    """Dequantize 2D `Tile16_{W,HQ}8A8_G{G}` packed byte buffer into float32 `[N, K]`."""
    kg, subs, tiles_n = k // group_size, group_size // 32, n // 16
    qs_b = subs * 512
    t_b = qs_b + 64
    tiles = np.ascontiguousarray(blob, dtype=np.uint8).reshape(tiles_n, kg, t_b)
    qs = tiles[:, :, :qs_b].reshape(tiles_n, kg, subs, 32, 2, 2, 4)
    sb = np.ascontiguousarray(tiles[:, :, qs_b:]).view(np.float16).reshape(tiles_n, kg, 16, 2)
    sc = sb[:, :, :, 0].transpose(0, 2, 1).astype(np.float32)
    bi = sb[:, :, :, 1].transpose(0, 2, 1).astype(np.float32)
    q = np.empty((tiles_n, 2, 8, kg, subs, 2, 4, 4), dtype=np.float32)
    for lane in range(32):
        fm, fn = int(LANE_FM[lane]), int(LANE_FN[lane])
        q[:, :, fm, :, :, :, fn, :] = qs[:, :, :, lane, :, :, :].view(np.int8).transpose(0, 4, 1, 2, 3, 5).astype(np.float32)
    q = q.reshape(n, kg, group_size)
    out = (q * sc.reshape(n, kg, 1) + bi.reshape(n, kg, 1)).reshape(n, k)
    if rotated:
        from hq4 import fwht32_ortho
        return fwht32_ortho(out)
    return out


def _quant_hq4a8_2d(w: np.ndarray, group_size: int) -> np.ndarray:
    from hq_blocks import hq_block_bytes, quant_hq_blocks
    n, k = w.shape
    if not tile16_eligible((n, k), group_size):
        raise ValueError(f"Tile16_HQ4A8_G{group_size} requires N%16==0 and K%{group_size}==0, got ({n}, {k})")
    blk, _ = quant_hq_blocks(w, bits=4, group=group_size, is_m5=False, rotate=True)
    kg = k // group_size
    raw = np.ascontiguousarray(blk, dtype=np.uint8).reshape(n, kg, hq_block_bytes(4, group_size))
    sc_u16 = raw[:, :, 0:2].copy().view(np.uint16)[:, :, 0]
    bi_u16 = raw[:, :, 2:4].copy().view(np.uint16)[:, :, 0]
    pay = raw[:, :, 4:]
    q = np.empty((n, kg, group_size), dtype=np.uint8)
    q[:, :, 0::2] = pay & 0x0F
    q[:, :, 1::2] = pay >> 4
    return _swizzle_q4_2d(q.reshape(n, k), sc_u16, bi_u16, group_size)


def quant_f32_to_tile16_hq4a8(w, group_size: int = 256) -> np.ndarray:
    """Quantize BF16/FP32 `[N,K]` or `[E,N,K]` weights into rotated `Tile16_HQ4A8_G{G}`."""
    if group_size not in W4A8_VALID_GROUPS:
        raise ValueError(f"Unsupported HQ4A8 group_size={group_size}; expected {W4A8_VALID_GROUPS}")
    arr = _to_f32_np(w)
    if arr.ndim == 2:
        return _quant_hq4a8_2d(arr, group_size)
    if arr.ndim == 3:
        slabs = [_quant_hq4a8_2d(arr[i], group_size) for i in range(arr.shape[0])]
        return np.ascontiguousarray(np.concatenate(slabs, axis=0))
    raise ValueError(f"w must be 2D or 3D, got {arr.shape}")


def _quant_hq8a8_2d(w: np.ndarray, group_size: int) -> np.ndarray:
    from hq4 import fwht32_ortho
    from hq_blocks import hq_block_bytes, quant_hq_blocks
    n, k = w.shape
    if not tile16_eligible((n, k), group_size):
        raise ValueError(f"Tile16_HQ8A8_G{group_size} requires N%16==0 and K%{group_size}==0, got ({n}, {k})")
    blk, _ = quant_hq_blocks(w, bits=8, group=group_size, is_m5=False, rotate=True)
    kg = k // group_size
    raw = np.ascontiguousarray(blk, dtype=np.uint8).reshape(n, kg, hq_block_bytes(8, group_size))
    sc_u16 = raw[:, :, 0:2].copy().view(np.uint16)[:, :, 0]
    bi_u16 = raw[:, :, 2:4].copy().view(np.uint16)[:, :, 0]
    sc_f32 = sc_u16.view(np.float16).astype(np.float32)
    bi_f32 = bi_u16.view(np.float16).astype(np.float32)
    bp = bi_f32 + 128.0 * sc_f32
    if not bool(np.all(np.isfinite(bp)) and np.all(np.abs(bp) <= 65504.0)):
        return _quant_w8a8_2d(fwht32_ortho(w), group_size, 512)
    q_i8 = (raw[:, :, 4:].astype(np.int16) - np.int16(128)).astype(np.int8)
    bp_u16 = bp.astype(np.float16).view(np.uint16)
    return _swizzle_q8_2d(q_i8.reshape(n, k), sc_u16, bp_u16, group_size)


def quant_f32_to_tile16_hq8a8(w, group_size: int = 64) -> np.ndarray:
    """Quantize BF16/FP32 `[N,K]` or `[E,N,K]` weights into rotated `Tile16_HQ8A8_G{G}`."""
    if group_size not in W8A8_VALID_GROUPS:
        raise ValueError(f"Unsupported HQ8A8 group_size={group_size}; expected {W8A8_VALID_GROUPS}")
    arr = _to_f32_np(w)
    if arr.ndim == 2:
        return _quant_hq8a8_2d(arr, group_size)
    if arr.ndim == 3:
        slabs = [_quant_hq8a8_2d(arr[i], group_size) for i in range(arr.shape[0])]
        return np.ascontiguousarray(np.concatenate(slabs, axis=0))
    raise ValueError(f"w must be 2D or 3D, got {arr.shape}")


def pack_tile16_entry(w, name: str, spec_str: str, is_expert: bool, offset: int) -> tuple[dict, np.ndarray]:
    """Quantize and build a QWP1 index entry for a Tile16_{W,HQ}{4,8}A8 tensor."""
    bits, grp = parse_tile16_spec(spec_str)
    rotated = is_rotated_tile16_spec(spec_str)
    shape = list(w.shape)
    if not tile16_eligible(shape, grp):
        raise ValueError(f"{name}: {spec_str} requires rows%16==0 and K%{grp}==0, got {shape}")
    if rotated:
        payload = quant_f32_to_tile16_hq4a8(w, grp) if bits == 4 else quant_f32_to_tile16_hq8a8(w, grp)
        vq = f"hq{bits}a8"
    else:
        payload = quant_f32_to_tile16_w4a8(w, grp) if bits == 4 else quant_f32_to_tile16_w8a8(w, grp)
        vq = f"w{bits}a8"
    hq = {"bits": bits, "group": grp, "vq": vq}
    if is_expert:
        e3 = int(shape[0])
        entry = {"shape": shape, "experts": e3, "e_hq4": int(payload.nbytes) // e3, "hq4_off": offset, "hq": hq}
    else:
        entry = {"shape": shape, "hq4_off": offset, "hq": hq}
    return entry, payload


def _tensor_to_u8(t) -> np.ndarray:
    try:
        import torch

        if isinstance(t, torch.Tensor):
            return np.ascontiguousarray(t.detach().cpu().view(torch.uint8).numpy())
    except ImportError:
        pass
    return np.ascontiguousarray(t, dtype=np.uint8)


def _tensor_to_u16_bits(t) -> np.ndarray:
    try:
        import torch

        if isinstance(t, torch.Tensor):
            if t.dtype != torch.float16:
                t = t.to(torch.float16)
            return np.ascontiguousarray(t.detach().cpu().view(torch.uint16).numpy())
    except ImportError:
        pass
    arr = np.ascontiguousarray(t)
    if arr.dtype != np.float16 and arr.dtype != np.uint16:
        arr = arr.astype(np.float16)
    return np.ascontiguousarray(arr.view(np.uint16))


def _swizzle_q4_2d(q: np.ndarray, sc_u16: np.ndarray, off_u16: np.ndarray, group_size: int) -> np.ndarray:
    n, k = q.shape
    if n <= 0 or k <= 0 or n % 16 != 0 or k % group_size != 0:
        raise ValueError(f"Tile16_W4A8_G{group_size} requires N%16==0 and K%{group_size}==0, got ({n}, {k})")
    kg = k // group_size
    subs = group_size // 32
    qs_bytes_per_tile = subs * 256
    if sc_u16.shape != (n, kg) or off_u16.shape != (n, kg):
        raise ValueError(f"scale/offset shape {sc_u16.shape}/{off_u16.shape} != ({n}, {kg})")

    tiles_n = n // 16
    qv = q.reshape(tiles_n, 2, 8, kg, subs, 2, 4, 4)
    packed_bytes = qv[:, :, :, :, :, 0, :, :] | (qv[:, :, :, :, :, 1, :, :] << 4)
    trans = np.ascontiguousarray(packed_bytes.transpose(0, 3, 4, 2, 5, 1, 6))
    qs_bytes = trans[:, :, :, LANE_FM, LANE_FN, :, :].reshape(tiles_n, kg, qs_bytes_per_tile)

    sc_t = sc_u16.reshape(tiles_n, 16, kg).transpose(0, 2, 1)
    off_t = off_u16.reshape(tiles_n, 16, kg).transpose(0, 2, 1)
    sb_u16 = np.stack([sc_t, off_t], axis=-1)
    sb_bytes = np.ascontiguousarray(sb_u16).view(np.uint8).reshape(tiles_n, kg, 64)
    return np.ascontiguousarray(np.concatenate([qs_bytes, sb_bytes], axis=-1).reshape(-1))


def swizzle_q4_to_tile16_w4a8(q_u8, weight_scale, weight_offset, group_size: int = 256) -> np.ndarray:
    """Swizzle unpacked `uint4` (`0..15`, 2D `[N, K]` or 3D `[E, N, K]`) into `Tile16_W4A8_G{G}`."""
    if group_size not in W4A8_VALID_GROUPS:
        raise ValueError(f"Unsupported W4A8 group_size={group_size}; expected {W4A8_VALID_GROUPS}")
    q = _tensor_to_u8(q_u8)
    sc_u16 = _tensor_to_u16_bits(weight_scale)
    off_u16 = _tensor_to_u16_bits(weight_offset)
    if q.ndim == 2:
        return _swizzle_q4_2d(q, sc_u16, off_u16, group_size)
    if q.ndim == 3:
        e, n, k = q.shape
        if sc_u16.shape != (e, n, k // group_size) or off_u16.shape != (e, n, k // group_size):
            raise ValueError(f"3D scale/offset shape mismatch for q={q.shape}, g={group_size}")
        slabs = [_swizzle_q4_2d(q[i], sc_u16[i], off_u16[i], group_size) for i in range(e)]
        return np.ascontiguousarray(np.concatenate(slabs, axis=0))
    raise ValueError(f"q_u8 must be 2D or 3D, got {q.shape}")


def _swizzle_q8_2d(q_i8: np.ndarray, sc_u16: np.ndarray, bias_u16: np.ndarray, group_size: int) -> np.ndarray:
    n, k = q_i8.shape
    if n <= 0 or k <= 0 or n % 16 != 0 or k % group_size != 0:
        raise ValueError(f"Tile16_W8A8_G{group_size} requires N%16==0 and K%{group_size}==0, got ({n}, {k})")
    kg = k // group_size
    subs = group_size // 32
    qs_bytes_per_tile = subs * 512
    if sc_u16.shape != (n, kg) or bias_u16.shape != (n, kg):
        raise ValueError(f"scale/bias shape {sc_u16.shape}/{bias_u16.shape} != ({n}, {kg})")

    tiles_n = n // 16
    qu = np.ascontiguousarray(q_i8, dtype=np.int8).view(np.uint8)
    # [tiles_n, 2(r0/r1), 8(fm), kg, subs, 2(lo/hi 16), 4(fn), 4(bytes)]
    qv = qu.reshape(tiles_n, 2, 8, kg, subs, 2, 4, 4)
    # Target per lane: [hi/lo(2), r1/r0(2), bytes(4)] = uint4(wx, wy, wz, ww).
    trans = np.ascontiguousarray(qv.transpose(0, 3, 4, 2, 6, 5, 1, 7))
    qs_bytes = trans[:, :, :, LANE_FM, LANE_FN, :, :, :].reshape(tiles_n, kg, qs_bytes_per_tile)

    sc_t = sc_u16.reshape(tiles_n, 16, kg).transpose(0, 2, 1)
    bi_t = bias_u16.reshape(tiles_n, 16, kg).transpose(0, 2, 1)
    sb_u16 = np.stack([sc_t, bi_t], axis=-1)
    sb_bytes = np.ascontiguousarray(sb_u16).view(np.uint8).reshape(tiles_n, kg, 64)
    return np.ascontiguousarray(np.concatenate([qs_bytes, sb_bytes], axis=-1).reshape(-1))


def swizzle_q8_to_tile16_w8a8(q_i8, weight_scale, weight_bias, group_size: int = 64) -> np.ndarray:
    """Swizzle signed `int8` (`-128..127`, 2D `[N, K]` or 3D `[E, N, K]`) into `Tile16_W8A8_G{G}` with `(scale, bias')`."""
    if group_size not in W8A8_VALID_GROUPS:
        raise ValueError(f"Unsupported W8A8 group_size={group_size}; expected {W8A8_VALID_GROUPS}")
    q = np.ascontiguousarray(q_i8, dtype=np.int8)
    sc_u16 = _tensor_to_u16_bits(weight_scale)
    bi_u16 = _tensor_to_u16_bits(weight_bias)
    if q.ndim == 2:
        return _swizzle_q8_2d(q, sc_u16, bi_u16, group_size)
    if q.ndim == 3:
        e, n, k = q.shape
        if sc_u16.shape != (e, n, k // group_size) or bi_u16.shape != (e, n, k // group_size):
            raise ValueError(f"3D scale/bias shape mismatch for q={q.shape}, g={group_size}")
        slabs = [_swizzle_q8_2d(q[i], sc_u16[i], bi_u16[i], group_size) for i in range(e)]
        return np.ascontiguousarray(np.concatenate(slabs, axis=0))
    raise ValueError(f"q_i8 must be 2D or 3D, got {q.shape}")


def mlx_u8_to_w8a8_tile16(q_u8, scales, biases, group_size: int = 64) -> np.ndarray:
    """Losslessly convert unsigned `uint8` affine (`q*s+b`) to signed `Tile16_W8A8_G{G}` (`q_s=q-128, b'=b+128*s`)."""
    qu = _tensor_to_u8(q_u8)
    q_s = (qu.astype(np.int16) - np.int16(128)).astype(np.int8)
    sc_f16 = np.ascontiguousarray(scales, dtype=np.float32).astype(np.float16)
    bi_f32 = np.ascontiguousarray(biases, dtype=np.float32)
    bias_prime_f32 = bi_f32 + 128.0 * sc_f16.astype(np.float32)
    if not np.all(np.abs(bias_prime_f32) <= 65504.0):
        raise ValueError("Tile16_W8A8 bias' exceeds float16 finite range")
    return swizzle_q8_to_tile16_w8a8(q_s, sc_f16, bias_prime_f32.astype(np.float16), group_size=group_size)


def swizzle_fractional_q4_to_tile16_w4a8(weight_packed, weight_scale, weight_offset) -> np.ndarray:
    """Swizzle `[N, K/2]` low-nibble-even `uint4` + `[N, K/256]` `(scale, offset)` into `Tile16_W4A8_G256`."""
    wp = _tensor_to_u8(weight_packed)
    if wp.ndim != 2:
        raise ValueError(f"weight_packed must be 2D, got {wp.shape}")
    n, half_k = wp.shape
    q = np.empty((n, half_k * 2), dtype=np.uint8)
    q[:, 0::2] = wp & 0x0F
    q[:, 1::2] = wp >> 4
    return swizzle_q4_to_tile16_w4a8(q, weight_scale, weight_offset, group_size=256)


def pack_q_to_aq_blocks(q_u8, weight_scale, weight_bias, bits: int, group_size: int) -> np.ndarray:
    """Pack unpacked unsigned `[..., N, K]` integers (`bits in {4,6,8}`) into `Block_AQ{B}_G{G}`."""
    q = _tensor_to_u8(q_u8)
    sc_u16 = _tensor_to_u16_bits(weight_scale)
    bi_u16 = _tensor_to_u16_bits(weight_bias)
    if bits not in (4, 6, 8):
        raise ValueError(f"pack_q_to_aq_blocks supports bits in (4,6,8), got {bits}")
    if q.ndim not in (2, 3):
        raise ValueError(f"q_u8 must be 2D or 3D, got {q.shape}")
    k = q.shape[-1]
    if k <= 0 or k % group_size != 0:
        raise ValueError(f"K={k} not divisible by group_size={group_size}")
    prefix = q.shape[:-1]
    kg = k // group_size
    qg = q.reshape(*prefix, kg, group_size)
    if bits == 4:
        pay = (qg[..., 0::2] & 0x0F) | ((qg[..., 1::2] & 0x0F) << 4)
    elif bits == 6:
        v0 = qg[..., 0::4] & 0x3F
        v1 = qg[..., 1::4] & 0x3F
        v2 = qg[..., 2::4] & 0x3F
        v3 = qg[..., 3::4] & 0x3F
        b0 = (v0 | ((v1 & 0x03) << 6)).astype(np.uint8)
        b1 = ((v1 >> 2) | ((v2 & 0x0F) << 4)).astype(np.uint8)
        b2 = ((v2 >> 4) | (v3 << 2)).astype(np.uint8)
        pay = np.stack([b0, b1, b2], axis=-1).reshape(*prefix, kg, (group_size * 3) // 4)
    else:
        pay = qg.astype(np.uint8)
    hdr = np.ascontiguousarray(np.stack([sc_u16, bi_u16], axis=-1)).view(np.uint8).reshape(*prefix, kg, 4)
    return np.ascontiguousarray(np.concatenate([hdr, pay], axis=-1).reshape(-1))


def pack_fractional_q4_to_aq4_g256(weight_packed, weight_scale, weight_offset) -> np.ndarray:
    """Repack `[N, K/2]` `fractional_q4` (`(q + offset) * scale`) into `Block_AQ4_G256` (`132 B`/group)."""
    wp = _tensor_to_u8(weight_packed)
    sc_u16 = _tensor_to_u16_bits(weight_scale)
    off_u16 = _tensor_to_u16_bits(weight_offset)
    n, half_k = wp.shape
    k = half_k * 2
    if n <= 0 or k <= 0 or k % 256 != 0:
        raise ValueError(f"Block_AQ4_G256 requires K%256==0, got ({n}, {k})")
    kg = k // 256
    sc_f32 = sc_u16.view(np.float16).astype(np.float32)
    off_f32 = off_u16.view(np.float16).astype(np.float32)
    bias_u16 = (sc_f32 * off_f32).astype(np.float16).view(np.uint16)
    hdr_bytes = np.ascontiguousarray(np.stack([sc_u16, bias_u16], axis=-1)).view(np.uint8).reshape(n, kg, 4)
    pay_bytes = wp.reshape(n, kg, 128)
    return np.ascontiguousarray(np.concatenate([hdr_bytes, pay_bytes], axis=-1).reshape(-1))


def dequant_fractional_q4_bf16(weight_packed, weight_scale, weight_offset):
    """Exact QAD `fractional_q4` dequantization `((q + offset) * scale).to(bfloat16)`."""
    import torch

    wp = weight_packed.to(torch.uint8)
    n, half_k = int(wp.shape[0]), int(wp.shape[1])
    k = half_k * 2
    grp = k // int(weight_scale.shape[1])
    q_even = (wp & 0x0F).to(torch.float32)
    q_odd = (wp >> 4).to(torch.float32)
    q = torch.stack([q_even, q_odd], dim=-1).reshape(n, k // grp, grp)
    sc = weight_scale.to(torch.float32).unsqueeze(-1)
    off = weight_offset.to(torch.float32).unsqueeze(-1)
    return ((q + off) * sc).reshape(n, k).to(torch.bfloat16).contiguous()


def dequant_int4_affine_bf16(weight_packed, weight_scale, weight_min):
    """Exact `int4_affine` dequantization `(q * scale + min).to(bfloat16)` (`G=32`)."""
    import torch

    wp = weight_packed.to(torch.uint8)
    n, half_k = int(wp.shape[0]), int(wp.shape[1])
    k = half_k * 2
    grp = k // int(weight_scale.shape[1])
    q_even = (wp & 0x0F).to(torch.float32)
    q_odd = (wp >> 4).to(torch.float32)
    q = torch.stack([q_even, q_odd], dim=-1).reshape(n, k // grp, grp)
    sc = weight_scale.to(torch.float32).unsqueeze(-1)
    mn = weight_min.to(torch.float32).unsqueeze(-1)
    return (q * sc + mn).reshape(n, k).to(torch.bfloat16).contiguous()


def dequant_int8_symmetric_bf16(weight_i8, weight_scale):
    """Exact `int8_symmetric` dequantization `(weight * scale).to(bfloat16)` (`G=32`)."""
    import torch

    w = weight_i8.to(torch.float32)
    n, k = int(w.shape[0]), int(w.shape[1])
    grp = k // int(weight_scale.shape[1])
    sc = weight_scale.to(torch.float32).unsqueeze(-1)
    return (w.view(n, k // grp, grp) * sc).reshape(n, k).to(torch.bfloat16).contiguous()
