"""Tile16_W4A8_G{64,128,256} swizzler and QAD/HF lossless packing helpers."""
from __future__ import annotations

import numpy as np

LANE_FM = np.array([((lane >> 2) & 4) | ((lane >> 1) & 3) for lane in range(32)], dtype=np.intp)
LANE_FN = np.array([((lane >> 2) & 2) | (lane & 1) for lane in range(32)], dtype=np.intp)
W4A8_VALID_GROUPS = (64, 128, 256)
W8A8_VALID_GROUPS = (64, 128)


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
