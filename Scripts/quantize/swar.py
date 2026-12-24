"""RowStrip16_SWAR (SWAR_W3_G64) encoder, Metal beam bridge, and pure-NumPy reference decoder."""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
from pathlib import Path

import numpy as np

from hq4 import fwht32_ortho

SWAR_K0 = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], dtype=np.uint32)
SWAR_VALID_SPECS = ("swar3", "swar3_g64")
SWAR_STRIP_HEADER_BYTES = 64
SWAR_W3_TILE_BYTES = 384
SWAR_DENY_SUBSTRINGS = (
    "in_proj_a",
    "in_proj_b",
    "router",
    "norm",
    "embed_tokens",
    "vision_tower",
    ".visual.",
    "kv_b_proj",
    "wo_a",
    ".ple.",
)

_METAL_ENC_SRC = Path(__file__).resolve().parent / "swar_metal_enc.mm"
_METAL_ENC_LIB = None
_METAL_ENC_FAILED = False


def is_swar_spec(spec) -> bool:
    return isinstance(spec, str) and spec.strip().lower() in SWAR_VALID_SPECS


def parse_swar_spec(spec: str, default_group: int | None = None) -> tuple[int, int]:
    s = spec.strip().lower()
    if s in SWAR_VALID_SPECS:
        return 3, 64
    raise ValueError(f"Unsupported SWAR spec {spec!r}; expected {SWAR_VALID_SPECS} (SWAR_W2 rejected at Gate 2.0)")


def format_swar_spec(bits: int = 3, group: int = 64) -> str:
    if bits != 3 or group != 64:
        raise ValueError(f"Unsupported SWAR (bits={bits}, group={group})")
    return "swar3_g64"


def swar_tile_bytes(bits: int = 3) -> int:
    if bits != 3:
        raise ValueError(f"Unsupported SWAR bits={bits}")
    return SWAR_W3_TILE_BYTES


def swar_strip_bytes(bits: int, k: int) -> int:
    if bits != 3 or k <= 0 or k % 64 != 0:
        raise ValueError(f"SWAR_W3 requires K%64==0, got bits={bits}, K={k}")
    return SWAR_STRIP_HEADER_BYTES + (k // 64) * SWAR_W3_TILE_BYTES


def swar_row_bytes(bits: int, k: int) -> int:
    return swar_strip_bytes(bits, k) // 16


def swar_slab_bytes(bits: int, n: int, k: int) -> int:
    if bits != 3 or n <= 0 or n % 16 != 0 or k <= 0 or k % 64 != 0:
        raise ValueError(f"SWAR_W3 requires N%16==0, K%64==0, got bits={bits}, N={n}, K={k}")
    return (n // 16) * swar_strip_bytes(bits, k)


def swar_eligible(name: str, shape, bits: int = 3, group: int = 64) -> bool:
    if bits != 3 or group != 64:
        return False
    low = name.lower()
    if any(tok in low for tok in SWAR_DENY_SUBSTRINGS):
        return False
    if low.endswith("mlp.gate.weight"):
        return False
    if len(shape) == 2:
        n, k = int(shape[0]), int(shape[1])
        return n > 0 and k > 0 and n % 16 == 0 and k % 64 == 0
    if len(shape) == 3:
        e, n, k = int(shape[0]), int(shape[1]), int(shape[2])
        return e > 0 and n > 0 and k > 0 and n % 16 == 0 and k % 64 == 0
    return False


def _bswap32(x: int) -> int:
    x &= 0xFFFFFFFF
    return (((x & 0xFF) << 24) | ((x & 0xFF00) << 8)
            | ((x >> 8) & 0xFF00) | (x >> 24)) & 0xFFFFFFFF


def _get_metal_enc_lib():
    global _METAL_ENC_LIB, _METAL_ENC_FAILED
    if _METAL_ENC_LIB is not None or _METAL_ENC_FAILED:
        return _METAL_ENC_LIB
    if platform.system() != "Darwin" or not _METAL_ENC_SRC.is_file():
        _METAL_ENC_FAILED = True
        return None
    try:
        root = Path(__file__).resolve().parents[2]
        src_sha = hashlib.sha256(_METAL_ENC_SRC.read_bytes()).hexdigest()[:16]
        build_dir = root / ".build"
        build_dir.mkdir(parents=True, exist_ok=True)
        dylib = build_dir / f"swar_metal_enc_{src_sha}.dylib"
        if not dylib.is_file():
            tmp = dylib.with_suffix(f".{os.getpid()}.tmp.dylib")
            subprocess.run(
                ["clang++", "-O3", "-std=c++17", "-shared", "-fPIC", "-ObjC++",
                 str(_METAL_ENC_SRC), "-framework", "Metal", "-framework", "Foundation",
                 "-o", str(tmp)],
                check=True, capture_output=True,
            )
            tmp.replace(dylib)
        lib = ctypes.CDLL(str(dylib))
        lib.swar_metal_init.restype = ctypes.c_int
        lib.swar_metal_encode_block.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.swar_metal_encode_block.restype = ctypes.c_int
        if lib.swar_metal_init() != 0:
            _METAL_ENC_FAILED = True
            return None
        _METAL_ENC_LIB = lib
    except Exception:
        _METAL_ENC_FAILED = True
    return _METAL_ENC_LIB


def _encode_block64_cpu(
    w_rot_blk: np.ndarray, s_row: np.ndarray, st_in: np.ndarray, beam: int = 8, bits: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_rows, k_blk = w_rot_blk.shape
    n_tiles = n_rows // 16
    tile_out = np.zeros((n_tiles, 96), dtype=np.uint32)
    q_out = np.zeros((n_rows, k_blk), dtype=np.int8)
    st_out = np.zeros(n_tiles * 32, dtype=np.uint32)
    cbytes = np.arange(256, dtype=np.uint32)

    for bt in range(n_tiles):
        for lane in range(32):
            fm = ((lane >> 2) & 4) | ((lane >> 1) & 3)
            fn = (((lane >> 2) & 2) | (lane & 1)) * 4
            r0 = bt * 16 + fm
            r1 = r0 + 8
            sc0 = float(s_row[r0])
            sc1 = float(s_row[r1])
            st0 = int(st_in[bt * 32 + lane]) & 0xFFFFFFFF
            states = [(0.0, st0, [], [])]
            for step in range(8):
                sub = step >> 2
                s = step & 3
                row = r1 if (s & 1) else r0
                sc = sc1 if (s & 1) else sc0
                k_off = sub * 32 + fn + (16 if s >= 2 else 0)
                w4 = w_rot_blk[row, k_off:k_off + 4].astype(np.float32)
                k0s = np.uint32(SWAR_K0[s])
                cand = []
                for pe, pst, pby, pfn in states:
                    nst = ((np.uint32(pst) << np.uint32(8)) | cbytes).astype(np.uint32)
                    a = (nst * k0s).astype(np.uint32)
                    c = ((a & np.uint32(0x0F0F0F0F)) + ((a >> np.uint32(4)) & np.uint32(0x0F0F0F0F))).astype(np.uint32)
                    err = np.zeros(256, dtype=np.float32)
                    f4 = np.zeros(256, dtype=np.uint8)
                    for j in range(4):
                        cj = ((c >> np.uint32(j * 8)) & np.uint32(0xFF)).astype(np.int32)
                        e0 = ((cj - 19).astype(np.float32) * sc - w4[j]) ** 2
                        e1 = ((cj - 11).astype(np.float32) * sc - w4[j]) ** 2
                        pick = e1 < e0
                        err += np.where(pick, e1, e0)
                        f4 |= (pick.astype(np.uint8) << np.uint8(j))
                    tot = pe + err
                    top_idx = np.argpartition(tot, min(beam, 255))[:beam]
                    for bi in top_idx:
                        cand.append((float(tot[bi]), int(bi), int(nst[bi]), pby + [int(bi)], pfn + [int(f4[bi])]))
                cand.sort(key=lambda t: (t[0], t[1]))
                states = [(e, stv, bys, fns) for e, _, stv, bys, fns in cand[:beam]]
            _, _, ch_b, ch_f = states[0]
            st = st0
            words = [0, 0]
            fine_word = 0
            for step in range(8):
                sub = step >> 2
                s = step & 3
                b = ch_b[step]
                f4 = ch_f[step]
                st = ((st << 8) | b) & 0xFFFFFFFF
                words[sub] |= (b << (s * 8))
                fmask = (f4 & 1) | ((f4 & 2) << 7) | ((f4 & 4) << 14) | ((f4 & 8) << 21)
                fine_word |= (fmask << (4 * sub + s))
                a = (int(st) * int(SWAR_K0[s])) & 0xFFFFFFFF
                c = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
                u = (c + (fmask << 3)) & 0xFFFFFFFF
                qw = ((u + 0x6D6D6D6D) ^ 0x80808080) & 0xFFFFFFFF
                row = r1 if (s & 1) else r0
                k_off = sub * 32 + fn + (16 if s >= 2 else 0)
                for j in range(4):
                    q_out[row, k_off + j] = np.int8(np.uint8((qw >> (j * 8)) & 0xFF))
            tile_out[bt, lane] = words[0]
            tile_out[bt, 32 + lane] = words[1]
            tile_out[bt, 64 + lane] = fine_word
            st_out[bt * 32 + lane] = _bswap32(words[1])
    return tile_out.reshape(-1), q_out, st_out


def encode_swar_block64(
    w_rot_blk: np.ndarray,
    s_row: np.ndarray,
    st_in: np.ndarray | None = None,
    beam: int = 8,
    bits: int = 3,
    use_metal: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode one `[N, 64]` rotated block chaining `st_in -> st_out` for LDLQ."""
    w_blk = np.ascontiguousarray(w_rot_blk, dtype=np.float32)
    s_arr = np.ascontiguousarray(s_row, dtype=np.float32)
    n_rows, k_blk = w_blk.shape
    if bits != 3 or n_rows % 16 != 0 or k_blk != 64:
        raise ValueError(f"encode_swar_block64 requires bits=3, N%16==0, K=64; got bits={bits}, shape={w_blk.shape}")
    n_tiles = n_rows // 16
    st_arr = np.zeros(n_tiles * 32, dtype=np.uint32) if st_in is None else np.ascontiguousarray(st_in, dtype=np.uint32)
    lib = _get_metal_enc_lib() if use_metal else None
    if lib is not None:
        tile_out = np.zeros(n_tiles * 96, dtype=np.uint32)
        q_out = np.zeros((n_rows, k_blk), dtype=np.int8)
        st_out = np.zeros(n_tiles * 32, dtype=np.uint32)
        rc = lib.swar_metal_encode_block(
            w_blk.ctypes.data, s_arr.ctypes.data, st_arr.ctypes.data,
            tile_out.ctypes.data, q_out.ctypes.data, st_out.ctypes.data,
            n_rows, k_blk, beam, bits,
        )
        if rc == 0:
            return tile_out, q_out, st_out
    return _encode_block64_cpu(w_blk, s_arr, st_arr, beam=beam, bits=bits)


def _to_f32_np(arr) -> np.ndarray:
    try:
        import torch
        if isinstance(arr, torch.Tensor):
            return np.ascontiguousarray(arr.detach().to(torch.float32).cpu().numpy(), dtype=np.float32)
    except ImportError:
        pass
    return np.ascontiguousarray(arr, dtype=np.float32)


def quant_swar_blocks(
    w, bits: int = 3, group: int = 64, beam: int = 8, rotate: bool = True, use_metal: bool = True
) -> np.ndarray:
    """Quantize 2D `[N, K]` or 3D `[E, N, K]` weights into RowStrip16_SWAR bytes."""
    if bits != 3 or group != 64:
        raise ValueError(f"Only SWAR_W3_G64 is supported (got bits={bits}, group={group})")
    wf = _to_f32_np(w)
    if wf.ndim == 3:
        slabs = [quant_swar_blocks(wf[e], bits=bits, group=group, beam=beam, rotate=rotate, use_metal=use_metal)
                 for e in range(wf.shape[0])]
        return np.ascontiguousarray(np.concatenate(slabs, axis=0))
    if wf.ndim != 2:
        raise ValueError(f"quant_swar_blocks expects 2D or 3D array, got {wf.shape}")
    n, k = wf.shape
    if n <= 0 or n % 16 != 0 or k <= 0 or k % 64 != 0:
        raise ValueError(f"SWAR_W3_G64 requires N%16==0, K%64==0, got {wf.shape}")
    w_rot = fwht32_ortho(wf) if rotate else wf
    std = np.std(w_rot, axis=1)
    s_row = np.where(std > 1e-12, np.maximum(std / 5.5, 1e-8), 0.0).astype(np.float32)

    n_tiles = n // 16
    kg = k // 64
    tiles_all = np.zeros((n_tiles, kg, 96), dtype=np.uint32)
    q_all = np.zeros((n, k), dtype=np.float32)
    st_state = np.zeros(n_tiles * 32, dtype=np.uint32)
    for g in range(kg):
        tb, qb, st_out = encode_swar_block64(
            w_rot[:, g * 64:(g + 1) * 64], s_row, st_state, beam=beam, bits=3, use_metal=use_metal
        )
        tiles_all[:, g, :] = tb.reshape(n_tiles, 96)
        q_all[:, g * 64:(g + 1) * 64] = qb.astype(np.float32)
        st_state = st_out

    num = np.sum(w_rot * q_all, axis=1)
    den = np.sum(q_all * q_all, axis=1)
    s_refit = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0).astype(np.float32)

    s_bytes = swar_strip_bytes(3, k)
    out = np.zeros(n_tiles * s_bytes, dtype=np.uint8)
    for bt in range(n_tiles):
        off = bt * s_bytes
        out[off:off + 64] = s_refit[bt * 16:(bt + 1) * 16].view(np.uint8)
        out[off + 64:off + s_bytes] = np.ascontiguousarray(tiles_all[bt]).view(np.uint8).reshape(-1)
    return out


def dequant_swar_blocks(
    buf, n: int, k: int, bits: int = 3, group: int = 64, rotate: bool = True
) -> np.ndarray:
    """Pure-NumPy bit-exact reference decoder for RowStrip16_SWAR (SWAR_W3_G64)."""
    if bits != 3 or group != 64 or n <= 0 or n % 16 != 0 or k <= 0 or k % 64 != 0:
        raise ValueError(f"Invalid SWAR_W3_G64 geometry: bits={bits}, group={group}, N={n}, K={k}")
    raw = np.frombuffer(buf, dtype=np.uint8)
    n_tiles = n // 16
    kg = k // 64
    s_bytes = swar_strip_bytes(3, k)
    if raw.size < n_tiles * s_bytes:
        raise ValueError(f"SWAR buffer too small: {raw.size} < {n_tiles * s_bytes}")
    out = np.zeros((n, k), dtype=np.float32)
    for bt in range(n_tiles):
        s_off = bt * s_bytes
        s_row = raw[s_off:s_off + 64].view(np.float32)
        t_u32 = raw[s_off + 64:s_off + s_bytes].view(np.uint32).reshape(kg, 96)
        for lane in range(32):
            fm = ((lane >> 2) & 4) | ((lane >> 1) & 3)
            fn = (((lane >> 2) & 2) | (lane & 1)) * 4
            r0 = bt * 16 + fm
            r1 = r0 + 8
            sc0 = float(s_row[fm])
            sc1 = float(s_row[fm + 8])
            st = 0
            for g in range(kg):
                c0 = int(t_u32[g, lane])
                c1 = int(t_u32[g, 32 + lane])
                fine = int(t_u32[g, 64 + lane])
                for sub in range(2):
                    pk = c0 if sub == 0 else c1
                    k_base = g * 64 + sub * 32 + fn
                    for s in range(4):
                        st = ((st << 8) | ((pk >> (s * 8)) & 0xFF)) & 0xFFFFFFFF
                        fmask = (fine >> (4 * sub + s)) & 0x01010101
                        a = (st * int(SWAR_K0[s])) & 0xFFFFFFFF
                        c = ((a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)) & 0xFFFFFFFF
                        u = (c + (fmask << 3)) & 0xFFFFFFFF
                        qw = ((u + 0x6D6D6D6D) ^ 0x80808080) & 0xFFFFFFFF
                        row = r0 if (s & 1) == 0 else r1
                        sc = sc0 if (s & 1) == 0 else sc1
                        col_base = k_base + (16 if s >= 2 else 0)
                        for b in range(4):
                            q = np.int8(np.uint8((qw >> (b * 8)) & 0xFF))
                            out[row, col_base + b] = float(q) * sc
    if rotate:
        return fwht32_ortho(out)
    return out


def pack_swar_entry(w, name: str, spec_str: str, is_expert: bool, offset: int) -> tuple[dict, np.ndarray]:
    bits, grp = parse_swar_spec(spec_str)
    shape = list(w.shape)
    if not swar_eligible(name, shape, bits, grp):
        raise ValueError(f"{name}: ineligible for {spec_str} (shape={shape})")
    payload = quant_swar_blocks(w, bits=bits, group=grp, beam=8, rotate=True)
    hq = {"bits": bits, "group": grp, "vq": "swar1"}
    if is_expert:
        e3 = int(shape[0])
        entry = {"shape": shape, "experts": e3, "e_hq4": int(payload.nbytes) // e3, "hq4_off": offset, "hq": hq}
    else:
        entry = {"shape": shape, "hq4_off": offset, "hq": hq}
    return entry, payload
