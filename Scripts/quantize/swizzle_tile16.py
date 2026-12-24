"""Offline lossless QWP1 swizzler: HQ4_G{64,128,256} -> hq4a8_g* (0-ULP) and HQ8_G{64,128} -> hq8a8_g*."""
from __future__ import annotations

import argparse
import errno
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

from hq_blocks import hq_block_bytes
from pack import NGRAM_BIN_NAME, pack_file, resolve_assets_dir, sha256
from verify import audit_pack, read_header, verify_assets
from w4a8_tile16 import _swizzle_q4_2d, _swizzle_q8_2d, tile16_eligible

_SIBLING_PACKS = ("dspark.qwp", "draft_head.qwp", "flashindexer.qwp")
_RAW_NP_DTYPES = {"bf16": np.uint16, "f16": np.float16, "f32": np.float32, "u8": np.uint8}
_ELIGIBLE_HQ = {(4, 64), (4, 128), (4, 256), (8, 64), (8, 128)}

_EXCLUDED_SUBSTRINGS = (
    "ngram_embedding",
    "kv_b_proj",
    "wo_a",
    "router",
    "norm",
    "embed_tokens",
    "word_embeddings",
    "vision_tower",
    "visual.",
    ".visual.",
    "controllers.",
)
_EXCLUDED_SUFFIXES = (".gate.weight", "gate_weight")
_ATTN_QKV_SUFFIXES = (
    "q_proj.weight", "k_proj.weight", "v_proj.weight",
    "index_qk_proj.weight", "indexer.linear_q_proj.weight", "indexer.linear_k_proj.weight",
    "gate_proj.weight", "r_proj.weight", "sink_proj.weight",
)
_EXPERT_PAIR_RE = re.compile(r"^(.*\.experts\.(\d+)\.)(gate_proj|up_proj|w1|w3)\.weight$")


def is_excluded_name(name: str) -> bool:
    """Return True for tensor roles that must stay in their original container."""
    low = name.lower()
    if any(tok in low for tok in _EXCLUDED_SUBSTRINGS):
        return True
    return low.endswith(_EXCLUDED_SUFFIXES)


def _concat_group_key(name: str, is_hyperstream: bool) -> tuple[str, str] | None:
    m = _EXPERT_PAIR_RE.match(name)
    if m:
        return (m.group(1), f"expert_{m.group(2)}_gu")
    if ".self_attn." in name:
        prefix, tail = name.split(".self_attn.", 1)
        if tail in _ATTN_QKV_SUFFIXES:
            return (prefix, "self_attn_qkv")
    if ".linear_attn." in name:
        prefix, tail = name.split(".linear_attn.", 1)
        if is_hyperstream:
            if tail in ("in_proj_qkv.weight", "in_proj_z.weight"):
                return (prefix, "linear_attn_in")
            if tail in ("in_proj_b.weight", "in_proj_a.weight"):
                return (prefix, "linear_attn_ba")
        elif tail in ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight"):
            return (prefix, "linear_attn_in")
    if ".ple." in name:
        prefix, tail = name.split(".ple.", 1)
        if tail in ("key_proj.weight", "value_proj.weight"):
            return (prefix + ".ple.", "ple_kv")
    for marker in (".shared_experts.", ".shared_expert."):
        if marker in name:
            prefix, tail = name.split(marker, 1)
            if tail in ("gate_proj.weight", "up_proj.weight", "w1.weight", "w3.weight"):
                return (prefix + marker, "shared_gu")
    for marker in (".mlp.", ".block_sparse_moe.", ".feed_forward."):
        if marker in name:
            prefix, tail = name.split(marker, 1)
            if tail in ("gate_proj.weight", "up_proj.weight", "w1.weight", "w3.weight"):
                return (prefix + marker, "mlp_gu")
    return None


def _base_hq_spec(name: str, entry: dict, scope: str) -> tuple[int, int] | None:
    if "raw_off" in entry or "hq8_off" in entry or "hq4_off" not in entry:
        return None
    if is_excluded_name(name):
        return None
    hq = entry.get("hq")
    if not isinstance(hq, dict) or hq.get("vq") is not None:
        return None
    bits, grp = hq.get("bits"), hq.get("group")
    if (bits, grp) not in _ELIGIBLE_HQ:
        return None
    is_exp = ("experts" in entry) or (".experts." in name)
    if (scope == "experts" and not is_exp) or (scope == "dense" and is_exp):
        return None
    if not tile16_eligible(entry.get("shape") or (), int(grp)):
        return None
    return (int(bits), int(grp))


def _hq8_overflows_f16(fp, entry: dict, bits: int, grp: int) -> bool:
    shape = entry["shape"]
    e_cnt = int(shape[0]) if len(shape) == 3 else 1
    n, k = (int(shape[1]), int(shape[2])) if len(shape) == 3 else (int(shape[0]), int(shape[1]))
    kg = k // grp
    bbytes = hq_block_bytes(bits, grp)
    slab_bytes = n * kg * bbytes
    base_off = int(entry["hq4_off"])
    for e in range(e_cnt):
        fp.seek(base_off + e * slab_bytes)
        raw = np.frombuffer(fp.read(slab_bytes), dtype=np.uint8).reshape(n, kg, bbytes)
        sc_f32 = raw[:, :, 0:2].copy().view(np.float16)[:, :, 0].astype(np.float32)
        bi_f32 = raw[:, :, 2:4].copy().view(np.float16)[:, :, 0].astype(np.float32)
        bp = bi_f32 + 128.0 * sc_f32
        if not bool(np.all(np.isfinite(bp)) and np.all(np.abs(bp) <= 65504.0)):
            return True
    return False


def _select_swizzle_plan(fp, tensors: dict[str, dict], scope: str) -> tuple[dict[str, tuple[int, int]], list[str]]:
    is_hs = any(".hc_norm." in n or "hyper_connection" in n for n in tensors)
    groups: dict[tuple[str, str], list[str]] = {}
    cand: dict[str, tuple[int, int] | None] = {}
    for name, entry in tensors.items():
        cand[name] = _base_hq_spec(name, entry, scope)
        gk = _concat_group_key(name, is_hs)
        if gk is not None:
            groups.setdefault(gk, []).append(name)

    # Atomic concat-group check: if any member is ineligible or disagrees on (bits, group), keep all verbatim.
    for members in groups.values():
        specs = {cand[m] for m in members}
        if None in specs or len(specs) != 1:
            for m in members:
                cand[m] = None

    # Pre-check HQ8 bias' range; if any tensor overflows Float16, drop it and its concat group atomically.
    overflowed: list[str] = []
    drop_groups: set[tuple[str, str]] = set()
    for name, spec in list(cand.items()):
        if spec is None or spec[0] != 8:
            continue
        if _hq8_overflows_f16(fp, tensors[name], 8, spec[1]):
            overflowed.append(name)
            cand[name] = None
            gk = _concat_group_key(name, is_hs)
            if gk is not None:
                drop_groups.add(gk)
    for gk in drop_groups:
        for m in groups[gk]:
            cand[m] = None

    plan = {n: s for n, s in cand.items() if s is not None}
    return plan, sorted(overflowed)


def _swizzle_entry(fp, name: str, entry: dict, bits: int, grp: int):
    shape = [int(d) for d in entry["shape"]]
    e_cnt = shape[0] if len(shape) == 3 else 1
    n, k = (shape[1], shape[2]) if len(shape) == 3 else (shape[0], shape[1])
    kg = k // grp
    bbytes = hq_block_bytes(bits, grp)
    slab_bytes = n * kg * bbytes
    base_off = int(entry["hq4_off"])
    slabs = []
    for e in range(e_cnt):
        fp.seek(base_off + e * slab_bytes)
        raw = np.frombuffer(fp.read(slab_bytes), dtype=np.uint8).reshape(n, kg, bbytes)
        sc_u16 = raw[:, :, 0:2].copy().view(np.uint16)[:, :, 0]
        bi_u16 = raw[:, :, 2:4].copy().view(np.uint16)[:, :, 0]
        pay = raw[:, :, 4:]
        if bits == 4:
            q = np.empty((n, kg, grp), dtype=np.uint8)
            q[:, :, 0::2] = pay & 0x0F
            q[:, :, 1::2] = pay >> 4
            slabs.append(_swizzle_q4_2d(q.reshape(n, k), sc_u16, bi_u16, grp))
        else:
            q_i8 = (pay.astype(np.int16) - np.int16(128)).astype(np.int8)
            sc_f32 = sc_u16.view(np.float16).astype(np.float32)
            bi_f32 = bi_u16.view(np.float16).astype(np.float32)
            bp_u16 = (bi_f32 + 128.0 * sc_f32).astype(np.float16).view(np.uint16)
            slabs.append(_swizzle_q8_2d(q_i8.reshape(n, k), sc_u16, bp_u16, grp))
    payload = slabs[0] if len(slabs) == 1 else np.ascontiguousarray(np.concatenate(slabs, axis=0))
    hq_meta = {"bits": bits, "group": grp, "vq": f"hq{bits}a8"}
    return name, payload, ("prepacked_hq4", shape, hq_meta)


def _read_raw(fp, entry: dict):
    shape = [int(d) for d in entry["shape"]]
    rkind = str(entry.get("kind") or "bf16")
    if rkind not in _RAW_NP_DTYPES:
        raise ValueError(f"unsupported raw kind {rkind!r} for shape {shape}")
    np_dt = _RAW_NP_DTYPES[rkind]
    n_bytes = math.prod(shape) * np.dtype(np_dt).itemsize
    fp.seek(int(entry["raw_off"]))
    buf = np.frombuffer(fp.read(n_bytes), dtype=np_dt).reshape(shape).copy()
    if rkind == "bf16":
        import torch
        return torch.from_numpy(buf).view(torch.bfloat16), "bf16"
    return buf, rkind


def _copy_assets_hardlink_ngram(src_dir: Path, staging: Path, src_assets: Path, *, flat_root: bool) -> None:
    dst_assets = staging if flat_root else (staging / "assets")
    dst_assets.mkdir(parents=True, exist_ok=True)
    skip = {"model.qwp", "model.qwp.sha256", "crc32.txt"}
    for fn in _SIBLING_PACKS:
        skip.add(fn)
        skip.add(fn + ".sha256")
    for p in sorted(src_assets.iterdir()):
        if not p.is_file() or p.name.startswith(".") or p.name in skip:
            continue
        dst = dst_assets / p.name
        if p.name == NGRAM_BIN_NAME:
            try:
                os.link(p, dst)
                continue
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
        shutil.copy2(p, dst)
    for fn in _SIBLING_PACKS:
        for ext in ("", ".sha256"):
            sp = src_dir / (fn + ext)
            if sp.is_file():
                shutil.copy2(sp, staging / (fn + ext))


def _updated_quant_recorded(prev: str | None, plan: dict[str, tuple[int, int]]) -> str:
    has4 = any(b == 4 for b, _ in plan.values())
    has8 = any(b == 8 for b, _ in plan.values())
    tag = "hq4a8_tile16" if (has4 and not has8) else ("hq8a8_tile16" if (has8 and not has4) else "hq4a8_hq8a8_tile16")
    return f"{tag}__{prev}" if prev else tag


def _resolve_paths(src: Path, out: Path) -> tuple[Path, Path, Path | None, bool]:
    src_p = Path(src).expanduser().resolve()
    if not src_p.exists():
        raise FileNotFoundError(f"missing source pack or directory: {src_p}")
    src_dir, src_qwp = (src_p, src_p / "model.qwp") if src_p.is_dir() else (src_p.parent, src_p)
    if not src_qwp.is_file():
        raise FileNotFoundError(f"missing source QWP1 pack: {src_qwp}")
    out_p = Path(out).expanduser().absolute()
    file_mode = out_p.suffix == ".qwp"
    if file_mode:
        if out_p.resolve() == src_qwp:
            raise ValueError(f"--out cannot overwrite --src in-place: {out_p}")
        return src_dir, src_qwp, out_p, True
    if out_p.resolve() == src_dir and src_qwp == src_dir / "model.qwp":
        raise ValueError(f"--out directory cannot equal --src directory: {out_p}")
    if out_p.exists():
        raise FileExistsError(f"output directory already exists: {out_p}")
    return src_dir, src_qwp, None, False


def _refresh_staged_manifest(dst_assets: Path) -> str | None:
    manifest_path = dst_assets / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        return None
    changed = False
    for name, entry in manifest.items():
        if not isinstance(entry, dict) or Path(name).name != name:
            continue
        p = dst_assets / name
        if not p.is_file():
            continue
        sz = p.stat().st_size
        # Skip re-hashing unchanged-size hardlinked ngram.bin; verify_assets checks it later.
        if name == NGRAM_BIN_NAME and sz == entry.get("bytes"):
            continue
        digest = sha256(p)
        if entry.get("bytes") != sz or entry.get("sha256") != digest:
            entry["bytes"] = sz
            entry["sha256"] = digest
            changed = True
    if not changed:
        return None
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return sha256(manifest_path)


def _swizzle_file(
    src_qwp: Path,
    out_qwp: Path,
    *,
    scope: str,
    flat_root: bool | None,
    assets_manifest_sha256: str | None = None,
) -> dict:
    src_hdr, _ = read_header(src_qwp)
    tensors = src_hdr["tensors"]
    prov = dict(src_hdr.get("provenance") or {})
    if flat_root is not None:
        prov["assets_dir"] = "." if flat_root else "assets"
    if assets_manifest_sha256 is not None:
        prov["assets_manifest_sha256"] = assets_manifest_sha256
    with src_qwp.open("rb") as fp:
        plan, overflowed = _select_swizzle_plan(fp, tensors, scope)
        if plan:
            prov["quant_recorded"] = _updated_quant_recorded(prov.get("quant_recorded"), plan)
        raw_names = [n for n, e in tensors.items() if "raw_off" in e]
        hq8_legacy = [n for n, e in tensors.items() if "hq8_off" in e]
        if hq8_legacy:
            raise ValueError(f"legacy planar hq8_off unsupported by swizzle_tile16: {hq8_legacy[0]}")
        copy_refs = {n: e for n, e in tensors.items() if "hq4_off" in e and n not in plan}

        def stream():
            for n in raw_names:
                arr, kind = _read_raw(fp, tensors[n])
                yield n, arr, kind
            for n in sorted(plan):
                bits, grp = plan[n]
                yield _swizzle_entry(fp, n, tensors[n], bits, grp)

        pack_file(stream(), out_qwp, prov, copy_entries=(src_qwp, copy_refs))

    expected_shapes = {n: list(e["shape"]) for n, e in tensors.items()}
    out_hdr, counts = audit_pack(out_qwp, expected_shapes=expected_shapes)
    digest = sha256(out_qwp)
    out_qwp.with_name(out_qwp.name + ".sha256").write_text(f"{digest}  {out_qwp.name}\n", encoding="utf-8")
    return {
        "hdr": out_hdr,
        "sha256": digest,
        "counts": counts,
        "swizzled": sorted(plan),
        "swizzled_count": len(plan),
        "copied_quant_count": len(copy_refs),
        "copied_raw_count": len(raw_names),
        "hq8_overflow_fallback": overflowed,
    }


def swizzle_tile16_pack(
    src: Path,
    out: Path,
    *,
    scope: str = "all",
    flat_root: bool | None = None,
) -> dict:
    """Losslessly swizzle eligible HQ4/HQ8 tensors in `src` into rotated Tile16_HQ{4,8}A8 in `out`."""
    if scope not in ("all", "experts", "dense"):
        raise ValueError(f"unsupported scope {scope!r}; expected all|experts|dense")
    src_dir, src_qwp, out_file_target, file_mode = _resolve_paths(src, out)
    if file_mode:
        assert out_file_target is not None
        out_file_target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{out_file_target.name}-", dir=out_file_target.parent) as td:
            tmp_qwp = Path(td) / out_file_target.name
            info = _swizzle_file(src_qwp, tmp_qwp, scope=scope, flat_root=None)
            os.replace(tmp_qwp, out_file_target)
            os.replace(tmp_qwp.with_name(tmp_qwp.name + ".sha256"),
                       out_file_target.with_name(out_file_target.name + ".sha256"))
        out_str, assets_verified = str(out_file_target), 0
    else:
        out_dir = Path(out).expanduser().absolute()
        try:
            src_assets = resolve_assets_dir(src_dir)
        except FileNotFoundError:
            src_assets = None
        use_flat = (src_assets == src_dir) if (flat_root is None and src_assets is not None) else bool(flat_root)
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{out_dir.name}-", dir=out_dir.parent) as td:
            staging = Path(td) / "model"
            staging.mkdir(parents=True, exist_ok=True)
            manifest_sha = None
            if src_assets is not None:
                _copy_assets_hardlink_ngram(src_dir, staging, src_assets, flat_root=use_flat)
                manifest_sha = _refresh_staged_manifest(staging if use_flat else (staging / "assets"))
            info = _swizzle_file(src_qwp, staging / "model.qwp", scope=scope,
                                 flat_root=(use_flat if src_assets is not None else None),
                                 assets_manifest_sha256=manifest_sha)
            has_sibs = any((staging / fn).exists() for fn in _SIBLING_PACKS)
            can_ver = src_assets is not None and (src_assets / "manifest.json").is_file() and not (use_flat and has_sibs)
            assets_verified = verify_assets(staging, info["hdr"]) if can_ver else 0
            if out_dir.exists():
                raise FileExistsError(f"output appeared during swizzle: {out_dir}")
            staging.rename(out_dir)
        out_str = str(out_dir)
    info.pop("hdr", None)
    info.update({"src": str(src_qwp), "out": out_str, "scope": scope, "assets_verified": assets_verified})
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, type=Path, help="Source QWP1 model directory or model.qwp")
    ap.add_argument("--out", required=True, type=Path, help="Destination directory or .qwp path")
    ap.add_argument("--scope", default="all", choices=["all", "experts", "dense"])
    ap.add_argument("--flat-root", action="store_true")
    a = ap.parse_args(argv)
    res = swizzle_tile16_pack(a.src, a.out, scope=a.scope, flat_root=(True if a.flat_root else None))
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
