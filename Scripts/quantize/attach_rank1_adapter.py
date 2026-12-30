"""Attach a rank-1 attention LoRA adapter into an existing QWP1 pack as lossless BF16 planes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import audit_pack, read_header  # noqa: E402

_MAGIC = b"QWP1"
_ALIGN_RAW = 256
_COPY_CHUNK = 4 << 20
_SITE_RE = re.compile(
    r"^(?:base_model\.)?(?:model\.language_model\.|model\.)?(layers\.\d+\.self_attn\.(?:o_proj|gate_proj))\.(lora_[AB])\.weight$"
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(_COPY_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _detect_text_prefix(tensors: dict) -> str:
    for pfx in ("model.language_model.", "model.", ""):
        if f"{pfx}embed_tokens.weight" in tensors:
            return pfx
    return "model.language_model."


def _read_safetensors_bf16(path: Path) -> dict[str, tuple[list[int], bytes]]:
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"truncated safetensors file: {path}")
    hdr_len = struct.unpack_from("<Q", data, 0)[0]
    if hdr_len == 0 or 8 + hdr_len > len(data):
        raise ValueError(f"invalid safetensors header length: {path}")
    header = json.loads(data[8 : 8 + hdr_len].decode("utf-8"))
    raw = memoryview(data)[8 + hdr_len :]
    out: dict[str, tuple[list[int], bytes]] = {}
    for name, info in sorted(header.items()):
        if name == "__metadata__":
            continue
        dtype = info["dtype"]
        shape = [int(d) for d in info["shape"]]
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        chunk = bytes(raw[start:end])
        if dtype == "BF16":
            out[name] = (shape, chunk)
        elif dtype == "F32":
            if len(chunk) % 4 != 0:
                raise ValueError(f"{name}: invalid F32 byte length {len(chunk)}")
            bf16 = bytearray(len(chunk) // 2)
            for idx, (u32,) in enumerate(struct.iter_unpack("<I", chunk)):
                rounding = 0x7FFF + ((u32 >> 16) & 1)
                struct.pack_into("<H", bf16, idx * 2, ((u32 + rounding) >> 16) & 0xFFFF)
            out[name] = (shape, bytes(bf16))
        elif dtype == "F16":
            if len(chunk) % 2 != 0:
                raise ValueError(f"{name}: invalid F16 byte length {len(chunk)}")
            bf16 = bytearray(len(chunk))
            for idx, (fval,) in enumerate(struct.iter_unpack("<e", chunk)):
                u32 = struct.unpack("<I", struct.pack("<f", fval))[0]
                rounding = 0x7FFF + ((u32 >> 16) & 1)
                struct.pack_into("<H", bf16, idx * 2, ((u32 + rounding) >> 16) & 0xFFFF)
            out[name] = (shape, bytes(bf16))
        else:
            raise ValueError(f"{name}: unsupported dtype {dtype} (expected BF16/F16/F32)")
    return out


def _resolve_adapter_files(adapter_path: Path) -> tuple[Path, dict, dict]:
    if adapter_path.is_file():
        st_path = adapter_path
        cfg_dir = adapter_path.parent
    else:
        cfg_dir = adapter_path
        for cand in ("adapter_model.safetensors", "peft/adapter_model.safetensors", "adapters/peft/adapter_model.safetensors"):
            p = adapter_path / cand
            if p.is_file():
                st_path = p
                cfg_dir = p.parent
                break
        else:
            raise FileNotFoundError(f"no adapter_model.safetensors found under {adapter_path}")
    cfg_path = cfg_dir / "adapter_config.json"
    if not cfg_path.is_file():
        cfg_path = adapter_path / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    meta_path = adapter_path / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    return st_path, cfg, meta


def _validate_and_remap(
    raw_tensors: dict[str, tuple[list[int], bytes]],
    base_tensors: dict,
    text_pfx: str,
    expected_rank: int,
) -> dict[str, tuple[list[int], bytes]]:
    if expected_rank != 1:
        raise ValueError(f"only rank-1 adapters are supported (got r={expected_rank})")
    grouped: dict[str, dict[str, tuple[list[int], bytes]]] = {}
    for key, val in sorted(raw_tensors.items()):
        m = _SITE_RE.match(key)
        if not m:
            raise ValueError(f"unsupported rank-1 adapter tensor name: {key}")
        site, ab = m.group(1), m.group(2)
        grouped.setdefault(site, {})[ab] = val
    if not grouped:
        raise ValueError("adapter contains no supported o_proj/gate_proj rank-1 pairs")

    remapped: dict[str, tuple[list[int], bytes]] = {}
    for site, pair in sorted(grouped.items()):
        if set(pair) != {"lora_A", "lora_B"}:
            raise ValueError(f"{site}: incomplete LoRA pair (got {sorted(pair)})")
        a_shape, a_bytes = pair["lora_A"]
        b_shape, b_bytes = pair["lora_B"]
        if len(a_shape) != 2 or a_shape[0] != 1 or len(b_shape) != 2 or b_shape[1] != 1:
            raise ValueError(f"{site}: expected rank-1 shapes [1, K] / [N, 1], got {a_shape} / {b_shape}")
        in_dim, out_dim = a_shape[1], b_shape[0]
        if site.endswith(".o_proj"):
            base_name = f"{text_pfx}{site}.weight"
            if base_name not in base_tensors:
                raise ValueError(f"{site}: base tensor {base_name} not found in pack")
            want_n, want_k = [int(d) for d in base_tensors[base_name]["shape"]]
            if (out_dim, in_dim) != (want_n, want_k):
                raise ValueError(f"{site}: shape ({out_dim}, {in_dim}) != base ({want_n}, {want_k})")
        else:
            q_name = f"{text_pfx}{site[:-len('gate_proj')]}q_proj.weight"
            if q_name not in base_tensors:
                raise ValueError(f"{site}: packed q_proj base tensor {q_name} not found in pack")
            q_n, q_k = [int(d) for d in base_tensors[q_name]["shape"]]
            if q_n % 2 != 0 or (out_dim, in_dim) != (q_n // 2, q_k):
                raise ValueError(f"{site}: shape ({out_dim}, {in_dim}) != half packed q_proj ({q_n // 2}, {q_k})")
        for ab, (sh, payload) in (("lora_A", (a_shape, a_bytes)), ("lora_B", (b_shape, b_bytes))):
            dst_name = f"{text_pfx}{site}.{ab}.weight"
            if dst_name in base_tensors:
                raise ValueError(f"{dst_name}: tensor already exists in pack")
            if len(payload) != sh[0] * sh[1] * 2:
                raise ValueError(f"{dst_name}: byte length {len(payload)} != {sh[0] * sh[1] * 2}")
            remapped[dst_name] = (sh, payload)
    return remapped


def attach_rank1_adapter(
    pack_dir: Path,
    adapter_path: Path,
    out_dir: Path | None = None,
    *,
    in_place: bool = False,
    name: str | None = None,
    source: str | None = None,
    source_revision: str | None = None,
    default_efforts: tuple[str, ...] = ("high", "xhigh"),
) -> Path:
    """Append rank-1 BF16 adapter planes into a QWP1 pack without altering base tensors."""
    pack_dir = Path(pack_dir)
    adapter_path = Path(adapter_path)
    src_qwp = pack_dir / "model.qwp" if pack_dir.is_dir() else pack_dir
    if not src_qwp.is_file():
        raise FileNotFoundError(f"pack not found: {src_qwp}")
    if in_place and out_dir is not None:
        raise ValueError("pass either --in-place or --out, not both")
    if not in_place and out_dir is None:
        raise ValueError("pass either --in-place or --out <dir>")

    header, old_hdr_start = read_header(src_qwp)
    base_tensors = header["tensors"]
    text_pfx = _detect_text_prefix(base_tensors)
    st_path, cfg, meta = _resolve_adapter_files(adapter_path)
    rank = int(cfg.get("r", meta.get("r", 1)))
    alpha = float(cfg.get("lora_alpha", meta.get("lora_alpha", 1.0)))
    raw_tensors = _read_safetensors_bf16(st_path)
    new_tensors = _validate_and_remap(raw_tensors, base_tensors, text_pfx, rank)

    prov = dict(header.get("provenance", {}))
    prov["rank1_adapter"] = {
        "name": name or str(meta.get("name") or "rank1"),
        "source": source if source is not None else meta.get("base_model"),
        "source_revision": source_revision,
        "alpha": alpha,
        "rank": rank,
        "default_efforts": [e.strip().lower() for e in default_efforts if e.strip()],
    }

    target_dir = pack_dir if in_place else Path(out_dir)  # type: ignore[arg-type]
    if not in_place:
        target_dir.mkdir(parents=True, exist_ok=True)
        for item in sorted(pack_dir.iterdir()):
            if item.is_file() and item.name not in ("model.qwp", "model.qwp.sha256"):
                shutil.copy2(item, target_dir / item.name)
    dst_qwp = target_dir / "model.qwp"

    with tempfile.NamedTemporaryFile(
        prefix=".model.qwp.rank1-", suffix=".tmp", dir=target_dir, delete=False
    ) as tf:
        staged_path = Path(tf.name)
    try:
        updated_tensors = dict(base_tensors)
        with src_qwp.open("rb") as rf, staged_path.open("wb") as wf:
            left = old_hdr_start
            while left > 0:
                buf = rf.read(min(_COPY_CHUNK, left))
                if not buf:
                    raise ValueError(f"truncated source pack: {src_qwp}")
                wf.write(buf)
                left -= len(buf)
            off = old_hdr_start
            for tname, (shape, payload) in sorted(new_tensors.items()):
                pad = (-off) % _ALIGN_RAW
                if pad:
                    wf.write(b"\0" * pad)
                    off += pad
                wf.write(payload)
                updated_tensors[tname] = {"shape": shape, "kind": "bf16", "raw_off": off}
                off += len(payload)
                pad_end = (-off) % _ALIGN_RAW
                if pad_end:
                    wf.write(b"\0" * pad_end)
                    off += pad_end
            hdr_bytes = json.dumps({"provenance": prov, "tensors": updated_tensors}).encode("utf-8")
            wf.write(hdr_bytes)
            wf.seek(4)
            wf.write(len(hdr_bytes).to_bytes(8, "little"))

        audit_pack(staged_path)
        new_sha = _sha256_file(staged_path)
        os.replace(staged_path, dst_qwp)
        (target_dir / "model.qwp.sha256").write_text(f"{new_sha}  model.qwp\n", encoding="utf-8")
    except Exception:
        if staged_path.exists():
            staged_path.unlink()
        raise

    print(
        f"attached {len(new_tensors)} rank-1 tensors ({prov['rank1_adapter']['name']}) "
        f"-> {dst_qwp} (sha256={new_sha[:16]}...)",
        flush=True,
    )
    return dst_qwp


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", required=True, type=Path, help="QWP1 model directory containing model.qwp")
    ap.add_argument("--adapter", required=True, type=Path, help="Adapter directory or .safetensors path")
    ap.add_argument("--out", type=Path, default=None, help="Output pack directory")
    ap.add_argument("--in-place", action="store_true", help="Atomically update --pack/model.qwp in place")
    ap.add_argument("--name", default=None, help="Adapter name stored in provenance.rank1_adapter.name")
    ap.add_argument("--source", default=None, help="Source repo/identifier for provenance")
    ap.add_argument("--source-revision", default=None, help="Source commit SHA for provenance")
    ap.add_argument("--default-efforts", default="high,xhigh", help="Comma-separated efforts enabling adapter by default")
    args = ap.parse_args(argv)
    efforts = tuple(x.strip() for x in args.default_efforts.split(",") if x.strip())
    attach_rank1_adapter(
        args.pack,
        args.adapter,
        out_dir=args.out,
        in_place=args.in_place,
        name=args.name,
        source=args.source,
        source_revision=args.source_revision,
        default_efforts=efforts,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
