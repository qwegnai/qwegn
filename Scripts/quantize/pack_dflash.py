"""DFlash 2 / DSpine drafter weight packer: BF16 -> HQ/SHVQ + BF16 QWP1 directory."""
import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from hq_blocks import dequant_hq_blocks, hq_block_bytes
from pack import GROUP, pack_file, resolve_snapshot_dir, sha256
from shvq import format_any_quant_spec, parse_any_quant_spec
from verify import audit_pack, read_header
from w4a8_tile16 import (
    dequant_tile16_w8a8,
    is_tile16_spec,
    pack_fractional_q4_to_aq4_g256,
    parse_tile16_spec,
    resolve_any_or_tile16_spec,
    swizzle_fractional_q4_to_tile16_w4a8,
    tile16_eligible,
)

_DFLASH_QAD_MODES = {
    "w4a8": "w4a8_g256",
    "w4a8_g256": "w4a8_g256",
    "aq4_g256": "aq4_g256",
}


def _parse_dflash_quant_spec(spec_str: str) -> tuple[str, object]:
    s = spec_str.strip().lower()
    if s in _DFLASH_QAD_MODES:
        return _DFLASH_QAD_MODES[s], _DFLASH_QAD_MODES[s] if s != "aq4_g256" else None
    if is_tile16_spec(spec_str):
        fmt, spec = resolve_any_or_tile16_spec(spec_str)
        return fmt, spec
    parsed = parse_any_quant_spec(spec_str)
    return format_any_quant_spec(*parsed), parsed


def _pack_dflash_qad_linear(wp, sc, off, mode: str) -> tuple:
    if mode == "w4a8_g256":
        return swizzle_fractional_q4_to_tile16_w4a8(wp, sc, off), {"bits": 4, "group": 256, "vq": "w4a8"}
    if mode == "aq4_g256":
        return pack_fractional_q4_to_aq4_g256(wp, sc, off), {"bits": 4, "group": 256, "vq": "aq"}
    raise ValueError(f"fractional_q4 drafter tensor requires w4a8_g256 or aq4_g256, got {mode!r}")

DFLASH_RAW_EXACT = {
    "hidden_norm.weight",
    "norm.weight",
    "candidate_selector.hidden_projection.weight",
    "candidate_selector.predecessor_codebook",
    "candidate_selector.successor_codebook",
}

DFLASH_MLP_SUFFIXES = (
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)

DSPINE_VERSION_TENSORS = {
    "draft_block_causal_version",
    "last_write_refine_version",
    "selected_prefix_bridge.independent_write_version",
    "selected_prefix_bridge.terminal_disabled_version",
}


def is_dflash_raw_plane(name: str) -> bool:
    """Return True for norm, dynamic-conv, selector, and DSpine bridge planes kept in BF16."""
    if (
        name in DFLASH_RAW_EXACT
        or name.startswith("selected_prefix_bridge.")
        or name.startswith("candidate_selector.")
    ):
        return True
    return any(
        token in name
        for token in (
            "hidden_norm.",
            "norm.",
            "layernorm",
            "q_norm",
            "k_norm",
            "base_kernel",
            "kernel_projection",
            "gate_up_projection",
            "gate_down_projection",
        )
    )


def is_dflash_mlp_proj(name: str) -> bool:
    """Return True for drafter MLP linear projection weights (gate, up, down)."""
    return name in DFLASH_MLP_SUFFIXES or any(
        name.endswith("." + suffix) for suffix in DFLASH_MLP_SUFFIXES
    )


def derive_dflash_model_id(config: dict, source: Path, is_dspine: bool) -> str:
    """Derive provenance model_id with required dflash/dspine prefix from config or source."""
    prefix = "dspine_" if is_dspine else "dflash2_"
    dcfg = config.get("dflash_config") or {}
    raw_name = ""
    for candidate in (
        config.get("_name_or_path"),
        config.get("name_or_path"),
        dcfg.get("target_model_name") if isinstance(dcfg, dict) else None,
    ):
        if isinstance(candidate, str) and candidate.strip():
            raw_name = candidate.strip().rstrip("/").split("/")[-1]
            break
    if not raw_name:
        if source.parent.name == "snapshots" and source.parent.parent.name.startswith("models--"):
            parts = source.parent.parent.name.split("--", 2)
            raw_name = parts[2] if len(parts) >= 3 else parts[-1]
        elif (
            source.name in ("dflash_draft", "dflash2_draft", "draft")
            and source.parent.parent.name == "snapshots"
            and source.parent.parent.parent.name.startswith("models--")
        ):
            parts = source.parent.parent.parent.name.split("--", 2)
            raw_name = parts[2] if len(parts) >= 3 else parts[-1]
        elif source.name in ("dflash_draft", "dflash2_draft", "draft") and source.parent.name not in ("", "/", "."):
            raw_name = source.parent.name
        else:
            raw_name = source.name
    slug = re.sub(r"[^a-z0-9]+", "_", raw_name.lower()).strip("_")
    for suffix in ("_dflash2", "_dflash", "_dspine"):
        if slug.endswith(suffix) and len(slug) > len(suffix):
            slug = slug[: -len(suffix)].strip("_")
            break
    if slug in ("dflash2", "dflash", "dspine"):
        slug = ""
    if not slug:
        mt = str(config.get("model_type") or "drafter").lower()
        slug = re.sub(r"[^a-z0-9]+", "_", mt).strip("_") or "drafter"
    return f"{prefix}{slug}"


def _load_target_head_slice(
    target_head_source: Path,
    draft_vocab_size: int | None,
    hidden_size: int,
    full_vocab: int,
):
    """Slice BF16 safetensors or >=8-bit/raw QWP1 target lm_head[:rows, :hidden] (refuses <8-bit QWP)."""
    import numpy as np
    import torch
    from safetensors import safe_open

    src_dir = resolve_snapshot_dir(target_head_source).resolve(strict=True)
    head_keys = (
        "lm_head.weight",
        "language_model.lm_head.weight",
        "model.language_model.lm_head.weight",
    )
    tie_keys = (
        "model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
        "embed_tokens.weight",
    )
    qwp_path = src_dir / "model.qwp"
    if qwp_path.is_file():
        hdr, _ = read_header(qwp_path)
        tensors = hdr.get("tensors") or {}
        key = next((k for k in head_keys + tie_keys if k in tensors), None)
        if key is None:
            raise ValueError(f"target lm_head not found in {qwp_path}")
        entry = tensors[key]
        shape = list(entry.get("shape") or [])
        if len(shape) != 2 or int(shape[1]) != hidden_size:
            raise ValueError(
                f"target {key} shape {shape} incompatible with hidden_size={hidden_size}"
            )
        max_rows = min(int(shape[0]), full_vocab)
        rows = (
            max_rows
            if not draft_vocab_size or draft_vocab_size <= 0
            else min(int(draft_vocab_size), max_rows)
        )
        if rows < GROUP:
            raise ValueError(f"draft_vocab_size {rows} must be >= {GROUP}")
        if entry.get("raw_off") is not None:
            with qwp_path.open("rb") as fp:
                fp.seek(int(entry["raw_off"]))
                raw_u16 = np.frombuffer(
                    fp.read(rows * hidden_size * 2), dtype=np.uint16
                ).copy()
            tensor = torch.from_numpy(raw_u16).view(torch.bfloat16).reshape(rows, hidden_size)
            return tensor, rows, str(qwp_path)
        hq = entry.get("hq") or {}
        bits = int(hq.get("bits") or 0)
        grp = int(hq.get("group") or 32)
        vq = hq.get("vq")
        if bits < 8 or vq in ("shvq1", "w4a8", "aq"):
            raise ValueError(
                f"refusing lossy <8-bit QWP target lm_head ({bits}-bit, vq={vq}) for draft_lm_head packing"
            )
        if vq == "w8a8":
            t_b = (grp // 32) * 512 + 64
            tiles_n = rows // 16
            if rows % 16 != 0:
                raise ValueError(f"w8a8 target lm_head slice rows={rows} must be a multiple of 16")
            with qwp_path.open("rb") as fp:
                fp.seek(int(entry["hq4_off"]))
                blob = np.frombuffer(fp.read(tiles_n * (hidden_size // grp) * t_b), dtype=np.uint8).copy()
            return torch.from_numpy(dequant_tile16_w8a8(blob, rows, hidden_size, grp)), rows, str(qwp_path)
        bbytes = hq_block_bytes(bits, grp)
        nb = hidden_size // grp
        with qwp_path.open("rb") as fp:
            fp.seek(int(entry["hq4_off"]))
            raw_blks = np.frombuffer(
                fp.read(rows * nb * bbytes), dtype=np.uint8
            ).reshape(rows, nb, bbytes)
        w_f32 = dequant_hq_blocks(raw_blks, bits=bits, group=grp)
        return torch.from_numpy(w_f32), rows, str(qwp_path)

    shards = sorted(src_dir.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"no .safetensors found in target_head_source {src_dir}")
    idx_path = src_dir / "model.safetensors.index.json"
    weight_map = {}
    if idx_path.is_file():
        weight_map = json.loads(idx_path.read_text()).get("weight_map") or {}

    found_path = None
    found_key = None
    for cand in head_keys + tie_keys:
        if cand in weight_map:
            p = src_dir / weight_map[cand]
            if p.is_file():
                found_path, found_key = p, cand
                break
    if found_path is None:
        for cand in head_keys + tie_keys:
            for p in shards:
                with safe_open(p, framework="pt") as sf:
                    if cand in sf.keys():
                        found_path, found_key = p, cand
                        break
            if found_path is not None:
                break
    if found_path is None or found_key is None:
        raise ValueError(f"target lm_head not found in {src_dir}")

    with safe_open(found_path, framework="pt") as sf:
        sl = sf.get_slice(found_key)
        shape = list(sl.get_shape())
        if len(shape) != 2 or shape[1] != hidden_size:
            raise ValueError(
                f"target {found_key} shape {shape} incompatible with hidden_size={hidden_size}"
            )
        max_rows = min(int(shape[0]), full_vocab)
        rows = max_rows if not draft_vocab_size or draft_vocab_size <= 0 else min(int(draft_vocab_size), max_rows)
        if rows < GROUP:
            raise ValueError(f"draft_vocab_size {rows} must be >= {GROUP}")
        tensor = sl[:rows, :].contiguous()
    return tensor, rows, str(found_path)


def quantize_dflash_model(
    source: Path,
    destination: Path,
    quant: str = "hq4_g32_m5",
    mlp_quant: str | None = None,
    target_head_source: Path | None = None,
    draft_vocab_size: int | None = None,
    draft_head_quant: str = "shvq4_g32",
    flat_root: bool = True,
) -> dict:
    """Pack a DFlash 2 or DSpine safetensors checkpoint into a QWP1 directory."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

    torch.set_num_threads(min(os.cpu_count() or 8, 16))
    source = resolve_snapshot_dir(source).resolve(strict=True)
    destination = destination.expanduser().absolute()
    if destination.exists():
        raise FileExistsError(f"output already exists: {destination}")
    if destination.suffix == ".qwp":
        raise ValueError("--out must be a model directory, not a .qwp file")
    files = sorted(source.glob("*.safetensors"))
    if not files:
        raise ValueError(f"no .safetensors under {source}")
    config_path = source / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing config.json in {source}")
    config = json.loads(config_path.read_text())
    archs = config.get("architectures") or []
    is_draft_arch = any("DraftModel" in str(a) or "DFlash" in str(a) for a in archs)
    if not is_draft_arch and "dflash_config" not in config:
        raise ValueError(f"not a DFlash2/DSpine DraftModel checkpoint: {archs}")

    q_heads = int(config["num_attention_heads"])
    kv_heads = int(config.get("num_key_value_heads") or q_heads)
    q_rank = int(config.get("q_lora_rank") or 0)
    nope_d = int(config.get("qk_nope_head_dim") or 0)
    rope_d = int(config.get("qk_rope_head_dim") or 0)
    split_mla_qb = q_rank > 0 and nope_d > 0 and rope_d > 0
    raw_hd = config.get("head_dim")
    if raw_hd is not None and not (nope_d > 0 and rope_d > 0 and int(raw_hd) == rope_d):
        resolved_hd = int(raw_hd)
    elif config.get("qk_head_dim"):
        resolved_hd = int(config["qk_head_dim"])
    elif nope_d + rope_d > 0:
        resolved_hd = nope_d + rope_d
    else:
        resolved_hd = int(config["hidden_size"]) // q_heads

    shard_names, expected_shapes, tensor_shard = {}, {}, {}
    seen_sources = set()
    for path in files:
        with safe_open(path, framework="pt") as sf:
            shard_names[path] = list(sf.keys())
            for name in shard_names[path]:
                if name in seen_sources:
                    raise ValueError(f"duplicate source tensor: {name}")
                seen_sources.add(name)
                tensor_shard[name] = path
                if name in DSPINE_VERSION_TENSORS or name.endswith((".weight_scale", ".weight_offset")):
                    continue
                if name.endswith(".weight_packed"):
                    sh = list(sf.get_slice(name).get_shape())
                    expected_shapes[name[: -len("_packed")]] = [int(sh[0]), int(sh[1]) * 2]
                elif split_mla_qb and name.endswith(".self_attn.q_b_proj.weight"):
                    pfx = name[: -len("q_b_proj.weight")]
                    expected_shapes[pfx + "q_b_nope_proj.weight"] = [q_heads * nope_d, q_rank]
                    expected_shapes[pfx + "q_b_rope_proj.weight"] = [q_heads * rope_d, q_rank]
                else:
                    expected_shapes[name] = list(sf.get_slice(name).get_shape())

    has_qad_packed = any(n.endswith(".weight_packed") for n in seen_sources)
    eff_quant = "w4a8_g256" if (has_qad_packed and quant == "hq4_g32_m5") else quant
    quant_canonical, spec = _parse_dflash_quant_spec(eff_quant)
    mlp_canonical, mlp_spec = (
        _parse_dflash_quant_spec(mlp_quant) if mlp_quant is not None else (quant_canonical, spec)
    )
    if has_qad_packed and (quant_canonical not in ("w4a8_g256", "aq4_g256") or mlp_canonical not in ("w4a8_g256", "aq4_g256")):
        raise ValueError(
            f"fractional_q4 drafter checkpoint requires w4a8_g256 or aq4_g256 (got quant={quant!r}, mlp={mlp_quant!r})"
        )
    if not has_qad_packed and (spec is None or mlp_spec is None):
        raise ValueError(
            f"{quant_canonical}/{mlp_canonical} requires a fractional_q4 drafter checkpoint with .weight_packed planes"
        )
    head_canonical, head_spec = (
        resolve_any_or_tile16_spec(draft_head_quant) if target_head_source is not None else (None, None)
    )
    quant_recorded = (
        quant_canonical
        if mlp_canonical == quant_canonical
        else f"{quant_canonical}__mlp_{mlp_canonical}"
    )
    if head_canonical is not None:
        quant_recorded = f"{quant_recorded}__head_{head_canonical}"

    draft_head_tensor = None
    resolved_draft_vocab = None
    if target_head_source is not None:
        if "draft_lm_head.weight" in seen_sources or "lm_head.weight" in seen_sources:
            raise ValueError("checkpoint already embeds draft_lm_head.weight / lm_head.weight")
        draft_head_tensor, resolved_draft_vocab, _ = _load_target_head_slice(
            Path(target_head_source),
            draft_vocab_size=draft_vocab_size,
            hidden_size=int(config["hidden_size"]),
            full_vocab=int(config["vocab_size"]),
        )
        expected_shapes["draft_lm_head.weight"] = [resolved_draft_vocab, int(config["hidden_size"])]
        dcfg_mut = dict(config.get("dflash_config") or {})
        dcfg_mut["draft_vocab_size"] = resolved_draft_vocab
        config["dflash_config"] = dcfg_mut

    h = hashlib.sha256()
    for path in files:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    sha256_source_hex = h.hexdigest()

    stats = {quant_canonical: 0, "bf16": 0}
    if mlp_canonical != quant_canonical:
        stats[mlp_canonical] = 0
    if head_canonical is not None and head_canonical not in stats:
        stats[head_canonical] = 0

    def _pop_or_load_aux(local_tensors: dict, aux_key: str):
        if aux_key in local_tensors:
            return local_tensors.pop(aux_key)
        aux_path = tensor_shard.get(aux_key)
        if aux_path is None:
            raise ValueError(f"missing fractional_q4 auxiliary tensor: {aux_key}")
        with safe_open(aux_path, framework="pt") as sf_aux:
            return sf_aux.get_tensor(aux_key)

    def stream():
        nonlocal draft_head_tensor
        if draft_head_tensor is not None and head_spec is not None and head_canonical is not None:
            arr_head = draft_head_tensor
            draft_head_tensor = None
            stats[head_canonical] += 1
            yield "draft_lm_head.weight", arr_head, head_spec
        for path in files:
            tensors = load_file(path)
            for name in shard_names[path]:
                if name.endswith((".weight_scale", ".weight_offset")):
                    tensors.pop(name, None)
                    continue
                arr = tensors.pop(name)
                if name in DSPINE_VERSION_TENSORS:
                    val = int(arr.item())
                    if val != 1:
                        raise ValueError(f"unsupported {name}={val} (expected 1)")
                    continue
                if name.endswith(".weight_packed"):
                    logical_name = name[: -len("_packed")]
                    sc = _pop_or_load_aux(tensors, f"{logical_name}_scale")
                    off = _pop_or_load_aux(tensors, f"{logical_name}_offset")
                    active_q = mlp_canonical if is_dflash_mlp_proj(logical_name) else quant_canonical
                    payload, hq_meta = _pack_dflash_qad_linear(arr, sc, off, active_q)
                    stats[active_q] += 1
                    yield logical_name, payload, ("prepacked_hq4", [int(arr.shape[0]), int(arr.shape[1]) * 2], hq_meta)
                    continue
                if split_mla_qb and name.endswith(".self_attn.q_b_proj.weight"):
                    pfx = name[: -len("q_b_proj.weight")]
                    viewed = arr.view(q_heads, nope_d + rope_d, q_rank)
                    qb_nope = viewed[:, :nope_d, :].reshape(q_heads * nope_d, q_rank).contiguous()
                    qb_rope = viewed[:, nope_d:, :].reshape(q_heads * rope_d, q_rank).contiguous()
                    stats[quant_canonical] += 2
                    yield pfx + "q_b_nope_proj.weight", qb_nope, spec
                    yield pfx + "q_b_rope_proj.weight", qb_rope, spec
                    continue
                raw = (
                    is_dflash_raw_plane(name)
                    or arr.ndim != 2
                    or arr.shape[0] < GROUP
                    or arr.shape[1] % GROUP != 0
                )
                if raw:
                    stats["bf16"] += 1
                    yield name, arr, True
                elif is_dflash_mlp_proj(name):
                    if is_tile16_spec(mlp_spec) and not tile16_eligible(arr.shape, parse_tile16_spec(mlp_spec)[1]):
                        stats["bf16"] += 1
                        yield name, arr, True
                    else:
                        stats[mlp_canonical] += 1
                        yield name, arr, mlp_spec
                elif is_tile16_spec(spec) and not tile16_eligible(arr.shape, parse_tile16_spec(spec)[1]):
                    stats["bf16"] += 1
                    yield name, arr, True
                else:
                    stats[quant_canonical] += 1
                    yield name, arr, spec

    dcfg = config.get("dflash_config", {})
    bridge_cfg = dcfg.get("selected_prefix_code_bridge") or config.get("selected_prefix_code_bridge")
    is_dspine = isinstance(bridge_cfg, dict) or bool(bridge_cfg)
    if is_dspine:
        bdict = bridge_cfg if isinstance(bridge_cfg, dict) else {}
        code_size = bdict.get("code_size", config.get("selected_prefix_code_size", 1024))
        rank = bdict.get("rank", config.get("selected_prefix_rank", 512))
        geo_str = (
            f"qwg-dspine-v1:{config['hidden_size']}|{config['vocab_size']}|"
            f"{config['intermediate_size']}|{config['num_hidden_layers']}|"
            f"{q_heads}|{kv_heads}|"
            f"{resolved_hd}|{config.get('block_size', dcfg.get('block_size', 16))}|"
            f"{code_size}|{rank}"
        )
    else:
        geo_str = (
            f"qwg-dflash2-v1:{config['hidden_size']}|{config['vocab_size']}|"
            f"{config['intermediate_size']}|{config['num_hidden_layers']}|"
            f"{q_heads}|{kv_heads}|"
            f"{resolved_hd}|{dcfg.get('block_size', 8)}|"
            f"{dcfg.get('selector_rank', 256)}|{dcfg.get('selector_top_k', 16)}"
        )
    model_id = derive_dflash_model_id(config, source, is_dspine)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
        staging = Path(temp) / "model"
        assets = staging if flat_root else staging / "assets"
        assets.mkdir(parents=True, exist_ok=True)
        manifest = {}
        for src in sorted(source.iterdir()):
            if (
                not src.is_file()
                or src.name.startswith(".")
                or src.name.endswith((".safetensors", ".index.json"))
            ):
                continue
            dst_asset = assets / src.name
            if src.name == "config.json" and resolved_draft_vocab is not None:
                dst_asset.write_text(json.dumps(config, indent=2) + "\n")
            else:
                shutil.copyfile(src, dst_asset)
            manifest[src.name] = {"sha256": sha256(dst_asset), "bytes": dst_asset.stat().st_size}
        manifest_path = assets / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True))
        weights = staging / "model.qwp"
        pack_file(
            stream(),
            weights,
            {
                "model_id": model_id,
                "geometry_hash": hashlib.sha256(geo_str.encode()).hexdigest(),
                "source": str(source),
                "sha256_source": sha256_source_hex,
                "quant_recorded": quant_recorded,
                "assets_dir": "." if flat_root else "assets",
                "assets_manifest_sha256": sha256(manifest_path),
            },
        )
        audit_pack(weights, expected_shapes=expected_shapes)
        (staging / "model.qwp.sha256").write_text(f"{sha256(weights)}  model.qwp\n")
        if destination.exists():
            raise FileExistsError(f"output appeared during quantization: {destination}")
        staging.rename(destination)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, metavar="DIR")
    ap.add_argument("--out", required=True, metavar="DIR")
    ap.add_argument("--quant", default="hq4_g32_m5", metavar="SPEC")
    ap.add_argument("--mlp-quant", default=None, metavar="SPEC")
    ap.add_argument("--target-head-source", default=None, metavar="DIR")
    ap.add_argument("--draft-vocab-size", type=int, default=None, metavar="ROWS")
    ap.add_argument("--draft-head-quant", default="shvq4_g32", metavar="SPEC")
    ap.add_argument("--flat-root", dest="flat_root", action="store_true", default=True)
    ap.add_argument("--legacy-assets", dest="flat_root", action="store_false")
    args = ap.parse_args()
    res = quantize_dflash_model(
        Path(args.model),
        Path(args.out),
        quant=args.quant,
        mlp_quant=args.mlp_quant,
        target_head_source=Path(args.target_head_source) if args.target_head_source else None,
        draft_vocab_size=args.draft_vocab_size,
        draft_head_quant=args.draft_head_quant,
        flat_root=args.flat_root,
    )
    q_parts = [f"{v} {k.upper()}" for k, v in res.items() if k != "bf16"]
    print(f"packed {' + '.join(q_parts)} + {res['bf16']} BF16 tensors -> {args.out}")
