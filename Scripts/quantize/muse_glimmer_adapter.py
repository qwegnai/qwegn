"""Muse-Glimmer-1.5 QWP1 packer adapter (dense GQA 16:1 + per-head q/gate interleave + ViT-G/14)."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

from ernie55_adapter import ShardReader
from pack import pack_file, resolve_snapshot_dir, sha256
from shvq import format_any_quant_spec, parse_any_quant_spec
from verify import audit_pack
from w4a8_tile16 import (
    dequant_fractional_q4_bf16,
    dequant_int4_affine_bf16,
    dequant_int8_symmetric_bf16,
    pack_fractional_q4_to_aq4_g256,
    swizzle_fractional_q4_to_tile16_w4a8,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "oracle"))
from emit_pack_identity import MODEL_ID, geo_v2  # noqa: E402

_QAD_QUANT_MODES = {
    "w4a8": "w4a8_g256",
    "w4a8_g256": "w4a8_g256",
    "aq4_g256": "aq4_g256",
}


def interleave_q_and_gate(q_w, gate_w, *, q_heads: int, head_dim: int):
    """Interleave per-head `[q_proj, gate_proj]` into `[q_0, g_0, q_1, g_1, ...]`."""
    import torch

    in_dim = int(q_w.shape[1])
    if q_w.shape != (q_heads * head_dim, in_dim) or gate_w.shape != (q_heads * head_dim, in_dim):
        raise ValueError(
            f"q/gate shape mismatch: q={tuple(q_w.shape)} gate={tuple(gate_w.shape)} "
            f"expected ({q_heads * head_dim}, {in_dim})"
        )
    qv = q_w.view(q_heads, head_dim, in_dim)
    gv = gate_w.view(q_heads, head_dim, in_dim)
    return torch.cat([qv, gv], dim=1).reshape(q_heads * 2 * head_dim, in_dim).contiguous()


def _text_prefix(reader: ShardReader) -> str:
    for pfx in ("model.language_model.", "model.", ""):
        if reader.has(f"{pfx}embed_tokens.weight") or reader.has(f"{pfx}embed_tokens.weight_packed"):
            return pfx
    return "model.language_model."


def _resolve_lm_head_name(reader: ShardReader, text_pfx: str) -> str | None:
    for cand in ("lm_head.weight", f"{text_pfx}lm_head.weight"):
        if reader.has(cand) or reader.has(f"{cand}_packed"):
            return cand
    return None


def _pack_qad_linear(wp, sc, off, mode: str) -> tuple:
    if mode == "w4a8_g256":
        return swizzle_fractional_q4_to_tile16_w4a8(wp, sc, off), {"bits": 4, "group": 256, "vq": "w4a8"}
    if mode == "aq4_g256":
        return pack_fractional_q4_to_aq4_g256(wp, sc, off), {"bits": 4, "group": 256, "vq": "aq"}
    raise ValueError(f"Unsupported QAD quant mode: {mode}")


def build_muse_glimmer_expected_shapes(tc: dict, reader: ShardReader, text_pfx: str) -> dict[str, list[int]]:
    h = int(tc["hidden_size"])
    inter = int(tc["intermediate_size"])
    q_heads = int(tc["num_attention_heads"])
    kv_heads = int(tc["num_key_value_heads"])
    head_dim = int(tc["head_dim"])
    vocab = int(tc["vocab_size"])
    num_layers = int(tc["num_hidden_layers"])
    tie_emb = bool(tc.get("tie_word_embeddings", False))
    exp: dict[str, list[int]] = {
        f"{text_pfx}embed_tokens.weight": [vocab, h],
        f"{text_pfx}norm.weight": [h],
    }
    for i in range(num_layers):
        blk = f"{text_pfx}layers.{i}."
        for ln in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ):
            if reader.has(blk + ln):
                exp[blk + ln] = [h]
        exp[blk + "self_attn.q_proj.weight"] = [q_heads * 2 * head_dim, h]
        exp[blk + "self_attn.k_proj.weight"] = [kv_heads * head_dim, h]
        exp[blk + "self_attn.v_proj.weight"] = [kv_heads * head_dim, h]
        exp[blk + "self_attn.o_proj.weight"] = [h, q_heads * head_dim]
        exp[blk + "mlp.gate_proj.weight"] = [inter, h]
        exp[blk + "mlp.up_proj.weight"] = [inter, h]
        exp[blk + "mlp.down_proj.weight"] = [h, inter]
    if not tie_emb:
        lm_name = _resolve_lm_head_name(reader, text_pfx)
        if lm_name is not None:
            exp[lm_name] = [vocab, h]
    for name, shape in sorted(reader.shapes.items()):
        if not name.startswith(("model.vision_", "vision_")):
            continue
        if name.endswith((".weight_scale", ".weight_min", ".weight_offset")):
            continue
        if name.endswith(".weight_packed"):
            stem = name[: -len("_packed")]
            exp[stem] = [int(shape[0]), int(shape[1]) * 2]
        else:
            exp[name] = list(shape)
    return exp


def quantize_muse_glimmer_model(
    source: Path,
    destination: Path,
    flat_root: bool = True,
    quant: str = "shvq4_g64",
    group_size: int | None = None,
    dense_quant: str | None = None,
    mlp_quant: str | None = None,
    head_quant: str | None = None,
    expert_quant: str | None = None,
    expert_down_quant: str | None = None,
    rank1_adapter: Path | None = None,
) -> Path:
    """Pack Muse-Glimmer-1.5 BF16 or QAD INT4 checkpoint into a flat-root QWP1 package."""
    _ = expert_quant, expert_down_quant
    source = resolve_snapshot_dir(Path(source))
    destination = Path(destination)
    cfg_path = source / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = cfg["text_config"] if "text_config" in cfg else cfg
    mt = cfg.get("model_type") or tc.get("model_type") or "muse_glimmer"

    idx_path = source / "model.safetensors.index.json"
    if idx_path.is_file():
        wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        files = [source / f for f in sorted(set(wm.values()))]
    else:
        files = sorted(source.glob("*.safetensors"))
    reader = ShardReader(source, files)
    text_pfx = _text_prefix(reader)
    is_qad_packed = (source / "packed_quant_config.json").is_file() or reader.has(
        f"{text_pfx}layers.0.self_attn.q_proj.weight_packed"
    )

    if is_qad_packed:
        raw_q = (dense_quant or ("w4a8_g256" if quant in ("shvq4_g64", "hq4_g32_m5") else quant)).strip().lower()
        if raw_q not in _QAD_QUANT_MODES:
            reader.close()
            raise ValueError(
                f"QAD fractional_q4 checkpoint requires w4a8_g256 or aq4_g256 (got {raw_q!r}); "
                "refusing lossy smaller-group re-quantization"
            )
        canonical_q = _QAD_QUANT_MODES[raw_q]

        def _resolve_qad_override(spec: str | None) -> str:
            if not spec:
                return canonical_q
            s = spec.strip().lower()
            if s not in _QAD_QUANT_MODES:
                reader.close()
                raise ValueError(f"Unsupported QAD override {spec!r}; expected w4a8_g256 or aq4_g256")
            return _QAD_QUANT_MODES[s]

        mlp_q = _resolve_qad_override(mlp_quant)
        head_q = _resolve_qad_override(head_quant)
    else:
        q_label = dense_quant or quant
        if q_label.strip().lower() in _QAD_QUANT_MODES:
            reader.close()
            raise ValueError(f"{q_label!r} requires a QAD fractional_q4 checkpoint with .weight_packed planes")
        bits, group, is_rotated, is_shvq = parse_any_quant_spec(q_label, default_group=group_size)
        if group not in (32, 64):
            reader.close()
            raise ValueError(f"Unsupported group size {group} for {q_label}")
        canonical_q = format_any_quant_spec(bits, group, is_rotated, is_shvq)

        def _resolve_override(spec: str | None) -> str:
            if not spec:
                return canonical_q
            ob, og, orot, oshvq = parse_any_quant_spec(spec, default_group=group_size)
            if og not in (32, 64):
                reader.close()
                raise ValueError(f"Unsupported group size {og} for {spec}")
            return format_any_quant_spec(ob, og, orot, oshvq)

        mlp_q = _resolve_override(mlp_quant)
        head_q = _resolve_override(head_quant)

    quant_recorded = canonical_q
    if mlp_q != canonical_q:
        quant_recorded += f"+mlp:{mlp_q}"
    if head_q != canonical_q:
        quant_recorded += f"+head:{head_q}"
    geo_digest = hashlib.sha256(
        geo_v2(tc, parent_mt=cfg.get("model_type"), parent_cfg=cfg).encode("utf-8")
    ).hexdigest()
    sha_src = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    expected_shapes = build_muse_glimmer_expected_shapes(tc, reader, text_pfx)
    stats: dict[str, int] = {}

    def bump(kind: str) -> None:
        stats[kind] = stats.get(kind, 0) + 1

    def stream():
        h = int(tc["hidden_size"])
        inter = int(tc["intermediate_size"])
        q_heads = int(tc["num_attention_heads"])
        kv_heads = int(tc["num_key_value_heads"])
        head_dim = int(tc["head_dim"])
        vocab = int(tc["vocab_size"])
        num_layers = int(tc["num_hidden_layers"])
        tie_emb = bool(tc.get("tie_word_embeddings", False))
        emitted: set[str] = set()

        emb_name = f"{text_pfx}embed_tokens.weight"
        bump("bf16"); emitted.add(emb_name)
        if is_qad_packed and reader.has(f"{emb_name}_packed"):
            emb_arr = dequant_fractional_q4_bf16(
                reader.get(f"{emb_name}_packed"),
                reader.get(f"{emb_name}_scale"),
                reader.get(f"{emb_name}_offset"),
            )
            emitted.update((f"{emb_name}_packed", f"{emb_name}_scale", f"{emb_name}_offset"))
            yield emb_name, emb_arr, "bf16"
        else:
            yield emb_name, reader.get(emb_name), "bf16"

        norm_name = f"{text_pfx}norm.weight"
        bump("bf16"); emitted.add(norm_name)
        yield norm_name, reader.get(norm_name), "bf16"

        for i in range(num_layers):
            blk = f"{text_pfx}layers.{i}."
            for ln in (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            ):
                if reader.has(blk + ln):
                    bump("bf16"); emitted.add(blk + ln)
                    yield blk + ln, reader.get(blk + ln), "bf16"

            q_name = blk + "self_attn.q_proj.weight"
            g_name = blk + "self_attn.gate_proj.weight"
            if is_qad_packed:
                qg_wp = interleave_q_and_gate(
                    reader.get(f"{q_name}_packed"), reader.get(f"{g_name}_packed"),
                    q_heads=q_heads, head_dim=head_dim,
                )
                qg_sc = interleave_q_and_gate(
                    reader.get(f"{q_name}_scale"), reader.get(f"{g_name}_scale"),
                    q_heads=q_heads, head_dim=head_dim,
                )
                qg_off = interleave_q_and_gate(
                    reader.get(f"{q_name}_offset"), reader.get(f"{g_name}_offset"),
                    q_heads=q_heads, head_dim=head_dim,
                )
                payload, hq_meta = _pack_qad_linear(qg_wp, qg_sc, qg_off, canonical_q)
                bump(canonical_q)
                emitted.update((
                    q_name, g_name,
                    f"{q_name}_packed", f"{q_name}_scale", f"{q_name}_offset",
                    f"{g_name}_packed", f"{g_name}_scale", f"{g_name}_offset",
                ))
                yield q_name, payload, ("prepacked_hq4", [q_heads * 2 * head_dim, h], hq_meta)
            else:
                q_inter = interleave_q_and_gate(
                    reader.get(q_name), reader.get(g_name), q_heads=q_heads, head_dim=head_dim
                )
                bump(canonical_q); emitted.update((q_name, g_name))
                yield q_name, q_inter, canonical_q

            proj_specs = (
                ("self_attn.k_proj.weight", [kv_heads * head_dim, h]),
                ("self_attn.v_proj.weight", [kv_heads * head_dim, h]),
                ("self_attn.o_proj.weight", [h, q_heads * head_dim]),
                ("mlp.gate_proj.weight", [inter, h]),
                ("mlp.up_proj.weight", [inter, h]),
                ("mlp.down_proj.weight", [h, inter]),
            )
            for sfx, shape_2d in proj_specs:
                name = blk + sfx
                tq = mlp_q if sfx.startswith("mlp.") else canonical_q
                bump(tq)
                if is_qad_packed:
                    payload, hq_meta = _pack_qad_linear(
                        reader.get(f"{name}_packed"),
                        reader.get(f"{name}_scale"),
                        reader.get(f"{name}_offset"),
                        tq,
                    )
                    emitted.update((name, f"{name}_packed", f"{name}_scale", f"{name}_offset"))
                    yield name, payload, ("prepacked_hq4", shape_2d, hq_meta)
                else:
                    emitted.add(name)
                    yield name, reader.get(name), tq

        if not tie_emb:
            lm_name = _resolve_lm_head_name(reader, text_pfx)
            if lm_name is not None:
                bump(head_q)
                if is_qad_packed and reader.has(f"{lm_name}_packed"):
                    payload, hq_meta = _pack_qad_linear(
                        reader.get(f"{lm_name}_packed"),
                        reader.get(f"{lm_name}_scale"),
                        reader.get(f"{lm_name}_offset"),
                        head_q,
                    )
                    emitted.update((lm_name, f"{lm_name}_packed", f"{lm_name}_scale", f"{lm_name}_offset"))
                    yield lm_name, payload, ("prepacked_hq4", [vocab, h], hq_meta)
                else:
                    emitted.add(lm_name)
                    yield lm_name, reader.get(lm_name), head_q

        for name in sorted(reader.shapes):
            if name in emitted or not name.startswith(("model.vision_", "vision_")):
                continue
            if name.endswith((".weight_scale", ".weight_min", ".weight_offset")):
                continue
            if name.endswith(".weight_packed"):
                stem = name[: -len("_packed")]
                arr = dequant_int4_affine_bf16(
                    reader.get(name), reader.get(f"{stem}_scale"), reader.get(f"{stem}_min")
                )
                emitted.update((name, stem, f"{stem}_scale", f"{stem}_min"))
                bump("bf16")
                yield stem, arr, "bf16"
            elif reader.has(f"{name}_scale"):
                arr = dequant_int8_symmetric_bf16(reader.get(name), reader.get(f"{name}_scale"))
                emitted.update((name, f"{name}_scale"))
                bump("bf16")
                yield name, arr, "bf16"
            else:
                emitted.add(name)
                bump("bf16")
                yield name, reader.get(name), "bf16"

    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
            staging = Path(temp) / "model"
            assets = staging if flat_root else staging / "assets"
            assets.mkdir(parents=True, exist_ok=True)
            manifest: dict[str, dict] = {}
            for src in sorted(source.iterdir()):
                if (
                    not src.is_file()
                    or src.name.startswith(".")
                    or src.name.endswith((".safetensors", ".index.json", ".pyc"))
                    or src.name == "crc32.txt"
                ):
                    continue
                shutil.copyfile(src, assets / src.name)
                manifest[src.name] = {"sha256": sha256(src), "bytes": src.stat().st_size}
            manifest_path = assets / "manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True))

            weights = staging / "model.qwp"
            pack_file(
                stream(),
                weights,
                {
                    "model_id": MODEL_ID.get(mt, "muse_glimmer"),
                    "geometry_digest": geo_digest,
                    "source": str(source),
                    "sha256_source": sha_src,
                    "source_revision": (
                        source.name
                        if source.parent.name == "snapshots"
                        and len(source.name) == 40
                        and all(c in "0123456789abcdef" for c in source.name)
                        else None
                    ),
                    "quant_recorded": quant_recorded,
                    "hq8_reference": None,
                    "assets_dir": "." if flat_root else "assets",
                    "assets_manifest_sha256": sha256(manifest_path),
                },
            )
            audit_pack(weights, expected_shapes=expected_shapes)
            (staging / "model.qwp.sha256").write_text(f"{sha256(weights)}  model.qwp\n")
            if destination.exists():
                raise FileExistsError(f"output appeared during quantization: {destination}")
            staging.rename(destination)
    finally:
        reader.close()
    if rank1_adapter is not None:
        from attach_rank1_adapter import attach_rank1_adapter

        attach_rank1_adapter(destination, rank1_adapter, in_place=True)
    print(f"packed quant={quant_recorded} stats={stats} -> {destination}", flush=True)
    return destination / "model.qwp"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--quant", default="shvq4_g64")
    ap.add_argument("--group-size", type=int, default=None)
    ap.add_argument("--dense-quant", default=None)
    ap.add_argument("--mlp-quant", default=None)
    ap.add_argument("--head-quant", default=None)
    ap.add_argument("--rank1-adapter", type=Path, default=None)
    ap.add_argument("--flat-root", dest="flat_root", action="store_true", default=True)
    ap.add_argument("--legacy-assets", dest="flat_root", action="store_false")
    args = ap.parse_args()
    quantize_muse_glimmer_model(
        args.model,
        args.out,
        flat_root=args.flat_root,
        quant=args.quant,
        group_size=args.group_size,
        dense_quant=args.dense_quant,
        mlp_quant=args.mlp_quant,
        head_quant=args.head_quant,
        rank1_adapter=args.rank1_adapter,
    )
