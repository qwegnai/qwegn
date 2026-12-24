"""DeepSeek-V4.1-Flash-1214 (deepseek_v41) out-of-core QWP1, DSpark & Engram packer.
Packs 32x32 FP8+UE8M0 dense/shared weights, MXFP4_G32 3D fused routed expert slabs,
shifted 4-stream mHC, shared-KV 2-level indexer HCA, ViT+Aligner, DSpark MTP, and
compressed-vocab Engram LUT + multi-layer QNGRAM v3 / HF-FP8 streaming manifests.
"""
from __future__ import annotations

import argparse, errno, hashlib, json, math, os, shutil, struct, sys, tempfile
from pathlib import Path
import numpy as np

from ernie55_adapter import ShardReader, _hq_meta, _make_emitter, normalize_quant_spec
from hq_blocks import dequant_with_scale_inv, validate_source_quant_config
from pack import pack_file, resolve_assets_dir, sha256, synthesize_base_chat_template
from pack_ngram import audit_ngram_bin, build_ngram_bin, copy_compat_assets, resolve_tokenizer_dir
from shvq import any_block_bytes, parse_any_quant_spec, quant_any_blocks
from swar import is_swar_spec, parse_swar_spec, quant_swar_blocks, swar_slab_bytes
from verify import audit_pack, read_header
from w4a8_tile16 import (
    is_rotated_tile16_spec, is_tile16_spec, parse_tile16_spec,
    quant_f32_to_tile16_hq4a8, quant_f32_to_tile16_hq8a8,
    quant_f32_to_tile16_w4a8, quant_f32_to_tile16_w8a8,
    resolve_any_or_tile16_spec, validate_tile16_basis_consistency,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "oracle"))
from emit_pack_identity import MODEL_ID, geo_v2  # noqa: E402


class DeepSeekV41ShardReader(ShardReader):
    """ShardReader supporting both HF `*_scale_inv` and DeepSeek-V4.1 `*.scale` tensors."""

    def get(self, name: str):
        t = self._handle(self.tensor_to_file[name]).get_tensor(name)
        if (sinv := f"{name}_scale_inv") in self.tensor_to_file:
            return dequant_with_scale_inv(
                t, self._handle(self.tensor_to_file[sinv]).get_tensor(sinv),
                fp8_block_size=self.fp8_block_size,
            )
        if name.endswith(".weight"):
            sc_name = name[:-6] + "scale"
            if sc_name in self.tensor_to_file:
                return dequant_with_scale_inv(
                    t, self._handle(self.tensor_to_file[sc_name]).get_tensor(sc_name),
                    fp8_block_size=self.fp8_block_size,
                )
        return t


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    if n % 3 == 0:
        return n == 3
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def _find_next_prime(start: int, seen: set[int]) -> int:
    cand = start + 1
    while cand in seen or not _is_prime(cand):
        cand += 1
    return cand


def build_compressed_token_map_from_tokenizer(tok_dir: Path) -> tuple[list[int], int]:
    """Mirror `inference/engram.py:build_compressed_token_map` deterministically."""
    from tokenizers import Regex, Tokenizer, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.NFD(),
        normalizers.StripAccents(),
        normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    backend = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    vocab_size = backend.get_vocab_size(with_added_tokens=True)
    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_size
    for token_id in range(vocab_size):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def compute_engram_layout_tables(tc: dict, compressed_vocab_size: int) -> dict:
    """Compute exact per-layer multipliers, disjoint primes, and offsets matching `inference/engram.py`."""
    layer_ids = [int(x) for x in (tc.get("engram_layer_ids") or [])]
    num_embeddings = [int(x) for x in (tc.get("engram_num_embeddings") or [])]
    max_ngram = int(tc.get("engram_max_ngram_size", 4))
    vocab_base = int(tc.get("engram_vocab_size", 16_000_000))
    n_heads = int(tc.get("engram_n_heads", 8))
    head_dim = int(tc.get("engram_head_dim", 256))
    primes_all: list[list[list[int]]] = []
    offsets_all: list[list[int]] = []
    seen: set[int] = set()
    for _ in layer_ids:
        per_ngram: list[list[int]] = []
        flat: list[int] = []
        for _ in range(max_ngram - 1):
            sizes: list[int] = []
            cur = vocab_base - 1
            for _ in range(n_heads):
                cur = _find_next_prime(cur, seen)
                seen.add(cur)
                sizes.append(cur)
                flat.append(cur)
            per_ngram.append(sizes)
        primes_all.append(per_ngram)
        acc = 0
        offs: list[int] = []
        for sz in flat:
            offs.append(acc)
            acc += sz
        offsets_all.append(offs)
    max_long = np.iinfo(np.int64).max
    mult_bound = max(1, (max_long // compressed_vocab_size) // 2)
    multipliers: list[list[int]] = []
    for lid in layer_ids:
        rng = np.random.default_rng(10007 * lid)
        vals = rng.integers(low=0, high=mult_bound, size=(max_ngram,), dtype=np.int64)
        multipliers.append([int(v * 2 + 1) for v in vals])
    return {
        "layer_ids": layer_ids,
        "num_embeddings": num_embeddings,
        "max_ngram_size": max_ngram,
        "vocab_size": vocab_base,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "primes": primes_all,
        "offsets": offsets_all,
        "multipliers": multipliers,
    }


def _scan_safetensors_tensor_meta(files: list[Path], names: set[str]) -> dict[str, dict]:
    found: dict[str, dict] = {}
    for p in files:
        with p.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        for k in names:
            if k in hdr and k not in found:
                e = hdr[k]
                lo, hi = e["data_offsets"]
                found[k] = {
                    "file": p.name, "key": k, "dtype": e["dtype"],
                    "shape": list(e["shape"]), "base_off": 8 + hlen + lo, "n_bytes": hi - lo,
                }
    return found


def _fold_deepseek_mhc(reader: DeepSeekV41ShardReader, prefix: str, kind: str, streams: int, h: int):
    import torch
    rows, width = 2 * streams + streams * streams, streams * h
    fn = reader.get(f"{prefix}hc_{kind}_fn").to(torch.float32).reshape(rows, width).clone()
    sc = reader.get(f"{prefix}hc_{kind}_scale").to(torch.float32).reshape(3)
    bs = reader.get(f"{prefix}hc_{kind}_base").to(torch.float32).reshape(rows).contiguous()
    fn[0:streams] *= sc[0]
    fn[streams:2 * streams] *= sc[1]
    fn[2 * streams:] *= sc[2]
    return fn.contiguous(), bs


def _wo_a_spec(dense_spec, dense_fmt: str):
    """Pin `self_attn.wo_a.weight` to `shvq4_g32` when dense quant uses SWAR or Tile16."""
    if isinstance(dense_spec, str) and (is_swar_spec(dense_spec) or is_tile16_spec(dense_spec)):
        return parse_any_quant_spec("shvq4_g32"), "shvq4_g32"
    return dense_spec, dense_fmt


def _pack_expert_slab(
    reader: DeepSeekV41ShardReader, n_exp: int, n_rows: int, k_cols: int,
    spec, batch_size: int, fetch_fn, *, use_metal: bool = True,
) -> tuple[np.ndarray, dict | None]:
    import torch
    if isinstance(spec, str) and is_swar_spec(spec):
        bits, grp = parse_swar_spec(spec)
        per_exp = swar_slab_bytes(bits, n_rows, k_cols)
        meta = {"bits": bits, "group": grp, "vq": "swar1"}
        step = min(batch_size, 16)
        quant_fn = lambda mat: quant_swar_blocks(mat, bits=bits, group=grp, beam=8, rotate=True, use_metal=use_metal)
    elif isinstance(spec, str) and is_tile16_spec(spec):
        bits, grp = parse_tile16_spec(spec)
        rot = is_rotated_tile16_spec(spec)
        bb = any_block_bytes(bits, grp, is_m5=False, is_shvq=False)
        per_exp = n_rows * (k_cols // grp) * bb
        meta = {"bits": bits, "group": grp, "vq": f"{'hq' if rot else 'w'}{bits}a8"}
        step = batch_size
        if rot:
            quant_fn = (lambda mat: quant_f32_to_tile16_hq4a8(mat, grp)) if bits == 4 else (lambda mat: quant_f32_to_tile16_hq8a8(mat, grp))
        else:
            quant_fn = (lambda mat: quant_f32_to_tile16_w4a8(mat, grp)) if bits == 4 else (lambda mat: quant_f32_to_tile16_w8a8(mat, grp))
    else:
        b, g, m5, shvq = spec
        meta = _hq_meta(b, g, m5, shvq)
        bb = any_block_bytes(b, g, is_m5=(meta is None), is_shvq=shvq)
        per_exp = n_rows * (k_cols // g) * bb
        step = batch_size
        def quant_fn(mat):
            qbytes, eff_g = quant_any_blocks(mat, bits=b, group=g, is_m5=m5, is_shvq=shvq)
            assert eff_g == g, f"group mismatch {eff_g} != {g}"
            return qbytes
    slab = np.empty((n_exp, per_exp), dtype=np.uint8)
    for e0 in range(0, n_exp, step):
        e1 = min(n_exp, e0 + step)
        mats = fetch_fn(e0, e1)
        qbytes = quant_fn(torch.cat(mats, dim=0))
        slab[e0:e1] = np.ascontiguousarray(qbytes).reshape(e1 - e0, per_exp)
        del mats, qbytes
    return slab, meta


def _quantize_experts_3d_batched(
    reader: DeepSeekV41ShardReader, src_blk: str, dst_blk: str,
    n_exp: int, moe_inter: int, h: int,
    expert_spec, expert_fmt: str, expert_down_spec, expert_down_fmt: str,
    emit, batch_size: int = 32, use_metal: bool = True,
):
    """Quantize routed experts in small batches into contiguous 3D slabs for ColdExpertStreamer."""
    gu_slab, gu_meta = _pack_expert_slab(
        reader, n_exp, 2 * moe_inter, h, expert_spec, batch_size,
        lambda e0, e1: [
            t for e in range(e0, e1)
            for t in (reader.get(f"{src_blk}ffn.experts.{e}.w1.weight"),
                      reader.get(f"{src_blk}ffn.experts.{e}.w3.weight"))
        ],
        use_metal=use_metal,
    )
    yield emit(
        dst_blk + "mlp.experts.gate_up_proj", gu_slab,
        ("prepacked_hq4", [n_exp, 2 * moe_inter, h], gu_meta),
        shape=[n_exp, 2 * moe_inter, h], fmt=expert_fmt,
    )
    del gu_slab

    dn_slab, dn_meta = _pack_expert_slab(
        reader, n_exp, h, moe_inter, expert_down_spec, batch_size,
        lambda e0, e1: [reader.get(f"{src_blk}ffn.experts.{e}.w2.weight") for e in range(e0, e1)],
        use_metal=use_metal,
    )
    yield emit(
        dst_blk + "mlp.experts.down_proj", dn_slab,
        ("prepacked_hq4", [n_exp, h, moe_inter], dn_meta),
        shape=[n_exp, h, moe_inter], fmt=expert_down_fmt,
    )
    del dn_slab


def _emit_deepseek_moe(
    reader: DeepSeekV41ShardReader, src_blk: str, dst_blk: str,
    n_exp: int, moe_inter: int, h: int, has_vision: bool,
    dense_spec, dense_fmt: str, expert_spec, expert_fmt: str,
    expert_down_spec, expert_down_fmt: str, emit, expert_batch_size: int = 32,
    use_metal: bool = True,
):
    r_w = reader.get(f"{src_blk}ffn.gate.weight")
    yield emit(dst_blk + "mlp.gate.weight", r_w, "bf16" if r_w.dtype.is_floating_point else "f32")
    yield emit(dst_blk + "mlp.gate.e_score_correction_bias", reader.get(f"{src_blk}ffn.gate.bias"), "f32")
    if has_vision and reader.has(f"{src_blk}ffn.gate.bias_vl"):
        yield emit(dst_blk + "mlp.gate.e_score_correction_bias_vl", reader.get(f"{src_blk}ffn.gate.bias_vl"), "f32")
    for dst_k, src_k in (("gate_proj", "w1"), ("up_proj", "w3"), ("down_proj", "w2")):
        yield emit(
            dst_blk + f"mlp.shared_experts.{dst_k}.weight",
            reader.get(f"{src_blk}ffn.shared_experts.{src_k}.weight"),
            dense_spec, fmt=dense_fmt,
        )
    yield from _quantize_experts_3d_batched(
        reader, src_blk, dst_blk, n_exp, moe_inter, h,
        expert_spec, expert_fmt, expert_down_spec, expert_down_fmt,
        emit, batch_size=expert_batch_size, use_metal=use_metal,
    )


def pack_deepseek_v41_dspark(
    reader: DeepSeekV41ShardReader, tc: dict, out_qwp: Path, *,
    source: Path, sha256_source_hex: str, identity: dict,
    assets_dir_val: str, assets_manifest_sha256: str,
    dspark_dense_quant: str = "shvq4_g32",
    dspark_expert_quant: str = "shvq2_g64",
    dspark_expert_down_quant: str = "shvq3_g64",
    dspark_markov_w2_quant: str = "hq8_g32",
    expert_batch_size: int = 32, use_metal: bool = True,
) -> dict:
    """Pack `mtp.0..{L-1}` DeepSeek-V4.1 DSpark blocks into sibling `dspark.qwp`."""
    d_fmt, d_spec = resolve_any_or_tile16_spec(normalize_quant_spec(dspark_dense_quant))
    e_fmt, e_spec = resolve_any_or_tile16_spec(normalize_quant_spec(dspark_expert_quant))
    ed_fmt, ed_spec = resolve_any_or_tile16_spec(normalize_quant_spec(dspark_expert_down_quant))
    mw2_fmt, mw2_spec = resolve_any_or_tile16_spec(normalize_quant_spec(dspark_markov_w2_quant))
    validate_tile16_basis_consistency(d_spec, e_spec, ed_spec, mw2_spec)
    wo_a_spec, wo_a_fmt = _wo_a_spec(d_spec, d_fmt)
    n_mtp = int(tc.get("num_nextn_predict_layers") or tc.get("dspark_num_hidden_layers") or 0)
    if n_mtp <= 0 or not reader.has("mtp.0.main_proj.weight"):
        raise ValueError("missing mtp.0.main_proj.weight for DeepSeek-V4.1 DSpark")
    h = int(tc["hidden_size"])
    streams = int(tc.get("hc_mult", 4))
    n_exp = int(tc.get("dspark_n_routed_experts") or tc["n_routed_experts"])
    moe_inter = int(tc["moe_intermediate_size"])
    expected_shapes: dict[str, list[int]] = {}
    stats: dict[str, int] = {"bf16": 0, "f32": 0}
    emit = _make_emitter(stats, expected_shapes)

    def stream():
        last = n_mtp - 1
        yield emit("dspark.main_proj.weight", reader.get("mtp.0.main_proj.weight"), d_spec, fmt=d_fmt)
        yield emit("dspark.main_norm.weight", reader.get("mtp.0.main_norm.weight"), "bf16")
        yield emit("dspark.norm.weight", reader.get(f"mtp.{last}.norm.weight"), "bf16")
        yield emit("dspark.markov_w1.weight", reader.get(f"mtp.{last}.markov_head.embed.weight"), "bf16")
        yield emit("dspark.markov_w2.weight", reader.get(f"mtp.{last}.markov_head.head.weight"), mw2_spec, fmt=mw2_fmt)
        if reader.has(f"mtp.{last}.confidence_head.proj.weight"):
            yield emit("dspark.confidence_head.weight", reader.get(f"mtp.{last}.confidence_head.proj.weight"), "bf16")
        for i in range(n_mtp):
            print(f"[deepseek_v41] packing dspark layer {i}/{n_mtp - 1}", flush=True)
            sblk, dblk = f"mtp.{i}.", f"dspark.layers.{i}."
            yield emit(dblk + "input_layernorm.weight", reader.get(sblk + "attn_norm.weight"), "bf16")
            yield emit(dblk + "post_attention_layernorm.weight", reader.get(sblk + "ffn_norm.weight"), "bf16")
            aw, ab = _fold_deepseek_mhc(reader, sblk, "attn", streams, h)
            fw, fb = _fold_deepseek_mhc(reader, sblk, "ffn", streams, h)
            yield emit(dblk + "mhc_attn.weight", aw, "f32")
            yield emit(dblk + "mhc_attn.bias", ab, "f32")
            yield emit(dblk + "mhc_ffn.weight", fw, "f32")
            yield emit(dblk + "mhc_ffn.bias", fb, "f32")
            yield emit(dblk + "self_attn.linear_q_down_proj.weight", reader.get(sblk + "attn.wq_a.weight"), d_spec, fmt=d_fmt)
            yield emit(dblk + "self_attn.linear_kv_proj.weight", reader.get(sblk + "attn.wkv.weight"), d_spec, fmt=d_fmt)
            yield emit(dblk + "self_attn.q_norm.weight", reader.get(sblk + "attn.q_norm.weight"), "bf16")
            yield emit(dblk + "self_attn.kv_norm.weight", reader.get(sblk + "attn.kv_norm.weight"), "bf16")
            yield emit(dblk + "self_attn.q_up_gate_proj.weight", reader.get(sblk + "attn.wq_b.weight"), d_spec, fmt=d_fmt)
            yield emit(dblk + "self_attn.wo_a.weight", reader.get(sblk + "attn.wo_a.weight"), wo_a_spec, fmt=wo_a_fmt)
            yield emit(dblk + "self_attn.o_proj.weight", reader.get(sblk + "attn.wo_b.weight"), d_spec, fmt=d_fmt)
            yield emit(dblk + "self_attn.attn_sink", reader.get(sblk + "attn.attn_sink"), "f32")
            yield from _emit_deepseek_moe(
                reader, sblk, dblk, n_exp, moe_inter, h, False,
                d_spec, d_fmt, e_spec, e_fmt, ed_spec, ed_fmt, emit,
                expert_batch_size=expert_batch_size, use_metal=use_metal,
            )

    dspark_geo = f"qwg-dsv41-dspark-v1:{h}|{n_mtp}|{tc.get('dspark_block_size', 5)}|{tc.get('dspark_markov_rank', 256)}|{n_exp}"
    pack_file(stream(), out_qwp, {
        **identity, "source": str(source), "sha256_source": sha256_source_hex,
        "dspark_geometry_hash": hashlib.sha256(dspark_geo.encode()).hexdigest(),
        "quant_recorded": f"dspark_dense_{d_fmt}__expert_{e_fmt}__expdown_{ed_fmt}__markov_{mw2_fmt}",
        "dspark_dense_quant": d_fmt, "dspark_expert_quant": e_fmt,
        "dspark_expert_down_quant": ed_fmt, "dspark_markov_w2_quant": mw2_fmt,
        "assets_dir": assets_dir_val, "assets_manifest_sha256": assets_manifest_sha256,
    })
    audit_pack(out_qwp, expected_shapes=expected_shapes)
    out_qwp.with_name(out_qwp.name + ".sha256").write_text(f"{sha256(out_qwp)}  {out_qwp.name}\n")
    return stats


def build_engram_assets(
    source: Path, files: list[Path], tc: dict, tok_dir: Path, assets_dir: Path,
    manifest: dict, *, ngram_quant: str = "hf_stream", device: str | None = None,
) -> dict | None:
    """Emit `engram_token_map.bin`, `engram_router.json`, and optional `engram_l*.bin` QNGRAM v3."""
    layer_ids = [int(x) for x in (tc.get("engram_layer_ids") or [])]
    if not layer_ids:
        return None
    token_map, comp_vocab = build_compressed_token_map_from_tokenizer(tok_dir)
    expected_cv = int(tc.get("engram_compressed_vocab_size") or comp_vocab)
    if comp_vocab != expected_cv:
        raise ValueError(f"compressed vocab size {comp_vocab} != config {expected_cv}")
    pad_raw = int(tc.get("engram_pad_token_id", 2))
    pad_mapped = token_map[pad_raw]
    tmap_path = assets_dir / "engram_token_map.bin"
    np.asarray(token_map, dtype="<i4").tofile(tmap_path)
    manifest[tmap_path.name] = {"sha256": sha256(tmap_path), "bytes": tmap_path.stat().st_size}

    layout = compute_engram_layout_tables(tc, comp_vocab)
    want_keys: set[str] = set()
    for lid in layer_ids:
        want_keys.add(f"layers.{lid}.engram.embed.weight")
        want_keys.add(f"layers.{lid}.engram.embed.scale")
    meta = _scan_safetensors_tensor_meta(files, want_keys)
    tables: dict[str, dict] = {}
    mode = (ngram_quant or "hf_stream").strip().lower()
    for idx, lid in enumerate(layer_ids):
        wk, sk = f"layers.{lid}.engram.embed.weight", f"layers.{lid}.engram.embed.scale"
        if wk not in meta:
            raise KeyError(f"missing engram table tensor {wk}")
        wm = meta[wk]
        sm = meta.get(sk)
        if mode == "hf_stream":
            tables[str(lid)] = {
                "format": "hf_fp8_e8m0" if wm["dtype"] == "F8_E4M3" else "hf_bf16",
                "source_dir": str(source),
                "weight_file": wm["file"], "weight_key": wk, "weight_off": wm["base_off"],
                "weight_dtype": wm["dtype"], "rows": int(wm["shape"][0]), "head_dim": int(wm["shape"][1]),
                **({
                    "scale_file": sm["file"], "scale_key": sk, "scale_off": sm["base_off"],
                    "scale_dtype": sm["dtype"], "block_size": int(wm["shape"][1]) // int(sm["shape"][1]),
                } if sm is not None else {}),
            }
        else:
            qmode = {"vq4_g32": "vq4", "vq2_g32": "vq2"}.get(mode, mode)
            shard_desc = {
                "file": wm["file"], "key": wk, "shape": wm["shape"],
                "dtype": wm["dtype"], "base_off": wm["base_off"],
                "row_bytes": int(wm["shape"][1]) * (1 if wm["dtype"] == "F8_E4M3" else 2),
                **({"scale_file": sm["file"], "scale_off": sm["base_off"],
                    "scale_row_bytes": int(sm["shape"][1])} if sm is not None else {}),
            }
            bin_name = f"engram_l{lid}.bin"
            bin_path = assets_dir / bin_name
            info = build_ngram_bin([shard_desc], source, bin_path, quant=qmode, device=device)
            audit_ngram_bin(bin_path)
            manifest[bin_name] = {"sha256": sha256(bin_path), "bytes": bin_path.stat().st_size, **info}
            tables[str(lid)] = {"format": "qngram", "file": bin_name, **info}

    router_payload = {
        "version": 1,
        "compressed_vocab_size": comp_vocab,
        "compressed_pad_id": pad_mapped,
        "token_map_file": tmap_path.name,
        "token_map_count": len(token_map),
        **layout,
        "tables": tables,
    }
    router_path = assets_dir / "engram_router.json"
    router_path.write_text(json.dumps(router_payload, indent=1, sort_keys=True) + "\n")
    manifest[router_path.name] = {"sha256": sha256(router_path), "bytes": router_path.stat().st_size}
    return router_payload


def _hardlink_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        shutil.copy2(src, dst)


def quantize_deepseek_v41_dspark_only(
    source: Path, destination: Path, companion_pack: Path, *,
    dspark_dense_quant: str = "shvq4_g32", dspark_expert_quant: str = "shvq2_g64",
    dspark_expert_down_quant: str = "shvq3_g64", dspark_markov_w2_quant: str = "hq8_g32",
    expert_batch_size: int = 32, device: str = "auto", source_id: str | None = None,
) -> dict:
    """Pack standalone `dspark.qwp` into `destination`, hardlinking `model.qwp` from `companion_pack`."""
    if device == "cpu":
        from inkling2_adapter import maybe_force_cpu_quant
        maybe_force_cpu_quant("cpu")
    source = source.resolve(strict=True)
    companion_pack = companion_pack.resolve(strict=True)
    destination = destination.expanduser().absolute()
    if destination.exists():
        raise FileExistsError(f"output already exists: {destination}")
    comp_qwp = companion_pack / "model.qwp"
    if not comp_qwp.is_file():
        raise FileNotFoundError(f"companion model.qwp missing: {comp_qwp}")
    config = json.loads((source / "config.json").read_text())
    tc = config["text_config"] if "text_config" in config else config
    fp8_block_size = validate_source_quant_config(config)
    mt = tc.get("model_type") or config.get("model_type", "deepseek_v41_text")
    geo_str = geo_v2(tc, parent_mt=config.get("model_type"), parent_cfg=config)
    identity = {"model_id": MODEL_ID[mt], "geometry_digest": hashlib.sha256(geo_str.encode()).hexdigest()}
    comp_hdr, _ = read_header(comp_qwp)
    comp_prov = comp_hdr.get("provenance") or {}
    if comp_prov.get("model_id") != identity["model_id"] or comp_prov.get("geometry_digest") != identity["geometry_digest"]:
        raise ValueError("companion pack model_id/geometry_digest mismatch vs source config.json")
    idx_path = source / "model.safetensors.index.json"
    if idx_path.is_file():
        wmap = json.loads(idx_path.read_text())["weight_map"]
        mtp_files = sorted({source / fn for k, fn in wmap.items() if k.startswith("mtp.")})
        reader = DeepSeekV41ShardReader(source, mtp_files, fp8_block_size=fp8_block_size, max_open=4, partial_index_ok=True)
    else:
        files = sorted(source.glob("*.safetensors"))
        reader = DeepSeekV41ShardReader(source, files, fp8_block_size=fp8_block_size, max_open=4)
    assets_val = str(comp_prov.get("assets_dir") or ".")
    assets_sha = str(comp_prov.get("assets_manifest_sha256") or "")
    sha_src = str(comp_prov.get("sha256_source") or "")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as tmp:
            staging = Path(tmp) / destination.name
            staging.mkdir(parents=True, exist_ok=True)
            _hardlink_or_copy(comp_qwp, staging / "model.qwp")
            skip = {"model.qwp", "dspark.qwp", "dspark.qwp.sha256"}
            for item in sorted(companion_pack.iterdir()):
                if item.name.startswith(".") or item.name in skip:
                    continue
                if item.is_file():
                    _hardlink_or_copy(item, staging / item.name)
                elif item.is_dir() and item.name == "assets":
                    shutil.copytree(item, staging / item.name, copy_function=shutil.copy2)
            dspark_stats = pack_deepseek_v41_dspark(
                reader, tc, staging / "dspark.qwp",
                source=Path(source_id) if source_id else source,
                sha256_source_hex=sha_src, identity=identity,
                assets_dir_val=assets_val, assets_manifest_sha256=assets_sha,
                dspark_dense_quant=dspark_dense_quant, dspark_expert_quant=dspark_expert_quant,
                dspark_expert_down_quant=dspark_expert_down_quant, dspark_markov_w2_quant=dspark_markov_w2_quant,
                expert_batch_size=expert_batch_size, use_metal=(device != "cpu"),
            )
            staging.rename(destination)
    finally:
        reader.close()
    return {"out": str(destination), "companion_pack": str(companion_pack), "dspark": dspark_stats}


def quantize_deepseek_v41_model(
    source: Path, destination: Path, *,
    flat_root: bool = True, quant: str = "shvq4_g32", group_size: int | None = None,
    dense_quant: str | None = None, expert_quant: str | None = None,
    expert_down_quant: str | None = None, head_quant: str | None = None,
    embed_quant: str = "bf16", ngram_quant: str = "hf_stream",
    dspark_dense_quant: str = "shvq4_g32", dspark_expert_quant: str = "shvq2_g64",
    dspark_expert_down_quant: str = "shvq3_g64", dspark_markov_w2_quant: str = "hq8_g32",
    skip_vision: bool = False, skip_dspark: bool = False,
    expert_batch_size: int = 32, device: str = "auto", source_id: str | None = None,
) -> dict:
    """Pack a DeepSeek-V4.1-Flash-1214 HF checkpoint into QWP1 + DSpark + Engram."""
    import torch
    if device == "cpu":
        from inkling2_adapter import maybe_force_cpu_quant
        maybe_force_cpu_quant("cpu")
    source = source.resolve(strict=True)
    destination = destination.expanduser().absolute()
    if destination.exists():
        raise FileExistsError(f"output already exists: {destination}")
    config = json.loads((source / "config.json").read_text())
    tc = config["text_config"] if "text_config" in config else config
    fp8_block_size = validate_source_quant_config(config)
    files = sorted(source.glob("*.safetensors"))
    if not files:
        raise ValueError(f"no .safetensors under {source}")

    dense_q = dense_quant or (quant if quant != "hq4_g32_m5" else "shvq4_g32")
    expert_q = expert_quant or "shvq15_g128"
    expert_dn_q = expert_down_quant or expert_q
    head_q = head_quant or "hq8_g32"
    d_fmt, d_spec = resolve_any_or_tile16_spec(normalize_quant_spec(dense_q), default_group=group_size)
    e_fmt, e_spec = resolve_any_or_tile16_spec(normalize_quant_spec(expert_q), default_group=group_size)
    ed_fmt, ed_spec = resolve_any_or_tile16_spec(normalize_quant_spec(expert_dn_q), default_group=group_size)
    h_fmt, h_spec = resolve_any_or_tile16_spec(normalize_quant_spec(head_q), default_group=group_size)
    validate_tile16_basis_consistency(d_spec, e_spec, ed_spec, h_spec)
    wo_a_spec, wo_a_fmt = _wo_a_spec(d_spec, d_fmt)
    emb_fmt, emb_spec = ("bf16", None) if embed_quant == "bf16" else resolve_any_or_tile16_spec(normalize_quant_spec(embed_quant))

    num_layers = int(tc["num_hidden_layers"])
    h = int(tc["hidden_size"])
    streams = int(tc.get("hc_mult", 4))
    n_exp = int(tc["n_routed_experts"])
    moe_inter = int(tc["moe_intermediate_size"])
    ratios = [int(x) for x in tc["compress_ratios"]]
    kv_sources = set(int(x) for x in tc.get("kv_source_layer_ids", []))
    idx_sources = set(int(x) for x in tc.get("index_source_layer_ids", []))
    engram_layers = set(int(x) for x in tc.get("engram_layer_ids", []))
    vc = config.get("vision_config")
    has_vision = bool(vc) and not skip_vision

    reader = DeepSeekV41ShardReader(source, files, fp8_block_size=fp8_block_size, max_open=4)
    mt = tc.get("model_type") or config.get("model_type", "deepseek_v41_text")
    geo_str = geo_v2(tc, parent_mt=config.get("model_type"), parent_cfg=config)
    identity = {"model_id": MODEL_ID[mt], "geometry_digest": hashlib.sha256(geo_str.encode()).hexdigest()}
    h_src = hashlib.sha256()
    for p in files:
        h_src.update(f"{p.name}:{p.stat().st_size}\n".encode())
    sha_src = h_src.hexdigest()
    tok_dir = resolve_tokenizer_dir(source)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as tmp:
        staging = Path(tmp) / destination.name
        staging.mkdir(parents=True, exist_ok=True)
        assets_dir = staging if flat_root else (staging / "assets")
        assets_val = "." if flat_root else "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        manifest: dict[str, dict] = {}
        shutil.copyfile(source / "config.json", assets_dir / "config.json")
        manifest["config.json"] = {"sha256": sha256(assets_dir / "config.json"), "bytes": (assets_dir / "config.json").stat().st_size}
        copy_compat_assets(tok_dir, assets_dir, manifest, sha256)
        if not (assets_dir / "chat_template.jinja").is_file():
            tmpl = synthesize_base_chat_template(tok_dir)
            if tmpl:
                (assets_dir / "chat_template.jinja").write_text(tmpl, encoding="utf-8")
                manifest["chat_template.jinja"] = {"sha256": sha256(assets_dir / "chat_template.jinja"), "bytes": (assets_dir / "chat_template.jinja").stat().st_size}
        engram_info = build_engram_assets(
            source, files, tc, tok_dir, assets_dir, manifest,
            ngram_quant=ngram_quant, device=("cpu" if device == "cpu" else None),
        )
        mpath = assets_dir / "manifest.json"
        mpath.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
        m_sha = sha256(mpath)

        expected_shapes: dict[str, list[int]] = {}
        stats: dict[str, int] = {"bf16": 0, "f32": 0}
        emit = _make_emitter(stats, expected_shapes)

        def stream_main():
            emb_w = reader.get("embed.weight")
            yield emit("model.embed_tokens.weight", emb_w, "bf16" if emb_spec is None else emb_spec, fmt=emb_fmt)
            del emb_w
            for l in range(num_layers):
                print(f"[deepseek_v41] packing layer {l}/{num_layers - 1}", flush=True)
                sblk, dblk = f"layers.{l}.", f"model.layers.{l}."
                yield emit(dblk + "input_layernorm.weight", reader.get(sblk + "attn_norm.weight"), "bf16")
                yield emit(dblk + "post_attention_layernorm.weight", reader.get(sblk + "ffn_norm.weight"), "bf16")
                aw, ab = _fold_deepseek_mhc(reader, sblk, "attn", streams, h)
                fw, fb = _fold_deepseek_mhc(reader, sblk, "ffn", streams, h)
                yield emit(dblk + "mhc_attn.weight", aw, "f32")
                yield emit(dblk + "mhc_attn.bias", ab, "f32")
                yield emit(dblk + "mhc_ffn.weight", fw, "f32")
                yield emit(dblk + "mhc_ffn.bias", fb, "f32")

                in_parts = [reader.get(sblk + "attn.wq_a.weight"), reader.get(sblk + "attn.wkv.weight")]
                if l in kv_sources and ratios[l] > 0:
                    in_parts.append(reader.get(sblk + "attn.compressor.wkv.weight").to(torch.float32))
                    if ratios[l] > 1:
                        in_parts.append(reader.get(sblk + "attn.compressor.wgate.weight").to(torch.float32))
                fused_in = torch.cat([p.to(torch.float32) for p in in_parts], dim=0)
                yield emit(dblk + "self_attn.fused_in_proj.weight", fused_in, d_spec, fmt=d_fmt)
                del in_parts, fused_in

                yield emit(dblk + "self_attn.q_norm.weight", reader.get(sblk + "attn.q_norm.weight"), "bf16")
                yield emit(dblk + "self_attn.kv_norm.weight", reader.get(sblk + "attn.kv_norm.weight"), "bf16")
                if l in kv_sources and ratios[l] > 0:
                    yield emit(dblk + "self_attn.comp_norm.weight", reader.get(sblk + "attn.compressor.norm.weight"), "bf16")
                if l in idx_sources:
                    yield emit(dblk + "self_attn.indexer.wq_b.weight", reader.get(sblk + "attn.indexer.wq_b.weight"), d_spec, fmt=d_fmt)
                    yield emit(dblk + "self_attn.indexer.weights_proj.weight", reader.get(sblk + "attn.indexer.weights_proj.weight"), "bf16")
                    if l in kv_sources:
                        yield emit(dblk + "self_attn.indexer.wk.weight", reader.get(sblk + "attn.indexer.wk.weight"), "bf16")
                        yield emit(dblk + "self_attn.indexer.k_norm.weight", reader.get(sblk + "attn.indexer.k_norm.weight"), "bf16")
                yield emit(dblk + "self_attn.q_up_gate_proj.weight", reader.get(sblk + "attn.wq_b.weight"), d_spec, fmt=d_fmt)
                yield emit(dblk + "self_attn.wo_a.weight", reader.get(sblk + "attn.wo_a.weight"), wo_a_spec, fmt=wo_a_fmt)
                yield emit(dblk + "self_attn.o_proj.weight", reader.get(sblk + "attn.wo_b.weight"), d_spec, fmt=d_fmt)
                yield emit(dblk + "self_attn.attn_sink", reader.get(sblk + "attn.attn_sink"), "f32")

                if l in engram_layers:
                    yield emit(dblk + "engram.wkv.weight", reader.get(sblk + "engram.wkv.weight"), d_spec, fmt=d_fmt)
                    qw = reader.get(sblk + "engram.q_weight").to(torch.float32)
                    kw = reader.get(sblk + "engram.k_weight").to(torch.float32)
                    yield emit(dblk + "engram.qk_weight", (qw * kw).contiguous(), "f32")
                    del qw, kw

                yield from _emit_deepseek_moe(
                    reader, sblk, dblk, n_exp, moe_inter, h, has_vision,
                    d_spec, d_fmt, e_spec, e_fmt, ed_spec, ed_fmt, emit,
                    expert_batch_size=expert_batch_size, use_metal=(device != "cpu"),
                )

            yield emit("model.norm.weight", reader.get("norm.weight"), "bf16")
            yield emit("lm_head.weight", reader.get("head.weight"), h_spec, fmt=h_fmt)

            if has_vision and reader.has("vision.patch_embed.proj.weight"):
                n_v = int(vc["num_hidden_layers"])
                for k in ("vision.patch_embed.proj.weight", "vision.patch_embed.proj.bias",
                          "vision.norm.weight", "aligner.w1.weight", "aligner.w1.bias",
                          "aligner.w2.weight", "aligner.w2.bias"):
                    yield emit(k, reader.get(k), "bf16")
                for k in ("image_start", "image_end", "image_newline"):
                    yield emit(f"vision.{k}", reader.get(k), "bf16")
                for vl in range(n_v):
                    vp = f"vision.blocks.{vl}."
                    for sub in ("norm1.weight", "norm2.weight", "attn.wqkv.weight", "attn.wqkv.bias",
                                "attn.wo.weight", "attn.wo.bias", "mlp.w1.weight", "mlp.w2.weight"):
                        yield emit(vp + sub, reader.get(vp + sub), "bf16")

        q_rec = f"dense_{d_fmt}__expert_{e_fmt}__expdown_{ed_fmt}__head_{h_fmt}"
        out_qwp = staging / "model.qwp"
        pack_file(stream_main(), out_qwp, {
            **identity, "source": source_id or str(source), "sha256_source": sha_src,
            "quant_recorded": q_rec, "dense_quant": d_fmt, "expert_quant": e_fmt,
            "expert_down_quant": ed_fmt, "head_quant": h_fmt, "embed_quant": emb_fmt,
            "assets_dir": assets_val, "assets_manifest_sha256": m_sha,
        })
        audit_pack(out_qwp, expected_shapes=expected_shapes)
        (staging / "model.qwp.sha256").write_text(f"{sha256(out_qwp)}  model.qwp\n")

        dspark_stats = None
        if not skip_dspark and reader.has("mtp.0.main_proj.weight"):
            dspark_stats = pack_deepseek_v41_dspark(
                reader, tc, staging / "dspark.qwp",
                source=source, sha256_source_hex=sha_src, identity=identity,
                assets_dir_val=assets_val, assets_manifest_sha256=m_sha,
                dspark_dense_quant=dspark_dense_quant, dspark_expert_quant=dspark_expert_quant,
                dspark_expert_down_quant=dspark_expert_down_quant, dspark_markov_w2_quant=dspark_markov_w2_quant,
                expert_batch_size=expert_batch_size, use_metal=(device != "cpu"),
            )
        reader.close()
        staging.rename(destination)
    return {"out": str(destination), "stats": stats, "dspark": dspark_stats, "engram": engram_info}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pack DeepSeek-V4.1-Flash-1214 to QWP1 + DSpark + Engram.")
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dense-quant", default="shvq4_g32")
    ap.add_argument("--expert-quant", default="shvq15_g128")
    ap.add_argument("--expert-down-quant", default=None)
    ap.add_argument("--head-quant", default="hq8_g32")
    ap.add_argument("--embed-quant", default="bf16")
    ap.add_argument("--ngram-quant", default="hf_stream", choices=["hf_stream", "vq4", "vq4_g32", "vq2", "vq2_g32", "q8", "q4", "bf16"])
    ap.add_argument("--dspark-dense-quant", default="shvq4_g32")
    ap.add_argument("--dspark-expert-quant", default="shvq2_g64")
    ap.add_argument("--dspark-expert-down-quant", default="shvq3_g64")
    ap.add_argument("--dspark-markov-w2-quant", default="hq8_g32")
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--skip-dspark", action="store_true")
    ap.add_argument("--dspark-only", action="store_true")
    ap.add_argument("--companion-pack", type=Path, default=None)
    ap.add_argument("--expert-batch-size", type=int, default=32)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--source-id", default=None)
    ap.add_argument("--legacy-assets", action="store_true")
    args = ap.parse_args(argv)
    if args.dspark_only:
        if args.companion_pack is None:
            ap.error("--dspark-only requires --companion-pack DIR")
        res = quantize_deepseek_v41_dspark_only(
            args.model, args.out, args.companion_pack,
            dspark_dense_quant=args.dspark_dense_quant, dspark_expert_quant=args.dspark_expert_quant,
            dspark_expert_down_quant=args.dspark_expert_down_quant, dspark_markov_w2_quant=args.dspark_markov_w2_quant,
            expert_batch_size=args.expert_batch_size, device=args.device, source_id=args.source_id,
        )
        print(json.dumps(res, indent=2))
        return 0
    res = quantize_deepseek_v41_model(
        args.model, args.out, flat_root=not args.legacy_assets,
        dense_quant=args.dense_quant, expert_quant=args.expert_quant,
        expert_down_quant=args.expert_down_quant, head_quant=args.head_quant,
        embed_quant=args.embed_quant, ngram_quant=args.ngram_quant,
        dspark_dense_quant=args.dspark_dense_quant, dspark_expert_quant=args.dspark_expert_quant,
        dspark_expert_down_quant=args.dspark_expert_down_quant, dspark_markov_w2_quant=args.dspark_markov_w2_quant,
        skip_vision=args.skip_vision, skip_dspark=args.skip_dspark,
        expert_batch_size=args.expert_batch_size, device=args.device, source_id=args.source_id,
    )
    print(json.dumps({"out": res["out"], "stats": res["stats"], "dspark": res["dspark"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
