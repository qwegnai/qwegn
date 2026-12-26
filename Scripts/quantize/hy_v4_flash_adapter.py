"""Hy4.1-flash (hy_v4_flash) out-of-core QWP1 + QNGRAM v3 packer (pure .standard basis).

Losslessly swizzles compressed-tensors INT4 experts (`q_u4 = q_signed + 8`, `offset = -8.0`)
into `Tile16_W4A8_G128`, converts FP8 [128,128] / BF16 dense trunk projections to
`Tile16_W8A8_G128`, keeps `kv_b_proj` in `.nativeAffine` `AQ8_G128` (`vq="aq"`),
folds Sinkhorn-free iHC / `hc_head`, de-interleaves `q_b_proj` to planar `[nope; rope]`,
and emits self-contained flat-root `QNGRAM v3` Engram tables.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

from ernie55_adapter import ShardReader, _make_emitter
from hq_blocks import dequant_with_scale_inv, quant_hq_blocks
from pack import pack_file, sha256, synthesize_base_chat_template
from pack_ngram import audit_ngram_bin, build_ngram_bin, copy_compat_assets, resolve_tokenizer_dir
from verify import audit_pack
from w4a8_tile16 import (
    quant_f32_to_tile16_w4a8,
    quant_f32_to_tile16_w8a8,
    swizzle_q4_to_tile16_w4a8,
    tile16_eligible,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "oracle"))
from emit_pack_identity import MODEL_ID, geo_v2  # noqa: E402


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


def dequant_fp8_block128(w, scale):
    """Dequantize compressed-tensors F8_E4M3 [128,128] block + BF16 scale to float32."""
    return dequant_with_scale_inv(w, scale, fp8_block_size=128)


def unpack_ct_int4_to_u8(packed) -> np.ndarray:
    """Unpack compressed-tensors int32 (8 little-endian 4-bit nibbles/word) to uint8 [..., N, K]."""
    arr = packed.detach().cpu().numpy() if hasattr(packed, "detach") else np.asarray(packed)
    u32 = np.ascontiguousarray(arr, dtype=np.int32).view(np.uint32)
    shifts = np.arange(8, dtype=np.uint32) * np.uint32(4)
    unpacked = ((u32[..., None] >> shifts) & np.uint32(0x0F)).astype(np.uint8)
    return np.ascontiguousarray(unpacked.reshape(*u32.shape[:-1], u32.shape[-1] * 8))


def swizzle_ct_int4_to_tile16_w4a8(packed, weight_scale, group_size: int = 128) -> np.ndarray:
    """Losslessly swizzle compressed-tensors INT4 (`q_u4 = q_signed + 8`) into Tile16_W4A8_G{G}."""
    q_u8 = unpack_ct_int4_to_u8(packed)
    if hasattr(weight_scale, "detach"):
        import torch
        sc_f16 = weight_scale.detach().to(torch.float32).cpu().numpy().astype(np.float16)
    else:
        sc_f16 = np.asarray(weight_scale, dtype=np.float32).astype(np.float16)
    if not np.all(np.isfinite(sc_f16)):
        raise ValueError("compressed-tensors INT4 scale overflows float16")
    off_f16 = np.full(sc_f16.shape, -8.0, dtype=np.float16)
    return swizzle_q4_to_tile16_w4a8(q_u8, sc_f16, off_f16, group_size=group_size)


def deinterleave_q_b_proj(w, q_heads: int, nope_dim: int, rope_dim: int):
    """Reorder q_b_proj from per-head [H, nope+rope, rank] to planar [H*nope; H*rope, rank]."""
    import torch
    if not isinstance(w, torch.Tensor):
        w = torch.as_tensor(w)
    rank = int(w.shape[1])
    expected_rows = q_heads * (nope_dim + rope_dim)
    if int(w.shape[0]) != expected_rows:
        raise ValueError(f"q_b_proj rows {int(w.shape[0])} != {q_heads}*({nope_dim}+{rope_dim})")
    v = w.reshape(q_heads, nope_dim + rope_dim, rank)
    return torch.cat([
        v[:, :nope_dim, :].reshape(q_heads * nope_dim, rank),
        v[:, nope_dim:, :].reshape(q_heads * rope_dim, rank),
    ], dim=0).contiguous()


class HyV4FlashShardReader(ShardReader):
    """ShardReader supporting compressed-tensors F8_E4M3 `.weight_scale` and raw tensors."""

    def get_raw(self, name: str):
        return self._handle(self.tensor_to_file[name]).get_tensor(name)

    def get(self, name: str):
        t = self._handle(self.tensor_to_file[name]).get_tensor(name)
        if (sinv := f"{name}_scale_inv") in self.tensor_to_file:
            return dequant_with_scale_inv(
                t, self._handle(self.tensor_to_file[sinv]).get_tensor(sinv),
                fp8_block_size=self.fp8_block_size,
            )
        if name.endswith(".weight"):
            sc_name = name[:-6] + "weight_scale"
            if sc_name in self.tensor_to_file:
                return dequant_fp8_block128(
                    t, self._handle(self.tensor_to_file[sc_name]).get_tensor(sc_name)
                )
        return t


def _scan_safetensors_meta(files: list[Path], names: set[str]) -> dict[str, dict]:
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


def _emit_linear(emit, name: str, w, group: int = 128, allow_w8a8: bool = True):
    shape = list(w.shape)
    if allow_w8a8 and tile16_eligible(shape, group):
        payload = quant_f32_to_tile16_w8a8(w, group_size=group)
        meta = {"bits": 8, "group": group, "vq": "w8a8"}
        return emit(name, payload, ("prepacked_hq4", shape, meta), shape=shape, fmt=f"w8a8_g{group}")
    return emit(name, w, "bf16", shape=shape, fmt="bf16")


def _emit_kv_b_aq(emit, name: str, w, kv_b_quant: str = "aq8_g128"):
    import torch
    if not isinstance(w, torch.Tensor):
        w = torch.as_tensor(w)
    shape = list(w.shape)
    bits, grp = 8, 128
    q = kv_b_quant.strip().lower()
    if q.startswith("aq") and "_g" in q:
        b_s, g_s = q[2:].split("_g", 1)
        bits, grp = int(b_s), int(g_s)
    elif q == "bf16":
        return emit(name, w, "bf16", shape=shape, fmt="bf16")
    else:
        raise ValueError(f"unsupported --kv-b-quant {kv_b_quant!r}; expected aq{{4,8}}_g{{32,64,128}} or bf16")
    payload, eff_g = quant_hq_blocks(w.to(torch.float32), bits=bits, group=grp, is_m5=False, rotate=False)
    meta = {"bits": bits, "group": eff_g, "vq": "aq"}
    return emit(name, payload, ("prepacked_hq4", shape, meta), shape=shape, fmt=f"aq{bits}_g{eff_g}")


def _fold_ihc(reader: HyV4FlashShardReader, blk: str, kind: str, streams: int, h: int):
    import torch
    rows, width = 2 * streams, streams * h
    canon = f"{blk}mhc_{kind}."
    if reader.has(canon + "weight"):
        return (
            reader.get(canon + "weight").to(torch.float32).reshape(rows, width).contiguous(),
            reader.get(canon + "bias").to(torch.float32).reshape(rows).contiguous(),
        )
    raw_sub = "hc_attn_layer.hc_pre." if kind == "attn" else "hc_mlp_layer.hc_pre."
    fn_key = reader.first_present(f"{blk}hc_{kind}_fn", f"{blk}{raw_sub}hc_fn")
    fn = reader.get(fn_key).to(torch.float32).reshape(rows, width).clone()
    sc_name = f"{blk}hc_{kind}_scale" if reader.has(f"{blk}hc_{kind}_scale") else f"{blk}{raw_sub}hc_scale"
    if reader.has(sc_name):
        sc = reader.get(sc_name).to(torch.float32).reshape(-1)
        fn[0:streams] *= sc[0]
        fn[streams:2 * streams] *= sc[1 if sc.numel() > 1 else 0]
    bs_key = reader.first_present(f"{blk}hc_{kind}_base", f"{blk}{raw_sub}hc_base")
    bs = reader.get(bs_key).to(torch.float32).reshape(rows).contiguous()
    return fn.contiguous(), bs


def _fold_hc_head(reader: HyV4FlashShardReader, streams: int, h: int):
    import torch
    width = streams * h
    if reader.has("model.hc_head.weight"):
        return (
            reader.get("model.hc_head.weight").to(torch.float32).reshape(streams, width).contiguous(),
            reader.get("model.hc_head.bias").to(torch.float32).reshape(streams).contiguous(),
        )
    fn_key = reader.first_present("model.hc_head.hc_head_fn", "hc_head.hc_head_fn")
    fn_raw = reader.get(fn_key).to(torch.float32)
    fn = fn_raw.reshape(width, streams).T.contiguous() if list(fn_raw.shape) == [width, streams] else fn_raw.reshape(streams, width).clone()
    sc_key = "model.hc_head.hc_head_scale" if reader.has("model.hc_head.hc_head_scale") else "hc_head.hc_head_scale"
    if reader.has(sc_key):
        sc = reader.get(sc_key).to(torch.float32).reshape(-1)
        if sc.numel() == streams:
            fn *= sc.unsqueeze(1)
        else:
            fn *= sc[0]
    bs_key = reader.first_present("model.hc_head.hc_head_base", "hc_head.hc_head_base")
    bs = reader.get(bs_key).to(torch.float32).reshape(streams).contiguous()
    return fn.contiguous(), bs


def _build_hyv4_engram_assets(
    reader: HyV4FlashShardReader, source: Path, files: list[Path], tc: dict,
    assets_dir: Path, manifest: dict, *, ngram_quant: str = "vq4_g32", device: str | None = None,
) -> dict | None:
    raw_lids = [int(x) for x in (tc.get("engram_layer_ids") or [])]
    if not raw_lids:
        return None
    # Hy4.1 config stores 1-based layer IDs (`[2, 12, 22, 32]`); Qwegn runtime uses 0-based.
    lids_1b = raw_lids
    lids_0b = [x - 1 for x in raw_lids]
    max_ngram = int(tc.get("engram_max_ngram_size", 3))
    n_heads = int(tc.get("engram_n_head_per_ngram", 8))
    embed_per_ng = int(tc.get("engram_n_embed_per_ngram", 768))
    head_dim = embed_per_ng // n_heads
    pad_raw = int(tc.get("engram_pad_id", 0))
    seed = int(tc.get("engram_seed", 0))
    first_lid0 = lids_0b[0]

    lut_key = f"model.layers.{first_lid0}.engram_layer.lookup_table"
    if reader.has(lut_key):
        tmap = reader.get_raw(lut_key).detach().cpu().numpy().astype("<i4")
    else:
        from deepseek_v41_adapter import build_compressed_token_map_from_tokenizer
        tok_dir = resolve_tokenizer_dir(source)
        tmap_list, _ = build_compressed_token_map_from_tokenizer(tok_dir)
        tmap = np.asarray(tmap_list, dtype="<i4")

    comp_vocab = int(tmap.max()) + 1
    comp_pad = int(tmap[pad_raw]) if 0 <= pad_raw < len(tmap) else 0
    tmap_path = assets_dir / "engram_token_map.bin"
    tmap.tofile(tmap_path)
    manifest[tmap_path.name] = {"sha256": sha256(tmap_path), "bytes": tmap_path.stat().st_size}

    cfg_hvs = tc.get("engram_layer_head_vocab_sizes") or {}
    vocab_base_raw = tc.get("engram_vocab_size", 10312000)
    vocab_base = int(vocab_base_raw[0]) if isinstance(vocab_base_raw, list) else int(vocab_base_raw)
    seen: set[int] = set()
    primes_all, offsets_all, multipliers_all, num_embeddings = [], [], [], []
    max_long = np.iinfo(np.int64).max
    mult_bound = max(1, (max_long // max(1, comp_vocab)) // 2)

    want_keys: set[str] = set()
    for lid0 in lids_0b:
        want_keys.add(f"model.layers.{lid0}.engram_layer.multi_head_embedding.embedding.weight")
        want_keys.add(f"model.layers.{lid0}.engram_layer.embedding.weight")
    meta = _scan_safetensors_meta(files, want_keys)

    tables: dict[str, dict] = {}
    qmode = {"vq4_g32": "vq4", "vq2_g32": "vq2"}.get(ngram_quant.lower(), ngram_quant.lower())

    for lid0, lid1 in zip(lids_0b, lids_1b):
        if str(lid1) in cfg_hvs:
            per_ng = [[int(x) for x in ng] for ng in cfg_hvs[str(lid1)]]
        else:
            per_ng = []
            for _ in range(max_ngram - 1):
                cur = vocab_base - 1
                row = []
                for _ in range(n_heads):
                    cur = _find_next_prime(cur, seen)
                    seen.add(cur)
                    row.append(cur)
                per_ng.append(row)
        flat = [p for ng in per_ng for p in ng]
        acc = 0
        offs = []
        for sz in flat:
            offs.append(acc)
            acc += sz
        primes_all.append(per_ng)
        offsets_all.append(offs)
        num_embeddings.append(acc)
        rng = np.random.default_rng(seed + 10007 * lid1)
        vals = rng.integers(low=0, high=mult_bound, size=(max_ngram,), dtype=np.int64)
        multipliers_all.append([int(v * 2 + 1) for v in vals])

        ek1 = f"model.layers.{lid0}.engram_layer.multi_head_embedding.embedding.weight"
        ek2 = f"model.layers.{lid0}.engram_layer.embedding.weight"
        wm = meta.get(ek1) or meta.get(ek2)
        if wm is None:
            raise KeyError(f"missing engram embedding table for layer {lid0}")
        rb = int(wm["shape"][1]) * (1 if wm["dtype"] == "F8_E4M3" else 2)
        shard_desc = {
            "file": wm["file"], "key": wm["key"], "shape": wm["shape"],
            "dtype": wm["dtype"], "base_off": wm["base_off"], "row_bytes": rb,
        }
        bin_name = f"engram_l{lid0}.bin"
        bin_path = assets_dir / bin_name
        info = build_ngram_bin([shard_desc], source, bin_path, quant=qmode, device=device)
        audit_ngram_bin(bin_path)
        manifest[bin_name] = {"sha256": sha256(bin_path), "bytes": bin_path.stat().st_size, **info}
        tables[str(lid0)] = {"format": "qngram", "file": bin_name, **info}

    router_payload = {
        "version": 1,
        "variant": "hy_v4_flash",
        "engram_seed": seed,
        "compressed_vocab_size": comp_vocab,
        "compressed_pad_id": comp_pad,
        "token_map_file": tmap_path.name,
        "token_map_count": int(len(tmap)),
        "layer_ids": lids_0b,
        "num_embeddings": num_embeddings,
        "max_ngram_size": max_ngram,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "primes": primes_all,
        "offsets": offsets_all,
        "multipliers": multipliers_all,
        "tables": tables,
    }
    router_path = assets_dir / "engram_router.json"
    router_path.write_text(json.dumps(router_payload, indent=1, sort_keys=True) + "\n")
    manifest[router_path.name] = {"sha256": sha256(router_path), "bytes": router_path.stat().st_size}
    return router_payload


def _emit_engram_layer(reader: HyV4FlashShardReader, blk: str, streams: int, n_hash: int, emit, group: int):
    import torch
    ep = f"{blk}engram_layer."
    for c in range(streams):
        yield _emit_linear(emit, f"{ep}key_projs.{c}.weight", reader.get(f"{ep}key_projs.{c}.weight"), group)
        yield emit(f"{ep}key_projs.{c}.bias", reader.get(f"{ep}key_projs.{c}.bias").to(torch.float32), "f32")
    yield _emit_linear(emit, f"{ep}value_proj.weight", reader.get(f"{ep}value_proj.weight"), group)
    yield emit(f"{ep}value_proj.bias", reader.get(f"{ep}value_proj.bias").to(torch.float32), "f32")
    for col in range(n_hash):
        yield emit(f"{ep}lookup_per_head_norms.{col}.weight",
                   reader.get(f"{ep}lookup_per_head_norms.{col}.weight").to(torch.float32), "f32")
    for c in range(streams):
        yield emit(f"{ep}norm_key.{c}.weight", reader.get(f"{ep}norm_key.{c}.weight").to(torch.float32), "f32")
        yield emit(f"{ep}norm_query.{c}.weight", reader.get(f"{ep}norm_query.{c}.weight").to(torch.float32), "f32")
    yield emit(f"{ep}unified_pre_gamma", reader.get(f"{ep}unified_pre_gamma").to(torch.float32), "f32")
    if reader.has(f"{ep}unified_per_hc_scales.0"):
        for c in range(streams):
            yield emit(f"{ep}unified_per_hc_scales.{c}",
                       reader.get(f"{ep}unified_per_hc_scales.{c}").to(torch.float32), "f32")
    else:
        hc_sc = reader.get(f"{ep}unified_per_hc_scales").to(torch.float32)
        for c in range(streams):
            yield emit(f"{ep}unified_per_hc_scales.{c}", hc_sc[c].contiguous(), "f32")


def _emit_moe_layer(reader: HyV4FlashShardReader, blk: str, emit, group: int = 128):
    import torch
    yield emit(f"{blk}mlp.gate.weight", reader.get(f"{blk}mlp.gate.weight").to(torch.float32), "f32")
    yield emit(f"{blk}mlp.gate.e_score_correction_bias",
               reader.get(f"{blk}mlp.gate.e_score_correction_bias").to(torch.float32), "f32")
    pre_k = reader.first_present(f"{blk}mlp.routed_expert_down_proj.weight", f"{blk}mlp.pre_expert_proj.weight")
    post_k = reader.first_present(f"{blk}mlp.routed_expert_up_proj.weight", f"{blk}mlp.post_expert_proj.weight")
    yield _emit_linear(emit, f"{blk}mlp.routed_expert_down_proj.weight", reader.get(pre_k), group)
    yield _emit_linear(emit, f"{blk}mlp.routed_expert_up_proj.weight", reader.get(post_k), group)
    for k in ("gate_proj", "up_proj", "down_proj"):
        yield _emit_linear(emit, f"{blk}mlp.shared_experts.{k}.weight", reader.get(f"{blk}mlp.shared_experts.{k}.weight"), group)

    if reader.has(f"{blk}mlp.experts.gate_up_proj_packed"):
        gu_p = reader.get_raw(f"{blk}mlp.experts.gate_up_proj_packed")
        gu_s = reader.get_raw(f"{blk}mlp.experts.gate_up_proj_scale")
        gu_shape = [int(gu_p.shape[0]), int(gu_p.shape[1]), int(gu_p.shape[2]) * 8]
        gu_blob = swizzle_ct_int4_to_tile16_w4a8(gu_p, gu_s, group_size=group)
        dn_p = reader.get_raw(f"{blk}mlp.experts.down_proj_packed")
        dn_s = reader.get_raw(f"{blk}mlp.experts.down_proj_scale")
        dn_shape = [int(dn_p.shape[0]), int(dn_p.shape[1]), int(dn_p.shape[2]) * 8]
        dn_blob = swizzle_ct_int4_to_tile16_w4a8(dn_p, dn_s, group_size=group)
    else:
        gu_raw = reader.get(f"{blk}mlp.experts.gate_up_proj")
        dn_raw = reader.get(f"{blk}mlp.experts.down_proj")
        gu_shape, dn_shape = list(gu_raw.shape), list(dn_raw.shape)
        gu_blob = quant_f32_to_tile16_w4a8(gu_raw, group_size=group)
        dn_blob = quant_f32_to_tile16_w4a8(dn_raw, group_size=group)
    meta = {"bits": 4, "group": group, "vq": "w4a8"}
    yield emit(f"{blk}mlp.experts.gate_up_proj", gu_blob, ("prepacked_hq4", gu_shape, meta), shape=gu_shape, fmt=f"w4a8_g{group}")
    yield emit(f"{blk}mlp.experts.down_proj", dn_blob, ("prepacked_hq4", dn_shape, meta), shape=dn_shape, fmt=f"w4a8_g{group}")


def _emit_layer_attention(
    reader: HyV4FlashShardReader, blk: str, q_heads: int, nope: int, rope: int,
    kv_b_quant: str, emit, group: int,
):
    import torch
    yield _emit_linear(emit, f"{blk}self_attn.q_a_proj.weight", reader.get(f"{blk}self_attn.q_a_proj.weight"), group)
    yield emit(f"{blk}self_attn.q_a_layernorm.weight", reader.get(f"{blk}self_attn.q_a_layernorm.weight"), "bf16")
    qb = deinterleave_q_b_proj(reader.get(f"{blk}self_attn.q_b_proj.weight"), q_heads, nope, rope)
    yield _emit_linear(emit, f"{blk}self_attn.q_b_proj.weight", qb, group)
    yield _emit_linear(emit, f"{blk}self_attn.kv_a_proj_with_mqa.weight", reader.get(f"{blk}self_attn.kv_a_proj_with_mqa.weight"), group)
    yield emit(f"{blk}self_attn.kv_a_layernorm.weight", reader.get(f"{blk}self_attn.kv_a_layernorm.weight"), "bf16")
    yield _emit_kv_b_aq(emit, f"{blk}self_attn.kv_b_proj.weight", reader.get(f"{blk}self_attn.kv_b_proj.weight"), kv_b_quant)
    yield _emit_linear(emit, f"{blk}self_attn.o_proj.weight", reader.get(f"{blk}self_attn.o_proj.weight"), group)
    yield _emit_linear(emit, f"{blk}self_attn.linear_gate.weight", reader.get(f"{blk}self_attn.linear_gate.weight"), group)
    yield emit(f"{blk}self_attn.learnable_sink_param", reader.get(f"{blk}self_attn.learnable_sink_param").to(torch.float32), "f32")
    cp = f"{blk}self_attn.compressed_indexer."
    if reader.has(f"{cp}query_projection.weight"):
        yield _emit_linear(emit, f"{blk}self_attn.indexer.wq_b.weight", reader.get(f"{cp}query_projection.weight"), group)
        yield _emit_linear(emit, f"{blk}self_attn.indexer.wk.weight", reader.get(f"{cp}token_key_projection.weight"), group)
        yield emit(f"{blk}self_attn.indexer.k_norm.weight", reader.get(f"{cp}token_key_norm.weight"), "bf16")
        yield emit(f"{blk}self_attn.indexer.weights_proj.weight", reader.get(f"{cp}head_weight_projection.weight"), "bf16")
        yield emit(f"{cp}value_proj.weight", reader.get(f"{cp}key_value_projection.weight").to(torch.float32), "f32")
        yield emit(f"{cp}gate_proj.weight", reader.get(f"{cp}key_gate_projection.weight").to(torch.float32), "f32")
        yield emit(f"{cp}position_bias", reader.get(f"{cp}intra_group_ape").to(torch.float32), "f32")
        yield emit(f"{cp}norm.weight", reader.get(f"{cp}key_norm.weight").to(torch.float32), "f32")


def quantize_hy_v4_flash_model(
    source: Path, destination: Path, *,
    flat_root: bool = True, kv_b_quant: str = "aq8_g128",
    ngram_quant: str = "vq4_g32", head_quant: str = "w8a8_g128",
    skip_vision: bool = False, skip_dfly: bool = False,
    group_size: int = 128, source_id: str | None = None,
    device: str = "auto",
) -> dict:
    """Pack a tencent/Hy4.1-flash-INT4 (or synthetic HF) checkpoint to QWP1 + QNGRAM v3."""
    import torch
    source = source.resolve(strict=True)
    destination = destination.expanduser().absolute()
    if destination.exists():
        raise FileExistsError(f"output already exists: {destination}")
    config = json.loads((source / "config.json").read_text())
    tc = config["text_config"] if "text_config" in config else config
    files = sorted(source.glob("*.safetensors"))
    if not files:
        raise ValueError(f"no .safetensors under {source}")

    num_layers = int(tc["num_hidden_layers"])
    h = int(tc["hidden_size"])
    streams = int(tc.get("hc_mult", 4))
    nope = int(tc["qk_nope_head_dim"])
    rope = int(tc["qk_rope_head_dim"])
    dsa_qh = int(tc["num_attention_heads"])
    swa_qh = int(tc.get("swa_num_attention_heads", dsa_qh))
    ltypes = list(tc.get("layer_types") or [])
    mtypes = list(tc.get("mlp_layer_types") or [])
    engram_lids0 = set(int(x) - 1 for x in (tc.get("engram_layer_ids") or []))
    n_hash = (int(tc.get("engram_max_ngram_size", 3)) - 1) * int(tc.get("engram_n_head_per_ngram", 8))

    reader = HyV4FlashShardReader(source, files, fp8_block_size=128, max_open=4)
    mt = tc.get("model_type") or config.get("model_type", "hy_v4_flash")
    geo_str = geo_v2(tc, parent_mt=config.get("model_type"), parent_cfg=config)
    identity = {"model_id": MODEL_ID[mt], "geometry_digest": hashlib.sha256(geo_str.encode()).hexdigest()}
    h_src = hashlib.sha256()
    for p in files:
        h_src.update(f"{p.name}:{p.stat().st_size}\n".encode())
    sha_src = h_src.hexdigest()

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
        for opt_name in ("generation_config.json", "preprocessor_config.json", "special_tokens_map.json"):
            opt_src = source / opt_name
            if opt_src.is_file():
                opt_dst = assets_dir / opt_name
                shutil.copyfile(opt_src, opt_dst)
                manifest[opt_name] = {"sha256": sha256(opt_dst), "bytes": opt_dst.stat().st_size}
        if (source / "tokenizer.json").is_file() or (source / "tokenizer_config.json").is_file():
            tok_dir = resolve_tokenizer_dir(source)
            copy_compat_assets(tok_dir, assets_dir, manifest, sha256)
            if not (assets_dir / "chat_template.jinja").is_file():
                tmpl = synthesize_base_chat_template(tok_dir)
                if tmpl:
                    (assets_dir / "chat_template.jinja").write_text(tmpl, encoding="utf-8")
                    manifest["chat_template.jinja"] = {"sha256": sha256(assets_dir / "chat_template.jinja"), "bytes": (assets_dir / "chat_template.jinja").stat().st_size}
        engram_info = _build_hyv4_engram_assets(
            reader, source, files, tc, assets_dir, manifest,
            ngram_quant=ngram_quant, device=("cpu" if device == "cpu" else None),
        )
        mpath = assets_dir / "manifest.json"
        mpath.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
        m_sha = sha256(mpath)

        expected_shapes: dict[str, list[int]] = {}
        stats: dict[str, int] = {}
        emit = _make_emitter(stats, expected_shapes)

        def stream_main():
            yield emit("model.embed_tokens.weight", reader.get("model.embed_tokens.weight"), "bf16")
            for l in range(num_layers):
                blk = f"model.layers.{l}."
                is_swa = l < len(ltypes) and ltypes[l] == "sliding_attention"
                is_moe = (l < len(mtypes) and mtypes[l] == "sparse") or reader.has(f"{blk}mlp.gate.weight")
                qh = swa_qh if is_swa else dsa_qh
                yield emit(f"{blk}input_layernorm.weight", reader.get(f"{blk}input_layernorm.weight"), "bf16")
                yield emit(f"{blk}post_attention_layernorm.weight", reader.get(f"{blk}post_attention_layernorm.weight"), "bf16")
                yield emit(f"{blk}self_attn.post_proj_norm.weight", reader.get(f"{blk}self_attn.post_proj_norm.weight"), "bf16")
                aw, ab = _fold_ihc(reader, blk, "attn", streams, h)
                fw, fb = _fold_ihc(reader, blk, "ffn", streams, h)
                yield emit(f"{blk}mhc_attn.weight", aw, "f32")
                yield emit(f"{blk}mhc_attn.bias", ab, "f32")
                yield emit(f"{blk}mhc_ffn.weight", fw, "f32")
                yield emit(f"{blk}mhc_ffn.bias", fb, "f32")
                yield from _emit_layer_attention(reader, blk, qh, nope, rope, kv_b_quant, emit, group_size)
                if is_moe:
                    yield emit(f"{blk}mlp.combine_output_norm.weight", reader.get(f"{blk}mlp.combine_output_norm.weight"), "bf16")
                    yield from _emit_moe_layer(reader, blk, emit, group_size)
                else:
                    yield emit(f"{blk}mlp.post_fc2_norm.weight", reader.get(f"{blk}mlp.post_fc2_norm.weight"), "bf16")
                    for k in ("gate_proj", "up_proj", "down_proj"):
                        yield _emit_linear(emit, f"{blk}mlp.{k}.weight", reader.get(f"{blk}mlp.{k}.weight"), group_size)
                if l in engram_lids0 and reader.has(f"{blk}engram_layer.value_proj.weight"):
                    yield from _emit_engram_layer(reader, blk, streams, n_hash, emit, group_size)

            hchw, hchb = _fold_hc_head(reader, streams, h)
            yield emit("model.hc_head.weight", hchw, "f32")
            yield emit("model.hc_head.bias", hchb, "f32")
            yield emit("model.norm.weight", reader.get("model.norm.weight"), "bf16")
            yield _emit_linear(emit, "lm_head.weight", reader.get("lm_head.weight"), group_size, allow_w8a8=(head_quant.lower() != "bf16"))
            if not skip_vision:
                for vk in sorted(k for k in reader.tensor_to_file if k.startswith("vit.")):
                    yield emit(vk, reader.get(vk), "bf16")

        out_qwp = staging / "model.qwp"
        pack_file(stream_main(), out_qwp, {
            **identity,
            "source": source_id or str(source),
            "sha256_source": sha_src,
            "quant_recorded": f"dense_w8a8_g{group_size}__expert_w4a8_g{group_size}__kvb_{kv_b_quant}__head_{head_quant}",
            "dense_quant": f"w8a8_g{group_size}",
            "expert_quant": f"w4a8_g{group_size}",
            "expert_down_quant": f"w4a8_g{group_size}",
            "head_quant": head_quant,
            "embed_quant": "bf16",
            "assets_dir": assets_val,
            "assets_manifest_sha256": m_sha,
        })
        audit_pack(out_qwp, expected_shapes=expected_shapes)
        (staging / "model.qwp.sha256").write_text(f"{sha256(out_qwp)}  model.qwp\n")
        dfly_info = None
        if not skip_dfly and int(config.get("dfly_num_hidden_layers") or tc.get("dfly_num_hidden_layers", 0)) > 0:
            from hy_v4_flash_dfly import pack_dfly_qwp
            dfly_info = pack_dfly_qwp(
                reader, source, files, config, staging / "dfly.qwp",
                kv_b_quant=kv_b_quant, group_size=group_size, source_id=source_id,
                helpers={
                    "emit_linear": _emit_linear,
                    "emit_kv_b_aq": _emit_kv_b_aq,
                    "deinterleave_q_b_proj": deinterleave_q_b_proj,
                    "swizzle_ct_int4_to_tile16_w4a8": swizzle_ct_int4_to_tile16_w4a8,
                },
            )
        reader.close()
        staging.rename(destination)
    return {"out": str(destination), "stats": stats, "engram": engram_info, "dfly": dfly_info}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pack tencent/Hy4.1-flash-INT4 to pure .standard QWP1 + QNGRAM v3.")
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--kv-b-quant", default="aq8_g128")
    ap.add_argument("--ngram-quant", default="vq4_g32", choices=["vq4_g32", "vq2_g32", "vq4", "vq2", "q8", "q4", "bf16"])
    ap.add_argument("--head-quant", default="w8a8_g128", choices=["w8a8_g128", "bf16"])
    ap.add_argument("--lc-out-quant", default="aq8_g32")
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--skip-dfly", action="store_true")
    ap.add_argument("--dfly-only", action="store_true")
    ap.add_argument("--companion-pack", type=Path, default=None)
    ap.add_argument("--source-id", default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--legacy-assets", action="store_true")
    args = ap.parse_args(argv)
    if args.dfly_only:
        from hy_v4_flash_dfly import pack_dfly_qwp
        src = args.model.resolve(strict=True)
        cfg = json.loads((src / "config.json").read_text())
        files = sorted(src.glob("*.safetensors"))
        reader = HyV4FlashShardReader(src, files, fp8_block_size=128, max_open=4)
        out_dir = (args.companion_pack or args.out).expanduser().resolve()
        res = pack_dfly_qwp(
            reader, src, files, cfg, out_dir / "dfly.qwp",
            kv_b_quant=args.kv_b_quant, lc_out_quant=args.lc_out_quant,
            group_size=args.group_size, source_id=args.source_id,
            helpers={
                "emit_linear": _emit_linear,
                "emit_kv_b_aq": _emit_kv_b_aq,
                "deinterleave_q_b_proj": deinterleave_q_b_proj,
                "swizzle_ct_int4_to_tile16_w4a8": swizzle_ct_int4_to_tile16_w4a8,
            },
        )
        reader.close()
        print(json.dumps(res, indent=2))
        return 0
    res = quantize_hy_v4_flash_model(
        args.model, args.out, flat_root=not args.legacy_assets,
        kv_b_quant=args.kv_b_quant, ngram_quant=args.ngram_quant,
        head_quant=args.head_quant, skip_vision=args.skip_vision,
        skip_dfly=args.skip_dfly, group_size=args.group_size,
        source_id=args.source_id, device=args.device,
    )
    print(json.dumps({"out": res["out"], "stats": res["stats"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
