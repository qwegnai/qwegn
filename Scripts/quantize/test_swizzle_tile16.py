"""Unit tests for offline lossless rotated Tile16 swizzler (swizzle_tile16.py)."""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

QUANT_DIR = Path(__file__).resolve().parent
if str(QUANT_DIR) not in sys.path:
    sys.path.insert(0, str(QUANT_DIR))

from audit_release import audit_release
from hq_blocks import dequant_hq_blocks, hq_block_bytes, quant_hq_blocks
from pack import HEAD_DIM, NGRAM_BIN_NAME, NGRAM_ROW_BYTES, PLE_LOCATION_NAME, pack_file, sha256
from swizzle_tile16 import swizzle_tile16_pack
from verify import audit_pack, read_header, verify_assets
from w4a8_tile16 import (
    dequant_tile16_w4a8,
    dequant_tile16_w8a8,
    is_rotated_tile16_spec,
    validate_tile16_basis_consistency,
)


def _read_plane(qwp: Path, entry: dict) -> np.ndarray:
    shape = entry["shape"]
    hq = entry["hq"]
    grp = hq["group"]
    bbytes = hq_block_bytes(hq["bits"], grp)
    total = int(np.prod(shape[:-1])) * (shape[-1] // grp) * bbytes
    with qwp.open("rb") as f:
        f.seek(entry["hq4_off"])
        return np.frombuffer(f.read(total), dtype=np.uint8).copy()


def _make_hq_blocks(w: np.ndarray, bits: int, group: int, *, zero_scale_bias: float | None = None) -> np.ndarray:
    b, _ = quant_hq_blocks(w, bits=bits, group=group, is_m5=False, rotate=True)
    b = b.copy()
    if zero_scale_bias is not None:
        b[0, 0, 0:2] = np.array([0.0], dtype=np.float16).view(np.uint8)
        b[0, 0, 2:4] = np.array([zero_scale_bias], dtype=np.float16).view(np.uint8)
    return b


def test_hq4_swizzle_is_exact_zero_ulp_including_constant_zero_scale(tmp_path: Path):
    rng = np.random.default_rng(7)
    src = tmp_path / "src.qwp"
    out = tmp_path / "out.qwp"
    items = []
    refs = {}
    for grp in (64, 128, 256):
        w2 = rng.standard_normal((32, 512), dtype=np.float32) * 0.2
        blk2 = _make_hq_blocks(w2, 4, grp, zero_scale_bias=-0.75)
        name2 = f"model.layers.0.mlp.w_g{grp}.weight"
        items.append((name2, blk2, ("prepacked_hq4", [32, 512], {"bits": 4, "group": grp})))
        refs[name2] = dequant_hq_blocks(blk2, bits=4, group=grp, is_m5=False)
        w3 = rng.standard_normal((3, 16, 256), dtype=np.float32) * 0.2
        blk3 = np.stack([_make_hq_blocks(w3[e], 4, grp) for e in range(3)], axis=0)
        name3 = f"model.layers.0.mlp.experts.g{grp}"
        items.append((name3, blk3, ("prepacked_hq4", [3, 16, 256], {"bits": 4, "group": grp})))
        refs[name3] = np.stack([dequant_hq_blocks(blk3[e], bits=4, group=grp, is_m5=False) for e in range(3)], axis=0)

    pack_file(items, src, {"quant_recorded": "hq4_g64", "source_revision": "abc123"})
    res = swizzle_tile16_pack(src, out)
    assert res["swizzled_count"] == 6
    hdr, _ = audit_pack(out)
    assert hdr["provenance"]["source_revision"] == "abc123"
    for grp in (64, 128, 256):
        n2 = f"model.layers.0.mlp.w_g{grp}.weight"
        e2 = hdr["tensors"][n2]
        assert e2["hq"] == {"bits": 4, "group": grp, "vq": "hq4a8"}
        got2 = dequant_tile16_w4a8(_read_plane(out, e2), 32, 512, grp, rotated=True)
        assert float(np.max(np.abs(got2 - refs[n2]))) == 0.0
        n3 = f"model.layers.0.mlp.experts.g{grp}"
        e3 = hdr["tensors"][n3]
        assert e3["hq"] == {"bits": 4, "group": grp, "vq": "hq4a8"}
        raw3 = _read_plane(out, e3).reshape(3, -1)
        got3 = np.stack([dequant_tile16_w4a8(raw3[e], 16, 256, grp, rotated=True) for e in range(3)], axis=0)
        assert float(np.max(np.abs(got3 - refs[n3]))) == 0.0


def test_hq8_swizzle_parity_and_bias_prime_overflow_fallback(tmp_path: Path):
    rng = np.random.default_rng(13)
    src = tmp_path / "src.qwp"
    out = tmp_path / "out.qwp"
    items = []
    refs = {}
    for grp in (64, 128):
        w = rng.standard_normal((32, 256), dtype=np.float32) * 0.1
        blk = _make_hq_blocks(w, 8, grp)
        name = f"model.layers.0.mlp.ok_g{grp}.weight"
        items.append((name, blk, ("prepacked_hq4", [32, 256], {"bits": 8, "group": grp})))
        refs[name] = dequant_hq_blocks(blk, bits=8, group=grp, is_m5=False)
    ov_blk = _make_hq_blocks(rng.standard_normal((32, 256), dtype=np.float32) * 0.1, 8, 64)
    ov_blk[0, 0, 0:2] = np.array([600.0], dtype=np.float16).view(np.uint8)
    ov_blk[0, 0, 2:4] = np.array([0.0], dtype=np.float16).view(np.uint8)
    ov_name = "model.layers.0.mlp.ov.weight"
    items.append((ov_name, ov_blk, ("prepacked_hq4", [32, 256], {"bits": 8, "group": 64})))

    pack_file(items, src, {"quant_recorded": "hq8_g64"})
    res = swizzle_tile16_pack(src, out)
    assert res["hq8_overflow_fallback"] == [ov_name]
    hdr, _ = audit_pack(out)
    assert hdr["tensors"][ov_name]["hq"] == {"bits": 8, "group": 64}
    for grp in (64, 128):
        name = f"model.layers.0.mlp.ok_g{grp}.weight"
        e = hdr["tensors"][name]
        assert e["hq"] == {"bits": 8, "group": grp, "vq": "hq8a8"}
        got = dequant_tile16_w8a8(_read_plane(out, e), 32, 256, grp, rotated=True)
        rel_rmse = float(np.linalg.norm(got - refs[name]) / max(np.linalg.norm(refs[name]), 1e-8))
        assert rel_rmse < 1e-4


def test_exclusions_atomic_concat_groups_and_scope(tmp_path: Path):
    rng = np.random.default_rng(19)
    def mk(n, k, bits=4, grp=64):
        return _make_hq_blocks(rng.standard_normal((n, k), dtype=np.float32) * 0.1, bits, grp)

    items = [
        ("model.layers.0.hc_norm.weight", np.ones((32,), dtype=np.float32), "f32"),
        ("model.layers.0.ple.key_proj.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.layers.0.self_attn.kv_b_proj.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.layers.0.self_attn.wo_a.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.layers.0.linear_attn.in_proj_qkv.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.layers.0.linear_attn.in_proj_z.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.layers.0.linear_attn.in_proj_a.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.layers.0.linear_attn.in_proj_b.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.layers.0.mlp.gate.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.embed_tokens.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.vision_tower.proj.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.layers.0.mlp.incumbent.weight", np.zeros((32, 4, 20), dtype=np.uint8), ("prepacked_hq4", [32, 128], None)),
        # Atomic concat group failures: QKV misaligned k_proj; gate/up mismatched group; shared misaligned up.
        ("model.layers.1.self_attn.q_proj.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.layers.1.self_attn.k_proj.weight", mk(24, 128), ("prepacked_hq4", [24, 128], {"bits": 4, "group": 64})),
        ("model.layers.1.self_attn.v_proj.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.layers.2.mlp.gate_proj.weight", mk(32, 128, grp=64), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.layers.2.mlp.up_proj.weight", mk(32, 128, grp=128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 128})),
        ("model.layers.3.mlp.shared_expert.gate_proj.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.layers.3.mlp.shared_expert.up_proj.weight", mk(20, 128), ("prepacked_hq4", [20, 128], {"bits": 4, "group": 64})),
        # Eligible dense pair + eligible 3D expert stack.
        ("model.layers.4.mlp.gate_proj.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.layers.4.mlp.up_proj.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.layers.4.mlp.experts.gate_up_proj", np.stack([mk(32, 128), mk(32, 128)]), ("prepacked_hq4", [2, 32, 128], {"bits": 4, "group": 64})),
    ]
    src = tmp_path / "src.qwp"
    pack_file(items, src, {"quant_recorded": "hq4_g64"})

    out_exp = tmp_path / "exp.qwp"
    r_exp = swizzle_tile16_pack(src, out_exp, scope="experts")
    assert r_exp["swizzled"] == ["model.layers.4.mlp.experts.gate_up_proj"]

    out_all = tmp_path / "all.qwp"
    r_all = swizzle_tile16_pack(src, out_all, scope="all")
    assert r_all["swizzled"] == [
        "model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.layers.0.linear_attn.in_proj_z.weight",
        "model.layers.4.mlp.experts.gate_up_proj",
        "model.layers.4.mlp.gate_proj.weight",
        "model.layers.4.mlp.up_proj.weight",
    ]

    # Without hc_norm (non-HyperStream), in_proj_qkv/z share a concat group with excluded in_proj_{a,b}.
    non_hs_items = [
        ("model.layers.0.linear_attn.in_proj_qkv.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.layers.0.linear_attn.in_proj_z.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.layers.0.linear_attn.in_proj_a.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
        ("model.layers.0.linear_attn.in_proj_b.weight", mk(32, 128), ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64})),
    ]
    non_hs_src = tmp_path / "non_hs_src.qwp"
    non_hs_out = tmp_path / "non_hs_out.qwp"
    pack_file(non_hs_items, non_hs_src, {"quant_recorded": "hq4_g64"})
    r_non_hs = swizzle_tile16_pack(non_hs_src, non_hs_out, scope="all")
    assert r_non_hs["swizzled"] == []


def test_dir_mode_hardlinks_ngram_and_passes_audit_release(tmp_path: Path):
    rng = np.random.default_rng(23)
    src_dir = tmp_path / "src_model"
    out_dir = tmp_path / "out_model"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    (src_dir / "tokenizer.json").write_text("{}")
    (src_dir / "chat_template.jinja").write_text("{{ messages }}")
    ng = src_dir / NGRAM_BIN_NAME
    ng_row = bytes(NGRAM_ROW_BYTES)
    ng_hdr = bytearray(4096)
    ng_hdr[0:8] = b"QNGRAM\x00\x00"
    struct.pack_into("<HHI", ng_hdr, 8, 1, 0, 0)
    struct.pack_into("<QHH", ng_hdr, 16, 1, HEAD_DIM, NGRAM_ROW_BYTES)
    struct.pack_into("<I", ng_hdr, 28, 0)
    struct.pack_into("<Q", ng_hdr, 32, 4096)
    ng_hdr[44] = 64
    ng_hdr[45:109] = hashlib.sha256(ng_row).hexdigest().encode()
    ng.write_bytes(bytes(ng_hdr) + ng_row)
    loc = {
        "version": 1,
        "row_bytes": NGRAM_ROW_BYTES,
        "total_rows": 1,
        "shards": [{
            "shard": 0, "file": "s0.safetensors", "dtype": "BF16",
            "row_bytes": NGRAM_ROW_BYTES, "shape": [1, HEAD_DIM],
            "first_row": 0, "base_off": 0,
        }],
    }
    (src_dir / PLE_LOCATION_NAME).write_text(json.dumps(loc))
    manifest = {}
    for fn in ("config.json", "tokenizer.json", "chat_template.jinja", NGRAM_BIN_NAME, PLE_LOCATION_NAME):
        p = src_dir / fn
        manifest[fn] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    (src_dir / "manifest.json").write_text(json.dumps(manifest))
    m_sha = sha256(src_dir / "manifest.json")
    blk = _make_hq_blocks(rng.standard_normal((32, 128), dtype=np.float32) * 0.1, 4, 64)
    pack_file([("model.layers.0.mlp.o_proj.weight", blk, ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64}))],
              src_dir / "model.qwp",
              {"quant_recorded": "hq4_g64", "assets_manifest_sha256": m_sha, "source_revision": "rev42"})
    (src_dir / "model.qwp.sha256").write_text(f"{sha256(src_dir / 'model.qwp')}  model.qwp\n")

    res = swizzle_tile16_pack(src_dir, out_dir)
    assert res["swizzled_count"] == 1
    assert (out_dir / NGRAM_BIN_NAME).stat().st_ino == ng.stat().st_ino
    assert read_header(out_dir / "model.qwp")[0]["provenance"]["source_revision"] == "rev42"
    audit_release(out_dir, post_pruning=True)


def test_dir_mode_refreshes_drifted_readme_manifest_entry(tmp_path: Path):
    rng = np.random.default_rng(29)
    src_dir = tmp_path / "src_model"
    out_dir = tmp_path / "out_model"
    src_dir.mkdir()
    (src_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    (src_dir / "tokenizer.json").write_text("{}")
    (src_dir / "chat_template.jinja").write_text("{{ messages }}")
    (src_dir / "README.md").write_text("initial model card\n")
    manifest = {}
    for fn in ("config.json", "tokenizer.json", "chat_template.jinja", "README.md"):
        p = src_dir / fn
        manifest[fn] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    (src_dir / "manifest.json").write_text(json.dumps(manifest))
    m_sha = sha256(src_dir / "manifest.json")
    blk = _make_hq_blocks(rng.standard_normal((32, 128), dtype=np.float32) * 0.1, 4, 64)
    pack_file([("model.layers.0.mlp.o_proj.weight", blk, ("prepacked_hq4", [32, 128], {"bits": 4, "group": 64}))],
              src_dir / "model.qwp",
              {"quant_recorded": "hq4_g64", "assets_manifest_sha256": m_sha, "source_revision": "rev99"})
    (src_dir / "model.qwp.sha256").write_text(f"{sha256(src_dir / 'model.qwp')}  model.qwp\n")

    # Simulate post-pack README.md edit leaving manifest.json stale.
    updated_readme = src_dir / "README.md"
    updated_readme.write_text("updated model card with benchmark table\n")
    res = swizzle_tile16_pack(src_dir, out_dir)
    assert res["swizzled_count"] == 1
    assert res["assets_verified"] > 0
    out_hdr = read_header(out_dir / "model.qwp")[0]
    verify_assets(out_dir, out_hdr)
    out_manifest = json.loads((out_dir / "manifest.json").read_text())
    assert out_manifest["README.md"] == {
        "bytes": updated_readme.stat().st_size,
        "sha256": sha256(updated_readme),
    }
    assert out_hdr["provenance"]["assets_manifest_sha256"] == sha256(out_dir / "manifest.json")
    audit_release(out_dir, post_pruning=True)


def test_basis_consistency_helpers():
    assert is_rotated_tile16_spec("hq4a8_g64")
    assert is_rotated_tile16_spec("hq8a8_g128")
    assert not is_rotated_tile16_spec("w4a8_g64")
    validate_tile16_basis_consistency("hq4a8_g64", "hq4_g32_m5", "shvq3_g64")
    with pytest.raises(ValueError):
        validate_tile16_basis_consistency("w4a8_g64", "hq4a8_g64")
