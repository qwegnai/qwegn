"""Unit tests for RowStrip16_SWAR (SWAR_W3_G64) Metal beam encoder, NumPy decoder, and QWP1 verification."""
from pathlib import Path
import sys

import numpy as np
import pytest

QUANT_DIR = Path(__file__).resolve().parent
if str(QUANT_DIR) not in sys.path:
    sys.path.insert(0, str(QUANT_DIR))

from hq4 import fwht32_ortho
from pack import pack_file
from swar import (
    dequant_swar_blocks,
    encode_swar_block64,
    quant_swar_blocks,
    swar_eligible,
    swar_row_bytes,
    swar_slab_bytes,
    swar_strip_bytes,
)
from verify import audit_pack


def test_swar_geometry_and_eligibility():
    assert swar_strip_bytes(3, 64) == 64 + 384
    assert swar_row_bytes(3, 64) == 28
    assert swar_row_bytes(3, 4096) == 4 + 64 * 24
    assert swar_slab_bytes(3, 32, 128) == 2 * (64 + 2 * 384)
    assert swar_eligible("model.layers.0.mlp.gate_proj.weight", [128, 64])
    assert swar_eligible("model.layers.0.mlp.experts.gate_up_proj", [4, 64, 128])
    assert not swar_eligible("model.layers.0.linear_attn.in_proj_a.weight", [64, 64])
    assert not swar_eligible("model.layers.0.linear_attn.in_proj_b.weight", [64, 64])
    assert not swar_eligible("model.layers.0.mlp.gate.weight", [64, 64])
    assert not swar_eligible("model.embed_tokens.weight", [128, 64])
    assert not swar_eligible("model.layers.0.self_attn.q_proj.weight", [15, 64])
    assert not swar_eligible("model.layers.0.self_attn.q_proj.weight", [16, 96])


def test_swar_metal_vs_numpy_decoder_and_state_chaining():
    rng = np.random.default_rng(1234)
    n, k = 32, 128
    w = (rng.normal(0.0, 0.03, (n, k))).astype(np.float32)
    w_rot = fwht32_ortho(w)
    s_row = np.maximum(np.std(w_rot, axis=1) / 5.5, 1e-8).astype(np.float32)

    st = np.zeros((n // 16) * 32, dtype=np.uint32)
    t0, q0, st1 = encode_swar_block64(w_rot[:, :64], s_row, st, beam=8, bits=3, use_metal=True)
    t1, q1, st2 = encode_swar_block64(w_rot[:, 64:], s_row, st1, beam=8, bits=3, use_metal=True)
    assert t0.shape == ((n // 16) * 96,)
    assert st1.shape == ((n // 16) * 32,)
    assert np.any(st1 != 0)
    assert not np.array_equal(st1, st2)

    # Assemble strip buffer and verify NumPy decoder reproduces exact q_out * s_row.
    s_bytes = swar_strip_bytes(3, k)
    buf = np.zeros((n // 16) * s_bytes, dtype=np.uint8)
    for bt in range(n // 16):
        off = bt * s_bytes
        buf[off:off + 64] = s_row[bt * 16:(bt + 1) * 16].view(np.uint8)
        buf[off + 64:off + 64 + 384] = t0[bt * 96:(bt + 1) * 96].view(np.uint8)
        buf[off + 64 + 384:off + s_bytes] = t1[bt * 96:(bt + 1) * 96].view(np.uint8)
    dq_rot = dequant_swar_blocks(buf, n, k, bits=3, group=64, rotate=False)
    ref = np.concatenate([q0, q1], axis=1).astype(np.float32) * s_row[:, None]
    np.testing.assert_allclose(dq_rot, ref, rtol=0.0, atol=1e-7)

    # Verify Metal encoder matches CPU reference encoder on same input.
    t0_cpu, q0_cpu, st1_cpu = encode_swar_block64(w_rot[:, :64], s_row, st, beam=8, bits=3, use_metal=False)
    np.testing.assert_array_equal(q0, q0_cpu)
    np.testing.assert_array_equal(t0, t0_cpu)
    np.testing.assert_array_equal(st1, st1_cpu)


def test_swar_zero_row_and_quality():
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.02, (32, 256)).astype(np.float32)
    w[0, :] = 0.0
    w[17, :] = 0.0
    buf = quant_swar_blocks(w, bits=3, group=64, beam=8, rotate=True)
    dq = dequant_swar_blocks(buf, 32, 256, bits=3, group=64, rotate=True)
    np.testing.assert_allclose(dq[0], 0.0, atol=0.0)
    np.testing.assert_allclose(dq[17], 0.0, atol=0.0)
    rel_rmse = np.linalg.norm(w - dq) / np.linalg.norm(w)
    assert rel_rmse < 0.25


def test_swar_pack_and_audit_2d_and_3d(tmp_path: Path):
    rng = np.random.default_rng(99)
    dense = rng.normal(0.0, 0.02, (32, 128)).astype(np.float32)
    exp = rng.normal(0.0, 0.02, (2, 32, 128)).astype(np.float32)
    out = tmp_path / "swar.qwp"
    pack_file(
        [
            ("model.layers.0.mlp.gate_proj.weight", dense, "swar3_g64"),
            ("model.layers.0.mlp.experts.gate_up_proj", exp, "swar3_g64"),
        ],
        out,
        {"source": "unit-test", "sha256_source": "n/a"},
    )
    header, counts = audit_pack(out)
    assert len(header["tensors"]) == 2
    assert counts["swar3_g64"] == 2
