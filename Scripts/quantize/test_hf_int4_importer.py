"""Unit tests for lossless HF INT4 -> Tile16_W4A8 / AQ / QWP1 importer."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_int4_importer as imp
from verify import audit_pack
from w4a8_tile16 import LANE_FM, LANE_FN, mlx_u8_to_w8a8_tile16, pack_q_to_aq_blocks, swizzle_q4_to_tile16_w4a8


def dequant_tile16_w8a8(blob: np.ndarray, n: int, k: int, group: int) -> np.ndarray:
    kg = k // group
    subs = group // 32
    qs_bytes = subs * 512
    tile_bytes = qs_bytes + 64
    tiles_n = n // 16
    raw = blob.reshape(tiles_n, kg, tile_bytes)
    out = np.zeros((n, k), dtype=np.float32)
    for tn in range(tiles_n):
        for g in range(kg):
            tb = raw[tn, g]
            sb = tb[qs_bytes:].view(np.float16).reshape(16, 2)
            sc = sb[:, 0].astype(np.float32)
            bi = sb[:, 1].astype(np.float32)
            qs = tb[:qs_bytes].view(np.int8).reshape(subs, 32, 16)
            for s in range(subs):
                for lane in range(32):
                    fm = int(LANE_FM[lane])
                    fn = int(LANE_FN[lane])
                    for ki in range(2):
                        for ni in range(2):
                            row = tn * 16 + ni * 8 + fm
                            for p in range(4):
                                qv = float(qs[s, lane, ki * 8 + ni * 4 + p])
                                col = g * group + s * 32 + ki * 16 + fn * 4 + p
                                out[row, col] = qv * sc[row - tn * 16] + bi[row - tn * 16]
    return out


def dequant_tile16_w4a8(blob: np.ndarray, n: int, k: int, group: int) -> np.ndarray:
    kg = k // group
    subs = group // 32
    qs_bytes = subs * 256
    tile_bytes = qs_bytes + 64
    tiles_n = n // 16
    raw = blob.reshape(tiles_n, kg, tile_bytes)
    out = np.zeros((n, k), dtype=np.float32)
    for tn in range(tiles_n):
        for g in range(kg):
            tb = raw[tn, g]
            sb = tb[qs_bytes:].view(np.float16).reshape(16, 2)
            sc = sb[:, 0].astype(np.float32)
            off = sb[:, 1].astype(np.float32)
            qs = tb[:qs_bytes].reshape(subs, 32, 8)
            for s in range(subs):
                for lane in range(32):
                    fm = int(LANE_FM[lane])
                    fn = int(LANE_FN[lane])
                    for ni in range(2):
                        row = tn * 16 + ni * 8 + fm
                        for p in range(4):
                            byte = int(qs[s, lane, ni * 4 + p])
                            for ki in range(2):
                                nib = (byte & 0xF) if ki == 0 else (byte >> 4)
                                col = g * group + s * 32 + ki * 16 + fn * 4 + p
                                out[row, col] = (nib + off[row - tn * 16]) * sc[row - tn * 16]
    return out


def pack_mlx_affine_u32(q_u8: np.ndarray, bits: int) -> np.ndarray:
    if bits == 6:
        qg = q_u8.reshape(*q_u8.shape[:-1], q_u8.shape[-1] // 4, 4).astype(np.uint8)
        v0, v1, v2, v3 = qg[..., 0], qg[..., 1], qg[..., 2], qg[..., 3]
        b0 = v0 | ((v1 & np.uint8(0x03)) << np.uint8(6))
        b1 = (v1 >> np.uint8(2)) | ((v2 & np.uint8(0x0F)) << np.uint8(4))
        b2 = (v2 >> np.uint8(4)) | (v3 << np.uint8(2))
        b = np.ascontiguousarray(np.stack([b0, b1, b2], axis=-1).reshape(*q_u8.shape[:-1], (q_u8.shape[-1] * 3) // 4))
        return np.ascontiguousarray(b.view(np.uint32))
    per_word = 32 // bits
    qg = q_u8.reshape(*q_u8.shape[:-1], q_u8.shape[-1] // per_word, per_word).astype(np.uint32)
    out = np.zeros(qg.shape[:-1], dtype=np.uint32)
    for i in range(per_word):
        out |= qg[..., i] << np.uint32(i * bits)
    return out


def pack_awq_gemm_i32(vals_nk: np.ndarray) -> np.ndarray:
    # Input shape [N, K]; transpose to [K, N], pack 8 cols per int32 in AWQ order [0,2,4,6,1,3,5,7].
    v = vals_nk.T.astype(np.uint32)
    k, n = v.shape
    vg = v.reshape(k, n // 8, 8)
    out = np.zeros((k, n // 8), dtype=np.uint32)
    shifts = imp.AWQ_REVERSE_SHIFTS.astype(np.uint32)
    for col in range(8):
        out |= vg[:, :, col] << shifts[col]
    return out.view(np.int32)


def pack_gptq_qweight_i32(vals_nk: np.ndarray) -> np.ndarray:
    v = vals_nk.T.astype(np.uint32)
    k, n = v.shape
    vg = v.reshape(k // 8, 8, n)
    out = np.zeros((k // 8, n), dtype=np.uint32)
    for i in range(8):
        out |= vg[:, i, :] << np.uint32(i * 4)
    return out.view(np.int32)


def pack_gptq_qzeros_i32(zp_n_kg: np.ndarray, sub_one: bool = True) -> np.ndarray:
    v = (zp_n_kg.T.astype(np.int32) - (1 if sub_one else 0)).astype(np.uint32)
    kg, n = v.shape
    vg = v.reshape(kg, n // 8, 8)
    out = np.zeros((kg, n // 8), dtype=np.uint32)
    for i in range(8):
        out |= vg[:, :, i] << np.uint32(i * 4)
    return out.view(np.int32)


class TestHFInt4Importer(unittest.TestCase):
    def test_swizzle_tile16_w4a8_roundtrip_all_groups(self):
        rng = np.random.default_rng(42)
        for group in (64, 128, 256):
            n, k = 32, group * 2
            q = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
            sc = rng.uniform(0.01, 0.25, size=(n, k // group)).astype(np.float16)
            off = rng.uniform(-9.0, -5.0, size=(n, k // group)).astype(np.float16)
            blob = swizzle_q4_to_tile16_w4a8(q, sc, off, group_size=group)
            got = dequant_tile16_w4a8(blob, n, k, group)
            want = ((q.reshape(n, k // group, group).astype(np.float32) + off.astype(np.float32)[..., None])
                    * sc.astype(np.float32)[..., None]).reshape(n, k)
            self.assertTrue(np.allclose(got, want, atol=1e-5, rtol=1e-5), f"mismatch g={group}")

    def test_safe_offset_scale_zero(self):
        sc = np.array([[0.0, 0.5]], dtype=np.float32)
        bi = np.array([[0.0, -4.0]], dtype=np.float32)
        off = imp.safe_offset_from_bias(sc, bi)
        self.assertEqual(float(off[0, 0]), 0.0)
        self.assertEqual(float(off[0, 1]), -8.0)

    def test_is_raw_base_distinguishes_mlp_gate_from_gate_proj(self):
        self.assertTrue(imp.is_raw_base("model.layers.0.mlp.gate"))
        self.assertTrue(imp.is_raw_base("model.layers.0.mlp.gate.weight"))
        self.assertFalse(imp.is_raw_base("model.layers.0.mlp.gate_proj"))
        self.assertFalse(imp.is_raw_base("model.layers.0.mlp.gate_proj.weight"))

    def test_unpack_mlx_ct_awq_gptq_exact(self):
        rng = np.random.default_rng(7)
        n, k, g = 32, 128, 64
        q = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
        zp = rng.integers(1, 15, size=(n, k // g), dtype=np.uint8)

        # MLX affine 4-bit, 6-bit, and 8-bit
        np.testing.assert_array_equal(imp.unpack_mlx_affine(pack_mlx_affine_u32(q, 4), 4), q)
        q6 = rng.integers(0, 64, size=(n, 128), dtype=np.uint8)
        np.testing.assert_array_equal(imp.unpack_mlx_affine(pack_mlx_affine_u32(q6, 6), 6), q6)
        aq6 = pack_q_to_aq_blocks(q6, np.ones((n, 2), dtype=np.float16), np.zeros((n, 2), dtype=np.float16), 6, 64)
        self.assertEqual(aq6.nbytes, n * 2 * (4 + (64 * 3) // 4))
        q8 = rng.integers(0, 256, size=(n, 128), dtype=np.uint8)
        np.testing.assert_array_equal(imp.unpack_mlx_affine(pack_mlx_affine_u32(q8, 8), 8), q8)

        # compressed-tensors
        ct_p = pack_mlx_affine_u32(q, 4).view(np.int32)
        np.testing.assert_array_equal(imp.unpack_ct_pack_quantized(ct_p, (n, k)), q)

        # AWQ gemm
        np.testing.assert_array_equal(imp.unpack_awq_gemm_q4(pack_awq_gemm_i32(q)), q)
        np.testing.assert_array_equal(imp.unpack_awq_gemm_qzeros(pack_awq_gemm_i32(zp)), zp)

        # AutoRound/GPTQ
        np.testing.assert_array_equal(imp.unpack_gptq_qweight_q4(pack_gptq_qweight_i32(q)), q)
        np.testing.assert_array_equal(imp.unpack_gptq_qzeros_q4(pack_gptq_qzeros_i32(zp, sub_one=True), add_one=True), zp)
        z8 = np.full((n, k // g), 8, dtype=np.uint8)
        np.testing.assert_array_equal(imp.unpack_gptq_qzeros_q4(pack_gptq_qzeros_i32(z8, sub_one=False), add_one=None), z8)
        z7 = np.full((n, k // g), 7, dtype=np.uint8)
        np.testing.assert_array_equal(imp.unpack_gptq_qzeros_q4(pack_gptq_qzeros_i32(z7 + 1, sub_one=True), add_one=None), z7 + 1)

    def test_end_to_end_mlx_qkv_promotion_and_switch_mlp(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            dst = Path(td) / "dst"
            src.mkdir()
            (src / "tokenizer.json").write_text("{}")
            (src / "chat_template.jinja").write_text("{{messages}}")
            rng = np.random.default_rng(11)
            n, k, g, e = 16, 128, 64, 2
            tensors = {}
            q_q = rng.integers(0, 64, (n, k), dtype=np.uint8)
            q_k = rng.integers(0, 16, (n, k), dtype=np.uint8)
            q_v = rng.integers(0, 16, (n, k), dtype=np.uint8)
            for pfx, arr, bits in [
                ("language_model.model.layers.0.self_attn.q_proj", q_q, 6),
                ("language_model.model.layers.0.self_attn.k_proj", q_k, 4),
                ("language_model.model.layers.0.self_attn.v_proj", q_v, 4),
            ]:
                tensors[f"{pfx}.weight"] = pack_mlx_affine_u32(arr, bits)
                tensors[f"{pfx}.scales"] = np.full((n, k // g), 0.125, dtype=np.float16)
                tensors[f"{pfx}.biases"] = np.full((n, k // g), -1.0, dtype=np.float16)
            for nm in ("gate_proj", "up_proj", "down_proj"):
                qa = rng.integers(0, 16, (e, n, k), dtype=np.uint8)
                pfx = f"language_model.model.layers.0.mlp.switch_mlp.{nm}"
                tensors[f"{pfx}.weight"] = pack_mlx_affine_u32(qa, 4)
                tensors[f"{pfx}.scales"] = np.full((e, n, k // g), 0.125, dtype=np.float16)
                tensors[f"{pfx}.biases"] = np.full((e, n, k // g), -1.0, dtype=np.float16)
            tensors["language_model.model.norm.weight"] = np.ones((k,), dtype=np.float32)

            cfg = {
                "model_type": "qwen4_moe",
                "quantization": {
                    "bits": 4,
                    "group_size": g,
                    "mode": "affine",
                    "language_model.model.layers.0.self_attn.q_proj": {"bits": 6, "group_size": g, "mode": "affine"},
                },
            }
            (src / "config.json").write_text(json.dumps(cfg))
            from safetensors.numpy import save_file

            save_file(tensors, str(src / "model.safetensors"))
            res = imp.import_hf_int4(src, dst)
            self.assertEqual(res["format"], "mlx_affine")
            header, counts = audit_pack(dst / "model.qwp")
            ts = header["tensors"]
            self.assertEqual(ts["model.language_model.layers.0.self_attn.q_proj.weight"]["hq"], {"bits": 6, "group": g, "vq": "aq"})
            self.assertEqual(ts["model.language_model.layers.0.self_attn.k_proj.weight"]["hq"], {"bits": 6, "group": g, "vq": "aq"})
            self.assertEqual(ts["model.language_model.layers.0.self_attn.v_proj.weight"]["hq"], {"bits": 6, "group": g, "vq": "aq"})
            gu = ts["model.language_model.layers.0.mlp.experts.gate_up_proj"]
            self.assertEqual(gu["shape"], [e, 2 * n, k])
            self.assertEqual(gu["hq"], {"bits": 4, "group": g, "vq": "w4a8"})
            self.assertEqual(gu["experts"], e)
            self.assertGreater(counts.get("w4a8_g64", 0), 0)

    def test_mlx_unit_rmsnorm_subtraction_only_when_baked(self):
        with tempfile.TemporaryDirectory() as td:
            from safetensors.numpy import save_file

            for idx, (ln_val, want_ln) in enumerate(((1.05, 0.05), (0.05, 0.05))):
                src = Path(td) / f"src_{idx}"
                dst = Path(td) / f"dst_{idx}"
                src.mkdir()
                (src / "tokenizer.json").write_text("{}")
                (src / "chat_template.jinja").write_text("{{messages}}")
                tensors = {
                    "language_model.model.layers.0.input_layernorm.weight": np.full((32,), ln_val, dtype=np.float32),
                    "language_model.model.layers.0.post_attention_layernorm.weight": np.full((32,), ln_val, dtype=np.float32),
                    "language_model.model.layers.0.linear_attn.norm.weight": np.full((32,), 0.87, dtype=np.float32),
                    "language_model.model.norm.weight": np.full((32,), ln_val, dtype=np.float32),
                }
                cfg = {"model_type": "qwen3_5", "quantization": {"bits": 4, "group_size": 64, "mode": "affine"}}
                (src / "config.json").write_text(json.dumps(cfg))
                save_file(tensors, str(src / "model.safetensors"))
                imp.import_hf_int4(src, dst)
                hdr, _ = audit_pack(dst / "model.qwp")
                with (dst / "model.qwp").open("rb") as f:
                    for k, expected in (
                        ("model.language_model.layers.0.input_layernorm.weight", want_ln),
                        ("model.language_model.layers.0.post_attention_layernorm.weight", want_ln),
                        ("model.language_model.layers.0.linear_attn.norm.weight", 0.87),
                        ("model.language_model.norm.weight", want_ln),
                    ):
                        f.seek(hdr["tensors"][k]["raw_off"])
                        u16 = np.frombuffer(f.read(32 * 2), dtype=np.uint16)
                        arr = (u16.astype(np.uint32) << 16).view(np.float32)
                        self.assertAlmostEqual(float(arr.mean()), expected, places=2, msg=f"idx={idx} key={k}")

    def test_compressed_tensors_quantizes_mtp_linear_to_hq8(self):
        with tempfile.TemporaryDirectory() as td:
            from safetensors.numpy import save_file

            src = Path(td) / "src"
            dst = Path(td) / "dst"
            src.mkdir()
            (src / "tokenizer.json").write_text("{}")
            (src / "chat_template.jinja").write_text("{{messages}}")
            rng = np.random.default_rng(19)
            n, k, g = 16, 128, 128
            q = rng.integers(0, 16, (n, k), dtype=np.uint8)
            tensors = {
                "model.layers.0.mlp.down_proj.weight_packed": pack_mlx_affine_u32(q, 4).view(np.int32),
                "model.layers.0.mlp.down_proj.weight_scale": np.full((n, k // g), 0.1, dtype=np.float16),
                "mtp.fc.weight": rng.normal(0, 0.02, (n, k)).astype(np.float32),
            }
            cfg = {
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "config_groups": {"group_0": {"weights": {"group_size": g, "symmetric": True}}},
                }
            }
            (src / "config.json").write_text(json.dumps(cfg))
            save_file(tensors, str(src / "model.safetensors"))
            imp.import_hf_int4(src, dst)
            hdr, _ = audit_pack(dst / "model.qwp")
            mtp = hdr["tensors"]["mtp.fc.weight"]
            self.assertIn("hq4_off", mtp)
            self.assertEqual(mtp["hq"], {"bits": 8, "group": g, "vq": "aq"})

    def test_mlx_u8_to_w8a8_roundtrip_skewed_and_low_variance(self):
        rng = np.random.default_rng(123)
        for group in (64, 128):
            n, k = 32, group * 2
            q_u8 = rng.integers(0, 256, size=(n, k), dtype=np.uint8)
            sc = np.full((n, k // group), 0.004, dtype=np.float16)
            bi = np.zeros((n, k // group), dtype=np.float16)
            # Row 0..15 skewed (bias=0), Row 16..31 low-variance non-zero-mean (scale=1e-5, bias=1.0).
            sc[16:, :] = np.float16(1e-5)
            bi[16:, :] = np.float16(1.0)
            blob = mlx_u8_to_w8a8_tile16(q_u8, sc, bi, group_size=group)
            got = dequant_tile16_w8a8(blob, n, k, group)
            self.assertTrue(np.isfinite(got).all())
            want = (q_u8.reshape(n, k // group, group).astype(np.float32) * sc.astype(np.float32)[..., None]
                    + bi.astype(np.float32)[..., None]).reshape(n, k)
            np.testing.assert_allclose(got[:16], want[:16], atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(got[16:], want[16:], atol=2e-3, rtol=2e-3)

    def test_import_w8a8_int8_per_channel_and_input_scale_skip(self):
        with tempfile.TemporaryDirectory() as td:
            from safetensors.numpy import save_file

            src = Path(td) / "src"
            dst = Path(td) / "dst"
            src.mkdir()
            (src / "tokenizer.json").write_text("{}")
            (src / "chat_template.jinja").write_text("{{messages}}")
            rng = np.random.default_rng(55)
            n, k = 32, 256
            w_i8 = rng.integers(-127, 128, size=(n, k), dtype=np.int8)
            sc = rng.uniform(0.001, 0.02, size=(n, 1)).astype(np.float16)
            tensors = {
                "model.layers.0.mlp.gate_proj.weight": w_i8,
                "model.layers.0.mlp.gate_proj.weight_scale": sc,
                "model.layers.0.mlp.gate_proj.input_scale": np.array([0.01], dtype=np.float32),
                "model.layers.0.mlp.down_proj.weight": rng.normal(0, 0.02, (n, k)).astype(np.float32),
                "lm_head.weight": rng.normal(0, 0.02, (n, k)).astype(np.float32),
            }
            cfg = {"quantization_config": {"quant_method": "w8a8_int8", "ignore": ["lm_head", "layers.0.mlp.down_proj"]}}
            (src / "config.json").write_text(json.dumps(cfg))
            save_file(tensors, str(src / "model.safetensors"))
            res = imp.import_hf_int4(src, dst)
            self.assertEqual(res["format"], "w8a8_int8")
            hdr, counts = audit_pack(dst / "model.qwp")
            ts = hdr["tensors"]
            self.assertEqual(ts["model.layers.0.mlp.gate_proj.weight"]["hq"], {"bits": 8, "group": 128, "vq": "w8a8"})
            self.assertEqual(ts["model.layers.0.mlp.down_proj.weight"]["hq"], {"bits": 8, "group": 128, "vq": "w8a8"})
            self.assertIn("raw_off", ts["lm_head.weight"])
            self.assertNotIn("model.layers.0.mlp.gate_proj.input_scale", ts)
            self.assertEqual(counts.get("w8a8_g128"), 2)
            self.assertEqual(res["counts"].get("w8a8_g128"), 2)

    def test_import_mlx_8bit_and_mixed_4_8(self):
        with tempfile.TemporaryDirectory() as td:
            from safetensors.numpy import save_file

            src = Path(td) / "src"
            dst = Path(td) / "dst"
            src.mkdir()
            (src / "tokenizer.json").write_text("{}")
            (src / "chat_template.jinja").write_text("{{messages}}")
            rng = np.random.default_rng(77)
            n, k, g = 16, 128, 64
            q8 = rng.integers(0, 256, (n, k), dtype=np.uint8)
            q4 = rng.integers(0, 16, (n, k), dtype=np.uint8)
            tensors = {
                "model.layers.0.mlp.gate_proj.weight": pack_mlx_affine_u32(q4, 4),
                "model.layers.0.mlp.gate_proj.scales": np.full((n, k // g), 0.05, dtype=np.float16),
                "model.layers.0.mlp.gate_proj.biases": np.full((n, k // g), -0.4, dtype=np.float16),
                "lm_head.weight": pack_mlx_affine_u32(q8, 8),
                "lm_head.scales": np.full((n, k // g), 0.005, dtype=np.float16),
                "lm_head.biases": np.zeros((n, k // g), dtype=np.float16),
            }
            cfg = {
                "quantization": {
                    "bits": 4, "group_size": g, "mode": "affine",
                    "lm_head": {"bits": 8, "group_size": g, "mode": "affine"},
                }
            }
            (src / "config.json").write_text(json.dumps(cfg))
            save_file(tensors, str(src / "model.safetensors"))
            imp.import_hf_int4(src, dst)
            hdr, counts = audit_pack(dst / "model.qwp")
            ts = hdr["tensors"]
            self.assertEqual(ts["model.layers.0.mlp.gate_proj.weight"]["hq"], {"bits": 4, "group": g, "vq": "w4a8"})
            self.assertEqual(ts["lm_head.weight"]["hq"], {"bits": 8, "group": g, "vq": "w8a8"})
            self.assertEqual(counts.get("w4a8_g64"), 1)
            self.assertEqual(counts.get("w8a8_g64"), 1)

    def test_import_mlx_lfm_vl_vision_prefix_and_conv_transpose(self):
        with tempfile.TemporaryDirectory() as td:
            from safetensors.numpy import save_file

            src = Path(td) / "src"
            dst = Path(td) / "dst"
            src.mkdir()
            (src / "tokenizer.json").write_text("{}")
            (src / "chat_template.jinja").write_text("{{messages}}")
            rng = np.random.default_rng(91)
            q8 = rng.integers(0, 256, (16, 128), dtype=np.uint8)
            tensors = {
                "language_model.model.layers.0.self_attn.q_proj.weight": pack_mlx_affine_u32(q8, 8),
                "language_model.model.layers.0.self_attn.q_proj.scales": np.full((16, 2), 0.01, dtype=np.float16),
                "language_model.model.layers.0.self_attn.q_proj.biases": np.zeros((16, 2), dtype=np.float16),
                "language_model.model.layers.1.conv.conv.weight": np.zeros((16, 7, 1), dtype=np.float16),
                "vision_tower.layers.0.conv.spatial_conv.weight": np.zeros((8, 3, 3, 1), dtype=np.float16),
                "multi_modal_projector.linear_1.weight": np.zeros((16, 16), dtype=np.float16),
            }
            cfg = {"model_type": "lfm3_vl", "quantization": {"bits": 8, "group_size": 64, "mode": "affine"}}
            (src / "config.json").write_text(json.dumps(cfg))
            save_file(tensors, str(src / "model.safetensors"))
            res = imp.import_hf_int4(src, dst)
            hdr, _ = audit_pack(dst / "model.qwp")
            ts = hdr["tensors"]
            self.assertEqual(hdr["provenance"]["quant_recorded"], "tile16_w8a8_mlx_affine")
            self.assertEqual(ts["model.language_model.layers.1.conv.conv.weight"]["shape"], [16, 7])
            self.assertEqual(ts["model.vision_tower.layers.0.conv.spatial_conv.weight"]["shape"], [8, 1, 3, 3])
            self.assertIn("raw_off", ts["model.multi_modal_projector.linear_1.weight"])
            self.assertEqual(res["counts"].get("w8a8_g64"), 1)


if __name__ == "__main__":
    unittest.main()
