"""Tests for direct BF16 -> Tile16_W{4,8}A8 quantization, packing, and adapter seams."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decision_adapter import is_decision_raw_plane  # noqa: E402
from hq4 import dequant_hq4_g32_m5, quant_hq4_g32_m5  # noqa: E402
from hq_blocks import dequant_hq_blocks, quant_hq_blocks  # noqa: E402
from nemochonk_adapter import _dense_spec_for, resolve_nemochonk_quant_specs  # noqa: E402
from pack import pack_file  # noqa: E402
from pack_dflash import _parse_dflash_quant_spec  # noqa: E402
from shvq import dequant_any_blocks, quant_any_blocks  # noqa: E402
from verify import audit_pack, read_header  # noqa: E402
from w4a8_tile16 import (  # noqa: E402
    dequant_tile16_w4a8,
    dequant_tile16_w8a8,
    is_tile16_spec,
    parse_tile16_spec,
    quant_f32_to_tile16_w4a8,
    quant_f32_to_tile16_w8a8,
    resolve_any_or_tile16_spec,
    tile16_eligible,
    validate_tile16_basis_consistency,
)


def _rmse_and_cos(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    diff = a.astype(np.float64) - b.astype(np.float64)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    num = float(np.sum(a.astype(np.float64) * b.astype(np.float64)))
    den = float(np.linalg.norm(a.astype(np.float64)) * np.linalg.norm(b.astype(np.float64)))
    return rmse, (num / den if den > 0 else 1.0)


class TestW4A8BF16Pack(unittest.TestCase):
    def test_spec_parsing_and_eligibility(self):
        self.assertTrue(is_tile16_spec("w4a8"))
        self.assertTrue(is_tile16_spec("w4a8_g64"))
        self.assertTrue(is_tile16_spec("w8a8_g128"))
        self.assertFalse(is_tile16_spec("hq4_g32_m5"))
        self.assertEqual(parse_tile16_spec("w4a8"), (4, 256))
        self.assertEqual(parse_tile16_spec("w4a8_g64"), (4, 64))
        self.assertEqual(parse_tile16_spec("w8a8"), (8, 64))
        self.assertEqual(parse_tile16_spec("w8a8_g128"), (8, 128))
        with self.assertRaises(ValueError):
            parse_tile16_spec("w8a8_g256")
        self.assertTrue(tile16_eligible((32, 128), 64))
        self.assertFalse(tile16_eligible((30, 128), 64))
        self.assertFalse(tile16_eligible((32, 96), 64))
        self.assertTrue(tile16_eligible((4, 32, 256), 128))
        self.assertFalse(tile16_eligible((4, 24, 256), 128))
        fmt, spec = resolve_any_or_tile16_spec("w8a8_g64")
        self.assertEqual((fmt, spec), ("w8a8_g64", "w8a8_g64"))
        fmt2, spec2 = resolve_any_or_tile16_spec("hq4_g32_m5")
        self.assertEqual(fmt2, "hq4_g32_m5")
        self.assertIsInstance(spec2, tuple)

    def test_w4a8_roundtrip_and_edge_cases(self):
        rng = np.random.default_rng(42)
        for grp in (64, 128, 256):
            n, k = 32, 512
            w = rng.normal(0, 0.03, (n, k)).astype(np.float32)
            # Zero row, tiny subnormal group, extreme outlier group (checks f16 overflow guard).
            w[0, :] = 0.0
            w[1, :grp] = 1e-6
            w[2, :grp] = np.linspace(-100.0, 100.0, grp, dtype=np.float32)
            w[3, :grp] = np.linspace(500.0, 500.001, grp, dtype=np.float32)
            blob = quant_f32_to_tile16_w4a8(w, group_size=grp, clip_search=True)
            dq = dequant_tile16_w4a8(blob, n, k, grp)
            self.assertTrue(np.all(np.isfinite(dq)), f"non-finite dq for g={grp}")
            self.assertEqual(float(np.abs(dq[0, :]).max()), 0.0)
            _, cos = _rmse_and_cos(w[4:], dq[4:])
            self.assertGreater(cos, 0.992 if grp == 64 else 0.985)

            # Compare clip_search vs naive min/max on heavy-tailed weights.
            wh = (rng.standard_t(3, (64, 512)) * 0.02).astype(np.float32)
            e_clip, _ = _rmse_and_cos(wh, dequant_tile16_w4a8(quant_f32_to_tile16_w4a8(wh, grp, True), 64, 512, grp))
            e_raw, _ = _rmse_and_cos(wh, dequant_tile16_w4a8(quant_f32_to_tile16_w4a8(wh, grp, False), 64, 512, grp))
            self.assertLessEqual(e_clip, e_raw)

    def test_w8a8_roundtrip_and_zero_guard(self):
        rng = np.random.default_rng(7)
        for grp in (64, 128):
            n, k = 32, 256
            w = rng.normal(0, 0.04, (n, k)).astype(np.float32)
            w[0, :] = 0.0
            w[1, :grp] = 1e-8
            blob = quant_f32_to_tile16_w8a8(w, group_size=grp)
            dq = dequant_tile16_w8a8(blob, n, k, grp)
            self.assertTrue(np.all(np.isfinite(dq)))
            self.assertEqual(float(np.abs(dq[0, :]).max()), 0.0)
            _, cos = _rmse_and_cos(w[2:], dq[2:])
            self.assertGreater(cos, 0.9999)
            # Symmetric bias' must be strictly 0.0.
            t_b = (grp // 32) * 512 + 64
            tiles = blob.reshape(n // 16, k // grp, t_b)
            sb = np.ascontiguousarray(tiles[:, :, t_b - 64:]).view(np.float16).reshape(n // 16, k // grp, 16, 2)
            self.assertTrue(np.all(sb[:, :, :, 1] == 0.0))

    def test_pack_file_and_audit_pack_2d_and_3d(self):
        rng = np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as td:
            qwp = Path(td) / "model.qwp"
            tensors = [
                ("w4_64", rng.normal(0, 0.02, (32, 128)).astype(np.float32), "w4a8_g64"),
                ("w4_128", rng.normal(0, 0.02, (32, 256)).astype(np.float32), "w4a8_g128"),
                ("w4_256", rng.normal(0, 0.02, (32, 512)).astype(np.float32), "w4a8_g256"),
                ("w8_64", rng.normal(0, 0.02, (32, 128)).astype(np.float32), "w8a8_g64"),
                ("w8_128", rng.normal(0, 0.02, (32, 256)).astype(np.float32), "w8a8_g128"),
                ("model.layers.0.mlp.experts.gate_up_proj", rng.normal(0, 0.02, (2, 32, 128)).astype(np.float32), "w4a8_g64"),
                ("model.layers.0.mlp.experts.down_proj", rng.normal(0, 0.02, (2, 32, 128)).astype(np.float32), "w8a8_g64"),
            ]
            pack_file(tensors, qwp, {"source": "unit", "sha256_source": "n/a"})
            audit_pack(qwp)
            hdr, _ = read_header(qwp)
            self.assertEqual(hdr["tensors"]["w4_64"]["hq"], {"bits": 4, "group": 64, "vq": "w4a8"})
            self.assertEqual(hdr["tensors"]["w8_128"]["hq"], {"bits": 8, "group": 128, "vq": "w8a8"})
            self.assertEqual(hdr["tensors"]["model.layers.0.mlp.experts.down_proj"]["experts"], 2)

    def test_adapter_seams(self):
        self.assertTrue(is_decision_raw_plane("model.layers.0.self_attn.gate_proj.weight", [64, 128], False))
        self.assertFalse(is_decision_raw_plane("model.layers.0.self_attn.q_proj.weight", [64, 128], False))
        fmt, spec = resolve_nemochonk_quant_specs("hq4_g32_m5", None, "w4a8_g128")
        self.assertEqual((fmt, spec), ("w4a8_g128", "w4a8_g128"))
        stats = {}
        bump = lambda k: stats.__setitem__(k, stats.get(k, 0) + 1)
        self.assertEqual(_dense_spec_for(np.zeros((24, 256), dtype=np.float32), spec, bump), "bf16")
        self.assertEqual(_dense_spec_for(np.zeros((32, 256), dtype=np.float32), spec, bump), "w4a8_g128")
        self.assertEqual(stats, {"bf16": 1, "dense": 1})
        self.assertEqual(_parse_dflash_quant_spec("w4a8_g64"), ("w4a8_g64", "w4a8_g64"))
        self.assertEqual(_parse_dflash_quant_spec("w8a8_g64"), ("w8a8_g64", "w8a8_g64"))
        self.assertEqual(_parse_dflash_quant_spec("aq4_g256"), ("aq4_g256", None))

    def test_offline_quality_oracle_summary(self):
        rng = np.random.default_rng(2026)
        w = rng.normal(0, 0.025, (128, 1024)).astype(np.float32)
        w += (rng.standard_t(4, (128, 1024)) * 0.004).astype(np.float32)
        hq4_b = quant_hq4_g32_m5(w)
        e_hq4, c_hq4 = _rmse_and_cos(w, dequant_hq4_g32_m5(hq4_b))
        shvq4_b, shvq4_g = quant_any_blocks(w, bits=4, group=64, is_m5=False, is_shvq=True)
        e_shvq4, c_shvq4 = _rmse_and_cos(w, dequant_any_blocks(shvq4_b, bits=4, group=shvq4_g, is_m5=False, is_shvq=True))
        hq8_b, hq8_g = quant_hq_blocks(w, bits=8, group=32, is_m5=False)
        e_hq8, c_hq8 = _rmse_and_cos(w, dequant_hq_blocks(hq8_b, bits=8, group=hq8_g, is_m5=False))
        report = {
            "hq4_g32": {"bpw": 5.0, "rmse": e_hq4, "cos": c_hq4},
            "shvq4_g64": {"bpw": 4.5, "rmse": e_shvq4, "cos": c_shvq4},
            "hq8_g32": {"bpw": 9.0, "rmse": e_hq8, "cos": c_hq8},
        }
        for grp in (64, 128, 256):
            b = quant_f32_to_tile16_w4a8(w, grp, clip_search=True)
            e, c = _rmse_and_cos(w, dequant_tile16_w4a8(b, 128, 1024, grp))
            report[f"w4a8_g{grp}"] = {"bpw": 4.0 + 32.0 / grp, "rmse": e, "cos": c}
        for grp in (64, 128):
            b = quant_f32_to_tile16_w8a8(w, grp)
            e, c = _rmse_and_cos(w, dequant_tile16_w8a8(b, 128, 1024, grp))
            report[f"w8a8_g{grp}"] = {"bpw": 8.0 + 32.0 / grp, "rmse": e, "cos": c}
        print("OFFLINE_QUALITY_ORACLE=" + json.dumps(report, sort_keys=True))
        self.assertGreater(report["w4a8_g64"]["cos"], 0.992)
        self.assertLess(report["w4a8_g64"]["rmse"], report["hq4_g32"]["rmse"])
        self.assertGreater(report["w8a8_g64"]["cos"], 0.9999)
        self.assertLessEqual(report["w8a8_g64"]["rmse"], report["hq8_g32"]["rmse"] * 1.35)

    def test_lsa_weight_reader_tile16(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from convert_lsa_sidecar import WeightReader
        from pack import pack_file

        rng = np.random.default_rng(7)
        w4 = rng.normal(0, 0.02, (32, 128)).astype(np.float32)
        w8 = rng.normal(0, 0.02, (32, 128)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            qwp = Path(td) / "model.qwp"
            pack_file([("a.w4", w4, "w4a8_g64"), ("a.w8", w8, "w8a8_g64")], qwp, {})
            reader = WeightReader(Path(td), qwp)
            out4 = reader.read_tensor_f32(["a.w4"])
            out8 = reader.read_tensor_f32(["a.w8"])
            np.testing.assert_allclose(out4, dequant_tile16_w4a8(quant_f32_to_tile16_w4a8(w4, 64), 32, 128, 64))
            np.testing.assert_allclose(out8, dequant_tile16_w8a8(quant_f32_to_tile16_w8a8(w8, 64), 32, 128, 64))

    def test_validate_basis_consistency(self):
        validate_tile16_basis_consistency("w4a8_g64", "w8a8_g64", None)
        validate_tile16_basis_consistency("hq4_g64", (8, 32, False, False), None)
        validate_tile16_basis_consistency(None, None)
        with self.assertRaises(ValueError):
            validate_tile16_basis_consistency("w4a8_g64", (8, 32, False, False))
        with self.assertRaises(ValueError):
            validate_tile16_basis_consistency((4, 32, True, False), "w8a8_g64")

    def test_maxwell_adapter_tile16_and_mixed_rejection(self):
        import torch
        from safetensors.torch import save_file
        from maxwell_adapter import quantize_maxwell_model

        h, d, qh, kvh, inter, moe_i, sh_i, n_exp, v = 64, 32, 2, 1, 64, 64, 64, 2, 64
        tc = {
            "model_type": "maxwell_moe",
            "hidden_size": h,
            "vocab_size": v,
            "num_hidden_layers": 2,
            "first_k_dense_replace": 1,
            "num_attention_heads": qh,
            "num_key_value_heads": kvh,
            "head_dim": d,
            "intermediate_size": inter,
            "moe_intermediate_size": moe_i,
            "shared_expert_intermediate_size": sh_i,
            "num_experts": n_exp,
            "num_experts_per_tok": 1,
            "enable_hyper_connections": False,
            "attention_variant": "block_sparse_gqa",
            "tie_word_embeddings": False,
            "mtp_num_layers": 0,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": 1024,
        }
        g = torch.Generator().manual_seed(123)
        t = lambda *shape: (torch.randn(shape, generator=g, dtype=torch.float32) * 0.02).to(torch.bfloat16)
        tensors = {
            "model.embed_tokens.weight": t(v, h),
            "model.norm.weight": t(h),
            "lm_head.weight": t(v, h),
        }
        for l in range(2):
            blk = f"model.layers.{l}."
            tensors[blk + "input_layernorm.weight"] = t(h)
            tensors[blk + "post_attention_layernorm.weight"] = t(h)
            tensors[blk + "self_attn.q_proj.weight"] = t(qh * d, h)
            tensors[blk + "self_attn.k_proj.weight"] = t(kvh * d, h)
            tensors[blk + "self_attn.v_proj.weight"] = t(kvh * d, h)
            tensors[blk + "self_attn.o_proj.weight"] = t(h, qh * d)
            tensors[blk + "self_attn.q_norm.weight"] = t(d)
            tensors[blk + "self_attn.k_norm.weight"] = t(d)
            tensors[blk + "self_attn.indexer.linear_q_proj.weight"] = t(kvh * d, h)
            tensors[blk + "self_attn.indexer.linear_k_proj.weight"] = t(d, h)
            tensors[blk + "self_attn.indexer.q_layernorm.weight"] = t(d)
            tensors[blk + "self_attn.indexer.k_layernorm.weight"] = t(d)
            if l == 0:
                tensors[blk + "block_sparse_moe.w1.weight"] = t(inter, h)
                tensors[blk + "block_sparse_moe.w3.weight"] = t(inter, h)
                tensors[blk + "block_sparse_moe.w2.weight"] = t(h, inter)
            else:
                tensors[blk + "block_sparse_moe.gate.weight"] = t(n_exp, h).float()
                tensors[blk + "block_sparse_moe.expert_bias"] = torch.zeros(n_exp, dtype=torch.float32)
                tensors[blk + "block_sparse_moe.shared_expert.w1.weight"] = t(sh_i, h)
                tensors[blk + "block_sparse_moe.shared_expert.w3.weight"] = t(sh_i, h)
                tensors[blk + "block_sparse_moe.shared_expert.w2.weight"] = t(h, sh_i)
                for e in range(n_exp):
                    ep = blk + f"block_sparse_moe.experts.{e}."
                    tensors[ep + "w1.weight"] = t(moe_i, h)
                    tensors[ep + "w3.weight"] = t(moe_i, h)
                    tensors[ep + "w2.weight"] = t(h, moe_i)

        with tempfile.TemporaryDirectory() as td:
            src, dst, bad = Path(td) / "src", Path(td) / "dst", Path(td) / "bad"
            src.mkdir()
            (src / "config.json").write_text(json.dumps(tc))
            (src / "tokenizer.json").write_text("{}")
            save_file(tensors, str(src / "model.safetensors"))
            quantize_maxwell_model(src, dst, quant="w4a8_g64", head_quant="w8a8_g64")
            hdr, _ = read_header(dst / "model.qwp")
            self.assertEqual(hdr["provenance"]["quant_recorded"], "w4a8_g64__head_w8a8_g64")
            self.assertEqual(hdr["tensors"]["lm_head.weight"]["hq"], {"bits": 8, "group": 64, "vq": "w8a8"})
            self.assertEqual(hdr["tensors"]["model.layers.0.self_attn.q_proj.weight"]["hq"], {"bits": 4, "group": 64, "vq": "w4a8"})
            self.assertEqual(hdr["tensors"]["model.layers.1.mlp.experts.0.gate_proj.weight"]["hq"], {"bits": 4, "group": 64, "vq": "w4a8"})
            self.assertEqual(hdr["tensors"]["model.layers.1.mlp.experts.0.down_proj.weight"]["hq"], {"bits": 4, "group": 64, "vq": "w4a8"})
            with self.assertRaises(ValueError):
                quantize_maxwell_model(src, bad, quant="w4a8_g64", expert_quant="hq4_g64")


if __name__ == "__main__":
    unittest.main()
