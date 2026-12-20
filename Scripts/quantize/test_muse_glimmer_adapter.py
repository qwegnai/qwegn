"""Unit tests for Muse-Glimmer-1.5 packer adapter."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


class MuseGlimmerAdapterTests(unittest.TestCase):
    def test_interleave_q_and_gate_per_head(self):
        import torch
        from muse_glimmer_adapter import interleave_q_and_gate

        q_heads, head_dim, in_dim = 4, 8, 16
        q = torch.arange(q_heads * head_dim * in_dim, dtype=torch.float32).view(q_heads * head_dim, in_dim)
        g = q + 10000.0
        out = interleave_q_and_gate(q, g, q_heads=q_heads, head_dim=head_dim)
        self.assertEqual(tuple(out.shape), (q_heads * 2 * head_dim, in_dim))
        for h in range(q_heads):
            self.assertTrue(torch.equal(out[h * 2 * head_dim : (h * 2 + 1) * head_dim], q[h * head_dim : (h + 1) * head_dim]))
            self.assertTrue(torch.equal(out[(h * 2 + 1) * head_dim : (h + 1) * 2 * head_dim], g[h * head_dim : (h + 1) * head_dim]))

    def test_pack_synthetic_muse_glimmer_qwp(self):
        import torch
        from safetensors.torch import save_file
        from muse_glimmer_adapter import quantize_muse_glimmer_model
        from verify import read_header

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            dst = Path(td) / "dst"
            src.mkdir()
            cfg = {
                "model_type": "muse_glimmer",
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "text_config": {
                    "model_type": "muse_glimmer_text",
                    "hidden_size": 128,
                    "intermediate_size": 256,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 64,
                    "vocab_size": 64,
                    "bos_token_id": 1,
                    "eos_token_id": 2,
                    "tie_word_embeddings": False,
                    "attn_output_gate": True,
                    "rms_norm_eps": 1e-5,
                    "post_norm_eps": 1e-8,
                    "qk_scale_factor": 3.87,
                    "output_multiplier": 0.19611613513818404,
                    "final_logit_softcapping": 20.0,
                    "sliding_window": 2048,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "layer_rope_theta": [500000.0, 0],
                    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
                },
            }
            (src / "config.json").write_text(json.dumps(cfg))
            tensors = {
                "model.language_model.embed_tokens.weight": torch.randn(64, 128, dtype=torch.bfloat16),
                "model.language_model.norm.weight": torch.randn(128, dtype=torch.bfloat16),
                "lm_head.weight": torch.randn(64, 128, dtype=torch.bfloat16),
            }
            for i in range(2):
                p = f"model.language_model.layers.{i}."
                for ln in (
                    "input_layernorm.weight",
                    "post_attention_layernorm.weight",
                    "pre_feedforward_layernorm.weight",
                    "post_feedforward_layernorm.weight",
                ):
                    tensors[p + ln] = torch.randn(128, dtype=torch.bfloat16)
                tensors[p + "self_attn.q_proj.weight"] = torch.randn(128, 128, dtype=torch.bfloat16)
                tensors[p + "self_attn.gate_proj.weight"] = torch.randn(128, 128, dtype=torch.bfloat16)
                tensors[p + "self_attn.k_proj.weight"] = torch.randn(64, 128, dtype=torch.bfloat16)
                tensors[p + "self_attn.v_proj.weight"] = torch.randn(64, 128, dtype=torch.bfloat16)
                tensors[p + "self_attn.o_proj.weight"] = torch.randn(128, 128, dtype=torch.bfloat16)
                tensors[p + "mlp.gate_proj.weight"] = torch.randn(256, 128, dtype=torch.bfloat16)
                tensors[p + "mlp.up_proj.weight"] = torch.randn(256, 128, dtype=torch.bfloat16)
                tensors[p + "mlp.down_proj.weight"] = torch.randn(128, 256, dtype=torch.bfloat16)
            save_file(tensors, str(src / "model.safetensors"))
            out = quantize_muse_glimmer_model(src, dst, flat_root=True, quant="shvq4_g64")
            hdr, _ = read_header(out)
            names = hdr["tensors"]
            self.assertEqual(names["model.language_model.layers.0.self_attn.q_proj.weight"]["shape"], [256, 128])
            self.assertNotIn("model.language_model.layers.0.self_attn.gate_proj.weight", names)
            self.assertEqual(names["model.language_model.embed_tokens.weight"].get("kind"), "bf16")

    def test_pack_qad_int4_muse_glimmer_w4a8_and_vision_dequant(self):
        import numpy as np
        import torch
        from safetensors.torch import save_file
        from muse_glimmer_adapter import quantize_muse_glimmer_model
        from verify import audit_pack
        from w4a8_tile16 import LANE_FM, LANE_FN, dequant_fractional_q4_bf16

        def make_frac_q4(n: int, k: int, seed: int):
            g = torch.Generator().manual_seed(seed)
            wp = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
            sc = (torch.rand((n, k // 256), generator=g) * 0.02 + 0.001).to(torch.float16)
            off = ((torch.rand((n, k // 256), generator=g) - 0.5) * 8.0).to(torch.float16)
            return wp, sc, off

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src_qad"
            dst = Path(td) / "dst_qad"
            src.mkdir()
            cfg = {
                "model_type": "muse_glimmer",
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "text_config": {
                    "model_type": "muse_glimmer_text",
                    "hidden_size": 256,
                    "intermediate_size": 512,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 128,
                    "vocab_size": 64,
                    "bos_token_id": 1,
                    "eos_token_id": 2,
                    "tie_word_embeddings": False,
                    "attn_output_gate": True,
                    "rms_norm_eps": 1e-5,
                    "post_norm_eps": 1e-8,
                    "qk_scale_factor": 3.87,
                    "output_multiplier": 0.19611613513818404,
                    "final_logit_softcapping": 20.0,
                    "sliding_window": 2048,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "layer_rope_theta": [500000.0, 0],
                    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
                },
                "quantization_config": {"quant_method": "fractional_q4", "bits": 4, "group_size": 256},
            }
            (src / "config.json").write_text(json.dumps(cfg))
            (src / "packed_quant_config.json").write_text(json.dumps({"group_size": 256}))
            tensors = {
                "model.language_model.norm.weight": torch.ones(256, dtype=torch.bfloat16),
            }
            for idx, (stem, n, k) in enumerate((
                ("model.language_model.embed_tokens", 64, 256),
                ("lm_head", 64, 256),
            )):
                wp, sc, off = make_frac_q4(n, k, 10 + idx)
                tensors[f"{stem}.weight_packed"] = wp
                tensors[f"{stem}.weight_scale"] = sc
                tensors[f"{stem}.weight_offset"] = off
            for i in range(2):
                p = f"model.language_model.layers.{i}."
                for ln in (
                    "input_layernorm.weight",
                    "post_attention_layernorm.weight",
                    "pre_feedforward_layernorm.weight",
                    "post_feedforward_layernorm.weight",
                ):
                    tensors[p + ln] = torch.ones(256, dtype=torch.bfloat16)
                for j, (sfx, n, k) in enumerate((
                    ("self_attn.q_proj", 256, 256),
                    ("self_attn.gate_proj", 256, 256),
                    ("self_attn.k_proj", 128, 256),
                    ("self_attn.v_proj", 128, 256),
                    ("self_attn.o_proj", 256, 256),
                    ("mlp.gate_proj", 512, 256),
                    ("mlp.up_proj", 512, 256),
                    ("mlp.down_proj", 256, 512),
                )):
                    wp, sc, off = make_frac_q4(n, k, 100 + i * 20 + j)
                    tensors[f"{p}{sfx}.weight_packed"] = wp
                    tensors[f"{p}{sfx}.weight_scale"] = sc
                    tensors[f"{p}{sfx}.weight_offset"] = off
            # Vision int4_affine (G=32), int8_symmetric (G=32), and BF16 bias/projection
            tensors["model.vision_tower.layers.0.attn.q_proj.weight_packed"] = torch.randint(0, 256, (64, 32), dtype=torch.uint8)
            tensors["model.vision_tower.layers.0.attn.q_proj.weight_scale"] = torch.full((64, 2), 0.125, dtype=torch.float16)
            tensors["model.vision_tower.layers.0.attn.q_proj.weight_min"] = torch.full((64, 2), -0.5, dtype=torch.float16)
            tensors["model.vision_tower.layers.0.attn.q_proj.bias"] = torch.zeros(64, dtype=torch.bfloat16)
            tensors["model.vision_tower.layers.0.attn.v_proj.weight"] = torch.randint(-64, 64, (64, 64), dtype=torch.int8)
            tensors["model.vision_tower.layers.0.attn.v_proj.weight_scale"] = torch.full((64, 2), 0.0625, dtype=torch.float16)
            tensors["model.vision_projection.weight"] = torch.ones(256, 64, dtype=torch.bfloat16)
            save_file(tensors, str(src / "model.safetensors"))

            out = quantize_muse_glimmer_model(src, dst, flat_root=True)
            hdr, counts = audit_pack(out)
            self.assertEqual(hdr["provenance"]["quant_recorded"], "w4a8_g256")
            self.assertEqual(counts["w4a8_g256"], 15)  # 2 layers * 7 + lm_head
            names = hdr["tensors"]
            self.assertEqual(names["model.language_model.layers.0.self_attn.q_proj.weight"]["shape"], [512, 256])
            self.assertEqual(
                names["model.language_model.layers.0.self_attn.q_proj.weight"]["hq"],
                {"bits": 4, "group": 256, "vq": "w4a8"},
            )
            self.assertEqual(names["model.vision_tower.layers.0.attn.q_proj.weight"]["shape"], [64, 64])
            self.assertEqual(names["model.vision_tower.layers.0.attn.v_proj.weight"]["shape"], [64, 64])

            # Verify Tile16_W4A8_G256 swizzle round-trips bit-for-bit to dequant_fractional_q4_bf16 on lm_head.
            lm_e = names["lm_head.weight"]
            raw = out.read_bytes()
            tiles = np.frombuffer(raw, dtype=np.uint8, count=64 * 132, offset=lm_e["hq4_off"]).reshape(4, 1, 2112)
            qs = tiles[:, 0, :2048].reshape(4, 8, 32, 2, 4)
            sb = tiles[:, 0, 2048:].view(np.float16).reshape(4, 16, 2)
            recon_q = np.empty((64, 256), dtype=np.uint8)
            for t in range(4):
                for s in range(8):
                    for lane in range(32):
                        fm, fn = int(LANE_FM[lane]), int(LANE_FN[lane])
                        for h in range(2):
                            row = t * 16 + h * 8 + fm
                            for j in range(4):
                                byte = int(qs[t, s, lane, h, j])
                                recon_q[row, s * 32 + fn * 4 + j] = byte & 0x0F
                                recon_q[row, s * 32 + 16 + fn * 4 + j] = byte >> 4
            sc_f32 = sb[:, :, 0].reshape(64, 1).astype(np.float32)
            off_f32 = sb[:, :, 1].reshape(64, 1).astype(np.float32)
            recon_bf16 = torch.from_numpy((recon_q.astype(np.float32) + off_f32) * sc_f32).to(torch.bfloat16)
            ref_bf16 = dequant_fractional_q4_bf16(
                tensors["lm_head.weight_packed"],
                tensors["lm_head.weight_scale"],
                tensors["lm_head.weight_offset"],
            )
            self.assertTrue(torch.equal(recon_bf16, ref_bf16))


if __name__ == "__main__":
    unittest.main()
