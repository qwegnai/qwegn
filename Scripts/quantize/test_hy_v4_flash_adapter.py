"""Unit tests for Scripts/quantize/hy_v4_flash_adapter.py."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hy_v4_flash_adapter as mod
from pack_ngram import audit_ngram_bin
from verify import read_header
from w4a8_tile16 import dequant_tile16_w4a8


class HyV4FlashAdapterTests(unittest.TestCase):
    def test_ct_int4_lossless_roundtrip_tile16_w4a8(self) -> None:
        rng = np.random.default_rng(7)
        e, n, k, g = 2, 32, 256, 128
        q_signed = rng.integers(-8, 8, size=(e, n, k), dtype=np.int8)
        q_u4 = (q_signed.astype(np.int16) + 8).astype(np.uint8)
        # Pack 8 nibbles per little-endian int32
        u32 = np.zeros((e, n, k // 8), dtype=np.uint32)
        for i in range(8):
            u32 |= q_u4[:, :, i::8].astype(np.uint32) << np.uint32(4 * i)
        packed = u32.view(np.int32)
        scale_f16 = rng.uniform(0.005, 0.02, size=(e, n, k // g)).astype(np.float16)

        blob = mod.swizzle_ct_int4_to_tile16_w4a8(packed, scale_f16, group_size=g)
        per_exp = blob.nbytes // e
        for ei in range(e):
            rec = dequant_tile16_w4a8(blob[ei * per_exp:(ei + 1) * per_exp], n, k, g, rotated=False)
            ref = q_signed[ei].astype(np.float32) * np.repeat(scale_f16[ei].astype(np.float32), g, axis=1)
            np.testing.assert_allclose(rec, ref, atol=1e-6, rtol=1e-6)

    def test_fp8_block128_dequant(self) -> None:
        torch.manual_seed(3)
        w_f32 = (torch.randn(256, 256) * 0.5).clamp(-400.0, 400.0)
        w_fp8 = w_f32.to(torch.float8_e4m3fn)
        sc = torch.tensor([[0.5, 2.0], [1.5, 0.25]], dtype=torch.bfloat16)
        got = mod.dequant_fp8_block128(w_fp8, sc).to(torch.float32)
        ref = w_fp8.to(torch.float32) * sc.to(torch.float32).repeat_interleave(128, 0).repeat_interleave(128, 1)
        torch.testing.assert_close(got, ref, atol=0.0, rtol=0.0)

    def test_q_b_proj_deinterleave(self) -> None:
        qh, nope, rope, rank = 4, 8, 4, 16
        w = torch.arange(qh * (nope + rope) * rank, dtype=torch.float32).reshape(qh * (nope + rope), rank)
        out = mod.deinterleave_q_b_proj(w, qh, nope, rope)
        self.assertEqual(list(out.shape), [qh * (nope + rope), rank])
        orig = w.reshape(qh, nope + rope, rank)
        torch.testing.assert_close(out[:qh * nope], orig[:, :nope, :].reshape(qh * nope, rank))
        torch.testing.assert_close(out[qh * nope:], orig[:, nope:, :].reshape(qh * rope, rank))

    def test_synthetic_2layer_pack_and_audit(self) -> None:
        torch.manual_seed(11)
        H, V, L, I, E = 256, 512, 128, 128, 32
        ql, kvl, nope, rope, vd = 128, 128, 64, 64, 64
        ih, idim = 16, 128
        streams = 4
        n_heads, hd = 4, 32
        n_hash = n_heads
        eg_cols = n_hash * hd
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            out = Path(td) / "out"
            src.mkdir()
            cfg = {
                "architectures": ["HYV4FlashForConditionalGeneration"],
                "model_type": "hy_v4_flash",
                "text_config": {
                    "model_type": "hy_v4_flash",
                    "hidden_size": H,
                    "vocab_size": V,
                    "num_hidden_layers": 2,
                    "intermediate_size": I,
                    "moe_intermediate_size": I,
                    "routed_expert_hidden_size": L,
                    "n_routed_experts": E,
                    "num_experts_per_tok": 4,
                    "n_shared_experts": 1,
                    "num_attention_heads": 4,
                    "swa_num_attention_heads": 8,
                    "num_key_value_heads": 4,
                    "q_lora_rank": ql,
                    "kv_lora_rank": kvl,
                    "qk_nope_head_dim": nope,
                    "qk_rope_head_dim": rope,
                    "v_head_dim": vd,
                    "index_n_heads": ih,
                    "index_head_dim": idim,
                    "index_topk": 8,
                    "sliding_window": 512,
                    "layer_types": ["deepseek_sparse_attention", "sliding_attention"],
                    "mlp_layer_types": ["dense", "sparse"],
                    "rms_norm_eps": 1e-5,
                    "max_position_embeddings": 4096,
                    "tie_word_embeddings": False,
                    "enable_ihc": True,
                    "hc_mult": streams,
                    "hc_eps": 1e-6,
                    "hc_magnitude": 2.0,
                    "gated_mla": True,
                    "learnable_sink": True,
                    "sandwich_norm": True,
                    "use_compressed_indexer": True,
                    "compressed_indexer_compress_ratio": 4,
                    "compressed_indexer_num_attention_heads": ih,
                    "compressed_indexer_head_dim": idim,
                    "engram_layer_ids": [2],
                    "engram_max_ngram_size": 2,
                    "engram_n_head_per_ngram": n_heads,
                    "engram_n_embed_per_ngram": eg_cols,
                    "engram_pad_id": 0,
                    "engram_seed": 0,
                    "engram_layer_head_vocab_sizes": {"2": [[127, 131, 137, 139]]},
                },
            }
            (src / "config.json").write_text(json.dumps(cfg))
            gen_cfg = {"do_sample": True, "temperature": 0.9, "top_p": 1, "top_k": -1}
            (src / "generation_config.json").write_text(json.dumps(gen_cfg))
            t: dict[str, torch.Tensor] = {
                "model.embed_tokens.weight": torch.randn(V, H, dtype=torch.bfloat16) * 0.02,
                "model.norm.weight": torch.ones(H, dtype=torch.bfloat16),
                "lm_head.weight": torch.randn(V, H, dtype=torch.bfloat16) * 0.02,
                "model.hc_head.hc_head_fn": torch.randn(streams, streams * H, dtype=torch.float32) * 0.02,
                "model.hc_head.hc_head_scale": torch.tensor([0.05], dtype=torch.float32),
                "model.hc_head.hc_head_base": torch.zeros(streams, dtype=torch.float32),
            }
            for l, qh, is_moe in ((0, 4, False), (1, 8, True)):
                b = f"model.layers.{l}."
                t[b + "input_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
                t[b + "post_attention_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
                t[b + "self_attn.post_proj_norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
                for kind, raw_sub in (("attn", "hc_attn_layer.hc_pre."), ("ffn", "hc_mlp_layer.hc_pre.")):
                    _ = kind
                    t[b + raw_sub + "hc_fn"] = torch.randn(2 * streams, streams * H, dtype=torch.float32) * 0.02
                    t[b + raw_sub + "hc_scale"] = torch.tensor([0.05, 0.05], dtype=torch.float32)
                    t[b + raw_sub + "hc_base"] = torch.zeros(2 * streams, dtype=torch.float32)
                t[b + "self_attn.q_a_proj.weight"] = torch.randn(ql, H, dtype=torch.bfloat16) * 0.02
                t[b + "self_attn.q_a_layernorm.weight"] = torch.ones(ql, dtype=torch.bfloat16)
                t[b + "self_attn.q_b_proj.weight"] = torch.randn(qh * (nope + rope), ql, dtype=torch.bfloat16) * 0.02
                t[b + "self_attn.kv_a_proj_with_mqa.weight"] = torch.randn(kvl + rope, H, dtype=torch.bfloat16) * 0.02
                t[b + "self_attn.kv_a_layernorm.weight"] = torch.ones(kvl, dtype=torch.bfloat16)
                t[b + "self_attn.kv_b_proj.weight"] = torch.randn(qh * (nope + vd), kvl, dtype=torch.bfloat16) * 0.02
                t[b + "self_attn.o_proj.weight"] = torch.randn(H, qh * vd, dtype=torch.bfloat16) * 0.02
                t[b + "self_attn.linear_gate.weight"] = torch.randn(qh * vd, H, dtype=torch.bfloat16) * 0.02
                t[b + "self_attn.learnable_sink_param"] = torch.zeros(qh, dtype=torch.float32)
                if l == 0:
                    cp = b + "self_attn.compressed_indexer."
                    t[cp + "query_projection.weight"] = torch.randn(ih * idim, ql, dtype=torch.bfloat16) * 0.02
                    t[cp + "token_key_projection.weight"] = torch.randn(idim, H, dtype=torch.bfloat16) * 0.02
                    t[cp + "token_key_norm.weight"] = torch.ones(idim, dtype=torch.bfloat16)
                    t[cp + "head_weight_projection.weight"] = torch.randn(ih, H, dtype=torch.bfloat16) * 0.02
                    t[cp + "key_value_projection.weight"] = torch.randn(idim, idim, dtype=torch.float32) * 0.02
                    t[cp + "key_gate_projection.weight"] = torch.randn(idim, idim, dtype=torch.float32) * 0.02
                    t[cp + "intra_group_ape"] = torch.zeros(4, idim, dtype=torch.float32)
                    t[cp + "key_norm.weight"] = torch.ones(idim, dtype=torch.float32)
                if is_moe:
                    t[b + "mlp.combine_output_norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
                    t[b + "mlp.gate.weight"] = torch.randn(E, H, dtype=torch.float32) * 0.02
                    t[b + "mlp.gate.e_score_correction_bias"] = torch.zeros(E, dtype=torch.float32)
                    t[b + "mlp.routed_expert_down_proj.weight"] = torch.randn(L, H, dtype=torch.bfloat16) * 0.02
                    t[b + "mlp.routed_expert_up_proj.weight"] = torch.randn(H, L, dtype=torch.bfloat16) * 0.02
                    t[b + "mlp.shared_experts.gate_proj.weight"] = torch.randn(I, H, dtype=torch.bfloat16) * 0.02
                    t[b + "mlp.shared_experts.up_proj.weight"] = torch.randn(I, H, dtype=torch.bfloat16) * 0.02
                    t[b + "mlp.shared_experts.down_proj.weight"] = torch.randn(H, I, dtype=torch.bfloat16) * 0.02
                    t[b + "mlp.experts.gate_up_proj"] = torch.randn(E, 2 * I, L, dtype=torch.bfloat16) * 0.02
                    t[b + "mlp.experts.down_proj"] = torch.randn(E, L, I, dtype=torch.bfloat16) * 0.02
                else:
                    t[b + "mlp.post_fc2_norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
                    t[b + "mlp.gate_proj.weight"] = torch.randn(I, H, dtype=torch.bfloat16) * 0.02
                    t[b + "mlp.up_proj.weight"] = torch.randn(I, H, dtype=torch.bfloat16) * 0.02
                    t[b + "mlp.down_proj.weight"] = torch.randn(H, I, dtype=torch.bfloat16) * 0.02
            ep = "model.layers.1.engram_layer."
            t[ep + "lookup_table"] = torch.arange(V, dtype=torch.int32) % 256
            t[ep + "multi_head_embedding.embedding.weight"] = torch.randn(534, hd, dtype=torch.bfloat16) * 0.05
            for c in range(streams):
                t[ep + f"key_projs.{c}.weight"] = torch.randn(H, eg_cols, dtype=torch.bfloat16) * 0.02
                t[ep + f"key_projs.{c}.bias"] = torch.zeros(H, dtype=torch.float32)
                t[ep + f"norm_key.{c}.weight"] = torch.ones(H, dtype=torch.float32)
                t[ep + f"norm_query.{c}.weight"] = torch.ones(H, dtype=torch.float32)
            t[ep + "value_proj.weight"] = torch.randn(H, eg_cols, dtype=torch.bfloat16) * 0.02
            t[ep + "value_proj.bias"] = torch.zeros(H, dtype=torch.float32)
            for col in range(n_hash):
                t[ep + f"lookup_per_head_norms.{col}.weight"] = torch.ones(hd, dtype=torch.float32)
            t[ep + "unified_pre_gamma"] = torch.ones(H, dtype=torch.float32)
            t[ep + "unified_per_hc_scales"] = torch.zeros(streams, H, dtype=torch.float32)
            save_file(t, str(src / "model.safetensors"))

            res = mod.quantize_hy_v4_flash_model(src, out, ngram_quant="q8", skip_dfly=True, skip_vision=True, device="cpu")
            self.assertTrue((out / "model.qwp").is_file())
            self.assertTrue((out / "engram_router.json").is_file())
            self.assertTrue((out / "engram_token_map.bin").is_file())
            gen_dst = out / "generation_config.json"
            self.assertTrue(gen_dst.is_file())
            self.assertEqual(json.loads(gen_dst.read_text())["top_k"], -1)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertIn("generation_config.json", manifest)
            self.assertEqual(manifest["generation_config.json"]["bytes"], gen_dst.stat().st_size)
            self.assertEqual(manifest["generation_config.json"]["sha256"], hashlib.sha256(gen_dst.read_bytes()).hexdigest())
            audit_ngram_bin(out / "engram_l1.bin")
            hdr, _ = read_header(out / "model.qwp")
            ts = hdr["tensors"]
            self.assertEqual(ts["model.layers.0.self_attn.kv_b_proj.weight"]["hq"], {"bits": 8, "group": 128, "vq": "aq"})
            self.assertEqual(ts["model.layers.1.mlp.experts.gate_up_proj"]["hq"], {"bits": 4, "group": 128, "vq": "w4a8"})
            self.assertEqual(ts["model.layers.0.mlp.gate_proj.weight"]["hq"], {"bits": 8, "group": 128, "vq": "w8a8"})
            router = json.loads((out / "engram_router.json").read_text())
            self.assertEqual(router["compressed_vocab_size"], 256)
            self.assertEqual(router["layer_ids"], [1])
            self.assertNotIn("source_dir", router["tables"]["1"])
            self.assertGreater(res["stats"]["w4a8_g128"], 0)

    def test_dfly_qwp_companion_pack_and_audit(self) -> None:
        torch.manual_seed(23)
        H, V, I = 256, 512, 256
        ql, kvl, nope, rope, vd, qh = 128, 128, 64, 64, 64, 4
        rank, lc_inter, block_size = 128, 128, 8
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            comp = Path(td) / "pack"
            src.mkdir()
            comp.mkdir()
            cfg = {
                "architectures": ["HYV4FlashForConditionalGeneration"],
                "model_type": "hy_v4_flash",
                "dfly_num_hidden_layers": 1,
                "dfly_intermediate_size": I,
                "dfly_block_size": block_size,
                "dfly_mask_token_id": 0,
                "dfly_target_kv_layers": [0],
                "dfly_target_index_layer": [0],
                "dfly_target_index_topk": 8,
                "dfly_logit_correction_rank": rank,
                "dfly_logit_correction_intermediate_size": lc_inter,
                "dfly_logit_correction_num_slots": block_size - 1,
                "text_config": {
                    "model_type": "hy_v4_flash",
                    "hidden_size": H, "vocab_size": V, "num_hidden_layers": 1,
                    "intermediate_size": I, "num_attention_heads": qh,
                    "num_key_value_heads": qh, "q_lora_rank": ql, "kv_lora_rank": kvl,
                    "qk_nope_head_dim": nope, "qk_rope_head_dim": rope, "v_head_dim": vd,
                    "rms_norm_eps": 1e-5, "max_position_embeddings": 4096,
                    "layer_types": ["deepseek_sparse_attention"],
                    "mlp_layer_types": ["dense"],
                },
            }
            (src / "config.json").write_text(json.dumps(cfg))
            p = "model.dfly_layers."
            t = {
                p + "mtp_fusion.eh_proj.weight": torch.randn(H, 2 * H, dtype=torch.bfloat16) * 0.02,
                p + "mtp_fusion.enorm.weight": torch.ones(H, dtype=torch.bfloat16),
                p + "mtp_fusion.hnorm.weight": torch.ones(H, dtype=torch.bfloat16),
                p + "mtp_fusion.gate": torch.ones(H, dtype=torch.float32) * 0.1,
                p + "mtp_fusion.gate1": torch.ones(H, dtype=torch.float32) * 0.002,
                p + "mtp_fusion.gate2": torch.ones(H, dtype=torch.float32) * 0.002,
                p + "layers.0.input_layernorm.weight": torch.ones(H, dtype=torch.bfloat16),
                p + "layers.0.post_attention_layernorm.weight": torch.ones(H, dtype=torch.bfloat16),
                p + "layers.0.self_attn.q_a_proj.weight": torch.randn(ql, H, dtype=torch.bfloat16) * 0.02,
                p + "layers.0.self_attn.q_a_layernorm.weight": torch.ones(ql, dtype=torch.bfloat16),
                p + "layers.0.self_attn.q_b_proj.weight": torch.randn(qh * (nope + rope), ql, dtype=torch.bfloat16) * 0.02,
                p + "layers.0.self_attn.kv_a_proj_with_mqa.weight": torch.randn(kvl + rope, H, dtype=torch.bfloat16) * 0.02,
                p + "layers.0.self_attn.kv_a_layernorm.weight": torch.ones(kvl, dtype=torch.bfloat16),
                p + "layers.0.self_attn.kv_b_proj.weight": torch.randn(qh * (nope + vd), kvl, dtype=torch.bfloat16) * 0.02,
                p + "layers.0.self_attn.o_proj.weight": torch.randn(H, qh * vd, dtype=torch.bfloat16) * 0.02,
                p + "layers.0.self_attn.linear_gate.weight": torch.randn(qh * vd, H, dtype=torch.bfloat16) * 0.02,
                p + "layers.0.self_attn.post_proj_norm.weight": torch.ones(H, dtype=torch.bfloat16),
                p + "layers.0.self_attn.learnable_sink_param": torch.zeros(qh, dtype=torch.float32),
                p + "layers.0.mlp.gate_proj.weight": torch.randn(I, H, dtype=torch.bfloat16) * 0.02,
                p + "layers.0.mlp.up_proj.weight": torch.randn(I, H, dtype=torch.bfloat16) * 0.02,
                p + "layers.0.mlp.down_proj.weight": torch.randn(H, I, dtype=torch.bfloat16) * 0.02,
                p + "norm.weight": torch.ones(H, dtype=torch.bfloat16),
                p + "lm_head.weight": torch.randn(V, H, dtype=torch.bfloat16) * 0.02,
                p + "logit_correction.hidden_norm.weight": torch.ones(H, dtype=torch.bfloat16),
                p + "logit_correction.embed_norm.weight": torch.ones(H, dtype=torch.bfloat16),
                p + "logit_correction.slot_scale": torch.linspace(0.9, 1.28, block_size - 1, dtype=torch.float32),
                p + "logit_correction.gate_proj.weight": torch.randn(lc_inter, 2 * H, dtype=torch.bfloat16) * 0.02,
                p + "logit_correction.up_proj.weight": torch.randn(lc_inter, 2 * H, dtype=torch.bfloat16) * 0.02,
                p + "logit_correction.down_proj.weight": torch.randn(rank, lc_inter, dtype=torch.bfloat16) * 0.02,
                p + "logit_correction.out_proj.weight": torch.randn(V, rank, dtype=torch.bfloat16) * 0.02,
                p + "confidence_head.weight": torch.randn(1, H + rank, dtype=torch.float32) * 0.02,
                p + "confidence_head.bias": torch.zeros(1, dtype=torch.float32),
            }
            save_file(t, str(src / "model.safetensors"))
            rc = mod.main(["--model", str(src), "--out", str(comp), "--dfly-only", "--companion-pack", str(comp)])
            self.assertEqual(rc, 0)
            dfly_qwp = comp / "dfly.qwp"
            self.assertTrue(dfly_qwp.is_file())
            self.assertTrue((comp / "dfly.qwp.sha256").is_file())
            hdr, _ = read_header(dfly_qwp)
            ts = hdr["tensors"]
            self.assertEqual(ts["dfly.lm_head.weight"]["hq"], {"bits": 4, "group": 128, "vq": "w4a8"})
            self.assertEqual(ts["dfly.layers.0.self_attn.kv_b_proj.weight"]["hq"], {"bits": 8, "group": 128, "vq": "aq"})
            self.assertEqual(ts["dfly.logit_correction.gate_proj.weight"]["hq"], {"bits": 4, "group": 128, "vq": "w4a8"})
            self.assertEqual(ts["dfly.logit_correction.out_proj.weight"]["hq"], {"bits": 8, "group": 32, "vq": "aq"})
            self.assertEqual(ts["dfly.confidence_head.weight"]["kind"], "f32")

    def test_vit_packing_respects_skip_vision(self) -> None:
        torch.manual_seed(31)
        H, V, I = 256, 512, 128
        ql, kvl, nope, rope, vd, qh = 128, 128, 64, 64, 64, 4
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            out_with = Path(td) / "with_vis"
            out_no = Path(td) / "no_vis"
            src.mkdir()
            cfg = {
                "architectures": ["HYV4FlashForConditionalGeneration"],
                "model_type": "hy_v4_flash",
                "vision_config": {
                    "model_type": "hy_v4_flash", "hidden_size": 64, "intermediate_size": 128,
                    "num_hidden_layers": 1, "num_attention_heads": 2, "patch_size": 4,
                    "spatial_merge_size": 2, "out_hidden_size": H,
                },
                "text_config": {
                    "model_type": "hy_v4_flash", "hidden_size": H, "vocab_size": V, "num_hidden_layers": 1,
                    "intermediate_size": I, "num_attention_heads": qh, "num_key_value_heads": qh,
                    "q_lora_rank": ql, "kv_lora_rank": kvl, "qk_nope_head_dim": nope,
                    "qk_rope_head_dim": rope, "v_head_dim": vd, "rms_norm_eps": 1e-5,
                    "max_position_embeddings": 1024, "layer_types": ["sliding_attention"],
                    "mlp_layer_types": ["dense"], "hc_mult": 4, "enable_ihc": True,
                },
            }
            (src / "config.json").write_text(json.dumps(cfg))
            b = "model.layers.0."
            t = {
                "model.embed_tokens.weight": torch.randn(V, H, dtype=torch.bfloat16) * 0.02,
                "model.norm.weight": torch.ones(H, dtype=torch.bfloat16),
                "lm_head.weight": torch.randn(V, H, dtype=torch.bfloat16) * 0.02,
                "model.hc_head.hc_head_fn": torch.randn(4, 4 * H, dtype=torch.float32) * 0.02,
                "model.hc_head.hc_head_base": torch.zeros(4, dtype=torch.float32),
                b + "input_layernorm.weight": torch.ones(H, dtype=torch.bfloat16),
                b + "post_attention_layernorm.weight": torch.ones(H, dtype=torch.bfloat16),
                b + "self_attn.post_proj_norm.weight": torch.ones(H, dtype=torch.bfloat16),
                b + "hc_attn_layer.hc_pre.hc_fn": torch.randn(8, 4 * H, dtype=torch.float32) * 0.02,
                b + "hc_attn_layer.hc_pre.hc_base": torch.zeros(8, dtype=torch.float32),
                b + "hc_mlp_layer.hc_pre.hc_fn": torch.randn(8, 4 * H, dtype=torch.float32) * 0.02,
                b + "hc_mlp_layer.hc_pre.hc_base": torch.zeros(8, dtype=torch.float32),
                b + "self_attn.q_a_proj.weight": torch.randn(ql, H, dtype=torch.bfloat16) * 0.02,
                b + "self_attn.q_a_layernorm.weight": torch.ones(ql, dtype=torch.bfloat16),
                b + "self_attn.q_b_proj.weight": torch.randn(qh * (nope + rope), ql, dtype=torch.bfloat16) * 0.02,
                b + "self_attn.kv_a_proj_with_mqa.weight": torch.randn(kvl + rope, H, dtype=torch.bfloat16) * 0.02,
                b + "self_attn.kv_a_layernorm.weight": torch.ones(kvl, dtype=torch.bfloat16),
                b + "self_attn.kv_b_proj.weight": torch.randn(qh * (nope + vd), kvl, dtype=torch.bfloat16) * 0.02,
                b + "self_attn.o_proj.weight": torch.randn(H, qh * vd, dtype=torch.bfloat16) * 0.02,
                b + "self_attn.linear_gate.weight": torch.randn(qh * vd, H, dtype=torch.bfloat16) * 0.02,
                b + "self_attn.learnable_sink_param": torch.zeros(qh, dtype=torch.float32),
                b + "mlp.post_fc2_norm.weight": torch.ones(H, dtype=torch.bfloat16),
                b + "mlp.gate_proj.weight": torch.randn(I, H, dtype=torch.bfloat16) * 0.02,
                b + "mlp.up_proj.weight": torch.randn(I, H, dtype=torch.bfloat16) * 0.02,
                b + "mlp.down_proj.weight": torch.randn(H, I, dtype=torch.bfloat16) * 0.02,
                "vit.embeddings.patch_embedding.weight": torch.randn(64, 3, 4, 4, dtype=torch.bfloat16) * 0.02,
                "vit.embeddings.patch_embedding.bias": torch.zeros(64, dtype=torch.bfloat16),
            }
            save_file(t, str(src / "model.safetensors"))
            mod.quantize_hy_v4_flash_model(src, out_with, skip_dfly=True, skip_vision=False, device="cpu")
            mod.quantize_hy_v4_flash_model(src, out_no, skip_dfly=True, skip_vision=True, device="cpu")
            h1, _ = read_header(out_with / "model.qwp")
            h2, _ = read_header(out_no / "model.qwp")
            self.assertIn("vit.embeddings.patch_embedding.weight", h1["tensors"])
            self.assertNotIn("vit.embeddings.patch_embedding.weight", h2["tensors"])

    def test_dfly_real_hf_final_norm_and_confidence_proj_names(self):
        import torch
        from safetensors.torch import save_file
        import hy_v4_flash_adapter as mod
        from hy_v4_flash_dfly import pack_dfly_qwp

        torch.manual_seed(11)
        H, V, I, qh, ql, kvl, nope, rope, vd = 128, 128, 128, 2, 128, 128, 64, 32, 64
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            src.mkdir()
            out_qwp = Path(td) / "dfly.qwp"
            cfg = {
                "model_type": "hy_v4_flash",
                "dfly_num_hidden_layers": 1,
                "text_config": {
                    "model_type": "hy_v4_flash", "hidden_size": H, "vocab_size": V, "num_hidden_layers": 1,
                    "intermediate_size": I, "num_attention_heads": qh, "num_key_value_heads": qh,
                    "q_lora_rank": ql, "kv_lora_rank": kvl, "qk_nope_head_dim": nope,
                    "qk_rope_head_dim": rope, "v_head_dim": vd, "rms_norm_eps": 1e-5,
                    "max_position_embeddings": 1024, "layer_types": ["sliding_attention"],
                    "mlp_layer_types": ["dense"], "hc_mult": 4, "enable_ihc": True,
                },
            }
            (src / "config.json").write_text(json.dumps(cfg))
            p = "model.dfly_layers."
            lp = f"{p}0."
            t = {
                f"{p}mtp_fusion.eh_proj.weight": torch.randn(H, 2 * H, dtype=torch.bfloat16) * 0.02,
                f"{p}mtp_fusion.enorm.weight": torch.ones(H, dtype=torch.bfloat16),
                f"{p}mtp_fusion.hnorm.weight": torch.ones(H, dtype=torch.bfloat16),
                f"{lp}input_layernorm.weight": torch.ones(H, dtype=torch.bfloat16),
                f"{lp}post_attention_layernorm.weight": torch.ones(H, dtype=torch.bfloat16),
                f"{lp}self_attn.q_a_proj.weight": torch.randn(ql, H, dtype=torch.bfloat16) * 0.02,
                f"{lp}self_attn.q_a_layernorm.weight": torch.ones(ql, dtype=torch.bfloat16),
                f"{lp}self_attn.q_b_proj.weight": torch.randn(qh * (nope + rope), ql, dtype=torch.bfloat16) * 0.02,
                f"{lp}self_attn.kv_a_proj_with_mqa.weight": torch.randn(kvl + rope, H, dtype=torch.bfloat16) * 0.02,
                f"{lp}self_attn.kv_a_layernorm.weight": torch.ones(kvl, dtype=torch.bfloat16),
                f"{lp}self_attn.kv_b_proj.weight": torch.randn(qh * (nope + vd), kvl, dtype=torch.bfloat16) * 0.02,
                f"{lp}self_attn.o_proj.weight": torch.randn(H, qh * vd, dtype=torch.bfloat16) * 0.02,
                f"{p}final_norm.weight": torch.ones(H, dtype=torch.bfloat16) * 1.25,
                f"{p}confidence_head.proj.weight": torch.randn(1, H + 128, dtype=torch.bfloat16) * 0.01,
                f"{p}confidence_head.proj.bias": torch.tensor([0.25], dtype=torch.bfloat16),
            }
            st = src / "model.safetensors"
            save_file(t, str(st))
            reader = mod.HyV4FlashShardReader(src, [st], fp8_block_size=128, max_open=2)
            pack_dfly_qwp(
                reader, src, [st], cfg, out_qwp,
                helpers={
                    "emit_linear": mod._emit_linear,
                    "emit_kv_b_aq": mod._emit_kv_b_aq,
                    "deinterleave_q_b_proj": mod.deinterleave_q_b_proj,
                    "swizzle_ct_int4_to_tile16_w4a8": mod.swizzle_ct_int4_to_tile16_w4a8,
                },
            )
            reader.close()
            hdr, _ = read_header(out_qwp)
            self.assertIn("dfly.norm.weight", hdr["tensors"])
            self.assertIn("dfly.confidence_head.weight", hdr["tensors"])
            self.assertIn("dfly.confidence_head.bias", hdr["tensors"])


if __name__ == "__main__":
    unittest.main()
