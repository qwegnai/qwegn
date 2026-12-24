"""Unit tests for Scripts/quantize/deepseek_v41_adapter.py on a synthetic tiny checkpoint."""
from __future__ import annotations

import json, sys, tempfile, unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

QUANT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(QUANT_DIR))

from deepseek_v41_adapter import (  # noqa: E402
    build_compressed_token_map_from_tokenizer,
    quantize_deepseek_v41_dspark_only,
    quantize_deepseek_v41_model,
)
from hq_blocks import dequant_fp8_blockwise, dequant_hq_blocks, dequant_mxfp4_blockwise, hq_block_bytes, quant_hq_blocks  # noqa: E402
from pack import quantize_model  # noqa: E402
from pack_ngram import audit_ngram_bin  # noqa: E402
from swar import swar_slab_bytes  # noqa: E402
from verify import audit_pack, read_header  # noqa: E402
from w4a8_tile16 import dequant_tile16_w4a8, quant_f32_to_tile16_hq4a8  # noqa: E402


def _make_fp8_32(g: torch.Generator, n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    w = (torch.randn((n, k), generator=g, dtype=torch.float32) * 0.05)
    sb_n, sb_k = n // 32, k // 32
    sc_u8 = torch.full((sb_n, sb_k), 125, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    w_fp8 = (w / sc_u8.float().repeat_interleave(32, 0).repeat_interleave(32, 1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return w_fp8, sc_u8


def _make_mxfp4_32(g: torch.Generator, n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Random packed E2M1 nibbles in I8 + E8M0 scales [n, k//32]
    raw_u8 = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
    sc_u8 = torch.full((n, k // 32), 123, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    return raw_u8.view(torch.int8), sc_u8


def _make_fp8_rows(g: torch.Generator, rows: int, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    w = (torch.randn((rows, dim), generator=g, dtype=torch.float32) * 0.04).clamp(-448, 448).to(torch.float8_e4m3fn)
    sc = torch.full((rows, dim // 32), 126, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    return w, sc


def _write_tiny_tokenizer(dst: Path, vocab_size: int = 256) -> int:
    from tokenizers import Tokenizer, models, pre_tokenizers
    vocab = {"<｜begin▁of▁sentence｜>": 0, "<｜end▁of▁sentence｜>": 1, "<｜▁pad▁｜>": 2}
    for i in range(3, vocab_size):
        # Mix case/spacing to exercise NFKC/Lowercase/Strip compression
        vocab[f"Tok_{i}" if i % 2 == 0 else f" tok_{i - 1}"] = i
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<｜▁pad▁｜>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(dst / "tokenizer.json"))
    (dst / "tokenizer_config.json").write_text(json.dumps({
        "bos_token": "<｜begin▁of▁sentence｜>", "eos_token": "<｜end▁of▁sentence｜>",
    }))
    _, csz = build_compressed_token_map_from_tokenizer(dst)
    return csz


def build_synthetic_deepseek_v41(root: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    """Create a 4-layer tiny DeepSeek-V4.1 checkpoint (2 shards + engram + dspark + vision)."""
    g = torch.Generator().manual_seed(42)
    vocab, h, moe_i = 256, 256, 128
    q_heads, head_dim, rope_dim, q_rank, o_groups, o_rank = 8, 64, 32, 64, 2, 64
    idx_h, idx_d, n_exp, dspark_exp, hc_mult = 4, 64, 32, 32, 4
    n_layers, n_mtp = 4, 2
    engram_rows = [512, 544]
    engram_dim, engram_ng, engram_nh = 64, 4, 2
    comp_vocab = _write_tiny_tokenizer(root, vocab_size=vocab)

    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2, "image_token_id": 250,
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [32, 32], "scale_fmt": "ue8m0", "expert_dtype": "fp4"},
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": vocab, "hidden_size": h, "moe_intermediate_size": moe_i,
            "num_hidden_layers": n_layers, "num_attention_heads": q_heads, "num_key_value_heads": 1,
            "head_dim": head_dim, "qk_rope_head_dim": rope_dim, "q_lora_rank": q_rank,
            "o_lora_rank": o_rank, "o_groups": o_groups, "hidden_act": "silu",
            "swiglu_limit": 10.0, "rms_norm_eps": 1e-20, "tie_word_embeddings": False,
            "max_position_embeddings": 1024, "rope_theta": 10000,
            "rope_scaling": {"rope_type": "yarn", "factor": 4, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 256},
            "n_routed_experts": n_exp, "n_shared_experts": 1, "num_experts_per_tok": 2,
            "scoring_func": "sqrtsoftplus", "topk_method": "noaux_tc", "norm_topk_prob": True,
            "routed_scaling_factor": 1.5, "sliding_window": 16,
            "compress_ratios": [0, 2, 1, 1, 0, 0], "compress_rope_theta": 40000,
            "kv_source_layer_ids": [1, 2], "index_source_layer_ids": [1, 2, 3],
            "index_n_heads": idx_h, "index_head_dim": idx_d, "index_topk": 16,
            "candidate_source_layer_id": 2, "candidate_topk_blocks": 8, "candidate_block_size": 4,
            "hc_mult": hc_mult, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
            "engram_layer_ids": [0, 2], "engram_num_embeddings": engram_rows,
            "engram_max_ngram_size": engram_ng, "engram_vocab_size": 64,
            "engram_n_heads": engram_nh, "engram_head_dim": engram_dim,
            "engram_pad_token_id": 2, "engram_compressed_vocab_size": comp_vocab,
            "num_nextn_predict_layers": n_mtp, "dspark_block_size": 5, "dspark_noise_token_id": 10,
            "dspark_target_layer_ids": [2, 3], "dspark_markov_rank": 64,
            "dspark_n_routed_experts": dspark_exp, "dspark_num_experts_per_tok": 2,
        },
        "vision_config": {
            "model_type": "deepseek_v41_vision", "num_hidden_layers": 1, "hidden_size": 64,
            "num_attention_heads": 4, "intermediate_size": 128, "patch_size": 14,
            "rope_theta": 10000, "downsample_ratio": 3, "max_image_tokens": 64, "min_pixels": 1764,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2))

    sd1: dict[str, torch.Tensor] = {
        "embed.weight": (torch.randn((vocab, h), generator=g) * 0.04).to(torch.bfloat16),
        "norm.weight": torch.ones(h, dtype=torch.bfloat16),
        "head.weight": (torch.randn((vocab, h), generator=g) * 0.04).to(torch.bfloat16),
        "image_start": (torch.randn((h,), generator=g) * 0.02).to(torch.bfloat16),
        "image_end": (torch.randn((h,), generator=g) * 0.02).to(torch.bfloat16),
        "image_newline": (torch.randn((h,), generator=g) * 0.02).to(torch.bfloat16),
        "vision.patch_embed.proj.weight": (torch.randn((64, 3 * 14 * 14), generator=g) * 0.04).to(torch.bfloat16),
        "vision.patch_embed.proj.bias": torch.zeros(64, dtype=torch.bfloat16),
        "vision.norm.weight": torch.ones(64, dtype=torch.bfloat16),
        "vision.blocks.0.norm1.weight": torch.ones(64, dtype=torch.bfloat16),
        "vision.blocks.0.norm2.weight": torch.ones(64, dtype=torch.bfloat16),
        "vision.blocks.0.attn.wqkv.weight": (torch.randn((192, 64), generator=g) * 0.04).to(torch.bfloat16),
        "vision.blocks.0.attn.wqkv.bias": torch.zeros(192, dtype=torch.bfloat16),
        "vision.blocks.0.attn.wo.weight": (torch.randn((64, 64), generator=g) * 0.04).to(torch.bfloat16),
        "vision.blocks.0.attn.wo.bias": torch.zeros(64, dtype=torch.bfloat16),
        "vision.blocks.0.mlp.w1.weight": (torch.randn((256, 64), generator=g) * 0.04).to(torch.bfloat16),
        "vision.blocks.0.mlp.w2.weight": (torch.randn((64, 128), generator=g) * 0.04).to(torch.bfloat16),
        "aligner.w1.weight": (torch.randn((h, 64 * 9), generator=g) * 0.04).to(torch.bfloat16),
        "aligner.w1.bias": torch.zeros(h, dtype=torch.bfloat16),
        "aligner.w2.weight": (torch.randn((h, h), generator=g) * 0.04).to(torch.bfloat16),
        "aligner.w2.bias": torch.zeros(h, dtype=torch.bfloat16),
    }

    def add_block(sd: dict, pfx: str, ratio: int, is_kv_src: bool, is_idx_src: bool, ne: int, has_vl: bool):
        sd[pfx + "attn_norm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        sd[pfx + "ffn_norm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        for sub in ("attn", "ffn"):
            sd[f"{pfx}hc_{sub}_fn"] = torch.randn((24, hc_mult * h), generator=g, dtype=torch.float32) * 0.02
            sd[f"{pfx}hc_{sub}_scale"] = torch.tensor([0.5, 0.25, 0.75], dtype=torch.float32)
            sd[f"{pfx}hc_{sub}_base"] = torch.zeros(24, dtype=torch.float32)
        for name, r, c in (
            ("attn.wq_a", q_rank, h), ("attn.wkv", head_dim, h),
            ("attn.wq_b", q_heads * head_dim, q_rank),
            ("attn.wo_a", o_groups * o_rank, (q_heads // o_groups) * head_dim),
            ("attn.wo_b", h, o_groups * o_rank),
            ("ffn.shared_experts.w1", moe_i, h), ("ffn.shared_experts.w3", moe_i, h), ("ffn.shared_experts.w2", h, moe_i),
        ):
            sd[pfx + name + ".weight"], sd[pfx + name + ".scale"] = _make_fp8_32(g, r, c)
        sd[pfx + "attn.q_norm.weight"] = torch.ones(q_rank, dtype=torch.bfloat16)
        sd[pfx + "attn.kv_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
        sd[pfx + "attn.attn_sink"] = torch.zeros(q_heads, dtype=torch.float32)
        if is_kv_src and ratio > 0:
            sd[pfx + "attn.compressor.norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
            sd[pfx + "attn.compressor.wkv.weight"] = (torch.randn((head_dim, h), generator=g) * 0.04).to(torch.bfloat16)
            if ratio > 1:
                sd[pfx + "attn.compressor.wgate.weight"] = (torch.randn((head_dim, h), generator=g) * 0.04).to(torch.bfloat16)
        if is_idx_src:
            sd[pfx + "attn.indexer.wq_b.weight"], sd[pfx + "attn.indexer.wq_b.scale"] = _make_fp8_32(g, idx_h * idx_d, q_rank)
            sd[pfx + "attn.indexer.weights_proj.weight"] = (torch.randn((idx_h, h), generator=g) * 0.04).to(torch.bfloat16)
            if is_kv_src:
                sd[pfx + "attn.indexer.wk.weight"] = (torch.randn((idx_d, head_dim), generator=g) * 0.04).to(torch.bfloat16)
                sd[pfx + "attn.indexer.k_norm.weight"] = torch.ones(idx_d, dtype=torch.bfloat16)
        sd[pfx + "ffn.gate.weight"] = (torch.randn((ne, h), generator=g) * 0.04).to(torch.bfloat16)
        sd[pfx + "ffn.gate.bias"] = torch.zeros(ne, dtype=torch.float32)
        if has_vl:
            sd[pfx + "ffn.gate.bias_vl"] = torch.full((ne,), 0.05, dtype=torch.float32)
        for e in range(ne):
            for wk, r, c in (("w1", moe_i, h), ("w3", moe_i, h), ("w2", h, moe_i)):
                sd[f"{pfx}ffn.experts.{e}.{wk}.weight"], sd[f"{pfx}ffn.experts.{e}.{wk}.scale"] = _make_mxfp4_32(g, r, c)

    sd2: dict[str, torch.Tensor] = {}
    for l in range(n_layers):
        add_block(sd1 if l < 2 else sd2, f"layers.{l}.", [0, 2, 1, 1][l], l in (1, 2), l in (1, 2, 3), n_exp, True)
    for idx, lid in enumerate((0, 2)):
        sd2[f"layers.{lid}.engram.embed.weight"], sd2[f"layers.{lid}.engram.embed.scale"] = _make_fp8_rows(g, engram_rows[idx], engram_dim)
        sd2[f"layers.{lid}.engram.wkv.weight"], sd2[f"layers.{lid}.engram.wkv.scale"] = _make_fp8_32(g, (hc_mult + 1) * h, (engram_ng - 1) * engram_nh * engram_dim)
        sd2[f"layers.{lid}.engram.q_weight"] = torch.full((hc_mult, h), 1.5, dtype=torch.bfloat16)
        sd2[f"layers.{lid}.engram.k_weight"] = torch.full((hc_mult, h), 2.0, dtype=torch.bfloat16)

    sd2["mtp.0.main_proj.weight"], sd2["mtp.0.main_proj.scale"] = _make_fp8_32(g, h, 2 * h)
    sd2["mtp.0.main_norm.weight"] = torch.ones(h, dtype=torch.bfloat16)
    for i in range(n_mtp):
        add_block(sd2, f"mtp.{i}.", 0, False, False, dspark_exp, False)
    sd2[f"mtp.{n_mtp - 1}.norm.weight"] = torch.ones(h, dtype=torch.bfloat16)
    sd2[f"mtp.{n_mtp - 1}.markov_head.embed.weight"] = (torch.randn((vocab, 64), generator=g) * 0.04).to(torch.bfloat16)
    sd2[f"mtp.{n_mtp - 1}.markov_head.head.weight"] = (torch.randn((vocab, 64), generator=g) * 0.04).to(torch.bfloat16)
    sd2[f"mtp.{n_mtp - 1}.confidence_head.proj.weight"] = (torch.randn((1, h + 64), generator=g) * 0.04).to(torch.bfloat16)

    save_file(sd1, str(root / "model-00001-of-00002.safetensors"))
    save_file(sd2, str(root / "model-00002-of-00002.safetensors"))
    wmap = {k: "model-00001-of-00002.safetensors" for k in sd1}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in sd2})
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}, indent=1))
    return cfg, {**sd1, **sd2}


class DeepSeekV41AdapterTests(unittest.TestCase):
    def test_pack_hf_stream_and_qngram_vq4(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "hf"
            src.mkdir()
            _, raw_sd = build_synthetic_deepseek_v41(src)

            out_hf = Path(td) / "packed_hf"
            quantize_deepseek_v41_model(
                src, out_hf, dense_quant="shvq4_g32", expert_quant="shvq15_g128",
                head_quant="hq8_g32", ngram_quant="hf_stream", device="cpu",
            )
            hdr, _ = read_header(out_hf / "model.qwp")
            ts = hdr["tensors"]
            self.assertEqual(hdr["provenance"]["model_id"], "deepseek_v41")
            # Check 3D fused expert slab layout for ColdExpertStreamer
            gu = ts["model.layers.0.mlp.experts.gate_up_proj"]
            self.assertEqual(gu["shape"], [32, 256, 256])
            self.assertEqual(gu["experts"], 32)
            self.assertEqual(gu["hq4_off"] % 16384, 0)
            self.assertGreater(gu["e_hq4"], 0)
            # Check shared-KV fused_in_proj row counts (L0: SWA-only, L1: ratio=2, L2: ratio=1, L3: consumer)
            self.assertEqual(ts["model.layers.0.self_attn.fused_in_proj.weight"]["shape"], [128, 256])
            self.assertEqual(ts["model.layers.1.self_attn.fused_in_proj.weight"]["shape"], [256, 256])
            self.assertEqual(ts["model.layers.2.self_attn.fused_in_proj.weight"]["shape"], [192, 256])
            self.assertEqual(ts["model.layers.3.self_attn.fused_in_proj.weight"]["shape"], [128, 256])
            self.assertIn("model.layers.1.self_attn.indexer.wk.weight", ts)
            self.assertNotIn("model.layers.3.self_attn.indexer.wk.weight", ts)
            self.assertIn("model.layers.3.self_attn.indexer.wq_b.weight", ts)
            self.assertIn("model.layers.0.mlp.gate.e_score_correction_bias_vl", ts)
            self.assertIn("model.layers.0.engram.qk_weight", ts)
            self.assertIn("vision.image_start", ts)
            # Check exact hc_*_scale folding and engram q*k folding
            with (out_hf / "model.qwp").open("rb") as f:
                e_mhc = ts["model.layers.0.mhc_attn.weight"]
                f.seek(e_mhc["raw_off"])
                got_mhc = np.frombuffer(f.read(24 * 1024 * 4), dtype="<f4").reshape(24, 1024)
                want_mhc = raw_sd["layers.0.hc_attn_fn"].numpy().copy()
                want_mhc[0:4] *= 0.5; want_mhc[4:8] *= 0.25; want_mhc[8:] *= 0.75
                np.testing.assert_allclose(got_mhc, want_mhc, rtol=0, atol=1e-6)
                e_qk = ts["model.layers.0.engram.qk_weight"]
                f.seek(e_qk["raw_off"])
                got_qk = np.frombuffer(f.read(4 * 256 * 4), dtype="<f4").reshape(4, 256)
                np.testing.assert_allclose(got_qk, np.full((4, 256), 3.0, dtype=np.float32), atol=1e-6)
            # Check DSpark pack & Engram hf_stream router
            dhdr, _ = read_header(out_hf / "dspark.qwp")
            self.assertIn("dspark.main_proj.weight", dhdr["tensors"])
            self.assertEqual(dhdr["tensors"]["dspark.layers.0.mlp.experts.gate_up_proj"]["experts"], 32)
            er = json.loads((out_hf / "engram_router.json").read_text())
            self.assertEqual(er["tables"]["0"]["format"], "hf_fp8_e8m0")
            self.assertEqual(er["tables"]["2"]["rows"], 544)

            # Verify pack.py _ADAPTERS dispatch + QNGRAM v3 VQ4_G32 multi-layer packing
            out_vq = Path(td) / "packed_vq4"
            quantize_model(src, out_vq, dense_quant="hq8_g32", expert_quant="hq4_g32_m5", ngram_quant="vq4_g32")
            er_vq = json.loads((out_vq / "engram_router.json").read_text())
            self.assertEqual(er_vq["tables"]["0"]["format"], "qngram")
            self.assertEqual(er_vq["tables"]["2"]["dtype"], 4)
            audit_ngram_bin(out_vq / "engram_l0.bin")
            audit_ngram_bin(out_vq / "engram_l2.bin")

    def test_wave2_hq4a8_swar_wo_a_pin_and_dspark_only(self):
        rng = np.random.default_rng(17)
        w = (rng.standard_normal((32, 256)) * 0.05).astype(np.float32)
        hq_blk, _ = quant_hq_blocks(w, bits=4, group=256, is_m5=False, rotate=True)
        hq_ref = dequant_hq_blocks(hq_blk, bits=4, group=256, is_m5=False)
        t16 = quant_f32_to_tile16_hq4a8(w, group_size=256)
        t16_dq = dequant_tile16_w4a8(t16, 32, 256, 256, rotated=True)
        np.testing.assert_array_equal(t16_dq, hq_ref)

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "hf"
            src.mkdir()
            build_synthetic_deepseek_v41(src)

            out_full = Path(td) / "wave2_full"
            quantize_deepseek_v41_model(
                src, out_full,
                dense_quant="hq4a8_g64", expert_quant="shvq15_g128",
                head_quant="hq8_g32", ngram_quant="hf_stream",
                dspark_dense_quant="hq4a8_g64", dspark_expert_quant="swar3_g64",
                dspark_expert_down_quant="swar3_g64", dspark_markov_w2_quant="hq8_g32",
                device="auto",
            )
            hdr, _ = audit_pack(out_full / "model.qwp")
            ts = hdr["tensors"]
            self.assertEqual(ts["model.layers.0.self_attn.fused_in_proj.weight"]["hq"], {"bits": 4, "group": 64, "vq": "hq4a8"})
            self.assertEqual(ts["model.layers.0.self_attn.wo_a.weight"]["hq"], {"bits": 4, "group": 32, "vq": "shvq1"})
            self.assertEqual(ts["model.layers.0.mlp.shared_experts.gate_proj.weight"]["hq"], {"bits": 4, "group": 64, "vq": "hq4a8"})

            dhdr, _ = audit_pack(out_full / "dspark.qwp")
            dts = dhdr["tensors"]
            self.assertEqual(dts["dspark.main_proj.weight"]["hq"], {"bits": 4, "group": 64, "vq": "hq4a8"})
            self.assertEqual(dts["dspark.layers.0.self_attn.wo_a.weight"]["hq"], {"bits": 4, "group": 32, "vq": "shvq1"})
            gu = dts["dspark.layers.0.mlp.experts.gate_up_proj"]
            dn = dts["dspark.layers.0.mlp.experts.down_proj"]
            self.assertEqual(gu["hq"], {"bits": 3, "group": 64, "vq": "swar1"})
            self.assertEqual(gu["e_hq4"], swar_slab_bytes(3, 256, 256))
            self.assertEqual(dn["hq"], {"bits": 3, "group": 64, "vq": "swar1"})
            self.assertEqual(dn["e_hq4"], swar_slab_bytes(3, 256, 128))

            out_ds = Path(td) / "wave2_ds_only"
            quantize_deepseek_v41_dspark_only(
                src, out_ds, out_full,
                dspark_dense_quant="hq4a8_g64",
                dspark_expert_quant="shvq2_g64",
                dspark_expert_down_quant="swar3_g64",
                dspark_markov_w2_quant="hq8_g32",
                device="auto",
            )
            self.assertEqual((out_ds / "model.qwp").stat().st_ino, (out_full / "model.qwp").stat().st_ino)
            dhdr2, _ = audit_pack(out_ds / "dspark.qwp")
            self.assertEqual(dhdr2["tensors"]["dspark.layers.0.self_attn.wo_a.weight"]["hq"], {"bits": 4, "group": 32, "vq": "shvq1"})
            self.assertEqual(dhdr2["tensors"]["dspark.layers.0.mlp.experts.gate_up_proj"]["hq"], {"bits": 2, "group": 64, "vq": "shvq1"})
            self.assertEqual(dhdr2["tensors"]["dspark.layers.0.mlp.experts.down_proj"]["hq"], {"bits": 3, "group": 64, "vq": "swar1"})


if __name__ == "__main__":
    unittest.main()
