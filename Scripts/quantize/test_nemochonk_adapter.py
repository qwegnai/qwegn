"""Tests for NemoChonk / MistralLarge5 QWP1 packer adapter and verbatim u8 MXFP4 planes."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from safetensors.torch import save_file

from audit_release import audit_release
from nemochonk_adapter import (
    build_tekken_chat_template,
    normalize_nemochonk_config,
    parse_hybrid_pattern,
)
from pack import quantize_model
from verify import read_header


FULL_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"


def _make_mini_params() -> dict:
    return {
        "dim": 64,
        "n_layers": 5,
        "head_dim": 32,
        "hidden_dim": 128,
        "n_heads": 2,
        "n_kv_heads": 1,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": 128,
        "tied_embeddings": False,
        "max_position_embeddings": 1024,
        "nope": "nope",
        "dsa": {"topk": 16, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6},
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "routed_scale": 3.16,
            "expert_hidden_dim": 64,
            "num_shared_experts": 1,
            "expert_latent_dim": 32,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "router_bias_space": "score",
        },
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "spatial_merge_size": 2,
            "hidden_size": 32,
            "num_channels": 3,
            "image_size": 28,
            "max_image_size": 28,
            "patch_size": 14,
            "rope_theta": 10000.0,
        },
        "mtp": {"n_layers": 1, "depth": 3, "norm_strategy": "megatron", "shortcut_moe": True},
        "hybrid_layer_pattern": "M-*EM",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 32,
            "v_head_dim": 32,
            "conv_kernel_size": 4,
            "num_householder": 2,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"max_forget": 0.1},
            }
        },
    }


def _populate_mini_tensors(params: dict) -> tuple[dict[str, torch.Tensor], bytes, bytes]:
    g = torch.Generator().manual_seed(42)
    h, v, hd, nh_q, nh_kv = params["dim"], params["vocab_size"], params["head_dim"], params["n_heads"], params["n_kv_heads"]
    dense_i = params["hidden_dim"]
    gdp = params["gdp"]
    n_h, n_vh, qk_d, v_d, k_conv = gdp["num_householder"], gdp["n_v_heads"], gdp["qk_head_dim"], gdp["v_head_dim"], gdp["conv_kernel_size"]
    qk_c, v_c = gdp["n_qk_heads"] * qk_d, n_vh * v_d
    idx_h, idx_d = params["dsa"]["n_heads"], params["dsa"]["head_dim"]
    e, moe_i, lat = params["moe"]["num_experts"], params["moe"]["expert_hidden_dim"], params["moe"]["expert_latent_dim"]

    def bf(shape):
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.02).to(torch.bfloat16)

    def f32(shape):
        return torch.randn(shape, generator=g, dtype=torch.float32) * 0.05

    t: dict[str, torch.Tensor] = {
        "tok_embeddings.weight": bf((v, h)),
        "wide_residual_readout.read_logit": bf((3,)),
        "norm.weight": bf((h,)),
        "output.weight": bf((v, h)),
    }

    def add_conn(p: str):
        t[f"{p}.reader.read_logit"] = bf((3,))
        t[f"{p}.writer.write_logit"] = bf((3,))
        t[f"{p}.writer.discount.retention_logit"] = bf((3,))

    def add_gdp(p: str):
        t[f"{p}.attention.wq.weight"] = bf((qk_c, h))
        t[f"{p}.attention.wk.weight"] = bf((n_h * qk_c, h))
        t[f"{p}.attention.wv.weight"] = bf((n_h * v_c, h))
        t[f"{p}.attention.wo_gate.weight"] = bf((v_c, h))
        t[f"{p}.attention.q_conv1d.weight"] = bf((qk_c, k_conv))
        t[f"{p}.attention.k_conv1d.weight"] = bf((n_h * qk_c, k_conv))
        t[f"{p}.attention.v_conv1d.weight"] = bf((n_h * v_c, k_conv))
        t[f"{p}.attention.w_decay.weight"] = bf((n_vh, h))
        t[f"{p}.attention.w_beta.weight"] = bf((n_vh * n_h, h))
        t[f"{p}.attention.decay.A_log"] = bf((n_vh,))
        t[f"{p}.attention.decay.dt_bias"] = bf((n_vh,))
        t[f"{p}.attention.o_norm.weight"] = bf((v_c,))
        t[f"{p}.attention.wo.weight"] = bf((h, v_c))

    def add_smqa(p: str):
        t[f"{p}.attention.wq.weight"] = bf((nh_q * hd, h))
        t[f"{p}.attention.wq.qscale_weight"] = f32((nh_q * hd, h // 32))
        t[f"{p}.attention.wk.weight"] = bf((nh_kv * hd, h))
        t[f"{p}.attention.wv.weight"] = bf((nh_kv * hd, h))
        t[f"{p}.attention.wo.weight"] = bf((h, nh_q * hd))
        t[f"{p}.attention.indexer.q_input_norm.weight"] = bf((h,))
        t[f"{p}.attention.indexer.q_input_norm.bias"] = bf((h,))
        t[f"{p}.attention.indexer.wq_b.weight"] = bf((idx_h * idx_d, h))
        t[f"{p}.attention.indexer.wq_b.qscale_weight"] = f32((idx_h * idx_d, h // 32))
        t[f"{p}.attention.indexer.wk.weight"] = bf((idx_d, h))
        t[f"{p}.attention.indexer.weights_proj.weight"] = bf((idx_h, h))
        t[f"{p}.attention.indexer.k_norm.weight"] = bf((idx_d,))
        t[f"{p}.attention.indexer.k_norm.bias"] = bf((idx_d,))

    def add_moe(p: str, sc_logit: bool):
        if sc_logit:
            t[f"{p}.shortcut_moe_reader.read_logit"] = bf((3,))
        t[f"{p}.shortcut_moe_pre_norm.weight"] = bf((h,))
        t[f"{p}.gate.weight"] = bf((e, h))
        t[f"{p}.router_biases"] = f32((e,))
        t[f"{p}.routed_expert_down_proj.weight"] = bf((lat, h))
        t[f"{p}.routed_expert_norm.weight"] = bf((lat,))
        t[f"{p}.routed_expert_up_proj.weight"] = bf((h, lat))
        t[f"{p}.shared_experts.w1.weight"] = bf((moe_i, h))
        t[f"{p}.shared_experts.w2.weight"] = bf((h, moe_i))
        for ei in range(e):
            t[f"{p}.experts.{ei}.w1.weight"] = torch.randint(0, 256, (moe_i, lat // 2), generator=g, dtype=torch.uint8)
            t[f"{p}.experts.{ei}.w1.weight_scale"] = torch.randint(100, 140, (moe_i, lat // 32), generator=g, dtype=torch.uint8)
            t[f"{p}.experts.{ei}.w2.weight"] = torch.randint(0, 256, (lat, moe_i // 2), generator=g, dtype=torch.uint8)
            t[f"{p}.experts.{ei}.w2.weight_scale"] = torch.randint(100, 140, (lat, moe_i // 32), generator=g, dtype=torch.uint8)

    # Pattern "M-*EM": layers.0 (GDP) + layers.1 (Dense), layers.2 (*E SMQA+MoE), layers.4 (GDP none)
    add_conn("layers.0.attention_connection")
    t["layers.0.attention_norm.weight"] = bf((h,))
    add_gdp("layers.0")
    add_conn("layers.1.ffn_connection")
    t["layers.1.ffn_norm.weight"] = bf((h,))
    t["layers.1.ffn.ffn.w1.weight"] = bf((dense_i, h))
    t["layers.1.ffn.ffn.w1.qscale_weight"] = f32((dense_i, h // 32))
    t["layers.1.ffn.ffn.w2.weight"] = bf((h, dense_i))

    add_conn("layers.2.attention_connection")
    t["layers.2.attention_norm.weight"] = bf((h,))
    add_smqa("layers.2")
    add_conn("layers.2.ffn_connection")
    t["layers.2.ffn_norm.weight"] = bf((h,))
    add_moe("layers.2", True)

    add_conn("layers.4.attention_connection")
    t["layers.4.attention_norm.weight"] = bf((h,))
    add_gdp("layers.4")

    # MTP
    t["mtp_norm_e.weight"] = bf((h,))
    t["mtp_norm_h.weight"] = bf((h,))
    t["mtp_norm.weight"] = bf((h,))
    t["mtp_linear.weight"] = bf((h, 2 * h))
    t["mtp_layers.0.attention_norm.weight"] = bf((h,))
    t["mtp_layers.0.ffn_norm.weight"] = bf((h,))
    add_smqa("mtp_layers.0")
    add_moe("mtp_layers.0", False)

    # Pixtral
    vd, vm = 32, 64
    t["vision_encoder.patch_conv.weight"] = bf((vd, 3, 14, 14))
    t["vision_encoder.ln_pre.weight"] = bf((vd,))
    t["vision_encoder.transformer.layers.0.attention_norm.weight"] = bf((vd,))
    t["vision_encoder.transformer.layers.0.attention.wq.weight"] = bf((vd, vd))
    t["vision_encoder.transformer.layers.0.attention.wk.weight"] = bf((vd, vd))
    t["vision_encoder.transformer.layers.0.attention.wv.weight"] = bf((vd, vd))
    t["vision_encoder.transformer.layers.0.attention.wo.weight"] = bf((vd, vd))
    t["vision_encoder.transformer.layers.0.ffn_norm.weight"] = bf((vd,))
    t["vision_encoder.transformer.layers.0.feed_forward.w1.weight"] = bf((vm, vd))
    t["vision_encoder.transformer.layers.0.feed_forward.w2.weight"] = bf((vd, vm))
    t["vision_encoder.transformer.layers.0.feed_forward.w3.weight"] = bf((vm, vd))
    t["pre_mm_projector_norm.weight"] = bf((vd,))
    t["patch_merger.merging_layer.weight"] = bf((vd, 4 * vd))
    t["vision_language_adapter.w_in.weight"] = bf((h, vd))
    t["vision_language_adapter.w_out.weight"] = bf((h, h))

    exp_w1_bytes = torch.cat([t[f"layers.2.experts.{ei}.w1.weight"].unsqueeze(0) for ei in range(e)], dim=0).numpy().tobytes()
    exp_s1_bytes = torch.cat([t[f"layers.2.experts.{ei}.w1.weight_scale"].unsqueeze(0) for ei in range(e)], dim=0).numpy().tobytes()
    return t, exp_w1_bytes, exp_s1_bytes


class TestNemoChonkAdapter(unittest.TestCase):
    def test_parse_72_layer_hybrid_pattern(self):
        blocks = parse_hybrid_pattern(FULL_PATTERN)
        assert len(blocks) == 40
        assert sum(1 for b in blocks if b.attn_kind == "full_attention") == 8
        assert sum(1 for b in blocks if b.attn_kind == "linear_attention") == 32
        assert sum(1 for b in blocks if b.ffn_kind == "dense") == 4
        assert sum(1 for b in blocks if b.ffn_kind == "moe") == 28
        assert sum(1 for b in blocks if b.ffn_kind == "none") == 8
        assert [(b.attn_src, b.ffn_src) for b in blocks[:4]] == [(0, 1), (2, 3), (4, None), (5, 5)]
        assert [(b.attn_src, b.ffn_src) for b in blocks[-3:]] == [(66, 66), (68, 69), (70, 71)]

    def test_pack_and_audit_nemochonk_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            src = tmp_path / "src"
            src.mkdir()
            params = _make_mini_params()
            (src / "params.json").write_text(json.dumps(params))
            (src / "tekken.json").write_text(json.dumps({"config": {"num_vocab_tokens": 128}, "vocab": []}))
            tensors, exp_w1_bytes, exp_s1_bytes = _populate_mini_tensors(params)
            shard_name = "consolidated-00001-of-00001.safetensors"
            save_file(tensors, str(src / shard_name))
            (src / "consolidated.safetensors.index.json").write_text(
                json.dumps({"weight_map": {k: shard_name for k in tensors}})
            )

            dst = tmp_path / "NemoChonk-Mini-QWP-Mixed"
            quantize_model(src, dst, dense_quant="hq8_g32")
            info = audit_release(dst, checkpoint=src)
            assert info["ok"] is True

            hdr, _ = read_header(dst / "model.qwp")
            assert hdr["provenance"]["quant_recorded"] == "dense_hq8_g32__expert_mxfp4_g32"
            tmap = hdr["tensors"]
            assert not any("qscale" in k for k in tmap)
            for k in (
                "lm_head.weight",
                "model.layers.0.gdp.wqkv_gate.weight",
                "model.layers.1.self_attn.qkv_proj.weight",
                "model.layers.1.self_attn.o_proj.weight",
            ):
                assert "hq4_off" in tmap[k], k
                assert tmap[k].get("hq") == {"bits": 8, "group": 32}, k

            w1_entry = tmap["model.layers.1.moe.experts.w1.weight"]
            s1_entry = tmap["model.layers.1.moe.experts.w1.weight_scale"]
            assert w1_entry["kind"] == "u8" and s1_entry["kind"] == "u8"
            with (dst / "model.qwp").open("rb") as f:
                f.seek(w1_entry["raw_off"])
                assert f.read(len(exp_w1_bytes)) == exp_w1_bytes
                f.seek(s1_entry["raw_off"])
                assert f.read(len(exp_s1_bytes)) == exp_s1_bytes

            cfg = normalize_nemochonk_config(params)
            assert cfg["image_token_id"] == 10
            assert cfg["image_break_token_id"] == 12
            assert cfg["num_hidden_layers"] == 3
            tpl = build_tekken_chat_template()
            assert "[TOOL_CALLS]" in tpl and "[THINK]" in tpl and "[INST]" in tpl
            assert "[MODEL_SETTINGS]" in tpl and "reasoning_effort" in tpl
            assert "[AVAILABLE_TOOLS]" in tpl
            assert "[CALL_ID]" not in tpl and "[TOOL_CONTENT]" not in tpl
            assert not tpl.rstrip().endswith("'[THINK]' -%}")

    def test_selective_tile16_and_basis_mix_rejection(self):
        from nemochonk_adapter import (
            _dense_spec_for,
            quantize_nemochonk_model,
            resolve_nemochonk_quant_specs,
            resolve_nemochonk_sensitive_spec,
        )

        with self.assertRaises(ValueError):
            resolve_nemochonk_sensitive_spec("w4a8_g64", "w4a8_g64", None, "hq8_g32")
        with self.assertRaises(ValueError):
            resolve_nemochonk_sensitive_spec("w4a8_g64", "w4a8_g64", None, "hq8a8_g64")
        with self.assertRaises(ValueError):
            resolve_nemochonk_sensitive_spec("hq4_g32", (4, 32, False), None, "w8a8_g64")
        with self.assertRaises(ValueError):
            resolve_nemochonk_sensitive_spec("swar3_g64", "swar3_g64", None, "w8a8_g64")
        with self.assertRaises(ValueError):
            resolve_nemochonk_quant_specs("hq4_g32_m5", None, "hq4_g32_m5")
        with self.assertRaises(ValueError):
            resolve_nemochonk_sensitive_spec("hq8_g32", (8, 32, False), None, "hq4_g32_m5")

        # Rotated Tile16, SWAR+HQ8A8, and BF16 reference are valid combinations.
        assert resolve_nemochonk_quant_specs("bf16", None, "bf16") == ("bf16", "bf16")
        assert resolve_nemochonk_sensitive_spec("bf16", "bf16", None, "hq8a8_g64") == ("hq8a8_g64", "hq8a8_g64")
        assert resolve_nemochonk_sensitive_spec("swar3_g64", "swar3_g64", None, "hq8a8_g64") == ("hq8a8_g64", "hq8a8_g64")
        assert resolve_nemochonk_sensitive_spec("hq4a8_g64", "hq4a8_g64", None, "hq8a8_g64") == ("hq8a8_g64", "hq8a8_g64")

        # Check SWAR role denylist and BF16 passthrough on _dense_spec_for without GPU encoding.
        buckets: dict[str, int] = {}
        bump = lambda k: buckets.__setitem__(k, buckets.get(k, 0) + 1)
        assert _dense_spec_for(torch.empty((64, 64)), "bf16", bump, name="lm_head.weight") == "bf16"
        assert _dense_spec_for(torch.empty((64, 64)), "swar3_g64", bump, name="model.layers.0.gdp.o_proj.weight") == "swar3_g64"
        assert _dense_spec_for(torch.empty((64, 64)), "swar3_g64", bump, name="model.layers.0.router.weight") == "bf16"
        assert buckets == {"bf16": 2, "dense": 1}

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            src = tmp_path / "src"
            src.mkdir()
            params = _make_mini_params()
            params["moe"]["expert_latent_dim"] = 64
            (src / "params.json").write_text(json.dumps(params))
            (src / "tekken.json").write_text(json.dumps({"config": {"num_vocab_tokens": 128}, "vocab": []}))
            tensors, _, _ = _populate_mini_tensors(params)
            shard_name = "consolidated-00001-of-00001.safetensors"
            save_file(tensors, str(src / shard_name))
            (src / "consolidated.safetensors.index.json").write_text(
                json.dumps({"weight_map": {k: shard_name for k in tensors}})
            )

            dst = tmp_path / "NemoChonk-Mini-QWP_4"
            quantize_nemochonk_model(
                src, dst,
                dense_quant="hq4a8_g64", sensitive_quant="hq8a8_g64",
                head_quant="hq8a8_g64", mtp_quant="hq4a8_g64",
            )
            hdr, _ = read_header(dst / "model.qwp")
            assert hdr["provenance"]["quant_recorded"] == (
                "dense_hq4a8_g64_sens_hq8a8_g64__expert_mxfp4_g32__head_hq8a8_g64__mtp_hq4a8_g64"
            )
            tmap = hdr["tensors"]
            assert tmap["lm_head.weight"]["hq"] == {"bits": 8, "group": 64, "vq": "hq8a8"}
            for k in (
                "model.layers.0.gdp.wqkv_gate.weight",
                "model.layers.0.gdp.o_proj.weight",
                "model.layers.0.mlp.w1.weight",
                "model.layers.1.moe.shared.w1.weight",
                "mtp.linear.weight",
                "mtp.0.self_attn.qkv_proj.weight",
                "mtp.0.moe.shared.w1.weight",
            ):
                assert tmap[k]["hq"] == {"bits": 4, "group": 64, "vq": "hq4a8"}, (k, tmap[k].get("hq"))
            for k in (
                "model.layers.1.self_attn.qkv_proj.weight",
                "model.layers.1.self_attn.o_proj.weight",
                "model.layers.1.self_attn.indexer.wq_b.weight",
                "model.layers.1.moe.routed_down_proj.weight",
                "model.layers.1.moe.routed_up_proj.weight",
            ):
                assert tmap[k]["hq"] == {"bits": 8, "group": 64, "vq": "hq8a8"}, (k, tmap[k].get("hq"))
            assert tmap["model.layers.1.moe.experts.w1.weight"]["kind"] == "u8"

            dst_bf16 = tmp_path / "NemoChonk-Mini-BF16"
            quantize_nemochonk_model(src, dst_bf16, dense_quant="bf16", sensitive_quant="bf16")
            hdr_bf16, _ = read_header(dst_bf16 / "model.qwp")
            assert hdr_bf16["provenance"]["quant_recorded"] == "dense_bf16_sens_bf16__expert_mxfp4_g32"
            assert hdr_bf16["tensors"]["lm_head.weight"]["kind"] == "bf16"
            assert hdr_bf16["tensors"]["model.layers.1.self_attn.qkv_proj.weight"]["kind"] == "bf16"
            assert hdr_bf16["tensors"]["model.layers.1.moe.experts.w1.weight"]["kind"] == "u8"


if __name__ == "__main__":
    unittest.main()
