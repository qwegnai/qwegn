"""Unit tests for Qwen4 / Qwen4-MoE packer generalizations (`head_dim=128`, `tokenizer-compat/`)."""
import json, struct, sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "oracle"))

from emit_pack_identity import MODEL_ID, geo_v2  # noqa: E402
from pack_ngram import (  # noqa: E402
    audit_ngram_bin,
    build_ngram_bin,
    is_ple_ngram,
    resolve_tokenizer_dir,
    scan_ple_and_router,
    write_ple_location_file,
)


def _write_st(path: Path, tensors: dict) -> None:
    hdr = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        lo = len(body)
        body.extend(raw)
        hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [lo, len(body)]}
    hb = json.dumps(hdr).encode()
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(body))


class Qwen4PackTests(unittest.TestCase):
    def test_ngram_head_dim_128_unsharded_and_i32_router(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            rows, dim = 64, 128
            bf16 = struct.pack(f"<{rows * dim}H", *([0x3C00 + (i % 64) for i in range(rows * dim)]))
            st_p = src / "model.safetensors"
            k_emb = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
            k_mul = "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"
            k_off = "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"
            k_voc = "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"
            _write_st(st_p, {
                k_emb: ("BF16", [rows, dim], bf16),
                k_mul: ("I32", [2], struct.pack("<2i", 11, 13)),
                k_off: ("I32", [2], struct.pack("<2i", 0, 32)),
                k_voc: ("I32", [2], struct.pack("<2i", 31, 29)),
            })
            self.assertTrue(is_ple_ngram(k_emb))
            exp = {k_emb: [rows, dim], k_mul: [2], k_off: [2], k_voc: [2]}
            shards, rconst = scan_ple_and_router([st_p], {st_p: list(exp)}, exp, src)
            self.assertEqual(shards[0]["row_bytes"], dim * 2)
            self.assertEqual(rconst[k_mul]["values"], [11, 13])
            loc = write_ple_location_file(shards, src / "ple_ngram_locations.json", router_constants=rconst)
            self.assertEqual(loc["row_bytes"], 256)
            out_bin = src / "ngram.bin"
            meta = build_ngram_bin(shards, src, out_bin, quant="q8", device="cpu")
            self.assertEqual(meta["row_bytes"], 136)
            audit = audit_ngram_bin(out_bin)
            self.assertEqual(audit["embeddingDim"], 128)
            self.assertEqual(audit["entryCount"], rows)

    def test_tokenizer_compat_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            compat = src / "tokenizer-compat"
            compat.mkdir()
            (compat / "tokenizer.json").write_text("{}")
            self.assertEqual(resolve_tokenizer_dir(src), compat)
        self.assertEqual(MODEL_ID["qwen4_moe_text"], "qwen4-moe")
        g = geo_v2({
            "model_type": "qwen4_moe_text", "hidden_size": 2048, "vocab_size": 248320,
            "num_hidden_layers": 4, "num_attention_heads": 16, "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6, "max_position_embeddings": 32768, "eos_token_id": 248044,
            "rope_parameters": {"rope_theta": 10000000},
        })
        self.assertIn("layer_kinds=LLLF|", g)
        self.assertIn("|hd=256|qgate=1|", g)
        self.assertIn("|idx=4,1,256,2048,4|", g)
        self.assertIn("|moe=512,10,512,512,-|", g)

    def test_emit_pack_identity_aliases(self):
        g = geo_v2({
            "model_type": "qwen4_moe_text", "hidden_size": 2048, "vocab_size": 248320,
            "num_hidden_layers": 4, "num_attention_heads": 16, "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6, "max_position_embeddings": 32768, "eos_token_id": 248044,
            "index_n_heads": 8, "index_head_dim": 128, "index_topk": 1024, "index_kpool": 8,
            "rope_parameters": {"rope_theta": 10000000},
        })
        self.assertIn("|idx=8,1,128,1024,8|", g)

    def test_emit_pack_identity_qwen4_mtp_and_dense_non_qsa(self):
        base = {
            "model_type": "qwen4_moe_text", "hidden_size": 2048, "vocab_size": 248320,
            "num_hidden_layers": 4, "num_attention_heads": 16, "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6, "max_position_embeddings": 32768, "eos_token_id": 248044,
            "rope_parameters": {"rope_theta": 10000000},
        }
        g_num = geo_v2({**base, "num_mtp_layers": 2})
        self.assertIn("|mtp=2,0|", g_num)
        g_block = geo_v2({**base, "mtp": {"num_hidden_layers": 3}})
        self.assertIn("|mtp=3,0|", g_block)
        g_parent = geo_v2(base, parent_mt="qwen4_moe", parent_cfg={"num_mtp_layers": 1})
        self.assertIn("|mtp=1,0|", g_parent)
        g_parent_block = geo_v2(base, parent_mt="qwen4_moe", parent_cfg={"mtp": {"num_hidden_layers": 2}})
        self.assertIn("|mtp=2,0|", g_parent_block)
        # Explicit 0 on higher-precedence key must override lower-precedence block.
        g_zero = geo_v2({**base, "num_mtp_layers": 0, "mtp": {"num_hidden_layers": 2}})
        self.assertIn("|mtp=0,0|", g_zero)
        # Dense Qwen4 without QSA emits dense intermediate, no moe, and zeroed idx.
        g_dense = geo_v2({
            "model_type": "qwen4_text", "hidden_size": 4096, "vocab_size": 248320,
            "num_hidden_layers": 4, "num_attention_heads": 24, "num_key_value_heads": 4,
            "enable_qwen4_qsa": False, "num_mtp_layers": 1,
            "rms_norm_eps": 1e-6, "max_position_embeddings": 262144, "eos_token_id": 248044,
            "rope_parameters": {"rope_theta": 10000000},
        })
        self.assertIn("model_type=qwen4_text|", g_dense)
        self.assertIn("|idx=0,0,0,0,0|", g_dense)
        self.assertIn("|moe=0,0,0,0,-|", g_dense)
        self.assertIn("|mtp=1,0|", g_dense)


if __name__ == "__main__":
    unittest.main()
