"""Unit tests for Scripts/quantize/attach_rank1_adapter.py."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attach_rank1_adapter import attach_rank1_adapter  # noqa: E402
from verify import audit_pack, hash_region, planes, read_header  # noqa: E402


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr = {}
    body = bytearray()
    for name, (dtype, shape, payload) in sorted(tensors.items()):
        start = len(body)
        body.extend(payload)
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(body)]}
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(body))


def _bf16_bytes(vals: list[float]) -> bytes:
    out = bytearray()
    for v in vals:
        u32 = struct.unpack("<I", struct.pack("<f", v))[0]
        rounding = 0x7FFF + ((u32 >> 16) & 1)
        out.extend(struct.pack("<H", ((u32 + rounding) >> 16) & 0xFFFF))
    return bytes(out)


def _write_synthetic_qwp(pack_dir: Path, h: int = 128, q_dim: int = 128) -> Path:
    pack_dir.mkdir(parents=True, exist_ok=True)
    tensors_meta = {}
    qwp = pack_dir / "model.qwp"
    with qwp.open("wb") as wf:
        wf.write(b"QWP1")
        wf.write(b"\0" * 8)
        off = 12
        for name, shape in [
            ("model.language_model.embed_tokens.weight", [32, h]),
            ("model.language_model.layers.1.self_attn.q_proj.weight", [2 * q_dim, h]),
            ("model.language_model.layers.1.self_attn.o_proj.weight", [h, q_dim]),
        ]:
            pad = (-off) % 256
            if pad:
                wf.write(b"\0" * pad)
                off += pad
            nbytes = shape[0] * shape[1] * 2
            wf.write(bytes((i * 17) & 0xFF for i in range(nbytes)))
            tensors_meta[name] = {"shape": shape, "kind": "bf16", "raw_off": off}
            off += nbytes
        pad = (-off) % 256
        if pad:
            wf.write(b"\0" * pad)
            off += pad
        hdr_bytes = json.dumps({"provenance": {"model_id": "muse_glimmer"}, "tensors": tensors_meta}).encode("utf-8")
        wf.write(hdr_bytes)
        wf.seek(4)
        wf.write(len(hdr_bytes).to_bytes(8, "little"))
    audit_pack(qwp)
    (pack_dir / "config.json").write_text(json.dumps({"model_type": "muse_glimmer"}))
    return qwp


class AttachRank1AdapterTests(unittest.TestCase):
    def test_attach_preserves_base_bytes_and_roundtrips_bf16(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pack_dir = root / "pack"
            out_dir = root / "out"
            adapter_dir = root / "adapter"
            adapter_dir.mkdir()
            src_qwp = _write_synthetic_qwp(pack_dir, h=128, q_dim=128)
            old_hdr, _ = read_header(src_qwp)

            oa = _bf16_bytes([float(i % 7) * 0.125 for i in range(128)])
            ob = _bf16_bytes([float(i % 5) * -0.25 for i in range(128)])
            ga = _bf16_bytes([float(i % 3) * 0.5 for i in range(128)])
            gb = _bf16_bytes([float(i % 9) * 0.0625 for i in range(128)])
            _write_safetensors(
                adapter_dir / "adapter_model.safetensors",
                {
                    "base_model.model.language_model.layers.1.self_attn.o_proj.lora_A.weight": ("BF16", [1, 128], oa),
                    "base_model.model.language_model.layers.1.self_attn.o_proj.lora_B.weight": ("BF16", [128, 1], ob),
                    "base_model.model.language_model.layers.1.self_attn.gate_proj.lora_A.weight": ("BF16", [1, 128], ga),
                    "base_model.model.language_model.layers.1.self_attn.gate_proj.lora_B.weight": ("BF16", [128, 1], gb),
                },
            )
            (adapter_dir / "adapter_config.json").write_text(json.dumps({"r": 1, "lora_alpha": 2}))

            dst_qwp = attach_rank1_adapter(
                pack_dir,
                adapter_dir,
                out_dir=out_dir,
                name="thinkingless",
                source="Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless",
                source_revision="325052c2",
                default_efforts=("high", "xhigh"),
            )
            new_hdr, _ = audit_pack(dst_qwp)
            prov = new_hdr["provenance"]["rank1_adapter"]
            self.assertEqual(prov["name"], "thinkingless")
            self.assertEqual(prov["alpha"], 2.0)
            self.assertEqual(prov["rank"], 1)
            self.assertEqual(prov["default_efforts"], ["high", "xhigh"])
            self.assertEqual(len(new_hdr["tensors"]), len(old_hdr["tensors"]) + 4)

            with src_qwp.open("rb") as old_f, dst_qwp.open("rb") as new_f:
                for tname, old_entry in old_hdr["tensors"].items():
                    new_entry = new_hdr["tensors"][tname]
                    for key, length, _ in planes(old_entry):
                        self.assertEqual(hash_region(old_f, old_entry[key], length), hash_region(new_f, new_entry[key], length))
                for tname, want in [
                    ("model.language_model.layers.1.self_attn.o_proj.lora_A.weight", oa),
                    ("model.language_model.layers.1.self_attn.o_proj.lora_B.weight", ob),
                    ("model.language_model.layers.1.self_attn.gate_proj.lora_A.weight", ga),
                    ("model.language_model.layers.1.self_attn.gate_proj.lora_B.weight", gb),
                ]:
                    entry = new_hdr["tensors"][tname]
                    new_f.seek(entry["raw_off"])
                    self.assertEqual(new_f.read(len(want)), want)

    def test_rejects_bad_shape_and_rank_gt_1(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pack_dir = root / "pack"
            adapter_dir = root / "adapter"
            adapter_dir.mkdir()
            _write_synthetic_qwp(pack_dir, h=128, q_dim=128)
            _write_safetensors(
                adapter_dir / "adapter_model.safetensors",
                {
                    "base_model.model.language_model.layers.1.self_attn.o_proj.lora_A.weight": ("BF16", [1, 64], _bf16_bytes([0.0] * 64)),
                    "base_model.model.language_model.layers.1.self_attn.o_proj.lora_B.weight": ("BF16", [128, 1], _bf16_bytes([0.0] * 128)),
                },
            )
            with self.assertRaisesRegex(ValueError, "shape"):
                attach_rank1_adapter(pack_dir, adapter_dir, out_dir=root / "bad_shape")

            (adapter_dir / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 4}))
            with self.assertRaisesRegex(ValueError, "rank-1"):
                attach_rank1_adapter(pack_dir, adapter_dir, out_dir=root / "bad_rank")


if __name__ == "__main__":
    unittest.main()
