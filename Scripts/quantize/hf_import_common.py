"""Shared QWP1 writer, safetensors reader, and normalization helpers for HF INT4/INT8 importers."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np

from pack import Q4G_ALIGNMENT, resolve_assets_dir
from pack_ngram import NGRAM_BIN_NAME, PLE_LOCATION_NAME, copy_compat_assets, resolve_tokenizer_dir

MAGIC = b"QWP1"
EXPERT_PROJ_RE = re.compile(r"^(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)$")
SWITCH_MLP_RE = re.compile(r"^(.*\.mlp)\.switch_mlp\.(gate_proj|up_proj|down_proj)$")
QKV_RE = re.compile(r"^(.*\.self_attn)\.(q_proj|k_proj|v_proj)$")
RAW_SUBSTRS = (
    "embed_tokens",
    "norm",
    "A_log",
    "dt_bias",
    "conv1d",
    "block_inject_weight",
    "shared_expert_gate",
    "loop_gate",
    "visual.",
    "vision_tower.",
    "multi_modal_projector.",
    "k_scale",
    "v_scale",
)
F32_SUBSTRS = (".A_log", ".dt_bias", ".mhc_attn.", ".mhc_ffn.", "loop_gate")
AQ_KEEP_SUBSTRS = ("hyper_connection", "ple.key_proj", "ple.value_proj", "wo_a", "linear_o_group_proj", "kv_b_proj")
GDN_AB_SUFFIXES = (".linear_attn.in_proj_a", ".linear_attn.in_proj_b")
ZERO_CENTERED_RMSNORM_TYPES = {"qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"}
ZERO_CENTERED_RMSNORM_SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".self_attn.q_norm.weight",
    ".self_attn.k_norm.weight",
    ".language_model.norm.weight",
    ".model.norm.weight",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_base_name(name: str, keep_vision_tower: bool = False) -> str:
    if name.startswith("language_model.model."):
        name = "model.language_model." + name[len("language_model.model."):]
    elif name.startswith("language_model.lm_head"):
        name = "lm_head" + name[len("language_model.lm_head"):]
    elif name.startswith("vision_tower."):
        prefix = "model.vision_tower." if keep_vision_tower else "model.visual."
        name = prefix + name[len("vision_tower."):]
    elif name.startswith("multi_modal_projector."):
        name = "model.multi_modal_projector." + name[len("multi_modal_projector."):]
    return name


def is_raw_base(name: str) -> bool:
    if name.endswith((".k_scale", ".v_scale", ".weight_shape", ".mlp.gate", ".mlp.gate.weight")):
        return True
    return any(tok in name for tok in RAW_SUBSTRS)


def is_f32_base(name: str) -> bool:
    return any(tok in name for tok in F32_SUBSTRS)


def is_ple_embedding_key(name: str) -> bool:
    return "ple_embedding" in name or "ngram_embedding" in name


def safe_offset_from_bias(scales_f32: np.ndarray, biases_f32: np.ndarray) -> np.ndarray:
    out = np.zeros_like(biases_f32, dtype=np.float32)
    nz = np.abs(scales_f32) > 0
    out[nz] = biases_f32[nz] / scales_f32[nz]
    return out


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u = a.view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return np.ascontiguousarray(((u + rounding) >> np.uint32(16)).astype(np.uint16))


def _tensor_to_np(t: Any) -> np.ndarray:
    try:
        import torch

        if isinstance(t, torch.Tensor):
            t = t.detach().cpu()
            if t.dtype == torch.bfloat16:
                return np.ascontiguousarray(t.float().numpy())
            return np.ascontiguousarray(t.numpy())
    except ImportError:
        pass
    return np.ascontiguousarray(t)


def should_subtract_unit_rmsnorm(reader: ShardReader, cfg: dict[str, Any], keys: list[str]) -> bool:
    model_types = {cfg.get("model_type"), (cfg.get("text_config") or {}).get("model_type")}
    if not (model_types & ZERO_CENTERED_RMSNORM_TYPES):
        return False
    probe = next(
        (k for k in keys if k.endswith(".input_layernorm.weight") and ".visual." not in k and "vision_tower." not in k),
        None,
    )
    if probe is None:
        return False
    return float(reader.get(probe).astype(np.float32).mean()) > 0.5


def is_zero_centered_rmsnorm_key(norm: str) -> bool:
    if ".linear_attn." in norm or ".visual." in norm or "vision_tower." in norm:
        return False
    return norm == "model.norm.weight" or norm.endswith(ZERO_CENTERED_RMSNORM_SUFFIXES)


def copy_pack_assets(
    source: Path,
    staging: Path,
    reuse_ngram_from: Path | None,
    geometry_digest_from: Path | None,
    prov: dict[str, Any],
) -> None:
    manifest: dict[str, Any] = {}
    for src in sorted(source.iterdir()):
        if not src.is_file() or src.name.startswith(".") or src.name.endswith((".safetensors", ".index.json")):
            continue
        shutil.copyfile(src, staging / src.name)
        manifest[src.name] = {"sha256": sha256_file(src), "bytes": src.stat().st_size}
    tok_dir = resolve_tokenizer_dir(source)
    if tok_dir != source:
        copy_compat_assets(tok_dir, staging, manifest, sha256_file)
    if not (staging / "chat_template.jinja").is_file() and geometry_digest_from is not None:
        ref_assets = resolve_assets_dir(Path(geometry_digest_from))
        ref_tpl = ref_assets / "chat_template.jinja"
        if ref_tpl.is_file():
            shutil.copyfile(ref_tpl, staging / "chat_template.jinja")
            manifest["chat_template.jinja"] = {
                "sha256": sha256_file(staging / "chat_template.jinja"),
                "bytes": (staging / "chat_template.jinja").stat().st_size,
            }
    if reuse_ngram_from is not None:
        reuse_assets = resolve_assets_dir(Path(reuse_ngram_from))
        loc_src = reuse_assets / PLE_LOCATION_NAME
        if loc_src.is_file():
            loc_dst = staging / PLE_LOCATION_NAME
            shutil.copyfile(loc_src, loc_dst)
            manifest[PLE_LOCATION_NAME] = {"sha256": sha256_file(loc_dst), "bytes": loc_dst.stat().st_size}
        ng_src = reuse_assets / NGRAM_BIN_NAME
        if ng_src.is_file():
            ng_dst = staging / NGRAM_BIN_NAME
            os.link(ng_src, ng_dst)
            rmf_path = reuse_assets / "manifest.json"
            rmf = json.loads(rmf_path.read_text()).get(NGRAM_BIN_NAME, {}) if rmf_path.is_file() else {}
            manifest[NGRAM_BIN_NAME] = {"sha256": rmf.get("sha256") or sha256_file(ng_dst), "bytes": ng_dst.stat().st_size}
            for key in ("version", "dtype", "row_bytes"):
                if rmf.get(key) is not None:
                    manifest[NGRAM_BIN_NAME][key] = rmf[key]
    manifest_path = staging / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True))
    prov["assets_dir"] = "."
    prov["assets_manifest_sha256"] = sha256_file(manifest_path)


def run_staged_import(
    source: Path,
    destination: Path,
    prov: dict[str, Any],
    reuse_ngram_from: Path | None,
    geometry_digest_from: Path | None,
    body_fn: Callable[[QWP1Writer], None],
) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as tmp:
        staging = Path(tmp) / "model"
        staging.mkdir(parents=True, exist_ok=True)
        copy_pack_assets(source, staging, reuse_ngram_from, geometry_digest_from, prov)
        weights = staging / "model.qwp"
        writer = QWP1Writer(weights, prov)
        body_fn(writer)
        writer.close()
        from verify import audit_pack

        audit_pack(weights)
        (staging / "model.qwp.sha256").write_text(f"{sha256_file(weights)}  model.qwp\n")
        if destination.exists():
            raise FileExistsError(f"Output already exists: {destination}")
        staging.rename(destination)
    return {"counts": writer.counts, "out": str(destination)}


class ShardReader:
    def __init__(self, source: Path):
        self.source = source
        idx_path = source / "model.safetensors.index.json"
        if idx_path.is_file():
            self.weight_map: dict[str, str] = json.loads(idx_path.read_text())["weight_map"]
        else:
            st = source / "model.safetensors"
            if not st.is_file():
                raise FileNotFoundError(f"No safetensors index or file in {source}")
            from safetensors import safe_open

            with safe_open(str(st), framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        self._handles: dict[str, Any] = {}

    def get(self, key: str) -> np.ndarray:
        from safetensors import safe_open

        shard = self.weight_map[key]
        h = self._handles.get(shard)
        if h is None:
            if len(self._handles) >= 6:
                oldest = next(iter(self._handles))
                self._handles.pop(oldest)
            h = safe_open(str(self.source / shard), framework="pt", device="cpu")
            self._handles[shard] = h
        return _tensor_to_np(h.get_tensor(key))

    def has(self, key: str) -> bool:
        return key in self.weight_map


class QWP1Writer:
    def __init__(self, out_path: Path, provenance: dict[str, Any]):
        self.out_path = out_path
        self.provenance = dict(provenance)
        self.index: dict[str, dict[str, Any]] = {}
        self.counts: dict[str, int] = {}
        self._last_align = 256
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.out_path.open("wb")
        self._f.write(MAGIC + b"\0" * 8)
        self._pad_to(256)

    def _pad_to(self, alignment: int) -> int:
        off = self._f.tell()
        pad = (-off) % alignment
        if pad:
            self._f.write(b"\0" * pad)
            off += pad
        return off

    def write_raw(self, name: str, arr: np.ndarray, kind: str = "bf16") -> None:
        if name in self.index:
            raise ValueError(f"Duplicate tensor: {name}")
        off = self._pad_to(256)
        if kind == "bf16":
            data = _f32_to_bf16_u16(arr)
        elif kind == "f32":
            data = np.ascontiguousarray(arr, dtype="<f4")
        elif kind == "u8":
            data = np.ascontiguousarray(arr, dtype=np.uint8)
        else:
            raise ValueError(f"Unknown raw kind: {kind}")
        self._f.write(memoryview(data))
        self._last_align = 256
        self.index[name] = {"shape": list(arr.shape), "kind": kind, "raw_off": off}
        self.counts[kind] = self.counts.get(kind, 0) + 1

    def write_quant(
        self,
        name: str,
        shape: list[int] | tuple[int, ...],
        payload: np.ndarray,
        hq_meta: dict[str, Any],
        experts: int | None = None,
    ) -> None:
        if name in self.index:
            raise ValueError(f"Duplicate tensor: {name}")
        off = self._pad_to(Q4G_ALIGNMENT)
        buf = np.ascontiguousarray(payload, dtype=np.uint8)
        self._f.write(memoryview(buf))
        self._pad_to(Q4G_ALIGNMENT)
        self._last_align = Q4G_ALIGNMENT
        entry: dict[str, Any] = {"shape": list(shape), "hq4_off": off, "hq": dict(hq_meta)}
        if experts is not None:
            if buf.nbytes % experts != 0:
                raise ValueError(f"{name}: payload {buf.nbytes} not divisible by E={experts}")
            entry["experts"] = experts
            entry["e_hq4"] = buf.nbytes // experts
        self.index[name] = entry
        vq = hq_meta.get("vq", "hq")
        tag = f"{vq}_g{hq_meta['group']}" if vq in ("w4a8", "w8a8") else f"{vq}{hq_meta['bits']}_g{hq_meta['group']}"
        self.counts[tag] = self.counts.get(tag, 0) + 1

    def close(self) -> None:
        self._pad_to(self._last_align)
        header = json.dumps({"provenance": self.provenance, "tensors": self.index}, sort_keys=True).encode("utf-8")
        self._f.write(header)
        self._f.seek(4)
        self._f.write(len(header).to_bytes(8, "little"))
        self._f.close()
