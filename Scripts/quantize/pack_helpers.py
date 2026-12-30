"""Shared helper routines extracted from pack.py to stay under the 800-line ceiling (Law 20)."""
import hashlib
import json
import re
from pathlib import Path
import numpy as np

from hq4 import GROUP, dequant_hq4_g32_m5, quant_hq4_g32_m5
from pack_ngram import NGRAM_BIN_NAME, PLE_LOCATION_NAME

FLAT_ROOT_MARKERS = ("config.json", NGRAM_BIN_NAME, PLE_LOCATION_NAME)
HQ8_DENY = re.compile(r"\.experts\.|ngram_embedding|linear_attn\.in_proj_(qkv|z)\.|^mtp\.")
HQ8_DENSE_SUFFIXES = (
    ".linear_attn.out_proj.weight", ".linear_attn.in_proj_a.weight", ".linear_attn.in_proj_b.weight",
    ".self_attn.q_proj.weight", ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight", ".self_attn.o_proj.weight",
    ".self_attn.indexer.index_qk_proj.weight", ".ple.key_proj.weight", ".ple.value_proj.weight",
)

GEOMETRY = dict(hidden=5120, vocab=248320, intermediate=17408, num_layers=64,
                q_heads=24, kv_heads=4, head_dim=256, gdn_qkv_channels=10240,
                gdn_v_heads=48)


def resolve_assets_dir(root: Path) -> Path:
    """Resolve flat vs assets/ directory for a model root."""
    for name in FLAT_ROOT_MARKERS:
        if (root / name).is_file():
            return root
    return root / "assets"


def hq8_target(name: str) -> bool:
    return not HQ8_DENY.search(name) and name.endswith(HQ8_DENSE_SUFFIXES)


def geometry_hash_string() -> str:
    g = GEOMETRY
    return (f"qwg-geo-v1:{g['hidden']}|{g['vocab']}|{g['intermediate']}|"
            f"{g['num_layers']}|{g['q_heads']}|{g['kv_heads']}|"
            f"{g['head_dim']}|{g['gdn_qkv_channels']}|{g['gdn_v_heads']}")


def quant_q4g(w: np.ndarray) -> np.ndarray:
    return quant_hq4_g32_m5(w)


def dequant_q4g(blocks: np.ndarray) -> np.ndarray:
    return dequant_hq4_g32_m5(blocks)


def quant_q8_0(w: np.ndarray):
    N, K = w.shape
    g = w.reshape(N, K // GROUP, GROUP)
    amax = np.abs(g).max(-1, keepdims=True).clip(1e-8)
    scale = amax / 127.0
    q = np.rint(g / scale).clip(-127, 127).astype(np.int8)
    return q.reshape(N, K), scale[..., 0].astype(np.float16)


def dequant_q8_0(q, scale):
    N, K = q.shape
    return (q.astype(np.float32).reshape(N, K // GROUP, GROUP)
            * scale.astype(np.float32)[:, :, None]).reshape(N, K)


def as_bf16_u16(arr) -> np.ndarray:
    import torch
    if isinstance(arr, torch.Tensor):
        return arr.detach().to(torch.bfloat16).view(torch.uint16).cpu().numpy()
    return torch.from_numpy(np.ascontiguousarray(arr)).to(torch.bfloat16).view(torch.uint16).numpy()


def as_f32(arr) -> np.ndarray:
    import torch
    if isinstance(arr, torch.Tensor):
        return np.ascontiguousarray(arr.detach().to(torch.float32).cpu().numpy(), dtype="<f4")
    return np.ascontiguousarray(arr, dtype="<f4")


def as_u8(arr) -> np.ndarray:
    import torch as _t
    return (arr.detach().to(_t.uint8).contiguous().cpu().numpy()
            if isinstance(arr, _t.Tensor) else np.ascontiguousarray(arr, dtype=np.uint8))


RAW_KINDS = {True: ("bf16", as_bf16_u16), "bf16": ("bf16", as_bf16_u16), "f32": ("f32", as_f32), "u8": ("u8", as_u8)}


def expert_stack(name: str, shape) -> bool:
    if len(shape) != 3 or ".experts." not in name:
        return False
    E, N, K = shape
    if E <= 0 or N <= 0 or (N % 2) != 0 or K <= 0 or (K % GROUP) != 0:
        raise ValueError(
            f"{name}: expert stack shape {list(shape)} violates layout law "
            f"(want E>=1, even N, K%{GROUP}==0)")
    return True


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_chat_template_in_tokenizer_config(assets: Path, manifest: dict) -> bool:
    """Sync stale string `tokenizer_config.json['chat_template']` to `chat_template.jinja`."""
    tpl_path = assets / "chat_template.jinja"
    tok_cfg_path = assets / "tokenizer_config.json"
    if not tpl_path.is_file() or not tok_cfg_path.is_file():
        return False
    tpl_text = tpl_path.read_text(encoding="utf-8")
    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
    if isinstance(tok_cfg.get("chat_template"), str) and tok_cfg["chat_template"] != tpl_text:
        tok_cfg["chat_template"] = tpl_text
        tok_cfg_path.write_text(json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        manifest["tokenizer_config.json"] = {
            "sha256": sha256_file(tok_cfg_path),
            "bytes": tok_cfg_path.stat().st_size,
        }
        return True
    return False
