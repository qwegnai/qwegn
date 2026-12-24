"""NemoChonk / MistralLarge5 (WideResidual + GDP + SparseMQA + MXFP4 MoE + Pixtral) QWP1 packer."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from hq_blocks import VALID_GROUPS
from pack import pack_file, resolve_snapshot_dir, sha256
from verify import audit_pack
from swar import is_swar_spec, parse_swar_spec, swar_eligible
from w4a8_tile16 import (
    is_tile16_spec,
    parse_tile16_spec,
    resolve_any_or_tile16_spec,
    tile16_eligible,
    validate_tile16_basis_consistency,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "oracle"))
from emit_pack_identity import MODEL_ID, geo_v2  # noqa: E402


@dataclass(frozen=True)
class LogicalBlock:
    logical_idx: int
    attn_kind: str
    attn_src: int
    ffn_kind: str
    ffn_src: int | None


def parse_hybrid_pattern(pattern: str) -> list[LogicalBlock]:
    """Fold Megatron sublayer pattern ('M', '*', '-', 'E') into logical blocks."""
    blocks: list[LogicalBlock] = []
    p, n = 0, len(pattern)
    while p < n:
        ch = pattern[p]
        if ch not in ("M", "*"):
            raise ValueError(f"unexpected attention token {ch!r} at index {p} in {pattern!r}")
        attn_kind = "linear_attention" if ch == "M" else "full_attention"
        nxt = pattern[p + 1] if p + 1 < n else ""
        if nxt == "-":
            blocks.append(LogicalBlock(len(blocks), attn_kind, p, "dense", p + 1))
            p += 2
        elif nxt == "E":
            blocks.append(LogicalBlock(len(blocks), attn_kind, p, "moe", p))
            p += 2
        else:
            blocks.append(LogicalBlock(len(blocks), attn_kind, p, "none", None))
            p += 1
    return blocks


def _resolve_role_spec(raw: str, group_size: int | None):
    if raw.strip().lower() == "bf16":
        return "bf16", "bf16"
    fmt, spec = resolve_any_or_tile16_spec(raw, default_group=group_size)
    if isinstance(spec, tuple) and len(spec) >= 3 and spec[2]:
        raise ValueError(
            f"WideResidual does not support legacy incumbent HQ4_G32_M5 container ({raw!r}); "
            "use hq4_g32 or hq4a8_g64"
        )
    return fmt, spec


def resolve_nemochonk_quant_specs(
    quant: str,
    group_size: int | None,
    dense_quant: str | None,
):
    """Default dense projections to hq8_g32 for max fidelity alongside native MXFP4 experts."""
    raw_dense = dense_quant or ("hq8_g32" if quant == "hq4_g32_m5" and group_size is None else quant)
    return _resolve_role_spec(raw_dense, group_size)


def resolve_nemochonk_sensitive_spec(
    dense_fmt: str,
    dense_spec,
    group_size: int | None,
    sensitive_quant: str | None,
):
    """Resolve optional sensitive-module spec while rejecting mixed standard/rotated bases."""
    if sensitive_quant is None:
        return dense_fmt, dense_spec
    sens_fmt, sens_spec = _resolve_role_spec(sensitive_quant, group_size)
    active = [s for s in (dense_spec, sens_spec) if s != "bf16"]
    validate_tile16_basis_consistency(*active)
    return sens_fmt, sens_spec


def _dense_spec_for(tensor, spec, bump, bucket="dense", name: str = ""):
    if spec == "bf16":
        bump("bf16")
        return "bf16"
    if is_swar_spec(spec):
        bits, grp = parse_swar_spec(spec)
        if not swar_eligible(name, tensor.shape, bits, grp):
            bump("bf16")
            return "bf16"
        bump(bucket)
        return spec
    if is_tile16_spec(spec) and not tile16_eligible(tensor.shape, parse_tile16_spec(spec)[1]):
        bump("bf16")
        return "bf16"
    bump(bucket)
    return spec


def normalize_nemochonk_config(
    params: dict,
    *,
    shared_intermediate: int | None = None,
) -> dict:
    """Convert raw Mistral params.json into canonical Qwegn mistral_large5 config.json."""
    pattern = params["hybrid_layer_pattern"]
    blocks = parse_hybrid_pattern(pattern)
    moe = params.get("moe") or {}
    gdp = params.get("gdp") or {}
    dsa = params.get("dsa") or {}
    res = (params.get("residual") or {}).get("wide_residual") or {}
    ret = res.get("retention") or {}
    mtp_raw = params.get("mtp") or {}
    vis_raw = params.get("vision_encoder")

    moe_int = int(moe.get("expert_hidden_dim", 4096))
    sh_int = int(shared_intermediate if shared_intermediate is not None else moe_int * max(1, int(moe.get("num_shared_experts", 1))))
    cfg: dict = {
        "architectures": ["MistralLarge5ForConditionalGeneration"],
        "model_type": "mistral_large5",
        "hidden_size": int(params["dim"]),
        "vocab_size": int(params["vocab_size"]),
        "num_hidden_layers": len(blocks),
        "layer_types": [b.attn_kind for b in blocks],
        "ffn_layer_types": [b.ffn_kind for b in blocks],
        "intermediate_size": int(params["hidden_dim"]),
        "num_attention_heads": int(params["n_heads"]),
        "num_key_value_heads": int(params["n_kv_heads"]),
        "head_dim": int(params["head_dim"]),
        "rms_norm_eps": float(params.get("norm_eps", 1e-5)),
        "rope_theta": float(params.get("rope_theta", 10000.0)),
        "max_position_embeddings": int(params.get("max_position_embeddings", 1048576)),
        "tied_embeddings": bool(params.get("tied_embeddings", False)),
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 11,
        "hidden_act": "clamped_relu2",
        "squared_relu_tanh_clamp_scale": float(params.get("squared_relu_tanh_clamp_scale", 16.0)),
        "unemb_logits_in_fp32": bool(params.get("unemb_logits_in_fp32", True)),
        "num_residual_streams": int(res.get("num_residuals", 3)),
        "wide_residual_max_forget": float(ret.get("max_forget", 0.1)),
        "shortcut_moe_pos1": bool(moe.get("shortcut_moe_pos1", True)),
        "linear_num_key_heads": int(gdp.get("n_qk_heads", 24)),
        "linear_num_value_heads": int(gdp.get("n_v_heads", 24)),
        "linear_key_head_dim": int(gdp.get("qk_head_dim", 128)),
        "linear_value_head_dim": int(gdp.get("v_head_dim", 64)),
        "linear_conv_kernel_dim": int(gdp.get("conv_kernel_size", 4)),
        "linear_num_householder": int(gdp.get("num_householder", 3)),
        "linear_decay_lower_bound": (gdp.get("decay") or {}).get("lower_bound"),
        "index_topk": int(dsa.get("topk", 2048)),
        "index_n_heads": int(dsa.get("n_heads", 4)),
        "index_head_dim": int(dsa.get("head_dim", 128)),
        "indexer_norm_eps": float(dsa.get("norm_eps", 1e-6)),
        "nope": str(params.get("nope", "nope")),
        "num_experts": int(moe.get("num_experts", 512)),
        "num_experts_per_tok": int(moe.get("num_experts_per_tok", 10)),
        "moe_intermediate_size": moe_int,
        "shared_expert_intermediate_size": sh_int,
        "routed_scaling_factor": float(moe.get("routed_scale", 3.16)),
        "router_bias_space": str(moe.get("router_bias_space", "score")),
        "moe_latent_size": int(moe.get("expert_latent_dim", 768)),
        "latent_moe_use_norm": bool(moe.get("expert_latent_rms_norm", True)),
    }
    if mtp_raw:
        cfg["mtp"] = {
            "num_hidden_layers": int(mtp_raw.get("n_layers", 1)),
            "depth": int(mtp_raw.get("depth", 3)),
            "norm_strategy": str(mtp_raw.get("norm_strategy", "megatron")),
            "shortcut_moe": bool(mtp_raw.get("shortcut_moe", True)),
            "layer_types": ["indexed_attention"],
        }
    if isinstance(vis_raw, dict):
        cfg["image_token_id"] = int(vis_raw.get("image_token_id", 10))
        cfg["image_break_token_id"] = int(vis_raw.get("image_break_token_id", 12))
        cfg["image_end_token_id"] = int(vis_raw.get("image_end_token_id", 13))
        cfg["vision_config"] = {
            "model_type": "pixtral",
            "hidden_size": int(vis_raw["hidden_size"]),
            "num_hidden_layers": int(vis_raw["num_hidden_layers"]),
            "num_attention_heads": int(vis_raw["num_attention_heads"]),
            "intermediate_size": int(vis_raw["intermediate_size"]),
            "patch_size": int(vis_raw["patch_size"]),
            "image_size": int(vis_raw["image_size"]),
            "max_image_size": int(vis_raw.get("max_image_size", vis_raw["image_size"])),
            "spatial_merge_size": int(vis_raw.get("spatial_merge_size", 2)),
            "rope_theta": float(vis_raw.get("rope_theta", 10000.0)),
            "num_channels": int(vis_raw.get("num_channels", 3)),
            "add_pre_mm_projector_layer_norm": bool(vis_raw.get("add_pre_mm_projector_layer_norm", True)),
            "adapter_bias": bool(vis_raw.get("adapter_bias", False)),
            "projector_gelu_tanh_approximate": bool(vis_raw.get("projector_gelu_tanh_approximate", True)),
        }
    return cfg


def build_tekken_chat_template() -> str:
    """Build Mistral Tekken v15 Jinja template compatible with QWChatTemplate & Mistral parser."""
    # Emits InstructTokenizerV15 wire tags ([AVAILABLE_TOOLS]/[MODEL_SETTINGS], V15 [TOOL_CALLS]/[TOOL_RESULTS]).
    lines = [
        "{%- set _bos = bos_token if bos_token is defined else '<s>' -%}",
        "{%- set _eos = eos_token if eos_token is defined else '</s>' -%}",
        "{{- _bos -}}",
        "{%- if (enable_thinking is defined and enable_thinking == false) or (reasoning_effort is defined and reasoning_effort == 'none') -%}",
        "{%- set _reasoning_effort = 'none' -%}",
        "{%- elif reasoning_effort is defined and reasoning_effort -%}",
        "{%- if reasoning_effort == 'xhigh' -%}{%- set _reasoning_effort = 'max' -%}",
        "{%- elif reasoning_effort == 'medium' -%}{%- set _reasoning_effort = 'high' -%}",
        "{%- elif reasoning_effort == 'minimal' -%}{%- set _reasoning_effort = 'low' -%}",
        "{%- else -%}{%- set _reasoning_effort = reasoning_effort -%}{%- endif -%}",
        "{%- else -%}",
        "{%- set _reasoning_effort = 'high' -%}",
        "{%- endif -%}",
        "{%- if _reasoning_effort not in ['none', 'low', 'high', 'max'] -%}",
        "{%- set _reasoning_effort = 'high' -%}",
        "{%- endif -%}",
        "{%- set _available_tools = '' -%}",
        "{%- if tools is defined and tools is not none and tools|length > 0 -%}",
        "{%- set _ns_t = namespace(list=[]) -%}",
        "{%- for tool in tools -%}",
        "{%- set _fn = tool['function'] if tool['function'] is defined else tool -%}",
        "{%- set _desc = _fn['description'] if (_fn['description'] is defined and _fn['description'] is not none) else '' -%}",
        "{%- set _params = _fn['parameters'] if (_fn['parameters'] is defined and _fn['parameters'] is not none) else {} -%}",
        "{%- set _ns_t.list = _ns_t.list + [{'type': tool['type'] if tool['type'] is defined else 'function', 'function': {'name': _fn['name'], 'description': _desc, 'parameters': _params}}] -%}",
        "{%- endfor -%}",
        "{%- set _available_tools = '[AVAILABLE_TOOLS]' + (_ns_t.list | tojson) + '[/AVAILABLE_TOOLS]' -%}",
        "{%- endif -%}",
        "{%- set _model_settings = '[MODEL_SETTINGS]{\"reasoning_effort\": \"' + _reasoning_effort + '\"}[/MODEL_SETTINGS]' -%}",
        "{%- set _loop_messages = messages -%}",
        "{%- if messages and messages[0]['role'] in ['system', 'developer'] -%}",
        "{{- '[SYSTEM_PROMPT]' -}}",
        "{%- if messages[0]['content'] is string -%}{{- messages[0]['content'] -}}{%- else -%}{%- for p in messages[0]['content'] -%}{%- if p['type'] == 'text' -%}{{- p['text'] -}}{%- endif -%}{%- endfor -%}{%- endif -%}",
        "{{- '[/SYSTEM_PROMPT]' -}}",
        "{%- set _loop_messages = messages[1:] -%}",
        "{%- endif -%}",
        "{%- set _ns_p = namespace(emitted_prefix=false) -%}",
        "{%- for m in _loop_messages -%}",
        "{%- if m['role'] in ['system', 'developer'] -%}",
        "{{- '[SYSTEM_PROMPT]' -}}",
        "{%- if m['content'] is string -%}{{- m['content'] -}}{%- else -%}{%- for p in m['content'] -%}{%- if p['type'] == 'text' -%}{{- p['text'] -}}{%- endif -%}{%- endfor -%}{%- endif -%}",
        "{{- '[/SYSTEM_PROMPT]' -}}",
        "{%- elif m['role'] == 'user' -%}",
        "{%- if not _ns_p.emitted_prefix -%}",
        "{{- _available_tools + _model_settings -}}",
        "{%- set _ns_p.emitted_prefix = true -%}",
        "{%- endif -%}",
        "{{- '[INST]' -}}",
        "{%- if m['content'] is string -%}{{- m['content'] -}}{%- else -%}",
        "{%- for p in m['content'] -%}",
        "{%- if p['type'] == 'text' -%}{{- p['text'] -}}{%- elif p['type'] in ['image', 'image_url'] -%}{{- '[IMG]' -}}{%- endif -%}",
        "{%- endfor -%}",
        "{%- endif -%}",
        "{{- '[/INST]' -}}",
        "{%- elif m['role'] == 'assistant' -%}",
        "{%- set _think = m['reasoning_content'] if m['reasoning_content'] is defined and m['reasoning_content'] else (m['reasoning'] if m['reasoning'] is defined else '') -%}",
        "{%- if _think -%}{{- '[THINK]' + _think + '[/THINK]' -}}{%- endif -%}",
        "{%- if m['content'] -%}{{- m['content'] -}}{%- endif -%}",
        "{%- if m['tool_calls'] is defined and m['tool_calls'] -%}",
        "{%- for tc in m['tool_calls'] -%}",
        "{%- set fn = tc['function'] if tc['function'] is defined else tc -%}",
        "{%- set args_str = fn['arguments'] if fn['arguments'] is string else (fn['arguments'] | tojson) -%}",
        "{%- if args_str == '' -%}{%- set args_str = '{}' -%}{%- endif -%}",
        "{{- '[TOOL_CALLS]' + fn['name'] + '[ARGS]' + args_str -}}",
        "{%- endfor -%}",
        "{%- endif -%}",
        "{{- _eos -}}",
        "{%- elif m['role'] == 'tool' -%}",
        "{{- '[TOOL_RESULTS]' -}}",
        "{%- if m['content'] is string -%}{{- m['content'] -}}{%- else -%}{{- (m['content'] | tojson) -}}{%- endif -%}",
        "{{- '[/TOOL_RESULTS]' -}}",
        "{%- endif -%}",
        "{%- endfor -%}",
    ]
    return "\n".join(lines) + "\n"


class NemoShardReader:
    """Safetensors multi-shard reader matching consolidated or model index files."""

    def __init__(self, source: Path, files: list[Path], max_open: int = 8):
        from safetensors import safe_open
        self._safe_open = safe_open
        self._handles: OrderedDict[Path, object] = OrderedDict()
        self.tensor_to_file: dict[str, Path] = {}
        self.shapes: dict[str, list[int]] = {}
        self.max_open = max_open
        for path in files:
            with safe_open(path, framework="pt", device="cpu") as sf:
                for name in sf.keys():
                    if name in self.tensor_to_file:
                        raise ValueError(f"duplicate tensor {name} in {path}")
                    self.tensor_to_file[name] = path
                    self.shapes[name] = list(sf.get_slice(name).get_shape())
        for idx_name in ("consolidated.safetensors.index.json", "model.safetensors.index.json"):
            idx_p = source / idx_name
            if idx_p.is_file():
                wmap = json.loads(idx_p.read_text())["weight_map"]
                actual = {k: p.name for k, p in self.tensor_to_file.items()}
                if actual != wmap:
                    raise ValueError(f"shards mismatch {idx_name}")
                break

    def has(self, name: str) -> bool:
        return name in self.tensor_to_file

    def _handle(self, path: Path):
        if path in self._handles:
            self._handles.move_to_end(path)
            return self._handles[path]
        while len(self._handles) >= self.max_open:
            self._handles.popitem(last=False)
        sf = self._safe_open(path, framework="pt", device="cpu")
        self._handles[path] = sf
        return sf

    def get(self, name: str):
        return self._handle(self.tensor_to_file[name]).get_tensor(name)

    def stack_experts_u8(self, prefix: str, suffix: str, num_experts: int) -> np.ndarray:
        first = self.get(f"{prefix}.experts.0.{suffix}").contiguous().cpu().numpy().astype(np.uint8, copy=False)
        out = np.empty((num_experts, *first.shape), dtype=np.uint8)
        out[0] = first
        for e in range(1, num_experts):
            t = self.get(f"{prefix}.experts.{e}.{suffix}").contiguous().cpu().numpy()
            out[e] = t
        return out


def _yield_conn(reader: NemoShardReader, src_pfx: str, dst_pfx: str, bump):
    for s_key, d_key in (
        ("reader.read_logit", "read_logit"),
        ("writer.write_logit", "write_logit"),
        ("writer.discount.retention_logit", "retention_logit"),
    ):
        bump("f32")
        yield f"{dst_pfx}.{d_key}", reader.get(f"{src_pfx}.{s_key}"), "f32"


def _yield_gdp(reader: NemoShardReader, src_pfx: str, dst_pfx: str, dense_spec: str, bump):
    import torch
    wqkv_gate = torch.cat([
        reader.get(f"{src_pfx}.wq.weight"),
        reader.get(f"{src_pfx}.wk.weight"),
        reader.get(f"{src_pfx}.wv.weight"),
        reader.get(f"{src_pfx}.wo_gate.weight"),
    ], dim=0).contiguous()
    yield f"{dst_pfx}.wqkv_gate.weight", wqkv_gate, _dense_spec_for(wqkv_gate, dense_spec, bump, name=f"{dst_pfx}.wqkv_gate.weight")

    conv_w = torch.cat([
        reader.get(f"{src_pfx}.q_conv1d.weight"),
        reader.get(f"{src_pfx}.k_conv1d.weight"),
        reader.get(f"{src_pfx}.v_conv1d.weight"),
    ], dim=0).contiguous()
    bump("bf16")
    yield f"{dst_pfx}.conv1d.weight", conv_w, "bf16"

    w_db = torch.cat([
        reader.get(f"{src_pfx}.w_decay.weight"),
        reader.get(f"{src_pfx}.w_beta.weight"),
    ], dim=0).contiguous()
    bump("bf16")
    yield f"{dst_pfx}.w_decay_beta.weight", w_db, "bf16"

    for s in ("decay.A_log", "decay.dt_bias"):
        dst_s = s.split(".", 1)[1]
        bump("f32")
        yield f"{dst_pfx}.{dst_s}", reader.get(f"{src_pfx}.{s}"), "f32"

    bump("bf16")
    yield f"{dst_pfx}.o_norm.weight", reader.get(f"{src_pfx}.o_norm.weight"), "bf16"
    o_t = reader.get(f"{src_pfx}.wo.weight")
    yield f"{dst_pfx}.o_proj.weight", o_t, _dense_spec_for(o_t, dense_spec, bump, name=f"{dst_pfx}.o_proj.weight")


def _yield_smqa(reader: NemoShardReader, src_pfx: str, dst_pfx: str, smqa_spec: str, bump, bucket: str = "sensitive"):
    import torch
    qkv = torch.cat([
        reader.get(f"{src_pfx}.wq.weight"),
        reader.get(f"{src_pfx}.wk.weight"),
        reader.get(f"{src_pfx}.wv.weight"),
    ], dim=0).contiguous()
    yield f"{dst_pfx}.qkv_proj.weight", qkv, _dense_spec_for(qkv, smqa_spec, bump, bucket, name=f"{dst_pfx}.qkv_proj.weight")
    wo_t = reader.get(f"{src_pfx}.wo.weight")
    yield f"{dst_pfx}.o_proj.weight", wo_t, _dense_spec_for(wo_t, smqa_spec, bump, bucket, name=f"{dst_pfx}.o_proj.weight")
    for k in ("q_input_norm.weight", "q_input_norm.bias", "wk.weight", "weights_proj.weight", "k_norm.weight", "k_norm.bias"):
        bump("bf16")
        yield f"{dst_pfx}.indexer.{k}", reader.get(f"{src_pfx}.indexer.{k}"), "bf16"
    wqb_t = reader.get(f"{src_pfx}.indexer.wq_b.weight")
    yield f"{dst_pfx}.indexer.wq_b.weight", wqb_t, _dense_spec_for(wqb_t, smqa_spec, bump, bucket, name=f"{dst_pfx}.indexer.wq_b.weight")


def _yield_moe(
    reader: NemoShardReader,
    src_pfx: str,
    dst_pfx: str,
    num_experts: int,
    has_shortcut_logit: bool,
    shared_spec: str,
    latent_spec: str,
    bump,
    shared_bucket: str = "dense",
    latent_bucket: str = "sensitive",
):
    if has_shortcut_logit:
        bump("f32")
        yield f"{dst_pfx}.shortcut_read_logit", reader.get(f"{src_pfx}.shortcut_moe_reader.read_logit"), "f32"
    bump("bf16")
    yield f"{dst_pfx}.shortcut_pre_norm.weight", reader.get(f"{src_pfx}.shortcut_moe_pre_norm.weight"), "bf16"
    bump("bf16")
    yield f"{dst_pfx}.gate.weight", reader.get(f"{src_pfx}.gate.weight"), "bf16"
    bump("f32")
    yield f"{dst_pfx}.router_biases", reader.get(f"{src_pfx}.router_biases"), "f32"
    rd_t = reader.get(f"{src_pfx}.routed_expert_down_proj.weight")
    yield f"{dst_pfx}.routed_down_proj.weight", rd_t, _dense_spec_for(rd_t, latent_spec, bump, latent_bucket, name=f"{dst_pfx}.routed_down_proj.weight")
    bump("bf16")
    yield f"{dst_pfx}.routed_norm.weight", reader.get(f"{src_pfx}.routed_expert_norm.weight"), "bf16"
    ru_t = reader.get(f"{src_pfx}.routed_expert_up_proj.weight")
    yield f"{dst_pfx}.routed_up_proj.weight", ru_t, _dense_spec_for(ru_t, latent_spec, bump, latent_bucket, name=f"{dst_pfx}.routed_up_proj.weight")
    for suffix in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
        bump("u8_mxfp4")
        yield f"{dst_pfx}.experts.{suffix}", reader.stack_experts_u8(src_pfx, suffix, num_experts), "u8"
    for suffix in ("w1.weight", "w2.weight"):
        st = reader.get(f"{src_pfx}.shared_experts.{suffix}")
        yield f"{dst_pfx}.shared.{suffix}", st, _dense_spec_for(st, shared_spec, bump, shared_bucket, name=f"{dst_pfx}.shared.{suffix}")


def _expected_shapes_for_blocks(cfg: dict, blocks: list[LogicalBlock], reader: NemoShardReader) -> dict[str, list[int]]:
    h = int(cfg["hidden_size"])
    vocab = int(cfg["vocab_size"])
    streams = int(cfg["num_residual_streams"])
    dense_i = int(cfg["intermediate_size"])
    q_dim = int(cfg["num_attention_heads"]) * int(cfg["head_dim"])
    kv_dim = int(cfg["num_key_value_heads"]) * int(cfg["head_dim"])
    qk_c = int(cfg["linear_num_key_heads"]) * int(cfg["linear_key_head_dim"])
    nh = int(cfg["linear_num_householder"])
    n_vh = int(cfg["linear_num_value_heads"])
    v_c = n_vh * int(cfg["linear_value_head_dim"])
    gdp_qkv = qk_c + nh * qk_c + nh * v_c
    idx_h, idx_d = int(cfg["index_n_heads"]), int(cfg["index_head_dim"])
    e = int(cfg["num_experts"])
    moe_i = int(cfg["moe_intermediate_size"])
    lat = int(cfg["moe_latent_size"])
    sh_i = int(cfg["shared_expert_intermediate_size"])

    exp: dict[str, list[int]] = {
        "model.embed_tokens.weight": [vocab, h],
        "wide_residual.readout_logit": [streams],
        "model.norm.weight": [h],
        "lm_head.weight": [vocab, h],
    }

    def add_smqa(dst: str):
        exp[f"{dst}.qkv_proj.weight"] = [q_dim + 2 * kv_dim, h]
        exp[f"{dst}.o_proj.weight"] = [h, q_dim]
        exp[f"{dst}.indexer.q_input_norm.weight"] = [h]
        exp[f"{dst}.indexer.q_input_norm.bias"] = [h]
        exp[f"{dst}.indexer.wq_b.weight"] = [idx_h * idx_d, h]
        exp[f"{dst}.indexer.wk.weight"] = [idx_d, h]
        exp[f"{dst}.indexer.weights_proj.weight"] = [idx_h, h]
        exp[f"{dst}.indexer.k_norm.weight"] = [idx_d]
        exp[f"{dst}.indexer.k_norm.bias"] = [idx_d]

    def add_moe(dst: str, has_sc_logit: bool):
        if has_sc_logit:
            exp[f"{dst}.shortcut_read_logit"] = [streams]
        exp[f"{dst}.shortcut_pre_norm.weight"] = [h]
        exp[f"{dst}.gate.weight"] = [e, h]
        exp[f"{dst}.router_biases"] = [e]
        exp[f"{dst}.routed_down_proj.weight"] = [lat, h]
        exp[f"{dst}.routed_norm.weight"] = [lat]
        exp[f"{dst}.routed_up_proj.weight"] = [h, lat]
        exp[f"{dst}.experts.w1.weight"] = [e, moe_i, lat // 2]
        exp[f"{dst}.experts.w1.weight_scale"] = [e, moe_i, lat // 32]
        exp[f"{dst}.experts.w2.weight"] = [e, lat, moe_i // 2]
        exp[f"{dst}.experts.w2.weight_scale"] = [e, lat, moe_i // 32]
        exp[f"{dst}.shared.w1.weight"] = [sh_i, h]
        exp[f"{dst}.shared.w2.weight"] = [h, sh_i]

    for b in blocks:
        lp = f"model.layers.{b.logical_idx}"
        for k in ("read_logit", "write_logit", "retention_logit"):
            exp[f"{lp}.attn_conn.{k}"] = [streams]
        exp[f"{lp}.input_layernorm.weight"] = [h]
        if b.attn_kind == "linear_attention":
            exp[f"{lp}.gdp.wqkv_gate.weight"] = [gdp_qkv + v_c, h]
            exp[f"{lp}.gdp.conv1d.weight"] = [gdp_qkv, int(cfg["linear_conv_kernel_dim"])]
            exp[f"{lp}.gdp.w_decay_beta.weight"] = [n_vh + n_vh * nh, h]
            exp[f"{lp}.gdp.A_log"] = [n_vh]
            exp[f"{lp}.gdp.dt_bias"] = [n_vh]
            exp[f"{lp}.gdp.o_norm.weight"] = [v_c]
            exp[f"{lp}.gdp.o_proj.weight"] = [h, v_c]
        else:
            add_smqa(f"{lp}.self_attn")
        if b.ffn_kind != "none":
            for k in ("read_logit", "write_logit", "retention_logit"):
                exp[f"{lp}.ffn_conn.{k}"] = [streams]
            exp[f"{lp}.post_attention_layernorm.weight"] = [h]
        if b.ffn_kind == "dense":
            exp[f"{lp}.mlp.w1.weight"] = [dense_i, h]
            exp[f"{lp}.mlp.w2.weight"] = [h, dense_i]
        elif b.ffn_kind == "moe":
            add_moe(f"{lp}.moe", bool(cfg["shortcut_moe_pos1"]))

    if reader.has("mtp_linear.weight"):
        exp["mtp.norm_e.weight"] = [h]
        exp["mtp.norm_h.weight"] = [h]
        exp["mtp.norm.weight"] = [h]
        exp["mtp.linear.weight"] = [h, 2 * h]
        exp["mtp.0.input_layernorm.weight"] = [h]
        exp["mtp.0.post_attention_layernorm.weight"] = [h]
        add_smqa("mtp.0.self_attn")
        add_moe("mtp.0.moe", False)

    for name, shp in reader.shapes.items():
        if name.startswith(("vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter.")):
            exp[name] = list(shp)
    return exp


def quantize_nemochonk_model(
    source: Path,
    destination: Path,
    *,
    flat_root: bool = True,
    quant: str = "hq4_g32_m5",
    group_size: int | None = None,
    dense_quant: str | None = None,
    sensitive_quant: str | None = None,
    head_quant: str | None = None,
    mtp_quant: str | None = None,
    expert_quant: str | None = None,
    expert_down_quant: str | None = None,
    source_id: str | None = None,
) -> None:
    """Pack MistralLarge5 / NemoChonk checkpoint into flat or legacy QWP1 directory."""
    del expert_quant, expert_down_quant  # Routed experts stay in native MXFP4_G32.
    import torch

    torch.set_num_threads(min(os.cpu_count() or 8, 16))
    source = resolve_snapshot_dir(source).resolve(strict=True)
    destination = destination.expanduser().absolute()
    if destination.exists():
        raise FileExistsError(f"output already exists: {destination}")
    files = sorted(source.glob("*.safetensors"))
    if not files:
        raise ValueError(f"no .safetensors under {source}")

    params = json.loads((source / "params.json").read_text())
    blocks = parse_hybrid_pattern(params["hybrid_layer_pattern"])
    reader = NemoShardReader(source, files)

    sh_probe = next((k for k in reader.shapes if k.endswith(".shared_experts.w1.weight")), None)
    sh_int = int(reader.shapes[sh_probe][0]) if sh_probe else None
    cfg = normalize_nemochonk_config(params, shared_intermediate=sh_int)
    expected_shapes = _expected_shapes_for_blocks(cfg, blocks, reader)

    dense_fmt, dense_spec = resolve_nemochonk_quant_specs(quant, group_size, dense_quant)
    sens_fmt, sens_spec = resolve_nemochonk_sensitive_spec(dense_fmt, dense_spec, group_size, sensitive_quant)
    head_fmt, head_spec = _resolve_role_spec(head_quant, group_size) if head_quant is not None else (dense_fmt, dense_spec)
    mtp_fmt, mtp_spec = _resolve_role_spec(mtp_quant, group_size) if mtp_quant is not None else (sens_fmt, sens_spec)
    validate_tile16_basis_consistency(*(s for s in (dense_spec, sens_spec, head_spec, mtp_spec) if s != "bf16"))
    quant_recorded = (
        f"dense_{dense_fmt}_sens_{sens_fmt}__expert_mxfp4_g32"
        if sensitive_quant is not None
        else f"dense_{dense_fmt}__expert_mxfp4_g32"
    )
    if head_quant is not None and head_fmt != dense_fmt:
        quant_recorded = f"{quant_recorded}__head_{head_fmt}"
    if mtp_quant is not None and mtp_fmt != sens_fmt:
        quant_recorded = f"{quant_recorded}__mtp_{mtp_fmt}"
    sens_bucket = "sensitive" if sensitive_quant is not None else "dense"
    head_bucket = "head" if head_quant is not None else "dense"
    mtp_bucket = "mtp" if mtp_quant is not None else sens_bucket
    num_experts = int(cfg["num_experts"])
    has_sc_logit = bool(cfg["shortcut_moe_pos1"])

    stats: dict[str, int] = {}

    def bump(key: str, n: int = 1) -> None:
        stats[key] = stats.get(key, 0) + n

    def stream():
        bump("bf16")
        yield "model.embed_tokens.weight", reader.get("tok_embeddings.weight"), "bf16"
        bump("f32")
        yield "wide_residual.readout_logit", reader.get("wide_residual_readout.read_logit"), "f32"
        bump("bf16")
        yield "model.norm.weight", reader.get("norm.weight"), "bf16"
        lm_t = reader.get("output.weight")
        yield "lm_head.weight", lm_t, _dense_spec_for(lm_t, head_spec, bump, head_bucket, name="lm_head.weight")

        for b in blocks:
            lp = f"model.layers.{b.logical_idx}"
            ap = f"layers.{b.attn_src}"
            yield from _yield_conn(reader, f"{ap}.attention_connection", f"{lp}.attn_conn", bump)
            bump("bf16")
            yield f"{lp}.input_layernorm.weight", reader.get(f"{ap}.attention_norm.weight"), "bf16"
            if b.attn_kind == "linear_attention":
                yield from _yield_gdp(reader, f"{ap}.attention", f"{lp}.gdp", dense_spec, bump)
            else:
                yield from _yield_smqa(reader, f"{ap}.attention", f"{lp}.self_attn", sens_spec, bump, sens_bucket)

            if b.ffn_kind != "none":
                assert b.ffn_src is not None
                fp = f"layers.{b.ffn_src}"
                yield from _yield_conn(reader, f"{fp}.ffn_connection", f"{lp}.ffn_conn", bump)
                bump("bf16")
                yield f"{lp}.post_attention_layernorm.weight", reader.get(f"{fp}.ffn_norm.weight"), "bf16"
                if b.ffn_kind == "dense":
                    w1_t = reader.get(f"{fp}.ffn.ffn.w1.weight")
                    w2_t = reader.get(f"{fp}.ffn.ffn.w2.weight")
                    yield f"{lp}.mlp.w1.weight", w1_t, _dense_spec_for(w1_t, dense_spec, bump, name=f"{lp}.mlp.w1.weight")
                    yield f"{lp}.mlp.w2.weight", w2_t, _dense_spec_for(w2_t, dense_spec, bump, name=f"{lp}.mlp.w2.weight")
                elif b.ffn_kind == "moe":
                    yield from _yield_moe(
                        reader, fp, f"{lp}.moe", num_experts, has_sc_logit,
                        dense_spec, sens_spec, bump, "dense", sens_bucket,
                    )

        if reader.has("mtp_linear.weight"):
            for src_n, dst_n in (
                ("mtp_norm_e.weight", "mtp.norm_e.weight"),
                ("mtp_norm_h.weight", "mtp.norm_h.weight"),
                ("mtp_norm.weight", "mtp.norm.weight"),
                ("mtp_layers.0.attention_norm.weight", "mtp.0.input_layernorm.weight"),
                ("mtp_layers.0.ffn_norm.weight", "mtp.0.post_attention_layernorm.weight"),
            ):
                bump("bf16")
                yield dst_n, reader.get(src_n), "bf16"
            mtp_l_t = reader.get("mtp_linear.weight")
            yield "mtp.linear.weight", mtp_l_t, _dense_spec_for(mtp_l_t, mtp_spec, bump, mtp_bucket, name="mtp.linear.weight")
            yield from _yield_smqa(reader, "mtp_layers.0.attention", "mtp.0.self_attn", mtp_spec, bump, mtp_bucket)
            yield from _yield_moe(
                reader, "mtp_layers.0", "mtp.0.moe", num_experts, False,
                mtp_spec, mtp_spec, bump, mtp_bucket, mtp_bucket,
            )

        for name in sorted(reader.shapes):
            if name.startswith(("vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter.")):
                bump("bf16")
                yield name, reader.get(name), "bf16"

    geo_str = geo_v2(cfg)
    identity = {
        "model_id": MODEL_ID["mistral_large5"],
        "geometry_digest": hashlib.sha256(geo_str.encode()).hexdigest(),
    }
    prov_source = source_id or (source.name if str(source).startswith(("/Users/", "/home/")) else str(source))

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
        staging = Path(temp) / "model"
        assets = staging if flat_root else staging / "assets"
        assets.mkdir(parents=True, exist_ok=True)
        manifest: dict[str, dict] = {}

        cfg_p = assets / "config.json"
        cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        manifest["config.json"] = {"sha256": sha256(cfg_p), "bytes": cfg_p.stat().st_size}

        for asset_name in ("tekken.json", "LICENSE.md"):
            src_a = source / asset_name
            if src_a.is_file():
                dst_a = assets / asset_name
                shutil.copyfile(src_a, dst_a)
                manifest[asset_name] = {"sha256": sha256(dst_a), "bytes": dst_a.stat().st_size}

        tpl_p = assets / "chat_template.jinja"
        tpl_p.write_text(build_tekken_chat_template(), encoding="utf-8")
        manifest["chat_template.jinja"] = {"sha256": sha256(tpl_p), "bytes": tpl_p.stat().st_size}

        manifest_p = assets / "manifest.json"
        manifest_p.write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")

        weights = staging / "model.qwp"
        pack_file(stream(), weights, {
            **identity,
            "source": prov_source,
            "sha256_source": None,
            "source_revision": (
                source.name if source.parent.name == "snapshots"
                and len(source.name) == 40
                and re.fullmatch(r"[0-9a-f]+", source.name) else None
            ),
            "quant_recorded": quant_recorded,
            "assets_dir": "." if flat_root else "assets",
            "assets_manifest_sha256": sha256(manifest_p),
        })
        audit_pack(weights, expected_shapes=expected_shapes)
        (staging / "model.qwp.sha256").write_text(f"{sha256(weights)}  model.qwp\n")
        if destination.exists():
            raise FileExistsError(f"output appeared during packing: {destination}")
        staging.rename(destination)
    print(f"packed quant={quant_recorded} dense={dense_fmt} stats={stats} -> {destination}", flush=True)
