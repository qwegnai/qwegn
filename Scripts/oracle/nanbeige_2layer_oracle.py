# nanbeige_2layer_oracle.py — 2-layer looped PyTorch-to-Metal parity oracle for Nanbeige.
# Packs synthetic 2-layer looped checkpoints (both skip_loop_final_norm=False and True) via
# pack.py (hq8_g32), reloads exact QWP1 weights into modeling_nanbeige.py, and emits goldens.
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import types
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import save_file

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "quantize"))

from hq_blocks import dequant_hq8_g32_m5  # noqa: E402
from pack import quantize_model  # noqa: E402
from shvq import any_block_bytes, dequant_any_blocks  # noqa: E402
from verify import read_header  # noqa: E402

DEFAULT_HF_SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--Nanbeige--Nanbeige4.3-3B"
    / "snapshots/e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de"
)


def _load_hf_nanbeige_modules(snapshot_dir: Path):
    pkg_name = "_qwg_hf_nanbeige"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(snapshot_dir)]
        sys.modules[pkg_name] = pkg
    cfg_spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.configuration_nanbeige", snapshot_dir / "configuration_nanbeige.py"
    )
    cfg_mod = importlib.util.module_from_spec(cfg_spec)
    sys.modules[cfg_spec.name] = cfg_mod
    cfg_spec.loader.exec_module(cfg_mod)

    mod_spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.modeling_nanbeige", snapshot_dir / "modeling_nanbeige.py"
    )
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules[mod_spec.name] = mod
    mod_spec.loader.exec_module(mod)
    return cfg_mod, mod


def _build_synthetic_config(skip_loop_final_norm: bool) -> dict:
    return {
        "architectures": ["NanbeigeForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "auto_map": {
            "AutoConfig": "configuration_nanbeige.NanbeigeConfig",
            "AutoModel": "modeling_nanbeige.NanbeigeModel",
            "AutoModelForCausalLM": "modeling_nanbeige.NanbeigeForCausalLM",
        },
        "bos_token_id": 1,
        "eos_token_id": 2,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 256,
        "initializer_range": 0.02,
        "intermediate_size": 512,
        "loop_loss_weights": [],
        "max_position_embeddings": 1024,
        "model_type": "nanbeige",
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "num_loops": 2,
        "pad_token_id": 0,
        "pretraining_tp": 1,
        "rms_norm_eps": 1e-5,
        "rope_scaling": None,
        "rope_theta": 120000000.0,
        "skip_loop_final_norm": skip_loop_final_norm,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "use_cache": False,
        "vocab_size": 512,
    }


def _init_deterministic_weights(model: torch.nn.Module, seed: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name == "model.norm.weight":
                w = 0.65 + 0.10 * torch.randn(param.shape, generator=gen, dtype=torch.float32)
                param.copy_(w.to(torch.bfloat16).float())
            elif "layernorm.weight" in name:
                w = 0.90 + 0.08 * torch.randn(param.shape, generator=gen, dtype=torch.float32)
                param.copy_(w.to(torch.bfloat16).float())
            elif "embed_tokens.weight" in name:
                param.copy_((torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.08).to(torch.bfloat16).float())
            else:
                param.copy_((torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.03).to(torch.bfloat16).float())


def _load_qwp_weights(pack_dir: Path) -> dict[str, torch.Tensor]:
    qp = pack_dir / "model.qwp"
    hdr, _ = read_header(qp)
    out: dict[str, torch.Tensor] = {}
    with qp.open("rb") as fp:
        for name, e in hdr["tensors"].items():
            shape = [int(d) for d in e["shape"]]
            if "raw_off" in e:
                kind = e.get("kind") or e.get("dtype") or "f16"
                bpe = 2 if kind in ("bf16", "f16") else 4
                n_bytes = int(e["n_bytes"]) if "n_bytes" in e else math.prod(shape) * bpe
                fp.seek(int(e["raw_off"]))
                buf = fp.read(n_bytes)
                if kind == "bf16":
                    arr = torch.from_numpy(np.frombuffer(buf, dtype=np.uint16).reshape(shape).copy()).view(torch.bfloat16).float()
                elif kind == "f32":
                    arr = torch.from_numpy(np.frombuffer(buf, dtype=np.float32).reshape(shape).copy())
                else:
                    arr = torch.from_numpy(np.frombuffer(buf, dtype=np.float16).reshape(shape).copy()).float()
            elif "hq4_off" in e:
                hq = e.get("hq")
                bits, grp = (4, 32) if hq is None else (int(hq["bits"]), int(hq["group"]))
                is_m5, is_shvq = (hq is None), bool(hq and hq.get("vq") == "shvq1")
                bbytes = any_block_bytes(bits, grp, is_m5=is_m5, is_shvq=is_shvq)
                k = shape[-1]
                outer = int(np.prod(shape[:-1]))
                fp.seek(int(e["hq4_off"]))
                blocks = np.frombuffer(fp.read(outer * (k // grp) * bbytes), dtype=np.uint8).reshape(outer, k // grp, bbytes).copy()
                arr = torch.from_numpy(dequant_any_blocks(blocks, bits, grp, is_m5=is_m5, is_shvq=is_shvq).reshape(shape))
            elif "hq8_off" in e:
                n, k = shape
                fp.seek(int(e["hq8_off"]))
                qs = np.frombuffer(fp.read(n * k), dtype=np.int8).reshape(n, k).copy()
                fp.seek(int(e["hq8_s_off"]))
                sc = np.frombuffer(fp.read(n * (k // 32) * 2), dtype=np.float16).reshape(n, k // 32).copy()
                arr = torch.from_numpy(dequant_hq8_g32_m5(qs, sc))
            else:
                raise ValueError(f"unexpected tensor encoding in oracle pack: {name} -> {e}")
            out[name] = arr
    return out


def _run_case(cfg_mod, mod, work_dir: Path, label: str, skip_loop_final_norm: bool, seed: int) -> dict:
    tc = _build_synthetic_config(skip_loop_final_norm)
    cfg = cfg_mod.NanbeigeConfig(**tc)
    cfg._attn_implementation = "eager"
    model = mod.NanbeigeForCausalLM(cfg).eval()
    _init_deterministic_weights(model, seed=seed)

    hf_dir = work_dir / f"hf_{label}"
    pack_dir = work_dir / f"pack_{label}"
    hf_dir.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, str(hf_dir / "model.safetensors"))
    (hf_dir / "config.json").write_text(json.dumps(tc, indent=2, sort_keys=True))
    (hf_dir / "tokenizer.json").write_text('{"version":"1.0","model":{"type":"BPE"}}')
    (hf_dir / "chat_template.jinja").write_text("{{ messages[0]['content'] }}")

    quantize_model(hf_dir, pack_dir, flat_root=True, quant="hq8_g32", source_id="Nanbeige/oracle")
    qwp = _load_qwp_weights(pack_dir)
    model.load_state_dict(qwp, strict=True)
    model.eval()

    prompt = [1, 7, 13, 42, 99, 17, 250, 3]
    seq = list(prompt)
    with torch.no_grad():
        out0 = model(torch.tensor([seq], dtype=torch.long), use_cache=False)
        pre_logits = out0.logits[0, -1].float()
        pre_tok = int(torch.argmax(pre_logits).item())
        decode_steps = []
        cur_tok = pre_tok
        for step in range(4):
            seq.append(cur_tok)
            out_s = model(torch.tensor([seq], dtype=torch.long), use_cache=False)
            step_logits = out_s.logits[0, -1].float()
            nxt_tok = int(torch.argmax(step_logits).item())
            decode_steps.append({
                "step": step,
                "token_in": cur_tok,
                "greedy_token": nxt_tok,
                "logits": step_logits.tolist(),
            })
            cur_tok = nxt_tok

        batch_prompts = [[1, 7, 13, 42], [1, 88, 19, 200, 55, 11]]
        batch_seqs = [list(p) for p in batch_prompts]
        batch_pre = []
        for s in batch_seqs:
            logits_b = model(torch.tensor([s], dtype=torch.long), use_cache=False).logits[0, -1].float()
            batch_pre.append(int(torch.argmax(logits_b).item()))
        batch_decode_steps = []
        cur_batch = list(batch_pre)
        for step in range(2):
            tokens_in = list(cur_batch)
            nxt_batch = []
            logits_list = []
            for bi, s in enumerate(batch_seqs):
                s.append(tokens_in[bi])
                logits_b = model(torch.tensor([s], dtype=torch.long), use_cache=False).logits[0, -1].float()
                nxt_batch.append(int(torch.argmax(logits_b).item()))
                logits_list.append(logits_b.tolist())
            batch_decode_steps.append({
                "step": step,
                "tokens_in": tokens_in,
                "greedy_tokens": nxt_batch,
                "logits": logits_list,
            })
            cur_batch = nxt_batch

    return {
        "pack_dir": str(pack_dir),
        "skip_loop_final_norm": skip_loop_final_norm,
        "vocab_size": tc["vocab_size"],
        "hidden_size": tc["hidden_size"],
        "prompt_tokens": prompt,
        "prefill_greedy_token": pre_tok,
        "prefill_last_logits": pre_logits.tolist(),
        "decode_steps": decode_steps,
        "batch_prompts": batch_prompts,
        "batch_prefill_tokens": batch_pre,
        "batch_decode_steps": batch_decode_steps,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hf-snapshot", type=Path, default=DEFAULT_HF_SNAPSHOT)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg_mod, mod = _load_hf_nanbeige_modules(args.hf_snapshot)
    goldens = {
        "fn_on": _run_case(cfg_mod, mod, args.out_dir, "fn_on", skip_loop_final_norm=False, seed=101),
        "fn_off": _run_case(cfg_mod, mod, args.out_dir, "fn_off", skip_loop_final_norm=True, seed=202),
    }
    (args.out_dir / "oracle_goldens.json").write_text(json.dumps(goldens))
    print(f"wrote {args.out_dir / 'oracle_goldens.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
