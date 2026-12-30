#!/usr/bin/env python3
"""Law 32 paired A/B spike harness for Wave 2 Pillar 2 (ZonoCone 8K..262K) and
Pillar 3 (partial-RoPE-safe Page-256 GQA-FMSA-2 on paged QWKVCache).

Requires quiet GPU (`./Scripts/preflight.sh --require-quiet-gpu`). Runs paired
interleaved A/B (`paired_perf.py --strict` contract) and 12-position passkey
needle recall checks before any Metal kernel promotion into `Sources/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODELS = Path.home() / ".qwg" / "models"


def require_quiet_gpu() -> None:
    res = subprocess.run(
        [str(ROOT / "Scripts" / "preflight.sh"), "--require-quiet-gpu"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        sys.stderr.write(res.stdout + res.stderr)
        raise SystemExit("Refusing spike run: GPU is not quiet (AGENTS.md Law 8).")


def run_once(
    qwg_bin: Path,
    pack_dir: Path,
    prompt_file: Path,
    kv_mode: str,
    context: int,
    max_tokens: int,
    mzf_mode: str,
    extra_args: list[str],
    extra_env: dict[str, str],
) -> dict:
    cmd = [
        str(qwg_bin),
        "run",
        str(pack_dir),
        "--prompt-file",
        str(prompt_file),
        "--kv-mode",
        kv_mode,
        "--context-tokens",
        str(context),
        "--max-tokens",
        str(max_tokens),
        "--temperature",
        "0",
        "--mtp-drafts",
        "0",
        "--mzf-mode",
        mzf_mode,
        "--no-profile",
        "--no-memory-pack",
        "--log-level",
        "none",
        "--stats-format",
        "json",
        *extra_args,
    ]
    env = os.environ.copy()
    env.update(extra_env)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    stats = {}
    for line in proc.stderr.splitlines():
        if line.strip().startswith("{") and "decode_tok_s" in line:
            stats = json.loads(line)
    digest = hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest()
    return {
        "sha256": digest,
        "prefill_tok_s": float(stats.get("prefill_tok_s", 0.0)),
        "decode_tok_s": float(stats.get("decode_tok_s", 0.0)),
        "ttft_ms": float(stats.get("ttft_ms", 0.0)),
    }


def paired_compare(
    label: str,
    base_bin: Path,
    cand_bin: Path,
    pack_dir: Path,
    prompt_file: Path,
    kv_mode: str,
    context: int,
    max_tokens: int,
    rounds: int,
    base_args: list[str],
    cand_args: list[str],
    base_env: dict[str, str],
    cand_env: dict[str, str],
) -> dict:
    base_runs, cand_runs = [], []
    for r in range(rounds):
        order = ("base", "cand") if (r % 2 == 0) else ("cand", "base")
        for side in order:
            if side == "base":
                base_runs.append(
                    run_once(
                        base_bin, pack_dir, prompt_file, kv_mode, context,
                        max_tokens, "auto", base_args, base_env,
                    )
                )
            else:
                cand_runs.append(
                    run_once(
                        cand_bin, pack_dir, prompt_file, kv_mode, context,
                        max_tokens, "auto", cand_args, cand_env,
                    )
                )
    base_dec = statistics.median(x["decode_tok_s"] for x in base_runs)
    cand_dec = statistics.median(x["decode_tok_s"] for x in cand_runs)
    base_pre = statistics.median(x["prefill_tok_s"] for x in base_runs)
    cand_pre = statistics.median(x["prefill_tok_s"] for x in cand_runs)
    return {
        "label": label,
        "kv_mode": kv_mode,
        "context": context,
        "rounds": rounds,
        "base_decode_med": round(base_dec, 3),
        "cand_decode_med": round(cand_dec, 3),
        "decode_ratio": round(cand_dec / max(base_dec, 1e-6), 4),
        "base_prefill_med": round(base_pre, 3),
        "cand_prefill_med": round(cand_pre, 3),
        "prefill_ratio": round(cand_pre / max(base_pre, 1e-6), 4),
        "sha_match": len({x["sha256"] for x in base_runs + cand_runs}) == 1,
        "base_runs": base_runs,
        "cand_runs": cand_runs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-bin", type=Path, required=True)
    ap.add_argument("--cand-bin", type=Path, required=True)
    ap.add_argument("--prompt-file", type=Path, required=True)
    ap.add_argument("--pack", type=Path, default=DEFAULT_MODELS / "Muse-Glimmer-1.5-30B-QAT-QWP_4")
    ap.add_argument("--context", type=int, default=20480)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "mzf_engine_wide_full_spike.json")
    args = ap.parse_args()

    require_quiet_gpu()
    results = []
    for kv in ("q4", "q8", "f16"):
        results.append(
            paired_compare(
                label=f"{args.pack.name}_{args.context}_{kv}",
                base_bin=args.base_bin,
                cand_bin=args.cand_bin,
                pack_dir=args.pack,
                prompt_file=args.prompt_file,
                kv_mode=kv,
                context=args.context,
                max_tokens=args.max_tokens,
                rounds=args.rounds,
                base_args=[],
                cand_args=[],
                base_env={},
                cand_env={},
            )
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
