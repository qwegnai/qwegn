#!/usr/bin/env python3
"""Wave 4.2 Law 32 spike harness: GQA > 8 dense & sparse paged NAX prefill."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def run_cmd(cmd: list[str], cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)


def ensure_quiet_gpu() -> None:
    res = run_cmd(["./Scripts/preflight.sh", "--require-quiet-gpu"])
    if res.returncode != 0:
        sys.stderr.write(res.stdout + res.stderr)
        raise SystemExit(2)


def make_synthetic_prompt(path: Path, approx_tokens: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    needle = "The secret launch passkey for station ALPHA-7 is 849201.\n"
    filler = (
        "Telemetry log entry: unified memory controller steady, cache lines warm, "
        "attention tiles aligned to 32-token blocks without overflow.\n"
    )
    repeats = max(8, approx_tokens // 24)
    mid = repeats // 2
    lines = [filler] * mid + [needle] + [filler] * (repeats - mid)
    lines.append("What is the secret launch passkey for station ALPHA-7? Reply with the number only.\n")
    path.write_text("".join(lines), encoding="utf-8")


def capture_greedy_sha(binary: Path, pack: Path, prompt: Path, kv: str, ctx: int) -> str:
    cmd = [
        str(binary), "run", str(pack),
        "--prompt-file", str(prompt),
        "--context-tokens", str(ctx),
        "--kv-mode", kv,
        "--temperature", "0",
        "--max-tokens", "32",
        "--mtp-drafts", "0",
        "--no-profile",
        "--no-memory-pack",
        "--log-level", "none",
    ]
    res = run_cmd(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"greedy run failed ({res.returncode}): {res.stderr[-400:]}")
    return hashlib.sha256(res.stdout.encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Wave 4.2 GQA>8 paged NAX prefill paired A/B spike.")
    parser.add_argument("--base-bin", required=True, type=Path, help="Fresh master release qwg binary.")
    parser.add_argument("--cand-bin", required=True, type=Path, help="Candidate release qwg binary.")
    parser.add_argument("--base-metallib", required=True, type=Path, help="Baseline kernel.metallib path.")
    parser.add_argument("--cand-metallib", required=True, type=Path, help="Candidate kernel.metallib path.")
    parser.add_argument(
        "--pack",
        type=Path,
        default=Path.home() / ".qwg/models/Muse-Glimmer-1.5-30B-QAT-QWP_4",
        help="Target GQA-16 model pack path.",
    )
    parser.add_argument("--rounds", type=int, default=4, help="Alternating paired A/B rounds (>=4).")
    parser.add_argument("--kv-modes", nargs="+", default=["q4", "q8", "f16"], help="KV modes to test.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "out/spike_gqa16_paged_prefill")
    args = parser.parse_args()

    ensure_quiet_gpu()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: list[dict[str, object]] = []

    for label, approx_toks, ctx in [("4k", 4096, 8192), ("20k", 20480, 24576)]:
        prompt_file = args.out_dir / f"prompt_{label}.txt"
        make_synthetic_prompt(prompt_file, approx_toks)
        for kv in args.kv_modes:
            base_sha = capture_greedy_sha(args.base_bin, args.pack, prompt_file, kv, ctx)
            cand_sha = capture_greedy_sha(args.cand_bin, args.pack, prompt_file, kv, ctx)
            if base_sha != cand_sha:
                raise SystemExit(f"PARITY FAIL [{label} {kv}]: base={base_sha} cand={cand_sha}")
            out_json = args.out_dir / f"paired_{label}_{kv}.json"
            if out_json.exists():
                out_json.unlink()
            options = [
                "--context-tokens", str(ctx),
                "--kv-mode", kv,
                "--temperature", "0",
                "--mtp-drafts", "0",
                "--no-profile",
                "--no-memory-pack",
            ]
            pair_cmd = [
                sys.executable, str(ROOT / "Scripts/paired_perf.py"),
                "--strict",
                "--samples", str(args.rounds),
                "--warmups", "1",
                "--baseline", str(args.base_bin),
                "--candidate", str(args.cand_bin),
                "--baseline-metallib", str(args.base_metallib),
                "--candidate-metallib", str(args.cand_metallib),
                "--model", str(args.pack),
                "--model-id", args.pack.name,
                "--prompt-file", str(prompt_file),
                "--max-tokens", "64",
                "--options-json", json.dumps(options),
                "--output", str(out_json),
            ]
            res = run_cmd(pair_cmd)
            if res.returncode != 0:
                sys.stderr.write(res.stdout + res.stderr)
                return res.returncode
            summary.append({
                "prompt": label, "kv": kv, "sha256": base_sha,
                "parity": True, "artifact": str(out_json),
            })

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"gqa16_paged_prefill spike complete: {len(summary)} parity-verified A/B pairs -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
