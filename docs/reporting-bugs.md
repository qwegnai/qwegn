# Reporting Bugs & Diagnostic Tracing

Good bug reports let us pinpoint and fix an Apple Silicon kernel, runtime, or server issue in **one round-trip**—even on Mac hardware (`M1`/`M2`/`M3`/`M4`) we do not have physically attached.

> **Security issues:** Do **not** open a public GitHub issue. Follow [SECURITY.md](../SECURITY.md).

---

## 1. Quick Triage Matrix

| Symptom | Capture First | Key Isolation Switches |
| :--- | :--- | :--- |
| **`MTLCompilerService` crash or pipeline load error** | `QW_DUMP_PSOS=1` + full stderr backtrace | Check `qwg --version`, macOS version, and loaded `metallib` (`kernel.metallib` vs `kernel_m3.metallib`) |
| **Wrong, garbled, whitespace, or repeating tokens** | `QW_DUMP_PSOS=1 QW_TRACE_ACTIVATIONS=1` (`--no-profile --temperature 0 --max-tokens 4`) | `--kv-mode f16`, `--mtp-drafts 0`, `--lsa-mode off`, `--gdn-prefill naive\|regres\|chunked` |
| **Silent GPU drop / Metal command buffer error** | `MTL_DEBUG_LAYER=1 QW_DUMP_PSOS=1` | Compare `maxTPTG` in `[qwg-pso]` lines; test `QW_SIMULATE_GPU_FAMILY=apple8` |
| **OOM / swap / unexpected RAM usage** | `qwg plan --config <pack>/assets/config.json -c <ctx> --kv-mode <mode>` + stderr banner | `--memory-policy safe --os-reserve 16 --no-load-vision --stream-ngrams` |
| **Throughput regression** | `QW_DECODE_TRACE=1` / `QW_DECODE_PROFILE=1` / `QW_PREFILL_TIMER=1` | Always pass `--no-profile --temperature 0` and park GPU co-runners |

---

## 2. Built-In Diagnostic Environment Variables

All diagnostic probes are **opt-in** and incur zero steady-state overhead when unset. Output is written to `stderr` so `stdout` stays clean.

### 2.1 PSO Capability & Metallib Summary (`QW_DUMP_PSOS=1`)

Emits a single startup header describing the GPU family and loaded `.metallib`, followed by one deterministic, diff-friendly line per compiled `MTLComputePipelineState`:

```text
[qwg-pso] device="Apple M2 Max" family=Apple8 metal4=0 nax=0 dynCache=0 simulated=0 maxTPTGCap=none basis=rotated metallib="kernel_m3.metallib" path="/Applications/Qwegn.app/Contents/Resources/kernel_m3.metallib"
[qwg-pso] name=qwg_gdn_recurrent metallib=kernel_m3.metallib maxTPTG=512 effMaxTPTG=512 simdWidth=32 staticTGMem=8192
```

Use this to immediately spot:
- Wrong `.metallib` selection (`kernel.metallib` vs `kernel_m3.metallib`, or `rotated` vs `standard` basis).
- Hardware `maxTotalThreadsPerThreadgroup` stepping down below `1024` or `512` on Apple7/Apple8 (`M1`/`M2`) GPUs.
- Unexpectedly high `staticThreadgroupMemoryLength`.

### 2.2 Per-Layer / Per-Stage Activation Fingerprint (`QW_TRACE_ACTIVATIONS=1`)

Waits at sub-stage boundaries on traced steps (by default **step 0 = prefill last token** and **step 1 = first decode token**) and prints deterministic tensor statistics plus an exact byte-level SHA-256 prefix and top-5 head logits:

```text
[qwg-act] env model_type=qwen3_5_moe layers=40 hidden=2048 vocab=248320 kv=q4 gdn_prefill=chunked format=hq4g32 gpu="Apple M2 Max" family=Apple8 metal4=0 nax=0 maxTPTGCap=none
[qwg-act] step=0 phase=prefill pos=11 stage=embed dtype=f16 n=2048 l2=1.41234 min=-0.125 max=0.140625 nan=0 inf=0 sha256=8f3c91a4b2d0e71c first4=[0.012,-0.004,0.031,0.008]
[qwg-act] step=0 phase=prefill pos=11 layer=0 stage=attn dtype=f16 n=2048 l2=2.84102 min=-0.421875 max=0.515625 nan=0 inf=0 sha256=4a19d802c5f1e30b first4=[-0.021,0.055,0.011,-0.018]
[qwg-act] step=0 phase=prefill pos=11 stage=logits_top5 vocab=248320 selected=19 top5=[19:21.4375,220:17.1250,15:16.8125,17:16.2500,16:15.9375]
```

Optional narrow filters (keep logs small when bisecting a deep layer or later token):

| Variable | Values | Effect |
| :--- | :--- | :--- |
| `QW_TRACE_ACTIVATIONS` | `1` (default: steps `0..1`), `<N>` (`0..<N>`), `all` | Enables per-stage activation & `logits_top5` fingerprinting |
| `QW_TRACE_ACTIVATIONS_STEPS` | `<N>` or `all` | Overrides the number of steps traced |
| `QW_TRACE_ACTIVATIONS_LAYERS` | e.g. `0-3`, `0,1,39`, `12` | Restricts per-layer lines to specific virtual layer indices |

**Bisecting two Macs line-by-line:**

```bash
diff -u m5_trace.log m2_trace.log | grep -E '^[+-]\[qwg-(pso|act)\]' | head -n 60
```

The first line where `sha256` or `l2` diverges names the exact `(step, phase, layer, stage)` kernel that broke.

### 2.3 Metal API Validation (`MTL_DEBUG_LAYER=1`)

When a kernel silently drops or reads out of bounds, run with Apple's Metal debug layer enabled:

```bash
MTL_DEBUG_LAYER=1 QW_DUMP_PSOS=1 qwg run <model-pack> \
  --no-profile --temperature 0 --max-tokens 4 --prompt "What is 2+2?" \
  2> qwg_metal_debug.log
```

---

## 3. What to Include in Every Bug Report

1. **Check for duplicates first:** Search [existing issues](https://github.com/qwegnai/qwegn/issues) (`gh issue list --repo qwegnai/qwegn --state all --search "<symptom>"`).
2. **Environment snapshot:**
   ```bash
   qwg --version
   sw_vers
   system_profiler SPHardwareDataType SPDisplaysDataType | grep -E "Model Identifier|Chip|Total Number of Cores|Memory|Metal"
   xcodebuild -version 2>/dev/null || true
   ```
3. **Pack verification:** Run `qwg inspect <pack-path-or-name>` and confirm `"geometryGuard": "ok"` (rules out partial or corrupt downloads).
4. **Minimal deterministic reproduction:** Always include `--no-profile --temperature 0` and a short neutral prompt (`"What is 2+2?"`), plus the exact model pack name/HF repo ID.
5. **2-minute isolation check** (for wrong output):
   - Baseline: `--no-profile --temperature 0 --max-tokens 16`
   - KV isolation: add `--kv-mode f16`
   - Speculation isolation: add `--mtp-drafts 0`
   - Hybrid/GDN prefill isolation (if applicable): test `--gdn-prefill naive` vs `--gdn-prefill chunked`
   - Long-context sparse isolation (if `prompt > 2564` tokens): add `--lsa-mode off`
6. **Single-round-trip trace:** Attach the sanitized `qwg_trace.log` from `QW_DUMP_PSOS=1 QW_TRACE_ACTIVATIONS=1 ... --max-tokens 4`.
7. **Sanitize before uploading:** Remove personal home paths (`$HOME/...` -> `~/...`), API keys, auth headers, private prompts, and proprietary repository text.

---

## 4. Protocol for External AI Agents Evaluating Qwegn

If you are an AI coding or evaluation agent (**Claude Code**, **Codex**, **OpenCode**, **Hermes**, **Cursor**, etc.) evaluating Qwegn on a user's machine and you encounter a suspected engine bug, follow this protocol (also packaged as an installable skill at [`skills/qwegn-bug-report/SKILL.md`](../skills/qwegn-bug-report/SKILL.md)):

1. **Verify the environment & pack first:**
   - Run `qwg --version` and `qwg inspect <pack>` to rule out stale binaries or corrupt packs.
   - Check for existing reports: `gh issue list --repo qwegnai/qwegn --state all --search "<keywords>"`.
2. **Reproduce deterministically:**
   - Re-run with `--no-profile --temperature 0 --max-tokens 16` on a short, non-sensitive prompt (`"What is 2+2?"`) so saved `~/.qwg/profiles/*.json` settings and stochastic sampling are eliminated.
3. **Run the fast isolation matrix:**
   - Test `--kv-mode f16`, `--mtp-drafts 0`, and (for hybrid GDN models) `--gdn-prefill naive` vs `chunked` so the issue immediately narrows the failing subsystem.
4. **Capture the compact diagnostic bundle:**
   ```bash
   QW_DUMP_PSOS=1 QW_TRACE_ACTIVATIONS=1 qwg run <model-pack> \
     --no-profile --temperature 0 --max-tokens 4 --prompt "What is 2+2?" \
     2> /tmp/qwg_trace.log
   ```
   - If the failure involves a GPU crash, silent zero output, or Metal error, also capture a `MTL_DEBUG_LAYER=1` run.
   - If the bug only appears on a later step or layer, narrow with `QW_TRACE_ACTIVATIONS_STEPS=<N>` and `QW_TRACE_ACTIVATIONS_LAYERS=<lo-hi>` to keep logs concise.
5. **Sanitize & format the draft issue:**
   - Strip usernames/home paths (`sed "s|$HOME|~|g"`), tokens, and private prompt content.
   - Start the issue body with the disclosure line:
     `> *Generated with AI assistance during engine evaluation.*`
   - Use a descriptive title: `[<subsystem>] <concise symptom> on <Apple Chip> (<macOS version>)` (e.g., `[gdn/metal] Garbled decode after token 1 on M2 Max (macOS 26.7.3)`).
   - Wrap multi-hundred-line traces inside `<details><summary>...</summary>...</details>` or upload via `gh gist create` if the log exceeds GitHub's 65 KB comment limit.
6. **Mandatory human confirmation gate (NEVER skip):**
   - Present the complete, sanitized issue title and body to the user and **wait for explicit confirmation** before executing `gh issue create`:
     ```bash
     gh issue create --repo qwegnai/qwegn --label bug \
       --title "[<subsystem>] <symptom> on <Chip> (<macOS>)" \
       --body-file /tmp/qwg_issue_body.md
     ```
   - Never fabricate hardware telemetry, never omit failed isolation checks, and never submit issues autonomously without user approval.
