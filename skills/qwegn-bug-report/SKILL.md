---
name: qwegn-bug-report
description: "Diagnose Qwegn engine bugs on Apple Silicon using QW_DUMP_PSOS=1, QW_TRACE_ACTIVATIONS=1, and MTL_DEBUG_LAYER=1, isolate the failing subsystem, sanitize logs, and draft a GitHub issue for qwegnai/qwegn."
---

# Qwegn Bug Diagnosis & GitHub Issue Reporting

Use this skill when evaluating Qwegn (`qwg` / `qwg serve`) on a user's Mac and encountering a crash, Metal compiler failure, wrong/garbled output, OOM, or performance regression. Collect a minimal, one-round-trip diagnostic bundle and confirm with the user before filing on GitHub.

## Procedure

1. **Verify Binary, Hardware, Pack Integrity, and Duplicates:**
   ```bash
   qwg --version
   sw_vers
   system_profiler SPHardwareDataType SPDisplaysDataType | grep -E "Model Identifier|Chip|Total Number of Cores|Memory|Metal"
   qwg inspect <model-pack>
   gh issue list --repo qwegnai/qwegn --state all --search "<keywords>" --limit 10
   ```
   Confirm `"geometryGuard": "ok"` before attributing a failure to the engine.

2. **Reproduce Deterministically with a Neutral Prompt:**
   Bypass user profiles and sampling variance so the failure is reproducible:
   ```bash
   qwg run <model-pack> --no-profile --temperature 0 --max-tokens 16 --prompt "What is 2+2?"
   ```

3. **Run the 2-Minute Isolation Matrix (for Wrong Output or Runtime Errors):**
   - Test `--kv-mode f16` (isolates quantized KV cache).
   - Test `--mtp-drafts 0` (isolates speculative decoding).
   - On hybrid/GDN models, compare `--gdn-prefill chunked` vs `--gdn-prefill naive` (isolates prefill vs recurrent decode kernels).
   - On LSA-equipped dense/hybrid packs with prompts `> 2564` tokens, test `--lsa-mode off` (isolates sparse attention; note `--lsa-mode` is a no-op on HyperStream QSA packs such as `Qwen3.8-Flash-Next` and `Edge0-145B`).

4. **Capture the Compact Diagnostic Bundle (`stderr`):**
   ```bash
   QW_DUMP_PSOS=1 QW_TRACE_ACTIVATIONS=1 qwg run <model-pack> \
     --no-profile --temperature 0 --max-tokens 4 --prompt "What is 2+2?" \
     2> /tmp/qwg_trace.log
   ```
   - For later steps or specific layers, narrow with `QW_TRACE_ACTIVATIONS_STEPS=<N>` and `QW_TRACE_ACTIVATIONS_LAYERS=<lo-hi>`.
   - On `IOGPUCommandQueueErrorDomain` or `MTLCommandBufferErrorDomain` runtime faults, capture encoder-level fault attribution without `MTL_DEBUG_LAYER=1` abort overhead using `QW_CMD_BUFFER_DIAG=1`:
     ```bash
     QW_CMD_BUFFER_DIAG=1 QW_DUMP_PSOS=1 qwg run <model-pack> \
       --no-profile --temperature 0 --max-tokens 16 --prompt "What is 2+2?" \
       2> /tmp/qwg_cmd_diag.log
     ```
   - On suspected Metal compiler errors, silent GPU drops, or invalid bindings, also capture:
     ```bash
     MTL_DEBUG_LAYER=1 QW_DUMP_PSOS=1 qwg run <model-pack> \
       --no-profile --temperature 0 --max-tokens 4 --prompt "What is 2+2?" \
       2> /tmp/qwg_metal_debug.log
     ```

5. **Sanitize Logs and Draft the GitHub Issue:**
   - Redact personal paths and secrets (`sed "s|$HOME|~|g" /tmp/qwg_trace.log > /tmp/qwg_trace_clean.log`); never include API keys or private prompts.
   - Start the body with `> *Generated with AI assistance during engine evaluation.*`.
   - Include: title `[<subsystem>] <symptom> on <Chip> (<macOS>)`, environment snapshot, exact `qwg` command, isolation matrix results, and `<details>`-wrapped trace excerpts (or a sanitized `gh gist create` link if `> 60 KB`). See [reporting-bugs.md](../../docs/reporting-bugs.md) for the full schema.

6. **Request Explicit User Confirmation Before Submitting:**
   Show the sanitized draft to the user first. Only after explicit approval, create the issue:
   ```bash
   gh issue create --repo qwegnai/qwegn --label bug \
     --title "[<subsystem>] <symptom> on <Chip> (<macOS>)" \
     --body-file /tmp/qwg_issue_body.md
   ```

## Error Recovery

| Failure | Fix |
| :--- | :--- |
| `qwg inspect` fails `geometryGuard` or hash check | Re-download or re-pack the model (`qwg pull <repo>`) instead of filing an engine bug. |
| `qwg_trace.log` exceeds GitHub's 65 KB issue limit | Narrow with `QW_TRACE_ACTIVATIONS_LAYERS=0-3` / `--max-tokens 4`, or attach a sanitized gist via `gh gist create`. |
| `gh issue create` returns authentication or permission error | Run `gh auth status` to verify login, or hand the sanitized Markdown body directly to the user to paste in the browser. |
| Issue only reproduces under `qwg serve` (not `qwg run`) | Start `QW_DUMP_PSOS=1 QW_TRACE_ACTIVATIONS=1 qwg serve <pack> --no-profile`, send one `temperature: 0` request via `curl`, and attach server `stderr`. |
| `MTL_DEBUG_LAYER=1` aborts before trace lines flush | Capture the Metal validation error message verbatim alongside `QW_DUMP_PSOS=1` output and include both in the report. |
| `IOGPUCommandQueueErrorDomain` / `MTLCommandBufferErrorDomain` fails with opaque GPU code | Re-run with `QW_CMD_BUFFER_DIAG=1 QW_DUMP_PSOS=1` to enable `.encoderExecutionStatus` and pinpoint the exact failing Metal encoder. |
