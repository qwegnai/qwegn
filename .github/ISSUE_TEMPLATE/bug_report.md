---
name: Bug report
about: Report a crash, Metal compiler error, wrong/garbled output, OOM, or regression
labels: bug
---

<!-- If filed with AI assistance, keep the disclosure line below. For full capture instructions, see docs/reporting-bugs.md. -->
<!-- > *Generated with AI assistance during engine evaluation.* -->

### Summary & Symptom Class

- [ ] Crash / Metal compiler error (`MTLCompilerService` / PSO creation failure)
- [ ] Wrong, garbled, or repeating output (diverges from expected greedy tokens)
- [ ] OOM / unexpected memory spike
- [ ] Performance regression
- [ ] Server / API / MCP / Menu Bar bug

**What happened:**

**What you expected:**

### Environment Snapshot

Run and paste the output (redact personal paths if needed):

```bash
qwg --version
sw_vers
system_profiler SPHardwareDataType SPDisplaysDataType | grep -E "Model Identifier|Chip|Total Number of Cores|Memory|Metal"
xcodebuild -version 2>/dev/null || true
```

```text
<!-- Paste environment output here -->
```

### Model Pack & Minimal Reproduction

- **Model pack (HF repo ID or local name):**
- **Pack integrity (`qwg inspect <pack>`):** `geometryGuard: ok` / failed (paste error)
- **Exact command** (use `--no-profile --temperature 0` for output bugs):

```bash
qwg run <model-pack> --no-profile --temperature 0 --max-tokens 16 --prompt "What is 2+2?"
```

### Quick Isolation Checks (for Wrong Output / Metal Bugs)

- Does `--kv-mode f16` change the result? (`yes` / `no` / `not tested`)
- Does `--mtp-drafts 0` (disabling speculation) change the result? (`yes` / `no` / `not tested`)
- For hybrid/GDN models, does `--gdn-prefill naive` vs `chunked` change token 1 vs token 2+?

### Diagnostic Trace Log

For wrong output, GPU errors, or M1–M4 hardware issues, capture PSO capabilities and step 0–1 activation fingerprints in one run:

```bash
QW_DUMP_PSOS=1 QW_TRACE_ACTIVATIONS=1 qwg run <model-pack> \
  --no-profile --temperature 0 --max-tokens 4 --prompt "What is 2+2?" \
  2> qwg_trace.log
```

If a silent Metal drop or GPU fault is suspected, also run with `MTL_DEBUG_LAYER=1`.

<details>
<summary>Diagnostic log (redacted — remove personal usernames, paths, API keys, and private prompts)</summary>

```text
<!-- Paste qwg_trace.log (or link a sanitized gist for large logs) -->
```

</details>
