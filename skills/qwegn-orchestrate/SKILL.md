---
name: qwegn-orchestrate
description: "Supervise background subagents with qwg_supervise, shortlist skill catalogs with qwg_skill_select, route model tiers with qwg_route_turn, batch-verify claims with qwg_verify_claims, or score rubrics with qwg_decide."
---

# Calibrated Multi-Agent Orchestration & Claim Verification

Offload binary gates, closed-set rubrics, worker supervision, skill shortlisting, model routing, and batch claim verification to Qwegn's calibrated decision sidecar instead of burning generative turns.

## Procedure

1. **Supervise Background Subagents & Jobs (`qwg_supervise`):**
   - Pass `{ "task_id": "...", "exit_code": int?, "seconds_since_output": num, "tail_output": "<last ~1500 chars>", "consecutive_alerts": int }` to `qwg_supervise`.
   - Follow the fact-overridden `verdict` (`180s` silence and nonzero `exit_code` override probabilities; `alert_after = 2` buffers single-poll jitter via `next_consecutive_alerts`): keep polling on `continue`; stop on `done`; intervene or re-scope on `alert` / `escalate` (packed sidecars also emit `is_looping` and `goal_drift` signals).
2. **Shortlist Large Skill Catalogs (`qwg_skill_select`):**
   - When `>= 30` skills exist and relevance is uncertain, call `qwg_skill_select` with `user_turn`, `catalog: [{"name", "description", "path"}]`, and `max_selected: 3`, loading `SKILL.md` only for returned `selected` finalists (automatically uses multi-choice or packed isolated binary waves per sidecar capabilities).
3. **Route Model Tiers (`qwg_route_turn`) & Score Rubrics (`qwg_decide`):**
   - Call `qwg_route_turn` (`prompt`, `context_tokens`, `current_tier`, `has_tools`) before subagent dispatch while honoring the `>= 32K` sticky-context guard.
   - Call `qwg_decide` with `questions` plus optional `layout` (`auto|accuracy|throughput|coupled`), `anti_bias: true`, `abstain_below`, or zero-copy screened `state_vault_query` (+ `workspace_root`, `vault_max_tokens` <= `16384`). Inspect `qwg_status` `sidecar.capabilities.supportedKinds` before requesting optional kinds (`read`, `box`, `multiple`).
4. **Batch-Verify Claims or Full Draft Answers (`qwg_verify_claims`):**
   - Before finalizing reviews, reports, or citation-heavy edits, call `qwg_verify_claims` with explicit `claims: [...]` **or** `answer_text` (+ optional `max_claims`, auto-stripping `<think>` and code blocks via `QWClaimExtractor`), paired with inline `evidence` or `vault_query` (+ `workspace_root`), `rubric` (`entailment|compliance|binary`), and optional `anti_bias: true`, `abstain_below`, `flagged_only: true`.
   - Inspect `flagged_count`, per-claim `verdict`/`confidence`, and returned `vault_citations`; fail closed if `state_injection_detected` or quarantine errors occur. Check `qwg_status` `sidecar.state_cache` and `sidecar.bicameral` counters to monitor live State-KV reuse and audit/firewall telemetry.

## Error Recovery

| Failure | Fix |
| :--- | :--- |
| `qwg_route_turn` returns low-confidence routing (`< 0.70`) | Keep the active heavy tier (fail open) so warm KV prefix caches are preserved. |
| `qwg_supervise` returns `continue` with incremented `next_consecutive_alerts` | Pass `next_consecutive_alerts` on the next poll and intervene once `verdict` reaches `alert` or `escalate`. |
| `qwg_decide` returns `unsupportedCapability` (`code: 400`) | Check `qwg_status` `sidecar.capabilities.supportedKinds` and restrict `kind` to supported kinds (`noul`, `choice`, `score`, etc.). |
| `qwg_verify_claims` fails closed on state injection canary or 100% quarantine | Do not trust recalled passages; narrow `vault_query` or inspect the flagged workspace files manually before retrying. |
| `qwg_status` reports `sidecar_loaded: false` | Run `/qwegn-mcp-setup` or start `qwg serve` with `--decision-model` before invoking orchestration tools. |
