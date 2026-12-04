---
name: qwegine-sdlc-and-architecture
description: >-
  Use when starting a Qwegn worktree task, designing a new feature/subsystem,
  running a pre-coding YAGNI/architecture critic, delegating read-only
  subagents, or logging SDLC/tool friction.
metadata:
  internal: "true"
---

# Qwegn SDLC, Architecture Gate & Papercut Runbook

Follow these five steps on every Qwegn engineering task to prevent scope creep, dirty-GPU contamination, and wasted retries (`AGENTS.md` Laws 1–5, 16–22, 31–33).

## Procedure

1. **Preflight & Isolated Worktree (`Law 2`, Code Mode):**
   - Run `./Scripts/preflight.sh` (pass `--require-quiet-gpu` before GPU tests/benchmarks to check co-runners and `~/.qwg/qwg-engine.lock`).
   - When sequenced after another active conversation (`@[conversation:"..."]`) or external GPU job, never kill foreign PIDs or poll with `sleep`: inspect the sibling's `transcript.jsonl` tail + `./Scripts/preflight.sh` and defer via `schedule` (`DurationSeconds`) until both the sibling's final step and `engine_lock: free` confirm completion.
   - Create an isolated worktree and branch from `master` before editing any file:
     ```bash
     git worktree add -b feat/<task> .worktrees/<task> master
     ```
2. **Pre-Coding Architecture & YAGNI Scope Gate (`ADR-012`, `ADR-019`, `ADR-022`):**
   - Read relevant `specs/` files and verify layer boundaries (`python3 Scripts/lint_package_dag.py` and `python3 Scripts/lint_capability_seams.py`).
   - Enforce headless-first scope: `0` new `/ui` tabs, `0` new `Qwegn.app` `440pt` cards, `0` new `QWKnobRegistry` knobs unless human-operated weekly, and `/mcp` kept `<= 16` cohesive tools.
   - Check [disqualified-patterns.md](./references/disqualified-patterns.md) before proposing UI chrome, native agents, Swift quantizers, or unprivileged hardware gauges.
   - Gate any speculative compute/transport subsystem (ANE offload, multi-Mac cluster, new quant/attention paradigm) behind a bounded `Scripts/spike/` paired A/B (`>= +10%` or noise-floor separation + `100%` SHA-256 parity, `<= 2` attempts) before touching `Sources/`.
3. **Read-Only Grounding & Separate Critic (`Law 3`, `Law 19`):**
   - Delegate bounded read-only codebase audits and pre-implementation / post-fix critics to isolated subagents returning `VERDICT: PASS|FAIL|PARTIAL` with evidence. Keep judge and builder separate; never poll background runs in a sleep loop.
   - **Stage shell outputs before spawning `egm-*` auditors:** Built-in `egm-*` subagents expose `read_file` only (no shell or grep tools). Run bounded read-only commands (`git log`, `git diff --stat`, targeted `git diff`, `rg` scans, and `Scripts/lint_*.py` / `check_metallib_target.py`) into the conversation's `scratch/` directory first and pass those exact absolute file paths in the initial prompt to avoid a `VERDICT: PARTIAL` round-trip.
4. **Log Friction Immediately (`Law 21`, `Law 33`):**
   - After 2 identical failures, stop and change strategy. Whenever hitting a broken flag, stale skill step, wrong doc, or silent error, record it once via `Scripts/log_papercut.py`:
     ```bash
     python3 Scripts/log_papercut.py log --area script --target "<name>" --tried "<cmd>" --expected "<want>" --actual "<err>" --fix "<fix>"
     ```
5. **Gate, Merge & Clean Only Your Own Worktree:**
   - Before merging any change touching MCP tool schemas, HTTP routes, CLI flags, or subsystem contracts, sync the corresponding `specs/*.md`, `skills/*/SKILL.md`, and `skills/README.md` (and flag or sync any mirrored user skill copy under `~/.gemini/config/skills/`).
   - Run `make lint && ./Scripts/ci.sh`, record the change under `## [Unreleased]` in `CHANGELOG.md` (zero bare `@` tokens, no version bump), merge to `master`, remove temporary `.venv-oracle`/`Scripts/spike/out` symlinks, and delete **only** your own `.worktrees/<task>` and feature branch.

## Error Recovery

| Failure | Fix |
| :--- | :--- |
| Editing in primary checkout (`[primary]` warning from `./Scripts/preflight.sh`) | Stash or reset primary checkout, create `.worktrees/<task>`, and `cd .worktrees/<task>` before editing. |
| Active GPU co-runner or `engine_lock: held` (`gpu_idle: NO`) | Park your own `Qwegn.app` / `qwg serve`; if held by another session/training job, either wait via `schedule` (`DurationSeconds`) when requested or hand the operator one copy-paste command and stop (`Law 8`, `Law 12`). |
| Parallel `swift test` `.build` lock contention or GPU failure | Run `swift test --no-parallel` strictly one SwiftPM invocation per checkout (`Law 13`). |
| Same experiment/build fix failed twice (`Law 21`) | Stop, run `python3 Scripts/log_papercut.py log ...`, and escalate or switch strategy — never attempt a 3rd identical retry. |
| Leftover `.venv-oracle` or `Scripts/spike/out` symlink blocks commit | Run `rm -f .venv-oracle Scripts/spike/out out/vision_decision_oracle` before `git commit` or `git worktree remove`. |
| `QWChatTemplateGoldenTests` / `QWAttn*` golden tests fail in worktree (`Scripts/spike/out` missing) | Untracked golden fixtures live only in the primary checkout; run golden-fixture suites on `master` post-merge (or symlink `Scripts/spike/out` temporarily and clean up before commit). |
| Read-only `egm-*` auditor returns `VERDICT: PARTIAL` citing missing shell/grep tools | Capture `git log`, `git diff`, `rg`, and linter outputs into `scratch/` in the orchestrator and send those exact file paths via `send_message` to complete the audit in one turn. |
| Merged MCP/API/Vault contract change with stale `specs/` or `skills/` | Sync affected `specs/*.md`, `skills/*/SKILL.md`, and `skills/README.md` in a follow-up worktree, pass `make lint` (`lint_skills.py`), merge, and sync any mirrored user skill copy. |
