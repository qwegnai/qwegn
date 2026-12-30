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
   - Read relevant `specs/` files, review [security-invariants.md](./references/security-invariants.md), and verify layer/dead-code boundaries (`python3 Scripts/lint_package_dag.py`, `python3 Scripts/lint_capability_seams.py`, and `python3 Scripts/lint_dead_code.py --check-test-only --check-webui --strict`); keep test-only helpers in `Tests/<Target>/Support/` (never `Sources/`) and never leave silent `{}` default implementations on required protocol methods (`QWTrunkExecutor`).
   - Enforce headless-first scope: `0` new `/ui` tabs, `0` new `Qwegn.app` `440pt` cards, `0` new `QWKnobRegistry` knobs unless human-operated weekly, and `/mcp` kept `<= 16` cohesive tools.
   - Check [disqualified-patterns.md](./references/disqualified-patterns.md) before proposing UI chrome, native agents, Swift quantizers, or unprivileged hardware gauges.
   - Before starting any external-critique or research-paper spike, write a primary-source claim-vs-code/hardware-roofline truth table, gate speculative compute/transport subsystems behind a bounded `Scripts/spike/` paired A/B (`>= +10%` or noise-floor separation + `100%` SHA-256 parity, `<= 2` attempts) before touching `Sources/`, and archive rejected spike patches outside `master`.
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
   - Check `pgrep -fl "swift-build|swift-test"` before SwiftPM runs (`Law 13`); if a sibling worktree advances `master`, `git rebase master` and re-run targeted gates before `git merge --ff-only`.
   - For external community PRs, preserve original commit authorship across dual-repo sync, add the contributor's GitHub handle (never private email) to `CONTRIBUTORS.md` / `README.md`, and verify via `gh api repos/qwegnai/qwegn/contributors`.
   - **3-tier test & build cadence (`Law 13`, `Law 14`):** (a) *Inner edit loop:* run targeted `swift test --filter <Suite>` (with `QW_METALLIB_PRIMARY_ONLY=1 ./Scripts/build_metallib.sh` for local M5 kernel edits, and targeted `QW_SIMULATE_GPU_FAMILY=apple8 MTL_DEBUG_LAYER=1 swift test --skip-build --filter <Suite>` for M1–M4 / `LOW_GPR` branches); (b) *Per-wave commit gate:* run targeted suites + `make lint` (~15s warm via per-function AGX cache; never prefix `make lint` with `make metallib && python3 Scripts/check_metallib_target.py`, and skip full `verify_m_family.sh` / release builds on intermediate waves); (c) *Branch-merge milestone gate:* run `make lint && ./Scripts/ci.sh` (bounded-parallel GPU parity `--num-workers 4` + `< 10s` `--no-parallel` fault/latency tail + single-pass `swift build -c release`) and `./Scripts/verify_m_family.sh` **once** before merging `.metal`/`.metalh`/dispatch changes.
   - After `make lint && ./Scripts/ci.sh` passes, record the change under `## [Unreleased]` in `CHANGELOG.md` (zero bare `@` tokens, no version bump), merge to `master`, `unlink` temporary `.venv-oracle`, `Scripts/spike/out`, and `out/vision_decision_oracle` symlinks **before** `git worktree remove --force`, delete **only** your own feature branch, re-run `./Scripts/build_metallib.sh` in the primary checkout whenever a merged commit touched `.metal`/`.metalh`, and run a single-pass `swift build -c release` in the primary checkout when running live release QA from `master`.

## Error Recovery

| Failure | Fix |
| :--- | :--- |
| Editing in primary checkout (`[primary]` warning from `./Scripts/preflight.sh`) | Stash or reset primary checkout, create `.worktrees/<task>`, and `cd .worktrees/<task>` before editing. |
| Active GPU co-runner or `engine_lock: held` (`gpu_idle: NO`) | Park your own `Qwegn.app` / `qwg serve`; if held by another session/training job, either wait via `schedule` (`DurationSeconds`) when requested or hand the operator one copy-paste command and stop (`Law 8`, `Law 12`). |
| Uncapped `swift test --parallel` GPU watchdog timeout or `.build` lock contention | Keep strictly one SwiftPM invocation per checkout, cap GPU parity workers (`--parallel --num-workers 4` in `make test`, `--num-workers 2` under `MTL_DEBUG_LAYER=1`), and isolate `QWHALTests`/`QWAllocTests`/`QWStateTests`/Vault latency suites in the `--no-parallel` tail (`Law 13`). |
| Same experiment/build fix failed twice (`Law 21`) | Stop, run `python3 Scripts/log_papercut.py log ...`, and escalate or switch strategy — never attempt a 3rd identical retry. |
| Leftover `.venv-oracle` or `Scripts/spike/out` symlink blocks commit | Run `rm -f .venv-oracle Scripts/spike/out out/vision_decision_oracle` before `git commit` or `git worktree remove`. |
| `QWChatTemplateGoldenTests`, `QWAttn*`, or `./Scripts/verify_m_family.sh` fail in worktree (`Scripts/spike/out` or `out/vision_decision_oracle` missing) | Untracked golden fixtures live only in the primary checkout; either run on `master` post-merge or create temporary symlinks (`ln -sfn`) for `Scripts/spike/out` and `out/vision_decision_oracle` guarded by `trap 'rm -f Scripts/spike/out out/vision_decision_oracle' EXIT`. |
| Read-only `egm-*` auditor returns `VERDICT: PARTIAL` citing missing shell/grep tools | Capture `git log`, `git diff`, `rg`, and linter outputs into `scratch/` in the orchestrator and send those exact file paths via `send_message` to complete the audit in one turn. |
| Merged MCP/API/Vault contract change with stale `specs/` or `skills/` | Sync affected `specs/*.md`, `skills/*/SKILL.md`, and `skills/README.md` in a follow-up worktree, pass `make lint` (`lint_skills.py`), merge, and sync any mirrored user skill copy. |
| Primary `master` A/B runs stale kernels after merging a Metal worktree | `Sources/QWMetal/*.metallib` are gitignored; run `./Scripts/build_metallib.sh` in the primary checkout immediately after merging `.metal`/`.metalh` edits. |
| `MTLCreateSystemDefaultDevice()` returns `nil` in agent shell | Check `env \| grep SANDBOX_RUNTIME`; macOS seatbelt sandboxes hide Metal devices — hand the GPU command to the operator or run outside the sandbox. |
| `qwg` OOMs or refuses load while `mlx-serve` holds UMA | Unload explicitly via `curl -sX POST http://127.0.0.1:<mlx_port>/v1/unload-model` and verify free RAM before starting `qwg`. |
| Debug `swift test` crashes with `SIGBUS` / `EXC_BAD_ACCESS` in `___chkstk_darwin` | macOS worker threads have a `512 KiB` stack; box large immutable runtime structs (`GdnW`/`AttnW`/`MoEW`/`LayerW`) as `final class ...: @unchecked Sendable` and un-nest large frames. |
| Interactive CLI (`hermes mcp remove`) hangs background automation | Pass explicit non-interactive stdin + timeout (e.g. `input="y\n", timeout=30`) or edit config files directly. |
| `swift build -c release --product qwg --product qwg-menu` leaves `.build/release/qwg` stale | SwiftPM honors only the last `--product` flag; run one unified `swift build -c release` (builds all release executables in a single graph pass) and check `ls -lh .build/release/` timestamps before live QA. |
| `qwg serve --prefix-cache` exits nonzero (`not honoured by qwg serve`) | Omit `--prefix-cache` on `qwg serve` (warm RAM prefix cache is enabled by default via `--warm-cache-limit`; `--prefix-cache` is `qwg run` only). |
| `make build` in primary checkout risks crashing running `Qwegn.app` or live QA hits single-engine lock | Check `pgrep -af 'Qwegn\.app/Contents/MacOS/qwg'` first; never overwrite active `.app` binaries in place — quit cleanly via `osascript -e 'quit app "Qwegn"'` (with user consent) before rebuilding `Qwegn.app` or running live `qwg run`/`qwg serve`. |
