---
name: qwegine-release
description: "Execute an owner-requested Qwegn version bump, local build/codesign, GitHub release verification, and cleanup."
disable-model-invocation: true
metadata:
  internal: "true"
---

# Qwegn Release Preparation, Publish & Verification (`/qwegine-release`)

Run this workflow **only** when the owner explicitly requests publishing a release (`AGENTS.md` Verification footer). Normal feature merges to `master` record changes under `## [Unreleased]` without bumping versions.

## Procedure

1. **Pre-Flight Cleanliness & Symlink Removal:**
   - In temporary release worktrees, remove symlinks only (`for p in .venv-oracle Scripts/spike/out out/vision_decision_oracle; do [ -L "$p" ] && rm "$p"; done`) — never delete those real directories in the primary checkout — and ensure `git status --porcelain` is clean (`clean_src` requirement).
   - Refresh primary-checkout oracle fixtures not covered by `Scripts/generate_goldens.sh` (e.g., `.venv-oracle/bin/python Scripts/oracle/vision_decision_oracle.py`) before tagging.
2. **Synchronize Version & ASD-STE100 Zero-Mention Release Notes (`Law 36`):**
   - Pick patch/minor/major per accumulated changes since the last tag. In one release-preparation commit, update: `Sources/Foundation/QWCore/QWVersion.swift`, `CHANGELOG.md` (rename `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD`; add `### Cumulative Highlights Since Previous Public Release (vA.B.C -> vX.Y.Z)` if multiple versions accumulated), `README.md` (badge, table, BibTeX), `CITATION.cff`, `assets/qwegn_vs_mtplx_race.svg` (machine card version), and `docs/tuning.md`.
   - Write `CHANGELOG.md` and the GitHub Release body in scannable **ASD-STE100** format (`Law 36`): refresh any stale `## [Unreleased]` 2-sentence plain-text lead (`<= 20` words each) to cover all headline pillars since the last tag, add a compact Markdown table for headline race/benchmark comparisons (labeling cross-chip gains with exact measured hardware, e.g., `M1–M4 (measured on 16 GB M1 Pro)` vs `M5 Max`), and write single-sentence bullets (`**Topic (+X%):** ...`, sorted largest gain first, zero filename-list dumps, optional 1-line `brew` snippet on GitHub Release). Use active voice, plain approved verbs, zero prose `-ing` participles outside backticks, and `<= 25` rendered words/sentence (`<= 20` preferred, counting tokens inside backticks).
   - Keep the pre-tag `docs/tuning.md` Evidence column strictly calibrated to already-observed pre-tag gates and benchmarks — never claim a completed GitHub `release`/`ci` artifact audit before tagging (`Law 29`).
   - Run a rendered-token check (including backticked words) confirming zero bare `@` tokens (including `@4K`/`@1M`), zero prose `-ing` participles, and `<= 25` words/sentence before committing `CHANGELOG.md`. If local `vX.Y.Z` tags are missing, derive the commit range from `git log --grep="prepare v"` or `git fetch public tag vX.Y.Z`.
3. **Pre-Release Read-Only Swarm Audit (`Law 19`):**
   - Before tagging, stage `git log --oneline <lastTag>..HEAD`, `git diff --stat`, `Sources/`/`uncommitted` patches, Law 25 `.contents()` hits, and `lint_*` + `check_metallib_target.py` outputs in `scratch/` (so read-only `egm-*` reviewers have full evidence via `read_file`), then run parallel reviewers covering (a) Metal/LSA barriers & M1–M4 gates, (b) runtime parity, `Law 25` pointer hoisting & `Law 18` clean trunk, and (c) `CHANGELOG.md` completeness, zero bare `@` mentions, zero `$HOME` leaks, and pre-tag claim calibration. Fix any `FAIL` in a worktree and re-audit to `VERDICT: PASS`.
4. **Run Full Gate, Build & `CFBundle` Codesign Verification:**
   - Park `Qwegn.app` / `qwg serve` (`osascript -e 'tell application "Qwegn" to quit'`), then run `make ci && make test && ./Scripts/verify_m_family.sh && make build` serially (`make test` prints exact XCTest counts, whereas `Scripts/ci.sh` tails 5 lines; when summarizing `All tests` totals, parse `Executed`, `skipped`, and `failures` independently so bundles with `with N tests skipped, 0 failures` are not dropped).
   - Run an Xcode 26 type-checker timing sweep before committing/tagging (local Xcode 27 silently accepts slow expressions that time out on `macos-26` Xcode 26):
     ```bash
     for p in qwg qwg-menu qwg-smc-helper; do
       swift build --scratch-path /tmp/tc-verify -Xswiftc -Xfrontend -Xswiftc -warn-long-expression-type-checking=250 --product "$p"
     done && rm -rf /tmp/tc-verify
     ```
   - Verify `.build/release/qwg --version`, `.build/release/Qwegn.app/Contents/MacOS/qwg --version`, `.build/release/Qwegn.app/Contents/MacOS/qwg-agent version`, and nested `Contents/Resources/*.bundle` normalization (`Scripts/build_app.sh` / `Scripts/build_pkg.sh`) via:
     ```bash
     /usr/bin/codesign --verify --deep --strict .build/release/Qwegn.app
     ```
5. **Publish & Verify GitHub-Compiled Release Artifacts (`.github/workflows/release.yml`):**
   - Validate notes and `$HOME` scrubbing via `./Scripts/publish_release.sh --dry-run`. Sync the scrubbed `git archive master` snapshot to `~/Developer/ai/qwegine-publish`, commit `Qwegn vX.Y.Z`, and **do not tag yet**. Push `main` **solo first** (`git push origin main`) and watch `ci.yml` on `macos-26` to green (catches Xcode 26.6 type-checker timeouts and `check_swifterror_abi.py` failures before burning an immutable public tag). Only after `ci.yml` succeeds, create and push tag `vX.Y.Z` **solo** (`git tag -a vX.Y.Z -m "vX.Y.Z" && git push origin vX.Y.Z`), watching each run via:
     ```bash
     gh run watch <run-id> --repo qwegnai/qwegn --exit-status
     ```
   - If the owner requested a release caption (e.g., `"Full throttle"`), run `gh release edit vX.Y.Z --repo qwegnai/qwegn --title "Qwegn vX.Y.Z — <Caption>"` after `release.yml` finishes (because `release.yml` defaults to `Qwegn $GITHUB_REF_NAME`).
   - Confirm `gh release view vX.Y.Z --repo qwegnai/qwegn --json assets` `updatedAt` timestamps are strictly after local push completion before downloading (avoiding pre-`--clobber` local assets).
   - After `release.yml` finishes green, download `Qwegn-X.Y.Z-macos-arm64.dmg`, `Qwegn-X.Y.Z-macos-arm64.pkg`, `qwegn-vX.Y.Z-macos-arm64.tar.gz`, and `SHA256SUMS.txt` into `/tmp/relcheck` and verify:
     1. `shasum -a 256 -c SHA256SUMS.txt` passes.
     2. `xcrun stapler validate` + `spctl -a -t open --context context:primary-signature -vv` accept `Qwegn-X.Y.Z-macos-arm64.dmg`; `xcrun stapler validate`, `pkgutil --check-signature`, and `spctl -a -t install -vv` accept `Qwegn-X.Y.Z-macos-arm64.pkg`.
     3. Mount the `.dmg` read-only (`hdiutil attach -nobrowse -readonly`), verify `codesign --verify --deep --strict Qwegn.app`, `spctl -a -vv Qwegn.app`, `Qwegn.app/Contents/MacOS/qwg --version` == `X.Y.Z`, `Qwegn.app/Contents/MacOS/qwg-agent version`, `codesign -dvv Qwegn.app/Contents/MacOS/qwg-agent` (`flags=0x10000(runtime)` + Developer ID + timestamp), and `python3 Scripts/check_swifterror_abi.py` strictly on Swift binaries `{qwg,qwg-menu,qwg-smc-helper}` (not Go `qwg-agent`).
     4. `xcrun -sdk macosx metal-readobj --headers` confirms `PlatformMajor: 26`, `PlatformMinor: 2`+ on `kernel.metallib`, `kernel_std.metallib`, and `Qwegn.app/Contents/Resources/kernel.metallib`, AND `PlatformMajor: 15`, `PlatformMinor: 0`+ on `kernel_m3.metallib` and `kernel_m3_std.metallib`, matching GitHub's `metalfe-` string; verify extracted `.tar.gz` `qwg` and `qwg-agent` show `flags=0x10000(runtime)` + Developer ID authority + timestamp via `codesign -dvv`.
     5. `pkgutil --expand-full` (`find pkg_expanded -name "kernel*.metallib"`) matches all 4 `.tar.gz` metallibs byte-for-byte, `pkg_expanded/Qwegn-component.pkg/Payload/usr/local/bin/qwg-agent` exists, and `find pkg_expanded -name "shvq_tables.bin"` + `shvq_sub2_tables.bin` exist under `pkg_expanded/Qwegn-component.pkg/Payload/usr/local/share/qwegn/Scripts/quantize/`.
     6. Re-confirm `Qwegn.app` / `qwg serve` is parked (it may auto-relaunch and hold the single-engine PID lock), then verify extracted `qwg --version` == `X.Y.Z`, `qwg inspect`, and a quiet-GPU NAX probe + `serve` smoke via `QW_METALLIB=<extracted>/kernel.metallib`.
     7. Verify live downstream propagation (do not assume green `release.yml` steps ran — they exit `0` when secrets are absent): confirm `gh api repos/qwegnai/homebrew-tap/contents/Casks/qwegn.rb --jq '.content' | base64 -d | head -n 4` reports `X.Y.Z` + matching DMG SHA-256 and `gh run list --repo qwegnai/qwegn-site --limit 2` shows a green `qwegn-release` run. If either skipped, render `Casks/qwegn.rb` via `Scripts/render_homebrew_cask.py --version X.Y.Z --checksums SHA256SUMS.txt` and push `qwegnai/homebrew-tap` + dispatch `qwegn-release` to `qwegnai/qwegn-site` directly, then inform the owner which Actions secret is unset.
6. **Reply to Linked Issues & Clean Up (Never Delete `out/llmprobe/*.json`):**
   - After `release.yml` and post-`--clobber` checks pass, reply to resolved GitHub issues with concise root-cause + fix details and `https://github.com/qwegnai/qwegn/releases/tag/vX.Y.Z`, with **no** AI-generated disclaimer/banner; leave the issue open for reporter confirmation unless asked to close.
   - Delete only your own `.worktrees/<task>` + feature branch, clean `/tmp/relcheck` while preserving `out/llmprobe/*.json`, and optionally prune superseded upstream BF16 caches (`hf cache rm model/<org>/<repo> --dry-run` then `--yes`).

## Error Recovery

| Failure | Fix |
| :--- | :--- |
| `codesign` fails with `bundle format unrecognized` on `qwegine_QWServer.bundle` | Re-run `./Scripts/build_app.sh` so `normalize_resource_bundle` converts the flat bundle to `Contents/Info.plist` + `Contents/Resources/`. |
| GitHub Actions `macos-26` job times out with `steps: []` (`not acquired by Runner`) | If the sibling workflow (`ci` or `release`) is already `in_progress` on `macos-26`, watch it to completion first; if both timed out, rerun `release` solo first, then `ci` sequentially (`Law 26`). |
| `gh run rerun <id> && gh run watch <id> --exit-status` exits `1` immediately | `gh run rerun` transitions asynchronously; poll `gh run view <id> --repo qwegnai/qwegn --json attempt,status` until `attempt` increments (`status != "completed"`) before calling `gh run watch`. |
| `release.yml` fails *after* public tag push | Never force-push public tags: fix in a worktree, bump patch `X.Y.(Z+1)`, publish the new tag, and mark the broken release `--prerelease`. |
| `ci.yml` fails on `main` (pre-tag) with Xcode 26 type-checker timeout | Keep tag untagged; split chained `.map/.sorted` closures or `>= 4`-term `+`/`??` sums, re-verify with `-warn-long-expression-type-checking=250`, merge, and push `main` again (no version bump needed). |
| `ci.yml` fails on `main` (pre-tag) with `check_swifterror_abi.py` `[UNRESTORED_X21_TAIL]` | Keep tag untagged; replace `defer { try? ... }` with POSIX calls or `vDSP` read+inout `Array` aliasing with `unsafeUninitializedCapacity` + plain loops, re-verify with `objdump -d` (`0` `swift_release` tail calls) + `make ci`, and push `main` again. |
| `release.yml` succeeds but `ci.yml` fails on `main` (or `master` moved ahead) | Fix in clean worktree, pass local `make ci`, apply only that diff via `git -C <master> show --format= <FIX_SHA> | git -C ~/Developer/ai/qwegine-publish apply`, verify `0` `$HOME` leaks, push `main` only. |
| Bare `@` token triggers unintended GitHub contributor mention | Strip/reword bare `@<token>` in `CHANGELOG.md` before tagging (`rg -n '@[A-Za-z0-9_.-]+' CHANGELOG.md`). |
| Release notes violate ASD-STE100 (`-ing`, passive voice, `> 25` words, missing `### Speed Gains`) | Rewrite the `CHANGELOG.md` section per `Law 36`, verify zero `-ing` words outside backticks and sentence length `<= 25` words, then refresh GitHub Release notes via `./Scripts/publish_release.sh --notes-only`. |
| `./Scripts/publish_release.sh` missing in worktree or `master` advanced mid-run | `Scripts/publish_release.sh` is local-only in primary checkout; validate regex notes in the worktree, run `publish_release.sh` from primary `master`, and re-check `git log -2 master` right before creating the release worktree. |
| Post-`--clobber` `qwg run` smoke fails with `Refusing to start a second engine instance` | `Qwegn.app` / `qwg serve` relaunched and holds the PID lock; quit `Qwegn.app` (`osascript -e 'tell application "Qwegn" to quit'`), verify `pgrep -fl "qwg serve\|Qwegn\.app"` is empty, and run the smoke again. |
| `xcrun metal-readobj ... \| head` exits `141` (`SIGPIPE`) under `set -euo pipefail` | Avoid piping `metal-readobj` into `head`; filter with `grep -m 15 -E "Platform\|MetalMajorVersion" \|\| true` or redirect to a file first. |
| Portable `.tar.gz` `qwg` binary ships unsigned in `release.yml` | Build `Qwegn.app` (`Scripts/build_app.sh`) before staging `.tar.gz`, then copy `$STAGE/Qwegn.app/Contents/MacOS/qwg` instead of raw `$BIN_DIR/qwg`. |
| Local keychain has `0` Developer ID identities during release publish | Skip full local `Scripts/publish_release.sh` upload; run `--dry-run` for notes/scrub validation and push tag `vX.Y.Z` solo so `release.yml` signs/notarizes in CI. |
| `make test` summary regex undercounts XCTest bundles | Match the line after `Test Suite 'All tests' passed` and extract `Executed`, `tests? skipped`, and `failures` separately instead of requiring `Executed N tests, with M failures` adjacency. |
| `release.yml` shows green `✓` on Homebrew tap / `qwegn-site`, but `brew info` still shows the old version | `HOMEBREW_TAP_TOKEN` / `QWEGN_SITE_TOKEN` is missing from `qwegnai/qwegn` Actions Secrets (`exit 0` skip). Check `gh api repos/qwegnai/qwegn/actions/secrets`, push `Casks/qwegn.rb` via `Scripts/render_homebrew_cask.py` using GitHub's final `SHA256SUMS.txt`, and POST `qwegn-release` to `repos/qwegnai/qwegn-site/dispatches`. |
| `test -s pkg_expanded/usr/local/share/qwegn/Scripts/quantize/shvq_tables.bin` exits `1` | `pkgutil --expand-full` nests product-archive payloads under `pkg_expanded/Qwegn-component.pkg/Payload/usr/local/share/qwegn/Scripts/quantize/`; locate with `find pkg_expanded -name "shvq_tables.bin"`. |
| `git fetch public --tags` exits `1` with `[rejected] v0.12.0 (would clobber existing tag)` | Fetch only the target release tag via `git fetch public tag vX.Y.Z` instead of `--tags`. |
| `actions/setup-go@v5` fails or warns on missing root `go.sum` during `qwegn` `release.yml` | Set `cache: false` and point `go-version-file` to the cloned `qwegn-agent/go.mod` under `RUNNER_TEMP`. |
| Cross-repo `actions/checkout@v4` of public `qwegnai/qwegn-agent` fails with `403` / `Repository not found` | Clone `https://github.com/qwegnai/qwegn-agent.git` (`--depth 1 --branch main`) via plain HTTPS `git clone` into `$RUNNER_TEMP/qwegn-agent` instead of using `qwegn`'s repo-scoped `GITHUB_TOKEN`. |
