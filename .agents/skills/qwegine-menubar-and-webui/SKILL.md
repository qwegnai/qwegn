---
name: qwegine-menubar-and-webui
description: >-
  Use when designing, modifying, or visually validating Qwegn.app (QWMenuBar:
  CupertinoTelemetryView, TelemetryCards, SettingsView, LogViewerWindow,
  QGProcessorLogoView), the offline QWServer WebUI (/ui, controlbar.html,
  Chat, #modal-memory-pack, QWDashboardViewModel), or menu bar / dashboard parity
  and honesty tests.
metadata:
  internal: "true"
---

# Qwegn Menu Bar (`Qwegn.app`) & Offline WebUI (`/ui`) Runbook

Follow these four steps whenever changing `QWMenuBar`, `/ui` HTML/CSS/JS assets, or `QWKnobRegistry` UI surfaces (`ADR-022`: `6` `/ui` tabs max, `0` new `440pt` cards, `0` new knobs without weekly human use + explicit ADR). See [ui-invariants.md](./references/ui-invariants.md) for AppKit, streaming, and formatting invariants.

## Procedure

1. **Enforce Control-Panel Hierarchy & Lifecycle Boundaries:**
   - Render live telemetry and active-model traits (`quantization`, `KV`, `ctx`, `Spec`, `MemPack`) only — omit constant host specs, duplicate `modelAlias`, and internal dispatch tags from the `440pt` popover (`width: 420` + `.padding(10)` after inner width, never padding before a narrowed `.frame(width:)` that double-pads gutters; keep `TraitPill` rows wrappable/bounded inside `420pt` without combining unconditional `.fixedSize()` pills with `.frame(maxWidth: .infinity)`; `.fixedSize(horizontal: true, vertical: false).layoutPriority(1)` on button clusters; `MarqueeText` / `.hero-model-marquee` guarded by `title.dataset.sig`).
   - Keep `prefillProgressBarRow` (`TelemetryCards.swift`) and `/ui` `#prefill-banner` permanently mounted with invariant height (`<= 0.5 pt` delta across idle/prefill/complete/decode/disconnected; `—` and `0%` when idle; override mobile `@media (max-width: 720px)` `.progress-track` with `flex: 0 0 auto; width: 100%;`), and scope `container-type: inline-size` to `.tab-pane` only (never `.card-panel`, which collapses `#hardware-cards` to 1 column on desktop) with `.tab-btn` `border-block-end` underlines restricted to `@media (forced-colors: active)`.
   - Show unavailable metrics as `—` / `— tok/s` with `card.reason` tooltips; auto-collapse `THROUGHPUT TRACE` when both series have zero non-`nil` samples and bridge cross-phase `nil` gaps via `QWSparklineGeometry`; keep `serverState` (`~/.qwg/qwg-serve.pid`, `--parent-pid`, `applicationWillTerminate`) strictly separate from `modelState` (`lazyLoad: true`), classify Settings knobs as `hot` / `reload` / `restart` (waiting for PID exit, never fixed `600ms` sleeps), and guard `saveAndRestartServer()` against double-restarts (`isSaving || telemetry.isRestartingProcess || telemetry.isDaemonTransitioning`).
2. **Apply macOS 26 Glass, Offline JS Subpackages & Co-Bundled Binary Rules:**
   - Back dropdowns inside `GlassEffectContainer` with `.buttonStyle(.plain)` + `NSViewRepresentable` `MenuAnchorBridge` (`NSMenu.popUp`), place offline WebUI features (`QWGMermaid`, `QWGHighlight`) as isolated modular JS subpackages under `Sources/Apps/QWServer/Resources/js/` (`<= 800` lines/file, `JavaScriptCore`-testable, `0` `https://`) rather than a second SwiftPM resource bundle, keep `busy: false` on secondary header buttons (`Restart`), and bundle/codesign release `qwg` inside `Qwegn.app/Contents/MacOS/qwg` (`Scripts/build_app.sh`).
   - Keep `Qwegn.app` self-contained for `.dmg` distribution (`Scripts/build_app.sh`, `Scripts/build_dmg.sh`): resolve `kernel*.metallib` and helper scripts via symlink-resolved `execDir/../Resources` (`QWHal`, `QWPaths`), manage `/usr/local/bin/qwg` linking through `QWCLIInstaller`, prompt for opt-in `qwg-smc-helper` via `QWFanHelperPromptPolicy`, and perform `.dmg` self-updates via `QWAppBundleUpdater`.
3. **Pass Telemetry Honesty, Emblem & CLI–GUI–WebUI Parity Tests:**
   - Register every card ID in `MenuBarCardCatalogue.ids` and `QWDashboardBuilder.specs`; keep WebUI files `<= 800` lines, zero CDN URLs, zero `"Idle"`/`"Stopped"` fallbacks, picker enum values synced with HTTP/CLI schemas (`"argmax"`, `"neural"`, `"off"`), and all 4 `QWG` emblems (`QGProcessorLogoView.swift`, `gen_app_icon.swift`, `logo.svg`, `controlbar.html`) synced (`x2="106"` left bus pins).
   - Keep `css/base.css` `:root` as the single design-token authority shared by `/ui` and mounted `qwegn-agent` (`#agent-root`): preserve `--border-control: rgba(255, 255, 255, 0.36)`, AA `input::placeholder, textarea::placeholder` (`#8c96a8`), crisp non-glowing `.dot-*` status dots, and unified top-level `.md-thinking` rules in `css/panels.css` (without duplicate off-palette overrides in `css/chat.css`), verified by `QWModernWebPlatformParityTests`.
   - Sync `Sources/Foundation/QWCore/QWKnobRegistry.swift` with `Scripts/gen_knob_cli.py --stdout`, `Sources/Apps/qwg/Generated/KnobOptions.swift`, `SettingsView`, and `/ui` `settings.js`, then run:
     ```bash
     swift test --no-parallel --filter QWMenuBarTests --filter QWServerTests
     ```
4. **Run Mandatory `2×` Retina Offscreen & Live `/ui` Verification:**
   - Capture `2×` Retina `NSHostingView` snapshots via `QWG_SNAPSHOT_DIR=/tmp/qwg_snaps swift test --no-parallel --filter QWMenuBarTests` (always attach `NSHostingView` to an `NSWindow` so `0.5 pt` hairlines render at `2×` backing scale, including `500 pt` `SoftwareUpdateView` and `660 pt` narrow `SettingsView` tabs), inspect every PNG via `read_file`, and delete temp PNGs before commit.
   - Validate `http://127.0.0.1:<port>/ui` across all 6 tabs, modals, and drawers at `1440×900`, `900×800`, `760×900`, and `430×900` with a DOM bounding-box audit (`0` console/HTTP errors, `scrollWidth <= clientWidth`, `0` parent-bound escapes `> 1.5 px`, `0` non-ellipsis badge text clips, `0` sibling button/badge overlaps, `#chat-sidebar` auto-hidden into a fixed left drawer at `<= 900 px`, and single-line `.chat-header-right` with `...` ellipsis on long model pills), keep `/v1/dashboard/stream` SSE open with populated hardware cards verifying `getComputedStyle(hw).gridTemplateColumns` track counts (`3` desktop / `2` narrow / `1` mobile) and `0 px` `.monitor-grid-2` layout shift across prefill states, and verify `#modal-memory-pack` (`missing`, `wrong_model`, `stale`, `ready`) via rendered DOM badges (in `.qwcache` tests, advance `modificationDate >= 2s`, change byte count, and seed `createdAtEpochSec` as `Int64`).

## Error Recovery

| Failure | Fix |
| :--- | :--- |
| SwiftUI `Menu` collapses invisible inside `GlassEffectContainer` | Replace with `.buttonStyle(.plain)` + `MenuAnchorBridge` (`NSMenu.popUp` + `objc_setAssociatedObject`). |
| macOS TCC blocks headless `screencapture` on `Qwegn.app` | Use `QWG_SNAPSHOT_DIR=/tmp/qwg_snaps` `NSHostingView` rasterization and inspect via `read_file`. |
| Chrome DevTools MCP fails with `EPERM` on `DevToolsActivePort` | Run a scratch native `WKWebView` Swift harness against loopback `/ui`, inspect saved PNGs via `read_file`, note the block in final report, and delete scratch files. |
| `computeDelta` / `#modal-memory-pack` staleness test flakes | Change file byte count, advance `modificationDate >= 2s`, and write `createdAtEpochSec` as `Int64` (not ISO-8601). |
| `QWCliGuiWebParityTests` fails after adding/editing a knob | Regenerate `Sources/Apps/qwg/Generated/KnobOptions.swift` via `Scripts/gen_knob_cli.py` and sync `SettingsView` + `js/settings.js`. |
| Port renders with thousands separator (e.g. `"8 080"`) in SwiftUI | Render ports with `String(port)` or `.format(.number.grouping(.never))`, never localized `Int` string interpolation. |
| `440pt` popover clips left/right edges on long model/quant names or shows `28pt` gutters | Remove `.fixedSize()` from multi-pill `HStack`s, use `MarqueeText` for long titles, and apply `.padding(10)` around a `420pt` inner stack inside `.frame(width: 440).clipped()`. |
| Prefill sparkline renders as isolated dots or blank on 1st turn | Route both `DualSparklineView` and `/ui` `state.js` through `QWSparklineGeometry` cross-phase continuity and single-sample point rendering. |
| `@container` collapses `#hardware-cards` to 1 column on `1440×900` desktop | Scope `container-type: inline-size` exclusively to `.tab-pane` (never `.card-panel`, whose `~484 px` width triggers narrow container queries). |
| Swift 6 `SendingRisksDataRace` error capturing `UserDefaults` in `addTeardownBlock` | Clean up ephemeral `UserDefaults` suites with `defer { defaults.removePersistentDomain(forName: suite) }` inside the test function body. |
| `.knob-pill` model/decision badge wraps or ignores `text-overflow: ellipsis` | `.knob-pill` uses `display: flex`; set `display: block; flex: 0 1 auto; min-width: 72px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;` on truncating pills, `flex: 0 0 auto; white-space: nowrap;` on fixed pills (`#chat-preset-badge`), and `flex-wrap: nowrap` on `.chat-header-right`. |
| `.chat-route-badge` shrinks and overlaps `.chat-turn-metrics` on `<= 900 px` | Add `flex-shrink: 0; white-space: nowrap;` on `.chat-route-badge` / `.chat-json-badge` and `flex-wrap: wrap; min-width: 0;` on `.chat-turn-role`. |
| `#chat-sidebar` stacks above Chat or footer buttons escape bottom border on narrow viewports | Auto-hide `#chat-sidebar` off-left at `<= 900 px` (`display: none`) and open as a `position: fixed; left: 0` drawer via `☰` + backdrop; set `overflow: hidden` on `#chat-sidebar`, `min-height: 0` on `.chat-session-list`, and `flex-shrink: 0` on `.chat-sidebar-foot`. |
| `ReleaseMarkdownView` table clips right columns or `Decode \| Prefill` hairline collapses | Render Markdown `Grid` directly at outer container width with wrapping cells (never inside `ScrollView(.horizontal)`) and add `.fixedSize(horizontal: false, vertical: true)` to the `HStack` wrapping `verticalHairline`. |
| `DashboardRendererParityTests.testThePageInventsNoValue` fails on new WebUI JS fields | Avoid banned telemetry substrings (e.g. `"Misses"`) in JS/HTML identifiers (use `Lookups` instead of `Misses` and compute hit rate from `hits / lookups`). |
| Plain Chat `.md-thinking` loses styling after removing duplicate rules in `css/chat.css` | `js/chat.js` emits `<details class="md-thinking">` directly under `.chat-turn-body` (outside `.probe-markdown`); define unified `.md-thinking`, `.md-thinking > summary`, and `.md-thinking pre` at top level in `css/panels.css`. |
| `QWChatStreamingUXTests` fails because `base.css` or `panels.css` exceeds `800` lines | Both files sit near capacity (`~790` lines); keep additions compact or extract feature-scoped rules into a dedicated stylesheet before adding new blocks. |
