# Menu Bar & WebUI Runtime Invariants

Supplemental invariants for `qwegine-menubar-and-webui` (`SKILL.md`).

- **Status Bar Width Stability:** Render live `tok/s` status bar strings with `NSFont.monospacedSystemFont` (SF Mono) rather than `.monospacedDigitSystemFont` (whose spaces/punctuation are proportional and cause menu bar jitter).
- **Single AppKit Entrypoint (`⌘,` Dedup):** Boot `QWMenuBar` via a single AppKit `NSApplication.shared.run()` entrypoint (`NSPopover` + settings window), returning `nil` on handled `.keyDown` events so `⌘,` never opens a duplicate empty SwiftUI Settings window.
- **In-Place Streaming Chat:** Update active WebUI chat turns in place (`updateStreamingChatTurn`) with `autoFollowScroll` disengaging immediately on upward user scroll, and keep reasoning disclosures collapsed by default.
- **Chrome Tab Capture:** Pass `selfBrowserSurface: "include"` (without `preferCurrentTab: true`) to `getDisplayMedia` so Chrome allows capturing the calling `/ui` tab.
- **Zero-Model Idle Boot & Non-Reentrant Settings:** Allow `validateBeforeLaunch` and `qwg serve` to start idle when `0` local packs exist, and keep `QWSettingsManager` directory scans outside `NSLock` re-entry via `loadSettings()`.
- **Rich Update Release Notes & Binary/Port Formatting:** Render GFM Markdown (with scheme-sanitized links) in both native `SoftwareUpdateView` and `/ui` `#modal-update`; format `1024`-based capacities with IEC units (`GiB`/`MiB`/`KiB`), format token counts with thousands separators (`M` notation past `1,000,000`), and render ports with `String(port)` / `.format(.number.grouping(.never))` (never `"8 080"`).
