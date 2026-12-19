---
name: qwegine-infographics-and-cards
description: >-
  Use when generating or updating SVG/PNG benchmark or architecture infographics
  in assets/ or ~/.qwg/models/*/media/, rasterizing Retina previews for visual
  checks, verifying QWP1 container headers, or syncing Hugging Face model cards.
metadata:
  internal: "true"
---

# Qwegn Infographics, Pack Headers & Model Card Sync

Follow these five steps whenever creating or updating benchmark/architecture SVGs or publishing Hugging Face model cards and media.

## Procedure

1. **Apply Evergreen Infographic Layout & Machine Card:**
   - Place the **Qwegn inference engine logo badge in the top-right corner** and include the exact **inference machine specification card** (`Apple M5 Max · Mac17,6 · 18-Core CPU · 40-Core Apple10 NAX GPU · 128 GB Unified Memory · 585 GB/s DRAM · 950 GB/s SLC · macOS 26.2+`).
   - Present **current canonical model and engine performance only** inside `assets/qwegn_*.svg` and `~/.qwg/models/*/media/`; record `before -> after` deltas, legacy pack baselines, and speedup multipliers in `CHANGELOG.md` and `docs/tuning.md`. Hold prompt harness, KV mode, speculation setting, and filled-context measurement constant across every point on an X-axis scaling curve (never splice short-prompt admission probes onto filled-context curves). Never use ephemeral branch labels (`Master`, `Cand`, `SLATE=MASTER`, `bit-exact to master`) inside committed `assets/qwegn_*.svg` — label permanent engine/architecture modes only (`Serial d=0`, `DFlash-2 + G=2 NAX`, `O(1) PLD`). In `docs/{benchmarks,lsa,tuning}.md`, report paired `baseline -> candidate` deltas symmetrically across *every* rung (including flat/negative phrasing-divergent open-ended rungs alongside `ms/rnd`), never only on winning rungs.
   - For whitepapers and architecture docs, cite only papers actually implemented in the engine, re-run numbers after architectural changes, and describe only the final architecture.
   - Never include internal host or operator paths (`/Users/...`, `/home/...`, `~/Developer/...`, or private harness directories) in `assets/*.svg`, `media/*.{svg,png}`, HTML dashboards, or model cards (`docs/open-source-standards.md` `S11`); cite public benchmark suite names (`EvalPlus`, `Inspect AI`, `lm-eval`, `Promptfoo`) instead, using `~/.qwg/models/<pack>` only in user-facing CLI examples.
2. **Author CoreSVG 1.1–Compatible SVG Halos & Text:**
   - Render chart value halos as two stacked `<text>` elements (`fill="none" stroke="#0b1120" stroke-width="3.5" stroke-linejoin="round"` behind `fill="#..."`), never SVG2 `paint-order="stroke"`.
   - Ban `<filter>` (`feDropShadow`) and `<clipPath>` wrappers around text-bearing `<g>` groups (causes offscreen bitmap rasterization blur on GitHub); author GitHub README/doc SVGs at `viewBox="0 0 960 H"` with `>= 13px` fonts, embed full-width `<img width="100%">` instead of 2-column Markdown tables, and avoid literal `|` inside backticks in Markdown table cells.
   - Keep bullet rows as plain single-spaced text (`• Label: value`) without `x="..."` overrides on nested `<tspan>` elements inside translated `<g>` groups.
   - Place multi-series chart legends on a dedicated row (`>= 12px` below the chart title) so legend swatches never collide with long headers.
   - Bound monospace text width inside `904 px` cards (`SF Mono` / `Menlo` advance `~0.602 × font-size`): keep full-width lines (`x=16`) `<= 112` chars at `10.2px` and indented machine-card sublines (`x=118`) `<= 100` chars at `10.6px`, then inspect the right border of every card in the `2×` Retina PNG.
3. **Rasterize `2×` Retina PNG & Visually Inspect (`read_file`):**
   - Verify zero leaked paths (`! grep -rnE "/Users/|/home/|~/Developer" assets/*.svg ~/.qwg/models/<pack>/README.md ~/.qwg/models/<pack>/media/*.svg`), render every modified `.svg` via Swift AppKit (`pixelsWide = width * 2`, `rep.size = image.size`), inspect every `/tmp/*.png` with `read_file` for pill `<rect width>` clipping, label collisions, or axis overlap, and remove temporary PNGs before committing:
     ```bash
     swift -e 'import AppKit; let img = NSImage(contentsOfFile: CommandLine.arguments[1])!; let w = Int(img.size.width), h = Int(img.size.height); let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: w*2, pixelsHigh: h*2, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!; rep.size = img.size; NSGraphicsContext.saveGraphicsState(); NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep); img.draw(in: NSRect(origin: .zero, size: img.size)); NSGraphicsContext.restoreGraphicsState(); try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: CommandLine.arguments[2]))' assets/qwegn_vs_mtplx_race.svg /tmp/preview.png
     ```
4. **Verify QWP1 Container Headers From Ground Truth:**
   - Audit tensor formats and container magic directly against `Sources/`, QWP1 footer JSON (`QWP1` magic, 8-byte LE footer size at offset `4`, JSON at `length - size`), or `Scripts/quantize/audit_release.py` (never copy invented tags or stale `/usr/local/bin/qwg inspect` output):
     ```bash
     .venv-oracle/bin/python Scripts/quantize/audit_release.py --release ~/.qwg/models/<pack>
     ```
5. **Sync Multi-Variant Hugging Face Repos Sequentially:**
   - Name quantized repos per `AGENTS.md` Law 35 (`<Model>-QWP_{4,8,3,2,15,1}` for uniform packs, `<Model>-QWP-Mixed[-Fast]` for mixed packs) and state exact plane formats/group sizes in `README.md`.
   - Create repos with `hf repos create <org>/<repo> --type model --public --exist-ok` and upload sequentially with `HF_HUB_DISABLE_PROGRESS_BARS=1 hf upload ... > out/hf_upload.log 2>&1` so HF Xet deduplicates shared chunks.
   - Generate/upload matching `model.qlsa` via `qwg lsa-convert` when applicable, copy `media/*.{svg,png}` and `LICENSE`, sync `~/.qwg/models/<pack>/README.md` + repo docs (`README.md`, `CHANGELOG.md`, `docs/*.md`) without touching `~/.qwg/models/<pack>/assets/*`, and verify via `python3` JSON projection (`id`, `sha`, `last_modified`, `siblings[].rfilename`) over `hf models info <org>/<repo>` — never pipe raw `hf models info` to `grep`, because its single-line JSON embeds `chat_template_jinja` (`AGENTS.md` Law 24).

## Error Recovery

| Failure | Fix |
| :--- | :--- |
| Dark stroke paints *over* SVG text in Finder/Safari/PNG | Replace SVG2 `paint-order="stroke"` with two stacked `<text>` elements (outline first, fill second). |
| Misaligned bullet columns in macOS CoreSVG | Remove `x="..."` overrides on nested `<tspan>` inside `<g transform=...>` and use plain `• Label: value` single-spaced lines. |
| `python3 -c "import AppKit"` fails (`ModuleNotFoundError`) | Use the `swift -e 'import AppKit ...'` rasterizer command in Step 3 instead of Homebrew/Xcode Python. |
| `qwg inspect` reports `"q4g"` on mixed-plane `.qwp` packs | Run `.venv-oracle/bin/python Scripts/quantize/audit_release.py --release <dir>` or read the QWP1 footer JSON directly. |
| `hf repo create` rejected by newer `hf` CLI | Use plural `hf repos create <org>/<repo> --type model --public --exist-ok`. |
| Internal path (`~/Developer/...`, `/Users/...`) appears in SVG, HTML, or HF card | Replace local runner paths with public benchmark names, re-rasterize `2×` PNGs, verify with the Step 3 `grep` check, and re-upload `media/` + `README.md`. |
| Infographic renders blurry on GitHub | Strip `<filter>` / `<clipPath>` wrappers around text groups, target `960px` `viewBox` with `>= 13px` fonts, and replace 2-column Markdown image tables with full-width `<img>` blocks. |
| Rightmost Markdown table column truncated or malformed | GFM parses `\|` inside inline backticks as column separators; avoid literal `<\|...\|>` tokens inside Markdown table cells (use `<memory_delta>` or escape pipes). |
| `hf models info` dumps raw `chat_template_jinja` into agent context (`Law 24`) | Parse `hf models info` with `python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["id"], d["sha"][:12], d["last_modified"], [s["rfilename"] for s in d["siblings"]])'` instead of grepping raw output. |
| Monospace footer or machine-card line clips past the `904 px` card right edge | Shorten full-width `.mono` lines to `<= 112` chars (`10.2px`) and `x=118` machine-card sublines to `<= 100` chars (`10.6px`), then re-inspect the `2×` Retina PNG. |
| Committed SVG contains ephemeral `Master` / `Cand` branch legends | Relabel curves/bars using permanent engine modes (`Serial d=0`, `DFlash-2 + G=2 NAX`, `O(1) PLD`, `e-means-4096`) and move `before -> after` deltas to `CHANGELOG.md` and `docs/tuning.md`. |
