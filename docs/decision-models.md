# Decision Models & Calibrated Verification Guide

Qwegn integrates **System-1 and System-1.5 decision models** directly alongside your primary LLM via a single capability-driven runtime (`QWDecisionCapabilities`). Decision models emit calibrated probability distributions, binary gates, ordinal scores, span extractions, or bounding boxes in **one forward pass** (`output_tokens = 0`) instead of generating verbose prose.

Every engine layer, HTTP route, CLI flag, MCP tool, Menu Bar view, and WebUI panel dispatches strictly on **loaded model capabilities** — never on hardcoded model names or families.

---

## 1. Generalized Capabilities & Choosing a Decision Sidecar

Inspect any loaded sidecar's live capabilities via `GET /v1/decisions/status` or MCP `qwg_status` (`sidecar.capabilities`):

| Capability Field | Meaning |
| :--- | :--- |
| `supportedKinds` | Allowed question kinds (`noul`, `choice`, `multiple`, `score`, `read`, `estimate`, `box`, `boxes`). Unsupported kinds fail cleanly with HTTP `400` and are disabled in `/ui`. |
| `supportsIsolatedPacking` | Packs $N$ independent questions against one shared state $S$ in a single forward pass with zero cross-question attention leakage (`layout: "throughput"`). |
| `supportsCoupledPacking` | Allows $N$ questions to attend to each other across shared state (`layout: "coupled"`) when evaluating interdependent criteria. |
| `hasVision` / `hasGridReadout` | Indicates multimodal image input and spatial bounding-box (`box`/`boxes`) support. |
| `maxInputTokens` | Effective decision context budget (e.g. `32,768` on `d1-2B`, `131,072` on `Nemotron-3.5-Decision-8B`). |
| `maxQuestionsPerRead` / `maxCandidatesPerRead` | Automatic wave-chunking ceilings when a rubric exceeds one forward pass. |

### Complementary Decision Profiles

| Profile | Example Pack | Footprint (UMA) | Context | Packing & Modalities | Best For |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Compact Multimodal System-1** | `d1-2B-bf16` | `3.69 GiB` | `32K` | Vision (`box`/`boxes`), `read` spans, `multiple`, `estimate`, `15.7 ms` 1-Q (`22.5 ms` 8-Q · `264.5 ms` 4K · `564.4 ms` 8K) | UI element grounding, fast single-question routing, low-RAM co-residency, Pass-1 triage |
| **Long-Context Packed Verifier** | `Nemotron-3.5-Decision-8B-QWP_8` | `9.89 GiB` (`9.8 GiB` disk) | `128K` | Bidirectional `JSON` envelope, packed isolated/coupled `noul`/`choice`/`score`, `anti_bias`, tiled INT8 `Q·K^T` NAX prefill, zero-copy RAM state-KV LRU (`67.1 ms` 1-Q · `214.3 ms` 8-Q · `404.9 ms` 16-Q · `147.8 ms` warm `4K` · `208.6 ms` warm `16K` `37.8×` vs cold) | `10–64`-question rubrics over whole PRs, contracts, papers, and Vault spans (`qwg_verify_claims`) |
| **Cross-Encoder Reranker** | `ModernBERT` / `BGE-Reranker` | `~0.3–1.2 GiB` | `512–8K` | Native `.sequencePair` batching on `/v1/rerank` | High-throughput retrieval reranking in Cognitive Vault v2 |
| **ANE CoreAI Bundle** | `*.aimodel` | `< 1.0 GiB` | `4K–8K` | Apple Neural Engine offload (`0 ms` GPU contention) | Ultra-low-latency background gating while GPU is saturated |

### Honest Apple Silicon UMA Tiers

- **24–32 GB Unified Memory:** Run standalone `qwg mcp -m <decision-pack>` (zero primary LLM loaded) or pair a `7B–14B` `QWP_4` primary LLM with `d1-2B-bf16`.
- **48–64 GB Unified Memory:** Co-locate a `27B–35B` `QWP_4` primary LLM (`~17–32 GiB`) with `Nemotron-3.5-Decision-8B-QWP_8` (`9.89 GiB` RSS, `0.24%` UMA est error) or `d1-2B-bf16` (`3.69 GiB` RSS) in dual-slot mode.
- **96–128 GB Unified Memory:** Run flagship `124B–280B` MoE models alongside `Nemotron-3.5-Decision-8B-QWP_8` with `128K` tiled prefill (`<= 75 ms` GPU preemption windows via `QWGPUTurnArbitrator` keep interactive chat responsive — verified at `69.2 ms` TTFT and `71.1 ms` max inter-token gap during a concurrent `16K` decision call).

---

## 2. Quick Start Across Surfaces

### Co-Resident Dual-Slot Server (`qwg serve`)

```bash
# Index your workspace + docs once, then serve primary LLM + 128K decision sidecar together
qwg index . --docs ./docs
qwg serve Qwen4-35B-A3B-QAT-QWP_4 \
  --pin-model \
  --decision-model Nemotron-3.5-Decision-8B-QWP_8 \
  --repo . --docs ./docs
```

### Standalone Headless MCP Server (`qwg mcp`)

```bash
# Run only the decision sidecar + Cognitive Vault over stdio (zero generative LLM RAM)
qwg mcp -m Nemotron-3.5-Decision-8B-QWP_8

# Or proxy stdio MCP to an already-running qwg serve instance
qwg mcp --server http://127.0.0.1:8080
```

### Menu Bar (`Qwegn.app`) & Offline WebUI (`/ui`)

- **Menu Bar Dual-Slot Control Card (`Qwegn.app`):** Switch, hot-load, or unload your System-1 Decision Model directly from the unified `PRIMARY LLM` + `DECISION MODEL` card via native `Switch ⌄` and `Load` / `Unload` buttons — including standalone `Decision Ready` mode with zero Primary LLM loaded.
- **WebUI Monitor (`?tab=monitor`) & Chat (`?tab=chat`):** Monitor's `1.45:1` Dual-Bay Hero keeps the Decision slot always visible beside your Primary LLM with 1-click `Load` / `Unload` and a role-aware `Switch…` modal showing pack capabilities and live Apple Silicon UMA fit cues. Chat's header pill (`Decision: Off` / `Decision: <name> · <ms>`) opens the same decision picker in one click.
- **Models Hub (`?tab=models`):** Filter with the **`Decision`** chip to see installed and remote decision packs, view the **`Active Sidecar`** status pill, and hot-load/unload with **`Load Sidecar`** / **`Unload Sidecar`**.
- **Settings (`Qwegn.app -> Settings -> Model` & `/ui?tab=settings`):** Pick an installed sidecar from the top dropdown; secondary knobs (`Compute Unit`, `Vision Tower`, `Score Readout`, `Truncation Policy`, `Always Emit Box`) stay neatly tucked inside **`Advanced Sidecar Options`**, automatically disabling Vision/Box/ANE controls when the selected pack is text-only or non-CoreAI.
- **Decisions Workbench (`?tab=decisions`):** Try built-in presets (`PR Invariant Matrix`, `Paper Claim Audit`, `Contract Red-Flag X-Ray`, `Safety Guardrail`, `Triage & Priority`), inspect calibrated probability bars, toggle **`Layout`** (`auto`/`accuracy`/`throughput`/`coupled`) and **`anti_bias`** on packed-capable sidecars, and copy generated `curl`, `qwg decide`, or MCP commands.

---

## 3. CLI Power Workflows (`qwg decide` — Neural `jq`)

`qwg decide` runs locally against any pack (`-m`) or remotely against a running server (`--server`), turning any shell pipeline into a calibrated decision filter.

### Repeatable Questions, Layouts & Anti-Bias

```bash
# Evaluate multiple independent invariants in one packed forward pass
qwg decide --server http://127.0.0.1:8080 \
  --state-file ./pr_diff.txt \
  --layout throughput \
  --anti-bias \
  --abstain-below 0.75 \
  -q "Does this diff modify public HTTP or CLI contracts?" \
  -q "Does this diff include unit tests covering the change?" \
  -q "Could this diff introduce an unbounded memory allocation?"
```

### JSON Rubric Files (`--rubric`)

Save reusable multi-question rubrics as JSON files (`questions`, optional default `state`, `layout`, `anti_bias`, `abstain_below`, `truncation`):

```json
{
  "layout": "throughput",
  "anti_bias": true,
  "abstain_below": 0.70,
  "questions": [
    {
      "name": "has_auto_renewal",
      "kind": "noul",
      "instructions": "Does the contract include an automatic renewal clause?"
    },
    {
      "name": "risk_tier",
      "kind": "score",
      "instructions": "Rate commercial liability exposure for the customer.",
      "options": ["low", "moderate", "high", "critical"]
    }
  ]
}
```

```bash
# Pipe stdin directly via --state-file -
pdftotext contract.pdf - | qwg decide -m Nemotron-3.5-Decision-8B-QWP_8 --rubric contract_rubric.json --state-file - --pretty
```

### Streaming JSONL Pipelines (`--stream-jsonl`)

Load the model **once** (or reuse a warm `qwg serve`) and emit one structured JSON verdict line per input record while preserving each record's `id`:

```bash
# Filter 500 JSONL records through a calibrated rubric with zero per-item model reload
cat papers.jsonl | qwg decide \
  -m Nemotron-3.5-Decision-8B-QWP_8 \
  --rubric lit_matrix.json \
  --stream-jsonl \
  --emit-logits \
  | jq -c 'select(.answers.evaluates_quantization.value == true and .answers.evaluates_quantization.confidence >= 0.80)'
```

Each JSONL input line can supply `{"id": "...", "state": "..."}` (string or structured JSON object), `{"id": "...", "text": "..."}`, or an arbitrary JSON object (evaluated directly as structured JSON state).

---

## 4. Coding & Research MCP Workflows (`15` Cohesive Tools)

Qwegn's `/mcp` surface stays strictly compact (`15 / 16` tools) while unlocking zero-copy Vault verification and capability-packed cognitive rails:

### Batch Claim Verification (`qwg_verify_claims`)

Verify a batch of factual, architectural, or compliance claims against inline `evidence` or directly against screened **Cognitive Vault v2** spans — without copying tens of kilobytes of source files into your coding agent's chat context:

```json
{
  "name": "qwg_verify_claims",
  "arguments": {
    "claims": [
      "QWGPUTurnArbitrator yields the Metal queue when a primary decode step waits.",
      "QWDecisionPackEngine hardcodes a 4096-token context ceiling.",
      "Every Metal 4 NAX compilation pins -mmacosx-version-min=26.2."
    ],
    "vault_query": "QWGPUTurnArbitrator QWDecisionPackEngine mmacosx-version-min",
    "workspace_root": "/path/to/repo",
    "rubric": "entailment",
    "anti_bias": true,
    "abstain_below": 0.70,
    "flagged_only": false
  }
}
```

- **Rubrics:** `entailment` (`supported` / `contradicted` / `unmentioned`), `compliance` (`compliant` / `violation` / `insufficient_evidence`), or `binary` (`supported` / `unsupported`).
- **Built-In Zero-Copy Security Rails:** `vault_query` (and `qwg_decide`'s `state_vault_query`) enforces workspace-root containment (`code: 403` on escape), mandatory passage screening (`screen: true, rerank: true`, never skippable), clean span assembly free of `<|memory_vault_recall|>` banners, fail-closed rejection on 100% quarantine, verifiable `vault_citations` (`file#Lstart-Lend`), and an automatic packed **state-injection canary** that withholds answers if hidden prompt injection is detected.

### Capability-Packed Cognitive Rails

When a packed-capable sidecar is active, Qwegn's 7 built-in cognitive rails (`QWCognitiveRails`) upgrade automatically:

- **`qwg_guard`:** Packs primary `allow`/`confirm`/`deny` classification with 4 risk probes (`destructive`, `exfiltration`, `privilege`, `mutation`) in one pass and applies chunk-max scanning on commands `> 12K` characters.
- **`qwg_rerank_screen`:** Always isolates each untrusted passage in its own evaluation state (preventing cross-passage injection bleed) with chunk-max scanning on passages `> 12K` characters.
- **`qwg_compact_select`:** Packs unpinned turns into `<= 12K` transcript windows (`<= 16` turns per pass) so compaction sees surrounding context in a single pass.
- **`qwg_skill_select`:** Automatically switches from `.multiChoice` to isolated packed `.noul` waves (`<= 64` pre-ranked skills) on sidecars that do not expose `multiple`.
- **`qwg_search_enough`:** Evaluates sufficiency, source conflict, and ranks caller-supplied `candidate_queries` in the same packed pass.
- **`qwg_supervise`:** Evaluates worker health alongside `is_looping` and `goal_drift` probes in one pass, respecting `exit_code`, `180 s` silence overrides, and `alert_after` streak buffering.
- **`qwg_route_turn`:** Packs `difficulty`, `domain`, and `costly_risk` in one pass with the `>= 32K` sticky-context guard.

---

## 5. Everyday & Power-User Recipes

### Recipe 1 — Two-Pass Financial & Tax Document Cascade (`d1-2B` → `Nemotron-8B`)

Run fast `d1-2B` over hundreds of scanned PDFs/receipts (`~16 ms` each) to filter routine items, escalating only uncertain (`abstained: true`) or high-value items to `Nemotron-3.5-Decision-8B` over the full document text:

```bash
# Pass 1: fast triage with abstention below 0.85
cat receipts.jsonl | qwg decide -m d1-2B-bf16 \
  -q "Is this a deductible business expense?" \
  --abstain-below 0.85 --stream-jsonl > pass1.jsonl

# Pass 2: escalate only abstained records to 128K packed rubric
jq -c 'select(.answers.q0.abstained == true)' pass1.jsonl \
  | qwg decide -m Nemotron-3.5-Decision-8B-QWP_8 \
    --rubric tax_deduction_rubric.json --anti-bias --stream-jsonl
```

### Recipe 2 — Systematic Research Literature Matrix

Score every downloaded paper abstract or full text against the exact same structured inclusion criteria in one packed pass per paper:

```json
{
  "layout": "throughput",
  "anti_bias": true,
  "questions": [
    {"name": "open_weights", "kind": "noul", "instructions": "Are model weights publicly released?"},
    {"name": "eval_128k", "kind": "noul", "instructions": "Does the paper report >= 128K context benchmarks?"},
    {"name": "quant_calibration", "kind": "noul", "instructions": "Does the paper measure ECE or Brier calibration after quantization?"},
    {"name": "rigor_score", "kind": "score", "instructions": "Rate experimental reproducibility.", "options": ["weak", "fair", "strong", "gold"]}
  ]
}
```

### Recipe 3 — Contract & NDA Red-Flag X-Ray (`128K` Single Pass)

Feed an entire 40-page MSA or NDA (`~30K–80K` tokens) via stdin and evaluate 12 legal red flags simultaneously (`auto_renewal`, `uncapped_liability`, `ip_assignment`, `ai_training_rights`, `non_compete`, `governing_law_conflict`, etc.) with `--layout throughput --anti-bias`.

### Recipe 4 — Local Cognitive Feed & Newsletter Triage

Pipe RSS/Atom entries or saved newsletters as JSONL through `qwg decide --stream-jsonl` to score signal-to-noise (`sponsored_content`, `actionable_research`, `matches_my_topics`) locally without sending reading habits to cloud APIs.

### Recipe 5 — Pre-Send Catch-Check (macOS Shortcut)

Bind a macOS Shortcut to copy the active draft from Mail/Slack, `POST` it to `http://127.0.0.1:8080/v1/decisions` with 4 packed binary probes (`missing_promised_attachment`, `ambiguous_deadline`, `accidental_sensitive_data`, `unintended_harsh_tone`), and show a native macOS notification only when any probe fires above `0.75`.

### Recipe 6 — Living Auto-Filing Cabinet (Folder Actions / Hazel)

Trigger a shell rule whenever a PDF lands in `~/Downloads/Inbox`:

```bash
TEXT=$(pdftotext "$1" - | head -c 24000)
DEST=$(qwg decide --server http://127.0.0.1:8080 \
  --state "$TEXT" \
  -q "Classify this document into the single best archive folder." \
  --kind choice --options "Invoices,Taxes,Medical,Legal,Travel,Misc" \
  --abstain-below 0.80 | jq -r '.answers[0] | if .abstained then "NeedsReview" else .choice end')
mkdir -p "$HOME/Documents/Filing/$DEST" && mv "$1" "$HOME/Documents/Filing/$DEST/"
```

### Recipe 7 — Git Pre-Commit DLP & Invariant Gate

Add a fast local `.git/hooks/pre-commit` check using `git diff --cached | qwg decide --server http://127.0.0.1:8080 --rubric .qwg/precommit_rubric.json --state-file -` to catch hardcoded credentials, stray debug flags, or accidentally modified release artifacts before committing.

### Recipe 8 — Offline Smart-Home Intent Router

Route voice transcripts (`--kind choice --options "lights,climate,media,security,ignore" --abstain-below 0.80`) on local hardware with zero cloud latency and fail-safe abstention on background TV chatter.

### Recipe 9 — Engineering Pre-Mortem & Release Gate

Before cutting a release or merging a subsystem PR, invoke MCP `qwg_verify_claims` against mounted specs and `git diff` summaries (`rubric: "compliance"`, `flagged_only: true`) to surface unverified claims or violated invariants with exact file/line citations.

---

## 6. Quantization & Calibration (`ADR-009`)

Decision models rely on **calibrated probability tails**, not just Top-1 argmax accuracy. Qwegn enforces `ADR-009` on every quantized decision pack:

- **Acceptance Gate:** `ΔECE <= 0.005`, `ΔBrier <= 0.003`, and `Top-1 >= 99.0%` relative to the BF16 PyTorch reference.
- **Recommended Format:** `QWP_8` (`hq8_g32` dense weights + uncompressed `bf16` `lm_head` and norms) preserves calibration cleanly while halving footprint (`~15.9 GiB` BF16 -> `~8.7–9.2 GiB` `QWP_8`).
- **Post-Quantization Calibration (`qwg calibrate`):** Fit bucket temperatures and PAV isotonic tables from labeled logit JSONL samples and drop the resulting `calibration.json` directly inside the model pack directory:

```bash
qwg calibrate --input eval_logits.jsonl --out ~/.qwg/models/<decision-pack>/calibration.json --isotonic
```

---

## 7. Bicameral Chat Guardrails & Multi-Protocol `Auto` Effort

When a Decision Sidecar is co-resident alongside your primary LLM, Qwegn enables four zero-bloat bicameral rails (opt-in guardrails stay strictly `off` by default with `0 ms` overhead):

- **Multi-Protocol `Auto` Effort (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`):** Setting `reasoning.effort = "auto"` (or setting server default `reasoningEffort = "auto"`) classifies turn complexity and costly risk across Claude Code, Codex, OpenAI clients, and WebUI Chat. While the sidecar evaluates on GPU, Qwegn overlaps `< 15 ms` CPU Vault incremental refresh in parallel, and on `>= 32K` sticky contexts enforces thinking caps via `QWThinkingBudgetConstraint` without mutating system prompt tokens (preserving `100%` `PrefixCache`).
- **2-Tier Grounding Audit (`grounding_audit: post_flight_nli` & `POST /v1/cognitive/audit-claims`):** Extracts verifiable prose claims (stripping `<think>` and fenced code), checks Tier 1 Mounted Vault v2 screened spans (with state-injection canary) → Tier 2 Turn Context / Tool Outputs (`<= 16K`) → Tier 3 honest `no_evidence` skip. Available automatically per turn (`event: qwegn.grounding_audit`), via 1-click **Audit Claims** in WebUI Chat, or via MCP `qwg_verify_claims` (`answer_text`).
- **Semantic Tool-Call Firewall (`tool_firewall: advisory | strict` & MCP `qwg_guard`):** Runs deterministic red-line scanning on decoded JSON string leaves plus packed `intent_aligned`, `destructive`, and `argument_grounded` probes before tool execution (`event: qwegn.tool_firewall`, `X-Qwegn-Tool-Firewall`).
- **Prefix-Cache-Safe Tool-Schema Pruning (`tool_schema_prune: turn1_safe | session_sticky`):** Prunes bloated `>= 8`-tool lists on cold Turn-1 turns (`P(no_tool) >= 0.95` drop-all rail, `4`-tool floor). In `session_sticky` mode, locks the Turn-1 subset in RAM (`<= 256` sessions) so Turn 2+ system tokens `0..K` stay byte-identical and injects late-needed omitted tools as a trailing user `<tool_extension>`.
