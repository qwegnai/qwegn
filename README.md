<h1 align="center">Qwegn</h1>

<p align="center">
  <strong>From-scratch Apple Silicon LLM, VLM &amp; System-1 engine in Swift 6.2 &amp; Metal 4</strong><br/>
  Zero external C/Python runtimes · Apple10 NAX kernels · 0 steady-state allocations · 1M context
</p>

<p align="center">
  <a href="https://qwegn.app"><img src="https://img.shields.io/badge/Website-qwegn.app-0ea5e9.svg" alt="Website: qwegn.app"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <img src="https://img.shields.io/badge/Swift-6.2-orange.svg" alt="Swift 6.2">
  <img src="https://img.shields.io/badge/platform-macOS%2026.2%2B%20(Apple%20Silicon)-lightgrey.svg" alt="macOS 26.2+, Apple Silicon">
  <a href="https://github.com/qwegnai/qwegn/actions/workflows/ci.yml"><img src="https://github.com/qwegnai/qwegn/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/Release-v0.58.0-green.svg" alt="Release v0.58.0"></a>
  <a href="https://huggingface.co/qwegnai"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-qwegnai-yellow.svg" alt="Hugging Face Models"></a>
</p>

**Qwegn** (`qwg` + `Qwegn.app`) is a native Apple Silicon inference engine and quantization toolkit built from scratch in Swift 6.2 and Metal 4 — no MLX, no llama.cpp, and no PyTorch at inference time. Run local chat, OpenAI/Anthropic/Ollama-compatible APIs, `1M`-token codebase memory, and `< 15 ms` System-1 MCP tools for coding agents directly on Apple unified memory.

Runs on Apple Silicon Macs (`M1`–`M5+`; macOS 26.2+ and M5 recommended for Metal 4 NAX cooperative tensors; Xcode 26.2+ and Python 3.13 are needed only when building from source or quantizing).

<p align="center">
  <img src="assets/qwegn_vs_mtplx_race.svg" alt="Qwegn vs MTPLX v3.0.1 — Apple Silicon Inference Race &amp; llmprobe Scorecard" width="100%">
</p>

## Table of Contents

- [Quick Start](#quick-start)
- [Why Qwegn?](#why-qwegn)
- [Local Agent (`qwg-agent`)](#built-in-local-coding-agent-qwg-agent)
- [Qwegn MCP & Agent Skills](#qwegn-mcp--agent-skills)
- [Supported Models & Quantization](#supported-models--quantization)
- [Benchmarks](#benchmarks)
- [Local Server, Codebase Memory & Apps](#local-server-codebase-memory--apps)
- [CLI & Documentation](#cli--documentation)
- [Contributing, License & Citation](#contributing-license--citation)

> **Latest Release — v0.58.0:** Ships engine-wide **`MZF-KV` `Polar-LM4`** across all `25/25` causal families (`GigaChat4` **`3.15×`** `64K` prefill, `Hy4.1` **`+53.2%`** `DFly2.1` / **`-84.5%`** KV RAM, M1–M4 MMA parity), **`B=2..8` packed speculative batches** (**`+224%`** `Qwen3.8-27B` `x2`, **`+48.1%`** `Muse-Glimmer`), unified physics-grounded sparse rooflines (`+93.1%` `1M`-cap `Muse-Glimmer`, **`197.3 tok/s`** `Qwen3.8-27B` `DSpine-b16`), near-tail prefix caches (**`14×–21×`** warm TTFT, `99.7%` hit), **`Inkling-2-Mini`** vectorized `DSpark` (`+38.4%`), zero-idle on-demand server vision, and one-command `qwg run` Hugging Face auto-pull. See [CHANGELOG.md](CHANGELOG.md).

<p align="center">
  <img src="assets/qwegn_agent_v055_overview.svg" alt="Qwegn v0.55.2 Qwegn Agent Sidecar, Bicameral Engine Architecture, and Verified Performance Gains" width="100%">
</p>

## Quick Start

### 1. Install Qwegn

Install with **Homebrew** (installs `/Applications/Qwegn.app` and links `qwg` into `/opt/homebrew/bin/qwg`):

```bash
brew install --cask qwegnai/tap/qwegn
```

> On Homebrew 7+, trust the tap first if prompted (`brew tap qwegnai/tap && brew trust qwegnai/tap`).

Or download **`Qwegn-<version>-macos-arm64.dmg`** directly from [GitHub Releases](https://github.com/qwegnai/qwegn/releases), drag **`Qwegn.app`** to **`/Applications`**, and launch it:

- **`Qwegn.app` is self-contained:** it runs the local inference engine, `/ui` workbench, Metal 4 kernels, and quantizer scripts directly from the app bundle, and prompts on first launch to link `/usr/local/bin/qwg → /Applications/Qwegn.app/Contents/MacOS/qwg` when `qwg` is not already linked (also available anytime under **Settings → General → CLI Tool**).
- **Signed & notarized:** official `.dmg` and `.pkg` releases are Developer ID signed and Apple-notarized (no Gatekeeper quarantine bypass required).
- **Alternative installs:** `.pkg` installer and portable `.tar.gz` archives are also attached on [GitHub Releases](https://github.com/qwegnai/qwegn/releases), or build from source:

```bash
git clone https://github.com/qwegnai/qwegn.git && cd qwegn
make init     # verify toolchain, set up quantizer venv, generate test goldens
make build    # build release .build/release/qwg and Qwegn.app
```

### 2. Pull and Run Your First Model (16 GB+ Macs)

Start with a compact pack from [`huggingface.co/qwegnai`](https://huggingface.co/qwegnai) (`SenseNova-Loop-9B-QWP_4` is **`7.4 GiB`** and fits easily on **16 GB** M1–M5 Macs):

```bash
qwg pull qwegnai/SenseNova-Loop-9B-QWP_4
qwg run SenseNova-Loop-9B-QWP_4 --prompt "Explain unified memory in three bullet points." --max-tokens 160
qwg repl SenseNova-Loop-9B-QWP_4    # interactive terminal chat (or open /Applications/Qwegn.app)
```

Already have **MLX** or Hugging Face `safetensors` checkpoints on disk? Point `qwg` directly at their directory — no `.qwp` re-download required:

```bash
qwg serve ~/.cache/huggingface/hub/models--mlx-community--Qwen3-8B-4bit --kv-mode q4
```

### 3. Run Large MoE & PLE Models on 16–32 GB Macs (Expert & N-gram Streaming)

On 16–32 GB Macs, Qwegn runs large MoE and Per-Layer-Embedding (PLE) models without OOMs by keeping only hot experts in unified memory and streaming cold experts and `ngram.bin` tables lock-free from NVMe SSD:

```bash
# Stream cold MoE experts + PLE n-gram table (~27.3 GiB saved) on 16–32 GB unified memory
qwg serve Qwen4-35B-A3B-QWP_4 \
  --stream-ngrams \
  --resident-experts-per-layer 32 \
  --memory-policy safe \
  --kv-mode q4 \
  --no-load-vision
```

- `--resident-experts-per-layer <N>`: pins `N` hot experts per MoE layer in GPU memory and streams cold experts on demand (`0` = auto-sized to free RAM).
- `--stream-ngrams`: streams `ngram.bin` from NVMe through a `64 MiB` L1 cache instead of mapping the full PLE table into GPU RAM.
- `--memory-policy safe --kv-mode q4 --no-load-vision`: reserves OS headroom, shrinks KV cache `4×`, and keeps vision weights at `0 B` until enabled.

### 4. Start the Local Server and Query It

```bash
qwg serve GigaChat4-37B-A4B-QWP_4 --context-tokens 131072 --kv-mode q4 --mtp-backend dflash2 --mtp-drafts 5
```

Send an OpenAI-compatible request or open **`http://127.0.0.1:8080/ui`** in your browser for the built-in offline workbench:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"GigaChat4-37B-A4B-QWP_4","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128}'
```

## Why Qwegn?

- **Zero-Allocation Metal 4 Core**: Direct Metal command encoding, Apple10 NAX cooperative-tensor prefill (up to **`6,462 tok/s`**), up to **98% DRAM GEMV bandwidth**, and **0 heap / Metal-buffer allocations** in steady-state decode.
- **1M-Token Context Without Retraining**: Training-free Latent Sparse Attention (`Ward-512` & `e-means-4096`) delivers up to **`6,033 / 120.9 tok/s` at 1M tokens** with `69/69` `3/3` multi-hop needle recall (`16K–1M`) and scales KV admission up to `16M` tokens. [LSA guide](docs/lsa.md)
- **Up to 321B MoE on One Mac**: Mixed `HQ` / `AQ` / spherical `SHVQ{1..4}` (`2.52–3.84 bpw`) plus `VQ2`/`VQ4` PLE tables fit `321B` (`100.6 GiB`), `280B` (`81.6 GiB`), and `124B` (`52.2 GiB`) packs 100% UMA-resident, with lock-free NVMe expert streaming for oversized packs. [Quantization guide](docs/quantization.md)
- **Lossless Multi-Engine Speculative Decoding**: Zero-bubble async NextN, MTP, Variational, Split-KV/NAX `DFlash 2`, `DSpine` (`B=2..16`), `DSpark`, `ECHO`, prompt lookup (`up to 433.0 tok/s` serve spec · `301.9 tok/s` lossless CLI `DFlash 2` · `250.4 tok/s` HTTP · `254.1 tok/s` exact GPU stochastic), and grammar-accelerated JSON & tool-call speculation (`1.27×–3.18×` speedup). [Tuning & knobs](docs/tuning.md)
- **Multimodal Vision/Video & Instant Repo Memory (`.qwcache`)**: On-demand FP16 Metal ViT (`0.43–0.85 s` `AVFoundation` video, `0.81 s` image, 3D `MRoPE`/`VideoRoPE`, `0 B` idle RAM via `--load-vision`), `256`-token paged Radix KV cache (`1.72×–2.43×` faster 8-subagent waves), and COW repo memory (`qwg index`, up to `74.3×` faster TTFT). [Whitepaper](docs/lsa-codebase-memory-whitepaper.md)
- **Bicameral Decision Sidecar & `15`-Tool MCP Substrate**: Co-locate a capability-matched decision model (`d1-2B-bf16` or `128K` `Nemotron-3.5-Decision-8B-QWP_8`) alongside your main LLM for calibrated rubrics, zero-copy Vault claim verification (`qwg_verify_claims`), shell safety gates, lossless compaction, and worker orchestration. [Decision models guide](docs/decision-models.md)

## Built-In Local Coding Agent (`qwg-agent`)

`Qwegn.app` ships a static Go coding agent (`qwg-agent`) — zero external daemons, zero CORS headers, launched lazily by `qwg serve` over a private `0600` Unix domain socket when you open **`http://127.0.0.1:8080/ui?tab=agent`**.

- **Workspace-Jailed Security:** Every file write runs through Go `os.Root` with pre/post SHA-256 **Undo Edit** (`409 UNDO_DRIFT_CONFLICT` if modified externally). Every `run_shell` executes inside macOS `sandbox-exec` Seatbelt with `(deny network*)`, scrubbed environment, and credential-tree denies.
- **Tools, Parallelism & Planning:** Built-in `read_file`, `search_files`, `edit_file`, `run_shell`, `manage_process`, `update_plan`, `ask_user`, `delegate_task` (`research` / `verifier` / `coder` DAG + git worktrees), SSRF-safe `web_search` / `web_fetch` / `download_file`, live `SKILL.md` hot reload, and curated Vault v2 + Browser MCP presets.
- **4 Approval Modes & 7 Presets:** Switch between `read-only`, `ask`, `sandbox-auto` (powered by `qwg_guard`; fails closed to `ask` when no sidecar is loaded), and `auto`, plus `Coding Agent`, `Architect / Planner`, `Orchestrator`, `Debugger`, `Code Reviewer`, `Concise Operator`, and `Research Analyst` presets.
- **Bicameral Decision Sidecar & Offline Workbench:** Co-locate `d1-2B-bf16` (`3.57 GiB`) or `Nemotron-3.5-Decision-8B-QWP_8` (`9.89 GiB`, `128K`) for batch tool screening, `Auto` reasoning effort, and 2-tier `grounding_audit`, with offline Mermaid diagrams (`QWGMermaid`) and syntax highlighting (`QWGHighlight`). Disable anytime via `--no-agent` or toggle **Plain Chat**.

```bash
# Start primary LLM + Decision Sidecar + bundled qwg-agent, then verify health
qwg serve Qwen4-35B-A3B-QAT-QWP_4 --stream-ngrams --mtp-backend dspine --decision-model d1-2B-bf16 --kv-mode q4 --no-lazy
qwg-agent doctor --engine-url http://127.0.0.1:8080 --json
```

## Qwegn MCP & Agent Skills

Qwegn ships a local MCP server (`POST /mcp` and `qwg mcp`) plus a standard [`skills/`](skills/README.md) suite so **Claude Code**, **Codex**, **OpenCode**, **Cursor**, **Zed**, **Hermes**, and **OMP** can offload codebase/PDF search, command safety checks, transcript compaction, and routing to your Mac's unified memory.

### 1. Connect Qwegn MCP

Run Qwegn MCP **co-resident with `qwg serve`** (or `Qwegn.app`) to share the primary LLM and Cognitive Vault v2, or run it **standalone over stdio** with only the lightweight System-1 sidecar:

```bash
# Option A: Co-resident server (primary LLM + System-1 sidecar + indexed repo & docs)
qwg pull qwegnai/d1-2B-bf16
qwg index . --docs ./docs
qwg serve GigaChat4-37B-A4B-QWP_4 --pin-model --decision-model d1-2B-bf16 --repo . --docs ./docs

# Option B: Standalone lightweight stdio MCP (sidecar only, no full chat LLM)
qwg mcp -m d1-2B-bf16
```

Wire your preferred MCP client via **stdio** or **Streamable HTTP**:

```bash
# Claude Code (stdio proxy to running qwg serve; or swap args for standalone `-m d1-2B-bf16`)
claude mcp add qwegn -- qwg mcp --server http://127.0.0.1:8080
```

```jsonc
// Stdio JSON (.mcp.json / Codex / Zed)           // Streamable HTTP (OMP / Hermes / Cursor / OpenCode)
{                                                  {
  "mcpServers": {                                    "mcpServers": {
    "qwegn": {                                         "qwegn": {
      "command": "qwg",                                  "type": "http",
      "args": ["mcp", "--server", "http://127.0.0.1:8080"]  "url": "http://127.0.0.1:8080/mcp"
    }                                                  }
  }                                                  }
}                                                  }
```

### 2. Install Qwegn Agent Skills (`npx skills`)

Install the 5 public Qwegn MCP skills globally into your coding agents using the standard [`skills`](https://github.com/vercel-labs/skills) CLI:

```bash
# Install all Qwegn MCP skills globally across detected coding agents
npx skills add qwegnai/qwegn -g

# Inspect available skills or install specific skills for selected agents
npx skills add qwegnai/qwegn --list
npx skills add qwegnai/qwegn -g --skill qwegn-vault --skill qwegn-guard -a claude-code -a codex
```

Using **Claude Code Plugins**? Run `/plugin marketplace add qwegnai/qwegn` then `/plugin install qwegn-mcp@qwegn`. See [`skills/README.md`](skills/README.md) for manual `hermes`/`omp` copy commands and a minimal `AGENTS.md` snippet.

### 3. Included Skills Reference

| Skill | Description | Developer Use Case | Qwegn MCP Tools |
| :--- | :--- | :--- | :--- |
| [`qwegn-mcp-setup`](skills/qwegn-mcp-setup/SKILL.md) | User-invoked (`/qwegn-mcp-setup`, `0` idle context tokens) setup checklist for `qwg serve`, `qwg mcp`, and Vault v2 packs | First-time wiring of Claude Code, Codex, OpenCode, Hermes, or OMP to Qwegn MCP and verifying sidecar + mounted repos | `qwg_status`, `qwg_vault_status`, `qwg_vault_mount` |
| [`qwegn-vault`](skills/qwegn-vault/SKILL.md) | Screened Hybrid RRF search across multi-repo codebases, `1-hop` AST declaration slices, and `#pN` PDF/Markdown specs | Exploring unfamiliar repos or architecture specs in one `< 15 ms` call before burning context on blind `grep` loops | `qwg_vault_query`, `qwg_vault_mount`, `qwg_vault_status`, `qwg_search_enough` |
| [`qwegn-guard`](skills/qwegn-guard/SKILL.md) | Code-outranks-model shell safety classifier and untrusted web/RAG prompt-injection filter | Vetting mutating, destructive, or network shell commands (`allow`/`confirm`/`deny`) and screening scraped docs or PR comments | `qwg_guard`, `qwg_rerank_screen` |
| [`qwegn-compaction-and-episodic`](skills/qwegn-compaction-and-episodic/SKILL.md) | Calibrated `keep`/`summarize`/`drop` turn selector paired with a `0o600` local BM25 transcript archive | Shrinking long coding sessions losslessly while recovering exact commit SHAs, paths, flags, and stack traces verbatim | `qwg_compact_select`, `qwg_episodic_recover` |
| [`qwegn-orchestrate`](skills/qwegn-orchestrate/SKILL.md) | Sub-`15 ms` worker supervision, two-stage skill shortlisting, sticky-KV tier routing, and closed-set rubrics | Supervising async subagents without polling loops, pruning `>= 30` skill catalogs, and routing turns across `>= 32K` caches | `qwg_supervise`, `qwg_skill_select`, `qwg_route_turn`, `qwg_decide`, `qwg_ask` |

## Supported Models & Quantization

Official packs are listed with architecture cards and `llmprobe` fidelity suites in [**`docs/models.md`**](docs/models.md):

> **Pure-KL QAT v2 Packs (`Qwegn-Gym`):** **`Qwen4-35B-A3B-QAT-QWP_4`** (`20.73 GiB`, `HQ4_G32` dense + `HQ8_G32` head + `HQ4_G64` 3D experts) cuts exact BF16 Forward KL **`-48.8%`** (`0.03484` vs `0.06800` PTQ), hits **`71/92` Core-92** (`-11.0%` wall) and **`76/100` Code-100**, **`96.7%` GSM8K**, **`80.0%` GPQA-30**, **`92.7% / 88.4%+` EvalPlus HE**, **`90.2% / 77.2%+` MBPP**, **`5,676 tok/s`** `4K` prefill (`5,425` `16K` HTTP `q4`), **`424.3–433.0 tok/s`** speculative peak, **`250.4 tok/s`** `q4` / **`234.7–246.0 tok/s`** `f16` HTTP decode, **`362.4 tok/s`** flat `65.4K` predictable (`212.8` `65.4K` stoch), and **`301.9 tok/s`** lossless CLI `DFlash-2` (`τ = 5.80` · `258.2` math · **`254.1 tok/s`** `T=1.0` · **`113.3 tok/s`** `T=0.7` pure-temp GPU LC `+380%` · **`190.6 tok/s`** `Apple9`). **`Qwen4-35B-A3B-QAT-QWP-Mixed`** (`21.58 GiB`, `HQ8_G32` dense + pure Stage-1 3D-expert QAT) cuts BF16 KL **`-62.1%`** (`0.02576`), wins **`289/372` grand total** with zero regressions (**`83.0%` MMLU-Pro-100**, **`94.5% / 90.9%+` EvalPlus HE**, **`77.26%` full `N=541` IFEval**), and hits **`229.4 tok/s`** `T=1.0` GPU stochastic / **`199.0 tok/s`** greedy (`175.2` `@4K` `+8.5%`) lossless `DFlash-2`.

| Model Pack (`qwegnai/*`) | Architecture | Quant & Size | Prefill Peak | Speculative Decode | Max Context / 1M | Details |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| [`Qwen3.6-35B-A3B-QWP_4`](https://huggingface.co/qwegnai/Qwen3.6-35B-A3B-QWP_4) | 40L MoE (`10` QSA + `30` GDN, `256` exp) | `HQ4_G32` | **6,462 tok/s** | **382.8 tok/s** (`324.3` CLI `d=5`) | `1M` (`6,033 / 120.9 tok/s`) | [Card](docs/models.md#qwen36-35b-a3b) |
| [`Qwen4-35B-A3B-QWP_4`](https://huggingface.co/qwegnai/Qwen4-35B-A3B-QWP_4) | 40L MoE (`30` GDN + `10` QSA, `256` exp, `4×` HC, PLE, ViT) | `HQ4_G64 + VQ2` (`31.25 GiB`) | **5,068 tok/s** (`5,136` `@4K`) | **304.3 tok/s** pred (`193.0` DF2 · `195.1` srv) | `1M` QSA (`e-means` `@>2K`) | [Card](docs/models.md#qwen4-35b-a3b) |
| [`Qwen4-35B-A3B-QAT-QWP_4`](https://huggingface.co/qwegnai/Qwen4-35B-A3B-QAT-QWP_4) *(QAT v2)* | 40L MoE (`Qwegn-Gym` Pure-KL QAT v2, `-48.8%` KL) | `HQ4_G32 + HQ8 head + VQ2` (`31.63 GiB`) | **5,676 tok/s** (`7–8 ms` warm) | **455.7 tok/s** `DSpine` (`205.0` med · `187.2 / 309.6` `@1M`) | `1M` QSA (`291/291` API · `627.2` `x8` · `83/100` Code · `70/92` Core) | [Card](docs/models.md#qwen4-35b-a3b) |
| [`Qwen4-35B-A3B-QAT-QWP-Mixed`](https://huggingface.co/qwegnai/Qwen4-35B-A3B-QAT-QWP-Mixed) *(QAT)* | 40L MoE (Pure Stage-1 3D-Exp QAT, `-62.1%` KL) | `HQ8_G32 + HQ4_G64 + VQ2` (`32.48 GiB`) | **4,728 tok/s** (`+1.6%` CLI) | **369.5 tok/s** pred (`229.4` `T=1` · `199.0` CLI · `175.2` `@4K`) | `1M` QSA (`289/372` · `83.0%` MMLU-Pro · `94.5%` HE) | [Card](docs/models.md#qwen4-35b-a3b) |
| [`Apex-35B-V1.0-QWP_4`](https://huggingface.co/qwegnai/Apex-35B-V1.0-QWP_4) | 40L MoE (`35.95B`/`3B`, ViT) | `HQ4_G32_M5` (`22.2 GiB`) | **6,416 tok/s** | **261.1 tok/s** (`178.0` srv) | `1M` (**`5,491 / 100.9 tok/s`**) | [Card](docs/models.md#apex-35b-v10) |
| `Maxwell-V1-Flash-QWP-Mixed` | 45L all-MBSA + `4×` mHC (`36.8B`/`3.2B`) | `HQ8 + SHVQ3/4` (`17.2 GiB`) | **5,324 tok/s** | **210.5 tok/s** (`104.0` srv) | `524K` (`1,620 / 20.8` `@64K`) | [Card](docs/models.md#maxwell-v1-flash) |
| [`GigaChat4-37B-A4B-QWP_4`](https://huggingface.co/qwegnai/GigaChat4-37B-A4B-QWP_4) | 32L MoE (`24` GDN + `8` MLA-DSA, `192` exp) | `SHVQ4_G32` (`20.8 GiB` w/ `DF2`) | **4,770 tok/s** | **323.8 tok/s** (`164.4` srv · `158.9` CLI · `126.1` `T=1`) | `1M` (`3/3` `@300K` · `<27 GiB`) | [Card](docs/models.md#gigachat4-37b-a4b) |
| [`Inkling-2-Mini-QWP-Mixed-Fast`](https://huggingface.co/qwegnai/Inkling-2-Mini-QWP-Mixed-Fast) | 48-visit looped MoE + `DFlash2`/`DSpark` + ViT | `SHVQ4/2/3` (`10.2 GiB`) | **3,638 tok/s** | **187.4 tok/s** DF2 (`171.4` `T=1` srv · `90.7` CLI · `100.6` `B=4`) | `1M` (`2,298 / 40.9` · `512K` `55.0`) | [Card](docs/models.md#inkling-2-mini) |
| [`Qwen3.8-Flash-Next-QWP-Mixed`](https://huggingface.co/qwegnai/Qwen3.8-Flash-Next-QWP-Mixed) | 48L MoE (`12` QSA + `36` GDN, PLE, ViT) | `HQ8 + HQ4 + VQ2` (`98.4 GiB`) | **3,035 tok/s** | **177.2 tok/s** DF2 (`121.4` CLI · `125.9` `T=1` · `10/10` Code-10) | `1M` `e-means` (`1,888 / 63.7 tok/s`) | [Card](docs/models.md#qwen38-flash-next) |
| [`Ling-3.2-air-QWP-Mixed`](https://huggingface.co/qwegnai/Ling-3.2-air-QWP-Mixed) | 42L `bailing_moe_v3_vl` (`35` KDA + `7` MLA, ViT) | `HQ8 + SHVQ3` (`52.2 GiB`) | **3,204 tok/s** (`3,128` `@4K`) | **118.5 tok/s** (`105.4` srv · `103.1` NextN) | `262K` (`3/3` needle `16.9K–137.4K`) | [Card](docs/models.md#ling-32-air) |
| [`Edge0-145B-QWP-Mixed`](https://huggingface.co/qwegnai/Edge0-145B-QWP-Mixed) | 48L `145B` MoE + `VQ2` PLE | `HQ8 + HQ4 + VQ2` (`83.1 GiB`) | **2,413 tok/s** (`2,202` srv) | **142.3 tok/s** (`73.1` srv · `83/100` Code) | `1M` UMA (`1,612` `@358.7K` `3/3`) | [Card](docs/models.md#edge0-145b) |
| [`Hy4.1-flash-QWP_4`](https://huggingface.co/qwegnai/Hy4.1-flash-QWP_4) | 42L `220.2B`/`11.3B` (`32H/64H` MLA-DSA, `8`-row `iHC`, `4L` Engram, ViT) | `Tile16 W4A8/W8A8 + VQ4_G32` (`101.1 GiB`) | `38.9 tok/s` `@65.6K` | **48.2 tok/s** `DFly2.1` (**`71.7`** factual · **`118.2`** `B=8` stoch) | `1M` (`282/282` `off` · `215/215` `xhigh` · `83/100` Code) | [Card](docs/models.md#hy41-flash) |
| [`Muse-Glimmer-1.5-30B-QAT-QWP_4`](https://huggingface.co/qwegnai/Muse-Glimmer-1.5-30B-QAT-QWP_4) *(QAD)* | 52L dense (`39` SWA-`2048` + `13` global NoPE, ViT-G/14) | `Tile16_W4A8_G256` (`18.82 GiB` disk, `15.92 GiB` RSS w/ DF2) | **2,038.2 tok/s** (`113.7 TOPS`) | **170.59 tok/s** `DFlash-2` (**`7.77×`** · `490.7` peak) | `1M` `f16` KV (`3/3` NIAH · `79/100` Code · `100%` API) | [Card](docs/models.md) |
| [`NemoChonk-Nano-95B-A7B-Preview-QWP_4`](https://huggingface.co/qwegnai/NemoChonk-Nano-95B-A7B-Preview-QWP_4) | `mistral_large5` (`WideResidual`, GDP, `SparseMQA`, `512` exp, Pixtral) | `MXFP4_G32 + Tile16 HQ4A8/HQ8A8` (`53.35 GiB`, `v0.57.0+`) | **2,682.9 tok/s** (`2,670.2` `@16K`) | **113.3 tok/s** srv (`105.6` CLI `d=3` · `78/100` Code · `-52.9%` KL) | `1M` `q4` KV (`17.3K` NIAH · `93.9%` fid) | [Card](docs/models.md#nemochonk-nano-95b) |
| [`SenseNova-Loop-9B-QWP_4`](https://huggingface.co/qwegnai/SenseNova-Loop-9B-QWP_4) | 56L `2×` looped `F32` mHC + ViT | `HQ4_G32` (`7.4 GiB`) | **2,045 tok/s** | **165.7 tok/s** (`153.0` `B=4`) | `524K` YaRN (`49.4 tok/s` `@1M`) | [Card](docs/models.md#sensenova-loop-9b) |
| [`Qwen3.8-27B-QWP_4`](https://huggingface.co/qwegnai/Qwen3.8-27B-QWP_4) | 64L dense (`16` GQA + `48` GDN, ViT) | `HQ4_G32` (+ `DSpine`/`DF2`) | **1,043 tok/s** | **154.2 tok/s** DF2 (`109.9` CLI) / **148.0** DSpine (`106.2` CLI) | `1M` `e-means` (`831 / 36.5 tok/s`) | [Card](docs/models.md#qwen38-27b) |
| [`ERNIE-5.5-Flash-Base-QWP-Mixed`](https://huggingface.co/qwegnai/ERNIE-5.5-Flash-Base-QWP-Mixed) | 43L `280B`/`14B` (`37` HCA + `6` MLA-DSA) | `HQ8 + SHVQ15/3` (`81.6 GiB`) | **1,421 tok/s** (`1,203` srv) | **54.5 tok/s** (`53.6` srv · `52.6` ECHO) | `1M` UMA (`480` `@296K` `3/3`, `85.1 GiB`) | [Card](docs/models.md#ernie-55-flash-base) |
| [`ERNIE-5.5-Flash-Preview-QWP-Mixed-Fast`](https://huggingface.co/qwegnai/ERNIE-5.5-Flash-Preview-QWP-Mixed-Fast) ([`QWP-Mixed`](https://huggingface.co/qwegnai/ERNIE-5.5-Flash-Preview-QWP-Mixed)) | 43L `280B`/`14B` (`chatv2p3`, `DSpark`, `FlashIndexer`) | `HQ4_G32_M5` / `HQ8` + `SHVQ15/3` (`77.9–81.6 GiB` disk) | **1,418 tok/s** *(Fast)* / **1,368** *(QWP-Mixed)* | **119.4 tok/s** `DSpark` (`95.2` JSON · `82–83/100` Code) | `1M` UMA (`3/3` needle `16K–126K` · `68.0` `@65.6K`) | [Card](docs/models.md#ernie-55-flash-preview) |
| [`GLM-5.3-Flash-QWP-Mixed`](https://huggingface.co/qwegnai/GLM-5.3-Flash-QWP-Mixed) | 45L `321B`/`18B` (`34` KDA + `11` MLA) | `SHVQ4/2/3` (`100.6 GiB`) | **840 tok/s** (`825` `@18K`) | **55.6 tok/s** (`50.1` NextN · `78.0` `B=8`) | `1M` UMA (`661 / 36.8` `@259K` `3/3`, `103.0 GiB`) | [Card](docs/models.md#glm-53-flash) |

Standard `llama`, `qwen2`, `qwen3`, `qwen3_moe`, `qwen3_5*`, `qwen4*`, `mistral`, and MLX-formatted checkpoints are also adopted automatically with per-model profiles stored under `~/.qwg/profiles/`. Quantize any Hugging Face checkpoint and verify memory fit locally:

```bash
qwg pull Qwen/Qwen3.8-27B --folder ~/.qwg/hf
qwg quantize ~/.qwg/hf/Qwen3.8-27B --out ~/.qwg/models/Qwen3.8-27B-QWP_4 --quant hq4_g32
qwg plan --config ~/.qwg/models/Qwen3.8-27B-QWP_4/config.json --context-tokens 262144 --kv-mode q4
```

## Benchmarks

All numbers are measured on an idle Apple M5 Max (`Mac17,6`, 40-core Apple10 NAX GPU, 128 GB unified memory, macOS 26.2+) with `llmprobe v0.6.16–v0.6.18` and `0` steady-state allocations. In matched sequential solo-server races on `Qwen4-35B-A3B` + lossless Split-KV/NAX `DFlash-2` (`73,728` context, GPU PLE) against `MTPLX v3.0.1`, Qwegn wins **`10/10` HTTP decode workloads** (`+1.7%` to `+39.1%` on `f16` KV up to **`234.7–246.0 tok/s`**, and a **`9/9` full sweep** on true `q4` KV up to **`250.4 tok/s`** decode and **`5,424.7 tok/s`** `16K` prefill), holds `65.4K` predictable decode within `-3.2%` of `512` (`374.5 -> 362.4 tok/s`) while beating MTPLX on `65.4K` stochastic decode (`212.8` vs `200.3 tok/s`), sweeps **`4/4` warm prefix-cache probes** (`7–8 ms` exact `32.6×–37.3×`, `57 ms` turn-2 `2.28×`, `107 ms` suffix `1.61×`, `122 ms` partial `4K` `6.64×`), scales **`2.27×` higher at `x8` concurrency** (`614.6` vs `270.5 tok/s`), and passes **`294/294 (100%)` `llmprobe` MUST conformance** in `6m 11s` (`rc=0`, `0` HTTP 500s).

<p align="center">
  <img src="assets/qwegn_dspine_1m_8x_comparison.svg" alt="Qwegn v0.54.2 Qwen4-35B-A3B-QAT + DSpine 512 to 1M Context Scaling and 1x to 8x Concurrency Comparison" width="100%">
</p>

<p align="center">
  <img src="assets/qwegn_lsa_emeans_overview.svg" alt="Qwegn 64K to 1M Long-Context Scaling Overview" width="100%">
</p>

See [**`docs/benchmarks.md`**](docs/benchmarks.md) for the complete Qwegn vs `MTPLX v3.0.1` head-to-head race & `llmprobe` scorecard, `512 → 1M` scaling tables, and paired A/B methodology (`Scripts/paired_perf.py`).

## Local Server, Codebase Memory & Apps

Index any git repository into `<repo>/.qwg/` (`manifest.json` + `.qwcache`) for cold-free prefix mounting across `qwg repl`, `qwg run`, and `qwg serve` (**54×–74× faster TTFT**, `96.9%` free 1M window, live `<|memory_delta|>` git diffs):

```bash
qwg index /path/to/repo --model ~/.qwg/models/Qwen3.8-Flash-Next-QWP-Mixed
cd /path/to/repo && qwg repl --model Qwen3.8-Flash-Next-QWP-Mixed
qwg serve ~/.qwg/models/Ling-3.2-air-QWP-Mixed --host 127.0.0.1 --port 8080 --kv-mode q4 --context-tokens 65536 --no-lazy
```

| Protocol | Key Endpoints | Highlights |
| :--- | :--- | :--- |
| **OpenAI** | `/v1/chat/completions` · `/v1/responses` · `/v1/completions` · `/v1/models` | Streaming SSE (`TCP_NODELAY`), multimodal `image_url`, JSON schema & tool calls, `reasoning_content`, live load/unload |
| **Anthropic** | `/v1/messages` · `/v1/messages/count_tokens` | SSE streams, system prompts, extended thinking blocks, tool use, exact token counts |
| **Ollama & Tokenizers** | `/api/{chat,generate,show,tags,ps,load,unload}` · `/tokenize` · `/detokenize` · `/tokenizer_info` | NDJSON streaming and `lm_eval` / `inspect_ai` tokenizer inspection |
| **Decisions, Embeddings & MCP** | `/v1/decisions[/batch]` · `/v1/systemone[/batch]` · `/v1/qwegn` · `/v1/embeddings` · `/v1/rerank` · `/mcp` | Calibrated System-1 sidecar (`d1-2B`, cross-encoder `.sequencePair` rerank, RFC 7578 vision, `X-Qwegn-Decision-Route`) |
| **Memory & Telemetry** | `/v1/memory/{inspect,index,mount,unmount,query}` · `/v1/sessions/*` · `/v1/engine/info` · `/ui` · `/metrics` | Streaming `.qwcache` indexing (`#modal-memory-pack`), built-in web workbench (`/ui`), and Prometheus telemetry |

<p align="center">
  <img src="assets/qwegn_agent.png" alt="Qwegn v0.55.2 /ui?tab=agent workspace-jailed local coding agent showing Seatbelt run_shell, edit_file diff with Undo Edit, offline Mermaid architecture diagram, and syntax-highlighted Swift code" width="100%">
</p>

<table>
  <tr>
    <td width="64%"><img src="assets/qwegn_dashboard.png" alt="Qwegn v0.55.2 /ui Monitor dashboard showing co-resident Qwen4-35B-A3B-QAT-QWP_4, d1-2B-bf16 Decision Sidecar, and unified memory telemetry" width="100%"></td>
    <td width="36%" align="center"><img src="assets/qwegn_menubar.png" alt="Qwegn.app v0.55.2 menu bar control panel showing co-resident primary LLM, single-line Decision Model pills, and UMA memory" width="100%"></td>
  </tr>
  <tr>
    <td width="55%"><img src="assets/qwegn_decisions.png" alt="Qwegn v0.55.2 /ui Decisions workbench evaluating Qwegn Ask (/v1/qwegn) calibrated System-1 probabilities" width="100%"></td>
    <td width="45%"><img src="assets/qwegn_chat_decision.png" alt="Qwegn v0.55.2 /ui Plain Chat with live d1-2B-bf16 Decision Sidecar, Auto effort badge, Mermaid diagram, and Claim Audit" width="100%"></td>
  </tr>
</table>

## CLI & Documentation

| Command | Summary |
| :--- | :--- |
| `qwg init` / `plan` | Set up quantizer Python venv (`--python`) or inspect GPU memory budgets |
| `qwg pull` / `quantize` / `inspect` | Download HF checkpoints, pack page-aligned `.qwp`, validate geometry/hashes |
| `qwg run` / `repl` / `serve` | Run single-shot prompts, interactive terminal chat, or multi-protocol HTTP server |
| `qwg index` | Build 3-tier LSA codebase & PDF/Markdown Vault v2 pack (`<repo>/.qwg/`) |
| `qwg decide` / `calibrate` / `mcp` | Evaluate System-1 decisions, fit calibration tables, or run stdio MCP server |
| `qwg bench` / `telemetry` / `update` | Run kernel regression suites, inspect hardware telemetry, or update `qwg` |

Key runtime flags: `--context-tokens` (`4096` up to `16777216`, UMA-bounded), `--kv-mode` (`q4` default, `q8`, `f16`), `--lsa-mode` (`auto`), `--lsa-cross-loop-reuse`, `--mtp-drafts` (`0...15`), `--moe-spec-budget` (`0...64`), `--memory-policy` (`maxResident` / `safe`), `--load-vision`, `--stream-ngrams`, `--dflash-draft-pack`, `--decision-model`, `--pin-model`, `--repo`, and `--docs`.

| Guide | Covers |
| :--- | :--- |
| [`docs/models.md`](docs/models.md) | Official model catalog, SVG infographics, and supported HF `model_type` matrix |
| [`docs/decision-models.md`](docs/decision-models.md) | Generalized decision sidecars (`d1-2B`, `Nemotron-3.5-Decision-8B`), `qwg decide` JSONL pipelines, and `qwg_verify_claims` MCP recipes |
| [`docs/benchmarks.md`](docs/benchmarks.md) | Complete `512 → 1M` benchmarks and paired A/B protocol |
| [`docs/settings-reference.md`](docs/settings-reference.md) | Copy-paste recipes, knob precedence, and full CLI/env/settings reference |
| [`docs/tuning.md`](docs/tuning.md) | Memory residency, cold-expert streaming, and kernel tuning ledger |
| [`docs/quantization.md`](docs/quantization.md) | `HQ`, `AQ`, spherical `SHVQ{1,15,2,3,4}`, and `VQ2`/`VQ4` PLE formats |
| [`docs/lsa.md`](docs/lsa.md) · [Memory Packs](docs/lsa-codebase-memory-whitepaper.md) · [Beyond-1M](docs/beyond-1m-ulsa-whitepaper.md) | Latent Sparse Attention (`Ward-512`, `e-means`), `.qwcache`, and `> 1M` scaling |
| [`docs/menu-bar-app.md`](docs/menu-bar-app.md) & [`skills/README.md`](skills/README.md) | `Qwegn.app` (`qwg-menu`) controls and Qwegn MCP agent skills |
| [`docs/reporting-bugs.md`](docs/reporting-bugs.md) & [`skills/qwegn-bug-report`](skills/qwegn-bug-report/SKILL.md) | User & AI-agent bug reporting, `QW_DUMP_PSOS=1`, and `QW_TRACE_ACTIVATIONS=1` tracing |

## Contributing, License & Citation

Contributors run `make lint` (style, capability seams, skill hygiene, Metal basis & reachability gates) and `make test` (`--no-parallel` XCTest & Swift Testing suites; full `make ci` at milestones). Module layers: `Sources/Foundation` (`QWCore`, `QWQuant`, `QWAlloc`, `QWHAL`) · `Sources/Operators` (`QWGEMM`, `QWAttn`, `QWGDN`, `QWMLP`, `QWHead`, `QWKV`, `QWNorm`, `QWRope`, `QWHyperPLE`) · `Sources/Subsystems` (`QWMTP`, `QWToken`, `QWVision`, `QWMM`, `QWDecision`) · `Sources/Runtime` (`QWLoad`, `QWEngine`, `QWMemoryPack`) · `Sources/QWMetal` · `Sources/Apps` (`qwg`, `QWServer`, `QWMenuBar`, `qwg-bench-kernels`).

Thanks to everyone who has helped improve Qwegn — see [CONTRIBUTORS.md](CONTRIBUTORS.md) (including [@ViktorBystrov72](https://github.com/ViktorBystrov72) for [#1](https://github.com/qwegnai/qwegn/pull/1)), [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and [LICENSE](LICENSE) (Apache License 2.0).

```bibtex
@software{qwegn,
  title   = {Qwegn: a from-scratch LLM/VLM inference engine for Apple Silicon},
  author  = {{QwegnAI}},
  version = {0.58.0},
  year    = {2026},
  url     = {https://github.com/qwegnai/qwegn}
}
```
