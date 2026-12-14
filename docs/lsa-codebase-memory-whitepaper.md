# Two-Tier LSA Codebase Memory Packs (`.qwcache`)

**Hardware-Accelerated Repository Knowledge & Sub-Millisecond Causal Vault Paging on Apple Silicon**

**Authors:** Qwegn Systems Architecture Team  
**Engine Version:** `Qwegn v0.53.0` (Pure Swift 6.2 & Metal 4)  
**Evaluation Platform:** Apple M5 Max (`Mac17,6`, 18-core CPU, 40-core Apple10 NAX GPU, 128 GB Unified Memory, 585 GB/s DRAM, 950 GB/s SLC, macOS 26.2+)  
**Evaluated Models:** `Qwen3.6-35B-A3B-QWP_4` (GQA + GDN MoE), `Qwen4-35B-A3B-QAT-QWP_4` (+ `DFlash-2`, QSA + GDN + `VQ2` PLE), `Inkling-2-Mini-QWP-Mixed-Fast` (+ `DFlash-2`, 48-visit Looped Sink-Rel GQA), `Qwen3.8-Flash-Next-QWP-Mixed` (48L QSA + GDN + `VQ2` PLE), `Qwen3.8-27B-QWP_4` (64L Dense Hybrid), `GigaChat4-37B-A4B-QWP_4` (MLA-DSA + NextN MTP), & `GLM-5.3-Flash-QWP-Mixed` (321B NoPE MLA + KDA)

![Two-Tier LSA Codebase Memory Architecture](../assets/qwegn_memory_pack_architecture.svg)

---

## Abstract

Long-horizon coding and research agents must simultaneously reason over **global workspace topology** and inspect **exact implementation bodies** without exhausting context capacity or incurring repeated search-tool round-trips. Existing paradigms force a compromise: reactive tool loops (`grep` / `read`) add 5–15 turns of sequential exploration latency; chunked vector RAG fragments cross-module call graphs; learned soft-token bottlenecks (e.g., Memorilla [arXiv:2610.21375]) require expensive per-model training and lose verbatim syntax; and naive full-repository pre-loading saturates the context window and degrades speculative decoding.

We present **Two-Tier Latent Sparse Attention (LSA) Codebase Memory Packs (`.qwcache`)**, a training-free memory hierarchy for hybrid recurrent-attention models ([arXiv:2610.42147]) that decouples **pinned global structural awareness** from **causal on-demand source paging**:

1. **Tier 1 — Pinned Resident LSA Cortex (`~32.7K` Tokens, `3.1%` of 1M Window):** A pre-computed, pinned GPU KV and recurrent-state snapshot combining a **Bounded Full-Workspace Structural & Concept Map** (`~10.4K` tokens indexing 100% of workspace files, digests, and extracted declarations) with verbatim shallow, temporally stable files (`~22.3K` tokens). The Cortex occupies only **`3.1%` of the 1,048,576-token window** (`264.6 MiB`–`464.2 MiB` in Q4 KV), leaving **`96.9%` (`>1.01M` tokens)** free for multi-turn reasoning and tool execution.
2. **Tier 2 — Surgical Off-Context Source Vault v2 (`< 0.5 ms` Span + 1-Hop AST Recall):** All remaining workspace files reside in an indexed off-context vault (`span_index.qidx` BM25 spans + `symbol_graph.json` 1-hop AST graph, with v1 bounded-window `4 KB` whole-file fallback). On turns with explicit code or path intent, `QWMemoryVault+TurnRecall` excludes already-resident Cortex files and pages surgical symbol spans (`<= 96` lines, `<= 896` tokens/span, `<= 2,560` tokens total including 1-hop AST) into `<|memory_vault_recall|>` in under `0.5 ms` on CPU—cutting turn recall tokens by **`-68.8%` to `-70.4%`** and speeding up Vault TTFT by **`2.79×–2.97×`** vs v1 whole-file paging with `100%` exact symbol recall.
3. **Causal Memory Turn Composer, `DFlash-2` `validStart` Decoupling & Tail Workspace Delta:** Recalled Vault snapshots are frozen per historical turn via the **Causal Memory Turn Composer** (`QWMemoryVault+TurnRecall.swift`, `QWChatTurnPreparer.swift`, `qwg.swift`), while live working-tree edits attach strictly at the active turn tail (`<|memory_delta|>`). Mounting `.qwcache` enforces the pack's `kvMode` and `lsaConfig`, pins `QLSADLT1` bases uniformly on both `QWEngineDriver` and `QWInkling2Runtime`, tolerates cross-MTP `trunkHidden` presence mismatches (`QWEngineSharedPrefix`) and `d=1` HyperStream `.qwcache` restores on `DFlash-2` servers (`FNPrefixCache`), and admits drafter-less `.qwcache` mounts directly onto `DFlash-2`-enabled runtimes via persisted `QWDFlashSessionSlot.validStart = N_cortex` across all 4 DFlash Metal kernels plus `prefixPolicyKey` pinning (`100%` Turn 1–N Cortex hits).

Across matched quiet-GPU sweeps on a `1,055`-file repository snapshot (`Qwen3.6-35B-A3B-QWP_4`, `Qwen4-35B-A3B-QAT-QWP_4` + `DFlash-2`, and `Inkling-2-Mini-QWP-Mixed-Fast` + `DFlash-2`, `v0.53.0`), Two-Tier `.qwcache` packs build in **`14.7 s`–`23.3 s`** (`266.2–432.8 MiB` `q4`), accelerate Warm TTFT by **`8.3×–10.0×`** (`0.58–1.18 s` HTTP / `0.53–1.17 s` CLI `--repo` with `~2.5K` turn suffix; **`54.4×–74.3×`** on pure `+48`-token Cortex queries), cut Vault recall tokens **`-68.8%` to `-70.4%`** (`2.79×–2.97×` TTFT), recall **`100%` (`3/3`)** live external disk edits via `<|memory_delta|>`, and sustain **`172.9 tok/s`** (`60.1%` accept) on `Qwen4-QAT` + `DFlash-2`, **`172.1 tok/s`** (`88.0%`) on `Qwen3.6` MTP, and **`60.3 tok/s`** (`49.4%–53.3%`) on `Inkling-2` + `DFlash-2` with `0` HTTP errors and `0` steady GPU allocs. Extending the evaluation across `69` quiet-GPU `64K → 1M` 3-needle runs confirms **`100%` (`69/69`, `3/3`) passkey recall** with **`6,033.3 / 120.87 tok/s` at `1M` on `Qwen3.6-35B-A3B` (`20.8×` pre / `3.41×` dec vs dense @524K)**, **`3,190.3 / 88.81 tok/s` at `1M` on `Qwen4-35B-A3B-QAT` (`+58.7%` pre / `+78.4%` dec over flat QSA)**, **`2,005.9 / 49.20 tok/s` at `1M` on `Qwen3.8-Flash-Next` (`+31.3%` pre / `+55.3%` dec)**, **`877.4 / 29.01 tok/s` at `1M` on `Qwen3.8-27B`**, **`92.88 / 85.89 tok/s` NextN MTP `d=1` (`+110.2%` vs flat @262K) on `GigaChat4-37B-A4B`**, and **`2,298.0 / 40.87 tok/s` at `1M` (`fastT4` `-89%` spill) on `Inkling-2-Mini`**.

---

## 1. Architectural Motivation & Paradigm Comparison

A repository memory subsystem for autonomous agents must satisfy four simultaneous invariants:
1. **Complete Structural Visibility:** The model must see the full file tree and top-level type/function/schema declarations from Turn 1 without blind shell searches.
2. **Bit-Exact Verbatim Recall:** Editing code or verifying invariants requires exact source lines, signatures, and constants rather than lossy vector summaries.
3. **Context Window Economy:** Resident memory must consume a small fraction of the context ceiling so long multi-turn agent trajectories never overflow.
4. **Prefix Invariance Under Edits & Tool Loops:** Recalling files or modifying the working tree mid-session must never invalidate the KV cache of prior conversation turns.

| Architectural Property | Reactive Tool Search (`grep` / `read`) | Chunked Vector RAG | Learned Soft-Token Memory (Memorilla [arXiv:2610.21375]) | **Two-Tier LSA Cortex + Vault (`.qwcache`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Global Workspace Topology** | Blind until searched | Fragmented top-$K$ chunks | Lossy compressed vectors | **100% Structural & Concept Map in Cortex (`32.7K` tok)** |
| **Training Requirement** | None | Embedding index build | ~19h on 4× H100 SFT+RL per model | **Training-free (`8.6 s`–`16.6 s` local prefill)** |
| **Free Context Budget (of 1M)** | `99.9%` | `~98%` | `~95%` | **`96.9%` (`>1,015,800` tokens free)** |
| **Resident GPU KV Footprint** | `0 MB` | External vector DB | External adapter store | **`264.6 MiB` (`35B` Q4) / `464.2 MiB` (`Flash-Next` Q4)** |
| **Turn-1 TTFT (Paired A/B)** | `8–25 s` (5–15 tool turns) | `1.5–4.0 s` | `0.8–2.0 s` | **`0.12 s` (`35B`, `54.4×`) / `0.24 s` (`Flash-Next`, `74.3×`)** |
| **Deep Implementation Access** | Slow LLM tool round-trip | Chunk boundary clipping | Non-verbatim (100:1 lossy) | **`< 0.5 ms` deterministic User + Tool-Step Vault paging** |
| **Live Disk Edit Invariance** | Manual re-read | Re-chunk & re-embed | Re-encode episode | **`99.87%` prior prefix hit (`0.16 s` TTFT, `0 s` rebuild)** |
| **Large-Volume (`179K` tok) Hit** | Stateless or slow re-prefill | Stateless re-prefill | Fixed bottleneck | **`99.96%` Warm-RAM hit (`0.45 s` TTFT, `395.9K tok/s`)** |

---

## 2. Two-Tier LSA Cortex + Vault Architecture

Qwegn partitions workspace knowledge into a **pinned Resident LSA Cortex** (Tier 1) and an **indexed Off-Context Source Vault** (Tier 2), unified by a causal sub-millisecond router and a tail-mounted live workspace delta.

```mermaid
flowchart LR
    subgraph Offline["1. Offline Indexing"]
        SCAN["Ignore-Aware Scanner<br/>(Declarative Ignore Cascade)"] --> ORDER["Universal Depth &<br/>Stability Ordering"]
        ORDER -->|"Bounded Map (10.4K tok) +<br/>Stable Files (Total 32.7K tok)"| CORTEX["Tier 1: Resident LSA Cortex<br/>.qwcache (264.6–464.2 MiB)"]
        ORDER -->|"Remaining Workspace Files<br/>(Full Text + Symbol Table)"| VAULT["Tier 2: Off-Context Vault<br/>Indexed Source Store"]
    end

    subgraph Runtime["2. Prefix-Invariant Online Inference"]
        CORTEX -->|"Zero-Copy mmap + Pinned GPU KV"| GPU["Pinned GPU Prefix<br/>(32.7K / 1M = 3.1% used)"]
        TURN["User Prompt or<br/>Agent Tool Call"] --> ROUTER["Bounded 4 KB Lexical &<br/>Compound-Symbol Router (<0.5 ms)"]
        VAULT --> ROUTER
        ROUTER -->|"Causal Turn Recall (≤8K tok)<br/>(Frozen for Historical Turns)"| HIST["Monotonic Multi-Turn History<br/>(99.85–99.96% Warm-RAM Hit)"]
        DIFF["Live Working-Tree Diff"] -->|"Active Turn Tail Only"| TAIL["Active Turn + Live Delta"]
        GPU --> HIST --> TAIL --> ATTN["Hybrid GDN + GQA + LSA Decode<br/>(149–164 tok/s · 0 GPU Allocs)"]
    end
```

### 2.1 Domain-Agnostic Discovery & Universal Structural-Temporal Ordering

To remain invariant across arbitrary repository layouts, programming languages, and structured datasets, file discovery relies strictly on intrinsic workspace properties rather than hardcoded directory names:

1. **Declarative Ignore Cascade:** Inclusion and exclusion honor the workspace's own `.gitignore`, `.git/info/exclude`, and `.qwgignore` rules alongside UTF-8 text validation.
2. **Implementation-First Depth & Stability Ordering:** Discovered files are ranked for Cortex residency by:
   $$\text{Order}(f) = \bigl(\mathbb{I}_{\text{test}}(f),\; \text{depth}(f),\; t_{\text{churn}}(f),\; \text{path}(f)\bigr)$$
   where $\mathbb{I}_{\text{test}}(f) \in \{0, 1\}$ orders primary implementation and documentation files ahead of conventional test suites, $\text{depth}(f) = |\{c \in \text{path}(f) : c = \text{'/'}\}|$ measures directory nesting depth from the root, and $t_{\text{churn}}(f)$ is the last-modification timestamp (most temporally stable files first). A per-file Cortex token cap (`20%` of the Cortex budget) prevents any single oversized document from monopolizing the resident prefix.

### 2.2 Tier 1: Pinned Resident LSA Cortex (`~32.7K` Tokens)

The Resident Cortex is a prefill-once GPU state snapshot (`QWMC` KV container + `QLSA` Ward cluster sidecar) comprising two bounded sections:

1. **Bounded Full-Workspace Structural & Concept Map (`<= 24,000` chars / `~10.4K` tokens):** Indexes 100% of discovered workspace files (`506` files when indexing with test suites, `294` non-test project files) with their relative paths, sizes, and extracted top-level structural anchors across:
   - **Programming & Kernel Languages (C/C++, Rust, Go, Python, JS/TS, Swift, Java, Kotlin, C#, Ruby, Zig, Shell, Metal/CUDA):** Top-level types, traits, interfaces, modules, functions, and GPU kernels.
   - **Data Schemas, Queries & IDL Specifications (SQL, Protobuf, GraphQL, HCL, JSON, YAML, TOML, INI, CSV/TSV):** DDL entities, RPC services, configuration sections, and tabular column headers.
   - **Documentation & Scientific Corpora (Markdown, AsciiDoc, reStructuredText, LaTeX):** Hierarchical section headings.
2. **Shallow & Temporally Stable Verbatim Files (`~22.3K` tokens):** Following the bounded concept map, complete files are packed in $\text{Order}(f)$ sequence with 512-token LSA Ward superblock alignment until the `32,768`-token Cortex cap is reached.

### 2.3 Tier 2: Off-Context Source Vault & Causal Paging (`< 0.5 ms`)

All files outside the verbatim Cortex reside in the Off-Context Source Vault with pre-computed symbol tables. Before encoding a turn, a **bounded-window lexical and compound-identifier router** scans at most `4,096` UTF-8 bytes (`2,048`-byte prefix + `2,048`-byte suffix) of the active query in `< 0.5 ms` on CPU—ensuring $\mathcal{O}(1)$ routing latency even when `130K+`-token log payloads are submitted:

$$\text{Score}(f, q) = w_{\text{path}} \cdot \mathbb{I}[\text{path}(f) \in q] + w_{\text{stem}} \cdot \mathbb{I}[\text{stem}(f) \in q] + \sum_{s \in \text{symbols}(f) \cap \text{id}(q)} w_{\text{sym}}(s)$$

- **Path & Stem Precision:** Exact relative path matches ($w_{\text{path}} = 100$) or file stem matches ($w_{\text{stem}} = 75$) immediately select the target file.
- **Compound-Identifier Filtering:** Single-symbol matches ($w_{\text{sym}} = 30\text{–}45$) require a compound identifier (`camelCase`, `PascalCase`, or `snake_case` of length $\ge 5$) or multiple co-occurring symbols, preventing false-positive recalls on common English words (`build`, `test`, `lint`, `init`).
- **Dual-Surface Causal Triggering (User Queries + Autonomous Tool Loops):** The router operates on both **user messages** and **autonomous agent tool-call steps** (`assistant -> tool` transitions). When an agent invokes a search or shell inspection tool referencing a file stem or symbol, the engine automatically pages matching Vault files (`<= 8,192` tokens) into the tool response while excluding files the agent has already read or modified directly.

### 2.4 Causal Memory Turn Composer, `DFlash-2` `validStart` Decoupling & Tail Delta

To guarantee prefix invariance across multi-turn conversations, live edits, and speculative drafters:

1. **Historical Vault Snapshot Freezing & Surgical Vault v2 Gating:** Once a Vault v2 span (`span_index.qidx` BM25 + `symbol_graph.json` 1-hop AST, gated on explicit code/path intent with Cortex-file exclusion and bounded to `<= 96` lines, `<= 896` tokens/span, `<= 2,560` tokens total) is paged into turn $t$, its rendered text is memoized by turn signature in `QWMemoryVault+TurnRecall.swift`. Historical turns $0 \dots t + k - 1$ emit byte-identical token sequences even after disk edits.
2. **Monotonic Tool-Turn Retention & Mount Hygiene:** Vault blocks attached to completed `tool` turns stay stationary as new turns append; `mountMemoryPack` enforces the pack's `kvMode` and `lsaConfig` (`preMountLSAConfig` restored on unmount), pins `QLSADLT1` bases uniformly on `QWEngineDriver` and `QWInkling2Runtime`, and clears turn-recall caches cleanly on mount switch.
3. **Drafter-Less `.qwcache` × `DFlash-2` Decoupling (`validStart`):** Drafter-less `.qwcache` packs mount directly onto `DFlash-2`-enabled runtimes with `QWDFlashSessionSlot.validStart = N_cortex` (persisted in `QWDFlashPrefixState.reserved`), restricting all 4 DFlash Metal attention kernels (`qwdflash.metal`, `qwdflash_d256.metal`, `qwdflash_attn_split.metal`, `qwdflash_mla.metal`) to `[validStart ..< cacheOffset]`. Combined with `prefixPolicyKey` pinning, cross-MTP `trunkHidden` tolerance (`QWEngineSharedPrefix`), and `FNPrefixCache` `candidateMTPFlags = [false, true]` restore, Turn 1 hits `100%` of mounted Cortex tokens on `Qwen3.6` (`MTP d=1`), `Qwen4-35B-QAT` (`DFlash-2 d=7`), and `Inkling-2-Mini` (`DFlash-2 d=7`).
4. **Tail-Only Workspace Delta & Elastic Budget Guard:** Live working-tree modifications detected via timestamp and SHA-256 comparison against the manifest (`< 4 ms`) attach exclusively to the **active turn tail** (`<|memory_delta|>`), keeping 100% of the pinned Cortex and prior dialogue cached in GPU memory.

### 2.5 Hybrid GDN + GQA + LSA State Restoration

For a hybrid model with $L_{\text{attn}}$ full-attention layers (GQA with LSA index dimension $d_{\text{idx}} = 64$, Ward cluster size $C = 512$, top-$K = 2048$; [arXiv:2610.42147]) and $L_{\text{rec}}$ linear recurrent layers (Gated DeltaNet with recurrent state $\mathbf{S}_\ell \in \mathbb{R}^{H \times d_k \times d_v}$ and short-convolution state $\mathbf{C}_\ell$), offline indexing serializes the quantized Q4 KV tensors $\{(\hat{\mathbf{K}}_\ell, \hat{\mathbf{V}}_\ell)\}_{\ell \in L_{\text{attn}}}$, terminal recurrent states $\{\mathbf{S}_\ell(N_c), \mathbf{C}_\ell(N_c)\}_{\ell \in L_{\text{rec}}}$, and LSA Ward centroids $\{\mathbf{M}_\ell \in \mathbb{R}^{\lceil N_c / C \rceil \times d_{\text{idx}}}\}$ for the $N_c$-token Cortex prefix. Online inference restores positions $1 \dots N_c$ in-place and computes forward passes solely over the $N_s$-token uncached suffix:

$$\text{Speedup}_{\text{prefill}} \approx \frac{T_{\text{prefill}}(N_c + N_s)}{T_{\text{restore}}(N_c) + T_{\text{prefill}}(N_s)}$$

When $N_c = 32{,}742$ and $N_s = 48$, GPU forward-pass compute drops by $683\times$, yielding a **`54.4×` TTFT speedup on `Qwen3.6-35B-A3B`** and **`74.3×` TTFT speedup on `Qwen3.8-Flash-Next`**.

### 2.6 Capacity-Balanced `e-means` Macro-Clustering & Spherical Quantization ([arXiv:2611.09501])

While `Ward-512` clustering ($64$ buckets per $512$-token superblock $\Rightarrow 131{,}072$ centroids at $1\text{M}$ tokens) takes only `0.062 ms` on narrow $d_{\text{idx}} = 64$, 2-KV-head GQA layers (`Qwen3.6-35B-A3B`), Stage-1 index scoring becomes memory-bandwidth-bound on wider indexers such as `Qwen3.8-Flash-Next` ($d_{\text{idx}} = 128$, 16 QSA index heads $\Rightarrow 262{,}144$ pooled 4-token blocks at $1\text{M}$), `GLM-5.3-Flash` (64 128D NoPE MLA index heads), and `Qwen3.8-27B` prefill (16 24Q GQA layers).

Qwegn addresses both index-scoring bandwidth and 128 GB unified-memory capacity through **capacity-balanced spherical `e-means`** ([arXiv:2611.09501]):

1. **Coarse `4,096`-Token Macro-Clusters (`QWCoarsePoolIndex`, `--lsa-cluster-block 4096`, `QW_MLA_EMEANS=1`):** Every completed $C_{\text{macro}} = 4{,}096$-token window ($1{,}024$ 4-token pool blocks) is partitioned on-GPU into $M = 64$ capacity-balanced spherical clusters with uniform occupancy ($\approx 16$ pool blocks / $64$ tokens per cluster), yielding only **$16{,}384$ macro-centroids at $1\text{M}$ tokens** (**$8\times$ fewer than `Ward-512`** and **$16\times$ fewer than $262{,}144$ raw 4-token blocks**).
2. **Deterministic Single-TG Collection & Exact Overflow Fallback:** Stage 1 scores the $16{,}384$ macro-centroids and deterministically gathers candidate pool indices via single-threadgroup `qwg_emeans_collect` (breaking equal-score ties by ascending cluster ID) into a bounded candidate buffer ($\le 14{,}336$ pool blocks) before fine Top-$K$ scoring. If `candState.overflow` triggers, the kernel falls back on-device without CPU sync to exact flat Top-$K$; below $41\text{K}$ tokens (`probeClusters == 0`), Stage 1 is bypassed completely for zero short-context overhead.
3. **Spherical Weight & PLE Compression (`SHVQ` & `VQ2_G32`):** The same balanced spherical `e-means` codebooks compress `GLM-5.3-Flash` (`321B` MoE) from `134.37 GiB` (`3.59 bpp`) to **`100.63 GiB` (`2.69 bpp`, 100% resident in 128 GB UMA)** and `Qwen3.8-Flash-Next` 4-gram PLE tables from `50.86 GiB` to **`27.13 GiB` (`QNGRAM v3 VQ2_G32`, `-46.7%`)**, enabling `1M`-token `q4` KV residency on a single 128 GB Mac.

---

## 3. Empirical Evaluation

All benchmarks were executed on an idle **Apple M5 Max (`Mac17,6`, 40-core Apple10 NAX GPU, 128 GB Unified Memory)** using fresh release builds (`Qwegn v0.53.0` for §3.1 and §3.6; retained `v0.17.1` baselines for §3.2–§3.5) with quiet-GPU admission (`0% / 0%` baseline utilization), paired interleaved A/B rounds where applicable, and greedy (`temp=0`) decoding.

![Empirical Evaluation Summary](../assets/qwegn_memory_pack_experiments.svg)

### 3.1 Matched `v0.53.0` 3-Pack Memory Pack, Vault v2 & `DFlash-2` Sweep (`1,055`-File Repo)

Evaluated on an idle Apple M5 Max (`Mac17,6`, 128 GB UMA, `Qwegn v0.53.0`, `kv=q4`, `--lsa-mode auto`, `--temperature 0`, `0` server errors, `0` CLI steady GPU allocs) against an isolated `1,055`-file snapshot of this repository (`16–18` Cortex files + `1,037–1,039` Vault v2 files):

| Model Pack | `.qwcache` (`Build`) | Cold vs Warm HTTP TTFT (`CLI --repo`) | Vault v1 → v2 Delta Tokens & TTFT | Live `<memory_delta>` TTFT (`Recall`) | Mounted `.qwcache` + Spec (`T1 → T2`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.6-35B-A3B-QWP_4`** | `266.2 MiB` (`15.4 s`) · `32,792` tok | `4.78 s →` **`0.58 s` (`8.3×`)** · CLI `0.53 s` (`124.6 tok/s`) | `8,511 →` **`2,645` (`-68.9%`)** · `1.71 →` **`0.57 s` (`2.97×`)** | **`2.25 s`** (`100%` hit) | **MTP `d=1`:** **`172.1` / `166.4 tok/s`** (`88%` / `84%`) |
| **`Qwen4-35B-A3B-QAT-QWP_4`** | `361.7 MiB` (`14.7 s`) · `32,805` tok | `5.97 s →` **`0.68 s` (`8.8×`)** · CLI `0.72 s` (`109.1 tok/s`) | `8,522 →` **`2,656` (`-68.8%`)** · `2.16 →` **`0.77 s` (`2.81×`)** | **`2.09 s`** (`100%` hit, `35.6K` T1) | **`DFlash-2 d=7`:** `134.9` (`40.7%`) → **`172.9 tok/s` (`60.1%`)** |
| **`Inkling-2-Mini-QWP-Mixed-Fast`** | `432.8 MiB` (`23.3 s`) · `32,769` tok | `11.85 s →` **`1.18 s` (`10.0×`)** · CLI `1.17 s` (`55.6 tok/s`) | `9,617 →` **`2,842` (`-70.4%`)** · `3.47 →` **`1.24 s` (`2.79×`)** | **`3.35 s`** (`100%` hit, `36.0K` T1) | **`DFlash-2 d=7`:** **`60.3`** (`49.4%`) → `59.6 tok/s` (`53.3%`) |

![Paired A/B TTFT Across 3 Flagship Packs](../assets/qwegn_memory_pack_ttft_ab_chart.svg)

---

### 3.2 Pure-Cortex `+48`-Token Paired Interleaved A/B Baseline (`32,790` Tokens, `294`-File Repo)

To isolate pure `.qwcache` restore overhead without multi-turn Vault suffixes, we also retain the original paired interleaved A/B baseline (`A1 → B1 → A2 → B2`, `32,742` Cortex + `48` query tokens, `64` generated tokens, bit-exact `sha256` output parity across all rounds):

| Model | Condition & Interleaved Rounds (`A1, A2` vs `B1, B2`) | Prefix Cache Hit | Prefill Time (min) | TTFT (min) | **TTFT Speedup** | Effective Prefill `tok/s` | **Prefill Speedup** | Decode `tok/s` | Steady GPU Allocs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.6-35B-A3B`** | **A: Cold Prefill** (`6.55 s`, `6.53 s`) | `0 / 32,790` (`0%`) | `6.53 s` | `6.53 s` | `1.0×` | `5,020.4` | `1.0×` | `148.7` | `0` |
| **`Qwen3.6-35B-A3B`** | **B: Mounted `.qwcache`** (`0.12 s`, `0.12 s`) | **`32,742 / 32,790` (`99.85%`)** | **`0.11 s`** | **`0.12 s`** | **`54.4×` faster** | **`290,645.4`** | **`57.9×` higher** | **`148.9`** | **`0`** |
| **`Qwen3.8-Flash-Next`** | **A: Cold Prefill** (`17.84 s`, `19.83 s`) | `0 / 32,790` (`0%`) | `17.84 s` | `17.84 s` | `1.0×` | `1,838.1` | `1.0×` | `75.2` | `0` |
| **`Qwen3.8-Flash-Next`** | **B: Mounted `.qwcache`** (`0.24 s`, `0.24 s`) | **`32,742 / 32,790` (`99.85%`)** | **`0.24 s`** | **`0.24 s`** | **`74.3×` faster** | **`138,390.6`** | **`75.3×` higher** | **`77.8`** | **`0`** |

Both models produced **bit-exact (`sha256`-identical) output token streams** between Condition A and Condition B across all rounds.

---

### 3.3 Experiment 2 — Cross-Tier Architectural & Verbatim Source Recall

We evaluated four domain-specific queries spanning **3 Resident Cortex invariants** (coding style limits, unified memory budget, and default LSA hyperparameters) and **1 Off-Context Vault module** (requiring exact type and method signatures from an implementation file stored outside the Cortex):

| Model & Condition | Cached / Prompt Tokens | Vault Paging | Cortex Facts (3/3) | Vault Implementation Signatures (1/1) | Total Recall | TTFT | Decode `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.6-35B-A3B` — Cold (No Memory)** | `0 / 137` | None | `0 / 3` | `0 / 1` | **`0 / 4` (0%)** | `0.21 s` | `169.3` |
| **`Qwen3.6-35B-A3B` — Mounted Two-Tier** | **`32,742 / 35,153`** | **`1` file (`2,274` tok, `<0.5 ms`)** | **`3 / 3` (Exact)** | **`1 / 1` (Exact)** | **`4 / 4` (100%)** | **`0.47 s`** | **`158.5`** |
| **`Qwen3.8-Flash-Next` — Cold (No Memory)** | `0 / 137` | None | `0 / 3` | `0 / 1` | **`0 / 4` (0%)** | `0.36 s` | `84.8` |
| **`Qwen3.8-Flash-Next` — Mounted Two-Tier** | **`32,742 / 35,153`** | **`1` file (`2,274` tok, `<0.5 ms`)** | **`3 / 3` (Exact)** | **`1 / 1` (Exact)** | **`4 / 4` (100%)** | **`1.30 s`** | **`78.1`** |

---

### 3.4 Experiment 3 — Interactive Multi-Turn REPL & Live Workspace Edits

Across interactive multi-turn CLI/REPL sessions on both models, conversation history and on-demand Vault recalls append monotonically above the pinned Cortex in Warm RAM (`0.0 MB` Cold SSD spill):

| Model & Interactive Scenario | Prefix Cache Hit (`warm_ram`) | TTFT | Effective Prefill `tok/s` | Decode `tok/s` | Steady GPU Allocs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.6-35B-A3B` — Turn 1 (Vault Module Recall)** | `32,742 / 35,050` (`93.41%`) | `0.46 s` | `78,532.7` | `155.6` (`97.3%` MTP) | `0` |
| **`Qwen3.6-35B-A3B` — Turn 2 (Follow-Up Synthesis)** | **`35,046 / 35,224` (`99.49%`)** | **`0.12 s`** | **`310,836.6`** | **`155.9` (`96.8%` MTP)** | `0` |
| **`Qwen3.6-35B-A3B` — Live Working-Tree Edit (`+1,464` tok delta)** | **`32,742 / 34,206` (`95.72%`)** | **`0.40 s`** | **`86,715.4`** | `144.4` | `0` |
| **`Qwen3.8-Flash-Next` — Turn 1 (Cortex + Initial Delta)** | `32,711 / 48,220` (`67.84%`) | `6.10 s` | `7,900.3` | `80.7` | `0` |
| **`Qwen3.8-Flash-Next` — Turn 2 (Off-Context Vault Recall)** | **`48,220 / 55,714` (`100%` of T1)** | `3.28 s` | `16,996.1` | `67.6` | `0` |
| **`Qwen3.8-Flash-Next` — Turn 3 (Multi-Turn Synthesis)** | **`55,714 / 55,800` (`99.85%`)** | **`0.17 s`** | **`331,968.8`** | `76.9` | `0` |

---

### 3.5 Experiment 4 — 6-Turn Agentic Tool-Loop, Post-Edit Invariance & `179.2K` Large-Volume Stress

To validate server behavior under realistic autonomous coding workloads and extreme prompt volumes, we executed a 6-turn continuous session on `Qwen3.8-Flash-Next-QWP-Mixed` (`kv=q4`) exercising **Zero-Config Workspace Auto-Discovery**, **User Vault Paging**, **Autonomous Tool-Step (`assistant -> tool`) Vault Paging**, **Live Mid-Session File Modification on Disk**, **Large-Volume (`+130,191` new token) Chunked Prefill**, and **Post-Large-Volume (`179,173` token) Warm-RAM Prefix Reuse**:

| Turn | Workload & Validation Gate | Prompt Tokens | Warm-RAM Hit Tokens | Uncached Suffix | Hit Ratio | TTFT | Effective Prefill (`tok/s`) | Raw Suffix Compute (`tok/s`) | Decode (`tok/s`) | Warm RAM Store |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Turn 1** | Auto-Mount Cortex + Architectural Query | `32,770` | `32,711` | `59` | **`99.82%`** | **`276.9 ms`** | `118,346.0` | `213.1` | `72.7` | `1,393.6 MB` |
| **Turn 2** | User Turn Off-Context Vault Paging | `40,257` | `32,770` (`100%` of T1) | `7,487` | **`81.40%`** | `2,800.5 ms` | `14,374.9` | `2,673.5` | `75.8` | `1,474.1 MB` |
| **Turn 3** | Autonomous Tool-Step (`assistant -> tool`) Paging | `48,842` | `40,257` (`100%` of T2) | `8,585` | **`82.42%`** | `3,620.6 ms` | `13,490.0` | `2,371.2` | `114.3` | `1,646.4 MB` |
| **Turn 4** | **Post-Edit Live Disk Invariance Gate** | `48,908` | **`48,842` (`100%` of T3)** | **`66`** | **`99.87%`** | **`159.3 ms`** | **`307,018.2`** | `414.3` | **`149.2`** | `1,739.2 MB` |
| **Turn 5** | **Large-Volume Stress (`+130,191` New Tokens)** | **`179,099`** | **`48,908` (`100%` of T4)** | `130,191` | **`27.31%`** | `63,787.4 ms` | `2,807.7` | **`2,041.0`** | `71.8` | `3,135.4 MB` |
| **Turn 6** | **Post-Large-Volume `179.2K` Warm-RAM Hit** | **`179,173`** | **`179,099` (`100%` of T5)** | **`74`** | **`99.96%`** | **`452.6 ms`** | **`395,874.9`** | `163.5` | `59.7` | `4,531.8 MB` |

#### Key Findings
- **Zero Mid-Prefix Invalidation on Disk Edits (Turn 4):** Modifying a tracked workspace file on disk mid-conversation preserved **`48,842 / 48,908` tokens (`99.87%`)** in `warm_ram`, completing Turn 4 prefill in **`159.3 ms` (`307,018.2 tok/s`)** at **`149.2 tok/s` decode**.
- **Linear GPU Chunked Prefill Scaling on `+130.2K` Tokens (Turn 5):** Submitting `130,191` new tokens in a single turn preserved 100% of the `48,908`-token conversation prefix and sustained **`2,041.0 tok/s` raw GPU chunked prefill** up to `179,099` tokens.
- **Sub-500ms Follow-Up Turn at `179,173` Tokens (Turn 6):** The subsequent turn matched **`179,099 / 179,173` tokens (`99.96%`)** in `warm_ram` and prefilled only the `74`-token delta in **`452.6 ms` (`395,874.9 tok/s` effective prefill, `0.76 s` total end-to-end turn time)**.

---

### 3.6 Experiment 5 — Long-Context Scaling (`64K → 1M` Tokens) Across All 4 Attention Paradigms

To characterize raw prefill throughput, decode throughput, unified-memory footprint, and multi-needle retrieval fidelity beyond resident `.qwcache` hits, we executed **`69` quiet-GPU (`0% / 0%` idle admission, `0` steady-state GPU allocations)** runs from `64K` to `1M` tokens across all six `v0.53.0` flagship architectures (`--kv-mode q4 --temperature 0 --no-profile --no-load-vision`, matched serial `--mtp-drafts 0` plus explicit `MTP d=1` on `GigaChat4` and `DSpark d=3` on `Inkling-2`, 3 hidden passkeys at `10%`, `50%`, and `90%` depth):

![Qwegn 64K to 1M Long-Context Scaling Overview](../assets/qwegn_lsa_emeans_overview.svg)

| Model Pack | Context (`tok`) | Without LSA (Prefill / Decode) | `Ward-512` / `MH-Q4` (Prefill / Decode · TTFT) | **`e-means-4096` / Spec (Prefill / Decode · TTFT)** | Memory (`RSS` / `UMA`) | 3-Needle Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.6-35B-A3B-QWP_4`** | `524K` (`482.2K`) | `290.6 / 36.46 tok/s` | **`6,035.1 / 124.22 tok/s`** (`79.9 s`) | `5,809.4 / 110.12 tok/s` (`83.0 s`) | `24.72 GiB` | **`3/3` (100%)** |
| *(GQA 2-KV, `d=0`)* | **`1M` (`968.2K`)** | — | **`6,033.3 / 120.87 tok/s`** (`160.5 s`) | `5,772.8 / 105.19 tok/s` (`167.7 s`) | **`28.02 / 27.83 GiB`** | **`3/3` (100%)** |
| **`Qwen3.8-27B-QWP_4`** | `262K` (`240.3K`) | `354.9 / 18.72 tok/s` | **`880.1 / 29.47 tok/s`** (`273.0 s`) | `871.8 / 28.45 tok/s` (`275.6 s`) | `22.08 GiB` | **`3/3` (100%)** |
| *(64L Dense Hybrid, `d=0`)* | **`1M` (`968.2K`)** | — | **`877.4 / 29.01 tok/s`** (`1,103.5 s`) | `864.5 / 26.79 tok/s` (`1,120.0 s`) | **`36.02 / 35.79 GiB`** | **`3/3` (100%)** |
| **`Qwen4-35B-A3B-QAT-QWP_4`** | `262K` (`240.3K`) | `3,028.8 / 61.44 tok/s` | — | **`3,416.0 / 101.64 tok/s`** (`70.4 s`) | `39.52 GiB` UMA | **`3/3` (100%)** |
| *(QSA + GPU `VQ2` PLE, `d=0`)* | **`1M` (`968.2K`)** | `2,010.5 / 49.79 tok/s` | — | **`3,190.3 / 88.81 tok/s`** (`303.5 s`) | **`47.21 GiB`** (`19.1` dyn) | **`3/3` (100%)** |
| **`Qwen3.8-Flash-Next-QWP-Mixed`** | `524K` (`482.2K`†) | `1,942.6 / 41.84 tok/s` | — | **`2,116.5 / 51.33 tok/s`** (`227.8 s`) | `79.16 GiB` arena† | **`3/3` (100%)** |
| *(QSA + NVMe `VQ2` PLE, `d=0`)* | **`1M` (`968.2K`†)** | `1,527.7 / 31.69 tok/s` | — | **`2,005.9 / 49.20 tok/s`** (`482.7 s`) | **`84.97 GiB`**† (`22.5` dyn) | **`3/3` (100%)** |
| **`GigaChat4-37B-A4B-QWP_4`** | `160K` (`159.5K`) | `883.3 / 52.78 tok/s` | **`2,275.9`** `/ 84.62` *(`e-means d=0`)* | `2,113.1 /` **`92.88`** *(`MTP d=1`)* | `22.55 GiB` | **`3/3` (100%)** |
| *(MLA-DSA + NextN MTP)* | `262K` (`256.9K`) | `594.3 / 40.86 tok/s` | **`1,316.3`** `/ 81.32` *(`e-means d=0`)* | `1,228.6 /` **`85.89`** *(`MTP d=1`)* | `23.09 GiB` | **`3/3` (100%)** |
| **`Inkling-2-Mini-QWP-Mixed-Fast`** | `262K` (`256.8K`) | `1,395.1 / 23.99 tok/s` | **`2,567.3`** `/ 52.82` *(`Q4 MH d=0`)* | `2,504.7 /` **`55.17`** *(`DSpark d=3`)* | `15.78 / 18.11 GiB` | **`3/3` (100%)** |
| *(Looped Sink-Rel `fastT4`)* | **`1M` (`1,034.9K`)** | — | **`2,298.0 / 40.87 tok/s`** (`450.4 s`) | — | **`21.79 GiB`** | **`3/3` (100%)** |

*†At `524K` and `1M` on `Qwen3.8-Flash-Next`, `--stream-ngrams` streams `VQ2_G32` PLE from NVMe (`-27.30 GiB` GPU RAM saved; `84.97 GiB` arena / `22.49 GiB` non-mmap dynamic RSS at `1M`). Full rung-by-rung tables (`64K–1M`) are in [docs/lsa.md](lsa.md).*

![Qwen3.6-35B-A3B 64K-1M Scaling](../assets/qwegn_lsa_scaling_qwen36_35b_a3b.svg)

![Qwen4-35B-A3B-QAT 64K-1M Scaling](../assets/qwegn_lsa_scaling_qwen4_35b_a3b.svg)

![Qwen3.8-Flash-Next 64K-1M Scaling](../assets/qwegn_lsa_scaling_flash_next.svg)

![Qwen3.8-27B 64K-1M Scaling](../assets/qwegn_lsa_scaling_qwen38_27b.svg)

![GigaChat4-37B-A4B 64K-524K Scaling](../assets/qwegn_lsa_scaling_gigachat4_37b_a4b.svg)

![Inkling-2-Mini 64K-1M Scaling](../assets/qwegn_lsa_scaling_inkling2_mini.svg)

#### Key Findings from `64K → 1M` Scaling
- **100% (`69/69`, `3/3`) Multi-Needle Fidelity Across All 4 Attention Paradigms:** Every GQA (`Ward-512` & `e-means-4096`), QSA (`Flat` & `e-means-4096`), MLA-DSA (`Flat`, `e-means`, `MTP d=1`), and Looped Sink-Rel (`Full-Slice Q4 MH Direct + fastT4`, `d=0` & `DSpark d=3`) run recovered **`3/3` (`100%`)** exact passkeys with `0` steady-state GPU allocations.
- **Flat `6,033 tok/s` Prefill to `1M` on `Qwen3.6-35B-A3B` & `+58.7% / +78.4%` QSA Gains on `Qwen4-35B-QAT`:** `Ward-512` holds `6,033.3 / 120.87 tok/s` at `1M` on `Qwen3.6-35B-A3B` (`2.67 min` TTFT, `20.8×` prefill / `3.41×` decode over dense at `524K`) and `877.4 / 29.01 tok/s` flat across `64K–1M` on 64L dense `Qwen3.8-27B`. On high-bandwidth QSA indexers, `e-means-4096` wins from `262K` to `1M`, lifting `Qwen4-35B-QAT` by **`+58.7%` prefill (`-3.0m` TTFT) / `+78.4%` decode (`88.81 tok/s`)** and `Qwen3.8-Flash-Next` by **`+31.3%` prefill / `+55.3%` decode (`49.20 tok/s`)**.
- **MLA-DSA Trunk-to-MTP Inheritance & `Sink-Rel` `fastT4`:** On `GigaChat4-37B-A4B`, `QW_MLA_EMEANS=1` + NextN MTP `d=1` block inheritance reaches **`92.88 tok/s` at `160K` (`+9.8%` over `d=0`) and `85.89 tok/s` at `262K` (`+110.2%` over flat)**, while `Inkling-2-Mini` `fastT4` (`-89%` stack spill) reaches **`2,298.0 / 40.87 tok/s` at `1M`** (`21.79 GiB`).

---

## 4. References

Only papers directly implemented in the Qwegn Engine runtime or evaluated as an architectural baseline in this document are listed below, together with the sections in which they are referenced:

| Citation ID | Paper Title & Authors | Role in Qwegn Engine / Whitepaper | Referenced in Sections |
| :--- | :--- | :--- | :--- |
| **[arXiv:2610.42147]** | *Latent Sparse Attention: Training-Free 1M-Token Context Scaling via Hierarchical Ward Clustering and Low-Rank Index Projections* (2026) | Core **LSA Sidecar (`QLSA`)** algorithm implemented in Qwegn's GPU attention subsystem ($d_{\text{idx}}=64$, $C=512$ Ward clusters, 4-stage GPU Radix top-$K=2048$ selection) used to index and attend over `.qwcache` memory packs and `1M` contexts. | **Abstract**, **§2.2**, **§2.5**, **§3.1**, **§3.3**, **§3.6** |
| **[arXiv:2611.09501]** | *e-means: Capacity-Balanced Spherical Clustering and Vector Quantization for Long-Context Attention and MoE Compression* (2026) | Core **Coarse Pool Macro-Clustering (`QWCoarsePoolIndex`, $C_{\text{macro}}=4096$)**, **`SHVQ{2,3,4}`** spherical Hadamard weight codebooks (`100.6 GiB` `321B` UMA residency), and **`QNGRAM v3 VQ2_G32`** 2-bit PLE compression (`27.1 GiB`). | **Abstract**, **§2.6**, **§3.6** |
| **[arXiv:2610.26693]** | *Variational Multi-Token Prediction for Lossless Speculative Decoding in Hybrid Language Models* (2026) | Core **Variational MTP** multi-token speculative verification cascade driving Qwegn's `149–164 tok/s` decode throughput over pinned `.qwcache` prefixes. | **§3.4**, **§3.5** |
| **[arXiv:2610.34440]** | *Expert-Byte Adaptive Speculative Depth for Mixture-of-Experts Language Models* (2026) | Adaptive speculative draft depth controller used during multi-turn `.qwcache` decoding on `Qwen3.6-35B-A3B` and `Qwen3.8-Flash-Next`. | **§3.2**, **§3.4** |
| **[arXiv:2602.16052]** | *MoE-Spec: Expert-Deduplicated Verification for Speculative Decoding in Sparse Mixture-of-Experts* (2026) | Expert-deduplicated GPU verification path preserving `149–164 tok/s` decode speed when verifying MTP draft tokens against the pinned `.qwcache` Cortex. | **§3.2**, **§3.4**, **§3.5** |
| **[arXiv:2610.21375]** | *Memorilla: Externalized Episodic Memory Adapters for Long-Horizon Language Agents* (2026) | External learned soft-token memory baseline compared against Qwegn's training-free Two-Tier LSA Cortex + Off-Context Source Vault. | **Abstract**, **§1** |
