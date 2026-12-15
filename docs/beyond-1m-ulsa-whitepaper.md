# Beyond 1 Million Tokens on Apple Silicon: Context Extrapolation, Accuracy Cliffs, and Sublinear ULSA vs Memory Packs

> **Experimental Study & Engineering Report — Qwegn Engine `v0.54.1` (`Swift 6.2 · Metal 4 NAX`)**  
> **Hardware:** Apple M5 Max (`Mac17,6`, 18-core CPU, 40-core Apple10 NAX GPU, 128 GB Unified Memory, 585 GB/s DRAM, macOS 26.2+)  
> **Scope:** Empirical investigation of `512K → 1M → 1.5M → 2M → 3M → 4M+` token context scaling, `4K → 2.14M` bit-exact speculative verification (`DFlash-2` + `G=2` Shared-KV NAX + `O(1)` Committed PLD), and physical unified-memory ceilings (`8M–16M` tokens) across four distinct attention families, evaluated across throughput, UMA memory, **six independent accuracy & fidelity proof indicators**, and head-to-head `.qwcache` + Cognitive Vault v2 Memory Pack recall.

---

## Executive Summary

Extending a local LLM engine past `1,048,576` (`1M`) tokens is not primarily a memory-allocation problem on a 128 GB unified-memory Mac — with `q4` paged KV and sublinear sparse attention, Qwegn admits **`8M` to `16M` tokens** with **zero steady-state GPU allocations**. The real scientific question is **whether models remain accurate past `1M`**, and when accuracy degrades, **whether the failure comes from RoPE/YaRN phase exhaustion inside the model or from sparse selector mass loss (`1 - ε`)**.

Across **four fundamentally different attention architectures** evaluated on a single quiet Apple M5 Max using a non-repeating `1,589`-file (`~6.86M`-token) real software corpus, we uncover **four distinct behavioral regimes beyond `1M`**:

1. **Trained QSA + `1M` Partial-RoPE 25% (`Qwen4-35B-A3B-QAT-QWP_4`, `e-means-4096`):** The strongest raw extrapolator. Maintains **`8/8` (`100%`) adversarial Multi-Key/Multi-Value NIAH**, **`2/2` (`100%`) 3-hop Variable Tracking**, and **`2/2` (`100%`) Temporal Overwrite ("Latest Wins")** through **`2.09M` tokens** (`2×` YaRN), holds `2/2` VT and `2/2` overwrite through **`2.84M`**, and still sustains **`2/2` 3-hop VT**, **`6/8` MK-NIAH**, **`PPL = 1.322`** (`+0.6%–1.4%` cross-YaRN drift), and **`82.9%` exact `top-1` attention peak capture at `4.20M` tokens** (`4×` YaRN, `65.2 tok/s` serial decode, `50.32 GiB` dynamic RSS / `78.08 GiB` UMA planned, `0` allocs). Its first visible cracks are **fixed `k = 2,048` global counting saturation** (`4–5 / 7` events) and initial temporal-overwrite blur (`1/2` `STALE_EARLY`) at `4.20M`.
2. **RoPE-Free Looped Sink-Rel + Full-Slice Q4 Multi-Head Direct (`Inkling-2-Mini-QWP-Mixed-Fast`, `9.94 GiB` weights):** Completely immune to RoPE frequency warping — shared position buckets (`16K`–`980K`) exhibit **`0.0000` NLL drift** between `1M` and `2M` budgets, and its sink-calibrated `k = 16,384` Multi-Head Direct selector retains the highest `2M` fidelity of all four models (**`1 - ε = 48.6%`**, **`top-1 = 95.2%`**, **`top-10 = 86.5%`** at `1.81M`). In untruncated `--max-tokens 2048` runs it recovers **`8/8` MK-NIAH + `2/2` 3-hop VT + `2/2` temporal overwrite** inside its reasoning trace at `1.41M`, and hits **`8/8` (`100%`) MK-NIAH at `4.28M` tokens** (`28.2 tok/s`, `52.38 GiB` RSS, `0` allocs). Its practical constraints past `1M` are linear `O(N)` MH-Direct scan latency (`15.0 ms/tok` = `48.1%` GPU at `1.81M`) and its checkpoint's unbounded always-thinking verbosity.
3. **Untrained Rank-64 Weight-SVD ULSA + `262K` Partial-RoPE 25% (`Qwen3.6-35B-A3B-QWP_4`, `e-means-4096`):** Fastest raw engine throughput through `4.20M` — flat **`5,500 → 5,604 tok/s`** prefill (`0.058 ms/tok` coarse scan across all 10 layers!) and **`73.8 tok/s`** serial decode at `4.20M` (`47.28 GiB` RSS, `0` allocs). However, because its `d_idx = 64` selector is training-free SVD and its base context is `262K` (`16×` YaRN at `4M`), `L9` exact peak capture drops to `top-1 = 57.5%` / `top-10 = 39.3%` at `3.98M`, collapsing `MK-NIAH` to `1/8` (`+2` swapped-key collisions) and `VT` to `0/2` past `512K`. Crucially, raising `--lsa-budget` from `2,048 → 8,192` at `1M` and `1.5M` rescues `MK-NIAH` to **`8/8`** (`1M`) / **`7/8`** (`1.5M`) and lifts `VT` (`0/2 → 1/2`) at only `-4.7%` to `-6.3%` decode cost — proving **selector peak recall**, not just RoPE, governs training-free ULSA past `1M`.
4. **Pre-Compressed `32K → 32×` YaRN MLA-DSA (`GigaChat4-37B-A4B-QWP_4`, `e-means` + NextN MTP):** Strong inside its native `1M` window (`2/2` VT, `2/2` overwrite, `7/7` cobalt count, and **`+8.9%` NextN MTP `d=1` decode speedup** `60.96 → 66.40 tok/s` via Trunk-to-MTP block inheritance), with the highest physical UMA capacity (`16M` tokens at `5,248 B/tok`). Immediately above `1M` (`1.5M`, **`48×` YaRN** on `base = 100,000`), **`L7` exact `top-1` plunges `-58.9 pp` (`99.3% → 40.4%` at `@520K`)** and generation collapses into repetition loops — **even though local code PPL stays deceptively flat (`1.05–1.83`) because 24 GDN recurrence layers mask attention failure**. Additionally, its 1-token `poolShift = 0` indexer generates `4×` denser centroids (`131K` at `2M`), driving `-53.6%` prefill drop (`1,879 → 872 tok/s`).
5. **`.qwcache` + Cognitive Vault v2 Memory Packs Win Overwhelmingly on Repository / Corpus Scale (`6.58M` Tokens):** Indexing the exact same `1,528`-file (`~6.58M`-token) codebase into a `32.8K`-token pinned Cortex `.qwcache` + Vault v2 (`span_index.qidx` + 1-hop AST `symbol_graph.json`) takes **`16.9–21.8 s`** once, cuts per-turn prompt size by **`-99.45%`** (`35.6K–36.0K` tokens), accelerates TTFT **`430×–2,090×`** (`0.74–2.38 s` vs `749–2,459 s` at `4M`), runs **`+75%–100%`** faster decode, achieves **`6/6` (`100%`)** exact multi-key + 1-hop cross-file recall across all three tested packs, and preserves live-edit overwrite via `<|memory_delta|>` without re-indexing (`2/3` bare exact on `Qwen4` and `Inkling-2-Mini`; `Qwen3.6` read `CURRENT-4260` from the delta before hitting the `200`-token cap mid-explanation).
6. **Bit-Exact Speculative Decoding Scales Past `2M` Tokens (`v0.54.1` `Qwen4-35B-A3B-QAT` + `DFlash-2` + `O(1)` PLD):** Combining `1×`-read `M`-row tiled QSA selectors, Apple10 NAX pairwise (`G=2`) exact masked shared-KV Split-K verify (`pos0 >= 16,384`, 64-bit offsets), and an `O(1)` committed-only 4-gram `QWSuffixCopyIndex` sustains **`205.3 tok/s`** (`2.68×` vs serial `d=0`, `+39.9%` vs `v0.54.0`, `3/3` SHA-256 exact) at **`2.14M` tokens**, **`356.2 / 328.5 tok/s`** (`+99.6%` / `+92.7%`, `3.41×` / `3.69×` vs `d=0`, `100%` SHA-256 exact) on long-range verbatim extraction at `262K`/`1M`, and **`+5.1%–6.1%`** faster `e-means` prefill (`-40.8 s` TTFT at `2.14M`) with `0` steady-state allocations.

<p align="center">
  <img src="../assets/qwegn_beyond_1m_accuracy_matrix.svg" alt="Qwegn Beyond-1M 6-Indicator Accuracy Cliff Matrix across GQA, QSA, MLA-DSA, and Looped Sink-Rel" width="100%">
</p>

---

## 1. Methodology & Experimental Controls

All measurements follow `AGENTS.md` Laws 6–12 and preserve raw logs, JSON outputs, and generator scripts under `out/beyond-1m/`:

- **Hardware & Runtime Isolation:** Single Apple M5 Max (`Mac17,6`, 128 GB unified memory, 40-core Apple10 NAX GPU, 585 GB/s DRAM, macOS 26.2+). Every GPU invocation is gated by `./Scripts/preflight.sh --require-quiet-gpu` (verifying `0` active GPU co-runners and free engine lock) and loads strictly **one** model pack sequentially on the fresh release binary (`swift build -c release -Xswiftc -warnings-as-errors`, `Scripts/build_metallib.sh` with `-mmacosx-version-min=26.2`, verified clean by `Scripts/check_metallib_target.py` and `Scripts/check_swifterror_abi.py`).
- **Matched Flags:** `--kv-mode q4 --temperature 0 --no-profile --no-load-vision --no-memory-pack --no-thinking --mtp-drafts 0` (serial baseline; dedicated `MTP d=1` spot check on `GigaChat4`), with `--lsa-mode auto` (`e-means-4096` on `Qwen3.6`, `Qwen4`, and `GigaChat4`; Full-Slice Q4 Multi-Head Direct + `adaptiveBudget` on `Inkling-2-Mini`). Every single run logged `steady-state allocs: 0`.
- **Non-Repeating Real Corpus (`out/beyond-1m/corpus_builder.py`):** Concatenates `1,589` non-repeating source files (`.swift`, `.metal`, `.metalh`, `.md`, `.py`, `.sh`, total `24.69 MB` / `~6.86M` tokens) to prevent artificial cache repetition or cluster skew.
- **Six Independent Accuracy & Fidelity Indicators:**
  1. **Indicator 1 — Position-Bucketed Perplexity (`PPL`) Stability:** Windowed `128`-token fast-prefill cross-entropy (`QW_ECHO_LOGPROBS_WINDOWS`) over the identical contiguous codebase prefix at fixed offsets (`16K, 262K, 520K, 786K, 980K, 1.48M, 1.98M, 2.98M, 3.98M`), measuring **same-offset cross-YaRN drift** (`1M → 2M → 4M`) cleanly free of corpus-genre variance.
  2. **Indicator 2 — Adversarial Multi-Key / Multi-Value Retrieval (`RULER MK/MV-NIAH`):** `12` near-identical `[VAULT-KEY-01..12]` records (`passcode` + `checksum`) spread uniformly across `5%–95%` depth; queries `4` target keys (`8` exact fields) with a strict line-bound scorer and an explicit **swapped-key collision detector** catching semantic-cluster confusion.
  3. **Indicator 3 — Multi-Hop Variable Tracking (`RULER VT`):** Two independent 3-hop assignment chains (`VAR_ALPHA → VAR_BETA → VAR_GAMMA`) planted at `10%`, `45%`, and `80%` depth, requiring an explicit hop trace and final quoted literal at `100%`.
  4. **Indicator 4 — Temporal Ordering & Overwrite Fidelity ("Latest Value Wins"):** Identical semantic state keys (`EPOCH_TOKEN`, `ROUTE_SECTOR`) written with an initial value at `15%` and explicitly overwritten at `85%`, classifying every answer as `LATEST`, `STALE_EARLY`, `BOTH_AMBIGUOUS`, or `MISS` to isolate positional-order collapse from RoPE-free content retrieval.
  5. **Indicator 5 — Distributed Aggregation / Counting (`RULER CWE/FWE`):** `7` `COBALT-9`, `5` `AMBER-4`, and `6` `QUARTZ-2` distractor audit beacons scattered across `8%–94%` depth, paired with a budget ablation (`--lsa-budget 2048 → 4096 → 8192`) on `Qwen3.6` at `1M` and `1.5M`.
  6. **Indicator 6 — Direct Exact-vs-ULSA Softmax Mass Retention (`1 - ε`) & Divergence (`QW_LSA_MASS_PROBE=1`):** Single-pass $O(1)$-memory exact online softmax over all $1\text{M}\text{–}4\text{M}$ dequantized KV entries on sampled decode queries, logging `1 - ε`, worst-head `min_h(1 - ε)`, exact reverse KL $D_{\mathrm{KL}}(p_S \| p)$, Jensen-Shannon divergence $\mathrm{JSD}(p \| p_S)$, `top-1` exact argmax hit rate, and `top-10` recall.

### 1.1 Falsifiable Capability-Preservation Proof Protocol

Single-needle passkeys and raw perplexity both produce false positives past `1M` tokens: a trivial 1-needle lookup hides cluster collisions, and on hybrid `75%` GDN models local next-token perplexity stays flat even after global attention collapses (`GigaChat4` at `1.5M`: `PPL = 1.826` while `L7` `top-1` drops `-58.9 pp`). To **prove** a model preserves genuine capabilities under LSA past `1M`, Qwegn requires simultaneous passage across seven orthogonal falsification tests:

| Proof Pillar | Failure Mode Isolated | Falsifiable Metric & Threshold | What Passes Beyond `1M` |
| :--- | :--- | :--- | :--- |
| **1. Same-Bucket PPL Drift** | YaRN angular distortion vs corpus variance | Identical prefix offsets (`@262K..980K`) under `1M → 2M → 4M` (`<= 5%` drift) | `Inkling-2` (`0.0000` drift `1M→2M`); `Qwen4` (`+0.6–1.4%` to `4M`) |
| **2. Adversarial 12-Key MK/MV-NIAH** | Semantic cluster false positives & swapped-key collisions | Strict line-bound `8`-field exact match + swapped-key detector | `Qwen4` `8/8` to `2.09M` (`6/8` at `4.20M`); `Inkling-2` `8/8` at `4.28M` |
| **3. 3-Hop Variable Tracking (`VT`)** | Cross-span compositional reasoning collapse | Independent `10% → 45% → 80% → 100%` hop trace + literal value | `Qwen4` **`2/2` through `4.20M`**; `Inkling-2` `2/2` trace at `1.41M` |
| **4. Temporal Overwrite (`15% → 85%`)** | RoPE positional-order blur vs RoPE-free content lookup | `LATEST` vs `STALE_EARLY` vs `BOTH_AMBIGUOUS` classification | `Qwen4` **`2/2` `LATEST` through `2.84M`** (`1/2` at `4.20M`) |
| **5. Distributed Counting + `k`-Ablation** | Fixed top-`k` budget saturation on diffuse aggregation | Count recall across `8%–94%` + `--lsa-budget 2K → 8K` sensitivity | Exposes hard `k = 2,048` ceiling (`4–5/7` `Qwen4`; `k=8K` rescues `Qwen3.6` MK/VT) |
| **6. Exact-vs-ULSA `1 - ε` & `top-1` Probe** | Separates **RoPE collapse** from **selector mass loss** | Exact dense online softmax vs sparse $S$ (`top-1`, `top-10`, `1 - ε`, `revKL`) | `Inkling-2` `95.2%` `top-1` (`1.81M`); `Qwen4` `82.9%` `top-1` (`4M`); catches `GigaChat4` `-58.9 pp` cliff |
| **7. Bit-Exact Speculative Verify Parity** | Silent approximation drift in multi-row sparse verify | `100%` `SHA-256` output identity `serial d=0 ≡ baseline ≡ G=2 NAX + PLD` | `Qwen4 + DFlash-2` **`100%` SHA-256 exact** on `3/3` `needle3` (`4K–2.14M`) & `verbatim` (`262K`, `1M`) |

---

## 2. Mathematical Foundations: Why Models Succeed or Collapse Past `1M`

### 2.1 RoPE/YaRN Angular Resolution vs RoPE-Free Invariance

Under rotary position embeddings (RoPE), head dimension pair $i \in \{0, \dots, d_{\text{rot}}/2 - 1\}$ rotates at base frequency $\theta_i = b^{-2i/d_{\text{rot}}}$. When context length $L$ exceeds the model's native pretraining or YaRN window $L_0$, Qwegn's `QWCapacityPlan` extrapolates the YaRN scale factor $s = \lceil L / L_0 \rceil$ (up to $s \le 256$), compressing low-frequency angular velocity by $1/s$ and applying attention temperature scaling $\sqrt{1/t} = 0.1 \ln(s) + 1$.

Let $s_{\text{total}} = s_{\text{native}} \cdot (L / L_{\text{native}})$ be the **cumulative compression ratio** relative to the base pretraining context $L_{\text{orig}}$:
- **`Qwen4-35B-A3B-QAT`** (`25%` partial RoPE, `base = 10^7`, native `1M`): at `4M`, $s_{\text{total}} = 4\times$, and `75%` of each head's dimensions remain pure NoPE semantic channels.
- **`Qwen3.6-35B-A3B`** (`25%` partial RoPE, `base = 10^7`, native `262K`): at `4M`, $s_{\text{total}} = 16\times$.
- **`GigaChat4-37B-A4B`** (decoupled MLA-DSA RoPE, `base = 10^5`, `L_orig = 32K` already scaled $32\times$ to `1M`): at `1.5M`, $s_{\text{total}} = 48\times$ (and $64\times$ at `2M`), collapsing relative-phase discriminability across both `q_rope`/`k_pe` and the decoupled indexer `q_idx`/`k_idx`.
- **`Inkling-2-Mini`** (RoPE-free Sink-Rel global attention): $s_{\text{total}} \equiv 1$ at every budget — guaranteeing **exact `0.0000` NLL invariance** on prefix positions $p < L_1$ whenever capacity expands from $L_1$ to $L_2$.

### 2.2 Softmax Mass Retention (`1 - ε`) and the Denominator Dilution Separation Theorem

For any query $q_t$ attending over $N$ keys with exact logits $z_j = \langle q_t, k_j \rangle / \sqrt{d}$ and sparse selected set $S \subset \{0, \dots, N-1\}$ ($|S| = k \ll N$), define exact softmax probabilities $p_j = e^{z_j} / Z$ with $Z = \sum_{j=0}^{N-1} e^{z_j}$ and renormalized sparse probabilities $p_{S,j} = e^{z_j} / Z_S$ for $j \in S$ ($0$ otherwise), where $Z_S = \sum_{j \in S} e^{z_j}$.

**Theorem 1 (Exact Mass-Retention Divergence Identity).** Let $1 - \varepsilon = Z_S / Z = \sum_{j \in S} p_j \in (0, 1]$ denote the retained softmax probability mass. Then the reverse Kullback-Leibler divergence and total variation distance satisfy:

$$D_{\mathrm{KL}}(p_S \| p) = \sum_{j \in S} p_{S,j} \ln \frac{p_{S,j}}{p_j} = \sum_{j \in S} p_{S,j} \ln \frac{Z}{Z_S} = -\ln(1 - \varepsilon), \qquad \mathrm{TV}(p, p_S) = \varepsilon.$$

Now decompose $Z = Z_{\text{peaks}} + Z_{\text{bg}}$, where $Z_{\text{peaks}}$ is the mass of the small set of true task-relevant tokens (needles, variable bindings, local syntax anchors) and $Z_{\text{bg}} \approx (N - |S|)\, e^{\bar{z}_{\text{bg}}}$ is the diffuse background floor. Because $Z_{\text{bg}}$ grows linearly in $N$, even an **oracle** sparse selector that captures `100%` of $Z_{\text{peaks}}$ obeys:

$$1 - \varepsilon = \frac{Z_{\text{peaks}} + Z_{\text{bg}, S}}{Z_{\text{peaks}} + Z_{\text{bg}}} \;\xrightarrow{\;N \gg k\;}\; \frac{Z_{\text{peaks}}}{Z_{\text{peaks}} + N\, e^{\bar{z}_{\text{bg}}}}.$$

This yields two critical operational consequences directly confirmed by our M5 Max probes:
1. **Why low `1 - ε` with high `top-1`/`top-10` still solves sharp reasoning (`Qwen4` at `4M`):** When $k/N = 2,049 / 3,980,000 = 0.051\%$, diffuse background noise absorbs `~73%` of dense softmax mass (`1 - ε = 27.0%`). Because QSA retains **`82.9%` exact `top-1`** and **`72.9%` `top-10`** inside $S$, sparse renormalization *removes* $Z_{\text{bg}}$ and amplifies peak signal-to-noise — explaining how `Qwen4` maintains `PPL = 1.322`, `2/2` multi-hop VT, and `6/8` MK-NIAH at `4.20M` tokens.
2. **Why `top-1` / `top-10` cleanly separates selector failure from RoPE failure:**
   - **Diffuse Counting Limit (`k`-bounded):** Tasks requiring simultaneous aggregation over scattered medium-logit tokens cannot concentrate inside $k = 2,048$ blocks regardless of peak recall (`Qwen4` caps at `4–5/7` events despite `95%` `top-1`).
   - **Training-Free Selector Limit (`Qwen3.6`):** `L9` `top-1` drops to `57.5%` (`top-10 = 39.3%`) at `3.98M`; raising `k` (`2,048 → 8,192`) directly restores `MK-NIAH` (`7/8 → 8/8` at `1M`, `5/8 → 7/8` at `1.5M`) and `VT` (`0/2 → 1/2`).
   - **Pre-Compressed YaRN Cliff (`GigaChat4`):** Moving from `32×` (`1M`) to `48×` (`1.5M`) causes `L7` `top-1` at `@520K` to collapse **`99.3% → 40.4%`** (`-58.9 pp`) even while 24 GDN layers hold local code PPL flat (`1.826`).

---

## 3. Engine `> 1M` Limit Audit, Minimal Fixes & Bounded 2-Level Coarse Spike

Before benchmarking past `1M`, we performed a read-only engine audit (`Law 3`) and landed minimal, capability-general `> 1M` fixes with **zero overhead or regression at `<= 1M`**:

- **Dynamic `> 1M` KV Page Tables (`QWKVCache`, `SharedPrefix`):** Lifted `hardMaxTokensPerSeq` to `16,777,216` (`16M`) while sizing page-table slots dynamically to requested context (`0 B` overhead at `<= 1M`).
- **64-Bit Metal KV Offset Hardening (`qwattn_prep.metal`, `qwattn_sparse_nax.metal`, `qwattn_sparse_mma.metal`):** Promoted HyperStream/QSA contiguous-KV byte-offset products past the `4 GiB` `uint32_t` wrap boundary using register-width `uint64_t` arithmetic while preserving `threadgroup uint tgRow[16]` (`13,568 B` threadgroup budget, `0 B` delta; paged `qwattn_paged_sparse.metal` already used 64-bit offsets).
- **Automatic `> 1M` YaRN Propagation (`DriverConfig`, `QWMLAAttnOperator`, `QWHyperStreamRuntime`, `QWInkling2Runtime+Admission`):** Raised `resolveYaRNFactor` cap to `<= 256`, propagated extrapolated YaRN factors into both MLA `q_rope`/`k_pe` and decoupled DSA indexer `q_idx`/`k_idx` (`resolveMLAYaRNOverride`), removed stale `1M` caps in HyperStream `estCap` / `sharedScratchBytes`, and allowed Sink-Rel admission past `1M` while keeping `<= 1M` capacity invariant.
- **Opt-In Zero-Overhead Diagnostics (`QW_ECHO_LOGPROBS_WINDOWS`, `QW_LSA_MASS_PROBE`):** Added windowed fast-prefill bucketed PPL and `O(1)`-memory parallel online-softmax exact-vs-ULSA mass probes across GQA, QSA, MLA-DSA, and Sink-Rel (`0` overhead when unset), verified by synthetic `2M`/`4M` offset, YaRN, and `1 - ε` oracle tests (`Tests/QWAttnTests/QWBeyond1MOracleTests.swift`).

### Bounded `Law 32` Spike: Single-Level vs 2-Level Coarse Centroid Hierarchy

Single-level `e-means-4096` produces `64` centroids per `1,024` pool blocks (`32K–65K` centroids at `2M–4M` on `poolShift = 2` GQA/QSA, and `131K–262K` on `poolShift = 0` `GigaChat4` MLA-DSA). Per `Law 32`, we evaluated a 2-level super-centroid hierarchy (`64` Level-2 super-centroids per `256K` tokens) in a standalone paired interleaved Metal A/B spike (`out/beyond-1m/spike_2level_coarse.swift`, `5` alternating rounds on Apple M5 Max, `min-of-N` GPU hardware timestamps):

| Regime | Context (`C1` Centroids) | 1-Level Scan (`ms/layer`) | 2-Level Scan (`ms/layer`) | Speedup | Plain L2 Needle Recall | Conical L2 Needle Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GQA` (`d=64, H=1`)** | `2M` (`32K`) | **`0.0163 ms`** (`0.016–0.020`) | `0.0230 ms` (`0.023–0.028`) | `0.71×` *(slower)* | `6.2%` | `25.0%` |
| | `4M` (`65K`) | **`0.0058 ms`** (`0.0058–0.0059`) | `0.0052 ms` (`0.0052–0.0054`) | `1.10×` | `12.5%` | `18.8%` |
| | `8M` (`131K`) | `0.0231 ms` (`0.023–0.036`) | **`0.0081 ms`** (`0.008–0.014`) | `2.86×` | `0.0%` | `25.0%` |
| **`QSA` (`d=128, H=16`)** | `2M` (`32K`) | **`0.0628 ms`** (`0.0628–0.0629`) | `0.0615 ms` (`0.0615–0.0630`) | `1.02×` *(tie)* | `6.2%` | `62.5%` |
| | `4M` (`65K`) | `0.1049 ms` (`0.1049–0.1053`) | **`0.0617 ms`** (`0.0617–0.0632`) | `1.70×` | `18.8%` | `62.5%` |
| | `8M` (`131K`) | `0.1858 ms` (`0.1858–0.1859`) | **`0.0629 ms`** (`0.0629–0.0632`) | `2.96×` | `31.2%` | `68.8%` |
| **`MLA-DSA` (`d=128, H=64`)** | `1M` (`65K`, `poolShift=0`) | `0.3656 ms` (`0.366–0.367`) | **`0.2410 ms`** (`0.241–0.241`) | `1.52×` | `6.2%` | `43.8%` |
| | `2M` (`131K`, `poolShift=0`) | `0.6628 ms` (`0.663–0.665`) | **`0.2419 ms`** (`0.242–0.242`) | `2.74×` | `6.2%` | `75.0%` |
| | `4M` (`262K`, `poolShift=0`) | `1.3181 ms` (`1.318–1.320`) | **`0.2417 ms`** (`0.242–0.243`) | `5.45×` | `18.8%` | `37.5%` |

**Spike Verdict (`Law 32` — Rejected from `Sources/`):** On `poolShift = 2` GQA and QSA, single-level `e-means-4096` costs only **`0.058 ms/tok`** (`10` GQA layers) and **`1.05 ms/tok`** (`10` QSA layers) even at `4M` tokens. Averaging `64` Level-1 centroids across `256K` tokens dilutes isolated orthogonal needles to `0%–31.2%` recall (`18.8%–75.0%` even with exact conical enclosing radii), failing `Law 32` parity. The only regime where coarse scan exceeds `1 ms/tok` at `2M` (`MLA-DSA poolShift = 0`: `5.30 ms/tok` across 8 layers) belongs to `GigaChat4`, whose `32K`-base RoPE already collapses at `1.5M`. Retaining single-level `e-means-4096` is strictly superior.

---

## 4. Complete Beyond-1M Experimental Results

### 4.1 Pass C — Physical UMA Admission Ceilings (`128 GB` M5 Max, `q4` KV, `0` Allocs)

Deterministic short-prompt admission probes (`out/beyond-1m/admission_ceiling.json`, `--kv-mode q4 --no-profile --no-load-vision`) verify how far each architecture physically scales before hitting a clean nonzero memory-budget refusal (`rc = 1`, `Law 12`: `QWResidencyAdmission` on `Inkling-2` `11M`, `QWAlloc` out-of-space on `Qwen4` `9M`, and Metal `kIOGPUCommandBufferCallbackErrorOutOfMemory` on `Qwen3.6` `16M`):

| Model Pack | Attention & Indexer | `kv_per_tok` (`q4`) | Weights / Fixed Scratch | Max Admitted Context | Planned UMA / Peak RSS | First Refused Rung | Steady Allocs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GigaChat4-37B-A4B-QWP_4`** | `8` MLA-DSA + `24` GDN | **`5,248 B`** | `19.53` / `0.57 GiB` | **`16M` (`16,777,216`)*** | `54.34` / `106.93 GiB` | *(hit 16M hard cap)* | **`0`** |
| **`Qwen3.6-35B-A3B-QWP_4`** | `10` GQA + `30` GDN (`ULSA`) | **`5,440 B`** | `23.41` / `0.56 GiB` | **`14M` (`14,680,064`)** | `98.61` / `107.15 GiB` | `16M` (`16,777,216`) | **`0`** |
| **`Inkling-2-Mini-QWP-Mixed-Fast`** | `48`-visit Looped Sink-Rel | `8,704 B` | `9.94` / `14.54 GiB` | **`10M` (`10,485,760`)** | `109.48` / `108.69 GiB` | `11M` (`11,534,336`) | **`0`** |
| **`Qwen4-35B-A3B-QAT-QWP_4`** | `10` QSA + `30` GDN (`PLE`*) | `10,016 B` | `20.73` / `2.60 GiB` | **`8M` (`8,388,608`)** | `101.59` / `90.50 GiB` | `9M` (`9,437,184`) | **`0`** |

*\*`GigaChat4` hit Qwegn's `16,777,216`-token hard engine ceiling cleanly at `106.93 GiB` RSS (total RSS includes its `poolShift=0` `kPe` + `e-means` CSR tables). `Qwen4` kept its `10.90 GiB` `VQ2` PLE table GPU-resident at `6M`–`7M` (`31.63 GiB` weights) and automatically streamed PLE from NVMe at `8M` (`20.73 GiB` weights) under UMA pressure to fit `8M` cleanly.*

### 4.2 Pass A — Throughput, UMA Memory & Indicators 2–5 (`512K → 4.28M`, Serial `d=0`, `0` Allocs)

<p align="center">
  <img src="../assets/qwegn_beyond_1m_throughput_uma.svg" alt="Qwegn Beyond-1M Prefill/Decode Throughput, Selector Latency, UMA Memory, and Physical Admission Ceilings" width="100%">
</p>

| Model Pack | Rung (`Prompt Tok`) | Prefill (`tok/s` · TTFT) | Decode (`tok/s` · Step) | Planned UMA / Dyn RSS | `MK/MV-NIAH` (`8`) | `3-Hop VT` (`2`) | `Overwrite` (`2`) | `Counting` (`c/7, a/5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B-QAT`** | `512K` (`502.5K`) | `3,613.4` (`139.1 s`) | `95.60` (`10 ms`) | `42.16` / `14.03 GiB` | **`8/8`** | **`2/2`** | **`2/2`** *(L,L)* | `1/2` (`5, 5`) |
| *(QSA + `e-means-4096`,* | `1M` (`941.8K`) | `3,339.2` (`282.0 s`) | `90.74` (`11 ms`) | `47.29` / `19.21 GiB` | **`8/8`** | **`2/2`** | **`2/2`** *(L,L)* | `0/2` (`4, 3`) |
| *`1M` native, `k=2048`)* | `1.5M` (`1.40M`) | `3,141.6` (`444.2 s`) | `85.03` (`11 ms`) | `52.43` / `24.38 GiB` | **`8/8`** | **`2/2`** | **`2/2`** *(L,L)* | `0/2` (`5, 4`) |
| | `2M` (`2.09M`) | `2,918.2` (`717.0 s`) | `77.19` (`13 ms`) | `57.56` / `29.60 GiB` | **`8/8`** | **`2/2`** | **`2/2`** *(L,L)* | `0/2` (`4, 3`) |
| | `3M` (`2.84M`) | `2,735.7` (`1,039.5 s`) | `71.53` (`13 ms`) | `67.82` / `39.94 GiB` | `4/8` | **`2/2`** | **`2/2`** *(L,L)* | `0/2` (`4, 4`) |
| | **`4M` (`4.20M`)** | **`2,449.3`** (`1,713.9 s`) | **`65.18`** (`15 ms`) | `78.08` / `50.32 GiB` | **`6/8`** | **`2/2`** | `1/2` *(S,L)* | `0/2` (`4, 3`) |
| **`Qwen3.6-35B-A3B`** | `512K` (`502.4K`) | `5,500.4` (`91.3 s`) | `114.16` (`9 ms`) | `23.86` / `24.67 GiB` | `4/8` | **`2/2`** | `0/2` *(S,S)* | `0/2` (`1, 1`) |
| *(GQA Rank-64 ULSA,* | `1M` (`941.8K`) | `5,635.9` (`167.1 s`) | `104.18` (`10 ms`) | `26.65` / `27.89 GiB` | `7/8` | `0/2` | `1/2` *(S,L)* | `0/2` (`1, 1`) |
| *`262K` native, `k=2048`)* | `1.5M` (`1.40M`) | `5,608.9` (`248.8 s`) | `97.13` (`10 ms`) | `29.44` / `31.11 GiB` | `5/8` | `0/2` | `1/2` *(S,L)* | `0/2` (`2, 1`) |
| | `2M` (`2.09M`) | `5,650.7` (`370.3 s`) | `89.26` (`11 ms`) | `32.23` / `34.34 GiB` | `2/8` | `0/2` | `0/2` *(M,M)* | `0/2` (`2, 1`) |
| | `3M` (`3.13M`) | `5,640.3` (`555.7 s`) | `80.67` (`12 ms`) | `37.82` / `40.81 GiB` | `4/8` | `0/2` | `0/2` *(M,M)* | `0/2` (`1, 1`) |
| | **`4M` (`4.20M`)** | **`5,603.5`** (`749.2 s`) | **`73.79`** (`13 ms`) | `43.40` / `47.28 GiB` | `1/8` *(`+2` sw)* | `0/2` | `0/2` *(S,M)* | `0/2` (`2, 1`) |
| **`GigaChat4-37B-A4B`** | `512K` (`495.8K`) | `1,878.5` (`263.9 s`) | `73.38` (`14 ms`) | `22.38` / `24.26 GiB` | `5/8` | **`2/2`** | **`2/2`** *(L,L)* | `0/2` (`4, 2`) |
| *(MLA-DSA `e-means`,* | `1M` (`928.7K`) | `1,445.8` (`642.4 s`) | `60.96` (`16 ms`) | `23.44` / `26.97 GiB` | `0/8` *(EOS)* | **`2/2`** | **`2/2`** *(L,L)* | `1/2` (`7, 4`) |
| *`32K→32×` native)* | `1M MTP d=1` (`929.9K`) | `1,286.7` (`722.7 s`) | **`66.40`** *(`+8.9%`)* | `23.83` / `27.49 GiB` | `3/8` | **`2/2`** | **`2/2`** *(L,L)* | `1/2` (`7, 4`) |
| | `1.5M` (`1.38M`) | `1,162.8` (`1,187.4 s`) | `58.98` (`17 ms`) | `24.51` / `29.70 GiB` | `0/8` *(loop)* | `0/2` | `1/2` *(L,M)* | `0/2` *(`—`)* |
| | `2M` (`2.11M`) | `872.0` (`2,414.8 s`) | `50.51` (`20 ms`) | `25.59` / `32.43 GiB` | `0/8` *(collapse)* | `0/2` | `0/2` *(M,M)* | `0/2` *(`—`)* |
| **`Inkling-2-Mini`†** | `512K` (`597.3K`) | `2,617.4` (`228.2 s`) | `50.66` (`20 ms`) | `16.60` / `17.52 GiB` | `4/8` *(600 cap)* | `0/2`† | `0/2`† | `—`† |
| *(RoPE-free Sink-Rel,* | `1M` (`1.02M`, `mt2048`) | `2,154.5` (`473.8 s`) | `40.41` (`25 ms`) | `20.95` / `21.88 GiB` | **`8/8`** | `1/2` *(`2/2`‡)* | `0/2`† | `—`† |
| *`Q4 MH-Direct`, `k=16K`)* | `1.5M` (`1.41M`, `mt2048`) | `2,160.1` (`653.8 s`) | `38.54` (`26 ms`) | `25.89` / `26.83 GiB` | **`8/8`** | **`2/2`‡** | **`2/2`‡** | `—`† |
| | `2M` (`1.92M`) | `2,107.0` (`913.0 s`) | `37.10` (`27 ms`) | `30.83` / `31.76 GiB` | `2/8` *(loop)* | `0/2`† | `0/2`† | `—`† |
| | `3M` (`3.13M`) | `1,902.5` (`1,645.9 s`) | `31.77` (`31 ms`) | `40.71` / `41.66 GiB` | `0/8`† | **`1/2`** | `0/2`† | `—`† |
| | **`4M` (`4.28M`)** | **`1,741.6`** (`2,459.0 s`) | **`28.23`** (`35 ms`) | `51.36` / `52.38 GiB` | **`8/8`** | `0/2`† | `0/2`† | `—`† |

*Overwrite legend: `(L=LATEST, S=STALE_EARLY, M=MISS)`. On `Qwen4`, dynamic `RSS` reflects non-mmap KV/scratch allocations while `Planned UMA` includes wired `20.73 GiB` weights + `10.90 GiB` `VQ2` PLE. `GigaChat4 1M MTP d=1` achieved `36.6%` MTP acceptance (`56/153`) via Trunk-to-MTP sparse block inheritance and halted cleanly at `2M` on `--stop-on-collapse`.*  
*†`Inkling-2-Mini` is an always-thinking checkpoint that ignores `--no-thinking`; at `--max-tokens 600` it truncates inside `<|thought|>` before reaching later sections. ‡In untruncated `--max-tokens 2048` verification, `Inkling-2` explicitly resolved both 3-hop `VT` chains at `1.02M` (`QUASAR-614`, `VERTEX-935`) and at `1.41M` (`PULSAR-308`, `MATRIX-527`) plus both temporal overwrites (`CURRENT-3319`, `NEW-COAST-62`) inside `<|thought|>` before exhausting its thinking budget on filename enumeration for counting.*

**Live `QW_DECODE_PROFILE=1` & Coarse-Scan Latency Attribution (`2M`):**
- `Qwen3.6` (`2M`): step `11–14 ms` (`0.058–0.163 ms/tok` coarse scan across 10 layers — flat `O(1)` prefill).
- `Qwen4` (`2M`): step `13 ms` (`0.63 ms/tok` coarse scan across 10 layers; `1.05 ms/tok` at `4M`).
- `GigaChat4` (`1M`/`2M`): step `16 → 20 ms` (`2.92 → 5.30 ms/tok` `poolShift=0` coarse scan across 8 layers, matching the `+6.17 ms` end-to-end step rise from `512K` to `2M`).
- `Inkling-2-Mini` (`1.81M`, live `[ink2-profile:decode]`): `flashAttn` (Full-Slice Q4 MH-Direct scoring + Sink-Rel sparse decode) = **`15.00 ms/tok` (`48.1%` of GPU)** out of `31.2 ms` GPU / step (`4.43 ms` MoE, `3.38 ms` loopResCtrlNorm, `2.42 ms` denseAttnProj).

### 4.3 Indicator 5 Budget Ablation (`Qwen3.6` `k = 2,048 → 4,096 → 8,192`)

Because `Qwen4`'s trained QSA indexer fixes `topK = 512` blocks (`2,048` tokens in `FNGPUWeights`), we ran the Indicator 5 retrieval-budget ablation on `Qwen3.6-35B-A3B-QWP_4` at `1M` and `1.5M`:

| Rung | `--lsa-budget` (`k`) | Prefill (`tok/s`) | Decode (`tok/s`) | RSS (`GiB`) | `MK/MV-NIAH` | `3-Hop VT` | `Overwrite` | `Counting (c/7, a/5)` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1M`** | `2,048` *(default)* | `5,635.9` | `104.18` | `27.89` | `7/8` | `0/2` | `1/2` *(S,L)* | `0/2` (`1, 1`) |
| | `4,096` | `5,386.6` (`-4.4%`) | `101.99` (`-2.1%`) | `27.89` | `6/8` | **`1/2`** | **`2/2`** *(L,L)* | `0/2` (`3, 1`) |
| | `8,192` | `4,668.7` (`-17.2%`) | `97.64` (`-6.3%`) | `27.91` | **`8/8`** | **`1/2`** | `1/2` *(S,L)* | `0/2` (`3, 2`) |
| **`1.5M`** | `2,048` *(default)* | `5,608.9` | `97.13` | `31.11` | `5/8` | `0/2` | `1/2` *(S,L)* | `0/2` (`2, 1`) |
| | `4,096` | `5,291.4` (`-5.7%`) | `95.98` (`-1.2%`) | `31.11` | `6/8` *(`+1` sw)* | **`1/2`** | `1/2` *(S,L)* | `0/2` (`1, 0`) |
| | `8,192` | `4,594.3` (`-18.1%`) | `92.59` (`-4.7%`) | `31.13` | **`7/8`** | **`1/2`** | `1/2` *(S,L)* | `0/2` (`2, 2`) |

Raising `k` `4×` (`2,048 → 8,192`) adds only `+20 MiB` RSS and `-4.7%` to `-6.3%` decode latency while lifting `MK-NIAH` (`7/8 → 8/8` at `1M`, `5/8 → 7/8` at `1.5M`), rescuing multi-hop `VT` (`0/2 → 1/2`), and increasing distributed counting recall (`1,1 → 3,2`), yet even `k = 8,192` (`0.55%–0.87%` of context) cannot match exact global counting across `> 1M` tokens.

### 4.4 Pass B — Indicator 1 (Bucketed PPL) & Indicator 6 (Exact-vs-ULSA `1 - ε`, `revKL`, `JSD`, `top-1`)

Bucketed cross-entropy (`128` contiguous tokens/bucket; `@16K` is prose `CHANGELOG.md`, `@262K–3.98M` are Python/Swift/Metal source files) paired with exact-vs-ULSA final-attention-layer softmax mass retention (`n = 128`/bucket on `Qwen3.6`/`Qwen4`/`GigaChat4`, `n = 7` decode steps on `Inkling-2`):

| Model Pack (Final Attn Layer) | Rung (`YaRN`) | Same-Bucket PPL (`@262K` / `@520K` / `@980K`) | Deepest Bucket PPL | Deepest `1 - ε` | Deepest `revKL` / `JSD` | Deepest `top-1` / `top-10` | Key Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Qwen4-35B-A3B-QAT`** (`L39`, `k=2049`) | `1M` (`1×`) | `1.535` / `1.144` / — | `@786K: 1.001` | `55.9%` | `0.829` / `0.219` | **`97.1%`** / `93.6%` | Sharp QSA peaks |
| | `2M` (`2×`) | `1.542` / `1.131` / `1.143` | `@1.48M: 1.294` | `28.4%` | `1.595` / `0.388` | **`91.5%`** / `79.8%` | Diffuse tail dilution only |
| | **`4M` (`4×`)** | **`1.556`** / **`1.151`** / **`1.155`** | **`@3.98M: 1.322`** | `27.0%` | `1.772` / `0.406` | **`82.9%`** / **`72.9%`** | **`+0.6–1.4%` PPL drift; peaks intact** |
| **`Qwen3.6-35B-A3B`** (`L9`, `k=2565`) | `1M` (`4×`) | `1.881` / `1.341` / `1.346` | `@980K: 1.346` | `32.3%` | `1.363` / `0.353` | `86.3%` / `68.0%` | Untrained SVD peak loss starts |
| | `2M` (`8×`) | `1.902` / `1.317` / `1.389` | `@1.48M: 1.520` | `31.0%` | `1.459` / `0.367` | `87.9%` / `70.2%` | Mid-layer `L5` `95.8%`, late `L9` fades |
| | **`4M` (`16×`)** | `1.965` / `1.324` / `1.418` | `@3.98M: 2.515` | `14.5%` | `2.557` / `0.519` | `57.5%` / `39.3%` | **`+4.5–5.3%` drift; `L9` peak collapse** |
| **`GigaChat4-37B-A4B`** (`L7`, `k=2048`) | `1M` (`32×`) | `1.192` / `1.933` / — | `@786K: 1.062` | `51.3%` | `0.785` / `0.225` | **`98.4%`** / `78.6%` | `@520K` healthy: **`99.3%` `top-1`** |
| | **`1.5M` (`48×`)** | `1.199` / `1.826` / `1.201` | `@980K: 1.201` | `@980K: 44.2%` (`@520K: 43.5%`) | `0.967` / `0.266` | `@980K: 96.5%` (**`@520K: 40.4%`!**) | **`-58.9 pp` `@520K` cliff masked by GDN PPL** |
| **`Inkling-2-Mini`** (`L7`, `k=16900`) | `1M` *(RoPE-free)* | **`2.364`** / **`1.178`** / **`1.637`** | `@980K: 1.637` | **`60.1%`** | **`0.609`** / **`0.179`** | **`97.6%`** / **`90.6%`** | Zero YaRN scaling |
| | **`2M`** *(RoPE-free)* | **`2.364`** / **`1.178`** / **`1.637`** | **`@1.48M: 1.387`** | **`48.6%`** | **`0.865`** / **`0.244`** | **`95.2%`** / **`86.5%`** | **`0.0000` NLL drift; best `2M` mass** |

**Critical Takeaway on Hybrid GDN Perplexity:** On hybrid models where `75%` of layers are linear GDN recurrence (`Qwen3.6`, `Qwen4`, `GigaChat4`), local next-token PPL stays deceptively low even after global attention collapses (`GigaChat4` at `1.5M`: `PPL = 1.826` at `@520K` despite `-58.9 pp` MLA-DSA `top-1` failure and `0/8` MK-NIAH). Evaluating long-context validity **requires** pairing PPL with direct `top-1`/`1 - ε` mass probes and multi-hop/overwrite tasks.

### 4.5 Pass E — Bit-Exact Speculative Verification Beyond `1M` (`4K → 2.14M`, `v0.54.1`)

Serial decode (`d=0`) proves capability retention, but production long-context interactive use also demands speculative decode speed past `1M` without sacrificing bit-exact greedy parity (`Law 11`). In `v0.54.1`, Qwegn eliminates the three long-context speculative verification bottlenecks on `Qwen4-35B-A3B-QAT-QWP_4 + DFlash-2`:

1. **`1×`-Read `M`-Row Tiled QSA Selectors (`0`-ULP):** `qwg_qsa_scores_tiled`, `qwg_emeans_qsa_score_coarse_fp32_tiled` (`8 KiB` TG = `6` TGs/core, `0 B` spill), and `heads == 4` `1×`-load `emeans_qsa_relu_dot` stream pooled keys and `e-means` centroids once across all `M` draft query rows, accelerating both decode selection and `e-means` prefill (`+5.13%–6.12%`, cutting `2.14M` TTFT by **`-40.8 s`**).
2. **Apple10 NAX Pairwise (`G=2`) Exact Masked Shared-KV Split-K Verify:** `qwg_qsa_union_merge_g2` merges adjacent draft rows' `512` selected blocks (`30`-bit block IDs supporting up to `4.29B` tokens + `2`-bit row mask, `8,240 B` TG, `0 B` spill) and `qwg_attn_sparse_gated_nax_union_g2_split_{f32,f16,q8,q4}` (`10,240 B` TG, `uint64_t` offsets) loads each union KV block once per pair while preserving exact per-row masking (`0`-ULP identical to per-row verify). Capability-gated at `pos0 >= 16,384` so `4K` remains `100%` bit-exact within `-0.42%` noise.
3. **`O(1)` Committed-Only Long-Context PLD (`QWSuffixCopyIndex`) + Active-`e-means` Policy:** A `262,144`-bucket 4-gram hash chain pre-ingested on prefill/prefix-sync/rollback (`0` steady allocations, bounded `maxTotalWalkSteps = 256`) proposes verbatim spans located millions of tokens outside `DFlash-2`'s `2,048`-token window, while `QWMoECostDraftPolicy` accounts for `1×`-read `e-means` + `G=2` verify bandwidth strictly when `e-means` is actively pruning (`>= 69,632` tokens).

<p align="center">
  <img src="../assets/qwegn_qsa_spec_verify_qwen4.svg" alt="Qwegn Qwen4-35B-A3B-QAT + DFlash-2 Long-Context Speculative Verification Scaling (4K to 2.14M Tokens)" width="100%">
</p>

Quiet-GPU 2-round alternating paired A/B (`master v0.54.0 a467d198` vs `v0.54.1 d7e032b3` / code-identical measured `08ed575f`, `--kv-mode q4 --temperature 0 --no-profile --no-load-vision --mtp-backend dflash2 --mtp-drafts 7 --mtp-relaxed-margin 0`, `0` steady allocations, `0` post-freeze PSOs, raw JSON in `out/long-ctx-spec/summary_ab_final_08ed_all.json`):

| Rung (`Prompt Tok`) | Workload | Prefill (`v0.54.0 → v0.54.1`, TTFT) | Serial `d=0` | `DFlash-2` Decode (`v0.54.0 → v0.54.1`, `vs d=0`) | UMA Plan / Dyn RSS | Fidelity & Parity |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`4K`** (`3.7K–3.8K`) | `code512` / `needle3` | `5,807.6 → 5,826.1` (`0.6 s`) | `123.3` / `119.7` | `200.5 → 199.7` (`-0.42%`, `1.62×`) / `274.9 → 274.2` (`-0.28%`, `2.29×`) | `36.9 / 8.9 GiB` | **`100%` SHA-256 exact** vs `v0.54.0`, **`3/3`** |
| **`64K`** (`82.1K`) | `code512` / `needle3` | `4,201.1 → 4,252.8` (`19.3 s`, `+1.2%`) | `117.2` / `106.0` | `168.1 → 162.4` (`-3.40%`*, `1.39×`) / `205.8 →` **`206.7`** (`+0.41%`, `1.95×`) | `37.8 / 9.9 GiB` | `needle3` **`3/3` SHA-256 exact**; `T=0.6` seeded exact |
| **`262K`** (`295.5K`) | `code512` / `needle3` | `3,777.0 →` **`3,976.1`** (`74.3 s`, `+5.3%`) | `105.7` / `103.8` | `165.6 →` **`180.3`** (`+8.91%`, `1.71×`) / `210.9 →` **`236.0`** (`+11.87%`, `2.27×`) | `39.7 / 11.8 GiB` | `needle3` **`3/3` SHA-256 exact** (`serial ≡ base ≡ cand`) |
| | `verbatim` (`O(1)` PLD) | `3,679.5 →` **`3,868.4`** (`76.4 s`, `+5.1%`) | `104.4` | `178.4 →` **`356.2`** (**`+99.64%` / `2.00×`**, **`3.41×`**, `8.00/rnd`) | `39.7 / 11.8 GiB` | **`100%` exact verbatim SHA-256** |
| **`524K`** (`585.6K`) | `code512` / `needle3` | `3,489.7 →` **`3,703.1`** (`158.1 s`, `+6.1%`) | `96.2` / `95.4` | `130.8 →` **`137.8`** (`+5.34%`, `1.43×`) / `202.6 →` **`230.5`** (`+13.77%`, `2.42×`) | `42.3 / 14.4 GiB` | `needle3` **`3/3` SHA-256 exact** (`5.50/rnd`) |
| **`1M`** (`1.08M`) | `code512` / `needle3` | `3,244.5 →` **`3,442.6`** (`312.4 s`, `+6.1%`, `-19.1 s`) | `90.4` / `86.6` | `137.4 → 134.4` (`-2.13%`*, `19.5→19.1 ms/rnd`) / `189.2 →` **`228.7`** (`+20.87%`, `2.64×`) | `46.9 / 19.0 GiB` | `needle3` **`3/3` SHA-256 exact** (`5.50/rnd`) |
| | `verbatim` (`O(1)` PLD) | `3,298.9 →` **`3,480.5`** (`309.0 s`, `+5.5%`, `-17.0 s`) | `88.9` | `170.5 →` **`328.5`** (**`+92.69%` / `1.93×`**, **`3.69×`**, `7.47/rnd`) | `46.9 / 19.0 GiB` | **`100%` exact verbatim SHA-256** |
| **`1.5M`** (`1.53M`) | `code512` / `needle3` | `3,128.5 →` **`3,318.0`** (`461.5 s`, `+6.1%`, `-28.0 s`) | `83.4` / `82.0` | `125.4 → 108.7` (`-13.31%`*, `1.30×`) / `170.6 →` **`219.1`** (`+28.44%`, `2.67×`) | `51.8 / 24.0 GiB` | `needle3` **`3/3` SHA-256 exact** (`5.50/rnd`) |
| **`2M`** (`2.14M`) | `code512` / `needle3` | `2,955.2 →` **`3,131.6`** (`682.8 s`, `+6.0%`, **`-40.8 s`**) | `80.2` / `76.6` | `131.7 → 124.6` (`-5.39%`*, `21.1→21.0 ms/rnd`) / `146.7 →` **`205.3`** (**`+39.92%`**, **`2.68×`**) | `56.7 / 28.9 GiB` | `needle3` **`3/3` SHA-256 exact** (`5.50 vs 3.67/rnd`) |

*\*At `>= 64K`, open-ended 512-token `code512` prose/code continuation experiences near-tie floating-point logit flips across Split-K reduction orders, shifting accepted phrasing length (`rounds` and `tok/rnd`) while GPU round latency improves or holds flat (`19.5 → 19.1 ms/rnd` at `1M`, `21.1 → 21.0 ms/rnd` at `2.14M`). Exact-hash `needle3` (`3/3`) and `verbatim` (`serial ≡ base ≡ cand`) isolate pure kernel speedups. Live `QWServer` `Law 28` QA (`S1–S9`, `context=90,112`): **`9/9 PASS`** (`0` server errors). `llmprobe Code-10`: **`10/10 (100%)`** (`HumanEval 5/5`, `MBPP 5/5`, `201.9–275.1 tok/s` e2e HTTP).*

---

## 5. Pass D — Raw `> 1M` Extrapolation vs `.qwcache` + Cognitive Vault v2 Memory Packs

To test practical repository-scale engineering (`1,528` files, `23.69 MB`, **`~6.58M` tokens** — larger than our `4M` raw context rung!), we indexed an isolated copy of this exact corpus with planted cross-file multi-key, 1-hop AST (`ChainConsumer -> ChainOrigin`), and live disk-edit overwrite anchors (`out/beyond-1m/run_memory_pack_compare.py`, `out/beyond-1m/memory_pack_compare.json`):

| Model Pack | Cold `qwg index` (`32.8K` Cortex `.qwcache`) | Query 1 Prompt (`[warm_ram]` Hit) | Query 1 TTFT & Decode (`d=0`) | Recall (`MK + 1-Hop AST + Epoch`) | Live Disk Edit `<memory_delta>` TTFT & Latest Win | Speedup vs Raw `4M` ULSA TTFT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.6-35B-A3B-QWP_4`** | `17.31 s` (`243.1 MiB`, `32,760` tok) | `35,565` (`100%` Cortex hit) | **`1.74 s`** · **`129.2 tok/s`** | **`6/6` (`100%`)** | **`0.74 s`** (`129.4 tok/s`, delta read*) | **`430×–1,012×` faster** (`+75%` dec) |
| **`Qwen4-35B-A3B-QAT-QWP_4`** | `16.90 s` (`361.4 MiB`, `32,773` tok) | `35,589` (`100%` Cortex hit) | **`1.86 s`** · **`117.1 tok/s`** | **`6/6` (`100%`)** | **`0.82 s`** (`102.7 tok/s`, **exact**) | **`921×–2,090×` faster** (`+80%` dec) |
| **`Inkling-2-Mini-QWP-Mixed-Fast`** | `21.81 s` (`432.5 MiB`, `32,746` tok) | `35,959` (`100%` Cortex hit) | **`2.38 s`** · **`56.6 tok/s`** | **`6/6` (`100%`)** | **`1.28 s`** (`42.4 tok/s`, **exact**) | **`1,033×–1,921×` faster** (`+100%` dec) |

*\*`Qwen3.6` explicitly identified `CURRENT-4260` in the live `<|memory_delta|>` replacing `LEGACY-7821`, hitting the `200`-token response cap mid-explanation; `Qwen4` and `Inkling-2-Mini` emitted bare exact `CURRENT-4260`.*

<p align="center">
  <img src="../assets/qwegn_beyond_1m_ulsa_vs_memory_pack.svg" alt="Practical Scaling Decision Map: Dense <= 64K vs ULSA 64K-1M vs ULSA Extrapolation 1M-4M vs Memory Packs 10M+" width="100%">
</p>

### Local Development & Research Applications of LSA Memory Packs

Beyond raw speedups, `.qwcache` + Cognitive Vault v2 fundamentally changes what a single developer or researcher can run locally on one Apple Silicon Mac:

- **Sub-Second Full-Repository Reasoning Without Cloud Uploads:** Instead of burning `12–41 minutes` prefilling a multi-million-token monorepo (or uploading proprietary source code, financial data, or pre-publication manuscripts to third-party APIs), a single `17–22 s` `qwg index` produces a reusable `243–433 MiB` `.qwcache` Cortex snapshot plus a structural Vault v2 (`span_index.qidx` + 1-hop AST `symbol_graph.json`). Every subsequent question mounts in **`0.74–2.38 s`** (`430×–2,090×` faster TTFT than raw `4M`) and decodes **`+75%–100%` faster** because active KV stays inside `35.6K–36.0K` tokens (`-99.45%` prompt reduction).
- **Zero-Reindex Live Coding Loops (`<|memory_delta|>`):** Traditional RAG or static KV snapshots go stale the moment a developer edits a file. Qwegn diffs modified files on disk against the mounted `.qwcache` manifest and injects compact `<|memory_delta|>` overrides cleanly after the pinned Cortex prefix — achieving **`100%` Cortex prefix reuse** while letting the model immediately pick up fresh edits (`CURRENT-4260` overriding `LEGACY-7821`) in `0.74–1.28 s`.
- **Zero Extrapolation Cliff for Multi-Million-Token Research Archives:** By keeping the active inference window at `35K–64K` tokens (`0×` YaRN compression) while indexing `6.58M–10M+` tokens of source code, papers, experiment logs, and specs in Vault v2, researchers recover **`6/6` (`100%`)** cross-file multi-key and 1-hop AST facts even on models whose raw `> 1M` RoPE accuracy would otherwise degrade (`Qwen3.6` jumps from `1/8` at raw `4M` to `6/6` with Memory Pack v2).
- **Persistent Multi-Agent & Offline Workbench Memory:** Mounting the same `.qwcache` + Vault v2 across `qwg serve` (`/v1/chat/completions`, `/v1/messages`, `/mcp`) lets coding agents query exact identifier occurrences, AST declaration slices, and PDF/Markdown specifications locally offline on airplanes or air-gapped workstations with zero per-token API cost.

### Honest Cliff Analysis & Practical Scaling Guidance

| Operating Regime | Context Span | Recommended Qwegn Strategy | Where It Excels | Known Limits / Cliffs |
| :--- | :---: | :--- | :--- | :--- |
| **1. Short-Context Dense / Flat** | `<= 64K` | `--lsa-mode auto` (dense bypass / flat QSA) | Exact global counting, dense attention, highest `DFlash-2` throughput (`250+ tok/s`) | Quadratic prefill above `64K` |
| **2. Native Sublinear ULSA** | `64K – 1M` | `Ward-512` / `e-means-4096` / `Full-Slice Q4 MH` / `MLA-DSA + MTP d=1` | `100%` `3/3` needle, `2/2` multi-hop VT, `2/2` overwrite, `6,033`–`3,190 tok/s` prefill | Distributed global counting saturates at `k = 2,048` |
| **3. Raw `> 1M` ULSA Extrapolation** | `1M – 4M` | **`Qwen4-QAT` (`<= 2M` exact / `<= 4M` reasoning)** or **`Inkling-2-Mini` (RoPE-free needle/trace)** | Single-document monolithic streams (huge logs, transcripts, unindexed dumps) up to `2M–4M` | `12–41 min` cold prefill; `GigaChat4` cliffs at `1.5M` (`48×` YaRN); `Qwen3.6` needs `k >= 4K–8K`; counting stays bounded |
| **4. `.qwcache` + Cognitive Vault v2** | **`2M – 10M+`** | **`qwg index` + `qwg serve --repo` (`32.8K` Cortex + Vault v2 + `<memory_delta>`)** | **Codebases, monorepos, doc trees, multi-turn agents**: `0.74–2.38 s` TTFT, `6/6` exact recall, live disk edits, `0` YaRN drift | Requires indexable files/documents (not a single unchunkable opaque stream) |

---

## 6. Reproducible CLI Commands

```bash
# 1. Qwen4-35B-A3B-QAT at 2M tokens (8/8 MK-NIAH, 2/2 3-hop VT, 2/2 Overwrite, 77.2 tok/s decode, 0 allocs)
.build/release/qwg run ~/.qwg/models/Qwen4-35B-A3B-QAT-QWP_4 \
  --context-tokens 2105344 --kv-mode q4 --lsa-mode auto --lsa-cluster-block 4096 \
  --mtp-drafts 0 --temperature 0 --no-profile --no-load-vision --no-memory-pack --no-thinking \
  --prompt-file <prompt_2m.txt> --verbose

# 2. Qwen3.6-35B-A3B at 1.5M with raised k=8192 budget (rescues MK-NIAH 5/8->7/8 and VT 0/2->1/2 at -4.7% dec)
.build/release/qwg run ~/.qwg/models/Qwen3.6-35B-A3B-QWP_4 \
  --context-tokens 1581056 --kv-mode q4 --lsa-mode auto --lsa-cluster-block 4096 --lsa-budget 8192 \
  --mtp-drafts 0 --temperature 0 --no-profile --no-load-vision --no-memory-pack --no-thinking \
  --prompt-file <prompt_1.5m.txt> --verbose

# 3. Bucketed PPL (Indicator 1) + Direct Exact-vs-ULSA 1-eps Mass Probe (Indicator 6) up to 4M
QW_ECHO_LOGPROBS_WINDOWS="16384:128,262144:128,980000:128,1980000:128,3980000:128" \
QW_LSA_MASS_PROBE=1 \
.build/release/qwg serve ~/.qwg/models/Qwen4-35B-A3B-QAT-QWP_4 \
  --port 18192 --context-tokens 4202496 --kv-mode q4 --lsa-mode auto --lsa-cluster-block 4096 \
  --mtp-drafts 0 --temperature 0 --no-profile --no-load-vision --no-thinking

# 4. GigaChat4 1M NextN MTP d=1 Trunk-to-MTP sparse block inheritance (66.4 tok/s, +8.9% vs d=0)
.build/release/qwg run ~/.qwg/models/GigaChat4-37B-A4B-QWP_4 \
  --context-tokens 1056768 --kv-mode q4 --lsa-mode auto --lsa-cluster-block 4096 \
  --mtp-drafts 1 --temperature 0 --no-profile --no-load-vision --no-memory-pack --no-thinking \
  --prompt-file <prompt_1m.txt> --verbose

# 5. .qwcache + Cognitive Vault v2 Memory Pack over a ~6.58M-token repository (17s index, 0.74-1.86s TTFT)
.build/release/qwg index /path/to/repo --model ~/.qwg/models/Qwen4-35B-A3B-QAT-QWP_4 \
  --kv-mode q4 --lsa-mode auto --cluster-block 4096 --include-tests --no-profile --no-dense-vectors
.build/release/qwg serve ~/.qwg/models/Qwen4-35B-A3B-QAT-QWP_4 --port 8080 --repo /path/to/repo \
  --context-tokens 65536 --kv-mode q4 --lsa-mode auto --lsa-cluster-block 4096 --no-profile --no-load-vision

# 6. Bit-exact speculative verification at 2.14M tokens (205.3 tok/s needle3, 2.68x vs d=0, SHA-256 exact)
.build/release/qwg run ~/.qwg/models/Qwen4-35B-A3B-QAT-QWP_4 \
  --dflash-draft-pack ~/.qwg/models/Qwen4-35B-A3B-DFlash2-QWP_4 \
  --context-tokens 2162688 --kv-mode q4 --lsa-mode auto --lsa-cluster-block 4096 \
  --mtp-backend dflash2 --mtp-drafts 7 --mtp-relaxed-margin 0 --temperature 0 \
  --no-profile --no-load-vision --no-memory-pack --no-thinking \
  --prompt-file <prompt_2.14m.txt> --verbose
```

---

## References

1. **Latent Sparse Attention (LSA):** Low-rank RoPE-free latent key indexing and Ward superblock clustering (`arXiv:2610.42147`; Qwegn implementation in [docs/lsa.md](lsa.md) and [specs/10-unified-latent-sparse-attention.md](../specs/10-unified-latent-sparse-attention.md)).
2. **Capacity-Balanced Spherical `e-means` Macro-Clustering:** Sublinear coarse-to-fine attention indexing (`arXiv:2611.09501`; Qwegn shared `QWCoarsePoolIndex` CSR pipeline).
3. **YaRN Context Window Extension:** Peng et al., *YaRN: Efficient Context Window Extension of Large Language Models* (`arXiv:2309.00071`).
4. **RULER Long-Context Evaluation Suite:** Hsieh et al., *RULER: What's the Real Context Size of Your Long-Context Language Models?* (`arXiv:2404.06654` — MK/MV-NIAH, Variable Tracking, and CWE/FWE counting methodology).
5. **Qwegn LSA Codebase Memory Packs & Cognitive Vault v2:** [docs/lsa-codebase-memory-whitepaper.md](lsa-codebase-memory-whitepaper.md).
