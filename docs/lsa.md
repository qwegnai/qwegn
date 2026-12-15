# Latent Sparse Attention (LSA), Capacity-Balanced `e-means`, NoPE MLA & 1M Context Scaling

Qwegn implements a general, model-agnostic **Latent Sparse Attention (LSA)** subsystem (`QWLSAOperator`) and **Capacity-Balanced Spherical `e-means` Macro-Clustering** (`QWCoarsePoolIndex`, `arXiv:2611.09501`) that scale full-attention, QSA, and NoPE MLA layers up to **1,048,576 (1M) tokens** on a single Apple Silicon Mac without model retraining.

<p align="center">
  <img src="../assets/qwegn_lsa_emeans_overview.svg" alt="Qwegn 64K to 1M Long-Context Scaling Overview: Without LSA vs Capability-Routed ULSA and e-means" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_qwen36_35b_a3b.svg" alt="Qwegn LSA & e-means vs Dense scaling, 64K to 1M tokens: Qwen3.6-35B-A3B" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_qwen38_27b.svg" alt="Qwegn LSA & e-means vs Dense scaling, 64K to 1M tokens: Qwen3.8-27B" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_qwen4_35b_a3b.svg" alt="Qwegn Native QSA vs e-means-4096 scaling, 64K to 1M tokens: Qwen4-35B-A3B-QAT" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_flash_next.svg" alt="Qwegn Native QSA vs e-means-4096 scaling, 64K to 1M tokens: Qwen3.8-Flash-Next" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_gigachat4_37b_a4b.svg" alt="Qwegn MLA-DSA Flat vs e-means and NextN MTP inheritance scaling, 64K to 524K tokens: GigaChat4-37B-A4B" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_inkling2_mini.svg" alt="Qwegn Full-Slice Q4 MH LSA & fastT4 vs Dense scaling, 64K to 1M tokens: Inkling-2-Mini" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_apex_35b_v1.svg" alt="Qwegn LSA & e-means vs Dense scaling, 64K to 1M tokens: Apex-35B-V1.0" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_glm53_flash.svg" alt="Qwegn NoPE MLA exactFlat vs e-means scaling, 16K to 1M tokens: GLM-5.3-Flash 321B SHVQ" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_sensenova_loop_9b.svg" alt="Qwegn LSA vs Dense scaling, 64K to 1M tokens: SenseNova-Loop-9B" width="100%">
</p>

## How Qwegn ULSA, Capacity-Balanced `e-means`, Full-Slice MH Direct & NextN Inheritance Work

All sparse attention routing dispatches strictly on loaded `QWModelGeometry` capability structs via `QWLSAConfig.resolvingRuntimeStrategy` (see [specs/10-unified-latent-sparse-attention.md](../specs/10-unified-latent-sparse-attention.md)):

1. **Low-Rank RoPE-Free Index Projections (`qwg_lsa_index_prep`):** Projects post-RMSNorm unrotated Q/K slices (`rotaryDims..<headDim` on partial-RoPE models, or full `headDim` on standard GQA models) into a compact $d_{\text{idx}} = 64$ latent index space using either an offline `.qlsa` sidecar or zero-config in-memory **Weight-SVD** synthesized at load time from each layer's quantized `wq`/`wk` weights.
2. **4-Token Key Pooling & Dynamic Threadgroup Ward Clustering (`qwg_lsa_pool_keys` + `qwg_lsa_ward_cluster_512`):** Every 4 tokens are mean-pooled and L2-normalized. In `Ward-512` mode (`--lsa-cluster-block 512`), every completed 512-token superblock (128 pooled blocks) is partitioned on-GPU into **64 variable-size semantic buckets** (hard cap $\le 16$ tokens / 4 blocks per bucket) via greedy Ward's minimum-variance hierarchical clustering (`16.5 B/token/layer` total cache footprint).
3. **Capacity-Balanced Spherical `e-means` Macro-Clustering (`QWCoarsePoolIndex`, `--lsa-cluster-block 4096` / `QW_MLA_EMEANS=1`, `arXiv:2611.09501`):** For high-dimensional QSA (`Qwen4-35B-A3B-QAT`, `Qwen3.8-Flash-Next`), MLA-DSA (`GigaChat4-37B-A4B`, `GLM-5.3-Flash`), and `>= 64K` `--lsa-mode auto` low-KV GQA, every completed **4,096-token macro-block** (`1,024` 4-token pool blocks) is partitioned into **64 capacity-balanced spherical macro-clusters** (`16,384` centroids at `1M` — **`8×` fewer than `Ward-512` and `16×` fewer than `262,144` raw pool blocks**). Stage 1 scores macro-centroids and deterministically expands top clusters via single-TG `qwg_emeans_collect` (`<= 14,336` candidates), falling back on-device to exact flat Top-$K$ whenever `candState.overflow` triggers and bypassing Stage 1 below `41K` tokens on MLA (`< 262K` auto threshold on QSA). On `GigaChat4-37B-A4B` (`poolShift = 0` single-token DSA blocks), `QW_MLA_EMEANS=1` accelerates `64K–262K` by `+63%–158%` prefill and `+21%–99%` decode, while `>= 524K` currently routes through exact split-K flat MLA-DSA because soft-bias cluster skew overflows `dsaEmeansCandCap`. *(Research note: Admissible Conical Upper-Envelope `e-means` $(M_g, r_g)$ and zero-pack Dense-MLA / MBSA / HCA proposals are specified in [specs/10](../specs/10-unified-latent-sparse-attention.md) and intentionally deferred from `Sources/` pending live paired speedup wins.)*
4. **Full-Slice Q4 Multi-Head Direct + `fastT4` Sink-Rel (`qwlsa_mh.metal` & `qwattn_sink_rel_sparse.metal`):** High-KV / Sink-Rel models (`kvHeads > 4 || hasSinkRel`, such as `Inkling-2-Mini`) route automatically to sink-calibrated Full-Slice Q4 Multi-Head Direct scoring with adaptive budget (`k = 2K -> 4K -> 8K -> 16K`) and `fastT4` (`bfloat4` Q) sparse decode (`-89%` stack spill on `g17s`, `144 B -> 16 B`, `-40%` prefill `__TEXT`).
5. **Trunk-to-MTP Sparse DSA Block Inheritance (`QWMLAAttnOperator`):** For dense-only NextN MTP layers (`mtpDenseOnly && isDecoupledDSA`, e.g., `GigaChat4-37B-A4B`), the final trunk DSA layer publishes `lastIndexedSelection*` so NextN MTP inherits its sparse block list instead of paying full dense MLA attention (`+3.3%` to `+9.8%` decode over `e-means` `d=0` across `64K–262K`, `+110.2%` over flat at `262K`).
6. **4-Stage Parallel Radix Selector, M5 NAX Sparse Prefill & Speculation Backoff:** `qwlsa_select.metal` selects top-$k$ blocks in **0.039 ms** at 64K and **0.062 ms** at 1M while retaining sink block 0 and the 512-token local window; `qwattn_paged_sparse.metal` executes NAX sparse prefill and split-K decode over `f16`/`q8`/`q4` paged KV; `QWSpeculationBackoff` adapts speculative depth at `>= 131K` when rolling acceptance falls below `0.35`.

## Measured Scaling Across Attention Paradigms (64K → 1M Tokens, 3-Needle Haystack)

Fresh `Qwegn v0.53.0` release sweep (`69/69` runs, `100%` `3/3` passkey recall, `0` steady-state GPU allocations) on an idle Apple M5 Max (`Mac17,6`, 128 GB Unified Memory, 40-core Apple10 NAX GPU, 585 GB/s DRAM, `--kv-mode q4 --temperature 0 --no-profile --no-load-vision`, 3 hidden passkeys at 10%, 50%, and 90% document depth). All rows use matched serial `--mtp-drafts 0` (`d=0`) except explicit `MTP d=1` (`GigaChat4`) and `DSpark d=3` (`Inkling-2`) columns; historical `v0.17` rows (`Apex-35B`, `GLM-5.3-Flash`, `SenseNova-Loop-9B`) are marked with `*`:

| Model | Context | Without LSA (Prefill / Decode) | LSA `Ward-512` / `MH-Q4` (Prefill / Decode) | **`e-means-4096` / Spec (Prefill / Decode)** | Memory (`RSS` / `UMA`) | Needle (`3/3`) | Headline Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Qwen3.6-35B-A3B-QWP_4`** | 64K (`59.6K`) | `3,097.0 / 101.8` | **`6,217.4 / 127.9`** (`9.6 s`) | `5,830.2 / 125.4` (`10.2 s`) | `21.8 GiB` | **`3/3`** all | **`2.01×` prefill · `1.26×` decode vs Dense** |
| *(40L MoE: 10 GQA + 30 GDN,* | 160K (`149.2K`) | `1,219.2 / 69.1` | **`6,154.0 / 126.2`** (`24.3 s`) | `5,814.3 / 120.7` (`25.7 s`) | `22.4 GiB` | **`3/3`** all | **`5.05×` prefill · `1.83×` decode vs Dense** |
| *`d_idx=64`, `d=0`)* | 262K (`240.3K`) | `618.5 / 52.8` | **`6,096.5 / 126.8`** (`39.4 s`) | `5,820.8 / 120.2` (`41.3 s`) | `23.1 GiB` | **`3/3`** all | **`9.86×` prefill · `2.40×` decode vs Dense** |
| | 524K (`482.2K`) | `290.6 / 36.5` | **`6,035.1 / 124.2`** (`79.9 s`) | `5,809.4 / 110.1` (`83.0 s`) | `24.7 GiB` | **`3/3`** all | **`20.77×` prefill · `3.41×` decode vs Dense** |
| | **1M (`968.2K`)** | — | **`6,033.3 / 120.9`** (`160.5 s`) | `5,772.8 / 105.2` (`167.7 s`) | **`28.0 / 27.8 GiB`** | **`3/3`** all | **`6,033 / 120.9` @1M (`Ward`) · `-190 MiB` (`e-means`)** |
| **`Qwen3.8-27B-QWP_4`** | 64K (`59.6K`) | `626.5 / 26.0` | `865.1 /` **`29.4`** (`68.9 s`) | **`875.8`** `/ 28.9` (`68.1 s`) | `18.6 GiB` | **`3/3`** all | **`1.40×` prefill (`e-means`) · `1.13×` decode (`Ward`)** |
| *(64L Dense Hybrid:* | 160K (`149.2K`) | `460.4 / 22.1` | `875.3 /` **`29.5`** (`170.5 s`) | **`875.8`** `/ 28.7` (`170.4 s`) | `20.3 GiB` | **`3/3`** all | **`1.90×` prefill · `1.33×` decode vs Dense** |
| *16 GQA + 48 GDN, `d=0`)* | 262K (`240.3K`) | `354.9 / 18.7` | **`880.1 / 29.5`** (`273.0 s`) | `871.8 / 28.5` (`275.6 s`) | `22.1 GiB` | **`3/3`** all | **`2.48×` prefill · `1.57×` decode vs Dense** |
| | 524K (`482.2K`) | — | **`879.0 / 29.3`** (`548.5 s`) | `870.5 / 27.7` (`553.9 s`) | `26.8 GiB` | **`3/3`** all | **Flat `879 / 29.3` across 8× context** |
| | **1M (`968.2K`)** | — | **`877.4 / 29.0`** (`1,103.5 s`) | `864.5 / 26.8` (`1,120.0 s`) | **`36.0 / 35.8 GiB`** | **`3/3`** all | **Flat `877 / 29.0` @1M · `-236 MiB` (`e-means`)** |
| **`Qwen4-35B-A3B-QAT-QWP_4`** | 64K (`59.6K`) | **`4,941.6 / 112.6`** *(QSA)* | — | `3,983.2 / 108.7` (`15.0 s`) | `37.7 GiB` UMA | **`3/3`** all | Flat QSA fastest below `262K` auto threshold |
| *(40L MoE: 10 QSA + 30 GDN,* | 160K (`149.2K`) | **`3,789.5`** `/ 99.9` *(QSA)* | — | `3,632.7 /` **`105.1`** (`41.1 s`) | `38.6 GiB` UMA | **`3/3`** all | **`+5.1%` decode (`e-means` crossover)** |
| *GPU `VQ2` PLE, `d=0`)* | 262K (`240.3K`) | `3,028.8 / 61.4` *(QSA)* | — | **`3,416.0 / 101.6`** (`70.4 s`) | `39.5 GiB` UMA | **`3/3`** all | **`+12.8%` prefill · `+65.4%` decode vs Flat QSA** |
| | 524K (`482.2K`) | `2,683.1 / 71.2` *(QSA)* | — | **`3,349.8 / 97.2`** (`143.9 s`) | `42.1 GiB` UMA | **`3/3`** all | **`+24.8%` prefill · `+36.5%` decode vs Flat QSA** |
| | **1M (`968.2K`)** | `2,010.5 / 49.8` (`481.6 s`) | — | **`3,190.3 / 88.8`** (`303.5 s`) | **`47.2 GiB`** (`19.1` dyn) | **`3/3`** all | **`+58.7%` prefill (`-3.0m` TTFT) · `+78.4%` decode** |
| **`Qwen3.8-Flash-Next-QWP-Mixed`** | 64K (`59.6K`) | **`2,587.0 / 55.7`** *(QSA)* | — | `2,468.2 / 55.4` (`24.2 s`) | `79.4 GiB` plan | **`3/3`** all | Flat QSA fastest at `64K` (`d=0`) |
| *(48L MoE: 12 QSA + 36 GDN,* | 160K (`149.2K`) | **`2,416.1`** `/ 51.3` *(QSA)* | — | `2,267.4 /` **`53.6`** (`65.8 s`) | `80.4 GiB` plan | **`3/3`** all | **`+4.5%` decode (`e-means` vs Flat QSA)** |
| *`VQ2` PLE, `d=0`)* | 262K (`240.3K`) | **`2,253.5`** `/ 48.2` *(QSA)* | — | `2,203.4 /` **`52.2`** (`109.1 s`) | `81.5 GiB` plan | **`3/3`** all | **`+8.4%` decode (`e-means` vs Flat QSA)** |
| | 524K† (`482.2K`) | `1,942.6 / 41.8` *(QSA)* | — | **`2,116.5 / 51.3`** (`227.8 s`) | `79.2 GiB` arena† | **`3/3`** all | **`+9.0%` prefill · `+22.7%` decode vs Flat QSA** |
| | **1M† (`968.2K`)** | `1,527.7 / 31.7` (`633.7 s`) | — | **`2,005.9 / 49.2`** (`482.7 s`) | **`85.0 GiB`**† (`22.5` dyn) | **`3/3`** all | **`+31.3%` prefill (`-2.5m` TTFT) · `+55.3%` decode** |
| **`GigaChat4-37B-A4B-QWP_4`** | 64K (`63.7K`) | `1,750.7 / 72.5` *(Flat)* | **`2,854.7`** `/ 87.9` *(`e-means d=0`)* | `2,570.6 /` **`90.8`** *(`MTP d=1`)* | `22.0 GiB` | **`3/3`** all | **`+63.1%` prefill · `+25.2%` `MTP d=1` decode** |
| *(32L MoE: 8 MLA-DSA + 24 GDN,* | 160K (`159.5K`) | `883.3 / 52.8` *(Flat)* | **`2,275.9`** `/ 84.6` *(`e-means d=0`)* | `2,113.1 /` **`92.9`** *(`MTP d=1`)* | `22.6 GiB` | **`3/3`** all | **`+157.7%` prefill · `+76.0%` `MTP d=1` (`+9.8%` vs `d=0`)** |
| *Trunk->MTP Inheritance)* | 262K (`256.9K`) | `594.3 / 40.9` *(Flat)* | **`1,316.3`** `/ 81.3` *(`e-means d=0`)* | `1,228.6 /` **`85.9`** *(`MTP d=1`)* | `23.1 GiB` | **`3/3`** all | **`+121.5%` prefill · `+110.2%` `MTP d=1` decode** |
| | 524K (`515.4K`) | **`313.5 / 25.5`** *(Flat)* | — *(Flat Split-K fallback)* | — | `24.2 GiB` | **`3/3`** | Clean exact Split-K MLA-DSA to `524K` (`0` allocs) |
| **`Inkling-2-Mini-QWP-Mixed-Fast`** | 64K (`63.7K`) | `2,346.0 / 46.9` | **`2,966.9 / 57.2`** *(`Q4 MH d=0`)* | `2,676.5 / 55.6` *(`DSpark d=3`)* | `14.0 GiB` | **`3/3`** all | **`1.26×` prefill · `1.22×` decode vs Dense** |
| *(48-visit Looped Sink-Rel GQA,* | 160K (`159.5K`) | `1,818.7 / 31.7` | **`2,900.0 / 54.7`** *(`Q4 MH d=0`)* | `2,558.1 / 51.3` *(`DSpark d=3`)* | `14.8 GiB` | **`3/3`** all | **`1.59×` prefill · `1.73×` decode vs Dense** |
| *Full-Slice Q4 MH + `fastT4`)* | 262K (`256.8K`) | `1,395.1 / 24.0` | **`2,567.3`** `/ 52.8` *(`Q4 MH d=0`)* | `2,504.7 /` **`55.2`** *(`DSpark d=3`)* | `15.8 / 18.1 GiB` | **`3/3`** all | **`1.84×` prefill · `2.30×` `d=3` decode (`2.20×` `d=0`)** |
| | 524K (`515.4K`) | — | **`2,591.2 / 50.6`** *(`Q4 MH d=0`)* | `2,408.1 / 43.3` *(`DSpark d=3`)* | `16.8 / 19.1 GiB` | **`3/3`** all | **`2,591 / 50.6` @524K (`198.9 s` TTFT)** |
| | **1M (`1,034.9K`)** | — | **`2,298.0 / 40.9`** (`450.4 s`) | — | **`21.8 GiB`** | **`3/3`** | **`2,298 / 40.9` @1M (`7.5m` TTFT, `21.8 GiB`)** |
| **`Apex-35B-V1.0-QWP_4`* | **1M (`1,040.0K`)** | `583.1 / 42.5` *(@256K)* | **`5,491.2 / 100.9`** (`189.4 s`) | `5,325.4 / 89.0` (`195.3 s`) | `29.0 / 28.8 GiB` | **`3/3`** all | **`9.79×` pre / `3.16×` dec @256K (`Ward`)** |
| **`GLM-5.3-Flash-QWP-Mixed`* | 242.5K (`1M` ready) | `721.4 / 44.0` *(`exactFlat`)* | — *(Key-Pool(4) Native)* | **`743.0 / 45.0`** (`326.3 s`) | `106.5 GiB` | **`3/3`** | **`+3.0%` pre / `+2.2%` dec (`QW_MLA_EMEANS=1`)** |
| **`SenseNova-Loop-9B-Preview`* | **1M (`1,040K`)** | `568 / 38.6` *(@262K)* | **`1,476 / 46.5`** (`702.9 s`) | — | `24.9 GiB` | **`3/3`** | **`2.83×` pre / `1.82×` dec @262K (`0` allocs)** |

*†`Qwen3.8-Flash-Next` at `524K` and `1M` uses `--stream-ngrams` (`-27.30 GiB` GPU PLE streamed from NVMe; arena reserved `84.97 GiB` / dynamic non-mmap RSS `22.49 GiB` at `1M`).*
*\*Historical `v0.17` baseline rows measured with default MTP on.*

> **Why ULSA & `e-means` sustain 100% (`3/3`) Multi-Needle Fidelity to 1M Tokens:** Restricting softmax to sink tokens (`0..3`), top-$k$ highest-similarity blocks, and the local sliding window eliminates hundreds of thousands of distractor tokens under YaRN scaling. Every single one of the `69/69` runs across GQA, QSA, MLA-DSA, and Looped Sink-Rel recovered all `3/3` exact passkeys with `0` steady-state GPU allocations.

### Beyond 1M Tokens (`1M → 4.28M` Extrapolation & `8M–16M` Physical UMA Ceilings)

For a full 6-indicator scientific evaluation past `1M` tokens — position-bucketed PPL stability, adversarial `MK/MV-NIAH`, 3-hop Variable Tracking, Temporal Overwrite ("Latest Wins"), Distributed Counting (`k = 2K → 8K` ablation), direct `1 - ε` exact-vs-ULSA softmax mass probes, bounded `Law 32` 2-level coarse-tree spike results, and head-to-head `.qwcache` + Cognitive Vault v2 Memory Pack benchmarks over a `~6.58M`-token codebase — see the [**Beyond-1M ULSA Whitepaper**](beyond-1m-ulsa-whitepaper.md):
- **Physical `128 GB` UMA Ceilings (`q4` KV, `0` allocs):** `GigaChat4` **`16M`** (`5,248 B/tok`), `Qwen3.6` **`14M`** (`5,440 B/tok`), `Inkling-2-Mini` **`10M`** (`8,704 B/tok`), `Qwen4-QAT` **`8M`** (`10,016 B/tok`, auto-streamed PLE).
- **Accuracy Cliffs Past `1M`:** `Qwen4-QAT` sustains `8/8` MK-NIAH, `2/2` 3-hop VT, and `2/2` overwrite through `2.09M` (`2×` YaRN) and `2/2` VT / `6/8` MK / `82.9%` `top-1` / `PPL = 1.322` at `4.20M` (`65.2 tok/s`); RoPE-free `Inkling-2-Mini` shows `0.0000` NLL drift (`1M → 2M`), `95.2%` `top-1` at `1.81M`, and `8/8` MK-NIAH at `4.28M`; `Qwen3.6` holds flat `5,604 tok/s` prefill at `4.20M` and rescues `1M`/`1.5M` retrieval via `--lsa-budget 8192`; `GigaChat4` accelerates `+8.9%` at `1M` via NextN MTP `d=1` (`66.4 tok/s`) before hitting a `-58.9 pp` `top-1` cliff at `1.5M` (`48×` YaRN, masked in local PPL by 24 GDN layers).
- **ULSA Extrapolation vs Memory Packs (`~6.58M`-Token Codebase):** `.qwcache` + Vault v2 cuts per-turn tokens `-99.45%` (`35.6K` vs `4.20M`), accelerates TTFT **`430×–2,090×`** (`0.74–2.38 s` vs `749–2,459 s`), achieves `6/6` (`100%`) recall + live `<|memory_delta|>` overwrites (`2/3` bare exact on `Qwen4` and `Inkling-2`; `Qwen3.6` read `CURRENT-4260` before hitting the `200`-token cap), and runs `+75%–100%` faster serial decode.

### Long-Context Speculative Verification (`4K → 2.14M`, `Qwen4-35B-A3B-QAT` + `DFlash-2`)

To keep speculative verification fast across `64K–2.14M` contexts, Qwegn combines **`1×`-read `M`-row tiled QSA selectors** (`qwg_qsa_scores_tiled`, `qwg_emeans_qsa_score_coarse_fp32_tiled`, `heads == 4` `emeans_qsa_relu_dot`), **Apple10 NAX pairwise (`G=2`) exact masked shared-KV Split-K QSA verify** (`qwg_qsa_union_merge_g2` + `qwg_attn_sparse_gated_nax_union_g2_split_{f32,f16,q8,q4}`, capability-gated at `pos0 >= 16,384` with 64-bit offsets), **`O(1)` committed-only 4-gram `QWSuffixCopyIndex` PLD** across `64K–2M+`, and active-`e-means` `QWMoECostDraftPolicy` calibration (see [specs/08](../specs/08-agentic-speculation-and-radix-scheduling.md) and [specs/10](../specs/10-unified-latent-sparse-attention.md)).

<p align="center">
  <img src="../assets/qwegn_qsa_spec_verify_qwen4.svg" alt="Qwegn Qwen4-35B-A3B-QAT + DFlash-2 Long-Context Speculative Verification Scaling (4K to 2.14M Tokens)" width="100%">
</p>

Quiet-GPU 2-round alternating paired A/B (`--kv-mode q4 --temperature 0 --no-profile --no-load-vision --mtp-backend dflash2 --mtp-drafts 7 --mtp-relaxed-margin 0`, `0` steady-state GPU allocations, `0` post-freeze PSOs) on Apple M5 Max (`Mac17,6`):

| Rung (`Prompt Tok`) | Workload | Prefill (`tok/s`, TTFT) | Serial `d=0` | **`DFlash-2` Decode (`tok/s`, `vs d=0`)** | UMA Plan / Dyn RSS | Fidelity & Parity |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`4K`** (`3.7K–3.8K`) | `code512` / `needle3` | `5,826.1` (`0.6 s`) / `5,709.0` | `123.3` / `119.7` | **`199.7`** (`1.62×`) / **`274.2`** (`2.29×`, `5.50/rnd`) | `36.9 / 8.9 GiB` | `100%` SHA-256 vs `v0.54.0` (`-0.42% / -0.28%`), **`3/3`** |
| **`64K`** (`82.1K`) | `code512` / `needle3` | `4,252.8` (`19.3 s`) / `4,254.9` | `117.2` / `106.0` | `162.4` (`1.39×`) / **`206.7`** (`1.95×`, `5.00/rnd`) | `37.8 / 9.9 GiB` | `needle3` **`3/3`** & `100%` SHA-256; `T=0.6` seeded exact |
| **`262K`** (`295.5K`) | `code512` / `needle3` | **`3,976.1`** (`74.3 s`) | `105.7` / `103.8` | **`180.3`** (`1.71×`) / **`236.0`** (`2.27×`, `5.00/rnd`) | `39.7 / 11.8 GiB` | **`3/3`** & `100%` SHA-256 (`needle3`) |
| | `verbatim` (`O(1)` PLD) | **`3,868.4`** (`76.4 s`) | `104.4` | **`356.2`** (**`3.41×`** · **`8.00/rnd`**) | `39.7 / 11.8 GiB` | **`100%`** exact verbatim SHA-256 |
| **`524K`** (`585.6K`) | `code512` / `needle3` | **`3,703.1`** (`158.1 s`) | `96.2` / `95.4` | **`137.8`** (`1.43×`) / **`230.5`** (`2.42×`, `5.50/rnd`) | `42.3 / 14.4 GiB` | **`3/3`** & `100%` SHA-256 (`needle3`) |
| **`1M`** (`1.08M`) | `code512` / `needle3` | **`3,442.6`** (`312.4 s`) | `90.4` / `86.6` | `134.4` (`1.49×`) / **`228.7`** (`2.64×`, `5.50/rnd`) | `46.9 / 19.0 GiB` | **`3/3`** & `100%` SHA-256 (`needle3`) |
| | `verbatim` (`O(1)` PLD) | **`3,480.5`** (`309.0 s`) | `88.9` | **`328.5`** (**`3.69×`** · **`7.47/rnd`**) | `46.9 / 19.0 GiB` | **`100%`** exact verbatim SHA-256 |
| **`1.5M`** (`1.53M`) | `code512` / `needle3` | **`3,318.0`** (`461.5 s`) | `83.4` / `82.0` | `108.7` (`1.30×`) / **`219.1`** (`2.67×`, `5.50/rnd`) | `51.8 / 24.0 GiB` | **`3/3`** & `100%` SHA-256 (`needle3`) |
| **`2M`** (`2.14M`) | `code512` / `needle3` | **`3,131.6`** (`682.8 s`) | `80.2` / `76.6` | `124.6` (`1.55×`) / **`205.3`** (**`2.68×`**, `5.50/rnd`) | `56.7 / 28.9 GiB` | **`3/3`** & `100%` SHA-256 (`needle3`) |

*Paired A/B vs `v0.54.0` (`a467d198`):* `needle3` **`+11.9%` (`262K`) → `+39.9%` (`2.14M`)** and `verbatim` **`+99.6%` (`262K`) / `+92.7%` (`1M`)** (`100%` SHA-256 exact); `e-means` prefill **`+5.1%` to `+6.1%`** (`-19.1 s` @`1M`, `-40.8 s` @`2.14M`); open-ended `code512` (`master → cand`): `4K` `-0.42%`, `64K` `168.1 → 162.4` (`-3.40%`), `262K` `165.6 → 180.3` (`+8.91%`), `524K` `130.8 → 137.8` (`+5.34%`), `1M` `137.4 → 134.4` (`-2.13%`, faster `19.5 → 19.1 ms/rnd`), `1.5M` `125.4 → 108.7` (`-13.31%`, non-det phrasing), `2.14M` `131.7 → 124.6` (`-5.39%`, matched `21.1 → 21.0 ms/rnd`). Live `QWServer` `Law 28` QA (`S1–S9`, `context=90,112`): `9/9 PASS` (`0` server errors). `llmprobe Code-10`: **`10/10 (100%)`** (`HumanEval 5/5`, `MBPP 5/5`, `201.9–275.1 tok/s` e2e HTTP).

## LSA Usage Manual

### 1. Zero-Config CLI Usage (`run`, `repl`, `serve`)

LSA works out of the box on any model pack with `--lsa-mode auto` (uses `<pack>/model.qlsa` if present, otherwise synthesizes Weight-SVD projections on load; pass `--lsa-cluster-block 4096` to switch from `Ward-512` to capacity-balanced `e-means` macro-clustering, or `--lsa-mode qsa-cluster --lsa-cluster-block 4096` on `Qwen3.8-Flash-Next` at `>= 524K` tokens):

```bash
# 1. Qwen3.6-35B-A3B at 1M context with LSA Ward-512 (6,033 / 120.9 tok/s serial, 160.5 s TTFT)
.build/release/qwg serve ~/.qwg/models/Qwen3.6-35B-A3B-QWP_4 \
  --context-tokens 1048576 --kv-mode q4 --lsa-mode auto --lsa-budget 2048 --lsa-cluster-block 512 --no-lazy

# 2. Qwen4-35B-A3B-QAT at 1M context with e-means-4096 (3,190 / 88.8 tok/s serial, +58.7% pre / +78.4% dec)
.build/release/qwg serve ~/.qwg/models/Qwen4-35B-A3B-QAT-QWP_4 \
  --context-tokens 1048576 --kv-mode q4 --lsa-mode qsa-cluster --lsa-cluster-block 4096 --no-lazy

# 3. Qwen3.8-Flash-Next at 1M context with e-means-4096 + NVMe PLE (2,006 / 49.2 tok/s serial, +55.3% dec)
.build/release/qwg serve ~/.qwg/models/Qwen3.8-Flash-Next-QWP-Mixed \
  --context-tokens 1048576 --kv-mode q4 --lsa-mode qsa-cluster --lsa-cluster-block 4096 --stream-ngrams --no-lazy
```

| LSA Mode (`--lsa-mode`) | Behavior | Best For |
| :--- | :--- | :--- |
| `auto` *(recommended)* | Capability-routed via `QWLSAConfig.resolvingRuntimeStrategy`: routes low-KV GQA (`kvHeads <= 4 && !hasSinkRel`) to Rank-64 Weight-SVD (auto-promoting to `e-means-4096` at `>= 64K`), routes high-KV/Sink-Rel GQA (`kvHeads > 4 || hasSinkRel`) to Full-Slice Q4 Multi-Head Direct + `adaptiveBudget`, keeps native QSA below `262K` (auto `e-means-4096` at `>= 262K`), and inherits last-trunk sparse DSA blocks on dense-only NextN MTP (`GigaChat4`). | All models (`Ward-512` `< 64K`, `e-means-4096` `>= 64K` on low-KV GQA) |
| `svd` | Forces training-free Rank-64 Weight-SVD synthesized from pack or safetensors weights (skipping `.qlsa` sidecars) and preserves explicit `--lsa-cluster-block` without Multi-Head Direct override. | Explicit `Ward-512` / `e-means-4096` SVD runs |
| `sidecar` | Requires a precomputed `model.qlsa` (`QLSA0001`) sidecar file (auto-detected in `<pack>/model.qlsa` or via `--lsa-sidecar-path`). | Instant load & calibrated/distilled projections |
| `qsa-cluster` | Replaces flat QSA block scoring on QSA models (`Qwen4-35B-A3B-QAT`, `Qwen3.8-Flash-Next`) with hierarchical macro-clustered selection (`--lsa-cluster-block 4096` `e-means` default). | QSA models at `262K–1M` tokens (`+31%–59%` prefill, `+55%–78%` decode) |
| `off` | Disables LSA (runs standard dense attention or native QSA). | Short-context baselines |

### 2. Offline `.qlsa` Sidecar Utility (`Scripts/convert_lsa_sidecar.py`)

To precompute a `model.qlsa` (`QLSA0001`) sidecar for instant load and automatic detection by `qwg` and `qwg-menu`:

```bash
# 1. Training-free Weight-SVD sidecar (fastest, works directly on any .qwp pack or HF directory)
python3 Scripts/convert_lsa_sidecar.py \
  --pack ~/.qwg/models/Qwen3.6-35B-A3B-QWP_4 \
  --method svd \
  --index-dim 64

# 2. Calibration-set PCA or teacher-student KL distillation (optional)
python3 Scripts/convert_lsa_sidecar.py \
  --pack ~/.qwg/models/Qwen3.8-27B-QWP_4 \
  --method pca \
  --calib-prompts calib.jsonl \
  --index-dim 64
```

The engine automatically detects `<model_pack>/model.qlsa` (and verifies its `geometry_digest_v2` against `config.json`).

### 3. Menu Bar App (`qwg-menu`) Per-Model Settings

Open **Settings (`⌘,`)** in `qwg-menu` under **Memory & Context → Latent Sparse Attention (LSA)**:
- Select **LSA Mode** (`Auto`, `Weight-SVD`, `Sidecar (.qlsa)`, `QSA Cluster`, or `Off`), **Retrieval Budget** (`512–8192` tokens), and **Cluster Superblock** (`256 / 512 / 1024 / 4,096 (e-means)`).
- View live `.qlsa` sidecar detection status or click **"Build `.qlsa` (SVD)"** to generate `<model>/model.qlsa` in one click.
- All LSA settings are persisted **per model** in `~/.qwg/profiles/<model>.json`.

### 4. Unified Codebase & Knowledge Memory Packs (`qwg index` + `<repo>/.qwg/*.qwcache`)

Building on **Latent Sparse Attention** (`arXiv:2610.42147`), Qwegn supports precomputing an entire code repository or documentation tree into a persistent, pinned **Tier-0 Base Memory Pack** (`<root>/.qwg/manifest.json` + `<root>/.qwg/<pack>_<model>_<kv>.qwcache`) that sits underneath the per-session LRU prefix cache (`~/.qwg/cache/*.qwcache`). Full architectural analysis, comparisons against Vector RAG and Stanford SNAP Memorilla (`arXiv:2610.21375`), and experimental verification are detailed in the [**LSA Codebase Memory Whitepaper**](lsa-codebase-memory-whitepaper.md).

<p align="center">
  <img src="../assets/qwegn_memory_pack_architecture.svg" alt="Qwegn Memory Pack Architecture and Paradigm Comparison" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_memory_pack_experiments.svg" alt="Qwegn Memory Pack Live Experimental Benchmarks" width="100%">
</p>

#### Measured 3-Pack Repository Memory Pack Sweep (`1,055`-File Repo, `32.8K` Cortex + Vault v2 + `DFlash-2`)

Matched quiet-GPU `qwg index` + `qwg serve` HTTP & CLI (`qwg run --repo`) measurements on a `1,055`-file snapshot of this repository (`16–18` Resident Cortex files + `1,037–1,039` Vault v2 files, `kv=q4`, `--lsa-mode auto`, `--temperature 0`, `0` server errors, `0` CLI steady GPU allocs):

| Model Pack | `.qwcache` Artifact (`Build`) | Cold vs Warm HTTP TTFT (`CLI --repo`) | Vault v1 → v2 Delta Tokens & TTFT (`100%` Symbol Hit) | Live `<memory_delta>` TTFT (`100%` Edit Recall) | Mounted `.qwcache` + Spec Decode (`100%` Cortex Hit) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.6-35B-A3B-QWP_4`** | `266.2 MiB` (`15.4 s`) · `32,792` tok | `4.78 s →` **`0.58 s` (`8.3×`)** · CLI `0.53 s` (`124.6 tok/s`) | `8,511 →` **`2,645` (`-68.9%`)** · `1.71 →` **`0.57 s` (`2.97×`)** | **`2.25 s`** (`32,792` hit) | **MTP `d=1`:** **`172.1 tok/s`** (`88.0%`, `1.88/rnd`) |
| **`Qwen4-35B-A3B-QAT-QWP_4`** | `361.7 MiB` (`14.7 s`) · `32,805` tok | `5.97 s →` **`0.68 s` (`8.8×`)** · CLI `0.72 s` (`109.1 tok/s`) | `8,522 →` **`2,656` (`-68.8%`)** · `2.16 →` **`0.77 s` (`2.81×`)** | **`2.09 s`** (`35,632` T1 hit) | **`DFlash-2 d=7`:** T1 `134.9` · T2 **`172.9 tok/s`** (`60.1%`, `2.93/rnd`) |
| **`Inkling-2-Mini-QWP-Mixed-Fast`** | `432.8 MiB` (`23.3 s`) · `32,769` tok | `11.85 s →` **`1.18 s` (`10.0×`)** · CLI `1.17 s` (`55.6 tok/s`) | `9,617 →` **`2,842` (`-70.4%`)** · `3.47 →` **`1.24 s` (`2.79×`)** | **`3.35 s`** (`36,003` T1 hit) | **`DFlash-2 d=7`:** T1 **`60.3`** (`49.4%`) · T2 `59.6 tok/s` (`53.3%`) |

*Note: Warm HTTP turns include `~2.5K` turn/envelope suffix tokens above the `32.8K` Cortex; pure `+48`-token Cortex hits reach `0.12–0.24 s` (`54.4×–74.3×`, see [whitepaper](lsa-codebase-memory-whitepaper.md)).*

#### Step-by-Step Usage Manual

```bash
# 1. Build a repository LSA memory pack offline (or auto-delegate to a running `qwg serve` daemon when locked;
#    automatically reads kvMode from ~/.qwg/profiles/<model>.json, fallback: q4)
.build/release/qwg index /path/to/repo \
  --model ~/.qwg/models/Qwen3.8-Flash-Next-QWP-Mixed \
  --max-tokens 65536

# 2. Interactive REPL inside the repository (auto-discovers .qwg/manifest.json)
cd /path/to/repo && .build/release/qwg repl --model Qwen3.8-Flash-Next-QWP-Mixed
# Inside REPL:
#   /memory                 -> inspect mounted repoId, commit, token count, enforced kvMode, and git delta
#   /memory unmount         -> detach active repository memory pack
#   /memory mount /path     -> mount another repository's .qwg/manifest.json
#   /cache                  -> inspect warm RAM and cold SSD cache residency

# 3. Single-shot CLI query with mounted repository memory (--no-memory-pack to bypass)
.build/release/qwg run ~/.qwg/models/Qwen3.6-35B-A3B-QWP_4 \
  --repo /path/to/repo \
  --prompt "Summarize AGENTS.md Law 20 and QWDashboardBuilder.build."

# 4. Coding-agent HTTP server (auto-discovers <repo>/.qwg/manifest.json from agent system prompts)
.build/release/qwg serve ~/.qwg/models/Qwen3.8-Flash-Next-QWP-Mixed --port 8080 --no-lazy

# Explicit REST inspect / live SSE index / mount / unmount for external harnesses:
curl -X POST http://127.0.0.1:8080/v1/memory/inspect \
  -H 'Content-Type: application/json' \
  -d '{"path": "/path/to/repo"}'
curl -N -X POST http://127.0.0.1:8080/v1/memory/index \
  -H 'Content-Type: application/json' \
  -d '{"path": "/path/to/repo", "kvMode": "q4", "lsaMode": "auto", "stream": true}'
curl -X POST http://127.0.0.1:8080/v1/memory/mount \
  -H 'Content-Type: application/json' \
  -d '{"path": "/path/to/repo"}'
curl -X POST http://127.0.0.1:8080/v1/memory/unmount
```

#### Core Capabilities & Guarantees

- **3-Tier Stability Ordering & 512-Token Superblock Alignment:** `qwg index` orders tracked files from most stable to most volatile (**Tier 0** Architecture/Manifests/Docs → **Tier 1** `Sources/**` sorted oldest-git-churn-first → **Tier 2** `Tests/**` & `Scripts/**` via `--include-tests`), aligns file boundaries to 512-token LSA Ward superblocks, respects `.gitignore` and `.qwgignore`, and registers `.qwg/` in `.git/info/exclude`.
- **Two-Tier Copy-On-Write (COW) Prefix Cache:** The repository `.qwcache` is mounted at token positions `0 ..< N_mem` with `isSharedBase = true` (protecting it from LRU eviction across up to 8 concurrent subagents), while session turns (`N_mem ..< N_total`) are cached in `~/.qwg/cache/*.qwcache`.
- **Zero-Rebuild Live Working-Tree Delta (`<|memory_delta|>`):** When tracked files are edited or deleted on disk after `qwg index`, Qwegn keeps `0 ..< N_mem` frozen (`100%` base cache hit), memoizes historical turn Vault v2 + delta snapshots for byte-invariant multi-turn prefix reuse, and appends active diffs inside `<|memory_delta|>` at the conversation tail.
- **Automatic `kvMode` & `lsaMode` Enforcement, `DFlash-2` Decoupling & Settings Lock:** Mounting `.qwg/manifest.json` enforces both the pack's `kvMode` (`q4` / `q8` / `f16`) and `lsaConfig` (`lsaMode` + `clusterBlockTokens`, restoring `preMountLSAConfig` on unmount) across `qwg repl`, `qwg run`, `qwg serve`, and `qwg-menu`. Drafter-less `.qwcache` packs mount cleanly across `d = 0`, `MTP`, and `DFlash-2` runtimes (`QWEngineSharedPrefix` tolerates `trunkHidden` presence mismatches; `FNPrefixCache` matches both MTP flag variants when `mtp == nil`; `QWDFlashSessionSlot.validStart = N_mem` restricts drafter attention across all 4 DFlash Metal kernels; `prefixPolicyKey` pinning guarantees `100%` Turn 1–N prefix hits), while `Inkling-2` pins `QLSADLT1` bases uniformly alongside `QWEngineDriver`.
- **Two-Tier Hierarchical LSA Cortex + Surgical Vault v2 (`QWMemoryVault`):** By default, `qwg index` packs a **`32,768`-token Resident Cortex `.qwcache`** (`~3.1%` of the 1M context window: `266.2–432.8 MiB` in `q4` across `Qwen3.6`, `Qwen4-QAT`, and `Inkling-2`) using **domain-agnostic structural depth ($\text{depth}(f) \ge 0$) and temporal stability ordering** plus a universal **`[QWG REPOSITORY CORTEX MAP]`** indexing 100% of files and declarations, while indexing all remaining files into **Vault v2** (`span_index.qidx` BM25 spans + `symbol_graph.json` 1-hop AST graph, with v1 whole-file fallback). On turns with explicit code/path intent, `QWMemoryVault.recallTurnContext` pages bounded surgical spans (`<= 96` lines, `<= 896` tokens/span, `<= 2,560` tokens total including 1-hop AST, excluding already-resident Cortex files) in `< 0.5 ms` into `<|memory_vault_recall|>` — cutting turn recall tokens **`-68.8%` to `-70.4%`** and speeding up Vault TTFT **`2.79×–2.97×`** with `100%` exact symbol recall while preserving **100% `[warm_ram]` prefix cache identity** across prior turns.
- **Live Daemon Inspection, Streaming SSE Indexing & WebUI Modal (`POST /v1/memory/inspect`, `POST /v1/memory/index`, `#modal-memory-pack`):** When `QWServer` is already running and holds `QWEngineInstanceLock`, CLI `qwg index` automatically delegates indexing over `POST /v1/memory/index` and streams progress to `stderr`. Before mounting a repository from `/ui` Chat or Settings, `/v1/memory/inspect` evaluates strict model identity (`matchingCache(..., allowFallbackToAnyModel: false)`), git commit distance (`evaluateGitStaleness`), and working-tree delta (`computeDelta`), classifying the directory as `ready`, `stale`, `wrong_model`, or `missing` and opening `#modal-memory-pack` with `Switch & Mount`, `Update & Mount`, `Mount Existing with Live Delta`, and live per-file + Metal prefill SSE indexing progress (`KV Mode`, `LSA Mode`, `Scope`, `Include Tests`).
