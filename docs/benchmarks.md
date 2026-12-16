# Benchmarks

All numbers measured with `llmprobe v0.6.16–v0.6.17` on an Apple M5 Max (`Mac17,6`, 128 GB unified memory, 40-core GPU, 585 GB/s DRAM, macOS 26+) using `--kv-mode q4 --temperature 0`. Speculative runs use Variational MTP-3 (margin 2.5, hybrid drafting; DSpine / DFlash 2 for the drafter rows; exact NextN MTP-1 for `GLM-5.3-Flash`). Standard decode is serial (`--mtp-drafts 0`). Code eval is 50 HumanEval + 50 MBPP with `--reasoning off`; `core` reasoning eval is 10 graduate-level questions (GPQA, SuperGPQA, AIME 2025, COMPSEC) at `16,384` max tokens.

Variational MTP relaxes only MTP-sourced draft rows, and only when the verifier gives the draft `p ≥ 0.2` (`--mtp-relaxed-min-prob`); context-copy drafts always verify exactly. On Flash-Next code eval this lifts margin-2.5 runs from 73–74 / 100 (14–15 runaway repetition loops) to 81–85 over 4 runs (0–1 loops), above exact MTP (79). With MTP-only relaxation, novel-text speculative decode measured 94.1 tok/s (three runs) versus 82.6 tok/s on `mlx-serve`; predictable-text decode measured 137.3 tok/s versus 159.2 tok/s. Relaxed greedy output is not bit-reproducible across runs because MTP chain depth adapts to measured round timings, so single eval runs vary by ±2–3 points.

## Qwegn Native Model Indicators

| Model pack (`~/.qwg/models`) | Architecture | Prefill (4K / 10.4K / 16K / 64K) | Cold TTFT | Warm cache TTFT | Standard decode | Speculative decode | 1M Prefill / Decode (LSA · `e-means`) | Eval / Needle (16K–1M) | 
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | 
| `GLM-5.3-Flash-QWP-Mixed` | 45L MoE (`321B`/`18B`, 288 exp, `100.63 GiB` 100% UMA resident) | **840 tok/s** @4.6K (`825` @18K, `803` unseen srv, `796` @65.7K) | 291 ms | **9 ms** (`1,348.6×`) | **41.7 tok/s** (`43.5` @1M) | **55.6 tok/s** pred (`50.1` CLI `18K`, `49.2` srv, `78.0` `B=8`, `1.98/step`) | **660.6 / 36.8 tok/s** @259K · **1M `100.47 GiB` plan / `103.01 GiB` RAM** | **291/291 API · 97.3% cap · 70/88 ag · 99.23% fid · 78/100 code (`88%` HE) · 8/10 Core-10 (`2/2` AIME25) · 3/3 needle** |
| `ERNIE-5.5-Flash-Base-QWP-Mixed` | 43L MoE (`280B`/`14B`, 512 exp Latent-MoE, `37` HCA + `6` MLA-DSA, `81.61 GiB` 100% UMA) | **1,421 tok/s** @4.4K (`1,203` unseen srv, `1,139` @17.2K, `1,024` @18.7K, `902` @147.6K) | 167 ms | **12 ms (`673.9×`)** / **0.29 s** `.qwcache` | **35.8 tok/s** (`+1.36%`) | **54.5 tok/s** pred (`53.6` srv `+5.0%` drift · `52.6` CLI ECHO `d=1`) | **480.3 / 5.04 tok/s** @296K · **1M `81.95 GiB` plan / `85.07 GiB` RAM** | **3/3 needle (`18.7K`, `147.6K`, `296K`) · 88/90% PIQA · KL `0.176` · 4/4 toggles exact** |
| `ERNIE-5.5-Flash-Preview-QWP-Mixed-Fast` / `QWP-Mixed` | 43L MoE (`280B`/`14B`, `chatv2p3`, `DSpark`, `FlashIndexer`, `77.9` / `81.6 GiB` disk) | **1,418** *(Fast)* / **1,368** *(Mixed)* @4.4K (`1,258` / `1,268` unseen srv · `1,168` / `1,203` @17.2K) | 190 / 179 ms | **8 ms (`930.4×`)** / **7 ms (`997.4×`)** | **47.4** *(Fast)* / **35.8** *(Mixed)* | **119.4** *(Fast)* / **104.8** *(Mixed)* `DSpark` (`95.2` / `85.0` JSON · `68.0` / `50.8` @65.6K) | `834` / `882 tok/s` @126K (`3/3`) · **1M `78.3` / `82.0 GiB` plan** | **291/291 API · 94.4% / 100% cap (`low`) · 100% fid · 82/100 *(Fast `low`)* / 83/100 *(Mixed)* Code · 10/10 *(Fast)* Core-10 · 9/9 QA** |
| `Ling-3.2-air-QWP-Mixed` | 42L MoE (`124B`/`5.5B`, 512 exp `n_group=8/4`, `35` KDA + `7` Direct-Q MLA, 27L ViT, `52.23 GiB` `3.41 bpw`) | **3,204 tok/s** CLI (`3,128` @4.1K, `2,934` unseen srv, `2,732` @10.4K, `2,410` @16.3K) | 87 ms | **7 ms (`540.1×`)** | **80.1 tok/s** (`+2.00%`) | **118.5 tok/s** pred (`105.4` srv `0.0%` drift · `103.1` CLI NextN · `205.4` `B=8`, `1.98/step`) | `262K` native (`595 / 45.7 tok/s` @137.4K · `51.7 GiB` RAM · `2,800 B/tok` `q4`) | **291/291 API · 100% cap (`37/37`) · 100% fid (`36/36`) · 64/88 ag · 79/100 Code · 10/10 Core-10 · 3/3 needle (`16.9K`–`137.4K`)** |
| `GLM-5.3-Flash` (`HQ4_G32_M5 + HQ3_G64`) | 45L MoE (`321B`/`18B`, `134.37 GiB` NVMe-streamed) | **858–968 tok/s** @16K (`maxResident`) | — | MLA Key-Pool(4) snapshot | **31.6 tok/s** (`44.8` GPU proxy) | **34.8 tok/s** (NextN MTP-1 · `31.1` MoE-Spec) | 1M arch ready (`1,024 B/tok/L` KV) | **100% (conformance & needle)** |
| `Qwen3.6-35B-A3B-QWP_4` | 40L MoE (256 exp, 8 act) | **6,462 tok/s** @2K (`6,316` @6.5K, `6,217` @64K) | **45–71 ms** | 5–7 ms (55×) | **148.3–155.1 tok/s** | **382.8 tok/s** serve spec (`324.3` CLI `d=5` · `182.0` serve · `173.6` CLI `d=1`) | **6,033 / 120.9 tok/s** `d=0` (`Ward` · `5,773 / 105.2` `e-means`) | **82% Code-50 (`100%` HE) · 83.3% Core-30 · 139/139 API · 3/3 needle (`16K`–`1M`)** |
| `Apex-35B-V1.0-QWP_4` | 40L MoE (`35.95B`/`3B`, 256 exp `8+1`, `22.18 GiB` + ViT) | **6,416 tok/s** @4K (`6,262` @16K, `5,810` @10.4K srv, `5,692` @64K) | **89 ms** | **28 ms (`11.5×`)** | **148.5 tok/s** (`134.6` ViT CLI) | **213.8 tok/s** pred / **178.0** serve (`174.9` CLI `d=3` · `154.3` novel) | **5,491 / 100.9 tok/s** (`Ward-512` · `5,325 / 89.0` `e-means`) | **295/295 API · 100% fid · 91.9% cap · 72/100 code (`82%` HE) · 3/3 needle (`64K`–`1M`)** |
| `Maxwell-V1-Flash-HQ8-SHVQ3D4` | 45L all-MBSA MoE (`256` exp `12+1`, `4×` mHC, `17.18 GiB` `3.84 bpw`) | **5,324 tok/s** @2K–4K (`4,664` @5.4K, `2,943` @16K, `1,620` @64K) | **96 ms** | **15 ms** (`25.8×`) | **100.4 tok/s** | **210.5 tok/s** pred / **102.3** serve (`118.1` CLI SQL, `5.49/step`) | **1,620 / 20.8 tok/s** @64K (`19.28 GiB` `q4`) | **92% HE (`23/25`) · 100% finished MMLU-Pro · 139/139 API · 3/3 needle (`16K`–`64K`) · KL `0.0055`** |
| `GigaChat4-37B-A4B-QWP_4` (`+ MLA DFlash2`) | 32L MoE (`37.59B`/`4B`, `24` GDN + `8` MLA-DSA, `192` exp `8+1`, `20.34 + 0.45 GiB`) | **4,770 tok/s** @4K (`3,696` @4.1K srv, `3,401` @10.4K, `2,855` @64K `e-means`) | **76 ms** | **15 ms** (`31.3×`) | **98.8 tok/s** (`122.2` srv forced-192) | **323.8 tok/s** pred (`7.38/step`) / **164.4** SSE (`158.9` CLI DF2 `τ=4.05` · `126.1` `T=1.0`) | `1,229 / 85.9 tok/s` `MTP d=1` (`1,316 / 81.3` `d=0`) @262K · `314 / 25.5` @524K | **291/291 API · 100% cap (`37/37`) · 67/88 ag · 70/100 Code · 45/92 Core (`68K` tok) · 90.9%/85.4%+ HE+ · 50% GPQA · 3/3 needle (`16K`–`524K`)** |
| `Qwen4-35B-A3B-QWP_4` (`+ VQ2 PLE`) | 40L MoE (`256` exp, `8+1` act, `30` GDN + `10` QSA, `4×` HC, `20.35 GiB + 10.90 GiB VQ2`) | **5,067.6 tok/s** @10.4K (`5,136` @4K, `4,934` @16K, `4,832` @32K, `4,641` @65K) | **80 ms** | **29 ms (`67.5×`)** | `189.6 @4K` · `200.2 @16K` (`195.1` med) | **304.3 tok/s** pred (`7.38/step`) / **193.0** lossless `DFlash2` (`223.4` math, `τ=2.68`) / **195.1** srv | `1M` QSA (`e-means` `@>2K`) · M1–M6 zero-spill | **291/291 (100%) API · 100% fid · 97.3% cap · 70/88 ag · 71/100 Code · 9/9 Live QA** |
| `Qwen4-35B-A3B-QAT-QWP_4` (`Qwegn-Gym` QAT v2) | 40L MoE (`HQ4_G32` dense + `HQ8_G32` head + `HQ4_G64` 3D experts + `VQ2` PLE, `20.73 + 10.90 GiB`) | **5,676 tok/s** @4K (`5,425` `16K` `q4` HTTP, `4,942` @64K) | **54–56 ms** | **7–8 ms (`247–299×`)** | **205.0–211.6 tok/s** srv (`123.4` serial CLI) | **455.7 tok/s** `DSpine` (`7.68/step`, `205.0` med `+15.6%`) / **627.2** `x8` / **301.9** CLI `DFlash2` (`254.1` `T=1.0`) | **3,439 / 187.2 nov · 309.6 pred tok/s** `DSpine` @1M (`+39.3%` vs `DF2`, `2.07×` `d=0`) | **291/291 API · 37/37 cap · 71/88 ag · 36/36 fid (`0.0000` KLD) · 83/100 Code-100 (`med`) / 74/100 (`off`) · 70/92 Core-92 (`off`) · 36/50 Hard-50 · 3/3 needle (`64K`–`1.05M`)** |
| `Qwen4-35B-A3B-QAT-QWP-Mixed` (Pure 3D-Exp QAT) | 40L MoE (`HQ8_G32` dense/head/MTP + `HQ4_G64` 3D QAT experts + `VQ2` PLE, `21.58 + 10.90 GiB`) | **4,728 tok/s** (`+1.6%` CLI, `-62.1%` BF16 KL `0.02576`) | **80 ms** | **29 ms** | **166.9 tok/s** srv (`105.0` serial CLI) | **369.5 tok/s** pred (`7.38/step`) / **229.4** `T=1.0` `DFlash2` (`τ=4.71`) / **199.0** greedy `DFlash2` (`208.5` math · `175.2` `@4K` `+8.5%`) | `1M` QSA · M1–M6 zero-spill (**`289/372`** unseen) | **83.0% MMLU-Pro-100 (`0` trunc) · 65–69/92 Core-92 (`491.8s`, `-15%` vs MTPLX) · 74–76/100 Code-100 · 94.5%/90.9%+ HE+ · `0` stopped** |
| `Qwen3.8-Flash-Next-QWP-Mixed` (`+ VQ2 PLE`) | 48L MoE (512 exp, 10 act, `71.3 GiB + 27.1 GiB VQ2`) | **2,941–3,035 tok/s** (`2,725` @32K, `2,587` @64K) | 113–155 ms | 7–11 ms (63×–99×) | 72.3–81.5 tok/s (`53.4` @4K) | **95.1–113.7 tok/s** (`145.4` pred · `86.2` CLI MTP) | **2,006 / 49.2 tok/s** `d=0` @1M (`e-means` `+31% / +55%` · `85.0 GiB` arena) | **10/10 core · 9/10 Code-10 · 3/3 needle (`64K`–`1M`)** |
| `Qwen3.8-Flash-Next-QWP-Mixed` + `DFlash2-shvq4g32` | 48L MoE + 5L block-diffusion drafter (`521.5 MiB` `SHVQ4_G32`) | **2,537 tok/s** serve (`2,924` CLI @8K) | 210 ms | **20 ms (`38.3×`)** · **0.12 s** `.qwcache` | 51.1 tok/s (`50.2–52.2`) | **177.2 tok/s** pred / **121.4** CLI DF2 (`125.9` `T=1.0` math · `116.9` `T=1.0` code · `111.8` serve) | `94.4 tok/s` dec @65K (`102.8` @32K serve) | **291/291 API · 83/100 Code-100 · 3/3 needle (`SHA-256` exact)** |
| `Edge0-145B-QWP-Mixed` (`+ VQ2 PLE`) | 48L MoE (`145B`, 512 exp `10+1`, `56.0 GiB + 27.1 GiB VQ2`) | **2,413 tok/s** @5.2K (`2,295` @23.7K, `2,202` unseen srv, `2,066` @65.5K) | `151 ms` srv | **8 ms (`620.1×`)** | **48.3 tok/s** (`+1.96%`) | **142.3 tok/s** pred / **73.1** srv (`73.2` CLI `16K` `d=3` · `233.3` `B=8` · `6.86/step`) | **1,612 / 41.3 tok/s** @358.7K (`3/3` · 1M `69.7 GiB` `q4` / `103.0 GiB` `q8` UMA) | **291/291 API · 94.6% cap · 100% fid · 65/88 ag · 83/100 Code (`96%` HE) · 10/10 Core-10 · 3/3 needle (`23.7K`–`358.7K`)** |
| `Qwen3.8-27B-QWP_4` | 64L dense hybrid | **1,043 tok/s** @4K (`993` med, `876` @64K `e-means`, 850 @10K) | 113 ms | 6–29 ms (`2.33M tok/s` @65.5K) | 31.2–32.8 tok/s | 84.4 tok/s (MTP-3) | **877 / 29.0 tok/s** `d=0` (`Ward` · `865 / 26.8` `e-means` `-236 MiB`) | **3 / 3 (100% `64K`–`1M`)** |
| `Qwen3.8-27B-QWP_4` + `DSpine-b16` | 64L dense + 5L block-causal drafter (`B=2..16`) | 1,043 tok/s @4K (801 serve · 914 @64K) | 94 ms | **29.3 ms** @65.5K (`2.23M` med / `2.33M` pk) | 32.1–32.9 tok/s | **148.0 tok/s** (`144.1` pred serve · **`106.2`** CLI `d=15` `τ=10.58`) | — | **291/291 API · 75/100 Code-100 · 3/3 needle** |
| `Qwen3.8-27B-QWP_4` + `DFlash2` | 64L dense + 5L diffusion drafter | 832 tok/s (869 peak) | 94 ms | 7 ms (266×) | 31.2 tok/s | **154.2 tok/s** pred serve (**`109.9`** CLI `τ=6.37` · **`96.2`** `T=1.0`) | — | **291/291 API · 75/100 Code-100 · 3/3 needle (100%)** |
| `SenseNova-Loop-9B-QWP_4` | 56L looped (32L, 2× loop, F32 mHC, 524K YaRN, `7.38 GiB`) | **2,045 tok/s** @4K (`1,944` @16K, `1,763` @64K, `1,650` @10.4K srv) | 108 ms | **18 ms (`46.1×`)** | **58.4 tok/s** srv (`153.0` 4-srv `3.02×`) | **165.7 tok/s** pred serve (`98.1` CLI code · `72.3` @512) | `49.3 / 49.4 tok/s` dec @524K / @1M (`14.3 / 22.4 GiB`) | **92% HE (`36/50` Code-50) · 10/12 Core-12 · 211/211 API · 3/3 needle (`16K`–`64K`)** |
| `SenseNova-Loop-9B-Preview` | 56L looped (32L, 2× loop, mHC) | 1,759 tok/s serve (`1,749` @64K) | 64 ms | 7 ms (164×) | 48.9 tok/s | **149.2 tok/s** pred serve (`91.4` CLI `d=1` · `76.9` serve) | 1,476 / 46.5 tok/s | **10/10 Core-10 · 8/10 Code-10 · 3/3 needle (100%)** |
| `Inkling-2-Mini-QWP-Mixed-Fast` | 48-visit looped MoE (24L, `[6..18]×3`, `128` exp `8/tok`, `10.20 GiB` + `DSpark` + ViT) | **3,638 tok/s** @8K (`3,507` @2K, `3,430` @16K, `3,218` @32K, **`2,967`** @64K) | — | `147/184` cached (`S1`) | **72.7–73.2 tok/s** (`100.6` `B=4` wavefront) | **187.4 tok/s** `ES-Tree DF2` (**`171.4`** `T=1.0` srv `τ=7.07` · `90.7` CLI · `80.5` CLI `T=1.0` · `99.9` `d=3` · `55.2` @262K `d=3`) | **`2,298.0 / 40.87`** @1M `d=0` (`fastT4` `-89%` spill · `21.79 GiB` `@1M`) | **292/292 (100%) API · 75/100 Code-100 · 3/3 (`12/12`) needle (`64K–1M` LSA/dense & `d=3`) · 9/9 `S1..S9`** |
| `Inkling-2-Mini-QWP-Mixed` | 48-visit looped MoE (`SHVQ4_G32` trunk + lossless `NVFP4` MoE, `15.15 GiB` + `DSpark`) | **3,504 tok/s** @8K (`3,365` @2K, `3,156` @16K, `2,838` @32K) | — | — | **61.2–66.4 tok/s** | **80.1 tok/s** `d=3` (`79.9` `var5` · `59.4` `2K B=12`) | — | **89/89 (100%) API · 20/25 Code-25 (`13/13` HE) · `0.0132` KL / `97.9%` Top-1 · 3/3 needle (`16K`)** | 

All models execute with **0 heap and 0 Metal buffer allocations** in steady state across 64K–1M tokens.

## Qwegn `v0.54.2` Qualification: `Qwen4-35B-A3B-QAT` + `DSpine-QWP_4` (`512 → 1M` Context & `1× → 8×` Concurrency)

Quiet-GPU qualification on Apple M5 Max (`Mac17,6`, 18-core CPU, 40-core Apple10 NAX GPU, 128 GB unified memory, macOS 26.2+) running `qwegnai/Qwen4-35B-A3B-QAT-QWP_4` + `qwegnai/Qwen4-35B-A3B-QAT-DSpine-QWP_4` (`397.86 MiB`, embedded `98,304`-row `SHVQ4_G32` Pass-1 head + `16×16` target refinement, `--kv-mode q4 --lsa-mode auto --no-profile --no-load-vision`, `llmprobe v0.6.18`):

<p align="center">
  <img src="../assets/qwegn_dspine_1m_8x_comparison.svg" alt="Qwegn v0.54.2 Qwen4-35B-A3B-QAT + DSpine 512 to 1M Context Scaling and 1x to 8x Concurrency Comparison" width="100%">
</p>

| Context Rung (`q4` KV) | `v0.54.2` `DSpine` Prefill | `v0.54.2` `DSpine` Novel / Predictable | Previous `QAT-DFlash2` Novel | Serial `d=0` | `DSpine` Novel Gain |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `512` (`517` tok) | `4,071 tok/s` | **`234.8` / `384.3 tok/s`** (`τ=4.09 / 7.38`) | `173.5 tok/s` | `126.0 tok/s` | **`+35.3%` (`1.86×` `d=0`)** |
| `4K` (`4,258` tok) | **`5,149 tok/s`** | **`241.7` / `381.2 tok/s`** (`τ=4.36 / 7.38`) | `160.7 tok/s` | `123.4 tok/s` | **`+50.4%` (`1.96×` `d=0`)** |
| `16K` (`16,306` tok) | `4,968 tok/s` | **`207.6` / `373.0 tok/s`** (`τ=3.91 / 7.38`) | `158.1 tok/s` | `120.5 tok/s` | **`+31.3%` (`1.72×` `d=0`)** |
| `64K` (`65,444` tok) | `4,767 tok/s` | **`216.4` / `377.5 tok/s`** (`τ=4.05 / 7.68`) | `202.1` (`162.4` `code512`) | `115.9 tok/s` | **`+7.1%` to `+33.3%` (`1.87×` `d=0`)** |
| `128K` (`135,211` tok) | `4,036 tok/s` | **`216.8` / `357.0 tok/s`** (`τ=4.20 / 7.38`) | — | `110.4 tok/s` | **`1.96×` `d=0`** |
| `256K` (`262,421` tok) | `3,911 tok/s` | **`242.2` / `347.9 tok/s`** (`τ=4.90 / 7.38`) | `180.3 tok/s` | `105.7 tok/s` | **`+34.3%` (`2.29×` `d=0`)** |
| `512K` (`524,479` tok) | `3,715 tok/s` | **`184.3` / `333.3 tok/s`** (`τ=3.47 / 7.38`) | `137.8 tok/s` | `96.2 tok/s` | **`+33.7%` (`1.92×` `d=0`)** |
| **`1M` (`1,048,727` tok)** | **`3,439 tok/s`** | **`187.2` / `309.6 tok/s`** (`τ=4.13 / 7.38`) | `134.4 tok/s` | `90.4 tok/s` | **`+39.3%` (`2.07×` / `3.42×` `d=0`)** |

- **`1.05M` (`1,051,736` tok) 3-Needle Passkey:** **`3/3` (`100%`)** exact (`841927, 530614, 297483`, `3,283.3 tok/s` prefill, `92.6 tok/s` `22`-tok short answer).
- **`1× → 8×` Concurrency (`maxConcurrentSessions = 8`, `q4` KV):** `llmprobe` `decodeSum` reaches **`205.0` (`1×`) → `215.1` (`2×`) → `313.9` (`4×`) → `529.4` (`6×`) → `627.2 tok/s` (`8×`, `3.06×` `1×`)** vs previous `177.4 / 210.6 / 312.8 / 520.7 / 614.6 tok/s`; uncached `256`-tok HTTP bursts cut `1×` TTFT **`-40.7%`** (`86.5` vs `145.9 ms`, `+4.6%` wall `166.2` vs `158.9 tok/s`) and lift `4×` wall **`+3.3%`** (`282.9` vs `273.8 tok/s`).
- **Full `llmprobe` & Evals:** **`291/291` (`100%`)** MUST, **`37/37` (`100%`)** capability, **`71/88` (`80.7%`)** agentic, **`100%`** fidelity (**`0.0000 nats` KLD**, **`100.0%` top-1** vs `d=0`), **`8 ms` (`246.9×`)** warm prefix cache, **`-0.1%`** 3-min thermal drift, **`83/100`** `Code-100` (`medium`, `168.8 s` vs `81/100` in `217.1 s`, `-22.2%` wall), **`74/100`** `Code-100` (`off`, `52.4 s`), **`70/92`** `Core-92` (`off`, `532.1 s`), and **`36/50`** `Hard-50` (`off`, `162.5 s`).

## Independent 2-Engine Speed Race & `llmprobe` Evaluation: Qwegn vs MTPLX v3.0.1 (`Qwen4-35B-A3B`)

Sequential, solo-server head-to-head comparison on an idle Apple M5 Max (`Mac17,6`, 18-core CPU, 40-core Apple10 NAX GPU, 128 GB unified memory, macOS 26.2+) running `Qwen4-35B-A3B` QAT + lossless 5-layer `DFlash-2` (`block_size = 8`, GPU PLE, `73,728`-token context, `127.0.0.1:18399`, `30s` thermal cooldown between runs):
- **Qwegn (`v0.53.0`, Swift 6.2 + Metal 4 NAX):** `qwegnai/Qwen4-35B-A3B-QAT-QWP_4` (`20.73 GiB` `model.qwp` + `10.90 GiB` `VQ2_G32` PLE) + `qwegnai/Qwen4-35B-A3B-DFlash2-QWP_4` (`401.73 MiB` `SHVQ4_G32`).
- **MTPLX (`v3.0.1`, Python 3.13 + MLX V3 Metal):** `Qwen4-35B-A3B-QAT-4bit-V3-Bare-Speed` (`21.6 GiB` backbone + `11.1 GiB` PLE, `646` `Q8_G32` 8-bit trunk/gate tensors) + `Qwen4-35B-A3B-DFlash2-8bit` (`1.2 GiB`).

<p align="center">
  <img src="../assets/qwegn_vs_mtplx_race.svg" alt="Qwegn vs MTPLX v3.0.1 — Apple Silicon Inference Race &amp; llmprobe Scorecard" width="100%">
</p>

### 1. Matched `f16`-KV HTTP Serve Speed Race (`5/5` Qwegn Decode Wins)

| Workload (`512`-tok Decode / Prefix / Prefill) | Metric | Qwegn (`f16` KV, `494cba1f` / `v3` peak) | MTPLX v3.0.1 (`f16` KV) | Delta |
| :--- | :--- | :---: | :---: | :---: |
| Server Cold / Warm Boot | Wall time (`s`) | **`3.12–3.14 s`** (`4.15 s` cold) | `24.13–27.17 s` | **`7.7×–8.7×` faster** |
| `W1` Cold `4K` Prefill (`4,195` tok) | Prefill `tok/s` (`TTFT`) | **`5,175.5–5,236.3 tok/s`** (`802–811 ms`) | `5,136.5 tok/s` (`818 ms`) | **`+0.8%` to `+1.9%`** |
| `W2` Cold `16K` Prefill (`16,516` tok) | Prefill `tok/s` (`TTFT`) | `5,339.4 tok/s` (`3.09 s`) | **`5,419.9 tok/s`** (`3.06 s`) | `-1.5%` *(within noise)* |
| `W3a` Warm Multi-Turn `4K` | Total wall (`cached`) | `139.3–140.3 ms` (`4,195/4,282`, `5.78×`) | `137.1 ms` | Parity (`+2–3 ms`) |
| `W3b` Warm Partial `4K` Prefix-Cache Hit | Total wall (`cached`) | **`122.3 ms`** (`4,032/4,197`, `6.63×`) | `811.6 ms` (`0/4,200`, `1.01×`) | **`6.64×` faster (`-84.9%`)** |
| `W4` Greedy Code (`512` tok, `T=0`) | Decode `tok/s` (`TTFT`) | **`234.73 tok/s`** (`56.2 ms`; `v3` **`246.01`**) | `178.43 tok/s` (`148.5 ms`) | **`+31.6%` to `+37.9%` (`2.6×` TTFT)** |
| `W4` Greedy Systems (`512` tok, `T=0`) | Decode `tok/s` (`TTFT`) | **`176.53 tok/s`** (`82.5 ms`) | `126.87 tok/s` (`143.5 ms`) | **`+39.1%` (`1.7×` TTFT)** |
| `W5` Stochastic Code (`512` tok, `T=1.0`) | Decode `tok/s` (`TTFT`) | **`155.93 tok/s`** (`82.8 ms`; `v2` **`181.41`**) | `135.67 tok/s` (`138.1 ms`) | **`+14.9%` to `+33.7%` (`1.7×` TTFT)** |
| `W5` Stochastic Math (`512` tok, `T=1.0`) | Decode `tok/s` (`TTFT`) | **`191.19 tok/s`** (`98.2 ms`; `v3` **`229.25`**) | `188.01 tok/s` (`174.9 ms`) | **`+1.7%` to `+21.9%` (`1.8×` TTFT)** |
| `W6` Code Rewrite (`512` tok, `T=0`) | Decode `tok/s` (`TTFT`) | **`231.44 tok/s`** (`158.6 ms`; `v3` **`241.30`**) | `174.07 tok/s` (`235.9 ms`) | **`+32.9%` to `+38.6%` (`1.5×` TTFT)** |

### 2. Requested `q4`-KV HTTP Serve Speed Race (`9/9` Full Qwegn Sweep)

> **Runtime Audit Note:** When started with `--paged-kv-quantization q4` / `--kv-quant q4 --speculative`, `MTPLX v3.0.1` logs a warning and silently falls back to `f16` KV (`off`), whereas Qwegn runs **true quantized `q4` QSA KV** (`4×` smaller KV footprint) alongside lossless Split-KV/NAX `DFlash-2` across both greedy and `T > 0` GPU stochastic verification — sweeping all `9/9` boot, prefill, prefix-cache, and decode workloads.

| Workload (`512`-tok Decode / Prefix / Prefill) | Metric | Qwegn (True `q4` KV, `494cba1f`) | MTPLX v3.0.1 (`q4 -> off` `f16`*) | Delta |
| :--- | :--- | :---: | :---: | :---: |
| Server Boot (`READY`) | Wall time (`s`) | **`3.12 s`** | `22.12 s` | **`7.1×` faster** |
| `W1` Cold `4K` Prefill | Prefill `tok/s` (`TTFT`) | **`5,278.3 tok/s`** (`794.8 ms`) | `4,546.7 tok/s` (`923.7 ms`) | **`+16.1%`** |
| `W2` Cold `16K` Prefill | Prefill `tok/s` (`TTFT`) | **`5,424.7 tok/s`** (`3,044.6 ms`) | `4,702.1 tok/s` (`3,526.7 ms`) | **`+15.4%`** *(beats MTPLX `f16`!)* |
| `W3a` Warm Multi-Turn `4K` | Total wall (`cached`) | **`141.0 ms`** (`4,195/4,282`, `5.64×`) | `149.8 ms` | **`1.06×` faster** |
| `W3b` Warm Partial `4K` Prefix-Cache Hit | Total wall (`cached`) | **`123.3 ms`** (`4,032/4,197`, `6.45×`) | `916.5 ms` (`0/4,200`, `1.01×`) | **`7.43×` faster (`-86.5%`)** |
| `W4` Greedy Code (`512` tok, `T=0`) | Decode `tok/s` (`TTFT`) | **`250.38 tok/s`** (`55.8 ms`) | `180.79 tok/s` (`152.1 ms`) | **`+38.5%` (`2.7×` TTFT)** |
| `W4` Greedy Systems (`512` tok, `T=0`) | Decode `tok/s` (`TTFT`) | **`179.69 tok/s`** (`90.8 ms`) | `124.61 tok/s` (`134.3 ms`) | **`+44.2%`** |
| `W5` Stochastic Code (`512` tok, `T=1.0`) | Decode `tok/s` (`TTFT`) | **`143.43–184.86 tok/s`** (`90.7 ms`) | `120.50 tok/s` (`138.5 ms`) | **`+19.0%` to `+53.4%`** |
| `W5` Stochastic Math (`512` tok, `T=1.0`) | Decode `tok/s` (`TTFT`) | **`210.30–216.23 tok/s`** (`104.2 ms`) | `151.05 tok/s` (`154.3 ms`) | **`+39.2%` to `+43.2%`** |
| `W6` Code Rewrite (`512` tok, `T=0`) | Decode `tok/s` (`TTFT`) | **`234.69 tok/s`** (`164.5 ms`; `v3` **`246.78`**) | `158.47 tok/s` (`249.0 ms`) | **`+48.1%` to `+55.7%`** |

### 3. Full `llmprobe` Verification (`full` + `code100` + `core92`, Matched `f16` KV, `--no-thinking`)

| Category | Qwegn (`494cba1f` `QAT-QWP_4` / `QAT-QWP-Mixed`) | MTPLX v3.0.1 (`Bare-Speed`) | Notes |
| :--- | :---: | :---: | :--- |
| Full Suite Exit & Wall Time | **`rc=0` · `6m 11s` (`371.2s`; `v3` `369.5s`)** | `rc=1` · `8m 35s` (`514.6s`) | **`-27.9%` faster**; zero fatal errors (`8.7×` faster boot) |
| Engine Conformance (`MUST`) | **`294 / 294 (100.0%)`** | `265 / 276 (96.0%)` (`11` `MUST` fails) | MTPLX fails `stop`, `n>1`, `seed`, `max_tokens=1`, JSON schema `500`s |
| Model Capability & Tools | **`37 / 37 (100.0%, strong)`** | `34 / 37 (91.9%, strong)` | MTPLX serializes JSON tool booleans as Python `"True"` + `6×` `llguidance` HTTP `500`s |
| Extended API Coverage | **`15 / 15 (100%)` (`+` Ollama)** | `13 / 15 (86.7%)` | MTPLX lacks `/v1/embeddings` (`404`) and `logprobs` (`400`) |
| Engine Fidelity (`Cloze` + `Logprob`) | **`100.0%` (`36/36`, conf `0.982`)** | `38.46%` (`0/36` `HTTP 400`) | Exact top-`k` logprob distribution parity on Qwegn |
| Forced-192 Decode & TTFT | **`205.5 tok/s` med (`210.1` `v3`, `54 ms` TTFT)** | `191.3 tok/s` (`163 ms`) | **`+7.4%` to `+9.8%` decode · `3.02×` lower TTFT** |
| Speculative Peak / Novel | **`424.3–433.0` / `127.1–132.8 tok/s` (`τ=7.68`)** | `376.7` / `82.7 tok/s` | **`+12.6%` to `+15.0%` peak · `+60.6%` novel** |
| `517 -> 65.4K` Context Scaling (`Pred` / `65.4K Stoch`) | **`374.5 -> 362.4 tok/s` (`-3.2%`) · `212.8` `@65.4K` stoch** | `403.8 -> 365.9` · `200.3` `@65.4K` stoch | Deferred KV save + Split-KV/NAX + tiled QSA beats MTPLX `+6.2%` at `65.4K` |
| Warm Prefix Cache (`4/4` scenarios) | **`8 ms` (`253×`) · `57 ms` · `107 ms` · `122 ms`** | `261 ms` · `130 ms` · `172 ms` · `812 ms` | **`32.6×` exact · `2.28×` turn-2 · `1.61×` divergent `10.6K` · `6.64×` partial `4K`** |
| Concurrency (`x2` / `x4` / `x6` / `x8`) | **`210.6` / `312.8` / `520.7` / `614.6 tok/s`** | `183.6` / `247.1` / `223.4` / `270.5 tok/s` | **`2.27×` aggregate decode at `x8`** |
| Sustained 3-Min Load Drift | **`+2.6%` (`205.5 -> 210.9`, `steady`)** | `+4.1%` (`steady`) | Positive thermal steady-state on both engines |
| `Code-100` (`50 HE + 50 MBPP`, `T=0`) | **`76/100` (`54.1s`)** · `74/100` Mixed (**`48.6s`**) | **`76/100`** (`55.4s`) | Exact score tie (`QAT-QWP_4`); `0` stopped answers on `QAT-QWP-Mixed` |
| `Core-92` (`T=0`, `--no-thinking` / thinking*) | `65/92` Mixed (**`491.8s`**, `-15%`) · `64/92` `QWP_4` (**`71/92`** `q4` think*) | **`71/92`** (`578.7s`) | MTPLX `Bare-Speed` retains `646` `Q8_G32` 8-bit trunk/gate tensors (`+2` GPQA, `+3` AIME `--no-thinking`) |

*Disclosed trade-offs:* MTPLX v3.0.1 led on `10.4K` `f16` `llmprobe` prefill (`5,272` vs `4,905–4,973 tok/s`; `16K` `f16` HTTP race narrowed to `-1.5%`, while Qwegn beat MTPLX `f16` in `q4` KV at `5,424.7 tok/s`), `4K–32K` single-stream `contextScaling` prose (`226–238` vs `205–226 tok/s` due to higher checkpoint `τ` on `Bare-Speed`'s `646` 8-bit tensors despite Qwegn's `20–35%` faster `18.5–19.3 ms/round` GPU verify step, before Qwegn overtook MTPLX `+6.2%` at `65.4K`: `212.8` vs `200.3 tok/s`), and `--no-thinking` `Core-92` (`71/92` vs `65/92` `QAT-QWP-Mixed` in `15.0%` less time; with thinking enabled in `q4` KV, `Qwen4-35B-A3B-QAT-QWP_4` also reaches `71/92` `Core-92`).

## 35B–37B Class Full 12-Suite Evaluation (`llmprobe` + `EvalPlus` + `Inspect AI` + `lm-eval` + `Promptfoo`)

Sequential single-pack evaluation (`Qwegn v0.44.1`, `--kv-mode q4 --temperature 0`, quiet Apple M5 Max `128 GB` UMA) comparing `GigaChat4-37B-A4B-QWP_4` (`37.6B / 4B` active MoE + bundled 5L Matrix-Absorbed MLA `DFlash 2`) against Qwegn's 26B–37B peer packs and 128.8B reference anchor:

<p align="center">
  <img src="../assets/qwegn_eval_35b_class_comparison.svg" alt="GigaChat4-37B-A4B vs Qwegn 35B-Class Models Full Benchmark Comparison" width="100%">
</p>

| Model Pack | API / Cap / Agentic / Fidelity (`llmprobe --full`) | `Code-100` (`HE` / `MBPP`) | `Core-92` (`Out Tok`) | `Hard-50` | `EvalPlus` `HE+` / `MBPP+` | `Inspect` `IFEval` / `GPQA` / `MMLU-P` / `AIME25` | `GSM8K` 5s / `Promptfoo` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GigaChat4-37B-A4B-QWP_4`** | **`291/291` · `100%` · `67/88` (`76.1%`) · `100%`** | `70/100` (`41/50` · `29/50`) | `45/92` (**`68.3K`**) | `29/50` (`21/30` MMLU-P) | `85.4%` (`90.9%` b) / `66.7%` (`79.4%` b) | **`87.5%`** / **`50.0%`** / `66.7%` / **`20.0%`** | `86.7%` / **`8/8` (`6.6s`)** |
| `Qwen3.6-35B-A3B-QWP_4` | `291/291` · `97.3%` · `66/88` (`75.0%`) · `99.19%` | **`81/100`** (`48/50` · `33/50`) | **`72/92`** (`271.8K`) | **`43/50`** (`28/30` MMLU-P) | **`89.0%`** (`92.1%` b) / **`74.9%`** (`88.6%` b) | **`87.5%`** / `14.2%` / `60.0%` / `3.3%` | **`96.7%`** / **`8/8` (`8.5s`)** |
| `Apex-35B-V1.0-QWP_4` | `291/291` · `97.3%` · `59/88` (`67.0%`) · `100%` | `72/100` (`43/50` · `29/50`) | `45/92` (`484.6K`) | `24/30` MMLU-P (`80%`)* | `76.2%` (`80.5%` b) / `66.4%` (`78.8%` b) | `69.7%` / `40.0%` / **`73.3%`** / `10.0%` | `83.3%` / `5/8` (`7.0s`) |
| `Maxwell-V1-Flash` (`36.8B`) | `291/291` · `100%` · `50/88` (`56.8%`) · `100%` | `59/100` (`35/50` · `24/50`) | — | — | — | — | — |
| `Inkling-2-Mini-QWP-Mixed-Fast` | `292/292` · `100%` · `70/88` (`79.5%`) · `100%` | `75/100` (`44/50` · `31/50`) | `44/92` (`820.3K`) | `24/50` (`18/30` MMLU-P) | `73.8%` (`76.8%` b) / `71.4%` (`84.4%` b) | `66.1%` / `10.0%` / `33.3%` / `3.3%` | `86.7%` / **`8/8` (`46.9s`)** |
| `Qwen3.8-27B-QWP_4` (+ `DF2`) | `291/291` · `100%` · **`76/88` (`86.4%`)** · `100%` | `75/100` (`44/50` · `31/50`) | `10/10` *(c10)* | `4/10` *(h10)* | `86.0%` (`88.4%` b) / — | `75.0%` / `14.2%` / `43.3%` / — | `93.3%` / **`8/8` (`12.6s`)** |
| *`Qwen3.8-Flash-Next-QWP-Mixed`* | *`291/291` · `100%` · `75/88` (`85.2%`) · `100%`* | *`79/100` (`45/50` · `34/50`)* | *`75/92` (`260.0K`)* | *`44/50` (`28/30` MMLU-P)* | *`92.1%` (`93.9%` b) / `77.8%` (`91.5%` b)* | *`87.8%` / `16.7%` / `60.0%` / `6.7%`* | *`93.3%` / `8/8` (`14.7s`)* |

*\*External `EvalPlus`, `Inspect AI` (`limit=30`, `max_tokens=1024`), `lm-eval`, and `Promptfoo` suites ran with `--no-thinking` (`temperature=0`); `Apex-35B` completed `24/30` MMLU-Pro on `Hard-50` before hitting `73.5K`-token Olympiad caps.*

## Long-Context Scaling (`64K → 1M` Tokens): Without LSA vs Capability-Routed ULSA (`Ward-512` · `e-means-4096` · `Full-Slice Q4 MH` · `MLA-DSA`)

Quiet-GPU (`0% / 0%` baseline utilization, `69/69` runs `3/3` passkey hits, `0` steady-state GPU allocations) long-context scaling and 3-needle passkey retrieval (`10%`, `50%`, `90%` document depth) measured on Apple M5 Max (`Mac17,6`, 18-core CPU, 40-core Apple10 NAX GPU, 128 GB Unified Memory, 585 GB/s DRAM, 950 GB/s SLC, macOS 26.2+) with `Qwegn v0.53.0` (`--kv-mode q4 --temperature 0 --no-profile --no-load-vision`, matched serial `--mtp-drafts 0` unless explicitly labeled `MTP d=1` or `DSpark d=3`; historical `v0.17` baseline rows marked `*`). Each model compares:
1. **Without LSA:** Dense attention (`--lsa-mode off`), flat native QSA (`--lsa-mode off`), or flat split-K MLA-DSA (`QW_MLA_EMEANS=0`).
2. **LSA `Ward-512` / Full-Slice Q4 MH:** Greedy threadgroup Ward clustering (`64` buckets per `512`-tok superblock; `--lsa-cluster-block 512`) on low-KV GQA, or Full-Slice Q4 Multi-Head Direct + `fastT4` (`-89%` stack spill) on Sink-Rel `Inkling-2-Mini`.
3. **Capacity-Balanced `e-means-4096` (`arXiv:2611.09501`) & NextN MTP Inheritance:** `QWCoarsePoolIndex` (`64` balanced macro-clusters per `4,096`-tok block = `16,384` centroids at `1M` — `8×` fewer than `Ward-512` and `16×` fewer than `262,144` raw 4-token blocks), deterministic `qwg_emeans_collect`, on-device overflow fallback, and trunk-to-MTP sparse DSA block inheritance on dense-only NextN MTP (`GigaChat4`).

<p align="center">
  <img src="../assets/qwegn_lsa_emeans_overview.svg" alt="Qwegn 64K to 1M Long-Context Scaling Overview: Without LSA vs Capability-Routed ULSA and e-means" width="100%">
</p>

| Model Pack | Context (`tok`) | Without LSA (Prefill / Decode) | `Ward-512` / `MH-Q4` (Prefill / Decode · TTFT) | **`e-means-4096` / Spec (Prefill / Decode · TTFT)** | Memory (`RSS` / `UMA`) | Needle (`3/3`) | Key Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Qwen3.6-35B-A3B-QWP_4`** | `64K` (`59.6K`) | `3,097.0 / 101.8 tok/s` | **`6,217.4 / 127.9 tok/s`** (`9.6 s`) | `5,830.2 / 125.4 tok/s` (`10.2 s`) | `21.83 GiB` | **`3/3`** all | **`2.01×` prefill · `1.26×` decode vs Dense** |
| *(40L MoE: 10 GQA + 30 GDN,* | `160K` (`149.2K`) | `1,219.2 / 69.1 tok/s` | **`6,154.0 / 126.2 tok/s`** (`24.3 s`) | `5,814.3 / 120.7 tok/s` (`25.7 s`) | `22.44 GiB` | **`3/3`** all | **`5.05×` prefill · `1.83×` decode vs Dense** |
| *`d_idx=64`, `d=0`)* | `262K` (`240.3K`) | `618.5 / 52.8 tok/s` | **`6,096.5 / 126.8 tok/s`** (`39.4 s`) | `5,820.8 / 120.2 tok/s` (`41.3 s`) | `23.05 GiB` | **`3/3`** all | **`9.86×` prefill · `2.40×` decode vs Dense** |
| | `524K` (`482.2K`) | `290.6 / 36.5 tok/s` | **`6,035.1 / 124.2 tok/s`** (`79.9 s`) | `5,809.4 / 110.1 tok/s` (`83.0 s`) | `24.72 GiB` | **`3/3`** all | **`20.77×` prefill · `3.41×` decode vs Dense** |
| | **`1M` (`968.2K`)** | — | **`6,033.3 / 120.9 tok/s`** (`160.5 s`) | `5,772.8 / 105.2 tok/s` (`167.7 s`) | **`28.02 / 27.83 GiB`** | **`3/3`** all | **`6,033 / 120.9` @1M (`Ward`) · `-190 MiB` (`e-means`)** |
| **`Qwen3.8-27B-QWP_4`** | `64K` (`59.6K`) | `626.5 / 26.0 tok/s` | `865.1 /` **`29.4 tok/s`** (`68.9 s`) | **`875.8`** `/ 28.9 tok/s` (`68.1 s`) | `18.65 GiB` | **`3/3`** all | **`1.40×` prefill (`e-means`) · `1.13×` decode (`Ward`)** |
| *(64L Dense Hybrid: 16 GQA +* | `160K` (`149.2K`) | `460.4 / 22.1 tok/s` | `875.3 /` **`29.5 tok/s`** (`170.5 s`) | **`875.8`** `/ 28.7 tok/s` (`170.4 s`) | `20.35 GiB` | **`3/3`** all | **`1.90×` prefill · `1.33×` decode vs Dense** |
| *48 GDN, `d=0`)* | `262K` (`240.3K`) | `354.9 / 18.7 tok/s` | **`880.1 / 29.5 tok/s`** (`273.0 s`) | `871.8 / 28.5 tok/s` (`275.6 s`) | `22.08 GiB` | **`3/3`** all | **`2.48×` prefill · `1.57×` decode vs Dense** |
| | `524K` (`482.2K`) | — | **`879.0 / 29.3 tok/s`** (`548.5 s`) | `870.5 / 27.7 tok/s` (`553.9 s`) | `26.77 GiB` | **`3/3`** all | **Flat `879 / 29.3` across 8× context** |
| | **`1M` (`968.2K`)** | — | **`877.4 / 29.0 tok/s`** (`1,103.5 s`) | `864.5 / 26.8 tok/s` (`1,120.0 s`) | **`36.02 / 35.79 GiB`** | **`3/3`** all | **Flat `877 / 29.0` @1M · `-236 MiB` (`e-means`)** |
| **`Qwen4-35B-A3B-QAT-QWP_4`** | `64K` (`59.6K`) | **`4,941.6 / 112.6 tok/s`** *(QSA)* | — | `3,983.2 / 108.7 tok/s` (`15.0 s`) | `37.69 GiB` UMA | **`3/3`** all | Flat QSA fastest below `262K` auto threshold |
| *(40L MoE: 10 QSA + 30 GDN,* | `160K` (`149.2K`) | **`3,789.5`** `/ 99.9 tok/s` *(QSA)* | — | `3,632.7 /` **`105.1 tok/s`** (`41.1 s`) | `38.55 GiB` UMA | **`3/3`** all | **`+5.1%` decode (`e-means` crossover)** |
| *GPU `VQ2` PLE, `d=0`)* | `262K` (`240.3K`) | `3,028.8 / 61.4 tok/s` *(QSA)* | — | **`3,416.0 / 101.6 tok/s`** (`70.4 s`) | `39.52 GiB` UMA | **`3/3`** all | **`+12.8%` prefill · `+65.4%` decode vs Flat QSA** |
| | `524K` (`482.2K`) | `2,683.1 / 71.2 tok/s` *(QSA)* | — | **`3,349.8 / 97.2 tok/s`** (`143.9 s`) | `42.08 GiB` UMA | **`3/3`** all | **`+24.8%` prefill · `+36.5%` decode vs Flat QSA** |
| | **`1M` (`968.2K`)** | `2,010.5 / 49.8 tok/s` (`481.6 s`) | — | **`3,190.3 / 88.8 tok/s`** (`303.5 s`) | **`47.21 GiB`** (`19.1` dyn) | **`3/3`** all | **`+58.7%` prefill (`-3.0m` TTFT) · `+78.4%` decode** |
| **`Qwen3.8-Flash-Next-QWP-Mixed`** | `64K` (`59.6K`) | **`2,587.0 / 55.7 tok/s`** *(QSA)* | — | `2,468.2 / 55.4 tok/s` (`24.2 s`) | `79.41 GiB` plan | **`3/3`** all | Flat QSA fastest at `64K` (`d=0`) |
| *(48L MoE: 12 QSA + 36 GDN,* | `160K` (`149.2K`) | **`2,416.1`** `/ 51.3 tok/s` *(QSA)* | — | `2,267.4 /` **`53.6 tok/s`** (`65.8 s`) | `80.42 GiB` plan | **`3/3`** all | **`+4.5%` decode (`e-means` vs Flat QSA)** |
| *`VQ2` PLE, `d=0`)* | `262K` (`240.3K`) | **`2,253.5`** `/ 48.2 tok/s` *(QSA)* | — | `2,203.4 /` **`52.2 tok/s`** (`109.1 s`) | `81.54 GiB` plan | **`3/3`** all | **`+8.4%` decode (`e-means` vs Flat QSA)** |
| | `524K` (`482.2K`†) | `1,942.6 / 41.8 tok/s` *(QSA)* | — | **`2,116.5 / 51.3 tok/s`** (`227.8 s`) | `79.16 GiB` arena† | **`3/3`** all | **`+9.0%` prefill · `+22.7%` decode vs Flat QSA** |
| | **`1M` (`968.2K`†)** | `1,527.7 / 31.7 tok/s` (`633.7 s`) | — | **`2,005.9 / 49.2 tok/s`** (`482.7 s`) | **`84.97 GiB`**† (`22.5` dyn) | **`3/3`** all | **`+31.3%` prefill (`-2.5m` TTFT) · `+55.3%` decode** |
| **`GigaChat4-37B-A4B-QWP_4`** | `64K` (`63.7K`) | `1,750.7 / 72.5 tok/s` *(Flat)* | **`2,854.7`** `/ 87.9` *(`e-means d=0`)* | `2,570.6 /` **`90.8 tok/s`** *(`MTP d=1`)* | `22.02 GiB` | **`3/3`** all | **`+63.1%` prefill · `+25.2%` `MTP d=1` decode** |
| *(32L MoE: 8 MLA-DSA + 24 GDN,* | `160K` (`159.5K`) | `883.3 / 52.8 tok/s` *(Flat)* | **`2,275.9`** `/ 84.6` *(`e-means d=0`)* | `2,113.1 /` **`92.9 tok/s`** *(`MTP d=1`)* | `22.55 GiB` | **`3/3`** all | **`+157.7%` prefill · `+76.0%` `MTP d=1` (`+9.8%` vs `d=0`)** |
| *Trunk->MTP Inheritance)* | `262K` (`256.9K`) | `594.3 / 40.9 tok/s` *(Flat)* | **`1,316.3`** `/ 81.3` *(`e-means d=0`)* | `1,228.6 /` **`85.9 tok/s`** *(`MTP d=1`)* | `23.09 GiB` | **`3/3`** all | **`+121.5%` prefill · `+110.2%` `MTP d=1` decode** |
| | `524K` (`515.4K`) | **`313.5 / 25.5 tok/s`** *(Flat)* | — *(Flat Split-K fallback)* | — | `24.22 GiB` | **`3/3`** | Clean exact Split-K MLA-DSA to `524K` (`0` allocs) |
| **`Inkling-2-Mini-QWP-Mixed-Fast`** | `64K` (`63.7K`) | `2,346.0 / 46.9 tok/s` | **`2,966.9 / 57.2 tok/s`** (`21.5 s`) | `2,676.5 / 55.6 tok/s` *(`d=3`)* | `13.97 GiB` | **`3/3`** all | **`1.26×` prefill · `1.22×` decode vs Dense** |
| *(48-visit Looped MoE, Full-Slice Q4 MH,* | `160K` (`159.5K`) | `1,818.7 / 31.7 tok/s` | **`2,900.0 / 54.7 tok/s`** (`55.0 s`) | `2,558.1 / 51.3 tok/s` *(`d=3`)* | `14.83 GiB` | **`3/3`** all | **`1.59×` prefill · `1.73×` decode vs Dense** |
| *`fastT4`, `d=0` & `DSpark d=3`, `q4`)* | `262K` (`256.8K`) | `1,395.1 / 24.0 tok/s` | **`2,567.3`** `/ 52.8 tok/s` (`100.0 s`) | `2,504.7 /` **`55.2 tok/s`** *(`d=3`)* | `15.78 / 18.11 GiB` | **`3/3`** all | **`1.84×` prefill · `2.30×` `d=3` decode (`2.20×` `d=0`)** |
| | `524K` (`515.4K`) | — | **`2,591.2 / 50.6 tok/s`** (`198.9 s`) | `2,408.1 / 43.3 tok/s` *(`d=3`)* | `16.82 / 19.12 GiB` | **`3/3`** all | **`2,591 / 50.6` @524K (`198.9 s` TTFT)** |
| | **`1M` (`1,034.9K`)** | — | **`2,298.0 / 40.9 tok/s`** (`450.4 s`) | — | **`21.79 GiB`** | **`3/3`** | **`2,298 / 40.9` @1M (`7.5m` TTFT, `+14% / +20.5%` vs `v0.17`)** |
| **`Apex-35B-V1.0-QWP_4`* | **`1M` (`1,040.0K`)** | `583.1 / 42.5 tok/s` *(@256K)* | **`5,491.2 / 100.9 tok/s`** (`189.4 s`) | `5,325.4 / 89.0 tok/s` (`195.3 s`) | `28.96 GiB` (`-180 MiB`) | **`3/3`** all | **`9.79×` pre / `3.16×` dec @256K (`Ward`)** |
| **`GLM-5.3-Flash-QWP-Mixed`* | `242.5K` (`1M` ready) | `721.4 / 44.0 tok/s` *(`exactFlat`)* | — *(Key-Pool(4) Native)* | **`743.0 / 45.0 tok/s`** (`326.3 s`) | `106.54 GiB` (`107.2` @1M) | **`3/3`** | **`+3.0%` pre / `+2.2%` dec (`QW_MLA_EMEANS=1`)** |

*†At `524K` and `1M` on `Qwen3.8-Flash-Next` (`71.29 GiB` `.qwp` + `27.13 GiB` `VQ2` PLE), `--stream-ngrams` streams PLE from NVMe (`-27.30 GiB` Metal GPU RAM saved; `84.97 GiB` arena / `22.49 GiB` dynamic RSS at `1M`).*

### Per-Model Long-Context Prefill Profile & Decode Scaling Plots

<p align="center">
  <img src="../assets/qwegn_lsa_scaling_qwen36_35b_a3b.svg" alt="Qwen3.6-35B-A3B 64K-1M Prefill Profile and Decode Scaling" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_qwen38_27b.svg" alt="Qwen3.8-27B 64K-1M Prefill Profile and Decode Scaling" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_qwen4_35b_a3b.svg" alt="Qwen4-35B-A3B-QAT 64K-1M Prefill Profile and Decode Scaling" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_flash_next.svg" alt="Qwen3.8-Flash-Next 64K-1M Prefill Profile and Decode Scaling" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_gigachat4_37b_a4b.svg" alt="GigaChat4-37B-A4B 64K-524K MLA-DSA Prefill Profile and Decode Scaling" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_inkling2_mini.svg" alt="Inkling-2-Mini 64K-1M Filled-Context Prefill Profile and Decode Scaling" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_apex_35b_v1.svg" alt="Apex-35B-V1.0 64K-1M Prefill Profile and Decode Scaling" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_edge0_145b.svg" alt="Edge0-145B 512-300K Prefill Profile and 1M UMA Residency" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_glm53_flash.svg" alt="GLM-5.3-Flash 321B SHVQ 16K-1M Prefill Profile and Decode Scaling" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_ernie55_flash.svg" alt="ERNIE-5.5-Flash-Base 280B SHVQ 578-300K Prefill Profile and 1M UMA Residency" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_maxwell_v1_flash.svg" alt="Maxwell-V1-Flash 512-64K MBSA Prefill Profile and UMA Memory Scaling" width="100%">
</p>
<p align="center">
  <img src="../assets/qwegn_lsa_scaling_sensenova_loop_9b.svg" alt="SenseNova-Loop-9B-Preview 64K-1M Prefill Profile and Decode Scaling" width="100%">
</p>

### Regime Summary: Capability-Routed ULSA (`Ward-512` vs `e-means-4096` vs `Full-Slice Q4 MH`)
- **High-Bandwidth QSA & MLA-DSA Indexers (`Qwen4-35B-QAT`, `Qwen3.8-Flash-Next`, `GigaChat4`, `GLM-5.3-Flash`) → `e-means-4096` Wins:** Coarse `4,096`-token `e-means` macro-clustering cuts Stage-1 scoring by **`8×` vs `Ward-512`** and **`16×` vs flat 4-token pooling**, lifting `Qwen4-35B-QAT` `@1M` by **`+58.7%` prefill & `+78.4%` decode (`3,190.3 / 88.81 tok/s`)**, `Flash-Next` `@1M` by **`+31.3%` prefill & `+55.3%` decode (`2,005.9 / 49.20 tok/s` `d=0`)**, and `GigaChat4` `@262K` by **`+121.5%` prefill & `+110.2%` `MTP d=1` decode (`85.89 tok/s`, `+9.8%` over `d=0` at `160K`)**.
- **Low-KV GQA (`Qwen3.6-35B-A3B`, `Qwen3.8-27B`) → `Ward-512` Peak Throughput vs `e-means-4096` `-190–236 MiB` RAM:** `Ward-512` sustains flat **`6,033.3 / 120.87 tok/s` @1M (`2.67m` TTFT)** on `Qwen3.6-35B-A3B` (`20.77×` pre / `3.41×` dec vs Dense @524K) and **`877.4 / 29.01 tok/s` @1M** on `Qwen3.8-27B`, while `e-means-4096` trims cluster state by `-190` to `-236 MiB`.
- **High-KV / Looped Sink-Rel GQA (`Inkling-2-Mini`) → Full-Slice Q4 Multi-Head Direct + `fastT4`:** Specialized `bfloat4` Q loads cut `g17s` stack spill `-89%` (`144 -> 16 B`), reaching **`2,298.0 / 40.87 tok/s` @1M** (`21.79 GiB`, `3/3` needles, `0` allocs).

### Beyond-1M Context Extrapolation (`1M → 4.28M`), Physical UMA Ceilings (`8M–16M`) & Memory Pack Comparison

See [**docs/beyond-1m-ulsa-whitepaper.md**](beyond-1m-ulsa-whitepaper.md) for the complete 6-indicator study (`out/beyond-1m/`, quiet Apple M5 Max `128 GB`, `--kv-mode q4 --temperature 0 --no-profile --no-load-vision`, `0` steady GPU allocs):

<p align="center">
  <img src="../assets/qwegn_beyond_1m_accuracy_matrix.svg" alt="Qwegn Beyond-1M 6-Indicator Accuracy Cliff Matrix across GQA, QSA, MLA-DSA, and Looped Sink-Rel" width="100%">
</p>

| Model Pack | Max Admitted (`128 GB` UMA) | `2M` (`Pre / Dec · RSS`) | `4M` (`Pre / Dec · RSS`) | Accuracy Cliff & `1 - ε` / `top-1` Summary | vs `.qwcache` + Vault v2 (`~6.58M` Repo) |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`Qwen4-35B-A3B-QAT`** | **`8M`** (`10,016 B/tok`) | `2,918 / 77.2` (`57.6 GiB` plan) | `2,449 / 65.2` (`78.1 GiB` plan) | `8/8` MK, `2/2` VT, `2/2` OW to `2.09M`; `2/2` VT, `6/8` MK, `82.9%` `top-1`, `PPL 1.322` @`4.20M` | `1.86 s` / `0.82 s` TTFT (`921×–2,090×`), `117.1 tok/s`, `6/6` + exact delta |
| **`Inkling-2-Mini`** | **`10M`** (`8,704 B/tok`) | `2,107 / 37.1` (`31.8 GiB`) | `1,742 / 28.2` (`52.4 GiB`) | RoPE-free `0.0000` NLL drift; `95.2%` `top-1` @`1.81M`; `8/8` MK @`4.28M` (`8/8`+`2/2`+`2/2` trace @`1.41M`) | `2.38 s` / `1.28 s` TTFT (`1,033×–1,921×`), `56.6 tok/s`, `6/6` + exact delta |
| **`Qwen3.6-35B-A3B`** | **`14M`** (`5,440 B/tok`) | `5,651 / 89.3` (`34.3 GiB`) | **`5,604 / 73.8`** (`47.3 GiB`) | Flat `O(1)` prefill (`0.058 ms` coarse @`4M`); `L9` `top-1` `57.5%` @`4M`; `k=8K` rescues `1M/1.5M` (`8/8`, `7/8`) | `1.74 s` / `0.74 s` TTFT (`430×–1,012×`), `129.2 tok/s`, `6/6` recall |
| **`GigaChat4-37B-A4B`** | **`16M`** (`5,248 B/tok`) | `872 / 50.5` (`32.4 GiB`) | *(halted at `2M`)* | Strong `<= 1M` (`MTP d=1 66.4 tok/s`, `+8.9%`); cliffs at `1.5M` (`48×` YaRN, `-58.9 pp` `L7` `top-1`) | — |

## 321B UMA-Resident SHVQ (`100.6 GiB`) & Cold-Expert NVMe Streaming (`134.4 GiB`, `GLM-5.3-Flash`)

`GLM-5.3-Flash` (`321.32 B` parameters, `18 B` active) runs in two native Qwegn pack tiers on a 128 GB Mac:
- **100% UMA-Resident SHVQ Pack (`GLM-5.3-Flash-QWP-Mixed`, `100.63 GiB`, `2.69 bits/param`):** `SHVQ4_G32` dense/MLA/MTP trunk (`2.58%` params) + `SHVQ2_G64` routed `gate_up` (`64.66%`) + `SHVQ3_G64` routed `down_proj` (`32.33%`) + `BF16` embeddings/routers (`0.43%`). Fits 100% resident in unified memory (`97.84 GiB` RSS serial / `100.14 GiB` MTP-1, `0` SSD misses, `0` OS swap, `-33.74 GiB` / `-25.1%` smaller than `HQ4+HQ3`), reaching **`1,005.9 tok/s` prefill (`825–869` in `qwg serve`, `780` @65.6K), `46.0 tok/s` median decode (`46.4` peak, `44.64` CLI), `48.9–53.6 tok/s` NextN MTP-1 speculative decode (`51.19` CLI, `1.98 tok/step`, `41.1 → 43.3 tok/s` `+5.4%` steady 21m thermal load)**, **`10–18 ms` warm prefix-cache TTFT (`96–193.4×`)**, and **`81/100` HumanEval+MBPP (`46/50` HE, `35/50` MBPP), `184/184` API conformance, `37/37` capability, `66/88` agentic, and `99.74%` engine fidelity** on full `llmprobe`.
- **Cold-Expert NVMe Streaming Pack (`134.37 GiB`, `HQ4_G32_M5 + HQ3_G64`, `3.59 bits/param`):** Exceeds 128 GB unified memory by `6.4 GiB` before OS, KV, and scratch buffers. Qwegn executes packs larger than RAM with zero OS swap through five coordinated subsystems:

| Subsystem / Optimization | Measured Gain / Metric |
| :--- | :--- |
| **`maxResident` memory policy (`16 GiB` OS reserve, `242/288` experts/layer = `84%` resident)** | `27.3 → 31.3–31.6 tok/s` serial decode (`+15%`), `858–968 tok/s` @16K prefill, `0` swap |
| **Dynamic per-layer expert LRU cache (`QW_EXPERT_CACHE=1`, GPU `expert_remap[42][288]`)** | Cuts cold SSD reads per token by **4×** (`60 → 15.5 misses/tok` at `K=216`) |
| **Event-pipelined cold staging (`ColdEventPipeline` + self-tuned FMA delay CB)** | Hides `~115 µs` `MTLSharedEvent` IOKit wake latency; overlaps GPU resident MoE with NVMe `pread` |
| **GPU prefill span map (`qwg_moe_span_ids`, `QW_PREFILL_SPAN_MAP=1`)** | Cuts 16K prefill host-GPU gap from `0.40 s` to `0.10 s` |
| **Apple10 NAX NoPE MLA & KDA kernels (`qwg_mla_sparse_attn_nax`, `_decode_nax_split`, `_absorb_q_mma`, `qwg_kda_gates_mma`)** | Prefill MLA `4–5×` faster; absorb-Q `340 → 50 ms`; KDA gates `218 → 60 ms`; decode MLA `2.23 → 0.44 ms/tok`; split indexer `8.4 → 0.92 ms/tok` |
| **64-TG Gram-matrix split 4-stream Sinkhorn-20 mHC (`qwg_mhc_router_split_f16`)** | Decode mHC `2.94 → 1.38 ms/tok` (`-53%`); prefill row-parallel mHC `-35%` |
| **NextN MTP-1 + 2-row `HQ3_G64`/`HQ4_G32_M5` verify (`qwg_aq_slice_dot2`) + MoE union deduplication** | **`34.8 tok/s`** speculative decode (`31.1 tok/s` with `--moe-spec-budget`), `75–90%` draft acceptance, `1.35–1.42×` verify cost, 100% bit-exact greedy parity |

## Dense speculative-verify optimizations (Qwen3.8-27B & general HQ4/AQ4)

The dense and looped models were re-measured after general verify-path changes, each gated by
geometry, row count or weight container (never by model name), with a 90–120 s idle period before every server run.
Serial decode is bandwidth-bound (GEMVs at 527–576 GB/s) and unchanged.

| Change | MTP-3 | DFlash 2 | MTP-5 |
| :--- | :---: | :---: | :---: |
| Row-parallel residual RMSNorm for verify rows | +2.2% | +3.2% | — |
| Row-paired batched HQ4/AQ4 verify GEMVs (M ≥ 4) | +6.3% | +6.6% | +20.0% |
| Row-paired DFlash drafter projections | — | +0.1% | — |
| Row-paired batched HQ4/AQ4 `lm_head` (M ≥ 4) | +0.4% | +0.4% | +1.2% |

Ratios are medians of five alternating cooled pairs (45–60 s cooldown). Except for the norm change,
every change is bit-identical across incumbent `HQ4_G32_M5` and non-incumbent `HQ4_G32`/`AQ4_G32` containers.
The norm change makes verify use the same numerics as serial decode, so speculative output follows serial output for longer.
Other models stayed neutral or improved: Flash-Next and serial decode on every model are bit-identical,
and extending row-paired verify + `lm_head` to non-incumbent `HQ4_G32` improved `SenseNova-Loop-9B-Preview` decode to 93.9 tok/s (102.4 pred @512).
Deeper drafts help 27B: variational hybrid MTP-5 is about 8% faster than MTP-3.

## Codebase Memory Pack (`QWMemoryPack`, `.qwg/*.qwcache`) Matched 3-Pack Benchmarks

Measured on a `1,055`-file snapshot of this repository (`16–18` Resident Cortex files + `1,037–1,039` Vault v2 files, `kv=q4`, `--lsa-mode auto`, `--temperature 0`, Apple M5 Max 128 GB, `Qwegn v0.53.0`, `0` server errors, `0` CLI steady GPU allocs; pure `+48`-token Cortex-only hits reach `0.12–0.24 s` / `54.4×–74.3×`). Full methodology, Vault v2 surgical span + 1-hop AST recall, and `DFlash-2` `validStart` decoupling are in [lsa-codebase-memory-whitepaper.md](lsa-codebase-memory-whitepaper.md).

| Model Pack | `.qwcache` Artifact (`Build`) | Cold vs Warm HTTP TTFT (`CLI --repo`) | Vault v1 → v2 Delta Tokens & TTFT | Live `<memory_delta>` TTFT (`Recall`) | Mounted `.qwcache` + Spec (`T1 → T2`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3.6-35B-A3B-QWP_4`** | `266.2 MiB` (`15.4 s`) · `32,792` tok | `4.78 s →` **`0.58 s` (`8.3×`)** · CLI `0.53 s` (`124.6 tok/s`) | `8,511 →` **`2,645` (`-68.9%`)** · `1.71 →` **`0.57 s` (`2.97×`)** | **`2.25 s`** (`100%`) | **MTP `d=1`:** **`172.1` / `166.4 tok/s`** (`88%`) |
| **`Qwen4-35B-A3B-QAT-QWP_4`** | `361.7 MiB` (`14.7 s`) · `32,805` tok | `5.97 s →` **`0.68 s` (`8.8×`)** · CLI `0.72 s` (`109.1 tok/s`) | `8,522 →` **`2,656` (`-68.8%`)** · `2.16 →` **`0.77 s` (`2.81×`)** | **`2.09 s`** (`100%`) | **`DFlash-2 d=7`:** `134.9` → **`172.9 tok/s`** (`60.1%`) |
| **`Inkling-2-Mini-QWP-Mixed-Fast`** | `432.8 MiB` (`23.3 s`) · `32,769` tok | `11.85 s →` **`1.18 s` (`10.0×`)** · CLI `1.17 s` (`55.6 tok/s`) | `9,617 →` **`2,842` (`-70.4%`)** · `3.47 →` **`1.24 s` (`2.79×`)** | **`3.35 s`** (`100%`) | **`DFlash-2 d=7`:** **`60.3`** / `59.6 tok/s` (`53.3%`) |

### Two-Tier LSA Cortex (`32.7K` tok) + Off-Context Vault (`293` Files) Multi-Turn Benchmarks (`QWMemoryVault`)

Comparing the **Monolithic 1M Linear Pack** (`1,008,064–1,011,738` tokens) against **Two-Tier LSA Cortex + Off-Context Vault** (`32,745` Cortex tokens across `9` Tier-0 files + `284` Off-Context Vault files + 100% Symbol Map) across 4-turn `qwg repl` and `qwg serve` sessions on `Qwen3.6-35B-A3B-QWP_4` (`kv=q4`, `lsa=sidecar`):

| Metric / Multi-Turn Gate | Monolithic 1M Linear Pack | **Two-Tier LSA Cortex + Vault (`QWMemoryVault`)** | Measured Gain |
| :--- | :---: | :---: | :---: |
| **`.qwcache` Size (`35B-A3B` `q4` / `Flash-Next` `q4`)** | `6,282.9 MB` / `10,958.7 MiB` (`73.0 s` mount) | **`264.61 MiB` / `464.57 MiB` (`2.81 s` boot+mount)** | **`23.7×` smaller (`26.0×` faster mount)** |
| **Free Context Window for Coding Agents (`1M` Ceiling)** | `36,838` tok (`3.6%`, fails at `170K` agent prompt) | **`1,015,831` tok (`96.9%`) + Elastic Budget Guard** | **`27.6×` more free agent context (`0` overflows)** |
| **Turns 1–2 (Resident Cortex: `Makefile`, `docs/lsa.md`)** | `0.08–0.35 s` TTFT · `91.9–101.6 tok/s` decode | **`0.10–0.15 s` TTFT (`repl`) · `102.7–143.4 ms` (`serve`) · `153.8–154.2 tok/s` decode** | **`+53%` faster decode (`96.8–99.2%` MTP accept)** |
| **Turns 3–4 (Off-Context Vault Recall: `QWSlotPinnedLRUStore`, `QwgIndex`)** | N/A (monolithic linear prefix) | **`< 0.5 ms` Vault recall · `100%` `[warm_ram]` hit on prior turns (`40,550/44,054` tok) · `147.5–163.7 tok/s` decode** | **`11.8×` lower warm RAM (`390–533 MB`, `0` SSD spill)** |

## Sub-2-Bit Antipodal `SHVQ15` / `SHVQ1`, `QNGRAM v3 VQ4_G32` PLE & `v0.16.0` Qualification

All numbers below were measured on an idle (`0% / 0%` baseline GPU utilization) Apple M5 Max (`Mac17,6`, 18-core CPU, 40-core Apple10 NAX GPU, 128 GB Unified Memory, 585 GB/s DRAM, macOS 26+) against frozen `master` (`v0.15.1`).

### 1. Cold-Streaming Sub-2-Bit `SHVQ` Kernel Race (`256 MiB` Ring Flush, `qwg-bench-kernels --only-shvq`)

| Kernel Suite | Matrix Shape | Sub-2-Bit `SHVQ` (`G64`) | `AQ2_G64` (`2.50 bpw`) | `SHVQ2_G64` (`2.25 bpw`) | Latency Ratio vs `AQ2_G64` (`< 1.0×` = Faster) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`decode_dx_t4` (`SHVQ1_G64`, `1.25 bpw`)** | `12288 × 4096` | **`0.0367 ms`** | `0.0516 ms` | `0.1320 ms` | **`0.712×` (`1.41×` faster than `AQ2`, `3.60×` vs `SHVQ2`)** |
| **`decode_dx_t4` (`SHVQ15_G64`, `1.75 bpw`)** | `12288 × 4096` | **`0.0480 ms`** | `0.0627 ms` | `0.1320 ms` | **`0.765×` (`1.31×` faster than `AQ2`, `2.75×` vs `SHVQ2`)** |
| **`moe_gateup_glm` (`SHVQ1_G64`)** | `k=8 · 4096 × 2048` | **`0.0517 ms`** | `0.0592 ms` | `0.0654 ms` | **`0.872×` (`1.15×` faster than `AQ2`)** |
| **`moe_gateup_fn` (`SHVQ1_G64`)** | `k=10 · 2048 × 4096` | **`0.0435 ms`** | `0.0512 ms` | `0.1223 ms` | **`0.850×` (`1.18×` faster than `AQ2`, `2.81×` vs `SHVQ2`)** |
| **`moe_down_combine` (`SHVQ1_G64`)** | `k=8 · 2048 × 2048` | **`0.0606 ms`** | `0.0781 ms` | `0.0584 ms` | **`0.776×` (`1.29×` faster than `AQ2`)** |
| **`prefill_nax_f32` (`SHVQ1_G64`)** | `m=64 · 4096 × 4096` | **`0.0784 ms`** | `0.0887 ms` | `0.3073 ms` | **`0.884×` (`3.92×` faster than `SHVQ2`)** |
| **`prefill_nax_f32` (`SHVQ15_G64`)** | `m=64 · 4096 × 4096` | **`0.1518 ms`** | `0.0817 ms` | `0.3073 ms` | `1.858×` vs `AQ2` (**`2.02×` faster than `SHVQ2`**) |

### 2. Multi-Format `DSpine` Drafter Qualification on `Qwen3.8-27B-QWP_4` (`5` Alternating Rounds, Novel Swift Prompt)

*Provenance note:* Sub-2-bit drafter packs were quantized via `pack_dflash.py --quant {shvq15_g64,shvq1_g64}` from standard-domain `BF16` reconstructed from `Qwen3.8-27B-DSpine-b16-QWP_4` (`dequant_hq4_g32_m5`); the `Qwen3.8-27B-QWP_4` target verifier is untouched. Every single run (`35/35` across all 7 arms) produced the **identical stdout `SHA-256` (`fec7456a...`, `0.0%` target quality loss)**, and `Qwen3.8-27B` + `DSpine-b16-shvq15g64` scored **`9/10` (`90%`)** on `llmprobe` `code-10` (matching serial `9/10`). On open-ended novel prose/code where draft acceptance is `~3.0–3.4` tokens/round, `B=8` (`M=8` row-paired target verify) outperforms `B=16` (`M=16` padded target GEMM tile):

| Arm (`Qwen3.8-27B-QWP_4` Target) | Drafter `.qwp` Size | Resident RAM | Mean Emitted / Round | Decode Median (MAD) | Speedup vs Serial | Output Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `serial` (`--mtp-drafts 0`) | — | `16.62 GiB` | `1.00 tok` | `29.71 tok/s` (`0.35`) | `1.000×` | `SHA-256` exact |
| `dspine_hq4_b8` (`HQ4_G32_M5`, `5.00 bpw`) | `1,595.53 MiB` | `19.79 GiB` | `3.34 tok` | **`50.58 tok/s`** (`0.34`) | **`1.702×`** | `SHA-256` exact |
| **`dspine_shvq15_b8` (`SHVQ15_G64`, `1.75 bpw`)** | **`925.22 MiB` (`-42.0%`)** | **`19.05 GiB` (`-0.74 GiB`)** | **`3.02 tok` (`90.4%`)** | **`36.52 tok/s`** (`1.17`) | **`1.229×`** | **`SHA-256` exact (`9/10` code)** |
| `dspine_shvq1_b8` (`SHVQ1_G64`, `1.25 bpw`) | **`822.10 MiB` (`-48.5%`)** | **`18.93 GiB` (`-0.86 GiB`)** | `2.19 tok` | `27.77 tok/s` (`0.53`) | `0.935×` | `SHA-256` exact |

### 3. `QNGRAM v3 VQ4_G32` vs `VQ2_G32` PLE Table Qualification (`Qwen3.8-Flash-Next`, `320,001,536` Entries × `160D`)

| PLE Format (`ngram.bin`) | Row Bytes / bpw | Rows per `4096 B` Sector | Full Table Size (`UMA` Saved) | Mean Cosine / Rel RMSE | `480×1` Decode Gather | `480×512` Prefill Gather |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `QNGRAM v3 VQ2_G32` (`dtype=3`, 2D) | `90 B` (`4.50 bpw`) | `45` | `27.13 GiB` *(baseline)* | — | `0.0132 ms` | `0.5088 ms` |
| **`QNGRAM v3 VQ4_G32` (`dtype=4`, 4D)** | **`50 B` (`2.50 bpw`)** | **`81`** | **`15.07 GiB` (`-12.06 GiB` / `-44.4%`)** | **`0.9557` / `0.2943`** | **`0.0135 ms` (`1.029×`)** | **`0.4672 ms` (`0.917×`, `+9.0%`)** |

### 4. `v0.16.0` Flagship 4-Pack Zero-Regression Gate (`Scripts/paired_perf.py --strict`, `v0.15.1` vs `v0.16.0`)

| Flagship Model Pack | Prefill Ratio (MAD) | Decode Ratio (MAD) | Planned Weight / Residency Toggles | `llmprobe` `code-10` | Determinism & `16K` 3-Needle |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.6-35B-A3B-QWP_4` | **`1.0235×`** (`0.0038`) | **`0.9979×`** (`0.0260`) | Identical (`20.44 GiB` `--load-vision` / `--no-load-vision`) | **`9/10`** | `SHA-256` exact (`2/3` both) |
| `Qwen3.8-27B-QWP_4` | **`0.9949×`** (`0.0060`) | **`1.0003×`** (`0.0094`) | Identical (`15.17 GiB` `--load-vision` / `--no-load-vision`) | **`9/10`** | `SHA-256` exact (**`3/3`**) |
| `Qwen3.8-Flash-Next-QWP-Mixed` | **`1.0097×`** (`0.0066`) | **`1.0011×`** (`0.0018`) | Identical (`98.42 GiB` GPU PLE / `71.29 GiB` `--stream-ngrams`) | **`9/10`** | `SHA-256` exact (**`3/3`**) |
| `GLM-5.3-Flash-QWP-Mixed` | **`0.9916×`** (`0.0178`) | **`0.9889×`** (`0.0228`) | Identical (`98.56 GiB` `SHVQ4_G32 + SHVQ2/3_G64`) | **`9/10`** | `SHA-256` exact (**`3/3`**) |

## Generalized NoPE MLA, `SHVQ` Direct/SRAM LUTs, UMA Scratch Tightening & `v0.17.0` Qualification

Measured on an idle (`0% / 0%` baseline GPU utilization) Apple M5 Max (`Mac17,6`, 18-core CPU, 40-core Apple10 NAX GPU, 128 GB Unified Memory, 585 GB/s DRAM, macOS 26+) via `Scripts/paired_perf.py --strict` (`5` cooled alternating pairs + `1` warmup), `qwg serve` + `llmprobe`, and long-context needle harnesses (`--kv-mode q4 --temperature 0`):

| Flagship Model Pack | Paired Prefill (`tok/s` · Ratio) | Paired Decode (`tok/s` · Ratio) | UMA / GPU Memory & Residency Toggles | `llmprobe` `code-10` | Determinism & Long-Ctx 3-Needle |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`GLM-5.3-Flash-QWP-Mixed`** | `145.8 →` **`1,005.9`** (**`6.92×`**, `869` serve) | `23.81 →` **`44.64`** (**`1.88×`**, `46.4` serve)<br>MTP-1: `23.44 →` **`47.59`** (**`2.03×`**, `50.7` serve) | `fixed_scratch` `6.96 →` **`4.31 GiB`** (`-2.65 GiB`), `288/288` exp (`cold=0`), `0` allocs | **`9/10`** (`1.97×` faster) | `5/5 SHA-256` exact · **`3/3`** (`15K`, `60K`, `130K`, **`242.5K` @ `743 / 45.0`**) |
| **`Qwen3.6-35B-A3B-QWP_4`** | `6,153.6 →` **`6,146.9`** (`0.9985×`) | `130.24 →` **`129.79`** (`0.9939×`)<br>MTP-1: `143.80 →` **`146.57`** (`1.019×`) | MTP-1 RSS **`-1.02 GiB`** (`23.55 → 22.53 GiB`); `--no-load-vision` `-1.66 GiB`, `0` allocs | **`9/10`** | `5/5 SHA-256` exact · **`3/3`** (`@16K`) |
| **`Qwen3.8-Flash-Next-QWP-Mixed`** | `2,715.5 →` **`2,667.8`** (`1.0009×` paired) | `52.71 →` **`52.88`** (`1.0049×`)<br>MTP-1: `72.01 →` **`72.33`** (`1.0077×`) | `--stream-ngrams` `107.00 →` **`79.88 GiB`** GPU (`-27.12 GiB`); `--no-load-vision` `-1.66 GiB`, `0` allocs | **`9/10`** | `5/5 SHA-256` exact · **`3/3`** (`@15K`) |
| **`Qwen3.8-27B-QWP_4` (+ `DSpine-b16`)** | `843.6 →` **`840.6`** (`0.9959×`)<br>MTP-3: `877.9 →` **`880.8`** (`1.0026×`) | `29.63 →` **`29.59`** (`0.9987×`)<br>DSpine: `44.41 →` **`44.49`** / `50.22 →` **`50.14`** (`1.00×`) | `prefillBytesPerToken` `760 →` **`500 KB`**; `--no-load-vision` `-1.43 GiB`, `0` allocs | **`9/10`** (serial & DSpine) | `5/5 SHA-256` exact · **`3/3`** (`@15K`) |

### Full `llmprobe` (`--full` + 100-Task `code`) Verification on `GLM-5.3-Flash` (`v0.17.1`)

Uncontested (`0% / 0%` GPU idle, `114.13 GiB` free+reclaimable RAM) `llmprobe v0.6.16` `--full` (`1,489,839` tokens: `1,394,256` in + `95,583` out, `0` HTTP errors) plus `--eval-suite code --reasoning off` (`100` tasks) against `GLM-5.3-Flash-QWP-Mixed` (`--kv-mode q4 --context-tokens 65536 --mtp-backend standard --mtp-drafts 1 --no-load-vision`, automatic `>= 75%` UMA prefill-scratch eviction active):

| `llmprobe` Suite / Phase | Score / Result | Key Sub-Metrics |
| :--- | :---: | :--- |
| **API Conformance (`conformance`, `--full`)** | **`184 / 184` (`100%`)** | Core endpoints **`9/9` (`100%`)**, Extended `10/15`, Frontier `1/10`, Ollama `/api/chat` & `/api/tags`, `0` failures, `0` warnings |
| **Model Capability (`capability`)** | **`37 / 37` (`100%`, `strong`)** | `tool-selection` `6/6`, `tool-restraint` `6/6`, `tool-args` `6/6`, `multiturn` `3/3`, `instructions` `3/3`, `json-discipline` `6/6`, `16 KB` `long-context` `1/1`, `reasoning` `3/3`, `knowledge` `3/3` |
| **100-Task Coding Eval (`--eval-suite code`)** | **`81 / 100` (`81.0%`)** | **HumanEval `46 / 50` (`92.0%`)** · **MBPP `35 / 50` (`70.0%`)** · `code-10` `9/10` · `AIME 2025` `2/2` · `nested-schema` `3/3` |
| **Agentic Execution (`agentic`, `88` tasks)** | **`66 / 88` (`75.0%`)** | `3/3` workspace `agentic-*` read/edit/indirect · `3/5` multi-file `coding-*` · `60/80` multi-step adversarial `tc*` |
| **Engine Fidelity (`fidelity`)** | **`99.74%`** | Correctness **`36/36` (`100%`)** · Greedy determinism **`3/3` (`100%`)** · Logprob consistency **`36/36` (`100%`)** · Confidence `98.96%` (`top-1 prob 0.891`, `margin 0.822`) |
| **Server Throughput & Prefix Cache (`bench`)** | **`53.6` pred / `45.6 tok/s` novel (`1.98/step`)** | `9.4K` prefill **`825.3 tok/s` med (`816–833`, `869` cold peak)** · Warm prefix cache **`96×` (`1,728 → 18 ms`, `1,419/1,419` tok; `10 ms` / `193×` standalone)** |
| **Sustained Thermal Load (`21m 3s`) & Scaling (`0.5K → 65.6K`)** | **Steady `+5.4%` (`41.1 → 43.3 tok/s`)** | Prefill / spec decode (`tok/step`): `0.5K` `658 / 39.4 (1.96)` · `4.2K` `790 / 44.8 (1.96)` · `8.3K` `814 / 43.1 (1.94)` · `16.3K` `828 / 41.7 (1.90)` · `32.8K` `817 / 35.3 (1.96)` · **`65.6K` `780 / 42.3 (1.98)`** |

## Native `ERNIE-5.5-Flash` (`HCA` + `MLA-DSA` + `Latent-MoE` + `ECHO`) & `v0.18.0` Qualification

`ERNIE-5.5-Flash-Base` (`280B` total / `14B` active + `0.36B` shared-Layer-43 ECHO, `37` HCA + `6` decoupled-RoPE `MLA-DSA` + `42` `512`-expert `SituAndMul` Latent-MoE layers) compresses into **`81.61 GiB` (`2.52 bpw`)** (`HQ8_G32` trunk + `SHVQ15_G64` routed gate/up + `SHVQ3_G64` routed down; `mean_kl = 0.1757` nats/tok and `79.69%` top-1 agreement vs `BF16` teacher across 64 positions). Apple10 `32`-head `qwg_hca_attn_nax`, Grouped-NAX `ShvqTgLut` SRAM staging, density-aware MoE crossover (`groupedNaxMinRows = 26`, `minNax = 16`), and `BM=16/32` `gemmBatchedH16` lift Phase 2 prefill across every context regime (`t11_zh` `84.8 → 89.2 tok/s` `1.052×`, `t29_code` `178.1 → 211.4` **`1.185×`**, `t512` `756.0 → 825.3` **`1.092×`**, `t19k` `788.6 → 855.9` **`1.130×`**, peak `898.9` @18.8K). Built-in ECHO (`d=1`) accelerates serial decode by **`+28.1%`** (`31.39 → 40.22 tok/s`, peak `42.57` @18.8K, `89.5–100%` accept), `.qwcache` cuts `19.3K`-token repo TTFT **`78.59×`** (`22.79 s → 0.29 s`, `111.42 MiB`), and `18.8K`/`149.5K`/`300K` 3-needle checks all score **`3/3`** (`603.6 / 37.93` @149.5K; `302.6 / 16.28` @300K with `>262K` Weight-SVD HCA `e-means` + `64H` MLA `e-means`), with `1M` (`1,048,576`) context 100% UMA-resident (`87.59 GiB` planned / `91.31 GiB` RSS).

### Cross-Flagship `master` (`v0.17.1`) vs `v0.18.0` 4-Category Gate (`Scripts/paired_perf.py --strict`)

Measured on an idle (`0% / 0%` GPU) Apple M5 Max (`Mac17,6`, 128 GB UMA) via 5 alternating pairs + 1 warmup (`--no-profile --kv-mode q4 --temperature 0 --context-tokens 4096`):

| Flagship Model Pack | Throughput (Prefill · Decode vs `v0.17.1`) | UMA / GPU Memory & Residency Toggles | `llmprobe` Task Evaluation | Determinism & Needle Fidelity |
| :--- | :--- | :--- | :--- | :--- |
| **`GLM-5.3-Flash-QWP-Mixed`** | Serial `584.3 →` **`585.2`** (`1.0009×`, MAD `0.0041`) / `47.24 →` **`47.07`** (`0.9977×`, MAD `0.0002`)<br>MTP-1 `583.1 →` **`583.0`** (`0.9997×`) / `50.06 →` **`50.08`** (`0.9988×`, MAD `0.0016`) | `102.46 GiB` RSS / `100.61 GiB` planned (`0` allocs); `draftHeadArgmaxPartialsBytes` (`55297ddd`) | **`9 / 10`** `code-10` | **`5 / 5 SHA-256`** exact · **`3 / 3`** `16K` needle (`935.5 / 45.74 tok/s`, `104.99 GiB` RSS) |
| **`Qwen3.6-35B-A3B-QWP_4`** | `3,517.1 →` **`3,516.9`** (`1.0001×`, MAD `0.0017`) / `145.83 →` **`143.59`** (`0.9840×`, MAD `0.0034`) · `T=41` `905.4 →` **`907.6`** (`0.9968×`) | `21.95 GiB` RSS / `21.54 GiB` planned (`0` allocs); `--load-vision`/`--no-load-vision` `SHA-256` exact | **`9 / 10`** `code-10` | **`5 / 5 SHA-256`** exact · `2 / 3` `16K` no-LSA (`6,009.8 / 132.59`; `3 / 3` with LSA) |
| **`Qwen3.8-Flash-Next-QWP-Mixed`** | `1,510.2 →` **`1,518.0`** (`0.9916×`, MAD `0.0177`) / `59.39 →` **`59.15`** (`0.9958×`, MAD `0.0010`) | `--no-stream-ngrams` `106.24 GiB` → `--stream-ngrams` **`79.17 GiB`** planned (`-27.07 GiB` GPU UMA, `10.77 GiB` RSS, `0` allocs) | **`9 / 10`** `code-10` | **`5 / 5 SHA-256`** exact · **`3 / 3`** `16K` needle (`2,791.8 / 66.82 tok/s`) |
| **`Qwen3.8-27B-QWP_4` (+ `DSpine-b16`)** | `925.2 →` **`925.5`** (`1.0003×`, MAD `0.0013`) / `31.14 →` **`31.16`** (`0.9990×`) · `T=41` `415.6 →` **`414.8`** (`0.9981×`)<br>`DSpine-b16`: `43.06 →` **`43.10`** (**`1.0014×`**) | `16.48–16.50 GiB` RSS / `15.61 GiB` planned (`DSpine`: `19.64 GiB` RSS, `0` allocs); `--load-vision`/`--no-load-vision` `SHA-256` exact | **`9 / 10`** `code-10` | **`5 / 5 SHA-256`** exact (`3 / 3` `DSpine` exact) · **`3 / 3`** `16K` needle (`794.4 / 48.01 tok/s`) |
| **`ERNIE-5.5-Flash-Base-QWP-Mixed`** *(New)* | Prefill `825.3` (`578`) · `855.9–898.9` (`18.8K`) · `603.6` (`149.5K`) · `302.6` (`300K`) · `.qwcache` `0.29 s` (**`78.59×`**)<br>Decode `31.39` (`d=0`) → **`40.22 tok/s`** (`ECHO d=1`, `+28.1%`, peak `42.57`) | **`85.74 GiB`** planned / `86.25 GiB` RSS (`4/4` vision×ngram toggles `SHA-256` exact) · **`1M` `87.59 GiB` planned / `91.31 GiB` RSS** (`0` allocs) | `1 / 10` chat `code-10` *(Base checkpoint)* · `--bench-only` **`37.0 tok/s`** med (`+15.4%` improved drift) | **`3 / 3`** `18.8K`, `149.5K`, `300K` needles · Teacher-KL **`0.1757`** (`79.69%` top-1) |

## FlashNext / `Edge0-145B` `3K` Prefill Wave, `>256K` Qualification & `v0.20.0` 6-Flagship Gate

Measured on an idle (`0% / 0%` GPU) Apple M5 Max (`Mac17,6`, 128 GB UMA) comparing fresh release `v0.19.1` (`b5fc673f`) vs `v0.20.0` (`93893f4a`, `--kv-mode q4 --temperature 0 --no-profile --prefill-chunk-size 4096`):

### 1. Paired Interleaved `512–256K` Prefill Sweep (`min-of-2` GPU `tok/s`, `0` Steady Allocs)

| Context Target | `Qwen3.8-Flash-Next` (`v0.19.1 → v0.20.0`) | Ratio | `Edge0-145B` (`v0.19.1 → v0.20.0`) | Ratio |
| :--- | :---: | :---: | :---: | :---: |
| `512` (`522` tok, res) | `2,045.4 →` **`2,072.9`** | `1.0134×` | `1,943.4 →` **`1,945.8`** | `1.0012×` |
| `2,048` (`2,058` tok, res) | `2,911.6 →` **`2,941.3`** | `1.0102×` | `2,545.5 →` **`2,543.4`** | `0.9992×` |
| `8,192` (`8,192` tok, res) | `3,015.5 →` **`3,034.8`** | `1.0064×` | `2,542.5 →` **`2,568.4`** | `1.0102×` |
| `32,768` (`32,764` tok) | `2,700.0 →` **`2,724.7`** *(stream)* | `1.0091×` | `2,183.6 →` **`2,291.8`** *(res)* | **`1.0496×`** |
| `65,536` (`65,536` tok) | `1,846.5 →` **`2,385.1`** *(stream)* | **`1.2917×`** | `2,103.5 →` **`2,132.3`** *(res)* | `1.0137×` |
| `131,072` (`131,084` tok, stream) | `1,858.7 →` **`1,909.0`** | **`1.0271×`** | `1,967.6 →` **`2,051.7`** | **`1.0427×`** |
| `256,000` (`255,992` tok, stream) | `1,761.0 →` **`1,839.7`** | **`1.0447×`** | `1,850.2 →` **`1,899.3`** | **`1.0265×`** |

*Prefill chunk scaling (`512 → 2048 → 4096`): `Qwen3.8-Flash-Next` `2,046.6 → 2,888.3 → 3,027.6 tok/s` (`@8K`), `1,851.8 → 2,640.4 → 2,763.4` (`@32K`); `Edge0-145B` `1,952.5 → 2,467.9 → 2,474.4` (`@8K`), `1,710.3 → 2,297.7 → 2,351.7` (`@32K`).*

### 2. `Edge0-145B` Beyond-`256K` (`320K → 1M`) Qualification & 64-Bit PLE Arena Parity

| Check / Regime | Planned UMA / Available | Status / Result (`allocs = 0`) | Notes |
| :--- | :---: | :---: | :--- |
| `320K` / `512K` / `1M` (`q4 --stream-ngrams`) | `61.84` / `63.99` / **`69.73 GiB`** (`/ 107.52`) | Admitted (`rc=0`, `0` allocs) | Above `262,144` card limit |
| **`1M` `q8 --no-stream-ngrams` (GPU PLE)** | **`102.99 / 107.52 GiB`** | Admitted (`rc=0`, `0` allocs) | Verifies `64`-bit `ulong` PLE gather offsets `>16 GiB` |
| Law 12 refusal guards (`1M f16`, `--os-reserve 65`, `2M` cap) | Over budget / out of range | Clean `rc=1` (`0` SIGTRAPs) | `contextDoesNotFit` / `QWKnob` validation |
| `16K` / `128K` 3-needle passkeys (`q4`) | Resident / `--stream-ngrams` | **`3/3`** @ **`2,507.8`** / **`1,918.7 tok/s`** | `SHA-256` prefix `4ebbde8d60f7` |
| **`300K` Beyond-Card 3-Needle** (`1.25×` YaRN & Raw RoPE) | `61.84 GiB` (`--stream-ngrams`) | **`3/3`** @ **`1,885.5`** (`1.25×`) & **`1,882.6`** (`1.0×`) | Identical `4ebbde8d60f7` output |

### 3. `v0.20.0` Law 9 6-Flagship 4-Category Verification (`v0.19.1 → v0.20.0`)

| Flagship Model Pack | Paired Prefill & Decode (`min-of-2`) | UMA / Residency (`0` allocs) | `llmprobe` `code-10` | Determinism & `16K` Needle |
| :--- | :--- | :--- | :---: | :--- |
| **`Edge0-145B-QWP-Mixed`** | Pre `2,538.7 →` **`2,572.0`** (`1.0131×`)<br>Dec `44.22 →` **`44.19`** · MTP-3 `61.31 →` **`67.59`** (**`1.1024×`**) | `85.36 GiB` res / `58.30 GiB` stream (`-27.06 GiB`) | **`9 / 10`** (`5/5` HE, `4/5` MBPP) | `SHA-256` exact (`d0`: `ef4734bc883a`) · **`3/3`** (`2,504.5 tok/s`) |
| **`Qwen3.8-Flash-Next-QWP-Mixed`** | Pre `2,915.9 →` **`2,947.3`** (`1.0108×`)<br>Dec `53.87 →` **`53.42`** · MTP-3 `78.27 →` **`79.91`** (**`1.0210×`**) | `100.66 GiB` res / `73.59 GiB` stream (`-27.07 GiB`) | **`9 / 10`** (`5/5` HE, `4/5` MBPP) | `SHA-256` exact (`d0`: `8bd771edd57b`) · **`3/3`** (`2,983.7 tok/s`) |
| **`GLM-5.3-Flash-QWP-Mixed`** | Pre `955.0 →` **`1,014.4`** (`1.0622×`)<br>Dec `46.20 →` **`47.10`** (`1.0195×`) · MTP-3 `41.98 →` **`43.87`** (`1.0450×`) | `96.86 GiB` planned | **`9 / 10`** (`5/5` HE, `4/5` MBPP) | `SHA-256` exact · **`3/3`** (`931.3 tok/s`) |
| **`ERNIE-5.5-Flash-Base-QWP-Mixed`** | Pre `991.9 →` **`989.1`** (`0.9972×`)<br>Dec `32.43 →` **`32.54`** (`1.0034×`) · MTP-1 `39.42 →` **`39.87`** (`1.0114×`) | `80.38 GiB` planned | `3 / 10` (`3/5` HE, Base, `0` err) | `SHA-256` exact · **`3/3`** (`908.8 tok/s`) |
| **`Qwen3.6-35B-A3B-QWP_4`** | Pre `6,402.4 →` **`6,418.6`** (`1.0025×`)<br>Dec `130.50 →` **`134.39`** (`1.0298×`) · MTP-3 `194.14 →` **`194.89`** (`1.0039×`) | `20.20 GiB` planned | **`9 / 10`** (`5/5` HE, `4/5` MBPP) | `SHA-256` exact · **`3/3`** (`6,306.5 tok/s`) |
| **`Qwen3.8-27B-QWP_4` + `DSpine-b16`** | Pre `1,030.8 →` **`1,035.1`** (`1.0042×`)<br>Dec `31.03 →` **`31.28`** (`1.0081×`) · DSpine `30.33 →` **`30.37`** (`1.0013×`) | `15.40 GiB` planned | **`9 / 10`** (`5/5` HE, `4/5` MBPP) | `SHA-256` exact · **`3/3`** (`865.3 tok/s`) |

### 3. `v0.24.0` Law 9 8-Configuration Fleet Qualification (`v0.23.0` `91796ec9` vs `v0.24.0` `3c1cdf2e`)

Measured on an idle (`0% / 0%` baseline GPU) Apple M5 Max (`Mac17,6`, 128 GB UMA) via `Scripts/paired_perf.py --strict` (`5` samples + `1` warmup), interleaved `3+1`/`5+1` CLI A/B, `llmprobe`, and `16K` 3-needle parity (`--kv-mode q4 --temperature 0 --no-profile`, `0` steady-state allocations):

| Configuration | Throughput (`master -> v0.24.0`, `tok/s`) | UMA / Residency Toggles (`0` allocs) | `llmprobe` Conformance & Eval | Determinism & `16K` Needle |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen3.8-Flash-Next` + `DFlash2-shvq4g32`** | `d=0`: `51.73 ->` **`51.14`** (`0.989x`) · `mtp-3`: `66.94 ->` **`68.31`** (`1.006x`)<br>3-way `df2` (`3110a1db`): `p4k` **`76.25`** (`+13.2%`) · `p8k` **`65.92`** (`+12.8%` vs `47c43a64`) · `novel` **`84.40`** · `code` **`90.22`** (`+6.7%`) · `16K` **`82.34`** (`+71.0%`) | `shvq4g32` **`-0.80 GiB`** vs `hq4g32` (`72.81` vs `73.61 GiB` plan)<br>`--stream-ngrams`: `72.81 GiB` vs `99.87 GiB` (`--load-vision` toggle exact) | **`191 / 191`** (`100%`) · **`83 / 100`** Code-100 (`49/50` HE, `34/50` MBPP) · `75/88` agentic · `100%` fidelity | `SHA-256` exact (`d=0`, `mtp-3`, `dflash2`, `.qwcache`) · **`3/3`** (`d2f083d6def5`) |
| **`Qwen3.8-27B` (`DFlash2`)** | `d=0`: `29.14 ->` **`29.14`** (`1.001x`) · `5+1`: `novel` `59.49 ->` **`59.21`**, `code` `54.66 ->` **`54.91`** · `w8`: `38.10 ->` **`37.91`** (`65.8` serve / `118.2` spec) | `plan 15.83 ->` **`15.58 GiB`**, `rss 18.36 ->` **`18.11 GiB`**; vision toggles `15.39 GiB` | **`61 / 61`** (`100%`) · **`9 / 10`** Code-10 | `SHA-256` exact (`d=0` & `spec`) · **`3/3`** (`5f3ee921b4b3`) |
| **`Qwen3.8-27B` (`DSpine-b16`)** | `w16` `3+1`: `46.49 ->` **`55.05`** (`66.0` serve / `136.8` spec) | `plan 15.86 ->` **`15.61 GiB`**, `rss 19.51 ->` **`19.18 GiB`** | **`61 / 61`** (`100%`) · **`9 / 10`** Code-10 | `SHA-256` exact (`6198766c7dd6`) |
| **`Qwen3.6-35B-A3B-QWP_4`** | `d=0`: `127.34 ->` **`127.52`** (`0.999x`) · `mtp-3`: `148.83 ->` **`151.32`** (`164.7` serve / `5,996` pre / `246.3` spec) | `20.76 GiB` plan / `21.16 GiB` RSS; vision toggles `20.19 GiB` | **`61 / 61`** (`100%`) · **`9 / 10`** Code-10 | `SHA-256` exact (`2/3` @ 64 tok `93f162ca4ea9`; **`3/3`** @ 96 tok `983ed6f35a9f`) |
| **`SenseNova-Loop-9B-Preview`** | `d=0`: `48.96 ->` **`49.14`** (`1.004x`) · `mtp-3`: `102.80 ->` **`103.70`** (`86.8` serve / `1,525` pre / `168.0` spec) | `5.23 GiB` plan / `5.56 GiB` RSS; vision toggles `4.97 GiB` | **`61 / 61`** (`100%`) · **`8 / 10`** Code-10 | `SHA-256` exact (`d2f083d6def5`) · **`3/3`** |
| **`GLM-5.3-Flash-QWP-Mixed`** | `d=0`: `44.41 ->` **`45.27`** (`1.021x`) · `mtp-5`: `44.50 ->` **`44.76`** (`51.4` serve / `745.5` pre / `66.8` spec) | `99.32 GiB` plan / `101.10 GiB` RSS; vision toggles `96.83 GiB` | **`61 / 61`** (`100%`) · **`9 / 10`** Code-10 | `SHA-256` exact (`d2f083d6def5`) · **`3/3`** |
| **`ERNIE-5.5-Flash-Base`** | `d=0`: `34.00 ->` **`34.16`** (`1.005x`) · `mtp-5`: `47.57 ->` **`47.34`** (`48.1` bench / `897.9` pre) | `80.52 GiB` plan / `80.76 GiB` RSS | `--bench-only` · **`4 / 10`** Code-10 (`1024` cap, Base) | `SHA-256` exact (`3e2b2d9956e2`) · **`3/3`** |
| **`Edge0-145B` (`--stream-ngrams`)** | `d=0`: `41.39 ->` **`41.55`** (`0.997x`) · `mtp-3`: `66.47 ->` **`66.56`** (`79.2` serve / `1,814` pre / `137.4` spec) | `qwg plan` **`ADMIT`** (`79.82 / 137.44 GB`); `58.30 GiB` stream vs `85.36 GiB` `--no-stream-ngrams` | **`61 / 61`** (`100%`) · **`9 / 10`** Code-10 | `SHA-256` exact (`d2f083d6def5`) · **`3/3`** |

### 4. `v0.25.0` Law 9 8-Configuration Fleet, Zero-Workaround & Server Qualification (`v0.24.1` vs `v0.25.0`)

Measured on an idle Apple M5 Max (`Mac17,6`, 128 GB UMA) across:
- **Paired interleaved CLI A/B (`Scripts/paired_perf.py`, `5` samples + `1` warmup, `--kv-mode q4 --temperature 0 --no-profile`, `0` allocs):** `Qwen3.8-27B` serial (`31.63 -> 31.54 tok/s`, `0.9978x` dec · `785.3 -> 785.8` `1.0015x` pre), `Qwen3.8-27B + DSpine-b16` (`80.96 -> 80.94`, `0.9991x` dec · `719.1 -> 703.4` `0.9782x` pre), and `Qwen3.8-Flash-Next` strict (`82.47 -> 82.31`, `0.9987x` dec · `921.8 -> 923.7` `1.0033x` pre), all `output_hashes_match=True`.
- **Zero-workaround server suite:** `Qwen3.8-Flash-Next-QWP-Mixed` (default `serve_args`, thinking on) `llmprobe --full --no-bench` **`292/292 (100%)`** (`chat 98/98`, `responses 94/94`, `messages 90/90`, `count-tokens 3/3`, `completions 3/3`, `79/88` agentic, `100%` capability & fidelity), `promptfoo` **`8/8 (100%)`**, `inspect_evals/gpqa_diamond` (`responses_api=true`) **`0.800 ± 0.1333`** (`40/40`); `ERNIE-5.5-Flash-Base` `lm_eval` `piqa --limit 50` **`acc = 0.8800 ± 0.0464`** / **`acc_norm = 0.9000 ± 0.0429`** (`100/100`).

| Configuration | Throughput (`v0.24.1 -> v0.25.0`, `llmprobe-quick`) | UMA / Residency Toggles (`0` allocs) | `llmprobe` Conformance & `Core-10` | Determinism & `16K` 3-Needle |
| :--- | :--- | :--- | :--- | :--- |
| **`SenseNova-Loop-9B-Preview`** | Dec `87.9 -> 88.9` · Spec `166.3 -> 165.8` · `4s worstTtft` `3,301 ->` **`281 ms`** · `16K` `FAIL (out of pages) ->` **`67.1 / 1,533`** | `5.74 -> 5.91 GiB` RSS · `--load-vision` serve `+1.725 GiB` (`6.849 -> 8.574`) & `exit=2` CLI refusal | `61/61 ->` **`89 / 89`** (`100%`) · **`8 / 10`** Core-10 | `9/9` `SHA-256` exact (`master == cand`) · **`3/3`** |
| **`Qwen3.6-35B-A3B-QWP_4`** | Dec `164.0 -> 166.7` · Spec `246.5 -> 247.3` · `4s worstTtft` `2,034 ->` **`219 ms`** · `16K` `FAIL (out of pages) ->` **`140.7 / 5,886`** | `21.98 -> 22.10 GiB` RSS · `--load-vision` serve `+1.738 GiB` (`21.668 -> 23.406`) | `61/61 ->` **`89 / 89`** (`100%`) · **`9 / 10`** Core-10 | `SHA-256` exact (`master == cand`) · **`3/3`** |
| **`Qwen3.8-27B` (`DSpine-b16`)** | Dec `59.1 -> 62.9` · Spec `136.0 -> 140.9` · `4s worstTtft` `7,761 ->` **`477 ms`** · `16K` `54.6 ->` **`55.7 / 862`** | `19.99 -> 20.57 GiB` RSS (`14.92 GiB` base wt; standalone `27B` `17.49 -> 17.77 GiB`) | `61/61 ->` **`89 / 89`** (`100%`) · **`10 / 10`** Core-10 | `SHA-256` exact (`master == cand`) · **`3/3`** |
| **`Qwen3.8-27B` (`DFlash2`)** | Dec `67.4 -> 68.7` · Spec `138.7 -> 138.5` · `4s worstTtft` `6,739 ->` **`477 ms`** · `16K` `FAIL (out of pages) ->` **`50.9 / 840`** | `18.88 -> 19.26 GiB` RSS (`16.63 GiB` total planned) | `61/61 ->` **`89 / 89`** (`100%`) · **`10 / 10`** Core-10 | `SHA-256` exact (`master == cand`) · **`3/3`** |
| **`Edge0-145B` (`--stream-ngrams`)** | Dec `79.9 -> 78.9` · Spec `146.8 -> 147.7` · `4s worstTtft` `639 -> 657 ms` · `16K` `FAIL (16384/16383) ->` **`77.8 / 2,104`** | `10.89 -> 10.90 GiB` RSS (`58.15 GiB` arena) · `--no-stream-ngrams` `+27.13 GiB` weights (`55.20 -> 82.33`) | `61/61 ->` **`89 / 89`** (`100%`) · **`9 / 10`** Core-10 | `SHA-256` exact (`master == cand`) · **`3/3`** |
| **`Qwen3.8-Flash-Next` (`--stream-ngrams`)** | Dec `91.6 -> 96.9` · Spec `167.3 -> 166.8` · `4s worstTtft` `650 -> 670 ms` · `16K` `FAIL (16384/16383) ->` **`91.4 / 2,485`** | `10.89 -> 10.89 GiB` RSS (`73.44 GiB` arena) · `--no-stream-ngrams` safely refused (`est 103.0G` guard) | `61/61 ->` **`89 / 89`** (`100%`) · **`9 / 10`** Core-10 (`1` @ `2048` cap) · **`292/292`** `--full` | `SHA-256` exact (`master == cand`) · **`3/3`** |
| **`GLM-5.3-Flash` (`SHVQ4/2/3`)** | Dec `41.5 -> 41.3` · Spec `66.0 -> 67.2` · `4s worstTtft` `8,320 ->` **`942 ms`** · `16K` `FAIL (greedy boundary) ->` **`37.4 / 742`** | `102.18 -> 102.45 GiB` RSS (`98.55 GiB` wt, warm cache clamped `0.00 GB`) | `61/61 ->` **`89 / 89`** (`100%`) · **`8 / 10`** Core-10 | `SHA-256` exact (`master == cand`) · **`3/3`** |
| **`ERNIE-5.5-Flash-Base` (Base)** | Dec `73.9 (48.7/99.2)` -> `49.9 (51.4/48.3 steady)` · `4s worstTtft` `6,459 ->` **`712 ms`** · `16K` `FAIL (greedy boundary) ->` **`41.4 / 956`** | `85.92 -> 85.92 GiB` RSS (`85.36 GiB` planned, `80.06 GiB` wt) | `--bench-only` · **`5 / 10`** Core-10 (`512` cap, `0` err) · `PIQA` **`88.0% / 90.0%`** | `SHA-256` exact (`master == cand`) · **`3/3`** |

### 5. `v0.28.0` Wave 5–6 Engine Qualification, Metal ViT, Tokenizer & 8-Model `llmprobe` (`v0.27.4` `6c602de1` → `v0.28.0`)

Measured on an idle (`0%` pre-run GPU, `0` external co-runners) Apple M5 Max (`Mac17,6`, 128 GB UMA, macOS 26.2+) with `Scripts/paired_perf.py --samples 5 --warmups 1`, Law 28 live `QWServer` multi-turn/multi-knob QA (`S1–S9`), and `llmprobe --full` + `Code-100`:

- **Stage 2 Paired A/B Text & Residency Parity (`0` steady allocs, zero regressions):** Every flagship pack matched frozen `v0.27.4` (`6c602de1`) text throughput within run-to-run noise with `output_hashes_match = True` and `token_counts_stable = True`: `SenseNova-Loop-9B-QWP_4` (`1,817.4 → 1,818.1` pre `1.0014×`, `51.39 → 51.13` dec `0.9951×`, `--no-load-vision` text weights `4.63 GiB`), `Maxwell-V1-Flash` (`3,645.0 → 3,624.4` `0.9940×` / `78.35 → 79.13` `1.0100×`), `Qwen3.8-27B + DFlash2 w=8` (`622.1 → 621.8` `1.0024×` / `64.69 → 64.71` `0.9997×`), `Qwen3.6-35B-A3B` (`3,848.8 → 3,851.0` `0.9977×` / `136.14 → 136.29` `1.0037×`), `Apex-35B-V1.0` (`3,912.4 → 3,912.6` `1.0001×` / `137.74 → 138.02` `0.9996×`), `Qwen3.8-Flash-Next` (`1,832.5 → 1,826.8` `0.9957×` / `50.8 → 51.0` `0.9976×`; `--no-stream-ngrams` vs `--stream-ngrams` cuts planned weights `98.42 → 71.29 GiB`, `-27.13 GiB`), `GLM-5.3-Flash` (`721.5 → 721.1` `0.9994×` / `45.40 → 45.36` `0.9991×`), and `Sage-S2.1-Flash` (`726.9 → 726.4` `0.9999×` / `33.93 → 33.69` `0.9920×`).
- **Native Metal FP16 ViT + FlashAttention (`--load-vision`) & `QWTokenizer` Paired A/B:** `SenseNova-Loop-9B` vision CLI dropped `7.19 → 4.61 s` (`0.6445×` combined wall; vision encode `3,304.67 → 807.83 ms`, **`4.09×`**; active vision weights `1.82 GB → 996.7 MB` / `950.6 MiB`, `-45.4%`) with `100%` SHA-256 parity (`sim = 1.0`, `--no-load-vision --image` exit `2`); `Qwen3.8-27B` vision CLI dropped `9.45 → 6.94 s` (`0.7340×`; encode `3,348.62 → 812.15 ms`, **`4.12×`**; weights `1.84 GB → 1.01 GB` / `961.6 MiB`) with expected FP16 ViT vs FP32 AMX divergence (`sim = 0.8856`, `token_counts_stable = True`). `QWTokenizer` pure-ASCII skip + zero-alloc BPE sped up `2K` tokenization `1.899×` (`SenseNova`: `0.6905 → 0.3625 ms`) / `1.876×` (`Qwen3.8-27B`: `0.6894 → 0.3632 ms`) and `32K` `1.666×` (`10.6238 → 6.3640 ms`) / `1.658×` (`10.5415 → 6.3534 ms`) with `4/4` bit-exact token-ID identity.
- **Law 28 Live `QWServer` Multi-Turn & Multi-Knob QA (`S1–S9`, `36/36 PASS`, `0` server errors):** Passed all 9 scenarios across `SenseNova-Loop-9B` (`cache_read = [0, 389, 417]`), `Qwen3.6-35B-A3B` (`[0, 389, 417]`), `Qwen3.8-27B + DFlash2` (`[0, 389, 425]`), and `Qwen3.8-Flash-Next` (`[0, 393, 425]`), verifying ordered client JSON root preservation (`QWJson.orderedRootUserInfoKey`) for deterministic warm prefix cache hits.

| Model Configuration (`v0.28.0`) | Conformance / Cap / Fidelity | Agentic | `Code-100` (`HE` / `MBPP`) | Server `Dec / Pre / TTFT` · `Spec (tok/step)` · Cache · Drift |
| :--- | :---: | :---: | :---: | :--- |
| **`SenseNova-Loop-9B-QWP_4`** | `291/291` · `100%` · `100%` | `65/88 (73.9%)` | **`61/100`** (`36/50` · `25/50`) | `56.0 / 1,730.9 / 98 ms` · Spec `147.7 / 54.0` (`4.17`) · `86.1×` (`775→9 ms`) · `+1.8%` |
| **`Maxwell-V1-Flash-HQ8-SHVQ3D4`** | `291/291` · `100%` · `100%` | `50/88 (56.8%)` | **`59/100`** (`35/50` · `24/50`) | `104.0 / 3,568.6 / 84 ms` · Spec `151.6 / 88.9` (`3.49`) · `47.3×` (`331→7 ms`) · `+0.5%` |
| **`Qwen3.8-27B` + `DSpine-b16` (`w=16`)** | `291/291` · `100%` · `100%` | `76/88 (86.4%)` | **`75/100`** (`44/50` · `31/50`) | `71.7 / 849.5 / 192 ms` · Spec `125.0 / 46.9` · `157.5×` (`1,890→12 ms`) · `+0.6%` |
| **`Qwen3.8-27B` + `DFlash2` (`w=8`, bench)** | — | — | — | `70.1 / 874.1 / 200 ms` · Spec `118.8 / 49.3` (`6.19`) · `173.1×` (`1,904→11 ms`) · `+1.9%` |
| **`Qwen3.6-35B-A3B-QWP_4`** | `291/291` · `97.3%` · `99.19%` | `66/88 (75.0%)` | **`81/100`** (`48/50` · `33/50`) | `171.9 / 5,436.3 / 68 ms` · Spec `199.0 / 157.1` (`2.34`) · `37.3×` (`298→8 ms`) · `-1.3%` |
| **`Apex-35B-V1.0-QWP_4`** | `291/291` · `97.3%` · `100%` | `59/88 (67.0%)` | **`72/100`** (`43/50` · `29/50`) | `171.3 / 4,827.8 / 81 ms` · Spec `261.1 / 141.4` (`3.46`) · `19.2×` (`327→17 ms`) · `+8.2%` |
| **`Qwen3.8-Flash-Next` (`stream + DF2 w=8`)** | `291/291` · `100%` · `100%` | `74/88 (84.1%)` | **`83/100`** (`48/50` · `35/50`) | `79.1 / 2,434.5 / 134 ms` · Spec `135.8 / 71.4` (`5.05`) · `60.3×` (`663→11 ms`) · `+3.7%` |
| **`GLM-5.3-Flash-QWP-Mixed`** *(1)* | `292/292` · `100%` · `100%` | `72/88 (81.8%)` | **`80/100`** (`46/50` · `34/50`) | `50.8 / 844.3 / 346 ms` · Spec `52.8 / 47.1` (`1.79`) · `99.8×` (`1,796→18 ms`) · `+0.2%` |
| **`Sage-S2.1-Flash` (`SHVQ2/3`)** *(1, 2)* | `291/292` · `100%` · `99.39%` | `70/88 (79.5%)` | **`81/100`** (`45/50` · `36/50`) | `42.4 / 845.7 / 328 ms` · Spec `49.6 / 39.9` (`1.98`) · `100.8×` (`1,814→18 ms`) · `-0.5%` |

*(1) `GLM-5.3-Flash` and `Sage-S2.1-Flash` launched with `--context-tokens 65536`; the `~65.5k` probe rung (`65,658` tokens > `65,536`) returns clean HTTP `400` as expected.* *(2) `Sage-S2.1-Flash` retains `36/36` fidelity correctness and `3/3` determinism checks while exhibiting a pre-existing intermittent FP tie in `chat-seed` (`"**Velvet Thunder** — soft meets loud, in"` token `741` vs `"wh"` `845`) verified identically on frozen `v0.27.4`/`6c602de1` (`2/10` cycles) and candidate (`1/6`).*

### 6. `v0.28.1` LSA Prefill/Selector, Out-of-Place GDN Verify & DFlash2 Window Seeding (`v0.28.0` `44d07982` → `v0.28.1`)

Measured on Apple M5 Max (`Mac17,6`, 128 GB UMA, macOS 26.2+) with 3-round interleaved paired A/B (`master` `44d07982` vs candidate `1d051005`, `--no-profile --no-prefix-cache --no-thinking --no-load-vision --mtp-draft-strategy neural`, `steady-state allocs: 0`):

| Model Configuration (`v0.28.1`) | Throughput (`master → cand`, prefill GPU med / dec max or med) | UMA / GPU Memory & Residency Toggles | `llmprobe` Task Eval | Determinism & Parity |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen3.8-27B` + `DFlash2` (`w=8`, `2K/16K/32K`)** | `2K` (`f16`/`q8`/`q4`): `1032.8→1068.3` (`+3.44%`) / `969.6→974.4` (`+0.50%`) / `1061.7→1072.5` (`+1.02%`); Dec max `58.68→59.22`, `58.50→59.04`, `62.43→63.08`; `16K` (`f16`/`q8`/`q4`): `660.6→723.5` (`+9.52%`) / `709.5→731.5` (`+3.10%`) / `661.5→665.1` (`+0.54%` w/ `26%–34%` UI spikes; `752.4→818.7` `+8.81%` & dec `40.92→48.19` `+17.77%` on clean-GPU `out/slice4_2_q4_ab.json`); `32K` (`f16`/`q8`/`q4`): `688.2→675.6` (`-1.83%`, `40%` r0 UI spike; clean r2 `711.9→739.4` `+3.86%`) / `737.9→772.5` (`+4.69%`, dec med `-6.52%` on 22 vs 21 rounds from `i8_body` word diff) / `759.7→783.6` (`+3.15%`, dec `40.96→41.48`) | `19.08→19.10 GiB` (`2K/f16`), `19.86→19.88` (`16K/f16`), `20.92→20.92` (`32K/f16`), `19.42→19.41` (`32K/q4`); `--no-load-vision` vs `--load-vision`: `18.38→19.39 GiB` (`-1.01 GiB`) | Not run (`llmprobe` binary not installed; `i8_body` matches dense `master`, `< 2e-3` vs general across `hd256`/`hd128` `q8`/`q4`) | **`9/9` Candidate-Serial ≡ Candidate-DFlash2 `SHA-256` exact**; matches `master` on `2K`, `16K f16/q8`, `32K f16/q4`; 1-token `i8_body` rounding diffs on `16K q4` & `32K q8`; **`9/9` Law 28 `QWServer` QA PASS** |
| **`Qwen3.8-27B` + `DSpine-b16` (`w=8`, `16K/q4`)** | `16K/q4`: `792.4→825.6 tok/s` prefill (`+4.19%`), dec med `+3.08%` (`max 33.66→33.55`) | `20.37→20.40 GiB` RAM, `0` allocs | Not run (`llmprobe` not installed) | **Candidate-Serial ≡ Candidate-DSpine `SHA-256` exact** (`0a071650...`); matches `cand 16K/q4` DFlash2 |
| **`Qwen3.6-35B-A3B-QWP_4` (`HybridMoE`, `serial`)** | `2K/q4`: `6300.8→6569.9` (`+4.27%`) / dec `137.03→140.95` (`+1.00%` med); `16K/q4`: **`5638.0→6306.7` (`+11.86%`)** / dec `126.36→128.15` (`+3.72%` med) | `20.96→20.97 GiB` (`2K`), `21.04→21.03` (`16K`); `--no-load-vision` vs `--load-vision`: `21.74→22.73 GiB` (`-0.99 GiB`) | Not run (`llmprobe` not installed) | `2K/q4` `SHA-256` exact vs `master`; `16K/q4` wording diff (`1. ...`→`Section 01 —`) from `i8_body` sparse prefill; **`9/9` Law 28 `QWServer` QA PASS** |

### 7. Large-Model `v0.52.0+` Re-Evaluation & Optimization Wave (`1f6228a5` → `164acaa1`)

Measured sequentially on an idle (`0% / 0%` GPU) Apple M5 Max (`Mac17,6`, 128 GB UMA, macOS 26.2+) via `Scripts/paired_perf.py --strict` against frozen `v0.52.0` (`1f6228a5`), live `QWServer` Law 28 QA (`S1–S9`), full `llmprobe` (`--full`, `Code-100`, `Core-10`), and long-context 3-needle & `1M` UMA admission (`--kv-mode q4 --temperature 0 --no-profile`, `0` steady-state allocations):

| Model Pack (`qwegnai/*`) | Paired A/B Throughput (`v0.52.0 → cand`) & Live Server | UMA / Residency Toggles (`0` allocs) | `llmprobe` Task Evaluation | Determinism & Long-Ctx 3-Needle |
| :--- | :--- | :--- | :--- | :--- |
| **`Ling-3.2-air-QWP-Mixed`** | `d=0` `78.52 →` **`80.10`** (**`+2.00%`**, `5.4× MAD`) · `d=1` `97.93 →` **`103.12`** (**`+5.50%`**, `12.9× MAD`)<br>Srv `105.4` (`0.0%` drift) · Pred **`118.5`** (`1.98/step`) · Pre **`3,204`** CLI / `3,128` `@4K` · Cache **`540.1×`** (`7 ms`) · `B=8` `205.4` | `49.22 / 50.42 GiB` wt · `51.50 / 52.82 GiB` RAM · `--load-vision` toggle exact | **`291/291`** API · **`100% (37/37)`** cap · **`100% (36/36)`** fid · `64/88` ag · **`79/100`** Code (`45` HE, `34` MBPP) · **`10/10`** Core-10 | `SHA-256` exact (`9f483247b1a4`) · **`3/3`** @ `16.9K` (`2,520`), `67.0K` (`1,110`), `137.4K` (`595`) · `8/9` QA (`0` err) |
| **`ERNIE-5.5-Flash-Preview-QWP-Mixed-Fast`** | `d=0` `46.67 →` **`47.43`** (**`+1.73%`**, `6.6× MAD`) · `DSpark d=7` `58.02 →` **`60.89`** (**`+4.77%`**) · JSON **`95.2`** (`92.9` lossless)<br>Srv pred **`112.7–119.4`** (`7.38/step`) · `68.0` `@65.6K` · Pre **`1,418`** `@4.4K` · Cache **`930.4×`** (`8 ms`) | `81.46–82.84 GiB` RAM · **`1M` admitted** (`78.29 GiB` plan / `81.46 GiB` RAM) | **`291/291`** API · **`94.4%`** cap (`low`) · **`100% (36/36)`** fid · `60/88` ag · **`82/100`** Code (`low`: `46` HE, `36` MBPP; `75` `off`) · **`10/10`** Core-10 | `SHA-256` exact (`77a98d920364`) · **`3/3`** @ `16K` (`984`), `65K` (`895`), `126K` (`834`) · **`9/9`** QA (`0` err) |
| **`ERNIE-5.5-Flash-Preview-QWP-Mixed`** | `d=0` `35.33 →` **`35.82`** (**`+1.25%`**, `20.8× MAD`) · `DSpark` JSON `80.97 →` **`84.97`** (**`+4.78%`**, `5/5` wins)<br>Srv pred **`94.9–104.8`** (`7.38/step`) · `50.8` `@65.6K` · Pre **`1,368`** `@4.4K` · Cache **`997.4×`** (`7 ms`) | `85.12–86.49 GiB` RAM · **`1M` admitted** (`81.95 GiB` plan / `85.12 GiB` RAM) | **`291/291`** API · **`100% (36/36)`** cap (`low`) · **`100% (36/36)`** fid · `58/88` ag · **`83/100`** Code (`off`: `47` HE, `36` MBPP; `82` `low`) · `8/10` Core-10 | `SHA-256` exact (`b99d060ddeda`) · **`3/3`** @ `16K` (`992`), `65K` (`957`), `126K` (`882`) · **`9/9`** QA (`0` err) |
| **`ERNIE-5.5-Flash-Base-QWP-Mixed`** | `d=0` `35.28 →` **`35.81`** (**`+1.36%`**, `9.7× MAD`) · `ECHO d=1` `50.98 →` **`52.55`** (**`+3.16%`**, `26.3× MAD`)<br>Srv **`53.6`** (`+5.0%` drift) · Pred **`54.5`** · Pre **`1,421`** `@4.4K` / `1,203` srv · Cache **`673.9×`** (`12 ms`) | `80.67 GiB` base (`4/4` toggles exact) · **`1M` admitted** (`81.95 GiB` plan / **`85.07 GiB` RAM**, `-6.24 GiB`) | `--bench-only` *(Base pre-trained checkpoint)* | `SHA-256` exact (`0472ffd13631`) · **`3/3`** @ `18.7K` (`1,024`), `147.6K` (`902`), `296K` (`480`) |
| **`GLM-5.3-Flash-QWP-Mixed`** | `d=0` `40.17 →` **`41.68`** (**`+3.02%`**, `5.3× MAD`) · `d=1` `46.21 →` `46.36` (`1.0052×`) · CLI `18K` `d=1` **`50.1`**<br>Srv **`49.2`** (`+5.7%` 21m drift) · Pred **`55.6`** · `B=8` **`78.0`** · Pre **`840`** `@4.6K` · Cache **`1,348.6×`** (`9 ms`) | `99.39 GiB` base (vision toggle exact) · **`1M` admitted** (`100.47 GiB` plan / **`103.01 GiB` RAM**, `-4.17 GiB`) | **`291/291`** API · **`97.3% (36/37)`** cap · **`70/88`** ag · **`99.23%`** fid · **`78/100`** Code (`44` HE, `34` MBPP) · `8/10` Core-10 (`2/2` AIME25) | `SHA-256` exact (`4be75cba6092`) · **`3/3`** @ `15.9K` (`799`), `63.3K` (`740`), `259K` (`661`) · **`9/9`** QA (`0` err) |
| **`Edge0-145B-QWP-Mixed`** | `d=0` `47.40 →` **`48.29`** (**`+1.96%`**, `4.7× MAD`) · `d=1` `66.03 →` **`68.53`** (**`+3.79%`**, `6.8× MAD`) · `d=3` `62.53 →` **`64.43`** (**`+2.88%`**)<br>Srv **`73.1`** (`77.6–81.0` `0.5K–65.5K`) · Pred **`142.3`** (`6.86/step`) · `B=8` **`233.3`** · Pre **`2,413`** · Cache **`620.1×`** (`8 ms`) | `85.26 GiB` res / **`58.20 GiB`** stream (`-27.06 GiB`, `4/4` toggles exact) · **`1M` admitted** (`69.68 GiB` `q4` / `102.95 GiB` `q8`) | **`291/291`** API · **`94.6% (35/37)`** cap · **`100% (36/36)`** fid · `65/88` ag · **`83/100`** Code (**`48` HE `96%`**, `35` MBPP) · **`10/10`** Core-10 | `SHA-256` exact (`b501cf09be53`) · **`3/3`** @ `23.7K` (`2,295`), `187.6K` (`1,732`), `358.7K` (`1,612`) · **`9/9`** QA (`0` err) |
| **4-Flagship Non-Regression Gate** | `Qwen4-35B-QAT` `125.36 → 125.32` (`1.0002×`, MAD `0.0021`) · `Flash-Next` `60.30 → 60.18` (`1.0015×`, MAD `0.0087`) · `GigaChat4-37B` `99.92 → 99.96` (`0.9997×`, MAD `0.0058`) · `Inkling-2-Mini-Fast` `76.78 → 76.61` (`0.9997×`, MAD `0.0010`) | Zero memory increase, `0` steady-state allocations across all `4/4` packs | Non-regression paired CLI A/B | `4/4` `100%` bit-exact `SHA-256` parity |

### 8. Apple9 / `.gpr96Pro` (`M3` / `M4` / `M5 Pro`) Zero-Spill Decode Wave (`ca7a4eb2` → `4c81f8d0`, `v0.52.1`)

Measured on an idle Apple Silicon host (`QW_SIMULATE_GPU_FAMILY=apple9 QW_SIMULATE_GPU_CORES=40`, `kernel_m3.metallib` Metal 3.2 path) alongside native Apple10 (`M5 Max`) and simulated Apple7 (`M1 Max`) / Apple8 (`M2 Max`) non-regression arms via `Scripts/paired_perf.py --samples 5 --warmups 1`, cold-cache `256 MB`-flush `QW_PERF_GATE=1` kernel benchmarks, and live `1M`-context `QWServer` Law 28 QA (`--kv-mode q4 --temperature 0 --no-profile`, `0` steady-state allocations):

| Target / Benchmark (`v0.52.1`) | Paired A/B Throughput (`ca7a4eb2 → 4c81f8d0`) | UMA / AGX Codegen (`0` allocs) | Live Server QA / Kernel Gate | Determinism & Parity |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B-QWP_4`** (`sim Apple9 40c`) | `d=0` `103.26 →` **`119.74`** (**`+16.0%`**, closes `91%` of `apple8` gap) · `d=3` `131.14 →` **`175.82`** (**`+34.1%`**) · `d=5` math `118.44 →` **`180.75`** (**`+52.6%`**) · `DFlash2 w=6` **`228.93`** (`+14.6%` Stage A) + **`+1.86%`** (`196.94 → 198.36`, `+4.5σ`) via zero-extra-pass `r=2` `*_v4_am2` | `4×` smaller HC TG SRAM (`4416→80 B`, `8704→2176 B`), `0 B` spill across `g15g`/`g16s`/`g17p` | `1M` `qwg serve` (`hybrid d=5` & `DFlash2 w=6`): `155–178 tok/s` single, `~231` `B=4`, `0.13–0.32s` warm 16–20K needle, `0` post-freeze PSOs | `d=0` matches `apple8` **bit-for-bit `SHA-256`**; `hashes=True` across all arms |
| **`Qwen4-35B-A3B-QAT-QWP_4` & `QAT-QWP-Mixed`** (`sim Apple9 40c`) | `QAT-QWP_4 d=3` `115.86 →` **`160.52`** (**`+38.5%`**) · `QAT-QWP-Mixed` + `DFlash2 w=6` `160.37 → 160.39` (`1.0060×`, 1-pass `572 MB` `HQ8_G32` LM head preserved) | `30.81 GiB` GPU weights (`0 B` spill M3–M5 Pro); `0` DRAM inflation on `HQ8_G32` LM heads | `testF32V4ArgmaxApple9Rows1To8AndDummyLogitBuffer` PASS (`rows=1..8`, `writeLogits` true/false) | `100%` `SHA-256` exact (`hashes=True`, `toks=True`) |
| **`Qwen3.8-Flash-Next-QWP-Mixed`** (`sim Apple9 40c`) | `d=3` (`--stream-ngrams --evict-prefill-scratch always`): **`+13.7%`** from Phase 1B (`41.9%` faster `rows=4` AQ `f32_v4` GEMV) | `70.49 GiB` GPU weights, `--stream-ngrams` & `--evict-prefill-scratch always` honored | Cold-DRAM `248K×2048` `AQ8_G32` (`572 MB`) LM head kept single-pass (`1.29 ms` vs `2.18 ms` 2-pass) | `100%` `SHA-256` exact (`hashes=True`) |
| **`h16` AQ Decode Kernels** (`sim Apple9`, `256 MB` flush) | `AQ4_G64`: `dx_h16_t4` **`1.10–1.20×`** (`M=2..6`), `silu_pair_dx_h16` **`1.17–1.19×`**, `gdn_inproj_t4` **`1.09–1.14×`** · `AQ8_G32`: `silu_pair_dx_h16` **`1.20–1.35×`** (`0.2735 → 0.2025 ms`, matches `Apple10`) | `0 B` spill on `g15g`/`g16s`/`g17p` across all `2/3/4/6`-bit + `aq8_g32` (`M5_CODEGEN_CEILINGS` ratcheted `48/16/32 → 0 B`) | `testAQH16LowGPRParityAcrossBitWidthsAndKernels` (`2/3/4/6/8`-bit, `m=2..8`, `fwht`/`skipY`) PASS | **Bit-exact `UInt16`/`UInt32`/`Float`** vs `M=1` (`tol=0.0`) |
| **Multi-Family & Format Non-Regression Gate** (`5×` paired) | `Qwen4-35B d=3`: `Apple10` `214.21→215.34` (`1.0010×`), `Apple8` `195.95→197.74` (`1.0016×`), `Apple7` `196.39→196.97` (`1.0036×`) · `Qwen3.8-27B` `DF2` `A10` `1.0078×` / `A9` `0.9965×` · `Qwen3.6-35B` `A9` `0.9914×` · `GigaChat4-37B` (`SHVQ4`) `A9` `1.0195×` | `!QW_LOW_GPR` (`g13g`/`g14s`/`g17s`) machine code identical to `master`; `SHVQ` guarded | `check_metallib_target.py` PASS across `M1–M4` + `4× M5` + `1× M6` | `9/9` paired A/B reports **`hashes=True`**, `toks=True` |

### 9. Long-Context Speculative Verification (`4K → 2.14M`, `Qwen4-35B-A3B-QAT` + `DFlash-2`)

Measured on a quiet Apple M5 Max (`Mac17,6`, 128 GB UMA, macOS 26.2+) with 2-round alternating trace-off paired A/B (`master` `a467d198` vs `feat/long-ctx-spec-verify` `d7e032b3`, code-identical on `Qwen4` to measured `08ed575f`; `--kv-mode q4 --temperature 0 --no-profile --no-load-vision --mtp-backend dflash2 --mtp-drafts 7 --mtp-relaxed-margin 0`, `0` steady-state GPU allocations, `0` post-freeze PSOs):

| Model Configuration | Throughput (`master → cand`, 2-round max) | UMA / GPU Memory (`0` allocs) | `llmprobe` & Live `QWServer` QA | Determinism & Parity |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B-QAT-QWP_4` + `DFlash-2`** (`4K–64K`) | `4K`: `code512` `200.51 → 199.67` (`-0.42%`), `needle3` `274.93 → 274.16` (`-0.28%`), prefill `5,807.6 → 5,826.1` (`+0.32%`)<br>`64K`: `needle3` `205.84 → 206.68` (`+0.41%`), `code512` `168.11 → 162.40` (`-3.40%`, min `160.42 → 161.74`, divergent `190 vs 180` rnds, `2.68 → 2.83 tok/rnd`, prefill `+1.23%`) | `36.87 GiB` plan / `8.90 GiB` RSS (`4K`); `37.83 / 9.87 GiB` (`64K`); `<= 16.5 KiB/layer` union scratch | **`9/9` `QWServer` `S1–S9` PASS** (`0` errors) · **`10/10 (100%)`** `llmprobe Code-10` (`5/5` HE, `5/5` MBPP, `201.9–275.1 tok/s` e2e HTTP) | `4K` **`100%` SHA-256 exact** vs `master`; `64K` `needle3` **`3/3` SHA-256 exact**; **`T=0.6` seeded `64K` exact** |
| **`Qwen4-35B-A3B-QAT-QWP_4` + `DFlash-2`** (`262K–1M`) | `262K`: `code512` `165.59 →` **`180.34`** (**`+8.91%`**, `1.71×` ser), `needle3` `210.93 →` **`235.97`** (**`+11.87%`**, `2.27×` ser), `verbatim` `178.43 →` **`356.21`** (**`+99.64%`**, `8.00/rnd`)<br>`524K`: `code512` `130.79 →` **`137.78`** (**`+5.34%`**, `1.43×` ser), `needle3` `202.59 →` **`230.48`** (**`+13.77%`**, `2.42×` ser)<br>`1M`: `needle3` `189.20 →` **`228.68`** (**`+20.87%`**, `2.64×` ser), `verbatim` `170.46 →` **`328.46`** (**`+92.69%`**, `7.47/rnd`), `code512` `137.35 → 134.42` (`-2.13%`, faster `19.5 → 19.1 ms/rnd`, divergent `190–195 vs 199` rnds, `1.49×` ser)<br>**Prefill (`262K–1M`):** **`+5.13%` to `+6.12%`** (`-17.0` to `-19.1 s` TTFT @`1M`) | `39.73 / 11.8 GiB` (`262K`), `42.30 / 14.4 GiB` (`524K`), `46.87 / 19.0 GiB` (`1M`); `0` steady allocs | `verify_m_family.sh` M1–M6 + `MTL_DEBUG_LAYER=1` PASS | **`100%` SHA-256 exact** across `serial ≡ master ≡ cand` on `needle3` (`3/3`) & `verbatim` (`262K`, `1M`) |
| **`Qwen4-35B-A3B-QAT-QWP_4` + `DFlash-2`** (`1.5M–2.14M`) | `1.5M`: `needle3` `170.59 →` **`219.11`** (**`+28.44%`**, `2.67×` ser), prefill `3,128.5 →` **`3,318.0`** (**`+6.06%`**, `-28.0 s`), `code512` `125.44 → 108.74` (`-13.31%`, non-det phrasing `200–222 vs 211–231` rnds, `1.30×` ser)<br>`2.14M`: `needle3` `146.73 →` **`205.31`** (**`+39.92%`**, `2.68×` ser, `5.50 vs 3.67/rnd`), prefill `2,955.2 →` **`3,131.6`** (**`+5.97%`**, **`-40.8 s`** TTFT), `code512` `131.72 → 124.62` (`-5.39%`, matched `21.1 → 21.0 ms/rnd`, divergent `185 vs 195` rnds, `1.55×` ser) | `51.80 / 24.0 GiB` (`1.5M`), `56.66 / 28.9 GiB` (`2.14M`); `uint64_t` offsets verified past `2.10M` | `QWQSAUnionSelectorTests` (`0`-ULP), `QWQSAUnionVerifyTests` (`f32/f16/q8/q4`, `>1M`), `QWSuffixCopyIndexTests` (`1.5M`) PASS | **`100%` SHA-256 exact** (`3/3` needles) across `serial ≡ master ≡ cand` at `1.5M` & `2.14M` |

*Note on `code512` vs exact workloads:* At `>= 64K`, open-ended 512-token prose/code continuation hits near-tie floating-point logit flips across Split-K reduction orders, shifting accepted phrasing length (`rounds` and `tok/rnd`) while per-round GPU latency improves or matches (`19.5 → 19.1 ms/rnd` @`1M`, `21.1 → 21.0 ms/rnd` @`2.14M`). Exact-hash `needle3` (`3/3`) and `verbatim` (`serial ≡ master ≡ cand`) isolate pure apples-to-apples kernel speedup.

## Reproducing these numbers

For thermal-controlled A/B measurements, both `Scripts/paired_perf.py` and
`Scripts/paired_http_perf.py` accept `--cooldown-seconds 60`. They alternate
baseline/candidate order and record the idle interval in each JSON report.

```bash
make perf   # automated performance regression checks against Scripts/bench/baselines.json
```
