# Supported Models & Packs

Qwegn drives execution purely through capability descriptors decoded from each model's `config.json` (`QWModelDescriptor` + `QWModelCapabilities`), with zero runtime branches on model name. Pre-quantized native `QWP1` packs are published under [`huggingface.co/qwegnai`](https://huggingface.co/qwegnai).

```bash
# Download and run an official QWP1 pack directly
qwg pull qwegnai/Ling-3.2-air-QWP-Mixed --folder ~/.qwg/models
qwg run ~/.qwg/models/Ling-3.2-air-QWP-Mixed --prompt "Hello!" --max-tokens 128

# Or quantize a local Hugging Face checkpoint
qwg quantize ~/.qwg/hf/<model> --out ~/.qwg/models/<pack> --quant q4g
```

## Official Native Model Catalog

| Model | `model_type` | Params (Total / Active) | Pack Format & Disk Size | Prefill Peak | Speculative / Serial Decode | Long Context | Hugging Face |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **GLM-5.3-Flash** | `glm5_next` | `321B` / `18B` | `SHVQ4_G32 + SHVQ2_G64 + SHVQ3_G64` (`100.63 GiB`) | `840 tok/s` (`825` `@18K`) | `55.6` NextN / `41.7 tok/s` (`78.0` `B=8`) | `1M` UMA (`103.0 GiB`, `661 / 36.8` `@259K` `3/3`) | [`qwegnai/GLM-5.3-Flash-QWP-Mixed`](https://huggingface.co/qwegnai/GLM-5.3-Flash-QWP-Mixed) |
| **ERNIE-5.5-Flash-Base** | `ernie5_5_moe` | `280B` / `14B` | `HQ8_G32 + SHVQ15_G64 + SHVQ3_G64` (`81.61 GiB`) | `1,421 tok/s` (`1,203` srv) | `54.5` pred / `53.6` srv / `52.6` ECHO / `35.8` | `1M` UMA (`85.1 GiB`, `480` `@296K` `3/3`) | [`qwegnai/ERNIE-5.5-Flash-Base-QWP-Mixed`](https://huggingface.co/qwegnai/ERNIE-5.5-Flash-Base-QWP-Mixed) |
| **ERNIE-5.5-Flash-Preview** | `ernie5_5_moe` | `280B` / `14B` | Fast `HQ4_M5+HQ8+SHVQ15/3` (`77.91 GiB` disk / `76.37 GiB` GPU, `2.36 bpw`) · Precision `HQ8+SHVQ15/3` (`81.57 GiB` disk / `80.02 GiB` GPU, `2.52 bpw`) + `dspark.qwp` (`4.39 GiB`) + `flashindexer.qwp` | `1,418 tok/s` *(Fast)* / `1,368` *(Mixed)* | `119.4` `DSpark` (`95.2` JSON · `82–83/100` Code) / `47.4` *(Fast)* | `1M` UMA (`3/3` needle `16K–126K`, `68.0` `@65.6K`) | [`qwegnai/ERNIE-5.5-Flash-Preview-QWP-Mixed-Fast`](https://huggingface.co/qwegnai/ERNIE-5.5-Flash-Preview-QWP-Mixed-Fast) · [`qwegnai/ERNIE-5.5-Flash-Preview-QWP-Mixed`](https://huggingface.co/qwegnai/ERNIE-5.5-Flash-Preview-QWP-Mixed) |
| **Hy4.1-flash** | `hy_v4_flash` | `220.2B` / `11.3B` | `Tile16 W4A8/W8A8_G128 + AQ8_G128 + VQ4_G32` Engram + `dfly.qwp` (`101.14 GiB` SSD, `80.77 GiB` UMA) | `38.9 tok/s` `@65.6K` | `48.18` `DFly2.1` code / **`71.72`** factual (`2.24×`) / **`118.18`** `B=8` stoch | `1M` (`282/282` `off` · `215/215` `xhigh` · `83/100` Code · `5/5` needles) | [`qwegnai/Hy4.1-flash-QWP_4`](https://huggingface.co/qwegnai/Hy4.1-flash-QWP_4) |
| **Edge0-145B** | `qwen4_exp` | `145B` / sparse | `HQ8_G32 + HQ4_G64 + VQ2` PLE (`56.0 + 27.1 GiB`) | `2,413 tok/s` (`2,202` srv) | `142.3` pred / `73.1` srv / `48.3` (`233.3` `B=8`) | `1M` UMA (`1,612` `@358.7K` `3/3`, `69.7 GiB` `q4`) | [`qwegnai/Edge0-145B-QWP-Mixed`](https://huggingface.co/qwegnai/Edge0-145B-QWP-Mixed) |
| **Ling-3.2-air** | `bailing_moe_v3_vl` | `124B` / `5.5B` | `HQ8_G32 + SHVQ3_G64` (`52.23 GiB`, `3.41 bpw`) | `3,204 tok/s` (`3,128` `@4K`) | `118.5` pred / `105.4` srv / `103.1` NextN / `80.1` | `262K` (`3/3` needle `16.9K` / `67.0K` / `137.4K`) | [`qwegnai/Ling-3.2-air-QWP-Mixed`](https://huggingface.co/qwegnai/Ling-3.2-air-QWP-Mixed) |
| **Qwen4-35B-A3B** | `qwen4_moe` | `56.82B` / `35B` MoE + PLE | `HQ4_G64 + VQ2` PLE (`20.35 + 10.90 GiB`) | `5,136 tok/s` (`5,068` `@10.4K`) | `304.3` pred / `193.0` lossless DF2 / `195.1` srv | `1M` QSA (`e-means` `@>2K`) | [`qwegnai/Qwen4-35B-A3B-QWP_4`](https://huggingface.co/qwegnai/Qwen4-35B-A3B-QWP_4) |
| **Qwen4-35B-A3B-QAT** | `qwen4_moe` | `56.82B` / `35B` QAT v2 | `HQ4_G32 + HQ8 head + HQ4_G64` exp + `VQ2` PLE (`20.73 + 10.90 GiB`) | `5,676 tok/s` (`-48.8%` KL) | `433.0` pred / `301.9` CLI DF2 (`254.1` `T=1.0`) / `250.4` HTTP | `1M` QSA (`294/294` API · `614.6` `x8` · `362.4` `@65K`) | [`qwegnai/Qwen4-35B-A3B-QAT-QWP_4`](https://huggingface.co/qwegnai/Qwen4-35B-A3B-QAT-QWP_4) |
| **Qwen4-35B-A3B-QAT-Mixed** | `qwen4_moe` | `56.82B` / `35B` Mixed QAT | `HQ8_G32` dense/head + `HQ4_G64` QAT exp + `VQ2` PLE (`21.58 + 10.90 GiB`) | `4,728 tok/s` (`-62.1%` KL) | `369.5` pred / `229.4` `T=1.0` DF2 / `199.0` CLI (`175.2` `@4K`) | `1M` QSA (`83.0%` MMLU-Pro · `94.5%` HE) | [`qwegnai/Qwen4-35B-A3B-QAT-QWP-Mixed`](https://huggingface.co/qwegnai/Qwen4-35B-A3B-QAT-QWP-Mixed) |
| **Qwen3.8-Flash-Next** | `qwen4_exp` | 48L / 512 exp | `HQ8_G32 + HQ4_G64 + VQ2` PLE (`71.3 + 27.1 GiB`) | `3,035 tok/s` | `177.2` `DFlash2` (`121.4` CLI · `125.9` `T=1.0`) / `81.5 tok/s` | `1M` `e-means` (`1,888 / 63.7 tok/s`) | [`qwegnai/Qwen3.8-Flash-Next-QWP-Mixed`](https://huggingface.co/qwegnai/Qwen3.8-Flash-Next-QWP-Mixed) |
| **Maxwell-V1-Flash** | `maxwell_moe` | `36.8B` / `~3.2B` | `HQ8_G32 + SHVQ3/4_G64` (`17.18 GiB`, `3.84 bpw`) | `5,324 tok/s` | `210.5` spec / `104.0` srv / `100.4` | `524K` (`1,620 / 20.8` `@64K`) | — |
| **GigaChat4-37B-A4B** | `gigachat4` | `37.6B` / `4B` | `SHVQ4_G32` (`20.34 GiB`) + bundled `MLA DFlash2` (`456 MiB`) | `4,770 tok/s` | `323.8` pred / `164.4` srv / `158.9` CLI (`126.1` `T=1.0`) | `1M` UMA (`3/3` `@300K`, `<27 GiB`) | [`qwegnai/GigaChat4-37B-A4B-QWP_4`](https://huggingface.co/qwegnai/GigaChat4-37B-A4B-QWP_4) |
| **Apex-35B-V1.0** | `qwen3_5_moe` | `35.95B` / `3B` | `HQ4_G32_M5` (`22.18 GiB`) | `6,416 tok/s` | `213.8` pred / `178.0` srv / `148.5` | `1M` `Ward-512` (`5,491 / 100.9 tok/s`) | [`qwegnai/Apex-35B-V1.0-QWP_4`](https://huggingface.co/qwegnai/Apex-35B-V1.0-QWP_4) |
| **Qwen3.6-35B-A3B** | `qwen3_5_moe` | 40L / 256 exp | `HQ4_G32` | `6,462 tok/s` | `382.8` srv / `324.3` CLI / `155.1` | `1M` `Ward-512` (`2,317 / 105.6 tok/s`) | [`qwegnai/Qwen3.6-35B-A3B-QWP_4`](https://huggingface.co/qwegnai/Qwen3.6-35B-A3B-QWP_4) |
| **Qwen3.8-27B** | `qwen3_5` | `27B` dense + ViT | `HQ4_G32` (+ `DSpine-b16` / `DFlash2`) | `1,043 tok/s` | `154.2` DF2 (`109.9` CLI) / `148.0` DSpine (`106.2` CLI) / `32.8` | `1M` `e-means` (`831 / 36.5 tok/s`) | [`qwegnai/Qwen3.8-27B-QWP_4`](https://huggingface.co/qwegnai/Qwen3.8-27B-QWP_4) |
| **SenseNova-Loop-9B** | `sensenova_loop` | `9B` (32L `2×` loop) | `HQ4_G32` (`7.38 GiB` VL / `4.63 GiB` text) | `2,045 tok/s` | `165.7` pred / `153.0` 4-srv / `58.4` | `524K` YaRN (`1M` `49.4 tok/s`) | [`qwegnai/SenseNova-Loop-9B-QWP_4`](https://huggingface.co/qwegnai/SenseNova-Loop-9B-QWP_4) |
| **Inkling-2-Mini (Fast)** | `inkling2_loop` | 24L (`48`-visit) MoE | `SHVQ4 + SHVQ2/3` + `DSpark` (`10.20 GiB`) | `3,638 tok/s` | `187.4` `ES-Tree DF2` (`171.4` `T=1.0` srv · `90.7` CLI) / `99.9` `DSpark d=3` / `100.6` `B=4` | `1M` (`2,051 / 36.6`), `512K` `d=3` `55.0` | [`qwegnai/Inkling-2-Mini-QWP-Mixed-Fast`](https://huggingface.co/qwegnai/Inkling-2-Mini-QWP-Mixed-Fast) |
| **Inkling-2-Mini (NVFP4)** | `inkling2_loop` | 24L (`48`-visit) MoE | `SHVQ4_G32 + NVFP4` MoE (`15.15 GiB`) | `3,504 tok/s` | `80.1` `d=3` / `66.4 tok/s` | `16K` `3/3` needle (`0.0132` KL) | [`qwegnai/Inkling-2-Mini-QWP-Mixed`](https://huggingface.co/qwegnai/Inkling-2-Mini-QWP-Mixed) |
| **Sage-S2.1-Flash** | Hybrid MoE | Hybrid MoE | `HQ8_G32 + SHVQ2_G64 + SHVQ3_G64` | `845.7 tok/s` | `49.6` pred / `42.4 tok/s` | `65K+` (`18 ms` warm, `81/100` Code) | — |

Official speculative drafters on Hugging Face:
- [`qwegnai/Qwen4-35B-A3B-DFlash2-QWP_4`](https://huggingface.co/qwegnai/Qwen4-35B-A3B-DFlash2-QWP_4) — 5-layer causal block-diffusion DFlash 2 drafter (`401.73 MiB`, `SHVQ4_G32`, lossless **`301.9 tok/s`** greedy / **`254.1 tok/s`** `T=1.0` on `QAT-QWP_4`, **`229.4 tok/s`** `T=1.0` / **`199.0 tok/s`** greedy on `QAT-QWP-Mixed`, **`193.0 tok/s`** on `QWP_4`) for all `Qwen4-35B-A3B` packs
- [`qwegnai/GigaChat4-37B-A4B-DFlash2-QWP_4`](https://huggingface.co/qwegnai/GigaChat4-37B-A4B-DFlash2-QWP_4) — 5-layer Matrix-Absorbed MLA DFlash 2 drafter (`456 MiB`, `SHVQ4_G32`, `323.8 tok/s` pred / `164.4 tok/s` SSE / **`158.9 tok/s`** CLI greedy / `126.1 tok/s` `T=1.0`) for `GigaChat4-37B-A4B`
- [`qwegnai/Qwen3.8-27B-DSpine-b16-QWP_4`](https://huggingface.co/qwegnai/Qwen3.8-27B-DSpine-b16-QWP_4) — 5-layer block-causal DSpine drafter (`B=2..16`, `148.0 tok/s` peak / `106.2 tok/s` CLI `d=15`) for `Qwen3.8-27B`
- [`qwegnai/Qwen3.8-27B-DFlash2-QWP_4`](https://huggingface.co/qwegnai/Qwen3.8-27B-DFlash2-QWP_4) — 5-layer block-diffusion DFlash 2 drafter (`154.2 tok/s` peak / **`109.9 tok/s`** CLI greedy / `96.2 tok/s` `T=1.0`)

---

## Model Profiles

### GLM-5.3-Flash

*321B / 18B Active · `100.63 GiB` 100% UMA Resident*

<p align="center">
  <img src="../assets/qwegn_model_glm53_flash.svg" alt="GLM-5.3-Flash" width="100%">
</p>

45L MoE (`321B` total / `18B` active, 288 experts, 8 + 1 active), 11 NoPE MLA (`512D` latent KV + Key-Pool(4)) + 34 KDA, 4-stream Sinkhorn mHC, NextN MTP, vision (`SHVQ4_G32 + SHVQ2_G64 + SHVQ3_G64`, `100.63 GiB` 100% resident on 128 GB Mac through `1M` in `103.01 GiB` RAM — **`840 tok/s`** `@4.6K` / `825` `@18K` / `803` unseen srv prefill, **`49.2–55.6 tok/s`** NextN decode (`50.1` CLI `18K`, `41.7` paired `d=0`, `64.1` `B=4` / `78.0` `B=8` decodeSum, `+5.7%` 21m steady drift), **`1,348.6×`** warm cache (`9 ms`), **`291/291` API / `97.3%` cap / `70/88` agentic / `99.23%` fid / `78/100` `Code-100` (`88%` HE) / `8/10` `Core-10` (`2/2` AIME 2025) / `3/3` needles `15.9K–259K`**). Cold-expert NVMe streaming also supports larger packs (`134.37 GiB`, `31.6–34.8 tok/s`).

### ERNIE-5.5-Flash-Base

*280B / 14B Active · `81.61 GiB` 100% UMA Resident*

<p align="center">
  <img src="../assets/qwegn_model_ernie55_flash.svg" alt="ERNIE-5.5-Flash-Base" width="100%">
</p>

43L MoE (`280B` total / `14B` active, 512 experts, dual-split sigmoid `top-10` + 1 shared, `moe_latent_size=2048`, `SituAndMul`), 37 Heavily Compressed Attention (`HCA` `128:1` + `128`-tok SWA + VHA) + 6 decoupled-RoPE `MLA-DSA` (`64H` Walsh-Hadamard `H_128`), 4-stream Sinkhorn-20 mHC (`hc_head`), `MultiMax` `lm_head`, shared-Layer-43 `ECHO` (`HQ8_G32 + SHVQ15_G64 + SHVQ3_G64`, `81.61 GiB` 100% UMA-resident through `1M` in `81.95 GiB` planned / `85.07 GiB` RAM — **`1,420.5 tok/s`** GPU `@4.4K` / `1,202.5` unseen srv / `1,138.8` `@17.2K` / `1,024.2` `@18.7K` / `902.0` `@147.6K` / `480.3` `@296K` prefill, **`54.5`** pred / **`53.6 tok/s`** serve (`+5.0%` steady drift) / **`52.55`** paired CLI ECHO `d=1` / **`35.81`** serial, **`673.9×`** warm cache (`12 ms`), `3/3` needles @ `18.7K`/`147.6K`/`296K`, `0` steady-state allocations).

### ERNIE-5.5-Flash-Preview

*280B / 14B Active · Track C `77.91 GiB` (`2.36 bpw`) & Track A `81.57 GiB` (`2.52 bpw`) · `dspark.qwp` + `flashindexer.qwp` · `291/291` API*

<p align="center">
  <img src="../assets/qwegn_model_ernie55_flash_preview.svg" alt="ERNIE-5.5-Flash-Preview" width="100%">
</p>

43L MoE (`280B` total / `14B` active, quantized from `baidu/ERNIE-5.5-Flash-Preview` MXFP4 `F8_E8M0` experts + FP8 dense blocks into two 1M-admitted UMA-resident packs with `model.qlsa`, bundled `dspark.qwp` speculative drafter, and `flashindexer.qwp`), native `chatv2p3` & parallel `<ernie:tool_call>` protocol, `0` steady-state allocations:
- **Track C ([`ERNIE-5.5-Flash-Preview-QWP-Mixed-Fast`](https://huggingface.co/qwegnai/ERNIE-5.5-Flash-Preview-QWP-Mixed-Fast), `77.91 GiB` disk / `76.37 GiB` GPU, `2.36 bpw`)**: `HQ4_G32_M5` dense trunk + `HQ8_G32` head + `SHVQ15_G64`/`SHVQ3_G64` experts (`81.46–82.84 GiB` RAM, `1M` admitted in `78.29 GiB` planned / `81.46 GiB` RAM) — **`1,417.5 tok/s`** GPU (`1,413.6` wall) at `4.4K` prefill, **`1,258.4`** unseen srv / `1,168.3` `@17.2K`, **`47.43 tok/s`** paired serial decode (`+1.73%`), **`60.89 tok/s`** paired `DSpark d=7` (`+4.77%`), **`95.23 tok/s`** CLI JSON (`92.88` lossless), **`112.7–119.4 tok/s`** predictable `DSpark` (`7.38 tok/step`) and **`68.0 tok/s`** at `65.6K` (`52.5–70.8` across `0.5K–65.6K`), **`930.4×`** warm cache (`8 ms`), **`3/3` verbatim needles** at `16K`/`65K`/`126K`, Law 28 `S1–S9` **`9/9 PASS`** (`0` errors), **`291/291 (100%)`** conformance, **`94.4%` (`strong`)** capability (`--reasoning low`), **`36/36 (100%)`** fidelity, **`82/100`** (`--reasoning low`: `46/50` HE, `36/50` MBPP; `75/100` `off`) `Code-100`, and **`10/10 (100%)`** `Core-10`.
- **Track A ([`ERNIE-5.5-Flash-Preview-QWP-Mixed`](https://huggingface.co/qwegnai/ERNIE-5.5-Flash-Preview-QWP-Mixed), `81.57 GiB` disk / `80.02 GiB` GPU, `2.52 bpw`)**: higher-precision `HQ8_G32` trunk (`85.12–86.49 GiB` RAM, `1M` admitted in `81.95 GiB` planned / `85.12 GiB` RAM) — **`1,367.5 tok/s`** GPU (`1,359.1` wall) at `4.4K`, **`1,268.1`** unseen srv / **`1,202.6`** `@17.2K`, **`35.82 tok/s`** paired serial (`+1.25%`), **`84.97 tok/s`** paired lossless JSON `DSpark` (`+4.78%`, `80.60` `budget 36`), **`94.9–104.8 tok/s`** predictable `DSpark` (`7.38 tok/step`, `50.6–56.0` across `0.5K–65.6K`), **`997.4×`** warm cache (`7 ms`), **`3/3` needles** at `16K`/`65K`/`126K`, Law 28 **`9/9 PASS`**, **`291/291 (100%)`** API, **`100% (36/36, strong)`** capability (`--reasoning low`), **`36/36 (100%)`** fidelity, **`83/100`** `Code-100` (`off`: `47/50` HE, `36/50` MBPP; `82/100` `low`), and `8/10` `Core-10`.

### Ling-3.2-air

*124B / 5.5B Active · `52.23 GiB` Multimodal KDA + Direct-Q MLA + Group-MoE*

<p align="center">
  <img src="../assets/qwegn_model_ling32_air.svg" alt="Ling-3.2-air" width="100%">
</p>

42L Hybrid-Linear MoE (`bailing_moe_v3_vl`: `124B` total / `5.5B` active, `2` dense `L0–1` `6144` + `40` Group-Limited MoE `512` experts `top-8` + `1` shared `768`, `n_group=8`, `topk_group=4`, per-layer SwiGLU clamp `L35–41`), `35` full-rank KDA (`no_kda_lora`, `conv_k=4`, `kda_lower_bound=-5`) + `7` Direct-Q decoupled-RoPE Gated MLA (`512D` latent KV, `128D` NoPE + `64D` interleaved RoPE, `norm_qkv`), dedicated NextN `mtp=1` (`L42`), `27L` `1152`-dim ViT with 2-layer GELU `linear_proj` and `3D VideoRoPE` `[8, 12, 12]`, `262,144` native context (`HQ8_G32 + SHVQ3_G64`, `52.23 GiB` `3.41 bpw` — **`3,204.1 tok/s`** CLI / **`3,128`** `@4.1K` / `2,934.2` unseen / `2,731.5` `@10.4K` prefill, **`105.4 tok/s`** sustained `QWServer` (`0.0%` drift) / **`118.5 tok/s`** predictable spec `1.98 tok/step` / **`103.12 tok/s`** paired CLI `mtp=1` (`+5.50%`) / **`80.10`** paired serial (`+2.00%`) / `151.0` `B=4` & `205.4` `B=8` decodeSum, **`540.1×`** warm cache (`7 ms`), **`291/291 (100%)` API / `100% (37/37, strong)` capability / `100% (36/36)` fidelity / `64/88` agentic / `79/100` `Code-100` (`45/50` HE, `34/50` MBPP) / `10/10 (100%)` `Core-10` / `3/3` needles @ `16.9K`, `67.0K`, and `137.4K`**, `0` steady-state allocations).

### Qwen3.6-35B-A3B

*40L MoE · `6,462 tok/s` Prefill · `382.8 tok/s` Decode*

<p align="center">
  <img src="../assets/qwegn_model_qwen36_35b_a3b.svg" alt="Qwen3.6-35B-A3B" width="100%">
</p>

40L MoE (256 experts, 8 + 1 active), 10 QSA + 30 GDN, async MoE MTP, vision (**`6,462` `@2K` / `6,316` `@6.5K` / `6,142` `@64K` prefill**, **`382.8 tok/s`** serve spec / `324.3` CLI `d=5` / `182.0` serve, **`2,317 / 105.6 tok/s`** `@1M` `Ward-512`, **`291/291` API / `97.3%` cap / `81/100` `Code-100` (`96%` HE) / `83.3%` `Core-30`**).

### Apex-35B-V1.0

*35.95B / 3B Active · `5,491 / 100.9 tok/s` @ 1M*

<p align="center">
  <img src="../assets/qwegn_model_apex_35b_v1.svg" alt="Apex-35B-V1.0" width="100%">
</p>

40L MoE (`35.95B`/`3B` active, 256 experts `8+1`), 10 GQA + 30 GDN, Variational MTP-3, AMX/Metal vision (`HQ4_G32_M5`, `22.18 GiB` — **`6,416` `@4K` / `6,262` `@16K` / `5,810` serve** prefill, **`261.1` spec / `178.0` serve / `174.9` CLI** decode, **`5,491 / 100.9 tok/s` `@1M`** `Ward-512` with `3/3` needles across `64K–1M`, **`295/295` API / `100%` fid / `91.9%` cap / `72/100` `Code-100` (`86%` HE)**).

### Maxwell-V1-Flash

*36.8B All-MBSA · 4-Stream mHC · `5,324 tok/s`*

<p align="center">
  <img src="../assets/qwegn_model_maxwell_v1_flash.svg" alt="Maxwell-V1-Flash" width="100%">
</p>

45L all-MBSA (`maxwell_moe`: `1,024+1,024+16×128` tiled-32 NAX/split-K, `32Q/4KV` `head_dim=128` `qk_layernorm`), 4-stream Sinkhorn-20 mHC, 3 dense + 42×256 sigmoid top-12 + shared MoE, dedicated mHC-MTP head (`HQ8_G32 + SHVQ3/4_G64`, `17.18 GiB` `3.84 bpw`, `0.0055` KLD / `100%` top-1 vs BF16 — **`5,324 tok/s`** `@2K–4K`, `100.4` CLI / `104.0` serve / **`210.5 tok/s`** serve spec, `7–15 ms` warm cache `25.8×–47.3×`, **`291/291` API / `100%` cap & fid / `59/100` `Code-100`**, `3/3` needles `@16K`/`64K`).

### GigaChat4-37B-A4B

*37.59B / 4B Active · `20.34 GiB` `SHVQ4_G32` + Bundled `456 MiB` MLA `DFlash 2` · `1M` Context (`< 27 GiB` UMA)*

<p align="center">
  <img src="../assets/qwegn_model_gigachat4_37b_a4b.svg" alt="GigaChat4-37B-A4B" width="100%">
</p>

32L Hybrid GDN + Decoupled-RoPE `MLA-DSA` MoE ([`qwegnai/GigaChat4-37B-A4B-QWP_4`](https://huggingface.co/qwegnai/GigaChat4-37B-A4B-QWP_4): `24` `sigmoid(b)*2` GDN + `8` `MLA-DSA` `512D` latent KV `32H` `128D+64D`, `4` dense `8192` + `28 × 192` routed experts sigmoid `top-8` + `1` shared `2048` with `SwiGLU` clamp `10.0`, rank-`16` sandwich `GatedNorm`, `final_logit_softcapping = 30.0`, Layer-32 `NextN` MTP, bundled 5L Matrix-Absorbed MLA `DFlash 2` drafter in `dflash_draft/` / standalone [`qwegnai/GigaChat4-37B-A4B-DFlash2-QWP_4`](https://huggingface.co/qwegnai/GigaChat4-37B-A4B-DFlash2-QWP_4), and GCML `<|thought|>` / `<|function call|>` protocol; `20.34 GiB` `4.65 bpw` + `456.1 MiB` drafter — **`4,770 tok/s`** `@4K` / `3,401` `@10.4K` prefill, **`323.8 tok/s`** predictable spec `7.38 tok/step` (`291.3 tok/s` `--reasoning off`) / **`164.4 tok/s`** SSE / **`158.9 tok/s`** CLI `DFlash 2` (`τ=4.05` · **`126.1 tok/s`** `T=1.0` GPU stochastic) / **`122.2 tok/s`** forced-192 (`105.8 tok/s` `--reasoning off`, `102.3–121.0 tok/s` across `0.5K–65.6K`) / **`149.9 / 180.6 tok/s`** `B=4` serve, `15 ms` `31.3×` (`65.7×` `@11.3K`) warm cache, **`3/3` needles @ `16K`/`128K`/`300K`**, **`1M` native context in `26.99 GiB` RAM**, **`291/291` (`211/211` `v0.6.18`) API / `100%` (`37/37`) cap / `67/88` (`76.1%`) agentic / `100%` fidelity / `9/10` `Code-10` / `70/100` `Code-100` / `45/92` `Core-92` (`68.3K` tok) / `29/50` `Hard-50` / `90.9%` (`85.4%+`) `HumanEval+` / `87.5%` `IFEval` / `50.0%` `GPQA` / `66.7%` `MMLU-Pro` / `20.0%` `AIME25` / `8/8` `Promptfoo`**, `0` steady-state allocations).

### Qwen4-35B-A3B

*40L Day-0 Hybrid MoE (`30 GDN + 10 QSA`, `4×` HC) + `VQ2_G32` PLE + `Qwen4` ViT*

<p align="center">
  <img src="../assets/qwegn_model_qwen4_35b_a3b.svg" alt="Qwen4-35B-A3B" width="100%">
</p>

40L Hybrid MoE (`30` `sigmoid`-gate GDN + `10` compressed Key-Pool QSA, `256` routed experts `8+1` active, `4`-branch Hyper-Connections with `hc_lowrank=256`, `VQ2_G32` partial-layer `HyperPLE` at `ple_layer_ids=[2]`, native MTP-`1`, `Qwen4` ViT, `1M` max context, `--stream-ngrams` & `--no-load-vision` residency toggles, zero-spill Metal 3.2/4 execution across Apple `M1`–`M6`, and lossless [`Qwen4-35B-A3B-DFlash2-QWP_4`](https://huggingface.co/qwegnai/Qwen4-35B-A3B-DFlash2-QWP_4) `401.7 MiB` `SHVQ4_G32` drafter):
- **Stock PTQ ([`qwegnai/Qwen4-35B-A3B-QWP_4`](https://huggingface.co/qwegnai/Qwen4-35B-A3B-QWP_4), `20.35 + 10.90 GiB` = `31.25 GiB`)**: Uniform `HQ4_G64` + `VQ2_G32` PLE — **`5,067.6 tok/s`** `@10.4K` / **`5,136`** `@4K` prefill, **`304.3 tok/s`** predictable MTP `7.38 tok/step` / **`193.0 tok/s`** lossless `DFlash-2` (`223.4` math, `τ=2.68`) / **`195.1 tok/s`** server, `29 ms` `67.5×` warm cache, **`291/291 (100%)` API / `36/36 (100%)` fidelity / `97.3%` capability / `70/88` agentic / `71/100` `Code-100` / `9/9` live QA**.
- **Pure-KL QAT v2 ([`qwegnai/Qwen4-35B-A3B-QAT-QWP_4`](https://huggingface.co/qwegnai/Qwen4-35B-A3B-QAT-QWP_4), `20.73 + 10.90 GiB` = `31.63 GiB`)**: `HQ4_G32` dense + `HQ8_G32` `lm_head` + `HQ4_G64` 3D QAT experts (`-48.8%` BF16 KL `0.03484`, `21.51 dB` SQNR) — **`5,676 tok/s`** `4K` prefill (`5,425` `16K` `q4` HTTP), **`424.3–433.0 tok/s`** predictable spec / **`301.9 tok/s`** lossless CLI `DFlash-2` (`τ=5.80` · `258.2` math · **`254.1 tok/s`** `T=1.0` · **`113.3 tok/s`** `T=0.7` pure-temp GPU LC `+380%` · **`190.6 tok/s`** `Apple9`) / **`250.4 tok/s`** `q4` & **`234.7–246.0 tok/s`** `f16` HTTP decode / **`362.4 tok/s`** flat `65.4K` predictable (`212.8` `65.4K` stoch) / **`614.6 tok/s`** `x8` concurrency, **`7–8 / 57 / 107 / 122 ms`** warm cache, **`294/294 (100%)` API / `37/37` cap / `36/36` fid / `76/100` `Code-100` / `71/92` `Core-92` (`q4` think; `64/92` `f16` `--no-thinking`) / `92.7%` (`88.4%+`) EvalPlus HE / `90.2%` (`77.2%+`) EvalPlus MBPP / `76.52%` full `N=541` IFEval / `80.0%` GPQA-30 / `96.7%` GSM8K**.
- **Mixed QAT ([`qwegnai/Qwen4-35B-A3B-QAT-QWP-Mixed`](https://huggingface.co/qwegnai/Qwen4-35B-A3B-QAT-QWP-Mixed), `21.58 + 10.90 GiB` = `32.48 GiB`)**: Near-lossless `HQ8_G32` dense trunk/head/MTP + pure Stage-1 `HQ4_G64` 3D-expert STE QAT (`-62.1%` BF16 KL `0.02576`, `22.03 dB` SQNR) — **`4,728 tok/s`** prefill (`+1.6%` CLI), **`369.5 tok/s`** pred / **`229.4 tok/s`** `T=1.0` GPU stochastic `DFlash-2` (`τ=4.71`) / **`199.0 tok/s`** greedy lossless `DFlash-2` (`208.5` math, `175.2` `@4K` `+8.5%`, `τ=3.54`), **`289/372` grand total (`83.0%` MMLU-Pro-100 `0` trunc · `65–69/92` Core-92 in `491.8s` · `74–76/100` Code-100 · `94.5%`/`90.9%+` EvalPlus HE · `77.26%` full `N=541` IFEval · `0` stopped answers)**.

### Qwen3.8-Flash-Next

*48L MoE + `DFlash 2` + `VQ2_G32` PLE*

<p align="center">
  <img src="../assets/qwegn_model_flash_next.svg" alt="Qwen3.8-Flash-Next" width="100%">
</p>

48L MoE (512 experts, 10 + 1 active), 12 QSA + 36 GDN, 4-branch HC, `VQ2_G32` PLE (`27.1 GiB`, `-27.3 GiB` toggle with `--stream-ngrams`), MTP-3 & lossless 5L `DFlash 2` + `QWMoECostDraftPolicy` (`521.5 MiB` `SHVQ4_G32` — **`177.2 tok/s`** peak spec / **`146.2 tok/s`** `--stream-ngrams` pred `7.68 tok/step` / **`121.4 tok/s`** CLI DF2 greedy / **`116.9–125.9 tok/s`** `T=1.0` GPU stochastic / `111.8` serve / **`58.4 tok/s`** `Apple9` `+15.15%` `K4` GDN/HC / **`291/291` (`211/211` `v0.6.18`) API / `100%` cap & fid / `10/10 (100%)` `Code-10` / `83/100` `Code-100` (`96%` HE)**), vision (`HQ8_G32 + HQ4_G64`, `71.3 GiB` — **`3,035 tok/s`** peak prefill, `1,888 / 63.7 tok/s` `@1M` `e-means`).

### Hy4.1-flash

*220.2B / 11.3B Active · `Tile16` `W4A8/W8A8` + `DFly2.1` + `4L` Engram · `80.8 GiB` UMA*

<p align="center">
  <img src="../assets/qwegn_model_hy41_flash.svg" alt="Hy4.1-flash-QWP_4" width="100%">
</p>

42L Latent-MoE ([`qwegnai/Hy4.1-flash-QWP_4`](https://huggingface.co/qwegnai/Hy4.1-flash-QWP_4), pure `.standard` `QWP1`, `101.14 GiB` SSD vs `200.6 GiB` source: `model.qwp` `81.64 GiB` / `1,784` tensors, `dfly.qwp` `0.98 GiB` / `92` tensors, `4 × 4.63 GiB = 18.51 GiB` `QNGRAM v3` `VQ4_G32` Engram tables): heterogeneous `32H/64H` Gated MLA-DSA (`topk=2048`, `SWA-1024` `kPe` ring, FP32 `KeyCompressor`), `8`-row Sinkhorn-free `iHC`, `41L` LatentMoE (`82` `Tile16_W4A8_G128` 3D tensors), `27L` 2D-RoPE SigLIP2 ViT (`--load-vision`, `28.5 ms`), built-in `5L` **`DFly2.1`** drafter (`KV+Index Share`, `fuse012`, `confidence_head`, 4-slot shared-KV + parallel Stage-2 Top-K), and native `<think:opensource>` / `<tool_calls:opensource>` protocol — **`48.18 tok/s`** paired `DFly2.1` warm code (`2.23` tok/rnd, exact parity vs `34.39` serial), **`71.72 tok/s` (`2.24×`)** factual `q4` KV (**`71.98`** `f16` KV), **`38.9 tok/s`** `@65.6K` (`+64%`), **`61.1 tok/s`** `B=4`, **`118.18 tok/s`** `B=8` GPU Gumbel-max default stochastic (`temp=0.9, top_p=1.0, top_k=0`), **`282/282 (100%)` `off` & `215/215 (100%)` `xhigh` API / `100%` capability / `67/88` agentic (`8/8` std) / `99.3–100%` fidelity / `83/100` `Code-100` (`medium`) / `5/5` needles (`1.8K–18.1K`)**, `0` steady-state allocations.

### Edge0-145B

*145B MoE + `VQ2_G32` PLE · `1M` UMA*

<p align="center">
  <img src="../assets/qwegn_model_edge0_145b.svg" alt="Edge0-145B" width="100%">
</p>

48L Hybrid GDN+QSA MoE (`145B` total, 512 experts `10 + 1` active), 4-branch HC, `VQ2_G32` PLE (`27.13 GiB`), MTP-3 (`HQ8_G32 + HQ4_G64`, `56.00 GiB` core / `83.13 GiB` total weights / `85.26 GiB` resident / `58.20 GiB` `--stream-ngrams` — **`2,413 tok/s`** `@5.2K` / `2,202` unseen srv prefill, **`48.29`** paired serial / **`68.53`** paired `d=1` / **`73.22`** CLI `16K` `d=3` / **`73.1`** srv (`77.6–81.0` across `0.5K–65.5K`) / **`142.3 tok/s`** predictable spec (`6.86 tok/step`) / `118.6` `B=4` & **`233.3` `B=8`** decodeSum, **`620.1×`** warm cache (`8 ms`), **`291/291 (100%)` API / `94.6%` cap / `100% (36/36)` fid / `65/88` ag / `83/100` `Code-100` (`48/50` `96%` HE, `35/50` MBPP) / `10/10 (100%)` `Core-10`**, `3/3` needles @ `23.7K`/`187.6K`/`358.7K`, `1M` UMA-qualified in `69.68 GiB` `q4` / `102.95 GiB` `q8`).

### Qwen3.8-27B

*64L Dense + `DSpine-b16` & `DFlash 2` + Metal FP16 ViT*

<p align="center">
  <img src="../assets/qwegn_model_qwen38_27b.svg" alt="Qwen3.8-27B" width="100%">
</p>

64L dense hybrid, 5120 hidden, 24Q / 4KV GQA, MTP-3/5, 5-layer Split-KV/NAX DSpine (**`148.0`** peak / **`106.2 tok/s`** CLI `d=15` `τ=10.58` + GPU stochastic refinement · **`291/291` API / `100%` cap & fid / `76/88` agentic / `75/100` `Code-100` (`88%` HE)**) & Split-KV/NAX DFlash 2 drafters (`154.2 tok/s` serve / **`109.9 tok/s`** CLI greedy `τ=6.37` / **`96.2 tok/s`** `T=1.0`), Native Metal FP16 ViT (**`812.2 ms`** `4.12×` encode, `961.6 MiB`).

### SenseNova-Loop-9B

*`2×` Looped mHC · `524K` YaRN · Metal ViT*

<p align="center">
  <img src="../assets/qwegn_model_sensenova_loop_9b.svg" alt="SenseNova-Loop-9B" width="100%">
</p>

32 physical → 56 effective layers (`2×` loop `[4..28]`), `F32` 2-stream Sinkhorn-20 mHC, `524K` native YaRN-2×, `HQ4_G32` (`7.38 GiB` / `4.63 GiB` text — **`2,045 tok/s`** `@4K` / `1,944` `@16K` / `1,763` `@64K` prefill, **`165.7 tok/s`** serve spec / `98.1` CLI code / **`153.0 tok/s`** 4-stream HTTP `3.02×`, **Native Metal FP16 ViT (`807.8 ms` `4.09×` encode, `950.6 MiB`, `100%` SHA-256 parity)**, **`291/291` API / `100%` cap & fid / `61/100` `Code-100`**, `3/3` needles `@16K`/`64K`).

### Inkling-2-Mini

*48-Visit Looped MoE + `DFlash 2` / `DSpark` · `8K–1M`*

<p align="center">
  <img src="../assets/qwegn_model_inkling2_mini.svg" alt="Inkling-2-Mini" width="100%">
</p>

24 physical → **48 effective layer visits** (`[6..<18] ×3`, `4` trunk + `12×3` loop + `4` coda), `128` experts (`8/tok`), `24Q/8KV` (`head_dim=128`) Sink+RelBias GQA (`4` full + `20` `SWA-1024`), `AttnRes-6`, `SConv-4`, `23`-layer ViT, `DFlash 2` + `QWMoECostDraftPolicy` & `DSpark` Markov+Tree MTP (`--mtp-drafts 0...15`):
- **`Inkling-2-Mini-QWP-Mixed-Fast`** (`10.20 GiB` total / `9.94 GiB` GPU weights, `SHVQ4_G32 + SHVQ2_G64 + SHVQ3_G64` — **`3,638 tok/s`** `@8K` / `3,200` `@128K` prefill, **`187.4 tok/s`** `ES-Tree DFlash 2` pred `7.38 tok/step` / **`171.4 tok/s`** `T=1.0` `QWServer` `DFlash 2` (`τ=7.07`) / **`97.3 tok/s`** `DFlash 2` forced-192 server (`90.7` CLI code · `80.5` CLI `T=1.0`) / **`120.1 tok/s`** CLI `ES-Tree` math / **`65.3 tok/s`** CLI `16K` code / **`99.9 tok/s`** `DSpark d=3` / **`100.6 tok/s`** `B=4` HTTP wavefront, `8K–512K` lossless `DSpark d=3` **`84.3 @8K` / `78.9 @32K` / `64.8 @128K` / `60.2 @256K` / `55.0 tok/s @512K`**, `@1M` `q4` LSA `2,051 / 36.6 tok/s`, `3/3` recall `8K–1M`, **`292/292` (`100%`) `llmprobe --full` API / `100%` cap & fid / `8/8 (100%)` `v0.6.18` agentic / `9/10` `Code-10` / `75/100` `Code-100`**).
- **`Inkling-2-Mini-QWP-Mixed`** (`15.15 GiB`, `SHVQ4_G32 + NVFP4` MoE, **`0.0132` mean KL / `97.9%` Top-1**, `3,504` `@8K` prefill, `80.1` `d=3` / `79.9` `var5`, `13/13` HE).

### Sage-S2.1-Flash & Codebase Memory (`QWMemoryPack`)

**Sage-S2.1-Flash** (`HQ8_G32 + SHVQ2_G64 + SHVQ3_G64`) · Hybrid MoE (`--context-tokens 65536`: **`291/292` API / `100%` cap / `99.39%` fidelity / `70/88` agentic / `81/100` `Code-100` (`90%` HE, `72%` MBPP)**, `42.4 / 845.7 tok/s`, spec `49.6 / 39.9` (`1.98 tok/step`), `100.8×` warm cache (`1,814 → 18 ms`)).

<p align="center">
  <img src="../assets/qwegn_memory_pack_experiments.svg" alt="QWMemoryPack Live Benchmarks" width="100%">
</p>

### NemoChonk-Nano-95B-A7B-Preview

40-layer `mistral_large5` (`WideResidual` `3` streams, `32` Gated DeltaProduct `H_hh=3` + `8` SparseMQA-DSA Top-`2048`, `28` Latent MoE layers with `512` experts, `1` MTP layer `depth=3`, `30L` Pixtral ViT, Tekken v15 `262,144` vocab, `1M` native context):
- **[`NemoChonk-Nano-95B-A7B-Preview-QWP_4`](https://huggingface.co/qwegnai/NemoChonk-Nano-95B-A7B-Preview-QWP_4)** (*Qwegn `v0.57.0+`*, `53.35 GiB` disk / `57,287,329,815` B, `MXFP4_G32` lossless experts + `Tile16 HQ8A8_G64` on `mtp`/`smqa`/`routed_latent` + `Tile16 HQ4A8_G64` dense/head — **`0.0594 nats`** mean exact BF16 Forward KL (`-52.9%` vs `0.1260` prior `HQ4_G32`/`HQ8_G32`), **`0.0040`** median KL, **`95.83%`** Top-1 / **`82.50%`** Top-5, **`23.51 dB`** weighted dense SQNR, **`2,682.9 tok/s`** `4K q4` / **`2,681.2`** `4K f16` / **`2,670.2`** `16K q4` auto-`c8192` prefill, **`113.3 tok/s`** `4.1K` / **`111.9`** `16.5K` HTTP `d=3` (`3.10–3.13 tok/step`), **`105.6 tok/s`** CLI `MTP-3` code (`+10.8%`) / **`104.9`** `MTP-1` (`W4A16_m2`) / **`85.1`** `d=0`, **`339.5×`** warm cache, **`272/272 (100%)`** API / **`97.3%`** cap / **`74/88 (84.1%)`** agentic / **`78/100`** Code-100 / **`93.9%`** fidelity (`100%` det. & logprob) / `17.3K` passkey NIAH PASS / `1M q4` KV `57.60 GiB`).

## Decision Sidecar Models

Qwegn runs System-1 and System-1.5 decision sidecars strictly from loaded `QWDecisionCapabilities` (see [`docs/decision-models.md`](decision-models.md)):

| Model Pack | `model_type` | Context & Footprint | Capabilities |
| :--- | :--- | :--- | :--- |
| **`d1-2B-bf16`** | `lfm3_vl` | `32K` · `3.69 GiB` RSS (BF16) | Multimodal Vision (`box`/`boxes`), `read` spans, `multiple`, `estimate`, `15.7 ms` 1-Q · `22.5 ms` 8-Q · `264.5 ms` 4K · `564.4 ms` 8K |
| **`Nemotron-3.5-Decision-8B-QWP_8`** | `ministral3` + `decision.json` | `128K` · `9.8 GiB` disk / `9.89 GiB` RSS (`0.24%` est err) | Bidirectional `JSON` envelope, packed isolated/coupled `noul`/`choice`/`score`, `anti_bias`, tiled INT8 `Q·K^T` NAX prefill + zero-copy state-KV LRU (`67.1 ms` 1-Q · `214.3 ms` 8-Q · `404.9 ms` 16-Q · `147.8 ms` warm `4K` · `208.6 ms` warm `16K` · `100%` Top-1 `120/120`, `ΔBrier 0.00008`, `3/3` needle `4K–32K`) |

## Standard Checkpoint Support

All standard Hugging Face and MLX-compatible architectures registered in `QWModelFamilyRegistry` run on the unified runtime and save per-model tuning profiles in `~/.qwg/profiles/`:

`bailing_moe_v3`, `bailing_moe_v3_vl`, `bailing_moe_v3_text`, `glm5_next`, `glm5_next_text`, `ernie5_5_moe`, `ernie5_5_moe_text`, `hy_v4_flash`, `hy_v4_flash_text`, `maxwell_moe`, `inkling2_loop`, `inkling2_loop_text`, `sensenova_loop`, `sensenova_loop_text`, `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe`, `qwen3_5_moe_text`, `qwen4`, `qwen4_text`, `qwen4_moe`, `qwen4_moe_text`, `qwen4_exp`, `qwen4_exp_text`, `qwen3`, `qwen3_moe`, `qwen2`, `llama`, `mistral`, `mistral_large5`, `ministral3`, `mistral3`, `lfm2`, `lfm3`, `lfm3_vl`, `lfm2_encoder`, `d1_omni`, `modernbert`, `deberta-v2`.
