# Non-Traditional Decode Mathematics (`P1`–`P5`) — Apple10 Verification & EGM Remediation Report

**Hardware:** Apple M5 Max (`128 GiB` UMA, `40`-core Apple10 GPU, macOS 26.2 Metal 4 NAX)  
**Base Commit:** `master @ 4a77d15f` (rebased onto Wave 2 NAX spills & cold prefill)  
**Branch:** `perf/egm-decode-remediation`  
**Governing Laws:** `AGENTS.md` Laws `6`, `7`, `8`, `9`, `11`, `15`, `18`, `19`, `21`, `27`, `29`, `31`, `32`

---

## 1. Executive Promote vs. Prune/Reject Matrix (`Laws 9, 18, 32`)

| Phase / Proposal | Spike / Audit Outcome | Measured Apple10 Result | Final Verdict | Production Surface (`0`-ULP Default) |
| :--- | :--- | :--- | :--- | :--- |
| **Phase A.1 (`P1`)** Residency- & staging-aware MoE verify sizing + adaptive 1-CB fusion | Fixed `QWEngineDriver` `--resident-experts-per-layer` forwarding & fail-closed guards (dense, `<= 0`, WideResidual, Inkling-2, non-Metal4/mixed-basis `isInt8NAX`), `DriverColdEvents` `promoCapacity`, parameter-weighted all-layer BPWs (`dense`, `expert`, `head`) + `18.5×` cold multiplier, `hcCount`, and deduplicated `shouldFuseAdaptiveSingleCB` (`kPred <= 5`) | `Qwen4` UMA **`+2.79% ± 0.10%`** (`v10`: `256.08 -> 262.93`) / **`+4.13%`** (`v12` vs `4a77d15f`); `Qwen3.8-Flash-Next` **`+6.24%`** (`v10`: `134.79 -> 143.20`) / **`+6.91% ± 1.50%`** (`v12`, matching `d=0` `9ffcc918`); `Qwen4` Cold-64 **`-74.8%` planned UMA** (`33.03 -> 8.35 GiB`, `115.66–122.17 tok/s`) | **SHIPPED** | `QWMoECostDraftPolicy.swift`, `FNGPUDFlash{,+Rounds}.swift`, `FNGPUColdPlanning.swift`, `QWHyperStreamRuntime.swift`, `QWEngineDriver{,+Init}.swift`, `DriverColdEvents.swift`, `FNGPUSession.swift`, `EngineSession.swift`, `MTPVerification+Hybrid.swift`, `QWInkling2Runtime+DFlash.swift` |
| **Wave B / Cross-Model** `M = 2..8` invariance & A16 fast paths | Unified `W4A8`/`SWAR3` `usesDirectA16` & `encodeSwiGLU`, `FNGPUHead` (`!isSHVQ` Metal 4 NAX), `QWGemmF32.encodeHQ4F32V4Argmax`, `QWQSAEncoders` 2-SG `64`-thread TG, and `QWVerifyBatchInvarianceMatrixTests` (`W4A8`, `SWAR3`, `QWHead` `hq4`/`aq4` `keysHi`/`keysLo`, `QWGDNF32`, `QSA Polar-LM4`); rolled back `M = 2..4` NAX drops on `AQ`/`SHVQ`/`MLA` (`Law 9`) | `0`-ULP bit-exact invariance matrix across `M = 2..8`; zero regression on `GigaChat4` UMA/Cold-32 (`5/5 EXACT`) and `ERNIE-5.5` (`5/5 EXACT`) | **SHIPPED** | `QWGemmW4A8.swift`, `QWGemmSWAR.swift`, `QWGemmF32.swift`, `FNGPUHead.swift`, `QWQSAEncoders{,+MZF}.swift`, `QWVerifyBatchInvarianceMatrixTests.swift` |
| **Phase E.1 (`P5a`)** Cold-residency `QWDSparkConfidenceScheduler` + timing/confidence-dot fix | Fixed `MTPVerification+DSpark` wall-clock timing bug and skipped `encodeConfidenceDot` when scheduler is disabled (`computeConfidence: schedulerEnabled && journalBuffer == nil`) | `ERNIE-5.5` `DSpark d=3` `v10`: `57.11 -> 56.74 tok/s` (`1.0016× ± 0.0100`, `EXACT` `5/5`, `131cd04a`), `v12`: `EXACT` `5/5`, identical `63/99, 33 rounds` | **SHIPPED** | `QWDSparkConfig.swift`, `MTPVerification+DSpark.swift`, `QWDSparkDrafter.swift`, `QWDSparkDrafter+Encode.swift` |
| **Phase B (`P3`)** Pooled `CVSA-LSE` block early stop | EGM audit flagged `0` live paired speedup + pooled-head bound conservatism (`Law 9, 18`) | Pruned from `Sources/` (`-104` Metal/Swift lines); `Muse-Glimmer` `LSA auto` `1.0039×` (`v10`) / `1.0034×` (`v12`, `EXACT` `5/5`) | **PRUNED (`Law 18`)** | Archived in `Scripts/spike/decode_math/spike_p3_cvsa_lse.swift` |
| **Phase C (`P2`)** Stranded `OT-ES-Tree` on `Inkling-2` | EGM audit flagged `0` shipping `Inkling-2` stochastic tree models (`Law 18`) | Pruned `-781` lines from `Sources/` | **PRUNED (`Law 18`)** | Archived in research history only |
| **Phase E.2 (`P5b`)** Opt-in `Spec-CD` | EGM audit flagged `0` live task-accuracy proof (`Law 9, 18`) | Pruned `-596` lines from `Sources/` | **PRUNED (`Law 18`)** | Archived in `Scripts/spike/decode_math/spike_p5b_spec_cd.swift` |
| **Phase A.2 / D (`P1`/`P4a`/`P4b`)** `CoPrune+`, `FWHT HQ3/QJL1` KV, `E8-Coset-1K` | Failed Apple10 paired roofline / equal-bpw RMSE gates (`Laws 9, 21, 32`) | Beaten by shipped UMA MoE, `Polar-LM4` / `q4_G128`, and `SHVQ2_G64` | **REJECTED (`Law 32`)** | Archived in `Scripts/spike/decode_math/` only (`0` `Sources/` lines) |

---

## 2. Final Paired Interleaved A/B & `llmprobe` Qualification (`v10` vs `22c2d39f` & `v12` vs Wave-2 `master @ 4a77d15f`)

Quiet M5 Max GPU (`./Scripts/preflight.sh --require-quiet-gpu` -> `gpu_idle: yes`, `engine_lock: free`, `98.3–103.6 GiB` UMA free), fresh release binaries (`Scripts/paired_perf.py`, `5` interleaved samples + `1..2` warmups, `--kv-mode q4`, `--context-tokens 4096`, `--temperature 0`, `--seed 42`, `--no-thinking`, `--no-prefix-cache`, `--no-profile`).

| Flagship Pack & Profile | Decode (`v10` vs `22c2d39f` / `v12` vs `4a77d15f`, ratio ± MAD) | Planned UMA (base -> cand) | `llmprobe --compare` / Live QA | Determinism / SHA-256 Parity |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B-QAT-v2-QWP_4`** (`DFlash2 d=4`, UMA) | `v10`: `256.08 -> 262.93` (**`1.0279×`**, `+2.79% ± 0.10%`); `v12`: `242.00 -> 255.77` (**`1.0413×`**, `+4.13% ± 2.83%`) | `33.03 -> 33.03 GiB` (`0` steady allocs) | `100%` conf/cap/fid; **`100.0%` top-1, `0.0000` KLD, `3/3` greedy**; S1/S2/S4/S6/S7/S9 `PASS` (`0` errors) | `d=0` `EXACT` (`94384fb7`); `d=1 == d=2 == d=4 == master` (`260ab6ff`); adaptive `47ee0ccd` (see Sec 2.1) |
| **`Qwen4-35B-A3B-QAT-v2-QWP_4`** (`DFlash2 d=4`, Cold-64) | `v10`: `122.17 tok/s`; `v12`: `115.66 tok/s` (`base` ignored flag & loaded all `256` experts) | **`33.03 -> 8.35 GiB` (`-74.8%`)** | Fixed `--resident-experts-per-layer` forwarding + `isInt8NAX` cold planner; fail-closed CLI smoke `PASS` (`0`, dense, Latent-MoE) | `67/75` spec (`28` rounds), `cold_experts=64/256 staging=64`, coherent Swift (see Sec 2.1) |
| **`Qwen3.8-Flash-Next-QWP-Mixed`** (`DFlash2 d=4 --stream-ngrams`) | `v10`: `134.79 -> 143.20` (**`1.0624×`**, `+6.24% ± 2.84%`); `v12`: `124.19 -> 132.77` (**`1.0691×`**, `+6.91% ± 1.50%`) | `71.59 -> 71.59 GiB` (`0` steady allocs) | `100%` conf/cap/fid; **`100.0%` top-1, `0.0000` KLD, `3/3` greedy** (`0` errors) | `d=0` `EXACT` (`9ffcc918`); cand `d=4` (`71/85`, `24` rounds) now matches `d=0` **`EXACT`** (`9ffcc918`, base drifted `54ecf4c2`) |
| **`GigaChat4-37B-A4B-QWP_4`** (`DFlash2 d=4`, UMA) | `v10`: `134.15 -> 134.44` (`1.0022× ± 0.0026`); `v12`: `129.57 -> 130.07` (`1.0062× ± 0.0058`) | `20.83 -> 20.83 GiB` (`0` steady allocs) | `60/90` spec (`35` rounds, `2.71 tok/rnd`) | **`EXACT` (`5/5`, `f3d38a37`)** |
| **`GigaChat4-37B-A4B-QWP_4`** (`DFlash2 d=6`, Cold-32) | `v10`: `19.75 -> 19.53` (`1.0056× ± 0.0051`); `v12`: `19.64 -> 19.68` (`0.9985× ± 0.0076`) | `6.50 -> 6.50 GiB` (`0` steady allocs) | `67/80` spec (`31` rounds, `3.06 tok/rnd`) | **`EXACT` (`5/5`, `5de8cda0`)** |
| **`Muse-Glimmer-1.5-30B-QAT-QWP_4`** (`LSA auto`) | `v10`: `33.60 -> 33.87` (`1.0039× ± 0.0062`); `v12`: `32.65 -> 32.78` (`1.0034× ± 0.0292`) | `13.02 -> 13.02 GiB` (`0` steady allocs) | Non-regression after pooled `CVSA-LSE` prune | **`EXACT` (`5/5`, `550c90fd`)** |
| **`ERNIE-5.5-Flash-Preview-QWP-Mixed`** (`DSpark d=3`) | `v10`: `57.11 -> 56.74` (`1.0016× ± 0.0100`, quiet); `v12`: identical kernels/rounds (`63/99`, `33` rounds) | `85.83 -> 85.83 GiB` (`0` steady allocs) | `63/99` spec (`33` rounds, `2.88 tok/rnd`) | **`EXACT` (`5/5`, `131cd04a`); `d=1..6` `4/4` `EXACT`** |

### 2.1 Explicit `Law 11` Written Rulings (Floating-Point Associativity Tie Flips)

1. **`Qwen4-35B-A3B-QAT-v2` adaptive 1-CB (`47ee0ccd`) vs fixed `d=1/2/4` (`260ab6ff`):**
   - `d=0` is bit-exact (`94384fb7`) and fixed verify widths `d=1 == d=2 == d=4 == master` are bit-exact (`260ab6ff`). Under adaptive `predictedOptimalDraftCount`, `QWAttnSplitPolicy.qsaNAXSplits` scales Split-K reduction counts inversely with verify batch size `M = 1 + k` and depends on `pos0 + rows` (crossing `96` during the 96-token generation), introducing a 1-ULP Split-K reduction tie flip on the last 2 tokens (`47ee0ccd`).
   - **Ruling:** Accepted under `Law 11` because `llmprobe --compare` (`out/llmprobe/egm_remed_qwen4_{base,cand}.json`) certifies **`100.0%` top-1 agreement, `0.0000` mean / `0.000` max KLD, and `3/3` identical greedy trajectories**, while preserving Wave-2-tuned QSA Split-K schedules across `4K–262K` contexts.
2. **`Qwen4-35B-A3B-QAT-v2` Cold-64 (`b4cb8b95` `d=0`, `9600478b` `d=4`) vs UMA (`94384fb7` `d=0`, `47ee0ccd` `d=4`):**
   - `FNGPUColdMoE` accumulates resident (`e < 64`) and cold-staged (`e >= 64`) experts in two separate passes rather than a single 8-expert loop, changing floating-point addition order across the 8 routed experts by 1 ULP even at `d=0`.
   - **Ruling:** Accepted under `Law 11` as inherent split-pass expert associativity on cold-streaming runs; full `d=0` and `d=4` diffs confirm 100% coherent Swift code with zero corruption.

---

## 3. Gates Executed

- `make lint`: **`0` violations** (style, skills, test determinism, geometry, package DAG `29` targets, capability seams, dead code, Metal constant LUTs `32768/32768 B`, metallib target, metal dispatches, `2,270` kernels).
- `./Scripts/ci.sh`: **`ci ok`** (all parallel host/CPU/UI tests, bounded-parallel GPU parity suites, serial fault/arena/latency tail, CLI smoke, all 4 release binaries, `swifterror ABI: PASS`, `qwg-bench-kernels` `102` entries).
- `./Scripts/verify_m_family.sh`: **`verify_m_family: PASS`** (Apple7 `maxTPTG=384`, Apple8 `maxTPTG=512` `MTL_DEBUG_LAYER=1`, Apple9 `96-GPR` `MTL_DEBUG_LAYER=1`, `10/20/80`-core sweeps, full AGX `kernel_m3` audit).
- Zero new CLI flags, zero new `QWKnobRegistry` knobs, zero new UI tabs/cards, zero new Metal kernels (`-75` net `Sources/QWMetal/` lines, `-1,215` net `Sources/` lines vs `master @ 4a77d15f`, `Law 31`).
