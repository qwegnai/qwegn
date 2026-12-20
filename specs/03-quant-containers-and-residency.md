# 03 — Quant Containers, Plane Sizing, Checked POSIX I/O & Residency

> Normative specification for pack containers (`QWQuant`, `QWLoad`), `PlaneLayout`, `QWPOSIX`, and runtime residency flags.

## 1. Supported Weight Containers & Codebook Isolation
- **Containers:** `HQ*` (group-quantized Hadamard), `AQ*` (additive vector quantization), `SHVQ{1,15,2,3,4}_G{32,64,128,256}` (Signed Hadamard e-means Vector Quantization, including 1.5-bit `SHVQ15` sub-2-bit with 0-ULP CPU/Metal parity via `QWSHVQBlock`), `Tile16_W4A8_G{64,128,256}` (4-bit tile-16 INT8-activation container across dense, head, GDN, and indexed MoE with split `m16`/`m16_wk2`/`swiglu_nax_m16` Metal 4 NAX and Metal 3 kernels, `w4a8_tile16.py` QAD packer, `hf_int4_importer.py` lossless HF importer for `MLX-affine`, `compressed-tensors`, `AWQ gemm`, and `AutoRound`/`GPTQ`, and `QWMTPTDraftHead` support), `Tile16_W8A8_G{64,128}` (8-bit tile-16 INT8-activation container templated via `Tile16_IntNAX<BITS, SUBS>` across dense, head, GDN, indexed MoE, and `QWDecisionPackEngine`; stores `sb[16] = half2(scale, bias')` with `bias' = bias + 128 * scale` and zero-overflow `Float16` encoding, `0.0` for symmetric `w8a8_int8`; imports official `w8a8_int8`, `compressed-tensors` INT8, and `MLX-8bit` checkpoints including LFM VL channels-last conv transpose and ignored BF16 linear quantization; Law 32 M5 Max spike measured `96.0 TFLOPS` at `M=512` and `91.6–92.5 TFLOPS` at `M=2048`, auto-dropping `W4A16_INT`/`W8A16_INT` at `41–47 TFLOPS`), `VQ*` (e.g., `VQ2` PLE tables), `QNGRAM` / HyperPLE streams (`FNNgramMLXRows`, `FNNgramShards`, `FNNgramBinRows`, `QWHFPLENgramRows`), `QWP-Mixed` packs combining native `MXFP4_G32` (`u8`) MoE slabs with `HQ8_G32` linears and `BF16`/`F32` recurrence/vision tensors, and raw/block-FP streaming containers (`BF16`, `F16`, `FP8_E4M3` `[128,128]`, `MXFP4_G32`, `MXFP8_G32`, `NVFP4_G16`, and `mlx8_dir` `AQ8_G64` via `QWStreamingCheckpointSource`).
- **Basis marker verification (`QWHal`):** Every compiled `.metallib` carries an explicit basis marker (`qwg_basis_marker` for `.rotated`, `qwg_basis_marker_standard` for `.standard`). `QWHal.init` throws `QWHalError.metallibBasisMismatch` if pack weight basis and metallib basis disagree.

## 2. `PlaneLayout` Mixed-Plane Byte Resolution
Mixed raw BF16/FP16 and quantized weight tensors (including `DFlash` / `DSpine` drafters) resolve byte counts exclusively via `PlaneLayout.resolve(entry)` (`Sources/Foundation/QWLoad/PlaneLayout.swift`):
1. Check `entry.rawOff != nil` **before** checking quantized plane offsets (`hq4Off`).
2. Compute `.raw` bytes via `shape.reduce(1, *) * rawElemBytes`; compute `.hq4` bytes from `experts * eHq4` (3D MoE banks) or `n * (k / hqGroup) * hqBlockBytes`.
3. `QWCheckpointTensorLoader.mapCachedMoESlab` enforces explicit `sysconf(_SC_PAGESIZE)` modulus alignment checks before `mmap`/zero-copy projection.
4. `DriverWeightKernels.resolveHeadSpec` and `QWWeightAllocationPlan` resolve tied embeddings (`tieWordEmbeddings` fallback to `model.embed_tokens.weight`) and `.nativeAffine` SafeTensors heads/MTP uniformly within the single `QWEngineDriver`.
5. Hybrid 8-bit group-32 packs (`Scripts/quantize/pack.py --hybrid-hq8-from`) emit interleaved `36 B` `Block_AQ8_G32` (`hq4_off` + `hq:{bits:8,group:32}`), `QWAdmission.hybridModelResidentBytes` prices 8-bit groups at `36 B`, and `QWCheckpointTensorLoader.span` / `stackedSpan` fail loud (`QWCheckpointLoaderError.unsupportedLegacyPlanarHQ8`) on deprecated `34 B` planar `hq8_off` entries.

## 3. Zero-Copy Buffer Lifetimes & Checked POSIX I/O
- **Zero-copy retention (`PlaneIO.mapZeroCopyRange`, `PlaneIO.mapCoalescedZeroCopyPlan` & `DispatchData`):** Both `MTLBuffer(bytesNoCopy:)` and `DispatchData` mappings retain the backing `QWQuant.Pack` via `nonisolated(unsafe)` lifetime extension across deallocation (`withExtendedLifetime(...) {}`) without `@Sendable` capture warnings, preventing premature `munmap` under async consumers. `PlaneIO.mapCoalescedZeroCopyPlan` coalesces sorted `256 B`-aligned `QWP1` tensors into page-aligned `bytesNoCopy` Metal windows (`WideResidual` and `Inkling-2` loaders skip `pack.adviseDontNeed()` whenever zero-copy buffers are active).
- **Checked `pread` loops (`Sources/Foundation/QWCore/QWPOSIX.swift`):** Direct `Darwin.pread` reads across `QWDispatchIO`, `QWCoalescedShardReader` (`F_NOCACHE` `4`-lane host ring, bounded `32`-fd LRU, zero `mmap`), `FNNgramMLXRows`, `FNNgramShards`, `FNNgramBinRows`, and `QWHFPLENgramRows` route through `QWPOSIX.preadUpTo` and `QWPOSIX.preadExact`:
  - Reject negative `fd`, `count`, or `offset` with `QWPOSIXError.invalidArgument`.
  - Check `offset + Int64(totalRead)` with `addingReportingOverflow`.
  - Retry `EINTR` and partial short reads until `count` or EOF; `preadExact` throws `QWPOSIXError.shortRead` on premature EOF.

## 4. Runtime Residency Toggles & Hermetic Mode
All containers and the unified `DenseModule` / `QWEngineDriver` (including `QWHyperStreamRuntime`) honor runtime residency controls without hidden overrides:
- `--load-vision` / `--no-load-vision`: Loads or omits the ViT encoder; image requests when disabled fail cleanly without lazy surprise allocations.
- `--stream-ngrams` / `--no-stream-ngrams`: Streams HyperPLE / `QNGRAM` tables from NVMe via a bounded cache rather than pinning full tables in GPU/RAM.
- `--no-profile`: Bypasses `~/.qwg/settings.json` and per-model profile overrides for deterministic, hermetic CLI/bench execution (enforced by `Scripts/paired_perf.py`).
