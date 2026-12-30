---
name: qwegine-quant-and-kernels
description: >-
  Use when optimizing or benchmarking Qwegn Metal kernels (GEMM, GEMV, NAX, MoE,
  GDN, MLA/HCA/QSA, small-prefill tiles), researching or packing quantization
  formats and codebook LUTs (HQ*, AQ*, SHVQ*, VQ*, QNGRAM), tuning speculative
  drafters (DFlash 2, DSpine, MTP, ECHO), or auditing UMA scratch residency.
metadata:
  internal: "true"
---

# Qwegn Metal Kernel, Roofline & Quantization Runbook

Follow these eight gates in order when introducing or optimizing a quantization format, LUT-backed Metal kernel, or operator fast path. Consult [apple10-roofline-findings.md](./references/apple10-roofline-findings.md) and [kernel-invariants-and-bench-flags.md](./references/kernel-invariants-and-bench-flags.md) before writing code.

## Procedure

1. **Gate 0 — Roofline Audit, Quality Oracle & Single-Slice Probe:**
   - Check [apple10-roofline-findings.md](./references/apple10-roofline-findings.md) to avoid refuted M5 Max shapes (`W4A8` INT8 NAX, `M > 8` single-pass verify, outer-`m` pre-unpacked GEMV, `8 KiB` `sparse_nax` double-buffering, `16 -> 9` MLA splits, rank-64/SVD compressed LSA, BF16 GDN/KDA state w/ or w/o Kahan residual, BF16 prefill intermediates for speed, `0x6400` FP16-pipe Q4 KV load / lossy FP16-slice `AQ4` GEMV, MLA `h32` shared-KV, Sink-Rel `16x32x32`/`stride=128`/`kv8`, Paged GQA `q4`/`q8` TG shrink, QSA `qTile`/`xchg[2][512]`).
   - Profile live bottlenecks first (`QW_PREFILL_PROFILE=1 QW_DECODE_PROFILE=1`) and trace call-graph reachability across `DenseModule`, `QWMoELayerKernel`, `QWMoEOperator`, `FlashNextModule`, and `NoPE MLA` / `HCA`.
   - **Lossy quant / pruning:** Benchmark MSE, cosine similarity, and logit KL in `Scripts/quantize/` at matched `bpw`; route `< 2.0 bpw` PTQ without QAT only to exact-verified drafters or cold banks passing `llmprobe` + needle gates.
   - **Throughput kernels:** Run an isolated GPU-timestamp probe (`>= 6` alternating pairs, `min-of-2`, `>= 8` reps/CB) — or `.build/release/qwg-bench-kernels --only-core-scaling --samples 6 --repeats 8` for TG-saturation and dispatch-tax ceilings — and implement **one kernel slice per diff**.
2. **AGX `<= 32 KiB` Constant-Cache Isolation & SRAM Staging (`Law 27`):**
   - Keep every Metal PSO's `constant` arrays `<= 32 KiB`: isolate format-specialized PSOs (`QW_SHVQ_ROUTED_DIRECT_LUT`), split runtime-`bits` codebooks via `_sub2` / `template <bool SUB2>`, and stage `2–4 KiB` sub-4-bit LUTs into `threadgroup` SRAM (`ShvqTgLut`).
3. **Code-Generated Tables, Plane Sizing & Residency Toggles:**
   - Keep `Scripts/quantize/*.bin`, `QWQuant`, `Sources/QWMetal/include/`, and `docs/quantization.md` synced from one Python emitter; size mixed raw/quant packs via `PlaneLayout.resolve(e)` (`rawOff != nil` checked first, `16 KiB` aligned); honor `--load-vision`/`--no-load-vision`, `--stream-ngrams`/`--no-stream-ngrams`, and `--no-profile`.
   - For installed or shipped PLE/Engram packs, pack local `QNGRAM v3` (`--ngram-quant vq2_g32`) tables (`ngram.bin` or `engram_l<id>.bin`) inside the flat pack folder, record them in `manifest.json` + the router JSON (`"format": "qngram"`, zero `source_dir`), and smoke-test after HF cache deletion.
   - Map verbatim `256 B`-aligned `QWP1` tensors via `PlaneIO.mapCoalescedZeroCopyPlan` (`4 GiB` page-aligned `bytesNoCopy` windows) instead of anonymous `MTLBuffer` `memcpy` copies; call `pack.adviseDontNeed()` only when zero-copy is inactive (`zeroCopy.isEmpty`).
   - Bound split-attention scratch buffers (`partO`/`partML`) to active split rows (`min(tMax, maxSplitAttnRows)` × `smqaMaxSplits`), never `tMax * maxLongContextSplits`.
4. **Operator Fast-Path Sweep & High-UMA (`>= 75%`) Residency:**
   - Keep `HQ*`/`AQ*`/`SHVQ*` and `q8`/`q4` KV on MMA/NAX paths (`QWGemm`, `QWAttn`, `QWGDN`, `QWMTP`) and apply the residency/aliasing/verify invariants in [kernel-invariants-and-bench-flags.md](./references/kernel-invariants-and-bench-flags.md).
5. **Kernel Inventory Source of Truth & Zero-Warning Closures:**
   - Edit `Scripts/kernel_inventory.json` (and `Scripts/nax_kernels.json` for `#if !defined(QW_DISABLE_NAX)` NAX-only kernels) first, regenerate `QWKernelInventory.swift` + `QWNaxKernelRegistry.swift`, and pass both inventory and reachability gates:
     ```bash
     python3 Scripts/gen_kernel_inventory.py && python3 Scripts/lint_kernels.py
     ```
   - Register every new kernel/container door in its owning operator's `*+PipelineSpecs.swift` (`ADR-025`, verified by `QWRuntimeDoorPlannerTests`); prefer `[[function_constant]]` + C++ `template <...>` specialization (`FC 232` `QW_IS_AQ4`, `FC 241` `QW_FC_LOW_GPR`, `FC 242` `QW_FC_HAS_SOFTCAP` + `fc_overrides` in `Scripts/check_metallib_target.py`) over minting duplicate kernel entrypoints or passing inner-loop structural/container flags as runtime `constant uint&` uniforms.
   - Use explicit closure buffer types (`{ (raw: UnsafeRawBufferPointer) in`) on `Data` / `MTLBuffer` closures (`Law 25`).
6. **Basis Gate, Fast-Math Order, KDA & Split-KV Invariants:**
   - Gate weight-basis `fwht32` rotations at compile time (`#if !QW_BASIS_STANDARD`, verified via `python3 Scripts/check_basis.py`), fold `1/sqrt(128)` (`0.08838834764831844f`) when dropping `fwht32`, preserve `-std=metal4.0 -O2` FP32 `fma` order, and follow KDA/Split-KV/argmax contracts in [kernel-invariants-and-bench-flags.md](./references/kernel-invariants-and-bench-flags.md).
7. **Quiet-GPU Bit-Exact & Paravirtual CI-Safe Unit Tests:**
   - Require `0`-ULP `bitPattern` parity tests without loading real packs, guard NAX dispatches with `XCTSkipUnless(Self.hal.caps.isMetal4TensorCapable, ...)`, clamp `> 256`-thread and dynamic-width dispatches against `effectiveMaxThreadsPerThreadgroup` via `dispatchCheckedThreadgroups`, pass `-mmacosx-version-min=26.2` on every `metal -std=metal4.0` build + `#error` `< 260200` guard (`Law 29`).
   - For inner-loop M5 Metal kernel iteration, run `QW_METALLIB_PRIMARY_ONLY=1 ./Scripts/build_metallib.sh && swift test --filter <Suite>` (plus targeted `QW_SIMULATE_GPU_FAMILY=apple8 MTL_DEBUG_LAYER=1 swift test --skip-build --filter <Suite>` per wave; defer `swift build -c release` and avoid redundant `make metallib && check_metallib_target.py` before `make lint`). Once at the branch-merge milestone gate, verify idle GPU, all 4 metallibs, dispatch lint, metallib targets, and M1–M4 simulation:
     ```bash
     ./Scripts/preflight.sh --require-quiet-gpu && make lint && ./Scripts/verify_m_family.sh
     ```
   - Whenever an edit branches on `QW_LOW_GPR` (`FC 241`), `QW_AQ_SINGLE_ROW` (`FC 238`), or `QW_ROW_BUCKET` (`FC 243`), exercise **both** sides explicitly (native M5 Max + `QW_SIMULATE_GPU_FAMILY=apple8` + `apple9`) across multi-row parity suites (`QWMTPBatchedMLPTests`, `QWAttentionBiasTests`, `QWSafeTensorsMTPParityTests`), not only the newly optimized tier.
8. **Paired Flagship, Context-Cliff Sweep (`Law 38`) & Speculative Parity Qualification:**
   - Run `python3 Scripts/paired_perf.py --strict` (see [kernel-invariants-and-bench-flags.md](./references/kernel-invariants-and-bench-flags.md) for required flags) against fresh `master` release across flagship packs, **all three KV precisions (`f16`, `q8`, `q4`)** for attention/KV/LSA/runtime changes (ensuring minimal `f16` overhead and zero `q4` regression), `qwg-bench-kernels`, `llmprobe`, and `16K+` passkey needles (`100%` SHA-256 greedy parity, `0` steady-state allocations; preserve `out/llmprobe/*.json`).
   - On any sharp context-size throughput or acceptance cliff (`Law 38`), profile stages, thresholds, and active dispatches; when a bug is confirmed, sweep all sibling operators, Metal kernels, runtimes, KV modes, and chip tiers and fix every matching instance in the same wave.

## Error Recovery

| Failure | Fix |
| :--- | :--- |
| AGX `constant` cache spill degrades kernel >2× | Split LUTs into format-specific PSOs (`<= 32 KiB` each) or stage `2–4 KiB` LUTs into `threadgroup` SRAM (`ShvqTgLut`). |
| Corrupt NAX `matmul2d` prefill output with 0 warnings | Pass `-mmacosx-version-min=26.2` and run `python3 Scripts/check_metallib_target.py` (`Platform >= 26.2`). |
| `QW_METALLIB_PATH` ignored during release vs local bisect | Set `QW_METALLIB=<path>/kernel.metallib` (`QWHal.swift` reads `QW_METALLIB`) and run the 2×2 matrix in [kernel-invariants-and-bench-flags.md](./references/kernel-invariants-and-bench-flags.md). |
| `Scripts/paired_perf.py --strict` rejects flags or fails `d=0` | Omit `"--mtp-backend"` when `"--mtp-drafts", "0"`, use `--mtp-draft-strategy hybrid|neural|ngram`, and remove existing `--output` path. |
| `python3 Scripts/check_basis.py` catches `1/sqrt(32)` in std AIR | Fold exact `1/sqrt(N)` (`0.08838834764831844f` for `128`) directly when `#if QW_BASIS_STANDARD` drops `fwht32`. |
| `qwg serve` refuses 2nd instance during `B=2..8` HTTP A/B | `QWPaths.swift` enforces a single-engine PID lock; alternate base/candidate servers sequentially per round (`start -> warm -> timed batch -> SIGTERM`) reusing `paired_http_perf.py` helpers. |
| `qwg serve` rejects `--no-prefix-cache` or `--warm-cache-limit 4096` | Pass `--warm-cache-limit 0 --ssd-cache-limit 0` (`warmCacheLimitGiB` is in GiB `0.0...512.0`, not tokens) and `--lsa-mode off` (not `none`). |
| Apple7/Apple8 (`M1`/`M2`) produces garbage or silent `0`-thread decode (`MTL_DEBUG_LAYER=0`) | Register-heavy pipelines compile with `maxTotalThreadsPerThreadgroup < 1024` without Dynamic Caching; clamp dispatches via `effectiveMaxThreadsPerThreadgroup` / `dispatchCheckedThreadgroups` and verify with `./Scripts/verify_m_family.sh` (`QW_SIMULATE_MAX_TPTG=512 MTL_DEBUG_LAYER=1`). |
| Cold model load stalls `18–40 s` after metallib rebuild or hits post-freeze PSO misses | Register all capability/container/router doors in `QWRuntimeDoorPlanner`, prewarm concurrently via `QWHal.prewarm(specs:)` *before* operator init, freeze once at end of init, and verify `postFreezeMissCount == 0` (`QW_DUMP_PSOS=1`). |
| `qwg run --stats` exits `64` (`Unknown option`) | Pass `--verbose` to print `=== qwg run statistics ===`, `[memory]`, `load breakdown`, and `steady-state allocs`. |
| New kernel fails `QWRuntimeDoorPlannerTests` or hits post-freeze PSO miss | Add the spec to the owning operator's `*+PipelineSpecs.swift` (`ADR-025`) and prewarm specialized `function_constant` variants (`QWHal+Constants.swift`, `QWHal+Prewarm.swift`) only when active. |
| Metal GPU command buffer hangs silently inside `waitUntilCompleted` after refactor | Separate MSL `[[buffer(i)]]` / `[[buffer(i+1)]]` scalar args combined into one Swift tuple `setBytes` leave `buffer(i+1)` unbound; bind each buffer index individually (e.g., `setUInt32s`). |
| Indirect compute dispatch hangs or reads stale grid counts | `memoryBarrier(scope: .buffers)` does not synchronize AGX indirect-grid fetch; call `enc1.endEncoding()` and open a new `MTLComputeCommandEncoder` on the same command buffer before `dispatchThreadgroups(indirectBuffer:)`. |
| `lint_kernels.py` flags `MISSING KERNEL` on non-kernel string literal | Never use `qwg_*` snake_case prefix or temp-dir literals in Swift code or tests (`hasPrefix("qwg_...")`, `qwg_vault_*`); use explicit kernel sets in `Sources/` and hyphenated prefixes (`vaultv2-`) in `Tests/`. |
| `Scripts/check_basis.py` flags unexpected AIR diff on unchanged helper | Replace `static inline` with `METAL_FUNC` (`__attribute__((always_inline))`) on Metal helpers shared across rotated and `-DQW_BASIS_STANDARD=1` builds so LLVM inline-threshold asymmetry cannot trigger false basis diffs. |
| Tie-sensitive GPU parity tests (`QWLSASelectParityTests`) flake intermittently | Verify `0` GPU co-runners via `./Scripts/preflight.sh --require-quiet-gpu` before debugging; external GPU load disturbs near-tie rankings. |
| `QW_PREFILL_PROFILE=1` / `QW_TRACE_ACTIVATIONS=1` prints no layer timings or stats on HyperStream / `GigaChat4` | `QWHyperStreamRuntime` exposes only `QW_FLASH_TRACE=1` (12-layer CB slices) and step-0 `logits_top5`; `encodePrefillSandwichGated` has no layer tracer hooks. Use `QW_FLASH_TRACE=1 --verbose` + isolated spikes instead. |
| `metal-tt` fails on Metal 4 NAX `.metallib` (`unsupported deferred-static-alloca-size`) | Restrict offline `metal-tt` to Metal 3.2 `kernel_m3.metallib` / non-NAX kernels; inspect bare-metal Apple10 NAX regs/spill/tgmem/`__TEXT,__text` via `Scripts/dump_nax_archive.swift` (`MTLBinaryArchive`) or `python3 Scripts/audit_agx_codegen.py`. |
| Standalone GPU microbench shows inverted medians vs paired ratios (`< 100 us`/CB) | AGX DVFS drops below `Maximum` (`1.62 GHz`) between tiny CBs; batch `>= 8–16` dispatches inside one `MTLCommandBuffer` (`>= 200–300 us` GPU time) and warm up `>= 6` CBs before timing. |
| `NAXTile::frag_at<0, nn>()` fails Metal template compilation on loop variable `nn` | Use `const_for_loop<0, N, 1>([&](auto idx) { ... frag_at<0, idx.value>() ... })` so fragment indices are compile-time constants. |
| `audit_agx_codegen.py --nax` flags `> 16 KiB` `__TEXT,__text` I-cache bloat on NAX GEMM | Add `STEEL_PRAGMA_NO_UNROLL` to fallback scalar tail loops and inner epilogue `j`-loops, then re-verify `spills=0` and `>16KiB_text=0` via `python3 Scripts/audit_agx_codegen.py --nax --filter <name>`. |
| Shared `static inline` Metal helper fails with `program scope variable must reside in constant address space` or `threadgroup` in non-kernel | Mark program-scope constants `constant` (or `#define`), declare `threadgroup` arrays in the `kernel` entry point, and pass `threadgroup` pointers into `static inline` helpers. |
| One `QW_LOW_GPR` / `FC 241` branch passes `0`-ULP while the opposite branch silently corrupts odd rows (`M >= 2`) | Probe `lowGPR=true` vs `lowGPR=false` directly against `M=1` and inspect LLVM AIR IR (`xcrun -sdk macosx metal -std=metal4.0 -mmacosx-version-min=26.2 -ISources/QWMetal -ISources/QWMetal/include -S -emit-llvm <file.metal> -o /tmp/out.ll`) to pinpoint the exact wrong shuffle/accumulator operand without guessing. |
| `MTL_DEBUG_LAYER=1` aborts with `buffer length 12 < 16` on a multi-mode kernel (`M < 4`) | Type polymorphic buffers whose narrow/scalar modes bind `< 16 B` as `device void*` instead of `device uint4*` (e.g., `qwg_dflash_rmsnorm` `yRot`) and cast inside the wide-vector branch. |
| Existing Metal unit test fails on raw `lib.makeFunction(name:)` after adding `[[function_constant]]` | Grep `Tests/` for raw `makeFunction(name: "<kernel>")` whenever specializing an existing kernel with `QW_FC_*`, switch to `MTLFunctionConstantValues`, and test both `false`/`true`. |
| Marginal (`<= 3%`) paired A/B regression appears right after a long (`> 10 min`) GPU sweep | Let the GPU cool `>= 30 s` and re-run `>= 6` interleaved pairs (`paired_perf.py`) before reverting; sustained thermal throttling can invert narrow margins. |
| Metal compilation or `build_metallib.sh` fails after macOS auto-updates Xcode | Run `xcodebuild -downloadComponent MetalToolchain`, rebuild via `./Scripts/build_metallib.sh`, and re-verify `python3 Scripts/check_metallib_target.py`. |
| Long-context shared-KV verify or cost-policy tuning regresses `4K`/`64K` (`-3%`) | Gate shared-KV union verify on `pos0 >= 16_384` (`QWQSAEncoders`) and gate QSA cluster surcharges in `QWMoECostDraftPolicy` strictly on active pruning (`useCluster == true`, `>= 69,632` tokens, `lsaClusterRegion != nil`). |
| `QWP1` model load takes `15–45 s` (`weights=...` dominates) and doubles UMA RSS | Map verbatim `256 B`-aligned tensors with `PlaneIO.mapCoalescedZeroCopyPlan` (skipping `pack.adviseDontNeed()` while zero-copy buffers live) instead of `memcpy`-ing into an anonymous `MTLBuffer`. |
| Engine RAM / scratch explodes by `16+ GiB` when raising `prefillChunkSize` | Bound split-attention partial buffers (`smqaPartO`/`smqaPartML`) by `min(tMax, maxSplitAttnRows)` and actual `smqaMaxSplits`, matching the kernel's split-row guard. |
| `audit_agx_codegen.py --nax` shows `144–272 B` spill even at `< 116` temp regs | Live-across-loop `cooperative_tensor` accumulators trigger `64 B`/tensor LLVM stack allocas; store `of*` in plain `vec<float, 8>` registers with local `oc` around `pv_op.run()` when `q + of` fits 128 GPRs (`sMQA`), and never hold `s_ct` live across `threadgroup_barrier`. |
| Dedicated TG staging buffer crosses `19,114 B` (`3->2 TG/core`) or `128`-half stride hits 32-bank conflicts | Use a `132`-half (`264 B`) bank-free stride with `uint4` device loads split into two `uint2` TG stores (keeps `Sink-Rel` at `18,944 B <= 19,114 B` = `3` TGs/core without bank conflicts). |
| `q4`/`q8` paged NAX prefill regresses `-6%` (`48 B -> 80 B` spill) after vectorizing KV loads | Use sequential `half4` TG stores (not `uint4`) in `qwg_q8_load8`/`qwg_q4_load8` (`qw_kv_paged.metalh`), keeping `uint4` staging strictly for `f16` `MODE == 0`. |
| Targeted `swift test` in `.worktrees/<task>` fails on missing `Scripts/spike/out/*.bin` or `out/vision_decision_oracle` fixtures | Symlink the primary checkout's fixture directories transiently under `trap 'rm -f Scripts/spike/out out/vision_decision_oracle' EXIT` (never delete real directories in primary checkout). |
| Lifting Metal 3.2 (`M1–M4`) guards (`#if __METAL_VERSION__ < 400`, `!isMetal4TensorCapable`) regresses M5/M6 or breaks greedy parity | Keep Metal 3.2 workarounds (`ShvqTgLut<4>`, `qwattn_paged_mma` hoisting, `QWMTPBatchedMLP n >= 2048`) gated off Metal 4 unless an independent quiet-GPU paired A/B wins on M5/M6 across `f16`/`q8`/`q4` with exact parity. |
| Wave 2 `.swar`/`.w4a8Swiz` `DSpark` fails load, hits PSO miss, or double-rotates FWHT | Switch `QWDSparkWeights` to `containerKind(from:)` across single + `concatQuantPair`/`concatQuantSeries`, preallocate `hal.w4a8Scratch` + prewarm all views before `hal.freezePipelines()`, guard dense MLP FWHT with `!gu.isInt8NAX && !gu.isSWAR`, and pin `self_attn.wo_a.weight` to `shvq4_g32`. |
| `>= 90 GiB` pack Jetsam/OOM or `available=` jitter during back-to-back runs | Store staging packs under persistent `out/` (never `/tmp`), lock `--os-reserve 20` with `--evict-prefill-scratch always` on 4K/8K prefill, and wait `>= 15s` until `uma_reclaimable_gib >= 112`. |
| `qwg_mla_dsa_sparse_attn_mma_split` spills (`96r/16spill`) on `applegpu_g15g`/`g16s` after adding tail-slot guards | Trim trailing `-1` slots in place (`while (slots > 0u && rowList[slots - 1u] < 0) --slots;`) without extra live-across-loop registers and re-verify `Scripts/check_metallib_target.py`. |
| `fast::exp2` inside speculative drafter attention flips a late greedy token | Restore IEEE `exp` (preserving exact `SHA-256` token-stream parity per `Law 11`) and benchmark again before keeping any fast-math change. |
| Shared kernel edit fixes one model (`QWIHCTests`) but breaks a sibling (`QWMHCRouterTests`) | Gate architecture-specific epsilon/normalization variants on a loaded capability flag or `[[function_constant]]` and run both model suites (`QWMHCRouterTests` + `QWIHCTests`) before merging. |
