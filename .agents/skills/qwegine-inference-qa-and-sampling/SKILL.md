---
name: qwegine-inference-qa-and-sampling
description: >-
  Use when modifying or debugging Qwegn runtime inference, sampling (QWSampler,
  repetition_penalty), multi-turn prefix caching (PrefixCache, QWFlashNext),
  speculative decoding (MTPVerification, DFlash 2, DSpine, .ngram, PLD),
  thinking budgets, constrained/tool decoding, or running live QWServer /
  llmprobe / 1M-context QA.
metadata:
  internal: "true"
---

# Qwegn Inference Coherence, Sampling, `llmprobe` & Multi-Knob QA

Follow these five steps whenever modifying runtime inference, sampling, prefix caching, speculation, or `QWServer` endpoints.

## Procedure

1. **Enforce Generated-Only Sampling & Emitted-Token History (`QWEngine` + `QWFlashNext`):**
   - Scope `repetition_penalty` strictly to the trailing `256` generated tokens (`QWEngineSession.repetitionPenaltyWindow = 256`, `activeRepetitionHistory`, `FNGPUSessionData.recentGeneratedTokens`) using consecutive-cycle detection (`QWSampler.loopRepetitionTokens`: `4×` p1, `3×` p2, `2×` p3..96, `>= 6×` trailing-16 burst, 3rd trailing `8`-gram), keeping prompt tokens and `</think>` unpenalized.
   - Write only the actually sampled/emitted token (never parallel greedy `argmax`) into `tokenHistory`, `tokenRecycler`, `seenTokens`, `FNGPUSession.drawFirstToken`, and speculative seam/batch loops (`FNGPUEngine+Seam`, `FNGPUBatchScheduler+Drive`, `FNGPUDFlash`). Keep zero-copy greedy fast accept enabled via `!session.seenTokens.contains(draftTok)`.
2. **Preserve Multi-Turn Cache, Prefill/Decode Sync & Speculation Parity:**
   - Write live prefill head logits (`runsHead == true`), gate `tokenRecycler`/`.ngram`/`PLD`/`DFlash 2`/`DSpine` on `(constraint?.isUnconstrainedNow ?? true)`, pass `streamsCommittedRounds: true, onStopToken:` in `generateExperimentalStochastic` (note seeded stochastic runs execute serial intentionally), suppress `activeConstraint` on intermediate `.naive` prefill tokens (`DriverPrefill`), drain `session.lastCommitCB` before serial fallback in `DriverDecode.forwardStep`, and skip `mtpPromptEmbeddings` `memcpy` when `dflashDrafter != nil`.
   - Keep external drafter (`DFlash 2`, `DSpine`) vocabulary bounds strictly separated (`QWDFlashDrafter.resolveProposalVocabs`): `codebookVocab` for `anchorToken` / predecessor codebook rows (`buffer(13)`), `distributionVocab` (`targetVocab`, e.g. `geometry.vocab` / `unpadded_vocab_size`) for `QWSamplingDistribution` & `beginGumbelRound`, and `scoreVocab` (`min(distributionVocab, draftVocab)`) for candidate filtering.
   - Initialize `QWMTPRandomStream` unconditionally on `!isGreedy` (even when `runNeuralPropose == false` on canonical or `.ngram` rounds), truncate/roll back `keptDraftRows` on `stopIDs` and `remainingMaxNew`, and isolate single-slot sidecars (`sessionSlotCount == 1`) from `B > 1` batch prefill/decode/cache paths (`isSingleStreamDFlashSlot`).
   - Map `reasoning.effort` (`low` → `256`, `medium` → `1024`, `high` → `4096`, `xhigh` → `8192`) in `QWServerSchema.resolvedThinkingPolicy` (apply `reserved` cap when `enable_thinking: true` omits effort at `max_tokens > 32`) and clear stale `session.params.maxTokens` in `chat-presets.js`.
   - For GPU stochastic (`T > 0`) speculative verification (`QWTokenSelector`, `QWSpeculativeRoundResolver`, `QWAdaptiveDraftPolicy`): require `effectiveRelaxedMargin == 0` in `gpuVerifyEligible` (otherwise preserve `readAsyncDraftProposals`), evaluate sparse-overflow LC fallbacks under untruncated `topK: vocab, topP: 1.0` matching `hdr.gumbelToken`, keep `!isGreedy && !hasExplicitSeed` guards on wall-clock EMA timing updates across both `.autoregressiveChain` and `.blockDiffusion`, and clear `session.mtpDraft = -1; session.mtpActive = false` when non-sparse resync yields an empty proposal list.
   - **Poisoned Queue, Multi-CB Unwind & Deferred SSE Framing:** Preserve underlying `MTLCommandBufferErrorDomain` / `IOGPUCommandQueueErrorDomain` errors across drafter/MTP guard fallbacks so `QWHal` replaces poisoned queues and invalidates KV/session state; await **all** committed CBs on multi-cut unwind (`FNGPUDecodeStack`); defer streaming `HTTP 200` headers via `QWSSESession.armDeferredBegin` + `cancelPreStartIfUnstarted()` (returning JSON `500`/`400` on pre-token faults and `event: error` without trailing `data: [DONE]` mid-stream).
   - **Actor Load-Publication Waiters:** Park concurrent `ensureLoaded` waiters on generation-keyed `CheckedContinuation`s resumed via a non-throwing `defer` only *after* `.loaded`/`.failed`/`.unloaded` publication (never re-await raw `loadTask.value` inside a `while true` loop across actor `await` hops such as `residencyPool.commitLease`), and guard admission loops with `try Task.checkCancellation()` + `await Task.yield()`.
   - **Prefix Cache, Multi-Agent Slots & Model Identity:** Snapshot at template-stable pre-generation boundaries (`<|im_start|>assistant\n<think>...` excluded), key `.qwcache` deterministically (FNV-1a/SHA-256, never Swift `Hasher()`), offload warm/SSD `F_NOCACHE` writes off TTFT, resolve multi-agent slots continuation-first with `retainPrefixLength` shared base (and near-continuation reuse in `QWSlotPinnedLRUStore.resolveSlot` via `nearContinuationSlotLocked`: matching `rootHash` + tail divergence `<= 64` against `_slotLastTokens`, `_slotBaseKey`, or monotonic `_slotPriorTokenCount`, excluding `_sharedBaseKeys` lengths, before empty-slot allocation), enable exact-repeat `matchLongestPrefix(..., allowExact: true)` via cached `finalNormRow` + `config.entryLimit`, keep historical turns strictly monotone (`QWMemoryVault.historicalSectionCache`, `.backwards` sentinel slicing, incremental COW byte accounting for `isSharedBase`), preserve version dots via known-extension-only `QWModelRoot.canonicalModelName` + `canonicalModelFamilyStem`, and filter auto-discovery by `$0.supported`.
   - **Honest Telemetry, Speculation Decoupling & Context Ceiling:** Compute prefill `tok/s` on uncached suffix tokens only; divide post-TTFT `decodeSec` by `max(1, tokens - 1)`; coalesce `< 0.5 ms` burst emissions and call `resetDecodeStepClock()` after sync cache work; never suppress speculation on passive `hasActiveTools` or standard sampling; keep `allowsSpeculativeBatch` (`B >= 2` sparse-MoE `NextN`), bounds-check token readbacks (`0..<vocab`), snapshot `QWSpeculationBackoff` (`neuralDraftBackoff`), preserve `hasActiveTools` special tokens in `ChatStreamCapture`, step down verify to serial when `position + verifyWindow.rows > ropeRows`, map context overflow to HTTP `400` `context_length_exceeded` (never `500`), and keep `TCP_NODELAY`.
3. **Run Mandatory 9-Scenario Multi-Model Live `QWServer` QA Gate (`Law 28`):**
   - Confirm quiet GPU (`./Scripts/preflight.sh --require-quiet-gpu`), launch `qwg serve ... &` as its own standalone statement (never chained after `&&` on the same command line, which backgrounds the whole `&&` chain and causes client `Connection refused`), and run sequential QA across installed flagship families (`Dense/Looped`, `Dense`, `SHVQ MoE`, `Flash-Next`, `Hybrid MoE` — use `Qwen4-35B-A3B-QAT-QWP_4` as the canonical Qwen4 flagship pack going forward) requiring `0` `ERROR`/`FATAL`/`panic` lines and clean `finish_reason == "stop"`:
     1. **`S1` Multi-turn WebUI:** 3 turns, warm prefix hits (`cached > 0`), `temperature: 0.4`, `top_p: 0.95`, `repetition_penalty: 1.5`, `tools`, `enable_thinking: false`.
     2. **`S2` Thinking budgets:** `low`/`medium`/`high`/`xhigh` + omitted effort at large `max_tokens` (`repetition_penalty: 1.5`).
     3. **`S3` Greedy + penalty sweep:** `temperature: 0.0` at `repetition_penalty` `1.0`, `1.05`, `1.5`.
     4. **`S4` Seeded determinism:** Fixed `seed` paired runs match exact length and text (`max_tokens >= 512` so `finish_reason == "stop"`, printing `eq`, `finish_reason`, and lengths in assertion errors).
     5. **`S5` Uncached streaming:** `stream: true, cache_prompt: false` (`cached=0`, active `spec:` logs).
     6. **`S6` Structured JSON, logprobs & stops:** Schema conformance, finite `logprobs`, stripped `stop` sequences.
     7. **`S7` Forced tool call:** `tool_choice` valid JSON arguments.
     8. **`S8` Multi-protocol:** `/v1/responses` (`previous_response_id`), `/v1/completions` (`echo` + finite `logprobs`), `/v1/messages` (Anthropic `thinking` budget).
     9. **`S9` Concurrent `B=4` streaming:** 4 parallel `cache_prompt: false` requests with distinct answers (`0` bleed).
4. **Run Two-Phase `llmprobe` & External Harness Qualification (`qwg serve`):**
   - Separate fast 6-pack `Code-10` regression sweeps from full new-model/milestone qualification (`Code-100` + `llmprobe --full` + `EvalPlus` / `Inspect AI` / `lm-eval` / `Promptfoo` with `--no-thinking` and `15s` cooldowns between packs).
   - On an idle GPU, bind `qwg serve` to an ephemeral/isolated port (never `:8080` or `:18080` targeted by background agent daemons) with `--context-tokens >= 73728` (so `llmprobe`'s `~32.9k` and `~65.5k` scaling rungs both succeed; run via `node ../llmprobe/bin/dist/llmprobe.mjs` if `llmprobe` is not on `PATH`), always pass `-m <model_id>`, assert `report["target"]["model"] == expected_model`, and preserve outputs in `out/llmprobe/`:
     ```bash
     llmprobe http://127.0.0.1:18299 -m <model_id> --full --eval --eval-suite code --reasoning off
     ```
   - Verify `0` HTTP/transport errors across `conformance`, `capability`, `agentic`, `fidelity`, and `bench`, steady `20m+` `loadDrift` (`0` UMA paging dips), deduplicated `"special": false` tool IDs, and clean parallel `<tool_call>` splitting.
   - For re-quantized vs baseline pack parity, save both JSON reports (`--no-bench --no-save --reasoning off --save <path>`) and run `node ../llmprobe/bin/dist/llmprobe.mjs --compare <base.json> <cand.json> --no-save --no-color` to measure top-1 agreement %, mean/max KLD (nats), and `3/3` greedy path parity.
5. **Run `1M`-Context & Long-NIAH Budget Qualification:**
   - Calibrate looped/reasoning-capable models (`Inkling-2-Mini`) with an `8K` dry run first (`--max-tokens >= 1024`, `hit_max_tokens == false`, `steady_allocs == 0`) before launching `16K / 128K / 300K` 3-needle passkeys; verify `1M` (`1,048,576`) UMA admission (`planned <= available`, `0` steady allocs) with a deterministic short prompt.
   - For `> 1M` capability qualification (`1.5M–4M+`), never rely on local PPL or single-needle passkeys alone (hybrid `75%` GDN recurrence keeps local code PPL flat even when global attention collapses); pair same-position `QW_ECHO_LOGPROBS_WINDOWS` PPL with direct `QW_LSA_MASS_PROBE=1` (`1 - ε`, `top-1`, `top-10`) plus adversarial multi-key (`MK/MV-NIAH`), 3-hop `VT`, and temporal-overwrite checks to separate RoPE/YaRN exhaustion from sparse selector budget loss.

## Error Recovery

| Failure | Fix |
| :--- | :--- |
| `POST /v1/messages` returns `404` on `"qwegn"` model alias | Pass the loaded pack's exact `model` name (`strictNotFound: true` in `QWHttpServer+Anthropic`). |
| `S9` concurrent `B=4` hits `finish_reason == "length"` | Set `max_tokens >= 160` so verbose/LaTeX models (`SenseNova-Loop-9B`) finish naturally with `"stop"`. |
| Bare `assert` in Python QA harness logs empty error string | Format assertion errors explicitly as `f"{type(e).__name__}: {e}"`. |
| `llmprobe --full` fails at `32.8k` or `65.5k` scaling rung | Restart `qwg serve` with `--context-tokens >= 73728` (`~65.5k` sends `65,443` tokens). |
| Looped model hits `max_tokens` during `--no-thinking` NIAH | Calibrate at `8K` with `--max-tokens >= 1024` and grade extracted final-answer blocks. |
| `qwg run --seed -1` fails `ArgumentParser` with `Unknown option '-1'` | Pass negative random seed as one flag token (`--seed=-1`). |
| `QWMTP protocol: Gumbel proposal does not match the reserved round` | Pass `targetVocab` (`distributionVocab`) separately from sliced `draftVocab` (`scoreVocab`) and padded `codebookVocab` so `QWSamplingDistribution.vocabulary` matches `beginGumbelRound`. |
| GPU unit test reads `0.0` inside `encodeHeadLogits` / encoder callback | `MTLComputeCommandEncoder` callbacks run before `cb.commit()`; project through a GPU head (`encodeSlicedHeadLogits`) and assert on post-`waitUntilCompleted()` outputs (`propRes.drafts`). |
| `100%` prefix cache misses in multi-turn chat or multi-subagent runs | Verify retention stops before generation/`<think>` tail, continuation-first slot selection + `retainPrefixLength` are active, exact-length `finalNormRow` hits are enabled, and batch mode preserves cache keys. |
| External evals (`EvalPlus`, `lm_eval`, `Promptfoo`) return empty `message.content` at `max_tokens <= 1024` | External clients omit `enable_thinking`/`reasoning_effort`; launch `qwg serve` with `--no-thinking` (or `reasoning` off) so `<think>` does not consume the output budget. |
| Live client/agent hits unexpected slowdown or HTTP `500` | Correlate `~/.qwg/logs/qwg.log` request timestamps, `cached=` hit ratios, and `Switching active model` lines against caller harness logs before running synthetic repros. |
| SSE stream returns `HTTP 200` and `[DONE]` despite GPU command-buffer error | Route headers through `QWSSESession.armDeferredBegin` / `cancelPreStartIfUnstarted` and preserve Metal error domains across fallback guards. |
| Mid-context (`4K–16K`) decode drops ~2× on low-KV-byte dense/looped models (`q4` KV, `<= 8` KV heads) | Verify `QWLSAConfig.sparseActivationThreshold(phase:isMultiHeadDirect:kvBitsPerElement:hasSinkRel:)` is active under `--lsa-mode auto` (no explicit `--lsa-budget` pinning) and profile `QW_DECODE_PROFILE=1` across `4K/8K/16K/32K`. |
| `q4` KV greedy `d=0` vs `d=5` (`--mtp-relaxed-margin 0`) differs on open-ended phrasing while `f16`/`q8` match | Verify `d=5` vs `d=5` determinism and diff the first diverging token to separate FP16 GEMV-vs-GEMM near-tie flips from correctness bugs. |
| Multi-pack `llmprobe` sweep silently tests the same default model across runs | Always pass `-m <model_id>` to `llmprobe` (otherwise it picks `/v1/models[0]`, e.g., `Nanbeige4.3-3B-QAT-QWP_4`) and assert `report["target"]["model"] == expected_model` on every saved JSON. |
| `qwg serve --no-memory-pack` exits `64` (`Unknown option`) | `--no-memory-pack` is supported on `qwg run` only; omit it on `qwg serve` (Memory Packs stay inactive unless `--repo` / `--docs` is passed). |
| `llmprobe --json-out <file>` fails with unknown option | Pass `--save <path>` (e.g., `--save out/llmprobe/<run>.json`) to persist structured `llmprobe` JSON reports. |
| `POST /v1/models/load` hangs `120 s` at `100%` CPU after `"Model loaded"` when a request arrives mid-load | Park concurrent `ensureLoaded` waiters on generation-keyed `CheckedContinuation`s drained after `transition(to: .loaded/.failed/.unloaded)` and `await Task.yield()` in `beginAdmittedRequest`. |
| `qwg run ... "<prompt>"` exits `64` (`Unexpected argument`) | Pass prompt text with `--prompt "<text>"` (or `--prompt-file <path>`); the single positional argument is `<pack>`. |
| `qwg serve --lazy-load` exits `64` (`Unknown option`) | Pass `--lazy` / `--no-lazy` on the CLI (`lazyLoad` is the `settings.json` key name only). |
| Warm-RAM slots fill with duplicate ~1 GB entries of one conversation and evict recurrent checkpoints on stripped-thinking (`N-1`) turns | Reuse the matching slot in `QWSlotPinnedLRUStore.resolveSlot` when `_slotRootHash` matches, `common >= rootPrefixTokenCount`, `common` is not a `_sharedBaseKeys` length, and tail divergence is `<= 64` against `_slotLastTokens`/`_slotBaseKey`/`_slotPriorTokenCount`; avoid loose percentage overlap thresholds that collapse parallel subagents sharing long system prompts. |
| `S3` greedy/penalty sweep or `S8` `/v1/responses` fails with truncated output or `finish_reason == "length"` | Set `max_tokens >= 512` in `S3` and `max_output_tokens >= 256` in `S8` `/v1/responses` so verbose or thinking-capable packs terminate cleanly with `"stop"`. |
| Back-to-back `>= 90 GiB` `qwg run` loops jitter `available=` or trigger Jetsam/OOM | Lock `--os-reserve 20` identically across arms, pass `--evict-prefill-scratch always` on 4K/8K prefill, wait `>= 15s` until `uma_reclaimable_gib >= 112`, and keep staging packs out of `/tmp`. |
