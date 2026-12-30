---
name: qwegine-model-onboarding
description: >-
  Use when onboarding a new HuggingFace model architecture or variant to Qwegn
  (config decoding, capability structs, QWP1 packer adapters, 2-layer PyTorch
  oracles, synthetic E2E tests, and pack qualification).
metadata:
  internal: "true"
---

# Qwegn New Model Onboarding & Oracle Runbook

Follow these five steps when adding support for a new HuggingFace checkpoint architecture without model-coupled hacks.

## Procedure

1. **Audit HF Config, Python Defaults & Synthetic Test Constraints:**
   - Read `config.json`, `configuration_*.py` (`PretrainedConfig.__init__` defaults omitted from `config.json`), and `modeling_*.py` side by side before editing `Sources/`; separate Tier-1 vendor/upstream code (`huggingface/transformers`: `layer_types`, `output_gate_type`, `ple_layer_ids`, `hc_lowrank`) from Day-0 rumors, diff `config.json` (`rope_parameters`, `mtp_num_hidden_layers`, `max_position_embeddings`) and safetensors headers on Preview → Final variants, and strip `*template*` keys without ingesting `*.jinja` blobs (`Law 24`).
   - Verify boolean/dimension flags verbatim against the real checkpoint (e.g., `use_mla_nope`, `num_kv_heads_for_linear_attn == 0` fallback, `vision_config.num_position_embeddings`, 3D MRoPE cursor delta).
   - Keep synthetic MoE test fixtures at `E % 32 == 0` (`32 <= E <= 1024`, `K <= 32`) for `QWGemmMoERouter`, and pass `mtpBackend: nil` whenever `mtpDrafts == 0` (`"standard"` requires `1...15`).
   - For synthetic vision parity tests, validate fixture JSON directly with `_ = try QWModelDescriptor.decode(configJSON: cfgData)` before instantiating `QWVisionCheckpoint` (it silently falls back to `inferConfig` with `headDim = 64` on decode errors), use realistic Xavier weight scaling (`~0.04–0.05`, never `0.25`) so FP16 activations stay in range, and keep `1e-4` strictly on CPU FP32 reference paths while asserting `1e-3` (vs FP64) / `5e-3` (vs FP32) on default Metal FP16 `QWVisionOnDemandBackend` (`Law 11`).
2. **Decouple via Capability Seams (`Scripts/lint_capability_seams.py`):**
   - Extend capability structs in `QWCore` (`KDAConfig`, `MLAConfig`, `MoERoutingConfig`, `SwiGLUClampConfig`, `VisionTowerConfig`, `MTPConfig`, `HCAConfig`, `BlockSparseGQAConfig`, `MRoPELayout`) and decode in `QWModelDescriptor+Decode.swift`.
   - When adding a new linear projection `(n, k)` shape in `QWEngineDriver` (e.g., `ShortConv` `in_proj`/`out_proj`, head-wise sigmoid gate, per-kind Q/K/V), whitelist it in `QWMTPBatchedMLP.encodeProjection`; implement `QWModelDescriptor` copy helpers via `public internal(set) var` + `var copy = self` rather than duplicating multi-dozen-arg initializers.
   - Keep `QWModelDescriptor.Family` fan-out atomic in one commit: update `Tests/QWEngineTests/Module/QWModuleRegistryTests.swift` (`supportedFamilies.count`), `Tests/QWCoreTests/QWModelFamilyRegistryTests.swift`, `Tests/QWCoreTests/QWModelDescriptorPinningTests.swift`, `Scripts/lint_capability_seams.py`, `Scripts/oracle/emit_pack_identity.py`, and `specs/02-model-families-and-descriptor-v3.md`.
   - For looped transformers, resolve physical layer indices via `executionPlan` in `QWLayerStreamTapRunner+TrunkHosts.swift` and wire inter-loop `finalNorm` across single-token decode, isolated/non-isolated prefill, batch decode, speculative verification, and tap-runner hosts whenever `applyFinalNormBetweenLoops == true`.
   - Add exact HuggingFace `AutoTokenizer.apply_chat_template` `SHA-256` parity assertions in `Tests/QWServerTests/` (covering thinking on/off, tools, and multi-turn tool calls without printing raw Jinja blobs) and re-run `QWChatTemplateGoldenTests` after any `QWChatTemplate` edit.
   - Express custom XML tool/thinking envelopes, reasoning-effort enums, and default thinking polarity structurally via `QWChatTemplate` (`defaultsToThinking` probed with `enable_thinking` undefined/true/false and resolved with `source = "model-template"` in `QWServerConfigurationResolver`, `toolCallEnvelope`, `thinkOpenTag`, `thinkCloseTag`, `usesStandardToolCallHint`, `supportedReasoningEfforts`, `normalizeReasoningEffort`, `handlesReasoningEffortInTemplate`, `prefillsThinkingOpenTag`), register new dialects across `QWToolCallParser.defaultThinkTags`, `/ui` (`chat-presets.js`, `markdown.js`), `QWToolCallEnvelope.knownEnvelopes`, `QWToolCallConstraint+Targets.swift`, and non-special turn markers in `QWEngineLifecycleActor+TokenPrefix`, preserve active tool-envelope special tokens in `ChatStreamCapture` (`hasActiveTools`), validate HyperStream layer kinds via `QWHyperStreamRuntime.validateLayerKinds(plan:)` (never legacy `QWLayerKernelRegistry`), reject non-HyperStream packs declaring QSA/HyperPLE in `DriverStartup`, and run iterative trie traversal in `QWToolCallConstraint.allowedTokens()`, then gate zero model-name leaks:
     ```bash
     python3 Scripts/lint_capability_seams.py
     ```
   - For compressed sparse indexers (`poolShift > 0`, `compress_ratio > 1`), decode token budgets as `group_topk * compress_ratio` (never raw group counts), disable `useCoarse` (`QWCoarseSelectionPipeline` writes compressed group IDs, not raw token indices), and honor per-row `blockCount[t]` / `-1` tail slots + `kPeRingCap` window clamping across prefill, decode, and prefix-cache snapshots.
3. **Preserve QWP1 Packer Adapter Invariants (`Scripts/quantize/`):**
   - Check per-tensor `reader.has(name + "_scale_inv")` rather than global `modules_to_not_convert`, preserve routing/decay/mHC control tensors (`e_score_correction_bias`, `A_log`, `dt_bias`, `hc_*_{base,scale}`) in exact `F32`, keep `--hybrid-hq8-from` on interleaved `36 B` `Block_AQ8_G32` (fail-loud on planar `hq8_off`), sanitize `--source-id`, export single-pass from BF16 (never QWP-to-QWP mixed repacking), de-interleave Direct-Q MLA projections from per-head `[nope, rope]` to planar `[nope; rope]`, guard cold-expert routing permutations with `(geometry.moeRoutingConfig?.nGroup ?? 1) <= 1`, keep `< 32`-row projections (`b_proj`, `g_proj`) as raw `bf16` for load-time `fwht32OrthoInPlace`, and decode OCP `mxfp4` / FP8 through shared helpers in `Scripts/quantize/hq_blocks.py`.
   - Sync stale string `tokenizer_config.json["chat_template"]` entries to canonical `chat_template.jinja` via `sync_chat_template_in_tokenizer_config` (`pack_helpers.py` / `pack.py`) before writing `manifest.json` so HuggingFace `AutoTokenizer` precedence matches `QWModelRuntimeAssets`'s fail-closed check.
   - Keep flat model roots as default (`Scripts/quantize/pack.py` places `config.json` and `ngram.bin` beside `model.qwp`; pass `--legacy-assets` only when legacy `assets/` layout is needed). In Swift tests/loaders always resolve configs via `QWModelRoot(url: dir).configURL`, and in Python helpers check `(root / "config.json").is_file()` before scanning sibling files.
   - Run packer unit tests via `.venv-oracle` `unittest`:
     ```bash
     .venv-oracle/bin/python3 -m unittest discover -s Scripts/quantize -p 'test_*.py'
     ```
4. **Verify 2-Layer PyTorch-to-Metal Oracle (`max_abs_diff < 5e-3` + Argmax Identity):**
   - Register pure-PyTorch shims into `sys.modules` for unavailable CUDA packages (`fla`, `einops`) with `_attn_implementation = "eager"`, pack a 2-layer synthetic checkpoint (`hq8_g32`), reload exact dequantized QWP1 tensors (re-interleaving MLA `q_proj`; keeping FP32 `gate.weight`/`expert_bias`/`A_log`/`dt_bias`), and assert text + `QWVisualSpan` parity via env-gated `XCTest` (`QW_*_ORACLE_DIR`).
5. **Pack, Audit & Qualify End-to-End:**
   - Name quantized packs per `AGENTS.md` Law 35 (`<Model>-QWP_{4,8,3,2,15,1}` or `<Model>-QWP-Mixed[-Fast]`), apply the MoE mixed-quantization KLD law (`HQ8_G32` trunk + `SHVQ4_G64`/`HQ4_G64` experts + `VQ2` PLE before widening experts), and document the exact quant recipe in `README.md`.
   - For dense/looped `QWP_4` packs (`shvq4_g64` vs `aq4_g64` vs `hq4_g32_m5`), select on BF16 KLD and `llmprobe --full --eval --eval-suite code` fidelity/agentic/PLD metrics rather than unspeculated `d=0` throughput alone.
   - For small (`<= 8B`) highest-fidelity `QWP_8` packs, compare `hq8_g32` (FWHT-32 g32, full FP16 activations) vs `hq8a8_g64`/`w8a8_g64` on BF16 teacher metrics **and** live Metal rollouts (`thinking_math`, `code_py`, `tool_call`), keeping tied `embed_tokens`/`lm_head` and vision towers in exact `BF16`.
   - Run `./Scripts/preflight.sh --require-quiet-gpu`, pack + audit (`Scripts/quantize/pack.py` and `Scripts/quantize/audit_release.py`), verify `QWFlashNextMetalTests` across `apple7`/`apple8`/`apple9` via `./Scripts/verify_m_family.sh`, verify greedy SHA-256 parity (`d=0` vs `d=1 --mtp-backend standard --mtp-relaxed-margin 0 --mtp-draft-strategy neural`) across `f16`/`q8`/`q4` KV, and complete `QWServer` `S1–S9` + vision + `16K+` needle + `llmprobe` + paired A/B vs `master`.

## Error Recovery

| Failure | Fix |
| :--- | :--- |
| Synthetic MoE test traps inside `QWGemmMoERouter` (`nExp = 8`) | Set fixture experts `E % 32 == 0` (`32 <= E <= 1024`, `K <= 32`) and `mtpBackend: nil` when `mtpDrafts == 0`. |
| `modeling_*.py` fails importing `fla` or `einops` | Inject pure-PyTorch stub modules into `sys.modules` before dynamic import and force `_attn_implementation = "eager"`. |
| `pytest` command not found inside `.venv-oracle` | Use `.venv-oracle/bin/python3 -m unittest ...` (venv uses stdlib `unittest` only). |
| Stray `.venv-oracle` or `Scripts/spike/out` symlink pollutes git worktree | Run `rm -f .venv-oracle Scripts/spike/out out/vision_decision_oracle` before `git commit` (`Law 2`). |
| Loaded checkpoint diverges at runtime on omitted config field | Inspect `configuration_*.py` `__init__` defaults and add missing default decoding in `QWModelDescriptor+Decode.swift`. |
| Live-pack `XCTest` finds `0` packs after flattening `~/.qwg/models/*` | Resolve configs with `QWModelRoot(url: dir).configURL` (or check root `config.json` before `assets/config.json`) instead of hardcoding `assets/config.json`. |
| `.venv-oracle/bin/python3` fails after Homebrew upgrades `python3` past `3.13` | Invoke a `3.13` binary (e.g. uv-managed `python3.13`) with `PYTHONPATH=.venv-oracle/lib/python3.13/site-packages:Scripts/quantize:Scripts`, or recreate `.venv-oracle` with `3.13`. |
| Synthetic vision test fails shape check (`[32] != [64]`) inside `QWVisionCheckpoint` | `QWVisionCheckpoint(dir:)` silently fell back to `inferConfig` (`headDim = 64`) because `QWModelDescriptor.decode(configJSON:)` threw (e.g. `"num_kv_heads"` instead of `"num_key_value_heads"` or non-power-of-2 text `head_dim`); validate fixture JSON directly with `try QWModelDescriptor.decode(configJSON:)`. |
| New projection shape fails or asserts inside `QWMTPBatchedMLP.encodeProjection` | Whitelist the new projection's `(n, k)` dimensions in `QWMTPBatchedMLP.encodeProjection` alongside its `*+PipelineSpecs.swift` doors. |
| `QWChatTemplate` emits a stray leading newline before the first role marker | Strip initial whitespace before dash-trimming Jinja tags in `QWChatTemplate.normalizePythonJinjaSyntax` and verify `QWChatTemplateGoldenTests` + HF `SHA-256` parity. |
| `./Scripts/ci.sh` fails `QWModuleRegistryTests.testEverySupportedFamilyResolvesToAModule` | Update `supportedFamilies.count` in `Tests/QWEngineTests/Module/QWModuleRegistryTests.swift` to match `specs/02-model-families-and-descriptor-v3.md`. |
| Compressed sparse-attention model corrupts tokens once `seqLen > budget` or `seqLen % compressRatio != 0` | Verify token-vs-group budget decoding (`group_topk * compress_ratio`), `useCoarse = false` when `poolShift > 0`, empty-tile / `-1` tail-slot guards in Metal sparse attention, and composite indexer/watermark restore symmetry in `DriverSessions`. |
| `spec: mtp=0/N` on rotated pack with `.f16`/`.bf16` tied head | Verify `QWMTPDraftEncoder.encodeHead` unrotates a non-mutating copy (`scratch.postNorm` → `scratch.downOut`) whenever `hal.weightBasis.rotatesActivations` is true (never gated on `useSandwichNorm`, and never mutating `nextStepHidden`). |
| `audit_release.py` rejects positional directory argument | Pass `--release <dir>` (and optional `--checkpoint <dir>`) instead of a positional path. |
