# 02 — Zero-Overload Model Families & `geometryDigestV3`

> Normative specification for `QWModelDescriptor`, `QWModelRole`, `QWModelFamilyRegistry`, config-sourced geometry, and digest versioning (`Sources/Foundation/QWCore/`).

## 1. Zero-Overload 27-Family Contract
Every HuggingFace `model_type` maps 1:1 through `QWModelFamilyRegistry` to an explicit `QWModelDescriptor.Family` case; no family case may be overloaded onto another architecture's traits or kernels. Unknown `model_type` strings throw `QWModelDescriptorError.unsupportedModelType`.

| `QWModelDescriptor.Family` | `model_type` keys in `builtinSpecs` | Role / Key Architectural Traits |
| :--- | :--- | :--- |
| `.qwen38Dense` | `qwen3_5`, `qwen3_5_text` | `defaultAttnOutputGate: true`, `+1` RMSNorm, Qwen chat template IDs |
| `.qwen38MoE` | `qwen3_5_moe`, `qwen3_5_moe_text` | Sparse MoE + attention output gate, `+1` RMSNorm |
| `.qwen38FlashNext` | `qwen4_exp`, `qwen4_exp_text` | Hybrid QSA + GDN + HyperPLE (`maxSpeculativeDrafts: 3`, sigmoid expert gate) |
| `.qwen4Dense` | `qwen4`, `qwen4_text` | Hybrid GDN (`output_gate_type`) + QSA (`16h×256d` default, optional disable) + HC + dense SwiGLU (`+1` RMSNorm) |
| `.qwen4MoE` | `qwen4_moe`, `qwen4_moe_text` | Hybrid GDN (`output_gate_type`) + QSA (`4h×128/256d`) + HC + softmax MoE + optional HyperPLE (`+1` RMSNorm) |
| `.senseNovaLoop` | `sensenova_loop`, `sensenova_loop_text` | Looped middle blocks (`LoopSettings`) + `MHCConfig` Sinkhorn mixing |
| `.glm5Next` | `glm5_next`, `glm5_next_text` | Hybrid NoPE MLA (`HCAConfig`/`HybridMLAConfig`) + KDA, standard RMSNorm, sigmoid gate |
| `.ernie55MoE` | `ernie5_5_moe`, `ernie5_5_moe_text` | Latent-MoE + HCA/MLA-DSA hybrid, standard RMSNorm, sigmoid gate |
| `.maxwellMoE` | `maxwell_moe` | Block-sparse GQA (MBSA) + mHC + sigmoid MoE w/ F32 bias + dedicated mHC-MTP |
| `.qwen3Dense` | `qwen3` | Standard HF/MLX dense Qwen3 (`defaultAttnOutputGate: false`) |
| `.qwen3MoE` | `qwen3_moe` | Standard HF/MLX sparse MoE (`defaultAttnOutputGate: false`) |
| `.qwen2Dense` | `qwen2` | Standard dense Qwen2 (`defaultAttnOutputGate: false`) |
| `.llamaDense` | `llama` | Standard dense Llama (`defaultAttnOutputGate: false`) |
| `.mistralDense` | `mistral` | Registered descriptor (`isOfficialSupported: false`; trait-decoded `slidingWindow` routed through `QWAttnDecodeApply` general decode) |
| `.inkling2Loop` | `inkling2_loop`, `inkling2_loop_text` | Looped hybrid GDN + full attention (`mhc` mixing) |
| `.bailingMoeV3` | `bailing_moe_v3`, `bailing_moe_v3_text`, `bailing_moe_v3_vl` | Sparse MoE + hybrid gate (`bailing_moe_v3`) |
| `.lfm2` | `lfm2`, `lfm2_text`, `lfm2_vl` | Causal GQA + ShortConv-3 (`conv` + `full_attention`), optional `SigLIP2` vision & verbalizer decision config (`d1-3B`) |
| `.lfm3` | `lfm3`, `lfm3_text`, `lfm3_vl` | Sandwich RMSNorm + ShortConv-7 + SWA-256 + `full_attention` + nested `PerKindRoPEConfig` + optional `LFM3-VL` vision & packed-set decision config (`d1-2B`) |
| `.lfm2Encoder` | `d1_omni`, `lfm2_encoder` | Bidirectional ShortConv (`isCentered: true`) + full encoder attention + `.optionMarkers` / multi-chain `.markerScorer` (`d1-omni-600M`, `.aimodel` CoreAI) |
| `.modernBert` | `modernbert`, `bert`, `roberta`, `deberta`, `deberta-v2`, `xlm-roberta` | Bidirectional `LayerNorm` encoder (`global`/`local` RoPE) + `.pooledClassifier` / `.markerScorer` (`SequenceClassification` & cross-encoder rerankers) |
| `.gigachat4` | `gigachat4` | Hybrid GDN (`GDNGatingConfig` sigmoid `*2.0`) + decoupled-RoPE MLA-DSA (`alphaQ`/`alphaKV` + YaRN `softmaxScale`), `GatedNormConfig` rank-16 `pre_post` sandwich norms, sigmoid bias-corrected MoE, `finalLogitSoftcapping = 30.0`, heterogeneous dense NextN MTP |
| `.nanbeige` | `nanbeige` | Looped dense GQA (`num_loops`, `loop_loss_weights`) with unrotated inter-loop `finalNorm` (`skip_loop_final_norm = false`), decoupled `qProjOut`, standard SiLU MLP + RMSNorm, `auto_map` opt-in (`allowsAutoMap: true`) |
| `.ministral3` | `ministral3`, `mistral3` | Dense GQA (`34L`, `4096H`, `32Q/8KV`, `head_dim=128`, `rope_theta=1e6`, YaRN `factor=16`, `orig_max_pos=16384`) + `QueryPosScalingConfig` (`llama_4_scaling`: `1 + beta * log(1 + floor(pos / origMaxPos))` on Q only) + companion `decision.json` (`QWDecisionCompanionConfig`, `.decisionEncoder` role, `effectiveDecisionContextLength = 131072`, `.jsonEnvelope` / `.packedSharedStateIsolated`) |
| `.mistralLarge5` | `mistral_large5` | 3-stream Wide Residual (fused `mix[16]` + dual-read RMSNorm) + chunkwise WY GDP (`num_householder=3`, Mamba2 gated norm) + 4-SG NAX NoPE Sparse MQA + `QT=4` DSA (`topk=2048`) + clamped-ReLU² Latent Shortcut MoE (`E=512, K=10`, direct-reg `MXFP4_G32`) + 3-token MTP + Pixtral ViT (`QWP_4` & `QWP-Mixed` packs) |
| `.museGlimmer` | `muse_glimmer`, `muse_glimmer_text` | Dense 52L (`H=6656`, `I=19968`, `32Q/2KV` GQA-16, `head_dim=128`), 3:1 SWA-2048 RoPE + global NoPE, unit embed norm, 4× `+1` sandwich RMSNorm (`post_norm_eps=1e-8`), standard final RMSNorm, scaleless QK-norm × `3.87`, packed head-wise sigmoid gate, `output_multiplier` + softcap `20.0`, ViT-G/14 (`use_ij_pos_encoding=true`), DFlash-2 `b=16` (`tap_layer_offset: +1`, `Tile16_W4A8_G256`) |
| `.deepseekV41` | `deepseek_v41`, `deepseek_v41_text` | 40L MoE (`H=5120`, `V=129280`, `64Q/1KV`, `head_dim=512`, `q_lora_rank=1280`, `o_groups=8`, `o_lora_rank=1024`, `1M` YaRN `factor=16`): shared-KV HCA (`kv_source_layer_ids=[2,8,14,20]`, `2:1`/`1:1` compression, 2-level learned sparse indexer `candidate_source_layer_id=20`, SWA-128 + `topK=512`), 4-stream shifted-`pre_mix` Sinkhorn-20 mHC, `sqrtsoftplus` MoE (`E=384, K=6+1`, `bias_vl`, asymmetric `swiglu_limit=10.0`), 2-layer NVMe-streamed Engram (`layers=[1,14]`, `99,092` compressed vocab), built-in 3L MoE `DSpark` MTP (`block_size=5`, pre-layer taps `[37,38,39]`, Markov + `DSparkConfidenceHead`), 32L ViT (`1024D`, `patch=14`, `3×3` unfold + 2L GELU Aligner + learned delimiters), spaced DSML chat/tool template |
| `.hyV4Flash` | `hy_v4_flash`, `hy_v4_flash_text` | 42L (`H=3072`, `V=120832`, 1M ctx): 4-stream Sinkhorn-free `iHC` (`hc_magnitude=2.0`, `hc_head`), heterogeneous Gated MLA (`12L` DSA `32h/θ=1e7/kpool=4/topK=2048` w/ FP32 gated-softmax `KeyCompressor` + `30L` SWA-512 `64h/θ=1e4`), L0 dense (`13824`) + L1..41 LatentMoE (`E=512, K=16, L=1536, I=1536`, post-sigmoid bias, `swiglu_limit=10.0`, `combine_output_norm`), 4L NVMe-streamed Engram (`[1,11,21,31]`, `head_dim=96`, `_fp8_round_trip`, biased projections, `unified_per_hc_scales`), built-in 5L `DFly2.1` (`fuse012`, `KV Share` + `Index Share`, `logit_correction`, `confidence_head`), 27L SigLIP2 ViT + `vit.perceive` |

## 2. Explicit Execution Roles (`QWModelRole`)
`QWModelDescriptor.role` (`typealias Role = QWModelRole`) separates execution semantics:
- `.causalLM`: text-only autoregressive decoder.
- `.multimodalConditionalLM`: vision-language model declaring `.vision` capability and verified `QWVisionConfig`.
- `.speculativeDrafter`: dedicated draft model (e.g., `DSpine` / `DFlash 2`); verified against target compatibility before attachment and rejected if invoked standalone as `--model` without target verifier context.
- `.decisionEncoder`: encoder or option-marker checkpoint emitting logits/probabilities (`output_tokens == 0`, e.g., `d1-omni`, `ModernBERT`, `DeBERTa`), exempt from autoregressive `eos_token_id` requirements when omitted by checkpoint config.

## 3. Config-Sourced Geometry & Linter Gate
- Geometry, layer cadence, RoPE/YaRN parameters, MoE/Latent/HCA/MLA fields, and `QWVisionConfig` come strictly from the model's `assets/config.json` (and companion pack files under `~/.qwg/models`), never hardcoded or synthesized when absent (`Scripts/lint_geometry_defaults.py` enforces zero hidden geometry fallbacks across `Sources/`).
- `QWModelDescriptor.verifyInternalConsistency()` re-derives `qProjOut`, `rotaryDims`, MRoPE sums, `gdnQKVChannels`, `gdnZChannels`, full-attention cadence, and PLE linear-layer IDs prior to runtime plan construction.
- `QWModelDescriptor.decode` uses unified trait-based decoding via `QWModelFamilyRegistry.shared` (`QWStandardConfigDecoder`), propagating `slidingWindow` (served via `QWAttnDecodeApply` general decode without fast-path shared-prefix assumptions), `tieWordEmbeddings`, and `normGammaShift`.
- All generative families resolve through `QWModuleRegistry` onto `DenseModule` / `QWEngineDriver` (routing `hcCount > 1` to `QWHyperStreamRuntime` — supporting both MoE and dense SwiGLU FFNs via `FNGPUFFN`, QSA or non-QSA full-attention via `QW_FC_QSA_DISABLED`, and upstream `num_mtp_layers` / `mtp.num_hidden_layers` / `mtp_layer_types` decoding — and `.recurrentLoop` to `QWInkling2Runtime`, with `DriverWeightKernels.resolveHeadSpec` and `QWWeightAllocationPlan` supporting tied embeddings and `.nativeAffine` heads/MTP). `DriverStartup.ensureDriverServes` rejects `.speculativeDrafter` and `.decisionEncoder`; encoder and `ShortConv` decision packs (`.lfm2Encoder`, `.modernBert`, `ShortConv`-only `.lfm2`/`.lfm3`) execute on `QWDecisionPackEngine`.

## 4. `geometryDigestV2` vs `geometryDigestV3`
- **`geometryDigestV2` (`qwg-geo-v2:...`)**: Preserved **byte-identical** for on-disk `.qwp` pack headers and `.qlsa` sidecar trailers so existing packs validate without re-packing. Companion `decision.json` loading (`QWModelDescriptor.decode(configURL:)` / `applyingDecisionCompanion(in:)`) preserves `config.json` `maxPositionEmbeddings` (`262144`) for V2 pack identity while exposing `effectiveDecisionContextLength` (`131072`) for runtime admission and framing.
- **`geometryDigestV3` (`qwg-geo-v3:...`)**: Extends `V2` with `family`, `role`, `env_type`, `kda`, `mla`, `loop` (plus `,fn=1` when `applyFinalNormBetweenLoops` is true), `mhc`, native YaRN (`yarn=<factor>,<originalMaxPositionEmbeddings>` when `yarnRopeConfig != nil`), Q-only query position scaling (`qscale=<beta>,<originalMaxPositionEmbeddings>` when `queryPosScaling != nil`), block-sparse GQA (`bsa=<blockSize>,<prefixBlocks>,<localBlocks>,<remoteBlocks>` when `blockSparseGQAConfig != nil`), vision geometry (`vis=...` when `.vision` capability is present), ShortConv (`sconv=<kernel>,<bias>,<centered>`), sandwich/layer normalization (`swnorm=<bool>,<kind>`), decision topology (`topo=...`), and decision head (`dhead=...`). Used for `QWEnginePlan`, compiled layer caches, and newly generated artifacts to eliminate cross-family/cross-role digest collisions while preserving existing model digests bit-identically when new fields are absent.
