# Wave 2 Pillar 2 & Pillar 3 `Law 32` Spike: GQA-Envelope `ZonoCone` & Partial-RoPE `Page-256 GQA-FMSA-2`

## Hypothesis
1. **Pillar 2 (`ZonoCone` `8K..262K` across `MH-LSA`, `QSA`, `HCA`):**
   - Compressing `gPerKV = qHeads / kvHeads` queries (`16` on `Muse-Glimmer-30B`, `6` on `Qwen3.8-27B`) into one GQA envelope `(qMean_g, qSpreadNorm_g)` and scoring 16-token coarse cones `(center_lm4, rms_f16, radius_f16)` prunes `> 85%` of cold blocks before Stage-2 `Polar-LM4` NAX scoring, cutting mid-context (`15.4K..65.5K`) index scan work `3–4×` and shifting the `KV <= 4` decode crossover left from `15.4K` (`6×`) to `~8K–10K` (`4×/3×`).
   - Lowering `QSA` `qsaAutoClusterThresholdTokens` (`262K -> 32K/64K`) and enabling `HCA` `ZonoCone-8` on `rows <= 8` verify (`>= 12,288` slots) eliminates mid-context flat-scan cliffs.
2. **Pillar 3 (`Page-256 GQA-FMSA-2` on Paged `QWKVCache`):**
   - Accumulating key multipoles `(km, sigmaK2)` strictly over `[sliceStart ..< sliceStart + sliceDim]` (`64..<256` RoPE-free content tail on `Qwen3.8-27B`, `0..<128` on `Muse-Glimmer-30B`) while accumulating value multipoles `(vm, dv)` over `0..<headDim`, and blending unselected far-field mass directly against `lsa_decode_sparse_impl` `partials` (`0 B` extra scratch), preserves diffuse/aggregation fidelity at early `8K–10K` sparse gates.

## Promotion Gate (`AGENTS.md` Laws 6–11, 27, 32)
- Quiet GPU (`./Scripts/preflight.sh --require-quiet-gpu`).
- `<= 2` implementation attempts per pillar; auto-drop if failing separation above run-to-run noise.
- `python3 Scripts/audit_agx_codegen.py --nax` confirms `0 B` spill and `<= 32 KiB` constant LUT ceiling.
- `12/12` passkey needles across `8K..64K` and `>= 1.00×` `llmprobe --compare` across `q4`, `q8`, `f16`.
- Run:
  ```bash
  python3 Scripts/spike/mzf_engine_wide_full/run_spike.py \
    --base-bin /path/to/qwegine/.build/release/qwg \
    --cand-bin .build/release/qwg \
    --prompt-file /tmp/needle_20k.txt \
    --pack ~/.qwg/models/Muse-Glimmer-1.5-30B-QAT-QWP_4
  ```

## Status
- Staged prior to quiet-GPU execution (`Qwegn.app` currently active; pending GPU park for paired A/B).
