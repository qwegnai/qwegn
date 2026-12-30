# Wave 4.2 `Law 32` Spike — `GQA > 8` Dense & Sparse Paged NAX Prefill

## Hypothesis

On `Muse-Glimmer-1.5-30B-QAT-QWP_4` (`32 Q / 2 KV`, `GQA = 16`, `headDim = 128`),
`QWAttnPagedPrefill.gqaSplitPlan` splits each KV head across `splits = 4` threadgroups
(`tgWidth = 256`, `4` Q heads per TG) along `tg.y` (`width = numTiles * kvHeads`,
`height = splits`). Metal's grid scheduler sweeps `tg.x` before `tg.y`, separating
sibling splits that read the exact same KV pages in L2/SLC across all `39` SWA layers
and `13` global sparse layers.

## Bounded Attempts (`AGENTS.md` Law 32: `<= 2` attempts)

1. **Attempt 1 (Co-scheduled linearized `tg.x`, `0` extra GPRs / `0 B` extra SRAM):**
   When `useNAX && plan.splits > 1`, dispatch `MTLSize(width: numTiles * kvHeads * plan.splits, height: 1, depth: 1)`
   encoding `plan.splits` in bits `24..31` of `slidingWindow` (`qwattn_paged_nax.metal`)
   and `listStride` (`qwattn_paged_sparse.metal` and `qw_attn_sparse_prefill_i8.metalh`)
   so sibling head splits of `(tile0, kvh)` execute back-to-back on warm L2/SLC KV lines.
   M1–M4 `qwattn_paged_mma.metal` remains untouched.
2. **Attempt 2 (Only if Attempt 1 gains `< 2%` above noise):**
   Intra-TG 2-pass Q-head loop reusing `kvblk`/`vblk` in TG SRAM, gated on
   `python3 Scripts/audit_agx_codegen.py --nax` reporting `0 B` added stack spill.

## Promotion Gate

Promote into `Sources/` only if `run_spike.py` passes on a quiet GPU:
- `100%` greedy SHA-256 parity across `4K` and `20.5K` prompts and `q4`/`q8`/`f16`.
- Noise-separated speedup via `Scripts/paired_perf.py --strict` (`>= 4` alternating pairs).
- `>= 1.00x` non-regression on `Qwen3.8-27B` (`GQA-6`) and `qwg-bench-kernels` (`GQA-8`).
- Record either the promoted win or negative finding in
  `.agents/skills/qwegine-quant-and-kernels/references/apple10-roofline-findings.md`.

## Measured Outcome (`Law 32` Ruling: Rejected / Rolled Back)

- **Attempt 1 (`paired_perf.py --strict`, 6 alternating pairs, `strict_sha=EXACT`):**
  - `Muse-Glimmer-1.5-30B-QAT-QWP_4`: `4K q4` `+0.51%` (`MAD 0.1183`), `20K q4` `+0.47%` (`MAD 0.0217`), `4K f16` **`-1.82%`** (`MAD 0.0151`).
  - `Qwen3.8-27B-QWP_4` (`GQA=6`): `4K q4` **`-1.12%`** (`MAD 0.0160`).
  - `audit_agx_codegen.py --nax`: `sparse_pair` spill `96 B -> 80 B`, but `pair` / `pair_q4` ticked `48 B -> 64 B` at `126r / 128` GPRs.
- **Attempt 2:** Disqualified at `126r / 128` GPRs (cannot satisfy `0 B` added spill). Rolled back per Laws 9 & 32 and recorded in `apple10-roofline-findings.md`.
