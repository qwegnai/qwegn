# Track 4 — ES-Tree (`ADR-026`) Experiment Report

- **Branch / Worktree:** `feat/es-tree` in `.worktrees/proposal-es-tree` (base: `master` `5286de5a`)
- **Target Model & Backend:** `Inkling-2-Mini-QWP-Mixed-Fast` with `--mtp-backend dflash2` (`Inkling-2-Mini-DFlash2-QWP_4` sidecar, `kv-mode q4`)
- **Verdict:** **GO — SHIPPED ON BRANCH (`feat/es-tree`)** (`QW_ES_TREE=0` kill-switch, awaiting user confirmation to merge to `master`)

## Architecture Summary

1. **Shared Tree State Commit (`QWInkling2Session.swift`)**: Extracted `encodeCommitVerifyConvTree` and `encodeTreeKVCompact` from `QWInkling2DSpark` into `QWInkling2Session` so `DSpark` and `DFlash-2` share one verified SConv/KV compaction path (`-72` duplicated lines removed).
2. **Conditional CandidateSelector Scoring (`QWDFlashDrafter+Stochastic.swift`)**: Shared `scoreSelectorRow` helper computes BF16 predecessor-conditioned bigram + unary scores (`readConditionalCandidates`) with zero steady-state allocations.
3. **Submodular Utility-per-Byte Builder (`QWMoETreeDraftBuilder.swift`)**: Builds up to `maxNodes = 8` prefix trees greedily maximizing `(1 + sum reachProb) / (draftOverhead + verifyCostBytes(M))` (`treeOverheadMultiplier = 0.98`) and relabels nodes primary-spine-first (`0...L` contiguous on spine hits -> zero KV compaction cost unless a side branch rescues the round).

## Paired Interleaved A/B Results (`Scripts/paired_perf.py`, quiet GPU, `5` samples + `1` warmup)

| Run | Prompt | Baseline `decode_tps` | Candidate `decode_tps` | Ratio | MAD | Signal / MAD | Parity (`SHA-256`) |
|---|---|---:|---:|---:|---:|---:|---|
| Attempt 1 (`margin=1.015`, `max=8`) | `novel_reason_2k.txt` | `106.91` | `120.36` | `1.1267x` (`+12.67%`) | `0.0018` | `70x` | `5/5` bit-exact |
| Attempt 1 (`margin=1.015`, `max=8`) | `code_edit_16k.txt` | `61.30` | `62.64` | `1.0153x` (`+1.53%`) | `0.0052` | `2.9x` | `0/5` (`B`-batch FP16 tie) |
| Attempt 2 (`margin=0.98`, `max=8`) | `novel_reason_2k.txt` | `107.11` | `120.13` | `1.1225x` (`+12.25%`) | `0.0035` | `35x` | `5/5` bit-exact |
| Attempt 2 (`margin=0.98`, `max=8`) | `code_edit_16k.txt` | `62.17` | `65.28` | `1.0526x` (`+5.26%`) | `0.0023` | `23x` | `0/5` (`B`-batch FP16 tie) |

### Edge-Linear vs ES-Tree Ablation (`256` tokens, `--no-profile`)

- `novel_reason_2k.txt`: `BASE` `103.49 tok/s` (`73` rounds, `3.49 tok/rnd`) -> `EDGE_LIN` `119.10 tok/s` (`62` rounds, `4.11 tok/rnd`) -> `ES_TREE (1.00)` `120.99 tok/s` (`59` rounds, `tree=5, rescue=3`, `4.32 tok/rnd`).
- `code_edit_16k.txt`: `BASE` `61.48 tok/s` (`122` rounds, `2.09 tok/rnd`) -> `EDGE_LIN` `57.79 tok/s` (`133` rounds, `1.92 tok/rnd`) -> `ES_TREE (0.97..1.00)` `64.28–64.78 tok/s` (`106` rounds, `tree=13, rescue=6`, `2.41 tok/rnd`).
- `QW_ES_TREE=0` baseline verification: `100%` SHA-256 match vs `/tmp/qwg-master-base/qwg` on `code_edit_4k.txt` (`eef1a82e297b2de2`) and `code_edit_16k.txt` (`4acbee63c924a21b`).
- `16K` 3-Needle Passkey (`ALPHA=749201, BETA=385912, GAMMA=904628`): `3/3` exact (`rescue=2`, `rounds=31`, `mean 4.10 tok/rnd`, `89.65 tok/s`, `steady-state allocs: 0`).

## Gates & `llmprobe --full` Verification

- `make lint`: PASS (`0` violations across style, skills, geometry, package DAG, capability seams, dead code, Metal constant LUTs, metallib target across M1–M6, and metal dispatches).
- `swift test --filter "QWMoETreeDraftBuilderTests|QWMoECostDraftPolicyTests"`: `12/12` PASS (`4/4` new builder tests + `8/8` policy tests).
- `./Scripts/verify_m_family.sh`: PASS (M1–M6 metallibs + Apple8 simulated `MTL_DEBUG_LAYER=1` + Apple7 + Apple9).
- `./Scripts/ci.sh`: PASS (build, lint, parallel host tests `68/68`, serial Metal/GPU tests, CLI smoke, release builds, and `check_swifterror_abi.py` across `qwg-bench-kernels`, `qwg`, `qwg-menu`).
- `llmprobe --full --reasoning off` (`out/llmprobe/es_tree_inkling2_mini_full.json` vs `v0.49.0_inkling2_mini_dflash2.json`):
  - Conformance: `291/291 (100%)` vs `211/211 (100%)`
  - Capability: `97.3%` vs `97.2%`
  - Decode (`bench.decodeTokPerSec`): `97.3 tok/s` median (`90.4..98.2`) vs `90.2 tok/s` median (`+7.9%`)
  - Speculative Novel / Predictable: `62.3 / 187.4 tok/s` (`ratio 3.01`) vs `56.2 / 154.9 tok/s` (`ratio 2.76`, `+10.9%` novel)
