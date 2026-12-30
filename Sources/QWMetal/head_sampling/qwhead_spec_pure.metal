// qwhead_spec_pure.metal — GPU pure-temperature untruncated LC verifier & loop rep-mask builder.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "include/qw_fastmath_safe.metalh"
#include "include/qw_spec_common.metalh"
using namespace metal;

static inline void qw_spec_emit_loop_tok(device uint* dst, thread uint& cnt, uint tok, uint vocab) {
    if (tok >= vocab || cnt >= QW_SPEC_MAX_REP) return;
    for (uint j = 0u; j < cnt; ++j) {
        if (dst[j] == tok) return;
    }
    dst[cnt++] = tok;
}

// Mirrors QWSampler.loopRepetitionTokens(in:) over a <= 256-token sliding window.
static inline uint qw_spec_detect_loop_tokens(threadgroup const uint* win, uint m, uint vocab, device uint* dst) {
    if (m < 4u) return 0u;
    uint cnt = 0u;
    const uint maxPeriod = min(96u, m >> 1u);
    for (uint period = 1u; period <= maxPeriod; ++period) {
        const uint repeats = (period == 1u) ? 4u : ((period == 2u) ? 3u : 2u);
        const uint span = period * repeats;
        if (m < span) continue;
        const uint start = m - span;
        bool matches = true;
        for (uint o = 0u; o < span - period; ++o) {
            if (win[start + o] != win[start + period + o]) { matches = false; break; }
        }
        if (matches) qw_spec_emit_loop_tok(dst, cnt, win[m - period], vocab);
    }
    const uint tailStart = (m > 16u) ? (m - 16u) : 0u;
    for (uint i = tailStart; i < m; ++i) {
        const uint cand = win[i];
        bool seen = false;
        for (uint j = 0u; j < cnt; ++j) {
            if (dst[j] == cand) { seen = true; break; }
        }
        if (seen) continue;
        uint occ = 0u;
        for (uint j = i; j < m; ++j) {
            if (win[j] == cand) {
                if (++occ >= 6u) { qw_spec_emit_loop_tok(dst, cnt, cand, vocab); break; }
            }
        }
    }
    if (m >= 24u) {
        const uint tailGram = m - 8u;
        uint priorMatches = 0u;
        for (uint pos = 0u; pos < tailGram; ++pos) {
            bool same = true;
            for (uint o = 0u; o < 8u; ++o) {
                if (win[pos + o] != win[tailGram + o]) { same = false; break; }
            }
            if (same) ++priorMatches;
        }
        if (priorMatches >= 2u) {
            for (uint pos = 0u; pos < tailGram; ++pos) {
                bool same = true;
                for (uint o = 0u; o < 8u; ++o) {
                    if (win[pos + o] != win[tailGram + o]) { same = false; break; }
                }
                if (same) qw_spec_emit_loop_tok(dst, cnt, win[pos + 8u], vocab);
            }
        }
    }
    return cnt;
}

static inline uint qw_spec_assemble_window(
        threadgroup const uint* baseBuf,
        uint safeBase,
        device const int* draftTokens,
        uint dOff,
        uint draftLen,
        threadgroup uint* win) {
    const uint total = safeBase + draftLen;
    const uint drop = (total > QW_SPEC_MAX_REP) ? (total - QW_SPEC_MAX_REP) : 0u;
    uint outIdx = 0u;
    for (uint i = drop; i < safeBase; ++i) {
        win[outIdx++] = baseBuf[i];
    }
    const uint dStart = (drop > safeBase) ? (drop - safeBase) : 0u;
    for (uint k = dStart; k < draftLen; ++k) {
        const int raw = draftTokens[dOff + k];
        win[outIdx++] = (raw >= 0) ? uint(raw) : 0xFFFFFFFFu;
    }
    return outIdx;
}

// Builds loop-targeted per-row repetition masks matching QWSampler.loopRepetitionTokens.
// Grid: (1, 1, 1), Threads: (32, 1, 1).
kernel void qwg_spec_build_loop_rep_rows(
        device uint*       repTokens   [[buffer(0)]],
        device uint*       repCounts   [[buffer(1)]],
        device const int*  draftTokens [[buffer(2)]],
        constant uint&     baseCount   [[buffer(3)]],
        constant uint&     draftCount  [[buffer(4)]],
        constant uint&     vocab       [[buffer(5)]],
        constant uint&     slotBase    [[buffer(6)]],
        constant uint&     draftOffset [[buffer(7)]],
        constant uint&     srcSlot     [[buffer(8)]],
        uint lane [[thread_index_in_threadgroup]]) {
    const uint safeBase = min(baseCount, QW_SPEC_MAX_REP);
    const bool singleSlot = (draftOffset & 0x80000000u) != 0u;
    const uint dOff = draftOffset & 0x7FFFFFFFu;
    threadgroup uint baseBuf[QW_SPEC_MAX_REP];
    threadgroup uint win[QW_SPEC_MAX_REP];
    device const uint* srcBase = repTokens + (size_t)srcSlot * QW_SPEC_MAX_REP;
    for (uint i = lane; i < safeBase; i += 32u) {
        baseBuf[i] = srcBase[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane != 0u) return;
    if (singleSlot) {
        const uint m = qw_spec_assemble_window(baseBuf, safeBase, draftTokens, dOff, draftCount, win);
        device uint* dst = repTokens + (size_t)slotBase * QW_SPEC_MAX_REP;
        repCounts[slotBase] = qw_spec_detect_loop_tokens(win, m, vocab, dst);
        return;
    }
    for (uint row = 0u; row <= draftCount; ++row) {
        const uint m = qw_spec_assemble_window(baseBuf, safeBase, draftTokens, dOff, row, win);
        device uint* dst = repTokens + (size_t)(slotBase + row) * QW_SPEC_MAX_REP;
        repCounts[slotBase + row] = qw_spec_detect_loop_tokens(win, m, vocab, dst);
    }
}

// Stage 3A: Pure-temperature exact accept walk -> identifies rejection/bonus row rStar.
// verifyMeta[0]: 0=fallback, 1=done, 2=nonfinite, 3=needsSample; [1]=rStar; [2]=isRes; [3]=dSlot.
kernel void qwg_spec_verify_lc_pure_accept(
        device const float*        logits         [[buffer(0)]],
        device const uint*         repTokens      [[buffer(1)]],
        device const uint*         repCounts      [[buffer(2)]],
        device const QWSpecHeader* targetHeaders  [[buffer(3)]],
        device const QWSpecHeader* draftHeaders   [[buffer(4)]],
        device const uint*         draftIds       [[buffer(5)]],
        device const float*        draftProbs     [[buffer(6)]],
        device int*                resolvedTokens [[buffer(7)]],
        device uint*               verifyMeta     [[buffer(8)]],
        constant uint&             draftCount     [[buffer(9)]],
        constant uint&             targetVocab    [[buffer(10)]],
        constant float&            temperature    [[buffer(11)]],
        constant float&            repPenalty     [[buffer(12)]],
        constant uint&             hasRepMask     [[buffer(13)]],
        constant uint&             seedHi         [[buffer(14)]],
        constant uint&             seedLo         [[buffer(15)]],
        constant uint&             philoxBaseLo   [[buffer(16)]],
        constant uint&             philoxBaseHi   [[buffer(17)]],
        constant uint&             draftSlotBase  [[buffer(18)]],
        uint lane [[thread_index_in_threadgroup]]) {
    if (lane != 0u) return;
    const uint totalRows = draftCount + 1u;
    for (uint r = 0u; r < totalRows; ++r) {
        if (targetHeaders[r].finite == 0u) {
            verifyMeta[0] = 2u; verifyMeta[1] = 0u; verifyMeta[2] = 0u; verifyMeta[3] = 0u;
            return;
        }
    }
    for (uint r = 0u; r < draftCount; ++r) {
        if (draftHeaders[draftSlotBase + r].finite == 0u) {
            verifyMeta[0] = 2u; verifyMeta[1] = 0u; verifyMeta[2] = 0u; verifyMeta[3] = 0u;
            return;
        }
    }

    const float invT = 1.0f / temperature;
    for (uint row = 0u; row < draftCount; ++row) {
        const uint dSlot = draftSlotBase + row;
        const QWSpecHeader dh = draftHeaders[dSlot];
        const QWSpecHeader th = targetHeaders[row];
        if (dh.token < 0) {
            verifyMeta[0] = 0u; verifyMeta[1] = 0u; verifyMeta[2] = 0u; verifyMeta[3] = 0u;
            return;
        }
        const uint dTok = uint(dh.token);
        float pD = 0.0f;
        if (dTok < targetVocab) {
            float z = logits[(size_t)row * targetVocab + dTok];
            if (hasRepMask != 0u && repPenalty != 1.0f) {
                const uint repCount = min(repCounts[row], QW_SPEC_MAX_REP);
                device const uint* rRow = repTokens + (size_t)row * QW_SPEC_MAX_REP;
                for (uint j = 0u; j < repCount; ++j) {
                    if (rRow[j] == dTok) {
                        z = (z < 0.0f) ? (z * repPenalty) : (z / repPenalty);
                        break;
                    }
                }
            }
            pD = qw_safe_exp((z - th.maxLogit) * invT) / th.totalSum;
        }
        float qD = 0.0f;
        const bool isSparseDraft = (dh.mode == 0u && dh.count > 0u && dh.count <= QW_SPEC_MAX_CAND);
        if (isSparseDraft) {
            device const uint* dIds = draftIds + (size_t)dSlot * QW_SPEC_MAX_CAND;
            device const float* dProbs = draftProbs + (size_t)dSlot * QW_SPEC_MAX_CAND;
            qD = qw_lookup_sorted_prob(dIds, dProbs, dh.count, dTok);
        } else if (dh.mode == 1u && dh.overflow == 0u) {
            qD = qw_safe_exp(dh.gumbelLogProb);
        } else {
            verifyMeta[0] = 0u; verifyMeta[1] = 0u; verifyMeta[2] = 0u; verifyMeta[3] = 0u;
            return;
        }
        const float uAcc = qw_philox_u24_offset(philoxBaseLo, philoxBaseHi, ulong(2u * row), seedHi, seedLo);
        const bool accepted = (pD > 0.0f) && (qD <= 0.0f || pD >= qD || uAcc < (pD / qD));
        if (accepted) {
            resolvedTokens[row] = int(dTok);
            continue;
        }
        if (!isSparseDraft) {
            verifyMeta[0] = 0u; verifyMeta[1] = 0u; verifyMeta[2] = 0u; verifyMeta[3] = 0u;
            return;
        }
        verifyMeta[0] = 3u;
        verifyMeta[1] = row;
        verifyMeta[2] = 1u;
        verifyMeta[3] = dSlot;
        return;
    }
    verifyMeta[0] = 3u;
    verifyMeta[1] = draftCount;
    verifyMeta[2] = 0u;
    verifyMeta[3] = 0u;
}

// Stage 3B: 256-TG contiguous ascending-slice mass reduction for row rStar.
kernel void qwg_spec_verify_lc_pure_mass(
        device const float*        logits        [[buffer(0)]],
        device const uint*         repTokens     [[buffer(1)]],
        device const uint*         repCounts     [[buffer(2)]],
        device const QWSpecHeader* targetHeaders [[buffer(3)]],
        device const QWSpecHeader* draftHeaders  [[buffer(4)]],
        device const uint*         draftIds      [[buffer(5)]],
        device const float*        draftProbs    [[buffer(6)]],
        device const uint*         verifyMeta    [[buffer(7)]],
        device float*              partMass      [[buffer(8)]],
        constant uint&             vocab         [[buffer(9)]],
        constant float&            invT          [[buffer(10)]],
        constant float&            repPenalty    [[buffer(11)]],
        constant uint&             hasRepMask    [[buffer(12)]],
        uint3 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    if (verifyMeta[0] != 3u) return;
    const uint rStar = verifyMeta[1];
    const bool isRes = (verifyMeta[2] != 0u);
    const uint dSlot = verifyMeta[3];
    const QWSpecHeader th = targetHeaders[rStar];

    const uint repCount = (hasRepMask != 0u) ? min(repCounts[rStar], QW_SPEC_MAX_REP) : 0u;
    threadgroup uint sRep[QW_SPEC_MAX_REP];
    threadgroup atomic_uint sBloom[QW_SPEC_BLOOM_WORDS];
    qw_spec_init_rep_mask(repTokens, rStar, repCount, tid, sRep, sBloom);

    threadgroup uint sDId[QW_SPEC_MAX_CAND];
    threadgroup float sDProb[QW_SPEC_MAX_CAND];
    uint dCount = 0u;
    if (isRes) {
        dCount = min(draftHeaders[dSlot].count, QW_SPEC_MAX_CAND);
        device const uint* dIds = draftIds + (size_t)dSlot * QW_SPEC_MAX_CAND;
        device const float* dProbs = draftProbs + (size_t)dSlot * QW_SPEC_MAX_CAND;
        for (uint i = tid; i < dCount; i += 256u) {
            sDId[i] = dIds[i];
            sDProb[i] = dProbs[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint chunk = (vocab + 255u) >> 8u;
    const uint vStart = min(vocab, tg.x * chunk);
    const uint vEnd = min(vocab, vStart + chunk);
    device const float* rowLogits = logits + (size_t)rStar * vocab;
    const float invSum = 1.0f / th.totalSum;

    float localMass = 0.0f;
    for (uint v = vStart + tid; v < vEnd; v += 256u) {
        const float z = qw_spec_apply_rep(rowLogits[v], v, repCount, repPenalty, sRep, sBloom);
        const float pv = qw_safe_exp((z - th.maxLogit) * invT) * invSum;
        const float wv = isRes ? max(0.0f, pv - qw_lookup_tg_prob(sDId, sDProb, dCount, v)) : pv;
        localMass += wv;
    }

    const uint sg = tid >> 5u, lane = tid & 31u;
    threadgroup float sSum[8];
    const float sgSum = simd_sum(localMass);
    if (lane == 0u) sSum[sg] = sgSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint q = 0u; q < 8u; ++q) tot += sSum[q];
        partMass[tg.x] = tot;
    }
}

// Stage 3C: 1-TG ascending bucket CDF walk matching QWSamplingDistribution.sample draw-for-draw.
kernel void qwg_spec_verify_lc_pure_sample(
        device const float*        logits         [[buffer(0)]],
        device const uint*         repTokens      [[buffer(1)]],
        device const uint*         repCounts      [[buffer(2)]],
        device const QWSpecHeader* targetHeaders  [[buffer(3)]],
        device const QWSpecHeader* draftHeaders   [[buffer(4)]],
        device const uint*         draftIds       [[buffer(5)]],
        device const float*        draftProbs     [[buffer(6)]],
        device const float*        partMass       [[buffer(7)]],
        device int*                resolvedTokens [[buffer(8)]],
        device uint*               verifyMeta     [[buffer(9)]],
        constant uint&             draftCount     [[buffer(10)]],
        constant uint&             vocab          [[buffer(11)]],
        constant float&            invT           [[buffer(12)]],
        constant float&            repPenalty     [[buffer(13)]],
        constant uint&             hasRepMask     [[buffer(14)]],
        constant uint&             seedHi         [[buffer(15)]],
        constant uint&             seedLo         [[buffer(16)]],
        constant uint&             philoxBaseLo   [[buffer(17)]],
        constant uint&             philoxBaseHi   [[buffer(18)]],
        uint tid [[thread_index_in_threadgroup]]) {
    if (verifyMeta[0] != 3u) return;
    const uint rStar = verifyMeta[1];
    const bool isRes = (verifyMeta[2] != 0u);
    const uint dSlot = verifyMeta[3];
    const QWSpecHeader th = targetHeaders[rStar];

    const uint repCount = (hasRepMask != 0u) ? min(repCounts[rStar], QW_SPEC_MAX_REP) : 0u;
    threadgroup uint sRep[QW_SPEC_MAX_REP];
    threadgroup atomic_uint sBloom[QW_SPEC_BLOOM_WORDS];
    qw_spec_init_rep_mask(repTokens, rStar, repCount, tid, sRep, sBloom);

    threadgroup uint sDId[QW_SPEC_MAX_CAND];
    threadgroup float sDProb[QW_SPEC_MAX_CAND];
    uint dCount = 0u;
    if (isRes) {
        dCount = min(draftHeaders[dSlot].count, QW_SPEC_MAX_CAND);
        device const uint* dIds = draftIds + (size_t)dSlot * QW_SPEC_MAX_CAND;
        device const float* dProbs = draftProbs + (size_t)dSlot * QW_SPEC_MAX_CAND;
        for (uint i = tid; i < dCount; i += 256u) {
            sDId[i] = dIds[i];
            sDProb[i] = dProbs[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup uint sCtrl[4];
    threadgroup float sScalar[4];
    if (tid == 0u) {
        float totalMass = 0.0f;
        for (uint b = 0u; b < 256u; ++b) totalMass += partMass[b];
        const ulong drawIdx = isRes ? ulong(2u * rStar + 1u) : ulong(2u * draftCount);
        const float uDraw = qw_philox_u24_offset(philoxBaseLo, philoxBaseHi, drawIdx, seedHi, seedLo);
        const bool fallbackTarget = isRes && !(totalMass > 0.0f && qw_is_finite_bits(totalMass));
        const uint chunk = (vocab + 255u) >> 8u;
        if (fallbackTarget) {
            sCtrl[0] = 0u;
            sCtrl[1] = vocab;
            sCtrl[2] = 0u;
            sScalar[0] = 0.0f;
            sScalar[1] = 1.0f;
            sScalar[2] = uDraw;
        } else {
            const float effMass = isRes ? totalMass : max(totalMass, 1e-38f);
            float prefix = 0.0f;
            uint chosenB = 0u, lastPosB = 0u;
            bool foundB = false;
            for (uint b = 0u; b < 256u; ++b) {
                const float bm = partMass[b];
                if (bm > 0.0f) lastPosB = b;
                const float nextP = prefix + bm / effMass;
                if (!foundB && nextP > uDraw) {
                    chosenB = b;
                    foundB = true;
                    break;
                }
                prefix = nextP;
            }
            if (!foundB) {
                chosenB = lastPosB;
                prefix = 0.0f;
                for (uint b = 0u; b < chosenB; ++b) prefix += partMass[b] / effMass;
            }
            sCtrl[0] = min(vocab, chosenB * chunk);
            sCtrl[1] = min(vocab, (chosenB + 1u) * chunk);
            sCtrl[2] = isRes ? 1u : 0u;
            sScalar[0] = prefix;
            sScalar[1] = effMass;
            sScalar[2] = uDraw;
        }
        sCtrl[3] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint vStart = sCtrl[0], vEnd = sCtrl[1];
    const bool useRes = (sCtrl[2] != 0u);
    const float effMass = sScalar[1];
    const float uDraw = sScalar[2];
    const float invSum = 1.0f / th.totalSum;
    device const float* rowLogits = logits + (size_t)rStar * vocab;

    threadgroup float sW[256];
    float cum = sScalar[0];
    uint chosenTok = vStart, lastPosTok = vStart;
    bool found = false;

    for (uint base = vStart; base < vEnd; base += 256u) {
        const uint v = base + tid;
        float wv = 0.0f;
        if (v < vEnd) {
            const float z = qw_spec_apply_rep(rowLogits[v], v, repCount, repPenalty, sRep, sBloom);
            const float pv = qw_safe_exp((z - th.maxLogit) * invT) * invSum;
            wv = useRes ? max(0.0f, pv - qw_lookup_tg_prob(sDId, sDProb, dCount, v)) : pv;
        }
        sW[tid] = wv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u && !found) {
            const uint tileN = min(256u, vEnd - base);
            for (uint k = 0u; k < tileN; ++k) {
                const float wk = sW[k];
                if (wk > 0.0f) lastPosTok = base + k;
                cum += wk / effMass;
                if (cum > uDraw) {
                    chosenTok = base + k;
                    found = true;
                    sCtrl[3] = 1u;
                    break;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sCtrl[3] != 0u) break;
    }

    if (tid == 0u) {
        resolvedTokens[rStar] = int(found ? chosenTok : lastPosTok);
        verifyMeta[0] = 1u;
        verifyMeta[1] = rStar;
    }
}
