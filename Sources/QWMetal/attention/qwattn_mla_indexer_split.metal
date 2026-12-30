// qwattn_mla_indexer_split.metal — MLA indexer scoring parallel over pool tiles
// (simdgroup MMA, 32H/64H) plus a per-row top-K select with optional trailing window.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "../include/qw_mla_indexer.metalh"
#include "../include/qw_mzf_polar.metalh"
#include "../include/qw_radix16_select.metalh"
using namespace metal;

#define MLA_IDX_POOLS 64u
#define MLA_IDX_HEADS 32u
#define MLA_IDX_DIM   128u
#define MLA_IDX_QS    (MLA_IDX_DIM + 4u)
#define MLA_IDX_KS    8u

template <bool IS_POLAR>
METAL_FUNC void qw_mla_indexer_score_mma_impl(
    device const half*         mlaQFull,
    device const float*        idxWeights,
    device const uchar*        pooledKeysRaw,
    device float*              scoreScratch,
    uint                       polarRmsByteOff,
    constant MLAIndexerParams& p,
    threadgroup half*          shQ,
    threadgroup float*         shS,
    threadgroup half*          shK,
    uint2                      tg,
    uint                       tid,
    uint                       sg,
    uint                       lane
) {
    const uint t = tg.y;
    if (t >= p.T) return;
    const uint idxHeads = qw_mla_idx_heads(p);
    const uint poolShift = qw_mla_idx_pool_shift(p);
    const uint winBlocks = qw_mla_idx_window_blocks(p);
    const bool expandGroups = qw_mla_idx_expand_groups(p);
    const uint midPools = expandGroups
        ? ((p.pos0 + t) >> poolShift)
        : (((p.pos0 + t + 1u) >> poolShift) - min((p.pos0 + t + 1u) >> poolShift, winBlocks));
    const uint priorGroups = expandGroups ? ((p.topKPools >> poolShift) - 1u) : p.topKPools;
    if (midPools <= priorGroups) return;
    const uint pool0 = tg.x * MLA_IDX_POOLS;
    if (pool0 >= midPools) return;

    device const half* qRow = mlaQFull + (size_t)t * (p.qChannels + idxHeads * p.idxDim) + p.qChannels;
    device const float* wRow = idxWeights + (size_t)t * idxHeads;

    const uint pBase = pool0 + sg * 8u;
    const bool sgActive = (pBase < midPools);
    const float scale = rsqrt(float(MLA_IDX_DIM));
    const uint pc = lane & 7u, h0 = (lane >> 3u) * 8u;
    const uint hChunkSize = min(MLA_IDX_HEADS, idxHeads);
    const uint hChunks = (idxHeads + MLA_IDX_HEADS - 1u) >> 5u;
    const bool hasMidAcc = (hChunkSize > 8u);
    const bool hasHiAcc = (hChunkSize > 16u);
    device const half* pooledF16 = (device const half*)pooledKeysRaw;
    device const half* rmsBase = IS_POLAR ? (device const half*)(pooledKeysRaw + (size_t)polarRmsByteOff) : nullptr;
    const uint pLoc = lane >> 2u, pair = lane & 3u, pIdx = pBase + pLoc;
    const half laneRms = (IS_POLAR && sgActive && pIdx < midPools) ? rmsBase[pIdx] : half(0.0h);
    float v = 0.0f;

    for (uint hc = 0u; hc < hChunks; ++hc) {
        const uint hOff = hc * MLA_IDX_HEADS;
        for (uint i = tid; i < hChunkSize * MLA_IDX_DIM / 4u; i += 256u) {
            const uint h = i / (MLA_IDX_DIM / 4u), c = (i % (MLA_IDX_DIM / 4u)) * 4u;
            *(threadgroup half4*)(shQ + h * MLA_IDX_QS + c) = *(device const half4*)(qRow + (hOff + h) * MLA_IDX_DIM + c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc0 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 acc1 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 acc2 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 acc3 = simdgroup_float8x8(0.0f);
        if (sgActive) {
            device const half* kBase = pooledF16 + (size_t)pBase * MLA_IDX_DIM;
            threadgroup half* sgK = IS_POLAR ? (shK + sg * 8u * MLA_IDX_KS) : nullptr;
            for (uint d = 0u; d < MLA_IDX_DIM / 8u; ++d) {
                simdgroup_half8x8 kf;
                if (IS_POLAR) {
                    half h0k = half(0.0h), h1k = half(0.0h);
                    if (pIdx < midPools) {
                        const uchar b = pooledKeysRaw[(size_t)pIdx * 64ul + d * 4u + pair];
                        h0k = kGaussianLM4[b & 0xFu] * laneRms;
                        h1k = kGaussianLM4[b >> 4u] * laneRms;
                    }
                    sgK[pLoc * MLA_IDX_KS + pair * 2u] = h0k;
                    sgK[pLoc * MLA_IDX_KS + pair * 2u + 1u] = h1k;
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(kf, sgK, MLA_IDX_KS, ulong2(0, 0), true);
                } else {
                    simdgroup_load(kf, kBase + d * 8u, MLA_IDX_DIM, ulong2(0, 0), true);
                }
                simdgroup_half8x8 qf;
                simdgroup_load(qf, shQ + 0u * MLA_IDX_QS + d * 8u, MLA_IDX_QS);
                simdgroup_multiply_accumulate(acc0, qf, kf, acc0);
                if (hasMidAcc) {
                    simdgroup_load(qf, shQ + 8u * MLA_IDX_QS + d * 8u, MLA_IDX_QS);
                    simdgroup_multiply_accumulate(acc1, qf, kf, acc1);
                }
                if (hasHiAcc) {
                    simdgroup_load(qf, shQ + 16u * MLA_IDX_QS + d * 8u, MLA_IDX_QS);
                    simdgroup_multiply_accumulate(acc2, qf, kf, acc2);
                    simdgroup_load(qf, shQ + 24u * MLA_IDX_QS + d * 8u, MLA_IDX_QS);
                    simdgroup_multiply_accumulate(acc3, qf, kf, acc3);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgActive) {
            threadgroup float* s = shS + sg * (MLA_IDX_HEADS * 8u);
            simdgroup_store(acc0, s + 0u, 8u);
            if (hasMidAcc) {
                simdgroup_store(acc1, s + 64u, 8u);
            }
            if (hasHiAcc) {
                simdgroup_store(acc2, s + 128u, 8u);
                simdgroup_store(acc3, s + 192u, 8u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float part = 0.0f;
            if (h0 < hChunkSize) {
                #pragma unroll
                for (uint h = 0u; h < 8u; ++h) {
                    part = fma(wRow[hOff + h0 + h], max(0.0f, s[(h0 + h) * 8u + pc] * scale), part);
                }
            }
            part += simd_shuffle_xor(part, 8u);
            part += simd_shuffle_xor(part, 16u);
            v += part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sgActive && lane < 8u && pBase + lane < midPools) {
        scoreScratch[(size_t)t * p.scoreStride + pBase + lane] = v;
    }
}

// score[t,pool] = sum_h w[t,h] relu(q[t,h].k[pool]/sqrt(dim)); simdgroup g scores pools
// [g*8, +8) on 8x8 MMA in <=32-head chunks; supports 16, 32, or 64 heads (8,448 B TG SRAM).
// Grid: (ceil(maxPools / 64), T, 1), Threadgroup: (256, 1, 1).
kernel void qwg_mla_indexer_score_mma(
    device const half*        mlaQFull     [[buffer(0)]],
    device const float*       idxWeights   [[buffer(1)]],
    device const half*        pooledKeys   [[buffer(2)]],
    device float*             scoreScratch [[buffer(3)]],
    constant MLAIndexerParams& p           [[buffer(6)]],
    uint2                     tg           [[threadgroup_position_in_grid]],
    uint                      tid          [[thread_index_in_threadgroup]],
    uint                      sg           [[simdgroup_index_in_threadgroup]],
    uint                      lane         [[thread_index_in_simdgroup]]
) {
    threadgroup union {
        half  shQ[MLA_IDX_HEADS * MLA_IDX_QS];
        float shS[8u * MLA_IDX_HEADS * 8u];
    } scratch;
    qw_mla_indexer_score_mma_impl<false>(
        mlaQFull, idxWeights, (device const uchar*)pooledKeys, scoreScratch, 0u, p,
        scratch.shQ, scratch.shS, nullptr, tg, tid, sg, lane);
}

// Metal 3.2 Polar-LM4 MLA indexer scorer (9,472 B TG SRAM, 6 TGs/core, NAX buffer slots 0..3,5,6).
// Grid: (ceil(maxPools / 64), T, 1), Threadgroup: (256, 1, 1).
kernel void qwg_mla_indexer_score_mma_lm4(
    device const half*        mlaQFull        [[buffer(0)]],
    device const float*       idxWeights      [[buffer(1)]],
    device const uchar*       pooledKeys      [[buffer(2)]],
    device float*             scoreScratch    [[buffer(3)]],
    constant uint&            polarRmsByteOff [[buffer(5)]],
    constant MLAIndexerParams& p              [[buffer(6)]],
    uint2                     tg              [[threadgroup_position_in_grid]],
    uint                      tid             [[thread_index_in_threadgroup]],
    uint                      sg              [[simdgroup_index_in_threadgroup]],
    uint                      lane            [[thread_index_in_simdgroup]]
) {
    threadgroup union {
        half  shQ[MLA_IDX_HEADS * MLA_IDX_QS];
        float shS[8u * MLA_IDX_HEADS * 8u];
    } scratch;
    threadgroup half shK[8u * 8u * MLA_IDX_KS];
    qw_mla_indexer_score_mma_impl<true>(
        mlaQFull, idxWeights, pooledKeys, scoreScratch, polarRmsByteOff, p,
        scratch.shQ, scratch.shS, shK, tg, tid, sg, lane);
}

// Per-row top-K over scores from qwg_mla_indexer_score_mma, plus trailing window or own-group expansion.
// Grid: (T, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwg_mla_indexer_select(
    device atomic_uint*       scoreScratch [[buffer(3)]],
    device int*               blockList    [[buffer(4)]],
    device int*               blockCount   [[buffer(5)]],
    constant MLAIndexerParams& p           [[buffer(6)]],
    uint                      t            [[threadgroup_position_in_grid]],
    uint                      tid          [[thread_index_in_threadgroup]]
) {
    if (t >= p.T) return;
    const uint poolShift = qw_mla_idx_pool_shift(p);
    const uint winBlocks = qw_mla_idx_window_blocks(p);
    const bool expandGroups = qw_mla_idx_expand_groups(p);
    device int* dstList = blockList + (size_t)t * p.listStride;
    if (expandGroups) {
        const uint seqLen = p.pos0 + t + 1u;
        const uint kpool = 1u << poolShift;
        const uint ownGroup = (p.pos0 + t) >> poolShift;
        const uint priorGroups = (p.topKPools >> poolShift) - 1u;
        if (ownGroup <= priorGroups) {
            for (uint i = tid; i < seqLen; i += 256u) dstList[i] = int(i);
            if (tid == 0u) blockCount[t] = int(seqLen);
            return;
        }
        threadgroup atomic_uint hist[256];
        threadgroup uint tgState[4];
        threadgroup int selG[512];
        qwg_mla_select_pools(scoreScratch + (size_t)t * p.scoreStride, ownGroup, priorGroups,
                             dstList, blockCount + t, tid, hist, tgState);
        threadgroup_barrier(mem_flags::mem_device);
        for (uint g = tid; g < priorGroups && g < 512u; g += 256u) selG[g] = dstList[g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = tid; g < priorGroups && g < 512u; g += 256u) {
            const int tokBase = selG[g] << poolShift;
            for (uint o = 0u; o < kpool; ++o) dstList[g * kpool + o] = tokBase + int(o);
        }
        const uint ownStart = ownGroup << poolShift;
        const uint ownCount = seqLen - ownStart;
        const uint baseOut = priorGroups << poolShift;
        for (uint o = tid; o < kpool; o += 256u) {
            dstList[baseOut + o] = (o < ownCount) ? int(ownStart + o) : -1;
        }
        if (tid == 0u) blockCount[t] = int(baseOut + ownCount);
        return;
    }
    const uint totalPools = (p.pos0 + t + 1u) >> poolShift;
    const uint denseLim = p.topKPools + winBlocks;
    if (totalPools <= denseLim) {
        for (uint i = tid; i < totalPools; i += 256u) dstList[i] = int(i);
        if (tid == 0u) blockCount[t] = int(totalPools);
        return;
    }
    const uint midPools = totalPools - winBlocks;
    threadgroup atomic_uint hist[256];
    threadgroup uint tgState[4];
    qwg_mla_select_pools(scoreScratch + (size_t)t * p.scoreStride, midPools, p.topKPools,
                         dstList, blockCount + t, tid, hist, tgState);
    if (winBlocks > 0u) {
        threadgroup_barrier(mem_flags::mem_device);
        for (uint w = tid; w < winBlocks; w += 256u) dstList[p.topKPools + w] = int(midPools + w);
        if (tid == 0u) blockCount[t] = int(p.topKPools + winBlocks);
    }
}

METAL_FUNC uint qw_mla_f32_to_nonzero_key(float v) {
    return max(1u, qwg_mla_float_to_sortable_u32(v));
}

// Multi-TG Stage-2A exact Top-K over flat MLA scores (8 TGs/row, lowest-index tie-break).
// Grid: (8, T, 1), Threadgroup: (256, 1, 1).
kernel void qwg_mla_indexer_topk_part(
    device const float*       scoreScratch [[buffer(3)]],
    device uint*              partScores   [[buffer(4)]],
    device uint*              partIdx      [[buffer(5)]],
    constant MLAIndexerParams& p           [[buffer(6)]],
    uint2                     tg           [[threadgroup_position_in_grid]],
    uint                      tid          [[thread_index_in_threadgroup]],
    uint                      sg           [[simdgroup_index_in_threadgroup]],
    uint                      lane         [[thread_index_in_simdgroup]]
) {
    const uint part = tg.x, t = tg.y;
    if (part >= 8u || t >= p.T) return;
    const uint poolShift = qw_mla_idx_pool_shift(p);
    const uint winBlocks = qw_mla_idx_window_blocks(p);
    const bool expandGroups = qw_mla_idx_expand_groups(p);
    const uint totalPools = (p.pos0 + t + 1u) >> poolShift;
    const uint N = expandGroups
        ? ((p.pos0 + t) >> poolShift)
        : (totalPools - min(totalPools, winBlocks));
    const uint kBudget = expandGroups ? ((p.topKPools >> poolShift) - 1u) : p.topKPools;
    const size_t partBase = ((size_t)t * 8ul + part) * kBudget;
    if (N <= kBudget || kBudget == 0u) {
        for (uint k = tid; k < kBudget; k += 256u) { partScores[partBase + k] = 0u; partIdx[partBase + k] = 0u; }
        return;
    }
    const uint bStart = uint((uint64_t(part) * uint64_t(N)) >> 3u);
    const uint bEnd   = uint((uint64_t(part + 1u) * uint64_t(N)) >> 3u);
    const uint m      = bEnd - bStart;
    if (m == 0u) {
        for (uint k = tid; k < kBudget; k += 256u) { partScores[partBase + k] = 0u; partIdx[partBase + k] = 0u; }
        return;
    }

    device const float* rowScores = scoreScratch + (size_t)t * p.scoreStride;
    threadgroup uint hist[256], scanSum[8], rankCnt[128], rankBase[128];
    threadgroup uint sgTotal, chosenBin, greaterAccum;
    const uint kPart = min(kBudget, m);
    for (uint k = kPart + tid; k < kBudget; k += 256u) { partScores[partBase + k] = 0u; partIdx[partBase + k] = 0u; }

    if (m <= 4096u) {
        const uint mChunks = (m + 255u) >> 8u;
        uint myS[16];
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) {
            const uint b = (s << 8u) + tid;
            myS[s] = (s < mChunks && b < m) ? qw_mla_f32_to_nonzero_key(rowScores[bStart + b]) : 0u;
        }
        if (tid == 0u) greaterAccum = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m <= kPart) {
            for (uint i = tid; i < m; i += 256u) {
                partScores[partBase + i] = qw_mla_f32_to_nonzero_key(rowScores[bStart + i]);
                partIdx[partBase + i] = bStart + i;
            }
            return;
        }
        const uint selMask = qwg_qsa_radix16_select<true>(
            myS, m, mChunks, kPart, tid, sg, lane,
            hist, scanSum, rankCnt, rankBase, greaterAccum, chosenBin, sgTotal);
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) {
            if (s >= mChunks) break;
            const uint f = (selMask >> s) & 1u;
            const uint r = rankBase[s * 8u + sg] + simd_prefix_exclusive_sum(f);
            if (f != 0u) {
                partScores[partBase + r] = myS[s];
                partIdx[partBase + r] = bStart + (s << 8u) + tid;
            }
        }
        return;
    }

    if (tid == 0u) { greaterAccum = 0u; chosenBin = 0u; sgTotal = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint threshU = 0u, mask = 0u;
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - (pass << 3u);
        hist[tid] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < m; i += 256u) {
            const uint key = qw_mla_f32_to_nonzero_key(rowScores[bStart + i]);
            if ((key & mask) == threshU) {
                atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qwg_qsa_pick_bin(hist, scanSum, greaterAccum, chosenBin, sgTotal, kPart, pass == 3u, tid, sg, lane);
        threshU |= (chosenBin << shift);
        mask |= (0xFFu << shift);
    }
    const uint keepTies = kPart - greaterAccum;
    uint eqSoFar = 0u, outSoFar = 0u;
    for (uint base = 0u; base < m; base += 256u) {
        const uint i = base + tid;
        const uint key = (i < m) ? qw_mla_f32_to_nonzero_key(rowScores[bStart + i]) : 0u;
        const bool isGt = (i < m) && (key > threshU);
        const bool isEq = (i < m) && (key == threshU);
        const uint eqPref = simd_prefix_exclusive_sum(isEq ? 1u : 0u);
        const uint eqSgSum = simd_sum(isEq ? 1u : 0u);
        if (lane == 0u) scanSum[sg] = eqSgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eqBase = eqSoFar, chunkEq = 0u;
        for (uint s = 0u; s < sg; ++s) eqBase += scanSum[s];
        for (uint s = 0u; s < 8u; ++s) chunkEq += scanSum[s];
        const bool pick = isGt || (isEq && (eqBase + eqPref < keepTies));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pkPref = simd_prefix_exclusive_sum(pick ? 1u : 0u);
        const uint pkSgSum = simd_sum(pick ? 1u : 0u);
        if (lane == 0u) scanSum[sg] = pkSgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pkBase = outSoFar, chunkPk = 0u;
        for (uint s = 0u; s < sg; ++s) pkBase += scanSum[s];
        for (uint s = 0u; s < 8u; ++s) chunkPk += scanSum[s];
        if (pick) {
            partScores[partBase + pkBase + pkPref] = key;
            partIdx[partBase + pkBase + pkPref] = bStart + i;
        }
        eqSoFar += chunkEq;
        outSoFar += chunkPk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Multi-TG Stage-2B merge of 8 * kBudget MLA survivors into ascending blockList + blockCount.
// Grid: (T, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwg_mla_indexer_topk_merge(
    device const uint*        partScores   [[buffer(0)]],
    device const uint*        partIdx      [[buffer(1)]],
    device int*               blockList    [[buffer(4)]],
    device int*               blockCount   [[buffer(5)]],
    constant MLAIndexerParams& p           [[buffer(6)]],
    uint                      t            [[threadgroup_position_in_grid]],
    uint                      tid          [[thread_index_in_threadgroup]],
    uint                      sg           [[simdgroup_index_in_threadgroup]],
    uint                      lane         [[thread_index_in_simdgroup]]
) {
    if (t >= p.T) return;
    const uint poolShift = qw_mla_idx_pool_shift(p);
    const uint winBlocks = qw_mla_idx_window_blocks(p);
    const bool expandGroups = qw_mla_idx_expand_groups(p);
    device int* dstList = blockList + (size_t)t * p.listStride;

    const uint seqLen = p.pos0 + t + 1u;
    const uint kpool = 1u << poolShift;
    const uint ownGroup = (p.pos0 + t) >> poolShift;
    const uint priorGroups = expandGroups ? ((p.topKPools >> poolShift) - 1u) : 0u;
    const uint totalPools = seqLen >> poolShift;
    if (expandGroups && ownGroup <= priorGroups) {
        for (uint i = tid; i < seqLen; i += 256u) dstList[i] = int(i);
        if (tid == 0u) blockCount[t] = int(seqLen);
        return;
    }
    if (!expandGroups && totalPools <= p.topKPools + winBlocks) {
        for (uint i = tid; i < totalPools; i += 256u) dstList[i] = int(i);
        if (tid == 0u) blockCount[t] = int(totalPools);
        return;
    }

    const uint kBudget = expandGroups ? priorGroups : p.topKPools;
    const uint M = 8u * kBudget;
    const size_t inBase = (size_t)t * M;

    threadgroup uint hist[256], scanSum[8];
    threadgroup uint sgTotal, chosenBin, greaterAccum;
    uint myValid = 0u;
    for (uint i = tid; i < M; i += 256u) { if (partScores[inBase + i] != 0u) myValid += 1u; }
    myValid = simd_sum(myValid);
    if (lane == 0u) scanSum[sg] = myValid;
    if (tid == 0u) { greaterAccum = 0u; chosenBin = 0u; sgTotal = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint validTot = 0u;
    for (uint s = 0u; s < 8u; ++s) validTot += scanSum[s];
    const uint K = min(kBudget, validTot);
    if (K == 0u) {
        if (tid == 0u) blockCount[t] = 0;
        return;
    }

    const bool takeAll = (validTot <= K);
    uint threshU = 0u, mask = 0u;
    if (!takeAll) {
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint shift = 24u - (pass << 3u);
            hist[tid] = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < M; i += 256u) {
                const uint key = partScores[inBase + i];
                if (key != 0u && (key & mask) == threshU) {
                    atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qwg_qsa_pick_bin(hist, scanSum, greaterAccum, chosenBin, sgTotal, K, pass == 3u, tid, sg, lane);
            threshU |= (chosenBin << shift);
            mask |= (0xFFu << shift);
        }
    }
    const uint keepTies = K - greaterAccum;
    uint gtSoFar = 0u, eqSoFar = 0u;
    for (uint base = 0u; base < M; base += 256u) {
        const uint i = base + tid;
        const uint key = (i < M) ? partScores[inBase + i] : 0u;
        const bool isGt = (key != 0u) && (takeAll || (key > threshU));
        const bool isEq = (key != 0u) && !takeAll && (key == threshU);

        const uint gtPref = simd_prefix_exclusive_sum(isGt ? 1u : 0u);
        const uint gtSgSum = simd_sum(isGt ? 1u : 0u);
        if (lane == 0u) scanSum[sg] = gtSgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gtBase = gtSoFar, chunkGt = 0u;
        for (uint s = 0u; s < sg; ++s) gtBase += scanSum[s];
        for (uint s = 0u; s < 8u; ++s) chunkGt += scanSum[s];
        if (isGt) dstList[gtBase + gtPref] = int(partIdx[inBase + i]);
        gtSoFar += chunkGt;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!takeAll && keepTies > 0u) {
            const uint eqPref = simd_prefix_exclusive_sum(isEq ? 1u : 0u);
            const uint eqSgSum = simd_sum(isEq ? 1u : 0u);
            if (lane == 0u) scanSum[sg] = eqSgSum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eqBase = eqSoFar, chunkEq = 0u;
            for (uint s = 0u; s < sg; ++s) eqBase += scanSum[s];
            for (uint s = 0u; s < 8u; ++s) chunkEq += scanSum[s];
            if (isEq && (eqBase + eqPref < keepTies)) {
                dstList[greaterAccum + eqBase + eqPref] = int(partIdx[inBase + i]);
            }
            eqSoFar += chunkEq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (expandGroups) {
        threadgroup int selG[512];
        threadgroup_barrier(mem_flags::mem_device);
        for (uint g = tid; g < K && g < 512u; g += 256u) selG[g] = dstList[g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = tid; g < K && g < 512u; g += 256u) {
            const int tokBase = selG[g] << poolShift;
            for (uint o = 0u; o < kpool; ++o) dstList[g * kpool + o] = tokBase + int(o);
        }
        const uint ownStart = ownGroup << poolShift;
        const uint ownCount = seqLen - ownStart;
        const uint baseOut = K << poolShift;
        for (uint o = tid; o < kpool; o += 256u) {
            dstList[baseOut + o] = (o < ownCount) ? int(ownStart + o) : -1;
        }
        if (tid == 0u) blockCount[t] = int(baseOut + ownCount);
        return;
    }
    if (winBlocks > 0u) {
        const uint midPools = totalPools - winBlocks;
        threadgroup_barrier(mem_flags::mem_device);
        for (uint w = tid; w < winBlocks; w += 256u) dstList[K + w] = int(midPools + w);
        if (tid == 0u) blockCount[t] = int(K + winBlocks);
    } else if (tid == 0u) {
        blockCount[t] = int(K);
    }
}
