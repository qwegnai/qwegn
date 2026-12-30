// qwattn_hca_topk_mzf.metal — Multi-TG Stage-2A/2B deterministic radix top-K and
// sublinear e-means candidate-block scatter/extract kernels for learned HCA indexers.

#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_radix16_select.metalh"
#include "../include/qw_emeans_coarse.metalh"
using namespace metal;

struct HCAIdxTopKMZFParams {
    uint batchRows;
    uint rowOffset;
    uint pos0;
    uint compressRatio;
    uint scoreStride;
    uint outStride;
    uint candStride;
    uint topK;
    uint blockSize;
    uint mode; // 0 = L1 top-K, 1 = L1 cand blocks (pin last), 2 = L2 top-K, 3 = pre-encoded u32 block scores
};

struct HCAEmeansCandBlkParams {
    uint T;
    uint rowOffset;
    uint pos0;
    uint compressRatio;
    uint blockSize;
    uint blkScoreStride;
    uint candCap;
    uint flatContig;
};

METAL_FUNC uint qw_hca_f32_to_nonzero_key(float v) {
    const uint u = as_type<uint>(v);
    const uint s = ((u & 0x80000000u) != 0u) ? ~u : (u | 0x80000000u);
    return max(1u, s);
}

METAL_FUNC uint qw_hca_eval_key(
    device const float* rowScores,
    uint i,
    uint compLen,
    uint blockSize,
    uint numBlocks,
    uint mode
) {
    if (mode == 3u) {
        return ((device const uint*)rowScores)[i];
    }
    if (mode == 1u) {
        if (i == numBlocks - 1u) return 0xFFFFFFFFu;
        const uint s0 = i * blockSize, s1 = min(s0 + blockSize, compLen);
        float mx = -INFINITY;
        for (uint s = s0; s < s1; ++s) mx = max(mx, rowScores[s]);
        return ((mx > -1e37f) && !isnan(mx)) ? qw_hca_f32_to_nonzero_key(mx) : 0u;
    }
    const float v = rowScores[i];
    return ((v > -1e37f) && !isnan(v)) ? qw_hca_f32_to_nonzero_key(v) : 0u;
}

// 1. Stage 2A — 8-TG partitioned exact Top-K over L1 slots (mode 0), L1 blocks (mode 1),
//    L2 candidate slots (mode 2), or e-means scattered u32 block scores (mode 3).
// Grid: (8, batchRows, 1), Threadgroup: (256, 1, 1).
kernel void qwg_hca_idx_topk_part(
    device const float*             scores         [[buffer(0)]],
    device const int*               candBlockCount [[buffer(1)]],
    device uint*                    partScores     [[buffer(2)]],
    device uint*                    partIdx        [[buffer(3)]],
    constant HCAIdxTopKMZFParams&   p              [[buffer(4)]],
    uint2                           tg             [[threadgroup_position_in_grid]],
    uint                            tid            [[thread_index_in_threadgroup]],
    uint                            sg             [[simdgroup_index_in_threadgroup]],
    uint                            lane           [[thread_index_in_simdgroup]]
) {
    const uint part = tg.x, tLocal = tg.y;
    if (part >= 8u || tLocal >= p.batchRows) return;
    const uint t = p.rowOffset + tLocal;
    const uint compLen = (p.pos0 + t + 1u) / p.compressRatio;
    const uint numBlocks = (compLen > 0u && p.blockSize > 0u) ? ((compLen + p.blockSize - 1u) / p.blockSize) : 0u;
    const uint N = (p.mode == 0u) ? compLen
        : ((p.mode == 1u || p.mode == 3u) ? numBlocks : (uint(max(0, candBlockCount[t])) * p.blockSize));

    const size_t partBase = ((size_t)tLocal * 8ul + part) * p.topK;
    if (compLen == 0u || N == 0u || p.topK == 0u) {
        for (uint k = tid; k < p.topK; k += 256u) { partScores[partBase + k] = 0u; partIdx[partBase + k] = 0u; }
        return;
    }

    const uint bStart = uint((uint64_t(part) * uint64_t(N)) >> 3u);
    const uint bEnd   = uint((uint64_t(part + 1u) * uint64_t(N)) >> 3u);
    const uint m      = bEnd - bStart;
    device const float* rowScores = scores + (size_t)tLocal * p.scoreStride;

    threadgroup uint hist[256], scanSum[8], rankCnt[128], rankBase[128];
    threadgroup uint sgTotal, chosenBin, greaterAccum;

    if (m <= 4096u) {
        const uint mChunks = (m + 255u) >> 8u;
        uint myS[16];
        uint myValid = 0u;
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) {
            if (s >= mChunks) { myS[s] = 0u; continue; }
            const uint b = (s << 8u) + tid;
            const uint key = (b < m) ? qw_hca_eval_key(rowScores, bStart + b, compLen, p.blockSize, numBlocks, p.mode) : 0u;
            myS[s] = key;
            if (key != 0u) myValid += 1u;
        }
        myValid = simd_sum(myValid);
        if (lane == 0u) scanSum[sg] = myValid;
        if (tid == 0u) greaterAccum = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint validTot = 0u;
        for (uint s = 0u; s < 8u; ++s) validTot += scanSum[s];
        const uint kPart = min(p.topK, validTot);
        for (uint k = kPart + tid; k < p.topK; k += 256u) {
            partScores[partBase + k] = 0u;
            partIdx[partBase + k] = 0u;
        }
        if (kPart == 0u) return;

        if (validTot <= kPart) {
            #pragma unroll
            for (uint s = 0u; s < 16u; ++s) {
                if (s >= mChunks) { if (lane == 0u) rankCnt[s * 8u + sg] = 0u; continue; }
                const uint f = (myS[s] != 0u) ? 1u : 0u;
                const uint fSum = simd_sum(f);
                if (lane == 0u) rankCnt[s * 8u + sg] = fSum;
            }
            qwg_qsa_scan128(rankCnt, rankBase, scanSum, tid, sg);
            #pragma unroll
            for (uint s = 0u; s < 16u; ++s) {
                if (s >= mChunks) break;
                const uint f = (myS[s] != 0u) ? 1u : 0u;
                const uint r = rankBase[s * 8u + sg] + simd_prefix_exclusive_sum(f);
                if (f != 0u) {
                    partScores[partBase + r] = myS[s];
                    partIdx[partBase + r] = bStart + (s << 8u) + tid;
                }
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

    // General partition path for m > 4096 (e.g. 32K < N <= 65K -> m <= 8192).
    uint myValid = 0u;
    for (uint i = tid; i < m; i += 256u) {
        if (qw_hca_eval_key(rowScores, bStart + i, compLen, p.blockSize, numBlocks, p.mode) != 0u) myValid += 1u;
    }
    myValid = simd_sum(myValid);
    if (lane == 0u) scanSum[sg] = myValid;
    if (tid == 0u) { greaterAccum = 0u; chosenBin = 0u; sgTotal = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint validTot = 0u;
    for (uint s = 0u; s < 8u; ++s) validTot += scanSum[s];
    const uint kPart = min(p.topK, validTot);
    for (uint k = kPart + tid; k < p.topK; k += 256u) {
        partScores[partBase + k] = 0u;
        partIdx[partBase + k] = 0u;
    }
    if (kPart == 0u) return;

    const bool takeAll = (validTot <= kPart);
    uint threshU = 0u, mask = 0u;
    if (!takeAll) {
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint shift = 24u - (pass << 3u);
            hist[tid] = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < m; i += 256u) {
                const uint key = qw_hca_eval_key(rowScores, bStart + i, compLen, p.blockSize, numBlocks, p.mode);
                if (key != 0u && (key & mask) == threshU) {
                    atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qwg_qsa_pick_bin(hist, scanSum, greaterAccum, chosenBin, sgTotal, kPart, pass == 3u, tid, sg, lane);
            threshU |= (chosenBin << shift);
            mask |= (0xFFu << shift);
        }
    }

    const uint keepTies = kPart - greaterAccum;
    uint eqSoFar = 0u, outSoFar = 0u;
    for (uint base = 0u; base < m; base += 256u) {
        const uint i = base + tid;
        const uint key = (i < m) ? qw_hca_eval_key(rowScores, bStart + i, compLen, p.blockSize, numBlocks, p.mode) : 0u;
        const bool isGt = (key != 0u) && (takeAll || (key > threshU));
        const bool isEq = (key != 0u) && !takeAll && (key == threshU);

        const uint eqPref = simd_prefix_exclusive_sum(isEq ? 1u : 0u);
        const uint eqSgSum = simd_sum(isEq ? 1u : 0u);
        if (lane == 0u) scanSum[sg] = eqSgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eqBase = eqSoFar;
        for (uint s = 0u; s < sg; ++s) eqBase += scanSum[s];
        uint chunkEq = 0u;
        for (uint s = 0u; s < 8u; ++s) chunkEq += scanSum[s];
        const bool pick = isGt || (isEq && (eqBase + eqPref < keepTies));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint pkPref = simd_prefix_exclusive_sum(pick ? 1u : 0u);
        const uint pkSgSum = simd_sum(pick ? 1u : 0u);
        if (lane == 0u) scanSum[sg] = pkSgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pkBase = outSoFar;
        for (uint s = 0u; s < sg; ++s) pkBase += scanSum[s];
        uint chunkPk = 0u;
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

// 2. Stage 2B — Merges 8 * topK partition survivors into ascending outList + outCount.
// Grid: (batchRows, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwg_hca_idx_topk_merge(
    device const uint*              partScores [[buffer(0)]],
    device const uint*              partIdx    [[buffer(1)]],
    device const int*               candBlocks [[buffer(2)]],
    device int*                     outList    [[buffer(3)]],
    device int*                     outCount   [[buffer(4)]],
    constant HCAIdxTopKMZFParams&   p          [[buffer(5)]],
    uint                            tLocal     [[threadgroup_position_in_grid]],
    uint                            tid        [[thread_index_in_threadgroup]],
    uint                            sg         [[simdgroup_index_in_threadgroup]],
    uint                            lane       [[thread_index_in_simdgroup]]
) {
    if (tLocal >= p.batchRows) return;
    const uint t = p.rowOffset + tLocal;
    const uint M = 8u * p.topK;
    const size_t inBase = (size_t)tLocal * M;
    device const int* rowCand = candBlocks + (size_t)t * p.candStride;
    device int* dstList = outList + (size_t)t * p.outStride;

    threadgroup uint hist[256], scanSum[8], rankCnt[128], rankBase[128];
    threadgroup uint sgTotal, chosenBin, greaterAccum;

    if (M <= 4096u) {
        const uint mChunks = (M + 255u) >> 8u;
        uint myS[16];
        uint myValid = 0u;
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) {
            if (s >= mChunks) { myS[s] = 0u; continue; }
            const uint b = (s << 8u) + tid;
            const uint key = (b < M) ? partScores[inBase + b] : 0u;
            myS[s] = key;
            if (key != 0u) myValid += 1u;
        }
        myValid = simd_sum(myValid);
        if (lane == 0u) scanSum[sg] = myValid;
        if (tid == 0u) greaterAccum = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint validTot = 0u;
        for (uint s = 0u; s < 8u; ++s) validTot += scanSum[s];
        const uint K = min(p.topK, validTot);
        if (tid == 0u) outCount[t] = int(K);
        if (K == 0u) return;

        uint selMask = 0u;
        if (validTot <= K) {
            #pragma unroll
            for (uint s = 0u; s < 16u; ++s) {
                if (s >= mChunks) { if (lane == 0u) rankCnt[s * 8u + sg] = 0u; continue; }
                const uint f = (myS[s] != 0u) ? 1u : 0u;
                selMask |= (f << s);
                const uint fSum = simd_sum(f);
                if (lane == 0u) rankCnt[s * 8u + sg] = fSum;
            }
            qwg_qsa_scan128(rankCnt, rankBase, scanSum, tid, sg);
        } else {
            selMask = qwg_qsa_radix16_select<true>(
                myS, M, mChunks, K, tid, sg, lane,
                hist, scanSum, rankCnt, rankBase, greaterAccum, chosenBin, sgTotal);
        }
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) {
            if (s >= mChunks) break;
            const uint f = (selMask >> s) & 1u;
            const uint r = rankBase[s * 8u + sg] + simd_prefix_exclusive_sum(f);
            if (f != 0u) {
                const uint rawI = partIdx[inBase + (s << 8u) + tid];
                int mapped = int(rawI);
                if (p.mode == 2u) {
                    const uint bi = rawI / p.blockSize, inB = rawI - bi * p.blockSize;
                    mapped = rowCand[bi] * int(p.blockSize) + int(inB);
                }
                dstList[r] = mapped;
            }
        }
        return;
    }

    // M > 4096 (e.g. mode 1 / mode 3 with topK = 2048 -> M = 16384 L2-hot u32 keys).
    uint myValid = 0u;
    for (uint i = tid; i < M; i += 256u) {
        if (partScores[inBase + i] != 0u) myValid += 1u;
    }
    myValid = simd_sum(myValid);
    if (lane == 0u) scanSum[sg] = myValid;
    if (tid == 0u) { greaterAccum = 0u; chosenBin = 0u; sgTotal = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint validTot = 0u;
    for (uint s = 0u; s < 8u; ++s) validTot += scanSum[s];
    const uint K = min(p.topK, validTot);
    if (tid == 0u) outCount[t] = int(K);
    if (K == 0u) return;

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
    uint eqSoFar = 0u, outSoFar = 0u;
    for (uint base = 0u; base < M; base += 256u) {
        const uint i = base + tid;
        const uint key = (i < M) ? partScores[inBase + i] : 0u;
        const bool isGt = (key != 0u) && (takeAll || (key > threshU));
        const bool isEq = (key != 0u) && !takeAll && (key == threshU);

        const uint eqPref = simd_prefix_exclusive_sum(isEq ? 1u : 0u);
        const uint eqSgSum = simd_sum(isEq ? 1u : 0u);
        if (lane == 0u) scanSum[sg] = eqSgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eqBase = eqSoFar;
        for (uint s = 0u; s < sg; ++s) eqBase += scanSum[s];
        uint chunkEq = 0u;
        for (uint s = 0u; s < 8u; ++s) chunkEq += scanSum[s];
        const bool pick = isGt || (isEq && (eqBase + eqPref < keepTies));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint pkPref = simd_prefix_exclusive_sum(pick ? 1u : 0u);
        const uint pkSgSum = simd_sum(pick ? 1u : 0u);
        if (lane == 0u) scanSum[sg] = pkSgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pkBase = outSoFar;
        for (uint s = 0u; s < sg; ++s) pkBase += scanSum[s];
        uint chunkPk = 0u;
        for (uint s = 0u; s < 8u; ++s) chunkPk += scanSum[s];
        if (pick) {
            const uint rawI = partIdx[inBase + i];
            int mapped = int(rawI);
            if (p.mode == 2u) {
                const uint bi = rawI / p.blockSize, inB = rawI - bi * p.blockSize;
                mapped = rowCand[bi] * int(p.blockSize) + int(inB);
            }
            dstList[pkBase + pkPref] = mapped;
        }
        eqSoFar += chunkEq;
        outSoFar += chunkPk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 3. Clears per-row uint32 block-score scratch before e-means candidate-block scatter on isCandSrc.
// Grid: ((blkScoreStride + 255) / 256, T, 1), Threadgroup: (256, 1, 1).
kernel void qwg_hca_emeans_clear_blk_scores(
    device uint*                  blkScores [[buffer(0)]],
    constant HCAEmeansCandBlkParams& p      [[buffer(1)]],
    uint2                         tg        [[threadgroup_position_in_grid]],
    uint                          tid       [[thread_index_in_threadgroup]]
) {
    const uint col = tg.x * 256u + tid, unit = tg.y;
    if (unit >= p.T || col >= p.blkScoreStride) return;
    blkScores[(size_t)unit * p.blkScoreStride + col] = 0u;
}

// 4. Scatters e-means scored candidate slots (candPools, candU) -> block max scores (slot / blockSize)
//    and pins the trailing block (numBlocks - 1) to 0xFFFFFFFFu (matching HCA mode=1 semantics).
// Grid: ((maxCand + 255) / 256, T, 1), Threadgroup: (256, 1, 1).
kernel void qwg_hca_emeans_scatter_cand_blocks(
    device const uint*               candState [[buffer(0)]],
    device const uint*               candPools [[buffer(1)]],
    device const uint*               candU     [[buffer(2)]],
    device atomic_uint*              blkScores [[buffer(3)]],
    constant HCAEmeansCandBlkParams& p         [[buffer(4)]],
    uint2                            tg        [[threadgroup_position_in_grid]],
    uint                             tid       [[thread_index_in_threadgroup]]
) {
    const uint unit = tg.y;
    if (unit >= p.T) return;
    const uint t = p.rowOffset + unit;
    const uint compLen = (p.pos0 + t + 1u) / p.compressRatio;
    const uint numBlocks = (compLen > 0u && p.blockSize > 0u) ? ((compLen + p.blockSize - 1u) / p.blockSize) : 0u;
    if (numBlocks == 0u) return;
    device atomic_uint* rowDst = blkScores + (size_t)unit * p.blkScoreStride;
    if (tg.x == 0u && tid == 0u && (numBlocks - 1u) < p.blkScoreStride) {
        atomic_store_explicit(&rowDst[numBlocks - 1u], 0xFFFFFFFFu, memory_order_relaxed);
    }

    const bool flat = (p.flatContig != 0u);
    if (!flat && candState[unit * 2u + 1u] != 0u) {
        // Overflow fallback: ensure uniform block coverage across [0 ..< numBlocks) when candCap overflowed.
        if (tg.x == 0u) {
            for (uint b = tid; b < min(numBlocks, p.blkScoreStride); b += 256u) {
                atomic_fetch_max_explicit(&rowDst[b], 1u + (b & 0xFFFu), memory_order_relaxed);
            }
        }
        return;
    }
    const uint nCand = flat ? compLen : min(candState[unit * 2u], p.candCap);
    const uint idx = tg.x * 256u + tid;
    if (idx >= nCand) return;
    const uint slot = flat ? idx : candPools[(size_t)unit * p.candCap + idx];
    if (slot >= compLen) return;
    const uint blk = slot / p.blockSize;
    if (blk < p.blkScoreStride) {
        const uint key = max(1u, candU[(size_t)unit * p.candCap + idx]);
        atomic_fetch_max_explicit(&rowDst[blk], key, memory_order_relaxed);
    }
}
