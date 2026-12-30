// qwattn_hca_index.metal — Two-level learned compressed-KV indexer kernels for HCA:
// query RoPE + weights_proj, Level-1/Level-2 ReLU-weighted scoring, and exact
// deterministic 4-pass MSB radix top-K / candidate-block selection.

#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_mla_mzf.metalh"
using namespace metal;

struct HCAIdxPrepParams {
    uint T;
    uint pos0;
    uint hidden;
    uint indexHeads;
    uint indexHeadDim;
    uint ropeDim;
    float mscale;
    float weightScale;
};

struct HCAIdxScoreParams {
    uint batchRows;
    uint rowOffset;
    uint pos0;
    uint compressRatio;
    uint indexHeads;
    uint indexHeadDim;
    uint scoreStride;
    uint candStride;
    uint blockSize;
    uint maxCols;
};

struct HCAIdxTopKParams {
    uint batchRows;
    uint rowOffset;
    uint pos0;
    uint compressRatio;
    uint scoreStride;
    uint outStride;
    uint candStride;
    uint topK;
    uint blockSize;
    uint mode; // 0 = L1 top-K, 1 = L1 candidate blocks (pin last), 2 = L2 top-K over candidates
};

static inline uint qw_idx_f32_to_sortable(float v) {
    const uint u = as_type<uint>(v);
    return ((u & 0x80000000u) != 0u) ? ~u : (u | 0x80000000u);
}

// 1. In-place GPT-J RoPE on indexQ[-ropeDim:] + weights_proj(ln1) * weightScale -> indexW.
// Grid: (indexHeads, T, 1), Threadgroup: (128, 1, 1).
kernel void qwg_hca_idx_prep(
    device half*                 indexQ      [[buffer(0)]],
    device const half*           ln1         [[buffer(1)]],
    device const half*           weightsProj [[buffer(2)]],
    device const float*          invFreq     [[buffer(3)]],
    device float*                indexW      [[buffer(4)]],
    constant HCAIdxPrepParams&   p           [[buffer(5)]],
    uint2                        tg          [[threadgroup_position_in_grid]],
    uint                         tid         [[thread_index_in_threadgroup]],
    uint                         sg          [[simdgroup_index_in_threadgroup]],
    uint                         lane        [[thread_index_in_simdgroup]]
) {
    const uint h = tg.x, t = tg.y;
    if (h >= p.indexHeads || t >= p.T) return;

    threadgroup float sgSum[4];
    device const half* xRow = ln1 + (size_t)t * p.hidden;
    device const half* wRow = weightsProj + (size_t)h * p.hidden;
    float acc = 0.0f;
    if ((p.hidden & 3u) == 0u) {
        const uint h4 = p.hidden >> 2u;
        device const half4* x4 = (device const half4*)xRow;
        device const half4* w4 = (device const half4*)wRow;
        for (uint i = tid; i < h4; i += 128u) {
            acc += dot(float4(x4[i]), float4(w4[i]));
        }
    } else {
        for (uint i = tid; i < p.hidden; i += 128u) {
            acc = fma(float(xRow[i]), float(wRow[i]), acc);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) sgSum[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        indexW[(size_t)t * p.indexHeads + h] = (sgSum[0] + sgSum[1] + sgSum[2] + sgSum[3]) * p.weightScale;
    }

    const bool useHadamard = (p.ropeDim & 0x80000000u) != 0u;
    const uint ropeDim = p.ropeDim & 0x7FFFFFFFu;
    const uint halfRope = ropeDim >> 1u;
    if (useHadamard && p.indexHeadDim == 128u) {
        threadgroup float shQ[128];
        device half* qRow = indexQ + ((size_t)t * p.indexHeads + h) * 128ul;
        shQ[tid] = float(qRow[tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < halfRope) {
            const uint base = 128u - ropeDim + 2u * tid;
            const float even = shQ[base], odd = shQ[base + 1u];
            const float ang = float(p.pos0 + t) * invFreq[tid];
            const float c = cos(ang) * p.mscale, s = sin(ang) * p.mscale;
            shQ[base] = even * c - odd * s;
            shQ[base + 1u] = odd * c + even * s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint c4 = lane * 4u;
            float4 v = float4(shQ[c4], shQ[c4 + 1u], shQ[c4 + 2u], shQ[c4 + 3u]);
            v = qw_mzf_fwht128_ortho(v, lane);
            *(device half4*)(qRow + c4) = half4(v);
        }
    } else if (tid < halfRope) {
        const uint nope = p.indexHeadDim - ropeDim;
        device half* qh = indexQ + ((size_t)t * p.indexHeads + h) * p.indexHeadDim + nope + 2u * tid;
        const float even = float(qh[0]), odd = float(qh[1]);
        const float ang = float(p.pos0 + t) * invFreq[tid];
        const float c = cos(ang) * p.mscale, s = sin(ang) * p.mscale;
        qh[0] = half(even * c - odd * s);
        qh[1] = half(odd * c + even * s);
    }
}

static inline float qw_idx_dot_score(
    device const half* qToken,
    device const float* wToken,
    device const half* kRow,
    uint idxH,
    uint idxD,
    uint lane
) {
    float score = 0.0f;
    if (idxD == 128u) {
        const float4 k4 = float4(*(device const half4*)(kRow + lane * 4u));
        for (uint h = 0u; h < idxH; ++h) {
            const float4 q4 = float4(*(device const half4*)(qToken + (size_t)h * 128u + lane * 4u));
            const float d = simd_sum(dot(q4, k4));
            if (d > 0.0f) score = fma(d, wToken[h], score);
        }
    } else {
        const uint d4 = idxD >> 2u;
        for (uint h = 0u; h < idxH; ++h) {
            device const half4* q4p = (device const half4*)(qToken + (size_t)h * idxD);
            device const half4* k4p = (device const half4*)kRow;
            float d = 0.0f;
            for (uint i = lane; i < d4; i += 32u) d += dot(float4(q4p[i]), float4(k4p[i]));
            d = simd_sum(d);
            if (d > 0.0f) score = fma(d, wToken[h], score);
        }
    }
    return score;
}

// 2. Level-1 full scoring: scores[tLocal, s] = sum_h relu(q[t,h] . k[s]) * w[t,h].
// Grid: ((maxCols + 3) / 4, batchRows, 1), Threadgroup: (128, 1, 1).
kernel void qwg_hca_idx_score_l1(
    device const half*           indexQ  [[buffer(0)]],
    device const float*          indexW  [[buffer(1)]],
    device const half*           indexK  [[buffer(2)]],
    device float*                scores  [[buffer(3)]],
    constant HCAIdxScoreParams&  p       [[buffer(4)]],
    uint2                        tg      [[threadgroup_position_in_grid]],
    uint                         sg      [[simdgroup_index_in_threadgroup]],
    uint                         lane    [[thread_index_in_simdgroup]]
) {
    const uint s = tg.x * 4u + sg, tLocal = tg.y;
    if (s >= p.maxCols || tLocal >= p.batchRows) return;
    const uint t = p.rowOffset + tLocal;
    const uint compLen = (p.pos0 + t + 1u) / p.compressRatio;
    if (s >= compLen) {
        if (lane == 0u) scores[(size_t)tLocal * p.scoreStride + s] = -INFINITY;
        return;
    }
    device const half* qTok = indexQ + (size_t)t * p.indexHeads * p.indexHeadDim;
    device const float* wTok = indexW + (size_t)t * p.indexHeads;
    device const half* kRow = indexK + (size_t)s * p.indexHeadDim;
    const float sc = qw_idx_dot_score(qTok, wTok, kRow, p.indexHeads, p.indexHeadDim, lane);
    if (lane == 0u) scores[(size_t)tLocal * p.scoreStride + s] = sc;
}

// 3. Level-2 candidate-only scoring over candidate blocks published by candidateSourceLayer.
// Grid: ((maxCandSlots + 3) / 4, batchRows, 1), Threadgroup: (128, 1, 1).
kernel void qwg_hca_idx_score_l2(
    device const half*           indexQ         [[buffer(0)]],
    device const float*          indexW         [[buffer(1)]],
    device const half*           indexK         [[buffer(2)]],
    device const int*            candBlocks     [[buffer(3)]],
    device const int*            candBlockCount [[buffer(4)]],
    device float*                scores         [[buffer(5)]],
    constant HCAIdxScoreParams&  p              [[buffer(6)]],
    uint2                        tg             [[threadgroup_position_in_grid]],
    uint                         sg             [[simdgroup_index_in_threadgroup]],
    uint                         lane           [[thread_index_in_simdgroup]]
) {
    const uint j = tg.x * 4u + sg, tLocal = tg.y;
    if (j >= p.maxCols || tLocal >= p.batchRows) return;
    const uint t = p.rowOffset + tLocal;
    const uint nBlocks = uint(max(0, candBlockCount[t]));
    const uint bi = j / p.blockSize, inB = j - bi * p.blockSize;
    const uint compLen = (p.pos0 + t + 1u) / p.compressRatio;
    if (bi >= nBlocks) {
        if (lane == 0u) scores[(size_t)tLocal * p.scoreStride + j] = -INFINITY;
        return;
    }
    const uint s = uint(candBlocks[(size_t)t * p.candStride + bi]) * p.blockSize + inB;
    if (s >= compLen) {
        if (lane == 0u) scores[(size_t)tLocal * p.scoreStride + j] = -INFINITY;
        return;
    }
    device const half* qTok = indexQ + (size_t)t * p.indexHeads * p.indexHeadDim;
    device const float* wTok = indexW + (size_t)t * p.indexHeads;
    device const half* kRow = indexK + (size_t)s * p.indexHeadDim;
    const float sc = qw_idx_dot_score(qTok, wTok, kRow, p.indexHeads, p.indexHeadDim, lane);
    if (lane == 0u) scores[(size_t)tLocal * p.scoreStride + j] = sc;
}

static inline float qw_idx_eval_item(
    device const float* rowScores,
    uint i,
    uint compLen,
    uint blockSize,
    uint numBlocks,
    uint mode,
    thread bool& valid
) {
    if (mode == 1u) {
        if (i == numBlocks - 1u) { valid = true; return INFINITY; }
        const uint s0 = i * blockSize, s1 = min(s0 + blockSize, compLen);
        float mx = -INFINITY;
        for (uint s = s0; s < s1; ++s) mx = max(mx, rowScores[s]);
        valid = (mx > -1e37f) && !isnan(mx);
        return mx;
    }
    const float v = rowScores[i];
    valid = (v > -1e37f) && !isnan(v);
    return v;
}

// 4. Deterministic 4-pass MSB radix top-K (ascending index output, lower-index tie break).
// Grid: (batchRows, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwg_hca_idx_topk(
    device const float*          scores         [[buffer(0)]],
    device const int*            candBlocks     [[buffer(1)]],
    device const int*            candBlockCount [[buffer(2)]],
    device int*                  outList        [[buffer(3)]],
    device int*                  outCount       [[buffer(4)]],
    constant HCAIdxTopKParams&   p              [[buffer(5)]],
    uint                         tLocal         [[threadgroup_position_in_grid]],
    uint                         tid            [[thread_index_in_threadgroup]],
    uint                         sg             [[simdgroup_index_in_threadgroup]],
    uint                         lane           [[thread_index_in_simdgroup]]
) {
    if (tLocal >= p.batchRows) return;
    const uint t = p.rowOffset + tLocal;
    const uint compLen = (p.pos0 + t + 1u) / p.compressRatio;
    const uint numBlocks = (compLen > 0u && p.blockSize > 0u) ? ((compLen + p.blockSize - 1u) / p.blockSize) : 0u;
    const uint N = (p.mode == 0u) ? compLen
        : ((p.mode == 1u) ? numBlocks : (uint(max(0, candBlockCount[t])) * p.blockSize));
    if (compLen == 0u || N == 0u || p.topK == 0u) {
        if (tid == 0u) outCount[t] = 0;
        return;
    }

    device const float* rowScores = scores + (size_t)tLocal * p.scoreStride;
    device const int* rowCand = candBlocks + (size_t)t * p.candStride;
    device int* dstList = outList + (size_t)t * p.outStride;

    threadgroup atomic_uint hist[256];
    threadgroup uint sgTot[8];
    threadgroup uint sgBase[8];
    threadgroup uint shPrefixVal;
    threadgroup uint shPrefixMask;
    threadgroup uint shRem;
    threadgroup uint shValidTot;
    if (tid == 0u) shValidTot = 0u;

    // Count valid items first (handles short contexts and Mode-2 partial last block).
    uint myValid = 0u;
    for (uint i = tid; i < N; i += 256u) {
        bool ok = false;
        (void)qw_idx_eval_item(rowScores, i, compLen, p.blockSize, numBlocks, p.mode, ok);
        if (ok) myValid += 1u;
    }
    myValid = simd_sum(myValid);
    if (lane == 0u) sgTot[sg] = myValid;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint tot = 0u;
        for (uint s = 0u; s < 8u; ++s) tot += sgTot[s];
        shValidTot = tot;
        shPrefixVal = 0u;
        shPrefixMask = 0u;
        shRem = min(p.topK, tot);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint validTot = shValidTot;
    const uint K = min(p.topK, validTot);
    if (K == 0u) {
        if (tid == 0u) outCount[t] = 0;
        return;
    }

    const bool takeAll = (validTot <= K);
    if (!takeAll) {
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint shift = 24u - 8u * pass;
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint pVal = shPrefixVal, pMask = shPrefixMask;
            for (uint i = tid; i < N; i += 256u) {
                bool ok = false;
                const float v = qw_idx_eval_item(rowScores, i, compLen, p.blockSize, numBlocks, p.mode, ok);
                if (ok) {
                    const uint key = qw_idx_f32_to_sortable(v);
                    if ((key & pMask) == pVal) {
                        atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint rem = shRem;
                uint chosen = 0u;
                for (int b = 255; b >= 0; --b) {
                    const uint c = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
                    if (rem <= c) { chosen = uint(b); break; }
                    rem -= c;
                }
                shPrefixVal = pVal | (chosen << shift);
                shPrefixMask = pMask | (0xFFu << shift);
                shRem = rem;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint threshKey = shPrefixVal;
    const uint tiesNeeded = shRem;
    uint eqSoFar = 0u, outSoFar = 0u;
    for (uint base = 0u; base < N; base += 256u) {
        const uint i = base + tid;
        bool ok = false;
        uint key = 0u;
        if (i < N) {
            const float v = qw_idx_eval_item(rowScores, i, compLen, p.blockSize, numBlocks, p.mode, ok);
            if (ok) key = qw_idx_f32_to_sortable(v);
        }
        const bool isGt = ok && (takeAll || (key > threshKey));
        const bool isEq = ok && !takeAll && (key == threshKey);

        const uint eqInSg = simd_prefix_exclusive_sum(isEq ? 1u : 0u);
        const uint eqSgSum = simd_sum(isEq ? 1u : 0u);
        if (lane == 0u) sgTot[sg] = eqSgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane == 0u) {
            uint a = 0u;
            for (uint s = 0u; s < 8u; ++s) { sgBase[s] = a; a += sgTot[s]; }
            sgTot[0] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint eqRank = sgBase[sg] + eqInSg;
        const uint chunkEqTot = sgTot[0];

        const bool pick = isGt || (isEq && (eqSoFar + eqRank < tiesNeeded));
        const uint pkInSg = simd_prefix_exclusive_sum(pick ? 1u : 0u);
        const uint pkSgSum = simd_sum(pick ? 1u : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) sgTot[sg] = pkSgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane == 0u) {
            uint a = 0u;
            for (uint s = 0u; s < 8u; ++s) { sgBase[s] = a; a += sgTot[s]; }
            sgTot[0] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pick) {
            const uint outPos = outSoFar + sgBase[sg] + pkInSg;
            int mapped = int(i);
            if (p.mode == 2u) {
                const uint bi = i / p.blockSize, inB = i - bi * p.blockSize;
                mapped = rowCand[bi] * int(p.blockSize) + int(inB);
            }
            dstList[outPos] = mapped;
        }
        eqSoFar += chunkEqTot;
        outSoFar += sgTot[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) outCount[t] = int(outSoFar);
}
