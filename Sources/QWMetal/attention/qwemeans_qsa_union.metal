// qwemeans_qsa_union.metal — 0-ULP M-row tiled QSA coarse centroid scoring and
// exact pairwise (G=2) union block merging for long-context speculative verify (M = 2..8).
#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_emeans_coarse.metalh"
using namespace metal;

// 1. 0-ULP FP32 M-row (<= 8) tiled coarse centroid scoring for QSA (8 KiB TG SRAM = 6 TGs/core).
// Streams each centroid once across 64-dim chunks and unions TG histogram with Q staging.
kernel void qwg_emeans_qsa_score_coarse_fp32_tiled(device const float*       idxQ         [[buffer(0)]],
                                                   device const half*        centroids    [[buffer(1)]],
                                                   device const ushort2*     clusterSpans [[buffer(2)]],
                                                   device uint*              cScore       [[buffer(3)]],
                                                   device atomic_uint*       uHist        [[buffer(4)]],
                                                   constant EmeansSelParams& p            [[buffer(5)]],
                                                   uint2 tg  [[threadgroup_position_in_grid]],
                                                   uint  tid [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 8u;
    const uint unitBase = tg.y * BM;
    if (unitBase >= p.T) return;
    const uint numRows = min(BM, p.T - unitBase);
    uint rowClusters[BM];
    uint maxClusters = 0u;
    #pragma unroll
    for (uint r = 0u; r < BM; r++) {
        if (r < numRows) {
            const EmeansSelGeom gr = emeans_sel_geom(p, unitBase + r);
            rowClusters[r] = gr.dense ? 0u : gr.numClusters;
            maxClusters = max(maxClusters, rowClusters[r]);
        } else {
            rowClusters[r] = 0u;
        }
    }
    if (tg.x * 256u >= maxClusters) return;

    const uint DI = (p.indexDim > 0u) ? p.indexDim : 128u;
    const uint NI = (p.idxHeads > 0u) ? p.idxHeads : 4u;
    const uint b = tg.x * 256u + tid;
    const uint spanCnt = (b < maxClusters) ? uint(clusterSpans[b].y) : 0u;
    const bool validC = (spanCnt > 0u);

    threadgroup union {
        float qs[BM * 256u];
        atomic_uint hist[BM][256u];
    } tgMem;

    float score[BM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (NI == 4u && (DI & 63u) == 0u) {
        float dot0[BM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float dot1[BM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float dot2[BM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float dot3[BM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const uint totalElems = numRows * 256u;
        for (uint dOff = 0u; dOff < DI; dOff += 64u) {
            for (uint i = tid; i < totalElems; i += 256u) {
                const uint rh = i >> 6u;
                const uint d  = i & 63u;
                const uint r  = rh >> 2u;
                const uint h  = rh & 3u;
                const EmeansSelGeom gr = emeans_sel_geom(p, unitBase + r);
                tgMem.qs[i] = idxQ[(uint64_t(gr.qRow) * 4u + h) * DI + dOff + d];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (validC) {
                device const half4* cb = (device const half4*)(centroids + uint64_t(b) * DI + dOff);
                for (uint d4 = 0u; d4 < 16u; d4++) {
                    const float4 cv = float4(cb[d4]);
                    #pragma unroll
                    for (uint r = 0u; r < BM; r++) {
                        if (r < numRows) {
                            const threadgroup float4* qr = (threadgroup const float4*)(tgMem.qs + (r << 8u));
                            const float4 q0 = qr[d4];
                            const float4 q1 = qr[16u + d4];
                            const float4 q2 = qr[32u + d4];
                            const float4 q3 = qr[48u + d4];
                            dot0[r] += q0.x * cv.x + q0.y * cv.y + q0.z * cv.z + q0.w * cv.w;
                            dot1[r] += q1.x * cv.x + q1.y * cv.y + q1.z * cv.z + q1.w * cv.w;
                            dot2[r] += q2.x * cv.x + q2.y * cv.y + q2.z * cv.z + q2.w * cv.w;
                            dot3[r] += q3.x * cv.x + q3.y * cv.y + q3.z * cv.z + q3.w * cv.w;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint r = 0u; r < BM; r++) {
            score[r] = max(dot0[r], 0.0f) + max(dot1[r], 0.0f) + max(dot2[r], 0.0f) + max(dot3[r], 0.0f);
        }
    } else {
        const uint dim4 = DI >> 2u;
        for (uint h = 0u; h < NI; h++) {
            for (uint i = tid; i < numRows * DI; i += 256u) {
                const uint r = i / DI;
                const uint d = i - r * DI;
                const EmeansSelGeom gr = emeans_sel_geom(p, unitBase + r);
                tgMem.qs[i] = idxQ[(uint64_t(gr.qRow) * NI + h) * DI + d];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (validC) {
                device const half4* cb = (device const half4*)(centroids + uint64_t(b) * DI);
                float dot[BM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (uint d4 = 0u; d4 < dim4; d4++) {
                    const float4 cv = float4(cb[d4]);
                    #pragma unroll
                    for (uint r = 0u; r < BM; r++) {
                        if (r < numRows) {
                            const float4 qv = ((threadgroup const float4*)(tgMem.qs + r * DI))[d4];
                            dot[r] += qv.x * cv.x + qv.y * cv.y + qv.z * cv.z + qv.w * cv.w;
                        }
                    }
                }
                #pragma unroll
                for (uint r = 0u; r < BM; r++) {
                    score[r] += max(dot[r], 0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (uint r = 0u; r < BM; r++) {
        if (r < numRows) atomic_store_explicit(&tgMem.hist[r][tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float invSqrtD = rsqrt(float(DI));
    #pragma unroll
    for (uint r = 0u; r < BM; r++) {
        if (r < numRows && b < rowClusters[r]) {
            const uint u = validC ? emeans_nonzero_score_u32(score[r] * invSqrtD) : 0u;
            cScore[uint64_t(unitBase + r) * p.clusterStride + b] = u;
            if (validC) {
                atomic_fetch_add_explicit(&tgMem.hist[r][(u >> 24u) & 0xFFu], spanCnt, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint r = 0u; r < BM; r++) {
        if (r < numRows && rowClusters[r] > 0u) {
            const uint c = atomic_load_explicit(&tgMem.hist[r][tid], memory_order_relaxed);
            if (c != 0u) atomic_fetch_add_explicit(&uHist[(unitBase + r) * 512u + tid], c, memory_order_relaxed);
        }
    }
}

// 2. Parallel exact pairwise (G=2) union merge for QSA speculative verify (M = 2..8).
// Outputs packed uint32 entries (blk | (mask << 30u)) with stride 1026 per row pair.
kernel void qwg_qsa_union_merge_g2(device const int* list        [[buffer(0)]],
                                   device uint*      unionPacked [[buffer(1)]],
                                   device uint*      unionCnt    [[buffer(2)]],
                                   constant uint&    T           [[buffer(3)]],
                                   constant uint&    pos0        [[buffer(4)]],
                                   uint tg  [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TOPK = 512u, STRIDE = 1026u;
    const uint r0 = tg * 2u;
    if (r0 >= T) return;
    const uint r1 = r0 + 1u;
    const bool has1 = (r1 < T);
    const uint sg = tid >> 5u, lane = tid & 31u;

    threadgroup uint aBlk[513], bBlk[513], mBlk[1026];
    threadgroup uint sgSum[8];

    const uint pq0 = pos0 + r0;
    const uint comp0 = (pq0 + 1u) >> 2u;
    const bool tail0 = ((pq0 + 1u) & 3u) != 0u;
    const uint lenA = TOPK + (tail0 ? 1u : 0u);
    for (uint i = tid; i < TOPK; i += 256u) aBlk[i] = uint(list[r0 * TOPK + i]) | (1u << 30u);
    if (tail0 && tid == 0u) aBlk[TOPK] = comp0 | (1u << 30u);

    uint lenB = 0u;
    if (has1) {
        const uint pq1 = pos0 + r1;
        const uint comp1 = (pq1 + 1u) >> 2u;
        const bool tail1 = ((pq1 + 1u) & 3u) != 0u;
        lenB = TOPK + (tail1 ? 1u : 0u);
        for (uint i = tid; i < TOPK; i += 256u) bBlk[i] = uint(list[r1 * TOPK + i]) | (2u << 30u);
        if (tail1 && tid == 0u) bBlk[TOPK] = comp1 | (2u << 30u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint* dstPacked = unionPacked + tg * STRIDE;
    if (!has1) {
        for (uint i = tid; i < lenA; i += 256u) dstPacked[i] = aBlk[i];
        if (tid == 0u) unionCnt[tg] = lenA;
        return;
    }
    const uint total = lenA + lenB;
    const uint elemsPerT = (total + 255u) >> 8u;
    const uint k0 = min(total, tid * elemsPerT);
    const uint k1 = min(total, k0 + elemsPerT);
    uint lo = (k0 > lenB) ? (k0 - lenB) : 0u;
    uint hi = min(k0, lenA);
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1u;
        const uint j = k0 - mid;
        if ((aBlk[mid] & 0x3FFFFFFFu) <= (bBlk[j - 1u] & 0x3FFFFFFFu)) lo = mid + 1u;
        else hi = mid;
    }
    uint i = lo, j = k0 - lo;
    for (uint k = k0; k < k1; ++k) {
        const bool takeA = (i < lenA) && (j >= lenB || (aBlk[i] & 0x3FFFFFFFu) <= (bBlk[j] & 0x3FFFFFFFu));
        mBlk[k] = takeA ? aBlk[i++] : bBlk[j++];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint myKeep = 0u;
    for (uint k = k0; k < k1; ++k) {
        if (!(k > 0u && (mBlk[k] & 0x3FFFFFFFu) == (mBlk[k - 1u] & 0x3FFFFFFFu))) myKeep++;
    }
    const uint sgPref = simd_prefix_exclusive_sum(myKeep);
    const uint sgTot = simd_sum(myKeep);
    if (lane == 0u) sgSum[sg] = sgTot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint dst = sgPref;
    for (uint s = 0u; s < sg; ++s) dst += sgSum[s];
    for (uint k = k0; k < k1; ++k) {
        const uint entry = mBlk[k];
        const uint blk = entry & 0x3FFFFFFFu;
        if (k > 0u && blk == (mBlk[k - 1u] & 0x3FFFFFFFu)) continue;
        uint msk = entry >> 30u;
        if (k + 1u < total && (mBlk[k + 1u] & 0x3FFFFFFFu) == blk) msk |= (mBlk[k + 1u] >> 30u);
        dstPacked[dst++] = blk | (msk << 30u);
    }
    if (tid == 0u) {
        uint tot = 0u;
        for (uint s = 0u; s < 8u; ++s) tot += sgSum[s];
        unionCnt[tg] = tot;
    }
}
