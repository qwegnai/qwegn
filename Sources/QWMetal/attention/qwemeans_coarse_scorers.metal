// qwemeans_coarse_scorers.metal — Subsystem-specific coarse centroid, candidate pool,
// and exact flat overflow-fallback kernels for LSA, Flash-Next QSA, and NoPE MLA.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "../include/qw_emeans_coarse.metalh"
using namespace metal;

struct EmeansFallbackTG {
    uint        hist[256];
    uint        scanSum[8];
    uint        greaterAccum;
    uint        chosenBin;
    uint        sgTotal;
    uint        keep[2048];
    atomic_uint gtSlot;
};

template <typename ScoreFn>
static inline void emeans_run_flat_fallback(device int*                  blockList,
                                            device uint*                 blockCount,
                                            device uint*                 candState,
                                            constant EmeansSelParams&    p,
                                            const EmeansSelGeom          g,
                                            threadgroup EmeansFallbackTG& s,
                                            uint                         unit,
                                            uint                         tid,
                                            ScoreFn                      scoreFn) {
    constexpr uint MAX_KEEP = 2048u;
    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint nCand = g.numMiddle;
    const uint kTarget = min(min(g.kEff, nCand), MAX_KEEP);
    device int* outRow = blockList + uint64_t(g.qRow) * p.listStride;

    uint nPow2 = 256u;
    while (nPow2 < kTarget) nPow2 <<= 1u;
    for (uint i = tid; i < nPow2; i += 256u) s.keep[i] = 0xFFFFFFFFu;
    if (tid == 0u) {
        s.greaterAccum = 0u; s.chosenBin = 0u; s.sgTotal = 0u;
        atomic_store_explicit(&s.gtSlot, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (kTarget > 0u) {
        uint threshU = 0u, mask = 0u;
        for (uint pass = 0u; pass < 4u; pass++) {
            const uint shift = 24u - (pass << 3u);
            s.hist[tid] = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < nCand; i += 256u) {
                const uint u = scoreFn(g.minPool + i);
                if ((u & mask) == threshU) {
                    atomic_fetch_add_explicit((threadgroup atomic_uint*)&s.hist[(u >> shift) & 0xFFu], 1u,
                                              memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            emeans_pick_radix_bin(s.hist, s.scanSum, s.greaterAccum, s.chosenBin, s.sgTotal, kTarget,
                                  pass == 3u, tid, sg, lane);
            threshU |= (s.chosenBin << shift);
            mask |= (0xFFu << shift);
        }

        const uint needTies = kTarget - s.greaterAccum;
        const uint totalAtOrAbove = s.sgTotal;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint minTiePool = 0u;
        if (totalAtOrAbove > kTarget && needTies > 0u) {
            if (tid == 0u) s.greaterAccum = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tieMask = 0u;
            for (uint p2 = 0u; p2 < 3u; p2++) {
                const uint sh2 = 16u - (p2 << 3u);
                s.hist[tid] = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < nCand; i += 256u) {
                    const uint m = g.minPool + i;
                    if (scoreFn(m) == threshU && (m & tieMask) == minTiePool) {
                        atomic_fetch_add_explicit((threadgroup atomic_uint*)&s.hist[(m >> sh2) & 0xFFu], 1u,
                                                  memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                emeans_pick_radix_bin(s.hist, s.scanSum, s.greaterAccum, s.chosenBin, s.sgTotal, needTies,
                                      p2 == 2u, tid, sg, lane);
                minTiePool |= (s.chosenBin << sh2);
                tieMask |= (0xFFu << sh2);
            }
        }

        for (uint i = tid; i < nCand; i += 256u) {
            const uint m = g.minPool + i;
            const uint u = scoreFn(m);
            if (u > threshU || (u == threshU && needTies > 0u && m >= minTiePool)) {
                const uint sl = atomic_fetch_add_explicit(&s.gtSlot, 1u, memory_order_relaxed);
                if (sl < kTarget) s.keep[sl] = m;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    emeans_sort_and_emit(outRow, blockCount, p, g, s.keep, kTarget, nPow2, tid);
    if (tid < 2u) candState[unit * 2u + tid] = 0u;
}

METAL_FUNC float emeans_lsa_dot_pool(threadgroup const float* qShared,
                                     device const void*       pooled,
                                     uint64_t                 polarRmsOff,
                                     uint                     poolIdx,
                                     uint                     dLim,
                                     uint                     rawDim) {
    if ((dLim & 3u) == 0u && (rawDim & 3u) == 0u) {
        threadgroup const float4* q4 = (threadgroup const float4*)qShared;
        float dotAcc = 0.0f;
        if (polarRmsOff == 0ul) {
            device const half4* h4 = (device const half4*)(((device const half*)pooled) + uint64_t(poolIdx) * rawDim);
            for (uint d4 = 0u; d4 < (dLim >> 2u); d4++) dotAcc += dot(q4[d4], float4(h4[d4]));
            return dotAcc;
        }
        const float rms = emeans_pool_rms(pooled, polarRmsOff, poolIdx);
        for (uint d4 = 0u; d4 < (dLim >> 2u); d4++) {
            dotAcc += dot(q4[d4], emeans_read_pool_f4(pooled, polarRmsOff, poolIdx, d4, rawDim, 1.0f));
        }
        return dotAcc * rms;
    }
    float dotAcc = 0.0f;
    for (uint d = 0u; d < dLim; d++) {
        dotAcc = fma(qShared[d], emeans_read_pool_elem(pooled, polarRmsOff, poolIdx, d, rawDim), dotAcc);
    }
    return dotAcc;
}

// 1a. Coarse centroid scoring for LSA (cosine similarity).
kernel void qwg_emeans_lsa_score_coarse(device const half*        qIdx         [[buffer(0)]],
                                        device const half*        centroids    [[buffer(1)]],
                                        device const ushort2*     clusterSpans [[buffer(2)]],
                                        device uint*              cScore       [[buffer(3)]],
                                        device atomic_uint*       uHist        [[buffer(4)]],
                                        constant EmeansSelParams& p            [[buffer(5)]],
                                        uint2 tg  [[threadgroup_position_in_grid]],
                                        uint  tid [[thread_index_in_threadgroup]]) {
    const uint unit = tg.y;
    if (unit >= p.T) return;
    const EmeansSelGeom g = emeans_sel_geom(p, unit);
    if (g.dense || tg.x * 256u >= g.numClusters) return;
    alignas(16) threadgroup float qShared[128];
    threadgroup atomic_uint hist[256];
    const uint rawDim = p.indexDim & 0x1FFu;
    const uint dLim = min(rawDim, 128u);
    if (tid < dLim) qShared[tid] = float(qIdx[uint64_t(g.qRow) * rawDim + tid]);
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b = tg.x * 256u + tid;
    if (b < g.numClusters) {
        const uint spanCnt = uint(clusterSpans[b].y);
        uint u = 0u;
        if (spanCnt > 0u) {
            const float dot = emeans_lsa_dot_pool(qShared, centroids, 0ul, b, dLim, rawDim);
            u = emeans_nonzero_score_u32(dot);
            atomic_fetch_add_explicit(&hist[(u >> 24u) & 0xFFu], spanCnt, memory_order_relaxed);
        }
        cScore[uint64_t(unit) * p.clusterStride + b] = u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = atomic_load_explicit(&hist[tid], memory_order_relaxed);
    if (c != 0u) atomic_fetch_add_explicit(&uHist[unit * 512u + tid], c, memory_order_relaxed);
}

// 1b. Dense coalesced candidate scoring for LSA (cosine similarity, FP16 or Split-SoA Polar-LM4).
kernel void qwg_emeans_lsa_score_cands(device const half*        qIdx      [[buffer(0)]],
                                       device const half*        pooled    [[buffer(1)]],
                                       device const uint*        candState [[buffer(2)]],
                                       device const uint*        candPools [[buffer(3)]],
                                       device uint*              candU     [[buffer(4)]],
                                       constant EmeansSelParams& p         [[buffer(5)]],
                                       uint2 tg  [[threadgroup_position_in_grid]],
                                       uint  tid [[thread_index_in_threadgroup]]) {
    const uint unit = tg.y;
    if (unit >= p.T) return;
    const EmeansSelGeom g = emeans_sel_geom(p, unit);
    if (g.dense) return;
    const bool flatContig = (p.probeClusters == 0u && g.numMiddle <= p.candCap);
    if (!flatContig && candState[unit * 2u + 1u] != 0u) return;
    const uint nCand = flatContig ? g.numMiddle : min(candState[unit * 2u], p.candCap);
    const uint idx = tg.x * 256u + tid;
    if (tg.x * 256u >= nCand) return;
    alignas(16) threadgroup float qShared[128];
    const uint rawDim = p.indexDim & 0x1FFu;
    const uint dLim = min(rawDim, 128u);
    if (tid < dLim) qShared[tid] = float(qIdx[uint64_t(g.qRow) * rawDim + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (idx < nCand) {
        const uint m = flatContig ? (g.minPool + idx) : candPools[uint64_t(unit) * p.candCap + idx];
        const uint64_t polarRmsOff = emeans_polar_rms_byte_off(p.flags);
        const float dot = emeans_lsa_dot_pool(qShared, pooled, polarRmsOff, m, dLim, rawDim);
        candU[uint64_t(unit) * p.candCap + idx] = emeans_float_to_u32(dot);
    }
}

// 1c. Exact flat overflow fallback for LSA (FP16 or Split-SoA Polar-LM4).
kernel void qwg_emeans_lsa_flat_fallback(device const half*        qIdx       [[buffer(0)]],
                                         device const half*        pooled     [[buffer(1)]],
                                         device uint*              candState  [[buffer(2)]],
                                         device int*               blockList  [[buffer(3)]],
                                         device uint*              blockCount [[buffer(4)]],
                                         constant EmeansSelParams& p          [[buffer(5)]],
                                         uint unit [[threadgroup_position_in_grid]],
                                         uint tid  [[thread_index_in_threadgroup]]) {
    if (unit >= p.T) return;
    const EmeansSelGeom g = emeans_sel_geom(p, unit);
    if (g.dense) return;
    const bool forceFlat = (p.probeClusters == 0u && g.numMiddle > p.candCap);
    if (!forceFlat && candState[unit * 2u + 1u] == 0u) return;
    alignas(16) threadgroup float qShared[128];
    threadgroup EmeansFallbackTG fb;
    const uint rawDim = p.indexDim & 0x1FFu;
    const uint dLim = min(rawDim, 128u);
    if (tid < dLim) qShared[tid] = float(qIdx[uint64_t(g.qRow) * rawDim + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint64_t polarRmsOff = emeans_polar_rms_byte_off(p.flags);

    emeans_run_flat_fallback(blockList, blockCount, candState, p, g, fb, unit, tid, [&](uint m) -> uint {
        const float dot = emeans_lsa_dot_pool(qShared, pooled, polarRmsOff, m, dLim, rawDim);
        return emeans_float_to_u32(dot);
    });
}

template <typename QPtr>
static inline float emeans_qsa_relu_dot_any(QPtr qBase, device const void* pooled, uint64_t polarRmsByteOff, uint poolIdx, uint heads, uint dim4) {
    const uint indexDim = dim4 << 2u;
    if (heads == 4u) {
        QPtr q0 = qBase, q1 = qBase + dim4, q2 = qBase + 2u * dim4, q3 = qBase + 3u * dim4;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint d4 = 0u; d4 < dim4; d4++) {
            const float4 cv = float4(emeans_read_pool_vec4(pooled, polarRmsByteOff, poolIdx, d4, indexDim));
            const float4 v0 = q0[d4], v1 = q1[d4], v2 = q2[d4], v3 = q3[d4];
            d0 += v0.x * cv.x + v0.y * cv.y + v0.z * cv.z + v0.w * cv.w;
            d1 += v1.x * cv.x + v1.y * cv.y + v1.z * cv.z + v1.w * cv.w;
            d2 += v2.x * cv.x + v2.y * cv.y + v2.z * cv.z + v2.w * cv.w;
            d3 += v3.x * cv.x + v3.y * cv.y + v3.z * cv.z + v3.w * cv.w;
        }
        return max(d0, 0.0f) + max(d1, 0.0f) + max(d2, 0.0f) + max(d3, 0.0f);
    }
    float sumReLU = 0.0f;
    for (uint h = 0u; h < heads; h++) {
        QPtr qh = qBase + h * dim4;
        float dot = 0.0f;
        for (uint d4 = 0u; d4 < dim4; d4++) {
            const float4 qv = qh[d4];
            const float4 cv = float4(emeans_read_pool_vec4(pooled, polarRmsByteOff, poolIdx, d4, indexDim));
            dot += qv.x * cv.x + qv.y * cv.y + qv.z * cv.z + qv.w * cv.w;
        }
        sumReLU += max(dot, 0.0f);
    }
    return sumReLU;
}

// 2a. Coarse centroid scoring for Flash-Next QSA (general NI heads, DI <= 256).
kernel void qwg_emeans_qsa_score_coarse(device const float*       idxQ         [[buffer(0)]],
                                        device const half*        centroids    [[buffer(1)]],
                                        device const ushort2*     clusterSpans [[buffer(2)]],
                                        device uint*              cScore       [[buffer(3)]],
                                        device atomic_uint*       uHist        [[buffer(4)]],
                                        constant EmeansSelParams& p            [[buffer(5)]],
                                        uint2 tg  [[threadgroup_position_in_grid]],
                                        uint  tid [[thread_index_in_threadgroup]]) {
    const uint unit = tg.y;
    if (unit >= p.T) return;
    const EmeansSelGeom g = emeans_sel_geom(p, unit);
    if (g.dense || tg.x * 256u >= g.numClusters) return;
    const uint DI = (p.indexDim > 0u) ? p.indexDim : 128u;
    const uint NI = (p.idxHeads > 0u) ? p.idxHeads : 4u;
    const uint totalQ = NI * DI;
    constexpr uint MAX_Q_FLOATS = 2048u;
    const bool useTGQ = (totalQ <= MAX_Q_FLOATS);
    threadgroup float qs[MAX_Q_FLOATS];
    if (useTGQ) {
        for (uint i = tid; i < totalQ; i += 256u) qs[i] = idxQ[uint64_t(g.qRow) * totalQ + i];
    }
    threadgroup atomic_uint hist[256];
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b = tg.x * 256u + tid;
    if (b < g.numClusters) {
        const uint spanCnt = uint(clusterSpans[b].y);
        uint u = 0u;
        if (spanCnt > 0u) {
            const uint dim4 = DI >> 2u;
            const float sumReLU = useTGQ
                ? emeans_qsa_relu_dot_any((threadgroup const float4*)qs, centroids, 0ul, b, NI, dim4)
                : emeans_qsa_relu_dot_any((device const float4*)(idxQ + uint64_t(g.qRow) * totalQ), centroids, 0ul, b, NI, dim4);
            u = emeans_nonzero_score_u32(sumReLU * rsqrt(float(DI)));
            atomic_fetch_add_explicit(&hist[(u >> 24u) & 0xFFu], spanCnt, memory_order_relaxed);
        }
        cScore[uint64_t(unit) * p.clusterStride + b] = u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = atomic_load_explicit(&hist[tid], memory_order_relaxed);
    if (c != 0u) atomic_fetch_add_explicit(&uHist[unit * 512u + tid], c, memory_order_relaxed);
}

// 2b. Dense coalesced candidate scoring for Flash-Next QSA (general NI heads, DI <= 256).
kernel void qwg_emeans_qsa_score_cands(device const float*       idxQ      [[buffer(0)]],
                                       device const half*        pooled    [[buffer(1)]],
                                       device const uint*        candState [[buffer(2)]],
                                       device const uint*        candPools [[buffer(3)]],
                                       device uint*              candU     [[buffer(4)]],
                                       constant EmeansSelParams& p         [[buffer(5)]],
                                       uint2 tg  [[threadgroup_position_in_grid]],
                                       uint  tid [[thread_index_in_threadgroup]]) {
    const uint unit = tg.y;
    if (unit >= p.T) return;
    const EmeansSelGeom g = emeans_sel_geom(p, unit);
    if (g.dense) return;
    const bool flatContig = (p.probeClusters == 0u && g.numMiddle <= p.candCap);
    if (!flatContig && candState[unit * 2u + 1u] != 0u) return;
    const uint nCand = flatContig ? g.numMiddle : min(candState[unit * 2u], p.candCap);
    if (tg.x * 256u >= nCand) return;
    const uint DI = (p.indexDim > 0u) ? p.indexDim : 128u;
    const uint NI = (p.idxHeads > 0u) ? p.idxHeads : 4u;
    const uint totalQ = NI * DI;
    constexpr uint MAX_Q_FLOATS = 2048u;
    const bool useTGQ = (totalQ <= MAX_Q_FLOATS);
    threadgroup float qs[MAX_Q_FLOATS];
    if (useTGQ) {
        for (uint i = tid; i < totalQ; i += 256u) qs[i] = idxQ[uint64_t(g.qRow) * totalQ + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint idx = tg.x * 256u + tid;
    if (idx < nCand) {
        const uint m = flatContig ? (g.minPool + idx) : candPools[uint64_t(unit) * p.candCap + idx];
        const uint64_t polarRmsOff = emeans_polar_rms_byte_off(p.flags);
        const uint dim4 = DI >> 2u;
        const float sumReLU = useTGQ
            ? emeans_qsa_relu_dot_any((threadgroup const float4*)qs, pooled, polarRmsOff, m, NI, dim4)
            : emeans_qsa_relu_dot_any((device const float4*)(idxQ + uint64_t(g.qRow) * totalQ), pooled, polarRmsOff, m, NI, dim4);
        candU[uint64_t(unit) * p.candCap + idx] = emeans_float_to_u32(sumReLU * rsqrt(float(DI)));
    }
}

// 2c. Exact flat overflow fallback for Flash-Next QSA (general NI heads, DI <= 256).
kernel void qwg_emeans_qsa_flat_fallback(device const float*       idxQ       [[buffer(0)]],
                                         device const half*        pooled     [[buffer(1)]],
                                         device uint*              candState  [[buffer(2)]],
                                         device int*               blockList  [[buffer(3)]],
                                         device uint*              blockCount [[buffer(4)]],
                                         constant EmeansSelParams& p          [[buffer(5)]],
                                         uint unit [[threadgroup_position_in_grid]],
                                         uint tid  [[thread_index_in_threadgroup]]) {
    if (unit >= p.T) return;
    const EmeansSelGeom g = emeans_sel_geom(p, unit);
    if (g.dense) return;
    const bool forceFlat = (p.probeClusters == 0u && g.numMiddle > p.candCap);
    if (!forceFlat && candState[unit * 2u + 1u] == 0u) return;
    const uint DI = (p.indexDim > 0u) ? p.indexDim : 128u;
    const uint NI = (p.idxHeads > 0u) ? p.idxHeads : 4u;
    const uint totalQ = NI * DI;
    constexpr uint MAX_Q_FLOATS = 2048u;
    const bool useTGQ = (totalQ <= MAX_Q_FLOATS);
    threadgroup float qs[MAX_Q_FLOATS];
    threadgroup EmeansFallbackTG fb;
    if (useTGQ) {
        for (uint i = tid; i < totalQ; i += 256u) qs[i] = idxQ[uint64_t(g.qRow) * totalQ + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float scale = rsqrt(float(DI));
    const uint dim4 = DI >> 2u;
    const uint64_t polarRmsOff = emeans_polar_rms_byte_off(p.flags);

    emeans_run_flat_fallback(blockList, blockCount, candState, p, g, fb, unit, tid, [&](uint m) -> uint {
        const float sumReLU = useTGQ
            ? emeans_qsa_relu_dot_any((threadgroup const float4*)qs, pooled, polarRmsOff, m, NI, dim4)
            : emeans_qsa_relu_dot_any((device const float4*)(idxQ + uint64_t(g.qRow) * totalQ), pooled, polarRmsOff, m, NI, dim4);
        return emeans_float_to_u32(sumReLU * scale);
    });
}

// 3a. Coarse centroid scoring for MLA (32/64-head weighted ReLU via simdgroup 8x8 MMA).
kernel void qwg_emeans_mla_score_coarse(device const half*        mlaQFull     [[buffer(0)]],
                                        device const float*       idxWeights   [[buffer(1)]],
                                        device const half*        centroids    [[buffer(2)]],
                                        device const ushort2*     clusterSpans [[buffer(3)]],
                                        device uint*              cScore       [[buffer(4)]],
                                        device atomic_uint*       uHist        [[buffer(5)]],
                                        constant EmeansSelParams& p            [[buffer(6)]],
                                        uint2 tg   [[threadgroup_position_in_grid]],
                                        uint  tid  [[thread_index_in_threadgroup]],
                                        uint  sg   [[simdgroup_index_in_threadgroup]],
                                        uint  lane [[thread_index_in_simdgroup]]) {
    const uint unit = tg.y;
    if (unit >= p.T) return;
    const EmeansSelGeom g = emeans_sel_geom(p, unit);
    const uint c0 = tg.x * 64u;
    if (g.dense || c0 >= g.numClusters) return;
    constexpr uint HEADS = 32u, DIM = 128u, QS = DIM + 8u;
    threadgroup half  shQ[HEADS * QS];
    threadgroup float shW[HEADS];
    threadgroup float shS[8u * HEADS * 8u];
    threadgroup atomic_uint hist[256];

    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    device const half* qRow = mlaQFull + uint64_t(g.qRow) * (p.qChannels + p.idxHeads * p.indexDim) + p.qChannels;
    const uint nHeads = min(p.idxHeads, 64u);
    const uint cBase = c0 + sg * 8u;
    const float scale = rsqrt(float(DIM));
    const uint pc = lane & 7u, h0 = (lane >> 3u) * 8u;
    float vTotal = 0.0f;

    for (uint hChunk = 0u; hChunk < nHeads; hChunk += HEADS) {
        const uint chunkHeads = min(HEADS, nHeads - hChunk);
        for (uint i = tid; i < HEADS * DIM / 4u; i += 256u) {
            const uint h = i / (DIM / 4u), c = (i % (DIM / 4u)) * 4u;
            const half4 qv = (h < chunkHeads)
                ? *(device const half4*)(qRow + (hChunk + h) * DIM + c)
                : half4(0.0h);
            *(threadgroup half4*)(shQ + h * QS + c) = qv;
        }
        if (tid < HEADS) {
            shW[tid] = (tid < chunkHeads) ? idxWeights[uint64_t(g.qRow) * p.idxHeads + hChunk + tid] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (cBase < g.numClusters) {
            simdgroup_float8x8 acc[4];
            for (uint a = 0u; a < 4u; ++a) acc[a] = simdgroup_float8x8(0.0f);
            device const half* kBase = centroids + uint64_t(cBase) * DIM;
            for (uint d = 0u; d < DIM / 8u; ++d) {
                simdgroup_half8x8 kf;
                simdgroup_load(kf, kBase + d * 8u, DIM, ulong2(0, 0), true);
                for (uint a = 0u; a < 4u; ++a) {
                    simdgroup_half8x8 qf;
                    simdgroup_load(qf, shQ + a * 8u * QS + d * 8u, QS);
                    simdgroup_multiply_accumulate(acc[a], qf, kf, acc[a]);
                }
            }
            threadgroup float* s = shS + sg * (HEADS * 8u);
            for (uint a = 0u; a < 4u; ++a) simdgroup_store(acc[a], s + a * 64u, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float v = 0.0f;
            for (uint h = 0u; h < 8u; ++h) v = fma(shW[h0 + h], max(0.0f, s[(h0 + h) * 8u + pc] * scale), v);
            v += simd_shuffle_xor(v, 8u);
            v += simd_shuffle_xor(v, 16u);
            vTotal += v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (cBase < g.numClusters && lane < 8u && cBase + lane < g.numClusters) {
        const uint b = cBase + lane;
        const uint spanCnt = uint(clusterSpans[b].y);
        const uint u = (spanCnt > 0u) ? emeans_nonzero_score_u32(vTotal) : 0u;
        cScore[uint64_t(unit) * p.clusterStride + b] = u;
        if (spanCnt > 0u) {
            atomic_fetch_add_explicit(&hist[(u >> 24u) & 0xFFu], spanCnt, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint cnt = atomic_load_explicit(&hist[tid], memory_order_relaxed);
    if (cnt != 0u) atomic_fetch_add_explicit(&uHist[unit * 512u + tid], cnt, memory_order_relaxed);
}

// 3b. Dense coalesced candidate scoring for MLA (32/64-head weighted ReLU via 8x8 MMA).
kernel void qwg_emeans_mla_score_cands(device const half*        mlaQFull   [[buffer(0)]],
                                       device const float*       idxWeights [[buffer(1)]],
                                       device const half*        pooled     [[buffer(2)]],
                                       device const uint*        candState  [[buffer(3)]],
                                       device const uint*        candPools  [[buffer(4)]],
                                       device uint*              candU      [[buffer(5)]],
                                       constant EmeansSelParams& p          [[buffer(6)]],
                                       uint2 tg   [[threadgroup_position_in_grid]],
                                       uint  tid  [[thread_index_in_threadgroup]],
                                       uint  sg   [[simdgroup_index_in_threadgroup]],
                                       uint  lane [[thread_index_in_simdgroup]]) {
    const uint unit = tg.y;
    if (unit >= p.T) return;
    const EmeansSelGeom g = emeans_sel_geom(p, unit);
    if (g.dense) return;
    const bool flatContig = (p.probeClusters == 0u && g.numMiddle <= p.candCap);
    if (!flatContig && candState[unit * 2u + 1u] != 0u) return;
    const uint nCand = flatContig ? g.numMiddle : min(candState[unit * 2u], p.candCap);
    const uint i0 = tg.x * 64u;
    if (i0 >= nCand) return;
    constexpr uint HEADS = 32u, DIM = 128u, QS = DIM + 8u;
    alignas(16) threadgroup half shQ[HEADS * QS];
    threadgroup float shW[HEADS];
    threadgroup half  shK[64u * DIM];

    device const half* qRow = mlaQFull + uint64_t(g.qRow) * (p.qChannels + p.idxHeads * p.indexDim) + p.qChannels;
    const uint tileCnt = min(64u, nCand - i0);
    const uint64_t polarRmsOff = emeans_polar_rms_byte_off(p.flags);
    for (uint v = tid; v < 64u * (DIM / 4u); v += 256u) {
        const uint kSlot = v / (DIM / 4u), d4 = (v % (DIM / 4u)) * 4u;
        half4 val = half4(0.0h);
        if (kSlot < tileCnt) {
            const uint m = flatContig ? (g.minPool + i0 + kSlot) : candPools[uint64_t(unit) * p.candCap + i0 + kSlot];
            val = emeans_read_pool_vec4(pooled, polarRmsOff, m, d4 >> 2u, DIM);
        }
        *(threadgroup half4*)(shK + kSlot * DIM + d4) = val;
    }

    const uint nHeads = min(p.idxHeads, 64u);
    const uint kBase = sg * 8u;
    const float scale = rsqrt(float(DIM));
    const uint pc = lane & 7u, h0 = (lane >> 3u) * 8u;
    float vTotal = 0.0f;

    for (uint hChunk = 0u; hChunk < nHeads; hChunk += HEADS) {
        const uint chunkHeads = min(HEADS, nHeads - hChunk);
        for (uint i = tid; i < HEADS * DIM / 4u; i += 256u) {
            const uint h = i / (DIM / 4u), c = (i % (DIM / 4u)) * 4u;
            const half4 qv = (h < chunkHeads)
                ? *(device const half4*)(qRow + (hChunk + h) * DIM + c)
                : half4(0.0h);
            *(threadgroup half4*)(shQ + h * QS + c) = qv;
        }
        if (tid < HEADS) {
            shW[tid] = (tid < chunkHeads) ? idxWeights[uint64_t(g.qRow) * p.idxHeads + hChunk + tid] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc[4];
        if (kBase < tileCnt) {
            for (uint a = 0u; a < 4u; ++a) acc[a] = simdgroup_float8x8(0.0f);
            threadgroup const half* kp = shK + kBase * DIM;
            for (uint d = 0u; d < DIM / 8u; ++d) {
                simdgroup_half8x8 kf;
                simdgroup_load(kf, kp + d * 8u, DIM, ulong2(0, 0), true);
                for (uint a = 0u; a < 4u; ++a) {
                    simdgroup_half8x8 qf;
                    simdgroup_load(qf, shQ + a * 8u * QS + d * 8u, QS);
                    simdgroup_multiply_accumulate(acc[a], qf, kf, acc[a]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kBase < tileCnt) {
            threadgroup float* s = ((threadgroup float*)shQ) + sg * (HEADS * 8u);
            for (uint a = 0u; a < 4u; ++a) simdgroup_store(acc[a], s + a * 64u, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float v = 0.0f;
            for (uint h = 0u; h < 8u; ++h) v = fma(shW[h0 + h], max(0.0f, s[(h0 + h) * 8u + pc] * scale), v);
            v += simd_shuffle_xor(v, 8u);
            v += simd_shuffle_xor(v, 16u);
            vTotal += v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (kBase < tileCnt && lane < 8u && i0 + kBase + lane < nCand) {
        candU[uint64_t(unit) * p.candCap + i0 + kBase + lane] = emeans_float_to_u32(vTotal);
    }
}

// 3c. Exact flat overflow fallback for MLA (32/64 heads).
kernel void qwg_emeans_mla_flat_fallback(device const half*        mlaQFull   [[buffer(0)]],
                                         device const float*       idxWeights [[buffer(1)]],
                                         device const half*        pooled     [[buffer(2)]],
                                         device uint*              candState  [[buffer(3)]],
                                         device int*               blockList  [[buffer(4)]],
                                         device uint*              blockCount [[buffer(5)]],
                                         constant EmeansSelParams& p          [[buffer(6)]],
                                         uint unit [[threadgroup_position_in_grid]],
                                         uint tid  [[thread_index_in_threadgroup]]) {
    if (unit >= p.T) return;
    const EmeansSelGeom g = emeans_sel_geom(p, unit);
    if (g.dense) return;
    const bool forceFlat = (p.probeClusters == 0u && g.numMiddle > p.candCap);
    if (!forceFlat && candState[unit * 2u + 1u] == 0u) return;
    constexpr uint MAX_HEADS = 64u, DIM = 128u;
    threadgroup half  shQ[MAX_HEADS * DIM];
    threadgroup float shW[MAX_HEADS];
    threadgroup EmeansFallbackTG fb;
    const uint nHeads = min(p.idxHeads, MAX_HEADS);
    device const half* qRow = mlaQFull + uint64_t(g.qRow) * (p.qChannels + p.idxHeads * p.indexDim) + p.qChannels;
    for (uint i = tid; i < nHeads * DIM / 4u; i += 256u) {
        *(threadgroup half4*)(shQ + i * 4u) = *(device const half4*)(qRow + i * 4u);
    }
    if (tid < nHeads) shW[tid] = idxWeights[uint64_t(g.qRow) * p.idxHeads + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = rsqrt(float(DIM));
    const uint64_t polarRmsOff = emeans_polar_rms_byte_off(p.flags);

    emeans_run_flat_fallback(blockList, blockCount, candState, p, g, fb, unit, tid, [&](uint m) -> uint {
        float sumVal = 0.0f;
        for (uint h = 0u; h < nHeads; h++) {
            threadgroup const half4* qh = (threadgroup const half4*)(shQ + h * DIM);
            float dot = 0.0f;
            for (uint d4 = 0u; d4 < DIM / 4u; d4++) {
                const float4 qv = float4(qh[d4]);
                const float4 pv = float4(emeans_read_pool_vec4(pooled, polarRmsOff, m, d4, DIM));
                dot += qv.x * pv.x + qv.y * pv.y + qv.z * pv.z + qv.w * pv.w;
            }
            sumVal = fma(shW[h], max(0.0f, dot * scale), sumVal);
        }
        return emeans_float_to_u32(sumVal);
    });
}

// 2a-tiled. Matrix-tiled coarse centroid scoring for Flash-Next QSA (8 rows x 32 clusters, dim=128).
// Unions matmul staging with post-loop histogram to fit 12.9 KiB TG SRAM (4 TGs/core).
kernel void qwg_emeans_qsa_score_coarse_tiled(device const float*       idxQ         [[buffer(0)]],
                                              device const half*        centroids    [[buffer(1)]],
                                              device const ushort2*     clusterSpans [[buffer(2)]],
                                              device uint*              cScore       [[buffer(3)]],
                                              device atomic_uint*       uHist        [[buffer(4)]],
                                              constant EmeansSelParams& p            [[buffer(5)]],
                                              uint2 tg  [[threadgroup_position_in_grid]],
                                              uint  tid [[thread_index_in_threadgroup]],
                                              uint  sgi [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM = 8u, BN = 32u, LDK = 136u;
    const uint DI = (p.indexDim > 0u) ? p.indexDim : 128u;
    const uint NI = (p.idxHeads > 0u) ? p.idxHeads : 4u;
    const uint unitBase = tg.y * BM;
    if (unitBase >= p.T) return;
    const uint lastUnit = min(unitBase + BM - 1u, p.T - 1u);
    const EmeansSelGeom gLast = emeans_sel_geom(p, lastUnit);
    const uint cBase = tg.x * BN;
    if (gLast.dense || cBase >= gLast.numClusters) return;

    alignas(16) threadgroup union {
        struct {
            half  shK[BN * LDK];
            half  shQ[BM * LDK];
            float shTmp[8u * 64u];
        } mat;
        uint hist[BM][256u];
    } tgMem;

    const bool singleChunk = (DI <= 128u);
    if (singleChunk) {
        for (uint i = tid; i < BN * 32u; i += 256u) {
            const uint c  = i >> 5u;
            const uint d4 = i & 31u;
            const uint gb = cBase + c;
            const half4 cv = (gb < gLast.numClusters && clusterSpans[gb].y > 0u)
                ? *((device const half4*)(centroids + uint64_t(gb) * DI) + d4)
                : half4(0.0h);
            *((threadgroup half4*)(tgMem.mat.shK + c * LDK) + d4) = cv;
        }
    }

    const uint qLoadRow  = tid >> 5u;
    const uint qLoadD4   = tid & 31u;
    const uint qLoadUnit = unitBase + qLoadRow;
    bool qLoadValid = false;
    uint qLoadGlobRow = 0u;
    if (qLoadUnit < p.T) {
        const EmeansSelGeom gq = emeans_sel_geom(p, qLoadUnit);
        qLoadValid = (!gq.dense && cBase < gq.numClusters);
        qLoadGlobRow = gq.qRow;
    }

    const uint cTile   = tid >> 6u;
    const uint inTile  = tid & 63u;
    const uint r       = inTile >> 3u;
    const uint c       = (cTile << 3u) + (inTile & 7u);
    const uint sgCTile = sgi & 3u;
    const uint sgDBase = (sgi >> 2u) * 64u;

    float scoreSum = 0.0f;
    for (uint h = 0u; h < NI; h++) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dOff = 0u; dOff < DI; dOff += 128u) {
            if (!singleChunk) {
                for (uint i = tid; i < BN * 32u; i += 256u) {
                    const uint cIdx = i >> 5u;
                    const uint d4   = i & 31u;
                    const uint gb   = cBase + cIdx;
                    const half4 cv  = (gb < gLast.numClusters && clusterSpans[gb].y > 0u)
                        ? *((device const half4*)(centroids + uint64_t(gb) * DI + dOff) + d4)
                        : half4(0.0h);
                    *((threadgroup half4*)(tgMem.mat.shK + cIdx * LDK) + d4) = cv;
                }
            }
            const float4 qf = qLoadValid
                ? *((device const float4*)(idxQ + (uint64_t(qLoadGlobRow) * NI + h) * DI + dOff) + qLoadD4)
                : float4(0.0f);
            const half4 qHi = half4(qf);
            *((threadgroup half4*)(tgMem.mat.shQ + qLoadRow * LDK) + qLoadD4) = qHi;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint k0 = 0u; k0 < 64u; k0 += 8u) {
                const uint k = sgDBase + k0;
                simdgroup_half8x8 a, b;
                simdgroup_load(a, tgMem.mat.shQ + k, LDK, ulong2(0, 0), false);
                simdgroup_load(b, tgMem.mat.shK + (sgCTile * 8u) * LDK + k, LDK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            *((threadgroup half4*)(tgMem.mat.shQ + qLoadRow * LDK) + qLoadD4) = half4(qf - float4(qHi));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint k0 = 0u; k0 < 64u; k0 += 8u) {
                const uint k = sgDBase + k0;
                simdgroup_half8x8 a, b;
                simdgroup_load(a, tgMem.mat.shQ + k, LDK, ulong2(0, 0), false);
                simdgroup_load(b, tgMem.mat.shK + (sgCTile * 8u) * LDK + k, LDK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            if (dOff + 128u < DI) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        simdgroup_store(acc, tgMem.mat.shTmp + sgi * 64u, 8u, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float dotH = tgMem.mat.shTmp[cTile * 64u + inTile] + tgMem.mat.shTmp[(cTile + 4u) * 64u + inTile];
        scoreSum += max(dotH, 0.0f);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = 0u; row < BM; row++) tgMem.hist[row][tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint elemUnit = unitBase + r;
    const uint gb = cBase + c;
    if (elemUnit < p.T) {
        const EmeansSelGeom ge = emeans_sel_geom(p, elemUnit);
        if (!ge.dense && gb < ge.numClusters) {
            const uint spanCnt = uint(clusterSpans[gb].y);
            uint u = 0u;
            if (spanCnt > 0u) {
                u = emeans_nonzero_score_u32(scoreSum * rsqrt(float(DI)));
                atomic_fetch_add_explicit((threadgroup atomic_uint*)&tgMem.hist[r][(u >> 24u) & 0xFFu],
                                          spanCnt, memory_order_relaxed);
            }
            cScore[uint64_t(elemUnit) * p.clusterStride + gb] = u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint row = 0u; row < BM; row++) {
        const uint uRow = unitBase + row;
        if (uRow >= p.T) break;
        const uint cnt = tgMem.hist[row][tid];
        if (cnt != 0u) atomic_fetch_add_explicit(&uHist[uRow * 512u + tid], cnt, memory_order_relaxed);
    }
}
