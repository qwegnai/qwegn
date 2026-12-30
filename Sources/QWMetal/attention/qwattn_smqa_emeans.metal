// qwattn_smqa_emeans.metal — Sublinear 64K-1M e-means coarse/candidate selection over paged
// WideResidual NoPE Sparse MQA (sMQA) Polar-LM4 and FP16 indexer key pools.

#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_mla_mzf.metalh"
#include "../include/qw_emeans_coarse.metalh"
using namespace metal;

#define QW_SMQA_POLAR_PAGE_BYTES 16896ul
#define QW_SMQA_POLAR_RMS_OFFSET 16384ul

METAL_FUNC float4 qw_smqa_read_paged_k4(
    device const uchar* idxKPool,
    device const int*   pageTable,
    uint                tok,
    uint                lane,
    bool                isPolar
) {
    const uint pageId = uint(pageTable[tok >> 8u]);
    const uint pageOff = tok & 255u;
    if (!isPolar) {
        device const half* kp = ((device const half*)idxKPool) + ((size_t)pageId * 256ul + pageOff) * 128ul;
        return float4(*(device const half4*)(kp + lane * 4u));
    }
    device const uchar* pageBase = idxKPool + (size_t)pageId * QW_SMQA_POLAR_PAGE_BYTES;
    const float rms = float(*((device const half*)(pageBase + QW_SMQA_POLAR_RMS_OFFSET) + pageOff));
    const ushort pk = *((device const ushort*)(pageBase + (size_t)pageOff * 64ul) + lane);
    return float4(float(kGaussianLM4[(pk >>  0u) & 0xFu]),
                  float(kGaussianLM4[(pk >>  4u) & 0xFu]),
                  float(kGaussianLM4[(pk >>  8u) & 0xFu]),
                  float(kGaussianLM4[(pk >> 12u) & 0xFu])) * rms;
}

// 1. Stages 4-page (1024-token) paged sMQA macros (Polar-LM4 or FP16) into contiguous half[numMacros * 1024, 128]
//    for canonical qwg_emeans_cluster_1024. Grid: (4, numMacros, 1), Threadgroup: (256, 1, 1).
kernel void qwg_smqa_emeans_stage_macros(
    device const uchar* idxKPool  [[buffer(0)]],
    device const int*   pageTable [[buffer(1)]],
    device half*        stagedOut [[buffer(2)]],
    constant uint4&     prm       [[buffer(3)]],
    uint2               tg        [[threadgroup_position_in_grid]],
    uint                tid       [[thread_index_in_threadgroup]]
) {
    const uint pageInMacro = tg.x, mLocal = tg.y;
    if (pageInMacro >= 4u || mLocal >= prm.y || prm.w != 128u) return;
    const uint globalPage = (prm.x + mLocal) * 4u + pageInMacro;
    const uint pageId = uint(pageTable[globalPage]);
    device half* dst = stagedOut + ((size_t)(mLocal * 4u + pageInMacro) * 256ul + tid) * 128ul;
    if (prm.z == 0u) {
        device const uint4* src = (device const uint4*)(((device const half*)idxKPool) + ((size_t)pageId * 256ul + tid) * 128ul);
        for (uint q = 0u; q < 16u; ++q) *((device uint4*)dst + q) = src[q];
        return;
    }
    device const uchar* pageBase = idxKPool + (size_t)pageId * QW_SMQA_POLAR_PAGE_BYTES;
    const half rms = *((device const half*)(pageBase + QW_SMQA_POLAR_RMS_OFFSET) + tid);
    device const uint4* pSrc = (device const uint4*)(pageBase + (size_t)tid * 64ul);
    for (uint q = 0u; q < 4u; ++q) {
        const uint4 p4 = pSrc[q];
        device half* dBase = dst + q * 32u;
        for (uint w = 0u; w < 4u; ++w) {
            const uint pk = p4[w];
            *(device half4*)(dBase + w * 8u + 0u) = half4(kGaussianLM4[(pk >>  0u) & 0xFu] * rms,
                                                          kGaussianLM4[(pk >>  4u) & 0xFu] * rms,
                                                          kGaussianLM4[(pk >>  8u) & 0xFu] * rms,
                                                          kGaussianLM4[(pk >> 12u) & 0xFu] * rms);
            *(device half4*)(dBase + w * 8u + 4u) = half4(kGaussianLM4[(pk >> 16u) & 0xFu] * rms,
                                                          kGaussianLM4[(pk >> 20u) & 0xFu] * rms,
                                                          kGaussianLM4[(pk >> 24u) & 0xFu] * rms,
                                                          kGaussianLM4[(pk >> 28u) & 0xFu] * rms);
        }
    }
}

// 2. sMQA e-means Stage-1 coarse centroid scorer (4-head 128d weighted ReLU, M1-M4 & Apple10).
// Grid: ((numClusters + 255) / 256, T, 1), Threadgroup: (256, 1, 1). flags & 0x80 => apply H_128 on qIdx.
kernel void qwg_smqa_emeans_score_coarse(
    device const bfloat*      qIdx         [[buffer(0)]],
    device const float*       wScaled      [[buffer(1)]],
    device const half*        centroids    [[buffer(2)]],
    device const ushort2*     clusterSpans [[buffer(3)]],
    device uint*              cScore       [[buffer(4)]],
    device atomic_uint*       uHist        [[buffer(5)]],
    constant EmeansSelParams& p            [[buffer(6)]],
    uint2                     tg           [[threadgroup_position_in_grid]],
    uint                      tid          [[thread_index_in_threadgroup]],
    uint                      sg           [[simdgroup_index_in_threadgroup]],
    uint                      lane         [[thread_index_in_simdgroup]]
) {
    const uint unit = tg.y;
    if (unit >= p.T || p.indexDim != 128u || p.idxHeads > 4u) return;
    const EmeansSelGeom g = emeans_sel_geom(p, unit);
    if (g.dense || tg.x * 256u >= g.numClusters) return;

    threadgroup float4 shQ[4u * 32u];
    threadgroup float  shW[4u];
    threadgroup atomic_uint hist[256];
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    const bool isPolar = (p.flags & 0x80u) != 0u;
    if (sg < p.idxHeads) {
        const uint c4 = lane * 4u;
        const vec<bfloat, 4> bv = *(device const vec<bfloat, 4>*)(qIdx + ((size_t)g.qRow * p.idxHeads + sg) * 128ul + c4);
        float4 qv = float4(float(bv.x), float(bv.y), float(bv.z), float(bv.w));
        if (isPolar) qv = qw_mzf_fwht128_ortho(qv, lane);
        shQ[sg * 32u + lane] = qv;
    }
    if (tid < p.idxHeads) shW[tid] = wScaled[(size_t)g.qRow * p.idxHeads + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b = tg.x * 256u + tid;
    if (b < g.numClusters) {
        const uint spanCnt = uint(clusterSpans[b].y);
        uint u = 0u;
        if (spanCnt > 0u) {
            device const half4* cp = (device const half4*)(centroids + (size_t)b * 128ul);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint d4 = 0u; d4 < 32u; ++d4) {
                const float4 cv = float4(cp[d4]);
                d0 += dot(shQ[0u * 32u + d4], cv);
                d1 += dot(shQ[1u * 32u + d4], cv);
                d2 += dot(shQ[2u * 32u + d4], cv);
                d3 += dot(shQ[3u * 32u + d4], cv);
            }
            float tot = shW[0] * max(0.0f, d0);
            if (p.idxHeads > 1u) tot = fma(shW[1], max(0.0f, d1), tot);
            if (p.idxHeads > 2u) tot = fma(shW[2], max(0.0f, d2), tot);
            if (p.idxHeads > 3u) tot = fma(shW[3], max(0.0f, d3), tot);
            u = emeans_nonzero_score_u32(tot);
            atomic_fetch_add_explicit(&hist[(u >> 24u) & 0xFFu], spanCnt, memory_order_relaxed);
        }
        cScore[uint64_t(unit) * p.clusterStride + b] = u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint cnt = atomic_load_explicit(&hist[tid], memory_order_relaxed);
    if (cnt != 0u) atomic_fetch_add_explicit(&uHist[unit * 512u + tid], cnt, memory_order_relaxed);
}

// 3. sMQA e-means Stage-2 paged candidate scorer (8 candidates/TG via 8 simdgroups x 32 lanes).
// Grid: ((maxCand + 7) / 8, T, 1), Threadgroup: (256, 1, 1).
kernel void qwg_smqa_emeans_score_cands(
    device const bfloat*      qIdx      [[buffer(0)]],
    device const float*       wScaled   [[buffer(1)]],
    device const uchar*       idxKPool  [[buffer(2)]],
    device const int*         pageTable [[buffer(3)]],
    device const uint*        candState [[buffer(4)]],
    device const uint*        candPools [[buffer(5)]],
    device uint*              candU     [[buffer(6)]],
    constant EmeansSelParams& p         [[buffer(7)]],
    uint2                     tg        [[threadgroup_position_in_grid]],
    uint                      tid       [[thread_index_in_threadgroup]],
    uint                      sg        [[simdgroup_index_in_threadgroup]],
    uint                      lane      [[thread_index_in_simdgroup]]
) {
    const uint unit = tg.y;
    if (unit >= p.T || p.indexDim != 128u || p.idxHeads > 4u) return;
    const EmeansSelGeom g = emeans_sel_geom(p, unit);
    if (g.dense) return;
    const bool flatContig = (p.probeClusters == 0u && g.numMiddle <= p.candCap);
    if (!flatContig && candState[unit * 2u + 1u] != 0u) return;
    const uint nCand = flatContig ? g.numMiddle : min(candState[unit * 2u], p.candCap);
    const uint idx = tg.x * 8u + sg;
    if (tg.x * 8u >= nCand) return;

    threadgroup float4 shQ[4u * 32u];
    threadgroup float  shW[4u];
    const bool isPolar = (p.flags & 0x80u) != 0u;
    if (sg < p.idxHeads) {
        const uint c4 = lane * 4u;
        const vec<bfloat, 4> bv = *(device const vec<bfloat, 4>*)(qIdx + ((size_t)g.qRow * p.idxHeads + sg) * 128ul + c4);
        float4 qv = float4(float(bv.x), float(bv.y), float(bv.z), float(bv.w));
        if (isPolar) qv = qw_mzf_fwht128_ortho(qv, lane);
        shQ[sg * 32u + lane] = qv;
    }
    if (tid < p.idxHeads) shW[tid] = wScaled[(size_t)g.qRow * p.idxHeads + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (idx < nCand) {
        const uint tok = flatContig ? (g.minPool + idx) : candPools[uint64_t(unit) * p.candCap + idx];
        const float4 kv = qw_smqa_read_paged_k4(idxKPool, pageTable, tok, lane, isPolar);
        float tot = 0.0f;
        for (uint h = 0u; h < p.idxHeads; ++h) {
            tot = fma(shW[h], max(0.0f, simd_sum(dot(shQ[h * 32u + lane], kv))), tot);
        }
        if (lane == 0u) candU[uint64_t(unit) * p.candCap + idx] = emeans_float_to_u32(tot);
    }
}

// 4. sMQA e-means exact flat overflow/underflow fallback over paged idxKPool.
// Grid: (T, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwg_smqa_emeans_flat_fallback(
    device const bfloat*      qIdx       [[buffer(0)]],
    device const float*       wScaled    [[buffer(1)]],
    device const uchar*       idxKPool   [[buffer(2)]],
    device const int*         pageTable  [[buffer(3)]],
    device uint*              candState  [[buffer(4)]],
    device int*               blockList  [[buffer(5)]],
    device uint*              blockCount [[buffer(6)]],
    constant EmeansSelParams& p          [[buffer(7)]],
    uint                      unit       [[threadgroup_position_in_grid]],
    uint                      tid        [[thread_index_in_threadgroup]],
    uint                      sg         [[simdgroup_index_in_threadgroup]],
    uint                      lane       [[thread_index_in_simdgroup]]
) {
    if (unit >= p.T || p.indexDim != 128u || p.idxHeads > 4u) return;
    const EmeansSelGeom g = emeans_sel_geom(p, unit);
    if (g.dense) return;
    const bool forceFlat = (p.probeClusters == 0u && g.numMiddle > p.candCap);
    if (!forceFlat && candState[unit * 2u + 1u] == 0u) return;

    constexpr uint MAX_KEEP = 2048u;
    threadgroup float4      shQ[4u * 32u];
    threadgroup float       shW[4u];
    threadgroup uint        hist[256];
    threadgroup uint        scanSum[8];
    threadgroup uint        greaterAccum, chosenBin, sgTotal;
    threadgroup uint        keep[MAX_KEEP];
    threadgroup atomic_uint gtSlot;

    const bool isPolar = (p.flags & 0x80u) != 0u;
    if (sg < p.idxHeads) {
        const uint c4 = lane * 4u;
        const vec<bfloat, 4> bv = *(device const vec<bfloat, 4>*)(qIdx + ((size_t)g.qRow * p.idxHeads + sg) * 128ul + c4);
        float4 qv = float4(float(bv.x), float(bv.y), float(bv.z), float(bv.w));
        if (isPolar) qv = qw_mzf_fwht128_ortho(qv, lane);
        shQ[sg * 32u + lane] = qv;
    }
    if (tid < p.idxHeads) shW[tid] = wScaled[(size_t)g.qRow * p.idxHeads + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto evalTok = [&](uint tok) -> uint {
        const float4 kv = qw_smqa_read_paged_k4(idxKPool, pageTable, tok, lane, isPolar);
        float tot = 0.0f;
        for (uint h = 0u; h < p.idxHeads; ++h) {
            tot = fma(shW[h], max(0.0f, simd_sum(dot(shQ[h * 32u + lane], kv))), tot);
        }
        return emeans_float_to_u32(tot);
    };

    const uint nCand = g.numMiddle;
    const uint kTarget = min(min(g.kEff, nCand), MAX_KEEP);
    device int* outRow = blockList + uint64_t(g.qRow) * p.listStride;
    uint nPow2 = 256u;
    while (nPow2 < kTarget) nPow2 <<= 1u;
    for (uint i = tid; i < nPow2; i += 256u) keep[i] = 0xFFFFFFFFu;
    if (tid == 0u) {
        greaterAccum = 0u; chosenBin = 0u; sgTotal = 0u;
        atomic_store_explicit(&gtSlot, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (kTarget > 0u) {
        uint threshU = 0u, mask = 0u;
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint shift = 24u - (pass << 3u);
            hist[tid] = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint base = 0u; base < nCand; base += 8u) {
                const uint i = base + sg;
                if (i < nCand) {
                    const uint u = evalTok(g.minPool + i);
                    if (lane == 0u && (u & mask) == threshU) {
                        atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[(u >> shift) & 0xFFu], 1u, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            emeans_pick_radix_bin(hist, scanSum, greaterAccum, chosenBin, sgTotal, kTarget, pass == 3u, tid, sg, lane);
            threshU |= (chosenBin << shift);
            mask |= (0xFFu << shift);
        }

        const uint needTies = kTarget - greaterAccum;
        const uint totalAtOrAbove = sgTotal;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint minTiePool = 0u;
        if (totalAtOrAbove > kTarget && needTies > 0u) {
            if (tid == 0u) greaterAccum = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tieMask = 0u;
            for (uint p2 = 0u; p2 < 3u; ++p2) {
                const uint sh2 = 16u - (p2 << 3u);
                hist[tid] = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint base = 0u; base < nCand; base += 8u) {
                    const uint i = base + sg;
                    if (i < nCand) {
                        const uint m = g.minPool + i;
                        const uint u = evalTok(m);
                        if (lane == 0u && u == threshU && (m & tieMask) == minTiePool) {
                            atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[(m >> sh2) & 0xFFu], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                emeans_pick_radix_bin(hist, scanSum, greaterAccum, chosenBin, sgTotal, needTies, p2 == 2u, tid, sg, lane);
                minTiePool |= (chosenBin << sh2);
                tieMask |= (0xFFu << sh2);
            }
        }

        for (uint base = 0u; base < nCand; base += 8u) {
            const uint i = base + sg;
            if (i < nCand) {
                const uint m = g.minPool + i;
                const uint u = evalTok(m);
                if (lane == 0u && (u > threshU || (u == threshU && needTies > 0u && m >= minTiePool))) {
                    const uint sl = atomic_fetch_add_explicit(&gtSlot, 1u, memory_order_relaxed);
                    if (sl < kTarget) keep[sl] = m;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    emeans_sort_and_emit(outRow, blockCount, p, g, keep, kTarget, nPow2, tid);
    if (tid < 2u) candState[unit * 2u + tid] = 0u;
}
