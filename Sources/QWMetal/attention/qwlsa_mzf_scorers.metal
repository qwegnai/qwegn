// qwlsa_mzf_scorers.metal — Apple10 Metal 4 NAX & Metal 3.2 simdgroup_half8x8 MMA tiled
// scorers for 64d/128d LSA e-means coarse centroid and flat-contiguous candidate selection.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "../include/qw_emeans_coarse.metalh"
#if !defined(QW_DISABLE_NAX)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "Metal 4 NAX LSA e-means scorers require -mmacosx-version-min=26.2 or newer (Law 29)."
#endif
#include "mlx/backend/metal/kernels/steel/defines.h"
#include "mlx/backend/metal/kernels/steel/utils/integral_constant.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#endif
using namespace metal;

// 1. M1-M4 Metal 3.2 simdgroup_half8x8 e-means Stage-1 coarse centroid scorer (BM=8 x BN=32, TG=128).
// Grid: ((numClusters + 31) / 32, (T + 7) / 8, 1), Threadgroup: (128, 1, 1).
kernel void qwg_emeans_lsa_score_coarse_mma(
    device const half*        qIdx         [[buffer(0)]],
    device const half*        centroids    [[buffer(1)]],
    device const ushort2*     clusterSpans [[buffer(2)]],
    device uint*              cScore       [[buffer(3)]],
    device atomic_uint*       uHist        [[buffer(4)]],
    constant EmeansSelParams& p            [[buffer(5)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 8u, BN = 32u, KSTRIDE = 68u, QSTRIDE = 68u;
    const uint rawDim = p.indexDim & 0x1FFu;
    const uint unitBase = tg.y * BM;
    if (unitBase >= p.T || (rawDim != 64u && rawDim != 128u)) return;
    const uint validM = min(BM, p.T - unitBase);
    const EmeansSelGeom gLast = emeans_sel_geom(p, unitBase + validM - 1u);
    const uint c0 = tg.x * BN;
    if (gLast.dense || c0 >= gLast.numClusters) return;
    const uint validN = min(BN, gLast.numClusters - c0);

    threadgroup uint   shQRow[BM];
    threadgroup uint   shNumClusters[BM];
    threadgroup ushort shSpan[BN];
    alignas(16) threadgroup union {
        struct {
            half  shK[BN * KSTRIDE];
            half  shQ[BM * QSTRIDE];
            float shS[4u * 64u];
        } mat;
        atomic_uint hist[BM][256u];
    } tgMem;

    if (tid < BM) {
        if (tid < validM) {
            const EmeansSelGeom gm = emeans_sel_geom(p, unitBase + tid);
            shQRow[tid] = gm.qRow;
            shNumClusters[tid] = gm.dense ? 0u : gm.numClusters;
        } else {
            shQRow[tid] = 0u;
            shNumClusters[tid] = 0u;
        }
    }
    if (tid < BN) {
        shSpan[tid] = (tid < validN) ? clusterSpans[c0 + tid].y : ushort(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kBase = sg * 8u;
    const bool sgActive = (kBase < validN);
    simdgroup_float8x8 acc(0.0f);

    for (uint d64 = 0u; d64 < rawDim; d64 += 64u) {
        for (uint i = tid; i < BN * 16u; i += 128u) {
            const uint kIdx = i >> 4u, c4 = (i & 15u) * 4u;
            const half4 kv = (kIdx < validN && shSpan[kIdx] > 0u)
                ? *(device const half4*)(centroids + uint64_t(c0 + kIdx) * rawDim + d64 + c4)
                : half4(0.0h);
            *(threadgroup half4*)(tgMem.mat.shK + kIdx * KSTRIDE + c4) = kv;
        }
        for (uint i = tid; i < BM * 16u; i += 128u) {
            const uint m = i >> 4u, c4 = (i & 15u) * 4u;
            const half4 qv = (m < validM && shNumClusters[m] > c0)
                ? *(device const half4*)(qIdx + uint64_t(shQRow[m]) * rawDim + d64 + c4)
                : half4(0.0h);
            *(threadgroup half4*)(tgMem.mat.shQ + m * QSTRIDE + c4) = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgActive) {
            threadgroup const half* sgK = tgMem.mat.shK + kBase * KSTRIDE;
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) {
                simdgroup_half8x8 qf, kf;
                simdgroup_load(qf, tgMem.mat.shQ + d * 8u, QSTRIDE);
                simdgroup_load(kf, sgK + d * 8u, KSTRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, qf, kf, acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint r = lane >> 3u, c = lane & 7u;
    const uint kLoc = kBase + c;
    const uint gb = c0 + kLoc;
    const uint spanCnt = (kLoc < validN) ? uint(shSpan[kLoc]) : 0u;
    uint u0 = 0u, u1 = 0u;
    bool ok0 = false, ok1 = false;
    if (sgActive) {
        threadgroup float* s = tgMem.mat.shS + sg * 64u;
        simdgroup_store(acc, s, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (r < validM && gb < shNumClusters[r]) {
            u0 = (spanCnt > 0u) ? emeans_nonzero_score_u32(s[r * 8u + c]) : 0u;
            cScore[uint64_t(unitBase + r) * p.clusterStride + gb] = u0;
            ok0 = (spanCnt > 0u);
        }
        const uint r1 = r + 4u;
        if (r1 < validM && gb < shNumClusters[r1]) {
            u1 = (spanCnt > 0u) ? emeans_nonzero_score_u32(s[r1 * 8u + c]) : 0u;
            cScore[uint64_t(unitBase + r1) * p.clusterStride + gb] = u1;
            ok1 = (spanCnt > 0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = 0u; m < validM; ++m) {
        atomic_store_explicit(&tgMem.hist[m][tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&tgMem.hist[m][tid + 128u], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ok0) atomic_fetch_add_explicit(&tgMem.hist[r][(u0 >> 24u) & 0xFFu], spanCnt, memory_order_relaxed);
    if (ok1) atomic_fetch_add_explicit(&tgMem.hist[r + 4u][(u1 >> 24u) & 0xFFu], spanCnt, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = 0u; m < validM; ++m) {
        const uint b0 = atomic_load_explicit(&tgMem.hist[m][tid], memory_order_relaxed);
        if (b0 != 0u) atomic_fetch_add_explicit(&uHist[(unitBase + m) * 512u + tid], b0, memory_order_relaxed);
        const uint b1 = atomic_load_explicit(&tgMem.hist[m][tid + 128u], memory_order_relaxed);
        if (b1 != 0u) atomic_fetch_add_explicit(&uHist[(unitBase + m) * 512u + tid + 128u], b1, memory_order_relaxed);
    }
}

// 2. M1-M4 Metal 3.2 simdgroup_half8x8 e-means flat-contiguous Stage-2 scorer (FP16 or Polar-LM4, BM=8 x BN=32).
// Grid: ((maxCand + 31) / 32, (T + 7) / 8, 1), Threadgroup: (128, 1, 1). Requires probeClusters == 0.
kernel void qwg_emeans_lsa_score_cands_mma(
    device const half*        qIdx      [[buffer(0)]],
    device const uchar*       pooled    [[buffer(1)]],
    device const uint*        candState [[buffer(2)]],
    device const uint*        candPools [[buffer(3)]],
    device uint*              candU     [[buffer(4)]],
    constant EmeansSelParams& p         [[buffer(5)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    (void)candState;
    (void)candPools;
    constexpr uint BM = 8u, BN = 32u, KSTRIDE = 68u, QSTRIDE = 68u;
    const uint rawDim = p.indexDim & 0x1FFu;
    const uint unitBase = tg.y * BM;
    if (unitBase >= p.T || p.probeClusters != 0u || (rawDim != 64u && rawDim != 128u)) return;
    const uint validM = min(BM, p.T - unitBase);
    const uint i0 = tg.x * BN;

    threadgroup uint shQRow[BM];
    threadgroup uint shNumMid[BM];
    threadgroup uint shMaxMid;
    alignas(16) threadgroup half  shK[BN * KSTRIDE];
    alignas(16) threadgroup half  shQ[BM * QSTRIDE];
    alignas(16) threadgroup float shS[4u * 64u];

    if (tid < BM) {
        if (tid < validM) {
            const EmeansSelGeom gm = emeans_sel_geom(p, unitBase + tid);
            shQRow[tid] = gm.qRow;
            shNumMid[tid] = (!gm.dense && gm.numMiddle <= p.candCap) ? gm.numMiddle : 0u;
        } else {
            shQRow[tid] = 0u;
            shNumMid[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint mx = 0u;
        for (uint m = 0u; m < validM; ++m) mx = max(mx, shNumMid[m]);
        shMaxMid = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint maxMid = shMaxMid;
    if (i0 >= maxMid) return;
    const uint validN = min(BN, maxMid - i0);
    const uint minPool = p.hasSink;
    const uint64_t polarRmsOff = emeans_polar_rms_byte_off(p.flags);
    const uint poolNibbleBytes = rawDim >> 1u;
    const uint kBase = sg * 8u;
    const bool sgActive = (kBase < validN);
    simdgroup_float8x8 acc(0.0f);

    for (uint d64 = 0u; d64 < rawDim; d64 += 64u) {
        if (polarRmsOff == 0ul) {
            device const half* pk = (device const half*)pooled;
            for (uint i = tid; i < BN * 16u; i += 128u) {
                const uint kIdx = i >> 4u, c4 = (i & 15u) * 4u;
                const half4 kv = (kIdx < validN)
                    ? *(device const half4*)(pk + uint64_t(minPool + i0 + kIdx) * rawDim + d64 + c4)
                    : half4(0.0h);
                *(threadgroup half4*)(shK + kIdx * KSTRIDE + c4) = kv;
            }
        } else {
            device const half* keyRms = (device const half*)(pooled + polarRmsOff);
            for (uint i = tid; i < BN * 2u; i += 128u) {
                const uint kIdx = i >> 1u, q4Idx = i & 1u, c32 = q4Idx * 32u;
                threadgroup half* dst = shK + kIdx * KSTRIDE + c32;
                if (kIdx < validN) {
                    const uint mPool = minPool + i0 + kIdx;
                    const half rms = keyRms[mPool];
                    const uint4 p4 = *((device const uint4*)(pooled + uint64_t(mPool) * poolNibbleBytes + (d64 >> 1u)) + q4Idx);
                    qw_mzf_unpack_lm4_8(p4.x, rms, dst +  0u);
                    qw_mzf_unpack_lm4_8(p4.y, rms, dst +  8u);
                    qw_mzf_unpack_lm4_8(p4.z, rms, dst + 16u);
                    qw_mzf_unpack_lm4_8(p4.w, rms, dst + 24u);
                } else {
                    #pragma unroll
                    for (uint z = 0u; z < 8u; ++z) *((threadgroup half4*)dst + z) = half4(0.0h);
                }
            }
        }
        for (uint i = tid; i < BM * 16u; i += 128u) {
            const uint m = i >> 4u, c4 = (i & 15u) * 4u;
            const half4 qv = (m < validM && shNumMid[m] > i0)
                ? *(device const half4*)(qIdx + uint64_t(shQRow[m]) * rawDim + d64 + c4)
                : half4(0.0h);
            *(threadgroup half4*)(shQ + m * QSTRIDE + c4) = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgActive) {
            threadgroup const half* sgK = shK + kBase * KSTRIDE;
            #pragma unroll
            for (uint d = 0u; d < 8u; ++d) {
                simdgroup_half8x8 qf, kf;
                simdgroup_load(qf, shQ + d * 8u, QSTRIDE);
                simdgroup_load(kf, sgK + d * 8u, KSTRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, qf, kf, acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sgActive) {
        threadgroup float* s = shS + sg * 64u;
        simdgroup_store(acc, s, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint r = lane >> 3u, c = lane & 7u;
        const uint idx = i0 + kBase + c;
        if (r < validM && idx < shNumMid[r]) {
            candU[uint64_t(unitBase + r) * p.candCap + idx] = emeans_float_to_u32(s[r * 8u + c]);
        }
        const uint r1 = r + 4u;
        if (r1 < validM && idx < shNumMid[r1]) {
            candU[uint64_t(unitBase + r1) * p.candCap + idx] = emeans_float_to_u32(s[r1 * 8u + c]);
        }
    }
}

#if !defined(QW_DISABLE_NAX)
using namespace mlx::steel;
typedef BaseNAXFrag::dtype_frag_t<half>  lsa_mzf_nax_hfrag;
typedef BaseNAXFrag::dtype_frag_t<float> lsa_mzf_nax_ffrag;

// 3. Apple10 Metal 4 NAX e-means Stage-1 coarse centroid scorer (BM=16 x BN=128, 17,792 B <= 19,114 B = 3 TGs/core).
// Grid: ((numClusters + 127) / 128, (T + 15) / 16, 1), Threadgroup: (128, 1, 1).
kernel void qwg_emeans_lsa_score_coarse_nax(
    device const half*        qIdx         [[buffer(0)]],
    device const half*        centroids    [[buffer(1)]],
    device const ushort2*     clusterSpans [[buffer(2)]],
    device uint*              cScore       [[buffer(3)]],
    device atomic_uint*       uHist        [[buffer(4)]],
    constant EmeansSelParams& p            [[buffer(5)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 16u, BN = 128u, KSTRIDE = 68u;
    const uint rawDim = p.indexDim & 0x1FFu;
    const uint unitBase = tg.y * BM;
    if (unitBase >= p.T || (rawDim != 64u && rawDim != 128u)) return;
    const uint validM = min(BM, p.T - unitBase);
    const EmeansSelGeom gLast = emeans_sel_geom(p, unitBase + validM - 1u);
    const uint c0 = tg.x * BN;
    if (gLast.dense || c0 >= gLast.numClusters) return;
    const uint validN = min(BN, gLast.numClusters - c0);

    threadgroup uint   shQRow[BM];
    threadgroup uint   shNumClusters[BM];
    threadgroup ushort shSpan[BN];
    alignas(16) threadgroup union {
        half        shK[BN * KSTRIDE];
        atomic_uint hist[BM][256u];
    } tgMem;

    if (tid < BM) {
        if (tid < validM) {
            const EmeansSelGeom gm = emeans_sel_geom(p, unitBase + tid);
            shQRow[tid] = gm.qRow;
            shNumClusters[tid] = gm.dense ? 0u : gm.numClusters;
        } else {
            shQRow[tid] = 0u;
            shNumClusters[tid] = 0u;
        }
    }
    shSpan[tid] = (tid < validN) ? clusterSpans[c0 + tid].y : ushort(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;
    const uint kCol0 = sg * 32u;
    const bool sgActive = (kCol0 < validN);
    const uint mLo = uint(sm), mHi = uint(sm + 8);
    const bool actLo = (mLo < validM) && (shNumClusters[mLo] > c0);
    const bool actHi = (mHi < validM) && (shNumClusters[mHi] > c0);
    device const half* qpLo = actLo ? (qIdx + uint64_t(shQRow[mLo]) * rawDim) : qIdx;
    device const half* qpHi = actHi ? (qIdx + uint64_t(shQRow[mHi]) * rawDim) : qIdx;
    threadgroup const half* shKSub = tgMem.shK + kCol0 * KSTRIDE;

    lsa_mzf_nax_ffrag s[2] = {lsa_mzf_nax_ffrag(0.0f), lsa_mzf_nax_ffrag(0.0f)};
    STEEL_PRAGMA_NO_UNROLL
    for (uint d64 = 0u; d64 < rawDim; d64 += 64u) {
        for (uint i = tid; i < BN * 8u; i += 128u) {
            const uint kIdx = i >> 3u, c8 = (i & 7u) * 8u;
            const uint4 v4 = (kIdx < validN && shSpan[kIdx] > 0u)
                ? *(device const uint4*)(centroids + uint64_t(c0 + kIdx) * rawDim + d64 + c8)
                : uint4(0u);
            *(threadgroup uint2*)(tgMem.shK + kIdx * KSTRIDE + c8)      = v4.xy;
            *(threadgroup uint2*)(tgMem.shK + kIdx * KSTRIDE + c8 + 4u) = v4.zw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgActive) {
            STEEL_PRAGMA_NO_UNROLL
            for (short d = 0; d < 4; ++d) {
                lsa_mzf_nax_hfrag qf, kf0, kf1;
                const uint colOff = uint(d) * 16u + uint(sn);
                const half4 v0 = actLo ? *(device const half4*)(qpLo + d64 + colOff) : half4(0.0h);
                const half4 v1 = actHi ? *(device const half4*)(qpHi + d64 + colOff) : half4(0.0h);
                const half4 a0 = *(threadgroup const half4*)(shKSub + uint(sm) * KSTRIDE + colOff);
                const half4 a1 = *(threadgroup const half4*)(shKSub + uint(sm + 8) * KSTRIDE + colOff);
                const half4 b0 = *(threadgroup const half4*)(shKSub + uint(sm + 16) * KSTRIDE + colOff);
                const half4 b1 = *(threadgroup const half4*)(shKSub + uint(sm + 24) * KSTRIDE + colOff);
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < 4; ++j) {
                    qf[j]  = v0[j]; qf[4 + j]  = v1[j];
                    kf0[j] = a0[j]; kf0[4 + j] = a1[j];
                    kf1[j] = b0[j]; kf1[4 + j] = b1[j];
                }
                BaseNAXFrag::mma(s[0], s[1], qf, metal::false_type{}, kf0, kf1, metal::true_type{});
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint m = 0u; m < validM; ++m) {
        atomic_store_explicit(&tgMem.hist[m][tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&tgMem.hist[m][tid + 128u], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgActive) {
        STEEL_PRAGMA_UNROLL
        for (short f = 0; f < 2; ++f) {
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; ++c) {
                const uint kLoc = kCol0 + uint(f * 16 + sn + c);
                const uint gb = c0 + kLoc;
                const uint spanCnt = (kLoc < validN) ? uint(shSpan[kLoc]) : 0u;
                if (actLo && gb < shNumClusters[mLo]) {
                    const uint u = (spanCnt > 0u) ? emeans_nonzero_score_u32(s[f][c]) : 0u;
                    cScore[uint64_t(unitBase + mLo) * p.clusterStride + gb] = u;
                    if (spanCnt > 0u) {
                        atomic_fetch_add_explicit(&tgMem.hist[mLo][(u >> 24u) & 0xFFu], spanCnt, memory_order_relaxed);
                    }
                }
                if (actHi && gb < shNumClusters[mHi]) {
                    const uint u = (spanCnt > 0u) ? emeans_nonzero_score_u32(s[f][4 + c]) : 0u;
                    cScore[uint64_t(unitBase + mHi) * p.clusterStride + gb] = u;
                    if (spanCnt > 0u) {
                        atomic_fetch_add_explicit(&tgMem.hist[mHi][(u >> 24u) & 0xFFu], spanCnt, memory_order_relaxed);
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = 0u; m < validM; ++m) {
        const uint b0 = atomic_load_explicit(&tgMem.hist[m][tid], memory_order_relaxed);
        if (b0 != 0u) atomic_fetch_add_explicit(&uHist[(unitBase + m) * 512u + tid], b0, memory_order_relaxed);
        const uint b1 = atomic_load_explicit(&tgMem.hist[m][tid + 128u], memory_order_relaxed);
        if (b1 != 0u) atomic_fetch_add_explicit(&uHist[(unitBase + m) * 512u + tid + 128u], b1, memory_order_relaxed);
    }
}

// 4. Apple10 Metal 4 NAX e-means flat-contiguous Stage-2 scorer (FP16 or Polar-LM4, BM=16 x BN=128).
// Grid: ((maxCand + 127) / 128, (T + 15) / 16, 1), Threadgroup: (128, 1, 1). Requires probeClusters == 0.
kernel void qwg_emeans_lsa_score_cands_nax(
    device const half*        qIdx      [[buffer(0)]],
    device const uchar*       pooled    [[buffer(1)]],
    device const uint*        candState [[buffer(2)]],
    device const uint*        candPools [[buffer(3)]],
    device uint*              candU     [[buffer(4)]],
    constant EmeansSelParams& p         [[buffer(5)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]]
) {
    (void)candState;
    (void)candPools;
    constexpr uint BM = 16u, BN = 128u, KSTRIDE = 68u;
    const uint rawDim = p.indexDim & 0x1FFu;
    const uint unitBase = tg.y * BM;
    if (unitBase >= p.T || p.probeClusters != 0u || (rawDim != 64u && rawDim != 128u)) return;
    const uint validM = min(BM, p.T - unitBase);
    const uint i0 = tg.x * BN;

    threadgroup uint shQRow[BM];
    threadgroup uint shNumMid[BM];
    threadgroup uint shMaxMid;
    alignas(16) threadgroup half shK[BN * KSTRIDE];

    if (tid < BM) {
        if (tid < validM) {
            const EmeansSelGeom gm = emeans_sel_geom(p, unitBase + tid);
            shQRow[tid] = gm.qRow;
            shNumMid[tid] = (!gm.dense && gm.numMiddle <= p.candCap) ? gm.numMiddle : 0u;
        } else {
            shQRow[tid] = 0u;
            shNumMid[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint mx = 0u;
        for (uint m = 0u; m < validM; ++m) mx = max(mx, shNumMid[m]);
        shMaxMid = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint maxMid = shMaxMid;
    if (i0 >= maxMid) return;
    const uint validN = min(BN, maxMid - i0);
    const uint minPool = p.hasSink;
    const uint64_t polarRmsOff = emeans_polar_rms_byte_off(p.flags);
    const uint poolNibbleBytes = rawDim >> 1u;

    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;
    const uint kCol0 = sg * 32u;
    const bool sgActive = (kCol0 < validN);
    const uint mLo = uint(sm), mHi = uint(sm + 8);
    const bool actLo = (mLo < validM) && (shNumMid[mLo] > i0);
    const bool actHi = (mHi < validM) && (shNumMid[mHi] > i0);
    device const half* qpLo = actLo ? (qIdx + uint64_t(shQRow[mLo]) * rawDim) : qIdx;
    device const half* qpHi = actHi ? (qIdx + uint64_t(shQRow[mHi]) * rawDim) : qIdx;
    threadgroup const half* shKSub = shK + kCol0 * KSTRIDE;

    lsa_mzf_nax_ffrag s[2] = {lsa_mzf_nax_ffrag(0.0f), lsa_mzf_nax_ffrag(0.0f)};
    STEEL_PRAGMA_NO_UNROLL
    for (uint d64 = 0u; d64 < rawDim; d64 += 64u) {
        if (polarRmsOff == 0ul) {
            device const half* pk = (device const half*)pooled;
            for (uint i = tid; i < BN * 8u; i += 128u) {
                const uint kIdx = i >> 3u, c8 = (i & 7u) * 8u;
                const uint4 v4 = (kIdx < validN)
                    ? *(device const uint4*)(pk + uint64_t(minPool + i0 + kIdx) * rawDim + d64 + c8)
                    : uint4(0u);
                *(threadgroup uint2*)(shK + kIdx * KSTRIDE + c8)      = v4.xy;
                *(threadgroup uint2*)(shK + kIdx * KSTRIDE + c8 + 4u) = v4.zw;
            }
        } else {
            device const half* keyRms = (device const half*)(pooled + polarRmsOff);
            for (uint i = tid; i < BN * 2u; i += 128u) {
                const uint kIdx = i >> 1u, q4Idx = i & 1u, c32 = q4Idx * 32u;
                threadgroup half* dst = shK + kIdx * KSTRIDE + c32;
                if (kIdx < validN) {
                    const uint mPool = minPool + i0 + kIdx;
                    const half rms = keyRms[mPool];
                    const uint4 p4 = *((device const uint4*)(pooled + uint64_t(mPool) * poolNibbleBytes + (d64 >> 1u)) + q4Idx);
                    qw_mzf_unpack_lm4_8(p4.x, rms, dst +  0u);
                    qw_mzf_unpack_lm4_8(p4.y, rms, dst +  8u);
                    qw_mzf_unpack_lm4_8(p4.z, rms, dst + 16u);
                    qw_mzf_unpack_lm4_8(p4.w, rms, dst + 24u);
                } else {
                    STEEL_PRAGMA_UNROLL
                    for (uint z = 0u; z < 8u; ++z) *((threadgroup half4*)dst + z) = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgActive) {
            STEEL_PRAGMA_NO_UNROLL
            for (short d = 0; d < 4; ++d) {
                lsa_mzf_nax_hfrag qf, kf0, kf1;
                const uint colOff = uint(d) * 16u + uint(sn);
                const half4 v0 = actLo ? *(device const half4*)(qpLo + d64 + colOff) : half4(0.0h);
                const half4 v1 = actHi ? *(device const half4*)(qpHi + d64 + colOff) : half4(0.0h);
                const half4 a0 = *(threadgroup const half4*)(shKSub + uint(sm) * KSTRIDE + colOff);
                const half4 a1 = *(threadgroup const half4*)(shKSub + uint(sm + 8) * KSTRIDE + colOff);
                const half4 b0 = *(threadgroup const half4*)(shKSub + uint(sm + 16) * KSTRIDE + colOff);
                const half4 b1 = *(threadgroup const half4*)(shKSub + uint(sm + 24) * KSTRIDE + colOff);
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < 4; ++j) {
                    qf[j]  = v0[j]; qf[4 + j]  = v1[j];
                    kf0[j] = a0[j]; kf0[4 + j] = a1[j];
                    kf1[j] = b0[j]; kf1[4 + j] = b1[j];
                }
                BaseNAXFrag::mma(s[0], s[1], qf, metal::false_type{}, kf0, kf1, metal::true_type{});
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sgActive) {
        STEEL_PRAGMA_UNROLL
        for (short f = 0; f < 2; ++f) {
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; ++c) {
                const uint idx = i0 + kCol0 + uint(f * 16 + sn + c);
                if (actLo && idx < shNumMid[mLo]) {
                    candU[uint64_t(unitBase + mLo) * p.candCap + idx] = emeans_float_to_u32(s[f][c]);
                }
                if (actHi && idx < shNumMid[mHi]) {
                    candU[uint64_t(unitBase + mHi) * p.candCap + idx] = emeans_float_to_u32(s[f][4 + c]);
                }
            }
        }
    }
}
#endif // !defined(QW_DISABLE_NAX)
