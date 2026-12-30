// qwlsa_select_mzf.metal — Apple10 Metal 4 NAX & Metal 3.2 simdgroup_half8x8 MMA tiled
// Stage-1 centroid scorers for 64d/128d LSA Ward-512 filtering.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "../include/qw_emeans_coarse.metalh"
#if !defined(QW_DISABLE_NAX)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "Metal 4 NAX LSA Ward scorers require -mmacosx-version-min=26.2 or newer (Law 29)."
#endif
#include "mlx/backend/metal/kernels/steel/defines.h"
#include "mlx/backend/metal/kernels/steel/utils/integral_constant.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#endif
using namespace metal;

struct LSAMZFSelParams {
    uint T, pos0, indexDim, budgetBlocks, windowBlocks, listStride;
    uint scoreStride, rowStep, maxRow, bucketStride, candCap, markStride;
};

struct LSAMZFSelGeom {
    uint qRow;
    uint numBuckets;
    bool filter;
};

METAL_FUNC LSAMZFSelGeom lsa_mzf_sel_geom(constant LSAMZFSelParams& p, uint unit) {
    LSAMZFSelGeom g;
    g.qRow = (p.rowStep > 1u) ? min(unit * p.rowStep + (p.rowStep - 1u), p.maxRow - 1u) : unit;
    const uint totalBlocks = (p.pos0 + g.qRow + 1u) >> 2u;
    g.numBuckets = 0u;
    g.filter = false;
    if (totalBlocks <= 1u + p.budgetBlocks + p.windowBlocks) return g;
    const uint middleEnd = totalBlocks - p.windowBlocks;
    const uint numMiddle = middleEnd - 1u;
    const uint kEff = min(p.budgetBlocks, numMiddle);
    g.numBuckets = (middleEnd >> 7u) * 64u;
    g.filter = g.numBuckets > max(256u, kEff * 2u);
    return g;
}

METAL_FUNC uint lsa_mzf_float_to_u32(float x) {
    return qw_sortable_f32_u32(x);
}

// 1. M1-M4 Metal 3.2 simdgroup_half8x8 Ward-512 Stage-1 centroid scorer (BM=8 x BN=32, TG=128).
// Grid: ((numBuckets + 31) / 32, (T + 7) / 8, 1), Threadgroup: (128, 1, 1).
kernel void qwg_lsa_select_score_mma(
    device const half*        qIdx      [[buffer(0)]],
    device const half*        centroids [[buffer(1)]],
    device uint*              cScore    [[buffer(2)]],
    device atomic_uint*       uHist     [[buffer(3)]],
    constant LSAMZFSelParams& p         [[buffer(4)]],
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
    const uint bBase = tg.x * BN;

    threadgroup uint shQRow[BM];
    threadgroup uint shNumBuckets[BM];
    threadgroup uint shMaxBuckets;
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
            const LSAMZFSelGeom gm = lsa_mzf_sel_geom(p, unitBase + tid);
            shQRow[tid] = gm.qRow;
            shNumBuckets[tid] = gm.filter ? gm.numBuckets : 0u;
        } else {
            shQRow[tid] = 0u;
            shNumBuckets[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint mx = 0u;
        for (uint m = 0u; m < validM; ++m) mx = max(mx, shNumBuckets[m]);
        shMaxBuckets = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint maxBuckets = shMaxBuckets;
    if (bBase >= maxBuckets) return;
    const uint validN = min(BN, maxBuckets - bBase);
    const uint kBase = sg * 8u;
    const bool sgActive = (kBase < validN);
    simdgroup_float8x8 acc(0.0f);

    for (uint d64 = 0u; d64 < rawDim; d64 += 64u) {
        for (uint i = tid; i < BN * 16u; i += 128u) {
            const uint kIdx = i >> 4u, c4 = (i & 15u) * 4u;
            const half4 kv = (kIdx < validN)
                ? *(device const half4*)(centroids + uint64_t(bBase + kIdx) * rawDim + d64 + c4)
                : half4(0.0h);
            *(threadgroup half4*)(tgMem.mat.shK + kIdx * KSTRIDE + c4) = kv;
        }
        for (uint i = tid; i < BM * 16u; i += 128u) {
            const uint m = i >> 4u, c4 = (i & 15u) * 4u;
            const half4 qv = (m < validM && shNumBuckets[m] > bBase)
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
    const uint gb = bBase + kBase + c;
    uint u0 = 0u, u1 = 0u;
    bool ok0 = false, ok1 = false;
    if (sgActive) {
        threadgroup float* s = tgMem.mat.shS + sg * 64u;
        simdgroup_store(acc, s, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (r < validM && gb < shNumBuckets[r]) {
            u0 = lsa_mzf_float_to_u32(s[r * 8u + c]);
            cScore[uint64_t(unitBase + r) * p.bucketStride + gb] = u0;
            ok0 = true;
        }
        const uint r1 = r + 4u;
        if (r1 < validM && gb < shNumBuckets[r1]) {
            u1 = lsa_mzf_float_to_u32(s[r1 * 8u + c]);
            cScore[uint64_t(unitBase + r1) * p.bucketStride + gb] = u1;
            ok1 = true;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = 0u; m < validM; ++m) {
        atomic_store_explicit(&tgMem.hist[m][tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&tgMem.hist[m][tid + 128u], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ok0) atomic_fetch_add_explicit(&tgMem.hist[r][(u0 >> 24u) & 0xFFu], 1u, memory_order_relaxed);
    if (ok1) atomic_fetch_add_explicit(&tgMem.hist[r + 4u][(u1 >> 24u) & 0xFFu], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = 0u; m < validM; ++m) {
        const uint c0 = atomic_load_explicit(&tgMem.hist[m][tid], memory_order_relaxed);
        if (c0 != 0u) atomic_fetch_add_explicit(&uHist[(unitBase + m) * 512u + tid], c0, memory_order_relaxed);
        const uint c1 = atomic_load_explicit(&tgMem.hist[m][tid + 128u], memory_order_relaxed);
        if (c1 != 0u) atomic_fetch_add_explicit(&uHist[(unitBase + m) * 512u + tid + 128u], c1, memory_order_relaxed);
    }
}

#if !defined(QW_DISABLE_NAX)
using namespace mlx::steel;
typedef BaseNAXFrag::dtype_frag_t<half>  lsa_sel_nax_hfrag;
typedef BaseNAXFrag::dtype_frag_t<float> lsa_sel_nax_ffrag;

// 2. Apple10 Metal 4 NAX Ward-512 Stage-1 centroid scorer (BM=16 x BN=128, 17,536 B <= 19,114 B = 3 TGs/core).
// Grid: ((numBuckets + 127) / 128, (T + 15) / 16, 1), Threadgroup: (128, 1, 1).
kernel void qwg_lsa_select_score_nax(
    device const half*        qIdx      [[buffer(0)]],
    device const half*        centroids [[buffer(1)]],
    device uint*              cScore    [[buffer(2)]],
    device atomic_uint*       uHist     [[buffer(3)]],
    constant LSAMZFSelParams& p         [[buffer(4)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 16u, BN = 128u, KSTRIDE = 68u;
    const uint rawDim = p.indexDim & 0x1FFu;
    const uint unitBase = tg.y * BM;
    if (unitBase >= p.T || (rawDim != 64u && rawDim != 128u)) return;
    const uint validM = min(BM, p.T - unitBase);
    const uint bBase = tg.x * BN;

    threadgroup uint shQRow[BM];
    threadgroup uint shNumBuckets[BM];
    threadgroup uint shMaxBuckets;
    alignas(16) threadgroup union {
        half        shK[BN * KSTRIDE];
        atomic_uint hist[BM][256u];
    } tgMem;

    if (tid < BM) {
        if (tid < validM) {
            const LSAMZFSelGeom gm = lsa_mzf_sel_geom(p, unitBase + tid);
            shQRow[tid] = gm.qRow;
            shNumBuckets[tid] = gm.filter ? gm.numBuckets : 0u;
        } else {
            shQRow[tid] = 0u;
            shNumBuckets[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint mx = 0u;
        for (uint m = 0u; m < validM; ++m) mx = max(mx, shNumBuckets[m]);
        shMaxBuckets = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint maxBuckets = shMaxBuckets;
    if (bBase >= maxBuckets) return;
    const uint validN = min(BN, maxBuckets - bBase);
    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;
    const uint kCol0 = sg * 32u;
    const bool sgActive = (kCol0 < validN);
    const uint mLo = uint(sm), mHi = uint(sm + 8);
    const bool actLo = (mLo < validM) && (shNumBuckets[mLo] > bBase);
    const bool actHi = (mHi < validM) && (shNumBuckets[mHi] > bBase);
    device const half* qpLo = actLo ? (qIdx + uint64_t(shQRow[mLo]) * rawDim) : qIdx;
    device const half* qpHi = actHi ? (qIdx + uint64_t(shQRow[mHi]) * rawDim) : qIdx;
    threadgroup const half* shKSub = tgMem.shK + kCol0 * KSTRIDE;

    lsa_sel_nax_ffrag s[2] = {lsa_sel_nax_ffrag(0.0f), lsa_sel_nax_ffrag(0.0f)};
    STEEL_PRAGMA_NO_UNROLL
    for (uint d64 = 0u; d64 < rawDim; d64 += 64u) {
        for (uint i = tid; i < BN * 8u; i += 128u) {
            const uint kIdx = i >> 3u, c8 = (i & 7u) * 8u;
            const uint4 v4 = (kIdx < validN)
                ? *(device const uint4*)(centroids + uint64_t(bBase + kIdx) * rawDim + d64 + c8)
                : uint4(0u);
            *(threadgroup uint2*)(tgMem.shK + kIdx * KSTRIDE + c8)      = v4.xy;
            *(threadgroup uint2*)(tgMem.shK + kIdx * KSTRIDE + c8 + 4u) = v4.zw;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgActive) {
            STEEL_PRAGMA_NO_UNROLL
            for (short d = 0; d < 4; ++d) {
                lsa_sel_nax_hfrag qf, kf0, kf1;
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
                const uint gb = bBase + kCol0 + uint(f * 16 + sn + c);
                if (actLo && gb < shNumBuckets[mLo]) {
                    const uint u = lsa_mzf_float_to_u32(s[f][c]);
                    cScore[uint64_t(unitBase + mLo) * p.bucketStride + gb] = u;
                    atomic_fetch_add_explicit(&tgMem.hist[mLo][(u >> 24u) & 0xFFu], 1u, memory_order_relaxed);
                }
                if (actHi && gb < shNumBuckets[mHi]) {
                    const uint u = lsa_mzf_float_to_u32(s[f][4 + c]);
                    cScore[uint64_t(unitBase + mHi) * p.bucketStride + gb] = u;
                    atomic_fetch_add_explicit(&tgMem.hist[mHi][(u >> 24u) & 0xFFu], 1u, memory_order_relaxed);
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
#endif // !defined(QW_DISABLE_NAX)
