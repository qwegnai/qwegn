// qwemeans_coarse_scorers_nax.metal — Apple10 Metal 4 NAX + ZonoCone-8 e-means coarse/candidate
// scorers for MLA-DSA and Flash-Next QSA (<= 18,944 B bank-free TG SRAM = 3 TGs/core, 0 spills).
#if !defined(QW_DISABLE_NAX)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "Metal 4 NAX e-means scorers require -mmacosx-version-min=26.2 (Law 29)"
#endif
#include "mlx/backend/metal/kernels/steel/defines.h"
#include "mlx/backend/metal/kernels/steel/utils/integral_constant.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "../include/qw_emeans_coarse.metalh"
using namespace metal;
using namespace mlx::steel;

typedef BaseNAXFrag::dtype_frag_t<half>  em_nax_hfrag;
typedef BaseNAXFrag::dtype_frag_t<float> em_nax_ffrag;

// Streaming 0-spill 16-head x 32-key NAX weighted-ReLU block into registers (0 B shS TG SRAM).
METAL_FUNC void qw_emeans_nax_mla_16x32(
    device const half* qBase,
    threadgroup const float* wBase,
    threadgroup const half* shKSub,
    uint kStride,
    short sm,
    short sn,
    float scale,
    thread float (&keyAcc)[2][4],
    bool hasHi8 = true
) {
    em_nax_ffrag s[2] = {em_nax_ffrag(0.0f), em_nax_ffrag(0.0f)};
    STEEL_PRAGMA_NO_UNROLL
    for (short d = 0; d < 8; ++d) {
        em_nax_hfrag qf, kf0, kf1;
        const half4 q0 = *(device const half4*)(qBase + uint(sm) * 128u + uint(d) * 16u + uint(sn));
        const half4 q1 = hasHi8
            ? *(device const half4*)(qBase + uint(sm + 8) * 128u + uint(d) * 16u + uint(sn))
            : half4(0.0h);
        const half4 a0 = *(threadgroup const half4*)(shKSub + uint(sm) * kStride + uint(d) * 16u + uint(sn));
        const half4 a1 = *(threadgroup const half4*)(shKSub + uint(sm + 8) * kStride + uint(d) * 16u + uint(sn));
        const half4 b0 = *(threadgroup const half4*)(shKSub + uint(sm + 16) * kStride + uint(d) * 16u + uint(sn));
        const half4 b1 = *(threadgroup const half4*)(shKSub + uint(sm + 24) * kStride + uint(d) * 16u + uint(sn));
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; ++j) {
            qf[j]  = q0[j]; qf[4 + j]  = q1[j];
            kf0[j] = a0[j]; kf0[4 + j] = a1[j];
            kf1[j] = b0[j]; kf1[4 + j] = b1[j];
        }
        BaseNAXFrag::mma(s[0], s[1], qf, metal::false_type{}, kf0, kf1, metal::true_type{});
    }
    const float w0 = wBase[uint(sm)];
    const float w1 = hasHi8 ? wBase[uint(sm + 8)] : 0.0f;
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < 2; ++f) {
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; ++c) {
            keyAcc[f][c] += w0 * max(0.0f, s[f][c] * scale) + w1 * max(0.0f, s[f][4 + c] * scale);
        }
    }
}

METAL_FUNC void qw_emeans_nax_reduce_acc(thread float (&acc)[2][4]) {
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < 2; ++f) {
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; ++c) {
            float v = acc[f][c];
            v += simd_shuffle_xor(v, ushort(2));
            v += simd_shuffle_xor(v, ushort(4));
            v += simd_shuffle_xor(v, ushort(16));
            acc[f][c] = v;
        }
    }
}

METAL_FUNC void qw_emeans_flush_coarse_hist(
    threadgroup atomic_uint (*hist)[256u], device const ushort2* clusterSpans,
    device const uint* cScore, device atomic_uint* uHist, constant EmeansSelParams& p,
    uint unitBase, uint validM, uint c0, uint validN, uint tid, uint tgW
) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint m = 0u; m < validM; ++m) {
        for (uint b = tid; b < 256u; b += tgW) atomic_store_explicit(&hist[m][b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0u; m < validM; ++m) {
        const EmeansSelGeom gm = emeans_sel_geom(p, unitBase + m);
        if (!gm.dense && tid < validN && c0 + tid < gm.numClusters) {
            const uint gb = c0 + tid, spanCnt = uint(clusterSpans[gb].y);
            if (spanCnt > 0u) {
                const uint u = cScore[uint64_t(unitBase + m) * p.clusterStride + gb];
                atomic_fetch_add_explicit(&hist[m][(u >> 24u) & 0xFFu], spanCnt, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0u; m < validM; ++m) {
        for (uint b = tid; b < 256u; b += tgW) {
            const uint cnt = atomic_load_explicit(&hist[m][b], memory_order_relaxed);
            if (cnt != 0u) atomic_fetch_add_explicit(&uHist[(unitBase + m) * 512u + b], cnt, memory_order_relaxed);
        }
    }
}

// 1. Apple10 NAX MLA Stage-1 coarse centroid scorer (BM=8 x BN=64, 18,944 B <= 19,114 B = 3 TGs/core).
// Supports both exact multi-head (flags & 0x40 == 0) and Bipolar ZonoCone-8 upper-bound synergy (flags & 0x40 != 0).
// Grid: ((numClusters + 63) / 64, (T + 7) / 8, 1), TG: (128, 1, 1).
kernel void qwg_emeans_mla_score_coarse_nax(
    device const half*        mlaQOrZonoQ  [[buffer(0)]],
    device const float*       idxOrZonoW   [[buffer(1)]],
    device const half*        centroids    [[buffer(2)]],
    device const ushort2*     clusterSpans [[buffer(3)]],
    device uint*              cScore       [[buffer(4)]],
    device atomic_uint*       uHist        [[buffer(5)]],
    constant EmeansSelParams& p            [[buffer(6)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 8u, BN = 64u, KSTRIDE = 132u;
    const uint unitBase = tg.y * BM;
    if (unitBase >= p.T || p.indexDim != 128u) return;
    const uint validM = min(BM, p.T - unitBase);
    const EmeansSelGeom gLast = emeans_sel_geom(p, unitBase + validM - 1u);
    const uint c0 = tg.x * BN;
    if (gLast.dense || c0 >= gLast.numClusters) return;
    const uint validN = min(BN, gLast.numClusters - c0);

    alignas(16) threadgroup union {
        half        shK[BN * KSTRIDE];
        atomic_uint hist[BM][256u];
    } tgMem;
    threadgroup float shW[BM * 64u];

    for (uint i = tid; i < BN * 16u; i += 128u) {
        const uint kIdx = i >> 4u, c8 = (i & 15u) * 8u;
        const bool ok = (kIdx < validN) && (clusterSpans[c0 + kIdx].y > 0u);
        const uint4 v4 = ok ? *(device const uint4*)(centroids + uint64_t(c0 + kIdx) * 128ul + c8) : uint4(0u);
        *(threadgroup uint2*)(tgMem.shK + kIdx * KSTRIDE + c8)      = v4.xy;
        *(threadgroup uint2*)(tgMem.shK + kIdx * KSTRIDE + c8 + 4u) = v4.zw;
    }

    const bool useZono8 = (p.flags & 0x40u) != 0u;
    const bool allReLUScaled = (p.flags & 0x80u) != 0u;
    const uint nHeads = min(p.idxHeads, 64u);
    const uint wStride = useZono8 ? 8u : nHeads;
    const float wScale = allReLUScaled ? 0.08838834764831844f : 1.0f;
    for (uint i = tid; i < validM * wStride; i += 128u) {
        const uint m = i / wStride, h = i - m * wStride;
        const EmeansSelGeom gm = emeans_sel_geom(p, unitBase + m);
        const uint wRow = (useZono8 && !allReLUScaled) ? (unitBase + m) : gm.qRow;
        shW[m * 64u + h] = gm.dense ? 0.0f : (idxOrZonoW[uint64_t(wRow) * wStride + h] * wScale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sgM = sg >> 1u, sgN = sg & 1u;
    const uint kCol0 = sgN * 32u;
    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;
    const float scale = 0.08838834764831844f;
    threadgroup const half* shKSub = tgMem.shK + kCol0 * KSTRIDE;

    if (useZono8) {
        const uint qPairBase = sgM * 4u;
        if (qPairBase < validM && kCol0 < validN) {
            const size_t qChOff = allReLUScaled ? size_t(p.qChannels) : 0ul;
            const size_t qStride = qChOff + (8ul * 128ul);
            const bool isLin = (!allReLUScaled) && (sm == 7);
            STEEL_PRAGMA_NO_UNROLL
            for (uint pair = 0u; pair < 2u; ++pair) {
                const uint m0 = qPairBase + pair * 2u;
                if (m0 >= validM) break;
                const bool hasM1 = (m0 + 1u < validM);
                const EmeansSelGeom g0 = emeans_sel_geom(p, unitBase + m0);
                const uint qRow0 = allReLUScaled ? g0.qRow : (unitBase + m0);
                const uint qRow1 = hasM1
                    ? (allReLUScaled ? emeans_sel_geom(p, unitBase + m0 + 1u).qRow : (unitBase + m0 + 1u))
                    : qRow0;
                device const half* qp0 = mlaQOrZonoQ + uint64_t(qRow0) * qStride + qChOff;
                device const half* qp1 = hasM1 ? (mlaQOrZonoQ + uint64_t(qRow1) * qStride + qChOff) : qp0;
                em_nax_ffrag s[2] = {em_nax_ffrag(0.0f), em_nax_ffrag(0.0f)};
                STEEL_PRAGMA_NO_UNROLL
                for (short d = 0; d < 8; ++d) {
                    em_nax_hfrag qf, kf0, kf1;
                    const half4 v0 = *(device const half4*)(qp0 + uint(sm) * 128u + uint(d) * 16u + uint(sn));
                    const half4 v1 = hasM1 ? *(device const half4*)(qp1 + uint(sm) * 128u + uint(d) * 16u + uint(sn)) : half4(0.0h);
                    const half4 a0 = *(threadgroup const half4*)(shKSub + uint(sm) * KSTRIDE + uint(d) * 16u + uint(sn));
                    const half4 a1 = *(threadgroup const half4*)(shKSub + uint(sm + 8) * KSTRIDE + uint(d) * 16u + uint(sn));
                    const half4 b0 = *(threadgroup const half4*)(shKSub + uint(sm + 16) * KSTRIDE + uint(d) * 16u + uint(sn));
                    const half4 b1 = *(threadgroup const half4*)(shKSub + uint(sm + 24) * KSTRIDE + uint(d) * 16u + uint(sn));
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < 4; ++j) {
                        qf[j]  = v0[j]; qf[4 + j]  = v1[j];
                        kf0[j] = a0[j]; kf0[4 + j] = a1[j];
                        kf1[j] = b0[j]; kf1[4 + j] = b1[j];
                    }
                    BaseNAXFrag::mma(s[0], s[1], qf, metal::false_type{}, kf0, kf1, metal::true_type{});
                }
                const float w0 = shW[m0 * 64u + uint(sm)];
                const float w1 = hasM1 ? shW[(m0 + 1u) * 64u + uint(sm)] : 0.0f;
                float acc0[2][4], acc1[2][4];
                STEEL_PRAGMA_UNROLL
                for (short f = 0; f < 2; ++f) {
                    STEEL_PRAGMA_UNROLL
                    for (short c = 0; c < 4; ++c) {
                        const float v0 = s[f][c], v1 = s[f][4 + c];
                        acc0[f][c] = isLin ? (w0 * v0) : (w0 * max(0.0f, v0));
                        acc1[f][c] = isLin ? (w1 * v1) : (w1 * max(0.0f, v1));
                    }
                }
                qw_emeans_nax_reduce_acc(acc0);
                qw_emeans_nax_reduce_acc(acc1);
                if (sm == 0) {
                    if (!g0.dense) {
                        device uint* dst0 = cScore + uint64_t(unitBase + m0) * p.clusterStride;
                        STEEL_PRAGMA_UNROLL
                        for (short f = 0; f < 2; ++f) {
                            STEEL_PRAGMA_UNROLL
                            for (short c = 0; c < 4; ++c) {
                                const uint gb = c0 + kCol0 + uint(f * 16 + sn + c);
                                if (gb < g0.numClusters) {
                                    dst0[gb] = (clusterSpans[gb].y > 0u) ? emeans_nonzero_score_u32(acc0[f][c]) : 0u;
                                }
                            }
                        }
                    }
                    if (hasM1) {
                        const EmeansSelGeom g1 = emeans_sel_geom(p, unitBase + m0 + 1u);
                        if (!g1.dense) {
                            device uint* dst1 = cScore + uint64_t(unitBase + m0 + 1u) * p.clusterStride;
                            STEEL_PRAGMA_UNROLL
                            for (short f = 0; f < 2; ++f) {
                                STEEL_PRAGMA_UNROLL
                                for (short c = 0; c < 4; ++c) {
                                    const uint gb = c0 + kCol0 + uint(f * 16 + sn + c);
                                    if (gb < g1.numClusters) {
                                        dst1[gb] = (clusterSpans[gb].y > 0u) ? emeans_nonzero_score_u32(acc1[f][c]) : 0u;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    } else if (validM == 1u && (nHeads >> 4u) >= 2u) {
        const EmeansSelGeom g0 = emeans_sel_geom(p, unitBase);
        const uint nHeadChunks = nHeads >> 4u;
        float keyAcc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        if (!g0.dense && c0 + kCol0 < g0.numClusters) {
            device const half* qRow = mlaQOrZonoQ + uint64_t(g0.qRow) * (p.qChannels + p.idxHeads * 128u) + p.qChannels;
            STEEL_PRAGMA_NO_UNROLL
            for (uint hc = sgM; hc < nHeadChunks; hc += 2u) {
                qw_emeans_nax_mla_16x32(qRow + hc * 16u * 128u, shW + hc * 16u, shKSub, KSTRIDE, sm, sn, scale, keyAcc);
            }
            qw_emeans_nax_reduce_acc(keyAcc);
        }
        threadgroup float* shOut = shW + 64u + sgM * 64u;
        if (sm == 0) {
            STEEL_PRAGMA_UNROLL
            for (short f = 0; f < 2; ++f) {
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; ++c) shOut[kCol0 + uint(f * 16 + sn + c)] = keyAcc[f][c];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!g0.dense && tid < validN && c0 + tid < g0.numClusters) {
            const uint gb = c0 + tid;
            cScore[uint64_t(unitBase) * p.clusterStride + gb] = (clusterSpans[gb].y > 0u)
                ? emeans_nonzero_score_u32(shW[64u + tid] + shW[128u + tid]) : 0u;
        }
    } else {
        const uint qIdx0 = sgM * 4u;
        const uint nHeadChunks = (nHeads + 15u) >> 4u;
        if (qIdx0 < validM && kCol0 < validN) {
            STEEL_PRAGMA_NO_UNROLL
            for (uint mOff = 0u; mOff < 4u; ++mOff) {
                const uint m = qIdx0 + mOff;
                if (m >= validM) break;
                const EmeansSelGeom gm = emeans_sel_geom(p, unitBase + m);
                if (gm.dense || c0 + kCol0 >= gm.numClusters) continue;
                device const half* qRow = mlaQOrZonoQ + uint64_t(gm.qRow) * (p.qChannels + p.idxHeads * 128u) + p.qChannels;
                float keyAcc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                STEEL_PRAGMA_NO_UNROLL
                for (uint hc = 0u; hc < nHeadChunks; ++hc) {
                    qw_emeans_nax_mla_16x32(qRow + hc * 16u * 128u, shW + m * 64u + hc * 16u,
                                            shKSub, KSTRIDE, sm, sn, scale, keyAcc, hc * 16u + 8u < nHeads);
                }
                qw_emeans_nax_reduce_acc(keyAcc);
                if (sm == 0) {
                    device uint* dst = cScore + uint64_t(unitBase + m) * p.clusterStride;
                    STEEL_PRAGMA_UNROLL
                    for (short f = 0; f < 2; ++f) {
                        STEEL_PRAGMA_UNROLL
                        for (short c = 0; c < 4; ++c) {
                            const uint gb = c0 + kCol0 + uint(f * 16 + sn + c);
                            if (gb < gm.numClusters) {
                                dst[gb] = (clusterSpans[gb].y > 0u) ? emeans_nonzero_score_u32(keyAcc[f][c]) : 0u;
                            }
                        }
                    }
                }
            }
        }
    }

    qw_emeans_flush_coarse_hist(tgMem.hist, clusterSpans, cScore, uHist, p, unitBase, validM, c0, validN, tid, 128u);
}

// Helper: streaming 0-spill 16-head x 32-key QSA FP32-idxQ NAX raw dot slice into dotLo/dotHi.
METAL_FUNC void qw_emeans_nax_qsa_16x32(
    device const float* qBase, uint qStride, threadgroup const half* shKSub, uint kStride,
    short sm, short sn, thread float (&dotLo)[2][4], thread float (&dotHi)[2][4]
) {
    em_nax_ffrag s[2] = {em_nax_ffrag(0.0f), em_nax_ffrag(0.0f)};
    STEEL_PRAGMA_NO_UNROLL
    for (short d = 0; d < 8; ++d) {
        em_nax_hfrag qf, kf0, kf1;
        const float4 f0 = *(device const float4*)(qBase + uint(sm) * qStride + uint(d) * 16u + uint(sn));
        const float4 f1 = *(device const float4*)(qBase + uint(sm + 8) * qStride + uint(d) * 16u + uint(sn));
        const half4 a0 = *(threadgroup const half4*)(shKSub + uint(sm) * kStride + uint(d) * 16u + uint(sn));
        const half4 a1 = *(threadgroup const half4*)(shKSub + uint(sm + 8) * kStride + uint(d) * 16u + uint(sn));
        const half4 b0 = *(threadgroup const half4*)(shKSub + uint(sm + 16) * kStride + uint(d) * 16u + uint(sn));
        const half4 b1 = *(threadgroup const half4*)(shKSub + uint(sm + 24) * kStride + uint(d) * 16u + uint(sn));
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; ++j) {
            qf[j]  = half(f0[j]); qf[4 + j]  = half(f1[j]);
            kf0[j] = a0[j];       kf0[4 + j] = a1[j];
            kf1[j] = b0[j];       kf1[4 + j] = b1[j];
        }
        BaseNAXFrag::mma(s[0], s[1], qf, metal::false_type{}, kf0, kf1, metal::true_type{});
    }
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < 2; ++f) {
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; ++c) { dotLo[f][c] += s[f][c]; dotHi[f][c] += s[f][4 + c]; }
    }
}

METAL_FUNC void qw_emeans_nax_qsa_relu_commit(
    float scale, thread const float (&dotLo)[2][4], thread const float (&dotHi)[2][4], thread float (&keyAcc)[2][4]
) {
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < 2; ++f) {
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; ++c) {
            keyAcc[f][c] += max(0.0f, dotLo[f][c] * scale) + max(0.0f, dotHi[f][c] * scale);
        }
    }
}

// Helper: stage 64 candidate 128-dim slices (FP16 or Split-SoA Polar-LM4) into bank-free shK[64 * 132].
METAL_FUNC void qw_emeans_stage_pool_shk(
    device const uchar* pooled,
    uint64_t polarRmsOff,
    uint rawDim,
    uint halfChunk,
    bool flatContig,
    uint minPool,
    uint i0,
    uint tileCnt,
    uint unit,
    uint candCap,
    device const uint* candPools,
    threadgroup half* shK,
    uint tid,
    uint tgWidth
) {
    constexpr uint BN = 64u, KSTRIDE = 132u;
    if (polarRmsOff == 0ul) {
        device const half* pk = (device const half*)pooled;
        const size_t dOff = size_t(halfChunk) * 128ul;
        for (uint i = tid; i < BN * 16u; i += tgWidth) {
            const uint kSlot = i >> 4u, c8 = (i & 15u) * 8u;
            uint4 v4 = uint4(0u);
            if (kSlot < tileCnt) {
                const uint m = flatContig ? (minPool + i0 + kSlot) : candPools[uint64_t(unit) * candCap + i0 + kSlot];
                v4 = *(device const uint4*)(pk + uint64_t(m) * rawDim + dOff + c8);
            }
            *(threadgroup uint2*)(shK + kSlot * KSTRIDE + c8)      = v4.xy;
            *(threadgroup uint2*)(shK + kSlot * KSTRIDE + c8 + 4u) = v4.zw;
        }
    } else {
        device const half* keyRms = (device const half*)(pooled + polarRmsOff);
        const uint poolNibbleBytes = rawDim >> 1u;
        const size_t chunkOff = size_t(halfChunk) * 64ul;
        for (uint i = tid; i < BN * 4u; i += tgWidth) {
            const uint kSlot = i >> 2u, q4Idx = i & 3u, c32 = q4Idx * 32u;
            threadgroup half* dst = shK + kSlot * KSTRIDE + c32;
            if (kSlot < tileCnt) {
                const uint m = flatContig ? (minPool + i0 + kSlot) : candPools[uint64_t(unit) * candCap + i0 + kSlot];
                const half rms = keyRms[m];
                const uint4 p4 = *((device const uint4*)(pooled + uint64_t(m) * poolNibbleBytes + chunkOff) + q4Idx);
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
}

// 2. Apple10 NAX MLA Stage-2 candidate pool scorer (FP16 or 66 B Polar-LM4, 4-SG head-chunk split).
// Grid: ((maxCand + 63) / 64, T, 1), TG: (128, 1, 1), 17,664 B <= 19,114 B = 3 TGs/core.
kernel void qwg_emeans_mla_score_cands_nax(
    device const half*        mlaQFull   [[buffer(0)]],
    device const float*       idxWeights [[buffer(1)]],
    device const uchar*       pooled     [[buffer(2)]],
    device const uint*        candState  [[buffer(3)]],
    device const uint*        candPools  [[buffer(4)]],
    device uint*              candU      [[buffer(5)]],
    constant EmeansSelParams& p          [[buffer(6)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BN = 64u, KSTRIDE = 132u;
    const uint unit = tg.y;
    if (unit >= p.T || p.indexDim != 128u) return;
    const EmeansSelGeom g = emeans_sel_geom(p, unit);
    if (g.dense) return;
    const bool flatContig = (p.probeClusters == 0u && g.numMiddle <= p.candCap);
    if (!flatContig && candState[unit * 2u + 1u] != 0u) return;
    const uint nCand = flatContig ? g.numMiddle : min(candState[unit * 2u], p.candCap);
    const uint i0 = tg.x * BN;
    if (i0 >= nCand) return;
    const uint tileCnt = min(BN, nCand - i0);

    threadgroup half  shK[BN * KSTRIDE];
    threadgroup float shW[64u];
    threadgroup float shOut[128u];

    qw_emeans_stage_pool_shk(pooled, emeans_polar_rms_byte_off(p.flags), 128u, 0u,
                             flatContig, g.minPool, i0, tileCnt, unit, p.candCap, candPools, shK, tid, 128u);
    const uint nHeads = min(p.idxHeads, 64u);
    if (tid < 64u) shW[tid] = (tid < nHeads) ? idxWeights[uint64_t(g.qRow) * p.idxHeads + tid] : 0.0f;
    shOut[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sgM = sg >> 1u, sgN = sg & 1u;
    const uint kCol0 = sgN * 32u;
    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;
    const float scale = 0.08838834764831844f;
    const uint nHeadChunks = (nHeads + 15u) >> 4u;
    device const half* qRow = mlaQFull + uint64_t(g.qRow) * (p.qChannels + p.idxHeads * 128u) + p.qChannels;

    float keyAcc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    if (kCol0 < tileCnt && sgM < nHeadChunks) {
        threadgroup const half* shKSub = shK + kCol0 * KSTRIDE;
        STEEL_PRAGMA_NO_UNROLL
        for (uint hc = sgM; hc < nHeadChunks; hc += 2u) {
            qw_emeans_nax_mla_16x32(qRow + hc * 16u * 128u, shW + hc * 16u, shKSub, KSTRIDE, sm, sn, scale, keyAcc, hc * 16u + 8u < nHeads);
        }
        qw_emeans_nax_reduce_acc(keyAcc);
    }
    if (sm == 0) {
        threadgroup float* dstOut = shOut + sgM * 64u;
        STEEL_PRAGMA_UNROLL
        for (short f = 0; f < 2; ++f) {
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; ++c) dstOut[kCol0 + uint(f * 16 + sn + c)] = keyAcc[f][c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < tileCnt) {
        candU[uint64_t(unit) * p.candCap + i0 + tid] = emeans_float_to_u32(shOut[tid] + shOut[64u + tid]);
    }
}

// 3. Apple10 NAX QSA Stage-1 coarse centroid scorer (BM=8 x BN=64, DI=128|256, 16,896 B <= 19,114 B = 3 TGs/core).
// Grid: ((numClusters + 63) / 64, (T + 7) / 8, 1), TG: (64 for NI==4 & T<=4 & DI==128, else 128, 1, 1).
kernel void qwg_emeans_qsa_score_coarse_nax(
    device const float*       idxQ         [[buffer(0)]],
    device const half*        centroids    [[buffer(1)]],
    device const ushort2*     clusterSpans [[buffer(2)]],
    device uint*              cScore       [[buffer(3)]],
    device atomic_uint*       uHist        [[buffer(4)]],
    constant EmeansSelParams& p            [[buffer(5)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint2 tptg [[threads_per_threadgroup]]
) {
    constexpr uint BM = 8u, BN = 64u, KSTRIDE = 132u;
    const uint DI = (p.indexDim > 0u) ? p.indexDim : 128u;
    const uint NI = (p.idxHeads > 0u) ? p.idxHeads : 4u;
    const uint unitBase = tg.y * BM;
    if (unitBase >= p.T || (DI != 128u && DI != 256u) || (NI != 4u && (NI & 15u) != 0u)) return;
    const uint validM = min(BM, p.T - unitBase);
    const EmeansSelGeom gLast = emeans_sel_geom(p, unitBase + validM - 1u);
    const uint c0 = tg.x * BN;
    if (gLast.dense || c0 >= gLast.numClusters) return;
    const uint validN = min(BN, gLast.numClusters - c0);
    const uint nHalfChunks = DI >> 7u;

    alignas(16) threadgroup union {
        half        shK[BN * KSTRIDE];
        atomic_uint hist[BM][256u];
    } tgMem;

    auto loadCentChunk = [&](uint halfChunk) {
        const size_t dOff = size_t(halfChunk) * 128ul;
        for (uint i = tid; i < BN * 16u; i += tptg.x) {
            const uint kIdx = i >> 4u, c8 = (i & 15u) * 8u;
            const bool ok = (kIdx < validN) && (clusterSpans[c0 + kIdx].y > 0u);
            const uint4 v4 = ok ? *(device const uint4*)(centroids + uint64_t(c0 + kIdx) * DI + dOff + c8) : uint4(0u);
            *(threadgroup uint2*)(tgMem.shK + kIdx * KSTRIDE + c8)      = v4.xy;
            *(threadgroup uint2*)(tgMem.shK + kIdx * KSTRIDE + c8 + 4u) = v4.zw;
        }
    };

    const uint sgM = sg >> 1u, sgN = sg & 1u;
    const uint qIdx0 = sgM * 4u, kCol0 = sgN * 32u;
    const bool sgActive = (qIdx0 < validM && kCol0 < validN);
    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;
    const float scale = (DI == 256u) ? 0.0625f : 0.08838834764831844f;
    threadgroup const half* shKSub = tgMem.shK + kCol0 * KSTRIDE;

    if (NI == 4u) {
        const uint rLo = qIdx0 + uint(sm >> 2), hLo = uint(sm & 3);
        const uint rHi = qIdx0 + 2u + uint(sm >> 2), hHi = uint(sm & 3);
        const uint gRowLo = (rLo < validM) ? emeans_sel_geom(p, unitBase + rLo).qRow : 0u;
        const uint gRowHi = (rHi < validM) ? emeans_sel_geom(p, unitBase + rHi).qRow : 0u;
        em_nax_ffrag s[2] = {em_nax_ffrag(0.0f), em_nax_ffrag(0.0f)};
        for (uint halfChunk = 0u; halfChunk < nHalfChunks; ++halfChunk) {
            if (halfChunk > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            loadCentChunk(halfChunk);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgActive) {
                const uint dBase = halfChunk * 128u;
                STEEL_PRAGMA_NO_UNROLL
                for (short d = 0; d < 8; ++d) {
                    em_nax_hfrag qf, kf0, kf1;
                    const float4 f0 = (rLo < validM)
                        ? *(device const float4*)(idxQ + (uint64_t(gRowLo) * 4ul + hLo) * DI + dBase + uint(d) * 16u + uint(sn))
                        : float4(0.0f);
                    const float4 f1 = (rHi < validM)
                        ? *(device const float4*)(idxQ + (uint64_t(gRowHi) * 4ul + hHi) * DI + dBase + uint(d) * 16u + uint(sn))
                        : float4(0.0f);
                    const half4 a0 = *(threadgroup const half4*)(shKSub + uint(sm) * KSTRIDE + uint(d) * 16u + uint(sn));
                    const half4 a1 = *(threadgroup const half4*)(shKSub + uint(sm + 8) * KSTRIDE + uint(d) * 16u + uint(sn));
                    const half4 b0 = *(threadgroup const half4*)(shKSub + uint(sm + 16) * KSTRIDE + uint(d) * 16u + uint(sn));
                    const half4 b1 = *(threadgroup const half4*)(shKSub + uint(sm + 24) * KSTRIDE + uint(d) * 16u + uint(sn));
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < 4; ++j) {
                        qf[j]  = half(f0[j]); qf[4 + j]  = half(f1[j]);
                        kf0[j] = a0[j];       kf0[4 + j] = a1[j];
                        kf1[j] = b0[j];       kf1[4 + j] = b1[j];
                    }
                    BaseNAXFrag::mma(s[0], s[1], qf, metal::false_type{}, kf0, kf1, metal::true_type{});
                }
            }
        }
        if (sgActive) {
            float accLo[2][4], accHi[2][4];
            STEEL_PRAGMA_UNROLL
            for (short f = 0; f < 2; ++f) {
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; ++c) {
                    float vLo = max(0.0f, s[f][c] * scale);
                    vLo += simd_shuffle_xor(vLo, ushort(2));
                    vLo += simd_shuffle_xor(vLo, ushort(4));
                    accLo[f][c] = vLo;
                    float vHi = max(0.0f, s[f][4 + c] * scale);
                    vHi += simd_shuffle_xor(vHi, ushort(2));
                    vHi += simd_shuffle_xor(vHi, ushort(4));
                    accHi[f][c] = vHi;
                }
            }
            if ((sm & 3) == 0) {
                for (uint sub = 0u; sub < 2u; ++sub) {
                    const uint m = qIdx0 + uint(sm >> 2) + sub * 2u;
                    if (m < validM) {
                        const EmeansSelGeom gm = emeans_sel_geom(p, unitBase + m);
                        if (!gm.dense) {
                            device uint* dst = cScore + uint64_t(unitBase + m) * p.clusterStride;
                            STEEL_PRAGMA_UNROLL
                            for (short f = 0; f < 2; ++f) {
                                STEEL_PRAGMA_UNROLL
                                for (short c = 0; c < 4; ++c) {
                                    const uint gb = c0 + kCol0 + uint(f * 16 + sn + c);
                                    if (gb < gm.numClusters) {
                                        const float scVal = (sub == 0u) ? accLo[f][c] : accHi[f][c];
                                        dst[gb] = (clusterSpans[gb].y > 0u) ? emeans_nonzero_score_u32(scVal) : 0u;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        if (DI == 128u) {
            loadCentChunk(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint nHeadChunks = NI >> 4u;
        STEEL_PRAGMA_NO_UNROLL
        for (uint mOff = 0u; mOff < 4u; ++mOff) {
            const uint m = qIdx0 + mOff;
            const EmeansSelGeom gm = (m < validM) ? emeans_sel_geom(p, unitBase + m) : gLast;
            const bool rowValid = sgActive && (m < validM) && !gm.dense && (c0 + kCol0 < gm.numClusters);
            if (DI == 128u && !rowValid) continue;
            float keyAcc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            STEEL_PRAGMA_NO_UNROLL
            for (uint hc = 0u; hc < nHeadChunks; ++hc) {
                float dotLo[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}}, dotHi[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
                for (uint halfChunk = 0u; halfChunk < nHalfChunks; ++halfChunk) {
                    if (DI == 256u) {
                        if (mOff > 0u || hc > 0u || halfChunk > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                        loadCentChunk(halfChunk);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    if (rowValid) {
                        device const float* qBase = idxQ + (uint64_t(gm.qRow) * NI + hc * 16u) * DI + halfChunk * 128ul;
                        qw_emeans_nax_qsa_16x32(qBase, DI, shKSub, KSTRIDE, sm, sn, dotLo, dotHi);
                    }
                }
                if (rowValid) qw_emeans_nax_qsa_relu_commit(scale, dotLo, dotHi, keyAcc);
            }
            if (rowValid) {
                qw_emeans_nax_reduce_acc(keyAcc);
                if (sm == 0) {
                    device uint* dst = cScore + uint64_t(unitBase + m) * p.clusterStride;
                    STEEL_PRAGMA_UNROLL
                    for (short f = 0; f < 2; ++f) {
                        STEEL_PRAGMA_UNROLL
                        for (short c = 0; c < 4; ++c) {
                            const uint gb = c0 + kCol0 + uint(f * 16 + sn + c);
                            if (gb < gm.numClusters) {
                                dst[gb] = (clusterSpans[gb].y > 0u) ? emeans_nonzero_score_u32(keyAcc[f][c]) : 0u;
                            }
                        }
                    }
                }
            }
        }
    }

    qw_emeans_flush_coarse_hist(tgMem.hist, clusterSpans, cScore, uHist, p, unitBase, validM, c0, validN, tid, tptg.x);
}

// 4. Apple10 NAX QSA Stage-2 candidate pool scorer (FP16 or Polar-LM4, DI=128|256, TG=64 for NI==4 -> 0% idle SGs).
// Grid: ((maxCand + 63) / 64, T, 1), TG: (64 for NI==4, else 128, 1, 1), 17,408 B <= 19,114 B = 3 TGs/core.
kernel void qwg_emeans_qsa_score_cands_nax(
    device const float*       idxQ      [[buffer(0)]],
    device const uchar*       pooled    [[buffer(1)]],
    device const uint*        candState [[buffer(2)]],
    device const uint*        candPools [[buffer(3)]],
    device uint*              candU     [[buffer(4)]],
    constant EmeansSelParams& p         [[buffer(5)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint2 tptg [[threads_per_threadgroup]]
) {
    constexpr uint BN = 64u, KSTRIDE = 132u;
    const uint DI = (p.indexDim > 0u) ? p.indexDim : 128u;
    const uint NI = (p.idxHeads > 0u) ? p.idxHeads : 4u;
    const uint unit = tg.y;
    if (unit >= p.T || (DI != 128u && DI != 256u) || (NI != 4u && (NI & 15u) != 0u)) return;
    const EmeansSelGeom g = emeans_sel_geom(p, unit);
    if (g.dense) return;
    const bool flatContig = (p.probeClusters == 0u && g.numMiddle <= p.candCap);
    if (!flatContig && candState[unit * 2u + 1u] != 0u) return;
    const uint nCand = flatContig ? g.numMiddle : min(candState[unit * 2u], p.candCap);
    const uint i0 = tg.x * BN;
    if (i0 >= nCand) return;
    const uint tileCnt = min(BN, nCand - i0);
    const uint nHalfChunks = DI >> 7u;
    const uint64_t polarRmsOff = emeans_polar_rms_byte_off(p.flags);

    threadgroup half  shK[BN * KSTRIDE];
    threadgroup float shOut[128u];

    for (uint i = tid; i < 128u; i += tptg.x) shOut[i] = 0.0f;
    const uint sgM = sg >> 1u, sgN = sg & 1u;
    const uint kCol0 = sgN * 32u;
    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;
    const float scale = (DI == 256u) ? 0.0625f : 0.08838834764831844f;
    threadgroup const half* shKSub = shK + kCol0 * KSTRIDE;

    if (NI == 4u) {
        const bool activeH = (sgM == 0u) && (kCol0 < tileCnt) && (sm < 4);
        const uint h = activeH ? uint(sm) : 0u;
        em_nax_ffrag s[2] = {em_nax_ffrag(0.0f), em_nax_ffrag(0.0f)};
        for (uint halfChunk = 0u; halfChunk < nHalfChunks; ++halfChunk) {
            if (halfChunk > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            qw_emeans_stage_pool_shk(pooled, polarRmsOff, DI, halfChunk, flatContig,
                                     g.minPool, i0, tileCnt, unit, p.candCap, candPools, shK, tid, tptg.x);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgM == 0u && kCol0 < tileCnt) {
                device const float* qBase = idxQ + (uint64_t(g.qRow) * 4ul + h) * DI + halfChunk * 128ul;
                STEEL_PRAGMA_NO_UNROLL
                for (short d = 0; d < 8; ++d) {
                    em_nax_hfrag qf, kf0, kf1;
                    const float4 f0 = activeH ? *(device const float4*)(qBase + uint(d) * 16u + uint(sn)) : float4(0.0f);
                    const half4 a0 = *(threadgroup const half4*)(shKSub + uint(sm) * KSTRIDE + uint(d) * 16u + uint(sn));
                    const half4 a1 = *(threadgroup const half4*)(shKSub + uint(sm + 8) * KSTRIDE + uint(d) * 16u + uint(sn));
                    const half4 b0 = *(threadgroup const half4*)(shKSub + uint(sm + 16) * KSTRIDE + uint(d) * 16u + uint(sn));
                    const half4 b1 = *(threadgroup const half4*)(shKSub + uint(sm + 24) * KSTRIDE + uint(d) * 16u + uint(sn));
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < 4; ++j) {
                        qf[j]  = half(f0[j]); qf[4 + j]  = 0.0h;
                        kf0[j] = a0[j];       kf0[4 + j] = a1[j];
                        kf1[j] = b0[j];       kf1[4 + j] = b1[j];
                    }
                    BaseNAXFrag::mma(s[0], s[1], qf, metal::false_type{}, kf0, kf1, metal::true_type{});
                }
            }
        }
        if (sgM != 0u || kCol0 >= tileCnt) return;
        float acc[2][4];
        STEEL_PRAGMA_UNROLL
        for (short f = 0; f < 2; ++f) {
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; ++c) {
                float v = activeH ? max(0.0f, s[f][c] * scale) : 0.0f;
                v += simd_shuffle_xor(v, ushort(2));
                v += simd_shuffle_xor(v, ushort(4));
                acc[f][c] = v;
            }
        }
        if (sm == 0) {
            device uint* dst = candU + uint64_t(unit) * p.candCap + i0 + kCol0;
            STEEL_PRAGMA_UNROLL
            for (short f = 0; f < 2; ++f) {
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; ++c) {
                    const uint col = kCol0 + uint(f * 16 + sn + c);
                    if (col < tileCnt) dst[uint(f * 16 + sn + c)] = emeans_float_to_u32(acc[f][c]);
                }
            }
        }
        return;
    }

    if (DI == 128u) {
        qw_emeans_stage_pool_shk(pooled, polarRmsOff, DI, 0u, flatContig,
                                 g.minPool, i0, tileCnt, unit, p.candCap, candPools, shK, tid, tptg.x);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint nHeadChunks = NI >> 4u;
    float keyAcc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    STEEL_PRAGMA_NO_UNROLL
    for (uint hcBase = 0u; hcBase < nHeadChunks; hcBase += 2u) {
        const uint hc = hcBase + sgM;
        const bool hcValid = (kCol0 < tileCnt) && (hc < nHeadChunks);
        float dotLo[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}}, dotHi[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        for (uint halfChunk = 0u; halfChunk < nHalfChunks; ++halfChunk) {
            if (DI == 256u) {
                if (hcBase > 0u || halfChunk > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                qw_emeans_stage_pool_shk(pooled, polarRmsOff, DI, halfChunk, flatContig,
                                         g.minPool, i0, tileCnt, unit, p.candCap, candPools, shK, tid, tptg.x);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (hcValid) {
                device const float* qBase = idxQ + (uint64_t(g.qRow) * NI + hc * 16u) * DI + halfChunk * 128ul;
                qw_emeans_nax_qsa_16x32(qBase, DI, shKSub, KSTRIDE, sm, sn, dotLo, dotHi);
            }
        }
        if (hcValid) qw_emeans_nax_qsa_relu_commit(scale, dotLo, dotHi, keyAcc);
    }
    if (kCol0 < tileCnt && sgM < nHeadChunks) qw_emeans_nax_reduce_acc(keyAcc);
    if (sm == 0) {
        threadgroup float* dstOut = shOut + sgM * 64u;
        STEEL_PRAGMA_UNROLL
        for (short f = 0; f < 2; ++f) {
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; ++c) dstOut[kCol0 + uint(f * 16 + sn + c)] = keyAcc[f][c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < tileCnt) candU[uint64_t(unit) * p.candCap + i0 + tid] = emeans_float_to_u32(shOut[tid] + shOut[64u + tid]);
}
#endif // !defined(QW_DISABLE_NAX)
