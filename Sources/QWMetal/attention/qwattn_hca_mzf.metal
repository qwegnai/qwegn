// qwattn_hca_mzf.metal — Learned-indexer HCA MZF-KV kernels:
// Split-SoA Polar-LM4 L1 (contiguous) and L2 (gathered candidate blocks) scorers
// for both M1-M4 (simdgroup_half8x8 MMA, 0 spills, 4 TGs/core) and Apple10 NAX (BN=64, 0 spills, 3 TGs/core).

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "../include/qw_mla_mzf.metalh"
using namespace metal;

struct HCAIdxMZFScoreParams {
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
    uint polarRmsByteOff;
};

// 1. Universal M1-M4 Polar-LM4 Level-1 MMA scorer (BM=4 x BN=32, 13,696 B TG SRAM, 4 TGs/core, 0 B spill).
// Grid: ((maxCols + 31) / 32, (batchRows + 3) / 4, 1), Threadgroup: (128, 1, 1).
kernel void qwg_hca_mzf_idx_score_l1_lm4(
    device const half*              indexQ [[buffer(0)]],
    device const float*             indexW [[buffer(1)]],
    device const uchar*             indexK [[buffer(2)]],
    device float*                   scores [[buffer(3)]],
    constant HCAIdxMZFScoreParams&  p      [[buffer(4)]],
    uint2                           tg     [[threadgroup_position_in_grid]],
    uint                            tid    [[thread_index_in_threadgroup]],
    uint                            sg     [[simdgroup_index_in_threadgroup]],
    uint                            lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 4u, BN = 32u, QSTRIDE = 132u, KSTRIDE = 132u;
    const uint t0 = tg.y * BM;
    if (t0 >= p.batchRows || p.indexHeadDim != 128u || p.indexHeads > 64u) return;
    const uint validM = min(BM, p.batchRows - t0);
    const uint k0 = tg.x * BN;
    if (k0 >= p.maxCols) return;
    const uint validN = min(BN, p.maxCols - k0);
    const uint maxComp = (p.pos0 + p.rowOffset + t0 + validM) / p.compressRatio;

    alignas(16) threadgroup union {
        half  shQ[16u * QSTRIDE];
        float shS[4u * 128u];
    } tgScratch;
    alignas(16) threadgroup half  shK[BN * KSTRIDE];
    threadgroup float             shW[BM * 64u];

    const uint wTot = validM * p.indexHeads;
    for (uint i = tid; i < wTot; i += 128u) {
        const uint q = i / p.indexHeads, h = i - q * p.indexHeads;
        shW[q * 64u + h] = indexW[(size_t)(p.rowOffset + t0 + q) * p.indexHeads + h];
    }
    device const half* rmsBase = (device const half*)(indexK + (size_t)p.polarRmsByteOff);
    {
        const uint kIdx = tid >> 2u, q4Idx = tid & 3u, c32 = q4Idx * 32u;
        threadgroup half* dst = shK + kIdx * KSTRIDE + c32;
        const uint s = k0 + kIdx;
        if (kIdx < validN && s < maxComp) {
            const half rms = rmsBase[s];
            const uint4 p4 = *((device const uint4*)(indexK + (size_t)s * 64ul) + q4Idx);
            qw_mla_mzf_unpack_lm4_8(p4.x, rms, dst +  0u);
            qw_mla_mzf_unpack_lm4_8(p4.y, rms, dst +  8u);
            qw_mla_mzf_unpack_lm4_8(p4.z, rms, dst + 16u);
            qw_mla_mzf_unpack_lm4_8(p4.w, rms, dst + 24u);
        } else {
            #pragma unroll
            for (uint z = 0u; z < 8u; ++z) *((threadgroup half4*)dst + z) = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kBase = sg * 8u;
    const bool sgActive = (kBase < validN);
    const uint c4 = lane * 4u;

    if (validM == 1u) {
        device const half* qTok = indexQ + (size_t)(p.rowOffset + t0) * p.indexHeads * 128ul;
        const uint hGrp = lane >> 3u, kLoc = lane & 7u;
        float tot = 0.0f;
        for (uint hOff = 0u; hOff < p.indexHeads; hOff += 16u) {
            const uint hRem = min(16u, p.indexHeads - hOff);
            for (uint row = sg; row < 16u; row += 4u) {
                *(threadgroup half4*)(tgScratch.shQ + row * QSTRIDE + c4) =
                    (row < hRem) ? *(device const half4*)(qTok + (size_t)(hOff + row) * 128ul + c4) : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
            if (sgActive) {
                threadgroup const half* sgK = shK + kBase * KSTRIDE;
                for (uint d = 0u; d < 16u; ++d) {
                    simdgroup_half8x8 kf, qf;
                    simdgroup_load(kf, sgK + d * 8u, KSTRIDE, ulong2(0, 0), true);
                    simdgroup_load(qf, tgScratch.shQ + 0u * QSTRIDE + d * 8u, QSTRIDE);
                    simdgroup_multiply_accumulate(acc0, qf, kf, acc0);
                    if (hRem > 8u) {
                        simdgroup_load(qf, tgScratch.shQ + 8u * QSTRIDE + d * 8u, QSTRIDE);
                        simdgroup_multiply_accumulate(acc1, qf, kf, acc1);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgActive) {
                threadgroup float* s = tgScratch.shS + sg * 128u;
                simdgroup_store(acc0, s + 0u, 8u);
                if (hRem > 8u) simdgroup_store(acc1, s + 64u, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                float part = 0.0f;
                const uint hBase = hGrp * 4u;
                #pragma unroll
                for (uint hs = 0u; hs < 4u; ++hs) {
                    const uint hr = hBase + hs;
                    if (hr < hRem) {
                        part = fma(shW[hOff + hr], max(0.0f, s[hr * 8u + kLoc]), part);
                    }
                }
                part += simd_shuffle_xor(part, 8u);
                part += simd_shuffle_xor(part, 16u);
                tot += part;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sgActive && lane < 8u && kBase + lane < validN) {
            const uint sIdx = k0 + kBase + lane;
            const uint compLen = (p.pos0 + p.rowOffset + t0 + 1u) / p.compressRatio;
            scores[(size_t)t0 * p.scoreStride + sIdx] = (sIdx < compLen) ? tot : -INFINITY;
        }
        return;
    }

    const uint qLane = lane >> 3u, kLoc = lane & 7u;
    float tot = 0.0f;
    for (uint hOff = 0u; hOff < p.indexHeads; hOff += 4u) {
        const uint hRem = min(4u, p.indexHeads - hOff);
        for (uint row = sg; row < 16u; row += 4u) {
            const uint q = row >> 2u, hs = row & 3u;
            if (q < validM && hs < hRem) {
                const uint t = p.rowOffset + t0 + q;
                *(threadgroup half4*)(tgScratch.shQ + row * QSTRIDE + c4) =
                    *(device const half4*)(indexQ + ((size_t)t * p.indexHeads + hOff + hs) * 128ul + c4);
            } else {
                *(threadgroup half4*)(tgScratch.shQ + row * QSTRIDE + c4) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
        if (sgActive) {
            threadgroup const half* sgK = shK + kBase * KSTRIDE;
            for (uint d = 0u; d < 16u; ++d) {
                simdgroup_half8x8 kf, qf;
                simdgroup_load(kf, sgK + d * 8u, KSTRIDE, ulong2(0, 0), true);
                simdgroup_load(qf, tgScratch.shQ + 0u * QSTRIDE + d * 8u, QSTRIDE);
                simdgroup_multiply_accumulate(acc0, qf, kf, acc0);
                if (validM > 2u) {
                    simdgroup_load(qf, tgScratch.shQ + 8u * QSTRIDE + d * 8u, QSTRIDE);
                    simdgroup_multiply_accumulate(acc1, qf, kf, acc1);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgActive) {
            threadgroup float* s = tgScratch.shS + sg * 128u;
            simdgroup_store(acc0, s + 0u, 8u);
            if (validM > 2u) simdgroup_store(acc1, s + 64u, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (qLane < validM) {
                #pragma unroll
                for (uint hs = 0u; hs < 4u; ++hs) {
                    if (hs < hRem) {
                        tot = fma(shW[qLane * 64u + hOff + hs], max(0.0f, s[(qLane * 4u + hs) * 8u + kLoc]), tot);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sgActive && qLane < validM && kBase + kLoc < validN) {
        const uint sIdx = k0 + kBase + kLoc;
        const uint compLen = (p.pos0 + p.rowOffset + t0 + qLane + 1u) / p.compressRatio;
        scores[(size_t)(t0 + qLane) * p.scoreStride + sIdx] = (sIdx < compLen) ? tot : -INFINITY;
    }
}

// 2. Universal M1-M4 Polar-LM4 Level-2 candidate MMA scorer (BM=1 x BN=32, 12,960 B TG SRAM, 4 TGs/core, 0 B spill).
// Grid: ((maxCols + 31) / 32, batchRows, 1), Threadgroup: (128, 1, 1).
kernel void qwg_hca_mzf_idx_score_l2_lm4(
    device const half*              indexQ         [[buffer(0)]],
    device const float*             indexW         [[buffer(1)]],
    device const uchar*             indexK         [[buffer(2)]],
    device const int*               candBlocks     [[buffer(3)]],
    device const int*               candBlockCount [[buffer(4)]],
    device float*                   scores         [[buffer(5)]],
    constant HCAIdxMZFScoreParams&  p              [[buffer(6)]],
    uint2                           tg             [[threadgroup_position_in_grid]],
    uint                            tid            [[thread_index_in_threadgroup]],
    uint                            sgIdx          [[simdgroup_index_in_threadgroup]],
    uint                            lane           [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 32u, QSTRIDE = 132u, KSTRIDE = 132u;
    const uint tLocal = tg.y;
    if (tLocal >= p.batchRows || p.indexHeadDim != 128u || p.indexHeads > 64u) return;
    const uint j0 = tg.x * BN;
    if (j0 >= p.maxCols) return;
    const uint validN = min(BN, p.maxCols - j0);
    const uint t = p.rowOffset + tLocal;
    const uint nBlocks = uint(max(0, candBlockCount[t]));
    const uint compLen = (p.pos0 + t + 1u) / p.compressRatio;

    alignas(16) threadgroup union {
        half  shQ[16u * QSTRIDE];
        float shS[4u * 128u];
    } tgScratch;
    alignas(16) threadgroup half  shK[BN * KSTRIDE];
    threadgroup uchar             shValid[BN];
    threadgroup float             shW[64];

    if (tid < p.indexHeads) shW[tid] = indexW[(size_t)t * p.indexHeads + tid];
    device const int* rowCand = candBlocks + (size_t)t * p.candStride;
    device const half* rmsBase = (device const half*)(indexK + (size_t)p.polarRmsByteOff);
    {
        const uint kIdx = tid >> 2u, q4Idx = tid & 3u, c32 = q4Idx * 32u;
        threadgroup half* dst = shK + kIdx * KSTRIDE + c32;
        bool ok = false;
        uint s = 0u;
        if (kIdx < validN) {
            const uint j = j0 + kIdx;
            const uint bi = j / p.blockSize, inB = j - bi * p.blockSize;
            if (bi < nBlocks) {
                s = uint(rowCand[bi]) * p.blockSize + inB;
                ok = (s < compLen);
            }
        }
        if (q4Idx == 0u) shValid[kIdx] = ok ? 1u : 0u;
        if (ok) {
            const half rms = rmsBase[s];
            const uint4 p4 = *((device const uint4*)(indexK + (size_t)s * 64ul) + q4Idx);
            qw_mla_mzf_unpack_lm4_8(p4.x, rms, dst +  0u);
            qw_mla_mzf_unpack_lm4_8(p4.y, rms, dst +  8u);
            qw_mla_mzf_unpack_lm4_8(p4.z, rms, dst + 16u);
            qw_mla_mzf_unpack_lm4_8(p4.w, rms, dst + 24u);
        } else {
            #pragma unroll
            for (uint z = 0u; z < 8u; ++z) *((threadgroup half4*)dst + z) = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half* qTok = indexQ + (size_t)t * p.indexHeads * 128ul;
    const uint kBase = sgIdx * 8u;
    const bool sgActive = (kBase < validN);
    const uint c4 = lane * 4u, hGrp = lane >> 3u, kLoc = lane & 7u;
    float tot = 0.0f;

    for (uint hOff = 0u; hOff < p.indexHeads; hOff += 16u) {
        const uint hRem = min(16u, p.indexHeads - hOff);
        for (uint row = sgIdx; row < 16u; row += 4u) {
            *(threadgroup half4*)(tgScratch.shQ + row * QSTRIDE + c4) =
                (row < hRem) ? *(device const half4*)(qTok + (size_t)(hOff + row) * 128ul + c4) : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc0(0.0f), acc1(0.0f);
        if (sgActive) {
            threadgroup const half* sgK = shK + kBase * KSTRIDE;
            for (uint d = 0u; d < 16u; ++d) {
                simdgroup_half8x8 kf, qf;
                simdgroup_load(kf, sgK + d * 8u, KSTRIDE, ulong2(0, 0), true);
                simdgroup_load(qf, tgScratch.shQ + 0u * QSTRIDE + d * 8u, QSTRIDE);
                simdgroup_multiply_accumulate(acc0, qf, kf, acc0);
                if (hRem > 8u) {
                    simdgroup_load(qf, tgScratch.shQ + 8u * QSTRIDE + d * 8u, QSTRIDE);
                    simdgroup_multiply_accumulate(acc1, qf, kf, acc1);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgActive) {
            threadgroup float* s = tgScratch.shS + sgIdx * 128u;
            simdgroup_store(acc0, s + 0u, 8u);
            if (hRem > 8u) simdgroup_store(acc1, s + 64u, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float part = 0.0f;
            const uint hBase = hGrp * 4u;
            #pragma unroll
            for (uint hs = 0u; hs < 4u; ++hs) {
                const uint hr = hBase + hs;
                if (hr < hRem) {
                    part = fma(shW[hOff + hr], max(0.0f, s[hr * 8u + kLoc]), part);
                }
            }
            part += simd_shuffle_xor(part, 8u);
            part += simd_shuffle_xor(part, 16u);
            tot += part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sgActive && lane < 8u && kBase + lane < validN) {
        const uint kIdx = kBase + lane;
        scores[(size_t)tLocal * p.scoreStride + j0 + kIdx] = (shValid[kIdx] != 0u) ? tot : -INFINITY;
    }
}

#if !defined(QW_DISABLE_NAX)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "Metal 4 NAX kernels require -mmacosx-version-min=26.2 or newer."
#endif
#include "mlx/backend/metal/kernels/steel/defines.h"
#include "mlx/backend/metal/kernels/steel/utils/integral_constant.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"

using namespace mlx::steel;
typedef BaseNAXFrag::dtype_frag_t<half>  hca_mzf_hfrag;
typedef BaseNAXFrag::dtype_frag_t<float> hca_mzf_ffrag;

// Accumulates one 16-head x 32-key NAX tile per-lane into keyAcc[2][4]; caller reduces across fm once after loop.
METAL_FUNC void qw_hca_mzf_nax_score_16x32(
    device const half*       qBase,
    threadgroup const float* wBase,
    uint                     remHeads,
    threadgroup const half*  shKSub,
    uint                     kStride,
    short                    sm,
    short                    sn,
    thread float             keyAcc[2][4]
) {
    const uint lastH = remHeads - 1u;
    const uint r0Off = min(uint(sm), lastH) * 128u + uint(sn);
    const uint r1Off = min(uint(sm + 8), lastH) * 128u + uint(sn);
    hca_mzf_ffrag s[2] = {hca_mzf_ffrag(0.0f), hca_mzf_ffrag(0.0f)};
    STEEL_PRAGMA_NO_UNROLL
    for (short d = 0; d < 8; d++) {
        hca_mzf_hfrag qf, kf0, kf1;
        const uint dOff = uint(d) * 16u;
        const uint colOff = dOff + uint(sn);
        const half4 v0 = *(device const half4*)(qBase + r0Off + dOff);
        const half4 v1 = *(device const half4*)(qBase + r1Off + dOff);
        const half4 a0 = *(threadgroup const half4*)(shKSub + uint(sm) * kStride + colOff);
        const half4 a1 = *(threadgroup const half4*)(shKSub + uint(sm + 8) * kStride + colOff);
        const half4 b0 = *(threadgroup const half4*)(shKSub + uint(sm + 16) * kStride + colOff);
        const half4 b1 = *(threadgroup const half4*)(shKSub + uint(sm + 24) * kStride + colOff);
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
            qf[j]  = v0[j]; qf[4 + j]  = v1[j];
            kf0[j] = a0[j]; kf0[4 + j] = a1[j];
            kf1[j] = b0[j]; kf1[4 + j] = b1[j];
        }
        BaseNAXFrag::mma(s[0], s[1], qf, metal::false_type{}, kf0, kf1, metal::true_type{});
    }

    const float w0 = (uint(sm) < remHeads) ? wBase[uint(sm)] : 0.0f;
    const float w1 = (uint(sm + 8) < remHeads) ? wBase[uint(sm + 8)] : 0.0f;
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < 2; f++) {
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; c++) {
            keyAcc[f][c] += w0 * max(0.0f, s[f][c]) + w1 * max(0.0f, s[f][4 + c]);
        }
    }
}

METAL_FUNC void qw_hca_mzf_nax_reduce_fm(thread float keyAcc[2][4]) {
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < 2; f++) {
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; c++) {
            float v = keyAcc[f][c];
            v += simd_shuffle_xor(v, ushort(2));
            v += simd_shuffle_xor(v, ushort(4));
            v += simd_shuffle_xor(v, ushort(16));
            keyAcc[f][c] = v;
        }
    }
}

// 3. Apple10 NAX Polar-LM4 Level-1 scorer (BN=64, BM=4 prefill / BM=1 full-4sg decode, 18,432 B TG SRAM).
// Grid: ((maxCols + 63) / 64, (batchRows + 3) / 4, 1), Threadgroup: (128, 1, 1).
kernel void qwg_hca_mzf_idx_score_l1_nax_lm4(
    device const half*              indexQ [[buffer(0)]],
    device const float*             indexW [[buffer(1)]],
    device const uchar*             indexK [[buffer(2)]],
    device float*                   scores [[buffer(3)]],
    constant HCAIdxMZFScoreParams&  p      [[buffer(4)]],
    uint2                           tg     [[threadgroup_position_in_grid]],
    uint                            tid    [[thread_index_in_threadgroup]],
    uint                            sg     [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 4u, BN = 64u, KSTRIDE = 132u;
    const uint t0 = tg.y * BM;
    if (t0 >= p.batchRows || p.indexHeadDim != 128u || p.indexHeads > 64u) return;
    const uint validM = min(BM, p.batchRows - t0);
    const uint k0 = tg.x * BN;
    if (k0 >= p.maxCols) return;
    const uint validN = min(BN, p.maxCols - k0);
    const uint maxComp = (p.pos0 + p.rowOffset + t0 + validM) / p.compressRatio;

    alignas(16) threadgroup half  shK[BN * KSTRIDE];
    threadgroup float             shW[BM * 64u];
    threadgroup float             shOut[2][BN];

    const uint wTot = validM * p.indexHeads;
    for (uint i = tid; i < wTot; i += 128u) {
        const uint q = i / p.indexHeads, h = i - q * p.indexHeads;
        shW[q * 64u + h] = indexW[(size_t)(p.rowOffset + t0 + q) * p.indexHeads + h];
    }
    device const half* rmsBase = (device const half*)(indexK + (size_t)p.polarRmsByteOff);
    for (uint i = tid; i < BN * 4u; i += 128u) {
        const uint kIdx = i >> 2u, q4Idx = i & 3u, c32 = q4Idx * 32u;
        threadgroup half* dst = shK + kIdx * KSTRIDE + c32;
        const uint s = k0 + kIdx;
        if (kIdx < validN && s < maxComp) {
            const half rms = rmsBase[s];
            const uint4 p4 = *((device const uint4*)(indexK + (size_t)s * 64ul) + q4Idx);
            qw_mla_mzf_unpack_lm4_8(p4.x, rms, dst +  0u);
            qw_mla_mzf_unpack_lm4_8(p4.y, rms, dst +  8u);
            qw_mla_mzf_unpack_lm4_8(p4.z, rms, dst + 16u);
            qw_mla_mzf_unpack_lm4_8(p4.w, rms, dst + 24u);
        } else {
            STEEL_PRAGMA_UNROLL
            for (uint z = 0u; z < 8u; ++z) *((threadgroup half4*)dst + z) = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;
    const uint sgM = sg >> 1u, sgN = sg & 1u;
    const uint kCol0 = sgN * 32u;

    if (validM == 1u) {
        float keyAcc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        if (kCol0 < validN) {
            device const half* qTok = indexQ + (size_t)(p.rowOffset + t0) * p.indexHeads * 128ul;
            threadgroup const half* shKSub = shK + kCol0 * KSTRIDE;
            STEEL_PRAGMA_NO_UNROLL
            for (uint hBase = sgM * 16u; hBase < p.indexHeads; hBase += 32u) {
                qw_hca_mzf_nax_score_16x32(
                    qTok + (size_t)hBase * 128ul, shW + hBase, p.indexHeads - hBase,
                    shKSub, KSTRIDE, sm, sn, keyAcc
                );
            }
            qw_hca_mzf_nax_reduce_fm(keyAcc);
        }
        if (sm == 0) {
            STEEL_PRAGMA_UNROLL
            for (short f = 0; f < 2; f++) {
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; c++) {
                    shOut[sgM][kCol0 + uint(f * 16 + sn + c)] = keyAcc[f][c];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < validN) {
            const uint sIdx = k0 + tid;
            const uint compLen = (p.pos0 + p.rowOffset + t0 + 1u) / p.compressRatio;
            scores[(size_t)t0 * p.scoreStride + sIdx] = (sIdx < compLen) ? (shOut[0][tid] + shOut[1][tid]) : -INFINITY;
        }
        return;
    }

    const uint qIdx0 = sgM * 2u;
    if (qIdx0 >= validM || kCol0 >= validN) return;
    threadgroup const half* shKSub = shK + kCol0 * KSTRIDE;

    STEEL_PRAGMA_NO_UNROLL
    for (uint mOff = 0u; mOff < 2u; ++mOff) {
        const uint q = qIdx0 + mOff;
        if (q >= validM) break;
        const uint t = p.rowOffset + t0 + q;
        const uint compLen = (p.pos0 + t + 1u) / p.compressRatio;
        device const half* qTok = indexQ + (size_t)t * p.indexHeads * 128ul;
        threadgroup const float* wRow = shW + q * 64u;
        float keyAcc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        STEEL_PRAGMA_NO_UNROLL
        for (uint hBase = 0u; hBase < p.indexHeads; hBase += 16u) {
            qw_hca_mzf_nax_score_16x32(
                qTok + (size_t)hBase * 128ul, wRow + hBase, p.indexHeads - hBase,
                shKSub, KSTRIDE, sm, sn, keyAcc
            );
        }
        qw_hca_mzf_nax_reduce_fm(keyAcc);
        if (sm == 0) {
            device float* dst = scores + (size_t)(t0 + q) * p.scoreStride;
            STEEL_PRAGMA_UNROLL
            for (short f = 0; f < 2; f++) {
                STEEL_PRAGMA_NO_UNROLL
                for (short c = 0; c < 4; c++) {
                    const uint col = kCol0 + uint(f * 16 + sn + c);
                    if (col < validN) {
                        const uint sIdx = k0 + col;
                        dst[sIdx] = (sIdx < compLen) ? keyAcc[f][c] : -INFINITY;
                    }
                }
            }
        }
    }
}

// 4. Apple10 NAX Polar-LM4 Level-2 candidate scorer (BM=1 x BN=64, 100% active 4-sg 32h split, 17,728 B TG SRAM).
// Grid: ((maxCols + 63) / 64, batchRows, 1), Threadgroup: (128, 1, 1).
kernel void qwg_hca_mzf_idx_score_l2_nax_lm4(
    device const half*              indexQ         [[buffer(0)]],
    device const float*             indexW         [[buffer(1)]],
    device const uchar*             indexK         [[buffer(2)]],
    device const int*               candBlocks     [[buffer(3)]],
    device const int*               candBlockCount [[buffer(4)]],
    device float*                   scores         [[buffer(5)]],
    constant HCAIdxMZFScoreParams&  p              [[buffer(6)]],
    uint2                           tg             [[threadgroup_position_in_grid]],
    uint                            tid            [[thread_index_in_threadgroup]],
    uint                            sg             [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BN = 64u, KSTRIDE = 132u;
    const uint tLocal = tg.y;
    if (tLocal >= p.batchRows || p.indexHeadDim != 128u || p.indexHeads > 64u) return;
    const uint j0 = tg.x * BN;
    if (j0 >= p.maxCols) return;
    const uint validN = min(BN, p.maxCols - j0);
    const uint t = p.rowOffset + tLocal;
    const uint nBlocks = uint(max(0, candBlockCount[t]));
    const uint compLen = (p.pos0 + t + 1u) / p.compressRatio;

    alignas(16) threadgroup half  shK[BN * KSTRIDE];
    threadgroup uchar             shValid[BN];
    threadgroup float             shW[64];
    threadgroup float             shOut[2][BN];

    if (tid < p.indexHeads) shW[tid] = indexW[(size_t)t * p.indexHeads + tid];
    device const int* rowCand = candBlocks + (size_t)t * p.candStride;
    device const half* rmsBase = (device const half*)(indexK + (size_t)p.polarRmsByteOff);
    for (uint i = tid; i < BN * 4u; i += 128u) {
        const uint kIdx = i >> 2u, q4Idx = i & 3u, c32 = q4Idx * 32u;
        threadgroup half* dst = shK + kIdx * KSTRIDE + c32;
        bool ok = false;
        uint s = 0u;
        if (kIdx < validN) {
            const uint j = j0 + kIdx;
            const uint bi = j / p.blockSize, inB = j - bi * p.blockSize;
            if (bi < nBlocks) {
                s = uint(rowCand[bi]) * p.blockSize + inB;
                ok = (s < compLen);
            }
        }
        if (q4Idx == 0u) shValid[kIdx] = ok ? 1u : 0u;
        if (ok) {
            const half rms = rmsBase[s];
            const uint4 p4 = *((device const uint4*)(indexK + (size_t)s * 64ul) + q4Idx);
            qw_mla_mzf_unpack_lm4_8(p4.x, rms, dst +  0u);
            qw_mla_mzf_unpack_lm4_8(p4.y, rms, dst +  8u);
            qw_mla_mzf_unpack_lm4_8(p4.z, rms, dst + 16u);
            qw_mla_mzf_unpack_lm4_8(p4.w, rms, dst + 24u);
        } else {
            STEEL_PRAGMA_UNROLL
            for (uint z = 0u; z < 8u; ++z) *((threadgroup half4*)dst + z) = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;
    const uint kHalf = sg & 1u, hGrp = sg >> 1u;
    const uint kCol0 = kHalf * 32u;
    float keyAcc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    if (kCol0 < validN) {
        device const half* qTok = indexQ + (size_t)t * p.indexHeads * 128ul;
        threadgroup const half* shKSub = shK + kCol0 * KSTRIDE;
        STEEL_PRAGMA_NO_UNROLL
        for (uint hBase = hGrp * 16u; hBase < p.indexHeads; hBase += 32u) {
            qw_hca_mzf_nax_score_16x32(
                qTok + (size_t)hBase * 128ul, shW + hBase, p.indexHeads - hBase,
                shKSub, KSTRIDE, sm, sn, keyAcc
            );
        }
        qw_hca_mzf_nax_reduce_fm(keyAcc);
    }
    if (sm == 0) {
        STEEL_PRAGMA_UNROLL
        for (short f = 0; f < 2; f++) {
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
                shOut[hGrp][kCol0 + uint(f * 16 + sn + c)] = keyAcc[f][c];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < validN) {
        scores[(size_t)tLocal * p.scoreStride + j0 + tid] =
            (shValid[tid] != 0u) ? (shOut[0][tid] + shOut[1][tid]) : -INFINITY;
    }
}
#endif // !defined(QW_DISABLE_NAX)
