// qwqsa_mzf.metal — Multipole-Zonotope-Field (MZF-KV) kernels for Query-Sparse Attention (QSA):
// ring-indexed indexK prep, Split-SoA Spherical Gaussian Polar-LM4 4-token key pooling,
// Multi-Query Apple10 NAX & scalar Polar-LM4 scorers, and Separate-K/V Page-256 GQA-FMSA-2.

#include <metal_stdlib>
#include <metal_simdgroup>
#include "include/qw_fastmath_safe.metalh"
#include "include/qw_geometry_constants.metalh"
#include "include/qw_weight_basis.metalh"
#include "include/qw_mzf_polar.metalh"
#if !defined(QW_DISABLE_NAX)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "QSA MZF NAX kernels require -mmacosx-version-min=26.2 or newer (Apple MPP operand_index ABI)."
#endif
#include "mlx/backend/metal/kernels/steel/defines.h"
#include "mlx/backend/metal/kernels/steel/utils/integral_constant.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#endif
using namespace metal;

#define QW_QSA_MZF_PAGE_TOKENS     256u
#define QW_QSA_MZF_HEAD_MP_BYTES   1568ul

struct QSAMZFIndexPrepParams {
    uint T;
    uint pos0;
    uint rowStride;
    uint iqOff;
    uint ikOff;
    uint idxKRingMask;
};

struct QSAMZFIndexPoolParams {
    uint startBlock;
    uint numBlocks;
    uint compress;
    uint idxKRingMask;
    uint polarRmsByteOff;
};

struct QSAMZFScoreParams {
    uint T;
    uint topK;
    uint pos0;
    uint scoreStride;
    uint polarRmsByteOff;
};

struct QSAMZFMultipoleBuildParams {
    uint startPage;
    uint numPages;
    uint nkv;
    uint kvMode;
};

struct QSAMZFFMSABlendParams {
    uint T;
    uint pos0;
    uint nh;
    uint nkv;
    uint splits;
    uint blockTopK;
    uint listStride;
    uint hasOut16;
};

METAL_FUNC uint qw_qsa_mzf_quant_lm4(float x) {
    return qw_mzf_quant_lm4(x);
}

METAL_FUNC void qw_qsa_mzf_unpack_lm4_8(uint packed8, half rms, threadgroup half* dst) {
    qw_mzf_unpack_lm4_8(packed8, rms, dst);
}

METAL_FUNC float qw_qsa_mzf_kv_read(device const uchar* buf, device const half* meta, uint kvMode, size_t seg, uint d) {
    constexpr uint D = 256u;
    if (kvMode == 0u) {
        return ((device const float*)buf)[seg * D + d];
    } else if (kvMode == 1u) {
        return float(((device const half*)buf)[seg * D + d]);
    } else if (kvMode == 2u) {
        return float(((device const char*)buf)[seg * D + d]) * float(meta[seg]);
    } else {
        const size_t mIdx = (seg * 2ul + size_t(d >> 7u)) * 2ul;
        const float sc = float(meta[mIdx]);
        const float mn = float(meta[mIdx + 1ul]);
        const uchar b = buf[seg * (D / 2u) + (d >> 1u)];
        const uint nib = ((d & 1u) == 0u) ? (b & 0x0Fu) : (b >> 4u);
        return float(nib) * sc + mn;
    }
}

// 1. Ring-indexed QSA index_prep + unconditional orthonormal block-32 FWHT on idxQ.
kernel void qwg_qsa_mzf_index_prep(
    device const float*           src    [[buffer(0)]],
    device const float*           iqNorm [[buffer(1)]],
    device const float*           cosT   [[buffer(2)]],
    device const float*           sinT   [[buffer(3)]],
    device float*                 idxQ   [[buffer(4)]],
    device half*                  idxK   [[buffer(5)]],
    constant QSAMZFIndexPrepParams& p    [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint d  [[thread_position_in_threadgroup]]
) {
    const uint DI = QW_INDEX_HEAD_DIM, ROT = QW_ROPE_DIMS, NI = QW_INDEX_HEADS;
    const uint ROT_EFF = min(ROT, DI), HALF = ROT_EFF / 2u;
    threadgroup float partial[8];
    threadgroup float staged[256];
    const uint t = tg / (NI + 1u);
    if (t >= p.T) return;
    const uint r = tg - t * (NI + 1u);
    const size_t rowBase = size_t(t) * p.rowStride;
    if (r == NI) {
        const uint ringSlot = (p.pos0 + t) & p.idxKRingMask;
        idxK[size_t(ringSlot) * DI + d] = half(src[rowBase + p.ikOff + d]);
        return;
    }
    const float x = src[rowBase + p.iqOff + r * DI + d];
    const float ss = simd_sum(x * x);
    if ((d & 31u) == 0u) partial[d >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0u; s < (DI >> 5u); ++s) total += partial[s];
    const float inv = rsqrt(total / float(DI) + QW_RMS_EPS);
    staged[d] = x * inv * (1.0f + iqNorm[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float o = staged[d];
    if (d < ROT_EFF) {
        const float rot = (d < HALF) ? -staged[d + HALF] : staged[d - HALF];
        o = staged[d] * cosT[size_t(t) * ROT + d] + rot * sinT[size_t(t) * ROT + d];
    }
    o = qwg_fwht32_lane_always_f32(o, d & 31u);
    idxQ[(size_t(t) * NI + r) * DI + d] = o;
}

// 2. Ring-indexed 4-token pool -> RMSNorm -> partial RoPE (from cos/sin) -> FWHT32 -> 66 B Split-SoA Polar-LM4.
kernel void qwg_qsa_mzf_index_pool_lm4(
    device const half*            idxK    [[buffer(0)]],
    device const float*           ikNorm  [[buffer(1)]],
    device const float*           cosBase [[buffer(2)]],
    device const float*           sinBase [[buffer(3)]],
    device uchar*                 pooled  [[buffer(4)]],
    constant QSAMZFIndexPoolParams& p     [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint d  [[thread_position_in_threadgroup]]
) {
    if (tg >= p.numBlocks) return;
    const uint DI = QW_INDEX_HEAD_DIM, ROT = QW_ROPE_DIMS;
    const uint ROT_EFF = min(ROT, DI), HALF = ROT_EFF / 2u;
    const uint b = p.startBlock + tg;
    threadgroup float partial[8];
    threadgroup float staged[256];
    float acc = 0.0f;
    for (uint k = 0u; k < p.compress; ++k) {
        const uint ringSlot = (b * p.compress + k) & p.idxKRingMask;
        acc += float(idxK[size_t(ringSlot) * DI + d]);
    }
    const float x = acc / float(p.compress);
    const float ss = simd_sum(x * x);
    if ((d & 31u) == 0u) partial[d >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0u; s < (DI >> 5u); ++s) total += partial[s];
    const float inv = rsqrt(total / float(DI) + QW_RMS_EPS);
    staged[d] = x * inv * (1.0f + ikNorm[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float o = staged[d];
    if (d < ROT_EFF) {
        const float rot = (d < HALF) ? -staged[d + HALF] : staged[d - HALF];
        const size_t ropeOff = size_t(tg * p.compress) * ROT + d;
        o = staged[d] * cosBase[ropeOff] + rot * sinBase[ropeOff];
    }
    o = qwg_fwht32_lane_always_f32(o, d & 31u);
    const float sq = simd_sum(o * o);
    if ((d & 31u) == 0u) partial[d >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sqTot = 0.0f;
    for (uint s = 0u; s < (DI >> 5u); ++s) sqTot += partial[s];
    const half rmsH = half(sqrt(max(sqTot / float(DI), 1e-16f)));
    const float invRms = (float(rmsH) > 0.0f) ? (1.0f / float(rmsH)) : 0.0f;
    const uint q0 = qw_qsa_mzf_quant_lm4(o * invRms);
    const uint q1 = simd_shuffle_down(q0, 1u);
    if ((d & 1u) == 0u) {
        pooled[size_t(b) * (DI >> 1u) + (d >> 1u)] = uchar(q0 | (q1 << 4u));
    }
    if (d == 0u) {
        ((device half*)(pooled + p.polarRmsByteOff))[b] = rmsH;
    }
}

// 3A. Fast vector Polar-LM4 QSA scorer for T = 1..3 decode and non-NAX devices (256 blocks/TG).
kernel void qwg_qsa_mzf_scores_lm4(
    device const float*        idxQ   [[buffer(0)]],
    device const uchar*        pooled [[buffer(1)]],
    device uint*               scores [[buffer(2)]],
    constant QSAMZFScoreParams& p     [[buffer(3)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    const uint DI = QW_INDEX_HEAD_DIM, NI = QW_INDEX_HEADS;
    const uint t = tg.y;
    if (t >= p.T) return;
    const uint n = (t + p.pos0 + 1u) >> 2u;
    if (n <= p.topK) return;
    threadgroup float qs[2048];
    const uint b = (tg.x << 8u) + tid;
    const uint dim4 = DI >> 2u;
    const float rms = (b < n) ? float(((device const half*)(pooled + p.polarRmsByteOff))[b]) : 0.0f;
    device const ushort* pk = (device const ushort*)(pooled + size_t(b) * (DI >> 1u));
    float score = 0.0f;
    if (NI == 4u && (4u * DI) <= 2048u) {
        const uint totalQ = 4u * DI;
        for (uint i = tid; i < totalQ; i += 256u) qs[i] = idxQ[size_t(t) * NI * DI + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b >= n) return;
        threadgroup const float4* q0 = (threadgroup const float4*)(qs);
        threadgroup const float4* q1 = q0 + dim4;
        threadgroup const float4* q2 = q0 + 2u * dim4;
        threadgroup const float4* q3 = q0 + 3u * dim4;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint d4 = 0u; d4 < dim4; ++d4) {
            const ushort u = pk[d4];
            const float4 pv = float4(float(kGaussianLM4[(u >>  0u) & 0xFu]),
                                     float(kGaussianLM4[(u >>  4u) & 0xFu]),
                                     float(kGaussianLM4[(u >>  8u) & 0xFu]),
                                     float(kGaussianLM4[(u >> 12u) & 0xFu])) * rms;
            const float4 v0 = q0[d4], v1 = q1[d4], v2 = q2[d4], v3 = q3[d4];
            d0 += dot(v0, pv); d1 += dot(v1, pv); d2 += dot(v2, pv); d3 += dot(v3, pv);
        }
        score = max(d0, 0.0f) + max(d1, 0.0f) + max(d2, 0.0f) + max(d3, 0.0f);
    } else {
        const uint maxChunkH = max(1u, 2048u / max(1u, DI));
        for (uint h0 = 0u; h0 < NI; h0 += maxChunkH) {
            const uint hChunk = min(maxChunkH, NI - h0);
            const uint chunkElems = hChunk * DI;
            for (uint i = tid; i < chunkElems; i += 256u) {
                qs[i] = idxQ[(size_t(t) * NI + h0) * DI + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (b < n) {
                for (uint h = 0u; h < hChunk; ++h) {
                    threadgroup const float4* qh = (threadgroup const float4*)(qs + h * DI);
                    float dotV = 0.0f;
                    for (uint d4 = 0u; d4 < dim4; ++d4) {
                        const ushort u = pk[d4];
                        const float4 pv = float4(float(kGaussianLM4[(u >>  0u) & 0xFu]),
                                                 float(kGaussianLM4[(u >>  4u) & 0xFu]),
                                                 float(kGaussianLM4[(u >>  8u) & 0xFu]),
                                                 float(kGaussianLM4[(u >> 12u) & 0xFu])) * rms;
                        dotV += dot(qh[d4], pv);
                    }
                    score += max(dotV, 0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (b >= n) return;
    }
    scores[size_t(t) * p.scoreStride + b] = as_type<uint>((score * rsqrt(float(DI))) + 0.0f);
}

#if !defined(QW_DISABLE_NAX)
using namespace mlx::steel;
typedef BaseNAXFrag::dtype_frag_t<half>  qsa_mzf_hfrag;
typedef BaseNAXFrag::dtype_frag_t<float> qsa_mzf_ffrag;

METAL_FUNC void qw_qsa_mzf_store_u32_row32(
    device uint* dst,
    uint colBase,
    short sn,
    uint nValidBlocks,
    thread const float (&acc)[2][4]
) {
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < 2; ++f) {
        const uint bIdx = colBase + uint(f * 16 + sn);
        if (bIdx + 3u < nValidBlocks) {
            *(device uint4*)(dst + bIdx) = uint4(as_type<uint>(acc[f][0] + 0.0f),
                                                 as_type<uint>(acc[f][1] + 0.0f),
                                                 as_type<uint>(acc[f][2] + 0.0f),
                                                 as_type<uint>(acc[f][3] + 0.0f));
        } else {
            STEEL_PRAGMA_NO_UNROLL
            for (short c = 0; c < 4; ++c) {
                if (bIdx + uint(c) < nValidBlocks) {
                    dst[bIdx + uint(c)] = as_type<uint>(acc[f][c] + 0.0f);
                }
            }
        }
    }
}

// 3B. Multi-Query Apple10 NAX Polar-LM4 scorer (BM=8 queries x BN=64 blocks, 4 queries x 4h = 16 NAX rows, 0 B shS).
kernel void qwg_qsa_mzf_scores_nax_lm4(
    device const float*        idxQ   [[buffer(0)]],
    device const uchar*        pooled [[buffer(1)]],
    device uint*               scores [[buffer(2)]],
    constant QSAMZFScoreParams& p     [[buffer(3)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint2 tptg [[threads_per_threadgroup]]
) {
    constexpr uint BM = 8u, BN = 64u, KSTRIDE = 132u;
    const uint DI = QW_INDEX_HEAD_DIM, NI = QW_INDEX_HEADS;
    if ((DI != 128u && DI != 256u) || (NI != 4u && (NI & 15u) != 0u)) return;
    const uint tBase = tg.y * BM;
    if (tBase >= p.T) return;
    const uint validM = min(BM, p.T - tBase);
    const uint maxBlocks = (p.pos0 + tBase + validM) >> 2u;
    if (maxBlocks <= p.topK) return;
    const uint pool0 = tg.x * BN;
    if (pool0 >= maxBlocks) return;

    threadgroup half shK[BN * KSTRIDE];
    const uint validN = min(BN, maxBlocks - pool0);
    const uint poolNibbleBytes = DI >> 1u;
    const uint nHalfChunks = DI >> 7u;
    device const half* keyRms = (device const half*)(pooled + p.polarRmsByteOff);
    auto loadShKChunk = [&](uint halfChunk) {
        const size_t chunkOff = size_t(halfChunk) * 64ul;
        for (uint i = tid; i < BN * 4u; i += tptg.x) {
            const uint kIdx = i >> 2u, q4Idx = i & 3u, c32 = q4Idx * 32u;
            threadgroup half* dst = shK + kIdx * KSTRIDE + c32;
            if (kIdx < validN) {
                const half rms = keyRms[pool0 + kIdx];
                const uint4 p4 = *((device const uint4*)(pooled + size_t(pool0 + kIdx) * poolNibbleBytes + chunkOff) + q4Idx);
                qw_qsa_mzf_unpack_lm4_8(p4.x, rms, dst +  0u);
                qw_qsa_mzf_unpack_lm4_8(p4.y, rms, dst +  8u);
                qw_qsa_mzf_unpack_lm4_8(p4.z, rms, dst + 16u);
                qw_qsa_mzf_unpack_lm4_8(p4.w, rms, dst + 24u);
            } else {
                STEEL_PRAGMA_UNROLL
                for (uint z = 0u; z < 8u; ++z) *((threadgroup half4*)dst + z) = half4(0.0h);
            }
        }
    };

    const uint sgM = sg >> 1u, sgN = sg & 1u;
    const uint qIdx0 = sgM * 4u, kCol0 = sgN * 32u;
    const bool sgActive = (qIdx0 < validM && kCol0 < validN);
    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;
    const float scale = (DI == 256u) ? 0.0625f : 0.08838834764831844f;
    threadgroup const half* shKSub = shK + kCol0 * KSTRIDE;

    if (NI == 4u) {
        // Pack 4 queries x 4 heads = 16 NAX rows: rows 0..3 = q0, 4..7 = q1, 8..11 = q2, 12..15 = q3.
        const uint rLo = qIdx0 + uint(sm >> 2), hLo = uint(sm & 3);
        const uint rHi = qIdx0 + 2u + uint(sm >> 2), hHi = uint(sm & 3);
        qsa_mzf_ffrag s[2] = {qsa_mzf_ffrag(0.0f), qsa_mzf_ffrag(0.0f)};
        for (uint halfChunk = 0u; halfChunk < nHalfChunks; ++halfChunk) {
            if (halfChunk > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            loadShKChunk(halfChunk);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgActive) {
                const uint dBase = halfChunk * 128u;
                qsa_mzf_hfrag qf[8];
                STEEL_PRAGMA_UNROLL
                for (short d = 0; d < 8; ++d) {
                    const float4 f0 = (rLo < validM)
                        ? *(device const float4*)(idxQ + (size_t(tBase + rLo) * 4ul + hLo) * size_t(DI) + dBase + uint(d) * 16u + uint(sn))
                        : float4(0.0f);
                    const float4 f1 = (rHi < validM)
                        ? *(device const float4*)(idxQ + (size_t(tBase + rHi) * 4ul + hHi) * size_t(DI) + dBase + uint(d) * 16u + uint(sn))
                        : float4(0.0f);
                    qf[d][0] = half(f0.x); qf[d][1] = half(f0.y); qf[d][2] = half(f0.z); qf[d][3] = half(f0.w);
                    qf[d][4] = half(f1.x); qf[d][5] = half(f1.y); qf[d][6] = half(f1.z); qf[d][7] = half(f1.w);
                }
                STEEL_PRAGMA_UNROLL
                for (short d = 0; d < 8; ++d) {
                    qsa_mzf_hfrag kf0, kf1;
                    const half4 a0 = *(threadgroup const half4*)(shKSub + uint(sm) * KSTRIDE + uint(d) * 16u + uint(sn));
                    const half4 a1 = *(threadgroup const half4*)(shKSub + uint(sm + 8) * KSTRIDE + uint(d) * 16u + uint(sn));
                    const half4 b0 = *(threadgroup const half4*)(shKSub + uint(sm + 16) * KSTRIDE + uint(d) * 16u + uint(sn));
                    const half4 b1 = *(threadgroup const half4*)(shKSub + uint(sm + 24) * KSTRIDE + uint(d) * 16u + uint(sn));
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < 4; ++j) {
                        kf0[j] = a0[j]; kf0[4 + j] = a1[j];
                        kf1[j] = b0[j]; kf1[4 + j] = b1[j];
                    }
                    BaseNAXFrag::mma(s[0], s[1], qf[d], metal::false_type{}, kf0, kf1, metal::true_type{});
                }
            }
        }
        if (!sgActive) return;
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
            const uint mLo = qIdx0 + uint(sm >> 2);
            if (mLo < validM) {
                const uint nLo = (p.pos0 + tBase + mLo + 1u) >> 2u;
                if (nLo > p.topK && pool0 + kCol0 < nLo) {
                    qw_qsa_mzf_store_u32_row32(
                        scores + size_t(tBase + mLo) * p.scoreStride, pool0 + kCol0, sn, nLo, accLo);
                }
            }
            const uint mHi = mLo + 2u;
            if (mHi < validM) {
                const uint nHi = (p.pos0 + tBase + mHi + 1u) >> 2u;
                if (nHi > p.topK && pool0 + kCol0 < nHi) {
                    qw_qsa_mzf_store_u32_row32(
                        scores + size_t(tBase + mHi) * p.scoreStride, pool0 + kCol0, sn, nHi, accHi);
                }
            }
        }
        return;
    }

    // NI in {16, 32, ...}: score 4 queries per SG, 16 heads per NAX MMA chunk.
    const uint nHeadChunks = NI >> 4u;
    if (DI == 128u) {
        loadShKChunk(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!sgActive) return;
    }
    STEEL_PRAGMA_NO_UNROLL
    for (uint mOff = 0u; mOff < 4u; ++mOff) {
        const uint m = qIdx0 + mOff;
        const uint nRow = (m < validM) ? ((p.pos0 + tBase + m + 1u) >> 2u) : 0u;
        const bool rowValid = sgActive && (m < validM) && (nRow > p.topK) && (pool0 + kCol0 < nRow);
        if (DI == 128u && !rowValid) continue;
        float keyAcc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        STEEL_PRAGMA_NO_UNROLL
        for (uint hc = 0u; hc < nHeadChunks; ++hc) {
            qsa_mzf_ffrag s[2] = {qsa_mzf_ffrag(0.0f), qsa_mzf_ffrag(0.0f)};
            for (uint halfChunk = 0u; halfChunk < nHalfChunks; ++halfChunk) {
                if (DI == 256u) {
                    if (mOff > 0u || hc > 0u || halfChunk > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                    loadShKChunk(halfChunk);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (rowValid) {
                    device const float* qBase = idxQ + (size_t(tBase + m) * NI + hc * 16u) * size_t(DI) + halfChunk * 128ul;
                    qsa_mzf_hfrag qf[8];
                    STEEL_PRAGMA_UNROLL
                    for (short d = 0; d < 8; ++d) {
                        const float4 f0 = *(device const float4*)(qBase + uint(sm) * DI + uint(d) * 16u + uint(sn));
                        const float4 f1 = *(device const float4*)(qBase + uint(sm + 8) * DI + uint(d) * 16u + uint(sn));
                        qf[d][0] = half(f0.x); qf[d][1] = half(f0.y); qf[d][2] = half(f0.z); qf[d][3] = half(f0.w);
                        qf[d][4] = half(f1.x); qf[d][5] = half(f1.y); qf[d][6] = half(f1.z); qf[d][7] = half(f1.w);
                    }
                    STEEL_PRAGMA_UNROLL
                    for (short d = 0; d < 8; ++d) {
                        qsa_mzf_hfrag kf0, kf1;
                        const half4 a0 = *(threadgroup const half4*)(shKSub + uint(sm) * KSTRIDE + uint(d) * 16u + uint(sn));
                        const half4 a1 = *(threadgroup const half4*)(shKSub + uint(sm + 8) * KSTRIDE + uint(d) * 16u + uint(sn));
                        const half4 b0 = *(threadgroup const half4*)(shKSub + uint(sm + 16) * KSTRIDE + uint(d) * 16u + uint(sn));
                        const half4 b1 = *(threadgroup const half4*)(shKSub + uint(sm + 24) * KSTRIDE + uint(d) * 16u + uint(sn));
                        STEEL_PRAGMA_UNROLL
                        for (short j = 0; j < 4; ++j) {
                            kf0[j] = a0[j]; kf0[4 + j] = a1[j];
                            kf1[j] = b0[j]; kf1[4 + j] = b1[j];
                        }
                        BaseNAXFrag::mma(s[0], s[1], qf[d], metal::false_type{}, kf0, kf1, metal::true_type{});
                    }
                }
            }
            if (rowValid) {
                STEEL_PRAGMA_UNROLL
                for (short f = 0; f < 2; ++f) {
                    STEEL_PRAGMA_UNROLL
                    for (short c = 0; c < 4; ++c) {
                        keyAcc[f][c] += max(0.0f, s[f][c] * scale) + max(0.0f, s[f][4 + c] * scale);
                    }
                }
            }
        }
        if (rowValid) {
            STEEL_PRAGMA_UNROLL
            for (short f = 0; f < 2; ++f) {
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; ++c) {
                    float v = keyAcc[f][c];
                    v += simd_shuffle_xor(v, ushort(2));
                    v += simd_shuffle_xor(v, ushort(4));
                    v += simd_shuffle_xor(v, ushort(16));
                    keyAcc[f][c] = v;
                }
            }
            if (sm == 0) {
                qw_qsa_mzf_store_u32_row32(
                    scores + size_t(tBase + m) * p.scoreStride, pool0 + kCol0, sn, nRow, keyAcc);
            }
        }
    }
}
#endif // !defined(QW_DISABLE_NAX)

// 4. Separate-K/V Page-256 GQA-FMSA-2 multipole builder: (kMean, vMean, Hadamard dVK, sigmaK2) per (page, kvHead).
kernel void qwg_qsa_mzf_build_page_multipoles(
    device const uchar*                 kBuf   [[buffer(0)]],
    device const uchar*                 vBuf   [[buffer(1)]],
    device const half*                  kMeta  [[buffer(2)]],
    device const half*                  vMeta  [[buffer(3)]],
    device uchar*                       mpBuf  [[buffer(4)]],
    constant QSAMZFMultipoleBuildParams& p     [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint  d  [[thread_index_in_threadgroup]]
) {
    constexpr uint D = 256u;
    if (tg.x >= p.numPages || tg.y >= p.nkv || d >= D) return;
    const uint page = p.startPage + tg.x;
    const uint g = tg.y;
    const uint tok0 = page * QW_QSA_MZF_PAGE_TOKENS;
    threadgroup float sgVar[8];

    const size_t seg0 = size_t(tok0) * p.nkv + g;
    const float k0 = qw_qsa_mzf_kv_read(kBuf, kMeta, p.kvMode, seg0, d);
    const float v0 = qw_qsa_mzf_kv_read(vBuf, vMeta, p.kvMode, seg0, d);
    float sumDk = 0.0f, sumDv = 0.0f, sumDk2 = 0.0f, sumDvDk = 0.0f;
    for (uint j = 1u; j < QW_QSA_MZF_PAGE_TOKENS; ++j) {
        const size_t seg = size_t(tok0 + j) * p.nkv + g;
        const float dk = qw_qsa_mzf_kv_read(kBuf, kMeta, p.kvMode, seg, d) - k0;
        const float dv = qw_qsa_mzf_kv_read(vBuf, vMeta, p.kvMode, seg, d) - v0;
        sumDk   += dk;
        sumDv   += dv;
        sumDk2   = fma(dk, dk, sumDk2);
        sumDvDk  = fma(dv, dk, sumDvDk);
    }
    const float invN = 1.0f / float(QW_QSA_MZF_PAGE_TOKENS);
    const float meanDk = sumDk * invN;
    const float meanDv = sumDv * invN;
    const float meanK  = k0 + meanDk;
    const float meanV  = v0 + meanDv;
    const float varKd  = max(0.0f, sumDk2 * invN - meanDk * meanDk);
    const float covVKd = sumDvDk * invN - meanDv * meanDk;

    const float sgSum = simd_sum(varKd);
    if ((d & 31u) == 0u) sgVar[d >> 5u] = sgSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uchar* rec = mpBuf + (size_t(page) * p.nkv + g) * QW_QSA_MZF_HEAD_MP_BYTES;
    device half* kMeanDst = (device half*)(rec);
    device half* vMeanDst = (device half*)(rec + 512ul);
    device half* dVKDst   = (device half*)(rec + 1024ul);
    kMeanDst[d] = half(meanK);
    vMeanDst[d] = half(meanV);
    dVKDst[d]   = half(covVKd);
    if (d == 0u) {
        float sigmaK2 = 0.0f;
        for (uint s = 0u; s < 8u; ++s) sigmaK2 += sgVar[s];
        *(device float4*)(rec + 1536ul) = float4(sigmaK2 * (1.0f / float(D)), float(QW_QSA_MZF_PAGE_TOKENS), 0.0f, 0.0f);
    }
}

METAL_FUNC void qw_qsa_mzf_accum_page(
    device const uchar* rec,
    uint d,
    float nFar,
    float4 q0,
    float4 q1,
    float qNorm2,
    thread float& mSg,
    thread float& lSg,
    thread float* fAcc
) {
    constexpr float alpha = 0.0625f;
    constexpr float alpha2Half = 0.5f * 0.0625f * 0.0625f;
    constexpr float log2e = 1.4426950408889634f;
    const float frac = nFar * (1.0f / 256.0f);
    const float4 km0 = float4(*(device const half4*)((device const half*)rec + d));
    const float4 km1 = float4(*(device const half4*)((device const half*)rec + d + 4u));
    const float qDotK = simd_sum(dot(q0, km0) + dot(q1, km1));
    const float sigmaK2 = (*(device const float4*)(rec + 1536ul)).x;
    const float rawCum = frac * alpha2Half * sigmaK2 * qNorm2;
    const float cumVar = min(4.0f, rawCum);
    const float clampSc = (rawCum > 4.0f) ? (4.0f / rawCum) : 1.0f;
    const float log2Z = fast::log2(nFar) + log2e * (alpha * qDotK + cumVar);
    const float newM = max(mSg, log2Z);
    const float prevScale = (lSg > 0.0f) ? fast::exp2(mSg - newM) : 0.0f;
    const float wFar = fast::exp2(log2Z - newM);
    mSg = newM;
    lSg = lSg * prevScale + wFar;
    const float4 vm0 = float4(*(device const half4*)((device const half*)(rec + 512ul) + d));
    const float4 vm1 = float4(*(device const half4*)((device const half*)(rec + 512ul) + d + 4u));
    const float4 dv0 = float4(*(device const half4*)((device const half*)(rec + 1024ul) + d));
    const float4 dv1 = float4(*(device const half4*)((device const half*)(rec + 1024ul) + d + 4u));
    const float dipScale = frac * alpha * clampSc;
    const float4 vf0 = vm0 + dipScale * (dv0 * q0);
    const float4 vf1 = vm1 + dipScale * (dv1 * q1);
    fAcc[0] = fAcc[0] * prevScale + wFar * vf0.x;
    fAcc[1] = fAcc[1] * prevScale + wFar * vf0.y;
    fAcc[2] = fAcc[2] * prevScale + wFar * vf0.z;
    fAcc[3] = fAcc[3] * prevScale + wFar * vf0.w;
    fAcc[4] = fAcc[4] * prevScale + wFar * vf1.x;
    fAcc[5] = fAcc[5] * prevScale + wFar * vf1.y;
    fAcc[6] = fAcc[6] * prevScale + wFar * vf1.z;
    fAcc[7] = fAcc[7] * prevScale + wFar * vf1.w;
}

// 5. Separate-K/V GQA-FMSA-2 blend + sigmoid gate + weight-basis FWHT32 epilogue (splits >= 1 unified).
// Bit 1 of p.hasOut16 enables 4-head lockstep mode (tg.x = headGroup, 4 SGs = 4 heads, 0% idle epilogue).
kernel void qwg_qsa_mzf_fmsa2_blend(
    device const float*             q       [[buffer(0)]],
    device const int*               list    [[buffer(1)]],
    device const uchar*             mpBuf   [[buffer(2)]],
    device const float*             partO   [[buffer(3)]],
    device const float2*            partML  [[buffer(4)]],
    device const float*             gate    [[buffer(5)]],
    device float*                   out     [[buffer(6)]],
    device half*                    out16   [[buffer(7)]],
    constant QSAMZFFMSABlendParams& p       [[buffer(8)]],
    uint2  tg   [[threadgroup_position_in_grid]],
    uint   tid  [[thread_index_in_threadgroup]],
    uint   sg   [[simdgroup_index_in_threadgroup]],
    uint   lane [[thread_index_in_simdgroup]]
) {
    constexpr uint D = 256u;
    constexpr uint PAGE_TILE = 2048u;
    const bool multiHead4 = ((p.hasOut16 & 2u) != 0u);
    const uint tq = tg.y;
    const uint h = multiHead4 ? (tg.x * 4u + sg) : tg.x;
    if (tq >= p.T || p.splits == 0u || (!multiHead4 && h >= p.nh)) return;
    const bool activeHead = (h < p.nh);

    const uint block32 = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fcol = (((lane >> 2u) & 2u) | (lane & 1u)) * 8u;
    const uint d = block32 * 32u + fcol;
    const uint g = activeHead ? (h / max(1u, p.nh / max(1u, p.nkv))) : 0u;

    alignas(16) threadgroup union {
        ushort pageSel[PAGE_TILE];
        float  sgAcc[4u * D];
    } tgMem;
    threadgroup float2 shML[4];

    const uint seqLen = p.pos0 + tq + 1u;
    const uint completeBlocks = seqLen >> 2u;
    const uint fullPages = completeBlocks >> 6u;
    const bool hasFarField = (completeBlocks > p.blockTopK) && (fullPages > 0u);

    float mSg = -1e30f, lSg = 0.0f;
    float fAcc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (hasFarField) {
        float4 q0 = float4(0.0f), q1 = float4(0.0f);
        float qNorm2 = 0.0f;
        if (activeHead) {
            device const float* qRow = q + size_t(tq * p.nh + h) * D + d;
            q0 = *(device const float4*)(qRow);
            q1 = *(device const float4*)(qRow + 4u);
            qNorm2 = simd_sum(dot(q0, q0) + dot(q1, q1));
        }
        device const int* rowList = list + size_t(tq) * p.listStride;
        const uint nSel = min(p.blockTopK, completeBlocks);

        for (uint page0 = 0u; page0 < fullPages; page0 += PAGE_TILE) {
            const uint tilePages = min(PAGE_TILE, fullPages - page0);
            for (uint rel = tid; rel < tilePages; rel += 128u) tgMem.pageSel[rel] = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < nSel; i += 128u) {
                const int blk = rowList[i];
                if (blk >= 0) {
                    const uint pg = uint(blk) >> 6u;
                    if (pg >= page0 && pg < page0 + tilePages) {
                        const uint rel = pg - page0;
                        atomic_fetch_add_explicit((threadgroup atomic_uint*)&tgMem.pageSel[rel & ~1u],
                                                  ((rel & 1u) != 0u) ? 0x00010000u : 1u, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (multiHead4) {
                if (activeHead) {
                    for (uint rel = 0u; rel < tilePages; ++rel) {
                        const uint mBlocks = uint(tgMem.pageSel[rel]);
                        if (mBlocks >= 64u) continue;
                        device const uchar* rec = mpBuf + (size_t(page0 + rel) * p.nkv + g) * QW_QSA_MZF_HEAD_MP_BYTES;
                        qw_qsa_mzf_accum_page(rec, d, float(256u - (mBlocks << 2u)), q0, q1, qNorm2, mSg, lSg, fAcc);
                    }
                }
                if (page0 + PAGE_TILE < fullPages) threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                for (uint rel = sg; rel < tilePages; rel += 4u) {
                    const uint mBlocks = uint(tgMem.pageSel[rel]);
                    if (mBlocks >= 64u) continue;
                    device const uchar* rec = mpBuf + (size_t(page0 + rel) * p.nkv + g) * QW_QSA_MZF_HEAD_MP_BYTES;
                    qw_qsa_mzf_accum_page(rec, d, float(256u - (mBlocks << 2u)), q0, q1, qNorm2, mSg, lSg, fAcc);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (!multiHead4) {
            if (lane == 0u) shML[sg] = float2(mSg, lSg);
            threadgroup float* sgDst = tgMem.sgAcc + sg * D + d;
            *(threadgroup float4*)(sgDst)      = float4(fAcc[0], fAcc[1], fAcc[2], fAcc[3]);
            *(threadgroup float4*)(sgDst + 4u) = float4(fAcc[4], fAcc[5], fAcc[6], fAcc[7]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (multiHead4 ? !activeHead : (sg != 0u)) return;

    const size_t mlBase = size_t(tq * p.nh + h) * p.splits;
    float mMax = -1e30f;
    for (uint z = 0u; z < p.splits; ++z) {
        const float2 ml = partML[mlBase + z];
        if (ml.y > 0.0f) mMax = max(mMax, ml.x);
    }
    if (hasFarField) {
        if (multiHead4) {
            if (lSg > 0.0f) mMax = max(mMax, mSg);
        } else {
            for (uint s = 0u; s < 4u; ++s) {
                if (shML[s].y > 0.0f) mMax = max(mMax, shML[s].x);
            }
        }
    }
    float lSum = 0.0f;
    float w[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint z = 0u; z < p.splits; ++z) {
        const float2 ml = partML[mlBase + z];
        if (ml.y > 0.0f) {
            const float a = fast::exp2(ml.x - mMax);
            lSum += ml.y * a;
            const size_t pBase = (mlBase + z) * D + d;
            const float4 p0 = *(device const float4*)(partO + pBase);
            const float4 p1 = *(device const float4*)(partO + pBase + 4u);
            w[0] += a * p0.x; w[1] += a * p0.y; w[2] += a * p0.z; w[3] += a * p0.w;
            w[4] += a * p1.x; w[5] += a * p1.y; w[6] += a * p1.z; w[7] += a * p1.w;
        }
    }
    if (hasFarField) {
        if (multiHead4) {
            if (lSg > 0.0f) {
                const float a = fast::exp2(mSg - mMax);
                lSum += lSg * a;
                for (uint k = 0u; k < 8u; ++k) w[k] += a * fAcc[k];
            }
        } else {
            for (uint s = 0u; s < 4u; ++s) {
                const float2 fml = shML[s];
                if (fml.y > 0.0f) {
                    const float a = fast::exp2(fml.x - mMax);
                    lSum += fml.y * a;
                    threadgroup const float* sPtr = tgMem.sgAcc + s * D + d;
                    const float4 f0 = *(threadgroup const float4*)(sPtr);
                    const float4 f1 = *(threadgroup const float4*)(sPtr + 4u);
                    w[0] += a * f0.x; w[1] += a * f0.y; w[2] += a * f0.z; w[3] += a * f0.w;
                    w[4] += a * f1.x; w[5] += a * f1.y; w[6] += a * f1.z; w[7] += a * f1.w;
                }
            }
        }
    }

    const float invL = (lSum > 0.0f) ? (1.0f / lSum) : 0.0f;
    const size_t outIdx = size_t(tq * p.nh + h) * D + d;
    const float4 g0 = *(device const float4*)(gate + outIdx);
    const float4 g1 = *(device const float4*)(gate + outIdx + 4u);
    w[0] = (w[0] * invL) / (1.0f + exp(-g0.x));
    w[1] = (w[1] * invL) / (1.0f + exp(-g0.y));
    w[2] = (w[2] * invL) / (1.0f + exp(-g0.z));
    w[3] = (w[3] * invL) / (1.0f + exp(-g0.w));
    w[4] = (w[4] * invL) / (1.0f + exp(-g1.x));
    w[5] = (w[5] * invL) / (1.0f + exp(-g1.y));
    w[6] = (w[6] * invL) / (1.0f + exp(-g1.z));
    w[7] = (w[7] * invL) / (1.0f + exp(-g1.w));
    qwg_fwht32_vec8_f32(w, ushort(lane));
    if ((p.hasOut16 & 1u) != 0u) {
        *(device half4*)(out16 + outIdx)      = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
        *(device half4*)(out16 + outIdx + 4u) = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));
    } else {
        *(device float4*)(out + outIdx)      = float4(w[0], w[1], w[2], w[3]);
        *(device float4*)(out + outIdx + 4u) = float4(w[4], w[5], w[6], w[7]);
    }
}
