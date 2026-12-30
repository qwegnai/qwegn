// qwattn_smqa_mzf.metal — WideResidual NoPE Sparse MQA (sMQA) MZF-KV kernels:
// Page-Local Split-SoA Polar-LM4 indexer key packing (16,896 B/page = -74.2% RAM),
// Apple10 NAX 4q x 4h in-register scorer (16,960 B TG SRAM), and M1-M4 simdgroup_half8x8 MMA scorer (0 B spill).

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "../include/qw_mla_mzf.metalh"
#include "../include/qw_fastmath_safe.metalh"
#include "../include/qw_radix16_select.metalh"
using namespace metal;

#define QW_SMQA_POLAR_PAGE_BYTES 16896ul
#define QW_SMQA_POLAR_RMS_OFFSET 16384ul

struct SMQAMZFIdxKNormParams {
    uint T, pos0, idxDim, idxHeads, kStride, wStride;
    float eps, weightsScale;
};

struct SMQAMZFIdxScoreParams {
    uint T, pos0, idxDim, idxHeads, topK, scoreStride, listStride;
};

// 1. LayerNorm + orthonormal H_128 + Page-Local Split-SoA Polar-LM4 pack into paged idxKPool.
// Grid: (T, 1, 1), Threadgroup: (128, 1, 1).
kernel void qwg_smqa_mzf_indexer_knorm_pack(
    device const bfloat*             rawK       [[buffer(0)]],
    device const bfloat*             rawW       [[buffer(1)]],
    device const bfloat*             kNormW     [[buffer(2)]],
    device const bfloat*             kNormB     [[buffer(3)]],
    device uchar*                    idxKPool   [[buffer(4)]],
    device const int*                pageTable  [[buffer(5)]],
    device float*                    wScaledOut [[buffer(6)]],
    constant SMQAMZFIdxKNormParams&  p          [[buffer(7)]],
    device ushort*                   qIdxInPlace [[buffer(8)]],
    uint                             t          [[threadgroup_position_in_grid]],
    uint                             tid        [[thread_index_in_threadgroup]],
    uint                             sg         [[simdgroup_index_in_threadgroup]],
    uint                             lane       [[thread_index_in_simdgroup]]
) {
    if (t >= p.T || p.idxDim != 128u) return;
    const uint nHeads = p.idxHeads & 0x7FFFFFFFu;
    const bool rotateQ = (p.idxHeads & 0x80000000u) != 0u;
    threadgroup float sgPart[4];
    threadgroup float shK[128];

    device const bfloat* kRow = rawK + (size_t)t * p.kStride;
    const float x = float(kRow[tid]);
    float s = simd_sum(x);
    if (lane == 0u) sgPart[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = ((sgPart[0] + sgPart[1]) + (sgPart[2] + sgPart[3])) * 0.0078125f;

    const float dv = x - mean;
    float vSum = simd_sum(dv * dv);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) sgPart[sg] = vSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invStd = rsqrt(((sgPart[0] + sgPart[1]) + (sgPart[2] + sgPart[3])) * 0.0078125f + p.eps);
    shK[tid] = dv * invStd * float(kNormW[tid]) + float(kNormB[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint c4 = lane * 4u;
        float4 v = float4(shK[c4 + 0u], shK[c4 + 1u], shK[c4 + 2u], shK[c4 + 3u]);
        v = qw_mzf_fwht128_ortho(v, lane);
        const float sq = simd_sum(dot(v, v));
        const float cleanSq = qw_is_finite_bits(sq) ? max(0.0f, sq) : 0.0f;
        const half rmsH = half(max(sqrt(cleanSq * 0.0078125f), 6.103515625e-5f));
        const float invRms = 1.0f / float(rmsH);
        const uint q0 = qw_mla_mzf_quant_lm4(qw_is_finite_bits(v.x) ? (v.x * invRms) : 0.0f);
        const uint q1 = qw_mla_mzf_quant_lm4(qw_is_finite_bits(v.y) ? (v.y * invRms) : 0.0f);
        const uint q2 = qw_mla_mzf_quant_lm4(qw_is_finite_bits(v.z) ? (v.z * invRms) : 0.0f);
        const uint q3 = qw_mla_mzf_quant_lm4(qw_is_finite_bits(v.w) ? (v.w * invRms) : 0.0f);
        const ushort packed2 = ushort((q0 | (q1 << 4u)) | ((q2 | (q3 << 4u)) << 8u));

        const uint pos = p.pos0 + t;
        const uint pageId = uint(pageTable[pos >> 8u]);
        const uint pageOff = pos & 255u;
        device uchar* pageBase = idxKPool + (size_t)pageId * QW_SMQA_POLAR_PAGE_BYTES;
        *((device ushort*)(pageBase + (size_t)pageOff * 64ul) + lane) = packed2;
        if (lane == 0u) {
            *((device half*)(pageBase + QW_SMQA_POLAR_RMS_OFFSET) + pageOff) = rmsH;
        }
    }
    if (rotateQ && sg < nHeads) {
        const uint c4 = lane * 4u;
        device ushort* qp = qIdxInPlace + ((size_t)t * nHeads + sg) * 128ul + c4;
        const vec<bfloat, 4> bv = *(device const vec<bfloat, 4>*)qp;
        float4 v = float4(float(bv.x), float(bv.y), float(bv.z), float(bv.w));
        v = qw_mzf_fwht128_ortho(v, lane);
        *(device half4*)qp = half4(v);
    }
    if (tid < nHeads && p.wStride > 0u) {
        wScaledOut[(size_t)t * nHeads + tid] = float(rawW[(size_t)t * p.wStride + tid]) * p.weightsScale;
    }
}

// 2. Universal M1-M4 Polar-LM4 paged indexer MMA scorer (BM=4 x BN=32, 12,736 B TG SRAM, 4 TGs/core, 0 B spill).
// Grid: ((endValid + 31) / 32, (T + 3) / 4, 1), Threadgroup: (128, 1, 1).
kernel void qwg_smqa_mzf_indexer_score_lm4(
    device const bfloat*            qIdx      [[buffer(0)]],
    device const float*             wScaled   [[buffer(1)]],
    device const uchar*             idxKPool  [[buffer(2)]],
    device const int*               pageTable [[buffer(3)]],
    device atomic_uint*             scoreOut  [[buffer(4)]],
    constant SMQAMZFIdxScoreParams& p         [[buffer(5)]],
    uint2                           tg        [[threadgroup_position_in_grid]],
    uint                            tid       [[thread_index_in_threadgroup]],
    uint                            sg        [[simdgroup_index_in_threadgroup]],
    uint                            lane      [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 4u, BN = 32u, QSTRIDE = 132u, KSTRIDE = 132u;
    const uint nHeads = p.idxHeads & 0x7FFFFFFFu;
    const bool qIsPreRotHalf = (p.idxHeads & 0x80000000u) != 0u;
    const uint t0 = tg.y * BM;
    if (t0 >= p.T || p.idxDim != 128u || nHeads > 4u) return;
    const uint validM = min(BM, p.T - t0);
    const uint maxValidK = p.pos0 + t0 + validM;
    const uint k0 = tg.x * BN;
    if (k0 >= maxValidK) return;
    const uint validN = min(BN, maxValidK - k0);

    alignas(16) threadgroup union {
        half  shQ[16u * QSTRIDE];
        float shS[4u * 128u];
    } tgScratch;
    alignas(16) threadgroup half shK[BN * KSTRIDE];
    threadgroup float            shW[16];

    const uint c4 = lane * 4u;
    for (uint row = sg; row < 16u; row += 4u) {
        const uint q = row >> 2u, h = row & 3u;
        if (q < validM && h < nHeads) {
            if (qIsPreRotHalf) {
                *(threadgroup half4*)(tgScratch.shQ + row * QSTRIDE + c4) =
                    *(device const half4*)((device const half*)qIdx + ((size_t)(t0 + q) * nHeads + h) * 128ul + c4);
            } else {
                device const bfloat* qp = qIdx + ((size_t)(t0 + q) * nHeads + h) * 128ul + c4;
                const vec<bfloat, 4> bv = *(device const vec<bfloat, 4>*)qp;
                float4 v = float4(float(bv.x), float(bv.y), float(bv.z), float(bv.w));
                v = qw_mzf_fwht128_ortho(v, lane);
                *(threadgroup half4*)(tgScratch.shQ + row * QSTRIDE + c4) = half4(v);
            }
        } else {
            *(threadgroup half4*)(tgScratch.shQ + row * QSTRIDE + c4) = half4(0.0h);
        }
    }
    if (tid < 16u) {
        const uint q = tid >> 2u, h = tid & 3u;
        shW[tid] = (q < validM && h < nHeads) ? wScaled[(size_t)(t0 + q) * nHeads + h] : 0.0f;
    }

    const uint pageId = uint(pageTable[k0 >> 8u]);
    const uint pageOff0 = k0 & 255u;
    device const uchar* pageBase = idxKPool + (size_t)pageId * QW_SMQA_POLAR_PAGE_BYTES;
    device const half* pageRms = (device const half*)(pageBase + QW_SMQA_POLAR_RMS_OFFSET);
    {
        const uint kIdx = tid >> 2u, q4Idx = tid & 3u, c32 = q4Idx * 32u;
        threadgroup half* dst = shK + kIdx * KSTRIDE + c32;
        if (kIdx < validN) {
            const half rms = pageRms[pageOff0 + kIdx];
            const uint4 p4 = *((device const uint4*)(pageBase + (size_t)(pageOff0 + kIdx) * 64ul) + q4Idx);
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

        const uint q = lane >> 3u, kLoc = lane & 7u, kIdx = kBase + kLoc;
        if (q < validM && kIdx < validN) {
            const uint j = k0 + kIdx;
            if (j <= p.pos0 + t0 + q) {
                float tot = 0.0f;
                for (uint h = 0u; h < nHeads; ++h) {
                    tot = fma(shW[q * 4u + h], max(0.0f, s[(q * 4u + h) * 8u + kLoc]), tot);
                }
                atomic_store_explicit(
                    &scoreOut[(size_t)(t0 + q) * p.scoreStride + j],
                    as_type<uint>(tot), memory_order_relaxed
                );
            }
        }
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
typedef BaseNAXFrag::dtype_frag_t<half>  smqa_mzf_hfrag;
typedef BaseNAXFrag::dtype_frag_t<float> smqa_mzf_ffrag;

// 3. Apple10 NAX Polar-LM4 paged indexer scorer (BM=4 x BN=64, 4q x 4h = 16 exact NAX rows,
//    aliased shQ/shK union = 16,960 B <= 19,114 B -> 3 TGs/core, 0 B shS, 2-shuffle head reduce).
// Grid: ((endValid + 63) / 64, (T + 3) / 4, 1), Threadgroup: (64, 1, 1).
kernel void qwg_smqa_mzf_indexer_score_nax_lm4(
    device const bfloat*            qIdx      [[buffer(0)]],
    device const float*             wScaled   [[buffer(1)]],
    device const uchar*             idxKPool  [[buffer(2)]],
    device const int*               pageTable [[buffer(3)]],
    device atomic_uint*             scoreOut  [[buffer(4)]],
    constant SMQAMZFIdxScoreParams& p         [[buffer(5)]],
    uint2                           tg        [[threadgroup_position_in_grid]],
    uint                            tid       [[thread_index_in_threadgroup]],
    uint                            sg        [[simdgroup_index_in_threadgroup]],
    uint                            lane      [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 4u, BN = 64u, KSTRIDE = 132u;
    const uint nHeads = p.idxHeads & 0x7FFFFFFFu;
    const bool qIsPreRotHalf = (p.idxHeads & 0x80000000u) != 0u;
    const uint t0 = tg.y * BM;
    if (t0 >= p.T || p.idxDim != 128u || nHeads > 4u) return;
    const uint validM = min(BM, p.T - t0);
    const uint maxValidK = p.pos0 + t0 + validM;
    const uint k0 = tg.x * BN;
    if (k0 >= maxValidK) return;
    const uint validN = min(BN, maxValidK - k0);

    alignas(16) threadgroup union {
        half shQ[16u * 128u];
        half shK[BN * KSTRIDE];
    } tgMem;
    threadgroup float shW[16];

    const uint c4 = lane * 4u;
    for (uint row = sg; row < 16u; row += 2u) {
        const uint q = row >> 2u, h = row & 3u;
        if (q < validM && h < nHeads) {
            if (qIsPreRotHalf) {
                *(threadgroup half4*)(tgMem.shQ + row * 128u + c4) =
                    *(device const half4*)((device const half*)qIdx + ((size_t)(t0 + q) * nHeads + h) * 128ul + c4);
            } else {
                device const bfloat* qp = qIdx + ((size_t)(t0 + q) * nHeads + h) * 128ul + c4;
                const vec<bfloat, 4> bv = *(device const vec<bfloat, 4>*)qp;
                float4 v = float4(float(bv.x), float(bv.y), float(bv.z), float(bv.w));
                v = qw_mzf_fwht128_ortho(v, lane);
                *(threadgroup half4*)(tgMem.shQ + row * 128u + c4) = half4(v);
            }
        } else {
            *(threadgroup half4*)(tgMem.shQ + row * 128u + c4) = half4(0.0h);
        }
    }
    if (tid < 16u) {
        const uint q = tid >> 2u, h = tid & 3u;
        shW[tid] = (q < validM && h < nHeads) ? wScaled[(size_t)(t0 + q) * nHeads + h] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;
    smqa_mzf_hfrag qf[8];
    STEEL_PRAGMA_UNROLL
    for (short d = 0; d < 8; d++) {
        const half4 v0 = *(threadgroup const half4*)(tgMem.shQ + uint(sm) * 128u + uint(d) * 16u + uint(sn));
        const half4 v1 = *(threadgroup const half4*)(tgMem.shQ + uint(sm + 8) * 128u + uint(d) * 16u + uint(sn));
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
            qf[d][j]     = v0[j];
            qf[d][4 + j] = v1[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pageId = uint(pageTable[k0 >> 8u]);
    const uint pageOff0 = k0 & 255u;
    device const uchar* pageBase = idxKPool + (size_t)pageId * QW_SMQA_POLAR_PAGE_BYTES;
    device const half* pageRms = (device const half*)(pageBase + QW_SMQA_POLAR_RMS_OFFSET);
    for (uint i = tid; i < BN * 4u; i += 64u) {
        const uint kIdx = i >> 2u, q4Idx = i & 3u, c32 = q4Idx * 32u;
        threadgroup half* dst = tgMem.shK + kIdx * KSTRIDE + c32;
        if (kIdx < validN) {
            const half rms = pageRms[pageOff0 + kIdx];
            const uint4 p4 = *((device const uint4*)(pageBase + (size_t)(pageOff0 + kIdx) * 64ul) + q4Idx);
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

    const uint kCol0 = sg * 32u;
    if (kCol0 >= validN) return;
    threadgroup const half* shKSub = tgMem.shK + kCol0 * KSTRIDE;

    smqa_mzf_ffrag s[2] = {smqa_mzf_ffrag(0.0f), smqa_mzf_ffrag(0.0f)};
    STEEL_PRAGMA_UNROLL
    for (short d = 0; d < 8; d++) {
        smqa_mzf_hfrag kf0, kf1;
        const half4 a0 = *(threadgroup const half4*)(shKSub + uint(sm) * KSTRIDE + uint(d) * 16u + uint(sn));
        const half4 a1 = *(threadgroup const half4*)(shKSub + uint(sm + 8) * KSTRIDE + uint(d) * 16u + uint(sn));
        const half4 b0 = *(threadgroup const half4*)(shKSub + uint(sm + 16) * KSTRIDE + uint(d) * 16u + uint(sn));
        const half4 b1 = *(threadgroup const half4*)(shKSub + uint(sm + 24) * KSTRIDE + uint(d) * 16u + uint(sn));
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
            kf0[j] = a0[j]; kf0[4 + j] = a1[j];
            kf1[j] = b0[j]; kf1[4 + j] = b1[j];
        }
        BaseNAXFrag::mma(s[0], s[1], qf[d], metal::false_type{}, kf0, kf1, metal::true_type{});
    }

    const uint qA = uint(sm >> 2);
    const uint qB = 2u + qA;
    const uint h = uint(sm & 3);
    const float wA = shW[qA * 4u + h];
    const float wB = shW[qB * 4u + h];

    float accA[2][4], accB[2][4];
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < 2; f++) {
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; c++) {
            float vA = wA * max(0.0f, s[f][c]);
            vA += simd_shuffle_xor(vA, ushort(2));
            vA += simd_shuffle_xor(vA, ushort(4));
            accA[f][c] = vA;
            float vB = wB * max(0.0f, s[f][4 + c]);
            vB += simd_shuffle_xor(vB, ushort(2));
            vB += simd_shuffle_xor(vB, ushort(4));
            accB[f][c] = vB;
        }
    }

    if (h == 0u) {
        const uint limA = p.pos0 + t0 + qA + 1u;
        const uint limB = p.pos0 + t0 + qB + 1u;
        device float* dstA = (device float*)(scoreOut + (size_t)(t0 + qA) * p.scoreStride);
        device float* dstB = (device float*)(scoreOut + (size_t)(t0 + qB) * p.scoreStride);
        STEEL_PRAGMA_UNROLL
        for (short f = 0; f < 2; f++) {
            const uint colBase = k0 + kCol0 + uint(f * 16 + sn);
            if (qA < validM) {
                STEEL_PRAGMA_NO_UNROLL
                for (short c = 0; c < 4; c++) {
                    if (colBase + uint(c) < limA) dstA[colBase + uint(c)] = accA[f][c];
                }
            }
            if (qB < validM) {
                STEEL_PRAGMA_NO_UNROLL
                for (short c = 0; c < 4; c++) {
                    if (colBase + uint(c) < limB) dstB[colBase + uint(c)] = accB[f][c];
                }
            }
        }
    }
}
#endif // !defined(QW_DISABLE_NAX)

METAL_FUNC uint qw_smqa_f32_to_nonzero_key(float v) {
    const uint u = as_type<uint>(v);
    const uint s = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return max(1u, s);
}

// 4. Multi-TG Stage-2A exact Top-K over flat sMQA scores (8 TGs/row, lowest-index tie-break).
// Grid: (8, T, 1), Threadgroup: (256, 1, 1).
kernel void qwg_smqa_mzf_topk_part(
    device const float*             scores     [[buffer(0)]],
    device uint*                    partScores [[buffer(1)]],
    device uint*                    partIdx    [[buffer(2)]],
    constant SMQAMZFIdxScoreParams& p          [[buffer(3)]],
    uint2                           tg         [[threadgroup_position_in_grid]],
    uint                            tid        [[thread_index_in_threadgroup]],
    uint                            sg         [[simdgroup_index_in_threadgroup]],
    uint                            lane       [[thread_index_in_simdgroup]]
) {
    const uint part = tg.x, t = tg.y;
    if (part >= 8u || t >= p.T) return;
    const uint N = p.pos0 + t + 1u;
    const uint bStart = uint((uint64_t(part) * uint64_t(N)) >> 3u);
    const uint bEnd   = uint((uint64_t(part + 1u) * uint64_t(N)) >> 3u);
    const uint m      = bEnd - bStart;
    const size_t partBase = ((size_t)t * 8ul + part) * p.topK;
    if (m == 0u || p.topK == 0u) {
        for (uint k = tid; k < p.topK; k += 256u) { partScores[partBase + k] = 0u; partIdx[partBase + k] = 0u; }
        return;
    }

    device const float* rowScores = scores + (size_t)t * p.scoreStride;
    threadgroup uint hist[256], scanSum[8], rankCnt[128], rankBase[128];
    threadgroup uint sgTotal, chosenBin, greaterAccum;
    const uint kPart = min(p.topK, m);
    for (uint k = kPart + tid; k < p.topK; k += 256u) { partScores[partBase + k] = 0u; partIdx[partBase + k] = 0u; }

    if (m <= 4096u) {
        const uint mChunks = (m + 255u) >> 8u;
        uint myS[16];
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) {
            const uint b = (s << 8u) + tid;
            myS[s] = (s < mChunks && b < m) ? qw_smqa_f32_to_nonzero_key(rowScores[bStart + b]) : 0u;
        }
        if (tid == 0u) greaterAccum = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m <= kPart) {
            for (uint i = tid; i < m; i += 256u) {
                partScores[partBase + i] = qw_smqa_f32_to_nonzero_key(rowScores[bStart + i]);
                partIdx[partBase + i] = bStart + i;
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

    if (tid == 0u) { greaterAccum = 0u; chosenBin = 0u; sgTotal = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint threshU = 0u, mask = 0u;
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - (pass << 3u);
        hist[tid] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < m; i += 256u) {
            const uint key = qw_smqa_f32_to_nonzero_key(rowScores[bStart + i]);
            if ((key & mask) == threshU) {
                atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qwg_qsa_pick_bin(hist, scanSum, greaterAccum, chosenBin, sgTotal, kPart, pass == 3u, tid, sg, lane);
        threshU |= (chosenBin << shift);
        mask |= (0xFFu << shift);
    }
    const uint keepTies = kPart - greaterAccum;
    uint eqSoFar = 0u, outSoFar = 0u;
    for (uint base = 0u; base < m; base += 256u) {
        const uint i = base + tid;
        const uint key = (i < m) ? qw_smqa_f32_to_nonzero_key(rowScores[bStart + i]) : 0u;
        const bool isGt = (i < m) && (key > threshU);
        const bool isEq = (i < m) && (key == threshU);
        const uint eqPref = simd_prefix_exclusive_sum(isEq ? 1u : 0u);
        const uint eqSgSum = simd_sum(isEq ? 1u : 0u);
        if (lane == 0u) scanSum[sg] = eqSgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eqBase = eqSoFar, chunkEq = 0u;
        for (uint s = 0u; s < sg; ++s) eqBase += scanSum[s];
        for (uint s = 0u; s < 8u; ++s) chunkEq += scanSum[s];
        const bool pick = isGt || (isEq && (eqBase + eqPref < keepTies));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pkPref = simd_prefix_exclusive_sum(pick ? 1u : 0u);
        const uint pkSgSum = simd_sum(pick ? 1u : 0u);
        if (lane == 0u) scanSum[sg] = pkSgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pkBase = outSoFar, chunkPk = 0u;
        for (uint s = 0u; s < sg; ++s) pkBase += scanSum[s];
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

// 5. Multi-TG Stage-2B merge of 8 * topK sMQA survivors into ascending topKIndices + topKCounts.
// Grid: (T, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwg_smqa_mzf_topk_merge(
    device const uint*              partScores  [[buffer(0)]],
    device const uint*              partIdx     [[buffer(1)]],
    device int*                     topKIndices [[buffer(2)]],
    device int*                     topKCounts  [[buffer(3)]],
    constant SMQAMZFIdxScoreParams& p           [[buffer(4)]],
    uint                            t           [[threadgroup_position_in_grid]],
    uint                            tid         [[thread_index_in_threadgroup]],
    uint                            sg          [[simdgroup_index_in_threadgroup]],
    uint                            lane        [[thread_index_in_simdgroup]]
) {
    if (t >= p.T) return;
    const uint M = 8u * p.topK;
    const size_t inBase = (size_t)t * M;
    device int* dstList = topKIndices + (size_t)t * p.listStride;

    threadgroup uint hist[256], scanSum[8];
    threadgroup uint sgTotal, chosenBin, greaterAccum;
    uint myValid = 0u;
    for (uint i = tid; i < M; i += 256u) { if (partScores[inBase + i] != 0u) myValid += 1u; }
    myValid = simd_sum(myValid);
    if (lane == 0u) scanSum[sg] = myValid;
    if (tid == 0u) { greaterAccum = 0u; chosenBin = 0u; sgTotal = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint validTot = 0u;
    for (uint s = 0u; s < 8u; ++s) validTot += scanSum[s];
    const uint K = min(p.topK, validTot);
    if (tid == 0u) topKCounts[t] = int(K);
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
    uint gtSoFar = 0u, eqSoFar = 0u;
    for (uint base = 0u; base < M; base += 256u) {
        const uint i = base + tid;
        const uint key = (i < M) ? partScores[inBase + i] : 0u;
        const bool isGt = (key != 0u) && (takeAll || (key > threshU));
        const bool isEq = (key != 0u) && !takeAll && (key == threshU);

        const uint gtPref = simd_prefix_exclusive_sum(isGt ? 1u : 0u);
        const uint gtSgSum = simd_sum(isGt ? 1u : 0u);
        if (lane == 0u) scanSum[sg] = gtSgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gtBase = gtSoFar, chunkGt = 0u;
        for (uint s = 0u; s < sg; ++s) gtBase += scanSum[s];
        for (uint s = 0u; s < 8u; ++s) chunkGt += scanSum[s];
        if (isGt) dstList[gtBase + gtPref] = int(partIdx[inBase + i]);
        gtSoFar += chunkGt;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!takeAll && keepTies > 0u) {
            const uint eqPref = simd_prefix_exclusive_sum(isEq ? 1u : 0u);
            const uint eqSgSum = simd_sum(isEq ? 1u : 0u);
            if (lane == 0u) scanSum[sg] = eqSgSum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eqBase = eqSoFar, chunkEq = 0u;
            for (uint s = 0u; s < sg; ++s) eqBase += scanSum[s];
            for (uint s = 0u; s < 8u; ++s) chunkEq += scanSum[s];
            if (isEq && (eqBase + eqPref < keepTies)) {
                dstList[greaterAccum + eqBase + eqPref] = int(partIdx[inBase + i]);
            }
            eqSoFar += chunkEq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
