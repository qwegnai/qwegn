// qwattn_mla_mzf.metal — Multipole-Zonotope-Field (MZF-KV) GPU kernels:
// Split-SoA Polar sidecar packing, Bipolar DC ZonoCone-8 query prep, Multi-Query
// Apple10 NAX in-register scoring, and Zero-Subtraction Page-256 FMSA-2 attention.

#if !defined(QW_DISABLE_NAX)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "Metal 4 NAX kernels require -mmacosx-version-min=26.2 or newer."
#endif
#include "mlx/backend/metal/kernels/steel/defines.h"
#include "mlx/backend/metal/kernels/steel/utils/integral_constant.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#endif
#include "../include/qw_mla_mzf.metalh"
#include "../include/qw_fastmath_safe.metalh"
using namespace metal;

// 1. Packs staged FP16 k_idx [T, 128] -> Split-SoA 4-bit Gaussian Lloyd-Max Polar (66 B)
//    and staged FP16 k_pe [T, 64] -> Split-SoA INT8 Polar (66 B). Grid: (T, 1, 1), TG: (64, 1, 1).
kernel void qwg_mla_mzf_pack_sidecars(
    device const half*          stageKIdx [[buffer(0)]],
    device const half*          stageKPe  [[buffer(1)]],
    device uchar*               pooledOut [[buffer(2)]],
    device uchar*               kPeOut    [[buffer(3)]],
    constant MLAMZFPackParams&  p         [[buffer(4)]],
    uint                        t         [[threadgroup_position_in_grid]],
    uint                        sg        [[simdgroup_index_in_threadgroup]],
    uint                        lane      [[thread_index_in_simdgroup]]
) {
    if (t >= p.T) return;
    if (sg == 0u && p.hasIdx != 0u) {
        const float4 v = float4(*(device const half4*)(stageKIdx + (size_t)t * 128ul + lane * 4u));
        const float sq = simd_sum(dot(v, v));
        const float cleanSq = qw_is_finite_bits(sq) ? max(0.0f, sq) : 0.0f;
        const half rmsH = half(max(sqrt(cleanSq * 0.0078125f), 6.103515625e-5f));
        const float invRms = 1.0f / float(rmsH);
        const uint q0 = qw_mla_mzf_quant_lm4(qw_is_finite_bits(v.x) ? (v.x * invRms) : 0.0f);
        const uint q1 = qw_mla_mzf_quant_lm4(qw_is_finite_bits(v.y) ? (v.y * invRms) : 0.0f);
        const uint q2 = qw_mla_mzf_quant_lm4(qw_is_finite_bits(v.z) ? (v.z * invRms) : 0.0f);
        const uint q3 = qw_mla_mzf_quant_lm4(qw_is_finite_bits(v.w) ? (v.w * invRms) : 0.0f);
        const ushort packed2 = ushort((q0 | (q1 << 4u)) | ((q2 | (q3 << 4u)) << 8u));
        const uint dstPos = p.pos0 + t;
        *((device ushort*)(pooledOut + (size_t)dstPos * 64ul) + lane) = packed2;
        if (lane == 0u) {
            *((device half*)(pooledOut + p.idxRmsByteOff) + dstPos) = rmsH;
        }
    } else if (sg == 1u && p.hasKPe != 0u) {
        const float2 v = float2(*(device const half2*)(stageKPe + (size_t)t * 64ul + lane * 2u));
        const float a0 = qw_finite_abs(v.x), a1 = qw_finite_abs(v.y);
        const float mx = simd_max(max(a0, a1));
        const half scH = half(max(qw_q8_sanitize_max(mx) / 127.0f, 6.103515625e-5f));
        const float invSc = 1.0f / float(scH);
        const int i0 = qw_q8_quant_f(v.x, invSc);
        const int i1 = qw_q8_quant_f(v.y, invSc);
        const uint rawPos = p.pos0 + t;
        const uint dstPe = (p.kPeRingMask != 0u) ? (rawPos & p.kPeRingMask) : rawPos;
        *((device char2*)(kPeOut + (size_t)dstPe * 64ul) + lane) = char2(char(i0), char(i1));
        if (lane == 0u) {
            *((device half*)(kPeOut + p.kPeScaleByteOff) + dstPe) = scH;
        }
    }
}

// 2. Simdgroup-vectorized Bipolar DC ZonoCone-8 query prep (32 lanes x float4 = 128 dims/sg,
//    15 barriers vs 2,350): 4 pos + 3 neg cones + 1 Zonotope Center gBar. Grid: (T,1,1), TG: (128,1,1).
kernel void qwg_mla_mzf_zonocone_prep(
    device const half*              mlaQFull   [[buffer(0)]],
    device const float*             idxWeights [[buffer(1)]],
    device half*                    zonoQOut   [[buffer(2)]],
    device float*                   zonoWOut   [[buffer(3)]],
    constant MLAMZFZonoPrepParams&  p          [[buffer(4)]],
    uint                            t          [[threadgroup_position_in_grid]],
    uint                            tid        [[thread_index_in_threadgroup]],
    uint                            sg         [[simdgroup_index_in_threadgroup]],
    uint                            lane       [[thread_index_in_simdgroup]]
) {
    if (t >= p.T || p.idxDim != 128u) return;
    // Union shGBar4 into shU4 and shAssign into shSim + store 7 unit cone axes as half4 -> 19,072 B <= 19,114 B (3 TGs/core).
    alignas(16) threadgroup union {
        half4  shU4[64u * 32u];
        float4 shGBar4[4u * 32u];
    } uMem;
    threadgroup half4  shAx4[7u * 32u];
    threadgroup float  shSgConeW[4u * 8u];
    threadgroup float  shW[64];
    threadgroup float  shImp[64];
    threadgroup union {
        float shSim[64];
        uchar shAssign[64];
    } sMem;

    const uint H = min(p.idxHeads, 64u);
    const uint c4 = lane * 4u;
    const float invSqrtD = 0.08838834764831844f;
    device const half* qBase = mlaQFull + (size_t)t * p.qFullStride + p.qChannels;
    device const float* wBase = idxWeights + (size_t)t * p.idxHeads;

    if (tid < 32u) shSgConeW[tid] = 0.0f;
    for (uint i = tid; i < 7u * 32u; i += 128u) shAx4[i] = half4(0.0h);
    if (tid < H) shW[tid] = wBase[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint h = sg; h < H; h += 4u) {
        const float4 qv4 = float4(*(device const half4*)(qBase + h * 128u + c4));
        const float nm = sqrt(max(1e-12f, simd_sum(dot(qv4, qv4))));
        uMem.shU4[h * 32u + lane] = half4(qv4 * (1.0f / nm));
        if (lane == 0u) shImp[h] = fabs(shW[h]) * nm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 gBar4 = float4(0.0f);
    for (uint signPass = 0u; signPass < 2u; ++signPass) {
        const bool wantPos = (signPass == 0u);
        const uint coneBase = wantPos ? 0u : 4u;
        const uint kTarget = wantPos ? 4u : 3u;
        uint groupCount = 0u;
        int seed0 = -1;
        float bestImp0 = -1.0f;
        for (uint h = 0u; h < H; ++h) {
            const bool match = wantPos ? (shW[h] >= 0.0f) : (shW[h] < 0.0f);
            if (match) {
                groupCount += 1u;
                if (shImp[h] > bestImp0) { bestImp0 = shImp[h]; seed0 = int(h); }
            }
        }
        if (groupCount == 0u || seed0 < 0) continue;
        const uint k = min(kTarget, groupCount);
        if (sg == 0u) shAx4[coneBase * 32u + lane] = uMem.shU4[uint(seed0) * 32u + lane];
        if (tid < H) sMem.shSim[tid] = -2.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = 1u; c < k; ++c) {
            const float4 prevAx4 = float4(shAx4[(coneBase + c - 1u) * 32u + lane]);
            for (uint h = sg; h < H; h += 4u) {
                const bool match = wantPos ? (shW[h] >= 0.0f) : (shW[h] < 0.0f);
                if (!match) continue;
                const float s = simd_sum(dot(float4(uMem.shU4[h * 32u + lane]), prevAx4));
                if (lane == 0u && s > sMem.shSim[h]) sMem.shSim[h] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int bestH = seed0;
            float bestMinSim = 2.0f, bestTieImp = -1.0f;
            for (uint h = 0u; h < H; ++h) {
                const bool match = wantPos ? (shW[h] >= 0.0f) : (shW[h] < 0.0f);
                if (!match) continue;
                const float ms = sMem.shSim[h];
                if (ms < bestMinSim - 1e-6f || (fabs(ms - bestMinSim) <= 1e-6f && shImp[h] > bestTieImp)) {
                    bestMinSim = ms;
                    bestTieImp = shImp[h];
                    bestH = int(h);
                }
            }
            if (sg == 0u) shAx4[(coneBase + c) * 32u + lane] = uMem.shU4[uint(bestH) * 32u + lane];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint iter = 0u; iter < 3u; ++iter) {
            for (uint h = sg; h < H; h += 4u) {
                const bool match = wantPos ? (shW[h] >= 0.0f) : (shW[h] < 0.0f);
                if (!match) continue;
                const float4 uh4 = float4(uMem.shU4[h * 32u + lane]);
                uint bestC = 0u;
                float bestS = -1e30f;
                for (uint c = 0u; c < k; ++c) {
                    const float s = simd_sum(dot(uh4, float4(shAx4[(coneBase + c) * 32u + lane])));
                    if (s > bestS) { bestS = s; bestC = c; }
                }
                if (lane == 0u) sMem.shAssign[h] = uchar(bestC);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < k) {
                float4 sum4 = float4(0.0f);
                for (uint h = 0u; h < H; ++h) {
                    const bool match = wantPos ? (shW[h] >= 0.0f) : (shW[h] < 0.0f);
                    if (match && uint(sMem.shAssign[h]) == sg) {
                        sum4 = fma(float4(shImp[h]), float4(uMem.shU4[h * 32u + lane]), sum4);
                    }
                }
                const float sq = simd_sum(dot(sum4, sum4));
                if (sq > 1e-12f) shAx4[(coneBase + sg) * 32u + lane] = half4(sum4 * rsqrt(sq));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint h = sg; h < H; h += 4u) {
            const bool match = wantPos ? (shW[h] >= 0.0f) : (shW[h] < 0.0f);
            if (!match) continue;
            const float4 qh4 = float4(*(device const half4*)(qBase + h * 128u + c4));
            uint bestC = 0u;
            float bestDot = -1e30f;
            for (uint c = 0u; c < k; ++c) {
                const float dVal = simd_sum(dot(qh4, float4(shAx4[(coneBase + c) * 32u + lane])));
                if (dVal > bestDot) { bestDot = dVal; bestC = c; }
            }
            const float beta = max(0.0f, bestDot);
            const float wScaled = shW[h] * invSqrtD;
            if (lane == 0u) shSgConeW[sg * 8u + coneBase + bestC] += wScaled * beta;
            gBar4 = fma(float4(0.5f * wScaled), qh4 - beta * float4(shAx4[(coneBase + bestC) * 32u + lane]), gBar4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uMem.shGBar4[sg * 32u + lane] = gBar4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float4 gTot4 = (uMem.shGBar4[lane] + uMem.shGBar4[32u + lane]) + (uMem.shGBar4[64u + lane] + uMem.shGBar4[96u + lane]);
        const float gNorm = sqrt(max(0.0f, simd_sum(dot(gTot4, gTot4))));
        device half4* dstQ4 = (device half4*)(zonoQOut + (size_t)t * (8ul * 128ul));
        for (uint c = 0u; c < 7u; ++c) dstQ4[c * 32u + lane] = shAx4[c * 32u + lane];
        dstQ4[7u * 32u + lane] = (gNorm > 1e-12f) ? half4(gTot4 * (1.0f / gNorm)) : half4(0.0h);
        if (lane < 7u) {
            zonoWOut[(size_t)t * 8ul + lane] = (shSgConeW[lane] + shSgConeW[8u + lane])
                                             + (shSgConeW[16u + lane] + shSgConeW[24u + lane]);
        } else if (lane == 7u) {
            zonoWOut[(size_t)t * 8ul + 7u] = gNorm;
        }
    }
}

#if !defined(QW_DISABLE_NAX)
using namespace mlx::steel;
typedef BaseNAXFrag::dtype_frag_t<half>  mzf_hfrag;
typedef BaseNAXFrag::dtype_frag_t<float> mzf_ffrag;

METAL_FUNC void qw_mla_mzf_store_row32(
    device float* dst,
    uint colBase,
    short sn,
    uint rowMidPools,
    thread const float (&acc)[2][4]
) {
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < 2; f++) {
        const uint kIdx = colBase + uint(f * 16 + sn);
        if (kIdx + 3u < rowMidPools) {
            *(device float4*)(dst + kIdx) = float4(acc[f][0], acc[f][1], acc[f][2], acc[f][3]);
        } else {
            STEEL_PRAGMA_NO_UNROLL
            for (short c = 0; c < 4; c++) {
                if (kIdx + uint(c) < rowMidPools) dst[kIdx + uint(c)] = acc[f][c];
            }
        }
    }
}

// In-register 16-head x 32-key NAX ReLU-sum block (0 B shS TG SRAM!).
METAL_FUNC void qw_mla_mzf_nax_score_16x32(
    device const half* qBase,
    threadgroup const float* wBase,
    threadgroup const half* shKBase,
    uint kStride,
    short sm,
    short sn,
    float scale,
    thread float (&keyAcc)[2][4],
    bool hasHi8 = true
) {
    const uint hiOff = hasHi8 ? (8u * 128u) : 0u;
    mzf_hfrag qf[8];
    STEEL_PRAGMA_UNROLL
    for (short d = 0; d < 8; d++) {
        const uint colOff = uint(sm) * 128u + uint(d) * 16u + uint(sn);
        const half4 v0 = *(device const half4*)(qBase + colOff);
        const half4 v1 = *(device const half4*)(qBase + hiOff + colOff);
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
            qf[d][j]     = v0[j];
            qf[d][4 + j] = v1[j];
        }
    }

    mzf_ffrag s[2] = {mzf_ffrag(0.0f), mzf_ffrag(0.0f)};
    STEEL_PRAGMA_UNROLL
    for (short d = 0; d < 8; d++) {
        mzf_hfrag kf0, kf1;
        const half4 a0 = *(threadgroup const half4*)(shKBase + uint(sm) * kStride + uint(d) * 16u + uint(sn));
        const half4 a1 = *(threadgroup const half4*)(shKBase + uint(sm + 8) * kStride + uint(d) * 16u + uint(sn));
        const half4 b0 = *(threadgroup const half4*)(shKBase + uint(sm + 16) * kStride + uint(d) * 16u + uint(sn));
        const half4 b1 = *(threadgroup const half4*)(shKBase + uint(sm + 24) * kStride + uint(d) * 16u + uint(sn));
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
            kf0[j] = a0[j]; kf0[4 + j] = a1[j];
            kf1[j] = b0[j]; kf1[4 + j] = b1[j];
        }
        BaseNAXFrag::mma(s[0], s[1], qf[d], metal::false_type{}, kf0, kf1, metal::true_type{});
    }

    const float w0 = wBase[uint(sm)];
    const float w1 = hasHi8 ? wBase[uint(sm + 8)] : 0.0f;
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < 2; f++) {
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; c++) {
            const float hiTerm = hasHi8 ? (w1 * max(0.0f, s[f][4 + c] * scale)) : 0.0f;
            keyAcc[f][c] += w0 * max(0.0f, s[f][c] * scale) + hiTerm;
        }
    }
}

template <bool USE_POLAR_LM4>
METAL_FUNC void qw_mla_mzf_score_exact_nax_impl(
    device const half*       mlaQFull,
    device const float*      idxWeights,
    device const uchar*      pooledKeys,
    device float*            scoreScratch,
    constant MLAIndexerParams& p,
    uint                     idxRmsByteOff,
    uint2                    tg,
    uint                     tid,
    uint                     sg,
    threadgroup half*        shK,
    threadgroup float*       shW
) {
    constexpr uint BM = 8u, BN = 64u, KSTRIDE = 132u;
    const uint tBase = tg.y * BM;
    if (tBase >= p.T) return;
    const uint idxHeads = qw_mla_idx_heads(p);
    const uint poolShift = qw_mla_idx_pool_shift(p);
    const uint winBlocks = qw_mla_idx_window_blocks(p);
    const bool expandGroups = qw_mla_idx_expand_groups(p);
    const uint validM = min(BM, p.T - tBase);
    const uint priorGroups = expandGroups ? ((p.topKPools >> poolShift) - 1u) : p.topKPools;
    const uint maxMidPools = expandGroups
        ? ((p.pos0 + tBase + validM - 1u) >> poolShift)
        : (((p.pos0 + tBase + validM) >> poolShift) - min((p.pos0 + tBase + validM) >> poolShift, winBlocks));
    if (maxMidPools <= priorGroups) return;
    const uint pool0 = tg.x * BN;
    if (pool0 >= maxMidPools) return;

    const uint validN = min(BN, maxMidPools - pool0);
    if constexpr (!USE_POLAR_LM4) {
        device const half* pk = (device const half*)pooledKeys;
        for (uint i = tid; i < BN * 16u; i += 128u) {
            const uint kIdx = i >> 4u, c8 = (i & 15u) * 8u;
            const uint4 v4 = (kIdx < validN)
                ? *(device const uint4*)(pk + (size_t)(pool0 + kIdx) * 128ul + c8)
                : uint4(0u);
            *(threadgroup uint2*)(shK + kIdx * KSTRIDE + c8)      = v4.xy;
            *(threadgroup uint2*)(shK + kIdx * KSTRIDE + c8 + 4u) = v4.zw;
        }
    } else {
        device const half* keyRms = (device const half*)(pooledKeys + idxRmsByteOff);
        for (uint i = tid; i < BN * 4u; i += 128u) {
            const uint kIdx = i >> 2u, q4Idx = i & 3u, c32 = q4Idx * 32u;
            threadgroup half* dst = shK + kIdx * KSTRIDE + c32;
            if (kIdx < validN) {
                const half rms = keyRms[pool0 + kIdx];
                const uint4 p4 = *((device const uint4*)(pooledKeys + (size_t)(pool0 + kIdx) * 64ul) + q4Idx);
                qw_mla_mzf_unpack_lm4_8(p4.x, rms, dst +  0u);
                qw_mla_mzf_unpack_lm4_8(p4.y, rms, dst +  8u);
                qw_mla_mzf_unpack_lm4_8(p4.z, rms, dst + 16u);
                qw_mla_mzf_unpack_lm4_8(p4.w, rms, dst + 24u);
            } else {
                STEEL_PRAGMA_UNROLL
                for (uint z = 0u; z < 8u; ++z) *((threadgroup half4*)dst + z) = half4(0.0h);
            }
        }
    }
    for (uint i = tid; i < validM * idxHeads; i += 128u) {
        const uint m = i / idxHeads, h = i - m * idxHeads;
        shW[m * 64u + h] = idxWeights[(size_t)(tBase + m) * idxHeads + h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sgM = sg >> 1u, sgN = sg & 1u;
    const uint kCol0 = sgN * 32u;
    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;
    const float scale = 0.08838834764831844f;
    const uint qFullStride = p.qChannels + idxHeads * 128u;
    const uint nHeadChunks = (idxHeads + 15u) >> 4u;
    threadgroup const half* shKSub = shK + kCol0 * KSTRIDE;

    // Decode (validM == 1, idxHeads >= 32): split head chunks across sgM = 0..1 (100% 4-SG active, reuses shW[64..191]).
    if (validM == 1u && (idxHeads >> 4u) >= 2u) {
        const uint rowMidPools = expandGroups
            ? ((p.pos0 + tBase) >> poolShift)
            : (((p.pos0 + tBase + 1u) >> poolShift) - min((p.pos0 + tBase + 1u) >> poolShift, winBlocks));
        if (rowMidPools <= priorGroups) return;
        float keyAcc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        if (pool0 + kCol0 < rowMidPools) {
            device const half* qRow = mlaQFull + (size_t)tBase * qFullStride + p.qChannels;
            STEEL_PRAGMA_NO_UNROLL
            for (uint hc = sgM; hc < nHeadChunks; hc += 2u) {
                qw_mla_mzf_nax_score_16x32(qRow + hc * 16u * 128u, shW + hc * 16u,
                                           shKSub, KSTRIDE, sm, sn, scale, keyAcc, hc * 16u + 8u < idxHeads);
            }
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
        threadgroup float* shOut = shW + 64u + sgM * 64u;
        if (sm == 0) {
            STEEL_PRAGMA_UNROLL
            for (short f = 0; f < 2; f++) {
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; c++) {
                    shOut[kCol0 + uint(f * 16 + sn + c)] = keyAcc[f][c];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < validN && pool0 + tid < rowMidPools) {
            scoreScratch[(size_t)tBase * p.scoreStride + pool0 + tid] = shW[64u + tid] + shW[128u + tid];
        }
        return;
    }

    const uint qIdx0 = sgM * 4u;
    if (qIdx0 >= validM || kCol0 >= validN) return;

    STEEL_PRAGMA_NO_UNROLL
    for (uint mOff = 0u; mOff < 4u; ++mOff) {
        const uint m = qIdx0 + mOff;
        if (m >= validM) break;
        const uint rowMidPools = expandGroups
            ? ((p.pos0 + tBase + m) >> poolShift)
            : (((p.pos0 + tBase + m + 1u) >> poolShift) - min((p.pos0 + tBase + m + 1u) >> poolShift, winBlocks));
        if (rowMidPools <= priorGroups || pool0 + kCol0 >= rowMidPools) continue;

        float keyAcc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        device const half* qRow = mlaQFull + (size_t)(tBase + m) * qFullStride + p.qChannels;
        threadgroup const float* wRow = shW + m * 64u;
        STEEL_PRAGMA_NO_UNROLL
        for (uint hc = 0u; hc < nHeadChunks; ++hc) {
            qw_mla_mzf_nax_score_16x32(qRow + hc * 16u * 128u, wRow + hc * 16u,
                                       shKSub, KSTRIDE, sm, sn, scale, keyAcc, hc * 16u + 8u < idxHeads);
        }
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
        if (sm == 0) {
            qw_mla_mzf_store_row32(
                scoreScratch + (size_t)(tBase + m) * p.scoreStride,
                pool0 + kCol0, sn, rowMidPools, keyAcc);
        }
    }
}

// 5. Exact Multi-Query NAX scorer on FP16 pooledKeys (BM=8 x BN=64, 18,944 B <= 19,114 B = 3 TGs/core).
kernel void qwg_mla_mzf_score_exact_nax_f16(
    device const half* mlaQFull [[buffer(0)]], device const float* idxWeights [[buffer(1)]],
    device const half* pooledKeys [[buffer(2)]], device float* scoreScratch [[buffer(3)]],
    constant MLAIndexerParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  shK[64u * 132u];
    threadgroup float shW[8u * 64u];
    qw_mla_mzf_score_exact_nax_impl<false>(
        mlaQFull, idxWeights, (device const uchar*)pooledKeys, scoreScratch, p, 0u, tg, tid, sg, shK, shW);
}

// 6. Exact Multi-Query NAX scorer on 66B Split-SoA Polar-LM4 pooledKeys (BM=8 x BN=64, 18,944 B = 3 TGs/core).
kernel void qwg_mla_mzf_score_exact_nax_lm4(
    device const half* mlaQFull [[buffer(0)]], device const float* idxWeights [[buffer(1)]],
    device const uchar* pooledKeys [[buffer(2)]], device float* scoreScratch [[buffer(3)]],
    constant uint& idxRmsByteOff [[buffer(5)]], constant MLAIndexerParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  shK[64u * 132u];
    threadgroup float shW[8u * 64u];
    qw_mla_mzf_score_exact_nax_impl<true>(
        mlaQFull, idxWeights, pooledKeys, scoreScratch, p, idxRmsByteOff, tg, tid, sg, shK, shW);
}

// 7. Bipolar ZonoCone-8 Multi-Query NAX scorer on 66B Split-SoA Polar-LM4 pooledKeys (BM=8 x BN=64).
kernel void qwg_mla_mzf_score_zonocone8_nax_lm4(
    device const half* zonoQ [[buffer(0)]], device const float* zonoW [[buffer(1)]],
    device const uchar* pooledKeys [[buffer(2)]], device float* scoreScratch [[buffer(3)]],
    constant uint& idxRmsByteOff [[buffer(5)]], constant MLAIndexerParams& p [[buffer(6)]],
    uint2                      tg            [[threadgroup_position_in_grid]],
    uint                       tid           [[thread_index_in_threadgroup]],
    uint                       sg            [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 8u, BN = 64u, KSTRIDE = 132u;
    const uint tBase = tg.y * BM;
    if (tBase >= p.T) return;
    const uint poolShift = qw_mla_idx_pool_shift(p);
    const uint winBlocks = qw_mla_idx_window_blocks(p);
    const bool expandGroups = qw_mla_idx_expand_groups(p);
    const bool allReLUScaled = qw_mla_idx_all_relu_scaled(p);
    const uint validM = min(BM, p.T - tBase);
    const uint priorGroups = expandGroups ? ((p.topKPools >> poolShift) - 1u) : p.topKPools;
    const uint maxMidPools = expandGroups
        ? ((p.pos0 + tBase + validM - 1u) >> poolShift)
        : (((p.pos0 + tBase + validM) >> poolShift) - min((p.pos0 + tBase + validM) >> poolShift, winBlocks));
    if (maxMidPools <= priorGroups) return;
    const uint pool0 = tg.x * BN;
    if (pool0 >= maxMidPools) return;

    threadgroup half  shK[BN * KSTRIDE];
    threadgroup float shW[BM * 8u];

    const uint validN = min(BN, maxMidPools - pool0);
    device const half* keyRms = (device const half*)(pooledKeys + idxRmsByteOff);
    for (uint i = tid; i < BN * 4u; i += 128u) {
        const uint kIdx = i >> 2u, q4Idx = i & 3u, c32 = q4Idx * 32u;
        threadgroup half* dst = shK + kIdx * KSTRIDE + c32;
        if (kIdx < validN) {
            const half rms = keyRms[pool0 + kIdx];
            const uint4 p4 = *((device const uint4*)(pooledKeys + (size_t)(pool0 + kIdx) * 64ul) + q4Idx);
            qw_mla_mzf_unpack_lm4_8(p4.x, rms, dst +  0u);
            qw_mla_mzf_unpack_lm4_8(p4.y, rms, dst +  8u);
            qw_mla_mzf_unpack_lm4_8(p4.z, rms, dst + 16u);
            qw_mla_mzf_unpack_lm4_8(p4.w, rms, dst + 24u);
        } else {
            STEEL_PRAGMA_UNROLL
            for (uint z = 0u; z < 8u; ++z) *((threadgroup half4*)dst + z) = half4(0.0h);
        }
    }
    if (tid < BM * 8u) {
        const uint m = tid >> 3u, c = tid & 7u;
        const float wScale = allReLUScaled ? 0.08838834764831844f : 1.0f;
        shW[tid] = (m < validM) ? (zonoW[(size_t)(tBase + m) * 8ul + c] * wScale) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sgM = sg >> 1u, sgN = sg & 1u;
    const uint qPairBase = sgM * 4u, kCol0 = sgN * 32u;
    if (qPairBase >= validM || kCol0 >= validN) return;

    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;
    threadgroup const half* shKSub = shK + kCol0 * KSTRIDE;

    STEEL_PRAGMA_NO_UNROLL
    for (uint pair = 0u; pair < 2u; ++pair) {
        const uint m0 = qPairBase + pair * 2u;
        if (m0 >= validM) break;
        const bool hasM1 = (m0 + 1u < validM);
        mzf_hfrag qf[8];
        const size_t qChOff = allReLUScaled ? size_t(p.qChannels) : 0ul;
        const size_t qRowStride = qChOff + (8ul * 128ul);
        device const half* qp0 = zonoQ + (size_t)(tBase + m0) * qRowStride + qChOff;
        device const half* qp1 = hasM1 ? (zonoQ + (size_t)(tBase + m0 + 1u) * qRowStride + qChOff) : qp0;
        STEEL_PRAGMA_UNROLL
        for (short d = 0; d < 8; d++) {
            const half4 v0 = *(device const half4*)(qp0 + uint(sm) * 128u + uint(d) * 16u + uint(sn));
            const half4 v1 = hasM1
                ? *(device const half4*)(qp1 + uint(sm) * 128u + uint(d) * 16u + uint(sn))
                : half4(0.0h);
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < 4; j++) {
                qf[d][j]     = v0[j];
                qf[d][4 + j] = v1[j];
            }
        }
        mzf_ffrag s[2] = {mzf_ffrag(0.0f), mzf_ffrag(0.0f)};
        STEEL_PRAGMA_UNROLL
        for (short d = 0; d < 8; d++) {
            mzf_hfrag kf0, kf1;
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
        const float w0 = shW[m0 * 8u + uint(sm)];
        const float w1 = hasM1 ? shW[(m0 + 1u) * 8u + uint(sm)] : 0.0f;
        float acc0[2][4], acc1[2][4];
        const bool isLin = (!allReLUScaled) && (sm == 7);
        STEEL_PRAGMA_UNROLL
        for (short f = 0; f < 2; f++) {
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
                const float v0 = s[f][c], v1 = s[f][4 + c];
                float p0 = isLin ? (w0 * v0) : (w0 * max(0.0f, v0));
                float p1 = isLin ? (w1 * v1) : (w1 * max(0.0f, v1));
                p0 += simd_shuffle_xor(p0, ushort(2));
                p0 += simd_shuffle_xor(p0, ushort(4));
                p0 += simd_shuffle_xor(p0, ushort(16));
                p1 += simd_shuffle_xor(p1, ushort(2));
                p1 += simd_shuffle_xor(p1, ushort(4));
                p1 += simd_shuffle_xor(p1, ushort(16));
                acc0[f][c] = p0;
                acc1[f][c] = p1;
            }
        }
        if (sm == 0) {
            const uint mid0 = expandGroups
                ? ((p.pos0 + tBase + m0) >> poolShift)
                : (((p.pos0 + tBase + m0 + 1u) >> poolShift) - min((p.pos0 + tBase + m0 + 1u) >> poolShift, winBlocks));
            if (mid0 > priorGroups) {
                qw_mla_mzf_store_row32(
                    scoreScratch + (size_t)(tBase + m0) * p.scoreStride,
                    pool0 + kCol0, sn, mid0, acc0);
            }
            if (hasM1) {
                const uint mid1 = expandGroups
                    ? ((p.pos0 + tBase + m0 + 1u) >> poolShift)
                    : (((p.pos0 + tBase + m0 + 2u) >> poolShift) - min((p.pos0 + tBase + m0 + 2u) >> poolShift, winBlocks));
                if (mid1 > priorGroups) {
                    qw_mla_mzf_store_row32(
                        scoreScratch + (size_t)(tBase + m0 + 1u) * p.scoreStride,
                        pool0 + kCol0, sn, mid1, acc1);
                }
            }
        }
    }
}
#endif // !defined(QW_DISABLE_NAX)
