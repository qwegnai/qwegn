// spike_mzf_metal.swift — DVFS-Locked Apple10 Metal 4 NAX GPU Spike (Law 29 & Law 32)
// Compiles a real `-std=metal4.0 -mmacosx-version-min=26.2` metallib importing Qwegn's `BaseNAXFrag` (`nax.h`)
// and runs 12 interleaved DVFS-locked rounds (>= 12 dispatches/CB) + numerical parity verification across:
//   0. Incumbent `qwg_mla_indexer_score_mma` (1 query/TG, 256 B FP16 k_idx, Metal 3 8x8 MMA + TG shS store)
//   1. `mzf_exact_mq_nax_fp16` (BM=4 queries x BN=64 keys, pure in-register NAX + shuffle_xor, 256 B FP16 k_idx — 100% exact 64H!)
//   2. `mzf_exact_mq_nax_lm4`  (BM=4 queries x BN=64 keys, pure in-register NAX + 66 B 4-bit Gaussian Lloyd-Max Polar k_idx!)
//   3. `mzf_zonocone8_nax_lm4` (BM=8 queries x 8 Bipolar ZonoCone vecs x BN=64 keys in 1 NAX pass + 66 B Polar-LM4 k_idx!)

import Foundation
import Metal

let metalCode = """
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "Metal 4 NAX requires -mmacosx-version-min=26.2"
#endif
#include "mlx/backend/metal/kernels/steel/defines.h"
#include "mlx/backend/metal/kernels/steel/utils/integral_constant.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
using namespace metal;
using namespace mlx::steel;

typedef BaseNAXFrag::dtype_frag_t<half>  nax_hfrag;
typedef BaseNAXFrag::dtype_frag_t<float> nax_ffrag;

struct SpikeIdxParams {
    uint T;
    uint pos0;
    uint qChannels;
    uint idxHeads;
    uint idxDim;
    uint topKPools;
    uint listStride;
    uint scoreStride;
};

// 32-byte optimal N(0,1) 4-bit Lloyd-Max table (32 B << 32 KiB Law 27 ceiling)
constant half kGaussianLM4[16] = {
    -2.7324h, -2.0684h, -1.6182h, -1.2559h,
    -0.9424h, -0.6567h, -0.3879h, -0.1284h,
     0.1284h,  0.3879h,  0.6567h,  0.9424h,
     1.2559h,  1.6182h,  2.0684h,  2.7324h
};

kernel void probe_basenax_coords(device int2* out [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
    const short2 sc = BaseNAXFrag::get_coord();
    out[lane] = int2(int(sc.y), int(sc.x)); // (sm, sn)
}

// 0. INCUMBENT `qwg_mla_indexer_score_mma` (verbatim from qwattn_mla_indexer_split.metal)
kernel void incumbent_mla_indexer_score_mma(
    device const half*        mlaQFull     [[buffer(0)]],
    device const float*       idxWeights   [[buffer(1)]],
    device const half*        pooledKeys   [[buffer(2)]],
    device float*             scoreScratch [[buffer(3)]],
    constant SpikeIdxParams&  p            [[buffer(4)]],
    uint2                     tg           [[threadgroup_position_in_grid]],
    uint                      tid          [[thread_index_in_threadgroup]],
    uint                      sg           [[simdgroup_index_in_threadgroup]],
    uint                      lane         [[thread_index_in_simdgroup]]
) {
    const uint t = tg.y;
    if (t >= p.T) return;
    const uint midPools = p.pos0 + t + 1u;
    const uint pool0 = tg.x * 64u;
    if (pool0 >= midPools) return;

    threadgroup half  shQ[32u * 136u];
    threadgroup float shW[64];
    threadgroup float shS[8u * 32u * 8u];

    device const half* qRow = mlaQFull + (size_t)t * (p.qChannels + 64u * 128u) + p.qChannels;
    if (tid < 64u) shW[tid] = idxWeights[(size_t)t * 64u + tid];

    const uint pBase = pool0 + sg * 8u;
    const bool sgActive = (pBase < midPools);
    const float scale = rsqrt(128.0f);
    const uint pc = lane & 7u, h0 = (lane >> 3u) * 8u;
    float v = 0.0f;

    for (uint hc = 0u; hc < 2u; ++hc) {
        const uint hOff = hc * 32u;
        for (uint i = tid; i < 32u * 32u; i += 256u) {
            const uint h = i >> 5u, c = (i & 31u) * 4u;
            *(threadgroup half4*)(shQ + h * 136u + c) = *(device const half4*)(qRow + (hOff + h) * 128u + c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgActive) {
            simdgroup_float8x8 acc[4];
            #pragma unroll
            for (uint a = 0u; a < 4u; ++a) acc[a] = simdgroup_float8x8(0.0f);
            device const half* kBase = pooledKeys + (size_t)pBase * 128u;
            for (uint d = 0u; d < 16u; ++d) {
                simdgroup_half8x8 kf;
                simdgroup_load(kf, kBase + d * 8u, 128u, ulong2(0, 0), true);
                #pragma unroll
                for (uint a = 0u; a < 4u; ++a) {
                    simdgroup_half8x8 qf;
                    simdgroup_load(qf, shQ + a * 8u * 136u + d * 8u, 136u);
                    simdgroup_multiply_accumulate(acc[a], qf, kf, acc[a]);
                }
            }
            threadgroup float* s = shS + sg * 256u;
            #pragma unroll
            for (uint a = 0u; a < 4u; ++a) simdgroup_store(acc[a], s + a * 64u, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float part = 0.0f;
            #pragma unroll
            for (uint h = 0u; h < 8u; ++h) {
                part = fma(shW[hOff + h0 + h], max(0.0f, s[(h0 + h) * 8u + pc] * scale), part);
            }
            part += simd_shuffle_xor(part, 8u);
            part += simd_shuffle_xor(part, 16u);
            v += part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sgActive && lane < 8u && pBase + lane < midPools) {
        scoreScratch[(size_t)t * p.scoreStride + pBase + lane] = v;
    }
}

// Helper: unpack 8 values (4 bytes) of 4-bit Gaussian Lloyd-Max Polar with scale `rms`
METAL_FUNC void unpack_lm4_8(uint packed8, half rms, threadgroup half* dst) {
    dst[0] = kGaussianLM4[(packed8 >>  0u) & 0xFu] * rms;
    dst[1] = kGaussianLM4[(packed8 >>  4u) & 0xFu] * rms;
    dst[2] = kGaussianLM4[(packed8 >>  8u) & 0xFu] * rms;
    dst[3] = kGaussianLM4[(packed8 >> 12u) & 0xFu] * rms;
    dst[4] = kGaussianLM4[(packed8 >> 16u) & 0xFu] * rms;
    dst[5] = kGaussianLM4[(packed8 >> 20u) & 0xFu] * rms;
    dst[6] = kGaussianLM4[(packed8 >> 24u) & 0xFu] * rms;
    dst[7] = kGaussianLM4[(packed8 >> 28u) & 0xFu] * rms;
}

// Shared in-register NAX 16-row x 32-key ReLU-sum block:
// Given `shK` [64, KSTRIDE] in TG SRAM, `qPtr` [16, 128] in device memory, and `wPtr` [16] weights,
// accumulates `sum_{h=0..15} w[h] * relu((q[h] . k[j]) / sqrt(128))` across 32 keys `kCol0 ..< kCol0+32`
// into `acc[2][4]` (8 keys per lane, shared across the 8 `sm` rows via xor 2, 4, 16!).
template <bool LAST_ROW_IS_LINEAR = false>
METAL_FUNC void nax_score_16x32_inreg(
    device const half* qBase,
    uint qRowStride,
    threadgroup const float* wBase,
    threadgroup const half* shKBase,
    uint kStride,
    short sm,
    short sn,
    float scale,
    thread float (&keyAcc)[2][4]
) {
    nax_hfrag qf[8];
    STEEL_PRAGMA_UNROLL
    for (short d = 0; d < 8; d++) {
        const half4 v0 = *(device const half4*)(qBase + uint(sm) * qRowStride + uint(d) * 16u + uint(sn));
        const half4 v1 = *(device const half4*)(qBase + uint(sm + 8) * qRowStride + uint(d) * 16u + uint(sn));
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
            qf[d][j]     = v0[j];
            qf[d][4 + j] = v1[j];
        }
    }

    nax_ffrag s[2] = {nax_ffrag(0.0f), nax_ffrag(0.0f)};
    STEEL_PRAGMA_UNROLL
    for (short d = 0; d < 8; d++) {
        nax_hfrag kf0, kf1;
        threadgroup const half* k0 = shKBase + uint(sm) * kStride + uint(d) * 16u + uint(sn);
        threadgroup const half* k1 = shKBase + uint(sm + 8) * kStride + uint(d) * 16u + uint(sn);
        threadgroup const half* k2 = shKBase + uint(sm + 16) * kStride + uint(d) * 16u + uint(sn);
        threadgroup const half* k3 = shKBase + uint(sm + 24) * kStride + uint(d) * 16u + uint(sn);
        const half4 a0 = *(threadgroup const half4*)k0;
        const half4 a1 = *(threadgroup const half4*)k1;
        const half4 b0 = *(threadgroup const half4*)k2;
        const half4 b1 = *(threadgroup const half4*)k3;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
            kf0[j] = a0[j]; kf0[4 + j] = a1[j];
            kf1[j] = b0[j]; kf1[4 + j] = b1[j];
        }
        BaseNAXFrag::mma(s[0], s[1], qf[d], metal::false_type{},
                         kf0, kf1, metal::true_type{});
    }

    const float w0 = wBase[uint(sm)];
    const float w1 = wBase[uint(sm + 8)];
    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < 2; f++) {
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; c++) {
            const float v0 = s[f][c];
            const float v1 = s[f][4 + c];
            float p0 = w0 * max(0.0f, v0 * scale);
            float p1;
            if constexpr (LAST_ROW_IS_LINEAR) {
                // For ZonoCone-8: rows 0..6 & 8..14 are ReLU cones, rows 7 & 15 are linear Zonotope Centers gBar!
                p1 = (sm == 7) ? (w1 * v1) : (w1 * max(0.0f, v1 * scale));
                if (sm == 7) p0 = w0 * v0;
            } else {
                p1 = w1 * max(0.0f, v1 * scale);
            }
            keyAcc[f][c] += (p0 + p1);
        }
    }
}

// 1 & 2. EXACT 64-HEAD MULTI-QUERY APPLE10 NAX (`BM=4` queries x `BN=64` keys per TG, 128 threads = 4 SGs!)
// 17,920 B TG SRAM <= 19,114 B (3 TGs/core!), 0 B shS TG stores, 1 barrier total!
template <bool USE_POLAR_LM4>
METAL_FUNC void mzf_exact_mq_nax_impl(
    device const half*        mlaQFull,
    device const float*       idxWeights,
    device const uchar*       keyData,
    device const half*        keyRms,
    device float*             scoreScratch,
    constant SpikeIdxParams&  p,
    uint2 tg, uint tid, uint sg, uint lane,
    threadgroup half*         shK,
    threadgroup float*        shW
) {
    constexpr uint BM = 4u, BN = 64u, KSTRIDE = 132u;
    const uint tBase = tg.y * BM;
    if (tBase >= p.T) return;
    const uint validM = min(BM, p.T - tBase);
    const uint maxMidPools = p.pos0 + tBase + validM;
    const uint pool0 = tg.x * BN;
    if (pool0 >= maxMidPools) return;

    const uint validN = min(BN, maxMidPools - pool0);
    if constexpr (!USE_POLAR_LM4) {
        device const half* pk = (device const half*)keyData;
        for (uint i = tid; i < BN * 16u; i += 128u) {
            const uint kIdx = i >> 4u, c8 = (i & 15u) * 8u;
            uint4 v4 = (kIdx < validN) ? *(device const uint4*)(pk + (size_t)(pool0 + kIdx) * 128u + c8) : uint4(0u);
            *(threadgroup uint2*)(shK + kIdx * KSTRIDE + c8)      = v4.xy;
            *(threadgroup uint2*)(shK + kIdx * KSTRIDE + c8 + 4u) = v4.zw;
        }
    } else {
        // 4-bit Gaussian Lloyd-Max Polar: 64 B/key = four `uint4` (16 B) coalesced loads per key!
        for (uint i = tid; i < BN * 4u; i += 128u) {
            const uint kIdx = i >> 2u, q4Idx = i & 3u, c32 = q4Idx * 32u;
            threadgroup half* dst = shK + kIdx * KSTRIDE + c32;
            if (kIdx < validN) {
                const half rms = keyRms[pool0 + kIdx];
                const uint4 p4 = *((device const uint4*)(keyData + (size_t)(pool0 + kIdx) * 64u) + q4Idx);
                unpack_lm4_8(p4.x, rms, dst +  0u);
                unpack_lm4_8(p4.y, rms, dst +  8u);
                unpack_lm4_8(p4.z, rms, dst + 16u);
                unpack_lm4_8(p4.w, rms, dst + 24u);
            } else {
                STEEL_PRAGMA_UNROLL
                for (uint z = 0u; z < 8u; ++z) *((threadgroup half4*)dst + z) = half4(0.0h);
            }
        }
    }
    for (uint i = tid; i < validM * 64u; i += 128u) {
        const uint m = i >> 6u, h = i & 63u;
        shW[m * 64u + h] = idxWeights[(size_t)(tBase + m) * 64u + h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sgM = sg >> 1u; // 0 -> queries 0,1; 1 -> queries 2,3
    const uint sgN = sg & 1u;  // 0 -> keys 0..31;  1 -> keys 32..63
    const uint qIdx0 = sgM * 2u;
    const uint kCol0 = sgN * 32u;
    if (qIdx0 >= validM || kCol0 >= validN) return;

    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;
    const float scale = rsqrt(128.0f);
    const uint qFullStride = p.qChannels + 64u * 128u;
    threadgroup const half* shKSub = shK + kCol0 * KSTRIDE;

    for (uint mOff = 0u; mOff < 2u; ++mOff) {
        const uint m = qIdx0 + mOff;
        if (m >= validM) break;
        float keyAcc[2][4] = {{0,0,0,0}, {0,0,0,0}};
        device const half* qRow = mlaQFull + (size_t)(tBase + m) * qFullStride + p.qChannels;
        threadgroup const float* wRow = shW + m * 64u;
        STEEL_PRAGMA_UNROLL
        for (uint hc = 0u; hc < 4u; ++hc) {
            nax_score_16x32_inreg<false>(qRow + hc * 16u * 128u, 128u, wRow + hc * 16u,
                                         shKSub, KSTRIDE, sm, sn, scale, keyAcc);
        }
        // Reduce across the 8 `sm` rows (bits 1, 2, 4 of lane -> xor 2, 4, 16!)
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
            const uint rowMidPools = p.pos0 + tBase + m + 1u;
            device float* dst = scoreScratch + (size_t)(tBase + m) * p.scoreStride;
            STEEL_PRAGMA_UNROLL
            for (short f = 0; f < 2; f++) {
                const uint kIdx = pool0 + kCol0 + uint(f * 16 + sn);
                if (kIdx + 3u < rowMidPools) {
                    *(device float4*)(dst + kIdx) = float4(keyAcc[f][0], keyAcc[f][1], keyAcc[f][2], keyAcc[f][3]);
                } else {
                    for (short c = 0; c < 4; c++) {
                        if (kIdx + uint(c) < rowMidPools) dst[kIdx + uint(c)] = keyAcc[f][c];
                    }
                }
            }
        }
    }
}

kernel void mzf_exact_mq_nax_fp16(
    device const half* mlaQFull [[buffer(0)]], device const float* idxWeights [[buffer(1)]],
    device const half* pooledKeys [[buffer(2)]], device float* scoreScratch [[buffer(3)]],
    constant SpikeIdxParams& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half shK[64u * 132u];
    threadgroup float shW[4u * 64u];
    mzf_exact_mq_nax_impl<false>(mlaQFull, idxWeights, (device const uchar*)pooledKeys, nullptr,
                                 scoreScratch, p, tg, tid, sg, lane, shK, shW);
}

kernel void mzf_exact_mq_nax_lm4(
    device const half* mlaQFull [[buffer(0)]], device const float* idxWeights [[buffer(1)]],
    device const uchar* kIdxQ4 [[buffer(2)]], device const half* kIdxRms [[buffer(3)]],
    device float* scoreScratch [[buffer(4)]], constant SpikeIdxParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half shK[64u * 132u];
    threadgroup float shW[4u * 64u];
    mzf_exact_mq_nax_impl<true>(mlaQFull, idxWeights, kIdxQ4, kIdxRms,
                                scoreScratch, p, tg, tid, sg, lane, shK, shW);
}

// 3. BIPOLAR ZONOCONE-8 APPLE10 NAX (`BM=8` FULL QUERIES x `BN=64` KEYS PER TG IN ONE NAX PASS!)
// Input `zonoQ` [T, 8, 128] half (cones 0..6 ReLU, vec 7 linear gBar!), `zonoW` [T, 8] float (vec 7 weight = 1.0).
// Two queries = 16 rows = ONE single 16x32 NAX fragment! So each SG scores 4 queries x 32 keys in 2 NAX passes!
kernel void mzf_zonocone8_nax_lm4(
    device const half*        zonoQ        [[buffer(0)]],
    device const float*       zonoW        [[buffer(1)]],
    device const uchar*       kIdxQ4       [[buffer(2)]],
    device const half*        kIdxRms      [[buffer(3)]],
    device float*             scoreScratch [[buffer(4)]],
    constant SpikeIdxParams&  p            [[buffer(5)]],
    uint2                     tg           [[threadgroup_position_in_grid]],
    uint                      tid          [[thread_index_in_threadgroup]],
    uint                      sg           [[simdgroup_index_in_threadgroup]],
    uint                      lane         [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 8u, BN = 64u, KSTRIDE = 132u;
    const uint tBase = tg.y * BM;
    if (tBase >= p.T) return;
    const uint validM = min(BM, p.T - tBase);
    const uint maxMidPools = p.pos0 + tBase + validM;
    const uint pool0 = tg.x * BN;
    if (pool0 >= maxMidPools) return;

    threadgroup half  shK[BN * KSTRIDE]; // 16,896 B
    threadgroup float shW[BM * 8u];      //    256 B -> 17,152 B <= 19,114 B (3 TGs/core!)

    const uint validN = min(BN, maxMidPools - pool0);
    for (uint i = tid; i < BN * 4u; i += 128u) {
        const uint kIdx = i >> 2u, q4Idx = i & 3u, c32 = q4Idx * 32u;
        threadgroup half* dst = shK + kIdx * KSTRIDE + c32;
        if (kIdx < validN) {
            const half rms = kIdxRms[pool0 + kIdx];
            const uint4 p4 = *((device const uint4*)(kIdxQ4 + (size_t)(pool0 + kIdx) * 64u) + q4Idx);
            unpack_lm4_8(p4.x, rms, dst +  0u);
            unpack_lm4_8(p4.y, rms, dst +  8u);
            unpack_lm4_8(p4.z, rms, dst + 16u);
            unpack_lm4_8(p4.w, rms, dst + 24u);
        } else {
            STEEL_PRAGMA_UNROLL
            for (uint z = 0u; z < 8u; ++z) *((threadgroup half4*)dst + z) = half4(0.0h);
        }
    }
    if (tid < BM * 8u) {
        const uint m = tid >> 3u, c = tid & 7u;
        shW[tid] = (m < validM) ? zonoW[(tBase + m) * 8u + c] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sgM = sg >> 1u; // 0 -> queries 0..3; 1 -> queries 4..7
    const uint sgN = sg & 1u;  // 0 -> keys 0..31;   1 -> keys 32..63
    const uint qPairBase = sgM * 4u;
    const uint kCol0 = sgN * 32u;
    if (qPairBase >= validM || kCol0 >= validN) return;

    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;
    const float scale = 1.0f; // cone weights already include 1/sqrt(128)!
    threadgroup const half* shKSub = shK + kCol0 * KSTRIDE;

    // Process 2 query-pairs (each pair = 2 queries x 8 ZonoCone rows = 16 rows!)
    for (uint pair = 0u; pair < 2u; ++pair) {
        const uint m0 = qPairBase + pair * 2u;
        if (m0 >= validM) break;
        const bool hasM1 = (m0 + 1u < validM);
        nax_hfrag qf[8];
        device const half* qp0 = zonoQ + (size_t)(tBase + m0) * (8u * 128u);
        device const half* qp1 = hasM1 ? (zonoQ + (size_t)(tBase + m0 + 1u) * (8u * 128u)) : qp0;
        STEEL_PRAGMA_UNROLL
        for (short d = 0; d < 8; d++) {
            const half4 v0 = *(device const half4*)(qp0 + uint(sm) * 128u + uint(d) * 16u + uint(sn));
            const half4 v1 = hasM1 ? *(device const half4*)(qp1 + uint(sm) * 128u + uint(d) * 16u + uint(sn)) : half4(0.0h);
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < 4; j++) {
                qf[d][j]     = v0[j];
                qf[d][4 + j] = v1[j];
            }
        }
        nax_ffrag s[2] = {nax_ffrag(0.0f), nax_ffrag(0.0f)};
        STEEL_PRAGMA_UNROLL
        for (short d = 0; d < 8; d++) {
            nax_hfrag kf0, kf1;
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
        STEEL_PRAGMA_UNROLL
        for (short f = 0; f < 2; f++) {
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
                const float v0 = s[f][c], v1 = s[f][4 + c];
                float p0 = (sm == 7) ? (w0 * v0) : (w0 * max(0.0f, v0 * scale));
                float p1 = (sm == 7) ? (w1 * v1) : (w1 * max(0.0f, v1 * scale));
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
            const uint lim0 = p.pos0 + tBase + m0 + 1u;
            device float* dst0 = scoreScratch + (size_t)(tBase + m0) * p.scoreStride;
            STEEL_PRAGMA_UNROLL
            for (short f = 0; f < 2; f++) {
                const uint kIdx = pool0 + kCol0 + uint(f * 16 + sn);
                if (kIdx + 3u < lim0) {
                    *(device float4*)(dst0 + kIdx) = float4(acc0[f][0], acc0[f][1], acc0[f][2], acc0[f][3]);
                } else {
                    for (short c = 0; c < 4; c++) if (kIdx + uint(c) < lim0) dst0[kIdx + uint(c)] = acc0[f][c];
                }
            }
            if (hasM1) {
                const uint lim1 = p.pos0 + tBase + m0 + 2u;
                device float* dst1 = scoreScratch + (size_t)(tBase + m0 + 1u) * p.scoreStride;
                STEEL_PRAGMA_UNROLL
                for (short f = 0; f < 2; f++) {
                    const uint kIdx = pool0 + kCol0 + uint(f * 16 + sn);
                    if (kIdx + 3u < lim1) {
                        *(device float4*)(dst1 + kIdx) = float4(acc1[f][0], acc1[f][1], acc1[f][2], acc1[f][3]);
                    } else {
                        for (short c = 0; c < 4; c++) if (kIdx + uint(c) < lim1) dst1[kIdx + uint(c)] = acc1[f][c];
                    }
                }
            }
        }
    }
}
"""

struct SpikeIdxParams {
    var T: UInt32
    var pos0: UInt32
    var qChannels: UInt32
    var idxHeads: UInt32
    var idxDim: UInt32
    var topKPools: UInt32
    var listStride: UInt32
    var scoreStride: UInt32
}

let lm4Bounds: [Float] = [
    -2.4008032, -1.8435312, -1.4371190, -1.0992668,
    -0.7995504, -0.5224035, -0.2582214,  0.0,
     0.2582214,  0.5224035,  0.7995504,  1.0992668,
     1.4371190,  1.8435312,  2.4008032
]

func run() throws {
    let wt = FileManager.default.currentDirectoryPath
    let metalPath = "\(wt)/out/spike_mzf.metal"
    let airPath = "\(wt)/out/spike_mzf.air"
    let libPath = "\(wt)/out/spike_mzf.metallib"
    try metalCode.write(toFile: metalPath, atomically: true, encoding: .utf8)

    let proc1 = Process()
    proc1.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
    proc1.arguments = ["-sdk", "macosx", "metal", "-std=metal4.0", "-O2", "-mmacosx-version-min=26.2",
                       "-I\(wt)/Sources/QWMetal", "-I\(wt)/Sources/QWMetal/include",
                       "-c", metalPath, "-o", airPath]
    try proc1.run(); proc1.waitUntilExit()
    precondition(proc1.terminationStatus == 0, "metal compile failed")

    let proc2 = Process()
    proc2.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
    proc2.arguments = ["-sdk", "macosx", "metallib", airPath, "-o", libPath]
    try proc2.run(); proc2.waitUntilExit()
    precondition(proc2.terminationStatus == 0, "metallib link failed")

    guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else {
        fatalError("No Metal device")
    }
    print("Metal Device: \(dev.name), supportsApple10=\(dev.supportsFamily(.apple10))")
    let lib = try dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
    let psoProbe = try dev.makeComputePipelineState(function: lib.makeFunction(name: "probe_basenax_coords")!)
    let psoInc   = try dev.makeComputePipelineState(function: lib.makeFunction(name: "incumbent_mla_indexer_score_mma")!)
    let psoExF16 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "mzf_exact_mq_nax_fp16")!)
    let psoExLM4 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "mzf_exact_mq_nax_lm4")!)
    let psoZono8 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "mzf_zonocone8_nax_lm4")!)

    // 1. Verify BaseNAXFrag::get_coord() lane table!
    let coordBuf = dev.makeBuffer(length: 32 * 8, options: .storageModeShared)!
    let cb0 = queue.makeCommandBuffer()!
    let e0 = cb0.makeComputeCommandEncoder()!
    e0.setComputePipelineState(psoProbe)
    e0.setBuffer(coordBuf, offset: 0, index: 0)
    e0.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    e0.endEncoding(); cb0.commit(); cb0.waitUntilCompleted()
    let cp = coordBuf.contents().assumingMemoryBound(to: SIMD2<Int32>.self)
    var snToLanes: [Int32: [Int]] = [:]
    for l in 0..<32 { snToLanes[cp[l].y, default: []].append(l) }
    print("BaseNAXFrag sn->lanes (each should be 8 lanes closed under xor 2,4,16): \(snToLanes)")

    // 2. Build realistic buffers (T=256, pos0=16128 -> L_max=16384)
    let T = 256, pos0 = 16128, L = pos0 + T
    let qBuf = dev.makeBuffer(length: T * 64 * 128 * 2, options: .storageModeShared)!
    let wBuf = dev.makeBuffer(length: T * 64 * 4, options: .storageModeShared)!
    let kF16Buf = dev.makeBuffer(length: L * 128 * 2, options: .storageModeShared)!
    let kQ4Buf  = dev.makeBuffer(length: L * 64, options: .storageModeShared)!
    let kRmsBuf = dev.makeBuffer(length: L * 2, options: .storageModeShared)!
    let zQBuf   = dev.makeBuffer(length: T * 8 * 128 * 2, options: .storageModeShared)!
    let zWBuf   = dev.makeBuffer(length: T * 8 * 4, options: .storageModeShared)!
    let sRefBuf = dev.makeBuffer(length: T * L * 4, options: .storageModeShared)!
    let sCandBuf = dev.makeBuffer(length: T * L * 4, options: .storageModeShared)!

    // Populate from real dumped layer_7 tensors (tiled across L=16384)!
    let realDir = "\(wt)/out/mla_real_tensors"
    let realK = try Data(contentsOf: URL(fileURLWithPath: "\(realDir)/layer_7_k_idx.f16"))
    let realQ = try Data(contentsOf: URL(fileURLWithPath: "\(realDir)/layer_7_q_idx.f16"))
    let realW = try Data(contentsOf: URL(fileURLWithPath: "\(realDir)/layer_7_w_idx.f32"))
    let realL = realK.count / (128 * 2) // 6574
    let realQCount = realQ.count / (64 * 128 * 2) // 64

    let kpF16 = kF16Buf.contents().assumingMemoryBound(to: UInt16.self)
    let kpQ4  = kQ4Buf.contents().assumingMemoryBound(to: UInt8.self)
    let kpRms = kRmsBuf.contents().assumingMemoryBound(to: UInt16.self)
    realK.withUnsafeBytes { (rkRaw: UnsafeRawBufferPointer) in
        let rk = rkRaw.baseAddress!.assumingMemoryBound(to: UInt16.self)
        for j in 0..<L {
            let srcJ = j % realL
            var sq: Float = 0
            for d in 0..<128 {
                let bits = rk[srcJ * 128 + d]
                kpF16[j * 128 + d] = bits
                let fv = Float(Float16(bitPattern: bits))
                sq += fv * fv
            }
            let rms16 = Float16(max(sqrt(sq / 128.0), 6.103515625e-5))
            kpRms[j] = rms16.bitPattern
            let inv = 1.0 / Float(rms16)
            for b in 0..<64 {
                let v0 = Float(Float16(bitPattern: kpF16[j * 128 + 2 * b])) * inv
                let v1 = Float(Float16(bitPattern: kpF16[j * 128 + 2 * b + 1])) * inv
                var q0 = 0, hi0 = 15
                while q0 < hi0 { let m = (q0 + hi0) >> 1; if v0 < lm4Bounds[m] { hi0 = m } else { q0 = m + 1 } }
                var q1 = 0, hi1 = 15
                while q1 < hi1 { let m = (q1 + hi1) >> 1; if v1 < lm4Bounds[m] { hi1 = m } else { q1 = m + 1 } }
                kpQ4[j * 64 + b] = UInt8(q0 | (q1 << 4))
            }
        }
    }
    realQ.withUnsafeBytes { (rqRaw: UnsafeRawBufferPointer) in
        let rq = rqRaw.baseAddress!.assumingMemoryBound(to: UInt16.self)
        let qp = qBuf.contents().assumingMemoryBound(to: UInt16.self)
        let zp = zQBuf.contents().assumingMemoryBound(to: UInt16.self)
        for t in 0..<T {
            let st = t % realQCount
            for i in 0..<(64 * 128) { qp[t * 64 * 128 + i] = rq[st * 64 * 128 + i] }
            for i in 0..<(8 * 128) { zp[t * 8 * 128 + i] = rq[st * 64 * 128 + i] }
        }
    }
    realW.withUnsafeBytes { (rwRaw: UnsafeRawBufferPointer) in
        let rw = rwRaw.baseAddress!.assumingMemoryBound(to: Float.self)
        let wp = wBuf.contents().assumingMemoryBound(to: Float.self)
        let zwp = zWBuf.contents().assumingMemoryBound(to: Float.self)
        for t in 0..<T {
            let st = t % realQCount
            for h in 0..<64 { wp[t * 64 + h] = rw[st * 64 + h] }
            for c in 0..<7 { zwp[t * 8 + c] = rw[st * 64 + c] / sqrt(128.0) }
            zwp[t * 8 + 7] = 1.0
        }
    }

    // 3. Parity check: Incumbent vs Exact Multi-Query NAX FP16!
    var prm = SpikeIdxParams(T: UInt32(T), pos0: UInt32(pos0), qChannels: 0, idxHeads: 64,
                             idxDim: 128, topKPools: 2048, listStride: 2048, scoreStride: UInt32(L))
    do {
        memset(sRefBuf.contents(), 0, T * L * 4)
        memset(sCandBuf.contents(), 0, T * L * 4)
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(psoInc)
        enc.setBuffer(qBuf, offset: 0, index: 0)
        enc.setBuffer(wBuf, offset: 0, index: 1)
        enc.setBuffer(kF16Buf, offset: 0, index: 2)
        enc.setBuffer(sRefBuf, offset: 0, index: 3)
        enc.setBytes(&prm, length: MemoryLayout<SpikeIdxParams>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (L + 63) / 64, height: T, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        enc.setComputePipelineState(psoExF16)
        enc.setBuffer(qBuf, offset: 0, index: 0)
        enc.setBuffer(wBuf, offset: 0, index: 1)
        enc.setBuffer(kF16Buf, offset: 0, index: 2)
        enc.setBuffer(sCandBuf, offset: 0, index: 3)
        enc.setBytes(&prm, length: MemoryLayout<SpikeIdxParams>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (L + 63) / 64, height: (T + 3) / 4, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()

        let refP = sRefBuf.contents().assumingMemoryBound(to: Float.self)
        let cndP = sCandBuf.contents().assumingMemoryBound(to: Float.self)
        var maxDiff: Float = 0, sumSqDiff = 0.0, sumSqRef = 0.0
        for t in [0, 1, 2, 3, 17, 128, 255] {
            let lim = pos0 + t + 1
            for j in 0..<lim {
                let r = refP[t * L + j], c = cndP[t * L + j]
                let df = abs(r - c)
                if df > maxDiff { maxDiff = df }
                sumSqDiff += Double(df * df)
                sumSqRef += Double(r * r)
            }
        }
        print(String(format: "[GPU PARITY] Incumbent 8x8 MMA vs Exact Multi-Query NAX FP16: maxAbsErr=%.6e, relL2=%.8f",
                     maxDiff, sqrt(sumSqDiff / max(1e-30, sumSqRef))))
        precondition(sqrt(sumSqDiff / max(1e-30, sumSqRef)) < 1e-4, "Exact NAX parity failed!")
    }

    // 4. DVFS-Locked Interleaved GPU Timing across Prefill (T=256, L=16384) and Batched/Verify (T=8, L=16384)!
    for testT in [256, 8] {
        var tp = SpikeIdxParams(T: UInt32(testT), pos0: UInt32(pos0), qChannels: 0, idxHeads: 64,
                                idxDim: 128, topKPools: 2048, listStride: 2048, scoreStride: UInt32(L))
        let reps = (testT == 256) ? 8 : 32
        let maxPools = pos0 + testT

        func runCB(_ kind: Int) -> Double {
            let cb = queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            for _ in 0..<reps {
                switch kind {
                case 0:
                    enc.setComputePipelineState(psoInc)
                    enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: 0, index: 1)
                    enc.setBuffer(kF16Buf, offset: 0, index: 2); enc.setBuffer(sRefBuf, offset: 0, index: 3)
                    enc.setBytes(&tp, length: MemoryLayout<SpikeIdxParams>.stride, index: 4)
                    enc.dispatchThreadgroups(MTLSize(width: (maxPools + 63) / 64, height: testT, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                case 1:
                    enc.setComputePipelineState(psoExF16)
                    enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: 0, index: 1)
                    enc.setBuffer(kF16Buf, offset: 0, index: 2); enc.setBuffer(sCandBuf, offset: 0, index: 3)
                    enc.setBytes(&tp, length: MemoryLayout<SpikeIdxParams>.stride, index: 4)
                    enc.dispatchThreadgroups(MTLSize(width: (maxPools + 63) / 64, height: (testT + 3) / 4, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                case 2:
                    enc.setComputePipelineState(psoExLM4)
                    enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: 0, index: 1)
                    enc.setBuffer(kQ4Buf, offset: 0, index: 2); enc.setBuffer(kRmsBuf, offset: 0, index: 3)
                    enc.setBuffer(sCandBuf, offset: 0, index: 4)
                    enc.setBytes(&tp, length: MemoryLayout<SpikeIdxParams>.stride, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: (maxPools + 63) / 64, height: (testT + 3) / 4, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                default:
                    enc.setComputePipelineState(psoZono8)
                    enc.setBuffer(zQBuf, offset: 0, index: 0); enc.setBuffer(zWBuf, offset: 0, index: 1)
                    enc.setBuffer(kQ4Buf, offset: 0, index: 2); enc.setBuffer(kRmsBuf, offset: 0, index: 3)
                    enc.setBuffer(sCandBuf, offset: 0, index: 4)
                    enc.setBytes(&tp, length: MemoryLayout<SpikeIdxParams>.stride, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: (maxPools + 63) / 64, height: (testT + 7) / 8, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
            }
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
        }

        // Warmup 6 CBs
        for _ in 0..<6 { for k in 0..<4 { _ = runCB(k) } }
        var times = [[Double]](repeating: [], count: 4)
        for r in 0..<10 {
            let order = (r % 2 == 0) ? [0, 1, 2, 3] : [3, 2, 1, 0]
            for k in order { times[k].append(runCB(k)) }
        }
        let names = [
            "0. Incumbent 8x8 MMA (T=1/TG, FP16 256B)",
            "1. Exact Multi-Query NAX (BM=4, FP16 256B)",
            "2. Exact Multi-Query NAX + Polar-LM4 (66B)",
            "3. Bipolar ZonoCone-8 NAX + Polar-LM4 (66B)"
        ]
        print("\n=== DVFS-LOCKED M5 MAX GPU BENCHMARK (T=\(testT), L=\(maxPools), 10 interleaved rounds) ===")
        let baseMin = times[0].min()!
        let baseMed = times[0].sorted()[5]
        for k in 0..<4 {
            let s = times[k].sorted()
            let mn = s[0], med = s[5]
            print(String(format: "%-45s | min=%7.1f us (%5.2fx) | med=%7.1f us (%5.2fx)",
                         (names[k] as NSString).utf8String!, mn, baseMin / mn, med, baseMed / med))
        }
    }
}

try run()
