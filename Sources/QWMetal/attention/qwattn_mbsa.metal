// qwattn_mbsa.metal — Maxwell Block-Sparse GQA indexer prep, NAX top-k selector & scalar fallback attention.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "include/qw_geometry_constants.metalh"
#include "include/qw_dequant.metalh"
#include "include/qw_kv_paged.metalh"
#include "include/qw_mzf_polar.metalh"
using namespace metal;

#if !defined(QW_DISABLE_NAX)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "NAX cooperative_tensor kernels require -mmacosx-version-min=26.2 or newer (Apple MPP operand_index ABI)."
#endif
#include "mlx/backend/metal/kernels/steel/defines.h"
#include "mlx/backend/metal/kernels/steel/utils/integral_constant.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
using namespace mlx::steel;
#endif // !defined(QW_DISABLE_NAX)

typedef QWH8 MBSAH8;
static inline MBSAH8 mbsa_asH8(uint4 w) { return qwg_u4_to_h8(w); }

// Fused per-head RMSNorm (1+w law) + NeoX RoPE on indexer QKV [rows, (kvHeads+1)*headDim].
// Writes rotated idxQOut [rows, kvHeads*headDim] and appends idxKCache[pos0.., headDim].
kernel void qwg_mbsa_index_prep_f16(const device uint4* qkvRaw [[buffer(0)]],
                                    device uint4*       qOut   [[buffer(1)]],
                                    device uint4*       kCache [[buffer(2)]],
                                    const device uint4* wq     [[buffer(3)]],
                                    const device uint4* wk     [[buffer(4)]],
                                    const device float* table  [[buffer(5)]],
                                    constant uint4&     dims   [[buffer(6)]], // (pos0, kvHeads, headU4, _)
                                    constant float&     eps    [[buffer(7)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint  ti [[thread_index_in_threadgroup]]) {
    const uint pos0 = dims.x;
    const uint kvHeads = dims.y;
    const uint headU4 = dims.z;
    const uint r = tg.y;
    const bool isK = (tg.x == kvHeads);
    const uint head = isK ? kvHeads : tg.x;
    const uint totalHeads = kvHeads + 1u;
    const uint srcStrideU4 = (dims.w != 0u) ? dims.w : (totalHeads * headU4);

    const device uint4* src = qkvRaw + (size_t)r * srcStrideU4 + (size_t)head * headU4;
    device uint4* dst = isK
        ? (kCache + (size_t)(pos0 + r) * headU4)
        : (qOut + ((size_t)r * kvHeads + head) * headU4);
    const device uint4* w = isK ? wk : wq;
    const bool active = ti < headU4;

    uint4 xw = active ? src[ti] : uint4(0u);
    MBSAH8 xv = mbsa_asH8(xw);
    MBSAH8 wv = active ? mbsa_asH8(w[ti]) : mbsa_asH8(uint4(0u));
    float acc = 0.0f;
    for (int i = 0; i < 8; i++) { float v = float(xv.v[i]); acc += v * v; }
    float rstd = rsqrt(simd_sum(acc) / float(headU4 * 8u) + eps);
    float xn[8];
    for (int i = 0; i < 8; i++) xn[i] = float(xv.v[i]) * rstd * (float(wv.v[i]) + 1.0f);

    const uint effRopeDims = min(uint(QW_ROPE_DIMS), (headU4 * 8u) & ~15u);
    const uint ropeSlots = effRopeDims / 8u;
    const uint partnerHalf = effRopeDims / 16u;
    const uint partner = (ti < partnerHalf) ? (ti + partnerHalf) : (ti - partnerHalf);

    float pf[8];
    if (partnerHalf > 0u && ropeSlots <= 32u) {
        const ushort srcLane = ushort(partner & 31u);
        #pragma unroll
        for (int i = 0; i < 8; i++) pf[i] = simd_shuffle(xn[i], srcLane);
    } else if (ti < ropeSlots) {
        MBSAH8 xvP = mbsa_asH8((active && partner < headU4) ? src[partner] : uint4(0u));
        MBSAH8 wvP = mbsa_asH8((active && partner < headU4) ? w[partner] : uint4(0u));
        for (int i = 0; i < 8; i++) pf[i] = float(xvP.v[i]) * rstd * (float(wvP.v[i]) + 1.0f);
    }

    if (active) {
        MBSAH8 out8;
        if (ti < ropeSlots) {
            const device float* cs = table + (size_t)(pos0 + r) * QW_ROPE_DIMS;
            const bool firstHalf = ti < partnerHalf;
            const uint pBase = (firstHalf ? ti : (ti - partnerHalf)) * 8u;
            for (int i = 0; i < 8; i++) {
                uint p = pBase + uint(i);
                float c = cs[p], sn = cs[QW_ROPE_DIMS / 2u + p];
                float rotv = firstHalf ? -pf[i] : pf[i];
                out8.v[i] = half(xn[i] * c + rotv * sn);
            }
        } else {
            for (int i = 0; i < 8; i++) out8.v[i] = half(xn[i]);
        }
        dst[ti] = qwg_h8_to_u4(out8);
    }
}

// Orthonormal 32-point Walsh-Hadamard across 4 contiguous lanes x 8 contiguous channels/lane.
METAL_FUNC void qw_mbsa_fwht32_4x8(thread float (&v)[8], uint ti) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    float a4 = v[4] + v[5], a5 = v[4] - v[5], a6 = v[6] + v[7], a7 = v[6] - v[7];
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    v[0] = b0 + b4; v[1] = b1 + b5; v[2] = b2 + b6; v[3] = b3 + b7;
    v[4] = b0 - b4; v[5] = b1 - b5; v[6] = b2 - b6; v[7] = b3 - b7;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float p1 = simd_shuffle_xor(v[i], ushort(1));
        v[i] = ((ti & 1u) == 0u) ? (v[i] + p1) : (p1 - v[i]);
        const float p2 = simd_shuffle_xor(v[i], ushort(2));
        v[i] = (((ti & 2u) == 0u) ? (v[i] + p2) : (p2 - v[i])) * 0.17677669529663689f;
    }
}

// Fused MBSA indexer prep with block-32 FWHT on idxQ and Split-SoA Polar-LM4 (66 B/tok) on idxKCache.
kernel void qwg_mbsa_index_prep_polar_lm4(const device uint4* qkvRaw          [[buffer(0)]],
                                          device uint4*       qOut            [[buffer(1)]],
                                          device uchar*       kCache          [[buffer(2)]],
                                          const device uint4* wq              [[buffer(3)]],
                                          const device uint4* wk              [[buffer(4)]],
                                          const device float* table           [[buffer(5)]],
                                          constant uint4&     dims            [[buffer(6)]],
                                          constant float&     eps             [[buffer(7)]],
                                          constant uint&      polarRmsByteOff [[buffer(8)]],
                                          uint2 tg [[threadgroup_position_in_grid]],
                                          uint  ti [[thread_index_in_threadgroup]]) {
    const uint pos0 = dims.x, kvHeads = dims.y, headU4 = dims.z, r = tg.y;
    const bool isK = (tg.x == kvHeads);
    const uint head = isK ? kvHeads : tg.x;
    const uint srcStrideU4 = (dims.w != 0u) ? dims.w : ((kvHeads + 1u) * headU4);
    const bool active = ti < headU4;

    const device uint4* src = qkvRaw + (size_t)r * srcStrideU4 + (size_t)head * headU4;
    const device uint4* w = isK ? wk : wq;
    MBSAH8 xv = mbsa_asH8(active ? src[ti] : uint4(0u));
    MBSAH8 wv = mbsa_asH8(active ? w[ti] : uint4(0u));
    float acc = 0.0f;
    for (int i = 0; i < 8; i++) { float v = float(xv.v[i]); acc += v * v; }
    const float rstd = rsqrt(simd_sum(acc) / float(headU4 * 8u) + eps);
    float xn[8];
    for (int i = 0; i < 8; i++) xn[i] = float(xv.v[i]) * rstd * (float(wv.v[i]) + 1.0f);

    const uint effRopeDims = min(uint(QW_ROPE_DIMS), (headU4 * 8u) & ~15u);
    const uint ropeSlots = effRopeDims / 8u, partnerHalf = effRopeDims / 16u;
    const uint partner = (ti < partnerHalf) ? (ti + partnerHalf) : (ti - partnerHalf);
    float pf[8];
    if (partnerHalf > 0u && ropeSlots <= 32u) {
        const ushort srcLane = ushort(partner & 31u);
        #pragma unroll
        for (int i = 0; i < 8; i++) pf[i] = simd_shuffle(xn[i], srcLane);
    } else {
        for (int i = 0; i < 8; i++) pf[i] = 0.0f;
    }

    float rot[8];
    if (active && ti < ropeSlots) {
        const device float* cs = table + (size_t)(pos0 + r) * QW_ROPE_DIMS;
        const bool firstHalf = ti < partnerHalf;
        const uint pBase = (firstHalf ? ti : (ti - partnerHalf)) * 8u;
        for (int i = 0; i < 8; i++) {
            uint p = pBase + uint(i);
            rot[i] = xn[i] * cs[p] + (firstHalf ? -pf[i] : pf[i]) * cs[QW_ROPE_DIMS / 2u + p];
        }
    } else {
        for (int i = 0; i < 8; i++) rot[i] = active ? xn[i] : 0.0f;
    }
    qw_mbsa_fwht32_4x8(rot, ti);

    if (!isK) {
        if (active) {
            MBSAH8 out8;
            for (int i = 0; i < 8; i++) out8.v[i] = half(rot[i]);
            qOut[((size_t)r * kvHeads + head) * headU4 + ti] = qwg_h8_to_u4(out8);
        }
        return;
    }
    float sq = 0.0f;
    if (active) { for (int i = 0; i < 8; i++) sq = fma(rot[i], rot[i], sq); }
    sq += simd_shuffle_xor(sq, ushort(1));
    sq += simd_shuffle_xor(sq, ushort(2));
    sq += simd_shuffle_xor(sq, ushort(4));
    sq += simd_shuffle_xor(sq, ushort(8));
    const half rmsH = half(sqrt(max(sq * (1.0f / 128.0f), 1e-16f)));
    const float invRms = (float(rmsH) > 0.0f) ? (1.0f / float(rmsH)) : 0.0f;
    if (active) {
        uint packed8 = 0u;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            packed8 |= (qw_mzf_quant_lm4(rot[i] * invRms) << (uint(i) * 4u));
        }
        ((device uint*)(kCache + (size_t)(pos0 + r) * 64ul))[ti] = packed8;
    }
    if (ti == 0u) {
        ((device half*)(kCache + polarRmsByteOff))[pos0 + r] = rmsH;
    }
}

// Per-(group, query) MBSA block-max scorer & selector. Grid = (kvHeads, rows, 1), TG = 256.
kernel void qwg_mbsa_select_blocks(const device half* idxQ       [[buffer(0)]],
                                   const device half* idxKCache  [[buffer(1)]],
                                   device int*        blockList  [[buffer(2)]],
                                   device int*        blockCount [[buffer(3)]],
                                   constant uint4&    p0         [[buffer(4)]], // (pos0, kvHeads | (idxHeads<<16), idxDim | ((rmsOff>>8)<<9), blockSize)
                                   constant uint4&    p1         [[buffer(5)]], // (prefixBlks, localBlks, remoteBlks, listStride)
                                   uint2 tg [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    const uint kvh = tg.x, qi = tg.y;
    const uint pos = p0.x + qi;
    const uint kvHeads = p0.y & 0xFFFFu;
    const uint rawIdxH = p0.y >> 16u;
    const uint idxHeads = (rawIdxH != 0u) ? rawIdxH : kvHeads;
    const uint headDim = p0.z & 0x1FFu, blockSize = p0.w;
    const size_t polarRmsByteOff = size_t(p0.z >> 9u) << 8u;
    const uint prefixBlks = p1.x, localBlks = p1.y, remoteBlks = p1.z, listStride = p1.w;
    const uint curBlk = pos / blockSize;
    const uint localStartBlk = (curBlk + 1u > localBlks) ? (curBlk + 1u - localBlks) : 0u;
    const size_t slotBase = ((size_t)qi * kvHeads + kvh) * listStride;

    if (curBlk < prefixBlks + localBlks + remoteBlks || localStartBlk <= prefixBlks + remoteBlks) {
        const uint totalBlks = min(curBlk + 1u, listStride);
        for (uint b = tid; b < totalBlks; b += 256u) blockList[slotBase + b] = int(b);
        if (tid == 0u) blockCount[(size_t)qi * kvHeads + kvh] = int(totalBlks);
        return;
    }

    threadgroup float sharedQ[256];
    threadgroup float sgMax[8];
    threadgroup float topScores[32];
    threadgroup int   topIds[32];
    const uint rKeep = min(remoteBlks, 32u);
    if (tid < rKeep) { topScores[tid] = -1e30f; topIds[tid] = -1; }
    const float idxScale = rsqrt(float(headDim));
    const uint subCount = max(1u, idxHeads / max(1u, kvHeads));
    const uint idxHBase = (idxHeads < kvHeads) ? ((kvh * idxHeads) / kvHeads) : (kvh * subCount);
    const device half* qRow = idxQ + ((size_t)qi * idxHeads + idxHBase) * headDim;
    for (uint d = tid; d < headDim; d += 256u) sharedQ[d] = float(qRow[d]) * idxScale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg = tid >> 5u, lane = tid & 31u;
    uint worstSlot = 0u;
    float worstScore = -1e30f;

    if (headDim == 128u && subCount == 1u) {
        const uint hp = lane >> 4u, d8 = (lane & 15u) << 3u;
        const float4 qLo = *(threadgroup const float4*)(sharedQ + d8);
        const float4 qHi = *(threadgroup const float4*)(sharedQ + d8 + 4u);
        for (uint bBase = prefixBlks; bBase < localStartBlk; bBase += 8u) {
            const uint b = bBase + sg;
            float tokMax = -1e30f;
            if (b < localStartBlk) {
                const uint tStart = b * blockSize;
                for (uint off = 0u; off < blockSize; off += 2u) {
                    const uint kOff = off + hp;
                    float dotv = -1e30f;
                    if (kOff < blockSize) {
                        float d;
                        if (polarRmsByteOff != 0ul) {
                            const size_t tok = (size_t)(tStart + kOff);
                            const float rms = float(((const device half*)((const device uchar*)idxKCache + polarRmsByteOff))[tok]);
                            const uint pk = ((const device uint*)((const device uchar*)idxKCache + tok * 64ul))[lane & 15u];
                            const float4 k0 = float4(float(kGaussianLM4[(pk >>  0u) & 0xFu]),
                                                     float(kGaussianLM4[(pk >>  4u) & 0xFu]),
                                                     float(kGaussianLM4[(pk >>  8u) & 0xFu]),
                                                     float(kGaussianLM4[(pk >> 12u) & 0xFu])) * rms;
                            const float4 k1 = float4(float(kGaussianLM4[(pk >> 16u) & 0xFu]),
                                                     float(kGaussianLM4[(pk >> 20u) & 0xFu]),
                                                     float(kGaussianLM4[(pk >> 24u) & 0xFu]),
                                                     float(kGaussianLM4[(pk >> 28u) & 0xFu])) * rms;
                            d = dot(qLo, k0) + dot(qHi, k1);
                        } else {
                            const uint4 raw = *(const device uint4*)(idxKCache + (size_t)(tStart + kOff) * 128u + d8);
                            const half4 kh0 = as_type<half4>(raw.xy), kh1 = as_type<half4>(raw.zw);
                            d = dot(qLo, float4(kh0)) + dot(qHi, float4(kh1));
                        }
                        d += simd_shuffle_xor(d, ushort(1));
                        d += simd_shuffle_xor(d, ushort(2));
                        d += simd_shuffle_xor(d, ushort(4));
                        d += simd_shuffle_xor(d, ushort(8));
                        dotv = d;
                    }
                    tokMax = max(tokMax, dotv);
                }
                const float peer = simd_shuffle_xor(tokMax, ushort(16));
                tokMax = max(tokMax, peer);
            }
            if (lane == 0u) sgMax[sg] = tokMax;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u && rKeep > 0u) {
                for (uint s = 0u; s < 8u && bBase + s < localStartBlk; s++) {
                    const float bScore = sgMax[s];
                    if (topIds[worstSlot] < 0 || bScore > worstScore) {
                        topScores[worstSlot] = bScore;
                        topIds[worstSlot] = int(bBase + s);
                        uint ws = 0u;
                        for (uint i = 1u; i < rKeep; i++) {
                            if (topIds[ws] >= 0 && (topIds[i] < 0 || topScores[i] < topScores[ws] || (topScores[i] == topScores[ws] && topIds[i] > topIds[ws]))) {
                                ws = i;
                            }
                        }
                        worstSlot = ws;
                        worstScore = topScores[ws];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint b = prefixBlks; b < localStartBlk; b++) {
            const uint tStart = b * blockSize;
            float tokMax = -1e38f;
            for (uint off = sg; off < blockSize; off += 8u) {
                const size_t tok = (size_t)(tStart + off);
                const device half* kRow = idxKCache + tok * headDim;
                const float kRms = (polarRmsByteOff != 0ul)
                    ? float(((const device half*)((const device uchar*)idxKCache + polarRmsByteOff))[tok])
                    : 1.0f;
                const device uchar* kNib = (const device uchar*)idxKCache + tok * (headDim >> 1u);
                float subScore = 0.0f;
                for (uint s = 0u; s < subCount; s++) {
                    const device half* qs = (s == 0u) ? nullptr : (qRow + (size_t)s * headDim);
                    float dotv = 0.0f;
                    for (uint d = lane; d < headDim; d += 32u) {
                        const float qv = (s == 0u) ? sharedQ[d] : (float(qs[d]) * idxScale);
                        float kv;
                        if (polarRmsByteOff != 0ul) {
                            const uchar bNib = kNib[d >> 1u];
                            const uint nib = ((d & 1u) == 0u) ? (bNib & 0xFu) : (bNib >> 4u);
                            kv = float(kGaussianLM4[nib]) * kRms;
                        } else {
                            kv = float(kRow[d]);
                        }
                        dotv += qv * kv;
                    }
                    const float sd = simd_sum(dotv);
                    subScore = (subCount == 1u) ? sd : (subScore + sd / float(subCount));
                }
                tokMax = max(tokMax, subScore);
            }
            if (lane == 0u) sgMax[sg] = tokMax;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u && rKeep > 0u) {
                float bScore = sgMax[0];
                for (uint i = 1u; i < 8u; i++) bScore = max(bScore, sgMax[i]);
                if (topIds[worstSlot] < 0 || bScore > worstScore) {
                    topScores[worstSlot] = bScore;
                    topIds[worstSlot] = int(b);
                    uint ws = 0u;
                    for (uint i = 1u; i < rKeep; i++) {
                        if (topIds[ws] >= 0 && (topIds[i] < 0 || topScores[i] < topScores[ws] || (topScores[i] == topScores[ws] && topIds[i] > topIds[ws]))) {
                            ws = i;
                        }
                    }
                    worstSlot = ws;
                    worstScore = topScores[ws];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0u) {
        for (uint i = 0u; i < rKeep; i++) {
            for (uint j = i + 1u; j < rKeep; j++) {
                if (topIds[j] >= 0 && (topIds[i] < 0 || topIds[j] < topIds[i])) {
                    int tmp = topIds[i]; topIds[i] = topIds[j]; topIds[j] = tmp;
                }
            }
        }
        uint outIdx = 0u;
        const uint prefixEnd = min(prefixBlks, localStartBlk);
        for (uint p = 0u; p < prefixEnd && outIdx < listStride; p++) blockList[slotBase + outIdx++] = int(p);
        for (uint r = 0u; r < rKeep && outIdx < listStride; r++) {
            if (topIds[r] >= 0) blockList[slotBase + outIdx++] = topIds[r];
        }
        for (uint l = localStartBlk; l <= curBlk && outIdx < listStride; l++) blockList[slotBase + outIdx++] = int(l);
        blockCount[(size_t)qi * kvHeads + kvh] = int(outIdx);
    }
}

template <uint MODE>
static inline void qwg_mbsa_attn_body(const device half* qgate, device half* kpool, device half* vpool,
                                      const device int* ktab, const device int* vtab,
                                      const device int* blockList, const device int* blockCount,
                                      device half* outp, uint4 params, uint tid, uint3 tg) {
    const uint head = tg.x, qi = tg.y, lane = tid & 31u, d0 = lane * 8u;
    const bool live = d0 < QW_HEAD_DIM;
    const uint kvh = head / QW_GQA_RATIO;
    const uint pos = params.x + qi, blockSize = params.y, listStride = params.z;

    const device half* qrow = qgate + (size_t)qi * QW_QPROJ_OUT + (size_t)head * QW_Q_STRIDE * QW_HEAD_DIM;
    float q8[8];
    for (uint i = 0; i < 8u; i++) q8[i] = (live ? float(qrow[d0 + i]) : 0.0f);
    float gf[8];
    for (uint i = 0; i < 8u; i++) gf[i] = 1.0f;
    if (QW_HAS_Q_GATE && live) {
        const device half* grow = qrow + QW_HEAD_DIM;
        for (uint i = 0; i < 8u; i++) gf[i] = 1.0f / (1.0f + metal::exp(-float(grow[d0 + i])));
    }

    const size_t slotBase = ((size_t)qi * QW_KV_HEADS + kvh) * listStride;
    const uint nBlks = (uint)blockCount[(size_t)qi * QW_KV_HEADS + kvh];
    const uint kvRow = QW_FC_KV_ROW, kvPgel = QW_FC_KV_PGEL;
    float m = -1e30f, lsum = 0.0f;
    float acc[8];
    for (uint i = 0; i < 8u; i++) acc[i] = 0.0f;

    for (uint bi = 0u; bi < nBlks; bi++) {
        const int rawBlk = blockList[slotBase + bi];
        if (rawBlk < 0) continue;
        const uint t0 = uint(rawBlk) * blockSize;
        if (t0 > pos) continue;
        const uint tEnd = min(pos + 1u, t0 + blockSize);
        for (uint j = t0; j < tEnd; j++) {
            const uint page = j >> 8, slot = j & 255u;
            const uint pk = (uint)ktab[page], pv = (uint)vtab[page];
            float k8[8], v8[8];
            for (uint i = 0; i < 8u; i++) { k8[i] = 0.0f; v8[i] = 0.0f; }
            if (live) {
                if (MODE == 0u) {
                    const uint64_t rowOff = (uint64_t)slot * kvRow + (uint64_t)kvh * QW_HEAD_DIM;
                    const device half* sk = kpool + (uint64_t)pk * kvPgel + rowOff;
                    const device half* sv = vpool + (uint64_t)pv * kvPgel + rowOff;
                    for (uint i = 0; i < 8u; i++) { k8[i] = float(sk[d0 + i]); v8[i] = float(sv[d0 + i]); }
                } else {
                    half kh[8], vh[8];
                    QW_KV_LOAD8(kh, kpool, pk, slot, kvh, d0, MODE)
                    QW_KV_LOAD8(vh, vpool, pv, slot, kvh, d0, MODE)
                    for (uint i = 0; i < 8u; i++) { k8[i] = float(kh[i]); v8[i] = float(vh[i]); }
                }
            }
            float dotv = 0.0f;
            for (uint i = 0; i < 8u; i++) dotv += q8[i] * k8[i];
            const float s = simd_sum(dotv) * QW_ATTN_SCALE;
            const float mnew = max(m, s);
            const float corr = (m > -1e29f) ? metal::exp(m - mnew) : 1.0f;
            const float p = metal::exp(s - mnew);
            for (uint i = 0; i < 8u; i++) acc[i] = acc[i] * corr + p * v8[i];
            lsum = lsum * corr + p;
            m = mnew;
        }
    }

    half hv[8];
    const float invL = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    for (uint i = 0; i < 8u; i++) hv[i] = live ? half(acc[i] * invL * gf[i]) : half(0.0f);
    fwht32_inplace(hv, lane);
    if (live) {
        device half* o = outp + (size_t)qi * (QW_Q_HEADS * QW_HEAD_DIM) + (size_t)head * QW_HEAD_DIM + d0;
        for (uint i = 0; i < 8u; i++) o[i] = hv[i];
    }
}

#define QW_MBSA_ATTN_ENTRY(SFX, MODE) \
kernel void qwg_mbsa_attn##SFX(const device half* qgate [[buffer(0)]], \
                               device half* kpool [[buffer(1)]], \
                               device half* vpool [[buffer(2)]], \
                               const device int* ktab [[buffer(3)]], \
                               const device int* vtab [[buffer(4)]], \
                               const device int* blockList [[buffer(5)]], \
                               const device int* blockCount [[buffer(6)]], \
                               device half* outp [[buffer(7)]], \
                               constant uint4& params [[buffer(8)]], \
                               uint tid [[thread_index_in_threadgroup]], \
                               uint3 tg [[threadgroup_position_in_grid]]) { \
    qwg_mbsa_attn_body<MODE>(qgate, kpool, vpool, ktab, vtab, blockList, blockCount, outp, params, tid, tg); \
}
QW_MBSA_ATTN_ENTRY(_f16, 0u)
QW_MBSA_ATTN_ENTRY(_q8,  1u)
QW_MBSA_ATTN_ENTRY(_q4,  2u)
#undef QW_MBSA_ATTN_ENTRY

#if !defined(QW_DISABLE_NAX)
// Prefill 32-query-tile MBSA block-max selector using NAX 16x16 MMA + union bitmask compaction (128T).
kernel void qwg_mbsa_select_blocks_tiled32(const device half* idxQ           [[buffer(0)]],
                                           const device half* idxKCache      [[buffer(1)]],
                                           device int*        tileBlockList  [[buffer(2)]],
                                           device uint*       tileBlockMask  [[buffer(3)]],
                                           device uint*       tileBlockCount [[buffer(4)]],
                                           constant uint4&    p0             [[buffer(5)]],
                                           constant uint4&    p1             [[buffer(6)]],
                                           constant uint4&    p2             [[buffer(7)]],
                                           uint2 tg  [[threadgroup_position_in_grid]],
                                           uint  tid [[thread_index_in_threadgroup]]) {
    const uint kvh = tg.x, tileIdx = tg.y;
    const uint rows = p2.x, listStride = p2.y;
    const size_t polarRmsByteOff = size_t(p2.z);
    const uint tile0 = tileIdx * 32u;
    if (tile0 >= rows) return;
    const uint R = min(32u, rows - tile0);
    const uint pos0 = p0.x;
    const uint kvHeads = p0.y & 0xFFFFu;
    const uint rawIdxH = p0.y >> 16u;
    const uint idxHeads = (rawIdxH != 0u) ? rawIdxH : kvHeads;
    const uint headDim = p0.z, blockSize = p0.w;
    const uint prefixBlks = p1.x, localBlks = p1.y, remoteBlks = p1.z, tileListStride = p1.w;
    const uint rKeep = min(remoteBlks, 32u);
    const uint kDim = min(headDim, 128u);
    const float idxScale = rsqrt(float(headDim));

    threadgroup union {
        struct {
            half sK[32][136];
            float sHalfMax[2][32];
        } score;
        struct {
            int sRowBlks[32 * 32];
            uint maskWinRaw[256];
        } emit;
    } stage;
    threadgroup atomic_uint* maskWin = (threadgroup atomic_uint*)stage.emit.maskWinRaw;
    threadgroup uchar sIsDense[32];
    threadgroup uint sCurBlk[32];
    threadgroup uint sLocalStart[32];
    threadgroup uint sSgCounts[4];
    threadgroup uint sSgBases[4];
    threadgroup uint sNextOutCount;

    const uint sg = tid >> 5u, lane = tid & 31u;
    bool qDenseSelf = false;
    uint qCurBlkSelf = 0u, qLocalStartSelf = 0u;
    if (tid < R) {
        const uint qPos = pos0 + tile0 + tid;
        qCurBlkSelf = qPos / blockSize;
        qLocalStartSelf = (qCurBlkSelf + 1u > localBlks) ? (qCurBlkSelf + 1u - localBlks) : 0u;
        qDenseSelf = (qCurBlkSelf < prefixBlks + localBlks + remoteBlks) || (qLocalStartSelf <= prefixBlks + remoteBlks);
        sIsDense[tid] = qDenseSelf ? 1 : 0;
        sCurBlk[tid] = qCurBlkSelf;
        sLocalStart[tid] = qLocalStartSelf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint maxCurBlk = sCurBlk[R - 1u];
    const uint maxLocalStart = sLocalStart[R - 1u];
    const bool anySparse = (sIsDense[R - 1u] == 0);

    float topScores[32];
    int   topIds[32];
    if (tid < R) {
        for (uint r = 0u; r < rKeep; ++r) { topScores[r] = -1e30f; topIds[r] = -1; }
    }
    uint worstSlot = 0u;
    float worstScore = -1e30f;

    if (anySparse && maxLocalStart > prefixBlks && rKeep > 0u) {
        const uint kPadded32 = min(128u, (kDim + 31u) & ~31u);
        const short nq16 = short((kDim + 15u) >> 4u);
        const short nk32 = short(kPadded32 >> 5u);
        const uint sgRow = (sg >> 1u) * 16u;
        const uint sgCol = (sg & 1u) * 16u;
        const short validRows = short(clamp(int(R) - int(sgRow), 0, 16));
        const uint idxH = (idxHeads <= kvHeads) ? ((kvh * idxHeads) / kvHeads) : (kvh * (idxHeads / kvHeads));
        const device half* qBase = idxQ + ((size_t)(tile0 + sgRow) * idxHeads + idxH) * headDim;
        NAXTile<half, 1, 1> Qf[8];
        STEEL_PRAGMA_UNROLL
        for (short id = 0; id < 8; ++id) {
            if (id < nq16 && validRows > 0) {
                const short validCols = short(clamp(int(kDim) - int(id) * 16, 0, 16));
                if (validRows == 16 && validCols == 16) {
                    Qf[id].load(qBase + int(id) * 16, int(idxHeads * headDim));
                } else {
                    Qf[id].load_safe(qBase + int(id) * 16, int(idxHeads * headDim), short2(validCols, validRows));
                }
            } else {
                Qf[id].clear();
            }
        }

        const short2 sc = BaseNAXFrag::get_coord();
        const bool fast128 = (headDim == 128u);
        const uint kFillCols = max(32u, kPadded32);
        for (uint b = prefixBlks; b < maxLocalStart; ++b) {
            const uint tStart = b * blockSize;
            float bScore = -1e30f;
            for (uint off = 0u; off < blockSize; off += 32u) {
                const uint subLen = min(32u, blockSize - off);
                if (polarRmsByteOff != 0ul && fast128) {
                    const uint kr = tid >> 2u;
                    const uint q4Idx = tid & 3u;
                    const uint d32 = q4Idx << 5u;
                    threadgroup half* dst = &stage.score.sK[kr][d32];
                    if (kr < subLen) {
                        const size_t tok = (size_t)(tStart + off + kr);
                        const half rms = ((const device half*)((const device uchar*)idxKCache + polarRmsByteOff))[tok];
                        const uint4 p4 = *((const device uint4*)((const device uchar*)idxKCache + tok * 64ul) + q4Idx);
                        qw_mzf_unpack_lm4_8(p4.x, rms, dst +  0u);
                        qw_mzf_unpack_lm4_8(p4.y, rms, dst +  8u);
                        qw_mzf_unpack_lm4_8(p4.z, rms, dst + 16u);
                        qw_mzf_unpack_lm4_8(p4.w, rms, dst + 24u);
                    } else {
                        for (uint z = 0u; z < 8u; ++z) *((threadgroup half4*)dst + z) = half4(0.0h);
                    }
                } else if (fast128 && subLen == 32u) {
                    const uint kr = tid >> 2u;
                    const uint d32 = (tid & 3u) << 5u;
                    const device uint4* src = (const device uint4*)(idxKCache + (size_t)(tStart + off + kr) * 128u + d32);
                    threadgroup uint4* dst = (threadgroup uint4*)(&stage.score.sK[kr][d32]);
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                    dst[3] = src[3];
                } else {
                    for (uint e = tid; e < 32u * kFillCols; e += 128u) {
                        const uint kr = e / kFillCols;
                        const uint k = e % kFillCols;
                        stage.score.sK[kr][k] = (kr < subLen && k < kDim)
                            ? idxKCache[(size_t)(tStart + off + kr) * headDim + k]
                            : half(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                NAXTile<float, 1, 1> Stile;
                Stile.clear();
                STEEL_PRAGMA_UNROLL
                for (short ik32 = 0; ik32 < 4; ++ik32) {
                    if (ik32 < nk32) {
                        const short id0 = ik32 * 2;
                        const short id1 = id0 + 1;
                        NAXTile<half, 1, 1> Kt0, Kt1;
                        Kt0.template load<half, 136, 1>(&stage.score.sK[sgCol][id0 * 16]);
                        Kt1.template load<half, 136, 1>(&stage.score.sK[sgCol][id1 * 16]);
                        BaseNAXFrag::mma_k32(Stile.frag_at(0, 0),
                                             Qf[id0].frag_at(0, 0), Qf[id1].frag_at(0, 0),
                                             metal::false_type{},
                                             Kt0.frag_at(0, 0), Kt1.frag_at(0, 0),
                                             metal::true_type{});
                    }
                }

                thread auto& fg = Stile.frag_at(0, 0);
                float rowMax[2];
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < 2; ++i) {
                    float m0 = -1e30f;
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < 4; ++j) {
                        const uint col = sgCol + uint(sc.x) + uint(j);
                        if (col < subLen) m0 = max(m0, fg[i * 4 + j] * idxScale);
                    }
                    m0 = max(m0, simd_shuffle_xor(m0, ushort(1)));
                    m0 = max(m0, simd_shuffle_xor(m0, ushort(8)));
                    rowMax[i] = m0;
                }
                if (sc.x == 0) {
                    stage.score.sHalfMax[sg & 1u][sgRow + uint(sc.y)] = rowMax[0];
                    stage.score.sHalfMax[sg & 1u][sgRow + uint(sc.y) + 8u] = rowMax[1];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid < R) {
                    const float subMax = max(stage.score.sHalfMax[0][tid], stage.score.sHalfMax[1][tid]);
                    bScore = (off == 0u) ? subMax : max(bScore, subMax);
                    if (off + 32u >= blockSize && !qDenseSelf && b >= prefixBlks && b < qLocalStartSelf) {
                        if (topIds[worstSlot] < 0 || bScore > worstScore) {
                            topScores[worstSlot] = bScore;
                            topIds[worstSlot] = int(b);
                            uint ws = 0u;
                            for (uint i = 1u; i < rKeep; ++i) {
                                if (topIds[ws] >= 0 && (topIds[i] < 0 || topScores[i] < topScores[ws]
                                        || (topScores[i] == topScores[ws] && topIds[i] > topIds[ws]))) {
                                    ws = i;
                                }
                            }
                            worstSlot = ws;
                            worstScore = topScores[ws];
                        }
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < R) {
        for (uint r = 0u; r < rKeep; ++r) {
            stage.emit.sRowBlks[r * 32u + tid] = qDenseSelf ? -1 : topIds[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t slotBase = ((size_t)tileIdx * kvHeads + kvh) * tileListStride;
    uint outCount = 0u;
    for (uint winBase = 0u; winBase <= maxCurBlk; winBase += 256u) {
        const uint winLen = min(256u, maxCurBlk + 1u - winBase);
        for (uint k = 0u; k < 2u; ++k) {
            const uint idx = tid + k * 128u;
            uint detMask = 0u;
            if (idx < winLen) {
                const uint b = winBase + idx;
                for (uint q = 0u; q < R; ++q) {
                    const bool hit = (sIsDense[q] != 0)
                        ? (b <= sCurBlk[q] && b < listStride)
                        : (b < min(prefixBlks, sLocalStart[q]) || (b >= sLocalStart[q] && b <= sCurBlk[q]));
                    if (hit) detMask |= (1u << q);
                }
            }
            atomic_store_explicit(&maskWin[idx], detMask, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (anySparse && rKeep > 0u) {
            const uint totalRemoteSlots = R * rKeep;
            for (uint e = tid; e < totalRemoteSlots; e += 128u) {
                const uint q = e / rKeep;
                const uint j = e % rKeep;
                if (sIsDense[q] == 0) {
                    const int rb = stage.emit.sRowBlks[j * 32u + q];
                    if (rb >= int(winBase) && rb < int(winBase + winLen)) {
                        atomic_fetch_or_explicit(&maskWin[uint(rb) - winBase], 1u << q, memory_order_relaxed);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint idx0 = 2u * tid;
        const uint idx1 = idx0 + 1u;
        const uint m0 = (idx0 < winLen) ? atomic_load_explicit(&maskWin[idx0], memory_order_relaxed) : 0u;
        const uint m1 = (idx1 < winLen) ? atomic_load_explicit(&maskWin[idx1], memory_order_relaxed) : 0u;
        const uint c0 = (m0 != 0u) ? 1u : 0u;
        const uint c1 = (m1 != 0u) ? 1u : 0u;
        const uint c = c0 + c1;
        const uint sgPrefix = simd_prefix_exclusive_sum(c);
        const uint sgSum = simd_sum(c);
        if (lane == 0u) sSgCounts[sg] = sgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint run = outCount;
            for (uint s = 0u; s < 4u; ++s) {
                sSgBases[s] = run;
                run += sSgCounts[s];
            }
            sNextOutCount = run;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint localOut = sSgBases[sg] + sgPrefix;
        if (c0 != 0u && localOut < tileListStride) {
            tileBlockList[slotBase + localOut] = int(winBase + idx0);
            tileBlockMask[slotBase + localOut] = m0;
            localOut += 1u;
        }
        if (c1 != 0u && localOut < tileListStride) {
            tileBlockList[slotBase + localOut] = int(winBase + idx1);
            tileBlockMask[slotBase + localOut] = m1;
        }
        outCount = min(sNextOutCount, tileListStride);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) tileBlockCount[(size_t)tileIdx * kvHeads + kvh] = outCount;
}
#endif // !defined(QW_DISABLE_NAX)
