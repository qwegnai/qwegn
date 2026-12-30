// qwattn_hca.metal — Hybrid Compressed Attention (HCA) GPU kernels:
// fused input norms + SWA ring + compressor staging, 128:1 channel-wise softmax
// compression (+ optional Weight-SVD LSA key/query prep), Q norm/YaRN RoPE, and
// joint MQA 512D MMA attention (unsplit prefill + Split-K decode + combine).

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "../include/qw_weight_basis.metalh"
#include "../include/qw_mla_mzf.metalh"
#include "../include/qw_fastmath_safe.metalh"
using namespace metal;

struct HCAInPrepParams {
    uint T;
    uint pos0;
    uint qLoraRank;
    uint headDim;
    uint nopeDim;
    uint ropeDim;
    uint compressRatio;
    uint ringMask;
    float rmsEps;
    float mscale;
};

struct HCACompressParams {
    uint startBlock;
    uint numBlocks;
    uint compressRatio;
    uint headDim;
    uint nopeDim;
    uint ropeDim;
    uint ringMask;
    uint indexDim;
    float rmsEps;
    float mscale;
    uint hasLSA;
    uint polarRmsByteOff;
};

struct HCAQPrepParams {
    uint T;
    uint pos0;
    uint qHeads;
    uint headDim;
    uint nopeDim;
    uint ropeDim;
    uint qUpStride;
    uint indexDim;
    float rmsEps;
    float mscale;
};

struct HCAAttnParams {
    uint T;
    uint pos0;
    uint qHeads;
    uint headDim;
    uint qUpStride;
    uint compressRatio;
    uint slidingWindow;
    uint ringMask;
    uint compBudget;
    uint listStride;
    uint useBlockList;
    uint hasSink;
};

static inline uint qw_hca_row(uint l) { return ((l >> 4) & 1u) * 4u + ((l >> 2) & 1u) * 2u + ((l >> 1) & 1u); }
static inline uint qw_hca_col(uint l) { return ((l >> 3) & 1u) * 4u + (l & 1u) * 2u; }

static inline size_t qw_hca_comp_row_bytes(uint hd, uint kvMode) {
    if (kvMode == 1u) return (size_t)hd + (size_t)(hd >> 5u) * 2u;
    if (kvMode == 2u) return (size_t)(hd >> 1u) + (size_t)(hd >> 5u) * 4u;
    return (size_t)hd * 2u;
}

static inline half4 qw_hca_load_comp4(device const char* compKV, uint cIdx, uint c4, uint hd, uint kvMode) {
    device const char* row = compKV + (size_t)cIdx * qw_hca_comp_row_bytes(hd, kvMode);
    if (kvMode == 1u) {
        const char4 q = *(device const char4*)(row + c4);
        const half sc = *(device const half*)(row + hd + (c4 >> 5u) * 2u);
        return half4(q) * sc;
    }
    if (kvMode == 2u) {
        const uchar2 b = *(device const uchar2*)(row + (c4 >> 1u));
        const half2 sb = *(device const half2*)(row + (hd >> 1u) + (c4 >> 5u) * 4u);
        const half4 q = half4(half(b.x & 0x0Fu), half(b.x >> 4u), half(b.y & 0x0Fu), half(b.y >> 4u));
        return fma(q, half4(sb.x), half4(sb.y));
    }
    return *(device const half4*)(row + c4 * 2u);
}

static inline __attribute__((always_inline)) void qw_hca_mma_pv_row8(
    thread simdgroup_float8x8 (&oacc)[8],
    simdgroup_half8x8 pf0, simdgroup_half8x8 pf1,
    threadgroup half* ks, uint ksStride, uint sg, uint sgCols, uint bTiles, float corr
) {
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < 8u; ++b) {
        if (b < bTiles) {
            const uint col = sg * sgCols + b * 8u;
            simdgroup_half8x8 kf0, kf1;
            simdgroup_load(kf0, ks + col, ksStride);
            simdgroup_load(kf1, ks + 8u * ksStride + col, ksStride);
            auto e = oacc[b].thread_elements();
            e[0] *= corr; e[1] *= corr;
            oacc[b].thread_elements() = e;
            simdgroup_multiply_accumulate(oacc[b], pf0, kf0, oacc[b]);
            simdgroup_multiply_accumulate(oacc[b], pf1, kf1, oacc[b]);
        }
    }
}

static inline __attribute__((always_inline)) void qw_hca_mma_store_row8(
    thread simdgroup_float8x8 (&oacc)[8],
    device half* dst, uint sg, uint sgCols, uint cl, uint bTiles, float inv
) {
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < 8u; ++b) {
        if (b < bTiles) {
            auto e = oacc[b].thread_elements();
            const uint col = sg * sgCols + b * 8u + cl;
            *(device half2*)(dst + col) = half2(half(e[0] * inv), half(e[1] * inv));
        }
    }
}

// 1. Fused q_layernorm (+ H_32) + kv_layernorm (+ GPT-J YaRN RoPE -> swaKV) + compressor staging.
// Grid: (T, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwg_hca_in_prep(
    device const half*     fusedIn       [[buffer(0)]],
    device const half*     qNormW        [[buffer(1)]],
    device const half*     kvNormW       [[buffer(2)]],
    device const float*    ape           [[buffer(3)]],
    device const float*    invFreq       [[buffer(4)]],
    device half*           qrOut         [[buffer(5)]],
    device half*           swaKV         [[buffer(6)]],
    device float*          compKvPend    [[buffer(7)]],
    device float*          compScorePend [[buffer(8)]],
    constant HCAInPrepParams& p          [[buffer(9)]],
    uint                   t             [[threadgroup_position_in_grid]],
    uint                   tid           [[thread_index_in_threadgroup]],
    uint                   sg            [[simdgroup_index_in_threadgroup]],
    uint                   lane          [[thread_index_in_simdgroup]]
) {
    if (t >= p.T) return;
    threadgroup float sgScratch[8];
    threadgroup float shKV[512];

    const uint pos = p.pos0 + t;
    const uint ratio = p.compressRatio & 0xFFFFu;
    const bool skipCompWrite = (p.compressRatio & 0x10000u) != 0u || (ratio == 0u);
    const bool skipAPE = (p.compressRatio & 0x20000u) != 0u;
    const uint inStride = p.qLoraRank + (skipCompWrite ? p.headDim : (ratio == 1u ? 2u * p.headDim : 3u * p.headDim));
    device const half* rowIn = fusedIn + (size_t)t * inStride;

    float sqQ = 0.0f;
    for (uint i = tid; i < p.qLoraRank; i += 256u) {
        const float v = float(rowIn[i]);
        sqQ = fma(v, v, sqQ);
    }
    sqQ = simd_sum(sqQ);
    if (lane == 0u) sgScratch[sg] = sqQ;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = (lane < 8u) ? sgScratch[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0u) sgScratch[0] = rsqrt(s / float(p.qLoraRank) + p.rmsEps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invRmsQ = sgScratch[0];

    device half* dstQr = qrOut + (size_t)t * p.qLoraRank;
    for (uint base = sg * 32u; base < p.qLoraRank; base += 256u) {
        const uint idx = base + lane;
        const float v = float(rowIn[idx]) * invRmsQ * float(qNormW[idx]);
        dstQr[idx] = half(qwg_fwht32_lane_f32(v, lane));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half* kvRaw = rowIn + p.qLoraRank;
    float sqKV = 0.0f;
    for (uint i = tid; i < p.headDim; i += 256u) {
        const float v = float(kvRaw[i]);
        sqKV = fma(v, v, sqKV);
    }
    sqKV = simd_sum(sqKV);
    if (lane == 0u) sgScratch[sg] = sqKV;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = (lane < 8u) ? sgScratch[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0u) sgScratch[0] = rsqrt(s / float(p.headDim) + p.rmsEps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invRmsKV = sgScratch[0];

    for (uint i = tid; i < p.headDim; i += 256u) {
        shKV[i] = float(kvRaw[i]) * invRmsKV * float(kvNormW[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint halfRope = p.ropeDim >> 1u;
    if (tid < halfRope) {
        const uint base = p.nopeDim + 2u * tid;
        const float even = shKV[base], odd = shKV[base + 1u];
        const float ang = float(pos) * invFreq[tid];
        const float c = cos(ang) * p.mscale, s = sin(ang) * p.mscale;
        shKV[base] = even * c - odd * s;
        shKV[base + 1u] = odd * c + even * s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ringSlot = pos & p.ringMask;
    device half* dstSwa = swaKV + (size_t)ringSlot * p.headDim;
    if (skipCompWrite) {
        for (uint i = tid; i < p.headDim; i += 256u) dstSwa[i] = half(shKV[i]);
        return;
    }
    device float* dstCKv = compKvPend + (size_t)ringSlot * p.headDim;
    device float* dstCSc = compScorePend + (size_t)ringSlot * p.headDim;
    device const half* cKvIn = kvRaw + p.headDim;
    device const half* cScIn = cKvIn + p.headDim;
    device const float* apeRow = ape + (size_t)(pos % ratio) * p.headDim;

    for (uint i = tid; i < p.headDim; i += 256u) {
        dstSwa[i] = half(shKV[i]);
        dstCKv[i] = float(cKvIn[i]);
        if (ratio > 1u) {
            dstCSc[i] = skipAPE ? float(cScIn[i]) : (float(cScIn[i]) + apeRow[i]);
        }
    }
}

// 2. Compressed KV pooling (ratio >= 1) + RMSNorm + optional LSA / learned indexer K + YaRN RoPE + f16/q8/q4 store.
// Grid: (numBlocks, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwg_hca_compress_blocks(
    device const float*       compKvPend    [[buffer(0)]],
    device const float*       compScorePend [[buffer(1)]],
    device const half*        compNormW     [[buffer(2)]],
    device const float*       invFreq       [[buffer(3)]],
    device const half*        wkIdx         [[buffer(4)]],
    device char*              compKV        [[buffer(5)]],
    device half*              pooledKeys    [[buffer(6)]],
    constant HCACompressParams& p           [[buffer(7)]],
    device const half*        indexKNormW   [[buffer(8)]],
    uint                      tg            [[threadgroup_position_in_grid]],
    uint                      tid           [[thread_index_in_threadgroup]],
    uint                      sg            [[simdgroup_index_in_threadgroup]],
    uint                      lane          [[thread_index_in_simdgroup]]
) {
    if (tg >= p.numBlocks) return;
    threadgroup float sgScratch[8];
    threadgroup float shC[512];
    threadgroup float shLsa[128];

    const uint lsaMode = p.hasLSA & 0xFFu;
    const uint kvMode = (p.hasLSA >> 8u) & 3u;
    const uint m = p.startBlock + tg;
    const uint basePos = m * p.compressRatio;
    float sq = 0.0f;

    if (p.compressRatio == 1u) {
        const uint slot = basePos & p.ringMask;
        device const float* srcRow = compKvPend + (size_t)slot * p.headDim;
        for (uint d = tid; d < p.headDim; d += 256u) {
            const float c = srcRow[d];
            shC[d] = c;
            sq = fma(c, c, sq);
        }
    } else {
        for (uint d = tid; d < p.headDim; d += 256u) {
            float mx = -1e30f;
            for (uint r = 0u; r < p.compressRatio; ++r) {
                const uint slot = (basePos + r) & p.ringMask;
                mx = max(mx, compScorePend[(size_t)slot * p.headDim + d]);
            }
            float sumE = 0.0f, sumKV = 0.0f;
            for (uint r = 0u; r < p.compressRatio; ++r) {
                const uint slot = (basePos + r) & p.ringMask;
                const float e = exp(compScorePend[(size_t)slot * p.headDim + d] - mx);
                sumE += e;
                sumKV = fma(e, compKvPend[(size_t)slot * p.headDim + d], sumKV);
            }
            const float c = (sumE > 0.0f) ? (sumKV / sumE) : 0.0f;
            shC[d] = c;
            sq = fma(c, c, sq);
        }
    }
    sq = simd_sum(sq);
    if (lane == 0u) sgScratch[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = (lane < 8u) ? sgScratch[lane] : 0.0f;
        s = simd_sum(s);
        if (lane == 0u) sgScratch[0] = rsqrt(s / float(p.headDim) + p.rmsEps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invRms = sgScratch[0];

    for (uint d = tid; d < p.headDim; d += 256u) {
        shC[d] *= invRms * float(compNormW[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lsaMode == 1u && p.indexDim > 0u && p.indexDim <= 64u) {
        for (uint i = sg; i < p.indexDim; i += 8u) {
            device const half* wRow = wkIdx + (size_t)i * p.nopeDim;
            float acc = 0.0f;
            for (uint d = lane; d < p.nopeDim; d += 32u) {
                acc = fma(float(wRow[d]), shC[d], acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) shLsa[i] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float nsq = 0.0f;
            for (uint i = lane; i < p.indexDim; i += 32u) nsq = fma(shLsa[i], shLsa[i], nsq);
            nsq = simd_sum(nsq);
            const float invN = rsqrt(max(nsq, 1e-12f));
            for (uint i = lane; i < p.indexDim; i += 32u) {
                pooledKeys[(size_t)m * p.indexDim + i] = half(shLsa[i] * invN);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (lsaMode == 2u && p.indexDim > 0u && p.indexDim <= 128u) {
        for (uint i = sg; i < p.indexDim; i += 8u) {
            device const half* wRow = wkIdx + (size_t)i * p.headDim;
            float acc = 0.0f;
            for (uint d = lane; d < p.headDim; d += 32u) {
                acc = fma(float(wRow[d]), shC[d], acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) shLsa[i] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float nsq = 0.0f;
            for (uint i = lane; i < p.indexDim; i += 32u) nsq = fma(shLsa[i], shLsa[i], nsq);
            nsq = simd_sum(nsq);
            const float invN = rsqrt(nsq / float(p.indexDim) + p.rmsEps);
            for (uint i = lane; i < p.indexDim; i += 32u) {
                shLsa[i] *= invN * float(indexKNormW[i]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint kNope = p.indexDim - p.ropeDim;
            const uint kHalfRope = p.ropeDim >> 1u;
            if (lane < kHalfRope) {
                const uint base = kNope + 2u * lane;
                const float even = shLsa[base], odd = shLsa[base + 1u];
                const float ang = float(basePos) * invFreq[lane];
                const float c = cos(ang) * p.mscale, s = sin(ang) * p.mscale;
                shLsa[base] = even * c - odd * s;
                shLsa[base + 1u] = odd * c + even * s;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (p.polarRmsByteOff > 0u && p.indexDim == 128u) {
                const uint c4 = lane * 4u;
                float4 v = float4(shLsa[c4], shLsa[c4 + 1u], shLsa[c4 + 2u], shLsa[c4 + 3u]);
                v = qw_mzf_fwht128_ortho(v, lane);
                const float sqp = simd_sum(dot(v, v));
                const float cleanSq = qw_is_finite_bits(sqp) ? max(0.0f, sqp) : 0.0f;
                const half rmsH = half(max(sqrt(cleanSq * 0.0078125f), 6.103515625e-5f));
                const float invRmsP = 1.0f / float(rmsH);
                const uint q0 = qw_mla_mzf_quant_lm4(qw_is_finite_bits(v.x) ? (v.x * invRmsP) : 0.0f);
                const uint q1 = qw_mla_mzf_quant_lm4(qw_is_finite_bits(v.y) ? (v.y * invRmsP) : 0.0f);
                const uint q2 = qw_mla_mzf_quant_lm4(qw_is_finite_bits(v.z) ? (v.z * invRmsP) : 0.0f);
                const uint q3 = qw_mla_mzf_quant_lm4(qw_is_finite_bits(v.w) ? (v.w * invRmsP) : 0.0f);
                device uchar* nibBase = (device uchar*)pooledKeys;
                *((device ushort*)(nibBase + (size_t)m * 64ul) + lane) = ushort((q0 | (q1 << 4u)) | ((q2 | (q3 << 4u)) << 8u));
                if (lane == 0u) *((device half*)(nibBase + (size_t)p.polarRmsByteOff) + m) = rmsH;
            } else {
                device half* dstIdxK = pooledKeys + (size_t)m * p.indexDim;
                for (uint i = lane; i < p.indexDim; i += 32u) dstIdxK[i] = half(shLsa[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint halfRope = p.ropeDim >> 1u;
    if (tid < halfRope) {
        const uint base = p.nopeDim + 2u * tid;
        const float even = shC[base], odd = shC[base + 1u];
        const float ang = float(basePos) * invFreq[tid];
        const float c = cos(ang) * p.mscale, s = sin(ang) * p.mscale;
        shC[base] = even * c - odd * s;
        shC[base + 1u] = odd * c + even * s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device char* dstRow = compKV + (size_t)m * qw_hca_comp_row_bytes(p.headDim, kvMode);
    if (kvMode == 0u) {
        device half* dstC = (device half*)dstRow;
        for (uint d = tid; d < p.headDim; d += 256u) dstC[d] = half(shC[d]);
    } else if (kvMode == 1u) {
        const uint nGroups = p.headDim >> 5u;
        device char* dstQ = dstRow;
        device half* dstS = (device half*)(dstRow + p.headDim);
        for (uint g = sg; g < nGroups; g += 8u) {
            const float v = shC[g * 32u + lane];
            const float amax = simd_max(abs(v));
            const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float invSc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            dstQ[g * 32u + lane] = char(clamp(rint(v * invSc), -127.0f, 127.0f));
            if (lane == 0u) dstS[g] = half(sc);
        }
    } else {
        const uint nGroups = p.headDim >> 5u;
        device uchar* dstQ = (device uchar*)dstRow;
        device half2* dstSB = (device half2*)(dstRow + (p.headDim >> 1u));
        for (uint g = sg; g < nGroups; g += 8u) {
            const float v = shC[g * 32u + lane];
            const float mn = simd_min(v), mx = simd_max(v);
            const float sc = (mx > mn) ? ((mx - mn) / 15.0f) : 0.0f;
            const float invSc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            const uint q = uint(clamp(rint((v - mn) * invSc), 0.0f, 15.0f));
            const uint qMate = simd_shuffle_xor(q, 1u);
            if ((lane & 1u) == 0u) dstQ[g * 16u + (lane >> 1u)] = uchar(q | (qMate << 4u));
            if (lane == 0u) dstSB[g] = half2(half(sc), half(mn));
        }
    }
}

// 3a. Per-head weightless Q RMSNorm + GPT-J YaRN RoPE in-place on qUpGate (warp-per-head half4).
// Grid: ((qHeads + 7) / 8, T, 1), Threadgroup: (256, 1, 1).
kernel void qwg_hca_q_prep(
    device half*           qUpGate [[buffer(0)]],
    device const float*    invFreq [[buffer(1)]],
    constant HCAQPrepParams& p     [[buffer(2)]],
    uint2                  tg      [[threadgroup_position_in_grid]],
    uint                   sg      [[simdgroup_index_in_threadgroup]],
    uint                   lane    [[thread_index_in_simdgroup]]
) {
    const uint h = tg.x * 8u + sg, t = tg.y;
    if (h >= p.qHeads || t >= p.T) return;

    device half* qh = qUpGate + (size_t)t * p.qUpStride + (size_t)h * p.headDim;
    const float posF = float(p.pos0 + t);
    const bool skipQNorm = (p.indexDim & 0x80000000u) != 0u;
    if (skipQNorm) {
        const uint halfRope = p.ropeDim >> 1u;
        for (uint i = lane; i < halfRope; i += 32u) {
            const uint base = p.nopeDim + 2u * i;
            const float even = float(qh[base]), odd = float(qh[base + 1u]);
            const float ang = posF * invFreq[i];
            const float c = cos(ang) * p.mscale, s = sin(ang) * p.mscale;
            qh[base] = half(even * c - odd * s);
            qh[base + 1u] = half(odd * c + even * s);
        }
        return;
    }
    if ((p.headDim & 3u) == 0u && (p.nopeDim & 3u) == 0u) {
        float sq = 0.0f;
        for (uint d = lane * 4u; d < p.headDim; d += 128u) {
            const float4 v = float4(*(device const half4*)(qh + d));
            sq += dot(v, v);
        }
        const float invRms = rsqrt(simd_sum(sq) / float(p.headDim) + p.rmsEps);
        for (uint d = lane * 4u; d < p.headDim; d += 128u) {
            float4 v = float4(*(device const half4*)(qh + d)) * invRms;
            if (d >= p.nopeDim) {
                const uint pA = (d - p.nopeDim) >> 1u;
                const float angA = posF * invFreq[pA];
                const float cA = cos(angA) * p.mscale, sA = sin(angA) * p.mscale;
                const float angB = posF * invFreq[pA + 1u];
                const float cB = cos(angB) * p.mscale, sB = sin(angB) * p.mscale;
                v = float4(v.x * cA - v.y * sA, v.y * cA + v.x * sA,
                           v.z * cB - v.w * sB, v.w * cB + v.z * sB);
            }
            *(device half4*)(qh + d) = half4(v);
        }
        return;
    }

    float sq = 0.0f;
    for (uint d = lane; d < p.headDim; d += 32u) {
        const float v = float(qh[d]);
        sq = fma(v, v, sq);
    }
    const float invRms = rsqrt(simd_sum(sq) / float(p.headDim) + p.rmsEps);
    for (uint d = lane; d < p.nopeDim; d += 32u) {
        qh[d] = half(float(qh[d]) * invRms);
    }
    const uint halfRope = p.ropeDim >> 1u;
    for (uint i = lane; i < halfRope; i += 32u) {
        const uint base = p.nopeDim + 2u * i;
        const float even = float(qh[base]) * invRms;
        const float odd = float(qh[base + 1u]) * invRms;
        const float ang = posF * invFreq[i];
        const float c = cos(ang) * p.mscale, s = sin(ang) * p.mscale;
        qh[base] = half(even * c - odd * s);
        qh[base + 1u] = half(odd * c + even * s);
    }
}

// 3b. Weight-SVD LSA query landmark projection across MQA NoPE heads (>262K tokens).
// Grid: (T, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwg_hca_lsa_q_prep(
    device const half*     qUpGate [[buffer(0)]],
    device const half*     wqIdx   [[buffer(1)]],
    device half*           qIdxOut [[buffer(2)]],
    constant HCAQPrepParams& p     [[buffer(3)]],
    uint                   t       [[threadgroup_position_in_grid]],
    uint                   tid     [[thread_index_in_threadgroup]],
    uint                   sg      [[simdgroup_index_in_threadgroup]],
    uint                   lane    [[thread_index_in_simdgroup]]
) {
    if (t >= p.T) return;
    threadgroup float shQBar[512];
    threadgroup float shLsa[64];

    device const half* qRow = qUpGate + (size_t)t * p.qUpStride;
    const float invH = 1.0f / float(p.qHeads);
    for (uint d = tid; d < p.nopeDim; d += 256u) {
        float sum = 0.0f;
        for (uint h = 0u; h < p.qHeads; ++h) sum += float(qRow[(size_t)h * p.headDim + d]);
        shQBar[d] = sum * invH;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = sg; i < p.indexDim; i += 8u) {
        device const half* wRow = wqIdx + (size_t)i * p.nopeDim;
        float acc = 0.0f;
        for (uint d = lane; d < p.nopeDim; d += 32u) acc = fma(float(wRow[d]), shQBar[d], acc);
        acc = simd_sum(acc);
        if (lane == 0u) shLsa[i] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float nsq = 0.0f;
        for (uint i = lane; i < p.indexDim; i += 32u) nsq = fma(shLsa[i], shLsa[i], nsq);
        nsq = simd_sum(nsq);
        const float invN = rsqrt(max(nsq, 1e-12f));
        for (uint i = lane; i < p.indexDim; i += 32u) {
            qIdxOut[(size_t)t * p.indexDim + i] = half(shLsa[i] * invN);
        }
    }
}

// 4. Joint MQA attention (headDim % 128 == 0, <= 512) over compressed summaries + SWA ring.
// Grid: (T, qHeads / 16, nSplit), Threadgroup: (256, 1, 1).
#define HCA_HG   16u
#define HCA_TK   16u
#define HCA_KS   520u

kernel void qwg_hca_attn_mma(
    device const half*     qUpGate    [[buffer(0)]],
    device const char*     compKV     [[buffer(1)]],
    device const half*     swaKV      [[buffer(2)]],
    device const int*      blockList  [[buffer(3)]],
    device const int*      blockCount [[buffer(4)]],
    device const float*    attnSink   [[buffer(5)]],
    device half*           outBuf     [[buffer(6)]],
    device float2*         partML     [[buffer(7)]],
    constant HCAAttnParams& p         [[buffer(8)]],
    uint3                  tg         [[threadgroup_position_in_grid]],
    uint3                  ntg        [[threadgroups_per_grid]],
    uint                   tid        [[thread_index_in_threadgroup]],
    uint                   sg         [[simdgroup_index_in_threadgroup]],
    uint                   lane       [[thread_index_in_simdgroup]]
) {
    const uint t = tg.x;
    const uint h0 = tg.y * HCA_HG;
    const uint z = tg.z;
    const uint nSplit = ntg.z;
    const uint hd = p.headDim;
    if (t >= p.T || h0 >= p.qHeads || hd == 0u || hd > 512u || (hd & 127u) != 0u) return;

    threadgroup half  ks[HCA_TK * HCA_KS];
    threadgroup union {
        float s[2u * HCA_HG * HCA_TK];
        half  p[HCA_HG * HCA_TK];
    } spBuf;
    threadgroup float corrH[HCA_HG];
    threadgroup float mH[HCA_HG];
    threadgroup float lH[HCA_HG];

    const uint pos = p.pos0 + t;
    const uint totalComp = (p.compressRatio > 0u) ? ((pos + 1u) / p.compressRatio) : 0u;
    const bool sparseComp = (p.useBlockList != 0u) && ((p.useBlockList > 1u) || (totalComp > p.compBudget));
    const uint nCompSlots = (p.compressRatio == 0u) ? 0u : (sparseComp ? uint(max(0, blockCount[t])) : totalComp);
    const uint swaStart = (pos + 1u > p.slidingWindow) ? (pos + 1u - p.slidingWindow) : 0u;
    const uint nSwaSlots = (pos + 1u) - swaStart;
    const uint slots = nCompSlots + nSwaSlots;
    const float scale = rsqrt(float(hd));
    const bool hasSink = (p.hasSink & 1u) != 0u;
    const uint kvMode = (p.hasSink >> 8u) & 3u;

    uint sBegin = 0u, sEnd = slots;
    if (nSplit > 1u) {
        const uint chunk = (((slots + nSplit - 1u) / nSplit) + HCA_TK - 1u) & ~(HCA_TK - 1u);
        sBegin = min(slots, z * chunk);
        sEnd = min(slots, sBegin + chunk);
    }

    if (tid < HCA_HG) {
        if (nSplit == 1u && hasSink) {
            const float sk = attnSink[h0 + tid];
            mH[tid] = (sk > -1e29f) ? sk : -1e30f;
            lH[tid] = (sk > -1e29f) ? 1.0f : 0.0f;
        } else {
            mH[tid] = -1e30f;
            lH[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rl = qw_hca_row(lane), cl = qw_hca_col(lane);
    const uint sHb = sg & 1u, sTb = (sg >> 1u) & 1u, kHalf = sg >> 2u;
    const uint sgCols = hd >> 3u;
    const uint bTiles = sgCols >> 3u;
    const uint vecCols = hd >> 2u;
    const uint dHalf = hd >> 4u;
    device const half* qBase = qUpGate + (size_t)t * p.qUpStride + (size_t)(h0 + sHb * 8u) * hd;
    device const int* rowList = blockList + (size_t)t * p.listStride;

    simdgroup_float8x8 oacc0[8], oacc1[8];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < 8u; ++b) {
        oacc0[b] = simdgroup_float8x8(0.0f);
        oacc1[b] = simdgroup_float8x8(0.0f);
    }

    for (uint s0 = sBegin; s0 < sEnd; s0 += HCA_TK) {
        for (uint i = tid; i < HCA_TK * vecCols; i += 256u) {
            const uint r = i / vecCols;
            const uint c4 = (i - r * vecCols) * 4u;
            const uint slot = s0 + r;
            half4 v = half4(0.0h);
            if (slot < sEnd) {
                if (slot < nCompSlots) {
                    const int rawC = sparseComp ? rowList[slot] : int(slot);
                    if (rawC >= 0) {
                        v = qw_hca_load_comp4(compKV, uint(rawC), c4, hd, kvMode);
                    }
                } else {
                    const uint swaPos = swaStart + (slot - nCompSlots);
                    v = *(device const half4*)(swaKV + (size_t)(swaPos & p.ringMask) * hd + c4);
                }
            }
            *(threadgroup half4*)(ks + r * HCA_KS + c4) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            simdgroup_float8x8 sacc = simdgroup_float8x8(0.0f);
            for (uint d = kHalf * dHalf; d < kHalf * dHalf + dHalf; ++d) {
                simdgroup_half8x8 qf, kf;
                simdgroup_load(qf, qBase + d * 8u, hd);
                simdgroup_load(kf, ks + sTb * 8u * HCA_KS + d * 8u, HCA_KS, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sacc, qf, kf, sacc);
            }
            auto e = sacc.thread_elements();
            const uint hr = sHb * 8u + rl;
            #pragma unroll
            for (uint i = 0u; i < 2u; ++i) {
                const uint col = sTb * 8u + cl + i;
                spBuf.s[(kHalf * HCA_HG + hr) * HCA_TK + col] = e[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half paH = half(0.0h), pbH = half(0.0h);
        uint hr = 0u, c0 = 0u;
        if (tid < 128u) {
            hr = tid >> 3u; c0 = (tid & 7u) * 2u;
            const uint slotA = s0 + c0;
            const uint slotB = s0 + c0 + 1u;
            const bool okA = (slotA < sEnd) && (!sparseComp || slotA >= nCompSlots || rowList[slotA] >= 0);
            const bool okB = (slotB < sEnd) && (!sparseComp || slotB >= nCompSlots || rowList[slotB] >= 0);
            const float a = okA
                ? (spBuf.s[hr * HCA_TK + c0] + spBuf.s[(HCA_HG + hr) * HCA_TK + c0]) * scale : -1e30f;
            const float b = okB
                ? (spBuf.s[hr * HCA_TK + c0 + 1u] + spBuf.s[(HCA_HG + hr) * HCA_TK + c0 + 1u]) * scale : -1e30f;
            float mx = max(a, b);
            mx = max(mx, simd_shuffle_xor(mx, 1u));
            mx = max(mx, simd_shuffle_xor(mx, 2u));
            mx = max(mx, simd_shuffle_xor(mx, 4u));
            const float mOld = mH[hr];
            const float mNew = max(mOld, mx);
            const float pa = (mNew <= -1e29f || a <= -1e29f) ? 0.0f : exp(a - mNew);
            const float pb = (mNew <= -1e29f || b <= -1e29f) ? 0.0f : exp(b - mNew);
            paH = half(pa);
            pbH = half(pb);
            float sm = pa + pb;
            sm += simd_shuffle_xor(sm, 1u);
            sm += simd_shuffle_xor(sm, 2u);
            sm += simd_shuffle_xor(sm, 4u);
            const float corr = (mOld <= -1e29f) ? 0.0f : exp(mOld - mNew);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if ((tid & 7u) == 0u) {
                corrH[hr] = corr;
                mH[hr] = mNew;
                lH[hr] = lH[hr] * corr + sm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            spBuf.p[hr * HCA_TK + c0] = paH;
            spBuf.p[hr * HCA_TK + c0 + 1u] = pbH;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const float c0 = corrH[rl], c1 = corrH[8u + rl];
            simdgroup_half8x8 pf00, pf01, pf10, pf11;
            simdgroup_load(pf00, spBuf.p, HCA_TK);
            simdgroup_load(pf01, spBuf.p + 8u, HCA_TK);
            simdgroup_load(pf10, spBuf.p + 8u * HCA_TK, HCA_TK);
            simdgroup_load(pf11, spBuf.p + 8u * HCA_TK + 8u, HCA_TK);
            qw_hca_mma_pv_row8(oacc0, pf00, pf01, ks, HCA_KS, sg, sgCols, bTiles, c0);
            qw_hca_mma_pv_row8(oacc1, pf10, pf11, ks, HCA_KS, sg, sgCols, bTiles, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    {
        const uint h0r = h0 + rl;
        const float l0 = lH[rl];
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const size_t rowIdx0 = (nSplit > 1u) ? (((size_t)t * nSplit + z) * p.qHeads + h0r)
                                             : ((size_t)t * p.qHeads + h0r);
        if (nSplit > 1u && sg == 0u && cl == 0u) partML[rowIdx0] = float2(mH[rl], l0);
        device half* dst0 = outBuf + rowIdx0 * hd;
        qw_hca_mma_store_row8(oacc0, dst0, sg, sgCols, cl, bTiles, inv0);
        const uint h1r = h0 + 8u + rl;
        const float l1 = lH[8u + rl];
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const size_t rowIdx1 = (nSplit > 1u) ? (((size_t)t * nSplit + z) * p.qHeads + h1r)
                                             : ((size_t)t * p.qHeads + h1r);
        if (nSplit > 1u && sg == 0u && cl == 0u) partML[rowIdx1] = float2(mH[8u + rl], l1);
        device half* dst1 = outBuf + rowIdx1 * hd;
        qw_hca_mma_store_row8(oacc1, dst1, sg, sgCols, cl, bTiles, inv1);
    }
}

// 4b. Split-K combine for HCA MQA attention with per-head sink.
// Grid: (T * qHeads, 1, 1), Threadgroup: (128, 1, 1).
kernel void qwg_hca_attn_combine(
    device const half*     partO    [[buffer(0)]],
    device const float2*   partML   [[buffer(1)]],
    device const float*    attnSink [[buffer(2)]],
    device half*           attOut   [[buffer(3)]],
    constant HCAAttnParams& p       [[buffer(4)]],
    constant uint&         nSplit   [[buffer(5)]],
    uint                   tg       [[threadgroup_position_in_grid]],
    uint                   tid      [[thread_index_in_threadgroup]]
) {
    const uint t = tg / p.qHeads;
    const uint h = tg - t * p.qHeads;
    const uint hd = p.headDim;
    if (t >= p.T || tid * 4u >= hd) return;
    const size_t base = (size_t)t * nSplit * p.qHeads + h;
    float sink = -1e30f;
    bool validSink = false;
    if ((p.hasSink & 1u) != 0u) {
        const float sk = attnSink[h];
        if (sk > -1e29f) { sink = sk; validSink = true; }
    }
    float mMax = sink;
    for (uint z = 0u; z < nSplit; ++z) {
        const float2 ml = partML[base + (size_t)z * p.qHeads];
        if (ml.y > 0.0f) mMax = max(mMax, ml.x);
    }
    float4 acc = float4(0.0f);
    float wSum = (validSink && mMax > -1e29f) ? exp(sink - mMax) : 0.0f;
    for (uint z = 0u; z < nSplit; ++z) {
        const size_t row = base + (size_t)z * p.qHeads;
        const float2 ml = partML[row];
        if (ml.y <= 0.0f) continue;
        const float w = ml.y * exp(ml.x - mMax);
        wSum += w;
        acc += w * float4(*(device const half4*)(partO + row * hd + tid * 4u));
    }
    const float inv = (wSum > 0.0f) ? (1.0f / wSum) : 0.0f;
    *(device half4*)(attOut + ((size_t)t * p.qHeads + h) * hd + tid * 4u) = half4(acc * inv);
}
