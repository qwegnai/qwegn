// qwvision.metal — Basis-independent FP16 ViT kernels with FP32 accumulators.
// Supports LayerNorm, 4-tap pos_embed, 2D RoPE, O(N) tiled FlashAttention,
// GELU (tanh & erf), and tiled simdgroup GEMM across arbitrary geometries.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "qw_fastmath_safe.metalh"
using namespace metal;

#ifndef QW_FC_LOW_GPR_DEFINED
#define QW_FC_LOW_GPR_DEFINED
constant bool QW_FC_LOW_GPR [[function_constant(241)]];
constant bool QW_LOW_GPR = is_function_constant_defined(QW_FC_LOW_GPR) ? QW_FC_LOW_GPR : false;
#endif

// Biased LayerNorm: y = ((x - mu) / sqrt(var + eps)) * gamma + beta in FP32.
kernel void qwg_vis_layernorm_f16(
    device const half* x     [[buffer(0)]],
    device const half* gamma [[buffer(1)]],
    device const half* beta  [[buffer(2)]],
    device half*       out   [[buffer(3)]],
    constant uint&     rows  [[buffer(4)]],
    constant uint&     dim   [[buffer(5)]],
    constant float&    eps   [[buffer(6)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgi  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (tg >= rows || dim == 0u) return;
    constexpr uint kThreads = 128u;
    constexpr uint kSGs = kThreads / 32u;
    threadgroup float tgPartial[kSGs];
    device const half* xRow = x + (size_t)tg * dim;
    device half* outRow = out + (size_t)tg * dim;

    float localSum = 0.0f;
    for (uint j = tid; j < dim; j += kThreads) {
        localSum += float(xRow[j]);
    }
    localSum = simd_sum(localSum);
    if (lane == 0u) tgPartial[sgi] = localSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float totalSum = 0.0f;
    for (uint s = 0u; s < kSGs; ++s) totalSum += tgPartial[s];
    const float mean = totalSum / float(dim);

    float localVar = 0.0f;
    for (uint j = tid; j < dim; j += kThreads) {
        const float d = float(xRow[j]) - mean;
        localVar += d * d;
    }
    localVar = simd_sum(localVar);
    if (lane == 0u) tgPartial[sgi] = localVar;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float totalVar = 0.0f;
    for (uint s = 0u; s < kSGs; ++s) totalVar += tgPartial[s];
    const float denom = metal::sqrt(totalVar / float(dim) + eps);
    const bool valid = qw_is_finite_bits(mean) && qw_is_finite_bits(denom) && (denom > 0.0f);
    const float invStd = valid ? (1.0f / denom) : 0.0f;

    for (uint j = tid; j < dim; j += kThreads) {
        const float normVal = valid ? ((float(xRow[j]) - mean) * invStd) : 0.0f;
        const float res = normVal * float(gamma[j]) + float(beta[j]);
        outRow[j] = half(qw_is_finite_bits(res) ? res : float(beta[j]));
    }
}

// 4-tap bilinear positional embedding fold: s[p, :] += sum_c w[p,c] * posEmbed[idx[p,c], :].
kernel void qwg_vis_pos_embed_f16(
    device half*        s        [[buffer(0)]],
    device const half*  posEmbed [[buffer(1)]],
    device const int*   binsIdx  [[buffer(2)]],
    device const float* binsWgt  [[buffer(3)]],
    constant uint&      nPatch   [[buffer(4)]],
    constant uint&      dim      [[buffer(5)]],
    constant uint&      numPos   [[buffer(6)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]) {
    const uint col = tg.x * 256u + tid;
    const uint p = tg.y;
    if (p >= nPatch || col >= dim) return;
    float acc = float(s[(size_t)p * dim + col]);
    const size_t bBase = (size_t)p * 4u;
    for (uint c = 0u; c < 4u; ++c) {
        const int rawIdx = binsIdx[bBase + c];
        if (rawIdx >= 0 && uint(rawIdx) < numPos) {
            acc += binsWgt[bBase + c] * float(posEmbed[(size_t)uint(rawIdx) * dim + col]);
        }
    }
    s[(size_t)p * dim + col] = half(acc);
}

// Shared 2D vision RoPE on Q and K slices of [qHeads*headDim, kvHeads*headDim, kvHeads*headDim] qkv rows.
static inline void vis_rope_qkv_body(
    device half*        qkv,
    device const int*   posIds,
    device const float* invFreq,
    uint                nPatch,
    uint                heads,
    uint                kvHeads,
    uint                headDim,
    uint                invFreqCount,
    uint                rowOffset,
    uint                mode,
    uint                tg,
    uint                tid,
    uint                tptg
) {
    const uint p = tg;
    const uint halfDim = headDim >> 1u;
    if (p >= nPatch || halfDim == 0u || kvHeads == 0u) return;
    const float hPos = float(posIds[(size_t)p * 2u]);
    const float wPos = float(posIds[(size_t)p * 2u + 1u]);
    const uint qDim = heads * headDim;
    const uint qkvStride = (heads + 2u * kvHeads) * headDim;
    const size_t rowBase = (size_t)(p + rowOffset) * qkvStride;

    for (uint i = tid; i < halfDim; i += tptg) {
        float c = 1.0f;
        float s = 0.0f;
        if (i < invFreqCount) {
            const float angle = hPos * invFreq[i];
            c = metal::cos(angle);
            s = metal::sin(angle);
        } else if (i < 2u * invFreqCount) {
            const uint wIdx = (mode == 2u) ? i : (i - invFreqCount);
            const float angle = wPos * invFreq[wIdx];
            c = metal::cos(angle);
            s = metal::sin(angle);
        }
        const uint e0 = (mode >= 1u) ? (2u * i) : i;
        const uint e1 = (mode >= 1u) ? (2u * i + 1u) : (i + halfDim);
        for (uint h = 0u; h < heads; ++h) {
            const size_t qBase = rowBase + (size_t)h * headDim;
            const float q0 = float(qkv[qBase + e0]);
            const float q1 = float(qkv[qBase + e1]);
            qkv[qBase + e0] = half(q0 * c - q1 * s);
            qkv[qBase + e1] = half(q1 * c + q0 * s);
        }
        for (uint kh = 0u; kh < kvHeads; ++kh) {
            const size_t kBase = rowBase + qDim + (size_t)kh * headDim;
            const float k0 = float(qkv[kBase + e0]);
            const float k1 = float(qkv[kBase + e1]);
            qkv[kBase + e0] = half(k0 * c - k1 * s);
            qkv[kBase + e1] = half(k1 * c + k0 * s);
        }
    }
}

// 2D vision RoPE on Q and K slices of interleaved [nPatch, 3 * dim] qkv buffer.
kernel void qwg_vis_rope_qkv_f16(
    device half*        qkv          [[buffer(0)]],
    device const int*   posIds       [[buffer(1)]],
    device const float* invFreq      [[buffer(2)]],
    constant uint&      nPatch       [[buffer(3)]],
    constant uint&      heads        [[buffer(4)]],
    constant uint&      headDim      [[buffer(5)]],
    constant uint&      dim          [[buffer(6)]],
    constant uint&      invFreqCount [[buffer(7)]],
    uint tg  [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]]) {
    (void)dim;
    vis_rope_qkv_body(qkv, posIds, invFreq, nPatch, heads, heads, headDim,
                      invFreqCount, 0u, 0u, tg, tid, tptg);
}

// Generalized 2D vision RoPE (supports GQA kvHeads, leading CLS rowOffset, and half-split vs interleaved).
kernel void qwg_vis_rope_qkv_ex_f16(
    device half*        qkv          [[buffer(0)]],
    device const int*   posIds       [[buffer(1)]],
    device const float* invFreq      [[buffer(2)]],
    constant uint&      nPatch       [[buffer(3)]],
    constant uint&      heads        [[buffer(4)]],
    constant uint&      kvHeads      [[buffer(5)]],
    constant uint&      headDim      [[buffer(6)]],
    constant uint&      invFreqCount [[buffer(7)]],
    constant uint&      rowOffset    [[buffer(8)]],
    constant uint&      mode         [[buffer(9)]],
    uint tg  [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]]) {
    vis_rope_qkv_body(qkv, posIds, invFreq, nPatch, heads, kvHeads, headDim,
                      invFreqCount, rowOffset, mode, tg, tid, tptg);
}

// GELU tanh approximation (Law 4b: ViT MLP activation).
kernel void qwg_vis_gelu_tanh_f16(
    device half*   x     [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    const float v = float(x[gid]);
    const float z = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    float t;
    if (z > 15.0f) {
        t = 1.0f;
    } else if (z < -15.0f) {
        t = -1.0f;
    } else {
        t = precise::tanh(z);
    }
    x[gid] = half(0.5f * v * (1.0f + t));
}

// Exact ERF GELU via A&S 7.1.26 without negative-tail cancellation (Law 4b: Merger activation).
kernel void qwg_vis_gelu_erf_f16(
    device half*   x     [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    const float v = float(x[gid]);
    const float u = v * 0.7071067811865476f;
    const float au = metal::abs(u);
    const float t = 1.0f / (1.0f + 0.3275911f * au);
    const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f
                         + t * (-1.453152027f + t * 1.061405429f))));
    const float erfcAu = (au > 10.0f) ? 0.0f : (poly * metal::exp(-(au * au)));
    const float onePlusErf = (u >= 0.0f) ? (2.0f - erfcAu) : erfcAu;
    x[gid] = half(0.5f * v * onePlusErf);
}

// Stage 32x64 tile of src [stride] from global (rowStart, colStart) into dst [32, 64] with zero-pad.
#define kVisFlashLD 68u
#define kVisWorkLD 34u

union QWVisStageMem {
    half  kv[32u * kVisFlashLD];
    float work[32u * kVisWorkLD];
};

static inline void vis_stage_tile_32x64(
    device const half* src,
    uint rowStart, uint rowEnd,
    uint colStart, uint colEnd,
    uint stride,
    threadgroup half* dst,
    uint tid) {
    for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
        const uint r = idx >> 6u;
        const uint c = idx & 63u;
        const uint gr = rowStart + r;
        const uint gc = colStart + c;
        dst[r * kVisFlashLD + c] = (gr < rowEnd && gc < colEnd) ? src[(size_t)gr * stride + gc] : half(0.0h);
    }
}

static inline uint qw_vis_mma_row(uint l) {
    return ((l >> 4) & 1u) * 4u + ((l >> 2) & 1u) * 2u + ((l >> 1) & 1u);
}

static inline uint qw_vis_mma_col(uint l) {
    return ((l >> 3) & 1u) * 4u + (l & 1u) * 2u;
}

static inline __attribute__((always_inline)) void vis_qk_tile64(
    threadgroup const half* q_tg, threadgroup const half* k_tg,
    uint sgi, thread simdgroup_float8x8& s0, thread simdgroup_float8x8& s1,
    thread simdgroup_float8x8& s2, thread simdgroup_float8x8& s3
) {
    #pragma unroll
    for (uint kd = 0u; kd < 8u; ++kd) {
        simdgroup_half8x8 qf, kf;
        simdgroup_load(qf, q_tg + (sgi * 8u) * kVisFlashLD + kd * 8u, kVisFlashLD, ulong2(0, 0), false);
        simdgroup_load(kf, k_tg + 0u * 8u * kVisFlashLD + kd * 8u, kVisFlashLD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, qf, kf, s0);
        simdgroup_load(kf, k_tg + 1u * 8u * kVisFlashLD + kd * 8u, kVisFlashLD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s1, qf, kf, s1);
        simdgroup_load(kf, k_tg + 2u * 8u * kVisFlashLD + kd * 8u, kVisFlashLD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s2, qf, kf, s2);
        simdgroup_load(kf, k_tg + 3u * 8u * kVisFlashLD + kd * 8u, kVisFlashLD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s3, qf, kf, s3);
    }
}

static inline __attribute__((always_inline)) void vis_pv_half64(
    thread simdgroup_float8x8 (&oacc)[8],
    simdgroup_half8x8 pt0, simdgroup_half8x8 pt1, simdgroup_half8x8 pt2, simdgroup_half8x8 pt3,
    threadgroup const half* v_tg, float corr
) {
    #pragma unroll
    for (uint nd = 0u; nd < 8u; ++nd) {
        auto oe = oacc[nd].thread_elements();
        oe[0] *= corr; oe[1] *= corr;
        oacc[nd].thread_elements() = oe;
        simdgroup_half8x8 vf;
        simdgroup_load(vf, v_tg + 0u * 8u * kVisFlashLD + nd * 8u, kVisFlashLD, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(oacc[nd], pt0, vf, oacc[nd]);
        simdgroup_load(vf, v_tg + 1u * 8u * kVisFlashLD + nd * 8u, kVisFlashLD, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(oacc[nd], pt1, vf, oacc[nd]);
        simdgroup_load(vf, v_tg + 2u * 8u * kVisFlashLD + nd * 8u, kVisFlashLD, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(oacc[nd], pt2, vf, oacc[nd]);
        simdgroup_load(vf, v_tg + 3u * 8u * kVisFlashLD + nd * 8u, kVisFlashLD, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(oacc[nd], pt3, vf, oacc[nd]);
    }
}

static inline __attribute__((always_inline)) void vis_store_half64(
    thread simdgroup_float8x8 (&oacc)[8],
    device half* oBase, uint globalRow, uint dim, uint c0, uint headDim,
    uint mmaCol, float invSum
) {
    #pragma unroll
    for (uint nd = 0u; nd < 8u; ++nd) {
        const uint gc = c0 + nd * 8u + mmaCol;
        if (gc < headDim) {
            auto oe = oacc[nd].thread_elements();
            float v0 = oe[0] * invSum;
            if (!qw_is_finite_bits(v0)) v0 = 0.0f;
            oBase[(size_t)globalRow * dim + gc] = half(v0);
            if (gc + 1u < headDim) {
                float v1 = oe[1] * invSum;
                if (!qw_is_finite_bits(v1)) v1 = 0.0f;
                oBase[(size_t)globalRow * dim + gc + 1u] = half(v1);
            }
        }
    }
}

template <bool LOW_GPR>
static inline void vis_flash_attn_body(
    device const half* qkv,
    device half*       out,
    device const int*  cuSeqlens,
    uint               numSegs,
    uint               heads,
    uint               kvHeads,
    uint               headDim,
    uint               dim,
    float              scale,
    threadgroup half*  q_tg,
    threadgroup union QWVisStageMem& stage,
    threadgroup half*  p_tg,
    threadgroup float* row_tg,
    uint3 tg, uint tid, uint sgi, uint lane
) {
    if (tg.z >= numSegs || tg.y >= heads || kvHeads == 0u || headDim == 0u) return;
    const int loRaw = cuSeqlens[tg.z];
    const int hiRaw = cuSeqlens[tg.z + 1u];
    if (loRaw < 0 || hiRaw <= loRaw) return;
    const uint lo = uint(loRaw), hi = uint(hiRaw);
    const uint q0 = lo + tg.x * 32u;
    if (q0 >= hi) return;

    const uint qkvStride = (heads + 2u * kvHeads) * headDim;
    const uint kvDim = kvHeads * headDim;
    const uint kvHead = min(kvHeads - 1u, (tg.y * kvHeads) / heads);
    device const half* qBase = qkv + tg.y * headDim;
    device const half* kBase = qkv + dim + kvHead * headDim;
    device const half* vBase = qkv + dim + kvDim + kvHead * headDim;
    device half* oBase = out + tg.y * headDim;

    threadgroup half*  kv_tg = stage.kv;
    threadgroup float* work_tg = stage.work;

    const uint rowInSg = lane >> 2u;
    const uint colGroup = lane & 3u;
    const uint sgRow = sgi * 8u + rowInSg;
    const uint mmaRow = qw_vis_mma_row(lane);
    const uint mmaCol = qw_vis_mma_col(lane);
    const uint mmaSgRow = sgi * 8u + mmaRow;

    if (headDim <= 64u) {
        vis_stage_tile_32x64(qBase, q0, hi, 0u, headDim, qkvStride, q_tg, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr uint kDPassStep = LOW_GPR ? 64u : 128u;
    for (uint dPass = 0u; dPass < headDim; dPass += kDPassStep) {
        float rowMax = 0.0f;
        float rowSum = 0.0f;
        bool rowBad = false;
        simdgroup_float8x8 oAccLo[8];
        simdgroup_float8x8 oAccHi[LOW_GPR ? 1 : 8];
        #pragma unroll
        for (uint nd = 0u; nd < 8u; ++nd) {
            oAccLo[nd] = simdgroup_float8x8(0.0f);
            if constexpr (!LOW_GPR) oAccHi[nd] = simdgroup_float8x8(0.0f);
        }

        for (uint k0 = lo; k0 < hi; k0 += 32u) {
            simdgroup_float8x8 s0(0.0f), s1(0.0f), s2(0.0f), s3(0.0f);
            for (uint d0 = 0u; d0 < headDim; d0 += 64u) {
                if (headDim > 64u) {
                    vis_stage_tile_32x64(qBase, q0, hi, d0, headDim, qkvStride, q_tg, tid);
                }
                vis_stage_tile_32x64(kBase, k0, hi, d0, headDim, qkvStride, kv_tg, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                vis_qk_tile64(q_tg, kv_tg, sgi, s0, s1, s2, s3);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            simdgroup_store(s0, work_tg + (sgi * 8u) * kVisWorkLD + 0u, kVisWorkLD, ulong2(0, 0), false);
            simdgroup_store(s1, work_tg + (sgi * 8u) * kVisWorkLD + 8u, kVisWorkLD, ulong2(0, 0), false);
            simdgroup_store(s2, work_tg + (sgi * 8u) * kVisWorkLD + 16u, kVisWorkLD, ulong2(0, 0), false);
            simdgroup_store(s3, work_tg + (sgi * 8u) * kVisWorkLD + 24u, kVisWorkLD, ulong2(0, 0), false);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float localMax = -1e30f;
            bool localBad = false;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint col = colGroup * 8u + j;
                if (k0 + col < hi) {
                    const float v = work_tg[sgRow * kVisWorkLD + col] * scale;
                    if (!qw_is_finite_bits(v)) {
                        localBad = true;
                        work_tg[sgRow * kVisWorkLD + col] = -1e30f;
                    } else {
                        work_tg[sgRow * kVisWorkLD + col] = v;
                        localMax = max(localMax, v);
                    }
                }
            }
            localMax = max(localMax, simd_shuffle_xor(localMax, 1u));
            localMax = max(localMax, simd_shuffle_xor(localMax, 2u));
            uint badBits = localBad ? 1u : 0u;
            badBits |= simd_shuffle_xor(badBits, 1u);
            badBits |= simd_shuffle_xor(badBits, 2u);
            if (badBits != 0u) rowBad = true;

            float corr = 1.0f;
            if (k0 == lo) {
                rowMax = localMax;
            } else {
                const float mnew = max(rowMax, localMax);
                if (mnew > rowMax && qw_is_finite_bits(mnew)) {
                    const float c = metal::exp(rowMax - mnew);
                    if (!qw_is_finite_bits(c)) {
                        rowBad = true;
                    } else {
                        rowSum *= c;
                        corr = c;
                    }
                }
                rowMax = mnew;
            }
            if (colGroup == 0u) row_tg[sgRow] = corr;

            float localSum = 0.0f;
            bool localBadP = false;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint col = colGroup * 8u + j;
                float pVal = (k0 + col < hi && !rowBad) ? metal::exp(work_tg[sgRow * kVisWorkLD + col] - rowMax) : 0.0f;
                if (!qw_is_finite_bits(pVal)) {
                    pVal = 0.0f;
                    localBadP = true;
                }
                p_tg[sgRow * 32u + col] = half(pVal);
                localSum += pVal;
            }
            uint badBitsP = localBadP ? 1u : 0u;
            badBitsP |= simd_shuffle_xor(badBitsP, 1u);
            badBitsP |= simd_shuffle_xor(badBitsP, 2u);
            if (badBitsP != 0u) rowBad = true;
            localSum += simd_shuffle_xor(localSum, 1u);
            localSum += simd_shuffle_xor(localSum, 2u);
            rowSum += localSum;
            if (!qw_is_finite_bits(rowSum)) rowBad = true;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float myCorr = (k0 > lo) ? row_tg[mmaSgRow] : 1.0f;
            simdgroup_half8x8 pt0, pt1, pt2, pt3;
            simdgroup_load(pt0, p_tg + (sgi * 8u) * 32u + 0u, 32, ulong2(0, 0), false);
            simdgroup_load(pt1, p_tg + (sgi * 8u) * 32u + 8u, 32, ulong2(0, 0), false);
            simdgroup_load(pt2, p_tg + (sgi * 8u) * 32u + 16u, 32, ulong2(0, 0), false);
            simdgroup_load(pt3, p_tg + (sgi * 8u) * 32u + 24u, 32, ulong2(0, 0), false);

            vis_stage_tile_32x64(vBase, k0, hi, dPass, headDim, qkvStride, kv_tg, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            vis_pv_half64(oAccLo, pt0, pt1, pt2, pt3, kv_tg, myCorr);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if constexpr (!LOW_GPR) {
                if (dPass + 64u < headDim) {
                    vis_stage_tile_32x64(vBase, k0, hi, dPass + 64u, headDim, qkvStride, kv_tg, tid);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    vis_pv_half64(oAccHi, pt0, pt1, pt2, pt3, kv_tg, myCorr);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        const bool ok = !rowBad && qw_is_finite_bits(rowSum) && (rowSum > 0.0f);
        if (colGroup == 0u) row_tg[sgRow] = ok ? (1.0f / rowSum) : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint globalRow = q0 + mmaSgRow;
        const float invSum = row_tg[mmaSgRow];
        if (globalRow < hi) {
            vis_store_half64(oAccLo, oBase, globalRow, dim, dPass, headDim, mmaCol, invSum);
            if constexpr (!LOW_GPR) {
                if (dPass + 64u < headDim) {
                    vis_store_half64(oAccHi, oBase, globalRow, dim, dPass + 64u, headDim, mmaCol, invSum);
                }
            }
        }
        if (dPass + kDPassStep < headDim) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// O(N) tiled online-softmax FlashAttention over cu_seqlens segments in FP16 with FP32 accumulators.
kernel void qwg_vis_flash_attn_f16(
    device const half* qkv       [[buffer(0)]],
    device half*       out       [[buffer(1)]],
    device const int*  cuSeqlens [[buffer(2)]],
    constant uint&     numSegs   [[buffer(3)]],
    constant uint&     heads     [[buffer(4)]],
    constant uint&     headDim   [[buffer(5)]],
    constant uint&     dim       [[buffer(6)]],
    constant float&    scale     [[buffer(7)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgi  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup half  q_tg[32u * kVisFlashLD];
    threadgroup union QWVisStageMem stage;
    threadgroup half  p_tg[32u * 32u];
    threadgroup float row_tg[32u];
    if (QW_LOW_GPR) {
        vis_flash_attn_body<true>(qkv, out, cuSeqlens, numSegs, heads, heads, headDim, dim, scale,
                                  q_tg, stage, p_tg, row_tg, tg, tid, sgi, lane);
    } else {
        vis_flash_attn_body<false>(qkv, out, cuSeqlens, numSegs, heads, heads, headDim, dim, scale,
                                   q_tg, stage, p_tg, row_tg, tg, tid, sgi, lane);
    }
}

// GQA bidirectional tiled FlashAttention over cu_seqlens segments in FP16 with FP32 accumulators.
kernel void qwg_vis_flash_attn_gqa_f16(
    device const half* qkv       [[buffer(0)]],
    device half*       out       [[buffer(1)]],
    device const int*  cuSeqlens [[buffer(2)]],
    constant uint&     numSegs   [[buffer(3)]],
    constant uint&     heads     [[buffer(4)]],
    constant uint&     kvHeads   [[buffer(5)]],
    constant uint&     headDim   [[buffer(6)]],
    constant float&    scale     [[buffer(7)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgi  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup half  q_tg[32u * kVisFlashLD];
    threadgroup union QWVisStageMem stage;
    threadgroup half  p_tg[32u * 32u];
    threadgroup float row_tg[32u];
    if (QW_LOW_GPR) {
        vis_flash_attn_body<true>(qkv, out, cuSeqlens, numSegs, heads, kvHeads, headDim, heads * headDim, scale,
                                  q_tg, stage, p_tg, row_tg, tg, tid, sgi, lane);
    } else {
        vis_flash_attn_body<false>(qkv, out, cuSeqlens, numSegs, heads, kvHeads, headDim, heads * headDim, scale,
                                   q_tg, stage, p_tg, row_tg, tg, tid, sgi, lane);
    }
}

// Tiled FP16 GEMM (FP32 accumulate): Y = X * W^T (+ bias) (+ residual), arbitrary M/N/K.
kernel void qwg_vis_gemm_f16(
    device const half* x        [[buffer(0)]],
    device const half* w        [[buffer(1)]],
    device const half* bias     [[buffer(2)]],
    device const half* residual [[buffer(3)]],
    device half*       y        [[buffer(4)]],
    constant uint&     M        [[buffer(5)]],
    constant uint&     N        [[buffer(6)]],
    constant uint&     K        [[buffer(7)]],
    constant uint&     flags    [[buffer(8)]],   // bit0=hasBias, bit1=hasResidual
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  sgi [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = tg.y * 32u;
    const uint col0 = tg.x * 64u;
    if (row0 >= M || col0 >= N) return;

    constexpr uint kLDA = 40u;
    constexpr uint kLDB = 40u;
    threadgroup uint4 tgRaw[32u * 16u];
    threadgroup float* tgBuf = (threadgroup float*)tgRaw;
    threadgroup half* As = (threadgroup half*)tgRaw;
    threadgroup half* Bs = As + 32u * kLDA;

    const uint sgRow = (sgi >> 1u) * 16u;
    const uint sgCol = (sgi & 1u) * 32u;
    simdgroup_float8x8 acc[2][4];
    for (uint r = 0u; r < 2u; ++r) {
        for (uint c = 0u; c < 4u; ++c) acc[r][c] = simdgroup_float8x8(0.0f);
    }

    const uint lr = tid >> 2u;
    const uint lc0 = (tid & 3u) * 8u;
    const bool vecSafe = (K & 7u) == 0u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        const uint gmA = row0 + lr;
        const uint gk0 = k0 + lc0;
        if (gmA < M && vecSafe && gk0 + 8u <= K) {
            *(threadgroup uint4*)(As + lr * kLDA + lc0) = *(device const uint4*)(x + (size_t)gmA * K + gk0);
        } else {
            for (uint i = 0u; i < 8u; ++i) {
                const uint gk = gk0 + i;
                As[lr * kLDA + lc0 + i] = (gmA < M && gk < K) ? x[(size_t)gmA * K + gk] : half(0.0h);
            }
        }
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint br = pass * 32u + lr;
            const uint gnB = col0 + br;
            if (gnB < N && vecSafe && gk0 + 8u <= K) {
                *(threadgroup uint4*)(Bs + br * kLDB + lc0) = *(device const uint4*)(w + (size_t)gnB * K + gk0);
            } else {
                for (uint i = 0u; i < 8u; ++i) {
                    const uint gk = gk0 + i;
                    Bs[br * kLDB + lc0 + i] = (gnB < N && gk < K) ? w[(size_t)gnB * K + gk] : half(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint kValid = min(32u, K - k0);
        for (uint kk = 0u; kk < 4u; ++kk) {
            if (kk * 8u >= kValid) break;
            simdgroup_half8x8 af[2];
            for (uint r = 0u; r < 2u; ++r) {
                simdgroup_load(af[r], As + (sgRow + r * 8u) * kLDA + kk * 8u, kLDA, ulong2(0, 0), false);
            }
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_half8x8 bf;
                simdgroup_load(bf, Bs + (sgCol + c * 8u) * kLDB + kk * 8u, kLDB, ulong2(0, 0), true);
                for (uint r = 0u; r < 2u; ++r) {
                    simdgroup_multiply_accumulate(acc[r][c], af[r], bf, acc[r][c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < 2u; ++r) {
        for (uint c = 0u; c < 4u; ++c) {
            simdgroup_store(acc[r][c], tgBuf + (sgRow + r * 8u) * 64u + (sgCol + c * 8u), 64, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool hasBias = (flags & 1u) != 0u;
    const bool hasResidual = (flags & 2u) != 0u;
    for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
        const uint lm = idx >> 6u;
        const uint ln = idx & 63u;
        const uint gm = row0 + lm;
        const uint gn = col0 + ln;
        if (gm < M && gn < N) {
            float val = tgBuf[idx];
            if (hasBias) val += float(bias[gn]);
            if (hasResidual) val += float(residual[(size_t)gm * N + gn]);
            y[(size_t)gm * N + gn] = half(val);
        }
    }
}

// Spatial merge permute for Pixtral PatchMerger: [nPatch, D] -> [nToken, 4 * D] ordered as [d, sr, sc].
kernel void qwg_vis_patch_merge_f16(
    device const half* src     [[buffer(0)]],
    device const int*  gather4 [[buffer(1)]],
    device half*       dst     [[buffer(2)]],
    constant uint&     nToken  [[buffer(3)]],
    constant uint&     dim     [[buffer(4)]],
    uint2              tg      [[threadgroup_position_in_grid]],
    uint               tid     [[thread_index_in_threadgroup]]
) {
    const uint t = tg.y;
    const uint d = tg.x * 256u + tid;
    if (t >= nToken || d >= dim) return;
    const int p0 = gather4[(size_t)t * 4u + 0u];
    const int p1 = gather4[(size_t)t * 4u + 1u];
    const int p2 = gather4[(size_t)t * 4u + 2u];
    const int p3 = gather4[(size_t)t * 4u + 3u];
    const size_t dstBase = (size_t)t * (4u * dim) + (size_t)d * 4u;
    dst[dstBase + 0u] = src[(size_t)p0 * dim + d];
    dst[dstBase + 1u] = src[(size_t)p1 * dim + d];
    dst[dstBase + 2u] = src[(size_t)p2 * dim + d];
    dst[dstBase + 3u] = src[(size_t)p3 * dim + d];
}
