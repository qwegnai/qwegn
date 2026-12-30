// ── QWDSpine — DSpine adjacent causal code bridge & refinement tail kernels ──
// Custom fused Metal kernels for DSpine speculative decoding: code L2-norm +
// anchor codebook gather, adjacent causal gate message, multi-row bridge write
// projection + scaled residual update, and 16-state exact-sender refinement.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "include/qw_dequant.metalh"
#include "include/qw_dequant_multi.metalh"
#include "include/qw_dequant_shvq4.metalh"
#include "include/qw_fastmath_safe.metalh"
#include "include/qw_spec_common.metalh"
#include "include/qw_vec_pack.metalh"
#include "include/qw_w4a8_tile16.metalh"
using namespace metal;

typedef QWH8 DSpineH8;
static inline DSpineH8 asDSpineH8(uint4 w) { return qwg_u4_to_h8(w); }
static inline float dspine_bf16_to_f32(ushort b) { return as_type<float>(uint(b) << 16u); }

// Kernel 1: Code bridge state transform (32 threads/TG).
// mode 0: anchor codebook gather (tg=0) + L2 code normalization (tg>0) -> bridgeCodes [M, C].
// mode 1: adjacent causal sigmoid gate message (t-1 -> t) -> bridgeMsg [D, R].
kernel void qwg_dspine_bridge_state(
        device const float* projOrPacked   [[buffer(0)]],
        device const ushort* codebookOrBias [[buffer(1)]],
        device half* outBuf                [[buffer(2)]],
        constant int& anchorToken          [[buffer(3)]],
        constant uint& dim                 [[buffer(4)]],
        constant float& eps                [[buffer(5)]],
        constant uint& mode                [[buffer(6)]],
        uint tg [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]]) {
    if (mode == 0u) {
        const float scale = sqrt(float(dim));
        device half* dst = outBuf + (size_t)tg * dim;
        if (tg == 0u) {
            const uint safeAnchor = (anchorToken >= 0 && anchorToken != 0x7fffffff) ? uint(anchorToken) : 0u;
            device const ushort* cb = codebookOrBias + (size_t)safeAnchor * dim;
            for (uint i = lane; i < dim; i += 32u) {
                dst[i] = half(scale * dspine_bf16_to_f32(cb[i]));
            }
        } else {
            device const float* src = projOrPacked + (size_t)(tg - 1u) * dim;
            float sq = 0.0f;
            for (uint i = lane; i < dim; i += 32u) {
                float v = src[i];
                sq += v * v;
            }
            const float invNorm = scale / (sqrt(simd_sum(sq)) + eps);
            for (uint i = lane; i < dim; i += 32u) {
                dst[i] = half(src[i] * invNorm);
            }
        }
    } else {
        const uint d = tg;
        const uint stride = 3u * dim;
        device const float* qRow = projOrPacked + (size_t)(d + 1u) * stride;
        device const float* sPrev = projOrPacked + (size_t)d * stride + dim;
        device const float* vPrev = sPrev + dim;
        device const half* bias = (device const half*)codebookOrBias;
        device half* dst = outBuf + (size_t)d * dim;
        for (uint r = lane; r < dim; r += 32u) {
            float g = 1.0f / (1.0f + exp(-(qRow[r] + sPrev[r] + float(bias[r]))));
            dst[r] = half(g * vPrev[r]);
        }
    }
}

// Kernel 2: Fused multi-row bridge write projection [H, R] + scaled residual update.
// Streams W_write [H, R] once across D=1..15 rows and writes rawOut = rawIn + rms * delta.
// Grid = (H / 4, 1, 1), threadsPerThreadgroup = (128, 1, 1).
kernel void qwg_dspine_bridge_write_add(
        device const uint4* W        [[buffer(0)]],
        device const uint4* msg      [[buffer(1)]],
        device const float* rawIn    [[buffer(2)]],
        device const float* rmsIn    [[buffer(3)]],
        device float* rawOut         [[buffer(4)]],
        constant uint& H             [[buffer(5)]],
        constant uint& R             [[buffer(6)]],
        constant uint& D             [[buffer(7)]],
        uint tg [[threadgroup_position_in_grid]],
        uint ti [[thread_index_in_threadgroup]]) {
    const uint simd_id = ti >> 5u;
    const uint lane = ti & 31u;
    const uint row = tg * 4u + simd_id;
    if (row >= H) return;
    const uint chunks = R >> 3u;
    device const uint4* wr = W + (size_t)row * chunks;
    float acc[16] = {0.0f};
    const uint safeD = min(D, 16u);
    for (uint c = lane; c < chunks; c += 32u) {
        DSpineH8 wv = asDSpineH8(wr[c]);
        for (uint d = 0; d < safeD; ++d) {
            DSpineH8 mv = asDSpineH8(msg[(size_t)d * chunks + c]);
            float s = 0.0f;
            for (int i = 0; i < 8; ++i) s += float(wv.v[i]) * float(mv.v[i]);
            acc[d] += s;
        }
    }
    for (uint d = 0; d < safeD; ++d) {
        float val = simd_sum(acc[d]);
        if (lane == 0u) {
            size_t idx = (size_t)d * H + row;
            rawOut[idx] = rawIn[idx] + rmsIn[d] * val;
        }
    }
}

// Kernel 3: Fused candidate codebook gather + [G_p; A] projection + sigmoid gate message.
// Grid = (R / 4, D, 1), threadsPerThreadgroup = (128, 1, 1).
kernel void qwg_dspine_refine_code_to_msg(
        device const uint4* packedWeight [[buffer(0)]],
        device const ushort* codebook    [[buffer(1)]],
        device const int* candidates     [[buffer(2)]],
        device const float* bridgePacked [[buffer(3)]],
        device const half* gateBias      [[buffer(4)]],
        device half* refineMsg           [[buffer(5)]],
        constant uint& R                 [[buffer(6)]],
        constant uint& C                 [[buffer(7)]],
        constant uint& topK              [[buffer(8)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint ti [[thread_index_in_threadgroup]]) {
    const uint simd_id = ti >> 5u;
    const uint lane = ti & 31u;
    const uint r = tg.x * 4u + simd_id;
    const uint d = tg.y;
    if (r >= R) return;
    const uint safeTopK = min(topK, 16u);

    const float qVal = bridgePacked[(size_t)(d + 1u) * (3u * R) + r];
    const float bVal = float(gateBias[r]);
    if (d == 0u) {
        if (lane == 0u) {
            float s0 = bridgePacked[R + r];
            float v0 = bridgePacked[2u * R + r];
            float g0 = 1.0f / (1.0f + exp(-(qVal + s0 + bVal)));
            if (safeTopK > 0u) refineMsg[r] = half(g0 * v0);
            for (uint k = 1u; k < safeTopK; ++k) refineMsg[(size_t)k * R + r] = half(0.0f);
        }
        return;
    }

    const uint chunks = C >> 3u;
    const float sqrtC = sqrt(float(C));
    device const uint4* wGp = packedWeight + (size_t)(R + r) * chunks;
    device const uint4* wPrev = packedWeight + (size_t)(2u * R + r) * chunks;
    device const int* predIds = candidates + (size_t)(d - 1u) * 16u;

    float accGp[16] = {0.0f};
    float accPrev[16] = {0.0f};
    for (uint c = lane; c < chunks; c += 32u) {
        DSpineH8 gp8 = asDSpineH8(wGp[c]);
        DSpineH8 pv8 = asDSpineH8(wPrev[c]);
        const uint colOff = c << 3u;
        for (uint k = 0; k < safeTopK; ++k) {
            int rawSid = predIds[k];
            uint sid = (rawSid >= 0 && rawSid != 0x7fffffff) ? uint(rawSid) : 0u;
            device const ushort* cb = codebook + (size_t)sid * C + colOff;
            float sGp = 0.0f, sPv = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float e = dspine_bf16_to_f32(cb[i]);
                sGp += float(gp8.v[i]) * e;
                sPv += float(pv8.v[i]) * e;
            }
            accGp[k] += sGp;
            accPrev[k] += sPv;
        }
    }
    for (uint k = 0; k < safeTopK; ++k) {
        float s = simd_sum(accGp[k]) * sqrtC;
        float v = simd_sum(accPrev[k]) * sqrtC;
        if (lane == 0u) {
            float g = 1.0f / (1.0f + exp(-(qVal + s + bVal)));
            refineMsg[((size_t)d * 16u + k) * R + r] = half(g * v);
        }
    }
}

// Kernel 4: Fused 16-state layer-4 bridge write projection + scaled residual update.
// Grid = (H / 4, D, 1), threadsPerThreadgroup = (128, 1, 1).
kernel void qwg_dspine_refine_write(
        device const uint4* W          [[buffer(0)]],
        device const uint4* refineMsg  [[buffer(1)]],
        device const float* rawIn      [[buffer(2)]],
        device const float* rmsIn      [[buffer(3)]],
        device float* refineStates     [[buffer(4)]],
        constant uint& H               [[buffer(5)]],
        constant uint& R               [[buffer(6)]],
        constant uint& topK            [[buffer(7)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint ti [[thread_index_in_threadgroup]]) {
    const uint simd_id = ti >> 5u;
    const uint lane = ti & 31u;
    const uint row = tg.x * 4u + simd_id;
    const uint d = tg.y;
    if (row >= H) return;

    const uint chunks = R >> 3u;
    const uint safeTopK = min(topK, 16u);
    const uint kLimit = (d == 0u) ? (safeTopK > 0u ? 1u : 0u) : safeTopK;
    device const uint4* wr = W + (size_t)row * chunks;
    device const uint4* msgBase = refineMsg + (size_t)d * 16u * chunks;
    float acc[16] = {0.0f};
    for (uint c = lane; c < chunks; c += 32u) {
        DSpineH8 wv = asDSpineH8(wr[c]);
        for (uint k = 0; k < kLimit; ++k) {
            DSpineH8 mv = asDSpineH8(msgBase[(size_t)k * chunks + c]);
            float s = 0.0f;
            for (int i = 0; i < 8; ++i) s += float(wv.v[i]) * float(mv.v[i]);
            acc[k] += s;
        }
    }
    const float baseRaw = rawIn[(size_t)d * H + row];
    const float rmsVal = rmsIn[d];
    for (uint k = 0; k < kLimit; ++k) {
        float val = simd_sum(acc[k]);
        if (lane == 0u) {
            refineStates[((size_t)d * 16u + k) * H + row] = baseRaw + rmsVal * val;
        }
    }
}

// Kernel 5: Fused 16-state indexed target LM head scorer (HQ* / AQ* / SHVQ* / F16 / BF16).
// Grid = (16, D, 1), threadsPerThreadgroup = (32, 1, 1).
template <int BITS>
METAL_FUNC void qwg_dspine_refine_aq_scores(
        device const void* headWeights,
        device const half* xBase,
        device float* refineTable,
        uint cand,
        uint H,
        uint group,
        uint kLimit,
        uint d,
        uint kCurr,
        uint lane) {
    const uint groupBytes = 4u + ((group * uint(BITS)) >> 3u);
    const uint sliceBytes = uint(BITS) << 2u;
    const uint rowBytes = (H / group) * groupBytes;
    device const char* wRow = (device const char*)headWeights + (size_t)cand * rowBytes;
    const uint nSlices = H >> 5u;
    #pragma clang loop unroll(disable)
    for (uint kp = 0u; kp < kLimit; ++kp) {
        float acc = 0.0f;
        for (uint g = lane; g < nSlices; g += 32u) {
            const uint col = g << 5u;
            device const char* gp = wRow + size_t(col / group) * groupBytes;
            const uint byteInGroup = ((col % group) >> 5u) * sliceBytes;
            half4 lo[4], hi[4];
            const float sumX = qwg_aq_load_prescaled32<BITS>(xBase + (size_t)kp * H + col, lo, hi);
            acc += qwg_aq_slice_dot<BITS>(gp, byteInGroup, lo, hi, sumX);
        }
        const float val = simd_sum(acc);
        if (lane == 0u) refineTable[(d * 16u + kp) * 16u + kCurr] = val;
    }
}

template <uint BITS, uint SUBS>
METAL_FUNC void qwg_dspine_refine_tile16_scores(
        device const void* headWeights,
        device const half* xBase,
        device float* refineTable,
        uint cand,
        uint H,
        uint kLimit,
        uint d,
        uint kCurr,
        uint lane) {
    constexpr uint GRP = SUBS * 32u;
    const uint Kg = H / GRP;
    const uint bTile = cand >> 4u, r = cand & 15u, fm = r & 7u, rHi = r >> 3u;
    const uint gPar = lane >> 2u, fnIdx = lane & 3u;
    const uint wLane = ((fm & 4u) << 2u) | ((fnIdx & 2u) << 2u) | ((fm & 3u) << 1u) | (fnIdx & 1u);
    device const Tile16_IntNAX<BITS, SUBS>* wTile =
        (device const Tile16_IntNAX<BITS, SUBS>*)headWeights + size_t(bTile) * Kg;
    _Pragma("clang loop unroll(disable)")
    for (uint kp = 0u; kp < kLimit; ++kp) {
        float acc = 0.0f;
        _Pragma("clang loop unroll(disable)")
        for (uint g = gPar; g < Kg; g += 8u) {
            float dotV = 0.0f, xSum = 0.0f;
            const size_t gOff = size_t(kp) * H + size_t(g) * GRP + fnIdx * 4u;
            _Pragma("clang loop unroll(disable)")
            for (uint sub = 0u; sub < SUBS; ++sub) {
                const size_t xOff = gOff + (sub << 5u);
                const float4 xLo = float4(*(device const half4*)(xBase + xOff));
                const float4 xHi = float4(*(device const half4*)(xBase + xOff + 16u));
                xSum += (xLo.x + xLo.y) + (xLo.z + xLo.w) + (xHi.x + xHi.y) + (xHi.z + xHi.w);
                if constexpr (BITS == 8u) {
                    const uint4 w = wTile[g].qs[sub][wLane];
                    const char4 wLo = as_type<char4>(rHi ? w.y : w.x);
                    const char4 wHi = as_type<char4>(rHi ? w.w : w.z);
                    dotV += dot(float4(wLo), xLo) + dot(float4(wHi), xHi);
                } else {
                    const uint2 w = wTile[g].qs[sub][wLane];
                    const uint word = rHi ? w.y : w.x;
                    const uchar4 wLo = as_type<uchar4>(word & 0x0F0F0F0Fu);
                    const uchar4 wHi = as_type<uchar4>((word >> 4u) & 0x0F0F0F0Fu);
                    dotV += dot(float4(wLo), xLo) + dot(float4(wHi), xHi);
                }
            }
            const half2 sb = wTile[g].sb[r];
            if (BITS == 8u || QW_TILE16_DIRECT_BIAS) {
                acc = fma(dotV, float(sb.x), fma(float(sb.y), xSum, acc));
            } else {
                acc = fma(fma(float(sb.y), xSum, dotV), float(sb.x), acc);
            }
        }
        const float val = simd_sum(acc);
        if (lane == 0u) refineTable[(d * 16u + kp) * 16u + kCurr] = val;
    }
}

template <bool SUB2>
static inline void qwg_dspine_refine_scores_impl(
        device const void* headWeights,
        device const half* refineAct,
        device const int* candidates,
        device float* refineTable,
        uint H,
        uint topK,
        uint headMode,
        uint2 tg,
        uint lane) {
    const uint kCurr = tg.x;
    const uint d = tg.y;
    const uint safeTopK = min(topK, 16u);
    if (kCurr >= safeTopK) return;

    const int rawCand = candidates[d * 16u + kCurr];
    const uint cand = (rawCand >= 0 && rawCand != 0x7fffffff) ? uint(rawCand) : 0u;
    device const half* xBase = refineAct + (size_t)d * 16u * H;

    if (headMode == 0u) {
        const uint chunks = H >> 3u;
        const uint kLimit = (d == 0u) ? (safeTopK > 0u ? 1u : 0u) : safeTopK;
        device const uint4* wr = (device const uint4*)headWeights + (size_t)cand * chunks;
        device const uint4* x4 = (device const uint4*)xBase;
        float acc[16] = {0.0f};
        for (uint c = lane; c < chunks; c += 32u) {
            DSpineH8 wv = asDSpineH8(wr[c]);
            #pragma unroll
            for (uint kp = 0u; kp < 16u; ++kp) {
                if (kp >= kLimit) break;
                DSpineH8 xv = asDSpineH8(x4[(size_t)kp * chunks + c]);
                float s = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) s += float(wv.v[i]) * float(xv.v[i]);
                acc[kp] += s;
            }
        }
        #pragma unroll
        for (uint kp = 0u; kp < 16u; ++kp) {
            if (kp >= kLimit) break;
            float val = simd_sum(acc[kp]);
            if (lane == 0u) refineTable[(d * 16u + kp) * 16u + kCurr] = val;
        }
    } else if ((headMode & 0x20000000u) != 0u) {
        const uint bits = headMode & 0xFFu;
        const uint group = (headMode >> 8u) & 0xFFFFu;
        const uint kLimit = (d == 0u) ? (safeTopK > 0u ? 1u : 0u) : safeTopK;
        if (bits == 8u) {
            if (group == 64u) qwg_dspine_refine_tile16_scores<8u, 2u>(headWeights, xBase, refineTable, cand, H, kLimit, d, kCurr, lane);
            else if (group == 128u) qwg_dspine_refine_tile16_scores<8u, 4u>(headWeights, xBase, refineTable, cand, H, kLimit, d, kCurr, lane);
        } else if (bits == 4u) {
            if (group == 64u) qwg_dspine_refine_tile16_scores<4u, 2u>(headWeights, xBase, refineTable, cand, H, kLimit, d, kCurr, lane);
            else if (group == 128u) qwg_dspine_refine_tile16_scores<4u, 4u>(headWeights, xBase, refineTable, cand, H, kLimit, d, kCurr, lane);
            else if (group == 256u) qwg_dspine_refine_tile16_scores<4u, 8u>(headWeights, xBase, refineTable, cand, H, kLimit, d, kCurr, lane);
        }
    } else if ((headMode & 0x80000000u) != 0u) {
        const uint bits = headMode & 0xFFu;
        const uint group = (headMode >> 8u) & 0xFFFFu;
        const uint groupBytes = qwg_shvq_group_bytes(int(bits), int(group));
        const uint sliceBytes = qwg_shvq_slice_bytes(int(bits));
        const uint rowBytes = (H / group) * groupBytes;
        device const char* wRow = (device const char*)headWeights + (size_t)cand * rowBytes;
        const uint kLimit = (d == 0u) ? (safeTopK > 0u ? 1u : 0u) : safeTopK;
        const uint nSlices = H >> 5u;
        float acc[16] = {0.0f};
        for (uint g = lane; g < nSlices; g += 32u) {
            const uint col = g << 5u;
            device const char* gp = wRow + size_t(col / group) * groupBytes;
            const float sc = float(*(device const half*)gp);
            device const uchar* p = (device const uchar*)(gp + 2 + ((col % group) >> 5u) * sliceBytes);
            half4 uLo[4], uHi[4];
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                if constexpr (SUB2) {
                    if (bits == 1u) qwg_shvq_unpack_oct8<1>(p, w, uLo[w], uHi[w]);
                    else qwg_shvq_unpack_oct8<15>(p, w, uLo[w], uHi[w]);
                } else {
                    if (bits == 2u) qwg_shvq_unpack_oct8<2>(p, w, uLo[w], uHi[w]);
                    else if (bits == 3u) qwg_shvq_unpack_oct8<3>(p, w, uLo[w], uHi[w]);
                    else qwg_shvq_unpack_oct8<4>(p, w, uLo[w], uHi[w]);
                }
            }
            #pragma unroll
            for (uint kp = 0u; kp < 16u; ++kp) {
                if (kp >= kLimit) break;
                device const half4* xp = (device const half4*)(xBase + (size_t)kp * H + col);
                float s = 0.0f;
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    s += dot(float4(uLo[w]), float4(xp[2u * w])) + dot(float4(uHi[w]), float4(xp[2u * w + 1u]));
                }
                acc[kp] = fma(s, sc, acc[kp]);
            }
        }
        #pragma unroll
        for (uint kp = 0u; kp < 16u; ++kp) {
            if (kp >= kLimit) break;
            const float val = simd_sum(acc[kp]);
            if (lane == 0u) refineTable[(d * 16u + kp) * 16u + kCurr] = val;
        }
    } else if ((headMode & 0x40000000u) != 0u) {
        const uint bits = headMode & 0xFFu;
        const uint group = max(32u, (headMode >> 8u) & 0xFFFFu);
        const uint kLimit = (d == 0u) ? (safeTopK > 0u ? 1u : 0u) : safeTopK;
        if (bits == 8u) {
            qwg_dspine_refine_aq_scores<8>(headWeights, xBase, refineTable, cand, H, group, kLimit, d, kCurr, lane);
        } else if (bits == 6u) {
            qwg_dspine_refine_aq_scores<6>(headWeights, xBase, refineTable, cand, H, group, kLimit, d, kCurr, lane);
        } else if (bits == 4u) {
            qwg_dspine_refine_aq_scores<4>(headWeights, xBase, refineTable, cand, H, group, kLimit, d, kCurr, lane);
        } else if (bits == 3u) {
            qwg_dspine_refine_aq_scores<3>(headWeights, xBase, refineTable, cand, H, group, kLimit, d, kCurr, lane);
        } else if (bits == 2u) {
            qwg_dspine_refine_aq_scores<2>(headWeights, xBase, refineTable, cand, H, group, kLimit, d, kCurr, lane);
        }
    } else if (headMode == 3u) {
        const uint chunks = H >> 3u;
        const uint kLimit = (d == 0u) ? (safeTopK > 0u ? 1u : 0u) : safeTopK;
        device const uint4* wr = (device const uint4*)headWeights + (size_t)cand * chunks;
        device const uint4* x4 = (device const uint4*)xBase;
        #pragma clang loop unroll(disable)
        for (uint kp = 0u; kp < kLimit; ++kp) {
            float acc = 0.0f;
            for (uint c = lane; c < chunks; c += 32u) {
                const uint4 wRaw = wr[c];
                const DSpineH8 xv = asDSpineH8(x4[(size_t)kp * chunks + c]);
                const ushort wb[8] = {
                    ushort(wRaw.x & 0xffffu), ushort(wRaw.x >> 16u),
                    ushort(wRaw.y & 0xffffu), ushort(wRaw.y >> 16u),
                    ushort(wRaw.z & 0xffffu), ushort(wRaw.z >> 16u),
                    ushort(wRaw.w & 0xffffu), ushort(wRaw.w >> 16u)
                };
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc = fma(dspine_bf16_to_f32(wb[i]), float(xv.v[i]), acc);
                }
            }
            const float val = simd_sum(acc);
            if (lane == 0u) refineTable[(d * 16u + kp) * 16u + kCurr] = val;
        }
    } else if (d == 0u) {
        float out1[1];
        qwg_gemv_hq4_row_m<1>((device const Block_HQ4_G32*)headWeights, xBase, cand, H, lane, out1, headMode == 2u);
        if (lane == 0u) refineTable[kCurr] = out1[0];
    } else {
        for (uint kBase = 0u; kBase < safeTopK; kBase += 4u) {
            float out4[4];
            qwg_gemv_hq4_row_m<4>((device const Block_HQ4_G32*)headWeights, xBase + (size_t)kBase * H, cand, H, lane, out4, headMode == 2u);
            if (lane == 0u) {
                #pragma unroll
                for (uint kp = 0u; kp < 4u; ++kp) {
                    if (kBase + kp < safeTopK) {
                        refineTable[(d * 16u + kBase + kp) * 16u + kCurr] = out4[kp];
                    }
                }
            }
        }
    }
}

kernel void qwg_dspine_refine_scores(
        device const void* headWeights [[buffer(0)]],
        device const half* refineAct   [[buffer(1)]],
        device const int* candidates   [[buffer(2)]],
        device float* refineTable      [[buffer(3)]],
        constant uint& H               [[buffer(4)]],
        constant uint& topK            [[buffer(5)]],
        constant uint& headMode        [[buffer(6)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]]) {
    qwg_dspine_refine_scores_impl<false>(headWeights, refineAct, candidates, refineTable, H, topK, headMode, tg, lane);
}

kernel void qwg_dspine_refine_scores_sub2(
        device const void* headWeights [[buffer(0)]],
        device const half* refineAct   [[buffer(1)]],
        device const int* candidates   [[buffer(2)]],
        device float* refineTable      [[buffer(3)]],
        constant uint& H               [[buffer(4)]],
        constant uint& topK            [[buffer(5)]],
        constant uint& headMode        [[buffer(6)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]]) {
    qwg_dspine_refine_scores_impl<true>(headWeights, refineAct, candidates, refineTable, H, topK, headMode, tg, lane);
}

// Kernel 6: Sequential D-step transition chain walker (32 threads, single SIMD group).
// Grid = (1, 1, 1), threadsPerThreadgroup = (32, 1, 1).
kernel void qwg_dspine_refine_chain(
        device const float* refineTable [[buffer(0)]],
        device const int* candidates    [[buffer(1)]],
        device int* draftTokensOut      [[buffer(2)]],
        constant uint& draftCount       [[buffer(3)]],
        constant uint& topK             [[buffer(4)]],
        uint lane [[thread_index_in_threadgroup]]) {
    uint sender = 0u;
    const uint safeTopK = min(topK, 16u);
    for (uint d = 0u; d < draftCount; ++d) {
        float rawVal = (lane < safeTopK) ? refineTable[(d * 16u + sender) * 16u + lane] : -3.4e38f;
        float val = (lane < safeTopK) ? (qw_is_finite_bits(rawVal) ? max(rawVal, -1e30f) : -1e30f) : -3.4e38f;
        uint bestK = lane;
        for (ushort offset = 16; offset > 0; offset >>= 1) {
            float otherVal = simd_shuffle_down(val, offset);
            uint otherK = simd_shuffle_down(bestK, offset);
            if (otherVal > val || (otherVal == val && otherK < bestK)) {
                val = otherVal;
                bestK = otherK;
            }
        }
        sender = simd_broadcast(bestK, 0);
        if (lane == 0u) {
            int rawTok = candidates[d * 16u + sender];
            draftTokensOut[d] = (rawTok >= 0 && rawTok != 0x7fffffff) ? rawTok : 0;
        }
    }
}

struct DSpineStochasticChainP {
    uint draftCount;
    uint topK;
    uint vocab;
    float temperature;
    uint filterTopK;
    float filterTopP;
    uint seedHi;
    uint seedLo;
    uint philoxBaseLo;
    uint philoxBaseHi;
    float logitScale;
    float softcap;
};

// Kernel 7: Stochastic D-step DSpine refinement walker exporting sorted sparse proposals for GPU LC verify.
// Grid = (1, 1, 1), threadsPerThreadgroup = (32, 1, 1).
kernel void qwg_dspine_refine_chain_stochastic(
        device const float* refineTable        [[buffer(0)]],
        device const int* candidates           [[buffer(1)]],
        device int* draftTokensOut             [[buffer(2)]],
        device QWSpecHeader* proposalHeaders   [[buffer(3)]],
        device uint* proposalIds               [[buffer(4)]],
        device float* proposalProbs            [[buffer(5)]],
        constant DSpineStochasticChainP& p     [[buffer(6)]],
        uint lane [[thread_index_in_threadgroup]]) {
    if (lane != 0u) return;
    const uint safeTopK = min(max(1u, p.topK), 16u);
    const float safeTemp = max(p.temperature, 1e-6f);
    const float invT = 1.0f / safeTemp;
    const float effScale = (p.logitScale > 0.0f) ? p.logitScale : 1.0f;
    uint sender = 0u;
    for (uint d = 0u; d < p.draftCount; ++d) {
        uint ids[16], origK[16];
        float vals[16];
        uint n = 0u;
        const size_t rowBase = (size_t)(d * 16u + sender) * 16u;
        for (uint k = 0u; k < safeTopK; ++k) {
            const int rawTok = candidates[d * 16u + k];
            if (rawTok < 0 || rawTok == 0x7fffffff || uint(rawTok) >= p.vocab) continue;
            float rawSc = refineTable[rowBase + k];
            if (!qw_is_finite_bits(rawSc)) continue;
            if (effScale != 1.0f) rawSc *= effScale;
            if (p.softcap > 0.0f) rawSc = p.softcap * precise::tanh(clamp(rawSc / p.softcap, -15.0f, 15.0f));
            if (!qw_is_finite_bits(rawSc)) continue;
            const uint id = uint(rawTok);
            bool dup = false;
            for (uint j = 0u; j < n; ++j) {
                if (ids[j] == id) {
                    if (rawSc > vals[j]) { vals[j] = rawSc; origK[j] = k; }
                    dup = true;
                    break;
                }
            }
            if (!dup) { ids[n] = id; vals[n] = rawSc; origK[n] = k; ++n; }
        }
        float maxScore = 0.0f;
        uint keepN = 1u;
        if (n == 0u) {
            ids[0] = 0u; vals[0] = 1.0f; origK[0] = 0u;
        } else {
            for (uint i = 1u; i < n; ++i) {
                const uint keyId = ids[i], keyK = origK[i];
                const float keyV = vals[i];
                uint j = i;
                while (j > 0u && (vals[j - 1u] < keyV || (vals[j - 1u] == keyV && ids[j - 1u] > keyId))) {
                    ids[j] = ids[j - 1u]; vals[j] = vals[j - 1u]; origK[j] = origK[j - 1u];
                    --j;
                }
                ids[j] = keyId; vals[j] = keyV; origK[j] = keyK;
            }
            maxScore = vals[0];
            float sumP = 0.0f;
            for (uint i = 0u; i < n; ++i) {
                const float w = qw_safe_exp((vals[i] - maxScore) * invT);
                vals[i] = qw_is_finite_bits(w) ? w : 0.0f;
                sumP += vals[i];
            }
            if (!(sumP > 0.0f && qw_is_finite_bits(sumP))) {
                vals[0] = 1.0f; keepN = 1u;
            } else {
                const float invS = 1.0f / sumP;
                for (uint i = 0u; i < n; ++i) vals[i] *= invS;
                const uint effK = (p.filterTopK > 0u) ? min(n, p.filterTopK) : n;
                keepN = effK;
                if (p.filterTopP > 0.0f && p.filterTopP < 1.0f) {
                    float cum = 0.0f;
                    for (uint i = 0u; i < effK; ++i) {
                        cum += vals[i];
                        if (cum >= p.filterTopP) { keepN = i + 1u; break; }
                    }
                }
                float normMass = 0.0f;
                for (uint i = 0u; i < keepN; ++i) normMass += vals[i];
                if (normMass > 0.0f && qw_is_finite_bits(normMass)) {
                    const float invM = 1.0f / normMass;
                    for (uint i = 0u; i < keepN; ++i) vals[i] *= invM;
                } else {
                    vals[0] = 1.0f; keepN = 1u;
                }
            }
            for (uint i = 1u; i < keepN; ++i) {
                const uint keyId = ids[i], keyK = origK[i];
                const float keyP = vals[i];
                uint j = i;
                while (j > 0u && ids[j - 1u] > keyId) {
                    ids[j] = ids[j - 1u]; vals[j] = vals[j - 1u]; origK[j] = origK[j - 1u];
                    --j;
                }
                ids[j] = keyId; vals[j] = keyP; origK[j] = keyK;
            }
        }
        const float u = qw_philox_u24_offset(p.philoxBaseLo, p.philoxBaseHi, ulong(d), p.seedHi, p.seedLo);
        float cdf = 0.0f;
        uint chosenIdx = keepN - 1u;
        for (uint i = 0u; i < keepN; ++i) {
            cdf += vals[i];
            if (u < cdf) { chosenIdx = i; break; }
        }
        const uint chosen = ids[chosenIdx];
        sender = origK[chosenIdx];
        draftTokensOut[d] = int(chosen);
        QWSpecHeader hdr = {
            int(chosen), 0u, keepN, 0u, 1u,
            maxScore, 0.0f, 0.0f, 1.0f, -3.4e38f,
            safeTemp, p.filterTopK, p.filterTopP,
            int(chosen), 0.0f, 0u
        };
        proposalHeaders[d] = hdr;
        device uint* dstIds = proposalIds + (size_t)d * QW_SPEC_MAX_CAND;
        device float* dstProbs = proposalProbs + (size_t)d * QW_SPEC_MAX_CAND;
        for (uint i = 0u; i < keepN; ++i) { dstIds[i] = ids[i]; dstProbs[i] = vals[i]; }
    }
}
