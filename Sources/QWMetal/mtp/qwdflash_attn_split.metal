// qwdflash_attn_split.metal — Split-KV and Metal 4 NAX attention for DFlash 2 / DSpine.
// Supports D=128 (NAX + scalar) and D=256 (scalar) with unified base-2 log combine + FWHT32.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_dflash_fwht.metalh"
using namespace metal;

constant bool FC_DRAFTER_ROTATED [[function_constant(236)]];

// Combine Split-KV base-2 partials [M, qHeads, splits, D] -> half [M, qHeads, D] (+ optional FWHT32).
// Grid = (M * qHeads, 1, 1), threadsPerThreadgroup = (32, 1, 1).
kernel void qwg_dflash_attn_combine(
        device const float*  partO   [[buffer(0)]],
        device const float2* partML  [[buffer(1)]],
        device half*         out     [[buffer(2)]],
        constant uint&       M       [[buffer(3)]],
        constant uint&       qHeads  [[buffer(4)]],
        constant uint&       splits  [[buffer(5)]],
        constant uint&       headDim [[buffer(6)]],
        uint tg   [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint total = M * qHeads;
    if (tg >= total || splits == 0u) return;
    const uint chunks = min(8u, headDim >> 5u);
    const size_t mlBase = size_t(tg) * splits;
    float mMax = -1e30f;
    for (uint z = 0u; z < splits; ++z) {
        const float2 ml = partML[mlBase + z];
        if (ml.y > 0.0f) mMax = max(mMax, ml.x);
    }
    float lSum = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint z = 0u; z < splits; ++z) {
        const float2 ml = partML[mlBase + z];
        if (ml.y > 0.0f) {
            const float alpha = fast::exp2(ml.x - mMax);
            lSum += ml.y * alpha;
            const size_t pBase = (mlBase + z) * headDim + lane;
            for (uint i = 0u; i < chunks; ++i) {
                acc[i] = fma(alpha, partO[pBase + i * 32u], acc[i]);
            }
        }
    }
    const float invL = (lSum > 0.0f) ? (1.0f / lSum) : 0.0f;
    device half* dst = out + size_t(tg) * headDim;
    for (uint i = 0u; i < chunks; ++i) {
        half hi = half(acc[i] * invL);
        if (FC_DRAFTER_ROTATED) hi = dflash_simd_fwht32_always(hi, lane);
        dst[lane + i * 32u] = hi;
    }
}

template <uint D>
static inline void qwg_dflash_attn_split_scalar_impl(
        device const half* qkvProp, device const half* kCache, device const half* vCache,
        device float* partO, device float2* partML,
        uint newOffset, uint M, uint maxCacheSize, uint isCausal,
        uint qHeads, uint kvHeads, uint splits, uint validStart,
        threadgroup half (&shK)[4][D], threadgroup half (&shV)[4][D],
        uint3 tg, uint tid) {
    constexpr uint CHUNKS = D / 32u;
    const uint sg = tid >> 5u, lane = tid & 31u, rTile = sg, c4 = lane * 4u;
    const uint kvh = tg.x, splitIdx = tg.z;
    if (kvh >= kvHeads || splitIdx >= splits) return;
    const uint gqaRatio = max(1u, qHeads / max(1u, kvHeads));
    const uint totalQ = gqaRatio * M, qIdxBase = tg.y * 4u, qIdx = qIdxBase + sg;
    const uint m = (gqaRatio > 0u) ? (qIdx / gqaRatio) : 0u;
    const uint qh = kvh * gqaRatio + (qIdx % gqaRatio);
    const bool validQ = (qIdx < totalQ) && (qh < qHeads);
    const uint qDim = qHeads * D, kvDim = kvHeads * D, qkvStride = qDim + 2u * kvDim;
    const float scale2 = rsqrt(float(D)) * 1.4426950408889634f;

    const uint absQ = newOffset + m;
    const uint myStartK = max(validStart, (absQ > maxCacheSize) ? (absQ - maxCacheSize) : 0u);
    const uint mMin = min(M > 0u ? (M - 1u) : 0u, qIdxBase / gqaRatio);
    const uint tgStartK = max(validStart, ((newOffset + mMin) > maxCacheSize) ? (newOffset + mMin - maxCacheSize) : 0u);
    const uint ctxTotal = (newOffset > tgStartK) ? (newOffset - tgStartK) : 0u;
    const uint chunk = (ctxTotal > 0u) ? ((((ctxTotal + splits - 1u) / splits) + 31u) & ~31u) : 0u;
    const uint sBegin = tgStartK + min(ctxTotal, splitIdx * chunk);
    const uint sEnd = (splitIdx + 1u == splits) ? newOffset : (tgStartK + min(ctxTotal, (splitIdx + 1u) * chunk));
    const bool doProp = (splitIdx + 1u == splits) && (M > 0u);
    if (sBegin >= sEnd && !doProp) {
        if (validQ && lane == 0u) partML[(size_t(m) * qHeads + qh) * splits + splitIdx] = float2(-1e30f, 0.0f);
        return;
    }

    float qv[CHUNKS];
    float ov[CHUNKS];
    #pragma unroll
    for (uint i = 0u; i < CHUNKS; ++i) { qv[i] = 0.0f; ov[i] = 0.0f; }
    if (validQ) {
        device const half* qp = qkvProp + size_t(m) * qkvStride + qh * D;
        #pragma unroll
        for (uint i = 0u; i < CHUNKS; ++i) qv[i] = float(qp[lane + i * 32u]) * scale2;
    }

    float maxLogit = -1e30f, lsum = 0.0f;
    bool hasLogit = false;
    for (uint t0 = sBegin; t0 < sEnd; t0 += 4u) {
        const uint kPosR = t0 + rTile;
        if (kPosR < sEnd && maxCacheSize > 0u) {
            const uint rSlot = kPosR % maxCacheSize;
            device const half* kBase = kCache + size_t(rSlot) * kvDim + kvh * D + c4;
            device const half* vBase = vCache + size_t(rSlot) * kvDim + kvh * D + c4;
            *(threadgroup half4*)(&shK[rTile][c4]) = *(device const half4*)kBase;
            *(threadgroup half4*)(&shV[rTile][c4]) = *(device const half4*)vBase;
            if constexpr (D == 256u) {
                *(threadgroup half4*)(&shK[rTile][c4 + 128u]) = *(device const half4*)(kBase + 128u);
                *(threadgroup half4*)(&shV[rTile][c4 + 128u]) = *(device const half4*)(vBase + 128u);
            }
        } else {
            *(threadgroup half4*)(&shK[rTile][c4]) = half4(0.0h);
            *(threadgroup half4*)(&shV[rTile][c4]) = half4(0.0h);
            if constexpr (D == 256u) {
                *(threadgroup half4*)(&shK[rTile][c4 + 128u]) = half4(0.0h);
                *(threadgroup half4*)(&shV[rTile][c4 + 128u]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (validQ) {
            float4 dot4;
            #pragma unroll
            for (uint u = 0u; u < 4u; ++u) {
                float dacc = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < CHUNKS; ++i) dacc = fma(qv[i], float(shK[u][lane + i * 32u]), dacc);
                dot4[u] = dacc;
            }
            float4 s4 = simd_sum(dot4);
            const bool v0 = (t0 + 0u >= myStartK) && (t0 + 0u < sEnd);
            const bool v1 = (t0 + 1u >= myStartK) && (t0 + 1u < sEnd);
            const bool v2 = (t0 + 2u >= myStartK) && (t0 + 2u < sEnd);
            const bool v3 = (t0 + 3u >= myStartK) && (t0 + 3u < sEnd);
            if (!v0) s4.x = -1e30f;
            if (!v1) s4.y = -1e30f;
            if (!v2) s4.z = -1e30f;
            if (!v3) s4.w = -1e30f;
            if (v0 || v1 || v2 || v3) {
                const float blkMax = max(max(s4.x, s4.y), max(s4.z, s4.w));
                const float newMax = hasLogit ? max(maxLogit, blkMax) : blkMax;
                const float corr = hasLogit ? fast::exp2(maxLogit - newMax) : 0.0f;
                const float4 p4 = float4(v0 ? fast::exp2(s4.x - newMax) : 0.0f,
                                         v1 ? fast::exp2(s4.y - newMax) : 0.0f,
                                         v2 ? fast::exp2(s4.z - newMax) : 0.0f,
                                         v3 ? fast::exp2(s4.w - newMax) : 0.0f);
                lsum = lsum * corr + (p4.x + p4.y + p4.z + p4.w);
                #pragma unroll
                for (uint i = 0u; i < CHUNKS; ++i) ov[i] *= corr;
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    const float pu = p4[u];
                    #pragma unroll
                    for (uint i = 0u; i < CHUNKS; ++i) ov[i] = fma(pu, float(shV[u][lane + i * 32u]), ov[i]);
                }
                maxLogit = newMax;
                hasLogit = true;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (doProp) {
        const uint myPLimit = (isCausal != 0u) ? (m + 1u) : M;
        for (uint p0 = 0u; p0 < M; p0 += 4u) {
            const uint pIdxR = p0 + rTile;
            if (pIdxR < M) {
                device const half* pBase = qkvProp + size_t(pIdxR) * qkvStride + qDim + kvh * D + c4;
                *(threadgroup half4*)(&shK[rTile][c4]) = *(device const half4*)pBase;
                *(threadgroup half4*)(&shV[rTile][c4]) = *(device const half4*)(pBase + kvDim);
                if constexpr (D == 256u) {
                    *(threadgroup half4*)(&shK[rTile][c4 + 128u]) = *(device const half4*)(pBase + 128u);
                    *(threadgroup half4*)(&shV[rTile][c4 + 128u]) = *(device const half4*)(pBase + kvDim + 128u);
                }
            } else {
                *(threadgroup half4*)(&shK[rTile][c4]) = half4(0.0h);
                *(threadgroup half4*)(&shV[rTile][c4]) = half4(0.0h);
                if constexpr (D == 256u) {
                    *(threadgroup half4*)(&shK[rTile][c4 + 128u]) = half4(0.0h);
                    *(threadgroup half4*)(&shV[rTile][c4 + 128u]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (validQ) {
                float4 dot4;
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    float dacc = 0.0f;
                    #pragma unroll
                    for (uint i = 0u; i < CHUNKS; ++i) dacc = fma(qv[i], float(shK[u][lane + i * 32u]), dacc);
                    dot4[u] = dacc;
                }
                float4 s4 = simd_sum(dot4);
                const bool v0 = (p0 + 0u < myPLimit), v1 = (p0 + 1u < myPLimit);
                const bool v2 = (p0 + 2u < myPLimit), v3 = (p0 + 3u < myPLimit);
                if (!v0) s4.x = -1e30f;
                if (!v1) s4.y = -1e30f;
                if (!v2) s4.z = -1e30f;
                if (!v3) s4.w = -1e30f;
                if (v0 || v1 || v2 || v3) {
                    const float blkMax = max(max(s4.x, s4.y), max(s4.z, s4.w));
                    const float newMax = hasLogit ? max(maxLogit, blkMax) : blkMax;
                    const float corr = hasLogit ? fast::exp2(maxLogit - newMax) : 0.0f;
                    const float4 p4 = float4(v0 ? fast::exp2(s4.x - newMax) : 0.0f,
                                             v1 ? fast::exp2(s4.y - newMax) : 0.0f,
                                             v2 ? fast::exp2(s4.z - newMax) : 0.0f,
                                             v3 ? fast::exp2(s4.w - newMax) : 0.0f);
                    lsum = lsum * corr + (p4.x + p4.y + p4.z + p4.w);
                    #pragma unroll
                    for (uint i = 0u; i < CHUNKS; ++i) ov[i] *= corr;
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) {
                        const float pu = p4[u];
                        #pragma unroll
                        for (uint i = 0u; i < CHUNKS; ++i) ov[i] = fma(pu, float(shV[u][lane + i * 32u]), ov[i]);
                    }
                    maxLogit = newMax;
                    hasLogit = true;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!validQ) return;
    const size_t qSlot = size_t(m) * qHeads + qh;
    if (lane == 0u) partML[qSlot * splits + splitIdx] = (hasLogit && lsum > 0.0f) ? float2(maxLogit, lsum) : float2(-1e30f, 0.0f);
    if (hasLogit && lsum > 0.0f) {
        device float* dst = partO + (qSlot * splits + splitIdx) * D;
        #pragma unroll
        for (uint i = 0u; i < CHUNKS; ++i) dst[lane + i * 32u] = ov[i];
    }
}

kernel void qwg_dflash_attn_split(
        device const half* qkvProp [[buffer(0)]], device const half* kCache [[buffer(1)]],
        device const half* vCache  [[buffer(2)]], device float* partO       [[buffer(3)]],
        device float2* partML      [[buffer(4)]], constant uint& newOffset  [[buffer(5)]],
        constant uint& M           [[buffer(6)]], constant uint& maxCache   [[buffer(7)]],
        constant uint& isCausal    [[buffer(8)]], constant uint& qHeads     [[buffer(9)]],
        constant uint& kvHeads     [[buffer(10)]], constant uint& splits    [[buffer(11)]],
        constant uint& validStart  [[buffer(12)]],
        uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half shK[4][128];
    threadgroup half shV[4][128];
    qwg_dflash_attn_split_scalar_impl<128u>(qkvProp, kCache, vCache, partO, partML,
                                            newOffset, M, maxCache, isCausal, qHeads, kvHeads, splits, validStart,
                                            shK, shV, tg, tid);
}

kernel void qwg_dflash_attn_split_d256(
        device const half* qkvProp [[buffer(0)]], device const half* kCache [[buffer(1)]],
        device const half* vCache  [[buffer(2)]], device float* partO       [[buffer(3)]],
        device float2* partML      [[buffer(4)]], constant uint& newOffset  [[buffer(5)]],
        constant uint& M           [[buffer(6)]], constant uint& maxCache   [[buffer(7)]],
        constant uint& isCausal    [[buffer(8)]], constant uint& qHeads     [[buffer(9)]],
        constant uint& kvHeads     [[buffer(10)]], constant uint& splits    [[buffer(11)]],
        constant uint& validStart  [[buffer(12)]],
        uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half shK[4][256];
    threadgroup half shV[4][256];
    qwg_dflash_attn_split_scalar_impl<256u>(qkvProp, kCache, vCache, partO, partML,
                                            newOffset, M, maxCache, isCausal, qHeads, kvHeads, splits, validStart,
                                            shK, shV, tg, tid);
}

#if !defined(QW_DISABLE_NAX)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "NAX cooperative_tensor kernels require -mmacosx-version-min=26.2 or newer (Apple MPP operand_index ABI)."
#endif

METAL_FUNC void qwg_dflash_apply_tile_softmax_and_pv(
    uint fcol,
    thread vec<float, 8> (&s)[2],
    bool okMask[2][2][4],
    device const half* vPtr0, device const half* vPtr1,
    device const half* vPtr2, device const half* vPtr3,
    thread float (&max_s)[2], thread float (&sum_s)[2], thread bool (&has_valid)[2],
    thread vec<float, 8> (&of0)[2], thread vec<float, 8> (&of1)[2],
    thread vec<float, 8> (&of2)[2], thread vec<float, 8> (&of3)[2]
) {
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    using pa_t = metal::remove_addrspace_t<decltype(pv_op.template get_left_input_cooperative_tensor<half, half, float>())>;
    using vb_t = metal::remove_addrspace_t<decltype(pv_op.template get_right_input_cooperative_tensor<half, half, float>())>;
    constexpr float scale2 = 0.08838834764831845f * 1.4426950408889634f;
    float factor[2];
    #pragma unroll
    for (short i = 0; i < 2; ++i) {
        float m = -1e30f;
        bool any_local = false;
        #pragma unroll
        for (short f = 0; f < 2; ++f) {
            #pragma unroll
            for (short j = 0; j < 4; ++j) {
                if (okMask[i][f][j]) {
                    const float v = s[f][4 * i + j] * scale2;
                    s[f][4 * i + j] = v;
                    m = max(m, v);
                    any_local = true;
                } else {
                    s[f][4 * i + j] = -1e30f;
                }
            }
        }
        m = max(m, simd_shuffle_xor(m, ushort(1)));
        m = max(m, simd_shuffle_xor(m, ushort(8)));
        uint any_ok = any_local ? 1u : 0u;
        any_ok |= simd_shuffle_xor(any_ok, ushort(1));
        any_ok |= simd_shuffle_xor(any_ok, ushort(8));
        if (any_ok != 0u) {
            const float new_max = has_valid[i] ? max(max_s[i], m) : m;
            float rs = 0.0f;
            #pragma unroll
            for (short f = 0; f < 2; ++f) {
                #pragma unroll
                for (short j = 0; j < 4; ++j) {
                    const float p = okMask[i][f][j] ? fast::exp2(s[f][4 * i + j] - new_max) : 0.0f;
                    s[f][4 * i + j] = p;
                    rs += p;
                }
            }
            rs += simd_shuffle_xor(rs, ushort(1));
            rs += simd_shuffle_xor(rs, ushort(8));
            factor[i] = has_valid[i] ? fast::exp2(max_s[i] - new_max) : 0.0f;
            max_s[i] = new_max;
            sum_s[i] = sum_s[i] * factor[i] + rs;
            has_valid[i] = true;
        } else {
            factor[i] = 1.0f;
            #pragma unroll
            for (short f = 0; f < 2; ++f) {
                #pragma unroll
                for (short j = 0; j < 4; ++j) s[f][4 * i + j] = 0.0f;
            }
        }
    }
    if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
        #pragma unroll
        for (short h = 0; h < 2; ++h) {
            #pragma unroll
            for (short j = 0; j < 4; ++j) {
                of0[h][j] *= factor[0]; of0[h][4 + j] *= factor[1];
                of1[h][j] *= factor[0]; of1[h][4 + j] *= factor[1];
                of2[h][j] *= factor[0]; of2[h][4 + j] *= factor[1];
                of3[h][j] *= factor[0]; of3[h][4 + j] *= factor[1];
            }
        }
    }
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<half, half, float>();
    #pragma unroll
    for (short i = 0; i < 8; ++i) {
        pa_ct[i]     = half(s[0][i]);
        pa_ct[8 + i] = half(s[1][i]);
    }
    #pragma unroll
    for (short jj = 0; jj < 4; ++jj) {
        auto vb_ct = pv_op.template get_right_input_cooperative_tensor<half, half, float>();
        auto oc = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
        const uint d0 = fcol + uint(32 * jj);
        const vec<half, 8> ra = vPtr0 ? *(device const vec<half, 8>*)(vPtr0 + d0) : vec<half, 8>(0.0h);
        const vec<half, 8> rb = vPtr1 ? *(device const vec<half, 8>*)(vPtr1 + d0) : vec<half, 8>(0.0h);
        const vec<half, 8> rc = vPtr2 ? *(device const vec<half, 8>*)(vPtr2 + d0) : vec<half, 8>(0.0h);
        const vec<half, 8> rd = vPtr3 ? *(device const vec<half, 8>*)(vPtr3 + d0) : vec<half, 8>(0.0h);
        #pragma unroll
        for (short j = 0; j < 4; ++j) {
            vb_ct[j] = ra[j]; vb_ct[4 + j] = rb[j]; vb_ct[8 + j] = ra[4 + j]; vb_ct[12 + j] = rb[4 + j];
            vb_ct[16 + j] = rc[j]; vb_ct[20 + j] = rd[j]; vb_ct[24 + j] = rc[4 + j]; vb_ct[28 + j] = rd[4 + j];
        }
        #pragma unroll
        for (short e = 0; e < 8; ++e) {
            oc[e]     = (jj == 0) ? of0[0][e] : ((jj == 1) ? of1[0][e] : ((jj == 2) ? of2[0][e] : of3[0][e]));
            oc[8 + e] = (jj == 0) ? of0[1][e] : ((jj == 1) ? of1[1][e] : ((jj == 2) ? of2[1][e] : of3[1][e]));
        }
        pv_op.run(pa_ct, vb_ct, oc);
        #pragma unroll
        for (short e = 0; e < 8; ++e) {
            if (jj == 0)      { of0[0][e] = oc[e]; of0[1][e] = oc[8 + e]; }
            else if (jj == 1) { of1[0][e] = oc[e]; of1[1][e] = oc[8 + e]; }
            else if (jj == 2) { of2[0][e] = oc[e]; of2[1][e] = oc[8 + e]; }
            else              { of3[0][e] = oc[e]; of3[1][e] = oc[8 + e]; }
        }
    }
}

// Metal 4 NAX 1-simdgroup (0 TG mem, 0 barriers) Split-KV D=128 DFlash2 / DSpine attention.
// Grid = (kvHeads, (gqaRatio * M + 15) / 16, splits), threadsPerThreadgroup = (32, 1, 1).
kernel void qwg_dflash_attn_nax_split_d128(
        device const half* qkvProp [[buffer(0)]], device const half* kCache [[buffer(1)]],
        device const half* vCache  [[buffer(2)]], device float* partO       [[buffer(3)]],
        device float2* partML      [[buffer(4)]], constant uint& newOffset  [[buffer(5)]],
        constant uint& M           [[buffer(6)]], constant uint& maxCache   [[buffer(7)]],
        constant uint& isCausal    [[buffer(8)]], constant uint& qHeads     [[buffer(9)]],
        constant uint& kvHeads     [[buffer(10)]], constant uint& splits    [[buffer(11)]],
        constant uint& validStart  [[buffer(12)]],
        uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint D = 128u;
    const uint kvh = tg.x, splitIdx = tg.z;
    if (kvh >= kvHeads || splitIdx >= splits) return;
    const uint gqaRatio = max(1u, qHeads / max(1u, kvHeads));
    const uint totalQ = gqaRatio * M, qIdxBase = tg.y * 16u;
    if (qIdxBase >= totalQ) return;

    const short qid = short(lane >> 2u);
    const short fm = (qid & 4) | (short(lane >> 1u) & 3);
    const short fn = ((qid & 2) | short(lane & 1u)) * 4;
    const uint fcol = uint(2 * fn);

    bool r_ok[2];
    uint m_row[2], qh_row[2], myStartK[2], myPLimit[2];
    #pragma unroll
    for (short i = 0; i < 2; ++i) {
        const uint qIdx = qIdxBase + uint(fm + 8 * i);
        bool ok = qIdx < totalQ;
        const uint mr = ok ? (qIdx / gqaRatio) : 0u;
        const uint qhr = ok ? (kvh * gqaRatio + (qIdx % gqaRatio)) : 0u;
        if (qhr >= qHeads) ok = false;
        r_ok[i] = ok;
        m_row[i] = mr;
        qh_row[i] = qhr;
        myStartK[i] = max(validStart, ((newOffset + mr) > maxCache) ? (newOffset + mr - maxCache) : 0u);
        myPLimit[i] = (isCausal != 0u) ? (mr + 1u) : M;
    }

    const uint mMin = min(M > 0u ? (M - 1u) : 0u, qIdxBase / gqaRatio);
    const uint tgStartK = max(validStart, ((newOffset + mMin) > maxCache) ? (newOffset + mMin - maxCache) : 0u);
    const uint ctxTotal = (newOffset > tgStartK) ? (newOffset - tgStartK) : 0u;
    const uint chunk = (ctxTotal > 0u) ? ((((ctxTotal + splits - 1u) / splits) + 31u) & ~31u) : 0u;
    const uint sBegin = tgStartK + min(ctxTotal, splitIdx * chunk);
    const uint sEnd = (splitIdx + 1u == splits) ? newOffset : (tgStartK + min(ctxTotal, (splitIdx + 1u) * chunk));
    const bool doProp = (splitIdx + 1u == splits) && (M > 0u);
    if (sBegin >= sEnd && !doProp) {
        if (fn == 0) {
            if (r_ok[0]) partML[(size_t(m_row[0]) * qHeads + qh_row[0]) * splits + splitIdx] = float2(-1e30f, 0.0f);
            if (r_ok[1]) partML[(size_t(m_row[1]) * qHeads + qh_row[1]) * splits + splitIdx] = float2(-1e30f, 0.0f);
        }
        return;
    }

    const uint qDim = qHeads * D, kvDim = kvHeads * D, qkvStride = qDim + 2u * kvDim;
    device const half* qp0 = r_ok[0] ? (qkvProp + size_t(m_row[0]) * qkvStride + qh_row[0] * D) : nullptr;
    device const half* qp1 = r_ok[1] ? (qkvProp + size_t(m_row[1]) * qkvStride + qh_row[1] * D) : nullptr;

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    using qa_t = metal::remove_addrspace_t<decltype(qk_op.template get_left_input_cooperative_tensor<half, half, float>())>;
    using kb_t = metal::remove_addrspace_t<decltype(qk_op.template get_right_input_cooperative_tensor<half, half, float>())>;

    vec<float, 8> of0[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> of1[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> of2[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> of3[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};

    float max_s[2] = {-1e30f, -1e30f};
    float sum_s[2] = {0.0f, 0.0f};
    bool has_valid[2] = {false, false};

    const bool isPow2Cache = (maxCache > 0u) && ((maxCache & (maxCache - 1u)) == 0u);
    const uint cacheMask = maxCache - 1u;
    const uint maxMyStartK = max(myStartK[0], myStartK[1]);
    for (uint t0 = sBegin; t0 < sEnd; t0 += 32u) {
        const uint kPos[4] = { t0 + uint(fm), t0 + uint(fm + 8), t0 + 16u + uint(fm), t0 + 16u + uint(fm + 8) };
        const bool fullInterior = (t0 >= maxMyStartK) && (t0 + 32u <= sEnd) && (maxCache > 0u);
        device const half* kPtr[4];
        device const half* vPtr[4];
        if (fullInterior) {
            #pragma unroll
            for (short r = 0; r < 4; ++r) {
                const uint slot = isPow2Cache ? (kPos[r] & cacheMask) : (kPos[r] % maxCache);
                const size_t off = size_t(slot) * kvDim + kvh * D;
                kPtr[r] = kCache + off;
                vPtr[r] = vCache + off;
            }
        } else {
            #pragma unroll
            for (short r = 0; r < 4; ++r) {
                if (kPos[r] < sEnd && maxCache > 0u) {
                    const uint slot = isPow2Cache ? (kPos[r] & cacheMask) : (kPos[r] % maxCache);
                    const size_t off = size_t(slot) * kvDim + kvh * D;
                    kPtr[r] = kCache + off;
                    vPtr[r] = vCache + off;
                } else {
                    kPtr[r] = nullptr;
                    vPtr[r] = nullptr;
                }
            }
        }
        vec<float, 8> s[2];
        {
            auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
            #pragma unroll
            for (short i = 0; i < 16; ++i) s_ct[i] = 0.0f;
            #pragma unroll
            for (short jj = 0; jj < 4; ++jj) {
                auto qa_ct = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
                auto kb_ct = qk_op.template get_right_input_cooperative_tensor<half, half, float>();
                const uint d0 = fcol + uint(32 * jj);
                const vec<half, 8> qa = qp0 ? *(device const vec<half, 8>*)(qp0 + d0) : vec<half, 8>(0.0h);
                const vec<half, 8> qb = qp1 ? *(device const vec<half, 8>*)(qp1 + d0) : vec<half, 8>(0.0h);
                const vec<half, 8> a0 = kPtr[0] ? *(device const vec<half, 8>*)(kPtr[0] + d0) : vec<half, 8>(0.0h);
                const vec<half, 8> a1 = kPtr[1] ? *(device const vec<half, 8>*)(kPtr[1] + d0) : vec<half, 8>(0.0h);
                const vec<half, 8> a2 = kPtr[2] ? *(device const vec<half, 8>*)(kPtr[2] + d0) : vec<half, 8>(0.0h);
                const vec<half, 8> a3 = kPtr[3] ? *(device const vec<half, 8>*)(kPtr[3] + d0) : vec<half, 8>(0.0h);
                #pragma unroll
                for (short j = 0; j < 4; ++j) {
                    qa_ct[j] = qa[j]; qa_ct[4 + j] = qb[j]; qa_ct[8 + j] = qa[4 + j]; qa_ct[12 + j] = qb[4 + j];
                    kb_ct[j] = a0[j]; kb_ct[4 + j] = a1[j]; kb_ct[8 + j] = a2[j]; kb_ct[12 + j] = a3[j];
                    kb_ct[16 + j] = a0[4 + j]; kb_ct[20 + j] = a1[4 + j]; kb_ct[24 + j] = a2[4 + j]; kb_ct[28 + j] = a3[4 + j];
                }
                qk_op.run(qa_ct, kb_ct, s_ct);
            }
            #pragma unroll
            for (short i = 0; i < 8; ++i) { s[0][i] = s_ct[i]; s[1][i] = s_ct[8 + i]; }
        }
        bool okMask[2][2][4];
        if (fullInterior) {
            #pragma unroll
            for (short i = 0; i < 2; ++i)
                #pragma unroll
                for (short f = 0; f < 2; ++f)
                    #pragma unroll
                    for (short j = 0; j < 4; ++j) okMask[i][f][j] = true;
        } else {
            #pragma unroll
            for (short i = 0; i < 2; ++i) {
                #pragma unroll
                for (short f = 0; f < 2; ++f) {
                    #pragma unroll
                    for (short j = 0; j < 4; ++j) {
                        const uint kCol = t0 + 16u * uint(f) + uint(fn) + uint(j);
                        okMask[i][f][j] = (kCol >= myStartK[i]) && (kCol < sEnd);
                    }
                }
            }
        }
        qwg_dflash_apply_tile_softmax_and_pv(fcol, s, okMask, vPtr[0], vPtr[1], vPtr[2], vPtr[3],
                                             max_s, sum_s, has_valid, of0, of1, of2, of3);
    }

    if (doProp) {
        for (uint p0 = 0u; p0 < M; p0 += 32u) {
            const uint pPos[4] = { p0 + uint(fm), p0 + uint(fm + 8), p0 + 16u + uint(fm), p0 + 16u + uint(fm + 8) };
            device const half* kPtr[4];
            device const half* vPtr[4];
            #pragma unroll
            for (short r = 0; r < 4; ++r) {
                if (pPos[r] < M) {
                    device const half* base = qkvProp + size_t(pPos[r]) * qkvStride + qDim + kvh * D;
                    kPtr[r] = base;
                    vPtr[r] = base + kvDim;
                } else {
                    kPtr[r] = nullptr;
                    vPtr[r] = nullptr;
                }
            }
            vec<float, 8> s[2];
            {
                auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
                #pragma unroll
                for (short i = 0; i < 16; ++i) s_ct[i] = 0.0f;
                #pragma unroll
                for (short jj = 0; jj < 4; ++jj) {
                    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
                    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<half, half, float>();
                    const uint d0 = fcol + uint(32 * jj);
                    const vec<half, 8> qa = qp0 ? *(device const vec<half, 8>*)(qp0 + d0) : vec<half, 8>(0.0h);
                    const vec<half, 8> qb = qp1 ? *(device const vec<half, 8>*)(qp1 + d0) : vec<half, 8>(0.0h);
                    const vec<half, 8> a0 = kPtr[0] ? *(device const vec<half, 8>*)(kPtr[0] + d0) : vec<half, 8>(0.0h);
                    const vec<half, 8> a1 = kPtr[1] ? *(device const vec<half, 8>*)(kPtr[1] + d0) : vec<half, 8>(0.0h);
                    const vec<half, 8> a2 = kPtr[2] ? *(device const vec<half, 8>*)(kPtr[2] + d0) : vec<half, 8>(0.0h);
                    const vec<half, 8> a3 = kPtr[3] ? *(device const vec<half, 8>*)(kPtr[3] + d0) : vec<half, 8>(0.0h);
                    #pragma unroll
                    for (short j = 0; j < 4; ++j) {
                        qa_ct[j] = qa[j]; qa_ct[4 + j] = qb[j]; qa_ct[8 + j] = qa[4 + j]; qa_ct[12 + j] = qb[4 + j];
                        kb_ct[j] = a0[j]; kb_ct[4 + j] = a1[j]; kb_ct[8 + j] = a2[j]; kb_ct[12 + j] = a3[j];
                        kb_ct[16 + j] = a0[4 + j]; kb_ct[20 + j] = a1[4 + j]; kb_ct[24 + j] = a2[4 + j]; kb_ct[28 + j] = a3[4 + j];
                    }
                    qk_op.run(qa_ct, kb_ct, s_ct);
                }
                #pragma unroll
                for (short i = 0; i < 8; ++i) { s[0][i] = s_ct[i]; s[1][i] = s_ct[8 + i]; }
            }
            bool okMask[2][2][4];
            #pragma unroll
            for (short i = 0; i < 2; ++i) {
                #pragma unroll
                for (short f = 0; f < 2; ++f) {
                    #pragma unroll
                    for (short j = 0; j < 4; ++j) {
                        const uint pCol = p0 + 16u * uint(f) + uint(fn) + uint(j);
                        okMask[i][f][j] = (pCol < myPLimit[i]);
                    }
                }
            }
            qwg_dflash_apply_tile_softmax_and_pv(fcol, s, okMask, vPtr[0], vPtr[1], vPtr[2], vPtr[3],
                                                 max_s, sum_s, has_valid, of0, of1, of2, of3);
        }
    }

    #pragma unroll
    for (short i = 0; i < 2; ++i) {
        if (!r_ok[i]) continue;
        const size_t qSlot = size_t(m_row[i]) * qHeads + qh_row[i];
        const bool nonEmpty = has_valid[i] && (sum_s[i] > 0.0f);
        if (fn == 0) partML[qSlot * splits + splitIdx] = nonEmpty ? float2(max_s[i], sum_s[i]) : float2(-1e30f, 0.0f);
        if (!nonEmpty) continue;
        const size_t outBase = (qSlot * splits + splitIdx) * D + fcol;
        #pragma unroll
        for (short jj = 0; jj < 4; ++jj) {
            const vec<float, 8> rLo = (jj == 0) ? of0[0] : ((jj == 1) ? of1[0] : ((jj == 2) ? of2[0] : of3[0]));
            const vec<float, 8> rHi = (jj == 0) ? of0[1] : ((jj == 1) ? of1[1] : ((jj == 2) ? of2[1] : of3[1]));
            float w[8];
            #pragma unroll
            for (short j = 0; j < 4; ++j) {
                w[j]     = rLo[4 * i + j];
                w[4 + j] = rHi[4 * i + j];
            }
            *(device float4*)(partO + outBase + uint(32 * jj))      = float4(w[0], w[1], w[2], w[3]);
            *(device float4*)(partO + outBase + uint(32 * jj) + 4u) = float4(w[4], w[5], w[6], w[7]);
        }
    }
}
#endif // !defined(QW_DISABLE_NAX)
