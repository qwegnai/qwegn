// qwnorm_sandwich.metal — Fused plain sandwich post-RMSNorm + residual add +
// next pre-RMSNorm (+ optional FWHT-32) + per-group INT8 A8 activation quant.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "qw_dequant.metalh"
#include "qw_fastmath_safe.metalh"
#include "qw_vec_pack.metalh"
using namespace metal;

static inline float qwg_sandwich_tg_sum_256(float acc, uint ti, threadgroup float* sReduce) {
    const uint sg = ti >> 5u;
    const uint lane = ti & 31u;
    const float sgSum = simd_sum(acc);
    if (lane == 0u) sReduce[sg] = sgSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = (sg == 0u) ? simd_sum(lane < 8u ? sReduce[lane] : 0.0f) : 0.0f;
    if (ti == 0u) sReduce[0] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sReduce[0];
}

// flags: bit1=applyFwht32, bit2=postUnitOffset, bit3=preUnitOffset,
// bits[5:4]=groupMode (0=G64, 1=G128, 2=G256). Requires hidden % 256 == 0.
kernel void qwg_post_rmsnorm_sandwich_residual_a8_f16(
    device half*       residual     [[buffer(0)]],
    device const half* branch       [[buffer(1)]],
    device const half* postGamma    [[buffer(2)]],
    device const half* nextPreGamma [[buffer(3)]],
    device half*       nextOut      [[buffer(4)]],
    device int8_t*     Xq           [[buffer(5)]],
    device float*      Xsc          [[buffer(6)]],
    device float*      Xsum         [[buffer(7)]],
    constant uint&     rows         [[buffer(8)]],
    constant uint&     hidden       [[buffer(9)]],
    constant float&    postEps      [[buffer(10)]],
    constant float&    preEps       [[buffer(11)]],
    constant uint&     flags        [[buffer(12)]],
    uint tg [[threadgroup_position_in_grid]],
    uint ti [[thread_index_in_threadgroup]]) {
    if (tg >= rows) return;
    threadgroup float sReduce1[8];
    threadgroup float sReduce2[8];
    const uint lane = ti & 31u;
    const bool doFwht = (flags & 2u) != 0u;
    const float postOff = ((flags & 4u) != 0u) ? 1.0f : 0.0f;
    const float preOff = ((flags & 8u) != 0u) ? 1.0f : 0.0f;
    const uint groupMode = (flags >> 4u) & 3u;
    const uint hiddenU4 = hidden >> 3u;

    device uint4* rr4 = (device uint4*)(residual + size_t(tg) * hidden);
    device const uint4* br4 = (device const uint4*)(branch + size_t(tg) * hidden);
    device const uint4* pg4 = (device const uint4*)postGamma;
    device const uint4* ng4 = (device const uint4*)nextPreGamma;
    device uint4* yr4 = (device uint4*)(nextOut + size_t(tg) * hidden);
    device int8_t* xqRow = Xq + size_t(tg) * hidden;

    float acc1 = 0.0f;
    for (uint u = ti; u < hiddenU4; u += 256u) {
        const QWH8 bv = qwg_u4_to_h8(br4[u]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = float(bv.v[i]);
            acc1 += v * v;
        }
    }
    const float rstdPost = rsqrt(qwg_sandwich_tg_sum_256(acc1, ti, sReduce1) / float(hidden) + postEps);

    float acc2 = 0.0f;
    for (uint u = ti; u < hiddenU4; u += 256u) {
        const QWH8 bv = qwg_u4_to_h8(br4[u]);
        const QWH8 rv = qwg_u4_to_h8(rr4[u]);
        const QWH8 gv = qwg_u4_to_h8(pg4[u]);
        QWH8 ov;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float normed = float(bv.v[i]) * rstdPost * (float(gv.v[i]) + postOff);
            const half rNew = half(float(rv.v[i]) + normed);
            ov.v[i] = rNew;
            const float rf = float(rNew);
            acc2 += rf * rf;
        }
        rr4[u] = qwg_h8_to_u4(ov);
    }
    const float rstdPre = rsqrt(qwg_sandwich_tg_sum_256(acc2, ti, sReduce2) / float(hidden) + preEps);

    for (uint base = 0u; base < hiddenU4; base += 256u) {
        const uint u = base + ti;
        if (u >= hiddenU4) break;
        const QWH8 rv = qwg_u4_to_h8(rr4[u]);
        const QWH8 gv = qwg_u4_to_h8(ng4[u]);
        float f[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            f[i] = float(rv.v[i]) * rstdPre * (float(gv.v[i]) + preOff);
        }
        QWH8 ov;
        if (doFwht) {
            fwht32_f32_to_h8(f, ov.v, lane);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) ov.v[i] = half(f[i]);
        }
        yr4[u] = qwg_h8_to_u4(ov);

        float h[8];
        float localMax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            h[i] = float(ov.v[i]);
            localMax = fmax(localMax, qw_finite_abs(h[i]));
        }
        float grpMax = localMax;
        if (groupMode == 0u) {
            grpMax = fmax(grpMax, simd_shuffle_xor(grpMax, ushort(4)));
            grpMax = fmax(grpMax, simd_shuffle_xor(grpMax, ushort(2)));
            grpMax = fmax(grpMax, simd_shuffle_xor(grpMax, ushort(1)));
        } else if (groupMode == 1u) {
            grpMax = fmax(grpMax, simd_shuffle_xor(grpMax, ushort(8)));
            grpMax = fmax(grpMax, simd_shuffle_xor(grpMax, ushort(4)));
            grpMax = fmax(grpMax, simd_shuffle_xor(grpMax, ushort(2)));
            grpMax = fmax(grpMax, simd_shuffle_xor(grpMax, ushort(1)));
        } else {
            grpMax = simd_max(grpMax);
        }
        const float sc = float(half(fmax(grpMax / 127.0f, 5.96046448e-8f)));
        const float invSc = 1.0f / sc;
        char4 q0, q1;
        q0.x = qw_q8_quant_rint_i8(h[0], invSc);
        q0.y = qw_q8_quant_rint_i8(h[1], invSc);
        q0.z = qw_q8_quant_rint_i8(h[2], invSc);
        q0.w = qw_q8_quant_rint_i8(h[3], invSc);
        q1.x = qw_q8_quant_rint_i8(h[4], invSc);
        q1.y = qw_q8_quant_rint_i8(h[5], invSc);
        q1.z = qw_q8_quant_rint_i8(h[6], invSc);
        q1.w = qw_q8_quant_rint_i8(h[7], invSc);
        const uint k0 = u << 3u;
        *(device char4*)(xqRow + k0) = q0;
        *(device char4*)(xqRow + k0 + 4u) = q1;

        int grpSum = int(q0.x) + int(q0.y) + int(q0.z) + int(q0.w)
                   + int(q1.x) + int(q1.y) + int(q1.z) + int(q1.w);
        uint g;
        bool isLeader;
        if (groupMode == 0u) {
            grpSum += simd_shuffle_xor(grpSum, ushort(4));
            grpSum += simd_shuffle_xor(grpSum, ushort(2));
            grpSum += simd_shuffle_xor(grpSum, ushort(1));
            g = u >> 3u;
            isLeader = (lane & 7u) == 0u;
        } else if (groupMode == 1u) {
            grpSum += simd_shuffle_xor(grpSum, ushort(8));
            grpSum += simd_shuffle_xor(grpSum, ushort(4));
            grpSum += simd_shuffle_xor(grpSum, ushort(2));
            grpSum += simd_shuffle_xor(grpSum, ushort(1));
            g = u >> 4u;
            isLeader = (lane & 15u) == 0u;
        } else {
            grpSum = simd_sum(grpSum);
            g = u >> 5u;
            isLeader = (lane == 0u);
        }
        if (isLeader) {
            const size_t gmIdx = size_t(g) * rows + tg;
            Xsc[gmIdx] = sc;
            Xsum[gmIdx] = float(grpSum);
        }
    }
}
