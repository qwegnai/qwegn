// qwattn_prep.metal — Grouped projection output prep for query, key, value, and gate.
// Per token the TG order is nh q-heads, nkv k-heads, nkv v-heads, nh gate-heads; 256 threads = head dims.
// q and k: per-head RMSNorm ((1 + weight) scale) then partial RoPE (first 64 dims, half-split). v and gate: copies.
// Supports KV cache modes: f32 (0), f16 (1), q8 (2), q4 (3); optional raw indexK f16 [T, 128] copy when ikOff > 0.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "include/qw_fastmath_safe.metalh"
#include "include/qw_geometry_constants.metalh"
using namespace metal;

template <uint KV_MODE>
inline void qwg_attn_prep_impl(device const float* src,
                               device const float* qNorm,
                               device const float* kNorm,
                               device const float* cosT,
                               device const float* sinT,
                               device float*       qOut,
                               device uchar*       kOut,
                               device uchar*       vOut,
                               device float*       gOut,
                               uint T, uint nh, uint nkv, uint rowStride,
                               uint kOff, uint vOff,
                               device half*        idxK,
                               uint ikOff,
                               device half*        kMeta,
                               device half*        vMeta,
                               threadgroup float*  partial,
                               threadgroup float*  sMax,
                               threadgroup float*  staged,
                               uint tg, uint d) {
    const uint D = QW_HEAD_DIM;
    const uint DI = QW_INDEX_HEAD_DIM;
    const uint ROT = QW_ROPE_DIMS;
    const uint HALF = ROT / 2u;
    const uint perTok = nh + 2u * nkv + nh;
    const uint t = tg / perTok;
    const uint r = tg - t * perTok;
    const uint role = (r < nh) ? 0u : (r < nh + nkv) ? 1u : (r < nh + 2u * nkv) ? 2u : 3u;
    const uint h = (role == 0u) ? r : (role == 1u) ? r - nh : (role == 2u) ? r - nh - nkv : r - nh - 2u * nkv;
    const size_t rowBase = (size_t)t * rowStride;
    const uint sg = d >> 5u, lane = d & 31u;
    if (role == 2u) {
        const float v = src[rowBase + vOff + h * D + d];
        const bool isRingIk = (ikOff & 0x80000000u) != 0u;
        const uint rawIkOff = isRingIk ? ((ikOff & 0x7FFFu) << 3u) : ikOff;
        if (rawIkOff > 0u && h == 0u) {
            const size_t idxRow = isRingIk
                ? size_t((((ikOff >> 15u) & 0x3FFFu) + t) & ((2048u << ((ikOff >> 29u) & 3u)) - 1u))
                : size_t(t);
            for (uint kd = d; kd < DI; kd += D) {
                idxK[idxRow * DI + kd] = half(src[rowBase + rawIkOff + kd]);
            }
        }
        const size_t seg = (size_t)t * nkv + h;
        if constexpr (KV_MODE == 0u) {
            ((device float*)vOut)[seg * D + d] = v;
        } else if constexpr (KV_MODE == 1u) {
            ((device half*)vOut)[seg * D + d] = half(v);
        } else if constexpr (KV_MODE == 2u) {
            const float sm = simd_max(qw_finite_abs(v));
            if (lane == 0u) partial[sg] = sm;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float mx = 0.0f;
            for (uint i = 0u; i < (D >> 5u); i++) mx = fmax(mx, partial[i]);
            const half sc16 = half(fmax(qw_q8_sanitize_max(mx) / 127.0f, 6.103515625e-5f));
            const float inv = (float(sc16) > 0.0f) ? (1.0f / float(sc16)) : 0.0f;
            ((device char*)vOut)[seg * D + d] = (char)(int)qw_q8_quant_f(v, inv);
            if (d == 0u) vMeta[seg] = sc16;
        } else if constexpr (KV_MODE == 3u) {
            const bool vFin = qw_is_finite_bits(v);
            const float smin = simd_min(vFin ? v : 1e30f), smax = simd_max(vFin ? v : -1e30f);
            if (lane == 0u) { partial[sg] = smin; sMax[sg] = smax; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint grpBase = (d >> 7u) * 4u;
            float mn = 1e30f, mx = -1e30f;
            for (uint i = 0u; i < 4u; i++) {
                mn = fmin(mn, partial[grpBase + i]);
                mx = fmax(mx, sMax[grpBase + i]);
            }
            qw_q4_sanitize_bounds(mn, mx);
            const half sc16 = half(fmax((mx - mn) / 15.0f, 6.103515625e-5f));
            const half mn16 = half(mn);
            const float inv = (float(sc16) > 0.0f) ? (1.0f / float(sc16)) : 0.0f;
            const uint q = qw_q4_quant_u4(v, float(mn16), inv);
            const uint qOdd = simd_shuffle_down(q, 1u);
            if ((d & 1u) == 0u) {
                vOut[seg * (D / 2u) + (d >> 1u)] = (uchar)(q | (qOdd << 4u));
            }
            if ((d & 127u) == 0u) {
                const size_t mIdx = (seg * 2u + (d >> 7u)) * 2u;
                vMeta[mIdx] = sc16;
                vMeta[mIdx + 1u] = mn16;
            }
        }
        return;
    }
    if (role == 3u) {
        gOut[((size_t)t * nh + h) * D + d] = src[rowBase + h * 2u * D + D + d];
        return;
    }
    const float x = (role == 0u) ? src[rowBase + h * 2u * D + d] : src[rowBase + kOff + h * D + d];
    device const float* w = (role == 0u) ? qNorm : kNorm;
    const float ss = simd_sum(x * x);
    if (lane == 0u) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0u; i < (D >> 5u); i++) total += partial[i];
    const float inv = rsqrt(total / float(D) + QW_RMS_EPS);
    staged[d] = x * inv * (1.0f + w[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float o = staged[d];
    if (d < ROT) {
        const float rot = (d < HALF) ? -staged[d + HALF] : staged[d - HALF];
        o = staged[d] * cosT[t * ROT + d] + rot * sinT[t * ROT + d];
    }
    if (role == 0u) {
        qOut[((size_t)t * nh + h) * D + d] = o;
        return;
    }
    const size_t seg = (size_t)t * nkv + h;
    if constexpr (KV_MODE == 0u) {
        ((device float*)kOut)[seg * D + d] = o;
    } else if constexpr (KV_MODE == 1u) {
        ((device half*)kOut)[seg * D + d] = half(o);
    } else if constexpr (KV_MODE == 2u) {
        const float sm = simd_max(qw_finite_abs(o));
        if (lane == 0u) partial[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mx = 0.0f;
        for (uint i = 0u; i < (D >> 5u); i++) mx = fmax(mx, partial[i]);
        const half sc16 = half(fmax(qw_q8_sanitize_max(mx) / 127.0f, 6.103515625e-5f));
        const float qinv = (float(sc16) > 0.0f) ? (1.0f / float(sc16)) : 0.0f;
        ((device char*)kOut)[seg * D + d] = (char)(int)qw_q8_quant_f(o, qinv);
        if (d == 0u) kMeta[seg] = sc16;
    } else if constexpr (KV_MODE == 3u) {
        const bool oFin = qw_is_finite_bits(o);
        const float smin = simd_min(oFin ? o : 1e30f), smax = simd_max(oFin ? o : -1e30f);
        if (lane == 0u) { partial[sg] = smin; sMax[sg] = smax; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint grpBase = (d >> 7u) * 4u;
        float mn = 1e30f, mx = -1e30f;
        for (uint i = 0u; i < 4u; i++) {
            mn = fmin(mn, partial[grpBase + i]);
            mx = fmax(mx, sMax[grpBase + i]);
        }
        qw_q4_sanitize_bounds(mn, mx);
        const half sc16 = half(fmax((mx - mn) / 15.0f, 6.103515625e-5f));
        const half mn16 = half(mn);
        const float qinv = (float(sc16) > 0.0f) ? (1.0f / float(sc16)) : 0.0f;
        const uint q = qw_q4_quant_u4(o, float(mn16), qinv);
        const uint qOdd = simd_shuffle_down(q, 1u);
        if ((d & 1u) == 0u) {
            kOut[seg * (D / 2u) + (d >> 1u)] = (uchar)(q | (qOdd << 4u));
        }
        if ((d & 127u) == 0u) {
            const size_t mIdx = (seg * 2ul + size_t(d >> 7u)) * 2ul;
            kMeta[mIdx] = sc16;
            kMeta[mIdx + 1ul] = mn16;
        }
    }
}

#define DEFINE_ATTN_PREP_KERNEL(NAME, MODE) \
kernel void NAME(device const float* src       [[buffer(0)]], \
                 device const float* qNorm     [[buffer(1)]], \
                 device const float* kNorm     [[buffer(2)]], \
                 device const float* cosT      [[buffer(3)]], \
                 device const float* sinT      [[buffer(4)]], \
                 device float*       qOut      [[buffer(5)]], \
                 device uchar*       kOut      [[buffer(6)]], \
                 device uchar*       vOut      [[buffer(7)]], \
                 device float*       gOut      [[buffer(8)]], \
                 constant uint&      T         [[buffer(9)]], \
                 constant uint&      nh        [[buffer(10)]], \
                 constant uint&      nkv       [[buffer(11)]], \
                 constant uint&      rowStride [[buffer(12)]], \
                 constant uint&      kOff      [[buffer(13)]], \
                 constant uint&      vOff      [[buffer(14)]], \
                 device half*        idxK      [[buffer(15)]], \
                 constant uint&      ikOff     [[buffer(16)]], \
                 device half*        kMeta     [[buffer(17)]], \
                 device half*        vMeta     [[buffer(18)]], \
                 uint tg [[threadgroup_position_in_grid]], \
                 uint d  [[thread_position_in_threadgroup]]) { \
    threadgroup float partial[8]; \
    threadgroup float sMax[8]; \
    threadgroup float staged[256]; \
    qwg_attn_prep_impl<MODE>(src, qNorm, kNorm, cosT, sinT, qOut, kOut, vOut, gOut, \
                             T, nh, nkv, rowStride, kOff, vOff, idxK, ikOff, kMeta, vMeta, \
                             partial, sMax, staged, tg, d); \
}

DEFINE_ATTN_PREP_KERNEL(qwg_attn_prep_f32, 0u)
DEFINE_ATTN_PREP_KERNEL(qwg_attn_prep_f16, 1u)
DEFINE_ATTN_PREP_KERNEL(qwg_attn_prep_q8,  2u)
DEFINE_ATTN_PREP_KERNEL(qwg_attn_prep_q4,  3u)
