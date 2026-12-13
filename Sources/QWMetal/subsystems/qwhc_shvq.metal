// qwhc_shvq.metal — Hyper-connection mixer kernels over SHVQ{1,15,2,3,4}_G{32,64,128,256}
// hc.up and hc.down weights, f32 end to end.

#include <metal_stdlib>
#include <metal_simdgroup>
#include "qw_dequant.metalh"
#include "qw_dequant_f32.metalh"
#define QW_SHVQ_ROUTED_DIRECT_LUT 1
#include "qw_dequant_shvq_23.metalh"
#include "qwhc_common.metalh"
using namespace metal;

static inline float4 qwg_shvq_fwht4_f32(float4 v) {
    v = v.xxzz + v.yyww * float4(1.0f, -1.0f, 1.0f, -1.0f);
    return v.xyxy + v.zwzw * float4(1.0f, 1.0f, -1.0f, -1.0f);
}

static inline void qwg_shvq_fwht32_slice_f32(thread float4 (&lo)[4], thread float4 (&hi)[4]) {
    if (!QW_FWHT_ROTATED) return;
    #pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        const float4 a = qwg_shvq_fwht4_f32(lo[w]), b = qwg_shvq_fwht4_f32(hi[w]);
        lo[w] = a + b;
        hi[w] = a - b;
    }
    #pragma unroll
    for (uint w = 0u; w < 4u; w += 2u) {
        const float4 a = lo[w], b = lo[w + 1u], c = hi[w], d = hi[w + 1u];
        lo[w] = a + b; lo[w + 1u] = a - b;
        hi[w] = c + d; hi[w + 1u] = c - d;
    }
    #pragma unroll
    for (uint w = 0u; w < 2u; ++w) {
        const float4 a = lo[w], b = lo[w + 2u], c = hi[w], d = hi[w + 2u];
        lo[w] = (a + b) * 0.17677669529663689f; lo[w + 2u] = (a - b) * 0.17677669529663689f;
        hi[w] = (c + d) * 0.17677669529663689f; hi[w + 2u] = (c - d) * 0.17677669529663689f;
    }
}

template <int BITS, int GROUP>
static inline void qwg_hc_up_mix_h32_shvq_f32_body(device const char*  upBytes,
                                                   device const float* hcLow,
                                                   device const float* xn,
                                                   device float*       mixed,
                                                   device float*       rotMixed,
                                                   uint hidden, uint hc, uint R,
                                                   uint2 tg, uint sg, uint lane,
                                                   threadgroup float* sRot,
                                                   threadgroup float* sMix) {
    const uint b = tg.x, realHC = hc & 0xFFu, packedM = (hc >> 8u) & 0xFFu;
    if (R > 512u || (R & 31u) != 0u || realHC == 0u) return;
    const uint M = (packedM > 0u) ? min(packedM, 4u) : 1u;
    const uint tBase = (packedM > 0u) ? 0u : tg.y;
    const uint nBlocks = R >> 5u;
    const uint halfId = lane >> 4u, s = lane & 15u, h0 = b * 32u + sg * 4u;
    constexpr uint groupBytes = qwg_shvq_group_bytes(BITS, GROUP);
    constexpr uint slicesPerGroup = uint(GROUP) >> 5u;
    constexpr uint slicePayloadBytes = qwg_shvq_slice_bytes(BITS);
    const uint rowBytes = (R / uint(GROUP)) * groupBytes;
    const size_t hOff = size_t(s / slicesPerGroup) * groupBytes;
    const uint byteInGroup = (s & (slicesPerGroup - 1u)) * slicePayloadBytes;
    for (uint m = 0u; m < M; ++m) {
        for (uint jb = sg; jb < nBlocks; jb += 8u) {
            sRot[m * 512u + jb * 32u + lane] = qwg_fwht32_lane_f32(
                hcLow[(size_t)(tBase + m) * R + jb * 32u + lane], lane);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0u; m < M; ++m) {
        const uint t = tBase + m;
        float4 lo[4], hi[4];
        if (s < nBlocks) {
            threadgroup const float* xg = sRot + m * 512u + (s << 5u);
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                threadgroup const float4* p4 = (threadgroup const float4*)(xg + w * 8u);
                lo[w] = p4[0]; hi[w] = p4[1];
            }
        }
        float4 prodEven = float4(0.0f), prodOdd = float4(0.0f);
        #pragma unroll
        for (uint p = 0u; p < 2u; ++p) {
            const uint c = halfId * 2u + p;
            float4 u = float4(0.0f);
            if (s < nBlocks && c < realHC) {
                device const char* r0p = upBytes + (size_t)(c * hidden + h0) * rowBytes;
                u.x = qwg_shvq_slice_dot<BITS>(r0p + hOff, byteInGroup, lo, hi);
                u.y = qwg_shvq_slice_dot<BITS>(r0p + rowBytes + hOff, byteInGroup, lo, hi);
                u.z = qwg_shvq_slice_dot<BITS>(r0p + 2u * rowBytes + hOff, byteInGroup, lo, hi);
                u.w = qwg_shvq_slice_dot<BITS>(r0p + 3u * rowBytes + hOff, byteInGroup, lo, hi);
            }
            u += simd_shuffle_down(u, 8); u += simd_shuffle_down(u, 4);
            u += simd_shuffle_down(u, 2); u += simd_shuffle_down(u, 1);
            if (s == 0u && c < realHC) {
                const float4 gate = 1.0f / (1.0f + exp(-u));
                const float4 xnc = *(device const float4*)(xn + ((size_t)t * realHC + c) * hidden + h0);
                if (p == 0u) prodEven = gate * xnc; else prodOdd = gate * xnc;
            }
        }
        const float4 p2 = simd_shuffle_down(prodEven, 16), p3 = simd_shuffle_down(prodOdd, 16);
        if (lane == 0u) {
            const float4 mv = (((prodEven + prodOdd) + p2) + p3) / float(realHC);
            *(device float4*)(mixed + (size_t)t * hidden + h0) = mv;
            sMix[m * 32u + sg * 4u + 0u] = mv.x; sMix[m * 32u + sg * 4u + 1u] = mv.y;
            sMix[m * 32u + sg * 4u + 2u] = mv.z; sMix[m * 32u + sg * 4u + 3u] = mv.w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < M) {
        rotMixed[(size_t)(tBase + sg) * hidden + b * 32u + lane] = qwg_fwht32_lane_f32(sMix[sg * 32u + lane], lane);
    }
}

template <int BITS, int GROUP>
static inline void qwg_hc_down_inject_shvq_f32_body(device const char*   downBytes,
                                                    device const float*  xRot,
                                                    device float*        yLow,
                                                    device const ushort* injW,
                                                    device const float*  xXn,
                                                    device float*        yInj,
                                                    uint NDown, uint K, float scale, uint CH,
                                                    uint2 tgp, uint sg, uint lane,
                                                    threadgroup float4* part4) {
    const uint tg = tgp.x, rw = tgp.y, realCH = CH & 0xFFu, nDownTG = (NDown + 3u) >> 2u;
    if (tg < nDownTG) {
        const uint row0 = tg * 4u;
        const float4 acc = qwg_gemv_shvq_rows4_part_f32<BITS, GROUP>(
            downBytes, xRot + (size_t)rw * K, row0, NDown, K, sg * 32u + lane, 128u);
        qwg_hc_down_rows4_store(acc, yLow, NDown, rw, row0, scale, sg, lane, part4);
        return;
    }
    qwg_hc_inject_bf16_f32_impl(injW, xXn, yInj, K, scale, realCH, rw, tg - nDownTG, sg, lane, (threadgroup float*)part4);
}

template <int BITS, int GROUP>
static inline void qwg_hc_norm_down_inject_shvq_f32_body(
    device const char*   downBytes,
    device const float*  x,
    device const float*  src,
    device const float*  inj,
    device float*        xOut,
    device const float*  normW,
    device float*        xn,
    device float*        yLow,
    device const ushort* injW,
    device float*        yInj,
    uint NDown, uint K, uint hidden, float eps, float scale,
    uint CH, uint hasInject,
    uint2 tgp, uint sg, uint lane,
    threadgroup float4* part4,
    threadgroup float* sInv) {
    const uint tg = tgp.x, realCH = CH & 0xFFu, packedM = (CH >> 8u) & 0xFFu;
    const uint M = (packedM > 0u) ? min(packedM, 4u) : 1u;
    const uint rwBase = (packedM > 0u) ? 0u : tgp.y;
    const uint nDownTG = (NDown + 3u) >> 2u, nTG = nDownTG + realCH;
    const uint tid = sg * 32u + lane;
    const uint groups = (hidden > 0u && (K % hidden) == 0u) ? (K / hidden) : 0u;
    if (groups == 0u || groups > 4u) return;
    const bool injecting = hasInject != 0u;
    const bool pow2H = (hidden & (hidden - 1u)) == 0u;
    const uint hShift = ctz(hidden), hMask = hidden - 1u;

    qwg_hc_norm_rms_mr<4u>(x, src, inj, M, rwBase, K, hidden, groups, eps, injecting,
                           tid, sg, lane, part4, sInv);
    qwg_hc_norm_write_xn_mr<4u>(x, src, inj, xOut, normW, xn, M, rwBase, K, hidden, groups,
                                injecting, pow2H, hShift, hMask, tg, nTG, tid, sInv);

    if (tg < nDownTG) {
        const uint row0 = tg * 4u;
        constexpr uint groupBytes = qwg_shvq_group_bytes(BITS, GROUP);
        constexpr uint slicesPerGroup = uint(GROUP) >> 5u;
        constexpr uint slicePayloadBytes = qwg_shvq_slice_bytes(BITS);
        const uint rowBytes = (K / uint(GROUP)) * groupBytes;
        device const char* r0 = downBytes + (size_t)row0 * rowBytes;
        device const char* r1 = (row0 + 1u < NDown) ? (r0 + rowBytes) : r0;
        device const char* r2 = (row0 + 2u < NDown) ? (r0 + 2u * rowBytes) : r0;
        device const char* r3 = (row0 + 3u < NDown) ? (r0 + 3u * rowBytes) : r0;
        for (uint m = 0u; m < M; ++m) {
            const uint rw = rwBase + m;
            device const float* xr = x + (size_t)rw * K;
            device const float* sr = src + (size_t)rw * hidden;
            device const float* ir = inj + (size_t)rw * groups;
            float4 acc = float4(0.0f);
            for (uint b = tid; b < (K >> 5u); b += 128u) {
                const uint col = b << 5u, g = col / hidden;
                const float inv = sInv[m * 4u + g];
                const float sc = injecting ? ir[g] : 0.0f;
                device const float4* x4 = (device const float4*)(xr + col);
                device const float4* s4 = (device const float4*)(sr + (col - g * hidden));
                device const float4* w4 = (device const float4*)(normW + col);
                float4 xlo[4], xhi[4];
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    float4 a = x4[2u * w], c = x4[2u * w + 1u];
                    if (injecting) { a += s4[2u * w] * sc; c += s4[2u * w + 1u] * sc; }
                    xlo[w] = a * inv * (1.0f + w4[2u * w]);
                    xhi[w] = c * inv * (1.0f + w4[2u * w + 1u]);
                }
                qwg_shvq_fwht32_slice_f32(xlo, xhi);
                const size_t groupOff = size_t(b / slicesPerGroup) * groupBytes;
                const uint byteInGroup = (b & (slicesPerGroup - 1u)) * slicePayloadBytes;
                acc.x += qwg_shvq_slice_dot<BITS>(r0 + groupOff, byteInGroup, xlo, xhi);
                acc.y += qwg_shvq_slice_dot<BITS>(r1 + groupOff, byteInGroup, xlo, xhi);
                acc.z += qwg_shvq_slice_dot<BITS>(r2 + groupOff, byteInGroup, xlo, xhi);
                acc.w += qwg_shvq_slice_dot<BITS>(r3 + groupOff, byteInGroup, xlo, xhi);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qwg_hc_down_rows4_store(acc, yLow, NDown, rw, row0, scale, sg, lane, part4);
            if (m + 1u < M) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }
    qwg_hc_norm_inject_bf16_mr<4u>(x, src, inj, normW, injW, yInj, M, rwBase, K, hidden, groups,
                                   scale, realCH, injecting, pow2H, hShift, hMask,
                                   tg - nDownTG, tid, sg, lane, part4, sInv);
}

template <int BITS, int GROUP>
static inline void qwg_hc_up_mix_h32_shvq_f32_fast1_body(device const char*  upBytes,
                                                         device const float* hcLow,
                                                         device const float* xn,
                                                         device float*       mixed,
                                                         device float*       rotMixed,
                                                         uint hidden, uint hc, uint R,
                                                         uint2 tg, uint sg, uint lane,
                                                         threadgroup float* sRot,
                                                         threadgroup float* sMix) {
    const uint b = tg.x, realHC = hc & 0xFFu;
    if (R > 512u || (R & 31u) != 0u || realHC == 0u) return;
    const uint nBlocks = R >> 5u, halfId = lane >> 4u, s = lane & 15u, h0 = b * 32u + sg * 4u, t = tg.y;
    constexpr uint groupBytes = qwg_shvq_group_bytes(BITS, GROUP);
    constexpr uint slicesPerGroup = uint(GROUP) >> 5u;
    constexpr uint slicePayloadBytes = qwg_shvq_slice_bytes(BITS);
    const uint rowBytes = (R / uint(GROUP)) * groupBytes;
    const size_t hOff = size_t(s / slicesPerGroup) * groupBytes;
    const uint byteInGroup = (s & (slicesPerGroup - 1u)) * slicePayloadBytes;
    for (uint jb = sg; jb < nBlocks; jb += 8u) {
        sRot[jb * 32u + lane] = qwg_fwht32_lane_f32(hcLow[(size_t)t * R + jb * 32u + lane], lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (nBlocks <= 8u && realHC == 4u) {
        const uint c = lane >> 3u, qs = lane & 7u;
        const size_t qOff = size_t(qs / slicesPerGroup) * groupBytes;
        const uint qByte = (qs & (slicesPerGroup - 1u)) * slicePayloadBytes;
        float4 lo[4], hi[4];
        if (qs < nBlocks) {
            threadgroup const float* xg = sRot + (qs << 5u);
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                threadgroup const float4* p4 = (threadgroup const float4*)(xg + w * 8u);
                lo[w] = p4[0]; hi[w] = p4[1];
            }
        }
        float4 u = float4(0.0f);
        if (qs < nBlocks) {
            device const char* r0p = upBytes + (size_t)(c * hidden + h0) * rowBytes;
            if (QW_LOW_GPR) {
                #pragma clang loop unroll(disable)
                for (uint rr = 0u; rr < 4u; ++rr) {
                    const float d = qwg_shvq_slice_dot<BITS>(r0p + (size_t)rr * rowBytes + qOff, qByte, lo, hi);
                    if (rr == 0u) u.x = d; else if (rr == 1u) u.y = d; else if (rr == 2u) u.z = d; else u.w = d;
                }
            } else {
                u.x = qwg_shvq_slice_dot<BITS>(r0p + qOff, qByte, lo, hi);
                u.y = qwg_shvq_slice_dot<BITS>(r0p + rowBytes + qOff, qByte, lo, hi);
                u.z = qwg_shvq_slice_dot<BITS>(r0p + 2u * rowBytes + qOff, qByte, lo, hi);
                u.w = qwg_shvq_slice_dot<BITS>(r0p + 3u * rowBytes + qOff, qByte, lo, hi);
            }
        }
        u += simd_shuffle_down(u, 4); u += simd_shuffle_down(u, 2); u += simd_shuffle_down(u, 1);
        float4 prod = float4(0.0f);
        if (qs == 0u) {
            prod = (1.0f / (1.0f + exp(-u))) * (*(device const float4*)(xn + ((size_t)t * 4u + c) * hidden + h0));
        }
        const float4 p1 = simd_shuffle_down(prod, 8), p2 = simd_shuffle_down(prod, 16), p3 = simd_shuffle_down(prod, 24);
        if (lane == 0u) {
            const float4 mv = (((prod + p1) + p2) + p3) / 4.0f;
            *(device float4*)(mixed + (size_t)t * hidden + h0) = mv;
            sMix[sg * 4u + 0u] = mv.x; sMix[sg * 4u + 1u] = mv.y; sMix[sg * 4u + 2u] = mv.z; sMix[sg * 4u + 3u] = mv.w;
        }
    } else {
        float4 lo[4], hi[4];
        if (s < nBlocks) {
            threadgroup const float* xg = sRot + (s << 5u);
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                threadgroup const float4* p4 = (threadgroup const float4*)(xg + w * 8u);
                lo[w] = p4[0]; hi[w] = p4[1];
            }
        }
        float4 prodEven = float4(0.0f), prodOdd = float4(0.0f);
        #pragma unroll
        for (uint p = 0u; p < 2u; ++p) {
            const uint c = halfId * 2u + p;
            float4 u = float4(0.0f);
            if (s < nBlocks && c < realHC) {
                device const char* r0p = upBytes + (size_t)(c * hidden + h0) * rowBytes;
                if (QW_LOW_GPR) {
                    #pragma clang loop unroll(disable)
                    for (uint rr = 0u; rr < 4u; ++rr) {
                        const float d = qwg_shvq_slice_dot<BITS>(r0p + (size_t)rr * rowBytes + hOff, byteInGroup, lo, hi);
                        if (rr == 0u) u.x = d; else if (rr == 1u) u.y = d; else if (rr == 2u) u.z = d; else u.w = d;
                    }
                } else {
                    u.x = qwg_shvq_slice_dot<BITS>(r0p + hOff, byteInGroup, lo, hi);
                    u.y = qwg_shvq_slice_dot<BITS>(r0p + rowBytes + hOff, byteInGroup, lo, hi);
                    u.z = qwg_shvq_slice_dot<BITS>(r0p + 2u * rowBytes + hOff, byteInGroup, lo, hi);
                    u.w = qwg_shvq_slice_dot<BITS>(r0p + 3u * rowBytes + hOff, byteInGroup, lo, hi);
                }
            }
            u += simd_shuffle_down(u, 8); u += simd_shuffle_down(u, 4);
            u += simd_shuffle_down(u, 2); u += simd_shuffle_down(u, 1);
            if (s == 0u && c < realHC) {
                const float4 gate = 1.0f / (1.0f + exp(-u));
                const float4 xnc = *(device const float4*)(xn + ((size_t)t * realHC + c) * hidden + h0);
                if (p == 0u) prodEven = gate * xnc; else prodOdd = gate * xnc;
            }
        }
        const float4 p2 = simd_shuffle_down(prodEven, 16), p3 = simd_shuffle_down(prodOdd, 16);
        if (lane == 0u) {
            const float4 mv = (((prodEven + prodOdd) + p2) + p3) / float(realHC);
            *(device float4*)(mixed + (size_t)t * hidden + h0) = mv;
            sMix[sg * 4u + 0u] = mv.x; sMix[sg * 4u + 1u] = mv.y; sMix[sg * 4u + 2u] = mv.z; sMix[sg * 4u + 3u] = mv.w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        rotMixed[(size_t)t * hidden + b * 32u + lane] = qwg_fwht32_lane_f32(sMix[lane], lane);
    }
}

template <int BITS, int GROUP>
static inline void qwg_hc_norm_down_inject_shvq_f32_fast1_body(
    device const char*   downBytes,
    device const float*  x,
    device const float*  src,
    device const float*  inj,
    device float*        xOut,
    device const float*  normW,
    device float*        xn,
    device float*        yLow,
    device const ushort* injW,
    device float*        yInj,
    uint NDown, uint K, uint hidden, float eps, float scale,
    uint CH, uint hasInject,
    uint2 tgp, uint sg, uint lane,
    threadgroup float4* part4,
    threadgroup float* sInv) {
    const uint tg = tgp.x, rw = tgp.y, realCH = CH & 0xFFu, nDownTG = (NDown + 3u) >> 2u;
    const uint nTG = nDownTG + realCH, tid = sg * 32u + lane;
    const uint groups = (hidden > 0u && (K % hidden) == 0u) ? (K / hidden) : 0u;
    if (groups == 0u || groups > 4u) return;
    const bool injecting = hasInject != 0u, pow2H = (hidden & (hidden - 1u)) == 0u;
    const uint hShift = ctz(hidden), hMask = hidden - 1u;
    qwg_hc_norm_rms_mr<1u>(x, src, inj, 1u, rw, K, hidden, groups, eps, injecting,
                           tid, sg, lane, part4, sInv);
    qwg_hc_norm_write_xn_mr<1u>(x, src, inj, xOut, normW, xn, 1u, rw, K, hidden, groups,
                                injecting, pow2H, hShift, hMask, tg, nTG, tid, sInv);
    if (tg < nDownTG) {
        const uint row0 = tg * 4u;
        constexpr uint groupBytes = qwg_shvq_group_bytes(BITS, GROUP);
        constexpr uint slicesPerGroup = uint(GROUP) >> 5u;
        constexpr uint slicePayloadBytes = qwg_shvq_slice_bytes(BITS);
        const uint rowBytes = (K / uint(GROUP)) * groupBytes;
        device const char* r0 = downBytes + (size_t)row0 * rowBytes;
        device const float* xr = x + (size_t)rw * K;
        device const float* sr = src + (size_t)rw * hidden;
        device const float* ir = inj + (size_t)rw * groups;
        float4 acc = float4(0.0f);
        if (QW_LOW_GPR) {
            const uint rowsLeft = (row0 < NDown) ? min(4u, NDown - row0) : 0u;
            for (uint b = tid; b < (K >> 5u); b += 128u) {
                const uint col = b << 5u, g = pow2H ? (col >> hShift) : (col / hidden);
                const uint srcCol = pow2H ? (col & hMask) : (col - g * hidden);
                const float inv = sInv[g], sc = injecting ? ir[g] : 0.0f;
                float4 xlo[4], xhi[4];
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    const uint c4 = (col >> 2u) + 2u * w;
                    float4 a = ((device const float4*)xr)[c4], c = ((device const float4*)xr)[c4 + 1u];
                    if (injecting) {
                        const uint s4 = (srcCol >> 2u) + 2u * w;
                        a += ((device const float4*)sr)[s4] * sc;
                        c += ((device const float4*)sr)[s4 + 1u] * sc;
                    }
                    xlo[w] = a * inv * (1.0f + ((device const float4*)normW)[c4]);
                    xhi[w] = c * inv * (1.0f + ((device const float4*)normW)[c4 + 1u]);
                }
                qwg_shvq_fwht32_slice_f32(xlo, xhi);
                const size_t groupOff = size_t(b / slicesPerGroup) * groupBytes;
                const uint byteInGroup = (b & (slicesPerGroup - 1u)) * slicePayloadBytes;
                #pragma clang loop unroll(disable)
                for (uint rr = 0u; rr < 4u; ++rr) {
                    const size_t rOff = (rr < rowsLeft) ? ((size_t)rr * rowBytes) : 0u;
                    const float d = qwg_shvq_slice_dot<BITS>(r0 + rOff + groupOff, byteInGroup, xlo, xhi);
                    if (rr == 0u) acc.x += d; else if (rr == 1u) acc.y += d; else if (rr == 2u) acc.z += d; else acc.w += d;
                }
            }
        } else {
            device const char* r1 = (row0 + 1u < NDown) ? (r0 + rowBytes) : r0;
            device const char* r2 = (row0 + 2u < NDown) ? (r0 + 2u * rowBytes) : r0;
            device const char* r3 = (row0 + 3u < NDown) ? (r0 + 3u * rowBytes) : r0;
            for (uint b = tid; b < (K >> 5u); b += 128u) {
                const uint col = b << 5u, g = pow2H ? (col >> hShift) : (col / hidden);
                const uint srcCol = pow2H ? (col & hMask) : (col - g * hidden);
                const float inv = sInv[g], sc = injecting ? ir[g] : 0.0f;
                device const float4* x4 = (device const float4*)(xr + col);
                device const float4* s4 = (device const float4*)(sr + srcCol);
                device const float4* w4 = (device const float4*)(normW + col);
                float4 xlo[4], xhi[4];
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    float4 a = x4[2u * w], c = x4[2u * w + 1u];
                    if (injecting) { a += s4[2u * w] * sc; c += s4[2u * w + 1u] * sc; }
                    xlo[w] = a * inv * (1.0f + w4[2u * w]);
                    xhi[w] = c * inv * (1.0f + w4[2u * w + 1u]);
                }
                qwg_shvq_fwht32_slice_f32(xlo, xhi);
                const size_t groupOff = size_t(b / slicesPerGroup) * groupBytes;
                const uint byteInGroup = (b & (slicesPerGroup - 1u)) * slicePayloadBytes;
                acc.x += qwg_shvq_slice_dot<BITS>(r0 + groupOff, byteInGroup, xlo, xhi);
                acc.y += qwg_shvq_slice_dot<BITS>(r1 + groupOff, byteInGroup, xlo, xhi);
                acc.z += qwg_shvq_slice_dot<BITS>(r2 + groupOff, byteInGroup, xlo, xhi);
                acc.w += qwg_shvq_slice_dot<BITS>(r3 + groupOff, byteInGroup, xlo, xhi);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qwg_hc_down_rows4_store(acc, yLow, NDown, rw, row0, scale, sg, lane, part4);
        return;
    }
    qwg_hc_norm_inject_bf16_mr<1u>(x, src, inj, normW, injW, yInj, 1u, rw, K, hidden, groups,
                                   scale, realCH, injecting, pow2H, hShift, hMask,
                                   tg - nDownTG, tid, sg, lane, part4, sInv);
}

#define QW_SHVQ_HC_F32_KERNELS(BITS, GROUP)                                            \
    kernel void qwg_hc_norm_down_inject_shvq##BITS##_g##GROUP##_f32(                    \
        device const char*   downBytes [[buffer(0)]],                                  \
        device const float*  x         [[buffer(1)]],                                  \
        device const float*  src       [[buffer(2)]],                                  \
        device const float*  inj       [[buffer(3)]],                                  \
        device float*        xOut      [[buffer(4)]],                                  \
        device const float*  normW     [[buffer(5)]],                                  \
        device float*        xn        [[buffer(6)]],                                  \
        device float*        yLow      [[buffer(7)]],                                  \
        device const ushort* injW      [[buffer(8)]],                                  \
        device float*        yInj      [[buffer(9)]],                                  \
        constant uint&       NDown     [[buffer(10)]],                                 \
        constant uint&       K         [[buffer(11)]],                                 \
        constant uint&       hidden    [[buffer(12)]],                                 \
        constant float&      eps       [[buffer(13)]],                                 \
        constant float&      scale     [[buffer(14)]],                                 \
        constant uint&       CH        [[buffer(15)]],                                 \
        constant uint&       hasInject [[buffer(16)]],                                 \
        uint2 tgp  [[threadgroup_position_in_grid]],                                   \
        uint  sg   [[simdgroup_index_in_threadgroup]],                                 \
        uint  lane [[thread_index_in_simdgroup]]) {                                    \
        if (QW_AQ_SINGLE_ROW) {                                                        \
            threadgroup float4 part4[4];                                               \
            threadgroup float sInv[4];                                                 \
            qwg_hc_norm_down_inject_shvq_f32_fast1_body<BITS, GROUP>(downBytes, x, src, inj, \
                xOut, normW, xn, yLow, injW, yInj, NDown, K, hidden, eps, scale, CH,   \
                hasInject, tgp, sg, lane, part4, sInv);                                \
        } else {                                                                       \
            threadgroup float4 part4[16];                                              \
            threadgroup float sInv[16];                                                \
            qwg_hc_norm_down_inject_shvq_f32_body<BITS, GROUP>(downBytes, x, src, inj, \
                xOut, normW, xn, yLow, injW, yInj, NDown, K, hidden, eps, scale, CH,   \
                hasInject, tgp, sg, lane, part4, sInv);                                \
        }                                                                              \
    }                                                                                  \
    kernel void qwg_hc_up_mix_h32_shvq##BITS##_g##GROUP##_f32(                          \
        device const char*  upBytes  [[buffer(0)]],                                    \
        device const float* hcLow    [[buffer(1)]],                                    \
        device const float* xn       [[buffer(2)]],                                    \
        device float*       mixed    [[buffer(3)]],                                    \
        device float*       rotMixed [[buffer(4)]],                                    \
        constant uint&      hidden   [[buffer(5)]],                                    \
        constant uint&      hc       [[buffer(6)]],                                    \
        constant uint&      R        [[buffer(7)]],                                    \
        uint2 tg   [[threadgroup_position_in_grid]],                                   \
        uint  sg   [[simdgroup_index_in_threadgroup]],                                 \
        uint  lane [[thread_index_in_simdgroup]]) {                                    \
        if (QW_AQ_SINGLE_ROW) {                                                        \
            threadgroup float sRot1[512];                                              \
            threadgroup float sMix1[32];                                               \
            qwg_hc_up_mix_h32_shvq_f32_fast1_body<BITS, GROUP>(upBytes, hcLow, xn, mixed, \
                rotMixed, hidden, hc, R, tg, sg, lane, sRot1, sMix1);                  \
        } else {                                                                       \
            threadgroup float sRot[4 * 512];                                           \
            threadgroup float sMix[4 * 32];                                            \
            qwg_hc_up_mix_h32_shvq_f32_body<BITS, GROUP>(upBytes, hcLow, xn, mixed,    \
                rotMixed, hidden, hc, R, tg, sg, lane, sRot, sMix);                    \
        }                                                                              \
    }                                                                                  \
    kernel void qwg_hc_down_inject_shvq##BITS##_g##GROUP##_f32(                         \
        device const char*   downBytes [[buffer(0)]],                                  \
        device const float*  xRot      [[buffer(1)]],                                  \
        device float*        yLow      [[buffer(2)]],                                  \
        device const ushort* injW      [[buffer(3)]],                                  \
        device const float*  xXn       [[buffer(4)]],                                  \
        device float*        yInj      [[buffer(5)]],                                  \
        constant uint&       NDown     [[buffer(6)]],                                  \
        constant uint&       K         [[buffer(7)]],                                  \
        constant float&      scale     [[buffer(8)]],                                  \
        constant uint&       CH        [[buffer(9)]],                                  \
        uint2 tgp  [[threadgroup_position_in_grid]],                                   \
        uint  sg   [[simdgroup_index_in_threadgroup]],                                 \
        uint  lane [[thread_index_in_simdgroup]]) {                                    \
        threadgroup float4 part4[4];                                                   \
        qwg_hc_down_inject_shvq_f32_body<BITS, GROUP>(downBytes, xRot, yLow, injW,     \
            xXn, yInj, NDown, K, scale, CH, tgp, sg, lane, part4);                     \
    }

QW_SHVQ_HC_F32_KERNELS(1, 32)
QW_SHVQ_HC_F32_KERNELS(1, 64)
QW_SHVQ_HC_F32_KERNELS(1, 128)
QW_SHVQ_HC_F32_KERNELS(1, 256)
QW_SHVQ_HC_F32_KERNELS(15, 32)
QW_SHVQ_HC_F32_KERNELS(15, 64)
QW_SHVQ_HC_F32_KERNELS(15, 128)
QW_SHVQ_HC_F32_KERNELS(15, 256)
QW_SHVQ_HC_F32_KERNELS(2, 32)
QW_SHVQ_HC_F32_KERNELS(2, 64)
QW_SHVQ_HC_F32_KERNELS(2, 128)
QW_SHVQ_HC_F32_KERNELS(2, 256)
QW_SHVQ_HC_F32_KERNELS(3, 32)
QW_SHVQ_HC_F32_KERNELS(3, 64)
QW_SHVQ_HC_F32_KERNELS(3, 128)
QW_SHVQ_HC_F32_KERNELS(3, 256)
QW_SHVQ_HC_F32_KERNELS(4, 32)
QW_SHVQ_HC_F32_KERNELS(4, 64)
QW_SHVQ_HC_F32_KERNELS(4, 128)
QW_SHVQ_HC_F32_KERNELS(4, 256)
