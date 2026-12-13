// qwhc_aq.metal — Hyper-connection mixer kernels over affine-quantised (AQ) hc.up / hc.down weights, f32 end to end.
// Template bodies + QW_AQ_HC_F32_KERNELS(BITS, GROUP) instantiations; HQ4 kernels live in qwhc.metal.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "qw_dequant.metalh"
#include "qw_dequant_f32.metalh"
#include "qw_dequant_multi.metalh"
#include "qwhc_common.metalh"
using namespace metal;

template <int BITS, int GROUP, uint MAX_M>
METAL_FUNC void qwg_hc_up_row_dot_mr(device const char* upBytes,
                                     size_t rowOff, size_t groupOff, uint byteInGroup, uint rowBytes,
                                     bool active, uint sliceIdx, uint M,
                                     threadgroup const float* sRot,
                                     thread const float (&sumX)[MAX_M],
                                     thread float (&u)[MAX_M]) {
#pragma clang fp contract(off) reassociate(off)
    #pragma unroll
    for (uint m = 0u; m < MAX_M; ++m) u[m] = 0.0f;
    if (!active) return;
    device const char* gp = upBytes + rowOff * rowBytes + groupOff;
    device const uint* pw = (device const uint*)(gp + 4u + byteInGroup);
    float raw[MAX_M];
    #pragma unroll
    for (uint m = 0u; m < MAX_M; ++m) raw[m] = 0.0f;
    #pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        float4 cLo, cHi;
        qwg_aq_unpack_word8_codes<BITS>(pw, w, cLo, cHi);
        #pragma unroll
        for (uint m = 0u; m < MAX_M; ++m) {
            if (m < M) {
                threadgroup const float4* p4 = (threadgroup const float4*)(sRot + m * 512u + (sliceIdx << 5u) + w * 8u);
                raw[m] += dot(cLo, p4[0]) + dot(cHi, p4[1]);
            }
        }
    }
    const half2 sb = *(device const half2*)gp;
    const float sx = float(sb.x), bx = float(sb.y);
    #pragma unroll
    for (uint m = 0u; m < MAX_M; ++m) {
        if (m < M) u[m] = fma(fma(-1024.0f, sumX[m], raw[m]), sx, bx * sumX[m]);
    }
}

template <int BITS, int GROUP, uint MAX_M>
static inline void qwg_hc_up_mix_h32_aq_f32_body(device const char*  upBytes,
                                                 device const float* hcLow,
                                                 device const float* xn,
                                                 device float*       mixed,
                                                 device float*       rotMixed,
                                                 uint                hidden,
                                                 uint                hc,
                                                 uint                R,
                                                 uint2               tg,
                                                 uint                sg,
                                                 uint                lane,
                                                 threadgroup float*  sRot,
                                                 threadgroup float*  sMix) {
    const uint b = tg.x, realHC = hc & 0xFFu, packedM = (hc >> 8u) & 0xFFu;
    if (R > 512u || (R & 31u) != 0u || realHC == 0u) return;
    const uint M = (packedM > 0u) ? min(packedM, uint(MAX_M)) : 1u;
    const uint tBase = (packedM > 0u) ? 0u : tg.y;
    const uint nBlocks = R >> 5u;
    const uint halfId = lane >> 4u, s = lane & 15u, h0 = b * 32u + sg * 4u;
    constexpr uint groupBytes = 4u + ((GROUP * BITS) >> 3), slicesPerGroup = GROUP >> 5, slicePayloadBytes = 4u * BITS;
    const uint rowBytes = (R / GROUP) * groupBytes;
    const size_t hOff = size_t(s / slicesPerGroup) * groupBytes;
    const uint byteInGroup = (s & (slicesPerGroup - 1u)) * slicePayloadBytes;
    for (uint m = 0u; m < MAX_M; ++m) {
        if (m >= M) break;
        for (uint jb = sg; jb < nBlocks; jb += 8u) {
            sRot[m * 512u + jb * 32u + lane] = qwg_fwht32_lane_f32(
                hcLow[(size_t)(tBase + m) * R + jb * 32u + lane], lane);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (nBlocks <= 8u && realHC == 4u) {
        const uint c = lane >> 3u, qs = lane & 7u;
        const size_t qOff = size_t(qs / slicesPerGroup) * groupBytes;
        const uint qByte = (qs & (slicesPerGroup - 1u)) * slicePayloadBytes;
        float sumX[MAX_M];
        float4 prod[MAX_M];
        #pragma unroll
        for (uint m = 0u; m < MAX_M; ++m) { sumX[m] = 0.0f; prod[m] = float4(0.0f); }
        if (qs < nBlocks) {
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                #pragma unroll
                for (uint m = 0u; m < MAX_M; ++m) {
                    if (m < M) {
                        threadgroup const float4* p4 = (threadgroup const float4*)(sRot + m * 512u + (qs << 5u) + w * 8u);
                        const float4 s4 = p4[0] + p4[1];
                        sumX[m] += (s4.x + s4.y) + (s4.z + s4.w);
                    }
                }
            }
        }
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            float u[MAX_M];
            qwg_hc_up_row_dot_mr<BITS, GROUP, MAX_M>(
                upBytes, size_t(c * hidden + h0 + rr), qOff, qByte, rowBytes, qs < nBlocks, qs, M, sRot, sumX, u);
            #pragma unroll
            for (uint m = 0u; m < MAX_M; ++m) {
                if (m < M) {
                    u[m] += simd_shuffle_down(u[m], 4u);
                    u[m] += simd_shuffle_down(u[m], 2u);
                    u[m] += simd_shuffle_down(u[m], 1u);
                    if (qs == 0u) {
                        const float gate = 1.0f / (1.0f + exp(-u[m]));
                        prod[m][rr] = gate * xn[((size_t)(tBase + m) * 4u + c) * hidden + h0 + rr];
                    }
                }
            }
        }
        #pragma unroll
        for (uint m = 0u; m < MAX_M; ++m) {
            if (m < M) {
                const float4 p1 = simd_shuffle_down(prod[m], 8u);
                const float4 p2 = simd_shuffle_down(prod[m], 16u);
                const float4 p3 = simd_shuffle_down(prod[m], 24u);
                if (lane == 0u) {
                    const float4 mv = (((prod[m] + p1) + p2) + p3) / 4.0f;
                    *(device float4*)(mixed + (size_t)(tBase + m) * hidden + h0) = mv;
                    sMix[m * 32u + sg * 4u + 0u] = mv.x; sMix[m * 32u + sg * 4u + 1u] = mv.y;
                    sMix[m * 32u + sg * 4u + 2u] = mv.z; sMix[m * 32u + sg * 4u + 3u] = mv.w;
                }
            }
        }
    } else {
        float sumX[MAX_M];
        float4 prod[MAX_M];
        #pragma unroll
        for (uint m = 0u; m < MAX_M; ++m) { sumX[m] = 0.0f; prod[m] = float4(0.0f); }
        if (s < nBlocks) {
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                #pragma unroll
                for (uint m = 0u; m < MAX_M; ++m) {
                    if (m < M) {
                        threadgroup const float4* p4 = (threadgroup const float4*)(sRot + m * 512u + (s << 5u) + w * 8u);
                        const float4 s4 = p4[0] + p4[1];
                        sumX[m] += (s4.x + s4.y) + (s4.z + s4.w);
                    }
                }
            }
        }
        #pragma unroll
        for (uint p = 0u; p < 2u; ++p) {
            const uint c = halfId * 2u + p;
            #pragma unroll
            for (uint rr = 0u; rr < 4u; ++rr) {
                float u[MAX_M];
                qwg_hc_up_row_dot_mr<BITS, GROUP, MAX_M>(
                    upBytes, size_t(c * hidden + h0 + rr), hOff, byteInGroup, rowBytes,
                    s < nBlocks && c < realHC, s, M, sRot, sumX, u);
                #pragma unroll
                for (uint m = 0u; m < MAX_M; ++m) {
                    if (m < M) {
                        u[m] += simd_shuffle_down(u[m], 8u);
                        u[m] += simd_shuffle_down(u[m], 4u);
                        u[m] += simd_shuffle_down(u[m], 2u);
                        u[m] += simd_shuffle_down(u[m], 1u);
                        if (s == 0u && c < realHC) {
                            const float gate = 1.0f / (1.0f + exp(-u[m]));
                            prod[m][rr] += gate * xn[((size_t)(tBase + m) * realHC + c) * hidden + h0 + rr];
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (uint m = 0u; m < MAX_M; ++m) {
            if (m < M) {
                const float4 p2 = simd_shuffle_down(prod[m], 16u);
                if (lane == 0u) {
                    const float4 mv = (prod[m] + p2) / float(realHC);
                    *(device float4*)(mixed + (size_t)(tBase + m) * hidden + h0) = mv;
                    sMix[m * 32u + sg * 4u + 0u] = mv.x; sMix[m * 32u + sg * 4u + 1u] = mv.y;
                    sMix[m * 32u + sg * 4u + 2u] = mv.z; sMix[m * 32u + sg * 4u + 3u] = mv.w;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < M) {
        rotMixed[(size_t)(tBase + sg) * hidden + b * 32u + lane] = qwg_fwht32_lane_f32(sMix[sg * 32u + lane], lane);
    }
}

template <int BITS, int GROUP>
static inline void qwg_hc_down_inject_aq_f32_body(device const char*   downBytes,
                                                  device const float*  xRot,
                                                  device float*        yLow,
                                                  device const ushort* injW,
                                                  device const float*  xXn,
                                                  device float*        yInj,
                                                  uint                 NDown,
                                                  uint                 K,
                                                  float                scale,
                                                  uint                 CH,
                                                  uint2                tgp,
                                                  uint                 sg,
                                                  uint                 lane,
                                                  threadgroup float4*  part4) {
    const uint tg = tgp.x, rw = tgp.y, realCH = CH & 0xFFu, nDownTG = (NDown + 3u) >> 2u;
    if (tg < nDownTG) {
        const uint row0 = tg * 4u;
        const float4 acc = qwg_gemv_aq_rows4_part_f32<BITS, GROUP>(downBytes, xRot + (size_t)rw * K, row0, NDown, K,
                                                                   sg * 32u + lane, 128u);
        qwg_hc_down_rows4_store(acc, yLow, NDown, rw, row0, scale, sg, lane, part4);
        return;
    }
    qwg_hc_inject_bf16_f32_impl(injW, xXn, yInj, K, scale, realCH, rw, tg - nDownTG, sg, lane, (threadgroup float*)part4);
}

// Decode (T <= 4 multi-row or fallback) hc_norm (+ optional injection) + 32-pt WHT + hc.down + hc.inject in ONE dispatch.
// When bits 8..15 of CH carry packedM in 1..4, grid.y == 1 and weights/injW are read once per M tokens.
template <int BITS, int GROUP, uint MAX_M, uint SROT_M = MAX_M>
static inline void qwg_hc_norm_down_inject_aq_f32_body(device const char*   downBytes,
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
                                                       threadgroup float* sInv,
                                                       threadgroup float (&sRot)[4][2][SROT_M * 32]) {
#pragma clang fp contract(off) reassociate(off)
    const uint tg = tgp.x, realCH = CH & 0xFFu, packedM = (CH >> 8u) & 0xFFu;
    const uint M = (packedM > 0u) ? min(packedM, uint(MAX_M)) : 1u;
    const uint rwBase = (packedM > 0u) ? 0u : tgp.y;
    const uint nDownTG = (NDown + 3u) >> 2u, nTG = nDownTG + realCH;
    const uint tid = sg * 32u + lane;
    const uint groups = (hidden > 0u && (K % hidden) == 0u) ? (K / hidden) : 0u;
    if (groups == 0u || groups > 4u) return;
    const bool injecting = hasInject != 0u;
    const bool pow2H = (hidden & (hidden - 1u)) == 0u;
    const uint hShift = ctz(hidden), hMask = hidden - 1u;

    qwg_hc_norm_rms_mr<MAX_M>(x, src, inj, M, rwBase, K, hidden, groups, eps, injecting,
                              tid, sg, lane, part4, sInv);
    qwg_hc_norm_write_xn_mr<MAX_M>(x, src, inj, xOut, normW, xn, M, rwBase, K, hidden, groups,
                                   injecting, pow2H, hShift, hMask, tg, nTG, tid, sInv);

    if (tg < nDownTG) {
        const uint row0 = tg * 4u;
        constexpr uint groupBytes = (GROUP * BITS) / 8 + 4u;
        constexpr uint slicesPerGroup = uint(GROUP) >> 5u;
        constexpr uint slicePayloadBytes = 4u * uint(BITS);
        const uint rowBytes = (K / GROUP) * groupBytes;
        const uint halfSg = lane >> 4u, r = (lane >> 2u) & 3u, w = lane & 3u;
        const uint myRow = (row0 + r < NDown) ? (row0 + r) : row0;
        device const char* myRowPtr = downBytes + (size_t)myRow * rowBytes;
        const uint nSlices = K >> 5u;
        float acc[MAX_M];
        #pragma unroll
        for (uint m = 0u; m < MAX_M; ++m) acc[m] = 0.0f;
        #pragma clang loop unroll(disable)
        for (uint bBase = sg * 2u; bBase < nSlices; bBase += 8u) {
            #pragma clang loop unroll(disable)
            for (uint slot = 0u; slot < 2u; ++slot) {
                const uint b = bBase + slot;
                if (b < nSlices) {
                    const uint col = b << 5u;
                    const uint g = pow2H ? (col >> hShift) : (col / hidden);
                    const uint srcCol = pow2H ? (col & hMask) : (col - g * hidden);
                    const float wVal = normW[col + lane];
                    #pragma clang loop unroll(disable)
                    for (uint m = 0u; m < MAX_M; ++m) {
                        if (m < M) {
                            const uint rw = rwBase + m;
                            float val = x[(size_t)rw * K + col + lane];
                            if (injecting) val += src[(size_t)rw * hidden + srcCol + lane] * inj[(size_t)rw * groups + g];
                            val = (val * sInv[m * 4u + g]) * (1.0f + wVal);
                            sRot[sg][slot][m * 32u + lane] = qwg_fwht32_lane_f32(val, lane);
                        }
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint b = bBase + halfSg;
            if (b < nSlices) {
                const size_t groupOff = size_t(b / slicesPerGroup) * groupBytes;
                const uint byteInGroup = (b & (slicesPerGroup - 1u)) * slicePayloadBytes;
                device const char* gp = myRowPtr + groupOff;
                device const uint* pw = (device const uint*)(gp + 4u + byteInGroup);
                float4 cLo, cHi;
                qwg_aq_unpack_word8_codes<BITS>(pw, w, cLo, cHi);
                const half2 sb = *(device const half2*)gp;
                const float sx = float(sb.x), bx = float(sb.y);
                #pragma unroll
                for (uint m = 0u; m < MAX_M; ++m) {
                    if (m < M) {
                        threadgroup const float4* xp = (threadgroup const float4*)(&sRot[sg][halfSg][m * 32u + w * 8u]);
                        const float4 xlo = xp[0], xhi = xp[1];
                        const float4 s4 = xlo + xhi;
                        const float sumW = (s4.x + s4.y) + (s4.z + s4.w);
                        const float rawW = dot(cLo, xlo) + dot(cHi, xhi);
                        acc[m] += fma(fma(-1024.0f, sumW, rawW), sx, bx * sumW);
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        qwg_hc_down_rows4_mr_store<MAX_M>(acc, M, yLow, NDown, row0, rwBase, scale, sg, lane, part4);
        return;
    }
    qwg_hc_norm_inject_bf16_mr<MAX_M>(x, src, inj, normW, injW, yInj, M, rwBase, K, hidden, groups,
                                       scale, realCH, injecting, pow2H, hShift, hMask,
                                       tg - nDownTG, tid, sg, lane, part4, sInv);
}

template <int BITS, int GROUP>
static inline void qwg_hc_up_mix_h32_aq_f32_fast1_body(device const char* upBytes, device const float* hcLow,
                                                       device const float* xn, device float* mixed,
                                                       device float* rotMixed, uint hidden, uint hc, uint R,
                                                       uint2 tg, uint sg, uint lane,
                                                       threadgroup float* sRot, threadgroup float* sMix) {
    const uint b = tg.x, realHC = hc & 0xFFu;
    if (R > 512u || (R & 31u) != 0u || realHC == 0u) return;
    const uint nBlocks = R >> 5u, halfId = lane >> 4u, s = lane & 15u, h0 = b * 32u + sg * 4u, t = tg.y;
    constexpr uint groupBytes = 4u + ((GROUP * BITS) >> 3), slicesPerGroup = GROUP >> 5, slicePayloadBytes = 4u * BITS;
    const uint rowBytes = (R / GROUP) * groupBytes;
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
        float xSum = 0.0f;
        if (qs < nBlocks) {
            threadgroup const float* xg = sRot + (qs << 5u);
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                threadgroup const float4* p4 = (threadgroup const float4*)(xg + w * 8u);
                lo[w] = p4[0]; hi[w] = p4[1];
            }
            xSum = qwg_aq_prescale32_f32_inplace<BITS>(lo, hi);
        }
        float4 u = float4(0.0f);
        if (qs < nBlocks) {
            device const char* r0p = upBytes + (size_t)(c * hidden + h0) * rowBytes;
            if (QW_LOW_GPR) {
                #pragma clang loop unroll(disable)
                for (uint rr = 0u; rr < 4u; ++rr) {
                    const float d = qwg_aq_slice_dot<BITS>(r0p + (size_t)rr * rowBytes + qOff, qByte, lo, hi, xSum);
                    if (rr == 0u) u.x = d; else if (rr == 1u) u.y = d; else if (rr == 2u) u.z = d; else u.w = d;
                }
            } else {
                u.x = qwg_aq_slice_dot<BITS>(r0p + qOff, qByte, lo, hi, xSum);
                u.y = qwg_aq_slice_dot<BITS>(r0p + rowBytes + qOff, qByte, lo, hi, xSum);
                u.z = qwg_aq_slice_dot<BITS>(r0p + 2u * rowBytes + qOff, qByte, lo, hi, xSum);
                u.w = qwg_aq_slice_dot<BITS>(r0p + 3u * rowBytes + qOff, qByte, lo, hi, xSum);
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
        float xSum = 0.0f;
        if (s < nBlocks) {
            threadgroup const float* xg = sRot + (s << 5u);
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                threadgroup const float4* p4 = (threadgroup const float4*)(xg + w * 8u);
                lo[w] = p4[0]; hi[w] = p4[1];
            }
            xSum = qwg_aq_prescale32_f32_inplace<BITS>(lo, hi);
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
                        const float d = qwg_aq_slice_dot<BITS>(r0p + (size_t)rr * rowBytes + hOff, byteInGroup, lo, hi, xSum);
                        if (rr == 0u) u.x = d; else if (rr == 1u) u.y = d; else if (rr == 2u) u.z = d; else u.w = d;
                    }
                } else {
                    u.x = qwg_aq_slice_dot<BITS>(r0p + hOff, byteInGroup, lo, hi, xSum);
                    u.y = qwg_aq_slice_dot<BITS>(r0p + rowBytes + hOff, byteInGroup, lo, hi, xSum);
                    u.z = qwg_aq_slice_dot<BITS>(r0p + 2u * rowBytes + hOff, byteInGroup, lo, hi, xSum);
                    u.w = qwg_aq_slice_dot<BITS>(r0p + 3u * rowBytes + hOff, byteInGroup, lo, hi, xSum);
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
static inline void qwg_hc_norm_down_inject_aq_f32_fast1_body(device const char* downBytes, device const float* x,
                                                             device const float* src, device const float* inj,
                                                             device float* xOut, device const float* normW,
                                                             device float* xn, device float* yLow,
                                                             device const ushort* injW, device float* yInj,
                                                             uint NDown, uint K, uint hidden, float eps, float scale,
                                                             uint CH, uint hasInject, uint2 tgp, uint sg, uint lane,
                                                             threadgroup float4* part4, threadgroup float* sInv) {
    const uint tg = tgp.x, rw = tgp.y, realCH = CH & 0xFFu, nDownTG = (NDown + 3u) >> 2u;
    const uint nTG = nDownTG + realCH, tid = sg * 32u + lane;
    const uint groups = (hidden > 0u && (K % hidden) == 0u) ? (K / hidden) : 0u;
    if (groups == 0u || groups > 4u) return;
    const bool injecting = hasInject != 0u, pow2H = (hidden & (hidden - 1u)) == 0u;
    const uint hShift = ctz(hidden), hMask = hidden - 1u;
    device const float* xr = x + (size_t)rw * K;
    device const float* sr = src + (size_t)rw * hidden;
    device const float* ir = inj + (size_t)rw * groups;
    {
        const float4 sc4 = injecting ? float4(ir[0], groups > 1u ? ir[1] : 0.0f, groups > 2u ? ir[2] : 0.0f,
                                              groups > 3u ? ir[3] : 0.0f) : float4(0.0f);
        const uint hidden4 = hidden >> 2u;
        float4 ss4 = float4(0.0f);
        if (groups == 4u && (hidden4 & 127u) == 0u) {
            device const float4* x0 = (device const float4*)xr;
            device const float4* x1 = x0 + hidden4;
            device const float4* x2 = x1 + hidden4;
            device const float4* x3 = x2 + hidden4;
            device const float4* sr4 = (device const float4*)sr;
            if (QW_LOW_GPR) {
                #pragma clang loop unroll(disable)
                for (uint j = tid; j < hidden4; j += 128u) {
                    float4 v0 = x0[j], v1 = x1[j], v2 = x2[j], v3 = x3[j];
                    if (injecting) {
                        const float4 sv = sr4[j];
                        v0 += sv * sc4.x; v1 += sv * sc4.y; v2 += sv * sc4.z; v3 += sv * sc4.w;
                    }
                    ss4.x += dot(v0, v0); ss4.y += dot(v1, v1); ss4.z += dot(v2, v2); ss4.w += dot(v3, v3);
                }
            } else {
                #pragma unroll(4)
                for (uint j = tid; j < hidden4; j += 128u) {
                    float4 v0 = x0[j], v1 = x1[j], v2 = x2[j], v3 = x3[j];
                    if (injecting) {
                        const float4 sv = sr4[j];
                        v0 += sv * sc4.x; v1 += sv * sc4.y; v2 += sv * sc4.z; v3 += sv * sc4.w;
                    }
                    ss4.x += dot(v0, v0); ss4.y += dot(v1, v1); ss4.z += dot(v2, v2); ss4.w += dot(v3, v3);
                }
            }
        } else {
            if (QW_LOW_GPR) {
                #pragma clang loop unroll(disable)
                for (uint k4 = tid; k4 < (K >> 2u); k4 += 128u) {
                    const uint g = k4 / hidden4;
                    const float4 sel = float4(g == 0u, g == 1u, g == 2u, g == 3u);
                    float4 v = ((device const float4*)xr)[k4];
                    if (injecting) v += ((device const float4*)sr)[k4 - g * hidden4] * dot(sc4, sel);
                    ss4 += sel * dot(v, v);
                }
            } else {
                #pragma unroll(4)
                for (uint k4 = tid; k4 < (K >> 2u); k4 += 128u) {
                    const uint g = k4 / hidden4;
                    const float4 sel = float4(g == 0u, g == 1u, g == 2u, g == 3u);
                    float4 v = ((device const float4*)xr)[k4];
                    if (injecting) v += ((device const float4*)sr)[k4 - g * hidden4] * dot(sc4, sel);
                    ss4 += sel * dot(v, v);
                }
            }
        }
        ss4 = simd_sum(ss4);
        if (lane == 0u) part4[sg] = ss4;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < groups) {
            const float4 t = (part4[0] + part4[1]) + (part4[2] + part4[3]);
            sInv[tid] = 1.0f / sqrt(t[tid] / float(hidden) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    {
        const uint K4 = K >> 2u, chunk = (K4 + nTG - 1u) / nTG;
        const uint b0 = tg * chunk, b1 = min(b0 + chunk, K4);
        for (uint k4 = b0 + tid; k4 < b1; k4 += 128u) {
            const uint k = k4 << 2u, g = pow2H ? (k >> hShift) : (k / hidden);
            const uint sk = (pow2H ? (k & hMask) : (k - g * hidden)) >> 2u;
            float4 v = ((device const float4*)xr)[k4];
            if (injecting) {
                v += ((device const float4*)sr)[sk] * ir[g];
                ((device float4*)(xOut + (size_t)rw * K))[k4] = v;
            }
            ((device float4*)(xn + (size_t)rw * K))[k4] = v * sInv[g] * (1.0f + ((device const float4*)normW)[k4]);
        }
    }
    if (tg < nDownTG) {
        const uint row0 = tg * 4u;
        constexpr uint groupBytes = (GROUP * BITS) / 8 + 4u, slicesPerGroup = uint(GROUP) >> 5u;
        constexpr uint slicePayloadBytes = 4u * uint(BITS);
        const uint rowBytes = (K / GROUP) * groupBytes;
        device const char* r0 = downBytes + (size_t)row0 * rowBytes;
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
                qwg_hc_fwht32_slice_f32(xlo, xhi);
                const float sumX = qwg_aq_prescale32_f32_inplace<BITS>(xlo, xhi);
                const size_t groupOff = size_t(b / slicesPerGroup) * groupBytes;
                const uint byteInGroup = (b & (slicesPerGroup - 1u)) * slicePayloadBytes;
                #pragma clang loop unroll(disable)
                for (uint rr = 0u; rr < 4u; ++rr) {
                    const size_t rOff = (rr < rowsLeft) ? ((size_t)rr * rowBytes) : 0u;
                    const float d = qwg_aq_slice_dot<BITS>(r0 + rOff + groupOff, byteInGroup, xlo, xhi, sumX);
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
                qwg_hc_fwht32_slice_f32(xlo, xhi);
                const float sumX = qwg_aq_prescale32_f32_inplace<BITS>(xlo, xhi);
                const size_t groupOff = size_t(b / slicesPerGroup) * groupBytes;
                const uint byteInGroup = (b & (slicesPerGroup - 1u)) * slicePayloadBytes;
                acc.x += qwg_aq_slice_dot<BITS>(r0 + groupOff, byteInGroup, xlo, xhi, sumX);
                acc.y += qwg_aq_slice_dot<BITS>(r1 + groupOff, byteInGroup, xlo, xhi, sumX);
                acc.z += qwg_aq_slice_dot<BITS>(r2 + groupOff, byteInGroup, xlo, xhi, sumX);
                acc.w += qwg_aq_slice_dot<BITS>(r3 + groupOff, byteInGroup, xlo, xhi, sumX);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qwg_hc_down_rows4_store(acc, yLow, NDown, rw, row0, scale, sg, lane, part4);
        return;
    }
    const uint n = tg - nDownTG;
    device const ushort4* wRow4 = (device const ushort4*)(injW + (size_t)n * K);
    float acc = 0.0f;
    for (uint k4 = tid; k4 < (K >> 2u); k4 += 128u) {
        const uint k = k4 << 2u, g = pow2H ? (k >> hShift) : (k / hidden);
        const uint sk = (pow2H ? (k & hMask) : (k - g * hidden)) >> 2u;
        float4 v = ((device const float4*)xr)[k4];
        if (injecting) v += ((device const float4*)sr)[sk] * ir[g];
        v = v * sInv[g] * (1.0f + ((device const float4*)normW)[k4]);
        const ushort4 u = wRow4[k4];
        const float4 wv = float4(as_type<float>(uint(u.x) << 16u), as_type<float>(uint(u.y) << 16u),
                                 as_type<float>(uint(u.z) << 16u), as_type<float>(uint(u.w) << 16u));
        acc += dot(wv, v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc = simd_sum(acc);
    threadgroup float* partial = (threadgroup float*)part4;
    if (lane == 0u) partial[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float y = (partial[0] + partial[1]) + (partial[2] + partial[3]);
        yInj[(size_t)rw * realCH + n] = 2.0f / (1.0f + exp(-(y / scale)));
    }
}

#define QW_AQ_HC_F32_KERNELS(BITS, GROUP) \
kernel void qwg_hc_norm_down_inject_aq##BITS##_g##GROUP##_f32(device const char*   downBytes [[buffer(0)]], \
                                                              device const float*  x         [[buffer(1)]], \
                                                              device const float*  src       [[buffer(2)]], \
                                                              device const float*  inj       [[buffer(3)]], \
                                                              device float*        xOut      [[buffer(4)]], \
                                                              device const float*  normW     [[buffer(5)]], \
                                                              device float*        xn        [[buffer(6)]], \
                                                              device float*        yLow      [[buffer(7)]], \
                                                              device const ushort* injW      [[buffer(8)]], \
                                                              device float*        yInj      [[buffer(9)]], \
                                                              constant uint&       NDown     [[buffer(10)]], \
                                                              constant uint&       K         [[buffer(11)]], \
                                                              constant uint&       hidden    [[buffer(12)]], \
                                                              constant float&      eps       [[buffer(13)]], \
                                                              constant float&      scale     [[buffer(14)]], \
                                                              constant uint&       CH        [[buffer(15)]], \
                                                              constant uint&       hasInject [[buffer(16)]], \
                                                              uint2 tgp  [[threadgroup_position_in_grid]], \
                                                              uint  sg   [[simdgroup_index_in_threadgroup]], \
                                                              uint  lane [[thread_index_in_simdgroup]]) { \
    if (QW_AQ_SINGLE_ROW) { \
        threadgroup float4 part4[4]; \
        threadgroup float sInv[4]; \
        qwg_hc_norm_down_inject_aq_f32_fast1_body<BITS, GROUP>(downBytes, x, src, inj, xOut, normW, xn, yLow, \
            injW, yInj, NDown, K, hidden, eps, scale, CH, hasInject, tgp, sg, lane, part4, sInv); \
    } else { \
        threadgroup float4 part4[16]; \
        threadgroup float sInv[16]; \
        threadgroup float sRot[4][2][4 * 32]; \
        if (QW_ROW_BUCKET == 2u) { \
            qwg_hc_norm_down_inject_aq_f32_body<BITS, GROUP, 2u, 4u>(downBytes, x, src, inj, xOut, normW, xn, yLow, \
                injW, yInj, NDown, K, hidden, eps, scale, CH, hasInject, tgp, sg, lane, part4, sInv, sRot); \
        } else { \
            qwg_hc_norm_down_inject_aq_f32_body<BITS, GROUP, 4u, 4u>(downBytes, x, src, inj, xOut, normW, xn, yLow, \
                injW, yInj, NDown, K, hidden, eps, scale, CH, hasInject, tgp, sg, lane, part4, sInv, sRot); \
        } \
    } \
} \
kernel void qwg_hc_up_mix_h32_aq##BITS##_g##GROUP##_f32(device const char*  upBytes  [[buffer(0)]], \
                                                        device const float* hcLow    [[buffer(1)]], \
                                                        device const float* xn       [[buffer(2)]], \
                                                        device float*       mixed    [[buffer(3)]], \
                                                        device float*       rotMixed [[buffer(4)]], \
                                                        constant uint&      hidden   [[buffer(5)]], \
                                                        constant uint&      hc       [[buffer(6)]], \
                                                        constant uint&      R        [[buffer(7)]], \
                                                        uint2 tg   [[threadgroup_position_in_grid]], \
                                                        uint  sg   [[simdgroup_index_in_threadgroup]], \
                                                        uint  lane [[thread_index_in_simdgroup]]) { \
    if (QW_AQ_SINGLE_ROW) { \
        threadgroup float sRot1[512]; \
        threadgroup float sMix1[32]; \
        qwg_hc_up_mix_h32_aq_f32_fast1_body<BITS, GROUP>(upBytes, hcLow, xn, mixed, rotMixed, \
            hidden, hc, R, tg, sg, lane, sRot1, sMix1); \
    } else { \
        threadgroup float sRot[4 * 512]; \
        threadgroup float sMix[4 * 32]; \
        if (QW_ROW_BUCKET == 2u) { \
            qwg_hc_up_mix_h32_aq_f32_body<BITS, GROUP, 2u>(upBytes, hcLow, xn, mixed, rotMixed, \
                hidden, hc, R, tg, sg, lane, sRot, sMix); \
        } else { \
            qwg_hc_up_mix_h32_aq_f32_body<BITS, GROUP, 4u>(upBytes, hcLow, xn, mixed, rotMixed, \
                hidden, hc, R, tg, sg, lane, sRot, sMix); \
        } \
    } \
} \
kernel void qwg_hc_down_inject_aq##BITS##_g##GROUP##_f32(device const char*   downBytes [[buffer(0)]], \
                                                         device const float*  xRot      [[buffer(1)]], \
                                                         device float*        yLow      [[buffer(2)]], \
                                                         device const ushort* injW      [[buffer(3)]], \
                                                         device const float*  xXn       [[buffer(4)]], \
                                                         device float*        yInj      [[buffer(5)]], \
                                                         constant uint&       NDown     [[buffer(6)]], \
                                                         constant uint&       K         [[buffer(7)]], \
                                                         constant float&      scale     [[buffer(8)]], \
                                                         constant uint&       CH        [[buffer(9)]], \
                                                         uint2 tgp  [[threadgroup_position_in_grid]], \
                                                         uint  sg   [[simdgroup_index_in_threadgroup]], \
                                                         uint  lane [[thread_index_in_simdgroup]]) { \
    threadgroup float4 part4[4]; \
    qwg_hc_down_inject_aq_f32_body<BITS, GROUP>(downBytes, xRot, yLow, injW, xXn, yInj, NDown, K, scale, CH, tgp, sg, lane, part4); \
}

QW_AQ_HC_F32_KERNELS(2, 32)
QW_AQ_HC_F32_KERNELS(2, 64)
QW_AQ_HC_F32_KERNELS(2, 128)
QW_AQ_HC_F32_KERNELS(2, 256)
QW_AQ_HC_F32_KERNELS(3, 32)
QW_AQ_HC_F32_KERNELS(3, 64)
QW_AQ_HC_F32_KERNELS(3, 128)
QW_AQ_HC_F32_KERNELS(3, 256)
QW_AQ_HC_F32_KERNELS(4, 32)
QW_AQ_HC_F32_KERNELS(4, 64)
QW_AQ_HC_F32_KERNELS(4, 128)
QW_AQ_HC_F32_KERNELS(4, 256)
QW_AQ_HC_F32_KERNELS(6, 32)
QW_AQ_HC_F32_KERNELS(6, 64)
QW_AQ_HC_F32_KERNELS(6, 128)
QW_AQ_HC_F32_KERNELS(6, 256)
QW_AQ_HC_F32_KERNELS(8, 32)
QW_AQ_HC_F32_KERNELS(8, 64)
QW_AQ_HC_F32_KERNELS(8, 128)
QW_AQ_HC_F32_KERNELS(8, 256)
