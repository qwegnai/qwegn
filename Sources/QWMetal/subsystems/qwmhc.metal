// qwmhc.metal — Multi-stream Hyper-Connections (mHC) with Sinkhorn-Knopp doubly-stochastic mixing.
// Generalized via template <uint C> (C = 2 or C = 4), specialized by QW_MHC_STREAMS (FC 220).
#include <metal_stdlib>
#include <metal_simdgroup>
#include "qw_geometry_constants.metalh"
#include "qw_dequant.metalh"
#include "qw_dequant_f32.metalh"
#include "qw_dequant_multi.metalh"
#include "qw_mhc_common.metalh"
#include "qw_vec_pack.metalh"
using namespace metal;

template <uint C>
inline void qwg_mhc_enter_f16_impl(device const char* x, device float* mhcStream,
                                   device float* mhcControls, uint hiddenPacked, uint2 tg, uint tid) {
    const bool inIsF32 = (hiddenPacked & 0x80000000u) != 0u;
    const uint hidden = hiddenPacked & 0x7FFFFFFFu;
    const uint h = tg.x * 256u + tid, t = tg.y;
    if (QW_MHC_SHIFTED && tg.x == 0u && tid < C) {
        mhcControls[(size_t)t * qwg_mhc_ctrl_stride<C>() + C + C * C + tid] = (tid == 0u) ? 1.0f : 0.0f;
    }
    if (h >= hidden) return;
    const size_t idx = (size_t)t * hidden + h;
    const float v = inIsF32 ? ((device const float*)x)[idx] : float(((device const half*)x)[idx]);
    const size_t base = (size_t)t * (C * hidden);
    #pragma unroll
    for (uint c = 0u; c < C; ++c) mhcStream[base + (size_t)c * hidden + h] = v;
}

kernel void qwg_mhc_enter_f16(device const char* x [[buffer(0)]], device float* mhcStream [[buffer(1)]],
                              constant uint& hidden [[buffer(2)]], device float* mhcControls [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (QW_MHC_STREAMS == 4u) qwg_mhc_enter_f16_impl<4u>(x, mhcStream, mhcControls, hidden, tg, tid);
    else qwg_mhc_enter_f16_impl<2u>(x, mhcStream, mhcControls, hidden, tg, tid);
}


template <uint C>
inline void qwg_mhc_router_norm_f16_impl(device float*       mhcStream,
                                         device const float* routerW,
                                         device const float* routerB,
                                         device const half*  normGamma,
                                         device char*        outNorm,
                                         device float*       mhcControls,
                                         uint                hidden,
                                         float               eps,
                                         float               preScale,
                                         uint                iterations,
                                         device const char*  mergeBranchOut,
                                         uint                tg,
                                         uint                sg,
                                         uint                lane,
                                         threadgroup float*  partSS,
                                         threadgroup float*  partDots,
                                         threadgroup float*  sPre,
                                         threadgroup float*  tots) {
    const uint NUM_CTRL = qwg_mhc_ctrl_stride<C>();
    constexpr uint NUM_ROWS = 2u * C + C * C;
    const uint tid = sg * 32u + lane;
    const uint t = tg;
    const uint width = C * hidden;
    const uint width4 = width >> 2u;
    const bool hasMerge = (iterations & 0x80000000u) != 0u;
    const bool inIsF32 = (iterations & 0x40000000u) != 0u;
    const bool outIsF32 = (iterations & 0x20000000u) != 0u;
    const uint realIterations = iterations & 0x1FFFFFFFu;
    const uint activeRows = (realIterations == 0u) ? (2u * C) : NUM_ROWS;
    device float* sBase = mhcStream + (size_t)t * width;

    if (hasMerge) {
        const size_t boOff = (size_t)t * hidden;
        device const float* prevCtrl = mhcControls + (size_t)t * NUM_CTRL;
        float post[C];
        float mix[C * C];
        #pragma unroll
        for (uint c = 0u; c < C; ++c) post[c] = prevCtrl[c];
        #pragma unroll
        for (uint m = 0u; m < C * C; ++m) mix[m] = prevCtrl[C + m];

        for (uint h = tid; h < hidden; h += 256u) {
            float v[C];
            #pragma unroll
            for (uint c = 0u; c < C; ++c) v[c] = sBase[(size_t)c * hidden + h];
            const float b = inIsF32
                ? ((device const float*)mergeBranchOut)[boOff + h]
                : float(((device const half*)mergeBranchOut)[boOff + h]);
            #pragma unroll
            for (uint i = 0u; i < C; ++i) {
                float ns = post[i] * b;
                #pragma unroll
                for (uint j = 0u; j < C; ++j) {
                    ns = fma(mix[i * C + j], v[j], ns);
                }
                sBase[(size_t)i * hidden + h] = ns;
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    float ss = 0.0f;
    float acc[NUM_ROWS];
    #pragma unroll
    for (uint r = 0u; r < NUM_ROWS; ++r) acc[r] = 0.0f;

    device const float4* sr4 = (device const float4*)sBase;
    for (uint k4 = tid; k4 < width4; k4 += 256u) {
        const float4 v = sr4[k4];
        ss += dot(v, v);
        #pragma unroll
        for (uint r = 0u; r < NUM_ROWS; ++r) {
            if (r >= activeRows) break;
            acc[r] += dot(v, ((device const float4*)(routerW + (size_t)r * width))[k4]);
        }
    }

    ss = simd_sum(ss);
    #pragma unroll
    for (uint r = 0u; r < NUM_ROWS; ++r) {
        acc[r] = simd_sum(acc[r]);
    }

    if (lane == 0u) {
        partSS[sg] = ss;
        #pragma unroll
        for (uint r = 0u; r < NUM_ROWS; ++r) {
            partDots[sg * NUM_ROWS + r] = acc[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (C == 2u) {
        if (sg == 0u) {
            if (lane < 9u) {
                float a = 0.0f;
                if (lane == 0u) {
                    for (uint i = 0u; i < 8u; ++i) a += partSS[i];
                } else {
                    const uint r = lane - 1u;
                    for (uint i = 0u; i < 8u; ++i) a += partDots[i * NUM_ROWS + r];
                }
                tots[lane] = a;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            qwg_mhc_controls2_simd(tots, width, eps, preScale, realIterations, routerB,
                                   mhcControls + (size_t)t * NUM_CTRL, sPre, lane, true);
        }
    } else if (tid == 0u) {
        float totSS = 0.0f;
        float tot[NUM_ROWS];
        #pragma unroll
        for (uint r = 0u; r < NUM_ROWS; ++r) tot[r] = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            totSS += partSS[i];
            #pragma unroll
            for (uint r = 0u; r < NUM_ROWS; ++r) {
                tot[r] += partDots[i * NUM_ROWS + r];
            }
        }
        qwg_mhc_controls<C>(tot, totSS, width, eps, preScale, realIterations, routerB,
                            mhcControls + (size_t)t * NUM_CTRL, sPre);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device char* outRow = outNorm + (size_t)t * hidden * (outIsF32 ? 4u : 2u);
    qwg_mhc_branch_norm<C>(sBase, normGamma, outRow, hidden, eps,
                           sPre, tid, sg, lane, partSS, outIsF32);
}

kernel void qwg_mhc_router_norm_f16(device float*       mhcStream      [[buffer(0)]],
                                    device const float* routerW        [[buffer(1)]],
                                    device const float* routerB        [[buffer(2)]],
                                    device const half*  normGamma      [[buffer(3)]],
                                    device char*        outNorm        [[buffer(4)]],
                                    device float*       mhcControls    [[buffer(5)]],
                                    constant uint&      hidden         [[buffer(6)]],
                                    constant float&     eps            [[buffer(7)]],
                                    constant float&     preScale       [[buffer(8)]],
                                    constant uint&      iterations     [[buffer(9)]],
                                    device const char*  mergeBranchOut [[buffer(10)]],
                                    uint tg   [[threadgroup_position_in_grid]],
                                    uint sg   [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partSS[8];
    threadgroup float partDots[8 * 24];
    threadgroup float sPre[4];
    threadgroup float tots[9];
    if (QW_MHC_STREAMS == 4u) {
        qwg_mhc_router_norm_f16_impl<4u>(mhcStream, routerW, routerB, normGamma, outNorm,
                                         mhcControls, hidden, eps, preScale, iterations,
                                         mergeBranchOut, tg, sg, lane, partSS, partDots, sPre, tots);
    } else {
        qwg_mhc_router_norm_f16_impl<2u>(mhcStream, routerW, routerB, normGamma, outNorm,
                                         mhcControls, hidden, eps, preScale, iterations,
                                         mergeBranchOut, tg, sg, lane, partSS, partDots, sPre, tots);
    }
}

// Split router-norm for decode/verify: the fused kernel reads the f32 router from one
// threadgroup per row; here ceil(hidden/64) threadgroups compute partial dots (with the
// deferred merge fused) and a per-row finalize runs the controls + branch-norm tail.
constant constexpr uint QW_MHC_PART_THREADS = 64u;
constant constexpr uint QW_MHC_PART_RG = 4u;
constant constexpr uint QW_MHC_FIN_SLICE = 256u;

template <uint C>
inline void qwg_mhc_router_partial_impl(device float*       mhcStream,
                                        device const float* routerW,
                                        device float*       mhcControls,
                                        device const char*  mergeBranchOut,
                                        device float*       partials,
                                        uint                hidden,
                                        uint                iterations,
                                        uint2               tg,
                                        uint                sg,
                                        uint                lane,
                                        threadgroup float*  red) {
    const uint NUM_CTRL = qwg_mhc_ctrl_stride<C>();
    constexpr uint NUM_ROWS = 2u * C + C * C;
    constexpr uint NUM_GRAM = C * (C + 1u) / 2u;
    constexpr uint NUM_OUT = NUM_ROWS + 1u + NUM_GRAM;
    constexpr uint NUM_SG = QW_MHC_PART_THREADS * QW_MHC_PART_RG / 32u;
    const uint tid = sg * 32u + lane;
    const uint rg = tid / QW_MHC_PART_THREADS, p = tg.x, t = tg.y;
    if (QW_MHC_SHIFTED && p == 0u && tid < C) {
        device float* ct = mhcControls + (size_t)t * NUM_CTRL;
        ct[C + C * C + C + tid] = ct[C + C * C + tid];
    }
    const uint nParts = (hidden + QW_MHC_PART_THREADS - 1u) / QW_MHC_PART_THREADS;
    const uint width = C * hidden;
    const uint h = p * QW_MHC_PART_THREADS + (tid % QW_MHC_PART_THREADS);
    const bool hasMerge = (iterations & 0x80000000u) != 0u;
    const bool inIsF32 = (iterations & 0x40000000u) != 0u;
    const uint activeRows = ((iterations & 0x1FFFFFFFu) == 0u) ? (2u * C) : NUM_ROWS;
    device float* sBase = mhcStream + (size_t)t * width;

    float v[C];
    #pragma unroll
    for (uint c = 0u; c < C; ++c) v[c] = 0.0f;
    if (h < hidden) {
        #pragma unroll
        for (uint c = 0u; c < C; ++c) v[c] = sBase[(size_t)c * hidden + h];
        if (hasMerge) {
            device const float* prevCtrl = mhcControls + (size_t)t * NUM_CTRL;
            const size_t boIdx = (size_t)t * hidden + h;
            const float b = inIsF32
                ? ((device const float*)mergeBranchOut)[boIdx]
                : float(((device const half*)mergeBranchOut)[boIdx]);
            float nv[C];
            #pragma unroll
            for (uint i = 0u; i < C; ++i) {
                float ns = prevCtrl[i] * b;
                #pragma unroll
                for (uint j = 0u; j < C; ++j) ns = fma(prevCtrl[C + i * C + j], v[j], ns);
                nv[i] = ns;
            }
            #pragma unroll
            for (uint i = 0u; i < C; ++i) v[i] = nv[i];
        }
    }
    if (hasMerge) {
        // Every row group must read the pre-merge stream before group 0 overwrites it.
        threadgroup_barrier(mem_flags::mem_device);
        if (rg == 0u && h < hidden) {
            #pragma unroll
            for (uint i = 0u; i < C; ++i) sBase[(size_t)i * hidden + h] = v[i];
        }
    }

    float ss = 0.0f;
    float acc[NUM_ROWS];
    #pragma unroll
    for (uint c = 0u; c < C; ++c) ss = fma(v[c], v[c], ss);
    #pragma unroll
    for (uint r = 0u; r < NUM_ROWS; ++r) {
        float a = 0.0f;
        if (r < activeRows && h < hidden && (r % QW_MHC_PART_RG) == rg) {
            device const float* wr = routerW + (size_t)r * width + h;
            #pragma unroll
            for (uint c = 0u; c < C; ++c) a = fma(v[c], wr[c * hidden], a);
        }
        acc[r] = (r < activeRows && (r % QW_MHC_PART_RG) == rg) ? simd_sum(a) : 0.0f;
    }
    // Stream Gram entries let the finalize derive the branch RMS (pre^T G pre) without a
    // second full pass, so it can spread the branch norm over many threadgroups.
    float gram[NUM_GRAM];
    {
        uint k = 0u;
        #pragma unroll
        for (uint c = 0u; c < C; ++c) {
            #pragma unroll
            for (uint d = c; d < C; ++d) gram[k++] = (rg == 0u) ? simd_sum(v[c] * v[d]) : 0.0f;
        }
    }
    ss = (rg == 0u) ? simd_sum(ss) : 0.0f;
    if (lane == 0u) {
        red[sg * NUM_OUT] = ss;
        #pragma unroll
        for (uint r = 0u; r < NUM_ROWS; ++r) red[sg * NUM_OUT + 1u + r] = acc[r];
        #pragma unroll
        for (uint k = 0u; k < NUM_GRAM; ++k) red[sg * NUM_OUT + 1u + NUM_ROWS + k] = gram[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < NUM_OUT) {
        float a = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < NUM_SG; ++i) a += red[i * NUM_OUT + tid];
        partials[((size_t)t * nParts + p) * NUM_OUT + tid] = a;
    }
}

kernel void qwg_mhc_router_partial_f32(device float*       mhcStream      [[buffer(0)]],
                                       device const float* routerW        [[buffer(1)]],
                                       device float*       mhcControls    [[buffer(2)]],
                                       device const char*  mergeBranchOut [[buffer(3)]],
                                       device float*       partials       [[buffer(4)]],
                                       constant uint&      hidden         [[buffer(5)]],
                                       constant uint&      iterations     [[buffer(6)]],
                                       uint2 tg   [[threadgroup_position_in_grid]],
                                       uint  sg   [[simdgroup_index_in_threadgroup]],
                                       uint  lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[(QW_MHC_PART_THREADS * QW_MHC_PART_RG / 32u) * 35u];
    if (QW_MHC_STREAMS == 4u) {
        qwg_mhc_router_partial_impl<4u>(mhcStream, routerW, mhcControls, mergeBranchOut, partials,
                                        hidden, iterations, tg, sg, lane, red);
    } else {
        qwg_mhc_router_partial_impl<2u>(mhcStream, routerW, mhcControls, mergeBranchOut, partials,
                                        hidden, iterations, tg, sg, lane, red);
    }
}

template <uint C, bool EMIT_MOE>
inline void qwg_mhc_router_finalize_impl(device const float* mhcStream,
                                         device const float* partials,
                                         device const float* routerB,
                                         device const half*  normGamma,
                                         device char*        outNorm,
                                         device float*       mhcControls,
                                         uint                hiddenPacked,
                                         float               eps,
                                         float               preScale,
                                         uint                iterations,
                                         uint2               tg,
                                         uint                sg,
                                         uint                lane,
                                         threadgroup float*  tots,
                                         threadgroup float*  sPre,
                                         device float*       xRot32,
                                         device float*       xPlain32,
                                         threadgroup uint4*  shOutU4) {
    const uint NUM_CTRL = qwg_mhc_ctrl_stride<C>();
    constexpr uint NUM_ROWS = 2u * C + C * C;
    constexpr uint NUM_GRAM = C * (C + 1u) / 2u;
    constexpr uint NUM_OUT = NUM_ROWS + 1u + NUM_GRAM;
    const bool skipRot32 = EMIT_MOE && ((hiddenPacked & 0x80000000u) != 0u);
    const uint hidden = hiddenPacked & 0x7FFFFFFFu;
    const bool outIsF32 = (iterations & 0x20000000u) != 0u;
    const uint realIterations = iterations & 0x1FFFFFFFu;
    const uint tid = sg * 32u + lane;
    const uint slice = tg.x;
    const uint t = tg.y;
    const bool writeCtrl = slice == 0u;
    const uint width = C * hidden;
    const uint nParts = (hidden + QW_MHC_PART_THREADS - 1u) / QW_MHC_PART_THREADS;
    device const float* part = partials + (size_t)t * nParts * NUM_OUT;
    // Each simdgroup reduces outputs sg, sg+8, ...; lanes stride over parts so loads issue in parallel.
    for (uint o = sg; o < NUM_OUT; o += 8u) {
        float a = 0.0f;
        for (uint p = lane; p < nParts; p += 32u) a += part[p * NUM_OUT + o];
        a = simd_sum(a);
        if (lane == 0u) tots[o] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Every slice threadgroup recomputes the (cheap) controls; only slice 0 stores them.
    if constexpr (C == 4u) {
        if (sg == 0u) {
            qwg_mhc_controls4_simd(tots, width, eps, preScale, realIterations, routerB,
                                   mhcControls + (size_t)t * NUM_CTRL, sPre, lane, writeCtrl, true);
        }
    } else if constexpr (C == 2u) {
        if (sg == 0u) {
            qwg_mhc_controls2_simd(tots, width, eps, preScale, realIterations, routerB,
                                   mhcControls + (size_t)t * NUM_CTRL, sPre, lane, writeCtrl);
        }
    } else if (tid == 0u) {
        float tot[NUM_ROWS];
        #pragma unroll
        for (uint r = 0u; r < NUM_ROWS; ++r) tot[r] = tots[1u + r];
        qwg_mhc_controls<C>(tot, tots[0], width, eps, preScale, realIterations, routerB,
                            mhcControls + (size_t)t * NUM_CTRL, sPre, writeCtrl, true);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float pre[C];
    #pragma unroll
    for (uint c = 0u; c < C; ++c) pre[c] = sPre[c];
    float ssBranch = 0.0f;
    {
        uint k = 0u;
        #pragma unroll
        for (uint c = 0u; c < C; ++c) {
            #pragma unroll
            for (uint d = c; d < C; ++d) {
                const float g = tots[1u + NUM_ROWS + k++];
                ssBranch = fma((c == d ? 1.0f : 2.0f) * pre[c] * pre[d], g, ssBranch);
            }
        }
    }
    const float rstdBranch = rsqrt(max(ssBranch, 0.0f) / float(hidden) + eps);

    device const float* sBase = mhcStream + (size_t)t * width;
    const size_t dstRowOff = (size_t)t * hidden;
    const uint h = slice * QW_MHC_FIN_SLICE + tid;
    float bv = 0.0f;
    if (h < hidden) {
        #pragma unroll
        for (uint c = 0u; c < C; ++c) bv = fma(pre[c], sBase[(size_t)c * hidden + h], bv);
    }
    float v = bv * rstdBranch * (1.0f + (h < hidden ? float(normGamma[h]) : 0.0f));
    v = qwg_fwht32_lane_f32(v, lane);
    const half yH = half(v);
    if (h < hidden) {
        if (outIsF32) ((device float*)outNorm)[dstRowOff + h] = v;
        else ((device half*)outNorm)[dstRowOff + h] = yH;
    }
    if (EMIT_MOE) {
        ((threadgroup half*)shOutU4)[tid] = (h < hidden) ? yH : half(0.0h);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hiddenU4 = hidden >> 3u;
        if (tid < 32u) {
            const uint u = slice * (QW_MHC_FIN_SLICE >> 3u) + tid;
            if (u < hiddenU4) {
                const uint4 w = shOutU4[tid];
                half hv[8];
                qwg_unpack_u4_h8(w, hv);
                float f[8];
                device float* rRow = xRot32 + (size_t)t * hidden + u * 8u;
                device float* pRow = xPlain32 + (size_t)t * hidden + u * 8u;
                for (int i = 0; i < 8; i++) {
                    f[i] = float(hv[i]);
                    if (!skipRot32) rRow[i] = f[i];
                }
                if (QW_FWHT_ROTATED) {
                    half hi[8], lo[8];
                    fwht32_f32_to_split_h8(f, hi, lo, tid);
                    for (int i = 0; i < 8; i++) pRow[i] = float(hi[i]) + float(lo[i]);
                } else {
                    for (int i = 0; i < 8; i++) pRow[i] = f[i];
                }
            }
        }
    }
}

kernel void qwg_mhc_router_finalize_f16(device const float* mhcStream   [[buffer(0)]],
                                        device const float* partials    [[buffer(1)]],
                                        device const float* routerB     [[buffer(2)]],
                                        device const half*  normGamma   [[buffer(3)]],
                                        device char*        outNorm     [[buffer(4)]],
                                        device float*       mhcControls [[buffer(5)]],
                                        constant uint&      hidden      [[buffer(6)]],
                                        constant float&     eps         [[buffer(7)]],
                                        constant float&     preScale    [[buffer(8)]],
                                        constant uint&      iterations  [[buffer(9)]],
                                        uint2 tg  [[threadgroup_position_in_grid]],
                                        uint sg   [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tots[35];
    threadgroup float sPre[4];
    if (QW_MHC_STREAMS == 4u) {
        qwg_mhc_router_finalize_impl<4u, false>(mhcStream, partials, routerB, normGamma, outNorm, mhcControls,
                                                hidden, eps, preScale, iterations, tg, sg, lane,
                                                tots, sPre, nullptr, nullptr, nullptr);
    } else {
        qwg_mhc_router_finalize_impl<2u, false>(mhcStream, partials, routerB, normGamma, outNorm, mhcControls,
                                                hidden, eps, preScale, iterations, tg, sg, lane,
                                                tots, sPre, nullptr, nullptr, nullptr);
    }
}

kernel void qwg_mhc_router_finalize_moe_f16(device const float* mhcStream   [[buffer(0)]],
                                            device const float* partials    [[buffer(1)]],
                                            device const float* routerB     [[buffer(2)]],
                                            device const half*  normGamma   [[buffer(3)]],
                                            device char*        outNorm     [[buffer(4)]],
                                            device float*       mhcControls [[buffer(5)]],
                                            constant uint&      hidden      [[buffer(6)]],
                                            constant float&     eps         [[buffer(7)]],
                                            constant float&     preScale    [[buffer(8)]],
                                            constant uint&      iterations  [[buffer(9)]],
                                            device float*       xRot32      [[buffer(10)]],
                                            device float*       xPlain32    [[buffer(11)]],
                                            uint2 tg  [[threadgroup_position_in_grid]],
                                            uint sg   [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tots[35];
    threadgroup float sPre[4];
    threadgroup uint4 shOutU4[QW_MHC_FIN_SLICE >> 3u];
    if (QW_MHC_STREAMS == 4u) {
        qwg_mhc_router_finalize_impl<4u, true>(mhcStream, partials, routerB, normGamma, outNorm, mhcControls,
                                               hidden, eps, preScale, iterations, tg, sg, lane,
                                               tots, sPre, xRot32, xPlain32, shOutU4);
    } else {
        qwg_mhc_router_finalize_impl<2u, true>(mhcStream, partials, routerB, normGamma, outNorm, mhcControls,
                                               hidden, eps, preScale, iterations, tg, sg, lane,
                                               tots, sPre, xRot32, xPlain32, shOutU4);
    }
}

template <uint C>
inline void qwg_mhc_merge_f16_impl(device float*       mhcStream,
                                   device const char*  branchOut,
                                   device const float* mhcControls,
                                   device char*        xOut,
                                   device const half*  nextGamma,
                                   device char*        nextNormOut,
                                   uint                hidden,
                                   float               eps,
                                   uint                flags,
                                   uint                tg,
                                   uint                sg,
                                   uint                lane,
                                   threadgroup float*  partSS) {
    const uint NUM_CTRL = qwg_mhc_ctrl_stride<C>();
    constexpr float INV_C = 1.0f / float(C);
    const uint tid = sg * 32u + lane, t = tg, width = C * hidden;
    device float* sBase = mhcStream + (size_t)t * width;
    const size_t rowOff = (size_t)t * hidden;
    device const float* ctrl = mhcControls + (size_t)t * NUM_CTRL;

    float post[C], mix[C * C], preMix[C];
    #pragma unroll
    for (uint c = 0u; c < C; ++c) { post[c] = ctrl[c]; preMix[c] = QW_MHC_SHIFTED ? ctrl[C + C * C + c] : INV_C; }
    #pragma unroll
    for (uint m = 0u; m < C * C; ++m) mix[m] = ctrl[C + m];

    const bool isLeave = (flags & 1u) != 0u;
    const bool hasNextNorm = (flags & 2u) != 0u;
    const bool inIsF32 = (flags & 4u) != 0u;
    const bool outIsF32 = (flags & 8u) != 0u;
    const bool nextNormIsF32 = (flags & 16u) != 0u;

    float ss = 0.0f;
    for (uint h = tid; h < hidden; h += 256u) {
        float v[C];
        #pragma unroll
        for (uint c = 0u; c < C; ++c) v[c] = sBase[(size_t)c * hidden + h];
        const float b = inIsF32
            ? ((device const float*)branchOut)[rowOff + h]
            : float(((device const half*)branchOut)[rowOff + h]);
        float sumS = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < C; ++i) {
            float ns = post[i] * b;
            #pragma unroll
            for (uint j = 0u; j < C; ++j) {
                ns = fma(mix[i * C + j], v[j], ns);
            }
            sBase[(size_t)i * hidden + h] = ns;
            sumS = QW_MHC_SHIFTED ? fma(preMix[i], ns, sumS) : (sumS + ns);
        }
        if (isLeave) {
            if (QW_MHC_SHIFTED) {
                if (outIsF32) ((device float*)xOut)[rowOff + h] = sumS;
                else ((device half*)xOut)[rowOff + h] = half(clamp(sumS, -65504.0f, 65504.0f));
                ss += sumS * sumS;
            } else if (outIsF32) {
                const float xf = INV_C * sumS; ((device float*)xOut)[rowOff + h] = xf; ss += xf * xf;
            } else {
                const half xh = half(INV_C * sumS); ((device half*)xOut)[rowOff + h] = xh;
                const float xf = float(xh); ss += xf * xf;
            }
        }
    }

    if (hasNextNorm) {
        ss = simd_sum(ss);
        if (lane == 0u) partSS[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float totSS = 0.0f;
        for (uint i = 0u; i < 8u; ++i) totSS += partSS[i];
        const float rstd = rsqrt(totSS / float(hidden) + eps);
        const uint lim = (hidden + 255u) & ~255u;
        for (uint b0 = 0u; b0 < lim; b0 += 256u) {
            const uint h = b0 + tid;
            float xf = 0.0f;
            if (h < hidden) {
                if (outIsF32) { xf = ((device const float*)xOut)[rowOff + h]; }
                else if (QW_MHC_SHIFTED) {
                    #pragma unroll
                    for (uint i = 0u; i < C; ++i) xf = fma(preMix[i], sBase[(size_t)i * hidden + h], xf);
                } else { xf = float(((device const half*)xOut)[rowOff + h]); }
            }
            float v = (h < hidden) ? (xf * rstd * (1.0f + float(nextGamma[h]))) : 0.0f;
            v = qwg_fwht32_lane_f32(v, lane);
            if (h < hidden) {
                if (nextNormIsF32) ((device float*)nextNormOut)[rowOff + h] = v;
                else ((device half*)nextNormOut)[rowOff + h] = half(v);
            }
        }
    }
}

kernel void qwg_mhc_merge_f16(device float*       mhcStream   [[buffer(0)]],
                              device const char*  branchOut   [[buffer(1)]],
                              device const float* mhcControls [[buffer(2)]],
                              device char*        xOut        [[buffer(3)]],
                              device const half*  nextGamma   [[buffer(4)]],
                              device char*        nextNormOut [[buffer(5)]],
                              constant uint&      hidden      [[buffer(6)]],
                              constant float&     eps         [[buffer(7)]],
                              constant uint&      flags       [[buffer(8)]],
                              uint tg   [[threadgroup_position_in_grid]],
                              uint sg   [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partSS[8];
    if (QW_MHC_STREAMS == 4u) {
        qwg_mhc_merge_f16_impl<4u>(mhcStream, branchOut, mhcControls, xOut, nextGamma,
                                   nextNormOut, hidden, eps, flags, tg, sg, lane, partSS);
    } else {
        qwg_mhc_merge_f16_impl<2u>(mhcStream, branchOut, mhcControls, xOut, nextGamma,
                                   nextNormOut, hidden, eps, flags, tg, sg, lane, partSS);
    }
}

// Learned C->1 stream contraction (hc_head) with optional fused RMSNorm + H_32 rotation.
// Reads mhcStream read-only so NextN/ECHO layers can consume the uncontracted multi-stream residual.
template <uint C>
inline void qwg_mhc_exit_head_f16_impl(device const float* mhcStream,
                                       device const float* headW,
                                       device const float* headB,
                                       device const half*  normGamma,
                                       device half*        outNorm,
                                       device float*       outRot32,
                                       uint                hidden,
                                       float               eps,
                                       float               preScale,
                                       uint                flags,
                                       uint                tg,
                                       uint                sg,
                                       uint                lane,
                                       threadgroup float*  partSS,
                                       threadgroup float*  partDots,
                                       threadgroup float*  sPre) {
    const uint tid = sg * 32u + lane;
    const uint width = C * hidden;
    const uint width4 = width >> 2u;
    device const float* sBase = mhcStream + (size_t)tg * width;

    float ss = 0.0f;
    float acc[C];
    #pragma unroll
    for (uint c = 0u; c < C; ++c) acc[c] = 0.0f;
    device const float4* sr4 = (device const float4*)sBase;
    for (uint k4 = tid; k4 < width4; k4 += 256u) {
        const float4 v = sr4[k4];
        ss += dot(v, v);
        #pragma unroll
        for (uint c = 0u; c < C; ++c) {
            device const float4* wr4 = (device const float4*)(headW + (size_t)c * width);
            acc[c] += dot(v, wr4[k4]);
        }
    }
    ss = simd_sum(ss);
    #pragma unroll
    for (uint c = 0u; c < C; ++c) acc[c] = simd_sum(acc[c]);
    if (lane == 0u) {
        partSS[sg] = ss;
        #pragma unroll
        for (uint c = 0u; c < C; ++c) partDots[sg * C + c] = acc[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float totSS = 0.0f;
        float tot[C];
        #pragma unroll
        for (uint c = 0u; c < C; ++c) tot[c] = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            totSS += partSS[i];
            #pragma unroll
            for (uint c = 0u; c < C; ++c) tot[c] += partDots[i * C + c];
        }
        const float rstd = rsqrt(totSS / float(width) + eps);
        const float hcEps = (C == 4u) ? QW_FC_MHC_HC_EPS : 0.0f;
        #pragma unroll
        for (uint c = 0u; c < C; ++c) {
            const float lPre = tot[c] * rstd + headB[c];
            sPre[c] = (1.0f / (1.0f + exp(-lPre))) * preScale + hcEps;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool applyNorm = (flags & 1u) != 0u;
    const bool writeRot32 = (flags & 2u) != 0u;
    float pre[C];
    #pragma unroll
    for (uint c = 0u; c < C; ++c) pre[c] = sPre[c];
    device half* dst16 = outNorm + (size_t)tg * hidden;
    device float* dst32 = outRot32 + (size_t)tg * hidden;
    if (!applyNorm) {
        for (uint h = tid; h < hidden; h += 256u) {
            float bv = 0.0f;
            #pragma unroll
            for (uint c = 0u; c < C; ++c) bv = fma(pre[c], sBase[(size_t)c * hidden + h], bv);
            dst16[h] = half(bv);
            if (writeRot32) dst32[h] = bv;
        }
        return;
    }

    float bss = 0.0f;
    float regB[16];
    const bool cached = hidden <= 4096u;
    if (cached) {
        #pragma unroll
        for (uint it = 0u; it < 16u; ++it) {
            const uint h = it * 256u + tid;
            float bv = 0.0f;
            if (h < hidden) {
                #pragma unroll
                for (uint c = 0u; c < C; ++c) bv = fma(pre[c], sBase[(size_t)c * hidden + h], bv);
                bss = fma(bv, bv, bss);
            }
            regB[it] = bv;
        }
    } else {
        for (uint h = tid; h < hidden; h += 256u) {
            float bv = 0.0f;
            #pragma unroll
            for (uint c = 0u; c < C; ++c) bv = fma(pre[c], sBase[(size_t)c * hidden + h], bv);
            bss = fma(bv, bv, bss);
        }
    }
    bss = simd_sum(bss);
    if (lane == 0u) partSS[sg] = bss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totBSS = 0.0f;
    for (uint i = 0u; i < 8u; ++i) totBSS += partSS[i];
    const float rstdOut = rsqrt(totBSS / float(hidden) + eps);
    if (cached) {
        #pragma unroll
        for (uint it = 0u; it < 16u; ++it) {
            if (it * 256u >= hidden) break;
            const uint h = it * 256u + tid;
            float v = qwg_fwht32_lane_f32(regB[it] * rstdOut * (1.0f + (h < hidden ? float(normGamma[h]) : 0.0f)), lane);
            if (h < hidden) { dst16[h] = half(v); if (writeRot32) dst32[h] = v; }
        }
    } else {
        const uint lim = (hidden + 255u) & ~255u;
        for (uint b0 = 0u; b0 < lim; b0 += 256u) {
            const uint h = b0 + tid;
            float bv = 0.0f;
            if (h < hidden) {
                #pragma unroll
                for (uint c = 0u; c < C; ++c) bv = fma(pre[c], sBase[(size_t)c * hidden + h], bv);
            }
            float v = qwg_fwht32_lane_f32(bv * rstdOut * (1.0f + (h < hidden ? float(normGamma[h]) : 0.0f)), lane);
            if (h < hidden) { dst16[h] = half(v); if (writeRot32) dst32[h] = v; }
        }
    }
}

kernel void qwg_mhc_exit_head_f16(device const float* mhcStream [[buffer(0)]], device const float* headW [[buffer(1)]],
                                  device const float* headB [[buffer(2)]], device const half* normGamma [[buffer(3)]],
                                  device half* outNorm [[buffer(4)]], device float* outRot32 [[buffer(5)]],
                                  constant uint& hidden [[buffer(6)]], constant float& eps [[buffer(7)]],
                                  constant float& preScale [[buffer(8)]], constant uint& flags [[buffer(9)]],
                                  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partSS[8], partDots[32], sPre[4];
    if (QW_MHC_STREAMS == 4u) {
        qwg_mhc_exit_head_f16_impl<4u>(mhcStream, headW, headB, normGamma, outNorm, outRot32,
                                       hidden, eps, preScale, flags, tg, sg, lane, partSS, partDots, sPre);
    } else {
        qwg_mhc_exit_head_f16_impl<2u>(mhcStream, headW, headB, normGamma, outNorm, outRot32,
                                       hidden, eps, preScale, flags, tg, sg, lane, partSS, partDots, sPre);
    }
}

kernel void qwg_echo_stream_init_f16(device const half* hProjOut   [[buffer(0)]],
                                     device const half* eProjOut   [[buffer(1)]],
                                     device float*      echoStream [[buffer(2)]],
                                     constant uint&     hidden     [[buffer(3)]],
                                     uint2 tg  [[threadgroup_position_in_grid]],
                                     uint  tid [[thread_index_in_threadgroup]]) {
    const uint h = tg.x * 256u + tid;
    if (h >= hidden) return;
    const uint r = tg.y;
    const uint C = QW_MHC_STREAMS;
    const float ev = float(eProjOut[(size_t)r * hidden + h]);
    const size_t base = (size_t)r * C * hidden + h;
    for (uint s = 0u; s < C; ++s) {
        echoStream[base + (size_t)s * hidden] = float(hProjOut[base + (size_t)s * hidden]) + ev;
    }
}
