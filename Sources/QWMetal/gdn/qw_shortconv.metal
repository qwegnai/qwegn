// qw_shortconv.metal — 2D-tiled parallel depthwise causal & centered isolated 1D ShortConv (K=3..7, FP32 acc).
#include <metal_stdlib>
using namespace metal;

#define QW_SHORTCONV_T_TILE 64u

struct QWShortConvParams {
    uint seqLen;
    uint channels;
    uint kernelSize;
    uint hasBias;
    uint mediaPrefixLen;
    uint hasStateIn;
    uint hasStateOut;
    uint tTile;
};

template <uint K>
static inline void qwg_shortconv_causal_fixed(device const half* x, device const half* wd,
                                              device const half* stateIn, device half* out,
                                              device half* stateOut, constant QWShortConvParams& p,
                                              uint d, uint tStart, uint tEnd, float b) {
    constexpr uint S = K - 1u;
    float wReg[K];
    #pragma unroll
    for (uint j = 0u; j < K; ++j) wReg[j] = float(wd[j]);
    float win[S];
    #pragma unroll
    for (uint s = 0u; s < S; ++s) {
        const uint back = S - s;
        if (tStart >= back) {
            win[s] = float(x[(size_t)(tStart - back) * p.channels + d]);
        } else {
            win[s] = (p.hasStateIn != 0u) ? float(stateIn[(size_t)(s + tStart) * p.channels + d]) : 0.0f;
        }
    }
    for (uint t = tStart; t < tEnd; ++t) {
        const float xCur = float(x[(size_t)t * p.channels + d]);
        float acc = fma(xCur, wReg[K - 1u], b);
        #pragma unroll
        for (uint s = 0u; s < S; ++s) acc = fma(win[s], wReg[s], acc);
        out[(size_t)t * p.channels + d] = half(acc);
        #pragma unroll
        for (uint s = 0u; s + 1u < S; ++s) win[s] = win[s + 1u];
        win[S - 1u] = xCur;
    }
    if (p.hasStateOut != 0u && tEnd == p.seqLen) {
        #pragma unroll
        for (uint s = 0u; s < S; ++s) stateOut[(size_t)s * p.channels + d] = half(win[s]);
    }
}

kernel void qwg_shortconv_causal_f16(
    device const half*     x       [[buffer(0)]],
    device const half*     weight  [[buffer(1)]],
    device const half*     bias    [[buffer(2)]],
    device const half*     stateIn [[buffer(3)]],
    device half*           out     [[buffer(4)]],
    device half*           stateOut[[buffer(5)]],
    constant QWShortConvParams& p  [[buffer(6)]],
    uint2 tid                      [[thread_position_in_grid]]
) {
    const uint d = tid.x;
    const uint tTile = max(1u, p.tTile);
    const uint tStart = tid.y * tTile;
    if (d >= p.channels || tStart >= p.seqLen) return;
    const uint tEnd = min(p.seqLen, tStart + tTile);
    const uint k = min(p.kernelSize, 16u);
    const float b = (p.hasBias != 0u) ? float(bias[d]) : 0.0f;
    device const half* wd = weight + (size_t)d * k;
    if (k == 3u) { qwg_shortconv_causal_fixed<3u>(x, wd, stateIn, out, stateOut, p, d, tStart, tEnd, b); return; }
    if (k == 4u) { qwg_shortconv_causal_fixed<4u>(x, wd, stateIn, out, stateOut, p, d, tStart, tEnd, b); return; }

    const uint stateRows = (k > 1u) ? (k - 1u) : 0u;
    for (uint t = tStart; t < tEnd; ++t) {
        const float xCur = float(x[(size_t)t * p.channels + d]);
        float acc = fma(xCur, float(wd[k - 1u]), b);
        for (uint s = 0u; s < stateRows; ++s) {
            const uint back = stateRows - s;
            float xv;
            if (t >= back) {
                xv = float(x[(size_t)(t - back) * p.channels + d]);
            } else {
                xv = (p.hasStateIn != 0u) ? float(stateIn[(size_t)(s + t) * p.channels + d]) : 0.0f;
            }
            acc = fma(xv, float(wd[s]), acc);
        }
        out[(size_t)t * p.channels + d] = half(acc);
    }
    if (stateRows > 0u && p.hasStateOut != 0u && tEnd == p.seqLen) {
        for (uint s = 0u; s < stateRows; ++s) {
            const uint back = stateRows - s;
            half sv;
            if (p.seqLen >= back) {
                sv = x[(size_t)(p.seqLen - back) * p.channels + d];
            } else {
                sv = (p.hasStateIn != 0u) ? stateIn[(size_t)(s + p.seqLen) * p.channels + d] : half(0.0h);
            }
            stateOut[(size_t)s * p.channels + d] = sv;
        }
    }
}

kernel void qwg_shortconv_centered_f16(
    device const half*     x       [[buffer(0)]],
    device const half*     weight  [[buffer(1)]],
    device const half*     bias    [[buffer(2)]],
    device half*           out     [[buffer(3)]],
    constant QWShortConvParams& p  [[buffer(4)]],
    uint2 tid                      [[thread_position_in_grid]]
) {
    uint d = tid.x;
    uint t = tid.y;
    if (d >= p.channels || t >= p.seqLen) return;
    uint k = p.kernelSize;
    int halfK = int((k > 0u ? (k - 1u) : 0u) / 2u);
    bool inMedia = (p.mediaPrefixLen > 0u) && (t < p.mediaPrefixLen);
    int winLo = inMedia ? 0 : int(p.mediaPrefixLen);
    int winHi = inMedia ? int(p.mediaPrefixLen) : int(p.seqLen);
    float acc = (p.hasBias != 0u) ? float(bias[d]) : 0.0f;
    device const half* wd = weight + (size_t)d * k;
    for (uint j = 0u; j < k; j++) {
        int srcT = int(t) + int(j) - halfK;
        if (srcT >= winLo && srcT < winHi) {
            acc += float(x[(size_t)srcT * p.channels + d]) * float(wd[j]);
        }
    }
    out[(size_t)t * p.channels + d] = half(acc);
}

struct QWShortConvGatedParams {
    uint seqLen;
    uint channels;
    uint kernelSize;
    uint hasBias;
    uint hasStateIn;
    uint hasStateOut;
    uint tTile;
};

template <uint K>
static inline void qwg_shortconv_gated_fixed(device const half* bcx, device const half* wd,
                                             device const half* stateIn, device half* out,
                                             device half* stateOut, constant QWShortConvGatedParams& p,
                                             uint d, uint tStart, uint tEnd, float b) {
    constexpr uint S = K - 1u;
    const size_t rowStride = (size_t)p.channels * 3u;
    float wReg[K];
    #pragma unroll
    for (uint j = 0u; j < K; ++j) wReg[j] = float(wd[j]);
    float win[S];
    #pragma unroll
    for (uint s = 0u; s < S; ++s) {
        const uint back = S - s;
        if (tStart >= back) {
            const size_t sb = (size_t)(tStart - back) * rowStride + d;
            win[s] = float(bcx[sb]) * float(bcx[sb + (size_t)p.channels * 2u]);
        } else {
            win[s] = (p.hasStateIn != 0u) ? float(stateIn[(size_t)(s + tStart) * p.channels + d]) : 0.0f;
        }
    }
    for (uint t = tStart; t < tEnd; ++t) {
        const size_t base = (size_t)t * rowStride + d;
        const float bxCur = float(bcx[base]) * float(bcx[base + (size_t)p.channels * 2u]);
        const float cVal = float(bcx[base + p.channels]);
        float acc = fma(bxCur, wReg[K - 1u], b);
        #pragma unroll
        for (uint s = 0u; s < S; ++s) acc = fma(win[s], wReg[s], acc);
        out[(size_t)t * p.channels + d] = half(acc * cVal);
        #pragma unroll
        for (uint s = 0u; s + 1u < S; ++s) win[s] = win[s + 1u];
        win[S - 1u] = bxCur;
    }
    if (p.hasStateOut != 0u && tEnd == p.seqLen) {
        #pragma unroll
        for (uint s = 0u; s < S; ++s) stateOut[(size_t)s * p.channels + d] = half(win[s]);
    }
}

// Gated Lfm3ShortConv: 2D-tiled bcx[t, B|C|x] + optional stateIn -> conv(B * x) * C -> out[t, d], stateOut.
kernel void qwg_shortconv_gated_causal_f16(
    device const half*               bcx      [[buffer(0)]],
    device const half*               weight   [[buffer(1)]],
    device const half*               bias     [[buffer(2)]],
    device const half*               stateIn  [[buffer(3)]],
    device half*                     out      [[buffer(4)]],
    device half*                     stateOut [[buffer(5)]],
    constant QWShortConvGatedParams& p        [[buffer(6)]],
    uint2 tid                                 [[thread_position_in_grid]]
) {
    const uint d = tid.x;
    const uint tTile = max(1u, p.tTile);
    const uint tStart = tid.y * tTile;
    if (d >= p.channels || tStart >= p.seqLen) return;
    const uint tEnd = min(p.seqLen, tStart + tTile);
    const uint k = min(p.kernelSize, 16u);
    const float b = (p.hasBias != 0u) ? float(bias[d]) : 0.0f;
    device const half* wd = weight + (size_t)d * k;
    if (k == 3u) { qwg_shortconv_gated_fixed<3u>(bcx, wd, stateIn, out, stateOut, p, d, tStart, tEnd, b); return; }
    if (k == 4u) { qwg_shortconv_gated_fixed<4u>(bcx, wd, stateIn, out, stateOut, p, d, tStart, tEnd, b); return; }

    const uint stateRows = (k > 1u) ? (k - 1u) : 0u;
    const size_t rowStride = (size_t)p.channels * 3u;
    for (uint t = tStart; t < tEnd; ++t) {
        const size_t base = (size_t)t * rowStride + d;
        const float bxCur = float(bcx[base]) * float(bcx[base + (size_t)p.channels * 2u]);
        const float cVal = float(bcx[base + p.channels]);
        float acc = fma(bxCur, float(wd[k - 1u]), b);
        for (uint s = 0u; s < stateRows; ++s) {
            const uint back = stateRows - s;
            float xv;
            if (t >= back) {
                const size_t sb = (size_t)(t - back) * rowStride + d;
                xv = float(bcx[sb]) * float(bcx[sb + (size_t)p.channels * 2u]);
            } else {
                xv = (p.hasStateIn != 0u) ? float(stateIn[(size_t)(s + t) * p.channels + d]) : 0.0f;
            }
            acc = fma(xv, float(wd[s]), acc);
        }
        out[(size_t)t * p.channels + d] = half(acc * cVal);
    }
    if (stateRows > 0u && p.hasStateOut != 0u && tEnd == p.seqLen) {
        for (uint s = 0u; s < stateRows; ++s) {
            const uint back = stateRows - s;
            half sv;
            if (p.seqLen >= back) {
                const size_t sb = (size_t)(p.seqLen - back) * rowStride + d;
                sv = half(float(bcx[sb]) * float(bcx[sb + (size_t)p.channels * 2u]));
            } else {
                sv = (p.hasStateIn != 0u) ? stateIn[(size_t)(s + p.seqLen) * p.channels + d] : half(0.0h);
            }
            stateOut[(size_t)s * p.channels + d] = sv;
        }
    }
}
