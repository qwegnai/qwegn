// qw_shortconv.metal — Depthwise causal & centered isolated 1D ShortConv (K=3..7, FP32 acc).

#include <metal_stdlib>
using namespace metal;

struct QWShortConvParams {
    uint seqLen;
    uint channels;
    uint kernelSize;
    uint hasBias;
    uint mediaPrefixLen;
    uint hasStateIn;
    uint hasStateOut;
};

kernel void qwg_shortconv_causal_f16(
    device const half*     x       [[buffer(0)]],
    device const half*     weight  [[buffer(1)]],
    device const half*     bias    [[buffer(2)]],
    device const half*     stateIn [[buffer(3)]],
    device half*           out     [[buffer(4)]],
    device half*           stateOut[[buffer(5)]],
    constant QWShortConvParams& p  [[buffer(6)]],
    uint d                         [[thread_position_in_grid]]
) {
    if (d >= p.channels) return;

    const uint k = min(p.kernelSize, 16u);
    const uint stateRows = (k > 1u) ? (k - 1u) : 0u;
    const float b = (p.hasBias != 0u) ? float(bias[d]) : 0.0f;

    device const half* wd = weight + (size_t)d * k;
    float wReg[16];
    for (uint j = 0u; j < k; j++) wReg[j] = float(wd[j]);

    float win[15];
    for (uint s = 0u; s < stateRows; s++) {
        win[s] = (p.hasStateIn != 0u) ? float(stateIn[(size_t)s * p.channels + d]) : 0.0f;
    }

    for (uint t = 0u; t < p.seqLen; t++) {
        const float xCur = float(x[(size_t)t * p.channels + d]);
        float acc = fma(xCur, wReg[k - 1u], b);
        for (uint s = 0u; s < stateRows; s++) {
            acc = fma(win[s], wReg[s], acc);
        }
        out[(size_t)t * p.channels + d] = half(acc);
        if (stateRows > 0u) {
            for (uint s = 0u; s + 1u < stateRows; s++) win[s] = win[s + 1u];
            win[stateRows - 1u] = xCur;
        }
    }

    if (stateRows > 0u && p.hasStateOut != 0u) {
        for (uint s = 0u; s < stateRows; s++) {
            stateOut[(size_t)s * p.channels + d] = half(win[s]);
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
};

// Gated Lfm3ShortConv: bcx[t, B|C|x] + optional stateIn -> conv(B * x) * C -> out[t, d], stateOut.
kernel void qwg_shortconv_gated_causal_f16(
    device const half*               bcx      [[buffer(0)]],
    device const half*               weight   [[buffer(1)]],
    device const half*               bias     [[buffer(2)]],
    device const half*               stateIn  [[buffer(3)]],
    device half*                     out      [[buffer(4)]],
    device half*                     stateOut [[buffer(5)]],
    constant QWShortConvGatedParams& p        [[buffer(6)]],
    uint d                                    [[thread_position_in_grid]]
) {
    if (d >= p.channels) return;

    const uint k = min(p.kernelSize, 16u);
    const uint stateRows = (k > 1u) ? (k - 1u) : 0u;
    const size_t rowStride = (size_t)p.channels * 3u;
    const float b = (p.hasBias != 0u) ? float(bias[d]) : 0.0f;

    device const half* wd = weight + (size_t)d * k;
    float wReg[16];
    for (uint j = 0u; j < k; j++) wReg[j] = float(wd[j]);

    float win[15];
    for (uint s = 0u; s < stateRows; s++) {
        win[s] = (p.hasStateIn != 0u) ? float(stateIn[(size_t)s * p.channels + d]) : 0.0f;
    }

    for (uint t = 0u; t < p.seqLen; t++) {
        const size_t base = (size_t)t * rowStride + d;
        const float bxCur = float(bcx[base]) * float(bcx[base + (size_t)p.channels * 2u]);
        const float cVal = float(bcx[base + p.channels]);
        float acc = fma(bxCur, wReg[k - 1u], b);
        for (uint s = 0u; s < stateRows; s++) {
            acc = fma(win[s], wReg[s], acc);
        }
        out[(size_t)t * p.channels + d] = half(acc * cVal);
        if (stateRows > 0u) {
            for (uint s = 0u; s + 1u < stateRows; s++) win[s] = win[s + 1u];
            win[stateRows - 1u] = bxCur;
        }
    }

    if (stateRows > 0u && p.hasStateOut != 0u) {
        for (uint s = 0u; s < stateRows; s++) {
            stateOut[(size_t)s * p.channels + d] = half(win[s]);
        }
    }
}
