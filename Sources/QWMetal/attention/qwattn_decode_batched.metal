// qwattn_decode_batched.metal — Batched split-KV combine kernel (`qwg_attn_decode_combine_batched`).
#include <metal_stdlib>
#include "include/qw_geometry_constants.metalh"
#include "include/qw_dequant.metalh"
using namespace metal;

#define QW_MAXSPLITS 64u

kernel void qwg_attn_decode_combine_batched(const device half* qgate     [[buffer(0)]], // [T][12288]
                                             device half* outp            [[buffer(1)]], // [T][6144]
                                             const device float* partials [[buffer(2)]], // [T][24][MAXSPLITS][258]
                                             constant uint& splits   [[buffer(3)]],
                                             uint lane [[thread_index_in_threadgroup]],
                                             uint3 tg  [[threadgroup_position_in_grid]]) { // (head, qi)
    const uint head = tg.x;
    const uint qi = tg.y;
    const uint d0 = lane * 8u;
    if (QW_HEAD_DIM < 256u && d0 >= QW_HEAD_DIM) return;
    const uint splitStride = max(QW_MAXSPLITS, splits);
    const device float* base = partials
        + (uint64_t)qi * (QW_Q_HEADS * splitStride * (QW_HEAD_DIM + 2u))
        + head * (splitStride * (QW_HEAD_DIM + 2u));

    float M = -1e30f;
    for (uint i = 0; i < splits; i++) {
        const float mi = base[i * (QW_HEAD_DIM + 2u) + QW_HEAD_DIM];
        if (mi > M) M = mi;
    }
    float L = 0.0f;
    for (uint i = 0; i < splits; i++) {
        const float mi = base[i * (QW_HEAD_DIM + 2u) + QW_HEAD_DIM];
        if (mi <= -1e29f) continue;
        L += base[i * (QW_HEAD_DIM + 2u) + QW_HEAD_DIM + 1u] * metal::exp(mi - M);
    }
    float o[8]; for (uint i = 0; i < 8u; i++) o[i] = 0.0f;
    for (uint i = 0; i < splits; i++) {
        const float mi = base[i * (QW_HEAD_DIM + 2u) + QW_HEAD_DIM];
        if (mi <= -1e29f) continue;
        const float w = metal::exp(mi - M);
        device const float* ob = base + i * (QW_HEAD_DIM + 2u) + d0;
        for (uint j = 0; j < 8u; j++) o[j] += w * ob[j];
    }
    const float linv = (L > 0.0f) ? 1.0f / L : 0.0f;
    half hv[8];
    if (QW_HAS_Q_GATE) {
        const device half* g4 = qgate + (uint64_t)qi * QW_QPROJ_OUT + head * (QW_Q_STRIDE * QW_HEAD_DIM) + QW_HEAD_DIM + d0;
        half gg[8];
        for (uint i = 0; i < 8u; i++) gg[i] = g4[i];
        for (uint i = 0; i < 8u; i++)
            hv[i] = half(o[i] * linv * (1.0f / (1.0f + metal::exp(-float(gg[i])))));
    } else {
        for (uint i = 0; i < 8u; i++)
            hv[i] = half(o[i] * linv);
    }
    fwht32_inplace(hv, lane);
    device half* ov = outp + (uint64_t)qi * (QW_Q_HEADS * QW_HEAD_DIM) + head * QW_HEAD_DIM + d0;
    for (uint i = 0; i < 8u; i++)
        ov[i] = hv[i];
}
