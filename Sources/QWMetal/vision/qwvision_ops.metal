// qwvision_ops.metal — Generalized ViT ops for Inkling-2, SigLIP2, and LFM3-VL
// (strided/headwise RMSNorm, CLS fold, LayerScale residual, SwiGLU, 2D spatial conv).
#include <metal_stdlib>
#include <metal_simdgroup>
#include "qw_fastmath_safe.metalh"
using namespace metal;

// Strided & head-wise FP16 RMSNorm (FP32 variance): grid=(rows, heads), tg=128 threads.
kernel void qwg_vis_rmsnorm_f16(
    device const half* x         [[buffer(0)]],
    device const half* gamma     [[buffer(1)]],
    device half*       out       [[buffer(2)]],
    constant uint&     rows      [[buffer(3)]],
    constant uint&     heads     [[buffer(4)]],
    constant uint&     headDim   [[buffer(5)]],
    constant uint&     colOffset [[buffer(6)]],
    constant uint&     rowStride [[buffer(7)]],
    constant float&    eps       [[buffer(8)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgi  [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.x;
    const uint h = tg.y;
    if (row >= rows || h >= heads || headDim == 0u) return;

    constexpr uint kThreads = 128u;
    constexpr uint kSGs = kThreads / 32u;
    threadgroup float tgPartial[kSGs];
    const size_t base = (size_t)row * rowStride + colOffset + (size_t)h * headDim;
    device const half* xPtr = x + base;
    device half* outPtr = out + base;

    float localSq = 0.0f;
    for (uint j = tid; j < headDim; j += kThreads) {
        const float v = float(xPtr[j]);
        localSq += v * v;
    }
    localSq = simd_sum(localSq);
    if (lane == 0u) tgPartial[sgi] = localSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float totalSq = 0.0f;
    for (uint s = 0u; s < kSGs; ++s) totalSq += tgPartial[s];
    const float denom = metal::sqrt(totalSq / float(headDim) + eps);
    const float invRms = (qw_is_finite_bits(denom) && denom > 0.0f) ? (1.0f / denom) : 0.0f;

    for (uint j = tid; j < headDim; j += kThreads) {
        const float res = float(xPtr[j]) * invRms * float(gamma[j]);
        outPtr[j] = half(qw_is_finite_bits(res) ? res : 0.0f);
    }
}

// Writes CLS + clsPosEmbed into row 0 of dst and copies patches[0..<nPatch, dim] into rows 1..nPatch.
kernel void qwg_vis_prepend_cls_f16(
    device const half* patches     [[buffer(0)]],
    device const half* classEmbed  [[buffer(1)]],
    device const half* clsPosEmbed [[buffer(2)]],
    device half*       dst         [[buffer(3)]],
    constant uint&     nPatch      [[buffer(4)]],
    constant uint&     dim         [[buffer(5)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]) {
    const uint row = tg.y;
    const uint col = tg.x * 256u + tid;
    if (row > nPatch || col >= dim) return;
    if (row == 0u) {
        dst[col] = half(float(classEmbed[col]) + float(clsPosEmbed[col]));
    } else {
        dst[(size_t)row * dim + col] = patches[(size_t)(row - 1u) * dim + col];
    }
}

// Residual update with per-channel LayerScale: dst[r, c] += scale[c] * branch[r, c].
kernel void qwg_vis_layerscale_add_f16(
    device half*       dst    [[buffer(0)]],
    device const half* branch [[buffer(1)]],
    device const half* scale  [[buffer(2)]],
    constant uint&     rows   [[buffer(3)]],
    constant uint&     dim    [[buffer(4)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]) {
    const uint col = tg.x * 256u + tid;
    const uint row = tg.y;
    if (row >= rows || col >= dim) return;
    const size_t idx = (size_t)row * dim + col;
    dst[idx] = half(float(dst[idx]) + float(scale[col]) * float(branch[idx]));
}

// Elementwise SwiGLU activation in place: gate[i] = silu(gate[i]) * up[i].
kernel void qwg_vis_swiglu_f16(
    device half*       gate  [[buffer(0)]],
    device const half* up    [[buffer(1)]],
    constant uint&     count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= count) return;
    const float g = float(gate[gid]);
    const float silu = g / (1.0f + metal::exp(-g));
    gate[gid] = half(silu * float(up[gid]));
}

// Scatters [nPatch, dim] (or gated B * x from [nPatch, 3*dim]) into [t, gh, gw, dim] raster.
kernel void qwg_vis_conv2d_scatter_f16(
    device const half* x        [[buffer(0)]],
    device const half* bcx      [[buffer(1)]],
    device const int*  posIds   [[buffer(2)]],
    device half*       raster   [[buffer(3)]],
    constant uint&     nPatch   [[buffer(4)]],
    constant uint&     frameLen [[buffer(5)]],
    constant uint&     gw       [[buffer(6)]],
    constant uint&     dim      [[buffer(7)]],
    constant uint&     hasBCX   [[buffer(8)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]) {
    const uint ch = tg.x * 256u + tid;
    const uint p = tg.y;
    if (p >= nPatch || ch >= dim) return;
    const uint frame = frameLen > 0u ? (p / frameLen) : 0u;
    const int ry = posIds[(size_t)p * 2u];
    const int rx = posIds[(size_t)p * 2u + 1u];
    if (ry < 0 || rx < 0) return;
    const size_t dstIdx = ((size_t)frame * frameLen + (size_t)uint(ry) * gw + uint(rx)) * dim + ch;
    if (hasBCX != 0u) {
        const size_t bBase = (size_t)p * (3u * dim);
        raster[dstIdx] = half(float(bcx[bBase + ch]) * float(bcx[bBase + 2u * dim + ch]));
    } else {
        raster[dstIdx] = x[(size_t)p * dim + ch];
    }
}

// Depthwise 2D conv over [t, gh, gw, dim] raster, optional C-gating, and gather back to patch order.
kernel void qwg_vis_conv2d_gather_f16(
    device const half* raster   [[buffer(0)]],
    device const half* convW    [[buffer(1)]],
    device const half* convB    [[buffer(2)]],
    device const half* bcx      [[buffer(3)]],
    device const int*  posIds   [[buffer(4)]],
    device half*       out      [[buffer(5)]],
    constant uint&     nPatch   [[buffer(6)]],
    constant uint&     gh       [[buffer(7)]],
    constant uint&     gw       [[buffer(8)]],
    constant uint&     dim      [[buffer(9)]],
    constant uint&     kSize    [[buffer(10)]],
    constant uint&     flags    [[buffer(11)]], // bit0=hasBias, bit1=hasBCX
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]) {
    const uint ch = tg.x * 256u + tid;
    const uint p = tg.y;
    if (p >= nPatch || ch >= dim) return;
    const uint frameLen = gh * gw;
    const uint frame = frameLen > 0u ? (p / frameLen) : 0u;
    const int ry = posIds[(size_t)p * 2u];
    const int rx = posIds[(size_t)p * 2u + 1u];
    const int pad = int(kSize >> 1u);

    float acc = ((flags & 1u) != 0u) ? float(convB[ch]) : 0.0f;
    const size_t wBase = (size_t)ch * kSize * kSize;
    const size_t rFrame = (size_t)frame * frameLen;
    for (uint ky = 0u; ky < kSize; ++ky) {
        const int sy = ry + int(ky) - pad;
        if (sy < 0 || sy >= int(gh)) continue;
        for (uint kx = 0u; kx < kSize; ++kx) {
            const int sx = rx + int(kx) - pad;
            if (sx < 0 || sx >= int(gw)) continue;
            const size_t rIdx = (rFrame + (size_t)uint(sy) * gw + uint(sx)) * dim + ch;
            acc += float(raster[rIdx]) * float(convW[wBase + (size_t)ky * kSize + kx]);
        }
    }
    if ((flags & 2u) != 0u) {
        acc *= float(bcx[(size_t)p * (3u * dim) + dim + ch]);
    }
    out[(size_t)p * dim + ch] = half(acc);
}
