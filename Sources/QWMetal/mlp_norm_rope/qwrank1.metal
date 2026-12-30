// qwrank1.metal — Inline rank-1 adapter epilogue (y += scale * dot(x, a) * b).
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct QWRank1Params {
    uint inDim;
    uint outDim;
    uint xRowStride;
    uint yRowStride;
    uint gateInterleaveHeadDim;
    float uniformScale;
    uint usePerRowScales;
};

kernel void qwg_rank1_add_f16(device const half* x            [[buffer(0)]],
                              device const float* a           [[buffer(1)]],
                              device const float* b           [[buffer(2)]],
                              device half* y                  [[buffer(3)]],
                              device const float* rowScales   [[buffer(4)]],
                              constant QWRank1Params& p       [[buffer(5)]],
                              uint tg   [[threadgroup_position_in_grid]],
                              uint ti   [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg   [[simdgroup_index_in_threadgroup]]) {
    float scale = (p.usePerRowScales != 0u) ? rowScales[tg] : p.uniformScale;
    if (scale == 0.0f) return;

    device const half* xr = x + (size_t)tg * p.xRowStride;
    float localSum = 0.0f;
    for (uint i = ti; i < p.inDim; i += 256u) {
        localSum += float(xr[i]) * a[i];
    }
    float sgSum = simd_sum(localSum);
    threadgroup float smem[8];
    if (lane == 0u) smem[sg] = sgSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float val = (lane < 8u) ? smem[lane] : 0.0f;
        float total = simd_sum(val);
        if (lane == 0u) smem[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float coeff = scale * smem[0];
    if (coeff == 0.0f) return;

    device half* yr = y + (size_t)tg * p.yRowStride;
    if (p.gateInterleaveHeadDim == 0u) {
        for (uint j = ti; j < p.outDim; j += 256u) {
            yr[j] = half(float(yr[j]) + coeff * b[j]);
        }
    } else {
        const uint dDim = p.gateInterleaveHeadDim;
        for (uint j = ti; j < p.outDim; j += 256u) {
            const uint h = j / dDim;
            const uint d = j - h * dDim;
            const uint dst = (h * 2u + 1u) * dDim + d;
            yr[dst] = half(float(yr[dst]) + coeff * b[j]);
        }
    }
}
