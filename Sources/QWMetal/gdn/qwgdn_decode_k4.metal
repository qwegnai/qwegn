// qwgdn_decode_k4.metal — Isolated 512-thread (kChunks=4) single-read GDN decode kernels.
#include <metal_stdlib>
#include "include/qw_dequant.metalh"
#include "include/qw_geometry_constants.metalh"
#include "include/qw_gdn_norm.metalh"
#include "qwgdn_decode_types.metalh"
using namespace metal;

#define QW_K4_CHUNKS 8u
#define QW_K4_KC 16u

static inline void qwg_gdn_recurrent_row_k4(
        device const half* y,
        device const float* betas,
        device const float* glog,
        device float* state,
        device float* o_raw,
        device const half* zrow,
        device const half* w,
        device half* o_out,
        device float* out_gs,
        device float* innovation,
        threadgroup float2* red,
        threadgroup float& rho_shared,
        threadgroup float* redNorm,
        uint h,
        uint tid) {
    const uint c = tid & 127u;
    const uint kch = tid >> 7u;
    const uint i = h / QW_GDN_V_PER_QK;
    const uint qCh = QW_GDN_QK_HEADS * 128u;
    const uint qkCh = 2u * qCh;
    const float beta = betas[h];
    const float eg_scalar = QW_GDN_VECTOR_DECAY ? 1.0f : exp(glog[h]);
    device float* S = state + (uint64_t)h * 16384u;
    device const half* qrow = y + (uint64_t)i * 128u;
    device const half* krow = y + qCh + (uint64_t)i * 128u;

    if (tid < 32u) {
        device const half4* k4 = (device const half4*)krow;
        device const half4* q4 = (device const half4*)qrow;
        half4 kh = k4[tid];
        half4 qh = q4[tid];
        float partial = float(kh.x) * float(qh.x) + float(kh.y) * float(qh.y)
                      + float(kh.z) * float(qh.z) + float(kh.w) * float(qh.w);
        float rho_sum = simd_sum(partial);
        if (tid == 0u) rho_shared = rho_sum;
    }

    float sreg0[QW_K4_KC];
    float sreg1[QW_K4_KC];
    const uint k0 = kch * QW_K4_KC;
    float kvp0 = 0.0f, up0 = 0.0f;
    #pragma clang loop unroll_count(4)
    for (uint j = 0u; j < QW_K4_KC; ++j) {
        const uint k = k0 + j;
        const float eg = QW_GDN_VECTOR_DECAY ? glog[h * 128u + k] : eg_scalar;
        const float s = S[k * 128u + c] * eg;
        sreg0[j] = s;
        kvp0 = fma(s, float(krow[k]), kvp0);
        up0  = fma(s, float(qrow[k]), up0);
    }
    red[kch * 128u + c] = float2(kvp0, up0);

    const uint k1 = (kch + 4u) * QW_K4_KC;
    float kvp1 = 0.0f, up1 = 0.0f;
    #pragma clang loop unroll_count(4)
    for (uint j = 0u; j < QW_K4_KC; ++j) {
        const uint k = k1 + j;
        const float eg = QW_GDN_VECTOR_DECAY ? glog[h * 128u + k] : eg_scalar;
        const float s = S[k * 128u + c] * eg;
        sreg1[j] = s;
        kvp1 = fma(s, float(krow[k]), kvp1);
        up1  = fma(s, float(qrow[k]), up1);
    }
    red[(kch + 4u) * 128u + c] = float2(kvp1, up1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 kv_u = float2(0.0f, 0.0f);
    for (uint q = 0u; q < QW_K4_CHUNKS; q++) kv_u += red[q * 128u + c];
    const float delta = (float(y[qkCh + (uint64_t)h * 128u + c]) - kv_u.x) * beta;
    const float o = kv_u.y + rho_shared * delta;
    const bool hasInnovation = (innovation != nullptr) && ((device const void*)innovation != (device const void*)state);
    const bool hasOutGs = (out_gs != nullptr) && ((device const void*)out_gs != (device const void*)state);
    if (kch == 0u) {
        if (hasInnovation) innovation[(uint64_t)h * 128u + c] = delta;
        if (o_raw != nullptr) o_raw[(uint64_t)h * 128u + c] = o;
        const float sq = simd_sum(o * o);
        if ((tid & 31u) == 0u) redNorm[tid >> 5u] = sq;
    }

    #pragma clang loop unroll_count(4)
    for (uint j = 0u; j < QW_K4_KC; ++j) {
        const uint k = k0 + j;
        S[k * 128u + c] = sreg0[j] + float(krow[k]) * delta;
    }
    #pragma clang loop unroll_count(4)
    for (uint j = 0u; j < QW_K4_KC; ++j) {
        const uint k = k1 + j;
        S[k * 128u + c] = sreg1[j] + float(krow[k]) * delta;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half* hg_buf = (threadgroup half*)red;
    if (kch == 0u && o_out != nullptr) {
        const float total = redNorm[0] + redNorm[1] + redNorm[2] + redNorm[3];
        const float rms = rsqrt(total * (1.0f / 128.0f) + QW_RMS_EPS);
        const half hg = qw_gdn_gated_norm_elem(o, rms, w[c], zrow[(uint64_t)h * 128u + c], c & 31u);
        o_out[(uint64_t)h * 128u + c] = hg;
        if (hasOutGs) hg_buf[c] = hg;
    }

    if (hasOutGs) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            const uint ti = tid;
            float s = float(hg_buf[ti]) + float(hg_buf[ti + 32u])
                    + float(hg_buf[ti + 64u]) + float(hg_buf[ti + 96u]);
            float4 v = float4(s, 0.0f, 0.0f, 0.0f);
            v += simd_shuffle_down(v, 16);
            v += simd_shuffle_down(v, 8);
            v += simd_shuffle_down(v, 4);
            v += simd_shuffle_down(v, 2);
            v += simd_shuffle_down(v, 1);
            if (ti == 0u) out_gs[h] = v.x;
        }
    }
}

kernel void qwg_gdn_recurrent_k4(
        device const half* y        [[buffer(0)]],
        device const float* betas   [[buffer(1)]],
        device const float* glog    [[buffer(2)]],
        device float* state         [[buffer(3)]],
        device float* o_raw         [[buffer(4)]],
        device const half* zrow     [[buffer(5)]],
        device const half* w        [[buffer(6)]],
        device half* o_out          [[buffer(7)]],
        device float* out_gs        [[buffer(8)]],
        device float* innovation    [[buffer(9)]],
        uint3 tg                    [[threadgroup_position_in_grid]],
        uint tid                    [[thread_index_in_threadgroup]]) {
    threadgroup float2 red[1024];
    threadgroup float rho_shared;
    threadgroup float redNorm[4];
    qwg_gdn_recurrent_row_k4(y, betas, glog, state, o_raw, zrow, w, o_out, out_gs,
                             innovation, red, rho_shared, redNorm, tg.x, tid);
}

kernel void qwg_gdn_recurrent_batch_k4(
        device const half* y                    [[buffer(0)]],
        device const float* betas               [[buffer(1)]],
        device const float* glog                [[buffer(2)]],
        device const half* zBase                [[buffer(3)]],
        device const half* w                    [[buffer(4)]],
        device half* o_out                      [[buffer(5)]],
        device float* o_raw                     [[buffer(6)]],
        constant QWGDNBatchPtrTable8& states    [[buffer(7)]],
        constant QWGDNBatchStrides& strides     [[buffer(8)]],
        uint3 tg                                [[threadgroup_position_in_grid]],
        uint tid                                [[thread_index_in_threadgroup]]) {
    threadgroup float2 red[1024];
    threadgroup float rho_shared;
    threadgroup float redNorm[4];
    const uint b = tg.z;
    device float* state = (device float*)states.addrs[b];
    device float* oRawRow = (o_raw != nullptr && strides.oRawStride > 0u)
        ? (o_raw + (uint64_t)b * strides.oRawStride) : nullptr;
    qwg_gdn_recurrent_row_k4(
        y + (uint64_t)b * strides.yStride,
        betas + (uint64_t)b * strides.betasStride,
        glog + (uint64_t)b * strides.glogStride,
        state, oRawRow,
        zBase + (uint64_t)b * strides.zStride,
        w,
        o_out + (uint64_t)b * strides.oStride,
        nullptr, nullptr, red, rho_shared, redNorm, tg.x, tid);
}
