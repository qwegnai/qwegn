// qwgdn_f32_k4.metal — 512-thread register-resident GDN f32 decode/verify kernels.
// Holds 2x16 state rows per lane so 128-GPR static M1/M2 GPUs stay register-resident.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "include/qw_geometry_constants.metalh"
#include "qw_dequant.metalh"
#include "qwgdn_decode_types.metalh"
using namespace metal;

#define QW_GDN_F32_K4_CHUNKS 8u
#define QW_GDN_F32_K4_KC 16u

static inline float qwg_gdn_f32_k4_state_step(float s, float eg, float kVal, float delta) {
#pragma clang fp contract(off) reassociate(off)
    const float decayed = s * eg;
    return fma(kVal, delta, decayed);
}

static inline void qwg_gdn_f32_k4_load(device const float* S, thread float (&sreg)[QW_GDN_F32_K4_KC],
                                       uint kBase, uint c) {
    #pragma clang loop unroll_count(4)
    for (uint j = 0u; j < QW_GDN_F32_K4_KC; ++j) {
        sreg[j] = S[(kBase + j) * 128u + c];
    }
}

static inline void qwg_gdn_f32_k4_store(device float* S, const thread float (&sreg)[QW_GDN_F32_K4_KC],
                                        uint kBase, uint c) {
    #pragma clang loop unroll_count(4)
    for (uint j = 0u; j < QW_GDN_F32_K4_KC; ++j) {
        S[(kBase + j) * 128u + c] = sreg[j];
    }
}

static inline void qwg_gdn_f32_k4_decay_project(thread float (&sreg)[QW_GDN_F32_K4_KC],
                                                device const float* qrow, device const float* krow,
                                                float eg, uint kBase, uint c,
                                                threadgroup float2* redSlice) {
    float kvp = 0.0f;
    float up = 0.0f;
    #pragma clang loop unroll_count(4)
    for (uint j = 0u; j < QW_GDN_F32_K4_KC; ++j) {
        const uint k = kBase + j;
        const float s = sreg[j] * eg;
        sreg[j] = s;
        kvp = fma(s, krow[k], kvp);
        up = fma(s, qrow[k], up);
    }
    redSlice[c] = float2(kvp, up);
}

static inline void qwg_gdn_f32_k4_update(thread float (&sreg)[QW_GDN_F32_K4_KC],
                                         device const float* krow, float delta, uint kBase) {
    #pragma clang loop unroll_count(4)
    for (uint j = 0u; j < QW_GDN_F32_K4_KC; ++j) {
        sreg[j] = fma(krow[kBase + j], delta, sreg[j]);
    }
}

static inline void qwg_gdn_f32_k4_update_store(thread float (&sreg)[QW_GDN_F32_K4_KC],
                                               device float* SOut, device const float* krow,
                                               float delta, uint kBase, uint c) {
    #pragma clang loop unroll_count(4)
    for (uint j = 0u; j < QW_GDN_F32_K4_KC; ++j) {
        const uint k = kBase + j;
        sreg[j] = fma(krow[k], delta, sreg[j]);
        SOut[k * 128u + c] = sreg[j];
    }
}

kernel void qwg_gdn_recurrent_f32_k4(
        device const float* y      [[buffer(0)]],
        device const float* betas  [[buffer(1)]],
        device const float* glog   [[buffer(2)]],
        device float*       state  [[buffer(3)]],
        device const float* z      [[buffer(4)]],
        device const float* nw     [[buffer(5)]],
        device float*       out    [[buffer(6)]],
        uint3 tg                   [[threadgroup_position_in_grid]],
        uint  tid                  [[thread_index_in_threadgroup]]) {
    const uint DK = QW_GDN_HEAD_DIM, KH = QW_GDN_QK_HEADS;
    const uint VPK = QW_GDN_V_PER_QK, KEYDIM = KH * DK;
    const uint h = tg.x;
    const uint c = tid & 127u;
    const uint kch = tid >> 7u;
    const uint i = h / VPK;
    const uint k0 = kch * QW_GDN_F32_K4_KC;
    const uint k1 = (kch + 4u) * QW_GDN_F32_K4_KC;
    const float beta = betas[h];
    const float eg = exp(glog[h]);
    device float* S = state + (uint64_t)h * 16384u;
    device const float* qrow = y + (uint64_t)i * DK;
    device const float* krow = y + KEYDIM + (uint64_t)i * DK;
    threadgroup float2 red[1024];
    threadgroup float rho_shared;
    threadgroup float redNorm[4];

    if (tid < 32u) {
        device const float4* k4 = (device const float4*)krow;
        device const float4* q4 = (device const float4*)qrow;
        const float4 kh = k4[tid];
        const float4 qh = q4[tid];
        const float partial = kh.x * qh.x + kh.y * qh.y + kh.z * qh.z + kh.w * qh.w;
        const float rho_sum = simd_sum(partial);
        if (tid == 0u) rho_shared = rho_sum;
    }

    float sreg0[QW_GDN_F32_K4_KC];
    float sreg1[QW_GDN_F32_K4_KC];
    qwg_gdn_f32_k4_load(S, sreg0, k0, c);
    qwg_gdn_f32_k4_load(S, sreg1, k1, c);
    qwg_gdn_f32_k4_decay_project(sreg0, qrow, krow, eg, k0, c, red + kch * 128u);
    qwg_gdn_f32_k4_decay_project(sreg1, qrow, krow, eg, k1, c, red + (kch + 4u) * 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 kv_u = float2(0.0f, 0.0f);
    for (uint q = 0u; q < QW_GDN_F32_K4_CHUNKS; ++q) kv_u += red[q * 128u + c];
    const float delta = (y[2u * KEYDIM + (uint64_t)h * DK + c] - kv_u.x) * beta;
    const float o = kv_u.y + rho_shared * delta;
    if (kch == 0u) {
        const float sq = simd_sum(o * o);
        if ((tid & 31u) == 0u) redNorm[tid >> 5u] = sq;
    }

    qwg_gdn_f32_k4_update_store(sreg0, S, krow, delta, k0, c);
    qwg_gdn_f32_k4_update_store(sreg1, S, krow, delta, k1, c);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (kch == 0u) {
        const uint idx = h * DK + c;
        const float total = redNorm[0] + redNorm[1] + redNorm[2] + redNorm[3];
        const float rms = rsqrt(total * (1.0f / float(DK)) + QW_RMS_EPS);
        const float zv = z[idx];
        const float sig = 1.0f / (1.0f + exp(-zv));
        const float gate = QW_GDN_NORM_SIGMOID ? sig : (zv * sig);
        const float x = qwg_fwht32_lane_f32(o * rms * nw[c] * gate, c & 31u);
        out[idx] = x;
    }
}

kernel void qwg_gdn_recurrent_rows_f32_k4(
        device const float* y         [[buffer(0)]],
        device const float* betas     [[buffer(1)]],
        device const float* glog      [[buffer(2)]],
        device float*       state     [[buffer(3)]],
        device const float* z         [[buffer(4)]],
        device const float* nw        [[buffer(5)]],
        device float*       out       [[buffer(6)]],
        constant uint&      rPacked   [[buffer(7)]],
        constant uint&      zStride   [[buffer(8)]],
        device float*       stateRow0 [[buffer(9)]],
        device float*       stateRow1 [[buffer(10)]],
        device float*       stateRow2 [[buffer(11)]],
        uint3 tg                      [[threadgroup_position_in_grid]],
        uint  tid                     [[thread_index_in_threadgroup]]) {
    const uint DK = QW_GDN_HEAD_DIM, KH = QW_GDN_QK_HEADS, VH = QW_GDN_V_HEADS;
    const uint VPK = QW_GDN_V_PER_QK, KEYDIM = KH * DK, VALDIM = VH * DK, CONV = QW_GDN_QKV_CH;
    const uint R = rPacked & 0xFFu;
    const uint h = tg.x;
    const uint c = tid & 127u;
    const uint kch = tid >> 7u;
    const uint i = h / VPK;
    const uint k0 = kch * QW_GDN_F32_K4_KC;
    const uint k1 = (kch + 4u) * QW_GDN_F32_K4_KC;
    const uint64_t hOff = (uint64_t)h * 16384u;
    device float* S0 = state + hOff;

    float sreg0[QW_GDN_F32_K4_KC];
    float sreg1[QW_GDN_F32_K4_KC];
    qwg_gdn_f32_k4_load(S0, sreg0, k0, c);
    qwg_gdn_f32_k4_load(S0, sreg1, k1, c);

    if ((rPacked & 0x10000u) != 0u) {
        const uint replayCount = (rPacked >> 20u) & 0xFu;
        const uint readBase = ((rPacked >> 18u) & 1u) * 12u;
        const uint rStride = KEYDIM + VALDIM + VH;
        for (uint rp = 0u; rp < replayCount; ++rp) {
            device const float* rowLog = stateRow1 + (uint64_t)(readBase + rp) * rStride;
            device const float* rk = rowLog + (uint64_t)i * DK;
            const float d = rowLog[KEYDIM + (uint64_t)h * DK + c];
            const float reg = rowLog[KEYDIM + VALDIM + h];
            #pragma clang loop unroll_count(4)
            for (uint j = 0u; j < QW_GDN_F32_K4_KC; ++j) {
                sreg0[j] = qwg_gdn_f32_k4_state_step(sreg0[j], reg, rk[k0 + j], d);
                sreg1[j] = qwg_gdn_f32_k4_state_step(sreg1[j], reg, rk[k1 + j], d);
            }
        }
        if ((rPacked & 0x20000u) != 0u) {
            device float* SMid = stateRow2 + hOff;
            qwg_gdn_f32_k4_store(SMid, sreg0, k0, c);
            qwg_gdn_f32_k4_store(SMid, sreg1, k1, c);
        }
        if (R == 0u) {
            device float* SEnd = stateRow0 + hOff;
            qwg_gdn_f32_k4_store(SEnd, sreg0, k0, c);
            qwg_gdn_f32_k4_store(SEnd, sreg1, k1, c);
            return;
        }
    }

    threadgroup float2 red[1024];
    threadgroup float rho_shared;
    threadgroup float redNorm[4];

    for (uint t = 0u; t < R; ++t) {
        device const float* yT = y + (uint64_t)t * CONV;
        device const float* qrow = yT + (uint64_t)i * DK;
        device const float* krow = yT + KEYDIM + (uint64_t)i * DK;
        const float beta = betas[t * VH + h];
        const float eg = exp(glog[t * VH + h]);

        if (tid < 32u) {
            device const float4* k4 = (device const float4*)krow;
            device const float4* q4 = (device const float4*)qrow;
            const float4 kh = k4[tid];
            const float4 qh = q4[tid];
            const float partial = kh.x * qh.x + kh.y * qh.y + kh.z * qh.z + kh.w * qh.w;
            const float rho_sum = simd_sum(partial);
            if (tid == 0u) rho_shared = rho_sum;
        }

        qwg_gdn_f32_k4_decay_project(sreg0, qrow, krow, eg, k0, c, red + kch * 128u);
        qwg_gdn_f32_k4_decay_project(sreg1, qrow, krow, eg, k1, c, red + (kch + 4u) * 128u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 kv_u = float2(0.0f, 0.0f);
        for (uint q = 0u; q < QW_GDN_F32_K4_CHUNKS; ++q) kv_u += red[q * 128u + c];
        const float delta = (yT[2u * KEYDIM + (uint64_t)h * DK + c] - kv_u.x) * beta;
        const float o = kv_u.y + rho_shared * delta;

        if (kch == 0u) {
            const float sq = simd_sum(o * o);
            if ((tid & 31u) == 0u) redNorm[tid >> 5u] = sq;
        }

        if ((rPacked & 0x10000u) != 0u) {
            qwg_gdn_f32_k4_update(sreg0, krow, delta, k0);
            qwg_gdn_f32_k4_update(sreg1, krow, delta, k1);
            if (R > 1u && t + 1u < R && kch == 0u) {
                const uint rb = (rPacked >> 18u) & 1u;
                const uint wb = ((rPacked & 0x20000u) != 0u)
                    ? ((1u - rb) * 12u)
                    : (rb * 12u + ((rPacked >> 20u) & 0xFu));
                device float* dstLog = stateRow1 + (uint64_t)(wb + t) * (KEYDIM + VALDIM + VH);
                dstLog[KEYDIM + (uint64_t)h * DK + c] = delta;
                if (c == 0u) dstLog[KEYDIM + VALDIM + h] = eg;
                if (h == i * VPK) dstLog[(uint64_t)i * DK + c] = krow[c];
            }
        } else {
            const uint sp0 = (rPacked >> 8u) & 7u;
            const bool hasRing = (rPacked & 0x8000u) != 0u;
            const uint slotIdx = t & 3u;
            device float* SOut = hasRing
                ? (stateRow1 + (uint64_t)((sp0 + t + 1u) & 7u) * ((uint64_t)VH * DK * DK) + hOff)
                : ((slotIdx == 0u ? stateRow0 : (slotIdx == 1u ? stateRow1 : (slotIdx == 2u ? stateRow2 : state))) + hOff);
            qwg_gdn_f32_k4_update_store(sreg0, SOut, krow, delta, k0, c);
            qwg_gdn_f32_k4_update_store(sreg1, SOut, krow, delta, k1, c);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kch == 0u) {
            const uint idx = h * DK + c;
            const float total = redNorm[0] + redNorm[1] + redNorm[2] + redNorm[3];
            const float rms = rsqrt(total * (1.0f / float(DK)) + QW_RMS_EPS);
            const float zv = z[t * zStride + idx];
            const float sig = 1.0f / (1.0f + exp(-zv));
            const float gate = QW_GDN_NORM_SIGMOID ? sig : (zv * sig);
            out[t * VALDIM + idx] = qwg_fwht32_lane_f32(o * rms * nw[c] * gate, c & 31u);
        }
    }

    if ((rPacked & 0x10000u) != 0u) {
        device float* SEnd = stateRow0 + hOff;
        qwg_gdn_f32_k4_store(SEnd, sreg0, k0, c);
        qwg_gdn_f32_k4_store(SEnd, sreg1, k1, c);
    }
}

kernel void qwg_gdn_recurrent_batch_f32_k4(
        device const float*           y         [[buffer(0)]],
        device const float*           betas     [[buffer(1)]],
        device const float*           glog      [[buffer(2)]],
        constant QWGDNBatchPtrTable8& statePtrs [[buffer(3)]],
        device const float*           z         [[buffer(4)]],
        device const float*           nw        [[buffer(5)]],
        device float*                 out       [[buffer(6)]],
        constant uint&                batch     [[buffer(7)]],
        constant uint&                zStride   [[buffer(8)]],
        uint3 tg                                [[threadgroup_position_in_grid]],
        uint  tid                               [[thread_index_in_threadgroup]]) {
    const uint b = tg.z;
    if (b >= batch) return;
    const uint DK = QW_GDN_HEAD_DIM, KH = QW_GDN_QK_HEADS, VH = QW_GDN_V_HEADS;
    const uint VPK = QW_GDN_V_PER_QK, KEYDIM = KH * DK, VALDIM = VH * DK, CONV = QW_GDN_QKV_CH;
    const uint h = tg.x;
    const uint c = tid & 127u;
    const uint kch = tid >> 7u;
    const uint i = h / VPK;
    const uint k0 = kch * QW_GDN_F32_K4_KC;
    const uint k1 = (kch + 4u) * QW_GDN_F32_K4_KC;
    const float beta = betas[(uint64_t)b * VH + h];
    const float eg = exp(glog[(uint64_t)b * VH + h]);
    device float* S = ((device float*)statePtrs.addrs[b]) + (uint64_t)h * 16384u;
    device const float* yB = y + (uint64_t)b * CONV;
    device const float* qrow = yB + (uint64_t)i * DK;
    device const float* krow = yB + KEYDIM + (uint64_t)i * DK;
    threadgroup float2 red[1024];
    threadgroup float rho_shared;
    threadgroup float redNorm[4];

    if (tid < 32u) {
        device const float4* k4 = (device const float4*)krow;
        device const float4* q4 = (device const float4*)qrow;
        const float4 kh = k4[tid];
        const float4 qh = q4[tid];
        const float partial = kh.x * qh.x + kh.y * qh.y + kh.z * qh.z + kh.w * qh.w;
        const float rho_sum = simd_sum(partial);
        if (tid == 0u) rho_shared = rho_sum;
    }

    float sreg0[QW_GDN_F32_K4_KC];
    float sreg1[QW_GDN_F32_K4_KC];
    qwg_gdn_f32_k4_load(S, sreg0, k0, c);
    qwg_gdn_f32_k4_load(S, sreg1, k1, c);
    qwg_gdn_f32_k4_decay_project(sreg0, qrow, krow, eg, k0, c, red + kch * 128u);
    qwg_gdn_f32_k4_decay_project(sreg1, qrow, krow, eg, k1, c, red + (kch + 4u) * 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 kv_u = float2(0.0f, 0.0f);
    for (uint q = 0u; q < QW_GDN_F32_K4_CHUNKS; ++q) kv_u += red[q * 128u + c];
    const float delta = (yB[2u * KEYDIM + (uint64_t)h * DK + c] - kv_u.x) * beta;
    const float o = kv_u.y + rho_shared * delta;
    if (kch == 0u) {
        const float sq = simd_sum(o * o);
        if ((tid & 31u) == 0u) redNorm[tid >> 5u] = sq;
    }

    qwg_gdn_f32_k4_update_store(sreg0, S, krow, delta, k0, c);
    qwg_gdn_f32_k4_update_store(sreg1, S, krow, delta, k1, c);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (kch == 0u) {
        const uint idx = h * DK + c;
        const float total = redNorm[0] + redNorm[1] + redNorm[2] + redNorm[3];
        const float rms = rsqrt(total * (1.0f / float(DK)) + QW_RMS_EPS);
        const float zv = z[(uint64_t)b * zStride + idx];
        const float sig = 1.0f / (1.0f + exp(-zv));
        const float gate = QW_GDN_NORM_SIGMOID ? sig : (zv * sig);
        const float x = qwg_fwht32_lane_f32(o * rms * nw[c] * gate, c & 31u);
        out[(uint64_t)b * VALDIM + idx] = x;
    }
}
