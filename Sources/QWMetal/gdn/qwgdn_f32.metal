// qwgdn_f32.metal — GatedDeltaNet prologue, causal depthwise conv, and single-token / sequence recurrence in f32.
// Shared across GDN-equipped models using f32 conv/recurrence buffers and sigmoid-gated output RMSNorm + H_32.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "include/qw_geometry_constants.metalh"
#include "qw_dequant.metalh"
#include "qwgdn_decode_types.metalh"
using namespace metal;

#define QW_GDN_F32_CHUNKS 8u
#define QW_GDN_F32_KC 16u

// Fused T <= 8 depthwise causal conv (K = 4) + SiLU + per-head q/k L2 norm + glog/beta in f32.
// Grid: 64 threadgroups x 128 threads. TGs 0..15 process key heads 0..15 (q and k); TGs 16..63 process value heads 0..47.
kernel void qwg_gdn_conv_prep_f32(device const float* x        [[buffer(0)]],   // [T][xStride]
                                  device const float* w        [[buffer(1)]],   // [10240][4]
                                  device float*       stA      [[buffer(2)]],   // [3][10240]
                                  device float*       stB      [[buffer(3)]],   // [3][10240]
                                  device const float* bIn      [[buffer(4)]],   // [T][baStride]
                                  device const float* aIn      [[buffer(5)]],   // [T][baStride]
                                  device const float* aLog     [[buffer(6)]],   // [48]
                                  device const float* dtBias   [[buffer(7)]],   // [48]
                                  device float*       y        [[buffer(8)]],   // [T][10240]
                                  device float*       glog     [[buffer(9)]],   // [T][48]
                                  device float*       beta     [[buffer(10)]],  // [T][48]
                                  constant uint&      tPacked  [[buffer(11)]],
                                  constant uint&      xStride  [[buffer(12)]],
                                  constant uint&      baStride [[buffer(13)]],
                                  device float*       stC      [[buffer(14)]],  // [3][10240] (or 8-slot ring base)
                                  device float*       stD      [[buffer(15)]],  // [3][10240]
                                  uint tg [[threadgroup_position_in_grid]],
                                  uint d  [[thread_position_in_threadgroup]]) {
    const uint DK = QW_GDN_HEAD_DIM, KH = QW_GDN_QK_HEADS, VH = QW_GDN_V_HEADS;
    const uint CONV = QW_GDN_QKV_CH, KEYDIM = KH * DK;
    const uint T = tPacked & 0xFFu;
    const uint p0 = (tPacked >> 8u) & 7u;
    const bool hasRing = (tPacked & 0x8000u) != 0u;
    threadgroup float qPart[4], kPart[4];
    device float* stOuts[4] = { stB, stC, stD, stA };
    if (tg < KH) {
        const uint cq = tg * DK + d;
        const float wq0 = w[cq * 4u], wq1 = w[cq * 4u + 1u], wq2 = w[cq * 4u + 2u], wq3 = w[cq * 4u + 3u];
        float pq0 = stA[cq], pq1 = stA[CONV + cq], pq2 = stA[2u * CONV + cq];

        const uint ck = KEYDIM + cq;
        const float wk0 = w[ck * 4u], wk1 = w[ck * 4u + 1u], wk2 = w[ck * 4u + 2u], wk3 = w[ck * 4u + 3u];
        float pk0 = stA[ck], pk1 = stA[CONV + ck], pk2 = stA[2u * CONV + ck];
        const float qScale = 1.0f / sqrt(float(DK));

        for (uint t = 0u; t < T; ++t) {
            device float* stOut = hasRing ? (stC + (uint64_t)((p0 + t + 1u) & 7u) * (3u * CONV)) : stOuts[t & 3u];
            const float pq3 = x[(uint64_t)t * xStride + cq];
            const float accQ = wq0 * pq0 + wq1 * pq1 + wq2 * pq2 + wq3 * pq3;
            const float q = accQ / (1.0f + exp(-accQ));
            stOut[cq] = pq1; stOut[CONV + cq] = pq2; stOut[2u * CONV + cq] = pq3;
            pq0 = pq1; pq1 = pq2; pq2 = pq3;

            const float pk3 = x[(uint64_t)t * xStride + ck];
            const float accK = wk0 * pk0 + wk1 * pk1 + wk2 * pk2 + wk3 * pk3;
            const float k = accK / (1.0f + exp(-accK));
            stOut[ck] = pk1; stOut[CONV + ck] = pk2; stOut[2u * CONV + ck] = pk3;
            pk0 = pk1; pk1 = pk2; pk2 = pk3;

            const float qn = simd_sum(q * q), kn = simd_sum(k * k);
            if ((d & 31u) == 0u) { qPart[d >> 5u] = qn; kPart[d >> 5u] = kn; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float qTot = qPart[0] + qPart[1] + qPart[2] + qPart[3];
            const float kTot = kPart[0] + kPart[1] + kPart[2] + kPart[3];
            const float qInv = 1.0f / sqrt(qTot + 1e-6f), kInv = 1.0f / sqrt(kTot + 1e-6f);
            y[(uint64_t)t * CONV + cq] = q * qInv * qScale;
            y[(uint64_t)t * CONV + ck] = k * kInv;
            if (t + 1u < T) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint hv = tg - KH;
        const uint cv = 2u * KEYDIM + hv * DK + d;
        const float wv0 = w[cv * 4u], wv1 = w[cv * 4u + 1u], wv2 = w[cv * 4u + 2u], wv3 = w[cv * 4u + 3u];
        float pv0 = stA[cv], pv1 = stA[CONV + cv], pv2 = stA[2u * CONV + cv];
        const float al = -exp(aLog[hv]), dt = dtBias[hv];
        for (uint t = 0u; t < T; ++t) {
            device float* stOut = hasRing ? (stC + (uint64_t)((p0 + t + 1u) & 7u) * (3u * CONV)) : stOuts[t & 3u];
            const float pv3 = x[(uint64_t)t * xStride + cv];
            const float accV = wv0 * pv0 + wv1 * pv1 + wv2 * pv2 + wv3 * pv3;
            y[(uint64_t)t * CONV + cv] = accV / (1.0f + exp(-accV));
            stOut[cv] = pv1; stOut[CONV + cv] = pv2; stOut[2u * CONV + cv] = pv3;
            pv0 = pv1; pv1 = pv2; pv2 = pv3;
            if (d == 0u) {
                const float xv = aIn[(uint64_t)t * baStride + hv] + dt;
                const float sp = (xv > 20.0f) ? xv : log(1.0f + exp(xv));
                glog[(uint64_t)t * VH + hv] = al * sp;
                beta[(uint64_t)t * VH + hv] = 1.0f / (1.0f + exp(-bIn[(uint64_t)t * baStride + hv]));
            }
        }
    }
}

kernel void qwg_gdn_recurrent_f32(
        device const float* y      [[buffer(0)]],   // this step: q̂‖k̂‖v (10240)
        device const float* betas  [[buffer(1)]],   // [48]
        device const float* glog   [[buffer(2)]],   // [48]
        device float*       state  [[buffer(3)]],   // [48][128][128] in place
        device const float* z      [[buffer(4)]],   // [48 * 128] f32 gate
        device const float* nw     [[buffer(5)]],   // [128] f32 norm weight
        device float*       out    [[buffer(6)]],   // [48 * 128] f32 gated norm + H_32 out
        uint3 tg                   [[threadgroup_position_in_grid]],
        uint  tid                  [[thread_index_in_threadgroup]],
        uint3 tptg3                [[threads_per_threadgroup]]) {
    const uint DK = QW_GDN_HEAD_DIM, KH = QW_GDN_QK_HEADS;
    const uint VPK = QW_GDN_V_PER_QK, KEYDIM = KH * DK;
    const uint h = tg.x;                 // v-head 0..VH-1
    const uint c = tid & (DK - 1u);      // v-column (32 consecutive per SG)
    const uint kch = tid >> 7u;          // k-chunk 0..7
    const uint kChunks = max(1u, tptg3.x >> 7u);
    const uint i = h / VPK;              // KEY head it shares
    const float beta = betas[h];
    const float eg = exp(glog[h]);
    device float* S = state + (uint64_t)h * (DK * DK);       // S[k][c] at k*DK+c
    device const float* qrow = y + (uint64_t)i * DK;
    device const float* krow = y + KEYDIM + (uint64_t)i * DK;
    threadgroup float2 red[1024];
    threadgroup float rho_shared;
    threadgroup float redNorm[4];

    if (tid < 32u) {
        device const float4* k4 = (device const float4*)krow;
        device const float4* q4 = (device const float4*)qrow;
        float4 kh = k4[tid];
        float4 qh = q4[tid];
        float partial = float(kh.x) * float(qh.x) + float(kh.y) * float(qh.y)
                      + float(kh.z) * float(qh.z) + float(kh.w) * float(qh.w);
        float rho_sum = simd_sum(partial);
        if (tid == 0u) {
            rho_shared = rho_sum;
        }
    }

    float sreg[QW_GDN_F32_KC];
    if (kChunks == 8u) {
        const uint k0 = kch * QW_GDN_F32_KC;
        float kvp = 0.0f;
        float up  = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < QW_GDN_F32_KC; ++j) {
            const uint k = k0 + j;
            const float s = S[k * 128u + c] * eg;
            sreg[j] = s;
            kvp = fma(s, float(krow[k]), kvp);
            up  = fma(s, float(qrow[k]), up);
        }
        red[tid] = float2(kvp, up);
    } else {
        for (uint tile = kch; tile < QW_GDN_F32_CHUNKS; tile += kChunks) {
            const uint tk0 = tile * QW_GDN_F32_KC;
            float kvp = 0.0f;
            float up  = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < QW_GDN_F32_KC; ++j) {
                const uint k = tk0 + j;
                const float s = S[k * 128u + c] * eg;
                kvp = fma(s, float(krow[k]), kvp);
                up  = fma(s, float(qrow[k]), up);
            }
            red[tile * 128u + c] = float2(kvp, up);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 kv_u = float2(0.0f, 0.0f);
    for (uint q = 0u; q < QW_GDN_F32_CHUNKS; q++) {
        kv_u += red[q * 128u + c];
    }
    const float kv = kv_u.x;
    const float u  = kv_u.y;
    const float delta = (float(y[2u * KEYDIM + (uint64_t)h * DK + c]) - kv) * beta;

    const float o = u + rho_shared * delta;
    if (kch == 0u) {
        const float sq = simd_sum(o * o);
        if ((tid & 31u) == 0u) {
            redNorm[tid >> 5u] = sq;
        }
    }

    if (kChunks == 8u) {
        const uint k0 = kch * QW_GDN_F32_KC;
        #pragma unroll
        for (uint j = 0u; j < QW_GDN_F32_KC; ++j) {
            const uint k = k0 + j;
            S[k * 128u + c] = sreg[j] + float(krow[k]) * delta;
        }
    } else {
        for (uint tile = kch; tile < QW_GDN_F32_CHUNKS; tile += kChunks) {
            const uint tk0 = tile * QW_GDN_F32_KC;
            #pragma unroll
            for (uint j = 0u; j < QW_GDN_F32_KC; ++j) {
                const uint k = tk0 + j;
                S[k * 128u + c] = (S[k * 128u + c] * eg) + float(krow[k]) * delta;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kch == 0u) {
        const uint idx = h * DK + c;
        const float total = redNorm[0] + redNorm[1] + redNorm[2] + redNorm[3];
        const float rms = rsqrt(total * (1.0f / float(DK)) + QW_RMS_EPS);
        const float zv = z[idx];
        const float sig = 1.0f / (1.0f + exp(-zv));
        const float gate = QW_GDN_NORM_SIGMOID ? sig : (zv * sig);
        float x = o * rms * nw[c] * gate;
        const uint lane = c & 31u;
        x = qwg_fwht32_lane_f32(x, lane);
        out[idx] = x;
    }
}

// Fused batched depthwise causal conv (K = 4) + SiLU + per-head q/k L2 norm + glog/beta in f32.
// Grid: (64, T, 1) threadgroups x 128 threads. TGs 0..15 process key heads 0..15; TGs 16..63 process value heads 0..47.
kernel void qwg_gdn_conv_prep_seq_f32(device const float* x       [[buffer(0)]],   // [T][xStride]
                                      device const float* w       [[buffer(1)]],   // [10240][4]
                                      device const float* stIn    [[buffer(2)]],   // [3][10240]
                                      device float*       stOut   [[buffer(3)]],   // [3][10240]
                                      device const float* bIn     [[buffer(4)]],   // [T][48]
                                      device const float* aIn     [[buffer(5)]],   // [T][48]
                                      device const float* aLog    [[buffer(6)]],   // [48]
                                      device const float* dtBias  [[buffer(7)]],   // [48]
                                      device float*       y       [[buffer(8)]],   // [T][10240]
                                      device float*       glog    [[buffer(9)]],   // [T][48]
                                      device float*       beta    [[buffer(10)]],  // [T][48]
                                      constant uint&      T       [[buffer(11)]],
                                      constant uint&      xStride [[buffer(12)]],
                                      constant uint&      baStride [[buffer(13)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint  d  [[thread_index_in_threadgroup]]) {
    const uint DK = QW_GDN_HEAD_DIM, KH = QW_GDN_QK_HEADS, VH = QW_GDN_V_HEADS;
    const uint CONV = QW_GDN_QKV_CH, KEYDIM = KH * DK;
    threadgroup float qPart[4], kPart[4];
    const uint hIdx = tg.x, t = tg.y;
    device float* yT = y + (uint64_t)t * CONV;
    if (hIdx < KH) {
        const uint cq = hIdx * DK + d;
        const float wq0 = w[cq * 4u], wq1 = w[cq * 4u + 1u], wq2 = w[cq * 4u + 2u], wq3 = w[cq * 4u + 3u];
        const float pq0 = (t >= 3u) ? x[(uint64_t)(t - 3u) * xStride + cq] : stIn[t * CONV + cq];
        const float pq1 = (t >= 2u) ? x[(uint64_t)(t - 2u) * xStride + cq] : stIn[(t + 1u) * CONV + cq];
        const float pq2 = (t >= 1u) ? x[(uint64_t)(t - 1u) * xStride + cq] : stIn[(t + 2u) * CONV + cq];
        const float pq3 = x[(uint64_t)t * xStride + cq];
        const float accQ = wq0 * pq0 + wq1 * pq1 + wq2 * pq2 + wq3 * pq3;
        const float q = accQ / (1.0f + exp(-accQ));

        const uint ck = KEYDIM + cq;
        const float wk0 = w[ck * 4u], wk1 = w[ck * 4u + 1u], wk2 = w[ck * 4u + 2u], wk3 = w[ck * 4u + 3u];
        const float pk0 = (t >= 3u) ? x[(uint64_t)(t - 3u) * xStride + ck] : stIn[t * CONV + ck];
        const float pk1 = (t >= 2u) ? x[(uint64_t)(t - 2u) * xStride + ck] : stIn[(t + 1u) * CONV + ck];
        const float pk2 = (t >= 1u) ? x[(uint64_t)(t - 1u) * xStride + ck] : stIn[(t + 2u) * CONV + ck];
        const float pk3 = x[(uint64_t)t * xStride + ck];
        const float accK = wk0 * pk0 + wk1 * pk1 + wk2 * pk2 + wk3 * pk3;
        const float k = accK / (1.0f + exp(-accK));

        if (t + 1u == T) {
            stOut[cq] = pq1; stOut[CONV + cq] = pq2; stOut[2u * CONV + cq] = pq3;
            stOut[ck] = pk1; stOut[CONV + ck] = pk2; stOut[2u * CONV + ck] = pk3;
        }
        const float qn = simd_sum(q * q), kn = simd_sum(k * k);
        if ((d & 31u) == 0u) { qPart[d >> 5u] = qn; kPart[d >> 5u] = kn; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float qTot = qPart[0] + qPart[1] + qPart[2] + qPart[3];
        const float kTot = kPart[0] + kPart[1] + kPart[2] + kPart[3];
        const float qInv = 1.0f / sqrt(qTot + 1e-6f), kInv = 1.0f / sqrt(kTot + 1e-6f);
        const float qScale = 1.0f / sqrt(float(DK));
        yT[cq] = q * qInv * qScale;
        yT[ck] = k * kInv;
    } else {
        const uint hv = hIdx - KH;
        const uint cv = 2u * KEYDIM + hv * DK + d;
        const float wv0 = w[cv * 4u], wv1 = w[cv * 4u + 1u], wv2 = w[cv * 4u + 2u], wv3 = w[cv * 4u + 3u];
        const float pv0 = (t >= 3u) ? x[(uint64_t)(t - 3u) * xStride + cv] : stIn[t * CONV + cv];
        const float pv1 = (t >= 2u) ? x[(uint64_t)(t - 2u) * xStride + cv] : stIn[(t + 1u) * CONV + cv];
        const float pv2 = (t >= 1u) ? x[(uint64_t)(t - 1u) * xStride + cv] : stIn[(t + 2u) * CONV + cv];
        const float pv3 = x[(uint64_t)t * xStride + cv];
        const float accV = wv0 * pv0 + wv1 * pv1 + wv2 * pv2 + wv3 * pv3;
        yT[cv] = accV / (1.0f + exp(-accV));
        if (t + 1u == T) {
            stOut[cv] = pv1; stOut[CONV + cv] = pv2; stOut[2u * CONV + cv] = pv3;
        }
        if (d == 0u) {
            const float xv = aIn[(uint64_t)t * baStride + hv] + dtBias[hv];
            const float sp = (xv > 20.0f) ? xv : log(1.0f + exp(xv));
            glog[(uint64_t)t * VH + hv] = -exp(aLog[hv]) * sp;
            beta[(uint64_t)t * VH + hv] = 1.0f / (1.0f + exp(-bIn[(uint64_t)t * baStride + hv]));
        }
    }
}

// Register-resident multi-token GDN recurrence in f32: 4 column-blocks per v-head (192 TGs x 128 threads), 4-lane
// simd_shuffle reduction. BLK tokens of k/q/v/beta/eg are staged in threadgroup memory per barrier pair so the
// serial token chain reads threadgroup memory instead of device memory. Writes raw o to out.
template <uint BLK>
static inline void qwg_gdn_recurrent_seq_tg_impl(device const float* y, device const float* betas,
                                                 device const float* glog, device float* state, device float* out,
                                                 uint T, uint CONV, uint VHEADS, uint2 tg, uint sgi, uint lane,
                                                 threadgroup float* kS, threadgroup float* qS,
                                                 threadgroup float* vS, threadgroup float* bS, threadgroup float* eS) {
    const uint cBlock = tg.x;
    const uint h = tg.y;
    const uint kch = lane & 3u;
    const uint cl = (sgi << 3u) + (lane >> 2u);
    const uint c = cBlock * 32u + cl;
    const uint qCh = (CONV - VHEADS * 128u) >> 1u;
    const uint kh = max(1u, qCh >> 7u);
    const uint i = (VHEADS == kh * 3u) ? (h / 3u) : (h / max(1u, VHEADS / kh));
    const uint k0 = kch * 32u;
    const uint VD = 128u;
    const uint VSTRIDE = VHEADS * VD;
    const uint tid = sgi * 32u + lane;
    device float* S = state + (uint64_t)h * 16384u;

    float sreg[32];
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) sreg[j] = S[(k0 + j) * VD + c];

    for (uint tb = 0u; tb < T; tb += BLK) {
        const uint nb = min(BLK, T - tb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = 0u; b < nb; ++b) {
            device const float* yT = y + (uint64_t)(tb + b) * CONV;
            kS[b * 128u + tid] = yT[qCh + i * VD + tid];
            qS[b * 128u + tid] = yT[i * VD + tid];
            if (tid < 32u) vS[b * 32u + tid] = yT[2u * qCh + (uint64_t)h * VD + cBlock * 32u + tid];
        }
        if (tid < nb) {
            bS[tid] = betas[(uint64_t)(tb + tid) * VHEADS + h];
            eS[tid] = exp(glog[(uint64_t)(tb + tid) * VHEADS + h]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = 0u; b < nb; ++b) {
            threadgroup const float* krow = kS + b * 128u;
            threadgroup const float* qrow = qS + b * 128u;
            const float beta = bS[b];
            const float eg = eS[b];
            const float4 kh = ((threadgroup const float4*)krow)[lane];
            const float4 qh = ((threadgroup const float4*)qrow)[lane];
            const float partial = float(kh.x) * float(qh.x) + float(kh.y) * float(qh.y)
                                + float(kh.z) * float(qh.z) + float(kh.w) * float(qh.w);
            const float rho = simd_sum(partial);

            float kvp = 0.0f;
            float up = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) {
                const uint k = k0 + j;
                const float s = sreg[j] * eg;
                sreg[j] = s;
                kvp = fma(s, krow[k], kvp);
                up = fma(s, qrow[k], up);
            }
            float2 kv_u = float2(kvp, up);
            kv_u += simd_shuffle_xor(kv_u, 1u);
            kv_u += simd_shuffle_xor(kv_u, 2u);
            const float delta = (vS[b * 32u + cl] - kv_u.x) * beta;

            #pragma unroll
            for (uint j = 0u; j < 32u; ++j) {
                const uint k = k0 + j;
                sreg[j] += krow[k] * delta;
            }

            if (kch == 0u) {
                out[(uint64_t)(tb + b) * VSTRIDE + (uint64_t)h * VD + c] = kv_u.y + rho * delta;
            }
        }
    }
    #pragma unroll
    for (uint j = 0u; j < 32u; ++j) S[(k0 + j) * VD + c] = sreg[j];
}

kernel void qwg_gdn_recurrent_seq_f32(
        device const float* y      [[buffer(0)]],   // [T][CONV] conv output
        device const float* betas  [[buffer(1)]],   // [T][vHeads]
        device const float* glog   [[buffer(2)]],   // [T][vHeads]
        device float*       state  [[buffer(3)]],   // [vHeads][128][128], in place
        device float*       out    [[buffer(4)]],   // [T][vHeads*128] raw o
        constant uint&      T      [[buffer(5)]],
        constant uint&      CONV   [[buffer(6)]],
        constant uint&      VHEADS [[buffer(7)]],
        uint2 tg   [[threadgroup_position_in_grid]],
        uint  sgi  [[simdgroup_index_in_threadgroup]],
        uint  lane [[thread_index_in_simdgroup]]) {
    constexpr uint BLK = 8u;
    threadgroup float kS[BLK * 128u], qS[BLK * 128u], vS[BLK * 32u], bS[BLK], eS[BLK];
    qwg_gdn_recurrent_seq_tg_impl<BLK>(y, betas, glog, state, out, T, CONV, VHEADS, tg, sgi, lane, kS, qS, vS, bS, eS);
}

// Per-head in-place RMSNorm + sigmoid(z) gate + 32-point WHT (H_32) over [T, VHEADS * 128] f32 output.
kernel void qwg_gdn_norm_sigmoid_f32(
        device float*       out      [[buffer(0)]],   // [T][vHeads*128], in-place
        device const float* z        [[buffer(1)]],   // [T][ZSTRIDE]
        device const float* nw       [[buffer(2)]],   // [128]
        constant uint&      VHEADS   [[buffer(3)]],
        constant uint&      ZSTRIDE  [[buffer(4)]],
        device half*        out16    [[buffer(5)]],
        constant uint&      hasOut16 [[buffer(6)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    const uint h = tg.x, t = tg.y, c = tid;
    const uint VD = 128u;
    const uint VSTRIDE = VHEADS * VD;
    const uint64_t idx = (uint64_t)t * VSTRIDE + (uint64_t)h * VD + c;
    const float o = out[idx];
    threadgroup float redNorm[4];
    const float sq = simd_sum(o * o);
    if ((tid & 31u) == 0u) redNorm[tid >> 5u] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = redNorm[0] + redNorm[1] + redNorm[2] + redNorm[3];
    const float rms = rsqrt(total * (1.0f / 128.0f) + QW_RMS_EPS);
    const float zn = z[(uint64_t)t * ZSTRIDE + (uint64_t)h * VD + c];
    const float sig = 1.0f / (1.0f + exp(-zn));
    const float gate = QW_GDN_NORM_SIGMOID ? sig : (zn * sig);
    float x = o * rms * float(nw[c]) * gate;
    const uint lane = tid & 31u;
    x = qwg_fwht32_lane_f32(x, lane);
    const float rotVal = x;
    if (hasOut16 != 0u) {
        out16[idx] = half(rotVal);
    } else {
        out[idx] = rotVal;
    }
}

// Exact fmul + fma state update matching the barrier-separated forward recurrence bit-for-bit.
static inline float qwg_gdn_state_step_f32(float s, float eg, float kVal, float delta) {
#pragma clang fp contract(off) reassociate(off)
    const float decayed = s * eg;
    return fma(kVal, delta, decayed);
}

// Verify rows: R tokens through the T = 1 recurrence (qwg_gdn_recurrent_f32) in ONE dispatch. The per-row
// arithmetic and reduction order are the T = 1 kernel's; the state is carried in registers between rows, so
// each row reads exactly the value the T = 1 step would reload from memory (a float store/reload is exact).
kernel void qwg_gdn_recurrent_rows_f32(
        device const float* y         [[buffer(0)]],   // [R][10240] conv output per row
        device const float* betas     [[buffer(1)]],   // [R][48]
        device const float* glog      [[buffer(2)]],   // [R][48]
        device float*       state     [[buffer(3)]],   // [48][128][128] initial state (and post-row-3 slot)
        device const float* z         [[buffer(4)]],   // row t at z + t * zStride
        device const float* nw        [[buffer(5)]],   // [128]
        device float*       out       [[buffer(6)]],   // [R][48 * 128]
        constant uint&      rPacked   [[buffer(7)]],
        constant uint&      zStride   [[buffer(8)]],
        device float*       stateRow0 [[buffer(9)]],   // post-row-0 slot (or deferred S_end)
        device float*       stateRow1 [[buffer(10)]],  // post-row-1 / 8-slot ring / deferred replayLog[24]
        device float*       stateRow2 [[buffer(11)]],  // post-row-2 slot (or deferred S_mid)
        uint3 tg                      [[threadgroup_position_in_grid]],
        uint  tid                     [[thread_index_in_threadgroup]],
        uint3 tptg3                   [[threads_per_threadgroup]]) {
    const uint DK = QW_GDN_HEAD_DIM, KH = QW_GDN_QK_HEADS, VH = QW_GDN_V_HEADS;
    const uint VPK = QW_GDN_V_PER_QK, KEYDIM = KH * DK, VALDIM = VH * DK, CONV = QW_GDN_QKV_CH;
    const uint R = rPacked & 0xFFu;
    const uint h = tg.x;                 // v-head 0..VH-1
    const uint c = tid & (DK - 1u);      // v-column
    const uint kch = tid >> 7u;          // k-chunk 0..7
    const uint kChunks = max(1u, tptg3.x >> 7u);
    const uint i = h / VPK;              // KEY head it shares
    const uint k0 = kch * QW_GDN_F32_KC;
    const uint64_t hOff = (uint64_t)h * (DK * DK);
    device float* S0 = state + hOff;

    float sreg[QW_GDN_F32_KC];
    if (kChunks == 8u) {
        #pragma unroll
        for (uint j = 0u; j < QW_GDN_F32_KC; ++j) sreg[j] = S0[(k0 + j) * 128u + c];
    }

    if ((rPacked & 0x10000u) != 0u && kChunks == 8u) {
        const uint replayCount = (rPacked >> 20u) & 0xFu;
        const uint readBase = ((rPacked >> 18u) & 1u) * 12u;
        const uint rStride = KEYDIM + VALDIM + VH;
        for (uint rp = 0u; rp < replayCount; ++rp) {
            device const float* rowLog = stateRow1 + (uint64_t)(readBase + rp) * rStride;
            device const float* rk = rowLog + (uint64_t)i * DK;
            const float d = rowLog[KEYDIM + (uint64_t)h * DK + c];
            const float reg = rowLog[KEYDIM + VALDIM + h];
            #pragma unroll
            for (uint j = 0u; j < QW_GDN_F32_KC; ++j) {
                sreg[j] = qwg_gdn_state_step_f32(sreg[j], reg, rk[k0 + j], d);
            }
        }
        if ((rPacked & 0x20000u) != 0u) {
            device float* SMid = stateRow2 + hOff;
            #pragma unroll
            for (uint j = 0u; j < QW_GDN_F32_KC; ++j) SMid[(k0 + j) * 128u + c] = sreg[j];
        }
        if (R == 0u) {
            device float* SEnd = stateRow0 + hOff;
            #pragma unroll
            for (uint j = 0u; j < QW_GDN_F32_KC; ++j) SEnd[(k0 + j) * 128u + c] = sreg[j];
            return;
        }
    }

    threadgroup float2 red[1024];
    threadgroup float rho_shared;
    threadgroup float redNorm[4];
    device const float* SPrev = S0;

    for (uint t = 0u; t < R; ++t) {
        device const float* yT = y + (uint64_t)t * CONV;
        device const float* qrow = yT + (uint64_t)i * DK;
        device const float* krow = yT + KEYDIM + (uint64_t)i * DK;
        const float beta = betas[t * VH + h];
        const float eg = exp(glog[t * VH + h]);

        if (tid < 32u) {
            device const float4* k4 = (device const float4*)krow;
            device const float4* q4 = (device const float4*)qrow;
            float4 kh = k4[tid];
            float4 qh = q4[tid];
            float partial = float(kh.x) * float(qh.x) + float(kh.y) * float(qh.y)
                          + float(kh.z) * float(qh.z) + float(kh.w) * float(qh.w);
            float rho_sum = simd_sum(partial);
            if (tid == 0u) {
                rho_shared = rho_sum;
            }
        }

        if (kChunks == 8u) {
            float kvp = 0.0f;
            float up  = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < QW_GDN_F32_KC; ++j) {
                const uint k = k0 + j;
                const float s = sreg[j] * eg;
                sreg[j] = s;
                kvp = fma(s, float(krow[k]), kvp);
                up  = fma(s, float(qrow[k]), up);
            }
            red[tid] = float2(kvp, up);
        } else {
            for (uint tile = kch; tile < QW_GDN_F32_CHUNKS; tile += kChunks) {
                const uint tk0 = tile * QW_GDN_F32_KC;
                float kvp = 0.0f;
                float up  = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < QW_GDN_F32_KC; ++j) {
                    const uint k = tk0 + j;
                    const float s = SPrev[k * 128u + c] * eg;
                    kvp = fma(s, float(krow[k]), kvp);
                    up  = fma(s, float(qrow[k]), up);
                }
                red[tile * 128u + c] = float2(kvp, up);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 kv_u = float2(0.0f, 0.0f);
        for (uint q = 0u; q < QW_GDN_F32_CHUNKS; q++) {
            kv_u += red[q * 128u + c];
        }
        const float kv = kv_u.x;
        const float u  = kv_u.y;
        const float delta = (float(yT[2u * KEYDIM + (uint64_t)h * DK + c]) - kv) * beta;

        const float o = u + rho_shared * delta;
        if (kch == 0u) {
            const float sq = simd_sum(o * o);
            if ((tid & 31u) == 0u) {
                redNorm[tid >> 5u] = sq;
            }
        }

        if ((rPacked & 0x10000u) != 0u && kChunks == 8u) {
            #pragma unroll
            for (uint j = 0u; j < QW_GDN_F32_KC; ++j) {
                sreg[j] = fma(float(krow[k0 + j]), delta, sreg[j]);
            }
            if (R > 1u && t + 1u < R && kch == 0u) {
                const uint rb = (rPacked >> 18u) & 1u;
                const uint wb = ((rPacked & 0x20000u) != 0u) ? ((1u - rb) * 12u) : (rb * 12u + ((rPacked >> 20u) & 0xFu));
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
            if (kChunks == 8u) {
                #pragma unroll
                for (uint j = 0u; j < QW_GDN_F32_KC; ++j) {
                    const uint k = k0 + j;
                    sreg[j] = fma(float(krow[k]), delta, sreg[j]);
                    SOut[k * 128u + c] = sreg[j];
                }
            } else {
                for (uint tile = kch; tile < QW_GDN_F32_CHUNKS; tile += kChunks) {
                    const uint tk0 = tile * QW_GDN_F32_KC;
                    #pragma unroll
                    for (uint j = 0u; j < QW_GDN_F32_KC; ++j) {
                        const uint k = tk0 + j;
                        SOut[k * 128u + c] = (SPrev[k * 128u + c] * eg) + float(krow[k]) * delta;
                    }
                }
                SPrev = SOut;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kch == 0u) {
            const uint idx = h * DK + c;
            const float total = redNorm[0] + redNorm[1] + redNorm[2] + redNorm[3];
            const float rms = rsqrt(total * (1.0f / float(DK)) + QW_RMS_EPS);
            const float zv = z[t * zStride + idx];
            const float sig = 1.0f / (1.0f + exp(-zv));
            const float gate = QW_GDN_NORM_SIGMOID ? sig : (zv * sig);
            float x = o * rms * nw[c] * gate;
            const uint lane = c & 31u;
            x = qwg_fwht32_lane_f32(x, lane);
            out[t * VALDIM + idx] = x;
        }
    }
    if ((rPacked & 0x10000u) != 0u && kChunks == 8u) {
        device float* SEnd = stateRow0 + hOff;
        #pragma unroll
        for (uint j = 0u; j < QW_GDN_F32_KC; ++j) SEnd[(k0 + j) * 128u + c] = sreg[j];
    }
}

static inline float qwg_conv4_dot_f32(float w0, float p0, float w1, float p1, float w2, float p2, float w3, float p3) {
#pragma clang fp contract(off) reassociate(off)
    return fma(w3, p3, fma(w2, p2, fma(w1, p1, w0 * p0)));
}

// Batched multi-slot T = 1 depthwise conv + SiLU + q/k L2 norm + glog/beta in f32 (grid.z = B <= 8).
kernel void qwg_gdn_conv_prep_batch_f32(
        device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
        constant QWGDNBatchPtrTable8& stInPtrs [[buffer(2)]], constant QWGDNBatchPtrTable8& stOutPtrs [[buffer(3)]],
        device const float* bIn [[buffer(4)]], device const float* aIn [[buffer(5)]],
        device const float* aLog [[buffer(6)]], device const float* dtBias [[buffer(7)]],
        device float* y [[buffer(8)]], device float* glog [[buffer(9)]], device float* beta [[buffer(10)]],
        constant uint& batch [[buffer(11)]], constant uint& xStride [[buffer(12)]], constant uint& baStride [[buffer(13)]],
        uint3 tg [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    const uint b = tg.z;
    if (b >= batch) return;
    const uint DK = QW_GDN_HEAD_DIM, KH = QW_GDN_QK_HEADS, VH = QW_GDN_V_HEADS;
    const uint CONV = QW_GDN_QKV_CH, KEYDIM = KH * DK;
    device const float* stIn = (device const float*)stInPtrs.addrs[b];
    device float* stOut = (device float*)stOutPtrs.addrs[b];
    device const float* xRow = x + (uint64_t)b * xStride;
    device float* yRow = y + (uint64_t)b * CONV;
    threadgroup float qPart[4], kPart[4];
    if (tg.x < KH) {
        const uint cq = tg.x * DK + d;
        const float pq0 = stIn[cq], pq1 = stIn[CONV + cq], pq2 = stIn[2u * CONV + cq], pq3 = xRow[cq];
        const float accQ = qwg_conv4_dot_f32(w[cq * 4u], pq0, w[cq * 4u + 1u], pq1, w[cq * 4u + 2u], pq2, w[cq * 4u + 3u], pq3);
        const float q = accQ / (1.0f + exp(-accQ));
        stOut[cq] = pq1; stOut[CONV + cq] = pq2; stOut[2u * CONV + cq] = pq3;

        const uint ck = KEYDIM + cq;
        const float pk0 = stIn[ck], pk1 = stIn[CONV + ck], pk2 = stIn[2u * CONV + ck], pk3 = xRow[ck];
        const float accK = qwg_conv4_dot_f32(w[ck * 4u], pk0, w[ck * 4u + 1u], pk1, w[ck * 4u + 2u], pk2, w[ck * 4u + 3u], pk3);
        const float k = accK / (1.0f + exp(-accK));
        stOut[ck] = pk1; stOut[CONV + ck] = pk2; stOut[2u * CONV + ck] = pk3;

        const float qn = simd_sum(q * q), kn = simd_sum(k * k);
        if ((d & 31u) == 0u) { qPart[d >> 5u] = qn; kPart[d >> 5u] = kn; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float qTot = qPart[0] + qPart[1] + qPart[2] + qPart[3];
        const float kTot = kPart[0] + kPart[1] + kPart[2] + kPart[3];
        const float qScale = 1.0f / sqrt(float(DK));
        const float qInv = 1.0f / sqrt(qTot + 1e-6f), kInv = 1.0f / sqrt(kTot + 1e-6f);
        yRow[cq] = q * qInv * qScale;
        yRow[ck] = k * kInv;
    } else {
        const uint hv = tg.x - KH;
        const uint cv = 2u * KEYDIM + hv * DK + d;
        const float pv0 = stIn[cv], pv1 = stIn[CONV + cv], pv2 = stIn[2u * CONV + cv], pv3 = xRow[cv];
        const float accV = qwg_conv4_dot_f32(w[cv * 4u], pv0, w[cv * 4u + 1u], pv1, w[cv * 4u + 2u], pv2, w[cv * 4u + 3u], pv3);
        yRow[cv] = accV / (1.0f + exp(-accV));
        stOut[cv] = pv1; stOut[CONV + cv] = pv2; stOut[2u * CONV + cv] = pv3;
        if (d == 0u) {
            const float xv = aIn[(uint64_t)b * baStride + hv] + dtBias[hv];
            const float sp = (xv > 20.0f) ? xv : log(1.0f + exp(xv));
            glog[(uint64_t)b * VH + hv] = (-exp(aLog[hv])) * sp;
            beta[(uint64_t)b * VH + hv] = 1.0f / (1.0f + exp(-bIn[(uint64_t)b * baStride + hv]));
        }
    }
}

// Batched multi-slot T = 1 GDN recurrence + gated norm + H_32 in f32 (grid.z = B <= 8).
kernel void qwg_gdn_recurrent_batch_f32(
        device const float* y [[buffer(0)]], device const float* betas [[buffer(1)]],
        device const float* glog [[buffer(2)]], constant QWGDNBatchPtrTable8& statePtrs [[buffer(3)]],
        device const float* z [[buffer(4)]], device const float* nw [[buffer(5)]],
        device float* out [[buffer(6)]], constant uint& batch [[buffer(7)]], constant uint& zStride [[buffer(8)]],
        uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
        uint3 tptg3 [[threads_per_threadgroup]]) {
    const uint b = tg.z;
    if (b >= batch) return;
    const uint DK = QW_GDN_HEAD_DIM, KH = QW_GDN_QK_HEADS, VH = QW_GDN_V_HEADS;
    const uint VPK = QW_GDN_V_PER_QK, KEYDIM = KH * DK, VALDIM = VH * DK, CONV = QW_GDN_QKV_CH;
    const uint h = tg.x;
    const uint c = tid & (DK - 1u);
    const uint kch = tid >> 7u;
    const uint kChunks = max(1u, tptg3.x >> 7u);
    const uint i = h / VPK;
    const float beta = betas[(uint64_t)b * VH + h];
    const float eg = exp(glog[(uint64_t)b * VH + h]);
    device float* S = ((device float*)statePtrs.addrs[b]) + (uint64_t)h * (DK * DK);
    device const float* yB = y + (uint64_t)b * CONV;
    device const float* qrow = yB + (uint64_t)i * DK;
    device const float* krow = yB + KEYDIM + (uint64_t)i * DK;
    threadgroup float2 red[1024];
    threadgroup float rho_shared;
    threadgroup float redNorm[4];

    if (tid < 32u) {
        device const float4* k4 = (device const float4*)krow;
        device const float4* q4 = (device const float4*)qrow;
        const float4 kh = k4[tid], qh = q4[tid];
        const float rho_sum = simd_sum(kh.x * qh.x + kh.y * qh.y + kh.z * qh.z + kh.w * qh.w);
        if (tid == 0u) rho_shared = rho_sum;
    }

    float sreg[QW_GDN_F32_KC];
    if (kChunks == 8u) {
        const uint k0 = kch * QW_GDN_F32_KC;
        float kvp = 0.0f, up = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < QW_GDN_F32_KC; ++j) {
            const uint k = k0 + j;
            const float s = S[k * 128u + c] * eg;
            sreg[j] = s;
            kvp = fma(s, krow[k], kvp);
            up  = fma(s, qrow[k], up);
        }
        red[tid] = float2(kvp, up);
    } else {
        for (uint tile = kch; tile < QW_GDN_F32_CHUNKS; tile += kChunks) {
            const uint tk0 = tile * QW_GDN_F32_KC;
            float kvp = 0.0f, up = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < QW_GDN_F32_KC; ++j) {
                const uint k = tk0 + j;
                const float s = S[k * 128u + c] * eg;
                kvp = fma(s, krow[k], kvp);
                up  = fma(s, qrow[k], up);
            }
            red[tile * 128u + c] = float2(kvp, up);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 kv_u = float2(0.0f, 0.0f);
    for (uint q = 0u; q < QW_GDN_F32_CHUNKS; q++) kv_u += red[q * 128u + c];
    const float delta = (yB[2u * KEYDIM + (uint64_t)h * DK + c] - kv_u.x) * beta;
    const float o = kv_u.y + rho_shared * delta;
    if (kch == 0u) {
        const float sq = simd_sum(o * o);
        if ((tid & 31u) == 0u) redNorm[tid >> 5u] = sq;
    }

    if (kChunks == 8u) {
        const uint k0 = kch * QW_GDN_F32_KC;
        #pragma unroll
        for (uint j = 0u; j < QW_GDN_F32_KC; ++j) S[(k0 + j) * 128u + c] = sreg[j] + krow[k0 + j] * delta;
    } else {
        for (uint tile = kch; tile < QW_GDN_F32_CHUNKS; tile += kChunks) {
            const uint tk0 = tile * QW_GDN_F32_KC;
            #pragma unroll
            for (uint j = 0u; j < QW_GDN_F32_KC; ++j) {
                const uint k = tk0 + j;
                S[k * 128u + c] = (S[k * 128u + c] * eg) + krow[k] * delta;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kch == 0u) {
        const uint idx = h * DK + c;
        const float rms = rsqrt((redNorm[0] + redNorm[1] + redNorm[2] + redNorm[3]) * (1.0f / float(DK)) + QW_RMS_EPS);
        const float zv = z[(uint64_t)b * zStride + idx];
        const float sig = 1.0f / (1.0f + exp(-zv));
        out[(uint64_t)b * VALDIM + idx] = qwg_fwht32_lane_f32(o * rms * nw[c] * (QW_GDN_NORM_SIGMOID ? sig : (zv * sig)), c & 31u);
    }
}
