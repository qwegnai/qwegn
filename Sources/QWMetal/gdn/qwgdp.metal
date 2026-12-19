// qwgdp.metal — Gated DeltaProduct (GDP, H_hh >= 1, d_qk != d_v) causal conv1d + register-resident recurrence + fused o_norm.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "qw_dequant_fp.metalh"
using namespace metal;

struct QWGDPConvParams {
    uint T;
    uint convC;
    uint qkvGateStride;
    uint convK;
    uint saveSnapshots;
};

struct QWGDPParams {
    uint T;
    uint nQKHeads;
    uint nVHeads;
    uint qkDim;
    uint vDim;
    uint nH;
    uint qkvDim;
    uint qkvGateStride;
    uint decayBetaStride;
    uint decayOffset;
    uint outFlags;
    uint saveSnapshots;
    float qScale;
    float rmsEps;
    float decayLowerBound;
};

kernel void qwg_gdp_conv1d_decode(
    device const bfloat* rawQKVGate [[buffer(0)]],
    device const bfloat* convW      [[buffer(1)]],
    device bfloat*       convState  [[buffer(2)]],
    device bfloat*       siluQKVOut [[buffer(3)]],
    constant QWGDPConvParams& p     [[buffer(4)]],
    device bfloat*       convSnap   [[buffer(5)]],
    uint                 tg         [[threadgroup_position_in_grid]],
    uint                 tid        [[thread_index_in_threadgroup]]
) {
    const uint c = tg * 256u + tid;
    if (c >= p.convC) return;

    const float w0 = float(convW[(size_t)c * p.convK + 0u]);
    const float w1 = float(convW[(size_t)c * p.convK + 1u]);
    const float w2 = float(convW[(size_t)c * p.convK + 2u]);
    const float w3 = float(convW[(size_t)c * p.convK + 3u]);

    float h0 = float(convState[0u * p.convC + c]);
    float h1 = float(convState[1u * p.convC + c]);
    float h2 = float(convState[2u * p.convC + c]);

    for (uint t = 0u; t < p.T; ++t) {
        const float x = float(rawQKVGate[(size_t)t * p.qkvGateStride + c]);
        const float acc = fma(w3, x, fma(w2, h2, fma(w1, h1, w0 * h0)));
        const float sig = 1.0f / (1.0f + exp(-acc));
        siluQKVOut[(size_t)t * p.convC + c] = qwg_fp_bf16(acc * sig);
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (p.saveSnapshots != 0u) {
            const size_t snapBase = (size_t)t * (3u * p.convC);
            convSnap[snapBase + 0u * p.convC + c] = qwg_fp_bf16(h0);
            convSnap[snapBase + 1u * p.convC + c] = qwg_fp_bf16(h1);
            convSnap[snapBase + 2u * p.convC + c] = qwg_fp_bf16(h2);
        }
    }

    convState[0u * p.convC + c] = qwg_fp_bf16(h0);
    convState[1u * p.convC + c] = qwg_fp_bf16(h1);
    convState[2u * p.convC + c] = qwg_fp_bf16(h2);
}

kernel void qwg_gdp_conv1d_prefill(
    device const bfloat* rawQKVGate [[buffer(0)]],
    device const bfloat* convW      [[buffer(1)]],
    device const bfloat* convState  [[buffer(2)]],
    device bfloat*       siluQKVOut [[buffer(3)]],
    constant QWGDPConvParams& p     [[buffer(4)]],
    uint2                tg         [[threadgroup_position_in_grid]],
    uint                 tid        [[thread_index_in_threadgroup]]
) {
    const uint c = tg.x * 256u + tid;
    const uint t = tg.y;
    if (c >= p.convC || t >= p.T) return;

    const float w0 = float(convW[(size_t)c * p.convK + 0u]);
    const float w1 = float(convW[(size_t)c * p.convK + 1u]);
    const float w2 = float(convW[(size_t)c * p.convK + 2u]);
    const float w3 = float(convW[(size_t)c * p.convK + 3u]);

    const float x3 = float(rawQKVGate[(size_t)t * p.qkvGateStride + c]);
    const float x2 = (t >= 1u)
        ? float(rawQKVGate[(size_t)(t - 1u) * p.qkvGateStride + c])
        : float(convState[2u * p.convC + c]);
    const float x1 = (t >= 2u)
        ? float(rawQKVGate[(size_t)(t - 2u) * p.qkvGateStride + c])
        : ((t == 1u) ? float(convState[2u * p.convC + c]) : float(convState[1u * p.convC + c]));
    const float x0 = (t >= 3u)
        ? float(rawQKVGate[(size_t)(t - 3u) * p.qkvGateStride + c])
        : float(convState[t * p.convC + c]);

    const float acc = fma(w3, x3, fma(w2, x2, fma(w1, x1, w0 * x0)));
    const float sig = 1.0f / (1.0f + exp(-acc));
    siluQKVOut[(size_t)t * p.convC + c] = qwg_fp_bf16(acc * sig);
}

kernel void qwg_gdp_conv1d_state_commit(
    device const bfloat* rawQKVGate [[buffer(0)]],
    device bfloat*       convState  [[buffer(1)]],
    constant QWGDPConvParams& p     [[buffer(2)]],
    uint                 tg         [[threadgroup_position_in_grid]],
    uint                 tid        [[thread_index_in_threadgroup]]
) {
    const uint c = tg * 256u + tid;
    if (c >= p.convC || p.T == 0u) return;

    float h0 = float(convState[0u * p.convC + c]);
    float h1 = float(convState[1u * p.convC + c]);
    float h2 = float(convState[2u * p.convC + c]);
    if (p.T >= 3u) {
        h0 = float(rawQKVGate[(size_t)(p.T - 3u) * p.qkvGateStride + c]);
        h1 = float(rawQKVGate[(size_t)(p.T - 2u) * p.qkvGateStride + c]);
        h2 = float(rawQKVGate[(size_t)(p.T - 1u) * p.qkvGateStride + c]);
    } else if (p.T == 2u) {
        h0 = h2;
        h1 = float(rawQKVGate[0u * p.qkvGateStride + c]);
        h2 = float(rawQKVGate[1u * p.qkvGateStride + c]);
    } else {
        h0 = h1;
        h1 = h2;
        h2 = float(rawQKVGate[0u * p.qkvGateStride + c]);
    }
    convState[0u * p.convC + c] = qwg_fp_bf16(h0);
    convState[1u * p.convC + c] = qwg_fp_bf16(h1);
    convState[2u * p.convC + c] = qwg_fp_bf16(h2);
}

// 1 TG (256 threads = 8 simdgroups) per head h: each sg handles 8 v-rows x 128 qk-cols (float4 per lane).
// Fuses exponential decay, H_hh Householder delta updates, L2-normalized q readout, per-head RMSNorm(o*silu(gate)), and FWHT32.
kernel void qwg_gdp_recurrent_h3_fused(
    device const bfloat* siluQKV       [[buffer(0)]],
    device const bfloat* qkvGate       [[buffer(1)]],
    device const bfloat* decayBeta     [[buffer(2)]],
    device const float*  aLog          [[buffer(3)]],
    device const float*  dtBias        [[buffer(4)]],
    device const bfloat* oNormW        [[buffer(5)]],
    device float*        state         [[buffer(6)]],
    device half*         outRot        [[buffer(7)]],
    device bfloat*       outRaw        [[buffer(8)]],
    constant QWGDPParams& p            [[buffer(9)]],
    device float*        stepStateSnap [[buffer(10)]],
    uint                 h             [[threadgroup_position_in_grid]],
    uint                 tid           [[thread_index_in_threadgroup]],
    uint                 sg            [[simdgroup_index_in_threadgroup]],
    uint                 lane          [[thread_index_in_simdgroup]]
) {
    if (h >= p.nVHeads || p.qkDim > 128u || p.vDim > 64u) return;

    threadgroup float tgO[64];
    threadgroup float tgSS[8];

    const uint cBase = lane * 4u;
    const bool colValid = (cBase < p.qkDim);
    const uint rowBase = sg * 8u;
    const uint nRows = (rowBase < p.vDim) ? min(8u, p.vDim - rowBase) : 0u;

    device float* headState = state + (size_t)h * (p.vDim * p.qkDim);
    float4 S[8];
    for (uint r = 0u; r < 8u; ++r) {
        if (r < nRows && colValid) {
            S[r] = *(device const float4*)(headState + (size_t)(rowBase + r) * p.qkDim + cBase);
        } else {
            S[r] = float4(0.0f);
        }
    }

    const float negExpA = -exp(aLog[h]);
    const float biasH = dtBias[h];
    const uint qDimTotal = p.nQKHeads * p.qkDim;
    const uint kDimTotal = p.nQKHeads * p.nH * p.qkDim;

    for (uint t = 0u; t < p.T; ++t) {
        device const bfloat* qkvT = siluQKV + (size_t)t * p.qkvDim;
        device const bfloat* dbT = decayBeta + (size_t)t * p.decayBetaStride + p.decayOffset;

        const float dtArg = float(dbT[h]) + biasH;
        const float sp = (dtArg <= 20.0f) ? log(1.0f + exp(dtArg)) : dtArg;
        float g = negExpA * sp;
        if (p.decayLowerBound > -1e20f) g = max(g, p.decayLowerBound);
        const float decayFac = exp(g);
        for (uint r = 0u; r < 8u; ++r) S[r] *= decayFac;

        for (uint u = 0u; u < p.nH; ++u) {
            device const bfloat* kPtr = qkvT + qDimTotal + ((size_t)h * p.nH + u) * p.qkDim;
            float4 kv = float4(0.0f);
            if (colValid) kv = float4(*(device const vec<bfloat, 4>*)(kPtr + cBase));
            const float kNorm = rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
            kv *= kNorm;

            const float betaLogit = float(dbT[p.nVHeads + (size_t)h * p.nH + u]);
            const float betaU = 1.0f / (1.0f + exp(-betaLogit));

            device const bfloat* vPtr = qkvT + qDimTotal + kDimTotal + ((size_t)h * p.nH + u) * p.vDim;
            for (uint r = 0u; r < nRows; ++r) {
                const float pred = simd_sum(dot(S[r], kv));
                const float vTarget = float(vPtr[rowBase + r]);
                const float delta = betaU * (vTarget - pred);
                S[r] = fma(kv, delta, S[r]);
            }
        }

        device const bfloat* qPtr = qkvT + (size_t)h * p.qkDim;
        float4 qv = float4(0.0f);
        if (colValid) qv = float4(*(device const vec<bfloat, 4>*)(qPtr + cBase));
        const float qNorm = rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * p.qScale;
        qv *= qNorm;

        for (uint r = 0u; r < nRows; ++r) {
            const float oVal = simd_sum(dot(S[r], qv));
            if (lane == 0u) tgO[rowBase + r] = oVal;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint outDim = p.nVHeads * p.vDim;
        const size_t tOutOff = (size_t)t * outDim + (size_t)h * p.vDim;
        if (tid < p.vDim) {
            const float gVal = float(qkvGate[(size_t)t * p.qkvGateStride + p.qkvDim + (size_t)h * p.vDim + tid]);
            const float gated = tgO[tid] * (gVal / (1.0f + exp(-gVal)));
            const float sgSS = simd_sum(gated * gated);
            if (lane == 0u) tgSS[sg] = sgSS;
            tgO[tid] = gated;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < p.vDim) {
            const uint activeSGs = (p.vDim + 31u) >> 5u;
            float totalSS = 0.0f;
            for (uint s = 0u; s < activeSGs; ++s) totalSS += tgSS[s];
            const float invRms = rsqrt(totalSS / float(p.vDim) + p.rmsEps);
            const float normed = tgO[tid] * invRms * float(oNormW[(size_t)h * p.vDim + tid]);
            if ((p.outFlags & 2u) != 0u) outRaw[tOutOff + tid] = qwg_fp_bf16(normed);
            if ((p.outFlags & 1u) != 0u) outRot[tOutOff + tid] = half(qwg_fwht32_lane_f32(normed, lane));
        }
        if (p.saveSnapshots != 0u) {
            device float* snapState = stepStateSnap + ((size_t)t * p.nVHeads + h) * (p.vDim * p.qkDim);
            for (uint r = 0u; r < nRows; ++r) {
                if (colValid) {
                    *(device float4*)(snapState + (size_t)(rowBase + r) * p.qkDim + cBase) = S[r];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < nRows; ++r) {
        if (colValid) {
            *(device float4*)(headState + (size_t)(rowBase + r) * p.qkDim + cBase) = S[r];
        }
    }
}

// Prefill vDim-split recurrence: 16 v-rows/TG (2 rows/sg x 8 sg), 0 TG barriers inside T loop.
kernel void qwg_gdp_recurrent_h3_prefill_vsplit(
    device const bfloat* siluQKV   [[buffer(0)]],
    device const bfloat* decayBeta [[buffer(1)]],
    device const float*  aLog      [[buffer(2)]],
    device const float*  dtBias    [[buffer(3)]],
    device float*        state     [[buffer(4)]],
    device float*        outRawF32 [[buffer(5)]],
    constant QWGDPParams& p        [[buffer(6)]],
    uint2                tg        [[threadgroup_position_in_grid]],
    uint                 sg        [[simdgroup_index_in_threadgroup]],
    uint                 lane      [[thread_index_in_simdgroup]]
) {
    const uint h = tg.x;
    if (h >= p.nVHeads || p.qkDim > 128u || p.vDim > 256u) return;

    const uint cBase = lane * 4u;
    const bool colValid = (cBase < p.qkDim);
    const uint rowBase = tg.y * 16u + sg * 2u;
    const uint nRows = (rowBase < p.vDim) ? min(2u, p.vDim - rowBase) : 0u;

    device float* headState = state + (size_t)h * (p.vDim * p.qkDim);
    float4 S[2];
    for (uint r = 0u; r < 2u; ++r) {
        if (r < nRows && colValid) {
            S[r] = *(device const float4*)(headState + (size_t)(rowBase + r) * p.qkDim + cBase);
        } else {
            S[r] = float4(0.0f);
        }
    }

    const float negExpA = -exp(aLog[h]);
    const float biasH = dtBias[h];
    const uint qDimTotal = p.nQKHeads * p.qkDim;
    const uint kDimTotal = p.nQKHeads * p.nH * p.qkDim;
    const uint outDim = p.nVHeads * p.vDim;

    for (uint t = 0u; t < p.T; ++t) {
        device const bfloat* qkvT = siluQKV + (size_t)t * p.qkvDim;
        device const bfloat* dbT = decayBeta + (size_t)t * p.decayBetaStride + p.decayOffset;

        const float dtArg = float(dbT[h]) + biasH;
        const float sp = (dtArg <= 20.0f) ? log(1.0f + exp(dtArg)) : dtArg;
        float g = negExpA * sp;
        if (p.decayLowerBound > -1e20f) g = max(g, p.decayLowerBound);
        const float decayFac = exp(g);
        S[0] *= decayFac;
        S[1] *= decayFac;

        for (uint u = 0u; u < p.nH; ++u) {
            device const bfloat* kPtr = qkvT + qDimTotal + ((size_t)h * p.nH + u) * p.qkDim;
            float4 kv = float4(0.0f);
            if (colValid) kv = float4(*(device const vec<bfloat, 4>*)(kPtr + cBase));
            const float kNorm = rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
            kv *= kNorm;

            const float betaLogit = float(dbT[p.nVHeads + (size_t)h * p.nH + u]);
            const float betaU = 1.0f / (1.0f + exp(-betaLogit));

            device const bfloat* vPtr = qkvT + qDimTotal + kDimTotal + ((size_t)h * p.nH + u) * p.vDim;
            for (uint r = 0u; r < nRows; ++r) {
                const float pred = simd_sum(dot(S[r], kv));
                const float vTarget = float(vPtr[rowBase + r]);
                const float delta = betaU * (vTarget - pred);
                S[r] = fma(kv, delta, S[r]);
            }
        }

        device const bfloat* qPtr = qkvT + (size_t)h * p.qkDim;
        float4 qv = float4(0.0f);
        if (colValid) qv = float4(*(device const vec<bfloat, 4>*)(qPtr + cBase));
        const float qNorm = rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * p.qScale;
        qv *= qNorm;

        const size_t tOutOff = (size_t)t * outDim + (size_t)h * p.vDim + rowBase;
        for (uint r = 0u; r < nRows; ++r) {
            const float oVal = simd_sum(dot(S[r], qv));
            if (lane == 0u) outRawF32[tOutOff + r] = oVal;
        }
    }

    for (uint r = 0u; r < nRows; ++r) {
        if (colValid) {
            *(device float4*)(headState + (size_t)(rowBase + r) * p.qkDim + cBase) = S[r];
        }
    }
}

kernel void qwg_gdp_gate_onorm_fwht32(
    device const float*  rawOF32 [[buffer(0)]],
    device const bfloat* qkvGate [[buffer(1)]],
    device const bfloat* oNormW  [[buffer(2)]],
    device half*         outRot  [[buffer(3)]],
    device bfloat*       outRaw  [[buffer(4)]],
    constant QWGDPParams& p      [[buffer(5)]],
    uint2                tg      [[threadgroup_position_in_grid]],
    uint                 tid     [[thread_index_in_threadgroup]],
    uint                 sg      [[simdgroup_index_in_threadgroup]],
    uint                 lane    [[thread_index_in_simdgroup]]
) {
    const uint h = tg.x;
    const uint t = tg.y;
    if (h >= p.nVHeads || t >= p.T || p.vDim > 256u) return;

    threadgroup float tgSS[8];
    const uint outDim = p.nVHeads * p.vDim;
    const size_t tOutOff = (size_t)t * outDim + (size_t)h * p.vDim;

    float gated = 0.0f;
    if (tid < p.vDim) {
        const float gVal = float(qkvGate[(size_t)t * p.qkvGateStride + p.qkvDim + (size_t)h * p.vDim + tid]);
        gated = rawOF32[tOutOff + tid] * (gVal / (1.0f + exp(-gVal)));
    }
    const float sgSS = simd_sum(gated * gated);
    if (lane == 0u) tgSS[sg] = sgSS;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint activeSGs = (p.vDim + 31u) >> 5u;
    float totalSS = 0.0f;
    for (uint s = 0u; s < activeSGs; ++s) totalSS += tgSS[s];
    const float invRms = rsqrt(totalSS / float(p.vDim) + p.rmsEps);
    const float normed = (tid < p.vDim) ? (gated * invRms * float(oNormW[(size_t)h * p.vDim + tid])) : 0.0f;
    const float rot = qwg_fwht32_lane_f32(normed, lane);

    if (tid < p.vDim) {
        if ((p.outFlags & 2u) != 0u) outRaw[tOutOff + tid] = qwg_fp_bf16(normed);
        if ((p.outFlags & 1u) != 0u) outRot[tOutOff + tid] = half(rot);
    }
}
