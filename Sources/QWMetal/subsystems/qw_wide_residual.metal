// qw_wide_residual.metal — 3-stream Wide Residual, clamped ReLU2, and Shortcut Latent MoE routing kernels.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "qw_dequant_fp.metalh"
using namespace metal;

struct WRReadParams {
    uint T, D, S, outFlags;
    float eps;
};

struct WRDualReadParams {
    uint T, D, S, flagsA, flagsB;
    float epsA, epsB;
};

struct WRWriteParams {
    uint T, D, S, hasB;
    float maxForget;
};

struct WRWriteReadParams {
    uint T, D, S, hasB, outFlags;
    float maxForget, eps;
};

struct WRWriteDualReadParams {
    uint T, D, S, hasB, flagsA, flagsB;
    float maxForget, epsA, epsB;
};

struct WRActParams {
    uint N, outFlags;
    float clampScale;
};

struct WRRouterParams {
    uint T, E, K, inIsF32;
    float routedScale;
};

struct WRLatentCombineParams {
    uint T, D, K, inIsF32, outFlags, hasInvPerm;
    float eps;
};

struct WRMTPNormParams {
    uint T, D, outFlags, hasDelta;
    float eps;
};

METAL_FUNC float wr_rmsnorm_mix_ss(
    device const float* streamsT,
    thread const float (&readW)[8],
    uint D,
    uint S,
    uint tid,
    threadgroup float* sgPart,
    uint sg,
    uint lane
) {
    float ss = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        float acc = 0.0f;
        for (uint s = 0u; s < S; ++s) {
            acc = fma(readW[s], streamsT[(size_t)s * D + d], acc);
        }
        ss = fma(acc, acc, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sgPart[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = simd_sum((lane < 8u) ? sgPart[lane] : 0.0f);
        if (lane == 0u) sgPart[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sgPart[0];
}

METAL_FUNC float wr_reduce_sum(
    float ss,
    threadgroup float* sgPart,
    uint sg,
    uint lane
) {
    ss = simd_sum(ss);
    if (lane == 0u) sgPart[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = simd_sum((lane < 8u) ? sgPart[lane] : 0.0f);
        if (lane == 0u) sgPart[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sgPart[0];
}

METAL_FUNC void wr_emit_mix16(
    thread const float (&mix)[16],
    device const bfloat* normW,
    device half* outRotT,
    device bfloat* outRawT,
    uint D,
    uint outFlags,
    float invRms,
    uint tid,
    uint lane
) {
    for (uint k = 0u, d = tid; d < D; ++k, d += 256u) {
        const float y = mix[k] * invRms * float(normW[d]);
        if ((outFlags & 2u) != 0u) outRawT[d] = qwg_fp_bf16(y);
        if ((outFlags & 1u) != 0u) outRotT[d] = half(qwg_fwht32_lane_f32(y, lane));
    }
}

METAL_FUNC void wr_rmsnorm_emit(
    device const float* streamsT,
    thread const float (&readW)[8],
    device const bfloat* normW,
    device half* outRotT,
    device bfloat* outRawT,
    uint D,
    uint S,
    uint outFlags,
    float invRms,
    uint tid,
    uint lane
) {
    for (uint d = tid; d < D; d += 256u) {
        float acc = 0.0f;
        for (uint s = 0u; s < S; ++s) {
            acc = fma(readW[s], streamsT[(size_t)s * D + d], acc);
        }
        const float y = acc * invRms * float(normW[d]);
        if ((outFlags & 2u) != 0u) outRawT[d] = qwg_fp_bf16(y);
        if ((outFlags & 1u) != 0u) outRotT[d] = half(qwg_fwht32_lane_f32(y, lane));
    }
}

METAL_FUNC void wr_read_emit_single(
    device const float* sT,
    thread const float (&rw)[8],
    device const bfloat* normW,
    device half* outRotT,
    device bfloat* outRawT,
    uint D,
    uint S,
    uint outFlags,
    float eps,
    threadgroup float* sgPart,
    uint tid,
    uint sg,
    uint lane
) {
    if (D <= 4096u) {
        float mix[16];
        float ss = 0.0f;
        for (uint k = 0u, d = tid; d < D; ++k, d += 256u) {
            float acc = 0.0f;
            for (uint s = 0u; s < S; ++s) acc = fma(rw[s], sT[(size_t)s * D + d], acc);
            mix[k] = acc;
            ss = fma(acc, acc, ss);
        }
        const float invRms = rsqrt(wr_reduce_sum(ss, sgPart, sg, lane) / float(D) + eps);
        wr_emit_mix16(mix, normW, outRotT, outRawT, D, outFlags, invRms, tid, lane);
        return;
    }
    const float ss = wr_rmsnorm_mix_ss(sT, rw, D, S, tid, sgPart, sg, lane);
    const float invRms = rsqrt(ss / float(D) + eps);
    wr_rmsnorm_emit(sT, rw, normW, outRotT, outRawT, D, S, outFlags, invRms, tid, lane);
}

METAL_FUNC float2 wr_dual_reduce_inv(
    float ssA, float ssB, uint D, float epsA, float epsB,
    threadgroup float* sgPart, uint sg, uint lane
) {
    ssA = simd_sum(ssA);
    ssB = simd_sum(ssB);
    if (lane == 0u) { sgPart[sg] = ssA; sgPart[8u + sg] = ssB; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float vA = simd_sum((lane < 8u) ? sgPart[lane] : 0.0f);
        const float vB = simd_sum((lane < 8u) ? sgPart[8u + lane] : 0.0f);
        if (lane == 0u) {
            sgPart[0] = rsqrt(vA / float(D) + epsA);
            sgPart[1] = rsqrt(vB / float(D) + epsB);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return float2(sgPart[0], sgPart[1]);
}

METAL_FUNC void wr_dual_emit_fallback(
    device const float* sT,
    thread const float (&rwA)[8], thread const float (&rwB)[8],
    device const bfloat* normWA, device const bfloat* normWB,
    device half* outRotA, device bfloat* outRawA,
    device half* outRotB, device bfloat* outRawB,
    uint D, uint S, uint flagsA, uint flagsB,
    float2 inv, uint tid, uint lane
) {
    for (uint d = tid; d < D; d += 256u) {
        float accA = 0.0f, accB = 0.0f;
        for (uint s = 0u; s < S; ++s) {
            const float sv = sT[(size_t)s * D + d];
            accA = fma(rwA[s], sv, accA);
            accB = fma(rwB[s], sv, accB);
        }
        const float yA = accA * inv.x * float(normWA[d]);
        const float yB = accB * inv.y * float(normWB[d]);
        if ((flagsA & 2u) != 0u) outRawA[d] = qwg_fp_bf16(yA);
        if ((flagsA & 1u) != 0u) outRotA[d] = half(qwg_fwht32_lane_f32(yA, lane));
        if ((flagsB & 2u) != 0u) outRawB[d] = qwg_fp_bf16(yB);
        if ((flagsB & 1u) != 0u) outRotB[d] = half(qwg_fwht32_lane_f32(yB, lane));
    }
}

kernel void qwg_wr_enter_f32(
    device const char* x        [[buffer(0)]],
    device float*      streams  [[buffer(1)]],
    constant uint&     T        [[buffer(2)]],
    constant uint&     D        [[buffer(3)]],
    constant uint&     S        [[buffer(4)]],
    constant uint&     inIsF32  [[buffer(5)]],
    uint2              tg       [[threadgroup_position_in_grid]],
    uint               tid      [[thread_index_in_threadgroup]]
) {
    const uint t = tg.y;
    const uint d = tg.x * 256u + tid;
    if (t >= T || d >= D) return;
    const size_t inIdx = (size_t)t * D + d;
    const float v = (inIsF32 != 0u)
        ? ((device const float*)x)[inIdx]
        : float(((device const bfloat*)x)[inIdx]);
    device float* dst = streams + (size_t)t * (S * D) + d;
    for (uint s = 0u; s < S; ++s) {
        dst[(size_t)s * D] = v;
    }
}

kernel void qwg_wr_read_rmsnorm(
    device const float*  streams    [[buffer(0)]],
    device const float*  readLogits [[buffer(1)]],
    device const bfloat* normW      [[buffer(2)]],
    device half*         outRot     [[buffer(3)]],
    device bfloat*       outRaw     [[buffer(4)]],
    constant WRReadParams& p        [[buffer(5)]],
    uint                 t          [[threadgroup_position_in_grid]],
    uint                 tid        [[thread_index_in_threadgroup]],
    uint                 sg         [[simdgroup_index_in_threadgroup]],
    uint                 lane       [[thread_index_in_simdgroup]]
) {
    if (t >= p.T || p.S > 8u) return;
    threadgroup float sgPart[8];
    float rw[8];
    for (uint s = 0u; s < p.S; ++s) rw[s] = 1.0f / (1.0f + exp(-readLogits[s]));

    device const float* sT = streams + (size_t)t * (p.S * p.D);
    const size_t outOff = (size_t)t * p.D;
    wr_read_emit_single(
        sT, rw, normW, outRot + outOff, outRaw + outOff,
        p.D, p.S, p.outFlags, p.eps, sgPart, tid, sg, lane
    );
}

kernel void qwg_wr_dual_read_rmsnorm(
    device const float*      streams     [[buffer(0)]],
    device const float*      readLogitsA [[buffer(1)]],
    device const bfloat*     normWA      [[buffer(2)]],
    device const float*      readLogitsB [[buffer(3)]],
    device const bfloat*     normWB      [[buffer(4)]],
    device half*             outRotA     [[buffer(5)]],
    device bfloat*           outRawA     [[buffer(6)]],
    device half*             outRotB     [[buffer(7)]],
    device bfloat*           outRawB     [[buffer(8)]],
    constant WRDualReadParams& p         [[buffer(9)]],
    uint                     t           [[threadgroup_position_in_grid]],
    uint                     tid         [[thread_index_in_threadgroup]],
    uint                     sg          [[simdgroup_index_in_threadgroup]],
    uint                     lane        [[thread_index_in_simdgroup]]
) {
    if (t >= p.T || p.S > 8u) return;
    threadgroup float sgPart[16];
    float rwA[8], rwB[8];
    for (uint s = 0u; s < p.S; ++s) {
        rwA[s] = 1.0f / (1.0f + exp(-readLogitsA[s]));
        rwB[s] = 1.0f / (1.0f + exp(-readLogitsB[s]));
    }
    device const float* sT = streams + (size_t)t * (p.S * p.D);
    const size_t outOff = (size_t)t * p.D;
    float ssA = 0.0f, ssB = 0.0f;
    if (p.D <= 4096u) {
        float mixA[16], mixB[16];
        for (uint k = 0u, d = tid; d < p.D; ++k, d += 256u) {
            float accA = 0.0f, accB = 0.0f;
            for (uint s = 0u; s < p.S; ++s) {
                const float sv = sT[(size_t)s * p.D + d];
                accA = fma(rwA[s], sv, accA);
                accB = fma(rwB[s], sv, accB);
            }
            mixA[k] = accA; mixB[k] = accB;
            ssA = fma(accA, accA, ssA); ssB = fma(accB, accB, ssB);
        }
        const float2 inv = wr_dual_reduce_inv(ssA, ssB, p.D, p.epsA, p.epsB, sgPart, sg, lane);
        wr_emit_mix16(mixA, normWA, outRotA + outOff, outRawA + outOff, p.D, p.flagsA, inv.x, tid, lane);
        wr_emit_mix16(mixB, normWB, outRotB + outOff, outRawB + outOff, p.D, p.flagsB, inv.y, tid, lane);
        return;
    }
    for (uint d = tid; d < p.D; d += 256u) {
        float accA = 0.0f, accB = 0.0f;
        for (uint s = 0u; s < p.S; ++s) {
            const float sv = sT[(size_t)s * p.D + d];
            accA = fma(rwA[s], sv, accA);
            accB = fma(rwB[s], sv, accB);
        }
        ssA = fma(accA, accA, ssA); ssB = fma(accB, accB, ssB);
    }
    const float2 inv = wr_dual_reduce_inv(ssA, ssB, p.D, p.epsA, p.epsB, sgPart, sg, lane);
    wr_dual_emit_fallback(
        sT, rwA, rwB, normWA, normWB,
        outRotA + outOff, outRawA + outOff, outRotB + outOff, outRawB + outOff,
        p.D, p.S, p.flagsA, p.flagsB, inv, tid, lane
    );
}

kernel void qwg_wr_write_streams(
    device float*        streams     [[buffer(0)]],
    device const bfloat* updA        [[buffer(1)]],
    device const bfloat* updB        [[buffer(2)]],
    device const float*  writeLogits [[buffer(3)]],
    device const float*  retLogits   [[buffer(4)]],
    constant WRWriteParams& p        [[buffer(5)]],
    uint2                tg          [[threadgroup_position_in_grid]],
    uint                 tid         [[thread_index_in_threadgroup]]
) {
    const uint t = tg.y;
    const uint d = tg.x * 256u + tid;
    if (t >= p.T || d >= p.D || p.S > 8u) return;
    const size_t uIdx = (size_t)t * p.D + d;
    float u = float(updA[uIdx]);
    if (p.hasB != 0u) u += float(updB[uIdx]);

    device float* dst = streams + (size_t)t * (p.S * p.D) + d;
    for (uint s = 0u; s < p.S; ++s) {
        const float decay = 1.0f - p.maxForget / (1.0f + exp(retLogits[s]));
        const float wScale = 2.0f / (1.0f + exp(-writeLogits[s]));
        dst[(size_t)s * p.D] = fma(u, wScale, dst[(size_t)s * p.D] * decay);
    }
}

kernel void qwg_wr_write_read_rmsnorm(
    device float*            streams     [[buffer(0)]],
    device const bfloat*     updA        [[buffer(1)]],
    device const bfloat*     updB        [[buffer(2)]],
    device const float*      writeLogits [[buffer(3)]],
    device const float*      retLogits   [[buffer(4)]],
    device const float*      readLogits  [[buffer(5)]],
    device const bfloat*     normW       [[buffer(6)]],
    device half*             outRot      [[buffer(7)]],
    device bfloat*           outRaw      [[buffer(8)]],
    constant WRWriteReadParams& p        [[buffer(9)]],
    uint                     t           [[threadgroup_position_in_grid]],
    uint                     tid         [[thread_index_in_threadgroup]],
    uint                     sg          [[simdgroup_index_in_threadgroup]],
    uint                     lane        [[thread_index_in_simdgroup]]
) {
    if (t >= p.T || p.S > 8u) return;
    threadgroup float sgPart[8];
    float decay[8], wScale[8], rw[8];
    for (uint s = 0u; s < p.S; ++s) {
        decay[s] = 1.0f - p.maxForget / (1.0f + exp(retLogits[s]));
        wScale[s] = 2.0f / (1.0f + exp(-writeLogits[s]));
        rw[s] = 1.0f / (1.0f + exp(-readLogits[s]));
    }
    device float* sT = streams + (size_t)t * (p.S * p.D);
    const size_t uOff = (size_t)t * p.D;
    if (p.D <= 4096u) {
        float mix[16];
        float ss = 0.0f;
        for (uint k = 0u, d = tid; d < p.D; ++k, d += 256u) {
            float u = float(updA[uOff + d]);
            if (p.hasB != 0u) u += float(updB[uOff + d]);
            float m = 0.0f;
            for (uint s = 0u; s < p.S; ++s) {
                const float nv = fma(u, wScale[s], sT[(size_t)s * p.D + d] * decay[s]);
                sT[(size_t)s * p.D + d] = nv;
                m = fma(rw[s], nv, m);
            }
            mix[k] = m;
            ss = fma(m, m, ss);
        }
        const float invRms = rsqrt(wr_reduce_sum(ss, sgPart, sg, lane) / float(p.D) + p.eps);
        wr_emit_mix16(mix, normW, outRot + uOff, outRaw + uOff, p.D, p.outFlags, invRms, tid, lane);
        return;
    }
    float ss = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float u = float(updA[uOff + d]);
        if (p.hasB != 0u) u += float(updB[uOff + d]);
        float mix = 0.0f;
        for (uint s = 0u; s < p.S; ++s) {
            const float nv = fma(u, wScale[s], sT[(size_t)s * p.D + d] * decay[s]);
            sT[(size_t)s * p.D + d] = nv;
            mix = fma(rw[s], nv, mix);
        }
        ss = fma(mix, mix, ss);
    }
    const float invRms = rsqrt(wr_reduce_sum(ss, sgPart, sg, lane) / float(p.D) + p.eps);
    wr_rmsnorm_emit(sT, rw, normW, outRot + uOff, outRaw + uOff, p.D, p.S, p.outFlags, invRms, tid, lane);
}

kernel void qwg_wr_write_dual_read_rmsnorm(
    device float*        streams      [[buffer(0)]],
    device const bfloat* updA         [[buffer(1)]],
    device const bfloat* updB         [[buffer(2)]],
    device const float*  writeLogits  [[buffer(3)]],
    device const float*  retLogits    [[buffer(4)]],
    device const float*  readLogitsA  [[buffer(5)]],
    device const bfloat* normWA       [[buffer(6)]],
    device const float*  readLogitsB  [[buffer(7)]],
    device const bfloat* normWB       [[buffer(8)]],
    device half*         outRotA      [[buffer(9)]],
    device bfloat*       outRawA      [[buffer(10)]],
    device half*         outRotB      [[buffer(11)]],
    device bfloat*       outRawB      [[buffer(12)]],
    constant WRWriteDualReadParams& p [[buffer(13)]],
    uint                 t            [[threadgroup_position_in_grid]],
    uint                 tid          [[thread_index_in_threadgroup]],
    uint                 sg           [[simdgroup_index_in_threadgroup]],
    uint                 lane         [[thread_index_in_simdgroup]]
) {
    if (t >= p.T || p.S > 8u) return;
    threadgroup float sgPart[16];
    float decay[8], wScale[8], rwA[8], rwB[8];
    for (uint s = 0u; s < p.S; ++s) {
        decay[s] = 1.0f - p.maxForget / (1.0f + exp(retLogits[s]));
        wScale[s] = 2.0f / (1.0f + exp(-writeLogits[s]));
        rwA[s] = 1.0f / (1.0f + exp(-readLogitsA[s]));
        rwB[s] = 1.0f / (1.0f + exp(-readLogitsB[s]));
    }
    device float* sT = streams + (size_t)t * (p.S * p.D);
    const size_t uOff = (size_t)t * p.D;
    float ssA = 0.0f, ssB = 0.0f;
    if (p.D <= 4096u) {
        float mixA[16], mixB[16];
        for (uint k = 0u, d = tid; d < p.D; ++k, d += 256u) {
            float u = float(updA[uOff + d]);
            if (p.hasB != 0u) u += float(updB[uOff + d]);
            float accA = 0.0f, accB = 0.0f;
            for (uint s = 0u; s < p.S; ++s) {
                const float nv = fma(u, wScale[s], sT[(size_t)s * p.D + d] * decay[s]);
                sT[(size_t)s * p.D + d] = nv;
                accA = fma(rwA[s], nv, accA);
                accB = fma(rwB[s], nv, accB);
            }
            mixA[k] = accA; mixB[k] = accB;
            ssA = fma(accA, accA, ssA); ssB = fma(accB, accB, ssB);
        }
        const float2 inv = wr_dual_reduce_inv(ssA, ssB, p.D, p.epsA, p.epsB, sgPart, sg, lane);
        wr_emit_mix16(mixA, normWA, outRotA + uOff, outRawA + uOff, p.D, p.flagsA, inv.x, tid, lane);
        wr_emit_mix16(mixB, normWB, outRotB + uOff, outRawB + uOff, p.D, p.flagsB, inv.y, tid, lane);
        return;
    }
    for (uint d = tid; d < p.D; d += 256u) {
        float u = float(updA[uOff + d]);
        if (p.hasB != 0u) u += float(updB[uOff + d]);
        float accA = 0.0f, accB = 0.0f;
        for (uint s = 0u; s < p.S; ++s) {
            const float nv = fma(u, wScale[s], sT[(size_t)s * p.D + d] * decay[s]);
            sT[(size_t)s * p.D + d] = nv;
            accA = fma(rwA[s], nv, accA);
            accB = fma(rwB[s], nv, accB);
        }
        ssA = fma(accA, accA, ssA); ssB = fma(accB, accB, ssB);
    }
    const float2 inv = wr_dual_reduce_inv(ssA, ssB, p.D, p.epsA, p.epsB, sgPart, sg, lane);
    wr_dual_emit_fallback(
        sT, rwA, rwB, normWA, normWB,
        outRotA + uOff, outRawA + uOff, outRotB + uOff, outRawB + uOff,
        p.D, p.S, p.flagsA, p.flagsB, inv, tid, lane
    );
}

kernel void qwg_wr_exit_rmsnorm(
    device const float*  streams    [[buffer(0)]],
    device const float*  readLogits [[buffer(1)]],
    device const bfloat* normW      [[buffer(2)]],
    device half*         outRot     [[buffer(3)]],
    device bfloat*       outRaw     [[buffer(4)]],
    constant WRReadParams& p        [[buffer(5)]],
    uint                 t          [[threadgroup_position_in_grid]],
    uint                 tid        [[thread_index_in_threadgroup]],
    uint                 sg         [[simdgroup_index_in_threadgroup]],
    uint                 lane       [[thread_index_in_simdgroup]]
) {
    if (t >= p.T || p.S > 8u) return;
    threadgroup float sgPart[8];
    float rw[8];
    for (uint s = 0u; s < p.S; ++s) rw[s] = 1.0f / (1.0f + exp(-readLogits[s]));
    device const float* sT = streams + (size_t)t * (p.S * p.D);
    const size_t outOff = (size_t)t * p.D;
    wr_read_emit_single(
        sT, rw, normW, outRot + outOff, outRaw + outOff,
        p.D, p.S, p.outFlags, p.eps, sgPart, tid, sg, lane
    );
}

kernel void qwg_clamped_relu2_fwht32(
    device const bfloat* x       [[buffer(0)]],
    device half*         outRot  [[buffer(1)]],
    device bfloat*       outRaw  [[buffer(2)]],
    constant WRActParams& p      [[buffer(3)]],
    uint2                tg      [[threadgroup_position_in_grid]],
    uint                 tid     [[thread_index_in_threadgroup]],
    uint                 lane    [[thread_index_in_simdgroup]]
) {
    const uint d = tg.x * 256u + tid;
    if (d >= p.N) return;
    const size_t idx = (size_t)tg.y * p.N + d;
    const float v = float(x[idx]);
    float y = 0.0f;
    if (v > 0.0f) {
        const float invScale = 1.0f / p.clampScale;
        const float c = p.clampScale * precise::tanh(min(v * invScale, 15.0f));
        y = c * c;
    }
    if ((p.outFlags & 2u) != 0u) outRaw[idx] = qwg_fp_bf16(y);
    if ((p.outFlags & 1u) != 0u) outRot[idx] = half(qwg_fwht32_lane_f32(y, lane));
}

kernel void qwg_moe_route_sigmoid_bias(
    device const char*    logits      [[buffer(0)]],
    device const float*   bias        [[buffer(1)]],
    device uint32_t*      topkIds     [[buffer(2)]],
    device float*         topkWeights [[buffer(3)]],
    constant WRRouterParams& p        [[buffer(4)]],
    uint                  t           [[threadgroup_position_in_grid]],
    uint                  tid         [[thread_index_in_threadgroup]],
    uint                  sg          [[simdgroup_index_in_threadgroup]],
    uint                  lane        [[thread_index_in_simdgroup]]
) {
    if (t >= p.T || p.E > 1024u) return;
    threadgroup float tgScore[8];
    threadgroup float tgTrueScore[8];
    threadgroup uint  tgIdx[8];

    const size_t base = (size_t)t * p.E;
    float s[4], key[4];
    uint id[4];
    uint cnt = 0u;
    for (uint e = tid; e < p.E && cnt < 4u; e += 256u) {
        const float lg = (p.inIsF32 != 0u)
            ? ((device const float*)logits)[base + e]
            : float(((device const bfloat*)logits)[base + e]);
        const float sc = 1.0f / (1.0f + exp(-lg));
        s[cnt] = sc;
        key[cnt] = sc + bias[e];
        id[cnt] = e;
        cnt += 1u;
    }

    float pickedScores[16];
    const uint kLim = min(p.K, 16u);
    for (uint k = 0u; k < kLim; ++k) {
        float bestKey = -1e30f;
        float bestSc = 0.0f;
        uint bestId = 0xFFFFFFFFu;
        for (uint i = 0u; i < cnt; ++i) {
            if (key[i] > bestKey || (key[i] == bestKey && id[i] < bestId)) {
                bestKey = key[i];
                bestSc = s[i];
                bestId = id[i];
            }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ok = simd_shuffle_xor(bestKey, off);
            const float os = simd_shuffle_xor(bestSc, off);
            const uint oid = simd_shuffle_xor(bestId, off);
            if (ok > bestKey || (ok == bestKey && oid < bestId)) {
                bestKey = ok; bestSc = os; bestId = oid;
            }
        }
        if (lane == 0u) {
            tgScore[sg] = bestKey;
            tgTrueScore[sg] = bestSc;
            tgIdx[sg] = bestId;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gk = (lane < 8u) ? tgScore[lane] : -1e30f;
            float gs = (lane < 8u) ? tgTrueScore[lane] : 0.0f;
            uint gid = (lane < 8u) ? tgIdx[lane] : 0xFFFFFFFFu;
            for (ushort off = 4; off > 0; off >>= 1) {
                const float ok = simd_shuffle_xor(gk, off);
                const float os = simd_shuffle_xor(gs, off);
                const uint oid = simd_shuffle_xor(gid, off);
                if (ok > gk || (ok == gk && oid < gid)) {
                    gk = ok; gs = os; gid = oid;
                }
            }
            if (lane == 0u) {
                tgIdx[0] = gid;
                tgTrueScore[0] = gs;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint chosen = tgIdx[0];
        if (tid == 0u) {
            topkIds[(size_t)t * p.K + k] = chosen;
            pickedScores[k] = tgTrueScore[0];
        }
        for (uint i = 0u; i < cnt; ++i) {
            if (id[i] == chosen) key[i] = -1e30f;
        }
        // All groups must consume the winner before group zero reuses tgIdx[0].
        if (k + 1u < kLim) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float sumSc = 0.0f;
        for (uint k = 0u; k < kLim; ++k) sumSc += pickedScores[k];
        const float norm = (sumSc > 0.0f) ? (p.routedScale / sumSc) : 0.0f;
        for (uint k = 0u; k < kLim; ++k) topkWeights[(size_t)t * p.K + k] = pickedScores[k] * norm;
    }
}

kernel void qwg_moe_latent_combine_norm_fwht32(
    device const char*            routedOut   [[buffer(0)]],
    device const float*           topkWeights [[buffer(1)]],
    device const bfloat*          normW       [[buffer(2)]],
    device half*                  outRot      [[buffer(3)]],
    device bfloat*                outRaw      [[buffer(4)]],
    constant WRLatentCombineParams& p         [[buffer(5)]],
    device const int32_t*         invPerm     [[buffer(6)]],
    uint                          t           [[threadgroup_position_in_grid]],
    uint                          tid         [[thread_index_in_threadgroup]],
    uint                          sg          [[simdgroup_index_in_threadgroup]],
    uint                          lane        [[thread_index_in_simdgroup]]
) {
    if (t >= p.T) return;
    threadgroup float sgPart[8];
    const size_t tPairBase = (size_t)t * p.K;
    float ss = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float sum = 0.0f;
        for (uint k = 0u; k < p.K; ++k) {
            const float w = topkWeights[tPairBase + k];
            const size_t slot = (p.hasInvPerm != 0u) ? size_t(invPerm[tPairBase + k]) : (tPairBase + k);
            const size_t rIdx = slot * p.D + d;
            const float v = (p.inIsF32 != 0u)
                ? ((device const float*)routedOut)[rIdx]
                : float(((device const bfloat*)routedOut)[rIdx]);
            sum = fma(w, v, sum);
        }
        ss = fma(sum, sum, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sgPart[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = simd_sum((lane < 8u) ? sgPart[lane] : 0.0f);
        if (lane == 0u) sgPart[0] = rsqrt(v / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invRms = sgPart[0];
    const size_t outOff = (size_t)t * p.D;
    for (uint d = tid; d < p.D; d += 256u) {
        float sum = 0.0f;
        for (uint k = 0u; k < p.K; ++k) {
            const float w = topkWeights[tPairBase + k];
            const size_t slot = (p.hasInvPerm != 0u) ? size_t(invPerm[tPairBase + k]) : (tPairBase + k);
            const size_t rIdx = slot * p.D + d;
            const float v = (p.inIsF32 != 0u)
                ? ((device const float*)routedOut)[rIdx]
                : float(((device const bfloat*)routedOut)[rIdx]);
            sum = fma(w, v, sum);
        }
        const float y = sum * invRms * float(normW[d]);
        if ((p.outFlags & 2u) != 0u) outRaw[outOff + d] = qwg_fp_bf16(y);
        if ((p.outFlags & 1u) != 0u) outRot[outOff + d] = half(qwg_fwht32_lane_f32(y, lane));
    }
}

kernel void qwg_wr_mtp_fuse_norm_fwht32(
    device const bfloat* eIn    [[buffer(0)]],
    device const bfloat* hIn    [[buffer(1)]],
    device const bfloat* normEW [[buffer(2)]],
    device const bfloat* normHW [[buffer(3)]],
    device half*         outRot [[buffer(4)]],
    device bfloat*       outRaw [[buffer(5)]],
    constant WRMTPNormParams& p [[buffer(6)]],
    uint                 t      [[threadgroup_position_in_grid]],
    uint                 tid    [[thread_index_in_threadgroup]],
    uint                 sg     [[simdgroup_index_in_threadgroup]],
    uint                 lane   [[thread_index_in_simdgroup]]
) {
    if (t >= p.T) return;
    threadgroup float sgPart[16];
    const size_t inOff = (size_t)t * p.D;
    float ssE = 0.0f, ssH = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        const float ev = float(eIn[inOff + d]);
        const float hv = float(hIn[inOff + d]);
        ssE = fma(ev, ev, ssE);
        ssH = fma(hv, hv, ssH);
    }
    ssE = simd_sum(ssE);
    ssH = simd_sum(ssH);
    if (lane == 0u) {
        sgPart[sg] = ssE;
        sgPart[8u + sg] = ssH;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float vE = simd_sum((lane < 8u) ? sgPart[lane] : 0.0f);
        const float vH = simd_sum((lane < 8u) ? sgPart[8u + lane] : 0.0f);
        if (lane == 0u) {
            sgPart[0] = rsqrt(vE / float(p.D) + p.eps);
            sgPart[1] = rsqrt(vH / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invE = sgPart[0], invH = sgPart[1];
    const size_t outOff = (size_t)t * (2u * p.D);
    for (uint d = tid; d < p.D; d += 256u) {
        const float yE = float(eIn[inOff + d]) * invE * float(normEW[d]);
        const float yH = float(hIn[inOff + d]) * invH * float(normHW[d]);
        if ((p.outFlags & 2u) != 0u) {
            outRaw[outOff + d] = qwg_fp_bf16(yE);
            outRaw[outOff + p.D + d] = qwg_fp_bf16(yH);
        }
        if ((p.outFlags & 1u) != 0u) {
            outRot[outOff + d] = half(qwg_fwht32_lane_f32(yE, lane));
            outRot[outOff + p.D + d] = half(qwg_fwht32_lane_f32(yH, lane));
        }
    }
}

kernel void qwg_wr_rmsnorm_add_fwht32(
    device bfloat*       residual [[buffer(0)]],
    device const bfloat* delta    [[buffer(1)]],
    device const bfloat* normW    [[buffer(2)]],
    device half*         outRot   [[buffer(3)]],
    device bfloat*       outRaw   [[buffer(4)]],
    constant WRMTPNormParams& p   [[buffer(5)]],
    uint                 t        [[threadgroup_position_in_grid]],
    uint                 tid      [[thread_index_in_threadgroup]],
    uint                 sg       [[simdgroup_index_in_threadgroup]],
    uint                 lane     [[thread_index_in_simdgroup]]
) {
    if (t >= p.T) return;
    threadgroup float sgPart[8];
    const size_t off = (size_t)t * p.D;
    float ss = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        float x = float(residual[off + d]);
        if (p.hasDelta != 0u) {
            x += float(delta[off + d]);
            residual[off + d] = qwg_fp_bf16(x);
        }
        ss = fma(x, x, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sgPart[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = simd_sum((lane < 8u) ? sgPart[lane] : 0.0f);
        if (lane == 0u) sgPart[0] = rsqrt(v / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invRms = sgPart[0];
    for (uint d = tid; d < p.D; d += 256u) {
        const float y = float(residual[off + d]) * invRms * float(normW[d]);
        if ((p.outFlags & 2u) != 0u) outRaw[off + d] = qwg_fp_bf16(y);
        if ((p.outFlags & 1u) != 0u) outRot[off + d] = half(qwg_fwht32_lane_f32(y, lane));
    }
}

kernel void qwg_embed_bf16_row(
    device const bfloat* embedTable [[buffer(0)]],
    device const int*    tokIdBuf   [[buffer(1)]],
    device bfloat*       outBF16    [[buffer(2)]],
    constant uint&       D          [[buffer(3)]],
    uint                 tg         [[threadgroup_position_in_grid]],
    uint                 tid        [[thread_index_in_threadgroup]]
) {
    const int tidTok = tokIdBuf[0];
    const uint d = tg * 256u + tid;
    if (d < D && tidTok >= 0) {
        outBF16[d] = embedTable[(size_t)uint(tidTok) * D + d];
    }
}
