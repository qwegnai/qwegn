// ── C06 QWNorm — RMSNorm family (spec specs/06-qwnorm.md) ──────────────────
#include <metal_stdlib>
#include <metal_simdgroup>
#include "qw_geometry_constants.metalh" // runtime-specialized geometry
#include "qw_dequant.metalh"            // fwht32_inplace register butterfly
#include "qw_vec_pack.metalh"           // address-free uint4 <-> QWH8 register pack/unpack
using namespace metal;

// Wide threadgroup-staged residual tile capacity: 5120/8 = 640 uint4s.
#define QW_RES2_U4_PER_LANE 20u
#define QW_RES2_U4_TOTAL (QW_RES2_U4_PER_LANE * 32u)

typedef QWH8 H8;
static inline H8 asH8(uint4 w) { return qwg_u4_to_h8(w); }

// PLUS-ONE law (official Qwen3_5RMSNorm): gamma is stored raw (w≈0);
// every TEXT norm multiplies by (1+w) in f32 and rotates into H_32 in f32
// before a single f16 rounding at store time.
// All variants: fp32 sumsq accumulation (never f16 — overflow law), one row
// per 32-thread simdgroup, uint4 (=8×f16) vector loads, butterfly reduce.
// eps = QWModelGeometry.rmsEps (1e-6) passed in by the launcher.
//   y = fwht32(x · rsqrt(mean(x²) + eps) · (1 + gamma))

// variant 1: standalone rmsnorm. buffers: 0 x | 1 gamma | 2 y | 3 hidden u32
kernel void qwg_rmsnorm(device const uint4* x            [[buffer(0)]],
                        device const uint4* gamma        [[buffer(1)]],
                        device uint4* y                  [[buffer(2)]],
                        constant uint& hiddenU4          [[buffer(3)]],   // hidden/8
                        constant float& eps              [[buffer(4)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint ti [[thread_index_in_threadgroup]]) {
    device const uint4* xr = x + (size_t)tg * hiddenU4;
    device uint4* yr = y + (size_t)tg * hiddenU4;
    float acc = 0.0f;
    for (uint u = ti; u < hiddenU4; u += 32) {
        H8 hv = asH8(xr[u]);
        for (int i = 0; i < 8; i++) { float v = float(hv.v[i]); acc += v * v; }
    }
    float total = simd_sum(acc);
    float rstd = rsqrt(total / float(hiddenU4 * 8) + eps);
    for (uint u = ti; u < hiddenU4; u += 32) {
        H8 hv = asH8(xr[u]), gv = asH8(gamma[u]), ov;
        float f[8];
        for (int i = 0; i < 8; i++) f[i] = float(hv.v[i]) * rstd * (float(gv.v[i]) + 1.0f);
        fwht32_f32_to_h8(f, ov.v, ti);
        yr[u] = qwg_h8_to_u4(ov);
    }
}

// variant 1b: standalone rmsnorm when input x is ALREADY in rotated (H_32) basis
// (used by MTP preFcNormHidden consuming trunk finalNorm / previous draft postNorm).
// Un-rotates x in registers via fwht32_inplace (since H_32^-1 = H_32), applies
kernel void qwg_rmsnorm_from_rot(device const uint4* x            [[buffer(0)]],
                                 device const uint4* gamma        [[buffer(1)]],
                                 device uint4* y                  [[buffer(2)]],
                                 constant uint& hiddenU4          [[buffer(3)]],
                                 constant float& eps              [[buffer(4)]],
                                 uint tg [[threadgroup_position_in_grid]],
                                 uint ti [[thread_index_in_threadgroup]]) {
    device const uint4* xr = x + (size_t)tg * hiddenU4;
    float acc = 0.0f;
    for (uint u = ti; u < hiddenU4; u += 32) {
        H8 hv = asH8(xr[u]);
        fwht32_inplace(hv.v, ti);
        for (int i = 0; i < 8; i++) { float v = float(hv.v[i]); acc += v * v; }
    }
    float total = simd_sum(acc);
    float rstd = rsqrt(total / float(hiddenU4 * 8) + eps);
    device uint4* yr = y + (size_t)tg * hiddenU4;
    for (uint u = ti; u < hiddenU4; u += 32) {
        H8 hv = asH8(xr[u]), gv = asH8(gamma[u]), ov;
        fwht32_inplace(hv.v, ti);
        float f[8];
        for (int i = 0; i < 8; i++) f[i] = float(hv.v[i]) * rstd * (float(gv.v[i]) + 1.0f);
        fwht32_f32_to_h8(f, ov.v, ti);
        yr[u] = qwg_h8_to_u4(ov);
    }
}

METAL_FUNC void qwg_norm_emit_moe_bridge(thread const half (&hv)[8],
                                         device float* rotRow,
                                         device float* plainRow,
                                         uint u,
                                         uint laneId,
                                         bool skipRot32) {
    float f[8];
    for (int i = 0; i < 8; i++) {
        f[i] = float(hv[i]);
        if (!skipRot32) rotRow[u * 8u + i] = f[i];
    }
    if (QW_FWHT_ROTATED) {
        half hi[8], lo[8];
        fwht32_f32_to_split_h8(f, hi, lo, laneId);
        for (int i = 0; i < 8; i++) plainRow[u * 8u + i] = float(hi[i]) + float(lo[i]);
    } else {
        for (int i = 0; i < 8; i++) plainRow[u * 8u + i] = f[i];
    }
}

template <bool EMIT_MOE>
static inline void qwg_rmsnorm_residual_impl(device const uint4* x,
                                             device const uint4* gamma,
                                             device uint4* y,
                                             uint hiddenU4Packed,
                                             float eps,
                                             device uint4* residual,
                                             device float* xRot32,
                                             device float* xPlain32,
                                             uint tg,
                                             uint ti) {
    const bool skipRot32 = EMIT_MOE && ((hiddenU4Packed & 0x80000000u) != 0u);
    const uint hiddenU4 = hiddenU4Packed & 0x7FFFFFFFu;
    const size_t realH = (size_t)hiddenU4 * 8u;
    device const uint4* xr = x + (size_t)tg * hiddenU4;
    device uint4* rr = residual + (size_t)tg * hiddenU4;
    device uint4* yr = y + (size_t)tg * hiddenU4;
    device float* rotRow = EMIT_MOE ? (xRot32 + (size_t)tg * realH) : nullptr;
    device float* plainRow = EMIT_MOE ? (xPlain32 + (size_t)tg * realH) : nullptr;

    float acc = 0.0f;
    for (uint u = ti; u < hiddenU4; u += 32) {
        uint4 xv = xr[u], rv0 = rr[u];
        H8 av = asH8(xv), bv = asH8(rv0), sv;
        for (int i = 0; i < 8; i++) { sv.v[i] = half(float(av.v[i]) + float(bv.v[i])); float t = float(sv.v[i]); acc += t * t; }
        rr[u] = qwg_h8_to_u4(sv);
    }
    float total = simd_sum(acc);
    float rstd = rsqrt(total / float(hiddenU4 * 8) + eps);
    for (uint u = ti; u < hiddenU4; u += 32) {
        H8 bv = asH8(rr[u]), gv = asH8(gamma[u]), ov;
        float f[8];
        for (int i = 0; i < 8; i++) f[i] = float(bv.v[i]) * rstd * (float(gv.v[i]) + 1.0f);
        fwht32_f32_to_h8(f, ov.v, ti);
        yr[u] = qwg_h8_to_u4(ov);
        if (EMIT_MOE) qwg_norm_emit_moe_bridge(ov.v, rotRow, plainRow, u, ti, skipRot32);
    }
}

template <bool EMIT_MOE>
static inline void qwg_rmsnorm_residual_wide_impl(device const uint4* x,
                                                  device const uint4* gamma,
                                                  device uint4* y,
                                                  uint hiddenU4Packed,
                                                  float eps,
                                                  device uint4* residual,
                                                  device float* xRot32,
                                                  device float* xPlain32,
                                                  uint tg,
                                                  uint ti,
                                                  threadgroup uint4* sx,
                                                  threadgroup float* rs) {
    const bool skipRot32 = EMIT_MOE && ((hiddenU4Packed & 0x80000000u) != 0u);
    const uint hiddenU4 = hiddenU4Packed & 0x7FFFFFFFu;
    const size_t realH = (size_t)hiddenU4 * 8u;
    const size_t rowBase = (size_t)tg * hiddenU4;
    x += rowBase;
    residual += rowBase;
    y += rowBase;
    const uint u = ti;
    const uint4 gw = gamma[u];
    H8 av = asH8(x[u]), bv = asH8(residual[u]), sv;
    for (int i = 0; i < 8; i++) sv.v[i] = half(float(av.v[i]) + float(bv.v[i]));
    const uint4 sw = qwg_h8_to_u4(sv);
    residual[u] = sw;
    sx[u] = sw;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti < 32u) {
        float acc = 0.0f;
        #pragma unroll
        for (uint k = 0; k < QW_RES2_U4_PER_LANE; k++) {
            uint v = ti + 32u * k;
            if (v >= hiddenU4) break;
            H8 hv = asH8(sx[v]);
            for (int i = 0; i < 8; i++) { float t = float(hv.v[i]); acc += t * t; }
        }
        float total = simd_sum(acc);
        if (ti == 0u) rs[0] = rsqrt(total / float(hiddenU4 * 8) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rstd = rs[0];
    H8 gv = asH8(gw), ov;
    float f[8];
    for (int i = 0; i < 8; i++) f[i] = float(sv.v[i]) * rstd * (float(gv.v[i]) + 1.0f);
    fwht32_f32_to_h8(f, ov.v, ti);
    y[u] = qwg_h8_to_u4(ov);
    if (EMIT_MOE) {
        qwg_norm_emit_moe_bridge(ov.v, xRot32 + (size_t)tg * realH, xPlain32 + (size_t)tg * realH,
                                 u, ti & 31u, skipRot32);
    }
}

// variant 2 (default shipping): fused residual. residual += x; y = fwht32(rmsnorm(residual)·γ)
kernel void qwg_rmsnorm_residual(device const uint4* x       [[buffer(0)]],
                                 device const uint4* gamma   [[buffer(1)]],
                                 device uint4* y             [[buffer(2)]],
                                 constant uint& hiddenU4     [[buffer(3)]],
                                 constant float& eps         [[buffer(4)]],
                                 device uint4* residual      [[buffer(5)]],
                                 uint tg [[threadgroup_position_in_grid]],
                                 uint ti [[thread_index_in_threadgroup]]) {
    qwg_rmsnorm_residual_impl<false>(x, gamma, y, hiddenU4, eps, residual, nullptr, nullptr, tg, ti);
}

// variant 2m: variant 2 with fused f32 MoE bridge outputs (xRot32, xPlain32).
kernel void qwg_rmsnorm_residual_moe(device const uint4* x       [[buffer(0)]],
                                     device const uint4* gamma   [[buffer(1)]],
                                     device uint4* y             [[buffer(2)]],
                                     constant uint& hiddenU4     [[buffer(3)]],
                                     constant float& eps         [[buffer(4)]],
                                     device uint4* residual      [[buffer(5)]],
                                     device float* xRot32        [[buffer(6)]],
                                     device float* xPlain32      [[buffer(7)]],
                                     uint tg [[threadgroup_position_in_grid]],
                                     uint ti [[thread_index_in_threadgroup]]) {
    qwg_rmsnorm_residual_impl<true>(x, gamma, y, hiddenU4, eps, residual, xRot32, xPlain32, tg, ti);
}

// variant 2w: variant 2 with one threadgroup per row and one thread per uint4 (decode/verify).
kernel void qwg_rmsnorm_residual_wide(device const uint4* x       [[buffer(0)]],
                                      device const uint4* gamma   [[buffer(1)]],
                                      device uint4* y             [[buffer(2)]],
                                      constant uint& hiddenU4     [[buffer(3)]],
                                      constant float& eps         [[buffer(4)]],
                                      device uint4* residual      [[buffer(5)]],
                                      uint tg [[threadgroup_position_in_grid]],
                                      uint ti [[thread_index_in_threadgroup]]) {
    threadgroup uint4 sx[QW_RES2_U4_TOTAL];
    threadgroup float rs[1];
    qwg_rmsnorm_residual_wide_impl<false>(x, gamma, y, hiddenU4, eps, residual, nullptr, nullptr, tg, ti, sx, rs);
}

// variant 2wm: wide residual norm + fused f32 MoE bridge outputs (0-ULP parity with separate bridge).
kernel void qwg_rmsnorm_residual_moe_wide(device const uint4* x       [[buffer(0)]],
                                          device const uint4* gamma   [[buffer(1)]],
                                          device uint4* y             [[buffer(2)]],
                                          constant uint& hiddenU4     [[buffer(3)]],
                                          constant float& eps         [[buffer(4)]],
                                          device uint4* residual      [[buffer(5)]],
                                          device float* xRot32        [[buffer(6)]],
                                          device float* xPlain32      [[buffer(7)]],
                                          uint tg [[threadgroup_position_in_grid]],
                                          uint ti [[thread_index_in_threadgroup]]) {
    threadgroup uint4 sx[QW_RES2_U4_TOTAL];
    threadgroup float rs[1];
    qwg_rmsnorm_residual_wide_impl<true>(x, gamma, y, hiddenU4, eps, residual, xRot32, xPlain32, tg, ti, sx, rs);
}

// Batched MTP pre-FC dual RMSNorm: replaces 2*pairs single-row dispatches with 1 grid=(pairs, 2, 1) dispatch.
// tg.y == 0: qwg_rmsnorm on embeddings[tStart + p] -> out[p * 2 * hiddenU4]
// tg.y == 1: qwg_rmsnorm_from_rot on (t == 0 ? previous : hidden[t - 1]) -> out[(p * 2 + 1) * hiddenU4]
kernel void qwg_mtp_pre_fc_norm(device const uint4* embeddings [[buffer(0)]],
                                device const uint4* hidden     [[buffer(1)]],
                                device const uint4* previous   [[buffer(2)]],
                                device const uint4* gammaEmb   [[buffer(3)]],
                                device const uint4* gammaHid   [[buffer(4)]],
                                device uint4* out              [[buffer(5)]],
                                constant uint& hiddenU4        [[buffer(6)]],
                                constant float& eps            [[buffer(7)]],
                                constant uint& tStart          [[buffer(8)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint ti [[thread_index_in_threadgroup]]) {
    const uint p = tg.x;
    const uint t = tStart + p;
    if (tg.y == 0u) {
        device const uint4* xr = embeddings + (size_t)t * hiddenU4;
        float acc = 0.0f;
        for (uint u = ti; u < hiddenU4; u += 32u) {
            H8 hv = asH8(xr[u]);
            for (int i = 0; i < 8; i++) { float v = float(hv.v[i]); acc += v * v; }
        }
        float total = simd_sum(acc);
        float rstd = rsqrt(total / float(hiddenU4 * 8u) + eps);
        device uint4* yr = out + (size_t)(p * 2u) * hiddenU4;
        for (uint u = ti; u < hiddenU4; u += 32u) {
            H8 hv = asH8(xr[u]), gv = asH8(gammaEmb[u]), ov;
            float f[8];
            for (int i = 0; i < 8; i++) f[i] = float(hv.v[i]) * rstd * (float(gv.v[i]) + 1.0f);
            fwht32_f32_to_h8(f, ov.v, ti);
            yr[u] = qwg_h8_to_u4(ov);
        }
    } else {
        device const uint4* xr = (t == 0u) ? previous : (hidden + (size_t)(t - 1u) * hiddenU4);
        float acc = 0.0f;
        for (uint u = ti; u < hiddenU4; u += 32u) {
            H8 hv = asH8(xr[u]);
            fwht32_inplace(hv.v, ti);
            for (int i = 0; i < 8; i++) { float v = float(hv.v[i]); acc += v * v; }
        }
        float total = simd_sum(acc);
        float rstd = rsqrt(total / float(hiddenU4 * 8u) + eps);
        device uint4* yr = out + (size_t)(p * 2u + 1u) * hiddenU4;
        for (uint u = ti; u < hiddenU4; u += 32u) {
            H8 hv = asH8(xr[u]), gv = asH8(gammaHid[u]), ov;
            fwht32_inplace(hv.v, ti);
            float f[8];
            for (int i = 0; i < 8; i++) f[i] = float(hv.v[i]) * rstd * (float(gv.v[i]) + 1.0f);
            fwht32_f32_to_h8(f, ov.v, ti);
            yr[u] = qwg_h8_to_u4(ov);
        }
    }
}

// Elementwise FP16 bias add in FP32 accumulation (used for optional o_proj.bias).
kernel void qwg_add_bias_f16(device uint4* x           [[buffer(0)]],
                             device const uint4* bias  [[buffer(1)]],
                             constant uint& rowU4      [[buffer(2)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint ti [[thread_index_in_threadgroup]]) {
    const uint u = tg.x * 32u + ti;
    if (u >= rowU4) return;
    device uint4* xr = x + (size_t)tg.y * rowU4;
    H8 xv = asH8(xr[u]), bv = asH8(bias[u]), ov;
    for (int i = 0; i < 8; i++) ov.v[i] = half(float(xv.v[i]) + float(bv.v[i]));
    xr[u] = qwg_h8_to_u4(ov);
}

// Arbitrary-width LayerNorm in FP32 accumulation (no %256 requirement, unrotated).
kernel void qwg_layernorm_f16(device const half*  x       [[buffer(0)]],
                              device const half*  gamma   [[buffer(1)]],
                              device const half*  beta    [[buffer(2)]],
                              device half*        out     [[buffer(3)]],
                              constant uint&      hidden  [[buffer(4)]],
                              constant float&     eps     [[buffer(5)]],
                              constant uint&      hasBias [[buffer(6)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint ti [[thread_index_in_threadgroup]]) {
    device const half* xr = x + (size_t)tg * hidden;
    device half* yr = out + (size_t)tg * hidden;
    float sum = 0.0f;
    for (uint i = ti; i < hidden; i += 32u) { sum += float(xr[i]); }
    float mean = simd_sum(sum) / float(hidden);

    float varAcc = 0.0f;
    for (uint i = ti; i < hidden; i += 32u) {
        float d = float(xr[i]) - mean;
        varAcc += d * d;
    }
    float rstd = rsqrt(simd_sum(varAcc) / float(hidden) + eps);
    for (uint i = ti; i < hidden; i += 32u) {
        float val = (float(xr[i]) - mean) * rstd * float(gamma[i]);
        if (hasBias != 0u) { val += float(beta[i]); }
        yr[i] = half(val);
    }
}

// Sandwich post-norm + residual add: residual += rmsnorm(branch, gamma) in FP32.
kernel void qwg_post_rmsnorm_residual_add_f16(device half*        residual   [[buffer(0)]],
                                              device const half*  branch     [[buffer(1)]],
                                              device const half*  gamma      [[buffer(2)]],
                                              constant uint&      hidden     [[buffer(3)]],
                                              constant float&     eps        [[buffer(4)]],
                                              constant float&     unitOffset [[buffer(5)]],
                                              uint tg [[threadgroup_position_in_grid]],
                                              uint ti [[thread_index_in_threadgroup]]) {
    device half* rr = residual + (size_t)tg * hidden;
    device const half* br = branch + (size_t)tg * hidden;
    float acc = 0.0f;
    for (uint i = ti; i < hidden; i += 32u) {
        float v = float(br[i]);
        acc += v * v;
    }
    float rstd = rsqrt(simd_sum(acc) / float(hidden) + eps);
    for (uint i = ti; i < hidden; i += 32u) {
        float normed = float(br[i]) * rstd * (float(gamma[i]) + unitOffset);
        rr[i] = half(float(rr[i]) + normed);
    }
}

// Weightless FP32-accumulated RMSNorm (`out = x * rsqrt(mean(x^2) + eps)`), 0 B spill.
static inline float qwg_tg_sum_256(float acc, uint ti, threadgroup float* sReduce) {
    const uint sg = ti >> 5u;
    const uint lane = ti & 31u;
    const float sgSum = simd_sum(acc);
    if (lane == 0u) sReduce[sg] = sgSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = (sg == 0u) ? simd_sum(lane < 8u ? sReduce[lane] : 0.0f) : 0.0f;
    if (ti == 0u) sReduce[0] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sReduce[0];
}

kernel void qwg_rmsnorm_unit_f16(device const half* x      [[buffer(0)]],
                                 device half*       out    [[buffer(1)]],
                                 constant uint&     hidden [[buffer(2)]],
                                 constant float&    eps    [[buffer(3)]],
                                 uint tg [[threadgroup_position_in_grid]],
                                 uint ti [[thread_index_in_threadgroup]]) {
    threadgroup float sReduce[8];
    device const half* xr = x + (size_t)tg * hidden;
    device half* yr = out + (size_t)tg * hidden;
    if ((hidden & 7u) == 0u && ((size_t(xr) & 15u) == 0u) && ((size_t(yr) & 15u) == 0u)) {
        const uint hiddenU4 = hidden >> 3u;
        device const uint4* xr4 = (device const uint4*)xr;
        device uint4* yr4 = (device uint4*)yr;
        float acc = 0.0f;
        for (uint u = ti; u < hiddenU4; u += 256u) {
            const H8 hv = asH8(xr4[u]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) { float v = float(hv.v[i]); acc += v * v; }
        }
        const float rstd = rsqrt(qwg_tg_sum_256(acc, ti, sReduce) / float(hidden) + eps);
        for (uint u = ti; u < hiddenU4; u += 256u) {
            const H8 hv = asH8(xr4[u]);
            H8 ov;
            #pragma unroll
            for (int i = 0; i < 8; ++i) ov.v[i] = half(float(hv.v[i]) * rstd);
            yr4[u] = qwg_h8_to_u4(ov);
        }
        return;
    }
    float acc = 0.0f;
    for (uint i = ti; i < hidden; i += 256u) { float v = float(xr[i]); acc += v * v; }
    const float rstd = rsqrt(qwg_tg_sum_256(acc, ti, sReduce) / float(hidden) + eps);
    for (uint i = ti; i < hidden; i += 256u) yr[i] = half(float(xr[i]) * rstd);
}

// Fused plain sandwich post-RMSNorm + residual add + optional next pre-RMSNorm (+ FWHT-32).
// flags: bit0=hasNextNorm, bit1=applyFwht32, bit2=postUnitOffset, bit3=preUnitOffset.
kernel void qwg_post_rmsnorm_sandwich_residual_f16(device half*       residual     [[buffer(0)]],
                                                   device const half* branch       [[buffer(1)]],
                                                   device const half* postGamma    [[buffer(2)]],
                                                   device const half* nextPreGamma [[buffer(3)]],
                                                   device half*       nextOut      [[buffer(4)]],
                                                   constant uint&     hidden       [[buffer(5)]],
                                                   constant float&    postEps      [[buffer(6)]],
                                                   constant float&    preEps       [[buffer(7)]],
                                                   constant uint&     flags        [[buffer(8)]],
                                                   uint tg [[threadgroup_position_in_grid]],
                                                   uint ti [[thread_index_in_threadgroup]]) {
    threadgroup float sReduce1[8];
    threadgroup float sReduce2[8];
    const uint lane = ti & 31u;
    const bool hasNext = (flags & 1u) != 0u;
    const bool doFwht = (flags & 2u) != 0u;
    const float postOff = ((flags & 4u) != 0u) ? 1.0f : 0.0f;
    const float preOff = ((flags & 8u) != 0u) ? 1.0f : 0.0f;
    device half* rr = residual + (size_t)tg * hidden;
    device const half* br = branch + (size_t)tg * hidden;
    device half* yr = nextOut + (size_t)tg * hidden;
    if ((hidden & 7u) == 0u && (!doFwht || (hidden & 31u) == 0u)
        && ((size_t(rr) & 15u) == 0u) && ((size_t(br) & 15u) == 0u)
        && ((size_t(postGamma) & 15u) == 0u) && ((size_t(nextPreGamma) & 15u) == 0u)
        && ((size_t(yr) & 15u) == 0u)) {
        const uint hiddenU4 = hidden >> 3u;
        device uint4* rr4 = (device uint4*)rr;
        device const uint4* br4 = (device const uint4*)br;
        device const uint4* pg4 = (device const uint4*)postGamma;
        device const uint4* ng4 = (device const uint4*)nextPreGamma;
        device uint4* yr4 = (device uint4*)yr;
        float acc1 = 0.0f;
        for (uint u = ti; u < hiddenU4; u += 256u) {
            const H8 bv = asH8(br4[u]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) { float v = float(bv.v[i]); acc1 += v * v; }
        }
        const float rstdPost = rsqrt(qwg_tg_sum_256(acc1, ti, sReduce1) / float(hidden) + postEps);
        float acc2 = 0.0f;
        for (uint u = ti; u < hiddenU4; u += 256u) {
            const H8 bv = asH8(br4[u]);
            const H8 rv = asH8(rr4[u]);
            const H8 gv = asH8(pg4[u]);
            H8 ov;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float normed = float(bv.v[i]) * rstdPost * (float(gv.v[i]) + postOff);
                const half rNew = half(float(rv.v[i]) + normed);
                ov.v[i] = rNew;
                const float rf = float(rNew);
                acc2 += rf * rf;
            }
            rr4[u] = qwg_h8_to_u4(ov);
        }
        if (!hasNext) return;
        const float rstdPre = rsqrt(qwg_tg_sum_256(acc2, ti, sReduce2) / float(hidden) + preEps);
        for (uint u = ti; u < hiddenU4; u += 256u) {
            const H8 rv = asH8(rr4[u]);
            const H8 gv = asH8(ng4[u]);
            float f[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) f[i] = float(rv.v[i]) * rstdPre * (float(gv.v[i]) + preOff);
            H8 ov;
            if (doFwht) { fwht32_f32_to_h8(f, ov.v, lane); }
            else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) ov.v[i] = half(f[i]);
            }
            yr4[u] = qwg_h8_to_u4(ov);
        }
        return;
    }
    float acc1 = 0.0f;
    for (uint i = ti; i < hidden; i += 256u) { float v = float(br[i]); acc1 += v * v; }
    const float rstdPost = rsqrt(qwg_tg_sum_256(acc1, ti, sReduce1) / float(hidden) + postEps);
    float acc2 = 0.0f;
    for (uint i = ti; i < hidden; i += 256u) {
        const float normed = float(br[i]) * rstdPost * (float(postGamma[i]) + postOff);
        const half rNew = half(float(rr[i]) + normed);
        rr[i] = rNew;
        const float rf = float(rNew);
        acc2 += rf * rf;
    }
    if (!hasNext) return;
    const float rstdPre = rsqrt(qwg_tg_sum_256(acc2, ti, sReduce2) / float(hidden) + preEps);
    for (uint i = ti; i < hidden; i += 256u) {
        yr[i] = half(float(rr[i]) * rstdPre * (float(nextPreGamma[i]) + preOff));
    }
}

// Arbitrary-width unrotated RMSNorm in FP32 accumulation (vectorized uint4 fast path when hidden % 8 == 0).
kernel void qwg_rmsnorm_f16(device const half*  x          [[buffer(0)]],
                            device const half*  gamma      [[buffer(1)]],
                            device half*        out        [[buffer(2)]],
                            constant uint&      hidden     [[buffer(3)]],
                            constant float&     eps        [[buffer(4)]],
                            constant float&     unitOffset [[buffer(5)]],
                            uint tg [[threadgroup_position_in_grid]],
                            uint ti [[thread_index_in_threadgroup]]) {
    device const half* xr = x + (size_t)tg * hidden;
    device half* yr = out + (size_t)tg * hidden;
    if ((hidden & 7u) == 0u && ((size_t(xr) & 15u) == 0u) && ((size_t(yr) & 15u) == 0u) && ((size_t(gamma) & 15u) == 0u)) {
        const uint hiddenU4 = hidden >> 3u;
        device const uint4* xr4 = (device const uint4*)xr;
        device const uint4* gr4 = (device const uint4*)gamma;
        device uint4* yr4 = (device uint4*)yr;
        float acc = 0.0f;
        for (uint u = ti; u < hiddenU4; u += 32u) {
            const H8 hv = asH8(xr4[u]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) { float v = float(hv.v[i]); acc += v * v; }
        }
        const float rstd = rsqrt(simd_sum(acc) / float(hidden) + eps);
        for (uint u = ti; u < hiddenU4; u += 32u) {
            const H8 hv = asH8(xr4[u]);
            const H8 gv = asH8(gr4[u]);
            H8 ov;
            #pragma unroll
            for (int i = 0; i < 8; ++i) ov.v[i] = half(float(hv.v[i]) * rstd * (float(gv.v[i]) + unitOffset));
            yr4[u] = qwg_h8_to_u4(ov);
        }
        return;
    }
    float acc = 0.0f;
    for (uint i = ti; i < hidden; i += 32u) {
        float v = float(xr[i]);
        acc += v * v;
    }
    float rstd = rsqrt(simd_sum(acc) / float(hidden) + eps);
    for (uint i = ti; i < hidden; i += 32u) {
        yr[i] = half(float(xr[i]) * rstd * (float(gamma[i]) + unitOffset));
    }
}

// 2-pass 0-spill standalone RMSNorm consuming FP32 residual stream (avoids FP16 >65504 overflow).
kernel void qwg_rmsnorm_f32_in(device const float* x       [[buffer(0)]],
                               device const uint4* gamma   [[buffer(1)]],
                               device uint4* y             [[buffer(2)]],
                               constant uint& hiddenU4     [[buffer(3)]],
                               constant float& eps         [[buffer(4)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint ti [[thread_index_in_threadgroup]]) {
    const size_t rowF4 = (size_t)tg * (size_t(hiddenU4) * 2u);
    device const float4* xr4 = (device const float4*)x + rowF4;
    device uint4* yr = y + (size_t)tg * hiddenU4;
    float acc = 0.0f;
    for (uint u = ti; u < hiddenU4; u += 32u) {
        const float4 v0 = xr4[u * 2u];
        const float4 v1 = xr4[u * 2u + 1u];
        acc += dot(v0, v0) + dot(v1, v1);
    }
    const float rstd = rsqrt(simd_sum(acc) / float(hiddenU4 * 8u) + eps);
    for (uint u = ti; u < hiddenU4; u += 32u) {
        const float4 v0 = xr4[u * 2u];
        const float4 v1 = xr4[u * 2u + 1u];
        const H8 gv = asH8(gamma[u]);
        H8 ov;
        float f[8];
        f[0] = v0.x * rstd * (float(gv.v[0]) + 1.0f);
        f[1] = v0.y * rstd * (float(gv.v[1]) + 1.0f);
        f[2] = v0.z * rstd * (float(gv.v[2]) + 1.0f);
        f[3] = v0.w * rstd * (float(gv.v[3]) + 1.0f);
        f[4] = v1.x * rstd * (float(gv.v[4]) + 1.0f);
        f[5] = v1.y * rstd * (float(gv.v[5]) + 1.0f);
        f[6] = v1.z * rstd * (float(gv.v[6]) + 1.0f);
        f[7] = v1.w * rstd * (float(gv.v[7]) + 1.0f);
        fwht32_f32_to_h8(f, ov.v, ti);
        yr[u] = qwg_h8_to_u4(ov);
    }
}

// 2-pass 0-spill FP32 residual += x (F32 or bit29 F16) + RMSNorm + optional MoE bridge (bit30/31).
kernel void qwg_rmsnorm_residual_f32(device const char* x          [[buffer(0)]],
                                     device const uint4* gamma     [[buffer(1)]],
                                     device uint4* y               [[buffer(2)]],
                                     constant uint& hiddenU4Packed [[buffer(3)]],
                                     constant float& eps           [[buffer(4)]],
                                     device float* residual        [[buffer(5)]],
                                     device float* xRot32          [[buffer(6)]],
                                     device float* xPlain32        [[buffer(7)]],
                                     uint tg [[threadgroup_position_in_grid]],
                                     uint ti [[thread_index_in_threadgroup]]) {
    const bool xIsF16 = (hiddenU4Packed & 0x20000000u) != 0u;
    const bool emitMoE = (hiddenU4Packed & 0x40000000u) != 0u;
    const bool skipRot32 = emitMoE && ((hiddenU4Packed & 0x80000000u) != 0u);
    const uint hiddenU4 = hiddenU4Packed & 0x1FFFFFFFu;
    const size_t realH = (size_t)hiddenU4 * 8u;
    const size_t rowF4 = (size_t)tg * (size_t(hiddenU4) * 2u);
    device float4* rr4 = (device float4*)residual + rowF4;
    device uint4* yr = y + (size_t)tg * hiddenU4;
    device float* rotRow = emitMoE ? (xRot32 + (size_t)tg * realH) : nullptr;
    device float* plainRow = emitMoE ? (xPlain32 + (size_t)tg * realH) : nullptr;

    float acc = 0.0f;
    if (xIsF16) {
        device const uint4* xr16 = (device const uint4*)x + (size_t)tg * hiddenU4;
        for (uint u = ti; u < hiddenU4; u += 32u) {
            const H8 av = asH8(xr16[u]);
            const float4 s0 = rr4[u * 2u] + float4(float(av.v[0]), float(av.v[1]), float(av.v[2]), float(av.v[3]));
            const float4 s1 = rr4[u * 2u + 1u] + float4(float(av.v[4]), float(av.v[5]), float(av.v[6]), float(av.v[7]));
            rr4[u * 2u] = s0;
            rr4[u * 2u + 1u] = s1;
            acc += dot(s0, s0) + dot(s1, s1);
        }
    } else {
        device const float4* xr4 = (device const float4*)x + rowF4;
        for (uint u = ti; u < hiddenU4; u += 32u) {
            const float4 s0 = rr4[u * 2u] + xr4[u * 2u];
            const float4 s1 = rr4[u * 2u + 1u] + xr4[u * 2u + 1u];
            rr4[u * 2u] = s0;
            rr4[u * 2u + 1u] = s1;
            acc += dot(s0, s0) + dot(s1, s1);
        }
    }
    const float rstd = rsqrt(simd_sum(acc) / float(hiddenU4 * 8u) + eps);
    for (uint u = ti; u < hiddenU4; u += 32u) {
        const float4 s0 = rr4[u * 2u];
        const float4 s1 = rr4[u * 2u + 1u];
        const H8 gv = asH8(gamma[u]);
        H8 ov;
        float f[8];
        f[0] = s0.x * rstd * (float(gv.v[0]) + 1.0f);
        f[1] = s0.y * rstd * (float(gv.v[1]) + 1.0f);
        f[2] = s0.z * rstd * (float(gv.v[2]) + 1.0f);
        f[3] = s0.w * rstd * (float(gv.v[3]) + 1.0f);
        f[4] = s1.x * rstd * (float(gv.v[4]) + 1.0f);
        f[5] = s1.y * rstd * (float(gv.v[5]) + 1.0f);
        f[6] = s1.z * rstd * (float(gv.v[6]) + 1.0f);
        f[7] = s1.w * rstd * (float(gv.v[7]) + 1.0f);
        fwht32_f32_to_h8(f, ov.v, ti);
        yr[u] = qwg_h8_to_u4(ov);
        if (emitMoE) {
            qwg_norm_emit_moe_bridge(ov.v, rotRow, plainRow, u, ti, skipRot32);
        }
    }
}

// Elementwise FP32 residual add: residual[i] += branch[i].
kernel void qwg_add_residual_f32(device float* residual     [[buffer(0)]],
                                 device const float* branch [[buffer(1)]],
                                 constant uint& count       [[buffer(2)]],
                                 uint tg [[threadgroup_position_in_grid]],
                                 uint ti [[thread_index_in_threadgroup]]) {
    const uint i0 = (tg * 256u + ti) * 4u;
    if (i0 >= count) return;
    if (i0 + 4u <= count && ((size_t(residual) & 15u) == 0u) && ((size_t(branch) & 15u) == 0u)) {
        *(device float4*)(residual + i0) += *(device const float4*)(branch + i0);
    } else {
        for (uint j = 0u; j < 4u && i0 + j < count; ++j) {
            residual[i0 + j] += branch[i0 + j];
        }
    }
}

// Elementwise FP16 residual add in FP32 accumulation: residual[i] = half(residual[i] + branch[i]).
kernel void qwg_add_residual_f16(device half* residual     [[buffer(0)]],
                                 device const half* branch [[buffer(1)]],
                                 constant uint& count      [[buffer(2)]],
                                 uint tg [[threadgroup_position_in_grid]],
                                 uint ti [[thread_index_in_threadgroup]]) {
    const uint i0 = (tg * 256u + ti) * 8u;
    if (i0 >= count) return;
    if (i0 + 8u <= count && ((size_t(residual) & 15u) == 0u) && ((size_t(branch) & 15u) == 0u)) {
        const uint u = i0 >> 3u;
        const H8 rv = asH8(((device const uint4*)residual)[u]);
        const H8 bv = asH8(((device const uint4*)branch)[u]);
        H8 ov;
        #pragma unroll
        for (int j = 0; j < 8; ++j) ov.v[j] = half(float(rv.v[j]) + float(bv.v[j]));
        ((device uint4*)residual)[u] = qwg_h8_to_u4(ov);
    } else {
        for (uint j = 0u; j < 8u && i0 + j < count; ++j) {
            residual[i0 + j] = half(float(residual[i0 + j]) + float(branch[i0 + j]));
        }
    }
}

// Fused FP32 residual (+ optional branch F32/F16) + RMSNorm (+ optional FWHT-32) for decision backbones.
// flags: bit0=branchIsF16, bit1=addBranch, bit2=applyFwht32. Requires hidden % 32 == 0 for applyFwht32, else % 8 == 0.
kernel void qwg_decision_rmsnorm_residual_f32(device const char*  branch     [[buffer(0)]],
                                              device const uint4* gamma      [[buffer(1)]],
                                              device uint4*       out        [[buffer(2)]],
                                              device float*       residual   [[buffer(3)]],
                                              constant uint&      hiddenU4   [[buffer(4)]],
                                              constant float&     eps        [[buffer(5)]],
                                              constant float&     unitOffset [[buffer(6)]],
                                              constant uint&      flags      [[buffer(7)]],
                                              uint tg [[threadgroup_position_in_grid]],
                                              uint ti [[thread_index_in_threadgroup]]) {
    const bool branchIsF16 = (flags & 1u) != 0u;
    const bool addBranch = (flags & 2u) != 0u;
    const bool applyFwht32 = (flags & 4u) != 0u;
    const size_t rowF4 = (size_t)tg * (size_t(hiddenU4) * 2u);
    device float4* rr4 = (device float4*)residual + rowF4;
    device uint4* yr = out + (size_t)tg * hiddenU4;

    float acc = 0.0f;
    if (addBranch) {
        if (branchIsF16) {
            device const uint4* br16 = (device const uint4*)branch + (size_t)tg * hiddenU4;
            for (uint u = ti; u < hiddenU4; u += 32u) {
                const H8 bv = asH8(br16[u]);
                const float4 s0 = rr4[u * 2u] + float4(float(bv.v[0]), float(bv.v[1]), float(bv.v[2]), float(bv.v[3]));
                const float4 s1 = rr4[u * 2u + 1u] + float4(float(bv.v[4]), float(bv.v[5]), float(bv.v[6]), float(bv.v[7]));
                rr4[u * 2u] = s0;
                rr4[u * 2u + 1u] = s1;
                acc += dot(s0, s0) + dot(s1, s1);
            }
        } else {
            device const float4* br4 = (device const float4*)branch + rowF4;
            for (uint u = ti; u < hiddenU4; u += 32u) {
                const float4 s0 = rr4[u * 2u] + br4[u * 2u];
                const float4 s1 = rr4[u * 2u + 1u] + br4[u * 2u + 1u];
                rr4[u * 2u] = s0;
                rr4[u * 2u + 1u] = s1;
                acc += dot(s0, s0) + dot(s1, s1);
            }
        }
    } else {
        for (uint u = ti; u < hiddenU4; u += 32u) {
            const float4 s0 = rr4[u * 2u];
            const float4 s1 = rr4[u * 2u + 1u];
            acc += dot(s0, s0) + dot(s1, s1);
        }
    }
    const float rstd = rsqrt(simd_sum(acc) / float(hiddenU4 * 8u) + eps);
    for (uint base = 0u; base < hiddenU4; base += 32u) {
        const uint u = base + ti;
        const bool active = (u < hiddenU4);
        float f[8];
        if (active) {
            const float4 s0 = rr4[u * 2u];
            const float4 s1 = rr4[u * 2u + 1u];
            const H8 gv = asH8(gamma[u]);
            f[0] = s0.x * rstd * (float(gv.v[0]) + unitOffset);
            f[1] = s0.y * rstd * (float(gv.v[1]) + unitOffset);
            f[2] = s0.z * rstd * (float(gv.v[2]) + unitOffset);
            f[3] = s0.w * rstd * (float(gv.v[3]) + unitOffset);
            f[4] = s1.x * rstd * (float(gv.v[4]) + unitOffset);
            f[5] = s1.y * rstd * (float(gv.v[5]) + unitOffset);
            f[6] = s1.z * rstd * (float(gv.v[6]) + unitOffset);
            f[7] = s1.w * rstd * (float(gv.v[7]) + unitOffset);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) f[i] = 0.0f;
        }
        H8 ov;
        if (applyFwht32) {
            fwht32_f32_to_h8(f, ov.v, ti);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) ov.v[i] = half(f[i]);
        }
        if (active) yr[u] = qwg_h8_to_u4(ov);
    }
}



