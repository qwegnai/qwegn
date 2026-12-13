// qwkda_gates.metal — Fused KDA low-rank (T=1, multi-row T=2..8, MMA T>=16) and full-rank gate kernels.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "include/qw_geometry_constants.metalh"
using namespace metal;

static inline float qwg_kda_decay_exp(float gVal, float decayRate, float gateLowerBound) {
    if (gateLowerBound > -1.0e30f) {
        return exp(gateLowerBound / (1.0f + exp(-(decayRate * gVal))));
    }
    const float sp = (gVal > 20.0f) ? gVal : log(1.0f + exp(gVal));
    return exp(-decayRate * sp);
}

// Single-row (and general fallback) fused low-rank KDA gates: Grid (QW_GDN_V_HEADS, T, 1) x QW_GDN_HEAD_DIM.
kernel void qwg_kda_gates(
        device const half*  fgb            [[buffer(0)]],
        device const half*  fB             [[buffer(1)]],
        device const half*  gB             [[buffer(2)]],
        device const float* aLog           [[buffer(3)]],
        device const float* dtBias         [[buffer(4)]],
        device float*       betas          [[buffer(5)]],
        device float*       glog           [[buffer(6)]],
        device half*        zOut           [[buffer(7)]],
        constant float&     gateLowerBound [[buffer(8)]],
        constant uint&      T              [[buffer(9)]],
        constant uint&      lowRank        [[buffer(10)]],
        constant uint&      fgbRowStride   [[buffer(11)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    const uint h = tg.x;
    const uint t = tg.y;
    if (h >= QW_GDN_V_HEADS || t >= T || tid >= QW_GDN_HEAD_DIM) return;

    const uint fgbStride = (fgbRowStride != 0u) ? fgbRowStride : (2u * lowRank + QW_GDN_V_HEADS);
    device const half* row = fgb + (size_t)t * fgbStride;

    threadgroup float sF[256];
    threadgroup float sG[256];
    threadgroup float sDecayRate;

    for (uint i = tid; i < lowRank; i += QW_GDN_HEAD_DIM) {
        sF[i] = float(row[i]);
        sG[i] = float(row[lowRank + i]);
    }
    if (tid == 0u) {
        const float bVal = float(row[2u * lowRank + h]);
        betas[(size_t)t * QW_GDN_V_HEADS + h] = 1.0f / (1.0f + exp(-bVal));
        sDecayRate = exp(aLog[h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = h * QW_GDN_HEAD_DIM + tid;
    device const half4* fRow4 = (device const half4*)(fB + (size_t)c * lowRank);
    device const half4* gRow4 = (device const half4*)(gB + (size_t)c * lowRank);
    threadgroup const float4* sF4 = (threadgroup const float4*)sF;
    threadgroup const float4* sG4 = (threadgroup const float4*)sG;

    float fAcc = 0.0f;
    float gAcc = 0.0f;
    const uint qCount = lowRank >> 2u;
    for (uint q = 0u; q < qCount; ++q) {
        const float4 fv = sF4[q];
        const float4 gv = sG4[q];
        const float4 fw = float4(fRow4[q]);
        const float4 gw = float4(gRow4[q]);
        fAcc = fma(fv.x, fw.x, fma(fv.y, fw.y, fma(fv.z, fw.z, fma(fv.w, fw.w, fAcc))));
        gAcc = fma(gv.x, gw.x, fma(gv.y, gw.y, fma(gv.z, gw.z, fma(gv.w, gw.w, gAcc))));
    }

    const size_t outIdx = (size_t)t * QW_GDN_Z_CH + c;
    glog[outIdx] = qwg_kda_decay_exp(fAcc + dtBias[c], sDecayRate, gateLowerBound);
    zOut[outIdx] = half(gAcc);
}

// Multi-row (<= 8 rows/TG) fused low-rank KDA gates: stages 8 KiB half sF/sG and reads fB/gB once.
// Grid: (QW_GDN_V_HEADS, (T + 7) / 8, 1) x QW_GDN_HEAD_DIM threads/TG (0-ULP vs qwg_kda_gates).
kernel void qwg_kda_gates_mr(
        device const half*  fgb            [[buffer(0)]],
        device const half*  fB             [[buffer(1)]],
        device const half*  gB             [[buffer(2)]],
        device const float* aLog           [[buffer(3)]],
        device const float* dtBias         [[buffer(4)]],
        device float*       betas          [[buffer(5)]],
        device float*       glog           [[buffer(6)]],
        device half*        zOut           [[buffer(7)]],
        constant float&     gateLowerBound [[buffer(8)]],
        constant uint&      T              [[buffer(9)]],
        constant uint&      lowRank        [[buffer(10)]],
        constant uint&      fgbRowStride   [[buffer(11)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    const uint h = tg.x;
    const uint t0 = tg.y * 8u;
    if (h >= QW_GDN_V_HEADS || t0 >= T || tid >= QW_GDN_HEAD_DIM) return;

    const uint nb = min(8u, T - t0);
    const uint fgbStride = (fgbRowStride != 0u) ? fgbRowStride : (2u * lowRank + QW_GDN_V_HEADS);
    threadgroup half sF[8u * 256u];
    threadgroup half sG[8u * 256u];

    for (uint r = 0u; r < nb; ++r) {
        device const half* row = fgb + (size_t)(t0 + r) * fgbStride;
        for (uint i = tid; i < lowRank; i += QW_GDN_HEAD_DIM) {
            sF[r * 256u + i] = row[i];
            sG[r * 256u + i] = row[lowRank + i];
        }
        if (tid == r) {
            const float bVal = float(row[2u * lowRank + h]);
            betas[(size_t)(t0 + r) * QW_GDN_V_HEADS + h] = 1.0f / (1.0f + exp(-bVal));
        }
    }
    const float decayRate = exp(aLog[h]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = h * QW_GDN_HEAD_DIM + tid;
    device const half4* fRow4 = (device const half4*)(fB + (size_t)c * lowRank);
    device const half4* gRow4 = (device const half4*)(gB + (size_t)c * lowRank);
    threadgroup const half4* sF4 = (threadgroup const half4*)sF;
    threadgroup const half4* sG4 = (threadgroup const half4*)sG;

    float fAcc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float gAcc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    const uint qCount = lowRank >> 2u;
    for (uint q = 0u; q < qCount; ++q) {
        const float4 fw = float4(fRow4[q]);
        const float4 gw = float4(gRow4[q]);
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            if (r < nb) {
                const float4 fv = float4(sF4[r * 64u + q]);
                const float4 gv = float4(sG4[r * 64u + q]);
                fAcc[r] = fma(fv.x, fw.x, fma(fv.y, fw.y, fma(fv.z, fw.z, fma(fv.w, fw.w, fAcc[r]))));
                gAcc[r] = fma(gv.x, gw.x, fma(gv.y, gw.y, fma(gv.z, gw.z, fma(gv.w, gw.w, gAcc[r]))));
            }
        }
    }

    const float biasC = dtBias[c];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        if (r < nb) {
            const size_t outIdx = (size_t)(t0 + r) * QW_GDN_Z_CH + c;
            glog[outIdx] = qwg_kda_decay_exp(fAcc[r] + biasC, decayRate, gateLowerBound);
            zOut[outIdx] = half(gAcc[r]);
        }
    }
}

// Prefill variant of qwg_kda_gates on simdgroup MMA (32 tokens x one head, sequential f/g stage <= 17 KiB).
// Grid: (QW_GDN_V_HEADS, (T + 31) / 32, 1) x 128 threads/TG.
#define KDA_MMA_TM 32u
#define KDA_MMA_AS 264u

static inline uint qw_kda_row(uint l) { return ((l >> 4) & 1u) * 4u + ((l >> 2) & 1u) * 2u + ((l >> 1) & 1u); }
static inline uint qw_kda_col(uint l) { return ((l >> 3) & 1u) * 4u + (l & 1u) * 2u; }

kernel void qwg_kda_gates_mma(
        device const half*  fgb            [[buffer(0)]],
        device const half*  fB             [[buffer(1)]],
        device const half*  gB             [[buffer(2)]],
        device const float* aLog           [[buffer(3)]],
        device const float* dtBias         [[buffer(4)]],
        device float*       betas          [[buffer(5)]],
        device float*       glog           [[buffer(6)]],
        device half*        zOut           [[buffer(7)]],
        constant float&     gateLowerBound [[buffer(8)]],
        constant uint&      T              [[buffer(9)]],
        constant uint&      lowRank        [[buffer(10)]],
        constant uint&      fgbRowStride   [[buffer(11)]],
        uint2 tg   [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]],
        uint  lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x;
    const uint tBase = tg.y * KDA_MMA_TM;
    if (h >= QW_GDN_V_HEADS || tBase >= T) return;
    const uint fgbStride = (fgbRowStride != 0u) ? fgbRowStride : (2u * lowRank + QW_GDN_V_HEADS);
    const uint aStride = lowRank + 8u;
    const uint jTiles = QW_GDN_HEAD_DIM >> 3u;

    threadgroup half shA[KDA_MMA_TM * KDA_MMA_AS];
    if (tid < KDA_MMA_TM && tBase + tid < T) {
        const float bVal = float(fgb[(size_t)(tBase + tid) * fgbStride + 2u * lowRank + h]);
        betas[(size_t)(tBase + tid) * QW_GDN_V_HEADS + h] = 1.0f / (1.0f + exp(-bVal));
    }
    const float decayRate = exp(aLog[h]);
    const uint t = tBase + sg * 8u + qw_kda_row(lane);
    const bool tValid = t < T;
    const uint total = KDA_MMA_TM * lowRank;
    for (uint m = 0u; m < 2u; ++m) {
        const uint srcOff = m * lowRank;
        for (uint i = tid; i < total; i += 128u) {
            const uint r = i / lowRank;
            const uint k = i - r * lowRank;
            shA[r * aStride + k] = (tBase + r < T) ? fgb[(size_t)(tBase + r) * fgbStride + srcOff + k] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half* a = shA + sg * 8u * aStride;
        device const half* W = (m == 0u ? fB : gB) + (size_t)h * QW_GDN_HEAD_DIM * lowRank;
        simdgroup_float8x8 acc[16];
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) acc[j] = simdgroup_float8x8(0.0f);
        for (uint kk = 0u; kk < lowRank; kk += 8u) {
            simdgroup_half8x8 af;
            simdgroup_load(af, a + kk, aStride);
            for (uint j = 0u; j < jTiles; ++j) {
                simdgroup_half8x8 bf;
                simdgroup_load(bf, W + (size_t)j * 8u * lowRank + kk, lowRank, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[j], af, bf, acc[j]);
            }
        }
        if (tValid) {
            for (uint j = 0u; j < jTiles; ++j) {
                auto e = acc[j].thread_elements();
                const uint c0 = h * QW_GDN_HEAD_DIM + j * 8u + qw_kda_col(lane);
                const size_t o = (size_t)t * QW_GDN_Z_CH + c0;
                #pragma unroll
                for (uint q = 0u; q < 2u; ++q) {
                    const float v = e[q];
                    if (m == 0u) {
                        glog[o + q] = qwg_kda_decay_exp(v + dtBias[c0 + q], decayRate, gateLowerBound);
                    } else {
                        zOut[o + q] = half(v);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Full-rank KDA gate transformation (`no_kda_lora = true`) with optional raw F16 b_proj dot product.
// Grid: (QW_GDN_V_HEADS, T, 1) x QW_GDN_HEAD_DIM threads/TG.
kernel void qwg_kda_gates_direct(
        device const half*  fgb            [[buffer(0)]],
        device const half*  ln1            [[buffer(1)]],
        device const half*  bProjF16       [[buffer(2)]],
        device const float* aLog           [[buffer(3)]],
        device const float* dtBias         [[buffer(4)]],
        device float*       betas          [[buffer(5)]],
        device float*       glog           [[buffer(6)]],
        device half*        zOut           [[buffer(7)]],
        constant float&     gateLowerBound [[buffer(8)]],
        constant uint&      T              [[buffer(9)]],
        constant uint&      hasRawBProj    [[buffer(10)]],
        constant uint&      fgbRowStride   [[buffer(11)]],
        uint2 tg  [[threadgroup_position_in_grid]],
        uint  tid [[thread_index_in_threadgroup]]) {
    const uint h = tg.x;
    const uint t = tg.y;
    if (h >= QW_GDN_V_HEADS || t >= T || tid >= QW_GDN_HEAD_DIM) return;

    const uint defaultStride = (hasRawBProj != 0u) ? (2u * QW_GDN_Z_CH) : (2u * QW_GDN_Z_CH + QW_GDN_V_HEADS);
    const uint fgbStride = (fgbRowStride != 0u) ? fgbRowStride : defaultStride;
    device const half* fgbRow = fgb + (size_t)t * fgbStride;

    threadgroup float sgSum[8];
    if (hasRawBProj != 0u) {
        device const half* xRow = ln1 + (size_t)t * QW_HIDDEN;
        device const half* bRow = bProjF16 + (size_t)h * QW_HIDDEN;
        float bPart = 0.0f;
        if ((QW_HIDDEN & 3u) == 0u) {
            const uint h4 = QW_HIDDEN >> 2u;
            device const half4* x4 = (device const half4*)xRow;
            device const half4* b4 = (device const half4*)bRow;
            for (uint k4 = tid; k4 < h4; k4 += QW_GDN_HEAD_DIM) {
                const float4 xv = float4(x4[k4]);
                const float4 bv = float4(b4[k4]);
                bPart = fma(xv.x, bv.x, fma(xv.y, bv.y, fma(xv.z, bv.z, fma(xv.w, bv.w, bPart))));
            }
        } else {
            for (uint k = tid; k < QW_HIDDEN; k += QW_GDN_HEAD_DIM) {
                bPart = fma(float(xRow[k]), float(bRow[k]), bPart);
            }
        }
        bPart = simd_sum(bPart);
        if ((tid & 31u) == 0u) sgSum[tid >> 5u] = bPart;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            const uint nSG = (QW_GDN_HEAD_DIM + 31u) >> 5u;
            float bVal = 0.0f;
            for (uint s = 0u; s < nSG; ++s) bVal += sgSum[s];
            betas[(size_t)t * QW_GDN_V_HEADS + h] = 1.0f / (1.0f + exp(-bVal));
        }
    } else if (tid == 0u) {
        const float bVal = float(fgbRow[2u * QW_GDN_Z_CH + h]);
        betas[(size_t)t * QW_GDN_V_HEADS + h] = 1.0f / (1.0f + exp(-bVal));
    }

    const float decayRate = exp(aLog[h]);
    const uint c = h * QW_GDN_HEAD_DIM + tid;
    const size_t outIdx = (size_t)t * QW_GDN_Z_CH + c;
    glog[outIdx] = qwg_kda_decay_exp(float(fgbRow[c]) + dtBias[c], decayRate, gateLowerBound);
    zOut[outIdx] = fgbRow[QW_GDN_Z_CH + c];
}
