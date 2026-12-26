// qwattn_hca_nax.metal — Joint MQA 512D HCA attention on Apple10+ NAX tensor MMA.
// 1 token x 32 heads (2 x 16-head groups x 4 dim simdgroups) per 256-thread TG;
// supports unsplit prefill with learned sinks, Split-K decode, and sparse LSA.
#if !defined(QW_DISABLE_NAX)
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "mlx/backend/metal/kernels/steel/defines.h"
#include "mlx/backend/metal/kernels/steel/utils/integral_constant.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
using namespace metal;
using namespace mlx::steel;

#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || (__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200)
#error "Metal 4 NAX kernels require -mmacosx-version-min=26.2 (SDK MPPTensorOpsAvailability)"
#endif

#define HCA_NAX_BK  32u
#define HCA_NAX_DIM 512u
#define HCA_NAX_DSG 128u

struct HCAAttnParams {
    uint T;
    uint pos0;
    uint qHeads;
    uint headDim;
    uint qUpStride;
    uint compressRatio;
    uint slidingWindow;
    uint ringMask;
    uint compBudget;
    uint listStride;
    uint useBlockList;
    uint hasSink;
};

struct DSparkNAXAttnParams {
    uint B;
    uint qHeads;
    uint headDim;
    uint qUpStride;
    uint pos0;
    uint ringSize;
    uint slidingWindow;
    uint hasSink;
    uint swaMaskMode;
};

typedef BaseNAXFrag::dtype_frag_t<half>  hca_hfrag;
typedef BaseNAXFrag::dtype_frag_t<float> hca_ffrag;

static inline size_t qw_hca_nax_comp_row_bytes(uint hd, uint kvMode) {
    if (kvMode == 1u) return (size_t)hd + (size_t)(hd >> 5u) * 2u;
    if (kvMode == 2u) return (size_t)(hd >> 1u) + (size_t)(hd >> 5u) * 4u;
    return (size_t)hd * 2u;
}

static inline half4 qw_hca_nax_load_comp4(device const char* row, uint col, uint hd, uint kvMode) {
    if (kvMode == 1u) {
        const char4 q = *(device const char4*)(row + col);
        const half sc = *(device const half*)(row + hd + (col >> 5u) * 2u);
        return half4(q) * sc;
    }
    if (kvMode == 2u) {
        const uchar2 b = *(device const uchar2*)(row + (col >> 1u));
        const half2 sb = *(device const half2*)(row + (hd >> 1u) + (col >> 5u) * 4u);
        const half4 q = half4(half(b.x & 0x0Fu), half(b.x >> 4u), half(b.y & 0x0Fu), half(b.y >> 4u));
        return fma(q, half4(sb.x), half4(sb.y));
    }
    return *(device const half4*)(row + col * 2u);
}

// Grid: (T, (qHeads + 31) / 32, nSplit) or prefill ((qHeads + 31) / 32, T, 1), TG: (256, 1, 1).
template <bool DSPARK_SWA = false>
METAL_FUNC void qw_hca_attn_nax_run(
    device const half*     qUpGate,
    device const char*     compKV,
    device const half*     swaKV,
    device const int*      blockList,
    device const int*      blockCount,
    device const float*    attnSink,
    device half*           outBuf,
    device float2*         partML,
    HCAAttnParams          p,
    uint                   t,
    uint                   hGroup0,
    uint                   z,
    uint                   nSplit,
    uint                   sg,
    uint                   lane,
    threadgroup float*     sPart
) {
    const uint sg_h = sg >> 2u;
    const uint sg_d = sg & 3u;
    const uint h0 = hGroup0 + sg_h * 16u;
    threadgroup float* part = sPart + sg_h * (4u * 16u * 32u);

    const uint pos = p.pos0 + t;
    uint nCompSlots, swaStart, slots;
    bool sparseComp = false;
    if constexpr (DSPARK_SWA) {
        const uint ctxRef = (p.useBlockList != 0u) ? p.pos0 : (pos + 1u);
        swaStart = (ctxRef > p.slidingWindow) ? (ctxRef - p.slidingWindow) : 0u;
        nCompSlots = (p.pos0 > swaStart) ? (p.pos0 - swaStart) : 0u;
        slots = nCompSlots + p.T;
    } else {
        const uint totalComp = (p.compressRatio > 0u) ? ((pos + 1u) / p.compressRatio) : 0u;
        sparseComp = (p.useBlockList != 0u) && ((p.useBlockList > 1u) || (totalComp > p.compBudget));
        nCompSlots = (p.compressRatio == 0u) ? 0u : (sparseComp ? uint(max(0, blockCount[t])) : totalComp);
        swaStart = (pos + 1u > p.slidingWindow) ? (pos + 1u - p.slidingWindow) : 0u;
        slots = nCompSlots + ((pos + 1u) - swaStart);
    }
    const bool hasSink = (p.hasSink & 1u) != 0u;
    const uint kvMode = DSPARK_SWA ? 0u : ((p.hasSink >> 8u) & 3u);
    const size_t compRowBytes = qw_hca_nax_comp_row_bytes(HCA_NAX_DIM, kvMode);
    const float scale2 = rsqrt(float(HCA_NAX_DIM)) * 1.4426950408889634f;

    uint sBegin = 0u, sEnd = slots;
    if (nSplit > 1u) {
        const uint chunk = (((slots + nSplit - 1u) / nSplit) + HCA_NAX_BK - 1u) & ~(HCA_NAX_BK - 1u);
        sBegin = min(slots, z * chunk);
        sEnd = min(slots, sBegin + chunk);
    }

    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;
    const uint dimCol = sg_d * HCA_NAX_DSG + uint(sn);

    hca_hfrag qf[8];
    {
        device const half* q0 = qUpGate + (size_t)t * p.qUpStride
            + (size_t)(h0 + uint(sm)) * HCA_NAX_DIM + dimCol;
        STEEL_PRAGMA_UNROLL
        for (short d = 0; d < 8; d++) {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 2; i++) {
                const bool validH = (h0 + uint(sm + i * 8)) < p.qHeads;
                const half4 v = validH ? *(device const half4*)(q0 + (size_t)i * 8u * HCA_NAX_DIM + d * 16)
                                       : half4(0.0h);
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < 4; j++) qf[d][i * 4 + j] = v[j];
            }
        }
    }

    hca_ffrag oacc[8];
    STEEL_PRAGMA_UNROLL
    for (short d = 0; d < 8; d++) oacc[d] = hca_ffrag(0.0f);
    float mrow[2] = {-1e30f, -1e30f};
    float lrow[2] = {0.0f, 0.0f};
    if (nSplit == 1u && hasSink) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 2; i++) {
            const uint h = h0 + uint(sm + i * 8);
            if (h < p.qHeads) {
                const float sk = attnSink[h];
                if (sk > -1e29f) {
                    mrow[i] = sk * 1.4426950408889634f;
                    lrow[i] = 1.0f;
                }
            }
        }
    }

    device const int* rowList = DSPARK_SWA ? nullptr : (blockList + (size_t)t * p.listStride);
    for (uint s0 = sBegin; s0 < sEnd; s0 += HCA_NAX_BK) {
        hca_hfrag kf[2][8];
        STEEL_PRAGMA_UNROLL
        for (short f = 0; f < 2; f++) {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 2; i++) {
                const uint slot = s0 + uint(f * 16 + sm + i * 8);
                device const half* src = nullptr;
                device const char* compRow = nullptr;
                if (slot < sEnd) {
                    if constexpr (DSPARK_SWA) {
                        if (slot < nCompSlots) {
                            const uint ringIdx = (swaStart + slot) % p.ringMask;
                            src = ((device const half*)compKV) + (size_t)ringIdx * HCA_NAX_DIM + dimCol;
                        } else {
                            src = swaKV + (size_t)(slot - nCompSlots) * HCA_NAX_DIM + dimCol;
                        }
                    } else if (slot < nCompSlots) {
                        const int rawC = sparseComp ? rowList[slot] : int(slot);
                        if (rawC >= 0) {
                            const uint cIdx = uint(rawC);
                            if (kvMode == 0u) {
                                src = ((device const half*)compKV) + (size_t)cIdx * HCA_NAX_DIM + dimCol;
                            } else {
                                compRow = compKV + (size_t)cIdx * compRowBytes;
                            }
                        }
                    } else {
                        const uint swaPos = swaStart + (slot - nCompSlots);
                        src = swaKV + (size_t)(swaPos & p.ringMask) * HCA_NAX_DIM + dimCol;
                    }
                }
                STEEL_PRAGMA_UNROLL
                for (short d = 0; d < 8; d++) {
                    const half4 v = src ? *(device const half4*)(src + d * 16)
                        : (compRow ? qw_hca_nax_load_comp4(compRow, dimCol + uint(d) * 16u, HCA_NAX_DIM, kvMode)
                                   : half4(0.0h));
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < 4; j++) kf[f][d][i * 4 + j] = v[j];
                }
            }
        }

        hca_ffrag s[2] = {hca_ffrag(0.0f), hca_ffrag(0.0f)};
        STEEL_PRAGMA_UNROLL
        for (short d = 0; d < 8; d++) {
            BaseNAXFrag::mma(s[0], s[1], qf[d], metal::false_type{},
                             kf[0][d], kf[1][d], metal::true_type{});
        }
        if (s0 > sBegin) threadgroup_barrier(mem_flags::mem_threadgroup);
        STEEL_PRAGMA_UNROLL
        for (short e = 0; e < 16; e++) part[(sg_d * 16u + uint(e)) * 32u + lane] = s[e >> 3][e & 7];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        STEEL_PRAGMA_UNROLL
        for (short e = 0; e < 16; e++) {
            float v = part[uint(e) * 32u + lane];
            v += part[(16u + uint(e)) * 32u + lane];
            v += part[(32u + uint(e)) * 32u + lane];
            v += part[(48u + uint(e)) * 32u + lane];
            s[e >> 3][e & 7] = v;
        }

        float mnew[2] = {mrow[0], mrow[1]};
        STEEL_PRAGMA_UNROLL
        for (short f = 0; f < 2; f++) {
            STEEL_PRAGMA_UNROLL
            for (short loc = 0; loc < 8; loc++) {
                const uint slot = s0 + uint(f * 16 + sn + (loc & 3));
                const bool validScore = (slot < sEnd) && (DSPARK_SWA || !sparseComp || slot >= nCompSlots || rowList[slot] >= 0);
                const float x = validScore ? s[f][loc] * scale2 : -1e30f;
                s[f][loc] = x;
                mnew[loc >> 2] = max(mnew[loc >> 2], x);
            }
        }
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 2; i++) {
            mnew[i] = max(mnew[i], simd_shuffle_xor(mnew[i], ushort(1)));
            mnew[i] = max(mnew[i], simd_shuffle_xor(mnew[i], ushort(8)));
        }

        hca_hfrag pf[2];
        float psum[2] = {0.0f, 0.0f};
        STEEL_PRAGMA_UNROLL
        for (short f = 0; f < 2; f++) {
            STEEL_PRAGMA_UNROLL
            for (short loc = 0; loc < 8; loc++) {
                const float m = mnew[loc >> 2];
                const float sv = s[f][loc];
                const float x = (m > -1e29f && sv > -1e29f) ? fast::exp2(sv - m) : 0.0f;
                pf[f][loc] = half(x);
                psum[loc >> 2] += x;
            }
        }
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 2; i++) {
            psum[i] += simd_shuffle_xor(psum[i], ushort(1));
            psum[i] += simd_shuffle_xor(psum[i], ushort(8));
            const bool grew = (mnew[i] > mrow[i]) && (mrow[i] > -1e29f);
            const float corr = grew ? fast::exp2(mrow[i] - mnew[i]) : 1.0f;
            lrow[i] = lrow[i] * corr + psum[i];
            if (grew) {
                STEEL_PRAGMA_UNROLL
                for (short d = 0; d < 8; d++) {
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < 4; j++) oacc[d][i * 4 + j] *= corr;
                }
            }
            mrow[i] = mnew[i];
        }

        // Gathered K frags are reused directly as the V operand (K = V).
        STEEL_PRAGMA_UNROLL
        for (short f = 0; f < 2; f++) {
            STEEL_PRAGMA_UNROLL
            for (short pr = 0; pr < 4; pr++) {
                BaseNAXFrag::mma(oacc[2 * pr], oacc[2 * pr + 1], pf[f], metal::false_type{},
                                 kf[f][2 * pr], kf[f][2 * pr + 1], metal::false_type{});
            }
        }
    }

    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 2; i++) {
        const uint h = h0 + uint(sm + i * 8);
        if (h >= p.qHeads) continue;
        const float l = lrow[i];
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const size_t rowIdx = (nSplit > 1u) ? (((size_t)t * nSplit + z) * p.qHeads + h)
                                            : ((size_t)t * p.qHeads + h);
        if (nSplit > 1u && sg_d == 0u && sn == 0) {
            partML[rowIdx] = float2((l > 0.0f) ? (mrow[i] * 0.6931471805599453f) : -1e30f, l);
        }
        device half* dst = outBuf + rowIdx * HCA_NAX_DIM + dimCol;
        STEEL_PRAGMA_UNROLL
        for (short d = 0; d < 8; d++) {
            *(device half4*)(dst + d * 16) = half4(
                half(oacc[d][i * 4 + 0] * inv), half(oacc[d][i * 4 + 1] * inv),
                half(oacc[d][i * 4 + 2] * inv), half(oacc[d][i * 4 + 3] * inv));
        }
    }
}

kernel void qwg_hca_attn_nax(
    device const half*     qUpGate    [[buffer(0)]],
    device const char*     compKV     [[buffer(1)]],
    device const half*     swaKV      [[buffer(2)]],
    device const int*      blockList  [[buffer(3)]],
    device const int*      blockCount [[buffer(4)]],
    device const float*    attnSink   [[buffer(5)]],
    device half*           outBuf     [[buffer(6)]],
    device float2*         partML     [[buffer(7)]],
    constant HCAAttnParams& p         [[buffer(8)]],
    uint3                  tg         [[threadgroup_position_in_grid]],
    uint3                  ntg        [[threadgroups_per_grid]],
    uint                   sg         [[simdgroup_index_in_threadgroup]],
    uint                   lane       [[thread_index_in_simdgroup]]
) {
    if (tg.x >= p.T || tg.y * 32u >= p.qHeads) return;
    threadgroup float sPart[2u * 4u * 16u * 32u];
    qw_hca_attn_nax_run(qUpGate, compKV, swaKV, blockList, blockCount, attnSink, outBuf, partML, p,
                        tg.x, tg.y * 32u, tg.z, ntg.z, sg, lane, sPart);
}

// Head-major + heavy-first prefill grid: ((qHeads + 31) / 32, T, 1), TG: (256, 1, 1).
kernel void qwg_hca_attn_nax_prefill(
    device const half*     qUpGate    [[buffer(0)]],
    device const char*     compKV     [[buffer(1)]],
    device const half*     swaKV      [[buffer(2)]],
    device const int*      blockList  [[buffer(3)]],
    device const int*      blockCount [[buffer(4)]],
    device const float*    attnSink   [[buffer(5)]],
    device half*           outBuf     [[buffer(6)]],
    device float2*         partML     [[buffer(7)]],
    constant HCAAttnParams& p         [[buffer(8)]],
    uint2                  tg         [[threadgroup_position_in_grid]],
    uint                   sg         [[simdgroup_index_in_threadgroup]],
    uint                   lane       [[thread_index_in_simdgroup]]
) {
    if (tg.y >= p.T || tg.x * 32u >= p.qHeads) return;
    threadgroup float sPart[2u * 4u * 16u * 32u];
    const uint t = p.T - 1u - tg.y;
    qw_hca_attn_nax_run(qUpGate, compKV, swaKV, blockList, blockCount, attnSink, outBuf, partML, p,
                        t, tg.x * 32u, 0u, 1u, sg, lane, sPart);
}

// DSpark SWA ring + bidirectional block KV attention on NAX: ((qHeads + 31) / 32, B, 1), TG: (256, 1, 1).
kernel void qwg_dspark_block_hca_attn_nax(
    device const half*               qUpGate  [[buffer(0)]],
    device const half*               swaKV    [[buffer(1)]],
    device const half*               blkKV    [[buffer(2)]],
    device const float*              attnSink [[buffer(3)]],
    device half*                     attOut   [[buffer(4)]],
    constant DSparkNAXAttnParams&    dp       [[buffer(5)]],
    uint2                            tg       [[threadgroup_position_in_grid]],
    uint                             sg       [[simdgroup_index_in_threadgroup]],
    uint                             lane     [[thread_index_in_simdgroup]]
) {
    if (tg.y >= dp.B || tg.x * 32u >= dp.qHeads || dp.headDim != HCA_NAX_DIM) return;
    threadgroup float sPart[2u * 4u * 16u * 32u];
    const HCAAttnParams p = {
        dp.B, dp.pos0, dp.qHeads, dp.headDim, dp.qUpStride, 1u,
        dp.slidingWindow, max(1u, dp.ringSize), 0u, 0u, dp.swaMaskMode, dp.hasSink
    };
    qw_hca_attn_nax_run<true>(qUpGate, (device const char*)swaKV, blkKV, nullptr, nullptr, attnSink, attOut, nullptr, p,
                              tg.y, tg.x * 32u, 0u, 1u, sg, lane, sPart);
}
#endif // !defined(QW_DISABLE_NAX)
