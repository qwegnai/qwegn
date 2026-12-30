// qwattn_mla_mzf_fmsa.metal — MLA-DSA Page-256 Fast Multipole Softmax Attention (FMSA-2):
// builds 1,168 B page multipoles (mean c_KV, mean k_pe, isotropic variances) and blends
// unselected far-field mass + dipole with near-field sparse attention output.

#include <metal_stdlib>
#include <metal_simdgroup>
#include "include/qw_mla_mzf.metalh"
using namespace metal;

METAL_FUNC float qw_mla_mzf_read_half_kv(
    device const uchar* poolBytes, uint pageID, uint pageOff, uint col, uint kvMode
) {
    if (kvMode == 0u) {
        return float(((device const half*)poolBytes)[((size_t)pageID * 256ul + pageOff) * 256ul + col]);
    } else if (kvMode == 1u) {
        device const uchar* pageBase = poolBytes + (size_t)pageID * 66048ul;
        const half sc = *((device const half*)(pageBase + 65536ul + (size_t)pageOff * 2ul));
        return float(((device const char*)(pageBase + (size_t)pageOff * 256ul))[col]) * float(sc);
    } else {
        device const uchar* pageBase = poolBytes + (size_t)pageID * 34816ul;
        const half2 sm = *((device const half2*)(pageBase + 32768ul) + (size_t)pageOff * 2ul + (col >> 7u));
        const uchar b = (pageBase + (size_t)pageOff * 128ul)[col >> 1u];
        const uint nib = ((col & 1u) == 0u) ? uint(b & 0x0Fu) : uint(b >> 4u);
        return fma(float(nib), float(sm.x), float(sm.y));
    }
}

// 1. Builds 256-token page multipoles (meanCKV[512], meanKPe[64], varCKV, varKPe = 1,168 B/page)
//    across f16/q8/q4 paged KV and FP16 or Polar INT8 k_pe. Grid: (numPages, 1, 1), TG: (256, 1, 1).
kernel void qwg_mla_mzf_build_page_multipoles(
    device const uchar*                 kPool          [[buffer(0)]],
    device const uchar*                 vPool          [[buffer(1)]],
    device const int*                   kTable         [[buffer(2)]],
    device const int*                   vTable         [[buffer(3)]],
    device const half*                  kPeCache       [[buffer(4)]],
    device uchar*                       pageMultipoles [[buffer(5)]],
    constant MLAMZFMultipoleBuildParams& p             [[buffer(6)]],
    uint                                tg             [[threadgroup_position_in_grid]],
    uint                                tid            [[thread_index_in_threadgroup]],
    uint                                sg             [[simdgroup_index_in_threadgroup]],
    uint                                lane           [[thread_index_in_simdgroup]]
) {
    if (tg >= p.numPages) return;
    threadgroup float sgScratch[8];

    const uint pageSlot = p.startPage + tg;
    const uint pageK = uint(kTable[pageSlot]);
    const uint pageV = uint(vTable[pageSlot]);
    float sumK = 0.0f, sqK = 0.0f, sumV = 0.0f, sqV = 0.0f;
    for (uint off = 0u; off < 256u; ++off) {
        const float kv = qw_mla_mzf_read_half_kv(kPool, pageK, off, tid, p.kvMode);
        const float vv = qw_mla_mzf_read_half_kv(vPool, pageV, off, tid, p.kvMode);
        sumK += kv; sqK = fma(kv, kv, sqK);
        sumV += vv; sqV = fma(vv, vv, sqV);
    }
    const float inv256 = 1.0f / 256.0f;
    const float meanK = sumK * inv256, meanV = sumV * inv256;
    const float varCol = max(0.0f, sqK * inv256 - meanK * meanK)
                       + max(0.0f, sqV * inv256 - meanV * meanV);

    device uchar* dstPage = pageMultipoles + (size_t)pageSlot * QW_MZF_MULTIPOLE_BYTES;
    device half* dstCKV = (device half*)dstPage;
    dstCKV[tid] = half(meanK);
    dstCKV[256u + tid] = half(meanV);

    const float sgVarKV = simd_sum(varCol);
    if (lane == 0u) sgScratch[sg] = sgVarKV;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float totalVarKV = ((sgScratch[0] + sgScratch[1]) + (sgScratch[2] + sgScratch[3]))
                           + ((sgScratch[4] + sgScratch[5]) + (sgScratch[6] + sgScratch[7]));
    const float varCKV = totalVarKV * (1.0f / 512.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float varPeCol = 0.0f;
    device half* dstKPe = (device half*)(dstPage + 1024ul);
    if (tid < 64u && p.ropeDim == 64u) {
        float sumPe = 0.0f, sqPe = 0.0f;
        const uint tokBase = pageSlot * 256u;
        for (uint off = 0u; off < 256u; ++off) {
            const uint tokJ = tokBase + off;
            const uint kpIdx = (p.kPeRingMask != 0u) ? (tokJ & p.kPeRingMask) : tokJ;
            float pv;
            if (p.kPePolarScaleOff == 0u) {
                pv = float(kPeCache[(size_t)kpIdx * 64ul + tid]);
            } else {
                device const uchar* peBase = (device const uchar*)kPeCache;
                const char qv = *((device const char*)(peBase + (size_t)kpIdx * 64ul) + tid);
                const half sc = *((device const half*)(peBase + p.kPePolarScaleOff) + kpIdx);
                pv = float(qv) * float(sc);
            }
            sumPe += pv;
            sqPe = fma(pv, pv, sqPe);
        }
        const float meanPe = sumPe * inv256;
        varPeCol = max(0.0f, sqPe * inv256 - meanPe * meanPe);
        dstKPe[tid] = half(meanPe);
    } else if (tid < 64u) {
        dstKPe[tid] = half(0.0h);
    }

    const float sgVarPe = simd_sum(varPeCol);
    if (lane == 0u) sgScratch[sg] = sgVarPe;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float varKPe = (sgScratch[0] + sgScratch[1]) * (1.0f / 64.0f);
        *(device float4*)(dstPage + 1152ul) = float4(varCKV, varKPe, 0.0f, 0.0f);
    }
}

// 2. Zero-Subtraction Page-256 Fast Multipole Softmax Attention (FMSA-2) far-field blend.
//    Grid: (qHeads, T, 1), TG: (128, 1, 1).
kernel void qwg_mla_mzf_fmsa2_blend(
    device const half*              qAbs           [[buffer(0)]],
    device const half*              mlaQFull       [[buffer(1)]],
    device const int*               blockList      [[buffer(2)]],
    device const uchar*             pageMultipoles [[buffer(3)]],
    device const float2*            nearML         [[buffer(4)]],
    device half*                    uLatInOut      [[buffer(5)]],
    constant MLAMZFFMSABlendParams& p              [[buffer(6)]],
    uint2                           tg             [[threadgroup_position_in_grid]],
    uint                            tid            [[thread_index_in_threadgroup]],
    uint                            sg             [[simdgroup_index_in_threadgroup]],
    uint                            lane           [[thread_index_in_simdgroup]]
) {
    const uint h = tg.x, t = tg.y;
    if (h >= p.qHeads || t >= p.T) return;
    const uint seqLen = p.pos0 + t + 1u;
    const uint denseLim = p.topK + p.windowTokens;
    if (p.topK == 0u || seqLen <= denseLim) return;
    const uint completedPages = seqLen >> 8u;
    const uint midEnd = seqLen - min(seqLen, p.windowTokens);
    const uint activePages = min(completedPages, (midEnd + 255u) >> 8u);
    if (activePages == 0u) return;

    constexpr uint PAGE_TILE = 2048u;
    alignas(16) threadgroup union {
        atomic_uint shSelCnt[PAGE_TILE];
        float4      shAcc[4u * 128u];
    } tgMem;
    threadgroup float2 shML[4];

    const float baseScale = (p.softmaxScale > 0.0f) ? p.softmaxScale : rsqrt(float(p.headDim));
    const size_t qhIdx = (size_t)t * p.qHeads + h;
    device const half* qAbsRow = qAbs + qhIdx * 512ul;
    device half* uLatRow = uLatInOut + qhIdx * 512ul;
    const uint c4 = lane * 4u;
    const float4 qA0 = float4(*(device const half4*)(qAbsRow + c4));
    const float4 qA1 = float4(*(device const half4*)(qAbsRow + 128u + c4));
    const float4 qA2 = float4(*(device const half4*)(qAbsRow + 256u + c4));
    const float4 qA3 = float4(*(device const half4*)(qAbsRow + 384u + c4));
    const float2 qR2 = (lane * 2u + 1u < p.ropeDim)
        ? float2(*(device const half2*)(mlaQFull + (size_t)t * p.qFullStride + p.qRopeOffset + (size_t)h * p.ropeDim + lane * 2u))
        : float2(0.0f);

    const float qAbsScaledSq = simd_sum(dot(qA0, qA0) + dot(qA1, qA1) + dot(qA2, qA2) + dot(qA3, qA3)) * (baseScale * baseScale);
    const float qRopeScaledSq = simd_sum(dot(qR2, qR2)) * (baseScale * baseScale);

    device const int* rowList = blockList + (size_t)t * p.listStride;
    const uint slots = min(min(seqLen, denseLim), 2560u);
    float mSg = -1e30f, lSg = 0.0f;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);

    for (uint page0 = 0u; page0 < activePages; page0 += PAGE_TILE) {
        const uint winPages = min(PAGE_TILE, activePages - page0);
        for (uint i = tid; i < winPages; i += 128u) {
            atomic_store_explicit(&tgMem.shSelCnt[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = tid; s < slots; s += 128u) {
            const int rawJ = rowList[s];
            if (rawJ >= 0 && uint(rawJ) < midEnd) {
                const uint pg = uint(rawJ) >> 8u;
                if (pg >= page0 && pg < page0 + winPages) {
                    atomic_fetch_add_explicit(&tgMem.shSelCnt[pg - page0], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = sg; i < winPages; i += 4u) {
            const uint pg = page0 + i;
            const uint validInMid = min(256u, midEnd - (pg << 8u));
            const uint nSel = min(validInMid, atomic_load_explicit(&tgMem.shSelCnt[i], memory_order_relaxed));
            const uint nFar = validInMid - nSel;
            if (nFar == 0u) continue;
            device const uchar* mp = pageMultipoles + (size_t)pg * QW_MZF_MULTIPOLE_BYTES;
            device const half* mpKV = (device const half*)mp;
            const float4 m0 = float4(*(device const half4*)(mpKV + c4));
            const float4 m1 = float4(*(device const half4*)(mpKV + 128u + c4));
            const float4 m2 = float4(*(device const half4*)(mpKV + 256u + c4));
            const float4 m3 = float4(*(device const half4*)(mpKV + 384u + c4));
            const float2 mP = (lane * 2u + 1u < p.ropeDim)
                ? float2(*(device const half2*)((device const half*)(mp + 1024ul) + lane * 2u))
                : float2(0.0f);
            const float dotM = simd_sum(dot(qA0, m0) + dot(qA1, m1) + dot(qA2, m2) + dot(qA3, m3) + dot(qR2, mP));
            const float2 vStats = (*(device const float4*)(mp + 1152ul)).xy;
            const float fracFar = float(nFar) * (1.0f / 256.0f);
            const float rawCum2 = 0.5f * fracFar * (vStats.x * qAbsScaledSq + vStats.y * qRopeScaledSq);
            const float clampSc = (rawCum2 > 3.0f) ? (3.0f / rawCum2) : 1.0f;
            const float cum2Nats = rawCum2 * clampSc;
            const float sLog2 = log2(float(nFar)) + (dotM * baseScale + cum2Nats) * 1.4426950408889634f;
            const float mNew = max(mSg, sLog2);
            const float corr = (mSg > -1e29f) ? fast::exp2(mSg - mNew) : 0.0f;
            const float w = fast::exp2(sLog2 - mNew);
            const float4 dip4 = float4(clampSc * fracFar * baseScale * vStats.x);
            lSg = lSg * corr + w;
            acc0 = acc0 * corr + w * fma(dip4, qA0, m0);
            acc1 = acc1 * corr + w * fma(dip4, qA1, m1);
            acc2 = acc2 * corr + w * fma(dip4, qA2, m2);
            acc3 = acc3 * corr + w * fma(dip4, qA3, m3);
            mSg = mNew;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) shML[sg] = float2(mSg, lSg);
    tgMem.shAcc[sg * 128u + lane]       = acc0;
    tgMem.shAcc[sg * 128u + 32u + lane] = acc1;
    tgMem.shAcc[sg * 128u + 64u + lane] = acc2;
    tgMem.shAcc[sg * 128u + 96u + lane] = acc3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float2 nml = nearML[qhIdx];
    float mTot = (nml.y > 0.0f) ? nml.x : -1e30f;
    float lFarCheck = 0.0f;
    for (uint s = 0u; s < 4u; ++s) {
        if (shML[s].y > 0.0f) { mTot = max(mTot, shML[s].x); lFarCheck += shML[s].y; }
    }
    if (lFarCheck <= 0.0f) return;
    const float wNear = (nml.y > 0.0f) ? (nml.y * fast::exp2(nml.x - mTot)) : 0.0f;
    float4 tot4 = wNear * float4(*(device const half4*)(uLatRow + tid * 4u));
    float lTot = wNear;
    for (uint s = 0u; s < 4u; ++s) {
        if (shML[s].y > 0.0f) {
            const float sc = fast::exp2(shML[s].x - mTot);
            lTot += shML[s].y * sc;
            tot4 += sc * tgMem.shAcc[s * 128u + tid];
        }
    }
    const float invTot = (lTot > 0.0f) ? (1.0f / lTot) : 0.0f;
    *(device half4*)(uLatRow + tid * 4u) = half4(tot4 * invTot);
}
