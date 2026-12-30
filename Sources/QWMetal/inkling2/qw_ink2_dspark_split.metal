// qw_ink2_dspark_split.metal — Split-KV bidirectional GQA attention for DSpark drafting.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "inkling2/qw_ink2_common.metalh"

using namespace metal;

struct QWInk2DSparkAttnSplitParams {
    uint32_t B;
    uint32_t nH;
    uint32_t nKV;
    uint32_t headDim;
    uint32_t ctxStart;
    uint32_t ctxEnd;
    uint32_t sliding;
    uint32_t ringCap;
    uint32_t qStride;
    uint32_t kvPropStride;
    uint32_t qRowOffset;
    uint32_t activeQRows;
    uint32_t splits;
    float scale;
};

struct QWInk2DSparkAttnCombineParams {
    uint32_t nH;
    uint32_t headDim;
    uint32_t qRowOffset;
    uint32_t activeQRows;
    uint32_t splits;
};

METAL_FUNC bfloat4 qw_ink2_dspark_load_bf4(
    device const bfloat* row, uint dBase, uint headDim, bool aligned4
) {
    if (aligned4) return *(device const bfloat4*)(row + dBase);
    return bfloat4(
        (dBase + 0u < headDim) ? row[dBase + 0u] : bfloat(0.0f),
        (dBase + 1u < headDim) ? row[dBase + 1u] : bfloat(0.0f),
        (dBase + 2u < headDim) ? row[dBase + 2u] : bfloat(0.0f),
        (dBase + 3u < headDim) ? row[dBase + 3u] : bfloat(0.0f)
    );
}

/// Split-KV bidirectional GQA for DSpark (`tg.y = bGrp * splits + sp`; 512 threads = 16 SGs: 8 Q rows x 4 GQA heads/TG).
kernel void qwg_ink2_dspark_attn_gqa_split(device const bfloat* qProp [[buffer(0)]],
                                           device const bfloat* kProp [[buffer(1)]],
                                           device const bfloat* vProp [[buffer(2)]],
                                           device const bfloat* kCache [[buffer(3)]],
                                           device const bfloat* vCache [[buffer(4)]],
                                           device float* partO [[buffer(5)]],
                                           device float2* partML [[buffer(6)]],
                                           device bfloat* directOut [[buffer(7)]],
                                           constant QWInk2DSparkAttnSplitParams& p [[buffer(8)]],
                                           uint3 tg [[threadgroup_position_in_grid]],
                                           uint simd_id [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    const uint kvh = tg.x;
    const uint sp = (p.splits > 0u) ? (tg.y % p.splits) : 0u;
    const uint bStart = ((p.splits > 0u) ? (tg.y / p.splits) : tg.y) * 8u;
    const uint gqa = (p.nKV > 0u) ? (p.nH / p.nKV) : 0u;
    const uint gStart = tg.z * 4u;
    if (kvh >= p.nKV || sp >= p.splits || bStart >= p.activeQRows || gStart >= gqa || p.headDim > 128u) return;

    const uint bCnt = min(8u, p.activeQRows - bStart);
    const uint gCnt = min(4u, gqa - gStart);
    const uint hBase = kvh * gqa + gStart;
    const uint qDim = p.nH * p.headDim;
    const uint kvDim = p.nKV * p.headDim;
    const uint qStride = (p.qStride > 0u) ? p.qStride : qDim;
    const uint kvPStride = (p.kvPropStride > 0u) ? p.kvPropStride : kvDim;
    const bool aligned4 = ((p.headDim & 3u) == 0u) && ((qStride & 3u) == 0u) && ((kvPStride & 3u) == 0u);
    const uint dBase = lane * 4u;
    const bool activeD = (dBase < p.headDim);

    const uint qB = simd_id >> 1u;
    const uint gOff = (simd_id & 1u) * 2u;
    const bool qActive = (qB < bCnt && gOff < gCnt);
    const uint gLocalCnt = qActive ? min(2u, gCnt - gOff) : 0u;

    float4 q4[2];
    float mReg[2];
    float lReg[2];
    float4 oReg[2];
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < 2u; ++g) {
        if (g < gLocalCnt && activeD) {
            device const bfloat* qRow =
                qProp + size_t(p.qRowOffset + bStart + qB) * qStride + size_t(hBase + gOff + g) * p.headDim;
            q4[g] = float4(qw_ink2_dspark_load_bf4(qRow, dBase, p.headDim, aligned4));
        } else {
            q4[g] = float4(0.0f);
        }
        mReg[g] = -INFINITY;
        lReg[g] = 0.0f;
        oReg[g] = float4(0.0f);
    }

    threadgroup bfloat4 kSh[8][33];
    threadgroup bfloat4 vSh[8][33];

    const uint ctxCount = (p.ctxEnd > p.ctxStart) ? (p.ctxEnd - p.ctxStart) : 0u;
    const uint chunk = (ctxCount + p.splits - 1u) / p.splits;
    const uint cStart = min(ctxCount, sp * chunk);
    const uint cEnd = min(ctxCount, cStart + chunk);
    const uint splitCtxKeys = cEnd - cStart;
    const uint totalKeys = splitCtxKeys + ((sp == 0u) ? p.B : 0u);
    const uint loadRow = simd_id & 7u;
    const bool loadV = (simd_id >= 8u);

    #pragma clang loop unroll(disable)
    for (uint tileBase = 0u; tileBase < totalKeys; tileBase += 8u) {
        const uint tileCnt = min(8u, totalKeys - tileBase);
        if (loadRow < tileCnt && activeD) {
            const uint kPos = tileBase + loadRow;
            device const bfloat* srcRow;
            if (kPos < splitCtxKeys) {
                const uint j = p.ctxStart + cStart + kPos;
                const uint slot = (p.sliding != 0u) ? (j % p.ringCap) : j;
                const size_t kvOff = size_t(slot) * kvDim + size_t(kvh) * p.headDim;
                srcRow = (loadV ? vCache : kCache) + kvOff;
            } else {
                const uint bp = kPos - splitCtxKeys;
                const size_t pOff = size_t(bp) * kvPStride + size_t(kvh) * p.headDim;
                srcRow = (loadV ? vProp : kProp) + pOff;
            }
            const bfloat4 vec = qw_ink2_dspark_load_bf4(srcRow, dBase, p.headDim, aligned4);
            if (loadV) vSh[loadRow][lane] = vec;
            else kSh[loadRow][lane] = vec;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (qActive) {
            #pragma clang loop unroll(disable)
            for (uint s = 0u; s < tileCnt; ++s) {
                const float4 kf = activeD ? float4(kSh[s][lane]) : float4(0.0f);
                const float4 vf = activeD ? float4(vSh[s][lane]) : float4(0.0f);
                #pragma clang loop unroll(full)
                for (uint g = 0u; g < 2u; ++g) {
                    if (g < gLocalCnt) {
                        const float4 qv = q4[g];
                        const float dot4 = qv.x * kf.x + qv.y * kf.y + qv.z * kf.z + qv.w * kf.w;
                        const float sVal = simd_sum(dot4) * p.scale;
                        const float mNew = max(mReg[g], sVal);
                        const float expPrev = (lReg[g] > 0.0f) ? metal::exp(mReg[g] - mNew) : 0.0f;
                        const float w = metal::exp(sVal - mNew);
                        lReg[g] = lReg[g] * expPrev + w;
                        oReg[g] = oReg[g] * expPrev + w * vf;
                        mReg[g] = mNew;
                    }
                }
            }
        }
        if (tileBase + 8u < totalKeys) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!qActive) return;
    const uint bLocal = bStart + qB;
    const size_t oTok = size_t(p.qRowOffset + bLocal) * qDim;
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < 2u; ++g) {
        if (g >= gLocalCnt) break;
        const uint h = hBase + gOff + g;
        if (p.splits == 1u) {
            if (activeD) {
                device bfloat* oRow = directOut + oTok + size_t(h) * p.headDim;
                const float invL = (lReg[g] > 0.0f) ? (1.0f / lReg[g]) : 0.0f;
                const float4 res = oReg[g] * invL;
                if (aligned4) {
                    *(device bfloat4*)(oRow + dBase) = bfloat4(
                        qw_ink2_bf16(res.x), qw_ink2_bf16(res.y),
                        qw_ink2_bf16(res.z), qw_ink2_bf16(res.w)
                    );
                } else {
                    if (dBase + 0u < p.headDim) oRow[dBase + 0u] = qw_ink2_bf16(res.x);
                    if (dBase + 1u < p.headDim) oRow[dBase + 1u] = qw_ink2_bf16(res.y);
                    if (dBase + 2u < p.headDim) oRow[dBase + 2u] = qw_ink2_bf16(res.z);
                    if (dBase + 3u < p.headDim) oRow[dBase + 3u] = qw_ink2_bf16(res.w);
                }
            }
        } else {
            const size_t slotIdx = (size_t(bLocal) * p.nH + h) * p.splits + sp;
            if (lane == 0u) partML[slotIdx] = float2(mReg[g], lReg[g]);
            if (activeD) {
                device float* pOut = partO + slotIdx * p.headDim;
                if (aligned4) {
                    *(device float4*)(pOut + dBase) = oReg[g];
                } else {
                    if (dBase + 0u < p.headDim) pOut[dBase + 0u] = oReg[g].x;
                    if (dBase + 1u < p.headDim) pOut[dBase + 1u] = oReg[g].y;
                    if (dBase + 2u < p.headDim) pOut[dBase + 2u] = oReg[g].z;
                    if (dBase + 3u < p.headDim) pOut[dBase + 3u] = oReg[g].w;
                }
            }
        }
    }
}

/// Reduces split-KV attention partials across `p.splits` and writes BF16 output rows.
kernel void qwg_ink2_dspark_attn_gqa_combine(device const float* partO [[buffer(0)]],
                                             device const float2* partML [[buffer(1)]],
                                             device bfloat* outBF16 [[buffer(2)]],
                                             constant QWInk2DSparkAttnCombineParams& p [[buffer(3)]],
                                             uint2 tg [[threadgroup_position_in_grid]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.x;
    const uint bLocal = tg.y;
    const uint chunks = (p.headDim + 31u) / 32u;
    if (h >= p.nH || bLocal >= p.activeQRows || chunks > 4u) return;

    const size_t baseML = (size_t(bLocal) * p.nH + h) * p.splits;
    float mMax = -INFINITY;
    for (uint sp = 0u; sp < p.splits; ++sp) {
        const float2 ml = partML[baseML + sp];
        if (ml.y > 0.0f) mMax = max(mMax, ml.x);
    }

    float lSum = 0.0f;
    float oAcc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint sp = 0u; sp < p.splits; ++sp) {
        const float2 ml = partML[baseML + sp];
        if (ml.y <= 0.0f) continue;
        const float scaleSp = metal::exp(ml.x - mMax);
        lSum += ml.y * scaleSp;
        device const float* pRow = partO + (baseML + sp) * p.headDim;
        for (uint c = 0u; c < chunks; ++c) {
            const uint d = lane + c * 32u;
            if (d < p.headDim) oAcc[c] += pRow[d] * scaleSp;
        }
    }

    const size_t qDim = size_t(p.nH) * p.headDim;
    const size_t outBase = size_t(p.qRowOffset + bLocal) * qDim + size_t(h) * p.headDim;
    const float invL = (lSum > 0.0f) ? (1.0f / lSum) : 0.0f;
    for (uint c = 0u; c < chunks; ++c) {
        const uint d = lane + c * 32u;
        if (d < p.headDim) outBF16[outBase + d] = qw_ink2_bf16(oAcc[c] * invL);
    }
}
