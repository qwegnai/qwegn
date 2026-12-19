// qwattn_topology_prefill.metal — Topology-generalized attention, Split-K combine, & head-wise sigmoid gate.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

struct QWTopoAttnParams {
    uint qLen;
    uint kvLen;
    uint qOffset;
    uint qHeads;
    uint kvHeads;
    uint headDim;
    uint topologyMode;   // 0=causal, 1=prefixBidir, 2=promptBidir, 3=packedSet, 4=bidirEncoder, 5=packedIsolated
    uint stateEndPos;
    uint mediaPrefixLen;
    uint slidingWindow;
    float scale;
    uint gqaTile;
    uint splitKVLen;
    uint numSplits;
};

kernel void qwg_attn_topology_prefill_f16(
    device const half*       q        [[buffer(0)]],
    device const half*       k        [[buffer(1)]],
    device const half*       v        [[buffer(2)]],
    device const int*        groupIds [[buffer(3)]],
    device half*             out      [[buffer(4)]],
    constant QWTopoAttnParams& p      [[buffer(5)]],
    device const half*       kState   [[buffer(6)]],
    device const half*       vState   [[buffer(7)]],
    uint2 tg                          [[threadgroup_position_in_grid]],
    uint ti                           [[thread_index_in_threadgroup]]
) {
    const uint h = tg.x;
    const uint qLocal = tg.y;
    const uint lane = ti & 31u;
    if (h >= p.qHeads || qLocal >= p.qLen) return;
    const uint qPos = p.qOffset + qLocal;

    const uint gqaRatio = max(1u, p.qHeads / max(1u, p.kvHeads));
    const uint kvHead = min(p.kvHeads - 1u, h / gqaRatio);
    device half* outRow = out + ((size_t)qLocal * p.qHeads + h) * p.headDim;

    int qGroup = (qPos < p.kvLen) ? groupIds[qPos] : -1;
    if (qGroup < 0) {
        for (uint d = lane; d < p.headDim; d += 32u) { outRow[d] = 0.0h; }
        return;
    }

    const uint passes = (p.headDim + 31u) / 32u;
    device const half* qRow = q + ((size_t)qLocal * p.qHeads + h) * p.headDim;
    float qReg[8];
    float oAcc[8];
    for (uint pass = 0u; pass < 8u; pass++) {
        uint d = lane + pass * 32u;
        qReg[pass] = (pass < passes && d < p.headDim) ? float(qRow[d]) : 0.0f;
        oAcc[pass] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;
    const size_t kvStride = (size_t)p.kvHeads * p.headDim;
    const size_t kvBase = (size_t)kvHead * p.headDim;

    uint kLoopStart = 0u;
    uint kLoopEnd = p.kvLen;
    if (p.slidingWindow > 0u) {
        kLoopEnd = min(p.kvLen, qPos + 1u);
        kLoopStart = (qPos + 1u > p.slidingWindow) ? (qPos + 1u - p.slidingWindow) : 0u;
    } else if (p.topologyMode == 0u) {
        kLoopEnd = min(p.kvLen, qPos + 1u);
    } else if (p.topologyMode == 1u) {
        kLoopEnd = (qPos < p.stateEndPos) ? min(p.kvLen, p.stateEndPos) : min(p.kvLen, qPos + 1u);
    } else if (p.topologyMode == 4u && p.mediaPrefixLen > 0u) {
        if (qPos < p.mediaPrefixLen) {
            kLoopEnd = min(p.kvLen, p.mediaPrefixLen);
        } else {
            kLoopStart = p.mediaPrefixLen;
        }
    } else if (p.topologyMode == 5u && p.stateEndPos > 0u && qPos < p.stateEndPos) {
        kLoopEnd = min(p.kvLen, p.stateEndPos);
    }
    const bool checkPackedSet = (p.slidingWindow == 0u && p.topologyMode == 3u);
    const bool checkPackedIso = (p.slidingWindow == 0u && p.topologyMode == 5u);

    for (uint kPos = kLoopStart; kPos < kLoopEnd; kPos++) {
        int kGroup = groupIds[kPos];
        if (kGroup < 0) continue;
        if (checkPackedSet && !((qGroup == 0) || (kGroup == 0) || (kGroup == qGroup))) continue;
        if (checkPackedIso && !((kGroup == 0) || (kGroup == qGroup))) continue;

        const bool inS = (p.splitKVLen > 0u) && (kPos < p.splitKVLen);
        const uint kRowIdx = inS ? kPos : (kPos - p.splitKVLen);
        device const half* kRow = (inS ? kState : k) + (size_t)kRowIdx * kvStride + kvBase;
        device const half* vRow = (inS ? vState : v) + (size_t)kRowIdx * kvStride + kvBase;
        float dot = 0.0f;
        for (uint pass = 0u; pass < passes; pass++) {
            uint d = lane + pass * 32u;
            if (d < p.headDim) { dot += qReg[pass] * float(kRow[d]); }
        }
        float score = simd_sum(dot) * p.scale;
        float mNew = fmax(m, score);
        float alpha = (l > 0.0f) ? exp(m - mNew) : 0.0f;
        float prob = exp(score - mNew);
        for (uint pass = 0u; pass < passes; pass++) {
            uint d = lane + pass * 32u;
            float vVal = (d < p.headDim) ? float(vRow[d]) : 0.0f;
            oAcc[pass] = oAcc[pass] * alpha + prob * vVal;
        }
        l = l * alpha + prob;
        m = mNew;
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint pass = 0u; pass < passes; pass++) {
        uint d = lane + pass * 32u;
        if (d < p.headDim) { outRow[d] = half(oAcc[pass] * invL); }
    }
}

struct QWTopoSplitCombineParams {
    uint qLen;
    uint qHeads;
    uint headDim;
    uint numSplits;
};

kernel void qwg_attn_topology_splitk_combine_f16(
    device const float*              partialO [[buffer(0)]],
    device const float*              partialM [[buffer(1)]],
    device const float*              partialL [[buffer(2)]],
    device half*                     outp     [[buffer(3)]],
    constant QWTopoSplitCombineParams& p      [[buffer(4)]],
    uint2 tg                                  [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]]
) {
    const uint h = tg.x;
    const uint qLocal = tg.y;
    const uint d0 = tid * 4u;
    if (h >= p.qHeads || qLocal >= p.qLen || d0 >= p.headDim) return;

    const size_t qHeadPlane = (size_t)p.qLen * p.qHeads;
    const size_t mlOff = (size_t)qLocal * p.qHeads + h;
    const size_t oPlane = qHeadPlane * p.headDim;
    const size_t oOff = mlOff * p.headDim + d0;

    float mMax = -1e30f;
    for (uint s = 0u; s < p.numSplits; ++s) {
        const size_t idx = (size_t)s * qHeadPlane + mlOff;
        if (partialL[idx] > 0.0f) mMax = fmax(mMax, partialM[idx]);
    }
    if (mMax <= -1e29f) {
        *(device half4*)(outp + oOff) = half4(0.0h);
        return;
    }
    float4 oSum = float4(0.0f);
    float lSum = 0.0f;
    for (uint s = 0u; s < p.numSplits; ++s) {
        const size_t mlIdx = (size_t)s * qHeadPlane + mlOff;
        const float ls = partialL[mlIdx];
        if (ls > 0.0f) {
            const float w = fast::exp2(partialM[mlIdx] - mMax);
            lSum += ls * w;
            oSum += (*(device const float4*)(partialO + (size_t)s * oPlane + oOff)) * w;
        }
    }
    const float invL = (lSum > 0.0f) ? (1.0f / lSum) : 0.0f;
    const float4 res = oSum * invL;
    *(device half4*)(outp + oOff) = half4(half(res.x), half(res.y), half(res.z), half(res.w));
}

struct QWSigmoidGateParams {
    uint seqLen;
    uint qHeads;
    uint headDim;
};

kernel void qwg_attn_headwise_sigmoid_gate_f16(
    device half*                 out  [[buffer(0)]],
    device const half*           gate [[buffer(1)]],
    constant QWSigmoidGateParams& p   [[buffer(2)]],
    uint3 tid                         [[thread_position_in_grid]]
) {
    uint d = tid.x;
    uint h = tid.y;
    uint s = tid.z;
    if (d >= p.headDim || h >= p.qHeads || s >= p.seqLen) return;
    float g = 1.0f / (1.0f + exp(-float(gate[(size_t)s * p.qHeads + h])));
    size_t idx = ((size_t)s * p.qHeads + h) * p.headDim + d;
    out[idx] = half(float(out[idx]) * g);
}

static inline uint qwg_topo_mma_row(uint l) {
    return ((l >> 4) & 1u) * 4u + ((l >> 2) & 1u) * 2u + ((l >> 1) & 1u);
}

static inline uint qwg_topo_mma_col(uint l) {
    return ((l >> 3) & 1u) * 4u + (l & 1u) * 2u;
}

inline bool qwg_topo_allow_elem_mma(
    uint qPos, uint kPos, int qGroup, int kGroup, constant QWTopoAttnParams& p
) {
    if (qGroup < 0 || kGroup < 0) return false;
    if (p.slidingWindow > 0u) return (kPos <= qPos) && ((qPos - kPos) < p.slidingWindow);
    if (p.topologyMode == 0u) return (kPos <= qPos);
    if (p.topologyMode == 1u) return (qPos < p.stateEndPos && kPos < p.stateEndPos) || (kPos <= qPos);
    if (p.topologyMode == 3u) return (qGroup == 0) || (kGroup == 0) || (kGroup == qGroup);
    if (p.topologyMode == 4u) return (p.mediaPrefixLen == 0u) || ((qPos < p.mediaPrefixLen) == (kPos < p.mediaPrefixLen));
    if (p.topologyMode == 5u) return (kGroup == 0) || (kGroup == qGroup);
    return true;
}

static inline __attribute__((always_inline)) simdgroup_half8x8 qwg_topo_mma_load_q_tile(
    device const half* q, size_t qRowStride, uint rowBase, uint h, uint HDIM,
    uint seqLen, uint rl, uint cl, uint d, bool fullQ, bool rowLive
) {
    simdgroup_half8x8 qf;
    if (fullQ) {
        simdgroup_load(qf, q + (size_t)rowBase * qRowStride + (size_t)h * HDIM + d * 8u, qRowStride);
    } else {
        auto qe = qf.thread_elements();
        const half2 q2 = rowLive
            ? *(const device half2*)(q + (size_t)(rowBase + rl) * qRowStride + (size_t)h * HDIM + d * 8u + cl)
            : half2(0.0h);
        qe[0] = q2[0]; qe[1] = q2[1];
        qf.thread_elements() = qe;
    }
    return qf;
}

static inline __attribute__((always_inline)) void qwg_topo_mma_softmax_tile(
    float2 se, float mnew, thread float& psum, thread simdgroup_half8x8& pt
) {
    const float x0 = (se.x > -1e29f && mnew > -1e29f) ? fast::exp2(se.x - mnew) : 0.0f;
    const float x1 = (se.y > -1e29f && mnew > -1e29f) ? fast::exp2(se.y - mnew) : 0.0f;
    psum += x0 + x1;
    auto pe = pt.thread_elements();
    pe[0] = half(x0); pe[1] = half(x1);
    pt.thread_elements() = pe;
}

template <uint STAGE_STRIDE, uint NQ8>
static inline __attribute__((always_inline)) void qwg_topo_mma_pv(
    thread simdgroup_float8x8 (&oacc)[NQ8],
    simdgroup_half8x8 pt0, simdgroup_half8x8 pt1, simdgroup_half8x8 pt2, simdgroup_half8x8 pt3,
    threadgroup half* vblk, bool grew, float corr
) {
    #pragma unroll
    for (uint d = 0u; d < NQ8; ++d) {
        if (grew) {
            auto oe = oacc[d].thread_elements();
            oe[0] *= corr; oe[1] *= corr;
            oacc[d].thread_elements() = oe;
        }
        simdgroup_half8x8 vf;
        simdgroup_load(vf, vblk + 0u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE);
        simdgroup_multiply_accumulate(oacc[d], pt0, vf, oacc[d]);
        simdgroup_load(vf, vblk + 1u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE);
        simdgroup_multiply_accumulate(oacc[d], pt1, vf, oacc[d]);
        simdgroup_load(vf, vblk + 2u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE);
        simdgroup_multiply_accumulate(oacc[d], pt2, vf, oacc[d]);
        simdgroup_load(vf, vblk + 3u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE);
        simdgroup_multiply_accumulate(oacc[d], pt3, vf, oacc[d]);
    }
}

template <uint HDIM, uint NQ8>
static inline __attribute__((always_inline)) void qwg_topo_mma_epilogue(
    thread simdgroup_float8x8 (&oacc)[NQ8], device half* dst, float rcp
) {
    #pragma unroll
    for (uint d = 0u; d < NQ8; ++d) {
        auto oe = oacc[d].thread_elements();
        *(device half2*)(dst + d * 8u) = half2(half(float(oe[0]) * rcp), half(float(oe[1]) * rcp));
    }
}

template <uint HDIM, uint HD_LOG2, uint STAGE_STRIDE>
static inline void qwg_attn_topology_prefill_mma_body(
    device const half* q, device const half* k, device const half* v,
    device const int* groupIds, device half* outp, constant QWTopoAttnParams& p,
    device const half* kState, device const half* vState,
    threadgroup half* kvblk, threadgroup half* vblk,
    threadgroup int* qGrpSh, threadgroup int* kGrpSh, threadgroup int* tgMeta,
    uint tid, uint sgi, uint2 tg
) {
    const uint h = tg.x, tile0 = tg.y * 32u, lane = tid & 31u;
    if (h >= p.qHeads || tile0 >= p.qLen) return;
    const uint tile0Global = p.qOffset + tile0;

    const uint gqaRatio = max(1u, p.qHeads / max(1u, p.kvHeads));
    const uint kvHead = min(p.kvHeads - 1u, h / gqaRatio);
    const size_t qRowStride = (size_t)p.qHeads * HDIM, kvRowStride = (size_t)p.kvHeads * HDIM;

    if (tid < 32u) {
        const uint ql = tile0 + lane;
        const uint qp = p.qOffset + ql;
        const int qg = (ql < p.qLen && qp < p.kvLen) ? groupIds[qp] : -1;
        qGrpSh[lane] = qg;
        const bool anyV = (ql < p.qLen) && (qg >= 0);
        const bool allOk = (ql >= p.qLen) || (qg >= 0);
        const bool anyVal = simd_any(anyV);
        const bool allVal = simd_all(allOk);
        const int minG = simd_min(anyV ? qg : 0x7FFFFFFF);
        const int maxG = simd_max(anyV ? qg : -1);
        if (lane == 0u) {
            tgMeta[0] = anyVal ? 0 : 1;
            tgMeta[1] = allVal ? 1 : 0;
            tgMeta[2] = minG;
            tgMeta[3] = maxG;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tgMeta[0] != 0) {
        for (uint e = tid; e < 32u * HDIM; e += 128u) {
            const uint qr = e >> HD_LOG2, qc = e & (HDIM - 1u);
            if (tile0 + qr < p.qLen) outp[((size_t)(tile0 + qr) * p.qHeads + h) * HDIM + qc] = 0.0h;
        }
        return;
    }
    const bool allQValid = (tgMeta[1] != 0);
    const int minQGrp = tgMeta[2];
    const int maxQGrp = tgMeta[3];

    const uint qMaxGlobal = p.qOffset + min(p.qLen - 1u, tile0 + 31u);
    uint kLoopStart = 0u, kLoopEnd = p.kvLen;
    if (p.slidingWindow > 0u) {
        kLoopEnd = min(p.kvLen, qMaxGlobal + 1u);
        kLoopStart = ((tile0Global + 1u) > p.slidingWindow) ? (((tile0Global + 1u - p.slidingWindow) >> 5u) << 5u) : 0u;
    } else if (p.topologyMode == 0u) {
        kLoopEnd = min(p.kvLen, qMaxGlobal + 1u);
    } else if (p.topologyMode == 1u) {
        kLoopEnd = (tile0Global >= p.stateEndPos) ? min(p.kvLen, qMaxGlobal + 1u)
            : max(min(p.kvLen, p.stateEndPos), min(p.kvLen, qMaxGlobal + 1u));
    } else if (p.topologyMode == 4u && p.mediaPrefixLen > 0u) {
        if (tile0Global >= p.mediaPrefixLen) kLoopStart = (p.mediaPrefixLen >> 5u) << 5u;
        else if (qMaxGlobal < p.mediaPrefixLen) kLoopEnd = min(p.kvLen, p.mediaPrefixLen);
    } else if (p.topologyMode == 5u && p.stateEndPos > 0u && qMaxGlobal < p.stateEndPos) {
        kLoopEnd = min(p.kvLen, p.stateEndPos);
    }

    const uint rowBase = tile0 + sgi * 8u, rl = qwg_topo_mma_row(lane), cl = qwg_topo_mma_col(lane);
    const int rr = int(rowBase) + int(rl);
    const bool sgCompute = (rowBase < p.qLen), fullQ = (rowBase + 8u <= p.qLen), rowLive = (uint(rr) < p.qLen);
    const float scale2 = p.scale * 1.4426950408889634f;
    constexpr uint NQ8 = HDIM >> 3u;

    simdgroup_float8x8 oacc[NQ8];
    #pragma unroll
    for (uint d = 0u; d < NQ8; ++d) oacc[d] = simdgroup_float8x8(0.0f);
    float mrow = -1e30f, lrow = 0.0f;

    const device half* kdev = k + (size_t)kvHead * HDIM;
    const device half* vdev = v + (size_t)kvHead * HDIM;
    const device half* kSdev = kState + (size_t)kvHead * HDIM;
    const device half* vSdev = vState + (size_t)kvHead * HDIM;

    for (uint n0 = kLoopStart; n0 < kLoopEnd; n0 += 32u) {
        const uint kp = n0 + lane;
        const int kg = (kp < p.kvLen) ? groupIds[kp] : -1;
        const int kMaxValid = simd_max(kg);
        if (kMaxValid < 0) continue;

        const int kMinRaw = simd_min(kg);
        const int kMinValid = simd_min(kg >= 0 ? kg : 0x7FFFFFFF);
        const bool fullKBlk = (n0 + 32u <= p.kvLen);
        const bool allKValid = fullKBlk && (kMinRaw >= 0);

        bool skipBlock = false;
        bool allAllow = false;
        if (p.slidingWindow > 0u) {
            skipBlock = (n0 > qMaxGlobal)
                || ((tile0Global + 1u > p.slidingWindow) && (n0 + 31u < tile0Global + 1u - p.slidingWindow));
            allAllow = allQValid && allKValid && (n0 + 31u <= tile0Global)
                && ((qMaxGlobal - n0) < p.slidingWindow);
        } else if (p.topologyMode == 0u) {
            skipBlock = (n0 > qMaxGlobal);
            allAllow = allQValid && allKValid && (n0 + 31u <= tile0Global);
        } else if (p.topologyMode == 1u) {
            skipBlock = (tile0Global >= p.stateEndPos) && (n0 > qMaxGlobal);
            allAllow = allQValid && allKValid
                && ((n0 + 31u <= tile0Global) || (qMaxGlobal < p.stateEndPos && n0 + 31u < p.stateEndPos));
        } else if (p.topologyMode == 2u) {
            allAllow = allQValid && allKValid;
        } else if (p.topologyMode == 3u) {
            skipBlock = (minQGrp > 0) && (kMinValid > 0) && ((kMaxValid < minQGrp) || (kMinValid > maxQGrp));
            allAllow = allQValid && allKValid
                && ((maxQGrp == 0) || (kMaxValid == 0)
                    || (minQGrp == maxQGrp && kMinValid == kMaxValid && minQGrp == kMinValid));
        } else if (p.topologyMode == 4u) {
            skipBlock = (p.mediaPrefixLen > 0u)
                && ((qMaxGlobal < p.mediaPrefixLen && n0 >= p.mediaPrefixLen)
                    || (tile0Global >= p.mediaPrefixLen && n0 + 31u < p.mediaPrefixLen));
            allAllow = allQValid && allKValid
                && ((p.mediaPrefixLen == 0u)
                    || (qMaxGlobal < p.mediaPrefixLen && n0 + 31u < p.mediaPrefixLen)
                    || (tile0Global >= p.mediaPrefixLen && n0 >= p.mediaPrefixLen));
        } else if (p.topologyMode == 5u) {
            skipBlock = (kMinValid > 0) && ((kMaxValid < minQGrp) || (kMinValid > maxQGrp));
            allAllow = allQValid && allKValid
                && ((kMaxValid == 0)
                    || (minQGrp == maxQGrp && kMinValid == kMaxValid && minQGrp == kMinValid));
        }
        if (skipBlock) continue;

        if (!allAllow && tid < 32u) kGrpSh[lane] = kg;

        const bool allInState = (p.splitKVLen > 0u) && (n0 + 32u <= p.splitKVLen);
        const bool allInSuffix = (p.splitKVLen == 0u) || (n0 >= p.splitKVLen);
        for (uint e4 = tid * 4u; e4 < 32u * HDIM; e4 += 128u * 4u) {
            const uint kr = e4 >> HD_LOG2, kc = e4 & (HDIM - 1u), kPos = n0 + kr;
            const size_t dstOff = (size_t)kr * STAGE_STRIDE + kc;
            if (fullKBlk || kPos < p.kvLen) {
                device const half* sk;
                device const half* sv;
                if (allInState) {
                    const size_t off = (size_t)kPos * kvRowStride + kc;
                    sk = kSdev + off; sv = vSdev + off;
                } else if (allInSuffix) {
                    const size_t off = (size_t)(kPos - p.splitKVLen) * kvRowStride + kc;
                    sk = kdev + off; sv = vdev + off;
                } else {
                    const bool inS = (kPos < p.splitKVLen);
                    const size_t off = (size_t)(inS ? kPos : (kPos - p.splitKVLen)) * kvRowStride + kc;
                    sk = (inS ? kSdev : kdev) + off;
                    sv = (inS ? vSdev : vdev) + off;
                }
                *(threadgroup half4*)(kvblk + dstOff) = *(device const half4*)sk;
                *(threadgroup half4*)(vblk + dstOff) = *(device const half4*)sv;
            } else {
                *(threadgroup half4*)(kvblk + dstOff) = half4(0.0h);
                *(threadgroup half4*)(vblk + dstOff) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgCompute) {
            simdgroup_float8x8 s0(0.0f), s1(0.0f), s2(0.0f), s3(0.0f);
            for (uint d = 0u; d < NQ8; ++d) {
                const simdgroup_half8x8 qf = qwg_topo_mma_load_q_tile(q, qRowStride, rowBase, h, HDIM, p.qLen, rl, cl, d, fullQ, rowLive);
                simdgroup_half8x8 kt;
                simdgroup_load(kt, kvblk + 0u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0), true);
                simdgroup_multiply_accumulate(s0, qf, kt, s0);
                simdgroup_load(kt, kvblk + 1u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0), true);
                simdgroup_multiply_accumulate(s1, qf, kt, s1);
                simdgroup_load(kt, kvblk + 2u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0), true);
                simdgroup_multiply_accumulate(s2, qf, kt, s2);
                simdgroup_load(kt, kvblk + 3u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0), true);
                simdgroup_multiply_accumulate(s3, qf, kt, s3);
            }

            float2 se[4];
            {
                auto e0 = s0.thread_elements(); se[0] = float2(e0[0], e0[1]);
                auto e1 = s1.thread_elements(); se[1] = float2(e1[0], e1[1]);
                auto e2 = s2.thread_elements(); se[2] = float2(e2[0], e2[1]);
                auto e3 = s3.thread_elements(); se[3] = float2(e3[0], e3[1]);
            }
            float mnew = mrow;
            const int qgRow = rowLive ? qGrpSh[sgi * 8u + rl] : -1;
            const bool validQ = rowLive && (qgRow >= 0);
            const uint rrGlobal = p.qOffset + uint(rr);
            #pragma unroll
            for (uint ik = 0u; ik < 4u; ++ik) {
                if (allAllow) {
                    se[ik] *= scale2;
                } else {
                    const uint col0 = n0 + ik * 8u + cl;
                    const bool ok0 = validQ && (col0 < p.kvLen) && qwg_topo_allow_elem_mma(rrGlobal, col0, qgRow, kGrpSh[ik * 8u + cl], p);
                    const bool ok1 = validQ && (col0 + 1u < p.kvLen) && qwg_topo_allow_elem_mma(rrGlobal, col0 + 1u, qgRow, kGrpSh[ik * 8u + cl + 1u], p);
                    se[ik] = float2(ok0 ? (se[ik].x * scale2) : -1e30f, ok1 ? (se[ik].y * scale2) : -1e30f);
                }
                mnew = fmax(mnew, fmax(se[ik].x, se[ik].y));
            }
            mnew = fmax(mnew, simd_shuffle_xor(mnew, ushort(1)));
            mnew = fmax(mnew, simd_shuffle_xor(mnew, ushort(8)));

            simdgroup_half8x8 pt0, pt1, pt2, pt3;
            float psum = 0.0f;
            qwg_topo_mma_softmax_tile(se[0], mnew, psum, pt0);
            qwg_topo_mma_softmax_tile(se[1], mnew, psum, pt1);
            qwg_topo_mma_softmax_tile(se[2], mnew, psum, pt2);
            qwg_topo_mma_softmax_tile(se[3], mnew, psum, pt3);
            psum += simd_shuffle_xor(psum, ushort(1));
            psum += simd_shuffle_xor(psum, ushort(8));
            const bool grew = (mnew > mrow) && (mrow > -1e29f);
            const float corr = grew ? fast::exp2(mrow - mnew) : 1.0f;
            lrow = lrow * corr + psum;
            mrow = mnew;
            qwg_topo_mma_pv<STAGE_STRIDE, NQ8>(oacc, pt0, pt1, pt2, pt3, vblk, grew, corr);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sgCompute && rowLive) {
        const bool validQ = qGrpSh[sgi * 8u + rl] >= 0;
        const float rcp = (validQ && lrow > 0.0f) ? (1.0f / lrow) : 0.0f;
        qwg_topo_mma_epilogue<HDIM, NQ8>(oacc, outp + ((size_t)rr * p.qHeads + h) * HDIM + cl, rcp);
    }
}

kernel void qwg_attn_topology_prefill_mma_d64(
    device const half* q [[buffer(0)]], device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]], device const int* groupIds [[buffer(3)]],
    device half* out [[buffer(4)]], constant QWTopoAttnParams& p [[buffer(5)]],
    device const half* kState [[buffer(6)]], device const half* vState [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    threadgroup half kvblk[32u * 72u];
    threadgroup half vblk[32u * 72u];
    threadgroup int qGrpSh[32];
    threadgroup int kGrpSh[32];
    threadgroup int tgMeta[4];
    qwg_attn_topology_prefill_mma_body<64u, 6u, 72u>(
        q, k, v, groupIds, out, p, kState, vState, kvblk, vblk, qGrpSh, kGrpSh, tgMeta, tid, sgi, tg);
}

kernel void qwg_attn_topology_prefill_mma_d128(
    device const half* q [[buffer(0)]], device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]], device const int* groupIds [[buffer(3)]],
    device half* out [[buffer(4)]], constant QWTopoAttnParams& p [[buffer(5)]],
    device const half* kState [[buffer(6)]], device const half* vState [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    threadgroup half kvblk[32u * 136u];
    threadgroup half vblk[32u * 136u];
    threadgroup int qGrpSh[32];
    threadgroup int kGrpSh[32];
    threadgroup int tgMeta[4];
    qwg_attn_topology_prefill_mma_body<128u, 7u, 136u>(
        q, k, v, groupIds, out, p, kState, vState, kvblk, vblk, qGrpSh, kGrpSh, tgMeta, tid, sgi, tg);
}
