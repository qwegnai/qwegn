// qwattn_topology_prefill_nax.metal — Metal 4 NAX GQA-grouped & Split-K FlashAttention for decision topologies.
#if !defined(QW_DISABLE_NAX)
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "NAX cooperative_tensor kernels require -mmacosx-version-min=26.2 or newer (Apple MPP operand_index ABI)."
#endif
#include "mlx/backend/metal/kernels/steel/defines.h"
#include "mlx/backend/metal/kernels/steel/utils/integral_constant.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"

using namespace metal;
using namespace mlx::steel;

struct QWTopoAttnNAXParams {
    uint qLen;
    uint kvLen;
    uint qOffset;
    uint qHeads;
    uint kvHeads;
    uint headDim;
    uint topologyMode;
    uint stateEndPos;
    uint mediaPrefixLen;
    uint slidingWindow;
    float scale;
    uint gqaTile;      // 1 (BM=64, 4 SGs), 2 (BM=32, 4 SGs), 4 (BM=32, 8 SGs)
    uint splitKVLen;   // 0=single buffer; >0=[0..<splitKVLen) in kState/vState
    uint numSplits;    // 1=single pass; >1=Split-K across kvLen via tg.z
};

METAL_FUNC bool qwg_topo_allow_fast(
    uint qPos, uint kPos, int qg, int kg, constant QWTopoAttnNAXParams& p) {
    const bool valid = (qg >= 0) & (kg >= 0);
    const bool caus = (kPos <= qPos);
    const bool swOk = caus & ((qPos - kPos) < p.slidingWindow);
    const bool m1 = ((qPos < p.stateEndPos) & (kPos < p.stateEndPos)) | caus;
    const bool m3 = (qg == 0) | (kg == 0) | (kg == qg);
    const bool m4 = (p.mediaPrefixLen == 0u) | ((qPos < p.mediaPrefixLen) == (kPos < p.mediaPrefixLen));
    const bool m5 = (kg == 0) | (kg == qg);
    bool res = true;
    res = (p.topologyMode == 0u) ? caus : res;
    res = (p.topologyMode == 1u) ? m1 : res;
    res = (p.topologyMode == 3u) ? m3 : res;
    res = (p.topologyMode == 4u) ? m4 : res;
    res = (p.topologyMode == 5u) ? m5 : res;
    res = (p.slidingWindow > 0u) ? swOk : res;
    return valid & res;
}

METAL_FUNC void qwg_topo_classify_block(
    uint n0, uint tile0Global, uint qMaxGlobal,
    bool allQValid, int minQGrp, int maxQGrp,
    bool allKValid, int kMinValid, int kMaxValid,
    constant QWTopoAttnNAXParams& p,
    thread bool& skipBlock, thread bool& allAllow) {
    skipBlock = false;
    allAllow = false;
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
}

template <uint HDIM, uint HD_LOG2, bool SPLIT_K, bool INT8_QK>
METAL_FUNC void qwg_attn_topology_prefill_nax_body(
    device const half* q, device const half* k, device const half* v,
    device const int* groupIds, device half* outp, device float* partialO,
    device const half* kState, device const half* vState,
    device float* partialM, device float* partialL,
    constant QWTopoAttnNAXParams& p,
    threadgroup half* kvblk, threadgroup int8_t* kvblkI8, threadgroup float* kScale,
    threadgroup half* vblk,
    threadgroup int* qGrpSh, threadgroup int* kGrpSh,
    threadgroup int* tgMeta,
    uint tid, uint sgi, uint3 tg) {
    const uint gqaTile = max(1u, p.gqaTile);
    const uint tptg = (gqaTile == 4u) ? 256u : 128u;
    const uint tileBM = (gqaTile == 1u) ? 64u : 32u;
    const uint headBase = tg.x * gqaTile;
    const uint tile0 = tg.y * tileBM;
    if (headBase >= p.qHeads || tile0 >= p.qLen) return;

    const uint sgiH = (gqaTile == 1u) ? 0u : (sgi >> 1u);
    const uint sgiLocal = (gqaTile == 1u) ? sgi : (sgi & 1u);
    const uint h = min(p.qHeads - 1u, headBase + sgiH);
    const uint rowBase = tile0 + sgiLocal * 16u;
    const uint lane = tid & 31u;

    if (tid < 32u) {
        const uint ql0 = tile0 + lane;
        const uint qp0 = p.qOffset + ql0;
        const int qg0 = (ql0 < p.qLen && qp0 < p.kvLen) ? groupIds[qp0] : -1;
        qGrpSh[lane] = qg0;
        bool anyV = (ql0 < p.qLen) && (qg0 >= 0);
        bool allOk = (ql0 >= p.qLen) || (qg0 >= 0);
        int minG = anyV ? qg0 : 0x7FFFFFFF;
        int maxG = anyV ? qg0 : -1;
        if (tileBM == 64u) {
            const uint ql1 = tile0 + 32u + lane;
            const uint qp1 = p.qOffset + ql1;
            const int qg1 = (ql1 < p.qLen && qp1 < p.kvLen) ? groupIds[qp1] : -1;
            qGrpSh[32u + lane] = qg1;
            const bool v1 = (ql1 < p.qLen) && (qg1 >= 0);
            allOk = allOk && ((ql1 >= p.qLen) || (qg1 >= 0));
            if (v1) {
                anyV = true;
                minG = min(minG, qg1);
                maxG = max(maxG, qg1);
            }
        }
        const bool anyVal = simd_any(anyV);
        const bool allVal = simd_all(allOk);
        const int tileMinG = simd_min(minG);
        const int tileMaxG = simd_max(maxG);
        if (lane == 0u) {
            tgMeta[0] = anyVal ? 0 : 1;
            tgMeta[1] = allVal ? 1 : 0;
            tgMeta[2] = tileMinG;
            tgMeta[3] = tileMaxG;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;
    constexpr short kU = 16;
    constexpr short NQ = short(HDIM) / kU;

    uint kLoopStart = 0u;
    uint kLoopEnd = (tgMeta[0] != 0) ? 0u : p.kvLen;
    if (kLoopEnd > 0u) {
        const uint tile0Global = p.qOffset + tile0;
        const uint qMaxGlobal = p.qOffset + min(p.qLen - 1u, tile0 + tileBM - 1u);
        if (p.slidingWindow > 0u) {
            kLoopEnd = min(p.kvLen, qMaxGlobal + 1u);
            kLoopStart = ((tile0Global + 1u) > p.slidingWindow)
                ? (((tile0Global + 1u - p.slidingWindow) >> 5u) << 5u) : 0u;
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
        if constexpr (SPLIT_K) {
            const uint totalBlks = (kLoopEnd > kLoopStart) ? ((kLoopEnd - kLoopStart + 31u) >> 5u) : 0u;
            const uint nSplits = max(1u, p.numSplits);
            const uint blksPerSplit = (totalBlks + nSplits - 1u) / nSplits;
            const uint sBlk0 = tg.z * blksPerSplit;
            const uint sBlk1 = min(totalBlks, sBlk0 + blksPerSplit);
            const uint sStart = kLoopStart + sBlk0 * 32u;
            const uint sEnd = min(kLoopEnd, kLoopStart + sBlk1 * 32u);
            kLoopStart = sStart;
            kLoopEnd = (sStart < sEnd) ? sEnd : sStart;
        }
    }

    const short validRows = short(clamp(int(p.qLen) - int(rowBase), 0, 16));
    const size_t qRowStride = (size_t)p.qHeads * HDIM;
    const device half* qdev = q + (size_t)min(rowBase, p.qLen - 1u) * qRowStride + (size_t)h * HDIM;
    const float scale2 = p.scale * 1.4426950408889634f;

    NAXTile<half, 1, 1> Qf[INT8_QK ? 1 : NQ];
    NAXTile<int8_t, 1, 1> Qfi8[INT8_QK ? NQ : 1];
    float qScale2[2] = {0.0f, 0.0f};
    if constexpr (INT8_QK) {
        float qmax[2] = {0.0f, 0.0f};
        STEEL_PRAGMA_UNROLL
        for (short id = 0; id < NQ; id++) {
            NAXTile<half, 1, 1> qTmp;
            if (validRows == 16) qTmp.load(qdev + id * kU, int(qRowStride));
            else qTmp.load_safe(qdev + id * kU, int(qRowStride), short2(kU, validRows));
            thread auto& fg = qTmp.frag_at(0, 0);
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 2; i++) {
                const float v0 = max(fabs(float(fg[i * 4 + 0])), fabs(float(fg[i * 4 + 1])));
                const float v1 = max(fabs(float(fg[i * 4 + 2])), fabs(float(fg[i * 4 + 3])));
                qmax[i] = max(qmax[i], max(v0, v1));
            }
        }
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 2; i++) {
            qmax[i] = max(qmax[i], simd_shuffle_xor(qmax[i], ushort(1)));
            qmax[i] = max(qmax[i], simd_shuffle_xor(qmax[i], ushort(8)));
        }
        float qInv[2];
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 2; i++) {
            qScale2[i] = (qmax[i] > 0.0f) ? ((qmax[i] / 127.0f) * scale2) : 0.0f;
            qInv[i] = (qmax[i] > 0.0f) ? (127.0f / qmax[i]) : 0.0f;
        }
        STEEL_PRAGMA_UNROLL
        for (short id = 0; id < NQ; id++) {
            NAXTile<half, 1, 1> qTmp;
            if (validRows == 16) qTmp.load(qdev + id * kU, int(qRowStride));
            else qTmp.load_safe(qdev + id * kU, int(qRowStride), short2(kU, validRows));
            thread auto& src = qTmp.frag_at(0, 0);
            thread auto& dst = Qfi8[id].frag_at(0, 0);
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 2; i++) {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < 4; j++) {
                    dst[i * 4 + j] = int8_t(rint(float(src[i * 4 + j]) * qInv[i]));
                }
            }
        }
    } else {
        STEEL_PRAGMA_UNROLL
        for (short id = 0; id < NQ; id++) {
            if (validRows == 16) Qf[id].load(qdev + id * kU, int(qRowStride));
            else Qf[id].load_safe(qdev + id * kU, int(qRowStride), short2(kU, validRows));
        }
    }

    NAXTile<float, 1, NQ> Otile;
    Otile.clear();
    float mrow[2] = {-1e30f, -1e30f};
    float lrow[2] = {0.0f, 0.0f};
    constexpr uint kVecPerRow = HDIM >> 3u;
    constexpr uint kLoadVec8 = 32u * kVecPerRow;
    constexpr uint kVecShift = HD_LOG2 - 3u;
    constexpr uint kStageStrideI8 = HDIM + 16u;

    for (uint n0 = kLoopStart; n0 < kLoopEnd; n0 += 32u) {
        const uint kp = n0 + lane;
        const int kg = (kp < p.kvLen) ? groupIds[kp] : -1;
        const int kMaxValid = simd_max(kg);
        if (kMaxValid < 0) continue;

        const int kMinRaw = simd_min(kg);
        const int kMinValid = simd_min(kg >= 0 ? kg : 0x7FFFFFFF);
        const bool fullKBlk = (n0 + 32u <= p.kvLen);
        bool skipBlock = false;
        bool allAllow = false;
        qwg_topo_classify_block(
            n0, p.qOffset + tile0, p.qOffset + min(p.qLen - 1u, tile0 + tileBM - 1u),
            tgMeta[1] != 0, tgMeta[2], tgMeta[3],
            fullKBlk && (kMinRaw >= 0), kMinValid, kMaxValid, p, skipBlock, allAllow);
        if (skipBlock) continue;

        if (!allAllow && tid < 32u) kGrpSh[lane] = kg;

        const uint gqaRatio = max(1u, p.qHeads / max(1u, p.kvHeads));
        const uint kvHead = min(p.kvHeads - 1u, headBase / gqaRatio);
        const size_t kvRowStride = (size_t)p.kvHeads * HDIM;
        const size_t kvHeadOff = (size_t)kvHead * HDIM;
        STEEL_PRAGMA_NO_UNROLL
        for (uint e = tid; e < kLoadVec8; e += tptg) {
            const uint kr = e >> kVecShift;
            const uint laneInRow = e & (kVecPerRow - 1u);
            const uint dim0 = laneInRow << 3u;
            const uint kPos = n0 + kr;
            const uint ob = kr * HDIM + dim0;
            half4 kh0 = half4(0.0h), kh1 = half4(0.0h);
            if (fullKBlk || kPos < p.kvLen) {
                const bool inS = (p.splitKVLen > 0u) && (kPos < p.splitKVLen);
                const size_t off = (size_t)(inS ? kPos : (kPos - p.splitKVLen)) * kvRowStride + kvHeadOff + dim0;
                device const half* sk = (inS ? kState : k) + off;
                device const half* sv = (inS ? vState : v) + off;
                kh0 = *(device const half4*)sk;
                kh1 = *(device const half4*)(sk + 4u);
                *(threadgroup half4*)(vblk + ob)      = *(device const half4*)sv;
                *(threadgroup half4*)(vblk + ob + 4u) = *(device const half4*)(sv + 4u);
            } else {
                *(threadgroup half4*)(vblk + ob)      = half4(0.0h);
                *(threadgroup half4*)(vblk + ob + 4u) = half4(0.0h);
            }
            if constexpr (INT8_QK) {
                float amax = max(
                    max(max(fabs(float(kh0.x)), fabs(float(kh0.y))), max(fabs(float(kh0.z)), fabs(float(kh0.w)))),
                    max(max(fabs(float(kh1.x)), fabs(float(kh1.y))), max(fabs(float(kh1.z)), fabs(float(kh1.w)))));
                for (uint off = kVecPerRow >> 1u; off > 0u; off >>= 1u) {
                    amax = fmax(amax, simd_shuffle_xor(amax, ushort(off)));
                }
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const char4 q0 = char4(char(int(rint(float(kh0.x) * inv))), char(int(rint(float(kh0.y) * inv))),
                                       char(int(rint(float(kh0.z) * inv))), char(int(rint(float(kh0.w) * inv))));
                const char4 q1 = char4(char(int(rint(float(kh1.x) * inv))), char(int(rint(float(kh1.y) * inv))),
                                       char(int(rint(float(kh1.z) * inv))), char(int(rint(float(kh1.w) * inv))));
                const uint obI8 = kr * kStageStrideI8 + dim0;
                *(threadgroup char4*)(kvblkI8 + obI8)      = q0;
                *(threadgroup char4*)(kvblkI8 + obI8 + 4u) = q1;
                if (laneInRow == 0u) kScale[kr] = amax / 127.0f;
            } else {
                *(threadgroup half4*)(kvblk + ob)      = kh0;
                *(threadgroup half4*)(kvblk + ob + 4u) = kh1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        NAXTile<float, 1, 2> Stile;
        if constexpr (INT8_QK) {
            NAXTile<int32_t, 1, 2> Stile_i32;
            Stile_i32.clear();
            STEEL_PRAGMA_UNROLL
            for (short id = 0; id < NQ; id++) {
                NAXTile<int8_t, 2, 1> Kt;
                Kt.template load<int8_t, int(kStageStrideI8), 1>(kvblkI8 + id * kU);
                BaseNAXFrag::mma(Stile_i32.frag_at(0, 0), Stile_i32.frag_at(0, 1),
                                 Qfi8[id].frag_at(0, 0), metal::false_type{},
                                 Kt.frag_at(0, 0), Kt.frag_at(1, 0), metal::true_type{});
            }
            STEEL_PRAGMA_UNROLL
            for (short ik = 0; ik < 2; ik++) {
                const uint kColBase = uint(ik * kU) + uint(sn);
                const float4 ks = *(const threadgroup float4*)(kScale + kColBase);
                thread auto& ifg = Stile_i32.frag_at(0, ik);
                thread auto& fg = Stile.frag_at(0, ik);
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < 2; i++) {
                    const float qs = qScale2[i];
                    fg[i * 4 + 0] = float(ifg[i * 4 + 0]) * (qs * ks.x);
                    fg[i * 4 + 1] = float(ifg[i * 4 + 1]) * (qs * ks.y);
                    fg[i * 4 + 2] = float(ifg[i * 4 + 2]) * (qs * ks.z);
                    fg[i * 4 + 3] = float(ifg[i * 4 + 3]) * (qs * ks.w);
                }
            }
            if (!allAllow) {
                const uint rr0 = rowBase + uint(sm);
                const uint rr1 = rr0 + 8u;
                const int qg0 = (rr0 < p.qLen) ? qGrpSh[rr0 - tile0] : -1;
                const int qg1 = (rr1 < p.qLen) ? qGrpSh[rr1 - tile0] : -1;
                uint m0 = 0u, m1 = 0u;
                STEEL_PRAGMA_NO_UNROLL
                for (uint b = 0u; b < 8u; ++b) {
                    const uint cBase = ((b >> 2u) * uint(kU)) + uint(sn) + (b & 3u);
                    const uint cc = n0 + cBase;
                    const int kgE = (cc < p.kvLen) ? kGrpSh[cBase] : -1;
                    if (qwg_topo_allow_fast(p.qOffset + rr0, cc, qg0, kgE, p)) m0 |= (1u << b);
                    if (qwg_topo_allow_fast(p.qOffset + rr1, cc, qg1, kgE, p)) m1 |= (1u << b);
                }
                STEEL_PRAGMA_UNROLL
                for (short ik = 0; ik < 2; ik++) {
                    thread auto& fg = Stile.frag_at(0, ik);
                    const uint sh = uint(ik * 4);
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < 4; j++) {
                        if ((m0 & (1u << (sh + uint(j)))) == 0u) fg[j] = -1e30f;
                        if ((m1 & (1u << (sh + uint(j)))) == 0u) fg[4 + j] = -1e30f;
                    }
                }
            }
        } else {
            Stile.clear();
            STEEL_PRAGMA_UNROLL
            for (short id = 0; id < NQ; id++) {
                NAXTile<half, 2, 1> Kt;
                Kt.template load<half, int(HDIM), 1>(kvblk + id * kU);
                BaseNAXFrag::mma(Stile.frag_at(0, 0), Stile.frag_at(0, 1),
                                 Qf[id].frag_at(0, 0), metal::false_type{},
                                 Kt.frag_at(0, 0), Kt.frag_at(1, 0), metal::true_type{});
            }

            if (allAllow) {
                STEEL_PRAGMA_UNROLL
                for (short ik = 0; ik < 2; ik++) {
                    thread auto& fg = Stile.frag_at(0, ik);
                    STEEL_PRAGMA_UNROLL
                    for (short loc = 0; loc < BaseNAXFrag::kElemsPerFrag; loc++) fg[loc] *= scale2;
                }
            } else {
                const uint rr0 = rowBase + uint(sm);
                const uint rr1 = rr0 + 8u;
                const int qg0 = (rr0 < p.qLen) ? qGrpSh[rr0 - tile0] : -1;
                const int qg1 = (rr1 < p.qLen) ? qGrpSh[rr1 - tile0] : -1;
                STEEL_PRAGMA_UNROLL
                for (short ik = 0; ik < 2; ik++) {
                    thread auto& fg = Stile.frag_at(0, ik);
                    const uint cBase = uint(ik * kU) + uint(sn);
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < 4; j++) {
                        const uint cc = n0 + cBase + uint(j);
                        const int kgE = (cc < p.kvLen) ? kGrpSh[cBase + uint(j)] : -1;
                        fg[j]     = qwg_topo_allow_fast(p.qOffset + rr0, cc, qg0, kgE, p) ? (fg[j]     * scale2) : -1e30f;
                        fg[4 + j] = qwg_topo_allow_fast(p.qOffset + rr1, cc, qg1, kgE, p) ? (fg[4 + j] * scale2) : -1e30f;
                    }
                }
            }
        }

        float mnew[2] = {mrow[0], mrow[1]};
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < 2; ik++) {
            thread auto& fg = Stile.frag_at(0, ik);
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < BaseNAXFrag::kElemRows; i++) {
                float mv = max(max(fg[i * 4 + 0], fg[i * 4 + 1]), max(fg[i * 4 + 2], fg[i * 4 + 3]));
                mnew[i] = max(mnew[i], mv);
            }
        }
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 2; i++) {
            mnew[i] = max(mnew[i], simd_shuffle_xor(mnew[i], ushort(1)));
            mnew[i] = max(mnew[i], simd_shuffle_xor(mnew[i], ushort(8)));
        }

        NAXTile<half, 1, 2> Pt;
        float psum[2] = {0.0f, 0.0f};
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < 2; ik++) {
            thread auto& sf = Stile.frag_at(0, ik);
            thread auto& pf = Pt.frag_at(0, ik);
            STEEL_PRAGMA_UNROLL
            for (short loc = 0; loc < BaseNAXFrag::kElemsPerFrag; loc++) {
                const short i = loc >> 2;
                const float x = (allAllow || (sf[loc] > -1e29f && mnew[i] > -1e29f))
                    ? fast::exp2(sf[loc] - mnew[i]) : 0.0f;
                pf[loc] = half(x);
                psum[i] += x;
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
                for (short d = 0; d < NQ; d++) {
                    thread auto& ofg = Otile.frag_at(0, d);
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < 4; j++) ofg[i * 4 + j] *= corr;
                }
            }
            mrow[i] = mnew[i];
        }

        constexpr short NPAIRS = NQ / 2;
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < 2; ik++) {
            STEEL_PRAGMA_UNROLL
            for (short pair = 0; pair < NPAIRS; pair++) {
                NAXTile<half, 1, 2> Vt;
                Vt.template load<half, int(HDIM), 1>(vblk + uint(ik * kU) * HDIM + pair * (2 * kU));
                BaseNAXFrag::mma(Otile.frag_at(0, 2 * pair), Otile.frag_at(0, 2 * pair + 1),
                                 Pt.frag_at(0, ik), metal::false_type{},
                                 Vt.frag_at(0, 0), Vt.frag_at(0, 1), metal::false_type{});
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if ((headBase + sgiH) < p.qHeads && rowBase < p.qLen) {
        if constexpr (SPLIT_K) {
            const size_t splitOutBase = (size_t)tg.z * p.qLen * p.qHeads * HDIM;
            const size_t splitMLBase = (size_t)tg.z * p.qLen * p.qHeads;
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 2; i++) {
                const uint rr = rowBase + uint(sm) + uint(i) * 8u;
                if (rr < p.qLen) {
                    const bool validQ = (qGrpSh[rr - tile0] >= 0);
                    device float* dstRow = partialO + splitOutBase + ((size_t)rr * p.qHeads + h) * HDIM;
                    STEEL_PRAGMA_UNROLL
                    for (short d = 0; d < NQ; d++) {
                        thread auto& fg = Otile.frag_at(0, d);
                        *(device float4*)(dstRow + uint(d * kU) + uint(sn)) = validQ
                            ? float4(fg[i * 4 + 0], fg[i * 4 + 1], fg[i * 4 + 2], fg[i * 4 + 3])
                            : float4(0.0f);
                    }
                    if (sn == 0) {
                        const size_t mlIdx = splitMLBase + (size_t)rr * p.qHeads + h;
                        partialM[mlIdx] = validQ ? mrow[i] : -1e30f;
                        partialL[mlIdx] = validQ ? lrow[i] : 0.0f;
                    }
                }
            }
        } else {
            float rcp[2];
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 2; i++) rcp[i] = (lrow[i] > 0.0f) ? (1.0f / lrow[i]) : 0.0f;
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 2; i++) {
                const uint rr = rowBase + uint(sm) + uint(i) * 8u;
                if (rr < p.qLen) {
                    const bool validQ = (qGrpSh[rr - tile0] >= 0);
                    const float s = validQ ? rcp[i] : 0.0f;
                    device half* dstRow = outp + ((size_t)rr * p.qHeads + h) * HDIM;
                    STEEL_PRAGMA_UNROLL
                    for (short d = 0; d < NQ; d++) {
                        thread auto& fg = Otile.frag_at(0, d);
                        *(device half4*)(dstRow + uint(d * kU) + uint(sn)) = half4(
                            half(fg[i * 4 + 0] * s), half(fg[i * 4 + 1] * s),
                            half(fg[i * 4 + 2] * s), half(fg[i * 4 + 3] * s));
                    }
                }
            }
        }
    }
}

kernel void qwg_attn_topology_prefill_nax_d64(
    device const half* q [[buffer(0)]], device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]], device const int* groupIds [[buffer(3)]],
    device half* outp [[buffer(4)]], constant QWTopoAttnNAXParams& p [[buffer(5)]],
    device const half* kState [[buffer(6)]], device const half* vState [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    threadgroup half kvblk[32u * 64u];
    threadgroup half vblk[32u * 64u];
    threadgroup int qGrpSh[64];
    threadgroup int kGrpSh[32];
    threadgroup int tgMeta[4];
    qwg_attn_topology_prefill_nax_body<64u, 6u, false, false>(
        q, k, v, groupIds, outp, nullptr, kState, vState, nullptr, nullptr,
        p, kvblk, nullptr, nullptr, vblk, qGrpSh, kGrpSh, tgMeta, tid, sgi, tg);
}

kernel void qwg_attn_topology_prefill_nax_d128(
    device const half* q [[buffer(0)]], device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]], device const int* groupIds [[buffer(3)]],
    device half* outp [[buffer(4)]], constant QWTopoAttnNAXParams& p [[buffer(5)]],
    device const half* kState [[buffer(6)]], device const half* vState [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    threadgroup half kvblk[32u * 128u];
    threadgroup half vblk[32u * 128u];
    threadgroup int qGrpSh[64];
    threadgroup int kGrpSh[32];
    threadgroup int tgMeta[4];
    qwg_attn_topology_prefill_nax_body<128u, 7u, false, false>(
        q, k, v, groupIds, outp, nullptr, kState, vState, nullptr, nullptr,
        p, kvblk, nullptr, nullptr, vblk, qGrpSh, kGrpSh, tgMeta, tid, sgi, tg);
}

kernel void qwg_attn_topology_prefill_i8_nax_d64(
    device const half* q [[buffer(0)]], device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]], device const int* groupIds [[buffer(3)]],
    device half* outp [[buffer(4)]], constant QWTopoAttnNAXParams& p [[buffer(5)]],
    device const half* kState [[buffer(6)]], device const half* vState [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    threadgroup int8_t kvblkI8[32u * 80u];
    threadgroup float kScale[32];
    threadgroup half vblk[32u * 64u];
    threadgroup int qGrpSh[64];
    threadgroup int kGrpSh[32];
    threadgroup int tgMeta[4];
    qwg_attn_topology_prefill_nax_body<64u, 6u, false, true>(
        q, k, v, groupIds, outp, nullptr, kState, vState, nullptr, nullptr,
        p, nullptr, kvblkI8, kScale, vblk, qGrpSh, kGrpSh, tgMeta, tid, sgi, tg);
}

kernel void qwg_attn_topology_prefill_i8_nax_d128(
    device const half* q [[buffer(0)]], device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]], device const int* groupIds [[buffer(3)]],
    device half* outp [[buffer(4)]], constant QWTopoAttnNAXParams& p [[buffer(5)]],
    device const half* kState [[buffer(6)]], device const half* vState [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    threadgroup int8_t kvblkI8[32u * 144u];
    threadgroup float kScale[32];
    threadgroup half vblk[32u * 128u];
    threadgroup int qGrpSh[64];
    threadgroup int kGrpSh[32];
    threadgroup int tgMeta[4];
    qwg_attn_topology_prefill_nax_body<128u, 7u, false, true>(
        q, k, v, groupIds, outp, nullptr, kState, vState, nullptr, nullptr,
        p, nullptr, kvblkI8, kScale, vblk, qGrpSh, kGrpSh, tgMeta, tid, sgi, tg);
}

kernel void qwg_attn_topology_prefill_splitk_nax_d64(
    device const half* q [[buffer(0)]], device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]], device const int* groupIds [[buffer(3)]],
    device float* partialO [[buffer(4)]], constant QWTopoAttnNAXParams& p [[buffer(5)]],
    device const half* kState [[buffer(6)]], device const half* vState [[buffer(7)]],
    device float* partialM [[buffer(8)]], device float* partialL [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    threadgroup half kvblk[32u * 64u];
    threadgroup half vblk[32u * 64u];
    threadgroup int qGrpSh[64];
    threadgroup int kGrpSh[32];
    threadgroup int tgMeta[4];
    qwg_attn_topology_prefill_nax_body<64u, 6u, true, false>(
        q, k, v, groupIds, nullptr, partialO, kState, vState, partialM, partialL,
        p, kvblk, nullptr, nullptr, vblk, qGrpSh, kGrpSh, tgMeta, tid, sgi, tg);
}

kernel void qwg_attn_topology_prefill_splitk_nax_d128(
    device const half* q [[buffer(0)]], device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]], device const int* groupIds [[buffer(3)]],
    device float* partialO [[buffer(4)]], constant QWTopoAttnNAXParams& p [[buffer(5)]],
    device const half* kState [[buffer(6)]], device const half* vState [[buffer(7)]],
    device float* partialM [[buffer(8)]], device float* partialL [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    threadgroup half kvblk[32u * 128u];
    threadgroup half vblk[32u * 128u];
    threadgroup int qGrpSh[64];
    threadgroup int kGrpSh[32];
    threadgroup int tgMeta[4];
    qwg_attn_topology_prefill_nax_body<128u, 7u, true, false>(
        q, k, v, groupIds, nullptr, partialO, kState, vState, partialM, partialL,
        p, kvblk, nullptr, nullptr, vblk, qGrpSh, kGrpSh, tgMeta, tid, sgi, tg);
}

kernel void qwg_attn_topology_prefill_splitk_i8_nax_d64(
    device const half* q [[buffer(0)]], device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]], device const int* groupIds [[buffer(3)]],
    device float* partialO [[buffer(4)]], constant QWTopoAttnNAXParams& p [[buffer(5)]],
    device const half* kState [[buffer(6)]], device const half* vState [[buffer(7)]],
    device float* partialM [[buffer(8)]], device float* partialL [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    threadgroup int8_t kvblkI8[32u * 80u];
    threadgroup float kScale[32];
    threadgroup half vblk[32u * 64u];
    threadgroup int qGrpSh[64];
    threadgroup int kGrpSh[32];
    threadgroup int tgMeta[4];
    qwg_attn_topology_prefill_nax_body<64u, 6u, true, true>(
        q, k, v, groupIds, nullptr, partialO, kState, vState, partialM, partialL,
        p, nullptr, kvblkI8, kScale, vblk, qGrpSh, kGrpSh, tgMeta, tid, sgi, tg);
}

kernel void qwg_attn_topology_prefill_splitk_i8_nax_d128(
    device const half* q [[buffer(0)]], device const half* k [[buffer(1)]],
    device const half* v [[buffer(2)]], device const int* groupIds [[buffer(3)]],
    device float* partialO [[buffer(4)]], constant QWTopoAttnNAXParams& p [[buffer(5)]],
    device const half* kState [[buffer(6)]], device const half* vState [[buffer(7)]],
    device float* partialM [[buffer(8)]], device float* partialL [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    threadgroup int8_t kvblkI8[32u * 144u];
    threadgroup float kScale[32];
    threadgroup half vblk[32u * 128u];
    threadgroup int qGrpSh[64];
    threadgroup int kGrpSh[32];
    threadgroup int tgMeta[4];
    qwg_attn_topology_prefill_nax_body<128u, 7u, true, true>(
        q, k, v, groupIds, nullptr, partialO, kState, vState, partialM, partialL,
        p, nullptr, kvblkI8, kScale, vblk, qGrpSh, kGrpSh, tgMeta, tid, sgi, tg);
}
#endif // !defined(QW_DISABLE_NAX)
