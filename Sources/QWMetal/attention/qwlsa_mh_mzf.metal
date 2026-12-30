// qwlsa_mh_mzf.metal — Apple10 Metal 4 NAX & Metal 3.2 simdgroup_half8x8 MMA Polar-LM4 scorers
// for Multi-Head Direct LSA (18,576 B <= 19,114 B = 3 TGs/core, 0 B spill, 256 items/TG).

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "../include/qwlsa_mh_common.metalh"
#if !defined(QW_DISABLE_NAX)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "Metal 4 NAX MH-LSA scorers require -mmacosx-version-min=26.2 or newer (Law 29)."
#endif
#include "mlx/backend/metal/kernels/steel/defines.h"
#include "mlx/backend/metal/kernels/steel/utils/integral_constant.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#endif
using namespace metal;

METAL_FUNC void lsa_mh_mzf_merge_lse(thread float& mA, thread float& sA, float mB, float sB) {
    if (sB <= 0.0f) return;
    if (sA <= 0.0f) { mA = mB; sA = sB; return; }
    const float nm = max(mA, mB);
    sA = sA * exp(mA - nm) + sB * exp(mB - nm);
    mA = nm;
}

METAL_FUNC uint lsa_mh_mzf_resolve_blk(uint item,
                                       uint stageMode,
                                       uint shFineCnt,
                                       uint middleEnd0,
                                       uint uBase,
                                       uint fineStride,
                                       device const uint* fineCandIdx) {
    if (stageMode != 2u) return item;
    if (item < shFineCnt) return fineCandIdx[uint64_t(uBase) * fineStride + item];
    if (item == shFineCnt) return 0u;
    return middleEnd0 + (item - shFineCnt - 1u);
}

// 1. Universal M1-M4 Metal 3.2 simdgroup_half8x8 Polar-LM4 MH-LSA scorer (BM=16 x BN=32 x 8 waves = 256 items/TG).
// Grid: ((maxItems + 255) / 256, (T + bqTile - 1) / bqTile, 1), Threadgroup: (128, 1, 1).
kernel void qwg_lsa_mh_mzf_score_heads_mma_lm4(
    device const half*       qIdx          [[buffer(0)]],
    device const uchar*      keyPool       [[buffer(1)]],
    device const uint*       fineCandIdx   [[buffer(2)]],
    device const uint*       fineCandCount [[buffer(3)]],
    device half*             mhHeadScores  [[buffer(4)]],
    device float2*           mhTGStats     [[buffer(5)]],
    constant LSAMHSelParams& p             [[buffer(6)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BN = 32u, KSTRIDE = 68u, QSTRIDE = 68u;
    const uint uBase = tg.y * p.bqTile;
    const uint rawSliceDim = p.sliceDim & 0x1FFu;
    if (uBase >= p.T || rawSliceDim < 32u || rawSliceDim > 256u || (rawSliceDim & 31u) != 0u) return;
    const uint uCnt = min(p.bqTile, p.T - uBase);

    threadgroup LSAMHGeom gArr[4];
    threadgroup uint      shFineCnt;
    threadgroup uint      shBlk[BN];
    alignas(16) threadgroup half  shK[BN * KSTRIDE];
    alignas(16) threadgroup union {
        half  shQ[16u * QSTRIDE];
        float shS[4u * 128u];
    } tgScratch;
    threadgroup float2 sgTileStat[4][16];

    if (tid < uCnt) gArr[tid] = lsa_mh_geom(p, uBase + tid);
    if (p.stageMode == 2u && tid == 0u) shFineCnt = fineCandCount[uBase];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint itemLim[4] = {0u, 0u, 0u, 0u};
    uint maxItemLim = 0u;
    const uint fCnt = (p.stageMode == 2u) ? shFineCnt : 0u;
    #pragma nounroll
    for (uint qb = 0u; qb < uCnt; ++qb) {
        if (gArr[qb].isSparse == 0u) continue;
        itemLim[qb] = (p.stageMode == 0u) ? gArr[qb].totalBlocks
                    : ((p.stageMode == 1u) ? gArr[qb].totalCoarse : (fCnt + 1u + p.windowBlocks));
        maxItemLim = max(maxItemLim, itemLim[qb]);
    }
    const uint tileItem0 = tg.x * 256u;
    if (tileItem0 >= maxItemLim) return;

    const uint gPerKV = p.qHeads / p.kvHeads;
    const uint totalRowsPerKV = uCnt * gPerKV;
    const uint sPairs = rawSliceDim >> 1u;
    const float scaleInv = rsqrt(float(rawSliceDim));
    const uint fineStride = p.coarseCap * 4u;
    const uint rLane = lane >> 3u, kLoc = lane & 7u;

    #pragma nounroll
    for (uint g = 0u; g < p.kvHeads; ++g) {
        #pragma nounroll
        for (uint rBase = 0u; rBase < totalRowsPerKV; rBase += 16u) {
            const uint rCnt = min(16u, totalRowsPerKV - rBase);
            float myM[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
            float myS[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (uint wave = 0u; wave < 8u; ++wave) {
                const uint waveItem0 = tileItem0 + wave * BN;
                if (waveItem0 >= maxItemLim) break;
                const uint validN = min(BN, maxItemLim - waveItem0);
                if (tid < BN) {
                    shBlk[tid] = (tid < validN)
                        ? lsa_mh_mzf_resolve_blk(waveItem0 + tid, p.stageMode, fCnt, gArr[0].middleEnd,
                                                 uBase, fineStride, fineCandIdx)
                        : 0u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint kBase = sg * 8u;
                const bool sgActive = (kBase < validN);
                simdgroup_float8x8 acc0(0.0f), acc1(0.0f);

                for (uint d64 = 0u; d64 < rawSliceDim; d64 += 64u) {
                    const uint dRem = min(64u, rawSliceDim - d64);
                    const uint q4Lim = dRem >> 5u;
                    #pragma nounroll
                    for (uint i = tid; i < BN * 2u; i += 128u) {
                        const uint kIdx = i >> 1u, q4Idx = i & 1u, c32 = q4Idx * 32u;
                        threadgroup half* dst = shK + kIdx * KSTRIDE + c32;
                        if (kIdx < validN && q4Idx < q4Lim) {
                            device const uchar* blkPtr = keyPool + uint64_t(shBlk[kIdx]) * p.pooledRowBytes;
                            const half rms = ((device const half*)blkPtr)[g];
                            const uint4 p4 = *((device const uint4*)(blkPtr + p.pooledMetaBytes + g * sPairs + (d64 >> 1u)) + q4Idx);
                            #pragma nounroll
                            for (uint w = 0u; w < 4u; ++w) {
                                qw_mzf_unpack_lm4_8(p4[w], rms, dst + w * 8u);
                            }
                        } else {
                            #pragma unroll
                            for (uint z = 0u; z < 8u; ++z) *((threadgroup half4*)dst + z) = half4(0.0h);
                        }
                    }
                    for (uint idx = tid; idx < 16u * 16u; idx += 128u) {
                        const uint r = idx >> 4u, c4 = (idx & 15u) * 4u;
                        half4 qv = half4(0.0h);
                        if (r < rCnt && c4 < dRem) {
                            const uint rq = rBase + r;
                            const uint qb = rq / gPerKV, sub = rq - qb * gPerKV;
                            if (gArr[qb].isSparse != 0u) {
                                const uint qh = g * gPerKV + sub;
                                qv = *(device const half4*)(qIdx + uint64_t(gArr[qb].qRow) * p.qIndexStride + qh * rawSliceDim + d64 + c4);
                            }
                        }
                        *(threadgroup half4*)(tgScratch.shQ + r * QSTRIDE + c4) = qv;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (sgActive) {
                        threadgroup const half* sgK = shK + kBase * KSTRIDE;
                        const uint nD8 = dRem >> 3u;
                        for (uint d = 0u; d < nD8; ++d) {
                            simdgroup_half8x8 kf, qf;
                            simdgroup_load(kf, sgK + d * 8u, KSTRIDE, ulong2(0, 0), true);
                            simdgroup_load(qf, tgScratch.shQ + 0u * QSTRIDE + d * 8u, QSTRIDE);
                            simdgroup_multiply_accumulate(acc0, qf, kf, acc0);
                            if (rCnt > 8u) {
                                simdgroup_load(qf, tgScratch.shQ + 8u * QSTRIDE + d * 8u, QSTRIDE);
                                simdgroup_multiply_accumulate(acc1, qf, kf, acc1);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (sgActive) {
                    threadgroup float* s = tgScratch.shS + sg * 128u;
                    simdgroup_store(acc0, s + 0u, 8u);
                    if (rCnt > 8u) simdgroup_store(acc1, s + 64u, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    const uint item = waveItem0 + kBase + kLoc;
                    if (kBase + kLoc < validN) {
                        #pragma unroll
                        for (uint grp = 0u; grp < 4u; ++grp) {
                            const uint r = grp * 4u + rLane;
                            if (r < rCnt) {
                                const uint rq = rBase + r;
                                const uint qb = rq / gPerKV, sub = rq - qb * gPerKV;
                                if (gArr[qb].isSparse != 0u && item < itemLim[qb]) {
                                    const uint qh = g * gPerKV + sub;
                                    const half scH = half(clamp(s[r * 8u + kLoc] * scaleInv, -60000.0f, 60000.0f));
                                    const float sf = float(scH);
                                    const float oldM = myM[grp];
                                    const float newM = max(oldM, sf);
                                    myS[grp] = (oldM > -1e20f ? myS[grp] * exp(oldM - newM) : 0.0f) + exp(sf - newM);
                                    myM[grp] = newM;

                                    uint writeIdx = 0u;
                                    bool doWrite = false;
                                    if (p.stageMode == 0u) {
                                        if (item >= 1u && item < gArr[qb].middleEnd) { writeIdx = item - 1u; doWrite = true; }
                                    } else if (p.stageMode == 1u) {
                                        if (item < gArr[qb].numCoarseMid) { writeIdx = item; doWrite = true; }
                                    } else {
                                        if (item < fCnt) { writeIdx = item; doWrite = true; }
                                    }
                                    if (doWrite) {
                                        mhHeadScores[(uint64_t(uBase + qb) * p.headScoreStride + writeIdx) * p.qHeads + qh] = scH;
                                    }
                                }
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Reduce across the 8 key lanes (kLoc = lane & 7) inside each simdgroup, then across 4 simdgroups.
            #pragma unroll
            for (uint grp = 0u; grp < 4u; ++grp) {
                #pragma unroll
                for (ushort sh = 1u; sh <= 4u; sh <<= 1u) {
                    const float oM = simd_shuffle_xor(myM[grp], sh);
                    const float oS = simd_shuffle_xor(myS[grp], sh);
                    lsa_mh_mzf_merge_lse(myM[grp], myS[grp], oM, oS);
                }
                if (kLoc == 0u) sgTileStat[sg][grp * 4u + rLane] = float2(myM[grp], myS[grp]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < rCnt) {
                const uint rq = rBase + tid;
                const uint qb = rq / gPerKV, sub = rq - qb * gPerKV;
                if (gArr[qb].isSparse != 0u) {
                    float tileM = -1e30f, tileS = 0.0f;
                    for (uint s = 0u; s < 4u; ++s) {
                        const float2 st = sgTileStat[s][tid];
                        lsa_mh_mzf_merge_lse(tileM, tileS, st.x, st.y);
                    }
                    const uint qh = g * gPerKV + sub;
                    mhTGStats[(uint64_t(uBase + qb) * p.qHeads + qh) * p.scoreTilesX + tg.x] = float2(tileM, tileS);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#if !defined(QW_DISABLE_NAX)
using namespace mlx::steel;
typedef BaseNAXFrag::dtype_frag_t<half>  lsa_mh_nax_hfrag;
typedef BaseNAXFrag::dtype_frag_t<float> lsa_mh_nax_ffrag;

METAL_FUNC void lsa_mh_nax_commit_score(
    float rawScore, float scaleInv, uint item, uint fCnt, uint qb, uint qh,
    uint uBase, uint middleEnd, uint numCoarseMid,
    constant LSAMHSelParams& p, device half* mhHeadScores,
    thread float& myM, thread float& myS
) {
    const half scH = half(clamp(rawScore * scaleInv, -60000.0f, 60000.0f));
    const float sf = float(scH);
    const float nm = max(myM, sf);
    myS = (myM > -1e20f ? myS * exp(myM - nm) : 0.0f) + exp(sf - nm);
    myM = nm;
    uint wIdx = 0u; bool doW = false;
    if (p.stageMode == 0u) {
        if (item >= 1u && item < middleEnd) { wIdx = item - 1u; doW = true; }
    } else if (p.stageMode == 1u) {
        if (item < numCoarseMid) { wIdx = item; doW = true; }
    } else if (item < fCnt) { wIdx = item; doW = true; }
    if (doW) {
        mhHeadScores[(uint64_t(uBase + qb) * p.headScoreStride + wIdx) * p.qHeads + qh] = scH;
    }
}

// 2. Apple10 Metal 4 NAX Polar-LM4 MH-LSA scorer (BM=16 x BN=128 x 2 waves = 256 items/TG,
//    18,576 B <= 19,114 B = 3 TGs/core, 0 B spill, 100% 4-SG active even at T=1 decode).
// Grid: ((maxItems + 255) / 256, (T + bqTile - 1) / bqTile, 1), Threadgroup: (128, 1, 1).
kernel void qwg_lsa_mh_mzf_score_heads_nax_lm4(
    device const half*       qIdx          [[buffer(0)]],
    device const uchar*      keyPool       [[buffer(1)]],
    device const uint*       fineCandIdx   [[buffer(2)]],
    device const uint*       fineCandCount [[buffer(3)]],
    device half*             mhHeadScores  [[buffer(4)]],
    device float2*           mhTGStats     [[buffer(5)]],
    constant LSAMHSelParams& p             [[buffer(6)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  sg  [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BN = 128u, KSTRIDE = 68u;
    const uint uBase = tg.y * p.bqTile;
    const uint rawSliceDim = p.sliceDim & 0x1FFu;
    if (uBase >= p.T || rawSliceDim < 32u || rawSliceDim > 256u || (rawSliceDim & 31u) != 0u) return;
    const uint uCnt = min(p.bqTile, p.T - uBase);

    threadgroup LSAMHGeom gArr[4];
    threadgroup uint      shFineCnt;
    threadgroup uint      shBlk[BN];
    alignas(16) threadgroup half shK[BN * KSTRIDE];
    threadgroup float2    sgTileStat[4][16];

    if (tid < uCnt) gArr[tid] = lsa_mh_geom(p, uBase + tid);
    if (p.stageMode == 2u && tid == 0u) shFineCnt = fineCandCount[uBase];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint itemLim[4] = {0u, 0u, 0u, 0u};
    uint maxItemLim = 0u;
    const uint fCnt = (p.stageMode == 2u) ? shFineCnt : 0u;
    #pragma nounroll
    for (uint qb = 0u; qb < uCnt; ++qb) {
        if (gArr[qb].isSparse == 0u) continue;
        itemLim[qb] = (p.stageMode == 0u) ? gArr[qb].totalBlocks
                    : ((p.stageMode == 1u) ? gArr[qb].totalCoarse : (fCnt + 1u + p.windowBlocks));
        maxItemLim = max(maxItemLim, itemLim[qb]);
    }
    const uint tileItem0 = tg.x * 256u;
    if (tileItem0 >= maxItemLim) return;

    const uint gPerKV = p.qHeads / p.kvHeads;
    const uint totalRowsPerKV = uCnt * gPerKV;
    const uint sPairs = rawSliceDim >> 1u;
    const float scaleInv = rsqrt(float(rawSliceDim));
    const uint fineStride = p.coarseCap * 4u;
    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;
    const uint kCol0 = sg * 32u;
    threadgroup const half* shKSub = shK + kCol0 * KSTRIDE;

    #pragma nounroll
    for (uint g = 0u; g < p.kvHeads; ++g) {
        #pragma nounroll
        for (uint rBase = 0u; rBase < totalRowsPerKV; rBase += 16u) {
            const uint rCnt = min(16u, totalRowsPerKV - rBase);
            const uint rLo = rBase + uint(sm);
            const uint rHi = rBase + uint(sm + 8);
            const uint qbLo = (uint(sm) < rCnt) ? (rLo / gPerKV) : 0u;
            const uint qhLo = (uint(sm) < rCnt) ? (g * gPerKV + (rLo - qbLo * gPerKV)) : 0u;
            const bool actLo = (uint(sm) < rCnt) && (gArr[qbLo].isSparse != 0u);
            const uint qbHi = (uint(sm + 8) < rCnt) ? (rHi / gPerKV) : 0u;
            const uint qhHi = (uint(sm + 8) < rCnt) ? (g * gPerKV + (rHi - qbHi * gPerKV)) : 0u;
            const bool actHi = (uint(sm + 8) < rCnt) && (gArr[qbHi].isSparse != 0u);
            device const half* qpLo = actLo ? (qIdx + uint64_t(gArr[qbLo].qRow) * p.qIndexStride + qhLo * rawSliceDim) : qIdx;
            device const half* qpHi = actHi ? (qIdx + uint64_t(gArr[qbHi].qRow) * p.qIndexStride + qhHi * rawSliceDim) : qIdx;

            float myM0 = -1e30f, myS0 = 0.0f;
            float myM1 = -1e30f, myS1 = 0.0f;

            #pragma nounroll
            for (uint wave = 0u; wave < 2u; ++wave) {
                const uint waveItem0 = tileItem0 + wave * BN;
                if (waveItem0 >= maxItemLim) break;
                const uint validN = min(BN, maxItemLim - waveItem0);
                shBlk[tid] = (tid < validN)
                    ? lsa_mh_mzf_resolve_blk(waveItem0 + tid, p.stageMode, fCnt, gArr[0].middleEnd,
                                             uBase, fineStride, fineCandIdx)
                    : 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const bool sgActive = (kCol0 < validN);
                lsa_mh_nax_ffrag s[2] = {lsa_mh_nax_ffrag(0.0f), lsa_mh_nax_ffrag(0.0f)};

                #pragma nounroll
                for (uint d64 = 0u; d64 < rawSliceDim; d64 += 64u) {
                    const uint dRem = min(64u, rawSliceDim - d64);
                    const uint q4Lim = dRem >> 5u;
                    #pragma nounroll
                    for (uint i = tid; i < BN * 2u; i += 128u) {
                        const uint kIdx = i >> 1u, q4Idx = i & 1u, c32 = q4Idx * 32u;
                        threadgroup half* dst = shK + kIdx * KSTRIDE + c32;
                        if (kIdx < validN && q4Idx < q4Lim) {
                            device const uchar* blkPtr = keyPool + uint64_t(shBlk[kIdx]) * p.pooledRowBytes;
                            const half rms = ((device const half*)blkPtr)[g];
                            const uint4 p4 = *((device const uint4*)(blkPtr + p.pooledMetaBytes + g * sPairs + (d64 >> 1u)) + q4Idx);
                            #pragma nounroll
                            for (uint w = 0u; w < 4u; ++w) {
                                qw_mzf_unpack_lm4_8(p4[w], rms, dst + w * 8u);
                            }
                        } else {
                            #pragma nounroll
                            for (uint z = 0u; z < 8u; ++z) *((threadgroup half4*)dst + z) = half4(0.0h);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (sgActive) {
                        const short nD16 = short(dRem >> 4u);
                        #pragma nounroll
                        for (short d = 0; d < nD16; ++d) {
                            lsa_mh_nax_hfrag qf, kf0, kf1;
                            const uint colOff = uint(d) * 16u + uint(sn);
                            const half4 v0 = actLo ? *(device const half4*)(qpLo + d64 + colOff) : half4(0.0h);
                            const half4 v1 = actHi ? *(device const half4*)(qpHi + d64 + colOff) : half4(0.0h);
                            const half4 a0 = *(threadgroup const half4*)(shKSub + uint(sm) * KSTRIDE + colOff);
                            const half4 a1 = *(threadgroup const half4*)(shKSub + uint(sm + 8) * KSTRIDE + colOff);
                            const half4 b0 = *(threadgroup const half4*)(shKSub + uint(sm + 16) * KSTRIDE + colOff);
                            const half4 b1 = *(threadgroup const half4*)(shKSub + uint(sm + 24) * KSTRIDE + colOff);
                            STEEL_PRAGMA_UNROLL
                            for (short j = 0; j < 4; ++j) {
                                qf[j]  = v0[j]; qf[4 + j]  = v1[j];
                                kf0[j] = a0[j]; kf0[4 + j] = a1[j];
                                kf1[j] = b0[j]; kf1[4 + j] = b1[j];
                            }
                            BaseNAXFrag::mma(s[0], s[1], qf, metal::false_type{}, kf0, kf1, metal::true_type{});
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (sgActive) {
                    STEEL_PRAGMA_UNROLL
                    for (short f = 0; f < 2; ++f) {
                        STEEL_PRAGMA_UNROLL
                        for (short c = 0; c < 4; ++c) {
                            const uint col = kCol0 + uint(f * 16 + sn + c);
                            if (col < validN) {
                                const uint item = waveItem0 + col;
                                if (actLo && item < itemLim[qbLo]) {
                                    lsa_mh_nax_commit_score(s[f][c], scaleInv, item, fCnt, qbLo, qhLo,
                                                            uBase, gArr[qbLo].middleEnd, gArr[qbLo].numCoarseMid,
                                                            p, mhHeadScores, myM0, myS0);
                                }
                                if (actHi && item < itemLim[qbHi]) {
                                    lsa_mh_nax_commit_score(s[f][4 + c], scaleInv, item, fCnt, qbHi, qhHi,
                                                            uBase, gArr[qbHi].middleEnd, gArr[qbHi].numCoarseMid,
                                                            p, mhHeadScores, myM1, myS1);
                                }
                            }
                        }
                    }
                }
            }

            // Reduce across the 4 fn column-groups (lane xor 1 and xor 8) inside each simdgroup.
            {
                const float oM0a = simd_shuffle_xor(myM0, ushort(1));
                const float oS0a = simd_shuffle_xor(myS0, ushort(1));
                lsa_mh_mzf_merge_lse(myM0, myS0, oM0a, oS0a);
                const float oM0b = simd_shuffle_xor(myM0, ushort(8));
                const float oS0b = simd_shuffle_xor(myS0, ushort(8));
                lsa_mh_mzf_merge_lse(myM0, myS0, oM0b, oS0b);

                const float oM1a = simd_shuffle_xor(myM1, ushort(1));
                const float oS1a = simd_shuffle_xor(myS1, ushort(1));
                lsa_mh_mzf_merge_lse(myM1, myS1, oM1a, oS1a);
                const float oM1b = simd_shuffle_xor(myM1, ushort(8));
                const float oS1b = simd_shuffle_xor(myS1, ushort(8));
                lsa_mh_mzf_merge_lse(myM1, myS1, oM1b, oS1b);
            }
            if (sn == 0) {
                sgTileStat[sg][uint(sm)]      = float2(myM0, myS0);
                sgTileStat[sg][uint(sm) + 8u] = float2(myM1, myS1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < rCnt) {
                const uint rq = rBase + tid;
                const uint qb = rq / gPerKV, sub = rq - qb * gPerKV;
                if (gArr[qb].isSparse != 0u) {
                    float tileM = -1e30f, tileS = 0.0f;
                    #pragma nounroll
                    for (uint sIdx = 0u; sIdx < 4u; ++sIdx) {
                        const float2 st = sgTileStat[sIdx][tid];
                        lsa_mh_mzf_merge_lse(tileM, tileS, st.x, st.y);
                    }
                    const uint qh = g * gPerKV + sub;
                    mhTGStats[(uint64_t(uBase + qb) * p.qHeads + qh) * p.scoreTilesX + tg.x] = float2(tileM, tileS);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
#endif // !defined(QW_DISABLE_NAX)
