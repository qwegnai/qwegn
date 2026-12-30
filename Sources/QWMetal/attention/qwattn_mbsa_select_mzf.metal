// qwattn_mbsa_select_mzf.metal — Multi-TG 40-core-saturating batch-shared Apple10 NAX & Metal 3.2 MMA
// MBSA remote-block selectors for rows = 1..8 (1x idxKCache read, 0 serial tid==0 loops, 0-ULP tie-break).

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "../include/qw_mzf_polar.metalh"
#if !defined(QW_DISABLE_NAX)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "Metal 4 NAX MBSA selectors require -mmacosx-version-min=26.2 or newer (Law 29)."
#endif
#include "mlx/backend/metal/kernels/steel/defines.h"
#include "mlx/backend/metal/kernels/steel/utils/integral_constant.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#endif
using namespace metal;

struct MBSASelectFastParams {
    uint pos0;
    uint rows;
    uint kvHeads;
    uint idxHeads;
    uint blockSize;
    uint prefixBlks;
    uint localBlks;
    uint remoteBlks;
    uint listStride;
    uint numParts;
    uint polarRmsByteOff;
    uint pad;
};

METAL_FUNC uint qw_mbsa_fast_mma_row(uint l) {
    return ((l >> 4u) & 1u) * 4u + ((l >> 2u) & 1u) * 2u + ((l >> 1u) & 1u);
}

METAL_FUNC uint qw_mbsa_fast_mma_col(uint l) {
    return ((l >> 3u) & 1u) * 4u + (l & 1u) * 2u;
}

// Lane-parallel 32-lane top-rKeep update in registers (lowest-blockId tie-break when scanned ascending).
METAL_FUNC void qw_mbsa_update_top32(
    thread float& myScore,
    thread int&   myId,
    float         bScore,
    int           bId,
    uint          lane,
    uint          rKeep
) {
    if (rKeep == 0u) return;
    const float minSc = simd_min(myScore);
    if (bScore <= minSc) return;
    const uint emptyMask = uint(ulong(simd_ballot(lane < rKeep && myId == 0x7FFFFFFF)));
    if (emptyMask != 0u) {
        if (lane == uint(ctz(emptyMask))) {
            myScore = bScore;
            myId = bId;
        }
        return;
    }
    const int candId = (lane < rKeep && myScore == minSc) ? myId : -1;
    const int worstId = simd_max(candId);
    if (lane < rKeep && myScore == minSc && myId == worstId) {
        myScore = bScore;
        myId = bId;
    }
}

METAL_FUNC void qw_mbsa_stage_k32(
    device const uchar* idxKCache,
    uint                polarRmsByteOff,
    uint                tStart,
    uint                subLen,
    threadgroup half*   shK,
    uint                tid
) {
    constexpr uint KSTRIDE = 132u;
    const uint kIdx = tid >> 2u, q4Idx = tid & 3u, c32 = q4Idx * 32u;
    threadgroup half* dst = shK + kIdx * KSTRIDE + c32;
    if (kIdx < subLen) {
        const size_t tok = size_t(tStart + kIdx);
        if (polarRmsByteOff != 0u) {
            const half rms = ((device const half*)(idxKCache + polarRmsByteOff))[tok];
            const uint4 p4 = *((device const uint4*)(idxKCache + tok * 64ul) + q4Idx);
            qw_mzf_unpack_lm4_8(p4.x, rms, dst +  0u);
            qw_mzf_unpack_lm4_8(p4.y, rms, dst +  8u);
            qw_mzf_unpack_lm4_8(p4.z, rms, dst + 16u);
            qw_mzf_unpack_lm4_8(p4.w, rms, dst + 24u);
        } else {
            device const half* kp = (device const half*)idxKCache + tok * 128ul + c32;
            #pragma unroll
            for (uint z = 0u; z < 4u; ++z) {
                const uint4 v4 = *((device const uint4*)kp + z);
                *(threadgroup uint2*)(dst + z * 8u)      = v4.xy;
                *(threadgroup uint2*)(dst + z * 8u + 4u) = v4.zw;
            }
        }
    } else {
        #pragma unroll
        for (uint z = 0u; z < 8u; ++z) *((threadgroup half4*)dst + z) = half4(0.0h);
    }
}

// 1. M1-M4 Metal 3.2 simdgroup_half8x8 batch-shared remote-block partition scorer (rows = 1..8, d = 128).
// Grid: (kvHeads, numParts, 1), Threadgroup: (128, 1, 1).
kernel void qwg_mbsa_select_part_mma(
    device const half*            idxQ       [[buffer(0)]],
    device const uchar*           idxKCache  [[buffer(1)]],
    device float*                 partScores [[buffer(2)]],
    device int*                   partIds    [[buffer(3)]],
    constant MBSASelectFastParams& p         [[buffer(4)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint KSTRIDE = 132u, QSTRIDE = 132u;
    const uint kvh = tg.x, part = tg.y;
    const uint R = min(p.rows, 8u);
    const uint rKeep = min(p.remoteBlks, 32u);
    if (kvh >= p.kvHeads || part >= p.numParts || R == 0u) return;

    alignas(16) threadgroup half  shK[32u * KSTRIDE];
    alignas(16) threadgroup half  shQ[8u * QSTRIDE];
    alignas(16) threadgroup float shS[4u * 64u];
    threadgroup float             shSubMax[4u * 8u];
    threadgroup float             shBlkScore[8u];
    threadgroup uint              shLocalStart[8u];
    threadgroup uchar             shIsSparse[8u];

    if (tid < 8u) {
        if (tid < R) {
            const uint pos = p.pos0 + tid;
            const uint curBlk = pos / p.blockSize;
            const uint ls = (curBlk + 1u > p.localBlks) ? (curBlk + 1u - p.localBlks) : 0u;
            const bool dense = (curBlk < p.prefixBlks + p.localBlks + p.remoteBlks)
                || (ls <= p.prefixBlks + p.remoteBlks);
            shLocalStart[tid] = ls;
            shIsSparse[tid] = dense ? uchar(0) : uchar(1);
        } else {
            shLocalStart[tid] = 0u;
            shIsSparse[tid] = uchar(0);
        }
    }
    const uint idxH = (p.idxHeads <= p.kvHeads) ? ((kvh * p.idxHeads) / p.kvHeads) : kvh;
    for (uint i = tid; i < 8u * 32u; i += 128u) {
        const uint q = i >> 5u, c4 = (i & 31u) * 4u;
        const half4 qv = (q < R)
            ? *(device const half4*)(idxQ + ((size_t)q * p.idxHeads + idxH) * 128ul + c4)
            : half4(0.0h);
        *(threadgroup half4*)(shQ + q * QSTRIDE + c4) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float myScore0 = (lane < rKeep) ? -INFINITY : INFINITY;
    int   myId0    = (lane < rKeep) ? 0x7FFFFFFF : -1;
    float myScore1 = (lane < rKeep) ? -INFINITY : INFINITY;
    int   myId1    = (lane < rKeep) ? 0x7FFFFFFF : -1;

    const uint maxLocalStart = shLocalStart[R - 1u];
    if (shIsSparse[R - 1u] != 0u && maxLocalStart > p.prefixBlks && rKeep > 0u) {
        const uint totalRem = maxLocalStart - p.prefixBlks;
        const uint bBegin = p.prefixBlks + uint((uint64_t(part) * uint64_t(totalRem)) / p.numParts);
        const uint bEnd   = p.prefixBlks + uint((uint64_t(part + 1u) * uint64_t(totalRem)) / p.numParts);
        const float idxScale = 0.08838834764831844f;
        const uint kBase = sg * 8u;
        const uint q0 = sg * 2u, q1 = q0 + 1u;
        const uint rLane = lane >> 3u, cLane = lane & 7u;

        for (uint b = bBegin; b < bEnd; ++b) {
            if (tid < 8u) shBlkScore[tid] = -1e30f;
            const uint tStart = b * p.blockSize;
            for (uint off = 0u; off < p.blockSize; off += 32u) {
                const uint subLen = min(32u, p.blockSize - off);
                qw_mbsa_stage_k32(idxKCache, p.polarRmsByteOff, tStart + off, subLen, shK, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_float8x8 acc(0.0f);
                if (kBase < subLen) {
                    threadgroup const half* sgK = shK + kBase * KSTRIDE;
                    #pragma unroll
                    for (uint d = 0u; d < 16u; ++d) {
                        simdgroup_half8x8 qf, kf;
                        simdgroup_load(qf, shQ + d * 8u, QSTRIDE);
                        simdgroup_load(kf, sgK + d * 8u, KSTRIDE, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(acc, qf, kf, acc);
                    }
                    threadgroup float* s = shS + sg * 64u;
                    simdgroup_store(acc, s, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    const bool colOK = (kBase + cLane < subLen);
                    float v0 = colOK ? (s[rLane * 8u + cLane] * idxScale) : -1e30f;
                    float v1 = colOK ? (s[(rLane + 4u) * 8u + cLane] * idxScale) : -1e30f;
                    #pragma unroll
                    for (ushort sh = 1u; sh <= 4u; sh <<= 1u) {
                        v0 = max(v0, simd_shuffle_xor(v0, sh));
                        v1 = max(v1, simd_shuffle_xor(v1, sh));
                    }
                    if (cLane == 0u) {
                        shSubMax[sg * 8u + rLane]      = v0;
                        shSubMax[sg * 8u + rLane + 4u] = v1;
                    }
                } else if (lane < 8u) {
                    shSubMax[sg * 8u + lane] = -1e30f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < R) {
                    const float m01 = max(shSubMax[0u * 8u + tid], shSubMax[1u * 8u + tid]);
                    const float m23 = max(shSubMax[2u * 8u + tid], shSubMax[3u * 8u + tid]);
                    shBlkScore[tid] = max(shBlkScore[tid], max(m01, m23));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (q0 < R && shIsSparse[q0] != 0u && b < shLocalStart[q0]) {
                qw_mbsa_update_top32(myScore0, myId0, shBlkScore[q0], int(b), lane, rKeep);
            }
            if (q1 < R && shIsSparse[q1] != 0u && b < shLocalStart[q1]) {
                qw_mbsa_update_top32(myScore1, myId1, shBlkScore[q1], int(b), lane, rKeep);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint q0 = sg * 2u, q1 = q0 + 1u;
    if (q0 < R) {
        const size_t base0 = (((size_t)q0 * p.kvHeads + kvh) * p.numParts + part) * 32ul;
        partScores[base0 + lane] = (lane < rKeep && myId0 < 0x7FFFFFFF) ? myScore0 : -INFINITY;
        partIds[base0 + lane]    = (lane < rKeep && myId0 < 0x7FFFFFFF) ? myId0 : -1;
    }
    if (q1 < R) {
        const size_t base1 = (((size_t)q1 * p.kvHeads + kvh) * p.numParts + part) * 32ul;
        partScores[base1 + lane] = (lane < rKeep && myId1 < 0x7FFFFFFF) ? myScore1 : -INFINITY;
        partIds[base1 + lane]    = (lane < rKeep && myId1 < 0x7FFFFFFF) ? myId1 : -1;
    }
}

#if !defined(QW_DISABLE_NAX)
using namespace mlx::steel;
typedef BaseNAXFrag::dtype_frag_t<half>  mbsa_fast_hfrag;
typedef BaseNAXFrag::dtype_frag_t<float> mbsa_fast_ffrag;

// 2. Apple10 Metal 4 NAX batch-shared remote-block partition scorer (rows = 1..8, d = 128, 8.7 KiB = 4 TGs/core).
// Grid: (kvHeads, numParts, 1), Threadgroup: (128, 1, 1).
kernel void qwg_mbsa_select_part_nax(
    device const half*            idxQ       [[buffer(0)]],
    device const uchar*           idxKCache  [[buffer(1)]],
    device float*                 partScores [[buffer(2)]],
    device int*                   partIds    [[buffer(3)]],
    constant MBSASelectFastParams& p         [[buffer(4)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    constexpr uint KSTRIDE = 132u;
    const uint kvh = tg.x, part = tg.y;
    const uint R = min(p.rows, 8u);
    const uint rKeep = min(p.remoteBlks, 32u);
    if (kvh >= p.kvHeads || part >= p.numParts || R == 0u) return;

    alignas(16) threadgroup half shK[32u * KSTRIDE];
    threadgroup float            shBlkScore[8u];
    threadgroup uint             shLocalStart[8u];
    threadgroup uchar            shIsSparse[8u];

    if (tid < 8u) {
        if (tid < R) {
            const uint pos = p.pos0 + tid;
            const uint curBlk = pos / p.blockSize;
            const uint ls = (curBlk + 1u > p.localBlks) ? (curBlk + 1u - p.localBlks) : 0u;
            const bool dense = (curBlk < p.prefixBlks + p.localBlks + p.remoteBlks)
                || (ls <= p.prefixBlks + p.remoteBlks);
            shLocalStart[tid] = ls;
            shIsSparse[tid] = dense ? uchar(0) : uchar(1);
        } else {
            shLocalStart[tid] = 0u;
            shIsSparse[tid] = uchar(0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float myScore0 = (lane < rKeep) ? -INFINITY : INFINITY;
    int   myId0    = (lane < rKeep) ? 0x7FFFFFFF : -1;
    float myScore1 = (lane < rKeep) ? -INFINITY : INFINITY;
    int   myId1    = (lane < rKeep) ? 0x7FFFFFFF : -1;

    const uint maxLocalStart = shLocalStart[R - 1u];
    if (shIsSparse[R - 1u] != 0u && maxLocalStart > p.prefixBlks && rKeep > 0u) {
        const short2 sc = BaseNAXFrag::get_coord();
        const short sm = sc.y, sn = sc.x;
        const uint idxH = (p.idxHeads <= p.kvHeads) ? ((kvh * p.idxHeads) / p.kvHeads) : kvh;
        mbsa_fast_hfrag qf[8];
        if (sg == 0u) {
            const bool qValid = (uint(sm) < R);
            device const half* qp = qValid ? (idxQ + ((size_t)uint(sm) * p.idxHeads + idxH) * 128ul) : idxQ;
            STEEL_PRAGMA_UNROLL
            for (short d = 0; d < 8; ++d) {
                const half4 v0 = qValid ? *(device const half4*)(qp + uint(d) * 16u + uint(sn)) : half4(0.0h);
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < 4; ++j) {
                    qf[d][j] = v0[j];
                    qf[d][4 + j] = half(0.0h);
                }
            }
        }

        const uint totalRem = maxLocalStart - p.prefixBlks;
        const uint bBegin = p.prefixBlks + uint((uint64_t(part) * uint64_t(totalRem)) / p.numParts);
        const uint bEnd   = p.prefixBlks + uint((uint64_t(part + 1u) * uint64_t(totalRem)) / p.numParts);
        const float idxScale = 0.08838834764831844f;
        const uint q0 = sg * 2u, q1 = q0 + 1u;

        for (uint b = bBegin; b < bEnd; ++b) {
            if (tid < 8u) shBlkScore[tid] = -1e30f;
            const uint tStart = b * p.blockSize;
            for (uint off = 0u; off < p.blockSize; off += 32u) {
                const uint subLen = min(32u, p.blockSize - off);
                qw_mbsa_stage_k32(idxKCache, p.polarRmsByteOff, tStart + off, subLen, shK, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg == 0u) {
                    mbsa_fast_ffrag s[2] = {mbsa_fast_ffrag(0.0f), mbsa_fast_ffrag(0.0f)};
                    STEEL_PRAGMA_UNROLL
                    for (short d = 0; d < 8; ++d) {
                        mbsa_fast_hfrag kf0, kf1;
                        const uint colOff = uint(d) * 16u + uint(sn);
                        const half4 a0 = *(threadgroup const half4*)(shK + uint(sm) * KSTRIDE + colOff);
                        const half4 a1 = *(threadgroup const half4*)(shK + uint(sm + 8) * KSTRIDE + colOff);
                        const half4 b0 = *(threadgroup const half4*)(shK + uint(sm + 16) * KSTRIDE + colOff);
                        const half4 b1 = *(threadgroup const half4*)(shK + uint(sm + 24) * KSTRIDE + colOff);
                        STEEL_PRAGMA_UNROLL
                        for (short j = 0; j < 4; ++j) {
                            kf0[j] = a0[j]; kf0[4 + j] = a1[j];
                            kf1[j] = b0[j]; kf1[4 + j] = b1[j];
                        }
                        BaseNAXFrag::mma(s[0], s[1], qf[d], metal::false_type{}, kf0, kf1, metal::true_type{});
                    }
                    float rowMax = -1e30f;
                    STEEL_PRAGMA_UNROLL
                    for (short f = 0; f < 2; ++f) {
                        STEEL_PRAGMA_UNROLL
                        for (short c = 0; c < 4; ++c) {
                            const uint col = uint(f * 16 + sn + c);
                            if (col < subLen) rowMax = max(rowMax, s[f][c] * idxScale);
                        }
                    }
                    rowMax = max(rowMax, simd_shuffle_xor(rowMax, ushort(1)));
                    rowMax = max(rowMax, simd_shuffle_xor(rowMax, ushort(8)));
                    if (sn == 0 && uint(sm) < R) {
                        shBlkScore[uint(sm)] = max(shBlkScore[uint(sm)], rowMax);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (q0 < R && shIsSparse[q0] != 0u && b < shLocalStart[q0]) {
                qw_mbsa_update_top32(myScore0, myId0, shBlkScore[q0], int(b), lane, rKeep);
            }
            if (q1 < R && shIsSparse[q1] != 0u && b < shLocalStart[q1]) {
                qw_mbsa_update_top32(myScore1, myId1, shBlkScore[q1], int(b), lane, rKeep);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint q0 = sg * 2u, q1 = q0 + 1u;
    if (q0 < R) {
        const size_t base0 = (((size_t)q0 * p.kvHeads + kvh) * p.numParts + part) * 32ul;
        partScores[base0 + lane] = (lane < rKeep && myId0 < 0x7FFFFFFF) ? myScore0 : -INFINITY;
        partIds[base0 + lane]    = (lane < rKeep && myId0 < 0x7FFFFFFF) ? myId0 : -1;
    }
    if (q1 < R) {
        const size_t base1 = (((size_t)q1 * p.kvHeads + kvh) * p.numParts + part) * 32ul;
        partScores[base1 + lane] = (lane < rKeep && myId1 < 0x7FFFFFFF) ? myScore1 : -INFINITY;
        partIds[base1 + lane]    = (lane < rKeep && myId1 < 0x7FFFFFFF) ? myId1 : -1;
    }
}
#endif // !defined(QW_DISABLE_NAX)

// 3. Single-simdgroup (TG=32) partition merger + 32-lane bitonic ascending emitter for MBSA rows = 1..8.
// Grid: (kvHeads, rows, 1), Threadgroup: (32, 1, 1).
kernel void qwg_mbsa_select_merge(
    device const float*           partScores [[buffer(0)]],
    device const int*             partIds    [[buffer(1)]],
    device int*                   blockList  [[buffer(2)]],
    device int*                   blockCount [[buffer(3)]],
    constant MBSASelectFastParams& p         [[buffer(4)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint kvh = tg.x, qi = tg.y;
    if (kvh >= p.kvHeads || qi >= p.rows) return;
    const uint pos = p.pos0 + qi;
    const uint curBlk = pos / p.blockSize;
    const uint localStartBlk = (curBlk + 1u > p.localBlks) ? (curBlk + 1u - p.localBlks) : 0u;
    const size_t slotBase = ((size_t)qi * p.kvHeads + kvh) * p.listStride;

    if (curBlk < p.prefixBlks + p.localBlks + p.remoteBlks || localStartBlk <= p.prefixBlks + p.remoteBlks) {
        const uint totalBlks = min(curBlk + 1u, p.listStride);
        for (uint b = lane; b < totalBlks; b += 32u) blockList[slotBase + b] = int(b);
        if (lane == 0u) blockCount[(size_t)qi * p.kvHeads + kvh] = int(totalBlks);
        return;
    }

    const uint rKeep = min(p.remoteBlks, 32u);
    float myScore = (lane < rKeep) ? -INFINITY : INFINITY;
    int   myId    = (lane < rKeep) ? 0x7FFFFFFF : -1;

    // Sort each 32-slot partition ascending by blockId before streaming so ties favor lowest blockId.
    for (uint part = 0u; part < p.numParts; ++part) {
        const size_t pBase = (((size_t)qi * p.kvHeads + kvh) * p.numParts + part) * 32ul;
        float candSc = (lane < rKeep) ? partScores[pBase + lane] : -INFINITY;
        int   candId = (lane < rKeep && partIds[pBase + lane] >= 0) ? partIds[pBase + lane] : 0x7FFFFFFF;
        for (uint k = 2u; k <= 32u; k <<= 1u) {
            for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                const int   oId = simd_shuffle_xor(candId, ushort(j));
                const float oSc = simd_shuffle_xor(candSc, ushort(j));
                const bool  up  = ((lane & k) == 0u);
                const bool  swap = up ? ((lane < (lane ^ j)) ? (candId > oId) : (candId < oId))
                                      : ((lane < (lane ^ j)) ? (candId < oId) : (candId > oId));
                if (swap) { candId = oId; candSc = oSc; }
            }
        }
        for (uint s = 0u; s < rKeep; ++s) {
            const int   bId = simd_broadcast(candId, ushort(s));
            const float bSc = simd_broadcast(candSc, ushort(s));
            if (bId < 0x7FFFFFFF) {
                qw_mbsa_update_top32(myScore, myId, bSc, bId, lane, rKeep);
            }
        }
    }

    int sortId = (lane < rKeep && myId < 0x7FFFFFFF) ? myId : 0x7FFFFFFF;
    for (uint k = 2u; k <= 32u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            const int  oId  = simd_shuffle_xor(sortId, ushort(j));
            const bool up   = ((lane & k) == 0u);
            const bool swap = up ? ((lane < (lane ^ j)) ? (sortId > oId) : (sortId < oId))
                                 : ((lane < (lane ^ j)) ? (sortId < oId) : (sortId > oId));
            if (swap) sortId = oId;
        }
    }

    const uint prefixEnd = min(min(p.prefixBlks, localStartBlk), p.listStride);
    for (uint b = lane; b < prefixEnd; b += 32u) blockList[slotBase + b] = int(b);

    const uint validRem = (sortId < 0x7FFFFFFF) ? 1u : 0u;
    const uint remRank = simd_prefix_exclusive_sum(validRem);
    const uint remTot  = simd_sum(validRem);
    if (validRem != 0u && prefixEnd + remRank < p.listStride) {
        blockList[slotBase + prefixEnd + remRank] = sortId;
    }
    const uint remWritten = min(remTot, p.listStride - prefixEnd);
    const uint localBase = prefixEnd + remWritten;
    const uint localCnt = min(curBlk + 1u - localStartBlk, p.listStride - localBase);
    for (uint l = lane; l < localCnt; l += 32u) {
        blockList[slotBase + localBase + l] = int(localStartBlk + l);
    }
    if (lane == 0u) {
        blockCount[(size_t)qi * p.kvHeads + kvh] = int(localBase + localCnt);
    }
}
