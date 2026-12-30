// qwattn_mbsa_mma.metal — Metal 3.2 simdgroup_half8x8 sparse MBSA selector and prefill kernels.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "include/qw_geometry_constants.metalh"
#include "include/qw_dequant.metalh"
#include "include/qw_kv_paged.metalh"
#include "include/qw_mzf_polar.metalh"
using namespace metal;

#define QW_MBSA_MMA_BK 32u
#define QW_MBSA_MMA_HDIM 128u
#define QW_MBSA_MMA_STRIDE 136u

union MBSASelectMMAScratch {
    float topScores[32 * 32];
    atomic_uint maskWin[256];
};

static inline uint qw_mbsa_mma_row(uint l) {
    return ((l >> 4) & 1u) * 4u + ((l >> 2) & 1u) * 2u + ((l >> 1) & 1u);
}

static inline uint qw_mbsa_mma_col(uint l) {
    return ((l >> 3) & 1u) * 4u + (l & 1u) * 2u;
}

static inline __attribute__((always_inline)) simdgroup_half8x8 qw_mbsa_load_q_tile(
    const device half* qdev, uint stride, uint rl, uint cl,
    uint d0, uint kDim, bool fullRowTile, bool rowLive
) {
    simdgroup_half8x8 qf;
    if (fullRowTile && d0 + 8u <= kDim) {
        simdgroup_load(qf, qdev + d0, stride);
    } else {
        auto qe = qf.thread_elements();
        const uint c0 = d0 + cl;
        qe[0] = (rowLive && c0 < kDim) ? qdev[(size_t)rl * stride + c0] : half(0.0h);
        qe[1] = (rowLive && (c0 + 1u) < kDim) ? qdev[(size_t)rl * stride + c0 + 1u] : half(0.0h);
        qf.thread_elements() = qe;
    }
    return qf;
}

template <bool POLAR_LM4>
METAL_FUNC void mbsa_select_blocks_tiled32_mma_body(
    const device half* idxQ,
    const device half* idxKCache,
    device int*        tileBlockList,
    device uint*       tileBlockMask,
    device uint*       tileBlockCount,
    constant uint4&    p0,
    constant uint4&    p1,
    constant uint4&    p2,
    uint2 tg,
    uint  tid,
    threadgroup half (&sK)[32][72],
    threadgroup int* sRowBlks,
    threadgroup MBSASelectMMAScratch& scratch,
    threadgroup float* sSubMax,
    threadgroup uchar* sIsDense,
    threadgroup uint* sCurBlk,
    threadgroup uint* sLocalStart,
    threadgroup uint* sSgCounts,
    threadgroup uint* sSgBases,
    threadgroup uint& sNextOutCount
) {
    const uint kvh = tg.x, tileIdx = tg.y;
    const uint rows = p2.x, listStride = p2.y;
    const uint tile0 = tileIdx * 32u;
    if (tile0 >= rows) return;
    const uint R = min(32u, rows - tile0);
    const uint pos0 = p0.x;
    const uint kvHeads = p0.y & 0xFFFFu;
    const uint rawIdxH = p0.y >> 16u;
    const uint idxHeads = (rawIdxH != 0u) ? rawIdxH : kvHeads;
    const uint headDim = p0.z, blockSize = p0.w;
    const uint prefixBlks = p1.x, localBlks = p1.y, remoteBlks = p1.z, tileListStride = p1.w;
    const uint rKeep = min(remoteBlks, 32u);
    const uint kDim = min(headDim, 128u);
    const float idxScale = rsqrt(float(headDim));

    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint rl = qw_mbsa_mma_row(lane), cl = qw_mbsa_mma_col(lane);
    bool qDenseSelf = false;
    uint qCurBlkSelf = 0u, qLocalStartSelf = 0u;
    if (tid < R) {
        const uint qPos = pos0 + tile0 + tid;
        qCurBlkSelf = qPos / blockSize;
        qLocalStartSelf = (qCurBlkSelf + 1u > localBlks) ? (qCurBlkSelf + 1u - localBlks) : 0u;
        qDenseSelf = (qCurBlkSelf < prefixBlks + localBlks + remoteBlks) || (qLocalStartSelf <= prefixBlks + remoteBlks);
        sIsDense[tid] = qDenseSelf ? 1 : 0;
        sCurBlk[tid] = qCurBlkSelf;
        sLocalStart[tid] = qLocalStartSelf;
        for (uint r = 0u; r < rKeep; ++r) {
            scratch.topScores[r * 32u + tid] = -1e30f;
            sRowBlks[r * 32u + tid] = -1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint maxCurBlk = sCurBlk[R - 1u];
    const uint maxLocalStart = sLocalStart[R - 1u];
    const bool anySparse = (sIsDense[R - 1u] == 0);
    uint worstSlot = 0u;
    float worstScore = -1e30f;

    if (anySparse && maxLocalStart > prefixBlks && rKeep > 0u) {
        const uint sgRow = sg * 8u;
        const bool fullRowTile = (sgRow + 8u <= R);
        const bool rowLive = (sgRow + rl) < R;
        const uint idxH = (idxHeads <= kvHeads) ? ((kvh * idxHeads) / kvHeads) : (kvh * (idxHeads / kvHeads));
        const uint qStride = idxHeads * headDim;
        const device half* qBase = idxQ + ((size_t)(tile0 + sgRow) * idxHeads + idxH) * headDim;

        for (uint b = prefixBlks; b < maxLocalStart; ++b) {
            const uint tStart = b * blockSize;
            float bScore = -1e30f;
            for (uint off = 0u; off < blockSize; off += 32u) {
                const uint subLen = min(32u, blockSize - off);
                simdgroup_float8x8 s0(0.0f), s1(0.0f), s2(0.0f), s3(0.0f);
                for (uint dBase = 0u; dBase < kDim; dBase += 64u) {
                    const uint dChunk = min(64u, kDim - dBase);
                    if (POLAR_LM4) {
                        const uint kr = tid >> 2u;
                        const uint d16 = (tid & 3u) << 4u;
                        const size_t polarRmsByteOff = size_t(p2.z);
                        threadgroup half* dst = &sK[kr][d16];
                        if (kr < subLen && polarRmsByteOff != 0ul && headDim == 128u) {
                            const size_t tok = (size_t)(tStart + off + kr);
                            const half rms = ((const device half*)((const device uchar*)idxKCache + polarRmsByteOff))[tok];
                            const uint2 p2u = *(const device uint2*)((const device uchar*)idxKCache + tok * 64ul + ((dBase + d16) >> 1u));
                            qw_mzf_unpack_lm4_8(p2u.x, rms, dst);
                            qw_mzf_unpack_lm4_8(p2u.y, rms, dst + 8u);
                        } else {
                            for (uint z = 0u; z < 4u; ++z) *((threadgroup half4*)dst + z) = half4(0.0h);
                        }
                    } else if (dChunk == 64u && subLen == 32u && (headDim & 7u) == 0u) {
                        const uint kr = tid >> 2u;
                        const uint d16 = (tid & 3u) << 4u;
                        const device half4* src = (const device half4*)(idxKCache + (size_t)(tStart + off + kr) * headDim + dBase + d16);
                        threadgroup half4* dst = (threadgroup half4*)(&sK[kr][d16]);
                        dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
                    } else {
                        for (uint e = tid; e < 32u * 64u; e += 128u) {
                            const uint kr = e >> 6u;
                            const uint k = e & 63u;
                            sK[kr][k] = (kr < subLen && k < dChunk)
                                ? idxKCache[(size_t)(tStart + off + kr) * headDim + dBase + k]
                                : half(0.0h);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const uint nd8 = (dChunk + 7u) >> 3u;
                    for (uint d = 0u; d < nd8; ++d) {
                        const simdgroup_half8x8 qf = qw_mbsa_load_q_tile(qBase, qStride, rl, cl, dBase + d * 8u, kDim, fullRowTile, rowLive);
                        simdgroup_half8x8 kf;
                        simdgroup_load(kf, &sK[0][d * 8u], 72, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(s0, qf, kf, s0);
                        simdgroup_load(kf, &sK[8][d * 8u], 72, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(s1, qf, kf, s1);
                        simdgroup_load(kf, &sK[16][d * 8u], 72, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(s2, qf, kf, s2);
                        simdgroup_load(kf, &sK[24][d * 8u], 72, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(s3, qf, kf, s3);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                float mRow = -1e30f;
                auto e0 = s0.thread_elements();
                auto e1 = s1.thread_elements();
                auto e2 = s2.thread_elements();
                auto e3 = s3.thread_elements();
                const float2 se[4] = {
                    float2(e0[0], e0[1]), float2(e1[0], e1[1]),
                    float2(e2[0], e2[1]), float2(e3[0], e3[1])
                };
                #pragma unroll
                for (uint ik = 0u; ik < 4u; ++ik) {
                    const uint c0 = ik * 8u + cl;
                    if (c0 < subLen) mRow = max(mRow, se[ik].x * idxScale);
                    if (c0 + 1u < subLen) mRow = max(mRow, se[ik].y * idxScale);
                }
                mRow = max(mRow, simd_shuffle_xor(mRow, ushort(1)));
                mRow = max(mRow, simd_shuffle_xor(mRow, ushort(8)));
                if (cl == 0u && rowLive) sSubMax[sgRow + rl] = mRow;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid < R) {
                    const float subMax = sSubMax[tid];
                    bScore = (off == 0u) ? subMax : max(bScore, subMax);
                    if (off + 32u >= blockSize && !qDenseSelf && b >= prefixBlks && b < qLocalStartSelf) {
                        if (sRowBlks[worstSlot * 32u + tid] < 0 || bScore > worstScore) {
                            scratch.topScores[worstSlot * 32u + tid] = bScore;
                            sRowBlks[worstSlot * 32u + tid] = int(b);
                            uint ws = 0u;
                            for (uint i = 1u; i < rKeep; ++i) {
                                const int idW = sRowBlks[ws * 32u + tid];
                                const int idI = sRowBlks[i * 32u + tid];
                                const float scW = scratch.topScores[ws * 32u + tid];
                                const float scI = scratch.topScores[i * 32u + tid];
                                if (idW >= 0 && (idI < 0 || scI < scW || (scI == scW && idI > idW))) {
                                    ws = i;
                                }
                            }
                            worstSlot = ws;
                            worstScore = scratch.topScores[ws * 32u + tid];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t slotBase = ((size_t)tileIdx * kvHeads + kvh) * tileListStride;
    uint outCount = 0u;
    for (uint winBase = 0u; winBase <= maxCurBlk; winBase += 256u) {
        const uint winLen = min(256u, maxCurBlk + 1u - winBase);
        for (uint k = 0u; k < 2u; ++k) {
            const uint idx = tid + k * 128u;
            uint detMask = 0u;
            if (idx < winLen) {
                const uint b = winBase + idx;
                for (uint q = 0u; q < R; ++q) {
                    const bool hit = (sIsDense[q] != 0)
                        ? (b <= sCurBlk[q] && b < listStride)
                        : (b < min(prefixBlks, sLocalStart[q]) || (b >= sLocalStart[q] && b <= sCurBlk[q]));
                    if (hit) detMask |= (1u << q);
                }
            }
            atomic_store_explicit(&scratch.maskWin[idx], detMask, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (anySparse && rKeep > 0u) {
            const uint totalRemoteSlots = R * rKeep;
            for (uint e = tid; e < totalRemoteSlots; e += 128u) {
                const uint q = e / rKeep;
                const uint j = e % rKeep;
                if (sIsDense[q] == 0) {
                    const int rb = sRowBlks[j * 32u + q];
                    if (rb >= int(winBase) && rb < int(winBase + winLen)) {
                        atomic_fetch_or_explicit(&scratch.maskWin[uint(rb) - winBase], 1u << q, memory_order_relaxed);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint idx0 = 2u * tid;
        const uint idx1 = idx0 + 1u;
        const uint m0 = (idx0 < winLen) ? atomic_load_explicit(&scratch.maskWin[idx0], memory_order_relaxed) : 0u;
        const uint m1 = (idx1 < winLen) ? atomic_load_explicit(&scratch.maskWin[idx1], memory_order_relaxed) : 0u;
        const uint c0 = (m0 != 0u) ? 1u : 0u;
        const uint c1 = (m1 != 0u) ? 1u : 0u;
        const uint c = c0 + c1;
        const uint sgPrefix = simd_prefix_exclusive_sum(c);
        const uint sgSum = simd_sum(c);
        if (lane == 0u) sSgCounts[sg] = sgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint run = outCount;
            for (uint s = 0u; s < 4u; ++s) { sSgBases[s] = run; run += sSgCounts[s]; }
            sNextOutCount = run;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint localOut = sSgBases[sg] + sgPrefix;
        if (c0 != 0u && localOut < tileListStride) {
            tileBlockList[slotBase + localOut] = int(winBase + idx0);
            tileBlockMask[slotBase + localOut] = m0;
            localOut += 1u;
        }
        if (c1 != 0u && localOut < tileListStride) {
            tileBlockList[slotBase + localOut] = int(winBase + idx1);
            tileBlockMask[slotBase + localOut] = m1;
        }
        outCount = min(sNextOutCount, tileListStride);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) tileBlockCount[(size_t)tileIdx * kvHeads + kvh] = outCount;
}

#define QW_MBSA_SELECT_TILED32_MMA_ENTRY(NAME, POLAR) \
kernel void NAME(const device half* idxQ           [[buffer(0)]], \
                 const device half* idxKCache      [[buffer(1)]], \
                 device int*        tileBlockList  [[buffer(2)]], \
                 device uint*       tileBlockMask  [[buffer(3)]], \
                 device uint*       tileBlockCount [[buffer(4)]], \
                 constant uint4&    p0             [[buffer(5)]], \
                 constant uint4&    p1             [[buffer(6)]], \
                 constant uint4&    p2             [[buffer(7)]], \
                 uint2 tg  [[threadgroup_position_in_grid]], \
                 uint  tid [[thread_index_in_threadgroup]]) { \
    threadgroup half sK[32][72]; \
    threadgroup int sRowBlks[32 * 32]; \
    threadgroup MBSASelectMMAScratch scratch; \
    threadgroup float sSubMax[32]; \
    threadgroup uchar sIsDense[32]; \
    threadgroup uint sCurBlk[32]; \
    threadgroup uint sLocalStart[32]; \
    threadgroup uint sSgCounts[4]; \
    threadgroup uint sSgBases[4]; \
    threadgroup uint sNextOutCount; \
    mbsa_select_blocks_tiled32_mma_body<POLAR>( \
        idxQ, idxKCache, tileBlockList, tileBlockMask, tileBlockCount, p0, p1, p2, tg, tid, \
        sK, sRowBlks, scratch, sSubMax, sIsDense, sCurBlk, sLocalStart, sSgCounts, sSgBases, sNextOutCount); \
}
QW_MBSA_SELECT_TILED32_MMA_ENTRY(qwg_mbsa_select_blocks_tiled32_mma, false)
QW_MBSA_SELECT_TILED32_MMA_ENTRY(qwg_mbsa_select_blocks_tiled32_mma_lm4, true)
#undef QW_MBSA_SELECT_TILED32_MMA_ENTRY

template <uint MODE>
static inline void mbsa_prefill_paged_mma_body(
        const device half*  qgate,
        const device half*  kpool,
        const device half*  vpool,
        const device int*   ktab,
        const device int*   vtab,
        device half*        outp,
        uint pos, uint T,
        const device int*   tileBlockList,
        const device uint*  tileBlockMask,
        const device uint*  tileBlockCount,
        uint tileListStride, uint blockSize,
        uint tid, uint sgi, uint lane, uint tptg, uint3 tg,
        threadgroup half* kvbuf) {
    const bool twoSG = (tptg >= 64u * QW_GQA_RATIO);
    const uint kThreads = twoSG ? (64u * QW_GQA_RATIO) : (32u * QW_GQA_RATIO);
    const uint tileRows = twoSG ? 16u : 8u;
    const uint num_groups = QW_KV_HEADS;
    const uint numSubTiles = (T + tileRows - 1u) / tileRows;
    if (T == 0u || tg.x >= numSubTiles * num_groups) return;
    const uint kvh = tg.x % num_groups;
    const uint subTileIdx = numSubTiles - 1u - (tg.x / num_groups);
    const uint tile0 = subTileIdx * tileRows;
    const uint selTileIdx = tile0 >> 5u;
    const uint selRowOff = tile0 & 31u;
    const uint headBase = kvh * QW_GQA_RATIO;
    const uint kEnd = pos + min(tile0 + tileRows, T);

    const size_t tileSlot = (size_t)selTileIdx * num_groups + kvh;
    const uint uCount = tileBlockCount[tileSlot];
    const device int* myList = tileBlockList + tileSlot * tileListStride;
    const device uint* myMask = tileBlockMask + tileSlot * tileListStride;

    const uint sgi_h = twoSG ? (sgi >> 1u) : sgi;
    const uint sgi_local = twoSG ? (sgi & 1u) : 0u;
    const uint head = headBase + sgi_h;
    const uint rowBase = tile0 + sgi_local * 8u;
    const uint sgShift = selRowOff + sgi_local * 8u;
    const uint tgMaskBits = twoSG ? 0xFFFFu : 0xFFu;

    const float scale2 = QW_ATTN_SCALE * 1.4426950408889634f;
    const uint nq8 = QW_HEAD_DIM >> 3u;
    const uint rl = qw_mbsa_mma_row(lane), cl = qw_mbsa_mma_col(lane);
    const bool fullRowTile = (rowBase + 8u <= T);
    const bool rowLive = (rowBase + rl) < T;
    const device half* qdev = qgate + (uint64_t)rowBase * QW_QPROJ_OUT
                              + (uint64_t)head * QW_Q_STRIDE * QW_HEAD_DIM;

    simdgroup_float8x8 oacc[16];
    #pragma unroll
    for (uint d = 0u; d < 16u; ++d) oacc[d] = simdgroup_float8x8(0.0f);
    float mrow = -1e30f;
    float lrow = 0.0f;

    const uint kLoadVec8 = 4u * QW_HEAD_DIM;
    const uint VecPerRow = QW_HEAD_DIM >> 3u;

    for (uint bi = 0u; bi < uCount; ++bi) {
        const int rawBlk = myList[bi];
        if (rawBlk < 0) continue;
        const uint qMask = myMask[bi];
        if (((qMask >> selRowOff) & tgMaskBits) == 0u) continue;
        const uint bStart = uint(rawBlk) * blockSize;
        if (bStart >= kEnd) break;
        const uint subLimit = min(blockSize, kEnd - bStart);
        const uint sgMask = (qMask >> sgShift) & 0xFFu;

        for (uint sub = 0u; sub < subLimit; sub += QW_MBSA_MMA_BK) {
            const uint n0 = bStart + sub;
            const uint subValid = min(QW_MBSA_MMA_BK, subLimit - sub);
            for (uint e = tid; e < kLoadVec8; e += kThreads) {
                const uint kr = (QW_HEAD_DIM == 128u) ? (e >> 4u) : (e / VecPerRow);
                const uint dim0 = (QW_HEAD_DIM == 128u) ? ((e & 15u) << 3u) : ((e % VecPerRow) << 3u);
                const uint absKey = n0 + kr;
                const uint ob = kr * QW_MBSA_MMA_STRIDE + dim0;
                if (kr < subValid) {
                    const uint page = absKey >> 8u, slot = absKey & 255u;
                    const uint pk = (uint)ktab[page];
                    if constexpr (MODE == 0u) {
                        const uint64_t rowOff = (uint64_t)slot * QW_ROW + (uint64_t)kvh * QW_HEAD_DIM + dim0;
                        device const half* sk = kpool + (uint64_t)pk * QW_PGEL + rowOff;
                        *(threadgroup half4*)(kvbuf + ob)      = *(device const half4*)sk;
                        *(threadgroup half4*)(kvbuf + ob + 4u) = *(device const half4*)(sk + 4u);
                    } else if constexpr (MODE == 1u) {
                        qwg_q8_load8((const device char*)kpool, (uint64_t)pk * QW_Q8_PGE, slot, kvh, dim0, kvbuf, ob);
                    } else {
                        qwg_q4_load8((const device uchar*)kpool, (uint64_t)pk * QW_Q4_PGE, slot, kvh, dim0, kvbuf, ob);
                    }
                } else {
                    *(threadgroup half4*)(kvbuf + ob)      = half4(0.0h);
                    *(threadgroup half4*)(kvbuf + ob + 4u) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float corr = 1.0f;
            simdgroup_half8x8 pt0, pt1, pt2, pt3;
            if (sgMask != 0u) {
                simdgroup_float8x8 s0(0.0f), s1(0.0f), s2(0.0f), s3(0.0f);
                for (uint d = 0u; d < nq8; ++d) {
                    const simdgroup_half8x8 qf = qw_mbsa_load_q_tile(qdev, QW_QPROJ_OUT, rl, cl, d * 8u, QW_HEAD_DIM, fullRowTile, rowLive);
                    simdgroup_half8x8 kf;
                    simdgroup_load(kf, kvbuf + 0u * 8u * QW_MBSA_MMA_STRIDE + d * 8u, QW_MBSA_MMA_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s0, qf, kf, s0);
                    simdgroup_load(kf, kvbuf + 1u * 8u * QW_MBSA_MMA_STRIDE + d * 8u, QW_MBSA_MMA_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s1, qf, kf, s1);
                    simdgroup_load(kf, kvbuf + 2u * 8u * QW_MBSA_MMA_STRIDE + d * 8u, QW_MBSA_MMA_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s2, qf, kf, s2);
                    simdgroup_load(kf, kvbuf + 3u * 8u * QW_MBSA_MMA_STRIDE + d * 8u, QW_MBSA_MMA_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s3, qf, kf, s3);
                }

                const bool isUnmasked = (sgMask == 0xFFu) && fullRowTile && (subValid == QW_MBSA_MMA_BK) && (n0 + QW_MBSA_MMA_BK <= pos + rowBase);
                const bool qSel = ((sgMask >> rl) & 1u) != 0u;
                const uint abs_rr = pos + rowBase + rl;
                float2 se[4];
                {
                    auto e0 = s0.thread_elements(); se[0] = float2(e0[0], e0[1]);
                    auto e1 = s1.thread_elements(); se[1] = float2(e1[0], e1[1]);
                    auto e2 = s2.thread_elements(); se[2] = float2(e2[0], e2[1]);
                    auto e3 = s3.thread_elements(); se[3] = float2(e3[0], e3[1]);
                }
                float mnew = mrow;
                #pragma unroll
                for (uint ik = 0u; ik < 4u; ++ik) {
                    if (isUnmasked) {
                        se[ik] *= scale2;
                    } else {
                        const uint cLocal0 = ik * 8u + cl;
                        const uint abs0 = n0 + cLocal0;
                        se[ik].x = (qSel && rowLive && cLocal0 < subValid && abs0 <= abs_rr) ? (se[ik].x * scale2) : -1e30f;
                        se[ik].y = (qSel && rowLive && (cLocal0 + 1u) < subValid && (abs0 + 1u) <= abs_rr) ? (se[ik].y * scale2) : -1e30f;
                    }
                    mnew = max(mnew, max(se[ik].x, se[ik].y));
                }
                mnew = max(mnew, simd_shuffle_xor(mnew, ushort(1)));
                mnew = max(mnew, simd_shuffle_xor(mnew, ushort(8)));

                float psum = 0.0f;
                auto makePt = [&](float2 s2v, thread simdgroup_half8x8& pt) {
                    const float x0 = (s2v.x > -1e29f) ? fast::exp2(s2v.x - mnew) : 0.0f;
                    const float x1 = (s2v.y > -1e29f) ? fast::exp2(s2v.y - mnew) : 0.0f;
                    psum += x0 + x1;
                    auto pe = pt.thread_elements();
                    pe[0] = half(x0); pe[1] = half(x1);
                    pt.thread_elements() = pe;
                };
                makePt(se[0], pt0); makePt(se[1], pt1); makePt(se[2], pt2); makePt(se[3], pt3);
                psum += simd_shuffle_xor(psum, ushort(1));
                psum += simd_shuffle_xor(psum, ushort(8));

                const bool grew = (mnew > mrow) && (mrow > -1e29f);
                corr = (mrow <= -1e29f) ? 0.0f : (grew ? fast::exp2(mrow - mnew) : 1.0f);
                lrow = lrow * corr + psum;
                mrow = mnew;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = tid; e < kLoadVec8; e += kThreads) {
                const uint kr = (QW_HEAD_DIM == 128u) ? (e >> 4u) : (e / VecPerRow);
                const uint dim0 = (QW_HEAD_DIM == 128u) ? ((e & 15u) << 3u) : ((e % VecPerRow) << 3u);
                const uint absKey = n0 + kr;
                const uint ob = kr * QW_MBSA_MMA_STRIDE + dim0;
                if (kr < subValid) {
                    const uint page = absKey >> 8u, slot = absKey & 255u;
                    const uint pvIdx = (uint)vtab[page];
                    if constexpr (MODE == 0u) {
                        const uint64_t rowOff = (uint64_t)slot * QW_ROW + (uint64_t)kvh * QW_HEAD_DIM + dim0;
                        device const half* sv = vpool + (uint64_t)pvIdx * QW_PGEL + rowOff;
                        *(threadgroup half4*)(kvbuf + ob)      = *(device const half4*)sv;
                        *(threadgroup half4*)(kvbuf + ob + 4u) = *(device const half4*)(sv + 4u);
                    } else if constexpr (MODE == 1u) {
                        qwg_q8_load8((const device char*)vpool, (uint64_t)pvIdx * QW_Q8_PGE, slot, kvh, dim0, kvbuf, ob);
                    } else {
                        qwg_q4_load8((const device uchar*)vpool, (uint64_t)pvIdx * QW_Q4_PGE, slot, kvh, dim0, kvbuf, ob);
                    }
                } else {
                    *(threadgroup half4*)(kvbuf + ob)      = half4(0.0h);
                    *(threadgroup half4*)(kvbuf + ob + 4u) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgMask != 0u) {
                #pragma unroll
                for (uint d = 0u; d < 16u; ++d) {
                    if (d < nq8) {
                        auto oe = oacc[d].thread_elements();
                        oe[0] *= corr; oe[1] *= corr;
                        oacc[d].thread_elements() = oe;
                        simdgroup_half8x8 vf;
                        simdgroup_load(vf, kvbuf + 0u * 8u * QW_MBSA_MMA_STRIDE + d * 8u, QW_MBSA_MMA_STRIDE);
                        simdgroup_multiply_accumulate(oacc[d], pt0, vf, oacc[d]);
                        simdgroup_load(vf, kvbuf + 1u * 8u * QW_MBSA_MMA_STRIDE + d * 8u, QW_MBSA_MMA_STRIDE);
                        simdgroup_multiply_accumulate(oacc[d], pt1, vf, oacc[d]);
                        simdgroup_load(vf, kvbuf + 2u * 8u * QW_MBSA_MMA_STRIDE + d * 8u, QW_MBSA_MMA_STRIDE);
                        simdgroup_multiply_accumulate(oacc[d], pt2, vf, oacc[d]);
                        simdgroup_load(vf, kvbuf + 3u * 8u * QW_MBSA_MMA_STRIDE + d * 8u, QW_MBSA_MMA_STRIDE);
                        simdgroup_multiply_accumulate(oacc[d], pt3, vf, oacc[d]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float rcp = (lrow > 0.0f) ? (1.0f / lrow) : 0.0f;
    threadgroup half* buf0 = kvbuf;
    threadgroup half* buf1 = kvbuf + tileRows * QW_HEAD_DIM;
    const uint numPasses = (QW_GQA_RATIO + 1u) / 2u;
    for (uint pass = 0u; pass < numPasses; ++pass) {
        const uint h0 = headBase + pass * 2u;
        const uint h1 = h0 + 1u;
        const bool hasH1 = (pass * 2u + 1u) < QW_GQA_RATIO;
        if ((sgi_h >> 1u) == pass) {
            threadgroup half* obuf = ((sgi_h & 1u) == 0u) ? buf0 : buf1;
            const uint rowInTile = sgi_local * 8u + rl;
            const uint rchunk = tile0 + rowInTile;
            if (rchunk < T) {
                const device half* grow = qgate + (uint64_t)rchunk * QW_QPROJ_OUT
                    + (uint64_t)head * QW_Q_STRIDE * QW_HEAD_DIM + QW_HEAD_DIM;
                #pragma unroll
                for (uint d = 0u; d < 16u; ++d) {
                    if (d < nq8) {
                        auto e = oacc[d].thread_elements();
                        const uint col0 = d * 8u + cl;
                        float sig0 = 1.0f, sig1 = 1.0f;
                        if (QW_HAS_Q_GATE) {
                            sig0 = 1.0f / (1.0f + metal::exp(-float(grow[col0])));
                            sig1 = 1.0f / (1.0f + metal::exp(-float(grow[col0 + 1u])));
                        }
                        obuf[rowInTile * QW_HEAD_DIM + col0]      = half(float(e[0]) * rcp * sig0);
                        obuf[rowInTile * QW_HEAD_DIM + col0 + 1u] = half(float(e[1]) * rcp * sig1);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint fwhtThreads = min(kThreads, 256u);
        if (tid < fwhtThreads) {
            for (uint e = tid; e < tileRows * QW_HEAD_DIM; e += fwhtThreads) {
                const uint rowInTile = (QW_HEAD_DIM == 128u) ? (e >> 7u) : (e / QW_HEAD_DIM);
                const uint r_out = tile0 + rowInTile;
                const uint c = (QW_HEAD_DIM == 128u) ? (e & 127u) : (e % QW_HEAD_DIM);
                const half rot0 = simd_fwht32(buf0[e], tid & 31u);
                const half rot1 = hasH1 ? simd_fwht32(buf1[e], tid & 31u) : half(0.0h);
                if (r_out < T) {
                    outp[(uint64_t)r_out * (QW_Q_HEADS * QW_HEAD_DIM) + h0 * QW_HEAD_DIM + c] = rot0;
                    if (hasH1) outp[(uint64_t)r_out * (QW_Q_HEADS * QW_HEAD_DIM) + h1 * QW_HEAD_DIM + c] = rot1;
                }
            }
        }
        if (pass + 1u < numPasses) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define QW_MBSA_MMA_PREFILL_ENTRY(SFX, MODE) \
kernel void qwg_mbsa_prefill_paged_mma##SFX( \
        const device half*  qgate          [[buffer(0)]], \
        const device half*  kpool          [[buffer(1)]], \
        const device half*  vpool          [[buffer(2)]], \
        const device int*   ktab           [[buffer(3)]], \
        const device int*   vtab           [[buffer(4)]], \
        device half*        outp           [[buffer(5)]], \
        constant uint&      pos            [[buffer(6)]], \
        constant uint&      T              [[buffer(7)]], \
        const device int*   tileBlockList  [[buffer(8)]], \
        const device uint*  tileBlockMask  [[buffer(9)]], \
        const device uint*  tileBlockCount [[buffer(10)]], \
        constant uint&      tileListStride [[buffer(11)]], \
        constant uint&      blockSize      [[buffer(12)]], \
        uint tid  [[thread_index_in_threadgroup]], \
        uint sgi  [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]], \
        uint3 tptg [[threads_per_threadgroup]], \
        uint3 tg  [[threadgroup_position_in_grid]]) { \
    threadgroup half kvbuf[QW_MBSA_MMA_BK * QW_MBSA_MMA_STRIDE]; \
    mbsa_prefill_paged_mma_body<MODE>(qgate, kpool, vpool, ktab, vtab, outp, pos, T, \
                                      tileBlockList, tileBlockMask, tileBlockCount, \
                                      tileListStride, blockSize, tid, sgi, lane, tptg.x, tg, kvbuf); \
}
QW_MBSA_MMA_PREFILL_ENTRY(_f16, 0u)
QW_MBSA_MMA_PREFILL_ENTRY(_q8,  1u)
QW_MBSA_MMA_PREFILL_ENTRY(_q4,  2u)
#undef QW_MBSA_MMA_PREFILL_ENTRY
