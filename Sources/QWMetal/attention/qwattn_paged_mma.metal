// qwattn_paged_mma.metal — Apple9+ simdgroup_half8x8 chunked dense and sparse
// FlashAttention prefill over paged KV cache (f16/q8/q4, GQA, Q-gate, FWHT).
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "include/qw_geometry_constants.metalh"
#include "include/qw_kv_paged.metalh"
#include "include/qw_dequant.metalh"

using namespace metal;

#define QW_MMA_BK 32u

static inline uint qw_paged_mma_row(uint l) {
    return ((l >> 4) & 1u) * 4u + ((l >> 2) & 1u) * 2u + ((l >> 1) & 1u);
}

static inline uint qw_paged_mma_col(uint l) {
    return ((l >> 3) & 1u) * 4u + (l & 1u) * 2u;
}

static inline void qw_sparse_resolve_slot_page(
    uint slotIdx, uint uCount, uint tailStart, uint totalSlots, uint kEnd,
    const device int* myList, const device int* ktab, const device int* vtab,
    uint tid, thread uint& outAbsKey, thread uint& outPk, thread uint& outPv
) {
    uint absKey = 0u, pk = 0u, pv = 0u;
    const bool needWarp = (QW_HEAD_DIM == 256u) || (QW_HEAD_DIM == 128u);
    const bool leader = (QW_HEAD_DIM == 256u) ? ((tid & 31u) == 0u)
                      : (QW_HEAD_DIM == 128u) ? ((tid & 15u) == 0u) : true;
    if (leader && slotIdx < totalSlots) {
        absKey = (slotIdx < uCount * 4u)
            ? (uint(myList[slotIdx >> 2u]) * 4u + (slotIdx & 3u))
            : (tailStart + (slotIdx - uCount * 4u));
        if (absKey < kEnd) {
            const uint page = absKey >> 8u;
            pk = (uint)ktab[page];
            pv = (uint)vtab[page];
        }
    }
    if (needWarp) {
        const ushort src = (QW_HEAD_DIM == 256u) ? ushort(0) : ushort(tid & 16u);
        absKey = simd_shuffle(absKey, src);
        pk = simd_shuffle(pk, src);
        pv = simd_shuffle(pv, src);
    }
    outAbsKey = absKey;
    outPk = pk;
    outPv = pv;
}

template <uint STAGE_HDIM, uint NQ8_HALF>
static inline __attribute__((always_inline)) void qw_paged_mma_epilogue_half(
    thread simdgroup_float8x8 (&oacc)[NQ8_HALF],
    uint dBase, float rcp, const device half* grow, threadgroup half* obuf,
    uint rowInTile, uint cl, uint nq8
) {
    #pragma unroll
    for (uint d = 0u; d < NQ8_HALF; d++) {
        const uint dg = dBase + d;
        if (dg < nq8) {
            auto e = oacc[d].thread_elements();
            const uint col0 = dg * 8u + cl;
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

template <uint STAGE_HDIM, uint NQ8_HALF, bool SPLIT_OACC, uint NQ8_HI>
static inline __attribute__((always_inline)) void qw_paged_mma_epilogue(
    thread simdgroup_float8x8 (&oaccLo)[NQ8_HALF],
    thread simdgroup_float8x8 (&oaccHi)[NQ8_HI],
    float lrow,
    const device half* qgate, device half* outp,
    uint tid, uint sgi, uint lane, uint3 tg, uint headsPerTG, uint tptg, uint T,
    threadgroup half* kvbuf
) {
    const bool twoSG = (tptg >= 64u * headsPerTG);
    const uint kThreads = twoSG ? (64u * headsPerTG) : (32u * headsPerTG);
    const uint tileRows = twoSG ? 16u : 8u;
    const uint kvh = tg.x % QW_KV_HEADS;
    const uint tile0 = (tg.x / QW_KV_HEADS) * tileRows;
    const uint headBase = kvh * QW_GQA_RATIO + tg.y * headsPerTG;
    const uint sgi_h = twoSG ? (sgi >> 1u) : sgi;
    const uint sgi_local = twoSG ? (sgi & 1u) : 0u;
    const uint head = headBase + sgi_h;
    const uint nq8 = QW_HEAD_DIM >> 3u;
    const uint rl = qw_paged_mma_row(lane), cl = qw_paged_mma_col(lane);
    const float rcp = (lrow > 0.0f) ? (1.0f / lrow) : 0.0f;
    threadgroup half* buf0 = kvbuf;
    threadgroup half* buf1 = kvbuf + tileRows * QW_HEAD_DIM;
    const uint numPasses = (headsPerTG + 1u) / 2u;
    for (uint pass = 0u; pass < numPasses; pass++) {
        const uint h0 = headBase + pass * 2u;
        const uint h1 = h0 + 1u;
        const bool hasH1 = (pass * 2u + 1u) < headsPerTG;
        if ((sgi_h >> 1u) == pass) {
            threadgroup half* obuf = ((sgi_h & 1u) == 0u) ? buf0 : buf1;
            const uint rowInTile = sgi_local * 8u + rl;
            const uint rchunk = tile0 + rowInTile;
            if (rchunk < T) {
                const device half* grow = qgate
                    + (uint64_t)rchunk * QW_QPROJ_OUT
                    + (uint64_t)head * QW_Q_STRIDE * QW_HEAD_DIM + QW_HEAD_DIM;
                qw_paged_mma_epilogue_half<STAGE_HDIM, NQ8_HALF>(oaccLo, 0u, rcp, grow, obuf, rowInTile, cl, nq8);
                if constexpr (SPLIT_OACC) {
                    qw_paged_mma_epilogue_half<STAGE_HDIM, NQ8_HI>(oaccHi, NQ8_HALF, rcp, grow, obuf, rowInTile, cl, nq8);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint fwhtThreads = min(kThreads, 256u);
        if (tid < fwhtThreads) {
            for (uint e = tid; e < tileRows * QW_HEAD_DIM; e += fwhtThreads) {
                const uint rowInTile = (QW_HEAD_DIM == 256u) ? (e >> 8u) : (e / QW_HEAD_DIM);
                const uint r_out = tile0 + rowInTile;
                const uint c = (QW_HEAD_DIM == 256u) ? (e & 255u) : (e % QW_HEAD_DIM);
                const half rot0 = simd_fwht32(buf0[e], tid & 31u);
                const half rot1 = hasH1 ? simd_fwht32(buf1[e], tid & 31u) : half(0.0h);
                if (r_out < T) {
                    outp[(uint64_t)r_out * (QW_Q_HEADS * QW_HEAD_DIM) + h0 * QW_HEAD_DIM + c] = rot0;
                    if (hasH1) {
                        outp[(uint64_t)r_out * (QW_Q_HEADS * QW_HEAD_DIM) + h1 * QW_HEAD_DIM + c] = rot1;
                    }
                }
            }
        }
        if (pass + 1u < numPasses) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

static inline __attribute__((always_inline)) simdgroup_half8x8 qw_paged_mma_load_q_tile(
    const device half* qdev, uint rl, uint cl,
    uint d, bool fullRowTile, bool rowLive
) {
    simdgroup_half8x8 qf;
    if (fullRowTile) {
        simdgroup_load(qf, qdev + d * 8u, QW_QPROJ_OUT);
    } else {
        auto qe = qf.thread_elements();
        const half2 q2 = rowLive
            ? *(const device half2*)(qdev + (uint64_t)rl * QW_QPROJ_OUT + cl + d * 8u)
            : half2(0.0h);
        qe[0] = q2[0]; qe[1] = q2[1];
        qf.thread_elements() = qe;
    }
    return qf;
}

static inline __attribute__((always_inline)) void qw_paged_mma_softmax_tile(
    float2 se, float mnew, thread float& psum, thread simdgroup_half8x8& pt
) {
    const float x0 = (se.x > -1e29f) ? fast::exp2(se.x - mnew) : 0.0f;
    const float x1 = (se.y > -1e29f) ? fast::exp2(se.y - mnew) : 0.0f;
    psum += x0 + x1;
    auto pe = pt.thread_elements();
    pe[0] = half(x0); pe[1] = half(x1);
    pt.thread_elements() = pe;
}

template <uint STAGE_STRIDE, uint NQ8_HALF>
static inline __attribute__((always_inline)) void qw_paged_mma_pv_half(
    thread simdgroup_float8x8 (&oacc)[NQ8_HALF],
    simdgroup_half8x8 pt0, simdgroup_half8x8 pt1, simdgroup_half8x8 pt2, simdgroup_half8x8 pt3,
    threadgroup half* kvbuf, uint dBase, uint nq8, float corr
) {
    #pragma unroll
    for (uint d = 0u; d < NQ8_HALF; d++) {
        const uint dg = dBase + d;
        if (dg < nq8) {
            auto oe = oacc[d].thread_elements();
            oe[0] *= corr; oe[1] *= corr;
            oacc[d].thread_elements() = oe;
            simdgroup_half8x8 vf;
            simdgroup_load(vf, kvbuf + 0u * 8u * STAGE_STRIDE + dg * 8u, STAGE_STRIDE);
            simdgroup_multiply_accumulate(oacc[d], pt0, vf, oacc[d]);
            simdgroup_load(vf, kvbuf + 1u * 8u * STAGE_STRIDE + dg * 8u, STAGE_STRIDE);
            simdgroup_multiply_accumulate(oacc[d], pt1, vf, oacc[d]);
            simdgroup_load(vf, kvbuf + 2u * 8u * STAGE_STRIDE + dg * 8u, STAGE_STRIDE);
            simdgroup_multiply_accumulate(oacc[d], pt2, vf, oacc[d]);
            simdgroup_load(vf, kvbuf + 3u * 8u * STAGE_STRIDE + dg * 8u, STAGE_STRIDE);
            simdgroup_multiply_accumulate(oacc[d], pt3, vf, oacc[d]);
        }
    }
}

template <uint MODE, uint STAGE_HDIM, uint STAGE_STRIDE>
METAL_FUNC void qwg_attn_prefill_paged_mma_pair_body(
    const device half* qgate, const device half* kpool, const device half* vpool,
    const device int* ktab, const device int* vtab, device half* outp,
    uint pos, uint T, uint slidingWindow,
    uint tid, uint sgi, uint lane, uint tptg, uint tgs_y, uint3 tg,
    threadgroup half* kvbuf
) {
    constexpr bool SPLIT_OACC = (STAGE_HDIM > 128u);
    constexpr uint NQ8_HALF = SPLIT_OACC ? (STAGE_HDIM >> 4u) : (STAGE_HDIM >> 3u);
    const uint headsPerTG = max(1u, QW_GQA_RATIO / max(1u, tgs_y));
    const bool twoSG = (tptg >= 64u * headsPerTG);
    const uint kThreads = twoSG ? (64u * headsPerTG) : (32u * headsPerTG);
    const uint tileRows = twoSG ? 16u : 8u;
    const uint num_groups = QW_KV_HEADS;
    const uint kvh = tg.x % num_groups;
    const uint tile0 = (tg.x / num_groups) * tileRows;
    const uint headBase = kvh * QW_GQA_RATIO + tg.y * headsPerTG;
    const uint kEnd = pos + min(tile0 + tileRows, T);

    const uint sgi_h = twoSG ? (sgi >> 1u) : sgi;
    const uint sgi_local = twoSG ? (sgi & 1u) : 0u;
    const uint head = headBase + sgi_h;
    const uint rowBase = tile0 + sgi_local * 8u;
    const float scale2 = QW_ATTN_SCALE * 1.4426950408889634f;
    const uint nq8 = QW_HEAD_DIM >> 3u;
    const uint rl = qw_paged_mma_row(lane), cl = qw_paged_mma_col(lane);
    const bool fullRowTile = (rowBase + 8u <= T);
    const bool rowLive = (rowBase + rl) < T;

    const device half* qdev = qgate + (uint64_t)rowBase * QW_QPROJ_OUT
                              + (uint64_t)head * QW_Q_STRIDE * QW_HEAD_DIM;

    simdgroup_float8x8 oaccLo[NQ8_HALF];
    simdgroup_float8x8 oaccHi[SPLIT_OACC ? NQ8_HALF : 1u];
    #pragma unroll
    for (uint d = 0u; d < NQ8_HALF; d++) oaccLo[d] = simdgroup_float8x8(0.0f);
    if constexpr (SPLIT_OACC) {
        #pragma unroll
        for (uint d = 0u; d < NQ8_HALF; d++) oaccHi[d] = simdgroup_float8x8(0.0f);
    }

    constexpr bool CACHE_Q = !SPLIT_OACC;
    simdgroup_half8x8 qTile[CACHE_Q ? NQ8_HALF : 1u];
    if constexpr (CACHE_Q) {
        #pragma unroll
        for (uint d = 0u; d < NQ8_HALF; d++) {
            if (d < nq8) qTile[d] = qw_paged_mma_load_q_tile(qdev, rl, cl, d, fullRowTile, rowLive);
        }
    }

    float mrow = -1e30f;
    float lrow = 0.0f;
    const uint kLoadVec8 = 4u * QW_HEAD_DIM;
    const uint kStartRaw = (slidingWindow > 0u && (pos + tile0 + 1u) > slidingWindow)
        ? ((pos + tile0 + 1u) - slidingWindow) : 0u;
    const uint nStart = kStartRaw & ~(QW_MMA_BK - 1u);

    for (uint n0 = nStart; n0 < kEnd; n0 += QW_MMA_BK) {
        const uint page = n0 >> 8u;
        const uint pk = (uint)ktab[page];
        for (uint e = tid; e < kLoadVec8; e += kThreads) {
            const uint VecPerRow = QW_HEAD_DIM >> 3u;
            const uint kr = (QW_HEAD_DIM == 256u) ? (e >> 5u) : (e / VecPerRow);
            const uint dim0 = (QW_HEAD_DIM == 256u) ? ((e & 31u) << 3u) : ((e % VecPerRow) << 3u);
            const uint absKey = n0 + kr;
            const uint ob = kr * STAGE_STRIDE + dim0;
            if (absKey < kEnd) {
                const uint slot = absKey & 255u;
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

        simdgroup_float8x8 s0(0.0f), s1(0.0f), s2(0.0f), s3(0.0f);
        if constexpr (CACHE_Q) {
            #pragma unroll
            for (uint d = 0u; d < NQ8_HALF; d++) {
                if (d < nq8) {
                    const simdgroup_half8x8 qf = qTile[d];
                    simdgroup_half8x8 kf;
                    simdgroup_load(kf, kvbuf + 0u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s0, qf, kf, s0);
                    simdgroup_load(kf, kvbuf + 1u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s1, qf, kf, s1);
                    simdgroup_load(kf, kvbuf + 2u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s2, qf, kf, s2);
                    simdgroup_load(kf, kvbuf + 3u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s3, qf, kf, s3);
                }
            }
        } else {
            for (uint d = 0u; d < nq8; d++) {
                const simdgroup_half8x8 qf = qw_paged_mma_load_q_tile(qdev, rl, cl, d, fullRowTile, rowLive);
                simdgroup_half8x8 kf;
                simdgroup_load(kf, kvbuf + 0u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, qf, kf, s0);
                simdgroup_load(kf, kvbuf + 1u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s1, qf, kf, s1);
                simdgroup_load(kf, kvbuf + 2u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s2, qf, kf, s2);
                simdgroup_load(kf, kvbuf + 3u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s3, qf, kf, s3);
            }
        }

        const uint maxRowPlus1 = pos + rowBase + 8u;
        const bool isUnmasked = fullRowTile
            && (n0 + QW_MMA_BK <= pos + rowBase)
            && (slidingWindow == 0u || maxRowPlus1 <= n0 + slidingWindow);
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
        for (uint ik = 0u; ik < 4u; ik++) {
            if (isUnmasked) {
                se[ik] *= scale2;
            } else {
                const uint col0 = n0 + ik * 8u + cl;
                const bool inW0 = (slidingWindow == 0u || (abs_rr - col0) < slidingWindow);
                const bool inW1 = (slidingWindow == 0u || (abs_rr - (col0 + 1u)) < slidingWindow);
                se[ik].x = (rowLive && col0 <= abs_rr && col0 < pos + T && inW0) ? (se[ik].x * scale2) : -1e30f;
                se[ik].y = (rowLive && (col0 + 1u) <= abs_rr && (col0 + 1u) < pos + T && inW1)
                         ? (se[ik].y * scale2) : -1e30f;
            }
            mnew = max(mnew, max(se[ik].x, se[ik].y));
        }
        mnew = max(mnew, simd_shuffle_xor(mnew, ushort(1)));
        mnew = max(mnew, simd_shuffle_xor(mnew, ushort(8)));

        float psum = 0.0f;
        simdgroup_half8x8 pt0, pt1, pt2, pt3;
        qw_paged_mma_softmax_tile(se[0], mnew, psum, pt0);
        qw_paged_mma_softmax_tile(se[1], mnew, psum, pt1);
        qw_paged_mma_softmax_tile(se[2], mnew, psum, pt2);
        qw_paged_mma_softmax_tile(se[3], mnew, psum, pt3);
        psum += simd_shuffle_xor(psum, ushort(1));
        psum += simd_shuffle_xor(psum, ushort(8));

        const bool grew = (mnew > mrow) && (mrow > -1e29f);
        const float corr = (mrow <= -1e29f) ? 0.0f : (grew ? fast::exp2(mrow - mnew) : 1.0f);
        lrow = lrow * corr + psum;
        mrow = mnew;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pvIdx = (uint)vtab[page];
        for (uint e = tid; e < kLoadVec8; e += kThreads) {
            const uint VecPerRow = QW_HEAD_DIM >> 3u;
            const uint kr = (QW_HEAD_DIM == 256u) ? (e >> 5u) : (e / VecPerRow);
            const uint dim0 = (QW_HEAD_DIM == 256u) ? ((e & 31u) << 3u) : ((e % VecPerRow) << 3u);
            const uint absKey = n0 + kr;
            const uint ob = kr * STAGE_STRIDE + dim0;
            if (absKey < kEnd) {
                const uint slot = absKey & 255u;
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

        qw_paged_mma_pv_half<STAGE_STRIDE, NQ8_HALF>(oaccLo, pt0, pt1, pt2, pt3, kvbuf, 0u, nq8, corr);
        if constexpr (SPLIT_OACC) {
            qw_paged_mma_pv_half<STAGE_STRIDE, NQ8_HALF>(oaccHi, pt0, pt1, pt2, pt3, kvbuf, NQ8_HALF, nq8, corr);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    qw_paged_mma_epilogue<STAGE_HDIM, NQ8_HALF, SPLIT_OACC>(
        oaccLo, oaccHi, lrow, qgate, outp, tid, sgi, lane, tg, headsPerTG, tptg, T, kvbuf);
}

#define QW_PAGED_MMA_PREFILL_ENTRY(SFX, MODE, STAGE_HDIM, STAGE_STRIDE) \
kernel void qwg_attn_prefill_paged_mma_pair##SFX( \
    const device half* qgate [[buffer(0)]], const device half* kpool [[buffer(1)]], \
    const device half* vpool [[buffer(2)]], const device int* ktab [[buffer(3)]], \
    const device int* vtab [[buffer(4)]], device half* outp [[buffer(5)]], \
    constant uint& pos [[buffer(6)]], constant uint& T [[buffer(7)]], \
    constant uint& slidingWindow [[buffer(8)]], \
    uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint3 tptg [[threads_per_threadgroup]], \
    uint3 tgs [[threadgroups_per_grid]], \
    uint3 tg [[threadgroup_position_in_grid]] \
) { \
    threadgroup half kvbuf[QW_MMA_BK * STAGE_STRIDE]; \
    qwg_attn_prefill_paged_mma_pair_body<MODE, STAGE_HDIM, STAGE_STRIDE>( \
        qgate, kpool, vpool, ktab, vtab, outp, pos, T, slidingWindow, tid, sgi, lane, tptg.x, tgs.y, tg, kvbuf); \
}
QW_PAGED_MMA_PREFILL_ENTRY(, 0u, 256u, 264u)
QW_PAGED_MMA_PREFILL_ENTRY(_q8, 1u, 256u, 264u)
QW_PAGED_MMA_PREFILL_ENTRY(_q4, 2u, 256u, 264u)
QW_PAGED_MMA_PREFILL_ENTRY(_hd128, 0u, 128u, 136u)
QW_PAGED_MMA_PREFILL_ENTRY(_hd128_q8, 1u, 128u, 136u)
QW_PAGED_MMA_PREFILL_ENTRY(_hd128_q4, 2u, 128u, 136u)
#undef QW_PAGED_MMA_PREFILL_ENTRY

template <uint MODE, uint STAGE_HDIM, uint STAGE_STRIDE>
METAL_FUNC void qwg_attn_prefill_paged_mma_sparse_body(
    const device half* qgate, const device half* kpool, const device half* vpool,
    const device int* ktab, const device int* vtab, device half* outp,
    uint pos, uint T, const device int* blockList, const device uint* blockCountBuf, uint listStride,
    uint tid, uint sgi, uint lane, uint tptg, uint tgs_y, uint3 tg,
    threadgroup half* kvbuf
) {
    constexpr bool SPLIT_OACC = (STAGE_HDIM > 128u);
    constexpr uint NQ8_HALF = SPLIT_OACC ? (STAGE_HDIM >> 4u) : (STAGE_HDIM >> 3u);
    const uint headsPerTG = max(1u, QW_GQA_RATIO / max(1u, tgs_y));
    const bool twoSG = (tptg >= 64u * headsPerTG);
    const uint kThreads = twoSG ? (64u * headsPerTG) : (32u * headsPerTG);
    const uint tileRows = twoSG ? 16u : 8u;
    const uint num_groups = QW_KV_HEADS;
    const uint kvh = tg.x % num_groups;
    const uint tile0 = (tg.x / num_groups) * tileRows;
    const uint headBase = kvh * QW_GQA_RATIO + tg.y * headsPerTG;
    const uint qRef = min(tile0 | 31u, T - 1u);
    const uint kEnd = pos + min(tile0 + tileRows, T);

    const uint totalCompleteBlocks = kEnd >> 2u;
    const device int* myList = blockList + (uint64_t)qRef * listStride;
    uint lo = 0u, hi = blockCountBuf[qRef];
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1u;
        if (uint(myList[mid]) < totalCompleteBlocks) lo = mid + 1u; else hi = mid;
    }
    const uint uCount = lo;
    const uint tailStart = totalCompleteBlocks * 4u;
    const uint nTail = (kEnd > tailStart) ? (kEnd - tailStart) : 0u;
    const uint totalSlots = uCount * 4u + nTail;

    const uint sgi_h = twoSG ? (sgi >> 1u) : sgi;
    const uint sgi_local = twoSG ? (sgi & 1u) : 0u;
    const uint head = headBase + sgi_h;
    const uint rowBase = tile0 + sgi_local * 8u;
    const float scale2 = QW_ATTN_SCALE * 1.4426950408889634f;
    const uint nq8 = QW_HEAD_DIM >> 3u;
    const uint rl = qw_paged_mma_row(lane), cl = qw_paged_mma_col(lane);
    const bool fullRowTile = (rowBase + 8u <= T);
    const bool rowLive = (rowBase + rl) < T;

    const device half* qdev = qgate + (uint64_t)rowBase * QW_QPROJ_OUT
                              + (uint64_t)head * QW_Q_STRIDE * QW_HEAD_DIM;

    simdgroup_float8x8 oaccLo[NQ8_HALF];
    simdgroup_float8x8 oaccHi[SPLIT_OACC ? NQ8_HALF : 1u];
    #pragma unroll
    for (uint d = 0u; d < NQ8_HALF; d++) oaccLo[d] = simdgroup_float8x8(0.0f);
    if constexpr (SPLIT_OACC) {
        #pragma unroll
        for (uint d = 0u; d < NQ8_HALF; d++) oaccHi[d] = simdgroup_float8x8(0.0f);
    }

    constexpr bool CACHE_Q = !SPLIT_OACC;
    simdgroup_half8x8 qTile[CACHE_Q ? NQ8_HALF : 1u];
    if constexpr (CACHE_Q) {
        #pragma unroll
        for (uint d = 0u; d < NQ8_HALF; d++) {
            if (d < nq8) qTile[d] = qw_paged_mma_load_q_tile(qdev, rl, cl, d, fullRowTile, rowLive);
        }
    }

    float mrow = -1e30f;
    float lrow = 0.0f;
    const uint kLoadVec8 = 4u * QW_HEAD_DIM;

    for (uint s0 = 0u; s0 < totalSlots; s0 += QW_MMA_BK) {
        for (uint e = tid; e < kLoadVec8; e += kThreads) {
            const uint VecPerRow = QW_HEAD_DIM >> 3u;
            const uint kr = (QW_HEAD_DIM == 256u) ? (e >> 5u) : (e / VecPerRow);
            const uint dim0 = (QW_HEAD_DIM == 256u) ? ((e & 31u) << 3u) : ((e % VecPerRow) << 3u);
            const uint slotIdx = s0 + kr;
            uint absKey, pk, pv;
            qw_sparse_resolve_slot_page(slotIdx, uCount, tailStart, totalSlots, kEnd,
                                        myList, ktab, vtab, tid, absKey, pk, pv);
            const uint ob = kr * STAGE_STRIDE + dim0;
            if (slotIdx < totalSlots && absKey < kEnd) {
                const uint slot = absKey & 255u;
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

        simdgroup_float8x8 st0(0.0f), st1(0.0f), st2(0.0f), st3(0.0f);
        if constexpr (CACHE_Q) {
            #pragma unroll
            for (uint d = 0u; d < NQ8_HALF; d++) {
                if (d < nq8) {
                    const simdgroup_half8x8 qf = qTile[d];
                    simdgroup_half8x8 kf;
                    simdgroup_load(kf, kvbuf + 0u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(st0, qf, kf, st0);
                    simdgroup_load(kf, kvbuf + 1u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(st1, qf, kf, st1);
                    simdgroup_load(kf, kvbuf + 2u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(st2, qf, kf, st2);
                    simdgroup_load(kf, kvbuf + 3u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(st3, qf, kf, st3);
                }
            }
        } else {
            for (uint d = 0u; d < nq8; d++) {
                const simdgroup_half8x8 qf = qw_paged_mma_load_q_tile(qdev, rl, cl, d, fullRowTile, rowLive);
                simdgroup_half8x8 kf;
                simdgroup_load(kf, kvbuf + 0u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(st0, qf, kf, st0);
                simdgroup_load(kf, kvbuf + 1u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(st1, qf, kf, st1);
                simdgroup_load(kf, kvbuf + 2u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(st2, qf, kf, st2);
                simdgroup_load(kf, kvbuf + 3u * 8u * STAGE_STRIDE + d * 8u, STAGE_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(st3, qf, kf, st3);
            }
        }

        const uint lastSlotInStep = s0 + QW_MMA_BK - 1u;
        const uint maxAbsKey = (lastSlotInStep < uCount * 4u)
            ? (uint(myList[lastSlotInStep >> 2u]) * 4u + (lastSlotInStep & 3u))
            : (tailStart + (lastSlotInStep - uCount * 4u));
        const bool isUnmasked = fullRowTile
            && (s0 + QW_MMA_BK <= totalSlots) && (maxAbsKey <= pos + rowBase);

        const uint abs_rr = pos + rowBase + rl;
        float2 se[4];
        {
            auto e0 = st0.thread_elements(); se[0] = float2(e0[0], e0[1]);
            auto e1 = st1.thread_elements(); se[1] = float2(e1[0], e1[1]);
            auto e2 = st2.thread_elements(); se[2] = float2(e2[0], e2[1]);
            auto e3 = st3.thread_elements(); se[3] = float2(e3[0], e3[1]);
        }
        float mnew = mrow;
        #pragma unroll
        for (uint ik = 0u; ik < 4u; ik++) {
            if (isUnmasked) {
                se[ik] *= scale2;
            } else {
                const uint slotC0 = s0 + ik * 8u + cl;
                const uint slotC1 = slotC0 + 1u;
                const uint abs0 = (slotC0 < uCount * 4u)
                    ? (uint(myList[slotC0 >> 2u]) * 4u + (slotC0 & 3u)) : (tailStart + (slotC0 - uCount * 4u));
                const uint abs1 = (slotC1 < uCount * 4u)
                    ? (uint(myList[slotC1 >> 2u]) * 4u + (slotC1 & 3u)) : (tailStart + (slotC1 - uCount * 4u));
                se[ik].x = (rowLive && slotC0 < totalSlots && abs0 <= abs_rr && abs0 < pos + T)
                         ? (se[ik].x * scale2) : -1e30f;
                se[ik].y = (rowLive && slotC1 < totalSlots && abs1 <= abs_rr && abs1 < pos + T)
                         ? (se[ik].y * scale2) : -1e30f;
            }
            mnew = max(mnew, max(se[ik].x, se[ik].y));
        }
        mnew = max(mnew, simd_shuffle_xor(mnew, ushort(1)));
        mnew = max(mnew, simd_shuffle_xor(mnew, ushort(8)));

        float psum = 0.0f;
        simdgroup_half8x8 pt0, pt1, pt2, pt3;
        qw_paged_mma_softmax_tile(se[0], mnew, psum, pt0);
        qw_paged_mma_softmax_tile(se[1], mnew, psum, pt1);
        qw_paged_mma_softmax_tile(se[2], mnew, psum, pt2);
        qw_paged_mma_softmax_tile(se[3], mnew, psum, pt3);
        psum += simd_shuffle_xor(psum, ushort(1));
        psum += simd_shuffle_xor(psum, ushort(8));

        const bool grew = (mnew > mrow) && (mrow > -1e29f);
        const float corr = (mrow <= -1e29f) ? 0.0f : (grew ? fast::exp2(mrow - mnew) : 1.0f);
        lrow = lrow * corr + psum;
        mrow = mnew;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < kLoadVec8; e += kThreads) {
            const uint VecPerRow = QW_HEAD_DIM >> 3u;
            const uint kr = (QW_HEAD_DIM == 256u) ? (e >> 5u) : (e / VecPerRow);
            const uint dim0 = (QW_HEAD_DIM == 256u) ? ((e & 31u) << 3u) : ((e % VecPerRow) << 3u);
            const uint slotIdx = s0 + kr;
            uint absKey, pk, pv;
            qw_sparse_resolve_slot_page(slotIdx, uCount, tailStart, totalSlots, kEnd,
                                        myList, ktab, vtab, tid, absKey, pk, pv);
            const uint ob = kr * STAGE_STRIDE + dim0;
            if (slotIdx < totalSlots && absKey < kEnd) {
                const uint slot = absKey & 255u;
                if constexpr (MODE == 0u) {
                    const uint64_t rowOff = (uint64_t)slot * QW_ROW + (uint64_t)kvh * QW_HEAD_DIM + dim0;
                    device const half* sv = vpool + (uint64_t)pv * QW_PGEL + rowOff;
                    *(threadgroup half4*)(kvbuf + ob)      = *(device const half4*)sv;
                    *(threadgroup half4*)(kvbuf + ob + 4u) = *(device const half4*)(sv + 4u);
                } else if constexpr (MODE == 1u) {
                    qwg_q8_load8((const device char*)vpool, (uint64_t)pv * QW_Q8_PGE, slot, kvh, dim0, kvbuf, ob);
                } else {
                    qwg_q4_load8((const device uchar*)vpool, (uint64_t)pv * QW_Q4_PGE, slot, kvh, dim0, kvbuf, ob);
                }
            } else {
                *(threadgroup half4*)(kvbuf + ob)      = half4(0.0h);
                *(threadgroup half4*)(kvbuf + ob + 4u) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        qw_paged_mma_pv_half<STAGE_STRIDE, NQ8_HALF>(oaccLo, pt0, pt1, pt2, pt3, kvbuf, 0u, nq8, corr);
        if constexpr (SPLIT_OACC) {
            qw_paged_mma_pv_half<STAGE_STRIDE, NQ8_HALF>(oaccHi, pt0, pt1, pt2, pt3, kvbuf, NQ8_HALF, nq8, corr);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    qw_paged_mma_epilogue<STAGE_HDIM, NQ8_HALF, SPLIT_OACC>(
        oaccLo, oaccHi, lrow, qgate, outp, tid, sgi, lane, tg, headsPerTG, tptg, T, kvbuf);
}

#define QW_PAGED_MMA_SPARSE_ENTRY(SFX, MODE, STAGE_HDIM, STAGE_STRIDE) \
kernel void qwg_attn_prefill_paged_mma_sparse_pair##SFX( \
    const device half* qgate [[buffer(0)]], const device half* kpool [[buffer(1)]], \
    const device half* vpool [[buffer(2)]], const device int* ktab [[buffer(3)]], \
    const device int* vtab [[buffer(4)]], device half* outp [[buffer(5)]], \
    constant uint& pos [[buffer(6)]], constant uint& T [[buffer(7)]], \
    const device int* blockList [[buffer(8)]], const device uint* blockCountBuf [[buffer(9)]], \
    constant uint& listStride [[buffer(10)]], \
    uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint3 tptg [[threads_per_threadgroup]], \
    uint3 tgs [[threadgroups_per_grid]], \
    uint3 tg [[threadgroup_position_in_grid]] \
) { \
    threadgroup half kvbuf[QW_MMA_BK * STAGE_STRIDE]; \
    qwg_attn_prefill_paged_mma_sparse_body<MODE, STAGE_HDIM, STAGE_STRIDE>( \
        qgate, kpool, vpool, ktab, vtab, outp, pos, T, blockList, blockCountBuf, listStride, \
        tid, sgi, lane, tptg.x, tgs.y, tg, kvbuf); \
}
QW_PAGED_MMA_SPARSE_ENTRY(, 0u, 256u, 264u)
QW_PAGED_MMA_SPARSE_ENTRY(_q8, 1u, 256u, 264u)
QW_PAGED_MMA_SPARSE_ENTRY(_q4, 2u, 256u, 264u)
QW_PAGED_MMA_SPARSE_ENTRY(_hd128, 0u, 128u, 136u)
QW_PAGED_MMA_SPARSE_ENTRY(_hd128_q8, 1u, 128u, 136u)
QW_PAGED_MMA_SPARSE_ENTRY(_hd128_q4, 2u, 128u, 136u)
#undef QW_PAGED_MMA_SPARSE_ENTRY
