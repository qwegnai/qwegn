// qwattn_decode_general_shared.metal — Shared-prefix multi-row decode (T=2..8)
// for general GQA geometries (headDim 32..256, gqaRatio <= 16, optional SWA)
// with 32-lane hd<=128 specialization and warp-broadcast q8/q4 staging.
#include <metal_stdlib>
#include "include/qw_geometry_constants.metalh"
#include "include/qw_dequant.metalh"
#include "include/qw_kv_paged.metalh"
using namespace metal;

#define QW_MAXSPLITS 64u
#define QW_MAXKEYS   16u

template <uint ELEMS>
static inline void qwg_shared_merge_row(
        const thread float (&q)[ELEMS],
        const thread half (&kk)[ELEMS],
        const thread half (&vv)[ELEMS],
        thread float& m,
        thread float& l,
        thread float (&acc)[ELEMS]) {
    float pd = 0.0f;
    #pragma unroll
    for (uint i = 0; i < ELEMS; ++i) pd += q[i] * float(kk[i]);
    const float score = simd_sum(pd) * QW_ATTN_SCALE;
    const float mn = max(m, score);
    const float correction = score > m ? metal::exp(m - score) : 1.0f;
    const float p = metal::exp(score - mn);
    l = l * correction + p;
    #pragma unroll
    for (uint i = 0; i < ELEMS; ++i) acc[i] = acc[i] * correction + p * float(vv[i]);
    m = mn;
}

template <uint KV, uint ELEMS>
static inline void qwg_shared_load_pool_row(
        const device half* kpool, const device half* vpool,
        const device int* ktab, const device int* vtab,
        uint row, uint kvh, uint d0, bool live,
        thread half (&kk)[ELEMS], thread half (&vv)[ELEMS]) {
    if (live) {
        if constexpr (KV == 0u) {
            const uint off = (row & 255u) * QW_ROW + kvh * QW_HEAD_DIM + d0;
            const device half* kb = kpool + uint64_t(ktab[row >> 8]) * QW_PGEL + off;
            const device half* vb = vpool + uint64_t(vtab[row >> 8]) * QW_PGEL + off;
            if constexpr (ELEMS == 4u) {
                const half4 kh = *(const device half4*)kb;
                const half4 vh = *(const device half4*)vb;
                kk[0] = kh.x; kk[1] = kh.y; kk[2] = kh.z; kk[3] = kh.w;
                vv[0] = vh.x; vv[1] = vh.y; vv[2] = vh.z; vv[3] = vh.w;
            } else {
                qwg_unpack_u4_h8(*(const device uint4*)kb, kk);
                qwg_unpack_u4_h8(*(const device uint4*)vb, vv);
            }
        } else if constexpr (KV == 1u) {
            if constexpr (ELEMS == 4u) {
                qwg_q8_load4((const device char*)kpool, uint64_t(ktab[row >> 8]) * QW_Q8_PGE, row & 255u, kvh, d0, kk);
                qwg_q8_load4((const device char*)vpool, uint64_t(vtab[row >> 8]) * QW_Q8_PGE, row & 255u, kvh, d0, vv);
            } else {
                qwg_q8_load8((const device char*)kpool, uint64_t(ktab[row >> 8]) * QW_Q8_PGE, row & 255u, kvh, d0, kk);
                qwg_q8_load8((const device char*)vpool, uint64_t(vtab[row >> 8]) * QW_Q8_PGE, row & 255u, kvh, d0, vv);
            }
        } else {
            if constexpr (ELEMS == 4u) {
                qwg_q4_load4((const device uchar*)kpool, uint64_t(ktab[row >> 8]) * QW_Q4_PGE, row & 255u, kvh, d0, kk);
                qwg_q4_load4((const device uchar*)vpool, uint64_t(vtab[row >> 8]) * QW_Q4_PGE, row & 255u, kvh, d0, vv);
            } else {
                qwg_q4_load8((const device uchar*)kpool, uint64_t(ktab[row >> 8]) * QW_Q4_PGE, row & 255u, kvh, d0, kk);
                qwg_q4_load8((const device uchar*)vpool, uint64_t(vtab[row >> 8]) * QW_Q4_PGE, row & 255u, kvh, d0, vv);
            }
        }
    } else {
        #pragma unroll
        for (uint i = 0; i < ELEMS; ++i) { kk[i] = half(0.0h); vv[i] = half(0.0h); }
    }
}

template <uint B, uint KV, uint STAGE_DIM>
static inline void qwg_decode_general_shared_body(
        const device half* qgate, const device half* kpool, const device half* vpool,
        const device int* ktab, const device int* vtab,
        const device half* knew, const device half* vnew, device float* partials,
        uint C, uint splits, uint slidingWindow, uint tid, uint3 tg,
        threadgroup half* stageK, threadgroup half* stageV) {
    constexpr uint ELEMS = (STAGE_DIM <= 128u) ? 4u : 8u;
    const uint lane = tid & 31u, head = tg.x * QW_GQA_RATIO + (tid >> 5);
    const uint kvh = tg.x, d0 = lane * ELEMS;
    const bool live = d0 < QW_HEAD_DIM;
    const uint keysPerPhase = min(QW_MAXKEYS, 2u * QW_GQA_RATIO);
    const uint tptg = QW_GQA_RATIO * 32u;
    const uint vecsPerKey = QW_HEAD_DIM >> 3u;
    const uint totalVecs = keysPerPhase * vecsPerKey;
    const uint active0 = (slidingWindow > 0u) ? min(C + 1u, slidingWindow) : (C + 1u);
    const uint per = (active0 + splits - 1u) / splits;
    float q[B][ELEMS], m[B], l[B], acc[B][ELEMS];
    uint k0[B], cEnd[B], tiledEnd[B];
    #pragma unroll
    for (uint b = 0; b < B; ++b) {
        const uint kvEnd = C + b + 1u;
        const uint kvStart = (slidingWindow > 0u && kvEnd > slidingWindow) ? (kvEnd - slidingWindow) : 0u;
        k0[b] = min(kvStart + tg.y * per, kvEnd);
        const uint k1b = min(k0[b] + per, kvEnd);
        cEnd[b] = min(k1b, C + b);
        m[b] = -1e30f; l[b] = 0.0f;
        if (live) {
            const device half* qp = qgate + uint64_t(b) * QW_QPROJ_OUT + head * QW_Q_STRIDE * QW_HEAD_DIM + d0;
            if constexpr (ELEMS == 4u) {
                const half4 qh = *(const device half4*)qp;
                q[b][0] = float(qh.x); q[b][1] = float(qh.y); q[b][2] = float(qh.z); q[b][3] = float(qh.w);
            } else {
                #pragma unroll
                for (uint i = 0; i < 8u; ++i) q[b][i] = float(qp[i]);
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < ELEMS; ++i) q[b][i] = 0.0f;
        }
        #pragma unroll
        for (uint i = 0; i < ELEMS; ++i) acc[b][i] = 0.0f;
    }
    const uint tiledStart = k0[B - 1u];
    uint sharedEnd = tiledStart;
    #pragma unroll
    for (uint b = 0; b < B; ++b) {
        for (uint r = k0[b]; r < min(tiledStart, cEnd[b]); ++r) {
            half kk[ELEMS], vv[ELEMS];
            qwg_shared_load_pool_row<KV, ELEMS>(kpool, vpool, ktab, vtab, r, kvh, d0, live, kk, vv);
            qwg_shared_merge_row<ELEMS>(q[b], kk, vv, m[b], l[b], acc[b]);
        }
        tiledEnd[b] = tiledStart + ((cEnd[b] > tiledStart) ? ((cEnd[b] - tiledStart) / keysPerPhase) * keysPerPhase : 0u);
        sharedEnd = max(sharedEnd, tiledEnd[b]);
    }
    for (uint r = tiledStart; r < sharedEnd; r += keysPerPhase) {
        for (uint v = tid; v < totalVecs; v += tptg) {
            const uint keyIdx = v / vecsPerKey;
            const uint col = (v % vecsPerKey) << 3u;
            const uint row = r + keyIdx;
            const uint pk = (uint)ktab[row >> 8], pv = (uint)vtab[row >> 8];
            const uint e = keyIdx * STAGE_DIM + col;
            if constexpr (KV == 0u) {
                const uint off = (row & 255u) * QW_ROW + kvh * QW_HEAD_DIM + col;
                *(threadgroup uint4*)&stageK[e] = *(const device uint4*)(kpool + uint64_t(pk) * QW_PGEL + off);
                *(threadgroup uint4*)&stageV[e] = *(const device uint4*)(vpool + uint64_t(pv) * QW_PGEL + off);
            } else if constexpr (KV == 1u) {
                const uint slot = row & 255u;
                qwg_q8_load8((const device char*)kpool, uint64_t(pk) * QW_Q8_PGE, slot, kvh, col, stageK, e);
                qwg_q8_load8((const device char*)vpool, uint64_t(pv) * QW_Q8_PGE, slot, kvh, col, stageV, e);
            } else {
                const uint slot = row & 255u;
                qwg_q4_load8((const device uchar*)kpool, uint64_t(pk) * QW_Q4_PGE, slot, kvh, col, stageK, e);
                qwg_q4_load8((const device uchar*)vpool, uint64_t(pv) * QW_Q4_PGE, slot, kvh, col, stageV, e);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint b = 0; b < B; ++b) {
            if (r < tiledEnd[b]) {
                float myScore = -1e30f;
                float bm = -1e30f;
                for (uint j = 0; j < keysPerPhase; ++j) {
                    float pd = 0.0f;
                    if (live) {
                        threadgroup const half* ks = &stageK[j * STAGE_DIM + d0];
                        if constexpr (ELEMS == 4u) {
                            const half4 kh = *(threadgroup const half4*)ks;
                            pd = q[b][0] * float(kh.x) + q[b][1] * float(kh.y) + q[b][2] * float(kh.z) + q[b][3] * float(kh.w);
                        } else {
                            half kk[8];
                            qwg_unpack_u4_h8(*(threadgroup const uint4*)ks, kk);
                            #pragma unroll
                            for (uint i = 0; i < 8u; ++i) pd += q[b][i] * float(kk[i]);
                        }
                    }
                    const float sj = simd_sum(pd) * QW_ATTN_SCALE;
                    if (lane == j) myScore = sj;
                    bm = (j == 0u) ? sj : max(bm, sj);
                }
                const float mb = max(m[b], bm);
                float lp = 0.0f, op[ELEMS];
                #pragma unroll
                for (uint i = 0; i < ELEMS; ++i) op[i] = 0.0f;
                for (uint j = 0; j < keysPerPhase; ++j) {
                    const float pj = metal::exp(simd_broadcast(myScore, ushort(j)) - mb);
                    lp += pj;
                    if (live) {
                        threadgroup const half* vs = &stageV[j * STAGE_DIM + d0];
                        if constexpr (ELEMS == 4u) {
                            const half4 vh = *(threadgroup const half4*)vs;
                            op[0] += pj * float(vh.x); op[1] += pj * float(vh.y);
                            op[2] += pj * float(vh.z); op[3] += pj * float(vh.w);
                        } else {
                            half vv[8];
                            qwg_unpack_u4_h8(*(threadgroup const uint4*)vs, vv);
                            #pragma unroll
                            for (uint i = 0; i < 8u; ++i) op[i] += pj * float(vv[i]);
                        }
                    }
                }
                const float correction = metal::exp(m[b] - mb);
                l[b] = l[b] * correction + lp;
                #pragma unroll
                for (uint i = 0; i < ELEMS; ++i) acc[b][i] = acc[b][i] * correction + op[i];
                m[b] = mb;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint b = 0; b < B; ++b) {
        for (uint r = max(k0[b], tiledEnd[b]); r < cEnd[b]; ++r) {
            half kk[ELEMS], vv[ELEMS];
            qwg_shared_load_pool_row<KV, ELEMS>(kpool, vpool, ktab, vtab, r, kvh, d0, live, kk, vv);
            qwg_shared_merge_row<ELEMS>(q[b], kk, vv, m[b], l[b], acc[b]);
        }
        if (C + b >= k0[b] && (C + b - k0[b]) < per) {
            half kk[ELEMS], vv[ELEMS];
            if (live) {
                const device half* kb = knew + uint64_t(b) * QW_ROW + kvh * QW_HEAD_DIM + d0;
                const device half* vb = vnew + uint64_t(b) * QW_ROW + kvh * QW_HEAD_DIM + d0;
                if constexpr (ELEMS == 4u) {
                    const half4 kh = *(const device half4*)kb;
                    const half4 vh = *(const device half4*)vb;
                    kk[0] = kh.x; kk[1] = kh.y; kk[2] = kh.z; kk[3] = kh.w;
                    vv[0] = vh.x; vv[1] = vh.y; vv[2] = vh.z; vv[3] = vh.w;
                } else {
                    qwg_unpack_u4_h8(*(const device uint4*)kb, kk);
                    qwg_unpack_u4_h8(*(const device uint4*)vb, vv);
                }
            } else {
                #pragma unroll
                for (uint i = 0; i < ELEMS; ++i) { kk[i] = half(0.0h); vv[i] = half(0.0h); }
            }
            qwg_shared_merge_row<ELEMS>(q[b], kk, vv, m[b], l[b], acc[b]);
        }
        const uint splitStride = max(QW_MAXSPLITS, splits);
        device float* dst = partials + (uint64_t(b) * QW_Q_HEADS * splitStride + head * splitStride + tg.y) * (QW_HEAD_DIM + 2u);
        if (live) {
            #pragma unroll
            for (uint i = 0; i < ELEMS; ++i) dst[d0 + i] = acc[b][i];
        }
        if (lane == 0u) { dst[QW_HEAD_DIM] = m[b]; dst[QW_HEAD_DIM + 1u] = l[b]; }
    }
}

#define QW_GEN_SHARED_ENTRY(SFX_DIM, STAGE_DIM, B, KV, SFX_MODE) \
kernel void qwg_attn_decode_general_shared##SFX_DIM##_m##B##SFX_MODE( \
        const device half* qgate [[buffer(0)]], const device half* kpool [[buffer(1)]], \
        const device half* vpool [[buffer(2)]], const device int* ktab [[buffer(3)]], \
        const device int* vtab [[buffer(4)]], const device half* knew [[buffer(5)]], \
        const device half* vnew [[buffer(6)]], device float* partials [[buffer(7)]], \
        constant uint& C [[buffer(8)]], constant uint& splits [[buffer(9)]], \
        constant uint& slidingWindow [[buffer(10)]], \
        uint tid [[thread_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) { \
    threadgroup half stageK[QW_MAXKEYS * STAGE_DIM], stageV[QW_MAXKEYS * STAGE_DIM]; \
    qwg_decode_general_shared_body<B, KV, STAGE_DIM>(qgate, kpool, vpool, ktab, vtab, knew, vnew, \
                                                     partials, C, splits, slidingWindow, tid, tg, \
                                                     &stageK[0], &stageV[0]); \
}

#define QW_GEN_SHARED_FAMILY(SFX_DIM, STAGE_DIM, KV, SFX_MODE) \
QW_GEN_SHARED_ENTRY(SFX_DIM, STAGE_DIM, 2, KV, SFX_MODE) \
QW_GEN_SHARED_ENTRY(SFX_DIM, STAGE_DIM, 3, KV, SFX_MODE) \
QW_GEN_SHARED_ENTRY(SFX_DIM, STAGE_DIM, 4, KV, SFX_MODE) \
QW_GEN_SHARED_ENTRY(SFX_DIM, STAGE_DIM, 5, KV, SFX_MODE) \
QW_GEN_SHARED_ENTRY(SFX_DIM, STAGE_DIM, 6, KV, SFX_MODE) \
QW_GEN_SHARED_ENTRY(SFX_DIM, STAGE_DIM, 7, KV, SFX_MODE) \
QW_GEN_SHARED_ENTRY(SFX_DIM, STAGE_DIM, 8, KV, SFX_MODE)

QW_GEN_SHARED_FAMILY(, 256u, 0u,)
QW_GEN_SHARED_FAMILY(, 256u, 1u, _q8)
QW_GEN_SHARED_FAMILY(, 256u, 2u, _q4)
QW_GEN_SHARED_FAMILY(_hd128, 128u, 0u,)
QW_GEN_SHARED_FAMILY(_hd128, 128u, 1u, _q8)
QW_GEN_SHARED_FAMILY(_hd128, 128u, 2u, _q4)
#undef QW_GEN_SHARED_FAMILY
#undef QW_GEN_SHARED_ENTRY
