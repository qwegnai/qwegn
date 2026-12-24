// qwattn_decode_general.metal — general GQA decode attention for headDim in
// 32..256 and gqaRatio <= 16 across f16/q8/q4 KV pools with 32-lane hd<=128
// utilization, warp-broadcast q8/q4 staging, and optional sliding window.
#include <metal_stdlib>
#include "include/qw_geometry_constants.metalh"
#include "include/qw_dequant.metalh"
#include "include/qw_kv_paged.metalh"
using namespace metal;

#define QW_MAXSPLITS 64u
#define QW_MAXKEYS   16u   // keys staged per phase: min(16, 2 × GQA ratio)

static inline float qwg_dec_logit_general(float v) {
    return simd_sum(v) * QW_ATTN_SCALE;
}

template <uint MODE, uint STAGE_DIM>
static inline void qwg_decode_general_body(
        const device half* qgate, device half* kpool, device half* vpool,
        const device int* ktab, const device int* vtab,
        const device half* knew, const device half* vnew, device float* partials,
        device half* outp,
        uint C, uint splits, uint slidingWindow, uint tid, uint3 tg,
        threadgroup half* stageK, threadgroup half* stageV,
        threadgroup uint* sPk, threadgroup uint* sPv) {
    constexpr uint ELEMS = (STAGE_DIM <= 128u) ? 4u : 8u;
    const uint sg   = tid >> 5;
    const uint lane = tid & 31u;
    const uint head = tg.x * QW_GQA_RATIO + sg;
    const uint kvh  = head / QW_GQA_RATIO;
    const uint d0   = lane * ELEMS;
    const bool live = d0 < QW_HEAD_DIM;

    const uint kvEnd = C + 1u;
    const uint kvStart = (slidingWindow > 0u && kvEnd > slidingWindow) ? (kvEnd - slidingWindow) : 0u;
    const uint activeKeys = kvEnd - kvStart;
    const uint per = (activeKeys + splits - 1u) / splits;
    const uint k0 = min(kvStart + tg.y * per, kvEnd);
    const uint k1 = min(k0 + per, kvEnd);
    const uint cEnd = min(k1, C);
    const uint keysPerPhase = min(QW_MAXKEYS, 2u * QW_GQA_RATIO);
    const uint tptg = QW_GQA_RATIO * 32u;
    const uint vecsPerKey = QW_HEAD_DIM >> 3u;
    const uint totalVecs = keysPerPhase * vecsPerKey;

    float qv[ELEMS];
    if (live) {
        device const half* qp = qgate + head * QW_Q_STRIDE * QW_HEAD_DIM + d0;
        if constexpr (ELEMS == 4u) {
            const half4 qh = *(device const half4*)qp;
            qv[0] = float(qh.x); qv[1] = float(qh.y); qv[2] = float(qh.z); qv[3] = float(qh.w);
        } else {
            #pragma unroll
            for (uint i = 0; i < 8u; i++) qv[i] = float(qp[i]);
        }
    } else {
        #pragma unroll
        for (uint i = 0; i < ELEMS; i++) qv[i] = 0.0f;
    }

    float m = -1e30f, lsum = 0.0f;
    float oacc[ELEMS];
    #pragma unroll
    for (uint i = 0; i < ELEMS; i++) oacc[i] = 0.0f;

    #define QW_MERGE(s, vv) {                                            \
        const float _mn = max(m, s);                                     \
        const float _c  = (s > m) ? metal::exp(m - s) : 1.0f;            \
        const float _p  = metal::exp(s - _mn);                           \
        lsum = lsum * _c + _p;                                           \
        _Pragma("unroll")                                                \
        for (uint _i = 0; _i < ELEMS; _i++) oacc[_i] = oacc[_i] * _c + _p * float(vv[_i]); \
        m = _mn;                                                         \
    }
    #define QW_DOT(kk) ({                                                \
        float _pd = 0.0f;                                                \
        _Pragma("unroll")                                                \
        for (uint _i = 0; _i < ELEMS; _i++) _pd += qv[_i] * float(kk[_i]); \
        qwg_dec_logit_general(_pd); })

    uint r = k0;
    if (r < cEnd && (cEnd - r) >= keysPerPhase) {
        if (tid < keysPerPhase) {
            const uint page = (r + tid) >> 8u;
            sPk[tid] = (uint)ktab[page];
            sPv[tid] = (uint)vtab[page];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (; r < cEnd && (cEnd - r) >= keysPerPhase; r += keysPerPhase) {
        for (uint v = tid; v < totalVecs; v += tptg) {
            const uint keyIdx = v / vecsPerKey;
            const uint col = (v % vecsPerKey) << 3u;
            const uint row = r + keyIdx;
            const uint pk = sPk[keyIdx], pv = sPv[keyIdx];
            const uint e = keyIdx * STAGE_DIM + col;
            if constexpr (MODE == 0u) {
                const uint off = (row & 255u) * QW_ROW + kvh * QW_HEAD_DIM + col;
                *(threadgroup uint4*)&stageK[e] = *(device const uint4*)(kpool + (uint64_t)pk * QW_PGEL + off);
                *(threadgroup uint4*)&stageV[e] = *(device const uint4*)(vpool + (uint64_t)pv * QW_PGEL + off);
            } else if constexpr (MODE == 1u) {
                const uint slot = row & 255u;
                qwg_q8_load8((const device char*)kpool, (uint64_t)pk * QW_Q8_PGE, slot, kvh, col, stageK, e);
                qwg_q8_load8((const device char*)vpool, (uint64_t)pv * QW_Q8_PGE, slot, kvh, col, stageV, e);
            } else {
                const uint slot = row & 255u;
                qwg_q4_load8((const device uchar*)kpool, (uint64_t)pk * QW_Q4_PGE, slot, kvh, col, stageK, e);
                qwg_q4_load8((const device uchar*)vpool, (uint64_t)pv * QW_Q4_PGE, slot, kvh, col, stageV, e);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float myScore = -1e30f;
        float bm = -1e30f;
        for (uint j = 0; j < keysPerPhase; j++) {
            threadgroup const half* ks = &stageK[j * STAGE_DIM + d0];
            float pd = 0.0f;
            if (live) {
                if constexpr (ELEMS == 4u) {
                    const half4 kh = *(threadgroup const half4*)ks;
                    pd = qv[0] * float(kh.x) + qv[1] * float(kh.y) + qv[2] * float(kh.z) + qv[3] * float(kh.w);
                } else {
                    half kk[8];
                    qwg_unpack_u4_h8(*(threadgroup const uint4*)ks, kk);
                    #pragma unroll
                    for (uint i = 0; i < 8u; i++) pd += qv[i] * float(kk[i]);
                }
            }
            const float sj = qwg_dec_logit_general(pd);
            if (lane == j) myScore = sj;
            bm = (j == 0u) ? sj : max(bm, sj);
        }
        const float Mb = max(m, bm);
        float lp = 0.0f;
        float op[ELEMS];
        #pragma unroll
        for (uint i = 0; i < ELEMS; i++) op[i] = 0.0f;
        for (uint j = 0; j < keysPerPhase; j++) {
            const float pj = metal::exp(simd_broadcast(myScore, ushort(j)) - Mb);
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
                    for (uint i = 0; i < 8u; i++) op[i] += pj * float(vv[i]);
                }
            }
        }
        if (Mb > m && m > -1e29f) {
            const float cb = metal::exp(m - Mb);
            lsum = lsum * cb + lp;
            #pragma unroll
            for (uint i = 0; i < ELEMS; i++) oacc[i] = oacc[i] * cb + op[i];
        } else {
            lsum += lp;
            #pragma unroll
            for (uint i = 0; i < ELEMS; i++) oacc[i] += op[i];
        }
        m = Mb;
        const uint nextR = r + keysPerPhase;
        if (nextR < cEnd && (cEnd - nextR) >= keysPerPhase && tid < keysPerPhase) {
            const uint page = (nextR + tid) >> 8u;
            sPk[tid] = (uint)ktab[page];
            sPv[tid] = (uint)vtab[page];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (; r < cEnd; r++) {
        half kk[ELEMS], vv[ELEMS];
        if (live) {
            if constexpr (MODE == 0u) {
                device const half* kb = kpool + (uint64_t)ktab[r >> 8] * QW_PGEL
                                      + (uint64_t)(r & 255u) * QW_ROW + kvh * QW_HEAD_DIM + d0;
                device const half* vb = vpool + (uint64_t)vtab[r >> 8] * QW_PGEL
                                      + (uint64_t)(r & 255u) * QW_ROW + kvh * QW_HEAD_DIM + d0;
                if constexpr (ELEMS == 4u) {
                    const half4 kh = *(device const half4*)kb;
                    const half4 vh = *(device const half4*)vb;
                    kk[0] = kh.x; kk[1] = kh.y; kk[2] = kh.z; kk[3] = kh.w;
                    vv[0] = vh.x; vv[1] = vh.y; vv[2] = vh.z; vv[3] = vh.w;
                } else {
                    qwg_unpack_u4_h8(*(device const uint4*)kb, kk);
                    qwg_unpack_u4_h8(*(device const uint4*)vb, vv);
                }
            } else if constexpr (MODE == 1u) {
                if constexpr (ELEMS == 4u) {
                    qwg_q8_load4((const device char*)kpool, uint64_t(ktab[r >> 8]) * QW_Q8_PGE, r & 255u, kvh, d0, kk);
                    qwg_q8_load4((const device char*)vpool, uint64_t(vtab[r >> 8]) * QW_Q8_PGE, r & 255u, kvh, d0, vv);
                } else {
                    qwg_q8_load8((const device char*)kpool, uint64_t(ktab[r >> 8]) * QW_Q8_PGE, r & 255u, kvh, d0, kk);
                    qwg_q8_load8((const device char*)vpool, uint64_t(vtab[r >> 8]) * QW_Q8_PGE, r & 255u, kvh, d0, vv);
                }
            } else {
                if constexpr (ELEMS == 4u) {
                    qwg_q4_load4((const device uchar*)kpool, uint64_t(ktab[r >> 8]) * QW_Q4_PGE, r & 255u, kvh, d0, kk);
                    qwg_q4_load4((const device uchar*)vpool, uint64_t(vtab[r >> 8]) * QW_Q4_PGE, r & 255u, kvh, d0, vv);
                } else {
                    qwg_q4_load8((const device uchar*)kpool, uint64_t(ktab[r >> 8]) * QW_Q4_PGE, r & 255u, kvh, d0, kk);
                    qwg_q4_load8((const device uchar*)vpool, uint64_t(vtab[r >> 8]) * QW_Q4_PGE, r & 255u, kvh, d0, vv);
                }
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < ELEMS; i++) { kk[i] = half(0.0h); vv[i] = half(0.0h); }
        }
        QW_MERGE(QW_DOT(kk), vv)
    }
    if (C >= k0 && C < k1) {
        half kk[ELEMS], vv[ELEMS];
        if (live) {
            device const half* kb = knew + kvh * QW_HEAD_DIM + d0;
            device const half* vb = vnew + kvh * QW_HEAD_DIM + d0;
            if constexpr (ELEMS == 4u) {
                const half4 kh = *(device const half4*)kb;
                const half4 vh = *(device const half4*)vb;
                kk[0] = kh.x; kk[1] = kh.y; kk[2] = kh.z; kk[3] = kh.w;
                vv[0] = vh.x; vv[1] = vh.y; vv[2] = vh.z; vv[3] = vh.w;
            } else {
                qwg_unpack_u4_h8(*(device const uint4*)kb, kk);
                qwg_unpack_u4_h8(*(device const uint4*)vb, vv);
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < ELEMS; i++) { kk[i] = half(0.0h); vv[i] = half(0.0h); }
        }
        QW_MERGE(QW_DOT(kk), vv)
    }
    #undef QW_MERGE
    #undef QW_DOT

    const uint splitStride = max(QW_MAXSPLITS, splits);
    device float* pb = partials + (head * splitStride + tg.y) * (QW_HEAD_DIM + 2u);
    if (live) {
        #pragma unroll
        for (uint i = 0; i < ELEMS; i++) pb[d0 + i] = oacc[i];
    }
    if (lane == 0u) { pb[QW_HEAD_DIM] = m; pb[QW_HEAD_DIM + 1u] = lsum; }

    if (splits == 1u) {
        half hv[ELEMS];
        if (live) {
            float gf[ELEMS];
            #pragma unroll
            for (uint i = 0; i < ELEMS; i++) gf[i] = 1.0f;
            if (QW_HAS_Q_GATE) {
                device const half* g4 = qgate + head * QW_Q_STRIDE * QW_HEAD_DIM + QW_HEAD_DIM + d0;
                #pragma unroll
                for (uint i = 0; i < ELEMS; i++) gf[i] = 1.0f / (1.0f + metal::exp(-float(g4[i])));
            }
            const float linv = (lsum > 0.0f) ? 1.0f / lsum : 0.0f;
            #pragma unroll
            for (uint i = 0; i < ELEMS; i++) hv[i] = half(oacc[i] * linv * gf[i]);
        } else {
            #pragma unroll
            for (uint i = 0; i < ELEMS; i++) hv[i] = half(0.0h);
        }
        if constexpr (ELEMS == 4u) {
            fwht32_h4_inplace(hv, lane);
        } else {
            fwht32_inplace(hv, lane);
        }
        if (live) {
            device half* ov = outp + head * QW_HEAD_DIM + d0;
            if constexpr (ELEMS == 4u) {
                *(device half4*)ov = half4(hv[0], hv[1], hv[2], hv[3]);
            } else {
                *(device uint4*)ov = qwg_pack_h8_u4(hv);
            }
        }
    }

    if (tg.y == 0u && sg == 0u) {
        if constexpr (MODE == 0u) {
            if (live) {
                device half* kw = kpool + (uint64_t)ktab[C >> 8] * QW_PGEL
                                  + (uint64_t)(C & 255u) * QW_ROW + kvh * QW_HEAD_DIM + d0;
                device half* vw = vpool + (uint64_t)vtab[C >> 8] * QW_PGEL
                                  + (uint64_t)(C & 255u) * QW_ROW + kvh * QW_HEAD_DIM + d0;
                if constexpr (ELEMS == 4u) {
                    *(device half4*)kw = *(device const half4*)(knew + kvh * QW_HEAD_DIM + d0);
                    *(device half4*)vw = *(device const half4*)(vnew + kvh * QW_HEAD_DIM + d0);
                } else {
                    *(device uint4*)kw = *(device const uint4*)(knew + kvh * QW_HEAD_DIM + d0);
                    *(device uint4*)vw = *(device const uint4*)(vnew + kvh * QW_HEAD_DIM + d0);
                }
            }
        } else if constexpr (MODE == 1u) {
            half kn[ELEMS], vn[ELEMS];
            float kMax = 0.0f, vMax = 0.0f;
            if (live) {
                #pragma unroll
                for (uint i = 0; i < ELEMS; i++) {
                    kn[i] = knew[kvh * QW_HEAD_DIM + d0 + i];
                    vn[i] = vnew[kvh * QW_HEAD_DIM + d0 + i];
                    kMax = fmax(kMax, qw_finite_abs(float(kn[i])));
                    vMax = fmax(vMax, qw_finite_abs(float(vn[i])));
                }
            }
            const float kSegMax = simd_max(kMax);
            const float vSegMax = simd_max(vMax);
            if (live) {
                if constexpr (ELEMS == 4u) {
                    qwg_q8_store_seg4((device char*)kpool, uint64_t(ktab[C >> 8]) * QW_Q8_PGE, C & 255u, kvh, d0, kn, kSegMax);
                    qwg_q8_store_seg4((device char*)vpool, uint64_t(vtab[C >> 8]) * QW_Q8_PGE, C & 255u, kvh, d0, vn, vSegMax);
                } else {
                    qwg_q8_store_seg((device char*)kpool, uint64_t(ktab[C >> 8]) * QW_Q8_PGE, C & 255u, kvh, d0, kn, kSegMax);
                    qwg_q8_store_seg((device char*)vpool, uint64_t(vtab[C >> 8]) * QW_Q8_PGE, C & 255u, kvh, d0, vn, vSegMax);
                }
            }
        } else {
            half kn[ELEMS], vn[ELEMS];
            float mnk = 1e30f, mxk = -1e30f, mnv4 = 1e30f, mxv4 = -1e30f;
            if (live) {
                #pragma unroll
                for (uint i = 0; i < ELEMS; i++) {
                    kn[i] = knew[kvh * QW_HEAD_DIM + d0 + i];
                    vn[i] = vnew[kvh * QW_HEAD_DIM + d0 + i];
                    qw_finite_minmax(float(kn[i]), mnk, mxk);
                    qw_finite_minmax(float(vn[i]), mnv4, mxv4);
                }
            }
            constexpr uint q4MaxSh = (ELEMS == 4u) ? 16u : 8u;
            #pragma unroll
            for (uint sh = 1u; sh <= q4MaxSh; sh <<= 1) {
                mnk = fmin(mnk, simd_shuffle_xor(mnk, sh)); mxk = fmax(mxk, simd_shuffle_xor(mxk, sh));
                mnv4 = fmin(mnv4, simd_shuffle_xor(mnv4, sh)); mxv4 = fmax(mxv4, simd_shuffle_xor(mxv4, sh));
            }
            if (live) {
                if constexpr (ELEMS == 4u) {
                    qwg_q4_store_seg4((device uchar*)kpool, uint64_t(ktab[C >> 8]) * QW_Q4_PGE, C & 255u, kvh, d0, kn, mnk, mxk);
                    qwg_q4_store_seg4((device uchar*)vpool, uint64_t(vtab[C >> 8]) * QW_Q4_PGE, C & 255u, kvh, d0, vn, mnv4, mxv4);
                } else {
                    qwg_q4_store_seg((device uchar*)kpool, uint64_t(ktab[C >> 8]) * QW_Q4_PGE, C & 255u, kvh, d0, kn, mnk, mxk);
                    qwg_q4_store_seg((device uchar*)vpool, uint64_t(vtab[C >> 8]) * QW_Q4_PGE, C & 255u, kvh, d0, vn, mnv4, mxv4);
                }
            }
        }
    }
}

#define QW_DECODE_GENERAL_ENTRY(NAME, MODE, STAGE_DIM) \
kernel void NAME( \
        const device half* qgate [[buffer(0)]], \
        device half* kpool [[buffer(1)]], \
        device half* vpool [[buffer(2)]], \
        const device int* ktab [[buffer(3)]], \
        const device int* vtab [[buffer(4)]], \
        const device half* knew [[buffer(5)]], \
        const device half* vnew [[buffer(6)]], \
        device float* partials [[buffer(7)]], \
        constant uint& C [[buffer(8)]], \
        constant uint& splits [[buffer(9)]], \
        device half* outp [[buffer(10)]], \
        constant uint& slidingWindow [[buffer(11)]], \
        uint tid [[thread_index_in_threadgroup]], \
        uint3 tg [[threadgroup_position_in_grid]]) { \
    threadgroup half stageK[QW_MAXKEYS * STAGE_DIM], stageV[QW_MAXKEYS * STAGE_DIM]; \
    threadgroup uint sPk[QW_MAXKEYS], sPv[QW_MAXKEYS]; \
    qwg_decode_general_body<MODE, STAGE_DIM>(qgate, kpool, vpool, ktab, vtab, knew, vnew, partials, outp, \
                                             C, splits, slidingWindow, tid, tg, &stageK[0], &stageV[0], \
                                             &sPk[0], &sPv[0]); \
}

QW_DECODE_GENERAL_ENTRY(qwg_attn_decode_general, 0u, 256u)
QW_DECODE_GENERAL_ENTRY(qwg_attn_decode_general_q8, 1u, 256u)
QW_DECODE_GENERAL_ENTRY(qwg_attn_decode_general_q4, 2u, 256u)
QW_DECODE_GENERAL_ENTRY(qwg_attn_decode_general_hd128, 0u, 128u)
QW_DECODE_GENERAL_ENTRY(qwg_attn_decode_general_hd128_q8, 1u, 128u)
QW_DECODE_GENERAL_ENTRY(qwg_attn_decode_general_hd128_q4, 2u, 128u)
#undef QW_DECODE_GENERAL_ENTRY

static inline void qwg_decode_combine_general_row(
        const device half* qgateRow,
        device half* outRow,
        const device float* partialsRow,
        uint splits,
        uint splitStride,
        uint head,
        uint lane) {
    const uint d0 = lane * 8u;
    if (d0 >= QW_HEAD_DIM) return;
    const device float* base = partialsRow + head * (splitStride * (QW_HEAD_DIM + 2u));

    float M = -1e30f;
    for (uint i = 0; i < splits; i++) {
        const float mi = base[i * (QW_HEAD_DIM + 2u) + QW_HEAD_DIM];
        if (mi > M) M = mi;
    }
    float L = 0.0f;
    float o[8];
    #pragma unroll
    for (uint j = 0; j < 8u; j++) o[j] = 0.0f;
    for (uint i = 0; i < splits; i++) {
        device const float* row = base + i * (QW_HEAD_DIM + 2u);
        const float mi = row[QW_HEAD_DIM];
        if (mi <= -1e29f) continue;
        const float w = metal::exp(mi - M);
        L += row[QW_HEAD_DIM + 1u] * w;
        device const float* ob = row + d0;
        #pragma unroll
        for (uint j = 0; j < 8u; j++) o[j] += w * ob[j];
    }
    float gf[8];
    #pragma unroll
    for (uint i = 0; i < 8u; i++) gf[i] = 1.0f;
    if (QW_HAS_Q_GATE) {
        device const half* g4 = qgateRow + head * QW_Q_STRIDE * QW_HEAD_DIM + QW_HEAD_DIM + d0;
        half gg[8];
        #pragma unroll
        for (uint i = 0; i < 8u; i++) gg[i] = g4[i];
        #pragma unroll
        for (uint i = 0; i < 8u; i++) gf[i] = 1.0f / (1.0f + metal::exp(-float(gg[i])));
    }
    const float linv = (L > 0.0f) ? 1.0f / L : 0.0f;
    half hv[8];
    #pragma unroll
    for (uint i = 0; i < 8u; i++) hv[i] = half(o[i] * linv * gf[i]);
    fwht32_inplace(hv, lane);
    device half* ov = outRow + head * QW_HEAD_DIM + d0;
    *(device uint4*)ov = qwg_pack_h8_u4(hv);
}

kernel void qwg_attn_decode_combine_general(
        const device half* qgate [[buffer(0)]],
        device half* outp [[buffer(1)]],
        const device float* partials [[buffer(2)]],
        constant uint& splits [[buffer(3)]],
        uint lane [[thread_index_in_threadgroup]],
        uint3 tg [[threadgroup_position_in_grid]]) {
    const uint splitStride = max(QW_MAXSPLITS, splits);
    qwg_decode_combine_general_row(qgate, outp, partials, splits, splitStride, tg.x, lane);
}

kernel void qwg_attn_decode_combine_batched_general(
        const device half* qgate [[buffer(0)]],
        device half* outp [[buffer(1)]],
        const device float* partials [[buffer(2)]],
        constant uint& splits [[buffer(3)]],
        uint lane [[thread_index_in_threadgroup]],
        uint3 tg [[threadgroup_position_in_grid]]) {
    const uint head = tg.x;
    const uint qi = tg.y;
    const uint splitStride = max(QW_MAXSPLITS, splits);
    const device half* qgateRow = qgate + (uint64_t)qi * QW_QPROJ_OUT;
    device half* outRow = outp + (uint64_t)qi * (QW_Q_HEADS * QW_HEAD_DIM);
    const device float* partialsRow = partials + (uint64_t)qi * (QW_Q_HEADS * splitStride * (QW_HEAD_DIM + 2u));
    qwg_decode_combine_general_row(qgateRow, outRow, partialsRow, splits, splitStride, head, lane);
}
