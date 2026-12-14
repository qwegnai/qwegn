// qwattn_sparse_mma.metal — Apple7-9 simdgroup_half8x8 sparse gated attention (headDim = 256, gqa <= 16).
// 4 simdgroups (128T) run Q*K^T and P*V in 16x128 half stages over f32/f16/q8/q4 KV caches.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "include/qw_weight_basis.metalh"
using namespace metal;

template <uint KV_MODE>
METAL_FUNC half2 qwg_mma_kv_meta_half(device const half* meta, uint64_t seg, uint dh) {
    if constexpr (KV_MODE == 2u) {
        return half2(meta[seg], 0.0h);
    } else if constexpr (KV_MODE == 3u) {
        return ((device const half2*)meta)[seg * 2ull + uint64_t(dh)];
    } else {
        return half2(1.0h, 0.0h);
    }
}

template <uint KV_MODE>
METAL_FUNC vec<half, 8> qwg_mma_kv_load_vec8(device const uchar* buf, uint64_t seg, uint d0, half2 m) {
    constexpr uint D = 256u;
    if constexpr (KV_MODE == 0u) {
        device const float* row = ((device const float*)buf) + seg * D + d0;
        const float4 lo = *(device const float4*)row;
        const float4 hi = *(device const float4*)(row + 4u);
        return vec<half, 8>(half(lo.x), half(lo.y), half(lo.z), half(lo.w),
                            half(hi.x), half(hi.y), half(hi.z), half(hi.w));
    } else if constexpr (KV_MODE == 1u) {
        return *(device const vec<half, 8>*)(((device const half*)buf) + seg * D + d0);
    } else if constexpr (KV_MODE == 2u) {
        device const char* row = ((device const char*)buf) + seg * D + d0;
        const char4 c0 = *(device const char4*)row;
        const char4 c1 = *(device const char4*)(row + 4u);
        const half sc = m.x;
        return vec<half, 8>(half(c0.x) * sc, half(c0.y) * sc, half(c0.z) * sc, half(c0.w) * sc,
                            half(c1.x) * sc, half(c1.y) * sc, half(c1.z) * sc, half(c1.w) * sc);
    } else {
        const uchar4 b4 = *(device const uchar4*)(buf + seg * (D / 2u) + (d0 >> 1u));
        const half sc = m.x, mn = m.y;
        return vec<half, 8>(fma(half(b4.x & 0x0Fu), sc, mn), fma(half(b4.x >> 4u), sc, mn),
                            fma(half(b4.y & 0x0Fu), sc, mn), fma(half(b4.y >> 4u), sc, mn),
                            fma(half(b4.z & 0x0Fu), sc, mn), fma(half(b4.z >> 4u), sc, mn),
                            fma(half(b4.w & 0x0Fu), sc, mn), fma(half(b4.w >> 4u), sc, mn));
    }
}

template <uint KV_MODE>
METAL_FUNC void qwg_mma_load_kv_half(device const uchar* buf, device const half* meta,
                                     threadgroup const uint* tgRow, uint nkv, uint kvh,
                                     uint s0, uint sEnd, uint dh, uint tid, threadgroup half* kvTile) {
    for (uint i = tid; i < 256u; i += 128u) {
        const uint r = i >> 4u, c8 = (i & 15u) * 8u;
        half4 h0 = half4(0.0h), h1 = half4(0.0h);
        if (s0 + r < sEnd) {
            const uint64_t seg = uint64_t(tgRow[r]) * uint64_t(nkv) + uint64_t(kvh);
            const half2 m = qwg_mma_kv_meta_half<KV_MODE>(meta, seg, dh);
            const vec<half, 8> v8 = qwg_mma_kv_load_vec8<KV_MODE>(buf, seg, dh * 128u + c8, m);
            h0 = half4(v8[0], v8[1], v8[2], v8[3]);
            h1 = half4(v8[4], v8[5], v8[6], v8[7]);
        }
        threadgroup half4* dst = (threadgroup half4*)(kvTile + r * 136u + c8);
        dst[0] = h0;
        dst[1] = h1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

METAL_FUNC void qwg_mma_pv_dh(thread simdgroup_float8x8 (&oacc)[4],
                              simdgroup_half8x8 pf0, simdgroup_half8x8 pf1,
                              threadgroup const half* kvTile, uint sg, float corr) {
    #pragma unroll
    for (uint b = 0u; b < 4u; ++b) {
        const uint col = sg * 32u + b * 8u;
        simdgroup_half8x8 vf0, vf1;
        simdgroup_load(vf0, kvTile + col, 136u);
        simdgroup_load(vf1, kvTile + 8u * 136u + col, 136u);
        auto e = oacc[b].thread_elements();
        e[0] *= corr; e[1] *= corr;
        oacc[b].thread_elements() = e;
        simdgroup_multiply_accumulate(oacc[b], pf0, vf0, oacc[b]);
        simdgroup_multiply_accumulate(oacc[b], pf1, vf1, oacc[b]);
    }
}

METAL_FUNC void qwg_mma_store_split_dh(thread const simdgroup_float8x8 (&oacc)[4],
                                       device float* partO, size_t baseOff, uint dh,
                                       uint sg, uint rl, uint cl, uint gqa, uint rowOff) {
    const uint hr = rowOff + rl;
    if (hr >= gqa) return;
    #pragma unroll
    for (uint b = 0u; b < 4u; ++b) {
        const auto e = oacc[b].thread_elements();
        const uint col = dh * 128u + sg * 32u + b * 8u + cl;
        *(device float2*)(partO + baseOff + col) = float2(e[0], e[1]);
    }
}

METAL_FUNC void qwg_mma_epilogue_row8(thread const simdgroup_float8x8 (&oLo)[4],
                                      thread const simdgroup_float8x8 (&oHi)[4],
                                      device const float* gate, device float* out,
                                      device half* out16, uint hasOut16,
                                      uint tq, uint nh, uint kvh, uint gqa, uint rowOff,
                                      uint sg, uint lane, uint rl, uint cl,
                                      threadgroup const float* lH, threadgroup float* outBuf) {
    const float invL = (lH[rowOff + rl] > 0.0f) ? (1.0f / lH[rowOff + rl]) : 0.0f;
    #pragma unroll
    for (uint b = 0u; b < 4u; ++b) {
        const auto e0 = oLo[b].thread_elements();
        const uint c0 = sg * 32u + b * 8u + cl;
        *(threadgroup float2*)(outBuf + rl * 256u + c0) = float2(e0[0] * invL, e0[1] * invL);
        const auto e1 = oHi[b].thread_elements();
        *(threadgroup float2*)(outBuf + rl * 256u + 128u + c0) = float2(e1[0] * invL, e1[1] * invL);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(disable)
    for (uint j = 0u; j < 2u; ++j) {
        const uint hr = rowOff + sg * 2u + j;
        if (hr < gqa) {
            const uint h = kvh * gqa + hr;
            const size_t rowBase = size_t(tq * nh + h) * 256u;
            #pragma unroll
            for (uint blk = 0u; blk < 8u; ++blk) {
                const uint d = blk * 32u + lane;
                float v = outBuf[(sg * 2u + j) * 256u + d];
                v /= (1.0f + exp(-gate[rowBase + d]));
                v = qwg_fwht32_lane_f32(v, lane);
                if (hasOut16 != 0u) out16[rowBase + d] = half(v);
                else                out[rowBase + d] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint KV_MODE, bool SPLIT>
static inline void qwg_attn_sparse_gated_mma_impl(device const float* q,
                                                  device const uchar* k,
                                                  device const uchar* v,
                                                  device const float* gate,
                                                  device const int*   list,
                                                  device float*       out,
                                                  uint T, uint nh, uint nkv, uint pos0,
                                                  device const half*  kMeta,
                                                  device const half*  vMeta,
                                                  device half*        out16,
                                                  uint                hasOut16,
                                                  device float*       partO,
                                                  device float2*      partML,
                                                  uint                splits,
                                                  threadgroup half*   qTile,
                                                  threadgroup half*   kvTile,
                                                  threadgroup float*  sBuf,
                                                  threadgroup half*   pBuf,
                                                  threadgroup float*  mH,
                                                  threadgroup float*  lH,
                                                  threadgroup float*  corrH,
                                                  threadgroup uint*   tgRow,
                                                  uint3 tg, uint tid, uint sg, uint lane) {
    constexpr uint D = 256u;
    constexpr uint TOPK = 512u;
    const uint tq = tg.x, kvh = tg.y;
    if (tq >= T || kvh >= nkv) return;
    if constexpr (SPLIT) {
        if (tg.z >= splits) return;
    } else {
        (void)partO; (void)partML; (void)splits;
    }
    const uint gqa = nh / nkv;
    const bool gqa8 = (gqa <= 8u);
    const uint pq = pos0 + tq;
    const uint complete = (pq + 1u) >> 2u;
    const uint nsel = QW_QSA_ENABLED ? min(TOPK, complete) : complete;
    const uint ntail = (pq + 1u) - (complete << 2u);
    const uint total = nsel * 4u + ntail;
    uint sBegin = 0u, sEnd = total;
    if constexpr (SPLIT) {
        const uint chunk = (((total + splits - 1u) / splits) + 15u) & ~15u;
        sBegin = min(total, tg.z * chunk);
        sEnd = min(total, sBegin + chunk);
        if (sBegin >= sEnd) {
            if (tid < gqa) partML[(tq * nh + kvh * gqa + tid) * splits + tg.z] = float2(-1e30f, 0.0f);
            return;
        }
    }

    if (tid < 16u) { mH[tid] = -1e30f; lH[tid] = 0.0f; corrH[tid] = 0.0f; }
    for (uint i = tid; i < 16u * 32u; i += 128u) {
        const uint hr = i >> 5u, d0 = (i & 31u) * 8u;
        half4 h0 = half4(0.0h), h1 = half4(0.0h);
        if (hr < gqa) {
            device const float* qp = q + size_t(tq * nh + kvh * gqa + hr) * D + d0;
            const float4 f0 = *(device const float4*)qp;
            const float4 f1 = *(device const float4*)(qp + 4u);
            h0 = half4(half(f0.x), half(f0.y), half(f0.z), half(f0.w));
            h1 = half4(half(f1.x), half(f1.y), half(f1.z), half(f1.w));
        }
        threadgroup half4* dst = (threadgroup half4*)(qTile + hr * 264u + d0);
        dst[0] = h0; dst[1] = h1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o0Lo[4], o0Hi[4], o1Lo[4], o1Hi[4];
    #pragma unroll
    for (uint b = 0u; b < 4u; ++b) {
        o0Lo[b] = simdgroup_float8x8(0.0f); o0Hi[b] = simdgroup_float8x8(0.0f);
        o1Lo[b] = simdgroup_float8x8(0.0f); o1Hi[b] = simdgroup_float8x8(0.0f);
    }

    const uint rl = ((lane >> 4u) & 1u) * 4u + ((lane >> 2u) & 1u) * 2u + ((lane >> 1u) & 1u);
    const uint cl = ((lane >> 3u) & 1u) * 4u + (lane & 1u) * 2u;
    const uint sHb = sg & 1u, sTb = sg >> 1u;
    const float scale2 = rsqrt(float(D)) * 1.4426950408889634f;
    device const int* blk = list + size_t(tq) * TOPK;

    for (uint s0 = sBegin; s0 < sEnd; s0 += 16u) {
        if (tid < 16u) {
            const uint slot = s0 + tid;
            uint row = 0u;
            if (slot < sEnd) {
                const uint blkIdx = (slot < nsel * 4u)
                    ? ((!QW_QSA_ENABLED || complete <= TOPK) ? (slot >> 2u) : uint(blk[slot >> 2u])) : complete;
                row = min(blkIdx * 4u + (slot & 3u), pq);
            }
            tgRow[tid] = row;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 sacc = simdgroup_float8x8(0.0f);
        #pragma clang loop unroll(disable)
        for (uint dh = 0u; dh < 2u; ++dh) {
            qwg_mma_load_kv_half<KV_MODE>(k, kMeta, tgRow, nkv, kvh, s0, sEnd, dh, tid, kvTile);
            #pragma unroll
            for (uint kSub = 0u; kSub < 16u; ++kSub) {
                simdgroup_half8x8 qf, kf;
                simdgroup_load(qf, qTile + sHb * 8u * 264u + dh * 128u + kSub * 8u, 264u);
                simdgroup_load(kf, kvTile + sTb * 8u * 136u + kSub * 8u, 136u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sacc, qf, kf, sacc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(sacc, sBuf + sHb * 8u * 16u + sTb * 8u, 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint hr = tid >> 3u, c0 = (tid & 7u) * 2u;
            const float a = (s0 + c0 < sEnd) ? (sBuf[hr * 16u + c0] * scale2) : -1e30f;
            const float b = (s0 + c0 + 1u < sEnd) ? (sBuf[hr * 16u + c0 + 1u] * scale2) : -1e30f;
            float mx = max(a, b);
            mx = max(mx, simd_shuffle_xor(mx, 1u));
            mx = max(mx, simd_shuffle_xor(mx, 2u));
            mx = max(mx, simd_shuffle_xor(mx, 4u));
            const float mOld = mH[hr];
            const float mNew = max(mOld, mx);
            const float pa = (mNew <= -1e29f || a <= -1e29f) ? 0.0f : fast::exp2(a - mNew);
            const float pb = (mNew <= -1e29f || b <= -1e29f) ? 0.0f : fast::exp2(b - mNew);
            pBuf[hr * 16u + c0] = half(pa);
            pBuf[hr * 16u + c0 + 1u] = half(pb);
            float sm = pa + pb;
            sm += simd_shuffle_xor(sm, 1u);
            sm += simd_shuffle_xor(sm, 2u);
            sm += simd_shuffle_xor(sm, 4u);
            const float corr = (mOld <= -1e29f) ? 0.0f : fast::exp2(mOld - mNew);
            if ((tid & 7u) == 0u) { corrH[hr] = corr; mH[hr] = mNew; lH[hr] = lH[hr] * corr + sm; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float corr0 = corrH[rl], corr1 = corrH[8u + rl];
        simdgroup_half8x8 pf00, pf01, pf10, pf11;
        simdgroup_load(pf00, pBuf, 16u);
        simdgroup_load(pf01, pBuf + 8u, 16u);
        if (!gqa8) {
            simdgroup_load(pf10, pBuf + 8u * 16u, 16u);
            simdgroup_load(pf11, pBuf + 8u * 16u + 8u, 16u);
        }
        qwg_mma_load_kv_half<KV_MODE>(v, vMeta, tgRow, nkv, kvh, s0, sEnd, 0u, tid, kvTile);
        qwg_mma_pv_dh(o0Lo, pf00, pf01, kvTile, sg, corr0);
        if (!gqa8) qwg_mma_pv_dh(o1Lo, pf10, pf11, kvTile, sg, corr1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        qwg_mma_load_kv_half<KV_MODE>(v, vMeta, tgRow, nkv, kvh, s0, sEnd, 1u, tid, kvTile);
        qwg_mma_pv_dh(o0Hi, pf00, pf01, kvTile, sg, corr0);
        if (!gqa8) qwg_mma_pv_dh(o1Hi, pf10, pf11, kvTile, sg, corr1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if constexpr (SPLIT) {
        (void)gate; (void)out; (void)out16; (void)hasOut16;
        if (tid < gqa) partML[(tq * nh + kvh * gqa + tid) * splits + tg.z] = float2(mH[tid], lH[tid]);
        if (rl < gqa) {
            const size_t b0 = (size_t(tq * nh + kvh * gqa + rl) * splits + tg.z) * D;
            qwg_mma_store_split_dh(o0Lo, partO, b0, 0u, sg, rl, cl, gqa, 0u);
            qwg_mma_store_split_dh(o0Hi, partO, b0, 1u, sg, rl, cl, gqa, 0u);
        }
        if (!gqa8 && (8u + rl) < gqa) {
            const size_t b1 = (size_t(tq * nh + kvh * gqa + 8u + rl) * splits + tg.z) * D;
            qwg_mma_store_split_dh(o1Lo, partO, b1, 0u, sg, rl, cl, gqa, 8u);
            qwg_mma_store_split_dh(o1Hi, partO, b1, 1u, sg, rl, cl, gqa, 8u);
        }
        return;
    }

    threadgroup float* outBuf = (threadgroup float*)qTile;
    qwg_mma_epilogue_row8(o0Lo, o0Hi, gate, out, out16, hasOut16, tq, nh, kvh, gqa, 0u, sg, lane, rl, cl, lH, outBuf);
    if (!gqa8) {
        qwg_mma_epilogue_row8(o1Lo, o1Hi, gate, out, out16, hasOut16, tq, nh, kvh, gqa, 8u, sg, lane, rl, cl, lH, outBuf);
    }
}

#define DEFINE_ATTN_SPARSE_GATED_MMA_KERNEL(NAME, MODE) \
kernel void NAME(device const float* q        [[buffer(0)]], \
                 device const uchar* k        [[buffer(1)]], \
                 device const uchar* v        [[buffer(2)]], \
                 device const float* gate     [[buffer(3)]], \
                 device const int*   list     [[buffer(4)]], \
                 device float*       out      [[buffer(5)]], \
                 constant uint&      T        [[buffer(6)]], \
                 constant uint&      nh       [[buffer(7)]], \
                 constant uint&      nkv      [[buffer(8)]], \
                 constant uint&      pos0     [[buffer(9)]], \
                 device const half*  kMeta    [[buffer(10)]], \
                 device const half*  vMeta    [[buffer(11)]], \
                 device half*        out16    [[buffer(12)]], \
                 constant uint&      hasOut16 [[buffer(13)]], \
                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float4 qBuf[16 * 33], kvBuf[16 * 17]; \
    threadgroup half pBuf[16 * 16]; \
    threadgroup float mH[16], lH[16], corrH[16]; \
    threadgroup uint tgRow[16]; \
    qwg_attn_sparse_gated_mma_impl<MODE, false>(q, k, v, gate, list, out, T, nh, nkv, pos0, kMeta, vMeta, \
        out16, hasOut16, nullptr, nullptr, 1u, (threadgroup half*)qBuf, (threadgroup half*)kvBuf, \
        (threadgroup float*)kvBuf, pBuf, mH, lH, corrH, tgRow, uint3(tg.x, tg.y, 0u), tid, sg, lane); \
}

#define DEFINE_ATTN_SPARSE_GATED_MMA_SPLIT_KERNEL(NAME, MODE) \
kernel void NAME(device const float* q      [[buffer(0)]], \
                 device const uchar* k      [[buffer(1)]], \
                 device const uchar* v      [[buffer(2)]], \
                 device const int*   list   [[buffer(3)]], \
                 device float*       partO  [[buffer(4)]], \
                 device float2*      partML [[buffer(5)]], \
                 constant uint&      T      [[buffer(6)]], \
                 constant uint&      nh     [[buffer(7)]], \
                 constant uint&      nkv    [[buffer(8)]], \
                 constant uint&      pos0   [[buffer(9)]], \
                 constant uint&      splits [[buffer(10)]], \
                 device const half*  kMeta  [[buffer(11)]], \
                 device const half*  vMeta  [[buffer(12)]], \
                 uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float4 qBuf[16 * 33], kvBuf[16 * 17]; \
    threadgroup half pBuf[16 * 16]; \
    threadgroup float mH[16], lH[16], corrH[16]; \
    threadgroup uint tgRow[16]; \
    qwg_attn_sparse_gated_mma_impl<MODE, true>(q, k, v, nullptr, list, nullptr, T, nh, nkv, pos0, kMeta, vMeta, \
        nullptr, 0u, partO, partML, splits, (threadgroup half*)qBuf, (threadgroup half*)kvBuf, \
        (threadgroup float*)kvBuf, pBuf, mH, lH, corrH, tgRow, tg, tid, sg, lane); \
}

DEFINE_ATTN_SPARSE_GATED_MMA_KERNEL(qwg_attn_sparse_gated_mma_f32, 0u)
DEFINE_ATTN_SPARSE_GATED_MMA_KERNEL(qwg_attn_sparse_gated_mma_f16, 1u)
DEFINE_ATTN_SPARSE_GATED_MMA_KERNEL(qwg_attn_sparse_gated_mma_q8,  2u)
DEFINE_ATTN_SPARSE_GATED_MMA_KERNEL(qwg_attn_sparse_gated_mma_q4,  3u)

DEFINE_ATTN_SPARSE_GATED_MMA_SPLIT_KERNEL(qwg_attn_sparse_gated_mma_split_f32, 0u)
DEFINE_ATTN_SPARSE_GATED_MMA_SPLIT_KERNEL(qwg_attn_sparse_gated_mma_split_f16, 1u)
DEFINE_ATTN_SPARSE_GATED_MMA_SPLIT_KERNEL(qwg_attn_sparse_gated_mma_split_q8,  2u)
DEFINE_ATTN_SPARSE_GATED_MMA_SPLIT_KERNEL(qwg_attn_sparse_gated_mma_split_q4,  3u)
