// qwattn_sparse_nax_union.metal — Apple10 NAX pairwise (G=2) shared-KV Split-K QSA verify.
// Packs draft row 2p into NAX rows 0..7 and row 2p+1 into rows 8..15 for gqa <= 8, D = 256.
// Exact per-row bitmask + causal masking is mathematically equivalent to serial M = 1.
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

#if !defined(QW_DISABLE_NAX)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "NAX cooperative_tensor kernels require -mmacosx-version-min=26.2 or newer (Apple MPP operand_index ABI)."
#endif

template <uint KV_MODE>
static inline half2 qwg_fn_u2_kv_meta_half(device const half* meta, uint64_t seg, ushort dh) {
    if constexpr (KV_MODE == 2u) {
        return half2(meta[seg], 0.0h);
    } else if constexpr (KV_MODE == 3u) {
        return ((device const half2*)meta)[seg * 2ull + uint64_t(dh)];
    } else {
        return half2(1.0h, 0.0h);
    }
}

template <uint KV_MODE>
static inline vec<half, 8> qwg_fn_u2_kv_load_vec8(device const uchar* buf, uint64_t seg, uint d0, half2 m) {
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
static inline void qwg_attn_sparse_gated_nax_union_g2_impl(device const float* q,
                                                           device const uchar* k,
                                                           device const uchar* v,
                                                           device const uint*  unionPacked,
                                                           device const uint*  unionCnt,
                                                           device float*       partO,
                                                           device float2*      partML,
                                                           uint T, uint nh, uint nkv, uint pos0, uint splits,
                                                           device const half*  kMeta,
                                                           device const half*  vMeta,
                                                           threadgroup float   (&xchg)[2][256],
                                                           uint3 tg, ushort dh, ushort lane) {
    constexpr uint D = 256u, STRIDE = 1026u;
    constexpr int SB = 8;
    const uint pairIdx = tg.x, kvh = tg.y;
    const uint r0 = pairIdx * 2u;
    if (r0 >= T || kvh >= nkv || tg.z >= splits) return;
    const uint r1 = r0 + 1u;
    const bool has1 = (r1 < T);
    const uint gqa = nh / nkv;
    const short qid = short(lane >> 2u);
    const short fm = (qid & 4) | (short(lane >> 1u) & 3);
    const short fn = ((qid & 2) | short(lane & 1u)) * 4;
    const uint dBase = uint(dh) * 128u + uint(2 * fn);
    const bool h_ok = uint(fm) < gqa;
    const uint h = kvh * gqa + (h_ok ? uint(fm) : 0u);

    const uint uTotal = unionCnt[pairIdx];
    const uint chunkBlks = (((uTotal + splits - 1u) / splits) + 7u) & ~7u;
    const uint uBegin = min(uTotal, tg.z * chunkBlks);
    const uint uEnd = min(uTotal, uBegin + chunkBlks);
    if (uBegin >= uEnd) {
        if (dh == 0u && fn == 0 && h_ok) {
            partML[(size_t(r0) * nh + h) * splits + tg.z] = float2(-1e30f, 0.0f);
            if (has1) partML[(size_t(r1) * nh + h) * splits + tg.z] = float2(-1e30f, 0.0f);
        }
        return;
    }

    device const float* qp0Base = h_ok ? (q + size_t(r0 * nh + h) * D) : nullptr;
    device const float* qp1Base = (h_ok && has1) ? (q + size_t(r1 * nh + h) * D) : nullptr;

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

    using qa_t = metal::remove_addrspace_t<decltype(qk_op.template get_left_input_cooperative_tensor<half, half, float>())>;
    using kb_t = metal::remove_addrspace_t<decltype(qk_op.template get_right_input_cooperative_tensor<half, half, float>())>;
    using pa_t = metal::remove_addrspace_t<decltype(pv_op.template get_left_input_cooperative_tensor<half, half, float>())>;
    using vb_t = metal::remove_addrspace_t<decltype(pv_op.template get_right_input_cooperative_tensor<half, half, float>())>;

    vec<float, 8> of0[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> of1[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> of2[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};
    vec<float, 8> of3[2] = {vec<float, 8>(0.0f), vec<float, 8>(0.0f)};

    device const uint* uPack = unionPacked + pairIdx * STRIDE;
    const uint64_t pq0 = uint64_t(pos0) + uint64_t(r0);
    const uint64_t pq1 = uint64_t(pos0) + uint64_t(has1 ? r1 : r0);
    const int nsteps = int((uEnd - uBegin + uint(SB) - 1u) / uint(SB));
    const float scale2 = rsqrt(float(D)) * 1.4426950408889634f;
    float max_s[2] = {-1e30f, -1e30f};
    float sum_s[2] = {0.0f, 0.0f};

    for (int step = 0; step < nsteps; ++step) {
        const uint u0 = uBegin + uint(step * SB);
        uint64_t kseg[4];
        half2 km[4];
        #pragma unroll
        for (short r = 0; r < 4; ++r) {
            const uint u = u0 + uint((16 * (r >> 1) + int(fm) + 8 * (r & 1)) >> 2);
            const uint bId = (u < uEnd) ? (uPack[u] & 0x3FFFFFFFu) : 0u;
            const uint64_t krow = min(uint64_t(bId) * 4ull + uint64_t(fm & 3), pq1);
            kseg[r] = krow * uint64_t(nkv) + uint64_t(kvh);
            km[r] = qwg_fn_u2_kv_meta_half<KV_MODE>(kMeta, kseg[r], dh);
        }
        int nvis0[2], nvis1[2];
        #pragma unroll
        for (short f = 0; f < 2; ++f) {
            const uint u = u0 + uint(4 * f + (int(fn) >> 2));
            if (u < uEnd) {
                const uint entry = uPack[u];
                const uint64_t kBase = uint64_t(entry & 0x3FFFFFFFu) * 4ull;
                const uint msk = entry >> 30u;
                nvis0[f] = ((msk & 1u) != 0u && kBase <= pq0) ? int(min(4ull, pq0 - kBase + 1ull)) : 0;
                nvis1[f] = (has1 && (msk & 2u) != 0u && kBase <= pq1) ? int(min(4ull, pq1 - kBase + 1ull)) : 0;
            } else {
                nvis0[f] = 0;
                nvis1[f] = 0;
            }
        }
        vec<float, 8> s[2];
        {
            auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
            #pragma unroll
            for (short i = 0; i < 16; ++i) s_ct[i] = 0.0f;
            #pragma clang loop unroll(disable)
            for (short jj = 0; jj < 4; ++jj) {
                auto qa_ct = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
                auto kb_ct = qk_op.template get_right_input_cooperative_tensor<half, half, float>();
                const uint d0 = dBase + uint(32 * jj);
                vec<half, 8> qa = vec<half, 8>(0.0h), qb = vec<half, 8>(0.0h);
                if (qp0Base) {
                    const float4 lo0 = *(device const float4*)(qp0Base + d0);
                    const float4 hi0 = *(device const float4*)(qp0Base + d0 + 4u);
                    qa = vec<half, 8>(half(lo0.x), half(lo0.y), half(lo0.z), half(lo0.w),
                                      half(hi0.x), half(hi0.y), half(hi0.z), half(hi0.w));
                }
                if (qp1Base) {
                    const float4 lo1 = *(device const float4*)(qp1Base + d0);
                    const float4 hi1 = *(device const float4*)(qp1Base + d0 + 4u);
                    qb = vec<half, 8>(half(lo1.x), half(lo1.y), half(lo1.z), half(lo1.w),
                                      half(hi1.x), half(hi1.y), half(hi1.z), half(hi1.w));
                }
                const vec<half, 8> a0 = qwg_fn_u2_kv_load_vec8<KV_MODE>(k, kseg[0], d0, km[0]);
                const vec<half, 8> a1 = qwg_fn_u2_kv_load_vec8<KV_MODE>(k, kseg[1], d0, km[1]);
                const vec<half, 8> a2 = qwg_fn_u2_kv_load_vec8<KV_MODE>(k, kseg[2], d0, km[2]);
                const vec<half, 8> a3 = qwg_fn_u2_kv_load_vec8<KV_MODE>(k, kseg[3], d0, km[3]);
                #pragma unroll
                for (short j = 0; j < 4; ++j) {
                    qa_ct[j] = qa[j]; qa_ct[4 + j] = qb[j]; qa_ct[8 + j] = qa[4 + j]; qa_ct[12 + j] = qb[4 + j];
                    kb_ct[j] = a0[j]; kb_ct[4 + j] = a1[j]; kb_ct[8 + j] = a2[j]; kb_ct[12 + j] = a3[j];
                    kb_ct[16 + j] = a0[4 + j]; kb_ct[20 + j] = a1[4 + j]; kb_ct[24 + j] = a2[4 + j]; kb_ct[28 + j] = a3[4 + j];
                }
                qk_op.run(qa_ct, kb_ct, s_ct);
            }
            #pragma unroll
            for (short i = 0; i < 8; ++i) { s[0][i] = s_ct[i]; s[1][i] = s_ct[8 + i]; }
        }
        #pragma unroll
        for (short f = 0; f < 2; ++f) {
            threadgroup float* mine = xchg[dh];
            const threadgroup float* peer = xchg[1u - dh];
            #pragma unroll
            for (short i = 0; i < 8; ++i) mine[ushort(i) * 32u + lane] = s[f][i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (short i = 0; i < 8; ++i) s[f][i] += peer[ushort(i) * 32u + lane];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (short j = 0; j < 4; ++j) {
                s[f][j]     = (j < nvis0[f]) ? (s[f][j] * scale2)     : -1e30f;
                s[f][4 + j] = (j < nvis1[f]) ? (s[f][4 + j] * scale2) : -1e30f;
            }
        }
        float factor[2];
        #pragma unroll
        for (short i = 0; i < 2; ++i) {
            float m = -1e30f;
            #pragma unroll
            for (short f = 0; f < 2; ++f) {
                m = max(m, max(max(s[f][4 * i], s[f][4 * i + 1]), max(s[f][4 * i + 2], s[f][4 * i + 3])));
            }
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            const float new_max = max(max_s[i], m);
            float rs = 0.0f;
            #pragma unroll
            for (short f = 0; f < 2; ++f) {
                #pragma unroll
                for (short j = 0; j < 4; ++j) {
                    const float sv = s[f][4 * i + j];
                    const float p = (sv <= -1e29f) ? 0.0f : fast::exp2(sv - new_max);
                    s[f][4 * i + j] = p;
                    rs += p;
                }
            }
            rs += simd_shuffle_xor(rs, ushort(1));
            rs += simd_shuffle_xor(rs, ushort(8));
            factor[i] = (max_s[i] <= -1e29f) ? 0.0f : fast::exp2(max_s[i] - new_max);
            max_s[i] = new_max;
            sum_s[i] = sum_s[i] * factor[i] + rs;
        }
        if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
            #pragma unroll
            for (short hh = 0; hh < 2; ++hh) {
                #pragma unroll
                for (short j = 0; j < 4; ++j) {
                    of0[hh][j] *= factor[0]; of0[hh][4 + j] *= factor[1];
                    of1[hh][j] *= factor[0]; of1[hh][4 + j] *= factor[1];
                    of2[hh][j] *= factor[0]; of2[hh][4 + j] *= factor[1];
                    of3[hh][j] *= factor[0]; of3[hh][4 + j] *= factor[1];
                }
            }
        }
        const half2 vm0 = qwg_fn_u2_kv_meta_half<KV_MODE>(vMeta, kseg[0], dh);
        const half2 vm1 = qwg_fn_u2_kv_meta_half<KV_MODE>(vMeta, kseg[1], dh);
        const half2 vm2 = qwg_fn_u2_kv_meta_half<KV_MODE>(vMeta, kseg[2], dh);
        const half2 vm3 = qwg_fn_u2_kv_meta_half<KV_MODE>(vMeta, kseg[3], dh);
        {
            auto pa_ct = pv_op.template get_left_input_cooperative_tensor<half, half, float>();
            #pragma unroll
            for (short i = 0; i < 8; ++i) { pa_ct[i] = half(s[0][i]); pa_ct[8 + i] = half(s[1][i]); }
            #pragma clang loop unroll(disable)
            for (short jj = 0; jj < 4; ++jj) {
                auto vb_ct = pv_op.template get_right_input_cooperative_tensor<half, half, float>();
                auto oc = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
                const uint d0 = dBase + uint(32 * jj);
                const vec<half, 8> ra = qwg_fn_u2_kv_load_vec8<KV_MODE>(v, kseg[0], d0, vm0);
                const vec<half, 8> rb = qwg_fn_u2_kv_load_vec8<KV_MODE>(v, kseg[1], d0, vm1);
                const vec<half, 8> rc = qwg_fn_u2_kv_load_vec8<KV_MODE>(v, kseg[2], d0, vm2);
                const vec<half, 8> rd = qwg_fn_u2_kv_load_vec8<KV_MODE>(v, kseg[3], d0, vm3);
                #pragma unroll
                for (short j = 0; j < 4; ++j) {
                    vb_ct[j] = ra[j]; vb_ct[4 + j] = rb[j]; vb_ct[8 + j] = ra[4 + j]; vb_ct[12 + j] = rb[4 + j];
                    vb_ct[16 + j] = rc[j]; vb_ct[20 + j] = rd[j]; vb_ct[24 + j] = rc[4 + j]; vb_ct[28 + j] = rd[4 + j];
                }
                #pragma unroll
                for (short e = 0; e < 8; ++e) {
                    oc[e]     = (jj == 0) ? of0[0][e] : ((jj == 1) ? of1[0][e] : ((jj == 2) ? of2[0][e] : of3[0][e]));
                    oc[8 + e] = (jj == 0) ? of0[1][e] : ((jj == 1) ? of1[1][e] : ((jj == 2) ? of2[1][e] : of3[1][e]));
                }
                pv_op.run(pa_ct, vb_ct, oc);
                #pragma unroll
                for (short e = 0; e < 8; ++e) {
                    if (jj == 0)      { of0[0][e] = oc[e]; of0[1][e] = oc[8 + e]; }
                    else if (jj == 1) { of1[0][e] = oc[e]; of1[1][e] = oc[8 + e]; }
                    else if (jj == 2) { of2[0][e] = oc[e]; of2[1][e] = oc[8 + e]; }
                    else              { of3[0][e] = oc[e]; of3[1][e] = oc[8 + e]; }
                }
            }
        }
    }
    if (!h_ok) return;
    #pragma unroll
    for (short i = 0; i < 2; ++i) {
        if (i == 1 && !has1) continue;
        const uint row = (i == 0) ? r0 : r1;
        if (dh == 0u && fn == 0) partML[(size_t(row) * nh + h) * splits + tg.z] = float2(max_s[i], sum_s[i]);
        const size_t outBase = (size_t(row * nh + h) * splits + tg.z) * D + dBase;
        #pragma unroll
        for (short jj = 0; jj < 4; ++jj) {
            const vec<float, 8> rLo = (jj == 0) ? of0[0] : ((jj == 1) ? of1[0] : ((jj == 2) ? of2[0] : of3[0]));
            const vec<float, 8> rHi = (jj == 0) ? of0[1] : ((jj == 1) ? of1[1] : ((jj == 2) ? of2[1] : of3[1]));
            float w[8];
            #pragma unroll
            for (short j = 0; j < 4; ++j) {
                w[j]     = rLo[4 * i + j];
                w[4 + j] = rHi[4 * i + j];
            }
            *(device float4*)(partO + outBase + uint(32 * jj))      = float4(w[0], w[1], w[2], w[3]);
            *(device float4*)(partO + outBase + uint(32 * jj) + 4u) = float4(w[4], w[5], w[6], w[7]);
        }
    }
}

#define DEFINE_ATTN_SPARSE_GATED_NAX_UNION_G2_KERNEL(NAME, MODE) \
kernel void NAME(device const float* q           [[buffer(0)]], \
                 device const uchar* k           [[buffer(1)]], \
                 device const uchar* v           [[buffer(2)]], \
                 device const uint*  unionPacked [[buffer(3)]], \
                 device const uint*  unionCnt    [[buffer(4)]], \
                 device float*       partO       [[buffer(5)]], \
                 device float2*      partML      [[buffer(6)]], \
                 constant uint&      T           [[buffer(7)]], \
                 constant uint&      nh          [[buffer(8)]], \
                 constant uint&      nkv         [[buffer(9)]], \
                 constant uint&      pos0        [[buffer(10)]], \
                 constant uint&      splits      [[buffer(11)]], \
                 device const half*  kMeta       [[buffer(12)]], \
                 device const half*  vMeta       [[buffer(13)]], \
                 uint3  tg   [[threadgroup_position_in_grid]], \
                 ushort dh   [[simdgroup_index_in_threadgroup]], \
                 ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float xchg[2][256]; \
    qwg_attn_sparse_gated_nax_union_g2_impl<MODE>( \
        q, k, v, unionPacked, unionCnt, partO, partML, T, nh, nkv, pos0, splits, kMeta, vMeta, xchg, tg, dh, lane); \
}

DEFINE_ATTN_SPARSE_GATED_NAX_UNION_G2_KERNEL(qwg_attn_sparse_gated_nax_union_g2_split_f32, 0u)
DEFINE_ATTN_SPARSE_GATED_NAX_UNION_G2_KERNEL(qwg_attn_sparse_gated_nax_union_g2_split_f16, 1u)
DEFINE_ATTN_SPARSE_GATED_NAX_UNION_G2_KERNEL(qwg_attn_sparse_gated_nax_union_g2_split_q8,  2u)
DEFINE_ATTN_SPARSE_GATED_NAX_UNION_G2_KERNEL(qwg_attn_sparse_gated_nax_union_g2_split_q4,  3u)
#endif // !defined(QW_DISABLE_NAX)
