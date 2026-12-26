// qwattn_smqa_nax.metal — Apple10 NAX (16x32x32) Sparse MQA (16Q/1KV, d=256) attention kernels.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_dequant_fp.metalh"
#include "../include/qw_weight_basis.metalh"
using namespace metal;

#if !defined(QW_DISABLE_NAX)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "NAX cooperative_tensor kernels require -mmacosx-version-min=26.2 or newer (Apple MPP operand_index ABI)."
#endif

struct SMQANaxParams {
    uint T, pos0, qHeads, headDim, topK, listStride, numSplits, splitChunk, outFlags;
    float scale;
};

template <uint KV_MODE>
METAL_FUNC half2 qwg_smqa_nax_meta_half(
    device const uchar* poolBytes,
    uint                pageId,
    uint                pageOff,
    ushort              dh
) {
    constexpr uint D = 256u;
    if constexpr (KV_MODE == 0u) {
        (void)poolBytes; (void)pageId; (void)pageOff; (void)dh;
        return half2(1.0h, 0.0h);
    } else if constexpr (KV_MODE == 1u) {
        (void)dh;
        const size_t dataBytes = 256ul * D;
        device const uchar* page = poolBytes + (size_t)pageId * (dataBytes + 512ul);
        return half2(*((device const half*)(page + dataBytes + (size_t)pageOff * 2ul)), 0.0h);
    } else {
        const size_t dataBytes = 128ul * D;
        device const uchar* page = poolBytes + (size_t)pageId * (dataBytes + 256ul * 2u * 4ul);
        return *((device const half2*)(page + dataBytes) + (size_t)pageOff * 2u + uint(dh >> 1u));
    }
}

template <uint KV_MODE>
METAL_FUNC vec<half, 8> qwg_smqa_nax_load_vec8(
    device const uchar* poolBytes,
    uint                pageId,
    uint                pageOff,
    uint                d0,
    half2               meta
) {
    constexpr uint D = 256u;
    if constexpr (KV_MODE == 0u) {
        (void)meta;
        return *(device const vec<half, 8>*)(((device const half*)poolBytes) + ((size_t)pageId * 256u + pageOff) * D + d0);
    } else if constexpr (KV_MODE == 1u) {
        const size_t dataBytes = 256ul * D;
        device const uchar* page = poolBytes + (size_t)pageId * (dataBytes + 512ul);
        const half sc = meta.x;
        const char4 c0 = *(device const char4*)(page + (size_t)pageOff * D + d0);
        const char4 c1 = *(device const char4*)(page + (size_t)pageOff * D + d0 + 4u);
        return vec<half, 8>(half(c0.x) * sc, half(c0.y) * sc, half(c0.z) * sc, half(c0.w) * sc,
                            half(c1.x) * sc, half(c1.y) * sc, half(c1.z) * sc, half(c1.w) * sc);
    } else {
        const size_t dataBytes = 128ul * D;
        device const uchar* page = poolBytes + (size_t)pageId * (dataBytes + 256ul * 2u * 4ul);
        const uchar4 b4 = *(device const uchar4*)(page + (size_t)pageOff * (D >> 1u) + (d0 >> 1u));
        const half sc = meta.x, mn = meta.y;
        return vec<half, 8>(fma(half(b4.x & 0x0Fu), sc, mn), fma(half(b4.x >> 4u), sc, mn),
                            fma(half(b4.y & 0x0Fu), sc, mn), fma(half(b4.y >> 4u), sc, mn),
                            fma(half(b4.z & 0x0Fu), sc, mn), fma(half(b4.z >> 4u), sc, mn),
                            fma(half(b4.w & 0x0Fu), sc, mn), fma(half(b4.w >> 4u), sc, mn));
    }
}

METAL_FUNC void qwg_smqa_extract_of_vec8(
    thread const vec<float, 8> (&of0)[2], thread const vec<float, 8> (&of1)[2],
    short i, short jj, float scale, thread float (&w)[8]
) {
    #pragma unroll
    for (short j = 0; j < 4; ++j) {
        const float e0 = (jj == 0) ? of0[0][4 * i + j] : of1[0][4 * i + j];
        const float e1 = (jj == 0) ? of0[1][4 * i + j] : of1[1][4 * i + j];
        w[j]     = e0 * scale;
        w[4 + j] = e1 * scale;
    }
}

template <uint KV_MODE, bool SPARSE, bool SPLIT>
METAL_FUNC void qwg_smqa_nax_impl(
    device const bfloat* qkv,
    device const uchar*  kPool,
    device const uchar*  vPool,
    device const int*    pageTable,
    device const int*    topKIndices,
    device const int*    topKCounts,
    device float*        partOut,
    device float2*       partML,
    device half*         finalRotOut,
    device bfloat*       finalRawOut,
    constant SMQANaxParams& p,
    threadgroup float    (&xchg)[4][512],
    uint2                tg,
    ushort               dh,
    ushort               lane
) {
    constexpr uint D = 256u;
    const uint t = tg.y;
    const uint splitIdx = tg.x;
    if (t >= p.T || splitIdx >= p.numSplits || p.qHeads != 16u || p.headDim != D) return;

    const short qid = short(lane >> 2u);
    const short fm = (qid & 4) | (short(lane >> 1u) & 3);
    const short fn = ((qid & 2) | short(lane & 1u)) * 4;
    const uint fcol = uint(2 * fn);
    const uint dBase = uint(dh) * 64u + fcol;
    const uint h0 = uint(fm);
    const uint h1 = uint(fm + 8);

    const uint validTotal = SPARSE ? uint(max(0, topKCounts[t])) : (p.pos0 + t + 1u);
    const uint jStart = SPLIT ? (splitIdx * p.splitChunk) : 0u;
    const uint jEnd = SPLIT ? min(validTotal, jStart + p.splitChunk) : validTotal;
    if (jStart >= jEnd) {
        if constexpr (SPLIT) {
            if (dh == 0u && fn == 0) {
                const size_t spBase = ((size_t)t * p.numSplits + splitIdx) * p.qHeads;
                partML[spBase + h0] = float2(-1e30f, 0.0f);
                partML[spBase + h1] = float2(-1e30f, 0.0f);
            }
        }
        return;
    }

    const uint qkvStride = (p.qHeads + 2u) * D;
    device const bfloat* qp0 = qkv + (size_t)t * qkvStride + (size_t)h0 * D + dBase;
    device const bfloat* qp1 = qkv + (size_t)t * qkvStride + (size_t)h1 * D + dBase;
    vec<half, 8> q0_reg[2], q1_reg[2];
    #pragma unroll
    for (short jj = 0; jj < 2; ++jj) {
        const vec<bfloat, 4> aLo = *(device const vec<bfloat, 4>*)(qp0 + 32 * jj);
        const vec<bfloat, 4> aHi = *(device const vec<bfloat, 4>*)(qp0 + 32 * jj + 4);
        const vec<bfloat, 4> bLo = *(device const vec<bfloat, 4>*)(qp1 + 32 * jj);
        const vec<bfloat, 4> bHi = *(device const vec<bfloat, 4>*)(qp1 + 32 * jj + 4);
        q0_reg[jj] = vec<half, 8>(half(float(aLo.x)), half(float(aLo.y)), half(float(aLo.z)), half(float(aLo.w)),
                                  half(float(aHi.x)), half(float(aHi.y)), half(float(aHi.z)), half(float(aHi.w)));
        q1_reg[jj] = vec<half, 8>(half(float(bLo.x)), half(float(bLo.y)), half(float(bLo.z)), half(float(bLo.w)),
                                  half(float(bHi.x)), half(float(bHi.y)), half(float(bHi.z)), half(float(bHi.w)));
    }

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

    const uint totalKeys = jEnd - jStart;
    const uint nsteps = (totalKeys + 31u) >> 5u;
    const float scale2 = p.scale * 1.4426950408889634f;
    device const int* rowList = SPARSE ? (topKIndices + (size_t)t * p.listStride) : nullptr;
    float max_s[2] = {-FLT_MAX, -FLT_MAX};
    float sum_s[2] = {0.0f, 0.0f};

    for (uint step = 0u; step < nsteps; ++step) {
        const uint blk = jStart + step * 32u;
        uint pageId[4], pageOff[4];
        half2 km[4];
        #pragma unroll
        for (short r = 0; r < 4; ++r) {
            const uint kOff = 16u * uint(r >> 1) + uint(fm) + 8u * uint(r & 1);
            const uint jIdx = min(blk + kOff, jEnd - 1u);
            const uint pos = SPARSE ? min(uint(max(rowList[jIdx], 0)), p.pos0 + t) : jIdx;
            pageId[r] = uint(pageTable[pos >> 8u]);
            pageOff[r] = pos & 255u;
            km[r] = qwg_smqa_nax_meta_half<KV_MODE>(kPool, pageId[r], pageOff[r], dh);
        }
        int nvis[2];
        #pragma unroll
        for (short f = 0; f < 2; ++f) {
            nvis[f] = clamp(int(jEnd) - int(blk + uint(f) * 16u + uint(fn)), 0, 4);
        }

        {
            auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
            #pragma unroll
            for (short i = 0; i < 16; ++i) s_ct[i] = 0.0f;
            auto qa_ct = qk_op.template get_left_input_cooperative_tensor<half, half, float>();
            auto kb_ct = qk_op.template get_right_input_cooperative_tensor<half, half, float>();
            #pragma unroll
            for (short jj = 0; jj < 2; ++jj) {
                const uint d0 = dBase + uint(32 * jj);
                const vec<half, 8> qa = q0_reg[jj], qb = q1_reg[jj];
                const vec<half, 8> a0 = qwg_smqa_nax_load_vec8<KV_MODE>(kPool, pageId[0], pageOff[0], d0, km[0]);
                const vec<half, 8> a1 = qwg_smqa_nax_load_vec8<KV_MODE>(kPool, pageId[1], pageOff[1], d0, km[1]);
                const vec<half, 8> a2 = qwg_smqa_nax_load_vec8<KV_MODE>(kPool, pageId[2], pageOff[2], d0, km[2]);
                const vec<half, 8> a3 = qwg_smqa_nax_load_vec8<KV_MODE>(kPool, pageId[3], pageOff[3], d0, km[3]);
                #pragma unroll
                for (short j = 0; j < 4; ++j) {
                    qa_ct[j]      = qa[j];     qa_ct[4 + j]  = qb[j];
                    qa_ct[8 + j]  = qa[4 + j]; qa_ct[12 + j] = qb[4 + j];
                    kb_ct[j]      = a0[j];     kb_ct[4 + j]  = a1[j];
                    kb_ct[8 + j]  = a2[j];     kb_ct[12 + j] = a3[j];
                    kb_ct[16 + j] = a0[4 + j]; kb_ct[20 + j] = a1[4 + j];
                    kb_ct[24 + j] = a2[4 + j]; kb_ct[28 + j] = a3[4 + j];
                }
                qk_op.run(qa_ct, kb_ct, s_ct);
            }
            if (step > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float* mine = xchg[dh];
            #pragma unroll
            for (short i = 0; i < 8; ++i) {
                mine[ushort(i) * 32u + lane]     = s_ct[i];
                mine[ushort(8 + i) * 32u + lane] = s_ct[8 + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        vec<float, 8> s[2];
        #pragma unroll
        for (short i = 0; i < 8; ++i) {
            const uint idx0 = ushort(i) * 32u + lane;
            const uint idx1 = ushort(8 + i) * 32u + lane;
            s[0][i] = (xchg[0][idx0] + xchg[1][idx0]) + (xchg[2][idx0] + xchg[3][idx0]);
            s[1][i] = (xchg[0][idx1] + xchg[1][idx1]) + (xchg[2][idx1] + xchg[3][idx1]);
        }
        #pragma unroll
        for (short f = 0; f < 2; ++f) {
            #pragma unroll
            for (short j = 0; j < 4; ++j) {
                const bool ok = j < nvis[f];
                s[f][j]     = ok ? (s[f][j] * scale2) : -1e30f;
                s[f][4 + j] = ok ? (s[f][4 + j] * scale2) : -1e30f;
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
                    s[f][4 * i + j] = fast::exp2(s[f][4 * i + j] - new_max);
                    rs += s[f][4 * i + j];
                }
            }
            rs += simd_shuffle_xor(rs, ushort(1));
            rs += simd_shuffle_xor(rs, ushort(8));
            factor[i] = fast::exp2(max_s[i] - new_max);
            max_s[i] = new_max;
            sum_s[i] = sum_s[i] * factor[i] + rs;
        }
        if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
            #pragma unroll
            for (short h = 0; h < 2; ++h) {
                #pragma unroll
                for (short j = 0; j < 4; ++j) {
                    of0[h][j] *= factor[0]; of0[h][4 + j] *= factor[1];
                    of1[h][j] *= factor[0]; of1[h][4 + j] *= factor[1];
                }
            }
        }
        const half2 vm0 = qwg_smqa_nax_meta_half<KV_MODE>(vPool, pageId[0], pageOff[0], dh);
        const half2 vm1 = qwg_smqa_nax_meta_half<KV_MODE>(vPool, pageId[1], pageOff[1], dh);
        const half2 vm2 = qwg_smqa_nax_meta_half<KV_MODE>(vPool, pageId[2], pageOff[2], dh);
        const half2 vm3 = qwg_smqa_nax_meta_half<KV_MODE>(vPool, pageId[3], pageOff[3], dh);
        {
            auto pa_ct = pv_op.template get_left_input_cooperative_tensor<half, half, float>();
            auto vb_ct = pv_op.template get_right_input_cooperative_tensor<half, half, float>();
            #pragma unroll
            for (short i = 0; i < 8; ++i) {
                pa_ct[i] = half(s[0][i]);
                pa_ct[8 + i] = half(s[1][i]);
            }
            #pragma unroll
            for (short jj = 0; jj < 2; ++jj) {
                const uint d0 = dBase + uint(32 * jj);
                const vec<half, 8> ra = qwg_smqa_nax_load_vec8<KV_MODE>(vPool, pageId[0], pageOff[0], d0, vm0);
                const vec<half, 8> rb = qwg_smqa_nax_load_vec8<KV_MODE>(vPool, pageId[1], pageOff[1], d0, vm1);
                const vec<half, 8> rc = qwg_smqa_nax_load_vec8<KV_MODE>(vPool, pageId[2], pageOff[2], d0, vm2);
                const vec<half, 8> rd = qwg_smqa_nax_load_vec8<KV_MODE>(vPool, pageId[3], pageOff[3], d0, vm3);
                #pragma unroll
                for (short j = 0; j < 4; ++j) {
                    vb_ct[j]      = ra[j];     vb_ct[4 + j]  = rb[j];
                    vb_ct[8 + j]  = ra[4 + j]; vb_ct[12 + j] = rb[4 + j];
                    vb_ct[16 + j] = rc[j];     vb_ct[20 + j] = rd[j];
                    vb_ct[24 + j] = rc[4 + j]; vb_ct[28 + j] = rd[4 + j];
                }
                auto oc = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
                #pragma unroll
                for (short i = 0; i < 8; ++i) {
                    oc[i]     = (jj == 0) ? of0[0][i] : of1[0][i];
                    oc[8 + i] = (jj == 0) ? of0[1][i] : of1[1][i];
                }
                pv_op.run(pa_ct, vb_ct, oc);
                #pragma unroll
                for (short i = 0; i < 8; ++i) {
                    if (jj == 0) { of0[0][i] = oc[i]; of0[1][i] = oc[8 + i]; }
                    else         { of1[0][i] = oc[i]; of1[1][i] = oc[8 + i]; }
                }
            }
        }
    }

    if constexpr (SPLIT) {
        (void)finalRotOut; (void)finalRawOut;
        const size_t spBase = ((size_t)t * p.numSplits + splitIdx) * p.qHeads;
        #pragma unroll
        for (short i = 0; i < 2; ++i) {
            const uint h = (i == 0) ? h0 : h1;
            if (dh == 0u && fn == 0) partML[spBase + h] = float2(max_s[i] * 0.6931471805599453f, sum_s[i]);
            const size_t outBase = (spBase + h) * D + dBase;
            #pragma unroll
            for (short jj = 0; jj < 2; ++jj) {
                float w[8];
                qwg_smqa_extract_of_vec8(of0, of1, i, jj, 1.0f, w);
                *(device float4*)(partOut + outBase + uint(32 * jj))      = float4(w[0], w[1], w[2], w[3]);
                *(device float4*)(partOut + outBase + uint(32 * jj) + 4u) = float4(w[4], w[5], w[6], w[7]);
            }
        }
        return;
    }

    const size_t tBase = (size_t)t * p.qHeads * D;
    #pragma unroll
    for (short i = 0; i < 2; ++i) {
        const uint h = (i == 0) ? h0 : h1;
        const float rr = (sum_s[i] > 0.0f) ? (1.0f / sum_s[i]) : 0.0f;
        #pragma unroll
        for (short jj = 0; jj < 2; ++jj) {
            const size_t baseIdx = tBase + (size_t)h * D + dBase + uint(32 * jj);
            float w[8];
            qwg_smqa_extract_of_vec8(of0, of1, i, jj, rr, w);
            if ((p.outFlags & 2u) != 0u) {
                *(device vec<bfloat, 4>*)(finalRawOut + baseIdx) = vec<bfloat, 4>(
                    qwg_fp_bf16(w[0]), qwg_fp_bf16(w[1]), qwg_fp_bf16(w[2]), qwg_fp_bf16(w[3]));
                *(device vec<bfloat, 4>*)(finalRawOut + baseIdx + 4u) = vec<bfloat, 4>(
                    qwg_fp_bf16(w[4]), qwg_fp_bf16(w[5]), qwg_fp_bf16(w[6]), qwg_fp_bf16(w[7]));
            }
            if ((p.outFlags & 1u) != 0u) {
                qwg_fwht32_vec8_f32(w, lane);
                *(device half4*)(finalRotOut + baseIdx)      = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
                *(device half4*)(finalRotOut + baseIdx + 4u) = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));
            }
        }
    }
}

#define DEFINE_SMQA_NAX_KERNEL(NAME, MODE, IS_SPARSE, IS_SPLIT) \
kernel void NAME( \
    device const bfloat* qkv [[buffer(0)]], device const uchar* kPool [[buffer(1)]], \
    device const uchar* vPool [[buffer(2)]], device const int* pageTable [[buffer(3)]], \
    device const int* topKIndices [[buffer(4)]], device const int* topKCounts [[buffer(5)]], \
    device float* partOut [[buffer(6)]], device float2* partML [[buffer(7)]], \
    device half* finalRotOut [[buffer(8)]], device bfloat* finalRawOut [[buffer(9)]], \
    constant SMQANaxParams& p [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]], \
    ushort dh [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float xchg[4][512]; \
    qwg_smqa_nax_impl<MODE, IS_SPARSE, IS_SPLIT>( \
        qkv, kPool, vPool, pageTable, topKIndices, topKCounts, partOut, partML, \
        finalRotOut, finalRawOut, p, xchg, tg, dh, lane); \
}

DEFINE_SMQA_NAX_KERNEL(qwg_smqa_nax_dense_attn_f16,  0u, false, false)
DEFINE_SMQA_NAX_KERNEL(qwg_smqa_nax_dense_attn_q8,   1u, false, false)
DEFINE_SMQA_NAX_KERNEL(qwg_smqa_nax_dense_attn_q4,   2u, false, false)
DEFINE_SMQA_NAX_KERNEL(qwg_smqa_nax_sparse_attn_f16, 0u, true,  false)
DEFINE_SMQA_NAX_KERNEL(qwg_smqa_nax_sparse_attn_q8,  1u, true,  false)
DEFINE_SMQA_NAX_KERNEL(qwg_smqa_nax_sparse_attn_q4,  2u, true,  false)
DEFINE_SMQA_NAX_KERNEL(qwg_smqa_nax_dense_split_f16, 0u, false, true)
DEFINE_SMQA_NAX_KERNEL(qwg_smqa_nax_dense_split_q8,  1u, false, true)
DEFINE_SMQA_NAX_KERNEL(qwg_smqa_nax_dense_split_q4,  2u, false, true)
DEFINE_SMQA_NAX_KERNEL(qwg_smqa_nax_sparse_split_f16,0u, true,  true)
DEFINE_SMQA_NAX_KERNEL(qwg_smqa_nax_sparse_split_q8, 1u, true,  true)
DEFINE_SMQA_NAX_KERNEL(qwg_smqa_nax_sparse_split_q4, 2u, true,  true)
#endif // !defined(QW_DISABLE_NAX)
