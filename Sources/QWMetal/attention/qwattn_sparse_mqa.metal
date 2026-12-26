// qwattn_sparse_mqa.metal — NoPE Sparse MQA (16Q/1KV, d=256) + DSA Lightning Indexer kernels.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_dequant_fp.metalh"
#include "../include/qw_fastmath_safe.metalh"
#include "../include/qw_mla_indexer.metalh"
using namespace metal;

struct SMQAKVWriteParams {
    uint T, pos0, qDim, kvDim, qkvStride;
};

struct SMQAIdxQNormParams {
    uint T, hidden;
    float eps;
};

struct SMQAIdxKNormParams {
    uint T, pos0, idxDim, idxHeads, kStride, wStride;
    float eps, weightsScale;
};

struct SMQAIdxScoreParams {
    uint T, pos0, idxDim, idxHeads, topK, scoreStride, listStride;
};

struct SMQAAttnParams {
    uint T, pos0, qHeads, headDim, topK, listStride, numSplits, splitChunk, outFlags;
    float scale;
};

template <uint KV_MODE>
METAL_FUNC void smqa_write_vec_kv(
    device const bfloat* srcVec,
    device uchar*        poolBytes,
    uint                 pageId,
    uint                 pageOff,
    uint                 dim,
    uint                 tid,
    uint                 lane,
    uint                 sg,
    threadgroup float*   sgTmp,
    threadgroup half2*   q4Tmp
) {
    const float v = (tid < dim) ? float(srcVec[tid]) : 0.0f;
    if constexpr (KV_MODE == 0u) {
        if (tid < dim) {
            ((device half*)poolBytes)[((size_t)pageId * 256u + pageOff) * dim + tid] = half(v);
        }
    } else if constexpr (KV_MODE == 1u) {
        const float am = simd_max(qw_finite_abs(v));
        if (lane == 0u) sgTmp[sg] = am;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float m = simd_max((lane < 8u) ? sgTmp[lane] : 0.0f);
            if (lane == 0u) sgTmp[0] = float(half(max(qw_q8_sanitize_max(m) / 127.0f, 6.103515625e-5f)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const half sc = half(sgTmp[0]);
        const float inv = 1.0f / float(sc);
        const size_t dataBytes = 256ul * dim;
        const size_t pageBytes = dataBytes + 512ul;
        device uchar* page = poolBytes + (size_t)pageId * pageBytes;
        if (tid < dim) {
            ((device char*)(page + (size_t)pageOff * dim))[tid] = char(rint(clamp(v * inv, -127.0f, 127.0f)));
        }
        if (tid == 0u) {
            *((device half*)(page + dataBytes + (size_t)pageOff * 2ul)) = sc;
        }
    } else {
        const uint grp = tid >> 7u;
        float gMin = v, gMax = v;
        for (uint pass = 0u; pass < 2u; ++pass) {
            const float sgMin = simd_min(gMin);
            const float sgMax = simd_max(gMax);
            if (lane == 0u) sgTmp[sg] = (pass == 0u) ? sgMin : sgMax;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == grp * 4u) {
                const float x = (lane < 4u) ? sgTmp[grp * 4u + lane] : ((pass == 0u) ? 1e30f : -1e30f);
                const float r = (pass == 0u) ? simd_min(x) : simd_max(x);
                if (lane == 0u) {
                    if (pass == 0u) sgTmp[16u + grp] = r;
                    else sgTmp[24u + grp] = r;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint groupsPerVec = max(1u, dim >> 7u);
        const size_t dataBytes = 128ul * dim;
        const size_t pageBytes = dataBytes + 256ul * groupsPerVec * 4ul;
        device uchar* page = poolBytes + (size_t)pageId * pageBytes;
        const float mn = sgTmp[16u + grp];
        const float mx = sgTmp[24u + grp];
        const float sc = max((mx - mn) / 15.0f, 6.103515625e-5f);
        const float inv = 1.0f / sc;
        const uint q = (tid < dim) ? uint(rint(clamp((v - mn) * inv, 0.0f, 15.0f))) : 0u;
        if (tid == 0u) {
            for (uint g = 0u; g < groupsPerVec; ++g) {
                const float lo = sgTmp[16u + g], hi = sgTmp[24u + g];
                q4Tmp[g] = half2(half(max((hi - lo) / 15.0f, 6.103515625e-5f)), half(lo));
                *((device half2*)(page + dataBytes) + (size_t)pageOff * groupsPerVec + g) = q4Tmp[g];
            }
        }
        const uint partnerQ = simd_shuffle_xor(q, 1u);
        if ((tid & 1u) == 0u && tid < dim) {
            (page + (size_t)pageOff * (dim >> 1u))[tid >> 1u] = uchar((q & 0x0Fu) | ((partnerQ & 0x0Fu) << 4u));
        }
    }
}

template <uint KV_MODE>
METAL_FUNC float smqa_read_kv_scalar(
    device const uchar* poolBytes,
    uint pageId,
    uint pageOff,
    uint dim,
    uint col
) {
    if constexpr (KV_MODE == 0u) {
        return float(((device const half*)poolBytes)[((size_t)pageId * 256u + pageOff) * dim + col]);
    } else if constexpr (KV_MODE == 1u) {
        const size_t dataBytes = 256ul * dim;
        const size_t pageBytes = dataBytes + 512ul;
        device const uchar* page = poolBytes + (size_t)pageId * pageBytes;
        const half sc = *((device const half*)(page + dataBytes + (size_t)pageOff * 2ul));
        return float(((device const char*)(page + (size_t)pageOff * dim))[col]) * float(sc);
    } else {
        const uint groupsPerVec = max(1u, dim >> 7u);
        const size_t dataBytes = 128ul * dim;
        const size_t pageBytes = dataBytes + 256ul * groupsPerVec * 4ul;
        device const uchar* page = poolBytes + (size_t)pageId * pageBytes;
        const half2 sm = *((device const half2*)(page + dataBytes) + (size_t)pageOff * groupsPerVec + (col >> 7u));
        const uchar b = (page + (size_t)pageOff * (dim >> 1u))[col >> 1u];
        const uint nib = ((col & 1u) == 0u) ? uint(b & 0x0Fu) : uint(b >> 4u);
        return fma(float(nib), float(sm.x), float(sm.y));
    }
}

template <uint KV_MODE>
METAL_FUNC void smqa_kv_write_impl(
    device const bfloat* qkv,
    device uchar*        kPool,
    device uchar*        vPool,
    device const int*    pageTable,
    constant SMQAKVWriteParams& p,
    threadgroup float*   sgTmp,
    threadgroup half2*   q4Tmp,
    uint2                tg,
    uint                 tid,
    uint                 sg,
    uint                 lane
) {
    const uint t = tg.x;
    const uint isV = tg.y;
    if (t >= p.T) return;
    const uint pos = p.pos0 + t;
    const uint pageId = uint(pageTable[pos >> 8u]);
    const uint pageOff = pos & 255u;
    device const bfloat* row = qkv + (size_t)t * p.qkvStride + p.qDim + (isV != 0u ? p.kvDim : 0u);
    device uchar* dstPool = (isV != 0u) ? vPool : kPool;
    smqa_write_vec_kv<KV_MODE>(row, dstPool, pageId, pageOff, p.kvDim, tid, lane, sg, sgTmp, q4Tmp);
}

#define QWG_SMQA_KV_WRITE_KERNEL(NAME, MODE) \
kernel void NAME( \
    device const bfloat* qkv [[buffer(0)]], device uchar* kPool [[buffer(1)]], \
    device uchar* vPool [[buffer(2)]], device const int* pageTable [[buffer(3)]], \
    constant SMQAKVWriteParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float sgTmp[32]; \
    threadgroup half2 q4Tmp[4]; \
    smqa_kv_write_impl<MODE>(qkv, kPool, vPool, pageTable, p, sgTmp, q4Tmp, tg, tid, sg, lane); \
}

QWG_SMQA_KV_WRITE_KERNEL(qwg_smqa_kv_write_f16, 0u)
QWG_SMQA_KV_WRITE_KERNEL(qwg_smqa_kv_write_q8,  1u)
QWG_SMQA_KV_WRITE_KERNEL(qwg_smqa_kv_write_q4,  2u)

kernel void qwg_smqa_indexer_q_layernorm_fwht32(
    device const bfloat* normedHidden [[buffer(0)]],
    device const bfloat* qNormW       [[buffer(1)]],
    device const bfloat* qNormB       [[buffer(2)]],
    device half*         outRot       [[buffer(3)]],
    constant SMQAIdxQNormParams& p    [[buffer(4)]],
    uint                 t            [[threadgroup_position_in_grid]],
    uint                 tid          [[thread_index_in_threadgroup]],
    uint                 sg           [[simdgroup_index_in_threadgroup]],
    uint                 lane         [[thread_index_in_simdgroup]]
) {
    if (t >= p.T) return;
    threadgroup float sgPart[16];
    device const bfloat* xT = normedHidden + (size_t)t * p.hidden;
    float sum = 0.0f;
    for (uint d = tid; d < p.hidden; d += 256u) sum += float(xT[d]);
    sum = simd_sum(sum);
    if (lane == 0u) sgPart[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float s = simd_sum((lane < 8u) ? sgPart[lane] : 0.0f);
        if (lane == 0u) sgPart[0] = s / float(p.hidden);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = sgPart[0];

    float varSum = 0.0f;
    for (uint d = tid; d < p.hidden; d += 256u) {
        const float dv = float(xT[d]) - mean;
        varSum = fma(dv, dv, varSum);
    }
    varSum = simd_sum(varSum);
    if (lane == 0u) sgPart[sg] = varSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float s = simd_sum((lane < 8u) ? sgPart[lane] : 0.0f);
        if (lane == 0u) sgPart[0] = rsqrt(s / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invStd = sgPart[0];

    device half* outT = outRot + (size_t)t * p.hidden;
    for (uint d = tid; d < p.hidden; d += 256u) {
        const float normVal = (float(xT[d]) - mean) * invStd * float(qNormW[d]) + float(qNormB[d]);
        outT[d] = half(qwg_fwht32_lane_f32(normVal, lane));
    }
}

kernel void qwg_smqa_indexer_knorm_cache(
    device const bfloat* rawK       [[buffer(0)]],
    device const bfloat* rawW       [[buffer(1)]],
    device const bfloat* kNormW     [[buffer(2)]],
    device const bfloat* kNormB     [[buffer(3)]],
    device half*         idxKPool   [[buffer(4)]],
    device const int*    pageTable  [[buffer(5)]],
    device float*        wScaledOut [[buffer(6)]],
    constant SMQAIdxKNormParams& p  [[buffer(7)]],
    uint                 t          [[threadgroup_position_in_grid]],
    uint                 tid        [[thread_index_in_threadgroup]],
    uint                 sg         [[simdgroup_index_in_threadgroup]],
    uint                 lane       [[thread_index_in_simdgroup]]
) {
    if (t >= p.T) return;
    threadgroup float sgPart[8];
    device const bfloat* kRow = rawK + (size_t)t * p.kStride;
    float sum = 0.0f;
    for (uint d = tid; d < p.idxDim; d += 256u) sum += float(kRow[d]);
    sum = simd_sum(sum);
    if (lane == 0u) sgPart[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float s = simd_sum((lane < 8u) ? sgPart[lane] : 0.0f);
        if (lane == 0u) sgPart[0] = s / float(p.idxDim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = sgPart[0];

    float varSum = 0.0f;
    for (uint d = tid; d < p.idxDim; d += 256u) {
        const float dv = float(kRow[d]) - mean;
        varSum = fma(dv, dv, varSum);
    }
    varSum = simd_sum(varSum);
    if (lane == 0u) sgPart[sg] = varSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float s = simd_sum((lane < 8u) ? sgPart[lane] : 0.0f);
        if (lane == 0u) sgPart[0] = rsqrt(s / float(p.idxDim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float invStd = sgPart[0];

    const uint pos = p.pos0 + t;
    const uint pageId = uint(pageTable[pos >> 8u]);
    const uint pageOff = pos & 255u;
    device half* dstK = idxKPool + ((size_t)pageId * 256u + pageOff) * p.idxDim;
    for (uint d = tid; d < p.idxDim; d += 256u) {
        const float kv = (float(kRow[d]) - mean) * invStd * float(kNormW[d]) + float(kNormB[d]);
        dstK[d] = half(kv);
    }
    if (tid < p.idxHeads && p.wStride > 0u) {
        wScaledOut[(size_t)t * p.idxHeads + tid] = float(rawW[(size_t)t * p.wStride + tid]) * p.weightsScale;
    }
}

kernel void qwg_smqa_indexer_score(
    device const bfloat* qIdx        [[buffer(0)]],
    device const float*  wScaled     [[buffer(1)]],
    device const half*   idxKPool    [[buffer(2)]],
    device const int*    pageTable   [[buffer(3)]],
    device atomic_uint*  scoreOut    [[buffer(4)]],
    constant SMQAIdxScoreParams& p   [[buffer(5)]],
    uint2                tg          [[threadgroup_position_in_grid]],
    uint                 tid         [[thread_index_in_threadgroup]],
    uint                 sg          [[simdgroup_index_in_threadgroup]],
    uint                 lane        [[thread_index_in_simdgroup]]
) {
    const uint t = tg.y;
    if (t >= p.T) return;
    const uint validLen = p.pos0 + t + 1u;
    const uint j = tg.x * 8u + sg;

    threadgroup float shQ[4 * 128];
    threadgroup float shW[4];
    const uint totalQ = p.idxHeads * p.idxDim;
    device const bfloat* qRow = qIdx + (size_t)t * totalQ;
    for (uint i = tid; i < totalQ; i += 256u) shQ[i] = float(qRow[i]);
    if (tid < p.idxHeads) shW[tid] = wScaled[(size_t)t * p.idxHeads + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j >= validLen) return;

    const uint pageId = uint(pageTable[j >> 8u]);
    const uint pageOff = j & 255u;
    device const half* kPtr = idxKPool + ((size_t)pageId * 256u + pageOff) * p.idxDim;
    const uint c0 = lane * 4u;
    const float4 kv = (c0 < p.idxDim) ? float4(*(device const half4*)(kPtr + c0)) : float4(0.0f);

    float totalScore = 0.0f;
    for (uint h = 0u; h < p.idxHeads; ++h) {
        const float4 qv = (c0 < p.idxDim) ? float4(*(threadgroup const float4*)(shQ + h * p.idxDim + c0)) : float4(0.0f);
        const float d = simd_sum(dot(qv, kv));
        totalScore = fma(shW[h], max(0.0f, d), totalScore);
    }
    if (lane == 0u) {
        atomic_store_explicit(&scoreOut[(size_t)t * p.scoreStride + j], as_type<uint>(totalScore), memory_order_relaxed);
    }
}

kernel void qwg_smqa_indexer_score_tiled(
    device const bfloat* qIdx        [[buffer(0)]],
    device const float*  wScaled     [[buffer(1)]],
    device const half*   idxKPool    [[buffer(2)]],
    device const int*    pageTable   [[buffer(3)]],
    device atomic_uint*  scoreOut    [[buffer(4)]],
    constant SMQAIdxScoreParams& p   [[buffer(5)]],
    uint2                tg          [[threadgroup_position_in_grid]],
    uint                 tid         [[thread_index_in_threadgroup]],
    uint                 sg          [[simdgroup_index_in_threadgroup]],
    uint                 lane        [[thread_index_in_simdgroup]]
) {
    const uint t0 = tg.y * 4u;
    if (t0 >= p.T) return;
    const uint rows = min(4u, p.T - t0);
    const uint rowStrideQ = p.idxHeads * p.idxDim;
    const uint j = tg.x * 8u + sg;

    threadgroup float shQ[4 * 512];
    threadgroup float shW[4 * 4];
    for (uint q = 0u; q < rows; ++q) {
        device const bfloat* qRow = qIdx + (size_t)(t0 + q) * rowStrideQ;
        for (uint i = tid; i < rowStrideQ; i += 256u) shQ[q * rowStrideQ + i] = float(qRow[i]);
    }
    if (tid < rows * p.idxHeads) {
        const uint q = tid / p.idxHeads;
        const uint h = tid - q * p.idxHeads;
        shW[q * 4u + h] = wScaled[(size_t)(t0 + q) * p.idxHeads + h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j >= p.pos0 + t0 + rows) return;

    const uint pageId = uint(pageTable[j >> 8u]);
    const uint pageOff = j & 255u;
    device const half* kPtr = idxKPool + ((size_t)pageId * 256u + pageOff) * p.idxDim;
    const uint c0 = lane * 4u;
    const float4 kv = (c0 < p.idxDim) ? float4(*(device const half4*)(kPtr + c0)) : float4(0.0f);

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    for (uint h = 0u; h < p.idxHeads; ++h) {
        const uint hOff = h * p.idxDim + c0;
        const bool inDim = (c0 < p.idxDim);
        const float4 q0 = inDim ? *(threadgroup const float4*)(shQ + hOff) : float4(0.0f);
        const float4 q1 = (1u < rows && inDim) ? *(threadgroup const float4*)(shQ + rowStrideQ + hOff) : float4(0.0f);
        const float4 q2 = (2u < rows && inDim) ? *(threadgroup const float4*)(shQ + 2u * rowStrideQ + hOff) : float4(0.0f);
        const float4 q3 = (3u < rows && inDim) ? *(threadgroup const float4*)(shQ + 3u * rowStrideQ + hOff) : float4(0.0f);
        tot0 = fma(shW[h],        max(0.0f, simd_sum(dot(q0, kv))), tot0);
        tot1 = fma(shW[4u + h],   max(0.0f, simd_sum(dot(q1, kv))), tot1);
        tot2 = fma(shW[8u + h],   max(0.0f, simd_sum(dot(q2, kv))), tot2);
        tot3 = fma(shW[12u + h],  max(0.0f, simd_sum(dot(q3, kv))), tot3);
    }
    if (lane == 0u) {
        if (j <= p.pos0 + t0) atomic_store_explicit(&scoreOut[(size_t)t0 * p.scoreStride + j], as_type<uint>(tot0), memory_order_relaxed);
        if (1u < rows && j <= p.pos0 + t0 + 1u) atomic_store_explicit(&scoreOut[(size_t)(t0 + 1u) * p.scoreStride + j], as_type<uint>(tot1), memory_order_relaxed);
        if (2u < rows && j <= p.pos0 + t0 + 2u) atomic_store_explicit(&scoreOut[(size_t)(t0 + 2u) * p.scoreStride + j], as_type<uint>(tot2), memory_order_relaxed);
        if (3u < rows && j <= p.pos0 + t0 + 3u) atomic_store_explicit(&scoreOut[(size_t)(t0 + 3u) * p.scoreStride + j], as_type<uint>(tot3), memory_order_relaxed);
    }
}

kernel void qwg_smqa_indexer_select(
    device atomic_uint* scoreScratch [[buffer(0)]],
    device int*         topKIndices  [[buffer(1)]],
    device int*         topKCounts   [[buffer(2)]],
    constant SMQAIdxScoreParams& p   [[buffer(3)]],
    uint                t            [[threadgroup_position_in_grid]],
    uint                tid          [[thread_index_in_threadgroup]]
) {
    if (t >= p.T) return;
    threadgroup atomic_uint hist[256];
    threadgroup uint tgState[4];
    const uint validLen = p.pos0 + t + 1u;
    device int* dstList = topKIndices + (size_t)t * p.listStride;

    if (p.topK == 0u || validLen <= p.topK) {
        for (uint j = tid; j < validLen; j += 256u) dstList[j] = int(j);
        if (tid == 0u) topKCounts[t] = int(validLen);
        return;
    }
    device atomic_uint* rowScores = scoreScratch + (size_t)t * p.scoreStride;
    qwg_mla_select_pools(rowScores, validLen, p.topK, dstList, topKCounts + t, tid, hist, tgState);
}

template <uint KV_MODE, bool SPARSE>
METAL_FUNC void smqa_attn_step_impl(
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
    constant SMQAAttnParams& p,
    threadgroup float    (&shK)[4][256],
    threadgroup float    (&shV)[4][256],
    uint2                tg,
    uint                 tid,
    uint                 sg,
    uint                 lane
) {
    const uint t = tg.y;
    const uint splitIdx = tg.x;
    if (t >= p.T || splitIdx >= p.numSplits || p.qHeads > 16u || p.headDim > 256u) return;

    const uint validTotal = SPARSE ? uint(max(0, topKCounts[t])) : (p.pos0 + t + 1u);
    const uint jStart = splitIdx * p.splitChunk;
    const uint jEnd = min(validTotal, jStart + p.splitChunk);

    const uint colsPerLane = (p.headDim + 31u) >> 5u;
    const uint qkvStride = (p.qHeads + 2u) * p.headDim;
    device const bfloat* qRowT = qkv + (size_t)t * qkvStride;
    device const int* rowList = SPARSE ? (topKIndices + (size_t)t * p.listStride) : nullptr;

    float q0[8], q1[8], o0[8], o1[8];
    const uint h0 = sg;
    const uint h1 = sg + 8u;
    for (uint c = 0u; c < 8u; ++c) {
        const uint col = c * 32u + lane;
        if (c < colsPerLane && col < p.headDim) {
            q0[c] = (h0 < p.qHeads) ? float(qRowT[(size_t)h0 * p.headDim + col]) : 0.0f;
            q1[c] = (h1 < p.qHeads) ? float(qRowT[(size_t)h1 * p.headDim + col]) : 0.0f;
        } else {
            q0[c] = 0.0f; q1[c] = 0.0f;
        }
        o0[c] = 0.0f; o1[c] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;

    for (uint blk = jStart; blk < jEnd; blk += 4u) {
        const uint bCnt = min(4u, jEnd - blk);
        for (uint u = 0u; u < bCnt; ++u) {
            const uint pos = SPARSE ? min(uint(max(rowList[blk + u], 0)), p.pos0 + t) : (blk + u);
            const uint pageId = uint(pageTable[pos >> 8u]);
            const uint pageOff = pos & 255u;
            if (tid < p.headDim) {
                shK[u][tid] = smqa_read_kv_scalar<KV_MODE>(kPool, pageId, pageOff, p.headDim, tid);
                shV[u][tid] = smqa_read_kv_scalar<KV_MODE>(vPool, pageId, pageOff, p.headDim, tid);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint u = 0u; u < bCnt; ++u) {
            float s0 = 0.0f, s1 = 0.0f;
            for (uint c = 0u; c < colsPerLane; ++c) {
                const uint col = c * 32u + lane;
                const float kv = (col < p.headDim) ? shK[u][col] : 0.0f;
                s0 = fma(q0[c], kv, s0);
                s1 = fma(q1[c], kv, s1);
            }
            const float logit0 = simd_sum(s0) * p.scale;
            const float logit1 = simd_sum(s1) * p.scale;

            const float nm0 = max(m0, logit0);
            const float alpha0 = (m0 > -1e29f) ? exp(m0 - nm0) : 0.0f;
            const float p0w = exp(logit0 - nm0);
            l0 = fma(l0, alpha0, p0w);
            m0 = nm0;

            const float nm1 = max(m1, logit1);
            const float alpha1 = (m1 > -1e29f) ? exp(m1 - nm1) : 0.0f;
            const float p1w = exp(logit1 - nm1);
            l1 = fma(l1, alpha1, p1w);
            m1 = nm1;

            for (uint c = 0u; c < colsPerLane; ++c) {
                const uint col = c * 32u + lane;
                const float vv = (col < p.headDim) ? shV[u][col] : 0.0f;
                o0[c] = fma(p0w, vv, o0[c] * alpha0);
                o1[c] = fma(p1w, vv, o1[c] * alpha1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.numSplits == 1u) {
        const float invL0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float invL1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const uint totalOut = p.qHeads * p.headDim;
        const size_t tBase = (size_t)t * totalOut;
        for (uint c = 0u; c < colsPerLane; ++c) {
            const uint col = c * 32u + lane;
            if (col >= p.headDim) continue;
            const float y0 = o0[c] * invL0;
            const float y1 = o1[c] * invL1;
            const float r0 = qwg_fwht32_lane_f32(y0, lane);
            const float r1 = qwg_fwht32_lane_f32(y1, lane);
            if (h0 < p.qHeads) {
                const size_t idx0 = tBase + (size_t)h0 * p.headDim + col;
                if ((p.outFlags & 2u) != 0u) finalRawOut[idx0] = qwg_fp_bf16(y0);
                if ((p.outFlags & 1u) != 0u) finalRotOut[idx0] = half(r0);
            }
            if (h1 < p.qHeads) {
                const size_t idx1 = tBase + (size_t)h1 * p.headDim + col;
                if ((p.outFlags & 2u) != 0u) finalRawOut[idx1] = qwg_fp_bf16(y1);
                if ((p.outFlags & 1u) != 0u) finalRotOut[idx1] = half(r1);
            }
        }
    } else {
        const size_t spBase = ((size_t)t * p.numSplits + splitIdx) * p.qHeads;
        if (lane == 0u) {
            if (h0 < p.qHeads) partML[spBase + h0] = float2(m0, l0);
            if (h1 < p.qHeads) partML[spBase + h1] = float2(m1, l1);
        }
        for (uint c = 0u; c < colsPerLane; ++c) {
            const uint col = c * 32u + lane;
            if (col >= p.headDim) continue;
            if (h0 < p.qHeads) partOut[(spBase + h0) * p.headDim + col] = o0[c];
            if (h1 < p.qHeads) partOut[(spBase + h1) * p.headDim + col] = o1[c];
        }
    }
}

#define QWG_SMQA_ATTN_KERNEL(NAME, MODE, IS_SPARSE) \
kernel void NAME( \
    device const bfloat* qkv [[buffer(0)]], device const uchar* kPool [[buffer(1)]], \
    device const uchar* vPool [[buffer(2)]], device const int* pageTable [[buffer(3)]], \
    device const int* topKIndices [[buffer(4)]], device const int* topKCounts [[buffer(5)]], \
    device float* partOut [[buffer(6)]], device float2* partML [[buffer(7)]], \
    device half* finalRotOut [[buffer(8)]], device bfloat* finalRawOut [[buffer(9)]], \
    constant SMQAAttnParams& p [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float shK[4][256]; \
    threadgroup float shV[4][256]; \
    smqa_attn_step_impl<MODE, IS_SPARSE>(qkv, kPool, vPool, pageTable, topKIndices, topKCounts, partOut, partML, finalRotOut, finalRawOut, p, shK, shV, tg, tid, sg, lane); \
}

QWG_SMQA_ATTN_KERNEL(qwg_smqa_dense_attn_f16,  0u, false)
QWG_SMQA_ATTN_KERNEL(qwg_smqa_dense_attn_q8,   1u, false)
QWG_SMQA_ATTN_KERNEL(qwg_smqa_dense_attn_q4,   2u, false)
QWG_SMQA_ATTN_KERNEL(qwg_smqa_sparse_attn_f16, 0u, true)
QWG_SMQA_ATTN_KERNEL(qwg_smqa_sparse_attn_q8,  1u, true)
QWG_SMQA_ATTN_KERNEL(qwg_smqa_sparse_attn_q4,  2u, true)

kernel void qwg_smqa_split_combine(
    device const float*  partOut     [[buffer(0)]],
    device const float2* partML      [[buffer(1)]],
    device half*         finalRotOut [[buffer(2)]],
    device bfloat*       finalRawOut [[buffer(3)]],
    constant SMQAAttnParams& p       [[buffer(4)]],
    uint2                tg          [[threadgroup_position_in_grid]],
    uint                 sg          [[simdgroup_index_in_threadgroup]],
    uint                 lane        [[thread_index_in_simdgroup]]
) {
    const uint t = tg.y;
    const uint blk = tg.x;
    const uint h = blk * 8u + sg;
    if (t >= p.T || h >= p.qHeads) return;

    float gM = -1e30f;
    float gL = 0.0f;
    float o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint colsPerLane = (p.headDim + 31u) >> 5u;

    for (uint s = 0u; s < p.numSplits; ++s) {
        const size_t spIdx = ((size_t)t * p.numSplits + s) * p.qHeads + h;
        const float2 ml = partML[spIdx];
        if (ml.y <= 0.0f) continue;
        const float nm = max(gM, ml.x);
        const float prevScale = (gM > -1e29f) ? exp(gM - nm) : 0.0f;
        const float curScale = exp(ml.x - nm);
        gL = fma(gL, prevScale, ml.y * curScale);
        gM = nm;
        for (uint c = 0u; c < colsPerLane; ++c) {
            const uint col = c * 32u + lane;
            if (col < p.headDim) {
                o[c] = fma(partOut[spIdx * p.headDim + col], curScale, o[c] * prevScale);
            }
        }
    }
    const float invL = (gL > 0.0f) ? (1.0f / gL) : 0.0f;
    const size_t outBase = ((size_t)t * p.qHeads + h) * p.headDim;
    for (uint c = 0u; c < colsPerLane; ++c) {
        const uint col = c * 32u + lane;
        if (col >= p.headDim) continue;
        const float y = o[c] * invL;
        const float r = qwg_fwht32_lane_f32(y, lane);
        if ((p.outFlags & 2u) != 0u) finalRawOut[outBase + col] = qwg_fp_bf16(y);
        if ((p.outFlags & 1u) != 0u) finalRotOut[outBase + col] = half(r);
    }
}
