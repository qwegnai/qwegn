// qwattn_mla_mma_split.metal — Apple9+ simdgroup-MMA Split-K sparse MLA & DSA attention.
// Writes normalized log2-domain partials (partO, partML) consumed by qwg_mla*_combine.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "../include/qw_mla_dequant.metalh"

using namespace metal;
constant bool QW_FC_MLA_POLAR_KPE [[function_constant(249)]];

#define MLA_SPLIT_HG   16u
#define MLA_SPLIT_TK   16u
#define MLA_SPLIT_RANK 512u
#define MLA_SPLIT_KS   (MLA_SPLIT_RANK + 8u)
#define MLA_SPLIT_KPS  68u

static inline uint qw_mla_split_row(uint l) {
    return ((l >> 4) & 1u) * 4u + ((l >> 2) & 1u) * 2u + ((l >> 1) & 1u);
}

static inline uint qw_mla_split_col(uint l) {
    return ((l >> 3) & 1u) * 4u + (l & 1u) * 2u;
}

static inline __attribute__((always_inline)) void qw_mla_split_pv_row8(
    thread simdgroup_float8x8 (&oacc)[8],
    simdgroup_half8x8 pf0, simdgroup_half8x8 pf1,
    threadgroup half* ks, uint ksStride, uint sg, float corr
) {
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < 8u; ++b) {
        const uint col = sg * 64u + b * 8u;
        simdgroup_half8x8 kf0, kf1;
        simdgroup_load(kf0, ks + col, ksStride);
        simdgroup_load(kf1, ks + 8u * ksStride + col, ksStride);
        auto e = oacc[b].thread_elements();
        e[0] *= corr; e[1] *= corr;
        oacc[b].thread_elements() = e;
        simdgroup_multiply_accumulate(oacc[b], pf0, kf0, oacc[b]);
        simdgroup_multiply_accumulate(oacc[b], pf1, kf1, oacc[b]);
    }
}

static inline __attribute__((always_inline)) void qw_mla_split_store_row8(
    thread simdgroup_float8x8 (&oacc)[8],
    device half* dst, uint sg, uint cl, float inv
) {
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < 8u; ++b) {
        const auto e = oacc[b].thread_elements();
        const uint col = sg * 64u + b * 8u + cl;
        *(device half2*)(dst + col) = half2(half(e[0] * inv), half(e[1] * inv));
    }
}

// Grid: (T, qHeads / 16, nSplit), Threadgroup: (256, 1, 1).
kernel void qwg_mla_sparse_attn_mma_split(
    device const half*           qAbs      [[buffer(0)]],
    device const half*           kPool     [[buffer(1)]],
    device const half*           vPool     [[buffer(2)]],
    device const int*            kTable    [[buffer(3)]],
    device const int*            vTable    [[buffer(4)]],
    device const int*            blockList [[buffer(5)]],
    device half*                 partO     [[buffer(6)]],
    constant MLASparseAttnParams& p        [[buffer(7)]],
    device float2*               partML    [[buffer(8)]],
    uint3                        tg        [[threadgroup_position_in_grid]],
    uint3                        ntg       [[threadgroups_per_grid]],
    uint                         tid       [[thread_index_in_threadgroup]],
    uint                         sg        [[simdgroup_index_in_threadgroup]],
    uint                         lane      [[thread_index_in_simdgroup]]
) {
    const uint t = tg.x, h0 = tg.y * MLA_SPLIT_HG, z = tg.z, nSplit = ntg.z;
    if (t >= p.T) return;

    threadgroup half  ks[MLA_SPLIT_TK * MLA_SPLIT_KS];
    threadgroup union {
        float s[2u * MLA_SPLIT_HG * MLA_SPLIT_TK];
        half  p[MLA_SPLIT_HG * MLA_SPLIT_TK];
    } spBuf;
    threadgroup float corrH[MLA_SPLIT_HG];
    threadgroup float mH[MLA_SPLIT_HG];
    threadgroup float lH[MLA_SPLIT_HG];

    const uint halfRank = MLA_SPLIT_RANK / 2u;
    const uint pq = p.pos0 + t;
    const uint nPools = (pq + 1u) >> 2u;
    const uint cnt = min(min(p.topKPools, 1024u), nPools);
    const uint tailStart = nPools << 2u;
    const uint slots = (cnt << 2u) + (pq + 1u - tailStart);
    const float scale2 = rsqrt(float(p.headDim)) * 1.4426950408889634f;
    const bool densePools = (nPools <= p.topKPools);
    device const int* rowList = blockList + (size_t)t * p.listStride;

    const uint chunk = (((slots + nSplit - 1u) / nSplit) + 15u) & ~15u;
    const uint sBegin = min(slots, z * chunk);
    const uint sEnd = min(slots, sBegin + chunk);
    if (sBegin >= sEnd) {
        if (tid < MLA_SPLIT_HG) {
            partML[((size_t)t * nSplit + z) * p.qHeads + h0 + tid] = float2(-1e30f, 0.0f);
        }
        return;
    }

    if (tid < MLA_SPLIT_HG) { mH[tid] = -1e30f; lH[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rl = qw_mla_split_row(lane), cl = qw_mla_split_col(lane);
    const uint sHb = sg & 1u, sTb = (sg >> 1u) & 1u, kHalf = sg >> 2u;
    device const half* qBase = qAbs + ((size_t)t * p.qHeads + h0 + sHb * 8u) * MLA_SPLIT_RANK;

    simdgroup_float8x8 oacc0[8], oacc1[8];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < 8u; ++b) {
        oacc0[b] = simdgroup_float8x8(0.0f);
        oacc1[b] = simdgroup_float8x8(0.0f);
    }

    for (uint s0 = sBegin; s0 < sEnd; s0 += MLA_SPLIT_TK) {
        for (uint i = tid; i < MLA_SPLIT_TK * (MLA_SPLIT_RANK / 4u); i += 256u) {
            const uint r = i / (MLA_SPLIT_RANK / 4u);
            const uint c4 = (i - r * (MLA_SPLIT_RANK / 4u)) * 4u;
            const uint slot = s0 + r;
            half4 v = half4(0.0h);
            if (slot < sEnd) {
                const uint j = (slot < (cnt << 2u))
                    ? (((densePools ? (slot >> 2u) : uint(rowList[slot >> 2u])) << 2u) + (slot & 3u))
                    : (tailStart + (slot - (cnt << 2u)));
                const uint pageSlot = j >> 8u, pageOff = j & 255u;
                if (c4 < halfRank) {
                    const uint pg = uint(kTable[pageSlot]);
                    v = qw_mla_load_kv_half4((device const uchar*)kPool, pg, pageOff, c4, p.kvMode);
                } else {
                    const uint pg = uint(vTable[pageSlot]);
                    v = qw_mla_load_kv_half4((device const uchar*)vPool, pg, pageOff, c4 - halfRank, p.kvMode);
                }
            }
            *(threadgroup half4*)(ks + r * MLA_SPLIT_KS + c4) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            simdgroup_float8x8 sacc = simdgroup_float8x8(0.0f);
            for (uint d = kHalf * 32u; d < kHalf * 32u + 32u; ++d) {
                simdgroup_half8x8 qf, kf;
                simdgroup_load(qf, qBase + d * 8u, MLA_SPLIT_RANK);
                simdgroup_load(kf, ks + sTb * 8u * MLA_SPLIT_KS + d * 8u, MLA_SPLIT_KS, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sacc, qf, kf, sacc);
            }
            auto e = sacc.thread_elements();
            const uint hr = sHb * 8u + rl;
            for (uint i = 0u; i < 2u; ++i) {
                const uint col = sTb * 8u + cl + i;
                spBuf.s[(kHalf * MLA_SPLIT_HG + hr) * MLA_SPLIT_TK + col] = e[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half paH = half(0.0h), pbH = half(0.0h);
        uint hr = 0u, c0 = 0u;
        if (tid < 128u) {
            hr = tid >> 3u; c0 = (tid & 7u) * 2u;
            const float a = (s0 + c0 < sEnd)
                ? (spBuf.s[hr * MLA_SPLIT_TK + c0] + spBuf.s[(MLA_SPLIT_HG + hr) * MLA_SPLIT_TK + c0]) * scale2 : -1e30f;
            const float b = (s0 + c0 + 1u < sEnd)
                ? (spBuf.s[hr * MLA_SPLIT_TK + c0 + 1u] + spBuf.s[(MLA_SPLIT_HG + hr) * MLA_SPLIT_TK + c0 + 1u]) * scale2 : -1e30f;
            float mx = max(a, b);
            mx = max(mx, simd_shuffle_xor(mx, 1u));
            mx = max(mx, simd_shuffle_xor(mx, 2u));
            mx = max(mx, simd_shuffle_xor(mx, 4u));
            const float mOld = mH[hr];
            const float mNew = max(mOld, mx);
            const float pa = (mNew <= -1e29f || a <= -1e29f) ? 0.0f : fast::exp2(a - mNew);
            const float pb = (mNew <= -1e29f || b <= -1e29f) ? 0.0f : fast::exp2(b - mNew);
            paH = half(pa);
            pbH = half(pb);
            float sm = pa + pb;
            sm += simd_shuffle_xor(sm, 1u);
            sm += simd_shuffle_xor(sm, 2u);
            sm += simd_shuffle_xor(sm, 4u);
            const float corr = (mOld <= -1e29f) ? 0.0f : fast::exp2(mOld - mNew);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if ((tid & 7u) == 0u) {
                corrH[hr] = corr;
                mH[hr] = mNew;
                lH[hr] = lH[hr] * corr + sm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            spBuf.p[hr * MLA_SPLIT_TK + c0] = paH;
            spBuf.p[hr * MLA_SPLIT_TK + c0 + 1u] = pbH;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const float c0 = corrH[rl], c1 = corrH[8u + rl];
            simdgroup_half8x8 pf00, pf01, pf10, pf11;
            simdgroup_load(pf00, spBuf.p, MLA_SPLIT_TK);
            simdgroup_load(pf01, spBuf.p + 8u, MLA_SPLIT_TK);
            simdgroup_load(pf10, spBuf.p + 8u * MLA_SPLIT_TK, MLA_SPLIT_TK);
            simdgroup_load(pf11, spBuf.p + 8u * MLA_SPLIT_TK + 8u, MLA_SPLIT_TK);
            qw_mla_split_pv_row8(oacc0, pf00, pf01, ks, MLA_SPLIT_KS, sg, c0);
            qw_mla_split_pv_row8(oacc1, pf10, pf11, ks, MLA_SPLIT_KS, sg, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const size_t mlBase = ((size_t)t * nSplit + z) * p.qHeads;
    if (tid < MLA_SPLIT_HG) partML[mlBase + h0 + tid] = float2(mH[tid], lH[tid]);
    {
        const float l0 = lH[rl];
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        device half* dst0 = partO + (mlBase + h0 + rl) * MLA_SPLIT_RANK;
        qw_mla_split_store_row8(oacc0, dst0, sg, cl, inv0);
        const float l1 = lH[8u + rl];
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        device half* dst1 = partO + (mlBase + h0 + 8u + rl) * MLA_SPLIT_RANK;
        qw_mla_split_store_row8(oacc1, dst1, sg, cl, inv1);
    }
}

// Grid: (T, qHeads / 16, nSplit), Threadgroup: (256, 1, 1).
// attnSink is folded once in qwg_mla_dsa_sparse_attn_combine.
kernel void qwg_mla_dsa_sparse_attn_mma_split(
    device const half*              qAbs      [[buffer(0)]],
    device const half*              kPool     [[buffer(1)]],
    device const half*              vPool     [[buffer(2)]],
    device const int*               kTable    [[buffer(3)]],
    device const int*               vTable    [[buffer(4)]],
    device const int*               blockList [[buffer(5)]],
    device half*                    partO     [[buffer(6)]],
    constant MLADSASparseAttnParams& p        [[buffer(7)]],
    device float2*                  partML    [[buffer(8)]],
    device const half*              mlaQFull  [[buffer(9)]],
    device const half*              kPeCache  [[buffer(10)]],
    device const float*             attnSink  [[buffer(11)]],
    uint3                           tg        [[threadgroup_position_in_grid]],
    uint3                           ntg       [[threadgroups_per_grid]],
    uint                            tid       [[thread_index_in_threadgroup]],
    uint                            sg        [[simdgroup_index_in_threadgroup]],
    uint                            lane      [[thread_index_in_simdgroup]]
) {
    (void)attnSink;
    const uint t = tg.x, h0 = tg.y * MLA_SPLIT_HG, z = tg.z, nSplit = ntg.z;
    if (t >= p.T) return;

    threadgroup half  ks[MLA_SPLIT_TK * MLA_SPLIT_KS];
    threadgroup union {
        half  kps[MLA_SPLIT_TK * MLA_SPLIT_KPS];
        float s[2u * MLA_SPLIT_HG * MLA_SPLIT_TK];
        half  p[MLA_SPLIT_HG * MLA_SPLIT_TK];
    } kpsSp;
    threadgroup float corrH[MLA_SPLIT_HG];
    threadgroup float mH[MLA_SPLIT_HG];
    threadgroup float lH[MLA_SPLIT_HG];

    const uint halfRank = MLA_SPLIT_RANK / 2u;
    const uint seqLen = p.pos0 + t + 1u;
    const bool isDenseStream = (p.topK == 0u);
    const uint startTok = isDenseStream
        ? ((p.windowTokens > 0u && seqLen > p.windowTokens) ? (seqLen - p.windowTokens) : 0u)
        : 0u;
    const uint denseLim = p.topK + p.windowTokens;
    uint slots = isDenseStream ? (seqLen - startTok) : min(min(seqLen, denseLim), 2560u);
    const float baseScale = (p.softmaxScale > 0.0f) ? p.softmaxScale : rsqrt(float(p.headDim));
    const float scale2 = baseScale * 1.4426950408889634f;
    const bool directSeq = (!isDenseStream && seqLen <= denseLim);
    device const int* rowList = blockList + (size_t)t * p.listStride;
    if (!isDenseStream && !directSeq) {
        while (slots > 0u && rowList[slots - 1u] < 0) --slots;
    }

    const uint chunk = (((slots + nSplit - 1u) / nSplit) + 15u) & ~15u;
    const uint sBegin = min(slots, z * chunk);
    const uint sEnd = min(slots, sBegin + chunk);
    if (sBegin >= sEnd) {
        if (tid < MLA_SPLIT_HG) {
            partML[((size_t)t * nSplit + z) * p.qHeads + h0 + tid] = float2(-1e30f, 0.0f);
        }
        return;
    }

    if (tid < MLA_SPLIT_HG) { mH[tid] = -1e30f; lH[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool usePolarKPe = is_function_constant_defined(QW_FC_MLA_POLAR_KPE) && QW_FC_MLA_POLAR_KPE;
    const uint ropeStride = usePolarKPe ? 64u : qw_mla_dsa_rope_dim(p);
    const uint rl = qw_mla_split_row(lane), cl = qw_mla_split_col(lane);
    const uint sHb = sg & 1u, sTb = (sg >> 1u) & 1u, kHalf = sg >> 2u;
    device const half* qBase = qAbs + ((size_t)t * p.qHeads + h0 + sHb * 8u) * MLA_SPLIT_RANK;
    device const half* qRopeBase = mlaQFull + (size_t)t * p.qFullStride + p.qRopeOffset
                                   + (size_t)(h0 + sHb * 8u) * ropeStride;

    simdgroup_float8x8 oacc0[8], oacc1[8];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < 8u; ++b) {
        oacc0[b] = simdgroup_float8x8(0.0f);
        oacc1[b] = simdgroup_float8x8(0.0f);
    }

    for (uint s0 = sBegin; s0 < sEnd; s0 += MLA_SPLIT_TK) {
        for (uint i = tid; i < MLA_SPLIT_TK * (MLA_SPLIT_RANK / 4u); i += 256u) {
            const uint r = i / (MLA_SPLIT_RANK / 4u);
            const uint c4 = (i - r * (MLA_SPLIT_RANK / 4u)) * 4u;
            const uint slot = s0 + r;
            half4 v = half4(0.0h);
            if (slot < sEnd) {
                const uint j = isDenseStream
                    ? (startTok + slot)
                    : (directSeq ? slot : min(uint(max(rowList[slot], 0)), seqLen - 1u));
                const uint pageSlot = j >> 8u, pageOff = j & 255u;
                if (c4 < halfRank) {
                    const uint pg = uint(kTable[pageSlot]);
                    v = qw_mla_load_kv_half4((device const uchar*)kPool, pg, pageOff, c4, p.kvMode);
                } else {
                    const uint pg = uint(vTable[pageSlot]);
                    v = qw_mla_load_kv_half4((device const uchar*)vPool, pg, pageOff, c4 - halfRank, p.kvMode);
                }
            }
            *(threadgroup half4*)(ks + r * MLA_SPLIT_KS + c4) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 sacc = simdgroup_float8x8(0.0f);
        for (uint d = kHalf * 32u; d < kHalf * 32u + 32u; ++d) {
            simdgroup_half8x8 qf, kf;
            simdgroup_load(qf, qBase + d * 8u, MLA_SPLIT_RANK);
            simdgroup_load(kf, ks + sTb * 8u * MLA_SPLIT_KS + d * 8u, MLA_SPLIT_KS, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(sacc, qf, kf, sacc);
        }
        if (usePolarKPe) {
            const uint r = tid >> 4u, c4 = (tid & 15u) << 2u;
            const uint slot = s0 + r;
            half4 rv = half4(0.0h);
            if (slot < sEnd) {
                const uint j = isDenseStream
                    ? (startTok + slot)
                    : (directSeq ? slot : min(uint(max(rowList[slot], 0)), seqLen - 1u));
                const uint kpIdx = (p.kPeRingMask != 0u) ? (j & p.kPeRingMask) : j;
                device const uchar* peBase = (device const uchar*)kPeCache;
                const char4 q4 = *(device const char4*)(peBase + (size_t)kpIdx * 64ul + c4);
                const half sc = *((device const half*)(peBase + qw_mla_dsa_kpe_polar_scale_off(p)) + kpIdx);
                rv = half4(q4) * sc;
            }
            *(threadgroup half4*)(kpsSp.kps + r * MLA_SPLIT_KPS + c4) = rv;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint d = kHalf; d < 8u; d += 2u) {
                simdgroup_half8x8 qf, kf;
                simdgroup_load(qf, qRopeBase + d * 8u, 64u);
                simdgroup_load(kf, kpsSp.kps + sTb * 8u * MLA_SPLIT_KPS + d * 8u, MLA_SPLIT_KPS, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sacc, qf, kf, sacc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (uint ropeOff = 0u; ropeOff < ropeStride; ropeOff += 64u) {
                const uint chunkCols = min(64u, ropeStride - ropeOff);
                const uint kpVecs = chunkCols >> 2u;
                for (uint i = tid; i < MLA_SPLIT_TK * kpVecs; i += 256u) {
                    const uint r = i / kpVecs;
                    const uint c4 = (i - r * kpVecs) * 4u;
                    const uint slot = s0 + r;
                    half4 rv = half4(0.0h);
                    if (slot < sEnd) {
                        const uint j = isDenseStream
                            ? (startTok + slot)
                            : (directSeq ? slot : min(uint(max(rowList[slot], 0)), seqLen - 1u));
                        const uint kpIdx = (p.kPeRingMask != 0u) ? (j & p.kPeRingMask) : j;
                        rv = *(device const half4*)(kPeCache + (size_t)kpIdx * ropeStride + ropeOff + c4);
                    }
                    *(threadgroup half4*)(kpsSp.kps + r * MLA_SPLIT_KPS + c4) = rv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint ropeTiles = chunkCols >> 3u;
                for (uint d = kHalf; d < ropeTiles; d += 2u) {
                    simdgroup_half8x8 qf, kf;
                    simdgroup_load(qf, qRopeBase + ropeOff + d * 8u, ropeStride);
                    simdgroup_load(kf, kpsSp.kps + sTb * 8u * MLA_SPLIT_KPS + d * 8u, MLA_SPLIT_KPS, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(sacc, qf, kf, sacc);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        {
            const auto e = sacc.thread_elements();
            const uint hr = sHb * 8u + rl;
            for (uint i = 0u; i < 2u; ++i) {
                const uint col = sTb * 8u + cl + i;
                kpsSp.s[(kHalf * MLA_SPLIT_HG + hr) * MLA_SPLIT_TK + col] = e[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half paH = half(0.0h), pbH = half(0.0h);
        uint hr = 0u, c0 = 0u;
        if (tid < 128u) {
            hr = tid >> 3u; c0 = (tid & 7u) * 2u;
            const float a = (s0 + c0 < sEnd)
                ? (kpsSp.s[hr * MLA_SPLIT_TK + c0] + kpsSp.s[(MLA_SPLIT_HG + hr) * MLA_SPLIT_TK + c0]) * scale2 : -1e30f;
            const float b = (s0 + c0 + 1u < sEnd)
                ? (kpsSp.s[hr * MLA_SPLIT_TK + c0 + 1u] + kpsSp.s[(MLA_SPLIT_HG + hr) * MLA_SPLIT_TK + c0 + 1u]) * scale2 : -1e30f;
            float mx = max(a, b);
            mx = max(mx, simd_shuffle_xor(mx, 1u));
            mx = max(mx, simd_shuffle_xor(mx, 2u));
            mx = max(mx, simd_shuffle_xor(mx, 4u));
            const float mOld = mH[hr];
            const float mNew = max(mOld, mx);
            const float pa = (mNew <= -1e29f || a <= -1e29f) ? 0.0f : fast::exp2(a - mNew);
            const float pb = (mNew <= -1e29f || b <= -1e29f) ? 0.0f : fast::exp2(b - mNew);
            paH = half(pa);
            pbH = half(pb);
            float sm = pa + pb;
            sm += simd_shuffle_xor(sm, 1u);
            sm += simd_shuffle_xor(sm, 2u);
            sm += simd_shuffle_xor(sm, 4u);
            const float corr = (mOld <= -1e29f) ? 0.0f : fast::exp2(mOld - mNew);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if ((tid & 7u) == 0u) {
                corrH[hr] = corr;
                mH[hr] = mNew;
                lH[hr] = lH[hr] * corr + sm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            kpsSp.p[hr * MLA_SPLIT_TK + c0] = paH;
            kpsSp.p[hr * MLA_SPLIT_TK + c0 + 1u] = pbH;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const float c0 = corrH[rl], c1 = corrH[8u + rl];
            simdgroup_half8x8 pf00, pf01, pf10, pf11;
            simdgroup_load(pf00, kpsSp.p, MLA_SPLIT_TK);
            simdgroup_load(pf01, kpsSp.p + 8u, MLA_SPLIT_TK);
            simdgroup_load(pf10, kpsSp.p + 8u * MLA_SPLIT_TK, MLA_SPLIT_TK);
            simdgroup_load(pf11, kpsSp.p + 8u * MLA_SPLIT_TK + 8u, MLA_SPLIT_TK);
            qw_mla_split_pv_row8(oacc0, pf00, pf01, ks, MLA_SPLIT_KS, sg, c0);
            qw_mla_split_pv_row8(oacc1, pf10, pf11, ks, MLA_SPLIT_KS, sg, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const size_t mlBase = ((size_t)t * nSplit + z) * p.qHeads;
    if (tid < MLA_SPLIT_HG) partML[mlBase + h0 + tid] = float2(mH[tid], lH[tid]);
    {
        const float l0 = lH[rl];
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        device half* dst0 = partO + (mlBase + h0 + rl) * MLA_SPLIT_RANK;
        qw_mla_split_store_row8(oacc0, dst0, sg, cl, inv0);
        const float l1 = lH[8u + rl];
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        device half* dst1 = partO + (mlBase + h0 + 8u + rl) * MLA_SPLIT_RANK;
        qw_mla_split_store_row8(oacc1, dst1, sg, cl, inv1);
    }
}
