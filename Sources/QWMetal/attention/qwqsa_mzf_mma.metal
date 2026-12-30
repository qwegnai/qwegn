// qwqsa_mzf_mma.metal — Metal 3.2 simdgroup_half8x8 Polar-LM4 QSA Stage-1 block scorer
// for Apple7-Apple9 (M1-M4) opt-in MZF-QSA (`--mzf-mode polar_nax`).

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "include/qw_geometry_constants.metalh"
#include "include/qw_mzf_polar.metalh"
using namespace metal;

struct QSAMZFScoreMMAParams {
    uint T;
    uint topK;
    uint pos0;
    uint scoreStride;
    uint polarRmsByteOff;
};

// Metal 3.2 simdgroup_half8x8 Polar-LM4 QSA scorer (BM=16 x BN=32, 13,056 B TG SRAM, 4 TGs/core).
// Grid: (ceil(maxBlocks / 32), ceil(T / 16), 1), Threadgroup: (256, 1, 1).
kernel void qwg_qsa_mzf_scores_mma_lm4(
    device const float*           idxQ   [[buffer(0)]],
    device const uchar*           pooled [[buffer(1)]],
    device uint*                  scores [[buffer(2)]],
    constant QSAMZFScoreMMAParams& p     [[buffer(3)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  sgi [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 16u, BN = 32u, DI_CHUNK = 128u, LDK = 136u, D4 = 32u;
    constexpr uint Q_PASS = 2u, C_PASS = 2u;
    const uint NI = QW_INDEX_HEADS, DI = QW_INDEX_HEAD_DIM;
    if (DI != 128u && DI != 256u) return;
    const uint tBase = tg.y * BM;
    if (tBase >= p.T) return;
    const uint tMax = min(tBase + BM - 1u, p.T - 1u);
    const uint nMax = (tMax + p.pos0 + 1u) >> 2u;
    if (nMax <= p.topK) return;
    const uint bBase = tg.x * BN;
    if (bBase >= nMax) return;

    alignas(16) threadgroup half  shK[4352];
    alignas(16) threadgroup float shQScore[1088];
    threadgroup half* shQ = (threadgroup half*)shQScore;
    threadgroup float* shScore = shQScore;

    const uint poolNibBytes = DI >> 1u;
    device const half* rmsBase = (device const half*)(pooled + (size_t)p.polarRmsByteOff);
    auto unpackShK = [&](uint halfChunk) {
        const size_t chunkOff = (size_t)halfChunk * 64ul;
        for (uint i = tid; i < BN * D4; i += 256u) {
            const uint blk = i >> 5u;
            const uint d4  = i & 31u;
            const uint gb  = bBase + blk;
            half4 kv = half4(0.0h);
            if (gb < nMax) {
                const half rms = rmsBase[gb];
                const ushort u = ((device const ushort*)(pooled + (size_t)gb * poolNibBytes + chunkOff))[d4];
                kv = half4(kGaussianLM4[(u >>  0u) & 0xFu],
                           kGaussianLM4[(u >>  4u) & 0xFu],
                           kGaussianLM4[(u >>  8u) & 0xFu],
                           kGaussianLM4[(u >> 12u) & 0xFu]) * rms;
            }
            *((threadgroup half4*)(shK + blk * LDK) + d4) = kv;
        }
    };
    if (DI == 128u) {
        unpackShK(0u);
    }

    float myScore[C_PASS] = {0.0f, 0.0f};
    const uint rOff = (sgi >> 2u) * 8u;
    const uint nOff = (sgi & 3u) * 8u;
    const uint nHalfChunks = DI >> 7u;
    for (uint h = 0u; h < NI; ++h) {
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint halfChunk = 0u; halfChunk < nHalfChunks; ++halfChunk) {
            if (DI == 256u) {
                unpackShK(halfChunk);
            }
            float4 qf[Q_PASS];
            const size_t qChunkOff = (size_t)halfChunk * 128ul;
            for (uint u = 0u; u < Q_PASS; ++u) {
                const uint idx = tid + u * 256u;
                const uint qr  = idx >> 5u;
                const uint qd4 = idx & 31u;
                const uint gtQ = tBase + qr;
                qf[u] = (gtQ < p.T)
                    ? *((device const float4*)(idxQ + (size_t(gtQ) * NI + h) * DI + qChunkOff) + qd4)
                    : float4(0.0f);
                *((threadgroup half4*)(shQ + qr * LDK) + qd4) = half4(qf[u]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k0 = 0u; k0 < DI_CHUNK; k0 += 8u) {
                simdgroup_half8x8 a0, b;
                simdgroup_load(a0, shQ + rOff * LDK + k0, LDK, ulong2(0, 0), false);
                simdgroup_load(b, shK + nOff * LDK + k0, LDK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a0, b, acc0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint u = 0u; u < Q_PASS; ++u) {
                const uint idx = tid + u * 256u;
                *((threadgroup half4*)(shQ + (idx >> 5u) * LDK) + (idx & 31u)) = half4(qf[u] - float4(half4(qf[u])));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k0 = 0u; k0 < DI_CHUNK; k0 += 8u) {
                simdgroup_half8x8 a0, b;
                simdgroup_load(a0, shQ + rOff * LDK + k0, LDK, ulong2(0, 0), false);
                simdgroup_load(b, shK + nOff * LDK + k0, LDK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, a0, b, acc0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc0, shScore + rOff * BN + nOff, BN, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint u = 0u; u < C_PASS; ++u) {
            myScore[u] += max(shScore[tid + u * 256u], 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float invSqrtD = rsqrt(float(DI));
    for (uint u = 0u; u < C_PASS; ++u) {
        const uint idx = tid + u * 256u;
        const uint r   = idx / BN;
        const uint c   = idx % BN;
        const uint gt  = tBase + r;
        const uint gb  = bBase + c;
        if (gt < p.T) {
            const uint n = (gt + p.pos0 + 1u) >> 2u;
            if (n > p.topK && gb < n) {
                scores[size_t(gt) * p.scoreStride + gb] = as_type<uint>((myScore[u] * invSqrtD) + 0.0f);
            }
        }
    }
}
