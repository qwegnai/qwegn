// qw_dspark_attn_sg.metal — M1-M4 Metal 3.2 simdgroup_half8x8 bidirectional SWA-128 block HCA attention + Split-KV combine.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

struct DSparkBlockAttnSGParams {
    uint B;
    uint qHeads;
    uint headDim;
    uint qUpStride;
    uint pos0;
    uint ringSize;
    uint slidingWindow;
    uint hasSink;
    uint swaMaskMode;
    uint nSplits;
};

#define DSPARK_SG_BK 8u
#define DSPARK_SG_KS 520u

static inline uint qw_dspark_sg_row(uint l) {
    return ((l >> 4) & 1u) * 4u + ((l >> 2) & 1u) * 2u + ((l >> 1) & 1u);
}

static inline uint qw_dspark_sg_col(uint l) {
    return ((l >> 3) & 1u) * 4u + (l & 1u) * 2u;
}

// Grid: ((qHeads + 15) / 16, B, nSplits), Threadgroup: (256, 1, 1). TG SRAM = 10,368 B.
kernel void qwg_dspark_block_hca_attn_sg(
    device const half*                qUpGate  [[buffer(0)]],
    device const half*                swaKV    [[buffer(1)]],
    device const half*                blkKV    [[buffer(2)]],
    device const float*               attnSink [[buffer(3)]],
    device half*                      attOut   [[buffer(4)]],
    device half*                      splitO   [[buffer(5)]],
    device float2*                    splitML  [[buffer(6)]],
    constant DSparkBlockAttnSGParams& p        [[buffer(7)]],
    uint3 tg   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint h0 = tg.x * 16u;
    const uint t = tg.y;
    const uint sp = tg.z;
    const uint nSp = max(1u, p.nSplits);
    if (t >= p.B || h0 >= p.qHeads || sp >= nSp || p.headDim != 512u) return;

    threadgroup half  sK[DSPARK_SG_BK * DSPARK_SG_KS];
    threadgroup float sPart[2][4][8][8];

    const uint qHalf = sg >> 2u;
    const uint sgK = sg & 3u;
    const uint rl = qw_dspark_sg_row(lane);
    const uint cl = qw_dspark_sg_col(lane);
    const uint hRow = h0 + qHalf * 8u + rl;
    const bool rowLive = (hRow < p.qHeads);
    const float scale = rsqrt(512.0f);

    simdgroup_half8x8 qTile[16];
    for (uint halfIdx = 0u; halfIdx < 2u; ++halfIdx) {
        const uint qBase = h0 + halfIdx * 8u;
        for (uint i = tid; i < 8u * 128u; i += 256u) {
            const uint r = i >> 7u;
            const uint c4 = (i & 127u) << 2u;
            const uint h = qBase + r;
            half4 v = half4(0.0h);
            if (h < p.qHeads) {
                device const half4* qp = (device const half4*)(qUpGate + (size_t)t * p.qUpStride + (size_t)h * 512u + c4);
                v = half4(float4(*qp) * scale);
            }
            *(threadgroup half4*)(sK + r * DSPARK_SG_KS + c4) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (qHalf == halfIdx) {
            #pragma unroll
            for (uint c = 0u; c < 16u; ++c) {
                simdgroup_load(qTile[c], sK + sgK * 128u + c * 8u, DSPARK_SG_KS);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 oTile[16];
    #pragma unroll
    for (uint c = 0u; c < 16u; ++c) oTile[c] = simdgroup_float8x8(0.0f);

    float mH = -1e30f, lH = 0.0f;
    if (sp == 0u && rowLive && p.hasSink != 0u) {
        const float sk = attnSink[hRow];
        if (sk > -1e29f) { mH = sk; lH = 1.0f; }
    }

    const uint absQ = p.pos0 + t;
    const uint ctxRef = (p.swaMaskMode != 0u) ? p.pos0 : (absQ + 1u);
    const uint startK = (ctxRef > p.slidingWindow) ? (ctxRef - p.slidingWindow) : 0u;
    const uint nCtx = (p.pos0 > startK) ? (p.pos0 - startK) : 0u;
    const uint totalSlots = nCtx + p.B;
    const uint ringSz = max(1u, p.ringSize);
    const uint perSp = (totalSlots + nSp - 1u) / nSp;
    const uint spStart = min(totalSlots, sp * perSp);
    const uint spEnd = min(totalSlots, spStart + perSp);

    for (uint s0 = spStart; s0 < spEnd; s0 += DSPARK_SG_BK) {
        for (uint i = tid; i < DSPARK_SG_BK * 128u; i += 256u) {
            const uint r = i >> 7u;
            const uint c4 = (i & 127u) << 2u;
            const uint slot = s0 + r;
            half4 v = half4(0.0h);
            if (slot < spEnd) {
                if (slot < nCtx) {
                    const uint ringIdx = (startK + slot) % ringSz;
                    v = *(device const half4*)(swaKV + (size_t)ringIdx * 512u + c4);
                } else {
                    const uint bIdx = slot - nCtx;
                    v = *(device const half4*)(blkKV + (size_t)bIdx * 512u + c4);
                }
            }
            *(threadgroup half4*)(sK + r * DSPARK_SG_KS + c4) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 sAcc = simdgroup_float8x8(0.0f);
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) {
            simdgroup_half8x8 kTile;
            simdgroup_load(kTile, sK + sgK * 128u + c * 8u, DSPARK_SG_KS, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(sAcc, qTile[c], kTile, sAcc);
        }
        simdgroup_store(sAcc, &sPart[qHalf][sgK][0][0], 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint tileRows = min(DSPARK_SG_BK, spEnd - s0);
        float sc0 = -1e30f, sc1 = -1e30f;
        if (rowLive) {
            if (cl < tileRows) {
                sc0 = sPart[qHalf][0][rl][cl] + sPart[qHalf][1][rl][cl]
                    + sPart[qHalf][2][rl][cl] + sPart[qHalf][3][rl][cl];
            }
            if (cl + 1u < tileRows) {
                sc1 = sPart[qHalf][0][rl][cl + 1u] + sPart[qHalf][1][rl][cl + 1u]
                    + sPart[qHalf][2][rl][cl + 1u] + sPart[qHalf][3][rl][cl + 1u];
            }
        }
        float mNew = max(mH, max(sc0, sc1));
        mNew = max(mNew, simd_shuffle_xor(mNew, ushort(1)));
        mNew = max(mNew, simd_shuffle_xor(mNew, ushort(8)));
        const float corr = (lH > 0.0f && mH > -1e29f) ? exp(mH - mNew) : 0.0f;
        const float w0 = (rowLive && cl < tileRows) ? exp(sc0 - mNew) : 0.0f;
        const float w1 = (rowLive && cl + 1u < tileRows) ? exp(sc1 - mNew) : 0.0f;
        float pSum = w0 + w1;
        pSum += simd_shuffle_xor(pSum, ushort(1));
        pSum += simd_shuffle_xor(pSum, ushort(8));
        lH = lH * corr + pSum;
        mH = mNew;

        simdgroup_half8x8 pTile(0.0h);
        auto pe = pTile.thread_elements();
        pe[0] = half(w0); pe[1] = half(w1);
        pTile.thread_elements() = pe;

        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) {
            auto oe = oTile[c].thread_elements();
            oe[0] *= corr; oe[1] *= corr;
            oTile[c].thread_elements() = oe;
            simdgroup_half8x8 vTile;
            simdgroup_load(vTile, sK + sgK * 128u + c * 8u, DSPARK_SG_KS);
            simdgroup_multiply_accumulate(oTile[c], pTile, vTile, oTile[c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (rowLive) {
        const float invL = (lH > 0.0f) ? (1.0f / lH) : 0.0f;
        device half* dstRow = (nSp == 1u)
            ? (attOut + ((size_t)t * p.qHeads + hRow) * 512u)
            : (splitO + (((size_t)t * p.qHeads + hRow) * nSp + sp) * 512u);
        #pragma unroll
        for (uint c = 0u; c < 16u; ++c) {
            auto oe = oTile[c].thread_elements();
            *(device half2*)(dstRow + sgK * 128u + c * 8u + cl) = half2(half(oe[0] * invL), half(oe[1] * invL));
        }
        if (nSp > 1u && sgK == 0u && cl == 0u) {
            splitML[((size_t)t * p.qHeads + hRow) * nSp + sp] = float2(mH, lH);
        }
    }
}

// Merges Split-KV outputs from qwg_dspark_block_hca_attn_sg when nSplits > 1.
// Grid: (qHeads, B, 1), Threadgroup: (128, 1, 1).
kernel void qwg_dspark_block_hca_combine(
    device const half*   splitO  [[buffer(0)]],
    device const float2* splitML [[buffer(1)]],
    device half*         attOut  [[buffer(2)]],
    constant uint&       qHeads  [[buffer(3)]],
    constant uint&       nSplits [[buffer(4)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    const uint h = tg.x, t = tg.y;
    if (h >= qHeads || tid >= 128u) return;
    const size_t mlBase = ((size_t)t * qHeads + h) * nSplits;
    float gMax = -1e30f;
    for (uint s = 0u; s < nSplits; ++s) {
        const float2 ml = splitML[mlBase + s];
        if (ml.y > 0.0f) gMax = max(gMax, ml.x);
    }
    float gL = 0.0f;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < nSplits; ++s) {
        const float2 ml = splitML[mlBase + s];
        if (ml.y > 0.0f) {
            const float w = ml.y * exp(ml.x - gMax);
            gL += w;
            device const half4* src = (device const half4*)(splitO + (mlBase + s) * 512u + tid * 4u);
            acc += float4(*src) * w;
        }
    }
    const float invGL = (gL > 0.0f) ? (1.0f / gL) : 0.0f;
    *(device half4*)(attOut + ((size_t)t * qHeads + h) * 512u + tid * 4u) = half4(acc * invGL);
}
