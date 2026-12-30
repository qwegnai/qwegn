// qwqsa_mzf_fmsa2_mq.metal — Register-pinned multi-query Page-256 GQA-FMSA-2 blend (M1-M6 universal).
// Pins Q once in half4 registers across 2 rows x 8 GQA heads = 16 queries per TG (4 queries/SG),
// sharing every multipole page load 4x vs multiHead4 (16x vs single-head) with zero Q reloads,
// zero grid.z duplication, 0 B spill across M1-M6, and 8.2 KiB TG SRAM (6 TGs/core).

#include <metal_stdlib>
#include <metal_simdgroup>
#include "include/qw_fastmath_safe.metalh"
#include "include/qw_weight_basis.metalh"
using namespace metal;

struct QSAMZFFMSABlendMQParams {
    uint T;
    uint pos0;
    uint nh;
    uint nkv;
    uint splits;
    uint blockTopK;
    uint listStride;
    uint hasOut16;
};

static constant uint QW_QSA_MZF_MQ_HEAD_MP_BYTES = 1568u;

METAL_FUNC void qw_qsa_mq_accum_one(
    float4 km0, float4 km1, float4 vm0, float4 vm1, float4 dv0, float4 dv1,
    float sigmaK2, float nFar, half4 qh0, half4 qh1, float qNorm2,
    thread float& mSg, thread float& lSg, thread float4& a0, thread float4& a1
) {
    constexpr float alpha = 0.0625f;
    constexpr float alpha2Half = 0.5f * 0.0625f * 0.0625f;
    constexpr float log2e = 1.4426950408889634f;
    const float4 q0 = float4(qh0), q1 = float4(qh1);
    const float frac = nFar * (1.0f / 256.0f);
    const float qDotK = simd_sum(dot(q0, km0) + dot(q1, km1));
    const float rawCum = frac * alpha2Half * sigmaK2 * qNorm2;
    const float cumVar = min(4.0f, rawCum);
    const float clampSc = (rawCum > 4.0f) ? (4.0f / rawCum) : 1.0f;
    const float log2Z = fast::log2(nFar) + log2e * (alpha * qDotK + cumVar);
    const float newM = max(mSg, log2Z);
    const float prevScale = (lSg > 0.0f) ? fast::exp2(mSg - newM) : 0.0f;
    const float wFar = fast::exp2(log2Z - newM);
    mSg = newM;
    lSg = lSg * prevScale + wFar;
    const float dipScale = frac * alpha * clampSc;
    a0 = fma(float4(wFar), fma(float4(dipScale), dv0 * q0, vm0), a0 * prevScale);
    a1 = fma(float4(wFar), fma(float4(dipScale), dv1 * q1, vm1), a1 * prevScale);
}

METAL_FUNC void qw_qsa_mq_store_one(
    device const float* partO, device const float2* partML, device const float* gate,
    device float* out, device half* out16, uint hasOut16,
    size_t qhIdx, uint splits, uint d, ushort lane, float mSg, float lSg, float4 a0, float4 a1
) {
    constexpr uint D = 256u;
    const size_t mlBase = qhIdx * splits;
    float mMax = (lSg > 0.0f) ? mSg : -1e30f;
    for (uint z = 0u; z < splits; ++z) {
        const float2 nml = partML[mlBase + z];
        if (nml.y > 0.0f) mMax = max(mMax, nml.x);
    }
    float lSum = 0.0f;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    for (uint z = 0u; z < splits; ++z) {
        const float2 nml = partML[mlBase + z];
        if (nml.y > 0.0f) {
            const float aNear = fast::exp2(nml.x - mMax);
            lSum += nml.y * aNear;
            const size_t pBase = (mlBase + z) * D + d;
            acc0 = fma(float4(aNear), *(device const float4*)(partO + pBase), acc0);
            acc1 = fma(float4(aNear), *(device const float4*)(partO + pBase + 4u), acc1);
        }
    }
    if (lSg > 0.0f) {
        const float aFar = fast::exp2(mSg - mMax);
        lSum += lSg * aFar;
        acc0 = fma(float4(aFar), a0, acc0);
        acc1 = fma(float4(aFar), a1, acc1);
    }
    const float invL = (lSum > 0.0f) ? (1.0f / lSum) : 0.0f;
    const size_t outIdx = qhIdx * D + d;
    const float4 g0 = *(device const float4*)(gate + outIdx);
    const float4 g1 = *(device const float4*)(gate + outIdx + 4u);
    const float4 v0 = (acc0 * invL) / (1.0f + exp(-g0));
    const float4 v1 = (acc1 * invL) / (1.0f + exp(-g1));
    float w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    qwg_fwht32_vec8_f32(w, lane);
    if ((hasOut16 & 1u) != 0u) {
        *(device half4*)(out16 + outIdx)      = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
        *(device half4*)(out16 + outIdx + 4u) = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));
    } else {
        *(device float4*)(out + outIdx)      = float4(w[0], w[1], w[2], w[3]);
        *(device float4*)(out + outIdx + 4u) = float4(w[4], w[5], w[6], w[7]);
    }
}

// Grid: ((nh + 7) / 8, (T + 1) / 2, 1), TG: (128, 1, 1).
// Requires gqa = nh / nkv to be a multiple of 8 so all 8 heads in tg.x share KV head g.
kernel void qwg_qsa_mzf_fmsa2_blend_mq(
    device const float*               q       [[buffer(0)]],
    device const int*                 list    [[buffer(1)]],
    device const uchar*               mpBuf   [[buffer(2)]],
    device const float*               partO   [[buffer(3)]],
    device const float2*              partML  [[buffer(4)]],
    device const float*               gate    [[buffer(5)]],
    device float*                     out     [[buffer(6)]],
    device half*                      out16   [[buffer(7)]],
    constant QSAMZFFMSABlendMQParams& p       [[buffer(8)]],
    uint2  tg   [[threadgroup_position_in_grid]],
    uint   tid  [[thread_index_in_threadgroup]],
    uint   sg   [[simdgroup_index_in_threadgroup]],
    uint   lane [[thread_index_in_simdgroup]]
) {
    constexpr uint D = 256u;
    constexpr uint PAGE_TILE = 2048u;
    const uint hBase = tg.x * 8u;
    const uint tBase = tg.y * 2u;
    if (hBase >= p.nh || tBase >= p.T || p.splits == 0u) return;
    const uint validRows = min(2u, p.T - tBase);
    const uint h0 = hBase + sg * 2u, h1 = h0 + 1u;
    const bool vH0 = (h0 < p.nh), vH1 = (h1 < p.nh);
    const uint g = hBase / max(1u, p.nh / max(1u, p.nkv));

    const uint block32 = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fcol = (((lane >> 2u) & 2u) | (lane & 1u)) * 8u;
    const uint d = block32 * 32u + fcol;

    // 2 * 2048 * 2 B = 8,192 B + 64 B = 8,256 B TG SRAM (<= 11,468 B -> 6 TGs/core).
    alignas(16) threadgroup ushort shPageSel[2u * PAGE_TILE];
    threadgroup float              shQNorm2[16u];

    const uint seq0 = p.pos0 + tBase + 1u;
    const uint seq1 = (validRows > 1u) ? (p.pos0 + tBase + 2u) : 0u;
    const uint fp0 = ((seq0 >> 2u) > p.blockTopK) ? (seq0 >> 8u) : 0u;
    const uint fp1 = ((seq1 >> 2u) > p.blockTopK) ? (seq1 >> 8u) : 0u;
    const uint maxFullPages = max(fp0, fp1);

    half4 q00 = half4(0.0h), q01 = half4(0.0h), q10 = half4(0.0h), q11 = half4(0.0h);
    half4 q20 = half4(0.0h), q21 = half4(0.0h), q30 = half4(0.0h), q31 = half4(0.0h);
    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float m2 = -1e30f, l2 = 0.0f, m3 = -1e30f, l3 = 0.0f;
    float4 a00 = float4(0.0f), a01 = float4(0.0f), a10 = float4(0.0f), a11 = float4(0.0f);
    float4 a20 = float4(0.0f), a21 = float4(0.0f), a30 = float4(0.0f), a31 = float4(0.0f);

    if (maxFullPages > 0u) {
        if (vH0) {
            device const float* qp = q + size_t(tBase * p.nh + h0) * D + d;
            const float4 f0 = *(device const float4*)(qp), f1 = *(device const float4*)(qp + 4u);
            q00 = half4(f0); q01 = half4(f1);
            const float qn = simd_sum(dot(f0, f0) + dot(f1, f1));
            if (lane == 0u) shQNorm2[sg * 2u] = qn;
        }
        if (vH1) {
            device const float* qp = q + size_t(tBase * p.nh + h1) * D + d;
            const float4 f0 = *(device const float4*)(qp), f1 = *(device const float4*)(qp + 4u);
            q10 = half4(f0); q11 = half4(f1);
            const float qn = simd_sum(dot(f0, f0) + dot(f1, f1));
            if (lane == 0u) shQNorm2[sg * 2u + 1u] = qn;
        }
        if (validRows > 1u) {
            if (vH0) {
                device const float* qp = q + size_t((tBase + 1u) * p.nh + h0) * D + d;
                const float4 f0 = *(device const float4*)(qp), f1 = *(device const float4*)(qp + 4u);
                q20 = half4(f0); q21 = half4(f1);
                const float qn = simd_sum(dot(f0, f0) + dot(f1, f1));
                if (lane == 0u) shQNorm2[8u + sg * 2u] = qn;
            }
            if (vH1) {
                device const float* qp = q + size_t((tBase + 1u) * p.nh + h1) * D + d;
                const float4 f0 = *(device const float4*)(qp), f1 = *(device const float4*)(qp + 4u);
                q30 = half4(f0); q31 = half4(f1);
                const float qn = simd_sum(dot(f0, f0) + dot(f1, f1));
                if (lane == 0u) shQNorm2[8u + sg * 2u + 1u] = qn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint page0 = 0u; page0 < maxFullPages; page0 += PAGE_TILE) {
            const uint tilePages = min(PAGE_TILE, maxFullPages - page0);
            const uint tileStride = (tilePages + 1u) & ~1u;
            const uint totalSel = validRows * tileStride;
            for (uint i = tid; i < totalSel; i += 128u) shPageSel[i] = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint totalScan = validRows * p.blockTopK;
            for (uint idx = tid; idx < totalScan; idx += 128u) {
                const uint r = idx / p.blockTopK;
                const uint i = idx % p.blockTopK;
                const uint cBlk = (p.pos0 + tBase + r + 1u) >> 2u;
                if (i < cBlk) {
                    const int blk = list[size_t(tBase + r) * p.listStride + i];
                    if (blk >= 0) {
                        const uint pg = uint(blk) >> 6u;
                        if (pg >= page0 && pg < page0 + tilePages) {
                            const uint rel = pg - page0;
                            const uint baseOff = r * tileStride + (rel & ~1u);
                            atomic_fetch_add_explicit((threadgroup atomic_uint*)&shPageSel[baseOff],
                                                      ((rel & 1u) != 0u) ? 0x00010000u : 1u, memory_order_relaxed);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint rel = 0u; rel < tilePages; ++rel) {
                const uint pg = page0 + rel;
                const uint mb0 = (pg < fp0) ? uint(shPageSel[rel]) : 64u;
                const uint mb1 = (pg < fp1) ? uint(shPageSel[tileStride + rel]) : 64u;
                if (mb0 >= 64u && mb1 >= 64u) continue;

                device const uchar* rec = mpBuf + (size_t(pg) * p.nkv + g) * QW_QSA_MZF_MQ_HEAD_MP_BYTES;
                const float4 km0 = float4(*(device const half4*)((device const half*)rec + d));
                const float4 km1 = float4(*(device const half4*)((device const half*)rec + d + 4u));
                const float4 vm0 = float4(*(device const half4*)((device const half*)(rec + 512ul) + d));
                const float4 vm1 = float4(*(device const half4*)((device const half*)(rec + 512ul) + d + 4u));
                const float4 dv0 = float4(*(device const half4*)((device const half*)(rec + 1024ul) + d));
                const float4 dv1 = float4(*(device const half4*)((device const half*)(rec + 1024ul) + d + 4u));
                const float sigmaK2 = (*(device const float4*)(rec + 1536ul)).x;

                if (mb0 < 64u) {
                    const float nFar = float(256u - (mb0 << 2u));
                    if (vH0) qw_qsa_mq_accum_one(km0, km1, vm0, vm1, dv0, dv1, sigmaK2, nFar,
                                                 q00, q01, shQNorm2[sg * 2u], m0, l0, a00, a01);
                    if (vH1) qw_qsa_mq_accum_one(km0, km1, vm0, vm1, dv0, dv1, sigmaK2, nFar,
                                                 q10, q11, shQNorm2[sg * 2u + 1u], m1, l1, a10, a11);
                }
                if (mb1 < 64u) {
                    const float nFar = float(256u - (mb1 << 2u));
                    if (vH0) qw_qsa_mq_accum_one(km0, km1, vm0, vm1, dv0, dv1, sigmaK2, nFar,
                                                 q20, q21, shQNorm2[8u + sg * 2u], m2, l2, a20, a21);
                    if (vH1) qw_qsa_mq_accum_one(km0, km1, vm0, vm1, dv0, dv1, sigmaK2, nFar,
                                                 q30, q31, shQNorm2[8u + sg * 2u + 1u], m3, l3, a30, a31);
                }
            }
            if (page0 + PAGE_TILE < maxFullPages) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (vH0) qw_qsa_mq_store_one(partO, partML, gate, out, out16, p.hasOut16, size_t(tBase * p.nh + h0), p.splits, d, ushort(lane), m0, l0, a00, a01);
    if (vH1) qw_qsa_mq_store_one(partO, partML, gate, out, out16, p.hasOut16, size_t(tBase * p.nh + h1), p.splits, d, ushort(lane), m1, l1, a10, a11);
    if (validRows > 1u) {
        if (vH0) qw_qsa_mq_store_one(partO, partML, gate, out, out16, p.hasOut16, size_t((tBase + 1u) * p.nh + h0), p.splits, d, ushort(lane), m2, l2, a20, a21);
        if (vH1) qw_qsa_mq_store_one(partO, partML, gate, out, out16, p.hasOut16, size_t((tBase + 1u) * p.nh + h1), p.splits, d, ushort(lane), m3, l3, a30, a31);
    }
}
