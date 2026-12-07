// qwhead_topk_lse.metal — 2-PSO overflow-free GPU logsumexp + partition-radix top-K (K <= 256).
// Reads [rows, vocab] once in Stage 1; reduces exact FP32 logZ + lowest-ID tie-break top-K in Stage 2.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "include/qw_radix16_select.metalh"
using namespace metal;

struct QWHeadTopKLSEParams { uint rows, vocab, logitsStride, topK, partitions; };

METAL_FUNC uint qw_head_lse_sortable(float x) {
    uint u = as_type<uint>(x);
    if (u == 0x80000000u) u = 0u;
    if ((u & 0x7FFFFFFFu) >= 0x7F800000u) return 0u;
    return ((u & 0x80000000u) != 0u) ? ~u : (u ^ 0x80000000u);
}

METAL_FUNC float qw_head_lse_unsortable(uint s) {
    return as_type<float>(((s & 0x80000000u) != 0u) ? (s ^ 0x80000000u) : ~s);
}

METAL_FUNC void qw_head_lse_reduce_max_bad(
    float tMax, uint tHas, uint tBad, uint sg, uint lane,
    threadgroup float* sgRed, threadgroup uint* scanSum, thread float& outMax, thread uint& outBad) {
    const float sgM = simd_max((tHas != 0u) ? tMax : -3.402823466e38f);
    const uint sgB = simd_or(tBad);
    if (lane == 0u) { sgRed[sg] = sgM; scanSum[sg] = sgB; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = sgRed[0];
    uint b = scanSum[0];
    #pragma unroll
    for (uint q = 1u; q < 8u; ++q) { m = max(m, sgRed[q]); b |= scanSum[q]; }
    outMax = m;
    outBad = b;
}

METAL_FUNC float qw_head_lse_reduce_sum(float tSum, uint sg, uint lane, threadgroup float* sgRed) {
    const float sgS = simd_sum(tSum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) sgRed[sg] = sgS;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return ((sgRed[0] + sgRed[1]) + (sgRed[2] + sgRed[3]))
         + ((sgRed[4] + sgRed[5]) + (sgRed[6] + sgRed[7]));
}

// Stage 1: grid=(P, rows, 1), 256 thr, 1 coalesced read of [rows, vocab], exact (max, sumExp, finite) + local top-K.
kernel void qwg_head_lse_part_topk(
    device const float* logits [[buffer(0)]], device float* partMax [[buffer(1)]],
    device float* partSumExp [[buffer(2)]], device uint* partFinite [[buffer(3)]],
    device uint* partKeys [[buffer(4)]], device uint* partIds [[buffer(5)]],
    constant QWHeadTopKLSEParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint hist[256], scanSum[8], rankCnt[128], rankBase[128];
    threadgroup float sgRed[8];
    threadgroup uint sgTotal, chosenBin, greaterAccum;
    const uint part = tg.x, row = tg.y;
    if (row >= p.rows || part >= p.partitions) return;
    const uint vStart = uint((uint64_t(part) * p.vocab) / p.partitions);
    const uint vEnd = uint((uint64_t(part + 1u) * p.vocab) / p.partitions), m = vEnd - vStart;
    if (m == 0u || m > 4096u) return;
    const uint sg = tid >> 5u, lane = tid & 31u, mChunks = (m + 255u) >> 8u, kPart = min(p.topK, m);
    device const float* rowLogits = logits + (size_t)row * p.logitsStride;
    uint myS[16];
    float tMax = -3.402823466e38f;
    uint tHas = 0u, tBad = 0u;
    #pragma unroll
    for (uint s = 0u; s < 16u; ++s) {
        if (s >= mChunks) break;
        const uint b = (s << 8u) + tid;
        if (b < m) {
            const float v = rowLogits[vStart + b];
            if ((as_type<uint>(v) & 0x7F800000u) != 0x7F800000u) {
                tMax = (tHas != 0u) ? max(tMax, v) : v;
                tHas = 1u;
                myS[s] = qw_head_lse_sortable(v);
            } else { tBad = 1u; myS[s] = 0u; }
        } else { myS[s] = 0u; }
    }

    float pMax; uint pBad;
    qw_head_lse_reduce_max_bad(tMax, tHas, tBad, sg, lane, sgRed, scanSum, pMax, pBad);
    float tSum = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 16u; ++s) {
        if (s >= mChunks) break;
        if (((s << 8u) + tid) < m && myS[s] != 0u) {
            const float d = qw_head_lse_unsortable(myS[s]) - pMax;
            tSum += (d < -104.0f) ? 0.0f : precise::exp(d);
        }
    }
    const float totSum = qw_head_lse_reduce_sum(tSum, sg, lane, sgRed);
    if (tid == 0u) {
        const size_t slot = (size_t)row * p.partitions + part;
        partMax[slot] = pMax; partSumExp[slot] = totSum; partFinite[slot] = (pBad == 0u) ? 1u : 0u;
        greaterAccum = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const size_t partBase = ((size_t)row * p.partitions + part) * p.topK;
    if (m <= kPart) {
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) {
            if (s >= mChunks) break;
            const uint b = (s << 8u) + tid;
            if (b < m) { partKeys[partBase + b] = myS[s]; partIds[partBase + b] = vStart + b; }
        }
        for (uint r = m + tid; r < p.topK; r += 256u) { partKeys[partBase + r] = 0u; partIds[partBase + r] = 0xFFFFFFFFu; }
        return;
    }
    const uint selMask = qwg_qsa_radix16_select<true>(
        myS, m, mChunks, kPart, tid, sg, lane, hist, scanSum, rankCnt, rankBase, greaterAccum, chosenBin, sgTotal);
    #pragma unroll
    for (uint s = 0u; s < 16u; ++s) {
        if (s >= mChunks) break;
        const uint f = (selMask >> s) & 1u;
        const uint r = rankBase[s * 8u + sg] + simd_prefix_exclusive_sum(f);
        if (f != 0u) { partKeys[partBase + r] = myS[s]; partIds[partBase + r] = vStart + (s << 8u) + tid; }
    }
}

// Stage 2: grid=(1, rows, 1), 256 thr, exact logZ + nonFiniteCount + radix merge + bitonic sort (K <= 256).
kernel void qwg_head_lse_merge_topk(
    device const float* partMax [[buffer(0)]], device const float* partSumExp [[buffer(1)]],
    device const uint* partFinite [[buffer(2)]], device const uint* partKeys [[buffer(3)]],
    device const uint* partIds [[buffer(4)]], device int* outIndices [[buffer(5)]],
    device half* outLogprobs [[buffer(6)]], device atomic_uint* nonFiniteCount [[buffer(7)]],
    constant QWHeadTopKLSEParams& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint hist[256], scanSum[8], rankCnt[128], rankBase[128];
    threadgroup float sVal[256], sgRed[8];
    threadgroup uint sId[256], sgTotal, chosenBin, greaterAccum;
    threadgroup float rowLogZ;

    const uint row = tg.y;
    if (row >= p.rows) return;
    const uint sg = tid >> 5u, lane = tid & 31u, kEff = p.topK, totalM = p.partitions * kEff;
    const size_t partRowOff = (size_t)row * p.partitions;

    float tMax = -3.402823466e38f;
    uint tHas = 0u, tBad = 0u;
    for (uint pi = tid; pi < p.partitions; pi += 256u) {
        const float pm = partMax[partRowOff + pi];
        tMax = (tHas != 0u) ? max(tMax, pm) : pm;
        tHas = 1u;
        if (partFinite[partRowOff + pi] == 0u) tBad = 1u;
    }
    float gMax; uint gBad;
    qw_head_lse_reduce_max_bad(tMax, tHas, tBad, sg, lane, sgRed, scanSum, gMax, gBad);
    float tSum = 0.0f;
    for (uint pi = tid; pi < p.partitions; pi += 256u) {
        const float d = partMax[partRowOff + pi] - gMax;
        tSum += partSumExp[partRowOff + pi] * ((d < -104.0f) ? 0.0f : precise::exp(d));
    }
    const float totSum = qw_head_lse_reduce_sum(tSum, sg, lane, sgRed);
    if (tid == 0u) {
        const float lz = gMax + precise::log(max(totSum, 1.17549435e-38f));
        rowLogZ = lz;
        if ((gBad != 0u) || ((as_type<uint>(lz) & 0x7F800000u) == 0x7F800000u) || !(totSum > 0.0f))
            atomic_fetch_add_explicit(nonFiniteCount, 1u, memory_order_relaxed);
        greaterAccum = 0u;
    }
    sVal[tid] = -INFINITY; sId[tid] = 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const size_t inBase = (size_t)row * totalM;
    if (totalM <= kEff) {
        if (tid < totalM) {
            const uint key = partKeys[inBase + tid];
            sVal[tid] = (key != 0u) ? qw_head_lse_unsortable(key) : -INFINITY;
            sId[tid] = partIds[inBase + tid];
        }
    } else if (totalM <= 4096u) {
        const uint mChunks = (totalM + 255u) >> 8u;
        uint myS[16];
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) {
            if (s >= mChunks) break;
            const uint b = (s << 8u) + tid;
            myS[s] = (b < totalM) ? partKeys[inBase + b] : 0u;
        }
        const uint selMask = qwg_qsa_radix16_select<true>(
            myS, totalM, mChunks, kEff, tid, sg, lane, hist, scanSum, rankCnt, rankBase, greaterAccum, chosenBin, sgTotal);
        #pragma unroll
        for (uint s = 0u; s < 16u; ++s) {
            if (s >= mChunks) break;
            const uint f = (selMask >> s) & 1u, r = rankBase[s * 8u + sg] + simd_prefix_exclusive_sum(f);
            if (f != 0u && r < kEff) {
                sVal[r] = (myS[s] != 0u) ? qw_head_lse_unsortable(myS[s]) : -INFINITY;
                sId[r] = partIds[inBase + (s << 8u) + tid];
            }
        }
    } else {
        const uint numChunks = (totalM + 255u) >> 8u;
        uint threshU = 0u, mask = 0u;
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint shift = 24u - (pass << 3u);
            hist[tid] = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < numChunks; ++s) {
                const uint b = (s << 8u) + tid, u = (b < totalM) ? partKeys[inBase + b] : 0u;
                const bool active = (b < totalM) && ((u & mask) == threshU);
                const uint bin = (u >> shift) & 0xFFu, refBin = simd_max(active ? bin : 0u);
                const uint refCnt = simd_sum((active && bin == refBin) ? 1u : 0u);
                if (lane == 0u && refCnt != 0u) atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[refBin], refCnt, memory_order_relaxed);
                if (active && bin != refBin) atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[bin], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qwg_qsa_pick_bin(hist, scanSum, greaterAccum, chosenBin, sgTotal, kEff, pass == 3u, tid, sg, lane);
            threshU |= (chosenBin << shift); mask |= (0xFFu << shift);
        }
        const uint keepTies = kEff - greaterAccum;
        uint tiesSeen = 0u, outCount = 0u;
        for (uint s = 0u; s < numChunks; ++s) {
            const uint b = (s << 8u) + tid, u = (b < totalM) ? partKeys[inBase + b] : 0u;
            const uint isTie = (b < totalM && u == threshU) ? 1u : 0u;
            const uint sgTiePref = simd_prefix_exclusive_sum(isTie), sgTieTot = simd_sum(isTie);
            if (lane == 0u) scanSum[sg] = sgTieTot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tieBase = tiesSeen;
            for (uint j = 0u; j < sg; ++j) tieBase += scanSum[j];
            const uint chunkTies = scanSum[0]+scanSum[1]+scanSum[2]+scanSum[3]+scanSum[4]+scanSum[5]+scanSum[6]+scanSum[7];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint sel = (b < totalM && (u > threshU || (isTie != 0u && (tieBase + sgTiePref) < keepTies))) ? 1u : 0u;
            tiesSeen += chunkTies;
            const uint sgSelPref = simd_prefix_exclusive_sum(sel), sgSelTot = simd_sum(sel);
            if (lane == 0u) scanSum[sg] = sgSelTot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint outBase = outCount;
            for (uint j = 0u; j < sg; ++j) outBase += scanSum[j];
            if (sel != 0u && outBase + sgSelPref < kEff) {
                sVal[outBase + sgSelPref] = (u != 0u) ? qw_head_lse_unsortable(u) : -INFINITY;
                sId[outBase + sgSelPref] = partIds[inBase + b];
            }
            outCount += scanSum[0]+scanSum[1]+scanSum[2]+scanSum[3]+scanSum[4]+scanSum[5]+scanSum[6]+scanSum[7];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (outCount >= kEff) break;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sortN = 1u;
    while (sortN < kEff) sortN <<= 1u;
    for (uint k = 2u; k <= sortN; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            if (tid < (sortN >> 1u)) {
                const uint low = tid & (j - 1u), i = ((tid - low) << 1u) + low, ixj = i | j;
                const float va = sVal[i], vb = sVal[ixj];
                const uint ia = sId[i], ib = sId[ixj];
                const bool firstBefore = (ia == 0xFFFFFFFFu) ? false
                    : ((ib == 0xFFFFFFFFu) ? true : ((va != vb) ? (va > vb) : (ia < ib)));
                if (firstBefore != ((i & k) == 0u)) { sVal[i] = vb; sVal[ixj] = va; sId[i] = ib; sId[ixj] = ia; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid < kEff) {
        const size_t outOff = (size_t)row * kEff + tid;
        outIndices[outOff] = int(sId[tid]);
        outLogprobs[outOff] = half(max(-65504.0f, sVal[tid] - rowLogZ));
    }
}
