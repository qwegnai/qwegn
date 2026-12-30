// qwqsa.metal — QSA indexer on GPU (pooled-index design, exact unbounded 2-stage top-k).
// index_prep: index q heads RMSNorm((1+w)) + partial RoPE; raw index k copied. One TG per (token, head) over 4 q heads
// then one per token for the raw key. pool: mean of 4 raw keys per completed block, RMSNorm, RoPE at block start.
// Stage 1 (qwg_qsa_scores): 2D-grid exact block scoring across all GPU cores into qsaScores [T, scoreStride].
// Stage 2 (qwg_qsa_topk_radix): unbounded O(1)-register 4-pass radix top-512 by (score desc, index desc), ascending list.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "include/qw_geometry_constants.metalh"
using namespace metal;

// index_prep buffers: 0 src f32 [T,rowStride] | 1 iqNorm f32 [128] | 2 cos f32 [T,64] | 3 sin f32 [T,64]
//                     | 4 idxQ f32 [T,4,128] | 5 idxK f16 [T,128] | 6 T | 7 rowStride | 8 iqOff | 9 ikOff
kernel void qwg_index_prep(device const float* src      [[buffer(0)]],
                           device const float* iqNorm   [[buffer(1)]],
                           device const float* cosT     [[buffer(2)]],
                           device const float* sinT     [[buffer(3)]],
                           device float*       idxQ     [[buffer(4)]],
                           device half*        idxK     [[buffer(5)]],
                           constant uint&      T        [[buffer(6)]],
                           constant uint&      rowStride [[buffer(7)]],
                           constant uint&      iqOff    [[buffer(8)]],
                           constant uint&      ikOff    [[buffer(9)]],
                           uint tg [[threadgroup_position_in_grid]],
                           uint d  [[thread_position_in_threadgroup]]) {
    const uint DI = QW_INDEX_HEAD_DIM, ROT = QW_ROPE_DIMS, NI = QW_INDEX_HEADS;
    const uint ROT_EFF = min(ROT, DI), HALF = ROT_EFF / 2u;
    threadgroup float partial[8];
    threadgroup float staged[256];
    const uint t = tg / (NI + 1u);
    const uint r = tg - t * (NI + 1u);
    const uint rowBase = t * rowStride;
    if (r == NI) {
        idxK[size_t(t) * DI + d] = half(src[rowBase + ikOff + d]);
        return;
    }
    const float x = src[rowBase + iqOff + r * DI + d];
    const float ss = simd_sum(x * x);
    if ((d & 31u) == 0u) partial[d >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0u; s < (DI >> 5u); ++s) total += partial[s];
    const float inv = rsqrt(total / float(DI) + QW_RMS_EPS);
    staged[d] = x * inv * (1.0f + iqNorm[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float o = staged[d];
    if (d < ROT_EFF) {
        const float rot = (d < HALF) ? -staged[d + HALF] : staged[d - HALF];
        o = staged[d] * cosT[t * ROT + d] + rot * sinT[t * ROT + d];
    }
    idxQ[(size_t(t) * NI + r) * DI + d] = o;
}

// pool buffers: 0 idxK f16 [T,DI] | 1 ikNorm f32 [DI] | 2 bcos f32 [B,ROT] | 3 bsin f32 [B,ROT] | 4 pooled f16 [B,DI]
//               | 5 compress (4)
kernel void qwg_index_pool(device const half*  idxK   [[buffer(0)]],
                           device const float* ikNorm [[buffer(1)]],
                           device const float* bcos   [[buffer(2)]],
                           device const float* bsin   [[buffer(3)]],
                           device half*        pooled [[buffer(4)]],
                           constant uint&      compress [[buffer(5)]],
                           uint b [[threadgroup_position_in_grid]],
                           uint d [[thread_position_in_threadgroup]]) {
    const uint DI = QW_INDEX_HEAD_DIM, ROT = QW_ROPE_DIMS;
    const uint ROT_EFF = min(ROT, DI), HALF = ROT_EFF / 2u;
    threadgroup float partial[8];
    threadgroup float staged[256];
    float acc = 0.0f;
    for (uint k = 0u; k < compress; k++) acc += float(idxK[(size_t(b) * compress + k) * DI + d]);
    const float x = acc / float(compress);
    const float ss = simd_sum(x * x);
    if ((d & 31u) == 0u) partial[d >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0u; s < (DI >> 5u); ++s) total += partial[s];
    const float inv = rsqrt(total / float(DI) + QW_RMS_EPS);
    staged[d] = x * inv * (1.0f + ikNorm[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float o = staged[d];
    if (d < ROT_EFF) {
        const float rot = (d < HALF) ? -staged[d + HALF] : staged[d - HALF];
        o = staged[d] * bcos[size_t(b) * ROT + d] + rot * bsin[size_t(b) * ROT + d];
    }
    pooled[size_t(b) * DI + d] = half(o);
}

// Stage 1A — qwg_qsa_scores: 2D grid (blockChunks, T). Each TG of 256 threads stages idxQ[t] in threadgroup memory
// and computes 256 block scores in exact CPU summation order, writing bit-cast uint32 scores to scores[t, b].
// buffers: 0 idxQ [T,4,128] | 1 pooled f16 [B,128] | 2 scores [T,scoreStride] | 3 T | 4 topK | 5 pos0 | 6 scoreStride
kernel void qwg_qsa_scores(device const float* idxQ        [[buffer(0)]],
                           device const half*  pooled      [[buffer(1)]],
                           device uint*        scores      [[buffer(2)]],
                           constant uint&      T           [[buffer(3)]],
                           constant uint&      topK        [[buffer(4)]],
                           constant uint&      pos0        [[buffer(5)]],
                           constant uint&      scoreStride [[buffer(6)]],
                           threadgroup float*  qs          [[threadgroup(0)]],
                           uint2 tg  [[threadgroup_position_in_grid]],
                           uint  tid [[thread_index_in_threadgroup]]) {
    const uint DI = QW_INDEX_HEAD_DIM, NI = QW_INDEX_HEADS;
    const uint s = tg.x;
    const uint t = tg.y;
    if (t >= T) return;
    const uint n = (t + pos0 + 1u) / 4u;
    if (n <= topK) return;
    const uint b = (s << 8u) + tid;
    for (uint i = tid; i < NI * DI; i += 256u) qs[i] = idxQ[size_t(t) * NI * DI + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (b >= n) return;
    float score = 0.0f;
    device const half4* pb = (device const half4*)(pooled + size_t(b) * DI);
    for (uint h = 0u; h < NI; h++) {
        threadgroup const float4* qh = (threadgroup const float4*)(qs + h * DI);
        float dot = 0.0f;
        #pragma unroll
        for (uint d4 = 0u; d4 < DI / 4u; d4++) {
            const float4 qv = qh[d4], pv = float4(pb[d4]);
            dot += qv.x * pv.x;
            dot += qv.y * pv.y;
            dot += qv.z * pv.z;
            dot += qv.w * pv.w;
        }
        score += max(dot, 0.0f);
    }
    scores[(size_t)t * scoreStride + b] = as_type<uint>((score / sqrt(float(DI))) + 0.0f);
}

// Stage 1B — qwg_qsa_scores_tiled: 2D grid (blockChunks, ceil(T / 8)), 8 KiB TG SRAM (6 TGs/core).
// Streams pooled[b] once across 64-dim chunks for 8 rows x 4 heads (0-ULP exact to qwg_qsa_scores).
kernel void qwg_qsa_scores_tiled(device const float* idxQ        [[buffer(0)]],
                                 device const half*  pooled      [[buffer(1)]],
                                 device uint*        scores      [[buffer(2)]],
                                 constant uint&      T           [[buffer(3)]],
                                 constant uint&      topK        [[buffer(4)]],
                                 constant uint&      pos0        [[buffer(5)]],
                                 constant uint&      scoreStride [[buffer(6)]],
                                 uint2 tg  [[threadgroup_position_in_grid]],
                                 uint  tid [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 8u;
    const uint DI = QW_INDEX_HEAD_DIM, NI = QW_INDEX_HEADS;
    threadgroup float qs[BM * 256u];
    const uint s = tg.x;
    const uint tBase = tg.y * BM;
    if (tBase >= T) return;
    const uint b = (s << 8u) + tid;
    const uint maxT = min(tBase + BM, T);
    const uint maxN = (maxT - 1u + pos0 + 1u) / 4u;
    if ((s << 8u) >= maxN) return;
    const uint numRows = maxT - tBase;
    float score[BM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (NI == 4u && (DI & 63u) == 0u) {
        float dot0[BM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float dot1[BM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float dot2[BM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float dot3[BM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const uint totalElems = numRows * 256u;
        for (uint dOff = 0u; dOff < DI; dOff += 64u) {
            for (uint i = tid; i < totalElems; i += 256u) {
                const uint rh = i >> 6u;
                const uint d  = i & 63u;
                const uint r  = rh >> 2u;
                const uint h  = rh & 3u;
                qs[i] = idxQ[(uint64_t(tBase + r) * 4u + h) * DI + dOff + d];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (b < maxN) {
                device const half4* pb = (device const half4*)(pooled + uint64_t(b) * DI + dOff);
                for (uint d4 = 0u; d4 < 16u; d4++) {
                    const float4 pvf = float4(pb[d4]);
                    #pragma unroll
                    for (uint r = 0u; r < BM; r++) {
                        if (r < numRows) {
                            const threadgroup float4* qr = (threadgroup const float4*)(qs + (r << 8u));
                            const float4 q0 = qr[d4];
                            const float4 q1 = qr[16u + d4];
                            const float4 q2 = qr[32u + d4];
                            const float4 q3 = qr[48u + d4];
                            dot0[r] += q0.x * pvf.x; dot0[r] += q0.y * pvf.y; dot0[r] += q0.z * pvf.z; dot0[r] += q0.w * pvf.w;
                            dot1[r] += q1.x * pvf.x; dot1[r] += q1.y * pvf.y; dot1[r] += q1.z * pvf.z; dot1[r] += q1.w * pvf.w;
                            dot2[r] += q2.x * pvf.x; dot2[r] += q2.y * pvf.y; dot2[r] += q2.z * pvf.z; dot2[r] += q2.w * pvf.w;
                            dot3[r] += q3.x * pvf.x; dot3[r] += q3.y * pvf.y; dot3[r] += q3.z * pvf.z; dot3[r] += q3.w * pvf.w;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (uint r = 0u; r < BM; r++) {
            score[r] = max(dot0[r], 0.0f) + max(dot1[r], 0.0f) + max(dot2[r], 0.0f) + max(dot3[r], 0.0f);
        }
    } else {
        const uint dim4 = DI >> 2u;
        for (uint h = 0u; h < NI; h++) {
            for (uint i = tid; i < numRows * DI; i += 256u) {
                const uint r = i / DI;
                const uint d = i - r * DI;
                qs[i] = idxQ[(uint64_t(tBase + r) * NI + h) * DI + d];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (b < maxN) {
                device const half4* pb = (device const half4*)(pooled + uint64_t(b) * DI);
                float dot[BM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (uint d4 = 0u; d4 < dim4; d4++) {
                    const float4 pvf = float4(pb[d4]);
                    #pragma unroll
                    for (uint r = 0u; r < BM; r++) {
                        if (r < numRows) {
                            const float4 qv = ((threadgroup const float4*)(qs + r * DI))[d4];
                            dot[r] += qv.x * pvf.x; dot[r] += qv.y * pvf.y; dot[r] += qv.z * pvf.z; dot[r] += qv.w * pvf.w;
                        }
                    }
                }
                #pragma unroll
                for (uint r = 0u; r < BM; r++) {
                    score[r] += max(dot[r], 0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (b >= maxN) return;
    const float sqrtD = sqrt(float(DI));
    #pragma unroll
    for (uint r = 0u; r < BM; r++) {
        if (r < numRows) {
            const uint t = tBase + r;
            const uint n = (t + pos0 + 1u) / 4u;
            if (n > topK && b < n) {
                scores[uint64_t(t) * scoreStride + b] = as_type<uint>((score[r] / sqrtD) + 0.0f);
            }
        }
    }
}

#include "include/qw_radix16_select.metalh"

// Stage 2 — qwg_qsa_topk_radix: One TG (256 threads) per query t. Unbounded O(1)-register 4-pass byte radix
// histogram + ascending compact pass over scores[t, 0..<n] in device memory (L2-resident). Zero MAX_CHUNKS limit.
// buffers: 0 scores u32 [T,scoreStride] | 1 list i32 [T,512] | 2 T | 3 topK (512) | 4 pos0 | 5 scoreStride
kernel void qwg_qsa_topk_radix(device const uint* scores      [[buffer(0)]],
                               device int*        list        [[buffer(1)]],
                               constant uint&     T           [[buffer(2)]],
                               constant uint&     topK        [[buffer(3)]],
                               constant uint&     pos0        [[buffer(4)]],
                               constant uint&     scoreStride [[buffer(5)]],
                               uint t   [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint hist[256];
    threadgroup uint hist2048[2048];
    threadgroup uint chunkMax[516];
    threadgroup uint sgSum[2][8];
    threadgroup uint scanSum[8];
    threadgroup uint sgTotal;
    threadgroup uint chosenBin;
    threadgroup uint greaterAccum;
    threadgroup uint binCount;
    threadgroup atomic_uint candCnt;
    if (t >= T) return;
    const uint n = (t + pos0 + 1u) / 4u;
    const uint kEff = min(topK, n);
    if (n <= topK) {
        for (uint b = tid; b < n; b += 256u) list[(size_t)t * topK + b] = int(b);
        return;
    }
    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint numChunks = (n + 255u) >> 8u;
    const bool trackChunkMax = (numChunks > 16u);
    device const uint* rowScores = scores + (size_t)t * scoreStride;
    if (tid == 0u) greaterAccum = 0u;
    if (numChunks <= 16u) {
        threadgroup uint* rankCnt = chunkMax;
        threadgroup uint* rankBase = chunkMax + 128u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint myS[16];
        #pragma unroll
        for (uint s = 0u; s < 16u; s++) {
            if (s >= numChunks) break;
            const uint b = (s << 8u) + tid;
            myS[s] = (b < n) ? rowScores[b] : 0u;
        }
        const uint selMask = qwg_qsa_radix16_select(
            myS, n, numChunks, kEff, tid, sg, lane,
            hist, scanSum, rankCnt, rankBase, greaterAccum, chosenBin, sgTotal);
        #pragma unroll
        for (uint s = 0u; s < 16u; s++) {
            if (s >= numChunks) break;
            const uint f = (selMask >> s) & 1u;
            const uint r = rankBase[s * 8u + sg] + simd_prefix_exclusive_sum(f);
            if (f != 0u) list[(size_t)t * topK + r] = int((s << 8u) + tid);
        }
        return;
    }
    for (uint i = tid; i < 516u; i += 256u) chunkMax[i] = 0u;
    for (uint i = tid; i < 2048u; i += 256u) hist2048[i] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint numChunks4 = (n + 1023u) >> 10u;
    const bool aligned16 = ((((uintptr_t)rowScores) & 15ul) == 0ul);
    auto load4 = [&](uint b4) -> uint4 {
        if (aligned16 && b4 + 3u < n) return *(device const uint4*)(rowScores + b4);
        return uint4((b4 + 0u < n) ? rowScores[b4 + 0u] : 0u,
                     (b4 + 1u < n) ? rowScores[b4 + 1u] : 0u,
                     (b4 + 2u < n) ? rowScores[b4 + 2u] : 0u,
                     (b4 + 3u < n) ? rowScores[b4 + 3u] : 0u);
    };
    // Pass 0: 11-bit top histogram (bits 31..21) + 1024-block chunkMax in one 128-bit vectorized DRAM pass.
    uint zeroAcc = 0u;
    for (uint s4 = 0u; s4 < numChunks4; s4++) {
        const uint b4 = (s4 << 10u) + (tid << 2u);
        const uint4 v = load4(b4);
        if (s4 < 516u) {
            const uint sgMax = simd_max(max(max(v.x, v.y), max(v.z, v.w)));
            if (lane == 0u && sgMax != 0u) {
                atomic_fetch_max_explicit((threadgroup atomic_uint*)&chunkMax[s4], sgMax, memory_order_relaxed);
            }
        }
        const uint h0 = v.x >> 21u, h1 = v.y >> 21u, h2 = v.z >> 21u, h3 = v.w >> 21u;
        const bool ok0 = (b4 + 0u < n), ok1 = (b4 + 1u < n), ok2 = (b4 + 2u < n), ok3 = (b4 + 3u < n);
        zeroAcc += uint(ok0 && h0 == 0u) + uint(ok1 && h1 == 0u) + uint(ok2 && h2 == 0u) + uint(ok3 && h3 == 0u);
        const bool nz0 = ok0 && (h0 != 0u), nz1 = ok1 && (h1 != 0u), nz2 = ok2 && (h2 != 0u), nz3 = ok3 && (h3 != 0u);
        const uint c0 = uint(nz0) + uint(nz1 && h1 == h0) + uint(nz2 && h2 == h0) + uint(nz3 && h3 == h0);
        const uint rBin = simd_max(nz0 ? h0 : 0u);
        const uint rCnt = simd_sum((nz0 && h0 == rBin) ? c0 : 0u);
        if (lane == 0u && rCnt != 0u) {
            atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist2048[rBin], rCnt, memory_order_relaxed);
        }
        if (nz0 && h0 != rBin) {
            atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist2048[h0], c0, memory_order_relaxed);
        }
        if (nz1 && (!nz0 || h1 != h0)) {
            const uint c1 = 1u + uint(nz2 && h2 == h1) + uint(nz3 && h3 == h1);
            atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist2048[h1], c1, memory_order_relaxed);
        }
        if (nz2 && (!nz0 || h2 != h0) && (!nz1 || h2 != h1)) {
            const uint c2 = 1u + uint(nz3 && h3 == h2);
            atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist2048[h2], c2, memory_order_relaxed);
        }
        if (nz3 && (!nz0 || h3 != h0) && (!nz1 || h3 != h1) && (!nz2 || h3 != h2)) {
            atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist2048[h3], 1u, memory_order_relaxed);
        }
    }
    const uint sgZeros = simd_sum(zeroAcc);
    if (lane == 0u && sgZeros != 0u) {
        atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist2048[0], sgZeros, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gSum = 0u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) gSum += hist2048[(tid << 3u) + k];
    hist[tid] = gSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qwg_qsa_pick_bin(hist, scanSum, greaterAccum, chosenBin, sgTotal, kEff, false, tid, sg, lane);
    if (tid == 0u) {
        uint acc = greaterAccum;
        const uint baseB = chosenBin << 3u;
        uint pick = baseB, pickCnt = 0u;
        for (int k = 7; k >= 0; --k) {
            const uint c = hist2048[baseB + uint(k)];
            if (acc + c >= kEff) {
                pick = baseB + uint(k);
                pickCnt = c;
                break;
            }
            acc += c;
        }
        greaterAccum = acc;
        chosenBin = pick;
        binCount = pickCnt;
        sgTotal = acc + pickCnt;
        atomic_store_explicit(&candCnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint threshU = chosenBin << 21u;
    uint mask = 0xFFE00000u;
    const uint totalTop11 = sgTotal;
    if (totalTop11 <= 1024u) {
        // 2-DRAM-pass fast path: collect <=1024 top-11-bit survivors (val, idx) in ascending order via 1024-wide chunks.
        threadgroup uint* candVal = hist2048;
        threadgroup uint* candIdx = hist2048 + 1024u;
        uint candOut = 0u, par = 0u;
        for (uint s4 = 0u; s4 < numChunks4; s4++) {
            if (s4 < 516u && chunkMax[s4] < threshU) continue;
            const uint b4 = (s4 << 10u) + (tid << 2u);
            const uint4 v = load4(b4);
            const uint s0 = (b4 + 0u < n && v.x >= threshU) ? 1u : 0u;
            const uint s1 = (b4 + 1u < n && v.y >= threshU) ? 1u : 0u;
            const uint s2 = (b4 + 2u < n && v.z >= threshU) ? 1u : 0u;
            const uint s3 = (b4 + 3u < n && v.w >= threshU) ? 1u : 0u;
            const uint myCnt = s0 + s1 + s2 + s3;
            const uint sgPref = simd_prefix_exclusive_sum(myCnt);
            const uint sgTot = simd_sum(myCnt);
            if (lane == 0u) sgSum[par][sg] = sgTot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint chunkSel = sgSum[par][0] + sgSum[par][1] + sgSum[par][2] + sgSum[par][3]
                                + sgSum[par][4] + sgSum[par][5] + sgSum[par][6] + sgSum[par][7];
            if (chunkSel != 0u) {
                uint pos = candOut + sgPref;
                for (uint j = 0u; j < sg; j++) pos += sgSum[par][j];
                if (s0 != 0u) { candVal[pos] = v.x; candIdx[pos] = b4 + 0u; pos++; }
                if (s1 != 0u) { candVal[pos] = v.y; candIdx[pos] = b4 + 1u; pos++; }
                if (s2 != 0u) { candVal[pos] = v.z; candIdx[pos] = b4 + 2u; pos++; }
                if (s3 != 0u) { candVal[pos] = v.w; candIdx[pos] = b4 + 3u; }
                candOut += chunkSel;
            }
            par ^= 1u;
            if (candOut >= totalTop11) break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (totalTop11 == kEff) {
            for (uint i = tid; i < kEff; i += 256u) list[(size_t)t * topK + i] = int(candIdx[i]);
            return;
        }
        for (uint pass = 0u; pass < 3u; pass++) {
            const uint shift = 14u - pass * 7u;
            hist[tid] = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < candOut; i += 256u) {
                const uint u = candVal[i];
                if ((u & mask) == threshU) {
                    const uint bin = (u >> shift) & 0x7Fu;
                    atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[bin], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qwg_qsa_pick_bin(hist, scanSum, greaterAccum, chosenBin, sgTotal, kEff, pass == 2u, tid, sg, lane);
            threshU |= (chosenBin << shift);
            mask |= (0x7Fu << shift);
        }
        const uint skipTiesS = sgTotal - kEff;
        uint tiesSeenS = 0u, outCountS = 0u;
        const uint cChunks = (candOut + 255u) >> 8u;
        par = 0u;
        for (uint c = 0u; c < cChunks; c++) {
            const uint idx = (c << 8u) + tid;
            const uint u = (idx < candOut) ? candVal[idx] : 0u;
            uint sel = 0u;
            if (skipTiesS == 0u) {
                sel = (idx < candOut && u >= threshU) ? 1u : 0u;
            } else {
                const uint isTie = (idx < candOut && u == threshU) ? 1u : 0u;
                const uint sgTiePref = simd_prefix_exclusive_sum(isTie);
                const uint sgTieTot = simd_sum(isTie);
                if (lane == 0u) sgSum[par][sg] = sgTieTot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint tieBase = tiesSeenS;
                for (uint j = 0u; j < sg; j++) tieBase += sgSum[par][j];
                const uint tieIdx = tieBase + sgTiePref + isTie;
                const uint chunkTies = sgSum[par][0] + sgSum[par][1] + sgSum[par][2] + sgSum[par][3]
                                     + sgSum[par][4] + sgSum[par][5] + sgSum[par][6] + sgSum[par][7];
                par ^= 1u;
                tiesSeenS += chunkTies;
                sel = (idx < candOut && (u > threshU || (u == threshU && tieIdx > skipTiesS))) ? 1u : 0u;
            }
            const uint sgSelPref = simd_prefix_exclusive_sum(sel);
            const uint sgSelTot = simd_sum(sel);
            if (lane == 0u) sgSum[par][sg] = sgSelTot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint chunkSel = sgSum[par][0] + sgSum[par][1] + sgSum[par][2] + sgSum[par][3]
                                + sgSum[par][4] + sgSum[par][5] + sgSum[par][6] + sgSum[par][7];
            if (chunkSel != 0u) {
                uint outBase = outCountS;
                for (uint j = 0u; j < sg; j++) outBase += sgSum[par][j];
                if (sel != 0u) list[(size_t)t * topK + outBase + sgSelPref] = int(candIdx[idx]);
                outCountS += chunkSel;
            }
            par ^= 1u;
            if (outCountS >= kEff) break;
        }
        return;
    }
    if (sgTotal > kEff) {
        const uint bCnt = binCount;
        if (bCnt <= 2048u) {
            // Collect <= 2048 threshold-bin scores once into hist2048 SRAM, then refine low 21 bits with 0 DRAM reads.
            for (uint s = 0u; s < numChunks; s++) {
                if ((s >> 2u) < 516u && chunkMax[s >> 2u] < threshU) continue;
                const uint b = (s << 8u) + tid;
                const uint u = (b < n) ? rowScores[b] : 0u;
                const uint inBin = (b < n && (u & 0xFFE00000u) == threshU) ? 1u : 0u;
                const uint sgPref = simd_prefix_exclusive_sum(inBin);
                const uint sgTot = simd_sum(inBin);
                uint base = 0u;
                if (lane == 0u && sgTot != 0u) {
                    base = atomic_fetch_add_explicit(&candCnt, sgTot, memory_order_relaxed);
                }
                base = simd_broadcast_first(base);
                if (inBin != 0u) hist2048[base + sgPref] = u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint cN = min(bCnt, atomic_load_explicit(&candCnt, memory_order_relaxed));
            for (uint pass = 0u; pass < 3u; pass++) {
                const uint shift = 14u - pass * 7u;
                hist[tid] = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < cN; i += 256u) {
                    const uint u = hist2048[i];
                    if ((u & mask) == threshU) {
                        const uint bin = (u >> shift) & 0x7Fu;
                        atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[bin], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                qwg_qsa_pick_bin(hist, scanSum, greaterAccum, chosenBin, sgTotal, kEff, pass == 2u, tid, sg, lane);
                threshU |= (chosenBin << shift);
                mask |= (0x7Fu << shift);
            }
        } else {
            for (uint pass = 0u; pass < 3u; pass++) {
                const uint shift = 14u - pass * 7u;
                hist[tid] = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint s = 0u; s < numChunks; s++) {
                    if ((s >> 2u) < 516u && chunkMax[s >> 2u] < threshU) continue;
                    const uint b = (s << 8u) + tid;
                    const uint u = (b < n) ? rowScores[b] : 0u;
                    const bool active = (b < n) && ((u & mask) == threshU);
                    const uint bin = (u >> shift) & 0x7Fu;
                    const uint refBin = simd_max(active ? bin : 0u);
                    const uint isRef = (active && bin == refBin) ? 1u : 0u;
                    const uint refCnt = simd_sum(isRef);
                    if (lane == 0u && refCnt != 0u) {
                        atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[refBin], refCnt, memory_order_relaxed);
                    }
                    if (active && bin != refBin) {
                        atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[bin], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                qwg_qsa_pick_bin(hist, scanSum, greaterAccum, chosenBin, sgTotal, kEff, pass == 2u, tid, sg, lane);
                threshU |= (chosenBin << shift);
                mask |= (0x7Fu << shift);
            }
        }
    }
    const uint skipTies = sgTotal - kEff;
    uint tiesSeen = 0u;
    uint outCount = 0u;
    uint par = 0u;
    if (skipTies == 0u) {
        for (uint s = 0u; s < numChunks; s++) {
            if (trackChunkMax && (s >> 2u) < 516u && chunkMax[s >> 2u] < threshU) continue;
            const uint b = (s << 8u) + tid;
            const uint u = (b < n) ? rowScores[b] : 0u;
            const uint sel = (b < n && u >= threshU) ? 1u : 0u;
            const uint sgSelPref = simd_prefix_exclusive_sum(sel);
            const uint sgSelTot = simd_sum(sel);
            if (lane == 0u) sgSum[par][sg] = sgSelTot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint chunkSel = sgSum[par][0] + sgSum[par][1] + sgSum[par][2] + sgSum[par][3]
                                + sgSum[par][4] + sgSum[par][5] + sgSum[par][6] + sgSum[par][7];
            if (chunkSel != 0u) {
                uint outBase = outCount;
                for (uint j = 0u; j < sg; j++) outBase += sgSum[par][j];
                if (sel != 0u) list[(size_t)t * topK + outBase + sgSelPref] = int(b);
                outCount += chunkSel;
            }
            par ^= 1u;
            if (outCount >= kEff) break;
        }
    } else {
        for (uint s = 0u; s < numChunks; s++) {
            if (trackChunkMax && (s >> 2u) < 516u && chunkMax[s >> 2u] < threshU) continue;
            const uint b = (s << 8u) + tid;
            const uint u = (b < n) ? rowScores[b] : 0u;
            const uint isTie = (b < n && u == threshU) ? 1u : 0u;
            const uint sgTiePref = simd_prefix_exclusive_sum(isTie);
            const uint sgTieTot = simd_sum(isTie);
            if (lane == 0u) sgSum[par][sg] = sgTieTot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tieBase = tiesSeen;
            for (uint j = 0u; j < sg; j++) tieBase += sgSum[par][j];
            const uint tieIdx = tieBase + sgTiePref + isTie;
            const uint chunkTies = sgSum[par][0] + sgSum[par][1] + sgSum[par][2] + sgSum[par][3]
                                 + sgSum[par][4] + sgSum[par][5] + sgSum[par][6] + sgSum[par][7];
            par ^= 1u;
            tiesSeen += chunkTies;
            const uint sel = (b < n && (u > threshU || (u == threshU && tieIdx > skipTies))) ? 1u : 0u;
            const uint sgSelPref = simd_prefix_exclusive_sum(sel);
            const uint sgSelTot = simd_sum(sel);
            if (lane == 0u) sgSum[par][sg] = sgSelTot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint outBase = outCount;
            for (uint j = 0u; j < sg; j++) outBase += sgSum[par][j];
            if (sel != 0u) list[(size_t)t * topK + outBase + sgSelPref] = int(b);
            const uint chunkSel = sgSum[par][0] + sgSum[par][1] + sgSum[par][2] + sgSum[par][3]
                                + sgSum[par][4] + sgSum[par][5] + sgSum[par][6] + sgSum[par][7];
            par ^= 1u;
            outCount += chunkSel;
            if (outCount >= kEff) break;
        }
    }
}

// Stage 1C — qwg_qsa_scores_mat: 2D grid (ceil(maxBlocks / 32), ceil(T / 16)), tpg = 256.
// Tiles idxQ[16, DI] x pooled[32, DI]^T (DI in {64, 128}) at 13,056 B TG SRAM (4 TGs/core).
kernel void qwg_qsa_scores_mat(device const float* idxQ        [[buffer(0)]],
                               device const half*  pooled      [[buffer(1)]],
                               device uint*        scores      [[buffer(2)]],
                               constant uint&      T           [[buffer(3)]],
                               constant uint&      topK        [[buffer(4)]],
                               constant uint&      pos0        [[buffer(5)]],
                               constant uint&      scoreStride [[buffer(6)]],
                               uint2 tg  [[threadgroup_position_in_grid]],
                               uint  tid [[thread_index_in_threadgroup]],
                               uint  sgi [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM = 16u, BN = 32u;
    const uint DI = QW_INDEX_HEAD_DIM, NI = QW_INDEX_HEADS;
    if (DI < 64u || DI > 128u || (DI & 63u) != 0u) return;
    const uint LDK = DI + 8u, D4 = DI / 4u;
    const uint Q_PASS = (BM * D4) / 256u;
    constexpr uint C_PASS = (BM * BN) / 256u;
    const uint tBase = tg.y * BM;
    if (tBase >= T) return;
    const uint tMax = min(tBase + BM - 1u, T - 1u);
    const uint nMax = (tMax + pos0 + 1u) / 4u;
    if (nMax <= topK) return;
    const uint bBase = tg.x * BN;
    if (bBase >= nMax) return;

    alignas(16) threadgroup half  shK[4352];
    alignas(16) threadgroup float shQScore[1088];
    threadgroup half* shQ = (threadgroup half*)shQScore;
    threadgroup float* shScore = shQScore;

    for (uint i = tid; i < BN * D4; i += 256u) {
        const uint blk = i / D4;
        const uint d4  = i % D4;
        const uint gb  = bBase + blk;
        const half4 kv = (gb < nMax)
            ? *((device const half4*)(pooled + uint64_t(gb) * DI) + d4)
            : half4(0.0h);
        *((threadgroup half4*)(shK + blk * LDK) + d4) = kv;
    }

    float myScore[C_PASS] = {0.0f, 0.0f};
    const uint rOff = (sgi >> 2u) * 8u;
    const uint nOff = (sgi & 3u) * 8u;
    for (uint h = 0u; h < NI; h++) {
        // Dual-half Q split keeps ~22-bit mantissa precision while driving 4x-rate half8x8 MMA.
        float4 qf[2];
        for (uint u = 0u; u < Q_PASS; u++) {
            const uint idx = tid + u * 256u;
            const uint qr  = idx / D4;
            const uint qd4 = idx % D4;
            const uint gtQ = tBase + qr;
            qf[u] = (gtQ < T)
                ? *((device const float4*)(idxQ + (uint64_t(gtQ) * NI + h) * DI) + qd4)
                : float4(0.0f);
            *((threadgroup half4*)(shQ + qr * LDK) + qd4) = half4(qf[u]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0u; k0 < DI; k0 += 8u) {
            simdgroup_half8x8 a0, b;
            simdgroup_load(a0, shQ + rOff * LDK + k0, LDK, ulong2(0, 0), false);
            simdgroup_load(b, shK + nOff * LDK + k0, LDK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, a0, b, acc0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint u = 0u; u < Q_PASS; u++) {
            const uint idx = tid + u * 256u;
            *((threadgroup half4*)(shQ + (idx / D4) * LDK) + (idx % D4)) = half4(qf[u] - float4(half4(qf[u])));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k0 = 0u; k0 < DI; k0 += 8u) {
            simdgroup_half8x8 a0, b;
            simdgroup_load(a0, shQ + rOff * LDK + k0, LDK, ulong2(0, 0), false);
            simdgroup_load(b, shK + nOff * LDK + k0, LDK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, a0, b, acc0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc0, shScore + rOff * BN + nOff, BN, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint u = 0u; u < C_PASS; u++) {
            myScore[u] += max(shScore[tid + u * 256u], 0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float invSqrtD = rsqrt(float(DI));
    for (uint u = 0u; u < C_PASS; u++) {
        const uint idx = tid + u * 256u;
        const uint r   = idx / BN;
        const uint c   = idx % BN;
        const uint gt  = tBase + r;
        const uint gb  = bBase + c;
        if (gt < T) {
            const uint n = (gt + pos0 + 1u) / 4u;
            if (n > topK && gb < n) {
                scores[uint64_t(gt) * scoreStride + gb] = as_type<uint>((myScore[u] * invSqrtD) + 0.0f);
            }
        }
    }
}

// Stage 2A — qwg_qsa_topk_part_radix: 8 TGs/query partition scores[t, 0..<n] by index range into local top-K.
// Requires n > 8 * topK and n <= 32768 so every partition has topK <= m <= 4096 (100% register-resident).
kernel void qwg_qsa_topk_part_radix(device const uint* scores      [[buffer(0)]],
                                    device uint*       partScores  [[buffer(1)]],
                                    device uint*       partIdx     [[buffer(2)]],
                                    constant uint&     T           [[buffer(3)]],
                                    constant uint&     topK        [[buffer(4)]],
                                    constant uint&     pos0        [[buffer(5)]],
                                    constant uint&     scoreStride [[buffer(6)]],
                                    uint2 tg  [[threadgroup_position_in_grid]],
                                    uint  tid [[thread_index_in_threadgroup]]) {
    threadgroup uint hist[256], scanSum[8], rankCnt[128], rankBase[128];
    threadgroup uint sgTotal, chosenBin, greaterAccum;
    const uint p = tg.x, t = tg.y;
    if (t >= T || p >= 8u) return;
    const uint n = (t + pos0 + 1u) / 4u;
    const uint bStart = (p * n) >> 3u, bEnd = ((p + 1u) * n) >> 3u;
    const uint m = bEnd - bStart;
    if (m < topK || m > 4096u) return;
    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint mChunks = (m + 255u) >> 8u;
    if (tid == 0u) greaterAccum = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uint* rowScores = scores + (size_t)t * scoreStride;
    uint myS[16];
    #pragma unroll
    for (uint s = 0u; s < 16u; s++) {
        if (s >= mChunks) break;
        const uint b = (s << 8u) + tid;
        myS[s] = (b < m) ? rowScores[bStart + b] : 0u;
    }
    const uint selMask = qwg_qsa_radix16_select(
        myS, m, mChunks, topK, tid, sg, lane,
        hist, scanSum, rankCnt, rankBase, greaterAccum, chosenBin, sgTotal);
    const size_t partBase = ((size_t)t * 8u + p) * topK;
    #pragma unroll
    for (uint s = 0u; s < 16u; s++) {
        if (s >= mChunks) break;
        const uint f = (selMask >> s) & 1u;
        const uint r = rankBase[s * 8u + sg] + simd_prefix_exclusive_sum(f);
        if (f != 0u) {
            const uint localB = (s << 8u) + tid;
            partScores[partBase + r] = myS[s];
            partIdx[partBase + r] = bStart + localB;
        }
    }
}

// Stage 2B — qwg_qsa_topk_merge_radix: Merges 8 * topK (4096) partition survivors/query preserving origIdx order.
kernel void qwg_qsa_topk_merge_radix(device const uint* partScores [[buffer(0)]],
                                     device const uint* partIdx    [[buffer(1)]],
                                     device int*        list       [[buffer(2)]],
                                     constant uint&     T          [[buffer(3)]],
                                     constant uint&     topK       [[buffer(4)]],
                                     uint t   [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint hist[256], scanSum[8], rankCnt[128], rankBase[128];
    threadgroup uint sgTotal, chosenBin, greaterAccum;
    if (t >= T) return;
    const uint m = 8u * topK;
    if (m > 4096u) return;
    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint mChunks = (m + 255u) >> 8u;
    if (tid == 0u) greaterAccum = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const size_t inBase = (size_t)t * m;
    uint myS[16];
    #pragma unroll
    for (uint s = 0u; s < 16u; s++) {
        if (s >= mChunks) break;
        const uint b = (s << 8u) + tid;
        myS[s] = (b < m) ? partScores[inBase + b] : 0u;
    }
    const uint selMask = qwg_qsa_radix16_select(
        myS, m, mChunks, topK, tid, sg, lane,
        hist, scanSum, rankCnt, rankBase, greaterAccum, chosenBin, sgTotal);
    const size_t outBase = (size_t)t * topK;
    #pragma unroll
    for (uint s = 0u; s < 16u; s++) {
        if (s >= mChunks) break;
        const uint f = (selMask >> s) & 1u;
        const uint r = rankBase[s * 8u + sg] + simd_prefix_exclusive_sum(f);
        if (f != 0u) list[outBase + r] = int(partIdx[inBase + (s << 8u) + tid]);
    }
}
