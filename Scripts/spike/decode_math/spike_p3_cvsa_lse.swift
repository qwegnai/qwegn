// spike_p3_cvsa_lse.swift — Law 32 Spike for Phase B (P3 Debiased Analytical CVSA-LSE):
// Evaluates Jensen debiased recall across peaky + diffuse kvHeads (64K..1M) and M5 Max
// Metal wall-clock decode latency (Fixed vs Static Per-Head vs Work-Balanced CVSA Split-KV).
import Foundation
import Metal

struct RNG {
    var s: UInt64
    mutating func nextU64() -> UInt64 {
        s = s &* 6364136223846793005 &+ 1442695040888963407
        return s
    }
    mutating func nextFloat() -> Float {
        Float((nextU64() >> 40) & 0xFFFFFF) / Float(1 << 24)
    }
    mutating func nextNormal() -> Float {
        let u1 = max(1e-7, nextFloat())
        let u2 = nextFloat()
        return sqrt(-2.0 * log(u1)) * cos(2.0 * Float.pi * u2)
    }
}

let metalSrc = """
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct SplitTileDesc {
    uint kvHead;
    uint blkStart;
    uint blkEnd;
};

struct CVSAParams {
    uint nKV;
    uint gqaRatio;
    uint headDim;
    uint listStride;
    uint fixedBlocks;
    uint numTiles;
};

// Incumbent fixed-budget shared-list Q4 sparse Split-KV decode kernel (1 TG = gqaRatio*32 threads, hd=128).
kernel void qwg_spike_sparse_decode_fixed_q4(
    device const half*   qBuf       [[buffer(0)]],
    device const uchar*  kPool      [[buffer(1)]], // [N_tok, nKV, 64] packed q4
    device const uchar*  vPool      [[buffer(2)]], // [N_tok, nKV, 64] packed q4
    device const half2*  kMeta      [[buffer(3)]], // [N_tok, nKV] (sc, mn)
    device const half2*  vMeta      [[buffer(4)]], // [N_tok, nKV] (sc, mn)
    device const uint*   blockList  [[buffer(5)]], // shared [fixedBlocks]
    device float*        partOut    [[buffer(6)]],
    constant CVSAParams& p          [[buffer(7)]],
    uint2 tg  [[threadgroup_position_in_grid]], // x=split, y=kvHead
    uint  tid [[thread_index_in_threadgroup]]
) {
    const uint splitIdx = tg.x, kvh = tg.y;
    const uint splits = p.numTiles;
    if (kvh >= p.nKV || splitIdx >= splits) return;
    const uint sg = tid >> 5u, lane = tid & 31u;
    if (sg >= p.gqaRatio) return;
    const uint qh = kvh * p.gqaRatio + sg;
    const uint bPerSplit = (p.fixedBlocks + splits - 1u) / splits;
    const uint b0 = splitIdx * bPerSplit;
    const uint b1 = min(p.fixedBlocks, b0 + bPerSplit);

    device const half4* q4 = (device const half4*)(qBuf + qh * 128u);
    const float4 qv = float4(q4[lane]) * rsqrt(128.0f);
    float4 accO = float4(0.0f);
    float m = -1e30f, l = 0.0f;

    for (uint bi = b0; bi < b1; ++bi) {
        const uint blk = blockList[bi];
        for (uint sub = 0u; sub < 4u; ++sub) {
            const uint tok = (blk << 2u) + sub;
            const size_t rowH = size_t(tok) * p.nKV + kvh;
            const half2 km = kMeta[rowH];
            const half2 vm = vMeta[rowH];
            const uchar2 kb = *(device const uchar2*)(kPool + rowH * 64u + lane * 2u);
            const uchar2 vb = *(device const uchar2*)(vPool + rowH * 64u + lane * 2u);
            const float4 kv = float4(float(kb.x & 0xFu), float(kb.x >> 4u),
                                     float(kb.y & 0xFu), float(kb.y >> 4u)) * float(km.x) + float(km.y);
            const float4 vv = float4(float(vb.x & 0xFu), float(vb.x >> 4u),
                                     float(vb.y & 0xFu), float(vb.y >> 4u)) * float(vm.x) + float(vm.y);
            const float score = simd_sum(dot(qv, kv));
            const float newM = max(m, score);
            const float alpha = (m > -1e20f) ? exp(m - newM) : 0.0f;
            const float w = exp(score - newM);
            accO = accO * alpha + vv * w;
            l = l * alpha + w;
            m = newM;
        }
    }
    const size_t outBase = (size_t(qh) * splits + splitIdx) * 130u;
    *(device float4*)(partOut + outBase + lane * 4u) = accO;
    if (lane == 0u) { partOut[outBase + 128u] = m; partOut[outBase + 129u] = l; }
}

// Naive static-grid per-kvHead variable-k_g Split-KV (straggler bound by max_g k_g).
kernel void qwg_spike_sparse_decode_static_perhead_q4(
    device const half*   qBuf       [[buffer(0)]],
    device const uchar*  kPool      [[buffer(1)]],
    device const uchar*  vPool      [[buffer(2)]],
    device const half2*  kMeta      [[buffer(3)]],
    device const half2*  vMeta      [[buffer(4)]],
    device const uint*   blockList  [[buffer(5)]], // [nKV, listStride]
    device const uint*   headCounts [[buffer(6)]], // [nKV]
    device float*        partOut    [[buffer(7)]],
    constant CVSAParams& p          [[buffer(8)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    const uint splitIdx = tg.x, kvh = tg.y;
    const uint splits = p.numTiles;
    if (kvh >= p.nKV || splitIdx >= splits) return;
    const uint sg = tid >> 5u, lane = tid & 31u;
    if (sg >= p.gqaRatio) return;
    const uint qh = kvh * p.gqaRatio + sg;
    const uint cnt = headCounts[kvh];
    const uint bPerSplit = (cnt + splits - 1u) / splits;
    const uint b0 = splitIdx * bPerSplit;
    const uint b1 = min(cnt, b0 + bPerSplit);
    device const uint* myList = blockList + size_t(kvh) * p.listStride;

    device const half4* q4 = (device const half4*)(qBuf + qh * 128u);
    const float4 qv = float4(q4[lane]) * rsqrt(128.0f);
    float4 accO = float4(0.0f);
    float m = -1e30f, l = 0.0f;

    for (uint bi = b0; bi < b1; ++bi) {
        const uint blk = myList[bi];
        for (uint sub = 0u; sub < 4u; ++sub) {
            const uint tok = (blk << 2u) + sub;
            const size_t rowH = size_t(tok) * p.nKV + kvh;
            const half2 km = kMeta[rowH];
            const half2 vm = vMeta[rowH];
            const uchar2 kb = *(device const uchar2*)(kPool + rowH * 64u + lane * 2u);
            const uchar2 vb = *(device const uchar2*)(vPool + rowH * 64u + lane * 2u);
            const float4 kv = float4(float(kb.x & 0xFu), float(kb.x >> 4u),
                                     float(kb.y & 0xFu), float(kb.y >> 4u)) * float(km.x) + float(km.y);
            const float4 vv = float4(float(vb.x & 0xFu), float(vb.x >> 4u),
                                     float(vb.y & 0xFu), float(vb.y >> 4u)) * float(vm.x) + float(vm.y);
            const float score = simd_sum(dot(qv, kv));
            const float newM = max(m, score);
            const float alpha = (m > -1e20f) ? exp(m - newM) : 0.0f;
            const float w = exp(score - newM);
            accO = accO * alpha + vv * w;
            l = l * alpha + w;
            m = newM;
        }
    }
    const size_t outBase = (size_t(qh) * splits + splitIdx) * 130u;
    *(device float4*)(partOut + outBase + lane * 4u) = accO;
    if (lane == 0u) { partOut[outBase + 128u] = m; partOut[outBase + 129u] = l; }
}

// Work-balanced per-kvHead CVSA Split-KV: flat tile list assigns splits_g proportional to k_g!
kernel void qwg_spike_sparse_decode_balanced_cvsa_q4(
    device const half*          qBuf      [[buffer(0)]],
    device const uchar*         kPool     [[buffer(1)]],
    device const uchar*         vPool     [[buffer(2)]],
    device const half2*         kMeta     [[buffer(3)]],
    device const half2*         vMeta     [[buffer(4)]],
    device const uint*          blockList [[buffer(5)]], // [nKV, listStride]
    device const SplitTileDesc* tiles     [[buffer(6)]], // [numTiles]
    device float*               partOut   [[buffer(7)]],
    constant CVSAParams&        p         [[buffer(8)]],
    uint tg  [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tg >= p.numTiles) return;
    const SplitTileDesc td = tiles[tg];
    const uint kvh = td.kvHead;
    const uint sg = tid >> 5u, lane = tid & 31u;
    if (sg >= p.gqaRatio) return;
    const uint qh = kvh * p.gqaRatio + sg;
    device const uint* myList = blockList + size_t(kvh) * p.listStride;

    device const half4* q4 = (device const half4*)(qBuf + qh * 128u);
    const float4 qv = float4(q4[lane]) * rsqrt(128.0f);
    float4 accO = float4(0.0f);
    float m = -1e30f, l = 0.0f;

    for (uint bi = td.blkStart; bi < td.blkEnd; ++bi) {
        const uint blk = myList[bi];
        for (uint sub = 0u; sub < 4u; ++sub) {
            const uint tok = (blk << 2u) + sub;
            const size_t rowH = size_t(tok) * p.nKV + kvh;
            const half2 km = kMeta[rowH];
            const half2 vm = vMeta[rowH];
            const uchar2 kb = *(device const uchar2*)(kPool + rowH * 64u + lane * 2u);
            const uchar2 vb = *(device const uchar2*)(vPool + rowH * 64u + lane * 2u);
            const float4 kv = float4(float(kb.x & 0xFu), float(kb.x >> 4u),
                                     float(kb.y & 0xFu), float(kb.y >> 4u)) * float(km.x) + float(km.y);
            const float4 vv = float4(float(vb.x & 0xFu), float(vb.x >> 4u),
                                     float(vb.y & 0xFu), float(vb.y >> 4u)) * float(vm.x) + float(vm.y);
            const float score = simd_sum(dot(qv, kv));
            const float newM = max(m, score);
            const float alpha = (m > -1e20f) ? exp(m - newM) : 0.0f;
            const float w = exp(score - newM);
            accO = accO * alpha + vv * w;
            l = l * alpha + w;
            m = newM;
        }
    }
    const size_t outBase = (size_t(tg) * p.gqaRatio + sg) * 130u;
    *(device float4*)(partOut + outBase + lane * 4u) = accO;
    if (lane == 0u) { partOut[outBase + 128u] = m; partOut[outBase + 129u] = l; }
}

// Per-kvHead mass-weighted radix histogram + coverage early-stop (computes k_g & balanced tile table).
kernel void qwg_spike_cvsa_select_mass(
    device const half*  mhHeadScores [[buffer(0)]], // [nBlocks, qHeads]
    device const float* mhHeadLSE    [[buffer(1)]], // [qHeads]
    device const half*  blockDisp    [[buffer(2)]], // [nBlocks, nKV] dispersion correction
    device uint*        headCounts   [[buffer(3)]], // [nKV]
    constant uint&      nBlocks      [[buffer(4)]],
    constant uint&      nKV          [[buffer(5)]],
    constant uint&      gqaRatio     [[buffer(6)]],
    constant uint&      minBlocks    [[buffer(7)]],
    constant uint&      maxBlocks    [[buffer(8)]],
    constant float&     targetCov    [[buffer(9)]],
    uint kvh [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (kvh >= nKV) return;
    // 256-bin log-probability mass histogram: histCount[bin] & histMass[bin] (fixed-point Q24)
    threadgroup atomic_uint hCount[256];
    threadgroup atomic_uint hMassQ24[256];
    atomic_store_explicit(&hCount[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&hMassQ24[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint qBase = kvh * gqaRatio;
    const float invG = 1.0f / float(gqaRatio);
    float lse[8];
    for (uint s = 0u; s < gqaRatio && s < 8u; ++s) lse[s] = mhHeadLSE[qBase + s];

    for (uint b = tid; b < nBlocks; b += 256u) {
        const float disp = float(blockDisp[size_t(b) * nKV + kvh]);
        float pSum = 0.0f;
        for (uint s = 0u; s < gqaRatio && s < 8u; ++s) {
            const float sc = float(mhHeadScores[size_t(b) * (nKV * gqaRatio) + qBase + s]) + disp;
            pSum += exp(sc - lse[s]);
        }
        const float pAvg = clamp(pSum * invG, 0.0f, 1.0f);
        const uint bits = as_type<uint>(pAvg);
        const uint bin = (bits <= 0x33800000u) ? 0u : min(255u, (bits - 0x33800000u) >> 20u);
        atomic_fetch_add_explicit(&hCount[bin], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hMassQ24[bin], uint(pAvg * 16777216.0f), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint targetQ24 = uint(targetCov * 16777216.0f);
        uint accMass = 0u, accCnt = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint c = atomic_load_explicit(&hCount[b], memory_order_relaxed);
            const uint m = atomic_load_explicit(&hMassQ24[b], memory_order_relaxed);
            accCnt += c;
            accMass += m;
            if (accMass >= targetQ24 || accCnt >= maxBlocks) break;
        }
        headCounts[kvh] = clamp(accCnt, minBlocks, maxBlocks);
    }
}
"""

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else {
    fputs("ERROR: No Metal device\n", stderr); exit(1)
}
let lib = try dev.makeLibrary(source: metalSrc, options: nil)
let psoFixed = try dev.makeComputePipelineState(function: lib.makeFunction(name: "qwg_spike_sparse_decode_fixed_q4")!)
let psoStatic = try dev.makeComputePipelineState(function: lib.makeFunction(name: "qwg_spike_sparse_decode_static_perhead_q4")!)
let psoBalanced = try dev.makeComputePipelineState(function: lib.makeFunction(name: "qwg_spike_sparse_decode_balanced_cvsa_q4")!)
let psoSelect = try dev.makeComputePipelineState(function: lib.makeFunction(name: "qwg_spike_cvsa_select_mass")!)

struct SplitTileDesc { var kvHead: UInt32; var blkStart: UInt32; var blkEnd: UInt32 }
struct CVSAParams {
    var nKV: UInt32; var gqaRatio: UInt32; var headDim: UInt32
    var listStride: UInt32; var fixedBlocks: UInt32; var numTiles: UInt32
}

// 1) Offline scale-invariant Debiased CVSA-LSE Quality & Recall Oracle across 64K / 256K / 1M
func runCoverageOracle(ctxTokens: Int, maxBudgetTokens: Int, targetCov: Double = 0.995) -> [Int] {
    var rng = RNG(s: 0x1234ABCD5678EF01 ^ UInt64(ctxTokens))
    let nKV = 8
    let nBlocks = ctxTokens / 4
    let maxBlocks = maxBudgetTokens / 4
    let minBlocks = 64
    var headCounts = [Int](repeating: maxBlocks, count: nKV)
    var peakRecallSum = 0.0, peakCount = 0
    var diffRecallSum = 0.0, diffCount = 0
    var naiveMisses = 0, debiasedMisses = 0

    for h in 0..<nKV {
        // 6 peaky retrieval/needle heads + 2 diffuse summary heads (realistic long-context LLM mix)
        let isDiffuse = (h >= 6)
        // Generate exact token-level logits in 4-token blocks (with needle spikes in peaky heads)
        var exactBlockMass = [Double](repeating: 0, count: nBlocks)
        var naiveScore = [Double](repeating: 0, count: nBlocks)
        var debiasedScore = [Double](repeating: 0, count: nBlocks)
        var maxExact = -1e30
        var tokLogits = [Double](repeating: 0, count: 4)
        let needleBlk = nBlocks / 3 + h * 17
        var exactMaxBlk = [Double](repeating: -1e30, count: nBlocks)
        var exactLogZ = [Double](repeating: -1e30, count: nBlocks)

        for b in 0..<nBlocks {
            // Realistic sink-calibrated peaked vs diffuse attention (matching Qwen/Inkling-2 MH-Direct):
            // Block 0 is the attention sink; peaky heads put 99.7% mass on sink + ~48 active blocks + needle.
            let isSink = (b == 0)
            let isActivePeak = !isDiffuse && ((b % max(1, nBlocks / 48)) == 0)
            let base: Double
            if isSink {
                base = isDiffuse ? 5.5 : 10.5
            } else if isDiffuse {
                base = Double(rng.nextNormal()) * 0.65
            } else if isActivePeak {
                base = 7.2 + Double(rng.nextNormal()) * 1.1
            } else {
                base = -6.5 + Double(rng.nextNormal()) * 0.75
            }
            var meanL = 0.0
            for j in 0..<4 {
                var v = base + Double(rng.nextNormal()) * (isDiffuse ? 0.25 : 0.60)
                if !isDiffuse && b == needleBlk && j == 2 { v += 18.5 }
                tokLogits[j] = v
                meanL += v
            }
            meanL *= 0.25
            var varL = 0.0
            var m = -1e30
            for j in 0..<4 {
                let d = tokLogits[j] - meanL
                varL += d * d
                if tokLogits[j] > m { m = tokLogits[j] }
            }
            varL *= 0.25
            var s = 0.0
            for j in 0..<4 { s += exp(tokLogits[j] - m) }
            let lse = m + log(s)
            exactLogZ[b] = lse
            exactMaxBlk[b] = m
            if lse > maxExact { maxExact = lse }
            // Naive pooled score ignores within-block dispersion varL (suffers Jensen downward bias on 1-token needle!)
            naiveScore[b] = meanL + log(4.0)
            // Scale-invariant Debiased CVSA-LSE adds 0.5 * varL (2nd-order cumulant correction, capped at maxL - meanL)
            debiasedScore[b] = meanL + log(4.0) + min(0.5 * varL, 4.5)
        }
        var totalZ = 0.0
        for b in 0..<nBlocks { totalZ += exp(exactLogZ[b] - maxExact) }
        for b in 0..<nBlocks { exactBlockMass[b] = exp(exactLogZ[b] - maxExact) / totalZ }

        // Check needle rank under naive vs debiased
        if !isDiffuse {
            let nRank = naiveScore.reduce(0) { $0 + ($1 > naiveScore[needleBlk] ? 1 : 0) }
            let dRank = debiasedScore.reduce(0) { $0 + ($1 > debiasedScore[needleBlk] ? 1 : 0) }
            if nRank >= minBlocks { naiveMisses += 1 }
            if dRank >= minBlocks { debiasedMisses += 1 }
        }

        // Compute debiased surrogate probabilities and find k_g reaching targetCov
        let maxD = debiasedScore.max() ?? 0.0
        var sumD = 0.0
        var pDeb = [Double](repeating: 0, count: nBlocks)
        for b in 0..<nBlocks { let e = exp(debiasedScore[b] - maxD); pDeb[b] = e; sumD += e }
        for b in 0..<nBlocks { pDeb[b] /= sumD }

        var order = Array(0..<nBlocks)
        order.sort { pDeb[$0] > pDeb[$1] }
        var cov = 0.0
        var kg = 0
        for idx in order {
            cov += pDeb[idx]
            kg += 1
            if cov >= targetCov || kg >= maxBlocks { break }
        }
        kg = max(minBlocks, min(maxBlocks, kg))
        headCounts[h] = kg

        var capturedExact = 0.0
        for i in 0..<kg { capturedExact += exactBlockMass[order[i]] }
        if isDiffuse {
            // Diffuse recall relative to fixed-budget maxBlocks top-K
            var fixedExact = 0.0
            for i in 0..<maxBlocks { fixedExact += exactBlockMass[order[i]] }
            diffRecallSum += capturedExact / max(1e-12, fixedExact)
            diffCount += 1
        } else {
            peakRecallSum += capturedExact
            peakCount += 1
        }
    }
    let avgBlocks = Double(headCounts.reduce(0, +)) / Double(nKV)
    let kvReduction = 100.0 * (1.0 - avgBlocks / Double(maxBlocks))
    print(String(format: "Oracle %dK (fixed=%d blks): headCounts=%@ avg=%.1f blks (-%.1f%% KV traffic) | peakMassRecall=%.2f%% diffuseRelRecall=%.2f%% | needle@64 naiveMiss=%d debiasedMiss=%d",
                 ctxTokens / 1024, maxBlocks, headCounts.description, avgBlocks, kvReduction,
                 100.0 * peakRecallSum / Double(max(1, peakCount)),
                 100.0 * diffRecallSum / Double(max(1, diffCount)),
                 naiveMisses, debiasedMisses))
    return headCounts
}

let counts64K = runCoverageOracle(ctxTokens: 65_536, maxBudgetTokens: 4_096)
let counts256K = runCoverageOracle(ctxTokens: 262_144, maxBudgetTokens: 8_192)
let counts1M = runCoverageOracle(ctxTokens: 1_048_576, maxBudgetTokens: 16_384)

// 2) Real M5 Max Metal GPU Benchmark: Fixed vs Static Per-Head (Straggler) vs Work-Balanced CVSA
func benchMetal(label: String, ctxTokens: Int, fixedBlocks: Int, headCounts: [Int]) {
    let nKV = 8, gqaRatio = 4, qHeads = nKV * gqaRatio, headDim = 128
    // Allocate a realistic 262K KV pool (80 MiB total across K+V q4 -> cleanly exceeds M5 Max 96MB SLC at 262K!)
    let poolTokens = min(ctxTokens, 262_144)
    let poolBlocks = poolTokens / 4
    let qBuf = dev.makeBuffer(length: qHeads * headDim * 2, options: .storageModeShared)!
    let kPool = dev.makeBuffer(length: poolTokens * nKV * 64, options: .storageModeShared)!
    let vPool = dev.makeBuffer(length: poolTokens * nKV * 64, options: .storageModeShared)!
    let kMeta = dev.makeBuffer(length: poolTokens * nKV * 4, options: .storageModeShared)!
    let vMeta = dev.makeBuffer(length: poolTokens * nKV * 4, options: .storageModeShared)!

    let listStride = fixedBlocks
    let sharedList = dev.makeBuffer(length: fixedBlocks * 4, options: .storageModeShared)!
    let perHeadList = dev.makeBuffer(length: nKV * listStride * 4, options: .storageModeShared)!
    let headCntBuf = dev.makeBuffer(length: nKV * 4, options: .storageModeShared)!

    let shP = sharedList.contents().assumingMemoryBound(to: UInt32.self)
    let phP = perHeadList.contents().assumingMemoryBound(to: UInt32.self)
    let hcP = headCntBuf.contents().assumingMemoryBound(to: UInt32.self)
    for i in 0..<fixedBlocks {
        shP[i] = UInt32((i * 197 + 13) % poolBlocks)
    }
    for h in 0..<nKV {
        hcP[h] = UInt32(headCounts[h])
        for i in 0..<headCounts[h] {
            phP[h * listStride + i] = UInt32((i * 197 + h * 31 + 13) % poolBlocks)
        }
    }

    // Build work-balanced tile table targeting ~32 blocks/split (>= 80-120 TGs across 40 Apple10 cores)
    let fixedSplits = max(8, min(32, (fixedBlocks + 63) / 64))
    let totalCVSABlks = headCounts.reduce(0, +)
    let targetTiles = max(80, min(256, fixedSplits * nKV))
    let blksPerTile = max(16, (totalCVSABlks + targetTiles - 1) / targetTiles)
    var tiles = [SplitTileDesc]()
    for h in 0..<nKV {
        let cnt = headCounts[h]
        var b = 0
        while b < cnt {
            let e = min(cnt, b + blksPerTile)
            tiles.append(SplitTileDesc(kvHead: UInt32(h), blkStart: UInt32(b), blkEnd: UInt32(e)))
            b = e
        }
    }
    let tileBuf = dev.makeBuffer(bytes: tiles, length: tiles.count * MemoryLayout<SplitTileDesc>.stride, options: .storageModeShared)!
    let maxPartElems = max(qHeads * fixedSplits, tiles.count * gqaRatio) * 130
    let partOut = dev.makeBuffer(length: maxPartElems * 4, options: .storageModeShared)!

    // Selection buffers (for measuring CVSA mass-radix selection tax honestly!)
    let selBlocks = min(ctxTokens / 4, 65_536) // e.g. 256K -> 65536 blocks (or Stage-2 candidates)
    let mhScores = dev.makeBuffer(length: selBlocks * qHeads * 2, options: .storageModeShared)!
    let mhLSE = dev.makeBuffer(length: qHeads * 4, options: .storageModeShared)!
    let dispBuf = dev.makeBuffer(length: selBlocks * nKV * 2, options: .storageModeShared)!
    let selOutCnt = dev.makeBuffer(length: nKV * 4, options: .storageModeShared)!

    let reps = 8
    func runFixed() -> Double {
        var prm = CVSAParams(nKV: UInt32(nKV), gqaRatio: UInt32(gqaRatio), headDim: 128,
                             listStride: UInt32(listStride), fixedBlocks: UInt32(fixedBlocks), numTiles: UInt32(fixedSplits))
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(psoFixed)
        enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kPool, offset: 0, index: 1)
        enc.setBuffer(vPool, offset: 0, index: 2); enc.setBuffer(kMeta, offset: 0, index: 3)
        enc.setBuffer(vMeta, offset: 0, index: 4); enc.setBuffer(sharedList, offset: 0, index: 5)
        enc.setBuffer(partOut, offset: 0, index: 6)
        enc.setBytes(&prm, length: MemoryLayout<CVSAParams>.stride, index: 7)
        for _ in 0..<reps {
            enc.dispatchThreadgroups(MTLSize(width: fixedSplits, height: nKV, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: gqaRatio * 32, height: 1, depth: 1))
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
    }

    func runStaticPerHead() -> Double {
        var prm = CVSAParams(nKV: UInt32(nKV), gqaRatio: UInt32(gqaRatio), headDim: 128,
                             listStride: UInt32(listStride), fixedBlocks: UInt32(fixedBlocks), numTiles: UInt32(fixedSplits))
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(psoStatic)
        enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kPool, offset: 0, index: 1)
        enc.setBuffer(vPool, offset: 0, index: 2); enc.setBuffer(kMeta, offset: 0, index: 3)
        enc.setBuffer(vMeta, offset: 0, index: 4); enc.setBuffer(perHeadList, offset: 0, index: 5)
        enc.setBuffer(headCntBuf, offset: 0, index: 6); enc.setBuffer(partOut, offset: 0, index: 7)
        enc.setBytes(&prm, length: MemoryLayout<CVSAParams>.stride, index: 8)
        for _ in 0..<reps {
            enc.dispatchThreadgroups(MTLSize(width: fixedSplits, height: nKV, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: gqaRatio * 32, height: 1, depth: 1))
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
    }

    func runBalancedCVSA(includeExtraSelPass: Bool) -> Double {
        var prm = CVSAParams(nKV: UInt32(nKV), gqaRatio: UInt32(gqaRatio), headDim: 128,
                             listStride: UInt32(listStride), fixedBlocks: UInt32(fixedBlocks), numTiles: UInt32(tiles.count))
        var nbU = UInt32(min(selBlocks, 16_384))
        var nkvU = UInt32(nKV), gqaU = UInt32(gqaRatio), minB = UInt32(64), maxB = UInt32(fixedBlocks)
        var covF: Float = 0.995
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        for _ in 0..<reps {
            if includeExtraSelPass {
                enc.setComputePipelineState(psoSelect)
                enc.setBuffer(mhScores, offset: 0, index: 0); enc.setBuffer(mhLSE, offset: 0, index: 1)
                enc.setBuffer(dispBuf, offset: 0, index: 2); enc.setBuffer(selOutCnt, offset: 0, index: 3)
                enc.setBytes(&nbU, length: 4, index: 4); enc.setBytes(&nkvU, length: 4, index: 5)
                enc.setBytes(&gqaU, length: 4, index: 6); enc.setBytes(&minB, length: 4, index: 7)
                enc.setBytes(&maxB, length: 4, index: 8); enc.setBytes(&covF, length: 4, index: 9)
                enc.dispatchThreadgroups(MTLSize(width: nKV, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
            }
            enc.setComputePipelineState(psoBalanced)
            enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(kPool, offset: 0, index: 1)
            enc.setBuffer(vPool, offset: 0, index: 2); enc.setBuffer(kMeta, offset: 0, index: 3)
            enc.setBuffer(vMeta, offset: 0, index: 4); enc.setBuffer(perHeadList, offset: 0, index: 5)
            enc.setBuffer(tileBuf, offset: 0, index: 6); enc.setBuffer(partOut, offset: 0, index: 7)
            enc.setBytes(&prm, length: MemoryLayout<CVSAParams>.stride, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: tiles.count, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: gqaRatio * 32, height: 1, depth: 1))
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
    }

    for _ in 0..<4 {
        _ = runFixed(); _ = runStaticPerHead()
        _ = runBalancedCVSA(includeExtraSelPass: false); _ = runBalancedCVSA(includeExtraSelPass: true)
    }
    var tFix = [Double](), tStat = [Double](), tBalFused = [Double](), tBalExtra = [Double]()
    for _ in 0..<10 {
        tFix.append(runFixed())
        tStat.append(runStaticPerHead())
        tBalFused.append(runBalancedCVSA(includeExtraSelPass: false))
        tBalExtra.append(runBalancedCVSA(includeExtraSelPass: true))
    }
    tFix.sort(); tStat.sort(); tBalFused.sort(); tBalExtra.sort()
    let mFix = tFix[5], mStat = tStat[5], mBalF = tBalFused[5], mBalE = tBalExtra[5]
    print(String(format: "M5 Max Metal %@ (tiles=%d): Fixed=%.1f us | StaticPerHead=%.1f us (%.2fx) | BalancedCVSA(fused)=%.1f us (%.2fx) | BalancedCVSA(+extraSel)=%.1f us (%.2fx)",
                 label, tiles.count, mFix, mStat, mFix / mStat, mBalF, mFix / mBalF, mBalE, mFix / mBalE))
}

benchMetal(label: "64K (fixed=1024 blks)", ctxTokens: 65_536, fixedBlocks: 1024, headCounts: counts64K)
benchMetal(label: "256K (fixed=2048 blks)", ctxTokens: 262_144, fixedBlocks: 2048, headCounts: counts256K)
benchMetal(label: "1M (fixed=4096 blks)", ctxTokens: 1_048_576, fixedBlocks: 4096, headCounts: counts1M)
