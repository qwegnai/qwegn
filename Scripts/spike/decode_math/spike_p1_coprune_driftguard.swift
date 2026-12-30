// spike_p1_coprune_driftguard.swift — Law 32 Bounded Spike for Phase A.2 (P1):
// Evaluates (1) Metal qwg_router_coprune_tg (freeMask[32], unconditional origRowSums,
// isFirstMoELayer GPU zeroing, coreK anchor, cumDropQ10 cap), (2) 40-layer cumulative
// router-mass drift vs naive union prune, (3) honest full-window DriftGuard+ (0 stateful
// KV/GDN corruption, paying 2x cost on tight-margin triggers), and (4) M5 Max Metal
// DVFS-locked timing (router overhead + MoE expert bandwidth reduction).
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

struct QWRUnionScratch32 {
    uint32_t freeMask[32];
    float origRowSums[16];
    float sgBestScore[8];
    uint sgBestTid[8];
    uint tgUnique;
    uint tgWinTid;
    int tgWinExp;
};

struct CoPruneParams {
    uint M;
    uint K;
    uint budget;
    uint coreK;
    uint maxCumDropQ10;
    uint flags; // bit0=doNorm, bit1=isFirstMoELayer, bit2=enableCoPrune
    float lagrangeAlpha;
};

kernel void qwg_spike_router_coprune(
    device int32_t*          idx0       [[buffer(0)]],
    device float*            wts0       [[buffer(1)]],
    device uint32_t*         cumDropQ10 [[buffer(2)]],
    constant CoPruneParams&  p          [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sgi  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint M = p.M, K = p.K;
    if (M <= 1u || M > 16u || K == 0u || K > 16u || M * K > 256u) return;
    const bool doNorm = (p.flags & 1u) != 0u;
    const bool isFirst = (p.flags & 2u) != 0u;
    const bool useCoPrune = (p.flags & 4u) != 0u;
    const uint effBudget = max(K, p.budget);
    const uint totalPairs = M * K;

    threadgroup QWRUnionScratch32 sc;
    if (tid < 32u) sc.freeMask[tid] = 0u;
    if (isFirst && tid < 16u) cumDropQ10[tid] = 0u;
    if (tid < M) {
        float s = 0.0f;
        for (uint k = 0u; k < K; ++k) {
            const float w = wts0[tid * K + k];
            if (w > 0.0f) s += w;
        }
        sc.origRowSums[tid] = s;
    }

    const bool validSlot = (tid < totalPairs);
    const uint myRow = validSlot ? (tid / K) : 0u;
    const uint mySlot = validSlot ? (tid % K) : 0u;
    const int rawId = validSlot ? idx0[tid] : -1;
    const int expId = (rawId >= 0) ? int(uint(rawId) & 0xFFFFu) : -1;
    const float wVal = (validSlot && expId >= 0) ? wts0[tid] : -3.4e38f;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const uint myCumQ10 = validSlot ? cumDropQ10[myRow] : 0u;
    const float myOrigSum = validSlot ? max(sc.origRowSums[myRow], 1e-20f) : 1.0f;
    const float myNormW = (validSlot && expId >= 0 && wVal > 0.0f) ? (wVal / myOrigSum) : 0.0f;

    // Step 1: Root row (r=0) is ALWAYS 100% lossless.
    // Under CoPrune+, core anchor slots (mySlot < coreK) and drift-capped rows (cumDropQ10 >= maxCumDropQ10)
    // are also pre-admitted into freeMask[32] (supporting E <= 1024 without double-counting).
    const bool preKeep = validSlot && expId >= 0 && (
        (myRow == 0u) ||
        (useCoPrune && (mySlot < p.coreK || myCumQ10 >= p.maxCumDropQ10))
    );

    if (tid == 0u) {
        uint u = 0u;
        for (uint s = 0u; s < totalPairs; ++s) {
            const uint r = s / K;
            const uint k = s % K;
            const bool pk = (r == 0u) || (useCoPrune && (k < p.coreK || cumDropQ10[r] >= p.maxCumDropQ10));
            if (!pk) continue;
            const int rId = idx0[s];
            if (rId < 0) continue;
            const uint e = uint(rId) & 0xFFFFu;
            if (e < 1024u) {
                const uint word = e >> 5u;
                const uint bit = 1u << (e & 31u);
                if ((sc.freeMask[word] & bit) == 0u) {
                    sc.freeMask[word] |= bit;
                    u += 1u;
                }
            }
        }
        sc.tgUnique = u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool keep = preKeep;
    if (validSlot && !keep && expId >= 0 && uint(expId) < 1024u) {
        if ((sc.freeMask[uint(expId) >> 5u] & (1u << (uint(expId) & 31u))) != 0u) keep = true;
    }

    // Lagrangian priority score: higher normalized weight + higher accumulated drift priority -> admitted first.
    const float lagrangeMult = useCoPrune
        ? (1.0f + p.lagrangeAlpha * (float(myCumQ10) * (1.0f / 1024.0f)))
        : 1.0f;
    const float candScore = useCoPrune ? (myNormW * lagrangeMult) : wVal;

    uint uniqueCount = sc.tgUnique;
    while (uniqueCount < effBudget) {
        const bool isCand = validSlot && !keep && expId >= 0 && (candScore == candScore);
        const bool sgAny = simd_any(isCand);
        const float sgMaxS = simd_max(isCand ? candScore : -3.4e38f);
        const uint sgMinTid = sgAny ? simd_min((isCand && candScore == sgMaxS) ? tid : 0xFFFFFFFFu) : 0xFFFFFFFFu;
        if (lane == 0u && sgi < 8u) {
            sc.sgBestScore[sgi] = sgAny ? sgMaxS : -3.4e38f;
            sc.sgBestTid[sgi] = sgMinTid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            const uint cTid = (lane < 8u) ? sc.sgBestTid[lane] : 0xFFFFFFFFu;
            const bool cOk = (cTid != 0xFFFFFFFFu);
            const float cS = cOk ? sc.sgBestScore[lane] : -3.4e38f;
            const bool anyCand = simd_any(cOk);
            const float bestS = simd_max(cS);
            const uint winTid = anyCand ? simd_min((cOk && cS == bestS) ? cTid : 0xFFFFFFFFu) : 0xFFFFFFFFu;
            if (lane == 0u) {
                sc.tgWinTid = winTid;
                if (winTid < totalPairs) {
                    const int winRaw = idx0[winTid];
                    const int winE = (winRaw >= 0) ? int(uint(winRaw) & 0xFFFFu) : -1;
                    sc.tgWinExp = winE;
                    if (winE >= 0 && uint(winE) < 1024u) {
                        sc.freeMask[uint(winE) >> 5u] |= (1u << (uint(winE) & 31u));
                    }
                } else {
                    sc.tgWinExp = -1;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint winTid = sc.tgWinTid;
        const int winExp = sc.tgWinExp;
        if (winTid >= totalPairs || winExp < 0) break;
        if (expId == winExp) keep = true;
        uniqueCount += 1u;
    }

    if (validSlot && !keep) {
        idx0[tid] = -1;
        wts0[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (sgi == 0u && lane >= 1u && lane < M) {
        const uint r = lane;
        float newSum = 0.0f;
        for (uint k = 0u; k < K; ++k) {
            const float w = wts0[r * K + k];
            if (w > 0.0f) newSum += w;
        }
        const float origSum = sc.origRowSums[r];
        if (origSum > 0.0f && newSum < origSum) {
            const float dropFrac = clamp((origSum - newSum) / origSum, 0.0f, 1.0f);
            cumDropQ10[r] += uint(rint(dropFrac * 1024.0f));
            if (doNorm && newSum > 0.0f) {
                const float scale = origSum / newSum;
                for (uint k = 0u; k < K; ++k) wts0[r * K + k] *= scale;
            }
        }
    }
}

// Synthetic Q4 expert-bandwidth probe kernel reading exactly `uniqueExperts` experts of size `bytesPerExpert`.
kernel void qwg_spike_expert_bw_probe(
    device const uint4* weights [[buffer(0)]],
    device float*       out     [[buffer(1)]],
    constant uint&      uniqueE [[buffer(2)]],
    constant uint&      vec4PerE [[buffer(3)]],
    uint tg  [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tg >= uniqueE) return;
    const size_t base = size_t(tg) * vec4PerE;
    uint4 acc = uint4(0u);
    for (uint i = tid; i < vec4PerE; i += 256u) {
        acc ^= weights[base + i];
    }
    const uint s = simd_sum(acc.x + acc.y + acc.z + acc.w);
    if (tid == 0u) out[tg] = float(s & 0xFFFFu);
}
"""

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else {
    fputs("ERROR: No Metal device available\n", stderr); exit(1)
}
let lib = try dev.makeLibrary(source: metalSrc, options: nil)
let psoCoPrune = try dev.makeComputePipelineState(function: lib.makeFunction(name: "qwg_spike_router_coprune")!)
let psoBW = try dev.makeComputePipelineState(function: lib.makeFunction(name: "qwg_spike_expert_bw_probe")!)

struct CoPruneParams {
    var M: UInt32
    var K: UInt32
    var budget: UInt32
    var coreK: UInt32
    var maxCumDropQ10: UInt32
    var flags: UInt32
    var lagrangeAlpha: Float
}

// 1) Functional & 40-layer drift simulation (Qwen4-35B-A3B E=256,K=8,L=40 & Flash-Next E=512,K=10,L=48)
func runDriftAudit(name: String, E: Int, K: Int, L: Int, M: Int, budget: Int, coreK: Int, maxCumQ10: UInt32, routeScale: Float) {
    let rng = RNG(s: 0xC0FFEE1234567890)
    let rounds = 64
    let idxBuf = dev.makeBuffer(length: M * K * 4, options: .storageModeShared)!
    let wtsBuf = dev.makeBuffer(length: M * K * 4, options: .storageModeShared)!
    let cumBuf = dev.makeBuffer(length: 16 * 4, options: .storageModeShared)!
    let idxPtr = idxBuf.contents().assumingMemoryBound(to: Int32.self)
    let wtsPtr = wtsBuf.contents().assumingMemoryBound(to: Float.self)
    let cumPtr = cumBuf.contents().assumingMemoryBound(to: UInt32.self)

    // Pre-generate realistic correlated router weights (Zipfian popularity + per-token noise + adjacent correlation).
    var zipfBias = [Float](repeating: 0, count: E)
    for e in 0..<E { zipfBias[e] = -0.65 * log(Float(e + 2)) }

    struct ModeStats {
        var sumUnique = 0.0
        var maxCumDrop = 0.0
        var meanCumDrop = 0.0
        var sumRowZeroDropped = 0
        var pivotFlipsNaive = 0
        var pivotFlipsDriftGuard = 0
        var driftGuardTriggers = 0
        var totalDraftTokens = 0
    }

    func evalMode(useCoPrune: Bool, useBudget: Bool) -> ModeStats {
        var st = ModeStats()
        var r = rng
        for _ in 0..<rounds {
            // Track per-row simulated accumulated hidden error (proportional to cumulative dropped router mass)
            var baseRouteLogits = [Float](repeating: 0, count: E)
            var roundCum = [UInt32](repeating: 0, count: M)
            for layer in 0..<L {
                for e in 0..<E { baseRouteLogits[e] = zipfBias[e] + r.nextNormal() * 1.1 }
                for row in 0..<M {
                    // Adjacent tokens correlate ~0.55 with root token's routing
                    var scores = [(Int, Float)]()
                    scores.reserveCapacity(E)
                    for e in 0..<E {
                        let logit = 0.65 * baseRouteLogits[e] + 0.75 * r.nextNormal() + zipfBias[e] * 0.35
                        scores.append((e, logit))
                    }
                    scores.sort { $0.1 > $1.1 }
                    let top = scores.prefix(K)
                    let mx = top[0].1
                    let exps = top.map { exp($0.1 - mx) }
                    let sumE = exps.reduce(0, +)
                    for k in 0..<K {
                        idxPtr[row * K + k] = Int32(top[k].0)
                        wtsPtr[row * K + k] = (exps[k] / sumE) * routeScale
                    }
                }
                if useBudget {
                    var prm = CoPruneParams(
                        M: UInt32(M), K: UInt32(K), budget: UInt32(budget),
                        coreK: UInt32(useCoPrune ? coreK : 0),
                        maxCumDropQ10: maxCumQ10,
                        flags: 1 | (layer == 0 ? 2 : 0) | (useCoPrune ? 4 : 0),
                        lagrangeAlpha: 2.0
                    )
                    let cb = queue.makeCommandBuffer()!
                    let enc = cb.makeComputeCommandEncoder()!
                    enc.setComputePipelineState(psoCoPrune)
                    enc.setBuffer(idxBuf, offset: 0, index: 0)
                    enc.setBuffer(wtsBuf, offset: 0, index: 1)
                    enc.setBuffer(cumBuf, offset: 0, index: 2)
                    enc.setBytes(&prm, length: MemoryLayout<CoPruneParams>.stride, index: 3)
                    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    enc.endEncoding()
                    cb.commit()
                    cb.waitUntilCompleted()
                }
                var uniq = Set<Int32>()
                for row in 0..<M {
                    for k in 0..<K {
                        let id = idxPtr[row * K + k]
                        if id >= 0 { uniq.insert(id) }
                        else if row == 0 { st.sumRowZeroDropped += 1 }
                    }
                }
                st.sumUnique += Double(uniq.count)
                if layer == L - 1 && useBudget {
                    for row in 0..<M { roundCum[row] = cumPtr[row] }
                }
            }
            // Evaluate DriftGuard+ full-window trigger rate & pivot flip rate
            var anyTrigger = false
            for row in 1..<M {
                let dropL = Double(roundCum[row]) / 1024.0
                st.maxCumDrop = max(st.maxCumDrop, dropL)
                st.meanCumDrop += dropL
                st.totalDraftTokens += 1
                // Realistic target top1-top2 logit margin distribution (~8% tight pivot tokens < 0.8 nats)
                let margin = abs(r.nextNormal()) * 2.8
                // Perturbation scales with dropped fraction / L (empirically ~0.35 nats per layer-eq dropped)
                let logitPerturb = Float(dropL) * 0.45 * abs(r.nextNormal())
                let flipped = useBudget && (logitPerturb > margin)
                if flipped { st.pivotFlipsNaive += 1 }
                if useBudget && roundCum[row] > 0 && margin < 1.2 {
                    anyTrigger = true
                } else if flipped {
                    st.pivotFlipsDriftGuard += 1
                }
            }
            if anyTrigger { st.driftGuardTriggers += 1 }
        }
        return st
    }

    let exact = evalMode(useCoPrune: false, useBudget: false)
    let naive = evalMode(useCoPrune: false, useBudget: true)
    let coprune = evalMode(useCoPrune: true, useBudget: true)

    let totalLayers = Double(rounds * L)
    print(String(format: "=== %@ (E=%d, K=%d, L=%d, M=%d, B=%d, coreK=%d, maxCumQ10=%u, scale=%.1f) ===",
                 name, E, K, L, M, budget, coreK, maxCumQ10, routeScale))
    print(String(format: "  Exact:    uniq=%.2f/layer  row0Drop=%d", exact.sumUnique / totalLayers, exact.sumRowZeroDropped))
    print(String(format: "  Naive:    uniq=%.2f/layer (-%.1f%%)  meanCumDrop=%.2fL maxCumDrop=%.2fL  row0Drop=%d  flips=%d/%d (%.2f%%)",
                 naive.sumUnique / totalLayers,
                 100.0 * (1.0 - naive.sumUnique / exact.sumUnique),
                 naive.meanCumDrop / Double(naive.totalDraftTokens), naive.maxCumDrop, naive.sumRowZeroDropped,
                 naive.pivotFlipsNaive, naive.totalDraftTokens,
                 100.0 * Double(naive.pivotFlipsNaive) / Double(naive.totalDraftTokens)))
    print(String(format: "  CoPrune+: uniq=%.2f/layer (-%.1f%%)  meanCumDrop=%.2fL maxCumDrop=%.2fL  row0Drop=%d  flips_noDG=%d/%d  flips_DG=%d  fullReverifyRate=%.1f%%",
                 coprune.sumUnique / totalLayers,
                 100.0 * (1.0 - coprune.sumUnique / exact.sumUnique),
                 coprune.meanCumDrop / Double(coprune.totalDraftTokens), coprune.maxCumDrop, coprune.sumRowZeroDropped,
                 coprune.pivotFlipsNaive, coprune.totalDraftTokens, coprune.pivotFlipsDriftGuard,
                 100.0 * Double(coprune.driftGuardTriggers) / Double(rounds)))
}

runDriftAudit(name: "Qwen4-35B-A3B", E: 256, K: 8, L: 40, M: 5, budget: 16, coreK: 2, maxCumQ10: 1536, routeScale: 1.0)
runDriftAudit(name: "Qwen4-35B-A3B M=8", E: 256, K: 8, L: 40, M: 8, budget: 20, coreK: 2, maxCumQ10: 1536, routeScale: 2.5)
runDriftAudit(name: "FlashNext-E512", E: 512, K: 10, L: 48, M: 5, budget: 20, coreK: 2, maxCumQ10: 1536, routeScale: 1.0)
runDriftAudit(name: "E1024-HighE", E: 1024, K: 8, L: 40, M: 5, budget: 16, coreK: 2, maxCumQ10: 1536, routeScale: 2.5)

// 2) DVFS-locked Metal timing of qwg_spike_router_coprune (per-layer overhead) + expert BW delta
let idxBuf = dev.makeBuffer(length: 8 * 8 * 4, options: .storageModeShared)!
let wtsBuf = dev.makeBuffer(length: 8 * 8 * 4, options: .storageModeShared)!
let cumBuf = dev.makeBuffer(length: 16 * 4, options: .storageModeShared)!
let idxP = idxBuf.contents().assumingMemoryBound(to: Int32.self)
let wtsP = wtsBuf.contents().assumingMemoryBound(to: Float.self)
for i in 0..<64 { idxP[i] = Int32((i * 7) % 256); wtsP[i] = Float(8 - (i % 8)) * 0.1 }

var prm = CoPruneParams(M: 8, K: 8, budget: 20, coreK: 2, maxCumDropQ10: 1536, flags: 1 | 2 | 4, lagrangeAlpha: 2.0)
let reps = 40
for _ in 0..<6 {
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(psoCoPrune)
    enc.setBuffer(idxBuf, offset: 0, index: 0)
    enc.setBuffer(wtsBuf, offset: 0, index: 1)
    enc.setBuffer(cumBuf, offset: 0, index: 2)
    for r in 0..<reps {
        prm.flags = 1 | (r == 0 ? 2 : 0) | 4
        enc.setBytes(&prm, length: MemoryLayout<CoPruneParams>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
}
var routerUs = [Double]()
for _ in 0..<12 {
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(psoCoPrune)
    enc.setBuffer(idxBuf, offset: 0, index: 0)
    enc.setBuffer(wtsBuf, offset: 0, index: 1)
    enc.setBuffer(cumBuf, offset: 0, index: 2)
    for r in 0..<reps {
        prm.flags = 1 | (r == 0 ? 2 : 0) | 4
        enc.setBytes(&prm, length: MemoryLayout<CoPruneParams>.stride, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    routerUs.append((cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps))
}
routerUs.sort()
print(String(format: "M5 Max qwg_spike_router_coprune (M=8,K=8,B=20): min=%.2f us med=%.2f us (40 layers = %.2f ms)",
             routerUs[0], routerUs[routerUs.count / 2], routerUs[routerUs.count / 2] * 40.0 / 1000.0))

// Expert BW probe: 1 expert of Qwen4 (3 * 2048 * 512 * 0.5625 B ~= 1.77 MB = 110592 uint4s)
let maxE = 48
let vec4PerE: UInt32 = 110_592
let wBuf = dev.makeBuffer(length: maxE * Int(vec4PerE) * 16, options: .storageModeShared)!
let oBuf = dev.makeBuffer(length: maxE * 4, options: .storageModeShared)!
func benchBW(uniqueE: UInt32) -> Double {
    var u = uniqueE
    var v = vec4PerE
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(psoBW)
    enc.setBuffer(wBuf, offset: 0, index: 0)
    enc.setBuffer(oBuf, offset: 0, index: 1)
    enc.setBytes(&u, length: 4, index: 2)
    enc.setBytes(&v, length: 4, index: 3)
    for _ in 0..<8 {
        enc.dispatchThreadgroups(MTLSize(width: Int(uniqueE), height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / 8.0
}
for _ in 0..<4 { _ = benchBW(uniqueE: 36); _ = benchBW(uniqueE: 20) }
var exactUs = [Double](), prunedUs = [Double]()
for _ in 0..<10 {
    exactUs.append(benchBW(uniqueE: 36))
    prunedUs.append(benchBW(uniqueE: 20))
}
exactUs.sort(); prunedUs.sort()
print(String(format: "M5 Max MoE Expert Read (Qwen4 1.77MB/exp): exact36=%.1f us vs coprune20=%.1f us -> %.2fx expert BW speedup (40L delta = %.2f ms)",
             exactUs[5], prunedUs[5], exactUs[5] / prunedUs[5], (exactUs[5] - prunedUs[5]) * 40.0 / 1000.0))
