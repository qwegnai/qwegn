// QWAdaptiveDraftPolicy.swift — Unified pre-round online E[tokens(D)]/costMs(D)
// depth controller for autoregressive chains and block-diffusion drafters.

import Foundation
import QWCore

/// Unified pre-round speculative draft depth policy for block-diffusion
/// (`[2, 3, 5, 7, 15]`) and autoregressive chain (`1...maxDrafts`) drafters.
public struct QWAdaptiveDraftPolicy: Sendable {
    public enum Mode: Sendable, Equatable {
        case blockDiffusion(isSparseMoE: Bool)
        case autoregressiveChain
    }

    public static let fixedWindow: Bool =
        ProcessInfo.processInfo.environment["QWG_DFLASH_FIXED_WINDOW"] == "1"

    static let maxSupportedDrafts = 15
    private static let exploreEvery = 16
    private static let chainAlpha = 0.15

    public let mode: Mode
    public let flatNAXTile16: Bool
    private var acc: [Double]
    private var costMsBucket: (b3: Double, b5: Double, b7: Double, b15: Double)
    private var b2CostMs: Double = 25.5
    private var observedBuckets: UInt8 = 0
    private var observedPosMask: UInt16 = 0
    private var seededRatios: (b2: Double, b5: Double, b7: Double, b15: Double)? = nil
    private var rowMs: [Double]
    private var passMs: Double
    private var rounds: Int = 0
    private var lastDraftCount: Int = 0
    private var lastAcceptedAll: Bool = false
    private var consecutiveFullAccepts: Int = 0

    public init(
        mode: Mode, initialPassMs: Double = 1.3, initialRowMs: [Double]? = nil,
        flatNAXTile16: Bool = false
    ) {
        self.mode = mode
        self.flatNAXTile16 = flatNAXTile16
        self.passMs = initialPassMs
        self.rowMs = initialRowMs ?? [0, 15, 18, 22, 25, 29, 32, 35, 38]
        switch mode {
        case .blockDiffusion(let isSparseMoE):
            self.acc = [0.78, 0.70, 0.65, 0.62, 0.60, 0.58, 0.56, 0.55, 0.54, 0.53, 0.52, 0.51, 0.50, 0.50, 0.50]
            self.costMsBucket = isSparseMoE ? (30.5, 39.5, 46.5, 98.0) : (47.0, 53.0, 58.4, 107.0)
        case .autoregressiveChain:
            self.acc = [0.8] + Array(repeating: 0.7, count: Self.maxSupportedDrafts - 1)
            self.costMsBucket = (22.0, 29.0, 35.0, 60.0)
        }
    }

    public init(
        mode: Mode, geometry: QWModelGeometry, effectiveLayerVisits: Int? = nil,
        drafterWeightBytes: Double? = nil, flatNAXTile16: Bool = false,
        denseMaxPairRows: Int = 16, headBits: Double? = nil, headMaxPairRows: Int? = nil
    ) {
        self.init(mode: mode, flatNAXTile16: flatNAXTile16)
        seedBlockCosts(
            geometry: geometry, effectiveLayerVisits: effectiveLayerVisits,
            drafterWeightBytes: drafterWeightBytes, denseMaxPairRows: denseMaxPairRows,
            headBits: headBits, headMaxPairRows: headMaxPairRows
        )
    }

    public mutating func seedBlockCosts(
        geometry: QWModelGeometry, effectiveLayerVisits: Int? = nil,
        drafterWeightBytes: Double? = nil, denseMaxPairRows: Int = 16,
        headBits: Double? = nil, headMaxPairRows: Int? = nil
    ) {
        guard case .blockDiffusion(let isSparseMoE) = mode else { return }
        let costModel = QWMoECostDraftPolicy(
            geometry: geometry, effectiveLayerVisits: effectiveLayerVisits,
            headBits: headBits,
            draftOverheadBytes: drafterWeightBytes ?? 320_000_000.0,
            denseMaxPairRows: denseMaxPairRows, headMaxPairRows: headMaxPairRows, fixedWindow: false
        )
        let ref = max(1.0, costModel.draftOverheadBytes + costModel.verifyCostBytes(verifyRows: 4))
        let scale = isSparseMoE ? 20.0 : 47.0
        func ratio(_ drafts: Int) -> Double {
            let draftPasses = Double((1 + drafts + 7) / 8)
            let draftCost = costModel.draftOverheadBytes * (0.60 + 0.40 * draftPasses)
            let total = draftCost + costModel.verifyCostBytes(verifyRows: 1 + drafts)
            return max(0.5, total / ref)
        }
        let r2 = ratio(2), r5 = ratio(5), r7 = ratio(7), r15 = ratio(15)
        self.seededRatios = (b2: r2, b5: r5, b7: r7, b15: r15)
        self.b2CostMs = max(1.0, scale * r2)
        self.costMsBucket = (
            b3: max(1.0, scale),
            b5: max(1.0, scale * r5),
            b7: max(1.0, scale * r7),
            b15: max(1.0, scale * r15)
        )
    }

    public init(isSparseMoE: Bool = false) { self.init(mode: .blockDiffusion(isSparseMoE: isSparseMoE)) }

    public mutating func selectDraftCount(maxDrafts: Int) -> Int {
        guard maxDrafts > 1 else { return max(0, maxDrafts) }
        switch mode {
        case .blockDiffusion(let isSparseMoE):
            guard !Self.fixedWindow else { return maxDrafts }
            return selectBlockDraftCount(maxDrafts: maxDrafts, isSparseMoE: isSparseMoE)
        case .autoregressiveChain:
            return 1 + selectChainPasses(maxPasses: min(Self.maxSupportedDrafts, maxDrafts) - 1)
        }
    }

    public mutating func selectChainPasses(maxPasses: Int) -> Int {
        rounds += 1
        guard maxPasses > 0 else { return 0 }
        if rounds % Self.exploreEvery == 0 { return maxPasses }
        var best = 0, bestRate = 0.0, tokens = 1.0 + acc[0], reach = acc[0]
        for p in 0...maxPasses {
            if p > 0 { reach *= acc[min(p, acc.count - 1)]; tokens += reach }
            let rate = tokens / max(1e-6, rowMs[min(2 + p, rowMs.count - 1)] + Double(p) * passMs)
            if rate > bestRate { bestRate = rate; best = p }
        }
        return best
    }

    public mutating func observeAcceptance(draftCount: Int, accepted: Int) {
        guard draftCount > 0 else { return }
        lastAcceptedAll = (accepted >= draftCount)
        consecutiveFullAccepts = lastAcceptedAll ? (consecutiveFullAccepts + 1) : 0
        let alpha: Double = if case .blockDiffusion = mode {
            (rounds <= 5 && accepted <= 1) ? 0.55 : 0.18
        } else { Self.chainAlpha }
        for i in 0..<min(draftCount, acc.count) where accepted >= i {
            acc[i] += alpha * ((accepted > i ? 1.0 : 0.0) - acc[i])
            if i < 16 { observedPosMask |= UInt16(1 << i) }
        }
    }

    /// Updates acceptance unconditionally; wall-clock timing updates require `!isGreedy && !hasExplicitSeed` (Law 11).
    public mutating func observeRound(
        draftCount: Int, accepted: Int, roundMs: Double?,
        isGreedy: Bool = false, hasExplicitSeed: Bool = false
    ) {
        observeAcceptance(draftCount: draftCount, accepted: accepted)
        guard !isGreedy && !hasExplicitSeed, let rawMs = roundMs, rawMs > 0 else { return }
        switch mode {
        case .blockDiffusion(let isSparseMoE):
            observeBlockCost(draftCount: draftCount, rawMs: rawMs, isSparseMoE: isSparseMoE)
        case .autoregressiveChain:
            observeVerifyRound(rows: 1 + draftCount, ms: rawMs, isGreedy: isGreedy, hasExplicitSeed: hasExplicitSeed)
        }
    }

    /// Updates per-verify-row EMA wall time when `!isGreedy && !hasExplicitSeed` (Law 11).
    public mutating func observeVerifyRound(
        rows: Int, ms: Double, isGreedy: Bool = false, hasExplicitSeed: Bool = false
    ) {
        guard !isGreedy && !hasExplicitSeed, rows >= 1, rows < rowMs.count, ms > 0 else { return }
        rowMs[rows] += Self.chainAlpha * (ms - rowMs[rows])
    }

    /// Updates per-chain-pass EMA wall time when `!isGreedy && !hasExplicitSeed` (Law 11).
    public mutating func observeChain(
        passes: Int, ms: Double, isGreedy: Bool = false, hasExplicitSeed: Bool = false
    ) {
        guard !isGreedy && !hasExplicitSeed, passes > 0, ms > 0 else { return }
        passMs += Self.chainAlpha * (ms / Double(passes) - passMs)
    }

    public func expectedTokens(drafts d: Int) -> Double {
        let limit = min(max(0, d), acc.count)
        var total = 1.0, prob = 1.0
        for i in 0..<limit { prob *= effectiveAcc(at: i); total += prob }
        return total
    }

    private func effectiveAcc(at idx: Int) -> Double {
        guard idx < 16 else { return acc[min(idx, acc.count - 1)] }
        if (observedPosMask & UInt16(1 << idx)) != 0 || observedPosMask == 0 {
            return acc[idx]
        }
        var lastObs = -1
        for j in stride(from: idx - 1, through: 0, by: -1) {
            if (observedPosMask & UInt16(1 << j)) != 0 { lastObs = j; break }
        }
        guard lastObs >= 0 else { return acc[idx] }
        let dist = Double(idx - lastObs)
        return min(0.95, max(0.05, acc[lastObs] * pow(0.96, dist)))
    }

    /// Caps NextN neural chain depth to 1 when host-embedding gather is active or on sparse MoE,
    /// in both greedy and stochastic (`T > 0`) modes.
    public static func neuralDepthCap(
        isStochastic: Bool, stageProfiling: Bool, hasDeviceEmbedding: Bool, numExperts: Int
    ) -> Int? {
        let _ = isStochastic
        return (!stageProfiling && (!hasDeviceEmbedding || numExperts > 0)) ? 1 : nil
    }

    /// Chooses the optimal draft depth `k` in `1...maxDrafts` from model weight bytes and acceptance rate.
    public static func optimalDraftCount(
        geometry: QWModelGeometry, trunkBits: Int = 4, expertBits: Int = 4,
        headBits: Double? = nil,
        acceptRate: Double, maxDrafts: Int, expertOverlap: Double = 0.25
    ) -> Int {
        let clampedMax = max(1, min(maxSupportedDrafts, maxDrafts))
        guard clampedMax > 1 else { return 1 }
        let alpha = min(1.0, max(0.0, acceptRate.isFinite ? acceptRate : 0.0))
        let h = Double(max(1, geometry.hidden))
        let tB = Double(max(1, trunkBits)) / 8.0, eB = Double(max(1, expertBits)) / 8.0
        let hB = max(1.0, headBits ?? Double(max(1, trunkBits))) / 8.0
        let (trunkParams, moeLayers) = QWMoECostDraftPolicy.accumulateTrunkAndMoELayers(
            geometry: geometry, trunkBytesPerParam: tB
        )
        let headBytes = Double(geometry.vocab) * h * hB
        let bTrunk = trunkParams * tB + headBytes
        let bRouted: Double
        if moeLayers > 0 && geometry.numExperts > 0 && geometry.expertsPerTok > 0 {
            let routed = Double(moeLayers * geometry.expertsPerTok) * 3.0 * Double(geometry.moeRoutedDim) * Double(geometry.moeIntermediate)
            let coldFrac = Double(max(0, geometry.numExperts - geometry.effectiveResidentExperts)) / Double(geometry.numExperts)
            bRouted = routed * eB * (1.0 + coldFrac * 34.0)
        } else { bRouted = 0.0 }
        let rho = min(0.95, max(0.0, max(expertOverlap, geometry.numExperts > 0 ? Double(geometry.expertsPerTok) / Double(geometry.numExperts) : 0.0)))
        let bDraft = (trunkParams * tB + bRouted) / Double(max(1, geometry.numVirtualLayers)) + headBytes
        var bestK = 1, bestEff = -Double.infinity, expTok = 1.0, aPow = 1.0
        for k in 1...clampedMax {
            aPow *= alpha; expTok += aPow
            let eff = expTok / max(1.0, bTrunk + bRouted * (1.0 + Double(k) * (1.0 - rho)) + Double(k) * bDraft)
            if eff > bestEff { bestEff = eff; bestK = k }
        }
        return bestK
    }

    private mutating func selectBlockDraftCount(maxDrafts: Int, isSparseMoE: Bool) -> Int {
        let cap = min(maxDrafts, Self.maxSupportedDrafts)
        rounds += 1
        if isSparseMoE { return selectSparseMoEBlockCount(cap: cap) }
        if flatNAXTile16 { lastDraftCount = cap; return cap }
        if rounds == 1 { lastDraftCount = min(7, cap); return lastDraftCount }
        if lastAcceptedAll {
            if lastDraftCount == cap { return cap }
            if lastDraftCount < 7 || consecutiveFullAccepts >= 2 || (rounds == 2 && lastDraftCount == 7) {
                lastDraftCount = (lastDraftCount < 7) ? min(7, cap) : cap; return lastDraftCount
            }
        }
        if rounds % Self.exploreEvery == 0 {
            let mid = min(7, cap)
            if lastDraftCount < mid { lastDraftCount = mid; return mid }
            if lastDraftCount < cap && reach(drafts: mid) >= 0.35 { lastDraftCount = cap; return cap }
        }
        lastDraftCount = bestBucket(from: [min(3, cap), min(5, cap), min(7, cap), cap], isSparseMoE: false)
        return lastDraftCount
    }

    private mutating func selectSparseMoEBlockCount(cap: Int) -> Int {
        if rounds == 1 { lastDraftCount = min(3, cap); return lastDraftCount }
        let fastSparse = (observedBuckets & 2) != 0 && costMsBucket.b3 < 28.0
        let effCap = cap
        if lastAcceptedAll {
            if lastDraftCount >= effCap { return effCap }
            if fastSparse && lastDraftCount < 3 { lastDraftCount = min(3, effCap); return lastDraftCount }
            let minConsec = fastSparse ? 1 : 2, minReach = fastSparse ? 0.22 : 0.52
            if consecutiveFullAccepts >= minConsec && (reach(drafts: lastDraftCount) >= minReach || (fastSparse && consecutiveFullAccepts >= 2)) {
                lastDraftCount = nextSparseBucket(after: lastDraftCount, cap: effCap); return lastDraftCount
            }
            return min(lastDraftCount, effCap)
        }
        if fastSparse, lastDraftCount <= 3, reach(drafts: 2) >= 0.48 { lastDraftCount = min(5, effCap); return lastDraftCount }
        if rounds % Self.exploreEvery == 0 {
            let b3 = min(3, effCap)
            if lastDraftCount < b3 { lastDraftCount = b3; return b3 }
            if lastDraftCount < effCap && reach(drafts: lastDraftCount) >= 0.35 {
                lastDraftCount = nextSparseBucket(after: lastDraftCount, cap: effCap); return lastDraftCount
            }
        }
        lastDraftCount = bestBucket(from: [min(2, effCap), min(3, effCap), min(5, effCap), min(7, effCap), effCap], isSparseMoE: true)
        return lastDraftCount
    }

    private func nextSparseBucket(after current: Int, cap: Int) -> Int {
        if current < 3 { return min(3, cap) }
        if current < 5 { return min(5, cap) }
        if current < 7 { return min(7, cap) }
        return cap
    }

    private func bestBucket(from candidates: [Int], isSparseMoE: Bool) -> Int {
        var best = candidates[0], bestRate = expectedTokens(drafts: best) / bucketCost(drafts: best, isSparseMoE: isSparseMoE)
        for cand in candidates.dropFirst() where cand != best {
            let rate = expectedTokens(drafts: cand) / bucketCost(drafts: cand, isSparseMoE: isSparseMoE)
            if rate > bestRate { bestRate = rate; best = cand }
        }
        return best
    }

    private mutating func observeBlockCost(draftCount: Int, rawMs: Double, isSparseMoE: Bool) {
        guard rawMs.isFinite, rawMs > 0.0, rawMs < 5000.0 else { return }
        let msAlpha = 0.20, first = (observedBuckets == 0)
        let ms = rawMs
        if isSparseMoE && draftCount <= 2 {
            observedBuckets |= 1; b2CostMs = first ? ms : (b2CostMs + msAlpha * (ms - b2CostMs))
        } else if draftCount <= 3 {
            observedBuckets |= 2; costMsBucket.b3 = first ? ms : (costMsBucket.b3 + msAlpha * (ms - costMsBucket.b3))
        } else if draftCount <= 5 {
            observedBuckets |= 4; costMsBucket.b5 = first ? ms : (costMsBucket.b5 + msAlpha * (ms - costMsBucket.b5))
        } else if draftCount <= 7 {
            observedBuckets |= 8; costMsBucket.b7 = first ? ms : (costMsBucket.b7 + msAlpha * (ms - costMsBucket.b7))
        } else {
            observedBuckets |= 16; costMsBucket.b15 = first ? ms : (costMsBucket.b15 + msAlpha * (ms - costMsBucket.b15))
        }
        let r = seededRatios
        let r2: Double, r5: Double, r7: Double, r15: Double
        if isSparseMoE {
            let fast = costMsBucket.b3 < 28.0
            r2 = r?.b2 ?? (fast ? 0.95 : (25.5 / 30.5))
            r5 = r?.b5 ?? (fast ? 1.12 : (39.5 / 30.5))
            r7 = r?.b7 ?? (fast ? 1.38 : (46.5 / 30.5))
            r15 = r?.b15 ?? (fast ? 2.35 : (98.0 / 30.5))
        } else {
            r2 = r?.b2 ?? (40.0 / 47.0)
            r5 = r?.b5 ?? (53.0 / 47.0)
            r7 = r?.b7 ?? (58.4 / 47.0)
            r15 = r?.b15 ?? (107.0 / 47.0)
        }
        let b3Est: Double? = (observedBuckets & 2) != 0 ? costMsBucket.b3
            : ((observedBuckets & 4) != 0 ? (costMsBucket.b5 / max(0.5, r5))
                : ((observedBuckets & 8) != 0 ? (costMsBucket.b7 / max(0.5, r7))
                    : ((observedBuckets & 16) != 0 ? (costMsBucket.b15 / max(0.5, r15))
                        : ((observedBuckets & 1) != 0 ? (b2CostMs / max(0.5, r2)) : nil))))
        if let b3 = b3Est {
            if isSparseMoE && (observedBuckets & 1) == 0 { b2CostMs = b3 * r2 }
            if (observedBuckets & 2) == 0 { costMsBucket.b3 = b3 }
            if (observedBuckets & 4) == 0 { costMsBucket.b5 = b3 * r5 }
            if (observedBuckets & 8) == 0 { costMsBucket.b7 = b3 * r7 }
            if (observedBuckets & 16) == 0 { costMsBucket.b15 = b3 * r15 }
        }
    }

    private func reach(drafts d: Int) -> Double {
        let limit = min(max(0, d), acc.count)
        var prob = 1.0
        for i in 0..<limit { prob *= effectiveAcc(at: i) }
        return prob
    }

    private func bucketCost(drafts d: Int, isSparseMoE: Bool) -> Double {
        if isSparseMoE && d <= 2 { return b2CostMs }
        if d <= 3 { return costMsBucket.b3 }
        if d <= 5 { return costMsBucket.b5 }
        if d <= 7 { return costMsBucket.b7 }
        return costMsBucket.b15
    }
}
