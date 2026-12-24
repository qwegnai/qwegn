// QWMoECostDraftPolicy.swift — Geometry-parameterized lossless MoE expert-union
// cost-aware speculative draft truncation policy (zero model hardcoding).
import Foundation
import QWCore

public struct QWMoECostDraftPolicy: Sendable {
    public let numExperts: Int
    public let expertsPerTok: Int
    public let rawExpertsPerTok: Int
    public let denseBytesPerStep: Double
    public let trunkBytesPerStep: Double
    public let headBytesPerStep: Double
    public let expertBytesPerUnique: Double
    public let draftOverheadBytes: Double
    public let routingCorrelation: Double
    public let fullAttnLayers: Double
    public let hasQSAIndexer: Bool
    public let indexerDim: Int
    public let indexerCompress: Int
    public let qsaBudgetTokens: Int
    public let kvHeads: Int
    public let headDim: Int
    public let qsaPairwiseCapable: Bool
    public let confidenceCalibration: Double
    public private(set) var emaAcceptFraction: Double = 0.45
    public private(set) var emaFullWindowRate: Double = 0.0
    private let emaSuccesses: Double
    private let emaTrials: Double
    private let envDisabled: Bool
    private let fixedWindow: Bool

    /// Unbiased right-censored geometric per-step survival rate (`E[accepted] / E[min(accepted + 1, k)] == p`).
    public var emaStepSurvival: Double {
        min(0.99, max(0.05, emaSuccesses / max(1e-6, emaTrials)))
    }

    public static var isEnvDisabled: Bool {
        ProcessInfo.processInfo.environment["QWG_MOE_COST_TRUNC"] == "0"
    }

    public static var defaultRoutingCorrelation: Double {
        if let raw = ProcessInfo.processInfo.environment["QWG_MOE_COST_RHO"],
           let val = Double(raw),
           val.isFinite, val > 0.0, val <= 1.0 {
            return val
        }
        return 0.55
    }

    public var isApplicable: Bool {
        !envDisabled && !fixedWindow && rawExpertsPerTok > 0 && numExperts > expertsPerTok && expertBytesPerUnique > 0
    }

    public init(
        geometry: QWModelGeometry,
        effectiveLayerVisits: Int? = nil,
        denseBits: Double = 4.5,
        expertBits: Double = 3.5,
        draftOverheadBytes: Double = 320_000_000.0,
        routingCorrelation: Double? = nil,
        envDisabled: Bool? = nil,
        fixedWindow: Bool = QWAdaptiveDraftPolicy.fixedWindow
    ) {
        let rawE = max(0, geometry.numExperts)
        let rawK = max(0, geometry.expertsPerTok)
        self.numExperts = rawE
        self.rawExpertsPerTok = rawK
        self.expertsPerTok = max(1, rawK)
        let tB = max(1.0, denseBits) / 8.0
        let eB = max(1.0, expertBits) / 8.0
        let planCount = max(1, geometry.executionPlan.count)
        let visits = max(1, effectiveLayerVisits ?? planCount)
        let visitScale = Double(visits) / Double(planCount)
        let (trunkParams, moeLayers) = Self.accumulateTrunkAndMoELayers(
            geometry: geometry, trunkBytesPerParam: tB
        )
        let fullAttnCount = geometry.executionPlan.reduce(0) { $0 + (geometry.isFullAttention($1) ? 1 : 0) }
        self.fullAttnLayers = Double(fullAttnCount) * visitScale
        let hasQSA = geometry.indexerHeads > 0 && !geometry.usesAnyMLA
        self.hasQSAIndexer = hasQSA
        self.indexerDim = max(0, geometry.indexerHeadDim)
        self.indexerCompress = max(1, geometry.indexerCompressRatio)
        self.qsaBudgetTokens = geometry.indexerBudget > 0 ? geometry.indexerBudget : 2048
        let kvH = max(1, geometry.kvHeads)
        self.kvHeads = kvH
        self.headDim = max(1, geometry.headDim)
        self.qsaPairwiseCapable = hasQSA && geometry.headDim == 256
            && geometry.kvHeads > 0 && geometry.qHeads % kvH == 0
            && (geometry.qHeads / kvH) <= 8
            && self.indexerCompress == 4
            && (self.qsaBudgetTokens / self.indexerCompress) == 512
        let headBytes = Double(max(0, geometry.vocab)) * Double(max(1, geometry.hidden)) * tB
        let trunkBytes = trunkParams * visitScale * tB
        self.trunkBytesPerStep = trunkBytes
        self.headBytesPerStep = headBytes
        self.denseBytesPerStep = trunkBytes + headBytes
        if moeLayers > 0 && rawE > 0 && rawK > 0 && geometry.moeIntermediate > 0 {
            let routedPerLayer = 3.0 * Double(geometry.moeRoutedDim) * Double(geometry.moeIntermediate)
            self.expertBytesPerUnique = Double(moeLayers) * visitScale * routedPerLayer * eB
        } else {
            self.expertBytesPerUnique = 0.0
        }
        self.draftOverheadBytes = max(0.0, draftOverheadBytes)
        self.confidenceCalibration = 1.0
        self.emaAcceptFraction = 0.45
        self.emaFullWindowRate = 0.0
        self.emaSuccesses = 0.72
        self.emaTrials = 1.00
        let rawRho = routingCorrelation ?? Self.defaultRoutingCorrelation
        self.routingCorrelation = (rawRho.isFinite && rawRho > 0.0 && rawRho <= 1.0) ? rawRho : 0.55
        self.envDisabled = envDisabled ?? Self.isEnvDisabled
        self.fixedWindow = fixedWindow
    }

    static func accumulateTrunkAndMoELayers(
        geometry: QWModelGeometry,
        trunkBytesPerParam: Double
    ) -> (trunkParams: Double, moeLayers: Int) {
        let h = Double(max(1, geometry.hidden))
        var trunkParams = 0.0
        var moeLayers = 0
        for layer in geometry.executionPlan {
            if geometry.isFullAttention(layer) {
                if geometry.usesAnyMLA {
                    let rope = geometry.usesNoPEMLA ? 0 : geometry.qkRopeHeadDim
                    let idx = geometry.mlaHasIndexer ? max(32, geometry.indexerHeadDim) : 0
                    let qIn = geometry.mlaHasDirectQ ? geometry.hidden : geometry.qLoraRank
                    let qkv = Double((geometry.mlaHasDirectQ ? 0 : geometry.qLoraRank) + geometry.kvLoraRank + rope + idx)
                    let gate = geometry.attnOutputGate ? Double(geometry.qHeads * geometry.vHeadDim) : 0.0
                    let qB = Double(geometry.qHeads * (geometry.qkNopeHeadDim + rope)) + gate
                    let kvB = Double(geometry.qHeads * (geometry.qkNopeHeadDim + geometry.vHeadDim))
                    trunkParams += qkv * h + qB * Double(qIn) + kvB * Double(geometry.kvLoraRank)
                        + h * Double(geometry.qHeads * geometry.vHeadDim)
                } else {
                    trunkParams += Double(geometry.attnTotalN) * h + h * Double(geometry.qChannels)
                }
            } else if geometry.isCompressedAttention(layer), let hca = geometry.hcaConfig {
                let z = Double(max(1, hca.oGroups) * hca.oLoraRank)
                let inC = Double(hca.qLoraRank + 3 * hca.headDim)
                trunkParams += inC * h + (Double(hca.qHeads * hca.headDim) + z) * Double(hca.qLoraRank)
                    + Double(hca.qHeads * hca.headDim * hca.oLoraRank) + h * z
            } else {
                trunkParams += Double(geometry.gdnTotalN) * h + h * Double(geometry.gdnZChannels)
            }
            if geometry.isMoELayer(layer) {
                moeLayers += 1
                let routerW = geometry.moeSplitFeatureRouting ? 2 * geometry.numExperts : geometry.numExperts
                trunkParams += Double(routerW) * h * (2.0 / trunkBytesPerParam)
                if let lat = geometry.moeLatentSize, lat > 0 { trunkParams += 2.0 * h * Double(lat) }
                if geometry.sharedExpertIntermediate > 0 { trunkParams += 3.0 * h * Double(geometry.sharedExpertIntermediate) }
            } else if geometry.intermediate > 0 {
                trunkParams += 3.0 * h * Double(geometry.intermediate)
            }
        }
        return (trunkParams, moeLayers)
    }

    /// Damped coupon-collector expected unique experts activated across `verifyRows` tokens.
    public func expectedUniqueExperts(verifyRows m: Int) -> Double {
        let rows = max(1, m)
        guard rawExpertsPerTok > 0, numExperts > 0 else { return 0.0 }
        let e = Double(numExperts)
        let p = min(1.0, Double(expertsPerTok) / e)
        let unif = e * (1.0 - pow(1.0 - p, Double(rows)))
        let k = min(e, Double(expertsPerTok))
        return k + routingCorrelation * max(0.0, unif - k)
    }

    /// Total estimated memory-traffic cost (bytes) for verifying `verifyRows = 1 + k` tokens.
    /// When `e-means` coarse clustering is actively pruning (`useCluster == true`), adds amortized
    /// `1x`-read selector traffic and sparse KV verify traffic (`ceil(rows / 2)` pairs under `G=2` NAX).
    public func verifyCostBytes(
        verifyRows m: Int,
        contextPosition: Int = 0,
        kvBytesPerElem: Double = 0.5,
        qsaPairwiseShared: Bool = false,
        qsaClusterActive: Bool? = nil,
        denseMaxPairRows: Int = 16
    ) -> Double {
        let rows = max(1, m)
        let rowScale = 1.0 + 0.015 * Double(rows - 1)
        let pairCap = max(1, denseMaxPairRows)
        let densePasses = Double((rows + pairCap - 1) / pairCap)
        let denseCost = (trunkBytesPerStep * densePasses + headBytesPerStep) * rowScale
        let base = denseCost + expertBytesPerUnique * expectedUniqueExperts(verifyRows: rows)
        guard hasQSAIndexer, fullAttnLayers > 0, contextPosition > qsaBudgetTokens else {
            return base
        }
        let blockTopK = qsaBudgetTokens / indexerCompress
        let totalBlocks = (contextPosition + rows) / indexerCompress
        let numClusters = (totalBlocks >> 10) * 64
        let canPrune = blockTopK <= 2048 && numClusters >= 2 * max(544, blockTopK + 32)
        let useCluster = (qsaClusterActive ?? (contextPosition > QWLSAConfig.qsaAutoClusterThresholdTokens)) && canPrune
        guard useCluster else { return base }
        let idxElemBytes = Double(max(1, indexerDim) * 2)
        let coarseBytes = fullAttnLayers * Double(contextPosition / 64) * idxElemBytes
        let candBytes = fullAttnLayers * 8704.0 * idxElemBytes * (1.0 + 0.35 * Double(rows - 1))
        let selectorRaw = coarseBytes + candBytes
        let kvTokBytes = 2.0 * Double(kvHeads * headDim) * max(0.5, kvBytesPerElem)
        let pairwiseActive = qsaPairwiseShared && qsaPairwiseCapable
            && rows >= 2 && rows <= 8
            && contextPosition >= 16_384 && ((contextPosition + 1) / indexerCompress > blockTopK)
        let kvRowUnits = pairwiseActive
            ? (Double((rows + 1) / 2) * 1.15)
            : Double(rows)
        let kvRaw = fullAttnLayers * kvRowUnits * Double(qsaBudgetTokens) * kvTokBytes
        // Scatter-gather & multi-stage dispatch amplification (~4x vs contiguous GEMM weights).
        return base + 4.0 * (selectorRaw + kvRaw)
    }

    /// Picks lossless prefix length `k` in `minDrafts...draftProbs.count` maximizing
    /// `E[accepted + 1] / (draftOverheadBytes + verifyCostBytes(1 + k))`.
    public func optimalDraftCount(
        draftProbs: [Float],
        minDrafts: Int = 1,
        includeDraftOverhead: Bool = true,
        contextPosition: Int = 0,
        kvBytesPerElem: Double = 0.5,
        qsaPairwiseShared: Bool = false,
        qsaClusterActive: Bool? = nil,
        denseMaxPairRows: Int = 16
    ) -> Int {
        let maxD = draftProbs.count
        guard maxD > 0 else { return 0 }
        guard isApplicable else { return maxD }
        let kLo = max(0, min(maxD, minDrafts))
        let baseOverhead = includeDraftOverhead ? draftOverheadBytes : 0.0

        var bestK = kLo
        var bestScore = -1.0
        var survival = 1.0
        var expectedTokens = 1.0
        for k in 0...maxD {
            if k > 0 {
                let rawP = Double(draftProbs[k - 1])
                let clampedP = rawP.isFinite ? rawP : 0.5
                let p = min(0.995, max(0.005, clampedP * confidenceCalibration))
                survival *= p
                expectedTokens += survival
            }
            if k >= kLo {
                let cost = max(1.0, baseOverhead + verifyCostBytes(
                    verifyRows: 1 + k,
                    contextPosition: contextPosition,
                    kvBytesPerElem: kvBytesPerElem,
                    qsaPairwiseShared: qsaPairwiseShared,
                    qsaClusterActive: qsaClusterActive,
                    denseMaxPairRows: denseMaxPairRows))
                let score = expectedTokens / cost
                if score > bestScore {
                    bestScore = score
                    bestK = k
                }
            }
        }
        return bestK
    }

    /// Softmax top-1 probability from top-K draft candidate logits (`unaryOut[row * 16 ..< +topK]`).
    public static func top1ProbabilityFromTopKLogits(
        _ logits: UnsafePointer<Float>,
        count: Int,
        softcap: Float = 0.0
    ) -> Float {
        guard count > 0 else { return 0.5 }
        var maxV: Float = -Float.greatestFiniteMagnitude
        for i in 0..<count {
            var v = logits[i]
            if !v.isFinite { continue }
            if softcap > 0 { v = softcap * tanh(max(-15.0, min(15.0, v / softcap))) }
            if v > maxV { maxV = v }
        }
        guard maxV.isFinite else { return 0.5 }
        var sumExp: Float = 0.0
        for i in 0..<count {
            var v = logits[i]
            if !v.isFinite { continue }
            if softcap > 0 { v = softcap * tanh(max(-15.0, min(15.0, v / softcap))) }
            sumExp += exp(v - maxV)
        }
        guard sumExp > 0 else { return 0.5 }
        // Discount slightly because tail mass outside top-K is omitted (~0.92 prior factor).
        return min(0.99, max(0.01, (1.0 / sumExp) * 0.92))
    }

    /// Updates online calibration scalar and unbiased right-censored geometric survival rate.
    public mutating func observe(draftProbs: [Float], verifiedDrafts: Int, accepted: Int) {
        guard verifiedDrafts > 0 else { return }
        let clampedAcc = min(max(0, accepted), verifiedDrafts)
        let trials = max(1, min(clampedAcc + 1, verifiedDrafts))
        let nextSucc = 0.68 * emaSuccesses + 0.32 * Double(clampedAcc)
        let nextTrials = 0.68 * emaTrials + 0.32 * Double(trials)
        let frac = Double(clampedAcc) / Double(verifiedDrafts)
        let nextFrac = 0.82 * emaAcceptFraction + 0.18 * frac
        var nextCalib = confidenceCalibration
        var nextFullRate = emaFullWindowRate
        if !draftProbs.isEmpty {
            let rawFirst = Double(draftProbs[0])
            let predFirst = max(0.05, rawFirst.isFinite ? rawFirst : 0.5)
            let obsFirst = clampedAcc > 0 ? 1.0 : 0.0
            let targetScale = min(1.15, max(0.35, obsFirst / predFirst))
            nextCalib = 0.90 * confidenceCalibration + 0.10 * targetScale
            let kExact = optimalDraftCount(draftProbs: draftProbs, minDrafts: 1)
            let wantedFull = (kExact >= verifiedDrafts && clampedAcc + 1 >= verifiedDrafts) ? 1.0 : 0.0
            nextFullRate = 0.78 * emaFullWindowRate + 0.22 * wantedFull
        } else {
            let wantedFull = (clampedAcc == verifiedDrafts) ? 1.0 : 0.0
            nextFullRate = 0.78 * emaFullWindowRate + 0.22 * wantedFull
        }
        self = Self(
            copying: self,
            draftOverheadBytes: draftOverheadBytes,
            confidenceCalibration: nextCalib,
            emaAcceptFraction: nextFrac,
            emaFullWindowRate: nextFullRate,
            emaSuccesses: nextSucc,
            emaTrials: nextTrials
        )
    }

    /// Resets online calibration scalar and survival rate to neutral.
    public mutating func reset() {
        self = Self(
            copying: self,
            draftOverheadBytes: draftOverheadBytes,
            confidenceCalibration: 1.0,
            emaAcceptFraction: 0.45,
            emaFullWindowRate: 0.0,
            emaSuccesses: 0.72,
            emaTrials: 1.00
        )
    }

    /// Predicts optimal verify draft count prior to proposing, enabling zero-drain 1-CB fusion across adaptive windows.
    public func predictedOptimalDraftCount(
        maxDrafts: Int,
        minDrafts: Int = 2,
        contextPosition: Int = 0,
        kvBytesPerElem: Double = 0.5,
        qsaPairwiseShared: Bool = false,
        qsaClusterActive: Bool? = nil,
        denseMaxPairRows: Int = 16
    ) -> Int {
        guard maxDrafts > 0 else { return 0 }
        guard isApplicable else { return maxDrafts }
        let safeMin = min(maxDrafts, max(1, minDrafts))
        let preCalibP = Float(min(0.98, max(0.08, emaStepSurvival / max(0.35, confidenceCalibration))))
        let syntheticProbs = [Float](repeating: preCalibP, count: maxDrafts)
        return optimalDraftCount(
            draftProbs: syntheticProbs,
            minDrafts: safeMin,
            contextPosition: contextPosition,
            kvBytesPerElem: kvBytesPerElem,
            qsaPairwiseShared: qsaPairwiseShared,
            qsaClusterActive: qsaClusterActive,
            denseMaxPairRows: denseMaxPairRows
        )
    }

    private static let envMoEFused1CBMode: String =
        ProcessInfo.processInfo.environment["QW_MOE_FUSED_1CB"]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "high"

    /// True when single-CB fusion should execute without host drain (`high` default: sustained full-window regime; `always`: adaptive `kPred`).
    public func shouldFuseFullWindow(
        maxDrafts: Int,
        isStochastic: Bool = false,
        contextPosition: Int = 0,
        kvBytesPerElem: Double = 0.5,
        qsaPairwiseShared: Bool = false,
        qsaClusterActive: Bool? = nil,
        denseMaxPairRows: Int = 16
    ) -> Bool {
        guard maxDrafts > 0 else { return false }
        guard isApplicable else { return true }
        _ = isStochastic
        let mode = Self.envMoEFused1CBMode
        if mode == "0" || mode == "false" || mode == "off" { return false }
        if mode == "always" || mode == "1" || mode == "adaptive" { return true }
        guard emaFullWindowRate >= 0.72 else { return false }
        let kPred = predictedOptimalDraftCount(
            maxDrafts: maxDrafts,
            minDrafts: 1,
            contextPosition: contextPosition,
            kvBytesPerElem: kvBytesPerElem,
            qsaPairwiseShared: qsaPairwiseShared,
            qsaClusterActive: qsaClusterActive,
            denseMaxPairRows: denseMaxPairRows
        )
        return kPred >= maxDrafts
    }

    /// Returns a copy with updated `draftOverheadBytes`, preserving geometry costs and online statistics.
    public func withDraftOverheadBytes(_ bytes: Double) -> QWMoECostDraftPolicy {
        Self(
            copying: self,
            draftOverheadBytes: max(0.0, bytes),
            confidenceCalibration: confidenceCalibration,
            emaAcceptFraction: emaAcceptFraction,
            emaFullWindowRate: emaFullWindowRate,
            emaSuccesses: emaSuccesses,
            emaTrials: emaTrials
        )
    }

    private init(
        copying other: QWMoECostDraftPolicy,
        draftOverheadBytes: Double,
        confidenceCalibration: Double,
        emaAcceptFraction: Double,
        emaFullWindowRate: Double,
        emaSuccesses: Double,
        emaTrials: Double
    ) {
        self.numExperts = other.numExperts
        self.expertsPerTok = other.expertsPerTok
        self.rawExpertsPerTok = other.rawExpertsPerTok
        self.denseBytesPerStep = other.denseBytesPerStep
        self.trunkBytesPerStep = other.trunkBytesPerStep
        self.headBytesPerStep = other.headBytesPerStep
        self.expertBytesPerUnique = other.expertBytesPerUnique
        self.draftOverheadBytes = draftOverheadBytes
        self.routingCorrelation = other.routingCorrelation
        self.fullAttnLayers = other.fullAttnLayers
        self.hasQSAIndexer = other.hasQSAIndexer
        self.indexerDim = other.indexerDim
        self.indexerCompress = other.indexerCompress
        self.qsaBudgetTokens = other.qsaBudgetTokens
        self.kvHeads = other.kvHeads
        self.headDim = other.headDim
        self.qsaPairwiseCapable = other.qsaPairwiseCapable
        self.confidenceCalibration = confidenceCalibration
        self.emaAcceptFraction = emaAcceptFraction
        self.emaFullWindowRate = emaFullWindowRate
        self.emaSuccesses = emaSuccesses
        self.emaTrials = emaTrials
        self.envDisabled = other.envDisabled
        self.fixedWindow = other.fixedWindow
    }
}
