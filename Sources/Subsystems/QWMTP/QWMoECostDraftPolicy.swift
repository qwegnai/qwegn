// QWMoECostDraftPolicy.swift — Geometry-parameterized lossless MoE expert-union
// cost-aware speculative draft truncation policy (zero model hardcoding).
import Foundation
import QWCore

public struct QWMoECostDraftPolicy: Sendable {
    public let numExperts: Int
    public let expertsPerTok: Int
    public let rawExpertsPerTok: Int
    public let denseBits: Double
    public let expertBits: Double
    public let headBits: Double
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
    public let denseMaxPairRows: Int
    public let headMaxPairRows: Int
    public let residentExpertsPerLayer: Int?
    public let coldStagingSlots: Int?
    public let coldMissCostMultiplier: Double
    public private(set) var emaColdMissRate: Double?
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

    /// Default NVMe-vs-UMA cold expert miss cost multiplier (overridable via `QW_MOE_COLD_MISS_MULTIPLIER`).
    public static var defaultColdMissCostMultiplier: Double {
        if let raw = ProcessInfo.processInfo.environment["QW_MOE_COLD_MISS_MULTIPLIER"]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
           let val = Double(raw),
           val.isFinite, val >= 1.0 {
            return min(val, 256.0)
        }
        return 18.5
    }

    /// True when partial expert residency requires cold NVMe/SSD staging during MoE verify passes.
    public var isColdStreaming: Bool {
        guard let res = residentExpertsPerLayer, numExperts > 0 else { return false }
        return res < numExperts
    }

    /// Active smoothed cold-miss probability in `[0, 1]` (`0` when all experts are resident in UMA).
    public var activeColdMissRate: Double {
        guard isColdStreaming, let res = residentExpertsPerLayer, numExperts > 0 else { return 0.0 }
        let prior = min(1.0, max(0.0, 1.0 - Double(res) / Double(numExperts)))
        guard let ema = emaColdMissRate, ema.isFinite else { return prior }
        return min(1.0, max(0.0, ema))
    }

    public var isApplicable: Bool {
        !envDisabled && !fixedWindow && rawExpertsPerTok > 0 && numExperts > expertsPerTok && expertBytesPerUnique > 0
    }

    public init(
        geometry: QWModelGeometry,
        effectiveLayerVisits: Int? = nil,
        denseBits: Double = 4.5,
        expertBits: Double = 3.5,
        headBits: Double? = nil,
        draftOverheadBytes: Double = 320_000_000.0,
        denseMaxPairRows: Int = 16,
        headMaxPairRows: Int? = nil,
        residentExpertsPerLayer: Int? = nil,
        coldStagingSlots: Int? = nil,
        coldMissCostMultiplier: Double? = nil,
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
        let resolvedHeadBits = headBits ?? denseBits
        let hB = max(1.0, resolvedHeadBits) / 8.0
        self.denseBits = max(1.0, denseBits)
        self.expertBits = max(1.0, expertBits)
        self.headBits = max(1.0, resolvedHeadBits)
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
        let headBytes = Double(max(0, geometry.vocab)) * Double(max(1, geometry.hidden)) * hB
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
        self.denseMaxPairRows = max(1, denseMaxPairRows)
        self.headMaxPairRows = max(1, headMaxPairRows ?? min(8, max(1, denseMaxPairRows)))
        let normRes: Int? = residentExpertsPerLayer.flatMap { r in
            (r >= 0 && rawE > 0 && r < rawE) ? r : nil
        }
        self.residentExpertsPerLayer = normRes
        self.coldStagingSlots = (normRes != nil) ? coldStagingSlots.flatMap({ $0 > 0 ? $0 : nil }) : nil
        let rawMult = coldMissCostMultiplier ?? Self.defaultColdMissCostMultiplier
        self.coldMissCostMultiplier = (rawMult.isFinite && rawMult >= 1.0) ? rawMult : Self.defaultColdMissCostMultiplier
        self.emaColdMissRate = normRes.map { min(1.0, max(0.0, 1.0 - Double($0) / Double(rawE))) }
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
            if let hc = geometry.descriptor.hcCount, hc > 1 {
                let hcR = geometry.descriptor.hcLowrank ?? 320
                trunkParams += 4.0 * Double(hc) * h * Double(hcR)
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
        denseMaxPairRows: Int? = nil
    ) -> Double {
        let rows = max(1, m)
        let rowScale = 1.0 + 0.015 * Double(rows - 1)
        let pairCap = max(1, denseMaxPairRows ?? self.denseMaxPairRows)
        let headCap = max(1, self.headMaxPairRows)
        let densePasses = Double((rows + pairCap - 1) / pairCap)
        let headPasses = Double((rows + headCap - 1) / headCap)
        let denseCost = (trunkBytesPerStep * densePasses + headBytesPerStep * headPasses) * rowScale
        let uniqueExperts = expectedUniqueExperts(verifyRows: rows)
        let base: Double
        if isColdStreaming {
            let coldPenalty = 1.0 + activeColdMissRate * max(0.0, coldMissCostMultiplier - 1.0)
            // Crossing stagingSlots disables overlapped ColdEventPipeline and forces synchronous multi-span stalls.
            let syncCliff: Double = {
                guard let slots = coldStagingSlots, rows * expertsPerTok > slots else { return 1.0 }
                return 1.5
            }()
            base = denseCost + expertBytesPerUnique * uniqueExperts * coldPenalty * syncCliff
        } else {
            base = denseCost + expertBytesPerUnique * uniqueExperts
        }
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
        denseMaxPairRows: Int? = nil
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
                let overhead = (k == 0) ? 0.0 : baseOverhead
                let cost = max(1.0, overhead + verifyCostBytes(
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
        softcap: Float = 0.0,
        logitScale: Float = 1.0
    ) -> Float {
        guard count > 0 else { return 0.5 }
        var maxV: Float = -Float.greatestFiniteMagnitude
        for i in 0..<count {
            var v = logits[i]
            if !v.isFinite { continue }
            if logitScale != 1.0 { v *= logitScale }
            if softcap > 0 { v = softcap * tanh(max(-15.0, min(15.0, v / softcap))) }
            if !v.isFinite { continue }
            if v > maxV { maxV = v }
        }
        guard maxV.isFinite else { return 0.5 }
        var sumExp: Float = 0.0
        for i in 0..<count {
            var v = logits[i]
            if !v.isFinite { continue }
            if logitScale != 1.0 { v *= logitScale }
            if softcap > 0 { v = softcap * tanh(max(-15.0, min(15.0, v / softcap))) }
            if !v.isFinite { continue }
            sumExp += exp(v - maxV)
        }
        guard sumExp > 0 else { return 0.5 }
        // Discount slightly because tail mass outside top-K is omitted (~0.92 prior factor).
        return min(0.99, max(0.01, (1.0 / sumExp) * 0.92))
    }

    /// Updates online calibration scalar and unbiased right-censored geometric survival rate.
    public mutating func observe(
        draftProbs: [Float],
        verifiedDrafts: Int,
        accepted: Int,
        contextPosition: Int = 0,
        kvBytesPerElem: Double = 0.5,
        qsaPairwiseShared: Bool = false,
        qsaClusterActive: Bool? = nil,
        denseMaxPairRows: Int? = nil,
        observedColdMissRate: Double? = nil
    ) {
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
            let kExact = optimalDraftCount(
                draftProbs: draftProbs,
                minDrafts: 1,
                contextPosition: contextPosition,
                kvBytesPerElem: kvBytesPerElem,
                qsaPairwiseShared: qsaPairwiseShared,
                qsaClusterActive: qsaClusterActive,
                denseMaxPairRows: denseMaxPairRows
            )
            let acceptedFull = (verifiedDrafts >= 2)
                ? (clampedAcc + 1 >= verifiedDrafts)
                : (clampedAcc == verifiedDrafts)
            let wantedFull = (kExact >= verifiedDrafts && acceptedFull) ? 1.0 : 0.0
            nextFullRate = 0.78 * emaFullWindowRate + 0.22 * wantedFull
        } else {
            let wantedFull = (clampedAcc == verifiedDrafts) ? 1.0 : 0.0
            nextFullRate = 0.78 * emaFullWindowRate + 0.22 * wantedFull
        }
        let nextColdMissRate: Double? = {
            guard isColdStreaming else { return nil }
            let cur = activeColdMissRate
            guard let obs = observedColdMissRate, obs.isFinite else { return cur }
            let clamped = min(1.0, max(0.0, obs))
            return 0.85 * cur + 0.15 * clamped
        }()
        self = Self(
            copying: self,
            draftOverheadBytes: draftOverheadBytes,
            denseMaxPairRows: self.denseMaxPairRows,
            residentExpertsPerLayer: residentExpertsPerLayer,
            coldStagingSlots: coldStagingSlots,
            coldMissCostMultiplier: coldMissCostMultiplier,
            emaColdMissRate: nextColdMissRate,
            confidenceCalibration: nextCalib,
            emaAcceptFraction: nextFrac,
            emaFullWindowRate: nextFullRate,
            emaSuccesses: nextSucc,
            emaTrials: nextTrials
        )
    }

    /// Resets online calibration scalar and survival rate to neutral.
    public mutating func reset() {
        let priorCold: Double? = residentExpertsPerLayer.flatMap { r in
            numExperts > 0 ? min(1.0, max(0.0, 1.0 - Double(r) / Double(numExperts))) : nil
        }
        self = Self(
            copying: self,
            draftOverheadBytes: draftOverheadBytes,
            denseMaxPairRows: self.denseMaxPairRows,
            residentExpertsPerLayer: residentExpertsPerLayer,
            coldStagingSlots: coldStagingSlots,
            coldMissCostMultiplier: coldMissCostMultiplier,
            emaColdMissRate: priorCold,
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
        denseMaxPairRows: Int? = nil
    ) -> Int {
        guard maxDrafts > 0 else { return 0 }
        guard isApplicable else { return maxDrafts }
        let safeMin = min(maxDrafts, max(0, minDrafts))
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

    /// True when zero-drain single-CB fusion with adaptive `predictedOptimalDraftCount` should execute on UMA.
    public func shouldFuseAdaptiveSingleCB(
        maxDrafts: Int,
        isStochastic: Bool = false,
        contextPosition: Int = 0,
        kvBytesPerElem: Double = 0.5,
        qsaPairwiseShared: Bool = false,
        qsaClusterActive: Bool? = nil,
        denseMaxPairRows: Int? = nil
    ) -> Bool {
        _ = isStochastic
        guard maxDrafts > 0 else { return false }
        if isColdStreaming { return false }
        guard isApplicable else { return true }
        let mode = Self.envMoEFused1CBMode
        if mode == "0" || mode == "false" || mode == "off" { return false }
        if mode == "always" || mode == "1" || mode == "adaptive" { return true }
        let kPred = predictedOptimalDraftCount(
            maxDrafts: maxDrafts, minDrafts: 1, contextPosition: contextPosition,
            kvBytesPerElem: kvBytesPerElem, qsaPairwiseShared: qsaPairwiseShared,
            qsaClusterActive: qsaClusterActive, denseMaxPairRows: denseMaxPairRows
        )
        if kPred <= 5 { return true }
        return emaFullWindowRate >= 0.72 && kPred >= maxDrafts
    }

    /// Returns a copy with updated `draftOverheadBytes` (and optional BPWs / `denseMaxPairRows` / residency), preserving online statistics.
    public func withDraftOverheadBytes(
        _ bytes: Double,
        denseBits: Double? = nil,
        expertBits: Double? = nil,
        headBits: Double? = nil,
        denseMaxPairRows: Int? = nil,
        headMaxPairRows: Int? = nil,
        residentExpertsPerLayer: Int? = nil,
        coldStagingSlots: Int? = nil,
        coldMissCostMultiplier: Double? = nil,
        clearResidency: Bool = false
    ) -> QWMoECostDraftPolicy {
        let nextRes: Int? = {
            if clearResidency { return nil }
            if let r = residentExpertsPerLayer {
                return (r >= 0 && numExperts > 0 && r < numExperts) ? r : nil
            }
            return self.residentExpertsPerLayer
        }()
        let nextSlots: Int? = (nextRes != nil)
            ? ((coldStagingSlots ?? self.coldStagingSlots).flatMap { $0 > 0 ? $0 : nil })
            : nil
        let nextMult = coldMissCostMultiplier.flatMap { ($0.isFinite && $0 >= 1.0) ? $0 : nil }
            ?? self.coldMissCostMultiplier
        let nextMiss: Double? = {
            guard let r = nextRes, numExperts > 0 else { return nil }
            if nextRes == self.residentExpertsPerLayer, let existing = self.emaColdMissRate {
                return existing
            }
            return min(1.0, max(0.0, 1.0 - Double(r) / Double(numExperts)))
        }()
        let nextDenseBits = max(1.0, denseBits ?? self.denseBits)
        let nextExpertBits = max(1.0, expertBits ?? self.expertBits)
        let nextHeadBits = max(1.0, headBits ?? self.headBits)
        let nextTrunkBytes = trunkBytesPerStep * (nextDenseBits / max(1.0, self.denseBits))
        let nextHeadBytes = headBytesPerStep * (nextHeadBits / max(1.0, self.headBits))
        let nextExpertBytes = expertBytesPerUnique * (nextExpertBits / max(1.0, self.expertBits))
        return Self(
            copying: self,
            denseBits: nextDenseBits,
            expertBits: nextExpertBits,
            headBits: nextHeadBits,
            trunkBytesPerStep: nextTrunkBytes,
            headBytesPerStep: nextHeadBytes,
            expertBytesPerUnique: nextExpertBytes,
            draftOverheadBytes: max(0.0, bytes),
            denseMaxPairRows: max(1, denseMaxPairRows ?? self.denseMaxPairRows),
            headMaxPairRows: max(1, headMaxPairRows ?? self.headMaxPairRows),
            residentExpertsPerLayer: nextRes,
            coldStagingSlots: nextSlots,
            coldMissCostMultiplier: nextMult,
            emaColdMissRate: nextMiss,
            confidenceCalibration: confidenceCalibration,
            emaAcceptFraction: emaAcceptFraction,
            emaFullWindowRate: emaFullWindowRate,
            emaSuccesses: emaSuccesses,
            emaTrials: emaTrials
        )
    }

    private init(
        copying other: QWMoECostDraftPolicy,
        denseBits: Double? = nil,
        expertBits: Double? = nil,
        headBits: Double? = nil,
        trunkBytesPerStep: Double? = nil,
        headBytesPerStep: Double? = nil,
        expertBytesPerUnique: Double? = nil,
        draftOverheadBytes: Double,
        denseMaxPairRows: Int,
        headMaxPairRows: Int? = nil,
        residentExpertsPerLayer: Int?,
        coldStagingSlots: Int?,
        coldMissCostMultiplier: Double,
        emaColdMissRate: Double?,
        confidenceCalibration: Double,
        emaAcceptFraction: Double,
        emaFullWindowRate: Double,
        emaSuccesses: Double,
        emaTrials: Double
    ) {
        self.numExperts = other.numExperts
        self.expertsPerTok = other.expertsPerTok
        self.rawExpertsPerTok = other.rawExpertsPerTok
        let tb = trunkBytesPerStep ?? other.trunkBytesPerStep
        let hb = headBytesPerStep ?? other.headBytesPerStep
        self.denseBits = denseBits ?? other.denseBits
        self.expertBits = expertBits ?? other.expertBits
        self.headBits = headBits ?? other.headBits
        self.trunkBytesPerStep = tb
        self.headBytesPerStep = hb
        self.denseBytesPerStep = tb + hb
        self.expertBytesPerUnique = expertBytesPerUnique ?? other.expertBytesPerUnique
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
        self.denseMaxPairRows = max(1, denseMaxPairRows)
        self.headMaxPairRows = max(1, headMaxPairRows ?? other.headMaxPairRows)
        self.residentExpertsPerLayer = residentExpertsPerLayer
        self.coldStagingSlots = coldStagingSlots
        self.coldMissCostMultiplier = coldMissCostMultiplier
        self.emaColdMissRate = emaColdMissRate
        self.confidenceCalibration = confidenceCalibration
        self.emaAcceptFraction = emaAcceptFraction
        self.emaFullWindowRate = emaFullWindowRate
        self.emaSuccesses = emaSuccesses
        self.emaTrials = emaTrials
        self.envDisabled = other.envDisabled
        self.fixedWindow = other.fixedWindow
    }
}
