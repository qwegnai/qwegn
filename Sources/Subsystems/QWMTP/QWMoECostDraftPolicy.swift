// QWMoECostDraftPolicy.swift — Geometry-parameterized lossless MoE expert-union
// cost-aware speculative draft truncation policy (zero model hardcoding).
import Foundation
import QWCore

public struct QWMoECostDraftPolicy: Sendable {
    public let numExperts: Int
    public let expertsPerTok: Int
    public let rawExpertsPerTok: Int
    public let denseBytesPerStep: Double
    public let expertBytesPerUnique: Double
    public let draftOverheadBytes: Double
    public let routingCorrelation: Double
    public private(set) var confidenceCalibration: Double = 1.0
    private let envDisabled: Bool
    private let fixedWindow: Bool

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
        let headBytes = Double(max(0, geometry.vocab)) * Double(max(1, geometry.hidden)) * tB
        self.denseBytesPerStep = trunkParams * visitScale * tB + headBytes
        if moeLayers > 0 && rawE > 0 && rawK > 0 && geometry.moeIntermediate > 0 {
            let coldFrac = Double(max(0, rawE - geometry.effectiveResidentExperts)) / Double(rawE)
            let routedPerLayer = 3.0 * Double(geometry.moeRoutedDim) * Double(geometry.moeIntermediate)
            self.expertBytesPerUnique = Double(moeLayers) * visitScale * routedPerLayer * eB * (1.0 + coldFrac * 34.0)
        } else {
            self.expertBytesPerUnique = 0.0
        }
        self.draftOverheadBytes = max(0.0, draftOverheadBytes)
        let rawRho = routingCorrelation ?? Self.defaultRoutingCorrelation
        self.routingCorrelation = (rawRho.isFinite && rawRho > 0.0 && rawRho <= 1.0) ? rawRho : 0.55
        self.envDisabled = envDisabled ?? Self.isEnvDisabled
        self.fixedWindow = fixedWindow
    }

    private static func accumulateTrunkAndMoELayers(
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
    public func verifyCostBytes(verifyRows m: Int) -> Double {
        let rows = max(1, m)
        let rowScale = 1.0 + 0.015 * Double(rows - 1)
        return denseBytesPerStep * rowScale + expertBytesPerUnique * expectedUniqueExperts(verifyRows: rows)
    }

    /// Picks lossless prefix length `k` in `minDrafts...draftProbs.count` maximizing
    /// `E[accepted + 1] / (draftOverheadBytes + verifyCostBytes(1 + k))`.
    public func optimalDraftCount(
        draftProbs: [Float],
        minDrafts: Int = 1,
        includeDraftOverhead: Bool = true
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
                let cost = max(1.0, baseOverhead + verifyCostBytes(verifyRows: 1 + k))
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

    /// Updates online calibration scalar using observed first-token acceptance vs predicted probability.
    public mutating func observe(draftProbs: [Float], verifiedDrafts: Int, accepted: Int) {
        guard verifiedDrafts > 0, !draftProbs.isEmpty else { return }
        let rawFirst = Double(draftProbs[0])
        let predFirst = max(0.05, rawFirst.isFinite ? rawFirst : 0.5)
        let obsFirst = accepted > 0 ? 1.0 : 0.0
        let targetScale = min(1.15, max(0.35, obsFirst / predFirst))
        confidenceCalibration = 0.90 * confidenceCalibration + 0.10 * targetScale
    }

    /// Resets online calibration scalar to neutral (`1.0`).
    public mutating func reset() {
        confidenceCalibration = 1.0
    }
}
