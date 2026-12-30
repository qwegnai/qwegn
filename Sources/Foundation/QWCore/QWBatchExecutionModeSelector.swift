// QWBatchExecutionModeSelector.swift — Context-aware physics roofline, Beta-Geometric posterior,
// bounded 1-step calibration probe, and Schmitt-trigger hysteresis across all runtimes.

import Foundation

public enum QWBatchExecutionMode: String, Sendable, Equatable {
    /// Non-speculative B-way parallel batched decode (`1` token/slot per pass).
    case batched
    /// Packed multi-session speculative verification (`sum(1 + k_i) <= rowBudget` in one trunk pass).
    case packedSpeculative
    /// Single-slot speculative round-robin (`1` slot at a time at full depth `k_max`).
    case speculativeRoundRobin
}

public enum QWBatchDrafterKind: String, Sendable, Equatable {
    case none
    case weightFree
    case nativeMTP
    case blockDiffusion
    case dspark
    case dfly

    public var priorAcceptRate: Double {
        switch self {
        case .none: return 0.0
        case .weightFree: return 0.45
        case .nativeMTP: return 0.65
        case .blockDiffusion: return 0.72
        case .dspark: return 0.68
        case .dfly: return 0.55
        }
    }
}

/// Per-slot acceptance observation from one speculative round (`0 <= accepted <= proposed`).
public struct QWBatchSlotSpecObservation: Sendable, Equatable {
    public let slotID: Int
    public let accepted: Int
    public let proposed: Int

    public init(slotID: Int, accepted: Int, proposed: Int) {
        self.slotID = slotID
        self.accepted = max(0, accepted)
        self.proposed = max(0, proposed)
    }
}

/// Architecture-derived multi-resource roofline geometry (strictly active matmul + KV bytes; zero model names).
public struct QWBatchRooflineGeometry: Sendable, Equatable {
    public let sharedTrunkBytes: Double
    public let numExperts: Int
    public let expertsPerTok: Int
    public let perExpertBytes: Double
    public let kvBytesPerToken: Double
    public let drafterStepBytes: Double
    public let lmHeadBytes: Double
    public let vocabSize: Int
    public let numLayers: Int
    public let dramBandwidthBps: Double
    public let drafterKind: QWBatchDrafterKind
    public let maxDrafts: Int
    public let trunkFixedOverheadMs: Double
    public let rowOverheadGreedyMs: Double
    public let rowOverheadStochasticMs: Double
    public let roundRobinSwitchMs: Double
    public let enterMargin: Double
    public let exitMargin: Double

    public init(
        sharedTrunkBytes: Double,
        numExperts: Int = 0,
        expertsPerTok: Int = 0,
        perExpertBytes: Double = 0,
        kvBytesPerToken: Double = 0,
        drafterStepBytes: Double = 0,
        lmHeadBytes: Double = 0,
        vocabSize: Int = 151_936,
        numLayers: Int = 64,
        dramBandwidthBps: Double = 585e9,
        drafterKind: QWBatchDrafterKind = .none,
        maxDrafts: Int = 0,
        trunkFixedOverheadMs: Double = 1.2,
        rowOverheadGreedyMs: Double = 0.65,
        rowOverheadStochasticMs: Double = 0.85,
        roundRobinSwitchMs: Double = 0.6,
        enterMargin: Double = 0.04,
        exitMargin: Double = 0.03
    ) {
        func nonNeg(_ v: Double, floor: Double = 0) -> Double {
            v.isFinite ? max(floor, v) : floor
        }
        self.sharedTrunkBytes = nonNeg(sharedTrunkBytes)
        self.numExperts = max(0, numExperts)
        self.expertsPerTok = max(0, expertsPerTok)
        self.perExpertBytes = nonNeg(perExpertBytes)
        self.kvBytesPerToken = nonNeg(kvBytesPerToken)
        self.drafterStepBytes = nonNeg(drafterStepBytes)
        self.lmHeadBytes = nonNeg(lmHeadBytes)
        self.vocabSize = max(1, vocabSize)
        self.numLayers = max(1, numLayers)
        self.dramBandwidthBps = nonNeg(dramBandwidthBps, floor: 1e9)
        self.drafterKind = drafterKind
        self.maxDrafts = max(0, maxDrafts)
        self.trunkFixedOverheadMs = nonNeg(trunkFixedOverheadMs)
        self.rowOverheadGreedyMs = nonNeg(rowOverheadGreedyMs)
        self.rowOverheadStochasticMs = nonNeg(rowOverheadStochasticMs)
        self.roundRobinSwitchMs = nonNeg(roundRobinSwitchMs)
        self.enterMargin = nonNeg(enterMargin)
        self.exitMargin = nonNeg(exitMargin)
    }

    /// Expected unique experts activated across `rows` tokens under uniform routing.
    public func effectiveUniqueExperts(rows: Int) -> Double {
        guard numExperts > 0, expertsPerTok > 0 else { return 0 }
        let e = Double(numExperts)
        let k = Double(min(expertsPerTok, numExperts))
        let r = Double(max(1, rows))
        return e * (1.0 - pow(1.0 - k / e, r))
    }

    /// Active trunk weight bytes read for `rows` tokens (L2-amortized dense tiles; coupon-collector MoE).
    public func activeTrunkBytes(rows: Int) -> Double {
        let clampedRows = max(1, rows)
        if numExperts > 0 {
            return sharedTrunkBytes + effectiveUniqueExperts(rows: clampedRows) * perExpertBytes
        }
        let extraTiles = Double(max(0, ((clampedRows + 15) / 16) - 1))
        return sharedTrunkBytes * (1.0 + 0.30 * extraTiles)
    }

    /// Per-step KV scan latency (ms) across all active slots (`totalKVTokens = sum_i L_i`).
    public func kvScanMs(totalKVTokens: Int) -> Double {
        guard totalKVTokens > 0, kvBytesPerToken > 0 else { return 0 }
        let effectiveBW = 0.72 * dramBandwidthBps
        return (Double(totalKVTokens) * kvBytesPerToken / effectiveBW) * 1000.0
    }

    /// Per-row compute/head overhead (ms) beyond weight streaming.
    public func perRowOverheadMs(isStochastic: Bool) -> Double {
        let layerScale = Double(numLayers) / 64.0
        let vocabScale = Double(vocabSize) / 151_936.0
        return rowOverheadGreedyMs * layerScale + (isStochastic ? rowOverheadStochasticMs * vocabScale : 0.0)
    }

    /// KV-free physics prior for trunk forward pass latency (ms) at `rows` rows.
    public func priorTrunkBaseMs(rows: Int, isStochastic: Bool) -> Double {
        let clampedRows = max(1, rows)
        let effectiveBW = 0.72 * dramBandwidthBps
        let memMs = (activeTrunkBytes(rows: clampedRows) / effectiveBW) * 1000.0
        return trunkFixedOverheadMs + memMs + Double(clampedRows) * perRowOverheadMs(isStochastic: isStochastic)
    }

    /// Marginal drafting + verify-row latency (ms) for adding 1 extra draft token to an already-drafting slot.
    public func marginalExtraDraftMs(isStochastic: Bool) -> Double {
        let rowMs = perRowOverheadMs(isStochastic: isStochastic)
        switch drafterKind {
        case .none:
            return Double.infinity
        case .weightFree:
            return rowMs
        case .nativeMTP:
            let effectiveBW = 0.72 * dramBandwidthBps
            let stepMemMs = ((drafterStepBytes + lmHeadBytes) / effectiveBW) * 1000.0
            return stepMemMs + (isStochastic ? 0.80 : 0.35) + rowMs
        case .blockDiffusion, .dspark, .dfly:
            return 0.15 + rowMs
        }
    }

    /// Physics prior for drafting a wave with per-slot draft counts `draftsPerSlot`.
    public func priorDraftWaveMs(draftsPerSlot: [Int], isStochastic: Bool) -> Double {
        let activeDrafts = draftsPerSlot.filter { $0 > 0 }
        guard !activeDrafts.isEmpty else { return 0 }
        let b = Double(activeDrafts.count)
        let totalK = Double(activeDrafts.reduce(0, +))
        let effectiveBW = 0.72 * dramBandwidthBps
        switch drafterKind {
        case .none:
            return 0
        case .weightFree:
            return 0.05 * b
        case .nativeMTP:
            let stepMemMs = ((drafterStepBytes + lmHeadBytes) / effectiveBW) * 1000.0
            let perStep = stepMemMs + (isStochastic ? 0.80 : 0.35)
            let perSlotSync = isStochastic ? 0.90 : 0.50
            return totalK * perStep + b * perSlotSync
        case .blockDiffusion:
            let passMemMs = ((drafterStepBytes + lmHeadBytes) / effectiveBW) * 1000.0
            let perSlotBase = passMemMs + 2.4 + (isStochastic ? 1.2 : 0.0)
            return b * perSlotBase + 0.15 * totalK
        case .dspark:
            let passMemMs = ((drafterStepBytes + lmHeadBytes) / effectiveBW) * 1000.0
            return b * (passMemMs + 2.0 + (isStochastic ? 1.0 : 0.0)) + 0.10 * totalK
        case .dfly:
            let passMemMs = ((drafterStepBytes + lmHeadBytes) / effectiveBW) * 1000.0
            return b * (passMemMs + 1.8 + (isStochastic ? 0.9 : 0.0))
        }
    }
}

/// Thread-safe physics roofline + hierarchical Beta-Geometric + 1-step calibration probe + Schmitt-trigger selector.
public final class QWBatchExecutionModeSelector: @unchecked Sendable {
    private struct BatchKey: Hashable {
        let rows: Int
        let isStochastic: Bool
    }

    private struct PackedKey: Hashable {
        let batchSize: Int
        let isStochastic: Bool
    }

    private struct SlotKey: Hashable {
        let slotID: Int
        let isStochastic: Bool
    }

    private struct BetaState {
        var a: Double
        var b: Double

        var mean: Double {
            let denom = a + b
            guard denom > 0 else { return 0.5 }
            return min(0.95, max(0.05, a / denom))
        }

        var stdDev: Double {
            let n = a + b
            guard n > 0 else { return 0.2 }
            let variance = (a * b) / (n * n * (n + 1.0))
            return sqrt(max(0.0, variance))
        }
    }

    public let geometry: QWBatchRooflineGeometry
    private let lock = NSLock()

    // Strictly partitioned greedy (false) vs stochastic (true) hierarchical mode priors.
    private var modeBeta: [Bool: BetaState]
    private var slotBeta: [SlotKey: BetaState] = [:]
    private var slotOrder: [SlotKey] = []

    // KV-free base hardware latency EMAs + sample counts.
    private var trunkScaleEMA: Double = 1.0
    private var batchBaseMsEMA: [BatchKey: Double] = [:]
    private var packedBaseMsEMA: [PackedKey: Double] = [:]
    private var packedSampleCount: [PackedKey: Int] = [:]
    private var singleSpecBaseMsEMA: [Bool: Double] = [:]
    private var singleSpecDraftsEMA: [Bool: Double] = [:]

    // 1-step calibration probe & Schmitt-trigger hysteresis state.
    private var warmProbeGranted: Set<PackedKey> = []
    private var activePackedKeys: Set<PackedKey> = []
    private var consecutivePackedLoss: [PackedKey: Int] = [:]
    private var activeRoundRobinKeys: Set<BatchKey> = []
    private var consecutiveRoundRobinLoss: [BatchKey: Int] = [:]

    private static let latencyEmaAlpha = 0.25
    private static let modePriorStrength = 4.0
    private static let modeGamma = 0.95
    private static let slotGamma = 0.92
    private static let probePlausibilityRatio = 0.70
    private static let exitHysteresisRounds = 4
    private static let maxTrackedSlots = 64

    public init(geometry: QWBatchRooflineGeometry) {
        self.geometry = geometry
        let p0 = min(0.92, max(0.08, geometry.drafterKind.priorAcceptRate))
        let initBeta = BetaState(
            a: Self.modePriorStrength * p0,
            b: Self.modePriorStrength * (1.0 - p0)
        )
        self.modeBeta = [false: initBeta, true: initBeta]
    }

    /// Expected committed tokens per round `mu(k, alpha) = (1 - alpha^(k+1)) / (1 - alpha)` for fractional `k >= 0`.
    public static func expectedTokensPerRound(drafts: Double, acceptRate: Double) -> Double {
        let k = max(0.0, drafts)
        let alpha = min(0.95, max(0.0, acceptRate))
        guard k > 0, alpha > 0 else { return 1.0 }
        return (1.0 - pow(alpha, k + 1.0)) / (1.0 - alpha)
    }

    /// Expected committed tokens per round `mu(k, alpha) = 1 + sum_{j=1..k} alpha^j`.
    public static func expectedTokensPerRound(drafts: Int, acceptRate: Double) -> Double {
        expectedTokensPerRound(drafts: Double(max(0, drafts)), acceptRate: acceptRate)
    }

    /// Greedily allocates per-slot packed draft depths `k_i` within `sum(1 + k_i) <= rowBudget`
    /// maximizing marginal expected tokens per unit marginal latency.
    public func allocatePackedDrafts(
        slotIDs: [Int],
        slotMaxDrafts: [Int],
        rowBudget: Int,
        isStochastic: Bool,
        totalKVTokens: Int = 0
    ) -> [Int] {
        let b = slotIDs.count
        guard b >= 2, b == slotMaxDrafts.count, rowBudget > b, geometry.drafterKind != .none else {
            return Array(repeating: 0, count: b)
        }
        return lock.withLock {
            let alphas = slotIDs.map { posteriorLocked(slotID: $0, isStochastic: isStochastic).mean }
            let baseMs = max(
                1.0,
                batchBaseMsLocked(rows: b, isStochastic: isStochastic)
                    + geometry.kvScanMs(totalKVTokens: totalKVTokens)
            )
            let baselineTokPerMs = Double(b) / baseMs
            let marginalMs = geometry.marginalExtraDraftMs(isStochastic: isStochastic)
            let perSlotCap = geometry.drafterKind == .nativeMTP ? (b <= 2 ? 3 : 2) : rowBudget

            var drafts = Array(repeating: 0, count: b)
            var freeRows = rowBudget - b
            // Seed 1 draft per eligible slot first so every slot amortizes the trunk/KV pass.
            for i in 0..<b where freeRows > 0 && slotMaxDrafts[i] >= 1 && perSlotCap >= 1 {
                drafts[i] = 1
                freeRows -= 1
            }
            // Greedily assign remaining Tile16 rows to the highest-marginal-gain slots.
            while freeRows > 0 {
                var bestIdx = -1
                var bestGain = 0.0
                for i in 0..<b {
                    let cap = min(slotMaxDrafts[i], perSlotCap)
                    guard drafts[i] < cap else { continue }
                    let marginalToks = pow(alphas[i], Double(drafts[i] + 1))
                    let gainPerMs = marginalMs > 0 ? (marginalToks / marginalMs) : marginalToks
                    if gainPerMs > bestGain {
                        bestGain = gainPerMs
                        bestIdx = i
                    }
                }
                guard bestIdx >= 0 else { break }
                // For autoregressive chain drafters, only add depth >= 2 when marginal rate strictly beats batch rate.
                if geometry.drafterKind == .nativeMTP && bestGain < baselineTokPerMs * 1.05 {
                    break
                }
                drafts[bestIdx] += 1
                freeRows -= 1
            }
            return drafts
        }
    }

    public func observeBatchStep(
        rows: Int,
        isStochastic: Bool,
        ms: Double,
        totalKVTokens: Int = 0
    ) {
        guard rows >= 1, ms.isFinite, ms > 0.1 else { return }
        let baseMs = max(0.2, ms - geometry.kvScanMs(totalKVTokens: totalKVTokens))
        let prior = geometry.priorTrunkBaseMs(rows: rows, isStochastic: isStochastic)
        let key = BatchKey(rows: rows, isStochastic: isStochastic)
        lock.withLock {
            if let prev = batchBaseMsEMA[key] {
                batchBaseMsEMA[key] = (1.0 - Self.latencyEmaAlpha) * prev + Self.latencyEmaAlpha * baseMs
            } else {
                batchBaseMsEMA[key] = baseMs
            }
            if prior > 0.1 {
                let ratio = min(3.0, max(0.35, baseMs / prior))
                trunkScaleEMA = (1.0 - Self.latencyEmaAlpha) * trunkScaleEMA + Self.latencyEmaAlpha * ratio
            }
        }
    }

    public func observePackedStep(
        batchSize: Int,
        totalDrafts: Int,
        isStochastic: Bool,
        ms: Double,
        totalKVTokens: Int = 0,
        slotObservations: [QWBatchSlotSpecObservation]
    ) {
        guard batchSize >= 2, totalDrafts >= 1, ms.isFinite, ms > 0.1 else { return }
        let baseMs = max(0.2, ms - geometry.kvScanMs(totalKVTokens: totalKVTokens))
        let key = PackedKey(batchSize: batchSize, isStochastic: isStochastic)
        lock.withLock {
            let priorCount = packedSampleCount[key] ?? 0
            if priorCount <= 1 {
                // Step 2 replaces cold step-1 PSO/scratch warmup latency cleanly.
                packedBaseMsEMA[key] = baseMs
            } else if let prev = packedBaseMsEMA[key] {
                packedBaseMsEMA[key] = (1.0 - Self.latencyEmaAlpha) * prev + Self.latencyEmaAlpha * baseMs
            } else {
                packedBaseMsEMA[key] = baseMs
            }
            packedSampleCount[key] = priorCount + 1
            recordSpecObservationsLocked(slotObservations, isStochastic: isStochastic)
        }
    }

    public func observeSingleSpecStep(
        slotID: Int = 0,
        isStochastic: Bool,
        roundMs: Double,
        accepted: Int,
        proposed: Int,
        kvTokens: Int = 0
    ) {
        guard roundMs.isFinite, roundMs > 0.1 else { return }
        let baseMs = max(0.2, roundMs - geometry.kvScanMs(totalKVTokens: kvTokens))
        lock.withLock {
            if let prev = singleSpecBaseMsEMA[isStochastic] {
                singleSpecBaseMsEMA[isStochastic] =
                    (1.0 - Self.latencyEmaAlpha) * prev + Self.latencyEmaAlpha * baseMs
            } else {
                singleSpecBaseMsEMA[isStochastic] = baseMs
            }
            if proposed > 0 {
                let dProp = Double(proposed)
                if let prevD = singleSpecDraftsEMA[isStochastic] {
                    singleSpecDraftsEMA[isStochastic] =
                        (1.0 - Self.latencyEmaAlpha) * prevD + Self.latencyEmaAlpha * dProp
                } else {
                    singleSpecDraftsEMA[isStochastic] = dProp
                }
                recordSpecObservationsLocked(
                    [QWBatchSlotSpecObservation(slotID: slotID, accepted: accepted, proposed: proposed)],
                    isStochastic: isStochastic
                )
            }
        }
    }

    /// Selects the winning batch execution mode using multi-resource roofline, Beta posteriors,
    /// bounded 1-step calibration probe (when unmeasured & plausible), and Schmitt-trigger hysteresis.
    public func selectMode(
        slotIDs: [Int],
        packedDraftsPerSlot: [Int],
        isStochastic: Bool,
        supportsBatched: Bool,
        supportsPacked: Bool,
        supportsRoundRobin: Bool,
        effectiveKVTokens: [Int] = [],
        packedEffectiveKVTokens: [Int]? = nil,
        allowCalibrationProbe: Bool = true,
        mutateHysteresis: Bool = true
    ) -> QWBatchExecutionMode {
        let b = max(1, slotIDs.count)
        let totalKV = effectiveKVTokens.reduce(0) { $0 + max(0, $1) }
        let packedTotalKV = (packedEffectiveKVTokens ?? effectiveKVTokens).reduce(0) { $0 + max(0, $1) }
        let maxSlotKV = (packedEffectiveKVTokens ?? effectiveKVTokens).max().map { max(0, $0) } ?? 0
        let totalDrafts = packedDraftsPerSlot.reduce(0) { $0 + max(0, $1) }
        return lock.withLock {
            let kvMsBatch = geometry.kvScanMs(totalKVTokens: totalKV)
            let kvMsPacked = geometry.kvScanMs(totalKVTokens: packedTotalKV)
            let batchedTPS: Double
            if supportsBatched {
                let tBatch = batchBaseMsLocked(rows: b, isStochastic: isStochastic) + kvMsBatch
                batchedTPS = tBatch > 0 ? (Double(b) * 1000.0 / tBatch) : 0
            } else {
                batchedTPS = 0
            }

            let posteriors = slotIDs.map { posteriorLocked(slotID: $0, isStochastic: isStochastic) }
            let roundRobinTPS = roundRobinTPSLocked(
                posteriors: posteriors, isStochastic: isStochastic,
                supportsRoundRobin: supportsRoundRobin, maxSlotKV: maxSlotKV
            )

            let rrKey = BatchKey(rows: b, isStochastic: isStochastic)
            let pKey = PackedKey(batchSize: b, isStochastic: isStochastic)
            if supportsPacked && b >= 2 && totalDrafts >= 1 && geometry.drafterKind != .none {
                let (packedMeanTPS, packedLcbTPS, hasMeasurement) = packedTPSLocked(
                    key: pKey, draftsPerSlot: packedDraftsPerSlot, posteriors: posteriors,
                    isStochastic: isStochastic, kvMs: kvMsPacked
                )
                if !hasMeasurement {
                    if allowCalibrationProbe
                        && (!supportsBatched || packedMeanTPS >= batchedTPS * Self.probePlausibilityRatio)
                        && (!supportsRoundRobin || packedMeanTPS >= roundRobinTPS * Self.probePlausibilityRatio)
                    {
                        if mutateHysteresis {
                            activeRoundRobinKeys.remove(rrKey)
                            consecutiveRoundRobinLoss[rrKey] = 0
                        }
                        return .packedSpeculative
                    }
                    if !allowCalibrationProbe
                        && (!supportsBatched || packedMeanTPS > batchedTPS * (1.0 + geometry.enterMargin))
                        && (!supportsRoundRobin || packedMeanTPS > roundRobinTPS * (1.0 + geometry.enterMargin))
                    {
                        if mutateHysteresis {
                            activeRoundRobinKeys.remove(rrKey)
                            consecutiveRoundRobinLoss[rrKey] = 0
                        }
                        return .packedSpeculative
                    }
                } else {
                    let pickedPacked = decideCalibratedPackedLocked(
                        key: pKey, packedMeanTPS: packedMeanTPS, packedLcbTPS: packedLcbTPS,
                        batchedTPS: batchedTPS, roundRobinTPS: roundRobinTPS,
                        supportsBatched: supportsBatched, supportsRoundRobin: supportsRoundRobin,
                        mutateHysteresis: mutateHysteresis
                    )
                    if pickedPacked {
                        if mutateHysteresis {
                            activeRoundRobinKeys.remove(rrKey)
                            consecutiveRoundRobinLoss[rrKey] = 0
                        }
                        return .packedSpeculative
                    }
                }
            } else if allowCalibrationProbe && !supportsPacked && supportsBatched && b >= 2 {
                // Symmetric 1-step batched calibration on non-packed runtimes before comparing against single-spec.
                if batchBaseMsEMA[rrKey] == nil && singleSpecBaseMsEMA[isStochastic] != nil {
                    return .batched
                }
            }

            if supportsRoundRobin {
                guard supportsBatched else { return .speculativeRoundRobin }
                if activeRoundRobinKeys.contains(rrKey) {
                    if roundRobinTPS >= batchedTPS * (1.0 - geometry.exitMargin) {
                        if mutateHysteresis { consecutiveRoundRobinLoss[rrKey] = 0 }
                        return .speculativeRoundRobin
                    }
                    let prev = consecutiveRoundRobinLoss[rrKey] ?? 0
                    let streak = mutateHysteresis ? (prev + 1) : prev
                    if mutateHysteresis { consecutiveRoundRobinLoss[rrKey] = streak }
                    if streak < Self.exitHysteresisRounds {
                        return .speculativeRoundRobin
                    }
                    if mutateHysteresis {
                        activeRoundRobinKeys.remove(rrKey)
                        consecutiveRoundRobinLoss[rrKey] = 0
                    }
                    return .batched
                }
                if roundRobinTPS > batchedTPS * (1.0 + geometry.enterMargin) {
                    if mutateHysteresis {
                        activeRoundRobinKeys.insert(rrKey)
                        consecutiveRoundRobinLoss[rrKey] = 0
                    }
                    return .speculativeRoundRobin
                }
            }
            return supportsBatched ? .batched : .speculativeRoundRobin
        }
    }

    private func batchBaseMsLocked(rows: Int, isStochastic: Bool) -> Double {
        let key = BatchKey(rows: rows, isStochastic: isStochastic)
        if let obs = batchBaseMsEMA[key] { return obs }
        return geometry.priorTrunkBaseMs(rows: rows, isStochastic: isStochastic) * trunkScaleEMA
    }

    private func roundRobinTPSLocked(
        posteriors: [BetaState],
        isStochastic: Bool,
        supportsRoundRobin: Bool,
        maxSlotKV: Int
    ) -> Double {
        guard supportsRoundRobin, geometry.maxDrafts >= 1, geometry.drafterKind != .none else { return 0 }
        let baseMs: Double
        if let obs = singleSpecBaseMsEMA[isStochastic] {
            baseMs = obs
        } else {
            let kMax = geometry.maxDrafts
            let tDraft1 = geometry.priorDraftWaveMs(draftsPerSlot: [kMax], isStochastic: isStochastic)
            let tTrunk1 = geometry.priorTrunkBaseMs(rows: 1 + kMax, isStochastic: isStochastic) * trunkScaleEMA
            baseMs = tDraft1 + tTrunk1
        }
        let denom = baseMs + geometry.kvScanMs(totalKVTokens: maxSlotKV) + geometry.roundRobinSwitchMs
        guard denom > 0 else { return 0 }
        let effDrafts = singleSpecDraftsEMA[isStochastic] ?? Double(geometry.maxDrafts)
        let avgMuMax: Double
        if posteriors.isEmpty {
            let alpha = (modeBeta[isStochastic] ?? BetaState(a: 2.0, b: 2.0)).mean
            avgMuMax = Self.expectedTokensPerRound(drafts: effDrafts, acceptRate: alpha)
        } else {
            var sum = 0.0
            for p in posteriors {
                sum += Self.expectedTokensPerRound(drafts: effDrafts, acceptRate: p.mean)
            }
            avgMuMax = sum / Double(posteriors.count)
        }
        return avgMuMax * 1000.0 / denom
    }

    private func packedTPSLocked(
        key: PackedKey,
        draftsPerSlot: [Int],
        posteriors: [BetaState],
        isStochastic: Bool,
        kvMs: Double
    ) -> (meanTPS: Double, lcbTPS: Double, hasMeasurement: Bool) {
        let baseMs: Double
        let hasMeasurement: Bool
        if let obs = packedBaseMsEMA[key] {
            baseMs = obs
            hasMeasurement = true
        } else {
            let totalRows = draftsPerSlot.reduce(0) { $0 + 1 + max(0, $1) }
            let tDraft = geometry.priorDraftWaveMs(draftsPerSlot: draftsPerSlot, isStochastic: isStochastic)
            let tTrunk = geometry.priorTrunkBaseMs(rows: totalRows, isStochastic: isStochastic) * trunkScaleEMA
            baseMs = tDraft + tTrunk
            hasMeasurement = false
        }
        let denom = baseMs + kvMs
        guard denom > 0 else { return (0, 0, hasMeasurement) }
        var sumMean = 0.0
        var sumLcb = 0.0
        for i in 0..<draftsPerSlot.count {
            let k = max(0, draftsPerSlot[i])
            let p = i < posteriors.count ? posteriors[i] : (modeBeta[isStochastic] ?? BetaState(a: 2.0, b: 2.0))
            sumMean += Self.expectedTokensPerRound(drafts: k, acceptRate: p.mean)
            let lcbAlpha = max(0.05, p.mean - 0.5 * p.stdDev)
            sumLcb += Self.expectedTokensPerRound(drafts: k, acceptRate: lcbAlpha)
        }
        return (sumMean * 1000.0 / denom, sumLcb * 1000.0 / denom, hasMeasurement)
    }

    private func decideCalibratedPackedLocked(
        key: PackedKey,
        packedMeanTPS: Double,
        packedLcbTPS: Double,
        batchedTPS: Double,
        roundRobinTPS: Double,
        supportsBatched: Bool,
        supportsRoundRobin: Bool,
        mutateHysteresis: Bool
    ) -> Bool {
        let samples = packedSampleCount[key] ?? 0
        let rrFloor = supportsRoundRobin ? roundRobinTPS : 0.0
        let refTPS = supportsBatched ? max(batchedTPS, rrFloor) : rrFloor
        if activePackedKeys.contains(key) {
            if packedMeanTPS >= refTPS * (1.0 - geometry.exitMargin) {
                if mutateHysteresis { consecutivePackedLoss[key] = 0 }
                return true
            }
            let prev = consecutivePackedLoss[key] ?? 0
            let streak = mutateHysteresis ? (prev + 1) : prev
            if mutateHysteresis { consecutivePackedLoss[key] = streak }
            if streak >= Self.exitHysteresisRounds {
                if mutateHysteresis {
                    activePackedKeys.remove(key)
                    consecutivePackedLoss[key] = 0
                }
                return false
            }
            return true
        }
        // Immediately after step-1 probe: exit fast if clearly losing (<94%), take 1 warm confirmation step if borderline.
        if samples == 1 {
            if packedMeanTPS > refTPS * (1.0 + geometry.enterMargin) {
                if mutateHysteresis {
                    activePackedKeys.insert(key)
                    warmProbeGranted.insert(key)
                    consecutivePackedLoss[key] = 0
                }
                return true
            }
            if packedMeanTPS >= refTPS * 0.94 && !warmProbeGranted.contains(key) {
                if mutateHysteresis { warmProbeGranted.insert(key) }
                return true
            }
            return false
        }
        let candidateTPS = samples <= 2 ? packedMeanTPS : packedLcbTPS
        if candidateTPS > refTPS * (1.0 + geometry.enterMargin) {
            if mutateHysteresis {
                activePackedKeys.insert(key)
                consecutivePackedLoss[key] = 0
            }
            return true
        }
        return false
    }

    private func posteriorLocked(slotID: Int, isStochastic: Bool) -> BetaState {
        let sKey = SlotKey(slotID: slotID, isStochastic: isStochastic)
        if let state = slotBeta[sKey] { return state }
        let priorMean = (modeBeta[isStochastic] ?? BetaState(a: 2.0, b: 2.0)).mean
        return BetaState(
            a: Self.modePriorStrength * priorMean,
            b: Self.modePriorStrength * (1.0 - priorMean)
        )
    }

    private func recordSpecObservationsLocked(
        _ observations: [QWBatchSlotSpecObservation],
        isStochastic: Bool
    ) {
        let valid = observations.filter { $0.proposed > 0 }
        guard !valid.isEmpty else { return }

        let p0 = min(0.92, max(0.08, geometry.drafterKind.priorAcceptRate))
        let baseA0 = Self.modePriorStrength * p0
        let baseB0 = Self.modePriorStrength * (1.0 - p0)
        var modeState = modeBeta[isStochastic] ?? BetaState(a: baseA0, b: baseB0)

        var sumS = 0.0
        var sumF = 0.0
        for obs in valid {
            let s = Double(min(obs.accepted, obs.proposed))
            let f = obs.accepted < obs.proposed ? 1.0 : 0.0
            sumS += s
            sumF += f

            let sKey = SlotKey(slotID: obs.slotID, isStochastic: isStochastic)
            let cur = slotBeta[sKey] ?? BetaState(
                a: Self.modePriorStrength * modeState.mean,
                b: Self.modePriorStrength * (1.0 - modeState.mean)
            )
            let shrinkA = (1.0 - Self.slotGamma) * Self.modePriorStrength * modeState.mean
            let shrinkB = (1.0 - Self.slotGamma) * Self.modePriorStrength * (1.0 - modeState.mean)
            slotBeta[sKey] = BetaState(
                a: Self.slotGamma * cur.a + shrinkA + s,
                b: Self.slotGamma * cur.b + shrinkB + f
            )
            if !slotOrder.contains(sKey) {
                slotOrder.append(sKey)
                if slotOrder.count > Self.maxTrackedSlots {
                    let dropped = slotOrder.removeFirst()
                    slotBeta.removeValue(forKey: dropped)
                }
            }
        }

        let invN = 1.0 / Double(valid.count)
        modeState = BetaState(
            a: Self.modeGamma * modeState.a + (1.0 - Self.modeGamma) * baseA0 + sumS * invN,
            b: Self.modeGamma * modeState.b + (1.0 - Self.modeGamma) * baseB0 + sumF * invN
        )
        modeBeta[isStochastic] = modeState
    }
}
