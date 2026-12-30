// QWLSAConfig+Roofline.swift — Physics-grounded roofline crossover model and
// online non-regression calibrator for dynamic Latent Sparse Attention activation.
import Foundation

/// Hardware roofline characteristics used to solve dense-vs-sparse LSA and flat-vs-coarse crossovers.
public struct QWLSARooflineHardware: Sendable, Equatable {
    public let readBandwidthBps: Double
    public let slcBudgetBytes: Int
    public let isMetal4NAX: Bool
    public let supportsSimdgroupMMA: Bool

    /// Compute-to-bandwidth ridge intensity (FLOPs/byte) for attention MMA/NAX tiles.
    public var ridgeIntensity: Double {
        if isMetal4NAX { return 100.0 }
        return supportsSimdgroupMMA ? 45.0 : 24.0
    }

    public init(
        readBandwidthBps: Double,
        slcBudgetBytes: Int = 24 << 20,
        isMetal4NAX: Bool,
        supportsSimdgroupMMA: Bool
    ) {
        self.readBandwidthBps = max(50e9, readBandwidthBps)
        self.slcBudgetBytes = max(6 << 20, slcBudgetBytes)
        self.isMetal4NAX = isMetal4NAX
        self.supportsSimdgroupMMA = supportsSimdgroupMMA
    }

    /// Derives fallback DRAM read bandwidth from GPU core tier when measured BW is absent.
    public static func estimatedBandwidthBps(gpuCores: Int) -> Double {
        if gpuCores >= 56 { return 800e9 }
        if gpuCores >= 32 { return 540e9 }
        if gpuCores >= 14 { return 270e9 }
        return 120e9
    }

    /// Reference Apple Silicon Max NAX hardware used for host-side defaults without HAL.
    public static let referenceNAX = QWLSARooflineHardware(
        readBandwidthBps: 585e9, slcBudgetBytes: 24 << 20, isMetal4NAX: true, supportsSimdgroupMMA: true
    )
}

/// Model, KV precision, index representation, loop reuse, and hardware inputs for Tier 1 LSA roofline solving.
public struct QWLSARooflineSpec: Sendable, Equatable {
    public let qHeads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let kvBitsPerElement: Int
    public let isMultiHeadDirect: Bool
    public let usesPolarKeys: Bool
    public let indexDim: Int
    public let sliceDim: Int
    public let loopReuseCount: Double
    public let hardware: QWLSARooflineHardware

    public init(
        qHeads: Int,
        kvHeads: Int,
        headDim: Int,
        kvBitsPerElement: Int,
        isMultiHeadDirect: Bool,
        usesPolarKeys: Bool,
        indexDim: Int = QWLSAConfig.defaultIndexDim,
        sliceDim: Int = 128,
        loopReuseCount: Double = 1.0,
        hardware: QWLSARooflineHardware = .referenceNAX
    ) {
        self.qHeads = max(1, qHeads)
        self.kvHeads = max(1, kvHeads)
        self.headDim = max(16, headDim)
        self.kvBitsPerElement = max(1, kvBitsPerElement)
        self.isMultiHeadDirect = isMultiHeadDirect
        self.usesPolarKeys = usesPolarKeys
        self.indexDim = max(16, indexDim)
        self.sliceDim = max(16, sliceDim)
        self.loopReuseCount = max(1.0, loopReuseCount)
        self.hardware = hardware
    }

    /// Physical DRAM bytes per KV scalar element (including per-group scale/bias overhead).
    public var kvBytesPerElement: Double {
        if kvBitsPerElement <= 4 { return 0.5625 }
        if kvBitsPerElement <= 8 { return 1.0625 }
        return 2.0
    }
}

/// Execution phase geometry for dense-vs-sparse roofline comparison.
public enum QWLSARooflinePhase: Sendable, Hashable {
    case prefill(rows: Int, usesNAX: Bool)
    case decode
    case verify(rows: Int, usesDenseNAX: Bool, usesTiledSparse: Bool)
}

/// Online self-calibrating multiplier (`kappa >= 1.0`) guarding future chips and thermal states.
/// Only updated on non-deterministic live traffic so greedy/seeded runs stay bit-exact.
public final class QWLSARooflineCalibrator: @unchecked Sendable {
    public enum PhaseBucket: Int, Sendable, Hashable {
        case prefill = 0
        case decode = 1
        case verify = 2
    }

    public struct Key: Sendable, Hashable {
        public let phase: PhaseBucket
        public let kvBits: Int
        public let rows: Int
        public init(phase: PhaseBucket, kvBits: Int, rows: Int = 1) {
            self.phase = phase
            self.kvBits = kvBits
            self.rows = max(1, rows)
        }
    }

    private struct Entry {
        var kappa: Double = 1.0
        var denseSecPerRow: Double = 0.0
        var slowStreak: Int = 0
        var calibratedNearCrossover: Bool = false
    }

    public static let minKappa: Double = 1.0
    public static let maxKappa: Double = 4.0
    public static let hysteresisFraction: Double = 0.10
    /// Whole-step regression tolerance above EMA dense latency before bumping `kappa`.
    public static let wholeStepRegressionTolerance: Double = 0.02

    private let lock = NSLock()
    private var entries: [Key: Entry] = [:]

    public init() {}

    public func kappa(for key: Key) -> Double {
        lock.withLock { entries[key]?.kappa ?? 1.0 }
    }

    /// Applies a 10% hysteresis band around `threshold` to prevent dense/sparse oscillation.
    public static func shouldActivateSparse(
        effectiveLength: Int,
        threshold: Int,
        wasPreviouslySparse: Bool
    ) -> Bool {
        guard threshold < Int.max / 8 else { return false }
        if wasPreviouslySparse {
            let release = Int((Double(threshold) * (1.0 - hysteresisFraction)).rounded())
            return effectiveLength >= release
        }
        return effectiveLength >= threshold
    }

    /// Observes a completed whole-step GPU duration and nudges `kappa *= 1.25` if sparse
    /// execution near crossover regresses above the dense pre-crossover EMA baseline.
    @discardableResult
    public func observe(
        key: Key,
        effectiveLength: Int,
        threshold: Int,
        wasSparse: Bool,
        gpuSecondsPerRow: Double,
        regressionTolerance: Double = QWLSARooflineCalibrator.wholeStepRegressionTolerance
    ) -> Double {
        guard gpuSecondsPerRow.isFinite, gpuSecondsPerRow > 0, threshold > 0, threshold < Int.max / 8 else {
            return kappa(for: key)
        }
        return lock.withLock {
            var e = entries[key] ?? Entry()
            let lowerBand = Int(Double(threshold) * 0.80)
            let upperSparse = Int(Double(threshold) * 1.35)
            if !wasSparse {
                if effectiveLength >= lowerBand && effectiveLength < threshold {
                    e.denseSecPerRow = e.denseSecPerRow > 0
                        ? (0.75 * e.denseSecPerRow + 0.25 * gpuSecondsPerRow)
                        : gpuSecondsPerRow
                    e.slowStreak = 0
                    e.calibratedNearCrossover = false
                }
            } else if effectiveLength >= threshold && effectiveLength <= upperSparse,
                      e.denseSecPerRow > 0, !e.calibratedNearCrossover {
                let mildTarget = (1.0 + max(0.0, regressionTolerance)) * e.denseSecPerRow
                let relaxTarget = (1.0 - QWLSAConfig.defaultRooflineSafetyMargin * 0.5) * e.denseSecPerRow
                if gpuSecondsPerRow > mildTarget {
                    e.slowStreak += 1
                    if e.slowStreak >= 2 {
                        e.kappa = min(Self.maxKappa, e.kappa * 1.25)
                        e.slowStreak = 0
                        e.calibratedNearCrossover = true
                    }
                } else {
                    e.slowStreak = 0
                    if e.kappa > Self.minKappa && gpuSecondsPerRow <= relaxTarget {
                        e.kappa = max(Self.minKappa, e.kappa * 0.92)
                    }
                    e.calibratedNearCrossover = true
                }
            }
            entries[key] = e
            return e.kappa
        }
    }
}

extension QWLSAConfig {
    /// Non-regression safety margin requiring sparse attention to beat dense by >= 9%.
    public static let defaultRooflineSafetyMargin: Double = 0.09

    /// Exact closed-form minimum effective sequence length `N*` at which sparse LSA beats
    /// dense attention by `safetyMargin`, clamped below by `denseBypassThreshold(forSequenceLength:)`.
    public func rooflineSparseThreshold(
        phase: QWLSARooflinePhase,
        spec: QWLSARooflineSpec,
        sequenceLength: Int,
        safetyMargin: Double = QWLSAConfig.defaultRooflineSafetyMargin,
        kappa: Double = 1.0
    ) -> Int {
        let kEff = denseBypassThreshold(forSequenceLength: sequenceLength)
        guard mode == .auto, !hasExplicitBudgetOverride else { return kEff }

        let tq: Double
        let mDense: Double
        let mSparse: Double
        let alphaGather: Double
        let nSel: Double
        let mSel: Double
        switch phase {
        case .prefill(let rows, let usesNAX):
            tq = Double(max(1, rows))
            if usesNAX && spec.hardware.isMetal4NAX {
                mDense = 64.0
                mSparse = 32.0
                alphaGather = 1.25
            } else if usesNAX && spec.hardware.supportsSimdgroupMMA {
                mDense = 32.0
                mSparse = 32.0
                alphaGather = 1.30
            } else {
                mDense = 16.0
                mSparse = 16.0
                alphaGather = 1.45
            }
            nSel = usesNAX ? ceil(tq / 32.0) : tq
            mSel = spec.isMultiHeadDirect ? 4.0 : 16.0
        case .decode:
            tq = 1.0
            mDense = 1.0
            mSparse = 1.0
            alphaGather = 1.65
            nSel = 1.0
            mSel = 1.0
        case .verify(let rows, let usesDenseNAX, let usesTiledSparse):
            tq = Double(max(1, rows))
            mDense = usesDenseNAX ? 16.0 : 4.0
            mSparse = usesTiledSparse ? (spec.hardware.isMetal4NAX ? 16.0 : 4.0) : 1.0
            alphaGather = usesTiledSparse ? (spec.hardware.isMetal4NAX ? 1.25 : 1.40) : 1.65
            nSel = usesTiledSparse ? 1.0 : tq
            mSel = usesTiledSparse ? 1.0 : (spec.isMultiHeadDirect ? 4.0 : 8.0)
        }

        let hq = Double(spec.qHeads)
        let hkv = Double(spec.kvHeads)
        let d = Double(spec.headDim)
        let bkv = spec.kvBytesPerElement
        let iStar = spec.hardware.ridgeIntensity
        let reuse = spec.loopReuseCount

        let cDense = 2.0 * hkv * d * bkv * ceil(tq / mDense) + (4.0 * hq * d * tq) / iStar
        let cSparse = alphaGather * (2.0 * hkv * d * bkv * ceil(tq / mSparse) + (4.0 * hq * d * tq) / iStar)

        let hIdx = spec.isMultiHeadDirect ? hkv : 1.0
        let dIdx = Double(spec.isMultiHeadDirect ? spec.sliceDim : spec.indexDim)
        let hSel = spec.isMultiHeadDirect ? hq : 1.0
        let bIdx = spec.usesPolarKeys ? 0.5625 : 2.0
        let cScore = (0.25 / reuse) * (hIdx * dIdx * bIdx * ceil(nSel / mSel) + (2.0 * hSel * dIdx * nSel) / iStar)

        // MH-LSA executes 5 barriers + 1 finalize per layer; SVD-LSA executes 3 barriers.
        let tauBarriers = spec.isMultiHeadDirect
            ? (spec.hardware.isMetal4NAX ? 30e-6 : 42e-6)
            : (spec.hardware.isMetal4NAX ? 22e-6 : 32e-6)
        let tauTopK = spec.isMultiHeadDirect ? 6e-6 : 4e-6
        let cFixed = (spec.hardware.readBandwidthBps / reuse) * (tauBarriers + nSel * tauTopK)

        let deltaC = (1.0 - max(0.0, min(0.5, safetyMargin))) * cDense - cScore
        guard deltaC > 0 else { return Int.max / 4 }
        let safeKappa = max(QWLSARooflineCalibrator.minKappa, min(QWLSARooflineCalibrator.maxKappa, kappa))
        let nStar = safeKappa * (cSparse * Double(kEff) + cFixed) / deltaC
        guard nStar.isFinite, nStar < Double(Int.max / 4) else { return Int.max / 4 }
        return max(kEff, Int(ceil(nStar)))
    }
}

/// Trained-indexer geometry and coarse-pruning parameters shared across MLA/DSA, QSA, sMQA, HCA, and MBSA.
public struct QWIndexerCoarseSpec: Sendable, Equatable {
    public let numIndexedLayers: Int
    public let indexHeads: Int
    public let indexDim: Int
    public let usesPolarSidecars: Bool
    public let usesNAXFlat: Bool
    public let usesZonoCone: Bool
    public let probeClusters: Int
    public let candCap: Int
    public let slcMaxPoolsCap: Int
    public let hardware: QWLSARooflineHardware

    public init(
        numIndexedLayers: Int,
        indexHeads: Int,
        indexDim: Int,
        usesPolarSidecars: Bool,
        usesNAXFlat: Bool,
        usesZonoCone: Bool = false,
        probeClusters: Int = 512,
        candCap: Int = 16_384,
        slcMaxPoolsCap: Int = 131_072,
        hardware: QWLSARooflineHardware = .referenceNAX
    ) {
        self.numIndexedLayers = max(1, numIndexedLayers)
        self.indexHeads = max(1, indexHeads)
        self.indexDim = max(16, indexDim)
        self.usesPolarSidecars = usesPolarSidecars
        self.usesNAXFlat = usesNAXFlat
        self.usesZonoCone = usesZonoCone
        self.probeClusters = max(16, probeClusters)
        self.candCap = max(256, candCap)
        self.slcMaxPoolsCap = max(16_384, slcMaxPoolsCap)
        self.hardware = hardware
    }

    public var bytesPerPool: Int {
        usesPolarSidecars ? (indexDim / 2 + 2) : max(2, indexDim * 2)
    }
}

/// Unified physics-grounded `flat Polar-LM4 <-> coarse e-means` crossover model for Tier 2 trained indexers.
/// Preserves trained Top-K `K_model` untouched; governs only when coarse+fine `e-means` beats exact flat scan.
public enum QWIndexerCoarseRoofline {
    public static let smallBatchRowCap: Int = 8

    /// Maximum pool count whose total indexed-layer footprint stays resident inside `1x SLC`.
    public static func slcFlatScanMaxPools(spec: QWIndexerCoarseSpec) -> Int {
        let raw = spec.hardware.slcBudgetBytes / max(1, spec.numIndexedLayers * spec.bytesPerPool)
        return max(16_384, min(spec.slcMaxPoolsCap, raw))
    }

    /// Closed-form minimum pool count at which coarse+fine `e-means` beats coalesced flat prefill scan.
    public static func prefillCoarseActivationPools(
        spec: QWIndexerCoarseSpec,
        rows: Int,
        safetyMargin: Double = QWLSAConfig.defaultRooflineSafetyMargin
    ) -> Int {
        let slcFloor = slcFlatScanMaxPools(spec: spec)
        let iStar = spec.hardware.ridgeIntensity
        let bPool = Double(spec.bytesPerPool)
        let dIdx = Double(spec.indexDim)
        let hIdx = Double(spec.indexHeads)
        let isZonoNAX = spec.usesNAXFlat && spec.usesZonoCone && spec.hardware.isMetal4NAX
        let mFlat: Double = (spec.usesNAXFlat && spec.hardware.isMetal4NAX)
            ? 8.0 : (spec.hardware.supportsSimdgroupMMA ? 4.0 : 2.0)
        let hFlat = isZonoNAX ? min(hIdx, 8.0) : hIdx
        let mCand = Double(min(spec.candCap, 16 * spec.probeClusters))
        let tauDelta = spec.hardware.isMetal4NAX ? 12e-6 : 18e-6
        let cFixed = spec.hardware.readBandwidthBps * tauDelta
        let clampedMargin = max(0.0, min(0.5, safetyMargin))

        func solve(forRows r: Int) -> Int {
            let tq = Double(max(1, r))
            let cFlat = bPool * ceil(tq / mFlat) + (2.0 * hFlat * dIdx * tq) / iStar + 8.0 * tq
            let cCoarse = (1.0 / 16.0) * ((2.0 * dIdx) * ceil(tq / mFlat) + (2.0 * hFlat * dIdx * tq) / iStar + 8.0 * tq)
            let cFinePerPool = 1.35 * (bPool * tq + (2.0 * hIdx * dIdx * tq) / iStar) + 12.0 * tq
            let deltaC = (1.0 - clampedMargin) * cFlat - cCoarse
            guard deltaC > 0 else { return Int.max / 4 }
            let nStar = (cFinePerPool * mCand + cFixed) / deltaC
            guard nStar.isFinite, nStar < Double(Int.max / 4) else { return Int.max / 4 }
            return max(slcFloor, Int(ceil(nStar)))
        }

        let steady = solve(forRows: max(rows, 512))
        if rows <= smallBatchRowCap { return slcFloor }
        if rows < 64 {
            // Smoothly blend small verify windows (rows=9..63) from 1x SLC to steady-state prefill without inversion.
            let frac = Double(rows - smallBatchRowCap) / Double(64 - smallBatchRowCap)
            let blended = Int((Double(slcFloor) + frac * Double(max(0, steady - slcFloor))).rounded())
            return max(slcFloor, min(steady, blended))
        }
        return min(steady, solve(forRows: rows))
    }

    /// Pool-count threshold for switching from exact flat scan to coarse `e-means` at `rows`.
    /// Small batches (`rows <= 8`) stay exact flat while working sets fit `1x SLC`; prefill uses the roofline crossover.
    public static func coarseActivationPools(
        spec: QWIndexerCoarseSpec,
        rows: Int,
        safetyMargin: Double = QWLSAConfig.defaultRooflineSafetyMargin
    ) -> Int {
        if rows <= smallBatchRowCap {
            return slcFlatScanMaxPools(spec: spec)
        }
        return prefillCoarseActivationPools(spec: spec, rows: rows, safetyMargin: safetyMargin)
    }

    /// Returns true when coarse `e-means` must or should run instead of flat scan (respecting `flatBufferCap`).
    public static func shouldUseCoarseEmeans(
        activePools: Int,
        flatBufferCap: Int? = nil,
        spec: QWIndexerCoarseSpec,
        rows: Int,
        safetyMargin: Double = QWLSAConfig.defaultRooflineSafetyMargin
    ) -> Bool {
        if let cap = flatBufferCap, activePools > cap { return true }
        return activePools >= coarseActivationPools(spec: spec, rows: rows, safetyMargin: safetyMargin)
    }
}
