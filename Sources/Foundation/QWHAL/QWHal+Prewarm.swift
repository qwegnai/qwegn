// QWHal+Prewarm.swift — Batch parallel pipeline prewarming for QWHal.
import Foundation
import Metal
import os
import QWCore

public struct QWHalPipelineSpec: Hashable, Sendable {
    public let name: String
    public let isAQ4: Bool
    public let swigluClamp: QWSwiGLUClampSpec?
    public let fcDrafterRotated: Bool?
    public let fcHeadRotated: Bool?
    public let gdnNormSigmoid: Bool?
    public let gdnGateScale: Float?
    public let aqSingleRow: Bool
    public let aqRowBucket: UInt8
    public let hasSoftcap: Bool
    public let tile16DirectBias: Bool?
    public let swigluRotated: Bool?
    public let polarKPe: Bool
    public let kvModeCode: UInt8?

    public init(
        name: String,
        isAQ4: Bool = false,
        swigluClamp: QWSwiGLUClampSpec? = nil,
        fcDrafterRotated: Bool? = nil,
        fcHeadRotated: Bool? = nil,
        gdnNormSigmoid: Bool? = nil,
        gdnGateScale: Float? = nil,
        aqSingleRow: Bool = false,
        aqRowBucket: UInt8 = 0,
        hasSoftcap: Bool = false,
        tile16DirectBias: Bool? = nil,
        swigluRotated: Bool? = nil,
        polarKPe: Bool = false,
        kvModeCode: UInt8? = nil
    ) {
        self.name = name
        self.isAQ4 = isAQ4
        self.swigluClamp = swigluClamp
        self.fcDrafterRotated = fcDrafterRotated
        self.fcHeadRotated = fcHeadRotated
        self.gdnNormSigmoid = gdnNormSigmoid
        self.gdnGateScale = gdnGateScale
        self.aqSingleRow = aqSingleRow
        self.aqRowBucket = aqSingleRow ? 0 : aqRowBucket
        self.hasSoftcap = hasSoftcap
        self.tile16DirectBias = tile16DirectBias
        self.swigluRotated = swigluRotated
        self.polarKPe = polarKPe
        self.kvModeCode = kvModeCode
    }
}

public struct QWHalPrewarmResult: Sendable, Equatable {
    public let compiledCount: Int
    public let cachedCount: Int
    public let wallSeconds: Double

    public init(compiledCount: Int, cachedCount: Int, wallSeconds: Double) {
        self.compiledCount = compiledCount
        self.cachedCount = cachedCount
        self.wallSeconds = wallSeconds
    }
}

private struct CompiledPSOBox: @unchecked Sendable {
    let key: String
    let pso: any MTLComputePipelineState
}

private final class PrewarmSharedBox: @unchecked Sendable {
    let lock = NSLock()
    var firstError: (any Error)?
    var workerResults: [[CompiledPSOBox]]

    init(workers: Int) {
        self.workerResults = Array(repeating: [], count: workers)
    }

    func hasError() -> Bool {
        lock.withLock { firstError != nil }
    }

    func recordError(_ error: any Error) {
        lock.withLock {
            if firstError == nil { firstError = error }
        }
    }
}

extension QWHal {
    struct ResolvedPipelineSpec: Sendable {
        let key: String
        let name: String
        let isAQ4: Bool
        let customClamp: QWSwiGLUClampSpec?
        let fcDrafterRotated: Bool?
        let fcHeadRotated: Bool?
        let gdnNormSigmoid: Bool?
        let gdnGateScale: Float?
        let aqSingleRow: Bool
        let aqRowBucket: UInt8
        let hasSoftcap: Bool
        let tile16DirectBias: Bool?
        let swigluRotated: Bool?
        let polarKPe: Bool
        let kvModeCode: UInt8?
    }

    func resolvePipelineSpec(_ spec: QWHalPipelineSpec) -> ResolvedPipelineSpec {
        let defRot = weightBasis.rotatesActivations
        let effDB: Bool? = (spec.tile16DirectBias != nil && spec.tile16DirectBias != defRot) ? spec.tile16DirectBias : nil
        let effSR: Bool? = (spec.swigluRotated != nil && spec.swigluRotated != defRot) ? spec.swigluRotated : nil
        let dbTag = effDB.map { $0 ? "#db=1" : "#db=0" } ?? ""
        let srTag = effSR.map { $0 ? "#sr=1" : "#sr=0" } ?? ""
        let pkTag = spec.polarKPe ? "#pk" : ""
        let kvTag = spec.kvModeCode.map { "#kv\($0)" } ?? ""
        if let dr = spec.fcDrafterRotated, let hr = spec.fcHeadRotated,
           (dr != defRot || hr != defRot) {
            let key = "\(spec.name)#dr=\(dr ? 1 : 0)#hr=\(hr ? 1 : 0)\(dbTag)\(srTag)\(pkTag)\(kvTag)"
            return ResolvedPipelineSpec(
                key: key, name: spec.name, isAQ4: false, customClamp: nil,
                fcDrafterRotated: dr, fcHeadRotated: hr,
                gdnNormSigmoid: gdnNormSigmoidOverride, gdnGateScale: gdnGateScaleOverride,
                aqSingleRow: false, aqRowBucket: 0, hasSoftcap: false,
                tile16DirectBias: effDB, swigluRotated: effSR, polarKPe: spec.polarKPe, kvModeCode: spec.kvModeCode
            )
        }
        if spec.gdnNormSigmoid != nil || spec.gdnGateScale != nil {
            let effSig = spec.gdnNormSigmoid ?? gdnNormSigmoidOverride
            let effScale = spec.gdnGateScale ?? gdnGateScaleOverride
            if effSig != gdnNormSigmoidOverride || effScale != gdnGateScaleOverride {
                let sigTag = effSig.map { $0 ? "1" : "0" } ?? "d"
                let scaleTag = effScale.map { String($0.bitPattern, radix: 16) } ?? "d"
                let key = "\(spec.name)#gsig=\(sigTag)#gsc=\(scaleTag)\(dbTag)\(srTag)\(pkTag)\(kvTag)"
                return ResolvedPipelineSpec(
                    key: key, name: spec.name, isAQ4: false, customClamp: nil,
                    fcDrafterRotated: nil, fcHeadRotated: nil,
                    gdnNormSigmoid: effSig, gdnGateScale: effScale,
                    aqSingleRow: false, aqRowBucket: 0, hasSoftcap: false,
                    tile16DirectBias: effDB, swigluRotated: effSR, polarKPe: spec.polarKPe, kvModeCode: spec.kvModeCode
                )
            }
        }
        let effBucket: UInt8 = spec.aqSingleRow ? 0 : spec.aqRowBucket
        let aqTag = spec.isAQ4 ? "#aq4" : ""
        let m1Tag = spec.aqSingleRow ? "#m1" : (effBucket > 0 ? "#m\(effBucket)" : "")
        let scTag = spec.hasSoftcap ? "#sc" : ""
        let baseKey = "\(spec.name)\(aqTag)\(m1Tag)\(scTag)\(dbTag)\(srTag)\(pkTag)\(kvTag)"
        let defaultLim = Float(geometry.swigluLimit ?? 0.0)
        if let clamp = spec.swigluClamp, clamp.limit > 0 {
            if clamp.limit == defaultLim && !clamp.postSilu {
                return ResolvedPipelineSpec(
                    key: baseKey, name: spec.name, isAQ4: spec.isAQ4, customClamp: nil,
                    fcDrafterRotated: nil, fcHeadRotated: nil,
                    gdnNormSigmoid: gdnNormSigmoidOverride, gdnGateScale: gdnGateScaleOverride,
                    aqSingleRow: spec.aqSingleRow, aqRowBucket: effBucket, hasSoftcap: spec.hasSoftcap,
                    tile16DirectBias: effDB, swigluRotated: effSR, polarKPe: spec.polarKPe, kvModeCode: spec.kvModeCode
                )
            }
            let key = "\(baseKey)#sw=\(clamp.limit.bitPattern)\(clamp.postSilu ? "p" : "r")"
            return ResolvedPipelineSpec(
                key: key, name: spec.name, isAQ4: spec.isAQ4, customClamp: clamp,
                fcDrafterRotated: nil, fcHeadRotated: nil,
                gdnNormSigmoid: gdnNormSigmoidOverride, gdnGateScale: gdnGateScaleOverride,
                aqSingleRow: spec.aqSingleRow, aqRowBucket: effBucket, hasSoftcap: spec.hasSoftcap,
                tile16DirectBias: effDB, swigluRotated: effSR, polarKPe: spec.polarKPe, kvModeCode: spec.kvModeCode
            )
        } else if spec.swigluClamp != nil, defaultLim > 0 {
            return ResolvedPipelineSpec(
                key: "\(baseKey)#sw=0", name: spec.name, isAQ4: spec.isAQ4,
                customClamp: QWSwiGLUClampSpec(limit: 0, postSilu: false),
                fcDrafterRotated: nil, fcHeadRotated: nil,
                gdnNormSigmoid: gdnNormSigmoidOverride, gdnGateScale: gdnGateScaleOverride,
                aqSingleRow: spec.aqSingleRow, aqRowBucket: effBucket, hasSoftcap: spec.hasSoftcap,
                tile16DirectBias: effDB, swigluRotated: effSR, polarKPe: spec.polarKPe, kvModeCode: spec.kvModeCode
            )
        }
        return ResolvedPipelineSpec(
            key: baseKey, name: spec.name, isAQ4: spec.isAQ4, customClamp: nil,
            fcDrafterRotated: nil, fcHeadRotated: nil,
            gdnNormSigmoid: gdnNormSigmoidOverride, gdnGateScale: gdnGateScaleOverride,
            aqSingleRow: spec.aqSingleRow, aqRowBucket: effBucket, hasSoftcap: spec.hasSoftcap,
            tile16DirectBias: effDB, swigluRotated: effSR, polarKPe: spec.polarKPe, kvModeCode: spec.kvModeCode
        )
    }

    func compilePipelineUnlocked(_ resolved: ResolvedPipelineSpec) throws -> any MTLComputePipelineState {
        let constants = Self.makeFunctionConstants(
            geometry: geometry,
            isAQ4: resolved.isAQ4,
            swigluClamp: resolved.customClamp,
            weightBasis: weightBasis,
            fcDrafterRotated: resolved.fcDrafterRotated,
            fcHeadRotated: resolved.fcHeadRotated,
            gdnNormSigmoid: resolved.gdnNormSigmoid,
            gdnGateScale: resolved.gdnGateScale,
            aqSingleRow: resolved.aqSingleRow,
            aqRowBucket: resolved.aqRowBucket,
            lowGPR: caps.registerBudgetTier == .gpr96Pro,
            hasSoftcap: resolved.hasSoftcap,
            tile16DirectBias: resolved.tile16DirectBias,
            swigluRotated: resolved.swigluRotated,
            polarKPe: resolved.polarKPe,
            kvModeCode: resolved.kvModeCode
        )
        let fn: any MTLFunction
        do {
            fn = try metallib.makeFunction(name: resolved.name, constantValues: constants)
        } catch {
            throw QWHalError.kernelMissing(resolved.name)
        }
        return try device.makeComputePipelineState(function: fn)
    }

    static func durationSeconds(from start: ContinuousClock.Instant, to end: ContinuousClock.Instant) -> Double {
        let d = start.duration(to: end)
        return Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
    }

    /// Deduplicates `specs` by cache key and compiles missing PSOs concurrently outside `psoState`.
    @discardableResult
    public func prewarm(specs: [QWHalPipelineSpec]) throws -> QWHalPrewarmResult {
        var uniqueSpecs: [ResolvedPipelineSpec] = []
        uniqueSpecs.reserveCapacity(specs.count)
        var seenKeys = Set<String>()
        seenKeys.reserveCapacity(specs.count)
        for spec in specs {
            if !caps.isMetal4TensorCapable && QWNaxKernelRegistry.names.contains(spec.name) {
                continue
            }
            let resolved = resolvePipelineSpec(spec)
            if seenKeys.insert(resolved.key).inserted {
                uniqueSpecs.append(resolved)
            }
        }
        guard !uniqueSpecs.isEmpty else {
            return QWHalPrewarmResult(compiledCount: 0, cachedCount: 0, wallSeconds: 0)
        }

        let plannedSpecs = uniqueSpecs
        let missing: [ResolvedPipelineSpec] = psoState.withLock { state in
            state.lockCount += 1
            let m = plannedSpecs.filter { state.map[$0.key] == nil }
            let cached = plannedSpecs.count - m.count
            state.psoCachedCount += cached
            return m
        }
        let cachedCount = plannedSpecs.count - missing.count
        guard !missing.isEmpty else {
            return QWHalPrewarmResult(compiledCount: 0, cachedCount: cachedCount, wallSeconds: 0)
        }

        let t0 = ContinuousClock.now
        let maxWorkers = caps.maxWorkingSetBytes <= (16 << 30) ? 4 : 8
        let workers = min(missing.count, min(maxWorkers, max(1, ProcessInfo.processInfo.activeProcessorCount)))
        let box = PrewarmSharedBox(workers: workers)
        if workers <= 1 {
            var local: [CompiledPSOBox] = []
            local.reserveCapacity(missing.count)
            for item in missing {
                let pso = try autoreleasepool { try compilePipelineUnlocked(item) }
                local.append(CompiledPSOBox(key: item.key, pso: pso))
            }
            box.workerResults[0] = local
        } else {
            DispatchQueue.concurrentPerform(iterations: workers) { workerIdx in
                var local: [CompiledPSOBox] = []
                local.reserveCapacity((missing.count + workers - 1) / workers)
                var idx = workerIdx
                while idx < missing.count {
                    if box.hasError() { return }
                    do {
                        let pso = try autoreleasepool { try self.compilePipelineUnlocked(missing[idx]) }
                        local.append(CompiledPSOBox(key: missing[idx].key, pso: pso))
                    } catch {
                        box.recordError(error)
                        return
                    }
                    idx += workers
                }
                box.lock.withLock {
                    box.workerResults[workerIdx] = local
                }
            }
        }
        if let err = box.lock.withLock({ box.firstError }) {
            throw err
        }

        let wallSeconds = Self.durationSeconds(from: t0, to: ContinuousClock.now)
        let (inserted, newlyInserted): (Int, [CompiledPSOBox]) = psoState.withLock { state in
            state.lockCount += 1
            var count = 0
            var entries: [CompiledPSOBox] = []
            for chunk in box.workerResults {
                for entry in chunk {
                    if state.map[entry.key] == nil {
                        state.map[entry.key] = entry.pso
                        if Self.dumpPSOsEnabled { entries.append(entry) }
                        count += 1
                        if state.frozen {
                            state.postFreezeMissCount += 1
                            if state.postFreezeMissedKeys.count < 64 {
                                state.postFreezeMissedKeys.append(entry.key)
                            }
                        }
                    }
                }
            }
            state.psoCachedCount += max(0, missing.count - count)
            state.psoCompiledCount += count
            state.psoWallSeconds += wallSeconds
            if state.frozen && count > 0 { publishFrozenSnapshotLocked(&state) }
            return (count, entries)
        }
        QWHalPSOStats.add(wallSeconds)
        if !newlyInserted.isEmpty {
            emitPSODiagnosticsIfEnabled(newlyInserted.map { ($0.key, $0.pso) })
        }
        return QWHalPrewarmResult(
            compiledCount: inserted,
            cachedCount: cachedCount + (missing.count - inserted),
            wallSeconds: wallSeconds
        )
    }
}
