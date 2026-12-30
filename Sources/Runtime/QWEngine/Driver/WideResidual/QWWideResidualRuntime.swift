// QWWideResidualRuntime.swift — Inference runtime, admission, MTP, and sampling for WideResidual trunks.
import Foundation
import Metal
import QWCore
import QWHAL
import QWHead
import QWKV
import QWMTP
import QWQuant

final class QWWideResidualRuntime: @unchecked Sendable {
    let descriptor: QWModelDescriptor
    let wrConfig: QWModelDescriptor.WideResidualConfig
    let geometry: QWModelGeometry
    let plan: QWEnginePlan
    let weightFormat: QWWeightFormat
    let weightFormatDeclineReason: String?
    let hal: QWHal
    let weights: QWWideResidualWeights
    let session: QWWideResidualSession
    let forwardPass: QWWideResidualForward
    let mtpRunner: QWWideResidualMTP?
    let requestedMtpDrafts: Int
    let activeMtpDrafts: Int
    var configuredRelaxedMinProb: Double
    let configuredPrefillChunkSize: Int
    let prefixCache: QWWideResidualPrefixCache
    let capacity: Int
    let capacityPlan: QWCapacityPlan
    let capacityLogMessage: String
    let kvMode: QWKVMode
    let rawKVMode: String

    let execLock = NSLock()
    let stateLock = NSLock()
    let configuredOSReserveGiB: Double?
    var _onCacheEvent: (@Sendable (QWPrefixCacheEvent) -> Void)?
    var _gpuTurnArbitrator: QWGPUTurnArbitrator?
    var _lastResult: QWGenerationResult?
    let loadTiming: QWLoadTimingBreakdown

    init(
        packPath: String,
        maxTokens: Int,
        kvMode: QWKVMode,
        rawKVMode: String,
        osReserveGiB: Double?,
        prewarmDoors: [String],
        prefixCacheWarmByteLimit: Int,
        maxConcurrentSessions: Int,
        mtpDrafts: Int = 0,
        prefillChunkSize: Int = QWWideResidualSession.maxPrefillChunk,
        mtpRelaxedMinProb: Double = 0.0,
        lsaConfig: QWLSAConfig = QWLSAConfig()
    ) throws {
        let tLoad0 = ContinuousClock.now
        self.configuredOSReserveGiB = osReserveGiB
        self.configuredRelaxedMinProb = mtpRelaxedMinProb
        let expanded = (packPath as NSString).expandingTildeInPath
        let location = try QWModelLocation(url: URL(fileURLWithPath: expanded))
        let desc = try QWModelDescriptor.decode(configJSON: Data(contentsOf: location.assets.appendingPathComponent("config.json")))
        guard let wrCfg = desc.wideResidualConfig else {
            throw QWWideResidualError.missingConfig("descriptor has no wideResidualConfig")
        }
        let kvModeRaw: UInt32
        switch rawKVMode {
        case "f16": kvModeRaw = 0
        case "q8": kvModeRaw = 1
        case "q4": kvModeRaw = 2
        default: throw QWEngineDriverError.unsupportedKVMode(rawKVMode)
        }
        self.descriptor = desc
        self.wrConfig = wrCfg
        self.kvMode = kvMode
        self.rawKVMode = rawKVMode
        self.geometry = QWModelGeometry(descriptor: desc)

        let pack = try QWQuant.Pack(url: location.weights, descriptor: desc)
        let root = QWModelRoot(url: URL(fileURLWithPath: expanded))
        let hasMTPEntry = (try? pack.entry("mtp.norm_e.weight")) != nil
        let mtpCap = desc.mtpConfig?.depth ?? desc.mtpLayers
        let clampedDrafts = max(0, min(max(0, mtpCap), mtpDrafts))
        self.requestedMtpDrafts = mtpDrafts
        self.activeMtpDrafts = (hasMTPEntry && clampedDrafts > 0) ? clampedDrafts : 0

        let formatChoice = try QWEngineDriver.weightFormatChoice(
            for: root, quantization: desc.quantization, geometry: geometry,
            mtpDrafts: activeMtpDrafts, pack: pack
        )
        self.weightFormat = formatChoice.format
        self.weightFormatDeclineReason = formatChoice.declineReason

        let attrs = try? FileManager.default.attributesOfItem(atPath: location.weights.path)
        let fileBytes: Int
        if let size = attrs?[.size] as? Int {
            fileBytes = size
        } else {
            fileBytes = try QWAdmissionPlan.modelResidentBytes(descriptor: desc)
        }
        let hal = try QWHal(geometry: geometry, weightBasis: formatChoice.format.basis)
        self.hal = hal
        let availBytes = QWCapacityBudget.availableBytes(osReserveGiB: osReserveGiB)
        var resolvedMZF = QWWideResidualSession.resolveMZFMode(
            smqaConfig: desc.sparseMQAConfig,
            explicit: lsaConfig.mzfMode.isExplicitOverride ? lsaConfig.mzfMode : nil,
            isMetal4TensorCapable: hal.caps.isMetal4TensorCapable,
            supportsSimdgroupMMA: hal.caps.supportsSimdgroupMMA
        )
        var (effectiveChunk, sizing) = try Self.resolveEffectivePrefillChunk(
            requested: prefillChunkSize,
            descriptor: desc, baseModelBytes: fileBytes, rawKVMode: rawKVMode,
            requestedTokens: maxTokens,
            hasMTP: hasMTPEntry && activeMtpDrafts > 0, mtpDrafts: activeMtpDrafts,
            availableBytes: availBytes, mzfMode: resolvedMZF,
            isMetal4TensorCapable: hal.caps.isMetal4TensorCapable,
            supportsSimdgroupMMA: hal.caps.supportsSimdgroupMMA
        )
        if !sizing.capacityPlan.fits,
           !hal.caps.isMetal4TensorCapable,
           hal.caps.supportsSimdgroupMMA,
           !lsaConfig.mzfMode.isExplicitOverride,
           resolvedMZF == .off {
            let promotedMZF = QWWideResidualSession.resolveMZFMode(
                smqaConfig: desc.sparseMQAConfig,
                explicit: nil,
                isMetal4TensorCapable: false,
                supportsSimdgroupMMA: true,
                m1m4UMAPromote: true
            )
            if promotedMZF.usesPolarSidecars {
                resolvedMZF = promotedMZF
                (effectiveChunk, sizing) = try Self.resolveEffectivePrefillChunk(
                    requested: prefillChunkSize,
                    descriptor: desc, baseModelBytes: fileBytes, rawKVMode: rawKVMode,
                    requestedTokens: maxTokens,
                    hasMTP: hasMTPEntry && activeMtpDrafts > 0, mtpDrafts: activeMtpDrafts,
                    availableBytes: availBytes, mzfMode: resolvedMZF,
                    isMetal4TensorCapable: false,
                    supportsSimdgroupMMA: true
                )
            }
        }
        guard sizing.capacityPlan.fits else {
            throw QWEngineError.state("WideResidual context \(maxTokens) exceeds memory budget (max=\(sizing.capacityPlan.maxFittingContext))")
        }
        self.capacity = sizing.finalCap
        self.capacityPlan = sizing.capacityPlan
        self.capacityLogMessage = try QWEngineBootstrap.admit(
            weightsBytes: sizing.weightsEst, fixedScratchBytes: sizing.fixedScratchEst,
            kvMode: rawKVMode, perTokenBytes: sizing.perTokBytes,
            maxTokens: sizing.finalCap, totalPlannedBytes: sizing.totalPlannedBytes,
            availableBytes: sizing.availableBytes, osReserveGiB: osReserveGiB
        )
        self.plan = try QWEngineBootstrap.makePlan(
            geometry: geometry, packPath: expanded,
            prefillChunkRows: min(8192, max(32, effectiveChunk)), kvStorageMode: rawKVMode
        )

        _ = try hal.prewarm(specs: QWRuntimeDoorPlanner.planWideResidual(
            geometry: geometry, halCaps: hal.caps, kvMode: kvMode,
            pack: pack, hasMTP: hasMTPEntry && activeMtpDrafts > 0,
            weightBasis: hal.weightBasis
        ))

        let tWeights0 = ContinuousClock.now
        let weights = try QWWideResidualWeights(
            qwp: pack, device: hal.device, descriptor: desc,
            wideResidual: wrCfg, gdpCfg: desc.gdpConfig, smqaCfg: desc.sparseMQAConfig,
            loadMTP: hasMTPEntry && activeMtpDrafts > 0
        )
        let tScratch0 = ContinuousClock.now
        let session = try QWWideResidualSession(
            device: hal.device, descriptor: desc, wrConfig: wrCfg,
            gdpConfig: desc.gdpConfig, smqaConfig: desc.sparseMQAConfig,
            hasMTP: weights.mtp != nil, mtpDrafts: activeMtpDrafts,
            capacity: sizing.finalCap, kvModeRaw: kvModeRaw, prefillChunkSize: effectiveChunk,
            mzfMode: resolvedMZF,
            isMetal4TensorCapable: hal.caps.isMetal4TensorCapable,
            supportsSimdgroupMMA: hal.caps.supportsSimdgroupMMA
        )
        self.configuredPrefillChunkSize = session.maxChunk
        let forwardPass = try QWWideResidualForward(hal: hal, weights: weights, session: session)
        let mtpRunner: QWWideResidualMTP?
        if let mtpW = weights.mtp {
            mtpRunner = try QWWideResidualMTP(forward: forwardPass, mtpW: mtpW, depth: activeMtpDrafts)
        } else {
            mtpRunner = nil
        }

        let tResidency0 = ContinuousClock.now
        self.weights = weights
        self.session = session
        self.forwardPass = forwardPass
        self.mtpRunner = mtpRunner
        hal.makeResident(weights.residentBuffers)
        hal.makeResident(session.primarySlot.allBuffers)
        hal.makeResident(session.scratchBuffers)
        hal.adoptPendingResidency()
        hal.primeResidency()
        if pack.tensors.values.contains(where: { $0.isInt8NAX || $0.isSWAR }) {
            var maxK = max(2 * geometry.hidden, max(geometry.intermediate, geometry.qHeads * geometry.headDim))
            for entry in pack.tensors.values where entry.isInt8NAX || entry.isSWAR {
                if let cols = entry.shape.last { maxK = max(maxK, cols) }
            }
            _ = try hal.prepareW4A8Scratch(maxRows: min(max(16, session.maxChunk), 4096), maxK: maxK)
        }
        if !prewarmDoors.isEmpty && prewarmDoors != QWKernelInventory.all && prewarmDoors != QWKernelInventory.common {
            try QWEngineDriver.prewarmPipelines(hal: hal, doors: prewarmDoors)
        } else {
            hal.freezePipelines()
        }

        let actualWired = weights.totalBytes + session.primarySlot.residentStateBytes
            + session.scratchBytes + (mtpRunner?.residentBytes ?? 0)
        let warmAdm = QWResidencyAdmission.clampWarmCache(
            requestedWarmBytes: prefixCacheWarmByteLimit,
            requestedSessions: maxConcurrentSessions,
            wiredEngineBytes: actualWired,
            osReserveGiB: osReserveGiB,
            measuredAfterWire: true,
            snapshot: QWLiveDeviceMemorySnapshotSource(maxWorkingSetBytes: hal.caps.maxWorkingSetBytes).capture()
        )
        self.prefixCache = QWWideResidualPrefixCache(
            warmByteLimit: warmAdm.admittedWarmBytes,
            maxEntries: max(32, warmAdm.maxConcurrentSessions),
            maxSlots: warmAdm.maxConcurrentSessions
        )
        let psoM = hal.psoMetrics
        let tDone = ContinuousClock.now
        let assetsAndPrewarmSec = QWLoadTimingBreakdown.elapsedSeconds(from: tLoad0, to: tWeights0)
        self.loadTiming = QWLoadTimingBreakdown(
            totalSeconds: QWLoadTimingBreakdown.elapsedSeconds(from: tLoad0, to: tDone),
            assetsAndPackSeconds: max(0, assetsAndPrewarmSec - psoM.wallSeconds),
            weightLoadSeconds: QWLoadTimingBreakdown.elapsedSeconds(from: tWeights0, to: tScratch0),
            kvAndScratchInitSeconds: QWLoadTimingBreakdown.elapsedSeconds(from: tScratch0, to: tResidency0),
            drafterInitSeconds: 0,
            psoPrewarmSeconds: psoM.wallSeconds,
            psoCompiledCount: psoM.compiled,
            psoCachedCount: psoM.cached,
            postFreezeMissCount: hal.postFreezeMissCount,
            postFreezeMissedKeys: hal.postFreezeMissedKeys,
            residencySeconds: QWLoadTimingBreakdown.elapsedSeconds(from: tResidency0, to: tDone)
        )
        wireCacheCallbacks()
    }

    func runGeneration(
        request: QWGenerationRequest,
        onToken: ((Int) -> Bool)?,
        onStopToken: ((Int) -> Void)?
    ) throws -> QWGenerationResult {
        try execLock.withLock {
            try runGenerationLocked(request: request, onToken: onToken, onStopToken: onStopToken)
        }
    }

    private func runGenerationLocked(
        request: QWGenerationRequest,
        onToken: ((Int) -> Bool)?,
        onStopToken: ((Int) -> Void)?
    ) throws -> QWGenerationResult {
        guard !request.prompt.isEmpty else {
            return QWGenerationResult(tokens: [], stepMs: [], stepTokenCounts: [])
        }
        for tok in request.prompt where tok < 0 || tok >= descriptor.vocab {
            throw QWModuleError.invalidToken(tok)
        }
        guard request.prompt.count < capacity else {
            throw QWEngineError.state("prompt length \(request.prompt.count) >= capacity \(capacity)")
        }

        let clock = ContinuousClock()
        let prefillStart = clock.now
        let prefix = preparePrefixState(for: request)
        var pos = prefix.pos
        var retainQueue = prefix.retainTargets.filter { $0 > pos && $0 <= request.prompt.count }
        let V = descriptor.vocab
        let h = descriptor.hidden
        let sampler = QWSampler(config: request.sampling)
        let lpSampler = request.collectLogprobs ? QWSampler(config: request.sampling) : nil
        let topKCount = max(0, min(20, request.topLogprobsCount))
        let usePenalty = sampler.config.repetitionPenalty != 1.0
        let isUnconstrained = (request.constraint == nil || request.constraint?.isUnconstrainedNow == true)
        let canGreedyHead = sampler.config.isGreedy && isUnconstrained && lpSampler == nil && !usePenalty

        let useMTP = request.speculative.enabled && mtpRunner != nil && activeMtpDrafts > 0
            && isUnconstrained && !request.collectLogprobs && sampler.config.isGreedy && !usePenalty
            && (pos == 0 || prefix.restoredHasMTP)
        var prevChunkEndHidden: Data? = prefix.restoredFinalNormBF16

        if let normRot = prefix.restoredFinalNormRotF16 {
            try withGPUTurn { try runHeadFromCachedNormRow(normRotF16: normRot, greedyHead: canGreedyHead) }
            request.onPrefillProgress?(pos, request.prompt.count)
        }

        while pos < request.prompt.count {
            let nextRetain = retainQueue.first
            let targetLimit = (nextRetain.map { $0 > pos && $0 < request.prompt.count ? $0 : request.prompt.count }) ?? request.prompt.count
            let rem = targetLimit - pos
            let chunkSize = min(session.maxChunk, rem)
            let nextEnd = pos + chunkSize
            let chunk = Array(request.prompt[pos..<nextEnd])
            let isLast = (nextEnd == request.prompt.count)
            let capBuf = (useMTP ? mtpRunner?.promptHiddenBuf : nil)
            let capRows = (capBuf != nil) ? chunk.count : 0

            try withGPUTurn {
                try forwardPass.forward(
                    tokens: chunk, posOffset: pos, runHeadRows: isLast ? 1 : 0,
                    greedyHead: isLast && canGreedyHead, updateState: true,
                    visualSpans: request.visualSpans,
                    captureLastHiddenBF16: capBuf, captureLastHiddenRows: capRows
                )
                if useMTP, let mtp = mtpRunner {
                    if let prevH = prevChunkEndHidden, pos > 0 {
                        let dst = mtp.verifyHiddenBuf.contents()
                        withExtendedLifetime(mtp.verifyHiddenBuf) {
                            prevH.withUnsafeBytes { if let b = $0.baseAddress { dst.copyMemory(from: b, byteCount: h * 2) } }
                        }
                        try mtp.forwardMTPStep(nextTokens: [request.prompt[pos]], hiddenSrcBuf: mtp.verifyHiddenBuf, hiddenSrcOffsetRows: 0, mtpPosOffset: pos - 1, runHeadLastRow: false)
                    }
                    if chunk.count > 1 {
                        let feedNext = Array(request.prompt[(pos + 1)..<nextEnd])
                        try mtp.forwardMTPStep(nextTokens: feedNext, hiddenSrcBuf: mtp.promptHiddenBuf, hiddenSrcOffsetRows: 0, mtpPosOffset: pos, runHeadLastRow: false)
                    }
                    let tailOff = (chunk.count - 1) * h * 2
                    let tailPtr = mtp.promptHiddenBuf.contents().advanced(by: tailOff)
                    prevChunkEndHidden = withExtendedLifetime(mtp.promptHiddenBuf) { Data(bytes: tailPtr, count: h * 2) }
                }
            }
            pos = nextEnd
            request.onPrefillProgress?(pos, request.prompt.count)
            if let r = retainQueue.first, pos == r {
                retainQueue.removeFirst()
                let capturedNorms: (bf16: Data, f16: Data)? = isLast
                    ? QWWideResidualPrefixCache.captureLastFinalNormRows(session: session, lastChunkRows: chunk.count, hidden: h)
                    : nil
                let snap = QWWideResidualPrefixCache.capture(
                    slot: session.primarySlot, tokens: Array(request.prompt.prefix(r)), salt: request.cacheSalt,
                    kvModeRaw: session.kvModeRaw, mzfPolar: session.mzfMode.usesPolarSidecars,
                    finalNormBF16: capturedNorms?.bf16 ?? prevChunkEndHidden, finalNormRotF16: capturedNorms?.f16,
                    includeMTP: useMTP
                )
                prefixCache.store(entry: snap, isBranchCheckpoint: !isLast)
            }
        }

        let prefillSec = elapsedSeconds(prefillStart.duration(to: clock.now))
        let effectiveMaxNew = min(max(0, request.maxNew), max(0, capacity - pos))
        let logitsPtr = session.headLogitsF32Buf.contents().assumingMemoryBound(to: Float.self)
        let headTokPtr = session.headTokensBuf.contents().assumingMemoryBound(to: Int32.self)
        var generated: [Int] = [], stepMs: [Double] = [], stepCounts: [Int] = [], mtpStepCounts: [Int] = []
        var recentPenalty: [Int] = [], penaltyHist: [Int] = [], allowedScratch: [Int] = []
        var collectedLogprobs: [QWTokenLogprob] = []
        var stopTokenID: Int? = nil
        var specProposals = 0, specAccepted = 0
        let decodeStart = clock.now
        var firstTokenSec = prefillSec

        if effectiveMaxNew > 0 {
            let tok0 = try sampleRow(row: 0, vocab: V, greedyHead: canGreedyHead, logitsPtr: logitsPtr, headTokPtr: headTokPtr, sampler: sampler, penaltyHist: penaltyHist, constraint: request.constraint, allowedScratch: &allowedScratch)
            firstTokenSec = elapsedSeconds(prefillStart.duration(to: clock.now))
            let emit0 = try consumeToken(
                tok0, row: 0, vocab: V, logitsPtr: logitsPtr, stopIDs: request.stopIDs,
                constraint: request.constraint, lpSampler: lpSampler, topKCount: topKCount,
                usePenalty: usePenalty, recentPenalty: &recentPenalty, penaltyHist: &penaltyHist,
                generated: &generated, logprobs: &collectedLogprobs, stopTokenID: &stopTokenID,
                onTokenLogprob: request.onTokenLogprob, onStopToken: onStopToken, onToken: onToken
            )
            if emit0 == .continued && generated.count < effectiveMaxNew {
                if useMTP, let mtp = mtpRunner, let lastH = prevChunkEndHidden {
                    try runMTPLoop(
                        mtp: mtp, initialHidden: lastH, promptCount: request.prompt.count,
                        pos: &pos, effectiveMaxNew: effectiveMaxNew, stopIDs: request.stopIDs,
                        logitsPtr: logitsPtr, headTokPtr: headTokPtr, sampler: sampler,
                        generated: &generated, recentPenalty: &recentPenalty, penaltyHist: &penaltyHist,
                        allowedScratch: &allowedScratch, stepMs: &stepMs, stepCounts: &mtpStepCounts,
                        specProposals: &specProposals, specAccepted: &specAccepted,
                        stopTokenID: &stopTokenID, onStopToken: onStopToken, onToken: onToken
                    )
                    stepCounts.append(contentsOf: mtpStepCounts)
                }
                while generated.count < effectiveMaxNew && stopTokenID == nil {
                    let t0 = clock.now
                    let lastTok = generated[generated.count - 1]
                    try withGPUTurn {
                        try forwardPass.forward(tokens: [lastTok], posOffset: pos, runHeadRows: 1, greedyHead: canGreedyHead, updateState: true)
                    }
                    pos += 1
                    let tok = try sampleRow(row: 0, vocab: V, greedyHead: canGreedyHead, logitsPtr: logitsPtr, headTokPtr: headTokPtr, sampler: sampler, penaltyHist: penaltyHist, constraint: request.constraint, allowedScratch: &allowedScratch)
                    stepMs.append(elapsedSeconds(t0.duration(to: clock.now)) * 1000.0)
                    let oc = try consumeToken(
                        tok, row: 0, vocab: V, logitsPtr: logitsPtr, stopIDs: request.stopIDs,
                        constraint: request.constraint, lpSampler: lpSampler, topKCount: topKCount,
                        usePenalty: usePenalty, recentPenalty: &recentPenalty, penaltyHist: &penaltyHist,
                        generated: &generated, logprobs: &collectedLogprobs, stopTokenID: &stopTokenID,
                        onTokenLogprob: request.onTokenLogprob, onStopToken: onStopToken, onToken: onToken
                    )
                    if oc == .stopped { stepCounts.append(0); break }
                    stepCounts.append(1)
                    if oc == .cancelled { break }
                }
            }
        }

        let decodeSec = elapsedSeconds(decodeStart.duration(to: clock.now))
        forwardPass.profiler?.flushRemaining()
        let specSum = specProposals > 0
            ? QWTrunkRuntimeSupport.formatSpeculativeSummary(label: "mtp", accepted: specAccepted, proposals: specProposals, stepTokenCounts: mtpStepCounts)
            : nil
        let result = QWGenerationResult(
            tokens: generated, stepMs: stepMs, stepTokenCounts: stepCounts,
            prefillSeconds: prefillSec, firstTokenSeconds: firstTokenSec, decodeSeconds: decodeSec,
            stopTokenID: stopTokenID, cache: prefix.cacheAnswer, speculativeSummary: specSum,
            tokenLogprobs: collectedLogprobs
        )
        stateLock.withLock { _lastResult = result }
        return result
    }
}
