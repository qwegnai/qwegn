// QWInkling2Runtime+TrunkConformance.swift — QWTrunkExecutor conformance, prefix setup, and token emission helpers.
import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWHAL
import QWHead
import QWKV
import QWMTP
import QWQuant

extension QWInkling2Runtime {
    enum EmittedTokenOutcome {
        case continued
        case stopped
        case cancelled
    }

    struct PrefixSetupResult {
        let canUseCache: Bool
        let cacheHit: Bool
        let matchedTokens: Int
        let pos: Int
        let dsparkActive: Bool
        let dflashActive: Bool
        let restoredExactFinalNorm: Data?
        let retainTargets: [Int]
        let totalPromptTokens: Int

        var cacheAnswer: QWCacheAnswer? {
            guard canUseCache else { return nil }
            return QWCacheAnswer(
                hit: cacheHit,
                matchedTokens: matchedTokens,
                totalTokens: totalPromptTokens,
                tier: cacheHit ? QWPrefixCacheTier.warmRAM.rawValue : nil
            )
        }
    }

    var hasVisionWeights: Bool { weights.hasVisionWeights }
    var hasPrefixCacheTier: Bool { prefixCache.isEnabled }
    var activeCapacity: Int { capacity }
    var maxBatchSlots: Int { waveSlots.count }
    var companionResidentBytes: Int {
        waveSlots.dropFirst().reduce(0) { $0 + $1.residentStateBytes }
    }
    var arenaBytes: Int {
        var total: Int = weights.totalBytes
        total += dspark?.totalBytes ?? 0
        total += dflash?.totalBytes ?? 0
        total += dflashTapBuf?.length ?? 0
        total += lsaOperator?.region.buffer.length ?? 0
        total += session.residentStateBytes + companionResidentBytes
        total += session.scratchBytes
        return total
    }
    var weightUsedBytes: Int { weights.totalBytes + (dspark?.totalBytes ?? 0) + (dflash?.weightBytes ?? 0) }
    var weightReservedBytes: Int { weights.totalBytes + (dspark?.totalBytes ?? 0) + (dflash?.weightBytes ?? 0) }
    var steadyStateAllocations: Int { 0 }

    var onCacheEvent: (@Sendable (QWPrefixCacheEvent) -> Void)? {
        get { stateLock.withLock { _onCacheEvent } }
        set { stateLock.withLock { _onCacheEvent = newValue } }
    }

    var gpuTurnArbitrator: QWGPUTurnArbitrator? {
        get { stateLock.withLock { _gpuTurnArbitrator } }
        set { stateLock.withLock { _gpuTurnArbitrator = newValue } }
    }

    @inline(__always)
    func withGPUTurn<T>(_ body: () throws -> T) rethrows -> T {
        try QWTrunkRuntimeSupport.withGPUTurn(arbitrator: gpuTurnArbitrator, body)
    }

    var lastResult: QWGenerationResult? {
        get { stateLock.withLock { _lastResult } }
        set { stateLock.withLock { _lastResult = newValue } }
    }

    func wireCacheCallbacks() {
        prefixCache.onRetain = { [weak self] tokens, charged, total, limit in
            self?.onCacheEvent?(.retained(tokens: tokens, chargedBytes: charged,
                                          storeTotalBytes: total, warmLimitBytes: limit))
        }
        prefixCache.onSkipOversize = { [weak self] tokens, charge, limit in
            self?.onCacheEvent?(.skippedOversize(tokens: tokens, charge: charge, warmLimitBytes: limit))
        }
        prefixCache.onEvict = { [weak self] tokens, freed in
            self?.onCacheEvent?(.evicted(tokens: tokens, freedBytes: freed))
        }
    }

    func buildCapabilities() -> Set<QWKnobCapability> {
        QWModelCapabilities.resolve(descriptor: descriptor, weightFormat: weightFormat, hasVisionWeights: hasVisionWeights)
    }

    var prefixCacheState: QWPrefixCacheState {
        guard prefixCache.isEnabled, let st = prefixCache.state else {
            return QWPrefixCacheState(isConfigured: false, warmLimitBytes: 0, ssdLimitBytes: nil)
        }
        return QWPrefixCacheState(
            isConfigured: true, warmBytes: st.bytes, ssdBytes: nil,
            warmEntries: st.entries, ssdEntries: nil, warmLimitBytes: st.limit, ssdLimitBytes: nil
        )
    }

    func hasCachedPrefix(tokens: [Int], cacheSalt: String?) -> Bool {
        guard !tokens.isEmpty, prefixCache.isEnabled else { return false }
        guard let entry = prefixCache.matchLongestPrefix(
            tokens: tokens, salt: cacheSalt, limit: tokens.count, allowExact: true,
            lsaMZFPolar: lsaOperator?.mzfMode.usesPolarSidecars == true, touchOnHit: false
        ) else { return false }
        return entry.key.tokens.count == tokens.count
    }

    func buildReport() -> QWEngineReport {
        let draftLabel = dflash != nil ? ", dflash=\(activeMtpDrafts)"
            : (dspark != nil ? ", dspark=\(activeMtpDrafts)" : "")
        let lsaLabel: String = {
            guard let lsa = lsaOperator else { return "" }
            let reuseTag = lsa.loopReusePlan.hasReuse ? ",loop_share" : ""
            return ", lsa=\(lsa.config.mode.rawValue)(k=\(lsa.config.alignedBudget),blk=\(lsa.config.alignedClusterBlock)\(reuseTag))"
        }()
        let lines = String(
            format: "runtime:                 inkling2-loop (visits=%d, kv=%@, capacity=%d%@%@)\n",
            session.executionPlan.count, rawKVMode, capacity, draftLabel, lsaLabel
        )
        let activeSpecDrafts: Int = (dflash != nil || dspark != nil) ? activeMtpDrafts : requestedMtpDrafts
        let activeSpecBackend: String? = dflash != nil ? "dflash2"
            : (dspark != nil ? "dspark" : (requestedMtpDrafts > 0 ? "pld" : nil))
        return QWEngineReport(
            capacityLog: capacityLogMessage,
            arenaBytes: arenaBytes,
            weightUsedBytes: weightUsedBytes,
            weightReservedBytes: weightReservedBytes,
            steadyAllocations: steadyStateAllocations,
            pipelineSeconds: QWHalPSOStats.seconds,
            loadTiming: loadTiming,
            detailLines: lines,
            contextCapacity: capacity,
            weightFormat: weightFormat.name,
            headFormat: weights.lmHeadStorage.formatName,
            weightFormatDeclineReason: weightFormatDeclineReason,
            freeKVPages: activeCapacity,
            activePrimarySteps: gpuTurnArbitrator?.activePrimarySteps,
            gpuWaiterCount: gpuTurnArbitrator.map { $0.waiterCounts.sidecars + $0.waiterCounts.primaries },
            resolvedMZFMode: lsaOperator?.mzfMode ?? .off,
            activeSpeculativeDrafts: activeSpecDrafts,
            activeSpeculativeBackend: activeSpecBackend
        )
    }

    func configurePrefixCache(_ config: QWCacheConfig) throws {
        try execLock.withLock {
            guard config.warmByteLimit >= 0, config.entryLimit > 0 else {
                throw QWEngineDriverError.state("invalid prefix cache configuration")
            }
            let warmAdm = QWResidencyAdmission.clampWarmCache(
                requestedWarmBytes: config.warmByteLimit,
                requestedSessions: config.maxConcurrentSessions,
                wiredEngineBytes: arenaBytes,
                osReserveGiB: configuredOSReserveGiB,
                measuredAfterWire: true,
                snapshot: QWLiveDeviceMemorySnapshotSource(maxWorkingSetBytes: hal.caps.maxWorkingSetBytes).capture()
            )
            prefixCache.reconfigure(
                warmByteLimit: warmAdm.admittedWarmBytes,
                maxEntries: max(1, config.entryLimit),
                maxSlots: warmAdm.maxConcurrentSessions
            )
        }
    }

    func evictIdleWarmPrefixes(olderThan cutoff: Date) -> Int {
        prefixCache.core.evictIdleEntries(olderThan: cutoff)
    }

    func buildStandalonePrefixCache(
        tokens: [Int], outputURL: URL, pinAsSharedBase: Bool,
        onPrefillProgress: (@Sendable (Int, Int) -> Void)?
    ) throws -> Int {
        try execLock.withLock {
            guard !tokens.isEmpty else {
                throw QWEngineError.state("cannot build empty standalone prefix cache")
            }
            guard tokens.count < capacity else {
                throw QWEngineError.state("standalone prefix cache length \(tokens.count) meets/exceeds capacity \(capacity)")
            }
            for tok in tokens where tok < 0 || tok >= descriptor.vocab {
                throw QWModuleError.invalidToken(tok)
            }
            session.primarySlotState.resetConvStates()
            resetSharedAuxOperators()
            prefillProfiler?.reset()

            do {
                var pos = 0
                var lastChunkRows = 0
                let denseTailTokens = 64
                while pos < tokens.count {
                    let rem = tokens.count - pos
                    let cfg = session.globalAttnConfig
                    let gqa = max(1, cfg.nH / max(1, cfg.nKV))
                    let useNaxSparse = hal.caps.supportsSimdgroupMMA
                        && cfg.headDim == 128 && gqa <= 16
                        && forwardPass.attnSinkRel.supportsPrefillSparse(mode: cfg.kvMode, gqa: gqa)
                    let estChunkRows = min(rem, session.maxChunk)
                    let prefillSparseThresh = lsaOperator?.prefillSparseThreshold(
                        kvBits: cfg.kvMode.bitsPerElement, rows: estChunkRows, usesNAX: useNaxSparse,
                        sequenceLength: pos + estChunkRows / 2)
                    let chunkSize: Int
                    if rem > session.maxChunk {
                        let nChunks = (rem + session.maxChunk - 1) / session.maxChunk
                        chunkSize = min(session.maxChunk, max(64, ((rem + nChunks - 1) / nChunks + 63) & ~63))
                    } else if let prefillSparseThresh,
                              tokens.count > prefillSparseThresh,
                              rem > denseTailTokens {
                        chunkSize = rem - denseTailTokens
                    } else {
                        chunkSize = rem
                    }
                    let nextEnd = pos + chunkSize
                    let chunk = Array(tokens[pos..<nextEnd])
                    let isLast = (nextEnd == tokens.count)
                    let forceDenseTail = isLast && (prefillSparseThresh.map { tokens.count > $0 } ?? false)
                        && chunk.count <= denseTailTokens
                    let tapBuf = dspark?.tapBuf ?? (dflash != nil ? dflashTapBuf : nil)
                    let tapVisits = dspark?.config.targetLayerIds ?? dflash?.config.targetLayerIds ?? []
                    try withGPUTurn {
                        try forwardPass.forward(
                            tokens: chunk, posOffset: pos, runHeadRows: 0,
                            greedyHead: false, updateState: true,
                            captureTapBuf: tapBuf, tapVisits: tapVisits,
                            forceDenseAttention: forceDenseTail,
                            captureFinalNorm: isLast,
                            profiler: prefillProfiler
                        )
                        if let ds = dspark {
                            try ds.ingestContextTaps(
                                count: chunk.count, posOffset: pos, rowStride: chunk.count, profiler: prefillProfiler
                            )
                        } else if let df = dflash, let dtBuf = dflashTapBuf,
                                  let capSlice = QWDFlashConfig.prefillCaptureSlice(
                                      startPos: pos, rows: chunk.count, windowEnd: tokens.count,
                                      maxCacheSize: df.config.maxCacheSize
                                  ) {
                            try ingestDFlashPrefillSlice(df: df, tapBuf: dtBuf, chunkRows: chunk.count, slice: capSlice)
                        }
                    }
                    pos = nextEnd
                    lastChunkRows = chunk.count
                    onPrefillProgress?(pos, tokens.count)
                }
                let finalNormRow = QWInkling2PrefixCache.captureFinalNormRow(
                    session: session, lastChunkRows: max(1, lastChunkRows), hidden: descriptor.hidden
                )
                let entry = QWInkling2PrefixCache.capture(
                    slot: session.primarySlotState, kvModeRaw: session.kvModeRaw,
                    dspark: dspark, dflash: dflash, lsaOperator: lsaOperator,
                    tokens: tokens, salt: nil,
                    slidingWindow: ink2.slidingWindowSize, finalNormRow: finalNormRow
                )
                let writtenBytes = try QWInkling2PrefixCache.writeStandaloneFile(
                    entry: entry, to: outputURL,
                    geometryDigest: descriptor.geometryDigestV3Hex,
                    kvModeRaw: session.kvModeRaw, slidingWindow: ink2.slidingWindowSize,
                    hidden: descriptor.hidden, vocab: descriptor.vocab
                )
                if pinAsSharedBase {
                    prefixCache.storeSharedBase(entry: entry)
                    if let lsaData = entry.lsaIndexerData {
                        lsaOperator?.setPinnedBaseState(lsaData, position: entry.key.tokens.count)
                    }
                }
                return writtenBytes
            } catch {
                recoverFromCommandQueueFaultIfNeeded(error)
                throw error
            }
        }
    }

    func mountStandalonePrefixCache(from fileURL: URL) throws -> (tokens: [Int], byteCount: Int) {
        try execLock.withLock {
            let entry = try QWInkling2PrefixCache.readStandaloneFile(
                from: fileURL,
                expectedGeometryDigest: descriptor.geometryDigestV3Hex,
                expectedKVModeRaw: session.kvModeRaw,
                expectedSlidingWindow: ink2.slidingWindowSize,
                expectedHidden: descriptor.hidden,
                expectedVocab: descriptor.vocab,
                slot: session.primarySlotState,
                lsaOperator: lsaOperator,
                hasDFlash: dflash != nil
            )
            prefixCache.storeSharedBase(entry: entry)
            if let lsaData = entry.lsaIndexerData {
                lsaOperator?.setPinnedBaseState(lsaData, position: entry.key.tokens.count)
            }
            return (entry.key.tokens, entry.byteCount)
        }
    }

    func unmountSharedBasePrefixes() {
        execLock.withLock {
            prefixCache.removeSharedBaseEntries()
            lsaOperator?.setPinnedBaseState(nil, position: 0)
        }
    }

    func elapsedSeconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) * 1e-18
    }

    static let repetitionPenaltyWindow = QWTrunkRuntimeSupport.repetitionPenaltyWindow

    static func recordGeneratedTokenForPenalty(
        _ token: Int,
        vocab: Int,
        recentGenerated: inout [Int],
        activeLoopTokens: inout [Int]
    ) {
        QWTrunkRuntimeSupport.recordGeneratedTokenForPenalty(
            token, vocab: vocab, recentGenerated: &recentGenerated, activeLoopTokens: &activeLoopTokens
        )
    }

    func sampleToken(
        sampler: QWSampler,
        logitsRow: UnsafeBufferPointer<Float>,
        penaltyHistory: [Int],
        constraint: (any QWTokenConstraint)?,
        allowedScratch: inout [Int]
    ) throws -> Int {
        try QWTrunkRuntimeSupport.sampleToken(
            sampler: sampler, logitsRow: logitsRow, penaltyHistory: penaltyHistory,
            constraint: constraint, allowedScratch: &allowedScratch
        )
    }

    func resetSharedAuxOperators() {
        dspark?.reset()
        dflash?.sessionSlots.first?.validStart = 0
        if let lsa = lsaOperator {
            _ = lsa.restoreIndexerState(Data(), position: 0)
            lsa.stateOwner = nil
        }
    }

    func preparePrefixState(
        for request: QWGenerationRequest,
        slot: Ink2SlotState,
        allowAuxOperators: Bool
    ) -> PrefixSetupResult {
        let canUseCache = request.usePrefixCache && prefixCache.isEnabled
            && (!allowAuxOperators || request.visualSpans.isEmpty || request.cacheSalt != nil)
        var cacheHit = false
        var matchedTokens = 0
        var pos = 0
        var dsparkActive = allowAuxOperators && dspark != nil
        var dflashActive = allowAuxOperators && dflash != nil
        var restoredFromCache = false
        var restoredExactFinalNorm: Data? = nil

        let liveLSAPolar = (lsaOperator?.mzfMode.usesPolarSidecars == true)
        if canUseCache, request.prompt.count >= 1,
           let entry = prefixCache.matchLongestPrefix(
               tokens: request.prompt, salt: request.cacheSalt,
               limit: request.prompt.count, allowExact: true,
               requireLSA: allowAuxOperators && lsaOperator != nil,
               requireDSpark: allowAuxOperators && dspark != nil,
               requireDFlash: false,
               lsaMZFPolar: liveLSAPolar
           ) {
            let outcome = QWInkling2PrefixCache.restore(
                entry: entry, into: slot, kvModeRaw: session.kvModeRaw,
                dspark: allowAuxOperators ? dspark : nil,
                dflash: allowAuxOperators ? dflash : nil,
                lsaOperator: allowAuxOperators ? lsaOperator : nil,
                stateOwner: allowAuxOperators ? session : nil
            )
            if outcome.baseOk {
                if allowAuxOperators {
                    if dspark != nil && !outcome.dsparkOk { dsparkActive = false }
                    if dflash != nil && !outcome.dflashOk { dflashActive = false }
                }
                pos = entry.key.tokens.count
                if pos == request.prompt.count { restoredExactFinalNorm = entry.finalNormRow }
                cacheHit = true
                matchedTokens = pos
                restoredFromCache = true
                onCacheEvent?(.hit(tier: QWPrefixCacheTier.warmRAM.rawValue, matchedTokens: pos, totalTokens: request.prompt.count))
            } else {
                let message = "warm RAM (\(entry.key.tokens.count) tok): incompatible slot state or capacity"
                if let sink = onCacheEvent {
                    sink(.ioFailure(operation: .restore, message: message))
                } else {
                    NSLog("Prefix cache restore failed: %@", message)
                }
            }
        }
        if !restoredFromCache {
            slot.resetConvStates()
            if allowAuxOperators { resetSharedAuxOperators() }
            if canUseCache {
                onCacheEvent?(.miss(totalTokens: request.prompt.count))
            }
        }

        var retainTargets: [Int] = []
        if canUseCache, pos < request.prompt.count {
            let firstVis = request.visualSpans.map(\.tokenOffset).min() ?? request.prompt.count
            let sharedBranch = prefixCache.sharedBranchPrefixLength(
                for: request.prompt, salt: request.cacheSalt, lsaMZFPolar: liveLSAPolar)
            let estFullBytes = QWInkling2PrefixCache.estimateEntryBytes(
                slot: session.primarySlotState, kvModeRaw: session.kvModeRaw,
                tokenCount: request.prompt.count, slidingWindow: ink2.slidingWindowSize,
                dflash: dflashActive ? dflash : nil, lsaOperator: lsaOperator
            )
            let includeNearTail = prefixCache.isEnabled && prefixCache.core.byteLimit >= 2 * estFullBytes
            let plan = QWTwoTierPrefixCache.planRetainPoints(
                explicitRetainLength: request.retainPrefixLength,
                matchedTokens: pos,
                firstVisualTokenOffset: firstVis,
                promptCount: request.prompt.count,
                sharedBranchPrefixLength: sharedBranch,
                periodicCheckpointInterval: 0,
                includeTrailingAutoRetain: false,
                includeNearTailCheckpoint: includeNearTail
            )
            for pt in plan.points
            where pt > pos && pt < request.prompt.count
                && (pt == request.retainPrefixLength || pt < request.prompt.count - 4) {
                retainTargets.append(pt)
            }
            retainTargets.append(request.prompt.count)
        }
        return PrefixSetupResult(
            canUseCache: canUseCache, cacheHit: cacheHit, matchedTokens: matchedTokens,
            pos: pos, dsparkActive: dsparkActive, dflashActive: dflashActive,
            restoredExactFinalNorm: restoredExactFinalNorm, retainTargets: retainTargets,
            totalPromptTokens: request.prompt.count
        )
    }

    func storePrefixSnapshot(
        slot: Ink2SlotState,
        tokens: [Int],
        salt: String?,
        dspark: QWInkling2DSpark? = nil,
        dflash: QWDFlashDrafter? = nil,
        lsaOperator: QWLSAOperator? = nil,
        lastChunkRowsForFinalNorm: Int? = nil,
        isBranchCheckpoint: Bool = false,
        pinToSlot: Bool = true
    ) {
        let normRow = lastChunkRowsForFinalNorm.map {
            QWInkling2PrefixCache.captureFinalNormRow(
                session: session, lastChunkRows: $0, hidden: descriptor.hidden
            )
        }
        let snap = QWInkling2PrefixCache.capture(
            slot: slot, kvModeRaw: session.kvModeRaw,
            dspark: dspark, dflash: dflash, lsaOperator: lsaOperator,
            tokens: tokens, salt: salt,
            slidingWindow: ink2.slidingWindowSize, finalNormRow: normRow
        )
        prefixCache.store(entry: snap, isBranchCheckpoint: isBranchCheckpoint, pinToSlot: pinToSlot)
    }

    @inline(__always)
    func sampleRowToken(
        row: Int,
        vocab: Int,
        useGreedyHead: Bool,
        logitsPtr: UnsafePointer<Float>,
        headTokPtr: UnsafePointer<Int32>,
        sampler: QWSampler,
        penaltyHistory: [Int],
        constraint: (any QWTokenConstraint)?,
        allowedScratch: inout [Int]
    ) throws -> Int {
        if useGreedyHead {
            return Int(headTokPtr[row])
        }
        let rowBuf = UnsafeBufferPointer(start: logitsPtr.advanced(by: row * vocab), count: vocab)
        return try sampleToken(
            sampler: sampler, logitsRow: rowBuf, penaltyHistory: penaltyHistory,
            constraint: constraint, allowedScratch: &allowedScratch
        )
    }

    @inline(__always)
    func consumeEmittedToken(
        _ token: Int,
        row: Int = 0,
        vocab: Int,
        logitsPtr: UnsafePointer<Float>? = nil,
        stopIDs: Set<Int>,
        constraint: (any QWTokenConstraint)? = nil,
        lpSampler: QWSampler? = nil,
        topKCount: Int = 0,
        usePenalty: Bool = false,
        recentGeneratedForPenalty: inout [Int],
        penaltyHistory: inout [Int],
        generated: inout [Int],
        collectedLogprobs: inout [QWTokenLogprob],
        stopTokenID: inout Int?,
        onTokenLogprob: ((QWTokenLogprob) -> Void)? = nil,
        onStopToken: ((Int) -> Void)?,
        onToken: ((Int) -> Bool)?
    ) throws -> EmittedTokenOutcome {
        if stopIDs.contains(token) {
            stopTokenID = token
            onStopToken?(token)
            return .stopped
        }
        try constraint?.accept(token)
        if let lpSampler, let logitsPtr {
            let rowBuf = UnsafeBufferPointer(start: logitsPtr.advanced(by: row * vocab), count: vocab)
            let lp = lpSampler.computeTokenLogprob(logits: rowBuf, chosenToken: token, topK: topKCount)
            collectedLogprobs.append(lp)
            onTokenLogprob?(lp)
        }
        generated.append(token)
        if usePenalty {
            Self.recordGeneratedTokenForPenalty(
                token, vocab: vocab,
                recentGenerated: &recentGeneratedForPenalty,
                activeLoopTokens: &penaltyHistory
            )
        }
        return (onToken?(token) == false) ? .cancelled : .continued
    }

    @inline(__always)
    func consumeSpeculativeToken(
        _ token: Int,
        vocab: Int,
        stopIDs: Set<Int>,
        constraint: (any QWTokenConstraint)? = nil,
        usePenalty: Bool = false,
        recentGeneratedForPenalty: inout [Int],
        penaltyHistory: inout [Int],
        history: inout [Int],
        generated: inout [Int],
        stopTokenID: inout Int?,
        onStopToken: ((Int) -> Void)?,
        onToken: ((Int) -> Bool)?
    ) throws -> EmittedTokenOutcome {
        var unusedLogprobs: [QWTokenLogprob] = []
        let outcome = try consumeEmittedToken(
            token, row: 0, vocab: vocab, logitsPtr: nil,
            stopIDs: stopIDs, constraint: constraint,
            lpSampler: nil, topKCount: 0, usePenalty: usePenalty,
            recentGeneratedForPenalty: &recentGeneratedForPenalty,
            penaltyHistory: &penaltyHistory,
            generated: &generated, collectedLogprobs: &unusedLogprobs,
            stopTokenID: &stopTokenID, onTokenLogprob: nil,
            onStopToken: onStopToken, onToken: onToken
        )
        if outcome != .stopped {
            let prev2 = history.count >= 2 ? history[history.count - 2] : nil
            session.tokenRecycler.recordTransition(previous: prev2, current: history[history.count - 1], next: token)
            history.append(token)
        }
        return outcome
    }
}
