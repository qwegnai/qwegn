// QWWideResidualRuntime+TrunkConformance.swift — QWTrunkExecutor conformance, MTP loop, prefix cache setup, and batching.
import Foundation
import Metal
import QWCore
import QWDecision
import QWHAL
import QWHead
import QWQuant

extension QWWideResidualRuntime: QWTrunkExecutor {
    enum EmittedOutcome { case continued, stopped, cancelled }

    struct PrefixSetupResult {
        let canUseCache: Bool
        let cacheHit: Bool
        let matchedTokens: Int
        let pos: Int
        let restoredFinalNormBF16: Data?
        let restoredFinalNormRotF16: Data?
        let restoredHasMTP: Bool
        let retainTargets: [Int]
        let totalPromptTokens: Int

        var cacheAnswer: QWCacheAnswer? {
            guard canUseCache else { return nil }
            return QWCacheAnswer(
                hit: cacheHit, matchedTokens: matchedTokens,
                totalTokens: totalPromptTokens, tier: cacheHit ? QWPrefixCacheTier.warmRAM.rawValue : nil
            )
        }
    }

    var hasPrefixCacheTier: Bool { prefixCache.isEnabled }
    var arenaBytes: Int { weights.totalBytes + session.primarySlot.residentStateBytes + session.scratchBytes + (mtpRunner?.residentBytes ?? 0) }
    var weightReservedBytes: Int { weights.totalBytes }
    var weightUsedBytes: Int { weights.totalBytes }
    var activeCapacity: Int { capacity }
    var maxBatchSlots: Int { 1 }
    var supportsInterleavedSolo: Bool { false }
    var steadyStateAllocations: Int { 0 }
    var dflashDrafter: QWDFlashDrafter? { nil }
    var hasVisionWeights: Bool { weights.hasVisionWeights }

    var onCacheEvent: (@Sendable (QWPrefixCacheEvent) -> Void)? {
        get { stateLock.withLock { _onCacheEvent } }
        set { stateLock.withLock { _onCacheEvent = newValue } }
    }

    var gpuTurnArbitrator: QWGPUTurnArbitrator? {
        get { stateLock.withLock { _gpuTurnArbitrator } }
        set { stateLock.withLock { _gpuTurnArbitrator = newValue } }
    }

    var lastResult: QWGenerationResult? {
        get { stateLock.withLock { _lastResult } }
        set { stateLock.withLock { _lastResult = newValue } }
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

    func setRelaxedMinProb(_ value: Double) { configuredRelaxedMinProb = value }
    func buildCapabilities() -> Set<QWKnobCapability> {
        QWModelCapabilities.resolve(descriptor: descriptor, weightFormat: weightFormat, hasVisionWeights: weights.hasVisionWeights)
    }

    func buildReport() -> QWEngineReport {
        let draftLabel = mtpRunner != nil ? ", mtp=\(activeMtpDrafts) (greedy-only)" : ""
        let lines = String(format: "runtime:                 wide-residual (layers=%d, kv=%@, capacity=%d%@)\n",
                           descriptor.numLayers, rawKVMode, capacity, draftLabel)
        return QWEngineReport(
            capacityLog: capacityLogMessage, arenaBytes: arenaBytes,
            weightUsedBytes: weightUsedBytes, weightReservedBytes: weightReservedBytes,
            steadyAllocations: steadyStateAllocations, pipelineSeconds: QWHalPSOStats.seconds,
            loadTiming: loadTiming, detailLines: lines, contextCapacity: capacity,
            weightFormat: weightFormat.name, headFormat: weights.lmHeadStorage.formatName,
            weightFormatDeclineReason: weightFormatDeclineReason,
            freeKVPages: activeCapacity,
            activePrimarySteps: gpuTurnArbitrator?.activePrimarySteps,
            gpuWaiterCount: gpuTurnArbitrator.map { $0.waiterCounts.sidecars + $0.waiterCounts.primaries },
            resolvedMZFMode: session.mzfMode,
            activeSpeculativeDrafts: mtpRunner != nil ? activeMtpDrafts : 0,
            activeSpeculativeBackend: mtpRunner != nil ? "mtp" : nil
        )
    }

    func hasCachedPrefix(tokens: [Int], cacheSalt: String?) -> Bool {
        guard !tokens.isEmpty, prefixCache.isEnabled else { return false }
        return prefixCache.matchLongestPrefix(
            tokens: tokens, salt: cacheSalt, kvModeRaw: session.kvModeRaw,
            mzfPolar: session.mzfMode.usesPolarSidecars, limit: tokens.count,
            allowExact: true, touchOnHit: false
        )?.key.tokens.count == tokens.count
    }

    func configurePrefixCache(_ config: QWCacheConfig) throws {
        try execLock.withLock {
            guard config.warmByteLimit >= 0, config.entryLimit > 0 else {
                throw QWEngineDriverError.state("invalid prefix cache configuration")
            }
            let warmAdm = QWResidencyAdmission.clampWarmCache(
                requestedWarmBytes: config.warmByteLimit, requestedSessions: config.maxConcurrentSessions,
                wiredEngineBytes: arenaBytes, osReserveGiB: configuredOSReserveGiB, measuredAfterWire: true,
                snapshot: QWLiveDeviceMemorySnapshotSource(maxWorkingSetBytes: hal.caps.maxWorkingSetBytes).capture()
            )
            prefixCache.reconfigure(warmByteLimit: warmAdm.admittedWarmBytes, maxEntries: max(1, config.entryLimit), maxSlots: warmAdm.maxConcurrentSessions)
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
            guard !tokens.isEmpty, tokens.count < capacity else {
                throw QWEngineError.state("invalid standalone prefix cache token count \(tokens.count)")
            }
            for tok in tokens where tok < 0 || tok >= descriptor.vocab {
                throw QWModuleError.invalidToken(tok)
            }
            session.primarySlot.resetRecurrentStates()
            let h = descriptor.hidden
            let hasMTP = mtpRunner != nil
            var prevChunkEndHidden: Data? = nil
            var pos = 0, lastRows = 0
            while pos < tokens.count {
                let chunkSize = min(session.maxChunk, tokens.count - pos)
                let nextEnd = pos + chunkSize
                let chunk = Array(tokens[pos..<nextEnd])
                let capBuf = hasMTP ? mtpRunner?.promptHiddenBuf : nil
                let capRows = capBuf != nil ? chunk.count : 0
                try withGPUTurn {
                    try forwardPass.forward(
                        tokens: chunk, posOffset: pos, runHeadRows: 0, greedyHead: false,
                        updateState: true, captureLastHiddenBF16: capBuf, captureLastHiddenRows: capRows
                    )
                    if let mtp = mtpRunner {
                        if let prevH = prevChunkEndHidden, pos > 0 {
                            let dst = mtp.verifyHiddenBuf.contents()
                            withExtendedLifetime(mtp.verifyHiddenBuf) {
                                prevH.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                                    if let b = raw.baseAddress { dst.copyMemory(from: b, byteCount: h * 2) }
                                }
                            }
                            try mtp.forwardMTPStep(
                                nextTokens: [tokens[pos]], hiddenSrcBuf: mtp.verifyHiddenBuf,
                                hiddenSrcOffsetRows: 0, mtpPosOffset: pos - 1, runHeadLastRow: false
                            )
                        }
                        if chunk.count > 1 {
                            let feedNext = Array(tokens[(pos + 1)..<nextEnd])
                            try mtp.forwardMTPStep(
                                nextTokens: feedNext, hiddenSrcBuf: mtp.promptHiddenBuf,
                                hiddenSrcOffsetRows: 0, mtpPosOffset: pos, runHeadLastRow: false
                            )
                        }
                        let tailOff = (chunk.count - 1) * h * 2
                        let tailPtr = mtp.promptHiddenBuf.contents().advanced(by: tailOff)
                        prevChunkEndHidden = withExtendedLifetime(mtp.promptHiddenBuf) {
                            Data(bytes: tailPtr, count: h * 2)
                        }
                    }
                }
                pos = nextEnd
                lastRows = chunkSize
                onPrefillProgress?(pos, tokens.count)
            }
            let norms = QWWideResidualPrefixCache.captureLastFinalNormRows(
                session: session, lastChunkRows: lastRows, hidden: h
            )
            let snap = QWWideResidualPrefixCache.capture(
                slot: session.primarySlot, tokens: tokens, salt: nil,
                kvModeRaw: session.kvModeRaw, mzfPolar: session.mzfMode.usesPolarSidecars,
                finalNormBF16: norms.bf16, finalNormRotF16: norms.f16, includeMTP: hasMTP
            )
            let writtenBytes = try QWWideResidualPrefixCache.writeStandaloneFile(
                entry: snap, to: outputURL, geometryDigest: descriptor.geometryDigestV3Hex,
                hidden: h, vocab: descriptor.vocab
            )
            if pinAsSharedBase { prefixCache.storeSharedBase(entry: snap) }
            return writtenBytes
        }
    }

    func mountStandalonePrefixCache(from fileURL: URL) throws -> (tokens: [Int], byteCount: Int) {
        try execLock.withLock {
            let entry = try QWWideResidualPrefixCache.readStandaloneFile(
                from: fileURL,
                expectedGeometryDigest: descriptor.geometryDigestV3Hex,
                expectedKVModeRaw: session.kvModeRaw,
                expectedMZFPolar: session.mzfMode.usesPolarSidecars,
                expectedHidden: descriptor.hidden,
                expectedVocab: descriptor.vocab,
                slot: session.primarySlot
            )
            prefixCache.storeSharedBase(entry: entry)
            return (tokens: entry.key.tokens, byteCount: entry.byteCount)
        }
    }

    func unmountSharedBasePrefixes() { execLock.withLock { prefixCache.removeSharedBaseEntries() } }

    func computeEchoPromptLogprobs(
        promptTokens: [Int], sampling: QWSamplerConfig, topLogprobsCount: Int,
        shouldStop: (@Sendable () -> Bool)?
    ) throws -> [QWTokenLogprob] {
        try execLock.withLock {
            guard promptTokens.count >= 2, promptTokens.count < capacity else { return [] }
            session.primarySlot.resetRecurrentStates()
            let V = descriptor.vocab
            let sampler = QWSampler(config: sampling)
            let topK = max(0, min(20, topLogprobsCount))
            var out: [QWTokenLogprob] = []
            var pos = 0
            let logitsPtr = session.headLogitsF32Buf.contents().assumingMemoryBound(to: Float.self)
            while pos < promptTokens.count - 1 {
                if shouldStop?() == true { break }
                let rem = (promptTokens.count - 1) - pos
                let batch = min(16, rem)
                let chunk = Array(promptTokens[pos..<(pos + batch)])
                try withGPUTurn {
                    try forwardPass.forward(tokens: chunk, posOffset: pos, runHeadRows: batch, greedyHead: false, updateState: true)
                }
                for r in 0..<batch {
                    let target = promptTokens[pos + r + 1]
                    let rowBuf = UnsafeBufferPointer(start: logitsPtr.advanced(by: r * V), count: V)
                    out.append(sampler.computeTokenLogprob(logits: rowBuf, chosenToken: target, topK: topK))
                }
                pos += batch
            }
            return out
        }
    }

    func evaluateDecisionLogits(
        tokens: [Int], positions: [Int], candidateTokenIds: [Int], visualSpans: [QWVisualSpan]
    ) throws -> [QWDecisionSlotOutput] {
        try execLock.withLock {
            guard !tokens.isEmpty, tokens.count <= capacity else { return [] }
            session.primarySlot.resetRecurrentStates()
            var pos = 0
            while pos < tokens.count {
                let isLast = (pos + session.maxChunk >= tokens.count)
                let c = min(session.maxChunk, tokens.count - pos)
                let headN = isLast ? min(16, positions.count) : 0
                try withGPUTurn {
                    try forwardPass.forward(tokens: Array(tokens[pos..<(pos + c)]), posOffset: pos, runHeadRows: headN, greedyHead: false, updateState: true, visualSpans: visualSpans)
                }
                pos += c
            }
            let V = descriptor.vocab
            let logitsPtr = session.headLogitsF32Buf.contents().assumingMemoryBound(to: Float.self)
            let headCount = min(16, positions.count)
            return (0..<headCount).map { r in
                QWTrunkRuntimeSupport.extractDecisionSlotOutput(logitsRow: logitsPtr.advanced(by: r * V), vocab: V, candidateTokenIds: candidateTokenIds)
            }
        }
    }

    func runScheduledBatch(
        initialJobs: [QWBatchScheduledJob],
        pollPending: (_ freeSlots: Int) -> [QWBatchScheduledJob],
        requeueDelayed: ([QWBatchScheduledJob]) -> Void
    ) {
        var queue = initialJobs
        var cursor = 0
        while cursor < queue.count || true {
            if cursor >= queue.count {
                let next = pollPending(1)
                if next.isEmpty { break }
                queue.append(contentsOf: next)
            }
            let job = queue[cursor]
            cursor += 1
            do {
                let res = try runGeneration(request: job.request, onToken: job.onToken, onStopToken: nil)
                job.complete(.success(res))
            } catch {
                job.complete(.failure(error))
            }
        }
        let _ = requeueDelayed
    }

    func exportPrefillTaps(
        sequences: [[Int]], targetLayerIds: [Int], virtualLayerCapture: Bool,
        topK: Int, hcTapReduction: String,
        onChunk: (_ rowIndex: Int, _ chunk: QWTapExportChunk) throws -> Void
    ) throws {
        throw QWEngineError.state("tap export is not implemented for WideResidual")
    }

    func wireCacheCallbacks() {
        prefixCache.onRetain = { [weak self] t, c, tot, lim in self?.onCacheEvent?(.retained(tokens: t, chargedBytes: c, storeTotalBytes: tot, warmLimitBytes: lim)) }
        prefixCache.onSkipOversize = { [weak self] t, c, lim in self?.onCacheEvent?(.skippedOversize(tokens: t, charge: c, warmLimitBytes: lim)) }
        prefixCache.onEvict = { [weak self] t, f in self?.onCacheEvent?(.evicted(tokens: t, freedBytes: f)) }
    }

    @inline(__always)
    func withGPUTurn<T>(_ body: () throws -> T) rethrows -> T {
        try QWTrunkRuntimeSupport.withGPUTurn(arbitrator: gpuTurnArbitrator, body)
    }

    func elapsedSeconds(_ d: Duration) -> Double {
        Double(d.components.seconds) + Double(d.components.attoseconds) * 1e-18
    }

    func preparePrefixState(for request: QWGenerationRequest) -> PrefixSetupResult {
        let canUseCache = request.usePrefixCache && prefixCache.isEnabled && (request.visualSpans.isEmpty || request.cacheSalt != nil)
        var hit = false, matched = 0, pos = 0
        var normBF16: Data? = nil, normRotF16: Data? = nil, hasMTP = false
        if canUseCache, !request.prompt.isEmpty,
           let entry = prefixCache.matchLongestPrefix(
               tokens: request.prompt, salt: request.cacheSalt,
               kvModeRaw: session.kvModeRaw, mzfPolar: session.mzfMode.usesPolarSidecars,
               limit: request.prompt.count, allowExact: true
           ),
           QWWideResidualPrefixCache.restore(entry: entry, into: session.primarySlot) {
            pos = entry.key.tokens.count
            matched = pos
            hit = true
            normBF16 = entry.finalNormRowBF16
            hasMTP = (entry.mtpSlice != nil && entry.finalNormRowBF16 != nil)
            if pos == request.prompt.count { normRotF16 = entry.finalNormRotRowF16 }
            onCacheEvent?(.hit(tier: QWPrefixCacheTier.warmRAM.rawValue, matchedTokens: pos, totalTokens: request.prompt.count))
        } else {
            session.primarySlot.resetRecurrentStates()
            if canUseCache { onCacheEvent?(.miss(totalTokens: request.prompt.count)) }
        }
        var retains: [Int] = []
        if canUseCache && pos < request.prompt.count {
            let firstVis = request.visualSpans.map(\.tokenOffset).min() ?? request.prompt.count
            let sharedBranch = prefixCache.sharedBranchPrefixLength(for: request.prompt, salt: request.cacheSalt)
            let estFullBytes = QWWideResidualPrefixCache.estimateEntryBytes(
                slot: session.primarySlot, tokenCount: request.prompt.count, includeMTP: mtpRunner != nil
            )
            let includeNearTail = prefixCache.isEnabled && prefixCache.core.byteLimit >= 2 * estFullBytes
            let effectiveTrailing = !(includeNearTail && firstVis >= 1024 && firstVis == request.prompt.count)
            let plan = QWTwoTierPrefixCache.planRetainPoints(
                explicitRetainLength: request.retainPrefixLength,
                matchedTokens: pos,
                firstVisualTokenOffset: firstVis,
                promptCount: request.prompt.count,
                sharedBranchPrefixLength: sharedBranch,
                periodicCheckpointInterval: 0,
                includeTrailingAutoRetain: effectiveTrailing,
                includeNearTailCheckpoint: includeNearTail
            )
            for pt in plan.points where pt > pos && pt < request.prompt.count {
                retains.append(pt)
            }
            retains.append(request.prompt.count)
        }
        return PrefixSetupResult(
            canUseCache: canUseCache, cacheHit: hit, matchedTokens: matched, pos: pos,
            restoredFinalNormBF16: normBF16, restoredFinalNormRotF16: normRotF16,
            restoredHasMTP: hasMTP, retainTargets: retains, totalPromptTokens: request.prompt.count
        )
    }

    func runHeadFromCachedNormRow(normRotF16: Data, greedyHead: Bool) throws {
        let dst = session.headInRotBuf.contents()
        let copyLen = min(normRotF16.count, session.headInRotBuf.length)
        withExtendedLifetime(session.headInRotBuf) {
            normRotF16.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let b = raw.baseAddress { dst.copyMemory(from: b, byteCount: copyLen) }
            }
        }
        guard let cb = hal.queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            throw QWWideResidualError.badState("failed cached-norm head command encoder")
        }
        hal.touchKeepAlive(enc)
        try forwardPass.encodeHead(enc, totalRows: 1, headRows: 1, greedyHead: greedyHead)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if cb.error != nil || cb.status == .error {
            throw hal.annotatedCommandBufferError(cb, context: "WideResidual cached-norm head failed")
        }
    }

    func runMTPLoop(
        mtp: QWWideResidualMTP, initialHidden: Data, promptCount: Int,
        pos: inout Int, effectiveMaxNew: Int, stopIDs: Set<Int>,
        logitsPtr: UnsafePointer<Float>, headTokPtr: UnsafePointer<Int32>,
        sampler: QWSampler, generated: inout [Int], recentPenalty: inout [Int],
        penaltyHist: inout [Int], allowedScratch: inout [Int],
        stepMs: inout [Double], stepCounts: inout [Int],
        specProposals: inout Int, specAccepted: inout Int,
        stopTokenID: inout Int?, onStopToken: ((Int) -> Void)?, onToken: ((Int) -> Bool)?
    ) throws {
        let h = descriptor.hidden
        let clock = ContinuousClock()
        let hvPtr = mtp.verifyHiddenBuf.contents()
        withExtendedLifetime(mtp.verifyHiddenBuf) {
            initialHidden.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let b = raw.baseAddress { hvPtr.copyMemory(from: b, byteCount: min(initialHidden.count, h * 2)) }
            }
        }
        let initRem = min(activeMtpDrafts, effectiveMaxNew - generated.count - 1, capacity - pos - 2)
        guard initRem > 0 else { return }
        var drafts = try mtp.draftFromHidden(
            anchorToken: generated[generated.count - 1], hiddenBuf: mtp.verifyHiddenBuf,
            hiddenRowOffset: 0, startMtpPos: promptCount - 1, count: initRem
        )
        while !drafts.isEmpty && generated.count < effectiveMaxNew {
            let t0 = clock.now
            let anchor = generated[generated.count - 1]
            let verifyToks = [anchor] + drafts
            let bCount = verifyToks.count
            try withGPUTurn {
                try forwardPass.forward(
                    tokens: verifyToks, posOffset: pos, runHeadRows: bCount, greedyHead: true,
                    updateState: true, saveVerifySnaps: true,
                    captureLastHiddenBF16: mtp.verifyHiddenBuf, captureLastHiddenRows: bCount
                )
            }
            var accepted = 0, emitted = 0, stopped = false, cancelled = false
            var unusedLogprobs: [QWTokenLogprob] = []
            for r in 0..<bCount {
                let tok = Int(headTokPtr[r])
                let oc = try consumeToken(
                    tok, row: r, vocab: descriptor.vocab, logitsPtr: logitsPtr, stopIDs: stopIDs,
                    constraint: nil, lpSampler: nil, topKCount: 0, usePenalty: false,
                    recentPenalty: &recentPenalty, penaltyHist: &penaltyHist, generated: &generated,
                    logprobs: &unusedLogprobs, stopTokenID: &stopTokenID,
                    onTokenLogprob: nil, onStopToken: onStopToken, onToken: onToken
                )
                if oc == .stopped { stopped = true; break }
                emitted += 1
                if oc == .cancelled { cancelled = true; break }
                if generated.count >= effectiveMaxNew { break }
                if r < drafts.count && tok == drafts[r] { accepted += 1 } else { break }
            }
            specProposals += drafts.count
            specAccepted += accepted
            let needsRollback = accepted < drafts.count
            let mtpBasePos = pos
            pos += (accepted + 1)
            stepMs.append(elapsedSeconds(t0.duration(to: clock.now)) * 1000.0)
            stepCounts.append(emitted)
            if stopped || cancelled || generated.count >= effectiveMaxNew {
                if needsRollback { try mtp.rollbackGDPAndConvToSnap(accepted: accepted) }
                break
            }

            let remBudget = min(activeMtpDrafts, effectiveMaxNew - generated.count - 1, capacity - pos - 2)
            guard remBudget > 0 else {
                if needsRollback { try mtp.rollbackGDPAndConvToSnap(accepted: accepted) }
                break
            }
            let syncToks = Array(generated.suffix(accepted + 1))
            drafts = try mtp.syncAndDraftChained(
                syncTokens: syncToks,
                hiddenSrcBuf: mtp.verifyHiddenBuf,
                hiddenSrcOffsetRows: 0,
                syncPosOffset: mtpBasePos,
                extraDrafts: remBudget - 1,
                rollbackSnapIndex: needsRollback ? accepted : nil
            )
        }
    }

    func sampleRow(
        row: Int, vocab: Int, greedyHead: Bool, logitsPtr: UnsafePointer<Float>, headTokPtr: UnsafePointer<Int32>,
        sampler: QWSampler, penaltyHist: [Int], constraint: (any QWTokenConstraint)?, allowedScratch: inout [Int]
    ) throws -> Int {
        if greedyHead { return Int(headTokPtr[row]) }
        return try QWTrunkRuntimeSupport.sampleToken(
            sampler: sampler, logitsRow: UnsafeBufferPointer(start: logitsPtr.advanced(by: row * vocab), count: vocab),
            penaltyHistory: penaltyHist, constraint: constraint, allowedScratch: &allowedScratch
        )
    }

    func consumeToken(
        _ token: Int, row: Int, vocab: Int, logitsPtr: UnsafePointer<Float>?, stopIDs: Set<Int>,
        constraint: (any QWTokenConstraint)?, lpSampler: QWSampler?, topKCount: Int, usePenalty: Bool,
        recentPenalty: inout [Int], penaltyHist: inout [Int], generated: inout [Int],
        logprobs: inout [QWTokenLogprob], stopTokenID: inout Int?,
        onTokenLogprob: ((QWTokenLogprob) -> Void)?, onStopToken: ((Int) -> Void)?, onToken: ((Int) -> Bool)?
    ) throws -> EmittedOutcome {
        if stopIDs.contains(token) { stopTokenID = token; onStopToken?(token); return .stopped }
        try constraint?.accept(token)
        if let lpSampler, let logitsPtr {
            let lp = lpSampler.computeTokenLogprob(logits: UnsafeBufferPointer(start: logitsPtr.advanced(by: row * vocab), count: vocab), chosenToken: token, topK: topKCount)
            logprobs.append(lp); onTokenLogprob?(lp)
        }
        generated.append(token)
        if usePenalty {
            QWTrunkRuntimeSupport.recordGeneratedTokenForPenalty(token, vocab: vocab, recentGenerated: &recentPenalty, activeLoopTokens: &penaltyHist)
        }
        return (onToken?(token) == false) ? .cancelled : .continued
    }
}
