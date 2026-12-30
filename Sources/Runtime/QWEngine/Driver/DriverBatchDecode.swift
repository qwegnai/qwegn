// DriverBatchDecode.swift — Multi-session continuous batched decode for QWEngineDriver.

import Foundation
import Metal
import ObjectiveC
import QWCore
import QWHAL
import QWAlloc
import QWGEMM
import QWNorm
import QWKV
import QWHead
import QWMTP

/// Thread-safe handle for one submitted request tracked across a batch wave.
final class QWBatchScheduledJob: @unchecked Sendable {
    let request: QWGenerationRequest
    let onToken: ((Int) -> Bool)?
    private let promise = QWBatchJobPromise<QWGenerationResult>()

    init(request: QWGenerationRequest, onToken: ((Int) -> Bool)?) {
        self.request = request
        self.onToken = onToken
    }

    func complete(_ result: Result<QWGenerationResult, Error>) {
        promise.complete(result)
    }

    func wait() throws -> QWGenerationResult {
        do {
            return try promise.wait()
        } catch QWBatchSchedulerError.missingJobOutcome {
            throw QWEngineDriverError.state("batch job finished without an outcome")
        }
    }
}

extension QWEngineDriver {
    nonisolated(unsafe) private static var batchHeadScratchAssocKey: UInt8 = 0
    nonisolated(unsafe) private static var batchMLPAssocKey: UInt8 = 0

    struct QWBatchSlotSamplingPlan {
        let params: QWStochasticSelectionParams
        let repHistory: [Int]
    }

    var canRunBatchedDecode: Bool {
        hcaOperator == nil && echoDrafter == nil && mbsaOperator == nil
            && (engramRuntime == nil || engramRuntime!.maxStagingRows >= QWBatchHeadScratch.maxBatchRows)
            && psc.maxChunk >= QWBatchHeadScratch.maxBatchRows
            && geometry.vocab > 0
            && (geometry.mhcConfig == nil || (psc.mhcStream != nil && psc.mhcControls != nil))
            && (geometry.gdnLayerCount == 0 || psc.dn32.shape.elementCount >= QWBatchHeadScratch.maxBatchRows * 2 * geometry.gdnVHeads)
    }

    func sharedBatchHeadScratch() throws -> QWBatchHeadScratch {
        try slotLock.withLock {
            if let existing = objc_getAssociatedObject(self, &Self.batchHeadScratchAssocKey) as? QWBatchHeadScratch {
                return existing
            }
            let created = try QWBatchHeadScratch(hal: hal, vocab: geometry.vocab)
            objc_setAssociatedObject(self, &Self.batchHeadScratchAssocKey, created, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
            return created
        }
    }

    func sharedBatchMLP() throws -> QWMTPBatchedMLP {
        if let existing = mtpBatchedMLP, existing.rows >= QWBatchHeadScratch.maxBatchRows {
            return existing
        }
        return try slotLock.withLock {
            if let existing = objc_getAssociatedObject(self, &Self.batchMLPAssocKey) as? QWMTPBatchedMLP {
                return existing
            }
            let bytes = QWMTPBatchedMLP.allocationBytes(geometry: geometry, rows: QWBatchHeadScratch.maxBatchRows)
            guard let buf = hal.device.makeBuffer(length: bytes + 1024, options: .storageModeShared) else {
                throw QWEngineDriverError.state("failed to allocate batched MLP scratch")
            }
            let alloc = QWSubAllocator(region: QWMRegion(buffer: buf, base: 0, length: bytes + 1024))
            let created = try QWMTPBatchedMLP(geometry: geometry, hal: hal, allocator: alloc, rows: QWBatchHeadScratch.maxBatchRows)
            objc_setAssociatedObject(self, &Self.batchMLPAssocKey, created, .OBJC_ASSOCIATION_RETAIN_NONATOMIC)
            return created
        }
    }

    var batchScLogitsBuffer: UnsafeBufferPointer<Float> {
        let ptr = sc.logits.region.pointer.advanced(by: sc.logits.offset).assumingMemoryBound(to: Float.self)
        return UnsafeBufferPointer(start: ptr, count: geometry.vocab)
    }

    /// Executes one batched trunk + LM head step across B=2...8 active sessions in one command buffer.
    func forwardBatchStep(
        _ sessions: [QWEngineSession], tokens: [Int],
        permit: QWGenerationPermit? = nil, headScratch: QWBatchHeadScratch? = nil,
        greedyOnly: Bool = false,
        gpuSamplingPlans: [QWBatchSlotSamplingPlan?]? = nil
    ) throws -> (rawIds: [Int], stepMs: Double, scratch: QWBatchHeadScratch) {
        let B = sessions.count
        guard (2...QWBatchHeadScratch.maxBatchRows).contains(B), tokens.count == B else {
            throw QWEngineDriverError.state("batched decode requires B=2...\(QWBatchHeadScratch.maxBatchRows) matching tokens")
        }
        guard canRunBatchedDecode else {
            throw QWEngineDriverError.state("model geometry/operators require quantum-interleaved batching")
        }
        return try withFlightPermit(permit) {
            try forwardBatchStepLocked(
                sessions, tokens: tokens, headScratch: headScratch,
                greedyOnly: greedyOnly, gpuSamplingPlans: gpuSamplingPlans
            )
        }
    }

    private func forwardBatchStepLocked(
        _ sessions: [QWEngineSession], tokens: [Int], headScratch: QWBatchHeadScratch?,
        greedyOnly: Bool, gpuSamplingPlans: [QWBatchSlotSamplingPlan?]?
    ) throws -> (rawIds: [Int], stepMs: Double, scratch: QWBatchHeadScratch) {
        let arb = gpuTurnArbitrator
        arb?.acquirePrimaryStepSync()
        defer { arb?.releasePrimaryStep() }
        let B = sessions.count
        guard verifiedSession == nil else {
            throw QWEngineDriverError.state("resolve pending verification before batched decode")
        }
        let tStep0 = Date()
        for b in 0..<B {
            let sess = sessions[b]
            guard !sess.sessionFinished, !sess.stateFailed, !sess.verificationPending else {
                throw QWEngineDriverError.state("cannot run batched step on finished or failed session")
            }
            let pos = sess.position
            guard pos < ropeRows else { throw QWEngineDriverError.posBeyondTable(pos) }
            guard tokens[b] >= 0, tokens[b] < geometry.vocab else { throw QWEngineDriverError.badToken(tokens[b]) }
            try maybePrefixPagePressure(session: sess) {
                if sess.kv.tokenCapacity <= pos {
                    try kvCache.grow(sess.kv, to: pos + QWKVCache.pageTokens)
                    sess.attnKVViews = try kvCache.layerViewsAll(sess.kv, layers: attnLayers)
                }
                try kvCache.prepareWrites(sess.kv, positions: pos..<(pos + 1))
            }
        }
        let scratch = try headScratch ?? sharedBatchHeadScratch()
        try prepareLSASessionsForBatchStep(sessions)
        try prepareMLASessionsForBatchStep(sessions)
        if let eg = engramRuntime {
            activeEngramPrefetch = eg.beginBatchPrefetch(
                tokens: tokens,
                positions: sessions.map(\.position),
                states: sessions.map(\.engramState),
                commit: true
            )
        }
        defer {
            activeEngramPrefetch?.waitAll()
            activeEngramPrefetch = nil
        }
        try copyEmbedRows(tokens, start: 0, count: B, to: prefixRows(psc.x, rows: B, cols: geometry.hidden, dt: .f16))
        if geometry.sharedExpertIntermediate > 0 && !geometry.sharedExpertHasGate, let s = psc.moe {
            let gPtr = s.gate.region.pointer.advanced(by: s.gate.offset).assumingMemoryBound(to: Float.self)
            for i in 0..<B { gPtr[i] = 1.0 }
        }
        guard let pair = hal.begin() else { throw QWEngineDriverError.state("cmdbuffer") }
        var cb: any MTLCommandBuffer = pair.0, enc: any MTLComputeCommandEncoder = pair.1
        activeCB = cb; activeEnc = enc; stepCBs = []
        var encoderEnded = false, committedFinalCB = false, stepCBsDrained = false
        defer {
            if !encoderEnded { (activeEnc ?? enc).endEncoding() }
            if !stepCBsDrained {
                if committedFinalCB { cb.waitUntilCompleted() }
                for sliceCb in stepCBs ?? [] { sliceCb.waitUntilCompleted() }
                if let pipe = coldEvents {
                    for bcb in pipe.bridgeCBs { bcb.waitUntilCompleted() }
                    pipe.shutdown(); coldEvents = nil
                }
                flushPendingColdUnloads()
            }
            activeCB = nil; activeEnc = nil; stepCBs = nil
        }
        for (v, p) in geometry.executionPlan.enumerated() {
            guard let denseKernel = layerKernels[p] as? DenseLayerKernel else {
                throw QWEngineDriverError.state("non-dense layer kernel encountered in batched decode")
            }
            try denseKernel.encodeBatchDecode(activeEnc ?? enc, driver: self, sessions: sessions, layer: v, weights: layersW[p])
        }
        cb = activeCB ?? cb; enc = activeEnc ?? enc
        try encodeBatchedHead(
            enc, scratch: scratch, count: B, greedyOnly: greedyOnly, gpuSamplingPlans: gpuSamplingPlans
        )
        encoderEnded = true
        hal.end(cb, enc)
        committedFinalCB = true
        let allCbs = (stepCBs?.isEmpty == false) ? (stepCBs! + [cb]) : [cb]
        defer { stepCBsDrained = true }
        try drainBatchStepCommandBuffers(allCbs)
        var rawIds: [Int] = []
        rawIds.reserveCapacity(B)
        for b in 0..<B {
            let tokId = scratch.readToken(b)
            rawIds.append((0..<geometry.vocab).contains(tokId) ? tokId : -1)
        }
        for b in 0..<B {
            guard rawIds[b] >= 0 else { continue }
            let pos = sessions[b].position
            sessions[b].position += 1; sessions[b].generated += 1
            sessions[b].neuralDraftBackoff?.recordSerialStep()
            if isWeightFreeSpeculation {
                sessions[b].roundRecord.consumedCount = sessions[b].position
                sessions[b].roundRecord.absolutePosition = sessions[b].position
                sessions[b].roundRecord.outputCount = sessions[b].generated
                sessions[b].trunkHiddenValid = sessions[b].trunkHidden != nil
            } else {
                sessions[b].batchedDecodeTouched = true
            }
            sessions[b].mlaIndexerStash = nil
            kvCache.markWritten(sessions[b].kv, upTo: pos + 1)
            if geometry.hasAnySlidingWindow || kvCache.hasSlidingWindow {
                try kvCache.recycleExpiredWindowPages(
                    sessions[b].kv,
                    currentPosition: pos + 1,
                    safetyMargin: geometry.descriptor.maxSpeculativeDrafts + QWKVCache.pageTokens)
            }
        }
        return (rawIds, Date().timeIntervalSince(tStep0) * 1000, scratch)
    }

    private func drainBatchStepCommandBuffers(_ cbs: [any MTLCommandBuffer]) throws {
        for sliceCb in cbs { sliceCb.waitUntilCompleted() }
        let coldFailure: (any Error)? = coldEvents.flatMap { pipe in
            let r = pipe.takeStepResult()
            pipe.tuneBridge()
            return r.failure
        }
        flushPendingColdUnloads()
        if let coldFailure { throw QWEngineDriverError.state("cold event staging: \(coldFailure)") }
        for sliceCb in cbs {
            if sliceCb.error != nil || sliceCb.status == .error {
                commandBufferErrors += 1
                throw hal.annotatedCommandBufferError(sliceCb, context: "batched decode cb")
            }
            if sliceCb.status != .completed {
                throw QWEngineDriverError.state("batched decode cb did not complete")
            }
        }
    }

    private func encodeBatchedHead(
        _ enc: any MTLComputeCommandEncoder,
        scratch: QWBatchHeadScratch,
        count B: Int,
        greedyOnly: Bool = false,
        gpuSamplingPlans: [QWBatchSlotSamplingPlan?]? = nil
    ) throws {
        enc.useResource(scratch.buffer, usage: [.read, .write])
        let xBatch = prefixRows(psc.ln1, rows: B, cols: geometry.hidden, dt: .f16)
        let needsHeadFwht: Bool = switch headStorage {
        case .f16: true
        case .bf16: hal.weightBasis.rotatesActivations
        case .q4g: false
        }
        if needsHeadFwht {
            encodeFwht32Fast(enc, x: xBatch)
            enc.memoryBarrier(scope: .buffers)
        }
        let softcap = geometry.finalLogitSoftcapping ?? 0.0
        let logitScale = geometry.logitOutputMultiplier
        if greedyOnly,
           supportsBatchGreedyMultiMax,
           (softcap == 0 && logitScale == 1.0) || QWHead.supportsStage1SoftcapArgmax(headStorage) {
            try head.encodeBatchedGreedyArgmax(
                enc, storage: headStorage, x: xBatch,
                keysHi: scratch.keysHiView(rows: B), keysLo: scratch.keysLoView(rows: B),
                tokens: scratch.tokensView(rows: B),
                M: B, N: geometry.vocab, softcap: softcap, logitScale: logitScale,
                multimaxParams: multimaxParams
            )
            return
        }
        let logitsBatch = scratch.logitsView(rows: B)
        try head.encode(enc, storage: headStorage, x: xBatch, gs: nil, y: logitsBatch, M: B,
                        softcap: softcap, logitScale: logitScale)
        if let mm = multimaxParams {
            enc.memoryBarrier(scope: .buffers)
            try head.encodeMultiMax(enc, logits: logitsBatch, params: mm, count: B * geometry.vocab)
        }
        enc.memoryBarrier(scope: .buffers)
        let selector = scratch.tokenSelector
        var usedSelector = false
        for b in 0..<B {
            if let plan = gpuSamplingPlans?[b], let selector {
                if usedSelector { enc.memoryBarrier(scope: .buffers) }
                let reps = plan.params.repetitionPenalty == 1.0 ? [] : [plan.repHistory]
                try selector.encodeStochasticDraft(
                    enc, hal: hal, logits: scratch.logitRow(b),
                    params: plan.params, rows: 1, proposalSlotBase: b,
                    destination: scratch.tokenRow(b), repetitionHistoryByRow: reps
                )
                usedSelector = true
            } else {
                try head.encodeArgmax(enc, y: scratch.logitRow(b), keysHi: scratch.keysHiRow(b),
                                      keysLo: scratch.keysLoRow(b), token: scratch.tokenRow(b),
                                      N: geometry.vocab, rejectNonFinite: true)
            }
        }
    }

    // MARK: - Continuous multi-session scheduler loop (B=1..8 + slice-interleaved prefill)

    private func runScheduledBatchLocked(
        initialJobs: [QWBatchScheduledJob],
        headScratch: QWBatchHeadScratch?,
        permit: QWGenerationPermit,
        pollPending: (_ freeSlots: Int) -> [QWBatchScheduledJob],
        requeueDelayed: ([QWBatchScheduledJob]) -> Void
    ) {
        let scratch = headScratch ?? (try? sharedBatchHeadScratch())
        var active: [QWBatchSlotState] = []
        defer { for slot in active where !slot.session.sessionFinished { finishSession(slot.session) } }
        var wave = QWBatchWaveState()

        func drainActiveCommits() throws {
            for idx in active.indices {
                try awaitCommitAndCheck(active[idx].session, context: "before multi-slot batch transition")
            }
        }
        func failSlot(at idx: Int, error: any Error) {
            let failed = active.remove(at: idx)
            finishSession(failed.session)
            failed.job.complete(.failure(error))
            wave.clearBlock()
        }
        func completeSlot(at idx: Int) {
            let slot = active.remove(at: idx)
            do {
                try awaitCommitAndCheck(slot.session, context: "before completing batch slot")
                finishAndCompleteSlot(slot)
            } catch {
                finishSession(slot.session)
                recoverFromCommandQueueFaultIfNeeded(error)
                slot.job.complete(.failure(error))
            }
            wave.clearBlock()
        }
        func pruneSlots(where predicate: (QWBatchSlotState) -> Bool) {
            for b in stride(from: active.count - 1, through: 0, by: -1) where predicate(active[b]) {
                completeSlot(at: b)
            }
        }
        func admitQueue(_ jobs: [QWBatchScheduledJob]) {
            guard !jobs.isEmpty else { return }
            do {
                try drainActiveCommits()
            } catch {
                for b in stride(from: active.count - 1, through: 0, by: -1) { failSlot(at: b, error: error) }
                recoverFromCommandQueueFaultIfNeeded(error)
                for job in jobs { job.complete(.failure(error)) }
                return
            }
            let waveCommonPrefix = Self.commonWavePrefixLength(for: jobs)
            let hadExistingDecodingPeers = active.contains(where: \.isDecoding)
            var waveLeaderUsed = false
            var deferred: [QWBatchScheduledJob] = []
            for job in jobs {
                if !deferred.isEmpty { deferred.append(job); continue }
                let isLeader = !waveLeaderUsed && job.request.usePrefixCache && job.request.visualSpans.isEmpty
                if isLeader { waveLeaderUsed = true }
                do {
                    if let slot = try admitBatchJobForScheduling(
                        job, commonWavePrefix: waveCommonPrefix, isWaveLeader: isLeader,
                        hasDecodingPeers: hadExistingDecodingPeers,
                        hasLiveDecodingPeers: active.contains(where: \.isDecoding),
                        permit: permit
                    ) {
                        if slot.output.finished { finishAndCompleteSlot(slot) } else { active.append(slot) }
                    }
                } catch let kvErr as QWKVError where !active.isEmpty {
                    if case .outOfPages = kvErr { deferred.append(job) } else { job.complete(.failure(kvErr)) }
                } catch {
                    recoverFromCommandQueueFaultIfNeeded(error)
                    job.complete(.failure(error))
                }
            }
            if deferred.isEmpty { wave.clearBlock() }
            else { wave.markBlocked(freeWatermark: kvCache.freePageCount); requeueDelayed(deferred) }
        }

        admitQueue(initialJobs)
        var decodeStepsBeforePrefill = 0
        var lastDecodeWaveMs: Double? = nil
        while !active.isEmpty {
            wave.refreshBlock(currentFree: kvCache.freePageCount)
            let openSlots = slotLock.withLock { freeSlots.count }
            if wave.canPollPending(openSlots: openSlots) {
                let newlyPolled = pollPending(openSlots)
                if !newlyPolled.isEmpty { admitQueue(newlyPolled) }
            }
            pruneSlots { $0.isDecoding && $0.session.position >= ropeRows }
            if active.isEmpty { break }

            let decodingIndices = active.indices.filter { active[$0].isDecoding }
            let hasPrefillingPeer = active.contains(where: { !$0.isDecoding })
            if !decodingIndices.isEmpty {
                if hasPrefillingPeer && decodeStepsBeforePrefill <= 0 {
                    decodeStepsBeforePrefill = Self.prefillDecodeCadenceBudget(for: active, lastDecodeMs: lastDecodeWaveMs)
                }
                let waveT0 = Date()
                let localEligible = eligibleBatchSlotIndices(
                    slots: decodingIndices.map { idx in
                        (active[idx].session.position, active[idx].maxNew - active[idx].output.generated.count)
                    },
                    maxRows: QWBatchHeadScratch.maxBatchRows
                )
                let stepIndices = localEligible.map { decodingIndices[$0] }
                let decRoundRobin = decodingIndices[wave.roundRobinIndex % decodingIndices.count]
                let execMode = selectDriverBatchExecutionMode(
                    stepIndices: stepIndices, active: active,
                    decodingCount: decodingIndices.count, decRoundRobin: decRoundRobin
                )
                if execMode != .speculativeRoundRobin {
                    do { try drainActiveCommits() } catch {
                        for slotIdx in stepIndices.sorted(by: >) { failSlot(at: slotIdx, error: error) }
                        recoverFromCommandQueueFaultIfNeeded(error)
                        continue
                    }
                    let packedRan: Bool
                    do {
                        packedRan = execMode == .packedSpeculative
                            ? try runPackedSpeculativeBatchStep(
                                stepIndices: stepIndices, active: &active, permit: permit
                            )
                            : false
                    } catch {
                        for slotIdx in stepIndices.sorted(by: >) { failSlot(at: slotIdx, error: error) }
                        recoverFromCommandQueueFaultIfNeeded(error)
                        continue
                    }
                    if packedRan {
                        pruneSlots { $0.output.finished }
                        wave.advanceRoundRobin(
                            stepIndices: localEligible, activeCount: decodingIndices.count,
                            mixedShortAndLong: localEligible.count < decodingIndices.count
                        )
                    } else {
                        let greedyOnly = supportsBatchGreedyMultiMax && stepIndices.allSatisfy { idx in
                            let slot = active[idx]
                            return slot.lpSampler == nil && slot.constraint == nil && slot.session.stochastic == nil
                        }
                        var gpuPlans: [QWBatchSlotSamplingPlan?]? = nil
                        if !greedyOnly, scratch?.tokenSelector != nil {
                            var built: [QWBatchSlotSamplingPlan?] = []
                            built.reserveCapacity(stepIndices.count)
                            var anyGPU = false
                            for idx in stepIndices {
                                let slot = active[idx]
                                if slot.lpSampler == nil, slot.constraint == nil,
                                   let owner = slot.session.stochastic, !owner.config.isGreedy,
                                   !owner.config.hasExplicitSeed {
                                    let cfg = owner.config
                                    let effTopK = cfg.topK > 0 ? min(cfg.topK, geometry.vocab) : geometry.vocab
                                    let isPureT = cfg.topP >= 1.0 && effTopK >= geometry.vocab
                                    let repArr = cfg.repetitionPenalty == 1.0 ? [] : slot.session.activeRepetitionHistory()
                                    let drawCount: UInt64 = isPureT ? UInt64(geometry.vocab) : 1
                                    if repArr.count <= QWTokenSelector.maxRepetitionTokens,
                                       let drawBase = try? owner.stream.reserveDraws(drawCount) {
                                        let p = QWStochasticSelectionParams(
                                            temperature: cfg.temperature, topK: effTopK, topP: cfg.topP,
                                            repetitionPenalty: cfg.repetitionPenalty,
                                            seed: owner.stream.seed, philoxOffsetBase: drawBase
                                        )
                                        built.append(QWBatchSlotSamplingPlan(params: p, repHistory: repArr))
                                        anyGPU = true
                                        continue
                                    }
                                }
                                built.append(nil)
                            }
                            if anyGPU { gpuPlans = built }
                        }
                        let stepResult: (rawIds: [Int], stepMs: Double, scratch: QWBatchHeadScratch)
                        do {
                            stepResult = try forwardBatchStep(
                                stepIndices.map { active[$0].session }, tokens: stepIndices.map { active[$0].pendingToken },
                                permit: permit, headScratch: scratch, greedyOnly: greedyOnly, gpuSamplingPlans: gpuPlans)
                        } catch {
                            for slotIdx in stepIndices.sorted(by: >) { failSlot(at: slotIdx, error: error) }
                            recoverFromCommandQueueFaultIfNeeded(error)
                            continue
                        }
                        observeDriverBatchStep(
                            stepIndices: stepIndices, active: active,
                            isStochastic: stepIndices.contains { active[$0].session.stochastic != nil },
                            ms: stepResult.stepMs
                        )
                        var failed: [(Int, any Error)] = []
                        for (batchIdx, slotIdx) in stepIndices.enumerated() {
                            active[slotIdx].output.markDecodeStartedIfNeeded()
                            let rawId = stepResult.rawIds[batchIdx]
                            guard (0..<geometry.vocab).contains(rawId) else {
                                failed.append((slotIdx, QWEngineDriverError.state(
                                    "batched head row \(batchIdx) rejected non-finite logits or invalid token \(rawId)")))
                                continue
                            }
                            do {
                                try consumeBatchPredictedToken(
                                    slot: &active[slotIdx], rawArgmax: rawId,
                                    logitsTensor: stepResult.scratch.logitRow(batchIdx),
                                    logitBuf: stepResult.scratch.logitBuffer(batchIdx), stepMsValue: stepResult.stepMs,
                                    preSampledToken: gpuPlans?[batchIdx] != nil ? rawId : nil)
                            } catch { failed.append((slotIdx, error)) }
                        }
                        for (slotIdx, slotError) in failed.sorted(by: { $0.0 > $1.0 }) { failSlot(at: slotIdx, error: slotError) }
                        if let poisonErr = failed.first(where: { QWHal.isCommandQueuePoisonError($0.1) })?.1 {
                            recoverFromCommandQueueFaultIfNeeded(poisonErr)
                        }
                        pruneSlots { $0.output.finished }
                        wave.advanceRoundRobin(
                            stepIndices: localEligible, activeCount: decodingIndices.count,
                            mixedShortAndLong: localEligible.count < decodingIndices.count
                        )
                    }
                } else {
                    let decPos = wave.roundRobinIndex % decodingIndices.count
                    let idx = decodingIndices[decPos]
                    let allowAsyncSolo = (active.count == 1) && (QWBatchAdmissionCounter.preparingCount == 0)
                    let quantum = QWBatchPartitionSelection.serialQuantum(
                        canRunBatchedDecode: canRunBatchedDecode, activeCount: decodingIndices.count,
                        canSpeculateCurrent: canSpeculateSlot(active[idx])
                    )
                    if !allowAsyncSolo {
                        do { try drainActiveCommits() } catch {
                            failSlot(at: idx, error: error)
                            recoverFromCommandQueueFaultIfNeeded(error)
                            continue
                        }
                    }
                    for _ in 0..<quantum where idx < active.count && !active[idx].output.finished {
                        if active[idx].session.position >= ropeRows { active[idx].output.finished = true; break }
                        do {
                            try stepSingleSlot(&active[idx], allowAsyncCommit: allowAsyncSolo, permit: permit)
                        } catch {
                            failSlot(at: idx, error: error)
                            recoverFromCommandQueueFaultIfNeeded(error)
                            break
                        }
                    }
                    if idx < active.count, active[idx].output.finished {
                        completeSlot(at: idx)
                        wave.finishSerialSlotRemoved(activeCount: active.filter(\.isDecoding).count)
                    } else {
                        wave.advanceSerialSlot(activeCount: active.filter(\.isDecoding).count)
                    }
                }
                lastDecodeWaveMs = Date().timeIntervalSince(waveT0) * 1000.0
                if hasPrefillingPeer {
                    decodeStepsBeforePrefill -= 1
                    if active.contains(where: \.isDecoding) && decodeStepsBeforePrefill > 0 {
                        continue
                    }
                }
            }
            decodeStepsBeforePrefill = 0

            if let pfIdx = active.firstIndex(where: { !$0.isDecoding }) {
                let hasDecodingNow = active.contains(where: \.isDecoding)
                    || QWBatchAdmissionCounter.preparingCount > 0
                do {
                    try drainActiveCommits()
                    try stepPrefillingSlot(&active[pfIdx], hasDecodingPeers: hasDecodingNow, permit: permit)
                    if active[pfIdx].output.finished {
                        completeSlot(at: pfIdx)
                    }
                } catch let kvErr as QWKVError where active.count > 1 {
                    if case .outOfPages = kvErr {
                        let delayed = active.remove(at: pfIdx)
                        finishSession(delayed.session)
                        wave.markBlocked(freeWatermark: kvCache.freePageCount)
                        requeueDelayed([delayed.job])
                    } else {
                        failSlot(at: pfIdx, error: kvErr)
                    }
                } catch {
                    failSlot(at: pfIdx, error: error)
                    recoverFromCommandQueueFaultIfNeeded(error)
                }
            }
        }
    }

    func runScheduledBatch(
        initialJobs: [QWBatchScheduledJob],
        headScratch _: QWBatchHeadScratch? = nil,
        pollPending: (_ freeSlots: Int) -> [QWBatchScheduledJob],
        requeueDelayed: ([QWBatchScheduledJob]) -> Void
    ) {
        trunkExecutor.runScheduledBatch(
            initialJobs: initialJobs,
            pollPending: pollPending,
            requeueDelayed: requeueDelayed
        )
    }

    func runStandardScheduledBatch(
        initialJobs: [QWBatchScheduledJob],
        headScratch: QWBatchHeadScratch? = nil,
        pollPending: (_ freeSlots: Int) -> [QWBatchScheduledJob],
        requeueDelayed: ([QWBatchScheduledJob]) -> Void
    ) {
        withDriverGenerateLock {
            let permit: QWGenerationPermit
            do { permit = try acquireRequest() } catch {
                for job in initialJobs { job.complete(.failure(error)) }
                return
            }
            defer { releaseRequest(permit) }
            runScheduledBatchLocked(
                initialJobs: initialJobs, headScratch: headScratch, permit: permit,
                pollPending: pollPending, requeueDelayed: requeueDelayed)
        }
    }

    func canSpeculateSlot(_ slot: QWBatchSlotState) -> Bool {
        slot.isDecoding && QWBatchPartitionSelection.isSlotSpeculatable(
            speculativeEnabled: slot.speculativeEnabled,
            remaining: slot.maxNew - slot.output.generated.count,
            hasLogprobsSampler: slot.lpSampler != nil,
            isUnconstrainedNow: slot.constraint?.isUnconstrainedNow ?? true,
            hasConstraint: slot.constraint != nil,
            hasConstraintSampler: slot.constraintSampler != nil,
            canSpeculateConstrained: canSpeculateConstraint(slot.constraint)
        ) && canRunSpeculativeRound(slot.session, constraintOverride: slot.constraint)
    }

    private func stepSingleSlot(
        _ slot: inout QWBatchSlotState,
        allowAsyncCommit: Bool,
        permit: QWGenerationPermit
    ) throws {
        slot.output.markDecodeStartedIfNeeded()
        let saved = (activeConstraint, activeCollectLogprobs, activeRelaxedMarginOverride, mtpRelaxedMinProb)
        defer {
            (activeConstraint, activeCollectLogprobs, activeRelaxedMarginOverride, mtpRelaxedMinProb) = saved
        }
        activeRelaxedMarginOverride = slot.relaxedMarginOverride
        if let minP = slot.relaxedMinProb { mtpRelaxedMinProb = minP }
        let remaining = slot.maxNew - slot.output.generated.count
        if canSpeculateSlot(slot) {
            activeConstraint = slot.constraint.flatMap { c in slot.constraintSampler.map { (c, $0) } }
            activeCollectLogprobs = false
            let accBefore = mtpDraftAccepted, propBefore = mtpDraftProposals
            let t0 = Date()
            let decision = try executeSpeculativeRoundStep(
                slot.session, remaining: remaining, stopIDs: slot.stopIDs,
                drain: !allowAsyncCommit,
                waitForStreamCommit: allowAsyncCommit && slot.job.onToken != nil,
                store: prefixStore, permit: permit
            )
            let accDelta = max(0, mtpDraftAccepted - accBefore)
            let propDelta = max(0, mtpDraftProposals - propBefore)
            if let next = decision.pendingToken { slot.pendingToken = next }
            let roundMs = Date().timeIntervalSince(t0) * 1000
            slot.output.recordSpeculativeRound(
                tokens: decision.tokens, stepMsValue: roundMs,
                maxNew: slot.maxNew, stopped: decision.stopped, stoppedToken: decision.stoppedToken,
                onToken: slot.job.onToken, acceptedDelta: accDelta, proposalsDelta: propDelta
            )
            observeDriverSingleSpecStep(slot: slot, ms: roundMs, accepted: accDelta, proposed: propDelta)
            return
        }
        activeConstraint = nil
        activeCollectLogprobs = (slot.lpSampler != nil || slot.constraint != nil || slot.session.stochastic != nil)
        let t0 = Date()
        let nextArgmax: Int = try withFlightPermit(permit) {
            guard let id = try forwardStep(slot.session, token: slot.pendingToken) else {
                throw QWEngineDriverError.state("serial forward step returned nil")
            }
            return id
        }
        try consumeBatchPredictedToken(
            slot: &slot, rawArgmax: nextArgmax, logitsTensor: sc.logits,
            logitBuf: batchScLogitsBuffer, stepMsValue: Date().timeIntervalSince(t0) * 1000
        )
    }

    private func selectBatchToken(
        slot: QWBatchSlotState, rawArgmax: Int, logitsTensor: QWTensorValue,
        logitBuf: UnsafeBufferPointer<Float>, repArr: [Int]
    ) throws -> Int {
        func sampleStochastic(_ owner: QWStochasticSession) throws -> Int {
            try owner.stream.sampleTarget(owner.distribution(logits: logitsTensor, repetitionHistory: repArr))
        }
        if let constraint = slot.constraint, let sampler = slot.constraintSampler {
            let chosen: Int
            if let allowed = try constraint.allowedTokens() {
                let rep = sampler.config.repetitionPenalty == 1.0 ? Set<Int>() : Set(repArr)
                chosen = try sampler.constrainedToken(logits: logitBuf, allowed: allowed, repetitionHistory: rep)
            } else if let owner = slot.session.stochastic {
                chosen = try sampleStochastic(owner)
            } else if sampler.config.isGreedy {
                chosen = sampler.config.repetitionPenalty == 1.0 ? rawArgmax
                    : try sampler.penalisedGreedyToken(logits: logitBuf, repetitionHistory: Set(repArr))
            } else {
                chosen = try sampler.sampleToken(
                    logits: logitBuf, repetitionHistory: sampler.config.repetitionPenalty == 1.0 ? [] : repArr
                )
            }
            try constraint.accept(chosen)
            return chosen
        }
        return try slot.session.stochastic.map(sampleStochastic) ?? rawArgmax
    }

    func consumeBatchPredictedToken(
        slot: inout QWBatchSlotState, rawArgmax: Int, logitsTensor: QWTensorValue,
        logitBuf: UnsafeBufferPointer<Float>, stepMsValue: Double?,
        preSampledToken: Int? = nil
    ) throws {
        let chosen: Int
        if let preSampledToken {
            chosen = preSampledToken
        } else {
            let repArr = slot.session.activeRepetitionHistory()
            chosen = try selectBatchToken(
                slot: slot, rawArgmax: rawArgmax, logitsTensor: logitsTensor, logitBuf: logitBuf, repArr: repArr
            )
        }
        if let owner = slot.session.stochastic {
            slot.session.roundRecord.samplerDrawIndex = owner.stream.drawsConsumed
        }
        slot.pendingToken = chosen
        slot.session.roundRecord.pendingToken = chosen
        slot.session.roundRecord.outputCount = slot.session.generated
        guard slot.output.beginPredictedToken(chosen, stopIDs: slot.stopIDs, stepMsValue: stepMsValue) else { return }
        if let lpSampler = slot.lpSampler {
            let lp = lpSampler.computeTokenLogprob(logits: logitBuf, chosenToken: chosen, topK: slot.topKCount)
            slot.logprobs.append(lp)
            slot.job.request.onTokenLogprob?(lp)
        }
        if (slot.constraint?.isUnconstrainedNow ?? true), let prev1 = slot.session.tokenHistory.last {
            let prev2 = slot.session.tokenHistory.count >= 2
                ? slot.session.tokenHistory[slot.session.tokenHistory.count - 2] : nil
            slot.session.tokenRecycler.recordTransition(previous: prev2, current: prev1, next: chosen)
        }
        slot.session.tokenHistory.append(chosen)
        slot.output.finishPredictedToken(maxNew: slot.maxNew, accepted: slot.job.onToken?(chosen) ?? true)
    }

    func finishAndCompleteSlot(_ slot: QWBatchSlotState) {
        finishSession(slot.session)
        let decodeSec = slot.output.decodeDurationSeconds() ?? 0
        let summary = slot.output.speculativeSummary(
            enabled: slot.speculativeEnabled,
            proposals: slot.output.speculativeProposals,
            accepted: slot.output.speculativeAccepted,
            label: speculativeSummaryLabel
        )
        lastPromptTokens = slot.job.request.prompt.count
        lastStopToken = slot.output.stoppedToken
        lastRequestedBackend = slot.job.request.speculative.mtpBackend
        if slot.output.speculativeRounds > 0 {
            lastGeneration = nil
            lastExperimentalGeneration = QWExperimentalGenerationStats(
                promptTokens: slot.job.request.prompt.count,
                generatedTokens: slot.output.generated.count,
                prefillSec: slot.output.prefillSeconds,
                decodeSec: decodeSec,
                roundMs: slot.output.stepMs,
                roundTokenCounts: slot.output.stepTokenCounts
            )
        } else {
            lastExperimentalGeneration = nil
            lastGeneration = QWGenerationStats(
                promptTokens: slot.job.request.prompt.count,
                generatedTokens: slot.output.generated.count,
                prefillSec: slot.output.prefillSeconds,
                decodeSec: decodeSec,
                firstTokenSec: slot.output.firstTokenSeconds,
                stepMs: slot.output.stepMs
            )
        }
        if let cache = slot.cacheAnswer, let store = prefixStore {
            lastPrefixCacheStats = QWPrefixCacheStats(
                hit: cache.hit, matchedTokens: cache.matchedTokens,
                chargedBytes: store.chargedBytes, evictions: store.evictions,
                skippedOversize: false, tier: cache.tier
            )
        }
        slot.job.complete(.success(QWGenerationResult(
            tokens: slot.output.generated, stepMs: slot.output.stepMs,
            stepTokenCounts: slot.output.stepTokenCounts,
            prefillSeconds: slot.output.prefillSeconds,
            firstTokenSeconds: slot.output.firstTokenSeconds,
            decodeSeconds: slot.output.decodeDurationSeconds(),
            prefillGPUSeconds: slot.output.prefillGPUSeconds > 0 ? slot.output.prefillGPUSeconds : nil,
            stopTokenID: slot.output.stoppedToken, cache: slot.cacheAnswer,
            speculativeSummary: summary, tokenLogprobs: slot.logprobs
        )))
    }
}
