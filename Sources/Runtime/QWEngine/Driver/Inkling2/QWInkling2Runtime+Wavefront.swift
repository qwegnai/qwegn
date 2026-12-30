// QWInkling2Runtime+Wavefront.swift — Continuous B=2..4 wavefront scheduler loop for Inkling-2.
import Foundation
import QWCore
import QWHead

extension QWInkling2Runtime {
    private struct WaveSlotState {
        let slot: Ink2SlotState
        let job: QWBatchScheduledJob
        let sampler: QWSampler
        let lpSampler: QWSampler?
        let topKCount: Int
        let usePenalty: Bool
        let canUseGreedyHead: Bool
        let effectiveMaxNew: Int
        let decodeStart: ContinuousClock.Instant
        let prefillSec: Double
        var firstTokenSec: Double
        let cacheAnswer: QWCacheAnswer?
        var pos: Int
        var pendingToken: Int
        var recentGeneratedForPenalty: [Int] = []
        var penaltyHistory: [Int] = []
        var allowedScratch: [Int] = []
        var generated: [Int] = []
        var stepMs: [Double] = []
        var stepCounts: [Int] = []
        var collectedLogprobs: [QWTokenLogprob] = []
        var stopTokenID: Int? = nil
        var finished: Bool = false
        var failedError: (any Error)? = nil
    }

    private func validateWaveRequest(_ req: QWGenerationRequest) -> (any Error)? {
        if req.usePrefixCache && !hasPrefixCacheTier {
            return QWEngineDriverError.state("the request wants a prefix cache this engine does not have")
        }
        for tok in req.prompt where tok < 0 || tok >= descriptor.vocab {
            return QWModuleError.invalidToken(tok)
        }
        if req.prompt.count >= capacity {
            return QWEngineError.state(
                "prompt length \(req.prompt.count) meets/exceeds capacity \(capacity)"
            )
        }
        return nil
    }

    func sharedBatchModeSelector() -> QWBatchExecutionModeSelector {
        if let existing = batchModeSelector { return existing }
        let numE = descriptor.numExperts ?? 0
        let topK = descriptor.expertsPerTok ?? 0
        let headBytes: Double = {
            switch weights.lmHeadStorage {
            case .f16(let t), .bf16(let t): return Double(t.bytes)
            case .q4g(let w): return Double(w.blocks.bytes)
            }
        }()
        let loopPasses = max(1, ink2.loopNumPasses)
        let loopedCount = max(0, ink2.loopCoreEnd - ink2.loopCoreStart)
        let effectiveLayers = descriptor.numLayers + loopedCount * (loopPasses - 1)
        var sharedBytes: Double = headBytes
        var perExpBytes: Double = 0
        var globalWeightedLayers: Double = 0
        for (i, lw) in weights.layers.enumerated() {
            let mult = (i >= ink2.loopCoreStart && i < ink2.loopCoreEnd) ? Double(loopPasses) : 1.0
            let attnBytes = lw.qProjW.residentBytes + lw.kProjW.residentBytes + lw.vProjW.residentBytes
                + lw.oProjW.residentBytes + lw.gateProjW.residentBytes
                + lw.rProjW.residentBytes + lw.sinkProjW.residentBytes
            let ctrlBytes: Int = lw.controllers.map { c in
                c.attn.downW.residentBytes + c.attn.forgetGainW.residentBytes
                    + c.k.downW.residentBytes + c.k.forgetGainW.residentBytes
                    + c.v.downW.residentBytes + c.v.forgetGainW.residentBytes
                    + c.mlp.downW.residentBytes + c.mlp.forgetGainW.residentBytes
            } ?? 0
            sharedBytes += Double(attnBytes + ctrlBytes + lw.routerGate.length) * mult
            if numE > 0 {
                let expBytes = lw.experts.gateUpBank.residentBytes + lw.experts.downBank.residentBytes
                perExpBytes += (Double(expBytes) / Double(numE)) * mult
            }
            if !lw.isSliding { globalWeightedLayers += mult }
        }
        let kvBytesPerTok = globalWeightedLayers * Double(2 * descriptor.kvHeads * descriptor.headDim)
            * (Double(kvMode.bitsPerElement) / 8.0)
        let kind: QWBatchDrafterKind
        let drafterBytes: Double
        if activeMtpDrafts <= 0 {
            kind = .none
            drafterBytes = 0
        } else if let df = dflash, dflashTapBuf != nil {
            kind = .blockDiffusion
            drafterBytes = Double(df.weightBytes)
        } else if let ds = dspark {
            kind = .dspark
            drafterBytes = Double(ds.totalBytes)
        } else {
            kind = .none
            drafterBytes = 0
        }
        let bw = hal.caps.measuredReadBWBps
            ?? QWLSARooflineHardware.estimatedBandwidthBps(gpuCores: hal.caps.gpuCores)
        let geom = QWBatchRooflineGeometry(
            sharedTrunkBytes: sharedBytes,
            numExperts: numE,
            expertsPerTok: topK,
            perExpertBytes: perExpBytes,
            kvBytesPerToken: kvBytesPerTok,
            drafterStepBytes: drafterBytes,
            lmHeadBytes: headBytes,
            vocabSize: ink2.unpaddedVocabSize,
            numLayers: effectiveLayers,
            dramBandwidthBps: bw,
            drafterKind: kind,
            maxDrafts: activeMtpDrafts
        )
        let created = QWBatchExecutionModeSelector(geometry: geom)
        batchModeSelector = created
        return created
    }

    /// Global-equivalent attended KV tokens (matches `kvBytesPerTok` summed across global visits only).
    func effectiveLSAKVTokens(pos rawPos: Int) -> Int {
        let pos = max(0, rawPos)
        let numVisits = descriptor.executionPlan.count
        guard pos > 0, numVisits > 0 else { return 0 }
        let fullEff: Int
        if let lsa = lsaOperator {
            let thr = lsa.decodeSparseThreshold(kvBits: kvMode.bitsPerElement, sequenceLength: pos)
            fullEff = pos >= thr ? min(pos, lsa.config.effectiveBudget(forSequenceLength: pos)) : pos
        } else {
            fullEff = pos
        }
        var sumEff = 0
        var globalVisits = 0
        for layer in descriptor.executionPlan {
            if ink2.isSlidingLayer(layer) {
                sumEff += min(pos, ink2.slidingWindowSize)
            } else {
                sumEff += fullEff
                globalVisits += 1
            }
        }
        return sumEff / max(1, globalVisits)
    }

    static func shouldPreferSequentialSpeculation(
        activeMtpDrafts: Int,
        request req: QWGenerationRequest,
        effectiveMaxNew effNew: Int,
        hasDFlash: Bool,
        hasDSpark: Bool,
        expectedWaveSize: Int = 2,
        selector: QWBatchExecutionModeSelector? = nil,
        effectiveKVTokens: Int? = nil,
        mutateHysteresis: Bool = true
    ) -> Bool {
        guard activeMtpDrafts > 0, req.speculative.enabled, effNew >= 2, effNew <= 512,
              !req.collectLogprobs, req.constraint == nil,
              !(req.sampling.hasExplicitSeed && !req.sampling.isGreedy) else {
            return false
        }
        let hasDSparkSpec = hasDSpark
        guard hasDFlash || hasDSparkSpec else { return false }
        guard let selector else { return expectedWaveSize < 2 }
        let waveSize = max(2, expectedWaveSize)
        let effKV = max(0, effectiveKVTokens ?? req.prompt.count)
        return selector.selectMode(
            slotIDs: Array(0..<waveSize),
            packedDraftsPerSlot: Array(repeating: 0, count: waveSize),
            isStochastic: !req.sampling.isGreedy || req.sampling.repetitionPenalty != 1.0,
            supportsBatched: true,
            supportsPacked: false,
            supportsRoundRobin: true,
            effectiveKVTokens: Array(repeating: effKV, count: waveSize),
            mutateHysteresis: mutateHysteresis
        ) == .speculativeRoundRobin
    }

    private func isWavefrontEligible(
        _ req: QWGenerationRequest, slotCap: Int, expectedWaveSize: Int = 2,
        committedStochasticBuckets: inout Set<Bool>
    ) -> Bool {
        guard req.visualSpans.isEmpty, !req.prompt.isEmpty, req.maxNew > 0 else { return false }
        let effNew = min(req.maxNew, max(0, capacity - req.prompt.count))
        guard effNew > 0 else { return false }
        let maxPos = req.prompt.count + effNew
        if maxPos > slotCap { return false }
        if let lsa = lsaOperator, maxPos > lsa.config.denseBypassThreshold(forSequenceLength: maxPos) { return false }
        let isStoch = !req.sampling.isGreedy || req.sampling.repetitionPenalty != 1.0
        let firstInBucket = committedStochasticBuckets.insert(isStoch).inserted
        if Self.shouldPreferSequentialSpeculation(
            activeMtpDrafts: activeMtpDrafts,
            request: req,
            effectiveMaxNew: effNew,
            hasDFlash: dflash != nil && dflashTapBuf != nil,
            hasDSpark: dspark != nil,
            expectedWaveSize: expectedWaveSize,
            selector: sharedBatchModeSelector(),
            effectiveKVTokens: effectiveLSAKVTokens(pos: req.prompt.count),
            mutateHysteresis: firstInBucket
        ) {
            return false
        }
        return true
    }

    private func isWavefrontEligible(
        _ req: QWGenerationRequest, slotCap: Int, expectedWaveSize: Int = 2,
        mutateHysteresis: Bool = false
    ) -> Bool {
        var buckets: Set<Bool> = mutateHysteresis ? [] : [true, false]
        return isWavefrontEligible(
            req, slotCap: slotCap, expectedWaveSize: expectedWaveSize,
            committedStochasticBuckets: &buckets
        )
    }

    private func runSequentialJob(_ job: QWBatchScheduledJob) {
        do {
            if job.request.usePrefixCache && !hasPrefixCacheTier {
                throw QWEngineDriverError.state("the request wants a prefix cache this engine does not have")
            }
            let res = try runGenerationLocked(request: job.request, onToken: job.onToken, onStopToken: nil)
            job.complete(.success(res))
        } catch {
            recoverFromCommandQueueFaultIfNeeded(error)
            job.complete(.failure(error))
        }
    }

    private func completeWaveSlot(_ state: WaveSlotState, clock: ContinuousClock) {
        if let err = state.failedError {
            state.job.complete(.failure(err))
            return
        }
        let decodeSec = elapsedSeconds(state.decodeStart.duration(to: clock.now))
        let result = QWGenerationResult(
            tokens: state.generated,
            stepMs: state.stepMs,
            stepTokenCounts: state.stepCounts,
            prefillSeconds: state.prefillSec,
            firstTokenSeconds: state.firstTokenSec,
            decodeSeconds: decodeSec,
            stopTokenID: state.stopTokenID,
            cache: state.cacheAnswer,
            speculativeSummary: nil,
            tokenLogprobs: state.collectedLogprobs
        )
        stateLock.withLock { _lastResult = result }
        state.job.complete(.success(result))
    }

    private func prefillWaveSlot(
        _ req: QWGenerationRequest,
        slot: Ink2SlotState,
        prefix: PrefixSetupResult,
        canUseGreedyHead: Bool
    ) throws -> Int {
        var pos = prefix.pos
        let retainTargets = prefix.retainTargets
        for retainLen in retainTargets where retainLen > pos && retainLen < req.prompt.count {
            let startPos = pos
            let seg = Array(req.prompt[pos..<retainLen])
            _ = try withGPUTurn {
                try forwardPass.forwardOnSlot(
                    slot: slot, tokens: seg, posOffset: startPos, runHeadRows: 0,
                    greedyHead: false, useLSA: false, profiler: prefillProfiler,
                    onPrefillProgress: { done, _ in req.onPrefillProgress?(startPos + done, req.prompt.count) }
                )
            }
            pos = retainLen
            storePrefixSnapshot(slot: slot, tokens: Array(req.prompt.prefix(retainLen)),
                                salt: req.cacheSalt, isBranchCheckpoint: true)
        }
        if let normRow = prefix.restoredExactFinalNorm {
            try withGPUTurn {
                try forwardPass.runHeadFromFinalNorm(
                    finalNormRow: normRow, greedyHead: canUseGreedyHead, profiler: prefillProfiler
                )
            }
            req.onPrefillProgress?(pos, req.prompt.count)
        } else if pos < req.prompt.count {
            let startPos = pos
            let seg = Array(req.prompt[pos..<req.prompt.count])
            let lastChunkRows = try withGPUTurn {
                try forwardPass.forwardOnSlot(
                    slot: slot, tokens: seg, posOffset: startPos, runHeadRows: 1,
                    greedyHead: canUseGreedyHead, useLSA: false, profiler: prefillProfiler,
                    onPrefillProgress: { done, _ in req.onPrefillProgress?(startPos + done, req.prompt.count) }
                )
            }
            pos = req.prompt.count
            if retainTargets.contains(pos) {
                storePrefixSnapshot(
                    slot: slot, tokens: Array(req.prompt.prefix(pos)),
                    salt: req.cacheSalt, lastChunkRowsForFinalNorm: lastChunkRows,
                    isBranchCheckpoint: false, pinToSlot: false
                )
            }
        }
        return pos
    }

    private func admitWaveJob(
        _ job: QWBatchScheduledJob,
        slot: Ink2SlotState,
        clock: ContinuousClock
    ) throws -> WaveSlotState? {
        let req = job.request
        let prefillStart = clock.now
        let prefix = preparePrefixState(for: req, slot: slot, allowAuxOperators: false)
        let V = ink2.unpaddedVocabSize
        let logitsPtr = session.logitsF32Buf.contents().assumingMemoryBound(to: Float.self)
        let headTokPtr = session.headTokensBuf.contents().assumingMemoryBound(to: Int32.self)
        let sampler = QWSampler(config: req.sampling)
        let lpSampler = req.collectLogprobs ? QWSampler(config: req.sampling) : nil
        let topKCount = max(0, min(20, req.topLogprobsCount))
        let usePenalty = sampler.config.repetitionPenalty != 1.0
        let canUseGreedyHead = sampler.config.isGreedy && !usePenalty
            && req.constraint == nil && lpSampler == nil
        let pos = try prefillWaveSlot(req, slot: slot, prefix: prefix, canUseGreedyHead: canUseGreedyHead)
        let prefillSec = elapsedSeconds(prefillStart.duration(to: clock.now))
        let effectiveMaxNew = min(max(0, req.maxNew), max(0, slot.capacity - pos))
        let decodeStart = clock.now
        var state = WaveSlotState(
            slot: slot, job: job, sampler: sampler, lpSampler: lpSampler, topKCount: topKCount,
            usePenalty: usePenalty, canUseGreedyHead: canUseGreedyHead, effectiveMaxNew: effectiveMaxNew,
            decodeStart: decodeStart, prefillSec: prefillSec, firstTokenSec: prefillSec,
            cacheAnswer: prefix.cacheAnswer, pos: pos, pendingToken: 0
        )
        guard effectiveMaxNew > 0 else {
            state.finished = true
            completeWaveSlot(state, clock: clock)
            return nil
        }
        let tok0 = try sampleRowToken(
            row: 0, vocab: V, useGreedyHead: canUseGreedyHead,
            logitsPtr: logitsPtr, headTokPtr: headTokPtr,
            sampler: sampler, penaltyHistory: [],
            constraint: req.constraint, allowedScratch: &state.allowedScratch
        )
        state.firstTokenSec = elapsedSeconds(prefillStart.duration(to: clock.now))
        let emit0 = try consumeEmittedToken(
            tok0, row: 0, vocab: V, logitsPtr: logitsPtr,
            stopIDs: req.stopIDs, constraint: req.constraint,
            lpSampler: lpSampler, topKCount: topKCount, usePenalty: usePenalty,
            recentGeneratedForPenalty: &state.recentGeneratedForPenalty,
            penaltyHistory: &state.penaltyHistory, generated: &state.generated,
            collectedLogprobs: &state.collectedLogprobs, stopTokenID: &state.stopTokenID,
            onTokenLogprob: req.onTokenLogprob, onStopToken: nil, onToken: job.onToken
        )
        if emit0 == .stopped {
            state.finished = true
            completeWaveSlot(state, clock: clock)
            return nil
        }
        state.pendingToken = tok0
        if emit0 == .cancelled || state.generated.count >= effectiveMaxNew {
            state.finished = true
            completeWaveSlot(state, clock: clock)
            return nil
        }
        return state
    }

    private func consumeDecodedRow(
        state: inout WaveSlotState,
        row: Int,
        elapsedMs: Double,
        usedGreedyHead: Bool,
        V: Int,
        logitsPtr: UnsafeMutablePointer<Float>,
        headTokPtr: UnsafeMutablePointer<Int32>
    ) {
        do {
            let tok = try sampleRowToken(
                row: row, vocab: V, useGreedyHead: usedGreedyHead,
                logitsPtr: logitsPtr, headTokPtr: headTokPtr,
                sampler: state.sampler, penaltyHistory: state.penaltyHistory,
                constraint: state.job.request.constraint, allowedScratch: &state.allowedScratch
            )
            state.stepMs.append(elapsedMs)
            let outcome = try consumeEmittedToken(
                tok, row: row, vocab: V, logitsPtr: logitsPtr,
                stopIDs: state.job.request.stopIDs, constraint: state.job.request.constraint,
                lpSampler: state.lpSampler, topKCount: state.topKCount, usePenalty: state.usePenalty,
                recentGeneratedForPenalty: &state.recentGeneratedForPenalty,
                penaltyHistory: &state.penaltyHistory, generated: &state.generated,
                collectedLogprobs: &state.collectedLogprobs, stopTokenID: &state.stopTokenID,
                onTokenLogprob: state.job.request.onTokenLogprob, onStopToken: nil, onToken: state.job.onToken
            )
            if outcome == .stopped {
                state.stepCounts.append(0)
                state.finished = true
                return
            }
            state.stepCounts.append(1)
            state.pendingToken = tok
            if outcome == .cancelled || state.generated.count >= state.effectiveMaxNew {
                state.finished = true
            }
        } catch {
            state.failedError = error
            state.finished = true
        }
    }

    /// Runs continuous B=2..4 Inkling-2 batch wavefront under `execLock`, preserving solo fallback.
    func runScheduledBatch(
        initialJobs: [QWBatchScheduledJob],
        pollPending: (_ freeSlots: Int) -> [QWBatchScheduledJob],
        requeueDelayed: ([QWBatchScheduledJob]) -> Void
    ) {
        execLock.withLock {
            resetSharedAuxOperators()
            defer { resetSharedAuxOperators() }
            guard waveSlots.count > 1 else {
                for job in initialJobs { runSequentialJob(job) }
                return
            }

            let waveSlotCap = waveSlots.dropFirst().first?.capacity ?? waveSlots[0].capacity
            var eligible: [QWBatchScheduledJob] = []
            var sequential: [QWBatchScheduledJob] = []
            let expectedWave = max(2, min(waveSlots.count, initialJobs.count))
            // Advance hysteresis at most once per (isStochastic) bucket for this wave so identical jobs stay unified.
            var committedStochasticBuckets: Set<Bool> = []
            for job in initialJobs {
                if let err = validateWaveRequest(job.request) {
                    job.complete(.failure(err))
                } else if isWavefrontEligible(
                    job.request, slotCap: waveSlotCap, expectedWaveSize: expectedWave,
                    committedStochasticBuckets: &committedStochasticBuckets
                ) {
                    eligible.append(job)
                } else {
                    sequential.append(job)
                }
            }
            guard eligible.count >= 2 else {
                for job in eligible { runSequentialJob(job) }
                for job in sequential { runSequentialJob(job) }
                return
            }

            let clock = ContinuousClock()
            let V = ink2.unpaddedVocabSize
            let logitsPtr = session.logitsF32Buf.contents().assumingMemoryBound(to: Float.self)
            let headTokPtr = session.headTokensBuf.contents().assumingMemoryBound(to: Int32.self)
            prefillProfiler?.reset()
            decodeProfiler?.reset()

            var freeSlotIndices = Array(0..<waveSlots.count)
            var active: [WaveSlotState] = []
            var overflow = eligible

            func releaseSlot(_ idx: Int) {
                freeSlotIndices.append(idx)
                freeSlotIndices.sort()
            }

            func tryAdmit(_ job: QWBatchScheduledJob) {
                guard !freeSlotIndices.isEmpty else { return }
                let slotIdx = freeSlotIndices.removeFirst()
                do {
                    if let state = try admitWaveJob(job, slot: waveSlots[slotIdx], clock: clock) {
                        active.append(state)
                    } else {
                        releaseSlot(slotIdx)
                    }
                } catch {
                    recoverFromCommandQueueFaultIfNeeded(error)
                    job.complete(.failure(error))
                    releaseSlot(slotIdx)
                }
            }

            while !freeSlotIndices.isEmpty && !overflow.isEmpty {
                tryAdmit(overflow.removeFirst())
            }

            while !active.isEmpty || !overflow.isEmpty {
                while !freeSlotIndices.isEmpty && !overflow.isEmpty {
                    tryAdmit(overflow.removeFirst())
                }
                if !freeSlotIndices.isEmpty && !active.isEmpty {
                    let polled = pollPending(freeSlotIndices.count)
                    var delayed: [QWBatchScheduledJob] = []
                    let polledWave = max(2, min(waveSlots.count, active.count + polled.count))
                    for job in polled {
                        if let err = validateWaveRequest(job.request) {
                            job.complete(.failure(err))
                        } else if !freeSlotIndices.isEmpty,
                                  isWavefrontEligible(job.request, slotCap: waveSlotCap, expectedWaveSize: polledWave) {
                            tryAdmit(job)
                        } else {
                            delayed.append(job)
                        }
                    }
                    if !delayed.isEmpty { requeueDelayed(delayed) }
                }

                for i in stride(from: active.count - 1, through: 0, by: -1) {
                    if active[i].finished || active[i].pos >= active[i].slot.capacity {
                        let done = active.remove(at: i)
                        completeWaveSlot(done, clock: clock)
                        releaseSlot(done.slot.slotIndex)
                    }
                }
                if active.isEmpty { continue }

                if active.count == 1 {
                    let stepStart = clock.now
                    let useGreedy = active[0].canUseGreedyHead
                    do {
                        _ = try withGPUTurn {
                            try forwardPass.forwardOnSlot(
                                slot: active[0].slot, tokens: [active[0].pendingToken],
                                posOffset: active[0].pos, runHeadRows: 1,
                                greedyHead: useGreedy, useLSA: false, profiler: decodeProfiler
                            )
                        }
                        let elapsedMs = elapsedSeconds(stepStart.duration(to: clock.now)) * 1000.0
                        sharedBatchModeSelector().observeBatchStep(
                            rows: active.count, isStochastic: !useGreedy, ms: elapsedMs,
                            totalKVTokens: effectiveLSAKVTokens(pos: active[0].pos)
                        )
                        active[0].pos += 1
                        consumeDecodedRow(
                            state: &active[0], row: 0, elapsedMs: elapsedMs, usedGreedyHead: useGreedy,
                            V: V, logitsPtr: logitsPtr, headTokPtr: headTokPtr
                        )
                    } catch {
                        recoverFromCommandQueueFaultIfNeeded(error)
                        active[0].failedError = error
                        active[0].finished = true
                    }
                } else {
                    let allGreedy = active.allSatisfy(\.canUseGreedyHead)
                    let stepStart = clock.now
                    do {
                        try withGPUTurn {
                            try forwardPass.forwardWavefrontStep(
                                slots: active.map(\.slot),
                                positions: active.map(\.pos),
                                tokens: active.map(\.pendingToken),
                                greedyHead: allGreedy,
                                profiler: decodeProfiler
                            )
                        }
                        let elapsedMs = elapsedSeconds(stepStart.duration(to: clock.now)) * 1000.0
                        let totalKV = active.reduce(0) { $0 + effectiveLSAKVTokens(pos: $1.pos) }
                        sharedBatchModeSelector().observeBatchStep(
                            rows: active.count, isStochastic: !allGreedy, ms: elapsedMs,
                            totalKVTokens: totalKV
                        )
                        for b in 0..<active.count {
                            active[b].pos += 1
                            consumeDecodedRow(
                                state: &active[b], row: b, elapsedMs: elapsedMs, usedGreedyHead: allGreedy,
                                V: V, logitsPtr: logitsPtr, headTokPtr: headTokPtr
                            )
                        }
                    } catch {
                        recoverFromCommandQueueFaultIfNeeded(error)
                        for b in 0..<active.count {
                            active[b].failedError = error
                            active[b].finished = true
                        }
                    }
                }

                for i in stride(from: active.count - 1, through: 0, by: -1) where active[i].finished {
                    let done = active.remove(at: i)
                    completeWaveSlot(done, clock: clock)
                    releaseSlot(done.slot.slotIndex)
                }
            }

            if !sequential.isEmpty {
                resetSharedAuxOperators()
                for job in sequential { runSequentialJob(job) }
            }
        }
    }
}
