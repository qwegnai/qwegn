// FNGPUBatchScheduler+Drive.swift — Multi-slot decode scheduler loop for QWHyperStreamRuntime.

import Foundation
import QWAlloc
import QWCore
import QWHAL
import QWHead

extension FNGPUBatchScheduler {
    func driveLoop(
        pollExternalPending: ((_ freeSlots: Int) -> [QWBatchScheduledJob])? = nil,
        requeueExternalDelayed: (([QWBatchScheduledJob]) -> Void)? = nil
    ) {
        while true {
            if pollExternalPending == nil && coordinator.activeSlotIndices().isEmpty {
                QWBatchAdmissionCounter.coalescePreparingBurst(maxSlots: Self.maxSlots) {
                    coordinator.queuedCount
                }
            }

            let sCap4 = slotCapacity(totalSlots: Self.maxSlots)
            if let pollExternalPending, !externalPollBlocked {
                let activeNow = coordinator.activeSlotIndices()
                let slot0Unbatched = activeNow.count == 1
                    && activeNow[0] == 0
                    && coordinator.job(at: 0)?.inBatchMode == false
                let slot0Promotable = slot0Unbatched
                    && coordinator.job(at: 0).map { canPromoteSlot0($0, sCap4: sCap4) } == true
                let freeSlots = Self.maxSlots - activeNow.count
                if !activeNow.isEmpty && (!slot0Unbatched || slot0Promotable) && freeSlots > 0 && !coordinator.hasPending {
                    let polled = pollExternalPending(freeSlots)
                    if !polled.isEmpty {
                        let converted = convertScheduledJobs(polled)
                        if !converted.isEmpty {
                            coordinator.withPendingAndSlots { pending, _ in
                                pending.append(contentsOf: converted)
                            }
                        }
                    }
                }
            }

            let newlyAdmitted = admitWaitingJobs(sCap4: sCap4)

            if let requeueExternalDelayed, coordinator.hasPending {
                let delayed = coordinator.withPendingAndSlots { pending, _ -> [QWBatchScheduledJob] in
                    var out: [QWBatchScheduledJob] = []
                    pending.removeAll { job in
                        guard let scheduled = job.scheduledJob else { return false }
                        out.append(scheduled)
                        return true
                    }
                    return out
                }
                if !delayed.isEmpty {
                    externalPollBlocked = true
                    requeueExternalDelayed(delayed)
                }
            }

            if !newlyAdmitted.isEmpty {
                let allActiveSlots = coordinator.activeSlotIndices()
                let useMultiSlot = allActiveSlots.count > 1
                    || allActiveSlots.contains(where: { $0 > 0 })
                    || (coordinator.job(at: allActiveSlots[0])?.inBatchMode == true)
                if useMultiSlot {
                    flushActiveSpecRoundSlotIfNeeded()
                    flushSingleSlot0IfNeeded()
                    do {
                        try ensureBatchResources()
                    } catch {
                        for s in newlyAdmitted {
                            if let j = coordinator.job(at: s) { finishJob(slot: s, job: j, error: error) }
                        }
                        continue
                    }
                    if let job0 = coordinator.job(at: 0), job0.session.deferredPrefixSave != nil {
                        engine.finalizeDeferredPrefixSave(&job0.session)
                    }
                    let promotedSlot0 = !newlyAdmitted.contains(0)
                        && coordinator.job(at: 0)?.inBatchMode == false
                    for s in allActiveSlots { coordinator.job(at: s)?.inBatchMode = true }
                    if promotedSlot0, let job0 = coordinator.job(at: 0) {
                        if supportsMultiSlotSpeculation {
                            engine.flushPendingDFlashContextSync(&job0.session, slot: engine.dflash?.sessionSlots.first)
                            job0.session.useSpec = job0.useSpec
                        } else {
                            job0.session.useSpec = false
                            job0.session.dflashPendingCtxPos = 0
                            job0.session.dflashPendingCtxCount = 0
                            job0.session.dflashPreprojGen = 0
                            engine.dflash?.invalidatePreprojectedContext()
                            if engine.mtp != nil {
                                engine.residentKVWatermark.hasMTPBySlot[0] = false
                            }
                        }
                        job0.session.headToken = -1
                        promoteSlot0ToBatchPartitions(usedTokens: job0.session.history.count)
                    }
                }

                let hadDecodingPeer = allActiveSlots.contains { slotIdx in
                    guard !newlyAdmitted.contains(slotIdx), let existing = coordinator.job(at: slotIdx) else {
                        return false
                    }
                    return !existing.isPrefilling
                }
                for s in newlyAdmitted {
                    guard let job = coordinator.job(at: s) else { continue }
                    let hasDecodeNow = hadDecodingPeer || coordinator.activeSlotIndices().contains { idx in
                        idx != s && coordinator.job(at: idx)?.isPrefilling == false && !newlyAdmitted.contains(idx)
                    }
                    do {
                        if hasDecodeNow && job.inBatchMode && QWInterleavedPrefillGate.isEnabled {
                            try beginInterleavedPrefillJob(slot: s, job: job, sCap4: sCap4)
                        } else {
                            try prefillAdmittedJob(slot: s, job: job, sCap4: sCap4)
                        }
                    } catch {
                        finishJob(slot: s, job: job, error: error)
                        recoverAfterCommandQueueFault(error)
                    }
                }
                if coordinator.hasPending && coordinator.hasFreeSlot {
                    continue
                }
            }

            let activeSlots = coordinator.activeSlotIndices()
            if activeSlots.isEmpty {
                let parked = coordinator.tryParkDriverIfIdle {
                    flushActiveSpecRoundSlotIfNeeded()
                    flushSingleSlot0IfNeeded()
                    cleanupExtraSlotsBeforeSingleMode()
                    activateSlot(0, totalSlots: 1)
                }
                if parked { return }
                continue
            }

            // Recover lone surviving job to full-capacity single-stream Slot 0 once other batch slots drain.
            if activeSlots.count == 1,
               let loneSlot = activeSlots.first,
               let loneJob = coordinator.job(at: loneSlot),
               loneJob.inBatchMode, !loneJob.isPrefilling,
               !hasLegacyWardClusters,
               !coordinator.hasPending && QWBatchAdmissionCounter.preparingCount == 0 {
                let remaining = loneJob.maxNew - loneJob.generatedTokens.count
                let shouldRecover = (loneSlot == 0)
                    || (remaining >= 16)
                    || !QWBatchPartitionSelection.fitsSlotCapacity(
                        usedTokens: loneJob.session.history.count,
                        remainingTokens: remaining,
                        slotCapacity: sCap4
                    )
                if shouldRecover {
                    decodeStepsRemainingBeforePrefill = 0
                    recoverSingleJobToSlot0(fromSlot: loneSlot, job: loneJob)
                }
            }

            // Single-stream fast path on Slot 0 (full capacity + speculative decoding).
            if activeSlots.count == 1,
               let job = coordinator.job(at: 0), !job.inBatchMode, !job.isPrefilling {
                stepSingleStreamJob(job)
                continue
            }

            let currentSlots = coordinator.activeSlotIndices()
            let decodingSlots = currentSlots.filter { coordinator.job(at: $0)?.isPrefilling == false }
            let pfSlotBeforeDecode = currentSlots.first(where: { coordinator.job(at: $0)?.isPrefilling == true })
            if !decodingSlots.isEmpty {
                if let pfSlot = pfSlotBeforeDecode,
                   let pfJob = coordinator.job(at: pfSlot),
                   decodeStepsRemainingBeforePrefill <= 0 {
                    let effCursor = max(pfJob.prefillCursor, pfJob.session.prefillPos)
                    decodeStepsRemainingBeforePrefill = QWInterleavedPrefillGate.decodeStepsBeforePrefillSlice(
                        lastPrefillSliceMs: pfJob.lastPrefillSliceMs,
                        lastDecodeStepMs: lastBatchDecodeWallMs,
                        prefillCursor: effCursor
                    )
                }
                if shouldRunMultiSlotSpeculativeRoundRobin(activeSlots: decodingSlots, sCap4: sCap4) {
                    stepMultiSlotSpeculativeRound(activeSlots: decodingSlots, sCap4: sCap4)
                } else {
                    stepMultiSlotBatch(activeSlots: decodingSlots, sCap4: sCap4)
                }
                if pfSlotBeforeDecode != nil {
                    decodeStepsRemainingBeforePrefill -= 1
                    let stillHasDecode = coordinator.activeSlotIndices().contains {
                        coordinator.job(at: $0)?.isPrefilling == false
                    }
                    if stillHasDecode && decodeStepsRemainingBeforePrefill > 0 {
                        continue
                    }
                }
            }
            decodeStepsRemainingBeforePrefill = 0
            if let pfSlot = coordinator.activeSlotIndices().first(where: { coordinator.job(at: $0)?.isPrefilling == true }),
               let pfJob = coordinator.job(at: pfSlot) {
                let hasDecodingNow = coordinator.activeSlotIndices().contains {
                    coordinator.job(at: $0)?.isPrefilling == false
                }
                do {
                    try stepInterleavedPrefillSlice(slot: pfSlot, job: pfJob, hasDecodingPeers: hasDecodingNow)
                } catch {
                    finishJob(slot: pfSlot, job: pfJob, error: error)
                    recoverAfterCommandQueueFault(error)
                }
            }
        }
    }

    private var hasLegacyWardClusters: Bool {
        guard engine.lsaClusterRegion != nil else { return false }
        let effectiveBlock = (!engine.lsaConfig.hasExplicitClusterBlockOverride
            && engine.lsaConfig.clusterBlock == QWLSAConfig.defaultClusterBlock)
            ? QWLSAConfig.emeansClusterBlock
            : engine.lsaConfig.alignedClusterBlock
        return effectiveBlock < QWLSAConfig.emeansClusterBlock
    }

    private func canPromoteSlot0(_ job0: FNBatchJob, sCap4: Int) -> Bool {
        guard !hasLegacyWardClusters,
              !job0.inBatchMode,
              !job0.isPrefilling,
              job0.session.pendingTokens.isEmpty else { return false }
        return QWBatchPartitionSelection.fitsSlotCapacity(
            usedTokens: job0.session.history.count,
            remainingTokens: job0.maxNew - job0.generatedTokens.count,
            slotCapacity: sCap4
        )
    }

    private func admitWaitingJobs(sCap4: Int) -> [Int] {
        coordinator.withPendingAndSlots { pendingQueue, activeJobs in
            guard !pendingQueue.isEmpty else { return [] }
            let slot0Fits: Bool
            let slot0Promotable: Bool
            if let j0 = activeJobs[0] {
                slot0Fits = QWBatchPartitionSelection.fitsSlotCapacity(
                    usedTokens: j0.session.history.count,
                    remainingTokens: j0.maxNew - j0.generatedTokens.count,
                    slotCapacity: sCap4
                )
                slot0Promotable = canPromoteSlot0(j0, sCap4: sCap4)
            } else {
                slot0Fits = true
                slot0Promotable = false
            }
            let demands = pendingQueue.map {
                QWBatchPartitionSelection.SlotAdmissionDemand(promptCount: $0.prompt.count, maxNew: $0.maxNew)
            }
            let plan = QWBatchPartitionSelection.planAdmissions(
                maxSlots: Self.maxSlots,
                slotCapacity: sCap4,
                slot0ActiveInBatchMode: activeJobs[0]?.inBatchMode == true,
                slot0FitsInBatch: slot0Fits,
                canPromoteSlot0ToBatch: slot0Promotable,
                occupiedSlots: activeJobs.map { $0 != nil },
                pendingDemands: demands
            )
            var newlyAdmitted: [Int] = []
            for item in plan {
                let job = pendingQueue.removeFirst()
                job.inBatchMode = item.inBatchMode
                activeJobs[item.slot] = job
                newlyAdmitted.append(item.slot)
            }
            return newlyAdmitted
        }
    }

    private func stepSingleStreamJob(_ job: FNBatchJob) {
        if currentActiveSlot != 0 || currentTotalSlots != 1 {
            activateSlot(0, totalSlots: 1)
        }
        let activeCap = engine.activeCapacity
        let capLimit = max(0, activeCap - job.prompt.count)
        if (job.session.pendingTokens.isEmpty && job.session.history.count + 1 >= activeCap)
            || job.generatedTokens.count >= capLimit {
            finishJob(slot: 0, job: job)
            return
        }
        do {
            let prevRounds = job.session.roundTokenCounts.count
            let prevLast = job.session.roundTokenCounts.last ?? 0
            let prevProp = job.session.specProposals
            let prevAcc = job.session.specAccepted
            let remainingMaxNew = max(1, min(job.maxNew, capLimit) - job.generatedTokens.count)
            let started = Date()
            let nextTok = try engine.encodeDecodeToken(
                &job.session, token: job.lastToken, position: job.position,
                stopIDs: job.stopIDs, remainingMaxNew: remainingMaxNew)
            job.position += 1
            let measured = Date().timeIntervalSince(started) * 1000.0
            let reported = job.session.stepMs > 0 ? job.session.stepMs : measured
            let gpuMs = job.session.lastStepGPUMillis
            if gpuMs > 0 && reported > 0 {
                onStepTiming?(gpuMs, reported)
            }
            let propDelta = job.session.specProposals - prevProp
            if propDelta > 0 {
                let cfg = job.session.sampler.config
                sharedBatchModeSelector().observeSingleSpecStep(
                    slotID: ObjectIdentifier(job).hashValue,
                    isStochastic: !cfg.isGreedy || cfg.repetitionPenalty != 1.0,
                    roundMs: measured, accepted: job.session.specAccepted - prevAcc, proposed: propDelta,
                    kvTokens: effectiveKVTokens(for: job)
                )
            }
            job.stepMs.append(reported)
            let curRounds = job.session.roundTokenCounts.count
            if curRounds > prevRounds {
                job.stepTokenCounts.append(contentsOf: job.session.roundTokenCounts[prevRounds...])
            } else if curRounds > 0, let curLast = job.session.roundTokenCounts.last, curLast != prevLast {
                if !job.stepTokenCounts.isEmpty {
                    job.stepTokenCounts[job.stepTokenCounts.count - 1] = curLast
                } else {
                    job.stepTokenCounts.append(curLast)
                }
            } else if job.session.roundTokenCounts.isEmpty {
                job.stepTokenCounts.append(1)
            }
            singleSlot0Dirty = true
            slotStates[0].highWaterPos = max(slotStates[0].highWaterPos, engine.highWaterPos)
            let done = emitAndCheckDone(token: nextTok, slot: 0, job: job)
            if !done && job.generatedTokens.count >= capLimit {
                finishJob(slot: 0, job: job)
            }
        } catch {
            finishJob(slot: 0, job: job, error: error)
            recoverAfterCommandQueueFault(error)
        }
    }

    private func stepMultiSlotBatch(activeSlots: [Int], sCap4: Int) {
        flushActiveSpecRoundSlotIfNeeded()
        flushSingleSlot0IfNeeded()
        currentActiveSlot = -1
        currentTotalSlots = Self.maxSlots
        var validSlots: [Int] = []
        var histories: [[Int64]] = []
        let slotCap = min(sCap4, engine.activeCapacity)
        for s in activeSlots {
            guard let job = coordinator.job(at: s) else { continue }
            if job.session.history.count + 1 >= slotCap
                || job.generatedTokens.count >= max(0, slotCap - job.prompt.count) {
                finishJob(slot: s, job: job)
                continue
            }
            let prevCount = job.session.history.count
            let tok = job.lastToken
            job.session.history.append(Int64(tok))
            if engine.residentKVHistoryBySlot[s]?.count == prevCount {
                engine.residentKVHistoryBySlot[s]?.append(Int64(tok))
            }
            // Non-speculative batched forward advances trunk KV without updating MTP/DFlash KV;
            // keep touched slots out of multi-slot neural speculation until single-slot recovery resyncs.
            job.session.useSpec = false
            job.session.headToken = -1
            job.session.mtpGPUProposalsValidOnSlot = false
            job.session.dflashPendingCtxPos = 0
            job.session.dflashPendingCtxCount = 0
            job.session.dflashPreprojGen = 0
            if engine.mtp != nil {
                engine.residentKVWatermark.hasMTPBySlot[s] = false
            }
            slotStates[s].highWaterPos = max(slotStates[s].highWaterPos, job.session.history.count)
            validSlots.append(s)
            histories.append(job.session.history)
        }
        if engine.dflash != nil { engine.dflash?.invalidatePreprojectedContext() }
        guard !validSlots.isEmpty, let bStack = batchStack else { return }

        let allGreedy = validSlots.allSatisfy { s in
            guard let job = coordinator.job(at: s) else { return true }
            let cfg = job.session.sampler.config
            return cfg.isGreedy && cfg.repetitionPenalty == 1.0
                && job.session.constraint == nil && !job.session.collectLogprobs
        }
        let rawArgmaxes: [Int]
        let wallMs: Double
        do {
            let started = Date()
            rawArgmaxes = try bStack.forwardBatch(
                histories: histories,
                activeSlots: validSlots,
                totalSlots: Self.maxSlots,
                slotStates: &slotStates,
                embedTable: engine.embedTable,
                head: engine.head,
                skipLogits: allGreedy
            )
            wallMs = Date().timeIntervalSince(started) * 1000.0
            lastBatchDecodeWallMs = wallMs
            let totalKV = validSlots.reduce(0) { acc, s in
                guard let job = coordinator.job(at: s) else { return acc }
                return acc + effectiveKVTokens(for: job)
            }
            sharedBatchModeSelector().observeBatchStep(
                rows: validSlots.count, isStochastic: !allGreedy, ms: wallMs, totalKVTokens: totalKV
            )
            let gpuMs = bStack.lastGPUMillis
            if gpuMs > 0 && wallMs > 0 {
                onStepTiming?(gpuMs, wallMs)
            }
        } catch {
            for s in validSlots {
                if let job = coordinator.job(at: s) { finishJob(slot: s, job: job, error: error) }
            }
            recoverAfterCommandQueueFault(error)
            return
        }

        for (b, s) in validSlots.enumerated() {
            guard let job = coordinator.job(at: s) else { continue }
            do {
                let nextTok = try engine.sampleFromHead(
                    argmaxToken: rawArgmaxes[b],
                    seenTokens: job.session.seenTokens,
                    seenTokenList: job.session.seenTokenList,
                    sampler: job.session.sampler,
                    row: b,
                    constraint: job.session.constraint
                )
                if job.session.sampler.config.repetitionPenalty != 1.0 {
                    job.session.recordSeenToken(nextTok, vocab: engine.vocab)
                }
                if job.session.collectLogprobs {
                    engine.recordTokenLogprob(&job.session, token: nextTok, row: b)
                }
                job.position += 1
                job.stepMs.append(wallMs)
                job.stepTokenCounts.append(1)
                let done = emitAndCheckDone(token: nextTok, slot: s, job: job)
                if !done && (job.session.history.count + 1 >= slotCap
                             || job.generatedTokens.count >= max(0, slotCap - job.prompt.count)) {
                    finishJob(slot: s, job: job)
                }
            } catch {
                finishJob(slot: s, job: job, error: error)
                recoverAfterCommandQueueFault(error)
            }
        }
    }

    /// Validates prompt fit, prefills an admitted job on its slot, and clamps output to remaining capacity.
    private func prefillAdmittedJob(slot s: Int, job: FNBatchJob, sCap4: Int) throws {
        if job.inBatchMode {
            activateSlot(s, totalSlots: Self.maxSlots)
            job.session.useSpec = (supportsMultiSlotSpeculation || s == 0) ? job.useSpec : false
        } else {
            cleanupExtraSlotsBeforeSingleMode()
            activateSlot(0, totalSlots: 1)
        }
        let activeCap = job.inBatchMode ? min(sCap4, engine.activeCapacity) : engine.activeCapacity
        guard job.prompt.count < activeCap else {
            throw FNGPUError.contextDoesNotFit(requested: job.prompt.count + 1,
                                                maxFitting: max(0, activeCap - 1))
        }
        let effectiveMaxNew = QWBatchPartitionSelection.clampedMaxNew(
            requested: job.maxNew, promptCount: job.prompt.count, activeCapacity: activeCap
        )
        if !engine.hasPrefixCacheTier {
            try engine.preparePrefill(forTokenCount: job.prompt.count)
        }
        engine.beginSession(&job.session, maxNew: effectiveMaxNew)
        let prefillStart = Date()
        var chunkStart = 0
        var firstTok = 0
        let chunkRows = engine.dynamicPrefillChunkRows(forTotalTokens: job.prompt.count)
        while chunkStart < job.prompt.count {
            let end = min(chunkStart + chunkRows, job.prompt.count)
            let isFirst = chunkStart == 0
            firstTok = try engine.encodePrefillChunk(&job.session, chunk: chunkStart..<end,
                                                     runsHead: end == job.prompt.count)
            if isFirst {
                onCacheEvaluated?(job.session)
            }
            chunkStart = end
        }
        job.prefillSeconds = Date().timeIntervalSince(prefillStart)
        if job.inBatchMode && !supportsMultiSlotSpeculation { job.session.useSpec = false }
        let syncSlot = job.inBatchMode ? s : 0
        if job.inBatchMode && supportsMultiSlotSpeculation {
            engine.flushPendingDFlashContextSync(&job.session, slot: engine.activeDFlashSlot)
        }
        syncSlotFromEngine(syncSlot)
        slotStates[syncSlot].highWaterPos = engine.highWaterPos
        job.position = job.prompt.count
        if effectiveMaxNew <= 0 {
            engine.flushPendingPrefixCache(&job.session)
            job.decodeStart = Date()
            finishJob(slot: syncSlot, job: job)
        } else {
            let done = emitAndCheckDone(token: firstTok, slot: syncSlot, job: job)
            let canDeferKV = !done && job.generatedTokens.count < effectiveMaxNew
                && syncSlot == 0 && !job.inBatchMode && !job.everInBatchMode
            engine.flushPendingPrefixCache(&job.session, deferKVCopy: canDeferKV)
            job.decodeStart = Date()
            if !done && job.generatedTokens.count >= effectiveMaxNew {
                finishJob(slot: syncSlot, job: job)
            }
        }
    }

    private func beginInterleavedPrefillJob(slot s: Int, job: FNBatchJob, sCap4: Int) throws {
        activateSlot(s, totalSlots: Self.maxSlots)
        job.session.useSpec = supportsMultiSlotSpeculation ? job.useSpec : false
        let activeCap = min(sCap4, engine.activeCapacity)
        guard job.prompt.count < activeCap else {
            throw FNGPUError.contextDoesNotFit(requested: job.prompt.count + 1,
                                                maxFitting: max(0, activeCap - 1))
        }
        let effectiveMaxNew = QWBatchPartitionSelection.clampedMaxNew(
            requested: job.maxNew, promptCount: job.prompt.count, activeCapacity: activeCap
        )
        if !engine.hasPrefixCacheTier {
            try engine.preparePrefill(forTokenCount: job.prompt.count)
        }
        engine.beginSession(&job.session, maxNew: effectiveMaxNew)
        syncSlotFromEngine(s)
        job.effectiveMaxNew = effectiveMaxNew
        job.prefillCursor = 0
        job.prefillWallAcc = 0
        job.prefillSliceEMAmsPerTok = nil
        job.lastPrefillSliceMs = nil
        job.isPrefilling = true
    }

    private func stepInterleavedPrefillSlice(slot s: Int, job: FNBatchJob, hasDecodingPeers: Bool) throws {
        flushActiveSpecRoundSlotIfNeeded()
        activateSlot(s, totalSlots: Self.maxSlots)
        job.session.plePrecomputed = false
        let fullChunk = engine.dynamicPrefillChunkRows(forTotalTokens: job.prompt.count)
        let effectiveCursor = max(job.prefillCursor, job.session.prefillPos)
        let stepRows = (hasDecodingPeers && QWInterleavedPrefillGate.isEnabled)
            ? QWInterleavedPrefillGate.adaptiveSliceTokens(
                prefillCursor: effectiveCursor,
                measuredMsPerToken: job.prefillSliceEMAmsPerTok,
                maxChunkRows: fullChunk
            )
            : fullChunk
        let start = effectiveCursor
        let end = min(start + max(1, stepRows), job.prompt.count)
        let isFirst = (job.prefillCursor == 0 && !job.session.restoreDone)
        let isLast = (end == job.prompt.count)
        let posBefore = job.session.prefillPos
        let t0 = Date()
        let firstTok = try engine.encodePrefillChunk(
            &job.session, chunk: start..<end, runsHead: isLast, strictSliceLimit: hasDecodingPeers && !isLast
        )
        let sliceSec = Date().timeIntervalSince(t0)
        job.prefillWallAcc += sliceSec
        if isFirst {
            onCacheEvaluated?(job.session)
        }
        let prefillBase = isFirst ? max(posBefore, job.session.prefillProgressBasePos) : posBefore
        let computedRows = job.session.prefillPos - prefillBase
        if computedRows > 0 && !(isFirst && job.session.prefixCacheHit) {
            let sliceMs = sliceSec * 1000.0
            job.lastPrefillSliceMs = sliceMs
            if computedRows >= 32 {
                let inst = sliceMs / Double(computedRows)
                job.prefillSliceEMAmsPerTok = job.prefillSliceEMAmsPerTok.map { 0.7 * $0 + 0.3 * inst } ?? inst
            }
        }
        let syncSlot = s
        if supportsMultiSlotSpeculation {
            engine.flushPendingDFlashContextSync(&job.session, slot: engine.activeDFlashSlot)
        }
        syncSlotFromEngine(syncSlot)
        slotStates[syncSlot].highWaterPos = engine.highWaterPos
        job.prefillCursor = isLast ? end : max(end, min(max(0, job.prompt.count - 1), job.session.prefillPos))
        guard isLast else { return }

        job.isPrefilling = false
        job.prefillSeconds = job.prefillWallAcc
        job.position = job.prompt.count
        if job.effectiveMaxNew <= 0 {
            engine.flushPendingPrefixCache(&job.session)
            job.decodeStart = Date()
            finishJob(slot: s, job: job)
        } else {
            let done = emitAndCheckDone(token: firstTok, slot: s, job: job)
            engine.flushPendingPrefixCache(&job.session)
            job.decodeStart = Date()
            if !done && job.generatedTokens.count >= job.effectiveMaxNew {
                finishJob(slot: s, job: job)
            }
        }
    }

    func recoverAfterCommandQueueFault(_ error: any Error) {
        guard QWHal.isCommandQueuePoisonError(error) else { return }
        lastSpecRoundSlot = nil
        specRoundQuantumRemaining = 0
        for s in coordinator.activeSlotIndices() {
            if let activeJob = coordinator.job(at: s) {
                finishJob(slot: s, job: activeJob, error: error)
            }
        }
        cleanupExtraSlotsBeforeSingleMode()
        if !slotStates.isEmpty {
            slotStates[0].highWaterPos = 0
        }
        engine.recoverFromCommandQueueFault(error)
    }
}
