// FNGPUBatchScheduler+Speculative.swift — Multi-slot speculative round-robin and DFlash slot isolation for HyperStream.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL
import QWHead
import QWMTP

extension QWHyperStreamRuntime {
    var activeDFlashSlot: QWDFlashSessionSlot? {
        guard let dflash,
              currentPartitionSlot >= 0,
              currentPartitionSlot < dflash.sessionSlots.count else {
            return nil
        }
        return dflash.sessionSlots[currentPartitionSlot]
    }

    var canUseDFlashOnCurrentSlot: Bool {
        activeDFlashSlot != nil
    }

    static func hyperStreamDFlashSlotCount(
        maxConcurrentSessions: Int? = nil,
        isColdStreaming: Bool,
        physicalMemoryBytes: Int? = QWAdmission.physicalMemoryBytes()
    ) -> Int {
        guard !isColdStreaming else { return 1 }
        let phys = physicalMemoryBytes ?? 0
        guard phys == 0 || phys >= (32 << 30) else { return 1 }
        let requested = maxConcurrentSessions ?? FNGPUBatchScheduler.maxSlots
        return max(1, min(FNGPUBatchScheduler.maxSlots, requested))
    }

    static func hyperStreamSupportsMultiSlotSpecRings(
        isColdStreaming: Bool,
        neededExtraBytes: Int = 0,
        maxWorkingSetBytes: Int? = nil,
        physicalMemoryBytes: Int? = QWAdmission.physicalMemoryBytes()
    ) -> Bool {
        guard !isColdStreaming else { return false }
        let phys = physicalMemoryBytes ?? 0
        guard phys == 0 || phys >= (64 << 30) else { return false }
        if neededExtraBytes > 0, let ws = maxWorkingSetBytes {
            let snap = QWLiveDeviceMemorySnapshotSource(maxWorkingSetBytes: ws).capture()
            if snap.physicalBytes >= (16 << 30), let avail = snap.reclaimableBytes {
                return avail >= neededExtraBytes + (4 << 30)
            }
        }
        return true
    }

    /// Synchronously flushes any pending DFlash context rows from shared `tapCaptureSink` into `slot`
    /// before another partition slot runs verify or overwrites the shared tap capture buffers.
    func flushPendingDFlashContextSync(_ session: inout FNGPUSessionData, slot: QWDFlashSessionSlot?) {
        guard let dflash else {
            session.dflashPendingCtxCount = 0
            session.dflashPreprojGen = 0
            return
        }
        let pending = FNGPUDFlash.consumePendingContextUpdate(&session, slot: slot, dflash: dflash)
        defer { dflash.invalidatePreprojectedContext() }
        guard let pending, let (cb, enc) = ctx.hal.beginUnretained(.concurrent) else { return }
        do {
            try dflash.encodeContextUpdate(
                enc, slot: pending.slot,
                startPosition: pending.startPosition,
                totalCount: pending.totalCount
            )
            ctx.hal.end(cb, enc)
            cb.waitUntilCompleted()
        } catch {
            ctx.hal.end(cb, enc)
            cb.waitUntilCompleted()
        }
    }

    static func copyDFlashSlotState(from src: QWDFlashSessionSlot, to dst: QWDFlashSessionSlot) {
        guard src.kSlab.offset != dst.kSlab.offset || src.kSlab.region.buffer !== dst.kSlab.region.buffer else {
            return
        }
        let kBytes = min(src.kSlab.bytes, dst.kSlab.bytes)
        let vBytes = min(src.vSlab.bytes, dst.vSlab.bytes)
        let kDst = dst.kSlab.region.pointer.advanced(by: dst.kSlab.offset)
        let kSrc = UnsafeRawPointer(src.kSlab.region.pointer.advanced(by: src.kSlab.offset))
        let vDst = dst.vSlab.region.pointer.advanced(by: dst.vSlab.offset)
        let vSrc = UnsafeRawPointer(src.vSlab.region.pointer.advanced(by: src.vSlab.offset))
        withExtendedLifetime((src, dst)) {
            kDst.copyMemory(from: kSrc, byteCount: kBytes)
            vDst.copyMemory(from: vSrc, byteCount: vBytes)
        }
        dst.validStart = src.validStart
    }
}

extension FNGPUBatchScheduler {
    private static let specRoundQuantum = 4

    func sharedBatchModeSelector() -> QWBatchExecutionModeSelector {
        if let existing = batchModeSelector { return existing }
        let numE = engine.descriptor.numExperts ?? 0
        let topK = engine.descriptor.expertsPerTok ?? 0
        let kvBpe = FNGPUDFlash.kvBytesPerElement(engine.kvMode)
        var sharedSum: Double = Double(engine.head.weight.blocks.bytes)
        var perExpSum: Double = 0
        var kvBytesPerTok: Double = 0
        for rec in engine.layerRecords {
            switch rec.weights.mixer {
            case .gdn(let g):
                let inBytes = g.qkvZ?.blocks.bytes ?? (g.qkv.blocks.bytes + g.z.blocks.bytes)
                sharedSum += Double(inBytes + g.out.blocks.bytes + g.inProjBA.blocks.bytes)
            case .attention(let a):
                sharedSum += Double(a.bank.blocks.bytes + a.oProj.blocks.bytes)
                kvBytesPerTok += Double(2 * a.kvHeads * a.headDim) * kvBpe
            }
            if let ple = rec.weights.ple {
                sharedSum += Double(ple.keyValueBank.blocks.bytes)
            }
            switch rec.weights.ffn {
            case .dense(let d):
                sharedSum += Double(d.gateUp.blocks.bytes + d.down.blocks.bytes)
            case .moe(let m):
                sharedSum += Double(m.sharedGateUp.blocks.bytes + m.sharedDown.blocks.bytes + m.gateAndSharedBF16.bytes)
                let routed = m.gateUp.blocks.bytes + m.down.blocks.bytes
                    + (m.coldGateUp?.blocks.bytes ?? 0) + (m.coldDown?.blocks.bytes ?? 0)
                perExpSum += Double(routed) / Double(max(1, m.experts))
            }
        }
        let headBytes = Double(engine.head.weight.blocks.bytes)
        let kind: QWBatchDrafterKind
        let drafterBytes: Double
        let maxDrafts: Int
        if !engine.supportsSpeculativeDecode {
            kind = .none
            drafterBytes = 0
            maxDrafts = 0
        } else if let df = engine.dflash {
            kind = .blockDiffusion
            drafterBytes = Double(df.weightBytes)
            maxDrafts = max(1, engine.dflashMaxDrafts)
        } else if engine.mtp != nil {
            kind = .nativeMTP
            let avgLayer = (sharedSum + Double(topK) * perExpSum) / Double(max(1, engine.layerRecords.count))
            drafterBytes = max(headBytes * 0.5, avgLayer)
            maxDrafts = FNGPUSessionData.defaultMTPDrafts
        } else {
            kind = .weightFree
            drafterBytes = 0
            maxDrafts = FNGPUSessionData.draftCapacity
        }
        let bw = engine.hal.caps.measuredReadBWBps
            ?? QWLSARooflineHardware.estimatedBandwidthBps(gpuCores: engine.hal.caps.gpuCores)
        let geom = QWBatchRooflineGeometry(
            sharedTrunkBytes: sharedSum,
            numExperts: numE,
            expertsPerTok: topK,
            perExpertBytes: perExpSum,
            kvBytesPerToken: kvBytesPerTok,
            drafterStepBytes: drafterBytes,
            lmHeadBytes: headBytes,
            vocabSize: engine.vocab,
            numLayers: engine.layerRecords.count,
            dramBandwidthBps: bw,
            drafterKind: kind,
            maxDrafts: maxDrafts,
            roundRobinSwitchMs: 0.35
        )
        let created = QWBatchExecutionModeSelector(geometry: geom)
        batchModeSelector = created
        return created
    }

    func effectiveKVTokens(for job: FNBatchJob) -> Int {
        let pos = max(0, job.session.history.count)
        for rec in engine.layerRecords {
            if case .attention(let a) = rec.weights.mixer, a.hasQSA, a.blockTopK > 0 {
                let qsaCap = a.blockTopK * max(1, a.compress)
                return min(pos, qsaCap)
            }
        }
        return pos
    }

    func shouldAllocateMultiSlotSpecRings() -> Bool {
        let sel = sharedBatchModeSelector()
        let greedyRR = sel.selectMode(
            slotIDs: [0, 1], packedDraftsPerSlot: [0, 0], isStochastic: false,
            supportsBatched: true, supportsPacked: false, supportsRoundRobin: true,
            allowCalibrationProbe: false, mutateHysteresis: false
        ) == .speculativeRoundRobin
        let stochRR = sel.selectMode(
            slotIDs: [0, 1], packedDraftsPerSlot: [0, 0], isStochastic: true,
            supportsBatched: true, supportsPacked: false, supportsRoundRobin: true,
            allowCalibrationProbe: false, mutateHysteresis: false
        ) == .speculativeRoundRobin
        return greedyRR || stochRR
    }

    /// Flushes DFlash tap context, syncs GDN/conv/PLE parity rings, and clears active speculative quantum ownership
    /// before any partition switch (interleaved prefill, admission, batched decode, single-slot recovery, or park).
    func flushActiveSpecRoundSlotIfNeeded() {
        guard let prev = lastSpecRoundSlot else { return }
        if let prevJob = coordinator.job(at: prev) {
            if engine.dflash != nil {
                engine.flushPendingDFlashContextSync(&prevJob.session, slot: engine.activeDFlashSlot)
            }
            if engine.mtp != nil {
                prevJob.session.mtpGPUProposalsValidOnSlot = false
            }
        }
        syncSlotFromEngine(prev)
        lastSpecRoundSlot = nil
        specRoundQuantumRemaining = 0
    }

    var supportsMultiSlotSpeculation: Bool {
        guard hasSpeculative8Rings, engine.supportsSpeculativeDecode else { return false }
        if engine.mtp != nil { return true }
        if let df = engine.dflash { return df.sessionSlots.count >= Self.maxSlots }
        return false
    }

    func shouldRunMultiSlotSpeculativeRoundRobin(activeSlots: [Int], sCap4: Int) -> Bool {
        guard supportsMultiSlotSpeculation, !activeSlots.isEmpty else { return false }
        let slotCap = min(sCap4, engine.activeCapacity)
        let anySpeculatable = activeSlots.contains { s in
            guard let job = coordinator.job(at: s), job.session.useSpec else { return false }
            if engine.dflash != nil && job.session.dflashCacheOffset != job.session.history.count {
                return false
            }
            if engine.dflash == nil && engine.mtp != nil && engine.residentKVWatermark.hasMTPBySlot[s] != true {
                return false
            }
            let remaining = job.maxNew - job.generatedTokens.count
            let canConstraint = job.session.constraint.map {
                $0.isUnconstrainedNow || (QWConstrainedSpeculationGate.isEnabled && $0.allowsSpeculation)
            } ?? true
            return remaining >= 2 && canConstraint && job.session.history.count + 8 < slotCap
        }
        guard anySpeculatable else { return false }
        let anyStochastic = activeSlots.contains { s in
            guard let job = coordinator.job(at: s) else { return false }
            let cfg = job.session.sampler.config
            return !cfg.isGreedy || cfg.repetitionPenalty != 1.0
        }
        let slotIDs = activeSlots.map { s -> Int in
            guard let job = coordinator.job(at: s) else { return s }
            return ObjectIdentifier(job).hashValue
        }
        let effKVs = activeSlots.map { s -> Int in
            guard let job = coordinator.job(at: s) else { return 0 }
            return effectiveKVTokens(for: job)
        }
        return sharedBatchModeSelector().selectMode(
            slotIDs: slotIDs,
            packedDraftsPerSlot: Array(repeating: 0, count: activeSlots.count),
            isStochastic: anyStochastic,
            supportsBatched: batchStack != nil,
            supportsPacked: false,
            supportsRoundRobin: true,
            effectiveKVTokens: effKVs,
            allowCalibrationProbe: false
        ) == .speculativeRoundRobin
    }

    /// Executes one full speculative round (plus full `pendingTokens` drain) on the active quantum slot.
    func stepMultiSlotSpeculativeRound(activeSlots: [Int], sCap4: Int) {
        guard !activeSlots.isEmpty else { return }
        let s: Int
        if let cur = lastSpecRoundSlot, activeSlots.contains(cur), specRoundQuantumRemaining > 0 {
            s = cur
        } else {
            let pickIdx = specRoundRobinCursor % activeSlots.count
            s = activeSlots[pickIdx]
            specRoundRobinCursor = (pickIdx + 1) % activeSlots.count
            specRoundQuantumRemaining = Self.specRoundQuantum
        }
        guard let job = coordinator.job(at: s) else { return }
        let switchedSlot = (lastSpecRoundSlot != s)
        if switchedSlot {
            if engine.mtp != nil && !job.session.sampler.config.isGreedy {
                job.session.mtpGPUProposalsValidOnSlot = false
            }
            activateSlot(s, totalSlots: Self.maxSlots)
            lastSpecRoundSlot = s
        }
        specRoundQuantumRemaining -= 1
        let slotCap = min(sCap4, engine.activeCapacity)
        let capLimit = max(0, slotCap - job.prompt.count)
        if (job.session.pendingTokens.isEmpty && job.session.history.count + 1 >= slotCap)
            || job.generatedTokens.count >= capLimit {
            if engine.dflash != nil {
                engine.flushPendingDFlashContextSync(&job.session, slot: engine.activeDFlashSlot)
            }
            lastSpecRoundSlot = nil
            specRoundQuantumRemaining = 0
            finishJob(slot: s, job: job)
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
                stopIDs: job.stopIDs, remainingMaxNew: remainingMaxNew
            )
            job.position += 1
            let measured = Date().timeIntervalSince(started) * 1000.0
            let reported = job.session.stepMs > 0 ? job.session.stepMs : measured
            lastBatchDecodeWallMs = measured
            let gpuMs = job.session.lastStepGPUMillis
            if gpuMs > 0 && reported > 0 { onStepTiming?(gpuMs, reported) }
            let propDelta = job.session.specProposals - prevProp
            let accDelta = job.session.specAccepted - prevAcc
            if propDelta > 0 {
                let cfg = job.session.sampler.config
                sharedBatchModeSelector().observeSingleSpecStep(
                    slotID: ObjectIdentifier(job).hashValue,
                    isStochastic: !cfg.isGreedy || cfg.repetitionPenalty != 1.0,
                    roundMs: measured, accepted: accDelta, proposed: propDelta,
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
            slotStates[s].highWaterPos = max(slotStates[s].highWaterPos, engine.highWaterPos)
            var done = emitAndCheckDone(token: nextTok, slot: s, job: job)
            // Drain all accepted speculative tokens from this round before yielding or rotating slots.
            while !done && !job.session.pendingTokens.isEmpty {
                if job.generatedTokens.count >= capLimit {
                    finishJob(slot: s, job: job)
                    done = true
                    break
                }
                let queued = try engine.encodeDecodeToken(
                    &job.session, token: job.lastToken, position: job.position,
                    stopIDs: job.stopIDs, remainingMaxNew: max(1, min(job.maxNew, capLimit) - job.generatedTokens.count)
                )
                job.position += 1
                if !job.stepTokenCounts.isEmpty, let curLast = job.session.roundTokenCounts.last {
                    job.stepTokenCounts[job.stepTokenCounts.count - 1] = curLast
                }
                job.stepMs.append(reported)
                done = emitAndCheckDone(token: queued, slot: s, job: job)
            }
            if !done && job.generatedTokens.count >= capLimit {
                finishJob(slot: s, job: job)
                done = true
            }
            if !done {
                let willSwitch = (specRoundQuantumRemaining <= 0 && activeSlots.count > 1)
                if willSwitch {
                    if engine.dflash != nil {
                        engine.flushPendingDFlashContextSync(&job.session, slot: engine.activeDFlashSlot)
                    }
                    syncSlotFromEngine(s)
                }
            } else {
                lastSpecRoundSlot = nil
                specRoundQuantumRemaining = 0
                job.session.dflashPendingCtxCount = 0
                job.session.dflashPreprojGen = 0
                engine.dflash?.invalidatePreprojectedContext()
            }
        } catch {
            lastSpecRoundSlot = nil
            specRoundQuantumRemaining = 0
            engine.dflash?.invalidatePreprojectedContext()
            finishJob(slot: s, job: job, error: error)
            recoverAfterCommandQueueFault(error)
        }
    }

    func resyncSpeculationAfterSingleSlotRecovery(fromSlot s: Int, job: FNBatchJob, usedTokens: Int) {
        engine.dflash?.invalidatePreprojectedContext()
        if let dflash = engine.dflash {
            guard job.useSpec else { return }
            if s > 0 && job.session.dflashCacheOffset == usedTokens && s < dflash.sessionSlots.count,
               let dst0 = dflash.sessionSlots.first {
                QWHyperStreamRuntime.copyDFlashSlotState(from: dflash.sessionSlots[s], to: dst0)
                job.session.dflashPendingCtxPos = 0
                job.session.dflashPendingCtxCount = 0
                job.session.dflashPreprojGen = 0
            } else if s > 0 || job.session.dflashCacheOffset != usedTokens {
                if let dSlot = dflash.sessionSlots.first {
                    let kDst = dSlot.kSlab.region.pointer.advanced(by: dSlot.kSlab.offset)
                    let vDst = dSlot.vSlab.region.pointer.advanced(by: dSlot.vSlab.offset)
                    withExtendedLifetime(dSlot) {
                        _ = memset(kDst, 0, dSlot.kSlab.bytes)
                        _ = memset(vDst, 0, dSlot.vSlab.bytes)
                    }
                    dSlot.validStart = usedTokens
                }
                job.session.dflashCacheOffset = usedTokens
                job.session.dflashPendingCtxPos = 0
                job.session.dflashPendingCtxCount = 0
                job.session.dflashPreprojGen = 0
                job.session.tokenRecycler.reset()
                job.session.suffixCopyIndex.reset()
                if !job.session.history.isEmpty {
                    job.session.tokenRecycler.ingestSequence(job.session.history)
                    job.session.suffixCopyIndex.ingestCommitted(job.session.history)
                }
            }
            job.session.useSpec = true
        } else if engine.mtp == nil {
            if job.useSpec {
                job.session.tokenRecycler.reset()
                job.session.suffixCopyIndex.reset()
                if !job.session.history.isEmpty {
                    job.session.tokenRecycler.ingestSequence(job.session.history)
                    job.session.suffixCopyIndex.ingestCommitted(job.session.history)
                }
                job.session.useSpec = true
            }
        } else if engine.residentKVWatermark.hasMTPBySlot[0] == true {
            job.session.useSpec = job.useSpec
        }
    }
}
