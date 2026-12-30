// DriverBatchDecode+PackedScratch.swift — Scratch lifecycle for B=2..8 packed speculative verify.
import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWHAL
import QWHead
import QWKV
import QWMTP

final class QWPackedSpecBatchScratch {
    let maxRows: Int
    let hasFullLogits: Bool
    let verifyWindow: QWVerifyWindow
    let batchedMLP: QWMTPBatchedMLP
    let batchedTrunk: QWMTPBatchedTrunk
    let partials: QWMRegion?
    let draftJournalBuffer: (any MTLBuffer)?
    var checkpoints: [QWGDNReplayCheckpoint]
    private weak var residentHal: QWHal?
    private var windowBuffer: (any MTLBuffer)?
    private var mlpBuffer: (any MTLBuffer)?
    private var trunkBuffer: (any MTLBuffer)?
    private var partialsBuffer: (any MTLBuffer)?
    private var journalOwnedBuffer: (any MTLBuffer)?
    private var checkpointBuffers: [(any MTLBuffer)?]

    init(
        maxRows: Int, hasFullLogits: Bool, verifyWindow: QWVerifyWindow, batchedMLP: QWMTPBatchedMLP,
        batchedTrunk: QWMTPBatchedTrunk, partials: QWMRegion?,
        draftJournalBuffer: (any MTLBuffer)?,
        checkpoints: [QWGDNReplayCheckpoint], checkpointBuffers: [(any MTLBuffer)?],
        residentHal: QWHal?,
        windowBuffer: (any MTLBuffer)?, mlpBuffer: (any MTLBuffer)?,
        trunkBuffer: (any MTLBuffer)?, partialsBuffer: (any MTLBuffer)?,
        journalOwnedBuffer: (any MTLBuffer)?
    ) {
        self.maxRows = maxRows
        self.hasFullLogits = hasFullLogits
        self.verifyWindow = verifyWindow
        self.batchedMLP = batchedMLP
        self.batchedTrunk = batchedTrunk
        self.partials = partials
        self.draftJournalBuffer = draftJournalBuffer
        self.checkpoints = checkpoints
        self.checkpointBuffers = checkpointBuffers
        self.residentHal = residentHal
        self.windowBuffer = windowBuffer
        self.mlpBuffer = mlpBuffer
        self.trunkBuffer = trunkBuffer
        self.partialsBuffer = partialsBuffer
        self.journalOwnedBuffer = journalOwnedBuffer
    }

    deinit {
        evictAllResident()
    }

    func evictAllResident() {
        var toEvict: [any MTLBuffer] = []
        if let b = windowBuffer { toEvict.append(b); windowBuffer = nil }
        if let b = mlpBuffer { toEvict.append(b); mlpBuffer = nil }
        if let b = trunkBuffer { toEvict.append(b); trunkBuffer = nil }
        if let b = partialsBuffer { toEvict.append(b); partialsBuffer = nil }
        if let b = journalOwnedBuffer { toEvict.append(b); journalOwnedBuffer = nil }
        for i in checkpointBuffers.indices {
            if let b = checkpointBuffers[i] {
                toEvict.append(b)
                checkpointBuffers[i] = nil
            }
        }
        if !toEvict.isEmpty { residentHal?.evictResident(toEvict) }
    }

    func transferReusableComponents() -> (
        mlpBuffer: (any MTLBuffer)?,
        trunkBuffer: (any MTLBuffer)?,
        partialsBuffer: (any MTLBuffer)?,
        journalBuffer: (any MTLBuffer)?,
        checkpoints: [QWGDNReplayCheckpoint],
        checkpointBuffers: [(any MTLBuffer)?]
    ) {
        let out = (
            mlpBuffer, trunkBuffer, partialsBuffer, journalOwnedBuffer,
            checkpoints, checkpointBuffers
        )
        mlpBuffer = nil
        trunkBuffer = nil
        partialsBuffer = nil
        journalOwnedBuffer = nil
        checkpoints = []
        checkpointBuffers = []
        return out
    }

    static func slotCheckpointRows(slotIndex: Int, rowBudget: Int, maxDrafts: Int) -> Int {
        let divisor = max(2, slotIndex + 1)
        let floorRows = (slotIndex < 6 && rowBudget >= 16) ? 3 : 2
        return max(floorRows, min(8, min(maxDrafts + 1, rowBudget / divisor)))
    }

    func additionalCheckpointBytes(
        count: Int, rowBudget: Int, maxDrafts: Int, geometry: QWModelGeometry, gdnLayers: Int
    ) -> Int {
        var total = 0
        for i in 0..<count {
            let needRows = Self.slotCheckpointRows(slotIndex: i, rowBudget: rowBudget, maxDrafts: maxDrafts)
            if i < checkpoints.count && checkpoints[i].rows >= needRows { continue }
            total += QWGDNReplayCheckpoint.allocationBytes(
                geometry: geometry, layers: gdnLayers, rows: needRows
            ) + 4096
        }
        return total
    }

    struct StagedCheckpoint {
        let index: Int
        let checkpoint: QWGDNReplayCheckpoint
        let buffer: any MTLBuffer
        let replacedBuffer: (any MTLBuffer)?
    }

    func stageAdditionalCheckpoints(
        count: Int, rowBudget: Int, maxDrafts: Int,
        geometry: QWModelGeometry, hal: QWHal, gdnLayers: Int
    ) throws -> [StagedCheckpoint] {
        var staged: [StagedCheckpoint] = []
        for i in 0..<count {
            let needRows = Self.slotCheckpointRows(slotIndex: i, rowBudget: rowBudget, maxDrafts: maxDrafts)
            if i < checkpoints.count && checkpoints[i].rows >= needRows { continue }
            let bytes = QWGDNReplayCheckpoint.allocationBytes(
                geometry: geometry, layers: gdnLayers, rows: needRows
            ) + 4096
            guard let buf = hal.device.makeBuffer(length: bytes, options: .storageModeShared) else {
                throw QWEngineDriverError.state("failed to allocate packed batch GDN replay checkpoint")
            }
            let alloc = QWSubAllocator(region: QWMRegion(buffer: buf, base: 0, length: bytes))
            let ckpt = try QWGDNReplayCheckpoint(
                geometry: geometry, allocator: alloc, layers: gdnLayers, rows: needRows
            )
            let old = i < checkpointBuffers.count ? checkpointBuffers[i] : nil
            staged.append(StagedCheckpoint(index: i, checkpoint: ckpt, buffer: buf, replacedBuffer: old))
        }
        return staged
    }

    func commitStagedCheckpoints(_ staged: [StagedCheckpoint], hal: QWHal) {
        guard !staged.isEmpty else { return }
        let newlyResident = staged.map(\.buffer)
        hal.makeResident(newlyResident)
        var evicted: [any MTLBuffer] = []
        for item in staged {
            if item.index < checkpoints.count {
                if let old = item.replacedBuffer { evicted.append(old) }
                checkpoints[item.index] = item.checkpoint
                checkpointBuffers[item.index] = item.buffer
            } else {
                checkpoints.append(item.checkpoint)
                checkpointBuffers.append(item.buffer)
            }
        }
        if !evicted.isEmpty { hal.evictResident(evicted) }
    }

    func ensureCheckpointsLocked(
        count: Int, rowBudget: Int, maxDrafts: Int,
        geometry: QWModelGeometry, hal: QWHal, gdnLayers: Int
    ) throws {
        let staged = try stageAdditionalCheckpoints(
            count: count, rowBudget: rowBudget, maxDrafts: maxDrafts,
            geometry: geometry, hal: hal, gdnLayers: gdnLayers
        )
        commitStagedCheckpoints(staged, hal: hal)
    }
}

extension QWEngineDriver {
    private struct PackedScratchSizing {
        let needWin: Bool
        let needMLP: Bool
        let needTrunk: Bool
        let needPartials: Bool
        let useGreedyOnlyWindow: Bool
        let wBytes: Int
        let mBytes: Int
        let tBytes: Int
        let partNeed: Int
        let totalNewBytes: Int
    }

    var supportsBatchGreedyMultiMax: Bool {
        guard multimaxParams != nil else { return true }
        let softcap = geometry.finalLogitSoftcapping ?? 0.0
        return geometry.logitOutputMultiplier == 1.0
            && QWHead.supportsStage1MultiMaxArgmax(headStorage, softcap: softcap)
    }

    func isPackedScratchInUMACooldown(needsFullLogits: Bool) -> Bool {
        slotLock.withLock {
            let until = needsFullLogits
                ? standardState?.packedScratchFullLogitsRefusedUntil
                : standardState?.packedScratchGreedyRefusedUntil
            guard let until else { return false }
            return ContinuousClock.now < until
        }
    }

    private func setPackedScratchUMACooldownLocked(needsFullLogits: Bool, refused: Bool) {
        let deadline: ContinuousClock.Instant? = refused ? ContinuousClock.now.advanced(by: .seconds(15)) : nil
        if needsFullLogits {
            standardState?.packedScratchFullLogitsRefusedUntil = deadline
        } else {
            standardState?.packedScratchGreedyRefusedUntil = deadline
        }
    }

    func hasPackedScratchUMAHeadroom(neededBytes: Int) -> Bool {
        guard neededBytes > 0 else { return true }
        let snap = QWLiveDeviceMemorySnapshotSource(maxWorkingSetBytes: hal.caps.maxWorkingSetBytes).capture()
        guard snap.physicalBytes >= (16 << 30), let avail = snap.reclaimableBytes else { return true }
        let safetyFloor = 4 << 30
        return avail >= neededBytes + safetyFloor
    }

    func sharedPackedSpecBatchScratch(
        rowBudget: Int, slotCount: Int, needsFullLogits: Bool = false
    ) throws -> QWPackedSpecBatchScratch? {
        try slotLock.withLock {
            if let existing = standardState?.packedSpecScratch,
               existing.maxRows >= rowBudget,
               (!needsFullLogits || existing.hasFullLogits) {
                let extra = existing.additionalCheckpointBytes(
                    count: slotCount, rowBudget: rowBudget, maxDrafts: mtpDrafts,
                    geometry: geometry, gdnLayers: geometry.gdnLayerCount
                )
                guard hasPackedScratchUMAHeadroom(neededBytes: extra) else {
                    setPackedScratchUMACooldownLocked(needsFullLogits: needsFullLogits, refused: true)
                    return nil
                }
                setPackedScratchUMACooldownLocked(needsFullLogits: needsFullLogits, refused: false)
                try existing.ensureCheckpointsLocked(
                    count: slotCount, rowBudget: rowBudget, maxDrafts: mtpDrafts,
                    geometry: geometry, hal: hal, gdnLayers: geometry.gdnLayerCount
                )
                return existing
            }
            return try allocatePackedSpecBatchScratchLocked(
                rowBudget: rowBudget, slotCount: slotCount, needsFullLogits: needsFullLogits
            )
        }
    }

    private func computePackedScratchSizing(
        rowBudget: Int, slotCount: Int, needsFullLogits: Bool,
        reusablePrev: QWPackedSpecBatchScratch?
    ) -> PackedScratchSizing {
        let existingWinOK = verifyWindow.map {
            $0.rows >= rowBudget && (!needsFullLogits || !$0.isGreedyOnly)
        } ?? false
        let needWin = !existingWinOK
        let needMLP = reusablePrev == nil && (mtpBatchedMLP?.rows ?? 0) < rowBudget
        let needTrunk = reusablePrev == nil && (mtpBatchedTrunk?.rows ?? 0) < rowBudget
        let maxDecodeSplits = kvCache.maxTokensPerSeq > 262_144
            ? QWAttnDecode.maxLongContextSplits : QWAttnDecode.maxSplits
        let partNeed = attnDecode != nil
            ? QWAttnDecode.decodePartialsBytesBatched(
                T: min(16, rowBudget), geometry: geometry, maxSplits: maxDecodeSplits
            )
            : 0
        let needPartials = reusablePrev == nil && attnDecode != nil
            && (mtpSharedAttentionPartials?.length ?? 0) < partNeed
        let isSHVQHead: Bool = {
            if case .q4g(let weight) = headStorage { return weight.isSHVQ && weight.k % 64 == 0 }
            return false
        }()
        let softcapVal = geometry.finalLogitSoftcapping ?? 0.0
        let stage1SoftcapOK = (softcapVal == 0 && geometry.logitOutputMultiplier == 1.0)
            || QWHead.supportsStage1SoftcapArgmax(headStorage)
        let useGreedyOnlyWindow = !needsFullLogits && !mtpVerifyHeadQ4 && !isSHVQHead && stage1SoftcapOK
        let wBytes = needWin
            ? QWVerifyWindow.allocationBytes(
                geometry: geometry, rows: rowBudget, layerMajor: true,
                gpuTargets: true, q4Head: mtpVerifyHeadQ4, useGroupedNAX: true, greedyOnly: useGreedyOnlyWindow
            ) + 4096
            : 0
        let mBytes = needMLP ? QWMTPBatchedMLP.allocationBytes(geometry: geometry, rows: rowBudget) + 4096 : 0
        let tBytes = needTrunk ? QWMTPBatchedTrunk.allocationBytes(geometry: geometry, rows: rowBudget) + 4096 : 0
        let ckptBytes: Int
        if let reusablePrev {
            ckptBytes = reusablePrev.additionalCheckpointBytes(
                count: slotCount, rowBudget: rowBudget, maxDrafts: mtpDrafts,
                geometry: geometry, gdnLayers: geometry.gdnLayerCount
            )
        } else {
            var sum = 0
            for i in 0..<slotCount {
                let needR = QWPackedSpecBatchScratch.slotCheckpointRows(
                    slotIndex: i, rowBudget: rowBudget, maxDrafts: mtpDrafts
                )
                if i == 0, let existing = gdnReplayCheckpoint, existing.rows >= needR { continue }
                sum += QWGDNReplayCheckpoint.allocationBytes(
                    geometry: geometry, layers: geometry.gdnLayerCount, rows: needR
                ) + 4096
            }
            ckptBytes = sum
        }
        var totalNew = wBytes + mBytes + tBytes
        totalNew += (needPartials ? partNeed : 0) + ckptBytes
        return PackedScratchSizing(
            needWin: needWin, needMLP: needMLP, needTrunk: needTrunk, needPartials: needPartials,
            useGreedyOnlyWindow: useGreedyOnlyWindow, wBytes: wBytes, mBytes: mBytes, tBytes: tBytes,
            partNeed: partNeed, totalNewBytes: totalNew
        )
    }

    private func allocatePackedSpecBatchScratchLocked(
        rowBudget: Int, slotCount: Int, needsFullLogits: Bool
    ) throws -> QWPackedSpecBatchScratch? {
        let prev = standardState?.packedSpecScratch
        let reusablePrev: QWPackedSpecBatchScratch? = (prev?.maxRows ?? 0) >= rowBudget ? prev : nil
        let sz = computePackedScratchSizing(
            rowBudget: rowBudget, slotCount: slotCount,
            needsFullLogits: needsFullLogits, reusablePrev: reusablePrev
        )
        guard hasPackedScratchUMAHeadroom(neededBytes: sz.totalNewBytes) else {
            setPackedScratchUMACooldownLocked(needsFullLogits: needsFullLogits, refused: true)
            return nil
        }
        setPackedScratchUMACooldownLocked(needsFullLogits: needsFullLogits, refused: false)

        var newlyResident: [any MTLBuffer] = []
        var winBuf: (any MTLBuffer)? = nil
        let win: QWVerifyWindow
        if !sz.needWin, let existing = verifyWindow {
            win = existing
        } else {
            guard let buf = hal.device.makeBuffer(length: sz.wBytes, options: .storageModeShared) else {
                throw QWEngineDriverError.state("failed to allocate packed verify window")
            }
            winBuf = buf
            newlyResident.append(buf)
            win = try QWVerifyWindow(
                geometry: geometry, allocator: QWSubAllocator(region: QWMRegion(buffer: buf, base: 0, length: sz.wBytes)),
                rows: rowBudget, layerMajor: true, gpuTargets: true,
                q4Head: mtpVerifyHeadQ4, useGroupedNAX: true, greedyOnly: sz.useGreedyOnlyWindow
            )
        }
        if geometry.sharedExpertIntermediate > 0 && !geometry.sharedExpertHasGate, let ms = win.moeScratch {
            let gateBuf = ms.gate.region.buffer
            let gatePtr = gateBuf.contents()
                .advanced(by: ms.gate.region.base + ms.gate.offset)
                .assumingMemoryBound(to: Float.self)
            withExtendedLifetime(gateBuf) {
                for i in 0..<rowBudget { gatePtr[i] = 1.0 }
            }
        }

        let mlp: QWMTPBatchedMLP
        let trunk: QWMTPBatchedTrunk
        let partials: QWMRegion?
        let journalBuf: (any MTLBuffer)?
        var mlpBuf: (any MTLBuffer)? = nil
        var trunkBuf: (any MTLBuffer)? = nil
        var partialsBuf: (any MTLBuffer)? = nil
        var journalOwnedBuf: (any MTLBuffer)? = nil
        var ckpts: [QWGDNReplayCheckpoint] = []
        var ckptBufs: [(any MTLBuffer)?] = []
        var stagedCkpts: [QWPackedSpecBatchScratch.StagedCheckpoint] = []

        if let reusablePrev {
            mlp = reusablePrev.batchedMLP
            trunk = reusablePrev.batchedTrunk
            partials = reusablePrev.partials
            journalBuf = reusablePrev.draftJournalBuffer
            // Stage all fallible checkpoint allocations BEFORE mutating `reusablePrev`.
            stagedCkpts = try reusablePrev.stageAdditionalCheckpoints(
                count: slotCount, rowBudget: rowBudget, maxDrafts: mtpDrafts,
                geometry: geometry, hal: hal, gdnLayers: geometry.gdnLayerCount
            )
        } else {
            if !sz.needMLP, let existing = mtpBatchedMLP {
                mlp = existing
            } else {
                guard let buf = hal.device.makeBuffer(length: sz.mBytes, options: .storageModeShared) else {
                    throw QWEngineDriverError.state("failed to allocate packed verify MLP")
                }
                mlpBuf = buf
                newlyResident.append(buf)
                mlp = try QWMTPBatchedMLP(
                    geometry: geometry, hal: hal,
                    allocator: QWSubAllocator(region: QWMRegion(buffer: buf, base: 0, length: sz.mBytes)), rows: rowBudget
                )
            }
            if !sz.needTrunk, let existing = mtpBatchedTrunk {
                trunk = existing
            } else {
                guard let buf = hal.device.makeBuffer(length: sz.tBytes, options: .storageModeShared) else {
                    throw QWEngineDriverError.state("failed to allocate packed verify trunk")
                }
                trunkBuf = buf
                newlyResident.append(buf)
                trunk = try QWMTPBatchedTrunk(
                    geometry: geometry, hal: hal,
                    allocator: QWSubAllocator(region: QWMRegion(buffer: buf, base: 0, length: sz.tBytes)), rows: rowBudget
                )
            }
            if attnDecode == nil {
                partials = nil
            } else if !sz.needPartials, let existing = mtpSharedAttentionPartials {
                partials = existing
            } else {
                guard let buf = hal.device.makeBuffer(length: sz.partNeed, options: .storageModeShared) else {
                    throw QWEngineDriverError.state("failed to allocate packed verify attention partials")
                }
                partialsBuf = buf
                newlyResident.append(buf)
                partials = QWMRegion(buffer: buf, base: 0, length: sz.partNeed)
            }
            journalBuf = hal.device.makeBuffer(
                length: QWEngineDriver.packedSpecMaxSlots * 16 * 4, options: .storageModeShared
            )
            if let journalBuf {
                journalOwnedBuf = journalBuf
                newlyResident.append(journalBuf)
            }
            let need0 = QWPackedSpecBatchScratch.slotCheckpointRows(
                slotIndex: 0, rowBudget: rowBudget, maxDrafts: mtpDrafts
            )
            if let existing = gdnReplayCheckpoint, existing.rows >= need0 {
                ckpts.append(existing)
                ckptBufs.append(nil)
            }
            for i in ckpts.count..<slotCount {
                let needR = QWPackedSpecBatchScratch.slotCheckpointRows(
                    slotIndex: i, rowBudget: rowBudget, maxDrafts: mtpDrafts
                )
                let bytes = QWGDNReplayCheckpoint.allocationBytes(
                    geometry: geometry, layers: geometry.gdnLayerCount, rows: needR
                ) + 4096
                guard let buf = hal.device.makeBuffer(length: bytes, options: .storageModeShared) else {
                    throw QWEngineDriverError.state("failed to allocate packed batch GDN replay checkpoint")
                }
                let alloc = QWSubAllocator(region: QWMRegion(buffer: buf, base: 0, length: bytes))
                let ckpt = try QWGDNReplayCheckpoint(
                    geometry: geometry, allocator: alloc, layers: geometry.gdnLayerCount, rows: needR
                )
                stagedCkpts.append(QWPackedSpecBatchScratch.StagedCheckpoint(
                    index: i, checkpoint: ckpt, buffer: buf, replacedBuffer: nil
                ))
            }
        }

        // Non-throwing commit tail: every fallible allocation has already succeeded.
        if !newlyResident.isEmpty { hal.makeResident(newlyResident) }
        if let reusablePrev {
            let moved = reusablePrev.transferReusableComponents()
            mlpBuf = moved.mlpBuffer
            trunkBuf = moved.trunkBuffer
            partialsBuf = moved.partialsBuffer
            journalOwnedBuf = moved.journalBuffer
            ckpts = moved.checkpoints
            ckptBufs = moved.checkpointBuffers
        }
        let created = QWPackedSpecBatchScratch(
            maxRows: max(rowBudget, reusablePrev?.maxRows ?? rowBudget),
            hasFullLogits: !win.isGreedyOnly,
            verifyWindow: win, batchedMLP: mlp, batchedTrunk: trunk,
            partials: partials, draftJournalBuffer: journalBuf,
            checkpoints: ckpts, checkpointBuffers: ckptBufs,
            residentHal: hal,
            windowBuffer: winBuf, mlpBuffer: mlpBuf,
            trunkBuffer: trunkBuf, partialsBuffer: partialsBuf,
            journalOwnedBuffer: journalOwnedBuf
        )
        created.commitStagedCheckpoints(stagedCkpts, hal: hal)
        standardState?.packedSpecScratch = created
        prev?.evictAllResident()
        return created
    }

    private func activeTrunkWeightBytes(headBytes: Double) -> (shared: Double, perExpert: Double) {
        var shared: Double = headBytes
        var perExp: Double = 0
        for p in geometry.executionPlan where p >= 0 && p < layersW.count {
            let w = layersW[p]
            if let g = w.gdn {
                let inB = max(
                    g.inProj.blocks.bytes,
                    g.qkv.blocks.bytes + g.z.blocks.bytes + g.a.blocks.bytes + g.b.blocks.bytes
                )
                shared += Double(inB + g.out.blocks.bytes + (g.fgbProj?.blocks.bytes ?? 0))
            }
            if let a = w.attn {
                let qkvB = max(a.qkvProj.blocks.bytes, a.q.blocks.bytes + a.k.blocks.bytes + a.v.blocks.bytes)
                let mlaB = a.mla.map {
                    $0.qBProj.blocks.bytes + $0.kvBProj.blocks.bytes + ($0.oGateProj?.blocks.bytes ?? 0)
                } ?? 0
                shared += Double(qkvB + a.o.blocks.bytes + (a.gateProj?.blocks.bytes ?? 0) + mlaB)
            }
            if let hca = w.hca {
                var hcaB = (hca.wFusedIn?.blocks.bytes ?? 0) + (hca.wQUpGate?.blocks.bytes ?? 0)
                hcaB += (hca.woA?.blocks.bytes ?? 0) + (hca.woARawF16?.bytes ?? 0)
                hcaB += (hca.woB?.blocks.bytes ?? 0) + (hca.indexerWQB?.blocks.bytes ?? 0)
                shared += Double(hcaB)
            }
            if let sc = w.shortConv {
                shared += Double(sc.inProj.blocks.bytes + sc.outProj.blocks.bytes)
            }
            if let m = w.moe {
                var shB = m.sharedGateUp?.blocks.bytes ?? 0
                shB += m.sharedDown?.blocks.bytes ?? 0
                shB += m.router.bytes
                shared += Double(shB)
                var qRouted = m.gateUp.blocks.bytes + m.down.blocks.bytes
                qRouted += m.coldGateUp?.blocks.bytes ?? 0
                qRouted += m.coldDown?.blocks.bytes ?? 0
                var fpRouted = m.fpGateUp?.residentBytes ?? 0
                fpRouted += m.fpUp?.residentBytes ?? 0
                fpRouted += m.fpDown?.residentBytes ?? 0
                perExp += Double(max(qRouted, fpRouted)) / Double(max(1, m.numExperts))
            } else {
                shared += Double(w.gu.view.blocks.bytes + w.down.blocks.bytes)
            }
        }
        if shared <= headBytes && perExp == 0 {
            let embedEst = Double(geometry.vocab * geometry.hidden * 2)
            shared = max(headBytes, Double(report.weightUsedBytes) - embedEst)
        }
        return (shared, perExp)
    }

    private func activeKVBytesPerToken() -> Double {
        let attnCount = attnLayers.count
        guard attnCount > 0 else { return 0 }
        let kvBpe = Double(kvMode.bitsPerElement) / 8.0
        if geometry.usesAnyMLA {
            let mlaElems = max(1, geometry.kvLoraRank + geometry.qkRopeHeadDim)
            return Double(attnCount * mlaElems) * kvBpe
        }
        return Double(attnCount * 2 * geometry.kvHeads * geometry.headDim) * kvBpe
    }

    func effectiveKVTokens(for session: QWEngineSession, activeRows: Int = 1) -> Int {
        let pos = max(0, session.position)
        guard pos > 0, !attnLayers.isEmpty else { return 0 }
        let fullEff: Int
        if let lsa = lsaOperator {
            let effSeqLen = activeRows >= 2 ? (pos + activeRows / 2) : pos
            let thr = activeRows >= 2
                ? mtpVerifySparseThreshold(activeRows: activeRows, kvMode: kvMode, sequenceLength: effSeqLen)
                : lsa.decodeSparseThreshold(kvBits: kvMode.bitsPerElement, sequenceLength: pos)
            fullEff = effSeqLen >= thr ? min(pos, lsa.config.effectiveBudget(forSequenceLength: effSeqLen)) : pos
        } else {
            fullEff = pos
        }
        var sumEff = 0
        for layer in attnLayers {
            let sw = geometry.virtualLayerSlidingWindow(layer)
            sumEff += sw > 0 ? min(pos, sw) : fullEff
        }
        return sumEff / attnLayers.count
    }

    func sharedBatchModeSelector() -> QWBatchExecutionModeSelector {
        if let existing = slotLock.withLock({ standardState?.batchModeSelector }) { return existing }
        let numE = geometry.numExperts
        let headBytes: Double = {
            switch headStorage {
            case .f16(let t), .bf16(let t): return Double(t.bytes)
            case .q4g(let w): return Double(w.blocks.bytes)
            }
        }()
        let (sharedBytes, perExpBytes) = activeTrunkWeightBytes(headBytes: headBytes)
        let kind: QWBatchDrafterKind
        let drafterBytes: Double
        if mtpDrafts <= 0 {
            kind = .none
            drafterBytes = 0
        } else if isWeightFreeSpeculation {
            kind = .weightFree
            drafterBytes = 0
        } else if let df = dflashDrafter {
            kind = .blockDiffusion
            drafterBytes = Double(df.weightBytes)
        } else if let ds = dsparkDrafter {
            kind = .dspark
            drafterBytes = Double(ds.weights.allBuffers.reduce(0) { $0 + $1.length })
        } else if let fl = dflyDrafter {
            kind = .dfly
            drafterBytes = Double(fl.weights.allBuffers.reduce(0) { $0 + $1.length })
        } else if mtpDraftEncoder != nil {
            kind = .nativeMTP
            let avgLayer = (sharedBytes + Double(geometry.expertsPerTok) * perExpBytes)
                / Double(max(1, geometry.executionPlan.count))
            drafterBytes = max(headBytes * 0.5, avgLayer)
        } else {
            kind = .weightFree
            drafterBytes = 0
        }
        let bw = hal.caps.measuredReadBWBps
            ?? QWLSARooflineHardware.estimatedBandwidthBps(gpuCores: hal.caps.gpuCores)
        let geom = QWBatchRooflineGeometry(
            sharedTrunkBytes: sharedBytes,
            numExperts: numE,
            expertsPerTok: geometry.expertsPerTok,
            perExpertBytes: perExpBytes,
            kvBytesPerToken: activeKVBytesPerToken(),
            drafterStepBytes: drafterBytes,
            lmHeadBytes: headBytes,
            vocabSize: geometry.vocab,
            numLayers: geometry.executionPlan.count,
            dramBandwidthBps: bw,
            drafterKind: kind,
            maxDrafts: mtpDrafts
        )
        let created = QWBatchExecutionModeSelector(geometry: geom)
        return slotLock.withLock {
            if let existing = standardState?.batchModeSelector { return existing }
            standardState?.batchModeSelector = created
            return created
        }
    }

    func observeDriverBatchStep(stepIndices: [Int], active: [QWBatchSlotState], isStochastic: Bool, ms: Double) {
        let totalKV = stepIndices.reduce(0) { $0 + effectiveKVTokens(for: active[$1].session) }
        sharedBatchModeSelector().observeBatchStep(
            rows: stepIndices.count, isStochastic: isStochastic, ms: ms, totalKVTokens: totalKV
        )
    }

    func observeDriverSingleSpecStep(slot: QWBatchSlotState, ms: Double, accepted: Int, proposed: Int) {
        guard proposed > 0 else { return }
        sharedBatchModeSelector().observeSingleSpecStep(
            slotID: ObjectIdentifier(slot.session).hashValue,
            isStochastic: slot.session.stochastic != nil,
            roundMs: ms, accepted: accepted, proposed: proposed,
            kvTokens: effectiveKVTokens(for: slot.session, activeRows: 1 + proposed)
        )
    }

    func plannedPackedDrafts(
        stepIndices: [Int], active: [QWBatchSlotState], rowBudget: Int,
        isStochastic: Bool, checkpoints: [QWGDNReplayCheckpoint]?
    ) -> (slotIDs: [Int], drafts: [Int], effKVs: [Int], packedEffKVs: [Int]) {
        let slotIDs = stepIndices.map { ObjectIdentifier(active[$0].session).hashValue }
        let effKVs = stepIndices.map { effectiveKVTokens(for: active[$0].session, activeRows: 1) }
        let totalKV = effKVs.reduce(0, +)
        var maxDrafts: [Int] = []
        maxDrafts.reserveCapacity(stepIndices.count)
        for (b, idx) in stepIndices.enumerated() {
            let slot = active[idx]
            let sess = slot.session
            let rem = slot.maxNew - slot.output.generated.count
            let ckptCap: Int
            if let checkpoints, b < checkpoints.count {
                ckptCap = max(0, checkpoints[b].rows - 1)
            } else {
                ckptCap = max(0, QWPackedSpecBatchScratch.slotCheckpointRows(
                    slotIndex: b, rowBudget: rowBudget, maxDrafts: mtpDrafts
                ) - 1)
            }
            var cap = min(
                mtpDrafts,
                max(0, rem - 1),
                max(0, ropeRows - sess.position - 1),
                max(0, psc.maxChunk - 1),
                ckptCap
            )
            while cap > 0 && crossesPackedLSAThreshold(position: sess.position, perSlotMax: 1 + cap) {
                cap -= 1
            }
            maxDrafts.append(cap)
        }
        let drafts = sharedBatchModeSelector().allocatePackedDrafts(
            slotIDs: slotIDs, slotMaxDrafts: maxDrafts, rowBudget: rowBudget,
            isStochastic: isStochastic, totalKVTokens: totalKV
        )
        let packedEffKVs = zip(stepIndices, drafts).map { idx, d in
            effectiveKVTokens(for: active[idx].session, activeRows: 1 + d)
        }
        return (slotIDs, drafts, effKVs, packedEffKVs)
    }

    func selectDriverBatchExecutionMode(
        stepIndices: [Int],
        active: [QWBatchSlotState],
        decodingCount: Int,
        decRoundRobin: Int
    ) -> QWBatchExecutionMode {
        guard stepIndices.count >= 2, canRunBatchedDecode else { return .speculativeRoundRobin }
        let mixed = stepIndices.count < decodingCount
        if mixed && !stepIndices.contains(decRoundRobin) { return .speculativeRoundRobin }
        let hasSpec = stepIndices.contains { canSpeculateSlot(active[$0]) }
        guard hasSpec else { return .batched }
        let canPacked = canRunPackedSpeculativeBatch(stepIndices: stepIndices, active: active)
        let rowBudget = min(16, denseVerifyMaxPairRows)
        let isStochastic = stepIndices.contains { active[$0].session.stochastic != nil }
        let checkpoints = slotLock.withLock { standardState?.packedSpecScratch?.checkpoints }
        let plan = plannedPackedDrafts(
            stepIndices: stepIndices, active: active, rowBudget: rowBudget,
            isStochastic: isStochastic, checkpoints: checkpoints
        )
        return sharedBatchModeSelector().selectMode(
            slotIDs: plan.slotIDs,
            packedDraftsPerSlot: canPacked ? plan.drafts : Array(repeating: 0, count: stepIndices.count),
            isStochastic: isStochastic,
            supportsBatched: true,
            supportsPacked: canPacked,
            supportsRoundRobin: true,
            effectiveKVTokens: plan.effKVs,
            packedEffectiveKVTokens: plan.packedEffKVs
        )
    }
}
