// DriverColdPrefetch.swift — Double-buffered cross-layer NVMe prefetch for cold MoE prefill.
import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWGEMM

extension QWEngineDriver {
    static let coldPrefetchDoubleBuffer: Bool =
        ProcessInfo.processInfo.environment["QW_COLD_PREFETCH"] != "0"
        && ProcessInfo.processInfo.environment["QW_EXPERT_CACHE_VERIFY"] != "1"

    static let coldPrefillChunkPromote: Bool =
        ProcessInfo.processInfo.environment["QW_COLD_PREFILL_CHUNK_PROMOTE"] != "0"

    static let residentPrefillChunkPromote: Bool =
        ProcessInfo.processInfo.environment["QW_RESIDENT_PREFILL_CHUNK_PROMOTE"] != "0"

    /// Promotes the default 512-row prefill chunk to 1024/2048 rows on resident sparse MoEs
    /// when >= 16 GiB free UMA headroom remains, cutting MoE weight streaming 2x-4x (EGM-M1).
    static func promotedResidentMoEPrefillChunk(
        baseChunk: Int,
        maxTokens: Int,
        fullWeightsBytes: Int,
        safeCapForChunk: (Int) -> Int,
        allowPromotion: Bool = residentPrefillChunkPromote
    ) -> Int? {
        guard allowPromotion, baseChunk == QWPrefillLimits.chunkRows, maxTokens >= 1024 else { return nil }
        let minFreeHeadroom = 16 << 30
        for cand in [2048, 1024] where cand <= maxTokens {
            if safeCapForChunk(cand) >= fullWeightsBytes + minFreeHeadroom { return cand }
        }
        return nil
    }

    /// Selects the cold-streaming MoE prefill chunk `C in {512, 1024, 2048, 4096}` minimizing total
    /// NVMe cold-expert traffic `ceil(L_ref / C) * (E - R(C)) * (1 - (1 - K / E)^C)` while capping
    /// automatic `512`-row promotion at `2048` (SLC ceiling) and `<= 6.25%` resident-expert step-down.
    static func optimalColdMoEPrefillChunk(
        requestedChunk: Int,
        maxTokens: Int,
        totalExperts: Int,
        topK: Int,
        minResidentExperts: Int,
        residentExpertsForChunk: (Int) -> Int?,
        allowPromotion: Bool = coldPrefillChunkPromote
    ) -> (residentExperts: Int, chunk: Int)? {
        guard totalExperts > 1, topK > 0 else { return nil }
        let cappedReq = min(min(requestedChunk, 4096), max(1, maxTokens))
        let baseChunk = min(cappedReq, 512)
        guard let baseRes = residentExpertsForChunk(baseChunk),
              baseRes >= minResidentExperts, baseRes < totalExperts else {
            return nil
        }
        let isDefaultAuto = (requestedChunk == QWPrefillLimits.chunkRows)
        let maxStepDown = isDefaultAuto ? max(8, baseRes / 16) : max(8, baseRes / 8)
        guard allowPromotion, requestedChunk >= QWPrefillLimits.chunkRows, maxTokens >= 1024 else {
            if cappedReq > baseChunk,
               let reqRes = residentExpertsForChunk(cappedReq),
               reqRes >= minResidentExperts, reqRes < totalExperts,
               (baseRes - reqRes) <= maxStepDown {
                return (reqRes, cappedReq)
            }
            return (baseRes, baseChunk)
        }
        let maxAllowed = isDefaultAuto
            ? min(2048, maxTokens)
            : cappedReq
        let refTokens = max(1024, min(maxTokens, 16_384))
        let missProbBase = max(0.0, 1.0 - Double(topK) / Double(totalExperts))

        func expectedNVMeCost(chunk: Int, resident: Int) -> Double {
            let chunks = Double((max(chunk, refTokens) + chunk - 1) / chunk)
            let coldCount = Double(max(0, totalExperts - resident))
            let hitProb = 1.0 - pow(missProbBase, Double(chunk))
            return chunks * coldCount * hitProb
        }

        var bestChunk = baseChunk
        var bestRes = baseRes
        var bestCost = expectedNVMeCost(chunk: baseChunk, resident: baseRes)
        for cand in [1024, 2048, 4096] where cand > baseChunk && cand <= maxAllowed {
            guard let candRes = residentExpertsForChunk(cand),
                  candRes >= minResidentExperts,
                  (baseRes - candRes) <= maxStepDown else {
                continue
            }
            let candCost = expectedNVMeCost(chunk: cand, resident: candRes)
            if candCost <= bestCost * 0.90 {
                bestChunk = cand
                bestRes = candRes
                bestCost = candCost
            }
        }
        return (bestRes, bestChunk)
    }

    /// Geometry-derived minimum prefill rows where expected cold expert coverage exceeds ~86%.
    static func coldPrefetchMinRows(geometry: QWModelGeometry) -> Int {
        guard geometry.numExperts > 0, geometry.expertsPerTok > 0 else { return Int.max }
        return max(64, (2 * geometry.numExperts) / geometry.expertsPerTok)
    }

    final class PrefillColdPrefetcher: @unchecked Sendable {
        struct LayerEntry: @unchecked Sendable {
            let moeID: ObjectIdentifier
            let moe: MoEW
            let streamer: ColdExpertStreamer
        }

        final class Job: @unchecked Sendable {
            let moeID: ObjectIdentifier
            let bankIndex: Int
            let slotMap: [Int32]
            let stagedCount: Int
            let sem = DispatchSemaphore(value: 0)
            private let lock = NSLock()
            private var _ioUs: Double = 0
            private var _error: (any Error)?

            init(moeID: ObjectIdentifier, bankIndex: Int, slotMap: [Int32], stagedCount: Int) {
                self.moeID = moeID
                self.bankIndex = bankIndex
                self.slotMap = slotMap
                self.stagedCount = stagedCount
            }

            func finish(ioUs: Double, error: (any Error)?) {
                lock.withLock {
                    _ioUs = ioUs
                    _error = error
                }
                sem.signal()
            }

            func result() -> (ioUs: Double, error: (any Error)?) {
                lock.withLock { (_ioUs, _error) }
            }
        }

        private let queue = DispatchQueue(label: "qwegn.cold.prefetch", qos: .userInitiated)
        private let layers: [LayerEntry]
        private let slotMapBufs: [any MTLBuffer]
        private var nextIndex = 0
        private var bankBusyCB: [(any MTLCommandBuffer)?] = [nil, nil]
        private var inFlight: Job?
        private let cancelLock = NSLock()
        private var _cancelled = false

        init(layers: [LayerEntry], slotMapBufs: [any MTLBuffer]) {
            self.layers = layers
            self.slotMapBufs = slotMapBufs
        }

        private var isCancelled: Bool {
            cancelLock.withLock { _cancelled }
        }

        func startFirst() throws {
            guard !layers.isEmpty else { return }
            try dispatchPrefetch(index: 0, bankIndex: 0)
        }

        func matchesNext(moe: MoEW) -> Bool {
            nextIndex < layers.count && layers[nextIndex].moeID == ObjectIdentifier(moe)
        }

        private struct SendableCB: @unchecked Sendable {
            let cb: (any MTLCommandBuffer)?
        }

        private func dispatchPrefetch(index: Int, bankIndex: Int) throws {
            let entry = layers[index]
            let plan = try entry.streamer.buildPrefetchPlan(bankIndex: bankIndex)
            let job = Job(
                moeID: entry.moeID,
                bankIndex: bankIndex,
                slotMap: plan.slotMap,
                stagedCount: plan.stagedCount
            )
            let waitBox = SendableCB(cb: bankBusyCB[bankIndex])
            let guBatch = plan.guBatch
            let downBatch = plan.downBatch
            let streamer = entry.streamer
            inFlight = job
            queue.async { [weak self] in
                if let waitCB = waitBox.cb {
                    waitCB.waitUntilCompleted()
                }
                if self?.isCancelled == true {
                    job.finish(ioUs: 0, error: nil)
                    return
                }
                let t0 = Date()
                do {
                    try streamer.executeBatch(guBatch: guBatch, downBatch: downBatch)
                    job.finish(ioUs: Date().timeIntervalSince(t0) * 1e6, error: nil)
                } catch {
                    job.finish(ioUs: Date().timeIntervalSince(t0) * 1e6, error: error)
                }
            }
        }

        func consumeCurrent() throws -> (
            bankIndex: Int,
            slotMapBuf: any MTLBuffer,
            coldGateUp: QWWeightView,
            coldDown: QWWeightView,
            stagedCount: Int,
            ioUs: Double,
            waitUs: Double
        ) {
            guard nextIndex < layers.count, let job = inFlight else {
                throw QWEngineDriverError.state("cold prefill prefetcher missing in-flight job")
            }
            let tWait0 = Date()
            job.sem.wait()
            let waitUs = Date().timeIntervalSince(tWait0) * 1e6
            inFlight = nil
            let res = job.result()
            if let err = res.error {
                throw err
            }
            let entry = layers[nextIndex]
            let b = job.bankIndex
            let buf = slotMapBufs[b]
            let dst = buf.contents()
            withExtendedLifetime(buf) {
                job.slotMap.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                    guard let base = raw.baseAddress, !raw.isEmpty else { return }
                    dst.copyMemory(from: base, byteCount: raw.count)
                }
            }
            guard let coldGU = (b == 0 ? entry.moe.coldGateUp : entry.moe.coldGateUpB),
                  let coldDown = (b == 0 ? entry.moe.coldDown : entry.moe.coldDownB) else {
                throw QWEngineDriverError.state("cold prefill prefetcher missing staging bank \(b)")
            }
            return (b, buf, coldGU, coldDown, job.stagedCount, res.ioUs, waitUs)
        }

        func markBankBusyAndAdvance(_ cb: any MTLCommandBuffer, bankIndex: Int) throws {
            bankBusyCB[bankIndex] = cb
            nextIndex += 1
            if nextIndex < layers.count {
                try dispatchPrefetch(index: nextIndex, bankIndex: 1 - bankIndex)
            }
        }

        func cancelAndWait() {
            cancelLock.withLock { _cancelled = true }
            if let job = inFlight {
                job.sem.wait()
                inFlight = nil
            }
            bankBusyCB = [nil, nil]
        }
    }

    func startPrefillColdPrefetcherIfEligible(rows: Int) throws {
        commandFrame.prefillColdPrefetcher = nil
        guard Self.coldPrefetchDoubleBuffer,
              tuning.prefillSpanMap,
              Self.routeDumpHandle == nil,
              rows > 8,
              rows >= Self.coldPrefetchMinRows(geometry: geometry),
              geometry.supportsGroupedNAXMoEPrefill,
              hal.caps.supportsSimdgroupMMA else {
            return
        }
        var entries: [PrefillColdPrefetcher.LayerEntry] = []
        entries.reserveCapacity(geometry.executionPlan.count)
        var maxExperts = 0
        for p in geometry.executionPlan {
            guard let moe = layersW[p].moe,
                  moe.latent == nil,
                  !moe.splitFeatureRouting,
                  moe.routedScaleParam == nil,
                  let streamer = moe.coldStreamer,
                  moe.coldGateUp != nil, moe.coldDown != nil,
                  moe.coldGateUpB != nil, moe.coldDownB != nil,
                  streamer.guBasePtrB != nil, streamer.downBasePtrB != nil,
                  streamer.canMapWholeSpan(isVerifyWindow: false) else {
                continue
            }
            entries.append(.init(moeID: ObjectIdentifier(moe), moe: moe, streamer: streamer))
            maxExperts = max(maxExperts, streamer.totalExperts)
        }
        guard entries.count >= 2, maxExperts > 0 else { return }
        let needBytes = 4 * maxExperts
        if commandFrame.prefetchSlotMapBufs.count != 2
            || commandFrame.prefetchSlotMapBufs.contains(where: { $0.length < needBytes }) {
            guard let b0 = hal.device.makeBuffer(length: needBytes, options: .storageModeShared),
                  let b1 = hal.device.makeBuffer(length: needBytes, options: .storageModeShared) else {
                throw QWEngineDriverError.state("cold prefetch slot map buffers")
            }
            commandFrame.prefetchSlotMapBufs = [b0, b1]
        }
        let prefetcher = PrefillColdPrefetcher(
            layers: entries,
            slotMapBufs: commandFrame.prefetchSlotMapBufs
        )
        try prefetcher.startFirst()
        commandFrame.prefillColdPrefetcher = prefetcher
    }

    func stopPrefillColdPrefetcher() {
        commandFrame.prefillColdPrefetcher?.cancelAndWait()
        commandFrame.prefillColdPrefetcher = nil
    }

    func canStageColdExpertsPrefetched(moe: MoEW) -> Bool {
        guard let pf = commandFrame.prefillColdPrefetcher,
              activeCB != nil, activeEnc != nil else { return false }
        return pf.matchesNext(moe: moe)
    }

    /// Commits the current pre-MoE CB, waits for this layer's prefetched cold bank,
    /// encodes the unified resident+cold MoE pass in one CB, and starts layer k+1 prefetch.
    func stageColdExpertsPrefetched(
        moe: MoEW, s: MoEScratch, rows: Int,
        encodeMoE: (
            inout any MTLComputeCommandEncoder,
            any MTLCommandBuffer,
            QWTensorValue,
            QWWeightView,
            QWWeightView
        ) throws -> Void
    ) throws {
        guard let pf = commandFrame.prefillColdPrefetcher,
              let streamer = moe.coldStreamer,
              let curCB = activeCB, let curEnc = activeEnc else {
            throw QWEngineDriverError.state("prefetched cold staging without active prefetcher or CB")
        }
        let tStage0 = Date()
        defer { decodeTel.coldStageUs += Date().timeIntervalSince(tStage0) * 1e6 }

        // Commit Attention/GDN/Router/SharedExpert so GPU overlaps with remaining prefetch I/O.
        activeEnc = nil
        activeCB = nil
        hal.end(curCB, curEnc)
        stepCBs?.append(curCB)

        let ready = try pf.consumeCurrent()
        decodeTel.coldStaged += ready.stagedCount
        decodeTel.coldWaitUs += ready.waitUs
        decodeTel.coldIOUs += ready.ioUs

        let count = rows * moe.expertsPerTok
        if (spanMapIds?.length ?? 0) < 4 * count {
            guard let buf = hal.device.makeBuffer(length: 4 * count, options: .storageModeShared) else {
                throw QWEngineDriverError.state("span map id buffer")
            }
            spanMapIds = buf
        }
        let mapBuf = spanMapIds!
        let mapped = QWTensorValue(
            region: QWMRegion(buffer: mapBuf, base: 0, length: mapBuf.length),
            offset: 0, shape: QWTensorShape([count], .i32)
        )

        guard let moePair = hal.beginUnretained() else {
            throw QWEngineDriverError.state("prefetched cold MoE cmdbuffer")
        }
        let moeCB = moePair.0
        var moeEnc = moePair.1
        var moeOpen = true
        defer { if moeOpen { moeEnc.endEncoding() } }
        try QWGemm.encodeMoESpanIds(
            moeEnc, hal: hal, ids: s.idx, slotMap: ready.slotMapBuf, out: mapped,
            count: count, experts: streamer.totalExperts, residentExperts: streamer.residentExperts
        )
        try encodeMoE(&moeEnc, moeCB, mapped, ready.coldGateUp, ready.coldDown)
        moeOpen = false
        hal.end(moeCB, moeEnc)
        stepCBs?.append(moeCB)

        guard let nextPair = hal.beginUnretained() else {
            throw QWEngineDriverError.state("post-prefetched MoE cmdbuffer")
        }
        activeCB = nextPair.0
        activeEnc = nextPair.1
        try pf.markBankBusyAndAdvance(moeCB, bankIndex: ready.bankIndex)
    }
}

extension QWEngineDriver.ColdExpertStreamer {
    /// Builds a complete cold-expert prefetch plan into ping-pong bank `bankIndex` (0 or 1).
    func buildPrefetchPlan(bankIndex: Int) throws -> (
        slotMap: [Int32],
        stagedCount: Int,
        guBatch: ColdLoadBatch,
        downBatch: ColdLoadBatch
    ) {
        let guBase: UnsafeMutableRawPointer
        let downBase: UnsafeMutableRawPointer
        if bankIndex == 0 {
            guBase = guBasePtr
            downBase = downBasePtr
        } else {
            guard let guB = guBasePtrB, let downB = downBasePtrB else {
                throw QWEngineDriverError.state("cold expert streamer missing ping-pong bank B")
            }
            guBase = guB
            downBase = downB
        }
        var slotMap = [Int32](repeating: -1, count: totalExperts)
        var stagedItems: [(expert: Int, slot: Int)] = []
        let expectedCold = max(0, totalExperts - residentExperts)
        stagedItems.reserveCapacity(expectedCold)
        var nextSlot = 0
        for e in 0..<totalExperts {
            let resSlot: Int32 = isDynamic ? slotOfExpert[e] : (e < residentExperts ? Int32(e) : -1)
            if resSlot >= 0 {
                slotMap[e] = resSlot
            } else {
                guard nextSlot < stagingSlots else {
                    throw QWEngineDriverError.state(
                        "cold prefetch staging slots \(stagingSlots) < cold experts \(expectedCold)")
                }
                slotMap[e] = Int32(residentExperts + nextSlot)
                stagedItems.append((expert: e, slot: nextSlot))
                nextSlot += 1
            }
        }
        let (guBatch, downBatch) = try makeBatches(stagedItems, guBase: guBase, downBase: downBase)
        return (slotMap, stagedItems.count, guBatch, downBatch)
    }
}
