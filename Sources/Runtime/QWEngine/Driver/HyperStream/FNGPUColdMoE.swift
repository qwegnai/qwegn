// FNGPUColdMoE.swift — Cold-expert MoE decode and prefill execution for QWHyperStreamRuntime.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL

/// Mutable per-forward-pass command-buffer and event-pipeline state shared across cold MoE layers.
final class FNGPUColdContext {
    private final class CommittedCBBox: @unchecked Sendable {
        let cb: any MTLCommandBuffer
        var committed = false
        init(_ cb: any MTLCommandBuffer) { self.cb = cb }
        func commit() { cb.commit(); committed = true }
    }

    private struct SendablePointers: @unchecked Sendable {
        let idxPtr: UnsafeMutableRawPointer
        let listPtr: UnsafeMutablePointer<UInt32>
    }

    static let traceEnabled = ProcessInfo.processInfo.environment["QW_COLD_TRACE"] == "1"

    let hal: QWHal
    var cb: any MTLCommandBuffer
    var enc: any MTLComputeCommandEncoder
    var openEnc: (any MTLComputeCommandEncoder)?
    var cbs: [any MTLCommandBuffer]
    var pleGroup: DispatchGroup?
    let coldEvents: ColdEventPipeline?
    let coldEventOverlap: Bool
    var spanMapIds: (any MTLBuffer)?
    var coldStaged: Int = 0
    var coldIOUs: Double = 0

    init(
        hal: QWHal,
        cb: any MTLCommandBuffer,
        enc: any MTLComputeCommandEncoder,
        cbs: [any MTLCommandBuffer],
        pleGroup: DispatchGroup? = nil,
        coldEvents: ColdEventPipeline? = nil,
        coldEventOverlap: Bool = true,
        spanMapIds: (any MTLBuffer)? = nil
    ) {
        self.hal = hal
        self.cb = cb
        self.enc = enc
        self.openEnc = enc
        self.cbs = cbs
        self.pleGroup = pleGroup
        self.coldEvents = coldEvents
        self.coldEventOverlap = coldEventOverlap
        self.spanMapIds = spanMapIds
    }

    func ensurePLEWaited() {
        if let g = pleGroup {
            g.wait()
            pleGroup = nil
        }
    }

    func encodeColdMoE(
        ctx: FNGPUContext,
        m: FNGPUMoE,
        s: FNGPUScratch,
        mixed: QWTensorValue,
        out: QWTensorValue,
        rows T: Int
    ) throws {
        guard let streamer = m.coldStreamer,
              let coldGU = m.coldGateUp,
              let coldDown = m.coldDown else {
            throw QWEngineDriverError.state("cold MoE pass invoked without cold streamer or staging bank")
        }
        let isGroupedPrefill = T > 8 && hal.caps.supportsSimdgroupMMA
            && m.gateUp.k % 64 == 0 && (2 * m.intermediate) % 64 == 0 && s.hidden % 64 == 0
        if isGroupedPrefill {
            try encodeColdPrefill(m: m, streamer: streamer, coldGU: coldGU, coldDown: coldDown,
                                  s: s, mixed: mixed, out: out, rows: T)
        } else {
            try encodeColdDecode(m: m, streamer: streamer, coldGU: coldGU, coldDown: coldDown,
                                 s: s, mixed: mixed, out: out, rows: T)
        }
    }

    // MARK: - Decode / Verify (T <= 8)

    private func encodeColdDecode(
        m: FNGPUMoE,
        streamer: QWEngineDriver.ColdExpertStreamer,
        coldGU: QWWeightView,
        coldDown: QWWeightView,
        s: FNGPUScratch,
        mixed: QWTensorValue,
        out: QWTensorValue,
        rows T: Int
    ) throws {
        let H = s.hidden, E = m.experts, K = m.topK, ISh = m.sharedIntermediate
        let routedSrc = hal.weightBasis.rotatesActivations ? s.rot32 : mixed
        try QWGemm.encodeFnRouterBF16Decode(enc, hal: hal, weight: m.gateAndSharedBF16, x: mixed,
                                            logits: s.logits, sg: s.sg, rows: T, experts: E, k: H)
        let fuseSh = ISh > 0 && ISh <= 4096 && (ISh % 8 == 0)
        if ISh > 0 {
            try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: m.sharedGateUp, x: routedSrc, y: s.guSh32, rows: T)
        }
        enc.memoryBarrier(scope: .buffers)
        try QWGemm.encodeFnMoeRoute(enc, hal: hal, logits: s.logits, idx: s.idx, wts: s.wRoute,
                                    rows: T, experts: E, topK: K, normTopK: true,
                                    guSh: fuseSh ? s.guSh32 : nil,
                                    actSh: fuseSh ? s.actSh32 : nil,
                                    sharedIntermediate: fuseSh ? ISh : 0)
        enc.memoryBarrier(scope: .buffers)

        let totalRoutes = T * K
        let canUseEvents = (1...8).contains(T)
            && coldEvents != nil
            && streamer.isDynamic
            && streamer.guExpertBytes % 16 == 0 && streamer.downExpertBytes % 16 == 0
            && streamer.stagingSlots >= totalRoutes
            && totalRoutes <= (coldEvents?.promoCapacity ?? 0)
        if canUseEvents, let pipe = coldEvents {
            try encodeColdDecodeEvent(
                pipe: pipe, m: m, streamer: streamer, coldGU: coldGU, coldDown: coldDown,
                s: s, routedSrc: routedSrc, out: out, rows: T, fuseSh: fuseSh
            )
            return
        }
        try encodeColdDecodeSync(
            m: m, streamer: streamer, coldGU: coldGU, coldDown: coldDown,
            s: s, routedSrc: routedSrc, out: out, rows: T, fuseSh: fuseSh
        )
    }

    private func encodeSharedDown(
        _ targetEnc: any MTLComputeCommandEncoder, m: FNGPUMoE, s: FNGPUScratch,
        rows T: Int, fuseSh: Bool, barrierNeeded: Bool
    ) throws {
        guard m.sharedIntermediate > 0 else { return }
        if !fuseSh {
            try QWGemm.encodeSiluMulF32(targetEnc, hal: hal, gu: s.guSh32, act: s.actSh32,
                                        rows: T, intermediate: m.sharedIntermediate)
            if barrierNeeded { targetEnc.memoryBarrier(scope: .buffers) }
        }
        try QWGemm.encodeHQ4F32V4(targetEnc, hal: hal, weight: m.sharedDown, x: s.actSh32, y: s.sh, rows: T)
    }

    private func encodeDecodeRouted(
        _ targetEnc: any MTLComputeCommandEncoder,
        m: FNGPUMoE, coldGU: QWWeightView, coldDown: QWWeightView,
        xSlice: QWTensorValue, idsSlice: QWTensorValue,
        actSlice: QWTensorValue, guSlice: QWTensorValue,
        wtsSlice: QWTensorValue, shSlice: QWTensorValue, gateSlice: QWTensorValue,
        dn32Slice: QWTensorValue, rows T: Int,
        filter: QWGemm.MoETileFilter, barrierNeeded: Bool
    ) throws {
        let I = m.intermediate, K = m.topK, H = sHidden(shSlice, rows: T)
        let fuseRoutedGU = I > 0 && (I % 32 == 0)
        try QWGemm.encodeMoEGateUpF32R1(
            targetEnc, hal: hal, x: xSlice, bank: m.gateUp, ids: idsSlice,
            out: fuseRoutedGU ? actSlice : guSlice,
            rowsPerExpert: 2 * I, routes: K, tokens: T,
            fuseSiluFwht: fuseRoutedGU, coldBank: coldGU, tileFilter: filter,
            reuseExpertsAcrossTokens: false)
        if barrierNeeded { targetEnc.memoryBarrier(scope: .buffers) }
        if !fuseRoutedGU {
            try QWGemm.encodeSiluMulF32(targetEnc, hal: hal, gu: guSlice, act: actSlice,
                                        rows: T * K, intermediate: I)
            if barrierNeeded { targetEnc.memoryBarrier(scope: .buffers) }
        }
        try QWGemm.encodeMoEDownSharedCombineF32(
            targetEnc, hal: hal, x: actSlice, bank: m.down,
            rowsPerRoute: H, routes: K, weights: wtsSlice,
            shared: shSlice, gate: gateSlice, out: dn32Slice,
            ids: idsSlice, tokens: T, out16: nil,
            coldBank: coldDown, tileFilter: filter, routeOutput: true,
            reuseExpertsAcrossTokens: false)
    }

    private func sHidden(_ shSlice: QWTensorValue, rows T: Int) -> Int {
        shSlice.shape.elementCount / max(1, T)
    }

    private func encodeColdDecodeEvent(
        pipe: ColdEventPipeline,
        m: FNGPUMoE,
        streamer: QWEngineDriver.ColdExpertStreamer,
        coldGU: QWWeightView,
        coldDown: QWWeightView,
        s: FNGPUScratch,
        routedSrc: QWTensorValue,
        out: QWTensorValue,
        rows T: Int,
        fuseSh: Bool
    ) throws {
        if pipe.hasFailure {
            throw QWEngineDriverError.state("cold event staging aborted due to earlier layer failure")
        }
        let H = s.hidden, K = m.topK, I = m.intermediate, count = T * K
        var residentIds: QWTensorValue?
        if coldEventOverlap, let map = streamer.attachGPUSlotMap(device: hal.device) {
            let ids = QWTensorValue(
                region: QWMRegion(buffer: pipe.residentIds, base: 0, length: 4 * pipe.promoCapacity),
                offset: 0, shape: QWTensorShape([count], .i32))
            let resPSO = try hal.pipeline("qwg_moe_resident_ids")
            enc.setComputePipelineState(resPSO)
            s.idx.bind(enc, index: 0)
            enc.setBuffer(map, offset: 0, index: 1)
            ids.bind(enc, index: 2)
            var cnt = UInt32(count), experts = UInt32(streamer.totalExperts)
            enc.setBytes(&cnt, length: 4, index: 3)
            enc.setBytes(&experts, length: 4, index: 4)
            enc.dispatchCheckedThreads(
                MTLSize(width: count, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(resPSO.effectiveMaxThreadsPerThreadgroup, count), height: 1, depth: 1),
                pipeline: resPSO)
            enc.memoryBarrier(scope: .buffers)
            residentIds = ids
        }
        let v = pipe.reserve()
        ensurePLEWaited()
        openEnc = nil
        enc.endEncoding()
        cb.encodeSignalEvent(pipe.event, value: v.ready)
        cb.commit()
        cbs.append(cb)

        let xSlice = routedSrc.slice(byteOffset: 0, count: T * H, dtype: .f32)
        let actSlice = s.act32.slice(byteOffset: 0, count: count * I, dtype: .f32)
        let guSlice = s.gu32.slice(byteOffset: 0, count: count * 2 * I, dtype: .f32)
        let wtsSlice = s.wRoute.slice(byteOffset: 0, count: count, dtype: .f32)
        let shSlice = s.sh.slice(byteOffset: 0, count: T * H, dtype: .f32)
        let gateSlice = s.sg.slice(byteOffset: 0, count: T, dtype: .f32)
        let dn32Slice = s.dnAcc.slice(byteOffset: 0, count: count * H, dtype: .f32)
        var shEncoded = false

        if let resIds = residentIds {
            guard let (resCB, resEnc) = hal.beginUnretained(.serial) else {
                throw QWEngineDriverError.state("cold event resident cmdbuffer")
            }
            var resOpen = true
            defer { if resOpen { resEnc.endEncoding() } }
            try encodeSharedDown(resEnc, m: m, s: s, rows: T, fuseSh: fuseSh, barrierNeeded: false)
            shEncoded = true
            try encodeDecodeRouted(
                resEnc, m: m, coldGU: coldGU, coldDown: coldDown,
                xSlice: xSlice, idsSlice: resIds, actSlice: actSlice, guSlice: guSlice,
                wtsSlice: wtsSlice, shSlice: shSlice, gateSlice: gateSlice, dn32Slice: dn32Slice,
                rows: T, filter: .residentOnly, barrierNeeded: false)
            if ColdEventPipeline.bridgeEnabled {
                resEnc.setComputePipelineState(try hal.pipeline("qwg_cold_event_bridge"))
                resEnc.setBuffer(pipe.bridgeTick, offset: 0, index: 0)
                var iters = pipe.bridgeIters
                resEnc.setBytes(&iters, length: 4, index: 1)
                resEnc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                resOpen = false
                hal.end(resCB, resEnc)
                pipe.bridgeCBs.append(resCB)
            } else {
                resOpen = false
                hal.end(resCB, resEnc)
            }
            cbs.append(resCB)
        } else if ColdEventPipeline.bridgeEnabled, let (bridgeCB, bridgeEnc) = hal.beginUnretained(.serial) {
            bridgeEnc.setComputePipelineState(try hal.pipeline("qwg_cold_event_bridge"))
            bridgeEnc.setBuffer(pipe.bridgeTick, offset: 0, index: 0)
            var iters = pipe.bridgeIters
            bridgeEnc.setBytes(&iters, length: 4, index: 1)
            bridgeEnc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1),
                                      threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
            hal.end(bridgeCB, bridgeEnc)
            cbs.append(bridgeCB)
            pipe.bridgeCBs.append(bridgeCB)
        }

        guard let nextPair = hal.beginUnretained(.concurrent, waitingFor: pipe.event, value: v.done) else {
            throw QWEngineDriverError.state("cold event next cmdbuffer")
        }
        let ptrs = SendablePointers(
            idxPtr: s.idx.region.buffer.contents().advanced(by: s.idx.region.base + s.idx.offset),
            listPtr: pipe.promoList.contents().assumingMemoryBound(to: UInt32.self))
        let cap = pipe.promoCapacity
        pipe.enqueue(
            ready: v.ready,
            onAbort: {
                ptrs.listPtr[0] = 0
                let ids = ptrs.idxPtr.assumingMemoryBound(to: UInt32.self)
                for i in 0..<count { ids[i] = 0xFFFF_FFFF }
            }
        ) {
            let ids = ptrs.idxPtr.assumingMemoryBound(to: UInt32.self)
            let prep = try streamer.prepareSpan(idxPtr: ids, startRow: 0, totalRows: T, routes: K)
            guard prep.nextRow == T, prep.promotions.count <= cap else {
                throw QWEngineDriverError.state("cold event span did not fit staging")
            }
            let t0 = Date()
            if prep.stagedCount > 0 {
                try streamer.executeBatch(guBatch: prep.guBatch, downBatch: prep.downBatch)
            }
            for (i, p) in prep.promotions.enumerated() {
                ptrs.listPtr[1 + 2 * i] = UInt32(p.staging)
                ptrs.listPtr[2 + 2 * i] = UInt32(p.bank)
            }
            ptrs.listPtr[0] = UInt32(prep.promotions.count)
            streamer.commitPromotion(prep.transaction, recordPendingPromotions: false)
            pipe.addStats(ioUs: Date().timeIntervalSince(t0) * 1e6, staged: prep.stagedCount)
            return prep.stagedCount > 0
        }

        cb = nextPair.0
        enc = nextPair.1
        openEnc = enc
        if !shEncoded {
            try encodeSharedDown(enc, m: m, s: s, rows: T, fuseSh: fuseSh, barrierNeeded: true)
            enc.memoryBarrier(scope: .buffers)
        }
        let idsSlice = s.idx.slice(byteOffset: 0, count: count)
        try encodeDecodeRouted(
            enc, m: m, coldGU: coldGU, coldDown: coldDown,
            xSlice: xSlice, idsSlice: idsSlice, actSlice: actSlice, guSlice: guSlice,
            wtsSlice: wtsSlice, shSlice: shSlice, gateSlice: gateSlice, dn32Slice: dn32Slice,
            rows: T, filter: shEncoded ? .coldOnly : .all, barrierNeeded: true)
        enc.memoryBarrier(scope: .buffers)
        // `qwg_moe_promote_copy` writes only `gateUp`/`down`, disjoint from `reduceCombine` inputs/outputs.
        try encodeEventPromotions(pipe: pipe, m: m, streamer: streamer, coldGU: coldGU, coldDown: coldDown, trailingBarrier: false)
        try QWGemm.encodeMoEDownReduceCombineF32(
            enc, hal: hal, dnAcc: dn32Slice, invPerm: nil,
            weights: wtsSlice, shared: shSlice, gate: gateSlice,
            out: out, hidden: H, routes: K, tokens: T, out16: nil, skipOut32: false)
        enc.memoryBarrier(scope: .buffers)
    }

    private func encodeEventPromotions(
        pipe: ColdEventPipeline,
        m: FNGPUMoE,
        streamer: QWEngineDriver.ColdExpertStreamer,
        coldGU: QWWeightView,
        coldDown: QWWeightView,
        trailingBarrier: Bool = true
    ) throws {
        enc.setComputePipelineState(try hal.pipeline("qwg_moe_promote_copy"))
        for (src, dst, bytes) in [(coldGU.blocks, m.gateUp.blocks, streamer.guExpertBytes),
                                  (coldDown.blocks, m.down.blocks, streamer.downExpertBytes)] {
            src.bind(enc, index: 0)
            dst.bind(enc, index: 1)
            enc.setBuffer(pipe.promoList, offset: 0, index: 2)
            var vec = UInt32(bytes / 16)
            enc.setBytes(&vec, length: 4, index: 3)
            enc.dispatchThreads(MTLSize(width: min(Int(vec), 65_536), height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        if trailingBarrier { enc.memoryBarrier(scope: .buffers) }
    }

    private func encodeColdDecodeSync(
        m: FNGPUMoE,
        streamer: QWEngineDriver.ColdExpertStreamer,
        coldGU: QWWeightView,
        coldDown: QWWeightView,
        s: FNGPUScratch,
        routedSrc: QWTensorValue,
        out: QWTensorValue,
        rows T: Int,
        fuseSh: Bool
    ) throws {
        let H = s.hidden, K = m.topK, I = m.intermediate
        var shEncoded = false
        var startRow = 0
        while startRow < T {
            ensurePLEWaited()
            let curCB = cb
            openEnc = nil
            hal.end(curCB, enc)
            cbs.append(curCB)
            curCB.waitUntilCompleted()
            if curCB.error != nil || curCB.status != .completed {
                throw hal.annotatedCommandBufferError(curCB, context: "fn-cold-route-sync")
            }
            let idxPtr = s.idx.region.buffer.contents()
                .advanced(by: s.idx.region.base + s.idx.offset)
                .assumingMemoryBound(to: UInt32.self)
            let prep = try streamer.prepareSpan(idxPtr: idxPtr, startRow: startRow, totalRows: T, routes: K)
            let nextRow = prep.nextRow
            guard nextRow > startRow else {
                throw QWEngineDriverError.state("cold decode span made no progress at row \(startRow)")
            }
            let spanRows = nextRow - startRow
            let spanPairs = spanRows * K
            let xSlice = routedSrc.slice(byteOffset: startRow * H * 4, count: spanRows * H, dtype: .f32)
            let idsSlice = s.idx.slice(byteOffset: startRow * K * 4, count: spanPairs)
            let actSlice = s.act32.slice(byteOffset: startRow * K * I * 4, count: spanPairs * I, dtype: .f32)
            let guSlice = s.gu32.slice(byteOffset: startRow * K * 2 * I * 4, count: spanPairs * 2 * I, dtype: .f32)
            let wtsSlice = s.wRoute.slice(byteOffset: startRow * K * 4, count: spanPairs, dtype: .f32)
            let shSlice = s.sh.slice(byteOffset: startRow * H * 4, count: spanRows * H, dtype: .f32)
            let gateSlice = s.sg.slice(byteOffset: startRow * 4, count: spanRows, dtype: .f32)
            let dn32Slice = s.dnAcc.slice(byteOffset: startRow * K * H * 4, count: spanPairs * H, dtype: .f32)

            var overlapped = false
            if prep.stagedCount > 0 {
                guard let (resCB, resEnc) = hal.beginUnretained(.serial) else {
                    throw QWEngineDriverError.state("fn-cold-res-sync")
                }
                if !shEncoded {
                    try encodeSharedDown(resEnc, m: m, s: s, rows: T, fuseSh: fuseSh, barrierNeeded: false)
                    shEncoded = true
                }
                try encodeDecodeRouted(
                    resEnc, m: m, coldGU: coldGU, coldDown: coldDown,
                    xSlice: xSlice, idsSlice: idsSlice, actSlice: actSlice, guSlice: guSlice,
                    wtsSlice: wtsSlice, shSlice: shSlice, gateSlice: gateSlice, dn32Slice: dn32Slice,
                    rows: spanRows, filter: .residentOnly, barrierNeeded: false)
                hal.end(resCB, resEnc)
                cbs.append(resCB)
                overlapped = true

                let t0 = Date()
                try streamer.executeBatch(guBatch: prep.guBatch, downBatch: prep.downBatch)
                coldIOUs += Date().timeIntervalSince(t0) * 1e6
                coldStaged += prep.stagedCount
            }
            streamer.commitPromotion(prep.transaction)
            guard let nextPair = hal.beginUnretained(.concurrent) else {
                throw QWEngineDriverError.state("fn-cold-next-sync")
            }
            cb = nextPair.0; enc = nextPair.1; openEnc = enc
            if !shEncoded {
                try encodeSharedDown(enc, m: m, s: s, rows: T, fuseSh: fuseSh, barrierNeeded: true)
                enc.memoryBarrier(scope: .buffers)
                shEncoded = true
            }
            if !overlapped || prep.stagedCount > 0 {
                try encodeDecodeRouted(
                    enc, m: m, coldGU: coldGU, coldDown: coldDown,
                    xSlice: xSlice, idsSlice: idsSlice, actSlice: actSlice, guSlice: guSlice,
                    wtsSlice: wtsSlice, shSlice: shSlice, gateSlice: gateSlice, dn32Slice: dn32Slice,
                    rows: spanRows, filter: overlapped ? .coldOnly : .all, barrierNeeded: true)
                enc.memoryBarrier(scope: .buffers)
            }
            if prep.stagedCount > 0 {
                try encodeSyncPromotions(m: m, streamer: streamer, coldGU: coldGU, coldDown: coldDown)
            }
            startRow = nextRow
        }
        try QWGemm.encodeMoEDownReduceCombineF32(
            enc, hal: hal, dnAcc: s.dnAcc.slice(byteOffset: 0, count: T * K * H, dtype: .f32), invPerm: nil,
            weights: s.wRoute.slice(byteOffset: 0, count: T * K, dtype: .f32),
            shared: s.sh.slice(byteOffset: 0, count: T * H, dtype: .f32),
            gate: s.sg.slice(byteOffset: 0, count: T, dtype: .f32),
            out: out, hidden: H, routes: K, tokens: T, out16: nil, skipOut32: false)
        enc.memoryBarrier(scope: .buffers)
    }

    private func encodeSyncPromotions(
        m: FNGPUMoE,
        streamer: QWEngineDriver.ColdExpertStreamer,
        coldGU: QWWeightView,
        coldDown: QWWeightView
    ) throws {
        guard !streamer.pendingPromotions.isEmpty else { return }
        defer { streamer.pendingPromotions.removeAll(keepingCapacity: true) }
        enc.memoryBarrier(scope: .buffers)
        let guBytes = streamer.guExpertBytes
        let dnBytes = streamer.downExpertBytes
        func slice(_ base: QWTensorValue, byteOffset: Int, bytes: Int) -> QWTensorValue {
            QWTensorValue(region: base.region, offset: base.offset + byteOffset,
                          shape: QWTensorShape([bytes / 2], .f16))
        }
        for (staging, bank) in streamer.pendingPromotions {
            try QWVerifyWindow.encodeCopy(
                enc, hal: hal,
                source: slice(coldGU.blocks, byteOffset: staging * guBytes, bytes: guBytes),
                destination: slice(m.gateUp.blocks, byteOffset: bank * guBytes, bytes: guBytes))
            try QWVerifyWindow.encodeCopy(
                enc, hal: hal,
                source: slice(coldDown.blocks, byteOffset: staging * dnBytes, bytes: dnBytes),
                destination: slice(m.down.blocks, byteOffset: bank * dnBytes, bytes: dnBytes))
        }
        enc.memoryBarrier(scope: .buffers)
    }

    // MARK: - Grouped Prefill (T > 8)

    private func encodeColdPrefill(
        m: FNGPUMoE,
        streamer: QWEngineDriver.ColdExpertStreamer,
        coldGU: QWWeightView,
        coldDown: QWWeightView,
        s: FNGPUScratch,
        mixed: QWTensorValue,
        out: QWTensorValue,
        rows T: Int
    ) throws {
        let H = s.hidden, E = m.experts, K = m.topK, ISh = m.sharedIntermediate
        let xe16 = s.naxX16.slice(byteOffset: 0, count: T * H, dtype: .f16)
        let precastReady = T >= 64 && hal.caps.supportsSimdgroupMMA && H % 64 == 0
        if !precastReady {
            let src32 = hal.weightBasis.rotatesActivations ? s.rot32 : mixed
            try QWGemm.encodeCast(enc, hal: hal, x32: src32, y16: xe16, count: T * H)
            enc.memoryBarrier(scope: .buffers)
        }
        try QWGemm.encodeFnRouterGemm(enc, hal: hal, weight: m.gateAndSharedBF16, x: mixed, y: s.logits,
                                      rows: T, n: E, k: H,
                                      shGateWeight: ISh > 0 ? m.sharedGateScalar : nil,
                                      shGateOut: ISh > 0 ? s.sg : nil,
                                      exactFP32: m.exactFP32Router)
        enc.memoryBarrier(scope: .buffers)
        try QWGemm.encodeFnMoeRoute(enc, hal: hal, logits: s.logits, idx: s.idx, wts: s.wRoute,
                                    rows: T, experts: E, topK: K, normTopK: true)
        enc.memoryBarrier(scope: .buffers)

        var shEncoded = false
        let encodeSharedOnce: (any MTLComputeCommandEncoder, Bool) throws -> Void = { targetEnc, useBarrier in
            guard !shEncoded, ISh > 0 else { return }
            shEncoded = true
            let shSrc = self.hal.weightBasis.rotatesActivations ? s.rot32 : mixed
            let shAct16 = (s.naxX16.shape.elementCount >= T * (H + ISh)
                && QWMoEOperator.canUseNaxDenseProj(hal: self.hal, weight: m.sharedDown, rows: T,
                                                    maxTileWidth: s.width, minNaxRows: 9))
                ? s.naxX16.slice(byteOffset: T * H * 2, count: T * ISh, dtype: .f16) : nil
            let shYScratch = s.gu.shape.elementCount >= T * 2 * ISh
                ? s.gu.slice(byteOffset: 0, count: T * 2 * ISh, dtype: .f16) : s.naxY16
            try QWGemm.encodeDenseProjF32(targetEnc, hal: self.hal, weight: m.sharedGateUp, x: shSrc, y: s.guSh32,
                                          naxX16: xe16, naxY16: shYScratch, maxTileWidth: s.width,
                                          rows: T, x16Precast: xe16, minNaxRows: 9)
            if useBarrier { targetEnc.memoryBarrier(scope: .buffers) }
            try QWGemm.encodeSiluMulF32(targetEnc, hal: self.hal, gu: s.guSh32, act: s.actSh32,
                                        rows: T, intermediate: ISh, act16: shAct16)
            if useBarrier { targetEnc.memoryBarrier(scope: .buffers) }
            try QWGemm.encodeDenseProjF32(targetEnc, hal: self.hal, weight: m.sharedDown, x: s.actSh32, y: s.sh,
                                          naxX16: shAct16 ?? shYScratch, naxY16: shYScratch,
                                          maxTileWidth: shAct16 != nil ? s.width : 0,
                                          rows: T, x16Precast: shAct16, minNaxRows: 9)
            if useBarrier { targetEnc.memoryBarrier(scope: .buffers) }
        }

        if streamer.canMapWholeSpan(isVerifyWindow: false),
           let slotMap = streamer.attachGPUSlotMap(device: hal.device) {
            try encodeColdPrefillMapped(
                m: m, streamer: streamer, slotMap: slotMap, coldGU: coldGU, coldDown: coldDown,
                s: s, xe16: xe16, out: out, rows: T, encodeSharedOnce: encodeSharedOnce)
            return
        }
        try encodeColdPrefillSpans(
            m: m, streamer: streamer, coldGU: coldGU, coldDown: coldDown,
            s: s, xe16: xe16, out: out, rows: T, encodeSharedOnce: encodeSharedOnce)
    }

    private func encodeColdPrefillMapped(
        m: FNGPUMoE,
        streamer: QWEngineDriver.ColdExpertStreamer,
        slotMap: any MTLBuffer,
        coldGU: QWWeightView,
        coldDown: QWWeightView,
        s: FNGPUScratch,
        xe16: QWTensorValue,
        out: QWTensorValue,
        rows T: Int,
        encodeSharedOnce: (any MTLComputeCommandEncoder, Bool) throws -> Void
    ) throws {
        let H = s.hidden, E = m.experts, K = m.topK, I = m.intermediate, count = T * K
        if (spanMapIds?.length ?? 0) < 4 * count {
            guard let buf = hal.device.makeBuffer(length: 4 * count, options: .storageModeShared) else {
                throw QWEngineDriverError.state("fn span map id buffer")
            }
            spanMapIds = buf
        }
        let mapBuf = spanMapIds!
        let mapped = QWTensorValue(region: QWMRegion(buffer: mapBuf, base: 0, length: mapBuf.length),
                                   offset: 0, shape: QWTensorShape([count], .i32))
        try QWGemm.encodeMoESpanIds(enc, hal: hal, ids: s.idx, slotMap: slotMap, out: mapped,
                                    count: count, experts: streamer.totalExperts,
                                    residentExperts: streamer.residentExperts)
        ensurePLEWaited()
        let curCB = cb
        openEnc = nil
        hal.end(curCB, enc)
        cbs.append(curCB)

        let tilePlan = QWGemm.MoETilePlan(experts: E, pairs: count, gateUpRows: 2 * I, downRows: H)
        let dnAcc16 = s.dnAcc.slice(byteOffset: 0, count: count * H, dtype: .f16)
        guard let (resCB, resEnc0) = hal.beginUnretained(.serial) else {
            throw QWEngineDriverError.state("fn span map resident cb")
        }
        var resEnc = resEnc0
        var resOpen = true
        defer { if resOpen { resEnc.endEncoding() } }
        try encodeSharedOnce(resEnc, false)
        try QWGemm.encodeMoEGroupPairsF32(resEnc, hal: hal, ids: mapped, expertOff: s.expOff,
                                          sortedPairIdx: s.sortedPair, sortedTok: s.sortedTok,
                                          experts: E, totalPairs: count, routes: K,
                                          invPerm: s.invPerm, tileE: s.tileE, tileR: s.tileR,
                                          tileCount: s.tileCount, tilePlan: tilePlan)
        try hal.rotateEncoder(resCB, &resEnc)
        try QWGemm.encodeMoEGateUpNax(resEnc, hal: hal, xe: xe16, bank: m.gateUp, expertOff: s.expOff,
                                      tileE: s.tileE, tileR: s.tileR, tileCount: s.tileCount,
                                      gu16: s.gu, rowsPerExpert: 2 * I, tilePlan: tilePlan,
                                      sortedTok: s.sortedTok, coldBank: coldGU, tileFilter: .residentOnly)
        try QWGemm.encodeSiluMulSplitF16(resEnc, hal: hal, gu: s.gu, outHi: s.dnHi, outLo: s.dnHi,
                                         rows: count, intermediate: I)
        try QWGemm.encodeMoENaxSplitF32(resEnc, hal: hal, xHi: s.dnHi, xLo: s.dnHi, bank: m.down,
                                        expertOff: s.expOff, tileE: s.tileE, tileR: s.tileR,
                                        tileCount: s.tileCount, y32: dnAcc16, rowsPerExpert: H,
                                        tilePlan: tilePlan, coldBank: coldDown, tileFilter: .residentOnly)
        resOpen = false
        hal.end(resCB, resEnc)
        cbs.append(resCB)

        curCB.waitUntilCompleted()
        if curCB.error != nil || curCB.status != .completed {
            throw hal.annotatedCommandBufferError(curCB, context: "fn-cold-prefill-route")
        }
        let idxPtr = s.idx.region.buffer.contents()
            .advanced(by: s.idx.region.base + s.idx.offset)
            .assumingMemoryBound(to: UInt32.self)
        let prep = try streamer.prepareSpanMapped(
            ids: idxPtr, mapped: mapBuf.contents().assumingMemoryBound(to: Int32.self), count: count)
        if prep.stagedCount > 0 {
            let t0 = Date()
            guard let (guCB, guEnc) = hal.beginUnretained(.serial) else {
                throw QWEngineDriverError.state("fn span map cold gu cb")
            }
            var guOpen = true
            defer { if guOpen { guEnc.endEncoding() } }
            try QWGemm.encodeMoEGateUpNax(guEnc, hal: hal, xe: xe16, bank: m.gateUp, expertOff: s.expOff,
                                          tileE: s.tileE, tileR: s.tileR, tileCount: s.tileCount,
                                          gu16: s.gu, rowsPerExpert: 2 * I, tilePlan: tilePlan,
                                          sortedTok: s.sortedTok, coldBank: coldGU, tileFilter: .coldOnly)
            guOpen = false
            guEnc.endEncoding()
            let guBox = CommittedCBBox(guCB)
            defer { if guBox.committed { cbs.append(guBox.cb) } }
            try streamer.executeTwoPhaseBatch(guBatch: prep.guBatch, downBatch: prep.downBatch,
                                              onGateUpLoaded: { guBox.commit() })
            coldIOUs += Date().timeIntervalSince(t0) * 1e6
            coldStaged += prep.stagedCount
        }
        streamer.commitPromotion(prep.transaction)
        guard let nextPair = hal.beginUnretained(.concurrent) else {
            throw QWEngineDriverError.state("fn span map next cb")
        }
        cb = nextPair.0; enc = nextPair.1; openEnc = enc
        if prep.stagedCount > 0 {
            try QWGemm.encodeSiluMulSplitF16(enc, hal: hal, gu: s.gu, outHi: s.dnHi, outLo: s.dnHi,
                                             rows: count, intermediate: I)
            enc.memoryBarrier(scope: .buffers)
            try QWGemm.encodeMoENaxSplitF32(enc, hal: hal, xHi: s.dnHi, xLo: s.dnHi, bank: m.down,
                                            expertOff: s.expOff, tileE: s.tileE, tileR: s.tileR,
                                            tileCount: s.tileCount, y32: dnAcc16, rowsPerExpert: H,
                                            tilePlan: tilePlan, coldBank: coldDown, tileFilter: .coldOnly)
            enc.memoryBarrier(scope: .buffers)
        }
        try QWGemm.encodeMoEDownReduceCombineF32(enc, hal: hal, dnAcc: dnAcc16, invPerm: s.invPerm,
                                                 weights: s.wRoute, shared: s.sh, gate: s.sg,
                                                 out: out, hidden: H, routes: K, tokens: T,
                                                 out16: nil, skipOut32: false)
        enc.memoryBarrier(scope: .buffers)
        if prep.stagedCount > 0 {
            try encodeSyncPromotions(m: m, streamer: streamer, coldGU: coldGU, coldDown: coldDown)
        }
    }

    private func encodeColdPrefillSpans(
        m: FNGPUMoE,
        streamer: QWEngineDriver.ColdExpertStreamer,
        coldGU: QWWeightView,
        coldDown: QWWeightView,
        s: FNGPUScratch,
        xe16: QWTensorValue,
        out: QWTensorValue,
        rows T: Int,
        encodeSharedOnce: (any MTLComputeCommandEncoder, Bool) throws -> Void
    ) throws {
        let H = s.hidden, E = m.experts, K = m.topK, I = m.intermediate
        var startRow = 0
        while startRow < T {
            ensurePLEWaited()
            let curCB = cb
            openEnc = nil
            hal.end(curCB, enc)
            cbs.append(curCB)
            curCB.waitUntilCompleted()
            if curCB.error != nil || curCB.status != .completed {
                throw hal.annotatedCommandBufferError(curCB, context: "fn-cold-prefill-span")
            }
            let idxPtr = s.idx.region.buffer.contents()
                .advanced(by: s.idx.region.base + s.idx.offset)
                .assumingMemoryBound(to: UInt32.self)
            let prep = try streamer.prepareSpan(idxPtr: idxPtr, startRow: startRow, totalRows: T, routes: K)
            let nextRow = prep.nextRow
            guard nextRow > startRow else {
                throw QWEngineDriverError.state("cold prefill span made no progress at row \(startRow)")
            }
            let sr = nextRow - startRow
            let sp = sr * K
            let tilePlan = QWGemm.MoETilePlan(experts: E, pairs: sp, gateUpRows: 2 * I, downRows: H)
            let xSpan = xe16.slice(byteOffset: startRow * H * 2, count: sr * H, dtype: .f16)
            let idsSpan = s.idx.slice(byteOffset: startRow * K * 4, count: sp)
            let invSpan = s.invPerm.slice(byteOffset: 0, count: sp)
            let guSpan = s.gu.slice(byteOffset: 0, count: sp * 2 * I, dtype: .f16)
            let dnHiSpan = s.dnHi.slice(byteOffset: 0, count: sp * I, dtype: .f16)
            let dnAccSpan = s.dnAcc.slice(byteOffset: 0, count: sp * H, dtype: .f16)

            var overlapped = false
            if prep.stagedCount > 0 {
                guard let (resCB, resEnc0) = hal.beginUnretained(.serial) else {
                    throw QWEngineDriverError.state("fn-cold-span-res")
                }
                var resEnc = resEnc0
                try encodeSharedOnce(resEnc, false)
                try QWGemm.encodeMoEGroupPairsF32(resEnc, hal: hal, ids: idsSpan, expertOff: s.expOff,
                                                  sortedPairIdx: s.sortedPair, sortedTok: s.sortedTok,
                                                  experts: E, totalPairs: sp, routes: K,
                                                  invPerm: invSpan, tileE: s.tileE, tileR: s.tileR,
                                                  tileCount: s.tileCount, tilePlan: tilePlan)
                try hal.rotateEncoder(resCB, &resEnc)
                try QWGemm.encodeMoEGateUpNax(resEnc, hal: hal, xe: xSpan, bank: m.gateUp, expertOff: s.expOff,
                                              tileE: s.tileE, tileR: s.tileR, tileCount: s.tileCount,
                                              gu16: guSpan, rowsPerExpert: 2 * I, tilePlan: tilePlan,
                                              sortedTok: s.sortedTok, coldBank: coldGU, tileFilter: .residentOnly)
                try QWGemm.encodeSiluMulSplitF16(resEnc, hal: hal, gu: guSpan, outHi: dnHiSpan, outLo: dnHiSpan,
                                                 rows: sp, intermediate: I)
                try QWGemm.encodeMoENaxSplitF32(resEnc, hal: hal, xHi: dnHiSpan, xLo: dnHiSpan, bank: m.down,
                                                expertOff: s.expOff, tileE: s.tileE, tileR: s.tileR,
                                                tileCount: s.tileCount, y32: dnAccSpan, rowsPerExpert: H,
                                                tilePlan: tilePlan, coldBank: coldDown, tileFilter: .residentOnly)
                hal.end(resCB, resEnc)
                cbs.append(resCB)
                overlapped = true

                let t0 = Date()
                guard let (guCB, guEnc) = hal.beginUnretained(.serial) else {
                    throw QWEngineDriverError.state("fn-cold-span-gu")
                }
                try QWGemm.encodeMoEGateUpNax(guEnc, hal: hal, xe: xSpan, bank: m.gateUp, expertOff: s.expOff,
                                              tileE: s.tileE, tileR: s.tileR, tileCount: s.tileCount,
                                              gu16: guSpan, rowsPerExpert: 2 * I, tilePlan: tilePlan,
                                              sortedTok: s.sortedTok, coldBank: coldGU, tileFilter: .coldOnly)
                guEnc.endEncoding()
                let guBox = CommittedCBBox(guCB)
                defer { if guBox.committed { cbs.append(guBox.cb) } }
                try streamer.executeTwoPhaseBatch(guBatch: prep.guBatch, downBatch: prep.downBatch,
                                                  onGateUpLoaded: { guBox.commit() })
                coldIOUs += Date().timeIntervalSince(t0) * 1e6
                coldStaged += prep.stagedCount
            }
            streamer.commitPromotion(prep.transaction)
            guard let nextPair = hal.beginUnretained(.concurrent) else {
                throw QWEngineDriverError.state("fn-cold-span-next")
            }
            cb = nextPair.0; enc = nextPair.1; openEnc = enc
            if !overlapped {
                try encodeSharedOnce(enc, true)
                try QWGemm.encodeMoEGroupPairsF32(enc, hal: hal, ids: idsSpan, expertOff: s.expOff,
                                                  sortedPairIdx: s.sortedPair, sortedTok: s.sortedTok,
                                                  experts: E, totalPairs: sp, routes: K,
                                                  invPerm: invSpan, tileE: s.tileE, tileR: s.tileR,
                                                  tileCount: s.tileCount, tilePlan: tilePlan)
                try hal.rotateEncoder(cb, &enc)
                openEnc = enc
                try QWGemm.encodeMoEGateUpNax(enc, hal: hal, xe: xSpan, bank: m.gateUp, expertOff: s.expOff,
                                              tileE: s.tileE, tileR: s.tileR, tileCount: s.tileCount,
                                              gu16: guSpan, rowsPerExpert: 2 * I, tilePlan: tilePlan,
                                              sortedTok: s.sortedTok, coldBank: coldGU)
                enc.memoryBarrier(scope: .buffers)
            }
            if !overlapped || prep.stagedCount > 0 {
                try QWGemm.encodeSiluMulSplitF16(enc, hal: hal, gu: guSpan, outHi: dnHiSpan, outLo: dnHiSpan,
                                                 rows: sp, intermediate: I)
                enc.memoryBarrier(scope: .buffers)
                try QWGemm.encodeMoENaxSplitF32(enc, hal: hal, xHi: dnHiSpan, xLo: dnHiSpan, bank: m.down,
                                                expertOff: s.expOff, tileE: s.tileE, tileR: s.tileR,
                                                tileCount: s.tileCount, y32: dnAccSpan, rowsPerExpert: H,
                                                tilePlan: tilePlan, coldBank: coldDown,
                                                tileFilter: overlapped ? .coldOnly : .all)
                enc.memoryBarrier(scope: .buffers)
            }
            let wtsSpan = s.wRoute.slice(byteOffset: startRow * K * 4, count: sp, dtype: .f32)
            let shSpan = s.sh.slice(byteOffset: startRow * H * 4, count: sr * H, dtype: .f32)
            let gateSpan = s.sg.slice(byteOffset: startRow * 4, count: sr, dtype: .f32)
            let outSpan = out.slice(byteOffset: startRow * H * 4, count: sr * H, dtype: .f32)
            try QWGemm.encodeMoEDownReduceCombineF32(enc, hal: hal, dnAcc: dnAccSpan, invPerm: invSpan,
                                                     weights: wtsSpan, shared: shSpan, gate: gateSpan,
                                                     out: outSpan, hidden: H, routes: K, tokens: sr,
                                                     out16: nil, skipOut32: false)
            enc.memoryBarrier(scope: .buffers)
            if prep.stagedCount > 0 {
                try encodeSyncPromotions(m: m, streamer: streamer, coldGU: coldGU, coldDown: coldDown)
            }
            startRow = nextRow
        }
    }
}
