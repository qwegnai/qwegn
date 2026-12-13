import Foundation
import Metal
import QWAlloc
import QWGEMM
import QWGDN
import QWHAL
import QWHead
import QWMTP
import QWAttn
import QWHyperPLE

/// Chains decoder layers token by token: GDN and PLE state, and per-attention-layer KV/index caches, persist across
/// calls. Early submissions overlap CPU encoding with GPU execution. `history` is the whole token sequence so far.
public final class FNGPUDecodeStack {
    public struct Slot {
        public let weights: FNGPULayerWeights
        public let scratch: FNGPUScratch          // T = 1
        public let attn: FNGPUAttnDecodeState?    // non-nil for full-attention layers
        public let ple: FNNgramEmbedding?         // host n-gram rows
        public init(weights: FNGPULayerWeights, scratch: FNGPUScratch, attn: FNGPUAttnDecodeState?, ple: FNNgramEmbedding?) {
            self.weights = weights; self.scratch = scratch; self.attn = attn; self.ple = ple
        }
    }

    /// How a step's input stream is staged: host slice or on-device bf16 gather driven by `head.token` or `tokensBuf`.
    enum StreamStage {
        case host([Float])
        case gathered(FNGPUEmbedTable)
        case gatheredPrewritten(FNGPUEmbedTable)
    }

    struct GPUPLEHashTables {
        let multipliers: QWTensorValue
        let headSizes: QWTensorValue
        let headOffsets: QWTensorValue
        let ngram: Int
        let headsPerNgram: Int
        let eos: Int64
    }

    public let slots: [Slot]
    public let width: Int
    let rows: Int
    let arena: QWArena, ctx: FNGPUContext
    let streamA: QWTensorValue, streamB: QWTensorValue, tokensBuf: QWTensorValue
    let pleTargets: [(ple: FNNgramEmbedding, addr: Int)]
    let gpuPLE: (table: FNGPUPLETable, embeddings: [FNNgramEmbedding], headCount: Int,
                 rowIds: QWTensorValue, dstOffsets: QWTensorValue, hash: GPUPLEHashTables?)?
    let cuts: [Int]
    let steps: [[Step]]
    public private(set) var lastStreamTensor: QWTensorValue
    private var batchPositionsScratch: [Int] = []

    /// True when the stack can verify on-device with zero host PLE staging (resident GPU PLE or no PLE).
    public var supportsOnDeviceVerify: Bool {
        pleTargets.isEmpty || gpuPLE?.hash != nil
    }

    public init(arena: QWArena, ctx: FNGPUContext, slots: [Slot], hidden: Int, hc: Int,
                rows: Int = 1, gpuPLETable: FNGPUPLETable? = nil) throws {
        self.arena = arena; self.ctx = ctx; self.slots = slots
        self.width = hc * hidden
        self.rows = rows
        let act = arena.activationsRegion()
        streamA = try act.allocate(QWTensorShape([rows * width], .f32))
        streamB = try act.allocate(QWTensorShape([rows * width], .f32))
        tokensBuf = try act.allocate(QWTensorShape([rows], .i32))
        lastStreamTensor = streamA
        pleTargets = slots.compactMap { slot in
            guard let e = slot.ple, slot.weights.ple != nil else { return nil }
            let ptr = arena.cpuPointer(of: slot.scratch.pleEmbed).assumingMemoryBound(to: Float.self)
            return (e, Int(bitPattern: ptr))
        }
        let pleSlots = slots.compactMap { slot -> (FNNgramEmbedding, QWTensorValue)? in
            guard let e = slot.ple, slot.weights.ple != nil else { return nil }
            return (e, slot.scratch.pleEmbed)
        }
        if let table = gpuPLETable, let first = pleSlots.first {
            let hcNgram = first.0.heads.sizes.count
            let uniform = hcNgram > 0 && pleSlots.allSatisfy {
                $0.0.heads.sizes.count == hcNgram && $0.0.rows.headDim == table.headDim
                    && $0.1.region.buffer === act.region.buffer
            }
            if uniform {
                let rowIds = try act.allocate(QWTensorShape([pleSlots.count * rows * hcNgram], .i32))
                let dstOffsets = try act.allocate(QWTensorShape([pleSlots.count * 2], .i32))
                let wordOffs = pleSlots.map {
                    Self.pleTargetWordOffset(regionBase: $0.1.region.base, actBase: act.region.base, tensorOffset: $0.1.offset)
                }
                arena.write(dstOffsets, from: wordOffs)
                let ng = first.0.ngram, hpn = first.0.headsPerNgram, eos = first.0.eos
                let hashUniform = (2...5).contains(ng) && pleSlots.allSatisfy {
                    $0.0.ngram == ng && $0.0.headsPerNgram == hpn && $0.0.eos == eos
                        && $0.0.multipliers.count == ng
                        && $0.0.heads.sizes.count == hcNgram && $0.0.heads.offsets.count == hcNgram
                }
                let hashTables: GPUPLEHashTables?
                if hashUniform {
                    let multBuf = try act.allocate(QWTensorShape([pleSlots.count * ng * 2], .i32))
                    let sizeBuf = try act.allocate(QWTensorShape([pleSlots.count * hcNgram], .i32))
                    let offBuf = try act.allocate(QWTensorShape([pleSlots.count * hcNgram], .i32))
                    var mults: [Int64] = []; mults.reserveCapacity(pleSlots.count * ng)
                    var sizes: [UInt32] = []; sizes.reserveCapacity(pleSlots.count * hcNgram)
                    var offs: [UInt32] = []; offs.reserveCapacity(pleSlots.count * hcNgram)
                    for (emb, _) in pleSlots {
                        mults.append(contentsOf: emb.multipliers)
                        sizes.append(contentsOf: emb.heads.sizes.map(UInt32.init))
                        offs.append(contentsOf: emb.heads.offsets.map(UInt32.init))
                    }
                    arena.write(multBuf, from: mults)
                    arena.write(sizeBuf, from: sizes)
                    arena.write(offBuf, from: offs)
                    hashTables = GPUPLEHashTables(
                        multipliers: multBuf, headSizes: sizeBuf, headOffsets: offBuf,
                        ngram: ng, headsPerNgram: hpn, eos: eos
                    )
                } else {
                    hashTables = nil
                }
                self.gpuPLE = (table, pleSlots.map(\.0), hcNgram, rowIds, dstOffsets, hashTables)
            } else {
                self.gpuPLE = nil
            }
        } else {
            self.gpuPLE = nil
        }
        let needsHostPLECut = (self.gpuPLE == nil) && !pleTargets.isEmpty
        let c = QWLayerStackSchedule.decodeCuts(slotCount: slots.count, hasPLE: !pleTargets.isEmpty || slots.count > 8)
        self.cuts = c
        var chunkHasPLE: [Bool] = []
        for idx in 0..<(c.count - 1) {
            var hasPLE = false
            if needsHostPLECut {
                for i in c[idx]..<c[idx + 1] where slots[i].ple != nil && slots[i].weights.ple != nil {
                    hasPLE = true
                    break
                }
            }
            chunkHasPLE.append(hasPLE)
        }
        self.steps = Self.stepOrder(chunkHasPLE: chunkHasPLE)
    }

    /// Runs all slots over `activeRows ?? rows` draft-verify rows, gathering embeddings on-device from `embedTable`.
    public func forwardRows(history: [Int64], embedTable: FNGPUEmbedTable, head: FNGPUHead,
                            readStream: Bool = false, verifyAllRows: Bool = false,
                            mtp: FNGPUMTP? = nil, activeRows: Int? = nil,
                            relaxedMargin: Float = 0, relaxedRows: Int? = nil,
                            relaxedMinProb: Float = 0,
                            dflash: QWDFlashDrafter? = nil,
                            preContextUpdate: (slot: QWDFlashSessionSlot, startPosition: Int, totalCount: Int)? = nil,
                            stochasticVerify: FNGPUStochasticVerifyRequest? = nil,
                            mtpStochasticDraft: FNGPUStochasticDraftRequest? = nil,
                            skipGreedyLogits: Bool = false) throws -> (stream: [Float], token: Int) {
        let k = activeRows ?? rows
        precondition(k >= 1 && k <= rows && !history.isEmpty && history.count >= k && embedTable.hc * embedTable.hidden == width)
        precondition(!verifyAllRows || Self.supportsRollbackWindow(k),
                     "verify rows exceed the four-slot recurrent and PLE rollback ring")
        let tokPtr = arena.cpuPointer(of: tokensBuf).assumingMemoryBound(to: Int32.self)
        let startIdx = history.count - k
        for r in 0..<k {
            tokPtr[r] = Int32(history[startIdx + r])
        }
        return try runRows(history: history, stage: .gatheredPrewritten(embedTable), head: head,
                           readStream: readStream, verifyAllRows: verifyAllRows, mtp: mtp,
                           activeRows: k, relaxedMargin: relaxedMargin, relaxedRows: relaxedRows,
                           relaxedMinProb: relaxedMinProb, dflash: dflash,
                           preContextUpdate: preContextUpdate,
                           stochasticVerify: stochasticVerify,
                           mtpStochasticDraft: mtpStochasticDraft,
                           skipGreedyLogits: skipGreedyLogits)
    }

    /// Fuses DFlash proposal + on-device PLE hashing + trunk verification into pipelined command buffers.
    public func forwardRowsFusedWithDFlash(
        historyPrefix: [Int64],
        pendingToken: Int,
        draftCount: Int,
        embedTable: FNGPUEmbedTable,
        head: FNGPUHead,
        dflash: QWDFlashDrafter,
        stochasticVerify: FNGPUStochasticVerifyRequest? = nil,
        encodePropose: (_ enc: any MTLComputeCommandEncoder) throws -> Void
    ) throws {
        let k = 1 + draftCount
        precondition(supportsOnDeviceVerify && draftCount >= 1 && k <= rows && embedTable.hc * embedTable.hidden == width)
        precondition(Self.supportsRollbackWindow(k), "verify rows exceed the four-slot recurrent and PLE rollback ring")
        let pos = historyPrefix.count
        if k != rows {
            for slot in slots { slot.scratch.T = k }
        }
        defer {
            if k != rows {
                for slot in slots { slot.scratch.T = rows }
            }
        }
        let tokPtr = arena.cpuPointer(of: tokensBuf).assumingMemoryBound(to: Int32.self)
        tokPtr[0] = Int32(pendingToken)
        let prefix4: (Int64, Int64, Int64, Int64)
        if let h = gpuPLE?.hash {
            @inline(__always) func histAt(_ back: Int) -> Int64 {
                let idx = pos - 1 - back
                return idx >= 0 ? historyPrefix[idx] : h.eos
            }
            prefix4 = (histAt(0), histAt(1), histAt(2), histAt(3))
        } else {
            prefix4 = (0, 0, 0, 0)
        }
        let trace = FNGPUExecutionTrace.enabled ? FNGPUExecutionTrace() : nil
        trace?.preparedPLE()
        var cbs: [any MTLCommandBuffer] = []
        var openEnc: (any MTLComputeCommandEncoder)?
        defer {
            openEnc?.endEncoding()
            for cb in cbs where cb.status != .notEnqueued { cb.waitUntilCompleted() }
            withExtendedLifetime(arena) {}
        }
        var cur = streamA, nxt = streamB
        for c in 0..<(cuts.count - 1) {
            let lo = cuts[c], hi = cuts[c + 1]
            let encodeStart = trace?.clock
            guard let cb = ctx.hal.makeCommandBuffer(retained: false) else {
                throw NSError(domain: "FNGPUDecodeStack", code: 1, userInfo: [NSLocalizedDescriptionKey: "no command buffer"])
            }
            if c == 0 {
                let proposeDispatch: MTLDispatchType = (!dflash.config.isMLA && !dflash.config.isDSpine)
                    ? .concurrent : .serial
                guard let enc1 = cb.makeComputeCommandEncoder(dispatchType: proposeDispatch) else {
                    throw NSError(domain: "FNGPUDecodeStack", code: 1, userInfo: [NSLocalizedDescriptionKey: "no propose encoder"])
                }
                if ctx.hal.commandBufferDiagnosticsEnabled { enc1.label = "fn-dflash-propose" }
                openEnc = enc1
                try encodePropose(enc1)
                openEnc = nil
                enc1.endEncoding()
            }
            guard let enc2 = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
                throw NSError(domain: "FNGPUDecodeStack", code: 1, userInfo: [NSLocalizedDescriptionKey: "no verify encoder"])
            }
            if ctx.hal.commandBufferDiagnosticsEnabled { enc2.label = "fn-verify-fused-\(lo)..\(hi)" }
            openEnc = enc2
            if c == 0 {
                let copyPSO = try ctx.hal.pipeline("qwg_verify_copy")
                enc2.setComputePipelineState(copyPSO)
                dflash.draftTokensOut.slice(byteOffset: 0, count: draftCount, dtype: .i32).bind(enc2, index: 0)
                tokensBuf.slice(byteOffset: 4, count: draftCount, dtype: .i32).bind(enc2, index: 1)
                var dCountU = UInt32(draftCount)
                enc2.setBytes(&dCountU, length: 4, index: 2)
                enc2.dispatchThreads(MTLSize(width: draftCount, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: min(32, draftCount), height: 1, depth: 1))
                enc2.memoryBarrier(scope: .buffers)
                if let gple = gpuPLE, let h = gple.hash {
                    try QWGemm.encodeFnPLENgramRowIds(
                        enc2, hal: ctx.hal, tokens: tokensBuf,
                        multipliers: h.multipliers, headSizes: h.headSizes, headOffsets: h.headOffsets,
                        rowIds: gple.rowIds, eosToken: h.eos, numTargets: gple.embeddings.count,
                        rows: k, ngram: h.ngram, headsPerNgram: h.headsPerNgram, prefix: prefix4
                    )
                    enc2.memoryBarrier(scope: .buffers)
                    try QWGemm.encodeFnPLEVQ2Gather(
                        enc2, hal: ctx.hal, table: gple.table, rowIds: gple.rowIds,
                        targetFloatOffsets: gple.dstOffsets, outRegion: arena.activationsRegion().region,
                        rowsPerTarget: k * gple.headCount, numTargets: gple.embeddings.count,
                        applyH32: ctx.hal.weightBasis.rotatesActivations)
                }
                try embedTable.gather(enc: enc2, hal: ctx.hal, token: tokensBuf, out: streamA, rows: k, hc: embedTable.hc)
                enc2.memoryBarrier(scope: .buffers)
            }
            for i in lo..<hi {
                let slot = slots[i]
                let inInj: (base: QWTensorValue, src: QWTensorValue, scale: QWTensorValue)? =
                    (i > 0 && slot.weights.ple == nil)
                    ? (slots[i - 1].scratch.h2, slots[i - 1].scratch.moeOut, slots[i - 1].scratch.injB)
                    : nil
                let deferOut = (i + 1 < slots.count) ? (slots[i + 1].weights.ple == nil) : true
                let nextHasPLE = (i + 1 < slots.count) ? (slots[i + 1].weights.ple != nil) : false
                let deferToNextMixed = FNGPUDFlash.shouldCaptureViaNextAttnMixed(
                    config: dflash.config, tapSink: dflash.tapCaptureSink, layerIndex: i,
                    nextLayerHasPLE: nextHasPLE, isLastLayer: i + 1 == slots.count)
                let onAttnMixed: ((any MTLComputeCommandEncoder, QWTensorValue) -> Void)? =
                    (i > 0 && slot.weights.ple == nil && FNGPUDFlash.usesNextAttnHCTap(config: dflash.config))
                    ? { enc, mixedA in
                        FNGPUDFlash.encodeNextAttnMixedCapture(
                            enc, config: dflash.config, tapSink: dflash.tapCaptureSink, layerIndex: i,
                            layerHasPLE: false, mixedA: mixedA,
                            srcRowOffset: 0, dstRowOffset: 0, rows: k)
                    }
                    : nil
                try FNGPULayerPasses.layer(enc2, ctx: ctx, layer: slot.weights, s: slot.scratch, stream: cur, out: nxt,
                                           attnState: slot.attn, pos: pos, inInject: inInj, deferOutInject: deferOut,
                                           onAttnMixed: onAttnMixed, plePreRotated: gpuPLE != nil)
                swap(&cur, &nxt)
                if !deferToNextMixed {
                    FNGPUDFlash.encodeLayerCapture(
                        enc2, dflash: dflash, layerIndex: i, deferOut: deferOut,
                        base: slot.scratch.h2, src: slot.scratch.moeOut, inj: slot.scratch.injB,
                        cur: cur, srcRowOffset: 0, dstRowOffset: 0, rows: k, hc: slot.scratch.hc)
                }
            }
            if hi == slots.count {
                let tailInj = slots.last.map { ($0.scratch.h2, $0.scratch.moeOut, $0.scratch.injB) }
                try head.encode(enc2, hal: ctx.hal, stream: cur, inInject: tailInj, rows: k,
                                stochasticVerify: stochasticVerify, writeLogits: stochasticVerify != nil)
                let finalSlot = dflash.tapCaptureSink.slot(forVirtualLayer: slots.count, physicalLayer: slots.count)
                if finalSlot >= 0 {
                    dflash.tapCaptureSink.encodeCaptureHCTargetHidden(
                        enc2, base: head.mixedHidden, srcRowOffset: 0, dstRowOffset: 0,
                        rows: k, slot: finalSlot, hc: 1, deferredInject: nil
                    )
                }
            }
            trace?.submitting(cb, lower: lo, upper: hi, encodeStart: encodeStart)
            openEnc = nil
            ctx.hal.end(cb, enc2)
            cbs.append(cb)
        }
        lastStreamTensor = cur

        let waitStart = trace?.clock
        for cb in cbs where cb.status != .notEnqueued { cb.waitUntilCompleted() }
        trace?.waitedForCompletion(since: waitStart)
        var gpuTotal = 0.0
        for cb in cbs {
            if cb.error != nil || cb.status == .error {
                throw ctx.hal.annotatedCommandBufferError(cb, context: "FNGPUDecodeStack.fusedDFlash")
            }
            gpuTotal += (cb.gpuEndTime - cb.gpuStartTime) * 1000
        }
        lastGPUMillis = gpuTotal
        try trace?.emit(phase: "verify", position: pos, rows: k,
                        pleRoute: gpuPLE != nil ? "gpu" : "none",
                        mappedPLEBytes: gpuPLE?.table.buffer.length ?? 0, includesMTP: false)
        if FNGPURouteTrace.enabled {
            try FNGPURouteTrace.emit(arena: arena, slots: slots, phase: "verify", position: pos, rows: k)
        }
    }

    /// Rolls back `rejectedCount` verify rows (`1 <= rejectedCount < rows`) after draft rejection,
    /// restoring the exact post-accepted state across all GDN recurrent/conv states and PLE history in O(1)
    /// via 4-slot ring buffer parity subtraction.
    public func rollbackVerifyRows(rejectedCount: Int) {
        precondition(rejectedCount >= 0 && rejectedCount < QWFourSlotRollbackRing.maxVerifyRows,
                     "rejected rows exceed the rollback ring")
        guard rejectedCount > 0 else { return }
        for slot in slots {
            if case .gdn(let g) = slot.weights.mixer {
                g.convParity = QWFourSlotRollbackRing.rollback(g.convParity, by: rejectedCount)
                if g.lastVerifyUsedDeferred {
                    let kept = g.lastVerifyRows - rejectedCount
                    g.deferredBaseSlot = g.lastVerifyPreBaseSlot
                    g.stateParity = g.lastVerifyPreBaseSlot
                    g.replayBank = g.lastVerifyLogBank
                    g.pendingReplayCount = g.lastVerifyLogStart + kept
                    g.lastVerifyUsedDeferred = false
                } else {
                    g.stateParity = QWFourSlotRollbackRing.rollback(g.stateParity, by: rejectedCount)
                }
            }
            if let p = slot.weights.ple {
                p.parity = QWFourSlotRollbackRing.rollback(p.parity, by: rejectedCount)
            }
        }
    }

    static func supportsRollbackWindow(_ rows: Int) -> Bool {
        QWFourSlotRollbackRing.supportsWindow(rows)
    }

    /// The chunk boundaries. Exposed so the ordering test can pin them.
    public static func decodeCuts(slotCount: Int) -> [Int] {
        QWLayerStackSchedule.decodeCuts(slotCount: slotCount, hasPLE: true)
    }

    /// What the decode stack does between chunks.
    public typealias Step = QWLayerStackSchedule.Step

    /// The steps for each chunk, in chunk order. The chunk that does NOT
    /// consume the embedding is committed FIRST, so the GPU is busy while
    /// the SSD reads are in flight; the wait falls in the consuming chunk.
    public static func stepOrder(chunkHasPLE: [Bool]) -> [[Step]] {
        QWLayerStackSchedule.stepOrder(chunkHasPLE: chunkHasPLE)
    }

    private func runRows(history: [Int64], stage: StreamStage, head: FNGPUHead,
                         readStream: Bool, verifyAllRows: Bool = false,
                         mtp: FNGPUMTP? = nil, activeRows: Int? = nil,
                         relaxedMargin: Float = 0, relaxedRows: Int? = nil,
                         relaxedMinProb: Float = 0,
                         dflash: QWDFlashDrafter? = nil,
                         dflashSlot: QWDFlashSessionSlot? = nil,
                         preContextUpdate: (slot: QWDFlashSessionSlot, startPosition: Int, totalCount: Int)? = nil,
                         stochasticVerify: FNGPUStochasticVerifyRequest? = nil,
                         stochasticDraft: FNGPUStochasticDraftRequest? = nil,
                         mtpStochasticDraft: FNGPUStochasticDraftRequest? = nil,
                         skipGreedyLogits: Bool = false, tapSink: QWTapCaptureSink? = nil) throws -> (stream: [Float], token: Int) {
        let k = activeRows ?? rows
        // Rows at or beyond `relaxedRows` verify by exact argmax.
        let relaxedLimit = min(relaxedRows ?? k, k)
        if k != rows {
            for slot in slots { slot.scratch.T = k }
        }
        defer {
            if k != rows {
                for slot in slots { slot.scratch.T = rows }
            }
        }
        let pos = history.count - k   // row 0 sits at absolute position `pos`
        let trace = FNGPUExecutionTrace.enabled ? FNGPUExecutionTrace() : nil
        let numPLE = pleTargets.count
        var pleGroup: DispatchGroup? = nil
        if let gple = gpuPLE {
            let idPtr = arena.cpuPointer(of: gple.rowIds).assumingMemoryBound(to: UInt32.self)
            QWPLEOperator.writeRowIds(gple.embeddings, into: idPtr, history: history, startPos: pos, count: k)
        } else if numPLE > 0 {
            let grp = DispatchGroup()
            let targets = pleTargets
            let hc = targets[0].ple.heads.sizes.count
            let headsPerPLE = k * hc
            let totalHeads = numPLE * headsPerPLE
            grp.enter()
            DispatchQueue.global(qos: .userInteractive).async {
                if totalHeads > 4 {
                    DispatchQueue.concurrentPerform(iterations: totalHeads) { idx in
                        let pIdx = idx / headsPerPLE
                        let rem = idx - pIdx * headsPerPLE
                        let r = rem / hc
                        let head = rem - r * hc
                        let target = targets[pIdx]
                        let dst = UnsafeMutablePointer<Float>(bitPattern: target.addr)!
                        target.ple.embedTokenHead(into: dst, tokens: history, startPos: pos, t: r, head: head)
                    }
                } else {
                    for idx in 0..<(numPLE * k) {
                        let pIdx = idx / k
                        let r = idx - pIdx * k
                        let target = targets[pIdx]
                        let dst = UnsafeMutablePointer<Float>(bitPattern: target.addr)!
                        target.ple.embedToken(into: dst, tokens: history, startPos: pos, t: r)
                    }
                }
                grp.leave()
            }
            pleGroup = grp
        }
        trace?.preparedPLE()
        var cbs: [any MTLCommandBuffer] = []
        var openEnc: (any MTLComputeCommandEncoder)?
        defer {
            openEnc?.endEncoding()
            if let g = pleGroup { g.wait() }
            for cb in cbs where cb.status != .notEnqueued { cb.waitUntilCompleted() }
            withExtendedLifetime(arena) {}
        }
        var cur = streamA, nxt = streamB
        for c in 0..<(cuts.count - 1) {
            let lo = cuts[c], hi = cuts[c + 1]
            let encodeStart = trace?.clock
            guard let pair = ctx.hal.beginUnretained(.concurrent) else {
                throw NSError(domain: "FNGPUDecodeStack", code: 1, userInfo: [NSLocalizedDescriptionKey: "no command buffer"])
            }
            let cb = pair.0
            var enc = pair.1
            if ctx.hal.commandBufferDiagnosticsEnabled {
                enc.label = "fn-decode-\(lo)..\(hi)"
            }
            openEnc = enc
            if c == 0 {
                switch stage {
                case .host(let streamIn):
                    arena.write(streamA, from: streamIn)
                case .gathered(let embedTable):
                    try embedTable.gather(enc: enc, hal: ctx.hal, token: head.token, out: streamA,
                                          rows: 1, hc: embedTable.hc)
                case .gatheredPrewritten(let embedTable):
                    try embedTable.gather(enc: enc, hal: ctx.hal, token: tokensBuf, out: streamA,
                                          rows: k, hc: embedTable.hc)
                }
                if let gple = gpuPLE {
                    try QWGemm.encodeFnPLEVQ2Gather(enc, hal: ctx.hal, table: gple.table, rowIds: gple.rowIds,
                                                    targetFloatOffsets: gple.dstOffsets, outRegion: arena.activationsRegion().region,
                                                    rowsPerTarget: k * gple.headCount, numTargets: gple.embeddings.count,
                                                    applyH32: ctx.hal.weightBasis.rotatesActivations)
                }
                if let pre = preContextUpdate, let dflash {
                    try dflash.encodeContextUpdate(enc, slot: pre.slot, startPosition: pre.startPosition,
                                                   totalCount: pre.totalCount)
                }
                enc.memoryBarrier(scope: .buffers)
            }
            for i in lo..<hi {
                let slot = slots[i]
                let inInj: (base: QWTensorValue, src: QWTensorValue, scale: QWTensorValue)? =
                    (i > 0 && slot.weights.ple == nil)
                    ? (slots[i - 1].scratch.h2, slots[i - 1].scratch.moeOut, slots[i - 1].scratch.injB)
                    : nil
                let deferLast = verifyAllRows || !readStream || k == 1
                let deferOut = (i + 1 < slots.count) ? (slots[i + 1].weights.ple == nil) : deferLast
                let nextHasPLE = (i + 1 < slots.count) ? (slots[i + 1].weights.ple != nil) : false
                let deferToNextMixed = (tapSink == nil) && dflash.map {
                    FNGPUDFlash.shouldCaptureViaNextAttnMixed(
                        config: $0.config, tapSink: $0.tapCaptureSink, layerIndex: i,
                        nextLayerHasPLE: nextHasPLE, isLastLayer: i + 1 == slots.count)
                } ?? false
                let onAttnMixed: ((any MTLComputeCommandEncoder, QWTensorValue) -> Void)? =
                    (tapSink == nil && i > 0 && slot.weights.ple == nil)
                    ? dflash.flatMap { df in
                        guard FNGPUDFlash.usesNextAttnHCTap(config: df.config) else { return nil }
                        return { enc, mixedA in
                            FNGPUDFlash.encodeNextAttnMixedCapture(
                                enc, config: df.config, tapSink: df.tapCaptureSink, layerIndex: i,
                                layerHasPLE: false, mixedA: mixedA,
                                srcRowOffset: 0, dstRowOffset: 0, rows: k)
                        }
                    }
                    : nil
                try FNGPULayerPasses.layer(enc, ctx: ctx, layer: slot.weights, s: slot.scratch, stream: cur, out: nxt,
                                           attnState: slot.attn, pos: pos, inInject: inInj, deferOutInject: deferOut,
                                           onAttnMixed: onAttnMixed, plePreRotated: gpuPLE != nil)
                swap(&cur, &nxt)
                if let tapSink {
                    FNGPUDFlash.encodeLayerCapture(
                        enc, tapSink: tapSink, layerIndex: i, deferOut: deferOut,
                        base: slot.scratch.h2, src: slot.scratch.moeOut, inj: slot.scratch.injB,
                        cur: cur, srcRowOffset: 0, dstRowOffset: 0, rows: k, hc: slot.scratch.hc)
                } else if let dflash, !deferToNextMixed {
                    FNGPUDFlash.encodeLayerCapture(
                        enc, dflash: dflash, layerIndex: i, deferOut: deferOut,
                        base: slot.scratch.h2, src: slot.scratch.moeOut, inj: slot.scratch.injB,
                        cur: cur, srcRowOffset: 0, dstRowOffset: 0, rows: k, hc: slot.scratch.hc)
                }
            }
            if hi == slots.count {
                if verifyAllRows {
                    let tailInj = slots.last.map { ($0.scratch.h2, $0.scratch.moeOut, $0.scratch.injB) }
                    let variational: QWVariationalAcceptance? =
                        (relaxedMargin > 0 && relaxedLimit > 1)
                        ? QWVariationalAcceptance(logits: head.logits, draftTokens: tokensBuf, vocab: head.vocab,
                                                  totalRows: relaxedLimit, margin: relaxedMargin,
                                                  minLogProb: QWVariationalAcceptance.minLogProb(forMinProbability: relaxedMinProb))
                        : nil
                    try head.encode(enc, hal: ctx.hal, stream: cur, inInject: tailInj, rows: k,
                                    variational: variational, stochasticVerify: stochasticVerify,
                                    writeLogits: !skipGreedyLogits || variational != nil)
                    if let capSink = tapSink ?? dflash?.tapCaptureSink {
                        let finalSlot = capSink.slot(forVirtualLayer: slots.count, physicalLayer: slots.count)
                        if finalSlot >= 0 {
                            capSink.encodeCaptureHCTargetHidden(
                                enc, base: head.mixedHidden, srcRowOffset: 0, dstRowOffset: 0,
                                rows: k, slot: finalSlot, hc: 1, deferredInject: nil
                            )
                        }
                    }
                    if let mtp {
                        enc.memoryBarrier(scope: .buffers)
                        try mtp.encode(&enc, cb: cb, streamPrev: cur, tokens: head.token, pos: pos, rows: k,
                                       projectRows: 1, draftTokens: tokensBuf, stochasticDraft: mtpStochasticDraft)
                    }
                } else {
                    let deferLast = !readStream || k == 1
                    let tailInj: (base: QWTensorValue, src: QWTensorValue, scale: QWTensorValue)? = !deferLast ? nil : slots.last.map { last in
                        let r = k - 1, w = last.scratch.width, h = last.scratch.hidden, c = last.scratch.hc
                        return (last.scratch.h2.slice(byteOffset: r * w * 4, count: w, dtype: .f32),
                                last.scratch.moeOut.slice(byteOffset: r * h * 4, count: h, dtype: .f32),
                                last.scratch.injB.slice(byteOffset: r * c * 4, count: c, dtype: .f32))
                    }
                    let capSink = tapSink ?? dflash?.tapCaptureSink
                    let finalSlot = capSink?.slot(forVirtualLayer: slots.count, physicalLayer: slots.count) ?? -1
                    if !(tapSink != nil && skipGreedyLogits) {
                        try head.encode(enc, hal: ctx.hal, stream: view(cur, row: k - 1), inInject: tailInj, rows: 1,
                                        stochasticDraft: stochasticDraft, writeLogits: !skipGreedyLogits || stochasticDraft != nil)
                        if finalSlot >= 0, let capSink {
                            capSink.encodeCaptureHCTargetHidden(
                                enc, base: head.mixedHidden, srcRowOffset: 0, dstRowOffset: 0,
                                rows: 1, slot: finalSlot, hc: 1, deferredInject: nil
                            )
                        }
                    } else if finalSlot >= 0, let capSink {
                        try head.encodeMixerOnly(enc, hal: ctx.hal, stream: view(cur, row: k - 1), inInject: tailInj, rows: 1)
                        capSink.encodeCaptureHCTargetHidden(
                            enc, base: head.mixedHidden, srcRowOffset: 0, dstRowOffset: 0,
                            rows: 1, slot: finalSlot, hc: 1, deferredInject: nil
                        )
                    }
                    if let mtp, k == 1 {
                        enc.memoryBarrier(scope: .buffers)
                        try mtp.encode(&enc, cb: cb, streamPrev: cur, tokens: head.token, pos: pos, rows: 1, projectRows: 1)
                    } else if let dflash, let dflashSlot, k == 1 {
                        enc.memoryBarrier(scope: .buffers)
                        try dflash.encodeContextUpdate(enc, slot: dflashSlot, startPosition: pos, totalCount: 1)
                    }
                }
            }
            // The wait comes before the commit of the chunk that CONSUMES
            // the embedding; the chunks before it are committed first, so the
            // GPU is already busy while the SSD reads are in flight. Each
            // chunk's own step list drives this, so the order cannot drift.
            for step in steps[c] {
                switch step {
                case .waitForPLE:
                    if let g = pleGroup {
                        let waitStart = trace?.clock
                        g.wait()
                        trace?.waitedForPLE(since: waitStart)
                        pleGroup = nil
                    }
                case .commit:
                    trace?.submitting(cb, lower: lo, upper: hi, encodeStart: encodeStart)
                    openEnc = nil
                    ctx.hal.end(cb, enc)
                    cbs.append(cb)
                }
            }
        }
        lastStreamTensor = cur
        let waitStart = trace?.clock
        for cb in cbs where cb.status != .notEnqueued { cb.waitUntilCompleted() }
        trace?.waitedForCompletion(since: waitStart)
        var gpuTotal = 0.0
        for cb in cbs {
            if cb.error != nil || cb.status == .error {
                throw ctx.hal.annotatedCommandBufferError(cb, context: "FNGPUDecodeStack")
            }
            gpuTotal += (cb.gpuEndTime - cb.gpuStartTime) * 1000
        }
        lastGPUMillis = gpuTotal
        try trace?.emit(phase: verifyAllRows ? "verify" : "decode", position: pos, rows: k,
                        pleRoute: gpuPLE != nil ? "gpu" : (pleTargets.isEmpty ? "none" : "host"),
                        mappedPLEBytes: gpuPLE?.table.buffer.length ?? 0, includesMTP: mtp != nil)
        if FNGPURouteTrace.enabled {
            try FNGPURouteTrace.emit(arena: arena, slots: slots, phase: verifyAllRows ? "verify" : "decode",
                                    position: pos, rows: k)
        }
        let tok = head.argmaxToken()
        guard readStream else { return ([], tok) }
        return (arena.read(cur, as: Float.self, count: k * width), tok)
    }

    private func view(_ t: QWTensorValue, row: Int) -> QWTensorValue {
        t.slice(byteOffset: row * width * 4, count: width, dtype: .f32)
    }

    static func stageBatchPLE(targets: [(ple: FNNgramEmbedding, addr: Int)], histories: [[Int64]],
                              positions: [Int], parallelHeads: Bool) {
        QWPLEOperator.stageBatch(targets: targets, histories: histories,
                                 positions: positions, parallelHeads: parallelHeads)
    }

    /// Summed GPU time of the last `forward` command buffers, ms.
    public private(set) var lastGPUMillis: Double = 0

    /// Runs all slots for the token at position history.count - 1, then the final mixer and the LM head.
    /// Residual stream is gathered on-device from the raw-bf16 table using `head.token` — no host staging.
    public func forwardToken(history: [Int64], embedTable: FNGPUEmbedTable, head: FNGPUHead,
                             readStream: Bool = true, mtp: FNGPUMTP? = nil,
                             dflash: QWDFlashDrafter? = nil, dflashSlot: QWDFlashSessionSlot? = nil,
                             preContextUpdate: (slot: QWDFlashSessionSlot, startPosition: Int, totalCount: Int)? = nil,
                             stochasticDraft: FNGPUStochasticDraftRequest? = nil,
                             skipGreedyLogits: Bool = false, tapSink: QWTapCaptureSink? = nil) throws -> (token: Int, stream: [Float]) {
        precondition(!history.isEmpty && embedTable.hc * embedTable.hidden == width)
        let r = try runRows(history: history, stage: .gathered(embedTable), head: head, readStream: readStream,
                            mtp: mtp, dflash: dflash, dflashSlot: dflashSlot, preContextUpdate: preContextUpdate,
                            stochasticDraft: stochasticDraft, skipGreedyLogits: skipGreedyLogits, tapSink: tapSink)
        return (r.token, r.stream)
    }

    /// Runs all slots for a single pre-expanded host stream row (`width = hc * hidden`).
    public func forwardToken(history: [Int64], streamIn: [Float], head: FNGPUHead,
                             readStream: Bool = true, mtp: FNGPUMTP? = nil,
                             dflash: QWDFlashDrafter? = nil,
                             dflashSlot: QWDFlashSessionSlot? = nil,
                             preContextUpdate: (slot: QWDFlashSessionSlot, startPosition: Int, totalCount: Int)? = nil,
                             skipGreedyLogits: Bool = false,
                             tapSink: QWTapCaptureSink? = nil) throws -> (token: Int, stream: [Float]) {
        precondition(!history.isEmpty && streamIn.count == width)
        let r = try runRows(history: history, stage: .host(streamIn), head: head, readStream: readStream,
                            mtp: mtp, dflash: dflash, dflashSlot: dflashSlot,
                            preContextUpdate: preContextUpdate, skipGreedyLogits: skipGreedyLogits,
                            tapSink: tapSink)
        return (r.token, r.stream)
    }

    /// Runs one batched decode step across `B` active sessions (`1 <= B <= rows`), returning the `B` argmax tokens.
    public func forwardBatch(histories: [[Int64]], activeSlots: [Int], totalSlots: Int,
                             slotStates: inout [FNBatchSlotState],
                             embedTable: FNGPUEmbedTable, head: FNGPUHead,
                             skipLogits: Bool = false) throws -> [Int] {
        let B = activeSlots.count
        precondition(B >= 1 && B <= rows && histories.count == B && embedTable.hc * embedTable.hidden == width)
        let tokPtr = arena.cpuPointer(of: tokensBuf).assumingMemoryBound(to: Int32.self)
        batchPositionsScratch.removeAll(keepingCapacity: true)
        batchPositionsScratch.reserveCapacity(B)
        for (idx, history) in histories.enumerated() {
            guard let last = history.last else {
                throw NSError(domain: "FNGPUDecodeStack", code: 2,
                              userInfo: [NSLocalizedDescriptionKey: "forwardBatch received empty history"])
            }
            tokPtr[idx] = Int32(last)
            batchPositionsScratch.append(history.count - 1)
        }
        let positions = batchPositionsScratch
        let numPLE = pleTargets.count
        var pleGroup: DispatchGroup? = nil
        if let gple = gpuPLE {
            let idPtr = arena.cpuPointer(of: gple.rowIds).assumingMemoryBound(to: UInt32.self)
            QWPLEOperator.writeBatchRowIds(gple.embeddings, into: idPtr,
                                           histories: histories, positions: positions)
        } else if numPLE > 0 {
            let grp = DispatchGroup()
            let targets = pleTargets
            grp.enter()
            DispatchQueue.global(qos: .userInteractive).async {
                Self.stageBatchPLE(targets: targets, histories: histories, positions: positions,
                                   parallelHeads: true)
                grp.leave()
            }
            pleGroup = grp
        }
        var cbs: [any MTLCommandBuffer] = []
        var openEnc: (any MTLComputeCommandEncoder)?
        defer {
            openEnc?.endEncoding()
            if let g = pleGroup { g.wait() }
            for cb in cbs where cb.status != .notEnqueued { cb.waitUntilCompleted() }
            withExtendedLifetime(arena) {}
        }
        var cur = streamA, nxt = streamB
        for c in 0..<(cuts.count - 1) {
            let lo = cuts[c], hi = cuts[c + 1]
            guard let pair = ctx.hal.beginUnretained(.concurrent) else {
                throw NSError(domain: "FNGPUDecodeStack", code: 1, userInfo: [NSLocalizedDescriptionKey: "no command buffer"])
            }
            let cb = pair.0
            let enc = pair.1
            if ctx.hal.commandBufferDiagnosticsEnabled {
                enc.label = "fn-batch-decode-\(lo)..\(hi)"
            }
            openEnc = enc
            if c == 0 {
                try embedTable.gather(enc: enc, hal: ctx.hal, token: tokensBuf, out: streamA,
                                      rows: B, hc: embedTable.hc)
                if let gple = gpuPLE {
                    try QWGemm.encodeFnPLEVQ2Gather(enc, hal: ctx.hal, table: gple.table, rowIds: gple.rowIds,
                                                    targetFloatOffsets: gple.dstOffsets, outRegion: arena.activationsRegion().region,
                                                    rowsPerTarget: B * gple.headCount, numTargets: gple.embeddings.count,
                                                    applyH32: ctx.hal.weightBasis.rotatesActivations)
                }
                enc.memoryBarrier(scope: .buffers)
            }
            for i in lo..<hi {
                let slot = slots[i]
                let inInj: (base: QWTensorValue, src: QWTensorValue, scale: QWTensorValue)? =
                    (i > 0 && slot.weights.ple == nil)
                    ? (slots[i - 1].scratch.h2, slots[i - 1].scratch.moeOut, slots[i - 1].scratch.injB)
                    : nil
                let deferOut = (i + 1 < slots.count) ? (slots[i + 1].weights.ple == nil) : true
                try FNGPULayerPasses.layerBatch(enc, ctx: ctx, layer: slot.weights, s: slot.scratch,
                                                stream: cur, out: nxt, attnState: slot.attn,
                                                activeSlots: activeSlots, positions: positions,
                                                totalSlots: totalSlots, slotStates: &slotStates,
                                                inInject: inInj, deferOutInject: deferOut, plePreRotated: gpuPLE != nil)
                swap(&cur, &nxt)
            }
            if hi == slots.count {
                let tailInj = slots.last.map { ($0.scratch.h2, $0.scratch.moeOut, $0.scratch.injB) }
                try head.encode(enc, hal: ctx.hal, stream: cur, inInject: tailInj, rows: B, writeLogits: !skipLogits)
            }
            for step in steps[c] {
                switch step {
                case .waitForPLE:
                    if let g = pleGroup { g.wait(); pleGroup = nil }
                case .commit:
                    openEnc = nil
                    ctx.hal.end(cb, enc)
                    cbs.append(cb)
                }
            }
        }
        lastStreamTensor = cur
        for cb in cbs where cb.status != .notEnqueued { cb.waitUntilCompleted() }
        var gpuTotal = 0.0
        for cb in cbs {
            if cb.error != nil || cb.status == .error {
                throw ctx.hal.annotatedCommandBufferError(cb, context: "FNGPUDecodeStack")
            }
            gpuTotal += (cb.gpuEndTime - cb.gpuStartTime) * 1000
        }
        lastGPUMillis = gpuTotal
        return head.argmaxTokens(count: B)
    }

    /// Computes a 64-bit float-word offset inside `activationsRegion` so >16 GiB arenas never overflow UInt32.
    public static func pleTargetWordOffset(regionBase: Int, actBase: Int, tensorOffset: Int) -> UInt64 {
        let byteDelta = regionBase - actBase + tensorOffset
        precondition(byteDelta >= 0 && byteDelta % 4 == 0, "invalid PLE target byte delta \(byteDelta)")
        return UInt64(byteDelta / 4)
    }
}
