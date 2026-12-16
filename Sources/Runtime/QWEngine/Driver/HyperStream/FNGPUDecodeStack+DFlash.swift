// FNGPUDecodeStack+DFlash.swift — Fused single-CB DFlash/DSpine propose + verify
// and zero-extra-barrier head-overlapped context tap pre-projection.
import Foundation
import Metal
import QWAlloc
import QWGEMM
import QWHAL
import QWHead
import QWMTP

extension FNGPUDecodeStack {
    func consumeLastDFlashPreprojGen() -> UInt64 {
        let g = lastDFlashPreprojGen
        lastDFlashPreprojGen = 0
        return g
    }

    func plePrefix4(historyPrefix: [Int64], pos: Int) -> (Int64, Int64, Int64, Int64) {
        guard let h = gpuPLE?.hash else { return (0, 0, 0, 0) }
        @inline(__always) func histAt(_ back: Int) -> Int64 {
            let idx = pos - 1 - back
            return idx >= 0 ? historyPrefix[idx] : h.eos
        }
        return (histAt(0), histAt(1), histAt(2), histAt(3))
    }

    func encodeFusedVerifyPrologue(
        _ enc: any MTLComputeCommandEncoder,
        dflash: QWDFlashDrafter,
        embedTable: FNGPUEmbedTable,
        draftCount: Int,
        totalRows k: Int,
        prefix4: (Int64, Int64, Int64, Int64)
    ) throws {
        let copyPSO = try ctx.hal.pipeline("qwg_verify_copy")
        enc.setComputePipelineState(copyPSO)
        dflash.draftTokensOut.slice(byteOffset: 0, count: draftCount, dtype: .i32).bind(enc, index: 0)
        tokensBuf.slice(byteOffset: 4, count: draftCount, dtype: .i32).bind(enc, index: 1)
        var dCountU = UInt32(draftCount)
        enc.setBytes(&dCountU, length: 4, index: 2)
        enc.dispatchThreads(
            MTLSize(width: draftCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(32, draftCount), height: 1, depth: 1)
        )
        enc.memoryBarrier(scope: .buffers)
        if let gple = gpuPLE, let h = gple.hash {
            try QWGemm.encodeFnPLENgramRowIds(
                enc, hal: ctx.hal, tokens: tokensBuf,
                multipliers: h.multipliers, headSizes: h.headSizes, headOffsets: h.headOffsets,
                rowIds: gple.rowIds, eosToken: h.eos, numTargets: gple.embeddings.count,
                rows: k, ngram: h.ngram, headsPerNgram: h.headsPerNgram, prefix: prefix4
            )
            enc.memoryBarrier(scope: .buffers)
            try QWGemm.encodeFnPLEVQ2Gather(
                enc, hal: ctx.hal, table: gple.table, rowIds: gple.rowIds,
                targetFloatOffsets: gple.dstOffsets, outRegion: arena.activationsRegion().region,
                rowsPerTarget: k * gple.headCount, numTargets: gple.embeddings.count,
                applyH32: ctx.hal.weightBasis.rotatesActivations
            )
        }
        try embedTable.gather(enc: enc, hal: ctx.hal, token: tokensBuf, out: streamA, rows: k, hc: embedTable.hc)
        enc.memoryBarrier(scope: .buffers)
    }

    func encodeFusedLayerRange(
        _ enc: any MTLComputeCommandEncoder,
        lo: Int,
        hi: Int,
        pos: Int,
        rows k: Int,
        dflash: QWDFlashDrafter,
        cur: inout QWTensorValue,
        nxt: inout QWTensorValue
    ) throws {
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
                nextLayerHasPLE: nextHasPLE, isLastLayer: i + 1 == slots.count
            )
            let onAttnMixed: ((any MTLComputeCommandEncoder, QWTensorValue) -> Void)? =
                (i > 0 && slot.weights.ple == nil && FNGPUDFlash.usesNextAttnHCTap(config: dflash.config))
                ? { enc, mixedA in
                    FNGPUDFlash.encodeNextAttnMixedCapture(
                        enc, config: dflash.config, tapSink: dflash.tapCaptureSink, layerIndex: i,
                        layerHasPLE: false, mixedA: mixedA,
                        srcRowOffset: 0, dstRowOffset: 0, rows: k
                    )
                }
                : nil
            try FNGPULayerPasses.layer(
                enc, ctx: ctx, layer: slot.weights, s: slot.scratch, stream: cur, out: nxt,
                attnState: slot.attn, pos: pos, inInject: inInj, deferOutInject: deferOut,
                onAttnMixed: onAttnMixed, plePreRotated: gpuPLE != nil
            )
            swap(&cur, &nxt)
            if !deferToNextMixed {
                FNGPUDFlash.encodeLayerCapture(
                    enc, dflash: dflash, layerIndex: i, deferOut: deferOut,
                    base: slot.scratch.h2, src: slot.scratch.moeOut, inj: slot.scratch.injB,
                    cur: cur, srcRowOffset: 0, dstRowOffset: 0, rows: k, hc: slot.scratch.hc
                )
            }
        }
    }

    func encodeVerifyHeadWithDFlashOverlap(
        _ enc: any MTLComputeCommandEncoder,
        head: FNGPUHead,
        cur: QWTensorValue,
        rows k: Int,
        dflash: QWDFlashDrafter?,
        tapSink: QWTapCaptureSink? = nil,
        allowPreprojection: Bool,
        variational: QWVariationalAcceptance? = nil,
        stochasticVerify: FNGPUStochasticVerifyRequest? = nil,
        writeLogits: Bool
    ) throws -> Bool {
        let tailInj = slots.last.map { ($0.scratch.h2, $0.scratch.moeOut, $0.scratch.injB) }
        let capSink = tapSink ?? dflash?.tapCaptureSink
        let finalSlot = capSink?.slot(forVirtualLayer: slots.count, physicalLayer: slots.count) ?? -1
        let canPreproject: Bool
        if allowPreprojection, tapSink == nil, let dflash {
            canPreproject = dflash.canPreprojectContext(rows: k, finalSlotTapped: finalSlot >= 0)
        } else {
            canPreproject = false
        }
        if canPreproject, let dflash {
            if slots.count > 0,
               dflash.tapCaptureSink.slot(forVirtualLayer: slots.count - 1, physicalLayer: slots.count - 1) >= 0 {
                enc.memoryBarrier(scope: .buffers)
            }
            try dflash.encodeContextProjectionFC(enc, rows: k)
            try head.encode(
                enc, hal: ctx.hal, stream: cur, inInject: tailInj, rows: k,
                variational: variational, stochasticVerify: stochasticVerify, writeLogits: writeLogits,
                onDownComplete: { innerEnc in dflash.encodeContextProjectionNorm(innerEnc, rows: k) },
                onMixerComplete: { innerEnc in try dflash.encodeContextProjectionKV(innerEnc, rows: k) }
            )
            return true
        }
        try head.encode(
            enc, hal: ctx.hal, stream: cur, inInject: tailInj, rows: k,
            variational: variational, stochasticVerify: stochasticVerify, writeLogits: writeLogits
        )
        if finalSlot >= 0, let capSink {
            capSink.encodeCaptureHCTargetHidden(
                enc, base: head.mixedHidden, srcRowOffset: 0, dstRowOffset: 0,
                rows: k, slot: finalSlot, hc: 1, deferredInject: nil
            )
        }
        return false
    }

    /// Fuses DFlash/DSpine proposal + on-device PLE hashing + trunk verification into pipelined command buffers.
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
        lastDFlashPreprojGen = 0
        let pos = historyPrefix.count
        if k != rows { for slot in slots { slot.scratch.T = k } }
        defer { if k != rows { for slot in slots { slot.scratch.T = rows } } }
        arena.cpuPointer(of: tokensBuf).assumingMemoryBound(to: Int32.self)[0] = Int32(pendingToken)
        let prefix4 = plePrefix4(historyPrefix: historyPrefix, pos: pos)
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
        var didPreproject = false
        for c in 0..<(cuts.count - 1) {
            let lo = cuts[c], hi = cuts[c + 1]
            let encodeStart = trace?.clock
            guard let cb = ctx.hal.makeCommandBuffer(retained: false) else {
                throw NSError(domain: "FNGPUDecodeStack", code: 1, userInfo: [NSLocalizedDescriptionKey: "no command buffer"])
            }
            if c == 0 {
                let proposeDispatch: MTLDispatchType = dflash.usesConcurrentProposeEncoder ? .concurrent : .serial
                guard let enc1 = cb.makeComputeCommandEncoder(dispatchType: proposeDispatch) else {
                    throw NSError(domain: "FNGPUDecodeStack", code: 1, userInfo: [NSLocalizedDescriptionKey: "no propose encoder"])
                }
                if ctx.hal.commandBufferDiagnosticsEnabled { enc1.label = "fn-dflash-propose" }
                openEnc = enc1
                try encodePropose(enc1)
                openEnc = nil
                enc1.endEncoding()
                dflash.invalidatePreprojectedContext()
            }
            guard let enc2 = cb.makeComputeCommandEncoder(dispatchType: .concurrent) else {
                throw NSError(domain: "FNGPUDecodeStack", code: 1, userInfo: [NSLocalizedDescriptionKey: "no verify encoder"])
            }
            if ctx.hal.commandBufferDiagnosticsEnabled { enc2.label = "fn-verify-fused-\(lo)..\(hi)" }
            openEnc = enc2
            if c == 0 {
                try encodeFusedVerifyPrologue(
                    enc2, dflash: dflash, embedTable: embedTable, draftCount: draftCount, totalRows: k, prefix4: prefix4
                )
            }
            try encodeFusedLayerRange(enc2, lo: lo, hi: hi, pos: pos, rows: k, dflash: dflash, cur: &cur, nxt: &nxt)
            if hi == slots.count {
                didPreproject = try encodeVerifyHeadWithDFlashOverlap(
                    enc2, head: head, cur: cur, rows: k, dflash: dflash, allowPreprojection: true,
                    stochasticVerify: stochasticVerify, writeLogits: stochasticVerify != nil
                )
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
        if didPreproject {
            lastDFlashPreprojGen = dflash.markContextPreprojected(startPosition: pos, projectedRows: k)
        }
        lastGPUMillis = gpuTotal
        try trace?.emit(phase: "verify", position: pos, rows: k,
                        pleRoute: gpuPLE != nil ? "gpu" : "none",
                        mappedPLEBytes: gpuPLE?.table.buffer.length ?? 0, includesMTP: false)
        if FNGPURouteTrace.enabled {
            try FNGPURouteTrace.emit(arena: arena, slots: slots, phase: "verify", position: pos, rows: k)
        }
    }
}
