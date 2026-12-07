// QWLayerStreamTapRunner+VisitExec.swift — Layer-tap directory emission,
// multi-row 2-CB pipelined execution, and Inkling-2 per-visit execution.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

extension QWLayerStreamTapRunner {
    struct CapturedTapRange {
        let tokenStart: Int
        let tokenCount: Int
        let dstRowOffset: Int
    }

    static func emitLayerDirInput(
        hal: QWHal,
        geometry: QWModelGeometry,
        visitIdx: Int,
        pingPong: QWActivationPingPongStore,
        errBuf: any MTLBuffer,
        callbacks: QWLayerStreamTapCallbacks
    ) throws {
        try callbacks.onLayerDirBegin?(visitIdx)
        let rowW = pingPong.layout.residualWidth
        let h = geometry.hidden
        let streams = max(1, rowW / max(1, h))
        let chunkCap = min(2048, pingPong.windowTokenCap)
        let outBufBytes = max(4096, chunkCap * rowW * 2)
        guard let outBuf = hal.device.makeBuffer(length: outBufBytes, options: .storageModeShared) else {
            throw QWAllocError.outOfSpace(region: "layerDir.stage", asked: outBufBytes, free: 0)
        }
        for w in 0..<pingPong.windowCount {
            let slice = try pingPong.beginWindow(w, readInput: true)
            var loc = 0
            while loc < slice.tokenCount {
                let n = min(chunkCap, slice.tokenCount - loc)
                let srcOff = slice.readByteOffset + loc * pingPong.layout.rowBytes
                if pingPong.layout.elemDtype == .bf16 {
                    let srcPtr = slice.readBuffer.contents().advanced(by: srcOff).assumingMemoryBound(to: UInt16.self)
                    try withExtendedLifetime(slice.readBuffer) {
                        if let bad = QWLayerStreamTapMetal.verifyBF16Finite(srcPtr, count: n * rowW) {
                            throw QWTapExportError.nonFiniteTap(rowIndex: 0, tokenOffset: slice.tokenStart + loc + bad / rowW, elementIndex: bad % rowW)
                        }
                        try callbacks.onLayerDirChunk?(Data(bytes: srcPtr, count: n * rowW * 2))
                    }
                } else {
                    QWLayerStreamTapMetal.zeroErrFlag(errBuf)
                    guard let cb = hal.makeCommandBuffer(retained: false),
                          let enc = cb.makeComputeCommandEncoder() else {
                        throw QWEngineDriverError.state("failed to create layer-tap-dir encoder")
                    }
                    hal.touchKeepAlive(enc)
                    if pingPong.layout.elemDtype == .f32 {
                        try QWLayerStreamTapMetal.encodeF32ToBF16Tap(
                            enc, hal: hal, src: slice.readBuffer, srcByteOffset: srcOff,
                            dst: outBuf, dstByteOffset: 0, errFlag: errBuf,
                            rows: n, hidden: h, streams: streams, meanStreams: false, dstRowStride: rowW)
                    } else {
                        try QWLayerStreamTapMetal.encodeF16ToBF16Cast(
                            enc, hal: hal, src: slice.readBuffer, srcByteOffset: srcOff,
                            dst: outBuf, dstByteOffset: 0, errFlag: errBuf, count: n * rowW)
                    }
                    enc.endEncoding()
                    cb.commit()
                    cb.waitUntilCompleted()
                    if cb.error != nil || cb.status == .error {
                        throw hal.annotatedCommandBufferError(cb, context: "layer-tap-dir cast failed")
                    }
                    if QWLayerStreamTapMetal.readErrFlag(errBuf) != 0 {
                        throw QWTapExportError.nonFiniteTap(rowIndex: 0, tokenOffset: slice.tokenStart + loc, elementIndex: 0)
                    }
                    let dPtr = outBuf.contents()
                    try withExtendedLifetime(outBuf) {
                        try callbacks.onLayerDirChunk?(Data(bytes: dPtr, count: n * rowW * 2))
                    }
                }
                loc += n
            }
        }
        try callbacks.onLayerDirEnd?()
    }

    static func executePipelinedVisit(
        hal: QWHal,
        geometry: QWModelGeometry,
        visitIdx: Int,
        physicalLayer: Int,
        config: QWLayerStreamTapConfig,
        pingPong: QWActivationPingPongStore,
        tapSlot: Int?,
        frameCap: Int,
        tapBufs: [any MTLBuffer],
        errBufs: [any MTLBuffer],
        callbacks: QWLayerStreamTapCallbacks,
        standard: (host: QWStandardStreamingHost, lw: QWEngineDriver.LayerW)?,
        hyper: (host: QWHyperStreamStreamingHost, lw: FNGPULayerWeights)?
    ) throws {
        let h = geometry.hidden
        let rowB = pingPong.layout.rowBytes
        let chunkLimit = standard?.host.maxChunk ?? hyper!.host.maxChunk
        let hasHyperPLE = hyper?.lw.ple != nil
        let effectiveFrameCap = hasHyperPLE ? chunkLimit : frameCap
        if let hy = hyper, hasHyperPLE {
            try hy.host.prewarmPLEIfNeeded(layerIndex: physicalLayer, config: config)
        }

        var activeWindowIdx = -1
        var activeWindow: QWActivationPingPongStore.WindowSlice?
        var prevCB: (any MTLCommandBuffer)?
        var prevParity = 0
        var prevCaptures: [CapturedTapRange] = []

        func drainPrev() throws {
            guard let cb = prevCB else { return }
            cb.waitUntilCompleted()
            prevCB = nil
            if cb.error != nil || cb.status == .error {
                throw hal.annotatedCommandBufferError(cb, context: "layer-stream visit \(visitIdx) failed")
            }
            if let slot = tapSlot, !prevCaptures.isEmpty {
                if QWLayerStreamTapMetal.readErrFlag(errBufs[prevParity]) != 0 {
                    throw QWTapExportError.nonFiniteTap(rowIndex: 0, tokenOffset: prevCaptures[0].tokenStart, elementIndex: 0)
                }
                let base = tapBufs[prevParity].contents().assumingMemoryBound(to: UInt16.self)
                try withExtendedLifetime(tapBufs[prevParity]) {
                    for cap in prevCaptures {
                        let ptr = base.advanced(by: cap.dstRowOffset * h)
                        try callbacks.onTargetTapSlice?(slot, cap.tokenStart, cap.tokenCount, UnsafeBufferPointer(start: ptr, count: cap.tokenCount * h))
                    }
                }
                prevCaptures.removeAll(keepingCapacity: true)
            }
        }

        var parity = 0
        var curCB: (any MTLCommandBuffer)?
        var curFrameTokens = 0
        var curCaptures: [CapturedTapRange] = []

        func flushFrame() throws {
            guard let cb = curCB else { return }
            cb.commit()
            try drainPrev()
            prevCB = cb
            prevParity = parity
            prevCaptures = curCaptures
            curCB = nil
            curFrameTokens = 0
            curCaptures.removeAll(keepingCapacity: true)
            parity = 1 - parity
        }

        func ensureWindow(for tokenIdx: Int) throws -> QWActivationPingPongStore.WindowSlice {
            let wIdx = tokenIdx / pingPong.windowTokenCap
            if wIdx == activeWindowIdx, let w = activeWindow { return w }
            try flushFrame()
            try drainPrev()
            if let oldW = activeWindow { try pingPong.finishWindowWrite(oldW) }
            let nextW = try pingPong.beginWindow(wIdx, readInput: true)
            activeWindowIdx = wIdx
            activeWindow = nextW
            return nextW
        }

        for rowIdx in 0..<config.rowCount {
            let rowStart = config.rowOffsets[rowIdx]
            let rowLen = config.rowLengths[rowIdx]
            let rowToks64: [Int64]? = hasHyperPLE
                ? (0..<rowLen).map { Int64(config.activeInputIds[rowStart + $0]) } : nil
            var pos = 0
            while pos < rowLen {
                let tokAbs = rowStart + pos
                let win = try ensureWindow(for: tokAbs)
                let winRem = (win.tokenStart + win.tokenCount) - tokAbs
                let take = min(chunkLimit, min(rowLen - pos, winRem))
                if curFrameTokens > 0 && (curFrameTokens + take > effectiveFrameCap || hasHyperPLE) {
                    try flushFrame()
                }
                if curCB == nil {
                    guard let cb = hal.makeCommandBuffer(retained: false) else {
                        throw QWEngineDriverError.state("failed to create pipelined CB at visit \(visitIdx)")
                    }
                    if tapSlot != nil { QWLayerStreamTapMetal.zeroErrFlag(errBufs[parity]) }
                    curCB = cb
                }
                let cb = curCB!
                if pos == 0 {
                    if let st = standard { st.host.encodeResetRowState(cb) }
                    if let hy = hyper { hy.host.encodeResetRowState(cb, layer: hy.lw) }
                }
                if let hy = hyper, let r64 = rowToks64 {
                    try drainPrev()
                    hy.host.stagePLEIfNeeded(layerIndex: physicalLayer, rowTokens: r64, pos: pos, rows: take)
                }

                let localOff = (tokAbs - win.tokenStart) * rowB
                let outTensor: QWTensorValue
                if let st = standard {
                    outTensor = try st.host.encodeLayerChunk(
                        cb: cb, visit: visitIdx, physicalLayer: physicalLayer, weights: st.lw,
                        pos: pos, rows: take,
                        inBuf: win.readBuffer, inByteOffset: win.readByteOffset + localOff,
                        outBuf: win.writeBuffer, outByteOffset: win.writeByteOffset + localOff)
                } else {
                    let hy = hyper!
                    outTensor = try hy.host.encodeLayerChunk(
                        cb: cb, layer: hy.lw, pos: pos, rows: take,
                        inBuf: win.readBuffer, inByteOffset: win.readByteOffset + localOff,
                        outBuf: win.writeBuffer, outByteOffset: win.writeByteOffset + localOff)
                }

                if tapSlot != nil {
                    guard let tEnc = cb.makeComputeCommandEncoder() else {
                        throw QWEngineDriverError.state("failed to create tap capture encoder")
                    }
                    hal.touchKeepAlive(tEnc)
                    let outCols = outTensor.shape.elementCount / max(1, take)
                    let streams = max(1, outCols / max(1, h))
                    if outTensor.shape.dtype == .f32 {
                        try QWLayerStreamTapMetal.encodeF32ToBF16Tap(
                            tEnc, hal: hal,
                            src: outTensor.region.buffer, srcByteOffset: outTensor.region.base + outTensor.offset,
                            dst: tapBufs[parity], dstByteOffset: 0,
                            errFlag: errBufs[parity], rows: take, hidden: h,
                            streams: streams, meanStreams: streams > 1,
                            dstRowStride: h, dstRowOffset: curFrameTokens)
                    } else {
                        try QWLayerStreamTapMetal.encodeF16ToBF16Cast(
                            tEnc, hal: hal,
                            src: outTensor.region.buffer, srcByteOffset: outTensor.region.base + outTensor.offset,
                            dst: tapBufs[parity], dstByteOffset: curFrameTokens * h * 2,
                            errFlag: errBufs[parity], count: take * h)
                    }
                    tEnc.endEncoding()
                    curCaptures.append(CapturedTapRange(tokenStart: tokAbs, tokenCount: take, dstRowOffset: curFrameTokens))
                }
                curFrameTokens += take
                pos += take
            }
        }
        try flushFrame()
        try drainPrev()
        if let oldW = activeWindow { try pingPong.finishWindowWrite(oldW) }
    }

    static func executeInk2Visit(
        hal: QWHal,
        visitIdx: Int,
        physicalLayer: Int,
        config: QWLayerStreamTapConfig,
        pingPong: QWActivationPingPongStore,
        tapSlot: Int?,
        tapBuf: any MTLBuffer,
        callbacks: QWLayerStreamTapCallbacks,
        host: QWInkling2StreamingHost,
        weights: QWInkling2Weights.LayerWeights,
        preState: QWInkling2StreamingHost.LoopVisitState
    ) throws -> QWInkling2StreamingHost.LoopVisitState {
        let h = host.descriptor.hidden
        let rowB = pingPong.layout.rowBytes
        let chunkLimit = host.session.maxChunk
        var activeWindowIdx = -1
        var activeWindow: QWActivationPingPongStore.WindowSlice?
        var finalPostState = preState

        for rowIdx in 0..<config.rowCount {
            let rowStart = config.rowOffsets[rowIdx]
            let rowLen = config.rowLengths[rowIdx]
            var pos = 0
            while pos < rowLen {
                let tokAbs = rowStart + pos
                let wIdx = tokAbs / pingPong.windowTokenCap
                if wIdx != activeWindowIdx {
                    if let oldW = activeWindow { try pingPong.finishWindowWrite(oldW) }
                    activeWindow = try pingPong.beginWindow(wIdx, readInput: true)
                    activeWindowIdx = wIdx
                }
                let win = activeWindow!
                let winRem = (win.tokenStart + win.tokenCount) - tokAbs
                let take = min(chunkLimit, min(rowLen - pos, winRem))
                let localOff = (tokAbs - win.tokenStart) * rowB

                guard let cb = hal.makeCommandBuffer(retained: false) else {
                    throw QWInkling2Error.badState("failed to create Inkling-2 CB at visit \(visitIdx)")
                }
                if pos == 0 { host.encodeResetRowState(cb) }
                let postState = try host.encodeVisitChunk(
                    cb: cb, visit: visitIdx, physicalLayer: physicalLayer, weights: weights,
                    tokenStart: tokAbs, posOffset: pos, rows: take,
                    preState: preState, pingPong: pingPong,
                    inBuf: win.readBuffer, inByteOffset: win.readByteOffset + localOff,
                    outBuf: win.writeBuffer, outByteOffset: win.writeByteOffset + localOff,
                    captureTapBuf: tapSlot != nil ? tapBuf : nil,
                    tapSlot: tapSlot != nil ? 0 : nil)
                cb.commit()
                cb.waitUntilCompleted()
                if cb.error != nil || cb.status == .error {
                    throw hal.annotatedCommandBufferError(cb, context: "Inkling-2 layer-stream visit \(visitIdx) failed")
                }
                try host.persistVisitAuxPlanes(
                    visit: visitIdx, physicalLayer: physicalLayer,
                    tokenStart: tokAbs, rows: take, postState: postState, pingPong: pingPong)
                finalPostState = postState

                if let slot = tapSlot {
                    let ptr = tapBuf.contents().assumingMemoryBound(to: UInt16.self)
                    try withExtendedLifetime(tapBuf) {
                        if let bad = QWLayerStreamTapMetal.verifyBF16Finite(ptr, count: take * h) {
                            throw QWTapExportError.nonFiniteTap(rowIndex: rowIdx, tokenOffset: pos + bad / h, elementIndex: bad % h)
                        }
                        try callbacks.onTargetTapSlice?(slot, tokAbs, take, UnsafeBufferPointer(start: ptr, count: take * h))
                    }
                }
                pos += take
            }
        }
        if let oldW = activeWindow { try pingPong.finishWindowWrite(oldW) }
        return finalPostState
    }
}
