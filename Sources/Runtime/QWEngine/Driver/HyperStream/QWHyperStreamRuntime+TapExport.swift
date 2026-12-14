// QWHyperStreamRuntime+TapExport.swift — Streaming prefill tap & teacher top-K export for HyperStream runtimes.

import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWMTP
import QWQuant

extension QWHyperStreamRuntime {
    func exportPrefillTaps(
        sequences: [[Int]],
        targetLayerIds: [Int],
        virtualLayerCapture: Bool,
        topK: Int,
        hcTapReduction: String = "stream_mean",
        onChunk: (_ rowIndex: Int, _ chunk: QWTapExportChunk) throws -> Void
    ) throws {
        guard !sequences.isEmpty else { return }
        guard topK >= 0, topK <= vocab else {
            throw QWTapExportError.invalidLayers("topK \(topK) out of range 0...\(vocab)")
        }
        for (rowIdx, seq) in sequences.enumerated() {
            guard !seq.isEmpty else { throw QWTapExportError.emptySequence(rowIndex: rowIdx) }
            guard seq.count <= activeCapacity else {
                throw QWEngineDriverError.posBeyondTable(seq.count)
            }
            for tok in seq where tok < 0 || tok >= vocab {
                throw QWModuleError.invalidToken(tok)
            }
        }

        let hcMode = QWDFlashConfig.HCTapReduction(rawValue: hcTapReduction) ?? .streamMean
        try batchScheduler.runExclusive {
            wipeSessionState()
            defer {
                wipeSessionState()
                evictPrefillScratchIfNeeded()
            }

            let maxSeqLen = sequences.map(\.count).max() ?? 1
            let desiredMaxRows = max(1, min(dynamicMaxPrefillRows, maxSeqLen))
            let (sink, effectiveCap) = try QWTapCaptureSink.makeUnrotated(
                hal: hal,
                geometry: geometry,
                targetLayerIds: targetLayerIds,
                virtualLayerCapture: virtualLayerCapture,
                maxRows: desiredMaxRows,
                hcTapReduction: hcMode
            )
            let kTaps = targetLayerIds.count
            var tapsBF16 = [UInt16](repeating: 0, count: effectiveCap * kTaps * hidden)
            var topKIds = [Int32](repeating: 0, count: topK > 0 ? effectiveCap * topK : 0)
            var topKLps = [UInt16](repeating: 0, count: topK > 0 ? effectiveCap * topK : 0)
            let sampler = QWSampler(config: .greedy)

            for (rowIdx, seq) in sequences.enumerated() {
                if rowIdx > 0 { wipeSessionState() }
                let history = seq.map(Int64.init)
                var pos = 0
                while pos < seq.count {
                    let rem = seq.count - pos
                    let chunkRows: Int
                    if rem == 1 {
                        chunkRows = 1
                    } else {
                        let stepCap = min(effectiveCap, dynamicPrefillChunkRows(forTotalTokens: rem))
                        if rem > stepCap && rem - stepCap == 1 && stepCap >= 3 {
                            chunkRows = stepCap - 1
                        } else {
                            chunkRows = max(1, min(stepCap, rem))
                        }
                    }

                    if chunkRows == 1 {
                        arena.write(head.token, from: [Int32(seq[pos])])
                        let prefix = Array(history.prefix(pos + 1))
                        do {
                            try QWTrunkRuntimeSupport.withGPUTurn(arbitrator: gpuTurnArbitrator) {
                                _ = try decodeStack.forwardToken(
                                    history: prefix,
                                    embedTable: embedTable,
                                    head: head,
                                    readStream: false,
                                    skipGreedyLogits: topK == 0,
                                    tapSink: sink
                                )
                            }
                        } catch {
                            recoverFromCommandQueueFault(error)
                            throw error
                        }
                        highWaterPos = max(highWaterPos, pos + 1)
                        if topK > 0 {
                            try extractHyperStreamTopKRows(
                                logitsRows: 1,
                                rowBaseOffset: 0,
                                globalPosBase: pos,
                                rowIdx: rowIdx,
                                topK: topK,
                                sampler: sampler,
                                topKIds: &topKIds,
                                topKLps: &topKLps
                            )
                        }
                    } else {
                        let stack = try ensurePrefillStack(rows: chunkRows, allowShrink: false)
                        do {
                            try QWTrunkRuntimeSupport.withGPUTurn(arbitrator: gpuTurnArbitrator) {
                                _ = try stack.forward(
                                    history: history,
                                    embedTable: embedTable,
                                    head: head,
                                    startPos: pos,
                                    readStream: false,
                                    runHead: false,
                                    tapSink: sink
                                )
                            }
                        } catch {
                            recoverFromCommandQueueFault(error)
                            throw error
                        }
                        highWaterPos = max(highWaterPos, pos + chunkRows)
                        if topK > 0 {
                            var r0 = 0
                            while r0 < chunkRows {
                                let m = min(head.maxRows, chunkRows - r0)
                                do {
                                    try QWTrunkRuntimeSupport.withGPUTurn(arbitrator: gpuTurnArbitrator) {
                                        guard let pair = hal.beginUnretained(.concurrent) else {
                                            throw QWEngineDriverError.state("HyperStream tap export failed to open head CB")
                                        }
                                        let cb = pair.0
                                        let enc = pair.1
                                        let streamSlice = stack.lastStreamTensor.slice(
                                            byteOffset: r0 * width * 4, count: m * width, dtype: .f32
                                        )
                                        let tailInj = stack.lastLayerDeferredInject(rowOffset: r0, rows: m)
                                        try head.encode(
                                            enc, hal: hal, stream: streamSlice,
                                            inInject: tailInj, rows: m, writeLogits: true
                                        )
                                        hal.end(cb, enc)
                                        cb.waitUntilCompleted()
                                        if cb.error != nil || cb.status == .error {
                                            throw hal.annotatedCommandBufferError(
                                                cb, context: "HyperStream tap export head projection failed"
                                            )
                                        }
                                    }
                                } catch {
                                    recoverFromCommandQueueFault(error)
                                    throw error
                                }
                                try extractHyperStreamTopKRows(
                                    logitsRows: m,
                                    rowBaseOffset: r0,
                                    globalPosBase: pos,
                                    rowIdx: rowIdx,
                                    topK: topK,
                                    sampler: sampler,
                                    topKIds: &topKIds,
                                    topKLps: &topKLps
                                )
                                r0 += m
                            }
                        }
                    }

                    let tapCount = chunkRows * kTaps * hidden
                    let tapBuf = sink.buffer.region.buffer
                    let tapRawPtr = tapBuf.contents()
                        .advanced(by: sink.buffer.region.base + sink.buffer.offset)
                        .assumingMemoryBound(to: UInt16.self)
                    let nonFiniteIdx: Int? = withExtendedLifetime(tapBuf) {
                        tapsBF16.withUnsafeMutableBufferPointer { dstBuf in
                            QWBF16.convertF16BufferToBF16CheckingFinite(
                                src: tapRawPtr,
                                dst: dstBuf.baseAddress!,
                                count: tapCount
                            )
                        }
                    }
                    if let bad = nonFiniteIdx {
                        throw QWTapExportError.nonFiniteTap(
                            rowIndex: rowIdx,
                            tokenOffset: pos + bad / max(1, kTaps * hidden),
                            elementIndex: bad
                        )
                    }

                    try tapsBF16.withUnsafeBufferPointer { tapOut in
                        try topKIds.withUnsafeBufferPointer { idOut in
                            try topKLps.withUnsafeBufferPointer { lpOut in
                                let chunk = QWTapExportChunk(
                                    tokenStart: pos,
                                    tokenCount: chunkRows,
                                    tapsBF16U16: UnsafeBufferPointer(start: tapOut.baseAddress, count: tapCount),
                                    topKIndices: topK > 0
                                        ? UnsafeBufferPointer(start: idOut.baseAddress, count: chunkRows * topK)
                                        : UnsafeBufferPointer(start: nil, count: 0),
                                    topKLogprobsF16Bits: topK > 0
                                        ? UnsafeBufferPointer(start: lpOut.baseAddress, count: chunkRows * topK)
                                        : UnsafeBufferPointer(start: nil, count: 0)
                                )
                                try onChunk(rowIdx, chunk)
                            }
                        }
                    }
                    pos += chunkRows
                }
            }
        }
    }

    private func extractHyperStreamTopKRows(
        logitsRows: Int,
        rowBaseOffset: Int,
        globalPosBase: Int,
        rowIdx: Int,
        topK: Int,
        sampler: QWSampler,
        topKIds: inout [Int32],
        topKLps: inout [UInt16]
    ) throws {
        let lPtr = arena.cpuPointer(of: head.logits).assumingMemoryBound(to: Float.self)
        let vCount = vocab
        try withExtendedLifetime(arena) {
            try topKIds.withUnsafeMutableBufferPointer { idBuf in
                try topKLps.withUnsafeMutableBufferPointer { lpBuf in
                    for row in 0..<logitsRows {
                        let rowLogits = UnsafeBufferPointer(start: lPtr.advanced(by: row * vCount), count: vCount)
                        let outOff = (rowBaseOffset + row) * topK
                        do {
                            try sampler.extractTopKLogprobs(
                                logits: rowLogits,
                                topK: topK,
                                intoIndices: idBuf.baseAddress!.advanced(by: outOff),
                                intoLogprobsF16Bits: lpBuf.baseAddress!.advanced(by: outOff)
                            )
                        } catch {
                            throw QWTapExportError.nonFiniteLogits(
                                rowIndex: rowIdx,
                                tokenOffset: globalPosBase + rowBaseOffset + row
                            )
                        }
                    }
                }
            }
        }
    }
}
