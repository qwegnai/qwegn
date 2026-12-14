// QWInkling2Runtime+TapExport.swift — Streaming prefill tap & teacher top-K export for Inkling-2 runtimes.

import Foundation
import Metal
import QWCore
import QWHAL
import QWHead
import QWQuant

extension QWInkling2Runtime {
    func exportPrefillTaps(
        sequences: [[Int]],
        targetLayerIds: [Int],
        virtualLayerCapture _: Bool,
        topK: Int,
        hcTapReduction _: String = "stream_mean",
        onChunk: (_ rowIndex: Int, _ chunk: QWTapExportChunk) throws -> Void
    ) throws {
        guard !sequences.isEmpty else { return }
        let vHead = ink2.unpaddedVocabSize
        guard topK >= 0, topK <= vHead else {
            throw QWTapExportError.invalidLayers("topK \(topK) out of range 0...\(vHead)")
        }
        let visitCount = session.executionPlan.count
        let visitBound = visitCount + 1
        guard !targetLayerIds.isEmpty, Set(targetLayerIds).count == targetLayerIds.count else {
            throw QWTapExportError.invalidLayers("targetLayerIds must be non-empty and unique")
        }
        for lid in targetLayerIds where !(0..<visitBound).contains(lid) {
            throw QWTapExportError.invalidLayers("Inkling-2 tap visit \(lid) out of range 0..<\(visitBound)")
        }
        for (rowIdx, seq) in sequences.enumerated() {
            guard !seq.isEmpty else { throw QWTapExportError.emptySequence(rowIndex: rowIdx) }
            guard seq.count <= capacity else {
                throw QWEngineDriverError.posBeyondTable(seq.count)
            }
            for tok in seq where tok < 0 || tok >= descriptor.vocab {
                throw QWModuleError.invalidToken(tok)
            }
        }

        let reentryVisits = targetLayerIds.filter { v in
            v < visitCount && session.executionPlan[v] == ink2.loopCoreStart && v != ink2.loopCoreStart
        }
        if !reentryVisits.isEmpty {
            let msg = "warning: Inkling-2 tap visits \(reentryVisits) land on loop-core re-entry (preludeBuf reset)\n"
            FileHandle.standardError.write(Data(msg.utf8))
        }

        try execLock.withLock {
            let hidden = descriptor.hidden
            let kTaps = targetLayerIds.count
            let maxBufferBytes = 256 << 20
            let bytesPerRow = max(1, kTaps * hidden * 2)
            let effectiveChunk = min(session.maxChunk, max(1, maxBufferBytes / bytesPerRow))
            let tapBufBytes = max(16, effectiveChunk * kTaps * hidden * 2)
            guard let tapBuf = hal.device.makeBuffer(length: tapBufBytes, options: .storageModeShared) else {
                throw QWEngineError.state("failed to allocate \(tapBufBytes)-byte Inkling-2 tap export buffer")
            }

            var tapsBF16 = [UInt16](repeating: 0, count: effectiveChunk * kTaps * hidden)
            var topKIds = [Int32](repeating: 0, count: topK > 0 ? effectiveChunk * topK : 0)
            var topKLps = [UInt16](repeating: 0, count: topK > 0 ? effectiveChunk * topK : 0)
            let sampler = QWSampler(config: .greedy)

            for (rowIdx, seq) in sequences.enumerated() {
                session.primarySlotState.resetConvStates()
                resetSharedAuxOperators()
                var pos = 0
                while pos < seq.count {
                    let chunkRows = min(effectiveChunk, seq.count - pos)
                    let tokSlice = Array(seq[pos..<(pos + chunkRows)])
                    do {
                        try withGPUTurn {
                            try forwardPass.forward(
                                tokens: tokSlice,
                                posOffset: pos,
                                runHeadRows: 0,
                                greedyHead: false,
                                updateState: true,
                                captureTapBuf: tapBuf,
                                tapVisits: targetLayerIds,
                                useLSA: false,
                                forceDenseAttention: true,
                                captureFinalNorm: topK > 0,
                                moeSpecBudget: 0
                            )
                        }
                    } catch {
                        recoverFromCommandQueueFaultIfNeeded(error)
                        throw error
                    }

                    let srcPtr = tapBuf.contents().assumingMemoryBound(to: UInt16.self)
                    var nonFinite: (tok: Int, elem: Int)?
                    withExtendedLifetime(tapBuf) {
                        tapsBF16.withUnsafeMutableBufferPointer { dstBuf in
                            guard let dst = dstBuf.baseAddress else { return }
                            for tok in 0..<chunkRows {
                                let dstRowBase = tok * kTaps * hidden
                                for s in 0..<kTaps {
                                    let srcOff = (s * chunkRows + tok) * hidden
                                    let dstOff = dstRowBase + s * hidden
                                    for d in 0..<hidden {
                                        let bits = srcPtr[srcOff + d]
                                        if (bits & 0x7F80) == 0x7F80 {
                                            nonFinite = (tok, s * hidden + d)
                                            return
                                        }
                                        dst[dstOff + d] = bits
                                    }
                                }
                            }
                        }
                    }
                    if let bad = nonFinite {
                        throw QWTapExportError.nonFiniteTap(
                            rowIndex: rowIdx,
                            tokenOffset: pos + bad.tok,
                            elementIndex: bad.elem
                        )
                    }

                    if topK > 0 {
                        var r0 = 0
                        while r0 < chunkRows {
                            let m = min(16, chunkRows - r0)
                            do {
                                try withGPUTurn {
                                    try forwardPass.projectFinalNormLogits(startRow: r0, count: m)
                                }
                            } catch {
                                recoverFromCommandQueueFaultIfNeeded(error)
                                throw error
                            }
                            let lPtr = session.logitsF32Buf.contents().assumingMemoryBound(to: Float.self)
                            try withExtendedLifetime(session.logitsF32Buf) {
                                try topKIds.withUnsafeMutableBufferPointer { idBuf in
                                    try topKLps.withUnsafeMutableBufferPointer { lpBuf in
                                        for row in 0..<m {
                                            let rowLogits = UnsafeBufferPointer(
                                                start: lPtr.advanced(by: row * vHead), count: vHead
                                            )
                                            let outOff = (r0 + row) * topK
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
                                                    tokenOffset: pos + r0 + row
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                            r0 += m
                        }
                    }

                    let tapCount = chunkRows * kTaps * hidden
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
}
