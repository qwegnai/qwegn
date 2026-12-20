// DriverTapExport.swift — Streaming prefill tap & teacher top-K logprob export for standard QWEngineDriver.

import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWMTP
import QWQuant

extension QWEngineDriver {
    func extractStandardPrefillTaps(
        sequences: [[Int]],
        targetLayerIds: [Int],
        virtualLayerCapture: Bool,
        topK: Int,
        onChunk: (_ rowIndex: Int, _ chunk: QWTapExportChunk) throws -> Void
    ) throws {
        guard !sequences.isEmpty else { return }
        guard topK >= 0, topK <= geometry.vocab else {
            throw QWTapExportError.invalidLayers("topK \(topK) out of range 0...\(geometry.vocab)")
        }
        for (rowIdx, seq) in sequences.enumerated() {
            guard !seq.isEmpty else { throw QWTapExportError.emptySequence(rowIndex: rowIdx) }
            guard seq.count <= ropeRows else { throw QWEngineDriverError.posBeyondTable(seq.count) }
            for tok in seq where tok < 0 || tok >= geometry.vocab {
                throw QWEngineDriverError.badToken(tok)
            }
        }
        if topK > 0 {
            if geometry.useSandwichNorm && geometry.gatedNormConfig != nil && finalGatedNorm == nil {
                throw QWTapExportError.unsupportedFinalNorm("sandwich norm enabled without finalGatedNorm")
            }
            if let lastP = geometry.executionPlan.last,
               layersW[lastP].mhc != nil,
               let mhcCfg = geometry.mhcConfig,
               lastP != mhcCfg.end - 1 {
                throw QWTapExportError.unsupportedFinalNorm("final layer \(lastP) is mHC before mHC exit \(mhcCfg.end - 1)")
            }
        }

        try withDriverGenerateLock {
            try requestGate.withRequest(flight: flight) { permit in
                let savedVisualSpans = activeVisualSpans
                let savedConstraint = activeConstraint
                let savedCollectLP = activeCollectLogprobs
                activeVisualSpans = []
                activeConstraint = nil
                activeCollectLogprobs = false
                defer {
                    activeVisualSpans = savedVisualSpans
                    activeConstraint = savedConstraint
                    activeCollectLogprobs = savedCollectLP
                }

                QWGemm.configureDenseNax(temperature: 0, topP: 1, topK: 1)
                if geometry.sharedExpertIntermediate > 0 && !geometry.sharedExpertHasGate,
                   let moeScratch = psc.moe {
                    let gPtr = moeScratch.gate.region.buffer.contents()
                        .advanced(by: moeScratch.gate.region.base + moeScratch.gate.offset)
                        .assumingMemoryBound(to: Float.self)
                    withExtendedLifetime(moeScratch.gate.region.buffer) {
                        for i in 0..<psc.maxChunk { gPtr[i] = 1.0 }
                    }
                }

                let H = geometry.hidden
                let V = geometry.vocab
                let kTaps = targetLayerIds.count
                let (sink, effectiveChunk) = try QWTapCaptureSink.makeUnrotated(
                    hal: hal,
                    geometry: geometry,
                    targetLayerIds: targetLayerIds,
                    virtualLayerCapture: virtualLayerCapture,
                    maxRows: psc.maxChunk
                )

                var tapsBF16 = [UInt16](repeating: 0, count: effectiveChunk * kTaps * H)
                let headBatchCap = 8
                let logitsBuf: (any MTLBuffer)?
                if topK > 0 {
                    let bytes = max(16, headBatchCap * V * MemoryLayout<Float>.stride)
                    guard let buf = hal.device.makeBuffer(length: bytes, options: .storageModeShared) else {
                        throw QWEngineDriverError.state("failed to allocate tap-export logits buffer")
                    }
                    logitsBuf = buf
                } else {
                    logitsBuf = nil
                }

                let sampler = QWSampler(config: .greedy)
                var topKIds = [Int32](repeating: 0, count: topK > 0 ? effectiveChunk * topK : 0)
                var topKLps = [UInt16](repeating: 0, count: topK > 0 ? effectiveChunk * topK : 0)
                let softcap = geometry.finalLogitSoftcapping ?? 0.0
                let logitScale = geometry.logitOutputMultiplier
                let needsHeadFwht: Bool = switch headStorage {
                case .f16, .bf16: hal.weightBasis.rotatesActivations
                case .q4g(let w): hal.weightBasis.rotatesActivations != w.isRotated
                }

                for (rowIdx, tokens) in sequences.enumerated() {
                    let session = try makeSession(promptTokens: tokens.count)
                    defer { finishSession(session) }
                    var pos = 0
                    while pos < tokens.count {
                        let T = min(effectiveChunk, tokens.count - pos)
                        _ = try prefillChunk(
                            session,
                            tokens: tokens,
                            start: pos,
                            count: T,
                            runsHead: false,
                            mode: gdnPrefillMode,
                            permit: permit,
                            exportTapSink: sink
                        )

                        let tapCount = T * kTaps * H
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
                                tokenOffset: pos + bad / max(1, kTaps * H),
                                elementIndex: bad
                            )
                        }

                        if topK > 0, let lBuf = logitsBuf {
                            var r0 = 0
                            while r0 < T {
                                let m = min(headBatchCap, T - r0)
                                let arb = gpuTurnArbitrator
                                arb?.acquirePrimaryStepSync()
                                defer { arb?.releasePrimaryStep() }
                                guard let (cb, enc) = hal.begin() else {
                                    throw QWEngineDriverError.state("tap export failed to open Metal command buffer")
                                }
                                enc.useResource(lBuf, usage: [.read, .write])
                                let xSlice = QWTensorValue(
                                    region: psc.ln1.region,
                                    offset: psc.ln1.offset + r0 * H * 2,
                                    shape: QWTensorShape([m * H], .f16)
                                )
                                let ySlice = QWTensorValue(
                                    region: QWMRegion(buffer: lBuf, base: 0, length: lBuf.length),
                                    offset: 0,
                                    shape: QWTensorShape([m * V], .f32)
                                )
                                if needsHeadFwht {
                                    encodeFwht32Fast(enc, x: xSlice)
                                    enc.memoryBarrier(scope: .buffers)
                                }
                                if m == 1, case .q4g(let weight) = headStorage {
                                    try QWHead.encodeQ4g(
                                        enc, hal: hal, weight: weight, x: xSlice, gs: nil, y: ySlice,
                                        softcap: softcap, logitScale: logitScale
                                    )
                                } else {
                                    try head.encode(
                                        enc, storage: headStorage, x: xSlice, gs: nil, y: ySlice, M: m,
                                        softcap: softcap, logitScale: logitScale
                                    )
                                }
                                if let mm = multimaxParams {
                                    enc.memoryBarrier(scope: .buffers)
                                    try head.encodeMultiMax(enc, logits: ySlice, params: mm, count: m * V)
                                }
                                hal.end(cb, enc)
                                cb.waitUntilCompleted()
                                guard cb.status == .completed, cb.error == nil else {
                                    throw hal.annotatedCommandBufferError(cb, context: "tap export head projection failed")
                                }
                                let lPtr = lBuf.contents().assumingMemoryBound(to: Float.self)
                                try withExtendedLifetime(lBuf) {
                                    try topKIds.withUnsafeMutableBufferPointer { idBuf in
                                        try topKLps.withUnsafeMutableBufferPointer { lpBuf in
                                            for row in 0..<m {
                                                let rowLogits = UnsafeBufferPointer(start: lPtr.advanced(by: row * V), count: V)
                                                let outOff = (r0 + row) * topK
                                                do {
                                                    try sampler.extractTopKLogprobs(
                                                        logits: rowLogits,
                                                        topK: topK,
                                                        intoIndices: idBuf.baseAddress!.advanced(by: outOff),
                                                        intoLogprobsF16Bits: lpBuf.baseAddress!.advanced(by: outOff)
                                                    )
                                                } catch {
                                                    throw QWTapExportError.nonFiniteLogits(rowIndex: rowIdx, tokenOffset: pos + r0 + row)
                                                }
                                            }
                                        }
                                    }
                                }
                                r0 += m
                            }
                        }

                        try tapsBF16.withUnsafeBufferPointer { tapOut in
                            try topKIds.withUnsafeBufferPointer { idOut in
                                try topKLps.withUnsafeBufferPointer { lpOut in
                                    let chunk = QWTapExportChunk(
                                        tokenStart: pos,
                                        tokenCount: T,
                                        tapsBF16U16: UnsafeBufferPointer(start: tapOut.baseAddress, count: tapCount),
                                        topKIndices: topK > 0
                                            ? UnsafeBufferPointer(start: idOut.baseAddress, count: T * topK)
                                            : UnsafeBufferPointer(start: nil, count: 0),
                                        topKLogprobsF16Bits: topK > 0
                                            ? UnsafeBufferPointer(start: lpOut.baseAddress, count: T * topK)
                                            : UnsafeBufferPointer(start: nil, count: 0)
                                    )
                                    try onChunk(rowIdx, chunk)
                                }
                            }
                        }
                        pos += T
                    }
                }
                if prefillScratchEviction.shouldEvict(wiredEngineBytes: arena.committedBytes) {
                    evictPrefillScratch()
                }
            }
        }
    }
}
