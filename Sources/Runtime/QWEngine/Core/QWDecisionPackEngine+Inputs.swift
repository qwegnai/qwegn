// QWDecisionPackEngine+Inputs.swift — GPU/CPU input embedding staging and group-id encoding for decision packs.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL

extension QWDecisionPackEngine {
    func encodeBackboneInputs(
        enc: any MTLComputeCommandEncoder,
        items: [PreparedDecisionSeq],
        seqOffsets: [Int],
        totalSeqLen: Int,
        hidden: Int,
        paddedElems: Int,
        x16: inout QWTensorValue,
        normed16: inout QWTensorValue,
        residualF32: QWTensorValue?
    ) throws -> [Int32] {
        var flatGroupIds = [Int32]()
        flatGroupIds.reserveCapacity(totalSeqLen)
        let hasAnyVis = items.contains { !$0.visualSpans.isEmpty }
        let useGPUEmbed = (weights.posEmbedBF16 == nil) && (!hasAnyVis || (hidden % 2 == 0))
        if useGPUEmbed {
            var flatTokens = [Int32]()
            flatTokens.reserveCapacity(totalSeqLen)
            var visOverlays: [(dstElemOff: Int, countElems: Int, feats: [Float])] = []
            for (idx, item) in items.enumerated() {
                for tok in item.tokens {
                    flatTokens.append(Int32(max(0, min(descriptor.vocab - 1, tok))))
                }
                for span in item.visualSpans {
                    let count = min(span.tokenCount, span.embeddings.count / hidden)
                    if count > 0 {
                        visOverlays.append(((seqOffsets[idx] + span.tokenOffset) * hidden, count * hidden, span.embeddings))
                    }
                }
                flatGroupIds.append(contentsOf: buildGroupIds(
                    seqLen: item.tokens.count, stateEndPos: item.stateEndPos, questionSpans: item.questionSpans
                ))
            }
            let tokTensor = try scratchArena.tensorI32(key: "inputTokens", values: flatTokens, shape: [totalSeqLen])
            let psoEmbed = try hal.pipeline("qwg_mtp_embed_bf16")
            var vocabU = UInt32(descriptor.vocab), hiddenU = UInt32(hidden)
            enc.setComputePipelineState(psoEmbed)
            weights.embedTokens.bind(enc, index: 0)
            tokTensor.bind(enc, index: 1)
            x16.bind(enc, index: 2)
            enc.setBytes(&vocabU, length: 4, index: 3)
            enc.setBytes(&hiddenU, length: 4, index: 4)
            enc.dispatchThreads(
                MTLSize(width: hidden, height: totalSeqLen, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(hidden, 256), height: 1, depth: 1)
            )
            enc.memoryBarrier(scope: .buffers)
            if !visOverlays.isEmpty {
                let totalVisElems = visOverlays.reduce(0) { $0 + $1.countElems }
                let visStage = try scratchArena.tensor(key: "visEmbedStage16", shape: [totalVisElems], dtype: .f16)
                let dstPtr = visStage.region.pointer.advanced(by: visStage.offset).assumingMemoryBound(to: Float16.self)
                let copyPSO = try hal.pipeline("qwg_verify_copy")
                var cursor = 0
                for ov in visOverlays {
                    withExtendedLifetime(visStage.region.buffer) {
                        for i in 0..<ov.countElems { dstPtr[cursor + i] = Float16(ov.feats[i]) }
                    }
                    let srcSlice = visStage.slice(byteOffset: cursor * 2, count: ov.countElems, dtype: .f16)
                    let dstSlice = x16.slice(byteOffset: ov.dstElemOff * 2, count: ov.countElems, dtype: .f16)
                    var wordsU = UInt32(ov.countElems / 2)
                    enc.setComputePipelineState(copyPSO)
                    srcSlice.bind(enc, index: 0); dstSlice.bind(enc, index: 1)
                    enc.setBytes(&wordsU, length: 4, index: 2)
                    enc.dispatchThreads(MTLSize(width: Int(wordsU), height: 1, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: min(256, Int(wordsU)), height: 1, depth: 1))
                    cursor += ov.countElems
                }
                enc.memoryBarrier(scope: .buffers)
            }
        } else {
            for (idx, item) in items.enumerated() {
                let xSlice = x16.slice(byteOffset: seqOffsets[idx] * hidden * 2, count: item.tokens.count * hidden, dtype: .f16)
                fillInputEmbeddings(tokens: item.tokens, visualSpans: item.visualSpans, into: xSlice)
                flatGroupIds.append(contentsOf: buildGroupIds(
                    seqLen: item.tokens.count, stateEndPos: item.stateEndPos, questionSpans: item.questionSpans
                ))
            }
        }
        if let embNorm = weights.embedNorm {
            try encodeNormTensor(enc, x16: x16, norm: embNorm, out16: normed16, rows: totalSeqLen, hidden: hidden)
            swap(&x16, &normed16)
        }
        if let residualF32 {
            try QWGemm.encodeCastF16ToF32(enc, hal: hal, x16: x16, y32: residualF32, count: paddedElems)
            enc.memoryBarrier(scope: .buffers)
        }
        return flatGroupIds
    }

    func fillInputEmbeddings(
        tokens: [Int],
        visualSpans: [QWVisualSpan],
        into x16: QWTensorValue
    ) {
        let hidden = descriptor.hidden
        let embPtr = weights.embedTokens.region.pointer.advanced(by: weights.embedTokens.offset).assumingMemoryBound(to: UInt16.self)
        let posPtr = weights.posEmbedBF16.map { $0.region.pointer.advanced(by: $0.offset).assumingMemoryBound(to: UInt16.self) }
        let posRows = weights.posEmbedBF16?.shape.dims.first ?? 0
        let dstPtr = x16.region.pointer.advanced(by: x16.offset).assumingMemoryBound(to: Float16.self)
        withExtendedLifetime(x16.region.buffer) {
            for (rowIdx, tok) in tokens.enumerated() {
                let clampedTok = max(0, min(descriptor.vocab - 1, tok))
                let srcRow = embPtr.advanced(by: clampedTok * hidden)
                let dstRow = dstPtr.advanced(by: rowIdx * hidden)
                if let posPtr, posRows > 0 {
                    let pRow = posPtr.advanced(by: (rowIdx % posRows) * hidden)
                    for d in 0..<hidden {
                        let eVal = Float(bitPattern: UInt32(srcRow[d]) << 16)
                        let pVal = Float(bitPattern: UInt32(pRow[d]) << 16)
                        dstRow[d] = Float16(eVal + pVal)
                    }
                } else {
                    for d in 0..<hidden {
                        dstRow[d] = Float16(Float(bitPattern: UInt32(srcRow[d]) << 16))
                    }
                }
            }
            for span in visualSpans {
                let feats = span.embeddings
                let count = min(span.tokenCount, feats.count / hidden)
                for localRow in 0..<count {
                    let dstRow = dstPtr.advanced(by: (span.tokenOffset + localRow) * hidden)
                    let srcOff = localRow * hidden
                    for d in 0..<hidden { dstRow[d] = Float16(feats[srcOff + d]) }
                }
            }
        }
    }

    func buildGroupIds(seqLen: Int, stateEndPos: Int, questionSpans: [Range<Int>]) -> [Int32] {
        if questionSpans.isEmpty && stateEndPos <= 0 {
            return [Int32](repeating: 0, count: seqLen)
        }
        var groups = [Int32](repeating: 0, count: seqLen)
        for (qIdx, span) in questionSpans.enumerated() {
            let lo = max(0, span.lowerBound)
            let hi = min(seqLen, span.upperBound)
            for p in lo..<hi { groups[p] = Int32(qIdx + 1) }
        }
        return groups
    }
}
