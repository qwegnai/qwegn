// QWDecisionPackEngine+Inputs.swift — GPU/CPU input embedding staging, posIds, and group-id encoding.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWDecision
import QWGEMM
import QWHAL

extension QWDecisionPackEngine {
    struct PreparedPositionMeta {
        let flatPosIds: [Int32]
        let maxPosId: Int
        let needsIndexedRoPE: Bool
    }

    func encodeBackboneInputs(
        enc: any MTLComputeCommandEncoder,
        items: [PreparedDecisionSeq],
        seqOffsets: [Int],
        totalSeqLen: Int,
        tileRows: Int,
        hidden: Int,
        paddedElems: Int,
        x16: QWTensorValue,
        normedTile16: QWTensorValue,
        scratchTile32: QWTensorValue,
        residualF32: QWTensorValue?
    ) throws -> (groupIds: [Int32], posMeta: PreparedPositionMeta) {
        var flatGroupIds = [Int32]()
        flatGroupIds.reserveCapacity(totalSeqLen)
        let posMeta = buildPositionMeta(items: items, totalSeqLen: totalSeqLen)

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
            switch weights.embedTokens {
            case .bf16(let embT):
                let psoEmbed = try hal.pipeline("qwg_mtp_embed_bf16")
                var vocabU = UInt32(descriptor.vocab), hiddenU = UInt32(hidden)
                enc.setComputePipelineState(psoEmbed)
                embT.bind(enc, index: 0)
                tokTensor.bind(enc, index: 1)
                x16.bind(enc, index: 2)
                enc.setBytes(&vocabU, length: 4, index: 3)
                enc.setBytes(&hiddenU, length: 4, index: 4)
                enc.dispatchThreads(
                    MTLSize(width: hidden, height: totalSeqLen, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: min(hidden, 256), height: 1, depth: 1)
                )
                enc.memoryBarrier(scope: .buffers)
            case .quant(let view):
                let step = max(1, tileRows)
                var rowOff = 0
                while rowOff < totalSeqLen {
                    let tLen = min(step, totalSeqLen - rowOff)
                    let tokSlice = tokTensor.slice(byteOffset: rowOff * 4, count: tLen, dtype: .i32)
                    let tmp32 = scratchTile32.slice(byteOffset: 0, count: tLen * hidden, dtype: .f32)
                    let dst16 = x16.slice(byteOffset: rowOff * hidden * 2, count: tLen * hidden, dtype: .f16)
                    try QWGemmAQ.encodeEmbedAQ(
                        enc, hal: hal, blocks: view.blocks, token: tokSlice, out: tmp32,
                        hidden: hidden, hc: 1, bits: view.containerKind.bits,
                        group: view.containerKind.groupSize, rows: tLen
                    )
                    enc.memoryBarrier(scope: .buffers)
                    try QWGemm.encodeCast(enc, hal: hal, x32: tmp32, y16: dst16, count: tLen * hidden)
                    enc.memoryBarrier(scope: .buffers)
                    rowOff += tLen
                }
            }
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
                try fillInputEmbeddings(tokens: item.tokens, visualSpans: item.visualSpans, into: xSlice)
                flatGroupIds.append(contentsOf: buildGroupIds(
                    seqLen: item.tokens.count, stateEndPos: item.stateEndPos, questionSpans: item.questionSpans
                ))
            }
        }
        if let embNorm = weights.embedNorm {
            try encodeInPlaceTiledNorm(
                enc, x16: x16, norm: embNorm, tmpTile16: normedTile16,
                totalRows: totalSeqLen, tileRows: tileRows, hidden: hidden
            )
        }
        if let residualF32 {
            try QWGemm.encodeCastF16ToF32(enc, hal: hal, x16: x16, y32: residualF32, count: paddedElems)
            enc.memoryBarrier(scope: .buffers)
        }
        return (flatGroupIds, posMeta)
    }

    func encodeInPlaceTiledNorm(
        _ enc: any MTLComputeCommandEncoder,
        x16: QWTensorValue,
        norm: QWDecisionNormTensor,
        tmpTile16: QWTensorValue,
        totalRows: Int,
        tileRows: Int,
        hidden: Int
    ) throws {
        let copyPSO = try hal.pipeline("qwg_verify_copy")
        let step = max(1, tileRows)
        var rowOff = 0
        while rowOff < totalRows {
            let tLen = min(step, totalRows - rowOff)
            let elemCount = tLen * hidden
            let xSlice = x16.slice(byteOffset: rowOff * hidden * 2, count: elemCount, dtype: .f16)
            let tmpSlice = tmpTile16.slice(byteOffset: 0, count: elemCount, dtype: .f16)
            try encodeNormTensor(enc, x16: xSlice, norm: norm, out16: tmpSlice, rows: tLen, hidden: hidden)
            var wordsU = UInt32(elemCount / 2)
            enc.setComputePipelineState(copyPSO)
            tmpSlice.bind(enc, index: 0)
            xSlice.bind(enc, index: 1)
            enc.setBytes(&wordsU, length: 4, index: 2)
            enc.dispatchThreads(
                MTLSize(width: Int(wordsU), height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(256, Int(wordsU)), height: 1, depth: 1)
            )
            enc.memoryBarrier(scope: .buffers)
            rowOff += tLen
        }
    }

    func fillInputEmbeddings(
        tokens: [Int],
        visualSpans: [QWVisualSpan],
        into x16: QWTensorValue
    ) throws {
        guard case .bf16(let embT) = weights.embedTokens else {
            throw QWDecisionError.backendFailed("CPU embedding fallback requires BF16 embed_tokens")
        }
        let hidden = descriptor.hidden
        let embPtr = embT.region.pointer.advanced(by: embT.offset).assumingMemoryBound(to: UInt16.self)
        let posPtr = weights.posEmbedBF16.map { $0.region.pointer.advanced(by: $0.offset).assumingMemoryBound(to: UInt16.self) }
        let posRows = weights.posEmbedBF16?.shape.dims.first ?? 0
        let dstPtr = x16.region.pointer.advanced(by: x16.offset).assumingMemoryBound(to: Float16.self)
        withExtendedLifetime(x16.region.buffer) {
            withExtendedLifetime(embT.region.buffer) {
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
    }

    func buildPositionMeta(items: [PreparedDecisionSeq], totalSeqLen: Int) -> PreparedPositionMeta {
        let hasCustomPos = items.contains { $0.positionIds != nil }
        let needsIndexed = hasCustomPos || (descriptor.queryPosScaling != nil) || (items.count > 1)
        guard needsIndexed else {
            return PreparedPositionMeta(flatPosIds: [], maxPosId: 0, needsIndexedRoPE: false)
        }
        var flat = [Int32]()
        flat.reserveCapacity(totalSeqLen)
        var maxPos = 0
        for item in items {
            if let pids = item.positionIds, pids.count == item.tokens.count {
                for p in pids {
                    let clamped = max(0, p)
                    if clamped > maxPos { maxPos = clamped }
                    flat.append(Int32(clamped))
                }
            } else {
                for p in 0..<item.tokens.count {
                    if p > maxPos { maxPos = p }
                    flat.append(Int32(p))
                }
            }
        }
        return PreparedPositionMeta(flatPosIds: flat, maxPosId: maxPos, needsIndexedRoPE: true)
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

    func allocateBackboneBuffers(
        totalSeqLen: Int,
        tileRows: Int,
        isTiled: Bool
    ) throws -> DecisionBackboneBuffers {
        let hidden = descriptor.hidden
        let ffnDim = descriptor.denseIntermediate ?? descriptor.hidden
        let qHeads = descriptor.qHeads
        let kvHeads = descriptor.kvHeads
        let headDim = descriptor.headDim
        let effTile = max(1, min(totalSeqLen, tileRows))
        let paddedElems = max(8, qwAlignUp(totalSeqLen * hidden, 8))
        let tilePadded = max(8, qwAlignUp(effTile * hidden, 8))

        let hasConv = weights.layers.contains { if case .conv = $0.op { return true } else { return false } }
        let hasGate = weights.layers.contains {
            if case .attn(let aw) = $0.op { return aw.gateProj != nil }
            return false
        }
        let isLayerNorm = {
            if case .layerNorm = descriptor.normKind { return true }
            return false
        }()
        let allSandwichRMS = !isLayerNorm && weights.layers.allSatisfy {
            $0.postBlockNorm != nil && $0.postFFNNorm != nil
        }
        let minTileRows = isTiled
            ? ((totalSeqLen % effTile == 0) ? effTile : (totalSeqLen % effTile))
            : totalSeqLen
        let needsFFNGu = weights.layers.contains { layer in
            guard let w13 = layer.w13 else { return false }
            return !canUseFusedDenseSwiGLU(w13: w13, w2: layer.w2, ffnDim: ffnDim)
                && !canUseFusedBF16SwiGLU(w13: w13, w2: layer.w2, ffnDim: ffnDim, rows: minTileRows)
        }
        let needsWideScratch32 = weights.layers.contains { layer in
            func needsNonMMA(_ w: QWLinearWeight?) -> Bool {
                guard case .quant(let v) = w else { return false }
                return !(hal.caps.supportsSimdgroupMMA && v.k % 64 == 0)
            }
            return needsNonMMA(layer.w13) || needsNonMMA(layer.w1)
        }
        let scratch32Cols = needsWideScratch32
            ? max(2 * ffnDim, max(hasConv ? 3 * hidden : hidden, qHeads * headDim))
            : max(hidden, qHeads * headDim)

        try validateScratchAdmission(
            totalSeqLen: totalSeqLen, effTile: effTile, hidden: hidden, ffnDim: ffnDim,
            qDim: qHeads * headDim, kvDim: kvHeads * headDim,
            hasResidualF32: !allSandwichRMS, hasConv: hasConv, hasFFNGu: needsFFNGu, scratch32Cols: scratch32Cols
        )

        let useTransient = isTiled || totalSeqLen > 4096
        func allocFull(_ key: String, shape: [Int], dtype: QWDType) throws -> QWTensorValue {
            useTransient
                ? try scratchArena.transientTensor(shape: shape, dtype: dtype)
                : try scratchArena.tensor(key: key, shape: shape, dtype: dtype)
        }
        func allocTile(_ key: String, shape: [Int], dtype: QWDType) throws -> QWTensorValue {
            try scratchArena.tensor(key: key, shape: shape, dtype: dtype)
        }

        let x16 = try allocFull("x16", shape: [paddedElems], dtype: .f16)
        let residualF32 = !allSandwichRMS ? (try allocFull("residualF32", shape: [paddedElems], dtype: .f32)) : nil
        let kRot16 = try allocFull("kRot16", shape: [totalSeqLen, kvHeads * headDim], dtype: .f16)
        let vBuf16 = try allocFull("vBuf16", shape: [totalSeqLen, kvHeads * headDim], dtype: .f16)
        let convBcx16 = hasConv ? (try allocFull("convBcx16", shape: [totalSeqLen, 3 * hidden], dtype: .f16)) : nil
        let convOut16 = hasConv ? (try allocFull("convOut16", shape: [totalSeqLen, hidden], dtype: .f16)) : nil

        let normedTile16 = try allocTile("normedTile16", shape: [tilePadded], dtype: .f16)
        let branchTile16 = try allocTile("branchTile16", shape: [tilePadded], dtype: .f16)
        let ffnGuTile16 = needsFFNGu
            ? (try allocTile("ffnGuTile16", shape: [effTile, 2 * ffnDim], dtype: .f16))
            : (try allocTile("ffnGuTile16", shape: [8], dtype: .f16))
        let ffnActTile16 = try allocTile("ffnActTile16", shape: [effTile, ffnDim], dtype: .f16)
        let qDim = qHeads * headDim
        let kvDim = kvHeads * headDim
        let qkvTile16 = try allocTile("qkvTile16", shape: [effTile, qDim + 2 * kvDim], dtype: .f16)
        let qTile16 = qkvTile16.slice(byteOffset: 0, count: effTile * qDim, dtype: .f16)
        let qRotTile16 = try allocTile("qRotTile16", shape: [effTile, qDim], dtype: .f16)
        let kTile16 = qkvTile16.slice(byteOffset: effTile * qDim * 2, count: effTile * kvDim, dtype: .f16)
        let attnOutTile16 = try allocTile("attnOutTile16", shape: [effTile, qDim], dtype: .f16)
        let gateTile16 = hasGate
            ? (try allocTile("gateTile16", shape: [max(8, qwAlignUp(effTile * qHeads, 8))], dtype: .f16))
            : nil
        let scratchTile32 = try allocTile("scratchTile32", shape: [effTile * scratch32Cols], dtype: .f32)

        return DecisionBackboneBuffers(
            x16: x16, residualF32: residualF32,
            normedTile16: normedTile16, branchTile16: branchTile16,
            ffnGuTile16: ffnGuTile16, ffnActTile16: ffnActTile16,
            qkvTile16: qkvTile16,
            qTile16: qTile16, qRotTile16: qRotTile16,
            kTile16: kTile16, kRot16: kRot16, vBuf16: vBuf16,
            attnOutTile16: attnOutTile16,
            convBcx16: convBcx16, convOut16: convOut16, gateTile16: gateTile16,
            scratchTile32: scratchTile32,
            totalSeqLen: totalSeqLen, tileRows: effTile, paddedElems: paddedElems,
            isTiled: isTiled, isLayerNorm: isLayerNorm
        )
    }

    private func validateScratchAdmission(
        totalSeqLen: Int,
        effTile: Int,
        hidden: Int,
        ffnDim: Int,
        qDim: Int,
        kvDim: Int,
        hasResidualF32: Bool,
        hasConv: Bool,
        hasFFNGu: Bool,
        scratch32Cols: Int
    ) throws {
        let fullPerTokBytes = hidden * 2 + (hasResidualF32 ? hidden * 4 : 0)
            + kvDim * 4 + (hasConv ? hidden * 8 : 0)
        let ffnBytesPerRow = ffnDim * (hasFFNGu ? 6 : 2)
        let tileBytes = effTile * (hidden * 4 + ffnBytesPerRow + qDim * 6 + kvDim * 2 + scratch32Cols * 4)
        let neededBytes = totalSeqLen * fullPerTokBytes + tileBytes
        // Only enforce UMA admission for large >= 512 MiB scratch slabs so synthetic CI fixtures never trip.
        guard neededBytes >= (512 << 20) else { return }
        let workingSet = Int(hal.device.recommendedMaxWorkingSetSize)
        let allocated = Int(hal.device.currentAllocatedSize)
        let headroom = max(0, workingSet - allocated)
        guard headroom > 0, neededBytes > headroom else { return }
        let safeTokens = max(256, (max(0, headroom - tileBytes) / max(1, fullPerTokBytes)))
        throw QWDecisionError.contextOverflow(tokens: totalSeqLen, limit: safeTokens)
    }
}
