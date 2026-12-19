// QWDecisionPackEngine+Forward.swift — Coalesced & layer-chunked Metal 4 forward pass across norms, activations, and heads.

import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWDecision
import QWGEMM
import QWGDN
import QWHAL
import QWHead
import QWMM
import QWNorm
import QWRope

extension QWDecisionPackEngine {
    struct PreparedDecisionSeq: @unchecked Sendable {
        let tokens: [Int]
        let positionIds: [Int]?
        let visualSpans: [QWVisualSpan]
        let encodedImages: [(grid: QWVisionGrid, features: [Float])]
        let topology: QWDecisionModelConfig.AttentionTopology
        let stateEndPos: Int
        let questionSpans: [Range<Int>]
        let markerPositions: [Int]
        let chain: String
        let expandedStateLen: Int
        let origToExpandedPtr: [Int?]
        let origPtrLen: Int
        let slotTargets: [(slotIdx: Int, pos: Int, endPos: Int?, isPtr: Bool)]
    }

    struct DecisionBackboneBuffers: @unchecked Sendable {
        let x16: QWTensorValue
        let residualF32: QWTensorValue?
        let normedTile16: QWTensorValue
        let branchTile16: QWTensorValue
        let ffnGuTile16: QWTensorValue
        let ffnActTile16: QWTensorValue
        let qkvTile16: QWTensorValue
        let qTile16: QWTensorValue
        let qRotTile16: QWTensorValue
        let kTile16: QWTensorValue
        let kRot16: QWTensorValue
        let vBuf16: QWTensorValue
        let attnOutTile16: QWTensorValue
        let convBcx16: QWTensorValue?
        let convOut16: QWTensorValue?
        let gateTile16: QWTensorValue?
        let scratchTile32: QWTensorValue
        let totalSeqLen: Int
        let tileRows: Int
        let paddedElems: Int
        let isTiled: Bool
        let isLayerNorm: Bool
    }

    func runOnEvalQueue<T: Sendable>(_ body: @Sendable @escaping () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            Self.evalQueue.async {
                do {
                    continuation.resume(returning: try body())
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    func yieldIfSidecar() async {
        if isSidecar, let arb = gpuTurnArbitrator {
            await arb.yieldSidecarToWaitingPrimary()
        }
    }

    func executeBatchAsync(
        _ items: [PreparedDecisionSeq],
        candidateIds: [Int]
    ) async throws -> [(slotIdx: Int, output: QWDecisionSlotOutput)] {
        guard !items.isEmpty else { return [] }
        let coalesceCap = min(4096, resolvedTileRows(forSeqLen: 4096))
        var allResults: [(slotIdx: Int, output: QWDecisionSlotOutput)] = []
        allResults.reserveCapacity(items.reduce(0) { $0 + $1.slotTargets.count })

        var start = 0
        while start < items.count {
            var end = start
            var tokenSum = 0
            while end < items.count {
                let len = items[end].tokens.count
                if end > start && tokenSum + len > coalesceCap { break }
                tokenSum += len
                end += 1
            }
            let chunk = Array(items[start..<end])
            let chunkRes = try await executeBatchChunkAsync(chunk, candidateIds: candidateIds)
            allResults.append(contentsOf: chunkRes)
            start = end
            if start < items.count {
                await yieldIfSidecar()
            }
        }
        return allResults
    }

    private func executeBatchChunkAsync(
        _ items: [PreparedDecisionSeq],
        candidateIds: [Int]
    ) async throws -> [(slotIdx: Int, output: QWDecisionSlotOutput)] {
        var seqOffsets: [Int] = []
        seqOffsets.reserveCapacity(items.count)
        var totalSeqLen = 0
        var maxItemSeqLen = 1
        for item in items {
            seqOffsets.append(totalSeqLen)
            let len = item.tokens.count
            totalSeqLen += len
            if len > maxItemSeqLen { maxItemSeqLen = len }
        }
        guard totalSeqLen > 0 else { return [] }

        let tileRows = resolvedTileRows(forSeqLen: totalSeqLen)
        let isTiled = (items.count == 1 && totalSeqLen > tileRows)
        let layersPerCB = estimateLayersPerCB(totalSeqLen: totalSeqLen, maxItemSeqLen: maxItemSeqLen)
        let useSingleCB = !isTiled && (layersPerCB >= weights.layers.count)

        var captureEntry: QWDecisionStateCache.Entry?
        if items.count == 1, isStateCacheEligible(items[0]) {
            let item0 = items[0]
            let cacheKey = stateCacheKey(for: item0)
            let kvDim = descriptor.kvHeads * descriptor.headDim
            let lookupResult: (hit: QWDecisionStateCache.Entry?, stage: QWDecisionStateCache.Entry?) =
                try await runOnEvalQueue { [self, cacheKey, stateLen = item0.stateEndPos, kvDim] in
                    if let hit = self.stateCache.lookup(key: cacheKey) {
                        return (hit, nil)
                    }
                    let stage = self.stateCache.allocateStagingEntry(
                        key: cacheKey, stateLen: stateLen,
                        numLayers: self.weights.layers.count, kvDim: kvDim, hal: self.hal
                    )
                    return (nil, stage)
                }
            if let hit = lookupResult.hit {
                return try await executeStateCacheHitAsync(item: item0, entry: hit, candidateIds: candidateIds)
            }
            captureEntry = lookupResult.stage
        }

        do {
            let results: [(slotIdx: Int, output: QWDecisionSlotOutput)]
            if useSingleCB {
                results = try await runOnEvalQueue { [self, items, seqOffsets, totalSeqLen, maxItemSeqLen, candidateIds, captureEntry] in
                    try self.executeSingleCBChunk(
                        items: items, seqOffsets: seqOffsets, totalSeqLen: totalSeqLen,
                        maxItemSeqLen: maxItemSeqLen, candidateIds: candidateIds,
                        captureEntry: captureEntry
                    )
                }
            } else {
                let final16 = try await executeMultiCBBackboneAsync(
                    items: items, seqOffsets: seqOffsets, totalSeqLen: totalSeqLen,
                    maxItemSeqLen: maxItemSeqLen, tileRows: tileRows,
                    isTiled: isTiled, layersPerCB: layersPerCB,
                    captureEntry: captureEntry
                )
                results = try await runOnEvalQueue { [self, items, seqOffsets, totalSeqLen, final16, candidateIds] in
                    guard let (cb, enc) = self.hal.begin() else {
                        throw QWDecisionError.backendFailed("failed to open Metal command buffer for readout")
                    }
                    return try self.encodeAndFinishReadoutHeads(
                        enc: enc, cb: cb, items: items, seqOffsets: seqOffsets,
                        final16: final16, totalSeqLen: totalSeqLen, candidateIds: candidateIds
                    )
                }
            }
            if let cap = captureEntry {
                try? await runOnEvalQueue { [self, cap] in self.stateCache.commit(cap) }
            }
            if isTiled || totalSeqLen > 4096 {
                try? await runOnEvalQueue { [self] in self.scratchArena.releaseTransient() }
            }
            return results
        } catch {
            if isTiled || totalSeqLen > 4096 {
                try? await runOnEvalQueue { [self] in self.scratchArena.releaseTransient() }
            }
            throw error
        }
    }

    private func executeSingleCBChunk(
        items: [PreparedDecisionSeq],
        seqOffsets: [Int],
        totalSeqLen: Int,
        maxItemSeqLen: Int,
        candidateIds: [Int],
        captureEntry: QWDecisionStateCache.Entry? = nil
    ) throws -> [(slotIdx: Int, output: QWDecisionSlotOutput)] {
        let bufs = try allocateBackboneBuffers(totalSeqLen: totalSeqLen, tileRows: totalSeqLen, isTiled: false)
        guard let (cb, enc) = hal.begin() else {
            throw QWDecisionError.backendFailed("failed to open Metal command buffer")
        }
        let (flatGroupIds, posMeta) = try encodeBackboneInputs(
            enc: enc, items: items, seqOffsets: seqOffsets, totalSeqLen: totalSeqLen,
            tileRows: bufs.tileRows, hidden: descriptor.hidden, paddedElems: bufs.paddedElems,
            x16: bufs.x16, normedTile16: bufs.normedTile16,
            scratchTile32: bufs.scratchTile32, residualF32: bufs.residualF32
        )
        let groupTensor = try scratchArena.tensorI32(key: "groupIds", values: flatGroupIds, shape: [totalSeqLen])
        let posTensor: QWTensorValue? = posMeta.needsIndexedRoPE
            ? (try scratchArena.tensorI32(key: "posIds", values: posMeta.flatPosIds, shape: [totalSeqLen]))
            : nil
        let maxPosNeeded = max(maxItemSeqLen, posMeta.maxPosId + 1)
        let ropeTables = try scratchArena.ropeTables(for: descriptor, maxSeqLen: maxPosNeeded)

        let useFused = supportsFusedRMSResidualStream && bufs.residualF32 != nil
        var preNormReady = false
        var didFinalNorm = false
        for (layerIdx, layer) in weights.layers.enumerated() {
            try encodeUntiledLayer(
                enc: enc, layer: layer, items: items, seqOffsets: seqOffsets,
                bufs: bufs, groupTensor: groupTensor, posTensor: posTensor, ropeTables: ropeTables,
                captureEntry: captureEntry, layerIndex: layerIdx,
                cbEndLayer: weights.layers.count, useFusedResidual: useFused,
                preNormReady: &preNormReady, didFinalNorm: &didFinalNorm
            )
        }
        if !didFinalNorm, let fn = weights.finalNorm {
            try encodeInPlaceTiledNorm(
                enc, x16: bufs.x16, norm: fn, tmpTile16: bufs.normedTile16,
                totalRows: totalSeqLen, tileRows: bufs.tileRows, hidden: descriptor.hidden
            )
        }
        return try encodeAndFinishReadoutHeads(
            enc: enc, cb: cb, items: items, seqOffsets: seqOffsets,
            final16: bufs.x16, totalSeqLen: totalSeqLen, candidateIds: candidateIds
        )
    }

    func encodeUntiledLayer(
        enc: any MTLComputeCommandEncoder,
        layer: QWDecisionLoadedLayer,
        items: [PreparedDecisionSeq],
        seqOffsets: [Int],
        bufs: DecisionBackboneBuffers,
        groupTensor: QWTensorValue,
        posTensor: QWTensorValue?,
        ropeTables: [String: QWDecisionScratchArena.RopeTableEntry],
        captureEntry: QWDecisionStateCache.Entry? = nil,
        layerIndex: Int = 0,
        cbEndLayer: Int = 0,
        useFusedResidual: Bool = false,
        preNormReady: inout Bool,
        didFinalNorm: inout Bool
    ) throws {
        let totalSeqLen = bufs.totalSeqLen
        let hidden = descriptor.hidden
        let qHeads = descriptor.qHeads
        let kvHeads = descriptor.kvHeads
        let headDim = descriptor.headDim
        let useFused = useFusedResidual && bufs.residualF32 != nil
        let normedSlice = bufs.normedTile16.slice(byteOffset: 0, count: totalSeqLen * hidden, dtype: .f16)
        let blockIn16: QWTensorValue
        let preBlockAlreadyRotated: Bool

        if useFused, let res32 = bufs.residualF32, let preNorm = layer.preBlockNorm {
            let fusePreRot = preBlockFusesFwht(layer)
            if !preNormReady {
                try encodeFusedPreNormFromResidual(
                    enc, residual32: res32, norm: preNorm, out16: normedSlice,
                    rows: totalSeqLen, applyFwht32: fusePreRot
                )
            }
            preNormReady = false
            blockIn16 = normedSlice
            preBlockAlreadyRotated = fusePreRot
        } else {
            let preBlockMutates: Bool = switch layer.op {
            case .conv(let cw): (cw.inProj?.needsRotation ?? false) && hal.weightBasis.rotatesActivations
            case .attn(let aw): (aw.qProj.needsRotation || aw.kProj.needsRotation || aw.vProj.needsRotation) && hal.weightBasis.rotatesActivations
            }
            blockIn16 = try encodeOptionalNorm(
                enc, x16: bufs.x16, norm: layer.preBlockNorm, out16: bufs.normedTile16,
                rows: totalSeqLen, hidden: hidden, paddedElems: bufs.paddedElems, allowAlias: !preBlockMutates
            )
            preBlockAlreadyRotated = false
        }

        let blockOutW: QWLinearWeight
        let blockOutBias: QWTensorValue?
        let blockOutIn16: QWTensorValue

        switch layer.op {
        case .conv(let cw):
            blockOutIn16 = try encodeConvCore(
                enc: enc, cw: cw, items: items, seqOffsets: seqOffsets,
                blockIn16: blockIn16, bufs: bufs, preBlockAlreadyRotated: preBlockAlreadyRotated
            )
            blockOutW = cw.outProj
            blockOutBias = nil
        case .attn(let aw):
            let g16 = bufs.gateTile16?.slice(byteOffset: 0, count: totalSeqLen * qHeads, dtype: .f16)
            if let gateProj = aw.gateProj, let g16 {
                try encodeLinear(enc, w: gateProj, x16: blockIn16, y16: g16, scratch32: bufs.scratchTile32, rows: totalSeqLen)
            }
            if !preBlockAlreadyRotated && (aw.qProj.needsRotation || aw.kProj.needsRotation || aw.vProj.needsRotation) && hal.weightBasis.rotatesActivations {
                try QWGemm.encodeFwht32(enc, hal: hal, x: blockIn16, count: totalSeqLen * hidden)
                enc.memoryBarrier(scope: .buffers)
            }
            let rt = ropeTables[aw.ropeKind] ?? ropeTables["default"]
            let (qActiveAll, kActiveAll) = try encodeAttentionQKVProjection(
                enc, aw: aw, blockIn16: blockIn16, bufs: bufs,
                items: items, seqOffsets: seqOffsets, posTensor: posTensor, rt: rt, rows: totalSeqLen
            )
            if let cap = captureEntry, items.count == 1, cap.stateLen <= totalSeqLen {
                let stateElems = cap.stateLen * kvHeads * headDim
                try encodeCopyF16Slice(
                    enc, src: kActiveAll.slice(byteOffset: 0, count: stateElems, dtype: .f16),
                    dst: cap.kSlice(layer: layerIndex), elemCount: stateElems
                )
                try encodeCopyF16Slice(
                    enc, src: bufs.vBuf16.slice(byteOffset: 0, count: stateElems, dtype: .f16),
                    dst: cap.vSlice(layer: layerIndex), elemCount: stateElems
                )
            }
            for (idx, item) in items.enumerated() {
                let sLen = item.tokens.count
                let off = seqOffsets[idx]
                let qSlice = qActiveAll.slice(byteOffset: off * qHeads * headDim * 2, count: sLen * qHeads * headDim, dtype: .f16)
                let kSlice = kActiveAll.slice(byteOffset: off * kvHeads * headDim * 2, count: sLen * kvHeads * headDim, dtype: .f16)
                let vSlice = bufs.vBuf16.slice(byteOffset: off * kvHeads * headDim * 2, count: sLen * kvHeads * headDim, dtype: .f16)
                let grpSlice = groupTensor.slice(byteOffset: off * 4, count: sLen, dtype: .i32)
                let outSlice = bufs.attnOutTile16.slice(byteOffset: off * qHeads * headDim * 2, count: sLen * qHeads * headDim, dtype: .f16)
                let (attnTopo, mediaLen) = resolveAttentionTopology(aw: aw, item: item)
                try topoAttn.encodePrefill(
                    enc, q: qSlice, k: kSlice, v: vSlice, groupIds: grpSlice, out: outSlice,
                    seqLen: sLen, qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
                    topology: attnTopo, stateEndPos: aw.isSliding ? 0 : item.stateEndPos,
                    mediaPrefixLen: mediaLen, slidingWindow: aw.isSliding ? aw.slidingWindow : 0
                )
            }
            if aw.gateProj != nil, let g16 {
                enc.memoryBarrier(scope: .buffers)
                try topoAttn.encodeHeadwiseSigmoidGate(
                    enc, out: bufs.attnOutTile16, gate: g16, seqLen: totalSeqLen, qHeads: qHeads, headDim: headDim
                )
            }
            enc.memoryBarrier(scope: .buffers)
            if aw.oProj.needsRotation && hal.weightBasis.rotatesActivations {
                try QWGemm.encodeFwht32(enc, hal: hal, x: bufs.attnOutTile16, count: totalSeqLen * qHeads * headDim)
                enc.memoryBarrier(scope: .buffers)
            }
            blockOutIn16 = bufs.attnOutTile16
            blockOutW = aw.oProj
            blockOutBias = aw.oBias
        }

        if useFused, let res32 = bufs.residualF32, let preFFN = layer.preFFNNorm {
            let ffnRot = ((layer.w13?.needsRotation ?? false) || (layer.w1?.needsRotation ?? false))
                && hal.weightBasis.rotatesActivations
            try encodeFusedOutResidual(
                enc, w: blockOutW, bias: blockOutBias, in16: blockOutIn16,
                residual32: res32, branch16: bufs.branchTile16, scratch32: bufs.scratchTile32,
                rows: totalSeqLen, nextNorm: preFFN, nextOut16: normedSlice, applyFwht32: ffnRot
            )
            let xSlice = bufs.x16.slice(byteOffset: 0, count: totalSeqLen * hidden, dtype: .f16)
            let target = fusedPostFFNTarget(
                layerIndex: layerIndex, cbEndLayer: cbEndLayer, normedSlice: normedSlice, x16Slice: xSlice
            )
            try encodeFusedFFNBlock(
                enc, layer: layer, rows: totalSeqLen, ffnSrc16: normedSlice,
                residual32: res32, branch16: bufs.branchTile16,
                ffnGu16: bufs.ffnGuTile16, ffnAct16: bufs.ffnActTile16, scratch32: bufs.scratchTile32,
                nextNorm: target.nextNorm, nextOut16: target.nextOut16,
                nextApplyFwht32: target.applyFwht32, castToX16: target.castToX16
            )
            if target.nextNorm != nil && !target.didFinalNorm { preNormReady = true }
            if target.didFinalNorm { didFinalNorm = true }
            return
        }

        try encodeOutAndResidual(
            enc: enc, w: blockOutW, bias: blockOutBias, in16: blockOutIn16, branch16: bufs.branchTile16,
            postNorm: layer.postBlockNorm, x16: bufs.x16, residualF32: bufs.residualF32,
            scratch32: bufs.scratchTile32, seqLen: totalSeqLen, hidden: hidden
        )
        enc.memoryBarrier(scope: .buffers)
        try encodeFFNBlock(
            enc: enc, layer: layer, rows: totalSeqLen, paddedElems: bufs.paddedElems,
            x16: bufs.x16, residualF32: bufs.residualF32,
            normed16: bufs.normedTile16, branch16: bufs.branchTile16,
            ffnGu16: bufs.ffnGuTile16, ffnAct16: bufs.ffnActTile16, scratch32: bufs.scratchTile32
        )
    }

    func encodeConvCore(
        enc: any MTLComputeCommandEncoder,
        cw: QWDecisionConvWeights,
        items: [PreparedDecisionSeq],
        seqOffsets: [Int],
        blockIn16: QWTensorValue,
        bufs: DecisionBackboneBuffers,
        preBlockAlreadyRotated: Bool
    ) throws -> QWTensorValue {
        guard let convBcx16 = bufs.convBcx16, let convOut16 = bufs.convOut16 else {
            throw QWDecisionError.backendFailed("missing conv scratch buffers")
        }
        let totalSeqLen = bufs.totalSeqLen
        let hidden = descriptor.hidden
        let convCh = hidden
        let convSrc16: QWTensorValue
        if let inProj = cw.inProj {
            if !preBlockAlreadyRotated && inProj.needsRotation && hal.weightBasis.rotatesActivations {
                try QWGemm.encodeFwht32(enc, hal: hal, x: blockIn16, count: totalSeqLen * hidden)
                enc.memoryBarrier(scope: .buffers)
            }
            let projCount = cw.isGated ? (totalSeqLen * 3 * cw.channels) : (totalSeqLen * cw.channels)
            let projDst = convBcx16.slice(byteOffset: 0, count: projCount, dtype: .f16)
            try encodeLinear(enc, w: inProj, x16: blockIn16, y16: projDst, scratch32: bufs.scratchTile32, rows: totalSeqLen)
            enc.memoryBarrier(scope: .buffers)
            convSrc16 = projDst
        } else {
            convSrc16 = blockIn16
        }
        for (idx, item) in items.enumerated() {
            let sLen = item.tokens.count
            let off = seqOffsets[idx]
            let outSlice = convOut16.slice(byteOffset: off * convCh * 2, count: sLen * convCh, dtype: .f16)
            if cw.isGated {
                let bcxSlice = convSrc16.slice(byteOffset: off * 3 * convCh * 2, count: sLen * 3 * convCh, dtype: .f16)
                try shortConv.encodeGatedCausal(
                    enc, bcx: bcxSlice, weight: cw.convW, bias: cw.convB, out: outSlice,
                    seqLen: sLen, channels: cw.channels, kernelSize: cw.kernelSize
                )
            } else if cw.isCentered {
                let inSlice = convSrc16.slice(byteOffset: off * convCh * 2, count: sLen * convCh, dtype: .f16)
                let mediaLen = item.visualSpans.last.map { $0.tokenOffset + $0.tokenCount } ?? 0
                try shortConv.encodeCentered(
                    enc, x: inSlice, weight: cw.convW, bias: cw.convB, out: outSlice,
                    seqLen: sLen, channels: cw.channels, kernelSize: cw.kernelSize, mediaPrefixLen: mediaLen
                )
            } else {
                let inSlice = convSrc16.slice(byteOffset: off * convCh * 2, count: sLen * convCh, dtype: .f16)
                try shortConv.encodeCausal(
                    enc, x: inSlice, weight: cw.convW, bias: cw.convB,
                    stateIn: nil, out: outSlice, stateOut: nil,
                    seqLen: sLen, channels: cw.channels, kernelSize: cw.kernelSize
                )
            }
        }
        enc.memoryBarrier(scope: .buffers)
        if cw.outProj.needsRotation && hal.weightBasis.rotatesActivations {
            try QWGemm.encodeFwht32(enc, hal: hal, x: convOut16, count: totalSeqLen * cw.channels)
            enc.memoryBarrier(scope: .buffers)
        }
        return convOut16
    }

    func encodeFFNBlock(
        enc: any MTLComputeCommandEncoder,
        layer: QWDecisionLoadedLayer,
        rows: Int,
        paddedElems: Int,
        x16: QWTensorValue,
        residualF32: QWTensorValue?,
        normed16: QWTensorValue,
        branch16: QWTensorValue,
        ffnGu16: QWTensorValue,
        ffnAct16: QWTensorValue,
        scratch32: QWTensorValue
    ) throws {
        let hidden = descriptor.hidden
        let ffnDim = descriptor.denseIntermediate ?? descriptor.hidden
        let ffnMutates = ((layer.w13?.needsRotation ?? false) || (layer.w1?.needsRotation ?? false))
            && hal.weightBasis.rotatesActivations
        let ffnSrc16 = try encodeOptionalNorm(
            enc, x16: x16, norm: layer.preFFNNorm, out16: normed16,
            rows: rows, hidden: hidden, paddedElems: paddedElems, allowAlias: !ffnMutates
        )
        let actSlice = ffnAct16.slice(byteOffset: 0, count: rows * ffnDim, dtype: .f16)
        try encodeFFNBody(
            enc, layer: layer, rows: rows, ffnSrc16: ffnSrc16,
            ffnGu16: ffnGu16, actSlice: actSlice, scratch32: scratch32,
            srcAlreadyRotated: false
        )
        enc.memoryBarrier(scope: .buffers)
        try encodeOutAndResidual(
            enc: enc, w: layer.w2, bias: layer.ffnDownBias, in16: actSlice, branch16: branch16,
            postNorm: layer.postFFNNorm, x16: x16, residualF32: residualF32,
            scratch32: scratch32, seqLen: rows, hidden: hidden
        )
        enc.memoryBarrier(scope: .buffers)
    }

    func resolveAttentionTopology(
        aw: QWDecisionAttnLayerWeights,
        item: PreparedDecisionSeq
    ) -> (topology: QWDecisionModelConfig.AttentionTopology, mediaPrefixLen: Int) {
        let attnTopo: QWDecisionModelConfig.AttentionTopology = aw.isBidirectional
            ? .bidirectionalEncoder(isolateMediaPrefix: false)
            : (aw.isSliding ? .causal(supportsPrefixCache: false) : item.topology)
        let mediaLen: Int = {
            if case .bidirectionalEncoder(true) = attnTopo {
                return item.visualSpans.last.map { $0.tokenOffset + $0.tokenCount } ?? 0
            }
            return 0
        }()
        return (attnTopo, mediaLen)
    }

    func encodeNormTensor(
        _ enc: any MTLComputeCommandEncoder,
        x16: QWTensorValue,
        norm: QWDecisionNormTensor,
        out16: QWTensorValue,
        rows: Int,
        hidden: Int
    ) throws {
        switch descriptor.normKind {
        case .layerNorm(let eps, _):
            try QWNorm.encodeLayerNorm(
                enc, hal: hal, x: x16, gamma: norm.weight, beta: norm.bias,
                out: out16, rows: rows, hidden: hidden, eps: eps
            )
        case .rmsNorm(let eps, let unitOffset):
            try QWNorm.encodeArbitraryRMSNorm(
                enc, hal: hal, x: x16, gamma: norm.weight, out: out16,
                rows: rows, hidden: hidden, eps: eps, hasUnitOffset: unitOffset
            )
        case nil:
            try QWNorm.encodeArbitraryRMSNorm(
                enc, hal: hal, x: x16, gamma: norm.weight, out: out16,
                rows: rows, hidden: hidden, eps: descriptor.rmsEps, hasUnitOffset: descriptor.usesPlusOneRMSNorm
            )
        }
        enc.memoryBarrier(scope: .buffers)
    }

    func encodeOptionalNorm(
        _ enc: any MTLComputeCommandEncoder,
        x16: QWTensorValue,
        norm: QWDecisionNormTensor?,
        out16: QWTensorValue,
        rows: Int,
        hidden: Int,
        paddedElems: Int,
        allowAlias: Bool
    ) throws -> QWTensorValue {
        let outSlice = out16.slice(byteOffset: 0, count: rows * hidden, dtype: .f16)
        if let norm {
            try encodeNormTensor(enc, x16: x16, norm: norm, out16: outSlice, rows: rows, hidden: hidden)
            return outSlice
        }
        if allowAlias { return x16 }
        let copyPSO = try hal.pipeline("qwg_verify_copy")
        var wordsU = UInt32(max(1, paddedElems / 2))
        enc.setComputePipelineState(copyPSO)
        x16.bind(enc, index: 0)
        outSlice.bind(enc, index: 1)
        enc.setBytes(&wordsU, length: 4, index: 2)
        enc.dispatchThreads(MTLSize(width: Int(wordsU), height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: min(256, Int(wordsU)), height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)
        return outSlice
    }

    func encodeGeluF16(
        _ enc: any MTLComputeCommandEncoder,
        x: QWTensorValue,
        count: Int,
        tanhApprox: Bool
    ) throws {
        guard count > 0 else { return }
        let pso = try hal.pipeline(tanhApprox ? "qwg_vis_gelu_tanh_f16" : "qwg_vis_gelu_erf_f16")
        var countU = UInt32(count)
        enc.setComputePipelineState(pso)
        x.bind(enc, index: 0)
        enc.setBytes(&countU, length: 4, index: 1)
        enc.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(count, 256), height: 1, depth: 1)
        )
    }

    func addBiasIfAligned(
        _ enc: any MTLComputeCommandEncoder,
        x16: QWTensorValue,
        bias: QWTensorValue,
        rows: Int,
        cols: Int
    ) throws {
        guard cols % 8 == 0 else { return }
        try QWNorm.encodeAddBiasF16(enc, hal: hal, x: x16, bias: bias, rows: rows, cols: cols)
    }

    func encodeLinearF32(
        _ enc: any MTLComputeCommandEncoder,
        w: QWLinearWeight,
        x16: QWTensorValue,
        y32: QWTensorValue,
        rows: Int
    ) throws {
        switch w {
        case .bf16(let bank):
            try QWGemmFP.encodeBF16(
                enc, hal: hal, weight: bank, x: QWFPBufferSlice(x16), y: QWFPBufferSlice(y32),
                m: rows, inDtype: .f16, outDtype: .f32
            )
        case .quant(let view):
            if hal.caps.supportsSimdgroupMMA && view.k % 64 == 0 {
                let yTmp16 = y32.slice(byteOffset: 0, count: rows * view.n, dtype: .f16)
                try QWGemm.encodeNaxF32(enc, hal: hal, weight: view, x16: x16, y16: yTmp16, y32: y32, rows: rows)
            } else {
                try QWGemmAQ.encode(
                    enc, hal: hal, blocks: view.blocks, x: x16, y: y32,
                    n: view.n, k: view.k, bits: view.containerKind.bits, group: view.containerKind.groupSize,
                    rows: rows, isSHVQ: view.containerKind.isSHVQ
                )
            }
        }
    }

    func encodeLinear(
        _ enc: any MTLComputeCommandEncoder,
        w: QWLinearWeight,
        x16: QWTensorValue,
        y16: QWTensorValue,
        scratch32: QWTensorValue,
        rows: Int
    ) throws {
        switch w {
        case .bf16(let bank):
            try QWGemmFP.encodeBF16(
                enc, hal: hal, weight: bank, x: QWFPBufferSlice(x16), y: QWFPBufferSlice(y16),
                m: rows, inDtype: .f16, outDtype: .f16
            )
        case .quant(let view):
            if hal.caps.supportsSimdgroupMMA && view.k % 64 == 0 {
                try QWGemm.encodeNaxF32(enc, hal: hal, weight: view, x16: x16, y16: y16, y32: y16, rows: rows)
            } else {
                let y32 = scratch32.slice(byteOffset: 0, count: rows * view.n, dtype: .f32)
                try QWGemmAQ.encode(
                    enc, hal: hal, blocks: view.blocks, x: x16, y: y32,
                    n: view.n, k: view.k, bits: view.containerKind.bits, group: view.containerKind.groupSize,
                    rows: rows, isSHVQ: view.containerKind.isSHVQ
                )
                enc.memoryBarrier(scope: .buffers)
                try QWGemm.encodeCast(enc, hal: hal, x32: y32, y16: y16, count: rows * view.n)
            }
        }
    }

    func encodeOutAndResidual(
        enc: any MTLComputeCommandEncoder,
        w: QWLinearWeight,
        bias: QWTensorValue?,
        in16: QWTensorValue,
        branch16: QWTensorValue,
        postNorm: QWDecisionNormTensor?,
        x16: QWTensorValue,
        residualF32: QWTensorValue?,
        scratch32: QWTensorValue,
        seqLen: Int,
        hidden: Int
    ) throws {
        let branchSlice = branch16.slice(byteOffset: 0, count: seqLen * hidden, dtype: .f16)
        let isLayerNorm = {
            if case .layerNorm = descriptor.normKind { return true }
            return false
        }()
        if let postNorm, !isLayerNorm {
            try encodeLinear(enc, w: w, x16: in16, y16: branchSlice, scratch32: scratch32, rows: seqLen)
            enc.memoryBarrier(scope: .buffers)
            if let bias {
                try addBiasIfAligned(enc, x16: branchSlice, bias: bias, rows: seqLen, cols: hidden)
                enc.memoryBarrier(scope: .buffers)
            }
            let eps = descriptor.normKind?.eps ?? descriptor.rmsEps
            let unitOffset: Bool = {
                if case .rmsNorm(_, let u) = descriptor.normKind { return u }
                return descriptor.usesPlusOneRMSNorm
            }()
            try QWNorm.encodePostRMSNormResidualAdd(
                enc, hal: hal, residual: x16, branch: branchSlice, gamma: postNorm.weight,
                rows: seqLen, hidden: hidden, eps: eps, hasUnitOffset: unitOffset
            )
            return
        }
        guard let residualF32 else { return }
        let b32 = scratch32.slice(byteOffset: 0, count: seqLen * hidden, dtype: .f32)
        if let bias {
            try encodeLinear(enc, w: w, x16: in16, y16: branchSlice, scratch32: scratch32, rows: seqLen)
            enc.memoryBarrier(scope: .buffers)
            try addBiasIfAligned(enc, x16: branchSlice, bias: bias, rows: seqLen, cols: hidden)
            enc.memoryBarrier(scope: .buffers)
            try QWGemm.encodeCastF16ToF32(enc, hal: hal, x16: branchSlice, y32: b32, count: seqLen * hidden)
        } else {
            try encodeLinearF32(enc, w: w, x16: in16, y32: b32, rows: seqLen)
        }
        enc.memoryBarrier(scope: .buffers)
        try QWNorm.encodeAddResidualF32(enc, hal: hal, residual: residualF32, branch: b32, count: seqLen * hidden)
        enc.memoryBarrier(scope: .buffers)
        if let postNorm, isLayerNorm {
            try QWGemm.encodeCast(enc, hal: hal, x32: residualF32, y16: branchSlice, count: seqLen * hidden)
            enc.memoryBarrier(scope: .buffers)
            try encodeNormTensor(enc, x16: branchSlice, norm: postNorm, out16: x16, rows: seqLen, hidden: hidden)
            try QWGemm.encodeCastF16ToF32(enc, hal: hal, x16: x16, y32: residualF32, count: seqLen * hidden)
            enc.memoryBarrier(scope: .buffers)
        } else {
            try QWGemm.encodeCast(enc, hal: hal, x32: residualF32, y16: x16, count: seqLen * hidden)
        }
    }
}
