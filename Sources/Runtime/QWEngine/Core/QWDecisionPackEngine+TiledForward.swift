// QWDecisionPackEngine+TiledForward.swift — 4K-tiled scratch allocation, <=75ms CB chunking, and UMA admission.

import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWDecision
import QWGEMM
import QWHAL
import QWNorm
import QWRope

extension QWDecisionPackEngine {
    func resolvedTileRows(forSeqLen seqLen: Int) -> Int {
        if let raw = ProcessInfo.processInfo.environment["QW_DECISION_TILE_ROWS"],
           let parsed = Int(raw), parsed >= 256 {
            return min(16_384, (parsed / 256) * 256)
        }
        if seqLen > 65_536 { return 1024 }
        if seqLen > 32_768 { return 2048 }
        if seqLen <= 5120 { return 5120 }
        let nTiles = max(2, (seqLen + 5119) / 5120)
        return min(5120, qwAlignUp((seqLen + nTiles - 1) / nTiles, 64))
    }

    var isPreemptibleSidecar: Bool {
        isSidecar && (gpuTurnArbitrator?.isPrimaryResident ?? false)
    }

    func resolvedCBBudgetMs() -> Double {
        if let raw = ProcessInfo.processInfo.environment["QW_DECISION_CB_MS"],
           let parsed = Double(raw), parsed.isFinite, parsed >= 5 {
            return min(5000, parsed)
        }
        return isPreemptibleSidecar ? 75.0 : 750.0
    }

    func estimateLayerMs(totalSeqLen: Int, maxItemSeqLen: Int) -> Double {
        let h = Double(descriptor.hidden)
        let ffn = Double(descriptor.denseIntermediate ?? descriptor.hidden)
        let qDim = Double(descriptor.qHeads * descriptor.headDim)
        let kvDim = Double(descriptor.kvHeads * descriptor.headDim)
        let s = Double(totalSeqLen)
        let l = Double(maxItemSeqLen)
        let cores = Double(max(1, hal.caps.gpuCores))
        let linearFlops = 2.0 * s * (2.0 * h * qDim + 2.0 * h * kvDim + 3.0 * h * ffn)
        let attnFlops = 4.0 * s * l * qDim
        let computeFlopsPerMs = hal.caps.isMetal4TensorCapable ? (cores * 1.15e9) : (cores * 0.30e9)
        let computeMs = (linearFlops + attnFlops) / computeFlopsPerMs
        let bytesPerWeight: Double = {
            if let first = weights.layers.first, case .bf16 = first.w2 { return 2.0 }
            return 1.125
        }()
        let weightBytes = (2.0 * h * qDim + 2.0 * h * kvDim + 3.0 * h * ffn) * bytesPerWeight
        let kvReadBytes = 2.0 * l * kvDim * 2.0
        let bwMs = (weightBytes + kvReadBytes) / (cores * 2.5e6)
        return max(0.5, max(computeMs, bwMs))
    }

    func estimateLayersPerCB(totalSeqLen: Int, maxItemSeqLen: Int, cbBudgetOverrideMs: Double? = nil) -> Int {
        let estLayerMs = estimateLayerMs(totalSeqLen: totalSeqLen, maxItemSeqLen: maxItemSeqLen)
        let budget = cbBudgetOverrideMs ?? resolvedCBBudgetMs()
        return max(1, Int((budget / estLayerMs).rounded(.down)))
    }

    private struct TiledBackboneSetup: @unchecked Sendable {
        let bufs: DecisionBackboneBuffers
        let groupT: QWTensorValue
        let posT: QWTensorValue?
        let ropes: [String: QWDecisionScratchArena.RopeTableEntry]
    }

    func executeMultiCBBackboneAsync(
        items: [PreparedDecisionSeq],
        seqOffsets: [Int],
        totalSeqLen: Int,
        maxItemSeqLen: Int,
        tileRows: Int,
        isTiled: Bool,
        layersPerCB: Int,
        captureEntry: QWDecisionStateCache.Entry? = nil
    ) async throws -> QWTensorValue {
        let setup: TiledBackboneSetup = try await runOnEvalQueue { [self, items, seqOffsets, totalSeqLen, maxItemSeqLen, tileRows, isTiled] in
            let bufs = try self.allocateBackboneBuffers(totalSeqLen: totalSeqLen, tileRows: tileRows, isTiled: isTiled)
            guard let (cb, enc) = self.hal.begin() else {
                throw QWDecisionError.backendFailed("failed to open Metal command buffer for inputs")
            }
            let (flatGroupIds, posMeta) = try self.encodeBackboneInputs(
                enc: enc, items: items, seqOffsets: seqOffsets, totalSeqLen: totalSeqLen,
                tileRows: bufs.tileRows, hidden: self.descriptor.hidden, paddedElems: bufs.paddedElems,
                x16: bufs.x16, normedTile16: bufs.normedTile16,
                scratchTile32: bufs.scratchTile32, residualF32: bufs.residualF32
            )
            let groupT = try self.scratchArena.tensorI32(key: "groupIds", values: flatGroupIds, shape: [totalSeqLen])
            let posT: QWTensorValue? = posMeta.needsIndexedRoPE
                ? (try self.scratchArena.tensorI32(key: "posIds", values: posMeta.flatPosIds, shape: [totalSeqLen]))
                : nil
            let maxPosNeeded = max(maxItemSeqLen, posMeta.maxPosId + 1)
            let ropes = try self.scratchArena.ropeTables(for: self.descriptor, maxSeqLen: maxPosNeeded)
            try self.finishAndCheck(cb: cb, enc: enc, label: "inputs")
            return TiledBackboneSetup(bufs: bufs, groupT: groupT, posT: posT, ropes: ropes)
        }
        await yieldIfSidecar()

        let bufs = setup.bufs
        let useFused = supportsFusedRMSResidualStream && bufs.residualF32 != nil
        let didFinalNorm: Bool
        if !isTiled {
            didFinalNorm = try await executeUntiledMultiCBLayersAsync(
                items: items, seqOffsets: seqOffsets, setup: setup,
                layersPerCB: layersPerCB, captureEntry: captureEntry, useFused: useFused
            )
        } else if !isPreemptibleSidecar {
            didFinalNorm = try await executeBatchedTiledLayersAsync(
                item: items[0], setup: setup, layersPerCB: layersPerCB,
                captureEntry: captureEntry, useFused: useFused
            )
        } else {
            didFinalNorm = try await executePreemptibleTiledLayersAsync(
                item: items[0], setup: setup, captureEntry: captureEntry, useFused: useFused
            )
        }
        if !didFinalNorm, let fn = weights.finalNorm {
            try await runOnEvalQueue { [self, fn, bufs, totalSeqLen] in
                guard let (cb, enc) = self.hal.begin() else {
                    throw QWDecisionError.backendFailed("failed to open Metal command buffer for final norm")
                }
                try self.encodeInPlaceTiledNorm(
                    enc, x16: bufs.x16, norm: fn, tmpTile16: bufs.normedTile16,
                    totalRows: totalSeqLen, tileRows: bufs.tileRows, hidden: self.descriptor.hidden
                )
                try self.finishAndCheck(cb: cb, enc: enc, label: "final norm")
            }
        }
        return bufs.x16
    }

    private func executeUntiledMultiCBLayersAsync(
        items: [PreparedDecisionSeq], seqOffsets: [Int], setup: TiledBackboneSetup,
        layersPerCB: Int, captureEntry: QWDecisionStateCache.Entry?, useFused: Bool
    ) async throws -> Bool {
        var didFinalNorm = false
        var layerIdx = 0
        while layerIdx < weights.layers.count {
            let startIdx = layerIdx
            let endIdx = min(weights.layers.count, startIdx + max(1, layersPerCB))
            let slice = Array(weights.layers[startIdx..<endIdx])
            let cbDidFinal: Bool = try await runOnEvalQueue { [self, slice, startIdx, endIdx, items, seqOffsets, setup, captureEntry, useFused] in
                guard let (cb, enc) = self.hal.begin() else {
                    throw QWDecisionError.backendFailed("failed to open Metal command buffer for layers")
                }
                var preNormReady = false
                var finalDone = false
                for (offset, layer) in slice.enumerated() {
                    try self.encodeUntiledLayer(
                        enc: enc, layer: layer, items: items, seqOffsets: seqOffsets,
                        bufs: setup.bufs, groupTensor: setup.groupT, posTensor: setup.posT, ropeTables: setup.ropes,
                        captureEntry: captureEntry, layerIndex: startIdx + offset,
                        cbEndLayer: endIdx, useFusedResidual: useFused,
                        preNormReady: &preNormReady, didFinalNorm: &finalDone
                    )
                }
                try self.finishAndCheck(cb: cb, enc: enc, label: "layers")
                return finalDone
            }
            if cbDidFinal { didFinalNorm = true }
            layerIdx = endIdx
            await yieldIfSidecar()
        }
        return didFinalNorm
    }

    private func executeBatchedTiledLayersAsync(
        item: PreparedDecisionSeq, setup: TiledBackboneSetup,
        layersPerCB: Int, captureEntry: QWDecisionStateCache.Entry?, useFused: Bool
    ) async throws -> Bool {
        let tiledLayersPerCB = max(1, layersPerCB)
        var didFinalNorm = false
        var layerIdx = 0
        while layerIdx < weights.layers.count {
            let startIdx = layerIdx
            let endIdx = min(weights.layers.count, startIdx + tiledLayersPerCB)
            let cbDidFinal: Bool = try await runOnEvalQueue { [self, startIdx, endIdx, item, setup, captureEntry, useFused] in
                guard let (cb, enc) = self.hal.begin() else {
                    throw QWDecisionError.backendFailed("failed to open Metal CB for tiled layers")
                }
                var finalDone = false
                for l in startIdx..<endIdx {
                    if try self.encodeBatchedTiledLayer(
                        enc: enc, layerIndex: l, item: item, setup: setup,
                        captureEntry: captureEntry, useFused: useFused
                    ) { finalDone = true }
                }
                try self.finishAndCheck(cb: cb, enc: enc, label: "tiled layers")
                return finalDone
            }
            if cbDidFinal { didFinalNorm = true }
            layerIdx = endIdx
        }
        return didFinalNorm
    }

    private func encodeBatchedTiledLayer(
        enc: any MTLComputeCommandEncoder, layerIndex: Int, item: PreparedDecisionSeq,
        setup: TiledBackboneSetup, captureEntry: QWDecisionStateCache.Entry?, useFused: Bool
    ) throws -> Bool {
        let layer = weights.layers[layerIndex]
        let isLast = (layerIndex + 1 == weights.layers.count)
        let bufs = setup.bufs
        var finalDone = false
        switch layer.op {
        case .conv(let cw):
            try encodeTiledConvInPhase(enc: enc, cw: cw, layer: layer, item: item, bufs: bufs, useFused: useFused)
            var tOff = 0
            while tOff < bufs.totalSeqLen {
                let tLen = min(bufs.tileRows, bufs.totalSeqLen - tOff)
                if try encodeTiledConvOutTile(
                    enc: enc, cw: cw, layer: layer, bufs: bufs,
                    curOff: tOff, tLen: tLen, useFused: useFused, isLastLayer: isLast
                ) { finalDone = true }
                tOff += tLen
            }
        case .attn(let aw):
            let rt = setup.ropes[aw.ropeKind] ?? setup.ropes["default"]
            try encodeTiledAttnKVRange(
                enc: enc, aw: aw, layer: layer, bufs: bufs, posTensor: setup.posT, rt: rt,
                startOff: 0, chunkEnd: bufs.totalSeqLen, captureEntry: captureEntry,
                layerIndex: layerIndex, useFused: useFused
            )
            let (attnTopo, mediaLen) = resolveAttentionTopology(aw: aw, item: item)
            var qOff = 0
            while qOff < bufs.totalSeqLen {
                let tLen = min(bufs.tileRows, bufs.totalSeqLen - qOff)
                if try encodeTiledAttnQTile(
                    enc: enc, aw: aw, layer: layer, item: item, bufs: bufs,
                    groupTensor: setup.groupT, posTensor: setup.posT, rt: rt,
                    attnTopo: attnTopo, mediaLen: mediaLen,
                    curOff: qOff, tLen: tLen, useFused: useFused, isLastLayer: isLast
                ) { finalDone = true }
                qOff += tLen
            }
        }
        return finalDone
    }

    private func executePreemptibleTiledLayersAsync(
        item: PreparedDecisionSeq, setup: TiledBackboneSetup,
        captureEntry: QWDecisionStateCache.Entry?, useFused: Bool
    ) async throws -> Bool {
        var didFinalNorm = false
        for (layerIdx, layer) in weights.layers.enumerated() {
            let isLast = (layerIdx + 1 == weights.layers.count)
            switch layer.op {
            case .conv(let cw):
                if try await executeTiledConvLayerAsync(
                    cw: cw, layer: layer, item: item, bufs: setup.bufs, useFused: useFused, isLastLayer: isLast
                ) { didFinalNorm = true }
            case .attn(let aw):
                if try await executeTiledAttnLayerAsync(
                    aw: aw, layer: layer, item: item, bufs: setup.bufs,
                    groupTensor: setup.groupT, posTensor: setup.posT, ropeTables: setup.ropes,
                    captureEntry: captureEntry, layerIndex: layerIdx,
                    useFused: useFused, isLastLayer: isLast
                ) { didFinalNorm = true }
            }
        }
        return didFinalNorm
    }

    private func encodeTiledConvInPhase(
        enc: any MTLComputeCommandEncoder,
        cw: QWDecisionConvWeights,
        layer: QWDecisionLoadedLayer,
        item: PreparedDecisionSeq,
        bufs: DecisionBackboneBuffers,
        useFused: Bool
    ) throws {
        guard let convBcx16 = bufs.convBcx16, let convOut16 = bufs.convOut16 else {
            throw QWDecisionError.backendFailed("missing conv scratch buffers")
        }
        let sLen = bufs.totalSeqLen
        let tile = bufs.tileRows
        let hidden = descriptor.hidden
        var tOff = 0
        while tOff < sLen {
            let tLen = min(tile, sLen - tOff)
            let mutates = (cw.inProj?.needsRotation ?? false) && hal.weightBasis.rotatesActivations
            let inTile: QWTensorValue
            if useFused, let resAll = bufs.residualF32, let preNorm = layer.preBlockNorm {
                let resTile = resAll.slice(byteOffset: tOff * hidden * 4, count: tLen * hidden, dtype: .f32)
                let normSlice = bufs.normedTile16.slice(byteOffset: 0, count: tLen * hidden, dtype: .f16)
                try encodeFusedPreNormFromResidual(
                    enc, residual32: resTile, norm: preNorm, out16: normSlice,
                    rows: tLen, applyFwht32: mutates
                )
                inTile = normSlice
            } else {
                let xTile = bufs.x16.slice(byteOffset: tOff * hidden * 2, count: tLen * hidden, dtype: .f16)
                inTile = try encodeOptionalNorm(
                    enc, x16: xTile, norm: layer.preBlockNorm, out16: bufs.normedTile16,
                    rows: tLen, hidden: hidden, paddedElems: max(8, qwAlignUp(tLen * hidden, 8)), allowAlias: !mutates
                )
                if mutates {
                    try QWGemm.encodeFwht32(enc, hal: hal, x: inTile, count: tLen * hidden)
                    enc.memoryBarrier(scope: .buffers)
                }
            }
            if let inProj = cw.inProj {
                let cols = cw.isGated ? 3 * cw.channels : cw.channels
                let dst = convBcx16.slice(byteOffset: tOff * cols * 2, count: tLen * cols, dtype: .f16)
                try encodeLinear(enc, w: inProj, x16: inTile, y16: dst, scratch32: bufs.scratchTile32, rows: tLen)
            } else {
                let dst = convBcx16.slice(byteOffset: tOff * hidden * 2, count: tLen * hidden, dtype: .f16)
                try encodeCopyF16Slice(enc, src: inTile, dst: dst, elemCount: tLen * hidden)
            }
            enc.memoryBarrier(scope: .buffers)
            tOff += tLen
        }
        if cw.isGated {
            try shortConv.encodeGatedCausal(
                enc, bcx: convBcx16, weight: cw.convW, bias: cw.convB, out: convOut16,
                seqLen: sLen, channels: cw.channels, kernelSize: cw.kernelSize
            )
        } else if cw.isCentered {
            let mediaLen = item.visualSpans.last.map { $0.tokenOffset + $0.tokenCount } ?? 0
            let src = convBcx16.slice(byteOffset: 0, count: sLen * cw.channels, dtype: .f16)
            try shortConv.encodeCentered(
                enc, x: src, weight: cw.convW, bias: cw.convB, out: convOut16,
                seqLen: sLen, channels: cw.channels, kernelSize: cw.kernelSize, mediaPrefixLen: mediaLen
            )
        } else {
            let src = convBcx16.slice(byteOffset: 0, count: sLen * cw.channels, dtype: .f16)
            try shortConv.encodeCausal(
                enc, x: src, weight: cw.convW, bias: cw.convB,
                stateIn: nil, out: convOut16, stateOut: nil,
                seqLen: sLen, channels: cw.channels, kernelSize: cw.kernelSize
            )
        }
        enc.memoryBarrier(scope: .buffers)
    }

    private func encodeTiledConvOutTile(
        enc: any MTLComputeCommandEncoder,
        cw: QWDecisionConvWeights,
        layer: QWDecisionLoadedLayer,
        bufs: DecisionBackboneBuffers,
        curOff: Int,
        tLen: Int,
        useFused: Bool,
        isLastLayer: Bool
    ) throws -> Bool {
        guard let convOut16 = bufs.convOut16 else {
            throw QWDecisionError.backendFailed("missing conv scratch buffers")
        }
        let hidden = descriptor.hidden
        let cOut = convOut16.slice(byteOffset: curOff * cw.channels * 2, count: tLen * cw.channels, dtype: .f16)
        let xTile = bufs.x16.slice(byteOffset: curOff * hidden * 2, count: tLen * hidden, dtype: .f16)
        let resTile = bufs.residualF32?.slice(byteOffset: curOff * hidden * 4, count: tLen * hidden, dtype: .f32)
        if cw.outProj.needsRotation && hal.weightBasis.rotatesActivations {
            try QWGemm.encodeFwht32(enc, hal: hal, x: cOut, count: tLen * cw.channels)
            enc.memoryBarrier(scope: .buffers)
        }
        if useFused, let resTile, let preFFN = layer.preFFNNorm {
            let normSlice = bufs.normedTile16.slice(byteOffset: 0, count: tLen * hidden, dtype: .f16)
            let ffnRot = ((layer.w13?.needsRotation ?? false) || (layer.w1?.needsRotation ?? false))
                && hal.weightBasis.rotatesActivations
            try encodeFusedOutResidual(
                enc, w: cw.outProj, bias: nil, in16: cOut,
                residual32: resTile, branch16: bufs.branchTile16, scratch32: bufs.scratchTile32,
                rows: tLen, nextNorm: preFFN, nextOut16: normSlice, applyFwht32: ffnRot
            )
            let finalNorm = isLastLayer ? weights.finalNorm : nil
            let castOut = (isLastLayer && finalNorm == nil) ? xTile : nil
            try encodeFusedFFNBlock(
                enc, layer: layer, rows: tLen, ffnSrc16: normSlice,
                residual32: resTile, branch16: bufs.branchTile16,
                ffnGu16: bufs.ffnGuTile16, ffnAct16: bufs.ffnActTile16, scratch32: bufs.scratchTile32,
                nextNorm: finalNorm, nextOut16: finalNorm != nil ? xTile : nil,
                nextApplyFwht32: false, castToX16: castOut
            )
            return finalNorm != nil
        }
        try encodeOutAndResidual(
            enc: enc, w: cw.outProj, bias: nil, in16: cOut, branch16: bufs.branchTile16,
            postNorm: layer.postBlockNorm, x16: xTile, residualF32: resTile,
            scratch32: bufs.scratchTile32, seqLen: tLen, hidden: hidden
        )
        enc.memoryBarrier(scope: .buffers)
        try encodeFFNBlock(
            enc: enc, layer: layer, rows: tLen, paddedElems: max(8, qwAlignUp(tLen * hidden, 8)),
            x16: xTile, residualF32: resTile,
            normed16: bufs.normedTile16, branch16: bufs.branchTile16,
            ffnGu16: bufs.ffnGuTile16, ffnAct16: bufs.ffnActTile16, scratch32: bufs.scratchTile32
        )
        return false
    }

    private func executeTiledConvLayerAsync(
        cw: QWDecisionConvWeights,
        layer: QWDecisionLoadedLayer,
        item: PreparedDecisionSeq,
        bufs: DecisionBackboneBuffers,
        useFused: Bool,
        isLastLayer: Bool
    ) async throws -> Bool {
        let sLen = bufs.totalSeqLen
        let tile = bufs.tileRows
        try await runOnEvalQueue { [self, cw, layer, item, bufs, useFused] in
            guard let (cb, enc) = self.hal.begin() else {
                throw QWDecisionError.backendFailed("failed to open Metal CB for tiled conv")
            }
            try self.encodeTiledConvInPhase(enc: enc, cw: cw, layer: layer, item: item, bufs: bufs, useFused: useFused)
            try self.finishAndCheck(cb: cb, enc: enc, label: "tiled conv")
        }
        await yieldIfSidecar()

        var didFinal = false
        var tOff = 0
        while tOff < sLen {
            let tLen = min(tile, sLen - tOff)
            let curOff = tOff
            let tileDone: Bool = try await runOnEvalQueue { [self, cw, layer, bufs, curOff, tLen, useFused, isLastLayer] in
                guard let (cb, enc) = self.hal.begin() else {
                    throw QWDecisionError.backendFailed("failed to open Metal CB for tiled conv FFN")
                }
                let d = try self.encodeTiledConvOutTile(
                    enc: enc, cw: cw, layer: layer, bufs: bufs,
                    curOff: curOff, tLen: tLen, useFused: useFused, isLastLayer: isLastLayer
                )
                try self.finishAndCheck(cb: cb, enc: enc, label: "tiled conv post+ffn")
                return d
            }
            if tileDone { didFinal = true }
            tOff += tLen
            await yieldIfSidecar()
        }
        return didFinal
    }

    private func encodeTiledPreBlockInput(
        _ enc: any MTLComputeCommandEncoder,
        layer: QWDecisionLoadedLayer,
        bufs: DecisionBackboneBuffers,
        tOff: Int, tLen: Int, useFused: Bool, fuseFwht32: Bool, allowAlias: Bool
    ) throws -> QWTensorValue {
        let hidden = descriptor.hidden
        if useFused, let resAll = bufs.residualF32, let preNorm = layer.preBlockNorm {
            let resTile = resAll.slice(byteOffset: tOff * hidden * 4, count: tLen * hidden, dtype: .f32)
            let normSlice = bufs.normedTile16.slice(byteOffset: 0, count: tLen * hidden, dtype: .f16)
            try encodeFusedPreNormFromResidual(
                enc, residual32: resTile, norm: preNorm, out16: normSlice,
                rows: tLen, applyFwht32: fuseFwht32
            )
            return normSlice
        }
        let xTile = bufs.x16.slice(byteOffset: tOff * hidden * 2, count: tLen * hidden, dtype: .f16)
        return try encodeOptionalNorm(
            enc, x16: xTile, norm: layer.preBlockNorm, out16: bufs.normedTile16,
            rows: tLen, hidden: hidden, paddedElems: max(8, qwAlignUp(tLen * hidden, 8)), allowAlias: allowAlias
        )
    }

    private func encodeTiledAttnKVRange(
        enc: any MTLComputeCommandEncoder,
        aw: QWDecisionAttnLayerWeights,
        layer: QWDecisionLoadedLayer,
        bufs: DecisionBackboneBuffers,
        posTensor: QWTensorValue?,
        rt: QWDecisionScratchArena.RopeTableEntry?,
        startOff: Int,
        chunkEnd: Int,
        captureEntry: QWDecisionStateCache.Entry?,
        layerIndex: Int,
        useFused: Bool
    ) throws {
        let hidden = descriptor.hidden
        let kvHeads = descriptor.kvHeads
        let headDim = descriptor.headDim
        let kvDim = kvHeads * headDim
        var tOff = startOff
        while tOff < chunkEnd {
            let tLen = min(bufs.tileRows, chunkEnd - tOff)
            let kvRot = (aw.kProj.needsRotation || aw.vProj.needsRotation) && hal.weightBasis.rotatesActivations
            let inTile = try encodeTiledPreBlockInput(
                enc, layer: layer, bufs: bufs, tOff: tOff, tLen: tLen,
                useFused: useFused, fuseFwht32: kvRot, allowAlias: !kvRot
            )
            if kvRot && !(useFused && bufs.residualF32 != nil && layer.preBlockNorm != nil) {
                try QWGemm.encodeFwht32(enc, hal: hal, x: inTile, count: tLen * hidden)
                enc.memoryBarrier(scope: .buffers)
            }
            let kvElems = tLen * kvDim
            let kOut = bufs.kRot16.slice(byteOffset: tOff * kvDim * 2, count: kvElems, dtype: .f16)
            let vDst = bufs.vBuf16.slice(byteOffset: tOff * kvDim * 2, count: kvElems, dtype: .f16)
            try encodeTiledKVTileProjection(
                enc, aw: aw, inTile: inTile, bufs: bufs, kOut: kOut, vDst: vDst,
                posTensor: posTensor, rt: rt, tOff: tOff, tLen: tLen
            )
            if let cap = captureEntry, tOff < cap.stateLen {
                let copyElems = min(tLen, cap.stateLen - tOff) * kvDim
                let offBytes = tOff * kvDim * 2
                try encodeCopyF16Slice(
                    enc, src: bufs.kRot16.slice(byteOffset: offBytes, count: copyElems, dtype: .f16),
                    dst: cap.kSlice(layer: layerIndex).slice(byteOffset: offBytes, count: copyElems, dtype: .f16),
                    elemCount: copyElems
                )
                try encodeCopyF16Slice(
                    enc, src: bufs.vBuf16.slice(byteOffset: offBytes, count: copyElems, dtype: .f16),
                    dst: cap.vSlice(layer: layerIndex).slice(byteOffset: offBytes, count: copyElems, dtype: .f16),
                    elemCount: copyElems
                )
                enc.memoryBarrier(scope: .buffers)
            }
            tOff += tLen
        }
    }

    private func encodeTiledKVTileProjection(
        _ enc: any MTLComputeCommandEncoder,
        aw: QWDecisionAttnLayerWeights, inTile: QWTensorValue, bufs: DecisionBackboneBuffers,
        kOut: QWTensorValue, vDst: QWTensorValue, posTensor: QWTensorValue?,
        rt: QWDecisionScratchArena.RopeTableEntry?, tOff: Int, tLen: Int
    ) throws {
        let kvHeads = descriptor.kvHeads
        let headDim = descriptor.headDim
        let kvDim = kvHeads * headDim
        if let kvProj = aw.kvProj,
           QWRopeApply.supportsDecisionSplitRopeQKV(headDim: headDim, rotaryDims: rt?.rotaryDims) {
            let kvRaw = bufs.qkvTile16.slice(byteOffset: 0, count: tLen * 2 * kvDim, dtype: .f16)
            try encodeLinear(enc, w: kvProj, x16: inTile, y16: kvRaw, scratch32: bufs.scratchTile32, rows: tLen)
            enc.memoryBarrier(scope: .buffers)
            let kvBiasSlice = aw.qkvBias?.slice(byteOffset: descriptor.qHeads * headDim * 2, count: 2 * kvDim, dtype: .f16)
            let posSlice = posTensor?.slice(byteOffset: tOff * 4, count: tLen, dtype: .i32)
            try QWRopeApply.encodeDecisionSplitRopeQKV(
                enc, hal: hal, qkvIn: kvRaw, qOut: nil, kOut: kOut, vOut: vDst,
                qkvBias: kvBiasSlice, qNorm: nil, kNorm: aw.kNorm,
                table: rt?.table, tableRows: rt?.rows ?? 0, posIds: posSlice, posOffset: tOff,
                seqLen: tLen, qHeads: 0, kvHeads: kvHeads, headDim: headDim,
                rotaryDims: rt?.rotaryDims ?? 0, zeroTail: rt?.zeroTailArg ?? false,
                eps: descriptor.rmsEps, unitOffset: 0
            )
            enc.memoryBarrier(scope: .buffers)
            return
        }
        let kDst = (rt != nil) ? bufs.kTile16.slice(byteOffset: 0, count: tLen * kvDim, dtype: .f16) : kOut
        try encodeLinear(enc, w: aw.kProj, x16: inTile, y16: kDst, scratch32: bufs.scratchTile32, rows: tLen)
        try encodeLinear(enc, w: aw.vProj, x16: inTile, y16: vDst, scratch32: bufs.scratchTile32, rows: tLen)
        enc.memoryBarrier(scope: .buffers)
        if let kb = aw.kBias { try addBiasIfAligned(enc, x16: kDst, bias: kb, rows: tLen, cols: kvDim) }
        if let vb = aw.vBias { try addBiasIfAligned(enc, x16: vDst, bias: vb, rows: tLen, cols: kvDim) }
        if aw.kBias != nil || aw.vBias != nil { enc.memoryBarrier(scope: .buffers) }
        if let kN = aw.kNorm {
            try QWNorm.encodeArbitraryRMSNorm(
                enc, hal: hal, x: kDst, gamma: kN, out: kDst,
                rows: tLen * kvHeads, hidden: headDim, eps: descriptor.rmsEps, hasUnitOffset: false
            )
            enc.memoryBarrier(scope: .buffers)
        }
        guard let rt else { return }
        if let posTensor {
            try QWRopeApply.encodeIndexed(
                enc, hal: hal, x: kDst, out: kOut, table: rt.table, tableRows: rt.rows,
                posIds: posTensor.slice(byteOffset: tOff * 4, count: tLen, dtype: .i32),
                seqLen: tLen, numHeads: kvHeads, headDim: headDim, rotaryDims: rt.rotaryDims,
                zeroTail: rt.zeroTailArg
            )
        } else {
            try QWRopeApply.encodeZeroTail(
                enc, hal: hal, x: kDst, out: kOut, table: rt.table,
                seqLen: tLen, numHeads: kvHeads, headDim: headDim, rotaryDims: rt.rotaryDims,
                posOffset: tOff, zeroTail: rt.zeroTailArg
            )
        }
        enc.memoryBarrier(scope: .buffers)
    }

    private func encodeTiledQProjection(
        _ enc: any MTLComputeCommandEncoder,
        aw: QWDecisionAttnLayerWeights, inTile: QWTensorValue, bufs: DecisionBackboneBuffers,
        posTensor: QWTensorValue?, rt: QWDecisionScratchArena.RopeTableEntry?, curOff: Int, tLen: Int
    ) throws -> QWTensorValue {
        let qHeads = descriptor.qHeads
        let headDim = descriptor.headDim
        let qElems = tLen * qHeads * headDim
        let qRaw = bufs.qTile16.slice(byteOffset: 0, count: qElems, dtype: .f16)
        let qRot = bufs.qRotTile16.slice(byteOffset: 0, count: qElems, dtype: .f16)
        try encodeLinear(enc, w: aw.qProj, x16: inTile, y16: qRaw, scratch32: bufs.scratchTile32, rows: tLen)
        enc.memoryBarrier(scope: .buffers)
        if let qb = aw.qBias {
            try addBiasIfAligned(enc, x16: qRaw, bias: qb, rows: tLen, cols: qHeads * headDim)
            enc.memoryBarrier(scope: .buffers)
        }
        if let qN = aw.qNorm {
            try QWNorm.encodeArbitraryRMSNorm(
                enc, hal: hal, x: qRaw, gamma: qN, out: qRaw,
                rows: tLen * qHeads, hidden: headDim, eps: descriptor.rmsEps, hasUnitOffset: false
            )
            enc.memoryBarrier(scope: .buffers)
        }
        guard let rt else { return qRaw }
        let qScale = descriptor.queryPosScaling
        if let posTensor {
            try QWRopeApply.encodeIndexed(
                enc, hal: hal, x: qRaw, out: qRot, table: rt.table, tableRows: rt.rows,
                posIds: posTensor.slice(byteOffset: curOff * 4, count: tLen, dtype: .i32),
                seqLen: tLen, numHeads: qHeads, headDim: headDim, rotaryDims: rt.rotaryDims,
                zeroTail: rt.zeroTailArg, llama4Beta: qScale?.beta ?? 0,
                llama4OrigMaxPos: qScale?.originalMaxPosition ?? 0
            )
        } else {
            try QWRopeApply.encodeZeroTail(
                enc, hal: hal, x: qRaw, out: qRot, table: rt.table,
                seqLen: tLen, numHeads: qHeads, headDim: headDim, rotaryDims: rt.rotaryDims,
                posOffset: curOff, zeroTail: rt.zeroTailArg
            )
        }
        enc.memoryBarrier(scope: .buffers)
        return qRot
    }

    private func encodeTiledAttnQTile(
        enc: any MTLComputeCommandEncoder,
        aw: QWDecisionAttnLayerWeights,
        layer: QWDecisionLoadedLayer,
        item: PreparedDecisionSeq,
        bufs: DecisionBackboneBuffers,
        groupTensor: QWTensorValue,
        posTensor: QWTensorValue?,
        rt: QWDecisionScratchArena.RopeTableEntry?,
        attnTopo: QWDecisionModelConfig.AttentionTopology,
        mediaLen: Int,
        curOff: Int,
        tLen: Int,
        useFused: Bool,
        isLastLayer: Bool
    ) throws -> Bool {
        let hidden = descriptor.hidden
        let qHeads = descriptor.qHeads
        let headDim = descriptor.headDim
        let xTile = bufs.x16.slice(byteOffset: curOff * hidden * 2, count: tLen * hidden, dtype: .f16)
        let resTile = bufs.residualF32?.slice(byteOffset: curOff * hidden * 4, count: tLen * hidden, dtype: .f32)
        let qMut = aw.qProj.needsRotation && hal.weightBasis.rotatesActivations
        let fuseQRot = qMut && aw.gateProj == nil
        let inTile = try encodeTiledPreBlockInput(
            enc, layer: layer, bufs: bufs, tOff: curOff, tLen: tLen,
            useFused: useFused, fuseFwht32: fuseQRot, allowAlias: !qMut
        )
        let gSlice = bufs.gateTile16?.slice(byteOffset: 0, count: tLen * qHeads, dtype: .f16)
        if let gateProj = aw.gateProj, let gSlice {
            try encodeLinear(enc, w: gateProj, x16: inTile, y16: gSlice, scratch32: bufs.scratchTile32, rows: tLen)
        }
        if qMut && !(useFused && fuseQRot && resTile != nil && layer.preBlockNorm != nil) {
            try QWGemm.encodeFwht32(enc, hal: hal, x: inTile, count: tLen * hidden)
            enc.memoryBarrier(scope: .buffers)
        }
        let qActive = try encodeTiledQProjection(
            enc, aw: aw, inTile: inTile, bufs: bufs, posTensor: posTensor, rt: rt, curOff: curOff, tLen: tLen
        )
        let qElems = tLen * qHeads * headDim
        let attnOut = bufs.attnOutTile16.slice(byteOffset: 0, count: qElems, dtype: .f16)
        try topoAttn.encodePrefill(
            enc, q: qActive, k: bufs.kRot16, v: bufs.vBuf16, groupIds: groupTensor, out: attnOut,
            seqLen: bufs.totalSeqLen, qHeads: qHeads, kvHeads: descriptor.kvHeads, headDim: headDim,
            topology: attnTopo, stateEndPos: aw.isSliding ? 0 : item.stateEndPos,
            mediaPrefixLen: mediaLen, slidingWindow: aw.isSliding ? aw.slidingWindow : 0,
            qLen: tLen, qOffset: curOff
        )
        if aw.gateProj != nil, let gSlice {
            enc.memoryBarrier(scope: .buffers)
            try topoAttn.encodeHeadwiseSigmoidGate(
                enc, out: attnOut, gate: gSlice, seqLen: tLen, qHeads: qHeads, headDim: headDim
            )
        }
        enc.memoryBarrier(scope: .buffers)
        if aw.oProj.needsRotation && hal.weightBasis.rotatesActivations {
            try QWGemm.encodeFwht32(enc, hal: hal, x: attnOut, count: qElems)
            enc.memoryBarrier(scope: .buffers)
        }
        if useFused, let resTile, let preFFN = layer.preFFNNorm {
            let normSlice = bufs.normedTile16.slice(byteOffset: 0, count: tLen * hidden, dtype: .f16)
            let ffnRot = ((layer.w13?.needsRotation ?? false) || (layer.w1?.needsRotation ?? false))
                && hal.weightBasis.rotatesActivations
            try encodeFusedOutResidual(
                enc, w: aw.oProj, bias: aw.oBias, in16: attnOut,
                residual32: resTile, branch16: bufs.branchTile16, scratch32: bufs.scratchTile32,
                rows: tLen, nextNorm: preFFN, nextOut16: normSlice, applyFwht32: ffnRot
            )
            let finalNorm = isLastLayer ? weights.finalNorm : nil
            try encodeFusedFFNBlock(
                enc, layer: layer, rows: tLen, ffnSrc16: normSlice,
                residual32: resTile, branch16: bufs.branchTile16,
                ffnGu16: bufs.ffnGuTile16, ffnAct16: bufs.ffnActTile16, scratch32: bufs.scratchTile32,
                nextNorm: finalNorm, nextOut16: finalNorm != nil ? xTile : nil,
                nextApplyFwht32: false, castToX16: (isLastLayer && finalNorm == nil) ? xTile : nil
            )
            return finalNorm != nil
        }
        try encodeOutAndResidual(
            enc: enc, w: aw.oProj, bias: aw.oBias, in16: attnOut, branch16: bufs.branchTile16,
            postNorm: layer.postBlockNorm, x16: xTile, residualF32: resTile,
            scratch32: bufs.scratchTile32, seqLen: tLen, hidden: hidden
        )
        enc.memoryBarrier(scope: .buffers)
        try encodeFFNBlock(
            enc: enc, layer: layer, rows: tLen, paddedElems: max(8, qwAlignUp(tLen * hidden, 8)),
            x16: xTile, residualF32: resTile,
            normed16: bufs.normedTile16, branch16: bufs.branchTile16,
            ffnGu16: bufs.ffnGuTile16, ffnAct16: bufs.ffnActTile16, scratch32: bufs.scratchTile32
        )
        return false
    }

    private func executeTiledAttnLayerAsync(
        aw: QWDecisionAttnLayerWeights,
        layer: QWDecisionLoadedLayer,
        item: PreparedDecisionSeq,
        bufs: DecisionBackboneBuffers,
        groupTensor: QWTensorValue,
        posTensor: QWTensorValue?,
        ropeTables: [String: QWDecisionScratchArena.RopeTableEntry],
        captureEntry: QWDecisionStateCache.Entry? = nil,
        layerIndex: Int = 0,
        useFused: Bool,
        isLastLayer: Bool
    ) async throws -> Bool {
        let sLen = bufs.totalSeqLen
        let tile = bufs.tileRows
        let rt = ropeTables[aw.ropeKind] ?? ropeTables["default"]

        let kvTilesPerCB = max(1, min(8, 16_384 / max(1, tile)))
        var kvOff = 0
        while kvOff < sLen {
            let chunkEnd = min(sLen, kvOff + kvTilesPerCB * tile)
            let startOff = kvOff
            try await runOnEvalQueue { [self, aw, layer, bufs, posTensor, rt, startOff, chunkEnd, captureEntry, layerIndex, useFused] in
                guard let (cb, enc) = self.hal.begin() else {
                    throw QWDecisionError.backendFailed("failed to open Metal CB for tiled KV")
                }
                try self.encodeTiledAttnKVRange(
                    enc: enc, aw: aw, layer: layer, bufs: bufs, posTensor: posTensor, rt: rt,
                    startOff: startOff, chunkEnd: chunkEnd, captureEntry: captureEntry,
                    layerIndex: layerIndex, useFused: useFused
                )
                try self.finishAndCheck(cb: cb, enc: enc, label: "tiled kv")
            }
            kvOff = chunkEnd
            await yieldIfSidecar()
        }

        let (attnTopo, mediaLen) = resolveAttentionTopology(aw: aw, item: item)
        var didFinal = false
        var qOff = 0
        while qOff < sLen {
            let tLen = min(tile, sLen - qOff)
            let curOff = qOff
            let tileDone: Bool = try await runOnEvalQueue { [self, aw, layer, item, bufs, groupTensor, posTensor, rt, attnTopo, mediaLen, curOff, tLen, useFused, isLastLayer] in
                guard let (cb, enc) = self.hal.begin() else {
                    throw QWDecisionError.backendFailed("failed to open Metal CB for tiled Q+Attn+FFN")
                }
                let d = try self.encodeTiledAttnQTile(
                    enc: enc, aw: aw, layer: layer, item: item, bufs: bufs,
                    groupTensor: groupTensor, posTensor: posTensor, rt: rt,
                    attnTopo: attnTopo, mediaLen: mediaLen,
                    curOff: curOff, tLen: tLen, useFused: useFused, isLastLayer: isLastLayer
                )
                try self.finishAndCheck(cb: cb, enc: enc, label: "tiled q+attn+ffn")
                return d
            }
            if tileDone { didFinal = true }
            qOff += tLen
            await yieldIfSidecar()
        }
        return didFinal
    }
}
