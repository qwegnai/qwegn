// QWMLAAttnOperator+DSAState.swift — Snapshot/restore helpers for DSA indexer pools,
// Polar Split-SoA sidecars, KeyCompressor tail, and kPe rings.
import Foundation
import Metal
import QWAlloc
import QWCore

extension QWMLAAttnOperator {
    internal func captureDSAIndexerState(position: Int) -> Data {
        let capLimit = max(maxBlocks, maxContext)
        precondition(position >= 0 && position <= capLimit)
        var out = Data(capacity: indexerStateBytes(position: position))
        let base = region.pointer
        withExtendedLifetime(region.buffer) {
            for ls in layers {
                if ls.hasIndexer {
                    let pRows = ls.hasKeyCompressor ? (position >> poolShift) : position
                    Self.appendSidecarSnapshot(
                        into: &out, basePtr: base, offset: ls.pooledKeys.offset,
                        polarScaleRelByteOff: ls.pooledPolarRmsByteOff, rows: pRows, fullRowBytes: idxDim * 2
                    )
                    if ls.hasKeyCompressor, let mp = ls.mropePosPending {
                        let kp = 1 << poolShift
                        let open0 = (position / kp) * kp
                        for p in open0..<position {
                            let r = p & (ringCap - 1)
                            out.append(base.advanced(by: ls.kPending.offset + r * idxDim * 2).assumingMemoryBound(to: UInt8.self), count: idxDim * 2)
                            out.append(base.advanced(by: mp.offset + r * 12).assumingMemoryBound(to: UInt8.self), count: 12)
                        }
                    }
                }
                if let kPe = ls.kPeCache {
                    let peRows = ls.kPeRingCap > 0 ? min(position, ls.kPeRingCap) : position
                    Self.appendSidecarSnapshot(
                        into: &out, basePtr: base, offset: kPe.offset,
                        polarScaleRelByteOff: ls.kPePolarScaleByteOff, rows: peRows, fullRowBytes: ropeDim * 2
                    )
                }
            }
        }
        return out
    }

    internal func restoreDSAIndexerState(_ data: Data, position: Int) -> Bool {
        let capLimit = max(maxBlocks, maxContext)
        guard position >= 0, position <= capLimit,
              data.count == indexerStateBytes(position: position) else { return false }
        let base = region.pointer
        withExtendedLifetime(region.buffer) {
            data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                guard let srcBase = raw.baseAddress else { return }
                var src = 0
                for ls in layers {
                    if ls.hasIndexer {
                        let pRows = ls.hasKeyCompressor ? (position >> poolShift) : position
                        Self.restoreSidecarSnapshot(
                            from: srcBase, cursor: &src, basePtr: base, offset: ls.pooledKeys.offset,
                            polarScaleRelByteOff: ls.pooledPolarRmsByteOff, rows: pRows, fullRowBytes: idxDim * 2
                        )
                        if ls.hasKeyCompressor, let mp = ls.mropePosPending {
                            let kp = 1 << poolShift
                            let open0 = (position / kp) * kp
                            for p in open0..<position {
                                let r = p & (ringCap - 1)
                                base.advanced(by: ls.kPending.offset + r * idxDim * 2).copyMemory(from: srcBase.advanced(by: src), byteCount: idxDim * 2)
                                src += idxDim * 2
                                base.advanced(by: mp.offset + r * 12).copyMemory(from: srcBase.advanced(by: src), byteCount: 12)
                                src += 12
                            }
                        }
                    }
                    if let kPe = ls.kPeCache {
                        let peRows = ls.kPeRingCap > 0 ? min(position, ls.kPeRingCap) : position
                        Self.restoreSidecarSnapshot(
                            from: srcBase, cursor: &src, basePtr: base, offset: kPe.offset,
                            polarScaleRelByteOff: ls.kPePolarScaleByteOff, rows: peRows, fullRowBytes: ropeDim * 2
                        )
                    }
                }
            }
        }
        resetCoarseWatermarks()
        return true
    }

    internal func liveDSASessionStashBytes(trunkPosition: Int, mtpLayerIndex: Int?, mtpPosition: Int) -> Int {
        let idxStride = idxDim * 2
        let peStride = ropeDim * 2
        var total = 0
        for (i, ls) in layers.enumerated() {
            let pos = max(0, (i == mtpLayerIndex) ? mtpPosition : trunkPosition)
            if ls.hasIndexer {
                let pRows = ls.hasKeyCompressor ? (pos >> poolShift) : pos
                total += Self.sidecarSnapshotBytes(
                    rows: pRows, fullRowBytes: idxStride, polarScaleRelByteOff: ls.pooledPolarRmsByteOff
                )
                if ls.hasKeyCompressor {
                    total += ringCap * (idxStride + 12)
                }
            }
            if ls.kPeCache != nil {
                let peRows = ls.kPeRingCap > 0 ? min(pos, ls.kPeRingCap) : pos
                total += Self.sidecarSnapshotBytes(
                    rows: peRows, fullRowBytes: peStride, polarScaleRelByteOff: ls.kPePolarScaleByteOff
                )
            }
        }
        return total
    }

    internal func captureDSALiveSessionStash(trunkPosition: Int, mtpLayerIndex: Int?, mtpPosition: Int) -> Data {
        precondition(trunkPosition >= 0 && mtpPosition >= 0)
        let capLimit = max(maxBlocks, maxContext)
        var out = Data(capacity: liveDSASessionStashBytes(trunkPosition: trunkPosition, mtpLayerIndex: mtpLayerIndex, mtpPosition: mtpPosition))
        let base = region.pointer
        withExtendedLifetime(region.buffer) {
            for (i, ls) in layers.enumerated() {
                let pos = max(0, (i == mtpLayerIndex) ? mtpPosition : trunkPosition)
                precondition(pos <= capLimit)
                if ls.hasIndexer {
                    let pRows = ls.hasKeyCompressor ? (pos >> poolShift) : pos
                    Self.appendSidecarSnapshot(
                        into: &out, basePtr: base, offset: ls.pooledKeys.offset,
                        polarScaleRelByteOff: ls.pooledPolarRmsByteOff, rows: pRows, fullRowBytes: idxDim * 2
                    )
                    if ls.hasKeyCompressor, let mp = ls.mropePosPending {
                        out.append(base.advanced(by: ls.kPending.offset).assumingMemoryBound(to: UInt8.self), count: ringCap * idxDim * 2)
                        out.append(base.advanced(by: mp.offset).assumingMemoryBound(to: UInt8.self), count: ringCap * 12)
                    }
                }
                if let kPe = ls.kPeCache {
                    let peRows = ls.kPeRingCap > 0 ? min(pos, ls.kPeRingCap) : pos
                    Self.appendSidecarSnapshot(
                        into: &out, basePtr: base, offset: kPe.offset,
                        polarScaleRelByteOff: ls.kPePolarScaleByteOff, rows: peRows, fullRowBytes: ropeDim * 2
                    )
                }
            }
        }
        return out
    }

    internal func restoreDSALiveSessionStash(_ data: Data, trunkPosition: Int, mtpLayerIndex: Int?, mtpPosition: Int) -> Bool {
        let capLimit = max(maxBlocks, maxContext)
        guard trunkPosition >= 0, mtpPosition >= 0,
              data.count == liveDSASessionStashBytes(trunkPosition: trunkPosition, mtpLayerIndex: mtpLayerIndex, mtpPosition: mtpPosition) else {
            return false
        }
        for (i, ls) in layers.enumerated() {
            let pos = max(0, (i == mtpLayerIndex) ? mtpPosition : trunkPosition)
            let limit = ls.hasKeyCompressor ? capLimit : (ls.hasIndexer ? maxBlocks : capLimit)
            if pos > limit { return false }
        }
        let base = region.pointer
        withExtendedLifetime(region.buffer) {
            data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                guard let srcBase = raw.baseAddress else { return }
                var src = 0
                for (i, ls) in layers.enumerated() {
                    let pos = max(0, (i == mtpLayerIndex) ? mtpPosition : trunkPosition)
                    if ls.hasIndexer {
                        let pRows = ls.hasKeyCompressor ? (pos >> poolShift) : pos
                        Self.restoreSidecarSnapshot(
                            from: srcBase, cursor: &src, basePtr: base, offset: ls.pooledKeys.offset,
                            polarScaleRelByteOff: ls.pooledPolarRmsByteOff, rows: pRows, fullRowBytes: idxDim * 2
                        )
                        if ls.hasKeyCompressor, let mp = ls.mropePosPending {
                            let kBytes = ringCap * idxDim * 2
                            base.advanced(by: ls.kPending.offset).copyMemory(from: srcBase.advanced(by: src), byteCount: kBytes)
                            src += kBytes
                            base.advanced(by: mp.offset).copyMemory(from: srcBase.advanced(by: src), byteCount: ringCap * 12)
                            src += ringCap * 12
                        }
                    }
                    if let kPe = ls.kPeCache {
                        let peRows = ls.kPeRingCap > 0 ? min(pos, ls.kPeRingCap) : pos
                        Self.restoreSidecarSnapshot(
                            from: srcBase, cursor: &src, basePtr: base, offset: kPe.offset,
                            polarScaleRelByteOff: ls.kPePolarScaleByteOff, rows: peRows, fullRowBytes: ropeDim * 2
                        )
                    }
                }
            }
        }
        resetCoarseWatermarks()
        return true
    }

    internal func encodeBatchIndexerSelection(
        _ enc: any MTLComputeCommandEncoder,
        ln1: QWTensorValue,
        mlaW: LayerWeights,
        slots: [DecodeBatchSlot],
        effDense: Bool,
        effIdxHeads: Int,
        effIdxDim: Int,
        effTopK: Int,
        lsWin: Int,
        callQChannels: Int,
        callQFullStride: Int
    ) throws {
        guard !effDense else { return }
        let B = slots.count
        let anySparse = slots.contains { $0.position + 1 > effTopK + lsWin }
        guard anySparse else { return }
        guard lsWin <= 0xFFFF else { throw QWAttnError.badShape("MLA slidingWindow \(lsWin) exceeds 16 bits") }

        let allowFlashDecode = ProcessInfo.processInfo.environment["QW_MLA_FLASHINDEXER_DECODE"] != "0"
        var selHeads = effIdxHeads
        var selQChannels = callQChannels
        var selQStride = callQFullStride
        var useFlash = false
        if flashIndexerEnabled && allowFlashDecode
            && effIdxHeads > Self.flashIndexerSelHeads && effIdxHeads <= 64
            && geometry.hidden > 0,
           let gateW = mlaW.flashGateW, let bias = mlaW.flashBias,
           let psoFlashIndexerSelectHeads {
            enc.useResource(gateW.region.buffer, usage: .read)
            enc.useResource(bias.region.buffer, usage: .read)
            var fiP = FlashIndexerParams(
                T: UInt32(B), hidden: UInt32(geometry.hidden),
                fullIdxHeads: UInt32(effIdxHeads), selHeads: UInt32(Self.flashIndexerSelHeads),
                idxDim: UInt32(effIdxDim), qChannels: UInt32(callQChannels), qFullStride: UInt32(callQFullStride)
            )
            enc.setComputePipelineState(psoFlashIndexerSelectHeads)
            ln1.bind(enc, index: 0); gateW.bind(enc, index: 1); bias.bind(enc, index: 2)
            idxWeightsScratch.bind(enc, index: 3); mlaQFullScratch.bind(enc, index: 4)
            flashQSelScratch.bind(enc, index: 5); flashWSelScratch.bind(enc, index: 6)
            enc.setBytes(&fiP, length: MemoryLayout<FlashIndexerParams>.stride, index: 7)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: (B + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                pipeline: psoFlashIndexerSelectHeads)
            enc.memoryBarrier(scope: .buffers)
            selHeads = Self.flashIndexerSelHeads
            selQChannels = 0
            selQStride = Self.flashIndexerSelHeads * effIdxDim
            useFlash = true
        }

        let qSrc = useFlash ? flashQSelScratch : mlaQFullScratch
        let wSrc = useFlash ? flashWSelScratch : idxWeightsScratch
        for b in 0..<B {
            let slot = slots[b]
            guard slot.position + 1 > effTopK + lsWin else { continue }
            let qFullRow = qSrc.slice(byteOffset: b * selQStride * 2, count: selQStride, dtype: .f16)
            let idxWRow = wSrc.slice(byteOffset: b * max(1, selHeads) * 4, count: max(1, selHeads), dtype: .f32)
            let listRow = blockListScratch.slice(byteOffset: b * listStride * 4, count: listStride, dtype: .i32)
            let countRow = blockCountScratch.slice(byteOffset: b * 4, count: 1, dtype: .i32)

            if let coarsePipeline, slot.state.coarseCSR != nil, let sState = slot.sessionState {
                let layerIdx = slot.state.fullAttentionIndex
                let savedWM = coarsePipeline.watermarks[layerIdx]
                coarsePipeline.watermarks[layerIdx] = sState.emeansWatermarks[layerIdx]
                let usedCoarse = encodeMZFCoarsePruneIfEligible(
                    enc, ls: slot.state, fullAttnLayer: layerIdx,
                    qFullSub: qFullRow, idxWSub: idxWRow, listSub: listRow, countSub: countRow,
                    pos0: slot.position, batchRows: 1, totalRows: 1, windowBlocks: lsWin,
                    effIdxHeads: selHeads, effQChannels: selQChannels)
                sState.emeansWatermarks[layerIdx] = coarsePipeline.watermarks[layerIdx]
                coarsePipeline.watermarks[layerIdx] = savedWM
                if usedCoarse { continue }
            }

            let expandFlag: UInt32 = slot.state.hasKeyCompressor ? 0x2000 : 0
            let packedIdxHeads: UInt32 = (poolShift == 2 && lsWin == 0 && expandFlag == 0)
                ? UInt32(selHeads)
                : (UInt32(selHeads & 0xFF) | 0x1000 | expandFlag | (UInt32(poolShift & 0xF) << 8) | (UInt32(lsWin) << 16))
            let midPools = slot.state.hasKeyCompressor
                ? (slot.position >> poolShift)
                : (((slot.position + 1) >> poolShift) - lsWin)
            var idxP = IndexerParams(
                T: 1, pos0: UInt32(slot.position), qChannels: UInt32(selQChannels),
                idxHeads: packedIdxHeads, idxDim: UInt32(effIdxDim),
                topKPools: UInt32(effTopK), listStride: UInt32(listStride), scoreStride: UInt32(maxBlocks)
            )
            if !encodeMZFBatchSlotIndexerSelect(
                enc, qFullRow: qFullRow, idxWRow: idxWRow, ls: slot.state,
                listRow: listRow, countRow: countRow, midPools: midPools,
                effIdxHeads: selHeads, idxP: &idxP
            ) {
                encodeBatchSlotIndexerSelect(
                    enc, qFullRow: qFullRow, idxWRow: idxWRow, pooledKeys: slot.state.pooledKeys,
                    listRow: listRow, countRow: countRow, midPools: midPools,
                    effIdxHeads: selHeads, idxP: &idxP
                )
            }
        }
    }
}
