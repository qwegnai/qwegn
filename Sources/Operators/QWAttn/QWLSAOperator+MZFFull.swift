// QWLSAOperator+MZFFull.swift — Per-session LSA MZF-KV batch state (`B = 2..8`)
// supporting Polar-LM4 MH-LSA, Polar-LM4 SVD, e-means-4096, and Ward-512 beyond 2,564 tokens.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL

public typealias QWLSASessionBatchState = QWLSAOperator.SessionState

extension QWLSAOperator {
    /// Standalone per-session LSA indexer and coarse cluster state for `B = 2..8` batched decode.
    public final class SessionState: @unchecked Sendable {
        public let region: QWMRegion
        public let layers: [LayerState]
        public let maxContext: Int
        public let ringCap: Int
        public let maxBlocks: Int
        public let maxCoarseBlocks: Int
        public let maxSuperblocks: Int
        public let maxBuckets: Int
        public let pooledPolarRmsByteOff: Int
        var mhCoarseWatermarks: [Int]
        var emeansWatermarks: [Int]

        internal init(
            region: QWMRegion,
            layers: [LayerState],
            maxContext: Int,
            ringCap: Int,
            maxBlocks: Int,
            maxCoarseBlocks: Int,
            maxSuperblocks: Int,
            maxBuckets: Int,
            pooledPolarRmsByteOff: Int
        ) {
            self.region = region
            self.layers = layers
            self.maxContext = maxContext
            self.ringCap = ringCap
            self.maxBlocks = maxBlocks
            self.maxCoarseBlocks = maxCoarseBlocks
            self.maxSuperblocks = maxSuperblocks
            self.maxBuckets = maxBuckets
            self.pooledPolarRmsByteOff = pooledPolarRmsByteOff
            self.mhCoarseWatermarks = Array(repeating: 0, count: layers.count)
            self.emeansWatermarks = Array(repeating: 0, count: layers.count)
        }
    }

    /// Allocates an isolated per-session `SessionState` matching this operator's topology.
    public func makeSessionState(maxContext overrideContext: Int? = nil) throws -> SessionState {
        let ctx = min(self.maxContext, max(512, overrideContext ?? self.maxContext))
        let batchRingCap = 64
        let blocks = max(128, (ctx + 3) / 4)
        let coarseBlocks = max(1, blocks / 4)
        let superblocks = isEmeansCoarse
            ? QWCoarsePoolIndex.maxMacros(forMaxContext: ctx)
            : max(1, (ctx + 511) / 512)
        let buckets = superblocks * 64
        let usePolar = !isMultiHeadDirect && mzfMode.usesPolarSidecars
        let polarSlab = QWPolarSlabLayout.alignedSlab(
            rows: blocks, dim: indexDim, rowAlignment: 1, byteAlignment: 64)
        let polarOff = usePolar ? polarSlab.scaleByteOff : 0
        let hasCoarse = isMultiHeadDirect && (!usesPolarMHKeys || blocks > mhOneStageCap)
        let pendRowBytes = pendingRowElems * 2
        let pooledPlaneBytes = isMultiHeadDirect
            ? (blocks * pooledRowBytes)
            : (usePolar ? polarSlab.totalBytes : (blocks * indexDim * 2))

        var cursor = 0
        func align256(_ x: Int) -> Int { (x + 255) & ~255 }
        func reserve(_ bytes: Int) -> Int {
            let off = cursor
            cursor = align256(cursor + max(256, bytes))
            return off
        }
        var swaStubOff: Int? = nil
        var offs: [(kPend: Int, pooled: Int, coarse: Int, cent: Int, mem: Int, size: Int)] =
            Array(repeating: (0, 0, 0, 0, 0, 0), count: layers.count)
        for i in 0..<layers.count {
            if isLayerSlidingWindow[i] {
                let stub = swaStubOff ?? { let s = reserve(256); swaStubOff = s; return s }()
                offs[i] = (stub, stub, stub, stub, stub, stub)
                continue
            }
            let leader = loopReusePlan.sourceForFullAttnLayer[i]
            if leader != i, !isLayerSlidingWindow[leader] {
                offs[i] = offs[leader]
                continue
            }
            offs[i] = (
                kPend: reserve(batchRingCap * pendRowBytes),
                pooled: reserve(pooledPlaneBytes),
                coarse: reserve(hasCoarse ? (coarseBlocks * pooledRowBytes) : 256),
                cent: reserve(isMultiHeadDirect ? 256 : (buckets * indexDim * 2)),
                mem: reserve(isMultiHeadDirect ? 256 : (isEmeansCoarse ? superblocks * 2048 : buckets * 4)),
                size: reserve(isMultiHeadDirect ? 256 : (isEmeansCoarse ? buckets * 4 : buckets))
            )
        }
        let totalBytes = max(4096, cursor)
        guard let buf = hal.device.makeBuffer(length: totalBytes, options: .storageModeShared) else {
            throw QWAllocError.outOfSpace(region: "lsa-batch-session", asked: totalBytes, free: 0)
        }
        buf.label = "lsa-batch-session"
        memset(buf.contents(), 0, totalBytes)
        let reg = QWMRegion(buffer: buf, base: 0, length: totalBytes)
        let polarPoolHalfs = (polarOff + blocks * 2 + 1) / 2
        var built: [LayerState] = []
        built.reserveCapacity(layers.count)
        for i in 0..<layers.count {
            let o = offs[i]
            let swOnly = isLayerSlidingWindow[i]
            built.append(LayerState(
                fullAttentionIndex: i,
                wqIdx: layers[i].wqIdx,
                wkIdx: layers[i].wkIdx,
                kPending: QWTensorValue(
                    region: reg, offset: o.kPend,
                    shape: QWTensorShape([swOnly ? 1 : batchRingCap, swOnly ? 1 : pendingRowElems], .f16)),
                pooledKeys: swOnly
                    ? QWTensorValue(region: reg, offset: o.pooled, shape: QWTensorShape([1, 1], .f16))
                    : (isMultiHeadDirect
                        ? QWTensorValue(region: reg, offset: o.pooled, shape: QWTensorShape([blocks, pooledRowBytes / 2], .f16))
                        : (usePolar
                            ? QWTensorValue(region: reg, offset: o.pooled, shape: QWTensorShape([polarPoolHalfs], .f16))
                            : QWTensorValue(region: reg, offset: o.pooled, shape: QWTensorShape([blocks, indexDim], .f16)))),
                pooledCoarseKeys: (!swOnly && hasCoarse)
                    ? QWTensorValue(region: reg, offset: o.coarse, shape: QWTensorShape([coarseBlocks, pooledRowBytes / 2], .f16))
                    : QWTensorValue(region: reg, offset: o.coarse, shape: QWTensorShape([1, 1], .f16)),
                centroids: QWTensorValue(
                    region: reg, offset: o.cent,
                    shape: QWTensorShape([isMultiHeadDirect || swOnly ? 1 : buckets, isMultiHeadDirect || swOnly ? 1 : indexDim], .f16)),
                bucketMembers: QWTensorValue(
                    region: reg, offset: o.mem,
                    shape: QWTensorShape([isMultiHeadDirect || swOnly ? 1 : (isEmeansCoarse ? superblocks * 512 : buckets)], .i32)),
                bucketSizes: QWTensorValue(
                    region: reg, offset: o.size,
                    shape: QWTensorShape([isMultiHeadDirect || swOnly ? 1 : (isEmeansCoarse ? buckets : max(1, buckets / 4))], .i32))
            ))
        }
        return SessionState(
            region: reg, layers: built, maxContext: ctx, ringCap: batchRingCap,
            maxBlocks: blocks, maxCoarseBlocks: coarseBlocks,
            maxSuperblocks: superblocks, maxBuckets: buckets,
            pooledPolarRmsByteOff: polarOff
        )
    }

    /// Captures full LSA indexer state from `sessionState` in the exact `forceFull` snapshot layout.
    public func captureIndexerState(from sessionState: SessionState, position: Int) -> Data {
        let unitTok = clusterUnitTokens
        precondition(position >= 0 && position / 4 <= sessionState.maxBlocks
            && (isMultiHeadDirect || (position / unitTok) <= sessionState.maxSuperblocks))
        let poolBlkBytes = isMultiHeadDirect ? pooledRowBytes : (usesPolarPooledKeys ? (indexDim / 2 + 2) : (indexDim * 2))
        let pendRowBytes = isMultiHeadDirect ? (pendingRowElems * 2) : (indexDim * 2)
        let centPerUnit = 64 * indexDim * 2
        let memPerUnit = clusterMemBytesPerUnit
        let sizePerUnit = clusterSizeBytesPerUnit
        let openStart = (position / 4) * 4
        let fullPools = position / 4
        let serializesCoarse = isMultiHeadDirect && !usesPolarMHKeys
        let coarsePooledBytes = serializesCoarse ? ((position / 16) * poolBlkBytes) : 0
        let numUnits = isMultiHeadDirect ? 0 : (position / unitTok)
        let base = sessionState.region.pointer
        let leaders = activeSnapshotLeaderIndices
        var out = Data(capacity: fullIndexerStateBytes(position: position))
        withExtendedLifetime(sessionState.region.buffer) {
            for idx in leaders {
                let ls = sessionState.layers[idx]
                if fullPools > 0 {
                    if usesPolarPooledKeys {
                        let p0Row = indexDim / 2
                        out.append(base.advanced(by: ls.pooledKeys.offset).assumingMemoryBound(to: UInt8.self),
                                   count: fullPools * p0Row)
                        out.append(base.advanced(by: ls.pooledKeys.offset + sessionState.pooledPolarRmsByteOff)
                            .assumingMemoryBound(to: UInt8.self), count: fullPools * 2)
                    } else {
                        out.append(base.advanced(by: ls.pooledKeys.offset).assumingMemoryBound(to: UInt8.self),
                                   count: fullPools * poolBlkBytes)
                    }
                }
                if coarsePooledBytes > 0 {
                    out.append(base.advanced(by: ls.pooledCoarseKeys.offset).assumingMemoryBound(to: UInt8.self),
                               count: coarsePooledBytes)
                }
                for p in openStart..<position {
                    let row = p & (sessionState.ringCap - 1)
                    out.append(base.advanced(by: ls.kPending.offset + row * pendRowBytes).assumingMemoryBound(to: UInt8.self),
                               count: pendRowBytes)
                }
                if numUnits > 0 {
                    out.append(base.advanced(by: ls.centroids.offset).assumingMemoryBound(to: UInt8.self),
                               count: numUnits * centPerUnit)
                    out.append(base.advanced(by: ls.bucketMembers.offset).assumingMemoryBound(to: UInt8.self),
                               count: numUnits * memPerUnit)
                    out.append(base.advanced(by: ls.bucketSizes.offset).assumingMemoryBound(to: UInt8.self),
                               count: numUnits * sizePerUnit)
                }
            }
        }
        return out
    }

    /// Restores full (or pinned-base delta) LSA snapshot data into `sessionState`.
    public func restoreIndexerState(_ data: Data, into sessionState: SessionState, position: Int) -> Bool {
        let unitTok = clusterUnitTokens
        guard position >= 0, position / 4 <= sessionState.maxBlocks,
              isMultiHeadDirect || (position / unitTok) <= sessionState.maxSuperblocks else { return false }
        if position == 0 {
            for i in sessionState.mhCoarseWatermarks.indices { sessionState.mhCoarseWatermarks[i] = 0 }
            for i in sessionState.emeansWatermarks.indices { sessionState.emeansWatermarks[i] = 0 }
            return true
        }
        let fullData: Data
        let isKnownDelta = data.count >= 16 && data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            let m = raw.loadUnaligned(fromByteOffset: 0, as: UInt64.self)
            return m == Self.deltaMagic || m == Self.polarDeltaMagic || m == Self.mhPolarDeltaMagic
        }
        if isKnownDelta {
            guard restoreIndexerState(data, position: position) else { return false }
            fullData = captureIndexerState(position: position, forceFull: true)
            stateOwner = nil
        } else {
            guard data.count == fullIndexerStateBytes(position: position) else { return false }
            fullData = data
        }
        let poolBlkBytes = isMultiHeadDirect ? pooledRowBytes : (usesPolarPooledKeys ? (indexDim / 2 + 2) : (indexDim * 2))
        let pendRowBytes = isMultiHeadDirect ? (pendingRowElems * 2) : (indexDim * 2)
        let centPerUnit = 64 * indexDim * 2
        let memPerUnit = clusterMemBytesPerUnit
        let sizePerUnit = clusterSizeBytesPerUnit
        let openStart = (position / 4) * 4
        let fullPools = position / 4
        let serializesCoarse = isMultiHeadDirect && !usesPolarMHKeys
        let coarsePooledBytes = serializesCoarse ? ((position / 16) * poolBlkBytes) : 0
        let numUnits = isMultiHeadDirect ? 0 : (position / unitTok)
        let base = sessionState.region.pointer
        let leaders = activeSnapshotLeaderIndices
        withExtendedLifetime(sessionState.region.buffer) {
            fullData.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                guard let rawBase = raw.baseAddress else { return }
                var src = 0
                for idx in leaders {
                    let ls = sessionState.layers[idx]
                    if fullPools > 0 {
                        if usesPolarPooledKeys {
                            let p0Row = indexDim / 2
                            base.advanced(by: ls.pooledKeys.offset)
                                .copyMemory(from: rawBase.advanced(by: src), byteCount: fullPools * p0Row)
                            base.advanced(by: ls.pooledKeys.offset + sessionState.pooledPolarRmsByteOff)
                                .copyMemory(from: rawBase.advanced(by: src + fullPools * p0Row), byteCount: fullPools * 2)
                        } else {
                            base.advanced(by: ls.pooledKeys.offset)
                                .copyMemory(from: rawBase.advanced(by: src), byteCount: fullPools * poolBlkBytes)
                        }
                        src += fullPools * poolBlkBytes
                    }
                    if coarsePooledBytes > 0 {
                        base.advanced(by: ls.pooledCoarseKeys.offset)
                            .copyMemory(from: rawBase.advanced(by: src), byteCount: coarsePooledBytes)
                        src += coarsePooledBytes
                    }
                    for p in openStart..<position {
                        let row = p & (sessionState.ringCap - 1)
                        base.advanced(by: ls.kPending.offset + row * pendRowBytes)
                            .copyMemory(from: rawBase.advanced(by: src), byteCount: pendRowBytes)
                        src += pendRowBytes
                    }
                    if numUnits > 0 {
                        base.advanced(by: ls.centroids.offset)
                            .copyMemory(from: rawBase.advanced(by: src), byteCount: numUnits * centPerUnit)
                        src += numUnits * centPerUnit
                        base.advanced(by: ls.bucketMembers.offset)
                            .copyMemory(from: rawBase.advanced(by: src), byteCount: numUnits * memPerUnit)
                        src += numUnits * memPerUnit
                        base.advanced(by: ls.bucketSizes.offset)
                            .copyMemory(from: rawBase.advanced(by: src), byteCount: numUnits * sizePerUnit)
                        src += numUnits * sizePerUnit
                    }
                }
            }
        }
        let macros = isEmeansCoarse ? (position / unitTok) : 0
        for i in sessionState.emeansWatermarks.indices { sessionState.emeansWatermarks[i] = macros }
        for i in sessionState.mhCoarseWatermarks.indices { sessionState.mhCoarseWatermarks[i] = 0 }
        return true
    }

    /// Truncates per-session batch LSA coarse/e-means watermarks back to `validPosition` on speculative rollback.
    public func truncatePosition(_ validPosition: Int, in state: SessionState) {
        let clamped = max(0, validPosition)
        let validCoarse = clamped / 16
        let validMacros = isEmeansCoarse ? (clamped / QWCoarsePoolIndex.macroChunkTokens(poolShift: 2)) : 0
        for i in 0..<state.mhCoarseWatermarks.count where state.mhCoarseWatermarks[i] > validCoarse {
            state.mhCoarseWatermarks[i] = validCoarse
        }
        for i in 0..<state.emeansWatermarks.count where state.emeansWatermarks[i] > validMacros {
            state.emeansWatermarks[i] = validMacros
        }
    }

    /// Indexes `rows` token(s) starting at `pos0` into `sessionState` and, when `isSparse`, selects blocks into row `slotIndex`.
    public func encodeBatchSlotIndexAndSelect(
        _ enc: any MTLComputeCommandEncoder,
        qgate: QWTensorValue,
        kIn: QWTensorValue,
        sessionState: SessionState,
        fullAttnLayer: Int,
        pos0: Int,
        slotIndex: Int,
        isSparse: Bool,
        sink: QWTensorValue? = nil,
        rows: Int = 1
    ) -> (list: QWTensorValue, count: QWTensorValue) {
        let targetList = blockList(forFullAttnLayer: fullAttnLayer)
        let targetCount = blockCount(forFullAttnLayer: fullAttnLayer)
        let slotList = targetList.slice(byteOffset: slotIndex * listStride * 4, count: listStride, dtype: .i32)
        let slotCount = targetCount.slice(byteOffset: slotIndex * 4, count: 1, dtype: .i32)
        guard fullAttnLayer >= 0, fullAttnLayer < sessionState.layers.count,
              !isLayerSlidingWindow[fullAttnLayer],
              !isSelectionFollower(fullAttnLayer: fullAttnLayer) else {
            return (slotList, slotCount)
        }
        let activeRows = max(1, rows)
        enc.useResource(region.buffer, usage: [.read, .write])
        enc.useResource(sessionState.region.buffer, usage: [.read, .write])
        let ls = sessionState.layers[fullAttnLayer]
        encodeBatchSlotPrepAndPool(
            enc, qgate: qgate, kIn: kIn, ls: ls, sessionState: sessionState,
            fullAttnLayer: fullAttnLayer, pos0: pos0, rows: activeRows,
            qMode: isSparse ? (activeRows > 1 ? .anchor0 : .allRows) : .none)
        if isSparse {
            enc.memoryBarrier(scope: .buffers)
            encodeBatchSlotSelect(
                enc, ls: ls, sessionState: sessionState, fullAttnLayer: fullAttnLayer,
                pos0: pos0, slotList: slotList, slotCount: slotCount, sink: sink)
            enc.memoryBarrier(scope: .buffers)
        }
        return (slotList, slotCount)
    }

    private func encodeBatchSlotPrepAndPool(
        _ enc: any MTLComputeCommandEncoder,
        qgate: QWTensorValue,
        kIn: QWTensorValue,
        ls: LayerState,
        sessionState: SessionState,
        fullAttnLayer: Int,
        pos0: Int,
        rows: Int,
        qMode: IndexPrepQMode
    ) {
        var tU = UInt32(rows)
        var pos0U = UInt32(pos0)
        var qHeadsU = UInt32(geometry.qHeads)
        var kvHeadsU = UInt32(geometry.kvHeads)
        var headDimU = UInt32(geometry.headDim)
        var qProjOutU = UInt32(geometry.qProjOut)
        var qStrideU = UInt32(geometry.hasPackedAttnOutputGate ? 2 : 1)
        var sliceStartU = UInt32(sliceStart)
        var sliceDimU = UInt32(sliceDim)
        var mhSliceDimU = UInt32(sliceDim) | (usesPolarMHKeys ? 0x8000_0000 : 0)
        var idxDimPrepU = UInt32(indexDim) | (usesPolarPooledKeys ? 0x8000_0000 : 0)
        var ringMaskU = UInt32(sessionState.ringCap - 1)
        var qModeU = qMode.rawValue
        let curCoarse = max(0, pos0) / 16
        if usesPolarMHKeys && curCoarse < sessionState.mhCoarseWatermarks[fullAttnLayer] {
            sessionState.mhCoarseWatermarks[fullAttnLayer] = curCoarse
        }
        if isMultiHeadDirect {
            var kClipF = kL2Clip
            enc.setComputePipelineState(psoIndexPrepMH)
            qgate.bind(enc, index: 0); kIn.bind(enc, index: 1)
            qIdxScratch.bind(enc, index: 2); ls.kPending.bind(enc, index: 3)
            enc.setBytes(&tU, length: 4, index: 4); enc.setBytes(&pos0U, length: 4, index: 5)
            enc.setBytes(&qHeadsU, length: 4, index: 6); enc.setBytes(&kvHeadsU, length: 4, index: 7)
            enc.setBytes(&headDimU, length: 4, index: 8); enc.setBytes(&qProjOutU, length: 4, index: 9)
            enc.setBytes(&qStrideU, length: 4, index: 10); enc.setBytes(&sliceStartU, length: 4, index: 11)
            enc.setBytes(&mhSliceDimU, length: 4, index: 12); enc.setBytes(&ringMaskU, length: 4, index: 13)
            enc.setBytes(&qModeU, length: 4, index: 14); enc.setBytes(&kClipF, length: 4, index: 15)
        } else {
            enc.setComputePipelineState(psoIndexPrep)
            qgate.bind(enc, index: 0); kIn.bind(enc, index: 1)
            ls.wqIdx.bind(enc, index: 2); ls.wkIdx.bind(enc, index: 3)
            qIdxScratch.bind(enc, index: 4); ls.kPending.bind(enc, index: 5)
            enc.setBytes(&tU, length: 4, index: 6); enc.setBytes(&pos0U, length: 4, index: 7)
            enc.setBytes(&qHeadsU, length: 4, index: 8); enc.setBytes(&kvHeadsU, length: 4, index: 9)
            enc.setBytes(&headDimU, length: 4, index: 10); enc.setBytes(&qProjOutU, length: 4, index: 11)
            enc.setBytes(&qStrideU, length: 4, index: 12); enc.setBytes(&sliceStartU, length: 4, index: 13)
            enc.setBytes(&sliceDimU, length: 4, index: 14); enc.setBytes(&idxDimPrepU, length: 4, index: 15)
            enc.setBytes(&ringMaskU, length: 4, index: 16); enc.setBytes(&qModeU, length: 4, index: 17)
        }
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        let lineOffU = UInt32(sessionState.pooledPolarRmsByteOff >> 6)
        var idxDimPoolU = UInt32(indexDim & 0x1FF) | (lineOffU << 9)
        var pooledMetaU = UInt32(pooledMetaBytes)
        var pooledRowU = UInt32(pooledRowBytes)
        let startBlock = pos0 / 4
        let endBlock = min(sessionState.maxBlocks, (pos0 + rows) / 4)
        if endBlock > startBlock {
            enc.memoryBarrier(scope: .buffers)
            var startBlkU = UInt32(startBlock)
            var numBlkU = UInt32(endBlock - startBlock)
            if isMultiHeadDirect {
                enc.setComputePipelineState(psoPoolKeysMH)
                ls.kPending.bind(enc, index: 0); ls.pooledKeys.bind(enc, index: 1)
                enc.setBytes(&startBlkU, length: 4, index: 2); enc.setBytes(&numBlkU, length: 4, index: 3)
                enc.setBytes(&kvHeadsU, length: 4, index: 4); enc.setBytes(&mhSliceDimU, length: 4, index: 5)
                enc.setBytes(&pooledMetaU, length: 4, index: 6); enc.setBytes(&pooledRowU, length: 4, index: 7)
                enc.setBytes(&ringMaskU, length: 4, index: 8)
            } else {
                enc.setComputePipelineState(psoPoolKeys)
                ls.kPending.bind(enc, index: 0); ls.pooledKeys.bind(enc, index: 1)
                enc.setBytes(&startBlkU, length: 4, index: 2); enc.setBytes(&numBlkU, length: 4, index: 3)
                enc.setBytes(&idxDimPoolU, length: 4, index: 4); enc.setBytes(&ringMaskU, length: 4, index: 5)
            }
            enc.dispatchThreadgroups(MTLSize(width: endBlock - startBlock, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        if isMultiHeadDirect {
            if !usesPolarMHKeys {
                let startC = pos0 / 16
                let endC = min(sessionState.maxCoarseBlocks, (pos0 + rows) / 16)
                if endC > startC {
                    enc.memoryBarrier(scope: .buffers)
                    var startCU = UInt32(startC), numCU = UInt32(endC - startC)
                    enc.setComputePipelineState(psoPoolCoarseMH)
                    ls.pooledKeys.bind(enc, index: 0); ls.pooledCoarseKeys.bind(enc, index: 1)
                    enc.setBytes(&startCU, length: 4, index: 2); enc.setBytes(&numCU, length: 4, index: 3)
                    enc.setBytes(&kvHeadsU, length: 4, index: 4); enc.setBytes(&mhSliceDimU, length: 4, index: 5)
                    enc.setBytes(&pooledMetaU, length: 4, index: 6); enc.setBytes(&pooledRowU, length: 4, index: 7)
                    enc.dispatchThreadgroups(MTLSize(width: endC - startC, height: 1, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
            }
            return
        }
        if isEmeansCoarse, let coarsePipeline {
            let saved = coarsePipeline.watermarks[fullAttnLayer]
            coarsePipeline.watermarks[fullAttnLayer] = sessionState.emeansWatermarks[fullAttnLayer]
            let csr = QWCoarsePoolIndex.LayerCSR(
                centroids: ls.centroids, memberPools: ls.bucketMembers,
                clusterSpans: ls.bucketSizes, maxMacros: sessionState.maxSuperblocks)
            coarsePipeline.updateClusters(
                enc, pooledKeys: ls.pooledKeys, csr: csr,
                layerIndex: fullAttnLayer, pos0: pos0, rows: rows, indexDim: indexDim,
                polarRmsByteOff: sessionState.pooledPolarRmsByteOff)
            sessionState.emeansWatermarks[fullAttnLayer] = coarsePipeline.watermarks[fullAttnLayer]
            coarsePipeline.watermarks[fullAttnLayer] = saved
            return
        }
        let startSB = pos0 / 512
        let endSB = min(sessionState.maxSuperblocks, (pos0 + rows) / 512)
        if endSB > startSB {
            enc.memoryBarrier(scope: .buffers)
            var startSBU = UInt32(startSB), numSBU = UInt32(endSB - startSB)
            enc.setComputePipelineState(psoWardCluster)
            ls.pooledKeys.bind(enc, index: 0); ls.centroids.bind(enc, index: 1)
            ls.bucketMembers.bind(enc, index: 2); ls.bucketSizes.bind(enc, index: 3)
            enc.setBytes(&startSBU, length: 4, index: 4); enc.setBytes(&numSBU, length: 4, index: 5)
            enc.setBytes(&idxDimPoolU, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: endSB - startSB, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
    }

    private func encodeBatchSlotSelect(
        _ enc: any MTLComputeCommandEncoder,
        ls: LayerState,
        sessionState: SessionState,
        fullAttnLayer: Int,
        pos0: Int,
        slotList: QWTensorValue,
        slotCount: QWTensorValue,
        sink: QWTensorValue?
    ) {
        let winBlk = QWLSAConfig.windowTokens / QWLSAConfig.poolSize
        let effBudgetBlocks = effectiveBudgetBlocks(forSequenceLength: pos0 + 1)
        if isMultiHeadDirect {
            encodeBatchSlotMHSelect(
                enc, ls: ls, sessionState: sessionState, fullAttnLayer: fullAttnLayer,
                pos0: pos0, slotList: slotList, slotCount: slotCount, sink: sink,
                effBudgetBlocks: effBudgetBlocks)
            return
        }
        let qIdxRow = QWTensorValue(region: qIdxScratch.region, offset: qIdxScratch.offset,
                                    shape: QWTensorShape([1, indexDim], .f16))
        if isEmeansCoarse, let coarsePipeline {
            let bg = QWCoarsePoolIndex.batchGeometry(
                pos0: pos0, units: 1, rowStep: 1, maxRow: 1,
                budgetBlocks: effBudgetBlocks, windowBlocks: winBlk,
                hasSink: true, writeCount: true, probeClusters: Self.emeansProbeClusters)
            let shouldPrune = (bg.selectionMode == .approximateCoarse) && useParallelSelect
            var ePrm = QWCoarsePoolIndex.SelectParams(
                T: 1, pos0: pos0, indexDim: indexDim,
                budgetBlocks: effBudgetBlocks, windowBlocks: winBlk,
                hasSink: true, writeCount: true, listStride: listStride,
                rowStep: 1, maxRow: 1, clusterStride: sessionState.maxBuckets,
                probeClusters: shouldPrune ? Self.emeansProbeClusters : 0,
                candCap: Self.selectCandidateCap,
                polarRmsByteOff: sessionState.pooledPolarRmsByteOff)
            if bg.isDense {
                coarsePipeline.encodeDenseFinalize(
                    enc, blockList: slotList, blockCount: slotCount, params: &ePrm, batchUnits: 1)
                return
            }
            let csr = QWCoarsePoolIndex.LayerCSR(
                centroids: ls.centroids, memberPools: ls.bucketMembers,
                clusterSpans: ls.bucketSizes, maxMacros: sessionState.maxSuperblocks)
            coarsePipeline.encodeSelection(
                enc, query: qIdxRow, pooledKeys: ls.pooledKeys, csr: csr,
                blockList: slotList, blockCount: slotCount, params: &ePrm,
                batchUnits: 1, numClusters: bg.numClusters,
                middleEnd: bg.middleEnd, shouldPrune: shouldPrune)
            return
        }
        let selLineOffU = UInt32(sessionState.pooledPolarRmsByteOff >> 6)
        var subUnitsU: UInt32 = 1
        var subPos0U = UInt32(pos0)
        var idxDimU = UInt32(indexDim & 0x1FF) | (selLineOffU << 9)
        var budgetBlkU = UInt32(effBudgetBlocks)
        var windowBlkU = UInt32(winBlk)
        var strideU = UInt32(listStride)
        var scratchStrideU = UInt32(maxBlocks)
        var rowStepU: UInt32 = 1
        var maxRowU: UInt32 = 1
        enc.setComputePipelineState(psoSelectBlocks)
        qIdxRow.bind(enc, index: 0); ls.pooledKeys.bind(enc, index: 1)
        ls.centroids.bind(enc, index: 2); ls.bucketMembers.bind(enc, index: 3)
        ls.bucketSizes.bind(enc, index: 4); scoreScratch.bind(enc, index: 5)
        slotList.bind(enc, index: 6); slotCount.bind(enc, index: 7)
        enc.setBytes(&subUnitsU, length: 4, index: 8); enc.setBytes(&subPos0U, length: 4, index: 9)
        enc.setBytes(&idxDimU, length: 4, index: 10); enc.setBytes(&budgetBlkU, length: 4, index: 11)
        enc.setBytes(&windowBlkU, length: 4, index: 12); enc.setBytes(&strideU, length: 4, index: 13)
        enc.setBytes(&scratchStrideU, length: 4, index: 14); enc.setBytes(&rowStepU, length: 4, index: 15)
        enc.setBytes(&maxRowU, length: 4, index: 16)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private func encodeBatchSlotMHSelect(
        _ enc: any MTLComputeCommandEncoder,
        ls: LayerState,
        sessionState: SessionState,
        fullAttnLayer: Int,
        pos0: Int,
        slotList: QWTensorValue,
        slotCount: QWTensorValue,
        sink: QWTensorValue?,
        effBudgetBlocks: Int
    ) {
        let winBlk = QWLSAConfig.windowTokens / QWLSAConfig.poolSize
        let totalBlocks = (pos0 + 1) >> 2
        let middleEnd = max(0, totalBlocks - winBlk)
        let numMiddle = max(0, middleEnd - 1)
        let totalCoarse = totalBlocks >> 2
        let numCoarseMid = (middleEnd + 3) >> 2
        let effCoarseCap = min(mhCoarseCap, max(2048, effBudgetBlocks * 2))
        let effFineCandCap = effCoarseCap * 4
        let hasCoarse = !usesPolarMHKeys || sessionState.maxBlocks > mhOneStageCap
        let useTwoStage = hasCoarse
            && ((totalBlocks > mhHeadScoreCols)
                || (numMiddle > mhOneStageCap && numCoarseMid > effCoarseCap))
        let mhQIdx = QWTensorValue(region: qIdxScratch.region, offset: qIdxScratch.offset,
                                   shape: QWTensorShape([1, qIndexStride], .f16))
        let sinkSub = sink ?? mhDummySink
        let packedSliceDim = UInt32(sliceDim) | (usesPolarMHKeys ? 0x8000_0000 : 0)
        var mhPrm = MHSelectParams(
            T: 1, pos0: UInt32(pos0), sliceDim: packedSliceDim,
            kvHeads: UInt32(geometry.kvHeads), qHeads: UInt32(geometry.qHeads),
            qIndexStride: UInt32(qIndexStride),
            pooledMetaBytes: UInt32(pooledMetaBytes), pooledRowBytes: UInt32(pooledRowBytes),
            budgetBlocks: UInt32(effBudgetBlocks), windowBlocks: UInt32(winBlk),
            listStride: UInt32(listStride), scoreStride: UInt32(mhHeadScoreCols),
            headScoreStride: UInt32(mhHeadScoreCols), rowStep: 1, maxRow: 1,
            candCap: UInt32(Self.selectCandidateCap),
            bqTile: 1, scoreTilesX: UInt32(mhScoreTilesX),
            coarseCap: UInt32(useTwoStage ? effCoarseCap : 0),
            hasSink: sink != nil ? 1 : 0, sinkRowStride: UInt32(geometry.qHeads),
            stageMode: useTwoStage ? 1 : 0)
        let plen = MemoryLayout<MHSelectParams>.stride
        let tpg = MTLSize(width: 256, height: 1, depth: 1)

        if numMiddle > effBudgetBlocks {
            if useTwoStage {
                if usesPolarMHKeys {
                    let clampedTarget = min(sessionState.maxCoarseBlocks, max(0, totalCoarse))
                    let prev = sessionState.mhCoarseWatermarks[fullAttnLayer]
                    if clampedTarget > prev {
                        var startCU = UInt32(prev), numCU = UInt32(clampedTarget - prev)
                        var kvHU = UInt32(geometry.kvHeads), sdU = packedSliceDim
                        var pmU = UInt32(pooledMetaBytes), prU = UInt32(pooledRowBytes)
                        enc.setComputePipelineState(psoPoolCoarseMH)
                        ls.pooledKeys.bind(enc, index: 0); ls.pooledCoarseKeys.bind(enc, index: 1)
                        enc.setBytes(&startCU, length: 4, index: 2); enc.setBytes(&numCU, length: 4, index: 3)
                        enc.setBytes(&kvHU, length: 4, index: 4); enc.setBytes(&sdU, length: 4, index: 5)
                        enc.setBytes(&pmU, length: 4, index: 6); enc.setBytes(&prU, length: 4, index: 7)
                        enc.dispatchThreadgroups(MTLSize(width: clampedTarget - prev, height: 1, depth: 1),
                                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                        enc.memoryBarrier(scope: .buffers)
                        sessionState.mhCoarseWatermarks[fullAttnLayer] = clampedTarget
                    }
                }
                encodeMHScoreAndCollect(
                    enc, qIdxSub: mhQIdx, keyPool: ls.pooledCoarseKeys, sinkSub: sinkSub,
                    batchUnits: 1, bxScore: (totalCoarse + 255) / 256,
                    bxMid: (numCoarseMid + 255) / 256, byScore: 1, mhPrm: &mhPrm)
                enc.setComputePipelineState(psoMHCoarseExpand)
                scoreScratch.bind(enc, index: 0); mhFineCandIdx.bind(enc, index: 1)
                mhFineCandCount.bind(enc, index: 2); selHist.bind(enc, index: 3)
                selCount.bind(enc, index: 4); selCandM.bind(enc, index: 5); selCandU.bind(enc, index: 6)
                enc.setBytes(&mhPrm, length: plen, index: 7)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: tpg)
                enc.memoryBarrier(scope: .buffers)

                mhPrm.stageMode = 2
                let maxFineItems = effFineCandCap + 1 + winBlk
                encodeMHScoreAndCollect(
                    enc, qIdxSub: mhQIdx, keyPool: ls.pooledKeys, sinkSub: sinkSub,
                    batchUnits: 1, bxScore: (maxFineItems + 255) / 256,
                    bxMid: (effFineCandCap + 255) / 256, byScore: 1, mhPrm: &mhPrm)
            } else {
                encodeMHScoreAndCollect(
                    enc, qIdxSub: mhQIdx, keyPool: ls.pooledKeys, sinkSub: sinkSub,
                    batchUnits: 1, bxScore: (totalBlocks + 255) / 256,
                    bxMid: (numMiddle + 255) / 256, byScore: 1, mhPrm: &mhPrm)
            }
        }
        enc.setComputePipelineState(psoMHFinalize)
        scoreScratch.bind(enc, index: 0); mhFineCandIdx.bind(enc, index: 1)
        mhFineCandCount.bind(enc, index: 2); slotList.bind(enc, index: 3)
        slotCount.bind(enc, index: 4); selHist.bind(enc, index: 5)
        selCount.bind(enc, index: 6); selCandM.bind(enc, index: 7); selCandU.bind(enc, index: 8)
        enc.setBytes(&mhPrm, length: plen, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: tpg)
    }
}
