// QWMBSAAttnOperator.swift — Maxwell Block-Sparse GQA (MBSA) GPU operator.
// Manages per-layer indexer K caches, block-max remote top-k selection, and sparse paged GQA.

import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWGEMM
import QWKV
import QWRope

public final class QWMBSAAttnOperator: @unchecked Sendable {
    public struct LayerWeights: Sendable {
        public let qkvIdxProj: QWWeightView?
        public let wqIdx: QWTensorValue
        public let wkIdx: QWTensorValue

        public init(qkvIdxProj: QWWeightView? = nil, wqIdx: QWTensorValue, wkIdx: QWTensorValue) {
            self.qkvIdxProj = qkvIdxProj
            self.wqIdx = wqIdx
            self.wkIdx = wkIdx
        }
    }

    public let geometry: QWModelGeometry
    public let config: QWModelDescriptor.BlockSparseGQAConfig
    public let kvMode: QWKVMode
    public let mzfMode: QWMZFMode
    public let polarRmsByteOff: Int
    public let maxContext: Int
    public let maxRows: Int
    public let layerCount: Int
    public let kvHeads: Int
    public let qHeads: Int
    public let headDim: Int
    public let idxHeads: Int
    public let idxDim: Int
    public let listStride: Int
    public let tileListStride: Int
    public let maxTiles: Int
    public let gpuCores: Int
    public let supportsNAXPrefill: Bool
    public let supportsMMAPrefill: Bool
    public let supportsSplitKDecode: Bool
    public let layerKCacheElems: Int
    public let layerKCacheStrideBytes: Int

    public let region: QWMRegion
    public let idxQKVScratch: QWTensorValue
    public let idxQScratch: QWTensorValue
    public let idxKCaches: [QWTensorValue]
    public let blockListScratch: QWTensorValue
    public let blockCountScratch: QWTensorValue
    internal struct SelectFastParams {
        var pos0: UInt32
        var rows: UInt32
        var kvHeads: UInt32
        var idxHeads: UInt32
        var blockSize: UInt32
        var prefixBlks: UInt32
        var localBlks: UInt32
        var remoteBlks: UInt32
        var listStride: UInt32
        var numParts: UInt32
        var polarRmsByteOff: UInt32
        var pad: UInt32
    }

    internal static let maxSelectFastRows = 8
    internal static let maxSelectFastParts = 8

    public let tileBlockListScratch: QWTensorValue
    public let tileBlockMaskScratch: QWTensorValue
    public let tileBlockCountScratch: QWTensorValue
    internal let selectPartScoresScratch: QWTensorValue
    internal let selectPartIdsScratch: QWTensorValue
    public weak var stateOwner: AnyObject?

    internal let psoIndexPrep: any MTLComputePipelineState
    internal let psoIndexPrepPolar: (any MTLComputePipelineState)?
    internal let psoSelectBlocks: any MTLComputePipelineState
    internal let psoSelectPartNAX: (any MTLComputePipelineState)?
    internal let psoSelectPartMMA: (any MTLComputePipelineState)?
    internal let psoSelectMerge: (any MTLComputePipelineState)?
    internal let psoSelectBlocksTiled32: (any MTLComputePipelineState)?
    internal let psoSparseAttn: any MTLComputePipelineState
    internal let psoPrefillNAX: (any MTLComputePipelineState)?
    internal let psoPrefillMMA: (any MTLComputePipelineState)?
    internal let psoDecodeSparse: any MTLComputePipelineState
    internal let psoCombineBatched: any MTLComputePipelineState

    public static func mzfCapabilities(
        idxDim: Int,
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool = false,
        m1m4UMAPromote: Bool = false
    ) -> QWMZFCapabilities {
        QWMZFPolicy.mbsaCapabilities(
            idxDim: idxDim,
            isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA,
            m1m4UMAPromote: m1m4UMAPromote
        )
    }

    public static func effectiveMZFMode(
        geometry: QWModelGeometry,
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool = false,
        explicit: QWMZFMode = .auto
    ) -> QWMZFMode {
        guard geometry.blockSparseGQAConfig != nil else { return .off }
        let caps = mzfCapabilities(
            idxDim: geometry.mbsaIndexerHeadDim,
            isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA
        )
        return QWMZFMode.resolved(requested: explicit, capabilities: caps)
    }

    public static func perTokenSidecarBytes(
        geometry: QWModelGeometry,
        attnLayerCount: Int,
        isMetal4TensorCapable: Bool,
        supportsSimdgroupMMA: Bool = false,
        explicitMZFMode: QWMZFMode = .auto
    ) -> Int {
        guard geometry.blockSparseGQAConfig != nil, attnLayerCount > 0 else { return 0 }
        let eff = effectiveMZFMode(
            geometry: geometry, isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA, explicit: explicitMZFMode
        )
        return attnLayerCount * (eff.usesPolarSidecars ? 66 : (geometry.mbsaIndexerHeadDim * 2))
    }

    public static func makeIfEnabled(
        hal: QWHal,
        geometry: QWModelGeometry,
        attnLayers: [Int],
        kvMode: QWKVMode,
        maxContext: Int,
        maxPrefillChunk: Int,
        mzfMode: QWMZFMode = .auto
    ) throws -> QWMBSAAttnOperator? {
        guard let bsa = geometry.blockSparseGQAConfig, !attnLayers.isEmpty else { return nil }
        return try QWMBSAAttnOperator(
            hal: hal, geometry: geometry, config: bsa, kvMode: kvMode,
            layerCount: attnLayers.count, maxContext: maxContext,
            maxPrefillChunk: maxPrefillChunk, mzfMode: mzfMode)
    }

    public static func tileListStride(config: QWModelDescriptor.BlockSparseGQAConfig) -> Int {
        let block = max(1, config.blockSize)
        let raw = config.prefixBlocks + config.localBlocks + (32 + block - 1) / block + 32 * config.remoteBlocks
        return max(max(1, config.maxSelectedBlocks), ((raw + 31) / 32) * 32)
    }

    public static func targetSplits(
        rows: Int,
        kvHeads: Int,
        maxKeys: Int,
        gpuCores: Int = 40
    ) -> Int {
        QWAttnSplitPolicy.mbsaTargetSplits(
            rows: rows, kvHeads: kvHeads, maxKeys: maxKeys, gpuCores: gpuCores
        )
    }

    public init(
        hal: QWHal,
        geometry: QWModelGeometry,
        config: QWModelDescriptor.BlockSparseGQAConfig,
        kvMode: QWKVMode,
        layerCount: Int,
        maxContext: Int,
        maxPrefillChunk: Int,
        mzfMode requestedMZF: QWMZFMode = .off
    ) throws {
        self.geometry = geometry
        self.config = config
        self.kvMode = kvMode
        self.layerCount = layerCount
        self.maxContext = max(1, maxContext)
        self.maxRows = max(8, maxPrefillChunk)
        self.kvHeads = geometry.kvHeads
        self.qHeads = geometry.qHeads
        self.headDim = geometry.headDim
        self.idxHeads = geometry.mbsaIndexerHeads
        self.idxDim = geometry.mbsaIndexerHeadDim
        let resolvedMZF = QWMZFMode.resolved(
            requested: requestedMZF,
            capabilities: Self.mzfCapabilities(
                idxDim: self.idxDim,
                isMetal4TensorCapable: hal.caps.isMetal4TensorCapable,
                supportsSimdgroupMMA: hal.caps.supportsSimdgroupMMA
            )
        )
        self.mzfMode = resolvedMZF
        self.listStride = max(1, config.maxSelectedBlocks)
        self.tileListStride = Self.tileListStride(config: config)
        self.maxTiles = (self.maxRows + 31) / 32
        self.gpuCores = hal.caps.gpuCores
        let tiledPrefillGeometryOK = geometry.supportsNAXPagedAttnPrefill
            && config.blockSize >= 32
            && self.headDim <= 128
            && self.idxDim <= 128
            && self.idxHeads <= self.kvHeads
            && config.remoteBlocks <= 32
        self.supportsNAXPrefill = hal.caps.isMetal4TensorCapable && tiledPrefillGeometryOK
        self.supportsMMAPrefill = !hal.caps.isMetal4TensorCapable
            && hal.caps.supportsSimdgroupMMA
            && tiledPrefillGeometryOK
        self.supportsSplitKDecode = geometry.gqaRatio <= 8 && self.headDim <= 256
        if resolvedMZF.usesPolarSidecars {
            let slab = QWPolarSlabLayout.alignedSlab(
                rows: self.maxContext, dim: self.idxDim, rowAlignment: 1, byteAlignment: 256
            )
            self.polarRmsByteOff = slab.scaleByteOff
            self.layerKCacheStrideBytes = slab.totalBytes
            self.layerKCacheElems = self.layerKCacheStrideBytes / 2
        } else {
            self.polarRmsByteOff = 0
            self.layerKCacheElems = self.maxContext * self.idxDim
            let rawKBytes = self.layerKCacheElems * 2
            self.layerKCacheStrideBytes = (rawKBytes + 255) & ~255
        }

        self.psoIndexPrep = try hal.pipeline("qwg_mbsa_index_prep_f16")
        self.psoIndexPrepPolar = resolvedMZF.usesPolarSidecars
            ? try hal.pipeline("qwg_mbsa_index_prep_polar_lm4")
            : nil
        self.psoSelectBlocks = try hal.pipeline("qwg_mbsa_select_blocks")
        let canFastSmallSelect = self.idxDim == 128 && self.idxHeads <= self.kvHeads && config.remoteBlocks <= 32
        self.psoSelectPartNAX = (canFastSmallSelect && hal.caps.isMetal4TensorCapable)
            ? try hal.pipeline("qwg_mbsa_select_part_nax") : nil
        self.psoSelectPartMMA = (canFastSmallSelect && !hal.caps.isMetal4TensorCapable && hal.caps.supportsSimdgroupMMA)
            ? try hal.pipeline("qwg_mbsa_select_part_mma") : nil
        self.psoSelectMerge = (canFastSmallSelect && (hal.caps.isMetal4TensorCapable || hal.caps.supportsSimdgroupMMA))
            ? try hal.pipeline("qwg_mbsa_select_merge") : nil
        if self.supportsNAXPrefill {
            self.psoSelectBlocksTiled32 = try hal.pipeline("qwg_mbsa_select_blocks_tiled32")
        } else if self.supportsMMAPrefill {
            let mmaSelName = resolvedMZF.usesPolarSidecars
                ? "qwg_mbsa_select_blocks_tiled32_mma_lm4"
                : "qwg_mbsa_select_blocks_tiled32_mma"
            self.psoSelectBlocksTiled32 = try hal.pipeline(mmaSelName)
        } else {
            self.psoSelectBlocksTiled32 = nil
        }
        let attnKernel: String
        let naxKernel: String
        let mmaKernel: String
        let decodeKernel: String
        switch kvMode {
        case .f16:
            attnKernel = "qwg_mbsa_attn_f16"
            naxKernel = "qwg_mbsa_prefill_paged_nax_f16"
            mmaKernel = "qwg_mbsa_prefill_paged_mma_f16"
            decodeKernel = "qwg_mbsa_decode_sparse_f16"
        case .q8:
            attnKernel = "qwg_mbsa_attn_q8"
            naxKernel = "qwg_mbsa_prefill_paged_nax_q8"
            mmaKernel = "qwg_mbsa_prefill_paged_mma_q8"
            decodeKernel = "qwg_mbsa_decode_sparse_q8"
        case .q4:
            attnKernel = "qwg_mbsa_attn_q4"
            naxKernel = "qwg_mbsa_prefill_paged_nax_q4"
            mmaKernel = "qwg_mbsa_prefill_paged_mma_q4"
            decodeKernel = "qwg_mbsa_decode_sparse_q4"
        }
        self.psoSparseAttn = try hal.pipeline(attnKernel)
        self.psoPrefillNAX = self.supportsNAXPrefill ? try hal.pipeline(naxKernel) : nil
        self.psoPrefillMMA = self.supportsMMAPrefill ? try hal.pipeline(mmaKernel) : nil
        self.psoDecodeSparse = try hal.pipeline(decodeKernel)
        self.psoCombineBatched = try hal.pipeline("qwg_attn_decode_combine_batched")

        func align256(_ n: Int) -> Int { (n + 255) & ~255 }
        let qkvScratchElems = self.maxRows * (self.idxHeads + 1) * self.idxDim
        let qScratchElems = self.maxRows * self.idxHeads * self.idxDim
        let blkListElems = self.maxRows * self.kvHeads * self.listStride
        let blkCntElems = self.maxRows * self.kvHeads
        let tileListElems = self.maxTiles * self.kvHeads * self.tileListStride
        let tileCntElems = self.maxTiles * self.kvHeads
        let partSelectElems = Self.maxSelectFastRows * self.kvHeads * Self.maxSelectFastParts * 32
        let totalBytes = align256(qkvScratchElems * 2)
            + align256(qScratchElems * 2)
            + align256(blkListElems * 4)
            + align256(blkCntElems * 4)
            + align256(tileListElems * 4) * 2
            + align256(tileCntElems * 4)
            + align256(partSelectElems * 4) * 2
            + layerCount * self.layerKCacheStrideBytes
            + 4096

        guard let buf = hal.device.makeBuffer(length: totalBytes, options: .storageModeShared) else {
            throw QWAllocError.outOfSpace(region: "mbsa-attn", asked: totalBytes, free: 0)
        }
        buf.label = "mbsa-attn"
        memset(buf.contents(), 0, totalBytes)
        let reg = QWMRegion(buffer: buf, base: 0, length: totalBytes)
        self.region = reg
        let sub = QWSubAllocator(region: reg)
        self.idxQKVScratch = try sub.allocate(QWTensorShape([qkvScratchElems], .f16))
        self.idxQScratch = try sub.allocate(QWTensorShape([qScratchElems], .f16))
        self.blockListScratch = try sub.allocate(QWTensorShape([blkListElems], .i32))
        self.blockCountScratch = try sub.allocate(QWTensorShape([blkCntElems], .i32))
        self.tileBlockListScratch = try sub.allocate(QWTensorShape([tileListElems], .i32))
        self.tileBlockMaskScratch = try sub.allocate(QWTensorShape([tileListElems], .i32))
        self.tileBlockCountScratch = try sub.allocate(QWTensorShape([tileCntElems], .i32))
        self.selectPartScoresScratch = try sub.allocate(QWTensorShape([partSelectElems], .f32))
        self.selectPartIdsScratch = try sub.allocate(QWTensorShape([partSelectElems], .i32))
        var kCaches: [QWTensorValue] = []
        kCaches.reserveCapacity(layerCount)
        for _ in 0..<layerCount {
            kCaches.append(try sub.allocate(QWTensorShape([self.layerKCacheElems], .f16)))
        }
        self.idxKCaches = kCaches
    }

    public func encodeIndexPrep(
        _ enc: any MTLComputeCommandEncoder,
        weights: LayerWeights,
        ropeTable: QWTensorValue,
        layerIndex: Int,
        pos0: Int,
        rows: Int,
        qkvSource: QWTensorValue? = nil,
        qkvRowStrideCols: Int = 0
    ) {
        let qkvSlice = qkvSource ?? idxQKVScratch.slice(byteOffset: 0, count: rows * (idxHeads + 1) * idxDim, dtype: .f16)
        let qSlice = idxQScratch.slice(byteOffset: 0, count: rows * idxHeads * idxDim, dtype: .f16)
        let kCache = idxKCaches[layerIndex]
        let activePSO = (mzfMode.usesPolarSidecars ? psoIndexPrepPolar : nil) ?? psoIndexPrep
        enc.setComputePipelineState(activePSO)
        qkvSlice.bind(enc, index: 0)
        qSlice.bind(enc, index: 1)
        kCache.bind(enc, index: 2)
        weights.wqIdx.bind(enc, index: 3)
        weights.wkIdx.bind(enc, index: 4)
        ropeTable.bind(enc, index: 5)
        var dims: (UInt32, UInt32, UInt32, UInt32) = (UInt32(pos0), UInt32(idxHeads), UInt32(idxDim / 8), UInt32(qkvRowStrideCols / 8))
        var eps = geometry.rmsEps
        enc.setBytes(&dims, length: 16, index: 6)
        enc.setBytes(&eps, length: 4, index: 7)
        if mzfMode.usesPolarSidecars && psoIndexPrepPolar != nil {
            var polarOffU = UInt32(polarRmsByteOff)
            enc.setBytes(&polarOffU, length: 4, index: 8)
        }
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: idxHeads + 1, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1),
            pipeline: activePSO
        )
    }

    private func encodeTiled32Prefill(
        _ enc: any MTLComputeCommandEncoder,
        qSlice: QWTensorValue,
        kCache: QWTensorValue,
        packedHeads: UInt32,
        psoSelector: any MTLComputePipelineState,
        psoPrefill: any MTLComputePipelineState,
        qgate: QWTensorValue,
        kv: (k: QWKVLayerView, v: QWKVLayerView),
        out: QWTensorValue,
        pos0: Int,
        rows: Int,
        subTileRows: Int,
        threadsPerTG: Int
    ) {
        let numTiles = (rows + 31) / 32
        enc.setComputePipelineState(psoSelector)
        qSlice.bind(enc, index: 0)
        kCache.bind(enc, index: 1)
        tileBlockListScratch.bind(enc, index: 2)
        tileBlockMaskScratch.bind(enc, index: 3)
        tileBlockCountScratch.bind(enc, index: 4)
        var p0: (UInt32, UInt32, UInt32, UInt32) = (
            UInt32(pos0), packedHeads, UInt32(idxDim), UInt32(config.blockSize))
        var p1: (UInt32, UInt32, UInt32, UInt32) = (
            UInt32(config.prefixBlocks), UInt32(config.localBlocks),
            UInt32(config.remoteBlocks), UInt32(tileListStride))
        var p2: (UInt32, UInt32, UInt32, UInt32) = (UInt32(rows), UInt32(listStride), UInt32(polarRmsByteOff), 0)
        enc.setBytes(&p0, length: 16, index: 5)
        enc.setBytes(&p1, length: 16, index: 6)
        enc.setBytes(&p2, length: 16, index: 7)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: kvHeads, height: numTiles, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
            pipeline: psoSelector
        )
        enc.memoryBarrier(scope: .buffers)

        let numSubTiles = (rows + subTileRows - 1) / subTileRows
        enc.setComputePipelineState(psoPrefill)
        qgate.bind(enc, index: 0)
        kv.k.pool.bindTo(enc, index: 1)
        kv.v.pool.bindTo(enc, index: 2)
        kv.k.table.bind(enc, index: 3)
        kv.v.table.bind(enc, index: 4)
        out.bind(enc, index: 5)
        var posU = UInt32(pos0)
        var tU = UInt32(rows)
        var strideU = UInt32(tileListStride)
        var blockU = UInt32(config.blockSize)
        enc.setBytes(&posU, length: 4, index: 6)
        enc.setBytes(&tU, length: 4, index: 7)
        tileBlockListScratch.bind(enc, index: 8)
        tileBlockMaskScratch.bind(enc, index: 9)
        tileBlockCountScratch.bind(enc, index: 10)
        enc.setBytes(&strideU, length: 4, index: 11)
        enc.setBytes(&blockU, length: 4, index: 12)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: numSubTiles * kvHeads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: psoPrefill.clampedSimdThreads(threadsPerTG), height: 1, depth: 1),
            pipeline: psoPrefill
        )
    }

    public func encodeSelectAndAttend(
        _ enc: any MTLComputeCommandEncoder,
        qgate: QWTensorValue,
        kv: (k: QWKVLayerView, v: QWKVLayerView),
        out: QWTensorValue,
        layerIndex: Int,
        pos0: Int,
        rows: Int,
        partials: QWMRegion? = nil
    ) {
        let qSlice = idxQScratch.slice(byteOffset: 0, count: rows * idxHeads * idxDim, dtype: .f16)
        let kCache = idxKCaches[layerIndex]
        let packedHeads = UInt32(kvHeads & 0xFFFF) | (UInt32(idxHeads & 0xFFFF) << 16)
        let gqaRatio = max(1, qHeads / max(1, kvHeads))
        if rows > 8 && supportsNAXPrefill,
           let psoSelectBlocksTiled32, let psoPrefillNAX,
           64 * gqaRatio <= psoPrefillNAX.effectiveMaxThreadsPerThreadgroup {
            encodeTiled32Prefill(
                enc, qSlice: qSlice, kCache: kCache, packedHeads: packedHeads,
                psoSelector: psoSelectBlocksTiled32, psoPrefill: psoPrefillNAX,
                qgate: qgate, kv: kv, out: out, pos0: pos0, rows: rows,
                subTileRows: 32, threadsPerTG: 64 * gqaRatio)
            return
        } else if rows > 8 && supportsMMAPrefill,
                  let psoSelectBlocksTiled32, let psoPrefillMMA,
                  32 * gqaRatio <= psoPrefillMMA.effectiveMaxThreadsPerThreadgroup {
            let twoSG = 64 * gqaRatio <= psoPrefillMMA.effectiveMaxThreadsPerThreadgroup
            encodeTiled32Prefill(
                enc, qSlice: qSlice, kCache: kCache, packedHeads: packedHeads,
                psoSelector: psoSelectBlocksTiled32, psoPrefill: psoPrefillMMA,
                qgate: qgate, kv: kv, out: out, pos0: pos0, rows: rows,
                subTileRows: twoSG ? 16 : 8,
                threadsPerTG: twoSG ? (64 * gqaRatio) : (32 * gqaRatio))
            return
        }

        let maxCurBlk = (pos0 + max(0, rows - 1)) / max(1, config.blockSize)
        let maxLocalStart = max(0, maxCurBlk + 1 - config.localBlocks)
        let remotePoolCount = max(0, maxLocalStart - config.prefixBlocks)
        if rows >= 1 && rows <= Self.maxSelectFastRows && remotePoolCount >= 16,
           let pPart = psoSelectPartNAX ?? psoSelectPartMMA,
           let pMerge = psoSelectMerge {
            let targetWaveParts = max(1, min(Self.maxSelectFastParts, (gpuCores * 2) / max(1, kvHeads)))
            let numParts = max(1, min(targetWaveParts, remotePoolCount / 16))
            var fp = SelectFastParams(
                pos0: UInt32(pos0), rows: UInt32(rows),
                kvHeads: UInt32(kvHeads), idxHeads: UInt32(idxHeads),
                blockSize: UInt32(config.blockSize), prefixBlks: UInt32(config.prefixBlocks),
                localBlks: UInt32(config.localBlocks), remoteBlks: UInt32(config.remoteBlocks),
                listStride: UInt32(listStride), numParts: UInt32(numParts),
                polarRmsByteOff: UInt32(mzfMode.usesPolarSidecars ? polarRmsByteOff : 0), pad: 0
            )
            let plen = MemoryLayout<SelectFastParams>.stride
            enc.setComputePipelineState(pPart)
            qSlice.bind(enc, index: 0)
            kCache.bind(enc, index: 1)
            selectPartScoresScratch.bind(enc, index: 2)
            selectPartIdsScratch.bind(enc, index: 3)
            enc.setBytes(&fp, length: plen, index: 4)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: kvHeads, height: numParts, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                pipeline: pPart
            )
            enc.memoryBarrier(scope: .buffers)

            enc.setComputePipelineState(pMerge)
            selectPartScoresScratch.bind(enc, index: 0)
            selectPartIdsScratch.bind(enc, index: 1)
            blockListScratch.bind(enc, index: 2)
            blockCountScratch.bind(enc, index: 3)
            enc.setBytes(&fp, length: plen, index: 4)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: kvHeads, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1),
                pipeline: pMerge
            )
        } else {
            enc.setComputePipelineState(psoSelectBlocks)
            qSlice.bind(enc, index: 0)
            kCache.bind(enc, index: 1)
            blockListScratch.bind(enc, index: 2)
            blockCountScratch.bind(enc, index: 3)
            let packedIdxDim = UInt32(idxDim & 0x1FF) | (UInt32(polarRmsByteOff >> 8) << 9)
            var p0: (UInt32, UInt32, UInt32, UInt32) = (
                UInt32(pos0), packedHeads, packedIdxDim, UInt32(config.blockSize))
            var p1: (UInt32, UInt32, UInt32, UInt32) = (
                UInt32(config.prefixBlocks), UInt32(config.localBlocks),
                UInt32(config.remoteBlocks), UInt32(listStride))
            enc.setBytes(&p0, length: 16, index: 4)
            enc.setBytes(&p1, length: 16, index: 5)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: kvHeads, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                pipeline: psoSelectBlocks
            )
        }
        enc.memoryBarrier(scope: .buffers)

        if rows <= 8 && supportsSplitKDecode && gqaRatio * 32 <= psoDecodeSparse.effectiveMaxThreadsPerThreadgroup {
            let maxPartialRowBytes = qHeads * 64 * (headDim + 2) * 4
            let canSplit = partials.map { $0.length >= rows * maxPartialRowBytes } ?? false
            let maxKeys = config.maxSelectedBlocks * config.blockSize
            let targetSplits = Self.targetSplits(rows: rows, kvHeads: kvHeads, maxKeys: maxKeys, gpuCores: self.gpuCores)
            let splits = canSplit ? targetSplits : 1
            enc.setComputePipelineState(psoDecodeSparse)
            qgate.bind(enc, index: 0)
            kv.k.pool.bindTo(enc, index: 1)
            kv.v.pool.bindTo(enc, index: 2)
            kv.k.table.bind(enc, index: 3)
            kv.v.table.bind(enc, index: 4)
            blockListScratch.bind(enc, index: 5)
            blockCountScratch.bind(enc, index: 6)
            if let partials, splits > 1 {
                enc.setBuffer(partials.buffer, offset: partials.base, index: 7)
            } else {
                blockCountScratch.bind(enc, index: 7)
            }
            out.bind(enc, index: 8)
            var params: (UInt32, UInt32, UInt32, UInt32) = (
                UInt32(pos0), UInt32(config.blockSize), UInt32(listStride), UInt32(splits))
            enc.setBytes(&params, length: 16, index: 9)
            let stageDim = headDim <= 128 ? 128 : 256
            enc.setThreadgroupMemoryLength(2 * 16 * stageDim * 2, index: 0)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: kvHeads, height: splits, depth: rows),
                threadsPerThreadgroup: MTLSize(width: gqaRatio * 32, height: 1, depth: 1),
                pipeline: psoDecodeSparse
            )
            if let partials, splits > 1 {
                enc.memoryBarrier(scope: .buffers)
                enc.setComputePipelineState(psoCombineBatched)
                qgate.bind(enc, index: 0)
                out.bind(enc, index: 1)
                enc.setBuffer(partials.buffer, offset: partials.base, index: 2)
                var splitsU = UInt32(splits)
                enc.setBytes(&splitsU, length: 4, index: 3)
                enc.dispatchCheckedThreadgroups(
                    MTLSize(width: qHeads, height: rows, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1),
                    pipeline: psoCombineBatched
                )
            }
            return
        }

        enc.setComputePipelineState(psoSparseAttn)
        qgate.bind(enc, index: 0)
        kv.k.pool.bindTo(enc, index: 1)
        kv.v.pool.bindTo(enc, index: 2)
        kv.k.table.bind(enc, index: 3)
        kv.v.table.bind(enc, index: 4)
        blockListScratch.bind(enc, index: 5)
        blockCountScratch.bind(enc, index: 6)
        out.bind(enc, index: 7)
        var params: (UInt32, UInt32, UInt32, UInt32) = (UInt32(pos0), UInt32(config.blockSize), UInt32(listStride), 0)
        enc.setBytes(&params, length: 16, index: 8)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: qHeads, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1),
            pipeline: psoSparseAttn
        )
    }

    public func indexerStateBytes(position: Int) -> Int {
        guard position > 0, position <= maxContext else { return 0 }
        let perTok = (mzfMode.usesPolarSidecars && polarRmsByteOff > 0) ? 66 : (idxDim * 2)
        return layerCount * position * perTok
    }

    public func captureIndexerState(position: Int) -> Data {
        let len = min(position, maxContext)
        guard len > 0 else { return Data() }
        let isPolar = mzfMode.usesPolarSidecars && polarRmsByteOff > 0
        let layerBytes = len * (isPolar ? 66 : (idxDim * 2))
        var data = Data(count: layerCount * layerBytes)
        let srcs = (0..<layerCount).map { i -> UnsafeRawPointer in
            let c = idxKCaches[i]
            return UnsafeRawPointer(c.region.buffer.contents().advanced(by: c.region.base + c.offset))
        }
        let rmsOff = polarRmsByteOff
        withExtendedLifetime(idxKCaches) {
            data.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
                guard let dst = raw.baseAddress else { return }
                for i in 0..<layerCount {
                    if isPolar {
                        let nibBytes = len * 64
                        dst.advanced(by: i * layerBytes).copyMemory(from: srcs[i], byteCount: nibBytes)
                        dst.advanced(by: i * layerBytes + nibBytes)
                            .copyMemory(from: srcs[i].advanced(by: rmsOff), byteCount: len * 2)
                    } else {
                        dst.advanced(by: i * layerBytes).copyMemory(from: srcs[i], byteCount: layerBytes)
                    }
                }
            }
        }
        return data
    }

    public func restoreIndexerState(_ data: Data, position: Int) -> Bool {
        let len = min(position, maxContext)
        guard len >= 0 else { return false }
        let isPolar = mzfMode.usesPolarSidecars && polarRmsByteOff > 0
        let layerBytes = len * (isPolar ? 66 : (idxDim * 2))
        guard data.count == layerCount * layerBytes else { return false }
        if layerBytes > 0 {
            let dsts = (0..<layerCount).map { i -> UnsafeMutableRawPointer in
                let c = idxKCaches[i]
                return c.region.buffer.contents().advanced(by: c.region.base + c.offset)
            }
            let rmsOff = polarRmsByteOff
            withExtendedLifetime(idxKCaches) {
                data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                    guard let src = raw.baseAddress else { return }
                    for i in 0..<layerCount {
                        if isPolar {
                            let nibBytes = len * 64
                            dsts[i].copyMemory(from: src.advanced(by: i * layerBytes), byteCount: nibBytes)
                            dsts[i].advanced(by: rmsOff)
                                .copyMemory(from: src.advanced(by: i * layerBytes + nibBytes), byteCount: len * 2)
                        } else {
                            dsts[i].copyMemory(from: src.advanced(by: i * layerBytes), byteCount: layerBytes)
                        }
                    }
                }
            }
        }
        return true
    }
}
