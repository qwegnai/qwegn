// QWLSAOperator.swift — Latent Sparse Attention (arXiv:2610.42147) GPU operator
// for QWEngineDriver (all-attention, hybrid GDN+Attention, and looped mHC models).
//
// Manages per-full-attention-layer LSA projection matrices (`wq_idx`, `wk_idx`),
// pooled 4-token key cache, dynamic 512-token Ward cluster centroids/members/sizes,
// and shared block-selection scratch in a single preallocated Metal region
// (preserving zero steady-state allocations).
import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWGEMM
import QWQuant

public final class QWLSAOperator: @unchecked Sendable {
    public struct LayerWeights: Sendable {
        public let physicalLayer: Int
        public let wqIdxF16: [UInt16]
        public let wkIdxF16: [UInt16]
        public let isHeadFactorized: Bool
        public init(
            physicalLayer: Int,
            wqIdxF16: [UInt16],
            wkIdxF16: [UInt16],
            isHeadFactorized: Bool = false
        ) {
            self.physicalLayer = physicalLayer
            self.wqIdxF16 = wqIdxF16
            self.wkIdxF16 = wkIdxF16
            self.isHeadFactorized = isHeadFactorized
        }
    }

    public struct LayerState: Sendable {
        public let fullAttentionIndex: Int
        public let wqIdx: QWTensorValue
        public let wkIdx: QWTensorValue
        public let kPending: QWTensorValue
        public let pooledKeys: QWTensorValue
        public let pooledCoarseKeys: QWTensorValue
        public let centroids: QWTensorValue
        public let bucketMembers: QWTensorValue
        public let bucketSizes: QWTensorValue
    }

    public static let maxSelectBatchRows = 32
    public static let maxMHSelectBatchRows = 16
    public static let emeansProbeClusters = 320

    public let config: QWLSAConfig
    public let mzfMode: QWMZFMode
    public let pooledPolarRmsByteOff: Int
    public let isLayerSlidingWindow: [Bool]
    public let isEmeansCoarse: Bool
    public let isMultiHeadDirect: Bool
    public let qIndexStride: Int
    public let kL2Clip: Float
    public let pooledMetaBytes: Int
    public let pooledRowBytes: Int
    public let pendingRowElems: Int
    public let geometry: QWModelGeometry
    public let maxContext: Int
    public let maxPrefillChunk: Int
    public let indexDim: Int
    public let sliceStart: Int
    public let sliceDim: Int
    public let inputDim: Int
    public let ringCap: Int
    public let maxBlocks: Int
    public let maxCoarseBlocks: Int
    public let mhCoarseCap: Int
    public let mhFineCandCap: Int
    public let mhOneStageCap: Int
    public let maxSuperblocks: Int
    public let maxBuckets: Int
    public let listStride: Int
    public let region: QWMRegion
    public let layers: [LayerState]
    public let loopReusePlan: QWLSALoopReusePlan
    /// Session whose indexer pools and Ward clusters the layers currently hold.
    public weak var stateOwner: AnyObject? {
        didSet {
            coarsePipeline?.resetWatermarks()
            resetMHCoarseWatermarks()
        }
    }

    public func truncatePosition(_ validPosition: Int) {
        coarsePipeline?.truncatePosition(validPosition, poolShift: 2)
        let maxCoarse = max(0, validPosition) / 16
        for i in mhCoarseWatermarks.indices where mhCoarseWatermarks[i] > maxCoarse {
            mhCoarseWatermarks[i] = maxCoarse
        }
    }

    public let qIdxScratch: QWTensorValue
    public let scoreScratch: QWTensorValue
    public let blockListScratch: QWTensorValue
    public let blockCountScratch: QWTensorValue
    public let rooflineCalibrator = QWLSARooflineCalibrator()
    let reuseBlockLists: [QWTensorValue]
    let reuseBlockCounts: [QWTensorValue]

    let hal: QWHal
    let psoIndexPrep: any MTLComputePipelineState
    let psoIndexPrepBF16: any MTLComputePipelineState
    let psoPoolKeys: any MTLComputePipelineState
    let psoWardCluster: any MTLComputePipelineState
    let psoSelectBlocks: any MTLComputePipelineState
    let psoSelectScore: any MTLComputePipelineState
    let psoSelectScoreNAX: (any MTLComputePipelineState)?
    let psoSelectScoreMMA: (any MTLComputePipelineState)?
    let psoSelectHist2: any MTLComputePipelineState
    let psoSelectExpand: any MTLComputePipelineState
    let psoSelectFinalize: any MTLComputePipelineState
    let psoIndexPrepMH: any MTLComputePipelineState
    let psoIndexPrepBF16MH: any MTLComputePipelineState
    let psoPoolKeysMH: any MTLComputePipelineState
    let psoPoolCoarseMH: any MTLComputePipelineState
    let psoMHScoreHeads: any MTLComputePipelineState
    let psoMHScoreHeadsNAXLM4: (any MTLComputePipelineState)?
    let psoMHScoreHeadsMMALM4: (any MTLComputePipelineState)?
    let psoMHReduceLSE: any MTLComputePipelineState
    let psoMHAggHist: any MTLComputePipelineState
    let psoMHCollect: any MTLComputePipelineState
    let psoMHCoarseExpand: any MTLComputePipelineState
    let psoMHFinalize: any MTLComputePipelineState
    let coarsePipeline: QWCoarseSelectionPipeline?

    let mhHeadScores: QWTensorValue
    let mhTGStats: QWTensorValue
    let mhHeadLSE: QWTensorValue
    let mhFineCandIdx: QWTensorValue
    let mhFineCandCount: QWTensorValue
    let mhDummySink: QWTensorValue
    let mhHeadScoreCols: Int
    let mhScoreTilesX: Int

    /// Parallel selector scratch (zero at rest; restored by `qwg_lsa_select_finalize`).
    let selCScore: QWTensorValue
    let selHist: QWTensorValue
    let selCount: QWTensorValue
    let selMarks: QWTensorValue
    let selCandM: QWTensorValue
    let selCandU: QWTensorValue
    let selMarkStride: Int
    static let selectCandidateCap = 16384
    static let deltaMagic: UInt64 = 0x31544C4441534C51 // "QLSADLT1"
    static let polarDeltaMagic: UInt64 = 0x32544C4441534C51 // "QLSADLT2"
    static let mhPolarDeltaMagic: UInt64 = 0x33544C4441534C51 // "QLSADLT3"
    public var usesPolarPooledKeys: Bool { !isMultiHeadDirect && mzfMode.usesPolarSidecars && pooledPolarRmsByteOff > 0 }
    public var usesPolarMHKeys: Bool { isMultiHeadDirect && mzfMode.usesPolarSidecars }
    public var usesZonoCone: Bool { false }
    var hasCoarseMHPool: Bool { isMultiHeadDirect && (!usesPolarMHKeys || maxBlocks > mhOneStageCap) }
    var forceScalarMHScoring: Bool = ProcessInfo.processInfo.environment["QW_LSA_MH_SCALAR"] == "1"
    var mhCoarseWatermarks: [Int]
    var activeDeltaMagic: UInt64 {
        usesPolarMHKeys ? Self.mhPolarDeltaMagic : (usesPolarPooledKeys ? Self.polarDeltaMagic : Self.deltaMagic)
    }
    var activeSnapshotLeaderIndices: [Int] { loopReusePlan.uniqueLeaderIndices.filter { !isLayerSlidingWindow[$0] } }
    /// Route centroid-filter-regime selections through the multi-threadgroup selector
    /// (bit-identical to `qwg_lsa_select_blocks`). Disabled only by parity tests.
    var useParallelSelect = true
    var pinnedBaseData: Data? = nil
    var pinnedBaseFullPosition: Int = 0
    var pinnedBasePos512: Int = 0
    var residentPos512: Int = 0
    var clusterUnitTokens: Int { isEmeansCoarse ? QWCoarsePoolIndex.macroChunkTokens : 512 }
    var clusterMemBytesPerUnit: Int { isEmeansCoarse ? (QWCoarsePoolIndex.macroChunkPools * 2) : 256 }
    var clusterSizeBytesPerUnit: Int { isEmeansCoarse ? (QWCoarsePoolIndex.clustersPerMacro * 4) : 64 }

    public init(hal: QWHal,
                geometry: QWModelGeometry,
                config: QWLSAConfig,
                indexDim: Int = QWLSAConfig.defaultIndexDim,
                layerWeights: [LayerWeights],
                maxContext: Int,
                maxPrefillChunk: Int = 512,
                isMultiHeadDirect: Bool? = nil,
                layerSlidingWindows: [Int]? = nil,
                mzfMode explicitMZFMode: QWMZFMode? = nil) throws {
        self.hal = hal
        self.geometry = geometry
        let strategy = config.resolvingRuntimeStrategy(
            qHeads: geometry.qHeads,
            kvHeads: geometry.kvHeads,
            sliceDim: geometry.lsaHeadSliceDim,
            hasSinkRel: geometry.attentionSinkRelConfig != nil,
            maxContext: maxContext
        )
        let supportsGeoMH = QWLSAConfig.supportsFullSliceQ4Direct(
            qHeads: geometry.qHeads, kvHeads: geometry.kvHeads, sliceDim: geometry.lsaHeadSliceDim)
        let cfgEmeans = (config.alignedClusterBlock == QWLSAConfig.emeansClusterBlock)
        let resolvedConfig: QWLSAConfig
        let mhDirect: Bool
        if let forcedMH = isMultiHeadDirect {
            mhDirect = forcedMH && !cfgEmeans && supportsGeoMH
            resolvedConfig = mhDirect
                ? config.resolvingLoopShareEnvironment().resolvingAdaptiveBudget(forMaxContext: maxContext)
                : (forcedMH ? config.resolvingLoopShareEnvironment() : strategy.config)
        } else {
            let inferredMH = !layerWeights.isEmpty && layerWeights.allSatisfy(\.isHeadFactorized)
            mhDirect = (strategy.prefersMultiHeadDirect || inferredMH) && !cfgEmeans && supportsGeoMH
            resolvedConfig = mhDirect
                ? config.resolvingLoopShareEnvironment().resolvingAdaptiveBudget(forMaxContext: maxContext)
                : strategy.config
        }
        let emeans = !mhDirect && (resolvedConfig.alignedClusterBlock == QWLSAConfig.emeansClusterBlock)
        let resolvedMZF = QWMZFMode.resolved(
            requested: explicitMZFMode ?? resolvedConfig.mzfMode,
            capabilities: Self.mzfCapabilities(
                isMultiHeadDirect: mhDirect, indexDim: indexDim, sliceDim: geometry.lsaHeadSliceDim,
                isMetal4TensorCapable: hal.caps.isMetal4TensorCapable,
                supportsSimdgroupMMA: hal.caps.supportsSimdgroupMMA))
        self.config = resolvedConfig
        self.mzfMode = resolvedMZF
        self.isEmeansCoarse = emeans
        let qIdxStride = mhDirect ? (geometry.qHeads * geometry.lsaHeadSliceDim) : indexDim
        self.isMultiHeadDirect = mhDirect
        self.qIndexStride = qIdxStride
        self.kL2Clip = max(0, geometry.descriptor.inkling2Config?.qkL2ClipThreshold ?? 0)
        let usePolarMH = mhDirect && resolvedMZF.usesPolarSidecars
        let pMeta = (geometry.kvHeads * (usePolarMH ? 2 : 4) + 15) & ~15
        let pRow = (pMeta + ((geometry.kvHeads * geometry.lsaHeadSliceDim) >> 1) + 15) & ~15
        let usePolar = !mhDirect && resolvedMZF.usesPolarSidecars
        self.pooledMetaBytes = mhDirect ? pMeta : 0
        self.pooledRowBytes = mhDirect ? pRow : (usePolar ? (indexDim / 2 + 2) : (indexDim * 2))
        self.pendingRowElems = mhDirect ? (geometry.kvHeads * geometry.lsaHeadSliceDim) : indexDim
        self.mhCoarseWatermarks = Array(repeating: 0, count: layerWeights.count)
        self.maxContext = max(512, maxContext)
        self.maxPrefillChunk = max(32, maxPrefillChunk)
        self.indexDim = indexDim
        let inDim = geometry.lsaInputDim
        self.sliceStart = geometry.lsaHeadSliceStart
        self.sliceDim = geometry.lsaHeadSliceDim
        self.inputDim = inDim

        var rc = 4096
        while rc < self.maxPrefillChunk * 2 { rc <<= 1 }
        let ringCap = rc
        let maxBlocks = max(128, (self.maxContext + 3) / 4)
        self.pooledPolarRmsByteOff = usePolar
            ? QWPolarSlabLayout.alignedSlab(rows: maxBlocks, dim: indexDim, rowAlignment: 1, byteAlignment: 64).scaleByteOff
            : 0
        let maxCoarseBlocks = max(1, maxBlocks / 4)
        let mhCoarseCap = min(4096, max(2048, resolvedConfig.budgetBlocks * 2))
        let mhFineCandCap = mhCoarseCap * 4
        let mhOneStageCap = max(mhFineCandCap, 16_384)
        let maxSuperblocks = emeans
            ? QWCoarsePoolIndex.maxMacros(forMaxContext: self.maxContext)
            : max(1, (self.maxContext + 511) / 512)
        let maxBuckets = maxSuperblocks * 64
        let listStride = max(512, resolvedConfig.maxTotalSelectedBlocks)
        self.ringCap = ringCap
        self.maxBlocks = maxBlocks
        self.maxCoarseBlocks = maxCoarseBlocks
        self.mhCoarseCap = mhCoarseCap
        self.mhFineCandCap = mhFineCandCap
        self.mhOneStageCap = mhOneStageCap
        self.maxSuperblocks = maxSuperblocks
        self.maxBuckets = maxBuckets
        self.listStride = listStride

        self.psoIndexPrep = try hal.pipeline("qwg_lsa_index_prep")
        self.psoIndexPrepBF16 = try hal.pipeline("qwg_lsa_index_prep_bf16")
        self.psoPoolKeys = try hal.pipeline("qwg_lsa_pool_keys")
        self.psoWardCluster = try hal.pipeline("qwg_lsa_ward_cluster_512")
        self.psoSelectBlocks = try hal.pipeline("qwg_lsa_select_blocks")
        self.psoSelectScore = try hal.pipeline("qwg_lsa_select_score")
        let canWardDim = !mhDirect && (indexDim == 64 || indexDim == 128)
        self.psoSelectScoreNAX = (canWardDim && hal.caps.isMetal4TensorCapable)
            ? try hal.pipeline("qwg_lsa_select_score_nax") : nil
        self.psoSelectScoreMMA = (canWardDim && !hal.caps.isMetal4TensorCapable && hal.caps.supportsSimdgroupMMA)
            ? try hal.pipeline("qwg_lsa_select_score_mma") : nil
        self.psoSelectHist2 = try hal.pipeline("qwg_lsa_select_hist2")
        self.psoSelectExpand = try hal.pipeline("qwg_lsa_select_expand")
        self.psoSelectFinalize = try hal.pipeline("qwg_lsa_select_finalize")
        self.psoIndexPrepMH = try hal.pipeline("qwg_lsa_index_prep_mh")
        self.psoIndexPrepBF16MH = try hal.pipeline("qwg_lsa_index_prep_bf16_mh")
        self.psoPoolKeysMH = try hal.pipeline("qwg_lsa_pool_keys_mh")
        self.psoPoolCoarseMH = try hal.pipeline("qwg_lsa_pool_coarse_mh")
        self.psoMHScoreHeads = try hal.pipeline("qwg_lsa_mh_score_heads")
        self.psoMHScoreHeadsNAXLM4 = (usePolarMH && hal.caps.isMetal4TensorCapable)
            ? try hal.pipeline("qwg_lsa_mh_mzf_score_heads_nax_lm4") : nil
        self.psoMHScoreHeadsMMALM4 = (usePolarMH && !hal.caps.isMetal4TensorCapable && hal.caps.supportsSimdgroupMMA)
            ? try hal.pipeline("qwg_lsa_mh_mzf_score_heads_mma_lm4") : nil
        self.psoMHReduceLSE = try hal.pipeline("qwg_lsa_mh_reduce_lse")
        self.psoMHAggHist = try hal.pipeline("qwg_lsa_mh_agg_hist")
        self.psoMHCollect = try hal.pipeline("qwg_lsa_mh_collect")
        self.psoMHCoarseExpand = try hal.pipeline("qwg_lsa_mh_coarse_expand")
        self.psoMHFinalize = try hal.pipeline("qwg_lsa_mh_finalize")
        let loadedCoarse = emeans
            ? try QWCoarseSelectionPipeline.LoadedPipelines.load(hal: hal, variant: .lsa)
            : nil

        let nAttnLayers = layerWeights.count
        let swFlags = (0..<nAttnLayers).map { i in
            (layerSlidingWindows != nil && i < layerSlidingWindows!.count) ? (layerSlidingWindows![i] > 0) : false
        }
        self.isLayerSlidingWindow = swFlags
        let reusePlan = QWLSALoopReusePlan.build(
            physicalLayers: layerWeights.map(\.physicalLayer),
            enabled: resolvedConfig.crossLoopReuse,
            stride: resolvedConfig.loopShareStride
        )
        self.loopReusePlan = reusePlan

        let layout = Self.buildLayoutPlan(
            inDim: inDim, indexDim: indexDim, ringCap: ringCap,
            maxBlocks: maxBlocks, maxSuperblocks: maxSuperblocks, maxBuckets: maxBuckets,
            listStride: listStride, maxPrefillChunk: self.maxPrefillChunk,
            emeans: emeans, physicalLayers: layerWeights.map(\.physicalLayer), reusePlan: reusePlan,
            qIndexStride: qIdxStride, isMultiHeadDirect: mhDirect,
            qHeads: geometry.qHeads, kvHeads: geometry.kvHeads, sliceDim: geometry.lsaHeadSliceDim,
            budgetBlocks: resolvedConfig.budgetBlocks,
            usePolarSidecars: resolvedMZF.usesPolarSidecars, isLayerSlidingWindow: swFlags
        )
        let layerOffsets = layout.layerOffsets

        let totalBytes = layout.totalBytes
        guard let buf = hal.device.makeBuffer(length: totalBytes, options: .storageModeShared) else {
            throw QWAllocError.outOfSpace(region: "lsa-cache", asked: totalBytes, free: 0)
        }
        buf.label = "lsa-cache"
        memset(buf.contents(), 0, totalBytes)
        let reg = QWMRegion(buffer: buf, base: 0, length: totalBytes)
        self.region = reg

        var builtLayers: [LayerState] = []
        builtLayers.reserveCapacity(nAttnLayers)
        let basePtr = reg.pointer
        let wBytes = mhDirect ? 0 : (indexDim * inDim * 2)
        if wBytes > 0 {
            withExtendedLifetime(buf) {
                for i in layout.uniqueWeightIndices {
                    let offs = layerOffsets[i]
                    let lw = layerWeights[i]
                    let wqDst = basePtr.advanced(by: offs.wqOff)
                    lw.wqIdxF16.withUnsafeBytes { (src: UnsafeRawBufferPointer) in
                        if let ptr = src.baseAddress {
                            wqDst.copyMemory(from: ptr, byteCount: min(src.count, wBytes))
                        }
                    }
                    let wkDst = basePtr.advanced(by: offs.wkOff)
                    lw.wkIdxF16.withUnsafeBytes { (src: UnsafeRawBufferPointer) in
                        if let ptr = src.baseAddress {
                            wkDst.copyMemory(from: ptr, byteCount: min(src.count, wBytes))
                        }
                    }
                }
            }
        }
        let kPendElems = self.pendingRowElems
        let polarPoolHalfs = (self.pooledPolarRmsByteOff + maxBlocks * 2 + 1) / 2
        let hasCoarseMH = mhDirect && (!usePolarMH || maxBlocks > mhOneStageCap)
        for i in 0..<nAttnLayers {
            let offs = layerOffsets[i]
            let swOnly = swFlags[i]
            builtLayers.append(LayerState(
                fullAttentionIndex: i,
                wqIdx: QWTensorValue(region: reg, offset: offs.wqOff, shape: QWTensorShape([mhDirect || swOnly ? 1 : indexDim, mhDirect || swOnly ? 1 : inDim], .f16)),
                wkIdx: QWTensorValue(region: reg, offset: offs.wkOff, shape: QWTensorShape([mhDirect || swOnly ? 1 : indexDim, mhDirect || swOnly ? 1 : inDim], .f16)),
                kPending: QWTensorValue(region: reg, offset: offs.kPendOff, shape: QWTensorShape([swOnly ? 1 : ringCap, swOnly ? 1 : kPendElems], .f16)),
                pooledKeys: swOnly
                    ? QWTensorValue(region: reg, offset: offs.pooledOff, shape: QWTensorShape([1, 1], .f16))
                    : (mhDirect
                        ? QWTensorValue(region: reg, offset: offs.pooledOff, shape: QWTensorShape([maxBlocks, pRow / 2], .f16))
                        : (usePolar
                            ? QWTensorValue(region: reg, offset: offs.pooledOff, shape: QWTensorShape([polarPoolHalfs], .f16))
                            : QWTensorValue(region: reg, offset: offs.pooledOff, shape: QWTensorShape([maxBlocks, indexDim], .f16)))),
                pooledCoarseKeys: (!swOnly && hasCoarseMH)
                    ? QWTensorValue(region: reg, offset: offs.coarsePooledOff, shape: QWTensorShape([maxCoarseBlocks, pRow / 2], .f16))
                    : QWTensorValue(region: reg, offset: offs.coarsePooledOff, shape: QWTensorShape([1, 1], .f16)),
                centroids: QWTensorValue(
                    region: reg, offset: offs.centOff,
                    shape: QWTensorShape([mhDirect || swOnly ? 1 : maxBuckets, mhDirect || swOnly ? 1 : indexDim], .f16)),
                bucketMembers: QWTensorValue(
                    region: reg, offset: offs.memOff,
                    shape: QWTensorShape([mhDirect || swOnly ? 1 : (emeans ? maxSuperblocks * 512 : maxBuckets)], .i32)),
                bucketSizes: QWTensorValue(
                    region: reg, offset: offs.sizeOff,
                    shape: QWTensorShape([mhDirect || swOnly ? 1 : (emeans ? maxBuckets : max(1, maxBuckets / 4))], .i32))
            ))
        }
        self.layers = builtLayers
        let maxChunk = self.maxPrefillChunk
        self.reuseBlockLists = layout.reuseOffsets.map {
            QWTensorValue(region: reg, offset: $0.listOff, shape: QWTensorShape([maxChunk, listStride], .i32))
        }
        self.reuseBlockCounts = layout.reuseOffsets.map {
            QWTensorValue(region: reg, offset: $0.countOff, shape: QWTensorShape([maxChunk], .i32))
        }

        self.qIdxScratch = QWTensorValue(
            region: reg, offset: layout.qIdxOff,
            shape: QWTensorShape([self.maxPrefillChunk, qIdxStride], .f16))
        self.scoreScratch = QWTensorValue(
            region: reg, offset: layout.scoreOff,
            shape: QWTensorShape([layout.scoreRows, layout.scoreCols], .i32))
        self.mhHeadScoreCols = layout.mhHeadScoreCols
        self.mhScoreTilesX = layout.mhScoreTilesX
        self.mhHeadScores = QWTensorValue(
            region: reg, offset: layout.mhHeadScoresOff,
            shape: QWTensorShape([mhDirect ? layout.selectBatch * layout.mhHeadScoreCols : 1, mhDirect ? geometry.qHeads : 1], .f16))
        self.mhTGStats = QWTensorValue(
            region: reg, offset: layout.mhTGStatsOff,
            shape: QWTensorShape([mhDirect ? layout.selectBatch * geometry.qHeads * layout.mhScoreTilesX * 2 : 1], .f32))
        self.mhHeadLSE = QWTensorValue(
            region: reg, offset: layout.mhHeadLSEOff,
            shape: QWTensorShape([mhDirect ? layout.selectBatch * geometry.qHeads : 1], .f32))
        self.mhFineCandIdx = QWTensorValue(
            region: reg, offset: layout.mhFineCandIdxOff,
            shape: QWTensorShape([mhDirect ? layout.selectBatch : 1, mhDirect ? layout.mhFineCandCap : 1], .i32))
        self.mhFineCandCount = QWTensorValue(
            region: reg, offset: layout.mhFineCandCountOff,
            shape: QWTensorShape([mhDirect ? layout.selectBatch : 1], .i32))
        self.mhDummySink = QWTensorValue(
            region: reg, offset: layout.mhDummySinkOff,
            shape: QWTensorShape([128], .bf16))
        self.blockListScratch = QWTensorValue(
            region: reg, offset: layout.listOff,
            shape: QWTensorShape([self.maxPrefillChunk, listStride], .i32))
        self.blockCountScratch = QWTensorValue(
            region: reg, offset: layout.countOff,
            shape: QWTensorShape([self.maxPrefillChunk], .i32))
        self.selMarkStride = layout.markStride
        self.selCScore = QWTensorValue(
            region: reg, offset: layout.selCScoreOff,
            shape: QWTensorShape([mhDirect ? 1 : layout.selectBatch, mhDirect ? 1 : maxBuckets], .i32))
        self.selHist = QWTensorValue(region: reg, offset: layout.selHistOff,
                                     shape: QWTensorShape([layout.selectBatch, 512], .i32))
        self.selCount = QWTensorValue(region: reg, offset: layout.selCountOff,
                                      shape: QWTensorShape([layout.selectBatch * layout.selCountCols], .i32))
        self.selMarks = QWTensorValue(
            region: reg, offset: layout.selMarksOff,
            shape: QWTensorShape([mhDirect ? 1 : layout.selectBatch, mhDirect ? 1 : layout.markStride], .i32))
        self.selCandM = QWTensorValue(region: reg, offset: layout.selCandMOff,
                                      shape: QWTensorShape([layout.selectBatch, layout.candCap], .i32))
        let candUVal = QWTensorValue(region: reg, offset: layout.selCandUOff,
                                     shape: QWTensorShape([layout.selectBatch, layout.candCap], .i32))
        self.selCandU = candUVal
        if let loadedCoarse {
            let scratch = QWCoarsePoolIndex.Scratch(
                cScore: selCScore, uHist: selHist, candState: selCount,
                candPools: selCandM, candU: candUVal,
                maxBatchRows: Self.maxSelectBatchRows, clusterStride: maxBuckets, candCap: layout.candCap)
            self.coarsePipeline = QWCoarseSelectionPipeline(
                variant: .lsa, loaded: loadedCoarse, scratch: scratch, layerCount: nAttnLayers)
        } else {
            self.coarsePipeline = nil
        }
    }

    struct LayerOffsets {
        let wqOff: Int
        let wkOff: Int
        let kPendOff: Int
        let pooledOff: Int
        let coarsePooledOff: Int
        let centOff: Int
        let memOff: Int
        let sizeOff: Int
    }

    struct LayoutPlan {
        let layerOffsets: [LayerOffsets]
        let uniqueWeightIndices: [Int]
        let reuseOffsets: [(listOff: Int, countOff: Int)]
        let qIdxOff: Int
        let scoreOff: Int
        let scoreRows: Int
        let scoreCols: Int
        let listOff: Int
        let countOff: Int
        let selectBatch: Int
        let markStride: Int
        let selCountCols: Int
        let candCap: Int
        let mhCoarseCap: Int
        let mhFineCandCap: Int
        let mhHeadScoreCols: Int
        let mhScoreTilesX: Int
        let mhHeadScoresOff: Int
        let mhTGStatsOff: Int
        let mhHeadLSEOff: Int
        let mhFineCandIdxOff: Int
        let mhFineCandCountOff: Int
        let mhDummySinkOff: Int
        let selCScoreOff: Int
        let selHistOff: Int
        let selCountOff: Int
        let selMarksOff: Int
        let selCandMOff: Int
        let selCandUOff: Int
        let totalBytes: Int
    }

    static func buildLayoutPlan(
        inDim: Int, indexDim: Int, ringCap: Int,
        maxBlocks: Int, maxSuperblocks: Int, maxBuckets: Int,
        listStride: Int, maxPrefillChunk: Int, emeans: Bool,
        physicalLayers: [Int], reusePlan: QWLSALoopReusePlan,
        qIndexStride: Int? = nil, isMultiHeadDirect: Bool = false,
        qHeads: Int = 0, kvHeads: Int = 0, sliceDim: Int = 0,
        budgetBlocks: Int = QWLSAConfig.defaultBudget / QWLSAConfig.poolSize,
        usePolarSidecars: Bool = false,
        isLayerSlidingWindow: [Bool]? = nil
    ) -> LayoutPlan {
        let mhValid = isMultiHeadDirect && qHeads > 0 && kvHeads > 0 && sliceDim > 0
        let mhPolarValid = mhValid && usePolarSidecars && sliceDim >= 32 && sliceDim <= 256 && (sliceDim % 32) == 0
        let polarValid = !mhValid && usePolarSidecars && (indexDim == 64 || indexDim == 128)
        let polarSlab = QWPolarSlabLayout.alignedSlab(rows: maxBlocks, dim: indexDim, rowAlignment: 1, byteAlignment: 64)
        let resolvedQIdxStride = qIndexStride ?? (mhValid ? qHeads * sliceDim : indexDim)
        let pendingRowBytes = mhValid ? (kvHeads * sliceDim * 2) : (indexDim * 2)
        let pooledMetaBytes = mhValid ? ((kvHeads * (mhPolarValid ? 2 : 4) + 15) & ~15) : 0
        let pooledRowBytes = mhValid ? ((pooledMetaBytes + ((kvHeads * sliceDim) >> 1) + 15) & ~15) : (indexDim * 2)
        let pooledPlaneBytes = mhValid ? (maxBlocks * pooledRowBytes) : (polarValid ? polarSlab.totalBytes : (maxBlocks * indexDim * 2))
        let maxCoarseBlocks = max(1, maxBlocks / 4)
        let mhCoarseCap = min(4096, max(2048, budgetBlocks * 2))
        let mhFineCandCap = mhCoarseCap * 4
        let mhOneStageCap = max(mhFineCandCap, 16_384)
        let hasCoarseMH = mhValid && (!mhPolarValid || maxBlocks > mhOneStageCap)
        let oneStageMaxBlocks = min(maxBlocks, mhOneStageCap + 512)
        let mhHeadScoreCols = max(oneStageMaxBlocks, hasCoarseMH ? maxCoarseBlocks : 1)
        var cursor = 0
        func align256(_ x: Int) -> Int { (x + 255) & ~255 }
        func reserve(_ bytes: Int) -> Int {
            let off = cursor
            cursor = align256(cursor + max(256, bytes))
            return off
        }
        var swaStubOff: Int? = nil
        var physWeightOffs: [Int: (wqOff: Int, wkOff: Int)] = [:]
        var uniqueWeightIndices: [Int] = []
        var layerOffsets = Array(repeating: LayerOffsets(
            wqOff: 0, wkOff: 0, kPendOff: 0, pooledOff: 0, coarsePooledOff: 0, centOff: 0, memOff: 0, sizeOff: 0
        ), count: physicalLayers.count)
        for (i, physLayer) in physicalLayers.enumerated() {
            if let sw = isLayerSlidingWindow, i < sw.count, sw[i] {
                let stub = swaStubOff ?? { let s = reserve(256); swaStubOff = s; return s }()
                layerOffsets[i] = LayerOffsets(
                    wqOff: stub, wkOff: stub, kPendOff: stub, pooledOff: stub,
                    coarsePooledOff: stub, centOff: stub, memOff: stub, sizeOff: stub)
                continue
            }
            let leader = reusePlan.sourceForFullAttnLayer[i]
            if leader != i, !(isLayerSlidingWindow != nil && leader < isLayerSlidingWindow!.count && isLayerSlidingWindow![leader]) {
                layerOffsets[i] = layerOffsets[leader]
                continue
            }
            let wPair: (wqOff: Int, wkOff: Int)
            if let existing = physWeightOffs[physLayer] {
                wPair = existing
            } else {
                let wBytes = mhValid ? 256 : (indexDim * inDim * 2)
                wPair = (wqOff: reserve(wBytes), wkOff: reserve(wBytes))
                physWeightOffs[physLayer] = wPair
                uniqueWeightIndices.append(i)
            }
            layerOffsets[i] = LayerOffsets(
                wqOff: wPair.wqOff, wkOff: wPair.wkOff,
                kPendOff: reserve(ringCap * pendingRowBytes),
                pooledOff: reserve(pooledPlaneBytes),
                coarsePooledOff: reserve(hasCoarseMH ? (maxCoarseBlocks * pooledRowBytes) : 256),
                centOff: reserve(isMultiHeadDirect ? 256 : maxBuckets * indexDim * 2),
                memOff: reserve(isMultiHeadDirect ? 256 : (emeans ? maxSuperblocks * 2048 : maxBuckets * 4)),
                sizeOff: reserve(isMultiHeadDirect ? 256 : (emeans ? maxBuckets * 4 : maxBuckets))
            )
        }
        var reuseOffsets: [(listOff: Int, countOff: Int)] = []
        reuseOffsets.reserveCapacity(reusePlan.reuseSlotCount)
        for _ in 0..<reusePlan.reuseSlotCount {
            reuseOffsets.append((
                listOff: reserve(maxPrefillChunk * listStride * 4),
                countOff: reserve(maxPrefillChunk * 4)
            ))
        }
        let selectBatch = mhValid
            ? min(maxPrefillChunk, Self.maxMHSelectBatchRows)
            : min(maxPrefillChunk, Self.maxSelectBatchRows)
        let qIdxOff = reserve(maxPrefillChunk * resolvedQIdxStride * 2)
        let scoreRows = emeans ? 1 : selectBatch
        let scoreCols = emeans ? 64 : (mhValid ? mhHeadScoreCols : maxBlocks)
        let scoreOff = reserve(scoreRows * scoreCols * 4)
        let mhScoreTilesX = max(1, (mhHeadScoreCols + 255) / 256)
        let mhHeadScoresOff = reserve(mhValid ? (selectBatch * mhHeadScoreCols * qHeads * 2) : 256)
        let mhTGStatsOff = reserve(mhValid ? (selectBatch * qHeads * mhScoreTilesX * 8) : 256)
        let mhHeadLSEOff = reserve(mhValid ? (selectBatch * qHeads * 4) : 256)
        let mhFineCandIdxOff = reserve(mhValid ? (selectBatch * mhFineCandCap * 4) : 256)
        let mhFineCandCountOff = reserve(mhValid ? (selectBatch * 4) : 256)
        let mhDummySinkOff = reserve(256)
        let listOff = reserve(maxPrefillChunk * listStride * 4)
        let countOff = reserve(maxPrefillChunk * 4)
        let markStride = emeans ? 1 : ((maxBlocks + 31) / 32)
        let candCap = Self.selectCandidateCap
        let selCScoreOff = reserve(isMultiHeadDirect ? 256 : selectBatch * maxBuckets * 4)
        let selHistOff = reserve(selectBatch * 512 * 4)
        let selCountCols = emeans ? 2 : 1
        let selCountOff = reserve(selectBatch * selCountCols * 4)
        let selMarksOff = reserve(isMultiHeadDirect ? 256 : selectBatch * markStride * 4)
        let selCandMOff = reserve(selectBatch * candCap * 4)
        let selCandUOff = reserve(selectBatch * candCap * 4)
        return LayoutPlan(
            layerOffsets: layerOffsets, uniqueWeightIndices: uniqueWeightIndices,
            reuseOffsets: reuseOffsets, qIdxOff: qIdxOff, scoreOff: scoreOff,
            scoreRows: scoreRows, scoreCols: scoreCols, listOff: listOff, countOff: countOff,
            selectBatch: selectBatch, markStride: markStride, selCountCols: selCountCols,
            candCap: candCap, mhCoarseCap: mhCoarseCap, mhFineCandCap: mhFineCandCap,
            mhHeadScoreCols: mhHeadScoreCols, mhScoreTilesX: mhScoreTilesX,
            mhHeadScoresOff: mhHeadScoresOff, mhTGStatsOff: mhTGStatsOff, mhHeadLSEOff: mhHeadLSEOff,
            mhFineCandIdxOff: mhFineCandIdxOff, mhFineCandCountOff: mhFineCandCountOff,
            mhDummySinkOff: mhDummySinkOff,
            selCScoreOff: selCScoreOff, selHistOff: selHistOff,
            selCountOff: selCountOff, selMarksOff: selMarksOff,
            selCandMOff: selCandMOff, selCandUOff: selCandUOff,
            totalBytes: max(4096, cursor)
        )
    }

    /// True when `fullAttnLayer` reuses its leader's LSA block list instead of indexing/selecting.
    public func isSelectionFollower(fullAttnLayer: Int) -> Bool {
        guard fullAttnLayer >= 0, fullAttnLayer < loopReusePlan.isFollower.count else { return false }
        return loopReusePlan.isFollower[fullAttnLayer]
    }

    /// Leader `fullAttnLayer` index whose LSA state and block selections serve `fullAttnLayer`.
    public func selectionSourceLayer(forFullAttnLayer fullAttnLayer: Int) -> Int {
        guard fullAttnLayer >= 0, fullAttnLayer < loopReusePlan.sourceForFullAttnLayer.count else {
            return fullAttnLayer
        }
        return loopReusePlan.sourceForFullAttnLayer[fullAttnLayer]
    }

    /// Selected block list tensor to bind for `fullAttnLayer` (leader cache if shared, else scratch).
    public func blockList(forFullAttnLayer fullAttnLayer: Int) -> QWTensorValue {
        let src = selectionSourceLayer(forFullAttnLayer: fullAttnLayer)
        if let slot = loopReusePlan.reuseCacheSlotForLeader[src], slot < reuseBlockLists.count {
            return reuseBlockLists[slot]
        }
        return blockListScratch
    }

    /// Selected block count tensor to bind for `fullAttnLayer` (leader cache if shared, else scratch).
    public func blockCount(forFullAttnLayer fullAttnLayer: Int) -> QWTensorValue {
        let src = selectionSourceLayer(forFullAttnLayer: fullAttnLayer)
        if let slot = loopReusePlan.reuseCacheSlotForLeader[src], slot < reuseBlockCounts.count {
            return reuseBlockCounts[slot]
        }
        return blockCountScratch
    }

    /// Effective sparse token budget for the active sequence length (never exceeds load-time scratch).
    public func effectiveBudget(forSequenceLength sequenceLength: Int) -> Int {
        config.effectiveBudget(forSequenceLength: sequenceLength)
    }

    /// Effective sparse 4-token block budget for the active sequence length.
    public func effectiveBudgetBlocks(forSequenceLength sequenceLength: Int) -> Int {
        config.effectiveBudgetBlocks(forSequenceLength: sequenceLength)
    }

    /// Hardware + model roofline descriptor derived from `geometry`, `loopReusePlan`, and `hal.caps`.
    public func rooflineSpec(kvBits: Int) -> QWLSARooflineSpec {
        var nonSWLayers = 0
        var nonSWLeaders = 0
        for i in 0..<layers.count {
            let isSW = i < isLayerSlidingWindow.count && isLayerSlidingWindow[i]
            if !isSW {
                nonSWLayers += 1
                if !isSelectionFollower(fullAttnLayer: i) { nonSWLeaders += 1 }
            }
        }
        let loopReuse = nonSWLeaders > 0 ? max(1.0, Double(nonSWLayers) / Double(nonSWLeaders)) : 1.0
        return QWLSARooflineSpec(
            qHeads: geometry.qHeads,
            kvHeads: geometry.kvHeads,
            headDim: geometry.headDim,
            kvBitsPerElement: kvBits,
            isMultiHeadDirect: isMultiHeadDirect,
            usesPolarKeys: mzfMode.usesPolarSidecars,
            indexDim: indexDim,
            sliceDim: sliceDim,
            loopReuseCount: loopReuse,
            hardware: QWLSARooflineHardware(caps: hal.caps)
        )
    }

    /// Context threshold above which sparse LSA prefill beats dense prefill for `kvBits` and chunk `rows`.
    public func prefillSparseThreshold(
        kvBits: Int,
        rows: Int = 2048,
        usesNAX: Bool = true,
        sequenceLength: Int? = nil,
        useOnlineKappa: Bool = false
    ) -> Int {
        let key = QWLSARooflineCalibrator.Key(phase: .prefill, kvBits: kvBits, rows: rows)
        let kappa = useOnlineKappa ? rooflineCalibrator.kappa(for: key) : 1.0
        return config.rooflineSparseThreshold(
            phase: .prefill(rows: rows, usesNAX: usesNAX),
            spec: rooflineSpec(kvBits: kvBits),
            sequenceLength: sequenceLength ?? maxContext,
            kappa: kappa
        )
    }

    /// Context threshold above which sparse LSA decode beats coalesced dense Split-KV decode for `kvBits`.
    public func decodeSparseThreshold(
        kvBits: Int,
        sequenceLength: Int? = nil,
        useOnlineKappa: Bool = false
    ) -> Int {
        let key = QWLSARooflineCalibrator.Key(phase: .decode, kvBits: kvBits, rows: 1)
        let kappa = useOnlineKappa ? rooflineCalibrator.kappa(for: key) : 1.0
        return config.rooflineSparseThreshold(
            phase: .decode,
            spec: rooflineSpec(kvBits: kvBits),
            sequenceLength: sequenceLength ?? maxContext,
            kappa: kappa
        )
    }

    /// Context threshold above which sparse batched verify beats dense verify (`verifyNAX` or shared-prefix).
    public func verifySparseThreshold(
        activeRows: Int,
        supportsVerifyNAX: Bool,
        kvBits: Int,
        hasTiledSparseVerify: Bool = false,
        sequenceLength: Int? = nil,
        useOnlineKappa: Bool = false
    ) -> Int {
        let minRows = QWAttnDecode.denseVerifyNAXMinRows(gqaRatio: geometry.gqaRatio)
        let usesDenseNAX = supportsVerifyNAX && (minRows...16).contains(activeRows)
        let usesTiledSparse = hasTiledSparseVerify && (QWAttnDecode.verifyNAXMinRows...16).contains(activeRows)
        let key = QWLSARooflineCalibrator.Key(phase: .verify, kvBits: kvBits, rows: activeRows)
        let kappa = useOnlineKappa ? rooflineCalibrator.kappa(for: key) : 1.0
        return config.rooflineSparseThreshold(
            phase: .verify(rows: activeRows, usesDenseNAX: usesDenseNAX, usesTiledSparse: usesTiledSparse),
            spec: rooflineSpec(kvBits: kvBits),
            sequenceLength: sequenceLength ?? maxContext,
            kappa: kappa
        )
    }

    /// Records a completed non-deterministic GPU step to self-calibrate the roofline `kappa` safeguard.
    public func observeRooflineStep(
        phase: QWLSARooflineCalibrator.PhaseBucket,
        kvBits: Int,
        effectiveLength: Int,
        threshold: Int,
        wasSparse: Bool,
        gpuSeconds: Double,
        rows: Int
    ) {
        guard rows > 0, gpuSeconds.isFinite, gpuSeconds > 0 else { return }
        _ = rooflineCalibrator.observe(
            key: QWLSARooflineCalibrator.Key(phase: phase, kvBits: kvBits, rows: rows),
            effectiveLength: effectiveLength,
            threshold: threshold,
            wasSparse: wasSparse,
            gpuSecondsPerRow: gpuSeconds / Double(rows)
        )
    }
}
