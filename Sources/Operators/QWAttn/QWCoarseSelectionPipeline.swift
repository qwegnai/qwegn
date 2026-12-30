// QWCoarseSelectionPipeline.swift — Shared e-means coarse cluster-update and batched selection pipeline.
import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWGEMM

/// Shared e-means coarse indexing pipelines, CSR/scratch builders, watermark
/// state, and batched selection encoding for LSA, HCA, and MLA attention operators.
final class QWCoarseSelectionPipeline: @unchecked Sendable {
    enum Variant {
        case lsa
        case mla

        var scoreCoarseKernel: String {
            switch self {
            case .lsa: return "qwg_emeans_lsa_score_coarse"
            case .mla: return "qwg_emeans_mla_score_coarse"
            }
        }

        var scoreCandsKernel: String {
            switch self {
            case .lsa: return "qwg_emeans_lsa_score_cands"
            case .mla: return "qwg_emeans_mla_score_cands"
            }
        }

        var flatFallbackKernel: String {
            switch self {
            case .lsa: return "qwg_emeans_lsa_flat_fallback"
            case .mla: return "qwg_emeans_mla_flat_fallback"
            }
        }
    }

    typealias EmeansPSOTuple = (
        scoreCoarse: any MTLComputePipelineState,
        scoreCands: any MTLComputePipelineState,
        flatFallback: any MTLComputePipelineState
    )

    struct LoadedPipelines: @unchecked Sendable {
        let coarse: QWCoarsePoolIndex.Pipelines
        let emeans: EmeansPSOTuple
        let scoreCoarseNAX: (any MTLComputePipelineState)?
        let scoreCandsNAX: (any MTLComputePipelineState)?
        let scoreCoarseMMA: (any MTLComputePipelineState)?
        let scoreCandsMMA: (any MTLComputePipelineState)?

        static func load(hal: QWHal, variant: Variant) throws -> LoadedPipelines {
            let loadMLANAX = (variant == .mla) && hal.caps.isMetal4TensorCapable
                && ProcessInfo.processInfo.environment["QW_MLA_ATTN_NAX"] != "0"
            let loadLSANAX = (variant == .lsa) && hal.caps.isMetal4TensorCapable
                && ProcessInfo.processInfo.environment["QW_LSA_NAX"] != "0"
            let loadLSAMMA = (variant == .lsa) && !hal.caps.isMetal4TensorCapable
                && hal.caps.supportsSimdgroupMMA
            return LoadedPipelines(
                coarse: try QWCoarsePoolIndex.Pipelines(hal: hal),
                emeans: (
                    try hal.pipeline(variant.scoreCoarseKernel),
                    try hal.pipeline(variant.scoreCandsKernel),
                    try hal.pipeline(variant.flatFallbackKernel)
                ),
                scoreCoarseNAX: loadMLANAX
                    ? try hal.pipeline("qwg_emeans_mla_score_coarse_nax")
                    : (loadLSANAX ? try hal.pipeline("qwg_emeans_lsa_score_coarse_nax") : nil),
                scoreCandsNAX: loadMLANAX
                    ? try hal.pipeline("qwg_emeans_mla_score_cands_nax")
                    : (loadLSANAX ? try hal.pipeline("qwg_emeans_lsa_score_cands_nax") : nil),
                scoreCoarseMMA: loadLSAMMA ? try hal.pipeline("qwg_emeans_lsa_score_coarse_mma") : nil,
                scoreCandsMMA: loadLSAMMA ? try hal.pipeline("qwg_emeans_lsa_score_cands_mma") : nil
            )
        }
    }

    struct CSROffsets {
        let cCent: Int
        let cMem: Int
        let cSpan: Int

        static func reserve(
            enabled: Bool,
            maxMacros: Int,
            indexDim: Int,
            reserve: (Int) -> Int
        ) -> CSROffsets {
            guard enabled else { return CSROffsets(cCent: 0, cMem: 0, cSpan: 0) }
            let csrSizes = QWCoarsePoolIndex.csrBytesPerMacro(indexDim: indexDim)
            return CSROffsets(
                cCent: reserve(maxMacros * csrSizes.centroids),
                cMem: reserve(maxMacros * csrSizes.members),
                cSpan: reserve(maxMacros * csrSizes.spans)
            )
        }

        func makeLayerCSR(
            region: QWMRegion,
            maxMacros: Int,
            indexDim: Int
        ) -> QWCoarsePoolIndex.LayerCSR {
            let maxClusters = maxMacros * QWCoarsePoolIndex.clustersPerMacro
            return QWCoarsePoolIndex.LayerCSR(
                centroids: QWTensorValue(region: region, offset: cCent,
                                         shape: QWTensorShape([maxClusters, indexDim], .f16)),
                memberPools: QWTensorValue(region: region, offset: cMem,
                                           shape: QWTensorShape([maxMacros * 512], .i32)),
                clusterSpans: QWTensorValue(region: region, offset: cSpan,
                                            shape: QWTensorShape([maxClusters], .i32)),
                maxMacros: maxMacros
            )
        }
    }

    struct ScratchOffsets {
        let cScore: Int
        let uHist: Int
        let candState: Int
        let candPools: Int
        let candU: Int

        static func reserve(
            enabled: Bool,
            maxBatchRows: Int,
            maxClusters: Int,
            candCap: Int,
            reserve: (Int) -> Int
        ) -> ScratchOffsets {
            guard enabled else {
                return ScratchOffsets(cScore: 0, uHist: 0, candState: 0, candPools: 0, candU: 0)
            }
            let sizes = QWCoarsePoolIndex.scratchByteSizes(
                maxBatchRows: maxBatchRows, maxClusters: maxClusters, candCap: candCap)
            return ScratchOffsets(
                cScore: reserve(sizes.cScore),
                uHist: reserve(sizes.uHist),
                candState: reserve(sizes.candState),
                candPools: reserve(sizes.candPools),
                candU: reserve(sizes.candU)
            )
        }

        func makeScratch(
            region: QWMRegion,
            maxBatchRows: Int,
            maxClusters: Int,
            candCap: Int
        ) -> QWCoarsePoolIndex.Scratch {
            QWCoarsePoolIndex.Scratch(
                cScore: QWTensorValue(region: region, offset: cScore,
                                      shape: QWTensorShape([maxBatchRows, maxClusters], .i32)),
                uHist: QWTensorValue(region: region, offset: uHist,
                                     shape: QWTensorShape([maxBatchRows, 512], .i32)),
                candState: QWTensorValue(region: region, offset: candState,
                                         shape: QWTensorShape([maxBatchRows * 2], .i32)),
                candPools: QWTensorValue(region: region, offset: candPools,
                                         shape: QWTensorShape([maxBatchRows, candCap], .i32)),
                candU: QWTensorValue(region: region, offset: candU,
                                     shape: QWTensorShape([maxBatchRows, candCap], .i32)),
                maxBatchRows: maxBatchRows,
                clusterStride: maxClusters,
                candCap: candCap
            )
        }
    }

    let variant: Variant
    let loaded: LoadedPipelines
    let scratch: QWCoarsePoolIndex.Scratch
    var watermarks: [Int]

    var pipelines: QWCoarsePoolIndex.Pipelines { loaded.coarse }

    init(
        variant: Variant,
        loaded: LoadedPipelines,
        scratch: QWCoarsePoolIndex.Scratch,
        layerCount: Int
    ) {
        self.variant = variant
        self.loaded = loaded
        self.scratch = scratch
        self.watermarks = Array(repeating: 0, count: layerCount)
    }

    func resetWatermarks() {
        for i in watermarks.indices { watermarks[i] = 0 }
    }

    func setWatermarks(_ macroCount: Int) {
        let clamped = max(0, macroCount)
        for i in watermarks.indices { watermarks[i] = clamped }
    }

    func truncatePosition(_ validPosition: Int, poolShift: Int) {
        let maxMacro = max(0, validPosition) / QWCoarsePoolIndex.macroChunkTokens(poolShift: poolShift)
        for i in watermarks.indices where watermarks[i] > maxMacro {
            watermarks[i] = maxMacro
        }
    }

    func clampWatermark(layerIndex: Int, pos0: Int, poolShift: Int = 2) {
        guard layerIndex >= 0, layerIndex < watermarks.count else { return }
        let curMacro = max(0, pos0) / QWCoarsePoolIndex.macroChunkTokens(poolShift: poolShift)
        if curMacro < watermarks[layerIndex] {
            watermarks[layerIndex] = curMacro
        }
    }

    /// Lazily clusters `[watermarks[layerIndex] ..< targetMacros)` on demand when coarse pruning activates.
    func ensureClustersUpToDate(
        _ enc: any MTLComputeCommandEncoder,
        pooledKeys: QWTensorValue,
        csr: QWCoarsePoolIndex.LayerCSR,
        layerIndex: Int,
        targetMacros: Int,
        indexDim: Int,
        polarRmsByteOff: Int = 0,
        postBarrier: Bool = false
    ) {
        guard layerIndex >= 0, layerIndex < watermarks.count else { return }
        let clampedTarget = min(csr.maxMacros, max(0, targetMacros))
        let prevMacros = watermarks[layerIndex]
        guard clampedTarget > prevMacros else { return }
        QWCoarsePoolIndex.barrierIfConcurrent(enc)
        QWCoarsePoolIndex.encodeClusterMacros(
            enc, pso: pipelines.cluster1024, widePso: pipelines.cluster1024Wide,
            pooledKeys: pooledKeys, csr: csr, startMacro: prevMacros,
            numMacros: clampedTarget - prevMacros, indexDim: indexDim,
            polarRmsByteOff: polarRmsByteOff)
        if postBarrier {
            QWCoarsePoolIndex.barrierIfConcurrent(enc)
        }
        watermarks[layerIndex] = clampedTarget
    }

    /// Incrementally updates e-means coarse clusters whenever newly written tokens
    /// cross 4096-token macro boundaries; rewinds automatically on speculative rollback.
    func updateClusters(
        _ enc: any MTLComputeCommandEncoder,
        pooledKeys: QWTensorValue,
        csr: QWCoarsePoolIndex.LayerCSR,
        layerIndex: Int,
        pos0: Int,
        rows: Int,
        indexDim: Int,
        poolShift: Int = 2,
        polarRmsByteOff: Int = 0,
        postBarrier: Bool = false
    ) {
        guard layerIndex >= 0, layerIndex < watermarks.count else { return }
        let chunkTok = QWCoarsePoolIndex.macroChunkTokens(poolShift: poolShift)
        let curMacro = pos0 / chunkTok
        if curMacro < watermarks[layerIndex] {
            watermarks[layerIndex] = curMacro
        }
        let targetMacros = min(csr.maxMacros, (pos0 + rows) / chunkTok)
        let prevMacros = watermarks[layerIndex]
        guard targetMacros > prevMacros else { return }
        QWCoarsePoolIndex.barrierIfConcurrent(enc)
        QWCoarsePoolIndex.encodeClusterMacros(
            enc, pso: pipelines.cluster1024, widePso: pipelines.cluster1024Wide,
            pooledKeys: pooledKeys, csr: csr, startMacro: prevMacros,
            numMacros: targetMacros - prevMacros, indexDim: indexDim,
            polarRmsByteOff: polarRmsByteOff)
        if postBarrier {
            QWCoarsePoolIndex.barrierIfConcurrent(enc)
        }
        watermarks[layerIndex] = targetMacros
    }

    func encodeDenseFinalize(
        _ enc: any MTLComputeCommandEncoder,
        blockList: QWTensorValue,
        blockCount: QWTensorValue,
        params: inout QWCoarsePoolIndex.SelectParams,
        batchUnits: Int
    ) {
        let plen = MemoryLayout<QWCoarsePoolIndex.SelectParams>.stride
        enc.setComputePipelineState(pipelines.finalize)
        blockList.bind(enc, index: 0)
        blockCount.bind(enc, index: 1)
        scratch.uHist.bind(enc, index: 2)
        scratch.candState.bind(enc, index: 3)
        scratch.candPools.bind(enc, index: 4)
        scratch.candU.bind(enc, index: 5)
        enc.setBytes(&params, length: plen, index: 6)
        enc.dispatchThreadgroups(
            MTLSize(width: batchUnits, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// Dispatches optional coarse-cluster pruning followed by histogram/collect/score/finalize
    /// (or flat exact fallback when below the pruning threshold).
    func encodeSelection(
        _ enc: any MTLComputeCommandEncoder,
        query: QWTensorValue,
        idxWeights: QWTensorValue? = nil,
        pooledKeys: QWTensorValue,
        csr: QWCoarsePoolIndex.LayerCSR,
        blockList: QWTensorValue,
        blockCount: QWTensorValue,
        params: inout QWCoarsePoolIndex.SelectParams,
        batchUnits: Int,
        numClusters: Int,
        middleEnd: Int,
        shouldPrune: Bool,
        postBarrier: Bool = false,
        zonoQ: QWTensorValue? = nil,
        zonoW: QWTensorValue? = nil,
        beforeFinalize: ((any MTLComputeCommandEncoder, Int, inout QWCoarsePoolIndex.SelectParams) -> Void)? = nil
    ) {
        precondition((variant == .mla) == (idxWeights != nil),
                     "QWCoarseSelectionPipeline: MLA variant requires idxWeights")
        let tpg256 = MTLSize(width: 256, height: 1, depth: 1)
        let tpg128 = MTLSize(width: 128, height: 1, depth: 1)
        let plen = MemoryLayout<QWCoarsePoolIndex.SelectParams>.stride
        let emeans = loaded.emeans
        let baseIdx = idxWeights != nil ? 1 : 0
        let tile = (variant == .mla) ? 64 : 256
        let rawLSADim = Int(params.indexDim & 0x1FF)
        let canLSATiled = (variant == .lsa) && batchUnits >= 2 && (rawLSADim == 64 || rawLSADim == 128)
        let canMLANAX = (variant == .mla) && params.indexDim == 128
            && (params.idxHeads == 8 || params.idxHeads == 16 || params.idxHeads == 32 || params.idxHeads == 64)
        if shouldPrune && numClusters > 0 {
            let isDirect8 = (params.idxHeads == 8 && zonoQ == nil)
            let useZono = (zonoQ != nil && zonoW != nil) || isDirect8
            let useCoarseNAX = canMLANAX && (batchUnits >= 2 || isDirect8 || (useZono && params.idxHeads >= 64))
            if useCoarseNAX, let coarseNAX = loaded.scoreCoarseNAX {
                var coarsePrm = params
                if useZono { coarsePrm.flags |= 0x40 }
                if isDirect8 { coarsePrm.flags |= 0x80 }
                enc.setComputePipelineState(coarseNAX)
                ((zonoQ != nil && zonoW != nil) ? zonoQ! : query).bind(enc, index: 0)
                ((zonoQ != nil && zonoW != nil) ? zonoW! : idxWeights!).bind(enc, index: 1)
                csr.centroids.bind(enc, index: 2)
                csr.clusterSpans.bind(enc, index: 3)
                scratch.cScore.bind(enc, index: 4)
                scratch.uHist.bind(enc, index: 5)
                enc.setBytes(&coarsePrm, length: plen, index: 6)
                enc.dispatchThreadgroups(
                    MTLSize(width: (numClusters + 63) / 64, height: (batchUnits + 7) / 8, depth: 1),
                    threadsPerThreadgroup: tpg128)
            } else if canLSATiled, let lsaCoarseNAX = loaded.scoreCoarseNAX {
                enc.setComputePipelineState(lsaCoarseNAX)
                query.bind(enc, index: 0)
                csr.centroids.bind(enc, index: 1)
                csr.clusterSpans.bind(enc, index: 2)
                scratch.cScore.bind(enc, index: 3)
                scratch.uHist.bind(enc, index: 4)
                enc.setBytes(&params, length: plen, index: 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: (numClusters + 127) / 128, height: (batchUnits + 15) / 16, depth: 1),
                    threadsPerThreadgroup: tpg128)
            } else if canLSATiled, let lsaCoarseMMA = loaded.scoreCoarseMMA {
                enc.setComputePipelineState(lsaCoarseMMA)
                query.bind(enc, index: 0)
                csr.centroids.bind(enc, index: 1)
                csr.clusterSpans.bind(enc, index: 2)
                scratch.cScore.bind(enc, index: 3)
                scratch.uHist.bind(enc, index: 4)
                enc.setBytes(&params, length: plen, index: 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: (numClusters + 31) / 32, height: (batchUnits + 7) / 8, depth: 1),
                    threadsPerThreadgroup: tpg128)
            } else {
                enc.setComputePipelineState(emeans.scoreCoarse)
                query.bind(enc, index: 0)
                if let idxWeights { idxWeights.bind(enc, index: 1) }
                csr.centroids.bind(enc, index: baseIdx + 1)
                csr.clusterSpans.bind(enc, index: baseIdx + 2)
                scratch.cScore.bind(enc, index: baseIdx + 3)
                scratch.uHist.bind(enc, index: baseIdx + 4)
                enc.setBytes(&params, length: plen, index: baseIdx + 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: (numClusters + tile - 1) / tile, height: batchUnits, depth: 1),
                    threadsPerThreadgroup: tpg256)
            }
        }
        QWCoarsePoolIndex.encodeHistCollectScoreFinalize(
            enc, pipelines: pipelines, csr: csr, scratch: scratch,
            blockList: blockList, blockCount: blockCount, params: &params,
            numClusters: shouldPrune ? numClusters : 0, maxMiddlePools: middleEnd,
            encodeScoreCands: { enc, maxCand, prm in
                let useMLACandsNAX = canMLANAX && loaded.scoreCandsNAX != nil
                let canLSAFlatTiled = canLSATiled && prm.probeClusters == 0
                if useMLACandsNAX, let candsNAX = loaded.scoreCandsNAX {
                    enc.setComputePipelineState(candsNAX)
                    query.bind(enc, index: 0)
                    if let idxWeights { idxWeights.bind(enc, index: 1) }
                    pooledKeys.bind(enc, index: baseIdx + 1)
                    scratch.candState.bind(enc, index: baseIdx + 2)
                    scratch.candPools.bind(enc, index: baseIdx + 3)
                    scratch.candU.bind(enc, index: baseIdx + 4)
                    enc.setBytes(&prm, length: plen, index: baseIdx + 5)
                    enc.dispatchThreadgroups(
                        MTLSize(width: (maxCand + tile - 1) / tile, height: batchUnits, depth: 1),
                        threadsPerThreadgroup: tpg128)
                } else if canLSAFlatTiled, let lsaCandsNAX = loaded.scoreCandsNAX {
                    enc.setComputePipelineState(lsaCandsNAX)
                    query.bind(enc, index: 0)
                    pooledKeys.bind(enc, index: 1)
                    scratch.candState.bind(enc, index: 2)
                    scratch.candPools.bind(enc, index: 3)
                    scratch.candU.bind(enc, index: 4)
                    enc.setBytes(&prm, length: plen, index: 5)
                    enc.dispatchThreadgroups(
                        MTLSize(width: (maxCand + 127) / 128, height: (batchUnits + 15) / 16, depth: 1),
                        threadsPerThreadgroup: tpg128)
                } else if canLSAFlatTiled, let lsaCandsMMA = loaded.scoreCandsMMA {
                    enc.setComputePipelineState(lsaCandsMMA)
                    query.bind(enc, index: 0)
                    pooledKeys.bind(enc, index: 1)
                    scratch.candState.bind(enc, index: 2)
                    scratch.candPools.bind(enc, index: 3)
                    scratch.candU.bind(enc, index: 4)
                    enc.setBytes(&prm, length: plen, index: 5)
                    enc.dispatchThreadgroups(
                        MTLSize(width: (maxCand + 31) / 32, height: (batchUnits + 7) / 8, depth: 1),
                        threadsPerThreadgroup: tpg128)
                } else {
                    enc.setComputePipelineState(emeans.scoreCands)
                    query.bind(enc, index: 0)
                    if let idxWeights { idxWeights.bind(enc, index: 1) }
                    pooledKeys.bind(enc, index: baseIdx + 1)
                    scratch.candState.bind(enc, index: baseIdx + 2)
                    scratch.candPools.bind(enc, index: baseIdx + 3)
                    scratch.candU.bind(enc, index: baseIdx + 4)
                    enc.setBytes(&prm, length: plen, index: baseIdx + 5)
                    enc.dispatchThreadgroups(
                        MTLSize(width: (maxCand + tile - 1) / tile, height: batchUnits, depth: 1),
                        threadsPerThreadgroup: tpg256)
                }
            },
            encodeFlatFallback: { enc, prm in
                enc.setComputePipelineState(emeans.flatFallback)
                query.bind(enc, index: 0)
                if let idxWeights { idxWeights.bind(enc, index: 1) }
                pooledKeys.bind(enc, index: baseIdx + 1)
                scratch.candState.bind(enc, index: baseIdx + 2)
                blockList.bind(enc, index: baseIdx + 3)
                blockCount.bind(enc, index: baseIdx + 4)
                enc.setBytes(&prm, length: plen, index: baseIdx + 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: batchUnits, height: 1, depth: 1),
                    threadsPerThreadgroup: tpg256)
            },
            beforeFinalize: beforeFinalize
        )
        if postBarrier {
            QWCoarsePoolIndex.barrierIfConcurrent(enc)
        }
    }
}
