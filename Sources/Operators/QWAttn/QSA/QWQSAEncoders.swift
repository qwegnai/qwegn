// QWQSAEncoders.swift — Layer-4 QSA attention dispatch encoders (`Sources/QWMetal/qwattn_sparse.metal`).
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL

private enum QWQSAEnvironmentToggles {
    static let qsaMatEnabled = ProcessInfo.processInfo.environment["QW_FN_QSA_MAT"] != "0"
    static let qsaNaxEnabled = ProcessInfo.processInfo.environment["QW_FN_QSA_NAX"] != "0"
}

/// Canonical Layer-4 Metal encoders for Query-Sparse Attention (QSA) indexing, selection, and gated attention.
public enum QWQSAEncoders {
    /// Indexer q/k prep from the grouped projection output: q heads RMSNorm + partial RoPE; raw k copied.
    public static func encodeIndexPrep(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                       src: QWTensorValue, iqNorm: QWTensorValue, cos: QWTensorValue,
                                       sin: QWTensorValue, idxQ: QWTensorValue, idxK: QWTensorValue,
                                       rows: Int, rowStride: Int, iqOff: Int, ikOff: Int) throws {
        let idxH = hal.geometry.indexerHeads > 0 ? hal.geometry.indexerHeads : 4
        let idxD = hal.geometry.indexerHeadDim > 0 ? hal.geometry.indexerHeadDim : 128
        let prepPso = try hal.pipeline("qwg_index_prep")
        guard idxD > 0 && idxD <= 256 && idxD % 32 == 0 && idxH * idxD <= 4096
                && idxD <= prepPso.effectiveMaxThreadsPerThreadgroup(simulatedMax: hal.caps.threadsPerTG) else {
            throw QWQSAError.unsupportedGeometry("index_prep idxH=\(idxH) idxD=\(idxD) exceeds kernel limits")
        }
        enc.setComputePipelineState(prepPso)
        enc.bindTensors(src, iqNorm, cos, sin, idxQ, idxK, startIndex: 0)
        enc.setUInt32s(rows, rowStride, iqOff, ikOff, startIndex: 6)
        enc.dispatchCheckedThreadgroups(MTLSize(width: rows * (idxH + 1), height: 1, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: idxD, height: 1, depth: 1),
                                        pipeline: prepPso, simulatedMax: hal.caps.threadsPerTG)
    }

    /// Pooled block keys: mean of `compress` raw keys, RMSNorm, RoPE at the block start. One TG per block.
    public static func encodeIndexPool(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                       idxK: QWTensorValue, ikNorm: QWTensorValue, bcos: QWTensorValue,
                                       bsin: QWTensorValue, pooled: QWTensorValue,
                                       blocks: Int, compress: Int) throws {
        let idxD = hal.geometry.indexerHeadDim > 0 ? hal.geometry.indexerHeadDim : 128
        let poolPso = try hal.pipeline("qwg_index_pool")
        guard idxD > 0 && idxD <= 256 && idxD % 32 == 0
                && idxD <= poolPso.effectiveMaxThreadsPerThreadgroup(simulatedMax: hal.caps.threadsPerTG) else {
            throw QWQSAError.unsupportedGeometry("index_pool idxD=\(idxD) unsupported")
        }
        enc.setComputePipelineState(poolPso)
        enc.bindTensors(idxK, ikNorm, bcos, bsin, pooled, startIndex: 0)
        enc.setUInt32s(compress, startIndex: 5)
        enc.dispatchCheckedThreadgroups(MTLSize(width: blocks, height: 1, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: idxD, height: 1, depth: 1),
                                        pipeline: poolPso, simulatedMax: hal.caps.threadsPerTG)
    }

    /// Dynamic Ward clustering over newly completed 512-token (128-pooled-block) superblocks.
    public static func encodeLSAWardCluster(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                            pooled: QWTensorValue,
                                            clusters: QWQSACacheState.LSAClusterState,
                                            startSuperblock: Int, numSuperblocks: Int,
                                            indexDim: Int) throws {
        guard numSuperblocks > 0 else { return }
        enc.setComputePipelineState(try hal.pipeline("qwg_lsa_ward_cluster_512"))
        enc.bindTensors(pooled, clusters.centroids, clusters.bucketMembers, clusters.bucketSizes, startIndex: 0)
        enc.setUInt32s(startSuperblock, numSuperblocks, indexDim, startIndex: 4)
        enc.dispatchThreadgroups(MTLSize(width: numSuperblocks, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    /// Clusters any newly completed chunks (`4096`-token `e-means` CSR or `512`-token Ward superblocks)
    /// across `[pos0 ..< pos0 + count)`. When `deferEmeans` is true, `e-means` clustering defers until prune.
    @discardableResult
    public static func encodeLSAClusterRange(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                             pooled: QWTensorValue,
                                             clusters: QWQSACacheState.LSAClusterState,
                                             pos0: Int, count: Int,
                                             indexDim: Int,
                                             polarRmsByteOff: Int = 0,
                                             deferEmeans: Bool = false) throws -> Bool {
        clusters.clampWatermark(pos0: pos0)
        if clusters.isEmeans && deferEmeans {
            return false
        }
        let unitTok = clusters.isEmeans ? QWCoarsePoolIndex.macroChunkTokens : 512
        let u0 = pos0 / unitTok
        let u1 = (pos0 + count) / unitTok
        guard u1 > u0 else { return false }
        QWCoarsePoolIndex.barrierIfConcurrent(enc)
        if clusters.isEmeans {
            let pso = try clusters.emeansPipelines?.coarse.cluster1024 ?? hal.pipeline("qwg_emeans_cluster_1024")
            let widePso = (indexDim > 128)
                ? try (clusters.emeansPipelines?.coarse.cluster1024Wide ?? hal.pipeline("qwg_emeans_cluster_1024_wide"))
                : nil
            let csr = QWCoarsePoolIndex.LayerCSR(
                centroids: clusters.centroids, memberPools: clusters.bucketMembers,
                clusterSpans: clusters.bucketSizes, maxMacros: max(u1, clusters.maxUnits))
            QWCoarsePoolIndex.encodeClusterMacros(
                enc, pso: pso, widePso: widePso, pooledKeys: pooled, csr: csr,
                startMacro: u0, numMacros: u1 - u0, indexDim: indexDim,
                polarRmsByteOff: polarRmsByteOff)
            if u1 > clusters.clusteredUnits { clusters.clusteredUnits = u1 }
        } else {
            try encodeLSAWardCluster(enc, hal: hal, pooled: pooled, clusters: clusters,
                                     startSuperblock: u0, numSuperblocks: u1 - u0, indexDim: indexDim)
            if u1 > clusters.clusteredUnits { clusters.clusteredUnits = u1 }
        }
        return true
    }

    /// Lazily catches up `e-means` macro clustering across `[clusteredUnits ..< targetMacros)` when pruning activates.
    public static func encodeEnsureLSAClustersUpToDate(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        pooled: QWTensorValue, clusters: QWQSACacheState.LSAClusterState,
        targetMacros: Int, indexDim: Int, polarRmsByteOff: Int = 0
    ) throws {
        guard clusters.isEmeans else { return }
        let cap = clusters.maxUnits > 0 ? clusters.maxUnits : max(0, targetMacros)
        let clampedTarget = min(cap, max(0, targetMacros))
        let prev = clusters.clusteredUnits
        guard clampedTarget > prev else { return }
        let pso = try clusters.emeansPipelines?.coarse.cluster1024 ?? hal.pipeline("qwg_emeans_cluster_1024")
        let widePso = (indexDim > 128)
            ? try (clusters.emeansPipelines?.coarse.cluster1024Wide ?? hal.pipeline("qwg_emeans_cluster_1024_wide"))
            : nil
        let csr = QWCoarsePoolIndex.LayerCSR(
            centroids: clusters.centroids, memberPools: clusters.bucketMembers,
            clusterSpans: clusters.bucketSizes, maxMacros: cap)
        QWCoarsePoolIndex.barrierIfConcurrent(enc)
        QWCoarsePoolIndex.encodeClusterMacros(
            enc, pso: pso, widePso: widePso, pooledKeys: pooled, csr: csr,
            startMacro: prev, numMacros: clampedTarget - prev, indexDim: indexDim,
            polarRmsByteOff: polarRmsByteOff)
        QWCoarsePoolIndex.barrierIfConcurrent(enc)
        clusters.clusteredUnits = clampedTarget
    }

    /// Unified Tier 2 roofline spec for QSA pooled-block selection (`4` tokens/pool).
    public static func coarseRooflineSpec(
        hal: QWHal, idxH: Int, idxD: Int, blockTopK: Int, usesPolarSidecars: Bool,
        candCapOverride: Int? = nil
    ) -> QWIndexerCoarseSpec {
        let probe = max(544, blockTopK + 32)
        return QWIndexerCoarseSpec(
            numIndexedLayers: max(1, hal.geometry.fullAttentionLayerCount),
            indexHeads: max(1, idxH),
            indexDim: max(16, idxD),
            usesPolarSidecars: usesPolarSidecars,
            usesNAXFlat: usesPolarSidecars && hal.caps.isMetal4TensorCapable
                && (idxD == 128 || idxD == 256) && (idxH == 4 || idxH % 16 == 0),
            usesZonoCone: false,
            probeClusters: probe,
            candCap: candCapOverride ?? max(4096, min(16_384, probe * 16)),
            slcMaxPoolsCap: 32_768,
            hardware: QWLSARooflineHardware(caps: hal.caps)
        )
    }

    /// Maximum QSA pooled-block count (`4` tokens/pool) where `rows <= 8` stays on exact
    /// flat-scan + 8-TG parallel radix Top-K before entering approximate `e-means` pruning.
    public static func slcFlatScanMaxPools(
        hal: QWHal, idxD: Int, usesPolarSidecars: Bool
    ) -> Int {
        let idxH = hal.geometry.indexerHeads > 0 ? hal.geometry.indexerHeads : 4
        return QWIndexerCoarseRoofline.slcFlatScanMaxPools(
            spec: coarseRooflineSpec(hal: hal, idxH: idxH, idxD: idxD, blockTopK: 512, usesPolarSidecars: usesPolarSidecars)
        )
    }

    /// Exact 2-stage QSA top-k per query over complete blocks (or multi-TG `e-means` / legacy Ward coarse selector
    /// when `lsaClusters != nil`); list i32 [T,512] receives ascending selected block ids.
    public static func encodeQSASelect(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                       idxQ: QWTensorValue, pooled: QWTensorValue, list: QWTensorValue,
                                       rows: Int, blockTopK: Int, pos0: Int = 0,
                                       scores: QWTensorValue,
                                       lsaClusters: QWQSACacheState.LSAClusterState? = nil,
                                       partScores: QWTensorValue? = nil,
                                       partIdx: QWTensorValue? = nil,
                                       mzfMode: QWMZFMode = .off,
                                       polarRmsByteOff: Int = 0) throws {
        let idxH = hal.geometry.indexerHeads > 0 ? hal.geometry.indexerHeads : 4
        let idxD = hal.geometry.indexerHeadDim > 0 ? hal.geometry.indexerHeadDim : 128
        let idxRowElems = idxH * idxD
        let maxBlocks = max(1, (pos0 + rows) / 4)
        let totalScoreElems = scores.shape.elementCount
        let coarseSpec = coarseRooflineSpec(
            hal: hal, idxH: idxH, idxD: idxD, blockTopK: blockTopK,
            usesPolarSidecars: mzfMode.usesPolarSidecars,
            candCapOverride: lsaClusters?.emeansScratch?.candCap
        )
        let flatScanMaxPools = QWIndexerCoarseRoofline.slcFlatScanMaxPools(spec: coarseSpec)
        let needsTiledFlatCap = rows > QWIndexerCoarseRoofline.smallBatchRowCap
            && (coarseSpec.usesNAXFlat || hal.caps.supportsSimdgroupMMA)
        let flatBufferCap = needsTiledFlatCap ? (totalScoreElems / 4) : totalScoreElems
        let shouldCoarse = QWIndexerCoarseRoofline.shouldUseCoarseEmeans(
            activePools: maxBlocks, flatBufferCap: flatBufferCap, spec: coarseSpec, rows: rows
        )
        let canEmeans = shouldCoarse && idxH > 0 && idxD > 0 && idxD <= 256 && (idxD % 4 == 0)
        if canEmeans, let clusters = lsaClusters, let cScratch = clusters.emeansScratch {
            if try encodeEmeansQSASelect(
                enc, hal: hal, idxQ: idxQ, pooled: pooled, list: list,
                rows: rows, blockTopK: blockTopK, pos0: pos0,
                idxH: idxH, idxD: idxD, idxRowElems: idxRowElems,
                clusters: clusters, cScratch: cScratch,
                polarRmsByteOff: mzfMode.usesPolarSidecars ? polarRmsByteOff : 0
            ) {
                return
            }
        }
        let rawTileRows = max(1, min(rows, totalScoreElems / max(1, maxBlocks)))
        let tileAlignMask = QWQSAEnvironmentToggles.qsaMatEnabled ? ~15 : ~7
        let tileRows = (rawTileRows >= 16 && rows > rawTileRows) ? (rawTileRows & tileAlignMask) : rawTileRows
        guard tileRows >= 1 && maxBlocks <= totalScoreElems else {
            throw QWQSAError.selectionLimitExceeded(positions: pos0 + rows, limit: totalScoreElems * 4)
        }
        let canLegacyWard = idxH == 4 && idxD == 128 && !mzfMode.usesPolarSidecars
        let useExactMultiTG = rows <= 8 && blockTopK == 512 && maxBlocks < flatScanMaxPools
            && partScores != nil && partIdx != nil
        if canLegacyWard, let clusters = lsaClusters, !clusters.isEmeans,
           (pos0 + rows) / 512 > 0, !useExactMultiTG {
            try encodeLegacyWardQSASelect(
                enc, hal: hal, idxQ: idxQ, pooled: pooled, list: list, scores: scores,
                clusters: clusters, rows: rows, tileRows: tileRows,
                blockTopK: blockTopK, pos0: pos0, maxBlocks: maxBlocks, idxRowElems: idxRowElems
            )
            return
        }
        try encodeExactFlatQSASelect(
            enc, hal: hal, idxQ: idxQ, pooled: pooled, list: list, scores: scores,
            rows: rows, tileRows: tileRows, blockTopK: blockTopK, pos0: pos0,
            idxH: idxH, idxD: idxD, idxRowElems: idxRowElems,
            partScores: partScores, partIdx: partIdx,
            mzfMode: mzfMode, polarRmsByteOff: polarRmsByteOff
        )
    }

    private static func encodeEmeansQSASelect(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        idxQ: QWTensorValue, pooled: QWTensorValue, list: QWTensorValue,
        rows: Int, blockTopK: Int, pos0: Int,
        idxH: Int, idxD: Int, idxRowElems: Int,
        clusters: QWQSACacheState.LSAClusterState,
        cScratch: QWCoarsePoolIndex.Scratch,
        polarRmsByteOff: Int = 0
    ) throws -> Bool {
        let probe = max(544, blockTopK + 32)
        let bg = QWCoarsePoolIndex.batchGeometry(
            pos0: pos0, units: rows, budgetBlocks: blockTopK,
            windowBlocks: 0, hasSink: false, writeCount: false, probeClusters: probe)
        guard bg.shouldPrune else { return false }
        try encodeEnsureLSAClustersUpToDate(
            enc, hal: hal, pooled: pooled, clusters: clusters,
            targetMacros: bg.numMacros, indexDim: idxD, polarRmsByteOff: polarRmsByteOff)
        let pre = clusters.emeansPipelines
        let pipes = try pre?.coarse ?? QWCoarsePoolIndex.Pipelines(hal: hal)
        let useQSANAX = hal.caps.isMetal4TensorCapable && (idxD == 128 || idxD == 256)
            && (idxH == 4 || idxH % 16 == 0)
            && QWQSAEnvironmentToggles.qsaNaxEnabled
        let psoCoarseNAX = useQSANAX ? try (pre?.scoreCoarseNAX ?? hal.pipeline("qwg_emeans_qsa_score_coarse_nax")) : nil
        let psoCandsNAX = useQSANAX ? try (pre?.scoreCandsNAX ?? hal.pipeline("qwg_emeans_qsa_score_cands_nax")) : nil
        let psoCoarse = try pre?.scoreCoarse ?? hal.pipeline("qwg_emeans_qsa_score_coarse")
        let psoCoarseTiled = try pre?.scoreCoarseTiled ?? hal.pipeline("qwg_emeans_qsa_score_coarse_tiled")
        let psoCoarseFP32Tiled = try pre?.scoreCoarseFP32Tiled ?? hal.pipeline("qwg_emeans_qsa_score_coarse_fp32_tiled")
        let psoCands = try pre?.scoreCands ?? hal.pipeline("qwg_emeans_qsa_score_cands")
        let psoFallback = try pre?.flatFallback ?? hal.pipeline("qwg_emeans_qsa_flat_fallback")
        let csr = QWCoarsePoolIndex.LayerCSR(
            centroids: clusters.centroids, memberPools: clusters.bucketMembers,
            clusterSpans: clusters.bucketSizes, maxMacros: max(bg.numMacros, clusters.maxUnits))
        let tpg256 = MTLSize(width: 256, height: 1, depth: 1)
        let plen = MemoryLayout<QWCoarsePoolIndex.SelectParams>.stride
        var r0 = 0
        while r0 < rows {
            let subRows = min(cScratch.maxBatchRows, rows - r0)
            let subBg = QWCoarsePoolIndex.batchGeometry(
                pos0: pos0 + r0, units: subRows, budgetBlocks: blockTopK,
                windowBlocks: 0, hasSink: false, writeCount: false, probeClusters: probe)
            let qSlice = idxQ.slice(byteOffset: r0 * idxRowElems * 4, count: subRows * idxRowElems, dtype: .f32)
            let listSlice = list.slice(byteOffset: r0 * blockTopK * 4, count: subRows * blockTopK, dtype: .i32)
            var ePrm = QWCoarsePoolIndex.SelectParams(
                T: subRows, pos0: pos0 + r0, indexDim: idxD, budgetBlocks: blockTopK,
                windowBlocks: 0, hasSink: false, writeCount: false, listStride: blockTopK,
                rowStep: 1, maxRow: subRows, clusterStride: cScratch.clusterStride,
                probeClusters: probe, candCap: cScratch.candCap, idxHeads: idxH,
                polarRmsByteOff: polarRmsByteOff)
            if subBg.numClusters > 0 {
                if let naxCoarse = psoCoarseNAX, (subRows >= 2 || idxH >= 16) {
                    let tgW = (subRows <= 4 && idxH == 4 && idxD == 128) ? 64 : 128
                    enc.setComputePipelineState(naxCoarse)
                    qSlice.bind(enc, index: 0); csr.centroids.bind(enc, index: 1); csr.clusterSpans.bind(enc, index: 2)
                    cScratch.cScore.bind(enc, index: 3); cScratch.uHist.bind(enc, index: 4)
                    enc.setBytes(&ePrm, length: plen, index: 5)
                    enc.dispatchThreadgroups(
                        MTLSize(width: (subBg.numClusters + 63) / 64, height: (subRows + 7) / 8, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: tgW, height: 1, depth: 1))
                } else {
                    let useCoarseMat = QWQSAEnvironmentToggles.qsaMatEnabled && subRows >= 16 && (idxD % 128 == 0)
                    let useCoarseFP32Tiled = !useCoarseMat && subRows >= 2 && idxD <= 256
                    let coarsePSO = useCoarseMat ? psoCoarseTiled : (useCoarseFP32Tiled ? psoCoarseFP32Tiled : psoCoarse)
                    enc.setComputePipelineState(coarsePSO)
                    qSlice.bind(enc, index: 0); csr.centroids.bind(enc, index: 1); csr.clusterSpans.bind(enc, index: 2)
                    cScratch.cScore.bind(enc, index: 3); cScratch.uHist.bind(enc, index: 4)
                    enc.setBytes(&ePrm, length: plen, index: 5)
                    let grid: MTLSize = useCoarseMat
                        ? MTLSize(width: (subBg.numClusters + 31) / 32, height: (subRows + 7) / 8, depth: 1)
                        : (useCoarseFP32Tiled
                           ? MTLSize(width: (subBg.numClusters + 255) / 256, height: (subRows + 7) / 8, depth: 1)
                           : MTLSize(width: (subBg.numClusters + 255) / 256, height: subRows, depth: 1))
                    enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tpg256)
                }
            }
            QWCoarsePoolIndex.encodeHistCollectScoreFinalize(
                enc, pipelines: pipes, csr: csr, scratch: cScratch,
                blockList: listSlice, blockCount: listSlice, params: &ePrm,
                numClusters: subBg.numClusters, maxMiddlePools: subBg.middleEnd,
                encodeScoreCands: { enc, maxCand, prm in
                    if let naxCands = psoCandsNAX {
                        let tgW = (idxH == 4) ? 64 : 128
                        enc.setComputePipelineState(naxCands)
                        qSlice.bind(enc, index: 0); pooled.bind(enc, index: 1); cScratch.candState.bind(enc, index: 2)
                        cScratch.candPools.bind(enc, index: 3); cScratch.candU.bind(enc, index: 4)
                        enc.setBytes(&prm, length: plen, index: 5)
                        enc.dispatchThreadgroups(
                            MTLSize(width: (maxCand + 63) / 64, height: subRows, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: tgW, height: 1, depth: 1))
                    } else {
                        enc.setComputePipelineState(psoCands)
                        qSlice.bind(enc, index: 0); pooled.bind(enc, index: 1); cScratch.candState.bind(enc, index: 2)
                        cScratch.candPools.bind(enc, index: 3); cScratch.candU.bind(enc, index: 4)
                        enc.setBytes(&prm, length: plen, index: 5)
                        enc.dispatchThreadgroups(MTLSize(width: (maxCand + 255) / 256, height: subRows, depth: 1), threadsPerThreadgroup: tpg256)
                    }
                },
                encodeFlatFallback: { enc, prm in
                    enc.setComputePipelineState(psoFallback)
                    qSlice.bind(enc, index: 0); pooled.bind(enc, index: 1); cScratch.candState.bind(enc, index: 2)
                    listSlice.bind(enc, index: 3); listSlice.bind(enc, index: 4)
                    enc.setBytes(&prm, length: plen, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: subRows, height: 1, depth: 1), threadsPerThreadgroup: tpg256)
                }
            )
            if r0 + subRows < rows { QWCoarsePoolIndex.barrierIfConcurrent(enc) }
            r0 += subRows
        }
        return true
    }

    private static func encodeLegacyWardQSASelect(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        idxQ: QWTensorValue, pooled: QWTensorValue, list: QWTensorValue, scores: QWTensorValue,
        clusters: QWQSACacheState.LSAClusterState, rows: Int, tileRows: Int,
        blockTopK: Int, pos0: Int, maxBlocks: Int, idxRowElems: Int
    ) throws {
        let lsaPso = try hal.pipeline("qwg_lsa_qsa_select")
        var r0 = 0
        while r0 < rows {
            let subRows = min(tileRows, rows - r0)
            let subPos0 = pos0 + r0
            let qSlice = idxQ.slice(byteOffset: r0 * idxRowElems * 4, count: subRows * idxRowElems, dtype: .f32)
            let listSlice = list.slice(byteOffset: r0 * blockTopK * 4, count: subRows * blockTopK, dtype: .i32)
            enc.setComputePipelineState(lsaPso)
            enc.bindTensors(
                qSlice, pooled, clusters.centroids, clusters.bucketMembers,
                clusters.bucketSizes, scores, listSlice, startIndex: 0)
            enc.setUInt32s(subRows, blockTopK, subPos0, maxBlocks, startIndex: 7)
            enc.dispatchCheckedThreadgroups(MTLSize(width: subRows, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                                            pipeline: lsaPso)
            if r0 + subRows < rows { enc.memoryBarrier(scope: .buffers) }
            r0 += subRows
        }
    }

    private static func encodePartMergeTopK(
        _ enc: any MTLComputeCommandEncoder,
        scores: QWTensorValue, listSlice: QWTensorValue,
        partScores: QWTensorValue, partIdx: QWTensorValue,
        partRadixPso: any MTLComputePipelineState, mergeRadixPso: any MTLComputePipelineState,
        subRows: Int, partCapRows: Int, blockTopK: Int, subPos0: Int, scoreStride: Int, simMax: Int
    ) {
        var p0 = 0
        while p0 < subRows {
            let pRows = min(partCapRows, subRows - p0)
            let pScores = (p0 == 0 && pRows == subRows)
                ? scores
                : scores.slice(byteOffset: p0 * scoreStride * 4, count: pRows * scoreStride, dtype: .i32)
            let pList = (p0 == 0 && pRows == subRows)
                ? listSlice
                : listSlice.slice(byteOffset: p0 * blockTopK * 4, count: pRows * blockTopK, dtype: .i32)
            enc.setComputePipelineState(partRadixPso)
            enc.bindTensors(pScores, partScores, partIdx, startIndex: 0)
            enc.setUInt32s(pRows, blockTopK, subPos0 + p0, scoreStride, startIndex: 3)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: 8, height: pRows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                pipeline: partRadixPso, simulatedMax: simMax)
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(mergeRadixPso)
            enc.bindTensors(partScores, partIdx, pList, startIndex: 0)
            enc.setUInt32s(pRows, blockTopK, startIndex: 3)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: pRows, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                pipeline: mergeRadixPso, simulatedMax: simMax)
            if p0 + pRows < subRows { enc.memoryBarrier(scope: .buffers) }
            p0 += pRows
        }
    }

    private static func encodeExactFlatQSASelect(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        idxQ: QWTensorValue, pooled: QWTensorValue, list: QWTensorValue, scores: QWTensorValue,
        rows: Int, tileRows: Int, blockTopK: Int, pos0: Int,
        idxH: Int, idxD: Int, idxRowElems: Int, partScores: QWTensorValue?, partIdx: QWTensorValue?,
        mzfMode: QWMZFMode = .off, polarRmsByteOff: Int = 0
    ) throws {
        let usePolar = mzfMode.usesPolarSidecars
        let useMatCandidate = !usePolar && QWQSAEnvironmentToggles.qsaMatEnabled
            && tileRows >= 16 && idxD >= 64 && idxD <= 128 && (idxD % 64 == 0)
        let useTiledScores = !usePolar && tileRows >= 2 && idxD <= 256
        let bn = 32
        let rawMatPso = useMatCandidate ? try hal.pipeline("qwg_qsa_scores_mat") : nil
        let matFitsTG = rawMatPso.map { $0.effectiveMaxThreadsPerThreadgroup(simulatedMax: hal.caps.threadsPerTG) >= 256 } ?? false
        let scoreMatPso = matFitsTG ? rawMatPso : nil
        let rawScoresPso = !usePolar ? try hal.pipeline("qwg_qsa_scores") : nil
        let tiledPso = useTiledScores ? try hal.pipeline("qwg_qsa_scores_tiled") : nil
        let radixPso = try hal.pipeline("qwg_qsa_topk_radix")
        let partRadixPso = (partScores != nil && partIdx != nil) ? try hal.pipeline("qwg_qsa_topk_part_radix") : nil
        let mergeRadixPso = (partScores != nil && partIdx != nil) ? try hal.pipeline("qwg_qsa_topk_merge_radix") : nil
        let simMax = hal.caps.threadsPerTG
        var r0 = 0
        while r0 < rows {
            let subRows = min(tileRows, rows - r0)
            let subPos0 = pos0 + r0
            let subMaxBlocks = max(1, (subPos0 + subRows) / 4)
            let alignedStride = (subMaxBlocks + 3) & ~3
            let scoreStride = (subRows * alignedStride <= scores.shape.elementCount) ? alignedStride : subMaxBlocks
            let subNumChunks = max(1, (subMaxBlocks + 255) / 256)
            let qSlice = idxQ.slice(byteOffset: r0 * idxRowElems * 4, count: subRows * idxRowElems, dtype: .f32)
            let listSlice = list.slice(byteOffset: r0 * blockTopK * 4, count: subRows * blockTopK, dtype: .i32)
            if usePolar {
                try encodeMZFPolarQSAScores(
                    enc, hal: hal, qSlice: qSlice, pooled: pooled, scores: scores,
                    subRows: subRows, blockTopK: blockTopK, subPos0: subPos0,
                    subMaxBlocks: scoreStride, polarRmsByteOff: polarRmsByteOff, idxH: idxH, idxD: idxD)
            } else if let scoreMatPso, subRows >= 16 {
                enc.setComputePipelineState(scoreMatPso)
                enc.bindTensors(qSlice, pooled, scores, startIndex: 0)
                enc.setUInt32s(subRows, blockTopK, subPos0, scoreStride, startIndex: 3)
                enc.dispatchCheckedThreadgroups(
                    MTLSize(width: (subMaxBlocks + bn - 1) / bn, height: (subRows + 15) / 16, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1), pipeline: scoreMatPso, simulatedMax: simMax)
            } else if let tiledPso, subRows >= 2 && (subRows >= 16 || subNumChunks >= 16) {
                enc.setComputePipelineState(tiledPso)
                enc.bindTensors(qSlice, pooled, scores, startIndex: 0)
                enc.setUInt32s(subRows, blockTopK, subPos0, scoreStride, startIndex: 3)
                enc.dispatchCheckedThreadgroups(
                    MTLSize(width: subNumChunks, height: (subRows + 7) / 8, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1), pipeline: tiledPso, simulatedMax: simMax)
            } else if let rawScoresPso {
                enc.setComputePipelineState(rawScoresPso)
                enc.bindTensors(qSlice, pooled, scores, startIndex: 0)
                enc.setUInt32s(subRows, blockTopK, subPos0, scoreStride, startIndex: 3)
                enc.setThreadgroupMemoryLength(max(16, idxRowElems * 4), index: 0)
                enc.dispatchCheckedThreadgroups(
                    MTLSize(width: subNumChunks, height: subRows, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1), pipeline: rawScoresPso, simulatedMax: simMax)
            }
            enc.memoryBarrier(scope: .buffers)
            let minRowBlocks = (subPos0 + 1) / 4
            let partCapRows = (partScores != nil && partIdx != nil)
                ? (min(partScores!.shape.elementCount, partIdx!.shape.elementCount) / 4096) : 0
            if subRows <= 16, blockTopK == 512, minRowBlocks >= 4096, subNumChunks <= 128, partCapRows >= 1,
               let partScores, let partIdx, let partRadixPso, let mergeRadixPso {
                encodePartMergeTopK(
                    enc, scores: scores, listSlice: listSlice, partScores: partScores, partIdx: partIdx,
                    partRadixPso: partRadixPso, mergeRadixPso: mergeRadixPso,
                    subRows: subRows, partCapRows: partCapRows, blockTopK: blockTopK,
                    subPos0: subPos0, scoreStride: scoreStride, simMax: simMax)
            } else {
                enc.setComputePipelineState(radixPso)
                enc.bindTensors(scores, listSlice, startIndex: 0)
                enc.setUInt32s(subRows, blockTopK, subPos0, scoreStride, startIndex: 2)
                enc.dispatchCheckedThreadgroups(
                    MTLSize(width: subRows, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1), pipeline: radixPso, simulatedMax: simMax)
            }
            if r0 + subRows < rows { enc.memoryBarrier(scope: .buffers) }
            r0 += subRows
        }
    }

    /// Attention prep (`q`, `k`, `v`, `gate`, optional `indexK`) supporting KV modes (`.f32`, `.f16`, `.q8`, `.q4`).
    public static func encodeAttnPrepF32(_ enc: any MTLComputeCommandEncoder, hal: QWHal, src: QWTensorValue,
                                         qNorm: QWTensorValue, kNorm: QWTensorValue, cos: QWTensorValue,
                                         sin: QWTensorValue, q: QWTensorValue, k: QWTensorValue,
                                         v: QWTensorValue, gate: QWTensorValue, rows: Int, heads: Int,
                                         kvHeads: Int, rowStride: Int,
                                         idxK: QWTensorValue? = nil, ikOff: Int = 0,
                                         kvMode: FNKVStorageMode = .f32,
                                         kMeta: QWTensorValue? = nil, vMeta: QWTensorValue? = nil) throws {
        let d = hal.geometry.headDim > 0 ? hal.geometry.headDim : 256
        guard d == 256 else {
            throw QWQSAError.unsupportedGeometry("attn_prep headDim=\(d) unsupported (expected 256)")
        }
        let prepPSO = try hal.pipeline(kvMode.prepKernelName)
        enc.setComputePipelineState(prepPSO)
        enc.bindTensors(src, qNorm, kNorm, cos, sin, q, k, v, gate, startIndex: 0)
        enc.setUInt32s(rows, heads, kvHeads, rowStride, heads * 2 * d, heads * 2 * d + kvHeads * d, startIndex: 9)
        (idxK ?? v).bind(enc, index: 15)
        enc.setUInt32s(idxK != nil ? ikOff : 0, startIndex: 16)
        (kMeta ?? k).bind(enc, index: 17)
        (vMeta ?? v).bind(enc, index: 18)
        let perTok = heads + 2 * kvHeads + heads
        enc.dispatchCheckedThreadgroups(MTLSize(width: rows * perTok, height: 1, depth: 1),
                                        threadsPerThreadgroup: MTLSize(width: min(256, d), height: 1, depth: 1),
                                        pipeline: prepPSO)
    }

    /// Computes wave-aligned Split-K split count for QSA NAX decode (`rows <= 8`).
    public static func recommendedNAXSplits(
        rows: Int,
        kvHeads: Int,
        pos0: Int,
        maxSplits: Int = 32,
        gpuCores: Int = 40,
        hasQSA: Bool = true
    ) -> Int {
        QWAttnSplitPolicy.qsaNAXSplits(
            rows: rows, kvHeads: kvHeads, pos0: pos0, maxSplits: maxSplits, gpuCores: gpuCores, hasQSA: hasQSA
        )
    }

    /// Full-attention core (`q`, `gate`, `out` f32; `k`, `v` in `.f32`, `.f16`, `.q8`, or `.q4`).
    public static func encodeAttnSparseGatedF32(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                                q: QWTensorValue, k: QWTensorValue, v: QWTensorValue,
                                                gate: QWTensorValue, list: QWTensorValue, out: QWTensorValue,
                                                rows: Int, heads: Int, kvHeads: Int, pos0: Int,
                                                kvMode: FNKVStorageMode = .f32,
                                                kMeta: QWTensorValue? = nil, vMeta: QWTensorValue? = nil,
                                                out16: QWTensorValue? = nil,
                                                splitPartO: QWTensorValue? = nil,
                                                splitPartML: QWTensorValue? = nil,
                                                maxSplits: Int = 32,
                                                splits: Int? = nil,
                                                unionPacked: QWTensorValue? = nil,
                                                unionCnt: QWTensorValue? = nil,
                                                blockTopK: Int = 512,
                                                compress: Int = 4,
                                                multipoleState: QWQSACacheState.MultipoleState? = nil,
                                                fmsaNearML: QWTensorValue? = nil) throws {
        var activeEnc = enc
        try encodeAttnSparseGatedF32InOut(
            &activeEnc, hal: hal, q: q, k: k, v: v, gate: gate, list: list, out: out,
            rows: rows, heads: heads, kvHeads: kvHeads, pos0: pos0, kvMode: kvMode,
            kMeta: kMeta, vMeta: vMeta, out16: out16, splitPartO: splitPartO, splitPartML: splitPartML,
            maxSplits: maxSplits, splits: splits, unionPacked: unionPacked, unionCnt: unionCnt,
            blockTopK: blockTopK, compress: compress, multipoleState: multipoleState,
            fmsaNearML: fmsaNearML, stage: nil)
    }

    /// `inout`-encoder full-attention core supporting profiled stage switches across tiled `FMSA-2` slices.
    public static func encodeAttnSparseGatedF32InOut(
        _ enc: inout any MTLComputeCommandEncoder, hal: QWHal,
        q: QWTensorValue, k: QWTensorValue, v: QWTensorValue,
        gate: QWTensorValue, list: QWTensorValue, out: QWTensorValue,
        rows: Int, heads: Int, kvHeads: Int, pos0: Int,
        kvMode: FNKVStorageMode = .f32,
        kMeta: QWTensorValue? = nil, vMeta: QWTensorValue? = nil,
        out16: QWTensorValue? = nil,
        splitPartO: QWTensorValue? = nil,
        splitPartML: QWTensorValue? = nil,
        maxSplits: Int = 32,
        splits: Int? = nil,
        unionPacked: QWTensorValue? = nil,
        unionCnt: QWTensorValue? = nil,
        blockTopK: Int = 512,
        compress: Int = 4,
        multipoleState: QWQSACacheState.MultipoleState? = nil,
        fmsaNearML: QWTensorValue? = nil,
        stage: ((String, inout any MTLComputeCommandEncoder) throws -> Void)? = nil
    ) throws {
        let gqaRatio = heads / max(1, kvHeads)
        let dHead = hal.geometry.headDim > 0 ? hal.geometry.headDim : 256
        let hasQSA = hal.geometry.qsaAttentionEnabled
        let useFMSA2 = multipoleState != nil && hasQSA && dHead == 256 && compress == 4
            && ((pos0 + rows) / compress > blockTopK) && ((pos0 + rows) >> 8 > 0)
        let usePrefillNAX = hal.caps.isMetal4TensorCapable
            && (rows > 8 || !hasQSA || (useFMSA2 && splitPartO == nil))
            && gqaRatio <= 16 && heads % max(1, kvHeads) == 0 && dHead == 256
        let useMMA = !hal.caps.isMetal4TensorCapable && hal.caps.supportsSimdgroupMMA
            && gqaRatio <= 16 && heads % max(1, kvHeads) == 0 && dHead == 256
        let minSplitPos = 64
        let useSplitK = rows >= 1 && rows <= 8 && heads % max(1, kvHeads) == 0
            && pos0 >= minSplitPos && maxSplits >= 1
            && ((!hal.caps.isMetal4TensorCapable && !useMMA) ? gqaRatio >= 1 : gqaRatio <= 16)
        if useSplitK, let partO = splitPartO, let partML = splitPartML {
            let pairs = (rows + 1) / 2
            let useUnionG2 = hal.caps.isMetal4TensorCapable && hasQSA && dHead == 256 && gqaRatio <= 8
                && rows >= 2 && rows <= 8 && blockTopK == 512 && compress == 4
                && pos0 >= 16_384 && ((pos0 + 1) / compress > blockTopK)
                && (unionPacked?.shape.elementCount ?? 0) >= pairs * 1026
                && (unionCnt?.shape.elementCount ?? 0) >= pairs
            let resolvedSplits = max(1, min(maxSplits, splits ?? recommendedNAXSplits(
                rows: useUnionG2 ? pairs : rows, kvHeads: kvHeads, pos0: pos0, maxSplits: maxSplits,
                gpuCores: hal.caps.gpuCores, hasQSA: hasQSA)))
            let d = dHead
            let minPartOElems = rows * heads * resolvedSplits * d
            let minPartMLElems = rows * heads * resolvedSplits * 2
            if (resolvedSplits > 1 || hal.caps.isMetal4TensorCapable)
                && partO.shape.elementCount >= minPartOElems && partML.shape.elementCount >= minPartMLElems {
                if useUnionG2, let uPacked = unionPacked, let uCnt = unionCnt {
                    enc.setComputePipelineState(try hal.pipeline(FNKVStorageMode.qsaUnionMergeG2KernelName))
                    enc.bindTensors(list, uPacked, uCnt, startIndex: 0)
                    enc.setUInt32s(rows, pos0, startIndex: 3)
                    enc.dispatchThreadgroups(
                        MTLSize(width: pairs, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    enc.memoryBarrier(scope: .buffers)
                    enc.setComputePipelineState(try hal.pipeline(kvMode.sparseGatedNAXUnionG2SplitKernelName))
                    enc.bindTensors(q, k, v, uPacked, uCnt, partO, partML, startIndex: 0)
                    enc.setUInt32s(rows, heads, kvHeads, pos0, resolvedSplits, startIndex: 7)
                    (kMeta ?? k).bind(enc, index: 12)
                    (vMeta ?? v).bind(enc, index: 13)
                    enc.dispatchThreadgroups(
                        MTLSize(width: pairs, height: kvHeads, depth: resolvedSplits),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                } else if hal.caps.isMetal4TensorCapable {
                    enc.setComputePipelineState(try hal.pipeline(kvMode.sparseGatedNAXSplitKernelName))
                    enc.bindTensors(q, k, v, list, partO, partML, startIndex: 0)
                    enc.setUInt32s(rows, heads, kvHeads, pos0, resolvedSplits, startIndex: 6)
                    (kMeta ?? k).bind(enc, index: 11)
                    (vMeta ?? v).bind(enc, index: 12)
                    enc.dispatchThreadgroups(
                        MTLSize(width: rows, height: kvHeads, depth: resolvedSplits),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                } else if useMMA {
                    let mmaSplitPSO = try hal.pipeline(kvMode.sparseGatedMMASplitKernelName)
                    enc.setComputePipelineState(mmaSplitPSO)
                    enc.bindTensors(q, k, v, list, partO, partML, startIndex: 0)
                    enc.setUInt32s(rows, heads, kvHeads, pos0, resolvedSplits, startIndex: 6)
                    (kMeta ?? k).bind(enc, index: 11)
                    (vMeta ?? v).bind(enc, index: 12)
                    enc.dispatchCheckedThreadgroups(
                        MTLSize(width: rows, height: kvHeads, depth: resolvedSplits),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                        pipeline: mmaSplitPSO)
                } else {
                    let splitPSO = try hal.pipeline(kvMode.sparseGatedSplitKernelName)
                    enc.setComputePipelineState(splitPSO)
                    enc.bindTensors(q, k, v, list, partO, partML, startIndex: 0)
                    enc.setUInt32s(rows, heads, kvHeads, pos0, resolvedSplits, startIndex: 6)
                    (kMeta ?? k).bind(enc, index: 11)
                    (vMeta ?? v).bind(enc, index: 12)
                    enc.dispatchCheckedThreadgroups(
                        MTLSize(width: rows, height: kvHeads, depth: resolvedSplits),
                        threadsPerThreadgroup: MTLSize(width: splitPSO.clampedSimdThreads(gqaRatio * 32), height: 1, depth: 1),
                        pipeline: splitPSO)
                }
                enc.memoryBarrier(scope: .buffers)
                if useFMSA2, let mp = multipoleState {
                    try encodeFMSA2Blend(
                        enc, hal: hal, q: q, list: list, mp: mp, partO: partO, partML: partML,
                        gate: gate, out: out, out16: out16, rows: rows, pos0: pos0,
                        heads: heads, kvHeads: kvHeads, splits: resolvedSplits, blockTopK: blockTopK
                    )
                } else {
                    enc.setComputePipelineState(try hal.pipeline(FNKVStorageMode.sparseGatedNAXCombineKernelName))
                    enc.bindTensors(partO, partML, gate, out, startIndex: 0)
                    enc.setUInt32s(rows, heads, resolvedSplits, startIndex: 4)
                    (out16 ?? out).bind(enc, index: 7)
                    enc.setUInt32s(out16 != nil ? 1 : 0, startIndex: 8)
                    enc.dispatchThreadgroups(
                        MTLSize(width: rows * heads, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                }
                return
            }
        }
        if !hasQSA && !usePrefillNAX && !useMMA && (pos0 + rows > 2048) {
            try encodeUnboundedNonQSASplit(
                enc, hal: hal, q: q, k: k, v: v, gate: gate, list: list, out: out,
                rows: rows, heads: heads, kvHeads: kvHeads, pos0: pos0, kvMode: kvMode,
                kMeta: kMeta, vMeta: vMeta, out16: out16, splitPartO: splitPartO,
                splitPartML: splitPartML, maxSplits: maxSplits, splits: splits)
            return
        }
        let usePrefillFMSA2 = usePrefillNAX && useFMSA2 && fmsaNearML != nil
            && (fmsaNearML?.shape.elementCount ?? 0) >= rows * heads * 2
        let useGQA3 = !usePrefillNAX && !useMMA && (rows >= 2 || pos0 >= 64) && heads % 3 == 0 && gqaRatio % 3 == 0
        let kernelName = usePrefillNAX
            ? kvMode.sparseGatedNAXKernelName
            : (useMMA ? kvMode.sparseGatedMMAKernelName
                      : (useGQA3 ? kvMode.sparseGatedGQA3KernelName : kvMode.sparseGatedKernelName))
        let attnPSO = try hal.pipeline(kernelName)
        if usePrefillFMSA2, let mp = multipoleState, let nearML = fmsaNearML {
            try encodePrefillFMSA2Tiled(
                &enc, hal: hal, attnPSO: attnPSO, q: q, k: k, v: v, gate: gate, list: list,
                out: out, out16: out16, kMeta: kMeta, vMeta: vMeta, mp: mp, nearML: nearML,
                rows: rows, heads: heads, kvHeads: kvHeads, pos0: pos0, blockTopK: blockTopK,
                stage: stage
            )
            return
        }
        enc.setComputePipelineState(attnPSO)
        enc.bindTensors(q, k, v, gate, list, out, startIndex: 0)
        enc.setUInt32s(rows, heads, kvHeads, pos0, startIndex: 6)
        (kMeta ?? k).bind(enc, index: 10)
        (vMeta ?? v).bind(enc, index: 11)
        (out16 ?? out).bind(enc, index: 12)
        enc.setUInt32s(out16 != nil ? 1 : 0, startIndex: 13)
        if usePrefillNAX {
            enc.dispatchThreadgroups(MTLSize(width: rows, height: kvHeads, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        } else if useMMA {
            enc.dispatchCheckedThreadgroups(MTLSize(width: rows, height: kvHeads, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                                            pipeline: attnPSO)
        } else {
            let tgCount = useGQA3 ? rows * (heads / 3) : rows * heads
            enc.dispatchCheckedThreadgroups(MTLSize(width: tgCount, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                                            pipeline: attnPSO)
        }
    }

    private static func encodeUnboundedNonQSASplit(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal,
        q: QWTensorValue, k: QWTensorValue, v: QWTensorValue,
        gate: QWTensorValue, list: QWTensorValue, out: QWTensorValue,
        rows: Int, heads: Int, kvHeads: Int, pos0: Int, kvMode: FNKVStorageMode,
        kMeta: QWTensorValue?, vMeta: QWTensorValue?, out16: QWTensorValue?,
        splitPartO: QWTensorValue?, splitPartML: QWTensorValue?,
        maxSplits: Int, splits: Int?
    ) throws {
        guard let partO = splitPartO, let partML = splitPartML,
              heads % max(1, kvHeads) == 0, maxSplits >= 1 else {
            throw QWQSAError.unsupportedGeometry(
                "non-QSA attention at pos=\(pos0 + rows) without MMA/NAX requires split buffers"
            )
        }
        let dHead = hal.geometry.headDim > 0 ? hal.geometry.headDim : 256
        let gqaRatio = heads / max(1, kvHeads)
        let resolvedSplits = max(1, min(maxSplits, splits ?? recommendedNAXSplits(
            rows: 1, kvHeads: kvHeads, pos0: pos0 + rows - 1, maxSplits: maxSplits,
            gpuCores: hal.caps.gpuCores, hasQSA: false)))
        let chunkCap = min(partO.shape.elementCount / max(1, heads * resolvedSplits * dHead),
                           partML.shape.elementCount / max(1, heads * resolvedSplits * 2))
        guard chunkCap >= 1 else {
            throw QWQSAError.unsupportedGeometry(
                "non-QSA split buffers too small for heads=\(heads) splits=\(resolvedSplits)"
            )
        }
        let splitPSO = try hal.pipeline(kvMode.sparseGatedSplitKernelName)
        let combinePSO = try hal.pipeline(FNKVStorageMode.sparseGatedNAXCombineKernelName)
        let rowElems = heads * dHead
        var r0 = 0
        while r0 < rows {
            let r = min(chunkCap, rows - r0)
            let qSlice = q.slice(byteOffset: r0 * rowElems * 4, count: r * rowElems, dtype: .f32)
            let gSlice = gate.slice(byteOffset: r0 * rowElems * 4, count: r * rowElems, dtype: .f32)
            let oSlice = out.slice(byteOffset: r0 * rowElems * 4, count: r * rowElems, dtype: .f32)
            let o16Slice = out16?.slice(byteOffset: r0 * rowElems * 2, count: r * rowElems, dtype: .f16)
            enc.setComputePipelineState(splitPSO)
            enc.bindTensors(qSlice, k, v, list, partO, partML, startIndex: 0)
            enc.setUInt32s(r, heads, kvHeads, pos0 + r0, resolvedSplits, startIndex: 6)
            (kMeta ?? k).bind(enc, index: 11)
            (vMeta ?? v).bind(enc, index: 12)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: r, height: kvHeads, depth: resolvedSplits),
                threadsPerThreadgroup: MTLSize(width: splitPSO.clampedSimdThreads(gqaRatio * 32), height: 1, depth: 1),
                pipeline: splitPSO)
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(combinePSO)
            enc.bindTensors(partO, partML, gSlice, oSlice, startIndex: 0)
            enc.setUInt32s(r, heads, resolvedSplits, startIndex: 4)
            (o16Slice ?? oSlice).bind(enc, index: 7)
            enc.setUInt32s(o16Slice != nil ? 1 : 0, startIndex: 8)
            enc.dispatchThreadgroups(
                MTLSize(width: r * heads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            if r0 + r < rows { enc.memoryBarrier(scope: .buffers) }
            r0 += r
        }
    }
}
