// QWLSAOperator+MZF.swift — MZF Polar-LM4 MH-LSA lazy coarse watermarks, region estimation,
// and Metal parameter/helper types extracted to keep QWLSAOperator.swift concise.

import Foundation
import Metal
import QWCore
import QWGEMM
import QWHAL

extension QWLSAOperator {
    /// Mirrors `LSASelParams` in `qwlsa_select.metal`.
    struct SelectParams {
        var T: UInt32
        var pos0: UInt32
        var indexDim: UInt32
        var budgetBlocks: UInt32
        var windowBlocks: UInt32
        var listStride: UInt32
        var scoreStride: UInt32
        var rowStep: UInt32
        var maxRow: UInt32
        var bucketStride: UInt32
        var candCap: UInt32
        var markStride: UInt32
    }

    /// Mirrors `LSAMHSelParams` in `qwlsa_mh_common.metalh`.
    struct MHSelectParams {
        var T: UInt32
        var pos0: UInt32
        var sliceDim: UInt32
        var kvHeads: UInt32
        var qHeads: UInt32
        var qIndexStride: UInt32
        var pooledMetaBytes: UInt32
        var pooledRowBytes: UInt32
        var budgetBlocks: UInt32
        var windowBlocks: UInt32
        var listStride: UInt32
        var scoreStride: UInt32
        var headScoreStride: UInt32
        var rowStep: UInt32
        var maxRow: UInt32
        var candCap: UInt32
        var bqTile: UInt32
        var scoreTilesX: UInt32
        var coarseCap: UInt32
        var hasSink: UInt32
        var sinkRowStride: UInt32
        var stageMode: UInt32
    }

    func resetMHCoarseWatermarks() {
        for i in mhCoarseWatermarks.indices { mhCoarseWatermarks[i] = 0 }
    }

    func clampMHCoarseWatermark(fullAttnLayer: Int, pos0: Int) {
        guard fullAttnLayer >= 0, fullAttnLayer < mhCoarseWatermarks.count else { return }
        let curCoarse = max(0, pos0) / 16
        if curCoarse < mhCoarseWatermarks[fullAttnLayer] {
            mhCoarseWatermarks[fullAttnLayer] = curCoarse
        }
    }

    func ensureMHCoarseUpToDate(
        _ enc: any MTLComputeCommandEncoder,
        ls: LayerState,
        fullAttnLayer: Int,
        targetCoarseBlocks: Int
    ) {
        guard usesPolarMHKeys, hasCoarseMHPool,
              fullAttnLayer >= 0, fullAttnLayer < mhCoarseWatermarks.count else { return }
        let clampedTarget = min(maxCoarseBlocks, max(0, targetCoarseBlocks))
        let prev = mhCoarseWatermarks[fullAttnLayer]
        guard clampedTarget > prev else { return }
        QWCoarsePoolIndex.barrierIfConcurrent(enc)
        var startCU = UInt32(prev)
        var numCU = UInt32(clampedTarget - prev)
        var kvHeadsU = UInt32(geometry.kvHeads)
        var mhSliceDimU = UInt32(sliceDim) | 0x8000_0000
        var pooledMetaU = UInt32(pooledMetaBytes)
        var pooledRowU = UInt32(pooledRowBytes)
        enc.setComputePipelineState(psoPoolCoarseMH)
        ls.pooledKeys.bind(enc, index: 0)
        ls.pooledCoarseKeys.bind(enc, index: 1)
        enc.setBytes(&startCU, length: 4, index: 2)
        enc.setBytes(&numCU, length: 4, index: 3)
        enc.setBytes(&kvHeadsU, length: 4, index: 4)
        enc.setBytes(&mhSliceDimU, length: 4, index: 5)
        enc.setBytes(&pooledMetaU, length: 4, index: 6)
        enc.setBytes(&pooledRowU, length: 4, index: 7)
        enc.dispatchThreadgroups(
            MTLSize(width: clampedTarget - prev, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        QWCoarsePoolIndex.barrierIfConcurrent(enc)
        mhCoarseWatermarks[fullAttnLayer] = clampedTarget
    }

    /// Centroid-bucket count of the last (largest-position) unit when it is in the
    /// centroid-filter regime of the selector, else nil. Mirrors `lsa_sel_geom`.
    func filterBuckets(pos0: Int, units: Int, rowStep: Int, maxRow: Int, budgetBlocks: Int? = nil) -> Int? {
        let lastRow = rowStep > 1 ? min((units - 1) * rowStep + rowStep - 1, maxRow - 1) : units - 1
        let totalBlocks = (pos0 + lastRow + 1) >> 2
        let budget = budgetBlocks ?? effectiveBudgetBlocks(forSequenceLength: pos0 + lastRow + 1)
        let window = QWLSAConfig.windowTokens / QWLSAConfig.poolSize
        guard totalBlocks > 1 + budget + window else { return nil }
        let middleEnd = totalBlocks - window
        let kEff = min(budget, middleEnd - 1)
        let numBuckets = (middleEnd >> 7) * 64
        return numBuckets > max(256, kEff * 2) ? numBuckets : nil
    }

    /// Estimates total Metal region bytes required for LSA at `(maxContext, maxPrefillChunk)`.
    public static func estimateRegionBytes(
        geometry: QWModelGeometry,
        lsaConfig: QWLSAConfig,
        attnLayers: [Int],
        maxContext: Int,
        maxPrefillChunk: Int,
        indexDim: Int = QWLSAConfig.defaultIndexDim,
        isMultiHeadDirect: Bool? = nil,
        layerSlidingWindows: [Int]? = nil,
        mzfMode explicitMZFMode: QWMZFMode? = nil,
        isMetal4TensorCapable: Bool? = nil,
        supportsSimdgroupMMA: Bool? = nil
    ) -> Int {
        guard lsaConfig.isEnabled, !attnLayers.isEmpty else { return 0 }
        let swFlags = (0..<attnLayers.count).map { idx in
            (layerSlidingWindows != nil && idx < layerSlidingWindows!.count) ? (layerSlidingWindows![idx] > 0) : false
        }
        guard swFlags.contains(false) else { return 0 }
        let strategy = lsaConfig.resolvingRuntimeStrategy(
            qHeads: geometry.qHeads,
            kvHeads: geometry.kvHeads,
            sliceDim: geometry.lsaHeadSliceDim,
            hasSinkRel: geometry.attentionSinkRelConfig != nil,
            maxContext: maxContext
        )
        let supportsGeoMH = QWLSAConfig.supportsFullSliceQ4Direct(
            qHeads: geometry.qHeads, kvHeads: geometry.kvHeads, sliceDim: geometry.lsaHeadSliceDim)
        let effCfg: QWLSAConfig
        let emeans: Bool
        let mhDirect: Bool
        if let forcedMH = isMultiHeadDirect {
            let cfgEmeans = (lsaConfig.alignedClusterBlock == QWLSAConfig.emeansClusterBlock)
            mhDirect = forcedMH && !cfgEmeans && supportsGeoMH
            effCfg = mhDirect
                ? lsaConfig.resolvingLoopShareEnvironment().resolvingAdaptiveBudget(forMaxContext: maxContext)
                : (forcedMH ? lsaConfig.resolvingLoopShareEnvironment() : strategy.config)
            emeans = !mhDirect && (effCfg.alignedClusterBlock == QWLSAConfig.emeansClusterBlock)
        } else {
            effCfg = strategy.config
            emeans = (effCfg.alignedClusterBlock == QWLSAConfig.emeansClusterBlock)
            mhDirect = strategy.prefersMultiHeadDirect && !emeans && supportsGeoMH
        }
        let hostCaps = QWDeviceCaps.current
        let m4 = isMetal4TensorCapable ?? (hostCaps?.isMetal4TensorCapable ?? false)
        let mma = supportsSimdgroupMMA ?? (hostCaps?.supportsSimdgroupMMA ?? m4)
        let resolvedMZF = QWMZFMode.resolved(
            requested: explicitMZFMode ?? effCfg.mzfMode,
            capabilities: mzfCapabilities(
                isMultiHeadDirect: mhDirect, indexDim: indexDim, sliceDim: geometry.lsaHeadSliceDim,
                isMetal4TensorCapable: m4, supportsSimdgroupMMA: mma))
        let qIdxStride = mhDirect ? (geometry.qHeads * geometry.lsaHeadSliceDim) : indexDim
        let clampedCtx = max(512, maxContext)
        let chunk = max(32, maxPrefillChunk)
        var rc = 4096
        while rc < chunk * 2 { rc <<= 1 }
        let maxBlocks = max(128, (clampedCtx + 3) / 4)
        let maxSuperblocks = emeans
            ? QWCoarsePoolIndex.maxMacros(forMaxContext: clampedCtx)
            : max(1, (clampedCtx + 511) / 512)
        let plan = geometry.executionPlan
        let physLayers = attnLayers.map { plan.indices.contains($0) ? plan[$0] : $0 }
        let reusePlan = QWLSALoopReusePlan.build(
            physicalLayers: physLayers, enabled: effCfg.crossLoopReuse, stride: effCfg.loopShareStride
        )
        let layout = buildLayoutPlan(
            inDim: geometry.lsaInputDim, indexDim: indexDim, ringCap: rc,
            maxBlocks: maxBlocks, maxSuperblocks: maxSuperblocks, maxBuckets: maxSuperblocks * 64,
            listStride: max(512, effCfg.maxTotalSelectedBlocks), maxPrefillChunk: chunk,
            emeans: emeans, physicalLayers: physLayers, reusePlan: reusePlan,
            qIndexStride: qIdxStride, isMultiHeadDirect: mhDirect,
            qHeads: geometry.qHeads, kvHeads: geometry.kvHeads, sliceDim: geometry.lsaHeadSliceDim,
            budgetBlocks: effCfg.budgetBlocks,
            usePolarSidecars: resolvedMZF.usesPolarSidecars,
            isLayerSlidingWindow: swFlags
        )
        let coarseExtra = emeans ? (maxSuperblocks * 4 * physLayers.count) : 0
        return layout.totalBytes + coarseExtra
    }
}
