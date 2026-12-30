// QWHCAAttnOperator.swift — Hybrid Compressed Attention (HCA) GPU operator:
// per-HCA-layer SWA ring, 128:1 channel-wise softmax compressor cache, optional
// Weight-SVD LSA + e-means coarse pool index (>262K tokens), Split-K decode MQA,
// fused 8x8 MMA VHA + inverse YaRN RoPE, and 3D-batched grouped low-rank wo_a.

import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWKV
import QWQuant
import QWGEMM

public final class QWHCAAttnOperator: @unchecked Sendable {
    public let geometry: QWModelGeometry
    public let hcaConfig: QWModelDescriptor.HCAConfig
    public let lsaConfig: QWLSAConfig
    public let mzfMode: QWMZFMode
    public let kvMode: QWKVMode
    internal let kvModeCode: UInt32
    public let compRowBytes: Int
    public let maxContext: Int
    public let maxPrefillChunk: Int
    public let qHeads: Int
    public let headDim: Int
    public let nopeDim: Int
    public let ropeDim: Int
    public let qLoraRank: Int
    public let oGroups: Int
    public let oLoraRank: Int
    public let groupIn: Int
    public let compressRatio: Int
    public let layerCompressRatios: [Int]
    public let poolShift: Int
    public let slidingWindow: Int
    public let indexDim: Int
    public let lsaBudgetBlocks: Int
    public let compBudget: Int
    public let listStride: Int
    public let ringCap: Int
    public let maxCompBlocks: Int
    public let selectBatchRows: Int
    public let inStride: Int
    public let qUpStride: Int
    public let oGateOffset: Int
    public let zOutStride: Int
    public let ropeMscale: Float
    public let swaRopeMscale: Float
    public let attnSplits: Int
    public let lsaAllocated: Bool
    public let learnedIndexerAllocated: Bool
    public let idxBatchRows: Int
    public let idxScoreStride: Int
    public let candStride: Int
    public var emeansCoarseEnabled: Bool

    public let region: QWMRegion
    public let layers: [LayerState]
    public weak var stateOwner: AnyObject? {
        didSet {
            if stateOwner !== oldValue { resetCoarseWatermarks() }
        }
    }

    public let fusedInScratch: QWTensorValue
    public let qrScratch: QWTensorValue
    public let qUpGateScratch: QWTensorValue
    public let attScratch: QWTensorValue
    public let zVhaScratch: QWTensorValue
    public let zGatedScratch: QWTensorValue
    public let invFreqBuf: QWTensorValue
    public let invFreqSWABuf: QWTensorValue
    public let zeroSinkBuf: QWTensorValue
    internal let partOScratch: QWTensorValue
    internal let partMLScratch: QWTensorValue
    public let qIdxScratch: QWTensorValue?
    public let idxQScratch: QWTensorValue?
    public let idxWScratch: QWTensorValue?
    internal let idxScoreScratch: QWTensorValue?
    internal let topkPartScoresScratch: QWTensorValue?
    internal let topkPartIdxScratch: QWTensorValue?
    internal let zonoQScratch: QWTensorValue?
    internal let zonoWScratch: QWTensorValue?
    public let candBlocksScratch: QWTensorValue?
    public let candBlockCountScratch: QWTensorValue?
    public let blockListScratch: QWTensorValue?
    public let blockCountScratch: QWTensorValue?
    internal let coarsePipeline: QWCoarseSelectionPipeline?

    internal let hal: QWHal
    internal let psoInPrep: any MTLComputePipelineState
    internal let psoCompressBlocks: any MTLComputePipelineState
    internal let psoQPrep: any MTLComputePipelineState
    internal let psoLsaQPrep: any MTLComputePipelineState
    internal let psoIdxPrep: (any MTLComputePipelineState)?
    internal let psoIdxScoreL1: (any MTLComputePipelineState)?
    internal let psoIdxScoreL2: (any MTLComputePipelineState)?
    internal let psoIdxScoreL1LM4: (any MTLComputePipelineState)?
    internal let psoIdxScoreL2LM4: (any MTLComputePipelineState)?
    internal let psoIdxScoreL1NAXLM4: (any MTLComputePipelineState)?
    internal let psoIdxScoreL2NAXLM4: (any MTLComputePipelineState)?
    internal let psoIdxTopK: (any MTLComputePipelineState)?
    internal let psoIdxTopKPart: (any MTLComputePipelineState)?
    internal let psoIdxTopKMerge: (any MTLComputePipelineState)?
    internal let psoEmeansClearBlk: (any MTLComputePipelineState)?
    internal let psoEmeansScatterCandBlk: (any MTLComputePipelineState)?
    internal let psoZonoPrep: (any MTLComputePipelineState)?
    internal let psoZonoScoreNAXLM4: (any MTLComputePipelineState)?
    internal let psoAttnMMA: any MTLComputePipelineState
    internal let psoAttnNAX: (any MTLComputePipelineState)?
    internal let psoAttnNAXPrefill: (any MTLComputePipelineState)?
    internal let psoAttnCombine: any MTLComputePipelineState
    internal let psoVhaInvRope: any MTLComputePipelineState
    internal let psoVhaInvRopeNAX: (any MTLComputePipelineState)?
    public var hcaVhaNAXEnabled = ProcessInfo.processInfo.environment["QW_HCA_VHA_NAX"] != "0"
    public var hcaWoANAXEnabled = ProcessInfo.processInfo.environment["QW_HCA_WOA_NAX"] != "0"
    internal static let woANaxMinRows = 5
    internal let psoGroupedWoAGemv: any MTLComputePipelineState
    internal let psoGroupedWoAGemvHQ4: any MTLComputePipelineState
    internal let psoGroupedWoAGemvAQ8: any MTLComputePipelineState
    internal let psoGroupedWoAGemvAQ4: any MTLComputePipelineState
    internal let psoGroupedWoAGemvSub2: any MTLComputePipelineState
    internal let psoGroupedWoAGemvMR: any MTLComputePipelineState
    internal let psoGroupedWoAGemvMRHQ4: any MTLComputePipelineState
    internal let psoGroupedWoAGemvMRAQ8: any MTLComputePipelineState
    internal let psoGroupedWoAGemvMRAQ4: any MTLComputePipelineState
    internal let psoGroupedWoAGemvMRSub2: any MTLComputePipelineState
    internal let psoGroupedWoAMMA: any MTLComputePipelineState
    internal let psoGroupedWoAMMASub2: any MTLComputePipelineState
    internal let psoGroupedWoANAX: (any MTLComputePipelineState)?
    internal let psoGroupedWoANAXHQ4: (any MTLComputePipelineState)?
    internal let psoGroupedWoANAXAQ8: (any MTLComputePipelineState)?
    internal let psoGroupedWoANAXAQ4: (any MTLComputePipelineState)?
    internal let psoGroupedWoANAXShvq4: (any MTLComputePipelineState)?
    internal let psoGroupedWoANAXSub2: (any MTLComputePipelineState)?
    internal let psoGroupedWoANAXT16: (any MTLComputePipelineState)?
    internal let psoGroupedWoANAXT16Shvq4: (any MTLComputePipelineState)?
    internal let psoGroupedWoANAXT16Sub2: (any MTLComputePipelineState)?

    public func resetCoarseWatermarks() {
        coarsePipeline?.resetWatermarks()
    }

    public func truncatePosition(_ validPosition: Int) {
        if learnedIndexerAllocated, let cp = coarsePipeline {
            for i in layers.indices where layers[i].isKVSource && layers[i].compressRatio.nonzeroBitCount == 1 {
                cp.clampWatermark(layerIndex: i, pos0: max(0, validPosition), poolShift: layers[i].compressRatio.trailingZeroBitCount)
            }
        } else {
            coarsePipeline?.truncatePosition(validPosition, poolShift: poolShift)
        }
    }

    /// Resolves per-layer HCA compression ratio via physical layer (`hcaConfig.compressRatio(forLayer:)`) or HCA slot.
    public func compressRatio(forHcaLayer hcaLayer: Int, physicalLayer: Int? = nil) -> Int {
        if let physicalLayer {
            let r = hcaConfig.compressRatio(forLayer: physicalLayer)
            return hcaConfig.allowZeroCompressRatio ? max(0, r) : max(1, r)
        }
        if hcaLayer >= 0, hcaLayer < layerCompressRatios.count { return layerCompressRatios[hcaLayer] }
        return compressRatio
    }

    public static func makeIfEnabled(hal: QWHal,
                                     geometry: QWModelGeometry,
                                     hcaLayers: [Int],
                                     maxContext: Int,
                                     maxPrefillChunk: Int = 512,
                                     lsaConfig: QWLSAConfig = QWLSAConfig(),
                                     indexDim: Int = QWLSAConfig.defaultIndexDim,
                                     extraHcaLayers: Int = 0,
                                     kvMode: QWKVMode = .f16,
                                     mzfMode: QWMZFMode? = nil) throws -> QWHCAAttnOperator? {
        guard geometry.hcaConfig != nil, !hcaLayers.isEmpty else { return nil }
        return try QWHCAAttnOperator(
            hal: hal,
            geometry: geometry,
            numHcaLayers: hcaLayers.count + max(0, extraHcaLayers),
            maxContext: maxContext,
            maxPrefillChunk: maxPrefillChunk,
            lsaConfig: lsaConfig,
            indexDim: indexDim,
            hcaLayers: hcaLayers,
            kvMode: kvMode,
            mzfMode: mzfMode
        )
    }

    /// Learned 128-dim HCA indexers (<= 64 heads) support MZF Polar-LM4 + NAX/MMA acceleration.
    public static func supportsMZF(
        hca: QWModelDescriptor.HCAConfig,
        isMetal4TensorCapable: Bool = true,
        supportsSimdgroupMMA: Bool = true
    ) -> Bool {
        QWMZFPolicy.hcaCapabilities(
            hca: hca,
            isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA
        ).supportsPolar
    }

    public static func resolveMZFMode(
        requested: QWMZFMode,
        hca: QWModelDescriptor.HCAConfig,
        isMetal4TensorCapable: Bool = QWDeviceCaps.current?.isMetal4TensorCapable == true,
        supportsSimdgroupMMA: Bool = QWDeviceCaps.current?.supportsSimdgroupMMA == true,
        m1m4UMAPromote: Bool = false
    ) -> QWMZFMode {
        let caps = QWMZFPolicy.hcaCapabilities(
            hca: hca,
            isMetal4TensorCapable: isMetal4TensorCapable,
            supportsSimdgroupMMA: supportsSimdgroupMMA,
            m1m4UMAPromote: m1m4UMAPromote
        )
        return QWMZFMode.resolved(requested: requested, capabilities: caps)
    }

    /// High-compression HCA (`compressRatio >= 4`, e.g. `128:1`) stays lossless `f16`;
    /// low-compression `1:1`/`2:1` HCA honors requested `f16`/`q8`/`q4` compressed KV precision.
    public static func effectiveCompKVMode(
        hca: QWModelDescriptor.HCAConfig,
        requested: QWKVMode
    ) -> QWKVMode {
        let minRatio = hca.compressRatios.filter { $0 > 0 }.min() ?? hca.defaultCompressRatio
        return minRatio <= 2 ? requested : .f16
    }

    public init(hal: QWHal,
                geometry: QWModelGeometry,
                numHcaLayers: Int,
                maxContext: Int,
                maxPrefillChunk: Int = 512,
                lsaConfig: QWLSAConfig = QWLSAConfig(),
                indexDim: Int = QWLSAConfig.defaultIndexDim,
                lsaBudgetBlocksOverride: Int? = nil,
                hcaLayers: [Int]? = nil,
                kvMode: QWKVMode = .f16,
                mzfMode: QWMZFMode? = nil) throws {
        guard let hca = geometry.hcaConfig else {
            throw QWAllocError.outOfSpace(region: "hca-cache", asked: 0, free: 0)
        }
        let effKVMode = Self.effectiveCompKVMode(hca: hca, requested: kvMode)
        let effMZFMode = Self.resolveMZFMode(
            requested: mzfMode ?? lsaConfig.mzfMode,
            hca: hca,
            isMetal4TensorCapable: hal.caps.isMetal4TensorCapable,
            supportsSimdgroupMMA: hal.caps.supportsSimdgroupMMA
        )
        self.hal = hal
        self.geometry = geometry
        self.hcaConfig = hca
        self.lsaConfig = lsaConfig
        self.mzfMode = effMZFMode
        self.kvMode = effKVMode
        self.kvModeCode = effKVMode == .q8 ? 1 : (effKVMode == .q4 ? 2 : 0)
        self.maxContext = max(64, maxContext)
        self.maxPrefillChunk = max(16, maxPrefillChunk)
        self.qHeads = hca.qHeads
        self.headDim = hca.headDim
        self.compRowBytes = {
            switch effKVMode {
            case .f16: return hca.headDim * 2
            case .q8: return hca.headDim + (hca.headDim / 32) * 2
            case .q4: return (hca.headDim / 2) + (hca.headDim / 32) * 4
            }
        }()
        self.nopeDim = hca.qkNopeHeadDim
        self.ropeDim = hca.qkRopeHeadDim
        self.qLoraRank = hca.qLoraRank
        self.oGroups = max(1, hca.oGroups)
        self.oLoraRank = hca.oLoraRank
        self.groupIn = (self.qHeads / self.oGroups) * self.headDim
        let inferredLayers: [Int] = hcaLayers
            ?? (0..<geometry.numLayers).filter { geometry.isCompressedAttention($0) }
        var perLayerPhys: [Int] = []
        var perLayerRatios: [Int] = []
        perLayerPhys.reserveCapacity(numHcaLayers)
        perLayerRatios.reserveCapacity(numHcaLayers)
        for i in 0..<numHcaLayers {
            let phys = (i < inferredLayers.count) ? inferredLayers[i] : i
            perLayerPhys.append(phys)
            let rawR = hca.compressRatio(forLayer: phys)
            perLayerRatios.append(hca.allowZeroCompressRatio ? max(0, rawR) : max(1, rawR))
        }
        self.layerCompressRatios = perLayerRatios
        let positiveRatios = perLayerRatios.filter { $0 > 0 }
        let minRatio = max(1, positiveRatios.min() ?? max(1, hca.defaultCompressRatio))
        let maxRatio = max(1, positiveRatios.max() ?? max(1, hca.defaultCompressRatio))
        self.compressRatio = max(1, hca.defaultCompressRatio)
        self.poolShift = self.compressRatio > 1 ? self.compressRatio.trailingZeroBitCount : 0
        self.slidingWindow = max(1, hca.slidingWindow)
        self.indexDim = hca.hasLearnedIndexer ? hca.indexHeadDim : max(16, min(64, indexDim))

        let defaultBlkBudget = min(QWCoarsePoolIndex.maxBudgetBlocks,
                                   max(1, lsaConfig.isEnabled ? lsaConfig.budgetBlocks : 2048))
        let blkBudget = min(QWCoarsePoolIndex.maxBudgetBlocks,
                            max(1, lsaBudgetBlocksOverride ?? defaultBlkBudget))
        self.lsaBudgetBlocks = blkBudget
        self.compBudget = hca.hasLearnedIndexer ? max(1, hca.indexTopK) : (1 + blkBudget)
        self.listStride = max(64, ((self.compBudget + 63) & ~63))

        let minRing = max(self.slidingWindow, maxRatio) + max(32, self.maxPrefillChunk)
        var rc = 256
        while rc < minRing { rc <<= 1 }
        self.ringCap = rc
        self.maxCompBlocks = max(16, (self.maxContext + minRatio - 1) / minRatio)
        self.selectBatchRows = min(self.maxPrefillChunk, Self.maxSelectBatchRows)
        self.inStride = self.qLoraRank + 3 * self.headDim
        self.oGateOffset = self.qHeads * self.headDim
        self.qUpStride = hca.hasOutputGate ? (self.oGateOffset + self.oGroups * self.oLoraRank) : self.oGateOffset
        self.zOutStride = self.oGroups * self.oLoraRank

        let (invFreqArr, mscale) = QWModelDescriptor.computeRopeInvFreq(
            rotaryDim: self.ropeDim,
            base: hca.compressRopeTheta,
            yarn: hca.yarn
        )
        self.ropeMscale = mscale
        let (swaInvFreqArr, swaMscale) = QWModelDescriptor.computeRopeInvFreq(
            rotaryDim: self.ropeDim,
            base: hca.swaRopeTheta ?? geometry.ropeTheta,
            yarn: nil
        )
        self.swaRopeMscale = swaMscale

        let hcaUseNAX = hal.caps.isMetal4TensorCapable && self.headDim == 512 && self.qHeads % 16 == 0
        let splits = Int(ProcessInfo.processInfo.environment["QW_HCA_ATTN_SPLIT"] ?? "")
            ?? QWAttnSplitPolicy.hcaDefaultSplits(
                gpuCores: hal.caps.gpuCores, qHeads: self.qHeads, hgPerTG: hcaUseNAX ? 32 : 16)
        self.attnSplits = (self.headDim >= 128 && self.headDim <= 512 && self.headDim % 128 == 0 && self.qHeads % 16 == 0)
            ? max(1, min(32, splits)) : 1

        self.psoInPrep = try hal.pipeline("qwg_hca_in_prep")
        self.psoCompressBlocks = try hal.pipeline("qwg_hca_compress_blocks")
        self.psoQPrep = try hal.pipeline("qwg_hca_q_prep")
        self.psoLsaQPrep = try hal.pipeline("qwg_hca_lsa_q_prep")
        if hca.hasLearnedIndexer {
            self.psoIdxPrep = try hal.pipeline("qwg_hca_idx_prep")
            self.psoIdxScoreL1 = try hal.pipeline("qwg_hca_idx_score_l1")
            self.psoIdxScoreL2 = try hal.pipeline("qwg_hca_idx_score_l2")
            self.psoIdxTopK = try hal.pipeline("qwg_hca_idx_topk")
            self.psoIdxTopKPart = try hal.pipeline("qwg_hca_idx_topk_part")
            self.psoIdxTopKMerge = try hal.pipeline("qwg_hca_idx_topk_merge")
            self.psoEmeansClearBlk = try hal.pipeline("qwg_hca_emeans_clear_blk_scores")
            self.psoEmeansScatterCandBlk = try hal.pipeline("qwg_hca_emeans_scatter_cand_blocks")
            if effMZFMode.usesPolarSidecars {
                self.psoIdxScoreL1LM4 = try hal.pipeline("qwg_hca_mzf_idx_score_l1_lm4")
                self.psoIdxScoreL2LM4 = try hal.pipeline("qwg_hca_mzf_idx_score_l2_lm4")
                self.psoIdxScoreL1NAXLM4 = hal.caps.isMetal4TensorCapable
                    ? try hal.pipeline("qwg_hca_mzf_idx_score_l1_nax_lm4") : nil
                self.psoIdxScoreL2NAXLM4 = hal.caps.isMetal4TensorCapable
                    ? try hal.pipeline("qwg_hca_mzf_idx_score_l2_nax_lm4") : nil
                let canZono = hal.caps.isMetal4TensorCapable && hca.indexHeadDim == 128
                    && hca.indexHeads > 16 && hca.indexHeads <= 64
                self.psoZonoPrep = canZono ? try hal.pipeline("qwg_mla_mzf_zonocone_prep") : nil
                self.psoZonoScoreNAXLM4 = canZono ? try hal.pipeline("qwg_mla_mzf_score_zonocone8_nax_lm4") : nil
            } else {
                self.psoIdxScoreL1LM4 = nil
                self.psoIdxScoreL2LM4 = nil
                self.psoIdxScoreL1NAXLM4 = nil
                self.psoIdxScoreL2NAXLM4 = nil
                self.psoZonoPrep = nil
                self.psoZonoScoreNAXLM4 = nil
            }
        } else {
            self.psoIdxPrep = nil
            self.psoIdxScoreL1 = nil
            self.psoIdxScoreL2 = nil
            self.psoIdxScoreL1LM4 = nil
            self.psoIdxScoreL2LM4 = nil
            self.psoIdxScoreL1NAXLM4 = nil
            self.psoIdxScoreL2NAXLM4 = nil
            self.psoIdxTopK = nil
            self.psoIdxTopKPart = nil
            self.psoIdxTopKMerge = nil
            self.psoEmeansClearBlk = nil
            self.psoEmeansScatterCandBlk = nil
            self.psoZonoPrep = nil
            self.psoZonoScoreNAXLM4 = nil
        }
        self.psoAttnMMA = try hal.pipeline("qwg_hca_attn_mma")
        let hcaKVCode = UInt8(min(2, max(0, self.kvModeCode)))
        self.psoAttnNAX = hal.caps.isMetal4TensorCapable ? try hal.pipeline("qwg_hca_attn_nax", kvModeCode: hcaKVCode) : nil
        self.psoAttnNAXPrefill = hal.caps.isMetal4TensorCapable ? try hal.pipeline("qwg_hca_attn_nax_prefill", kvModeCode: hcaKVCode) : nil
        self.psoAttnCombine = try hal.pipeline("qwg_hca_attn_combine")
        self.psoVhaInvRope = try hal.pipeline("qwg_hca_vha_invrope")
        self.psoVhaInvRopeNAX = hal.caps.isMetal4TensorCapable ? try hal.pipeline("qwg_hca_vha_invrope_nax") : nil
        self.psoGroupedWoAGemv = try hal.pipeline("qwg_hca_grouped_wo_a_gemv")
        self.psoGroupedWoAGemvHQ4 = try hal.pipeline("qwg_hca_grouped_wo_a_gemv_hq4")
        self.psoGroupedWoAGemvAQ8 = try hal.pipeline("qwg_hca_grouped_wo_a_gemv_aq8")
        self.psoGroupedWoAGemvAQ4 = try hal.pipeline("qwg_hca_grouped_wo_a_gemv_aq4")
        self.psoGroupedWoAGemvSub2 = try hal.pipeline("qwg_hca_grouped_wo_a_gemv_sub2")
        self.psoGroupedWoAGemvMR = try hal.pipeline("qwg_hca_grouped_wo_a_gemv_mr")
        self.psoGroupedWoAGemvMRHQ4 = try hal.pipeline("qwg_hca_grouped_wo_a_gemv_mr_hq4")
        self.psoGroupedWoAGemvMRAQ8 = try hal.pipeline("qwg_hca_grouped_wo_a_gemv_mr_aq8")
        self.psoGroupedWoAGemvMRAQ4 = try hal.pipeline("qwg_hca_grouped_wo_a_gemv_mr_aq4")
        self.psoGroupedWoAGemvMRSub2 = try hal.pipeline("qwg_hca_grouped_wo_a_gemv_mr_sub2")
        self.psoGroupedWoAMMA = try hal.pipeline("qwg_hca_grouped_wo_a_mma")
        self.psoGroupedWoAMMASub2 = try hal.pipeline("qwg_hca_grouped_wo_a_mma_sub2")
        self.psoGroupedWoANAX = hal.caps.isMetal4TensorCapable
            ? try hal.pipeline("qwg_hca_grouped_wo_a_nax") : nil
        self.psoGroupedWoANAXHQ4 = hal.caps.isMetal4TensorCapable
            ? try hal.pipeline("qwg_hca_grouped_wo_a_nax_hq4") : nil
        self.psoGroupedWoANAXAQ8 = hal.caps.isMetal4TensorCapable
            ? try hal.pipeline("qwg_hca_grouped_wo_a_nax_aq8") : nil
        self.psoGroupedWoANAXAQ4 = hal.caps.isMetal4TensorCapable
            ? try hal.pipeline("qwg_hca_grouped_wo_a_nax_aq4") : nil
        self.psoGroupedWoANAXShvq4 = hal.caps.isMetal4TensorCapable
            ? try hal.pipeline("qwg_hca_grouped_wo_a_nax_shvq4") : nil
        self.psoGroupedWoANAXSub2 = hal.caps.isMetal4TensorCapable
            ? try hal.pipeline("qwg_hca_grouped_wo_a_nax_sub2") : nil
        self.psoGroupedWoANAXT16 = hal.caps.isMetal4TensorCapable
            ? try hal.pipeline("qwg_hca_grouped_wo_a_nax_t16") : nil
        self.psoGroupedWoANAXT16Shvq4 = hal.caps.isMetal4TensorCapable
            ? try hal.pipeline("qwg_hca_grouped_wo_a_nax_t16_shvq4") : nil
        self.psoGroupedWoANAXT16Sub2 = hal.caps.isMetal4TensorCapable
            ? try hal.pipeline("qwg_hca_grouped_wo_a_nax_t16_sub2") : nil

        let needLearnedIdx = hca.hasLearnedIndexer
        self.learnedIndexerAllocated = needLearnedIdx
        let needLearnedEmeans = needLearnedIdx
            && hca.indexHeadDim == 128
            && hca.indexHeads <= 64
            && self.maxCompBlocks > Self.hcaFlatScoreCap
            && ProcessInfo.processInfo.environment["QW_HCA_EMEANS"] != "0"
        let needLsa = !needLearnedIdx
            && (lsaConfig.mode != .off)
            && (self.compressRatio.nonzeroBitCount == 1)
            && (self.maxCompBlocks > self.compBudget)
        self.lsaAllocated = needLsa
        let loadedCoarse: QWCoarseSelectionPipeline.LoadedPipelines?
        if needLearnedEmeans {
            loadedCoarse = try QWCoarseSelectionPipeline.LoadedPipelines.load(hal: hal, variant: .mla)
        } else if needLsa {
            loadedCoarse = try QWCoarseSelectionPipeline.LoadedPipelines.load(hal: hal, variant: .lsa)
        } else {
            loadedCoarse = nil
        }
        if let rawEnv = ProcessInfo.processInfo.environment["QW_HCA_EMEANS"]?.lowercased() {
            self.emeansCoarseEnabled = (needLsa || needLearnedEmeans) && rawEnv != "0" && rawEnv != "false" && rawEnv != "off"
        } else {
            self.emeansCoarseEnabled = needLsa || needLearnedEmeans
        }

        let candBlocksMax = max(1, hca.candidateTopKBlocks)
        let candSlotCap = candBlocksMax * max(1, hca.candidateBlockSize)
        self.candStride = needLearnedIdx ? max(16, (candBlocksMax + 15) & ~15) : 0
        let cappedL1ScoreCols = needLearnedEmeans ? min(self.maxCompBlocks, Self.hcaFlatScoreCap) : self.maxCompBlocks
        self.idxScoreStride = needLearnedIdx ? max(64, max(cappedL1ScoreCols, candSlotCap)) : 0
        self.idxBatchRows = needLearnedIdx
            ? max(1, min(self.maxPrefillChunk, (8 * 1024 * 1024) / max(256, self.idxScoreStride * 4)))
            : 0

        var cursor = 0
        func align256(_ x: Int) -> Int { (x + 255) & ~255 }
        func reserve(_ bytes: Int) -> Int {
            let off = cursor
            cursor = align256(cursor + max(256, bytes))
            return off
        }

        let minPositiveShift = minRatio > 1 ? minRatio.trailingZeroBitCount : 0
        let maxMacros = needLearnedEmeans
            ? QWCoarsePoolIndex.maxMacros(forMaxContext: self.maxContext, poolShift: minPositiveShift)
            : (needLsa ? QWCoarsePoolIndex.maxMacros(forMaxContext: self.maxContext, poolShift: self.poolShift) : 0)
        let dummyOff = reserve(256)

        var physToHca: [Int: Int] = [:]
        for i in 0..<numHcaLayers { physToHca[perLayerPhys[i]] = i }

        struct LayerOffs {
            let phys: Int
            let ratio: Int
            let isKVSource: Bool
            let kvSourceHca: Int
            let paddedSlots: Int
            let swa: Int
            let kvPend: Int
            let scPend: Int
            let comp: Int
            let pooled: Int
            let pooledPolarRmsOff: Int
            let csr: QWCoarseSelectionPipeline.CSROffsets
        }
        var layerOffs: [LayerOffs] = []
        layerOffs.reserveCapacity(numHcaLayers)
        for i in 0..<numHcaLayers {
            let phys = perLayerPhys[i]
            let ratio = perLayerRatios[i]
            let isSrc = ratio > 0 && hca.isKVSource(layer: phys)
            let srcPhys = hca.kvSourceLayer(forLayer: phys)
            let srcHca = srcPhys.flatMap { physToHca[$0] } ?? i
            let swaOff = reserve(self.ringCap * self.headDim * 2)
            let layerSlots = isSrc ? max(16, ((self.maxContext + ratio - 1) / ratio + 7) & ~7) : 0
            let kvPendOff = isSrc ? reserve(self.ringCap * self.headDim * 4) : dummyOff
            let scPendOff = (isSrc && ratio > 1) ? reserve(self.ringCap * self.headDim * 4) : dummyOff
            let compOff = isSrc ? reserve(layerSlots * self.compRowBytes) : dummyOff
            let pOff: Int
            let pPolarRmsOff: Int
            if isSrc && needLearnedIdx && effMZFMode.usesPolarSidecars {
                let slab = QWPolarSlabLayout.alignedSlab(rows: layerSlots, dim: self.indexDim)
                pOff = reserve(slab.totalBytes)
                pPolarRmsOff = slab.scaleByteOff
            } else if isSrc && (needLsa || needLearnedIdx) {
                pOff = reserve(layerSlots * self.indexDim * 2)
                pPolarRmsOff = 0
            } else {
                pOff = 0
                pPolarRmsOff = 0
            }
            let layerMacros = (isSrc && needLearnedEmeans && ratio.nonzeroBitCount == 1)
                ? QWCoarsePoolIndex.maxMacros(forMaxContext: self.maxContext, poolShift: ratio.trailingZeroBitCount)
                : (isSrc && needLsa ? maxMacros : 0)
            let csr = QWCoarseSelectionPipeline.CSROffsets.reserve(
                enabled: layerMacros > 0, maxMacros: layerMacros, indexDim: self.indexDim, reserve: reserve)
            layerOffs.append(LayerOffs(
                phys: phys, ratio: ratio, isKVSource: isSrc, kvSourceHca: srcHca,
                paddedSlots: layerSlots, swa: swaOff, kvPend: kvPendOff, scPend: scPendOff,
                comp: compOff, pooled: pOff, pooledPolarRmsOff: pPolarRmsOff, csr: csr
            ))
        }

        let maxT = self.maxPrefillChunk
        let fusedInOff = reserve(maxT * self.inStride * 2)
        let qrOff = reserve(maxT * self.qLoraRank * 2)
        let qUpOff = reserve(maxT * self.qUpStride * 2)
        let attOff = reserve(maxT * self.qHeads * self.headDim * 2)
        let zVhaOff = reserve(maxT * self.qHeads * self.headDim * 2)
        let zGatedOff = reserve(maxT * self.zOutStride * 2)
        let invFreqCount = max(1, invFreqArr.count)
        let invFreqOff = reserve(invFreqCount * 4)
        let swaInvFreqCount = max(1, swaInvFreqArr.count)
        let swaInvFreqOff = reserve(swaInvFreqCount * 4)
        let zeroSinkCount = max(16, self.qHeads)
        let zeroSinkOff = reserve(zeroSinkCount * 4)
        let splitRows = min(maxT, Self.splitMaxRows) * max(1, self.attnSplits) * self.qHeads
        let partOOff = reserve(self.attnSplits > 1 ? splitRows * self.headDim * 2 : 0)
        let partMLOff = reserve(self.attnSplits > 1 ? splitRows * 8 : 0)

        let qIdxOff = needLsa ? reserve(maxT * self.indexDim * 2) : 0
        let idxQOff = needLearnedIdx ? reserve(maxT * hca.indexHeads * hca.indexHeadDim * 2) : 0
        let idxWOff = needLearnedIdx ? reserve(maxT * hca.indexHeads * 4) : 0
        let idxScoreOff = needLearnedIdx ? reserve(self.idxBatchRows * self.idxScoreStride * 4) : 0
        let maxTopKPartPerRow = 8 * min(2048, max(hca.indexTopK, hca.candidateTopKBlocks))
        let topkPartRows = min(Self.topKMultiTGBatchCap, max(1, self.idxBatchRows))
        let topkPartScoresOff = needLearnedIdx ? reserve(topkPartRows * maxTopKPartPerRow * 4) : 0
        let topkPartIdxOff = needLearnedIdx ? reserve(topkPartRows * maxTopKPartPerRow * 4) : 0
        let hasZono = needLearnedIdx && self.psoZonoPrep != nil
        let zonoQOff = hasZono ? reserve(maxT * 8 * 128 * 2) : 0
        let zonoWOff = hasZono ? reserve(maxT * 8 * 4) : 0
        let hasCand = needLearnedIdx && hca.candidateSourceLayerId != nil
        let candBlocksOff = hasCand ? reserve(maxT * self.candStride * 4) : 0
        let candCountOff = hasCand ? reserve(maxT * 4) : 0
        let needLists = needLsa || needLearnedIdx
        let listOff = needLists ? reserve(maxT * self.listStride * 4) : 0
        let countOff = needLists ? reserve(maxT * 4) : 0
        let maxClusters = maxMacros * QWCoarsePoolIndex.clustersPerMacro
        let activeCandCap = needLearnedEmeans ? Self.learnedEmeansCandCap : Self.emeansCandCap
        let coarseScratchOffs = QWCoarseSelectionPipeline.ScratchOffsets.reserve(
            enabled: needLsa || needLearnedEmeans, maxBatchRows: self.selectBatchRows,
            maxClusters: maxClusters, candCap: activeCandCap, reserve: reserve)

        let totalBytes = max(4096, cursor)
        guard let buf = hal.device.makeBuffer(length: totalBytes, options: .storageModeShared) else {
            throw QWAllocError.outOfSpace(region: "hca-cache", asked: totalBytes, free: 0)
        }
        buf.label = "hca-cache"
        withExtendedLifetime(buf) {
            let bufPtr = buf.contents()
            memset(bufPtr, 0, totalBytes)
            invFreqArr.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let src = raw.baseAddress, !raw.isEmpty {
                    bufPtr.advanced(by: invFreqOff).copyMemory(from: src, byteCount: raw.count)
                }
            }
            swaInvFreqArr.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let src = raw.baseAddress, !raw.isEmpty {
                    bufPtr.advanced(by: swaInvFreqOff).copyMemory(from: src, byteCount: raw.count)
                }
            }
            let negInf = Array(repeating: -Float.infinity, count: zeroSinkCount)
            negInf.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let src = raw.baseAddress {
                    bufPtr.advanced(by: zeroSinkOff).copyMemory(from: src, byteCount: raw.count)
                }
            }
        }
        let reg = QWMRegion(buffer: buf, base: 0, length: totalBytes)
        self.region = reg

        var builtLayers: [LayerState] = []
        builtLayers.reserveCapacity(numHcaLayers)
        for i in 0..<numHcaLayers {
            let o = layerOffs[i]
            let srcO = (o.ratio > 0 && !o.isKVSource && o.kvSourceHca < layerOffs.count) ? layerOffs[o.kvSourceHca] : o
            let slots = max(1, srcO.paddedSlots)
            let srcMacros = (srcO.isKVSource && needLearnedEmeans && srcO.ratio.nonzeroBitCount == 1)
                ? QWCoarsePoolIndex.maxMacros(forMaxContext: self.maxContext, poolShift: srcO.ratio.trailingZeroBitCount)
                : ((srcO.isKVSource && needLsa) ? maxMacros : 0)
            let csr: QWCoarsePoolIndex.LayerCSR? = srcMacros > 0
                ? srcO.csr.makeLayerCSR(region: reg, maxMacros: srcMacros, indexDim: self.indexDim)
                : nil
            let pKeys: QWTensorValue?
            if srcO.isKVSource && needLearnedIdx && srcO.pooledPolarRmsOff > 0 {
                pKeys = QWTensorValue(
                    region: reg, offset: srcO.pooled,
                    shape: QWTensorShape([(srcO.pooledPolarRmsOff + slots * 2) / 2], .f16)
                )
            } else if srcO.isKVSource && (needLsa || needLearnedIdx) {
                pKeys = QWTensorValue(region: reg, offset: srcO.pooled, shape: QWTensorShape([slots, self.indexDim], .f16))
            } else {
                pKeys = nil
            }
            let compShape = effKVMode == .f16
                ? QWTensorShape([slots, self.headDim], .f16)
                : QWTensorShape([slots * (self.compRowBytes / 2)], .f16)
            builtLayers.append(LayerState(
                hcaLayerIndex: i,
                physicalLayer: o.phys,
                compressRatio: o.ratio,
                isKVSource: o.isKVSource,
                kvSourceHcaLayer: o.kvSourceHca,
                maxCompSlots: srcO.paddedSlots,
                swaKV: QWTensorValue(region: reg, offset: o.swa, shape: QWTensorShape([self.ringCap, self.headDim], .f16)),
                compKvPend: QWTensorValue(region: reg, offset: srcO.kvPend, shape: QWTensorShape([self.ringCap, self.headDim], .f32)),
                compScorePend: QWTensorValue(region: reg, offset: srcO.scPend, shape: QWTensorShape([self.ringCap, self.headDim], .f32)),
                compKV: QWTensorValue(region: reg, offset: srcO.comp, shape: compShape),
                pooledKeys: pKeys,
                pooledPolarRmsByteOff: srcO.pooledPolarRmsOff,
                coarseCSR: csr
            ))
        }
        self.layers = builtLayers

        self.fusedInScratch = QWTensorValue(region: reg, offset: fusedInOff, shape: QWTensorShape([maxT, self.inStride], .f16))
        self.qrScratch = QWTensorValue(region: reg, offset: qrOff, shape: QWTensorShape([maxT, self.qLoraRank], .f16))
        self.qUpGateScratch = QWTensorValue(region: reg, offset: qUpOff, shape: QWTensorShape([maxT, self.qUpStride], .f16))
        self.attScratch = QWTensorValue(region: reg, offset: attOff, shape: QWTensorShape([maxT, self.qHeads * self.headDim], .f16))
        self.zVhaScratch = QWTensorValue(region: reg, offset: zVhaOff, shape: QWTensorShape([maxT, self.qHeads * self.headDim], .f16))
        self.zGatedScratch = QWTensorValue(region: reg, offset: zGatedOff, shape: QWTensorShape([maxT, self.zOutStride], .f16))
        self.invFreqBuf = QWTensorValue(region: reg, offset: invFreqOff, shape: QWTensorShape([invFreqCount], .f32))
        self.invFreqSWABuf = QWTensorValue(region: reg, offset: swaInvFreqOff, shape: QWTensorShape([swaInvFreqCount], .f32))
        self.zeroSinkBuf = QWTensorValue(region: reg, offset: zeroSinkOff, shape: QWTensorShape([zeroSinkCount], .f32))
        self.partOScratch = QWTensorValue(region: reg, offset: partOOff, shape: QWTensorShape([max(1, splitRows), self.headDim], .f16))
        self.partMLScratch = QWTensorValue(region: reg, offset: partMLOff, shape: QWTensorShape([max(1, splitRows), 2], .f32))

        if needLearnedIdx {
            self.qIdxScratch = nil
            self.idxQScratch = QWTensorValue(region: reg, offset: idxQOff, shape: QWTensorShape([maxT, hca.indexHeads * hca.indexHeadDim], .f16))
            self.idxWScratch = QWTensorValue(region: reg, offset: idxWOff, shape: QWTensorShape([maxT, hca.indexHeads], .f32))
            self.idxScoreScratch = QWTensorValue(region: reg, offset: idxScoreOff, shape: QWTensorShape([self.idxBatchRows, self.idxScoreStride], .f32))
            self.topkPartScoresScratch = QWTensorValue(region: reg, offset: topkPartScoresOff, shape: QWTensorShape([topkPartRows, maxTopKPartPerRow], .i32))
            self.topkPartIdxScratch = QWTensorValue(region: reg, offset: topkPartIdxOff, shape: QWTensorShape([topkPartRows, maxTopKPartPerRow], .i32))
            self.zonoQScratch = hasZono ? QWTensorValue(region: reg, offset: zonoQOff, shape: QWTensorShape([maxT, 8 * 128], .f16)) : nil
            self.zonoWScratch = hasZono ? QWTensorValue(region: reg, offset: zonoWOff, shape: QWTensorShape([maxT, 8], .f32)) : nil
            self.candBlocksScratch = hasCand ? QWTensorValue(region: reg, offset: candBlocksOff, shape: QWTensorShape([maxT, self.candStride], .i32)) : nil
            self.candBlockCountScratch = hasCand ? QWTensorValue(region: reg, offset: candCountOff, shape: QWTensorShape([maxT], .i32)) : nil
            self.blockListScratch = QWTensorValue(region: reg, offset: listOff, shape: QWTensorShape([maxT, self.listStride], .i32))
            self.blockCountScratch = QWTensorValue(region: reg, offset: countOff, shape: QWTensorShape([maxT], .i32))
            if let loadedCoarse, needLearnedEmeans {
                let cScratch = coarseScratchOffs.makeScratch(
                    region: reg, maxBatchRows: self.selectBatchRows,
                    maxClusters: maxClusters, candCap: activeCandCap)
                self.coarsePipeline = QWCoarseSelectionPipeline(
                    variant: .mla, loaded: loadedCoarse, scratch: cScratch, layerCount: numHcaLayers)
            } else {
                self.coarsePipeline = nil
            }
        } else if let loadedCoarse, needLsa {
            self.qIdxScratch = QWTensorValue(region: reg, offset: qIdxOff, shape: QWTensorShape([maxT, self.indexDim], .f16))
            self.idxQScratch = nil
            self.idxWScratch = nil
            self.idxScoreScratch = nil
            self.topkPartScoresScratch = nil
            self.topkPartIdxScratch = nil
            self.zonoQScratch = nil
            self.zonoWScratch = nil
            self.candBlocksScratch = nil
            self.candBlockCountScratch = nil
            self.blockListScratch = QWTensorValue(region: reg, offset: listOff, shape: QWTensorShape([maxT, self.listStride], .i32))
            self.blockCountScratch = QWTensorValue(region: reg, offset: countOff, shape: QWTensorShape([maxT], .i32))
            let cScratch = coarseScratchOffs.makeScratch(
                region: reg, maxBatchRows: self.selectBatchRows,
                maxClusters: maxClusters, candCap: Self.emeansCandCap)
            self.coarsePipeline = QWCoarseSelectionPipeline(
                variant: .lsa, loaded: loadedCoarse, scratch: cScratch, layerCount: numHcaLayers)
        } else {
            self.qIdxScratch = nil
            self.idxQScratch = nil
            self.idxWScratch = nil
            self.idxScoreScratch = nil
            self.topkPartScoresScratch = nil
            self.topkPartIdxScratch = nil
            self.zonoQScratch = nil
            self.zonoWScratch = nil
            self.candBlocksScratch = nil
            self.candBlockCountScratch = nil
            self.blockListScratch = nil
            self.blockCountScratch = nil
            self.coarsePipeline = nil
        }
    }

}
