// QWMLAAttnOperator.swift — Matrix-Absorbed Multi-head Latent Attention GPU operator
// supporting both NoPE MLA + Key-Pool(4) (GLM-5.x) and Decoupled-RoPE MLA-DSA (ERNIE-5.5).
// Manages per-MLA-layer indexer rings/pools, optional decoupled k_pe cache, e-means CSR,
// and shared latent/query/attention scratch in a single preallocated Metal region.

import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWQuant
import QWGEMM
import QWKV

public final class QWMLAAttnOperator: @unchecked Sendable {
    public let selectBatchRows: Int

    public let geometry: QWModelGeometry
    public let isDecoupledDSA: Bool
    public let hasIndexer: Bool
    public let isDirectQ: Bool
    public let outputGateMode: QWModelDescriptor.MLAConfig.OutputGateMode
    public let ropeInterleave: Bool
    public let mropeLayout: QWModelDescriptor.MRoPELayout
    public let maxContext: Int
    public let maxPrefillChunk: Int
    public let qHeads: Int
    public let maxQHeads: Int
    public let qLoraRank: Int
    public let kvLoraRank: Int
    public let nopeDim: Int
    public let ropeDim: Int
    public let vHeadDim: Int
    public let idxHeads: Int
    public let idxDim: Int
    public let poolShift: Int
    public let windowTokens: Int
    public let keyCompressorKind: QWModelDescriptor.MLAConfig.KeyCompressorKind
    public let swaInvFreqBuf: QWTensorValue?
    public let useFastHadamard: Bool
    public let ropeMscale: Float
    public let alphaQ: Float
    public let alphaKV: Float
    public let indexerKNormIsRMS: Bool
    public let softmaxScaleOverride: Float?
    public let denseOnly: Bool
    public let oGateInQKV: Bool
    public let mtpDenseOnly: Bool
    public let topKPools: Int
    public let listStride: Int
    public let ringCap: Int
    public let maxBlocks: Int
    public let latentStride: Int
    public let qChannels: Int
    public let qRopeOffset: Int
    public let oGateOffset: Int
    public let qFullStride: Int

    public let region: QWMRegion
    public let layers: [LayerState]
    public let mzfMode: QWMZFMode
    internal let mzfUseNAX: Bool
    internal let mzfPipelines: MZFPipelines
    internal let mzfScratch: MZFScratch
    public weak var stateOwner: AnyObject? {
        didSet {
            if stateOwner !== oldValue { resetCoarseWatermarks() }
        }
    }

    public let mlaLatentScratch: QWTensorValue
    public let qResidScratch: QWTensorValue
    public let mlaQFullScratch: QWTensorValue
    public let idxWeightsScratch: QWTensorValue
    public let flashQSelScratch: QWTensorValue
    public let flashWSelScratch: QWTensorValue
    public let qAbsScratch: QWTensorValue
    public let uLatScratch: QWTensorValue
    public let yVhaScratch: QWTensorValue
    public let oGateScratch: QWTensorValue
    public let invFreqBuf: QWTensorValue
    public let zeroSinkBuf: QWTensorValue
    public let mropePosScratch: QWTensorValue
    public let ropeAxisMapBuf: QWTensorValue
    public let scoreScratch: QWTensorValue
    internal let topkPartScoresScratch: QWTensorValue
    internal let topkPartIdxScratch: QWTensorValue
    public let blockListScratch: QWTensorValue
    public let blockCountScratch: QWTensorValue

    internal let hal: QWHal
    internal let psoLatentPrep: (any MTLComputePipelineState)?
    internal let psoDSALatentPrep: (any MTLComputePipelineState)?
    internal let psoCompressKeysGated: (any MTLComputePipelineState)?
    internal let psoPoolKeys: (any MTLComputePipelineState)?
    internal let psoGateWeightsProj: (any MTLComputePipelineState)?
    internal let psoQRopeIdxPrep: (any MTLComputePipelineState)?
    internal let psoIndexerScoreSelect: (any MTLComputePipelineState)?
    internal let psoFlashIndexerSelectHeads: (any MTLComputePipelineState)?
    internal let psoAbsorbQ: any MTLComputePipelineState
    internal let psoAbsorbQSub2: (any MTLComputePipelineState)?
    internal let psoAbsorbQMMA: any MTLComputePipelineState
    internal let psoAbsorbQMMASub2: (any MTLComputePipelineState)?
    internal let psoAbsorbQNAX: (any MTLComputePipelineState)?
    internal let psoAbsorbQNAXSub2: (any MTLComputePipelineState)?
    internal let psoSparseAttn: (any MTLComputePipelineState)?
    internal let psoSparseAttnMMA: (any MTLComputePipelineState)?
    internal let psoDSASparseAttn: (any MTLComputePipelineState)?
    internal let psoDSASparseAttnMMA: (any MTLComputePipelineState)?
    internal let psoIndexerSplit: (score: any MTLComputePipelineState, select: any MTLComputePipelineState)?
    internal let psoIndexerTopKPart: (any MTLComputePipelineState)?
    internal let psoIndexerTopKMerge: (any MTLComputePipelineState)?
    internal let psoSparseAttnNAX: KVModePipelineSet?
    internal let psoDSASparseAttnNAX: KVModePipelineSet?
    internal let psoDSASparseAttnNAXH32: (any MTLComputePipelineState)?
    internal let psoDSASparseAttnNAXH64: (any MTLComputePipelineState)?
    internal let psoSparseAttnNAXH32: KVModePipelineSet?
    internal let psoSparseAttnSplit: (attend: KVModePipelineSet, combine: any MTLComputePipelineState, attendThreads: Int)?
    internal let psoDSASparseAttnSplit: (attend: KVModePipelineSet, attendPolar: (any MTLComputePipelineState)?, combine: any MTLComputePipelineState, attendThreads: Int)?
    public static let splitMaxRows = 15
    public let attnSplits: Int
    internal let partOScratch: QWTensorValue
    internal let partMLScratch: QWTensorValue
    public var sparseAttnMMAEnabled = ProcessInfo.processInfo.environment["QW_MLA_ATTN_MMA"] != "0"
    public var dsaSharedMode = ProcessInfo.processInfo.environment["QW_MLA_DSA_SHARED"]?.lowercased() ?? "h64"
    public var projNAXEnabled = ProcessInfo.processInfo.environment["QW_MLA_PROJ_NAX"] != "0"
    public var flashIndexerEnabled = ProcessInfo.processInfo.environment["QW_MLA_FLASHINDEXER"] != "0"
    public var emeansCoarseEnabled: Bool
    internal let psoProjUV: any MTLComputePipelineState
    internal let psoProjUVSub2: (any MTLComputePipelineState)?
    internal let psoProjUVMMA: any MTLComputePipelineState
    internal let psoProjUVMMASub2: (any MTLComputePipelineState)?
    internal let psoProjUVNAX: (any MTLComputePipelineState)?
    internal let psoProjUVNAXSub2: (any MTLComputePipelineState)?
    internal let psoVHAGateRot: (any MTLComputePipelineState)?
    internal let psoHeadGateProj: any MTLComputePipelineState
    internal let coarsePipeline: QWCoarseSelectionPipeline?
    internal var lastIndexedSelectionPos0: Int = 0
    internal var lastIndexedSelectionRows: Int = 0
    internal var lastIndexedSelectionMinPos: Int = 0
    public var hasIndexedSelection: Bool { lastIndexedSelectionRows > 0 }

    public func resetCoarseWatermarks() {
        coarsePipeline?.resetWatermarks()
        for ls in layers { ls.multipoleState?.builtPages = 0 }
        lastIndexedSelectionPos0 = 0
        lastIndexedSelectionRows = 0
        lastIndexedSelectionMinPos = 0
    }

    public func truncatePosition(_ validPosition: Int) {
        if lastIndexedSelectionRows > 0 {
            let kept = max(0, min(lastIndexedSelectionRows, validPosition - lastIndexedSelectionPos0))
            lastIndexedSelectionRows = kept
            if kept == 0 {
                lastIndexedSelectionPos0 = 0
                lastIndexedSelectionMinPos = 0
            }
        }
        let validPages = max(0, validPosition) >> 8
        for ls in layers {
            if let mp = ls.multipoleState {
                mp.builtPages = min(mp.builtPages, validPages)
            }
        }
        coarsePipeline?.truncatePosition(validPosition, poolShift: poolShift)
    }

    /// Returns the `blockListScratch` row populated by the last indexed trunk DSA layer for `pos`,
    /// allowing `mtpDenseOnly` NextN layers to inherit sparse top-K selection at zero indexer cost.
    internal func inheritedMTPBlockListRow(forPos pos: Int, fullAttnLayer: Int) -> Int? {
        guard mtpDenseOnly, fullAttnLayer == layers.count - 1, hasIndexer, isDecoupledDSA,
              topKPools > 0, lastIndexedSelectionRows > 0 else {
            return nil
        }
        let row = max(0, min(lastIndexedSelectionRows - 1, pos - lastIndexedSelectionPos0))
        let rowPos = lastIndexedSelectionPos0 + row
        guard rowPos >= lastIndexedSelectionMinPos, pos >= rowPos, pos - rowPos <= 4 else { return nil }
        return row
    }

    internal struct LatentPrepParams {
        var T: UInt32
        var pos0: UInt32
        var hidden: UInt32
        var qLoraRank: UInt32
        var kvLoraRank: UInt32
        var idxDim: UInt32
        var idxHeads: UInt32
        var ringMask: UInt32
        var rmsEps: Float
        var kNormEps: Float
        var kvMode: UInt32
    }

    internal struct IndexerParams {
        var T: UInt32
        var pos0: UInt32
        var qChannels: UInt32
        var idxHeads: UInt32
        var idxDim: UInt32
        var topKPools: UInt32
        var listStride: UInt32
        var scoreStride: UInt32
    }

    internal struct FlashIndexerParams {
        var T: UInt32
        var hidden: UInt32
        var fullIdxHeads: UInt32
        var selHeads: UInt32
        var idxDim: UInt32
        var qChannels: UInt32
        var qFullStride: UInt32
    }

    internal struct AbsorbParams {
        var T: UInt32
        var qHeads: UInt32
        var nopeDim: UInt32
        var vHeadDim: UInt32
        var kvLoraRank: UInt32
        var qFullStride: UInt32
        var bits: UInt32
        var group: UInt32
        var isIncumbent: UInt32
    }

    internal struct SparseAttnParams {
        var T: UInt32
        var pos0: UInt32
        var qHeads: UInt32
        var headDim: UInt32
        var kvLoraRank: UInt32
        var topKPools: UInt32
        var listStride: UInt32
        var kvMode: UInt32
    }

    internal static func kvModeCode(_ mode: QWKVMode) -> UInt32 {
        switch mode {
        case .f16: return 0
        case .q8: return 1
        case .q4: return 2
        }
    }

    public static func makeIfEnabled(hal: QWHal,
                                     geometry: QWModelGeometry,
                                     attnLayers: [Int],
                                     maxContext: Int,
                                     maxPrefillChunk: Int = 512,
                                     lsaConfig: QWLSAConfig = QWLSAConfig(),
                                     extraAttnLayers: Int = 0,
                                     alphaQ: Float = 1.0,
                                     alphaKV: Float = 1.0,
                                     indexerKNormIsRMS: Bool = false,
                                     softmaxScaleOverride: Float? = nil,
                                     denseOnly: Bool = false,
                                     oGateInQKV: Bool = false,
                                     mtpDenseOnly: Bool = false,
                                     hasSub2KVBL: Bool = true,
                                     yarnOverride: QWModelDescriptor.YarnRopeConfig? = nil,
                                     layerQHeads: [Int]? = nil,
                                     layerSlidingWindows: [Int]? = nil,
                                     mzfMode: QWMZFMode? = nil,
                                     emeansCoarseOverride: Bool? = nil) throws -> QWMLAAttnOperator? {
        let hasMLA = geometry.usesAnyMLA && !attnLayers.isEmpty
        guard hasMLA else { return nil }
        return try QWMLAAttnOperator(
            hal: hal,
            geometry: geometry,
            numAttnLayers: attnLayers.count + max(0, extraAttnLayers),
            maxContext: maxContext,
            maxPrefillChunk: maxPrefillChunk,
            lsaConfig: lsaConfig,
            alphaQ: alphaQ,
            alphaKV: alphaKV,
            indexerKNormIsRMS: indexerKNormIsRMS,
            softmaxScaleOverride: softmaxScaleOverride,
            denseOnly: denseOnly,
            oGateInQKV: oGateInQKV,
            mtpDenseOnly: mtpDenseOnly,
            hasSub2KVBL: hasSub2KVBL,
            yarnOverride: yarnOverride,
            layerQHeads: layerQHeads,
            layerSlidingWindows: layerSlidingWindows,
            mzfMode: mzfMode,
            emeansCoarseOverride: emeansCoarseOverride
        )
    }

    public init(hal: QWHal,
                geometry: QWModelGeometry,
                numAttnLayers: Int,
                maxContext: Int,
                maxPrefillChunk: Int = 512,
                lsaConfig: QWLSAConfig = QWLSAConfig(),
                alphaQ: Float = 1.0,
                alphaKV: Float = 1.0,
                indexerKNormIsRMS: Bool = false,
                softmaxScaleOverride: Float? = nil,
                denseOnly: Bool = false,
                oGateInQKV: Bool = false,
                mtpDenseOnly: Bool = false,
                hasSub2KVBL: Bool = true,
                yarnOverride: QWModelDescriptor.YarnRopeConfig? = nil,
                layerQHeads: [Int]? = nil,
                layerSlidingWindows: [Int]? = nil,
                mzfMode explicitMZFMode: QWMZFMode? = nil,
                emeansCoarseOverride: Bool? = nil) throws {
        self.hal = hal
        self.geometry = geometry
        self.alphaQ = alphaQ
        self.alphaKV = alphaKV
        self.indexerKNormIsRMS = indexerKNormIsRMS
        self.softmaxScaleOverride = softmaxScaleOverride
        self.denseOnly = denseOnly
        self.oGateInQKV = oGateInQKV
        self.mtpDenseOnly = mtpDenseOnly
        let mla = geometry.mlaConfig
        let hmla = geometry.hybridMLAConfig
        let dsa = geometry.usesDecoupledRopeMLA
        self.isDecoupledDSA = dsa
        self.maxContext = max(512, maxContext)
        self.maxPrefillChunk = max(32, maxPrefillChunk)

        let rawHasIndexer: Bool
        if let mla {
            self.qHeads = mla.qHeads
            self.qLoraRank = mla.qLoraRank
            self.kvLoraRank = mla.kvLoraRank
            self.nopeDim = mla.qkNopeHeadDim
            self.ropeDim = mla.qkRopeHeadDim
            self.vHeadDim = mla.vHeadDim
            rawHasIndexer = mla.hasIndexer
            self.isDirectQ = mla.isDirectQ
            self.outputGateMode = mla.outputGateMode
            self.poolShift = geometry.indexerPoolShift
            self.windowTokens = (mla.keyCompressorKind == .gatedSoftmaxFP32) ? 0 : max(0, mla.slidingWindow)
            self.useFastHadamard = mla.indexerUseFastHadamard
            self.ropeInterleave = mla.rope?.interleave ?? geometry.ropeInterleave
            self.mropeLayout = mla.rope?.mropeLayout ?? .none1D
        } else if let hmla, dsa {
            self.qHeads = hmla.qHeads
            self.qLoraRank = hmla.qLoraRank
            self.kvLoraRank = hmla.kvLoraRank
            self.nopeDim = hmla.qkNopeHeadDim
            self.ropeDim = hmla.qkRopeHeadDim
            self.vHeadDim = hmla.vHeadDim
            rawHasIndexer = geometry.indexerHeads > 0
            self.isDirectQ = hmla.qLoraRank <= 0
            self.outputGateMode = geometry.attnOutputGate ? .elementWiseFromQLora : .none
            self.poolShift = geometry.indexerPoolShift
            self.windowTokens = max(0, hmla.slidingWindow)
            self.useFastHadamard = hmla.indexerUseFastHadamard
            self.ropeInterleave = hmla.ropeInterleave
            self.mropeLayout = .none1D
        } else {
            self.qHeads = geometry.qHeads
            self.qLoraRank = geometry.qLoraRank
            self.kvLoraRank = geometry.kvLoraRank
            self.nopeDim = geometry.qkNopeHeadDim > 0 ? geometry.qkNopeHeadDim : geometry.headDim
            self.ropeDim = 0
            self.vHeadDim = geometry.vHeadDim > 0 ? geometry.vHeadDim : geometry.headDim
            rawHasIndexer = geometry.indexerHeads > 0 || geometry.usesNoPEMLA
            self.isDirectQ = geometry.qLoraRank <= 0
            self.outputGateMode = geometry.attnOutputGate ? .elementWiseFromQLora : .none
            self.poolShift = 2
            self.windowTokens = 0
            self.useFastHadamard = false
            self.ropeInterleave = geometry.ropeInterleave
            self.mropeLayout = .none1D
        }
        self.hasIndexer = denseOnly ? false : rawHasIndexer

        if self.hasIndexer {
            self.idxHeads = max(1, geometry.indexerHeads)
            self.idxDim = max(32, geometry.indexerHeadDim)
        } else {
            self.idxHeads = 0
            self.idxDim = 0
        }
        let resolvedMaxQHeads = max(self.qHeads, max(mla?.swaQHeads ?? 0, layerQHeads?.max() ?? 0))
        self.maxQHeads = resolvedMaxQHeads
        self.keyCompressorKind = mla?.keyCompressorKind ?? .none
        let naxOK = hal.caps.isMetal4TensorCapable
            && ProcessInfo.processInfo.environment["QW_MLA_ATTN_NAX"] != "0"
        self.mzfUseNAX = naxOK
        let mzfOK = Self.supportsMZF(
            isDecoupledDSA: dsa, hasIndexer: self.hasIndexer, poolShift: self.poolShift,
            idxDim: self.idxDim, ropeDim: self.ropeDim, idxHeads: self.idxHeads,
            kvLoraRank: self.kvLoraRank, keyCompressorKind: self.keyCompressorKind,
            isMetal4TensorCapable: naxOK,
            supportsSimdgroupMMA: hal.caps.supportsSimdgroupMMA
        )
        let requestedMZF: QWMZFMode? = explicitMZFMode ?? (lsaConfig.mzfMode.isExplicitOverride ? lsaConfig.mzfMode : nil)
        let modelBudget = geometry.indexerBudget > 0 ? geometry.indexerBudget : 2048
        let envTopK = Int(ProcessInfo.processInfo.environment["QW_MLA_MZF_TOPK"] ?? "")
        let requestedBudget = (mzfOK && envTopK != nil && envTopK! >= 64)
            ? envTopK!
            : ((lsaConfig.budget != QWLSAConfig.defaultBudget) ? lsaConfig.alignedBudget : modelBudget)
        let mzfCaps = Self.mzfCapabilities(
            supported: mzfOK, isDecoupledDSA: dsa, hasIndexer: self.hasIndexer,
            keyCompressorKind: self.keyCompressorKind,
            isMetal4TensorCapable: naxOK, subSampledBudget: requestedBudget < modelBudget
        )
        let resolvedMZF = QWMZFMode.resolved(requested: requestedMZF ?? .auto, capabilities: mzfCaps)
        self.mzfMode = resolvedMZF
        let gateInQKVCols = oGateInQKV
            ? ((self.outputGateMode == .headWiseFromHidden) ? resolvedMaxQHeads : (resolvedMaxQHeads * self.vHeadDim))
            : 0
        if !self.hasIndexer {
            self.topKPools = 0
            self.listStride = 1
            self.latentStride = self.qLoraRank + self.kvLoraRank + self.ropeDim + gateInQKVCols
            self.qRopeOffset = resolvedMaxQHeads * self.nopeDim
            self.oGateOffset = oGateInQKV
                ? (self.qLoraRank + self.kvLoraRank + self.ropeDim)
                : (resolvedMaxQHeads * (self.nopeDim + self.ropeDim))
            let hasInlineGate = !oGateInQKV && ((self.outputGateMode == .elementWiseFromQLora)
                || (mla == nil && geometry.attnOutputGate))
            self.qChannels = resolvedMaxQHeads * (self.nopeDim + self.ropeDim + (hasInlineGate ? self.vHeadDim : 0))
            self.qFullStride = self.qChannels
            self.maxBlocks = max(128, self.maxContext)
        } else if dsa {
            let budgetTok = min(2048, max(1, requestedBudget))
            guard budgetTok + self.windowTokens <= 2560 else {
                throw QWAttnError.badShape(
                    "DSA budget (\(budgetTok)) + windowTokens (\(self.windowTokens)) exceeds 2560"
                )
            }
            self.topKPools = budgetTok
            self.listStride = max(512, ((budgetTok + self.windowTokens + 127) & ~127))
            self.latentStride = self.qLoraRank + self.kvLoraRank + self.ropeDim + self.idxDim + gateInQKVCols
            self.qRopeOffset = resolvedMaxQHeads * self.nopeDim
            self.oGateOffset = oGateInQKV
                ? (self.qLoraRank + self.kvLoraRank + self.ropeDim + self.idxDim)
                : (resolvedMaxQHeads * (self.nopeDim + self.ropeDim))
            let hasInlineGate = !oGateInQKV && ((self.outputGateMode == .elementWiseFromQLora)
                || (mla == nil && geometry.attnOutputGate))
            self.qChannels = resolvedMaxQHeads * (self.nopeDim + self.ropeDim + (hasInlineGate ? self.vHeadDim : 0))
            self.qFullStride = self.qChannels + self.idxHeads * self.idxDim
            self.maxBlocks = max(128, self.maxContext >> self.poolShift)
        } else {
            let budgetTok = min(4096, max(128, requestedBudget))
            self.topKPools = max(1, min(1024, budgetTok / 4))
            self.listStride = max(512, self.topKPools)
            self.latentStride = self.qLoraRank + self.kvLoraRank + self.idxDim + gateInQKVCols
            self.qRopeOffset = self.qHeads * self.nopeDim
            self.oGateOffset = oGateInQKV
                ? (self.qLoraRank + self.kvLoraRank + self.idxDim)
                : (self.qHeads * self.nopeDim)
            self.qChannels = self.qHeads * self.nopeDim
            self.qFullStride = self.qChannels + self.idxHeads * self.idxDim
            self.maxBlocks = max(128, (self.maxContext + 3) / 4)
        }

        let resolvedRopeTheta = mla?.rope?.theta ?? geometry.ropeTheta
        let resolvedRopeYarn = yarnOverride ?? mla?.rope?.yarn ?? hmla?.yarn
        let (invFreqArr, mscale) = dsa && self.ropeDim > 0
            ? QWModelDescriptor.computeRopeInvFreq(
                rotaryDim: self.ropeDim,
                base: resolvedRopeTheta,
                yarn: resolvedRopeYarn
            )
            : ([Float](repeating: 0, count: 32), Float(1.0))
        let swaInvFreqArr: [Float]? = (dsa && self.ropeDim > 0 && mla?.swaRopeTheta != nil)
            ? QWModelDescriptor.computeRopeInvFreq(rotaryDim: self.ropeDim, base: mla!.swaRopeTheta!, yarn: nil).invFreq
            : nil
        self.ropeMscale = mscale
        let ropeAxisCount = max(1, self.ropeDim / 2)
        var ropeAxisMap = [UInt32](repeating: 0, count: ropeAxisCount)
        let mSec = geometry.mropeSection
        switch self.mropeLayout {
        case .bailingVideoRope:
            let hwLimit = mSec.h + mSec.t
            for i in 0..<ropeAxisCount where i < hwLimit {
                ropeAxisMap[i] = (i & 1) == 0 ? 1 : 2
            }
        case .qwenInterleaved:
            for i in 0..<ropeAxisCount {
                if i % 3 == 1 && i < mSec.h * 3 {
                    ropeAxisMap[i] = 1
                } else if i % 3 == 2 && i < mSec.t * 3 {
                    ropeAxisMap[i] = 2
                } else {
                    ropeAxisMap[i] = 0
                }
            }
        case .none1D:
            break
        }

        var rc = 4096
        while rc < self.maxPrefillChunk * 2 { rc <<= 1 }
        self.ringCap = rc

        self.psoLatentPrep = !dsa ? try hal.pipeline("qwg_mla_latent_prep") : nil
        self.psoDSALatentPrep = dsa ? try hal.pipeline("qwg_mla_dsa_latent_prep") : nil
        self.psoCompressKeysGated = (dsa && self.hasIndexer && self.keyCompressorKind == .gatedSoftmaxFP32)
            ? try hal.pipeline("qwg_mla_compress_keys_gated_f32") : nil
        self.psoPoolKeys = self.hasIndexer ? try hal.pipeline("qwg_mla_pool_keys") : nil
        self.psoGateWeightsProj = self.hasIndexer ? try hal.pipeline("qwg_mla_gate_weights_proj") : nil
        self.psoQRopeIdxPrep = (dsa || (self.hasIndexer && resolvedMZF.usesPolarSidecars))
            ? try hal.pipeline("qwg_mla_q_rope_idx_prep") : nil
        self.psoIndexerScoreSelect = self.hasIndexer ? try hal.pipeline("qwg_mla_indexer_score_select") : nil
        self.psoFlashIndexerSelectHeads = self.hasIndexer ? try hal.pipeline("qwg_mla_flashindexer_select_heads") : nil
        self.psoAbsorbQ = try hal.pipeline("qwg_mla_absorb_q")
        self.psoAbsorbQSub2 = hasSub2KVBL ? try hal.pipeline("qwg_mla_absorb_q_sub2") : nil
        self.psoAbsorbQMMA = try hal.pipeline("qwg_mla_absorb_q_mma")
        self.psoAbsorbQMMASub2 = hasSub2KVBL ? try hal.pipeline("qwg_mla_absorb_q_mma_sub2") : nil
        self.psoAbsorbQNAX = hal.caps.isMetal4TensorCapable ? try hal.pipeline("qwg_mla_absorb_q_nax") : nil
        self.psoAbsorbQNAXSub2 = (hasSub2KVBL && hal.caps.isMetal4TensorCapable) ? try hal.pipeline("qwg_mla_absorb_q_nax_sub2") : nil
        self.psoSparseAttn = !dsa ? try hal.pipeline("qwg_mla_sparse_attn") : nil
        self.psoSparseAttnMMA = !dsa ? try hal.pipeline("qwg_mla_sparse_attn_mma") : nil
        self.psoDSASparseAttn = dsa ? try hal.pipeline("qwg_mla_dsa_sparse_attn") : nil
        self.psoDSASparseAttnMMA = dsa ? try hal.pipeline("qwg_mla_dsa_sparse_attn_mma") : nil
        self.psoIndexerSplit = self.hasIndexer && (self.idxHeads == 8 || self.idxHeads == 16 || self.idxHeads == 32 || self.idxHeads == 64) && self.idxDim == 128
            && ProcessInfo.processInfo.environment["QW_MLA_IDX_SPLIT"] != "0"
            ? (try hal.pipeline("qwg_mla_indexer_score_mma"), try hal.pipeline("qwg_mla_indexer_select")) : nil
        self.psoIndexerTopKPart = self.psoIndexerSplit != nil ? try hal.pipeline("qwg_mla_indexer_topk_part") : nil
        self.psoIndexerTopKMerge = self.psoIndexerSplit != nil ? try hal.pipeline("qwg_mla_indexer_topk_merge") : nil
        self.psoSparseAttnNAX = (!dsa && naxOK) ? try KVModePipelineSet.loadNAX(hal: hal, name: "qwg_mla_sparse_attn_nax") : nil
        self.psoDSASparseAttnNAX = (dsa && naxOK) ? try KVModePipelineSet.loadNAX(hal: hal, name: "qwg_mla_dsa_sparse_attn_nax") : nil
        self.psoDSASparseAttnNAXH32 = (dsa && naxOK) ? try hal.pipeline("qwg_mla_dsa_sparse_attn_nax_h32") : nil
        self.psoDSASparseAttnNAXH64 = (dsa && naxOK) ? try hal.pipeline("qwg_mla_dsa_sparse_attn_nax_h64") : nil
        self.psoSparseAttnNAXH32 = (!dsa && naxOK) ? try KVModePipelineSet.loadNAX(hal: hal, name: "qwg_mla_sparse_attn_nax_h32") : nil
        let splits = Int(ProcessInfo.processInfo.environment["QW_MLA_ATTN_SPLIT"] ?? "") ?? 16
        self.attnSplits = (hal.caps.supportsSimdgroupMMA && self.kvLoraRank == 512) ? max(0, min(64, splits)) : 0
        let splitThreads = naxOK ? 128 : 256
        self.psoSparseAttnSplit = (!dsa && self.attnSplits > 1)
            ? (
                naxOK
                    ? try KVModePipelineSet.loadNAX(hal: hal, name: "qwg_mla_sparse_attn_nax_split")
                    : KVModePipelineSet.single(try hal.pipeline("qwg_mla_sparse_attn_mma_split")),
                try hal.pipeline("qwg_mla_sparse_attn_combine"),
                splitThreads
            ) : nil
        self.psoDSASparseAttnSplit = (dsa && self.attnSplits > 1)
            ? (
                naxOK
                    ? try KVModePipelineSet.loadNAX(hal: hal, name: "qwg_mla_dsa_sparse_attn_nax_split")
                    : KVModePipelineSet.single(try hal.pipeline("qwg_mla_dsa_sparse_attn_mma_split")),
                (!naxOK && resolvedMZF.usesPolarSidecars)
                    ? try hal.pipeline("qwg_mla_dsa_sparse_attn_mma_split", polarKPe: true) : nil,
                try hal.pipeline("qwg_mla_dsa_sparse_attn_combine"),
                splitThreads
            ) : nil
        self.psoProjUV = try hal.pipeline("qwg_mla_proj_uv")
        self.psoProjUVSub2 = hasSub2KVBL ? try hal.pipeline("qwg_mla_proj_uv_sub2") : nil
        self.psoProjUVMMA = try hal.pipeline("qwg_mla_proj_uv_mma")
        self.psoProjUVMMASub2 = hasSub2KVBL ? try hal.pipeline("qwg_mla_proj_uv_mma_sub2") : nil
        self.psoProjUVNAX = hal.caps.isMetal4TensorCapable ? try hal.pipeline("qwg_mla_proj_uv_nax") : nil
        self.psoProjUVNAXSub2 = (hasSub2KVBL && hal.caps.isMetal4TensorCapable) ? try hal.pipeline("qwg_mla_proj_uv_nax_sub2") : nil
        let yVhaNeeded = dsa || self.outputGateMode != .none || geometry.attnOutputGate || (mla?.useVHA == true) || oGateInQKV
        self.psoVHAGateRot = yVhaNeeded ? try hal.pipeline("qwg_mla_vha_gate_rot") : nil
        self.psoHeadGateProj = try hal.pipeline("qwg_mla_head_gate_proj")
        self.mzfPipelines = try MZFPipelines.load(hal: hal, mode: resolvedMZF, hasIndexer: self.hasIndexer, useNAX: naxOK)

        let usesKeyComp = dsa && self.hasIndexer && self.keyCompressorKind == .gatedSoftmaxFP32
        let coarseMinCtx = usesKeyComp ? 131_072 : (dsa ? 16_384 : 32_768)
        let useCoarse = self.hasIndexer && (self.psoIndexerSplit != nil) && (self.maxContext >= coarseMinCtx)
            && !(dsa && !usesKeyComp && self.poolShift > 0)
        let loadedCoarse = useCoarse
            ? try QWCoarseSelectionPipeline.LoadedPipelines.load(hal: hal, variant: .mla)
            : nil
        if let override = emeansCoarseOverride {
            self.emeansCoarseEnabled = useCoarse && override
        } else if let rawEnv = ProcessInfo.processInfo.environment["QW_MLA_EMEANS"]?.lowercased() {
            self.emeansCoarseEnabled = useCoarse && rawEnv != "0" && rawEnv != "false" && rawEnv != "off"
        } else {
            self.emeansCoarseEnabled = useCoarse && (resolvedMZF != .off || lsaConfig.mode != .off)
        }

        var cursor = 0
        func align256(_ x: Int) -> Int { (x + 255) & ~255 }
        func reserve(_ bytes: Int) -> Int {
            let off = cursor
            cursor = align256(cursor + max(256, bytes))
            return off
        }

        let candCap = dsa ? Self.dsaEmeansCandCap : Self.emeansCandCap
        let maxMacros = useCoarse ? QWCoarsePoolIndex.maxMacros(forMaxContext: self.maxContext, poolShift: self.poolShift) : 0
        var layerOffs: [(kPend: Int, gatePend: Int, mropePend: Int, pooled: Int, pRmsOff: Int, kPe: Int, peScaleOff: Int, kPeCap: Int, mpOff: Int, mpPages: Int, qH: Int, win: Int, isSWA: Bool, hasIdx: Bool, hasComp: Bool, csr: QWCoarseSelectionPipeline.CSROffsets)] = []
        layerOffs.reserveCapacity(numAttnLayers)
        for i in 0..<numAttnLayers {
            let lsWin = (layerSlidingWindows != nil && i < layerSlidingWindows!.count) ? max(0, layerSlidingWindows![i]) : 0
            let isSWA = lsWin > 0
            let lsQH = (layerQHeads != nil && i < layerQHeads!.count && layerQHeads![i] > 0) ? layerQHeads![i] : (isSWA ? (mla?.swaQHeads ?? self.qHeads) : self.qHeads)
            let layerHasIdx = self.hasIndexer && !isSWA && !(mtpDenseOnly && numAttnLayers > 0 && i == numAttnLayers - 1)
            let layerHasComp = usesKeyComp && layerHasIdx
            let isPolarPooled = resolvedMZF.usesPolarSidecars && layerHasIdx
            let isPolarKPe = resolvedMZF.usesPolarSidecars && !isSWA
            let kOff = ((!dsa || layerHasComp) && layerHasIdx) ? reserve(self.ringCap * self.idxDim * 2) : 0
            let gOff = (dsa || !layerHasIdx) ? 0 : reserve(self.ringCap * self.idxDim * 2)
            let mpOff = layerHasComp ? reserve(self.ringCap * 3 * 4) : 0
            let pooledRows = layerHasIdx ? ((self.maxBlocks + 7) & ~7) : 0
            let (pOff, pRmsOff) = Self.reserveSidecarStorage(
                rows: pooledRows, fullElemCols: self.idxDim, isPolar: isPolarPooled, reserve: reserve
            )
            var swaRing = 1024
            let minSwaRing = self.maxPrefillChunk + lsWin
            while swaRing < minSwaRing { swaRing <<= 1 }
            let kPeCap = (dsa && self.ropeDim > 0) ? (isSWA ? swaRing : max(self.maxBlocks, self.maxContext)) : 0
            let peRows = (kPeCap > 0) ? ((kPeCap + 7) & ~7) : 0
            let (peOff, peScaleOff) = (peRows > 0)
                ? Self.reserveSidecarStorage(rows: peRows, fullElemCols: self.ropeDim, isPolar: isPolarKPe, reserve: reserve)
                : (0, 0)
            let mpPages = (resolvedMZF.usesFMSA2 && layerHasIdx && !isSWA) ? max(1, (self.maxContext + 255) / 256) : 0
            let multipoleOff = (mpPages > 0) ? reserve(mpPages * Self.mzfMultipoleBytesPerPage) : 0
            let csr = QWCoarseSelectionPipeline.CSROffsets.reserve(
                enabled: useCoarse && layerHasIdx, maxMacros: maxMacros, indexDim: self.idxDim, reserve: reserve)
            layerOffs.append((kOff, gOff, mpOff, pOff, pRmsOff, peOff, peScaleOff, kPeCap, multipoleOff, mpPages, lsQH, lsWin, isSWA, layerHasIdx, layerHasComp, csr))
        }

        let maxT = self.maxPrefillChunk
        let selectBatch = self.hasIndexer
            ? min(maxT, max(Self.minSelectBatchRows, Self.selectScratchBudgetBytes / max(1, self.maxBlocks * 4)))
            : 1
        self.selectBatchRows = selectBatch
        let maxLatentCols = max(
            self.latentStride,
            self.qLoraRank + self.kvLoraRank + self.ropeDim + self.idxDim + self.maxQHeads * self.vHeadDim
        )
        let latentOff = reserve(maxT * maxLatentCols * 2)
        let qResidCols = max(1, self.qLoraRank)
        let qResidOff = reserve(self.qLoraRank > 0 ? maxT * self.qLoraRank * 2 : 0)
        let qFullOff = reserve(maxT * self.qFullStride * 2)
        let idxWOff = reserve(self.hasIndexer ? maxT * self.idxHeads * 4 : 0)
        let hasFlashScratch = self.hasIndexer && self.idxHeads > Self.flashIndexerSelHeads
        let flashQSelOff = reserve(hasFlashScratch ? maxT * Self.flashIndexerSelHeads * self.idxDim * 2 : 0)
        let flashWSelOff = reserve(hasFlashScratch ? maxT * Self.flashIndexerSelHeads * 4 : 0)
        let qAbsOff = reserve(maxT * self.maxQHeads * self.kvLoraRank * 2)
        let uLatOff = reserve(maxT * self.maxQHeads * self.kvLoraRank * 2)
        let mzfScratchOffs = MZFScratchOffsets.reserve(
            mode: resolvedMZF, hasIndexer: self.hasIndexer, useNAX: naxOK,
            stageRows: max(maxT, Self.maxDecodeBatchRows),
            maxQHeads: self.maxQHeads, reserve: reserve
        )
        let yVhaOff = reserve(yVhaNeeded ? maxT * self.maxQHeads * self.vHeadDim * 2 : 0)
        let oGateCols = self.outputGateMode == .headWiseFromHidden
            ? self.maxQHeads
            : (dsa ? max(1, self.maxQHeads * self.vHeadDim)
                   : (self.outputGateMode == .elementWiseFromHidden ? self.maxQHeads * self.vHeadDim : 1))
        let hasExternalGate = dsa || self.outputGateMode == .headWiseFromHidden || self.outputGateMode == .elementWiseFromHidden
        let oGateOff = reserve(hasExternalGate ? maxT * oGateCols * 2 : 0)
        let invFreqCount = max(1, invFreqArr.count)
        let invFreqOff = reserve(invFreqCount * 4)
        let swaInvFreqOff = swaInvFreqArr.map { reserve(max(1, $0.count) * 4) }
        let zeroSinkCount = max(16, self.maxQHeads)
        let zeroSinkOff = reserve(zeroSinkCount * 4)
        let mropePosOff = reserve(3 * maxT * 4)
        let ropeAxisOff = reserve(ropeAxisCount * 4)
        let scoreBlocks = self.hasIndexer ? self.maxBlocks : 1
        let scoreOff = reserve(self.hasIndexer ? selectBatch * self.maxBlocks * 4 : 0)
        var maxPartBudget = 0
        for lo in layerOffs where lo.13 {
            let b = lo.14 ? max(0, (self.topKPools >> self.poolShift) - 1) : self.topKPools
            if b > 0 && b <= 2048 && b > maxPartBudget { maxPartBudget = b }
        }
        let topkPartElems = (self.hasIndexer && maxPartBudget > 0) ? (8 * 8 * maxPartBudget) : 1
        let topkPartScoresOff = reserve(self.hasIndexer ? topkPartElems * 4 : 0)
        let topkPartIdxOff = reserve(self.hasIndexer ? topkPartElems * 4 : 0)
        let listOff = reserve(self.hasIndexer ? maxT * self.listStride * 4 : 0)
        let countOff = reserve(self.hasIndexer ? maxT * 4 : 0)
        let splitRows = min(maxT, Self.splitMaxRows) * max(1, self.attnSplits) * self.maxQHeads
        let partOOff = reserve(self.attnSplits > 1 ? splitRows * self.kvLoraRank * 2 : 0)
        let partMLOff = reserve(self.attnSplits > 1 ? splitRows * 8 : 0)
        let maxClusters = maxMacros * QWCoarsePoolIndex.clustersPerMacro
        let coarseScratchOffs = QWCoarseSelectionPipeline.ScratchOffsets.reserve(
            enabled: useCoarse, maxBatchRows: selectBatch,
            maxClusters: maxClusters, candCap: candCap, reserve: reserve)

        let totalBytes = max(4096, cursor)
        guard let buf = hal.device.makeBuffer(length: totalBytes, options: .storageModeShared) else {
            throw QWAllocError.outOfSpace(region: "mla-cache", asked: totalBytes, free: 0)
        }
        buf.label = "mla-cache"
        var gpuZeroed = false
        if let cb = hal.queue.makeCommandBuffer(), let blit = cb.makeBlitCommandEncoder() {
            blit.fill(buffer: buf, range: 0..<totalBytes, value: 0)
            blit.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            gpuZeroed = (cb.status == .completed)
        }
        withExtendedLifetime(buf) {
            let bufPtr = buf.contents()
            if !gpuZeroed { memset(bufPtr, 0, totalBytes) }
            invFreqArr.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let src = raw.baseAddress, !raw.isEmpty {
                    bufPtr.advanced(by: invFreqOff).copyMemory(from: src, byteCount: raw.count)
                }
            }
            if let swaArr = swaInvFreqArr, let swaOff = swaInvFreqOff {
                swaArr.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                    if let src = raw.baseAddress, !raw.isEmpty {
                        bufPtr.advanced(by: swaOff).copyMemory(from: src, byteCount: raw.count)
                    }
                }
            }
            let negInf = Array(repeating: -Float.infinity, count: zeroSinkCount)
            negInf.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let src = raw.baseAddress {
                    bufPtr.advanced(by: zeroSinkOff).copyMemory(from: src, byteCount: raw.count)
                }
            }
            ropeAxisMap.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let src = raw.baseAddress, !raw.isEmpty {
                    bufPtr.advanced(by: ropeAxisOff).copyMemory(from: src, byteCount: raw.count)
                }
            }
        }
        let reg = QWMRegion(buffer: buf, base: 0, length: totalBytes)
        self.region = reg

        var builtLayers: [LayerState] = []
        builtLayers.reserveCapacity(numAttnLayers)
        let storedIdxCols = max(1, self.idxDim)
        for i in 0..<numAttnLayers {
            let o = layerOffs[i]
            let csr: QWCoarsePoolIndex.LayerCSR? = (useCoarse && o.hasIdx)
                ? o.csr.makeLayerCSR(region: reg, maxMacros: maxMacros, indexDim: self.idxDim)
                : nil
            let kPe: QWTensorValue? = o.kPeCap > 0
                ? QWTensorValue(region: reg, offset: o.kPe, shape: QWTensorShape([o.kPeCap, self.ropeDim], .f16))
                : nil
            let mpPend: QWTensorValue? = o.hasComp
                ? QWTensorValue(region: reg, offset: o.mropePend, shape: QWTensorShape([self.ringCap * 3], .i32))
                : nil
            let storedPooledRows = o.hasIdx ? self.maxBlocks : 1
            let kPendRows = ((!dsa || o.hasComp) && o.hasIdx) ? self.ringCap : 1
            let mpState: MultipoleState? = o.mpPages > 0
                ? MultipoleState(
                    buffer: QWTensorValue(region: reg, offset: o.mpOff, shape: QWTensorShape([o.mpPages * (Self.mzfMultipoleBytesPerPage / 2)], .f16)),
                    maxPages: o.mpPages
                )
                : nil
            builtLayers.append(LayerState(
                fullAttentionIndex: i,
                kPending: QWTensorValue(region: reg, offset: o.kPend, shape: QWTensorShape([kPendRows, storedIdxCols], .f16)),
                gatePending: QWTensorValue(region: reg, offset: o.gatePend, shape: QWTensorShape([dsa || !o.hasIdx ? 1 : self.ringCap, storedIdxCols], .f16)),
                pooledKeys: QWTensorValue(region: reg, offset: o.pooled, shape: QWTensorShape([storedPooledRows, o.pRmsOff > 0 ? 32 : storedIdxCols], .f16)),
                kPeCache: kPe,
                coarseCSR: csr,
                hasIndexer: o.hasIdx,
                qHeads: o.qH,
                isSliding: o.isSWA,
                slidingWindow: o.win,
                invFreqIndex: (o.isSWA && swaInvFreqOff != nil) ? 1 : 0,
                kPeRingCap: o.isSWA ? o.kPeCap : 0,
                mropePosPending: mpPend,
                hasKeyCompressor: o.hasComp,
                pooledPolarRmsByteOff: o.pRmsOff,
                kPePolarScaleByteOff: o.peScaleOff,
                multipoleState: mpState
            ))
        }
        self.layers = builtLayers
        self.swaInvFreqBuf = swaInvFreqOff.map { QWTensorValue(region: reg, offset: $0, shape: QWTensorShape([max(1, swaInvFreqArr?.count ?? 1)], .f32)) }
        self.coarsePipeline = loadedCoarse.map { loaded in
            let cScratch = coarseScratchOffs.makeScratch(
                region: reg, maxBatchRows: selectBatch, maxClusters: maxClusters, candCap: candCap)
            return QWCoarseSelectionPipeline(
                variant: .mla, loaded: loaded, scratch: cScratch, layerCount: numAttnLayers)
        }

        self.mlaLatentScratch = QWTensorValue(region: reg, offset: latentOff, shape: QWTensorShape([maxT, self.latentStride], .f16))
        self.qResidScratch = QWTensorValue(region: reg, offset: qResidOff, shape: QWTensorShape([maxT, qResidCols], .f16))
        self.mlaQFullScratch = QWTensorValue(region: reg, offset: qFullOff, shape: QWTensorShape([maxT, self.qFullStride], .f16))
        self.idxWeightsScratch = QWTensorValue(region: reg, offset: idxWOff, shape: QWTensorShape([maxT, max(1, self.idxHeads)], .f32))
        self.flashQSelScratch = QWTensorValue(region: reg, offset: flashQSelOff, shape: QWTensorShape([maxT, Self.flashIndexerSelHeads * max(1, self.idxDim)], .f16))
        self.flashWSelScratch = QWTensorValue(region: reg, offset: flashWSelOff, shape: QWTensorShape([maxT, Self.flashIndexerSelHeads], .f32))
        self.qAbsScratch = QWTensorValue(region: reg, offset: qAbsOff, shape: QWTensorShape([maxT, self.maxQHeads * self.kvLoraRank], .f16))
        self.uLatScratch = QWTensorValue(region: reg, offset: uLatOff, shape: QWTensorShape([maxT, self.maxQHeads * self.kvLoraRank], .f16))
        self.yVhaScratch = QWTensorValue(region: reg, offset: yVhaOff, shape: QWTensorShape([yVhaNeeded ? maxT : 1, self.maxQHeads * self.vHeadDim], .f16))
        self.oGateScratch = QWTensorValue(region: reg, offset: oGateOff, shape: QWTensorShape([maxT, oGateCols], .f16))
        self.invFreqBuf = QWTensorValue(region: reg, offset: invFreqOff, shape: QWTensorShape([invFreqCount], .f32))
        self.zeroSinkBuf = QWTensorValue(region: reg, offset: zeroSinkOff, shape: QWTensorShape([zeroSinkCount], .f32))
        self.mropePosScratch = QWTensorValue(region: reg, offset: mropePosOff, shape: QWTensorShape([3 * maxT], .i32))
        self.ropeAxisMapBuf = QWTensorValue(region: reg, offset: ropeAxisOff, shape: QWTensorShape([ropeAxisCount], .i32))
        self.scoreScratch = QWTensorValue(region: reg, offset: scoreOff, shape: QWTensorShape([selectBatch, scoreBlocks], .f32))
        self.topkPartScoresScratch = QWTensorValue(region: reg, offset: topkPartScoresOff, shape: QWTensorShape([topkPartElems], .i32))
        self.topkPartIdxScratch = QWTensorValue(region: reg, offset: topkPartIdxOff, shape: QWTensorShape([topkPartElems], .i32))
        self.blockListScratch = QWTensorValue(region: reg, offset: listOff, shape: QWTensorShape([maxT, self.listStride], .i32))
        self.blockCountScratch = QWTensorValue(region: reg, offset: countOff, shape: QWTensorShape([maxT], .i32))
        self.partOScratch = QWTensorValue(region: reg, offset: partOOff, shape: QWTensorShape([max(1, splitRows), self.kvLoraRank], .f16))
        self.partMLScratch = QWTensorValue(region: reg, offset: partMLOff, shape: QWTensorShape([max(1, splitRows), 2], .f32))
        self.mzfScratch = mzfScratchOffs.makeScratch(region: reg, mode: resolvedMZF, useNAX: naxOK)
    }

}
