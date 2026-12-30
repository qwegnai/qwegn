// QWMLAAttnOperator+Types.swift — Weight and KV state descriptors for MLA sparse attention.
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWGEMM
import QWKV

extension QWMLAAttnOperator {
    internal struct KVModePipelineSet: @unchecked Sendable {
        let byMode: [any MTLComputePipelineState]

        init(byMode: [any MTLComputePipelineState]) {
            self.byMode = byMode
        }

        static func loadNAX(hal: QWHal, name: String) throws -> KVModePipelineSet {
            KVModePipelineSet(byMode: [
                try hal.pipeline(name, kvModeCode: 0),
                try hal.pipeline(name, kvModeCode: 1),
                try hal.pipeline(name, kvModeCode: 2),
            ])
        }

        static func single(_ pso: any MTLComputePipelineState) -> KVModePipelineSet {
            KVModePipelineSet(byMode: [pso])
        }

        func forMode(_ kvCode: UInt32) -> any MTLComputePipelineState {
            byMode[min(Int(kvCode), max(0, byMode.count - 1))]
        }
    }

    /// Optional low-rank bottleneck `GatedNorm` weights for `q_a_layernorm` (`1536`) or `kv_a_layernorm` (`512`).
    public struct GatedLatentNorm: Sendable {
        public let weight: QWTensorValue?
        public let gateUp: QWTensorValue
        public let gateDown: QWTensorValue
        public let rank: Int
        public let gatingWeight: Float
        public let zeroCentered: Bool

        public init(weight: QWTensorValue? = nil,
                    gateUp: QWTensorValue,
                    gateDown: QWTensorValue,
                    rank: Int = 16,
                    gatingWeight: Float = 2.0,
                    zeroCentered: Bool = false) {
            self.weight = weight
            self.gateUp = gateUp
            self.gateDown = gateDown
            self.rank = rank
            self.gatingWeight = gatingWeight
            self.zeroCentered = zeroCentered
        }
    }

    /// FP32 gated-softmax KeyCompressor weights (`HYV4FlashKeyCompressor`, `kpool=4`).
    public struct KeyCompressorWeights: Sendable {
        public let valueProj: QWTensorValue
        public let gateProj: QWTensorValue
        public let posBias: QWTensorValue
        public let normW: QWTensorValue
        public let kpool: Int
        public let rmsEps: Float

        public init(valueProj: QWTensorValue, gateProj: QWTensorValue,
                    posBias: QWTensorValue, normW: QWTensorValue,
                    kpool: Int = 4, rmsEps: Float = 1e-5) {
            self.valueProj = valueProj
            self.gateProj = gateProj
            self.posBias = posBias
            self.normW = normW
            self.kpool = kpool
            self.rmsEps = rmsEps
        }
    }

    /// Per-session KV cache views, cursor position, and MLA/DSA state for `B = 1..8` batched decode waves.
    public struct DecodeBatchSlot: Sendable {
        public let kv: (k: QWKVLayerView, v: QWKVLayerView)
        public let position: Int
        public let state: LayerState
        public let mropePositions: [Int32]?
        public let sessionState: SessionState?

        public init(kv: (k: QWKVLayerView, v: QWKVLayerView),
                    position: Int,
                    state: LayerState,
                    mropePositions: [Int32]? = nil,
                    sessionState: SessionState? = nil) {
            self.kv = kv
            self.position = position
            self.state = state
            self.mropePositions = mropePositions
            self.sessionState = sessionState
        }
    }

    public struct LayerWeights: Sendable {
        public let qANormW: QWTensorValue
        public let kvANormW: QWTensorValue
        public let kNormW: QWTensorValue
        public let kNormB: QWTensorValue
        public let wGateWeights: QWTensorValue
        public let ape: QWTensorValue?
        public let qBProj: QWWeightView
        public let kvBProj: QWWeightView
        public let vhaMix: QWTensorValue?
        public let attnSink: QWTensorValue?
        public let hasOGate: Bool
        public let oGateF16: QWTensorValue?
        public let oGateProj: QWWeightView?
        public let flashGateW: QWTensorValue?
        public let flashBias: QWTensorValue?
        public let qAGatedNorm: GatedLatentNorm?
        public let kvAGatedNorm: GatedLatentNorm?
        public let alphaQ: Float?
        public let alphaKV: Float?
        public let indexerKNormIsRMS: Bool?
        public let softmaxScaleOverride: Float?
        public let denseOnly: Bool
        public let oGateInQKV: Bool
        public let keyCompressor: KeyCompressorWeights?
        public let layerQHeads: Int

        public init(qANormW: QWTensorValue,
                    kvANormW: QWTensorValue,
                    kNormW: QWTensorValue,
                    kNormB: QWTensorValue,
                    wGateWeights: QWTensorValue,
                    ape: QWTensorValue?,
                    qBProj: QWWeightView,
                    kvBProj: QWWeightView,
                    vhaMix: QWTensorValue? = nil,
                    attnSink: QWTensorValue? = nil,
                    hasOGate: Bool = false,
                    oGateF16: QWTensorValue? = nil,
                    oGateProj: QWWeightView? = nil,
                    flashGateW: QWTensorValue? = nil,
                    flashBias: QWTensorValue? = nil,
                    qAGatedNorm: GatedLatentNorm? = nil,
                    kvAGatedNorm: GatedLatentNorm? = nil,
                    alphaQ: Float? = nil,
                    alphaKV: Float? = nil,
                    indexerKNormIsRMS: Bool? = nil,
                    softmaxScaleOverride: Float? = nil,
                    denseOnly: Bool = false,
                    oGateInQKV: Bool = false,
                    keyCompressor: KeyCompressorWeights? = nil,
                    layerQHeads: Int = 0) {
            self.qANormW = qANormW
            self.kvANormW = kvANormW
            self.kNormW = kNormW
            self.kNormB = kNormB
            self.wGateWeights = wGateWeights
            self.ape = ape
            self.qBProj = qBProj
            self.kvBProj = kvBProj
            self.vhaMix = vhaMix
            self.attnSink = attnSink
            self.hasOGate = hasOGate
            self.oGateF16 = oGateF16
            self.oGateProj = oGateProj
            self.flashGateW = flashGateW
            self.flashBias = flashBias
            self.qAGatedNorm = qAGatedNorm
            self.kvAGatedNorm = kvAGatedNorm
            self.alphaQ = alphaQ
            self.alphaKV = alphaKV
            self.indexerKNormIsRMS = indexerKNormIsRMS
            self.softmaxScaleOverride = softmaxScaleOverride
            self.denseOnly = denseOnly
            self.oGateInQKV = oGateInQKV
            self.keyCompressor = keyCompressor
            self.layerQHeads = layerQHeads
        }
    }

    public struct LayerState: Sendable {
        public let fullAttentionIndex: Int
        public let kPending: QWTensorValue
        public let gatePending: QWTensorValue
        public let pooledKeys: QWTensorValue
        public let kPeCache: QWTensorValue?
        public let coarseCSR: QWCoarsePoolIndex.LayerCSR?
        public let hasIndexer: Bool
        public let qHeads: Int
        public let isSliding: Bool
        public let slidingWindow: Int
        public let invFreqIndex: Int
        public let kPeRingCap: Int
        public let mropePosPending: QWTensorValue?
        public let hasKeyCompressor: Bool
        public let pooledPolarRmsByteOff: Int
        public let kPePolarScaleByteOff: Int
        public let multipoleState: MultipoleState?

        public init(fullAttentionIndex: Int,
                    kPending: QWTensorValue,
                    gatePending: QWTensorValue,
                    pooledKeys: QWTensorValue,
                    kPeCache: QWTensorValue?,
                    coarseCSR: QWCoarsePoolIndex.LayerCSR?,
                    hasIndexer: Bool = true,
                    qHeads: Int = 0,
                    isSliding: Bool = false,
                    slidingWindow: Int = 0,
                    invFreqIndex: Int = 0,
                    kPeRingCap: Int = 0,
                    mropePosPending: QWTensorValue? = nil,
                    hasKeyCompressor: Bool = false,
                    pooledPolarRmsByteOff: Int = 0,
                    kPePolarScaleByteOff: Int = 0,
                    multipoleState: MultipoleState? = nil) {
            self.fullAttentionIndex = fullAttentionIndex
            self.kPending = kPending
            self.gatePending = gatePending
            self.pooledKeys = pooledKeys
            self.kPeCache = kPeCache
            self.coarseCSR = coarseCSR
            self.hasIndexer = hasIndexer
            self.qHeads = qHeads
            self.isSliding = isSliding
            self.slidingWindow = slidingWindow
            self.invFreqIndex = invFreqIndex
            self.kPeRingCap = kPeRingCap
            self.mropePosPending = mropePosPending
            self.hasKeyCompressor = hasKeyCompressor
            self.pooledPolarRmsByteOff = pooledPolarRmsByteOff
            self.kPePolarScaleByteOff = kPePolarScaleByteOff
            self.multipoleState = multipoleState
        }
    }

    public static let minSelectBatchRows = 32
    public static let emeansProbeClusters = 320
    public static let emeansCandCap = 10240
    public static let dsaEmeansProbeClusters = 480
    public static let dsaEmeansCandCap = 16384
    public static let mzfZonoPrefillMinMiddle = 12_288
    public static let selectScratchBudgetBytes = 16 << 20
    public static let flashIndexerSelHeads = 8

    /// Returns whether a call on `mlaW` runs dense-only MLA (`idxHeads = 0, idxDim = 0, topK = 0`).
    public func isLayerDenseOnly(_ mlaW: LayerWeights, state: LayerState? = nil) -> Bool {
        if denseOnly || mlaW.denseOnly || !hasIndexer { return true }
        if let state, !state.hasIndexer { return true }
        return false
    }

    public func effectiveQHeads(for mlaW: LayerWeights, state: LayerState? = nil) -> Int {
        if mlaW.layerQHeads > 0 { return mlaW.layerQHeads }
        if let state, state.qHeads > 0 { return state.qHeads }
        return qHeads
    }

    /// Effective QKV/latent row stride (`[q_a; kv_a; k_pe; (wk); (o_gate)]`) for `mlaW`.
    public func latentStride(for mlaW: LayerWeights, state: LayerState? = nil) -> Int {
        let effDense = isLayerDenseOnly(mlaW, state: state)
        let effIdxDim = effDense ? 0 : idxDim
        let effQHeads = effectiveQHeads(for: mlaW, state: state)
        let effOGateInQKV = oGateInQKV || mlaW.oGateInQKV
        let gateCols = effOGateInQKV
            ? ((outputGateMode == .headWiseFromHidden) ? effQHeads : (effQHeads * vHeadDim))
            : 0
        return qLoraRank + kvLoraRank + ropeDim + effIdxDim + gateCols
    }

    /// Effective main-attention query channels (excluding indexer `q_idx`) for `mlaW`.
    public func qChannels(for mlaW: LayerWeights, state: LayerState? = nil) -> Int {
        let effQHeads = effectiveQHeads(for: mlaW, state: state)
        let effOGateInQKV = oGateInQKV || mlaW.oGateInQKV
        let hasSeparateGate = effOGateInQKV || mlaW.oGateProj != nil || mlaW.oGateF16 != nil
            || outputGateMode == .headWiseFromHidden || outputGateMode == .elementWiseFromHidden
        let hasInlineGate = !hasSeparateGate && (
            outputGateMode == .elementWiseFromQLora
            || mlaW.hasOGate
            || (geometry.mlaConfig == nil && geometry.attnOutputGate)
        )
        return effQHeads * (nopeDim + ropeDim + (hasInlineGate ? vHeadDim : 0))
    }

    /// Effective `mlaQFullScratch` row stride (`[q_nope; q_rope; (inline_gate); (q_idx)]`) for `mlaW`.
    public func qFullStride(for mlaW: LayerWeights, state: LayerState? = nil) -> Int {
        let effDense = isLayerDenseOnly(mlaW, state: state)
        let effIdxHeads = effDense ? 0 : idxHeads
        let effIdxDim = effDense ? 0 : idxDim
        return qChannels(for: mlaW, state: state) + effIdxHeads * effIdxDim
    }

    /// Effective softmax scale (`> 0` override or `0.0` so Metal uses `rsqrt(float(headDim))`).
    public func effectiveSoftmaxScale(for mlaW: LayerWeights) -> Float {
        if let s = mlaW.softmaxScaleOverride, s > 0 { return s }
        if let s = softmaxScaleOverride, s > 0 { return s }
        return 0.0
    }
}
