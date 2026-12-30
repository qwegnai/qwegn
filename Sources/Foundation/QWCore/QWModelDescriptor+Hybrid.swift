// QWModelDescriptor+Hybrid.swift — Hybrid attention, Latent-MoE, SiTU, and LSA projection specs.
// Pure config-sourced value types shared across hybrid MLA, HCA, and Latent-MoE families.

import Foundation

extension QWModelDescriptor {

    /// YaRN rotary frequency ramp and attention scaling parameters (`rope_scaling`).
    public struct YarnRopeConfig: Sendable, Hashable, Codable, Equatable {
        public let factor: Double
        public let originalMaxPositionEmbeddings: Int
        public let betaFast: Double
        public let betaSlow: Double
        public let mscale: Double
        public let mscaleAllDim: Double

        public init(factor: Double, originalMaxPositionEmbeddings: Int,
                    betaFast: Double = 32.0, betaSlow: Double = 1.0,
                    mscale: Double = 0.0, mscaleAllDim: Double = 0.0) {
            self.factor = factor
            self.originalMaxPositionEmbeddings = originalMaxPositionEmbeddings
            self.betaFast = betaFast
            self.betaSlow = betaSlow
            self.mscale = mscale
            self.mscaleAllDim = mscaleAllDim
        }
    }

    /// Computes Float32 inverse rotary frequencies (`rotaryDim / 2`) and cosine/sine amplitude scale
    /// matching HuggingFace / vLLM YaRN (`truncate = true`) or standard RoPE when `yarn == nil`.
    public static func computeRopeInvFreq(
        rotaryDim: Int,
        base: Double,
        yarn: YarnRopeConfig? = nil
    ) -> (invFreq: [Float], mscale: Float) {
        let pairs = max(0, rotaryDim / 2)
        guard pairs > 0 else { return ([], 1.0) }
        let dimF = Float(rotaryDim)
        let baseF = Float(base)
        let posFreqs = (0..<pairs).map { pow(baseF, Float($0 * 2) / dimF) }
        guard let y = yarn, y.factor > 1.0 else {
            return (posFreqs.map { 1.0 / $0 }, 1.0)
        }
        let factorF = Float(y.factor)
        let invEx = posFreqs.map { 1.0 / $0 }
        let invIn = posFreqs.map { 1.0 / (factorF * $0) }
        func corrDim(_ nr: Double) -> Double {
            (Double(rotaryDim) * Foundation.log(Double(y.originalMaxPositionEmbeddings) / (nr * 2.0 * Double.pi)))
                / (2.0 * Foundation.log(base))
        }
        let low = max(Foundation.floor(corrDim(y.betaFast)), 0.0)
        var high = min(Foundation.ceil(corrDim(y.betaSlow)), Double(rotaryDim - 1))
        if low == high { high += 0.001 }
        var out = [Float](repeating: 0, count: pairs)
        for i in 0..<pairs {
            let ramp = min(max((Float(i) - Float(low)) / Float(high - low), 0.0), 1.0)
            let eef = 1.0 - ramp
            out[i] = invIn[i] * (1.0 - eef) + invEx[i] * eef
        }
        func getMscale(_ scale: Double, _ ms: Double) -> Double {
            (scale <= 1.0 || ms == 0.0) ? 1.0 : (0.1 * ms * Foundation.log(scale) + 1.0)
        }
        let amp = Float(getMscale(y.factor, y.mscale) / getMscale(y.factor, y.mscaleAllDim))
        return (out, amp)
    }

    /// Hybrid Compressed Attention (HCA) block geometry (`compress_ratios[l] > 0`).
    public struct HCAConfig: Sendable, Hashable, Codable, Equatable {
        public let compressRatios: [Int]
        public let defaultCompressRatio: Int
        public let qHeads: Int
        public let kvHeads: Int
        public let headDim: Int
        public let qLoraRank: Int
        public let kvLoraRank: Int
        public let qkNopeHeadDim: Int
        public let qkRopeHeadDim: Int
        public let vHeadDim: Int
        public let oGroups: Int
        public let oLoraRank: Int
        public let slidingWindow: Int
        public let compressRopeTheta: Double
        public let yarn: YarnRopeConfig?
        public let useAttnMerger: Bool
        public let useVHA: Bool
        public let hasAttnSinkBias: Bool
        public let gatedAttnUseQLora: Bool
        public let kvSourceLayerIds: [Int]
        public let indexSourceLayerIds: [Int]
        public let indexHeads: Int
        public let indexHeadDim: Int
        public let indexTopK: Int
        public let candidateSourceLayerId: Int?
        public let candidateTopKBlocks: Int
        public let candidateBlockSize: Int
        public let usePerHeadQNorm: Bool
        public let hasOutputGate: Bool
        public let hasCompressorAPE: Bool
        public let swaRopeTheta: Double?
        public let allowZeroCompressRatio: Bool

        public init(compressRatios: [Int], defaultCompressRatio: Int = 128,
                    qHeads: Int, kvHeads: Int = 1, headDim: Int = 512,
                    qLoraRank: Int = 1024, kvLoraRank: Int = 512,
                    qkNopeHeadDim: Int = 448, qkRopeHeadDim: Int = 64, vHeadDim: Int = 512,
                    oGroups: Int = 8, oLoraRank: Int = 1024, slidingWindow: Int = 128,
                    compressRopeTheta: Double = 160_000.0, yarn: YarnRopeConfig? = nil,
                    useAttnMerger: Bool = true, useVHA: Bool = false,
                    hasAttnSinkBias: Bool = false, gatedAttnUseQLora: Bool = false,
                    kvSourceLayerIds: [Int] = [], indexSourceLayerIds: [Int] = [],
                    indexHeads: Int = 0, indexHeadDim: Int = 0, indexTopK: Int = 0,
                    candidateSourceLayerId: Int? = nil, candidateTopKBlocks: Int = 0,
                    candidateBlockSize: Int = 0, usePerHeadQNorm: Bool = true,
                    hasOutputGate: Bool = true, hasCompressorAPE: Bool = true,
                    swaRopeTheta: Double? = nil, allowZeroCompressRatio: Bool = false) {
            self.compressRatios = compressRatios
            self.defaultCompressRatio = defaultCompressRatio
            self.qHeads = qHeads
            self.kvHeads = kvHeads
            self.headDim = headDim
            self.qLoraRank = qLoraRank
            self.kvLoraRank = kvLoraRank
            self.qkNopeHeadDim = qkNopeHeadDim
            self.qkRopeHeadDim = qkRopeHeadDim
            self.vHeadDim = vHeadDim
            self.oGroups = oGroups
            self.oLoraRank = oLoraRank
            self.slidingWindow = slidingWindow
            self.compressRopeTheta = compressRopeTheta
            self.yarn = yarn
            self.useAttnMerger = useAttnMerger
            self.useVHA = useVHA
            self.hasAttnSinkBias = hasAttnSinkBias
            self.gatedAttnUseQLora = gatedAttnUseQLora
            self.kvSourceLayerIds = kvSourceLayerIds
            self.indexSourceLayerIds = indexSourceLayerIds
            self.indexHeads = indexHeads
            self.indexHeadDim = indexHeadDim
            self.indexTopK = indexTopK
            self.candidateSourceLayerId = candidateSourceLayerId
            self.candidateTopKBlocks = candidateTopKBlocks
            self.candidateBlockSize = candidateBlockSize
            self.usePerHeadQNorm = usePerHeadQNorm
            self.hasOutputGate = hasOutputGate
            self.hasCompressorAPE = hasCompressorAPE
            self.swaRopeTheta = swaRopeTheta
            self.allowZeroCompressRatio = allowZeroCompressRatio
        }

        /// Per-layer compression ratio (`0` preserved for SWA-only layers when shared-KV HCA is enabled).
        public func compressRatio(forLayer layer: Int) -> Int {
            if layer >= 0, layer < compressRatios.count {
                let r = compressRatios[layer]
                if r > 0 { return r }
                if r == 0 && (allowZeroCompressRatio || !kvSourceLayerIds.isEmpty) { return 0 }
            }
            return defaultCompressRatio
        }

        public var hasSharedKV: Bool { !kvSourceLayerIds.isEmpty }
        public var hasLearnedIndexer: Bool { !indexSourceLayerIds.isEmpty && indexHeads > 0 && indexHeadDim > 0 && indexTopK > 0 }
        public func isKVSource(layer: Int) -> Bool {
            kvSourceLayerIds.isEmpty ? compressRatio(forLayer: layer) > 0 : kvSourceLayerIds.contains(layer)
        }
        public func kvSourceLayer(forLayer layer: Int) -> Int? {
            guard compressRatio(forLayer: layer) > 0 else { return nil }
            if kvSourceLayerIds.isEmpty { return layer }
            return kvSourceLayerIds.last(where: { $0 <= layer })
        }
        public func isIndexSource(layer: Int) -> Bool { indexSourceLayerIds.contains(layer) }
        public func usesCandidates(layer: Int) -> Bool {
            guard let cs = candidateSourceLayerId, cs >= 0 else { return false }
            return cs < layer
        }
    }

    /// Hybrid / decoupled-RoPE Multi-head Latent Attention (MLA-DSA) geometry (`hybrid_mla_*`).
    public struct HybridMLAConfig: Sendable, Hashable, Codable, Equatable {
        public let qHeads: Int
        public let qLoraRank: Int
        public let kvLoraRank: Int
        public let qkNopeHeadDim: Int
        public let qkRopeHeadDim: Int
        public let vHeadDim: Int
        public let decoupledRope: Bool
        public let ropeInterleave: Bool
        public let slidingWindow: Int
        public let hasAttnSinkBias: Bool
        public let useVHA: Bool
        public let indexerUseFastHadamard: Bool
        public let splitKvBProj: Bool
        public let yarn: YarnRopeConfig?

        public init(qHeads: Int, qLoraRank: Int, kvLoraRank: Int,
                    qkNopeHeadDim: Int, qkRopeHeadDim: Int, vHeadDim: Int,
                    decoupledRope: Bool = true, ropeInterleave: Bool = false,
                    slidingWindow: Int = 0, hasAttnSinkBias: Bool = false,
                    useVHA: Bool = false, indexerUseFastHadamard: Bool = false,
                    splitKvBProj: Bool = false, yarn: YarnRopeConfig? = nil) {
            self.qHeads = qHeads
            self.qLoraRank = qLoraRank
            self.kvLoraRank = kvLoraRank
            self.qkNopeHeadDim = qkNopeHeadDim
            self.qkRopeHeadDim = qkRopeHeadDim
            self.vHeadDim = vHeadDim
            self.decoupledRope = decoupledRope
            self.ropeInterleave = ropeInterleave
            self.slidingWindow = slidingWindow
            self.hasAttnSinkBias = hasAttnSinkBias
            self.useVHA = useVHA
            self.indexerUseFastHadamard = indexerUseFastHadamard
            self.splitKvBProj = splitKvBProj
            self.yarn = yarn
        }
    }

    /// Block-sparse GQA (MBSA) indexer and block routing configuration (`attention_variant = "block_sparse_gqa"`).
    public struct BlockSparseGQAConfig: Sendable, Hashable, Codable, Equatable {
        public let blockSize: Int
        public let prefixBlocks: Int
        public let localBlocks: Int
        public let remoteBlocks: Int
        public let indexerHeads: Int
        public let indexerHeadDim: Int

        /// Maximum causal blocks retained per query (`prefix + local + remote`).
        public var maxSelectedBlocks: Int { prefixBlocks + localBlocks + remoteBlocks }
        /// Token count below which all causal blocks fit in `maxSelectedBlocks`.
        public var denseEquivalenceTokens: Int { maxSelectedBlocks * blockSize }

        public init(blockSize: Int, prefixBlocks: Int, localBlocks: Int,
                    remoteBlocks: Int, indexerHeads: Int = 0, indexerHeadDim: Int) {
            self.blockSize = blockSize
            self.prefixBlocks = prefixBlocks
            self.localBlocks = localBlocks
            self.remoteBlocks = remoteBlocks
            self.indexerHeads = indexerHeads
            self.indexerHeadDim = indexerHeadDim
        }
    }

    /// Gated/standard FFN nonlinearity (`SwiGLU`, `GELU`, or bounded `SituAndMul`).
    public enum ActivationKind: Sendable, Hashable, Codable, Equatable {
        case silu
        case gelu
        case geluTanh
        case clampedReLU2(scale: Float)
        case situ(beta: Float, linearBeta: Float)
    }

    /// Weight-SVD LSA key-projection descriptor for a physical decoder layer.
    public struct LSAKeyProjectionSpec: Sendable, Hashable, Codable, Equatable {
        public enum Kind: String, Sendable, Hashable, Codable {
            case gqaKeyProj
            case hcaCompressWKV
        }
        public let kind: Kind
        public let tensorName: String
        public let headCount: Int
        public let headDim: Int
        public let sliceStart: Int
        public let sliceDim: Int
        public let inputDim: Int

        public init(kind: Kind, tensorName: String, headCount: Int, headDim: Int,
                    sliceStart: Int, sliceDim: Int, inputDim: Int) {
            self.kind = kind
            self.tensorName = tensorName
            self.headCount = headCount
            self.headDim = headDim
            self.sliceStart = sliceStart
            self.sliceDim = sliceDim
            self.inputDim = inputDim
        }
    }

    /// True when physical layer `l` uses Hybrid Compressed Attention (`compressed_attention`).
    public func isCompressedAttention(_ l: Int) -> Bool {
        (0..<numLayers).contains(l) && layerTypes[l] == "compressed_attention"
    }

    /// True when physical layer `l` uses linear GDN / KDA recurrence (`linear_attention`).
    public func isLinearAttention(_ l: Int) -> Bool {
        (0..<numLayers).contains(l) && layerTypes[l] == "linear_attention"
    }

    /// True when physical layer `l` uses a causal/centered ShortConv mixer.
    public func isShortConv(_ l: Int) -> Bool {
        guard (0..<numLayers).contains(l) else { return false }
        let kind = layerTypes[l]
        return kind == "conv" || kind == "shortconv" || kind == "centered_conv"
    }

    /// 0-based module indices of compressed-attention (HCA) layers.
    public var compressedAttentionLayers: [Int] {
        layerTypes.indices.filter { layerTypes[$0] == "compressed_attention" }
    }

    /// 0-based module indices of linear-attention (GDN/KDA) layers.
    public var linearAttentionLayers: [Int] {
        layerTypes.indices.filter { layerTypes[$0] == "linear_attention" }
    }

    /// 0-based module indices of ShortConv layers.
    public var shortConvLayers: [Int] {
        layerTypes.indices.filter { isShortConv($0) }
    }

    /// True when the model executes MLA on its full-attention layers.
    public var hasMLAAttention: Bool {
        mlaConfig != nil || (mlaUseNoPE && (kvLoraRank ?? 0) > 0) || hybridMLAConfig != nil
    }

    /// Resolves the RoPE-free key projection tensor slice for training-free Weight-SVD LSA synthesis.
    public func lsaKeyProjectionSpec(layer l: Int) -> LSAKeyProjectionSpec? {
        guard (0..<numLayers).contains(l) else { return nil }
        if let ink2 = inkling2Config, ink2.isSlidingLayer(l) { return nil }
        if isCompressedAttention(l), let hca = hcaConfig, hca.qkNopeHeadDim > 0 {
            return LSAKeyProjectionSpec(
                kind: .hcaCompressWKV,
                tensorName: "model.layers.\(l).self_attn.core_attention.compressor.linear_wkv.weight",
                headCount: 1,
                headDim: hca.headDim,
                sliceStart: 0,
                sliceDim: hca.qkNopeHeadDim,
                inputDim: hidden
            )
        }
        if isFullAttention(l) && layerSlidingWindow(l) == 0 && !hasMLAAttention && blockSparseGQAConfig == nil
            && capabilities.contains(.qsaIndexer) == false && lsaInputDim >= 64 {
            return LSAKeyProjectionSpec(
                kind: .gqaKeyProj,
                tensorName: "model.layers.\(l).self_attn.k_proj.weight",
                headCount: kvHeads,
                headDim: headDim,
                sliceStart: lsaHeadSliceStart,
                sliceDim: lsaHeadSliceDim,
                inputDim: hidden
            )
        }
        return nil
    }

    internal static func digestV3Fields(_ d: QWModelDescriptor) -> [String] {
        var f = digestFields(d)
        f.append("family=\(d.family.rawValue)")
        f.append("role=\(d.role.rawValue)")
        f.append("env_type=\(d.envelopeModelType ?? "-")")
        let gateBoundHex = d.gdnGateLowerBound.map { "0x" + String($0.bitPattern, radix: 16, uppercase: false) } ?? "-"
        f.append("kda=\(d.gdnVectorDecay ? 1 : 0),\(d.gdnLowRankDim ?? 0),\(d.gdnSeparateConv ? 1 : 0),\(gateBoundHex)")
        f.append("mla=\(d.mlaUseNoPE ? 1 : 0),\(d.kvLoraRank ?? 0),\(d.qLoraRank ?? 0),\(d.hybridMLAConfig != nil ? 1 : 0)")
        f.append("loop=\(d.loopSettings.map { "\($0.start),\($0.end),\($0.evalCount)\($0.applyFinalNormBetweenLoops ? ",fn=1" : "")" } ?? "-")")
        f.append("mhc=\(d.mhcConfig.map { "\($0.start),\($0.end),\($0.streams),\($0.iterations)" } ?? "-")")
        switch d.activationKind {
        case .silu:
            f.append("act=silu")
        case .gelu:
            f.append("act=gelu")
        case .geluTanh:
            f.append("act=gelu_tanh")
        case .clampedReLU2(let scale):
            let sHex = String(scale.bitPattern, radix: 16, uppercase: false)
            f.append("act=clamped_relu2,0x\(sHex)")
        case .situ(let beta, let linearBeta):
            let bHex = String(beta.bitPattern, radix: 16, uppercase: false)
            let lbHex = String(linearBeta.bitPattern, radix: 16, uppercase: false)
            f.append("act=situ,0x\(bHex),0x\(lbHex)")
        }
        let swigluHex = d.swigluLimit.map { "0x" + String($0.bitPattern, radix: 16, uppercase: false) } ?? "-"
        f.append("swiglu_lim=\(swigluHex)")
        f.append("route_scale=0x\(String(d.routedScalingFactor.bitPattern, radix: 16, uppercase: false))")
        f.append("norm_topk=\(d.normTopKProb ? 1 : 0)")
        f.append("tie_emb=\(d.tieWordEmbeddings ? 1 : 0)")
        f.append("qk_norm=\(d.hasQKNorm ? 1 : 0)")
        if d.hasQKVBias { f.append("qkv_bias=1") }
        if d.hasAttnOutputBias { f.append("o_bias=1") }
        f.append("plus1_rms=\(d.usesPlusOneRMSNorm ? 1 : 0)")
        if let bsa = d.blockSparseGQAConfig {
            f.append("bsa=\(bsa.blockSize),\(bsa.prefixBlocks),\(bsa.localBlocks),\(bsa.remoteBlocks)")
        }
        func appendYarn(_ label: String, _ y: YarnRopeConfig?) {
            guard let y else { return }
            let vals = [y.factor, y.betaFast, y.betaSlow, y.mscale, y.mscaleAllDim]
                .map { "0x" + String($0.bitPattern, radix: 16, uppercase: false) }
                .joined(separator: ",")
            f.append("\(label)=\(vals),\(y.originalMaxPositionEmbeddings)")
        }
        appendYarn("yarn", d.yarnRopeConfig)
        appendYarn("hca_yarn", d.hcaConfig?.yarn)
        appendYarn("mla_yarn", d.hybridMLAConfig?.yarn)
        if case .linear(let factor) = d.ropeScaling {
            f.append("rope_scale=linear,0x\(String(factor.bitPattern, radix: 16, uppercase: false))")
        } else if case .dynamic(let factor, let orig) = d.ropeScaling {
            f.append("rope_scale=dynamic,0x\(String(factor.bitPattern, radix: 16, uppercase: false)),\(orig ?? 0)")
        }
        if let qps = d.queryPosScaling, qps.beta > 0, qps.originalMaxPosition > 0 {
            f.append("qscale=0x\(String(qps.beta.bitPattern, radix: 16, uppercase: false)),\(qps.originalMaxPosition)")
        }
        if let sw = d.slidingWindow, sw > 0 { f.append("sw=\(sw)") }
        if let swL = d.layerSlidingWindows { f.append("sw_layers=\(swL.map(String.init).joined(separator: ","))") }
        if !d.mlpOnlyLayers.isEmpty { f.append("mlp_only=\(d.mlpOnlyLayers.sorted().map(String.init).joined(separator: ","))") }
        if d.decoderSparseStep > 1 { f.append("sparse_step=\(d.decoderSparseStep)") }
        if d.capabilities.contains(.vision) {
            f.append("vis=\(d.visDepth),\(d.visHidden),\(d.visHeads),\(d.visIntermediate),\(d.visPatch),\(d.visMerge),\(d.visPosEmbeds),\(d.visOut),\(d.imageTokenId),\(d.videoTokenId)")
        } else {
            f.append("vis=-")
        }
        appendInkling2DigestFields(d, into: &f)
        appendCapabilityV3DigestFields(d, into: &f)
        appendLFMAndDecisionDigestFields(d, into: &f)
        appendNormScaleDigestFields(d, into: &f)
        appendGigaChat4V3DigestFields(d, into: &f)
        appendWideResidualDigestFields(d, into: &f)
        appendEngramAndSharedHCADigestFields(d, into: &f)
        if d.hasPLE, let seed = d.ngramSeed, seed != 1234 {
            f.append("ngram_seed=\(seed)")
        }
        return f
    }

    /// Validates core positive dimensions, divisibility, layer kinds, and dependent counts.
    public func verifyInternalConsistency() -> [String] {
        var bad: [String] = []
        if hidden <= 0 { bad.append("hidden") }
        if vocab <= 0 { bad.append("vocab") }
        if numLayers <= 0 { bad.append("numLayers") }
        if qHeads <= 0 { bad.append("qHeads") }
        if kvHeads <= 0 { bad.append("kvHeads") }
        if headDim <= 0 { bad.append("headDim") }
        if qHeads > 0, kvHeads > 0, qHeads % kvHeads != 0 { bad.append("qHeads%kvHeads") }
        if maxPositionEmbeddings <= 0 { bad.append("maxPositionEmbeddings") }
        if !(rmsEps > 0 && rmsEps.isFinite) { bad.append("rmsEps") }
        if !(ropeTheta > 0 && ropeTheta.isFinite) { bad.append("ropeTheta") }
        if !(partialRotaryFactor > 0 && partialRotaryFactor <= 1.0 && partialRotaryFactor.isFinite) {
            bad.append("partialRotaryFactor")
        }
        if let n = numExperts {
            if n <= 0 { bad.append("numExperts") }
            if let k = expertsPerTok, k <= 0 || k > n { bad.append("expertsPerTok") }
        }
        let validKinds: Set<String> = ["full_attention", "linear_attention", "compressed_attention", "sliding_attention", "conv"]
        if layerTypes.count != numLayers { bad.append("layerTypes.count") }
        if !layerTypes.allSatisfy({ validKinds.contains($0) }) { bad.append("layerTypes") }
        if let swL = layerSlidingWindows, (swL.count != numLayers || swL.contains(where: { $0 < 0 })) {
            bad.append("layerSlidingWindows")
        }
        let mropeSum = mropeW + mropeH + mropeT
        let mlaRopeHalf = (mlaConfig?.qkRopeHeadDim ?? hybridMLAConfig?.qkRopeHeadDim ?? 0) / 2
        if hasMropeSection, mropeSum != rotaryDims / 2 && (mlaRopeHalf <= 0 || mropeSum != mlaRopeHalf) {
            bad.append("mropeSection")
        }
        if !linearAttentionLayers.isEmpty, (gdnQKHeads <= 0 || gdnVHeads <= 0 || gdnHeadDim <= 0) {
            bad.append("gdnDims")
        }
        if let gdp = gdpConfig {
            if gdnQKVChannels != gdp.qkvChannels { bad.append("gdpQKVChannels") }
            if gdnZChannels != gdp.zChannels { bad.append("gdpZChannels") }
        } else {
            if gdnQKVChannels != (2 * gdnQKHeads + gdnVHeads) * gdnHeadDim { bad.append("gdnQKVChannels") }
            if gdnZChannels != gdnVHeads * gdnHeadDim { bad.append("gdnZChannels") }
        }
        if fullAttentionInterval > 0, layerTypes.count == numLayers,
           layerTypes.contains("linear_attention") || layerTypes.contains("compressed_attention") {
            let every = fullAttentionLayers.allSatisfy { ($0 + 1) % fullAttentionInterval == 0 }
            if !every { bad.append("full-layer cadence vs interval") }
        }
        if let ids = pleLayerIds {
            for id in ids where id < 1 || id > numLayers || id - 1 >= layerTypes.count
                || layerTypes[id - 1] != "linear_attention" {
                bad.append("ple id \(id)")
            }
        }
        return bad
    }

    internal struct ResolvedMoESchedule {
        let numExperts: Int?
        let firstKDenseReplace: Int
        let mlpOnlyLayers: Set<Int>
        let decoderSparseStep: Int
        let moeLayerFreq: Int
    }

    private static func rawKeyPresent(_ dict: [String: Any]?, _ key: String) -> Bool {
        guard let val = dict?[key] else { return false }
        return !(val is NSNull)
    }

    internal static func validateUnsupportedFeatures(
        text t: ConfigEnvelope.Text,
        env: ConfigEnvelope,
        familySpec: QWModelFamilySpec,
        rawRoot: [String: Any]?,
        rawText: [String: Any],
        inv: (Bool, String) throws -> Void
    ) throws {
        let archs = t.architectures ?? env.architectures
        let allowedSuffixes = ["ForCausalLM", "ForConditionalGeneration", "ForSequenceClassification", "ForDecision"]
        if let archs, !archs.isEmpty,
           !archs.contains(where: { arch in
               allowedSuffixes.contains(where: { arch.hasSuffix($0) }) || arch.hasPrefix("D1")
           }) {
            throw DescriptorError.invariant("unsupported architecture '\(archs[0])'")
        }
        if familySpec.defaultAllFullAttention, !familySpec.allowsAutoMap,
           rawKeyPresent(rawText, "auto_map") || rawKeyPresent(rawRoot, "auto_map") {
            throw DescriptorError.invariant("unsupported 'auto_map'")
        }
        try inv(t.mlp_bias != true, "unsupported 'mlp_bias'")
        try inv(t.output_router_logits != true, "unsupported 'output_router_logits'")
    }

    internal static func decodeLoopSettings(
        text t: ConfigEnvelope.Text,
        env: ConfigEnvelope,
        rawText: [String: Any],
        hasLoopConfig: Bool,
        inv: (Bool, String) throws -> Void
    ) throws -> LoopSettings? {
        let rawLoop = t.loop_settings ?? env.loop_settings
        let loopLossWeights = t.loop_loss_weights ?? env.loop_loss_weights
        let rawNumLoops: Int? = (loopLossWeights?.isEmpty == false)
            ? (loopLossWeights!.count + 1)
            : (t.num_loops ?? env.num_loops)
        if let nl = rawNumLoops {
            try inv(nl >= 1, "num_loops \(nl) < 1")
        }
        let skipLoopFinalNorm = t.skip_loop_final_norm ?? env.skip_loop_final_norm ?? false
        return rawLoop.flatMap { rl in
            guard let s = rl.start, let e = rl.end, s >= 0, e > s, e <= t.num_hidden_layers else { return nil }
            return LoopSettings(start: s, end: e, evalCount: max(1, rl.eval_count ?? rl.counts?.first ?? 1), counts: rl.counts)
        } ?? (hasLoopConfig ? inkling2LoopSettings(rawText: rawText, numLayers: t.num_hidden_layers) : nil)
          ?? rawNumLoops.flatMap { nl -> LoopSettings? in
              guard nl > 1 else { return nil }
              return LoopSettings(
                  start: 0,
                  end: t.num_hidden_layers,
                  evalCount: nl,
                  counts: [nl],
                  applyFinalNormBetweenLoops: !skipLoopFinalNorm
              )
          }
    }

    internal static func validateAndResolveMoE(
        text t: ConfigEnvelope.Text,
        familySpec: QWModelFamilySpec,
        inv: (Bool, String) throws -> Void
    ) throws -> ResolvedMoESchedule {
        let family = familySpec.family
        let resolvedMLPOnly = Set(t.mlp_only_layers ?? [])
        if let only = t.mlp_only_layers {
            for idx in only {
                try inv(idx >= 0 && idx < t.num_hidden_layers, "mlp_only_layers index \(idx) out of range")
            }
        }
        let resolvedFirstKDenseReplace: Int
        if let fk = t.first_k_dense_replace {
            try inv(fk >= 0, "first_k_dense_replace \(fk) < 0")
            resolvedFirstKDenseReplace = fk
        } else if let denseLayers = t.mlp_only_layers, !denseLayers.isEmpty,
                  Set(denseLayers) == Set(0..<denseLayers.count) {
            resolvedFirstKDenseReplace = denseLayers.count
        } else {
            resolvedFirstKDenseReplace = 0
        }
        let resolvedDecoderSparseStep = t.decoder_sparse_step ?? 1
        try inv(resolvedDecoderSparseStep >= 1, "decoder_sparse_step \(resolvedDecoderSparseStep) < 1")
        let resolvedMoELayerFreq = t.moe_layer_freq ?? 1
        try inv(resolvedMoELayerFreq >= 1, "moe_layer_freq \(resolvedMoELayerFreq) < 1")

        let rawNumExperts = t.num_experts ?? t.n_routed_experts ?? t.num_local_experts
        if let rawNumExperts {
            try inv(rawNumExperts >= 0, "num_experts \(rawNumExperts) < 0")
        }
        if familySpec.disallowsMoEConfig {
            try inv(rawNumExperts == nil,
                    "num_experts \(rawNumExperts ?? 0) on the dense family '\(family.rawValue)'")
            if let moeW = t.moe_intermediate_size, moeW > 0 {
                throw DescriptorError.invariant("moe_intermediate_size \(moeW) on the dense family '\(family.rawValue)'")
            }
            if let sharedW = t.shared_expert_intermediate_size, sharedW > 0 {
                throw DescriptorError.invariant("shared_expert_intermediate_size \(sharedW) on the dense family '\(family.rawValue)'")
            }
        }
        if familySpec.requiresSparseMoEConfig {
            guard let experts = rawNumExperts else {
                throw DescriptorError.invariant("flat config missing 'num_experts' on sparse family '\(family.rawValue)'")
            }
            try inv(experts >= 32 && experts % 32 == 0 && experts <= 1024,
                    "num_experts \(experts) must be a multiple of 32 in 32...1024")
            guard let topK = t.num_experts_per_tok else {
                throw DescriptorError.invariant("flat config missing 'num_experts_per_tok'")
            }
            try inv(topK > 0 && topK <= 16 && topK <= experts,
                    "num_experts_per_tok \(topK) must be in 1...min(16, \(experts))")
            guard let moeW = t.moe_intermediate_size else {
                throw DescriptorError.invariant("flat config missing 'moe_intermediate_size'")
            }
            try inv(moeW > 0, "moe_intermediate_size \(moeW) <= 0")
        }
        if let sw = t.shared_expert_intermediate_size ?? t.moe_shared_expert_intermediate_size {
            try inv(sw >= 0, "shared_expert_intermediate_size \(sw) < 0")
        }
        let resolvedNumExperts = rawNumExperts.flatMap { $0 > 0 ? $0 : nil }
        if let n = rawNumExperts, let k = t.num_experts_per_tok {
            try inv(n > 0 && k > 0 && k <= n, "MoE top-k \(k) > experts \(n)")
        }
        if let ng = t.n_group {
            try inv(ng >= 1, "n_group \(ng) < 1")
            if let n = resolvedNumExperts {
                try inv(n >= ng && n % ng == 0, "num_experts \(n) not divisible by n_group \(ng)")
            }
            if let tg = t.topk_group {
                try inv(tg >= 1 && tg <= ng, "topk_group \(tg) out of range 1...\(ng)")
            }
        }
        let hasDenseLayer: Bool = {
            guard resolvedNumExperts != nil else { return true }
            if t.mlp_layer_types?.contains("dense") == true { return true }
            return (0..<t.num_hidden_layers).contains { layer in
                if resolvedMLPOnly.contains(layer) || layer < resolvedFirstKDenseReplace { return true }
                if resolvedDecoderSparseStep > 1 && (layer + 1) % resolvedDecoderSparseStep != 0 { return true }
                if resolvedMoELayerFreq > 1 && (layer - resolvedFirstKDenseReplace) % resolvedMoELayerFreq != 0 { return true }
                return false
            }
        }()
        if hasDenseLayer || familySpec.disallowsMoEConfig {
            guard let inter = t.intermediate_size else {
                throw DescriptorError.invariant("flat config missing 'intermediate_size'")
            }
            try inv(inter > 0, "intermediate_size \(inter) <= 0")
        }
        return ResolvedMoESchedule(
            numExperts: resolvedNumExperts,
            firstKDenseReplace: resolvedFirstKDenseReplace,
            mlpOnlyLayers: resolvedMLPOnly,
            decoderSparseStep: resolvedDecoderSparseStep,
            moeLayerFreq: resolvedMoELayerFreq
        )
    }

    /// Return a copy of this descriptor with updated attention bias flags.
    public func withAttentionBias(qkv: Bool? = nil, output: Bool? = nil) -> QWModelDescriptor {
        let nextQKV = qkv ?? hasQKVBias
        let nextOutput = output ?? hasAttnOutputBias
        if nextQKV == hasQKVBias && nextOutput == hasAttnOutputBias { return self }
        var copy = self
        copy.hasQKVBias = nextQKV
        copy.hasAttnOutputBias = nextOutput
        return copy
    }

    internal struct ResolvedLinearAttention {
        let hasLinearLayers: Bool
        let qkHeads: Int
        let vHeads: Int
        let headDim: Int
        let convKernel: Int
        let qkvChannels: Int
        let zChannels: Int
        let isKDA: Bool
        let gdnLowRank: Int?
        let kdaLower: Float?
        let kdaConfig: KDAConfig?
    }

    internal static func validateAndResolveLinearAttention(
        text t: ConfigEnvelope.Text,
        normalizedLayerTypes: [String],
        familySpec: QWModelFamilySpec,
        inv: (Bool, String) throws -> Void
    ) throws -> ResolvedLinearAttention {
        let hasLinearLayers = normalizedLayerTypes.contains("linear_attention")
        let linCfg = t.linear_attn_config
        let rawLinKV = t.num_kv_heads_for_linear_attn
        let defaultLinQK = ((rawLinKV ?? 0) > 0 ? rawLinKV! : t.num_attention_heads)
        let qkHeads = hasLinearLayers ? (t.linear_num_key_heads ?? linCfg?.num_heads ?? defaultLinQK) : 0
        let vHeads = hasLinearLayers ? (t.linear_num_value_heads ?? linCfg?.num_heads ?? t.num_attention_heads) : 0
        let gHeadDim = hasLinearLayers ? (t.linear_key_head_dim ?? linCfg?.head_dim ?? t.head_dim ?? 0) : 0
        let gConv = hasLinearLayers ? (t.linear_conv_kernel_dim ?? linCfg?.short_conv_kernel_size ?? t.short_conv_kernel_size ?? 0) : 0
        let isLinearGDP = (t.linear_attention_type?.lowercased() == "gdp") || familySpec.isWideResidualTrunk
        if hasLinearLayers {
            try inv(qkHeads > 0 && vHeads > 0 && gHeadDim > 0, "GDN heads/dim missing")
            if !isLinearGDP {
                try inv((t.linear_value_head_dim ?? gHeadDim) == gHeadDim, "GDN v-head dim != qk head dim")
            }
        }
        let gVHeadDim = t.linear_value_head_dim ?? gHeadDim
        let gHouseholder = max(1, t.linear_num_householder ?? 1)
        let qkv = isLinearGDP
            ? (qkHeads * gHeadDim + gHouseholder * (qkHeads * gHeadDim + vHeads * gVHeadDim))
            : ((2 * qkHeads + vHeads) * gHeadDim)
        let z = vHeads * gVHeadDim

        let linType = (linCfg?.Linear_type ?? linCfg?.linear_type ?? "").lowercased()
        let noKDALora = (t.no_kda_lora == true) || (t.use_kda_lora == false)
        let isKDA = hasLinearLayers && (linType == "kda" || linCfg?.gate_lower_bound != nil
            || t.kda_safe_gate != nil || t.kda_lower_bound != nil || t.no_kda_lora != nil || t.use_kda_lora != nil)
        let gdnLowRank = noKDALora ? nil : (linCfg?.low_rank_dim ?? (isKDA ? gHeadDim : nil))
        let kdaLower = linCfg?.gate_lower_bound ?? t.kda_lower_bound
        let kdaConfig: KDAConfig? = isKDA ? KDAConfig(
            qkHeads: qkHeads, vHeads: vHeads, headDim: gHeadDim, convKernel: gConv,
            gateProjection: noKDALora ? .fullRank : .lowRank(dim: gdnLowRank ?? gHeadDim),
            safeGate: t.kda_safe_gate ?? false,
            gateLowerBound: kdaLower,
            outputNormAct: .sigmoid,
            separateConv: true
        ) : nil
        return ResolvedLinearAttention(
            hasLinearLayers: hasLinearLayers, qkHeads: qkHeads, vHeads: vHeads, headDim: gHeadDim, convKernel: gConv,
            qkvChannels: qkv, zChannels: z, isKDA: isKDA,
            gdnLowRank: gdnLowRank, kdaLower: kdaLower, kdaConfig: kdaConfig
        )
    }

    internal struct ResolvedIndexerConfig {
        let heads: Int?
        let headDim: Int?
        let budget: Int?
        let kvHeads: Int?
        let compressRatio: Int?
    }

    internal static func validateAndResolveIndexer(
        text t: ConfigEnvelope.Text,
        inv: (Bool, String) throws -> Void
    ) throws -> ResolvedIndexerConfig {
        let heads = t.indexer_n_heads ?? t.index_n_heads ?? t.compressed_indexer_num_attention_heads
        let headDim = t.indexer_head_dim ?? t.index_head_dim ?? t.compressed_indexer_head_dim
        let kvHeads = t.indexer_kv_heads ?? (heads != nil ? 1 : nil)
        let compressRatio = t.indexer_compress_ratio
            ?? t.compressed_indexer_compress_ratio
            ?? t.index_kpool
            ?? (t.index_kpool_compress == true ? 4 : (heads != nil ? 1 : nil))
        let budget = t.indexer_budget
            ?? t.index_topk
            ?? t.compressed_indexer_candidate_topk
            ?? t.compressed_indexer_group_topk.map { $0 * max(1, compressRatio ?? 4) }
        if heads != nil {
            try inv(kvHeads != nil && headDim != nil && budget != nil && compressRatio != nil,
                    "indexer partially specified")
        }
        return ResolvedIndexerConfig(
            heads: heads, headDim: headDim, budget: budget,
            kvHeads: kvHeads, compressRatio: compressRatio
        )
    }
}
