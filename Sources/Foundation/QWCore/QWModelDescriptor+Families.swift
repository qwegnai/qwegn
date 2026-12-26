// QWModelDescriptor+Families.swift — the model-family types behind the descriptor.
import Foundation

/// Special token IDs associated with a model family's tokenizer and chat template.
public struct QWModelSpecialTokens: Sendable, Hashable, Equatable {
    public let eosTokenId: Int
    public let imStartTokenId: Int
    public let imEndTokenId: Int
    public let thinkTokenId: Int
    public let endThinkTokenId: Int
    /// Stop ids the checkpoint itself declares — a config may list several.
    public let extraStopTokenIds: [Int]
    /// `false` for a tokenizer that has no Qwen3.8 chat-template ids.
    public let usesChatTemplateIds: Bool

    public init(
        eosTokenId: Int = 248044,
        imStartTokenId: Int = 248045,
        imEndTokenId: Int = 248046,
        thinkTokenId: Int = 248068,
        endThinkTokenId: Int = 248069,
        extraStopTokenIds: [Int] = [],
        usesChatTemplateIds: Bool = true
    ) {
        self.eosTokenId = eosTokenId
        self.imStartTokenId = imStartTokenId
        self.imEndTokenId = imEndTokenId
        self.thinkTokenId = thinkTokenId
        self.endThinkTokenId = endThinkTokenId
        self.extraStopTokenIds = extraStopTokenIds
        self.usesChatTemplateIds = usesChatTemplateIds
    }

    /// Standard generation stop token IDs (`<|endoftext|>` and `<|im_end|>`).
    public var defaultStopTokenIds: Set<Int> {
        var stops = Set(extraStopTokenIds)
        stops.insert(eosTokenId)
        if usesChatTemplateIds { stops.insert(imEndTokenId) }
        return stops
    }
}

/// Specification binding a HuggingFace `model_type` identifier to a `QWModelDescriptor.Family`
/// and architecture-specific default traits.
public struct QWModelFamilySpec: Sendable, Hashable, Equatable {
    public let modelType: String
    public let family: QWModelDescriptor.Family
    public let defaultAttnOutputGate: Bool
    public let defaultExpertGateType: String?
    public let usesPlusOneRMSNorm: Bool
    public let usesQwenChatTemplateIds: Bool
    public let defaultHasQKNorm: Bool
    public let defaultAllFullAttention: Bool
    public let defaultNormTopKProb: Bool
    public let requiresSparseMoEConfig: Bool
    public let disallowsMoEConfig: Bool
    public let maxSpeculativeDrafts: Int
    public let supportsExpertStreaming: Bool
    public let isOfficialSupported: Bool
    public let defaultMHCEpsFromRMSNorm: Bool
    public let defaultBlockSparseGQA: Bool
    public let defaultMTPSplitEProjHProj: Bool
    public let defaultSharedExpertHasGate: Bool?
    public let defaultRopeInterleave: Bool
    public let defaultBailingVideoRope: Bool
    public let defaultSpecialTokens: QWModelSpecialTokens?
    public let defaultVisionMean: [Float]
    public let defaultVisionStd: [Float]
    public let defaultRole: QWModelRole
    public let defaultHeadDimFromHidden: Bool
    public let defaultPartialRotaryOne: Bool
    public let allowsAutoMap: Bool
    public let allowsOptionalEosTokenId: Bool
    public let usesLayerNormByDefault: Bool
    public let isHyperStreamTrunk: Bool
    public let isRecurrentLoopTrunk: Bool
    public let isWideResidualTrunk: Bool
    public let moeRouterEnableExpertBias: Bool
    public let defaultMTPIsDense: Bool
    public let defaultMTPAttentionIsSparse: Bool?
    public let defaultIndexerKNormIsRMS: Bool
    public let defaultMHCShiftedPreMix: Bool
    public let defaultSharedKVHCA: Bool
    public let defaultDSparkCaptureBeforeLayer: Bool

    public init(
        modelType: String,
        family: QWModelDescriptor.Family,
        defaultAttnOutputGate: Bool,
        defaultExpertGateType: String? = nil,
        usesPlusOneRMSNorm: Bool? = nil,
        usesQwenChatTemplateIds: Bool? = nil,
        defaultHasQKNorm: Bool? = nil,
        defaultAllFullAttention: Bool? = nil,
        defaultNormTopKProb: Bool? = nil,
        requiresSparseMoEConfig: Bool? = nil,
        disallowsMoEConfig: Bool? = nil,
        maxSpeculativeDrafts: Int? = nil,
        supportsExpertStreaming: Bool? = nil,
        isOfficialSupported: Bool = true,
        defaultMHCEpsFromRMSNorm: Bool = false,
        defaultBlockSparseGQA: Bool = false,
        defaultMTPSplitEProjHProj: Bool = false,
        defaultSharedExpertHasGate: Bool? = nil,
        defaultRopeInterleave: Bool = false,
        defaultBailingVideoRope: Bool = false,
        defaultSpecialTokens: QWModelSpecialTokens? = nil,
        defaultVisionMean: [Float] = [0.5, 0.5, 0.5],
        defaultVisionStd: [Float] = [0.5, 0.5, 0.5],
        defaultRole: QWModelRole = .causalLM,
        defaultHeadDimFromHidden: Bool = false,
        defaultPartialRotaryOne: Bool = false,
        allowsAutoMap: Bool = false,
        allowsOptionalEosTokenId: Bool = false,
        usesLayerNormByDefault: Bool = false,
        isHyperStreamTrunk: Bool? = nil,
        isRecurrentLoopTrunk: Bool? = nil,
        isWideResidualTrunk: Bool? = nil,
        moeRouterEnableExpertBias: Bool = false,
        defaultMTPIsDense: Bool = false,
        defaultMTPAttentionIsSparse: Bool? = nil,
        defaultIndexerKNormIsRMS: Bool = false,
        defaultMHCShiftedPreMix: Bool = false,
        defaultSharedKVHCA: Bool = false,
        defaultDSparkCaptureBeforeLayer: Bool = false
    ) {
        self.modelType = modelType
        self.family = family
        self.defaultAttnOutputGate = defaultAttnOutputGate
        self.defaultExpertGateType = defaultExpertGateType
        self.usesPlusOneRMSNorm = usesPlusOneRMSNorm ?? [.qwen38Dense, .qwen38MoE, .qwen4Dense, .qwen4MoE, .senseNovaLoop].contains(family)
        self.usesQwenChatTemplateIds = usesQwenChatTemplateIds
            ?? [.qwen38Dense, .qwen38MoE, .qwen38FlashNext, .qwen4Dense, .qwen4MoE, .senseNovaLoop].contains(family)
        self.defaultHasQKNorm = defaultHasQKNorm ?? ![.qwen2Dense, .llamaDense, .mistralDense, .ministral3, .gigachat4, .nanbeige].contains(family)
        self.defaultAllFullAttention = defaultAllFullAttention
            ?? [.qwen3Dense, .qwen3MoE, .qwen2Dense, .llamaDense, .mistralDense, .ministral3, .nanbeige].contains(family)
        self.defaultNormTopKProb = defaultNormTopKProb
            ?? [.qwen38MoE, .qwen38FlashNext, .qwen4MoE, .glm5Next, .ernie55MoE, .maxwellMoE, .bailingMoeV3, .gigachat4, .deepseekV41, .hyV4Flash].contains(family)
        self.requiresSparseMoEConfig = requiresSparseMoEConfig ?? (family == .qwen3MoE)
        self.disallowsMoEConfig = disallowsMoEConfig
            ?? [.qwen3Dense, .qwen2Dense, .llamaDense, .mistralDense, .ministral3, .qwen38Dense, .qwen4Dense, .senseNovaLoop, .nanbeige].contains(family)
        self.maxSpeculativeDrafts = maxSpeculativeDrafts ?? 15
        self.supportsExpertStreaming = supportsExpertStreaming ?? true
        self.isOfficialSupported = isOfficialSupported
        self.defaultMHCEpsFromRMSNorm = defaultMHCEpsFromRMSNorm
        self.defaultBlockSparseGQA = defaultBlockSparseGQA
        self.defaultMTPSplitEProjHProj = defaultMTPSplitEProjHProj
        self.defaultSharedExpertHasGate = defaultSharedExpertHasGate
        self.defaultRopeInterleave = defaultRopeInterleave
        self.defaultBailingVideoRope = defaultBailingVideoRope
        self.defaultSpecialTokens = defaultSpecialTokens
        self.defaultVisionMean = defaultVisionMean
        self.defaultVisionStd = defaultVisionStd
        self.defaultRole = defaultRole
        self.defaultHeadDimFromHidden = defaultHeadDimFromHidden
        self.defaultPartialRotaryOne = defaultPartialRotaryOne
        self.allowsAutoMap = allowsAutoMap
        self.allowsOptionalEosTokenId = allowsOptionalEosTokenId
        self.usesLayerNormByDefault = usesLayerNormByDefault
        self.isHyperStreamTrunk = isHyperStreamTrunk ?? [.qwen38FlashNext, .qwen4Dense, .qwen4MoE].contains(family)
        self.isRecurrentLoopTrunk = isRecurrentLoopTrunk ?? (family == .inkling2Loop)
        self.isWideResidualTrunk = isWideResidualTrunk ?? (family == .mistralLarge5)
        self.moeRouterEnableExpertBias = moeRouterEnableExpertBias
        self.defaultMTPIsDense = defaultMTPIsDense
        self.defaultMTPAttentionIsSparse = defaultMTPAttentionIsSparse
        self.defaultIndexerKNormIsRMS = defaultIndexerKNormIsRMS
        self.defaultMHCShiftedPreMix = defaultMHCShiftedPreMix
        self.defaultSharedKVHCA = defaultSharedKVHCA
        self.defaultDSparkCaptureBeforeLayer = defaultDSparkCaptureBeforeLayer
    }
}

/// Thread-safe registry mapping HuggingFace `model_type` strings to `QWModelFamilySpec`.
/// Follows the Registry and Open/Closed patterns so additional model types can be registered
/// without modifying `QWModelDescriptor.decode` or `QWModelRuntimeAssets`.
public final class QWModelFamilyRegistry: @unchecked Sendable {
    public static let shared = QWModelFamilyRegistry()

    private let lock = NSLock()
    private var specs: [String: QWModelFamilySpec]

    public init(specs: [QWModelFamilySpec] = QWModelFamilyRegistry.builtinSpecs) {
        var map: [String: QWModelFamilySpec] = [:]
        for s in specs { map[s.modelType] = s }
        self.specs = map
    }

    public func register(_ spec: QWModelFamilySpec) {
        lock.lock()
        defer { lock.unlock() }
        specs[spec.modelType] = spec
    }

    public func unregister(modelType: String) {
        lock.lock()
        defer { lock.unlock() }
        specs.removeValue(forKey: modelType)
    }

    public func spec(forModelType modelType: String) -> QWModelFamilySpec? {
        lock.lock()
        defer { lock.unlock() }
        return specs[modelType]
    }

    public func spec(for family: QWModelDescriptor.Family) -> QWModelFamilySpec? {
        lock.lock()
        defer { lock.unlock() }
        return specs.values.first { $0.family == family }
    }

    public func isSupported(modelType: String) -> Bool {
        spec(forModelType: modelType)?.isOfficialSupported == true
    }
}
