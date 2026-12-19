// QWModelDescriptor+WideResidual.swift — Wide-residual, GDP linear attention, and Sparse MQA + DSA decoding.
import Foundation

extension QWModelDescriptor {

    /// Multi-stream wide-residual trunk configuration (`wide_residual` / `num_residual_streams`).
    public struct WideResidualConfig: Sendable, Hashable, Codable, Equatable {
        public let numStreams: Int
        public let maxForget: Float
        public let ffnLayerTypes: [String]
        public let shortcutMoE: Bool
        public let clampedReLU2Scale: Float
        public let unembLogitsInFP32: Bool

        public init(
            numStreams: Int,
            maxForget: Float,
            ffnLayerTypes: [String],
            shortcutMoE: Bool,
            clampedReLU2Scale: Float,
            unembLogitsInFP32: Bool = true
        ) {
            self.numStreams = numStreams
            self.maxForget = maxForget
            self.ffnLayerTypes = ffnLayerTypes
            self.shortcutMoE = shortcutMoE
            self.clampedReLU2Scale = clampedReLU2Scale
            self.unembLogitsInFP32 = unembLogitsInFP32
        }

        public func ffnKind(forLayer layer: Int) -> String {
            guard (0..<ffnLayerTypes.count).contains(layer) else { return "none" }
            return ffnLayerTypes[layer]
        }
    }

    /// Gated DeltaProduct (GDP) linear-attention configuration (`num_householder >= 1`, `v_head_dim`).
    public struct GDPConfig: Sendable, Hashable, Codable, Equatable {
        public let nQKHeads: Int
        public let nVHeads: Int
        public let qkHeadDim: Int
        public let vHeadDim: Int
        public let convKernelSize: Int
        public let numHouseholder: Int
        public let decayLowerBound: Float?
        public let normBeforeGate: Bool

        public init(
            nQKHeads: Int,
            nVHeads: Int,
            qkHeadDim: Int,
            vHeadDim: Int,
            convKernelSize: Int,
            numHouseholder: Int,
            decayLowerBound: Float? = nil,
            normBeforeGate: Bool = false
        ) {
            self.nQKHeads = nQKHeads
            self.nVHeads = nVHeads
            self.qkHeadDim = qkHeadDim
            self.vHeadDim = vHeadDim
            self.convKernelSize = convKernelSize
            self.numHouseholder = numHouseholder
            self.decayLowerBound = decayLowerBound
            self.normBeforeGate = normBeforeGate
        }

        public var qChannels: Int { nQKHeads * qkHeadDim }
        public var kChannels: Int { nQKHeads * numHouseholder * qkHeadDim }
        public var vChannels: Int { nVHeads * numHouseholder * vHeadDim }
        public var qkvChannels: Int { qChannels + kChannels + vChannels }
        public var zChannels: Int { nVHeads * vHeadDim }
    }

    /// NoPE Sparse MQA + DSA lightning-indexer attention configuration.
    public struct SparseMQAConfig: Sendable, Hashable, Codable, Equatable {
        public let indexTopK: Int
        public let indexNHeads: Int
        public let indexHeadDim: Int
        public let indexNormEps: Float
        public let isNoPE: Bool
        public let indexTopKPattern: [String]

        public init(
            indexTopK: Int,
            indexNHeads: Int,
            indexHeadDim: Int,
            indexNormEps: Float = 1e-6,
            isNoPE: Bool = true,
            indexTopKPattern: [String] = []
        ) {
            self.indexTopK = indexTopK
            self.indexNHeads = indexNHeads
            self.indexHeadDim = indexHeadDim
            self.indexNormEps = indexNormEps
            self.isNoPE = isNoPE
            self.indexTopKPattern = indexTopKPattern
        }
    }

    internal struct DecodedWideResidualTraits {
        let wideResidual: WideResidualConfig?
        let gdp: GDPConfig?
        let sparseMQA: SparseMQAConfig?
    }

    internal static func decodeWideResidualTraits(
        text t: ConfigEnvelope.Text,
        env: ConfigEnvelope,
        familySpec: QWModelFamilySpec,
        normalizedLayerTypes: [String],
        activationKind: ActivationKind,
        inv: (Bool, String) throws -> Void
    ) throws -> DecodedWideResidualTraits {
        let isWideResidual = familySpec.isWideResidualTrunk
            || (t.num_residual_streams != nil && t.ffn_layer_types != nil)
        guard isWideResidual else {
            return DecodedWideResidualTraits(wideResidual: nil, gdp: nil, sparseMQA: nil)
        }
        let streams = t.num_residual_streams ?? 3
        let maxForget = t.wide_residual_max_forget ?? 0.1
        try inv(streams >= 2 && streams <= 8, "wide_residual num_residual_streams \(streams) out of range")
        try inv(maxForget > 0 && maxForget <= 1.0 && maxForget.isFinite, "wide_residual_max_forget \(maxForget) invalid")

        let ffnTypes = t.ffn_layer_types ?? Array(repeating: "none", count: t.num_hidden_layers)
        try inv(ffnTypes.count == t.num_hidden_layers, "ffn_layer_types count \(ffnTypes.count) != num_hidden_layers \(t.num_hidden_layers)")
        let validFFN: Set<String> = ["none", "dense", "moe"]
        if let bad = ffnTypes.first(where: { !validFFN.contains($0) }) {
            throw DescriptorError.invariant("ffn_layer_types contain unknown kind '\(bad)'")
        }

        let relu2Scale: Float = switch activationKind {
        case .clampedReLU2(let scale): scale
        default: t.activation_tanh_clamp_scale ?? t.squared_relu_tanh_clamp_scale ?? 16.0
        }
        try inv(relu2Scale > 0 && relu2Scale.isFinite, "clamped_relu2 scale \(relu2Scale) invalid")

        let wr = WideResidualConfig(
            numStreams: streams,
            maxForget: maxForget,
            ffnLayerTypes: ffnTypes,
            shortcutMoE: t.shortcut_moe_pos1 ?? true,
            clampedReLU2Scale: relu2Scale,
            unembLogitsInFP32: t.unemb_logits_in_fp32 ?? true
        )

        let hasLinear = normalizedLayerTypes.contains("linear_attention")
        let gdp: GDPConfig?
        if hasLinear {
            let qkH = t.linear_num_key_heads ?? 0
            let vH = t.linear_num_value_heads ?? qkH
            let qkD = t.linear_key_head_dim ?? 0
            let vD = t.linear_value_head_dim ?? qkD
            let convK = t.linear_conv_kernel_dim ?? 4
            let nh = max(1, t.linear_num_householder ?? 1)
            try inv(qkH > 0 && vH == qkH && qkD > 0 && vD > 0, "GDP requires positive matching qk/v heads and dims")
            try inv(convK >= 1, "GDP conv_kernel_size \(convK) < 1")
            gdp = GDPConfig(
                nQKHeads: qkH,
                nVHeads: vH,
                qkHeadDim: qkD,
                vHeadDim: vD,
                convKernelSize: convK,
                numHouseholder: nh,
                decayLowerBound: t.linear_decay_lower_bound,
                normBeforeGate: false
            )
        } else {
            gdp = nil
        }

        let idxTopK = t.index_topk ?? t.indexer_budget
        let idxHeads = t.index_n_heads ?? t.indexer_n_heads
        let idxDim = t.index_head_dim ?? t.indexer_head_dim
        let smqa: SparseMQAConfig?
        if let topK = idxTopK, let nh = idxHeads, let hd = idxDim {
            try inv(topK > 0 && nh > 0 && hd > 0, "SparseMQA indexer dimensions must be positive")
            let pat = t.index_topk_pattern ?? normalizedLayerTypes.map { $0 == "full_attention" ? "F" : "D" }
            smqa = SparseMQAConfig(
                indexTopK: topK,
                indexNHeads: nh,
                indexHeadDim: hd,
                indexNormEps: Float(t.indexer_norm_eps ?? 1e-6),
                isNoPE: (t.nope?.lowercased() == "nope") || (t.mla_use_nope == true),
                indexTopKPattern: pat
            )
        } else {
            smqa = nil
        }

        return DecodedWideResidualTraits(wideResidual: wr, gdp: gdp, sparseMQA: smqa)
    }

    internal static func appendWideResidualDigestFields(_ d: QWModelDescriptor, into f: inout [String]) {
        if let wr = d.wideResidualConfig {
            let mfHex = String(wr.maxForget.bitPattern, radix: 16, uppercase: false)
            let scHex = String(wr.clampedReLU2Scale.bitPattern, radix: 16, uppercase: false)
            let ffnKinds = wr.ffnLayerTypes.map { $0 == "moe" ? "E" : ($0 == "dense" ? "D" : "-") }.joined()
            f.append("wres=\(wr.numStreams),0x\(mfHex),\(wr.shortcutMoE ? 1 : 0),0x\(scHex),\(ffnKinds)")
        }
        if let gdp = d.gdpConfig {
            let lbHex = gdp.decayLowerBound.map { "0x" + String($0.bitPattern, radix: 16, uppercase: false) } ?? "-"
            f.append("gdp=\(gdp.nQKHeads),\(gdp.nVHeads),\(gdp.qkHeadDim),\(gdp.vHeadDim),\(gdp.convKernelSize),\(gdp.numHouseholder),\(lbHex)")
        }
        if let smqa = d.sparseMQAConfig {
            let epsHex = String(smqa.indexNormEps.bitPattern, radix: 16, uppercase: false)
            f.append("smqa=\(smqa.indexTopK),\(smqa.indexNHeads),\(smqa.indexHeadDim),0x\(epsHex),\(smqa.isNoPE ? 1 : 0)")
        }
    }
}
