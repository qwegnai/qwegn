// QWModelDescriptor+LFM.swift — LFM2/LFM3/LFM2-Encoder/ModernBERT & 5-axis decision trait decoding.
import Foundation

extension QWModelDescriptor {
    internal static func appendLFMAndDecisionDigestFields(_ d: QWModelDescriptor, into f: inout [String]) {
        if let sc = d.shortConvConfig {
            f.append("sconv=\(sc.kernelSize),\(sc.hasBias ? 1 : 0),\(sc.isCentered ? 1 : 0)")
        }
        if d.useSandwichNorm || d.normKind != nil {
            let kindStr: String
            switch d.normKind {
            case .layerNorm(let eps, let bias):
                kindStr = "ln(\(String(eps.bitPattern, radix: 16)),\(bias ? 1 : 0))"
            case .rmsNorm(let eps, let unit):
                kindStr = "rms(\(String(eps.bitPattern, radix: 16)),\(unit ? 1 : 0))"
            case nil:
                kindStr = "-"
            }
            f.append("swnorm=\(d.useSandwichNorm ? 1 : 0),\(kindStr)")
        }
        if let pk = d.perKindRoPEConfig, !pk.byLayerKind.isEmpty {
            let parts = pk.byLayerKind.keys.sorted().compactMap { key -> String? in
                guard let e = pk.byLayerKind[key] else { return nil }
                return "\(key):\(String(e.ropeTheta.bitPattern, radix: 16)):\(String(e.partialRotaryFactor.bitPattern, radix: 16))"
            }
            f.append("pkrope=\(parts.joined(separator: ","))")
        }
        if d.attnGateMode != .none && d.attnGateMode != .packedElementWiseQProj {
            f.append("agate=\(d.attnGateMode.rawValue)")
        }
        if let dc = d.decisionConfig {
            f.append("topo=\(dc.topologyDigestToken)")
            f.append("dhead=\(dc.headDigestToken)")
        }
    }

    internal static func resolveNormEps(text t: ConfigEnvelope.Text, familySpec: QWModelFamilySpec) throws -> Double {
        if let eps = t.rms_norm_eps ?? t.norm_eps ?? t.layer_norm_eps ?? t.block_norm_eps {
            return eps
        }
        if familySpec.usesLayerNormByDefault {
            return 1e-5
        }
        throw DescriptorError.invariant("flat config missing 'rms_norm_eps'")
    }

    internal static func resolveAdjustedIntermediate(text t: ConfigEnvelope.Text) -> Int? {
        guard let inter = t.intermediate_size else { return nil }
        guard t.block_auto_adjust_ff_dim == true else { return inter }
        let mult = t.block_ffn_dim_multiplier ?? 1.0
        var adjusted = Int(Double(2 * inter) / 3.0 * mult)
        let m = max(1, t.block_multiple_of ?? 256)
        adjusted = ((adjusted + m - 1) / m) * m
        return max(m, adjusted)
    }

    internal static func resolveLayerTypesForLFM(
        text t: ConfigEnvelope.Text,
        familySpec: QWModelFamilySpec
    ) -> [String]? {
        guard familySpec.family == .modernBert else { return nil }
        let every = max(1, t.global_attn_every_n_layers ?? 1)
        let hasLocal = (t.local_attention ?? 0) > 0 && every > 1
        return (0..<t.num_hidden_layers).map { l in
            (hasLocal && l % every != 0) ? "sliding_attention" : "full_attention"
        }
    }

    internal struct DecodedLFMTraits {
        let shortConv: ShortConvConfig?
        let normKind: NormKind?
        let useSandwichNorm: Bool
        let perKindRoPE: PerKindRoPEConfig?
        let attnGateMode: AttnGateMode
        let decisionConfig: QWDecisionModelConfig?
        let isDecisionEncoderArchitecture: Bool
        let queryPosScaling: QueryPosScalingConfig?
    }

    internal static func decodeLFMAndDecisionTraits(
        text t: ConfigEnvelope.Text,
        env: ConfigEnvelope,
        familySpec: QWModelFamilySpec,
        normalizedLayerTypes: [String],
        resolvedNormEps: Double,
        resolvedMaxPos: Int,
        tieWordEmbeddings: Bool,
        attnGate: Bool,
        granularity: String
    ) -> DecodedLFMTraits {
        let family = familySpec.family
        let hasConv = normalizedLayerTypes.contains { $0 == "conv" || $0 == "shortconv" || $0 == "centered_conv" }
        let shortConv: ShortConvConfig? = hasConv ? ShortConvConfig(
            kernelSize: max(1, t.conv_L_cache ?? 3),
            hasBias: t.conv_bias ?? false,
            isCentered: (family == .lfm2Encoder),
            isGated: (family != .lfm2Encoder),
            stateKey: hasConv ? "conv" : nil
        ) : nil

        let sandwich = (t.use_sandwich_norm == true) || (t.sandwich_norm == true) || (t.layernorm_type == "pre_post")
        let isGatedNorm = (t.norm_type == "GatedNorm" || t.norm_type == "ZeroCenteredGatedNorm")
        let normKind: NormKind?
        if familySpec.usesLayerNormByDefault {
            normKind = .layerNorm(eps: Float(resolvedNormEps), hasBias: t.norm_bias ?? false)
        } else if isGatedNorm {
            normKind = nil
        } else if sandwich || family == .lfm2 || family == .lfm3 || family == .lfm2Encoder {
            normKind = .rmsNorm(eps: Float(resolvedNormEps), hasUnitOffset: familySpec.usesPlusOneRMSNorm)
        } else {
            normKind = nil
        }

        var pkEntries: [String: PerKindRoPEEntry] = [:]
        if let fa = t.rope_parameters?.full_attention, let theta = fa.rope_theta {
            pkEntries["full_attention"] = PerKindRoPEEntry(
                ropeTheta: theta,
                partialRotaryFactor: fa.partial_rotary_factor ?? 1.0,
                ropeType: fa.rope_type ?? fa.type ?? "default"
            )
        } else if let gTheta = t.global_rope_theta {
            pkEntries["full_attention"] = PerKindRoPEEntry(ropeTheta: gTheta)
        }
        if let sw = t.rope_parameters?.sliding_attention, let theta = sw.rope_theta {
            pkEntries["sliding_attention"] = PerKindRoPEEntry(
                ropeTheta: theta,
                partialRotaryFactor: sw.partial_rotary_factor ?? 1.0,
                ropeType: sw.rope_type ?? sw.type ?? "default"
            )
        } else if let lTheta = t.local_rope_theta {
            pkEntries["sliding_attention"] = PerKindRoPEEntry(ropeTheta: lTheta)
        }
        let perKindRoPE: PerKindRoPEConfig? = pkEntries.isEmpty ? nil : PerKindRoPEConfig(
            byLayerKind: pkEntries, zeroTailPartialRotation: family == .lfm3
        )

        let gateMode: AttnGateMode
        if granularity == "head_wise" || (attnGate && family == .lfm3 && granularity.isEmpty) {
            gateMode = .separateHeadWiseSigmoid
        } else if attnGate {
            gateMode = .packedElementWiseQProj
        } else {
            gateMode = .none
        }

        let decisionConfig = decodeDecisionModelConfig(
            text: t, env: env, familySpec: familySpec,
            resolvedMaxPos: resolvedMaxPos, tieWordEmbeddings: tieWordEmbeddings
        )
        let archs = t.architectures ?? env.architectures ?? []
        let isDecArch = archs.contains(where: { $0.hasSuffix("ForDecision") })
            || (t.is_causal == false || env.is_causal == false)
        let qpsBeta = t.rope_parameters?.llama_4_scaling_beta
        let qpsOrig = t.rope_parameters?.original_max_position_embeddings
            ?? t.original_max_position_embeddings
            ?? env.original_max_position_embeddings
        let queryPosScaling: QueryPosScalingConfig? = {
            guard let b = qpsBeta, b > 0, b.isFinite, let orig = qpsOrig, orig > 0 else { return nil }
            return QueryPosScalingConfig(beta: Float(b), originalMaxPosition: orig)
        }()
        return DecodedLFMTraits(
            shortConv: shortConv,
            normKind: normKind,
            useSandwichNorm: sandwich,
            perKindRoPE: perKindRoPE,
            attnGateMode: gateMode,
            decisionConfig: decisionConfig,
            isDecisionEncoderArchitecture: isDecArch,
            queryPosScaling: queryPosScaling
        )
    }

    private static func decodeDecisionModelConfig(
        text t: ConfigEnvelope.Text,
        env: ConfigEnvelope,
        familySpec: QWModelFamilySpec,
        resolvedMaxPos: Int,
        tieWordEmbeddings: Bool
    ) -> QWDecisionModelConfig? {
        let family = familySpec.family
        if family == .lfm2Encoder {
            return QWDecisionModelConfig(
                framing: .optionMarkers(
                    layout: .stateQuestionOptions,
                    markerToken: "<|mask|>",
                    bosToken: "<bos>",
                    maxLength: env.max_length ?? resolvedMaxPos,
                    imageTextLength: env.image_text_length,
                    audioTextLength: env.audio_text_length
                ),
                topology: .bidirectionalEncoder(isolateMediaPrefix: true),
                head: .markerScorer(hiddenSize: t.hidden_size, headLayers: env.head_layers ?? 2, chains: ["default"]),
                hasStatePointer: false,
                hasGridReadout: false,
                usesNumbersThousandthsGrid: false,
                inlineTemperatures: env.temperatures ?? [:],
                defaultScoreReadout: "mean"
            )
        }
        let isD1AutoMap = env.auto_map?.values.contains(where: { $0.contains("D1Model") }) == true
        let hasD1Keys = env.d1_codes != nil || env.d1_attention != nil
            || env.d1_numbers != nil || env.d1_set_size != nil || isD1AutoMap
        if hasD1Keys {
            let packSet = (env.d1_attention?.lowercased() == "set")
            let maxSetSize = max(1, env.d1_set_size ?? 16)
            let codes = max(1, env.d1_codes ?? 1)
            let numbers = env.d1_numbers ?? false
            let lead = (family == .lfm3) ? "<think></think>" : ""
            return QWDecisionModelConfig(
                framing: .turnVerbalizer(
                    codesPerOption: codes,
                    numbers: numbers,
                    packSet: packSet,
                    maxSetSize: maxSetSize,
                    colonSlots: true,
                    stateSeparator: "\n\n",
                    assistantLead: lead,
                    chatML: true
                ),
                topology: packSet ? .packedSet(maxSetSize: maxSetSize) : .causal(supportsPrefixCache: true),
                head: .vocabVerbalizer(vocabSize: t.vocab_size, tieEmbeddings: tieWordEmbeddings, sparseGatherThreshold: 256),
                hasStatePointer: true,
                hasGridReadout: true,
                usesNumbersThousandthsGrid: numbers,
                boxEdgesMode: "median",
                visionMaxPixels: env.d1_vision_max_pixels,
                inlineTemperatures: env.temperatures ?? [:],
                defaultScoreReadout: "mean"
            )
        }
        let archs = t.architectures ?? env.architectures ?? []
        let isForDecision = archs.contains(where: { $0.hasSuffix("ForDecision") })
        let isBidirectionalMaskDecision = (t.is_causal == false || env.is_causal == false)
            && (t.mask_token_id != nil || env.mask_token_id != nil)
        if isForDecision || isBidirectionalMaskDecision {
            let readoutId = t.mask_token_id ?? env.mask_token_id ?? 100
            let stateEndId = t.state_end_token_id ?? env.state_end_token_id
            let modelMaxLen = t.model_max_length ?? env.model_max_length ?? resolvedMaxPos
            let maxInput = max(1, min(resolvedMaxPos, modelMaxLen))
            let defaultAZ = (65...90).map { String(UnicodeScalar($0)!) }
            let topo: QWDecisionModelConfig.AttentionTopology = (stateEndId != nil)
                ? .packedSharedStateIsolated(maxQuestions: 512)
                : .bidirectionalEncoder(isolateMediaPrefix: false)
            return QWDecisionModelConfig(
                framing: .jsonEnvelope(
                    systemPrompt: QWDecisionModelConfig.defaultJsonEnvelopeSystemPrompt,
                    choiceLabels: defaultAZ,
                    scoreLabels: defaultAZ,
                    noulLabels: ["A", "B"],
                    noulOptions: ["false", "true"],
                    readoutTokenId: readoutId,
                    stateEndTokenId: stateEndId,
                    maxInputTokens: maxInput,
                    maxQuestions: 512,
                    maxCandidatesPerRead: 1024,
                    defaultLayout: "state_sees_own_question"
                ),
                topology: topo,
                head: .vocabVerbalizer(vocabSize: t.vocab_size, tieEmbeddings: tieWordEmbeddings, sparseGatherThreshold: 256),
                hasStatePointer: false,
                hasGridReadout: false,
                usesNumbersThousandthsGrid: false,
                inlineTemperatures: env.temperatures ?? [:],
                defaultScoreReadout: "mean"
            )
        }
        let rawId2Label = t.id2label ?? env.id2label
        let isSeqCls = archs.contains(where: { $0.hasSuffix("ForSequenceClassification") })
        let isGenerativeArch = archs.contains(where: {
            $0.hasSuffix("ForCausalLM") || $0.hasSuffix("ForConditionalGeneration")
        })
        let allowsBoilerplateId2Label = rawId2Label != nil && (!isGenerativeArch || familySpec.defaultRole == .decisionEncoder)
        if family == .modernBert || isSeqCls || allowsBoilerplateId2Label {
            var parsedLabels: [Int: String] = [:]
            if let raw = rawId2Label {
                for (k, v) in raw { if let idx = Int(k) { parsedLabels[idx] = v } }
            }
            let numLabels = max(1, max(parsedLabels.count, t.num_labels ?? env.num_labels ?? 2))
            let poolRaw = (t.classifier_pooling ?? env.classifier_pooling ?? "cls").lowercased()
            let pooling: QWDecisionModelConfig.PoolingKind = poolRaw == "mean" ? .meanNonPad
                : (poolRaw == "last" ? .lastToken : .firstToken)
            let isEncoder = (family == .modernBert || family == .lfm2Encoder)
            return QWDecisionModelConfig(
                framing: .sequencePair(maxLength: env.max_length ?? resolvedMaxPos),
                topology: isEncoder ? .bidirectionalEncoder(isolateMediaPrefix: false) : .causal(supportsPrefixCache: true),
                head: .pooledClassifier(pooling: pooling, numLabels: numLabels, id2label: parsedLabels),
                inlineTemperatures: env.temperatures ?? [:],
                defaultScoreReadout: "mean"
            )
        }
        return nil
    }

    /// Overlays a companion `decision.json` (when present beside `config.json`) onto this descriptor.
    public func applyingDecisionCompanion(in directoryURL: URL) -> QWModelDescriptor {
        let candidates = [
            directoryURL.appendingPathComponent("decision.json"),
            directoryURL.deletingLastPathComponent().appendingPathComponent("decision.json"),
        ]
        guard let url = candidates.first(where: { FileManager.default.fileExists(atPath: $0.path) }),
              let data = try? Data(contentsOf: url),
              let comp = try? JSONDecoder().decode(QWDecisionCompanionConfig.self, from: data) else {
            return self
        }
        var copy = self
        let existing = copy.decisionConfig
        let baseAZ = (65...90).map { String(UnicodeScalar($0)!) }
        let (sysPrompt, oldChoice, oldScore, oldNoul, oldNoulOpts, oldReadout, oldStateEnd, oldMaxIn, oldMaxQ, oldMaxCand, oldLayout):
            (String, [String], [String], [String], [String], Int, Int?, Int, Int, Int, String)
        if case .jsonEnvelope(let sp, let cl, let sl, let nl, let no, let rId, let seId, let mIn, let mQ, let mC, let dl) = existing?.framing {
            (sysPrompt, oldChoice, oldScore, oldNoul, oldNoulOpts, oldReadout, oldStateEnd, oldMaxIn, oldMaxQ, oldMaxCand, oldLayout) =
                (sp, cl, sl, nl, no, rId, seId, mIn, mQ, mC, dl)
        } else {
            (sysPrompt, oldChoice, oldScore, oldNoul, oldNoulOpts, oldReadout, oldStateEnd, oldMaxIn, oldMaxQ, oldMaxCand, oldLayout) =
                (QWDecisionModelConfig.defaultJsonEnvelopeSystemPrompt, baseAZ, baseAZ, ["A", "B"], ["false", "true"], 100, nil, maxPositionEmbeddings, 512, 1024, "state_sees_own_question")
        }
        let choiceLabels = comp.labels?["choice"].flatMap { $0.isEmpty ? nil : $0 } ?? oldChoice
        let scoreLabels = comp.labels?["score"].flatMap { $0.isEmpty ? nil : $0 } ?? oldScore
        let noulLabels = comp.labels?["noul"].flatMap { $0.count >= 2 ? $0 : nil } ?? oldNoul
        let noulOptions = comp.noulOptions.flatMap { $0.count >= 2 ? $0 : nil } ?? oldNoulOpts
        let readoutId = comp.readoutTokenId ?? oldReadout
        let stateEndId = comp.stateEndTokenId ?? oldStateEnd
        let maxIn = max(1, min(copy.maxPositionEmbeddings, comp.maxInputTokens ?? oldMaxIn))
        let maxQ = max(1, comp.maxQuestions ?? oldMaxQ)
        let maxCand = max(2, comp.maxCandidatesPerRead ?? oldMaxCand)
        let layout = comp.decisionAttentionLayout ?? oldLayout
        var mergedTemps = existing?.inlineTemperatures ?? [:]
        if let compTemps = comp.temperature {
            for (k, v) in compTemps where v.isFinite && v > 0 { mergedTemps[k] = v }
        }
        let topo: QWDecisionModelConfig.AttentionTopology = (stateEndId != nil)
            ? .packedSharedStateIsolated(maxQuestions: maxQ)
            : .bidirectionalEncoder(isolateMediaPrefix: false)
        copy.decisionConfig = QWDecisionModelConfig(
            framing: .jsonEnvelope(
                systemPrompt: sysPrompt,
                choiceLabels: choiceLabels,
                scoreLabels: scoreLabels,
                noulLabels: noulLabels,
                noulOptions: noulOptions,
                readoutTokenId: readoutId,
                stateEndTokenId: stateEndId,
                maxInputTokens: maxIn,
                maxQuestions: maxQ,
                maxCandidatesPerRead: maxCand,
                defaultLayout: layout
            ),
            topology: topo,
            head: existing?.head ?? .vocabVerbalizer(vocabSize: vocab, tieEmbeddings: tieWordEmbeddings, sparseGatherThreshold: 256),
            hasStatePointer: false,
            hasGridReadout: false,
            usesNumbersThousandthsGrid: false,
            boxEdgesMode: existing?.boxEdgesMode ?? "median",
            visionMaxPixels: existing?.visionMaxPixels,
            inlineTemperatures: mergedTemps,
            defaultScoreReadout: existing?.defaultScoreReadout ?? "mean"
        )
        copy.capabilities.insert(.decision)
        copy.role = .decisionEncoder
        return copy
    }

    /// Effective input context ceiling for decision evaluation (respects companion framing caps).
    public var effectiveDecisionContextLength: Int {
        switch decisionConfig?.framing {
        case .jsonEnvelope(_, _, _, _, _, _, _, let maxInput, _, _, _):
            return max(1, min(maxPositionEmbeddings, maxInput))
        case .optionMarkers(_, _, _, let maxLen, _, _):
            return max(1, min(maxPositionEmbeddings, maxLen))
        case .sequencePair(let maxLen):
            return max(1, min(maxPositionEmbeddings, maxLen))
        case .turnVerbalizer, .none:
            return max(1, maxPositionEmbeddings)
        }
    }

    /// Decodes a `config.json` file and applies any companion `decision.json` or HF quant overlays.
    public static func decode(configURL: URL) throws -> QWModelDescriptor {
        let data = try Data(contentsOf: configURL)
        let dir = configURL.deletingLastPathComponent()
        return try decode(configJSON: data)
            .withInkling2HFQuantConfig(in: dir)
            .applyingDecisionCompanion(in: dir)
    }
}
