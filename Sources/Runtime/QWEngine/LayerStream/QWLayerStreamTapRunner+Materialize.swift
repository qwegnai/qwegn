// QWLayerStreamTapRunner+Materialize.swift — Per-layer and epilogue weight materializers
// translating QWStreamingCheckpointSource tensors into Standard, HyperStream, and Inkling-2 views.
import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWLoad
import QWMLP
import QWNorm
import QWQuant
import QWRope

enum QWStreamMaterializer {
    static func layerPrefix(source: any QWStreamingCheckpointSource, layer: Int) -> String {
        let cands = [
            "model.language_model.layers.\(layer).",
            "language_model.model.layers.\(layer).",
            "model.llm.layers.\(layer).",
            "model.layers.\(layer)."
        ]
        for p in cands {
            if source.hasTensor("\(p)input_layernorm.weight")
                || source.hasTensor("\(p)q_input_layernorm.weight")
                || source.hasTensor("\(p)attn_hyper_connection.hc_norm.weight") {
                return p
            }
        }
        return "model.layers.\(layer)."
    }

    static func modelPrefix(source: any QWStreamingCheckpointSource) -> String {
        let cands = ["model.language_model.", "language_model.model.", "model.llm.", "model."]
        for p in cands {
            if source.hasTensor("\(p)embed_tokens.weight") || source.hasTensor("\(p)norm.weight") {
                return p
            }
        }
        return "model."
    }

    static func firstExisting(_ source: any QWStreamingCheckpointSource, _ candidates: [String]) -> String? {
        candidates.first { source.hasTensor($0) }
    }

    static func normShift(geometry: QWModelGeometry) -> QWTensorTransform {
        geometry.normGammaIsPlusOne ? .none : .addScalar(-1.0)
    }

    static func loadGatedNorm(
        source: any QWStreamingCheckpointSource,
        prefix: String,
        dim: Int,
        config: QWModelDescriptor.GatedNormConfig,
        geometry: QWModelGeometry,
        arena: QWSubArena,
        hal: QWHal
    ) throws -> QWGatedNormWeights {
        let p = prefix.hasSuffix(".") ? prefix : "\(prefix)."
        let w = try source.loadTensor(names: ["\(p)weight"], dtype: .bf16, transform: .none, into: arena, hal: hal)
        let gu = try source.loadTensor(names: ["\(p)gate_up_projection.weight"], dtype: .bf16, transform: .none, into: arena, hal: hal)
        let gd = try source.loadTensor(names: ["\(p)gate_down_projection.weight"], dtype: .bf16, transform: .none, into: arena, hal: hal)
        return QWGatedNormWeights(
            weight: w, gateUp: gu, gateDown: gd,
            rank: config.rank, gatingWeight: config.gatingWeight,
            zeroCentered: geometry.normGammaIsPlusOne && source.sourceKind != .mlxAffine
        )
    }

    static func loadStandardLayer(
        _ layer: Int,
        source: any QWStreamingCheckpointSource,
        geometry: QWModelGeometry,
        arena: QWSubArena,
        hal: QWHal
    ) throws -> QWEngineDriver.LayerW {
        let blk = layerPrefix(source: source, layer: layer)
        let shift = normShift(geometry: geometry)
        let ln1: QWTensorValue
        let ln2: QWTensorValue
        let gated: QWEngineDriver.GatedLayerNorms?
        if let gn = geometry.gatedNormConfig {
            let input = try loadGatedNorm(source: source, prefix: "\(blk)input_layernorm.", dim: geometry.hidden, config: gn, geometry: geometry, arena: arena, hal: hal)
            let postSelf = geometry.useSandwichNorm
                ? try loadGatedNorm(source: source, prefix: "\(blk)post_self_attn_layernorm.", dim: geometry.hidden, config: gn, geometry: geometry, arena: arena, hal: hal)
                : input
            let postAttn = try loadGatedNorm(source: source, prefix: "\(blk)post_attention_layernorm.", dim: geometry.hidden, config: gn, geometry: geometry, arena: arena, hal: hal)
            let postFFN = geometry.useSandwichNorm
                ? try loadGatedNorm(source: source, prefix: "\(blk)post_feedforward_layernorm.", dim: geometry.hidden, config: gn, geometry: geometry, arena: arena, hal: hal)
                : postAttn
            gated = QWEngineDriver.GatedLayerNorms(input: input, postSelfAttn: postSelf, postAttn: postAttn, postFFN: postFFN)
            ln1 = input.weight
            ln2 = postAttn.weight
        } else {
            gated = nil
            ln1 = try source.loadTensor(names: ["\(blk)input_layernorm.weight"], dtype: .f16, transform: shift, into: arena, hal: hal)
            ln2 = try source.loadTensor(names: ["\(blk)post_attention_layernorm.weight"], dtype: .f16, transform: shift, into: arena, hal: hal)
        }

        let isMoE = geometry.isMoELayer(layer)
        let (gu, down, moe) = try loadStandardMLP(blk: blk, layer: layer, isMoE: isMoE, source: source, geometry: geometry, arena: arena, hal: hal)
        let mhc = try loadStandardMHCIfNeeded(blk: blk, layer: layer, source: source, geometry: geometry, arena: arena, hal: hal)

        if geometry.isCompressedAttention(layer) {
            let hcaW = try loadStandardHCA(blk: blk, layer: layer, source: source, geometry: geometry, arena: arena, hal: hal)
            return QWEngineDriver.LayerW(
                ln1: ln1, ln2: ln2, gu: gu, down: down,
                kind: moe == nil ? .hca : .hcaMoe,
                gdn: nil, attn: nil, moe: moe, mhc: mhc, hca: hcaW, gatedNorms: gated
            )
        }
        if geometry.isLinearAttention(layer) {
            let gdnW = try loadStandardGDNOrKDA(blk: blk, source: source, geometry: geometry, arena: arena, hal: hal)
            return QWEngineDriver.LayerW(
                ln1: ln1, ln2: ln2, gu: gu, down: down,
                kind: moe == nil ? .gdn : .gdnMoe,
                gdn: gdnW, attn: nil, moe: moe, mhc: mhc, gatedNorms: gated
            )
        }
        let attnW = try loadStandardAttn(blk: blk, layer: layer, source: source, geometry: geometry, arena: arena, hal: hal)
        return QWEngineDriver.LayerW(
            ln1: ln1, ln2: ln2, gu: gu, down: down,
            kind: moe == nil ? .fullAttention : .moe,
            gdn: nil, attn: attnW, moe: moe, mhc: mhc, gatedNorms: gated
        )
    }

    private static func loadStandardMLP(
        blk: String, layer: Int, isMoE: Bool,
        source: any QWStreamingCheckpointSource,
        geometry: QWModelGeometry, arena: QWSubArena, hal: QWHal
    ) throws -> (gu: QWMLPWeight, down: QWWeightView, moe: QWEngineDriver.MoEW?) {
        let h = geometry.hidden
        if !isMoE {
            let inter = geometry.intermediate
            let guNames = source.hasTensor("\(blk)mlp.gate_up_proj.weight")
                ? ["\(blk)mlp.gate_up_proj.weight"]
                : ["\(blk)mlp.gate_proj.weight", "\(blk)mlp.up_proj.weight"]
            let guView = try source.loadLinearView(names: guNames, n: 2 * inter, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
            let downView = try source.loadLinearView(names: ["\(blk)mlp.down_proj.weight"], n: h, k: inter, dtype: .bf16, transform: .none, into: arena, hal: hal)
            let gu = QWMLPWeight(view: guView)
            return (gu, downView, nil)
        }
        let moe = try loadStandardMoE(blk: blk, layer: layer, source: source, geometry: geometry, arena: arena, hal: hal)
        let gu = QWMLPWeight(view: moe.gateUp)
        return (gu, moe.down, moe)
    }

    private static func loadStandardMoE(
        blk: String, layer: Int,
        source: any QWStreamingCheckpointSource,
        geometry: QWModelGeometry, arena: QWSubArena, hal: QWHal
    ) throws -> QWEngineDriver.MoEW {
        let h = geometry.hidden
        let experts = geometry.numExperts
        let topK = geometry.expertsPerTok
        let inter = geometry.moeIntermediate
        let outDim = geometry.moeRoutedDim
        let exactRouter = source.sourceKind != .qwp
        let routerNames: [String]
        if source.hasTensor("\(blk)mlp.gate.weight") {
            routerNames = ["\(blk)mlp.gate.weight"]
        } else if geometry.moeSplitFeatureRouting, source.hasTensor("\(blk)block_sparse_moe.gate.weight_1") {
            routerNames = ["\(blk)block_sparse_moe.gate.weight", "\(blk)block_sparse_moe.gate.weight_1"]
        } else {
            routerNames = ["\(blk)block_sparse_moe.gate.weight"]
        }
        let router = try source.loadTensor(names: routerNames, dtype: .f32, transform: .none, into: arena, hal: hal)
        let biasCand = firstExisting(source, [
            "\(blk)mlp.gate.e_score_correction_bias", "\(blk)mlp.gate.expert_bias",
            "\(blk)block_sparse_moe.e_score_correction_bias", "\(blk)block_sparse_moe.expert_bias"
        ])
        let routerBias: QWTensorValue?
        if geometry.hasBiasCorrectedRouter {
            if let bn = biasCand {
                routerBias = try source.loadTensor(names: [bn], dtype: .f32, transform: .none, into: arena, hal: hal)
            } else {
                let z = try arena.allocate(QWTensorShape([experts], .f32))
                let ptr = z.region.pointer.advanced(by: z.offset)
                withExtendedLifetime(z.region.buffer) { _ = memset(ptr, 0, z.bytes) }
                routerBias = z
            }
        } else {
            routerBias = nil
        }
        let scaleParam: QWTensorValue?
        if geometry.routedScalingFactorLearnable,
           let sn = firstExisting(source, ["\(blk)mlp.routed_scaling_factor_param", "\(blk)block_sparse_moe.gate.routed_scaling_factor_param"]) {
            scaleParam = try source.loadTensor(names: [sn], dtype: .f32, transform: .none, into: arena, hal: hal)
        } else {
            scaleParam = nil
        }

        let (guNames, upNames, dnNames) = resolveExpertTensorNames(blk: blk, experts: experts, source: source)
        let staged = try source.loadMoEExpertBanks(
            layer: layer, gateUpNames: guNames, upNames: upNames, downNames: dnNames,
            experts: experts, intermediate: inter, inDim: outDim, outDim: outDim,
            into: arena, hal: hal
        )
        let dummyGU = try makeFallbackView(bank: staged.gateUp, n: experts * 2 * inter, k: outDim, arena: arena)
        let dummyDN = try makeFallbackView(bank: staged.down, n: experts * outDim, k: inter, arena: arena)

        let latent: QWMoEOperator.LatentBottleneck?
        if let latL = geometry.moeLatentSize, latL > 0 {
            let fc1N = firstExisting(source, ["\(blk)mlp.fc1.weight", "\(blk)block_sparse_moe.fc1_latent_proj.weight"]) ?? "\(blk)mlp.fc1.weight"
            let lnN = firstExisting(source, ["\(blk)mlp.latent_norm.weight", "\(blk)block_sparse_moe.latent_norm.weight"]) ?? "\(blk)mlp.latent_norm.weight"
            let fc2N = firstExisting(source, ["\(blk)mlp.fc2.weight", "\(blk)block_sparse_moe.fc2_latent_proj.weight"]) ?? "\(blk)mlp.fc2.weight"
            let fc1 = try source.loadLinearView(names: [fc1N], n: latL, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
            let lnG = try source.loadTensor(names: [lnN], dtype: .f16, transform: normShift(geometry: geometry), into: arena, hal: hal)
            let fc2 = try source.loadLinearView(names: [fc2N], n: h, k: latL, dtype: .bf16, transform: .none, into: arena, hal: hal)
            latent = QWMoEOperator.LatentBottleneck(fc1: fc1, normGamma: lnG, normEps: geometry.rmsEps, fc2: fc2, latentDim: latL)
        } else {
            latent = nil
        }

        let iSh = geometry.sharedExpertIntermediate
        var shGU: QWWeightView? = nil
        var shDN: QWWeightView? = nil
        var shGate: QWTensorValue? = nil
        if iSh > 0 {
            if let shPfx = firstExisting(source, [
                "\(blk)mlp.shared_experts.gate_proj.weight", "\(blk)mlp.shared_expert.gate_proj.weight"
            ]) {
                let p = String(shPfx.dropLast("gate_proj.weight".count))
                shGU = try source.loadLinearView(names: ["\(p)gate_proj.weight", "\(p)up_proj.weight"], n: 2 * iSh, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
                shDN = try source.loadLinearView(names: ["\(p)down_proj.weight"], n: h, k: iSh, dtype: .bf16, transform: .none, into: arena, hal: hal)
            } else if let bsPfx = firstExisting(source, [
                "\(blk)block_sparse_moe.shared_experts.w1.weight", "\(blk)block_sparse_moe.shared_expert.w1.weight"
            ]) {
                let p = String(bsPfx.dropLast("w1.weight".count))
                shGU = try source.loadLinearView(names: ["\(p)w1.weight", "\(p)w3.weight"], n: 2 * iSh, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
                shDN = try source.loadLinearView(names: ["\(p)w2.weight"], n: h, k: iSh, dtype: .bf16, transform: .none, into: arena, hal: hal)
            }
            if geometry.sharedExpertHasGate,
               let sgN = firstExisting(source, ["\(blk)mlp.shared_expert_gate.weight", "\(blk)mlp.shared_expert_sigmoid.weight"]) {
                shGate = try source.loadTensor(names: [sgN], dtype: .f32, transform: .none, into: arena, hal: hal)
            }
        }
        return QWEngineDriver.MoEW(
            router: router, gateUp: dummyGU, down: dummyDN,
            numExperts: experts, expertsPerTok: topK,
            sharedGateUp: shGU, sharedDown: shDN, sharedGateScalar: shGate,
            routerBias: routerBias, routedScaleParam: scaleParam,
            splitFeatureRouting: geometry.moeSplitFeatureRouting, latent: latent,
            useSigmoidScore: geometry.descriptor.moeRoutingConfig?.scoreFunction == "sigmoid",
            nGroup: geometry.descriptor.moeRoutingConfig?.nGroup ?? 1,
            topkGroup: geometry.descriptor.moeRoutingConfig?.topkGroup ?? 1,
            groupTopM: geometry.descriptor.moeRoutingConfig?.groupTopM ?? 1,
            routedSwigluClamp: geometry.routedSwiGLUClamp(layer: layer),
            sharedSwigluClamp: geometry.sharedSwiGLUClamp(layer: layer),
            fpGateUp: staged.gateUp.isFPContainer ? staged.gateUp : nil,
            fpUp: staged.up,
            fpDown: staged.down.isFPContainer ? staged.down : nil,
            exactFP32Router: exactRouter
        )
    }

    static func resolveExpertTensorNames(
        blk: String, experts: Int, source: any QWStreamingCheckpointSource
    ) -> (gateUp: [String], up: [String]?, down: [String]) {
        let fusedPairs: [(String, String)] = [
            ("mlp.experts.gate_up_proj.weight", "mlp.experts.down_proj.weight"),
            ("mlp.experts.gate_up_proj.blocks", "mlp.experts.down_proj.blocks"),
            ("mlp.experts.gate_up_proj", "mlp.experts.down_proj"),
            ("mlp.experts.w13_weight", "mlp.experts.w2_weight"),
            ("block_sparse_moe.experts.w13_weight", "block_sparse_moe.experts.w2_weight"),
            ("block_sparse_moe.experts.gate_up_proj.blocks", "block_sparse_moe.experts.down_proj.blocks"),
            ("mlp.switch_mlp.w13_weight", "mlp.switch_mlp.w2_weight")
        ]
        for (gu, dn) in fusedPairs where source.hasTensor("\(blk)\(gu)") && source.hasTensor("\(blk)\(dn)") {
            return (["\(blk)\(gu)"], nil, ["\(blk)\(dn)"])
        }
        if source.hasTensor("\(blk)mlp.switch_mlp.gate_proj.weight") {
            return (["\(blk)mlp.switch_mlp.gate_proj.weight"], ["\(blk)mlp.switch_mlp.up_proj.weight"], ["\(blk)mlp.switch_mlp.down_proj.weight"])
        }
        if source.hasTensor("\(blk)block_sparse_moe.experts.0.w1.weight") {
            let g = (0..<experts).map { "\(blk)block_sparse_moe.experts.\($0).w1.weight" }
            let u = (0..<experts).map { "\(blk)block_sparse_moe.experts.\($0).w3.weight" }
            let d = (0..<experts).map { "\(blk)block_sparse_moe.experts.\($0).w2.weight" }
            return (g, u, d)
        }
        let g = (0..<experts).map { "\(blk)mlp.experts.\($0).gate_proj.weight" }
        let u = (0..<experts).map { "\(blk)mlp.experts.\($0).up_proj.weight" }
        let d = (0..<experts).map { "\(blk)mlp.experts.\($0).down_proj.weight" }
        return (g, u, d)
    }

    static func makeFallbackView(
        bank: QWMoEExpertBank, n: Int, k: Int, arena: QWSubArena
    ) throws -> QWWeightView {
        if let wv = bank.weightView { return wv }
        let stub = try arena.allocate(QWTensorShape([max(1, k)], .bf16))
        guard let v = QWWeightView(blocks: stub, n: 1, k: k, containerKind: .bf16) else {
            throw QWStreamingSourceError.invalidLayout(name: "moe.fallback", reason: "invalid stub view")
        }
        return v
    }

    private static func loadStandardMHCIfNeeded(
        blk: String, layer: Int,
        source: any QWStreamingCheckpointSource,
        geometry: QWModelGeometry, arena: QWSubArena, hal: QWHal
    ) throws -> QWEngineDriver.MHCLayerWeights? {
        guard let mhc = geometry.mhcConfig, layer >= mhc.start, layer < mhc.end else { return nil }
        if source.hasTensor("\(blk)mhc_attn.weight") {
            let aw = try source.loadTensor(names: ["\(blk)mhc_attn.weight"], dtype: .f32, transform: .none, into: arena, hal: hal)
            let ab = try source.loadTensor(names: ["\(blk)mhc_attn.bias"], dtype: .f32, transform: .none, into: arena, hal: hal)
            let fw = try source.loadTensor(names: ["\(blk)mhc_ffn.weight"], dtype: .f32, transform: .none, into: arena, hal: hal)
            let fb = try source.loadTensor(names: ["\(blk)mhc_ffn.bias"], dtype: .f32, transform: .none, into: arena, hal: hal)
            return QWEngineDriver.MHCLayerWeights(attnW: aw, attnB: ab, ffnW: fw, ffnB: fb)
        }
        let attnSub = source.hasTensor("\(blk)self_attention_hyper_connection.mapping_proj.weight")
            ? "self_attention_hyper_connection" : "self_attn_hyper_connection"
        func loadContracted(_ sub: String) throws -> (QWTensorValue, QWTensorValue) {
            let pfx = "\(blk)\(sub)."
            let w = try source.loadTensor(names: ["\(pfx)mapping_proj.weight"], dtype: .f32, transform: .none, into: arena, hal: hal)
            let b = try source.loadTensor(names: ["\(pfx)bias"], dtype: .f32, transform: .none, into: arena, hal: hal)
            let c = mhc.streams
            let rows = 2 * c + (mhc.fixedIdentity ? 0 : c * c)
            let width = c * geometry.hidden
            let aPre: Float = source.hasTensor("\(pfx)alpha_pre")
                ? (try readSingleFloat(source, "\(pfx)alpha_pre", arena: arena, hal: hal)) : 1.0
            let aPost: Float = source.hasTensor("\(pfx)alpha_post")
                ? (try readSingleFloat(source, "\(pfx)alpha_post", arena: arena, hal: hal)) : 1.0
            let aRes: Float = source.hasTensor("\(pfx)alpha_res")
                ? (try readSingleFloat(source, "\(pfx)alpha_res", arena: arena, hal: hal)) : 1.0
            if aPre != 1.0 || aPost != 1.0 || aRes != 1.0 {
                let ptr = w.region.pointer.advanced(by: w.offset).assumingMemoryBound(to: Float.self)
                withExtendedLifetime(w.region.buffer) {
                    for r in 0..<rows {
                        let s: Float = (r < c) ? aPre : ((r < 2 * c) ? aPost : aRes)
                        let base = r * width
                        for col in 0..<width { ptr[base + col] *= s }
                    }
                }
            }
            return (w, b)
        }
        let (aw, ab) = try loadContracted(attnSub)
        let (fw, fb) = try loadContracted("mlp_hyper_connection")
        return QWEngineDriver.MHCLayerWeights(attnW: aw, attnB: ab, ffnW: fw, ffnB: fb)
    }

    private static func readSingleFloat(
        _ source: any QWStreamingCheckpointSource, _ name: String, arena: QWSubArena, hal: QWHal
    ) throws -> Float {
        let t = try source.loadTensor(names: [name], dtype: .f32, transform: .none, into: arena, hal: hal)
        let ptr = t.region.pointer.advanced(by: t.offset).assumingMemoryBound(to: Float.self)
        return withExtendedLifetime(t.region.buffer) { ptr[0] }
    }

    private static func loadStandardGDNOrKDA(
        blk: String,
        source: any QWStreamingCheckpointSource,
        geometry: QWModelGeometry, arena: QWSubArena, hal: QWHal
    ) throws -> QWEngineDriver.GdnW {
        let h = geometry.hidden
        let qkvC = geometry.gdnQKVChannels
        let zC = geometry.gdnZChannels
        let vh = geometry.gdnVHeads
        if geometry.gdnVectorDecay {
            let ap = source.hasTensor("\(blk)self_attn.q_proj.weight") ? "\(blk)self_attn." : "\(blk)attention."
            let inProj = try source.loadLinearView(
                names: ["\(ap)q_proj.weight", "\(ap)k_proj.weight", "\(ap)v_proj.weight"],
                n: qkvC, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
            let fgbProj: QWWeightView
            let bProjF16: QWTensorValue?
            let fB: QWTensorValue?
            let gB: QWTensorValue?
            if geometry.kdaConfig?.isFullRank == true {
                fgbProj = try source.loadLinearView(names: ["\(ap)f_proj.weight", "\(ap)g_proj.weight"], n: 2 * zC, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
                let rotX: QWTensorTransform = source.weightBasis.rotatesActivations ? .fwht32Ortho : .none
                bProjF16 = try source.loadTensor(names: ["\(ap)b_proj.weight"], dtype: .f16, transform: rotX, into: arena, hal: hal)
                fB = nil; gB = nil
            } else {
                let lr = geometry.kdaConfig?.lowRankDim ?? geometry.gdnLowRankDim
                fgbProj = try source.loadLinearView(names: ["\(ap)f_a_proj.weight", "\(ap)g_a_proj.weight", "\(ap)b_proj.weight"], n: 2 * lr + vh, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
                fB = try source.loadTensor(names: ["\(ap)f_b_proj.weight"], dtype: .f16, transform: .none, into: arena, hal: hal)
                gB = try source.loadTensor(names: ["\(ap)g_b_proj.weight"], dtype: .f16, transform: .none, into: arena, hal: hal)
                bProjF16 = nil
            }
            let convNames = source.hasTensor("\(ap)q_conv1d.weight")
                ? ["\(ap)q_conv1d.weight", "\(ap)k_conv1d.weight", "\(ap)v_conv1d.weight"]
                : ["\(ap)conv1d.weight"]
            let conv = try source.loadTensor(names: convNames, dtype: .f16, transform: .none, into: arena, hal: hal)
            let normW = try source.loadTensor(names: ["\(ap)o_norm.weight"], dtype: .f16, transform: .none, into: arena, hal: hal)
            let aLog = try source.loadTensor(names: ["\(ap)A_log"], dtype: .f32, transform: .none, into: arena, hal: hal)
            let dtBias = try source.loadTensor(names: ["\(ap)dt_bias"], dtype: .f32, transform: .none, into: arena, hal: hal)
            let outName = source.hasTensor("\(ap)o_proj.weight") ? "\(ap)o_proj.weight" : "\(ap)dense.weight"
            let out = try source.loadLinearView(names: [outName], n: h, k: zC, dtype: .bf16, transform: .none, into: arena, hal: hal)
            return QWEngineDriver.GdnW(
                inProj: inProj, qkv: inProj, z: inProj, a: fgbProj, b: fgbProj,
                conv: conv, normW: normW, aLog: aLog, dtBias: dtBias, out: out,
                fgbProj: fgbProj, bProjF16: bProjF16, fB: fB, gB: gB)
        }
        let gp = (source.hasTensor("\(blk)linear_attn.out_proj.weight")
            || source.hasTensor("\(blk)linear_attn.in_proj_qkv.weight")
            || source.hasTensor("\(blk)linear_attn.in_proj_qkvz.weight"))
            ? "\(blk)linear_attn." : "\(blk)self_attn."
        let inProj = try source.loadLinearView(
            names: ["\(gp)in_proj_qkv.weight", "\(gp)in_proj_z.weight", "\(gp)in_proj_a.weight", "\(gp)in_proj_b.weight"],
            n: geometry.gdnTotalN, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let conv = try source.loadTensor(names: ["\(gp)conv1d.weight"], dtype: .f16, transform: .none, into: arena, hal: hal)
        let normW = try source.loadTensor(names: ["\(gp)norm.weight"], dtype: .f16, transform: .none, into: arena, hal: hal)
        let aLog = try source.loadTensor(names: ["\(gp)A_log"], dtype: .f32, transform: .none, into: arena, hal: hal)
        let dtBias = try source.loadTensor(names: ["\(gp)dt_bias"], dtype: .f32, transform: .none, into: arena, hal: hal)
        let out = try source.loadLinearView(names: ["\(gp)out_proj.weight"], n: h, k: zC, dtype: .bf16, transform: .none, into: arena, hal: hal)
        return QWEngineDriver.GdnW(
            inProj: inProj, qkv: inProj, z: inProj, a: inProj, b: inProj,
            conv: conv, normW: normW, aLog: aLog, dtBias: dtBias, out: out)
    }

    private static func loadStandardHCA(
        blk: String, layer: Int,
        source: any QWStreamingCheckpointSource,
        geometry: QWModelGeometry, arena: QWSubArena, hal: QWHal
    ) throws -> QWHCAAttnOperator.LayerWeights {
        guard let hca = geometry.hcaConfig else {
            throw QWEngineDriverError.badConfig("missing hcaConfig on layer \(layer)")
        }
        let h = geometry.hidden
        let qH = hca.qHeads, hd = hca.headDim, qR = hca.qLoraRank
        let oG = max(1, hca.oGroups), oR = hca.oLoraRank, groupIn = (qH / oG) * hd
        let inNames = source.hasTensor("\(blk)self_attn.fused_in_proj.weight")
            ? ["\(blk)self_attn.fused_in_proj.weight"]
            : ["\(blk)self_attn.linear_q_down_proj.weight", "\(blk)self_attn.linear_kv_proj.weight",
               "\(blk)self_attn.core_attention.compressor.linear_wkv.weight",
               "\(blk)self_attn.core_attention.compressor.linear_wgate.weight"]
        let wFusedIn = try source.loadLinearView(names: inNames, n: qR + 3 * hd, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let qNormW = try source.loadTensor(names: [firstExisting(source, ["\(blk)self_attn.q_norm.weight", "\(blk)self_attn.q_layernorm.weight"]) ?? "\(blk)self_attn.q_norm.weight"], dtype: .f16, transform: .none, into: arena, hal: hal)
        let kvNormW = try source.loadTensor(names: [firstExisting(source, ["\(blk)self_attn.kv_norm.weight", "\(blk)self_attn.kv_layernorm.weight"]) ?? "\(blk)self_attn.kv_norm.weight"], dtype: .f16, transform: .none, into: arena, hal: hal)
        let compNormW = try source.loadTensor(names: [firstExisting(source, ["\(blk)self_attn.comp_norm.weight", "\(blk)self_attn.core_attention.compressor.norm.weight"]) ?? "\(blk)self_attn.comp_norm.weight"], dtype: .f16, transform: .none, into: arena, hal: hal)
        let apeName = firstExisting(source, ["\(blk)self_attn.compressor.ape", "\(blk)self_attn.core_attention.compressor.ape"]) ?? "\(blk)self_attn.compressor.ape"
        let ape = try source.loadTensor(names: [apeName], dtype: .f32, transform: .none, into: arena, hal: hal)
        let qUpNames = source.hasTensor("\(blk)self_attn.q_up_gate_proj.weight")
            ? ["\(blk)self_attn.q_up_gate_proj.weight"]
            : ["\(blk)self_attn.linear_q_up_proj.weight", "\(blk)self_attn.gate_proj.weight"]
        let wQUpGate = try source.loadLinearView(names: qUpNames, n: qH * hd + oG * oR, k: qR, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let woAName = firstExisting(source, ["\(blk)self_attn.wo_a.weight", "\(blk)self_attn.linear_o_group_proj"]) ?? "\(blk)self_attn.wo_a.weight"
        let woA = try source.loadLinearView(names: [woAName], n: oG * oR, k: groupIn, dtype: .f16, transform: .none, into: arena, hal: hal)
        let woB = try source.loadLinearView(names: ["\(blk)self_attn.o_proj.weight"], n: h, k: oG * oR, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let vhaMix = hca.useVHA ? try loadVHAMix(blk: blk, qHeads: qH, source: source, arena: arena, hal: hal) : nil
        let sinkName = firstExisting(source, ["\(blk)self_attn.attn_sink", "\(blk)self_attn.core_attention.attn_sink", "\(blk)self_attn.core_attention.softmax_offset"])
        let attnSink = (hca.hasAttnSinkBias && sinkName != nil)
            ? try source.loadTensor(names: [sinkName!], dtype: .f32, transform: .none, into: arena, hal: hal) : nil
        return QWHCAAttnOperator.LayerWeights(
            wFusedIn: wFusedIn, qNormW: qNormW, kvNormW: kvNormW, compNormW: compNormW,
            ape: ape, wQUpGate: wQUpGate, woA: woA, woARawF16: nil, woB: woB,
            vhaMix: vhaMix, attnSink: attnSink)
    }

    private static func loadVHAMix(
        blk: String, qHeads: Int,
        source: any QWStreamingCheckpointSource, arena: QWSubArena, hal: QWHal
    ) throws -> QWTensorValue {
        if source.hasTensor("\(blk)self_attn.vha_mix.weight") {
            return try source.loadTensor(names: ["\(blk)self_attn.vha_mix.weight"], dtype: .f16, transform: .none, into: arena, hal: hal)
        }
        let uT = try source.loadTensor(names: ["\(blk)self_attn.vha_postmix_U"], dtype: .f32, transform: .none, into: arena, hal: hal)
        let vT = try source.loadTensor(names: ["\(blk)self_attn.vha_postmix_V"], dtype: .f32, transform: .none, into: arena, hal: hal)
        let rank = max(1, uT.shape.elementCount / max(1, qHeads))
        let out = try arena.allocate(QWTensorShape([qHeads * qHeads], .f16))
        let uPtr = uT.region.pointer.advanced(by: uT.offset).assumingMemoryBound(to: Float.self)
        let vPtr = vT.region.pointer.advanced(by: vT.offset).assumingMemoryBound(to: Float.self)
        let oPtr = out.region.pointer.advanced(by: out.offset).assumingMemoryBound(to: UInt16.self)
        withExtendedLifetime((uT.region.buffer, vT.region.buffer, out.region.buffer)) {
            for i in 0..<qHeads {
                for j in 0..<qHeads {
                    var acc: Float = (i == j) ? 1.0 : 0.0
                    for r in 0..<rank { acc += vPtr[i * rank + r] * uPtr[j * rank + r] }
                    oPtr[i * qHeads + j] = QWQuant.f32tof16Bits(acc)
                }
            }
        }
        return out
    }

    private static func loadStandardAttn(
        blk: String, layer: Int,
        source: any QWStreamingCheckpointSource,
        geometry: QWModelGeometry, arena: QWSubArena, hal: QWHal
    ) throws -> QWEngineDriver.AttnW {
        if geometry.usesDecoupledRopeMLA {
            return try loadDecoupledMLA(blk: blk, layer: layer, source: source, geometry: geometry, arena: arena, hal: hal)
        }
        if geometry.usesAnyMLA {
            return try loadNoPEMLA(blk: blk, source: source, geometry: geometry, arena: arena, hal: hal)
        }
        let h = geometry.hidden
        let qkvProj = try source.loadLinearView(
            names: ["\(blk)self_attn.q_proj.weight", "\(blk)self_attn.k_proj.weight", "\(blk)self_attn.v_proj.weight"],
            n: geometry.attnProjTotalN, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let o = try source.loadLinearView(
            names: ["\(blk)self_attn.o_proj.weight"], n: h, k: geometry.qChannels,
            dtype: .bf16, transform: .none, into: arena, hal: hal)
        let shift = normShift(geometry: geometry)
        let wq = source.hasTensor("\(blk)self_attn.q_norm.weight")
            ? try source.loadTensor(names: ["\(blk)self_attn.q_norm.weight"], dtype: .f16, transform: shift, into: arena, hal: hal)
            : nil
        let wkTiled: QWTensorValue?
        if source.hasTensor("\(blk)self_attn.k_norm.weight") {
            let kn = try source.loadTensor(names: ["\(blk)self_attn.k_norm.weight"], dtype: .f16, transform: shift, into: arena, hal: hal)
            let tiled = try arena.allocate(QWTensorShape([geometry.kvHeads * geometry.headDim], .f16))
            let srcP = kn.region.pointer.advanced(by: kn.offset)
            let dstP = tiled.region.pointer.advanced(by: tiled.offset)
            withExtendedLifetime((kn.region.buffer, tiled.region.buffer)) {
                for kh in 0..<geometry.kvHeads {
                    dstP.advanced(by: kh * geometry.headDim * 2).copyMemory(from: srcP, byteCount: geometry.headDim * 2)
                }
            }
            wkTiled = tiled
        } else {
            wkTiled = nil
        }
        let qkvBias: QWTensorValue? = geometry.descriptor.hasQKVBias
            ? try source.loadTensor(names: ["\(blk)self_attn.q_proj.bias", "\(blk)self_attn.k_proj.bias", "\(blk)self_attn.v_proj.bias"],
                                    dtype: .f16, transform: .none, into: arena, hal: hal) : nil
        let oBias: QWTensorValue? = geometry.descriptor.hasAttnOutputBias
            ? try source.loadTensor(names: ["\(blk)self_attn.o_proj.bias"], dtype: .f16, transform: .none, into: arena, hal: hal) : nil
        return QWEngineDriver.AttnW(
            qkvProj: qkvProj, q: qkvProj, k: qkvProj, v: qkvProj, o: o,
            wq: wq, wkTiled: wkTiled, qkvBias: qkvBias, oBias: oBias)
    }

    private static func loadNoPEMLA(
        blk: String, source: any QWStreamingCheckpointSource,
        geometry: QWModelGeometry, arena: QWSubArena, hal: QWHal
    ) throws -> QWEngineDriver.AttnW {
        let h = geometry.hidden
        let qRank = geometry.qLoraRank, kvRank = geometry.kvLoraRank
        let qTotal = geometry.qHeads * geometry.headDim, vTotal = geometry.qHeads * geometry.vHeadDim
        let idxH = geometry.indexerHeads, idxD = geometry.indexerHeadDim
        let qkvProj = try source.loadLinearView(
            names: ["\(blk)self_attn.q_a_proj.weight", "\(blk)self_attn.kv_a_proj_with_mqa.weight", "\(blk)self_attn.indexer.wk.weight"],
            n: qRank + kvRank + idxD, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let qANorm = try source.loadTensor(names: ["\(blk)self_attn.q_a_layernorm.weight"], dtype: .f16, transform: .none, into: arena, hal: hal)
        let kvANorm = try source.loadTensor(names: ["\(blk)self_attn.kv_a_layernorm.weight"], dtype: .f16, transform: .none, into: arena, hal: hal)
        let kNormW = try source.loadTensor(names: ["\(blk)self_attn.indexer.k_norm.weight"], dtype: .f16, transform: .none, into: arena, hal: hal)
        let kNormB = try source.loadTensor(names: ["\(blk)self_attn.indexer.k_norm.bias"], dtype: .f16, transform: .none, into: arena, hal: hal)
        let rot = source.weightBasis.rotatesActivations
        let headScale = 1.0 / sqrt(Float(max(1, idxH)))
        let gateT = try source.loadTensor(names: ["\(blk)self_attn.indexer.index_kpool_compress_gate"], dtype: .f16,
                                          transform: rot ? .fwht32Ortho : .none, into: arena, hal: hal)
        let wProjT = try source.loadTensor(names: ["\(blk)self_attn.indexer.weights_proj.weight"], dtype: .f16,
                                           transform: rot ? .scaleThenFWHT32Ortho(headScale) : .scale(headScale), into: arena, hal: hal)
        let wGate = try concatF16Tensors([gateT, wProjT], into: arena)
        let ape = try source.loadTensor(names: ["\(blk)self_attn.indexer.index_kpool_compress_ape"], dtype: .f16, transform: .none, into: arena, hal: hal)
        let qBProj = try source.loadLinearView(names: ["\(blk)self_attn.q_b_proj.weight", "\(blk)self_attn.indexer.wq_b.weight"],
                                               n: qTotal + idxH * idxD, k: qRank, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let kvBProj = try source.loadLinearView(names: ["\(blk)self_attn.kv_b_proj.weight"], n: qTotal + vTotal, k: kvRank, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let o = try source.loadLinearView(names: ["\(blk)self_attn.o_proj.weight"], n: h, k: vTotal, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let mlaW = QWMLAAttnOperator.LayerWeights(
            qANormW: qANorm, kvANormW: kvANorm, kNormW: kNormW, kNormB: kNormB,
            wGateWeights: wGate, ape: ape, qBProj: qBProj, kvBProj: kvBProj)
        return QWEngineDriver.AttnW(qkvProj: qkvProj, q: qkvProj, k: qkvProj, v: qkvProj, o: o, wq: nil, wkTiled: nil, mla: mlaW)
    }

    private static func loadDecoupledMLA(
        blk: String, layer: Int, source: any QWStreamingCheckpointSource,
        geometry: QWModelGeometry, arena: QWSubArena, hal: QWHal
    ) throws -> QWEngineDriver.AttnW {
        let mla = geometry.mlaConfig, hmla = geometry.hybridMLAConfig
        let h = geometry.hidden
        let qH = mla?.qHeads ?? hmla?.qHeads ?? geometry.qHeads
        let qR = mla?.qLoraRank ?? hmla?.qLoraRank ?? 0
        let kvR = mla?.kvLoraRank ?? hmla?.kvLoraRank ?? geometry.kvLoraRank
        let nopeD = mla?.qkNopeHeadDim ?? hmla?.qkNopeHeadDim ?? geometry.qkNopeHeadDim
        let ropeD = mla?.qkRopeHeadDim ?? hmla?.qkRopeHeadDim ?? geometry.qkRopeHeadDim
        let vD = mla?.vHeadDim ?? hmla?.vHeadDim ?? geometry.vHeadDim
        let isDirectQ = mla?.isDirectQ ?? (qR <= 0)
        let denseOnly = mla?.denseAttentionLayers.contains(layer) == true
        let hasIdx = !denseOnly && (mla?.hasIndexer ?? (geometry.indexerHeads > 0))
        let outGateMode = mla?.outputGateMode ?? (geometry.attnOutputGate ? .elementWiseFromQLora : .none)
        let inlineGate = outGateMode == .elementWiseFromQLora
        let idxH = hasIdx ? max(1, geometry.indexerHeads) : 0
        let idxD = hasIdx ? max(32, geometry.indexerHeadDim) : 0
        let ap = (source.hasTensor("\(blk)self_attn.kv_a_proj_with_mqa.weight") || source.hasTensor("\(blk)self_attn.q_a_proj.weight"))
            ? "\(blk)self_attn." : "\(blk)attention."
        let idxP = source.hasTensor("\(ap)indexer.wk.weight") ? "\(ap)indexer." : "\(ap)core_attention.indexer."
        let fuseGate = outGateMode == .elementWiseFromHidden && source.hasTensor("\(ap)gate_proj.weight")

        var qkvNames: [String] = []
        var qkvRows = 0
        if !isDirectQ { qkvNames.append("\(ap)q_a_proj.weight"); qkvRows += qR }
        qkvNames.append("\(ap)kv_a_proj_with_mqa.weight"); qkvRows += kvR + ropeD
        if hasIdx { qkvNames.append("\(idxP)wk.weight"); qkvRows += idxD }
        if fuseGate { qkvNames.append("\(ap)gate_proj.weight"); qkvRows += qH * vD }
        let qkvProj = try source.loadLinearView(names: qkvNames, n: qkvRows, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)

        let (qAN, kvAN, qAG, kvAG) = try loadMLALatentNorms(ap: ap, isDirectQ: isDirectQ, qR: qR, kvR: kvR, source: source, geometry: geometry, arena: arena, hal: hal)
        let rotX: QWTensorTransform = source.weightBasis.rotatesActivations ? .fwht32Ortho : .none
        let kNW: QWTensorValue, kNB: QWTensorValue, wGate: QWTensorValue
        if hasIdx {
            kNW = try source.loadTensor(names: ["\(idxP)k_norm.weight"], dtype: .f16, transform: .none, into: arena, hal: hal)
            kNB = (mla?.indexerKNormIsRMS == true) ? kNW
                : try source.loadTensor(names: ["\(idxP)k_norm.bias"], dtype: .f16, transform: .none, into: arena, hal: hal)
            wGate = try source.loadTensor(names: ["\(idxP)weights_proj.weight"], dtype: .f16, transform: rotX, into: arena, hal: hal)
        } else {
            kNW = kvAN; kNB = kvAN; wGate = kvAN
        }

        let qBProj = try loadDecoupledMLAQB(
            ap: ap, idxP: idxP, isDirectQ: isDirectQ, hasIdx: hasIdx, inlineGate: inlineGate,
            qH: qH, nopeD: nopeD, ropeD: ropeD, vD: vD, qR: qR, h: h, idxH: idxH, idxD: idxD,
            source: source, arena: arena, hal: hal)
        let kvBProj = try source.loadLinearView(names: ["\(ap)kv_b_proj.weight"], n: qH * (nopeD + vD), k: kvR, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let oName = source.hasTensor("\(ap)o_proj.weight") ? "\(ap)o_proj.weight" : "\(ap)dense.weight"
        let o = try source.loadLinearView(names: [oName], n: h, k: qH * vD, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let extGate = outGateMode == .headWiseFromHidden || (outGateMode == .elementWiseFromHidden && !fuseGate)
        let oGateF16 = extGate ? try source.loadTensor(names: ["\(ap)g_proj.weight"], dtype: .f16, transform: rotX, into: arena, hal: hal) : nil
        let vhaMix = (mla?.useVHA ?? hmla?.useVHA ?? false) ? try loadVHAMix(blk: blk, qHeads: qH, source: source, arena: arena, hal: hal) : nil
        let sinkN = firstExisting(source, ["\(ap)attn_sink", "\(ap)core_attention.softmax_offset"])
        let attnSink = ((mla?.hasAttnSinkBias ?? hmla?.hasAttnSinkBias ?? false) && sinkN != nil)
            ? try source.loadTensor(names: [sinkN!], dtype: .f32, transform: .none, into: arena, hal: hal) : nil
        let fGate = (hasIdx && source.hasTensor("\(idxP)linear_gate.weight"))
            ? try source.loadTensor(names: ["\(idxP)linear_gate.weight"], dtype: .f16, transform: rotX, into: arena, hal: hal) : nil
        let fBias = (fGate != nil && source.hasTensor("\(idxP)flashindexer_bias"))
            ? try source.loadTensor(names: ["\(idxP)flashindexer_bias"], dtype: .f32, transform: .none, into: arena, hal: hal) : nil
        let mlaW = QWMLAAttnOperator.LayerWeights(
            qANormW: qAN, kvANormW: kvAN, kNormW: kNW, kNormB: kNB,
            wGateWeights: wGate, ape: nil, qBProj: qBProj, kvBProj: kvBProj,
            vhaMix: vhaMix, attnSink: attnSink, hasOGate: outGateMode != .none,
            oGateF16: oGateF16, flashGateW: fGate, flashBias: fBias,
            qAGatedNorm: qAG, kvAGatedNorm: kvAG, alphaQ: mla?.alphaQ, alphaKV: mla?.alphaKV,
            indexerKNormIsRMS: mla?.indexerKNormIsRMS, softmaxScaleOverride: mla?.softmaxScale,
            denseOnly: denseOnly, oGateInQKV: fuseGate)
        return QWEngineDriver.AttnW(qkvProj: qkvProj, q: qkvProj, k: qkvProj, v: qkvProj, o: o, wq: nil, wkTiled: nil, mla: mlaW)
    }

    private static func loadMLALatentNorms(
        ap: String, isDirectQ: Bool, qR: Int, kvR: Int,
        source: any QWStreamingCheckpointSource, geometry: QWModelGeometry,
        arena: QWSubArena, hal: QWHal
    ) throws -> (QWTensorValue, QWTensorValue, QWMLAAttnOperator.GatedLatentNorm?, QWMLAAttnOperator.GatedLatentNorm?) {
        if let gn = geometry.gatedNormConfig {
            let kvW = try loadGatedNorm(source: source, prefix: "\(ap)kv_a_layernorm.", dim: kvR, config: gn, geometry: geometry, arena: arena, hal: hal)
            let kvG = QWMLAAttnOperator.GatedLatentNorm(weight: kvW.weight, gateUp: kvW.gateUp, gateDown: kvW.gateDown, rank: kvW.rank, gatingWeight: kvW.gatingWeight, zeroCentered: kvW.zeroCentered)
            if !isDirectQ {
                let qW = try loadGatedNorm(source: source, prefix: "\(ap)q_a_layernorm.", dim: qR, config: gn, geometry: geometry, arena: arena, hal: hal)
                let qG = QWMLAAttnOperator.GatedLatentNorm(weight: qW.weight, gateUp: qW.gateUp, gateDown: qW.gateDown, rank: qW.rank, gatingWeight: qW.gatingWeight, zeroCentered: qW.zeroCentered)
                return (qW.weight, kvW.weight, qG, kvG)
            }
            return (kvW.weight, kvW.weight, nil, kvG)
        }
        let kvAN = try source.loadTensor(names: ["\(ap)kv_a_layernorm.weight"], dtype: .f16, transform: .none, into: arena, hal: hal)
        let qAN = isDirectQ ? kvAN : try source.loadTensor(names: ["\(ap)q_a_layernorm.weight"], dtype: .f16, transform: .none, into: arena, hal: hal)
        return (qAN, kvAN, nil, nil)
    }

    private static func loadDecoupledMLAQB(
        ap: String, idxP: String, isDirectQ: Bool, hasIdx: Bool, inlineGate: Bool,
        qH: Int, nopeD: Int, ropeD: Int, vD: Int, qR: Int, h: Int, idxH: Int, idxD: Int,
        source: any QWStreamingCheckpointSource, arena: QWSubArena, hal: QWHal
    ) throws -> QWWeightView {
        let qIn = isDirectQ ? h : qR
        let qCh = qH * (nopeD + ropeD + (inlineGate ? vD : 0))
        if isDirectQ {
            let qN = source.hasTensor("\(ap)q_proj.weight") ? "\(ap)q_proj.weight" : "\(ap)q_b_proj.weight"
            let xform: QWTensorTransform = (source.sourceKind != .qwp && !inlineGate)
                ? .deinterleaveMLAQ(qHeads: qH, nopeDim: nopeD, ropeDim: ropeD) : .none
            if !hasIdx {
                return try source.loadLinearView(names: [qN], n: qCh, k: qIn, dtype: .bf16, transform: xform, into: arena, hal: hal)
            }
            let qView = try source.loadLinearView(names: [qN], n: qCh, k: qIn, dtype: .bf16, transform: xform, into: arena, hal: hal)
            let wqB = try source.loadLinearView(names: ["\(idxP)wq_b.weight"], n: idxH * idxD, k: qIn, dtype: .bf16, transform: .none, into: arena, hal: hal)
            return try concatLinearViews([qView, wqB], k: qIn, into: arena)
        }
        if hasIdx && source.hasTensor("\(ap)q_b_gate_idx_proj.weight") {
            return try source.loadLinearView(names: ["\(ap)q_b_gate_idx_proj.weight"], n: qCh + idxH * idxD, k: qIn, dtype: .bf16, transform: .none, into: arena, hal: hal)
        }
        if source.hasTensor("\(ap)q_b_nope_proj.weight") {
            var ns = ["\(ap)q_b_nope_proj.weight", "\(ap)q_b_rope_proj.weight"]
            var rows = qH * (nopeD + ropeD)
            if inlineGate { ns.append("\(ap)gate_proj.weight"); rows += qH * vD }
            if hasIdx { ns.append("\(idxP)wq_b.weight"); rows += idxH * idxD }
            return try source.loadLinearView(names: ns, n: rows, k: qIn, dtype: .bf16, transform: .none, into: arena, hal: hal)
        }
        let xform: QWTensorTransform = source.sourceKind != .qwp
            ? .deinterleaveMLAQ(qHeads: qH, nopeDim: nopeD, ropeDim: ropeD) : .none
        let baseQ = try source.loadLinearView(names: ["\(ap)q_b_proj.weight"], n: qH * (nopeD + ropeD), k: qIn, dtype: .bf16, transform: xform, into: arena, hal: hal)
        if !inlineGate && !hasIdx { return baseQ }
        var parts = [baseQ]
        if inlineGate {
            parts.append(try source.loadLinearView(names: ["\(ap)gate_proj.weight"], n: qH * vD, k: qIn, dtype: .bf16, transform: .none, into: arena, hal: hal))
        }
        if hasIdx {
            parts.append(try source.loadLinearView(names: ["\(idxP)wq_b.weight"], n: idxH * idxD, k: qIn, dtype: .bf16, transform: .none, into: arena, hal: hal))
        }
        return try concatLinearViews(parts, k: qIn, into: arena)
    }

    static func concatF16Tensors(_ tensors: [QWTensorValue], into arena: QWSubArena) throws -> QWTensorValue {
        let total = tensors.reduce(0) { $0 + $1.shape.elementCount }
        let out = try arena.allocate(QWTensorShape([total], .f16))
        let dst = out.region.pointer.advanced(by: out.offset)
        var off = 0
        withExtendedLifetime(out.region.buffer) {
            for t in tensors {
                let src = t.region.pointer.advanced(by: t.offset)
                withExtendedLifetime(t.region.buffer) {
                    dst.advanced(by: off).copyMemory(from: src, byteCount: t.bytes)
                }
                off += t.bytes
            }
        }
        return out
    }

    static func concatLinearViews(_ views: [QWWeightView], k: Int, into arena: QWSubArena) throws -> QWWeightView {
        let first = views[0]
        let totalN = views.reduce(0) { $0 + $1.n }
        let totalBytes = views.reduce(0) { $0 + $1.blocks.bytes }
        let dt: QWDType = first.containerKind == .bf16 ? .bf16 : .f16
        let out = try arena.allocate(QWTensorShape([totalBytes / 2], dt))
        let dst = out.region.pointer.advanced(by: out.offset)
        var off = 0
        withExtendedLifetime(out.region.buffer) {
            for v in views {
                let src = v.blocks.region.pointer.advanced(by: v.blocks.offset)
                withExtendedLifetime(v.blocks.region.buffer) {
                    dst.advanced(by: off).copyMemory(from: src, byteCount: v.blocks.bytes)
                }
                off += v.blocks.bytes
            }
        }
        guard let merged = QWWeightView(blocks: out, n: totalN, k: k, containerKind: first.containerKind) else {
            throw QWStreamingSourceError.invalidLayout(name: "concatLinearViews", reason: "merged view invalid")
        }
        return merged
    }
}
