// QWLayerStreamTapRunner+HostMaterialize.swift — HyperStream, Inkling-2, and epilogue
// weight materialization helpers over QWStreamingCheckpointSource.
import Darwin
import Foundation
import Metal
import QWAlloc
import QWAttn
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWHyperPLE
import QWLoad
import QWNorm
import QWQuant
import QWRope

extension QWStreamMaterializer {
    static func sliceFrom(_ tv: QWTensorValue) -> Ink2Slice {
        Ink2Slice(buffer: tv.region.buffer, offset: tv.region.base + tv.offset, length: tv.bytes)
    }

    static func linearFrom(_ view: QWWeightView) -> Ink2LinearW {
        if view.containerKind == .bf16 {
            return .bf16(QWGemmFP.BF16Bank(weights: QWFPBufferSlice(view.blocks), n: view.n, k: view.k))
        }
        return .quant(view)
    }

    // MARK: - HyperStream Layer & Head Materializers

    static func loadHyperStreamHC(
        prefix: String,
        source: any QWStreamingCheckpointSource,
        descriptor: QWModelDescriptor,
        arena: QWSubArena,
        hal: QWHal
    ) throws -> FNGPUHC {
        guard let hc = descriptor.hcCount, let lowrank = descriptor.hcLowrank else {
            throw QWEngineDriverError.badConfig("HyperStream HC metadata missing")
        }
        let h = descriptor.hidden
        let w = hc * h
        let norm = try source.loadTensor(names: ["\(prefix)hc_norm.weight"], dtype: .f32, transform: .none, into: arena, hal: hal)
        let inj = try source.loadTensor(names: ["\(prefix)block_inject_weight.weight"], dtype: .bf16, transform: .none, into: arena, hal: hal)
        let down = try source.loadLinearView(names: ["\(prefix)input_mix_weight_down.weight"], n: lowrank, k: w, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let up = try source.loadLinearView(names: ["\(prefix)input_mix_weight_up.weight"], n: w, k: lowrank, dtype: .bf16, transform: .none, into: arena, hal: hal)
        return FNGPUHC(norm: norm, injectBF16: inj, down: down, up: up, hc: hc, hidden: h, lowrank: lowrank, eps: descriptor.rmsEps)
    }

    static func loadHyperStreamLayer(
        _ layer: Int,
        source: any QWStreamingCheckpointSource,
        descriptor: QWModelDescriptor,
        arena: QWSubArena,
        hal: QWHal,
        rope: QWRopeCPU,
        gdnStates: [QWTensorValue],
        gdnConv: [QWTensorValue],
        pleHistory: [QWTensorValue]
    ) throws -> FNGPULayerWeights {
        let blk = layerPrefix(source: source, layer: layer)
        let h = descriptor.hidden
        let hc = descriptor.hcCount ?? 1
        let width = hc * h
        let mixer: FNGPUMixer
        if !descriptor.isFullAttention(layer) {
            mixer = .gdn(try loadHyperGDN(
                blk: blk, source: source, descriptor: descriptor,
                arena: arena, hal: hal, states: gdnStates, convState: gdnConv))
        } else {
            mixer = .attention(try loadHyperAttn(
                blk: blk, source: source, descriptor: descriptor,
                arena: arena, hal: hal, rope: rope))
        }
        let ffn: FNGPUFFN
        if descriptor.numExperts != nil {
            ffn = .moe(try loadHyperMoE(blk: blk, layer: layer, source: source, descriptor: descriptor, arena: arena, hal: hal))
        } else {
            ffn = .dense(try loadHyperDenseMLP(blk: blk, layer: layer, source: source, descriptor: descriptor, arena: arena, hal: hal))
        }
        let ple: FNGPUPLE?
        if descriptor.pleModuleIndices.contains(layer) {
            ple = try loadHyperPLE(
                blk: blk, width: width, source: source, descriptor: descriptor,
                arena: arena, hal: hal, history: pleHistory)
        } else {
            ple = nil
        }
        let attnHC = try loadHyperStreamHC(prefix: "\(blk)attn_hyper_connection.", source: source, descriptor: descriptor, arena: arena, hal: hal)
        let mlpHC = try loadHyperStreamHC(prefix: "\(blk)mlp_hyper_connection.", source: source, descriptor: descriptor, arena: arena, hal: hal)
        return FNGPULayerWeights(index: layer, mixer: mixer, attnHC: attnHC, mlpHC: mlpHC, ffn: ffn, ple: ple)
    }

    private static func loadHyperGDN(
        blk: String,
        source: any QWStreamingCheckpointSource,
        descriptor: QWModelDescriptor,
        arena: QWSubArena,
        hal: QWHal,
        states: [QWTensorValue],
        convState: [QWTensorValue]
    ) throws -> FNGPUGDNMixer {
        let gp = "\(blk)linear_attn."
        let h = descriptor.hidden
        let kH = descriptor.gdnQKHeads, vH = descriptor.gdnVHeads, kD = descriptor.gdnHeadDim, vD = descriptor.gdnHeadDim
        let convDim = 2 * kH * kD + vH * vD
        let valDim = vH * vD
        let qkvZ = try source.loadLinearView(
            names: ["\(gp)in_proj_qkv.weight", "\(gp)in_proj_z.weight"],
            n: convDim + valDim, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let subDt: QWDType = qkvZ.containerKind == .bf16 ? .bf16 : .f16
        let qkvBytes = convDim * qkvZ.rowBytes
        let zBytes = valDim * qkvZ.rowBytes
        let qkvV = qkvZ.subview(blocks: qkvZ.blocks.slice(byteOffset: 0, count: qkvBytes / 2, dtype: subDt), n: convDim, k: h)!
        let zV = qkvZ.subview(blocks: qkvZ.blocks.slice(byteOffset: qkvBytes, count: zBytes / 2, dtype: subDt), n: valDim, k: h)!
        let outV = try source.loadLinearView(names: ["\(gp)out_proj.weight"], n: h, k: valDim, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let inProjBA = try source.loadLinearView(
            names: ["\(gp)in_proj_b.weight", "\(gp)in_proj_a.weight"],
            n: 2 * vH, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let ba32 = try source.loadTensor(
            names: ["\(gp)in_proj_b.weight", "\(gp)in_proj_a.weight"],
            dtype: .f32, transform: .none, into: arena, hal: hal)
        let b32 = ba32.slice(byteOffset: 0, count: vH * h, dtype: .f32)
        let a32 = ba32.slice(byteOffset: vH * h * 4, count: vH * h, dtype: .f32)
        let conv = try source.loadTensor(names: ["\(gp)conv1d.weight"], dtype: .f32, transform: .none, into: arena, hal: hal)
        let normW = try source.loadTensor(names: ["\(gp)norm.weight"], dtype: .f32, transform: .none, into: arena, hal: hal)
        let aLog = try source.loadTensor(names: ["\(gp)A_log"], dtype: .f32, transform: .none, into: arena, hal: hal)
        let dtBias = try source.loadTensor(names: ["\(gp)dt_bias"], dtype: .f32, transform: .none, into: arena, hal: hal)
        return FNGPUGDNMixer(
            qkv: qkvV, z: zV, qkvZ: qkvZ, out: outV, inProjBA: inProjBA,
            conv: conv, normWeight: normW, aLog: aLog, dtBias: dtBias,
            inProjB: b32, inProjA: a32, inProjBA32: ba32,
            states: states, convState: convState, replayLog: nil,
            vHeads: vH, kHeads: kH, kDim: kD, vDim: vD, convDim: convDim)
    }

    private static func loadHyperAttn(
        blk: String,
        source: any QWStreamingCheckpointSource,
        descriptor: QWModelDescriptor,
        arena: QWSubArena,
        hal: QWHal,
        rope: QWRopeCPU
    ) throws -> FNGPUAttnMixer {
        let ap = "\(blk)self_attn.", ixp = "\(ap)indexer."
        let h = descriptor.hidden
        let ixH: Int, ixKV: Int, ixD: Int, ixComp: Int, blockTopK: Int
        let bankNames: [String]
        let iqNorm: QWTensorValue?, ikNorm: QWTensorValue?
        if let qsaH = descriptor.indexerHeads {
            guard let kv = descriptor.indexerKvHeads,
                  let dim = descriptor.indexerHeadDim,
                  let comp = descriptor.indexerCompressRatio,
                  let budget = descriptor.indexerBudget else {
                throw QWEngineDriverError.badConfig("HyperStream QSA indexer metadata incomplete")
            }
            ixH = qsaH; ixKV = kv; ixD = dim; ixComp = comp; blockTopK = budget / max(1, comp)
            bankNames = ["\(ap)q_proj.weight", "\(ap)k_proj.weight", "\(ap)v_proj.weight", "\(ixp)index_qk_proj.weight"]
            iqNorm = try source.loadTensor(names: ["\(ixp)q_layernorm.weight"], dtype: .f32, transform: .none, into: arena, hal: hal)
            ikNorm = try source.loadTensor(names: ["\(ixp)k_layernorm.weight"], dtype: .f32, transform: .none, into: arena, hal: hal)
        } else {
            ixH = 0; ixKV = 0; ixD = 0; ixComp = 4; blockTopK = 0
            bankNames = ["\(ap)q_proj.weight", "\(ap)k_proj.weight", "\(ap)v_proj.weight"]
            iqNorm = nil; ikNorm = nil
        }
        let bankRows = descriptor.qHeads * 2 * descriptor.headDim
            + 2 * descriptor.kvHeads * descriptor.headDim + (ixH + ixKV) * ixD
        let bank = try source.loadLinearView(
            names: bankNames, n: bankRows, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let oProj = try source.loadLinearView(
            names: ["\(ap)o_proj.weight"], n: h, k: descriptor.qHeads * descriptor.headDim,
            dtype: .bf16, transform: .none, into: arena, hal: hal)
        let qNorm = try source.loadTensor(names: ["\(ap)q_norm.weight"], dtype: .f32, transform: .none, into: arena, hal: hal)
        let kNorm = try source.loadTensor(names: ["\(ap)k_norm.weight"], dtype: .f32, transform: .none, into: arena, hal: hal)
        return FNGPUAttnMixer(
            bank: bank, oProj: oProj, qNorm: qNorm, kNorm: kNorm, iqNorm: iqNorm, ikNorm: ikNorm,
            heads: descriptor.qHeads, kvHeads: descriptor.kvHeads, headDim: descriptor.headDim,
            indexHeads: ixH, indexKVHeads: ixKV, indexHeadDim: ixD,
            rotaryDim: rope.rotaryDim, compress: ixComp, blockTopK: blockTopK,
            bankRows: bankRows, rope: rope)
    }

    private static func loadHyperDenseMLP(
        blk: String, layer: Int,
        source: any QWStreamingCheckpointSource,
        descriptor: QWModelDescriptor,
        arena: QWSubArena,
        hal: QWHal
    ) throws -> FNGPUDenseMLP {
        guard let inter = descriptor.denseIntermediate, inter > 0 else {
            throw QWEngineDriverError.badConfig("HyperStream dense MLP metadata missing on layer \(layer)")
        }
        let h = descriptor.hidden
        let mp = "\(blk)mlp."
        let gateUp = try source.loadLinearView(
            names: ["\(mp)gate_proj.weight", "\(mp)up_proj.weight"],
            n: 2 * inter, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let down = try source.loadLinearView(
            names: ["\(mp)down_proj.weight"], n: h, k: inter,
            dtype: .bf16, transform: .none, into: arena, hal: hal)
        return FNGPUDenseMLP(gateUp: gateUp, down: down, intermediate: inter)
    }

    private static func loadHyperMoE(
        blk: String, layer: Int,
        source: any QWStreamingCheckpointSource,
        descriptor: QWModelDescriptor,
        arena: QWSubArena,
        hal: QWHal
    ) throws -> FNGPUMoE {
        guard let experts = descriptor.numExperts,
              let inter = descriptor.moeIntermediate,
              let shInter = descriptor.sharedExpertIntermediate,
              let topK = descriptor.expertsPerTok else {
            throw QWEngineDriverError.badConfig("HyperStream MoE metadata missing on layer \(layer)")
        }
        let h = descriptor.hidden
        let mp = "\(blk)mlp."
        let gateSh = try source.loadTensor(
            names: ["\(mp)gate.weight", "\(mp)shared_expert_gate.weight"],
            dtype: .bf16, transform: .none, into: arena, hal: hal)
        let shScalar = try source.loadTensor(
            names: ["\(mp)shared_expert_gate.weight"], dtype: .f32, transform: .none, into: arena, hal: hal)
        let (guN, upN, dnN) = resolveExpertTensorNames(blk: blk, experts: experts, source: source)
        let staged = try source.loadMoEExpertBanks(
            layer: layer, gateUpNames: guN, upNames: upN, downNames: dnN,
            experts: experts, intermediate: inter, inDim: h, outDim: h, into: arena, hal: hal)
        let guView = try makeFallbackView(bank: staged.gateUp, n: experts * 2 * inter, k: h, arena: arena)
        let dnView = try makeFallbackView(bank: staged.down, n: experts * h, k: inter, arena: arena)
        let shPfx = source.hasTensor("\(mp)shared_expert.gate_proj.weight") ? "\(mp)shared_expert." : "\(mp)shared_experts."
        let shGU = try source.loadLinearView(
            names: ["\(shPfx)gate_proj.weight", "\(shPfx)up_proj.weight"],
            n: 2 * shInter, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let shDN = try source.loadLinearView(
            names: ["\(shPfx)down_proj.weight"], n: h, k: shInter,
            dtype: .bf16, transform: .none, into: arena, hal: hal)
        return FNGPUMoE(
            gateAndSharedBF16: gateSh, gateUp: guView, down: dnView,
            sharedGateUp: shGU, sharedDown: shDN, sharedGateScalar: shScalar,
            experts: experts, topK: topK, intermediate: inter, sharedIntermediate: shInter,
            fpGateUp: staged.gateUp.isFPContainer ? staged.gateUp : nil,
            fpUp: staged.up,
            fpDown: staged.down.isFPContainer ? staged.down : nil,
            exactFP32Router: source.sourceKind != .qwp)
    }

    private static func loadHyperPLE(
        blk: String, width: Int,
        source: any QWStreamingCheckpointSource,
        descriptor: QWModelDescriptor,
        arena: QWSubArena,
        hal: QWHal,
        history: [QWTensorValue]
    ) throws -> FNGPUPLE {
        guard let eDim = descriptor.pleEmbedDim,
              let kernel = descriptor.pleConvKernel,
              let dilation = descriptor.ngramSize else {
            throw QWEngineDriverError.badConfig("HyperStream PLE metadata missing")
        }
        let h = descriptor.hidden
        let pp = "\(blk)ple."
        let kvBank = try source.loadLinearView(
            names: ["\(pp)key_proj.weight", "\(pp)value_proj.weight"],
            n: width + h, k: eDim, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let subDt: QWDType = kvBank.containerKind == .bf16 ? .bf16 : .f16
        let kBytes = width * kvBank.rowBytes
        let vBytes = h * kvBank.rowBytes
        let kBank = kvBank.subview(blocks: kvBank.blocks.slice(byteOffset: 0, count: kBytes / 2, dtype: subDt), n: width, k: eDim)!
        let vBank = kvBank.subview(blocks: kvBank.blocks.slice(byteOffset: kBytes, count: vBytes / 2, dtype: subDt), n: h, k: eDim)!
        let normK = try source.loadTensor(names: ["\(pp)norm_key.weight"], dtype: .f32, transform: .none, into: arena, hal: hal)
        let normQ = try source.loadTensor(names: ["\(pp)norm_query.weight"], dtype: .f32, transform: .none, into: arena, hal: hal)
        let normC = try source.loadTensor(names: ["\(pp)norm_conv.weight"], dtype: .f32, transform: .none, into: arena, hal: hal)
        let convW = try source.loadTensor(names: ["\(pp)conv1d.weight"], dtype: .f32, transform: .none, into: arena, hal: hal)
        return FNGPUPLE(
            keyValueBank: kvBank, keyBank: kBank, valueBank: vBank,
            normKey: normK, normQuery: normQ, normConv: normC, convW: convW,
            embedDim: eDim, kernel: kernel, dilation: dilation, eps: descriptor.rmsEps, history: history)
    }

    // MARK: - Inkling-2 Layer Materializer

    static func loadInkling2Layer(
        _ layer: Int,
        source: any QWStreamingCheckpointSource,
        descriptor: QWModelDescriptor,
        ink2: QWModelDescriptor.Inkling2Config,
        arena: QWSubArena,
        hal: QWHal
    ) throws -> QWInkling2Weights.LayerWeights {
        let blk = layerPrefix(source: source, layer: layer)
        let h = descriptor.hidden
        let nH = descriptor.qHeads, nKV = descriptor.kvHeads, hd = descriptor.headDim
        let qDim = nH * hd, kvDim = nKV * hd, rDim = nH * ink2.dRel
        let moeI = descriptor.moeIntermediate ?? 1152
        let nExp = descriptor.numExperts ?? 128
        let isSliding = ink2.isSlidingLayer(layer)

        let attnQ = (layer > 0)
            ? sliceFrom(try source.loadTensor(names: ["\(blk)attention_input.query"], dtype: .f32, transform: .none, into: arena, hal: hal))
            : nil
        let mlpQ = sliceFrom(try source.loadTensor(names: ["\(blk)mlp_input.query"], dtype: .f32, transform: .none, into: arena, hal: hal))
        let attnNorm: QWInkling2Weights.AttnNorm
        if isSliding {
            attnNorm = .sliding(inputNorm: sliceFrom(try source.loadTensor(names: ["\(blk)input_layernorm.weight"], dtype: .bf16, transform: .none, into: arena, hal: hal)))
        } else {
            let qN = sliceFrom(try source.loadTensor(names: ["\(blk)q_input_layernorm.weight"], dtype: .bf16, transform: .none, into: arena, hal: hal))
            let kN = sliceFrom(try source.loadTensor(names: ["\(blk)k_input_layernorm.weight"], dtype: .bf16, transform: .none, into: arena, hal: hal))
            let vN = sliceFrom(try source.loadTensor(names: ["\(blk)v_input_layernorm.weight"], dtype: .bf16, transform: .none, into: arena, hal: hal))
            attnNorm = .global(qNorm: qN, kNorm: kN, vNorm: vN)
        }
        let postAttn = sliceFrom(try source.loadTensor(names: ["\(blk)post_attention_layernorm.weight"], dtype: .bf16, transform: .none, into: arena, hal: hal))
        let attnSConv = sliceFrom(try source.loadTensor(names: ["\(blk)attn_sconv.conv.weight"], dtype: .bf16, transform: .none, into: arena, hal: hal))
        let mlpSConv = sliceFrom(try source.loadTensor(names: ["\(blk)mlp_sconv.conv.weight"], dtype: .bf16, transform: .none, into: arena, hal: hal))

        let sa = "\(blk)self_attn."
        let layout = AttnProjSlabLayout(qDim: qDim, rDim: rDim, sinkDim: nH, kvDim: kvDim, isSliding: isSliding)
        let qV = try source.loadLinearView(names: ["\(sa)q_proj.weight"], n: qDim, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let gV = try source.loadLinearView(names: ["\(sa)gate_proj.weight"], n: qDim, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let rV = try source.loadLinearView(names: ["\(sa)r_proj.weight"], n: rDim, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let sV = try source.loadLinearView(names: ["\(sa)sink_proj.weight"], n: nH, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let kV = try source.loadLinearView(names: ["\(sa)k_proj.weight"], n: kvDim, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let vV = try source.loadLinearView(names: ["\(sa)v_proj.weight"], n: kvDim, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let oV = try source.loadLinearView(names: ["\(sa)o_proj.weight"], n: h, k: qDim, dtype: .bf16, transform: .none, into: arena, hal: hal)
        let qScale = sliceFrom(try source.loadTensor(names: ["\(sa)q_scale"], dtype: .bf16, transform: .none, into: arena, hal: hal))
        let relScale = sliceFrom(try source.loadTensor(names: ["\(sa)rel_scale"], dtype: .bf16, transform: .none, into: arena, hal: hal))
        let relProjTV = try source.loadTensor(names: ["\(sa)rel_proj"], dtype: .bf16, transform: .none, into: arena, hal: hal)
        let relProj = sliceFrom(relProjTV)

        let kvSConv: QWInkling2Weights.KVSConv
        if isSliding {
            let kS = sliceFrom(try source.loadTensor(names: ["\(sa)k_sconv.conv.weight"], dtype: .bf16, transform: .none, into: arena, hal: hal))
            let vS = sliceFrom(try source.loadTensor(names: ["\(sa)v_sconv.conv.weight"], dtype: .bf16, transform: .none, into: arena, hal: hal))
            kvSConv = .staticConv(k: kS, v: vS)
        } else {
            let kSt = sliceFrom(try source.loadTensor(names: ["\(sa)k_sconv.static_weight"], dtype: .bf16, transform: .none, into: arena, hal: hal))
            let vSt = sliceFrom(try source.loadTensor(names: ["\(sa)v_sconv.static_weight"], dtype: .bf16, transform: .none, into: arena, hal: hal))
            let kP = try source.loadLinearView(names: ["\(sa)k_sconv.weight_proj.weight"], n: nKV * 4, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
            let vP = try source.loadLinearView(names: ["\(sa)v_sconv.weight_proj.weight"], n: nKV * 4, k: h, dtype: .bf16, transform: .none, into: arena, hal: hal)
            kvSConv = .dynamicConv(kStatic: kSt, kProjW: linearFrom(kP), vStatic: vSt, vProjW: linearFrom(vP))
        }

        let ctrl: QWInkling2Weights.LayerControllers?
        if layer >= ink2.loopCoreStart && layer < ink2.loopCoreEnd {
            func loadCtrl(_ name: String) throws -> QWInkling2Weights.ControllerW {
                let cp = "\(blk)controllers.\(name)."
                let dn = try source.loadLinearView(names: ["\(cp)down_weight"], n: ink2.loopGateRank, k: 2 * h, dtype: .bf16, transform: .none, into: arena, hal: hal)
                let fg = try source.loadLinearView(names: ["\(cp)forget_weight", "\(cp)gain_weight"], n: 2 * h, k: ink2.loopGateRank, dtype: .bf16, transform: .none, into: arena, hal: hal)
                let downS: Ink2Slice? = dn.containerKind == .bf16 ? sliceFrom(dn.blocks) : nil
                let fS: Ink2Slice?
                let gS: Ink2Slice?
                if fg.containerKind == .bf16 {
                    let half = h * ink2.loopGateRank * 2
                    fS = Ink2Slice(buffer: fg.blocks.region.buffer, offset: fg.blocks.region.base + fg.blocks.offset, length: half)
                    gS = Ink2Slice(buffer: fg.blocks.region.buffer, offset: fg.blocks.region.base + fg.blocks.offset + half, length: half)
                } else {
                    fS = nil; gS = nil
                }
                return QWInkling2Weights.ControllerW(down: downS, forget: fS, gain: gS, downW: linearFrom(dn), forgetGainW: linearFrom(fg))
            }
            ctrl = QWInkling2Weights.LayerControllers(
                attn: try loadCtrl("attn"), k: try loadCtrl("k"), v: try loadCtrl("v"), mlp: try loadCtrl("mlp"))
        } else {
            ctrl = nil
        }

        let rGateTV = try source.loadTensor(names: ["\(blk)mlp.gate_weight"], dtype: .bf16, transform: .none, into: arena, hal: hal)
        let rGate = sliceFrom(rGateTV)
        let rBias = sliceFrom(try source.loadTensor(names: ["\(blk)mlp.e_score_correction_bias"], dtype: .f32, transform: .none, into: arena, hal: hal))
        let (guN, upN, dnN) = resolveExpertTensorNames(blk: blk, experts: nExp, source: source)
        let staged = try source.loadMoEExpertBanks(
            layer: layer, gateUpNames: guN, upNames: upN, downNames: dnN,
            experts: nExp, intermediate: moeI, inDim: h, outDim: h, into: arena, hal: hal)
        let experts = try inkling2ExpertsFrom(staged: staged)
        return QWInkling2Weights.LayerWeights(
            layerIdx: layer, isSliding: isSliding,
            attnInputQuery: attnQ, mlpInputQuery: mlpQ,
            attnNorm: attnNorm, postAttnNorm: postAttn,
            attnSConv: attnSConv, mlpSConv: mlpSConv,
            projLayout: layout,
            qProjW: linearFrom(qV), kProjW: linearFrom(kV), vProjW: linearFrom(vV), oProjW: linearFrom(oV),
            gateProjW: linearFrom(gV), rProjW: linearFrom(rV), sinkProjW: linearFrom(sV),
            qgrsBank: nil, qgrskvBank: nil, qgrsView: nil, qgrskvView: nil,
            qScale: qScale, relScale: relScale, relProj: relProj, relProjTV: relProjTV,
            kvSConv: kvSConv, controllers: ctrl,
            routerGate: rGate, routerGateBank: rGate.bf16Bank(n: nExp, k: h),
            routerBias: rBias, experts: experts)
    }

    private static func inkling2ExpertsFrom(staged: QWStagedMoEBanks) throws -> QWInkling2Weights.ExpertsW {
        switch (staged.gateUp, staged.down) {
        case (.nvfp4(let gu), .nvfp4(let dn)): return .nvfp4(gateUp: gu, down: dn)
        case (.mxfp8(let gu), .mxfp8(let dn)): return .mxfp8(gateUp: gu, down: dn)
        case (.mxfp4(let gu), .mxfp4(let dn)): return .mxfp4(gateUp: gu, down: dn)
        case (.bf16(let gu), .bf16(let dn)): return .bf16(gateUp: gu, down: dn)
        case (.weightView(let gu), .weightView(let dn)): return .qwp(gateUp: gu, down: dn)
        default:
            throw QWStreamingSourceError.invalidLayout(name: "ink2.experts", reason: "mismatched gateUp/down bank formats")
        }
    }

    // MARK: - Epilogue Materializers (mHC Exit Head, MultiMax, LM Head)

    static func loadMHCExitHead(
        source: any QWStreamingCheckpointSource,
        geometry: QWModelGeometry,
        arena: QWSubArena,
        hal: QWHal
    ) throws -> QWEngineDriver.MHCExitHeadWeights? {
        guard let mhc = geometry.mhcConfig, mhc.hasExitHead else { return nil }
        let mdl = modelPrefix(source: source)
        let pfx = source.hasTensor("\(mdl)hc_head.hc_head_fn") ? "\(mdl)hc_head" : "\(mdl)mhc_contract"
        if source.hasTensor("\(pfx).weight") {
            let w = try source.loadTensor(names: ["\(pfx).weight"], dtype: .f32, transform: .none, into: arena, hal: hal)
            let b = try source.loadTensor(names: ["\(pfx).bias"], dtype: .f32, transform: .none, into: arena, hal: hal)
            return QWEngineDriver.MHCExitHeadWeights(headW: w, headB: b)
        }
        let fnN = source.hasTensor("\(pfx).hc_head_fn") ? "\(pfx).hc_head_fn" : "\(pfx)hc_head_fn"
        let scN = source.hasTensor("\(pfx).hc_head_scale") ? "\(pfx).hc_head_scale" : "\(pfx)hc_head_scale"
        let bsN = source.hasTensor("\(pfx).hc_head_base") ? "\(pfx).hc_head_base" : "\(pfx)hc_head_base"
        let rawFn = try source.loadTensor(names: [fnN], dtype: .f32, transform: .none, into: arena, hal: hal)
        let rawSc = try source.loadTensor(names: [scN], dtype: .f32, transform: .none, into: arena, hal: hal)
        let rawBs = try source.loadTensor(names: [bsN], dtype: .f32, transform: .none, into: arena, hal: hal)
        let streams = mhc.streams, width = streams * geometry.hidden
        let wOut = try arena.allocate(QWTensorShape([streams * width], .f32))
        let fnP = rawFn.region.pointer.advanced(by: rawFn.offset).assumingMemoryBound(to: Float.self)
        let scP = rawSc.region.pointer.advanced(by: rawSc.offset).assumingMemoryBound(to: Float.self)
        let outP = wOut.region.pointer.advanced(by: wOut.offset).assumingMemoryBound(to: Float.self)
        let scCount = rawSc.shape.elementCount
        withExtendedLifetime((rawFn.region.buffer, rawSc.region.buffer, wOut.region.buffer)) {
            for s in 0..<streams {
                let sc = scCount >= streams ? scP[s] : scP[0]
                for col in 0..<width { outP[s * width + col] = fnP[col * streams + s] * sc }
            }
        }
        return QWEngineDriver.MHCExitHeadWeights(headW: wOut, headB: rawBs)
    }

    static func loadMultiMax(
        source: any QWStreamingCheckpointSource,
        geometry: QWModelGeometry,
        arena: QWSubArena,
        hal: QWHal
    ) throws -> QWTensorValue? {
        guard geometry.multimaxHead else { return nil }
        if source.hasTensor("lm_head.multimax") {
            return try source.loadTensor(names: ["lm_head.multimax"], dtype: .f32, transform: .none, into: arena, hal: hal)
        }
        let mdl = modelPrefix(source: source)
        let names = ["\(mdl)lm_head.multimax_ranges", "\(mdl)lm_head.multimax_ts"]
        return try source.loadTensor(names: names, dtype: .f32, transform: .none, into: arena, hal: hal)
    }

    static func loadInterLoopFinalNormOrFallback(
        source: any QWStreamingCheckpointSource,
        geometry: QWModelGeometry,
        arena: QWSubArena,
        hal: QWHal,
        fallback: QWTensorValue
    ) throws -> QWTensorValue {
        guard geometry.loopSettings?.applyFinalNormBetweenLoops == true else { return fallback }
        let mdl = modelPrefix(source: source)
        return try source.loadTensor(
            names: ["\(mdl)norm.weight", "\(mdl)embedding_norm.weight", "norm.weight"],
            dtype: .f16, transform: normShift(geometry: geometry), into: arena, hal: hal)
    }
}

extension QWHyperStreamStreamingHost {
    func encodeResetRowState(_ cb: any MTLCommandBuffer, layer: FNGPULayerWeights) {
        if case .gdn(let g) = layer.mixer { g.resetParities() }
        layer.ple?.parity = 0
        guard let blit = cb.makeBlitCommandEncoder() else { return }
        if let r = gdnStateRing {
            let b = r.region.base + r.offset
            blit.fill(buffer: r.region.buffer, range: b..<(b + r.bytes), value: 0)
        }
        if let c = gdnConvRing {
            let b = c.region.base + c.offset
            blit.fill(buffer: c.region.buffer, range: b..<(b + c.bytes), value: 0)
        }
        if let p = pleHistoryRing {
            let b = p.region.base + p.offset
            blit.fill(buffer: p.region.buffer, range: b..<(b + p.bytes), value: 0)
        }
        blit.endEncoding()
    }

    func prewarmPLEIfNeeded(layerIndex: Int, config: QWLayerStreamTapConfig) throws {
        guard let emb = pleEmbeddings[layerIndex],
              let hfRows = emb.rows as? QWHFPLENgramRows else { return }
        let hc = (emb.ngram - 1) * emb.headsPerNgram
        guard hc > 0 else { return }
        var rowIDs: [Int] = []
        rowIDs.reserveCapacity(config.totalTokens * hc)
        var scratchIDs = [UInt32](repeating: 0, count: hc)
        for rowIdx in 0..<config.rowCount {
            let start = config.rowOffsets[rowIdx]
            let len = config.rowLengths[rowIdx]
            let rowToks64 = (0..<len).map { Int64(config.activeInputIds[start + $0]) }
            scratchIDs.withUnsafeMutableBufferPointer { buf in
                guard let base = buf.baseAddress else { return }
                for t in 0..<len {
                    emb.writeTokenRowIds(into: base, tokens: rowToks64, startPos: t, t: 0)
                    for hIdx in 0..<hc { rowIDs.append(Int(base[hIdx])) }
                }
            }
        }
        _ = try hfRows.prewarm(rowIDs: rowIDs)
    }

    func stagePLEIfNeeded(layerIndex: Int, rowTokens: [Int64], pos: Int, rows: Int) {
        guard let emb = pleEmbeddings[layerIndex], rows > 0 else { return }
        let dst = arena.cpuPointer(of: scratch.pleEmbed).assumingMemoryBound(to: Float.self)
        let addr = Int(bitPattern: dst)
        withExtendedLifetime(scratch.pleEmbed.region.buffer) {
            QWPLEOperator.stageTargets([(emb, addr)], history: rowTokens, startPos: pos, count: rows)
        }
    }
}
