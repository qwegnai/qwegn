// QWWideResidualWeights+QWP.swift — QWP1 pack loader for WideResidual trunk, MoE MXFP4 banks, and MTP.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHead
import QWLoad
import QWQuant
import QWVision

extension QWWideResidualWeights {
    private struct LoaderCtx {
        let pack: QWQuant.Pack
        let zeroCopy: [String: PlaneIO.ZeroCopySlice]
        let fallbackBump: QWSubAllocator?
    }

    private static func prepareLoaderContext(
        qwp pack: QWQuant.Pack,
        device: any MTLDevice,
        loadMTP: Bool
    ) throws -> (ctx: LoaderCtx, buffers: [any MTLBuffer]) {
        var needed: [(name: String, offset: Int, byteCount: Int)] = []
        needed.reserveCapacity(pack.tensorNames.count)
        for name in pack.tensorNames {
            if name.hasPrefix("vision_encoder.") || name.hasPrefix("pre_mm_projector")
                || name.hasPrefix("patch_merger.") || name.hasPrefix("vision_language_adapter.") {
                continue
            }
            if !loadMTP && name.hasPrefix("mtp.") { continue }
            let entry = try pack.entry(name)
            if let layout = PlaneLayout.resolve(entry),
               let off = layout.offset(entry),
               let bytes = layout.byteCount(entry) {
                needed.append((name: name, offset: off, byteCount: bytes))
            }
        }
        let zcPlan = PlaneIO.mapCoalescedZeroCopyPlan(pack: pack, device: device, tensors: needed)
        var fallbackPlan = 0
        for item in needed where zcPlan.slices[item.name] == nil {
            fallbackPlan += ((item.byteCount + 255) / 256) * 256
        }
        var buffers = zcPlan.buffers
        let fallbackBump: QWSubAllocator?
        if fallbackPlan > 0 {
            let alignedCap = max(4096, ((fallbackPlan + 4095) / 4096) * 4096)
            guard let slabBuf = device.makeBuffer(length: alignedCap, options: .storageModeShared) else {
                throw QWWideResidualError.allocationFailed("weights buffer \(alignedCap) bytes")
            }
            buffers.append(slabBuf)
            fallbackBump = QWSubAllocator(region: QWMRegion(buffer: slabBuf, base: 0, length: alignedCap))
        } else {
            fallbackBump = nil
        }
        return (LoaderCtx(pack: pack, zeroCopy: zcPlan.slices, fallbackBump: fallbackBump), buffers)
    }

    convenience init(
        qwp pack: QWQuant.Pack,
        device: any MTLDevice,
        descriptor: QWModelDescriptor,
        wideResidual wr: QWModelDescriptor.WideResidualConfig,
        gdpCfg: QWModelDescriptor.GDPConfig?,
        smqaCfg: QWModelDescriptor.SparseMQAConfig?,
        loadMTP: Bool
    ) throws {
        let (ctx, residentBufs) = try Self.prepareLoaderContext(qwp: pack, device: device, loadMTP: loadMTP)
        let h = descriptor.hidden
        let streams = wr.numStreams

        let embedTokens = try Self.loadRawSlice("model.embed_tokens.weight", minBytes: descriptor.vocab * h * 2, from: ctx)
        let readoutLogit = try Self.loadRawSlice("wide_residual.readout_logit", minBytes: streams * 4, from: ctx)
        let finalNormW = try Self.loadRawSlice("model.norm.weight", minBytes: h * 2, from: ctx)
        let (headTV, headBank, headStorage, headBasis) = try Self.loadHead(ctx: ctx, vocab: descriptor.vocab, hidden: h)

        var loadedBlocks: [BlockW] = []
        loadedBlocks.reserveCapacity(descriptor.numLayers)
        for i in 0..<descriptor.numLayers {
            let pfx = "model.layers.\(i)"
            let attnConn = try Self.loadConn("\(pfx).attn_conn", streams: streams, ctx: ctx)
            let inputNorm = try Self.loadRawSlice("\(pfx).input_layernorm.weight", minBytes: h * 2, from: ctx)
            let isLinear = descriptor.isLinearAttention(i)
            let attnW: AttnW
            if isLinear {
                guard let g = gdpCfg else { throw QWWideResidualError.missingConfig("GDPConfig") }
                attnW = .gdp(try Self.loadGDP("\(pfx).gdp", hidden: h, cfg: g, ctx: ctx))
            } else {
                guard let s = smqaCfg else { throw QWWideResidualError.missingConfig("SparseMQAConfig") }
                attnW = .sparseMQA(try Self.loadSparseMQA("\(pfx).self_attn", hidden: h, d: descriptor, cfg: s, ctx: ctx))
            }
            let ffnKind = wr.ffnKind(forLayer: i)
            let ffnConn: WideConnW? = (ffnKind == "none") ? nil : try Self.loadConn("\(pfx).ffn_conn", streams: streams, ctx: ctx)
            let postNorm: WRSlice? = (ffnKind == "none") ? nil : try Self.loadRawSlice("\(pfx).post_attention_layernorm.weight", minBytes: h * 2, from: ctx)
            let ffnW: FFNW
            switch ffnKind {
            case "none":
                ffnW = .none
            case "dense":
                let denseI = descriptor.denseIntermediate ?? h * 4
                let w1 = try Self.loadLinear("\(pfx).mlp.w1.weight", n: denseI, k: h, from: ctx)
                let w2 = try Self.loadLinear("\(pfx).mlp.w2.weight", n: h, k: denseI, from: ctx)
                ffnW = .dense(DenseFFNW(w1: w1, w2: w2))
            case "moe":
                ffnW = .moe(try Self.loadMoE("\(pfx).moe", streams: streams, hidden: h, d: descriptor, hasShortcutLogit: wr.shortcutMoE, ctx: ctx))
            default:
                throw QWWideResidualError.badState("unknown ffnKind \(ffnKind)")
            }
            loadedBlocks.append(BlockW(layerIdx: i, attnConn: attnConn, inputNormW: inputNorm, attn: attnW, ffnConn: ffnConn, postAttnNormW: postNorm, ffn: ffnW))
        }

        let mtpW: MTPW?
        if loadMTP, (try? pack.entry("mtp.norm_e.weight")) != nil, let s = smqaCfg {
            mtpW = try Self.loadMTP(streams: streams, hidden: h, d: descriptor, smqaCfg: s, ctx: ctx)
        } else {
            mtpW = nil
        }

        if ctx.zeroCopy.isEmpty { pack.adviseDontNeed() }
        let hasVis = descriptor.capabilities.contains(.vision)
            && QWVisionOnDemandBackend.hasVisionWeights(modelPath: pack.url.path)
        self.init(
            embedTokens: embedTokens,
            readoutLogit: readoutLogit,
            finalNormW: finalNormW,
            lmHeadTV: headTV,
            lmHeadBank: headBank,
            lmHeadStorage: headStorage,
            blocks: loadedBlocks,
            mtp: mtpW,
            residentBuffers: residentBufs,
            hasVisionWeights: hasVis,
            weightBasis: headBasis
        )
    }

    private static func copyQWP(_ name: String, from ctx: LoaderCtx) throws -> (WRSlice, QWQTensorEntry) {
        let entry = try ctx.pack.entry(name)
        if let mapped = ctx.zeroCopy[name] {
            return (WRSlice(buffer: mapped.buffer, offset: mapped.offset, length: mapped.length), entry)
        }
        guard let layout = PlaneLayout.resolve(entry), let off = layout.offset(entry), let bytes = layout.byteCount(entry) else {
            throw QWWideResidualError.badState("invalid QWP1 layout for \(name)")
        }
        guard let bump = ctx.fallbackBump else {
            throw QWWideResidualError.allocationFailed("\(name) (\(bytes) B)")
        }
        let offAlloc: Int
        do { offAlloc = try bump.allocate(bytes: bytes) }
        catch { throw QWWideResidualError.allocationFailed("\(name) (\(bytes) B)") }
        let buf = bump.region.buffer
        if bytes > 0 {
            let dst = buf.contents().advanced(by: offAlloc)
            try withExtendedLifetime(buf) {
                try ctx.pack.withRawPointer(at: off, byteCount: bytes) { ptr in
                    dst.copyMemory(from: ptr, byteCount: bytes)
                }
            }
        }
        return (WRSlice(buffer: buf, offset: offAlloc, length: bytes), entry)
    }

    private static func loadRawSlice(_ name: String, minBytes: Int, from ctx: LoaderCtx) throws -> WRSlice {
        let (slice, _) = try copyQWP(name, from: ctx)
        guard slice.length >= minBytes else {
            throw QWWideResidualError.badState("tensor \(name) too small: \(slice.length) < \(minBytes)")
        }
        return slice
    }

    private static func loadLinear(_ name: String, n: Int, k: Int, from ctx: LoaderCtx) throws -> QWLinearWeight {
        let (slice, entry) = try copyQWP(name, from: ctx)
        if entry.rawOff != nil {
            let need = n * k * 2
            guard entry.kind != "f32", slice.length >= need else {
                throw QWWideResidualError.badState("expected BF16 weights [\(n),\(k)] for \(name)")
            }
            return .bf16(slice.bf16Bank(n: n, k: k))
        }
        guard let kind = QWCheckpointTensorLoader.containerKind(from: entry), (slice.length % 2) == 0 else {
            throw QWWideResidualError.badState("unsupported QWP1 container for \(name)")
        }
        guard !kind.isIncumbentContainer else {
            throw QWWideResidualError.badState("WideResidual does not support legacy incumbent HQ4_G32_M5 container for \(name); pack with hq4_g32 or hq4a8_g64")
        }
        let tv = slice.tv(count: slice.length / 2, dtype: .f16)
        guard let view = QWWeightView(blocks: tv, n: n, k: k, containerKind: kind) else {
            throw QWWideResidualError.badState("invalid QWWeightView (\(n)x\(k)) for \(name)")
        }
        return .quant(view)
    }

    private static func loadHead(ctx: LoaderCtx, vocab: Int, hidden: Int)
        throws -> (QWTensorValue?, QWGemmFP.BF16Bank?, QWHeadStorage, QWWeightBasis) {
        let (slice, entry) = try copyQWP("lm_head.weight", from: ctx)
        if entry.rawOff != nil {
            let bank = slice.bf16Bank(n: vocab, k: hidden)
            return (slice.tv(count: vocab * hidden, dtype: .bf16), bank, .bf16(slice.tv(count: vocab * hidden, dtype: .bf16)), .standard)
        }
        guard let kind = QWCheckpointTensorLoader.containerKind(from: entry), (slice.length % 2) == 0 else {
            throw QWWideResidualError.badState("unsupported lm_head container")
        }
        guard !kind.isIncumbentContainer else {
            throw QWWideResidualError.badState("WideResidual does not support legacy incumbent HQ4_G32_M5 container for lm_head.weight; pack with hq4_g32 or hq4a8_g64")
        }
        let tv = slice.tv(count: slice.length / 2, dtype: .f16)
        guard let hw = QWHeadWeight(blocks: tv, n: vocab, k: hidden, containerKind: kind) else {
            throw QWWideResidualError.badState("invalid lm_head QWHeadWeight")
        }
        return (tv, nil, .q4g(hw), hw.isRotated ? .rotated : .standard)
    }

    private static func loadConn(_ pfx: String, streams: Int, ctx: LoaderCtx) throws -> WideConnW {
        let need = streams * 4
        return WideConnW(
            readLogit: try loadRawSlice("\(pfx).read_logit", minBytes: need, from: ctx),
            writeLogit: try loadRawSlice("\(pfx).write_logit", minBytes: need, from: ctx),
            retLogit: try loadRawSlice("\(pfx).retention_logit", minBytes: need, from: ctx)
        )
    }

    private static func loadGDP(_ pfx: String, hidden: Int, cfg: QWModelDescriptor.GDPConfig, ctx: LoaderCtx) throws -> GDPW {
        let qkvGateRows = cfg.qkvChannels + cfg.zChannels
        let dbRows = cfg.nVHeads + cfg.nVHeads * cfg.numHouseholder
        return GDPW(
            wqkvGate: try loadLinear("\(pfx).wqkv_gate.weight", n: qkvGateRows, k: hidden, from: ctx),
            convW: try loadRawSlice("\(pfx).conv1d.weight", minBytes: cfg.qkvChannels * cfg.convKernelSize * 2, from: ctx),
            wDecayBeta: try loadRawSlice("\(pfx).w_decay_beta.weight", minBytes: dbRows * hidden * 2, from: ctx).bf16Bank(n: dbRows, k: hidden),
            aLog: try loadRawSlice("\(pfx).A_log", minBytes: cfg.nVHeads * 4, from: ctx),
            dtBias: try loadRawSlice("\(pfx).dt_bias", minBytes: cfg.nVHeads * 4, from: ctx),
            oNormW: try loadRawSlice("\(pfx).o_norm.weight", minBytes: cfg.zChannels * 2, from: ctx),
            oProj: try loadLinear("\(pfx).o_proj.weight", n: hidden, k: cfg.zChannels, from: ctx)
        )
    }

    private static func loadSparseMQA(
        _ pfx: String, hidden: Int, d: QWModelDescriptor, cfg: QWModelDescriptor.SparseMQAConfig,
        ctx: LoaderCtx
    ) throws -> SparseMQAW {
        let qDim = d.qHeads * d.headDim
        let kvDim = d.kvHeads * d.headDim
        let idxQDim = cfg.indexNHeads * cfg.indexHeadDim
        return SparseMQAW(
            qkvProj: try loadLinear("\(pfx).qkv_proj.weight", n: qDim + 2 * kvDim, k: hidden, from: ctx),
            oProj: try loadLinear("\(pfx).o_proj.weight", n: hidden, k: qDim, from: ctx),
            qIdxNormW: try loadRawSlice("\(pfx).indexer.q_input_norm.weight", minBytes: hidden * 2, from: ctx),
            qIdxNormB: try loadRawSlice("\(pfx).indexer.q_input_norm.bias", minBytes: hidden * 2, from: ctx),
            idxWqB: try loadLinear("\(pfx).indexer.wq_b.weight", n: idxQDim, k: hidden, from: ctx),
            idxWk: try loadRawSlice("\(pfx).indexer.wk.weight", minBytes: cfg.indexHeadDim * hidden * 2, from: ctx).bf16Bank(n: cfg.indexHeadDim, k: hidden),
            idxWeightsProj: try loadRawSlice("\(pfx).indexer.weights_proj.weight", minBytes: cfg.indexNHeads * hidden * 2, from: ctx).bf16Bank(n: cfg.indexNHeads, k: hidden),
            idxKNormW: try loadRawSlice("\(pfx).indexer.k_norm.weight", minBytes: cfg.indexHeadDim * 2, from: ctx),
            idxKNormB: try loadRawSlice("\(pfx).indexer.k_norm.bias", minBytes: cfg.indexHeadDim * 2, from: ctx)
        )
    }

    private static func loadMoE(
        _ pfx: String, streams: Int, hidden: Int, d: QWModelDescriptor, hasShortcutLogit: Bool,
        ctx: LoaderCtx
    ) throws -> MoEFFNW {
        let e = d.numExperts ?? 0
        let moeI = d.moeIntermediate ?? 0
        let latent = d.moeLatentSize ?? hidden
        let sharedI = d.sharedExpertIntermediate ?? moeI
        let scLogit = hasShortcutLogit ? try loadRawSlice("\(pfx).shortcut_read_logit", minBytes: streams * 4, from: ctx) : nil
        let w1W = try loadRawSlice("\(pfx).experts.w1.weight", minBytes: e * moeI * (latent / 32) * 16, from: ctx)
        let w1S = try loadRawSlice("\(pfx).experts.w1.weight_scale", minBytes: e * moeI * (latent / 32), from: ctx)
        let w2W = try loadRawSlice("\(pfx).experts.w2.weight", minBytes: e * latent * (moeI / 32) * 16, from: ctx)
        let w2S = try loadRawSlice("\(pfx).experts.w2.weight_scale", minBytes: e * latent * (moeI / 32), from: ctx)
        return MoEFFNW(
            shortcutReadLogit: scLogit,
            shortcutPreNormW: try loadRawSlice("\(pfx).shortcut_pre_norm.weight", minBytes: hidden * 2, from: ctx),
            gate: try loadRawSlice("\(pfx).gate.weight", minBytes: e * hidden * 2, from: ctx).bf16Bank(n: e, k: hidden),
            routerBiases: try loadRawSlice("\(pfx).router_biases", minBytes: e * 4, from: ctx),
            routedDownProj: try loadLinear("\(pfx).routed_down_proj.weight", n: latent, k: hidden, from: ctx),
            routedNormW: try loadRawSlice("\(pfx).routed_norm.weight", minBytes: latent * 2, from: ctx),
            routedUpProj: try loadLinear("\(pfx).routed_up_proj.weight", n: hidden, k: latent, from: ctx),
            expertsW1: QWGemmFP.MXFP4Bank(weights: w1W.fpSlice(), scales: w1S.fpSlice(), experts: e, rowsPerExpert: moeI, k: latent),
            expertsW2: QWGemmFP.MXFP4Bank(weights: w2W.fpSlice(), scales: w2S.fpSlice(), experts: e, rowsPerExpert: latent, k: moeI),
            sharedW1: try loadLinear("\(pfx).shared.w1.weight", n: sharedI, k: hidden, from: ctx),
            sharedW2: try loadLinear("\(pfx).shared.w2.weight", n: hidden, k: sharedI, from: ctx)
        )
    }

    private static func loadMTP(
        streams: Int, hidden: Int, d: QWModelDescriptor, smqaCfg: QWModelDescriptor.SparseMQAConfig,
        ctx: LoaderCtx
    ) throws -> MTPW {
        MTPW(
            normE: try loadRawSlice("mtp.norm_e.weight", minBytes: hidden * 2, from: ctx),
            normH: try loadRawSlice("mtp.norm_h.weight", minBytes: hidden * 2, from: ctx),
            norm: try loadRawSlice("mtp.norm.weight", minBytes: hidden * 2, from: ctx),
            linear: try loadLinear("mtp.linear.weight", n: hidden, k: 2 * hidden, from: ctx),
            inputNormW: try loadRawSlice("mtp.0.input_layernorm.weight", minBytes: hidden * 2, from: ctx),
            postAttnNormW: try loadRawSlice("mtp.0.post_attention_layernorm.weight", minBytes: hidden * 2, from: ctx),
            attn: try loadSparseMQA("mtp.0.self_attn", hidden: hidden, d: d, cfg: smqaCfg, ctx: ctx),
            moe: try loadMoE("mtp.0.moe", streams: streams, hidden: hidden, d: d, hasShortcutLogit: false, ctx: ctx)
        )
    }
}
