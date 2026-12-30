import QWAlloc
import QWCore
import QWLoad
import QWQuant

/// Mirrors loader allocation order, not pack storage: concatenations share
/// subviews, embeddings stay mapped, and RoPE occupies the weight region.
struct QWWeightAllocationPlan {
    let shapes: [QWTensorShape]
    let bytes: Int
    let moeRouterIsBF16: Bool
    let doubleBufferColdStaging: Bool

    init(geometry: QWModelGeometry, ropeRows: Int, mtpDrafts: Int = 0, headQ4g: Bool = false,
         maxMTPDrafts: Int = 15, format: QWWeightFormat = .hq4G32,
         headFormat: QWWeightFormat? = nil, moeRouterIsBF16: Bool = false,
         doubleBufferColdStaging: Bool = QWEngineDriver.coldPrefetchDoubleBuffer,
         pack: QWQuant.Pack? = nil) throws {
        self.moeRouterIsBF16 = moeRouterIsBF16
        let moeLayerCount = (0..<geometry.numLayers).reduce(0) { $0 + (geometry.isMoELayer($1) ? 1 : 0) }
        let useDoubleColdBanks = doubleBufferColdStaging && moeLayerCount >= 2
        self.doubleBufferColdStaging = useDoubleColdBanks
        guard ropeRows > 0, ropeRows <= Int.max / 256 - 1 else {
            throw QWEngineDriverError.state("invalid RoPE row count: \(ropeRows)")
        }
        guard mtpDrafts >= 0 && mtpDrafts <= maxMTPDrafts else {
            throw QWEngineDriverError.state("invalid MTP drafts: \(mtpDrafts) (supported: 0...\(maxMTPDrafts))")
        }
        var requests: [QWTensorShape] = []
        func tensor(_ elements: Int, _ dtype: QWDType) {
            requests.append(QWTensorShape([elements], dtype))
        }
        // The bank's size is the CONTAINER's size: the incumbent's twenty
        // bytes per group of thirty-two, or the family's own native bytes.
        func resolvedRowBytes(_ probes: [String], k: Int, fallback: Int) -> Int {
            guard let pack, !probes.isEmpty else { return fallback }
            for probe in probes {
                let resolved = QWCheckpointTensorLoader.resolveName(
                    probe,
                    defaultPrefix: QWEngineDriver.P,
                    tieWordEmbeddings: geometry.descriptor.tieWordEmbeddings,
                    rawExists: { (try? pack.entry($0)) != nil }
                )
                guard let entry = try? pack.entry(resolved),
                      PlaneLayout.resolve(entry) == .hq4,
                      entry.hqGroup > 0, k % entry.hqGroup == 0 else {
                    continue
                }
                if let per = entry.eHq4, entry.shape.count == 3, entry.shape[1] > 0 {
                    return per / entry.shape[1]
                }
                if entry.isSWAR {
                    return QWSWARBlock.rowBytes(bits: entry.hqBits, k: k)
                }
                return (k / entry.hqGroup) * entry.hqBlockBytes
            }
            return fallback
        }
        func packEntry(_ probe: String) -> QWQTensorEntry? {
            guard let pack else { return nil }
            let resolved = QWCheckpointTensorLoader.resolveName(
                probe, defaultPrefix: QWEngineDriver.P,
                tieWordEmbeddings: geometry.descriptor.tieWordEmbeddings,
                rawExists: { (try? pack.entry($0)) != nil }
            )
            return try? pack.entry(resolved)
        }
        func hasPackTensor(_ probe: String) -> Bool {
            packEntry(probe) != nil
        }
        func q4(_ n: Int, _ k: Int, probes: [String] = []) {
            tensor(n * (resolvedRowBytes(probes, k: k, fallback: format.rowBytes(k: k)) / 2), .f16)
        }
        func q4DenseMLP(_ n: Int, _ k: Int, probes: [String] = []) {
            tensor(n * (resolvedRowBytes(probes, k: k, fallback: format.denseMLPRowBytes(k: k)) / 2), .f16)
        }
        func q4DenseMLPDown(_ n: Int, _ k: Int, probes: [String] = []) {
            tensor(n * (resolvedRowBytes(probes, k: k, fallback: format.denseMLPDownRowBytes(k: k)) / 2), .f16)
        }
        func q4Expert(_ n: Int, _ k: Int, probes: [String] = []) {
            tensor(n * (resolvedRowBytes(probes, k: k, fallback: format.expertRowBytes(k: k)) / 2), .f16)
        }
        func q4ExpertDown(_ n: Int, _ k: Int, probes: [String] = []) {
            tensor(n * (resolvedRowBytes(probes, k: k, fallback: format.expertDownRowBytes(k: k)) / 2), .f16)
        }
        func appendGatedNorm(_ dim: Int, _ gn: QWModelDescriptor.GatedNormConfig) {
            tensor(dim, .bf16)
            tensor(gn.rank * dim, .bf16)
            tensor(dim * gn.rank, .bf16)
        }
        let gn = geometry.gatedNormConfig
        let h = geometry.hidden, i = geometry.intermediate
        let kv = geometry.kvHeads * geometry.headDim
        if headQ4g {
            let hf = headFormat ?? format
            tensor(geometry.vocab * (hf.rowBytes(k: h) / 2), .f16)
        } else {
            tensor(geometry.vocab * h, .f16)
        }
        var allocatedSharedCold = false
        func appendMoEWeights(blk: String) {
            let resE = geometry.effectiveResidentExperts
            let coldE = max(0, geometry.numExperts - resE)
            let outDim = geometry.moeRoutedDim
            let routerRows = geometry.moeSplitFeatureRouting ? (2 * geometry.numExperts) : geometry.numExperts
            let routerDtype: QWDType = (moeRouterIsBF16 && coldE == 0) ? .bf16 : .f32
            let guProbes = [
                blk + "mlp.experts.gate_up_proj",
                blk + "mlp.switch_mlp.gate_up_proj.weight",
                blk + "mlp.experts.0.gate_proj.weight",
                blk + "block_sparse_moe.experts.0.w1.weight",
            ]
            let dnProbes = [
                blk + "mlp.experts.down_proj",
                blk + "mlp.switch_mlp.down_proj.weight",
                blk + "mlp.experts.0.down_proj.weight",
                blk + "block_sparse_moe.experts.0.w2.weight",
            ]
            tensor(routerRows * h, routerDtype)
            if geometry.hasBiasCorrectedRouter {
                tensor(geometry.numExperts, .f32)
            }
            if geometry.descriptor.moeRoutingConfig?.hasVisionExpertBias == true {
                let vlName = blk + "mlp.gate.e_score_correction_bias_vl"
                let hasVL: Bool
                if let pack {
                    let resolved = QWCheckpointTensorLoader.resolveName(
                        vlName, defaultPrefix: QWEngineDriver.P,
                        tieWordEmbeddings: geometry.descriptor.tieWordEmbeddings,
                        rawExists: { (try? pack.entry($0)) != nil }
                    )
                    hasVL = (try? pack.entry(resolved)) != nil
                } else {
                    hasVL = geometry.descriptor.capabilities.contains(.vision)
                }
                if hasVL {
                    tensor(geometry.numExperts, .f32)
                }
            }
            if geometry.routedScalingFactorLearnable {
                tensor(geometry.numExperts, .f32)
            }
            q4Expert(resE * 2 * geometry.moeIntermediate, outDim, probes: guProbes)
            q4ExpertDown(resE * outDim, geometry.moeIntermediate, probes: dnProbes)
            if coldE > 0 && !allocatedSharedCold {
                allocatedSharedCold = true
                q4Expert(coldE * 2 * geometry.moeIntermediate, outDim, probes: guProbes)
                q4ExpertDown(coldE * outDim, geometry.moeIntermediate, probes: dnProbes)
                if useDoubleColdBanks {
                    q4Expert(coldE * 2 * geometry.moeIntermediate, outDim, probes: guProbes)
                    q4ExpertDown(coldE * outDim, geometry.moeIntermediate, probes: dnProbes)
                }
            }
            if let latL = geometry.moeLatentSize, latL > 0 {
                q4(latL, h, probes: [blk + "mlp.fc1.weight", blk + "mlp.routed_expert_down_proj.weight", blk + "mlp.pre_expert_proj.weight", blk + "block_sparse_moe.fc1_latent_proj.weight"])
                if pack == nil || hasPackTensor(blk + "mlp.latent_norm.weight") || hasPackTensor(blk + "block_sparse_moe.latent_norm.weight") {
                    tensor(latL, .f16)
                }
                q4(h, latL, probes: [blk + "mlp.fc2.weight", blk + "mlp.routed_expert_up_proj.weight", blk + "mlp.post_expert_proj.weight", blk + "block_sparse_moe.fc2_latent_proj.weight"])
            }
            if geometry.sharedExpertIntermediate > 0 {
                q4(2 * geometry.sharedExpertIntermediate, h, probes: [
                    blk + "mlp.shared_expert.gate_proj.weight",
                    blk + "mlp.shared_experts.gate_proj.weight",
                    blk + "block_sparse_moe.shared_expert.w1.weight",
                    blk + "block_sparse_moe.shared_experts.w1.weight",
                ])
                q4(h, geometry.sharedExpertIntermediate, probes: [
                    blk + "mlp.shared_expert.down_proj.weight",
                    blk + "mlp.shared_experts.down_proj.weight",
                    blk + "block_sparse_moe.shared_expert.w2.weight",
                    blk + "block_sparse_moe.shared_experts.w2.weight",
                ])
                if geometry.sharedExpertHasGate {
                    tensor(h, .f32)
                }
            }
        }
        func appendGQAWeights(blk: String, includeMBSA: Bool) {
            let hasMBSA = includeMBSA && geometry.blockSparseGQAConfig != nil
            q4(hasMBSA ? geometry.attnProjTotalN : (geometry.qProjOut + 2 * kv), h,
               probes: [blk + "self_attn.q_proj.weight"])
            q4(h, geometry.qHeads * geometry.headDim,
               probes: [blk + "self_attn.o_proj.weight"])
            if geometry.descriptor.hasQKVBias {
                tensor(geometry.qProjOut + 2 * kv, .f16)
            }
            if geometry.descriptor.hasAttnOutputBias {
                tensor(h, .f16)
            }
            // The q/k norms only exist when the model has them.
            if geometry.descriptor.hasQKNorm {
                tensor(geometry.headDim, .f16)
                tensor(kv, .f16)
            }
            if hasMBSA {
                tensor(geometry.mbsaIndexerHeadDim, .f16)
                tensor(geometry.mbsaIndexerHeadDim, .f16)
            }
            if geometry.hasSeparateHeadWiseAttnGate {
                q4(geometry.qHeads, h, probes: [blk + "self_attn.gate_proj.weight"])
            }
            if hasPackTensor(blk + "self_attn.o_proj.lora_A.weight")
                && hasPackTensor(blk + "self_attn.o_proj.lora_B.weight") {
                tensor(geometry.qHeads * geometry.headDim, .f32)
                tensor(h, .f32)
            }
            if geometry.hasPackedAttnOutputGate
                && hasPackTensor(blk + "self_attn.gate_proj.lora_A.weight")
                && hasPackTensor(blk + "self_attn.gate_proj.lora_B.weight") {
                tensor(h, .f32)
                tensor(geometry.qHeads * geometry.headDim, .f32)
            }
        }
        func appendDecoupledMLAWeights(blk: String, denseOnly: Bool = false, layer: Int = -1) {
            let mla = geometry.mlaConfig
            let hmla = geometry.hybridMLAConfig
            let isSWA = layer >= 0 && geometry.virtualLayerSlidingWindow(layer) > 0
            let qHeads = (isSWA ? mla?.swaQHeads : nil) ?? mla?.qHeads ?? hmla?.qHeads ?? geometry.qHeads
            let qRank = mla?.qLoraRank ?? hmla?.qLoraRank ?? 0
            let kvRank = mla?.kvLoraRank ?? hmla?.kvLoraRank ?? geometry.kvLoraRank
            let nopeDim = mla?.qkNopeHeadDim ?? hmla?.qkNopeHeadDim ?? geometry.qkNopeHeadDim
            let ropeDim = mla?.qkRopeHeadDim ?? hmla?.qkRopeHeadDim ?? geometry.qkRopeHeadDim
            let vDim = mla?.vHeadDim ?? hmla?.vHeadDim ?? geometry.vHeadDim
            let isDirectQ = mla?.isDirectQ ?? (qRank <= 0)
            let hasIndexer = !denseOnly && (mla?.hasIndexer ?? (geometry.indexerHeads > 0))
            let gateMode = mla?.outputGateMode
                ?? (geometry.attnOutputGate ? .elementWiseFromQLora : .none)
            let hasInlineGate = gateMode == .elementWiseFromQLora
            let canFuseLG = {
                guard let kvE = packEntry(blk + "self_attn.kv_a_proj_with_mqa.weight"),
                      let lgE = packEntry(blk + "self_attn.linear_gate.weight") else { return false }
                return kvE.isInt8NAX == lgE.isInt8NAX && kvE.isW8A8 == lgE.isW8A8
                    && kvE.isSWAR == lgE.isSWAR && kvE.isRotatedHQ == lgE.isRotatedHQ
                    && kvE.hqBits == lgE.hqBits && kvE.hqGroup == lgE.hqGroup
                    && kvE.isSHVQ == lgE.isSHVQ && kvE.isIncumbentHQ4 == lgE.isIncumbentHQ4
            }()
            let fuseOGateInQKV = (hmla == nil && gateMode == .elementWiseFromHidden)
                && (hasPackTensor(blk + "self_attn.gate_proj.weight") || canFuseLG
                    || (pack == nil && mla?.hasPostProjNorm != true))
            let idxH = hasIndexer ? max(1, geometry.indexerHeads) : 0
            let idxD = hasIndexer ? max(32, geometry.indexerHeadDim) : 0
            let qCh = qHeads * (nopeDim + ropeDim + (hasInlineGate ? vDim : 0))
            let useVHA = mla?.useVHA ?? hmla?.useVHA ?? false
            let hasAttnSink = mla?.hasAttnSinkBias ?? hmla?.hasAttnSinkBias ?? false
            q4((isDirectQ ? 0 : qRank) + kvRank + ropeDim + idxD + (fuseOGateInQKV ? qHeads * vDim : 0), h,
               probes: [blk + "self_attn.q_a_proj.weight", blk + "self_attn.kv_a_proj_with_mqa.weight", blk + "attention.kv_a_proj_with_mqa.weight"])
            if !isDirectQ {
                if let gn { appendGatedNorm(qRank, gn) } else { tensor(qRank, .f16) }
            }
            if let gn { appendGatedNorm(kvRank, gn) } else { tensor(kvRank, .f16) }
            if hasIndexer {
                tensor(idxD, .f16)
                if mla?.indexerKNormIsRMS != true {
                    tensor(idxD, .f16)
                }
                tensor(idxH * h, .f16)
            }
            q4(qCh + idxH * idxD, isDirectQ ? h : qRank,
               probes: [blk + "self_attn.q_b_proj.weight", blk + "self_attn.q_b_nope_proj.weight", blk + "self_attn.q_proj.weight", blk + "attention.q_b_proj.weight"])
            q4(qHeads * (nopeDim + vDim), kvRank,
               probes: [blk + "self_attn.kv_b_proj.weight", blk + "attention.kv_b_proj.weight"])
            q4(h, qHeads * vDim,
               probes: [blk + "self_attn.o_proj.weight", blk + "attention.o_proj.weight", blk + "attention.dense.weight"])
            if gateMode == .headWiseFromHidden {
                tensor(qHeads * h, .f16)
            } else if gateMode == .elementWiseFromHidden && !fuseOGateInQKV {
                if hasPackTensor(blk + "self_attn.linear_gate.weight") || (pack == nil && mla?.hasPostProjNorm == true) {
                    q4(qHeads * vDim, h, probes: [blk + "self_attn.linear_gate.weight"])
                } else {
                    tensor(qHeads * vDim * h, .f16)
                }
            }
            if useVHA {
                tensor(qHeads * qHeads, .f16)
            }
            if hasAttnSink {
                tensor(qHeads, .f32)
            }
            if hasIndexer && mla?.keyCompressorKind == .gatedSoftmaxFP32 {
                tensor(idxD * idxD, .f32)
                tensor(idxD * idxD, .f32)
                tensor(4 * idxD, .f32)
                tensor(idxD, .f32)
            }
        }
        func appendMHCWeights(_ mhc: QWModelDescriptor.MHCConfig) {
            let routerRows = 2 * mhc.streams + (mhc.fixedIdentity ? 0 : mhc.streams * mhc.streams)
            tensor(routerRows * mhc.streams * h, .f32)
            tensor(routerRows, .f32)
            tensor(routerRows * mhc.streams * h, .f32)
            tensor(routerRows, .f32)
        }
        for layer in 0..<geometry.numLayers {
            let blk = "\(QWEngineDriver.P)layers.\(layer)."
            if let gn {
                appendGatedNorm(h, gn)
                if geometry.useSandwichNorm { appendGatedNorm(h, gn) }
                appendGatedNorm(h, gn)
                if geometry.useSandwichNorm { appendGatedNorm(h, gn) }
            } else {
                tensor(h, .f16)
                tensor(h, .f16)
                if geometry.useSandwichNorm {
                    tensor(h, .f16)
                    tensor(h, .f16)
                }
            }
            if geometry.isMoELayer(layer) {
                // A sparse MoE layer: the router (the pack's raw plane,
                // widened to f32) and the two banks — ONE contiguous view
                // each, the resident experts stacked in order (C119).
                appendMoEWeights(blk: blk)
            } else {
                q4DenseMLP(2 * i, h, probes: [blk + "mlp.gate_proj.weight", blk + "block_sparse_moe.w1.weight", blk + "feed_forward.w1.weight"])
                q4DenseMLPDown(h, i, probes: [blk + "mlp.down_proj.weight", blk + "block_sparse_moe.w2.weight", blk + "feed_forward.w2.weight"])
            }
            if geometry.isShortConv(layer) {
                let scCfg = geometry.shortConvConfig
                let k = max(1, scCfg?.kernelSize ?? geometry.shortConvKernelSize)
                let inRows = (scCfg?.isGated ?? true) ? (3 * h) : h
                q4(inRows, h, probes: [blk + "conv.in_proj.weight", blk + "short_conv.in_proj.weight"])
                tensor(h * k, .f16)
                if scCfg?.hasBias == true {
                    tensor(h, .f16)
                }
                q4(h, h, probes: [blk + "conv.out_proj.weight", blk + "short_conv.out_proj.weight"])
            } else if geometry.isCompressedAttention(layer), let hca = geometry.hcaConfig {
                let qHeads = hca.qHeads
                let headDim = hca.headDim
                let qRank = hca.qLoraRank
                let oGroups = max(1, hca.oGroups)
                let oLoraRank = hca.oLoraRank
                let groupIn = (qHeads / oGroups) * headDim
                let ratio = hca.compressRatio(forLayer: layer)
                let isKVSrc = hca.isKVSource(layer: layer)
                let isIdxSrc = hca.isIndexSource(layer: layer)
                let fusedInRows = qRank + (isKVSrc && ratio > 0 ? (ratio == 1 ? 2 * headDim : 3 * headDim) : headDim)
                q4(fusedInRows, h, probes: [blk + "self_attn.fused_in_proj.weight", blk + "self_attn.linear_q_down_proj.weight"])
                tensor(qRank, .f16)
                tensor(headDim, .f16)
                if isKVSrc && ratio > 0 {
                    tensor(headDim, .f16)
                    if hca.hasCompressorAPE {
                        tensor(ratio * headDim, .f32)
                    }
                }
                if isIdxSrc && hca.hasLearnedIndexer {
                    let idxH = max(1, hca.indexHeads)
                    let idxD = max(32, hca.indexHeadDim)
                    q4(idxH * idxD, qRank, probes: [blk + "self_attn.indexer.wq_b.weight"])
                    tensor(idxH * h, .f16)
                    if isKVSrc {
                        tensor(idxD * headDim, .f16)
                        tensor(idxD, .f16)
                    }
                }
                let qUpRows = qHeads * headDim + (hca.hasOutputGate ? oGroups * oLoraRank : 0)
                q4(qUpRows, qRank, probes: [blk + "self_attn.q_up_gate_proj.weight", blk + "self_attn.linear_q_up_proj.weight"])
                q4(oGroups * oLoraRank, groupIn, probes: [blk + "self_attn.wo_a.weight", blk + "self_attn.linear_o_group_proj"])
                q4(h, oGroups * oLoraRank, probes: [blk + "self_attn.o_proj.weight"])
                if hca.useVHA {
                    tensor(qHeads * qHeads, .f16)
                }
                if hca.hasAttnSinkBias {
                    tensor(qHeads, .f32)
                }
            } else if geometry.isFullAttention(layer) {
                if geometry.usesNoPEMLA {
                    let qRank = geometry.qLoraRank
                    let kvRank = geometry.kvLoraRank
                    let qTotal = geometry.qHeads * geometry.headDim
                    let vTotal = geometry.qHeads * geometry.vHeadDim
                    let idxH = geometry.indexerHeads
                    let idxD = geometry.indexerHeadDim
                    q4(qRank + kvRank + idxD, h, probes: [blk + "self_attn.q_a_proj.weight"])
                    tensor(qRank, .f16)
                    tensor(kvRank, .f16)
                    tensor(idxD, .f16)
                    tensor(idxD, .f16)
                    tensor((idxD + idxH) * h, .f16)
                    tensor(4 * idxD, .f16)
                    q4(qTotal + idxH * idxD, qRank, probes: [blk + "self_attn.q_b_proj.weight"])
                    q4(qTotal + vTotal, kvRank, probes: [blk + "self_attn.kv_b_proj.weight"])
                    q4(h, vTotal, probes: [blk + "self_attn.o_proj.weight"])
                } else if geometry.usesDecoupledRopeMLA {
                    appendDecoupledMLAWeights(
                        blk: blk,
                        denseOnly: geometry.mlaConfig?.denseAttentionLayers.contains(layer) == true,
                        layer: layer
                    )
                } else {
                    appendGQAWeights(blk: blk, includeMBSA: true)
                }
            } else {
                if geometry.gdnVectorDecay {
                    if geometry.kdaConfig?.isFullRank == true {
                        q4(geometry.gdnQKVChannels + 2 * geometry.gdnZChannels, h,
                           probes: [blk + "self_attn.q_proj.weight", blk + "attention.q_proj.weight"])
                        tensor(geometry.gdnVHeads * h, .f16)
                    } else {
                        let lr = geometry.kdaConfig?.lowRankDim ?? geometry.gdnLowRankDim
                        q4(geometry.gdnQKVChannels + 2 * lr + geometry.gdnVHeads, h,
                           probes: [blk + "self_attn.q_proj.weight", blk + "attention.q_proj.weight"])
                        tensor(geometry.gdnZChannels * lr, .f16)
                        tensor(geometry.gdnZChannels * lr, .f16)
                    }
                    tensor(geometry.gdnQKVChannels * geometry.gdnConvKernel, .f16)
                    tensor(geometry.gdnHeadDim, .f16)
                    tensor(geometry.gdnVHeads, .f32)
                    tensor(geometry.gdnZChannels, .f32)
                    q4(h, geometry.gdnZChannels,
                       probes: [blk + "self_attn.o_proj.weight", blk + "attention.o_proj.weight"])
                } else {
                    q4(geometry.gdnQKVChannels + geometry.gdnZChannels
                        + 2 * geometry.gdnVHeads, h,
                       probes: [blk + "linear_attn.in_proj_qkv.weight"])
                    tensor(geometry.gdnQKVChannels * geometry.gdnConvKernel, .f16)
                    tensor(geometry.gdnHeadDim, .f16)
                    tensor(geometry.gdnVHeads, .f32)
                    tensor(geometry.gdnVHeads, .f32)
                    q4(h, geometry.gdnZChannels,
                       probes: [blk + "linear_attn.out_proj.weight"])
                }
            }
            if let mhc = geometry.mhcConfig, layer >= mhc.start, layer < mhc.end {
                appendMHCWeights(mhc)
            }
            if let eg = geometry.engramConfig, eg.layerIds.contains(layer) {
                let nHash = (eg.maxNgramSize - 1) * eg.nHeads
                let egCols = nHash * eg.headDim
                let egStreams = geometry.mhcConfig?.streams ?? 4
                if eg.variant == .hyV4Flash {
                    q4((egStreams + 1) * h, egCols, probes: [blk + "engram_layer.value_proj.weight"])
                    tensor(h, .f32)
                    tensor(nHash * eg.headDim, .f32)
                    tensor((egStreams + 1) * h, .f32)
                    tensor(egStreams * h, .f32)
                    tensor(egStreams * h, .f32)
                    tensor(egStreams * h, .f32)
                } else {
                    q4((egStreams + 1) * h, egCols, probes: [blk + "engram.wkv.weight"])
                    tensor(egStreams * h, .f32)
                }
            }
        }
        if let gn {
            appendGatedNorm(h, gn)
        } else {
            tensor(h, .f16)
        }
        if let mhc = geometry.mhcConfig, mhc.hasExitHead {
            tensor(mhc.streams * mhc.streams * h, .f32)
            tensor(mhc.streams, .f32)
        }
        if geometry.multimaxHead {
            tensor(8, .f32)
        }
        let tableRopeRows = geometry.usesLatentOrCompressedAttention ? 1 : ropeRows
        requests.append(QWTensorShape([tableRopeRows, geometry.rotaryDims], .f32))
        if let pk = geometry.perKindRoPEConfig {
            for kind in pk.byLayerKind.keys.sorted() {
                let entry = pk.byLayerKind[kind]!
                let rot: Int
                if pk.zeroTailPartialRotation {
                    rot = geometry.headDim
                } else {
                    let raw = Int((Double(geometry.headDim) * entry.partialRotaryFactor).rounded())
                    rot = max(2, min(geometry.headDim, raw - (raw % 2)))
                }
                requests.append(QWTensorShape([tableRopeRows, rot], .f32))
            }
        }
        if mtpDrafts > 0 && geometry.mtpSharedLastLayer {
            let c = geometry.mhcConfig?.streams ?? 4
            let mBlk = "\(QWEngineDriver.P)layers.\(geometry.numLayers)."
            tensor(h, .f16)
            tensor(h, .f16)
            q4(h, h, probes: [mBlk + "e_proj.weight"])
            q4(h, h, probes: [mBlk + "h_proj.weight"])
            tensor(c * c * h, .f32)
            tensor(c, .f32)
            tensor(h, .f16)
            if geometry.hasBiasCorrectedRouter && geometry.numExperts > 0 {
                tensor(geometry.numExperts, .f32)
            }
        } else if mtpDrafts > 0 && geometry.hasDedicatedMHCMTP {
            let c = geometry.mhcConfig?.streams ?? 4
            let dBlk = "mtp_layers.0.decoder_layer."
            tensor(h, .f16)
            tensor(h, .f16)
            q4(h, h, probes: ["mtp_layers.0.e_proj.weight", QWEngineDriver.P + "mtp_layers.0.e_proj.weight"])
            q4(h, h, probes: ["mtp_layers.0.h_proj.weight", QWEngineDriver.P + "mtp_layers.0.h_proj.weight"])
            tensor(h, .f16)
            tensor(h, .f16)
            if geometry.numExperts > 0 {
                appendMoEWeights(blk: dBlk)
            } else {
                q4DenseMLP(2 * i, h, probes: [dBlk + "mlp.gate_proj.weight"])
                q4DenseMLPDown(h, i, probes: [dBlk + "mlp.down_proj.weight"])
            }
            appendGQAWeights(blk: dBlk, includeMBSA: false)
            if let mhc = geometry.mhcConfig {
                appendMHCWeights(mhc)
            }
            tensor(c * c * h, .f32)
            tensor(c, .f32)
            tensor(h, .f16)
        } else if mtpDrafts > 0 {
            let mtpIsMoE = geometry.mtpConfig?.isMoE ?? (geometry.numExperts > 0)
            let mtpInter = geometry.mtpConfig?.intermediateSize ?? i
            let mtpDenseOnly = geometry.mtpConfig?.attentionIsSparse == false
            let nextBlk = "\(QWEngineDriver.P)layers.\(geometry.numLayers)."
            if let gn {
                appendGatedNorm(h, gn)
                appendGatedNorm(h, gn)
            } else {
                tensor(h, .f16)
                tensor(h, .f16)
            }
            q4(h, 2 * h, probes: ["mtp.fc.weight", nextBlk + "eh_proj.weight"])
            if let gn {
                appendGatedNorm(h, gn)
            } else {
                tensor(h, .f16)
            }
            if geometry.usesNoPEMLA {
                let qRank = geometry.qLoraRank
                let kvRank = geometry.kvLoraRank
                let qTotal = geometry.qHeads * geometry.headDim
                let vTotal = geometry.qHeads * geometry.vHeadDim
                let idxH = geometry.indexerHeads
                let idxD = geometry.indexerHeadDim
                q4(qRank + kvRank + idxD, h, probes: ["mtp.layers.0.self_attn.q_a_proj.weight", nextBlk + "self_attn.q_a_proj.weight"])
                tensor(qRank, .f16)
                tensor(kvRank, .f16)
                tensor(idxD, .f16)
                tensor(idxD, .f16)
                tensor((idxD + idxH) * h, .f16)
                tensor(4 * idxD, .f16)
                q4(qTotal + idxH * idxD, qRank, probes: ["mtp.layers.0.self_attn.q_b_proj.weight", nextBlk + "self_attn.q_b_proj.weight"])
                q4(qTotal + vTotal, kvRank, probes: ["mtp.layers.0.self_attn.kv_b_proj.weight", nextBlk + "self_attn.kv_b_proj.weight"])
                q4(h, vTotal, probes: ["mtp.layers.0.self_attn.o_proj.weight", nextBlk + "self_attn.o_proj.weight"])
            } else if geometry.usesDecoupledRopeMLA {
                appendDecoupledMLAWeights(blk: nextBlk, denseOnly: mtpDenseOnly)
            } else {
                q4(geometry.qProjOut + 2 * kv, h, probes: ["mtp.layers.0.self_attn.q_proj.weight", nextBlk + "self_attn.q_proj.weight"])
                q4(h, geometry.qHeads * geometry.headDim, probes: ["mtp.layers.0.self_attn.o_proj.weight", nextBlk + "self_attn.o_proj.weight"])
                if geometry.descriptor.hasQKVBias {
                    tensor(geometry.qProjOut + 2 * kv, .f16)
                }
                if geometry.descriptor.hasAttnOutputBias {
                    tensor(h, .f16)
                }
                tensor(geometry.headDim, .f16)
                tensor(kv, .f16)
            }
            if let gn {
                if geometry.useSandwichNorm { appendGatedNorm(h, gn) }
                appendGatedNorm(h, gn)
                if geometry.useSandwichNorm { appendGatedNorm(h, gn) }
            } else {
                tensor(h, .f16)
            }
            if mtpIsMoE {
                appendMoEWeights(blk: nextBlk)
            } else {
                q4(2 * mtpInter, h, probes: ["mtp.layers.0.mlp.gate_proj.weight", nextBlk + "mlp.gate_proj.weight"])
                q4(h, mtpInter, probes: ["mtp.layers.0.mlp.down_proj.weight", nextBlk + "mlp.down_proj.weight"])
            }
            if let gn {
                appendGatedNorm(h, gn)
            } else {
                tensor(h, .f16)
            }
        }
        var total = 0
        for shape in requests {
            let elemBytes = (shape.dtype == .f16 || shape.dtype == .bf16) ? 2 : 4
            let (rawBytes, productOverflow) = shape.elementCount.multipliedReportingOverflow(by: elemBytes)
            let (padded, paddingOverflow) = rawBytes.addingReportingOverflow(255)
            let (next, totalOverflow) = total.addingReportingOverflow(padded & ~255)
            guard !productOverflow, !paddingOverflow, !totalOverflow else {
                throw QWEngineDriverError.state("weight allocation plan exceeds address space")
            }
            total = next
        }
        shapes = requests
        bytes = total
    }

    /// Exact bump-allocator bytes wasted at slab seams when `bytes > maxBufferLength`.
    func seamSlackBytes(maxBufferLength maxBuf: Int) -> Int {
        let alignedMax = max(256, (maxBuf / 256) * 256)
        guard bytes > alignedMax else { return 0 }
        let slabCap = QWArena.weightSlabCap(maxBufferLength: alignedMax)
        var cursor = 0
        var wasted = 0
        for shape in shapes {
            let elemBytes = (shape.dtype == .f16 || shape.dtype == .bf16) ? 2 : 4
            let n = (shape.elementCount * elemBytes + 255) & ~255
            if cursor > 0 && cursor + n > slabCap {
                wasted += slabCap - cursor
                cursor = 0
            }
            cursor += n
        }
        return wasted
    }

    func check(_ shape: QWTensorShape, at index: Int) throws {
        guard shapes.indices.contains(index), shapes[index] == shape else {
            let want = shapes.indices.contains(index) ? "\(shapes[index])" : "OOB(\(shapes.count))"
            throw QWEngineDriverError.state("weight loader/plan mismatch at allocation \(index): got \(shape) != plan \(want)")
        }
    }

    func finish(requests: Int, usedBytes: Int) throws {
        guard requests == shapes.count, usedBytes == bytes else {
            throw QWEngineDriverError.state(
                "weight loader/plan mismatch: \(requests)/\(shapes.count) requests, \(usedBytes)/\(bytes) bytes")
        }
    }
}
