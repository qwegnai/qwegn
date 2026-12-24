// QWModelDescriptor+Engram.swift — Engram n-gram hash memory, shared-KV HCA, and shifted mHC config decoding.
import Foundation

extension QWModelDescriptor {

    /// Multi-layer Engram n-gram hash table configuration (0-based physical `layerIds`).
    public struct EngramConfig: Sendable, Hashable, Codable, Equatable {
        public let layerIds: [Int]
        public let numEmbeddings: [Int]
        public let maxNgramSize: Int
        public let vocabSize: Int
        public let nHeads: Int
        public let headDim: Int
        public let padTokenId: Int
        public let compressedVocabSize: Int

        /// Total hash columns per token per Engram layer: `(maxNgramSize - 1) * nHeads`.
        public var hashColsPerLayer: Int { max(0, maxNgramSize - 1) * nHeads }
        /// Flattened input width into `engram.wkv`: `hashColsPerLayer * headDim`.
        public var projInputDim: Int { hashColsPerLayer * headDim }

        public init(
            layerIds: [Int],
            numEmbeddings: [Int],
            maxNgramSize: Int,
            vocabSize: Int,
            nHeads: Int,
            headDim: Int,
            padTokenId: Int = 2,
            compressedVocabSize: Int
        ) {
            self.layerIds = layerIds
            self.numEmbeddings = numEmbeddings
            self.maxNgramSize = maxNgramSize
            self.vocabSize = vocabSize
            self.nHeads = nHeads
            self.headDim = headDim
            self.padTokenId = padTokenId
            self.compressedVocabSize = compressedVocabSize
        }
    }

    internal static func decodeEngramConfig(
        text t: ConfigEnvelope.Text,
        numLayers: Int,
        inv: (Bool, String) throws -> Void
    ) throws -> EngramConfig? {
        guard let ids = t.engram_layer_ids, !ids.isEmpty else { return nil }
        let counts = t.engram_num_embeddings ?? []
        try inv(counts.count == ids.count, "engram_num_embeddings count \(counts.count) != engram_layer_ids count \(ids.count)")
        try inv(ids.allSatisfy { (0..<numLayers).contains($0) }, "engram_layer_ids \(ids) out of range 0..<\(numLayers)")
        try inv(Set(ids).count == ids.count, "engram_layer_ids \(ids) must be unique")
        try inv(counts.allSatisfy { $0 > 0 }, "engram_num_embeddings must be positive")
        let maxNg = t.engram_max_ngram_size ?? 4
        let vocabSz = t.engram_vocab_size ?? 0
        let nHeads = t.engram_n_heads ?? 8
        let hDim = t.engram_head_dim ?? 256
        let padId = t.engram_pad_token_id ?? t.pad_token_id ?? 2
        let compVocab = t.engram_compressed_vocab_size ?? 0
        try inv(maxNg >= 2, "engram_max_ngram_size \(maxNg) must be >= 2")
        try inv(vocabSz > 0, "engram_vocab_size must be positive")
        try inv(nHeads > 0, "engram_n_heads must be positive")
        try inv(hDim > 0 && hDim % 32 == 0, "engram_head_dim \(hDim) must be positive multiple of 32")
        try inv(compVocab > 0, "engram_compressed_vocab_size must be positive")
        return EngramConfig(
            layerIds: ids,
            numEmbeddings: counts,
            maxNgramSize: maxNg,
            vocabSize: vocabSz,
            nHeads: nHeads,
            headDim: hDim,
            padTokenId: padId,
            compressedVocabSize: compVocab
        )
    }

    internal static func decodeHCAConfigHelper(
        text t: ConfigEnvelope.Text,
        rawText: [String: Any],
        normalizedLayerTypes: [String],
        resolvedKVHeads: Int,
        resolvedHeadDim: Int,
        ropeTheta: Double,
        parsedYarn: YarnRopeConfig?,
        familySpec: QWModelFamilySpec,
        inv: (Bool, String) throws -> Void
    ) throws -> HCAConfig? {
        guard normalizedLayerTypes.contains("compressed_attention"),
              let ratios = t.compress_ratios else { return nil }
        guard let defRatio = ratios.first(where: { $0 > 0 }) else {
            throw DescriptorError.invariant("compressed_attention missing positive compress_ratios entry")
        }
        guard let qLoraRank = t.q_lora_rank else {
            throw DescriptorError.invariant("HCA missing q_lora_rank")
        }
        let isSharedKV = (t.kv_source_layer_ids?.isEmpty == false)
        let kvLoraRank: Int
        if let explicitKV = t.kv_lora_rank {
            kvLoraRank = explicitKV
        } else if isSharedKV {
            kvLoraRank = resolvedHeadDim
        } else {
            throw DescriptorError.invariant("HCA missing kv_lora_rank")
        }
        guard let qkRope = t.qk_rope_head_dim ?? (rawText["compress_qk_rope_head_dim"] as? Int) else {
            throw DescriptorError.invariant("HCA missing qk_rope_head_dim")
        }
        let qkNope: Int
        if let explicitNope = t.qk_nope_head_dim ?? (rawText["compress_qk_nope_head_dim"] as? Int) {
            qkNope = explicitNope
        } else if isSharedKV, resolvedHeadDim > qkRope {
            qkNope = resolvedHeadDim - qkRope
        } else {
            throw DescriptorError.invariant("HCA missing qk_nope_head_dim")
        }
        guard let slidingWindow = t.sliding_window else {
            throw DescriptorError.invariant("HCA missing sliding_window")
        }
        let kvSources = t.kv_source_layer_ids ?? []
        let idxSources = t.index_source_layer_ids ?? []
        let candSrc = t.candidate_source_layer_id
        if isSharedKV {
            try inv(kvSources.allSatisfy { (0..<t.num_hidden_layers).contains($0) && ratios[$0] > 0 },
                    "kv_source_layer_ids \(kvSources) must index layers with positive compress_ratios")
            try inv(idxSources.allSatisfy { (0..<t.num_hidden_layers).contains($0) && ratios[$0] > 0 },
                    "index_source_layer_ids \(idxSources) must index layers with positive compress_ratios")
            if let cs = candSrc, cs >= 0 {
                try inv(idxSources.contains(cs), "candidate_source_layer_id \(cs) must be in index_source_layer_ids")
                try inv((t.candidate_topk_blocks ?? 0) > 0 && (t.candidate_block_size ?? 0) > 0,
                        "candidate_source_layer_id requires positive candidate_topk_blocks and candidate_block_size")
            }
        }
        let hcaVDim = t.v_head_dim ?? (rawText["compress_v_head_dim"] as? Int) ?? resolvedHeadDim
        let hasSink = t.add_full_attention_sink_bias ?? (isSharedKV ? true : false)
        let usePerHeadQNorm = isSharedKV ? false : true
        let hasOutputGate = isSharedKV ? (t.use_gated_attn ?? false) : true
        let hasCompAPE = isSharedKV ? false : true
        return HCAConfig(
            compressRatios: ratios,
            defaultCompressRatio: defRatio,
            qHeads: t.num_attention_heads,
            kvHeads: resolvedKVHeads,
            headDim: resolvedHeadDim,
            qLoraRank: qLoraRank,
            kvLoraRank: kvLoraRank,
            qkNopeHeadDim: qkNope,
            qkRopeHeadDim: qkRope,
            vHeadDim: hcaVDim,
            oGroups: t.o_groups ?? 8,
            oLoraRank: t.o_lora_rank ?? 1024,
            slidingWindow: slidingWindow,
            compressRopeTheta: t.compress_rope_theta ?? ropeTheta,
            yarn: (t.hca_rope_type == nil || t.hca_rope_type?.lowercased() == "yarn") ? parsedYarn : nil,
            useAttnMerger: t.use_attn_merger ?? true,
            useVHA: t.use_vha_attention ?? false,
            hasAttnSinkBias: hasSink,
            gatedAttnUseQLora: t.gated_attn_use_q_lora ?? false,
            kvSourceLayerIds: kvSources,
            indexSourceLayerIds: idxSources,
            indexHeads: isSharedKV ? (t.index_n_heads ?? t.indexer_n_heads ?? 0) : 0,
            indexHeadDim: isSharedKV ? (t.index_head_dim ?? t.indexer_head_dim ?? 0) : 0,
            indexTopK: isSharedKV ? (t.index_topk ?? t.indexer_budget ?? 0) : 0,
            candidateSourceLayerId: (candSrc ?? -1) >= 0 ? candSrc : nil,
            candidateTopKBlocks: t.candidate_topk_blocks ?? 0,
            candidateBlockSize: t.candidate_block_size ?? 0,
            usePerHeadQNorm: usePerHeadQNorm,
            hasOutputGate: hasOutputGate,
            hasCompressorAPE: hasCompAPE,
            swaRopeTheta: isSharedKV ? ropeTheta : nil,
            allowZeroCompressRatio: isSharedKV || familySpec.defaultSharedKVHCA
        )
    }

    internal static func decodeMHCConfigHelper(
        text t: ConfigEnvelope.Text,
        env: ConfigEnvelope,
        familySpec: QWModelFamilySpec,
        resolvedNormEps: Double
    ) -> MHCConfig? {
        let impliedShifted = (t.mhc == nil && env.mhc == nil && t.enable_hyper_connections != true
                              && (t.hc_mult ?? 0) > 1)
        let rawMHCVal = t.mhc ?? env.mhc
            ?? ((t.enable_hyper_connections == true || impliedShifted) ? .flag(true) : nil)
        switch rawMHCVal {
        case .config(let rm):
            if let s = rm.start, let e = rm.end, s >= 0, e > s, e <= t.num_hidden_layers {
                let hasExit = t.enable_hyper_connections == true
                return MHCConfig(
                    start: s, end: e, streams: max(2, rm.streams ?? 2),
                    iterations: max(1, rm.iterations ?? 20),
                    fixedIdentity: rm.fixed_identity ?? false, preScale: rm.pre_scale ?? 1.0,
                    hcEps: t.hc_eps, hasExitHead: hasExit,
                    shiftedPreMix: false, additiveEps: hasExit
                )
            }
            return nil
        case .flag(true):
            let hasExit = t.enable_hyper_connections == true
            let shifted = impliedShifted || familySpec.defaultMHCShiftedPreMix
            return MHCConfig(
                start: 0, end: t.num_hidden_layers,
                streams: max(2, t.num_residual_streams ?? t.hc_mult ?? 4),
                iterations: max(1, t.mhc_sinkhorn_iterations ?? t.hc_sinkhorn_iters ?? 20),
                fixedIdentity: false, preScale: 1.0,
                hcEps: t.hc_eps ?? (familySpec.defaultMHCEpsFromRMSNorm ? Float(resolvedNormEps) : nil),
                hasExitHead: hasExit,
                shiftedPreMix: shifted,
                additiveEps: hasExit
            )
        case .flag(false), nil:
            return nil
        }
    }

    internal static func appendEngramAndSharedHCADigestFields(_ d: QWModelDescriptor, into f: inout [String]) {
        if let mhc = d.mhcConfig, mhc.shiftedPreMix || mhc.additiveEps != mhc.hasExitHead {
            f.append("mhc_mode=\(mhc.shiftedPreMix ? 1 : 0),\(mhc.additiveEps ? 1 : 0)")
        }
        if let hca = d.hcaConfig, !hca.kvSourceLayerIds.isEmpty || !hca.indexSourceLayerIds.isEmpty
            || !hca.usePerHeadQNorm || !hca.hasOutputGate || !hca.hasCompressorAPE {
            let kvs = hca.kvSourceLayerIds.map(String.init).joined(separator: ",")
            let idxs = hca.indexSourceLayerIds.map(String.init).joined(separator: ",")
            f.append("hca_sh=kv[\(kvs)],idx[\(idxs)],\(hca.indexHeads),\(hca.indexHeadDim),\(hca.indexTopK),\(hca.candidateSourceLayerId ?? -1),\(hca.candidateTopKBlocks),\(hca.candidateBlockSize),\(hca.usePerHeadQNorm ? 1 : 0),\(hca.hasOutputGate ? 1 : 0),\(hca.hasCompressorAPE ? 1 : 0)")
        }
        if let eng = d.engramConfig {
            let lids = eng.layerIds.map(String.init).joined(separator: ",")
            let embs = eng.numEmbeddings.map(String.init).joined(separator: ",")
            f.append("engram=\(lids)|\(embs)|\(eng.maxNgramSize),\(eng.vocabSize),\(eng.nHeads),\(eng.headDim),\(eng.padTokenId),\(eng.compressedVocabSize)")
        }
        if let ds = d.dsparkConfig, ds.captureBeforeLayer || ds.numRoutedExperts != nil {
            f.append("dspark_ext=\(ds.captureBeforeLayer ? 1 : 0),\(ds.numRoutedExperts ?? 0),\(ds.expertsPerTok ?? 0)")
        }
    }
}
