// QWModelDescriptor+Qwen4.swift — Upstream Qwen4 / Qwen4-MoE defaults & GDN output_gate_type decoding.
import Foundation

extension QWModelDescriptor {
    internal static func applyQwen4Defaults(
        to t: ConfigEnvelope.Text,
        family: Family,
        rawText: [String: Any],
        inv: (Bool, String) throws -> Void
    ) throws {
        guard family == .qwen4Dense || family == .qwen4MoE else { return }
        if t.layer_types == nil {
            let interval = t.full_attention_interval ?? 4
            try inv(interval > 0, "full_attention_interval \(interval) <= 0")
            t.layer_types = (0..<t.num_hidden_layers).map {
                ($0 + 1) % interval == 0 ? "full_attention" : "linear_attention"
            }
        }
        if t.head_dim == nil && t.attention_head_size == nil && t.qk_head_dim == nil {
            t.head_dim = 256
        }
        let explicitNullHC = rawText["hc_count"] is NSNull
        if t.hc_count == nil && !explicitNullHC { t.hc_count = 4 }
        if let hc = t.hc_count, hc > 0, t.hc_lowrank == nil { t.hc_lowrank = 320 }
        let hasLinear = t.layer_types?.contains("linear_attention") == true
        if hasLinear {
            t.linear_conv_kernel_dim = t.linear_conv_kernel_dim ?? 4
            t.linear_key_head_dim = t.linear_key_head_dim ?? 128
            t.linear_value_head_dim = t.linear_value_head_dim ?? 128
            t.linear_num_key_heads = t.linear_num_key_heads ?? 16
            t.linear_num_value_heads = t.linear_num_value_heads ?? 32
        }
        let disableQSA = (t.enable_qwen4_qsa == false) || (rawText["indexer_n_heads"] is NSNull)
        if disableQSA {
            t.indexer_n_heads = nil
            t.indexer_kv_heads = nil
            t.indexer_head_dim = nil
            t.indexer_budget = nil
            t.indexer_compress_ratio = nil
        } else {
            t.indexer_n_heads = t.indexer_n_heads ?? t.index_n_heads ?? (family == .qwen4Dense ? 16 : 4)
            t.indexer_kv_heads = t.indexer_kv_heads ?? 1
            t.indexer_head_dim = t.indexer_head_dim ?? t.index_head_dim ?? 256
            t.indexer_budget = t.indexer_budget ?? t.index_topk ?? 2048
            t.indexer_compress_ratio = t.indexer_compress_ratio ?? t.index_kpool ?? 4
        }
        if t.enable_qwen4_ple == false { t.ple_layer_ids = [] }
        if family == .qwen4MoE {
            if t.num_experts == nil && t.n_routed_experts == nil { t.num_experts = 512 }
            t.num_experts_per_tok = t.num_experts_per_tok ?? 10
            t.moe_intermediate_size = t.moe_intermediate_size ?? 512
            if t.shared_expert_intermediate_size == nil && t.moe_shared_expert_intermediate_size == nil {
                t.shared_expert_intermediate_size = 512
            }
        } else {
            try inv(t.ple_layer_ids?.isEmpty ?? true, "qwen4 dense forbids ple_layer_ids")
            t.intermediate_size = t.intermediate_size ?? 12288
        }
        if let pleIds = t.ple_layer_ids, !pleIds.isEmpty {
            t.ple_embed_dim = t.ple_embed_dim ?? t.hidden_size
            t.ple_conv_kernel_size = t.ple_conv_kernel_size ?? 4
            t.ngram_size = t.ngram_size ?? 3
            t.heads_per_ngram = t.heads_per_ngram ?? 8
            t.ngram_vocab_size_base = t.ngram_vocab_size_base ?? 20_000_000
            t.make_ngram_vocab_size_divisible_by = t.make_ngram_vocab_size_divisible_by ?? 128
            t.split_ngram_parts = t.split_ngram_parts ?? 512
        }
    }

    internal static func decodeQwen4GDNGatingConfig(
        text t: ConfigEnvelope.Text,
        family: Family,
        hasLinearLayers: Bool,
        resolvedNormEps: Double,
        inv: (Bool, String) throws -> Void
    ) throws -> GDNGatingConfig? {
        if let existing = try decodeGDNGatingConfig(
            text: t, hasLinearLayers: hasLinearLayers, resolvedNormEps: resolvedNormEps, inv: inv
        ) {
            return existing
        }
        guard hasLinearLayers,
              (family == .qwen4Dense || family == .qwen4MoE || family == .qwen38FlashNext) else {
            return nil
        }
        let defaultGate = (family == .qwen38FlashNext) ? "sigmoid" : (t.hidden_act ?? "silu")
        let gateStr = (t.output_gate_type ?? defaultGate).lowercased()
        try inv(
            gateStr == "sigmoid" || gateStr == "silu" || gateStr == "swish",
            "unsupported output_gate_type '\(gateStr)'"
        )
        return GDNGatingConfig(
            outputNormAct: gateStr == "sigmoid" ? .sigmoid : .silu,
            outputGateScale: 1.0,
            outputNormEps: Float(resolvedNormEps),
            zeroCentered: false
        )
    }
}
