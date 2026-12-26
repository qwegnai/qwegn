// QWCrossModelIndexerConfigTests.swift — Tests compressed-indexer budget decoding
// (candidate_topk vs group_topk * compress_ratio) across non-Hy4.1 configs.

import Foundation
import Testing
@testable import QWCore

@Suite("Cross-Model Indexer Config Decoding")
struct QWCrossModelIndexerConfigTests {

    private func decodeIndexerEnvelope(extra: [String: Any]) throws -> QWModelDescriptor.ResolvedIndexerConfig {
        var json: [String: Any] = [
            "model_type": "deepseek_v3",
            "hidden_size": 256,
            "intermediate_size": 512,
            "vocab_size": 1024,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-6,
            "kv_lora_rank": 64,
            "q_lora_rank": 64,
            "qk_nope_head_dim": 32,
            "qk_rope_head_dim": 16,
            "v_head_dim": 32,
        ]
        for (k, v) in extra { json[k] = v }
        let data = try JSONSerialization.data(withJSONObject: json)
        let text = try JSONDecoder().decode(QWModelDescriptor.ConfigEnvelope.Text.self, from: data)
        return try QWModelDescriptor.validateAndResolveIndexer(text: text) { cond, msg in
            if !cond { throw NSError(domain: "QWCrossModelIndexerConfigTests", code: 1, userInfo: [NSLocalizedDescriptionKey: msg]) }
        }
    }

    @Test("group_topk multiplies by compress_ratio when candidate_topk is absent")
    func testGroupTopKMultipliedByCompressRatio() throws {
        let resolved = try decodeIndexerEnvelope(extra: [
            "compressed_indexer_num_attention_heads": 16,
            "compressed_indexer_head_dim": 64,
            "compressed_indexer_compress_ratio": 4,
            "compressed_indexer_group_topk": 512,
        ])
        #expect(resolved.heads == 16)
        #expect(resolved.headDim == 64)
        #expect(resolved.compressRatio == 4)
        #expect(resolved.budget == 2048)
    }

    @Test("candidate_topk overrides group_topk * compress_ratio when specified")
    func testCandidateTopKOverridesGroupTopK() throws {
        let resolved = try decodeIndexerEnvelope(extra: [
            "compressed_indexer_num_attention_heads": 16,
            "compressed_indexer_head_dim": 64,
            "compressed_indexer_compress_ratio": 4,
            "compressed_indexer_group_topk": 512,
            "compressed_indexer_candidate_topk": 1536,
        ])
        #expect(resolved.budget == 1536)
    }

    @Test("Explicit index_topk takes precedence over compressed_indexer_* keys")
    func testExplicitIndexTopKPrecedence() throws {
        let resolved = try decodeIndexerEnvelope(extra: [
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 1024,
            "compressed_indexer_compress_ratio": 8,
            "compressed_indexer_group_topk": 256,
        ])
        #expect(resolved.heads == 32)
        #expect(resolved.headDim == 128)
        #expect(resolved.compressRatio == 8)
        #expect(resolved.budget == 1024)
    }
}
