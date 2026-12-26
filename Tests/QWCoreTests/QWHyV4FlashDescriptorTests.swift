// QWHyV4FlashDescriptorTests.swift — Config decode and capability tests for hy_v4_flash + DFly2.1.
import Foundation
import XCTest
@testable import QWCore

final class QWHyV4FlashDescriptorTests: XCTestCase {
    private func decodeJSON(_ obj: [String: Any]) throws -> QWModelDescriptor {
        try QWModelDescriptor.decode(configJSON: try JSONSerialization.data(withJSONObject: obj))
    }

    func testHyV4FlashConfigDecodeAndPinning() throws {
        let layerTypes = ["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention", "sliding_attention"]
        let mlpTypes = ["dense", "sparse", "sparse", "sparse"]
        let cfg: [String: Any] = [
            "architectures": ["HYV4FlashForConditionalGeneration"],
            "model_type": "hy_v4_flash",
            "image_start_token_id": 120118, "image_end_token_id": 120119,
            "image_token_id": 120120, "image_newline_token_id": 120121,
            "spatial_merge_size": 2,
            "text_config": [
                "architectures": ["HYV4FlashForCausalLM"],
                "model_type": "hy_v4_flash",
                "bos_token_id": 120000, "eos_token_id": 120025, "pad_token_id": 120002,
                "vocab_size": 120832, "hidden_size": 3072, "intermediate_size": 13824,
                "num_hidden_layers": 4, "layer_types": layerTypes, "mlp_layer_types": mlpTypes,
                "first_k_dense_replace": 1,
                "num_attention_heads": 32, "num_key_value_heads": 32, "swa_num_attention_heads": 64,
                "head_dim": 64, "qk_head_dim": 256, "qk_nope_head_dim": 192,
                "qk_rope_head_dim": 64, "v_head_dim": 256,
                "kv_lora_rank": 512, "q_lora_rank": 1024,
                "sliding_window": 512, "rms_norm_eps": 1e-5, "max_position_embeddings": 1048576,
                "gated_mla": true, "gating_type": "elementwise", "learnable_sink": true,
                "sandwich_norm": true, "use_mla": true, "use_dsa": true,
                "use_compressed_indexer": true,
                "compressed_indexer_num_attention_heads": 16,
                "compressed_indexer_head_dim": 128,
                "compressed_indexer_group_topk": 512,
                "compressed_indexer_compress_ratio": 4,
                "index_n_heads": 16, "index_head_dim": 128, "index_topk": 2048,
                "rope_parameters": [
                    "deepseek_sparse_attention": ["rope_theta": 10000000, "mrope_interleaved": true, "mrope_section": [12, 10, 10], "rope_type": "default"],
                    "sliding_attention": ["rope_theta": 10000, "mrope_interleaved": true, "mrope_section": [12, 10, 10], "rope_type": "default"],
                ],
                "n_routed_experts": 512, "n_shared_experts": 1, "num_experts_per_tok": 16,
                "moe_intermediate_size": 1536, "routed_expert_hidden_size": 1536,
                "moe_router_use_sigmoid": true, "moe_router_enable_expert_bias": true,
                "routed_scaling_factor": 3.998, "norm_topk_prob": true, "swiglu_limit": 10.0,
                "enable_ihc": true, "hc_mult": 4, "hc_eps": 1e-6, "hc_magnitude": 2.0,
                "engram_layer_ids": [2, 4], "engram_vocab_size": [10312000, 10312000],
                "engram_n_embed_per_ngram": 768, "engram_n_head_per_ngram": 8,
                "engram_max_ngram_size": 3, "engram_pad_id": 120002,
                "engram_compressed_vocab_size": 92620, "engram_seed": 0,
                "engram_layer_head_vocab_sizes": ["2": [[100, 101], [102, 103]], "4": [[104, 105], [106, 107]]],
            ] as [String: Any],
            "vision_config": [
                "model_type": "hy_v4_flash", "hidden_size": 1152, "intermediate_size": 4304,
                "num_hidden_layers": 27, "num_attention_heads": 16, "num_key_value_heads": 16,
                "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 1,
                "out_hidden_size": 3072, "rms_norm_eps": 1e-5, "rope_2d_theta": 10000.0,
            ] as [String: Any],
            "dfly_num_hidden_layers": 5, "dfly_intermediate_size": 9216,
            "dfly_block_size": 8, "dfly_mask_token_id": 120009,
            "dfly_target_kv_layers": [0, 1, 2, 3, 3],
            "dfly_target_index_layer": [0, 1, 2, 3, 3],
            "dfly_target_index_topk": 2048, "dfly_mtp_fusion": "fuse012",
            "dfly_use_mtp_fuse012": true, "dfly_has_own_lm_head": true,
            "dfly_sample_from_anchor": true, "dfly_attn_causal": true,
            "dfly_attn_post_proj_norm": true, "dfly_enable_logit_correction": true,
            "dfly_logit_correction_rank": 128, "dfly_logit_correction_intermediate_size": 3072,
            "dfly_logit_correction_num_slots": 7, "dfly_enable_confidence_head": true,
            "dfly_confidence_head_with_lc": true, "dfly_rms_norm_eps": 1e-5,
        ]
        let d = try decodeJSON(cfg)
        XCTAssertEqual(d.family, .hyV4Flash)
        XCTAssertNil(d.pleLayerIds)
        XCTAssertEqual(d.maxSpeculativeDrafts, 7)
        XCTAssertEqual(d.moeLatentSize, 1536)
        let eng = try XCTUnwrap(d.engramConfig)
        XCTAssertEqual(eng.variant, .hyV4Flash)
        XCTAssertEqual(eng.layerIds, [1, 3])
        XCTAssertEqual(eng.compressedVocabSize, 92620)
        XCTAssertEqual(eng.headDim, 96)
        let mhc = try XCTUnwrap(d.mhcConfig)
        XCTAssertTrue(mhc.fixedIdentity)
        XCTAssertEqual(mhc.iterations, 0)
        XCTAssertEqual(mhc.postScale, 2.0)
        XCTAssertTrue(mhc.hasExitHead)
        XCTAssertFalse(mhc.additiveEps)
        XCTAssertEqual(mhc.controlFloatsPerRow, 20)
        let mla = try XCTUnwrap(d.mlaConfig)
        XCTAssertEqual(mla.swaQHeads, 64)
        XCTAssertEqual(mla.swaRopeTheta, 10000)
        XCTAssertTrue(mla.hasPostProjNorm)
        XCTAssertEqual(mla.keyCompressorKind, .gatedSoftmaxFP32)
        XCTAssertEqual(d.moeRoutingConfig?.routerBiasSpace, "prob")
        let dfly = try XCTUnwrap(d.dflyConfig)
        XCTAssertEqual(dfly.numLayers, 5)
        XCTAssertEqual(dfly.intermediateSize, 9216)
        XCTAssertEqual(dfly.maskTokenId, 120009)
        XCTAssertEqual(dfly.blockSize, 8)
        XCTAssertTrue(dfly.useMTPFuse012)
        XCTAssertTrue(dfly.enableLogitCorrection)
        XCTAssertTrue(dfly.enableConfidenceHead)
        XCTAssertEqual(d.visionTowerConfig?.patchEmbedKind, .hyV4SigLIP2)
        XCTAssertEqual(d.indexerBudget, 2048)
        XCTAssertEqual(d.indexerCompressRatio, 4)
        XCTAssertTrue(d.verifyInternalConsistency().isEmpty)
    }

    func testHyV4FlashCandidateTopKAndGroupExpansionBudget() throws {
        var base: [String: Any] = [
            "model_type": "hy_v4_flash",
            "bos_token_id": 120000, "eos_token_id": 120025, "pad_token_id": 120002,
            "vocab_size": 120832, "hidden_size": 3072, "intermediate_size": 13824,
            "num_hidden_layers": 2,
            "layer_types": ["deepseek_sparse_attention", "sliding_attention"],
            "mlp_layer_types": ["dense", "sparse"],
            "num_attention_heads": 32, "num_key_value_heads": 32, "swa_num_attention_heads": 64,
            "head_dim": 64, "qk_head_dim": 256, "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64, "v_head_dim": 256,
            "kv_lora_rank": 512, "q_lora_rank": 1024,
            "sliding_window": 512, "rms_norm_eps": 1e-5, "max_position_embeddings": 1048576,
            "gated_mla": true, "learnable_sink": true, "sandwich_norm": true,
            "use_mla": true, "use_dsa": true, "use_compressed_indexer": true,
            "compressed_indexer_num_attention_heads": 16,
            "compressed_indexer_head_dim": 128,
            "compressed_indexer_group_topk": 512,
            "compressed_indexer_compress_ratio": 4,
            "n_routed_experts": 8, "n_shared_experts": 1, "num_experts_per_tok": 2,
            "moe_intermediate_size": 64, "routed_expert_hidden_size": 64,
            "rope_parameters": [
                "deepseek_sparse_attention": ["rope_theta": 10000000, "rope_type": "default"],
                "sliding_attention": ["rope_theta": 10000, "rope_type": "default"],
            ],
        ]
        XCTAssertEqual(try decodeJSON(base).indexerBudget, 2048)
        base["compressed_indexer_candidate_topk"] = 1024
        XCTAssertEqual(try decodeJSON(base).indexerBudget, 1024)
    }
}
