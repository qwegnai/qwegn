// QWModelDescriptorWave2Tests.swift — Tests for Wave 2 QWCore descriptor fixes.
import Foundation
import XCTest
@testable import QWCore

final class QWModelDescriptorWave2Tests: XCTestCase {
    func testWithVisionNormalizationPreservesProjectorNormEps() throws {
        let cfg: [String: Any] = [
            "model_type": "qwen3_5",
            "projector_layer_norm_eps": 1e-5,
            "text_config": [
                "model_type": "qwen3_5_text",
                "hidden_size": 256, "num_hidden_layers": 2,
                "layer_types": ["full_attention", "full_attention"],
                "partial_rotary_factor": 1.0, "rope_theta": 10000.0,
                "num_attention_heads": 4, "num_key_value_heads": 2,
                "head_dim": 64, "intermediate_size": 512,
                "max_position_embeddings": 1024, "rms_norm_eps": 1e-6,
                "vocab_size": 128, "eos_token_id": 2,
            ],
            "vision_config": [
                "depth": 2, "hidden_size": 128, "num_heads": 4,
                "intermediate_size": 256, "patch_size": 14,
                "temporal_patch_size": 2, "spatial_merge_size": 2,
                "num_position_embeddings": 64, "out_hidden_size": 256,
            ],
        ]
        let desc = try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: cfg))
        let vt0 = try XCTUnwrap(desc.visionTowerConfig)
        let customVT = QWModelDescriptor.VisionTowerConfig(
            depth: vt0.depth, hidden: vt0.hidden, heads: vt0.heads, intermediate: vt0.intermediate,
            patch: vt0.patch, temporal: vt0.temporal, merge: vt0.merge, numPosEmbeds: vt0.numPosEmbeds,
            outDim: vt0.outDim, mergerIntermediateDim: vt0.mergerIntermediateDim,
            projectorBias: vt0.projectorBias, normEps: vt0.normEps, ropeTheta: vt0.ropeTheta,
            mropeLayout: vt0.mropeLayout, patchEmbedKind: vt0.patchEmbedKind,
            imageMean: [0.5, 0.5, 0.5], imageStd: [0.5, 0.5, 0.5],
            disableInternalMergerProj: vt0.disableInternalMergerProj,
            kvHeads: vt0.kvHeads, layerTypes: vt0.layerTypes,
            convKernelSize: vt0.convKernelSize, projectorNormEps: 2.5e-5
        )
        var copy = desc
        copy.visionTowerConfig = customVT
        let updated = copy.withVisionNormalization(mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225])
        XCTAssertEqual(updated.visionTowerConfig?.projectorNormEps ?? 0, 2.5e-5, accuracy: 1e-9)
        XCTAssertEqual(updated.visionTowerConfig?.imageMean, [0.485, 0.456, 0.406])
        XCTAssertEqual(updated.visionTowerConfig?.imageStd, [0.229, 0.224, 0.225])
    }

    func testIndexerRopeInterleaveDoesNotLeakIntoTrunkRopeInterleave() throws {
        let cfg: [String: Any] = [
            "model_type": "qwen3_5_text",
            "hidden_size": 256, "num_hidden_layers": 2,
            "layer_types": ["full_attention", "full_attention"],
            "partial_rotary_factor": 1.0, "rope_theta": 10000.0,
            "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 64, "intermediate_size": 512,
            "max_position_embeddings": 1024, "rms_norm_eps": 1e-6,
            "vocab_size": 128, "eos_token_id": 2,
            "indexer_rope_interleave": true,
        ]
        let desc = try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: cfg))
        XCTAssertTrue(desc.indexerRopeInterleave)
        XCTAssertFalse(desc.ropeInterleave)
    }
}
