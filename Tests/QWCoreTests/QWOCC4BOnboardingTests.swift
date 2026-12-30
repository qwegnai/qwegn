// QWOCC4BOnboardingTests.swift — Descriptor & geometry digest parity for occ-ai/OCC-4B.
import XCTest
@testable import QWCore

final class QWOCC4BOnboardingTests: XCTestCase {
    private static let occ4bConfigJSON = """
    {
      "architectures": ["Qwen3_5ForConditionalGeneration"],
      "image_token_id": 248056,
      "model_type": "qwen3_5",
      "text_config": {
        "attention_bias": false,
        "attention_dropout": 0.0,
        "attn_output_gate": true,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": 2560,
        "initializer_range": 0.02,
        "intermediate_size": 9216,
        "layer_types": [
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention",
          "linear_attention", "linear_attention", "linear_attention", "full_attention"
        ],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "max_position_embeddings": 262144,
        "mlp_only_layers": [],
        "model_type": "qwen3_5_text",
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": false,
        "num_attention_heads": 16,
        "num_hidden_layers": 32,
        "num_key_value_heads": 4,
        "rms_norm_eps": 1e-06,
        "tie_word_embeddings": true,
        "use_cache": true,
        "vocab_size": 248320,
        "mamba_ssm_dtype": "float32",
        "rope_parameters": {
          "mrope_interleaved": true,
          "mrope_section": [11, 11, 10],
          "rope_type": "default",
          "rope_theta": 10000000,
          "partial_rotary_factor": 0.25
        }
      },
      "tie_word_embeddings": true,
      "video_token_id": 248057,
      "vision_config": {
        "deepstack_visual_indexes": [],
        "depth": 24,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1024,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4096,
        "model_type": "qwen3_5",
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": 2560,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2
      },
      "vision_end_token_id": 248054,
      "vision_start_token_id": 248053
    }
    """

    func testDecodeOCC4BGeometryAndDigest() throws {
        let data = Data(Self.occ4bConfigJSON.utf8)
        let d = try QWModelDescriptor.decode(configJSON: data)
        XCTAssertEqual(d.family, .qwen38Dense)
        XCTAssertEqual(d.role, .multimodalConditionalLM)
        XCTAssertEqual(d.capabilities, [.vision, .mtp])
        XCTAssertEqual(d.hidden, 2560)
        XCTAssertEqual(d.denseIntermediate, 9216)
        XCTAssertEqual(d.numLayers, 32)
        XCTAssertEqual(d.qHeads, 16)
        XCTAssertEqual(d.kvHeads, 4)
        XCTAssertEqual(d.headDim, 256)
        XCTAssertTrue(d.attnOutputGate)
        XCTAssertEqual(d.partialRotaryFactor, 0.25, accuracy: 1e-12)
        XCTAssertEqual(d.ropeTheta, 10_000_000.0, accuracy: 1e-6)
        XCTAssertEqual(d.gdnQKHeads, 16)
        XCTAssertEqual(d.gdnVHeads, 32)
        XCTAssertEqual(d.gdnHeadDim, 128)
        XCTAssertEqual(d.gdnConvKernel, 4)
        XCTAssertTrue(d.tieWordEmbeddings)
        XCTAssertEqual(d.mtpLayers, 1)
        XCTAssertFalse(d.mtpUseDedicatedEmbeddings)
        XCTAssertEqual(d.eosTokenId, 248044)
        XCTAssertEqual(d.maxPositionEmbeddings, 262144)
        XCTAssertEqual(d.vocab, 248320)
        XCTAssertEqual(d.visDepth, 24)
        XCTAssertEqual(d.visHidden, 1024)
        XCTAssertEqual(d.visHeads, 16)
        XCTAssertEqual(d.visIntermediate, 4096)
        XCTAssertEqual(d.visPosEmbeds, 2304)
        XCTAssertEqual(d.visOut, 2560)
        XCTAssertEqual(d.visPatch, 16)
        XCTAssertEqual(d.visTemporal, 2)
        XCTAssertEqual(d.visMerge, 2)
        XCTAssertEqual(
            d.geometryDigestV2Hex,
            "41dd98cc9561e7151cbfa15a25f1ce3fbef6a799f20958287a0320b9c1d594a0"
        )
    }
}
