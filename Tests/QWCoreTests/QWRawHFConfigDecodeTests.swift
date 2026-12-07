// QWRawHFConfigDecodeTests.swift — Tests raw-HF and qwegn_gym config decoding seams in QWCore.
import Foundation
import XCTest
@testable import QWCore

final class QWRawHFConfigDecodeTests: XCTestCase {
    private var tmpDir: URL!

    override func setUpWithError() throws {
        tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwg-rawhf-cfg-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tmpDir)
    }

    private func makeBailingBaseText(numLayers: Int, groupSize: Int) -> [String: Any] {
        [
            "num_hidden_layers": numLayers,
            "hidden_size": 2560,
            "intermediate_size": 6144,
            "eos_token_id": 156895,
            "first_k_dense_replace": 2,
            "max_position_embeddings": 262144,
            "moe_intermediate_size": 768,
            "num_experts_per_tok": 8,
            "num_attention_heads": 32,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "num_experts": 512,
            "num_key_value_heads": 32,
            "rope_theta": 6_000_000.0,
            "rms_norm_eps": 1e-6,
            "head_dim": 128,
            "vocab_size": 157184,
            "partial_rotary_factor": 0.5,
            "moe_router_enable_expert_bias": true,
            "routed_scaling_factor": 2.5,
            "n_group": 8,
            "topk_group": 4,
            "use_qk_norm": true,
            "score_function": "sigmoid",
            "moe_shared_expert_intermediate_size": 768,
            "layer_group_size": groupSize,
            "use_mla_nope": false,
            "short_conv_kernel_size": 4,
            "gated_attention_proj_granularity_type": "head_wise",
            "no_kda_lora": true,
            "use_kda_lora": false,
            "kda_safe_gate": true,
            "kda_lower_bound": -5.0,
            "norm_topk_prob": true,
        ]
    }

    func testLLMConfigFallbackDecodesBailingVLM() throws {
        let root: [String: Any] = [
            "model_type": "bailing_moe_v3_vl",
            "architectures": ["BailingMoeV3VLForConditionalGeneration"],
            "tie_word_embeddings": false,
            "mrope_section": [8, 12, 12],
            "llm_config": makeBailingBaseText(numLayers: 42, groupSize: 6),
        ]
        let d = try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: root))
        XCTAssertEqual(d.verifyInternalConsistency(), [])
        XCTAssertEqual(d.family, .bailingMoeV3)
        XCTAssertEqual(d.modelType, "bailing_moe_v3_vl")
        XCTAssertEqual(d.fullAttentionLayers, [5, 11, 17, 23, 29, 35, 41])
        XCTAssertEqual(d.fullAttentionInterval, 6)
        XCTAssertNotNil(d.mlaConfig)
        XCTAssertNotNil(d.kdaConfig)
    }

    func testBailingLayerGroupSizeSynthesizesTailFullAttentionLayers() throws {
        let root: [String: Any] = [
            "model_type": "bailing_moe_v3_vl",
            "architectures": ["BailingMoeV3VLForConditionalGeneration"],
            "mrope_section": [8, 12, 12],
            "llm_config": makeBailingBaseText(numLayers: 44, groupSize: 6),
        ]
        let d = try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: root))
        XCTAssertEqual(d.verifyInternalConsistency(), [])
        XCTAssertEqual(d.fullAttentionLayers, [5, 11, 17, 23, 29, 35, 41, 42, 43])
        XCTAssertEqual(d.linearAttentionLayers.count, 35)
        XCTAssertEqual(d.fullAttentionInterval, 0)
    }

    func testGigaChat4YarnMscaleDefaultsToOneWhenMscaleAllDimPositive() throws {
        let cfg: [String: Any] = [
            "architectures": ["GigaChat4ForCausalLM"],
            "model_type": "gigachat4",
            "hidden_size": 2560,
            "intermediate_size": 8192,
            "vocab_size": 128256,
            "num_hidden_layers": 8,
            "full_attention_layers": [3, 7],
            "linear_attention_type": "gated_deltanet",
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "head_dim": 64,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "rms_norm_eps": 1e-6,
            "rope_theta": 100_000.0,
            "max_position_embeddings": 1_048_576,
            "eos_token_id": 2,
            "rope_scaling": [
                "rope_type": "yarn",
                "factor": 32.0,
                "original_max_position_embeddings": 32768,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale_all_dim": 1.0,
            ] as [String: Any],
        ]
        let d = try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: cfg))
        let yarn = try XCTUnwrap(d.yarnRopeConfig)
        XCTAssertEqual(yarn.mscale, 1.0, accuracy: 1e-12)
        XCTAssertEqual(yarn.mscaleAllDim, 1.0, accuracy: 1e-12)
        let (_, amp) = QWModelDescriptor.computeRopeInvFreq(rotaryDim: 64, base: 100_000.0, yarn: yarn)
        XCTAssertEqual(amp, 1.0, accuracy: 1e-6)
    }

    func testCompanionQWPAndPLESourceDirDecodedWithoutPerturbingDigests() throws {
        var base: [String: Any] = [
            "model_type": "qwen3",
            "hidden_size": 1024,
            "intermediate_size": 2816,
            "vocab_size": 32000,
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096,
            "rope_theta": 10000.0,
            "eos_token_id": 2,
        ]
        let dPlain = try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: base))
        XCTAssertNil(dPlain.qwegnCompanionQWP)
        XCTAssertNil(dPlain.qwegnPLESourceDir)

        base["qwegn_companion_qwp"] = "/var/tmp/companion.qwp"
        base["qwegn_ple_source_dir"] = "/var/tmp/ple_shards"
        let dWithPaths = try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: base))
        XCTAssertEqual(dWithPaths.qwegnCompanionQWP, "/var/tmp/companion.qwp")
        XCTAssertEqual(dWithPaths.qwegnPLESourceDir, "/var/tmp/ple_shards")
        XCTAssertEqual(dWithPaths.geometryDigestV2Hex, dPlain.geometryDigestV2Hex)
        XCTAssertEqual(dWithPaths.geometryDigestV3Hex, dPlain.geometryDigestV3Hex)

        let copied = dWithPaths.withResidentExperts(8).withAttentionBias(qkv: true)
        XCTAssertEqual(copied.qwegnCompanionQWP, "/var/tmp/companion.qwp")
        XCTAssertEqual(copied.qwegnPLESourceDir, "/var/tmp/ple_shards")
    }

    func testInkling2SiblingHFQuantConfigResolvesPerLayerExpertSpecs() throws {
        let localLayers = (0..<24).filter { ($0 + 1) % 6 != 0 }
        let root: [String: Any] = [
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "eos_token_id": 200006,
            "model_type": "inkling2_loop",
            "text_config": [
                "model_type": "inkling2_loop_text",
                "model_max_length": 1_048_576,
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "d_rel": 16,
                "rel_extent": 1024,
                "rms_norm_eps": 1e-6,
                "local_layer_ids": localLayers,
                "sconv_kernel_size": 4,
                "sliding_window_size": 1024,
                "n_layers_per_attn_res_block": 6,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "intermediate_size": 1152,
                "loop_config": ["core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": false],
            ] as [String: Any],
        ]
        var nvTensors: [String] = []
        for l in 0..<20 {
            nvTensors.append("model.llm.layers.\(l).mlp.experts.w13_weight")
            nvTensors.append("model.llm.layers.\(l).mlp.experts.w2_weight")
        }
        var mxTensors: [String] = []
        for l in 20..<22 {
            mxTensors.append("model.llm.layers.\(l).mlp.experts.w13_weight")
            mxTensors.append("model.llm.layers.\(l).mlp.experts.w2_weight")
        }
        let hqObj: [String: Any] = [
            "model": [
                "parameter_groups": [
                    ["compute_dtype": "nvfp4", "tensors": nvTensors],
                    ["compute_dtype": "mxfp8", "tensors": mxTensors],
                    ["compute_dtype": "bfloat16", "tensors": [
                        "model.llm.layers.22.mlp.experts.w13_weight",
                        "model.llm.layers.22.mlp.experts.w2_weight",
                    ]],
                ],
            ],
        ]
        let hqURL = tmpDir.appendingPathComponent("hf_quant_config.json")
        try JSONSerialization.data(withJSONObject: hqObj).write(to: hqURL)

        let rawDesc = try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: root))
        XCTAssertEqual(rawDesc.inkling2Config?.expertModesCount(numLayers: 24).bf16, 24)

        let resolved = try rawDesc.withInkling2HFQuantConfig(in: tmpDir)
        let ink = try XCTUnwrap(resolved.inkling2Config)
        let counts = ink.expertModesCount(numLayers: 24)
        XCTAssertEqual(counts.nvfp4, 20)
        XCTAssertEqual(counts.mxfp8, 2)
        XCTAssertEqual(counts.bf16, 2)
        XCTAssertEqual(ink.expertProjSpec(layer: 0, projection: "gate_proj"),
                       .init(mode: .nvfp4, bits: 4, groupSize: 16))
        XCTAssertEqual(ink.expertProjSpec(layer: 21, projection: "down_proj"),
                       .init(mode: .mxfp8, bits: 8, groupSize: 32))
        XCTAssertEqual(ink.expertProjSpec(layer: 23, projection: "up_proj"),
                       .init(mode: .bf16, bits: 16, groupSize: 1))
    }

    func testHCAConfigExposesPerLayerCompressRatio() {
        let hca = QWModelDescriptor.HCAConfig(
            compressRatios: [0, 64, 128, 0],
            defaultCompressRatio: 64,
            qHeads: 32
        )
        XCTAssertEqual(hca.compressRatio(forLayer: 1), 64)
        XCTAssertEqual(hca.compressRatio(forLayer: 2), 128)
        XCTAssertEqual(hca.compressRatio(forLayer: 0), 64)
        XCTAssertEqual(hca.compressRatio(forLayer: 99), 64)
    }
}
