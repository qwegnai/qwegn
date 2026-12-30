// QWMoECostDraftPolicyTests.swift — Unit tests for QWMoECostDraftPolicy
// and QWDFlashDrafter.readDraftTop1Probabilities.
import Darwin
import Foundation
import Metal
import XCTest
@testable import QWMTP
import QWAlloc
import QWCore
import QWGEMM
import QWHAL

final class QWMoECostDraftPolicyTests: XCTestCase {
    private func decodeGeometry(_ obj: [String: Any]) throws -> QWModelGeometry {
        let data = try JSONSerialization.data(withJSONObject: obj)
        return QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: data))
    }

    private func makeDenseGeometry(numLayers: Int = 16) throws -> QWModelGeometry {
        try decodeGeometry([
            "model_type": "qwen3",
            "hidden_size": 2048,
            "vocab_size": 151_936,
            "intermediate_size": 6144,
            "num_hidden_layers": numLayers,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "max_position_embeddings": 32_768,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10_000.0,
            "eos_token_id": 2,
        ])
    }

    private func makeFlashNextGeometry(numLayers: Int = 48) throws -> QWModelGeometry {
        var text: [String: Any] = [
            "model_type": "qwen4_exp_text",
            "hidden_size": 2560,
            "vocab_size": 248_320,
            "num_hidden_layers": numLayers,
            "full_attention_interval": 4,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 262_144,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000_000.0,
            "output_gate_type": "sigmoid",
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "eos_token_id": 248_044,
        ]
        text["layer_types"] = (0..<numLayers).map { ($0 + 1) % 4 == 0 ? "full_attention" : "linear_attention" }
        return try decodeGeometry(["model_type": "qwen4_exp", "text_config": text])
    }

    private func makeGigaChat4MoEGeometry(
        numExperts: Int = 128,
        expertsPerTok: Int? = 8,
        moeIntermediate: Int = 1024
    ) throws -> QWModelGeometry {
        var cfg: [String: Any] = [
            "architectures": ["GigaChat4ForCausalLM"],
            "model_type": "gigachat4",
            "hidden_size": 2560,
            "intermediate_size": 8192,
            "vocab_size": 128_256,
            "num_hidden_layers": 16,
            "full_attention_layers": [3, 7, 11, 15],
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
            "n_routed_experts": numExperts,
            "moe_intermediate_size": moeIntermediate,
            "first_k_dense_replace": 1,
            "rms_norm_eps": 1e-6,
            "rope_theta": 100_000.0,
            "max_position_embeddings": 131_072,
            "eos_token_id": 2,
        ]
        if let expertsPerTok {
            cfg["num_experts_per_tok"] = expertsPerTok
        }
        return try decodeGeometry(cfg)
    }

    private func makeInkling2Geometry() throws -> QWModelGeometry {
        try decodeGeometry([
            "model_type": "inkling2_loop",
            "eos_token_id": 2,
            "text_config": [
                "model_type": "inkling2_loop_text",
                "hidden_size": 1024,
                "vocab_size": 65_536,
                "intermediate_size": 3072,
                "moe_intermediate_size": 768,
                "num_hidden_layers": 8,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "model_max_length": 32_768,
                "rms_norm_eps": 1e-6,
                "local_layer_ids": [0, 1, 4, 5],
                "sliding_window_size": 256,
                "sconv_kernel_size": 4,
                "n_layers_per_attn_res_block": 2,
                "n_routed_experts": 64,
                "num_experts_per_tok": 6,
                "loop_config": [
                    "core_start": 2,
                    "core_end": 6,
                    "num_passes": 3,
                    "gate_rank": 16,
                ],
            ] as [String: Any],
        ])
    }

    func testDenseAndInvalidSparsityGuardsAreExactNoOps() throws {
        let dense = QWMoECostDraftPolicy(geometry: try makeDenseGeometry(), fixedWindow: false)
        XCTAssertFalse(dense.isApplicable)
        XCTAssertEqual(dense.expertBytesPerUnique, 0.0)
        XCTAssertEqual(dense.expectedUniqueExperts(verifyRows: 8), 0.0)
        let lowProbs: [Float] = [0.90, 0.10, 0.05, 0.05, 0.05]
        XCTAssertEqual(dense.optimalDraftCount(draftProbs: lowProbs), lowProbs.count)

        let zeroKGeo = try makeGigaChat4MoEGeometry(numExperts: 64, expertsPerTok: nil, moeIntermediate: 512)
        XCTAssertEqual(zeroKGeo.numExperts, 64)
        XCTAssertEqual(zeroKGeo.expertsPerTok, 0)
        let zeroKPolicy = QWMoECostDraftPolicy(geometry: zeroKGeo, fixedWindow: false)
        XCTAssertFalse(zeroKPolicy.isApplicable)
        XCTAssertEqual(zeroKPolicy.expectedUniqueExperts(verifyRows: 4), 0.0)
        XCTAssertEqual(zeroKPolicy.optimalDraftCount(draftProbs: lowProbs), lowProbs.count)

        let equalKEGeo = try makeGigaChat4MoEGeometry(numExperts: 8, expertsPerTok: 8, moeIntermediate: 512)
        let equalKEPolicy = QWMoECostDraftPolicy(geometry: equalKEGeo, fixedWindow: false)
        XCTAssertFalse(equalKEPolicy.isApplicable)
        XCTAssertEqual(equalKEPolicy.optimalDraftCount(draftProbs: lowProbs), lowProbs.count)
    }

    func testFixedWindowAndEnvKillSwitchDisablePolicy() throws {
        let prev = getenv("QWG_MOE_COST_TRUNC").map { String(cString: $0) }
        defer {
            if let prev { setenv("QWG_MOE_COST_TRUNC", prev, 1) } else { unsetenv("QWG_MOE_COST_TRUNC") }
        }
        unsetenv("QWG_MOE_COST_TRUNC")

        let flash = try makeFlashNextGeometry()
        let fixedOff = QWMoECostDraftPolicy(geometry: flash, fixedWindow: true)
        XCTAssertFalse(fixedOff.isApplicable)
        let lowProbs: [Float] = [0.92, 0.90, 0.10, 0.05, 0.05, 0.05, 0.05]
        XCTAssertEqual(fixedOff.optimalDraftCount(draftProbs: lowProbs), lowProbs.count)

        setenv("QWG_MOE_COST_TRUNC", "0", 1)
        XCTAssertTrue(QWMoECostDraftPolicy.isEnvDisabled)
        let envOff = QWMoECostDraftPolicy(geometry: flash, fixedWindow: false)
        XCTAssertFalse(envOff.isApplicable)
        XCTAssertEqual(envOff.optimalDraftCount(draftProbs: lowProbs), lowProbs.count)
    }

    func testSparseMoEArchitecturesAndEffectiveLayerVisits() throws {
        let flash = QWMoECostDraftPolicy(geometry: try makeFlashNextGeometry(), fixedWindow: false)
        XCTAssertTrue(flash.isApplicable)
        XCTAssertGreaterThan(flash.denseBytesPerStep, 0.0)
        XCTAssertGreaterThan(flash.expertBytesPerUnique, 0.0)

        let giga = QWMoECostDraftPolicy(geometry: try makeGigaChat4MoEGeometry(), fixedWindow: false)
        XCTAssertTrue(giga.isApplicable)
        XCTAssertGreaterThan(giga.denseBytesPerStep, 0.0)
        XCTAssertGreaterThan(giga.expertBytesPerUnique, 0.0)

        let inkGeo = try makeInkling2Geometry()
        let fullInk = QWMoECostDraftPolicy(geometry: inkGeo, fixedWindow: false)
        let halfInk = QWMoECostDraftPolicy(
            geometry: inkGeo,
            effectiveLayerVisits: inkGeo.executionPlan.count / 2,
            fixedWindow: false
        )
        XCTAssertTrue(fullInk.isApplicable)
        XCTAssertTrue(halfInk.isApplicable)
        XCTAssertLessThan(halfInk.expertBytesPerUnique, fullInk.expertBytesPerUnique)
        XCTAssertLessThan(halfInk.denseBytesPerStep, fullInk.denseBytesPerStep)
    }

    func testRoutingCorrelationDampingAndEnvOverride() throws {
        let prev = getenv("QWG_MOE_COST_RHO").map { String(cString: $0) }
        defer {
            if let prev { setenv("QWG_MOE_COST_RHO", prev, 1) } else { unsetenv("QWG_MOE_COST_RHO") }
        }
        unsetenv("QWG_MOE_COST_RHO")
        XCTAssertEqual(QWMoECostDraftPolicy.defaultRoutingCorrelation, 0.55, accuracy: 1e-9)

        setenv("QWG_MOE_COST_RHO", "0.85", 1)
        XCTAssertEqual(QWMoECostDraftPolicy.defaultRoutingCorrelation, 0.85, accuracy: 1e-9)

        setenv("QWG_MOE_COST_RHO", "0.0", 1)
        XCTAssertEqual(QWMoECostDraftPolicy.defaultRoutingCorrelation, 0.55, accuracy: 1e-9)

        setenv("QWG_MOE_COST_RHO", "1.5", 1)
        XCTAssertEqual(QWMoECostDraftPolicy.defaultRoutingCorrelation, 0.55, accuracy: 1e-9)

        let flashGeo = try makeFlashNextGeometry()
        let damped = QWMoECostDraftPolicy(geometry: flashGeo, routingCorrelation: 0.5, fixedWindow: false)
        let iid = QWMoECostDraftPolicy(geometry: flashGeo, routingCorrelation: 1.0, fixedWindow: false)
        XCTAssertEqual(damped.expectedUniqueExperts(verifyRows: 1), Double(flashGeo.expertsPerTok), accuracy: 1e-9)
        XCTAssertEqual(iid.expectedUniqueExperts(verifyRows: 1), Double(flashGeo.expertsPerTok), accuracy: 1e-9)
        XCTAssertLessThan(damped.expectedUniqueExperts(verifyRows: 8), iid.expectedUniqueExperts(verifyRows: 8))
        XCTAssertLessThan(damped.verifyCostBytes(verifyRows: 8), iid.verifyCostBytes(verifyRows: 8))
    }

    func testTruncationVsFullRetentionOnSparseMoE() throws {
        let policy = QWMoECostDraftPolicy(
            geometry: try makeFlashNextGeometry(),
            routingCorrelation: 0.55,
            envDisabled: false,
            fixedWindow: false
        )
        XCTAssertEqual(policy.optimalDraftCount(draftProbs: []), 0)

        let lowTail: [Float] = [0.95, 0.92, 0.90, 0.12, 0.05, 0.05, 0.05]
        let trunc = policy.optimalDraftCount(draftProbs: lowTail)
        XCTAssertGreaterThanOrEqual(trunc, 1)
        XCTAssertLessThan(trunc, lowTail.count)

        let highAll: [Float] = [0.97, 0.97, 0.96, 0.96, 0.95, 0.95, 0.95]
        XCTAssertEqual(policy.optimalDraftCount(draftProbs: highAll), highAll.count)

        let terrible: [Float] = [0.02, 0.01]
        XCTAssertEqual(policy.optimalDraftCount(draftProbs: terrible, minDrafts: 0), 0)
    }

    func testTop1ProbabilityFromTopKLogits() {
        let empty: [Float] = [1.0]
        empty.withUnsafeBufferPointer { buf in
            XCTAssertEqual(QWMoECostDraftPolicy.top1ProbabilityFromTopKLogits(buf.baseAddress!, count: 0), 0.5)
        }

        let allBad: [Float] = [.nan, .infinity, -.infinity]
        allBad.withUnsafeBufferPointer { buf in
            XCTAssertEqual(QWMoECostDraftPolicy.top1ProbabilityFromTopKLogits(buf.baseAddress!, count: allBad.count), 0.5)
        }

        let peaked: [Float] = [10.0, 0.0, 0.0, 0.0]
        let flat: [Float] = [1.0, 1.0, 1.0, 1.0]
        let pPeaked = peaked.withUnsafeBufferPointer {
            QWMoECostDraftPolicy.top1ProbabilityFromTopKLogits($0.baseAddress!, count: peaked.count)
        }
        let pFlat = flat.withUnsafeBufferPointer {
            QWMoECostDraftPolicy.top1ProbabilityFromTopKLogits($0.baseAddress!, count: flat.count)
        }
        XCTAssertGreaterThan(pPeaked, pFlat)
        XCTAssertGreaterThanOrEqual(pFlat, 0.01)
        XCTAssertLessThanOrEqual(pPeaked, 0.99)

        let huge: [Float] = [100.0, 0.0, 0.0, 0.0]
        let capped = huge.withUnsafeBufferPointer {
            QWMoECostDraftPolicy.top1ProbabilityFromTopKLogits($0.baseAddress!, count: huge.count, softcap: 1.5)
        }
        let uncapped = huge.withUnsafeBufferPointer {
            QWMoECostDraftPolicy.top1ProbabilityFromTopKLogits($0.baseAddress!, count: huge.count, softcap: 0.0)
        }
        XCTAssertLessThan(capped, uncapped)

        let mixedNonFinite: [Float] = [.nan, 5.0, .infinity, 1.0]
        let pMixed = mixedNonFinite.withUnsafeBufferPointer {
            QWMoECostDraftPolicy.top1ProbabilityFromTopKLogits($0.baseAddress!, count: mixedNonFinite.count)
        }
        XCTAssertGreaterThan(pMixed, 0.85)
    }

    func testObserveAndResetCalibration() throws {
        var policy = QWMoECostDraftPolicy(geometry: try makeFlashNextGeometry(), fixedWindow: false)
        XCTAssertEqual(policy.confidenceCalibration, 1.0, accuracy: 1e-9)

        policy.observe(draftProbs: [0.90, 0.85], verifiedDrafts: 2, accepted: 0)
        XCTAssertLessThan(policy.confidenceCalibration, 1.0)

        policy.reset()
        XCTAssertEqual(policy.confidenceCalibration, 1.0, accuracy: 1e-9)

        policy.observe(draftProbs: [0.40, 0.40], verifiedDrafts: 2, accepted: 2)
        XCTAssertGreaterThan(policy.confidenceCalibration, 1.0)
    }

    func testNonNaxDenseChunkingCliffAndColdResidencyStability() throws {
        let fullGeo = try makeFlashNextGeometry()
        let coldGeo = fullGeo.withResidentExperts(96)
        let fullPolicy = QWMoECostDraftPolicy(geometry: fullGeo, fixedWindow: false)
        let coldPolicy = QWMoECostDraftPolicy(geometry: coldGeo, fixedWindow: false)
        XCTAssertEqual(coldPolicy.expertBytesPerUnique, fullPolicy.expertBytesPerUnique, accuracy: 1e-9)

        // Non-NAX dense v4 4-row chunking cliff increases verify cost sharply at rows=5 vs rows=4,
        // while NAX (denseMaxPairRows=16) stays smooth across rows=1...8.
        let c4NonNax = fullPolicy.verifyCostBytes(verifyRows: 4, denseMaxPairRows: 4)
        let c5NonNax = fullPolicy.verifyCostBytes(verifyRows: 5, denseMaxPairRows: 4)
        let c4Nax = fullPolicy.verifyCostBytes(verifyRows: 4, denseMaxPairRows: 16)
        let c5Nax = fullPolicy.verifyCostBytes(verifyRows: 5, denseMaxPairRows: 16)
        XCTAssertEqual(c4NonNax, c4Nax, accuracy: 1e-9)
        XCTAssertGreaterThan(c5NonNax - c4NonNax, (c5Nax - c4Nax) * 2.0)

        let moderateTail: [Float] = [0.92, 0.88, 0.85, 0.55, 0.50, 0.45, 0.40]
        let kNonNax = fullPolicy.optimalDraftCount(draftProbs: moderateTail, denseMaxPairRows: 4)
        let kNax = fullPolicy.optimalDraftCount(draftProbs: moderateTail, denseMaxPairRows: 16)
        XCTAssertLessThanOrEqual(kNonNax, 3)
        XCTAssertGreaterThanOrEqual(kNax, kNonNax)

        // M3 Pro/Max gpr96Pro (denseMaxPairRows=2) sees its chunking step at rows=3 vs rows=2.
        let c2Gpr96 = fullPolicy.verifyCostBytes(verifyRows: 2, denseMaxPairRows: 2)
        let c3Gpr96 = fullPolicy.verifyCostBytes(verifyRows: 3, denseMaxPairRows: 2)
        XCTAssertGreaterThan(c3Gpr96 - c2Gpr96, (c5Nax - c4Nax) * 2.0)
    }

    func testLongContextQSACostModelAndPairwiseSharedPreference() throws {
        var text: [String: Any] = [
            "model_type": "qwen4_exp_text",
            "hidden_size": 2048,
            "vocab_size": 248_320,
            "num_hidden_layers": 40,
            "full_attention_interval": 4,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 1_048_576,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000_000.0,
            "output_gate_type": "sigmoid",
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "eos_token_id": 248_044,
        ]
        text["layer_types"] = (0..<40).map { ($0 + 1) % 4 == 0 ? "full_attention" : "linear_attention" }
        let geo = try decodeGeometry(["model_type": "qwen4_exp", "text_config": text])
        let policy = QWMoECostDraftPolicy(geometry: geo, routingCorrelation: 0.55, envDisabled: false, fixedWindow: false)
        XCTAssertTrue(policy.hasQSAIndexer)
        XCTAssertTrue(policy.qsaPairwiseCapable)

        // Short context (<= 2048) is an exact no-op.
        XCTAssertEqual(
            policy.verifyCostBytes(verifyRows: 4, contextPosition: 2048, kvBytesPerElem: 0.5, qsaPairwiseShared: true),
            policy.verifyCostBytes(verifyRows: 4),
            accuracy: 1e-9
        )

        // Pairwise G=2 shared-KV strictly reduces verify cost vs unshared at 524K.
        let unshared8 = policy.verifyCostBytes(verifyRows: 8, contextPosition: 524_288, kvBytesPerElem: 0.5, qsaPairwiseShared: false)
        let shared8 = policy.verifyCostBytes(verifyRows: 8, contextPosition: 524_288, kvBytesPerElem: 0.5, qsaPairwiseShared: true)
        XCTAssertLessThan(shared8, unshared8)

        // Even row completion (M=3->4) has lower marginal cost than opening a new pair (M=2->3).
        let c2 = policy.verifyCostBytes(verifyRows: 2, contextPosition: 524_288, kvBytesPerElem: 0.5, qsaPairwiseShared: true)
        let c3 = policy.verifyCostBytes(verifyRows: 3, contextPosition: 524_288, kvBytesPerElem: 0.5, qsaPairwiseShared: true)
        let c4 = policy.verifyCostBytes(verifyRows: 4, contextPosition: 524_288, kvBytesPerElem: 0.5, qsaPairwiseShared: true)
        XCTAssertLessThan(c4 - c3, c3 - c2)

        // Amortized selector overhead at 1M favors keeping >= as many drafts as at 0 context on moderate probabilities.
        let modProbs: [Float] = [0.85, 0.72, 0.62, 0.48, 0.35, 0.25, 0.15]
        let kShort = policy.optimalDraftCount(draftProbs: modProbs, minDrafts: 1, contextPosition: 1024, qsaPairwiseShared: true)
        let kLong = policy.optimalDraftCount(draftProbs: modProbs, minDrafts: 1, contextPosition: 1_048_576, qsaPairwiseShared: true)
        XCTAssertGreaterThanOrEqual(kLong, kShort)

        // Low-confidence tokens still truncate cleanly to minDrafts=1 even at 2M.
        let lowProbs: [Float] = [0.15, 0.10, 0.08, 0.05, 0.05, 0.05, 0.05]
        XCTAssertEqual(
            policy.optimalDraftCount(draftProbs: lowProbs, minDrafts: 1, contextPosition: 2_097_152, qsaPairwiseShared: true),
            1
        )

        // rows > 8 falls back to unshared KV cost (matching QWQSAEncoders rows <= 8 gate).
        let unshared9 = policy.verifyCostBytes(verifyRows: 9, contextPosition: 524_288, kvBytesPerElem: 0.5, qsaPairwiseShared: false)
        let shared9 = policy.verifyCostBytes(verifyRows: 9, contextPosition: 524_288, kvBytesPerElem: 0.5, qsaPairwiseShared: true)
        XCTAssertEqual(shared9, unshared9, accuracy: 1e-9)

        // Explicit qsaClusterActive=false stays exact base cost (flat QSA), while true engages e-means cost.
        let base4 = policy.verifyCostBytes(verifyRows: 4)
        let flat1M = policy.verifyCostBytes(
            verifyRows: 4, contextPosition: 1_048_576, kvBytesPerElem: 0.5,
            qsaPairwiseShared: true, qsaClusterActive: false)
        let cluster1M = policy.verifyCostBytes(
            verifyRows: 4, contextPosition: 1_048_576, kvBytesPerElem: 0.5,
            qsaPairwiseShared: true, qsaClusterActive: true)
        XCTAssertEqual(flat1M, base4, accuracy: 1e-9)
        XCTAssertGreaterThan(cluster1M, base4)

        // Below the e-means pruning floor (< 69,632 tokens), qsaClusterActive=true stays an exact no-op.
        let shortClusterFlag = policy.verifyCostBytes(
            verifyRows: 4, contextPosition: 16_384, kvBytesPerElem: 0.5,
            qsaPairwiseShared: true, qsaClusterActive: true)
        XCTAssertEqual(shortClusterFlag, base4, accuracy: 1e-9)
    }

    func testReadDraftTop1ProbabilitiesReusesCapacityAndMatchesSoftmax() throws {
        if ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true" {
            throw XCTSkip("Metal drafter allocation skipped on CI virtual GPU")
        }
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("No Metal device available")
        }
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwm-cost-trunc-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let targetCfg: [String: Any] = [
            "model_type": "qwen3",
            "hidden_size": 128,
            "vocab_size": 300,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10_000.0,
            "eos_token_id": 2,
        ]
        let targetDesc = try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: targetCfg))
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: targetDesc), weightBasis: .rotated)
        let drafter = try makeSyntheticDrafter(at: dir, target: targetDesc, hal: hal)

        let buf = drafter.unaryOut.region.buffer
        let ptr = buf.contents().advanced(by: drafter.unaryOut.region.base + drafter.unaryOut.offset)
            .assumingMemoryBound(to: Float.self)
        withExtendedLifetime(buf) {
            for r in 0..<7 {
                for k in 0..<16 {
                    ptr[r * 16 + k] = (k == 0) ? Float(8 - r) : 0.0
                }
            }
        }

        var probs: [Float] = []
        probs.reserveCapacity(16)
        drafter.readDraftTop1Probabilities(count: 4, into: &probs)
        XCTAssertEqual(probs.count, 4)
        XCTAssertGreaterThanOrEqual(probs.capacity, 16)
        let capAfterFirst = probs.capacity
        drafter.readDraftTop1Probabilities(count: 100, into: &probs)
        XCTAssertEqual(probs.count, 7)
        XCTAssertEqual(probs.capacity, capAfterFirst)
        XCTAssertGreaterThan(probs[0], probs[6])
        XCTAssertEqual(drafter.readDraftTop1Probabilities(count: 7), probs)
        let drafterNone = try makeSyntheticDrafter(
            at: dir.appendingPathComponent("softcap_none", isDirectory: true),
            target: targetDesc, hal: hal, finalLogitSoftcapping: 2.0, selectorSoftcapMode: "none"
        )
        let drafterCap = try makeSyntheticDrafter(
            at: dir.appendingPathComponent("softcap_before", isDirectory: true),
            target: targetDesc, hal: hal, finalLogitSoftcapping: 2.0, selectorSoftcapMode: "before_correction"
        )
        for df in [drafterNone, drafterCap] {
            let uBuf = df.unaryOut.region.buffer
            let uPtr = uBuf.contents().advanced(by: df.unaryOut.region.base + df.unaryOut.offset)
                .assumingMemoryBound(to: Float.self)
            withExtendedLifetime(uBuf) {
                for k in 0..<16 { uPtr[k] = (k == 0) ? 12.0 : 0.0 }
            }
        }
        let pNone = drafterNone.readDraftTop1Probabilities(count: 1)[0]
        let pCap = drafterCap.readDraftTop1Probabilities(count: 1)[0]
        XCTAssertGreaterThan(pNone, pCap)
        let rowLogits: [Float] = [12.0] + [Float](repeating: 0.0, count: 7)
        let expUncapped = rowLogits.withUnsafeBufferPointer {
            QWMoECostDraftPolicy.top1ProbabilityFromTopKLogits($0.baseAddress!, count: 8, softcap: 0.0)
        }
        XCTAssertEqual(pNone, expUncapped, accuracy: 1e-6)
    }

    private func makeCaps(apple9: Bool = false, apple10: Bool = false, arch: String = "") -> QWDeviceCaps {
        QWDeviceCaps(
            name: "SyntheticGPU",
            familyApple7: true, familyApple8: true,
            familyApple9: apple9 || apple10, familyApple10: apple10, familyApple11: false,
            unifiedMemory: true, maxWorkingSetBytes: 64 << 30, maxBufferLength: 32 << 30,
            gpuCores: 40, threadsPerTG: 1024,
            measuredReadBWBps: nil, measuredL2BWBps: nil, isSimulated: true,
            supportsMetal4OSFloor: true, architectureName: arch
        )
    }

    func testDenseVerifySinglePassRowsByCapsAndContainer() {
        let m5Caps = makeCaps(apple10: true, arch: "applegpu_g17s")
        let m4MaxCaps = makeCaps(apple9: true, arch: "applegpu_g16s")
        let m2MaxCaps = makeCaps(apple9: false, apple10: false, arch: "applegpu_g14s")
        XCTAssertEqual(m4MaxCaps.registerBudgetTier, .gpr96Pro)
        XCTAssertEqual(m2MaxCaps.registerBudgetTier, .staticM1M2)

        XCTAssertEqual(QWGemm.denseVerifySinglePassRows(caps: m5Caps, containerKind: .nativeAffine(bits: 4, group: 64)), 16)
        XCTAssertEqual(QWGemm.denseVerifySinglePassRows(caps: m4MaxCaps, containerKind: .w4a8Swiz(group: 64, rotated: false)), 4)
        XCTAssertEqual(QWGemm.denseVerifySinglePassRows(caps: m4MaxCaps, containerKind: .w4a8Swiz(group: 256, rotated: true)), 4)
        XCTAssertEqual(QWGemm.denseVerifySinglePassRows(caps: m4MaxCaps, containerKind: .w8a8Swiz(group: 128, rotated: false)), 4)
        XCTAssertEqual(QWGemm.denseVerifySinglePassRows(caps: m4MaxCaps, containerKind: .swar(bits: 4, group: 64)), 4)
        XCTAssertEqual(QWGemm.denseVerifySinglePassRows(caps: m4MaxCaps, containerKind: .incumbentHQ4G32), 4)
        XCTAssertEqual(QWGemm.denseVerifySinglePassRows(caps: m4MaxCaps, containerKind: .shvq(bits: 4, group: 64)), 4)
        XCTAssertEqual(QWGemm.denseVerifySinglePassRows(caps: m4MaxCaps, containerKind: .bf16), 4)
        XCTAssertEqual(QWGemm.denseVerifySinglePassRows(caps: m4MaxCaps, containerKind: .f16), 4)
        XCTAssertEqual(QWGemm.denseVerifySinglePassRows(caps: m4MaxCaps, containerKind: nil), 4)
        XCTAssertEqual(QWGemm.denseVerifySinglePassRows(caps: m4MaxCaps, containerKind: .nativeAffine(bits: 4, group: 64)), 2)
        XCTAssertEqual(QWGemm.denseVerifySinglePassRows(caps: m4MaxCaps, containerKind: .rotatedHQ(bits: 4, group: 64)), 2)
        XCTAssertEqual(QWGemm.denseVerifySinglePassRows(caps: m2MaxCaps, containerKind: .nativeAffine(bits: 4, group: 64)), 4)
    }

    func testStoredDenseMaxPairRowsPropagationAndSingleDraftObserveFix() throws {
        let flashGeo = try makeFlashNextGeometry()
        var policy4 = QWMoECostDraftPolicy(
            geometry: flashGeo,
            draftOverheadBytes: 400_000_000.0,
            denseMaxPairRows: 4,
            envDisabled: false,
            fixedWindow: false
        )
        let policy2 = QWMoECostDraftPolicy(
            geometry: flashGeo,
            draftOverheadBytes: 400_000_000.0,
            denseMaxPairRows: 2,
            envDisabled: false,
            fixedWindow: false
        )
        XCTAssertEqual(policy4.denseMaxPairRows, 4)
        XCTAssertLessThan(policy4.verifyCostBytes(verifyRows: 3), policy2.verifyCostBytes(verifyRows: 3))
        XCTAssertLessThan(policy4.verifyCostBytes(verifyRows: 4), policy2.verifyCostBytes(verifyRows: 4))

        // Stored denseMaxPairRows propagates automatically without per-call override.
        let moderateProbs: [Float] = [0.74, 0.72, 0.70, 0.40, 0.35, 0.30, 0.25]
        let kStored4 = policy4.optimalDraftCount(draftProbs: moderateProbs)
        let kStored2 = policy2.optimalDraftCount(draftProbs: moderateProbs)
        XCTAssertGreaterThan(kStored4, kStored2)
        XCTAssertEqual(kStored4, policy4.optimalDraftCount(draftProbs: moderateProbs, denseMaxPairRows: 4))

        // withDraftOverheadBytes preserves or updates denseMaxPairRows cleanly.
        let updatedBytes = policy4.withDraftOverheadBytes(250_000_000.0)
        XCTAssertEqual(updatedBytes.denseMaxPairRows, 4)
        let updatedCap = policy4.withDraftOverheadBytes(250_000_000.0, denseMaxPairRows: 2)
        XCTAssertEqual(updatedCap.denseMaxPairRows, 2)

        // QWMoETreeDraftBuilder inherits stored denseMaxPairRows from policy.
        let linearDrafts = [10, 11, 12, 13]
        let tree4 = QWMoETreeDraftBuilder.build(
            anchorToken: 1, linearDrafts: linearDrafts, policy: policy4, maxNodes: 5
        ) { depth, _ in [(token: linearDrafts[depth], prob: Float(0.72))] }
        let tree2 = QWMoETreeDraftBuilder.build(
            anchorToken: 1, linearDrafts: linearDrafts, policy: policy2, maxNodes: 5
        ) { depth, _ in [(token: linearDrafts[depth], prob: Float(0.72))] }
        XCTAssertGreaterThan(tree4.linearUtility, tree2.linearUtility)
        XCTAssertGreaterThan(tree4.optimalLinearCount, tree2.optimalLinearCount)

        // Regression: verifiedDrafts == 1 with accepted == 0 must NOT inflate emaFullWindowRate.
        policy4.observe(draftProbs: [0.95], verifiedDrafts: 1, accepted: 0)
        XCTAssertEqual(policy4.emaFullWindowRate, 0.0, accuracy: 1e-9)
        policy4.observe(draftProbs: [0.95], verifiedDrafts: 1, accepted: 1)
        XCTAssertGreaterThan(policy4.emaFullWindowRate, 0.20)
    }

    func testAdaptiveDraftPolicySeedsApple9DenseChunkCliff() throws {
        let denseGeo = try makeDenseGeometry(numLayers: 40)
        var policyM5 = QWAdaptiveDraftPolicy(
            mode: .blockDiffusion(isSparseMoE: false),
            geometry: denseGeo,
            drafterWeightBytes: 400_000_000.0,
            denseMaxPairRows: 16
        )
        var policyM4 = QWAdaptiveDraftPolicy(
            mode: .blockDiffusion(isSparseMoE: false),
            geometry: denseGeo,
            drafterWeightBytes: 400_000_000.0,
            denseMaxPairRows: 4
        )
        for _ in 0..<8 {
            policyM5.observeAcceptance(draftCount: 7, accepted: 2)
            policyM4.observeAcceptance(draftCount: 7, accepted: 2)
        }
        // Round 1 always runs the initial probe; round 2 evaluates seeded cost buckets.
        _ = policyM5.selectDraftCount(maxDrafts: 15)
        _ = policyM4.selectDraftCount(maxDrafts: 15)
        let dM5 = policyM5.selectDraftCount(maxDrafts: 15)
        let dM4 = policyM4.selectDraftCount(maxDrafts: 15)
        XCTAssertLessThanOrEqual(dM4, dM5)
        XCTAssertLessThanOrEqual(dM4, 3)

        // Large dense blockSize=16 drafter (1.63 GiB) trims d=15->7 on low-accept prose and expands on code.
        var denseProse = QWAdaptiveDraftPolicy(
            mode: .blockDiffusion(isSparseMoE: false),
            geometry: denseGeo,
            drafterWeightBytes: 1_630_000_000.0,
            flatNAXTile16: false,
            denseMaxPairRows: 16
        )
        _ = denseProse.selectDraftCount(maxDrafts: 15)
        for _ in 0..<6 {
            denseProse.observeAcceptance(draftCount: 7, accepted: 2)
        }
        XCTAssertLessThanOrEqual(denseProse.selectDraftCount(maxDrafts: 15), 7)

        var denseCode = QWAdaptiveDraftPolicy(
            mode: .blockDiffusion(isSparseMoE: false),
            geometry: denseGeo,
            drafterWeightBytes: 1_630_000_000.0,
            flatNAXTile16: false,
            denseMaxPairRows: 16
        )
        XCTAssertEqual(denseCode.selectDraftCount(maxDrafts: 15), 7)
        denseCode.observeAcceptance(draftCount: 7, accepted: 7)
        XCTAssertEqual(denseCode.selectDraftCount(maxDrafts: 15), 15)
    }

    private func makeSyntheticDrafter(
        at dir: URL,
        target: QWModelDescriptor,
        hal: QWHal,
        finalLogitSoftcapping: Double? = nil,
        selectorSoftcapMode: String? = nil
    ) throws -> QWDFlashDrafter {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let h = target.hidden, inter = 256, vocab = target.vocab, rank = 64
        let convProj = 2 * 2 * (h / 16)
        var dflashDict: [String: Any] = [
            "block_size": 8,
            "mask_token_id": 270,
            "target_layer_ids": [0, 1],
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": rank,
            "selector_top_k": 8,
        ]
        if let mode = selectorSoftcapMode { dflashDict["selector_softcap_mode"] = mode }
        var cfgJSON: [String: Any] = [
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "vocab_size": vocab,
            "sliding_window": 17,
            "rms_norm_eps": 1e-6,
            "rope_parameters": ["rope_theta": 10_000],
            "dflash_config": dflashDict,
        ]
        if let cap = finalLogitSoftcapping { cfgJSON["final_logit_softcapping"] = cap }
        try JSONSerialization.data(withJSONObject: cfgJSON).write(to: dir.appendingPathComponent("config.json"))
        let ones = [UInt16](repeating: UInt16((Float(1.0).bitPattern &+ 0x8000) >> 16), count: h)
        let fill: (Int) -> [UInt16] = { n in
            [UInt16](repeating: UInt16((Float(0.02).bitPattern &+ 0x8000) >> 16), count: n)
        }
        try writeBF16SafeTensors(
            to: dir.appendingPathComponent("model.safetensors"),
            tensors: [
                ("fc.weight", [h, 2 * h], fill(2 * h * h)),
                ("hidden_norm.weight", [h], ones),
                ("norm.weight", [h], ones),
                ("candidate_selector.hidden_projection.weight", [rank, h], fill(rank * h)),
                ("candidate_selector.predecessor_codebook", [vocab, rank], fill(vocab * rank)),
                ("candidate_selector.successor_codebook", [vocab, rank], fill(vocab * rank)),
                ("layers.0.input_layernorm.weight", [h], ones),
                ("layers.0.post_attention_layernorm.weight", [h], ones),
                ("layers.0.self_attn.q_norm.weight", [128], ones),
                ("layers.0.self_attn.k_norm.weight", [128], ones),
                ("layers.0.attention_conv.base_kernel", [2, 2, h], fill(2 * 2 * h)),
                ("layers.0.attention_conv.kernel_projection.weight", [convProj, h], fill(convProj * h)),
                ("layers.0.mlp_conv.base_kernel", [2, 2, h], fill(2 * 2 * h)),
                ("layers.0.mlp_conv.kernel_projection.weight", [convProj, h], fill(convProj * h)),
                ("layers.0.self_attn.q_proj.weight", [128, h], fill(128 * h)),
                ("layers.0.self_attn.k_proj.weight", [128, h], fill(128 * h)),
                ("layers.0.self_attn.v_proj.weight", [128, h], fill(128 * h)),
                ("layers.0.self_attn.o_proj.weight", [h, 128], fill(h * 128)),
                ("layers.0.mlp.gate_proj.weight", [inter, h], fill(inter * h)),
                ("layers.0.mlp.up_proj.weight", [inter, h], fill(inter * h)),
                ("layers.0.mlp.down_proj.weight", [h, inter], fill(h * inter)),
            ]
        )
        return try QWDFlashDrafter(
            geometry: QWModelGeometry(descriptor: target),
            hal: hal,
            packPath: dir.path,
            drafts: 7,
            sessionSlotCount: 1,
            headRotated: false
        )
    }

    func testHeadPassesUsesHeadMaxPairRowsCap() throws {
        let geo = try makeGigaChat4MoEGeometry(numExperts: 128, expertsPerTok: 8, moeIntermediate: 1024)
        let cap8 = QWMoECostDraftPolicy(
            geometry: geo, denseBits: 4.5, expertBits: 4.5, headBits: 8.5,
            denseMaxPairRows: 16, headMaxPairRows: 8, fixedWindow: false
        )
        let cap16 = QWMoECostDraftPolicy(
            geometry: geo, denseBits: 4.5, expertBits: 4.5, headBits: 8.5,
            denseMaxPairRows: 16, headMaxPairRows: 16, fixedWindow: false
        )
        XCTAssertLessThan(
            cap16.verifyCostBytes(verifyRows: 16),
            cap8.verifyCostBytes(verifyRows: 16)
        )
        XCTAssertEqual(
            cap16.verifyCostBytes(verifyRows: 8),
            cap8.verifyCostBytes(verifyRows: 8),
            accuracy: 1.0
        )
    }

    private func writeBF16SafeTensors(
        to url: URL,
        tensors: [(name: String, shape: [Int], data: [UInt16])]
    ) throws {
        var header: [String: Any] = [:]
        var body = Data()
        for t in tensors {
            let start = body.count
            t.data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in body.append(contentsOf: raw) }
            header[t.name] = ["dtype": "BF16", "shape": t.shape, "data_offsets": [start, body.count]]
        }
        var headerBytes = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        while (8 + headerBytes.count) % 8 != 0 { headerBytes.append(0x20) }
        var out = Data()
        var hdrLen = UInt64(headerBytes.count).littleEndian
        withUnsafeBytes(of: &hdrLen) { (raw: UnsafeRawBufferPointer) in out.append(contentsOf: raw) }
        out.append(headerBytes)
        out.append(body)
        try out.write(to: url)
    }
}
