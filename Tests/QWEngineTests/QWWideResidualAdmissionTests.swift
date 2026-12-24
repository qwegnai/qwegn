// QWWideResidualAdmissionTests.swift — Tests UMA-adaptive c8192 default prefill chunk promotion.
import Foundation
import XCTest
import QWCore
@testable import QWEngine

final class QWWideResidualAdmissionTests: XCTestCase {
    private static func makeDescriptor() throws -> QWModelDescriptor {
        let cfgObj: [String: Any] = [
            "model_type": "mistral_large5",
            "hidden_size": 3072,
            "vocab_size": 262144,
            "num_hidden_layers": 40,
            "layer_types": (0..<40).map { ($0 % 5 == 3) ? "full_attention" : "linear_attention" },
            "ffn_layer_types": (0..<40).map { $0 < 2 ? "dense" : "moe" },
            "intermediate_size": 12288,
            "num_attention_heads": 24,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "eos_token_id": 2,
            "max_position_embeddings": 1048576,
            "num_residual_streams": 3,
            "linear_num_key_heads": 32,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "linear_num_householder": 3,
            "index_topk": 2048,
            "index_n_heads": 16,
            "index_head_dim": 128,
            "num_experts": 512,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 4096,
            "shared_expert_intermediate_size": 4096,
            "moe_latent_size": 512,
        ]
        return try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: cfgObj))
    }

    func testPromotesDefault4096To8192WhenUMAHeadroomExists() throws {
        let desc = try Self.makeDescriptor()
        let baseBytes = 55 << 30
        let res = try QWWideResidualRuntime.resolveEffectivePrefillChunk(
            requested: 4096, descriptor: desc, baseModelBytes: baseBytes,
            rawKVMode: "q4", requestedTokens: 1_048_576,
            hasMTP: true, mtpDrafts: 3, availableBytes: 100 << 30
        )
        XCTAssertEqual(res.chunk, 8192)
        XCTAssertTrue(res.sizing.capacityPlan.fits)
        XCTAssertEqual(res.sizing.finalCap, 1_048_576)
    }

    func testKeeps4096Below72GiBThreshold() throws {
        let desc = try Self.makeDescriptor()
        let res = try QWWideResidualRuntime.resolveEffectivePrefillChunk(
            requested: 4096, descriptor: desc, baseModelBytes: 55 << 30,
            rawKVMode: "q4", requestedTokens: 16_384,
            hasMTP: true, mtpDrafts: 3, availableBytes: 71 << 30
        )
        XCTAssertEqual(res.chunk, 4096)
    }

    func testKeeps4096When8192WouldShrinkFinalCap() throws {
        let desc = try Self.makeDescriptor()
        let baseBytes = 72 << 30
        let probe = try QWWideResidualRuntime.computeAdmissionSizing(
            descriptor: desc, baseModelBytes: baseBytes, rawKVMode: "f16",
            requestedTokens: 32_768, prefillChunkSize: 4096,
            hasMTP: true, mtpDrafts: 3, availableBytes: 120 << 30
        )
        let tightAvail = baseBytes + probe.fixedScratchEst + 32_768 * probe.perTokBytes + (16 << 20)
        let s4 = try QWWideResidualRuntime.computeAdmissionSizing(
            descriptor: desc, baseModelBytes: baseBytes, rawKVMode: "f16",
            requestedTokens: 32_768, prefillChunkSize: 4096,
            hasMTP: true, mtpDrafts: 3, availableBytes: tightAvail
        )
        let s8 = try QWWideResidualRuntime.computeAdmissionSizing(
            descriptor: desc, baseModelBytes: baseBytes, rawKVMode: "f16",
            requestedTokens: 32_768, prefillChunkSize: 8192,
            hasMTP: true, mtpDrafts: 3, availableBytes: tightAvail
        )
        XCTAssertTrue(s4.capacityPlan.fits)
        XCTAssertTrue(!s8.capacityPlan.fits || s8.finalCap < s4.finalCap)
        let res = try QWWideResidualRuntime.resolveEffectivePrefillChunk(
            requested: 4096, descriptor: desc, baseModelBytes: baseBytes,
            rawKVMode: "f16", requestedTokens: 32_768,
            hasMTP: true, mtpDrafts: 3, availableBytes: tightAvail
        )
        XCTAssertEqual(res.chunk, 4096)
        XCTAssertEqual(res.sizing.finalCap, s4.finalCap)
    }

    func testPreservesExplicitNonDefaultOverrides() throws {
        let desc = try Self.makeDescriptor()
        for explicit in [512, 2048] {
            let res = try QWWideResidualRuntime.resolveEffectivePrefillChunk(
                requested: explicit, descriptor: desc, baseModelBytes: 55 << 30,
                rawKVMode: "q4", requestedTokens: 16_384,
                hasMTP: true, mtpDrafts: 3, availableBytes: 120 << 30
            )
            XCTAssertEqual(res.chunk, explicit)
        }
    }
}
