// FNGPUColdPlanningTests.swift — Unit tests for HyperStream cold-expert sizing and staging pool budgets.
import Foundation
import XCTest
import QWCore
import QWGEMM
import QWQuant
@testable import QWEngine

final class FNGPUColdPlanningTests: XCTestCase {
    private let perExpertBytes = 1_770_496
    private let moeLayers = 40
    private let totalExperts = 256
    private let topK = 8

    func testAutoPlanStaysAllResidentWhenModelFits() {
        let totalExpertBytes = moeLayers * totalExperts * perExpertBytes
        let totalWeights = totalExpertBytes + (2_500 << 20)
        let plan = FNGPUColdPlanning.plan(
            totalWeightsBytes: totalWeights,
            totalExpertBytes: totalExpertBytes,
            perExpertBytes: perExpertBytes,
            moeLayers: moeLayers,
            totalExperts: totalExperts,
            topK: topK,
            requestedResidentExperts: nil,
            availableBytes: 96 << 30,
            fixedOverheadBytes: 1 << 30,
            minKVBytes: 64 << 20
        )
        XCTAssertFalse(plan.isStreaming)
        XCTAssertEqual(plan.residentExperts, totalExperts)
        XCTAssertEqual(plan.stagingSlots, 0)
        XCTAssertEqual(plan.effectiveWeightsBytes, totalWeights)
    }

    func testAutoPlanStepsDownUnder16GiBBudget() {
        let totalExpertBytes = moeLayers * totalExperts * perExpertBytes
        let totalWeights = totalExpertBytes + (2_500 << 20)
        let avail = 10_800 << 20
        let fixedOverhead = 900 << 20
        let minKV = 48 << 20
        let safety = 256 << 20
        let plan = FNGPUColdPlanning.plan(
            totalWeightsBytes: totalWeights,
            totalExpertBytes: totalExpertBytes,
            perExpertBytes: perExpertBytes,
            moeLayers: moeLayers,
            totalExperts: totalExperts,
            topK: topK,
            requestedResidentExperts: nil,
            availableBytes: avail,
            fixedOverheadBytes: fixedOverhead,
            minKVBytes: minKV,
            safetyMarginBytes: safety
        )
        XCTAssertTrue(plan.isStreaming)
        XCTAssertGreaterThanOrEqual(plan.residentExperts, 80)
        XCTAssertLessThan(plan.residentExperts, totalExperts)
        XCTAssertEqual(plan.residentExperts % 4, 0)
        XCTAssertLessThanOrEqual(plan.effectiveWeightsBytes + fixedOverhead + minKV + safety, avail)
        XCTAssertGreaterThanOrEqual(plan.stagingSlots, topK)
    }

    func testExplicitResidentExpertsClampsAndComputesStaging() {
        let totalExpertBytes = moeLayers * totalExperts * perExpertBytes
        let totalWeights = totalExpertBytes + (2_500 << 20)

        let low = FNGPUColdPlanning.plan(
            totalWeightsBytes: totalWeights,
            totalExpertBytes: totalExpertBytes,
            perExpertBytes: perExpertBytes,
            moeLayers: moeLayers,
            totalExperts: totalExperts,
            topK: topK,
            requestedResidentExperts: 2,
            availableBytes: 96 << 30,
            fixedOverheadBytes: 0,
            minKVBytes: 0
        )
        XCTAssertTrue(low.isStreaming)
        XCTAssertEqual(low.residentExperts, topK)
        XCTAssertEqual(low.stagingSlots, 64)

        let high = FNGPUColdPlanning.plan(
            totalWeightsBytes: totalWeights,
            totalExpertBytes: totalExpertBytes,
            perExpertBytes: perExpertBytes,
            moeLayers: moeLayers,
            totalExperts: totalExperts,
            topK: topK,
            requestedResidentExperts: 128,
            availableBytes: 96 << 30,
            fixedOverheadBytes: 0,
            minKVBytes: 0
        )
        XCTAssertTrue(high.isStreaming)
        XCTAssertEqual(high.residentExperts, 128)
        XCTAssertEqual(high.stagingSlots, 128)

        let full = FNGPUColdPlanning.plan(
            totalWeightsBytes: totalWeights,
            totalExpertBytes: totalExpertBytes,
            perExpertBytes: perExpertBytes,
            moeLayers: moeLayers,
            totalExperts: totalExperts,
            topK: topK,
            requestedResidentExperts: 512,
            availableBytes: 96 << 30,
            fixedOverheadBytes: 0,
            minKVBytes: 0
        )
        XCTAssertFalse(full.isStreaming)
        XCTAssertEqual(full.residentExperts, totalExperts)
        XCTAssertEqual(full.stagingSlots, 0)
    }

    func testSingleSessionBatchArenaBudgetIsZero() {
        let d = QWModelDescriptor.qwen38_27b
        XCTAssertEqual(FNGPUScratch.MemoryBudget.batchArenaBytes(descriptor: d, maxSlots: 1, capacity: 4096), 0)
        XCTAssertGreaterThan(FNGPUScratch.MemoryBudget.batchArenaBytes(descriptor: d, maxSlots: 4, capacity: 4096), 0)
    }

    func testContainerKindResolvesInt8NAXFormatsAndRowBytes() {
        let w4a8 = QWQTensorEntry(shape: [256, 1024, 2048], hq4Off: 0, hq: QWHQFormat(bits: 4, group: 128, vq: "w4a8"))
        let hq4a8 = QWQTensorEntry(shape: [256, 1024, 2048], hq4Off: 0, hq: QWHQFormat(bits: 4, group: 128, vq: "hq4a8"))
        let w8a8 = QWQTensorEntry(shape: [256, 1024, 2048], hq4Off: 0, hq: QWHQFormat(bits: 8, group: 64, vq: "w8a8"))
        let hq8a8 = QWQTensorEntry(shape: [256, 1024, 2048], hq4Off: 0, hq: QWHQFormat(bits: 8, group: 128, vq: "hq8a8"))

        let w4Kind = FNGPUColdPlanning.containerKind(entry: w4a8, rotatesActivations: false)
        let hq4Kind = FNGPUColdPlanning.containerKind(entry: hq4a8, rotatesActivations: true)
        let w8Kind = FNGPUColdPlanning.containerKind(entry: w8a8, rotatesActivations: false)
        let hq8Kind = FNGPUColdPlanning.containerKind(entry: hq8a8, rotatesActivations: true)

        XCTAssertEqual(w4Kind, .w4a8Swiz(group: 128, rotated: false))
        XCTAssertEqual(hq4Kind, .w4a8Swiz(group: 128, rotated: true))
        XCTAssertEqual(w8Kind, .w8a8Swiz(group: 64, rotated: false))
        XCTAssertEqual(hq8Kind, .w8a8Swiz(group: 128, rotated: true))
        XCTAssertGreaterThan(w4Kind.rowBytes(k: 2048), 0)
        XCTAssertGreaterThan(w8Kind.rowBytes(k: 2048), w4Kind.rowBytes(k: 2048))
    }

    func testInspectFused3DExpertsRejectsInt8NAXOnNonMetal4AndMixedBasis() throws {
        let cfg: [String: Any] = [
            "model_type": "qwen3_moe",
            "hidden_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "intermediate_size": 256,
            "moe_intermediate_size": 64,
            "num_experts": 32,
            "num_experts_per_tok": 2,
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "eos_token_id": 2,
            "vocab_size": 128,
        ]
        let desc = try QWModelDescriptor.decode(configJSON: try JSONSerialization.data(withJSONObject: cfg))
        let kind = QWWeightView.ContainerKind.w4a8Swiz(group: 64, rotated: false)
        let guPer = 2 * 64 * kind.rowBytes(k: 128)
        let dnPer = 128 * kind.rowBytes(k: 64)
        let guEntry = QWQTensorEntry(
            shape: [32, 128, 128], hq4Off: 0, experts: 32, eHq4: guPer,
            hq: QWHQFormat(bits: 4, group: 64, vq: "w4a8")
        )
        let dnEntry = QWQTensorEntry(
            shape: [32, 128, 64], hq4Off: guPer * 32, experts: 32, eHq4: dnPer,
            hq: QWHQFormat(bits: 4, group: 64, vq: "w4a8")
        )
        let tensors: [String: QWQTensorEntry] = [
            "model.layers.0.mlp.experts.gate_up_proj": guEntry,
            "model.layers.0.mlp.experts.down_proj": dnEntry,
        ]
        // Matching basis on Metal 4 NAX succeeds.
        let ok = FNGPUColdPlanning.inspectFused3DExperts(
            tensors: tensors, descriptor: desc, prefix: "model.",
            rotatesActivations: false, isMetal4TensorCapable: true
        )
        XCTAssertNotNil(ok)
        XCTAssertEqual(ok?.guKind, kind)
        // Non-Metal 4 (Apple7-Apple9) rejects W4A8 cold streaming cleanly.
        let nonMetal4 = FNGPUColdPlanning.inspectFused3DExperts(
            tensors: tensors, descriptor: desc, prefix: "model.",
            rotatesActivations: false, isMetal4TensorCapable: false
        )
        XCTAssertNil(nonMetal4)
        // Mixed-basis (rotated activations vs unrotated W4A8 experts) rejects cleanly.
        let mixedBasis = FNGPUColdPlanning.inspectFused3DExperts(
            tensors: tensors, descriptor: desc, prefix: "model.",
            rotatesActivations: true, isMetal4TensorCapable: true
        )
        XCTAssertNil(mixedBasis)
        // Fail-closed explicit residency checks: dense, <=0, and unsupported format/GPU reject.
        XCTAssertThrowsError(try FNGPUColdPlanning.validateExplicitResidency(requested: 8, numExperts: nil, fused3D: nil))
        XCTAssertThrowsError(try FNGPUColdPlanning.validateExplicitResidency(requested: 0, numExperts: 32, fused3D: ok))
        XCTAssertThrowsError(try FNGPUColdPlanning.validateExplicitResidency(requested: 8, numExperts: 32, fused3D: nil))
        XCTAssertNoThrow(try FNGPUColdPlanning.validateExplicitResidency(requested: 32, numExperts: 32, fused3D: nil))
        XCTAssertNoThrow(try FNGPUColdPlanning.validateExplicitResidency(requested: 8, numExperts: 32, fused3D: ok))
    }
}
