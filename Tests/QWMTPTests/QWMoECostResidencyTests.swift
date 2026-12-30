// QWMoECostResidencyTests.swift — Unit tests for Phase A.1 0-ULP residency-aware
// MoE verify panel sizing in QWMoECostDraftPolicy.
import Foundation
import XCTest
@testable import QWMTP
import QWCore

final class QWMoECostResidencyTests: XCTestCase {
    private func makeSparseMoEGeometry(numExperts: Int = 256, expertsPerTok: Int = 8) throws -> QWModelGeometry {
        let cfg: [String: Any] = [
            "model_type": "qwen4_exp",
            "text_config": [
                "model_type": "qwen4_exp_text",
                "hidden_size": 2048,
                "vocab_size": 248_320,
                "num_hidden_layers": 40,
                "full_attention_interval": 4,
                "layer_types": (0..<40).map { ($0 + 1) % 4 == 0 ? "full_attention" : "linear_attention" },
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 262_144,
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
                "num_experts": numExperts,
                "num_experts_per_tok": expertsPerTok,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "eos_token_id": 248_044,
            ] as [String: Any],
        ]
        let data = try JSONSerialization.data(withJSONObject: cfg)
        return QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: data))
    }

    func testFullResidencyIsBitIdenticalToDefault() throws {
        let geo = try makeSparseMoEGeometry()
        let base = QWMoECostDraftPolicy(geometry: geo, fixedWindow: false)
        let full = QWMoECostDraftPolicy(geometry: geo, residentExpertsPerLayer: 256, fixedWindow: false)
        let over = QWMoECostDraftPolicy(geometry: geo, residentExpertsPerLayer: 512, fixedWindow: false)
        XCTAssertFalse(base.isColdStreaming)
        XCTAssertFalse(full.isColdStreaming)
        XCTAssertFalse(over.isColdStreaming)
        XCTAssertEqual(base.activeColdMissRate, 0.0)
        XCTAssertEqual(full.activeColdMissRate, 0.0)
        for rows in 1...8 {
            XCTAssertEqual(base.verifyCostBytes(verifyRows: rows).bitPattern,
                           full.verifyCostBytes(verifyRows: rows).bitPattern)
            XCTAssertEqual(base.verifyCostBytes(verifyRows: rows).bitPattern,
                           over.verifyCostBytes(verifyRows: rows).bitPattern)
        }
        let probs: [Float] = [0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.15]
        XCTAssertEqual(base.optimalDraftCount(draftProbs: probs), full.optimalDraftCount(draftProbs: probs))
    }

    func testPartialResidencyShrinksVerifyPanelAndBlocksSingleCBFusion() throws {
        let geo = try makeSparseMoEGeometry(numExperts: 256, expertsPerTok: 8)
        let uma = QWMoECostDraftPolicy(geometry: geo, draftOverheadBytes: 180_000_000.0, fixedWindow: false)
        var cold = QWMoECostDraftPolicy(
            geometry: geo,
            draftOverheadBytes: 180_000_000.0,
            residentExpertsPerLayer: 64,
            coldMissCostMultiplier: 24.0,
            fixedWindow: false
        )
        XCTAssertTrue(cold.isColdStreaming)
        XCTAssertEqual(cold.activeColdMissRate, 0.75, accuracy: 1e-9)
        XCTAssertGreaterThan(cold.verifyCostBytes(verifyRows: 5), uma.verifyCostBytes(verifyRows: 5) * 8.0)

        let moderateProbs: [Float] = [0.72, 0.62, 0.55, 0.50, 0.45, 0.40, 0.35]
        let kUma = uma.optimalDraftCount(draftProbs: moderateProbs, minDrafts: 1)
        let kCold = cold.optimalDraftCount(draftProbs: moderateProbs, minDrafts: 1)
        XCTAssertLessThan(kCold, kUma)

        // Even after sustained full acceptance, cold streaming must never fuse 1-CB without host I/O sync.
        let highProbs: [Float] = [0.98, 0.98, 0.98, 0.98]
        for _ in 0..<20 {
            cold.observe(draftProbs: highProbs, verifiedDrafts: 4, accepted: 4, observedColdMissRate: 0.40)
        }
        XCTAssertFalse(cold.shouldFuseAdaptiveSingleCB(maxDrafts: 4))
    }

    func testColdMissRateEmaSmoothingResetAndWithDraftOverheadPreservation() throws {
        let geo = try makeSparseMoEGeometry(numExperts: 256, expertsPerTok: 8)
        var cold = QWMoECostDraftPolicy(
            geometry: geo,
            residentExpertsPerLayer: 128,
            coldMissCostMultiplier: 20.0,
            fixedWindow: false
        )
        XCTAssertEqual(cold.activeColdMissRate, 0.50, accuracy: 1e-9)

        // Single observation moves smoothly (0.85 * 0.50 + 0.15 * 0.10 = 0.44), avoiding oscillation.
        cold.observe(draftProbs: [0.8, 0.7], verifiedDrafts: 2, accepted: 2, observedColdMissRate: 0.10)
        XCTAssertEqual(cold.activeColdMissRate, 0.44, accuracy: 1e-6)

        // Updating draft overhead preserves smoothed miss rate and residency config.
        let updated = cold.withDraftOverheadBytes(250_000_000.0, denseMaxPairRows: 8)
        XCTAssertEqual(updated.residentExpertsPerLayer, 128)
        XCTAssertEqual(updated.coldMissCostMultiplier, 20.0)
        XCTAssertEqual(updated.activeColdMissRate, 0.44, accuracy: 1e-6)

        // Reset restores the residency prior (1 - 128/256 = 0.50).
        cold.reset()
        XCTAssertEqual(cold.activeColdMissRate, 0.50, accuracy: 1e-9)
    }

    func testColdStagingSlotsSyncCliffPenalizesOverflowRows() throws {
        let geo = try makeSparseMoEGeometry(numExperts: 256, expertsPerTok: 8)
        let noCap = QWMoECostDraftPolicy(
            geometry: geo,
            residentExpertsPerLayer: 128,
            coldMissCostMultiplier: 12.0,
            fixedWindow: false
        )
        let capped = QWMoECostDraftPolicy(
            geometry: geo,
            residentExpertsPerLayer: 128,
            coldStagingSlots: 32, // 4 rows * 8 routes = 32 fits; 5 rows * 8 = 40 crosses sync cliff
            coldMissCostMultiplier: 12.0,
            fixedWindow: false
        )
        XCTAssertEqual(capped.verifyCostBytes(verifyRows: 4).bitPattern,
                       noCap.verifyCostBytes(verifyRows: 4).bitPattern)
        XCTAssertGreaterThan(capped.verifyCostBytes(verifyRows: 5),
                             noCap.verifyCostBytes(verifyRows: 5) * 1.25)
    }

    func testZeroResidentExpertsIsFullyColdAndClearResidencyRestoresUMA() throws {
        let geo = try makeSparseMoEGeometry(numExperts: 256, expertsPerTok: 8)
        let allCold = QWMoECostDraftPolicy(
            geometry: geo,
            residentExpertsPerLayer: 0,
            coldStagingSlots: 32,
            coldMissCostMultiplier: 24.0,
            fixedWindow: false
        )
        XCTAssertTrue(allCold.isColdStreaming)
        XCTAssertEqual(allCold.residentExpertsPerLayer, 0)
        XCTAssertEqual(allCold.activeColdMissRate, 1.0, accuracy: 1e-9)
        XCTAssertFalse(allCold.shouldFuseAdaptiveSingleCB(maxDrafts: 4))

        let cleared = allCold.withDraftOverheadBytes(allCold.draftOverheadBytes, clearResidency: true)
        XCTAssertFalse(cleared.isColdStreaming)
        XCTAssertNil(cleared.residentExpertsPerLayer)
        XCTAssertNil(cleared.coldStagingSlots)
        XCTAssertEqual(cleared.activeColdMissRate, 0.0)
    }

    func testAdaptiveSingleCBFusionUnblocksSmallWindowsAndPricesHeadBits() throws {
        let geo = try makeSparseMoEGeometry(numExperts: 256, expertsPerTok: 8)
        let q4Head = QWMoECostDraftPolicy(geometry: geo, denseBits: 4.5, expertBits: 4.5, headBits: 4.5, fixedWindow: false)
        let q8Head = QWMoECostDraftPolicy(geometry: geo, denseBits: 4.5, expertBits: 4.5, headBits: 8.5, fixedWindow: false)
        XCTAssertGreaterThan(q8Head.headBytesPerStep, q4Head.headBytesPerStep * 1.8)
        // Recalibrating an existing policy updates trunk/head/expert byte rates while preserving EMA state.
        var recal = q4Head
        recal.observe(draftProbs: [0.9, 0.9, 0.9, 0.9], verifiedDrafts: 4, accepted: 4)
        let savedSurv = recal.emaStepSurvival
        let updated = recal.withDraftOverheadBytes(recal.draftOverheadBytes, denseBits: 4.5, expertBits: 4.5, headBits: 8.5)
        XCTAssertEqual(updated.headBytesPerStep, q8Head.headBytesPerStep, accuracy: 1.0)
        XCTAssertEqual(updated.emaStepSurvival, savedSurv, accuracy: 1e-12)
        // Dynamic kPred <= 5 unlocks adaptive 1-CB fusion even when maxDrafts > 5; cold streaming blocks it.
        XCTAssertTrue(q8Head.shouldFuseAdaptiveSingleCB(maxDrafts: 4))
        XCTAssertTrue(q8Head.shouldFuseAdaptiveSingleCB(maxDrafts: 7))
        // High survival driving kPred >= 6 still gates wide windows on emaFullWindowRate >= 0.72.
        var highSurv = QWMoECostDraftPolicy(
            geometry: geo, denseBits: 8.0, expertBits: 2.0, headBits: 16.0,
            draftOverheadBytes: 1_000_000_000.0, fixedWindow: false
        )
        for _ in 0..<8 {
            highSurv.observe(draftProbs: [0.98, 0.98, 0.98, 0.98, 0.98, 0.98, 0.98], verifiedDrafts: 7, accepted: 5)
        }
        XCTAssertGreaterThanOrEqual(highSurv.predictedOptimalDraftCount(maxDrafts: 7, minDrafts: 1), 6)
        XCTAssertLessThan(highSurv.emaFullWindowRate, 0.72)
        XCTAssertFalse(highSurv.shouldFuseAdaptiveSingleCB(maxDrafts: 7))
        for _ in 0..<8 {
            highSurv.observe(draftProbs: [0.98, 0.98, 0.98, 0.98, 0.98, 0.98, 0.98], verifiedDrafts: 7, accepted: 6)
        }
        XCTAssertGreaterThanOrEqual(highSurv.emaFullWindowRate, 0.72)
        XCTAssertTrue(highSurv.shouldFuseAdaptiveSingleCB(maxDrafts: 7))
        // Cold streaming must block adaptive 1-CB fusion even at d <= 5.
        let cold = QWMoECostDraftPolicy(geometry: geo, residentExpertsPerLayer: 64, fixedWindow: false)
        XCTAssertFalse(cold.shouldFuseAdaptiveSingleCB(maxDrafts: 4))
    }
}
