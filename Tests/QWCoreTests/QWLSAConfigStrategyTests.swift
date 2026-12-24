// QWLSAConfigStrategyTests.swift — Unit tests for capability-routed LSA mode selection,
// explicit --lsa-mode svd preservation, and auto e-means promotion.
import XCTest
import QWCore

final class QWLSAConfigStrategyTests: XCTestCase {
    func testLowKVHeadAutoRoutesToRank64SVDAndAutoEmeansAt64K() {
        let cfg = QWLSAConfig(mode: .auto)
        // Low-KV GQA (16Q/2KV, sliceDim=192, no sink-rel) at 96K -> Rank-64 SVD + e-means-4096, k=2048.
        let s96 = cfg.resolvingRuntimeStrategy(
            qHeads: 16, kvHeads: 2, sliceDim: 192, hasSinkRel: false, maxContext: 98_304, env: [:]
        )
        XCTAssertFalse(s96.prefersMultiHeadDirect)
        XCTAssertEqual(s96.config.alignedClusterBlock, QWLSAConfig.emeansClusterBlock)
        XCTAssertEqual(s96.config.budget, QWLSAConfig.defaultBudget)

        // Same model below 64K stays Ward-512.
        let s32 = cfg.resolvingRuntimeStrategy(
            qHeads: 16, kvHeads: 2, sliceDim: 192, hasSinkRel: false, maxContext: 32_768, env: [:]
        )
        XCTAssertFalse(s32.prefersMultiHeadDirect)
        XCTAssertEqual(s32.config.alignedClusterBlock, QWLSAConfig.defaultClusterBlock)

        // Explicit clusterBlock=512 override is preserved even at 128K and compares unequal to unpinned auto.
        let pinned = QWLSAConfig(mode: .auto, clusterBlock: 512, explicitClusterBlock: true)
        XCTAssertNotEqual(cfg, pinned)
        let sPinned = pinned.resolvingRuntimeStrategy(
            qHeads: 16, kvHeads: 2, sliceDim: 192, hasSinkRel: false, maxContext: 131_072, env: [:]
        )
        XCTAssertFalse(sPinned.prefersMultiHeadDirect)
        XCTAssertEqual(sPinned.config.alignedClusterBlock, 512)
    }

    func testHighKVHeadAndSinkRelAutoRoutesToMultiHeadDirectWithAdaptiveBudget() {
        let cfg = QWLSAConfig(mode: .auto)
        // High-KV sink-rel model (24Q/8KV, sliceDim=96, hasSinkRel=true) at 131K -> MH Direct + k=4096.
        let ink = cfg.resolvingRuntimeStrategy(
            qHeads: 24, kvHeads: 8, sliceDim: 96, hasSinkRel: true, maxContext: 131_072, env: [:]
        )
        XCTAssertTrue(ink.prefersMultiHeadDirect)
        XCTAssertEqual(ink.config.budget, 4096)

        // Intermediate kvHeads=6 (exhaustive capability partition) also routes to MH Direct.
        let mid = cfg.resolvingRuntimeStrategy(
            qHeads: 24, kvHeads: 6, sliceDim: 96, hasSinkRel: false, maxContext: 131_072, env: [:]
        )
        XCTAssertTrue(mid.prefersMultiHeadDirect)
        XCTAssertEqual(mid.config.budget, 4096)
    }

    func testExplicitSVDModeIsNeverHijackedByMultiHeadDirect() {
        let svdCfg = QWLSAConfig(mode: .svd, explicitClusterBlock: true)
        let res = svdCfg.resolvingRuntimeStrategy(
            qHeads: 24, kvHeads: 8, sliceDim: 96, hasSinkRel: true, maxContext: 131_072, env: [:]
        )
        XCTAssertFalse(res.prefersMultiHeadDirect)
        XCTAssertEqual(res.config.mode, .svd)
        XCTAssertEqual(res.config.budget, QWLSAConfig.defaultBudget)
    }

    func testSparseActivationThresholdScalesByPhaseKVBitsAndCapabilities() {
        let auto = QWLSAConfig(mode: .auto)
        let floor = auto.denseBypassThreshold
        XCTAssertEqual(floor, 2564)

        // Prefill scales monotonically as KV shrinks (f16 <= q8 <= q4).
        let preF16 = auto.sparseActivationThreshold(
            phase: .prefill, isMultiHeadDirect: false, kvBitsPerElement: 16, hasSinkRel: false)
        let preQ8 = auto.sparseActivationThreshold(
            phase: .prefill, isMultiHeadDirect: false, kvBitsPerElement: 8, hasSinkRel: false)
        let preQ4 = auto.sparseActivationThreshold(
            phase: .prefill, isMultiHeadDirect: false, kvBitsPerElement: 4, hasSinkRel: false)
        XCTAssertEqual(preF16, floor)
        XCTAssertGreaterThan(preQ8, preF16)
        XCTAssertEqual(preQ4, floor * 2)

        // Decode crossover scales by capability and KV mode without premature f16/q8 penalties.
        let decSinkRelQ4 = auto.sparseActivationThreshold(
            phase: .decode, isMultiHeadDirect: true, kvBitsPerElement: 4, hasSinkRel: true)
        let decSinkRelQ8 = auto.sparseActivationThreshold(
            phase: .decode, isMultiHeadDirect: true, kvBitsPerElement: 8, hasSinkRel: true)
        let decSinkRelF16 = auto.sparseActivationThreshold(
            phase: .decode, isMultiHeadDirect: true, kvBitsPerElement: 16, hasSinkRel: true)
        let decSVDQ4 = auto.sparseActivationThreshold(
            phase: .decode, isMultiHeadDirect: false, kvBitsPerElement: 4, hasSinkRel: false)
        let decSVDQ8 = auto.sparseActivationThreshold(
            phase: .decode, isMultiHeadDirect: false, kvBitsPerElement: 8, hasSinkRel: false)
        let decSVDF16 = auto.sparseActivationThreshold(
            phase: .decode, isMultiHeadDirect: false, kvBitsPerElement: 16, hasSinkRel: false)
        let decMHQ4 = auto.sparseActivationThreshold(
            phase: .decode, isMultiHeadDirect: true, kvBitsPerElement: 4, hasSinkRel: false)
        let decMHQ8 = auto.sparseActivationThreshold(
            phase: .decode, isMultiHeadDirect: true, kvBitsPerElement: 8, hasSinkRel: false)
        let decMHF16 = auto.sparseActivationThreshold(
            phase: .decode, isMultiHeadDirect: true, kvBitsPerElement: 16, hasSinkRel: false)
        XCTAssertEqual(decSinkRelQ4, floor * 3)
        XCTAssertEqual(decSinkRelQ8, floor * 8)
        XCTAssertEqual(decSinkRelF16, floor * 10)
        XCTAssertEqual(decSVDQ4, floor * 4)
        XCTAssertEqual(decSVDQ8, floor * 6)
        XCTAssertEqual(decSVDF16, floor * 4)
        XCTAssertEqual(decMHQ4, floor * 16)
        XCTAssertEqual(decMHQ8, floor * 15)
        XCTAssertEqual(decMHF16, floor * 12)

        // VerifyNAX (T=16) stays dense until ~36K at q4 and scales down for q8/f16.
        let v16Q4 = auto.sparseActivationThreshold(
            phase: .verifyNAX(rows: 16), isMultiHeadDirect: false, kvBitsPerElement: 4, hasSinkRel: false)
        let v16Q8 = auto.sparseActivationThreshold(
            phase: .verifyNAX(rows: 16), isMultiHeadDirect: false, kvBitsPerElement: 8, hasSinkRel: false)
        let v16F16 = auto.sparseActivationThreshold(
            phase: .verifyNAX(rows: 16), isMultiHeadDirect: false, kvBitsPerElement: 16, hasSinkRel: false)
        XCTAssertEqual(v16Q4, floor * 14)
        XCTAssertGreaterThan(v16Q4, v16Q8)
        XCTAssertGreaterThan(v16Q8, v16F16)
        XCTAssertGreaterThanOrEqual(v16F16, floor)

        // VerifyNAX is monotonically >= decode across rows 9..16 and all KV precisions.
        for bits in [4, 8, 16] {
            let dec = auto.sparseActivationThreshold(
                phase: .decode, isMultiHeadDirect: true, kvBitsPerElement: bits, hasSinkRel: false)
            let v9 = auto.sparseActivationThreshold(
                phase: .verifyNAX(rows: 9), isMultiHeadDirect: true, kvBitsPerElement: bits, hasSinkRel: false)
            let v16 = auto.sparseActivationThreshold(
                phase: .verifyNAX(rows: 16), isMultiHeadDirect: true, kvBitsPerElement: bits, hasSinkRel: false)
            XCTAssertGreaterThanOrEqual(v9, dec, "verifyNAX(9) must be >= decode at \(bits)b KV")
            XCTAssertGreaterThanOrEqual(v16, v9, "verifyNAX(16) must be >= verifyNAX(9) at \(bits)b KV")
        }

        // Explicit non-auto mode and explicit budget overrides preserve exact denseBypassThreshold.
        let explicitSVD = QWLSAConfig(mode: .svd)
        XCTAssertEqual(explicitSVD.sparseActivationThreshold(
            phase: .decode, isMultiHeadDirect: true, kvBitsPerElement: 4, hasSinkRel: false), floor)
        let explicitBudget = QWLSAConfig(mode: .auto, budget: 1024, explicitBudget: true)
        XCTAssertEqual(explicitBudget.sparseActivationThreshold(
            phase: .verifyNAX(rows: 16), isMultiHeadDirect: false, kvBitsPerElement: 4, hasSinkRel: false),
            explicitBudget.denseBypassThreshold)

        // Adaptive budget (hasExplicitBudgetOverride == false) keeps floor <= threshold.
        let adaptive = auto.resolvingAdaptiveBudget(forMaxContext: 131_072)
        XCTAssertEqual(adaptive.budget, 4096)
        XCTAssertFalse(adaptive.hasExplicitBudgetOverride)
        XCTAssertEqual(adaptive.sparseActivationThreshold(
            phase: .prefill, isMultiHeadDirect: true, kvBitsPerElement: 4, hasSinkRel: true),
            adaptive.denseBypassThreshold * 2)
    }
}
