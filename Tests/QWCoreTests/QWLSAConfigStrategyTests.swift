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
}
