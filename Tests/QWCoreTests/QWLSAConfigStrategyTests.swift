// QWLSAConfigStrategyTests.swift — Unit tests for capability-routed LSA mode selection,
// explicit --lsa-mode svd preservation, and auto e-means promotion.
import XCTest
import QWCore

final class QWLSAConfigStrategyTests: XCTestCase {
    func testNon32AlignedAutoRoutesToRank64SVDAndAutoEmeansAt8K() {
        let cfg = QWLSAConfig(mode: .auto)
        // Non-32-aligned GQA (16Q/2KV, sliceDim=48, no sink-rel) at 8K -> Rank-64 SVD + e-means-4096, k=2048.
        let s8 = cfg.resolvingRuntimeStrategy(
            qHeads: 16, kvHeads: 2, sliceDim: 48, hasSinkRel: false, maxContext: 8_192, env: [:]
        )
        XCTAssertFalse(s8.prefersMultiHeadDirect)
        XCTAssertEqual(s8.config.alignedClusterBlock, QWLSAConfig.emeansClusterBlock)
        XCTAssertEqual(s8.config.budget, QWLSAConfig.defaultBudget)

        // Same model below 8K stays Ward-512.
        let s4 = cfg.resolvingRuntimeStrategy(
            qHeads: 16, kvHeads: 2, sliceDim: 48, hasSinkRel: false, maxContext: 4_096, env: [:]
        )
        XCTAssertFalse(s4.prefersMultiHeadDirect)
        XCTAssertEqual(s4.config.alignedClusterBlock, QWLSAConfig.defaultClusterBlock)

        // Explicit clusterBlock=512 override is preserved even at 128K and compares unequal to unpinned auto.
        let pinned = QWLSAConfig(mode: .auto, clusterBlock: 512, explicitClusterBlock: true)
        XCTAssertNotEqual(cfg, pinned)
        let sPinned = pinned.resolvingRuntimeStrategy(
            qHeads: 16, kvHeads: 2, sliceDim: 48, hasSinkRel: false, maxContext: 131_072, env: [:]
        )
        XCTAssertFalse(sPinned.prefersMultiHeadDirect)
        XCTAssertEqual(sPinned.config.alignedClusterBlock, 512)

        // 32-aligned low-KV GQA (KV=2 slice=128, KV=4 slice=192) routes directly to Polar-LM4 MH-LSA.
        let glimmer = cfg.resolvingRuntimeStrategy(
            qHeads: 32, kvHeads: 2, sliceDim: 128, hasSinkRel: false, maxContext: 65_536, env: [:]
        )
        XCTAssertTrue(glimmer.prefersMultiHeadDirect)
        let q27 = cfg.resolvingRuntimeStrategy(
            qHeads: 24, kvHeads: 4, sliceDim: 192, hasSinkRel: false, maxContext: 131_072, env: [:]
        )
        XCTAssertTrue(q27.prefersMultiHeadDirect)
        XCTAssertEqual(q27.config.budget, 3456)
    }

    func testHighKVHeadAndSinkRelAutoRoutesToMultiHeadDirectWithAdaptiveBudget() {
        let cfg = QWLSAConfig(mode: .auto)
        // High-KV sink-rel model (24Q/8KV, sliceDim=96, hasSinkRel=true) at 131K -> MH Direct + smooth B(128K)=3456.
        let ink = cfg.resolvingRuntimeStrategy(
            qHeads: 24, kvHeads: 8, sliceDim: 96, hasSinkRel: true, maxContext: 131_072, env: [:]
        )
        XCTAssertTrue(ink.prefersMultiHeadDirect)
        XCTAssertEqual(ink.config.budget, 3456)

        // Intermediate kvHeads=6 (exhaustive capability partition) also routes to MH Direct.
        let mid = cfg.resolvingRuntimeStrategy(
            qHeads: 24, kvHeads: 6, sliceDim: 96, hasSinkRel: false, maxContext: 131_072, env: [:]
        )
        XCTAssertTrue(mid.prefersMultiHeadDirect)
        XCTAssertEqual(mid.config.budget, 3456)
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

    func testRooflineThresholdScalesByPhaseKVBitsAndCapabilities() {
        let auto = QWLSAConfig(mode: .auto)
        let floor = auto.denseBypassThreshold
        XCTAssertEqual(floor, 2564)

        func makeSpec(
            qHeads: Int = 32, kvHeads: Int = 8, headDim: Int = 128,
            kvBits: Int, mh: Bool = false
        ) -> QWLSARooflineSpec {
            QWLSARooflineSpec(
                qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
                kvBitsPerElement: kvBits, isMultiHeadDirect: mh,
                usesPolarKeys: true, hardware: .referenceNAX
            )
        }

        // NAX prefill (mDense=64 vs mSparse=32) stays safely above denseBypassThreshold across all KV widths.
        let preF16 = auto.rooflineSparseThreshold(
            phase: .prefill(rows: 2048, usesNAX: true), spec: makeSpec(kvBits: 16), sequenceLength: 65_536)
        let preQ8 = auto.rooflineSparseThreshold(
            phase: .prefill(rows: 2048, usesNAX: true), spec: makeSpec(kvBits: 8), sequenceLength: 65_536)
        let preQ4 = auto.rooflineSparseThreshold(
            phase: .prefill(rows: 2048, usesNAX: true), spec: makeSpec(kvBits: 4), sequenceLength: 65_536)
        XCTAssertGreaterThan(preF16, floor)
        XCTAssertGreaterThan(preQ8, floor)
        XCTAssertGreaterThan(preQ4, floor)
        // Non-NAX prefill (mDense == mSparse == 16) raises crossover as KV shrinks (f16 < q4).
        let preNonNAXF16 = auto.rooflineSparseThreshold(
            phase: .prefill(rows: 2048, usesNAX: false), spec: makeSpec(kvBits: 16), sequenceLength: 65_536)
        let preNonNAXQ4 = auto.rooflineSparseThreshold(
            phase: .prefill(rows: 2048, usesNAX: false), spec: makeSpec(kvBits: 4), sequenceLength: 65_536)
        XCTAssertGreaterThan(preNonNAXQ4, preNonNAXF16)

        // Decode roofline increases automatically as KV shrinks (f16 < q8 < q4) without hardcodes.
        for mh in [false, true] {
            let decF16 = auto.rooflineSparseThreshold(
                phase: .decode, spec: makeSpec(qHeads: 16, kvHeads: 2, kvBits: 16, mh: mh), sequenceLength: 65_536)
            let decQ8 = auto.rooflineSparseThreshold(
                phase: .decode, spec: makeSpec(qHeads: 16, kvHeads: 2, kvBits: 8, mh: mh), sequenceLength: 65_536)
            let decQ4 = auto.rooflineSparseThreshold(
                phase: .decode, spec: makeSpec(qHeads: 16, kvHeads: 2, kvBits: 4, mh: mh), sequenceLength: 65_536)
            XCTAssertGreaterThan(decF16, floor)
            XCTAssertGreaterThan(decQ8, decF16)
            XCTAssertGreaterThan(decQ4, decQ8)
        }

        // Tiled NAX sparse verify beats per-row verify (lower crossover N* across all KV precisions).
        for bits in [4, 8, 16] {
            let spec = makeSpec(qHeads: 24, kvHeads: 4, headDim: 256, kvBits: bits, mh: true)
            let vPerRow = auto.rooflineSparseThreshold(
                phase: .verify(rows: 8, usesDenseNAX: true, usesTiledSparse: false),
                spec: spec, sequenceLength: 65_536)
            let vTiled = auto.rooflineSparseThreshold(
                phase: .verify(rows: 8, usesDenseNAX: true, usesTiledSparse: true),
                spec: spec, sequenceLength: 65_536)
            XCTAssertLessThan(vTiled, vPerRow, "tiled NAX sparse must activate earlier than per-row at \(bits)b")
        }

        // Explicit non-auto mode and explicit budget overrides preserve exact denseBypassThreshold.
        let explicitSVD = QWLSAConfig(mode: .svd)
        XCTAssertEqual(explicitSVD.rooflineSparseThreshold(
            phase: .decode, spec: makeSpec(kvBits: 4, mh: true), sequenceLength: 65_536), floor)
        let explicitBudget = QWLSAConfig(mode: .auto, budget: 1024, explicitBudget: true)
        XCTAssertEqual(explicitBudget.rooflineSparseThreshold(
            phase: .verify(rows: 16, usesDenseNAX: true, usesTiledSparse: true),
            spec: makeSpec(kvBits: 4, mh: false), sequenceLength: 65_536),
            explicitBudget.denseBypassThreshold)

        // Adaptive budget (hasExplicitBudgetOverride == false) uses smooth sublinear B(N).
        let adaptive = auto.resolvingAdaptiveBudget(forMaxContext: 131_072)
        XCTAssertEqual(adaptive.budget, 3456)
        XCTAssertFalse(adaptive.hasExplicitBudgetOverride)
        XCTAssertGreaterThanOrEqual(adaptive.rooflineSparseThreshold(
            phase: .prefill(rows: 2048, usesNAX: true),
            spec: makeSpec(kvBits: 4, mh: true), sequenceLength: 65_536),
            adaptive.denseBypassThreshold(forSequenceLength: 65_536))
    }

    func testDynamicEffectiveBudgetAndThresholdsEliminate1MInflation() {
        let cfg1M = QWLSAConfig(mode: .auto).resolvingAdaptiveBudget(forMaxContext: 1_048_576)
        XCTAssertEqual(cfg1M.alignedBudget, 16_384)
        XCTAssertFalse(cfg1M.hasExplicitBudgetOverride)

        // Smooth sublinear B(N) = align_64(clamp(2048 * (max(N, 64K)/64K)^0.75, 2048, 16384)).
        XCTAssertEqual(cfg1M.effectiveBudget(forSequenceLength: 4_096), 2_048)
        XCTAssertEqual(cfg1M.effectiveBudget(forSequenceLength: 65_536), 2_048)
        XCTAssertEqual(cfg1M.effectiveBudget(forSequenceLength: 131_072), 3_456)
        XCTAssertEqual(cfg1M.effectiveBudget(forSequenceLength: 262_144), 5_824)
        XCTAssertEqual(cfg1M.effectiveBudget(forSequenceLength: 524_288), 9_728)
        XCTAssertEqual(cfg1M.effectiveBudget(forSequenceLength: 1_048_576), 16_384)

        // Strictly monotone budget and strictly decreasing attended ratio B(N)/N from 64K to 1M.
        var prevB = 2_048
        var prevRatio = 2_048.0 / 65_536.0
        for n in stride(from: 81_920, through: 1_048_576, by: 32_768) {
            let b = cfg1M.effectiveBudget(forSequenceLength: n)
            XCTAssertEqual(b % 64, 0)
            XCTAssertGreaterThanOrEqual(b, prevB)
            let ratio = Double(b) / Double(n)
            XCTAssertLessThanOrEqual(ratio, prevRatio + 1e-4)
            prevB = b
            prevRatio = ratio
        }

        // Smaller maxContext clamps effectiveBudget to load-time scratch capacity.
        let cfg64K = QWLSAConfig(mode: .auto).resolvingAdaptiveBudget(forMaxContext: 65_536)
        XCTAssertEqual(cfg64K.alignedBudget, 2_048)
        XCTAssertEqual(cfg64K.effectiveBudget(forSequenceLength: 200_000), 2_048)

        // Explicit budget override pins effectiveBudget across all sequence lengths.
        let pinned = QWLSAConfig(mode: .auto, budget: 4_096, explicitBudget: true)
        XCTAssertEqual(pinned.effectiveBudget(forSequenceLength: 8_192), 4_096)
        XCTAssertEqual(pinned.effectiveBudget(forSequenceLength: 1_048_576), 4_096)

        // Muse-Glimmer (32Q/2KV, hd=128, f16, maxContext=1M): 4K stays exact dense; 32K/66K activate sparse.
        let glimmerSpec = QWLSARooflineSpec(
            qHeads: 32, kvHeads: 2, headDim: 128, kvBitsPerElement: 16,
            isMultiHeadDirect: true, usesPolarKeys: true, hardware: .referenceNAX
        )
        let glimmerPrefill4K = cfg1M.rooflineSparseThreshold(
            phase: .prefill(rows: 1081, usesNAX: true), spec: glimmerSpec, sequenceLength: 2_588)
        let glimmerPrefill32K = cfg1M.rooflineSparseThreshold(
            phase: .prefill(rows: 2048, usesNAX: true), spec: glimmerSpec, sequenceLength: 22_000)
        let glimmerVerify16 = cfg1M.rooflineSparseThreshold(
            phase: .verify(rows: 16, usesDenseNAX: true, usesTiledSparse: true),
            spec: glimmerSpec, sequenceLength: 3_137)
        let glimmerVerify8 = cfg1M.rooflineSparseThreshold(
            phase: .verify(rows: 8, usesDenseNAX: true, usesTiledSparse: true),
            spec: glimmerSpec, sequenceLength: 23_205)
        XCTAssertGreaterThan(glimmerPrefill4K, 2_588, "4K chunk (N_eff=2588) must stay exact dense")
        XCTAssertLessThan(glimmerPrefill32K, 22_000, "32K prefill must activate sparse")
        XCTAssertGreaterThan(glimmerVerify16, 3_137, "4K d=15 verify must stay exact dense")
        XCTAssertLessThan(glimmerVerify16, 23_205, "32K d=15 verify must activate sparse")
        XCTAssertLessThan(glimmerVerify8, 23_205, "32K d=7 verify must activate sparse")

        // Qwen3.8-27B (24Q/4KV, hd=256, q4): tiled NAX activates below 18K; non-NAX waits much longer.
        let qwen27Spec = QWLSARooflineSpec(
            qHeads: 24, kvHeads: 4, headDim: 256, kvBitsPerElement: 4,
            isMultiHeadDirect: true, usesPolarKeys: true, hardware: .referenceNAX
        )
        let q27TiledD4 = cfg1M.rooflineSparseThreshold(
            phase: .verify(rows: 5, usesDenseNAX: true, usesTiledSparse: true),
            spec: qwen27Spec, sequenceLength: 18_000)
        let q27NonNAXD7 = cfg1M.rooflineSparseThreshold(
            phase: .verify(rows: 8, usesDenseNAX: false, usesTiledSparse: false),
            spec: QWLSARooflineSpec(
                qHeads: 24, kvHeads: 4, headDim: 256, kvBitsPerElement: 4,
                isMultiHeadDirect: true, usesPolarKeys: true,
                hardware: QWLSARooflineHardware(readBandwidthBps: 400e9, isMetal4NAX: false, supportsSimdgroupMMA: true)
            ),
            sequenceLength: 18_000)
        XCTAssertGreaterThan(q27TiledD4, 4_096)
        XCTAssertLessThan(q27TiledD4, 18_000)
        XCTAssertGreaterThan(q27NonNAXD7, q27TiledD4)

        // Smooth sublinear scaling never flips a sequence from sparse back to dense (64K..1M).
        for seq in [65_536, 98_304, 131_072, 196_608, 262_144, 524_288, 786_432, 1_048_576] {
            for kvBits in [4, 8, 16] {
                let spec = QWLSARooflineSpec(
                    qHeads: 32, kvHeads: 2, headDim: 128, kvBitsPerElement: kvBits,
                    isMultiHeadDirect: true, usesPolarKeys: true, hardware: .referenceNAX
                )
                let verThr = cfg1M.rooflineSparseThreshold(
                    phase: .verify(rows: 16, usesDenseNAX: true, usesTiledSparse: true),
                    spec: spec, sequenceLength: seq)
                XCTAssertLessThan(verThr, seq, "verify threshold must stay < seq=\(seq) at \(kvBits)b")
            }
        }
    }

    func testRooflineCalibratorNudgesOnRegressionAndEnforcesHysteresis() {
        let cal = QWLSARooflineCalibrator()
        let key16 = QWLSARooflineCalibrator.Key(phase: .verify, kvBits: 16, rows: 16)
        let key8 = QWLSARooflineCalibrator.Key(phase: .verify, kvBits: 16, rows: 8)
        XCTAssertEqual(cal.kappa(for: key16), 1.0)

        // Dense baseline observed just below N*=12000: 1.0 ms/row.
        _ = cal.observe(key: key16, effectiveLength: 11_000, threshold: 12_000, wasSparse: false, gpuSecondsPerRow: 1.0e-3)
        XCTAssertEqual(cal.kappa(for: key16), 1.0)

        // Healthy sparse step (<= 1.02 * dense) keeps kappa at 1.0.
        let kGood = cal.observe(key: key16, effectiveLength: 12_500, threshold: 12_000, wasSparse: true, gpuSecondsPerRow: 0.99e-3)
        XCTAssertEqual(kGood, 1.0)

        // Single severe outlier (> 1.10 * dense) does NOT bump kappa; two consecutive slow steps do,
        // and healthy sparse steps relax kappa back down cleanly without affecting rows=8.
        let cal2 = QWLSARooflineCalibrator()
        _ = cal2.observe(key: key16, effectiveLength: 11_000, threshold: 12_000, wasSparse: false, gpuSecondsPerRow: 1.0e-3)
        let kSlow1 = cal2.observe(key: key16, effectiveLength: 12_500, threshold: 12_000, wasSparse: true, gpuSecondsPerRow: 1.20e-3)
        XCTAssertEqual(kSlow1, 1.0)
        let kSlow2 = cal2.observe(key: key16, effectiveLength: 12_516, threshold: 12_000, wasSparse: true, gpuSecondsPerRow: 1.05e-3)
        XCTAssertEqual(kSlow2, 1.25, accuracy: 1e-9)
        XCTAssertEqual(cal2.kappa(for: key8), 1.0)
        // Re-baseline dense under new 1.25x threshold (15,000), then observe fast sparse -> relaxes kappa * 0.92.
        _ = cal2.observe(key: key16, effectiveLength: 14_000, threshold: 15_000, wasSparse: false, gpuSecondsPerRow: 1.0e-3)
        let kRelax = cal2.observe(key: key16, effectiveLength: 15_500, threshold: 15_000, wasSparse: true, gpuSecondsPerRow: 0.90e-3)
        XCTAssertEqual(kRelax, 1.25 * 0.92, accuracy: 1e-9)

        // 10% hysteresis prevents oscillation around N*=12000 yet drops back after a 1.25x kappa bump.
        XCTAssertFalse(QWLSARooflineCalibrator.shouldActivateSparse(effectiveLength: 11_500, threshold: 12_000, wasPreviouslySparse: false))
        XCTAssertTrue(QWLSARooflineCalibrator.shouldActivateSparse(effectiveLength: 11_500, threshold: 12_000, wasPreviouslySparse: true))
        XCTAssertFalse(QWLSARooflineCalibrator.shouldActivateSparse(effectiveLength: 10_500, threshold: 12_000, wasPreviouslySparse: true))
        XCTAssertFalse(QWLSARooflineCalibrator.shouldActivateSparse(effectiveLength: 12_516, threshold: 15_000, wasPreviouslySparse: true))
    }

    func testTier1LoopReuseAmortizationDeltaCInfinityGuardAndM1M4Scaling() {
        let auto = QWLSAConfig(mode: .auto)
        // Loop reuse (L_reuse = 1 -> 2 -> 4) strictly lowers N* by amortizing c_score and C_0.
        let s1 = QWLSARooflineSpec(
            qHeads: 24, kvHeads: 4, headDim: 128, kvBitsPerElement: 4,
            isMultiHeadDirect: true, usesPolarKeys: true, loopReuseCount: 1.0, hardware: .referenceNAX
        )
        let s2 = QWLSARooflineSpec(
            qHeads: 24, kvHeads: 4, headDim: 128, kvBitsPerElement: 4,
            isMultiHeadDirect: true, usesPolarKeys: true, loopReuseCount: 2.0, hardware: .referenceNAX
        )
        let s4 = QWLSARooflineSpec(
            qHeads: 24, kvHeads: 4, headDim: 128, kvBitsPerElement: 4,
            isMultiHeadDirect: true, usesPolarKeys: true, loopReuseCount: 4.0, hardware: .referenceNAX
        )
        let d1 = auto.rooflineSparseThreshold(phase: .decode, spec: s1, sequenceLength: 65_536)
        let d2 = auto.rooflineSparseThreshold(phase: .decode, spec: s2, sequenceLength: 65_536)
        let d4 = auto.rooflineSparseThreshold(phase: .decode, spec: s4, sequenceLength: 65_536)
        XCTAssertLessThan(d2, d1, "2x loop reuse must lower decode crossover")
        XCTAssertLessThan(d4, d2, "4x loop reuse must lower decode crossover further")

        // deltaC <= 0 guard: tiny q4 KV with unquantized huge index must return infinity sentinel (>= Int.max/4).
        let hugeIdxSpec = QWLSARooflineSpec(
            qHeads: 4, kvHeads: 1, headDim: 32, kvBitsPerElement: 4,
            isMultiHeadDirect: true, usesPolarKeys: false, sliceDim: 1024, hardware: .referenceNAX
        )
        let infThr = auto.rooflineSparseThreshold(phase: .decode, spec: hugeIdxSpec, sequenceLength: 65_536)
        XCTAssertGreaterThanOrEqual(infThr, Int.max / 4, "deltaC <= 0 must keep attention dense (infinity sentinel)")

        // M1-M4 MMA vs M5+ NAX tile scaling: M3 Pro MMA (32/32 tile, 150 GB/s) stays distinct from M5 Max NAX (64/32, 585 GB/s).
        let m3Pro = QWLSARooflineHardware(readBandwidthBps: 150e9, slcBudgetBytes: 12 << 20, isMetal4NAX: false, supportsSimdgroupMMA: true)
        let m5Spec = QWLSARooflineSpec(
            qHeads: 32, kvHeads: 2, headDim: 128, kvBitsPerElement: 16,
            isMultiHeadDirect: true, usesPolarKeys: true, hardware: .referenceNAX
        )
        let m3Spec = QWLSARooflineSpec(
            qHeads: 32, kvHeads: 2, headDim: 128, kvBitsPerElement: 16,
            isMultiHeadDirect: true, usesPolarKeys: true, hardware: m3Pro
        )
        let preM5 = auto.rooflineSparseThreshold(phase: .prefill(rows: 2048, usesNAX: true), spec: m5Spec, sequenceLength: 65_536)
        let preM3 = auto.rooflineSparseThreshold(phase: .prefill(rows: 2048, usesNAX: true), spec: m3Spec, sequenceLength: 65_536)
        let decM5 = auto.rooflineSparseThreshold(phase: .decode, spec: m5Spec, sequenceLength: 65_536)
        let decM3 = auto.rooflineSparseThreshold(phase: .decode, spec: m3Spec, sequenceLength: 65_536)
        XCTAssertLessThan(preM3, preM5, "M1-M4 MMA symmetric 32/32 tiles cross over earlier than M5 NAX 64/32")
        XCTAssertLessThan(decM3, decM5, "Lower bandwidth M3 Pro has lower C_0 fixed-barrier penalty on decode")
    }

    func testTier2UnifiedFlatVsCoarseRooflineAcrossAllFiveIndexerFamilies() {
        let m5Max = QWLSARooflineHardware.referenceNAX
        let m3Pro = QWLSARooflineHardware(readBandwidthBps: 150e9, slcBudgetBytes: 12 << 20, isMetal4NAX: false, supportsSimdgroupMMA: true)

        // 1. MLA/DSA ZonoCone-8 (GigaChat4 48L, 64H, 128d): keeps 48K/64K flat on M5 NAX, crosses cleanly on M3 MMA.
        let gc4M5 = QWIndexerCoarseSpec(
            numIndexedLayers: 48, indexHeads: 64, indexDim: 128,
            usesPolarSidecars: true, usesNAXFlat: true, usesZonoCone: true,
            probeClusters: 480, candCap: 16_384, hardware: m5Max
        )
        let gc4M3 = QWIndexerCoarseSpec(
            numIndexedLayers: 48, indexHeads: 64, indexDim: 128,
            usesPolarSidecars: true, usesNAXFlat: false, usesZonoCone: false,
            probeClusters: 480, candCap: 16_384, hardware: m3Pro
        )
        XCTAssertEqual(QWIndexerCoarseRoofline.coarseActivationPools(spec: gc4M5, rows: 1), 16_384)
        XCTAssertFalse(QWIndexerCoarseRoofline.shouldUseCoarseEmeans(activePools: 65_536, spec: gc4M5, rows: 512))
        XCTAssertTrue(QWIndexerCoarseRoofline.shouldUseCoarseEmeans(activePools: 131_072, spec: gc4M5, rows: 512))
        XCTAssertLessThan(
            QWIndexerCoarseRoofline.coarseActivationPools(spec: gc4M3, rows: 512),
            QWIndexerCoarseRoofline.coarseActivationPools(spec: gc4M5, rows: 512)
        )
        // Monotone across small decode/verify/prefill row counts (zero rows=9..16 inversion).
        let gcRows = [1, 8, 9, 16, 64, 512].map { QWIndexerCoarseRoofline.coarseActivationPools(spec: gc4M5, rows: $0) }
        for i in 1..<gcRows.count {
            XCTAssertGreaterThanOrEqual(gcRows[i], gcRows[i - 1], "MLA crossover must stay monotone across rows=\(gcRows)")
        }

        // 2. QSA (Qwen4-35B 10L 128d & FlashNext 16L 256d, pool=4): stays exact flat at 48K-128K, monotone across rows.
        let qsa128 = QWIndexerCoarseSpec(
            numIndexedLayers: 10, indexHeads: 4, indexDim: 128,
            usesPolarSidecars: true, usesNAXFlat: true, usesZonoCone: false,
            probeClusters: 544, candCap: 16_384, slcMaxPoolsCap: 32_768, hardware: m5Max
        )
        let qsa256 = QWIndexerCoarseSpec(
            numIndexedLayers: 16, indexHeads: 4, indexDim: 256,
            usesPolarSidecars: true, usesNAXFlat: true, usesZonoCone: false,
            probeClusters: 544, candCap: 16_384, slcMaxPoolsCap: 32_768, hardware: m5Max
        )
        let qsaRows = [1, 8, 9, 16, 64, 512].map { QWIndexerCoarseRoofline.coarseActivationPools(spec: qsa128, rows: $0) }
        for i in 1..<qsaRows.count {
            XCTAssertGreaterThanOrEqual(qsaRows[i], qsaRows[i - 1], "QSA crossover must stay monotone across rows=\(qsaRows)")
        }
        XCTAssertFalse(QWIndexerCoarseRoofline.shouldUseCoarseEmeans(activePools: 12_288, spec: qsa128, rows: 4))
        XCTAssertFalse(QWIndexerCoarseRoofline.shouldUseCoarseEmeans(activePools: 32_768, spec: qsa128, rows: 512))
        XCTAssertTrue(QWIndexerCoarseRoofline.shouldUseCoarseEmeans(activePools: 65_536, spec: qsa128, rows: 512))
        XCTAssertFalse(QWIndexerCoarseRoofline.shouldUseCoarseEmeans(activePools: 32_768, spec: qsa256, rows: 512))
        XCTAssertTrue(QWIndexerCoarseRoofline.shouldUseCoarseEmeans(activePools: 70_000, spec: qsa256, rows: 512))

        // 3. sMQA & HCA: enforce flatBufferCap unconditionally (including HCA Weight-SVD 16,384 candCap).
        let smqa = QWIndexerCoarseSpec(
            numIndexedLayers: 24, indexHeads: 4, indexDim: 128,
            usesPolarSidecars: true, usesNAXFlat: true, usesZonoCone: false,
            probeClusters: 512, candCap: 24_576, hardware: m5Max
        )
        let hca = QWIndexerCoarseSpec(
            numIndexedLayers: 12, indexHeads: 64, indexDim: 128,
            usesPolarSidecars: true, usesNAXFlat: true, usesZonoCone: true,
            probeClusters: 544, candCap: 20_480, hardware: m5Max
        )
        XCTAssertGreaterThan(QWIndexerCoarseRoofline.slcFlatScanMaxPools(spec: hca), 16_384)
        XCTAssertFalse(QWIndexerCoarseRoofline.shouldUseCoarseEmeans(activePools: 16_384, flatBufferCap: 65_536, spec: smqa, rows: 512))
        XCTAssertTrue(QWIndexerCoarseRoofline.shouldUseCoarseEmeans(activePools: 65_537, flatBufferCap: 65_536, spec: smqa, rows: 1))
        XCTAssertFalse(QWIndexerCoarseRoofline.shouldUseCoarseEmeans(activePools: 32_768, flatBufferCap: 65_536, spec: hca, rows: 512))
        XCTAssertTrue(QWIndexerCoarseRoofline.shouldUseCoarseEmeans(activePools: 65_537, flatBufferCap: 65_536, spec: hca, rows: 512))
        XCTAssertTrue(QWIndexerCoarseRoofline.shouldUseCoarseEmeans(activePools: 16_385, flatBufferCap: 16_384, spec: hca, rows: 32))

        // 4. MBSA (blockSize=64 -> 16,384 blocks at 1M context): stays exact flat across entire 1M regime.
        let mbsa = QWIndexerCoarseSpec(
            numIndexedLayers: 16, indexHeads: 8, indexDim: 128,
            usesPolarSidecars: true, usesNAXFlat: true, usesZonoCone: false,
            probeClusters: 512, candCap: 16_384, hardware: m5Max
        )
        XCTAssertFalse(QWIndexerCoarseRoofline.shouldUseCoarseEmeans(activePools: 16_384, spec: mbsa, rows: 1))
        XCTAssertFalse(QWIndexerCoarseRoofline.shouldUseCoarseEmeans(activePools: 16_384, spec: mbsa, rows: 512))
    }
}
