// QWAttnSplitPolicyTests.swift — Simulated multi-core Split-KV policy parity & tier scaling tests.
import XCTest
@testable import QWAttn

final class QWAttnSplitPolicyTests: XCTestCase {
    func testDenseDecodeAndSinkRelParityAcrossGPUCoreTiers() {
        for cores in [10, 20, 40, 60, 80] {
            XCTAssertEqual(
                QWAttnDecode.splits(forKeys: 6102, kvHeads: 4, gpuCores: cores),
                QWAttnSplitPolicy.denseDecodeSplits(keys: 6102, kvHeads: 4, gpuCores: cores)
            )
            XCTAssertEqual(
                QWAttnSinkRel.splits(forKeys: 4096, kvHeads: 4, batchTokens: 1, slidingWindow: 1024, gpuCores: cores),
                QWAttnSplitPolicy.sinkRelSplits(keys: 4096, kvHeads: 4, batchTokens: 1, slidingWindow: 1024, gpuCores: cores)
            )
            XCTAssertEqual(
                QWMBSAAttnOperator.targetSplits(rows: 1, kvHeads: 4, maxKeys: 4096, gpuCores: cores),
                QWAttnSplitPolicy.mbsaTargetSplits(rows: 1, kvHeads: 4, maxKeys: 4096, gpuCores: cores)
            )
            XCTAssertEqual(
                QWQSAEncoders.recommendedNAXSplits(rows: 1, kvHeads: 2, pos0: 2048, gpuCores: cores),
                QWAttnSplitPolicy.qsaNAXSplits(rows: 1, kvHeads: 2, pos0: 2048, gpuCores: cores)
            )
        }
    }

    func testSinkRelThresholdsAndHCADefaultSplitTiers() {
        XCTAssertEqual(QWAttnSplitPolicy.sinkRelSplits(keys: 128, kvHeads: 4, slidingWindow: 1024), 1)
        XCTAssertGreaterThan(QWAttnSplitPolicy.sinkRelSplits(keys: 129, kvHeads: 4, slidingWindow: 1024), 1)
        XCTAssertEqual(QWAttnSplitPolicy.sinkRelSplits(keys: 256, kvHeads: 4, slidingWindow: 0), 1)
        XCTAssertGreaterThan(QWAttnSplitPolicy.sinkRelSplits(keys: 257, kvHeads: 4, slidingWindow: 0), 1)

        XCTAssertEqual(QWAttnSplitPolicy.hcaDefaultSplits(gpuCores: 10), 4)
        XCTAssertEqual(QWAttnSplitPolicy.hcaDefaultSplits(gpuCores: 20), 8)
        XCTAssertEqual(QWAttnSplitPolicy.hcaDefaultSplits(gpuCores: 40), 8)
        XCTAssertEqual(QWAttnSplitPolicy.hcaDefaultSplits(gpuCores: 60), 16)
        XCTAssertEqual(QWAttnSplitPolicy.hcaDefaultSplits(gpuCores: 80), 16)
    }

    func testDFlashAttnSplitsThresholdsAndWaveAlignment() {
        XCTAssertEqual(QWAttnSplitPolicy.dflashAttnSplits(kvHeads: 2, qTiles: 4, activeKeys: 255, gpuCores: 40), 1)
        XCTAssertGreaterThan(QWAttnSplitPolicy.dflashAttnSplits(kvHeads: 2, qTiles: 4, activeKeys: 256, gpuCores: 40), 1)
        let s2k = QWAttnSplitPolicy.dflashAttnSplits(kvHeads: 2, qTiles: 4, activeKeys: 2048, maxSplits: 16, gpuCores: 40)
        XCTAssertEqual(s2k, 10)
        XCTAssertEqual((2 * 4 * s2k) % 40, 0)
        for cores in [10, 20, 40, 60, 80] {
            let s = QWAttnSplitPolicy.dflashAttnSplits(kvHeads: 8, qTiles: 2, activeKeys: 2048, maxSplits: 16, gpuCores: cores)
            XCTAssertGreaterThanOrEqual(s, 2)
            XCTAssertLessThanOrEqual(s, 16)
        }
    }

    func testDenseDecodeFloorShortContextFillAndHCAWaveSplits() {
        for cores in [10, 14, 19, 28, 30] {
            for keys in [256, 512, 1024, 1536, 2048] {
                let s = QWAttnSplitPolicy.denseDecodeSplits(keys: keys, kvHeads: 4, gpuCores: cores)
                XCTAssertGreaterThanOrEqual(s, 8, "cores=\(cores) keys=\(keys) must stay >= 8 splits")
            }
        }
        XCTAssertEqual(QWAttnSplitPolicy.denseDecodeSplits(keys: 1024, kvHeads: 2, gpuCores: 40), 16)
        XCTAssertEqual(QWAttnSplitPolicy.denseDecodeSplits(keys: 1024, kvHeads: 2, gpuCores: 80), 16)
        XCTAssertEqual(QWAttnSplitPolicy.hcaDefaultSplits(gpuCores: 10, qHeads: 64, hgPerTG: 32), 5)
        XCTAssertEqual(QWAttnSplitPolicy.hcaDefaultSplits(gpuCores: 20, qHeads: 64, hgPerTG: 32), 10)
        XCTAssertEqual(QWAttnSplitPolicy.hcaDefaultSplits(gpuCores: 40, qHeads: 64, hgPerTG: 32), 20)
        XCTAssertEqual(QWAttnSplitPolicy.hcaDefaultSplits(gpuCores: 80, qHeads: 64, hgPerTG: 32), 32)
        XCTAssertEqual(QWAttnSplitPolicy.hcaDefaultSplits(gpuCores: 40, qHeads: 64, hgPerTG: 16), 10)
    }
}
