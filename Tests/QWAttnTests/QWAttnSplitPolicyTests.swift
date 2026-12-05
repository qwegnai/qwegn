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
}
