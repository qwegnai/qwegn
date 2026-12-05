// QWSamplerTopKExportTests.swift — Tests for QWSampler.extractTopKLogprobs (CI-safe host test).

import Foundation
import XCTest
@testable import QWHead
import QWCore

final class QWSamplerTopKExportTests: XCTestCase {
    func testExtractTopKLogprobsMatchesReferenceAndTieBreaks() throws {
        let sampler = QWSampler(config: .greedy)
        let logits: [Float] = [1.0, 5.0, 5.0, 2.0, -3.0, 7.5, 4.0, 7.5]
        let k = 5
        var outIds = [Int32](repeating: -1, count: k)
        var outF16 = [UInt16](repeating: 0, count: k)

        try logits.withUnsafeBufferPointer { lb in
            try outIds.withUnsafeMutableBufferPointer { ib in
                try outF16.withUnsafeMutableBufferPointer { fb in
                    try sampler.extractTopKLogprobs(
                        logits: lb,
                        topK: k,
                        intoIndices: ib.baseAddress!,
                        intoLogprobsF16Bits: fb.baseAddress!
                    )
                }
            }
        }

        // Ties: 7.5 at indices 5 & 7 (5 before 7); 5.0 at indices 1 & 2 (1 before 2); then 4.0 at index 6.
        XCTAssertEqual(outIds, [5, 7, 1, 2, 6])

        let maxLogit = Double(logits.max()!)
        let sumExp = logits.reduce(0.0) { $0 + exp(Double($1) - maxLogit) }
        let refLogZ = maxLogit + log(sumExp)
        for j in 0..<k {
            let idx = Int(outIds[j])
            let expectedLP = Double(logits[idx]) - refLogZ
            let gotLP = Double(Float(Float16(bitPattern: outF16[j])))
            XCTAssertEqual(gotLP, expectedLP, accuracy: 2e-3, "mismatch at rank \(j)")
        }
    }

    func testExtractTopKLogprobsLargeShiftFullVocabAndNonFinite() throws {
        let sampler = QWSampler(config: .greedy)
        let baseLogits: [Float] = (0..<64).map { Float($0) * 0.1 }
        let shifted = baseLogits.map { $0 + 1000.0 }

        var idsBase = [Int32](repeating: 0, count: 64)
        var lpsBase = [UInt16](repeating: 0, count: 64)
        var idsShifted = [Int32](repeating: 0, count: 64)
        var lpsShifted = [UInt16](repeating: 0, count: 64)

        try baseLogits.withUnsafeBufferPointer { lb in
            try idsBase.withUnsafeMutableBufferPointer { ib in
                try lpsBase.withUnsafeMutableBufferPointer { fb in
                    try sampler.extractTopKLogprobs(
                        logits: lb, topK: 64, intoIndices: ib.baseAddress!, intoLogprobsF16Bits: fb.baseAddress!
                    )
                }
            }
        }
        try shifted.withUnsafeBufferPointer { lb in
            try idsShifted.withUnsafeMutableBufferPointer { ib in
                try lpsShifted.withUnsafeMutableBufferPointer { fb in
                    try sampler.extractTopKLogprobs(
                        logits: lb, topK: 64, intoIndices: ib.baseAddress!, intoLogprobsF16Bits: fb.baseAddress!
                    )
                }
            }
        }
        XCTAssertEqual(idsBase, idsShifted)
        XCTAssertEqual(idsBase.first, 63)
        for i in 0..<64 {
            let a = Float(Float16(bitPattern: lpsBase[i]))
            let b = Float(Float16(bitPattern: lpsShifted[i]))
            XCTAssertEqual(a, b, accuracy: 5e-3)
        }

        let badLogits: [Float] = [1.0, .nan, 2.0]
        var badIds = [Int32](repeating: 0, count: 2)
        var badLps = [UInt16](repeating: 0, count: 2)
        XCTAssertThrowsError(try badLogits.withUnsafeBufferPointer { lb in
            try badIds.withUnsafeMutableBufferPointer { ib in
                try badLps.withUnsafeMutableBufferPointer { fb in
                    try sampler.extractTopKLogprobs(
                        logits: lb, topK: 2, intoIndices: ib.baseAddress!, intoLogprobsF16Bits: fb.baseAddress!
                    )
                }
            }
        })
    }
}
