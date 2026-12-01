// FNRopeSafetyTests.swift — Regression tests for QWRopeCPU table pointer lifetime, YaRN, and bounds.
import XCTest
import QWCore
@testable import QWRope

final class FNRopeSafetyTests: XCTestCase {
    func testTablesParallelCountParityWithPositionsAndEmptyCount() {
        let rope = QWRopeCPU(rotaryDim: 16, theta: 10_000.0)
        let (emptyC, emptyS) = rope.tables(count: 0, stride: 1)
        XCTAssertTrue(emptyC.isEmpty)
        XCTAssertTrue(emptyS.isEmpty)

        let count = 37
        let stride = 3
        let (parC, parS) = rope.tables(count: count, stride: stride)
        let positions = (0..<count).map { $0 * stride }
        let (refC, refS) = rope.tables(positions: positions)
        XCTAssertEqual(parC, refC)
        XCTAssertEqual(parS, refS)
    }

    func testCheckedBoundsAndQWRopeTablesCPUExtension() throws {
        let rope = QWRopeCPU(rotaryDim: 4, theta: 10_000.0, yarnFactor: 2.0, originalMaxPosition: 4096)
        let (c, s) = rope.tables(positions: [0, 3])
        var vec: [Float] = [1, 2, 3, 4, 5, 6]
        try QWRopeCPU.applyCPU(&vec, rotaryDim: rope.rotaryDim, base: 0, dim: 6, cos: c, sin: s, row: 1)
        XCTAssertEqual(vec[4], 5)
        XCTAssertEqual(vec[5], 6)

        XCTAssertThrowsError(try QWRopeCPU.applyCPU(&vec, rotaryDim: rope.rotaryDim, base: 4, dim: 4, cos: c, sin: s, row: 0))
        XCTAssertThrowsError(try QWRopeCPU.applyCPU(&vec, rotaryDim: rope.rotaryDim, base: 0, dim: 6, cos: c, sin: s, row: 2))

        let tables = QWRopeTables(rows: 4, yarn: QWYaRNConfig(factor: 2.0, originalMaxPosition: 4096),
                                  geometry: .qwen38_27b)
        XCTAssertEqual(tables.cpu.attentionScaling, tables.attentionScaling, accuracy: 1e-6)
        var headVec = [Float](repeating: 1.0, count: tables.width)
        XCTAssertThrowsError(try tables.applyCPU(&headVec, base: 0, dim: tables.width, row: 4))
        try tables.applyCPU(&headVec, base: 0, dim: tables.width, row: 1)
        XCTAssertTrue(headVec.allSatisfy(\.isFinite))
    }
}

private extension QWRopeCPU {
    static func applyCPU(
        _ v: inout [Float], rotaryDim: Int, base: Int, dim: Int,
        cos c: [Float], sin s: [Float], row p: Int
    ) throws {
        let vecSum = base.addingReportingOverflow(dim)
        guard rotaryDim > 0, rotaryDim % 2 == 0,
              base >= 0, dim >= rotaryDim,
              !vecSum.overflow, vecSum.partialValue <= v.count else {
            throw QWRopeError.badShape("invalid vector bounds base=\(base) dim=\(dim) rotaryDim=\(rotaryDim)")
        }
        let availableRows = min(c.count, s.count) / rotaryDim
        guard p >= 0, p < availableRows else {
            throw QWRopeError.posBeyondTable(p, availableRows)
        }
        let half = rotaryDim / 2
        let x = Array(v[base..<(base + rotaryDim)])
        let rowBase = p * rotaryDim
        for i in 0..<rotaryDim {
            let rot = i < half ? -x[i + half] : x[i - half]
            v[base + i] = x[i] * c[rowBase + i] + rot * s[rowBase + i]
        }
    }
}

private extension QWRopeTables {
    func applyCPU(_ v: inout [Float], base: Int, dim: Int, row p: Int) throws {
        guard p >= 0, p < rows else {
            throw QWRopeError.posBeyondTable(p, rows)
        }
        guard base >= 0, dim >= width, !base.addingReportingOverflow(dim).overflow,
              base + dim <= v.count else {
            throw QWRopeError.badShape("invalid vector bounds base=\(base) dim=\(dim) width=\(width)")
        }
        let half = pairs
        let x = Array(v[base..<(base + width)])
        let rowBase = p * width
        for i in 0..<width {
            let pairIdx = i < half ? i : i - half
            let rot = i < half ? -x[i + half] : x[i - half]
            v[base + i] = x[i] * cosSin[rowBase + pairIdx] + rot * cosSin[rowBase + half + pairIdx]
        }
    }
}
