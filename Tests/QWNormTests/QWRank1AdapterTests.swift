// QWRank1AdapterTests.swift — Metal vs CPU FP64 parity tests for qwg_rank1_add_f16.
import Metal
import XCTest
@testable import QWNorm
import QWAlloc
import QWCore
import QWHAL
import QWQuant

final class QWRank1AdapterTests: XCTestCase {
    private func f16(_ bits: UInt16) -> Float { QWQuant.f16tof32Bits(bits) }
    private func h16(_ val: Float) -> UInt16 { Float16(val).bitPattern }

    private func makeHarness(inDim: Int, outDim: Int, rows: Int, yRowStride: Int) throws -> (
        hal: QWHal, arena: QWArena, x: QWTensorValue, y: QWTensorValue, a: QWTensorValue, b: QWTensorValue
    ) {
        let geometry = try QWNormGeometryTests.standard(hidden: 256)
        let hal = try QWHal(geometry: geometry)
        let xElems = rows * inDim
        let yElems = rows * yRowStride
        let arena = try QWArena(
            hal: hal,
            weights: (inDim + outDim) * 4 + 8192,
            activations: (xElems + yElems) * 2 + 8192,
            kv: 0,
            gdnStates: 0
        )
        let x = try arena.activationsRegion().allocate(QWTensorShape([xElems], .f16))
        let y = try arena.activationsRegion().allocate(QWTensorShape([yElems], .f16))
        let a = try arena.weightsRegion().allocate(QWTensorShape([inDim], .f32))
        let b = try arena.weightsRegion().allocate(QWTensorShape([outDim], .f32))
        return (hal, arena, x, y, a, b)
    }

    func testContiguousRank1MatchesFP64Reference() throws {
        let inDim = 512, outDim = 768, rows = 5
        let h = try makeHarness(inDim: inDim, outDim: outDim, rows: rows, yRowStride: outDim)
        let xRaw = (0..<(rows * inDim)).map { h16(Float(($0 % 41) - 20) * 0.025) }
        let yRaw = (0..<(rows * outDim)).map { h16(Float(($0 % 29) - 14) * 0.05) }
        let aVec = (0..<inDim).map { Float(($0 % 19) - 9) * 0.015 }
        let bVec = (0..<outDim).map { Float(($0 % 23) - 11) * 0.02 }
        h.arena.write(h.x, from: xRaw)
        h.arena.write(h.y, from: yRaw)
        h.arena.write(h.a, from: aVec)
        h.arena.write(h.b, from: bVec)

        let (cb, enc) = try XCTUnwrap(h.hal.begin())
        var ended = false
        defer { if !ended { enc.endEncoding() } }
        try QWNorm.encodeRank1AddF16(
            enc, hal: h.hal, x: h.x, a: h.a, b: h.b, y: h.y,
            rows: rows, inDim: inDim, outDim: outDim,
            xRowStride: inDim, yRowStride: outDim,
            uniformScale: 0.75
        )
        ended = true
        h.hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        let got = h.arena.read(h.y, as: UInt16.self, count: rows * outDim)
        var maxErr: Double = 0
        for r in 0..<rows {
            var dot: Double = 0
            for i in 0..<inDim {
                dot += Double(f16(xRaw[r * inDim + i])) * Double(aVec[i])
            }
            let coeff = 0.75 * dot
            for j in 0..<outDim {
                let idx = r * outDim + j
                let want = Double(f16(yRaw[idx])) + coeff * Double(bVec[j])
                maxErr = max(maxErr, abs(Double(f16(got[idx])) - want))
            }
        }
        XCTAssertLessThan(maxErr, 2e-3)
    }

    func testInterleavedGateLeavesQKVUntouchedAndPerRowScaleSkipsZeroRows() throws {
        let qHeads = 4, headDim = 32, outDim = qHeads * headDim
        let inDim = 256, kvCols = 64, yRowStride = outDim * 2 + kvCols, rows = 4
        let h = try makeHarness(inDim: inDim, outDim: outDim, rows: rows, yRowStride: yRowStride)
        let xRaw = (0..<(rows * inDim)).map { h16(Float(($0 % 17) - 8) * 0.05) }
        let yRaw = (0..<(rows * yRowStride)).map { h16(Float(($0 % 31) - 15) * 0.04) }
        let aVec = (0..<inDim).map { Float(($0 % 13) - 6) * 0.03 }
        let bVec = (0..<outDim).map { Float(($0 % 11) - 5) * 0.04 }
        let scales: [Float] = [0.0, 1.0, 0.5, 0.0]
        h.arena.write(h.x, from: xRaw)
        h.arena.write(h.y, from: yRaw)
        h.arena.write(h.a, from: aVec)
        h.arena.write(h.b, from: bVec)

        let (cb, enc) = try XCTUnwrap(h.hal.begin())
        var ended = false
        defer { if !ended { enc.endEncoding() } }
        try QWNorm.encodeRank1AddF16(
            enc, hal: h.hal, x: h.x, a: h.a, b: h.b, y: h.y,
            rows: rows, inDim: inDim, outDim: outDim,
            xRowStride: inDim, yRowStride: yRowStride,
            gateInterleaveHeadDim: headDim,
            perRowScales: scales
        )
        ended = true
        h.hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        let got = h.arena.read(h.y, as: UInt16.self, count: rows * yRowStride)
        for r in 0..<rows {
            let rowOff = r * yRowStride
            if scales[r] == 0 {
                XCTAssertEqual(Array(got[rowOff..<(rowOff + yRowStride)]), Array(yRaw[rowOff..<(rowOff + yRowStride)]))
                continue
            }
            var dot: Double = 0
            for i in 0..<inDim { dot += Double(f16(xRaw[r * inDim + i])) * Double(aVec[i]) }
            let coeff = Double(scales[r]) * dot
            for hd in 0..<qHeads {
                for d in 0..<headDim {
                    let qIdx = rowOff + hd * 2 * headDim + d
                    let gIdx = rowOff + (hd * 2 + 1) * headDim + d
                    XCTAssertEqual(got[qIdx], yRaw[qIdx], "Q slice must remain bit-identical")
                    let want = Double(f16(yRaw[gIdx])) + coeff * Double(bVec[hd * headDim + d])
                    XCTAssertLessThan(abs(Double(f16(got[gIdx])) - want), 2e-3)
                }
            }
            for k in (outDim * 2)..<yRowStride {
                XCTAssertEqual(got[rowOff + k], yRaw[rowOff + k], "KV tail must remain bit-identical")
            }
        }
    }

    func testUniformZeroScaleIsBitExactNoOp() throws {
        let inDim = 128, outDim = 128, rows = 2
        let h = try makeHarness(inDim: inDim, outDim: outDim, rows: rows, yRowStride: outDim)
        let xRaw = (0..<(rows * inDim)).map { h16(Float($0) * 0.01) }
        let yRaw = (0..<(rows * outDim)).map { h16(Float($0 % 23) * 0.07) }
        h.arena.write(h.x, from: xRaw)
        h.arena.write(h.y, from: yRaw)
        h.arena.write(h.a, from: [Float](repeating: 1.0, count: inDim))
        h.arena.write(h.b, from: [Float](repeating: 2.0, count: outDim))

        let (cb, enc) = try XCTUnwrap(h.hal.begin())
        var ended = false
        defer { if !ended { enc.endEncoding() } }
        try QWNorm.encodeRank1AddF16(
            enc, hal: h.hal, x: h.x, a: h.a, b: h.b, y: h.y,
            rows: rows, inDim: inDim, outDim: outDim,
            xRowStride: inDim, yRowStride: outDim,
            uniformScale: 0.0
        )
        ended = true
        h.hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let got = h.arena.read(h.y, as: UInt16.self, count: rows * outDim)
        XCTAssertEqual(got, yRaw)
    }
}
