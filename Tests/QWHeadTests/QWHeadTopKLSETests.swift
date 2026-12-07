// QWHeadTopKLSETests.swift — 0-ULP GPU vs FP64 log_softmax parity for qwg_head_lse_{part,merge}_topk.
import Foundation
import Metal
import XCTest
@testable import QWHead
import QWAlloc
import QWCore
import QWHAL

final class QWHeadTopKLSETests: XCTestCase {
    private func makeHal() throws -> QWHal {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true",
            "Metal GPU tests skip on virtualized CI runners"
        )
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("no Metal device") }
        return try QWHal(geometry: .qwen38_27b)
    }

    private static func fp64ReferenceTopK(
        logits: [Float],
        rows: Int,
        vocab: Int,
        stride: Int,
        topK: Int
    ) -> (ids: [Int32], lpBits: [UInt16], nonFiniteRows: UInt32) {
        var ids = [Int32](repeating: 0, count: rows * topK)
        var lpBits = [UInt16](repeating: 0, count: rows * topK)
        var badRows: UInt32 = 0
        for r in 0..<rows {
            let base = r * stride
            var rowFinite = true
            var maxVal = -Double.infinity
            for v in 0..<vocab {
                let x = logits[base + v]
                if !x.isFinite {
                    rowFinite = false
                } else {
                    maxVal = max(maxVal, Double(x))
                }
            }
            if !rowFinite {
                badRows += 1
                continue
            }
            var sumExp = 0.0
            for v in 0..<vocab {
                sumExp += Foundation.exp(Double(logits[base + v]) - maxVal)
            }
            let logZ = maxVal + Foundation.log(sumExp)
            var order = Array(0..<vocab)
            order.sort { a, b in
                let la = logits[base + a], lb = logits[base + b]
                return la != lb ? la > lb : a < b
            }
            for j in 0..<topK {
                let idx = order[j]
                ids[r * topK + j] = Int32(idx)
                let lp = max(-65504.0, Double(logits[base + idx]) - logZ)
                lpBits[r * topK + j] = Float16(lp).bitPattern
            }
        }
        return (ids, lpBits, badRows)
    }

    private func runGPUTopKLSE(
        hal: QWHal,
        logits: [Float],
        rows: Int,
        vocab: Int,
        stride: Int? = nil,
        topK: Int
    ) throws -> (ids: [Int32], lpBits: [UInt16], nonFinite: UInt32) {
        let effStride = stride ?? vocab
        let layout = try QWHead.topKLSEScratchLayout(rows: rows, vocab: vocab, topK: topK)
        guard let scratch = hal.device.makeBuffer(length: max(64, layout.totalBytes), options: .storageModeShared) else {
            throw XCTSkip("failed allocating scratch buffer")
        }
        let actBytes = rows * effStride * 4 + rows * topK * 8 + 4096
        let arena = try QWArena(hal: hal, weights: 0, activations: actBytes, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let logitsT = try act.allocate(QWTensorShape([rows * effStride], .f32))
        arena.write(logitsT, from: logits)
        let outIds = try act.allocate(QWTensorShape([rows * topK], .i32))
        let outLps = try act.allocate(QWTensorShape([rows * topK], .f16))
        let nonFin = try act.allocate(QWTensorShape([1], .i32))
        arena.write(nonFin, from: [UInt32(0)])

        guard let (cb, enc) = hal.begin() else { throw XCTSkip("no cmdbuffer") }
        try QWHead.encodeTopKLSE(
            enc,
            hal: hal,
            logits: logitsT,
            scratch: scratch,
            outIndices: outIds,
            outLogprobsF16: outLps,
            nonFiniteCount: nonFin,
            rows: rows,
            vocab: vocab,
            topK: topK,
            logitsStride: effStride
        )
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        let ids = arena.read(outIds, as: Int32.self, count: rows * topK)
        let lpBits = arena.read(outLps, as: UInt16.self, count: rows * topK)
        let bad = arena.cpuPointer(of: nonFin).load(as: UInt32.self)
        return (ids, lpBits, bad)
    }

    func testZeroULPParityAcrossShapesAndLargeVocabK256() throws {
        let hal = try makeHal()
        let cases: [(rows: Int, vocab: Int, stride: Int, topK: Int)] = [
            (3, 64, 64, 16),
            (2, 100, 128, 100),
            (2, 5000, 5120, 64),
            (2, 16384, 16384, 128),
            (1, 20000, 20480, 256),
        ]
        var state: UInt64 = 0x5EED_CAFE_1234_5678
        func nextFloat() -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            let u = Float(UInt32(truncatingIfNeeded: state >> 40)) / Float(1 << 24)
            return (u - 0.5) * 16.0
        }
        for c in cases {
            var logits = [Float](repeating: 0, count: c.rows * c.stride)
            for r in 0..<c.rows {
                for v in 0..<c.vocab {
                    logits[r * c.stride + v] = nextFloat()
                }
                // Poison padded tail beyond vocab with +Inf to prove logitsStride excludes it.
                for v in c.vocab..<c.stride {
                    logits[r * c.stride + v] = .infinity
                }
            }
            let ref = Self.fp64ReferenceTopK(logits: logits, rows: c.rows, vocab: c.vocab, stride: c.stride, topK: c.topK)
            let got = try runGPUTopKLSE(hal: hal, logits: logits, rows: c.rows, vocab: c.vocab, stride: c.stride, topK: c.topK)
            XCTAssertEqual(got.nonFinite, 0, "unexpected nonFinite for \(c)")
            XCTAssertEqual(got.ids, ref.ids, "top-K ID mismatch for \(c)")
            XCTAssertEqual(got.lpBits, ref.lpBits, "0-ULP FP16 logprob mismatch for \(c)")
        }
    }

    func testThousandWayTieLowestIDAndNegZeroCanonicalization() throws {
        let hal = try makeHal()
        let vocab = 12_288 // 3 partitions
        let topK = 64
        let rows = 2
        var logits = [Float](repeating: -4.0, count: rows * vocab)
        // Row 0: 1,000-way tie at +5.25 scattered across all 3 partitions.
        var tiePositions: [Int] = []
        for i in 0..<1000 {
            let idx = (i * 11 + 7) % vocab
            logits[idx] = 5.25
            tiePositions.append(idx)
        }
        // Row 1: mix of -0.0 and +0.0 as top values (ties must break strictly by lowest ID).
        for v in 0..<vocab {
            logits[vocab + v] = -3.0
        }
        for i in 0..<200 {
            let idx = 100 + i * 50
            logits[vocab + idx] = (i % 2 == 0) ? -0.0 : 0.0
        }
        let ref = Self.fp64ReferenceTopK(logits: logits, rows: rows, vocab: vocab, stride: vocab, topK: topK)
        let got = try runGPUTopKLSE(hal: hal, logits: logits, rows: rows, vocab: vocab, topK: topK)
        XCTAssertEqual(got.nonFinite, 0)
        XCTAssertEqual(got.ids, ref.ids)
        XCTAssertEqual(got.lpBits, ref.lpBits)
    }

    func testLargeVocabPathBAndNonFiniteDetection() throws {
        let hal = try makeHal()
        // Path B: V = 70,000 -> P = 18, topK = 256 -> totalM = 4,608 > 4,096!
        let vocab = 70_000
        let topK = 256
        let rows = 3
        var logits = [Float](repeating: -20.0, count: rows * vocab)
        // Row 0: all 256 top winners placed in partition 0 + 300-way tie at boundary.
        for i in 0..<200 { logits[i] = 10.0 - Float(i) * 0.01 }
        for i in 0..<300 { logits[200 + i * 200] = 7.5 }
        // Row 1: contains a single NaN in a late partition.
        logits[vocab + 65_432] = .nan
        // Row 2: contains -Infinity.
        logits[2 * vocab + 1234] = -.infinity

        let ref0 = Self.fp64ReferenceTopK(
            logits: Array(logits[0..<vocab]), rows: 1, vocab: vocab, stride: vocab, topK: topK
        )
        let got = try runGPUTopKLSE(hal: hal, logits: logits, rows: rows, vocab: vocab, topK: topK)
        XCTAssertEqual(got.nonFinite, 2, "expected exactly 2 non-finite rows (NaN and -Inf)")
        XCTAssertEqual(Array(got.ids[0..<topK]), ref0.ids)
        XCTAssertEqual(Array(got.lpBits[0..<topK]), ref0.lpBits)
    }
}
