// QWMLAIndexerSplitTests.swift — GPU parity of the split MLA indexer vs the fused kernel.

import XCTest
import Metal
@testable import QWAttn
import QWCore
import QWHAL
import QWQuant

/// The split indexer (pool-parallel MMA scoring + per-row select) must reproduce the
/// fused score+select kernel: same scores up to fp32 accumulation order, same top-K set.
final class QWMLAIndexerSplitTests: XCTestCase {
    func testSplitScoreSelectMatchesFused() throws {
        let geo = try QWMLAAttnOperatorTests.mlaGeometry()
        let hal = try QWHal(geometry: geo)
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable,
                          "MLA MMA indexer split kernel requires Metal 4 tensor hardware")
        let fused = try hal.pipeline("qwg_mla_indexer_score_select")
        let score = try hal.pipeline("qwg_mla_indexer_score_mma")
        let select = try hal.pipeline("qwg_mla_indexer_select")
        let heads = 32, dim = 128, qChannels = 64, qStride = qChannels + heads * dim
        let maxBlocks = 1024, topK = 64
        var rng = SystemRandomNumberGenerator()
        func rnd(_ n: Int, _ s: Float) -> [UInt16] {
            (0..<n).map { _ in QWQuant.f32tof16Bits(Float.random(in: -s...s, using: &rng)) }
        }
        func buf<T: BitwiseCopyable>(_ a: [T]) -> any MTLBuffer {
            QWMLAAttnOperatorTests.makeBuffer(a, device: hal.device)
        }
        // (pos0, T): identity rows below top-K, a row crossing it, and a long context with a ragged pool tile.
        for (pos0, rows) in [(200, 70), (3000, 5), (4011, 3)] {
            let q = buf(rnd(rows * qStride, 0.5))
            let w = buf((0..<(rows * heads)).map { _ in Float.random(in: 0...1, using: &rng) })
            let keys = buf(rnd(maxBlocks * dim, 1.0))
            var params: [UInt32] = [UInt32(rows), UInt32(pos0), UInt32(qChannels), UInt32(heads), UInt32(dim),
                                    UInt32(topK), UInt32(topK), UInt32(maxBlocks)]
            var results: [(scores: [Float], lists: [[Int32]])] = []
            for split in [false, true] {
                let scores = buf([Float](repeating: -1, count: rows * maxBlocks))
                let list = buf([Int32](repeating: -1, count: rows * topK))
                let count = buf([Int32](repeating: -1, count: rows))
                guard let (cb, enc) = hal.begin() else { XCTFail("hal.begin"); return }
                for (i, b) in [q, w, keys, scores, list, count].enumerated() { enc.setBuffer(b, offset: 0, index: i) }
                enc.setBytes(&params, length: params.count * 4, index: 6)
                let tg = MTLSize(width: 256, height: 1, depth: 1)
                if split {
                    enc.setComputePipelineState(score)
                    let maxPools = (pos0 + rows) / 4
                    enc.dispatchThreadgroups(MTLSize(width: (maxPools + 63) / 64, height: rows, depth: 1), threadsPerThreadgroup: tg)
                    enc.setComputePipelineState(select)
                } else {
                    enc.setComputePipelineState(fused)
                }
                enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: tg)
                hal.end(cb, enc)
                cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
                let sp = scores.contents().bindMemory(to: Float.self, capacity: rows * maxBlocks)
                let lp = list.contents().bindMemory(to: Int32.self, capacity: rows * topK)
                let cp = count.contents().bindMemory(to: Int32.self, capacity: rows)
                var lists: [[Int32]] = []
                for t in 0..<rows {
                    XCTAssertEqual(Int(cp[t]), min(topK, (pos0 + t + 1) / 4), "count t=\(t)")
                    lists.append(Array(UnsafeBufferPointer(start: lp + t * topK, count: Int(cp[t]))))
                }
                results.append((Array(UnsafeBufferPointer(start: sp, count: rows * maxBlocks)), lists))
            }
            for t in 0..<rows {
                let nPools = (pos0 + t + 1) / 4
                if nPools <= topK {
                    XCTAssertEqual(results[0].lists[t], results[1].lists[t], "identity t=\(t)")
                    continue
                }
                var worst: Float = 0, peak: Float = 0
                for i in 0..<nPools {
                    let a = results[0].scores[t * maxBlocks + i], b = results[1].scores[t * maxBlocks + i]
                    worst = max(worst, abs(a - b))
                    peak = max(peak, abs(a))
                }
                XCTAssertGreaterThan(peak, 0.1, "pos0=\(pos0) t=\(t)")
                XCTAssertLessThan(worst, 1e-3 * peak, "pos0=\(pos0) t=\(t)")
                let overlap = Set(results[0].lists[t]).intersection(results[1].lists[t]).count
                XCTAssertGreaterThanOrEqual(overlap, topK - 2, "pos0=\(pos0) t=\(t)")
            }
        }
    }

    func testParallel8TGTopKMatchesSingleTGSelectBitExact() throws {
        let geo = try QWMLAAttnOperatorTests.mlaGeometry()
        let hal = try QWHal(geometry: geo)
        let select = try hal.pipeline("qwg_mla_indexer_select")
        let partPSO = try hal.pipeline("qwg_mla_indexer_topk_part")
        let mergePSO = try hal.pipeline("qwg_mla_indexer_topk_merge")
        func buf<T: BitwiseCopyable>(_ a: [T]) -> any MTLBuffer {
            QWMLAAttnOperatorTests.makeBuffer(a, device: hal.device)
        }
        // Cover standard DSA (in-register m<=4096 at 49K, ties + trailing window) and KeyCompressor expandGroups.
        let cases: [(rows: Int, pos0: Int, topK: Int, win: Int, pShift: Int, expand: Bool)] = [
            (2, 10_240, 2048, 64, 0, false),
            (1, 49_152, 2048, 64, 0, false),
            (2, 40_960, 2048, 0, 2, true),
        ]
        for c in cases {
            let maxPools = (c.pos0 + c.rows + 1) >> c.pShift
            let listStride = c.topK + c.win + 8
            var scoreArr = [Float](repeating: 0, count: c.rows * maxPools)
            for t in 0..<c.rows {
                for i in 0..<maxPools {
                    // Quantized to 256 discrete levels to exercise heavy tie-breaking across all 16 partitions.
                    let bucket = ((i * 2654435761 ^ (t * 97 + 13)) & 0xFF)
                    scoreArr[t * maxPools + i] = Float(bucket) * 0.125
                }
            }
            let scoresBuf = buf(scoreArr)
            let refList = buf([Int32](repeating: -99, count: c.rows * listStride))
            let refCnt = buf([Int32](repeating: -1, count: c.rows))
            let parList = buf([Int32](repeating: -99, count: c.rows * listStride))
            let parCnt = buf([Int32](repeating: -1, count: c.rows))
            let partS = buf([UInt32](repeating: 0, count: c.rows * 8 * c.topK))
            let partI = buf([UInt32](repeating: 0, count: c.rows * 8 * c.topK))
            let packedHeads: UInt32 = 32 | 0x1000 | (c.expand ? 0x2000 : 0) | (UInt32(c.pShift) << 8) | (UInt32(c.win) << 16)
            var params: [UInt32] = [UInt32(c.rows), UInt32(c.pos0), 0, packedHeads, 128,
                                    UInt32(c.topK), UInt32(listStride), UInt32(maxPools)]
            guard let (cb, enc) = hal.begin() else { XCTFail("hal.begin"); return }
            let tg = MTLSize(width: 256, height: 1, depth: 1)
            enc.setComputePipelineState(select)
            enc.setBuffer(scoresBuf, offset: 0, index: 3)
            enc.setBuffer(refList, offset: 0, index: 4)
            enc.setBuffer(refCnt, offset: 0, index: 5)
            enc.setBytes(&params, length: params.count * 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: c.rows, height: 1, depth: 1), threadsPerThreadgroup: tg)
            enc.setComputePipelineState(partPSO)
            enc.setBuffer(scoresBuf, offset: 0, index: 3)
            enc.setBuffer(partS, offset: 0, index: 4)
            enc.setBuffer(partI, offset: 0, index: 5)
            enc.setBytes(&params, length: params.count * 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: 8, height: c.rows, depth: 1), threadsPerThreadgroup: tg)
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(mergePSO)
            enc.setBuffer(partS, offset: 0, index: 0)
            enc.setBuffer(partI, offset: 0, index: 1)
            enc.setBuffer(parList, offset: 0, index: 4)
            enc.setBuffer(parCnt, offset: 0, index: 5)
            enc.setBytes(&params, length: params.count * 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: c.rows, height: 1, depth: 1), threadsPerThreadgroup: tg)
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let rC = refCnt.contents().bindMemory(to: Int32.self, capacity: c.rows)
            let pC = parCnt.contents().bindMemory(to: Int32.self, capacity: c.rows)
            let rL = refList.contents().bindMemory(to: Int32.self, capacity: c.rows * listStride)
            let pL = parList.contents().bindMemory(to: Int32.self, capacity: c.rows * listStride)
            for t in 0..<c.rows {
                XCTAssertEqual(pC[t], rC[t], "count mismatch pos0=\(c.pos0) expand=\(c.expand) t=\(t)")
                let cnt = Int(rC[t])
                let a = Array(UnsafeBufferPointer(start: rL + t * listStride, count: cnt))
                let b = Array(UnsafeBufferPointer(start: pL + t * listStride, count: cnt))
                XCTAssertEqual(b, a, "0-ULP index list mismatch pos0=\(c.pos0) expand=\(c.expand) t=\(t)")
            }
        }
    }
}
