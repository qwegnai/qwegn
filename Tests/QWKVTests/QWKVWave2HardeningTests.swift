// QWKVWave2HardeningTests.swift — Tests FP16 scale-zero quant, aux overflow, seq ID guards, and finish order.
import Foundation
import Metal
import XCTest
@testable import QWKV
import QWCore
import QWHAL
import QWAlloc

final class QWKVWave2HardeningTests: XCTestCase {
    private static let layers = [0, 1, 2, 3]

    func testQuantizeQ8AndQ4ZeroAndSubnormalInputNeverProducesNaN() throws {
        let kvHeads = 4
        let headDim = 256
        let total = kvHeads * headDim
        let zeros = [Float](repeating: 0.0, count: total)
        let tiny = (0..<total).map { ($0 % 2 == 0) ? Float(1e-9) : Float(-1e-9) }
        let constant = [Float](repeating: 3.25, count: total)

        for input in [zeros, tiny, constant] {
            var q8 = [Int8](repeating: 127, count: total)
            var s8 = [Float16](repeating: 0, count: kvHeads)
            try QWKVCompressedLayout.quantizeQ8(
                input: input, qOut: &q8, scalesOut: &s8, kvHeads: kvHeads, headDim: headDim
            )
            var deq8 = [Float](repeating: .nan, count: total)
            try QWKVCompressedLayout.dequantizeQ8(
                qIn: q8, scalesIn: s8, out: &deq8, kvHeads: kvHeads, headDim: headDim
            )
            for s in s8 {
                XCTAssertTrue(Float(s).isFinite && Float(s) >= 6.103515625e-5)
            }
            for v in deq8 { XCTAssertTrue(v.isFinite) }

            let groupsPerHead = (headDim + 127) / 128
            var q4 = [UInt8](repeating: 0xFF, count: total / 2)
            var s4 = [Float16](repeating: 0, count: kvHeads * groupsPerHead)
            var m4 = [Float16](repeating: 0, count: kvHeads * groupsPerHead)
            try QWKVCompressedLayout.quantizeQ4(
                input: input, qOut: &q4, scalesOut: &s4, minsOut: &m4, kvHeads: kvHeads, headDim: headDim
            )
            var deq4 = [Float](repeating: .nan, count: total)
            try QWKVCompressedLayout.dequantizeQ4(
                qIn: q4, scalesIn: s4, minsIn: m4, out: &deq4, kvHeads: kvHeads, headDim: headDim
            )
            for s in s4 {
                XCTAssertTrue(Float(s).isFinite && Float(s) >= 6.103515625e-5)
            }
            for v in deq4 { XCTAssertTrue(v.isFinite) }
        }

        var q8Zero = [Int8](repeating: 127, count: total)
        var s8Zero = [Float16](repeating: 0, count: kvHeads)
        try QWKVCompressedLayout.quantizeQ8(
            input: zeros, qOut: &q8Zero, scalesOut: &s8Zero, kvHeads: kvHeads, headDim: headDim
        )
        XCTAssertTrue(q8Zero.allSatisfy { $0 == 0 })

        var q4Const = [UInt8](repeating: 0xFF, count: total / 2)
        var s4Const = [Float16](repeating: 0, count: kvHeads * 2)
        var m4Const = [Float16](repeating: 0, count: kvHeads * 2)
        try QWKVCompressedLayout.quantizeQ4(
            input: zeros, qOut: &q4Const, scalesOut: &s4Const, minsOut: &m4Const, kvHeads: kvHeads, headDim: headDim
        )
        XCTAssertTrue(q4Const.allSatisfy { $0 == 0 })
    }

    func testInvalidSeqIDRejectedBeforeMutatingNextSeqOrFreeList() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Metal HAL")
        let hal = try QWHal(geometry: .qwen38_27b)
        let pageBytes = QWKVCache.pageBytes(mode: .f16, geometry: .qwen38_27b)
        let tables = QWKVCache.tableSlotBytes * 2 * Self.layers.count * QWKVCache.maxSeqs
        let poolBytes = pageBytes * QWKVCache.maxSeqs * Self.layers.count * 2
        let arena = try QWArena(hal: hal, weights: 0, activations: 0, kv: poolBytes + tables, gdnStates: 0)
        let cache = try QWKVCache(hal: hal, arena: arena, layers: Self.layers, mode: .f16, geometry: .qwen38_27b)

        let live = try cache.allocate(promptTokens: 1)
        XCTAssertThrowsError(try cache.allocate(QWKVSeqID(QWKVCache.maxSeqs), promptTokens: 1))
        XCTAssertThrowsError(try cache.allocate(live.seq, promptTokens: 1))

        // nextSeq starts at 1 (IDs 1..<maxSeqs auto-assigned), plus explicit ID 0 gives full maxSeqs slots.
        var others: [QWKVHandle] = [try cache.allocate(0, promptTokens: 1)]
        for _ in 0..<(QWKVCache.maxSeqs - 2) {
            let h = try cache.allocate(promptTokens: 1)
            XCTAssertNotEqual(h.seq, live.seq)
            others.append(h)
        }
        XCTAssertThrowsError(try cache.allocate(promptTokens: 1))
        for h in others { cache.finish(h) }
        cache.finish(live)
        XCTAssertEqual(cache.freePageCount, cache.totalPages)
    }

    func testMultiBufferAuxSubAllocatorReceivesOverflowPools() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Metal HAL")
        let hal = try QWHal(geometry: .qwen38_27b)
        let pageBytes = QWKVCache.pageBytes(mode: .f16, geometry: .qwen38_27b)
        let poolBytes = qwAlignUp(pageBytes * 2, 256)
        let tables = QWKVCache.tableSlotBytes * 2 * Self.layers.count * QWKVCache.maxSeqs
        let kBuf = try XCTUnwrap(hal.device.makeBuffer(length: poolBytes * 3, options: .storageModeShared))
        let vBuf = try XCTUnwrap(hal.device.makeBuffer(length: poolBytes * 3, options: .storageModeShared))
        let auxBuf = try XCTUnwrap(hal.device.makeBuffer(length: poolBytes * 2 + tables, options: .storageModeShared))
        let kSub = QWSubAllocator(region: QWMRegion(buffer: kBuf, base: 0, length: kBuf.length))
        let vSub = QWSubAllocator(region: QWMRegion(buffer: vBuf, base: 0, length: vBuf.length))
        let auxSub = QWSubAllocator(region: QWMRegion(buffer: auxBuf, base: 0, length: auxBuf.length))

        let cache = try QWKVCache(
            hal: hal, subAllocator: kSub, vSubAllocator: vSub, auxSubAllocator: auxSub,
            layers: Self.layers, mode: .f16, geometry: .qwen38_27b
        )
        let h = try cache.allocate(promptTokens: 256)
        defer { cache.finish(h) }
        for l in [0, 1, 2] {
            let views = try cache.layerViews(h, layer: l)
            XCTAssertTrue(views.k.pool.buffer === kBuf)
            XCTAssertTrue(views.v.pool.buffer === vBuf)
        }
        let overflowViews = try cache.layerViews(h, layer: 3)
        XCTAssertTrue(overflowViews.k.pool.buffer === auxBuf)
        XCTAssertTrue(overflowViews.v.pool.buffer === auxBuf)
    }

    func testFinishReleasesRolledBackPinsAndSharedPagesWithoutLeak() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Metal HAL")
        let hal = try QWHal(geometry: .qwen38_27b)
        let pageBytes = QWKVCache.pageBytes(mode: .f16, geometry: .qwen38_27b)
        let tables = QWKVCache.tableSlotBytes * 2 * Self.layers.count * QWKVCache.maxSeqs
        let poolBytes = pageBytes * 6 * Self.layers.count * 2
        let arena = try QWArena(hal: hal, weights: 0, activations: 0, kv: poolBytes + tables, gdnStates: 0)
        let cache = try QWKVCache(hal: hal, arena: arena, layers: Self.layers, mode: .f16, geometry: .qwen38_27b)

        let donor = try cache.allocate(promptTokens: 256)
        cache.markWritten(donor, upTo: 256)
        let prefix = try cache.captureSharedPrefix(donor)

        let adopter = try cache.allocate(adopting: prefix, promptTokens: 512)
        cache.markWritten(adopter, upTo: 512)
        let snap = try cache.snapshot(adopter)
        try cache.rollback(adopter, by: 256)

        cache.finish(adopter)
        cache.release(snap)
        cache.finish(donor)
        cache.releaseSharedPrefix(prefix)
        XCTAssertEqual(cache.freePageCount, cache.totalPages)
    }

    func testQuantizeQ8AndQ4NaNAndInfProduceFiniteHeadersAndZeroLanes() throws {
        let kvHeads = 2, headDim = 256, total = kvHeads * headDim
        var mixed = (0..<total).map { Float(($0 % 29) - 14) * 0.25 }
        let badIndices = [0, 1, 7, 127, 128, 255, 256, 383]
        for (k, idx) in badIndices.enumerated() {
            mixed[idx] = k % 3 == 0 ? .nan : (k % 3 == 1 ? .infinity : -.infinity)
        }
        // Head 1 second group [384..511] is all-NaN to catch half(1e30f) -> +Inf bugs.
        for idx in 384..<512 { mixed[idx] = .nan }
        let allNaN = [Float](repeating: .nan, count: total)

        for (label, input, checkBad) in [("mixed", mixed, true), ("allNaN", allNaN, false)] {
            var q8 = [Int8](repeating: 99, count: total)
            var s8 = [Float16](repeating: .nan, count: kvHeads)
            try QWKVCompressedLayout.quantizeQ8(input: input, qOut: &q8, scalesOut: &s8, kvHeads: kvHeads, headDim: headDim)
            for s in s8 { XCTAssertTrue(Float(s).isFinite && Float(s) >= 6.103515625e-5, "\(label) q8 scale \(s)") }
            if checkBad {
                for idx in badIndices { XCTAssertEqual(q8[idx], 0, "\(label) q8 bad lane \(idx)") }
            } else {
                XCTAssertTrue(q8.allSatisfy { $0 == 0 }, "\(label) q8 all-NaN payload must be zero")
            }

            let groups = kvHeads * (headDim / 128)
            var q4 = [UInt8](repeating: 0xFF, count: total / 2)
            var s4 = [Float16](repeating: .nan, count: groups)
            var m4 = [Float16](repeating: .nan, count: groups)
            try QWKVCompressedLayout.quantizeQ4(input: input, qOut: &q4, scalesOut: &s4, minsOut: &m4, kvHeads: kvHeads, headDim: headDim)
            for g in 0..<groups {
                XCTAssertTrue(Float(s4[g]).isFinite && Float(s4[g]) >= 6.103515625e-5, "\(label) q4 scale[\(g)]=\(s4[g])")
                XCTAssertTrue(Float(m4[g]).isFinite, "\(label) q4 min[\(g)]=\(m4[g])")
            }
            if checkBad {
                XCTAssertEqual(Float(m4[3]), 0.0, "\(label) all-NaN group min must reset to 0")
                for idx in badIndices {
                    let nib = (idx & 1) == 0 ? (q4[idx >> 1] & 0x0F) : (q4[idx >> 1] >> 4)
                    XCTAssertEqual(nib, 0, "\(label) q4 bad lane \(idx)")
                }
            } else {
                XCTAssertTrue(q4.allSatisfy { $0 == 0 }, "\(label) q4 all-NaN payload must be zero")
                XCTAssertTrue(m4.allSatisfy { Float($0) == 0.0 }, "\(label) q4 all-NaN mins must be zero")
            }
        }
    }

    func testGPUKVWritersSanitizeNaNAndMatchCPUReferenceBitExact() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Metal HAL")
        let tiny = try QWKVGeneralWriterTests.tinyGeometry()
        let cases: [(name: String, geometry: QWModelGeometry, kernel: String)] = [
            ("frozen_4x256", .qwen38_27b, "qwg_kv_paged_write"),
            ("general_2x128", tiny, "qwg_kv_paged_write_general"),
        ]
        for tc in cases {
            let hal = try QWHal(geometry: tc.geometry)
            let pso = try hal.pipeline(tc.kernel)
            let kvH = tc.geometry.kvHeads, hd = tc.geometry.headDim, rowElems = kvH * hd
            let T = 2
            var kHalf = [Float16](repeating: 0, count: T * rowElems)
            var vHalf = [Float16](repeating: 0, count: T * rowElems)
            for e in 0..<rowElems {
                kHalf[e] = Float16(Float((e % 31) - 15) * 0.25)
                vHalf[e] = Float16(Float(((e * 3) % 27) - 13) * 0.25)
            }
            for idx in [0, 1, 7, 15, hd - 1, hd, rowElems - 1] {
                kHalf[idx] = (idx % 3 == 0) ? .nan : (idx % 3 == 1 ? .infinity : -.infinity)
                vHalf[idx] = (idx % 2 == 0) ? .nan : -.infinity
            }
            for e in 0..<rowElems {
                kHalf[rowElems + e] = .nan
                vHalf[rowElems + e] = .nan
            }
            let kBits = kHalf.map(\.bitPattern), vBits = vHalf.map(\.bitPattern)
            let kBuf = try XCTUnwrap(hal.device.makeBuffer(length: kBits.count * 2, options: .storageModeShared))
            let vBuf = try XCTUnwrap(hal.device.makeBuffer(length: vBits.count * 2, options: .storageModeShared))
            let kDst = kBuf.contents(), vDst = vBuf.contents()
            withExtendedLifetime(kBuf) {
                kBits.withUnsafeBytes { raw in
                    if let base = raw.baseAddress { kDst.copyMemory(from: base, byteCount: raw.count) }
                }
            }
            withExtendedLifetime(vBuf) {
                vBits.withUnsafeBytes { raw in
                    if let base = raw.baseAddress { vDst.copyMemory(from: base, byteCount: raw.count) }
                }
            }
            let table = try XCTUnwrap(hal.device.makeBuffer(length: 4, options: .storageModeShared))
            table.contents().bindMemory(to: Int32.self, capacity: 1).pointee = 0

            for (mode, modeU32): (QWKVMode, UInt32) in [(.q8, 1), (.q4, 2)] {
                let layout = QWKVCompressedLayout(mode: mode, geometry: tc.geometry)
                let pageBytes = QWKVCache.pageBytes(mode: mode, geometry: tc.geometry)
                let kPool = try XCTUnwrap(hal.device.makeBuffer(length: pageBytes, options: .storageModeShared))
                let vPool = try XCTUnwrap(hal.device.makeBuffer(length: pageBytes, options: .storageModeShared))
                memset(kPool.contents(), 0xAA, pageBytes)
                memset(vPool.contents(), 0xAA, pageBytes)

                let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
                let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
                enc.setComputePipelineState(pso)
                enc.setBuffer(kPool, offset: 0, index: 0)
                enc.setBuffer(vPool, offset: 0, index: 1)
                enc.setBuffer(table, offset: 0, index: 2)
                enc.setBuffer(table, offset: 0, index: 3)
                enc.setBuffer(kBuf, offset: 0, index: 4)
                enc.setBuffer(vBuf, offset: 0, index: 5)
                enc.setUInt32s(0, T, startIndex: 6)
                var qMode = modeU32
                enc.setBytes(&qMode, length: 4, index: 8)
                enc.dispatchCheckedThreadgroups(MTLSize(width: kvH, height: T, depth: 1),
                                                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1),
                                                pipeline: pso)
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                XCTAssertEqual(cb.status, .completed, "\(tc.name) \(mode): \(String(describing: cb.error))")

                for tok in 0..<T {
                    let kRow = kHalf[(tok * rowElems)..<((tok + 1) * rowElems)].map(Float.init)
                    let vRow = vHalf[(tok * rowElems)..<((tok + 1) * rowElems)].map(Float.init)
                    for (tag, row, pool) in [("K", kRow, kPool), ("V", vRow, vPool)] {
                        let base = pool.contents()
                        if mode == .q8 {
                            var refQ = [Int8](repeating: 0, count: rowElems)
                            var refS = [Float16](repeating: 0, count: kvH)
                            try QWKVCompressedLayout.quantizeQ8(input: row, qOut: &refQ, scalesOut: &refS, kvHeads: kvH, headDim: hd)
                            let qPtr = base.advanced(by: tok * rowElems).assumingMemoryBound(to: Int8.self)
                            let sPtr = base.advanced(by: layout.dataBytesPerPage + tok * kvH * 2).assumingMemoryBound(to: Float16.self)
                            let gpuQ = (0..<rowElems).map { qPtr[$0] }
                            let gpuS = (0..<kvH).map { sPtr[$0] }
                            XCTAssertEqual(gpuQ, refQ, "\(tc.name) q8 \(tag) tok=\(tok) payload mismatch")
                            XCTAssertEqual(gpuS.map(\.bitPattern), refS.map(\.bitPattern), "\(tc.name) q8 \(tag) tok=\(tok) scale mismatch")
                        } else {
                            let groups = kvH * max(1, (hd + 127) / 128)
                            var refQ = [UInt8](repeating: 0, count: rowElems / 2)
                            var refS = [Float16](repeating: 0, count: groups)
                            var refM = [Float16](repeating: 0, count: groups)
                            try QWKVCompressedLayout.quantizeQ4(input: row, qOut: &refQ, scalesOut: &refS, minsOut: &refM, kvHeads: kvH, headDim: hd)
                            let qPtr = base.advanced(by: tok * (rowElems / 2)).assumingMemoryBound(to: UInt8.self)
                            let gpuQ = (0..<(rowElems / 2)).map { qPtr[$0] }
                            let hdr = base.advanced(by: layout.dataBytesPerPage + tok * groups * 4).assumingMemoryBound(to: Float16.self)
                            let gpuS = (0..<groups).map { hdr[2 * $0] }
                            let gpuM = (0..<groups).map { hdr[2 * $0 + 1] }
                            XCTAssertEqual(gpuQ, refQ, "\(tc.name) q4 \(tag) tok=\(tok) payload mismatch")
                            XCTAssertEqual(gpuS.map(\.bitPattern), refS.map(\.bitPattern), "\(tc.name) q4 \(tag) tok=\(tok) scale mismatch")
                            XCTAssertEqual(gpuM.map(\.bitPattern), refM.map(\.bitPattern), "\(tc.name) q4 \(tag) tok=\(tok) min mismatch")
                        }
                    }
                }
            }
        }
    }
}
