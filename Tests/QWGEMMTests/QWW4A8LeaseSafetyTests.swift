// QWW4A8LeaseSafetyTests.swift — Verify monotonic-epoch QWA8QuantLease safety across
// T=2..8 usesDirectA16 skips, sibling lease reuse, invalidation, cross-layer arena overwrites, and multi-chunking.
import Foundation
import Metal
import XCTest
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWQuant

final class QWW4A8LeaseSafetyTests: XCTestCase {
    private static func tileBytes(group: Int) -> Int {
        (group / 32) * 32 * 8 + 64
    }

    private static func packTile16(
        q: [UInt8], scale: [Float16], offset: [Float16],
        n: Int, k: Int, group: Int, into dst: UnsafeMutableRawPointer
    ) {
        let tilesN = n / 16
        let subs = group / 32
        let qsBytes = subs * 32 * 8
        let tBytes = qsBytes + 64
        let kg = k / group
        for tn in 0..<tilesN {
            for g in 0..<kg {
                let tilePtr = dst.advanced(by: (tn * kg + g) * tBytes)
                let qsPtr = tilePtr.assumingMemoryBound(to: SIMD2<UInt32>.self)
                let sbPtr = tilePtr.advanced(by: qsBytes).assumingMemoryBound(to: UInt16.self)
                for r in 0..<16 {
                    let row = tn * 16 + r
                    sbPtr[r * 2 + 0] = scale[row * kg + g].bitPattern
                    sbPtr[r * 2 + 1] = offset[row * kg + g].bitPattern
                }
                for sub in 0..<subs {
                    for lane in 0..<32 {
                        let qid = lane >> 2
                        let fm = (qid & 4) | ((lane >> 1) & 3)
                        let fn = ((qid & 2) | (lane & 1)) * 4
                        var wx: UInt32 = 0
                        var wy: UInt32 = 0
                        let r0 = tn * 16 + fm
                        let r1 = r0 + 8
                        let kBase = g * group + sub * 32 + fn
                        for j in 0..<4 {
                            let b0Lo = UInt32(q[r0 * k + kBase + j] & 0xF)
                            let b0Hi = UInt32(q[r0 * k + kBase + 16 + j] & 0xF)
                            let b1Lo = UInt32(q[r1 * k + kBase + j] & 0xF)
                            let b1Hi = UInt32(q[r1 * k + kBase + 16 + j] & 0xF)
                            wx |= ((b0Lo | (b0Hi << 4)) << (j * 8))
                            wy |= ((b1Lo | (b1Hi << 4)) << (j * 8))
                        }
                        qsPtr[sub * 32 + lane] = SIMD2<UInt32>(wx, wy)
                    }
                }
            }
        }
    }

    private static func makeWeight(
        arena: QWArena, n: Int, k: Int, group: Int, seed: UInt64
    ) throws -> QWWeightView {
        let kg = k / group
        var state = seed
        func next() -> UInt64 {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17
            return state
        }
        var q = [UInt8](repeating: 0, count: n * k)
        var sc = [Float16](repeating: 0, count: n * kg)
        var off = [Float16](repeating: 0, count: n * kg)
        for i in 0..<q.count { q[i] = UInt8(next() & 0xF) }
        for i in 0..<sc.count {
            sc[i] = Float16(Float(Int(next() % 300) + 20) * 0.0001)
            off[i] = Float16(-Float(Int(next() % 120)) * 0.1)
        }
        let wBytes = (n / 16) * kg * tileBytes(group: group)
        let blocks = try arena.weightsRegion().allocate(QWTensorShape([wBytes / 2], .f16))
        packTile16(q: q, scale: sc, offset: off, n: n, k: k, group: group, into: arena.cpuPointer(of: blocks))
        return try XCTUnwrap(QWWeightView(blocks: blocks, n: n, k: k, containerKind: .w4a8Swiz(group: group, rotated: false)))
    }

    private static func fillHalfs(_ dst: UnsafeMutableRawPointer, count: Int, seed: UInt64) {
        var state = seed
        let ptr = dst.assumingMemoryBound(to: Float16.self)
        for i in 0..<count {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17
            ptr[i] = Float16(Float(Int(state % 2001) - 1000) * 0.0025)
        }
    }

    func testDirectA16ReturnsNilLeaseAndDoesNotStampScratch() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Apple Silicon GPU")
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        let n = 128, k = 512, grp = 128
        let arena = try QWArena(hal: hal, weights: 2 << 20, activations: 2 << 20, kv: 256, gdnStates: 256)
        let w = try Self.makeWeight(arena: arena, n: n, k: k, group: grp, seed: 0x101)
        let x = try arena.activationsRegion().allocate(QWTensorShape([8 * k], .f16))
        let y = try arena.activationsRegion().allocate(QWTensorShape([8 * n], .f16))
        Self.fillHalfs(arena.cpuPointer(of: x), count: 8 * k, seed: 0x202)
        let scratch = try XCTUnwrap(QWW4A8Scratch(device: hal.device, maxRows: 64, maxK: k))

        let useNAX = hal.caps.isMetal4TensorCapable
        let directRows = useNAX ? 4 : 2
        XCTAssertTrue(QWGemmW4A8.usesDirectA16(rows: directRows, n: n, k: k, useNAX: useNAX))
        XCTAssertNil(QWGemmW4A8.prefillQuantSpec(hal: hal, weight: w, rows: directRows, nOverride: n, inF32: false, forSwiGLU: false))

        let (cb, enc) = try XCTUnwrap(hal.begin())
        let lease = try QWGemmW4A8.encodeProjection(
            enc, hal: hal, weight: w, x: x, y: y, rows: directRows, scratch: scratch
        )
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)
        XCTAssertNil(lease)
        XCTAssertFalse(scratch.matchesQuantTag(
            xBuffer: x.region.buffer, xOffset: x.region.base + x.offset,
            rows: directRows, k: k, granularity: .group(grp), flags: 0
        ))
    }

    func testSiblingLeaseReuseAndInvalidationZeroULP() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Apple Silicon GPU")
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        let rows = 17, n = 128, k = 512, grp = 128
        let arena = try QWArena(hal: hal, weights: 4 << 20, activations: 4 << 20, kv: 256, gdnStates: 256)
        let wA = try Self.makeWeight(arena: arena, n: n, k: k, group: grp, seed: 0xA01)
        let wB = try Self.makeWeight(arena: arena, n: n, k: k, group: grp, seed: 0xB02)
        let xShared = try arena.activationsRegion().allocate(QWTensorShape([rows * k], .f16))
        let xOther = try arena.activationsRegion().allocate(QWTensorShape([rows * k], .f16))
        let yA = try arena.activationsRegion().allocate(QWTensorShape([rows * n], .f16))
        let yBLeased = try arena.activationsRegion().allocate(QWTensorShape([rows * n], .f16))
        let yBRef = try arena.activationsRegion().allocate(QWTensorShape([rows * n], .f16))
        let yAfterOverwrite = try arena.activationsRegion().allocate(QWTensorShape([rows * n], .f16))
        let yAfterOverwriteRef = try arena.activationsRegion().allocate(QWTensorShape([rows * n], .f16))
        Self.fillHalfs(arena.cpuPointer(of: xShared), count: rows * k, seed: 0x303)
        Self.fillHalfs(arena.cpuPointer(of: xOther), count: rows * k, seed: 0x404)
        let scratch = try XCTUnwrap(QWW4A8Scratch(device: hal.device, maxRows: 64, maxK: k))
        let scratchRef = try XCTUnwrap(QWW4A8Scratch(device: hal.device, maxRows: 64, maxK: k))

        // Phase 1: wA emits lease1, sibling wB reuses lease1 with 0-ULP parity vs fresh scratchRef.
        let (cb1, enc1) = try XCTUnwrap(hal.begin())
        let lease1 = try QWGemmW4A8.encodeProjection(
            enc1, hal: hal, weight: wA, x: xShared, y: yA, rows: rows, scratch: scratch
        )
        let unwrappedLease1 = try XCTUnwrap(lease1)
        let lease2 = try QWGemmW4A8.encodeProjection(
            enc1, hal: hal, weight: wB, x: xShared, y: yBLeased, rows: rows, scratch: scratch, quantLease: unwrappedLease1
        )
        _ = try QWGemmW4A8.encodeProjection(
            enc1, hal: hal, weight: wB, x: xShared, y: yBRef, rows: rows, scratch: scratchRef
        )
        hal.end(cb1, enc1)
        cb1.waitUntilCompleted()
        XCTAssertEqual(cb1.status, .completed)
        XCTAssertEqual(lease2, unwrappedLease1)
        XCTAssertEqual(memcmp(arena.cpuPointer(of: yBLeased), arena.cpuPointer(of: yBRef), rows * n * 2), 0)

        // Phase 2: Mutate xShared in-place (simulating cross-layer arena write) + invalidateQuantTag().
        // Passing stale unwrappedLease1 MUST force fresh quantization instead of reusing stale Xq.
        Self.fillHalfs(arena.cpuPointer(of: xShared), count: rows * k, seed: 0x999)
        scratch.invalidateQuantTag()
        let (cb2, enc2) = try XCTUnwrap(hal.begin())
        let lease3 = try QWGemmW4A8.encodeProjection(
            enc2, hal: hal, weight: wB, x: xShared, y: yAfterOverwrite, rows: rows, scratch: scratch, quantLease: unwrappedLease1
        )
        _ = try QWGemmW4A8.encodeProjection(
            enc2, hal: hal, weight: wB, x: xShared, y: yAfterOverwriteRef, rows: rows, scratch: scratchRef
        )
        hal.end(cb2, enc2)
        cb2.waitUntilCompleted()
        XCTAssertEqual(cb2.status, .completed)
        let unwrappedLease3 = try XCTUnwrap(lease3)
        XCTAssertGreaterThan(unwrappedLease3.tag.epoch, unwrappedLease1.tag.epoch)
        XCTAssertEqual(
            memcmp(arena.cpuPointer(of: yAfterOverwrite), arena.cpuPointer(of: yAfterOverwriteRef), rows * n * 2), 0
        )

        // Phase 3: Overwrite scratch with xOther, then pass stale lease3 for xShared -> must reject & re-quantize.
        let (cb3, enc3) = try XCTUnwrap(hal.begin())
        _ = try QWGemmW4A8.encodeProjection(
            enc3, hal: hal, weight: wA, x: xOther, y: yA, rows: rows, scratch: scratch
        )
        let lease4 = try QWGemmW4A8.encodeProjection(
            enc3, hal: hal, weight: wB, x: xShared, y: yAfterOverwrite, rows: rows, scratch: scratch, quantLease: unwrappedLease3
        )
        hal.end(cb3, enc3)
        cb3.waitUntilCompleted()
        XCTAssertEqual(cb3.status, .completed)
        XCTAssertGreaterThan(try XCTUnwrap(lease4).tag.epoch, unwrappedLease3.tag.epoch)
        XCTAssertEqual(
            memcmp(arena.cpuPointer(of: yAfterOverwrite), arena.cpuPointer(of: yAfterOverwriteRef), rows * n * 2), 0
        )
    }

    func testMultiChunkAndSwiGLULeaseSemantics() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Apple Silicon GPU")
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        let n = 128, k = 512, grp = 128
        let arena = try QWArena(hal: hal, weights: 4 << 20, activations: 4 << 20, kv: 256, gdnStates: 256)
        let wProj = try Self.makeWeight(arena: arena, n: n, k: k, group: grp, seed: 0xC01)
        let wSwiglu = try Self.makeWeight(arena: arena, n: 2 * n, k: k, group: grp, seed: 0xD02)
        let xBig = try arena.activationsRegion().allocate(QWTensorShape([96 * k], .f16))
        let yBig = try arena.activationsRegion().allocate(QWTensorShape([96 * n], .f16))
        let ySwA = try arena.activationsRegion().allocate(QWTensorShape([17 * n], .f16))
        let ySwB = try arena.activationsRegion().allocate(QWTensorShape([17 * n], .f16))
        Self.fillHalfs(arena.cpuPointer(of: xBig), count: 96 * k, seed: 0x505)
        let smallScratch = try XCTUnwrap(QWW4A8Scratch(device: hal.device, maxRows: 64, maxK: k))
        let refScratch = try XCTUnwrap(QWW4A8Scratch(device: hal.device, maxRows: 64, maxK: k))

        let (cb, enc) = try XCTUnwrap(hal.begin())
        // Multi-chunk rows=96 > scratch.maxRows=64 MUST return nil lease.
        let multiLease = try QWGemmW4A8.encodeProjection(
            enc, hal: hal, weight: wProj, x: xBig, y: yBig, rows: 96, scratch: smallScratch
        )
        XCTAssertNil(multiLease)

        // SwiGLU single-chunk rows=17 emits & reuses lease with 0-ULP parity.
        let swLease1 = try QWGemmW4A8.encodeSwiGLU(
            enc, hal: hal, weight: wSwiglu, x: xBig, out16: ySwA, rows: 17, intermediate: n, scratch: smallScratch
        )
        let swLease2 = try QWGemmW4A8.encodeSwiGLU(
            enc, hal: hal, weight: wSwiglu, x: xBig, out16: ySwB, rows: 17, intermediate: n,
            scratch: smallScratch, quantLease: try XCTUnwrap(swLease1)
        )
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)
        XCTAssertEqual(swLease2, swLease1)
        XCTAssertEqual(memcmp(arena.cpuPointer(of: ySwA), arena.cpuPointer(of: ySwB), 17 * n * 2), 0)

        // Direct-A16 SwiGLU (rows=1) must return nil lease.
        let (cb2, enc2) = try XCTUnwrap(hal.begin())
        let directSw = try QWGemmW4A8.encodeSwiGLU(
            enc2, hal: hal, weight: wSwiglu, x: xBig, out16: ySwA, rows: 1, intermediate: n, scratch: refScratch
        )
        hal.end(cb2, enc2)
        cb2.waitUntilCompleted()
        XCTAssertEqual(cb2.status, .completed)
        XCTAssertNil(directSw)
    }
}
