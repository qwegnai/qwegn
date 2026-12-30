// QWSandwichA8ParityTests.swift — 0-ULP bit-exact parity tests for fused plain
// sandwich RMSNorm + INT8 A8 activation quantization across G64, G128, and G256.
import Foundation
import Metal
import XCTest
@testable import QWNorm
import QWAlloc
import QWCore
import QWHAL

final class QWSandwichA8ParityTests: XCTestCase {
    private static func quantKernelName(groupSize: Int) -> String {
        switch groupSize {
        case 64: return "qwg_quant_a8_g64"
        case 128: return "qwg_quant_a8_g128"
        default: return "qwg_quant_a8_g256"
        }
    }

    private func assertExactMatch(
        hal: QWHal,
        rows: Int,
        hidden: Int,
        groupSize: Int,
        applyFwht32: Bool
    ) throws {
        let count = rows * hidden
        let arenaBytes = count * 12 + hidden * 8 + 16384
        let arena = try QWArena(hal: hal, weights: 0, activations: arenaBytes, kv: 0, gdnStates: 0)
        let region = arena.activationsRegion()

        let resRef = try region.allocate(QWTensorShape([count], .f16))
        let resFused = try region.allocate(QWTensorShape([count], .f16))
        let branch = try region.allocate(QWTensorShape([count], .f16))
        let postGamma = try region.allocate(QWTensorShape([hidden], .f16))
        let preGamma = try region.allocate(QWTensorShape([hidden], .f16))
        let outRef = try region.allocate(QWTensorShape([count], .f16))
        let outFused = try region.allocate(QWTensorShape([count], .f16))

        let resRefPtr = arena.cpuPointer(of: resRef).assumingMemoryBound(to: Float16.self)
        let resFusedPtr = arena.cpuPointer(of: resFused).assumingMemoryBound(to: Float16.self)
        let brPtr = arena.cpuPointer(of: branch).assumingMemoryBound(to: Float16.self)
        let pgPtr = arena.cpuPointer(of: postGamma).assumingMemoryBound(to: Float16.self)
        let ngPtr = arena.cpuPointer(of: preGamma).assumingMemoryBound(to: Float16.self)

        for i in 0..<hidden {
            pgPtr[i] = Float16(sinf(Float(i) * 0.11 + 0.3) * 0.4)
            ngPtr[i] = Float16(cosf(Float(i) * 0.09 - 0.2) * 0.4)
        }
        for i in 0..<count {
            let rv = Float16(sinf(Float(i) * 0.037) * 1.4)
            let bv = Float16(cosf(Float(i) * 0.053) * 0.9)
            resRefPtr[i] = rv
            resFusedPtr[i] = rv
            brPtr[i] = bv
        }

        let scratchRef = try XCTUnwrap(QWW4A8Scratch(device: hal.device, maxRows: max(64, rows), maxK: hidden))
        let scratchFused = try XCTUnwrap(QWW4A8Scratch(device: hal.device, maxRows: max(64, rows), maxK: hidden))
        let postEps: Float = 1e-6
        let preEps: Float = 1e-6

        let (cb, enc) = try XCTUnwrap(hal.begin())
        try QWNorm.encodePostRMSNormSandwichResidual(
            enc, hal: hal,
            residual: resRef, branch: branch, postGamma: postGamma,
            nextPreGamma: preGamma, nextOut: outRef,
            rows: rows, hidden: hidden, postEps: postEps, preEps: preEps,
            postUnitOffset: true, preUnitOffset: true, applyFwht32: applyFwht32
        )
        let qPSO = try hal.pipeline(Self.quantKernelName(groupSize: groupSize))
        enc.setComputePipelineState(qPSO)
        enc.setBuffer(outRef.region.buffer, offset: outRef.region.base + outRef.offset, index: 0)
        enc.setBuffer(scratchRef.buffer, offset: scratchRef.xqOffset, index: 1)
        enc.setBuffer(scratchRef.buffer, offset: scratchRef.xscOffset, index: 2)
        enc.setBuffer(scratchRef.buffer, offset: scratchRef.xsumOffset, index: 3)
        var mks = SIMD4<UInt32>(UInt32(rows), UInt32(hidden), UInt32(hidden), 0)
        enc.setBytes(&mks, length: 16, index: 4)
        let qGrid = (groupSize == 64)
            ? MTLSize(width: (rows + 31) / 32, height: hidden / 64, depth: 1)
            : MTLSize(width: rows, height: 1, depth: 1)
        enc.dispatchThreadgroups(qGrid, threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        try QWNorm.encodePostRMSNormSandwichResidualA8(
            enc, hal: hal,
            residual: resFused, branch: branch, postGamma: postGamma,
            nextPreGamma: preGamma, nextOut: outFused,
            scratch: scratchFused, groupSize: groupSize,
            rows: rows, hidden: hidden, postEps: postEps, preEps: preEps,
            postUnitOffset: true, preUnitOffset: true, applyFwht32: applyFwht32
        )
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        XCTAssertTrue(scratchFused.matchesQuantTag(
            xBuffer: outFused.region.buffer,
            xOffset: outFused.region.base + outFused.offset,
            rows: rows, k: hidden, granularity: .group(groupSize), flags: 0
        ))

        let resDiff = memcmp(arena.cpuPointer(of: resRef), arena.cpuPointer(of: resFused), count * 2)
        let outDiff = memcmp(arena.cpuPointer(of: outRef), arena.cpuPointer(of: outFused), count * 2)
        XCTAssertEqual(resDiff, 0, "residual mismatch rows=\(rows) H=\(hidden) g=\(groupSize) fwht=\(applyFwht32)")
        XCTAssertEqual(outDiff, 0, "nextOut mismatch rows=\(rows) H=\(hidden) g=\(groupSize) fwht=\(applyFwht32)")

        let refBase = scratchRef.buffer.contents()
        let fusBase = scratchFused.buffer.contents()
        let xqDiff = memcmp(refBase.advanced(by: scratchRef.xqOffset),
                            fusBase.advanced(by: scratchFused.xqOffset), count)
        let groups = hidden / groupSize
        let xscDiff = memcmp(refBase.advanced(by: scratchRef.xscOffset),
                             fusBase.advanced(by: scratchFused.xscOffset), groups * rows * 4)
        let xsumDiff = memcmp(refBase.advanced(by: scratchRef.xsumOffset),
                              fusBase.advanced(by: scratchFused.xsumOffset), groups * rows * 4)
        XCTAssertEqual(xqDiff, 0, "Xq mismatch rows=\(rows) H=\(hidden) g=\(groupSize) fwht=\(applyFwht32)")
        XCTAssertEqual(xscDiff, 0, "Xsc mismatch rows=\(rows) H=\(hidden) g=\(groupSize) fwht=\(applyFwht32)")
        XCTAssertEqual(xsumDiff, 0, "Xsum mismatch rows=\(rows) H=\(hidden) g=\(groupSize) fwht=\(applyFwht32)")
    }

    func testSandwichResidualA8BitExactAcrossGroupSizes() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Apple Silicon GPU")
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .rotated)
        for groupSize in [64, 128, 256] {
            for fwht in [false, true] {
                try assertExactMatch(hal: hal, rows: 17, hidden: 512, groupSize: groupSize, applyFwht32: fwht)
                try assertExactMatch(hal: hal, rows: 64, hidden: 4096, groupSize: groupSize, applyFwht32: fwht)
            }
        }
    }
}
