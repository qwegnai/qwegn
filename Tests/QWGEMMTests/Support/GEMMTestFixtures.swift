// GEMMTestFixtures.swift — Shared PRNG, BF16 conversion, and Metal buffer/dispatch helpers for QWGEMMTests.
import Foundation
import Metal
import XCTest
@testable import QWGEMM
import QWCore
import QWHAL

enum GEMMTestFixtures {
    static func makeFloats(count: Int, seedInit: UInt32, scale: Float = 0.25) -> [Float] {
        var seed = seedInit
        return (0..<count).map { _ in
            seed = seed &* 1664525 &+ 1013904223
            return (Float(Int32(bitPattern: seed) >> 16) / 32768.0) * scale
        }
    }

    static func runStep(hal: QWHal, _ encode: (any MTLComputeCommandEncoder) throws -> Void) throws {
        guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
        try encode(enc)
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error, "GPU step failed: \(String(describing: cb.error))")
    }

    static func sharedSlice(
        _ hal: QWHal, bytes: Int, label: String = "test"
    ) throws -> (any MTLBuffer, QWFPBufferSlice) {
        let len = max(bytes, 64)
        guard let buf = hal.device.makeBuffer(length: len, options: .storageModeShared) else {
            throw XCTSkip("MTLBuffer allocation failed for \(label)")
        }
        return (buf, QWFPBufferSlice(buffer: buf, offset: 0, bytes: len))
    }

    static func sharedSlice<T>(
        _ hal: QWHal, values: [T], label: String = "test"
    ) throws -> (any MTLBuffer, QWFPBufferSlice) {
        let len = max(values.count * MemoryLayout<T>.stride, 64)
        let (buf, slice) = try sharedSlice(hal, bytes: len, label: label)
        let dst = buf.contents()
        withExtendedLifetime(buf) {
            values.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let src = raw.baseAddress, raw.count > 0 {
                    dst.copyMemory(from: src, byteCount: raw.count)
                }
            }
        }
        return (buf, slice)
    }

    @inline(__always)
    static func bf16Bits(_ v: Float) -> UInt16 {
        var bits = v.bitPattern
        if (bits & 0x7F80_0000) == 0x7F80_0000 { return UInt16(truncatingIfNeeded: bits >> 16) }
        bits = bits &+ 0x7FFF &+ ((bits >> 16) & 1)
        return UInt16(truncatingIfNeeded: bits >> 16)
    }

    @inline(__always)
    static func f32FromBF16(_ u: UInt16) -> Float {
        Float(bitPattern: UInt32(u) << 16)
    }
}
