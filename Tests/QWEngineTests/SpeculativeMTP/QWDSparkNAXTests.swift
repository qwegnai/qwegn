// QWDSparkNAXTests.swift — Apple10+ NAX parity test for DSpark SWA block HCA attention.
import Foundation
import Metal
import XCTest
@testable import QWCore
@testable import QWEngine
@testable import QWHAL

final class QWDSparkNAXTests: XCTestCase {
    private static func detHalfs(_ count: Int, seedInit: UInt64, amp: Float) -> [Float16] {
        var s = seedInit
        return (0..<count).map { _ in
            s = s &* 6364136223846793005 &+ 1442695040888963407
            let u = Float(s >> 40) / Float(1 << 24)
            return Float16((u * 2.0 - 1.0) * amp)
        }
    }

    func testMetalDSparkBlockHCAAttentionNAXParity() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && MTLCreateSystemDefaultDevice() != nil,
            "Requires Apple Silicon Metal device"
        )
        let hal = try QWHal(geometry: .qwen38_27b)
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable, "Requires Metal 4 NAX device")
        let psoRef = try hal.pipeline("qwg_dspark_block_hca_attn")
        let psoNax = try hal.pipeline("qwg_dspark_block_hca_attn_nax")

        let B = 7, qHeads = 64, headDim = 512, qUpStride = 40960
        let pos0 = 150, ringSize = 128, slidingWindow = 128
        let qUp = Self.detHalfs(B * qUpStride, seedInit: 101, amp: 0.35)
        let swaKV = Self.detHalfs(ringSize * headDim, seedInit: 102, amp: 0.35)
        let blkKV = Self.detHalfs(B * headDim, seedInit: 103, amp: 0.35)
        let sink = (0..<qHeads).map { Float($0 % 7 - 3) * 0.4 }

        func mk<T>(_ a: [T]) throws -> any MTLBuffer {
            let buf = try XCTUnwrap(hal.device.makeBuffer(length: a.count * MemoryLayout<T>.stride, options: .storageModeShared))
            let dst = buf.contents()
            withExtendedLifetime(buf) {
                a.withUnsafeBytes { raw in
                    guard let base = raw.baseAddress else { return }
                    dst.copyMemory(from: base, byteCount: raw.count)
                }
            }
            return buf
        }
        let qBuf = try mk(qUp), swaBuf = try mk(swaKV), blkBuf = try mk(blkKV), sinkBuf = try mk(sink)
        let outBytes = B * qHeads * headDim * 2
        let outRef = try XCTUnwrap(hal.device.makeBuffer(length: outBytes, options: .storageModeShared))
        let outNax = try XCTUnwrap(hal.device.makeBuffer(length: outBytes, options: .storageModeShared))

        for swaMaskMode in [UInt32(1), UInt32(0)] {
            var params = QWDSparkDrafter.DSparkBlockAttnParams(
                B: UInt32(B), qHeads: UInt32(qHeads), headDim: UInt32(headDim), qUpStride: UInt32(qUpStride),
                pos0: UInt32(pos0), ringSize: UInt32(ringSize), slidingWindow: UInt32(slidingWindow),
                hasSink: 1, swaMaskMode: swaMaskMode
            )
            guard let cb = hal.makeUnretainedCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
                return XCTFail("Metal command encoder failed")
            }
            enc.setComputePipelineState(psoRef)
            enc.setBuffer(qBuf, offset: 0, index: 0)
            enc.setBuffer(swaBuf, offset: 0, index: 1)
            enc.setBuffer(blkBuf, offset: 0, index: 2)
            enc.setBuffer(sinkBuf, offset: 0, index: 3)
            enc.setBuffer(outRef, offset: 0, index: 4)
            enc.setBytes(&params, length: MemoryLayout<QWDSparkDrafter.DSparkBlockAttnParams>.stride, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (qHeads + 7) / 8, height: B, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(psoNax)
            enc.setBuffer(outNax, offset: 0, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (qHeads + 31) / 32, height: B, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()

            let rPtr = outRef.contents().assumingMemoryBound(to: UInt16.self)
            let nPtr = outNax.contents().assumingMemoryBound(to: UInt16.self)
            var maxDiff: Float = 0
            for i in 0..<(B * qHeads * headDim) {
                let d = abs(Float(Float16(bitPattern: rPtr[i])) - Float(Float16(bitPattern: nPtr[i])))
                if d > maxDiff { maxDiff = d }
            }
            XCTAssertLessThan(maxDiff, 3e-3, "DSpark NAX block attn mismatch (mode=\(swaMaskMode)): maxDiff=\(maxDiff)")
        }
    }
}
