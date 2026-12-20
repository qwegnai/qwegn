// QWTapCaptureSinkTests.swift — Bit-exact Metal parity tests for unrotated QWTapCaptureSink kernels.

import Darwin
import Foundation
import Metal
import XCTest
@testable import QWMTP
import QWAlloc
import QWCore
import QWHAL

final class QWTapCaptureSinkTests: XCTestCase {
    private func sharedBuffer<T>(_ dev: any MTLDevice, _ values: [T]) throws -> any MTLBuffer {
        let bytes = max(16, values.count * MemoryLayout<T>.stride)
        let buf = try XCTUnwrap(dev.makeBuffer(length: bytes, options: .storageModeShared))
        let dst = buf.contents()
        withExtendedLifetime(buf) {
            values.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                guard let base = raw.baseAddress else { return }
                dst.copyMemory(from: base, byteCount: raw.count)
            }
        }
        return buf
    }

    func testUnrotatedTargetCaptureExactParity() throws {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true" || MTLCreateSystemDefaultDevice() == nil,
            "Metal GPU device required"
        )
        let geometry = QWModelGeometry.qwen38_27b
        let hal = try QWHal(geometry: geometry, weightBasis: .rotated)
        let hidden = geometry.hidden
        let targetLayers = [2, 10, 20]
        let (sink, effectiveRows) = try QWTapCaptureSink.makeUnrotated(
            hal: hal,
            geometry: geometry,
            targetLayerIds: targetLayers,
            virtualLayerCapture: false,
            maxRows: 4
        )
        XCTAssertEqual(effectiveRows, 4)
        XCTAssertEqual(sink.slot(forVirtualLayer: 99, physicalLayer: 10), 1)
        XCTAssertEqual(sink.slot(forVirtualLayer: 10, physicalLayer: 1), -1)

        let srcRows = 4
        var srcF16 = [UInt16](repeating: 0, count: srcRows * hidden)
        for i in 0..<srcF16.count {
            srcF16[i] = Float16(Float(((i * 11 + 3) % 19) - 9) * 0.25).bitPattern
        }
        let srcBuf = try sharedBuffer(hal.device, srcF16)
        let srcTV = QWTensorValue(
            region: QWMRegion(buffer: srcBuf, base: 0, length: srcBuf.length),
            offset: 0,
            shape: QWTensorShape([srcRows * hidden], .f16)
        )

        let (cb, enc) = try XCTUnwrap(hal.begin())
        sink.encodeCaptureTargetHidden(enc, source: srcTV, srcRowOffset: 1, dstRowOffset: 2, rows: 2, slot: 1)
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        let outBuf = sink.buffer.region.buffer
        let outPtr = outBuf.contents()
            .advanced(by: sink.buffer.region.base + sink.buffer.offset)
            .assumingMemoryBound(to: UInt16.self)
        withExtendedLifetime(outBuf) {
            for r in 0..<2 {
                let sOff = (1 + r) * hidden
                let dOff = (2 + r) * targetLayers.count * hidden + 1 * hidden
                for d in 0..<hidden {
                    XCTAssertEqual(outPtr[dOff + d], srcF16[sOff + d])
                }
            }
        }
    }

    func testUnrotatedHCCaptureWithDeferredInjectParity() throws {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true" || MTLCreateSystemDefaultDevice() == nil,
            "Metal GPU device required"
        )
        let geometry = QWModelGeometry.qwen38_27b
        let hal = try QWHal(geometry: geometry, weightBasis: .rotated)
        let hidden = geometry.hidden
        let hc = 4
        let targetLayers = [1, 5]
        let (sink, _) = try QWTapCaptureSink.makeUnrotated(
            hal: hal,
            geometry: geometry,
            targetLayerIds: targetLayers,
            virtualLayerCapture: true,
            maxRows: 3
        )
        XCTAssertEqual(sink.slot(forVirtualLayer: 5, physicalLayer: 99), 1)

        let srcRows = 3
        var baseVals = [Float](repeating: 0, count: srcRows * hc * hidden)
        for i in 0..<baseVals.count { baseVals[i] = Float(((i * 7 + 5) % 13) - 6) * 0.125 }
        var srcF32 = [Float](repeating: 0, count: srcRows * hidden)
        for i in 0..<srcF32.count { srcF32[i] = Float(((i * 3 + 1) % 9) - 4) * 0.25 }
        var injVals = [Float](repeating: 0, count: srcRows * hc)
        for i in 0..<injVals.count { injVals[i] = Float((i % 4) + 1) * 0.25 }

        let baseBuf = try sharedBuffer(hal.device, baseVals)
        let srcBuf = try sharedBuffer(hal.device, srcF32)
        let injBuf = try sharedBuffer(hal.device, injVals)

        let baseTV = QWTensorValue(region: QWMRegion(buffer: baseBuf, base: 0, length: baseBuf.length), offset: 0, shape: QWTensorShape([srcRows * hc * hidden], .f32))
        let srcTV = QWTensorValue(region: QWMRegion(buffer: srcBuf, base: 0, length: srcBuf.length), offset: 0, shape: QWTensorShape([srcRows * hidden], .f32))
        let injTV = QWTensorValue(region: QWMRegion(buffer: injBuf, base: 0, length: injBuf.length), offset: 0, shape: QWTensorShape([srcRows * hc], .f32))

        let (cb, enc) = try XCTUnwrap(hal.begin())
        sink.encodeCaptureHCTargetHidden(
            enc, base: baseTV, srcRowOffset: 1, dstRowOffset: 1, rows: 2, slot: 0, hc: hc,
            deferredInject: (src: srcTV, inj: injTV, isMHC: false)
        )
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        let outBuf = sink.buffer.region.buffer
        let outPtr = outBuf.contents()
            .advanced(by: sink.buffer.region.base + sink.buffer.offset)
            .assumingMemoryBound(to: UInt16.self)
        withExtendedLifetime(outBuf) {
            for r in 0..<2 {
                let sRow = 1 + r
                let dRow = 1 + r
                for d in 0..<hidden {
                    var sum: Float = 0
                    for c in 0..<hc {
                        let b = baseVals[(sRow * hc + c) * hidden + d]
                        let s = srcF32[sRow * hidden + d] * injVals[sRow * hc + c]
                        sum += b + s
                    }
                    let expected = Float16(sum / Float(hc)).bitPattern
                    let got = outPtr[dRow * targetLayers.count * hidden + d]
                    XCTAssertEqual(got, expected, "mismatch at r=\(r) d=\(d)")
                }
            }
        }
    }

    func testStagePropBF16UnitNormParity() throws {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true" || MTLCreateSystemDefaultDevice() == nil,
            "Metal GPU device required"
        )
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        let pso = try hal.pipeline("qwg_dflash_stage_prop_bf16")
        let H = 512, V = 8, rows = 4, anchor = 5, mask = 2
        let eps: Float = 1e-5
        var table = [UInt16](repeating: 0, count: V * H)
        for t in 0..<V {
            for h in 0..<H {
                let f = Float(((t * 19 + h * 7) % 31) - 15) * 0.008
                table[t * H + h] = UInt16(f.bitPattern >> 16)
            }
        }
        let tableBuf = try sharedBuffer(hal.device, table)
        let outBuf = try XCTUnwrap(hal.device.makeBuffer(length: rows * H * 4, options: .storageModeShared))
        let (cb, enc) = try XCTUnwrap(hal.begin())
        var aI = Int32(anchor), mI = Int32(mask), hU = UInt32(H), vU = UInt32(V), epsF = eps
        enc.setComputePipelineState(pso)
        enc.setBuffer(tableBuf, offset: 0, index: 0)
        enc.setBuffer(outBuf, offset: 0, index: 1)
        enc.setBytes(&aI, length: 4, index: 2)
        enc.setBytes(&mI, length: 4, index: 3)
        enc.setBytes(&hU, length: 4, index: 4)
        enc.setBytes(&vU, length: 4, index: 5)
        enc.setBytes(&epsF, length: 4, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: rows, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        let outPtr = outBuf.contents().assumingMemoryBound(to: UInt32.self)
        withExtendedLifetime(outBuf) {
            for r in 0..<rows {
                let tok = (r == 0) ? anchor : mask
                var sumSq: Float = 0.0
                for h in 0..<H {
                    let v = Float(Float16(Float(bitPattern: UInt32(table[tok * H + h]) << 16)))
                    sumSq += v * v
                }
                let rstd = 1.0 / (sumSq / Float(H) + eps).squareRoot()
                for h in 0..<H {
                    let v = Float(Float16(Float(bitPattern: UInt32(table[tok * H + h]) << 16)))
                    let ref = Float(Float16(v * rstd)).bitPattern
                    XCTAssertEqual(outPtr[r * H + h], ref, "unitNorm mismatch at r=\(r) h=\(h)")
                }
            }
        }
    }
}
