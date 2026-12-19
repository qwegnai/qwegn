// QWInkling2RouterOverflowParityTests.swift — Parity tests for multi-chunk (>512) Inkling-2 router top-k.
import Foundation
import Metal
import XCTest
import QWCore
import QWHAL

final class QWInkling2RouterOverflowParityTests: XCTestCase {
    private typealias R = QWInk2TestRef

    private func sharedBuffer<T>(_ hal: QWHal, _ array: [T]) -> any MTLBuffer {
        let len = max(16, array.count * MemoryLayout<T>.stride)
        let b = hal.device.makeBuffer(length: len, options: .storageModeShared)!
        if !array.isEmpty {
            array.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                b.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count)
            }
        }
        return b
    }

    func testRouterTopKOver512ExpertsParity() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "Metal device required")
        let hal = try QWHal(geometry: QWModelGeometry.qwen38_27b, weightBasis: .standard)
        let T = 3, H = 64, E = 768, topK = 8
        let routeScale: Float = 8.0
        let xF = R.randomBF16Floats(count: T * H, seed: 311)
        let gateWF = R.randomBF16Floats(count: E * H, seed: 312)
        var biasF = R.randomF32Floats(count: E, seed: 313, scale: 0.2)
        for e in [520, 601, 700, 767] { biasF[e] += 2.5 }

        let topIdsBuf = hal.device.makeBuffer(length: T * topK * 4, options: .storageModeShared)!
        let topWBuf = hal.device.makeBuffer(length: T * topK * 4, options: .storageModeShared)!
        memset(topIdsBuf.contents(), 0, topIdsBuf.length)
        memset(topWBuf.contents(), 0, topWBuf.length)
        var rp = R.RouterParams(T: UInt32(T), H: UInt32(H), numExperts: UInt32(E),
                                topK: UInt32(topK), routeScale: routeScale)
        let pRouter = try hal.pipeline("qwg_ink2_router_topk")
        let xBuf = sharedBuffer(hal, R.bf16Array(xF))
        let gateWBuf = sharedBuffer(hal, R.bf16Array(gateWF))
        let biasBuf = sharedBuffer(hal, biasF)
        guard let (cb, enc) = hal.begin() else { XCTFail("cannot begin CB"); return }
        enc.setComputePipelineState(pRouter)
        enc.setBuffer(xBuf, offset: 0, index: 0)
        enc.setBuffer(gateWBuf, offset: 0, index: 1)
        enc.setBuffer(biasBuf, offset: 0, index: 2)
        enc.setBuffer(topIdsBuf, offset: 0, index: 3)
        enc.setBuffer(topWBuf, offset: 0, index: 4)
        enc.setBytes(&rp, length: MemoryLayout<R.RouterParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        let idsPtr = topIdsBuf.contents().assumingMemoryBound(to: Int32.self)
        let wPtr = topWBuf.contents().assumingMemoryBound(to: Float.self)
        for t in 0..<T {
            var scores = [Double](repeating: 0, count: E)
            var biased = [Double](repeating: 0, count: E)
            for e in 0..<E {
                var d = 0.0
                for k in 0..<H { d += Double(xF[t * H + k]) * Double(gateWF[e * H + k]) }
                let s = 1.0 / (1.0 + exp(-d))
                scores[e] = s
                biased[e] = s + Double(biasF[e])
            }
            let sorted = (0..<E).sorted { biased[$0] > biased[$1] }.prefix(topK)
            let denom = sorted.map { scores[$0] }.reduce(0, +) + 1e-20
            for (k, e) in sorted.enumerated() {
                XCTAssertEqual(Int(idsPtr[t * topK + k]), e)
                XCTAssertEqual(wPtr[t * topK + k], Float(scores[e] / denom * Double(routeScale)), accuracy: 1e-4)
            }
        }
    }
}
