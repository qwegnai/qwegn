// QWDSpineTile16Tests.swift — Synthetic GPU parity tests for DSpine Tile16 W4A8/W8A8 refine scoring.
import Foundation
import Metal
import XCTest
import QWCore
import QWHAL

final class QWDSpineTile16Tests: XCTestCase {
    private func sharedBuffer<T>(_ dev: any MTLDevice, _ values: [T]) throws -> any MTLBuffer {
        let bytes = max(16, values.count * MemoryLayout<T>.stride)
        let buf = try XCTUnwrap(dev.makeBuffer(length: bytes, options: .storageModeShared))
        let dst = buf.contents()
        withExtendedLifetime(buf) {
            values.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let base = raw.baseAddress, raw.count > 0 { dst.copyMemory(from: base, byteCount: raw.count) }
            }
        }
        return buf
    }

    private func sharedDataBuffer(_ dev: any MTLDevice, _ data: Data) throws -> any MTLBuffer {
        let buf = try XCTUnwrap(dev.makeBuffer(length: max(16, data.count), options: .storageModeShared))
        let dst = buf.contents()
        withExtendedLifetime(buf) {
            data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let base = raw.baseAddress, raw.count > 0 { dst.copyMemory(from: base, byteCount: raw.count) }
            }
        }
        return buf
    }

    private func zeroBuffer(_ dev: any MTLDevice, byteCount: Int) throws -> any MTLBuffer {
        let buf = try XCTUnwrap(dev.makeBuffer(length: max(16, byteCount), options: .storageModeShared))
        memset(buf.contents(), 0, buf.length)
        return buf
    }

    private static func makeTarget(vocab: Int, hidden: Int) throws -> QWModelDescriptor {
        let cfg: [String: Any] = [
            "model_type": "qwen3", "hidden_size": hidden, "vocab_size": vocab,
            "intermediate_size": hidden * 2, "num_hidden_layers": 4,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128,
            "max_position_embeddings": 2048, "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "eos_token_id": 2,
        ]
        return try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: cfg))
    }

    private static func packW4(rows: Int, cols: Int, grp: Int, seed: UInt64) -> (Data, [Float]) {
        let kg = cols / grp, subs = grp / 32, tBytes = subs * 256 + 64
        var st = seed
        func next() -> UInt64 { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st }
        let q = (0..<(rows * cols)).map { _ in UInt8(next() & 0xF) }
        let sc = (0..<(rows * kg)).map { _ in Float16(Float(Int(next() % 200) + 10) * 0.0002) }
        let off = (0..<(rows * kg)).map { _ in Float16(-Float(Int(next() % 140)) * 0.1) }
        var data = Data(count: (rows / 16) * kg * tBytes)
        data.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            let dst = raw.baseAddress!
            for tn in 0..<(rows / 16) {
                for g in 0..<kg {
                    let tp = dst.advanced(by: (tn * kg + g) * tBytes)
                    let qp = tp.assumingMemoryBound(to: SIMD2<UInt32>.self)
                    let sp = tp.advanced(by: subs * 256).assumingMemoryBound(to: UInt16.self)
                    for r in 0..<16 {
                        sp[r * 2 + 0] = sc[(tn * 16 + r) * kg + g].bitPattern
                        sp[r * 2 + 1] = off[(tn * 16 + r) * kg + g].bitPattern
                    }
                    for sub in 0..<subs {
                        for lane in 0..<32 {
                            let qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), fn = ((qid & 2) | (lane & 1)) * 4
                            let r0 = tn * 16 + fm, r1 = r0 + 8, kb = g * grp + sub * 32 + fn
                            var wx: UInt32 = 0, wy: UInt32 = 0
                            for j in 0..<4 {
                                wx |= (UInt32(q[r0 * cols + kb + j]) | (UInt32(q[r0 * cols + kb + 16 + j]) << 4)) << (j * 8)
                                wy |= (UInt32(q[r1 * cols + kb + j]) | (UInt32(q[r1 * cols + kb + 16 + j]) << 4)) << (j * 8)
                            }
                            qp[sub * 32 + lane] = SIMD2<UInt32>(wx, wy)
                        }
                    }
                }
            }
        }
        var deq = [Float](repeating: 0, count: rows * cols)
        for r in 0..<rows {
            for c in 0..<cols {
                let g = c / grp
                deq[r * cols + c] = (Float(q[r * cols + c]) + Float(off[r * kg + g])) * Float(sc[r * kg + g])
            }
        }
        return (data, deq)
    }

    private static func packW8(rows: Int, cols: Int, grp: Int, seed: UInt64) -> (Data, [Float]) {
        let kg = cols / grp, subs = grp / 32, tBytes = subs * 512 + 64
        var st = seed
        func next() -> UInt64 { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st }
        let q = (0..<(rows * cols)).map { _ in Int8(Int(next() % 255) - 127) }
        let sc = (0..<(rows * kg)).map { _ in Float16(Float(Int(next() % 200) + 10) * 0.0001) }
        let bi = (0..<(rows * kg)).map { _ in Float16(Float(Int(next() % 21) - 10) * 0.005) }
        var data = Data(count: (rows / 16) * kg * tBytes)
        data.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            let dst = raw.baseAddress!
            for tn in 0..<(rows / 16) {
                for g in 0..<kg {
                    let tp = dst.advanced(by: (tn * kg + g) * tBytes)
                    let qp = tp.assumingMemoryBound(to: SIMD4<UInt32>.self)
                    let sp = tp.advanced(by: subs * 512).assumingMemoryBound(to: UInt16.self)
                    for r in 0..<16 {
                        sp[r * 2 + 0] = sc[(tn * 16 + r) * kg + g].bitPattern
                        sp[r * 2 + 1] = bi[(tn * 16 + r) * kg + g].bitPattern
                    }
                    for sub in 0..<subs {
                        for lane in 0..<32 {
                            let qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), fn = ((qid & 2) | (lane & 1)) * 4
                            let r0 = tn * 16 + fm, r1 = r0 + 8, kb = g * grp + sub * 32 + fn
                            var wx: UInt32 = 0, wy: UInt32 = 0, wz: UInt32 = 0, ww: UInt32 = 0
                            for j in 0..<4 {
                                let sh = j * 8
                                wx |= UInt32(UInt8(bitPattern: q[r0 * cols + kb + j])) << sh
                                wy |= UInt32(UInt8(bitPattern: q[r1 * cols + kb + j])) << sh
                                wz |= UInt32(UInt8(bitPattern: q[r0 * cols + kb + 16 + j])) << sh
                                ww |= UInt32(UInt8(bitPattern: q[r1 * cols + kb + 16 + j])) << sh
                            }
                            qp[sub * 32 + lane] = SIMD4<UInt32>(wx, wy, wz, ww)
                        }
                    }
                }
            }
        }
        var deq = [Float](repeating: 0, count: rows * cols)
        for r in 0..<rows {
            for c in 0..<cols {
                let g = c / grp
                deq[r * cols + c] = Float(q[r * cols + c]) * Float(sc[r * kg + g]) + Float(bi[r * kg + g])
            }
        }
        return (data, deq)
    }

    private func verifyMode(
        hal: QWHal, pso: any MTLComputePipelineState,
        wBuf: any MTLBuffer, xBuf: any MTLBuffer, candsBuf: any MTLBuffer,
        act: [Float16], deqW: [Float], cands: [Int32], mode: UInt32, label: String,
        H: Int, D: Int, topK: Int
    ) throws {
        let tableBuf = try zeroBuffer(hal.device, byteCount: D * 16 * 16 * 4)
        let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
        var hU = UInt32(H), topKU = UInt32(topK), headMode = mode
        enc.setComputePipelineState(pso)
        enc.setBuffer(wBuf, offset: 0, index: 0)
        enc.setBuffer(xBuf, offset: 0, index: 1)
        enc.setBuffer(candsBuf, offset: 0, index: 2)
        enc.setBuffer(tableBuf, offset: 0, index: 3)
        enc.setBytes(&hU, length: 4, index: 4)
        enc.setBytes(&topKU, length: 4, index: 5)
        enc.setBytes(&headMode, length: 4, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: 16, height: D, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        XCTAssertNil(cb.error, "\(label) failed")
        let got = tableBuf.contents().assumingMemoryBound(to: Float.self)
        for d in 0..<D {
            let kLimit = (d == 0) ? 1 : topK
            for kp in 0..<kLimit {
                for kCurr in 0..<topK {
                    let cand = Int(cands[d * 16 + kCurr])
                    var ref: Float = 0
                    for h in 0..<H { ref += Float(act[(d * 16 + kp) * H + h]) * deqW[cand * H + h] }
                    let v = got[(d * 16 + kp) * 16 + kCurr]
                    XCTAssertEqual(v, ref, accuracy: max(1e-4, abs(ref) * 1e-4), "\(label) d=\(d) kp=\(kp) kCurr=\(kCurr)")
                }
            }
        }
    }

    func testDSpineRefineScoresTile16W4A8AndW8A8() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.supportsSimdgroupMMA == true,
            "Metal DSpine Tile16 refine test requires bare-metal Apple Silicon GPU"
        )
        let H = 128, V = 48, D = 2, topK = 16
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: try Self.makeTarget(vocab: V, hidden: H)), weightBasis: .standard)
        let pso = try hal.pipeline("qwg_dspine_refine_scores")
        let act = (0..<(D * 16 * H)).map { Float16(Float((($0 * 17 + 5) % 31) - 15) * 0.08) }
        let cands = (0..<(D * 16)).map { i in Int32(((i / 16) * 19 + (i % 16) * 3 + 1) % V) }
        let xBuf = try sharedBuffer(hal.device, act)
        let candsBuf = try sharedBuffer(hal.device, cands)
        let (w4, d4) = Self.packW4(rows: V, cols: H, grp: 64, seed: 0xD591_4064)
        let (w8, d8) = Self.packW8(rows: V, cols: H, grp: 64, seed: 0xD591_8064)
        try verifyMode(hal: hal, pso: pso, wBuf: try sharedDataBuffer(hal.device, w4),
                       xBuf: xBuf, candsBuf: candsBuf, act: act, deqW: d4, cands: cands,
                       mode: 0x2000_0000 | 4 | (64 << 8), label: "W4A8_G64", H: H, D: D, topK: topK)
        try verifyMode(hal: hal, pso: pso, wBuf: try sharedDataBuffer(hal.device, w8),
                       xBuf: xBuf, candsBuf: candsBuf, act: act, deqW: d8, cands: cands,
                       mode: 0x2000_0000 | 8 | (64 << 8), label: "W8A8_G64", H: H, D: D, topK: topK)
    }

    private struct DSpineStochasticChainP {
        var draftCount: UInt32
        var topK: UInt32
        var vocab: UInt32
        var temperature: Float
        var filterTopK: UInt32
        var filterTopP: Float
        var seedHi: UInt32
        var seedLo: UInt32
        var philoxBaseLo: UInt32
        var philoxBaseHi: UInt32
        var logitScale: Float
        var softcap: Float
    }

    func testDSpineRefineChainStochasticAppliesLogitScaleAndSoftcap() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.supportsSimdgroupMMA == true,
            "Metal DSpine stochastic test requires bare-metal Apple Silicon GPU"
        )
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: try Self.makeTarget(vocab: 64, hidden: 128)), weightBasis: .standard)
        let pso = try hal.pipeline("qwg_dspine_refine_chain_stochastic")
        let topK = 4, D = 1, vocab = 64
        var refineTable = [Float](repeating: 0, count: 256)
        let rawScores: [Float] = [40.0, 32.0, 20.0, 4.0]
        for k in 0..<topK { refineTable[k] = rawScores[k] }
        var cands = [Int32](repeating: 0x7fff_ffff, count: 16)
        for k in 0..<topK { cands[k] = Int32(10 + k) }

        let tableBuf = try sharedBuffer(hal.device, refineTable)
        let candsBuf = try sharedBuffer(hal.device, cands)
        let outToksBuf = try zeroBuffer(hal.device, byteCount: 16)
        let headersBuf = try zeroBuffer(hal.device, byteCount: 64)
        let idsBuf = try zeroBuffer(hal.device, byteCount: 256 * 4)
        let probsBuf = try zeroBuffer(hal.device, byteCount: 256 * 4)

        func runProbs(logitScale: Float, softcap: Float) throws -> [Float] {
            let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            var p = DSpineStochasticChainP(
                draftCount: UInt32(D), topK: UInt32(topK), vocab: UInt32(vocab),
                temperature: 1.0, filterTopK: UInt32(topK), filterTopP: 1.0,
                seedHi: 0, seedLo: 42, philoxBaseLo: 0, philoxBaseHi: 0,
                logitScale: logitScale, softcap: softcap
            )
            enc.setComputePipelineState(pso)
            enc.setBuffer(tableBuf, offset: 0, index: 0)
            enc.setBuffer(candsBuf, offset: 0, index: 1)
            enc.setBuffer(outToksBuf, offset: 0, index: 2)
            enc.setBuffer(headersBuf, offset: 0, index: 3)
            enc.setBuffer(idsBuf, offset: 0, index: 4)
            enc.setBuffer(probsBuf, offset: 0, index: 5)
            enc.setBytes(&p, length: MemoryLayout<DSpineStochasticChainP>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let ptr = probsBuf.contents().assumingMemoryBound(to: Float.self)
            return withExtendedLifetime(probsBuf) { (0..<topK).map { ptr[$0] } }
        }

        let unscaled = try runProbs(logitScale: 1.0, softcap: 0.0)
        let scaledCapped = try runProbs(logitScale: 0.25, softcap: 6.0)
        let transformed = rawScores.map { sc -> Float in
            let s = sc * 0.25
            return 6.0 * tanh(max(-15.0, min(15.0, s / 6.0)))
        }
        let maxT = transformed.max() ?? 0
        let exps = transformed.map { exp($0 - maxT) }
        let sumE = exps.reduce(0, +)
        let expected = exps.map { $0 / sumE }
        for k in 0..<topK {
            XCTAssertEqual(scaledCapped[k], expected[k], accuracy: 1e-4)
        }
        XCTAssertGreaterThan(abs(unscaled[0] - scaledCapped[0]), 0.15)
    }
}
