// QWAttnVerifyNAXTests.swift — Parity tests for split-KV NAX M<=16 verify attention
// against single-row QWAttnDecode.encode on Muse-Glimmer GQA-16 hd=128 geometry.
import Foundation
import Metal
import XCTest
@testable import QWAttn
import QWAlloc
import QWCore
import QWHAL
import QWKV

final class QWAttnVerifyNAXTests: XCTestCase {
    private static func makeGeometry(slidingWindow: Int? = nil) throws -> QWModelGeometry {
        var cfg: [String: Any] = [
            "model_type": slidingWindow == nil ? "llama" : "mistral",
            "hidden_size": 32 * 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "intermediate_size": 256,
            "max_position_embeddings": 2048,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "eos_token_id": 2,
            "vocab_size": 128,
        ]
        if let slidingWindow { cfg["sliding_window"] = slidingWindow }
        let data = try JSONSerialization.data(withJSONObject: cfg)
        return QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: data))
    }

    private static func det(_ seed: Int) -> Float {
        let m = (seed &* 2654435761) & 0xFFFF
        return Float(Int(m % 2001) - 1000) / 1000.0
    }

    private static func makeBuf(_ hal: QWHal, _ vals: [UInt16]) throws -> any MTLBuffer {
        let b = try XCTUnwrap(hal.device.makeBuffer(length: max(16, vals.count * 2), options: .storageModeShared))
        let dst = b.contents()
        withExtendedLifetime(b) {
            vals.withUnsafeBufferPointer { ptr in
                if let base = ptr.baseAddress { dst.copyMemory(from: base, byteCount: ptr.count * 2) }
            }
        }
        return b
    }

    private static func tv(_ buf: any MTLBuffer, offset: Int = 0, count: Int) -> QWTensorValue {
        QWTensorValue(region: QWMRegion(buffer: buf, base: 0, length: buf.length),
                      offset: offset, shape: QWTensorShape([count], .f16))
    }

    private static func readF16(_ buf: any MTLBuffer, count: Int) -> [Float] {
        let ptr = buf.contents().assumingMemoryBound(to: UInt16.self)
        return withExtendedLifetime(buf) { (0..<count).map { AttnTestFixtures.f16(ptr[$0]) } }
    }

    private static func writePagedKV(
        hal: QWHal, views: (k: QWKVLayerView, v: QWKVLayerView),
        k: [UInt16], v: [UInt16], startPos: Int, count: Int, geometry: QWModelGeometry
    ) throws {
        let pso = try hal.pipeline("qwg_kv_paged_write_general")
        let kBuf = try makeBuf(hal, k)
        let vBuf = try makeBuf(hal, v)
        guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
        enc.setComputePipelineState(pso)
        enc.setBuffer(views.k.pool.buffer, offset: views.k.pool.base, index: 0)
        enc.setBuffer(views.v.pool.buffer, offset: views.v.pool.base, index: 1)
        views.k.table.bind(enc, index: 2)
        views.v.table.bind(enc, index: 3)
        enc.setBuffer(kBuf, offset: 0, index: 4)
        enc.setBuffer(vBuf, offset: 0, index: 5)
        var modeU: UInt32 = views.k.mode == .f16 ? 0 : (views.k.mode == .q8 ? 1 : 2)
        enc.setUInt32s(startPos, count, startIndex: 6)
        enc.setBytes(&modeU, length: 4, index: 8)
        enc.dispatchThreadgroups(MTLSize(width: geometry.kvHeads, height: count, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
    }

    private func checkCase(mode: QWKVMode, pos: Int, T: Int, splits: Int, sw: Int?) throws {
        let g = try Self.makeGeometry(slidingWindow: sw)
        let hal = try QWHal(geometry: g)
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable, "requires Metal 4 NAX hardware")
        let dec = try QWAttnDecode(hal: hal, sharedPrefixRows: 8, kvMode: mode, geometry: g)
        XCTAssertTrue(dec.supportsVerifyNAX)

        let total = pos + T
        let env = try AttnTestFixtures.makeDecodeEnv(
            hal: hal, geometry: g, layers: [0], mode: mode,
            tokensCeiling: total + 32, batchRows: T, maxSplits: QWAttnDecode.maxSplits, extraGDNBytes: 4096
        )
        let handle = try env.0.allocate(promptTokens: total)
        try env.0.prepareWrites(handle, positions: 0..<total)
        let views = try env.0.layerViews(handle, layer: 0)

        let kvW = g.kvHeads * g.headDim
        var kAll = [UInt16](repeating: 0, count: total * kvW)
        var vAll = [UInt16](repeating: 0, count: total * kvW)
        for r in 0..<total {
            for e in 0..<kvW {
                let d = e % g.headDim
                let kv = d == 0 ? 1.2 + Float(r) * 0.01 : Self.det(0x1357 &+ r &* 131 &+ e &* 7) * 0.25
                kAll[r * kvW + e] = AttnTestFixtures.f16Bits(kv)
                vAll[r * kvW + e] = AttnTestFixtures.f16Bits(Self.det(0x2468 &+ r &* 197 &+ e &* 11) * 0.35)
            }
        }
        var qAll = [UInt16](repeating: 0, count: T * g.qProjOut)
        for i in 0..<qAll.count {
            qAll[i] = AttnTestFixtures.f16Bits(Self.det(0x9ABC &+ i &* 31) * 0.3)
        }
        try Self.writePagedKV(hal: hal, views: views, k: kAll, v: vAll, startPos: 0, count: total, geometry: g)

        let qBuf = try Self.makeBuf(hal, qAll)
        let kNewBuf = try Self.makeBuf(hal, Array(kAll[(pos * kvW)..<(total * kvW)]))
        let vNewBuf = try Self.makeBuf(hal, Array(vAll[(pos * kvW)..<(total * kvW)]))
        let outCols = g.qHeads * g.headDim
        let refBuf = try XCTUnwrap(hal.device.makeBuffer(length: T * outCols * 2, options: .storageModeShared))
        let gotBuf = try XCTUnwrap(hal.device.makeBuffer(length: T * outCols * 2, options: .storageModeShared))

        guard let (cb1, enc1) = hal.begin() else { throw XCTSkip("no cb1") }
        for qi in 0..<T {
            try dec.encode(
                enc1,
                qgate: Self.tv(qBuf, offset: qi * g.qProjOut * 2, count: g.qProjOut),
                kv: views,
                knew: Self.tv(kNewBuf, offset: qi * kvW * 2, count: kvW),
                vnew: Self.tv(vNewBuf, offset: qi * kvW * 2, count: kvW),
                partials: env.2,
                out: Self.tv(refBuf, offset: qi * outCols * 2, count: outCols),
                C: pos + qi, splits: splits, slidingWindow: sw ?? 0
            )
            enc1.memoryBarrier(scope: .buffers)
        }
        hal.end(cb1, enc1)
        cb1.waitUntilCompleted()
        XCTAssertNil(cb1.error)

        guard let (cb2, enc2) = hal.begin() else { throw XCTSkip("no cb2") }
        try dec.encodeVerifyNAX(
            enc2,
            qgate: Self.tv(qBuf, count: T * g.qProjOut),
            kv: views, partials: env.2,
            out: Self.tv(gotBuf, count: T * outCols),
            pos: pos, T: T, splits: splits, slidingWindow: sw ?? 0
        )
        hal.end(cb2, enc2)
        cb2.waitUntilCompleted()
        XCTAssertNil(cb2.error)

        let ref = Self.readF16(refBuf, count: T * outCols)
        let got = Self.readF16(gotBuf, count: T * outCols)
        var maxDiff: Float = 0
        for i in 0..<ref.count {
            maxDiff = max(maxDiff, abs(ref[i] - got[i]))
        }
        let tol: Float = mode == .f16 ? 1e-3 : 5e-3
        XCTAssertLessThan(maxDiff, tol, "mode=\(mode) pos=\(pos) T=\(T) splits=\(splits) sw=\(sw ?? 0) maxDiff=\(maxDiff)")
    }

    func testVerifyNAXMatchesSingleRowDecodeAcrossKVModes() throws {
        for mode in [QWKVMode.f16, .q8, .q4] {
            try checkCase(mode: mode, pos: 90, T: 16, splits: 1, sw: nil)
            try checkCase(mode: mode, pos: 90, T: 16, splits: 5, sw: nil)
            try checkCase(mode: mode, pos: 90, T: 16, splits: 1, sw: 64)
            try checkCase(mode: mode, pos: 90, T: 16, splits: 5, sw: 64)
            try checkCase(mode: mode, pos: 280, T: 16, splits: 5, sw: 64)
        }
    }
}
