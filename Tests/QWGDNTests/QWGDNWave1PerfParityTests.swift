// QWGDNWave1PerfParityTests.swift — Bit-exact parity tests for 512-thread GDN f32 _k4
// deferred replay and multi-row / strided KDA low-rank gate kernels.
import Foundation
import Metal
import XCTest
import QWAlloc
import QWCore
@testable import QWGDN
import QWHAL

final class QWGDNWave1PerfParityTests: XCTestCase {
    private func makeHal(geometry: QWModelGeometry = .qwen38_27b) throws -> QWHal {
        do { return try QWHal(geometry: geometry) }
        catch { throw XCTSkip("QWHal unavailable: \(error)") }
    }

    private func alloc<T>(_ reg: QWSubAllocator, _ shape: QWTensorShape, _ values: [T]) throws -> QWTensorValue {
        let t = try reg.allocate(shape)
        let dst = t.region.buffer.contents().advanced(by: t.region.base + t.offset)
        withExtendedLifetime(t.region.buffer) {
            values.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                dst.copyMemory(from: raw.baseAddress!, byteCount: raw.count)
            }
        }
        return t
    }

    private func bytes(of t: QWTensorValue) -> Data {
        let src = t.region.buffer.contents().advanced(by: t.region.base + t.offset)
        return withExtendedLifetime(t.region.buffer) {
            Data(bytes: src, count: t.bytes)
        }
    }

    func testGDNF32K4DeferredReplayBitExact() throws {
        let hal = try makeHal()
        let vh = 48, kh = 16, hd = 128, qkv = 10240, zCh = 6144
        let keyDim = kh * hd, valDim = vh * hd, logStride = keyDim + valDim + vh
        let rows1 = 5, rows2 = 4

        let y1 = (0..<(rows1 * qkv)).map { sin(Float($0) * 0.013) * 0.2 }
        let z1 = (0..<(rows1 * zCh)).map { cos(Float($0) * 0.019) * 0.35 }
        let b1 = (0..<(rows1 * vh)).map { 0.15 + 0.55 * Float($0 % vh) / Float(vh) }
        let g1 = (0..<(rows1 * vh)).map { -0.04 - 0.18 * Float($0 % 7) / 7.0 }
        let y2 = (0..<(rows2 * qkv)).map { cos(Float($0) * 0.011) * 0.22 }
        let z2 = (0..<(rows2 * zCh)).map { sin(Float($0) * 0.023) * 0.3 }
        let b2 = (0..<(rows2 * vh)).map { 0.2 + 0.5 * Float(($0 + 3) % vh) / Float(vh) }
        let g2 = (0..<(rows2 * vh)).map { -0.06 - 0.15 * Float(($0 + 2) % 5) / 5.0 }
        let nw = (0..<hd).map { Float(0.85 + 0.15 * sin(Float($0) * 0.07)) }
        let sInit = (0..<(vh * hd * hd)).map { sin(Float($0) * 0.0029) * 0.09 }

        func run(cap: Int) throws -> (out1: Data, out2: Data, end1: Data, mid2: Data, end2: Data) {
            let arena = try QWArena(hal: hal, weights: 64 << 10, activations: 16 << 20, kv: 0, gdnStates: 48 << 20)
            let act = arena.activationsRegion()
            let st = arena.gdnRegion()
            let y1T = try alloc(act, QWTensorShape([rows1 * qkv], .f32), y1)
            let z1T = try alloc(act, QWTensorShape([rows1 * zCh], .f32), z1)
            let b1T = try alloc(act, QWTensorShape([rows1 * vh], .f32), b1)
            let g1T = try alloc(act, QWTensorShape([rows1 * vh], .f32), g1)
            let y2T = try alloc(act, QWTensorShape([rows2 * qkv], .f32), y2)
            let z2T = try alloc(act, QWTensorShape([rows2 * zCh], .f32), z2)
            let b2T = try alloc(act, QWTensorShape([rows2 * vh], .f32), b2)
            let g2T = try alloc(act, QWTensorShape([rows2 * vh], .f32), g2)
            let nwT = try alloc(act, QWTensorShape([hd], .f32), nw)
            let out1 = try act.allocate(QWTensorShape([rows1 * zCh], .f32))
            let out2 = try act.allocate(QWTensorShape([rows2 * zCh], .f32))
            let s0 = try alloc(st, QWTensorShape([vh, hd, hd], .f32), sInit)
            let sEnd1 = try st.allocate(QWTensorShape([vh, hd, hd], .f32))
            let sMid2 = try st.allocate(QWTensorShape([vh, hd, hd], .f32))
            let sEnd2 = try st.allocate(QWTensorShape([vh, hd, hd], .f32))
            let replayLog = try act.allocate(QWTensorShape([24 * logStride], .f32))

            guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
            try QWHalSimulation.$maxThreadsPerThreadgroup.withValue(cap) {
                XCTAssertTrue(try QWGDNF32.supportsDeferredReplay(hal: hal))
                try QWGDNF32.encodeRecurrentRowsF32(
                    enc, hal: hal, y: y1T, betas: b1T, glog: g1T, state: s0,
                    z: z1T, zStride: zCh, normWeight: nwT, out: out1, rows: rows1,
                    deferred: .init(stateEnd: sEnd1, replayLog: replayLog, replayCount: 0, readBank: 0))
                try QWGDNF32.encodeRecurrentRowsF32(
                    enc, hal: hal, y: y2T, betas: b2T, glog: g2T, state: s0,
                    z: z2T, zStride: zCh, normWeight: nwT, out: out2, rows: rows2,
                    deferred: .init(stateEnd: sEnd2, replayLog: replayLog, stateMid: sMid2,
                                    replayCount: 3, readBank: 0))
            }
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            return (bytes(of: out1), bytes(of: out2), bytes(of: sEnd1), bytes(of: sMid2), bytes(of: sEnd2))
        }

        let r1024 = try run(cap: 1024)
        let r512 = try run(cap: 512)
        XCTAssertEqual(r512.out1, r1024.out1)
        XCTAssertEqual(r512.out2, r1024.out2)
        XCTAssertEqual(r512.end1, r1024.end1)
        XCTAssertEqual(r512.mid2, r1024.mid2)
        XCTAssertEqual(r512.end2, r1024.end2)
    }

    func testKDAGatesMultiRowAndStridedBitExact() throws {
        let cfg: [String: Any] = [
            "model_type": "qwen3_5_text",
            "hidden_size": 512, "intermediate_size": 1024, "num_hidden_layers": 2,
            "full_attention_interval": 2,
            "layer_types": ["linear_attention", "full_attention"], "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 128, "partial_rotary_factor": 1.0, "max_position_embeddings": 1024, "rms_norm_eps": 1e-6,
            "vocab_size": 64, "eos_token_id": 2,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "kda_config": ["low_rank_dim": 64, "vector_decay": true],
        ]
        let geo = QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: cfg)))
        let hal = try makeHal(geometry: geo)
        let dec = try QWGDNDecode(hal: hal)
        let vh = geo.gdnVHeads, zCh = geo.gdnZChannels, lr = 64
        let fgbC = 2 * lr + vh, qkvC = geo.gdnQKVChannels, mergedStride = qkvC + fgbC
        let rows = 6

        let fgbVals = (0..<(rows * fgbC)).map { Float16(sin(Float($0) * 0.037) * 0.8) }
        var mergedVals = [Float16](repeating: 0, count: rows * mergedStride)
        for r in 0..<rows {
            for c in 0..<fgbC { mergedVals[r * mergedStride + qkvC + c] = fgbVals[r * fgbC + c] }
        }
        let fBVals = (0..<(zCh * lr)).map { Float16(cos(Float($0) * 0.019) * 0.25) }
        let gBVals = (0..<(zCh * lr)).map { Float16(sin(Float($0) * 0.023) * 0.25) }
        let aLogVals = (0..<vh).map { Float(-0.4 + 0.1 * Float($0)) }
        let dtBiasVals = (0..<zCh).map { Float(0.05 * sin(Float($0) * 0.11)) }

        let arena = try QWArena(hal: hal, weights: 2 << 20, activations: 2 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let fgbCompact = try alloc(act, QWTensorShape([rows * fgbC], .f16), fgbVals)
        let fgbMerged = try alloc(act, QWTensorShape([rows * mergedStride], .f16), mergedVals)
        let fgbStrided = QWTensorValue(region: fgbMerged.region, offset: fgbMerged.offset + qkvC * 2,
                                       shape: QWTensorShape([(rows - 1) * mergedStride + fgbC], .f16))
        let fBT = try alloc(act, QWTensorShape([zCh * lr], .f16), fBVals)
        let gBT = try alloc(act, QWTensorShape([zCh * lr], .f16), gBVals)
        let aLogT = try alloc(act, QWTensorShape([vh], .f32), aLogVals)
        let dtBiasT = try alloc(act, QWTensorShape([zCh], .f32), dtBiasVals)

        let bRef = try act.allocate(QWTensorShape([rows * vh], .f32))
        let gRef = try act.allocate(QWTensorShape([rows * zCh], .f32))
        let zRef = try act.allocate(QWTensorShape([rows * zCh], .f16))
        let bMR = try act.allocate(QWTensorShape([rows * vh], .f32))
        let gMR = try act.allocate(QWTensorShape([rows * zCh], .f32))
        let zMR = try act.allocate(QWTensorShape([rows * zCh], .f16))
        let bStr = try act.allocate(QWTensorShape([rows * vh], .f32))
        let gStr = try act.allocate(QWTensorShape([rows * zCh], .f32))
        let zStr = try act.allocate(QWTensorShape([rows * zCh], .f16))

        guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
        for r in 0..<rows {
            try dec.encodeKDAGates(
                enc, fgb: fgbCompact.slice(byteOffset: r * fgbC * 2, count: fgbC, dtype: .f16),
                fB: fBT, gB: gBT, aLog: aLogT, dtBias: dtBiasT,
                betas: bRef.slice(byteOffset: r * vh * 4, count: vh, dtype: .f32),
                glog: gRef.slice(byteOffset: r * zCh * 4, count: zCh, dtype: .f32),
                zOut: zRef.slice(byteOffset: r * zCh * 2, count: zCh, dtype: .f16),
                rows: 1, lowRankDim: lr)
        }
        try dec.encodeKDAGates(enc, fgb: fgbCompact, fB: fBT, gB: gBT, aLog: aLogT, dtBias: dtBiasT,
                               betas: bMR, glog: gMR, zOut: zMR, rows: rows, lowRankDim: lr)
        try dec.encodeKDAGates(enc, fgb: fgbStrided, fB: fBT, gB: gBT, aLog: aLogT, dtBias: dtBiasT,
                               betas: bStr, glog: gStr, zOut: zStr, rows: rows, lowRankDim: lr,
                               fgbRowStride: mergedStride)
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        XCTAssertEqual(bytes(of: bMR), bytes(of: bRef))
        XCTAssertEqual(bytes(of: gMR), bytes(of: gRef))
        XCTAssertEqual(bytes(of: zMR), bytes(of: zRef))
        XCTAssertEqual(bytes(of: bStr), bytes(of: bRef))
        XCTAssertEqual(bytes(of: gStr), bytes(of: gRef))
        XCTAssertEqual(bytes(of: zStr), bytes(of: zRef))
    }
}
