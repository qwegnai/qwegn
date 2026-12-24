// Tile16HCParityTests.swift — GPU parity tests for fused Tile16 W{4,8}A8 HyperConnection kernels and hcMix routing.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
@testable import QWHyperPLE
@testable import QWEngine
import XCTest

final class Tile16HCParityTests: XCTestCase {
    private static func makeDescriptor(hidden: Int = 128, lowrank: Int = 64, hc: Int = 4) throws -> QWModelDescriptor {
        let obj: [String: Any] = [
            "model_type": "qwen4_moe", "hidden_size": hidden, "vocab_size": 1024, "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256, "rms_norm_eps": 1e-6,
            "max_position_embeddings": 131072, "eos_token_id": 248044, "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_value_head_dim": 128, "output_gate_type": "sigmoid", "indexer_n_heads": 4,
            "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_compress_ratio": 4, "indexer_budget": 2048,
            "num_experts": 32, "num_experts_per_tok": 4, "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64, "hc_count": hc, "hc_lowrank": lowrank,
            "rope_parameters": ["rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25],
        ]
        return try QWModelDescriptor.decode(configJSON: try JSONSerialization.data(withJSONObject: obj))
    }

    private static func randF32(_ n: Int, seed: UInt64, scale: Float = 0.25) -> [Float] {
        var s = seed
        var out = [Float](repeating: 0, count: n)
        for i in 0..<n {
            s = s &* 6364136223846793005 &+ 1442695040888963407
            out[i] = Float(Int64(bitPattern: s >> 33) % 2001 - 1000) / 1000.0 * scale
        }
        return out
    }

    private static func fwht32(_ v: [Float]) -> [Float] {
        var out = v
        let inv: Float = 1.0 / sqrt(32.0)
        for off in stride(from: 0, to: out.count, by: 32) {
            var h = 1
            while h < 32 {
                var i = 0
                while i < 32 {
                    for j in 0..<h {
                        let a = out[off + i + j], b = out[off + i + j + h]
                        out[off + i + j] = a + b
                        out[off + i + j + h] = a - b
                    }
                    i += h * 2
                }
                h *= 2
            }
            for j in 0..<32 { out[off + j] *= inv }
        }
        return out
    }

    private static func makeTile16Weight(
        arena: QWArena, n: Int, k: Int, bits: Int, group: Int, rotated: Bool, seed: UInt64
    ) throws -> (view: QWWeightView, dense: [Float]) {
        let kg = k / group, tilesN = n / 16, subs = group / 32
        let qsBytes = subs * 32 * (bits == 8 ? 16 : 8), tBytes = qsBytes + 64
        var s = seed
        func nxt() -> UInt64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s }
        let scScale: Float = bits == 8 ? 0.0004 : 0.003
        var sc = [Float16](repeating: 0, count: n * kg)
        var bi = [Float16](repeating: 0, count: n * kg)
        var qU8 = [UInt8](repeating: 0, count: bits == 4 ? n * k : 0)
        var qI8 = [Int8](repeating: 0, count: bits == 8 ? n * k : 0)
        var dense = [Float](repeating: 0, count: n * k)
        for r in 0..<n {
            for g in 0..<kg {
                let sv = Float16(Float(Int(nxt() % 120) + 10) * scScale)
                let bv = Float16(Float(Int(nxt() % 80) - 40) * 0.002)
                sc[r * kg + g] = sv; bi[r * kg + g] = bv
                for j in 0..<group {
                    let idx = r * k + g * group + j
                    if bits == 4 {
                        let q = UInt8(nxt() & 0xF)
                        qU8[idx] = q
                        dense[idx] = rotated ? (Float(q) * Float(sv) + Float(bv)) : ((Float(q) + Float(bv)) * Float(sv))
                    } else {
                        let q = Int8(Int(nxt() % 255) - 127)
                        qI8[idx] = q
                        dense[idx] = Float(q) * Float(sv) + Float(bv)
                    }
                }
            }
        }
        var raw = Data(count: tilesN * kg * tBytes)
        raw.withUnsafeMutableBytes { buf in
            let dst = buf.baseAddress!
            for tn in 0..<tilesN {
                for g in 0..<kg {
                    let tp = dst.advanced(by: (tn * kg + g) * tBytes)
                    let sb = tp.advanced(by: qsBytes).assumingMemoryBound(to: UInt16.self)
                    for r in 0..<16 {
                        sb[r * 2 + 0] = sc[(tn * 16 + r) * kg + g].bitPattern
                        sb[r * 2 + 1] = bi[(tn * 16 + r) * kg + g].bitPattern
                    }
                    packSubTile(qU8: qU8, qI8: qI8, bits: bits, subs: subs, k: k, group: group,
                                tn: tn, g: g, dst: tp)
                }
            }
        }
        let wBuf = try arena.weightsRegion().allocate(QWTensorShape([raw.count / 2], .f16))
        let wDst = arena.cpuPointer(of: wBuf)
        withExtendedLifetime(wBuf.region.buffer) {
            raw.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
                wDst.copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
            }
        }
        let kind: QWWeightView.ContainerKind = bits == 8
            ? .w8a8Swiz(group: group, rotated: rotated)
            : .w4a8Swiz(group: group, rotated: rotated)
        return (try XCTUnwrap(QWWeightView(blocks: wBuf, n: n, k: k, containerKind: kind)), dense)
    }

    private static func packSubTile(
        qU8: [UInt8], qI8: [Int8], bits: Int, subs: Int, k: Int, group: Int,
        tn: Int, g: Int, dst: UnsafeMutableRawPointer
    ) {
        for sub in 0..<subs {
            for lane in 0..<32 {
                let qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), fn = ((qid & 2) | (lane & 1)) * 4
                let r0 = tn * 16 + fm, r1 = r0 + 8, kb = g * group + sub * 32 + fn
                if bits == 4 {
                    var wx: UInt32 = 0, wy: UInt32 = 0
                    for j in 0..<4 {
                        wx |= (UInt32(qU8[r0 * k + kb + j] & 0xF) | (UInt32(qU8[r0 * k + kb + 16 + j] & 0xF) << 4)) << (j * 8)
                        wy |= (UInt32(qU8[r1 * k + kb + j] & 0xF) | (UInt32(qU8[r1 * k + kb + 16 + j] & 0xF) << 4)) << (j * 8)
                    }
                    dst.assumingMemoryBound(to: SIMD2<UInt32>.self)[sub * 32 + lane] = SIMD2(wx, wy)
                } else {
                    var wx: UInt32 = 0, wy: UInt32 = 0, wz: UInt32 = 0, ww: UInt32 = 0
                    for j in 0..<4 {
                        let sh = j * 8
                        wx |= UInt32(UInt8(bitPattern: qI8[r0 * k + kb + j])) << sh
                        wy |= UInt32(UInt8(bitPattern: qI8[r1 * k + kb + j])) << sh
                        wz |= UInt32(UInt8(bitPattern: qI8[r0 * k + kb + 16 + j])) << sh
                        ww |= UInt32(UInt8(bitPattern: qI8[r1 * k + kb + 16 + j])) << sh
                    }
                    dst.assumingMemoryBound(to: SIMD4<UInt32>.self)[sub * 32 + lane] = SIMD4(wx, wy, wz, ww)
                }
            }
        }
    }

    private static func matvec(_ w: [Float], _ x: [Float], n: Int, k: Int) -> [Float] {
        var y = [Float](repeating: 0, count: n)
        for r in 0..<n {
            var s: Float = 0
            for c in 0..<k { s += w[r * k + c] * x[c] }
            y[r] = s
        }
        return y
    }

    private static func maxDiff(_ a: [Float], _ b: [Float]) -> Float {
        var d: Float = 0
        for i in 0..<a.count { d = max(d, abs(a[i] - b[i])) }
        return d
    }

    func testRequiredSpecsIncludesTile16HC() {
        let s4 = QWGemmW4A8.requiredSpecs(group: 64, bits: 4, useNAX: true, hasHyperConnections: true).map(\.name)
        let s8 = QWGemmW4A8.requiredSpecs(group: 64, bits: 8, useNAX: false, hasHyperConnections: true).map(\.name)
        XCTAssertFalse(s4.contains("qwg_hc_norm_down_inject_w4a8_g64_f32"))
        XCTAssertTrue(s4.contains("qwg_hc_down_inject_w4a8_g64_f32"))
        XCTAssertTrue(s4.contains("qwg_hc_up_mix_h32_w4a8_g64_f32"))
        XCTAssertFalse(s8.contains("qwg_hc_norm_down_inject_w8a8_g64_f32"))
        XCTAssertTrue(s8.contains("qwg_hc_down_inject_w8a8_g64_f32"))
        XCTAssertTrue(s8.contains("qwg_hc_up_mix_h32_w8a8_g64_f32"))
    }

    func testTile16HCNormDownInjectDownAndUpMixParity() throws {
        let hidden = 128, hc = 4, width = hc * hidden, lowrank = 128, maxRows = 8, eps: Float = 1e-6
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: try Self.makeDescriptor(hidden: hidden, lowrank: lowrank, hc: hc)))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")
        let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 16 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let xVals = Self.randF32(maxRows * width, seed: 0x31, scale: 0.3)
        let srcVals = Self.randF32(maxRows * hidden, seed: 0x32, scale: 0.2)
        let injVals = Self.randF32(maxRows * hc, seed: 0x33, scale: 0.5)
        let normVals = Self.randF32(width, seed: 0x34, scale: 0.2)
        let injWVals = Self.randF32(hc * width, seed: 0x35, scale: 0.1).map { Float(bitPattern: ($0.bitPattern & 0xFFFF_0000)) }
        let xIn = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let srcIn = try act.allocate(QWTensorShape([maxRows * hidden], .f32))
        let injIn = try act.allocate(QWTensorShape([maxRows * hc], .f32))
        let normW = try arena.weightsRegion().allocate(QWTensorShape([width], .f32))
        let injW = try arena.weightsRegion().allocate(QWTensorShape([hc * width], .bf16))
        let xOut = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let xn = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let xRot = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let yLow = try act.allocate(QWTensorShape([maxRows * lowrank], .f32))
        let yLow2 = try act.allocate(QWTensorShape([maxRows * lowrank], .f32))
        let yInj = try act.allocate(QWTensorShape([maxRows * hc], .f32))
        let yInj2 = try act.allocate(QWTensorShape([maxRows * hc], .f32))
        let mixed = try act.allocate(QWTensorShape([maxRows * hidden], .f32))
        let rotMixed = try act.allocate(QWTensorShape([maxRows * hidden], .f32))
        arena.write(xIn, from: xVals); arena.write(srcIn, from: srcVals); arena.write(injIn, from: injVals)
        arena.write(normW, from: normVals)
        arena.write(injW, from: injWVals.map { UInt16($0.bitPattern >> 16) })

        let configs: [(bits: Int, group: Int, rotated: Bool)] = [
            (4, 64, true), (8, 64, true), (4, 64, false), (4, 128, true), (8, 128, true),
        ]
        for cfg in configs {
            let down = try Self.makeTile16Weight(arena: arena, n: lowrank, k: width, bits: cfg.bits, group: cfg.group, rotated: cfg.rotated, seed: UInt64(0x40 + cfg.bits + cfg.group))
            let up = try Self.makeTile16Weight(arena: arena, n: width, k: lowrank, bits: cfg.bits, group: cfg.group, rotated: cfg.rotated, seed: UInt64(0x50 + cfg.bits + cfg.group))
            for headOnly in [false, true] {
                let hcParam = headOnly ? 0 : hc
                for rows in [1, 4, 7, 8] {
                    guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
                    let ok = try QWGemm.encodeFnHCNormDownInjectDecode(
                        enc, hal: hal, downWeight: down.view, x: xIn, src: srcIn, inj: injIn, xOut: xOut,
                        normWeight: normW, xn: xn, yLow: yLow, injWeight: headOnly ? normW : injW,
                        yInj: headOnly ? yLow : yInj, width: width, hidden: hidden, eps: eps,
                        hc: hcParam, scale: Float(hc), rows: rows)
                    XCTAssertFalse(ok)
                    try QWGemm.encodeFnHCInjectNormRot(enc, hal: hal, base: xIn, src: srcIn, inj: injIn,
                                                       xOut: xOut, weight: normW, xn: xn, rot: xRot,
                                                       rows: rows, width: width, hidden: hidden, eps: eps)
                    enc.memoryBarrier(scope: .buffers)
                    try QWGemm.encodeFnHCDownInjectDecode(enc, hal: hal, downWeight: down.view, xRot: xRot,
                                                          yLow: yLow, injWeight: headOnly ? normW : injW, xXn: xn,
                                                          yInj: headOnly ? yLow : yInj, hc: hcParam, scale: Float(hc), rows: rows)
                    enc.memoryBarrier(scope: .buffers)
                    try QWGemm.encodeFnHCUpMixRot(enc, hal: hal, upWeight: up.view, hcLow: yLow, xn: xn,
                                                  mixed: mixed, rotMixed: rotMixed, rows: rows, hidden: hidden, hc: hc)
                    hal.end(cb, enc); cb.waitUntilCompleted()
                    XCTAssertNil(cb.error)
                    let gotLow = arena.read(yLow, as: Float.self, count: rows * lowrank)
                    let gotMix = arena.read(mixed, as: Float.self, count: rows * hidden)
                    let gotRot = arena.read(rotMixed, as: Float.self, count: rows * hidden)
                    let gotInj = headOnly ? [] : arena.read(yInj, as: Float.self, count: rows * hc)
                    var wantLow = [Float](repeating: 0, count: rows * lowrank)
                    var wantMix = [Float](repeating: 0, count: rows * hidden)
                    var wantRot = [Float](repeating: 0, count: rows * hidden)
                    var wantInj = [Float](repeating: 0, count: headOnly ? 0 : rows * hc)
                    for r in 0..<rows {
                        var xnr = [Float](repeating: 0, count: width)
                        for g in 0..<hc {
                            var ss: Float = 0
                            var xv = [Float](repeating: 0, count: hidden)
                            for d in 0..<hidden {
                                let v = xVals[r * width + g * hidden + d] + srcVals[r * hidden + d] * injVals[r * hc + g]
                                xv[d] = v; ss += v * v
                            }
                            let inv = 1.0 / sqrt(ss / Float(hidden) + eps)
                            for d in 0..<hidden { xnr[g * hidden + d] = xv[d] * inv * (1.0 + normVals[g * hidden + d]) }
                        }
                        let xInD = hal.weightBasis.rotatesActivations ? Self.fwht32(xnr) : xnr
                        let rawLow = Self.matvec(down.dense, xInD, n: lowrank, k: width)
                        var lr = [Float](repeating: 0, count: lowrank)
                        for i in 0..<lowrank {
                            let z = rawLow[i] / Float(hc)
                            lr[i] = z / (1.0 + exp(-z)); wantLow[r * lowrank + i] = lr[i]
                        }
                        if !headOnly {
                            let rawInj = Self.matvec(injWVals, xnr, n: hc, k: width)
                            for i in 0..<hc { wantInj[r * hc + i] = 2.0 / (1.0 + exp(-rawInj[i] / Float(hc))) }
                        }
                        let lInU = hal.weightBasis.rotatesActivations ? Self.fwht32(lr) : lr
                        let gate = Self.matvec(up.dense, lInU, n: width, k: lowrank)
                        var mr = [Float](repeating: 0, count: hidden)
                        for d in 0..<hidden {
                            var s: Float = 0
                            for g in 0..<hc { s += (1.0 / (1.0 + exp(-gate[g * hidden + d]))) * xnr[g * hidden + d] }
                            mr[d] = s / Float(hc); wantMix[r * hidden + d] = mr[d]
                        }
                        let mrot = Self.fwht32(mr)
                        for d in 0..<hidden { wantRot[r * hidden + d] = mrot[d] }
                    }
                    XCTAssertLessThan(Self.maxDiff(gotLow, wantLow), 1e-4, "low cfg=\(cfg) headOnly=\(headOnly) rows=\(rows)")
                    XCTAssertLessThan(Self.maxDiff(gotMix, wantMix), 1e-4, "mix cfg=\(cfg) headOnly=\(headOnly) rows=\(rows)")
                    XCTAssertLessThan(Self.maxDiff(gotRot, wantRot), 1e-4, "rot cfg=\(cfg) headOnly=\(headOnly) rows=\(rows)")
                    if !headOnly {
                        XCTAssertLessThan(Self.maxDiff(gotInj, wantInj), 1e-4, "inj cfg=\(cfg) rows=\(rows)")
                    }
                    if !headOnly && rows == 8 {
                        guard let (cb2, enc2) = hal.begin() else { throw XCTSkip("no command buffer") }
                        try QWGemm.encodeFnHCInjectNormRot(enc2, hal: hal, base: xIn, src: srcIn, inj: injIn,
                                                           xOut: xOut, weight: normW, xn: xn, rot: xRot,
                                                           rows: rows, width: width, hidden: hidden, eps: eps)
                        enc2.memoryBarrier(scope: .buffers)
                        try QWGemm.encodeFnHCDownInjectDecode(enc2, hal: hal, downWeight: down.view, xRot: xRot,
                                                              yLow: yLow2, injWeight: injW, xXn: xn, yInj: yInj2,
                                                              hc: hc, scale: Float(hc), rows: rows)
                        hal.end(cb2, enc2); cb2.waitUntilCompleted()
                        XCTAssertNil(cb2.error)
                        XCTAssertLessThan(Self.maxDiff(arena.read(yLow2, as: Float.self, count: rows * lowrank), wantLow), 1e-4)
                        XCTAssertLessThan(Self.maxDiff(arena.read(yInj2, as: Float.self, count: rows * hc), wantInj), 1e-4)
                    }
                }
            }
        }
    }

    func testTile16HCNonPow2HiddenParity() throws {
        let hidden = 160, hc = 4, width = hc * hidden, lowrank = 64, rows = 8, eps: Float = 1e-6
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: try Self.makeDescriptor(hidden: hidden, lowrank: lowrank, hc: hc)))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")
        let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 16 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let xVals = Self.randF32(rows * width, seed: 0x71, scale: 0.3)
        let srcVals = Self.randF32(rows * hidden, seed: 0x72, scale: 0.2)
        let injVals = Self.randF32(rows * hc, seed: 0x73, scale: 0.5)
        let normVals = Self.randF32(width, seed: 0x74, scale: 0.2)
        let injWVals = Self.randF32(hc * width, seed: 0x75, scale: 0.1).map { Float(bitPattern: ($0.bitPattern & 0xFFFF_0000)) }
        let xIn = try act.allocate(QWTensorShape([rows * width], .f32))
        let srcIn = try act.allocate(QWTensorShape([rows * hidden], .f32))
        let injIn = try act.allocate(QWTensorShape([rows * hc], .f32))
        let normW = try arena.weightsRegion().allocate(QWTensorShape([width], .f32))
        let injW = try arena.weightsRegion().allocate(QWTensorShape([hc * width], .bf16))
        let xOut = try act.allocate(QWTensorShape([rows * width], .f32))
        let xn = try act.allocate(QWTensorShape([rows * width], .f32))
        let yLow = try act.allocate(QWTensorShape([rows * lowrank], .f32))
        let yInj = try act.allocate(QWTensorShape([rows * hc], .f32))
        let mixed = try act.allocate(QWTensorShape([rows * hidden], .f32))
        let rotMixed = try act.allocate(QWTensorShape([rows * hidden], .f32))
        arena.write(xIn, from: xVals); arena.write(srcIn, from: srcVals); arena.write(injIn, from: injVals)
        arena.write(normW, from: normVals); arena.write(injW, from: injWVals.map { UInt16($0.bitPattern >> 16) })
        let down = try Self.makeTile16Weight(arena: arena, n: lowrank, k: width, bits: 4, group: 64, rotated: true, seed: 0x81)
        let up = try Self.makeTile16Weight(arena: arena, n: width, k: lowrank, bits: 4, group: 64, rotated: true, seed: 0x82)
        guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
        let xRot = try act.allocate(QWTensorShape([rows * width], .f32))
        XCTAssertFalse(try QWGemm.encodeFnHCNormDownInjectDecode(
            enc, hal: hal, downWeight: down.view, x: xIn, src: srcIn, inj: injIn, xOut: xOut,
            normWeight: normW, xn: xn, yLow: yLow, injWeight: injW, yInj: yInj,
            width: width, hidden: hidden, eps: eps, hc: hc, scale: Float(hc), rows: rows))
        try QWGemm.encodeFnHCInjectNormRot(enc, hal: hal, base: xIn, src: srcIn, inj: injIn,
                                           xOut: xOut, weight: normW, xn: xn, rot: xRot,
                                           rows: rows, width: width, hidden: hidden, eps: eps)
        enc.memoryBarrier(scope: .buffers)
        try QWGemm.encodeFnHCDownInjectDecode(enc, hal: hal, downWeight: down.view, xRot: xRot,
                                              yLow: yLow, injWeight: injW, xXn: xn, yInj: yInj,
                                              hc: hc, scale: Float(hc), rows: rows)
        enc.memoryBarrier(scope: .buffers)
        try QWGemm.encodeFnHCUpMixRot(enc, hal: hal, upWeight: up.view, hcLow: yLow, xn: xn,
                                      mixed: mixed, rotMixed: rotMixed, rows: rows, hidden: hidden, hc: hc)
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let gotLow = arena.read(yLow, as: Float.self, count: rows * lowrank)
        let gotInj = arena.read(yInj, as: Float.self, count: rows * hc)
        let gotMix = arena.read(mixed, as: Float.self, count: rows * hidden)
        let gotRot = arena.read(rotMixed, as: Float.self, count: rows * hidden)
        guard let (cbNoInj, encNoInj) = hal.begin() else { throw XCTSkip("no command buffer") }
        XCTAssertFalse(try QWGemm.encodeFnHCNormDownInjectDecode(
            encNoInj, hal: hal, downWeight: down.view, x: xIn, src: nil, inj: nil, xOut: nil,
            normWeight: normW, xn: xn, yLow: yLow, injWeight: injW, yInj: yInj,
            width: width, hidden: hidden, eps: eps, hc: hc, scale: Float(hc), rows: 1))
        hal.end(cbNoInj, encNoInj); cbNoInj.waitUntilCompleted()
        XCTAssertNil(cbNoInj.error)
        var wantLow = [Float](repeating: 0, count: rows * lowrank)
        var wantInj = [Float](repeating: 0, count: rows * hc)
        var wantMix = [Float](repeating: 0, count: rows * hidden)
        var wantRot = [Float](repeating: 0, count: rows * hidden)
        for r in 0..<rows {
            var xnr = [Float](repeating: 0, count: width)
            for g in 0..<hc {
                var ss: Float = 0
                var xv = [Float](repeating: 0, count: hidden)
                for d in 0..<hidden {
                    let v = xVals[r * width + g * hidden + d] + srcVals[r * hidden + d] * injVals[r * hc + g]
                    xv[d] = v; ss += v * v
                }
                let inv = 1.0 / sqrt(ss / Float(hidden) + eps)
                for d in 0..<hidden { xnr[g * hidden + d] = xv[d] * inv * (1.0 + normVals[g * hidden + d]) }
            }
            let rawLow = Self.matvec(down.dense, hal.weightBasis.rotatesActivations ? Self.fwht32(xnr) : xnr, n: lowrank, k: width)
            var lr = [Float](repeating: 0, count: lowrank)
            for i in 0..<lowrank { let z = rawLow[i] / Float(hc); lr[i] = z / (1.0 + exp(-z)); wantLow[r * lowrank + i] = lr[i] }
            let rawInj = Self.matvec(injWVals, xnr, n: hc, k: width)
            for i in 0..<hc { wantInj[r * hc + i] = 2.0 / (1.0 + exp(-rawInj[i] / Float(hc))) }
            let gate = Self.matvec(up.dense, hal.weightBasis.rotatesActivations ? Self.fwht32(lr) : lr, n: width, k: lowrank)
            var mr = [Float](repeating: 0, count: hidden)
            for d in 0..<hidden {
                var s: Float = 0
                for g in 0..<hc { s += (1.0 / (1.0 + exp(-gate[g * hidden + d]))) * xnr[g * hidden + d] }
                mr[d] = s / Float(hc); wantMix[r * hidden + d] = mr[d]
            }
            let mrot = Self.fwht32(mr)
            for d in 0..<hidden { wantRot[r * hidden + d] = mrot[d] }
        }
        XCTAssertLessThan(Self.maxDiff(gotLow, wantLow), 1e-4)
        XCTAssertLessThan(Self.maxDiff(gotInj, wantInj), 1e-4)
        XCTAssertLessThan(Self.maxDiff(gotMix, wantMix), 1e-4)
        XCTAssertLessThan(Self.maxDiff(gotRot, wantRot), 1e-4)
    }

    func testTile16HCMixPrefillRows16And64() throws {
        let hidden = 128, hc = 4, width = hc * hidden, lowrank = 64, maxT = 64
        let desc = try Self.makeDescriptor(hidden: hidden, lowrank: lowrank, hc: hc)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")
        let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 16 << 20, kv: 0, gdnStates: 0)
        let normW = try arena.weightsRegion().allocate(QWTensorShape([width], .f32))
        let injW = try arena.weightsRegion().allocate(QWTensorShape([hc * width], .bf16))
        arena.write(normW, from: Self.randF32(width, seed: 0x61, scale: 0.2))
        arena.write(injW, from: Self.randF32(hc * width, seed: 0x62, scale: 0.1).map { UInt16($0.bitPattern >> 16) })
        let down = try Self.makeTile16Weight(arena: arena, n: lowrank, k: width, bits: 4, group: 64, rotated: true, seed: 0x63)
        let up = try Self.makeTile16Weight(arena: arena, n: width, k: lowrank, bits: 8, group: 64, rotated: true, seed: 0x64)
        let hcObj = FNGPUHC(norm: normW, injectBF16: injW, down: down.view, up: up.view, hc: hc, hidden: hidden, lowrank: lowrank, eps: 1e-6)
        let stream = try arena.activationsRegion().allocate(QWTensorShape([maxT * width], .f32))
        let mixed = try arena.activationsRegion().allocate(QWTensorShape([maxT * hidden], .f32))
        let inj = try arena.activationsRegion().allocate(QWTensorShape([maxT * hc], .f32))
        arena.write(stream, from: Self.randF32(maxT * width, seed: 0x65, scale: 0.25))
        let dummyFFN = FNGPUFFN.dense(FNGPUDenseMLP(gateUp: down.view, down: up.view, intermediate: 64))
        for t in [16, 64] {
            let s = try FNGPUScratch(arena: arena, T: t, hidden: hidden, hc: hc, lowrank: lowrank,
                                     ffn: dummyFFN, ple: nil, gdn: nil, attn: nil)
            guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
            try FNGPULayerPasses.hcMix(enc, hal: hal, hc: hcObj, s: s, stream: stream, mixed: mixed, inj: inj, rows: t)
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error, "hcMix failed for T=\(t)")
            let got = arena.read(mixed, as: Float.self, count: t * hidden)
            XCTAssertTrue(got.allSatisfy { $0.isFinite }, "non-finite hcMix output at T=\(t)")
        }
    }

    private static func allocRawTile16(
        arena: QWArena, n: Int, k: Int, bits: Int, group: Int = 64, rotated: Bool = true
    ) throws -> QWWeightView {
        let kg = k / group, tilesN = n / 16, subs = group / 32
        let tBytes = subs * 32 * (bits == 8 ? 16 : 8) + 64
        let totalBytes = tilesN * kg * tBytes
        let buf = try arena.weightsRegion().allocate(QWTensorShape([totalBytes / 2], .f16))
        let ptr = arena.cpuPointer(of: buf).assumingMemoryBound(to: UInt32.self)
        for i in 0..<(totalBytes / 4) { ptr[i] = 0x3C00_1111 }
        let kind: QWWeightView.ContainerKind = bits == 8
            ? .w8a8Swiz(group: group, rotated: rotated)
            : .w4a8Swiz(group: group, rotated: rotated)
        return try XCTUnwrap(QWWeightView(blocks: buf, n: n, k: k, containerKind: kind))
    }

    private static func allocRawQ4G(arena: QWArena, n: Int, k: Int) throws -> QWWeightView {
        let totalBytes = n * (k / 32) * 20
        let buf = try arena.weightsRegion().allocate(QWTensorShape([totalBytes / 2], .f16))
        let ptr = arena.cpuPointer(of: buf).assumingMemoryBound(to: UInt32.self)
        for i in 0..<(totalBytes / 4) { ptr[i] = 0x3C00_1111 }
        return try XCTUnwrap(QWWeightView(blocks: buf, n: n, k: k, containerKind: .incumbentHQ4G32))
    }

    private static func timeColdUS(
        hal: QWHal, flushA: QWTensorValue, flushB: QWTensorValue, flushOut: QWTensorValue,
        rounds: Int = 9, _ encode: (any MTLComputeCommandEncoder) throws -> Void
    ) throws -> (minUS: Double, medUS: Double) {
        for _ in 0..<2 {
            guard let (cb, enc) = hal.begin() else { throw XCTSkip("no cb") }
            do { try encode(enc) } catch { enc.endEncoding(); throw error }
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
        }
        guard let ev = hal.device.makeEvent() else { throw XCTSkip("no event") }
        var evVal: UInt64 = 0
        var samples: [Double] = []
        samples.reserveCapacity(rounds)
        for _ in 0..<rounds {
            evVal += 1
            guard let fcb = hal.queue.makeCommandBuffer(),
                  let fenc = fcb.makeComputeCommandEncoder() else { throw XCTSkip("no cb") }
            do { try QWGemm.encodeAddF32(fenc, hal: hal, a: flushA, b: flushB, out: flushOut, count: flushA.shape.elementCount) }
            catch { fenc.endEncoding(); throw error }
            fenc.endEncoding()
            fcb.encodeSignalEvent(ev, value: evVal)
            fcb.commit()
            guard let cb = hal.queue.makeCommandBuffer() else { fcb.waitUntilCompleted(); throw XCTSkip("no cb") }
            cb.encodeWaitForEvent(ev, value: evVal)
            guard let enc = cb.makeComputeCommandEncoder() else { fcb.waitUntilCompleted(); throw XCTSkip("no enc") }
            do { try encode(enc) } catch { enc.endEncoding(); fcb.waitUntilCompleted(); throw error }
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertNil(fcb.error)
            XCTAssertNil(cb.error)
            samples.append((cb.gpuEndTime - max(cb.gpuStartTime, fcb.gpuEndTime)) * 1e6)
        }
        samples.sort()
        return (samples[0], samples[samples.count / 2])
    }

    private static func printBench(_ name: String, _ t: (minUS: Double, medUS: Double), mult: Int, bytes: Int = 0) {
        let projMS = t.minUS * Double(mult) / 1000.0
        let bw = bytes > 0 ? String(format: " | %5.0f GB/s", Double(bytes) / (t.minUS * 1e3)) : ""
        let pad = name.padding(toLength: 30, withPad: " ", startingAt: 0)
        print("[T1_BENCH] \(pad) " + String(format: "min=%6.1fus med=%6.1fus | x%2d=%5.2fms", t.minUS, t.medUS, mult, projMS) + bw)
    }

    func testTile16SerialDecodeMicrobench() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["QW_PERF_GATE"] == "1",
                          "T=1 serial microbench requires QW_PERF_GATE=1")
        let hidden = 2560, hc = 4, width = hc * hidden, lowrank = 320, eps: Float = 1e-6
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: try Self.makeDescriptor(hidden: hidden, lowrank: lowrank, hc: hc)))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")
        let arena = try QWArena(hal: hal, weights: 384 << 20, activations: 224 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let flushCount = 16 << 20 // 64 MiB per buffer -> >96 MiB L2/SLC thrash
        let flushA = try act.allocate(QWTensorShape([flushCount], .f32))
        let flushB = try act.allocate(QWTensorShape([flushCount], .f32))
        let flushOut = try act.allocate(QWTensorShape([flushCount], .f32))
        for _ in 0..<20 {
            guard let (wcb, wenc) = hal.begin() else { throw XCTSkip("no cb") }
            do { try QWGemm.encodeAddF32(wenc, hal: hal, a: flushA, b: flushB, out: flushOut, count: flushCount) }
            catch { wenc.endEncoding(); throw error }
            hal.end(wcb, wenc); wcb.waitUntilCompleted()
            XCTAssertNil(wcb.error)
        }
        let xW = try act.allocate(QWTensorShape([width], .f32))
        let xOutW = try act.allocate(QWTensorShape([width], .f32))
        let xRotW = try act.allocate(QWTensorShape([width], .f32))
        let srcH = try act.allocate(QWTensorShape([hidden], .f32))
        let injC = try act.allocate(QWTensorShape([hc], .f32))
        let xnW = try act.allocate(QWTensorShape([width], .f32))
        let yLow = try act.allocate(QWTensorShape([lowrank], .f32))
        let yInj = try act.allocate(QWTensorShape([hc], .f32))
        let mixed = try act.allocate(QWTensorShape([hidden], .f32))
        let rotM = try act.allocate(QWTensorShape([hidden], .f32))
        let yBig = try act.allocate(QWTensorShape([14336], .f32))
        let x6k = try act.allocate(QWTensorShape([6144], .f32))
        let xActR = try act.allocate(QWTensorShape([10 * 640], .f32))
        let normW = try arena.weightsRegion().allocate(QWTensorShape([width], .f32))
        let injW = try arena.weightsRegion().allocate(QWTensorShape([hc * width], .bf16))
        let ids = try act.allocate(QWTensorShape([10], .i32))
        let wts = try act.allocate(QWTensorShape([10], .f32))
        let shGate = try act.allocate(QWTensorShape([1], .f32))
        arena.write(ids, from: (0..<10).map { Int32($0) })
        arena.write(wts, from: [Float](repeating: 0.1, count: 10))
        arena.write(shGate, from: [Float(1.0)])

        let hcDown4 = try Self.allocRawTile16(arena: arena, n: lowrank, k: width, bits: 4)
        let hcDownQ = try Self.allocRawQ4G(arena: arena, n: lowrank, k: width)
        let hcUp4 = try Self.allocRawTile16(arena: arena, n: width, k: lowrank, bits: 4)
        let hcUpQ = try Self.allocRawQ4G(arena: arena, n: width, k: lowrank)
        let hcDownBytes = hcDown4.blocks.bytes + hc * width * 2
        let hcDownQBytes = hcDownQ.blocks.bytes + hc * width * 2
        Self.printBench("hc_down_inject_w4a8_g64", try Self.timeColdUS(hal: hal, flushA: flushA, flushB: flushB, flushOut: flushOut) { enc in
            try QWGemm.encodeFnHCDownInjectDecode(enc, hal: hal, downWeight: hcDown4, xRot: xRotW,
                yLow: yLow, injWeight: injW, xXn: xnW, yInj: yInj, hc: hc, scale: Float(hc), rows: 1)
        }, mult: 97, bytes: hcDownBytes)
        Self.printBench("hc_2step_w4a8_g64", try Self.timeColdUS(hal: hal, flushA: flushA, flushB: flushB, flushOut: flushOut) { enc in
            try QWGemm.encodeFnHCInjectNormRot(enc, hal: hal, base: xW, src: srcH, inj: injC,
                xOut: xOutW, weight: normW, xn: xnW, rot: xRotW, rows: 1, width: width, hidden: hidden, eps: eps)
            enc.memoryBarrier(scope: .buffers)
            try QWGemm.encodeFnHCDownInjectDecode(enc, hal: hal, downWeight: hcDown4, xRot: xRotW,
                yLow: yLow, injWeight: injW, xXn: xnW, yInj: yInj, hc: hc, scale: Float(hc), rows: 1)
        }, mult: 97, bytes: hcDownBytes)
        Self.printBench("hc_norm_down_q4g", try Self.timeColdUS(hal: hal, flushA: flushA, flushB: flushB, flushOut: flushOut) { enc in
            let ok = try QWGemm.encodeFnHCNormDownInjectDecode(enc, hal: hal, downWeight: hcDownQ, x: xW, src: srcH, inj: injC,
                xOut: xOutW, normWeight: normW, xn: xnW, yLow: yLow, injWeight: injW, yInj: yInj,
                width: width, hidden: hidden, eps: eps, hc: hc, scale: Float(hc), rows: 1)
            XCTAssertTrue(ok)
        }, mult: 97, bytes: hcDownQBytes)
        Self.printBench("hc_up_mix_w4a8_g64", try Self.timeColdUS(hal: hal, flushA: flushA, flushB: flushB, flushOut: flushOut) { enc in
            try QWGemm.encodeFnHCUpMixRot(enc, hal: hal, upWeight: hcUp4, hcLow: yLow, xn: xnW,
                mixed: mixed, rotMixed: rotM, rows: 1, hidden: hidden, hc: hc)
        }, mult: 97, bytes: hcUp4.blocks.bytes)
        Self.printBench("hc_up_mix_q4g", try Self.timeColdUS(hal: hal, flushA: flushA, flushB: flushB, flushOut: flushOut) { enc in
            try QWGemm.encodeFnHCUpMixRot(enc, hal: hal, upWeight: hcUpQ, hcLow: yLow, xn: xnW,
                mixed: mixed, rotMixed: rotM, rows: 1, hidden: hidden, hc: hc)
        }, mult: 97, bytes: hcUpQ.blocks.bytes)

        let denseSpecs: [(String, Int, Int, Int, Int)] = [
            ("qkvZ_w4a16_g64", 14336, 2560, 4, 36), ("qkvZ_w8a16_g64", 14336, 2560, 8, 20), ("qkvZ_q4g_v4", 14336, 2560, 0, 36),
            ("gdnOut_w4a16_g64", 2560, 6144, 4, 36), ("gdnOut_w8a16_g64", 2560, 6144, 8, 20), ("gdnOut_q4g_v4", 2560, 6144, 0, 36),
            ("sharedGU_w4a16_g64", 1280, 2560, 4, 48), ("sharedGU_q4g_v4", 1280, 2560, 0, 48),
            ("sharedDown_w4a16_g64", 2560, 640, 4, 48), ("sharedDown_q4g_v4", 2560, 640, 0, 48),
        ]
        for (label, n, k, bits, mult) in denseSpecs {
            let xIn = (k == 6144) ? x6k : ((k == 640) ? xActR : mixed)
            if bits == 0 {
                let w = try Self.allocRawQ4G(arena: arena, n: n, k: k)
                Self.printBench(label, try Self.timeColdUS(hal: hal, flushA: flushA, flushB: flushB, flushOut: flushOut) { enc in
                    try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: w, x: xIn, y: yBig, rows: 1)
                }, mult: mult, bytes: w.blocks.bytes)
            } else {
                let w = try Self.allocRawTile16(arena: arena, n: n, k: k, bits: bits)
                Self.printBench(label, try Self.timeColdUS(hal: hal, flushA: flushA, flushB: flushB, flushOut: flushOut) { enc in
                    try QWGemmW4A8.encodeProjection(enc, hal: hal, weight: w, x: xIn, y: yBig, rows: 1)
                }, mult: mult, bytes: w.blocks.bytes)
            }
        }
        let moeGU4 = try Self.allocRawTile16(arena: arena, n: 12 * 1280, k: 2560, bits: 4)
        let moeDN4 = try Self.allocRawTile16(arena: arena, n: 12 * 2560, k: 640, bits: 4)
        let moeGUQ = try Self.allocRawQ4G(arena: arena, n: 12 * 1280, k: 2560)
        let moeDNQ = try Self.allocRawQ4G(arena: arena, n: 12 * 2560, k: 640)
        Self.printBench("moe_gateup_r1_w4a8_g64", try Self.timeColdUS(hal: hal, flushA: flushA, flushB: flushB, flushOut: flushOut) { enc in
            try QWGemm.encodeMoEGateUpF32R1(enc, hal: hal, x: mixed, bank: moeGU4, ids: ids, out: xActR,
                rowsPerExpert: 1280, routes: 10, tokens: 1, fuseSiluFwht: true)
        }, mult: 48, bytes: 10 * (moeGU4.blocks.bytes / 12))
        Self.printBench("moe_gateup_r1_q4g", try Self.timeColdUS(hal: hal, flushA: flushA, flushB: flushB, flushOut: flushOut) { enc in
            try QWGemm.encodeMoEGateUpF32R1(enc, hal: hal, x: mixed, bank: moeGUQ, ids: ids, out: xActR,
                rowsPerExpert: 1280, routes: 10, tokens: 1, fuseSiluFwht: true)
        }, mult: 48, bytes: 10 * (moeGUQ.blocks.bytes / 12))
        Self.printBench("moe_down_combine_w4a8_g64", try Self.timeColdUS(hal: hal, flushA: flushA, flushB: flushB, flushOut: flushOut) { enc in
            try QWGemm.encodeMoEDownSharedCombineF32(enc, hal: hal, x: xActR, bank: moeDN4, rowsPerRoute: 2560,
                routes: 10, weights: wts, shared: mixed, gate: shGate, out: rotM, ids: ids, tokens: 1)
        }, mult: 48, bytes: 10 * (moeDN4.blocks.bytes / 12))
        Self.printBench("moe_down_combine_q4g", try Self.timeColdUS(hal: hal, flushA: flushA, flushB: flushB, flushOut: flushOut) { enc in
            try QWGemm.encodeMoEDownSharedCombineF32(enc, hal: hal, x: xActR, bank: moeDNQ, rowsPerRoute: 2560,
                routes: 10, weights: wts, shared: mixed, gate: shGate, out: rotM, ids: ids, tokens: 1)
        }, mult: 48, bytes: 10 * (moeDNQ.blocks.bytes / 12))
    }
}
