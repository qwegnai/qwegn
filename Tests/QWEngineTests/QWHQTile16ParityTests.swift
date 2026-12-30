// QWHQTile16ParityTests.swift — GPU parity tests for rotated Tile16_HQ{4,8}A8, SwiGLU+FWHT32, MoE, cross-basis, and FNGPUHead.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWQuant
import QWEngine
import XCTest

final class QWHQTile16ParityTests: XCTestCase {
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

    private static func siluMul(_ g: Float, _ u: Float) -> Float { (g / (1.0 + exp(-g))) * u }

    private static func packTile16Q4(
        q: [UInt8], sc: [Float16], bi: [Float16], eCount: Int = 1, n: Int, k: Int, group: Int, into dst: UnsafeMutableRawPointer
    ) {
        let tilesN = n / 16, subs = group / 32, qsBytes = subs * 32 * 8, tBytes = qsBytes + 64, kg = k / group
        let expBytes = tilesN * kg * tBytes
        for e in 0..<eCount {
            let eDst = dst.advanced(by: e * expBytes), qB = e * n * k, sB = e * n * kg
            for tn in 0..<tilesN {
                for g in 0..<kg {
                    let tp = eDst.advanced(by: (tn * kg + g) * tBytes)
                    let qs = tp.assumingMemoryBound(to: SIMD2<UInt32>.self)
                    let sb = tp.advanced(by: qsBytes).assumingMemoryBound(to: UInt16.self)
                    for r in 0..<16 {
                        sb[r * 2 + 0] = sc[sB + (tn * 16 + r) * kg + g].bitPattern
                        sb[r * 2 + 1] = bi[sB + (tn * 16 + r) * kg + g].bitPattern
                    }
                    for sub in 0..<subs {
                        for lane in 0..<32 {
                            let qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), fn = ((qid & 2) | (lane & 1)) * 4
                            let r0 = tn * 16 + fm, r1 = r0 + 8, kBase = g * group + sub * 32 + fn
                            var wx: UInt32 = 0, wy: UInt32 = 0
                            for j in 0..<4 {
                                let lo0 = UInt32(q[qB + r0 * k + kBase + j] & 0xF), hi0 = UInt32(q[qB + r0 * k + kBase + 16 + j] & 0xF)
                                let lo1 = UInt32(q[qB + r1 * k + kBase + j] & 0xF), hi1 = UInt32(q[qB + r1 * k + kBase + 16 + j] & 0xF)
                                wx |= (lo0 | (hi0 << 4)) << (j * 8)
                                wy |= (lo1 | (hi1 << 4)) << (j * 8)
                            }
                            qs[sub * 32 + lane] = SIMD2<UInt32>(wx, wy)
                        }
                    }
                }
            }
        }
    }

    private static func packTile16Q8(
        q: [Int8], sc: [Float16], bi: [Float16], n: Int, k: Int, group: Int, into dst: UnsafeMutableRawPointer
    ) {
        let tilesN = n / 16, subs = group / 32, qsBytes = subs * 32 * 16, tBytes = qsBytes + 64, kg = k / group
        for tn in 0..<tilesN {
            for g in 0..<kg {
                let tp = dst.advanced(by: (tn * kg + g) * tBytes)
                let qs = tp.assumingMemoryBound(to: SIMD4<UInt32>.self)
                let sb = tp.advanced(by: qsBytes).assumingMemoryBound(to: UInt16.self)
                for r in 0..<16 {
                    sb[r * 2 + 0] = sc[(tn * 16 + r) * kg + g].bitPattern
                    sb[r * 2 + 1] = bi[(tn * 16 + r) * kg + g].bitPattern
                }
                for sub in 0..<subs {
                    for lane in 0..<32 {
                        let qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), fn = ((qid & 2) | (lane & 1)) * 4
                        let r0 = tn * 16 + fm, r1 = r0 + 8, kBase = g * group + sub * 32 + fn
                        var wx: UInt32 = 0, wy: UInt32 = 0, wz: UInt32 = 0, ww: UInt32 = 0
                        for j in 0..<4 {
                            let sh = j * 8
                            wx |= UInt32(UInt8(bitPattern: q[r0 * k + kBase + j])) << sh
                            wy |= UInt32(UInt8(bitPattern: q[r1 * k + kBase + j])) << sh
                            wz |= UInt32(UInt8(bitPattern: q[r0 * k + kBase + 16 + j])) << sh
                            ww |= UInt32(UInt8(bitPattern: q[r1 * k + kBase + 16 + j])) << sh
                        }
                        qs[sub * 32 + lane] = SIMD4<UInt32>(wx, wy, wz, ww)
                    }
                }
            }
        }
    }

    private static func makeQ4Fix(
        e: Int = 1, n: Int, k: Int, group: Int, seed: UInt64, constZero: Bool = false
    ) -> (q: [UInt8], sc: [Float16], bi: [Float16]) {
        let kg = k / group
        var s = seed
        func nxt() -> UInt64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s }
        let q = (0..<(e * n * k)).map { _ in UInt8(nxt() & 0xF) }
        var sc = (0..<(e * n * kg)).map { _ in Float16(Float(Int(nxt() % 200) + 10) * 0.0005) }
        var bi = (0..<(e * n * kg)).map { _ in Float16(Float(Int(nxt() % 80) - 40) * 0.005) }
        if constZero { sc[0] = Float16(0.0); bi[0] = Float16(-0.5) }
        return (q, sc, bi)
    }

    private static func refDirectQ4(
        q: [UInt8], sc: [Float16], bi: [Float16], x: [Float16], m: Int, n: Int, k: Int, group: Int, directBias: Bool
    ) -> [Float] {
        let kg = k / group
        var out = [Float](repeating: 0, count: m * n)
        for r in 0..<m {
            for c in 0..<n {
                var acc: Float = 0
                for g in 0..<kg {
                    var dot: Float = 0, xs: Float = 0
                    for j in 0..<group {
                        let xv = Float(x[r * k + g * group + j])
                        dot += Float(q[c * k + g * group + j]) * xv
                        xs += xv
                    }
                    let sv = Float(sc[c * kg + g]), bv = Float(bi[c * kg + g])
                    acc += directBias ? (dot * sv + bv * xs) : ((dot + bv * xs) * sv)
                }
                out[r * n + c] = acc
            }
        }
        return out
    }

    private static func relRMSE(_ got: [Float], _ ref: [Float]) -> Float {
        var num = 0.0, den = 0.0
        for i in 0..<ref.count {
            let d = Double(got[i] - ref[i])
            num += d * d
            den += Double(ref[i]) * Double(ref[i])
        }
        return Float(sqrt(num / max(den, 1e-12)))
    }

    private static func makeHal(basis: QWWeightBasis, simulateM3: Bool = false) throws -> QWHal {
        if simulateM3 { setenv("QW_SIMULATE_GPU_FAMILY", "apple9", 1) }
        defer { if simulateM3 { unsetenv("QW_SIMULATE_GPU_FAMILY") } }
        return try QWHal(geometry: .qwen38_27b, weightBasis: basis)
    }

    private static func makeX(_ m: Int, _ k: Int, seed: UInt64 = 0xAA55_1234) -> [Float16] {
        var s = seed
        func nxt() -> UInt64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s }
        return (0..<(m * k)).map { _ in Float16(Float(Int(nxt() % 2001) - 1000) * 0.002) }
    }

    private static func allocCopyF16(_ arena: QWArena, _ vals: [Float16]) throws -> QWTensorValue {
        let t = try arena.activationsRegion().allocate(QWTensorShape([vals.count], .f16))
        vals.withUnsafeBytes { raw in arena.cpuPointer(of: t).copyMemory(from: raw.baseAddress!, byteCount: raw.count) }
        return t
    }

    private static func readF16(_ arena: QWArena, _ t: QWTensorValue) -> [Float] {
        let p = arena.cpuPointer(of: t).assumingMemoryBound(to: Float16.self)
        return (0..<t.shape.elementCount).map { Float(p[$0]) }
    }

    func testDenseHQ4A8AndHQ8A8ParityNAXAndM3() throws {
        let halNax = try Self.makeHal(basis: .rotated)
        let halM3 = try Self.makeHal(basis: .rotated, simulateM3: true)
        for (hal, tag) in [(halNax, "nax"), (halM3, "m3")] {
            let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 4 << 20, kv: 256, gdnStates: 256)
            for grp in [64, 128, 256] {
                let m = 33, n = 64, k = 256
                let fx = Self.makeQ4Fix(n: n, k: k, group: grp, seed: UInt64(grp) &+ 101, constZero: true)
                let wBytes = (n / 16) * (k / grp) * ((grp / 32) * 32 * 8 + 64)
                let wT = try arena.weightsRegion().allocate(QWTensorShape([wBytes / 2], .f16))
                Self.packTile16Q4(q: fx.q, sc: fx.sc, bi: fx.bi, n: n, k: k, group: grp, into: arena.cpuPointer(of: wT))
                let w = try XCTUnwrap(QWWeightView(blocks: wT, n: n, k: k, containerKind: .w4a8Swiz(group: grp, rotated: true)))
                let x = Self.makeX(m, k)
                let xT = try Self.allocCopyF16(arena, x)
                let yT = try arena.activationsRegion().allocate(QWTensorShape([m * n], .f32))
                for rows in [1, 4, 16, m] {
                    let (cb, enc) = try XCTUnwrap(hal.begin())
                    try QWGemmW4A8.encodeProjection(enc, hal: hal, weight: w, x: xT, y: yT, rows: rows)
                    hal.end(cb, enc); cb.waitUntilCompleted()
                    XCTAssertNil(cb.error)
                    let ref = Self.refDirectQ4(q: fx.q, sc: fx.sc, bi: fx.bi, x: x, m: rows, n: n, k: k, group: grp, directBias: true)
                    let got = Array(arena.read(yT, as: Float.self, count: rows * n))
                    let tol: Float = (rows == 1 || (tag == "m3" && rows <= 4)) ? 2e-3 : 0.04
                    XCTAssertLessThan(Self.relRMSE(got, ref), tol, "HQ4A8_G\(grp) \(tag) m=\(rows)")
                }
            }
        }
    }

    func testDenseHQ8A8Parity() throws {
        let hal = try Self.makeHal(basis: .rotated)
        let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 4 << 20, kv: 256, gdnStates: 256)
        for grp in [64, 128] {
            let m = 17, n = 64, k = 256, kg = k / grp
            var s: UInt64 = 0x88AA ^ UInt64(grp)
            func nxt() -> UInt64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s }
            let q = (0..<(n * k)).map { _ in Int8(Int(nxt() % 255) - 127) }
            let sc = (0..<(n * kg)).map { _ in Float16(Float(Int(nxt() % 200) + 10) * 0.0001) }
            let bi = (0..<(n * kg)).map { _ in Float16(Float(Int(nxt() % 40) - 20) * 0.002) }
            let wBytes = (n / 16) * kg * ((grp / 32) * 32 * 16 + 64)
            let wT = try arena.weightsRegion().allocate(QWTensorShape([wBytes / 2], .f16))
            Self.packTile16Q8(q: q, sc: sc, bi: bi, n: n, k: k, group: grp, into: arena.cpuPointer(of: wT))
            let w = try XCTUnwrap(QWWeightView(blocks: wT, n: n, k: k, containerKind: .w8a8Swiz(group: grp, rotated: true)))
            let x = Self.makeX(m, k)
            let xT = try Self.allocCopyF16(arena, x)
            let yT = try arena.activationsRegion().allocate(QWTensorShape([m * n], .f32))
            let (cb, enc) = try XCTUnwrap(hal.begin())
            try QWGemmW4A8.encodeProjection(enc, hal: hal, weight: w, x: xT, y: yT, rows: m)
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            var ref = [Float](repeating: 0, count: m * n)
            for r in 0..<m {
                for c in 0..<n {
                    var acc: Float = 0
                    for g in 0..<kg {
                        var dot: Float = 0, xs: Float = 0
                        for j in 0..<grp { let xv = Float(x[r * k + g * grp + j]); dot += Float(q[c * k + g * grp + j]) * xv; xs += xv }
                        acc += dot * Float(sc[c * kg + g]) + Float(bi[c * kg + g]) * xs
                    }
                    ref[r * n + c] = acc
                }
            }
            XCTAssertLessThan(Self.relRMSE(arena.read(yT, as: Float.self, count: m * n), ref), 0.04, "HQ8A8_G\(grp)")
        }
    }

    func testSwiGLUFWHT32DenseNAXA16AndM3SG() throws {
        let halNax = try Self.makeHal(basis: .rotated)
        let halM3 = try Self.makeHal(basis: .rotated, simulateM3: true)
        let grp = 64, k = 256
        for inter in [64, 96] {
            let fx = Self.makeQ4Fix(n: 2 * inter, k: k, group: grp, seed: UInt64(inter) &+ 77)
            let wBytes = ((2 * inter) / 16) * (k / grp) * ((grp / 32) * 32 * 8 + 64)
            let x = Self.makeX(64, k)
            let rawGU = Self.refDirectQ4(q: fx.q, sc: fx.sc, bi: fx.bi, x: x, m: 64, n: 2 * inter, k: k, group: grp, directBias: true)
            for (hal, rowList) in [(halNax, [1, 16, 32, 64]), (halM3, [1, 4, 5, 19])] {
                let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 4 << 20, kv: 256, gdnStates: 256)
                let wT = try arena.weightsRegion().allocate(QWTensorShape([wBytes / 2], .f16))
                Self.packTile16Q4(q: fx.q, sc: fx.sc, bi: fx.bi, n: 2 * inter, k: k, group: grp, into: arena.cpuPointer(of: wT))
                let w = try XCTUnwrap(QWWeightView(blocks: wT, n: 2 * inter, k: k, containerKind: .w4a8Swiz(group: grp, rotated: true)))
                let xT = try Self.allocCopyF16(arena, x)
                let outT = try arena.activationsRegion().allocate(QWTensorShape([64 * inter], .f16))
                for m in rowList {
                    let (cb, enc) = try XCTUnwrap(hal.begin())
                    try QWGemmW4A8.encodeSwiGLU(enc, hal: hal, weight: w, x: xT, out16: outT, rows: m, intermediate: inter)
                    hal.end(cb, enc); cb.waitUntilCompleted()
                    XCTAssertNil(cb.error)
                    var ref = [Float]()
                    ref.reserveCapacity(m * inter)
                    for r in 0..<m {
                        let base = r * 2 * inter
                        let act = (0..<inter).map { Self.siluMul(rawGU[base + $0], rawGU[base + inter + $0]) }
                        ref.append(contentsOf: Self.fwht32(act))
                    }
                    let got = Array(Self.readF16(arena, outT).prefix(m * inter))
                    let tol: Float = (m == 1) ? 5e-3 : 0.06
                    XCTAssertLessThan(Self.relRMSE(got, ref), tol, "SwiGLU+FWHT I=\(inter) m=\(m)")
                }
            }
        }
    }

    func testSwiGLURotatedRefusesOdd32Intermediate() throws {
        let hal = try Self.makeHal(basis: .rotated)
        let arena = try QWArena(hal: hal, weights: 4 << 20, activations: 2 << 20, kv: 256, gdnStates: 256)
        let inter = 48, k = 128, grp = 64
        let wBytes = ((2 * inter) / 16) * (k / grp) * ((grp / 32) * 32 * 8 + 64)
        let wT = try arena.weightsRegion().allocate(QWTensorShape([wBytes / 2], .f16))
        let xT = try arena.activationsRegion().allocate(QWTensorShape([k], .f16))
        let outT = try arena.activationsRegion().allocate(QWTensorShape([inter], .f16))
        let wRot = try XCTUnwrap(QWWeightView(blocks: wT, n: 2 * inter, k: k, containerKind: .w4a8Swiz(group: grp, rotated: true)))
        let wStd = try XCTUnwrap(QWWeightView(blocks: wT, n: 2 * inter, k: k, containerKind: .w4a8Swiz(group: grp, rotated: false)))
        let (cb, enc) = try XCTUnwrap(hal.begin())
        XCTAssertThrowsError(try QWGemmW4A8.encodeSwiGLU(enc, hal: hal, weight: wRot, x: xT, out16: outT, rows: 1, intermediate: inter))
        XCTAssertNoThrow(try QWGemmW4A8.encodeSwiGLU(enc, hal: hal, weight: wStd, x: xT, out16: outT, rows: 1, intermediate: inter, rotateOut: false))
        hal.end(cb, enc); cb.waitUntilCompleted()
    }

    func testCrossBasisTile16DirectBiasAndSwiGLU() throws {
        let k = 256, inter = 64, grp = 64, m = 16
        let fx = Self.makeQ4Fix(n: 2 * inter, k: k, group: grp, seed: 0xDEAD_C0DE, constZero: true)
        let wBytes = ((2 * inter) / 16) * (k / grp) * ((grp / 32) * 32 * 8 + 64)
        let x = Self.makeX(m, k)
        for (halBasis, wRot) in [(QWWeightBasis.standard, true), (QWWeightBasis.rotated, false)] {
            let hal = try Self.makeHal(basis: halBasis)
            let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 4 << 20, kv: 256, gdnStates: 256)
            let wT = try arena.weightsRegion().allocate(QWTensorShape([wBytes / 2], .f16))
            Self.packTile16Q4(q: fx.q, sc: fx.sc, bi: fx.bi, n: 2 * inter, k: k, group: grp, into: arena.cpuPointer(of: wT))
            let w = try XCTUnwrap(QWWeightView(blocks: wT, n: 2 * inter, k: k, containerKind: .w4a8Swiz(group: grp, rotated: wRot)))
            let xT = try Self.allocCopyF16(arena, x)
            let outT = try arena.activationsRegion().allocate(QWTensorShape([m * inter], .f16))
            let (cb, enc) = try XCTUnwrap(hal.begin())
            try QWGemmW4A8.encodeSwiGLU(enc, hal: hal, weight: w, x: xT, out16: outT, rows: m, intermediate: inter)
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let rawGU = Self.refDirectQ4(q: fx.q, sc: fx.sc, bi: fx.bi, x: x, m: m, n: 2 * inter, k: k, group: grp, directBias: wRot)
            var ref = [Float]()
            for r in 0..<m {
                let b = r * 2 * inter
                let act = (0..<inter).map { Self.siluMul(rawGU[b + $0], rawGU[b + inter + $0]) }
                ref.append(contentsOf: wRot ? Self.fwht32(act) : act)
            }
            XCTAssertLessThan(Self.relRMSE(Self.readF16(arena, outT), ref), 0.06, "cross basis hal=\(halBasis) wRot=\(wRot)")
        }
    }

    func testMoECompactAndGroupedNAXSwiGLUFWHT32() throws {
        let hal = try Self.makeHal(basis: .rotated)
        let arena = try QWArena(hal: hal, weights: 16 << 20, activations: 16 << 20, kv: 256, gdnStates: 256)
        let E = 4, R = 2, H = 128, I = 64, grp = 64
        let guF = Self.makeQ4Fix(e: E, n: 2 * I, k: H, group: grp, seed: 31)
        let dnF = Self.makeQ4Fix(e: E, n: H, k: I, group: grp, seed: 47)
        let tileBytes = (grp / 32) * 32 * 8 + 64
        let guBytes = E * ((2 * I) / 16) * (H / grp) * tileBytes
        let dnBytes = E * (H / 16) * (I / grp) * tileBytes
        let guT = try arena.weightsRegion().allocate(QWTensorShape([guBytes / 2], .f16))
        let dnT = try arena.weightsRegion().allocate(QWTensorShape([dnBytes / 2], .f16))
        Self.packTile16Q4(q: guF.q, sc: guF.sc, bi: guF.bi, eCount: E, n: 2 * I, k: H, group: grp, into: arena.cpuPointer(of: guT))
        Self.packTile16Q4(q: dnF.q, sc: dnF.sc, bi: dnF.bi, eCount: E, n: H, k: I, group: grp, into: arena.cpuPointer(of: dnT))
        let guW = try XCTUnwrap(QWWeightView(blocks: guT, n: E * 2 * I, k: H, containerKind: .w4a8Swiz(group: grp, rotated: true)))
        let dnW = try XCTUnwrap(QWWeightView(blocks: dnT, n: E * H, k: I, containerKind: .w4a8Swiz(group: grp, rotated: true)))
        let act = arena.activationsRegion()
        let tokens = 19, pairs = tokens * R
        let xF = (0..<(tokens * H)).map { Float(sin(Double($0) * 0.17) * 0.4) }
        let x32 = try act.allocate(QWTensorShape([tokens * H], .f32)); arena.write(x32, from: xF)
        let xe16 = try act.allocate(QWTensorShape([tokens * H], .f16)); arena.write(xe16, from: xF.map { Float16($0) })
        let ids = try act.allocate(QWTensorShape([pairs], .i32)); arena.write(ids, from: (0..<pairs).map { Int32($0 % E) })
        let expOff = try act.allocate(QWTensorShape([E + 1], .i32))
        let actExp = try act.allocate(QWTensorShape([E], .i32))
        let actIndV = try act.allocate(QWTensorShape([QWGemmFP.MoEActiveBucketPlan.indirectBufferBytes / 4], .i32))
        let sPair = try act.allocate(QWTensorShape([pairs], .i32))
        let sTok = try act.allocate(QWTensorShape([pairs], .i32))
        let invPerm = try act.allocate(QWTensorShape([pairs], .i32))
        let tileE = try act.allocate(QWTensorShape([64], .i32))
        let tileR = try act.allocate(QWTensorShape([64], .i32))
        let tileCnt = try act.allocate(QWTensorShape([64], .i32))
        let actBuf32 = try act.allocate(QWTensorShape([pairs * I], .f32))
        let dnAcc32 = try act.allocate(QWTensorShape([pairs * H], .f32))
        let out16 = try act.allocate(QWTensorShape([pairs * H], .f16))
        let (cb1, e1) = try XCTUnwrap(hal.begin())
        try QWGemm.encodeMoEQWPCompactGateUpDown(
            e1, hal: hal, x: x32.slice(byteOffset: 0, count: 4 * H, dtype: .f32),
            gateUp: guW, down: dnW, ids: ids.slice(byteOffset: 0, count: 4 * R, dtype: .i32),
            expertOff: expOff, activeExperts: actExp, activeIndirect: actIndV,
            sortedPairIdx: sPair, sortedTok: sTok, actBuf: actBuf32, dnAccBuf: dnAcc32,
            hidden: H, experts: E, routes: R, intermediate: I, tokens: 4, applyFwht: true)
        hal.end(cb1, e1); cb1.waitUntilCompleted()
        XCTAssertNil(cb1.error)
        guard hal.caps.isMetal4TensorCapable else {
            XCTAssertFalse(QWGemm.supportsMoEGateUpNaxSwiglu(guW, useNAX: false))
            return
        }
        let tp = QWGemm.MoETilePlan(experts: E, pairs: pairs, gateUpRows: 2 * I, downRows: H)
        var (cb2, e2) = try XCTUnwrap(hal.begin())
        try QWGemm.encodeMoEGroupPairsF32(e2, hal: hal, ids: ids, expertOff: expOff,
            sortedPairIdx: sPair, sortedTok: sTok, experts: E, totalPairs: pairs, routes: R,
            invPerm: invPerm, tileE: tileE, tileR: tileR, tileCount: tileCnt, tilePlan: tp)
        try hal.rotateEncoder(cb2, &e2)
        try QWGemm.encodeMoEGateUpNaxSwiglu(e2, hal: hal, xe: xe16, bank: guW, expertOff: expOff,
            tileE: tileE, tileR: tileR, tileCount: tileCnt, out16: out16,
            intermediate: I, tilePlan: tp, sortedTok: sTok)
        hal.end(cb2, e2); cb2.waitUntilCompleted()
        XCTAssertNil(cb2.error)
        let gotOut = Self.readF16(arena, out16).prefix(pairs * I)
        XCTAssertTrue(gotOut.allSatisfy(\.isFinite) && gotOut.contains { abs($0) > 1e-4 })
    }

    func testFNGPUHeadUsesRotMForRotatedHQ4A8() throws {
        let hal = try Self.makeHal(basis: .rotated)
        let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 8 << 20, kv: 256, gdnStates: 256)
        let H = 128, V = 64, hc = 2, lr = 64, grp = 64
        let headF = Self.makeQ4Fix(n: V, k: H, group: grp, seed: 91, constZero: true)
        let headT = try arena.weightsRegion().allocate(QWTensorShape([(V / 16) * (H / grp) * ((grp / 32) * 32 * 8 + 64) / 2], .f16))
        Self.packTile16Q4(q: headF.q, sc: headF.sc, bi: headF.bi, n: V, k: H, group: grp, into: arena.cpuPointer(of: headT))
        let headW = try XCTUnwrap(QWWeightView(blocks: headT, n: V, k: H, containerKind: .w4a8Swiz(group: grp, rotated: true)))
        let downB = try arena.weightsRegion().allocate(QWTensorShape([lr * hc * H], .bf16))
        let upB = try arena.weightsRegion().allocate(QWTensorShape([hc * H * lr], .bf16))
        arena.cpuPointer(of: downB).initializeMemory(as: UInt8.self, repeating: 0, count: lr * hc * H * 2)
        arena.cpuPointer(of: upB).initializeMemory(as: UInt8.self, repeating: 0, count: hc * H * lr * 2)
        let downW = try XCTUnwrap(QWWeightView(blocks: downB, n: lr, k: hc * H, containerKind: .bf16))
        let upW = try XCTUnwrap(QWWeightView(blocks: upB, n: hc * H, k: lr, containerKind: .bf16))
        let normW = try arena.weightsRegion().allocate(QWTensorShape([hc * H], .f32))
        arena.write(normW, from: [Float](repeating: 1.0, count: hc * H))
        let stream = try arena.activationsRegion().allocate(QWTensorShape([hc * H], .f32))
        arena.write(stream, from: (0..<(hc * H)).map { Float(sin(Double($0) * 0.31)) })
        let head = try FNGPUHead(arena: arena, hal: hal, head: headW, mixerDown: downW, mixerUp: upW,
                                 normWeight: normW, eps: 1e-6, hidden: H, hc: hc, lowrank: lr, maxRows: 1)
        let (cb, enc) = try XCTUnwrap(hal.begin())
        try head.encode(enc, hal: hal, stream: stream, rows: 1, writeLogits: true)
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let rotM = arena.read(head.mixedHidden.slice(byteOffset: 0, count: H, dtype: .f32), as: Float.self, count: H)
        let rotated = Self.fwht32(rotM)
        let refRot = Self.refDirectQ4(q: headF.q, sc: headF.sc, bi: headF.bi, x: rotated.map { Float16($0) }, m: 1, n: V, k: H, group: grp, directBias: true)
        let refMix = Self.refDirectQ4(q: headF.q, sc: headF.sc, bi: headF.bi, x: rotM.map { Float16($0) }, m: 1, n: V, k: H, group: grp, directBias: true)
        let got = head.readLogits(row: 0)
        XCTAssertLessThan(Self.relRMSE(got, refRot), 0.02)
        XCTAssertGreaterThan(Self.relRMSE(got, refMix), 0.1)
    }
}
