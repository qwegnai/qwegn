// QWVerifyBatchInvarianceMatrixTests.swift — Cross-model 0-ULP M=2..8 batch invariance tests.
import Foundation
import Metal
import QWAlloc
@testable import QWAttn
import QWCore
import QWEngine
import QWGEMM
import QWGDN
import QWHAL
import QWHead
import QWMTP
import QWQuant
import XCTest

final class QWVerifyBatchInvarianceMatrixTests: XCTestCase {
    private struct RNG {
        var s: UInt64
        mutating func nextU32() -> UInt32 {
            s = s &* 6364136223846793005 &+ 1442695040888963407
            return UInt32(truncatingIfNeeded: s >> 32)
        }
        mutating func nextFloat(_ mag: Float = 1.0) -> Float {
            (Float(nextU32() & 0xFFFF) / 32768.0 - 1.0) * mag
        }
    }

    private static func skipUnlessMetal() throws {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true"
                || MTLCreateSystemDefaultDevice() == nil,
            "Batch invariance GPU parity matrix requires bare-metal Apple Silicon GPU"
        )
    }

    private static func makeTensor(_ dev: any MTLDevice, count: Int, dtype: QWDType) throws -> QWTensorValue {
        let bytes = max(256, Int((Double(count) * dtype.bytesPerParam).rounded(.up)))
        let buf = try XCTUnwrap(dev.makeBuffer(length: bytes, options: .storageModeShared))
        memset(buf.contents(), 0, bytes)
        return QWTensorValue(region: QWMRegion(buffer: buf, base: 0, length: bytes),
                             offset: 0, shape: QWTensorShape([count], dtype))
    }

    private static func runGPU(_ hal: QWHal, _ encode: (any MTLComputeCommandEncoder) throws -> Void) throws {
        let (cb, enc) = try XCTUnwrap(hal.begin())
        var ended = false
        defer { if !ended { enc.endEncoding() } }
        try encode(enc)
        enc.endEncoding()
        ended = true
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed, "Metal CB failed: \(String(describing: cb.error))")
    }

    private static func readU32(_ tv: QWTensorValue, count: Int) -> [UInt32] {
        var out = [UInt32](repeating: 0, count: count)
        withExtendedLifetime(tv.region.buffer) {
            let p = tv.region.pointer.advanced(by: tv.offset).assumingMemoryBound(to: UInt32.self)
            for i in 0..<count { out[i] = p[i] }
        }
        return out
    }

    private static func readU16(_ tv: QWTensorValue, count: Int) -> [UInt16] {
        var out = [UInt16](repeating: 0, count: count)
        withExtendedLifetime(tv.region.buffer) {
            let p = tv.region.pointer.advanced(by: tv.offset).assumingMemoryBound(to: UInt16.self)
            for i in 0..<count { out[i] = p[i] }
        }
        return out
    }

    private static func makeF16Input(_ dev: any MTLDevice, seed: UInt64, rows: Int, k: Int) throws -> QWTensorValue {
        var rng = RNG(s: seed)
        let tv = try makeTensor(dev, count: rows * k, dtype: .f16)
        withExtendedLifetime(tv.region.buffer) {
            let p = tv.region.pointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<(rows * k) { p[i] = Float16(rng.nextFloat(1.25)) }
        }
        return tv
    }

    private static func makeW4A8Weight(_ dev: any MTLDevice, seed: UInt64, n: Int, k: Int, group: Int = 64) throws -> QWWeightView {
        var rng = RNG(s: seed)
        let tilesN = n / 16
        let kg = k / group
        let subs = group / 32
        let qsBytes = subs * 32 * 8
        let tileBytes = qsBytes + 64
        let tv = try makeTensor(dev, count: (tilesN * kg * tileBytes + 1) / 2, dtype: .f16)
        withExtendedLifetime(tv.region.buffer) {
            let base = tv.region.pointer
            for t in 0..<(tilesN * kg) {
                let tp = base.advanced(by: t * tileBytes)
                let qs = tp.assumingMemoryBound(to: UInt32.self)
                for i in 0..<(qsBytes / 4) { qs[i] = rng.nextU32() }
                let sb = tp.advanced(by: qsBytes).assumingMemoryBound(to: UInt16.self)
                for r in 0..<16 {
                    sb[r * 2 + 0] = Float16(0.004 + abs(rng.nextFloat(0.02))).bitPattern
                    sb[r * 2 + 1] = Float16(rng.nextFloat(0.15)).bitPattern
                }
            }
        }
        return try XCTUnwrap(QWWeightView(blocks: tv, n: n, k: k, containerKind: .w4a8Swiz(group: group, rotated: false)))
    }

    private static func makeSWAR3Weight(_ dev: any MTLDevice, seed: UInt64, n: Int, k: Int) throws -> QWWeightView {
        var rng = RNG(s: seed)
        let nStrips = n / 16
        let stripBytes = QWSWARBlock.stripBytes(bits: 3, k: k)
        let tv = try makeTensor(dev, count: (nStrips * stripBytes + 1) / 2, dtype: .f16)
        withExtendedLifetime(tv.region.buffer) {
            let base = tv.region.pointer
            for bt in 0..<nStrips {
                let sp = base.advanced(by: bt * stripBytes)
                for r in 0..<16 {
                    let sc: Float = 0.003 + abs(rng.nextFloat(0.015))
                    sp.storeBytes(of: sc.bitPattern.littleEndian, toByteOffset: r * 4, as: UInt32.self)
                }
                let words = sp.advanced(by: QWSWARBlock.stripHeaderBytes).assumingMemoryBound(to: UInt32.self)
                let count = (stripBytes - QWSWARBlock.stripHeaderBytes) / 4
                for i in 0..<count { words[i] = rng.nextU32() }
            }
        }
        return try XCTUnwrap(QWWeightView(blocks: tv, n: n, k: k, containerKind: .swar(bits: 3, group: 64)))
    }

    private static func makeHQ4G32Weight(
        _ dev: any MTLDevice, seed: UInt64, n: Int, k: Int, incumbent: Bool
    ) throws -> QWWeightView {
        var rng = RNG(s: seed)
        let g32 = k / 32
        let tv = try makeTensor(dev, count: n * g32 * 10, dtype: .f16)
        withExtendedLifetime(tv.region.buffer) {
            let u16 = tv.region.pointer.assumingMemoryBound(to: UInt16.self)
            for b in 0..<(n * g32) {
                let base = b * 10
                let sc = Float16(0.005 + abs(rng.nextFloat(0.03)))
                let mn = rng.nextFloat(0.08)
                u16[base + 0] = sc.bitPattern
                u16[base + 1] = Float16(mn - 1024.0 * Float(sc)).bitPattern
                for w in 2..<10 { u16[base + w] = UInt16(truncatingIfNeeded: rng.nextU32()) }
            }
        }
        return try XCTUnwrap(QWWeightView(
            blocks: tv, n: n, k: k, bits: 4, groupSize: 32,
            isRotated: true, isIncumbentContainer: incumbent
        ))
    }

    func testW4A8AndSWAR3BatchInvarianceAcrossM2To8() throws {
        try Self.skipUnlessMetal()
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        let useNAX = hal.caps.isMetal4TensorCapable
        var specs = QWGemmW4A8.requiredSpecs(group: 64, useNAX: useNAX, swigluRotated: false)
        specs.append(contentsOf: QWGemmSWAR.requiredSpecs(bits: 3, useNAX: useNAX, swigluRotated: false))
        try hal.prewarm(specs: specs)
        _ = try hal.prepareW4A8Scratch(maxRows: 32, maxK: 2048)

        let shapes: [(label: String, n: Int, k: Int)] = [
            ("smallA16", 512, 512),
            ("largeNAX", 2048, 1024),
        ]
        for shape in shapes {
            let w4 = try Self.makeW4A8Weight(hal.device, seed: UInt64(100 + shape.n), n: shape.n, k: shape.k)
            let sw = try Self.makeSWAR3Weight(hal.device, seed: UInt64(200 + shape.n), n: shape.n, k: shape.k)
            let xMax = try Self.makeF16Input(hal.device, seed: UInt64(300 + shape.n), rows: 8, k: shape.k)
            let yW4 = try Self.makeTensor(hal.device, count: 8 * shape.n, dtype: .f32)
            let ySW = try Self.makeTensor(hal.device, count: 8 * shape.n, dtype: .f32)
            let sW4 = try Self.makeTensor(hal.device, count: 8 * (shape.n / 2), dtype: .f16)
            let sSW = try Self.makeTensor(hal.device, count: 8 * (shape.n / 2), dtype: .f16)
            var refW4Proj = [UInt32](), refSWProj = [UInt32]()
            var refW4Act = [UInt16](), refSWAct = [UInt16]()

            let regimes: [[Int]] = useNAX ? [Array(2...8)] : [Array(2...4), Array(5...8)]
            for regime in regimes {
                let refM = regime.last!
                let xRef = xMax.slice(byteOffset: 0, count: refM * shape.k, dtype: .f16)
                let expectedA16 = QWGemmW4A8.usesDirectA16(rows: refM, n: shape.n, k: shape.k, useNAX: useNAX)
                try Self.runGPU(hal) { enc in
                    try QWGemmW4A8.encodeProjection(enc, hal: hal, weight: w4, x: xRef, y: yW4, rows: refM)
                    try QWGemmSWAR.encodeProjection(enc, hal: hal, weight: sw, x: xRef, y: ySW, rows: refM)
                    try QWGemmW4A8.encodeSwiGLU(enc, hal: hal, weight: w4, x: xRef, out16: sW4, rows: refM, intermediate: shape.n / 2)
                    try QWGemmSWAR.encodeSwiGLU(enc, hal: hal, weight: sw, x: xRef, out16: sSW, rows: refM, intermediate: shape.n / 2)
                }
                refW4Proj = Self.readU32(yW4, count: refM * shape.n)
                refSWProj = Self.readU32(ySW, count: refM * shape.n)
                refW4Act = Self.readU16(sW4, count: refM * (shape.n / 2))
                refSWAct = Self.readU16(sSW, count: refM * (shape.n / 2))

                for m in regime.dropLast() {
                    XCTAssertEqual(QWGemmW4A8.usesDirectA16(rows: m, n: shape.n, k: shape.k, useNAX: useNAX), expectedA16)
                    XCTAssertEqual(QWGemmSWAR.usesDirectA16(rows: m, n: shape.n, k: shape.k, useNAX: useNAX), expectedA16)
                    let xm = xMax.slice(byteOffset: 0, count: m * shape.k, dtype: .f16)
                    let y1 = try Self.makeTensor(hal.device, count: m * shape.n, dtype: .f32)
                    let y2 = try Self.makeTensor(hal.device, count: m * shape.n, dtype: .f32)
                    let a1 = try Self.makeTensor(hal.device, count: m * (shape.n / 2), dtype: .f16)
                    let a2 = try Self.makeTensor(hal.device, count: m * (shape.n / 2), dtype: .f16)
                    try Self.runGPU(hal) { enc in
                        try QWGemmW4A8.encodeProjection(enc, hal: hal, weight: w4, x: xm, y: y1, rows: m)
                        try QWGemmSWAR.encodeProjection(enc, hal: hal, weight: sw, x: xm, y: y2, rows: m)
                        try QWGemmW4A8.encodeSwiGLU(enc, hal: hal, weight: w4, x: xm, out16: a1, rows: m, intermediate: shape.n / 2)
                        try QWGemmSWAR.encodeSwiGLU(enc, hal: hal, weight: sw, x: xm, out16: a2, rows: m, intermediate: shape.n / 2)
                    }
                    XCTAssertEqual(Self.readU32(y1, count: m * shape.n), Array(refW4Proj.prefix(m * shape.n)),
                                   "W4A8 proj \(shape.label) M=\(m) != M=\(refM)")
                    XCTAssertEqual(Self.readU32(y2, count: m * shape.n), Array(refSWProj.prefix(m * shape.n)),
                                   "SWAR3 proj \(shape.label) M=\(m) != M=\(refM)")
                    XCTAssertEqual(Self.readU16(a1, count: m * (shape.n / 2)), Array(refW4Act.prefix(m * (shape.n / 2))),
                                   "W4A8 SwiGLU \(shape.label) M=\(m) != M=\(refM)")
                    XCTAssertEqual(Self.readU16(a2, count: m * (shape.n / 2)), Array(refSWAct.prefix(m * (shape.n / 2))),
                                   "SWAR3 SwiGLU \(shape.label) M=\(m) != M=\(refM)")
                }
            }
        }
    }

    func testHeadQ4GBF16AndHQ4ArgmaxBatchInvarianceAcrossM2To8() throws {
        try Self.skipUnlessMetal()
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .rotated)
        let k = hal.geometry.hidden
        let n = 128
        let hq4 = try Self.makeHQ4G32Weight(hal.device, seed: 401, n: n, k: k, incumbent: true)
        let aq4 = try Self.makeHQ4G32Weight(hal.device, seed: 402, n: n, k: k, incumbent: false)
        let x16Max = try Self.makeF16Input(hal.device, seed: 403, rows: 8, k: k)
        let x32Max = try Self.makeTensor(hal.device, count: 8 * k, dtype: .f32)
        withExtendedLifetime(x16Max.region.buffer) {
            withExtendedLifetime(x32Max.region.buffer) {
                let src = x16Max.region.pointer.assumingMemoryBound(to: Float16.self)
                let dst = x32Max.region.pointer.assumingMemoryBound(to: Float.self)
                for i in 0..<(8 * k) { dst[i] = Float(src[i]) }
            }
        }
        let wBF16 = try Self.makeTensor(hal.device, count: n * k, dtype: .bf16)
        var rng = RNG(s: 404)
        withExtendedLifetime(wBF16.region.buffer) {
            let p = wBF16.region.pointer.assumingMemoryBound(to: UInt16.self)
            for i in 0..<(n * k) { p[i] = QWBF16.fromFloatRNE(rng.nextFloat(0.25)) }
        }
        let gsMax = try Self.makeTensor(hal.device, count: 8 * (k / 128), dtype: .f32)
        let slots = QWGemm.blockArgmaxSlots(n)
        let hiHQ = try Self.makeTensor(hal.device, count: 8 * slots, dtype: .i32)
        let loHQ = try Self.makeTensor(hal.device, count: 8 * slots, dtype: .i32)
        let hiAQ = try Self.makeTensor(hal.device, count: 8 * slots, dtype: .i32)
        let loAQ = try Self.makeTensor(hal.device, count: 8 * slots, dtype: .i32)
        let yHQ = try Self.makeTensor(hal.device, count: 8 * n, dtype: .f32)
        let yAQ = try Self.makeTensor(hal.device, count: 8 * n, dtype: .f32)
        let yNax = try Self.makeTensor(hal.device, count: 8 * n, dtype: .f32)
        let yBF = try Self.makeTensor(hal.device, count: 8 * n, dtype: .f32)
        let yV4H = try Self.makeTensor(hal.device, count: 8 * n, dtype: .f32)
        let yV4A = try Self.makeTensor(hal.device, count: 8 * n, dtype: .f32)
        let checkNaxHead = hal.caps.isMetal4TensorCapable

        try Self.runGPU(hal) { enc in
            try QWHead.encodeBatched(enc, hal: hal, view: hq4, x: x16Max, gs: gsMax, y: yHQ, m: 8)
            try QWHead.encodeBatched(enc, hal: hal, view: aq4, x: x16Max, gs: gsMax, y: yAQ, m: 8)
            if checkNaxHead {
                try QWHead.encodeBatched(enc, hal: hal, view: hq4, x: x16Max, gs: gsMax, y: yNax, m: 8, preferNAX: true)
            }
            try QWHead.encodeBF16(enc, hal: hal, w: wBF16, x: x16Max, y: yBF, geometry: hal.geometry, M: 8, N: n)
            try QWGemm.encodeHQ4F32V4Argmax(enc, hal: hal, weight: hq4, x: x32Max, y: yV4H, keysHi: hiHQ, keysLo: loHQ, rows: 8)
            try QWGemm.encodeHQ4F32V4Argmax(enc, hal: hal, weight: aq4, x: x32Max, y: yV4A, keysHi: hiAQ, keysLo: loAQ, rows: 8)
        }
        let refHQ = Self.readU32(yHQ, count: 8 * n), refAQ = Self.readU32(yAQ, count: 8 * n)
        let refNax = checkNaxHead ? Self.readU32(yNax, count: 8 * n) : []
        let refBF = Self.readU32(yBF, count: 8 * n)
        let refV4H = Self.readU32(yV4H, count: 8 * n), refV4A = Self.readU32(yV4A, count: 8 * n)
        let refHiH = Self.readU32(hiHQ, count: 8 * slots), refLoH = Self.readU32(loHQ, count: 8 * slots)
        let refHiA = Self.readU32(hiAQ, count: 8 * slots), refLoA = Self.readU32(loAQ, count: 8 * slots)

        for m in 2...7 {
            let x16 = x16Max.slice(byteOffset: 0, count: m * k, dtype: .f16)
            let x32 = x32Max.slice(byteOffset: 0, count: m * k, dtype: .f32)
            let gs = gsMax.slice(byteOffset: 0, count: m * (k / 128), dtype: .f32)
            let oHQ = try Self.makeTensor(hal.device, count: m * n, dtype: .f32)
            let oAQ = try Self.makeTensor(hal.device, count: m * n, dtype: .f32)
            let oNax = try Self.makeTensor(hal.device, count: m * n, dtype: .f32)
            let oBF = try Self.makeTensor(hal.device, count: m * n, dtype: .f32)
            let oV4H = try Self.makeTensor(hal.device, count: m * n, dtype: .f32)
            let oV4A = try Self.makeTensor(hal.device, count: m * n, dtype: .f32)
            let oHiH = try Self.makeTensor(hal.device, count: m * slots, dtype: .i32)
            let oLoH = try Self.makeTensor(hal.device, count: m * slots, dtype: .i32)
            let oHiA = try Self.makeTensor(hal.device, count: m * slots, dtype: .i32)
            let oLoA = try Self.makeTensor(hal.device, count: m * slots, dtype: .i32)
            try Self.runGPU(hal) { enc in
                try QWHead.encodeBatched(enc, hal: hal, view: hq4, x: x16, gs: gs, y: oHQ, m: m)
                try QWHead.encodeBatched(enc, hal: hal, view: aq4, x: x16, gs: gs, y: oAQ, m: m)
                if checkNaxHead {
                    try QWHead.encodeBatched(enc, hal: hal, view: hq4, x: x16, gs: gs, y: oNax, m: m, preferNAX: true)
                }
                try QWHead.encodeBF16(enc, hal: hal, w: wBF16, x: x16, y: oBF, geometry: hal.geometry, M: m, N: n)
                try QWGemm.encodeHQ4F32V4Argmax(enc, hal: hal, weight: hq4, x: x32, y: oV4H, keysHi: oHiH, keysLo: oLoH, rows: m)
                try QWGemm.encodeHQ4F32V4Argmax(enc, hal: hal, weight: aq4, x: x32, y: oV4A, keysHi: oHiA, keysLo: oLoA, rows: m)
            }
            XCTAssertEqual(Self.readU32(oHQ, count: m * n), Array(refHQ.prefix(m * n)), "HQ4 head M=\(m) != M=8")
            XCTAssertEqual(Self.readU32(oAQ, count: m * n), Array(refAQ.prefix(m * n)), "AQ4 head M=\(m) != M=8")
            if checkNaxHead {
                XCTAssertEqual(Self.readU32(oNax, count: m * n), Array(refNax.prefix(m * n)), "NAX head M=\(m) != M=8")
            }
            XCTAssertEqual(Self.readU32(oBF, count: m * n), Array(refBF.prefix(m * n)), "BF16 head M=\(m) != M=8")
            if checkNaxHead || m >= 3 {
                XCTAssertEqual(Self.readU32(oV4H, count: m * n), Array(refV4H.prefix(m * n)), "HQ4 V4 argmax y M=\(m) != M=8")
                XCTAssertEqual(Self.readU32(oHiH, count: m * slots), Array(refHiH.prefix(m * slots)), "HQ4 V4 keysHi M=\(m) != M=8")
                XCTAssertEqual(Self.readU32(oLoH, count: m * slots), Array(refLoH.prefix(m * slots)), "HQ4 V4 keysLo M=\(m) != M=8")
                XCTAssertEqual(Self.readU32(oV4A, count: m * n), Array(refV4A.prefix(m * n)), "AQ4 V4 argmax y M=\(m) != M=8")
                XCTAssertEqual(Self.readU32(oHiA, count: m * slots), Array(refHiA.prefix(m * slots)), "AQ4 V4 keysHi M=\(m) != M=8")
                XCTAssertEqual(Self.readU32(oLoA, count: m * slots), Array(refLoA.prefix(m * slots)), "AQ4 V4 keysLo M=\(m) != M=8")
            }
        }
    }

    private static func makeGDNRoundInputs(
        _ dev: any MTLDevice, rows: Int, qkvC: Int, vHeads: Int, zC: Int, rng: inout RNG
    ) throws -> (y: QWTensorValue, b: QWTensorValue, gl: QWTensorValue, z: QWTensorValue) {
        let y = try makeTensor(dev, count: rows * qkvC, dtype: .f32)
        let b = try makeTensor(dev, count: rows * vHeads, dtype: .f32)
        let gl = try makeTensor(dev, count: rows * vHeads, dtype: .f32)
        let z = try makeTensor(dev, count: rows * zC, dtype: .f32)
        withExtendedLifetime(y.region.buffer) {
            let yp = y.region.pointer.assumingMemoryBound(to: Float.self)
            for i in 0..<(rows * qkvC) { yp[i] = rng.nextFloat(0.3) }
        }
        withExtendedLifetime(b.region.buffer) {
            let bp = b.region.pointer.assumingMemoryBound(to: Float.self)
            for i in 0..<(rows * vHeads) { bp[i] = 0.25 + abs(rng.nextFloat(0.5)) }
        }
        withExtendedLifetime(gl.region.buffer) {
            let gp = gl.region.pointer.assumingMemoryBound(to: Float.self)
            for i in 0..<(rows * vHeads) { gp[i] = -0.05 - abs(rng.nextFloat(0.25)) }
        }
        withExtendedLifetime(z.region.buffer) {
            let zp = z.region.pointer.assumingMemoryBound(to: Float.self)
            for i in 0..<(rows * zC) { zp[i] = rng.nextFloat(0.6) }
        }
        return (y, b, gl, z)
    }

    func testGDNDeferredReplayBitExactAcrossPartialRejectionAndBankWrap() throws {
        try Self.skipUnlessMetal()
        let hal = try QWHal(geometry: .qwen38_27b)
        try XCTSkipUnless(try QWGDNF32.supportsDeferredReplay(hal: hal), "Deferred GDN replay requires 1024/k4 GPU")
        let g = hal.geometry
        let qkvC = g.gdnQKVChannels, vHeads = g.gdnVHeads, hd = g.gdnHeadDim, zC = vHeads * hd
        let stateElems = vHeads * hd * hd
        let replayRowElems = (g.gdnQKHeads + vHeads) * hd + vHeads

        // Exercise partial rejections across rounds until oldReplay + (T - 1) > 12 forces mid-bank flush.
        let rounds: [(rows: Int, keep: Int)] = [(5, 3), (5, 4), (5, 3), (5, 4), (4, 4)]
        var rng = RNG(s: 707)
        let normW = try Self.makeTensor(hal.device, count: hd, dtype: .f32)
        withExtendedLifetime(normW.region.buffer) {
            let p = normW.region.pointer.assumingMemoryBound(to: Float.self)
            for i in 0..<hd { p[i] = 0.8 + abs(rng.nextFloat(0.4)) }
        }
        let initState = try Self.makeTensor(hal.device, count: stateElems, dtype: .f32)
        withExtendedLifetime(initState.region.buffer) {
            let p = initState.region.pointer.assumingMemoryBound(to: Float.self)
            for i in 0..<stateElems { p[i] = rng.nextFloat(0.05) }
        }
        let refState = try Self.makeTensor(hal.device, count: stateElems, dtype: .f32)
        withExtendedLifetime(initState.region.buffer) {
            withExtendedLifetime(refState.region.buffer) {
                refState.region.pointer.copyMemory(from: initState.region.pointer, byteCount: stateElems * 4)
            }
        }
        var defStates: [QWTensorValue] = []
        for _ in 0..<3 {
            let st = try Self.makeTensor(hal.device, count: stateElems, dtype: .f32)
            withExtendedLifetime(initState.region.buffer) {
                withExtendedLifetime(st.region.buffer) {
                    st.region.pointer.copyMemory(from: initState.region.pointer, byteCount: stateElems * 4)
                }
            }
            defStates.append(st)
        }
        let replayLog = try Self.makeTensor(hal.device, count: 24 * replayRowElems, dtype: .f32)
        var stateParity = 0, deferredBase = 0, replayBank = 0, pendingReplay = 0

        for (rIdx, rd) in rounds.enumerated() {
            let inp = try Self.makeGDNRoundInputs(hal.device, rows: rd.rows, qkvC: qkvC, vHeads: vHeads, zC: zC, rng: &rng)
            let defOut = try Self.makeTensor(hal.device, count: rd.rows * zC, dtype: .f32)
            let refOut = try Self.makeTensor(hal.device, count: rd.keep * zC, dtype: .f32)
            let inSlot = pendingReplay > 0 ? deferredBase : stateParity
            let needsMid = (pendingReplay + (rd.rows - 1)) > QWGDNF32.deferredReplayBankRows
            let midSlot: Int? = needsMid ? (inSlot == 0 ? 1 : 0) : nil
            let endSlot = needsMid ? 2 : (inSlot == 0 ? 1 : 0)
            let writeBank = needsMid ? (1 - replayBank) : replayBank
            let preBase = midSlot ?? inSlot
            let logStart = needsMid ? 0 : pendingReplay

            try Self.runGPU(hal) { enc in
                try QWGDNF32.encodeRecurrentRowsF32(
                    enc, hal: hal, y: inp.y, betas: inp.b, glog: inp.gl, state: defStates[inSlot],
                    z: inp.z, zStride: zC, normWeight: normW, out: defOut, rows: rd.rows,
                    deferred: .init(
                        stateEnd: defStates[endSlot], replayLog: replayLog,
                        stateMid: midSlot.map { defStates[$0] },
                        replayCount: pendingReplay, readBank: replayBank
                    )
                )
            }
            try Self.runGPU(hal) { enc in
                for kRow in 0..<rd.keep {
                    try QWGDNF32.encodeRecurrentF32(
                        enc, hal: hal,
                        y: inp.y.slice(byteOffset: kRow * qkvC * 4, count: qkvC, dtype: .f32),
                        betas: inp.b.slice(byteOffset: kRow * vHeads * 4, count: vHeads, dtype: .f32),
                        glog: inp.gl.slice(byteOffset: kRow * vHeads * 4, count: vHeads, dtype: .f32),
                        state: refState,
                        z: inp.z.slice(byteOffset: kRow * zC * 4, count: zC, dtype: .f32),
                        normWeight: normW,
                        out: refOut.slice(byteOffset: kRow * zC * 4, count: zC, dtype: .f32)
                    )
                }
            }
            XCTAssertEqual(Self.readU32(defOut, count: rd.keep * zC), Self.readU32(refOut, count: rd.keep * zC),
                           "GDN deferred replay output mismatch at round \(rIdx) (needsMid=\(needsMid))")
            stateParity = endSlot
            if rd.keep < rd.rows {
                deferredBase = preBase; replayBank = writeBank; pendingReplay = logStart + rd.keep
            } else {
                deferredBase = endSlot; replayBank = writeBank; pendingReplay = 0
            }
        }
        XCTAssertEqual(Self.readU32(defStates[stateParity], count: stateElems), Self.readU32(refState, count: stateElems),
                       "GDN deferred replay final state mismatch after bank wrap + partial rejections")
    }

    func testSinkRelBatch4VsBatch8AcrossSplitSpanBoundary() throws {
        try Self.skipUnlessMetal()
        let nH = 8, nKV = 2, headDim = 128, ringCap = 512
        let span = QWAttnSinkRel.splitSpan(ringCap: ringCap, slidingWindow: 0)
        let posOffset = span - 2
        let hal = try QWHal(geometry: .qwen38_27b)
        let op = try QWAttnSinkRel(hal: hal)
        let pSizes = QWAttnSinkRel.partialsBytes(tokens: 8, qHeads: nH, headDim: headDim, splits: QWAttnSinkRel.maxSplits)
        let parts = QWSinkRelPartials(
            partO: QWMRegion(buffer: try XCTUnwrap(hal.device.makeBuffer(length: pSizes.partOBytes, options: .storageModeShared)),
                             base: 0, length: pSizes.partOBytes),
            partML: QWMRegion(buffer: try XCTUnwrap(hal.device.makeBuffer(length: pSizes.partMLBytes, options: .storageModeShared)),
                              base: 0, length: pSizes.partMLBytes)
        )
        let totalKV = posOffset + 8
        var rng = RNG(s: 909)
        let qMax = try Self.makeTensor(hal.device, count: 8 * nH * headDim, dtype: .bf16)
        withExtendedLifetime(qMax.region.buffer) {
            let p = qMax.region.pointer.assumingMemoryBound(to: UInt16.self)
            for i in 0..<(8 * nH * headDim) { p[i] = QWBF16.fromFloatRNE(rng.nextFloat(1.5)) }
        }
        var kRaw = [Float](repeating: 0, count: totalKV * nKV * headDim)
        var vRaw = [Float](repeating: 0, count: totalKV * nKV * headDim)
        for i in 0..<kRaw.count {
            kRaw[i] = Float(bitPattern: UInt32(QWBF16.fromFloatRNE(rng.nextFloat(1.4))) << 16)
            vRaw[i] = Float(bitPattern: UInt32(QWBF16.fromFloatRNE(rng.nextFloat(0.8))) << 16)
        }
        let cacheBytes = ringCap * nKV * headDim * 2
        let kBuf = try XCTUnwrap(hal.device.makeBuffer(length: cacheBytes, options: .storageModeShared))
        let vBuf = try XCTUnwrap(hal.device.makeBuffer(length: cacheBytes, options: .storageModeShared))
        memset(kBuf.contents(), 0, cacheBytes)
        memset(vBuf.contents(), 0, cacheBytes)
        withExtendedLifetime(kBuf) {
            withExtendedLifetime(vBuf) {
                let kp = kBuf.contents().assumingMemoryBound(to: Float16.self)
                let vp = vBuf.contents().assumingMemoryBound(to: Float16.self)
                for i in 0..<kRaw.count { kp[i] = Float16(kRaw[i]); vp[i] = Float16(vRaw[i]) }
            }
        }
        let kv = QWSinkRelKVCache(
            kCache: QWMRegion(buffer: kBuf, base: 0, length: cacheBytes),
            vCache: QWMRegion(buffer: vBuf, base: 0, length: cacheBytes),
            kMeta: nil, vMeta: nil, ringCap: ringCap, mode: .f16
        )
        let cfg = QWSinkRelConfig(
            nH: nH, nKV: nKV, headDim: headDim, dRel: 0, relExtent: 0,
            slidingWindow: 0, hasSink: false, hasRelBias: false, hasOutGate: false, kvMode: .f16
        )
        var t1Rows: [[UInt16]] = []
        for i in 0..<8 {
            let o1 = try Self.makeTensor(hal.device, count: nH * headDim, dtype: .bf16)
            let qi = qMax.slice(byteOffset: i * nH * headDim * 2, count: nH * headDim, dtype: .bf16)
            try Self.runGPU(hal) { enc in
                try op.encodeDecode(enc, config: cfg, q: qi, kv: kv, partials: parts, out: o1, T: 1, posOffset: posOffset + i)
            }
            t1Rows.append(Self.readU16(o1, count: nH * headDim))
        }
        for tBatch in 2...8 {
            let ob = try Self.makeTensor(hal.device, count: tBatch * nH * headDim, dtype: .bf16)
            let qb = qMax.slice(byteOffset: 0, count: tBatch * nH * headDim, dtype: .bf16)
            try Self.runGPU(hal) { enc in
                try op.encodeDecode(enc, config: cfg, q: qb, kv: kv, partials: parts, out: ob, T: tBatch, posOffset: posOffset)
            }
            let got = Self.readU16(ob, count: tBatch * nH * headDim)
            for i in 0..<tBatch {
                let rowSlice = Array(got[(i * nH * headDim)..<((i + 1) * nH * headDim)])
                XCTAssertEqual(rowSlice, t1Rows[i], "SinkRel split-span boundary mismatch T=\(tBatch) row=\(i)")
            }
        }
    }

    func testQSAPolarLM4NAXScoresInvarianceAcrossM2To8() throws {
        try Self.skipUnlessMetal()
        let hal = try QWHal(geometry: .qwen38_27b)
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable, "QSA Polar-LM4 NAX invariance requires Metal 4")
        let idxH = 4, idxD = 128, topK = 16, blocks = 140, pos0 = (blocks - 3) * 4
        let codeBytes = blocks * 64, rmsOff = ((codeBytes + 63) / 64) * 64
        let pooled = try Self.makeTensor(hal.device, count: (rmsOff + blocks * 2) / 2, dtype: .f16)
        withExtendedLifetime(pooled.region.buffer) {
            let cPtr = pooled.region.pointer.assumingMemoryBound(to: UInt8.self)
            for b in 0..<blocks {
                for j in 0..<64 { cPtr[b * 64 + j] = UInt8(((b * 7 + j * 3) & 15) << 4 | ((b * 5 + j + 1) & 15)) }
            }
            let rPtr = pooled.region.pointer.advanced(by: rmsOff).assumingMemoryBound(to: Float16.self)
            for b in 0..<blocks { rPtr[b] = Float16(0.5 + 0.1 * Float(b % 7)) }
        }
        let qMax = try Self.makeTensor(hal.device, count: 8 * idxH * idxD, dtype: .f32)
        withExtendedLifetime(qMax.region.buffer) {
            let p = qMax.region.pointer.assumingMemoryBound(to: Float.self)
            for i in 0..<(8 * idxH * idxD) { p[i] = Float(Float16(0.35 * sin(Float(i * 13 + 5) * 0.17))) }
        }
        let maxB8 = (pos0 + 8) >> 2
        let sRef = try Self.makeTensor(hal.device, count: 8 * maxB8, dtype: .i32)
        try Self.runGPU(hal) { enc in
            try QWQSAEncoders.encodeMZFPolarQSAScores(
                enc, hal: hal, qSlice: qMax, pooled: pooled, scores: sRef,
                subRows: 8, blockTopK: topK, subPos0: pos0, subMaxBlocks: maxB8,
                polarRmsByteOff: rmsOff, idxH: idxH, idxD: idxD
            )
        }
        let ref = Self.readU32(sRef, count: 8 * maxB8)
        for m in 2...7 {
            let maxB = (pos0 + m) >> 2
            let qm = qMax.slice(byteOffset: 0, count: m * idxH * idxD, dtype: .f32)
            let sm = try Self.makeTensor(hal.device, count: m * maxB, dtype: .i32)
            try Self.runGPU(hal) { enc in
                try QWQSAEncoders.encodeMZFPolarQSAScores(
                    enc, hal: hal, qSlice: qm, pooled: pooled, scores: sm,
                    subRows: m, blockTopK: topK, subPos0: pos0, subMaxBlocks: maxB,
                    polarRmsByteOff: rmsOff, idxH: idxH, idxD: idxD
                )
            }
            let got = Self.readU32(sm, count: m * maxB)
            for r in 0..<m {
                let valid = min(maxB, (pos0 + r + 1) >> 2)
                let rowGot = Array(got[(r * maxB)..<(r * maxB + valid)])
                let rowRef = Array(ref[(r * maxB8)..<(r * maxB8 + valid)])
                XCTAssertEqual(rowGot, rowRef, "QSA Polar-LM4 NAX mismatch M=\(m) row=\(r)")
            }
        }
    }
}
