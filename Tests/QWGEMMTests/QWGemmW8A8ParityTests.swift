// QWGemmW8A8ParityTests.swift — Parity tests for Tile16_W8A8 (G64/G128) dense, SwiGLU, MoE, and dequant.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWQuant
import XCTest

final class QWGemmW8A8ParityTests: XCTestCase {
    private static func packTile16(
        q: [Int8], scale: [Float16], bias: [Float16],
        eCount: Int = 1, n: Int, k: Int, group: Int, into dst: UnsafeMutableRawPointer
    ) {
        let tilesN = n / 16
        let subs = group / 32
        let qsBytes = subs * 32 * 16
        let tBytes = qsBytes + 64
        let kg = k / group
        let expBytes = tilesN * kg * tBytes
        for e in 0..<eCount {
            let eDst = dst.advanced(by: e * expBytes)
            let qBase = e * n * k
            let sBase = e * n * kg
            for tn in 0..<tilesN {
                for g in 0..<kg {
                    let tilePtr = eDst.advanced(by: (tn * kg + g) * tBytes)
                    let qsPtr = tilePtr.assumingMemoryBound(to: SIMD4<UInt32>.self)
                    let sbPtr = tilePtr.advanced(by: qsBytes).assumingMemoryBound(to: UInt16.self)
                    for r in 0..<16 {
                        let row = tn * 16 + r
                        sbPtr[r * 2 + 0] = scale[sBase + row * kg + g].bitPattern
                        sbPtr[r * 2 + 1] = bias[sBase + row * kg + g].bitPattern
                    }
                    for sub in 0..<subs {
                        for lane in 0..<32 {
                            let qid = lane >> 2
                            let fm = (qid & 4) | ((lane >> 1) & 3)
                            let fn = ((qid & 2) | (lane & 1)) * 4
                            let r0 = tn * 16 + fm, r1 = r0 + 8
                            let kBase = g * group + sub * 32 + fn
                            var wx: UInt32 = 0, wy: UInt32 = 0, wz: UInt32 = 0, ww: UInt32 = 0
                            for j in 0..<4 {
                                let shift = j * 8
                                wx |= UInt32(UInt8(bitPattern: q[qBase + r0 * k + kBase + j])) << shift
                                wy |= UInt32(UInt8(bitPattern: q[qBase + r1 * k + kBase + j])) << shift
                                wz |= UInt32(UInt8(bitPattern: q[qBase + r0 * k + kBase + 16 + j])) << shift
                                ww |= UInt32(UInt8(bitPattern: q[qBase + r1 * k + kBase + 16 + j])) << shift
                            }
                            qsPtr[sub * 32 + lane] = SIMD4<UInt32>(wx, wy, wz, ww)
                        }
                    }
                }
            }
        }
    }

    private static func makeTensor(_ dev: any MTLDevice, count: Int, dtype: QWDType) throws -> QWTensorValue {
        let bytes = max(256, Int((Double(count) * dtype.bytesPerParam).rounded(.up)))
        guard let buf = dev.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw XCTSkip("MTLBuffer alloc failed")
        }
        memset(buf.contents(), 0, bytes)
        return QWTensorValue(region: QWMRegion(buffer: buf, base: 0, length: bytes),
                             offset: 0, shape: QWTensorShape([count], dtype))
    }

    private static func refA8Dot(
        x: [Float], xOff: Int, q: [Int8], qOff: Int,
        sc: [Float16], bi: [Float16], sOff: Int, k: Int, group: Int
    ) -> Float {
        let kg = k / group
        var total: Double = 0
        for g in 0..<kg {
            let k0 = g * group
            var amax: Float = 0
            for i in 0..<group { amax = max(amax, abs(x[xOff + k0 + i])) }
            let xsc = Float(Float16(max(amax / 127.0, 5.96046448e-8)))
            let inv = 1.0 / xsc
            var dot: Int = 0
            var xsum: Int = 0
            for i in 0..<group {
                let qi = Int(max(-127.0, min(127.0, (x[xOff + k0 + i] * inv).rounded(.toNearestOrEven))))
                xsum += qi
                dot += qi * Int(q[qOff + k0 + i])
            }
            total += Double(dot) * Double(Float(sc[sOff + g]) * xsc)
                   + Double(bi[sOff + g]) * Double(xsc * Float(xsum))
        }
        return Float(total)
    }

    private static func refA16Dot(
        x: [Float], xOff: Int, q: [Int8], qOff: Int,
        sc: [Float16], bi: [Float16], sOff: Int, k: Int, group: Int
    ) -> Float {
        let kg = k / group
        var total: Double = 0
        for g in 0..<kg {
            let k0 = g * group
            var dot: Double = 0
            var xsum: Double = 0
            for i in 0..<group {
                let xv = Double(x[xOff + k0 + i])
                xsum += xv
                dot += xv * Double(q[qOff + k0 + i])
            }
            total += dot * Double(Float(sc[sOff + g])) + Double(Float(bi[sOff + g])) * xsum
        }
        return Float(total)
    }

    private static func floatToBF16(_ v: Float) -> UInt16 {
        let u = v.bitPattern
        if v.isNaN { return 0x7FC0 }
        return UInt16((u &+ (0x7FFF &+ ((u >> 16) & 1))) >> 16)
    }

    private static func makeBank(
        dev: any MTLDevice, q: [Int8], sc: [Float16], bi: [Float16],
        e: Int = 1, n: Int, k: Int, group: Int
    ) throws -> QWWeightView {
        let tileBytes = (group / 32) * 32 * 16 + 64
        let totalBytes = e * (n / 16) * (k / group) * tileBytes
        let t = try makeTensor(dev, count: totalBytes / 2, dtype: .f16)
        let buf = t.region.buffer
        withExtendedLifetime(buf) {
            Self.packTile16(q: q, scale: sc, bias: bi, eCount: e, n: n, k: k, group: group, into: buf.contents())
        }
        return try XCTUnwrap(QWWeightView(blocks: t, n: e * n, k: k, containerKind: .w8a8Swiz(group: group, rotated: false)))
    }

    func testDenseAndSwiGLUG64AndG128InclSkewedAndLowVariance() throws {
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        var allSpecs: [QWHalPipelineSpec] = []
        for grp in [64, 128] {
            allSpecs.append(contentsOf: QWGemmW4A8.requiredSpecs(group: grp, bits: 8, useNAX: hal.caps.isMetal4TensorCapable))
            allSpecs.append(QWHalPipelineSpec(name: "qwg_quant_a8_g\(grp)"))
        }
        try hal.prewarm(specs: allSpecs)
        _ = try hal.prepareW4A8Scratch(maxRows: 131, maxK: 256)
        hal.freezePipelines()
        for grp in [64, 128] {
            let k = 256, n = 144, inter = 64, maxM = 131
            let kg = k / grp
            var seed: UInt64 = 0x51C0_88A8 ^ UInt64(grp)
            func next() -> UInt64 { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed }
            var q = [Int8](repeating: 0, count: n * k)
            var sc = [Float16](repeating: 0, count: n * kg)
            var bi = [Float16](repeating: 0, count: n * kg)
            for i in 0..<q.count { q[i] = Int8(Int(next() % 255) - 127) }
            for row in 0..<n {
                for g in 0..<kg {
                    let idx = row * kg + g
                    if row % 3 == 0 {
                        // Symmetric w8a8_int8 (bias' == 0)
                        sc[idx] = Float16(0.002 + Float(next() % 50) * 0.0001)
                        bi[idx] = 0.0
                    } else if row % 3 == 1 {
                        // Skewed MLX-8bit (bias = 0 -> bias' = 128 * scale)
                        let s = Float16(0.003 + Float(next() % 40) * 0.0001)
                        sc[idx] = s
                        bi[idx] = Float16(128.0 * Float(s))
                    } else {
                        // Low-variance non-zero-mean (scale = 1e-5, bias = 1.0 -> zero Inf/NaN!)
                        sc[idx] = Float16(1e-5)
                        bi[idx] = Float16(1.0 + 128.0 * 1e-5)
                    }
                }
            }
            let wDense = try Self.makeBank(dev: hal.device, q: q, sc: sc, bi: bi, n: n, k: k, group: grp)
            let wGU = try Self.makeBank(dev: hal.device, q: Array(q.prefix(2 * inter * k)),
                                        sc: Array(sc.prefix(2 * inter * kg)),
                                        bi: Array(bi.prefix(2 * inter * kg)), n: 2 * inter, k: k, group: grp)
            let wGU2 = wGU

            let xF16Vals = (0..<(maxM * k)).map { _ in Float16(Float(Int(next() % 1001) - 500) * 0.004) }
            let xF32Vals = xF16Vals.map { Float($0) }
            let xT = try Self.makeTensor(hal.device, count: maxM * k, dtype: .f16)
            xF16Vals.withUnsafeBytes { raw in xT.region.buffer.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count) }

            for m in [1, 2, 4, 16, 64, 131] {
                let yT = try Self.makeTensor(hal.device, count: m * n, dtype: .f32)
                let scr = try XCTUnwrap(hal.w4a8Scratch)
                let useA16 = QWGemmW4A8.usesDirectA16(rows: m, n: n, k: k, useNAX: hal.caps.isMetal4TensorCapable)
                if useA16 {
                    let scrPtr = scr.buffer.contents().advanced(by: scr.xqOffset)
                    memset(scrPtr, 0x5A, k)
                }
                let (cb, enc) = try XCTUnwrap(hal.begin())
                try QWGemmW4A8.encodeProjection(enc, hal: hal, weight: wDense, x: xT, y: yT, rows: m)
                hal.end(cb, enc); cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
                if useA16 {
                    let scrPtr = scr.buffer.contents().advanced(by: scr.xqOffset)
                    let sentinels = UnsafeBufferPointer(start: scrPtr.assumingMemoryBound(to: UInt8.self), count: k)
                    XCTAssertTrue(sentinels.allSatisfy { $0 == 0x5A }, "W8A16 M=\(m) must bypass qwg_quant_a8")
                }
                let yp = yT.region.buffer.contents().assumingMemoryBound(to: Float.self)
                let xqPtr = scr.buffer.contents().advanced(by: scr.xqOffset).assumingMemoryBound(to: Int8.self)
                let xscPtr = scr.buffer.contents().advanced(by: scr.xscOffset).assumingMemoryBound(to: Float.self)
                let xsumPtr = scr.buffer.contents().advanced(by: scr.xsumOffset).assumingMemoryBound(to: Float.self)
                var maxAbs: Float = 0, maxRel: Float = 0, num: Double = 0, den: Double = 0
                for r in 0..<m {
                    for c in 0..<n {
                        let got = yp[r * n + c]
                        XCTAssertTrue(got.isFinite, "g=\(grp) m=\(m) r=\(r) c=\(c) produced non-finite \(got)")
                        var refD: Double = 0
                        if useA16 {
                            refD = Double(Self.refA16Dot(x: xF32Vals, xOff: r * k, q: q, qOff: c * k,
                                                         sc: sc, bi: bi, sOff: c * kg, k: k, group: grp))
                        } else if m <= 131 && scr.maxRows >= m {
                            for g in 0..<kg {
                                var dot = 0
                                let k0 = g * grp
                                for i in 0..<grp { dot += Int(xqPtr[r * k + k0 + i]) * Int(q[c * k + k0 + i]) }
                                let gm = g * m + r
                                let xsc = Double(xscPtr[gm]), xs = Double(xsumPtr[gm])
                                refD += Double(dot) * (Double(sc[c * kg + g]) * xsc) + Double(bi[c * kg + g]) * (xsc * xs)
                            }
                        } else {
                            refD = Double(Self.refA8Dot(x: xF32Vals, xOff: r * k, q: q, qOff: c * k,
                                                        sc: sc, bi: bi, sOff: c * kg, k: k, group: grp))
                        }
                        let ref = Float(refD), d = abs(got - ref)
                        maxAbs = max(maxAbs, d)
                        maxRel = max(maxRel, d / max(1.0, abs(ref)))
                        num += Double(d) * Double(d); den += Double(ref) * Double(ref)
                    }
                }
                let relL2 = sqrt(num / max(den, 1e-12))
                XCTAssertLessThan(relL2, m == 1 ? 1e-4 : 1e-5, "g=\(grp) m=\(m) dense relL2=\(relL2) maxAbs=\(maxAbs)")
                XCTAssertLessThan(maxRel, m == 1 ? 5e-4 : 1e-4, "g=\(grp) m=\(m) dense maxRel=\(maxRel) maxAbs=\(maxAbs)")
            }

            let yBF16 = try Self.makeTensor(hal.device, count: n, dtype: .bf16)
            let yRef32 = try Self.makeTensor(hal.device, count: n, dtype: .f32)
            let (cbBF, encBF) = try XCTUnwrap(hal.begin())
            try QWGemmW4A8.encodeProjection(encBF, hal: hal, weight: wDense, x: xT, y: yBF16, rows: 1)
            try QWGemmW4A8.encodeProjection(encBF, hal: hal, weight: wDense, x: xT, y: yRef32, rows: 1)
            hal.end(cbBF, encBF); cbBF.waitUntilCompleted()
            XCTAssertNil(cbBF.error)
            let pBF = yBF16.region.buffer.contents().assumingMemoryBound(to: UInt16.self)
            let pR32 = yRef32.region.buffer.contents().assumingMemoryBound(to: Float.self)
            for c in 0..<n {
                XCTAssertEqual(pBF[c], Self.floatToBF16(pR32[c]), "g=\(grp) W8A16 bf16 RNE c=\(c)")
            }

            for m in [1, 2, 16, 64] {
                let outT = try Self.makeTensor(hal.device, count: m * inter, dtype: .f16)
                let (cb, enc) = try XCTUnwrap(hal.begin())
                try QWGemmW4A8.encodeSwiGLU(enc, hal: hal, weight: wGU2, x: xT, out16: outT, rows: m, intermediate: inter)
                hal.end(cb, enc); cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
                let op = outT.region.buffer.contents().assumingMemoryBound(to: Float16.self)
                let scr = try XCTUnwrap(hal.w4a8Scratch)
                let xqPtr = scr.buffer.contents().advanced(by: scr.xqOffset).assumingMemoryBound(to: Int8.self)
                let xscPtr = scr.buffer.contents().advanced(by: scr.xscOffset).assumingMemoryBound(to: Float.self)
                let xsumPtr = scr.buffer.contents().advanced(by: scr.xsumOffset).assumingMemoryBound(to: Float.self)
                var maxRel: Float = 0, num: Double = 0, den: Double = 0
                let useA16 = m <= QWGemmW4A8.directA16MaxRows(useNAX: hal.caps.isMetal4TensorCapable)
                for r in 0..<m {
                    for c in 0..<inter {
                        var gD: Double = 0, uD: Double = 0
                        if useA16 {
                            gD = Double(Self.refA16Dot(x: xF32Vals, xOff: r * k, q: q, qOff: c * k,
                                                       sc: sc, bi: bi, sOff: c * kg, k: k, group: grp))
                            uD = Double(Self.refA16Dot(x: xF32Vals, xOff: r * k, q: q, qOff: (inter + c) * k,
                                                       sc: sc, bi: bi, sOff: (inter + c) * kg, k: k, group: grp))
                        } else {
                            for g in 0..<kg {
                                let k0 = g * grp
                                var gd = 0, ud = 0
                                for i in 0..<grp {
                                    let xq = Int(xqPtr[r * k + k0 + i])
                                    gd += xq * Int(q[c * k + k0 + i])
                                    ud += xq * Int(q[(inter + c) * k + k0 + i])
                                }
                                let gm = g * m + r
                                let xsc = Double(xscPtr[gm]), xs = Double(xsumPtr[gm])
                                gD += Double(gd) * (Double(sc[c * kg + g]) * xsc) + Double(bi[c * kg + g]) * (xsc * xs)
                                uD += Double(ud) * (Double(sc[(inter + c) * kg + g]) * xsc) + Double(bi[(inter + c) * kg + g]) * (xsc * xs)
                            }
                        }
                        let gVal = Float(gD), uVal = Float(uD)
                        let ref = (gVal / (1.0 + exp(-gVal))) * uVal
                        let got = Float(op[r * inter + c])
                        let d = abs(got - ref)
                        maxRel = max(maxRel, d / max(1.0, abs(ref)))
                        num += Double(d) * Double(d); den += Double(ref) * Double(ref)
                    }
                }
                let relL2 = sqrt(num / max(den, 1e-12))
                XCTAssertLessThan(relL2, 1e-3, "g=\(grp) m=\(m) swiglu exact-xq relL2=\(relL2)")
                XCTAssertLessThan(maxRel, 2e-3, "g=\(grp) m=\(m) swiglu exact-xq maxRel=\(maxRel)")
            }
            XCTAssertEqual(hal.postFreezeMissCount, 0)
        }
    }

    func testMoECompactAndNaxG64AndG128() throws {
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        guard hal.caps.isMetal4TensorCapable else { throw XCTSkip("requires Metal 4 NAX") }
        for grp in [64, 128] {
            let experts = 8, topK = 2, h = 256, inter = 128, kgH = h / grp, kgI = inter / grp
            var seed: UInt64 = 0xBEEF_88A8 ^ UInt64(grp)
            func next() -> UInt64 { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed }
            let guQ = (0..<(experts * 2 * inter * h)).map { _ in Int8(Int(next() % 255) - 127) }
            let guS = (0..<(experts * 2 * inter * kgH)).map { _ in Float16(0.002 + Float(next() % 25) * 0.0001) }
            let guB = (0..<(experts * 2 * inter * kgH)).map { _ in Float16(Float(Int(next() % 21) - 10) * 0.01) }
            let dnQ = (0..<(experts * h * inter)).map { _ in Int8(Int(next() % 255) - 127) }
            let dnS = (0..<(experts * h * kgI)).map { _ in Float16(0.002 + Float(next() % 25) * 0.0001) }
            let dnB = (0..<(experts * h * kgI)).map { _ in Float16(Float(Int(next() % 21) - 10) * 0.01) }
            let guBank = try Self.makeBank(dev: hal.device, q: guQ, sc: guS, bi: guB, e: experts, n: 2 * inter, k: h, group: grp)
            let dnBank = try Self.makeBank(dev: hal.device, q: dnQ, sc: dnS, bi: dnB, e: experts, n: h, k: inter, group: grp)

            for rows in [1, 2, 4, 8, 16, 24, 96] {
                let pairs = rows * topK
                let x32Vals = (0..<(rows * h)).map { _ in Float(Float16(Float(Int(next() % 601) - 300) * 0.005)) }
                let idsVals = (0..<pairs).map { i in Int32(rows == 96 ? (i % 2 == 0 ? 0 : 1) : ((i * 5 + 2) % experts)) }
                let wtVals = (0..<pairs).map { p in (p % 2 == 0) ? Float(0.55) : Float(0.45) }
                let x32 = try Self.makeTensor(hal.device, count: rows * h, dtype: .f32)
                let x16 = try Self.makeTensor(hal.device, count: rows * h, dtype: .f16)
                let ids = try Self.makeTensor(hal.device, count: pairs, dtype: .i32)
                let wts = try Self.makeTensor(hal.device, count: pairs, dtype: .f32)
                let shared = try Self.makeTensor(hal.device, count: rows * h, dtype: .f32)
                let gate = try Self.makeTensor(hal.device, count: rows, dtype: .f32)
                let out = try Self.makeTensor(hal.device, count: rows * h, dtype: .f32)
                let expOff = try Self.makeTensor(hal.device, count: experts + 1, dtype: .i32)
                let sortedPair = try Self.makeTensor(hal.device, count: pairs, dtype: .i32)
                let sortedTok = try Self.makeTensor(hal.device, count: pairs, dtype: .i32)
                let invPerm = try Self.makeTensor(hal.device, count: pairs, dtype: .i32)
                x32Vals.withUnsafeBytes { raw in x32.region.buffer.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count) }
                x32Vals.map(Float16.init).withUnsafeBytes { raw in x16.region.buffer.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count) }
                idsVals.withUnsafeBytes { raw in ids.region.buffer.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count) }
                wtVals.withUnsafeBytes { raw in wts.region.buffer.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count) }

                guard let cb = hal.queue.makeCommandBuffer(), var enc = cb.makeComputeCommandEncoder() else {
                    throw XCTSkip("Cannot create command buffer")
                }
                if rows <= 8 {
                    let actExp = try Self.makeTensor(hal.device, count: experts, dtype: .i32)
                    let actInd = try Self.makeTensor(hal.device, count: max(QWGemmFP.MoEActiveBucketPlan.indirectBufferBytes / 4, 1), dtype: .i32)
                    let actBuf = try Self.makeTensor(hal.device, count: pairs * inter, dtype: .f32)
                    let dnAcc = try Self.makeTensor(hal.device, count: pairs * h, dtype: .f32)
                    try QWGemm.encodeMoEQWPCompactRoutedCombine(
                        enc, hal: hal, x: x32, gateUp: guBank, down: dnBank,
                        ids: ids, weights: wts, shared: shared, gate: gate, out: out,
                        expertOff: expOff, activeExperts: actExp, activeIndirect: actInd,
                        sortedPairIdx: sortedPair, sortedTok: sortedTok, actBuf: actBuf, dnAccBuf: dnAcc,
                        hidden: h, experts: experts, routes: topK, intermediate: inter, tokens: rows,
                        applyFwht: false, skipShared: true)
                    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                    XCTAssertNil(cb.error)
                    let op = out.region.buffer.contents().assumingMemoryBound(to: Float.self)
                    var maxErr: Float = 0
                    for t in 0..<rows {
                        var expected = [Float](repeating: 0, count: h)
                        for r in 0..<topK {
                            let p = t * topK + r, e = Int(idsVals[p])
                            let actRef = (0..<inter).map { c -> Float in
                                let gv = Self.refA16Dot(x: x32Vals, xOff: t * h, q: guQ, qOff: (e * 2 * inter + c) * h,
                                                        sc: guS, bi: guB, sOff: (e * 2 * inter + c) * kgH, k: h, group: grp)
                                let uv = Self.refA16Dot(x: x32Vals, xOff: t * h, q: guQ, qOff: (e * 2 * inter + inter + c) * h,
                                                        sc: guS, bi: guB, sOff: (e * 2 * inter + inter + c) * kgH, k: h, group: grp)
                                return (gv / (1.0 + exp(-gv))) * uv
                            }
                            for c in 0..<h {
                                expected[c] += wtVals[p] * Self.refA16Dot(x: actRef, xOff: 0, q: dnQ, qOff: (e * h + c) * inter,
                                                                         sc: dnS, bi: dnB, sOff: (e * h + c) * kgI, k: inter, group: grp)
                            }
                        }
                        for c in 0..<h { maxErr = max(maxErr, abs(op[t * h + c] - expected[c])) }
                    }
                    XCTAssertLessThan(maxErr, 1e-3, "compact W8A8 g=\(grp) T=\(rows) maxErr=\(maxErr)")
                    if rows == 1 {
                        let (cb1, enc1) = try XCTUnwrap(hal.begin())
                        try QWGemm.encodeMoEGateUpF32R1(enc1, hal: hal, x: x32, bank: guBank, ids: ids, out: actBuf,
                                                        rowsPerExpert: 2 * inter, routes: topK, tokens: 1, fuseSiluFwht: true)
                        try QWGemm.encodeMoEDownSharedCombineF32(enc1, hal: hal, x: actBuf, bank: dnBank, rowsPerRoute: h,
                                                                 routes: topK, weights: wts, shared: shared, gate: gate,
                                                                 out: out, ids: ids, tokens: 1, skipShared: true)
                        hal.end(cb1, enc1); cb1.waitUntilCompleted()
                        XCTAssertNil(cb1.error)
                        let op1 = out.region.buffer.contents().assumingMemoryBound(to: Float.self)
                        var r1Err: Float = 0
                        var expected = [Float](repeating: 0, count: h)
                        for r in 0..<topK {
                            let p = r, e = Int(idsVals[p])
                            let actRef = (0..<inter).map { c -> Float in
                                let gv = Self.refA16Dot(x: x32Vals, xOff: 0, q: guQ, qOff: (e * 2 * inter + c) * h,
                                                        sc: guS, bi: guB, sOff: (e * 2 * inter + c) * kgH, k: h, group: grp)
                                let uv = Self.refA16Dot(x: x32Vals, xOff: 0, q: guQ, qOff: (e * 2 * inter + inter + c) * h,
                                                        sc: guS, bi: guB, sOff: (e * 2 * inter + inter + c) * kgH, k: h, group: grp)
                                return (gv / (1.0 + exp(-gv))) * uv
                            }
                            for c in 0..<h {
                                expected[c] += wtVals[p] * Self.refA16Dot(x: actRef, xOff: 0, q: dnQ, qOff: (e * h + c) * inter,
                                                                         sc: dnS, bi: dnB, sOff: (e * h + c) * kgI, k: inter, group: grp)
                            }
                        }
                        for c in 0..<h { r1Err = max(r1Err, abs(op1[c] - expected[c])) }
                        XCTAssertLessThan(r1Err, 1e-3, "direct T=1 W8A8 g=\(grp) maxErr=\(r1Err)")
                    }
                } else {
                    let plan = QWGemm.MoETilePlan(experts: experts, pairs: pairs, gateUpRows: 2 * inter, downRows: h)
                    let tileE = try Self.makeTensor(hal.device, count: plan.maxTiles, dtype: .i32)
                    let tileR = try Self.makeTensor(hal.device, count: plan.maxTiles, dtype: .i32)
                    let tileCount = try Self.makeTensor(hal.device, count: plan.scratchInts, dtype: .i32)
                    let act16 = try Self.makeTensor(hal.device, count: pairs * inter, dtype: .f16)
                    let dnAcc16 = try Self.makeTensor(hal.device, count: pairs * h, dtype: .f16)
                    try QWGemm.encodeMoEGroupPairsF32(
                        enc, hal: hal, ids: ids, expertOff: expOff, sortedPairIdx: sortedPair,
                        sortedTok: sortedTok, experts: experts, totalPairs: pairs, routes: topK,
                        invPerm: invPerm, tileE: tileE, tileR: tileR, tileCount: tileCount, tilePlan: plan)
                    try hal.rotateEncoder(cb, &enc)
                    try QWGemmW4A8.encodeMoEGateUpSwiGLUNax(
                        enc, hal: hal, xe: x16, bank: guBank, expertOff: expOff, tileE: tileE, tileR: tileR,
                        tileCount: tileCount, out16: act16, intermediate: inter, tilePlan: plan, sortedTok: sortedTok)
                    try QWGemmW4A8.encodeMoEDownNax(
                        enc, hal: hal, xHi: act16, bank: dnBank, expertOff: expOff, tileE: tileE, tileR: tileR,
                        tileCount: tileCount, y: dnAcc16, rowsPerExpert: h, tilePlan: plan)
                    try QWGemm.encodeMoEDownReduceCombineF32(
                        enc, hal: hal, dnAcc: dnAcc16, invPerm: invPerm, weights: wts,
                        shared: shared, gate: gate, out: out, hidden: h, routes: topK,
                        tokens: rows, skipShared: true)
                    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                    XCTAssertNil(cb.error)
                    let op = out.region.buffer.contents().assumingMemoryBound(to: Float.self)
                    let actPtr = act16.region.buffer.contents().assumingMemoryBound(to: Float16.self)
                    let invPtr = invPerm.region.buffer.contents().assumingMemoryBound(to: Int32.self)
                    var maxErr: Float = 0, num: Double = 0, den: Double = 0
                    var worstMsg = ""
                    for t in 0..<rows {
                        var expected = [Float](repeating: 0, count: h)
                        for r in 0..<topK {
                            let p = t * topK + r, e = Int(idsVals[p]), sSlot = Int(invPtr[p])
                            let gpuAct = (0..<inter).map { Float(actPtr[sSlot * inter + $0]) }
                            for c in 0..<h {
                                let dv = Self.refA8Dot(x: gpuAct, xOff: 0, q: dnQ, qOff: (e * h + c) * inter,
                                                       sc: dnS, bi: dnB, sOff: (e * h + c) * kgI, k: inter, group: grp)
                                expected[c] += wtVals[p] * Float(Float16(dv))
                            }
                        }
                        for c in 0..<h {
                            let got = op[t * h + c]
                            let d = abs(got - expected[c])
                            let rel = d / max(1.0, abs(expected[c]))
                            if rel > maxErr { maxErr = rel; worstMsg = "t=\(t) c=\(c) got=\(got) ref=\(expected[c])" }
                            num += Double(d) * Double(d); den += Double(expected[c]) * Double(expected[c])
                        }
                    }
                    let relL2 = sqrt(num / max(den, 1e-12))
                    XCTAssertLessThan(relL2, 5e-3, "NAX W8A8 g=\(grp) T=\(rows) relL2=\(relL2) worst=(\(worstMsg))")
                    XCTAssertLessThan(maxErr, 5e-2, "NAX W8A8 g=\(grp) T=\(rows) maxRelErr=\(maxErr) worst=(\(worstMsg))")
                }
            }
        }
    }

    func testQWPackDequantW8A8RoundTrip() throws {
        let n = 16, k = 128, grp = 64, kg = k / grp
        let q = (0..<(n * k)).map { Int8(($0 * 37) % 255 - 127) }
        let sc = (0..<(n * kg)).map { Float16(0.01 + Float($0 % 7) * 0.002) }
        let bi = (0..<(n * kg)).map { Float16(Float($0 % 5) * 0.05 - 0.1) }
        let tBytes = (grp / 32) * 32 * 16 + 64
        var slab = Data(count: (n / 16) * kg * tBytes)
        slab.withUnsafeMutableBytes { raw in
            Self.packTile16(q: q, scale: sc, bias: bi, n: n, k: k, group: grp, into: raw.baseAddress!)
        }
        var pack = Data("QWP1".utf8)
        pack.append(contentsOf: withUnsafeBytes(of: UInt64(0).littleEndian) { Array($0) })
        let pad = (256 - pack.count) % 256
        pack.append(Data(count: pad))
        let off = pack.count
        pack.append(slab)
        let hdr = try JSONSerialization.data(withJSONObject: [
            "provenance": [:],
            "tensors": [
                "w": ["shape": [n, k], "hq4_off": off, "hq": ["bits": 8, "group": grp, "vq": "w8a8"]]
            ],
        ])
        let lenLE = withUnsafeBytes(of: UInt64(hdr.count).littleEndian) { Array($0) }
        pack.replaceSubrange(4..<12, with: lenLE)
        pack.append(hdr)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("w8a8_deq_\(UUID().uuidString).qwp")
        try pack.write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let opened = try QWQuant.Pack(url: url, descriptor: .qwen38_27b, skipIdentityCheck: true)
        let got = try opened.dequantQ4g("w")
        for r in 0..<n {
            for c in 0..<k {
                let g = c / grp
                let want = Float(q[r * k + c]) * Float(sc[r * kg + g]) + Float(bi[r * kg + g])
                XCTAssertEqual(got[r * k + c], want, accuracy: 1e-6)
            }
        }
    }

    func testW8A8KSplitEdgeCasesAndUnalignedM() throws {
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        try hal.prewarm(specs: QWGemmW4A8.requiredSpecs(group: 64, bits: 8, useNAX: hal.caps.isMetal4TensorCapable))
        _ = try hal.prepareW4A8Scratch(maxRows: 16, maxK: 320)
        hal.freezePipelines()
        let grp = 64, n = 80
        for k in [64, 192, 320] {
            let kg = k / grp, maxM = 147
            var seed: UInt64 = 0x88A8_0000 ^ UInt64(k)
            func next() -> UInt64 { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed }
            let q = (0..<(n * k)).map { _ in Int8(Int(next() % 255) - 127) }
            let sc = (0..<(n * kg)).map { _ in Float16(0.002 + Float(next() % 40) * 0.0001) }
            let bi = (0..<(n * kg)).map { _ in Float16(Float(Int(next() % 21) - 10) * 0.01) }
            let x16 = (0..<(maxM * k)).map { _ in Float16(Float(Int(next() % 1001) - 500) * 0.004) }
            let x32 = x16.map(Float.init)
            let wBank = try Self.makeBank(dev: hal.device, q: q, sc: sc, bi: bi, n: n, k: k, group: grp)
            let xT = try Self.makeTensor(hal.device, count: maxM * k, dtype: .f16)
            x16.withUnsafeBytes { raw in xT.region.buffer.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count) }
            let yT = try Self.makeTensor(hal.device, count: maxM * n, dtype: .f32)
            let scr = try XCTUnwrap(QWW4A8Scratch(device: hal.device, maxRows: maxM, maxK: k))
            XCTAssertEqual(scr.maxRows % 64, 0)
            for m in [1, 4, 8, 15, 67, 147] {
                let (cb, enc) = try XCTUnwrap(hal.begin())
                try QWGemmW4A8.encodeProjection(enc, hal: hal, weight: wBank, x: xT, y: yT, rows: m, scratch: scr)
                hal.end(cb, enc); cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
                let yp = yT.region.buffer.contents().assumingMemoryBound(to: Float.self)
                let useA16 = QWGemmW4A8.usesDirectA16(rows: m, n: n, k: k, useNAX: hal.caps.isMetal4TensorCapable)
                for r in 0..<m {
                    for c in 0..<n {
                        let ref = useA16
                            ? Self.refA16Dot(x: x32, xOff: r * k, q: q, qOff: c * k, sc: sc, bi: bi, sOff: c * kg, k: k, group: grp)
                            : Self.refA8Dot(x: x32, xOff: r * k, q: q, qOff: c * k, sc: sc, bi: bi, sOff: c * kg, k: k, group: grp)
                        XCTAssertEqual(yp[r * n + c], ref, accuracy: max(1e-4, abs(ref) * 5e-4), "k=\(k) m=\(m) r=\(r) c=\(c)")
                    }
                }
            }
        }
        XCTAssertEqual(hal.postFreezeMissCount, 0)
    }
}
