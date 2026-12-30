// QWGemmW4A8ParityTests.swift — Parity tests for Tile16_W4A8_G{64,128,256} GEMM, GEMV, SwiGLU, and GDN.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWLoad
import QWQuant
import XCTest

final class QWGemmW4A8ParityTests: XCTestCase {
    private static func tileBytes(group: Int) -> Int {
        (group / 32) * 32 * 8 + 64
    }

    private static func packTile16(
        q: [UInt8], scale: [Float16], offset: [Float16],
        n: Int, k: Int, group: Int, into dst: UnsafeMutableRawPointer
    ) {
        let tilesN = n / 16
        let subs = group / 32
        let qsBytes = subs * 32 * 8
        let tBytes = qsBytes + 64
        let kg = k / group
        for tn in 0..<tilesN {
            for g in 0..<kg {
                let tilePtr = dst.advanced(by: (tn * kg + g) * tBytes)
                let qsPtr = tilePtr.assumingMemoryBound(to: SIMD2<UInt32>.self)
                let sbPtr = tilePtr.advanced(by: qsBytes).assumingMemoryBound(to: UInt16.self)
                for r in 0..<16 {
                    let row = tn * 16 + r
                    sbPtr[r * 2 + 0] = scale[row * kg + g].bitPattern
                    sbPtr[r * 2 + 1] = offset[row * kg + g].bitPattern
                }
                for sub in 0..<subs {
                    for lane in 0..<32 {
                        let qid = lane >> 2
                        let fm = (qid & 4) | ((lane >> 1) & 3)
                        let fn = ((qid & 2) | (lane & 1)) * 4
                        var wx: UInt32 = 0
                        var wy: UInt32 = 0
                        let r0 = tn * 16 + fm
                        let r1 = r0 + 8
                        let kBase = g * group + sub * 32 + fn
                        for j in 0..<4 {
                            let b0Lo = UInt32(q[r0 * k + kBase + j] & 0xF)
                            let b0Hi = UInt32(q[r0 * k + kBase + 16 + j] & 0xF)
                            let b1Lo = UInt32(q[r1 * k + kBase + j] & 0xF)
                            let b1Hi = UInt32(q[r1 * k + kBase + 16 + j] & 0xF)
                            wx |= ((b0Lo | (b0Hi << 4)) << (j * 8))
                            wy |= ((b1Lo | (b1Hi << 4)) << (j * 8))
                        }
                        qsPtr[sub * 32 + lane] = SIMD2<UInt32>(wx, wy)
                    }
                }
            }
        }
    }

    private static func quantizePerGroupA8(
        x: [Float16], m: Int, k: Int, group: Int
    ) -> (xq: [Int8], xsc: [Float], xsum: [Float]) {
        let kg = k / group
        var xq = [Int8](repeating: 0, count: m * k)
        var xsc = [Float](repeating: 0, count: kg * m)
        var xsum = [Float](repeating: 0, count: kg * m)
        for row in 0..<m {
            for g in 0..<kg {
                var gmax: Float = 0
                for j in 0..<group {
                    let v = abs(Float(x[row * k + g * group + j]))
                    if v > gmax { gmax = v }
                }
                let sc = Float(Float16(max(gmax / 127.0, 5.96046448e-8)))
                let inv = 1.0 / sc
                let gmIdx = g * m + row
                xsc[gmIdx] = sc
                var s = 0
                for j in 0..<group {
                    let fv = Float(x[row * k + g * group + j]) * inv
                    let qv = Int8(min(127.0, max(-127.0, fv.rounded(.toNearestOrEven))))
                    xq[row * k + g * group + j] = qv
                    s += Int(qv)
                }
                xsum[gmIdx] = Float(s)
            }
        }
        return (xq, xsc, xsum)
    }

    private static func cpuW4A8Reference(
        q: [UInt8], scale: [Float16], offset: [Float16],
        x: [Float16], m: Int, n: Int, k: Int, group: Int, splitK2: Bool = false
    ) -> [Float] {
        let kg = k / group
        let qa = quantizePerGroupA8(x: x, m: m, k: k, group: group)
        var out = [Float](repeating: 0, count: m * n)
        let gMid = kg / 2
        for row in 0..<m {
            for col in 0..<n {
                var acc0: Float = 0
                var acc1: Float = 0
                for g in 0..<kg {
                    var isum = 0
                    for j in 0..<group {
                        let wv = Int(q[col * k + g * group + j])
                        let xv = Int(qa.xq[row * k + g * group + j])
                        isum += wv * xv
                    }
                    let gmIdx = g * m + row
                    let sw = Float(scale[col * kg + g])
                    let so = Float(offset[col * kg + g])
                    let grpDot = Float(isum).addingProduct(so, qa.xsum[gmIdx])
                    if splitK2 && g >= gMid {
                        acc1 = acc1.addingProduct(grpDot, sw * qa.xsc[gmIdx])
                    } else {
                        acc0 = acc0.addingProduct(grpDot, sw * qa.xsc[gmIdx])
                    }
                }
                out[row * n + col] = splitK2 ? (acc0 + acc1) : acc0
            }
        }
        return out
    }

    private static func makeFixture(
        m: Int, n: Int, k: Int, group: Int, seed: UInt64 = 0x51A8_2026_CAFE_BEEF, outlier: Bool = false
    ) -> (q: [UInt8], sc: [Float16], off: [Float16], x: [Float16]) {
        let kg = k / group
        var state = seed
        func next() -> UInt64 {
            state ^= state << 13; state ^= state >> 7; state ^= state << 17
            return state
        }
        var q = [UInt8](repeating: 0, count: n * k)
        var sc = [Float16](repeating: 0, count: n * kg)
        var off = [Float16](repeating: 0, count: n * kg)
        var x = [Float16](repeating: 0, count: m * k)
        for i in 0..<q.count { q[i] = UInt8(next() & 0xF) }
        for i in 0..<sc.count {
            sc[i] = Float16(Float(Int(next() % 400) + 10) * 0.0001)
            off[i] = Float16(-Float(Int(next() % 150)) * 0.1)
        }
        for i in 0..<x.count {
            let amp: Float = outlier ? 0.0002 : 0.003
            x[i] = Float16(Float(Int(next() % 2001) - 1000) * amp)
        }
        if outlier {
            for r in 0..<m { x[r * k] = Float16(20.0) }
        }
        return (q, sc, off, x)
    }

    private static func makeHalAndSimulatedM3() throws -> (nax: QWHal, m3: QWHal) {
        let prevSim = getenv("QW_SIMULATE_GPU_FAMILY").map { String(cString: $0) }
        let halNax = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        setenv("QW_SIMULATE_GPU_FAMILY", "apple9", 1)
        defer {
            if let prevSim { setenv("QW_SIMULATE_GPU_FAMILY", prevSim, 1) }
            else { unsetenv("QW_SIMULATE_GPU_FAMILY") }
        }
        let halM3 = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        return (halNax, halM3)
    }

    private static func cpuW4A16Reference(
        q: [UInt8], scale: [Float16], offset: [Float16],
        x: [Float], m: Int, n: Int, k: Int, group: Int
    ) -> [Float] {
        let kg = k / group
        var out = [Float](repeating: 0, count: m * n)
        for row in 0..<m {
            for col in 0..<n {
                var acc: Double = 0
                for g in 0..<kg {
                    var dot: Double = 0
                    var xsum: Double = 0
                    for j in 0..<group {
                        let xv = Double(x[row * k + g * group + j])
                        dot += Double(q[col * k + g * group + j]) * xv
                        xsum += xv
                    }
                    let sw = Double(Float(scale[col * kg + g]))
                    let so = Double(Float(offset[col * kg + g]))
                    acc += (dot + so * xsum) * sw
                }
                out[row * n + col] = Float(acc)
            }
        }
        return out
    }

    private static func bf16ToFloat(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }

    private static func floatToBF16(_ v: Float) -> UInt16 {
        let u = v.bitPattern
        if v.isNaN { return 0x7FC0 }
        let round = 0x7FFF &+ ((u >> 16) & 1)
        return UInt16((u &+ round) >> 16)
    }

    private static func copyHalfs(_ src: [Float16], into dst: UnsafeMutableRawPointer) {
        src.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            dst.copyMemory(from: base, byteCount: raw.count)
        }
    }

    func testProjectionZeroULPParityAcrossGroupsAndMetal3() throws {
        let (halNax, halM3) = try Self.makeHalAndSimulatedM3()
        let maxM = 67, n = 160, k = 512
        let arenaNax = try QWArena(hal: halNax, weights: 8 << 20, activations: 8 << 20, kv: 256, gdnStates: 256)
        let arenaM3 = try QWArena(hal: halM3, weights: 8 << 20, activations: 8 << 20, kv: 256, gdnStates: 256)
        var specs: [QWHalPipelineSpec] = []
        for grp in [64, 128, 256] {
            specs.append(contentsOf: QWGemmW4A8.requiredSpecs(group: grp, useNAX: halNax.caps.isMetal4TensorCapable))
        }
        try halNax.prewarm(specs: specs)
        _ = try halNax.prepareW4A8Scratch(maxRows: 64, maxK: k)
        halNax.freezePipelines()

        let xNax = try arenaNax.activationsRegion().allocate(QWTensorShape([maxM * k], .f16))
        let yNax16 = try arenaNax.activationsRegion().allocate(QWTensorShape([maxM * n], .f16))
        let yNax32 = try arenaNax.activationsRegion().allocate(QWTensorShape([maxM * n], .f32))
        let xM3 = try arenaM3.activationsRegion().allocate(QWTensorShape([maxM * k], .f16))
        let yM316 = try arenaM3.activationsRegion().allocate(QWTensorShape([maxM * n], .f16))

        for grp in [64, 128, 256] {
            let fix = Self.makeFixture(m: maxM, n: n, k: k, group: grp, outlier: (grp == 64))
            let wBytes = (n / 16) * (k / grp) * Self.tileBytes(group: grp)
            let wNaxT = try arenaNax.weightsRegion().allocate(QWTensorShape([wBytes / 2], .f16))
            let wM3T = try arenaM3.weightsRegion().allocate(QWTensorShape([wBytes / 2], .f16))
            Self.packTile16(q: fix.q, scale: fix.sc, offset: fix.off, n: n, k: k, group: grp, into: arenaNax.cpuPointer(of: wNaxT))
            Self.packTile16(q: fix.q, scale: fix.sc, offset: fix.off, n: n, k: k, group: grp, into: arenaM3.cpuPointer(of: wM3T))
            let kind = QWWeightView.ContainerKind.w4a8Swiz(group: grp, rotated: false)
            let wNax = try XCTUnwrap(QWWeightView(blocks: wNaxT, n: n, k: k, containerKind: kind))
            let wM3 = try XCTUnwrap(QWWeightView(blocks: wM3T, n: n, k: k, containerKind: kind))
            Self.copyHalfs(fix.x, into: arenaNax.cpuPointer(of: xNax))
            Self.copyHalfs(fix.x, into: arenaM3.cpuPointer(of: xM3))

            for m in [1, 7, 16, 33, maxM] {
                let naxDirectA16 = QWGemmW4A8.usesDirectA16(rows: m, n: n, k: k, useNAX: halNax.caps.isMetal4TensorCapable)
                let m3DirectA16 = QWGemmW4A8.usesDirectA16(rows: m, n: n, k: k, useNAX: false)
                let wantA16 = (naxDirectA16 || m3DirectA16)
                    ? Self.cpuW4A16Reference(q: fix.q, scale: fix.sc, offset: fix.off, x: fix.x.map(Float.init), m: m, n: n, k: k, group: grp)
                    : []
                let wantA8 = (!naxDirectA16 || !m3DirectA16)
                    ? Self.cpuW4A8Reference(q: fix.q, scale: fix.sc, offset: fix.off, x: fix.x, m: m, n: n, k: k, group: grp)
                    : []
                let isNax = halNax.caps.isMetal4TensorCapable
                let nTiles = (n + 63) / 64
                let bm = QWGemm.selectDenseNAXBm(rows: m, nTiles: nTiles, caps: halNax.caps)
                let useWK2 = isNax && !naxDirectA16 && bm == 16 && ((k / grp) % 2 == 0)
                    && (nTiles < max(1, halNax.caps.gpuCores) * 3 || k >= 16384)
                let wantWK2Full = (isNax && !naxDirectA16 && ((k / grp) % 2 == 0) && (nTiles < max(1, halNax.caps.gpuCores) * 3 || k >= 16384))
                    ? Self.cpuW4A8Reference(q: fix.q, scale: fix.sc, offset: fix.off, x: fix.x, m: m, n: n, k: k, group: grp, splitK2: true)
                    : wantA8
                let wantWK2 = useWK2 ? wantWK2Full : wantA8
                let tailWK2 = isNax && (m > 64 && QWGemm.selectDenseNAXBm(rows: m - 64, nTiles: nTiles, caps: halNax.caps) == 16)
                let (cb1, enc1) = try XCTUnwrap(halNax.begin())
                try QWGemmW4A8.encodeProjection(enc1, hal: halNax, weight: wNax, x: xNax, y: yNax16, rows: m)
                try QWGemmW4A8.encodeProjection(enc1, hal: halNax, weight: wNax, x: xNax, y: yNax32, rows: m)
                halNax.end(cb1, enc1); cb1.waitUntilCompleted()
                XCTAssertNil(cb1.error)

                let (cb2, enc2) = try XCTUnwrap(halM3.begin())
                try QWGemmW4A8.encodeProjection(enc2, hal: halM3, weight: wM3, x: xM3, y: yM316, rows: m)
                halM3.end(cb2, enc2); cb2.waitUntilCompleted()
                XCTAssertNil(cb2.error)

                let pNax16 = arenaNax.cpuPointer(of: yNax16).assumingMemoryBound(to: UInt16.self)
                let pNax32 = arenaNax.cpuPointer(of: yNax32).assumingMemoryBound(to: UInt32.self)
                let pM316 = arenaM3.cpuPointer(of: yM316).assumingMemoryBound(to: UInt16.self)
                for idx in 0..<(m * n) {
                    let naxF32 = Float(bitPattern: pNax32[idx])
                    let naxF16 = Float(Float16(bitPattern: pNax16[idx]))
                    let m3F16 = Float(Float16(bitPattern: pM316[idx]))
                    if naxDirectA16 {
                        let ref = wantA16[idx]
                        XCTAssertEqual(naxF32, ref, accuracy: max(1e-4, abs(ref) * 1e-4), "A16 NAX f32 g=\(grp) m=\(m) idx=\(idx)")
                        XCTAssertEqual(naxF16, Float(Float16(ref)), accuracy: max(1e-3, abs(ref) * 2e-3), "A16 NAX f16 g=\(grp) m=\(m) idx=\(idx)")
                    } else {
                        let expectedNax = (tailWK2 && idx >= 64 * n) ? wantWK2Full[idx] : wantWK2[idx]
                        XCTAssertEqual(pNax16[idx], Float16(expectedNax).bitPattern, "NAX f16 g=\(grp) m=\(m) idx=\(idx) naxF32=\(naxF32) want=\(expectedNax)")
                        XCTAssertEqual(pNax32[idx], expectedNax.bitPattern, "NAX f32 g=\(grp) m=\(m) idx=\(idx)")
                    }
                    if m3DirectA16 {
                        if naxDirectA16 {
                            XCTAssertEqual(m3F16, naxF16, "A16 M3==NAX f16 g=\(grp) m=\(m) idx=\(idx)")
                        } else {
                            let ref = wantA16[idx]
                            XCTAssertEqual(m3F16, Float(Float16(ref)), accuracy: max(1e-3, abs(ref) * 2e-3), "A16 M3 f16 g=\(grp) m=\(m) idx=\(idx)")
                        }
                    } else {
                        XCTAssertEqual(pM316[idx], Float16(wantA8[idx]).bitPattern, "M3 f16 g=\(grp) m=\(m) idx=\(idx)")
                    }
                }
            }
        }
        XCTAssertEqual(halNax.postFreezeMissCount, 0)
    }

    func testDirectA16F32InAndBF16OutParity() throws {
        let (halNax, halM3) = try Self.makeHalAndSimulatedM3()
        let n = 64, k = 256, maxM = 17
        let arenaNax = try QWArena(hal: halNax, weights: 8 << 20, activations: 8 << 20, kv: 256, gdnStates: 256)
        let arenaM3 = try QWArena(hal: halM3, weights: 8 << 20, activations: 8 << 20, kv: 256, gdnStates: 256)
        var specs: [QWHalPipelineSpec] = []
        for grp in [64, 128, 256] {
            specs.append(contentsOf: QWGemmW4A8.requiredSpecs(group: grp, useNAX: halNax.caps.isMetal4TensorCapable))
        }
        try halNax.prewarm(specs: specs)
        let scrNax = try halNax.prepareW4A8Scratch(maxRows: maxM, maxK: k)
        halNax.freezePipelines()

        let xF32 = try arenaNax.activationsRegion().allocate(QWTensorShape([maxM * k], .f32))
        let yBF16 = try arenaNax.activationsRegion().allocate(QWTensorShape([maxM * n], .bf16))
        let yF32 = try arenaNax.activationsRegion().allocate(QWTensorShape([maxM * n], .f32))
        let xM3 = try arenaM3.activationsRegion().allocate(QWTensorShape([k], .f32))
        let yM3BF16 = try arenaM3.activationsRegion().allocate(QWTensorShape([n], .bf16))

        for grp in [64, 128, 256] {
            let fix = Self.makeFixture(m: maxM, n: n, k: k, group: grp, seed: 0xA160_0000 ^ UInt64(grp), outlier: true)
            let xVals = (0..<(maxM * k)).map { i in Float(fix.x[i]) * (i % k == 0 ? 1.5 : 1.0) }
            let wBytes = (n / 16) * (k / grp) * Self.tileBytes(group: grp)
            let wNaxT = try arenaNax.weightsRegion().allocate(QWTensorShape([wBytes / 2], .f16))
            let wM3T = try arenaM3.weightsRegion().allocate(QWTensorShape([wBytes / 2], .f16))
            Self.packTile16(q: fix.q, scale: fix.sc, offset: fix.off, n: n, k: k, group: grp, into: arenaNax.cpuPointer(of: wNaxT))
            Self.packTile16(q: fix.q, scale: fix.sc, offset: fix.off, n: n, k: k, group: grp, into: arenaM3.cpuPointer(of: wM3T))
            let wNax = try XCTUnwrap(QWWeightView(blocks: wNaxT, n: n, k: k, containerKind: .w4a8Swiz(group: grp, rotated: false)))
            let wM3 = try XCTUnwrap(QWWeightView(blocks: wM3T, n: n, k: k, containerKind: .w4a8Swiz(group: grp, rotated: false)))
            xVals.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                arenaNax.cpuPointer(of: xF32).copyMemory(from: base, byteCount: raw.count)
                arenaM3.cpuPointer(of: xM3).copyMemory(from: base, byteCount: k * 4)
            }
            let scrPtr = scrNax.buffer.contents().advanced(by: scrNax.xqOffset)
            memset(scrPtr, 0x5A, k)

            let (cb1, e1) = try XCTUnwrap(halNax.begin())
            try QWGemmW4A8.encodeProjection(e1, hal: halNax, weight: wNax, x: xF32, y: yBF16, rows: 1)
            try QWGemmW4A8.encodeProjection(e1, hal: halNax, weight: wNax, x: xF32, y: yF32, rows: 1, skipQuantA8: true)
            halNax.end(cb1, e1); cb1.waitUntilCompleted()
            XCTAssertNil(cb1.error)
            let sentinels = UnsafeBufferPointer(start: scrPtr.assumingMemoryBound(to: UInt8.self), count: k)
            XCTAssertTrue(sentinels.allSatisfy { $0 == 0x5A }, "M=1 direct A16 must bypass qwg_quant_a8")

            let (cb2, e2) = try XCTUnwrap(halM3.begin())
            try QWGemmW4A8.encodeProjection(e2, hal: halM3, weight: wM3, x: xM3, y: yM3BF16, rows: 1)
            halM3.end(cb2, e2); cb2.waitUntilCompleted()
            XCTAssertNil(cb2.error)

            let ref1 = Self.cpuW4A16Reference(q: fix.q, scale: fix.sc, offset: fix.off, x: xVals, m: 1, n: n, k: k, group: grp)
            let pBF = arenaNax.cpuPointer(of: yBF16).assumingMemoryBound(to: UInt16.self)
            let pF32 = arenaNax.cpuPointer(of: yF32).assumingMemoryBound(to: Float.self)
            let pM3BF = arenaM3.cpuPointer(of: yM3BF16).assumingMemoryBound(to: UInt16.self)
            for c in 0..<n {
                let ref = ref1[c]
                XCTAssertEqual(pF32[c], ref, accuracy: max(1e-4, abs(ref) * 1e-4), "A16 f32in->f32 g=\(grp) c=\(c)")
                XCTAssertEqual(pBF[c], Self.floatToBF16(pF32[c]), "A16 bf16 RNE g=\(grp) c=\(c)")
                XCTAssertEqual(pM3BF[c], pBF[c], "A16 M3==NAX bf16 g=\(grp) c=\(c)")
            }

            let (cb3, e3) = try XCTUnwrap(halNax.begin())
            try QWGemmW4A8.encodeProjection(e3, hal: halNax, weight: wNax, x: xF32, y: yBF16, rows: maxM)
            try QWGemmW4A8.encodeProjection(e3, hal: halNax, weight: wNax, x: xF32, y: yF32, rows: maxM)
            halNax.end(cb3, e3); cb3.waitUntilCompleted()
            XCTAssertNil(cb3.error)
            for idx in 0..<(maxM * n) {
                XCTAssertEqual(pBF[idx], Self.floatToBF16(pF32[idx]), "NAX bf16 RNE m=\(maxM) g=\(grp) idx=\(idx)")
            }
        }
        XCTAssertEqual(halNax.postFreezeMissCount, 0)
    }

    func testSwiGLUAndPlaneLayoutRoundTrip() throws {
        for (grp, grpBytes) in [(64, 36), (128, 68), (256, 132)] {
            let entry = QWQTensorEntry(shape: [128, 512], hq4Off: 0, hq: QWHQFormat(bits: 4, group: grp, vq: "w4a8"))
            XCTAssertTrue(entry.isW4A8)
            XCTAssertFalse(entry.isRotatedHQ)
            XCTAssertEqual(PlaneLayout.hq4.byteCount(entry), 128 * (512 / grp) * grpBytes)
            XCTAssertEqual(QWCheckpointTensorLoader.containerKind(from: entry), .w4a8Swiz(group: grp, rotated: false))
            let badEntry = QWQTensorEntry(shape: [120, 512], hq4Off: 0, hq: QWHQFormat(bits: 4, group: grp, vq: "w4a8"))
            XCTAssertNil(PlaneLayout.hq4.byteCount(badEntry))
            let eBytes = 64 * (512 / grp) * grpBytes
            let expEntry = QWQTensorEntry(
                shape: [4, 64, 512], hq4Off: 0, experts: 4, eHq4: eBytes,
                hq: QWHQFormat(bits: 4, group: grp, vq: "w4a8"))
            XCTAssertEqual(PlaneLayout.hq4.byteCount(expEntry), 4 * eBytes)
            XCTAssertEqual(QWCheckpointTensorLoader.containerKind(from: expEntry), .w4a8Swiz(group: grp, rotated: false))
        }

        let (halNax, halM3) = try Self.makeHalAndSimulatedM3()
        let m = 19, inter = 64, k = 512
        let arenaNax = try QWArena(hal: halNax, weights: 8 << 20, activations: 4 << 20, kv: 256, gdnStates: 256)
        let arenaM3 = try QWArena(hal: halM3, weights: 8 << 20, activations: 4 << 20, kv: 256, gdnStates: 256)
        let xNax = try arenaNax.activationsRegion().allocate(QWTensorShape([m * k], .f16))
        let outNax = try arenaNax.activationsRegion().allocate(QWTensorShape([m * inter], .f16))
        let xM3 = try arenaM3.activationsRegion().allocate(QWTensorShape([m * k], .f16))
        let outM3 = try arenaM3.activationsRegion().allocate(QWTensorShape([m * inter], .f16))

        for grp in [64, 128, 256] {
            let fix = Self.makeFixture(m: m, n: 2 * inter, k: k, group: grp)
            let wBytes = ((2 * inter) / 16) * (k / grp) * Self.tileBytes(group: grp)
            let wNaxT = try arenaNax.weightsRegion().allocate(QWTensorShape([wBytes / 2], .f16))
            let wM3T = try arenaM3.weightsRegion().allocate(QWTensorShape([wBytes / 2], .f16))
            Self.packTile16(q: fix.q, scale: fix.sc, offset: fix.off, n: 2 * inter, k: k, group: grp, into: arenaNax.cpuPointer(of: wNaxT))
            Self.packTile16(q: fix.q, scale: fix.sc, offset: fix.off, n: 2 * inter, k: k, group: grp, into: arenaM3.cpuPointer(of: wM3T))
            let kind = QWWeightView.ContainerKind.w4a8Swiz(group: grp, rotated: false)
            let wNax = try XCTUnwrap(QWWeightView(blocks: wNaxT, n: 2 * inter, k: k, containerKind: kind))
            let wM3 = try XCTUnwrap(QWWeightView(blocks: wM3T, n: 2 * inter, k: k, containerKind: kind))
            Self.copyHalfs(fix.x, into: arenaNax.cpuPointer(of: xNax))
            Self.copyHalfs(fix.x, into: arenaM3.cpuPointer(of: xM3))

            for testM in [1, 16, m] {
                let (cb1, e1) = try XCTUnwrap(halNax.begin())
                try QWGemmW4A8.encodeSwiGLU(e1, hal: halNax, weight: wNax, x: xNax, out16: outNax, rows: testM, intermediate: inter)
                halNax.end(cb1, e1); cb1.waitUntilCompleted()
                let (cb2, e2) = try XCTUnwrap(halM3.begin())
                try QWGemmW4A8.encodeSwiGLU(e2, hal: halM3, weight: wM3, x: xM3, out16: outM3, rows: testM, intermediate: inter)
                halM3.end(cb2, e2); cb2.waitUntilCompleted()

                let p1 = arenaNax.cpuPointer(of: outNax).assumingMemoryBound(to: Float16.self)
                let p2 = arenaM3.cpuPointer(of: outM3).assumingMemoryBound(to: Float16.self)
                for idx in 0..<(testM * inter) {
                    XCTAssertEqual(Float(p1[idx]), Float(p2[idx]), accuracy: 1e-3, "SwiGLU g=\(grp) m=\(testM) idx=\(idx)")
                }
            }
        }
    }

    func testGdnInProjDecodeAndPrefillParity() throws {
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 8 << 20, kv: 256, gdnStates: 256)
        let qkvC = 64, zC = 64, vHeads = 16, abCols = 2 * vHeads
        let aRow0 = qkvC + zC, totalN = aRow0 + abCols, k = 256, maxM = 4

        let xT = try arena.activationsRegion().allocate(QWTensorShape([maxM * k], .f16))
        let y16 = try arena.activationsRegion().allocate(QWTensorShape([maxM * totalN], .f16))
        let y32 = try arena.activationsRegion().allocate(QWTensorShape([maxM * totalN], .f32))
        let qkv16 = try arena.activationsRegion().allocate(QWTensorShape([maxM * qkvC], .f16))
        let z16 = try arena.activationsRegion().allocate(QWTensorShape([maxM * zC], .f16))
        let abOut32 = try arena.activationsRegion().allocate(QWTensorShape([maxM * abCols], .f32))
        let aLogT = try arena.weightsRegion().allocate(QWTensorShape([vHeads], .f32))
        let dtBiasT = try arena.weightsRegion().allocate(QWTensorShape([vHeads], .f32))
        let betasT = try arena.activationsRegion().allocate(QWTensorShape([maxM * abCols], .f32))
        let glogT = try arena.activationsRegion().allocate(QWTensorShape([maxM * vHeads], .f32))

        let pALog = arena.cpuPointer(of: aLogT).assumingMemoryBound(to: Float.self)
        let pDt = arena.cpuPointer(of: dtBiasT).assumingMemoryBound(to: Float.self)
        for h in 0..<vHeads {
            pALog[h] = -1.5 + Float(h) * 0.1
            pDt[h] = -0.3 + Float(h) * 0.05
        }

        for grp in [64, 128] {
            let fix = Self.makeFixture(m: maxM, n: totalN, k: k, group: grp, seed: 0x1234_5678_9ABC_DEF0)
            let wBytes = (totalN / 16) * (k / grp) * Self.tileBytes(group: grp)
            let wT = try arena.weightsRegion().allocate(QWTensorShape([wBytes / 2], .f16))
            Self.packTile16(q: fix.q, scale: fix.sc, offset: fix.off, n: totalN, k: k, group: grp, into: arena.cpuPointer(of: wT))
            let w = try XCTUnwrap(QWWeightView(blocks: wT, n: totalN, k: k, containerKind: .w4a8Swiz(group: grp, rotated: false)))
            Self.copyHalfs(fix.x, into: arena.cpuPointer(of: xT))
            let ref = Self.cpuW4A8Reference(q: fix.q, scale: fix.sc, offset: fix.off, x: fix.x, m: maxM, n: totalN, k: k, group: grp)
            let refDecodeAll = Self.cpuW4A16Reference(q: fix.q, scale: fix.sc, offset: fix.off, x: fix.x.map(Float.init), m: maxM, n: totalN, k: k, group: grp)
            let refDecode1 = refDecodeAll
            let refDecodeM = (maxM <= QWGemmW4A8.directA16MaxRows(useNAX: hal.caps.isMetal4TensorCapable)) ? refDecodeAll : ref
            let scr = try hal.prepareW4A8Scratch(maxRows: maxM, maxK: k)
            let scrPtr = scr.buffer.contents().advanced(by: scr.xqOffset)
            memset(scrPtr, 0x5A, k)

            let (cb1, e1) = try XCTUnwrap(hal.begin())
            try QWGemmW4A8.encodeGdnInProjDecode(
                e1, hal: hal, weight: w, x: xT, y16: y16, y32: y32,
                aLog: aLogT, dtBias: dtBiasT, betas: betasT, glog: glogT,
                rows: 1, totalN: totalN, aRow0: aRow0, vHeads: vHeads, packedControls: false)
            hal.end(cb1, e1); cb1.waitUntilCompleted()
            XCTAssertNil(cb1.error)
            let sentinels = UnsafeBufferPointer(start: scrPtr.assumingMemoryBound(to: UInt8.self), count: k)
            XCTAssertTrue(sentinels.allSatisfy { $0 == 0x5A }, "GDN M=1 decode must bypass qwg_quant_a8")

            let pB = arena.cpuPointer(of: betasT).assumingMemoryBound(to: Float.self)
            let pG = arena.cpuPointer(of: glogT).assumingMemoryBound(to: Float.self)
            let pY32 = arena.cpuPointer(of: y32).assumingMemoryBound(to: Float.self)
            for h in 0..<vHeads {
                let va = refDecode1[aRow0 + h], vb = refDecode1[aRow0 + vHeads + h]
                let spIn = va + pDt[h]
                let sp = spIn > 20.0 ? spIn : log(1.0 + exp(spIn))
                XCTAssertEqual(pY32[aRow0 + h], va, accuracy: 1e-4)
                XCTAssertEqual(pG[h], -exp(pALog[h]) * sp, accuracy: 1e-4)
                XCTAssertEqual(pB[h], 1.0 / (1.0 + exp(-vb)), accuracy: 1e-4)
            }

            let (cb2, e2) = try XCTUnwrap(hal.begin())
            try QWGemmW4A8.encodeGdnInProjDecode(
                e2, hal: hal, weight: w, x: xT, y16: y16,
                aLog: aLogT, dtBias: dtBiasT, betas: betasT, glog: betasT,
                rows: maxM, totalN: totalN, aRow0: aRow0, vHeads: vHeads, packedControls: true)
            try QWGemmW4A8.encodeGdnInProjPrefill(
                e2, hal: hal, weight: w, x: xT, qkv16: qkv16, z16: z16, y32: abOut32,
                rows: maxM, totalN: totalN, qkvChannels: qkvC, zChannels: zC)
            hal.end(cb2, e2); cb2.waitUntilCompleted()
            XCTAssertNil(cb2.error)

            let pAb = arena.cpuPointer(of: abOut32).assumingMemoryBound(to: Float.self)
            let pQkv = arena.cpuPointer(of: qkv16).assumingMemoryBound(to: UInt16.self)
            for r in 0..<maxM {
                for c in 0..<qkvC {
                    XCTAssertEqual(pQkv[r * qkvC + c], Float16(ref[r * totalN + c]).bitPattern)
                }
                for c in 0..<abCols {
                    XCTAssertEqual(pAb[r * abCols + c], ref[r * totalN + aRow0 + c], accuracy: 1e-5)
                }
                for h in 0..<vHeads {
                    let va = refDecodeM[r * totalN + aRow0 + h], vb = refDecodeM[r * totalN + aRow0 + vHeads + h]
                    let spIn = va + pDt[h]
                    let sp = spIn > 20.0 ? spIn : log(1.0 + exp(spIn))
                    XCTAssertEqual(pB[r * abCols + h], 1.0 / (1.0 + exp(-vb)), accuracy: 1e-4)
                    XCTAssertEqual(pB[r * abCols + vHeads + h], -exp(pALog[h]) * sp, accuracy: 1e-4)
                }
            }
        }
    }

    func testKSplitEdgeCasesAndUnalignedM() throws {
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        try hal.prewarm(specs: QWGemmW4A8.requiredSpecs(group: 64, useNAX: hal.caps.isMetal4TensorCapable))
        _ = try hal.prepareW4A8Scratch(maxRows: 16, maxK: 320)
        hal.freezePipelines()
        let grp = 64, n = 80
        let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 8 << 20, kv: 256, gdnStates: 256)
        for k in [64, 192, 320] {
            let maxM = 147
            let fix = Self.makeFixture(m: maxM, n: n, k: k, group: grp, seed: 0x45A1_0000 ^ UInt64(k))
            let wBytes = (n / 16) * (k / grp) * Self.tileBytes(group: grp)
            let wT = try arena.weightsRegion().allocate(QWTensorShape([wBytes / 2], .f16))
            Self.packTile16(q: fix.q, scale: fix.sc, offset: fix.off, n: n, k: k, group: grp, into: arena.cpuPointer(of: wT))
            let w = try XCTUnwrap(QWWeightView(blocks: wT, n: n, k: k, containerKind: .w4a8Swiz(group: grp, rotated: false)))
            let xT = try arena.activationsRegion().allocate(QWTensorShape([maxM * k], .f16))
            Self.copyHalfs(fix.x, into: arena.cpuPointer(of: xT))
            let yT = try arena.activationsRegion().allocate(QWTensorShape([maxM * n], .f32))
            let scr = try XCTUnwrap(QWW4A8Scratch(device: hal.device, maxRows: maxM, maxK: k))
            XCTAssertEqual(scr.maxRows % 64, 0)
            for m in [1, 4, 8, 15, 67, 147] {
                let (cb, enc) = try XCTUnwrap(hal.begin())
                try QWGemmW4A8.encodeProjection(enc, hal: hal, weight: w, x: xT, y: yT, rows: m, scratch: scr)
                hal.end(cb, enc); cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
                let pY = arena.cpuPointer(of: yT).assumingMemoryBound(to: Float.self)
                let useA16 = QWGemmW4A8.usesDirectA16(rows: m, n: n, k: k, useNAX: hal.caps.isMetal4TensorCapable)
                let want = useA16
                    ? Self.cpuW4A16Reference(q: fix.q, scale: fix.sc, offset: fix.off, x: fix.x.map(Float.init), m: m, n: n, k: k, group: grp)
                    : Self.cpuW4A8Reference(q: fix.q, scale: fix.sc, offset: fix.off, x: fix.x, m: m, n: n, k: k, group: grp)
                for idx in 0..<(m * n) {
                    let ref = want[idx]
                    XCTAssertEqual(pY[idx], ref, accuracy: max(1e-4, abs(ref) * 1e-4), "k=\(k) m=\(m) idx=\(idx)")
                }
            }
        }
        XCTAssertEqual(hal.postFreezeMissCount, 0)
    }

    func testVerifyBatchSizeInvarianceM2ToM8() throws {
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable, "Metal 4 NAX required for M=2..8 invariance gate")
        let arena = try QWArena(hal: hal, weights: 16 << 20, activations: 8 << 20, kv: 256, gdnStates: 256)
        let maxM = 8
        let grp = 64
        for (n, k) in [(256, 320), (1024, 320), (1024, 1024), (2048, 1024)] {
            let fix = Self.makeFixture(m: maxM, n: n, k: k, group: grp, seed: UInt64(n * 31 + k))
            let wBytes = (n / 16) * (k / grp) * Self.tileBytes(group: grp)
            let wT = try arena.weightsRegion().allocate(QWTensorShape([wBytes / 2], .f16))
            Self.packTile16(q: fix.q, scale: fix.sc, offset: fix.off, n: n, k: k, group: grp, into: arena.cpuPointer(of: wT))
            let w = try XCTUnwrap(QWWeightView(blocks: wT, n: n, k: k, containerKind: .w4a8Swiz(group: grp, rotated: false)))
            let xT = try arena.activationsRegion().allocate(QWTensorShape([maxM * k], .f16))
            Self.copyHalfs(fix.x, into: arena.cpuPointer(of: xT))
            let yT = try arena.activationsRegion().allocate(QWTensorShape([maxM * n], .f32))
            let scr = try XCTUnwrap(QWW4A8Scratch(device: hal.device, maxRows: maxM, maxK: k))
            var refBits: [UInt32] = []
            for m in [2, 3, 4, 5, 6, 8] {
                let (cb, enc) = try XCTUnwrap(hal.begin())
                try QWGemmW4A8.encodeProjection(enc, hal: hal, weight: w, x: xT, y: yT, rows: m, scratch: scr)
                hal.end(cb, enc); cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
                let pY = arena.cpuPointer(of: yT).assumingMemoryBound(to: Float.self)
                let curBits = (0..<(2 * n)).map { pY[$0].bitPattern }
                if refBits.isEmpty {
                    refBits = curBits
                } else {
                    XCTAssertEqual(curBits, refBits, "M=\(m) diverged from M=2 at (n=\(n), k=\(k))")
                }
            }
        }
        // Verify HQ4_G32 f32_v4_am is 0-ULP invariant across M=2..8 on Metal 4 (rowBucket 4 vs 8).
        do {
            let n = 128, k = 256, slots = QWGemm.blockArgmaxSlots(n)
            let wBuf = try arena.weightsRegion().allocate(QWTensorShape([n * (k / 32) * 10], .f16))
            let wPtr = arena.cpuPointer(of: wBuf).assumingMemoryBound(to: UInt8.self)
            var seed: UInt32 = 0x1234_5678
            for b in 0..<(n * (k / 32)) {
                let off = b * 20
                let sc = Float16(0.04 * Float(1 + (b % 4))).bitPattern
                let bi = Float16(-0.30 * Float(1 + (b % 3))).bitPattern
                wPtr[off] = UInt8(sc & 0xFF); wPtr[off + 1] = UInt8(sc >> 8)
                wPtr[off + 2] = UInt8(bi & 0xFF); wPtr[off + 3] = UInt8(bi >> 8)
                for j in 4..<20 { seed = seed &* 1664525 &+ 1013904223; wPtr[off + j] = UInt8((seed >> 16) & 0xFF) }
            }
            let hq4 = try XCTUnwrap(QWWeightView(blocks: wBuf, n: n, k: k, containerKind: .incumbentHQ4G32))
            let x32 = try arena.activationsRegion().allocate(QWTensorShape([maxM * k], .f32))
            let y32 = try arena.activationsRegion().allocate(QWTensorShape([maxM * n], .f32))
            let kHi = try arena.activationsRegion().allocate(QWTensorShape([maxM * slots], .i32))
            let kLo = try arena.activationsRegion().allocate(QWTensorShape([maxM * slots], .i32))
            let xPtr = arena.cpuPointer(of: x32).assumingMemoryBound(to: Float.self)
            for i in 0..<(maxM * k) { xPtr[i] = sin(Float(i % k) * 0.07) * 0.4 }
            var row0Ref: [UInt32] = []
            for m in [2, 3, 4, 5, 6, 8] {
                let (cb, enc) = try XCTUnwrap(hal.begin())
                try QWGemm.encodeHQ4F32V4Argmax(enc, hal: hal, weight: hq4, x: x32, y: y32,
                                                 keysHi: kHi, keysLo: kLo, rows: m, writeLogits: true)
                hal.end(cb, enc); cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
                let yPtr = arena.cpuPointer(of: y32).assumingMemoryBound(to: Float.self)
                let r0 = (0..<n).map { yPtr[$0].bitPattern }
                let rLast = (0..<n).map { yPtr[(m - 1) * n + $0].bitPattern }
                if row0Ref.isEmpty { row0Ref = r0 }
                XCTAssertEqual(r0, row0Ref, "HQ4_G32 v4_am row 0 diverged at M=\(m)")
                XCTAssertEqual(rLast, row0Ref, "HQ4_G32 v4_am last row diverged at M=\(m)")
            }
        }
    }
}
