// QWHeadW4A8Tests.swift — Greedy and batched softcap LM-head parity tests for W4A8_G{64,128,256}.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWQuant
import XCTest

final class QWHeadW4A8Tests: XCTestCase {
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

    private func verifyGroup(_ grp: Int) throws {
        let geom = QWModelGeometry.qwen38_27b
        let k = geom.hidden
        let vocabN = 320
        let maxM = 16
        let logitScale: Float = 0.19611613
        let softcap: Float = 20.0

        let hal = try QWHal(geometry: geom, weightBasis: .standard)
        let arena = try QWArena(hal: hal, weights: 12 << 20, activations: 16 << 20, kv: 256, gdnStates: 256)
        let kg = k / grp
        var q = [UInt8](repeating: 0, count: vocabN * k)
        var sc = [Float16](repeating: 0, count: vocabN * kg)
        var off = [Float16](repeating: 0, count: vocabN * kg)
        var x = [Float16](repeating: 0, count: maxM * k)
        var st: UInt64 = 0x900D_F00D_1234_5678 ^ UInt64(grp)
        func next() -> UInt64 { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st }
        for i in 0..<q.count { q[i] = UInt8(next() & 0xF) }
        for i in 0..<sc.count {
            sc[i] = Float16(Float(Int(next() % 300) + 10) * 0.0001)
            off[i] = Float16(-Float(Int(next() % 140)) * 0.1)
        }
        for i in 0..<x.count { x[i] = Float16(Float(Int(next() % 2001) - 1000) * 0.003) }

        let tBytes = (grp / 32) * 32 * 8 + 64
        let wBytes = (vocabN / 16) * kg * tBytes
        let wT = try arena.weightsRegion().allocate(QWTensorShape([wBytes / 2], .f16))
        Self.packTile16(q: q, scale: sc, offset: off, n: vocabN, k: k, group: grp, into: arena.cpuPointer(of: wT))
        let w = try XCTUnwrap(QWHeadWeight(blocks: wT, n: vocabN, k: k, containerKind: .w4a8Swiz(group: grp, rotated: false)))
        XCTAssertTrue(QWHead.supportsStage1SoftcapArgmax(.q4g(w)))

        let head = try QWHead(hal: hal, geometry: geom)
        let kind = QWHeadPipelineKind.from(headStorage: .q4g(w), headAQ4: false)
        var specs = QWHead.requiredStandardSpecs(kind: kind, geometry: geom, includeM16: true, includeVariational: false)
        specs.append(contentsOf: QWGemmW4A8.requiredSpecs(group: grp, useNAX: hal.caps.isMetal4TensorCapable))
        try hal.prewarm(specs: specs)
        _ = try hal.prepareW4A8Scratch(maxRows: maxM, maxK: k)
        hal.freezePipelines()

        let xT = try arena.activationsRegion().allocate(QWTensorShape([maxM * k], .f16))
        x.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            arena.cpuPointer(of: xT).copyMemory(from: base, byteCount: raw.count)
        }
        let yFull = try arena.activationsRegion().allocate(QWTensorShape([maxM * vocabN], .f32))
        let yRow0 = try arena.activationsRegion().allocate(QWTensorShape([vocabN], .f32))
        let slots = QWGemmW4A8.headArgmaxSlots(vocabN: vocabN, rows: 1, useNAX: hal.caps.isMetal4TensorCapable)
        XCTAssertEqual(slots, (vocabN + 63) / 64)
        let keysHi = try arena.activationsRegion().allocate(QWTensorShape([maxM * slots], .i32))
        let keysLo = try arena.activationsRegion().allocate(QWTensorShape([maxM * slots], .i32))
        let tok1 = try arena.activationsRegion().allocate(QWTensorShape([1], .i32))
        let tok16 = try arena.activationsRegion().allocate(QWTensorShape([maxM], .i32))
        let scr = try hal.prepareW4A8Scratch(maxRows: maxM, maxK: k)
        let scrPtr = scr.buffer.contents().advanced(by: scr.xqOffset)
        memset(scrPtr, 0x5A, k)

        let x0 = xT.slice(byteOffset: 0, count: k, dtype: .f16)
        let (cb0, enc0) = try XCTUnwrap(hal.begin())
        try head.encodeGreedyQ4g(
            enc0, x: x0, w: w, y: yRow0, keysHi: keysHi, keysLo: keysLo, token: tok1,
            writeLogits: true, softcap: softcap, logitScale: logitScale
        )
        hal.end(cb0, enc0); cb0.waitUntilCompleted()
        XCTAssertNil(cb0.error)
        let sentinels = UnsafeBufferPointer(start: scrPtr.assumingMemoryBound(to: UInt8.self), count: k)
        XCTAssertTrue(sentinels.allSatisfy { $0 == 0x5A }, "W4A16 greedy head must bypass qwg_quant_a8")

        let (cb, enc) = try XCTUnwrap(hal.begin())
        try head.encode(enc, storage: .q4g(w), x: xT, y: yFull, M: maxM, softcap: softcap, logitScale: logitScale)
        try head.encodeBatchedGreedyArgmax(
            enc, storage: .q4g(w), x: xT, keysHi: keysHi, keysLo: keysLo, tokens: tok16,
            M: maxM, N: vocabN, softcap: softcap, logitScale: logitScale, allowSinglePassM16: true
        )
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        XCTAssertEqual(hal.postFreezeMissCount, 0)

        let pY0 = arena.cpuPointer(of: yRow0).assumingMemoryBound(to: Float.self)
        let pYF = arena.cpuPointer(of: yFull).assumingMemoryBound(to: Float.self)
        let pT1 = arena.cpuPointer(of: tok1).assumingMemoryBound(to: Int32.self)
        let pT16 = arena.cpuPointer(of: tok16).assumingMemoryBound(to: Int32.self)

        var bestY0 = -Float.infinity, bestCol0 = 0
        for c in 0..<vocabN {
            var acc: Double = 0
            for g in 0..<kg {
                var dot: Double = 0, xs: Double = 0
                for j in 0..<grp {
                    let xv = Double(Float(x[g * grp + j]))
                    dot += Double(q[c * k + g * grp + j]) * xv
                    xs += xv
                }
                acc += (dot + Double(Float(off[c * kg + g])) * xs) * Double(Float(sc[c * kg + g]))
            }
            var v = Float(acc) * logitScale
            v = softcap * tanh(v / softcap)
            XCTAssertEqual(pY0[c], v, accuracy: max(1e-4, abs(v) * 1e-4), "g=\(grp) A16 Row 0 logit mismatch at col \(c)")
            if pY0[c] > bestY0 { bestY0 = pY0[c]; bestCol0 = c }
        }
        XCTAssertEqual(Int(pT1[0]), bestCol0, "g=\(grp) M=1 A16 greedy argmax mismatch")
        let tok1NoLogits = try arena.activationsRegion().allocate(QWTensorShape([1], .i32))
        let (cbNL, encNL) = try XCTUnwrap(hal.begin())
        try head.encodeGreedyQ4g(
            encNL, x: x0, w: w, y: yRow0, keysHi: keysHi, keysLo: keysLo, token: tok1NoLogits,
            writeLogits: false, softcap: softcap, logitScale: logitScale
        )
        hal.end(cbNL, encNL); cbNL.waitUntilCompleted()
        XCTAssertNil(cbNL.error)
        XCTAssertEqual(Int(arena.cpuPointer(of: tok1NoLogits).assumingMemoryBound(to: Int32.self)[0]), bestCol0, "g=\(grp) M=1 A16 no-logits argmax mismatch")
        for row in 0..<maxM {
            var bestVal = -Float.infinity
            var bestCol = 0
            for c in 0..<vocabN {
                let v = pYF[row * vocabN + c]
                if v > bestVal { bestVal = v; bestCol = c }
            }
            XCTAssertEqual(Int(pT16[row]), bestCol, "g=\(grp) M=16 argmax mismatch at row \(row)")
        }
    }

    private static func packTile16W8(
        q: [Int8], scale: [Float16], bias: [Float16],
        n: Int, k: Int, group: Int, into dst: UnsafeMutableRawPointer
    ) {
        let tilesN = n / 16, subs = group / 32, qsBytes = subs * 32 * 16, tBytes = qsBytes + 64, kg = k / group
        for tn in 0..<tilesN {
            for g in 0..<kg {
                let tilePtr = dst.advanced(by: (tn * kg + g) * tBytes)
                let qsPtr = tilePtr.assumingMemoryBound(to: SIMD4<UInt32>.self)
                let sbPtr = tilePtr.advanced(by: qsBytes).assumingMemoryBound(to: UInt16.self)
                for r in 0..<16 {
                    let row = tn * 16 + r
                    sbPtr[r * 2 + 0] = scale[row * kg + g].bitPattern
                    sbPtr[r * 2 + 1] = bias[row * kg + g].bitPattern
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
                        qsPtr[sub * 32 + lane] = SIMD4<UInt32>(wx, wy, wz, ww)
                    }
                }
            }
        }
    }

    private func verifyGroupW8(_ grp: Int) throws {
        let geom = QWModelGeometry.qwen38_27b
        let k = geom.hidden, vocabN = 320, maxM = 16
        let logitScale: Float = 0.19611613, softcap: Float = 20.0
        let hal = try QWHal(geometry: geom, weightBasis: .standard)
        let arena = try QWArena(hal: hal, weights: 24 << 20, activations: 16 << 20, kv: 256, gdnStates: 256)
        let kg = k / grp
        var st: UInt64 = 0xCAFE_88A8_1234_5678 ^ UInt64(grp)
        func next() -> UInt64 { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st }
        let q = (0..<(vocabN * k)).map { _ in Int8(Int(next() % 255) - 127) }
        let sc = (0..<(vocabN * kg)).map { _ in Float16(Float(Int(next() % 200) + 10) * 0.00005) }
        let bi = (0..<(vocabN * kg)).map { _ in Float16(Float(Int(next() % 21) - 10) * 0.002) }
        let x = (0..<(maxM * k)).map { _ in Float16(Float(Int(next() % 2001) - 1000) * 0.003) }
        let wBytes = (vocabN / 16) * kg * ((grp / 32) * 32 * 16 + 64)
        let wT = try arena.weightsRegion().allocate(QWTensorShape([wBytes / 2], .f16))
        Self.packTile16W8(q: q, scale: sc, bias: bi, n: vocabN, k: k, group: grp, into: arena.cpuPointer(of: wT))
        let w = try XCTUnwrap(QWHeadWeight(blocks: wT, n: vocabN, k: k, containerKind: .w8a8Swiz(group: grp, rotated: false)))
        XCTAssertTrue(QWHead.supportsStage1SoftcapArgmax(.q4g(w)))
        let head = try QWHead(hal: hal, geometry: geom)
        let kind = QWHeadPipelineKind.from(headStorage: .q4g(w), headAQ4: false)
        var specs = QWHead.requiredStandardSpecs(kind: kind, geometry: geom, includeM16: true, includeVariational: false)
        specs.append(contentsOf: QWGemmW4A8.requiredSpecs(group: grp, bits: 8, useNAX: hal.caps.isMetal4TensorCapable))
        try hal.prewarm(specs: specs)
        _ = try hal.prepareW4A8Scratch(maxRows: maxM, maxK: k)
        hal.freezePipelines()
        let xT = try arena.activationsRegion().allocate(QWTensorShape([maxM * k], .f16))
        x.withUnsafeBytes { raw in arena.cpuPointer(of: xT).copyMemory(from: raw.baseAddress!, byteCount: raw.count) }
        let yFull = try arena.activationsRegion().allocate(QWTensorShape([maxM * vocabN], .f32))
        let yRow0 = try arena.activationsRegion().allocate(QWTensorShape([vocabN], .f32))
        let slots = QWGemmW4A8.headArgmaxSlots(vocabN: vocabN, rows: 1, useNAX: hal.caps.isMetal4TensorCapable)
        XCTAssertEqual(slots, (vocabN + 63) / 64)
        let keysHi = try arena.activationsRegion().allocate(QWTensorShape([maxM * slots], .i32))
        let keysLo = try arena.activationsRegion().allocate(QWTensorShape([maxM * slots], .i32))
        let tok1 = try arena.activationsRegion().allocate(QWTensorShape([1], .i32))
        let tok16 = try arena.activationsRegion().allocate(QWTensorShape([maxM], .i32))
        let scr = try hal.prepareW4A8Scratch(maxRows: maxM, maxK: k)
        let scrPtr = scr.buffer.contents().advanced(by: scr.xqOffset)
        memset(scrPtr, 0x5A, k)
        let x0 = xT.slice(byteOffset: 0, count: k, dtype: .f16)
        let (cb0, enc0) = try XCTUnwrap(hal.begin())
        try head.encodeGreedyQ4g(enc0, x: x0, w: w, y: yRow0, keysHi: keysHi, keysLo: keysLo, token: tok1,
                                 writeLogits: true, softcap: softcap, logitScale: logitScale)
        hal.end(cb0, enc0); cb0.waitUntilCompleted()
        XCTAssertNil(cb0.error)
        let sentinels = UnsafeBufferPointer(start: scrPtr.assumingMemoryBound(to: UInt8.self), count: k)
        XCTAssertTrue(sentinels.allSatisfy { $0 == 0x5A }, "W8A16 greedy head must bypass qwg_quant_a8")
        let (cb, enc) = try XCTUnwrap(hal.begin())
        try head.encode(enc, storage: .q4g(w), x: xT, y: yFull, M: maxM, softcap: softcap, logitScale: logitScale)
        try head.encodeBatchedGreedyArgmax(enc, storage: .q4g(w), x: xT, keysHi: keysHi, keysLo: keysLo, tokens: tok16,
                                           M: maxM, N: vocabN, softcap: softcap, logitScale: logitScale, allowSinglePassM16: true)
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        XCTAssertEqual(hal.postFreezeMissCount, 0)
        let pY0 = arena.cpuPointer(of: yRow0).assumingMemoryBound(to: Float.self)
        let pYF = arena.cpuPointer(of: yFull).assumingMemoryBound(to: Float.self)
        let pT1 = arena.cpuPointer(of: tok1).assumingMemoryBound(to: Int32.self)
        let pT16 = arena.cpuPointer(of: tok16).assumingMemoryBound(to: Int32.self)
        var bestY0 = -Float.infinity, bestCol0 = 0
        for c in 0..<vocabN {
            var acc: Double = 0
            for g in 0..<kg {
                var dot: Double = 0, xs: Double = 0
                for j in 0..<grp {
                    let xv = Double(Float(x[g * grp + j]))
                    dot += Double(q[c * k + g * grp + j]) * xv
                    xs += xv
                }
                acc += dot * Double(Float(sc[c * kg + g])) + Double(Float(bi[c * kg + g])) * xs
            }
            let v = softcap * tanh((Float(acc) * logitScale) / softcap)
            XCTAssertEqual(pY0[c], v, accuracy: max(1e-4, abs(v) * 1e-4))
            if pY0[c] > bestY0 { bestY0 = pY0[c]; bestCol0 = c }
        }
        XCTAssertEqual(Int(pT1[0]), bestCol0)
        for row in 0..<maxM {
            var bestVal = -Float.infinity, bestCol = 0
            for c in 0..<vocabN where pYF[row * vocabN + c] > bestVal { bestVal = pYF[row * vocabN + c]; bestCol = c }
            XCTAssertEqual(Int(pT16[row]), bestCol)
        }
    }

    func testW4A8HeadGreedyAndBatchedM16SoftcapParity() throws {
        for grp in [64, 128, 256] {
            try verifyGroup(grp)
        }
    }

    func testW8A8HeadGreedyAndBatchedM16SoftcapParity() throws {
        for grp in [64, 128] {
            try verifyGroupW8(grp)
        }
    }

    private static func quantizeRowA8(
        x: [Float16], row: Int, k: Int, grp: Int
    ) -> (xq: [Int8], xsc: [Float], xsum: [Float]) {
        let kg = k / grp
        var xq = [Int8](repeating: 0, count: k)
        var xsc = [Float](repeating: 0, count: kg)
        var xsum = [Float](repeating: 0, count: kg)
        for g in 0..<kg {
            var gmax: Float = 0
            for j in 0..<grp { gmax = max(gmax, abs(Float(x[row * k + g * grp + j]))) }
            let sc = Float(Float16(max(gmax / 127.0, 5.96046448e-8)))
            let inv = 1.0 / sc
            xsc[g] = sc
            var s = 0
            for j in 0..<grp {
                let qv = Int8(min(127.0, max(-127.0, (Float(x[row * k + g * grp + j]) * inv).rounded(.toNearestOrEven))))
                xq[g * grp + j] = qv
                s += Int(qv)
            }
            xsum[g] = Float(s)
        }
        return (xq, xsc, xsum)
    }

    private func verifyRotatedDirectBiasPass1Group(_ grp: Int) throws {
        let geom = QWModelGeometry.qwen38_27b
        let k = geom.hidden, vocabN = 320, maxM = 16
        let logitScale: Float = 0.19611613, softcapM8: Float = 20.0
        let hal = try QWHal(geometry: geom, weightBasis: .rotated)
        let arena = try QWArena(hal: hal, weights: 12 << 20, activations: 20 << 20, kv: 256, gdnStates: 256)
        let kg = k / grp
        var st: UInt64 = 0x51C0_D14B_1234_5678 ^ UInt64(grp)
        func next() -> UInt64 { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st }
        var q = [UInt8](repeating: 0, count: vocabN * k)
        var sc = [Float16](repeating: 0, count: vocabN * kg)
        var bi = [Float16](repeating: 0, count: vocabN * kg)
        var x = [Float16](repeating: 0, count: maxM * k)
        for i in 0..<q.count { q[i] = UInt8(next() & 0xF) }
        for i in 0..<sc.count {
            sc[i] = Float16(Float(Int(next() % 250) + 10) * 0.0001)
            bi[i] = Float16(-Float(Int(next() % 140)) * 0.001)
        }
        for i in 0..<x.count { x[i] = Float16(Float(Int(next() % 2001) - 1000) * 0.003) }

        let wBytes = (vocabN / 16) * kg * ((grp / 32) * 32 * 8 + 64)
        let wT = try arena.weightsRegion().allocate(QWTensorShape([wBytes / 2], .f16))
        Self.packTile16(q: q, scale: sc, offset: bi, n: vocabN, k: k, group: grp, into: arena.cpuPointer(of: wT))
        let w = try XCTUnwrap(QWHeadWeight(blocks: wT, n: vocabN, k: k, containerKind: .w4a8Swiz(group: grp, rotated: true)))
        _ = try hal.prepareW4A8Scratch(maxRows: maxM, maxK: k)

        let xT = try arena.activationsRegion().allocate(QWTensorShape([maxM * k], .f16))
        let xDst = arena.cpuPointer(of: xT)
        withExtendedLifetime(xT.region.buffer) {
            x.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                guard let base = raw.baseAddress else { return }
                xDst.copyMemory(from: base, byteCount: raw.count)
            }
        }
        let y4 = try arena.activationsRegion().allocate(QWTensorShape([4 * vocabN], .f32))
        let y8 = try arena.activationsRegion().allocate(QWTensorShape([8 * vocabN], .f32))
        let y16 = try arena.activationsRegion().allocate(QWTensorShape([maxM * vocabN], .f32))

        let (cb, enc) = try XCTUnwrap(hal.begin())
        let x4 = xT.slice(byteOffset: 0, count: 4 * k, dtype: .f16)
        let x8 = xT.slice(byteOffset: 0, count: 8 * k, dtype: .f16)
        try QWHead.encodeBatched(enc, hal: hal, view: w, x: x4, y: y4, m: 4, softcap: 0.0, logitScale: logitScale)
        try QWHead.encodeBatched(enc, hal: hal, view: w, x: x8, y: y8, m: 8, softcap: softcapM8, logitScale: logitScale)
        try QWHead.encodeBatched(enc, hal: hal, view: w, x: xT, y: y16, m: maxM, softcap: 0.0, logitScale: logitScale)
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        let pY4 = arena.cpuPointer(of: y4).assumingMemoryBound(to: Float.self)
        let pY8 = arena.cpuPointer(of: y8).assumingMemoryBound(to: Float.self)
        let pY16 = arena.cpuPointer(of: y16).assumingMemoryBound(to: Float.self)
        let a16M4 = QWGemmW4A8.usesDirectA16(rows: 4, n: vocabN, k: k, useNAX: hal.caps.isMetal4TensorCapable)
        let a16M8 = QWGemmW4A8.usesDirectA16(rows: 8, n: vocabN, k: k, useNAX: hal.caps.isMetal4TensorCapable)
        let a16M16 = QWGemmW4A8.usesDirectA16(rows: maxM, n: vocabN, k: k, useNAX: hal.caps.isMetal4TensorCapable)
        for row in [0, 3, 7, 15] {
            let qa = Self.quantizeRowA8(x: x, row: row, k: k, grp: grp)
            for c in stride(from: 0, to: vocabN, by: 7) {
                var accA16: Double = 0, accA8: Float = 0
                for g in 0..<kg {
                    var dot16: Double = 0, xs16: Double = 0, isum = 0
                    for j in 0..<grp {
                        let qv = Int(q[c * k + g * grp + j])
                        let xv = Double(Float(x[row * k + g * grp + j]))
                        dot16 += Double(qv) * xv; xs16 += xv
                        isum += qv * Int(qa.xq[g * grp + j])
                    }
                    let sw = Float(sc[c * kg + g]), sb = Float(bi[c * kg + g])
                    accA16 += dot16 * Double(sw) + Double(sb) * xs16
                    accA8 = accA8.addingProduct(sb, qa.xsc[g] * qa.xsum[g])
                        .addingProduct(Float(isum), sw * qa.xsc[g])
                }
                if row < 4 {
                    let exp4 = (a16M4 ? Float(accA16) : accA8) * logitScale
                    XCTAssertEqual(pY4[row * vocabN + c], exp4, accuracy: max(5e-4, abs(exp4) * (a16M4 ? 1e-3 : 2e-3)),
                                   "g=\(grp) M=4 directBias mismatch row=\(row) c=\(c)")
                }
                if row < 8 {
                    let raw8 = (a16M8 ? Float(accA16) : accA8) * logitScale
                    let exp8 = softcapM8 * tanh(max(-15.0, min(15.0, raw8 / softcapM8)))
                    XCTAssertEqual(pY8[row * vocabN + c], exp8, accuracy: max(5e-4, abs(exp8) * 2e-3),
                                   "g=\(grp) M=8 sg_m8 softcap+directBias mismatch row=\(row) c=\(c)")
                }
                let exp16 = (a16M16 ? Float(accA16) : accA8) * logitScale
                XCTAssertEqual(pY16[row * vocabN + c], exp16, accuracy: max(5e-4, abs(exp16) * 2e-3),
                               "g=\(grp) M=16 directBias mismatch row=\(row) c=\(c)")
            }
        }
    }

    func testW4A8HeadRotatedDirectBiasDFlashPass1Parity() throws {
        for grp in [64, 128, 256] {
            try verifyRotatedDirectBiasPass1Group(grp)
        }
    }
}
