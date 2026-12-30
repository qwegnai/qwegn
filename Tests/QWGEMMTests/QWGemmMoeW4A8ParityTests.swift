// QWGemmMoeW4A8ParityTests.swift — Parity tests for indexed MoE Tile16_W4A8 (G64/G128) compact and NAX kernels.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWQuant
import XCTest

final class QWGemmMoeW4A8ParityTests: XCTestCase {
    private static func packExpertTile16(
        q: [UInt8], scale: [Float16], offset: [Float16],
        eCount: Int, n: Int, k: Int, group: Int, into dst: UnsafeMutableRawPointer
    ) {
        let tilesN = n / 16
        let subs = group / 32
        let qsBytes = subs * 32 * 8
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
                    let qsPtr = tilePtr.assumingMemoryBound(to: SIMD2<UInt32>.self)
                    let sbPtr = tilePtr.advanced(by: qsBytes).assumingMemoryBound(to: UInt16.self)
                    for r in 0..<16 {
                        let row = tn * 16 + r
                        sbPtr[r * 2 + 0] = scale[sBase + row * kg + g].bitPattern
                        sbPtr[r * 2 + 1] = offset[sBase + row * kg + g].bitPattern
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
                                let b0Lo = UInt32(q[qBase + r0 * k + kBase + j] & 0xF)
                                let b0Hi = UInt32(q[qBase + r0 * k + kBase + 16 + j] & 0xF)
                                let b1Lo = UInt32(q[qBase + r1 * k + kBase + j] & 0xF)
                                let b1Hi = UInt32(q[qBase + r1 * k + kBase + 16 + j] & 0xF)
                                wx |= ((b0Lo | (b0Hi << 4)) << (j * 8))
                                wy |= ((b1Lo | (b1Hi << 4)) << (j * 8))
                            }
                            qsPtr[sub * 32 + lane] = SIMD2<UInt32>(wx, wy)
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
        return QWTensorValue(
            region: QWMRegion(buffer: buf, base: 0, length: bytes),
            offset: 0,
            shape: QWTensorShape([count], dtype)
        )
    }

    private static func refA16Dot(
        x: [Float], xOff: Int, q: [UInt8], qOff: Int,
        sc: [Float16], off: [Float16], sOff: Int, k: Int, group: Int,
        directBias: Bool = false
    ) -> Float {
        let kg = k / group
        var total: Double = 0
        for g in 0..<kg {
            var dot: Double = 0
            var xsum: Double = 0
            let k0 = g * group
            for i in 0..<group {
                let xv = Double(x[xOff + k0 + i])
                xsum += xv
                dot += xv * Double(q[qOff + k0 + i])
            }
            if directBias {
                total += dot * Double(sc[sOff + g]) + Double(off[sOff + g]) * xsum
            } else {
                total += (dot + Double(off[sOff + g]) * xsum) * Double(sc[sOff + g])
            }
        }
        return Float(total)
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

    private static func refA8Dot(
        x: [Float], xOff: Int, q: [UInt8], qOff: Int,
        sc: [Float16], off: [Float16], sOff: Int, k: Int, group: Int
    ) -> Float {
        let kg = k / group
        var total: Float = 0
        for g in 0..<kg {
            var amax: Float = 0
            let k0 = g * group
            for i in 0..<group {
                let v = x[xOff + k0 + i]
                if v.isFinite { amax = max(amax, abs(v)) }
            }
            let xsc = Float(Float16(max(amax / 127.0, 5.96046448e-8)))
            let inv = 1.0 / xsc
            var dot: Int = 0
            var xsum: Int = 0
            for i in 0..<group {
                let v = x[xOff + k0 + i]
                let qi = Int(max(-127.0, min(127.0, (v * inv).rounded(.toNearestOrEven))))
                xsum += qi
                dot += qi * Int(q[qOff + k0 + i])
            }
            let grp = Float(dot) + Float(off[sOff + g]) * Float(xsum)
            total += grp * (Float(sc[sOff + g]) * xsc)
        }
        return total
    }

    private static func makeBank(
        dev: any MTLDevice, q: [UInt8], sc: [Float16], off: [Float16],
        e: Int, n: Int, k: Int, group: Int, rotated: Bool = false
    ) throws -> QWWeightView {
        let tileBytes = (group / 32) * 32 * 8 + 64
        let totalBytes = e * (n / 16) * (k / group) * tileBytes
        let t = try makeTensor(dev, count: totalBytes / 2, dtype: .f16)
        let buf = t.region.buffer
        withExtendedLifetime(buf) {
            Self.packExpertTile16(q: q, scale: sc, offset: off, eCount: e, n: n, k: k, group: group, into: buf.contents())
        }
        return try XCTUnwrap(QWWeightView(blocks: t, n: e * n, k: k, containerKind: .w4a8Swiz(group: group, rotated: rotated)))
    }

    private static func fillWeights(
        seed: Int, e: Int, n: Int, k: Int, group: Int
    ) -> (q: [UInt8], sc: [Float16], off: [Float16]) {
        let kg = k / group
        var state = UInt64(seed) &+ 0x9E37_79B9_7F4A_7C15
        func nextU() -> UInt64 {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return state >> 32
        }
        let q = (0..<(e * n * k)).map { _ in UInt8(nextU() & 0xF) }
        let sc = (0..<(e * n * kg)).map { _ in Float16(0.01 + Float(nextU() % 50) * 0.002) }
        let off = (0..<(e * n * kg)).map { _ in Float16(-8.0 + Float(Int(nextU() % 5) - 2) * 0.25) }
        return (q, sc, off)
    }

    private func runCompactCase(group: Int, tokens: Int) throws {
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        let dev = hal.device
        let E = 8, K = 2, H = 256, I = 128
        let guW = Self.fillWeights(seed: 11 + group, e: E, n: 2 * I, k: H, group: group)
        let dnW = Self.fillWeights(seed: 29 + group, e: E, n: H, k: I, group: group)
        let guBank = try Self.makeBank(dev: dev, q: guW.q, sc: guW.sc, off: guW.off, e: E, n: 2 * I, k: H, group: group)
        let dnBank = try Self.makeBank(dev: dev, q: dnW.q, sc: dnW.sc, off: dnW.off, e: E, n: H, k: I, group: group)

        let pairs = tokens * K
        let xVals: [Float] = (0..<(tokens * H)).map { i in sin(Float(i) * 0.13) * 0.5 }
        let idsVals: [Int32] = (0..<pairs).map { p in Int32((p * 3 + 1) % E) }
        let wtVals: [Float] = (0..<pairs).map { p in (p % 2 == 0) ? 0.6 : 0.4 }

        let x = try Self.makeTensor(dev, count: tokens * H, dtype: .f32)
        let ids = try Self.makeTensor(dev, count: pairs, dtype: .i32)
        let wts = try Self.makeTensor(dev, count: pairs, dtype: .f32)
        let shared = try Self.makeTensor(dev, count: tokens * H, dtype: .f32)
        let gate = try Self.makeTensor(dev, count: tokens, dtype: .f32)
        let out = try Self.makeTensor(dev, count: tokens * H, dtype: .f32)
        let expOff = try Self.makeTensor(dev, count: E + 1, dtype: .i32)
        let actExp = try Self.makeTensor(dev, count: E, dtype: .i32)
        let actInd = try Self.makeTensor(dev, count: QWGemmFP.MoEActiveBucketPlan.indirectBufferBytes / 4, dtype: .i32)
        let sPair = try Self.makeTensor(dev, count: pairs, dtype: .i32)
        let sTok = try Self.makeTensor(dev, count: pairs, dtype: .i32)
        let actBuf = try Self.makeTensor(dev, count: pairs * I, dtype: .f32)
        let dnAcc = try Self.makeTensor(dev, count: pairs * H, dtype: .f32)

        xVals.withUnsafeBytes { x.region.buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        idsVals.withUnsafeBytes { ids.region.buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        wtVals.withUnsafeBytes { wts.region.buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }

        guard let cb = hal.queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            throw XCTSkip("Cannot create command buffer")
        }
        try QWGemm.encodeMoEQWPCompactRoutedCombine(
            enc, hal: hal, x: x, gateUp: guBank, down: dnBank,
            ids: ids, weights: wts, shared: shared, gate: gate, out: out,
            expertOff: expOff, activeExperts: actExp, activeIndirect: actInd,
            sortedPairIdx: sPair, sortedTok: sTok, actBuf: actBuf, dnAccBuf: dnAcc,
            hidden: H, experts: E, routes: K, intermediate: I, tokens: tokens,
            applyFwht: false, skipShared: true)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        let outPtr = out.region.buffer.contents().assumingMemoryBound(to: Float.self)
        var maxErr: Float = 0
        for t in 0..<tokens {
            var expected = [Float](repeating: 0, count: H)
            for r in 0..<K {
                let p = t * K + r
                let e = Int(idsVals[p])
                let kgH = H / group, kgI = I / group
                var act = [Float](repeating: 0, count: I)
                for col in 0..<I {
                    let gv = Self.refA16Dot(x: xVals, xOff: t * H, q: guW.q, qOff: (e * 2 * I + col) * H,
                                            sc: guW.sc, off: guW.off, sOff: (e * 2 * I + col) * kgH, k: H, group: group)
                    let uv = Self.refA16Dot(x: xVals, xOff: t * H, q: guW.q, qOff: (e * 2 * I + I + col) * H,
                                            sc: guW.sc, off: guW.off, sOff: (e * 2 * I + I + col) * kgH, k: H, group: group)
                    act[col] = (gv / (1.0 + exp(-gv))) * uv
                }
                for row in 0..<H {
                    let dv = Self.refA16Dot(x: act, xOff: 0, q: dnW.q, qOff: (e * H + row) * I,
                                            sc: dnW.sc, off: dnW.off, sOff: (e * H + row) * kgI, k: I, group: group)
                    expected[row] += wtVals[p] * dv
                }
            }
            for row in 0..<H {
                let err = abs(outPtr[t * H + row] - expected[row])
                if err > maxErr { maxErr = err }
            }
        }
        XCTAssertLessThan(maxErr, 1e-3, "compact W4A8 g\(group) T=\(tokens) maxErr=\(maxErr)")
    }

    private func runNaxCase(group: Int, tokens: Int, fusedSwiglu: Bool) throws {
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        guard hal.caps.isMetal4TensorCapable else {
            throw XCTSkip("Requires Metal 4 NAX hardware")
        }
        let dev = hal.device
        let E = 8, K = 2, H = 256, I = 128
        let pairs = tokens * K
        let guW = Self.fillWeights(seed: 41 + group, e: E, n: 2 * I, k: H, group: group)
        let dnW = Self.fillWeights(seed: 59 + group, e: E, n: H, k: I, group: group)
        let guBank = try Self.makeBank(dev: dev, q: guW.q, sc: guW.sc, off: guW.off, e: E, n: 2 * I, k: H, group: group)
        let dnBank = try Self.makeBank(dev: dev, q: dnW.q, sc: dnW.sc, off: dnW.off, e: E, n: H, k: I, group: group)

        let x16Vals: [Float16] = (0..<(tokens * H)).map { i in Float16(sin(Float(i) * 0.11) * 0.5) }
        let xF32: [Float] = x16Vals.map { Float($0) }
        let idsVals: [Int32] = (0..<pairs).map { p in Int32((p * 5 + 2) % E) }
        let wtVals: [Float] = (0..<pairs).map { p in (p % 2 == 0) ? 0.55 : 0.45 }

        let x16 = try Self.makeTensor(dev, count: tokens * H, dtype: .f16)
        let ids = try Self.makeTensor(dev, count: pairs, dtype: .i32)
        let wts = try Self.makeTensor(dev, count: pairs, dtype: .f32)
        let shared = try Self.makeTensor(dev, count: tokens * H, dtype: .f32)
        let gate = try Self.makeTensor(dev, count: tokens, dtype: .f32)
        let out = try Self.makeTensor(dev, count: tokens * H, dtype: .f32)
        let expOff = try Self.makeTensor(dev, count: E + 1, dtype: .i32)
        let sPair = try Self.makeTensor(dev, count: pairs, dtype: .i32)
        let sTok = try Self.makeTensor(dev, count: pairs, dtype: .i32)
        let invPerm = try Self.makeTensor(dev, count: pairs, dtype: .i32)
        let tilePlan = QWGemm.MoETilePlan(experts: E, pairs: pairs, gateUpRows: 2 * I, downRows: H)
        let tileE = try Self.makeTensor(dev, count: tilePlan.maxTiles, dtype: .i32)
        let tileR = try Self.makeTensor(dev, count: tilePlan.maxTiles, dtype: .i32)
        let tileCount = try Self.makeTensor(dev, count: tilePlan.scratchInts, dtype: .i32)
        let gu16 = try Self.makeTensor(dev, count: pairs * 2 * I, dtype: .f16)
        let dnHi = try Self.makeTensor(dev, count: pairs * I, dtype: .f16)
        let dnAcc16 = try Self.makeTensor(dev, count: pairs * H, dtype: .f16)

        x16Vals.withUnsafeBytes { x16.region.buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        idsVals.withUnsafeBytes { ids.region.buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        wtVals.withUnsafeBytes { wts.region.buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }

        guard let cb = hal.queue.makeCommandBuffer(), var enc = cb.makeComputeCommandEncoder() else {
            throw XCTSkip("Cannot create command buffer")
        }
        try QWGemm.encodeMoEGroupPairsF32(
            enc, hal: hal, ids: ids, expertOff: expOff, sortedPairIdx: sPair,
            sortedTok: sTok, experts: E, totalPairs: pairs, routes: K,
            invPerm: invPerm, tileE: tileE, tileR: tileR, tileCount: tileCount, tilePlan: tilePlan)
        try hal.rotateEncoder(cb, &enc)
        if fusedSwiglu {
            try QWGemmW4A8.encodeMoEGateUpSwiGLUNax(
                enc, hal: hal, xe: x16, bank: guBank, expertOff: expOff,
                tileE: tileE, tileR: tileR, tileCount: tileCount, out16: dnHi,
                intermediate: I, tilePlan: tilePlan, sortedTok: sTok)
        } else {
            try QWGemmW4A8.encodeMoEGateUpNax(
                enc, hal: hal, xe: x16, bank: guBank, expertOff: expOff,
                tileE: tileE, tileR: tileR, tileCount: tileCount, gu16: gu16,
                rowsPerExpert: 2 * I, tilePlan: tilePlan, sortedTok: sTok)
            try QWGemm.encodeSiluMulSplitF16(enc, hal: hal, gu: gu16, outHi: dnHi, outLo: dnHi,
                                             rows: pairs, intermediate: I)
        }
        try QWGemmW4A8.encodeMoEDownNax(
            enc, hal: hal, xHi: dnHi, bank: dnBank, expertOff: expOff,
            tileE: tileE, tileR: tileR, tileCount: tileCount, y: dnAcc16,
            rowsPerExpert: H, tilePlan: tilePlan)
        try QWGemm.encodeMoEDownReduceCombineF32(
            enc, hal: hal, dnAcc: dnAcc16, invPerm: invPerm, weights: wts,
            shared: shared, gate: gate, out: out, hidden: H, routes: K,
            tokens: tokens, skipShared: true)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        let outPtr = out.region.buffer.contents().assumingMemoryBound(to: Float.self)
        let dnHiPtr = dnHi.region.buffer.contents().assumingMemoryBound(to: Float16.self)
        let invPermPtr = invPerm.region.buffer.contents().assumingMemoryBound(to: Int32.self)
        var maxActRel: Float = 0
        var maxDownErr: Float = 0
        var worstDetail = ""
        for t in 0..<tokens {
            var expected = [Float](repeating: 0, count: H)
            for r in 0..<K {
                let p = t * K + r
                let e = Int(idsVals[p])
                let kgH = H / group, kgI = I / group
                let sSlot = Int(invPermPtr[p])
                var gpuAct = [Float](repeating: 0, count: I)
                for col in 0..<I {
                    let gvRaw = Self.refA8Dot(x: xF32, xOff: t * H, q: guW.q, qOff: (e * 2 * I + col) * H,
                                              sc: guW.sc, off: guW.off, sOff: (e * 2 * I + col) * kgH, k: H, group: group)
                    let uvRaw = Self.refA8Dot(x: xF32, xOff: t * H, q: guW.q, qOff: (e * 2 * I + I + col) * H,
                                              sc: guW.sc, off: guW.off, sOff: (e * 2 * I + I + col) * kgH, k: H, group: group)
                    let gv = fusedSwiglu ? gvRaw : Float(Float16(gvRaw))
                    let uv = fusedSwiglu ? uvRaw : Float(Float16(uvRaw))
                    let wantAct = Float(Float16((gv / (1.0 + exp(-gv))) * uv))
                    let gotAct = Float(dnHiPtr[sSlot * I + col])
                    gpuAct[col] = gotAct
                    let rel = abs(gotAct - wantAct) / max(1.0, abs(wantAct))
                    if rel > maxActRel { maxActRel = rel }
                }
                for row in 0..<H {
                    let dv = Self.refA8Dot(x: gpuAct, xOff: 0, q: dnW.q, qOff: (e * H + row) * I,
                                           sc: dnW.sc, off: dnW.off, sOff: (e * H + row) * kgI, k: I, group: group)
                    expected[row] += wtVals[p] * Float(Float16(dv))
                }
            }
            for row in 0..<H {
                let got = outPtr[t * H + row]
                let denom = max(1.0, abs(expected[row]))
                let err = abs(got - expected[row])
                if err / denom > 2e-3 {
                    var residual = err
                    for r in 0..<K {
                        let p = t * K + r
                        let e = Int(idsVals[p])
                        let sSlot = Int(invPermPtr[p])
                        var amax: Float = 0
                        for col in 0..<I { amax = max(amax, abs(Float(dnHiPtr[sSlot * I + col]))) }
                        let sc0 = Float(Float16(max(amax / 127.0, 5.96046448e-8)))
                        let inv0 = 1.0 / sc0
                        for col in 0..<I {
                            let scaled = Float(dnHiPtr[sSlot * I + col]) * inv0
                            if abs(abs(scaled - scaled.rounded(.toNearestOrEven)) - 0.5) < 1e-4 {
                                let wEff = Float(dnW.q[(e * H + row) * I + col]) + Float(dnW.off[(e * H + row) * (I / group)])
                                let dMag = wtVals[p] * wEff * Float(dnW.sc[(e * H + row) * (I / group)]) * sc0
                                residual = min(residual, min(abs((got - expected[row]) - dMag), abs((got - expected[row]) + dMag)))
                            }
                        }
                    }
                    let residRel = residual / denom
                    if residRel > maxDownErr {
                        maxDownErr = residRel
                        worstDetail = "t=\(t) row=\(row) got=\(got) exp=\(expected[row]) rawErr=\(err) resid=\(residual)"
                    }
                } else if err / denom > maxDownErr {
                    maxDownErr = err / denom
                    worstDetail = "t=\(t) row=\(row) got=\(got) exp=\(expected[row])"
                }
            }
        }
        let actLimit: Float = fusedSwiglu ? 1e-3 : 2e-3
        XCTAssertLessThan(maxActRel, actLimit, "NAX W4A8 gateup g\(group) T=\(tokens) fused=\(fusedSwiglu) maxActRel=\(maxActRel)")
        XCTAssertLessThan(maxDownErr, 2e-3, "NAX W4A8 down g\(group) T=\(tokens) fused=\(fusedSwiglu) maxDownErr=\(maxDownErr) \(worstDetail)")
    }

    private func runDirectCase(group: Int, tokens: Int, rotated: Bool) throws {
        let basis: QWWeightBasis = rotated ? .rotated : .standard
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: basis)
        let dev = hal.device
        let E = 8, K = 4, H = max(256, group * 2), I = max(128, group)
        let guW = Self.fillWeights(seed: 71 + group, e: E, n: 2 * I, k: H, group: group)
        let dnW = Self.fillWeights(seed: 83 + group, e: E, n: H, k: I, group: group)
        let guBank = try Self.makeBank(dev: dev, q: guW.q, sc: guW.sc, off: guW.off, e: E, n: 2 * I, k: H, group: group, rotated: rotated)
        let dnBank = try Self.makeBank(dev: dev, q: dnW.q, sc: dnW.sc, off: dnW.off, e: E, n: H, k: I, group: group, rotated: rotated)
        let xVals: [Float] = (0..<(tokens * H)).map { i in sin(Float(i) * 0.17) * 0.4 }
        let idsVals: [Int32] = (0..<(tokens * K)).map { i in Int32((i * 3 + 1) % E) }
        let baseWts: [Float] = [0.4, 0.3, 0.2, 0.1]
        let wtVals: [Float] = (0..<(tokens * K)).map { i in baseWts[((i % K) + (i / K)) % K] }
        let shVals: [Float] = (0..<(tokens * H)).map { i in cos(Float(i) * 0.09) * 0.2 }
        let gateVals: [Float] = (0..<tokens).map { t in 0.5 + 0.1 * Float(t % 4) }
        let x = try Self.makeTensor(dev, count: tokens * H, dtype: .f32)
        let ids = try Self.makeTensor(dev, count: tokens * K, dtype: .i32)
        let wts = try Self.makeTensor(dev, count: tokens * K, dtype: .f32)
        let shared = try Self.makeTensor(dev, count: tokens * H, dtype: .f32)
        let gate = try Self.makeTensor(dev, count: tokens, dtype: .f32)
        let act = try Self.makeTensor(dev, count: tokens * K * I, dtype: .f32)
        let out = try Self.makeTensor(dev, count: tokens * H, dtype: .f32)
        xVals.withUnsafeBytes { x.region.buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        idsVals.withUnsafeBytes { ids.region.buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        wtVals.withUnsafeBytes { wts.region.buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        shVals.withUnsafeBytes { shared.region.buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        gateVals.withUnsafeBytes { gate.region.buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        let (cb, enc) = try XCTUnwrap(hal.begin())
        try QWGemm.encodeMoEGateUpF32R1(enc, hal: hal, x: x, bank: guBank, ids: ids, out: act,
                                        rowsPerExpert: 2 * I, routes: K, tokens: tokens, fuseSiluFwht: true)
        try QWGemm.encodeMoEDownSharedCombineF32(enc, hal: hal, x: act, bank: dnBank, rowsPerRoute: H,
                                                 routes: K, weights: wts, shared: shared, gate: gate,
                                                 out: out, ids: ids, tokens: tokens)
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let outPtr = out.region.buffer.contents().assumingMemoryBound(to: Float.self)
        let kgH = H / group, kgI = I / group
        var maxAbsErr: Float = 0
        var maxRelErr: Float = 0
        for t in 0..<tokens {
            var expected = (0..<H).map { gateVals[t] * shVals[t * H + $0] }
            for r in 0..<K {
                let p = t * K + r
                let e = Int(idsVals[p])
                var rawAct = (0..<I).map { col -> Float in
                    let gv = Self.refA16Dot(x: xVals, xOff: t * H, q: guW.q, qOff: (e * 2 * I + col) * H,
                                            sc: guW.sc, off: guW.off, sOff: (e * 2 * I + col) * kgH, k: H, group: group, directBias: rotated)
                    let uv = Self.refA16Dot(x: xVals, xOff: t * H, q: guW.q, qOff: (e * 2 * I + I + col) * H,
                                            sc: guW.sc, off: guW.off, sOff: (e * 2 * I + I + col) * kgH, k: H, group: group, directBias: rotated)
                    return (gv / (1.0 + exp(-gv))) * uv
                }
                if rotated { rawAct = Self.fwht32(rawAct) }
                for row in 0..<H {
                    expected[row] += wtVals[p] * Self.refA16Dot(
                        x: rawAct, xOff: 0, q: dnW.q, qOff: (e * H + row) * I,
                        sc: dnW.sc, off: dnW.off, sOff: (e * H + row) * kgI, k: I, group: group, directBias: rotated)
                }
            }
            for row in 0..<H {
                let err = abs(outPtr[t * H + row] - expected[row])
                maxAbsErr = max(maxAbsErr, err)
                maxRelErr = max(maxRelErr, err / max(1.0, abs(expected[row])))
            }
        }
        if tokens == 1 {
            XCTAssertLessThan(maxAbsErr, 1e-3, "direct T=1 W4A8 g\(group) rot=\(rotated) maxErr=\(maxAbsErr)")
        }
        XCTAssertLessThan(maxRelErr, 1e-4, "direct T=\(tokens) W4A8 g\(group) rot=\(rotated) maxRelErr=\(maxRelErr)")
    }

    func testCompactG64AndG128() throws {
        try runCompactCase(group: 64, tokens: 1)
        try runCompactCase(group: 64, tokens: 8)
        try runCompactCase(group: 128, tokens: 1)
        try runCompactCase(group: 128, tokens: 8)
        try runDirectCase(group: 64, tokens: 1, rotated: false)
        try runDirectCase(group: 64, tokens: 1, rotated: true)
        try runDirectCase(group: 64, tokens: 4, rotated: false)
        try runDirectCase(group: 64, tokens: 4, rotated: true)
        try runDirectCase(group: 64, tokens: 8, rotated: false)
        try runDirectCase(group: 64, tokens: 8, rotated: true)
        try runDirectCase(group: 128, tokens: 1, rotated: false)
        try runDirectCase(group: 256, tokens: 1, rotated: false)
    }

    func testNaxG64AndG128() throws {
        try runNaxCase(group: 64, tokens: 24, fusedSwiglu: true)
        try runNaxCase(group: 64, tokens: 64, fusedSwiglu: false)
        try runNaxCase(group: 64, tokens: 64, fusedSwiglu: true)
        try runNaxCase(group: 64, tokens: 96, fusedSwiglu: true)
        try runNaxCase(group: 128, tokens: 64, fusedSwiglu: true)
        try runNaxCase(group: 128, tokens: 96, fusedSwiglu: false)
        try runNaxCase(group: 128, tokens: 256, fusedSwiglu: true)
    }

    private static func copyInto<U>(_ dst: QWTensorValue, _ src: [U]) {
        let p = dst.region.buffer.contents()
        withExtendedLifetime(dst.region.buffer) {
            src.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let b = raw.baseAddress, !raw.isEmpty { p.copyMemory(from: b, byteCount: raw.count) }
            }
        }
    }

    func testDownSharedCombineRouteOutputAndColdAccumulation() throws {
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        let dev = hal.device
        let group = 64, E = 6, resE = 4, K = 3, H = 128, I = 128, T = 2
        let dnW = Self.fillWeights(seed: 191, e: E, n: H, k: I, group: group)
        let fullBank = try Self.makeBank(dev: dev, q: dnW.q, sc: dnW.sc, off: dnW.off, e: E, n: H, k: I, group: group, rotated: false)
        let resBank = try Self.makeBank(
            dev: dev, q: Array(dnW.q.prefix(resE * H * I)),
            sc: Array(dnW.sc.prefix(resE * H * (I / group))),
            off: Array(dnW.off.prefix(resE * H * (I / group))),
            e: resE, n: H, k: I, group: group, rotated: false
        )
        let coldE = E - resE
        let coldBank = try Self.makeBank(
            dev: dev, q: Array(dnW.q.suffix(coldE * H * I)),
            sc: Array(dnW.sc.suffix(coldE * H * (I / group))),
            off: Array(dnW.off.suffix(coldE * H * (I / group))),
            e: coldE, n: H, k: I, group: group, rotated: false
        )
        let xVals = (0..<(T * K * I)).map { sin(Float($0) * 0.13) * 0.5 }
        let rawIds: [Int32] = [0, 4, 2, 5, 1, 4]
        let wtVals: [Float] = [0.5, 0.3, 0.2, 0.25, 0.45, 0.3]
        let shVals = (0..<(T * H)).map { cos(Float($0) * 0.11) * 0.4 }
        let gateVals: [Float] = [0.6, 0.8]
        let xT = try Self.makeTensor(dev, count: T * K * I, dtype: .f32); Self.copyInto(xT, xVals)
        let idsT = try Self.makeTensor(dev, count: T * K, dtype: .i32); Self.copyInto(idsT, rawIds)
        let wtsT = try Self.makeTensor(dev, count: T * K, dtype: .f32); Self.copyInto(wtsT, wtVals)
        let shT = try Self.makeTensor(dev, count: T * H, dtype: .f32); Self.copyInto(shT, shVals)
        let gateT = try Self.makeTensor(dev, count: T, dtype: .f32); Self.copyInto(gateT, gateVals)
        let kgI = I / group
        func dot(_ e: Int, _ row: Int, _ xOff: Int) -> Float {
            Self.refA16Dot(x: xVals, xOff: xOff, q: dnW.q, qOff: (e * H + row) * I,
                           sc: dnW.sc, off: dnW.off, sOff: (e * H + row) * kgI, k: I, group: group, directBias: false)
        }

        let routeOut = try Self.makeTensor(dev, count: T * K * H, dtype: .f32)
        let (cb1, enc1) = try XCTUnwrap(hal.begin())
        try QWGemm.encodeMoEDownSharedCombineF32(
            enc1, hal: hal, x: xT, bank: fullBank, rowsPerRoute: H, routes: K,
            weights: wtsT, shared: shT, gate: gateT, out: routeOut, ids: idsT, tokens: T, routeOutput: true
        )
        hal.end(cb1, enc1); cb1.waitUntilCompleted(); XCTAssertNil(cb1.error)
        let rPtr = routeOut.region.buffer.contents().assumingMemoryBound(to: Float.self)
        withExtendedLifetime(routeOut.region.buffer) {
            for t in 0..<T {
                for r in 0..<K {
                    let e = Int(rawIds[t * K + r])
                    for row in 0..<H {
                        XCTAssertEqual(rPtr[(t * K + r) * H + row], dot(e, row, (t * K + r) * I), accuracy: 1e-3)
                    }
                }
            }
        }

        let splitOut = try Self.makeTensor(dev, count: T * H, dtype: .f32)
        let (cb2, enc2) = try XCTUnwrap(hal.begin())
        try QWGemm.encodeMoEDownSharedCombineF32(
            enc2, hal: hal, x: xT, bank: resBank, rowsPerRoute: H, routes: K,
            weights: wtsT, shared: shT, gate: gateT, out: splitOut, ids: idsT, tokens: T,
            coldBank: coldBank, tileFilter: .residentOnly
        )
        enc2.memoryBarrier(scope: .buffers)
        try QWGemm.encodeMoEDownSharedCombineF32(
            enc2, hal: hal, x: xT, bank: resBank, rowsPerRoute: H, routes: K,
            weights: wtsT, shared: shT, gate: gateT, out: splitOut, ids: idsT, tokens: T,
            coldBank: coldBank, tileFilter: .coldOnly
        )
        hal.end(cb2, enc2); cb2.waitUntilCompleted(); XCTAssertNil(cb2.error)
        let sPtr = splitOut.region.buffer.contents().assumingMemoryBound(to: Float.self)
        withExtendedLifetime(splitOut.region.buffer) {
            for t in 0..<T {
                for row in 0..<H {
                    var want = gateVals[t] * shVals[t * H + row]
                    for r in 0..<K { want += wtVals[t * K + r] * dot(Int(rawIds[t * K + r]), row, (t * K + r) * I) }
                    XCTAssertEqual(sPtr[t * H + row], want, accuracy: 2e-3)
                }
            }
        }
    }

    func testDownSharedCombineGroupLatentFiltering() throws {
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        let dev = hal.device
        let group = 64, E = 6, K = 3, H = 128, I = 128, T = 2
        let dnW = Self.fillWeights(seed: 199, e: E, n: H, k: I, group: group)
        let fullBank = try Self.makeBank(dev: dev, q: dnW.q, sc: dnW.sc, off: dnW.off, e: E, n: H, k: I, group: group, rotated: false)
        let xVals = (0..<(T * K * I)).map { sin(Float($0) * 0.13) * 0.5 }
        let wtVals: [Float] = [0.5, 0.3, 0.2, 0.25, 0.45, 0.3]
        let groupedIds: [Int32] = [0 | (0 << 16), 4 | (1 << 16), 2 | (0 << 16), 5 | (1 << 16), 1 | (0 << 16), 3 | (1 << 16)]
        let xT = try Self.makeTensor(dev, count: T * K * I, dtype: .f32); Self.copyInto(xT, xVals)
        let gIdsT = try Self.makeTensor(dev, count: T * K, dtype: .i32); Self.copyInto(gIdsT, groupedIds)
        let wtsT = try Self.makeTensor(dev, count: T * K, dtype: .f32); Self.copyInto(wtsT, wtVals)
        let dummy = try Self.makeTensor(dev, count: T * H, dtype: .f32)
        let grpOut = try Self.makeTensor(dev, count: T * 2 * H, dtype: .f32)
        let (cb, enc) = try XCTUnwrap(hal.begin())
        try QWGemm.encodeMoEDownSharedCombineF32(
            enc, hal: hal, x: xT, bank: fullBank, rowsPerRoute: H, routes: K,
            weights: wtsT, shared: dummy, gate: wtsT, out: grpOut, ids: gIdsT, tokens: T, numGroups: 2
        )
        hal.end(cb, enc); cb.waitUntilCompleted(); XCTAssertNil(cb.error)
        let gPtr = grpOut.region.buffer.contents().assumingMemoryBound(to: Float.self)
        let kgI = I / group
        withExtendedLifetime(grpOut.region.buffer) {
            for t in 0..<T {
                for g in 0..<2 {
                    for row in 0..<H {
                        var want: Float = 0
                        for r in 0..<K {
                            let packed = Int(groupedIds[t * K + r])
                            if ((packed >> 16) & 0x7F) == g {
                                let e = packed & 0xFFFF
                                let d = Self.refA16Dot(
                                    x: xVals, xOff: (t * K + r) * I, q: dnW.q, qOff: (e * H + row) * I,
                                    sc: dnW.sc, off: dnW.off, sOff: (e * H + row) * kgI,
                                    k: I, group: group, directBias: false
                                )
                                want += wtVals[t * K + r] * d
                            }
                        }
                        XCTAssertEqual(gPtr[(t * 2 + g) * H + row], want, accuracy: 2e-3)
                    }
                }
            }
        }
    }

    func testSWARFailClosedAndMoENaxSwigluUseNAXContract() throws {
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        let dev = hal.device
        let w4Blocks = try Self.makeTensor(dev, count: 4096 * 32, dtype: .f16)
        let w4View = try XCTUnwrap(QWWeightView(
            blocks: w4Blocks, n: 256, k: 128, containerKind: .w4a8Swiz(group: 64, rotated: false)
        ))
        XCTAssertTrue(QWGemm.supportsMoEGateUpNaxSwiglu(w4View, useNAX: true))
        XCTAssertFalse(QWGemm.supportsMoEGateUpNaxSwiglu(w4View, useNAX: false))

        let swarBlocks = try Self.makeTensor(dev, count: 4096 * 32, dtype: .f16)
        let swarView = try XCTUnwrap(QWWeightView(
            blocks: swarBlocks, n: 256, k: 128, containerKind: .swar(bits: 3, group: 64)
        ))
        XCTAssertTrue(QWGemm.supportsMoEGateUpNaxSwiglu(swarView, useNAX: true))
        XCTAssertTrue(QWGemm.supportsMoEGateUpNaxSwiglu(swarView, useNAX: false))

        let x = try Self.makeTensor(dev, count: 128, dtype: .f32)
        let ids = try Self.makeTensor(dev, count: 2, dtype: .i32)
        let wts = try Self.makeTensor(dev, count: 2, dtype: .f32)
        let out = try Self.makeTensor(dev, count: 256, dtype: .f32)
        let (cb, enc) = try XCTUnwrap(hal.begin())
        XCTAssertThrowsError(try QWGemm.encodeMoEGateUpF32R1(
            enc, hal: hal, x: x, bank: swarView, ids: ids, out: out,
            rowsPerExpert: 128, routes: 2, tokens: 1, fuseSiluFwht: true
        ))
        XCTAssertThrowsError(try QWGemm.encodeMoEDownSharedCombineF32(
            enc, hal: hal, x: x, bank: swarView, rowsPerRoute: 128, routes: 2,
            weights: wts, shared: out, gate: wts, out: out, ids: ids, tokens: 1
        ))
        hal.end(cb, enc); cb.waitUntilCompleted()
    }
}
