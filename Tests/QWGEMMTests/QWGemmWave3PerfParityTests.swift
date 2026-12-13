// QWGemmWave3PerfParityTests.swift — Wave 3 cross-M-family dispatch, f16 router, gather, dual out16, and SHVQ am2 parity tests.
import Foundation
import Metal
import XCTest
@testable import QWGEMM
import QWAlloc
import QWCore
import QWHAL
import QWQuant

final class QWGemmWave3PerfParityTests: XCTestCase {
    private func makeHal() throws -> QWHal {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Apple Silicon GPU")
        return try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
    }

    private func makeCaps(gpuCores: Int, apple9: Bool = true, apple10: Bool = false) -> QWDeviceCaps {
        QWDeviceCaps(
            name: "synthetic-\(gpuCores)c",
            familyApple7: true, familyApple8: true, familyApple9: apple9,
            familyApple10: apple10, familyApple11: false,
            unifiedMemory: true,
            maxWorkingSetBytes: 64 << 30, maxBufferLength: 16 << 30,
            gpuCores: gpuCores, threadsPerTG: 1024,
            measuredReadBWBps: nil, measuredL2BWBps: nil, isSimulated: false
        )
    }

    private func makeBuf<T>(_ hal: QWHal, _ values: [T], dtype: QWDType) throws -> (any MTLBuffer, QWTensorValue) {
        let len = max(values.count * MemoryLayout<T>.stride, 64)
        guard let buf = hal.device.makeBuffer(length: len, options: .storageModeShared) else {
            throw XCTSkip("MTLBuffer allocation failed")
        }
        let dst = buf.contents()
        withExtendedLifetime(buf) {
            values.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let base = raw.baseAddress, raw.count > 0 {
                    dst.copyMemory(from: base, byteCount: raw.count)
                }
            }
        }
        let tv = QWTensorValue(region: QWMRegion(buffer: buf, base: 0, length: len), offset: 0,
                               shape: QWTensorShape([max(1, values.count)], dtype))
        return (buf, tv)
    }

    private func readU16(_ buf: any MTLBuffer, count: Int) -> [UInt16] {
        let ptr = buf.contents().bindMemory(to: UInt16.self, capacity: count)
        return withExtendedLifetime(buf) { Array(UnsafeBufferPointer(start: ptr, count: count)) }
    }

    private func readU32(_ buf: any MTLBuffer, count: Int) -> [UInt32] {
        let ptr = buf.contents().bindMemory(to: UInt32.self, capacity: count)
        return withExtendedLifetime(buf) { Array(UnsafeBufferPointer(start: ptr, count: count)) }
    }

    private func readF32(_ buf: any MTLBuffer, count: Int) -> [Float] {
        let ptr = buf.contents().bindMemory(to: Float.self, capacity: count)
        return withExtendedLifetime(buf) { Array(UnsafeBufferPointer(start: ptr, count: count)) }
    }

    func testSelectDenseBmDropsTo16WhenNTilesUnderfillsCores() {
        let m3Max40 = makeCaps(gpuCores: 40, apple9: true, apple10: false)
        let m5Max40 = makeCaps(gpuCores: 40, apple9: true, apple10: true)
        let m5Ultra80 = makeCaps(gpuCores: 80, apple9: true, apple10: true)
        XCTAssertEqual(QWGemm.selectDenseSGBm(rows: 24, nTiles: 32, caps: m3Max40), 16)
        XCTAssertEqual(QWGemm.selectDenseSGBm(rows: 32, nTiles: 64, caps: m3Max40), 32)
        XCTAssertEqual(QWGemm.selectDenseNAXBm(rows: 24, nTiles: 32, caps: m5Max40), 16)
        XCTAssertEqual(QWGemm.selectDenseNAXBm(rows: 32, nTiles: 64, caps: m5Ultra80), 16)
        XCTAssertEqual(QWGemm.selectDenseNAXBm(rows: 32, nTiles: 80, caps: m5Ultra80), 32)
    }

    func testSelectIncumbentGemvRowsModeUltraNarrowN() {
        let ultra2048 = QWGemm.selectIncumbentGemvRowsMode(n: 2048, isMetal4TensorCapable: false, gpuCores: 80)
        XCTAssertEqual(ultra2048.nArg, 2048 | 0x8000_0000)
        XCTAssertEqual(ultra2048.tgCount, 256)
        let ultra1024 = QWGemm.selectIncumbentGemvRowsMode(n: 1024, isMetal4TensorCapable: false, gpuCores: 80)
        XCTAssertEqual(ultra1024.nArg, 1024)
        XCTAssertEqual(ultra1024.tgCount, 256)
    }

    func testRouterGemmF16MatchesF32BitExact() throws {
        let hal = try makeHal()
        let rows = 12, n = 64, k = 128
        let x16 = GEMMTestFixtures.makeFloats(count: rows * k, seedInit: 0x31, scale: 0.5).map { Float16($0) }
        let x32 = x16.map { Float($0) }
        let wVals = GEMMTestFixtures.makeFloats(count: n * k, seedInit: 0x57, scale: 0.25)
        let shW = GEMMTestFixtures.makeFloats(count: k, seedInit: 0x73, scale: 0.25)
        let (_, wT) = try makeBuf(hal, wVals, dtype: .f32)
        let (_, shWT) = try makeBuf(hal, shW, dtype: .f32)
        let (_, x16T) = try makeBuf(hal, x16, dtype: .f16)
        let (_, x32T) = try makeBuf(hal, x32, dtype: .f32)
        let (yRefB, yRefT) = try makeBuf(hal, [Float](repeating: 0, count: rows * n), dtype: .f32)
        let (yF16B, yF16T) = try makeBuf(hal, [Float](repeating: 0, count: rows * n), dtype: .f32)
        let (gRefB, gRefT) = try makeBuf(hal, [Float](repeating: 0, count: rows), dtype: .f32)
        let (gF16B, gF16T) = try makeBuf(hal, [Float](repeating: 0, count: rows), dtype: .f32)
        try GEMMTestFixtures.runStep(hal: hal) { enc in
            try QWGemm.encodeFnRouterGemm(enc, hal: hal, weight: wT, x: x32T, y: yRefT, rows: rows, n: n, k: k,
                                          shGateWeight: shWT, shGateOut: gRefT, exactFP32: true)
            try QWGemm.encodeFnRouterGemm(enc, hal: hal, weight: wT, x: x16T, y: yF16T, rows: rows, n: n, k: k,
                                          shGateWeight: shWT, shGateOut: gF16T, exactFP32: true)
        }
        XCTAssertEqual(readU32(yF16B, count: rows * n), readU32(yRefB, count: rows * n))
        XCTAssertEqual(readU32(gF16B, count: rows), readU32(gRefB, count: rows))
    }

    func testMoEGatherXVectorizedF16ToBF16BitExact() throws {
        let hal = try makeHal()
        let tokens = 6, pairs = 12, k = 128
        let x16 = GEMMTestFixtures.makeFloats(count: tokens * k, seedInit: 0x91, scale: 2.0).map { Float16($0) }
        let sortedTok: [Int32] = [0, 3, -1, 5, 2, 1, 4, 0, 5, -1, 2, 3]
        let (_, xT) = try makeBuf(hal, x16, dtype: .f16)
        let (_, tokT) = try makeBuf(hal, sortedTok, dtype: .i32)
        let (outB, outT) = try makeBuf(hal, [UInt16](repeating: 0, count: pairs * k), dtype: .bf16)
        try GEMMTestFixtures.runStep(hal: hal) { enc in
            try QWGemmFP.encodeMoEGatherX(enc, hal: hal, x: QWFPBufferSlice(xT), sortedTok: tokT,
                                          xSorted: QWFPBufferSlice(outT), totalPairs: pairs, k: k,
                                          inDtype: .f16, outDtype: .bf16)
        }
        let got = readU16(outB, count: pairs * k)
        for s in 0..<pairs {
            let tok = Int(sortedTok[s])
            for c in 0..<k {
                let expected: UInt16
                if tok < 0 {
                    expected = 0
                } else {
                    let bits = Float(x16[tok * k + c]).bitPattern
                    let roundBias = UInt32(0x7FFF) + ((bits >> 16) & 1)
                    expected = UInt16((bits &+ roundBias) >> 16)
                }
                XCTAssertEqual(got[s * k + c], expected, "mismatch at s=\(s) c=\(c)")
            }
        }
    }

    func testMoEDownReduceCombineBF16DualOut16BitExact() throws {
        let hal = try makeHal()
        let tokens = 4, topK = 2, hidden = 128
        let pairs = tokens * topK
        let dnVals = GEMMTestFixtures.makeFloats(count: pairs * hidden, seedInit: 0xA5, scale: 0.5)
        let wtsVals = GEMMTestFixtures.makeFloats(count: pairs, seedInit: 0xB3, scale: 0.5)
        let shVals = GEMMTestFixtures.makeFloats(count: tokens * hidden, seedInit: 0xC7, scale: 0.5)
        let gateVals = GEMMTestFixtures.makeFloats(count: tokens, seedInit: 0xD9, scale: 0.5)
        let invPerm: [Int32] = (0..<Int32(pairs)).map { Int32(pairs - 1) - $0 }
        let (_, dnT) = try makeBuf(hal, dnVals, dtype: .f32)
        let (_, invT) = try makeBuf(hal, invPerm, dtype: .i32)
        let (_, wtsT) = try makeBuf(hal, wtsVals, dtype: .f32)
        let (_, shT) = try makeBuf(hal, shVals, dtype: .f32)
        let (_, gateT) = try makeBuf(hal, gateVals, dtype: .f32)
        let (out32B, out32T) = try makeBuf(hal, [Float](repeating: 0, count: tokens * hidden), dtype: .f32)
        let (out16B, out16T) = try makeBuf(hal, [Float16](repeating: 0, count: tokens * hidden), dtype: .f16)
        try GEMMTestFixtures.runStep(hal: hal) { enc in
            try QWGemmFP.encodeMoEDownReduceCombineBF16(
                enc, hal: hal, dnAcc: QWFPBufferSlice(dnT), invPerm: QWFPBufferSlice(invT),
                weights: QWFPBufferSlice(wtsT), shared: QWFPBufferSlice(shT),
                gate: QWFPBufferSlice(gateT), out: QWFPBufferSlice(out32T),
                hidden: hidden, topK: topK, tokens: tokens,
                inDtype: .f32, outDtype: .f32, sharedDtype: .f32,
                out16: QWFPBufferSlice(out16T))
        }
        let got32 = readF32(out32B, count: tokens * hidden)
        let got16 = readU16(out16B, count: tokens * hidden)
        for i in 0..<(tokens * hidden) {
            XCTAssertEqual(got16[i], Float16(got32[i]).bitPattern, "dual out16 mismatch at \(i)")
        }
    }

    func testSHVQ4Argmax6RowsUsesAm2Parity() throws {
        let hal = try makeHal()
        let rows = 6, n = 128, k = 128
        let kind: QWWeightView.ContainerKind = .shvq(bits: 4, group: 32)
        let rowBytes = kind.rowBytes(k: k)
        var rawW = [UInt8](repeating: 0, count: n * rowBytes)
        var seed: UInt32 = 0x51A4
        for r in 0..<n {
            for g in 0..<(k / 32) {
                let off = r * rowBytes + g * (rowBytes / (k / 32))
                let sc = Float16(0.0625 * Float(1 + (r + g) % 4)).bitPattern
                rawW[off] = UInt8(sc & 0xFF)
                rawW[off + 1] = UInt8(sc >> 8)
                for b in 2..<(rowBytes / (k / 32)) {
                    seed = seed &* 1664525 &+ 1013904223
                    rawW[off + b] = UInt8((seed >> 16) & 0xFF)
                }
            }
        }
        let (_, wBufT) = try makeBuf(hal, rawW, dtype: .f16)
        let weight = try XCTUnwrap(QWWeightView(blocks: wBufT, n: n, k: k, containerKind: kind))
        let xVals = GEMMTestFixtures.makeFloats(count: rows * k, seedInit: 0x77, scale: 0.5)
        let (_, xT) = try makeBuf(hal, xVals, dtype: .f32)
        let slots = (n + 15) / 16
        let (yBatchB, yBatchT) = try makeBuf(hal, [Float](repeating: 0, count: rows * n), dtype: .f32)
        let (yRefB, yRefT) = try makeBuf(hal, [Float](repeating: 0, count: rows * n), dtype: .f32)
        let (_, hiB) = try makeBuf(hal, [UInt32](repeating: 0, count: rows * slots), dtype: .i32)
        let (_, loB) = try makeBuf(hal, [UInt32](repeating: 0, count: rows * slots), dtype: .i32)
        let (tokBatchB, tokBatchT) = try makeBuf(hal, [Int32](repeating: -1, count: rows), dtype: .i32)
        let (tokRefB, tokRefT) = try makeBuf(hal, [Int32](repeating: -1, count: rows), dtype: .i32)
        try GEMMTestFixtures.runStep(hal: hal) { enc in
            try QWGemm.encodeHQ4F32V4Argmax(enc, hal: hal, weight: weight, x: xT, y: yBatchT,
                                             keysHi: hiB, keysLo: loB, rows: rows, writeLogits: true)
            enc.memoryBarrier(scope: .buffers)
            try QWGemm.encodeArgmaxFin(enc, hal: hal, keysHi: hiB, keysLo: loB, token: tokBatchT, slots: slots, rows: rows)
            for r in 0..<rows {
                let xR = xT.slice(byteOffset: r * k * 4, count: k, dtype: .f32)
                let yR = yRefT.slice(byteOffset: r * n * 4, count: n, dtype: .f32)
                let hiR = hiB.slice(byteOffset: r * slots * 4, count: slots, dtype: .i32)
                let loR = loB.slice(byteOffset: r * slots * 4, count: slots, dtype: .i32)
                let tokR = tokRefT.slice(byteOffset: r * 4, count: 1, dtype: .i32)
                enc.memoryBarrier(scope: .buffers)
                try QWGemm.encodeHQ4F32V4Argmax(enc, hal: hal, weight: weight, x: xR, y: yR,
                                                 keysHi: hiR, keysLo: loR, rows: 1, writeLogits: true)
                enc.memoryBarrier(scope: .buffers)
                try QWGemm.encodeArgmaxFin(enc, hal: hal, keysHi: hiR, keysLo: loR, token: tokR, slots: slots, rows: 1)
            }
        }
        XCTAssertEqual(readU32(tokBatchB, count: rows), readU32(tokRefB, count: rows))
        let gotBits = readU32(yBatchB, count: rows * n)
        let refBits = readU32(yRefB, count: rows * n)
        // Rows 4..5 run the am2 kernel (rows4_m2_f32) and must match rows==1 bit-exact (0 ULP).
        for r in 4..<rows {
            for c in 0..<n {
                let idx = r * n + c
                XCTAssertEqual(gotBits[idx], refBits[idx], "SHVQ4 am2 row \(r) col \(c) must be 0-ULP exact")
            }
        }
        // Rows 0..3 run rows4_m4_f32 (fma vs mul+add in rows4_f32): allow <= 1 ULP.
        for i in 0..<(4 * n) {
            let ulp = abs(Int64(Int32(bitPattern: gotBits[i])) - Int64(Int32(bitPattern: refBits[i])))
            XCTAssertLessThanOrEqual(ulp, 1, "SHVQ4 m4 row mismatch > 1 ULP at \(i)")
        }
    }

    private func makeSynthHQ4(_ hal: QWHal, rows: Int, cols: Int, seedInit: UInt32) throws -> QWWeightView {
        let blocksPerRow = cols / 32
        var raw = [UInt8](repeating: 0, count: rows * blocksPerRow * 20)
        var seed = seedInit
        for b in 0..<(rows * blocksPerRow) {
            let off = b * 20
            let sc = Float16(0.05 * Float(1 + (b % 4))).bitPattern
            let bi = Float16(-0.35 * Float(1 + (b % 3))).bitPattern
            raw[off] = UInt8(sc & 0xFF); raw[off + 1] = UInt8(sc >> 8)
            raw[off + 2] = UInt8(bi & 0xFF); raw[off + 3] = UInt8(bi >> 8)
            for j in 4..<20 {
                seed = seed &* 1664525 &+ 1013904223
                raw[off + j] = UInt8((seed >> 16) & 0xFF)
            }
        }
        let (_, bufT) = try makeBuf(hal, raw, dtype: .f16)
        return try XCTUnwrap(QWWeightView(blocks: bufT, n: rows, k: cols, containerKind: .incumbentHQ4G32))
    }

    func testGroupLatentNG1CompactQWPParity() throws {
        let hal = try makeHal()
        let T = 4, H = 64, L = 64, E = 32, K = 2, I = 64, NG = 1
        let (_, routerT) = try makeBuf(hal, GEMMTestFixtures.makeFloats(count: E * H, seedInit: 0x11, scale: 0.2), dtype: .f32)
        let (_, labelsT) = try makeBuf(hal, [Int32](repeating: 0, count: E), dtype: .i32)
        let (_, xPlainT) = try makeBuf(hal, GEMMTestFixtures.makeFloats(count: T * H, seedInit: 0x22, scale: 0.4), dtype: .f32)
        let (_, xRotT) = try makeBuf(hal, GEMMTestFixtures.makeFloats(count: T * H, seedInit: 0x33, scale: 0.4), dtype: .f32)
        let weights = QWMoEOperator.Weights(
            router: routerT,
            gateUp: try makeSynthHQ4(hal, rows: E * 2 * I, cols: L, seedInit: 0x41),
            down: try makeSynthHQ4(hal, rows: E * L, cols: I, seedInit: 0x52),
            latentD: try makeSynthHQ4(hal, rows: NG * L, cols: H, seedInit: 0x63),
            latentU: try makeSynthHQ4(hal, rows: NG * H, cols: L, seedInit: 0x74),
            latentLabels: labelsT, numLatentGroups: NG, latentDim: L,
            hidden: H, experts: E, topK: K, intermediate: I, sharedIntermediate: 0,
            normTopK: true, reuseExpertsAcrossTokens: false)
        let (_, logitsT) = try makeBuf(hal, [Float](repeating: 0, count: T * E), dtype: .f32)
        let (_, idxT) = try makeBuf(hal, [Int32](repeating: 0, count: T * K), dtype: .i32)
        let (_, wtsT) = try makeBuf(hal, [Float](repeating: 0, count: T * K), dtype: .f32)
        let (_, gu32T) = try makeBuf(hal, [Float](repeating: 0, count: T * K * 2 * I), dtype: .f32)
        let (_, act32T) = try makeBuf(hal, [Float](repeating: 0, count: T * K * I), dtype: .f32)
        let (_, sharedT) = try makeBuf(hal, [Float](repeating: 0, count: T * H), dtype: .f32)
        let (_, gateT) = try makeBuf(hal, [Float](repeating: 0, count: T), dtype: .f32)
        let (_, dnAccT) = try makeBuf(hal, [Float](repeating: 0, count: T * K * L), dtype: .f32)
        let (_, expOffT) = try makeBuf(hal, [Int32](repeating: 0, count: E + 1), dtype: .i32)
        let (_, sPairT) = try makeBuf(hal, [Int32](repeating: 0, count: T * K), dtype: .i32)
        let (_, sTokT) = try makeBuf(hal, [Int32](repeating: 0, count: T * K), dtype: .i32)
        let (_, actExpT) = try makeBuf(hal, [Int32](repeating: 0, count: E), dtype: .i32)
        let (_, actIndT) = try makeBuf(hal, [UInt32](repeating: 0, count: 16), dtype: .i32)
        let (_, gIdsT) = try makeBuf(hal, [Int32](repeating: 0, count: T * NG), dtype: .i32)
        let (_, onesT) = try makeBuf(hal, [Float](repeating: 1, count: T * NG), dtype: .f32)
        let (_, xLatT) = try makeBuf(hal, [Float](repeating: 0, count: T * NG * L), dtype: .f32)
        let (_, zLatT) = try makeBuf(hal, [Float](repeating: 0, count: T * NG * L), dtype: .f32)
        let (outRefB, outRefT) = try makeBuf(hal, [Float](repeating: 0, count: T * H), dtype: .f32)
        let (outCmpB, outCmpT) = try makeBuf(hal, [Float](repeating: 0, count: T * H), dtype: .f32)
        func run(compact: Bool, out: QWTensorValue) throws {
            let s = QWMoEOperator.Scratch(
                xRot32: xRotT, xPlain32: xPlainT, logits: logitsT, idx: idxT, wts: wtsT,
                gu32: gu32T, act32: act32T, guSh32: nil, actSh32: nil,
                shared: sharedT, gate: gateT,
                expOff: compact ? expOffT : nil, sortedPair: compact ? sPairT : nil,
                sortedTok: compact ? sTokT : nil, invPerm: nil,
                tileE: nil, tileR: nil, tileCount: nil,
                gu16: nil, dnHi: nil, dnAcc: dnAccT, naxX16: nil,
                groupIds: gIdsT, onesRoute: onesT, xLatent32: xLatT, zLatent32: zLatT,
                maxTileWidth: 0,
                activeExperts: compact ? actExpT : nil, activeIndirect: compact ? actIndT : nil)
            try GEMMTestFixtures.runStep(hal: hal) { enc in
                var e = enc
                try QWMoEOperator.encodeResident(
                    &e, hal: hal, weights: weights, scratch: s,
                    input: .f32PreRotated(plain: xPlainT, rotated: xRotT, prefillPrecast16: nil),
                    out32: out, rows: T, supportsGroupedNaxPrefill: false, concurrentBarriers: true)
            }
        }
        try run(compact: false, out: outRefT)
        try run(compact: true, out: outCmpT)
        let ref = readU32(outRefB, count: T * H), got = readU32(outCmpB, count: T * H)
        XCTAssertTrue(got.contains { $0 != 0 }, "GroupLatent NG==1 compact output must be non-zero")
        XCTAssertEqual(got, ref, "GroupLatent NG==1 compact QWP must match r1+combine bit-exact")
    }
}
