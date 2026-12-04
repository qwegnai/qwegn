// QWGDNThreadgroupFallbackTests.swift — 0-ULP parity across clamped threadgroup sizes (128/256/512/1024).
import XCTest
import Metal
import Foundation
@testable import QWGDN
import QWCore
import QWHAL
import QWAlloc

final class QWGDNThreadgroupFallbackTests: XCTestCase {
    private func makeHal() throws -> QWHal {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("no Metal device") }
        return try QWHal(geometry: .qwen38_27b)
    }

    private func alloc<T>(_ region: QWSubAllocator, _ shape: QWTensorShape, _ values: [T]) throws -> QWTensorValue {
        let tv = try region.allocate(shape)
        values.withUnsafeBytes { raw in
            _ = memcpy(tv.region.buffer.contents().advanced(by: tv.region.base + tv.offset),
                       raw.baseAddress!, values.count * MemoryLayout<T>.stride)
        }
        return tv
    }

    private func bytes(of tv: QWTensorValue) -> Data {
        let ptr = tv.region.buffer.contents().advanced(by: tv.region.base + tv.offset)
        return Data(bytes: ptr, count: tv.bytes)
    }

    func testGDNDecodeAndReplayParityAcrossThreadgroupWidths() throws {
        let hal = try makeHal()
        let vh = 48, hd = 128, qkv = 10240, zCh = 6144
        let yF16 = (0..<qkv).map { Float16(sin(Float($0) * 0.013) * 0.25) }
        let zF16 = (0..<zCh).map { Float16(cos(Float($0) * 0.017) * 0.4) }
        let wF16 = (0..<hd).map { Float16(0.8 + 0.2 * sin(Float($0) * 0.09)) }
        let beta = (0..<vh).map { 0.15 + 0.6 * Float($0) / Float(vh) }
        let glog = (0..<vh).map { -0.05 - 0.3 * Float($0 % 7) / 7.0 }
        let s0 = (0..<(vh * hd * hd)).map { sin(Float($0) * 0.0031) * 0.1 }

        let psoRec = try hal.pipeline("qwg_gdn_recurrent")
        let psoRep = try hal.pipeline("qwg_gdn_replay_state")
        let widths = [128, 256, 384, 512, 640, 896, 1024].filter { $0 <= min(psoRec.maxTotalThreadsPerThreadgroup, psoRep.maxTotalThreadsPerThreadgroup) }
        XCTAssertTrue(widths.contains(128))

        var recOutputs: [(Data, Data)] = []
        var repStates: [Data] = []
        for wCap in widths {
            let dec = try QWGDNDecode(hal: hal)
            let arena = try QWArena(hal: hal, weights: 64 << 10, activations: 4 << 20, kv: 0, gdnStates: 16 << 20)
            let act = arena.activationsRegion()
            let stReg = arena.gdnRegion()

            let yT = try alloc(act, QWTensorShape([qkv], .f16), yF16)
            let zT = try alloc(act, QWTensorShape([zCh], .f16), zF16)
            let wT = try alloc(act, QWTensorShape([hd], .f16), wF16)
            let bT = try alloc(act, QWTensorShape([vh], .f32), beta)
            let gT = try alloc(act, QWTensorShape([vh], .f32), glog)
            let oT = try act.allocate(QWTensorShape([zCh], .f16))
            let oScrT = try act.allocate(QWTensorShape([zCh], .f32))
            let stRec = try alloc(stReg, QWTensorShape([vh, hd, hd], .f32), s0)
            let stRep = try alloc(stReg, QWTensorShape([vh, hd, hd], .f32), s0)

            guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
            try QWHalSimulation.$maxThreadsPerThreadgroup.withValue(wCap) {
                try dec.encode(enc, y: yT, betas: bT, glog: gT, state: stRec, z: zT, w: wT, o: oT, oScratch: oScrT)
                try dec.encodeStateReplay(enc, y: yT, betas: bT, glog: gT, state: stRep)
            }
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            recOutputs.append((bytes(of: oT), bytes(of: stRec)))
            repStates.append(bytes(of: stRep))
        }
        for i in 1..<widths.count {
            XCTAssertEqual(recOutputs[i].0, recOutputs[0].0, "recurrent output mismatch at width \(widths[i])")
            XCTAssertEqual(recOutputs[i].1, recOutputs[0].1, "recurrent state mismatch at width \(widths[i])")
            XCTAssertEqual(repStates[i], repStates[0], "replay state mismatch at width \(widths[i])")
        }
    }

    func testGDNBatchRowsAndRollbackParityAcrossThreadgroupWidths() throws {
        let hal = try makeHal()
        let vh = 48, hd = 128, qkv = 10240, zCh = 6144, rows = 3
        let yF16 = (0..<(rows * qkv)).map { Float16(sin(Float($0) * 0.011) * 0.25) }
        let zF16 = (0..<(rows * zCh)).map { Float16(cos(Float($0) * 0.019) * 0.35) }
        let wF16 = (0..<hd).map { Float16(0.9 + 0.1 * cos(Float($0) * 0.07)) }
        let beta = (0..<(rows * vh)).map { 0.2 + 0.5 * Float($0 % vh) / Float(vh) }
        let glog = (0..<(rows * vh)).map { -0.04 - 0.2 * Float($0 % 5) / 5.0 }
        let s0 = (0..<(vh * hd * hd)).map { cos(Float($0) * 0.0029) * 0.1 }

        let psoRows = try hal.pipeline("qwg_gdn_recurrent_rows")
        let widths = [128, 256, 384, 512, 640, 896, 1024].filter { $0 <= psoRows.maxTotalThreadsPerThreadgroup }
        var rowOuts: [(Data, Data, Data)] = []
        var batchOuts: [(Data, Data)] = []
        for wCap in widths {
            let dec = try QWGDNDecode(hal: hal)
            let arena = try QWArena(hal: hal, weights: 64 << 10, activations: 8 << 20, kv: 0, gdnStates: 32 << 20)
            let act = arena.activationsRegion()
            let stReg = arena.gdnRegion()

            let yT = try alloc(act, QWTensorShape([rows * qkv], .f16), yF16)
            let zT = try alloc(act, QWTensorShape([rows * zCh], .f16), zF16)
            let wT = try alloc(act, QWTensorShape([hd], .f16), wF16)
            let bT = try alloc(act, QWTensorShape([rows * vh], .f32), beta)
            let gT = try alloc(act, QWTensorShape([rows * vh], .f32), glog)
            let oRows = try act.allocate(QWTensorShape([rows * zCh], .f16))
            let innov = try act.allocate(QWTensorShape([rows * zCh], .f32))
            let stIn = try alloc(stReg, QWTensorShape([vh, hd, hd], .f32), s0)
            let stFwd = try alloc(stReg, QWTensorShape([vh, hd, hd], .f32), s0)
            let stRolled = try act.allocate(QWTensorShape([vh * hd * hd], .f32))

            let oBatch = try act.allocate(QWTensorShape([2 * zCh], .f16))
            let stB0 = try alloc(stReg, QWTensorShape([vh, hd, hd], .f32), s0)
            let stB1 = try alloc(stReg, QWTensorShape([vh, hd, hd], .f32), s0)

            guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
            try QWHalSimulation.$maxThreadsPerThreadgroup.withValue(wCap) {
                try dec.encodeRows(enc, y: yT, betas: bT, glog: gT, state: stIn, zBase: zT, w: wT,
                                   o: oRows, innovation: innov, rows: rows, stateOut: stFwd)
                enc.memoryBarrier(scope: .buffers)
                try dec.encodeStateRollbackRows(enc, y: yT, innovation: innov, glog: gT,
                                                state: stFwd, rows: rows, stateOut: stRolled)
                try dec.encodeBatch(enc, y: yT, yStride: qkv, betas: bT, betasStride: vh,
                                    glog: gT, glogStride: vh, states: [stB0, stB1],
                                    z: zT, zStride: zCh, w: wT, o: oBatch, oStride: zCh)
            }
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            rowOuts.append((bytes(of: oRows), bytes(of: stFwd), bytes(of: stRolled)))
            batchOuts.append((bytes(of: oBatch), bytes(of: stB1)))
        }
        for i in 1..<widths.count {
            XCTAssertEqual(rowOuts[i].0, rowOuts[0].0, "rows out mismatch at \(widths[i])")
            XCTAssertEqual(rowOuts[i].1, rowOuts[0].1, "rows state mismatch at \(widths[i])")
            XCTAssertEqual(rowOuts[i].2, rowOuts[0].2, "rollback mismatch at \(widths[i])")
            XCTAssertEqual(batchOuts[i].0, batchOuts[0].0, "batch out mismatch at \(widths[i])")
            XCTAssertEqual(batchOuts[i].1, batchOuts[0].1, "batch state mismatch at \(widths[i])")
        }
    }

    func testGDNRecurrentK4MatchesK8BitExactIncludingOptionalOutputs() throws {
        let hal = try makeHal()
        let psoRec = try hal.pipeline("qwg_gdn_recurrent")
        let psoRecK4 = try hal.pipeline("qwg_gdn_recurrent_k4")
        let psoBatchK4 = try hal.pipeline("qwg_gdn_recurrent_batch_k4")
        try XCTSkipIf(min(psoRec.maxTotalThreadsPerThreadgroup,
                          psoRecK4.maxTotalThreadsPerThreadgroup,
                          psoBatchK4.maxTotalThreadsPerThreadgroup) < 1024,
                      "1024-thread GDN baseline not supported on this device")

        let vh = 48, hd = 128, qkv = 10240, zCh = 6144, bRows = 2
        let yF16 = (0..<(bRows * qkv)).map { Float16(sin(Float($0) * 0.013) * 0.25) }
        let zF16 = (0..<(bRows * zCh)).map { Float16(cos(Float($0) * 0.017) * 0.4) }
        let wF16 = (0..<hd).map { Float16(0.8 + 0.2 * sin(Float($0) * 0.09)) }
        let beta = (0..<(bRows * vh)).map { 0.15 + 0.6 * Float($0 % vh) / Float(vh) }
        let glog = (0..<(bRows * vh)).map { -0.05 - 0.3 * Float($0 % 7) / 7.0 }
        let s0 = (0..<(vh * hd * hd)).map { sin(Float($0) * 0.0031) * 0.1 }

        func run(cap: Int) throws -> (o: Data, oScr: Data, ogs: Data, innov: Data, st: Data,
                                      bo: Data, boScr: Data, bst0: Data, bst1: Data) {
            let dec = try QWGDNDecode(hal: hal)
            let arena = try QWArena(hal: hal, weights: 64 << 10, activations: 8 << 20, kv: 0, gdnStates: 32 << 20)
            let act = arena.activationsRegion()
            let stReg = arena.gdnRegion()

            let yT = try alloc(act, QWTensorShape([bRows * qkv], .f16), yF16)
            let zT = try alloc(act, QWTensorShape([bRows * zCh], .f16), zF16)
            let wT = try alloc(act, QWTensorShape([hd], .f16), wF16)
            let bT = try alloc(act, QWTensorShape([bRows * vh], .f32), beta)
            let gT = try alloc(act, QWTensorShape([bRows * vh], .f32), glog)

            let oT = try act.allocate(QWTensorShape([zCh], .f16))
            let oScrT = try act.allocate(QWTensorShape([zCh], .f32))
            let ogsT = try act.allocate(QWTensorShape([vh], .f32))
            let innovT = try act.allocate(QWTensorShape([zCh], .f32))
            let stSingle = try alloc(stReg, QWTensorShape([vh, hd, hd], .f32), s0)

            let boT = try act.allocate(QWTensorShape([bRows * zCh], .f16))
            let boScrT = try act.allocate(QWTensorShape([bRows * zCh], .f32))
            let bst0 = try alloc(stReg, QWTensorShape([vh, hd, hd], .f32), s0)
            let bst1 = try alloc(stReg, QWTensorShape([vh, hd, hd], .f32), s0)

            guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
            try QWHalSimulation.$maxThreadsPerThreadgroup.withValue(cap) {
                try dec.encode(enc,
                               y: yT.slice(byteOffset: 0, count: qkv, dtype: .f16),
                               betas: bT.slice(byteOffset: 0, count: vh, dtype: .f32),
                               glog: gT.slice(byteOffset: 0, count: vh, dtype: .f32),
                               state: stSingle,
                               z: zT.slice(byteOffset: 0, count: zCh, dtype: .f16),
                               w: wT, o: oT, oScratch: oScrT,
                               outGroupSum: ogsT, innovation: innovT)
                try dec.encodeBatch(enc, y: yT, yStride: qkv, betas: bT, betasStride: vh,
                                    glog: gT, glogStride: vh, states: [bst0, bst1],
                                    z: zT, zStride: zCh, w: wT, o: boT, oStride: zCh,
                                    oScratch: boScrT, oScratchStride: zCh)
            }
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            return (bytes(of: oT), bytes(of: oScrT), bytes(of: ogsT), bytes(of: innovT), bytes(of: stSingle),
                    bytes(of: boT), bytes(of: boScrT), bytes(of: bst0), bytes(of: bst1))
        }

        let k8 = try run(cap: 1024)
        let k4 = try run(cap: 512)
        XCTAssertEqual(k4.o, k8.o)
        XCTAssertEqual(k4.oScr, k8.oScr)
        XCTAssertEqual(k4.ogs, k8.ogs)
        XCTAssertEqual(k4.innov, k8.innov)
        XCTAssertEqual(k4.st, k8.st)
        XCTAssertEqual(k4.bo, k8.bo)
        XCTAssertEqual(k4.boScr, k8.boScr)
        XCTAssertEqual(k4.bst0, k8.bst0)
        XCTAssertEqual(k4.bst1, k8.bst1)
    }

    func testGDNF32ParityAcrossThreadgroupWidths() throws {
        let hal = try makeHal()
        let vh = 48, hd = 128, qkv = 10240, zCh = 6144, rows = 3
        let yF32 = (0..<(rows * qkv)).map { sin(Float($0) * 0.011) * 0.25 }
        let zF32 = (0..<(rows * zCh)).map { cos(Float($0) * 0.017) * 0.4 }
        let wF32 = (0..<hd).map { Float(0.85 + 0.15 * sin(Float($0) * 0.07)) }
        let beta = (0..<(rows * vh)).map { 0.15 + 0.6 * Float($0 % vh) / Float(vh) }
        let glog = (0..<(rows * vh)).map { -0.05 - 0.25 * Float($0 % 7) / 7.0 }
        let s0 = (0..<(vh * hd * hd)).map { sin(Float($0) * 0.0023) * 0.1 }

        let psoRows = try hal.pipeline("qwg_gdn_recurrent_rows_f32")
        let widths = [128, 256, 384, 512, 640, 896, 1024].filter { $0 <= psoRows.maxTotalThreadsPerThreadgroup }
        var stepOuts: [(Data, Data)] = []
        var rowsOuts: [(Data, Data)] = []
        for wCap in widths {
            let arena = try QWArena(hal: hal, weights: 64 << 10, activations: 8 << 20, kv: 0, gdnStates: 48 << 20)
            let act = arena.activationsRegion()
            let stReg = arena.gdnRegion()

            let yT = try alloc(act, QWTensorShape([rows * qkv], .f32), yF32)
            let zT = try alloc(act, QWTensorShape([rows * zCh], .f32), zF32)
            let wT = try alloc(act, QWTensorShape([hd], .f32), wF32)
            let bT = try alloc(act, QWTensorShape([rows * vh], .f32), beta)
            let gT = try alloc(act, QWTensorShape([rows * vh], .f32), glog)
            let outSingle = try act.allocate(QWTensorShape([zCh], .f32))
            let outMulti = try act.allocate(QWTensorShape([rows * zCh], .f32))
            let stSingle = try alloc(stReg, QWTensorShape([vh, hd, hd], .f32), s0)
            let stMulti = try alloc(stReg, QWTensorShape([vh, hd, hd], .f32), s0)
            let stR0 = try stReg.allocate(QWTensorShape([vh, hd, hd], .f32))
            let stR1 = try stReg.allocate(QWTensorShape([vh, hd, hd], .f32))
            let stR2 = try stReg.allocate(QWTensorShape([vh, hd, hd], .f32))

            guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
            try QWHalSimulation.$maxThreadsPerThreadgroup.withValue(wCap) {
                try QWGDNF32.encodeRecurrentF32(
                    enc, hal: hal,
                    y: yT.slice(byteOffset: 0, count: qkv, dtype: .f32),
                    betas: bT.slice(byteOffset: 0, count: vh, dtype: .f32),
                    glog: gT.slice(byteOffset: 0, count: vh, dtype: .f32),
                    state: stSingle,
                    z: zT.slice(byteOffset: 0, count: zCh, dtype: .f32),
                    normWeight: wT, out: outSingle)
                try QWGDNF32.encodeRecurrentRowsF32(
                    enc, hal: hal, y: yT, betas: bT, glog: gT,
                    state: stMulti, stateRow0: stR0, stateRow1: stR1, stateRow2: stR2,
                    z: zT, zStride: zCh, normWeight: wT, out: outMulti,
                    rows: rows)
            }
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            stepOuts.append((bytes(of: outSingle), bytes(of: stSingle)))
            rowsOuts.append((bytes(of: outMulti), bytes(of: stR2)))
        }
        for i in 1..<widths.count {
            XCTAssertEqual(stepOuts[i].0, stepOuts[0].0, "f32 single out mismatch at \(widths[i])")
            XCTAssertEqual(stepOuts[i].1, stepOuts[0].1, "f32 single state mismatch at \(widths[i])")
            XCTAssertEqual(rowsOuts[i].0, rowsOuts[0].0, "f32 rows out mismatch at \(widths[i])")
            XCTAssertEqual(rowsOuts[i].1, rowsOuts[0].1, "f32 rows state mismatch at \(widths[i])")
        }
    }

    func testEncodeRowsK4ParityAndSuffixMaskTriggers() throws {
        let hal = try makeHal()
        let vh = 48, hd = 128, qkv = 10240, zCh = 6144
        let psoRows = try hal.pipeline("qwg_gdn_recurrent_rows")
        let psoRowsK4 = try hal.pipeline("qwg_gdn_recurrent_rows_k4")
        let caps = [128, 256, 512].filter { $0 <= psoRows.maxTotalThreadsPerThreadgroup }
        XCTAssertTrue(caps.contains(128))
        let hasK4Width = min(psoRows.maxTotalThreadsPerThreadgroup, psoRowsK4.maxTotalThreadsPerThreadgroup) >= 512

        func runCase(
            rows: Int,
            cap: Int,
            distinctStateOut: Bool,
            withInnovation: Bool,
            mutateY: ((inout [Float16]) -> Void)? = nil,
            mutateGlog: ((inout [Float]) -> Void)? = nil
        ) throws -> (o: Data, innov: Data?, stOut: Data, mask: UInt32) {
            var yF16 = (0..<(rows * qkv)).map { Float16(sin(Float($0) * 0.011) * 0.22) }
            let zF16 = (0..<(rows * zCh)).map { Float16(cos(Float($0) * 0.017) * 0.35) }
            let wF16 = (0..<hd).map { Float16(0.82 + 0.18 * sin(Float($0) * 0.09)) }
            let beta = (0..<(rows * vh)).map { 0.15 + 0.6 * Float($0 % vh) / Float(vh) }
            var glog = (0..<(rows * vh)).map { -0.04 - 0.12 * Float($0 % 7) / 7.0 }
            let s0 = (0..<(vh * hd * hd)).map { sin(Float($0) * 0.0029) * 0.08 }
            mutateY?(&yF16)
            mutateGlog?(&glog)

            let dec = try QWGDNDecode(hal: hal)
            let arena = try QWArena(hal: hal, weights: 64 << 10, activations: 8 << 20, kv: 0, gdnStates: 32 << 20)
            let act = arena.activationsRegion()
            let stReg = arena.gdnRegion()

            let yT = try alloc(act, QWTensorShape([rows * qkv], .f16), yF16)
            let zT = try alloc(act, QWTensorShape([rows * zCh], .f16), zF16)
            let wT = try alloc(act, QWTensorShape([hd], .f16), wF16)
            let bT = try alloc(act, QWTensorShape([rows * vh], .f32), beta)
            let gT = try alloc(act, QWTensorShape([rows * vh], .f32), glog)
            let oT = try act.allocate(QWTensorShape([rows * zCh], .f16))
            let innovT = withInnovation ? try act.allocate(QWTensorShape([rows * zCh], .f32)) : nil
            let stIn = try alloc(stReg, QWTensorShape([vh, hd, hd], .f32), s0)
            let stOut = distinctStateOut ? try alloc(stReg, QWTensorShape([vh, hd, hd], .f32), s0) : nil
            let maskT = try alloc(act, QWTensorShape([1], .i32), [UInt32(0)])

            guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
            try QWHalSimulation.$maxThreadsPerThreadgroup.withValue(cap) {
                try dec.encodeRows(
                    enc, y: yT, betas: bT, glog: gT, state: stIn, zBase: zT, w: wT, o: oT,
                    innovation: innovT, rows: rows, zStride: zCh, stateOut: stOut, unstableSuffixMask: maskT
                )
            }
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let maskVal = maskT.region.pointer.advanced(by: maskT.offset).assumingMemoryBound(to: UInt32.self).pointee
            return (bytes(of: oT), innovT.map { bytes(of: $0) }, bytes(of: stOut ?? stIn), maskVal)
        }

        for rows in [1, 2, 4, 8] {
            for distinctStateOut in [false, true] {
                for withInnovation in [true, false] {
                    if !distinctStateOut && !withInnovation && rows != 4 { continue }
                    let ref = try runCase(rows: rows, cap: caps[0], distinctStateOut: distinctStateOut, withInnovation: withInnovation)
                    XCTAssertEqual(ref.mask, 0)
                    for cap in caps.dropFirst() {
                        let res = try runCase(rows: rows, cap: cap, distinctStateOut: distinctStateOut, withInnovation: withInnovation)
                        XCTAssertEqual(res.o, ref.o, "rows=\(rows) cap=\(cap) out mismatch")
                        XCTAssertEqual(res.innov, ref.innov, "rows=\(rows) cap=\(cap) innov mismatch")
                        XCTAssertEqual(res.stOut, ref.stOut, "rows=\(rows) cap=\(cap) state mismatch")
                        XCTAssertEqual(res.mask, ref.mask, "rows=\(rows) cap=\(cap) mask mismatch")
                    }
                }
            }
        }

        if hasK4Width {
            // Test all unstableSuffixMask triggers between baseline (128) and k4 (512).
            let refLow = try runCase(rows: 4, cap: 128, distinctStateOut: true, withInnovation: false,
                                     mutateGlog: { $0[2 * vh + 5] = -7.0 })
            let k4Low = try runCase(rows: 4, cap: 512, distinctStateOut: true, withInnovation: false,
                                    mutateGlog: { $0[2 * vh + 5] = -7.0 })
            XCTAssertEqual(refLow.mask, 0x7)
            XCTAssertEqual(k4Low.mask, refLow.mask)

            let refCum = try runCase(rows: 4, cap: 128, distinctStateOut: true, withInnovation: false,
                                     mutateGlog: { g in for r in 0..<4 { g[r * vh + 3] = -2.0 } })
            let k4Cum = try runCase(rows: 4, cap: 512, distinctStateOut: true, withInnovation: false,
                                    mutateGlog: { g in for r in 0..<4 { g[r * vh + 3] = -2.0 } })
            XCTAssertEqual(refCum.mask, 0x1)
            XCTAssertEqual(k4Cum.mask, refCum.mask)

            let refBadKey = try runCase(rows: 2, cap: 128, distinctStateOut: false, withInnovation: false,
                                        mutateY: { $0[1 * qkv + 2048 + 7] = .nan })
            let k4BadKey = try runCase(rows: 2, cap: 512, distinctStateOut: false, withInnovation: false,
                                       mutateY: { $0[1 * qkv + 2048 + 7] = .nan })
            XCTAssertEqual(refBadKey.mask, 0x3)
            XCTAssertEqual(k4BadKey.mask, refBadKey.mask)

            let refBadDelta = try runCase(rows: 4, cap: 128, distinctStateOut: false, withInnovation: false,
                                          mutateGlog: { $0[3 * vh + 11] = .infinity })
            let k4BadDelta = try runCase(rows: 4, cap: 512, distinctStateOut: false, withInnovation: false,
                                         mutateGlog: { $0[3 * vh + 11] = .infinity })
            XCTAssertEqual(refBadDelta.mask, 0xF)
            XCTAssertEqual(k4BadDelta.mask, refBadDelta.mask)
        }
    }
}
