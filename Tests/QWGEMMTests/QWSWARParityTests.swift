// QWSWARParityTests.swift — Parity tests for RowStrip16_SWAR (SWAR_W3_G64) dense, SwiGLU, head, and MoE kernels.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWQuant
import XCTest

final class QWSWARParityTests: XCTestCase {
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

    private static func makeHAL(forceSwigluRot: Bool = false) throws -> QWHal {
        let basis: QWWeightBasis = forceSwigluRot ? .rotated : .standard
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: basis)
        var specs: [QWHalPipelineSpec] = [
            QWHalPipelineSpec(name: "qwg_head_argmax_batched_fin"),
            QWHalPipelineSpec(name: "qwg_quant_a8_g64"),
            QWHalPipelineSpec(name: "qwg_moe_group_pairs_f32"),
            QWHalPipelineSpec(name: "qwg_moe_group_build_buckets_f32"),
        ]
        specs.append(contentsOf: QWGemmSWAR.requiredSpecs(
            bits: 3, useNAX: hal.caps.isMetal4TensorCapable, swigluRotated: false
        ))
        specs.append(contentsOf: QWGemmSWAR.requiredSpecs(
            bits: 3, useNAX: hal.caps.isMetal4TensorCapable, swigluRotated: true
        ))
        specs.append(contentsOf: QWGemmSWAR.requiredMoESpecs(
            bits: 3, useNAX: hal.caps.isMetal4TensorCapable
        ))
        specs.append(contentsOf: QWGemmW4A8.requiredMoESpecs(
            group: 64, bits: 4, useNAX: hal.caps.isMetal4TensorCapable
        ))
        try hal.prewarm(specs: specs)
        _ = try hal.prepareW4A8Scratch(maxRows: 512, maxK: 4096)
        hal.freezePipelines()
        return hal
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

    private static func makeSWARBank(
        dev: any MTLDevice, seed: UInt64, eCount: Int = 1, n: Int, k: Int
    ) throws -> (view: QWWeightView, wUnrot: [Float], sRowAll: [Float]) {
        var rng = RNG(s: seed)
        let nStrips = n / 16
        let kg = k / 64
        let stripBytes = QWSWARBlock.stripBytes(bits: 3, k: k)
        let slabBytes = nStrips * stripBytes
        let totalBytes = eCount * slabBytes
        let t = try makeTensor(dev, count: (totalBytes + 1) / 2, dtype: .f16)
        let ptr = t.region.buffer.contents()
        var wAll = [Float](repeating: 0, count: eCount * n * k)
        var sAll = [Float](repeating: 0, count: eCount * n)
        withExtendedLifetime(t.region.buffer) {
            for e in 0..<eCount {
                let ePtr = ptr.advanced(by: e * slabBytes)
                for bt in 0..<nStrips {
                    let sPtr = ePtr.advanced(by: bt * stripBytes)
                    for r in 0..<16 {
                        let sc = 0.002 + abs(rng.nextFloat(0.015))
                        sAll[e * n + bt * 16 + r] = sc
                        sPtr.storeBytes(of: sc.bitPattern.littleEndian, toByteOffset: r * 4, as: UInt32.self)
                    }
                    let tPtr = sPtr.advanced(by: QWSWARBlock.stripHeaderBytes)
                    for g in 0..<kg {
                        let gOff = g * QWSWARBlock.tileBytesW3K64
                        for lane in 0..<32 {
                            let c0 = rng.nextU32()
                            let c1 = rng.nextU32()
                            let fine = rng.nextU32()
                            tPtr.storeBytes(of: c0.littleEndian, toByteOffset: gOff + lane * 4, as: UInt32.self)
                            tPtr.storeBytes(of: c1.littleEndian, toByteOffset: gOff + 128 + lane * 4, as: UInt32.self)
                            tPtr.storeBytes(of: fine.littleEndian, toByteOffset: gOff + 256 + lane * 4, as: UInt32.self)
                        }
                    }
                }
                let dq = QWSWARBlock.dequantSlab(base: ePtr, nRows: n, kCols: k, bits: 3, rotated: false)
                let base = e * n * k
                for i in 0..<dq.count { wAll[base + i] = dq[i] }
            }
        }
        let view = try XCTUnwrap(QWWeightView(
            blocks: t, n: eCount * n, k: k,
            containerKind: .swar(bits: 3, group: 64)
        ))
        return (view, wAll, sAll)
    }

    private static func makeInput(_ dev: any MTLDevice, seed: UInt64, rows: Int, k: Int, dtype: QWDType = .f16) throws -> (t: QWTensorValue, vals: [Float]) {
        var rng = RNG(s: seed)
        var vals = [Float](repeating: 0, count: rows * k)
        let t = try makeTensor(dev, count: rows * k, dtype: dtype)
        withExtendedLifetime(t.region.buffer) {
            if dtype == .f16 {
                let p = t.region.buffer.contents().assumingMemoryBound(to: Float16.self)
                for i in 0..<vals.count {
                    let h = Float16(rng.nextFloat(1.5))
                    p[i] = h
                    vals[i] = Float(h)
                }
            } else {
                let p = t.region.buffer.contents().assumingMemoryBound(to: Float.self)
                for i in 0..<vals.count {
                    let v = rng.nextFloat(1.5)
                    p[i] = v
                    vals[i] = v
                }
            }
        }
        return (t, vals)
    }

    private static func quantPerRowRef(_ x: [Float], rows: Int, k: Int, fwht: Bool = false) -> (xq: [Int8], xsc: [Float]) {
        var xq = [Int8](repeating: 0, count: rows * k)
        var xsc = [Float](repeating: 0, count: rows)
        for m in 0..<rows {
            var row = Array(x[(m * k)..<((m + 1) * k)])
            if fwht {
                row.withUnsafeMutableBufferPointer { buf in
                    guard let p = buf.baseAddress else { return }
                    var off = 0
                    while off + 32 <= k {
                        QWQuant.fwht32OrthoBlock(p.advanced(by: off))
                        off += 32
                    }
                }
            }
            var amax: Float = 0
            for v in row { if v.isFinite { amax = max(amax, abs(v)) } }
            let sc = Float(Float16(max(amax / 127.0, 5.96046448e-8)))
            let inv = 1.0 / sc
            xsc[m] = sc
            for j in 0..<k {
                let q = max(-127.0, min(127.0, (row[j] * inv).rounded(.toNearestOrEven)))
                xq[m * k + j] = Int8(q)
            }
        }
        return (xq, xsc)
    }

    private static func refDotA8(
        xq: [Int8], xsc: [Float], w: [Float], sRow: [Float],
        m: Int, n: Int, k: Int, nBase: Int = 0, wBase: Int = 0, sBase: Int = 0
    ) -> [Float] {
        var out = [Float](repeating: 0, count: m * n)
        for r in 0..<m {
            let xs = xsc[r]
            for c in 0..<n {
                let scW = sRow[sBase + nBase + c]
                if scW == 0 { continue }
                let invW = 1.0 / scW
                var acc: Int = 0
                let wRow = wBase + (nBase + c) * k
                let xRow = r * k
                for j in 0..<k {
                    let qi = Int((w[wRow + j] * invW).rounded(.toNearestOrEven))
                    acc += qi * Int(xq[xRow + j])
                }
                out[r * n + c] = Float(acc) * (scW * xs)
            }
        }
        return out
    }

    private static func refDotA16(x: [Float], w: [Float], m: Int, n: Int, k: Int, wBase: Int = 0) -> [Float] {
        var out = [Float](repeating: 0, count: m * n)
        for r in 0..<m {
            for c in 0..<n {
                var acc: Double = 0
                for j in 0..<k { acc += Double(x[r * k + j]) * Double(w[wBase + c * k + j]) }
                out[r * n + c] = Float(acc)
            }
        }
        return out
    }

    private static func readFloats(_ t: QWTensorValue, count: Int) -> [Float] {
        let p = t.region.buffer.contents().advanced(by: t.region.base + t.offset)
        switch t.shape.dtype {
        case .f16:
            let hp = p.assumingMemoryBound(to: Float16.self)
            return (0..<count).map { Float(hp[$0]) }
        case .bf16:
            let bp = p.assumingMemoryBound(to: UInt16.self)
            return (0..<count).map { Float(bitPattern: UInt32(bp[$0]) << 16) }
        default:
            let fp = p.assumingMemoryBound(to: Float.self)
            return (0..<count).map { fp[$0] }
        }
    }

    private static func relRMSE(_ got: [Float], _ ref: [Float]) -> Float {
        var se: Double = 0
        var sr: Double = 0
        for i in 0..<min(got.count, ref.count) {
            let d = Double(got[i] - ref[i])
            se += d * d
            sr += Double(ref[i]) * Double(ref[i])
        }
        return Float((se / max(sr, 1e-12)).squareRoot())
    }

    private static func runEnc(_ hal: QWHal, _ body: (any MTLComputeCommandEncoder) throws -> Void) throws {
        guard let cb = hal.queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            throw XCTSkip("Could not create command encoder")
        }
        do {
            try body(enc)
        } catch {
            enc.endEncoding()
            throw error
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error { throw err }
    }

    func testDenseShapesDtypesAndKSplit() throws {
        let hal = try Self.makeHAL()
        let cases: [(Int, Int, Int, QWDType)] = [
            (1, 128, 64, .f16), (1, 128, 256, .f32), (1, 128, 4096, .f16),
            (2, 128, 256, .f16), (7, 128, 256, .bf16), (16, 128, 4096, .f16),
            (17, 1040, 256, .f16), (32, 128, 256, .f32), (64, 128, 256, .f16),
            (512, 64, 128, .f16),
        ]
        for (idx, (m, n, k, dtype)) in cases.enumerated() {
            let (w, wArr, sRow) = try Self.makeSWARBank(dev: hal.device, seed: UInt64(100 + idx), n: n, k: k)
            let (x, xArr) = try Self.makeInput(hal.device, seed: UInt64(200 + idx), rows: m, k: k)
            let y = try Self.makeTensor(hal.device, count: m * n, dtype: dtype)
            try Self.runEnc(hal) { enc in
                try QWGemmSWAR.encodeProjection(enc, hal: hal, weight: w, x: x, y: y, rows: m)
            }
            let got = Self.readFloats(y, count: m * n)
            let useA16 = QWGemmSWAR.usesDirectA16(rows: m, n: n, k: k, useNAX: hal.caps.isMetal4TensorCapable)
            let ref: [Float]
            if useA16 {
                ref = Self.refDotA16(x: xArr, w: wArr, m: m, n: n, k: k)
            } else {
                let (xq, xsc) = Self.quantPerRowRef(xArr, rows: m, k: k)
                ref = Self.refDotA8(xq: xq, xsc: xsc, w: wArr, sRow: sRow, m: m, n: n, k: k)
            }
            let rmse = Self.relRMSE(got, ref)
            let tol: Float = (dtype == .bf16) ? 5e-3 : 5e-4
            XCTAssertLessThanOrEqual(rmse, tol, "dense M=\(m) N=\(n) K=\(k) \(dtype) rmse=\(rmse)")
        }
    }

    func testSubviewNOverrideAndConcatBank() throws {
        let hal = try Self.makeHAL()
        let n = 128, k = 256, m = 16
        let (w, wArr, sRow) = try Self.makeSWARBank(dev: hal.device, seed: 303, n: n, k: k)
        let (x, xArr) = try Self.makeInput(hal.device, seed: 304, rows: m, k: k)
        let (xq, xsc) = Self.quantPerRowRef(xArr, rows: m, k: k)

        let yN = try Self.makeTensor(hal.device, count: m * 64, dtype: .f16)
        try Self.runEnc(hal) { enc in
            try QWGemmSWAR.encodeProjection(enc, hal: hal, weight: w, x: x, y: yN, rows: m, nOverride: 64)
        }
        let refN = Self.refDotA8(xq: xq, xsc: xsc, w: wArr, sRow: sRow, m: m, n: 64, k: k)
        XCTAssertLessThanOrEqual(Self.relRMSE(Self.readFloats(yN, count: m * 64), refN), 5e-4)

        let subOff = QWSWARBlock.slabBytes(bits: 3, n: 32, k: k)
        let subLen = QWSWARBlock.slabBytes(bits: 3, n: 64, k: k)
        let subBlocks = QWTensorValue(region: w.blocks.region, offset: w.blocks.offset + subOff,
                                      shape: QWTensorShape([subLen / 2], .f16))
        let sub = try XCTUnwrap(w.subview(blocks: subBlocks, n: 64, k: k))
        let ySub = try Self.makeTensor(hal.device, count: m * 64, dtype: .f16)
        try Self.runEnc(hal) { enc in
            try QWGemmSWAR.encodeProjection(enc, hal: hal, weight: sub, x: x, y: ySub, rows: m)
        }
        let refSub = Self.refDotA8(xq: xq, xsc: xsc, w: wArr, sRow: sRow, m: m, n: 64, k: k, nBase: 32)
        XCTAssertLessThanOrEqual(Self.relRMSE(Self.readFloats(ySub, count: m * 64), refSub), 5e-4)

        let stripBytes = QWSWARBlock.slabBytes(bits: 3, n: 32, k: k)
        let cat = try Self.makeTensor(hal.device, count: stripBytes, dtype: .f16)
        let srcPtr = w.blocks.region.buffer.contents()
        withExtendedLifetime(w.blocks.region.buffer) {
            withExtendedLifetime(cat.region.buffer) {
                cat.region.buffer.contents().copyMemory(from: srcPtr, byteCount: stripBytes)
                cat.region.buffer.contents().advanced(by: stripBytes)
                    .copyMemory(from: srcPtr.advanced(by: stripBytes * 2), byteCount: stripBytes)
            }
        }
        let catView = try XCTUnwrap(QWWeightView(blocks: cat, n: 64, k: k, containerKind: .swar(bits: 3, group: 64)))
        let yCat = try Self.makeTensor(hal.device, count: m * 64, dtype: .f16)
        try Self.runEnc(hal) { enc in
            try QWGemmSWAR.encodeProjection(enc, hal: hal, weight: catView, x: x, y: yCat, rows: m)
        }
        let gotCat = Self.readFloats(yCat, count: m * 64)
        let ref0 = Self.refDotA8(xq: xq, xsc: xsc, w: wArr, sRow: sRow, m: m, n: 32, k: k, nBase: 0)
        let ref1 = Self.refDotA8(xq: xq, xsc: xsc, w: wArr, sRow: sRow, m: m, n: 32, k: k, nBase: 64)
        var refCat = [Float](repeating: 0, count: m * 64)
        for r in 0..<m {
            for c in 0..<32 {
                refCat[r * 64 + c] = ref0[r * 32 + c]
                refCat[r * 64 + 32 + c] = ref1[r * 32 + c]
            }
        }
        XCTAssertLessThanOrEqual(Self.relRMSE(gotCat, refCat), 5e-4)
    }

    func testSkipQuantA8GranularitySafetyAndFuseFwht32() throws {
        let hal = try Self.makeHAL()
        let m = 16, n = 64, k = 128
        let (w, wArr, sRow) = try Self.makeSWARBank(dev: hal.device, seed: 401, n: n, k: k)
        let (x, xArr) = try Self.makeInput(hal.device, seed: 402, rows: m, k: k)
        let scratch = try XCTUnwrap(QWW4A8Scratch(device: hal.device, maxRows: m, maxK: k))
        let y1 = try Self.makeTensor(hal.device, count: m * n, dtype: .f16)
        let y2 = try Self.makeTensor(hal.device, count: m * n, dtype: .f16)

        try Self.runEnc(hal) { enc in
            let qPso = try hal.pipeline("qwg_quant_a8_g64")
            enc.setComputePipelineState(qPso)
            x.bind(enc, index: 0)
            enc.setBuffer(scratch.buffer, offset: scratch.xqOffset, index: 1)
            enc.setBuffer(scratch.buffer, offset: scratch.xscOffset, index: 2)
            enc.setBuffer(scratch.buffer, offset: scratch.xsumOffset, index: 3)
            var mks = SIMD4<UInt32>(UInt32(m), UInt32(k), UInt32(k), 0)
            enc.setBytes(&mks, length: 16, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (m + 31) / 32, height: k / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            scratch.recordQuantTag(xBuffer: x.region.buffer, xOffset: x.region.base + x.offset,
                                   rows: m, k: k, granularity: .group(64), flags: 0)
            enc.memoryBarrier(scope: .buffers)
            try QWGemmSWAR.encodeProjection(
                enc, hal: hal, weight: w, x: x, y: y1, rows: m,
                scratch: scratch, skipQuantA8: true
            )
            enc.memoryBarrier(scope: .buffers)
            try QWGemmSWAR.encodeProjection(
                enc, hal: hal, weight: w, x: x, y: y2, rows: m,
                scratch: scratch, skipQuantA8: true
            )
        }
        let (xq, xsc) = Self.quantPerRowRef(xArr, rows: m, k: k)
        let ref = Self.refDotA8(xq: xq, xsc: xsc, w: wArr, sRow: sRow, m: m, n: n, k: k)
        XCTAssertLessThanOrEqual(Self.relRMSE(Self.readFloats(y1, count: m * n), ref), 5e-4)
        XCTAssertLessThanOrEqual(Self.relRMSE(Self.readFloats(y2, count: m * n), ref), 5e-4)

        let yRot = try Self.makeTensor(hal.device, count: m * n, dtype: .f16)
        try Self.runEnc(hal) { enc in
            try QWGemmSWAR.encodeProjection(
                enc, hal: hal, weight: w, x: x, y: yRot, rows: m,
                scratch: scratch, fuseInputFwht32: true
            )
        }
        let (xqR, xscR) = Self.quantPerRowRef(xArr, rows: m, k: k, fwht: true)
        let refR = Self.refDotA8(xq: xqR, xsc: xscR, w: wArr, sRow: sRow, m: m, n: n, k: k)
        XCTAssertLessThanOrEqual(Self.relRMSE(Self.readFloats(yRot, count: m * n), refR), 5e-4)
    }

    func testSwiGLURotatedAndUnrotatedPlusRefusal() throws {
        let hal = try Self.makeHAL()
        let inter = 64, k = 128
        let (w, wArr, sRow) = try Self.makeSWARBank(dev: hal.device, seed: 501, n: 2 * inter, k: k)
        for m in [1, 4, 16, 32, 64] {
            let (x, xArr) = try Self.makeInput(hal.device, seed: UInt64(510 + m), rows: m, k: k)
            let useA16 = (m <= QWGemmSWAR.directA16MaxRows(useNAX: hal.caps.isMetal4TensorCapable))
            let guRef: [Float]
            if useA16 {
                guRef = Self.refDotA16(x: xArr, w: wArr, m: m, n: 2 * inter, k: k)
            } else {
                let (xq, xsc) = Self.quantPerRowRef(xArr, rows: m, k: k)
                guRef = Self.refDotA8(xq: xq, xsc: xsc, w: wArr, sRow: sRow, m: m, n: 2 * inter, k: k)
            }
            var actRef = [Float](repeating: 0, count: m * inter)
            for r in 0..<m {
                for c in 0..<inter {
                    let g = guRef[r * 2 * inter + c]
                    let u = guRef[r * 2 * inter + inter + c]
                    actRef[r * inter + c] = (g / (1.0 + exp(-g))) * u
                }
            }
            for rot in [false, true] {
                let out = try Self.makeTensor(hal.device, count: m * inter, dtype: .f16)
                try Self.runEnc(hal) { enc in
                    try QWGemmSWAR.encodeSwiGLU(
                        enc, hal: hal, weight: w, x: x, out16: out,
                        rows: m, intermediate: inter, rotateOut: rot
                    )
                }
                var want = actRef
                if rot {
                    want.withUnsafeMutableBufferPointer { buf in
                        guard let p = buf.baseAddress else { return }
                        var off = 0
                        while off + 32 <= buf.count {
                            QWQuant.fwht32OrthoBlock(p.advanced(by: off))
                            off += 32
                        }
                    }
                }
                let rmse = Self.relRMSE(Self.readFloats(out, count: m * inter), want)
                XCTAssertLessThanOrEqual(rmse, 1.5e-3, "SwiGLU M=\(m) rot=\(rot) rmse=\(rmse)")
            }
        }
        let (wOdd, _, _) = try Self.makeSWARBank(dev: hal.device, seed: 599, n: 2 * 48, k: k)
        let (xOdd, _) = try Self.makeInput(hal.device, seed: 600, rows: 4, k: k)
        let outOdd = try Self.makeTensor(hal.device, count: 4 * 48, dtype: .f16)
        XCTAssertThrowsError(try Self.runEnc(hal) { enc in
            try QWGemmSWAR.encodeSwiGLU(
                enc, hal: hal, weight: wOdd, x: xOdd, out16: outOdd,
                rows: 4, intermediate: 48, rotateOut: true
            )
        })
    }

    func testHeadArgmaxIdentity() throws {
        let hal = try Self.makeHAL()
        let vocab = 256, k = 128
        let (w, wArr, sRow) = try Self.makeSWARBank(dev: hal.device, seed: 701, n: vocab, k: k)
        for m in [1, 4, 8, 16] {
            let (x, xArr) = try Self.makeInput(hal.device, seed: UInt64(710 + m), rows: m, k: k)
            let slots = QWGemmSWAR.headArgmaxSlots(vocabN: vocab, rows: m, useNAX: hal.caps.isMetal4TensorCapable)
            let keysHi = try Self.makeTensor(hal.device, count: m * slots, dtype: .i32)
            let keysLo = try Self.makeTensor(hal.device, count: m * slots, dtype: .i32)
            let dummyY = try Self.makeTensor(hal.device, count: 256, dtype: .f32)
            let outIds = try Self.makeTensor(hal.device, count: m, dtype: .i32)
            try Self.runEnc(hal) { enc in
                let perRow = try QWGemmSWAR.encodeHeadStage1Argmax(
                    enc, hal: hal, weight: w, x: x, y: nil,
                    keysHi: keysHi, keysLo: keysLo, dummyY: dummyY,
                    rows: m, vocabN: vocab
                )
                enc.memoryBarrier(scope: .buffers)
                let finPso = try hal.pipeline("qwg_head_argmax_batched_fin")
                enc.setComputePipelineState(finPso)
                keysHi.bind(enc, index: 0)
                keysLo.bind(enc, index: 1)
                outIds.bind(enc, index: 2)
                var nSlotsU = UInt32(perRow)
                var rowsU = UInt32(m)
                enc.setBytes(&nSlotsU, length: 4, index: 3)
                enc.setBytes(&rowsU, length: 4, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: m, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: finPso.clampedSimdThreads(1024), height: 1, depth: 1))
            }
            let useA16 = (m <= QWGemmSWAR.directA16MaxRows(useNAX: hal.caps.isMetal4TensorCapable))
            let logits: [Float]
            if useA16 {
                logits = Self.refDotA16(x: xArr, w: wArr, m: m, n: vocab, k: k)
            } else {
                let (xq, xsc) = Self.quantPerRowRef(xArr, rows: m, k: k)
                logits = Self.refDotA8(xq: xq, xsc: xsc, w: wArr, sRow: sRow, m: m, n: vocab, k: k)
            }
            let gotPtr = outIds.region.buffer.contents().assumingMemoryBound(to: Int32.self)
            for r in 0..<m {
                var bestIdx = 0
                var bestVal = logits[r * vocab]
                for c in 1..<vocab where logits[r * vocab + c] > bestVal {
                    bestVal = logits[r * vocab + c]
                    bestIdx = c
                }
                XCTAssertEqual(Int(gotPtr[r]), bestIdx, "head argmax mismatch M=\(m) r=\(r)")
            }
        }
    }

    func testCompactMoEGateUpAndDown() throws {
        let hal = try Self.makeHAL()
        let eTot = 4, resE = 2, topK = 2, h = 128, inter = 64
        let (guRes, guResW, _) = try Self.makeSWARBank(dev: hal.device, seed: 801, eCount: resE, n: 2 * inter, k: h)
        let (guCold, guColdW, _) = try Self.makeSWARBank(dev: hal.device, seed: 802, eCount: eTot - resE, n: 2 * inter, k: h)
        let (dnRes, dnResW, _) = try Self.makeSWARBank(dev: hal.device, seed: 803, eCount: resE, n: h, k: inter)
        let (dnCold, dnColdW, _) = try Self.makeSWARBank(dev: hal.device, seed: 804, eCount: eTot - resE, n: h, k: inter)
        let (dnTailRes, dnTailResW, _) = try Self.makeSWARBank(dev: hal.device, seed: 805, eCount: resE, n: 96, k: inter)
        let (dnTailCold, dnTailColdW, _) = try Self.makeSWARBank(dev: hal.device, seed: 806, eCount: eTot - resE, n: 96, k: inter)
        for tCount in [1, 4, 8] {
            for applyFwht in [false, true] {
                let pairs = tCount * topK
                let (x, xArr) = try Self.makeInput(hal.device, seed: UInt64(820 + tCount), rows: tCount, k: h, dtype: .f32)
                let ids = try Self.makeTensor(hal.device, count: pairs, dtype: .i32)
                let idsArr = (0..<pairs).map { Int32(($0 * 3 + 1) % eTot) }
                ids.region.buffer.contents().assumingMemoryBound(to: Int32.self).update(from: idsArr, count: pairs)
                let eOff = try Self.makeTensor(hal.device, count: eTot + 1, dtype: .i32)
                let sPair = try Self.makeTensor(hal.device, count: pairs, dtype: .i32)
                let sTok = try Self.makeTensor(hal.device, count: pairs, dtype: .i32)
                let actExp = try Self.makeTensor(hal.device, count: eTot, dtype: .i32)
                let actInd = try Self.makeTensor(hal.device, count: 16, dtype: .i32)
                let actBuf = try Self.makeTensor(hal.device, count: pairs * inter, dtype: .f32)
                let dnBuf = try Self.makeTensor(hal.device, count: pairs * h, dtype: .f32)
                let dnTailBuf = try Self.makeTensor(hal.device, count: pairs * 96, dtype: .f32)
                let plan = QWGemmFP.MoEActiveBucketPlan(experts: eTot, intermediate: inter, hidden: h)
                try Self.runEnc(hal) { enc in
                    try QWGemm.encodeMoEGroupAndActiveBuckets(
                        enc, hal: hal, ids: ids, expertOff: eOff, activeExperts: actExp,
                        activeIndirect: actInd, sortedPairIdx: sPair, sortedTok: sTok,
                        experts: eTot, totalPairs: pairs, routes: topK, plan: plan
                    )
                    enc.memoryBarrier(scope: .buffers)
                    try QWGemmSWAR.encodeCompactMoEGateUp(
                        enc, hal: hal, gateUp: guRes, x: x, expertOff: eOff,
                        activeExperts: actExp, activeIndirect: actInd, sortedTok: sTok,
                        sortedPairIdx: sPair, actBuf: actBuf, coldGateUp: guCold,
                        intermediate: inter, hidden: h, experts: eTot, residentE: resE,
                        activeGridY: eTot, applyFwht: applyFwht, gateSoftcap: 0, upSoftcap: 0, swigluClamp: nil
                    )
                    enc.memoryBarrier(scope: .buffers)
                    try QWGemmSWAR.encodeCompactMoEDown(
                        enc, hal: hal, down: dnRes, actBuf: actBuf, expertOff: eOff,
                        activeExperts: actExp, activeIndirect: actInd, sortedPairIdx: sPair,
                        dnAccBuf: dnBuf, coldDown: dnCold, hidden: h, intermediate: inter,
                        experts: eTot, residentE: resE, activeGridY: eTot
                    )
                    try QWGemmSWAR.encodeCompactMoEDown(
                        enc, hal: hal, down: dnTailRes, actBuf: actBuf, expertOff: eOff,
                        activeExperts: actExp, activeIndirect: actInd, sortedPairIdx: sPair,
                        dnAccBuf: dnTailBuf, coldDown: dnTailCold, hidden: 96, intermediate: inter,
                        experts: eTot, residentE: resE, activeGridY: eTot
                    )
                }
                var ref = [Float](repeating: 0, count: pairs * h)
                var refTail = [Float](repeating: 0, count: pairs * 96)
                for p in 0..<pairs {
                    let tok = p / topK
                    let e = Int(idsArr[p])
                    let guW = (e < resE) ? guResW : guColdW
                    let guBase = ((e < resE) ? e : (e - resE)) * 2 * inter * h
                    let dnW = (e < resE) ? dnResW : dnColdW
                    let dnBase = ((e < resE) ? e : (e - resE)) * h * inter
                    let dtW = (e < resE) ? dnTailResW : dnTailColdW
                    let dtBase = ((e < resE) ? e : (e - resE)) * 96 * inter
                    let xRow = Array(xArr[(tok * h)..<((tok + 1) * h)])
                    let gu = Self.refDotA16(x: xRow, w: guW, m: 1, n: 2 * inter, k: h, wBase: guBase)
                    var act = (0..<inter).map { i -> Float in
                        let g = gu[i]; return (g / (1.0 + exp(-g))) * gu[inter + i]
                    }
                    if applyFwht {
                        act.withUnsafeMutableBufferPointer { buf in
                            guard let ptr = buf.baseAddress else { return }
                            var off = 0
                            while off + 32 <= buf.count { QWQuant.fwht32OrthoBlock(ptr.advanced(by: off)); off += 32 }
                        }
                    }
                    let dn = Self.refDotA16(x: act, w: dnW, m: 1, n: h, k: inter, wBase: dnBase)
                    let dt = Self.refDotA16(x: act, w: dtW, m: 1, n: 96, k: inter, wBase: dtBase)
                    for j in 0..<h { ref[p * h + j] = dn[j] }
                    for j in 0..<96 { refTail[p * 96 + j] = dt[j] }
                }
                XCTAssertLessThanOrEqual(Self.relRMSE(Self.readFloats(dnBuf, count: pairs * h), ref), 5e-4, "T=\(tCount) fwht=\(applyFwht) h=128")
                XCTAssertLessThanOrEqual(Self.relRMSE(Self.readFloats(dnTailBuf, count: pairs * 96), refTail), 5e-4, "T=\(tCount) fwht=\(applyFwht) h=96")
            }
        }
    }

    func testGroupedMoEGateUpAndDown() throws {
        let hal = try Self.makeHAL()
        let eTot = 4, topK = 2, h = 128, inter = 64
        let (guBank, guW, guS) = try Self.makeSWARBank(dev: hal.device, seed: 901, eCount: eTot, n: 2 * inter, k: h)
        let (dnBank, dnW, dnS) = try Self.makeSWARBank(dev: hal.device, seed: 902, eCount: eTot, n: h, k: inter)
        for tCount in [32, 128] {
            let pairs = tCount * topK
            let (x, xArr) = try Self.makeInput(hal.device, seed: UInt64(910 + tCount), rows: tCount, k: h)
            let ids = try Self.makeTensor(hal.device, count: pairs, dtype: .i32)
            let idsArr = (0..<pairs).map { Int32(($0 * 5 + 1) % eTot) }
            ids.region.buffer.contents().assumingMemoryBound(to: Int32.self).update(from: idsArr, count: pairs)
            let eOff = try Self.makeTensor(hal.device, count: eTot + 1, dtype: .i32)
            let sPair = try Self.makeTensor(hal.device, count: pairs, dtype: .i32)
            let sTok = try Self.makeTensor(hal.device, count: pairs, dtype: .i32)
            let plan = QWGemm.MoETilePlan(experts: eTot, pairs: pairs, gateUpRows: 2 * inter, downRows: h)
            let tileE = try Self.makeTensor(hal.device, count: plan.maxTiles, dtype: .i32)
            let tileR = try Self.makeTensor(hal.device, count: plan.maxTiles, dtype: .i32)
            let tileC = try Self.makeTensor(hal.device, count: plan.scratchInts, dtype: .i32)
            let guOut = try Self.makeTensor(hal.device, count: pairs * 2 * inter, dtype: .f16)
            let actOut = try Self.makeTensor(hal.device, count: pairs * inter, dtype: .f16)
            let yDown = try Self.makeTensor(hal.device, count: pairs * h, dtype: .f32)
            let yDownAlias = try Self.makeTensor(hal.device, count: pairs * h, dtype: .f32)
            let scratch = try XCTUnwrap(QWW4A8Scratch(device: hal.device, maxRows: pairs, maxK: max(h, inter)))

            try Self.runEnc(hal) { enc in
                try QWGemm.encodeMoEGroupPairsF32(
                    enc, hal: hal, ids: ids, expertOff: eOff, sortedPairIdx: sPair,
                    sortedTok: sTok, experts: eTot, totalPairs: pairs, routes: topK,
                    tileE: tileE, tileR: tileR, tileCount: tileC, tilePlan: plan
                )
                enc.memoryBarrier(scope: .buffers)
                try QWGemmSWAR.encodeMoEGateUp(
                    enc, hal: hal, xe: x, bank: guBank, expertOff: eOff,
                    tileE: tileE, tileR: tileR, tileCount: tileC, gu16: guOut,
                    rowsPerExpert: 2 * inter, tilePlan: plan, sortedTok: sTok, scratch: scratch
                )
                enc.memoryBarrier(scope: .buffers)
                try QWGemmSWAR.encodeMoEGateUpSwiGLU(
                    enc, hal: hal, xe: x, bank: guBank, expertOff: eOff,
                    tileE: tileE, tileR: tileR, tileCount: tileC, out16: actOut,
                    intermediate: inter, tilePlan: plan, sortedTok: sTok, scratch: scratch
                )
                enc.memoryBarrier(scope: .buffers)
                try QWGemmSWAR.encodeMoEDown(
                    enc, hal: hal, xHi: actOut, bank: dnBank, expertOff: eOff,
                    tileE: tileE, tileR: tileR, tileCount: tileC, y: yDown,
                    rowsPerExpert: h, tilePlan: plan, scratch: scratch
                )
            }
            let gotGu = Self.readFloats(guOut, count: pairs * 2 * inter)
            try Self.runEnc(hal) { enc in
                try QWGemmSWAR.encodeMoEDown(
                    enc, hal: hal, xHi: actOut, bank: dnBank, expertOff: eOff,
                    tileE: tileE, tileR: tileR, tileCount: tileC, y: yDownAlias,
                    rowsPerExpert: h, tilePlan: plan, deadGu16: guOut, scratch: scratch
                )
            }
            let eOffArr = Array(UnsafeBufferPointer(start: eOff.region.buffer.contents().assumingMemoryBound(to: Int32.self), count: eTot + 1))
            let sTokArr = Array(UnsafeBufferPointer(start: sTok.region.buffer.contents().assumingMemoryBound(to: Int32.self), count: pairs))
            let (xq, xsc) = Self.quantPerRowRef(xArr, rows: tCount, k: h)
            var refGU = [Float](repeating: 0, count: pairs * 2 * inter)
            for e in 0..<eTot {
                for r in Int(eOffArr[e])..<Int(eOffArr[e + 1]) {
                    let tok = Int(sTokArr[r])
                    let txq = Array(xq[(tok * h)..<((tok + 1) * h)])
                    let row = Self.refDotA8(xq: txq, xsc: [xsc[tok]], w: guW, sRow: guS, m: 1, n: 2 * inter, k: h, wBase: e * 2 * inter * h, sBase: e * 2 * inter)
                    for j in 0..<(2 * inter) { refGU[r * 2 * inter + j] = row[j] }
                }
            }
            XCTAssertLessThanOrEqual(Self.relRMSE(gotGu, refGU), 5e-4)
            let actArr = Self.readFloats(actOut, count: pairs * inter)
            let (aq, asc) = Self.quantPerRowRef(actArr, rows: pairs, k: inter)
            var refDn = [Float](repeating: 0, count: pairs * h)
            for e in 0..<eTot {
                for r in Int(eOffArr[e])..<Int(eOffArr[e + 1]) {
                    let axq = Array(aq[(r * inter)..<((r + 1) * inter)])
                    let row = Self.refDotA8(xq: axq, xsc: [asc[r]], w: dnW, sRow: dnS, m: 1, n: h, k: inter, wBase: e * h * inter, sBase: e * h)
                    for j in 0..<h { refDn[r * h + j] = row[j] }
                }
            }
            let gotDn = Self.readFloats(yDown, count: pairs * h)
            let gotAlias = Self.readFloats(yDownAlias, count: pairs * h)
            XCTAssertLessThanOrEqual(Self.relRMSE(gotDn, refDn), 5e-4)
            XCTAssertEqual(gotDn, gotAlias, "deadGu16 aliasing must match scratch path bit-for-bit")
        }
    }

    private static func makeTile16W4A8DownBank(
        dev: any MTLDevice, seed: UInt64, eCount: Int, n: Int, k: Int, group: Int = 64
    ) throws -> (view: QWWeightView, wAll: [Float]) {
        var rng = RNG(s: seed)
        let kg = k / group, tilesN = n / 16, subs = group / 32
        let qsBytes = subs * 32 * 8, tBytes = qsBytes + 64
        let expBytes = tilesN * kg * tBytes
        let t = try makeTensor(dev, count: max(1, (eCount * expBytes + 1) / 2), dtype: .f16)
        var wAll = [Float](repeating: 0, count: eCount * n * k)
        var qArr = [UInt8](repeating: 0, count: eCount * n * k)
        var scArr = [Float16](repeating: 0, count: eCount * n * kg)
        var offArr = [Float16](repeating: 0, count: eCount * n * kg)
        for i in 0..<qArr.count { qArr[i] = UInt8(rng.nextU32() & 0xF) }
        for e in 0..<eCount {
            for r in 0..<n {
                for g in 0..<kg {
                    let s = Float16(0.01 + abs(rng.nextFloat(0.03)))
                    let o = Float16(-Float(rng.nextU32() % 12))
                    scArr[(e * n + r) * kg + g] = s
                    offArr[(e * n + r) * kg + g] = o
                    for i in 0..<group {
                        let kIdx = g * group + i
                        wAll[(e * n + r) * k + kIdx] = (Float(qArr[(e * n + r) * k + kIdx]) + Float(o)) * Float(s)
                    }
                }
            }
        }
        let dst = t.region.buffer.contents()
        withExtendedLifetime(t.region.buffer) {
            for e in 0..<eCount {
                for tn in 0..<tilesN {
                    for g in 0..<kg {
                        let tp = dst.advanced(by: e * expBytes + (tn * kg + g) * tBytes)
                        let qp = tp.assumingMemoryBound(to: SIMD2<UInt32>.self)
                        let sp = tp.advanced(by: qsBytes).assumingMemoryBound(to: UInt16.self)
                        for r in 0..<16 {
                            let idx = (e * n + tn * 16 + r) * kg + g
                            sp[r * 2 + 0] = scArr[idx].bitPattern
                            sp[r * 2 + 1] = offArr[idx].bitPattern
                        }
                        for sub in 0..<subs {
                            for lane in 0..<32 {
                                let qid = lane >> 2
                                let fm = (qid & 4) | ((lane >> 1) & 3)
                                let fn = ((qid & 2) | (lane & 1)) * 4
                                let r0 = (e * n + tn * 16 + fm) * k + g * group + sub * 32 + fn
                                let r1 = (e * n + tn * 16 + fm + 8) * k + g * group + sub * 32 + fn
                                var wx: UInt32 = 0, wy: UInt32 = 0
                                for j in 0..<4 {
                                    wx |= (UInt32(qArr[r0 + j]) | (UInt32(qArr[r0 + 16 + j]) << 4)) << (j * 8)
                                    wy |= (UInt32(qArr[r1 + j]) | (UInt32(qArr[r1 + 16 + j]) << 4)) << (j * 8)
                                }
                                qp[sub * 32 + lane] = SIMD2<UInt32>(wx, wy)
                            }
                        }
                    }
                }
            }
        }
        let view = try XCTUnwrap(QWWeightView(blocks: t, n: eCount * n, k: k,
                                              containerKind: .w4a8Swiz(group: group, rotated: false)))
        return (view, wAll)
    }

    func testAsymmetricSWARAndHQ4A8MoET1() throws {
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .standard)
        let dev = hal.device
        let E = 32, K = 2, H = 128, I = 64
        let (guBank, guW, _) = try Self.makeSWARBank(dev: dev, seed: 951, eCount: E, n: 2 * I, k: H)
        let (dnBank, dnW) = try Self.makeTile16W4A8DownBank(dev: dev, seed: 952, eCount: E, n: H, k: I, group: 64)
        let (router, rVals) = try Self.makeInput(dev, seed: 953, rows: E, k: H, dtype: .f32)
        let (x, xVals) = try Self.makeInput(dev, seed: 954, rows: 1, k: H, dtype: .f32)
        let logits = try Self.makeTensor(dev, count: E, dtype: .f32)
        let idx = try Self.makeTensor(dev, count: K, dtype: .i32)
        let wts = try Self.makeTensor(dev, count: K, dtype: .f32)
        let gu32 = try Self.makeTensor(dev, count: K * 2 * I, dtype: .f32)
        let act32 = try Self.makeTensor(dev, count: K * I, dtype: .f32)
        let shared = try Self.makeTensor(dev, count: H, dtype: .f32)
        let gate = try Self.makeTensor(dev, count: 1, dtype: .f32)
        let expOff = try Self.makeTensor(dev, count: E + 1, dtype: .i32)
        let sPair = try Self.makeTensor(dev, count: K, dtype: .i32)
        let sTok = try Self.makeTensor(dev, count: K, dtype: .i32)
        let invPerm = try Self.makeTensor(dev, count: K, dtype: .i32)
        let actExp = try Self.makeTensor(dev, count: E, dtype: .i32)
        let actInd = try Self.makeTensor(dev, count: 16, dtype: .i32)
        let dnAcc = try Self.makeTensor(dev, count: K * H, dtype: .f32)
        let out32 = try Self.makeTensor(dev, count: H, dtype: .f32)
        let weights = QWMoEOperator.Weights(
            router: router, gateUp: guBank, down: dnBank,
            hidden: H, experts: E, topK: K, intermediate: I, sharedIntermediate: 0,
            normTopK: true, reuseExpertsAcrossTokens: false
        )
        let scratch = QWMoEOperator.Scratch(
            xRot32: x, xPlain32: x, logits: logits, idx: idx, wts: wts,
            gu32: gu32, act32: act32, guSh32: nil, actSh32: nil, shared: shared, gate: gate,
            expOff: expOff, sortedPair: sPair, sortedTok: sTok, invPerm: invPerm,
            tileE: nil, tileR: nil, tileCount: nil, gu16: nil, dnHi: nil,
            dnAcc: dnAcc, naxX16: nil, maxTileWidth: H, activeExperts: actExp, activeIndirect: actInd
        )
        try Self.runEnc(hal) { enc in
            var mutEnc = enc
            try QWMoEOperator.encodeResident(
                &mutEnc, hal: hal, weights: weights, scratch: scratch,
                input: .f32PreRotated(plain: x, rotated: x, prefillPrecast16: nil), out32: out32, rows: 1
            )
        }
        let idsArr = Array(UnsafeBufferPointer(start: idx.region.buffer.contents().assumingMemoryBound(to: Int32.self), count: K))
        let wtsArr = Self.readFloats(wts, count: K)
        var ref = [Float](repeating: 0, count: H)
        for p in 0..<K {
            let e = Int(idsArr[p])
            let gu = Self.refDotA16(x: xVals, w: guW, m: 1, n: 2 * I, k: H, wBase: e * 2 * I * H)
            let act = (0..<I).map { i -> Float in let g = gu[i]; return (g / (1.0 + exp(-g))) * gu[I + i] }
            let dn = Self.refDotA16(x: act, w: dnW, m: 1, n: H, k: I, wBase: e * H * I)
            for j in 0..<H { ref[j] += wtsArr[p] * dn[j] }
        }
        _ = rVals
        XCTAssertLessThanOrEqual(Self.relRMSE(Self.readFloats(out32, count: H), ref), 1e-3)
    }
}
