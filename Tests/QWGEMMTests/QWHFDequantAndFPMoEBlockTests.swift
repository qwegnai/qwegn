// QWHFDequantAndFPMoEBlockTests.swift — Live GPU parity tests for Wave-1 HF dequant/permute/tap,
// 8-PSO MXFP4_G32 & BF16 MoE (NAX + SG, SwiGLU/SiTU/clamp), FP32 norms, and mHC F32 flags.
import Foundation
import Metal
import XCTest
import QWAlloc
import QWCore
@testable import QWGEMM
import QWHAL

final class QWHFDequantAndFPMoEBlockTests: XCTestCase {
    private struct FP8B128Params { var slices, n, k, blockN, blockK, scaleRows, scaleCols, scaleDtype, outIsF16: UInt32 }
    private struct BlockDequantParams { var rows, k, outIsF16, flags, rowsPerExpert, experts: UInt32 }
    private struct MlaQParams { var qHeads, nopeDim, ropeDim, inDim: UInt32 }
    private struct GdnParams { var qkHeads, vHeads, kDim, vDim, hidden, hasBA: UInt32 }
    private struct SplitW13Params { var experts, intermediate, wRowBytes, scRowBytes, dstExpertRows, upRowBase: UInt32 }
    private struct F32TapParams { var rows, hidden, streams, meanStreams, dstRowStride, dstColOffset, srcRowOffset, dstRowOffset: UInt32 }
    private struct MoEParams { var experts, n, k, yStride, yColOff, inDtype, outDtype, flags: UInt32 }
    private struct MoESwigluParams { var experts, n, k, wRows, inDtype, outDtype, flags: UInt32; var gateCap, upCap: Float }
    private struct MoEBlockFixture {
        var experts: Int
        var n: Int
        var k: Int
        var totalRows: Int
        var expertOff: [Int32]
        var tileE: [Int32]
        var tileR: [Int32]
        var sortedTok: [Int32]
        var xBF16: [UInt16]
        var xF32: [Float]
        var mxW: [UInt32]
        var mxSc: [UInt8]
        var mxRef: [Float]
        var mxWPlain: [UInt32]
        var mxScPlain: [UInt8]
        var mxRefPlain: [Float]
        var bfW: [UInt16]
        var bfRef: [Float]
        var bfWPlain: [UInt16]
        var bfRefPlain: [Float]
    }

    private func makeHal(standardBasis: Bool = false) throws -> QWHal {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true" || QWDeviceCaps.current == nil,
            "Wave-1 GPU kernel tests require bare-metal Apple Silicon GPU"
        )
        return try QWHal(geometry: .qwen38_27b, weightBasis: standardBasis ? .standard : .rotated)
    }

    private func buf<T>(_ hal: QWHal, _ vals: [T]) -> any MTLBuffer {
        let len = max(16, vals.count * MemoryLayout<T>.stride)
        let b = hal.device.makeBuffer(length: len, options: .storageModeShared)!
        let dst = b.contents()
        withExtendedLifetime(b) {
            vals.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let base = raw.baseAddress, !raw.isEmpty { dst.copyMemory(from: base, byteCount: raw.count) }
            }
        }
        return b
    }

    private func zeroBuf(_ hal: QWHal, bytes: Int) -> any MTLBuffer {
        let b = hal.device.makeBuffer(length: max(16, bytes), options: .storageModeShared)!
        memset(b.contents(), 0, max(16, bytes))
        return b
    }

    private func read<T>(_ b: any MTLBuffer, count: Int, as: T.Type = T.self) -> [T] {
        let p = b.contents().bindMemory(to: T.self, capacity: count)
        return Array(UnsafeBufferPointer(start: p, count: count))
    }

    private func bf16(_ v: Float) -> UInt16 { GEMMTestFixtures.bf16Bits(v) }
    private func f32(_ u: UInt16) -> Float { GEMMTestFixtures.f32FromBF16(u) }
    private func fp8(_ b: UInt8) -> Float {
        let s: Float = (b & 0x80) != 0 ? -1.0 : 1.0
        let e = Int((b >> 3) & 0xF), m = Int(b & 0x7)
        if e == 15 && m == 7 { return .nan }
        if e == 0 { return s * powf(2.0, -6.0) * (Float(m) / 8.0) }
        return s * powf(2.0, Float(e - 7)) * (1.0 + Float(m) / 8.0)
    }
    private func ue8m0(_ b: UInt8) -> Float { b == 0 ? powf(2.0, -127.0) : powf(2.0, Float(Int(b) - 127)) }
    private let fp4Tbl: [Float] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]

    private func runCmd(_ hal: QWHal, _ body: (any MTLComputeCommandEncoder) throws -> Void) throws {
        let cb = hal.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        try body(enc)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)
    }

    func testHFDequantAndCastErrorFlagsParity() throws {
        let hal = try makeHal()
        try verifyFP8B128Parity(hal)
        try verifyMXAndNVBlockDequantParity(hal)
        try verifyCastKernelsParity(hal)
    }

    private func verifyFP8B128Parity(_ hal: QWHal) throws {
        // 1. FP8_B128 (F32 & BF16 scale_inv -> BF16 & FP16 + NaN / overflow flags)
        let n = 130, k = 132, bN = 128, bK = 128, sR = 2, sC = 2
        var srcBytes: [UInt8] = []
        srcBytes.reserveCapacity(n * k)
        for i in 0..<(n * k) {
            let mag = UInt8((i * 37 + 13) % 120)
            let sign: UInt8 = (i & 1) == 0 ? 0 : 0x80
            srcBytes.append(mag | sign)
        }
        let scF32: [Float] = [0.25, 0.5, 1.5, 0.75]
        let scBF16: [UInt16] = scF32.map { (v: Float) -> UInt16 in bf16(v) }
        for (scDtype, outF16) in [(UInt32(0), UInt32(0)), (UInt32(1), UInt32(1))] {
            let bSrc = buf(hal, srcBytes)
            let bSc = scDtype == 0 ? buf(hal, scF32) : buf(hal, scBF16)
            let bDst = zeroBuf(hal, bytes: n * k * 2)
            let bErr = zeroBuf(hal, bytes: 4)
            var p = FP8B128Params(slices: 1, n: UInt32(n), k: UInt32(k), blockN: UInt32(bN), blockK: UInt32(bK),
                                  scaleRows: UInt32(sR), scaleCols: UInt32(sC), scaleDtype: scDtype, outIsF16: outF16)
            let pso = try hal.pipeline("qwg_hf_dequant_fp8_b128")
            try runCmd(hal) { enc in
                enc.setComputePipelineState(pso)
                enc.setBuffer(bSrc, offset: 0, index: 0); enc.setBuffer(bSc, offset: 0, index: 1)
                enc.setBuffer(bDst, offset: 0, index: 2); enc.setBuffer(bErr, offset: 0, index: 3)
                enc.setBytes(&p, length: MemoryLayout<FP8B128Params>.stride, index: 4)
                enc.dispatchCheckedThreadgroups(MTLSize(width: (k + 3) / 4 / 8 + 1, height: (n + 7) / 8, depth: 1),
                                                threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1), pipeline: pso)
            }
            XCTAssertEqual(read(bErr, count: 1, as: UInt32.self)[0], 0)
            let got = read(bDst, count: n * k, as: UInt16.self)
            for r in 0..<n {
                for c in 0..<k {
                    let scIdx = (r / bN) * sC + (c / bK)
                    let sc = scDtype == 0 ? scF32[scIdx] : f32(scBF16[scIdx])
                    let ref = fp8(srcBytes[r * k + c]) * sc
                    let expBits = outF16 == 0 ? bf16(ref) : Float16(ref).bitPattern
                    XCTAssertEqual(got[r * k + c], expBits, "fp8_b128 mismatch at (\(r),\(c))")
                }
            }
        }
        // NaN (0x7F) + FP16 overflow (>65504) detection
        var badBytes = [UInt8](repeating: 0x38, count: 16)
        badBytes[5] = 0x7F
        badBytes[7] = 0x7E
        let bBad = buf(hal, badBytes), bBigSc = buf(hal, [Float(200.0)])
        let bDstBad = zeroBuf(hal, bytes: 32), bErrBad = zeroBuf(hal, bytes: 4)
        var pBad = FP8B128Params(slices: 1, n: 1, k: 16, blockN: 128, blockK: 128, scaleRows: 1, scaleCols: 1, scaleDtype: 0, outIsF16: 1)
        let psoFP8 = try hal.pipeline("qwg_hf_dequant_fp8_b128")
        try runCmd(hal) { enc in
            enc.setComputePipelineState(psoFP8)
            enc.setBuffer(bBad, offset: 0, index: 0); enc.setBuffer(bBigSc, offset: 0, index: 1)
            enc.setBuffer(bDstBad, offset: 0, index: 2); enc.setBuffer(bErrBad, offset: 0, index: 3)
            enc.setBytes(&pBad, length: MemoryLayout<FP8B128Params>.stride, index: 4)
            enc.dispatchCheckedThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 4, height: 1, depth: 1), pipeline: psoFP8)
        }
        XCTAssertEqual(read(bErrBad, count: 1, as: UInt32.self)[0], 3, "must catch both NaN (bit 0) and FP16 overflow (bit 1)")
    }

    private func verifyMXAndNVBlockDequantParity(_ hal: QWHal) throws {
        // 2. MXFP4_G32 + MXFP8_G32 + NVFP4_G16
        let rows = 4, kk = 64
        let mx4W: [UInt8] = (0..<(rows * kk / 2)).map { (i: Int) -> UInt8 in UInt8((i * 29 + 7) & 0xFF) }
        let mx4Sc: [UInt8] = [126, 127, 128, 129, 125, 130, 127, 126]
        let bMx4Out = zeroBuf(hal, bytes: rows * kk * 2), bMx4Err = zeroBuf(hal, bytes: 4)
        var pMx4 = BlockDequantParams(rows: UInt32(rows), k: UInt32(kk), outIsF16: 0, flags: 0, rowsPerExpert: 0, experts: 1)
        let psoMx4 = try hal.pipeline("qwg_hf_dequant_mxfp4_g32")
        try runCmd(hal) { enc in
            enc.setComputePipelineState(psoMx4)
            enc.setBuffer(buf(hal, mx4W), offset: 0, index: 0); enc.setBuffer(buf(hal, mx4Sc), offset: 0, index: 1)
            enc.setBuffer(bMx4Out, offset: 0, index: 2); enc.setBuffer(bMx4Err, offset: 0, index: 3)
            enc.setBytes(&pMx4, length: MemoryLayout<BlockDequantParams>.stride, index: 4)
            enc.dispatchCheckedThreadgroups(MTLSize(width: 1, height: rows, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: kk / 8, height: 1, depth: 1), pipeline: psoMx4)
        }
        XCTAssertEqual(read(bMx4Err, count: 1, as: UInt32.self)[0], 0)
        let gotMx4 = read(bMx4Out, count: rows * kk, as: UInt16.self)
        for r in 0..<rows {
            for c in 0..<kk {
                let byte = mx4W[r * (kk / 2) + (c / 2)]
                let nib = (c & 1) == 0 ? Int(byte & 0xF) : Int(byte >> 4)
                let ref = fp4Tbl[nib] * ue8m0(mx4Sc[r * (kk / 32) + (c / 32)])
                XCTAssertEqual(gotMx4[r * kk + c], bf16(ref))
            }
        }
        // MXFP8_G32 + 0xFF scale sentinel check
        let mx8W: [UInt8] = (0..<(rows * kk)).map { (i: Int) -> UInt8 in UInt8((i * 19 + 3) % 120) }
        var mx8Sc = mx4Sc; mx8Sc[3] = 0xFF
        let bMx8Out = zeroBuf(hal, bytes: rows * kk * 2), bMx8Err = zeroBuf(hal, bytes: 4)
        let psoMx8 = try hal.pipeline("qwg_hf_dequant_mxfp8_g32")
        try runCmd(hal) { enc in
            enc.setComputePipelineState(psoMx8)
            enc.setBuffer(buf(hal, mx8W), offset: 0, index: 0); enc.setBuffer(buf(hal, mx8Sc), offset: 0, index: 1)
            enc.setBuffer(bMx8Out, offset: 0, index: 2); enc.setBuffer(bMx8Err, offset: 0, index: 3)
            enc.setBytes(&pMx4, length: MemoryLayout<BlockDequantParams>.stride, index: 4)
            enc.dispatchCheckedThreadgroups(MTLSize(width: 1, height: rows, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: kk / 4, height: 1, depth: 1), pipeline: psoMx8)
        }
        XCTAssertEqual(read(bMx8Err, count: 1, as: UInt32.self)[0], 1, "UE8M0 0xFF must trigger bit 0")

        // NVFP4_G16 with splitGateUpS2 (2 experts * 4 rows each = 8 rows)
        let nvRows = 8
        let nvW: [UInt8] = (0..<(nvRows * kk / 2)).map { (i: Int) -> UInt8 in UInt8((i * 41 + 5) & 0xFF) }
        let nvSc: [UInt8] = (0..<(nvRows * (kk / 16))).map { (i: Int) -> UInt8 in UInt8(0x30 + ((i * 4) % 0x18)) }
        let nvS2: [Float] = [0.25, 0.5, 0.75, 1.25]
        let bNvOut = zeroBuf(hal, bytes: nvRows * kk * 2), bNvErr = zeroBuf(hal, bytes: 4)
        var pNv = BlockDequantParams(rows: UInt32(nvRows), k: UInt32(kk), outIsF16: 0, flags: 3, rowsPerExpert: 4, experts: 2)
        let psoNv = try hal.pipeline("qwg_hf_dequant_nvfp4_g16")
        try runCmd(hal) { enc in
            enc.setComputePipelineState(psoNv)
            enc.setBuffer(buf(hal, nvW), offset: 0, index: 0); enc.setBuffer(buf(hal, nvSc), offset: 0, index: 1)
            enc.setBuffer(buf(hal, nvS2), offset: 0, index: 2); enc.setBuffer(bNvOut, offset: 0, index: 3)
            enc.setBuffer(bNvErr, offset: 0, index: 4)
            enc.setBytes(&pNv, length: MemoryLayout<BlockDequantParams>.stride, index: 5)
            enc.dispatchCheckedThreadgroups(MTLSize(width: 1, height: nvRows, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: kk / 8, height: 1, depth: 1), pipeline: psoNv)
        }
        XCTAssertEqual(read(bNvErr, count: 1, as: UInt32.self)[0], 0)
        let gotNv = read(bNvOut, count: nvRows * kk, as: UInt16.self)
        for r in 0..<nvRows {
            let e = r / 4, lr = r % 4, s2v = (lr >= 2) ? nvS2[2 + e] : nvS2[e]
            for c in 0..<kk {
                let byte = nvW[r * (kk / 2) + (c / 2)]
                let nib = (c & 1) == 0 ? Int(byte & 0xF) : Int(byte >> 4)
                let ref = fp4Tbl[nib] * (fp8(nvSc[r * (kk / 16) + (c / 16)]) * s2v)
                XCTAssertEqual(gotNv[r * kk + c], bf16(ref))
            }
        }
    }

    private func verifyCastKernelsParity(_ hal: QWHal) throws {
        // 3. Cast kernels (F32->BF16, F16->BF16, BF16->F16 + overflow)
        let f32In: [Float] = [-3.5, 0.0, 1.25, 70000.0, -70000.0, 42.75, 0.001953125, 128.5]
        var cnt = UInt32(f32In.count)
        let bBF = zeroBuf(hal, bytes: f32In.count * 2), bC1 = zeroBuf(hal, bytes: 4)
        let psoC1 = try hal.pipeline("qwg_hf_cast_f32_to_bf16")
        try runCmd(hal) { enc in
            enc.setComputePipelineState(psoC1)
            enc.setBuffer(buf(hal, f32In), offset: 0, index: 0); enc.setBuffer(bBF, offset: 0, index: 1)
            enc.setBuffer(bC1, offset: 0, index: 2); enc.setBytes(&cnt, length: 4, index: 3)
            enc.dispatchCheckedThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 2, height: 1, depth: 1), pipeline: psoC1)
        }
        XCTAssertEqual(read(bC1, count: 1, as: UInt32.self)[0], 0)
        let expBF16: [UInt16] = f32In.map { (v: Float) -> UInt16 in bf16(v) }
        XCTAssertEqual(read(bBF, count: f32In.count, as: UInt16.self), expBF16)

        let bF16Out = zeroBuf(hal, bytes: f32In.count * 2), bC3 = zeroBuf(hal, bytes: 4)
        let psoC3 = try hal.pipeline("qwg_hf_cast_bf16_to_f16")
        try runCmd(hal) { enc in
            enc.setComputePipelineState(psoC3)
            enc.setBuffer(bBF, offset: 0, index: 0); enc.setBuffer(bF16Out, offset: 0, index: 1)
            enc.setBuffer(bC3, offset: 0, index: 2); enc.setBytes(&cnt, length: 4, index: 3)
            enc.dispatchCheckedThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 2, height: 1, depth: 1), pipeline: psoC3)
        }
        XCTAssertEqual(read(bC3, count: 1, as: UInt32.self)[0], 2, "70000 in BF16->F16 must trigger bit 1")

        let f16In: [UInt16] = [Float16(-1.5).bitPattern, Float16(2.25).bitPattern, Float16(0.5).bitPattern, Float16(9.0).bitPattern]
        var cnt4: UInt32 = 4
        let bBF2 = zeroBuf(hal, bytes: 8), bC2 = zeroBuf(hal, bytes: 4)
        let psoC2 = try hal.pipeline("qwg_hf_cast_f16_to_bf16")
        try runCmd(hal) { enc in
            enc.setComputePipelineState(psoC2)
            enc.setBuffer(buf(hal, f16In), offset: 0, index: 0); enc.setBuffer(bBF2, offset: 0, index: 1)
            enc.setBuffer(bC2, offset: 0, index: 2); enc.setBytes(&cnt4, length: 4, index: 3)
            enc.dispatchCheckedThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1), pipeline: psoC2)
        }
        XCTAssertEqual(read(bC2, count: 1, as: UInt32.self)[0], 0)
        let expBF2: [UInt16] = f16In.map { (u: UInt16) -> UInt16 in bf16(Float(Float16(bitPattern: u))) }
        XCTAssertEqual(read(bBF2, count: 4, as: UInt16.self), expBF2)
    }

    func testHFDeinterleaveAndF32TapParity() throws {
        let hal = try makeHal()
        try verifyMlaAndGdnDeinterleaveParity(hal)
        try verifySplitW13AndF32TapParity(hal)
    }

    private func verifyMlaAndGdnDeinterleaveParity(_ hal: QWHal) throws {
        // 1. MLA q de-interleave
        let qH = 4, nope = 6, rope = 2, inD = 10
        let srcMla: [UInt16] = (0..<(qH * (nope + rope) * inD)).map { (i: Int) -> UInt16 in UInt16(i + 1) }
        let bNope = zeroBuf(hal, bytes: qH * nope * inD * 2), bRope = zeroBuf(hal, bytes: qH * rope * inD * 2)
        var pMla = MlaQParams(qHeads: UInt32(qH), nopeDim: UInt32(nope), ropeDim: UInt32(rope), inDim: UInt32(inD))
        let psoMla = try hal.pipeline("qwg_hf_deinterleave_mla_q_bf16")
        try runCmd(hal) { enc in
            enc.setComputePipelineState(psoMla)
            enc.setBuffer(buf(hal, srcMla), offset: 0, index: 0)
            enc.setBuffer(bNope, offset: 0, index: 1); enc.setBuffer(bRope, offset: 0, index: 2)
            enc.setBytes(&pMla, length: MemoryLayout<MlaQParams>.stride, index: 3)
            enc.dispatchCheckedThreadgroups(MTLSize(width: 1, height: qH * (nope + rope), depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: (inD + 3) / 4, height: 1, depth: 1), pipeline: psoMla)
        }
        let gotNope = read(bNope, count: qH * nope * inD, as: UInt16.self)
        let gotRope = read(bRope, count: qH * rope * inD, as: UInt16.self)
        for h in 0..<qH {
            for d in 0..<nope {
                for c in 0..<inD { XCTAssertEqual(gotNope[(h * nope + d) * inD + c], srcMla[(h * (nope + rope) + d) * inD + c]) }
            }
            for d in 0..<rope {
                for c in 0..<inD { XCTAssertEqual(gotRope[(h * rope + d) * inD + c], srcMla[(h * (nope + rope) + nope + d) * inD + c]) }
            }
        }

        // 2. GDN per-qk_head [Q,K,V,Z] + [b,a] -> [Q;K;V], [Z], [A], [B]
        let qkH = 2, vH = 6, kD = 4, vD = 3, hid = 8, vPerK = vH / qkH, vBlk = vPerK * vD
        let grpQkvz = 2 * kD + 2 * vBlk
        let srcQkvz: [UInt16] = (0..<(qkH * grpQkvz * hid)).map { (i: Int) -> UInt16 in UInt16(100 + i) }
        let srcBA: [UInt16] = (0..<(qkH * 2 * vPerK * hid)).map { (i: Int) -> UInt16 in UInt16(5000 + i) }
        let bQkv = zeroBuf(hal, bytes: (2 * qkH * kD + vH * vD) * hid * 2)
        let bZ = zeroBuf(hal, bytes: vH * vD * hid * 2)
        let bA = zeroBuf(hal, bytes: vH * hid * 2), bB = zeroBuf(hal, bytes: vH * hid * 2)
        var pGdn = GdnParams(qkHeads: UInt32(qkH), vHeads: UInt32(vH), kDim: UInt32(kD), vDim: UInt32(vD), hidden: UInt32(hid), hasBA: 1)
        let psoGdn = try hal.pipeline("qwg_hf_deinterleave_gdn_qkvz_ba_bf16")
        try runCmd(hal) { enc in
            enc.setComputePipelineState(psoGdn)
            enc.setBuffer(buf(hal, srcQkvz), offset: 0, index: 0); enc.setBuffer(buf(hal, srcBA), offset: 0, index: 1)
            enc.setBuffer(bQkv, offset: 0, index: 2); enc.setBuffer(bZ, offset: 0, index: 3)
            enc.setBuffer(bA, offset: 0, index: 4); enc.setBuffer(bB, offset: 0, index: 5)
            enc.setBytes(&pGdn, length: MemoryLayout<GdnParams>.stride, index: 6)
            enc.dispatchCheckedThreadgroups(MTLSize(width: 1, height: qkH * grpQkvz + qkH * 2 * vPerK, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: hid / 4, height: 1, depth: 1), pipeline: psoGdn)
        }
        let gQkv = read(bQkv, count: (2 * qkH * kD + vH * vD) * hid, as: UInt16.self)
        let gZ = read(bZ, count: vH * vD * hid, as: UInt16.self)
        let gA = read(bA, count: vH * hid, as: UInt16.self), gB = read(bB, count: vH * hid, as: UInt16.self)
        for h in 0..<qkH {
            let base = h * grpQkvz
            for c in 0..<hid {
                for d in 0..<kD {
                    XCTAssertEqual(gQkv[(h * kD + d) * hid + c], srcQkvz[(base + d) * hid + c])
                    XCTAssertEqual(gQkv[(qkH * kD + h * kD + d) * hid + c], srcQkvz[(base + kD + d) * hid + c])
                }
                for d in 0..<vBlk {
                    XCTAssertEqual(gQkv[(2 * qkH * kD + h * vBlk + d) * hid + c], srcQkvz[(base + 2 * kD + d) * hid + c])
                    XCTAssertEqual(gZ[(h * vBlk + d) * hid + c], srcQkvz[(base + 2 * kD + vBlk + d) * hid + c])
                }
                for r in 0..<vPerK {
                    XCTAssertEqual(gB[(h * vPerK + r) * hid + c], srcBA[(h * 2 * vPerK + r) * hid + c])
                    XCTAssertEqual(gA[(h * vPerK + r) * hid + c], srcBA[(h * 2 * vPerK + vPerK + r) * hid + c])
                }
            }
        }
    }

    private func verifySplitW13AndF32TapParity(_ hal: QWHal) throws {
        // 3. Split Inkling-2 w13 NVFP4 (0::2 gate, 1::2 up)
        let exps = 2, inter = 6, wRB = 16, scRB = 2
        let srcW: [UInt8] = (0..<(exps * 2 * inter * wRB)).map { (i: Int) -> UInt8 in UInt8((i * 7 + 1) & 0xFF) }
        let srcSc: [UInt8] = (0..<(exps * 2 * inter * scRB)).map { (i: Int) -> UInt8 in UInt8((i * 11 + 3) & 0xFF) }
        let bGW = zeroBuf(hal, bytes: exps * inter * wRB), bUW = zeroBuf(hal, bytes: exps * inter * wRB)
        let bGS = zeroBuf(hal, bytes: exps * inter * scRB), bUS = zeroBuf(hal, bytes: exps * inter * scRB)
        var pSp = SplitW13Params(experts: UInt32(exps), intermediate: UInt32(inter), wRowBytes: UInt32(wRB),
                                 scRowBytes: UInt32(scRB), dstExpertRows: UInt32(inter), upRowBase: 0)
        let psoSp = try hal.pipeline("qwg_hf_split_w13_nvfp4")
        try runCmd(hal) { enc in
            enc.setComputePipelineState(psoSp)
            enc.setBuffer(buf(hal, srcW), offset: 0, index: 0); enc.setBuffer(buf(hal, srcSc), offset: 0, index: 1)
            enc.setBuffer(bGW, offset: 0, index: 2); enc.setBuffer(bUW, offset: 0, index: 3)
            enc.setBuffer(bGS, offset: 0, index: 4); enc.setBuffer(bUS, offset: 0, index: 5)
            enc.setBytes(&pSp, length: MemoryLayout<SplitW13Params>.stride, index: 6)
            enc.dispatchCheckedThreadgroups(MTLSize(width: 1, height: exps * 2 * inter, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: wRB / 4, height: 1, depth: 1), pipeline: psoSp)
        }
        let gW = read(bGW, count: exps * inter * wRB, as: UInt8.self), uW = read(bUW, count: exps * inter * wRB, as: UInt8.self)
        let gS = read(bGS, count: exps * inter * scRB, as: UInt8.self), uS = read(bUS, count: exps * inter * scRB, as: UInt8.self)
        for e in 0..<exps {
            for r in 0..<inter {
                for b in 0..<wRB {
                    XCTAssertEqual(gW[(e * inter + r) * wRB + b], srcW[(e * 2 * inter + 2 * r) * wRB + b])
                    XCTAssertEqual(uW[(e * inter + r) * wRB + b], srcW[(e * 2 * inter + 2 * r + 1) * wRB + b])
                }
                for b in 0..<scRB {
                    XCTAssertEqual(gS[(e * inter + r) * scRB + b], srcSc[(e * 2 * inter + 2 * r) * scRB + b])
                    XCTAssertEqual(uS[(e * inter + r) * scRB + b], srcSc[(e * 2 * inter + 2 * r + 1) * scRB + b])
                }
            }
        }

        // 4. Direct F32 -> BF16 multi-stream mean tap (4 streams, values > 65504 proving no FP16 saturation)
        let tapRows = 3, tapH = 8, streams = 4
        let tapSrc: [Float] = (0..<(tapRows * streams * tapH)).map { (i: Int) -> Float in Float(i) * 1000.0 - 40000.0 }
        let bTapOut = zeroBuf(hal, bytes: tapRows * tapH * 2), bTapErr = zeroBuf(hal, bytes: 4)
        var pTap = F32TapParams(rows: UInt32(tapRows), hidden: UInt32(tapH), streams: UInt32(streams), meanStreams: 1,
                                dstRowStride: UInt32(tapH), dstColOffset: 0, srcRowOffset: 0, dstRowOffset: 0)
        let psoTap = try hal.pipeline("qwg_hf_f32_to_bf16_tap")
        try runCmd(hal) { enc in
            enc.setComputePipelineState(psoTap)
            enc.setBuffer(buf(hal, tapSrc), offset: 0, index: 0); enc.setBuffer(bTapOut, offset: 0, index: 1)
            enc.setBuffer(bTapErr, offset: 0, index: 2)
            enc.setBytes(&pTap, length: MemoryLayout<F32TapParams>.stride, index: 3)
            enc.dispatchCheckedThreadgroups(MTLSize(width: 1, height: tapRows, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: tapH / 4, height: 1, depth: 1), pipeline: psoTap)
        }
        XCTAssertEqual(read(bTapErr, count: 1, as: UInt32.self)[0], 0)
        let gotTap = read(bTapOut, count: tapRows * tapH, as: UInt16.self)
        for r in 0..<tapRows {
            for c in 0..<tapH {
                var sum: Float = 0
                for s in 0..<streams { sum += tapSrc[(r * streams + s) * tapH + c] }
                XCTAssertEqual(gotTap[r * tapH + c], bf16(sum * (1.0 / Float(streams))))
            }
        }
    }

    func testEightPSOMXFP4AndBF16MoEBlockParity() throws {
        let hal = try makeHal()
        let hasNAX = QWDeviceCaps.current?.isMetal4TensorCapable == true
        let fx = buildMoEBlockFixture(experts: 3, n: 64, k: 64)
        try verifyPlainMoECases(hal, fx, hasNAX: hasNAX)
        try verifySwigluMoECases(hal, fx, hasNAX: hasNAX)
    }

    private func buildMoEBlockFixture(experts: Int, n: Int, k: Int) -> MoEBlockFixture {
        // Heterogeneous row counts per expert: 10 (BM=16), 24 (BM=32), 70 (BM=64+16)
        let rowCounts = [10, 24, 70]
        var expertOff: [Int32] = [0]
        var tileE: [Int32] = [], tileR: [Int32] = []
        for (e, rc) in rowCounts.enumerated() {
            expertOff.append(expertOff.last! + Int32(rc))
            let bm = rc <= 16 ? 16 : (rc <= 32 ? 32 : 64)
            let code = bm == 16 ? 0 : (bm == 32 ? 1 : 2)
            for ty in 0..<((rc + bm - 1) / bm) {
                tileE.append(Int32(e))
                tileR.append(Int32((code << 28) | ty))
            }
        }
        let totalRows = Int(expertOff.last!)
        let sortedTok: [Int32] = (0..<totalRows).map { (i: Int) -> Int32 in Int32(totalRows - 1 - i) }
        var xBF16: [UInt16] = []
        xBF16.reserveCapacity(totalRows * k)
        for i in 0..<(totalRows * k) {
            let step = (i * 17) % 23 - 11
            xBF16.append(bf16(Float(step) * 0.125))
        }
        let xF32: [Float] = xBF16.map { (u: UInt16) -> Float in f32(u) }

        let groups = k / 32
        var mxW = [UInt32](repeating: 0, count: experts * 2 * n * groups * 4)
        var mxSc = [UInt8](repeating: 0, count: experts * 2 * n * groups)
        var mxRef = [Float](repeating: 0, count: experts * 2 * n * k)
        var mxWPlain = [UInt32](repeating: 0, count: experts * n * groups * 4)
        var mxScPlain = [UInt8](repeating: 0, count: experts * n * groups)
        var mxRefPlain = [Float](repeating: 0, count: experts * n * k)
        var rng: UInt64 = 0x1234_5678_9ABC_DEF0
        func nextU8() -> UInt8 { rng = rng &* 6_364_136_223_846_793_005 &+ 1; return UInt8(rng >> 56) }
        let e8Pool: [UInt8] = [125, 126, 127, 128]
        for e in 0..<experts {
            for r in 0..<(2 * n) {
                for g in 0..<groups {
                    let sb = e8Pool[Int(nextU8()) % e8Pool.count]
                    mxSc[(e * 2 * n + r) * groups + g] = sb
                    if r < n { mxScPlain[(e * n + r) * groups + g] = sb }
                    let sv = ue8m0(sb)
                    for wi in 0..<4 {
                        var word: UInt32 = 0
                        for j in 0..<8 {
                            let nib = Int(nextU8() & 0xF)
                            word |= UInt32(nib) << (j * 4)
                            let val = fp4Tbl[nib] * sv
                            mxRef[(e * 2 * n + r) * k + g * 32 + wi * 8 + j] = val
                            if r < n { mxRefPlain[(e * n + r) * k + g * 32 + wi * 8 + j] = val }
                        }
                        mxW[((e * 2 * n + r) * groups + g) * 4 + wi] = word
                        if r < n { mxWPlain[((e * n + r) * groups + g) * 4 + wi] = word }
                    }
                }
            }
        }
        let bfW: [UInt16] = mxRef.map { (v: Float) -> UInt16 in bf16(v) }
        let bfRef: [Float] = bfW.map { (u: UInt16) -> Float in f32(u) }
        let bfWPlain: [UInt16] = mxRefPlain.map { (v: Float) -> UInt16 in bf16(v) }
        let bfRefPlain: [Float] = bfWPlain.map { (u: UInt16) -> Float in f32(u) }
        return MoEBlockFixture(
            experts: experts, n: n, k: k, totalRows: totalRows,
            expertOff: expertOff, tileE: tileE, tileR: tileR, sortedTok: sortedTok,
            xBF16: xBF16, xF32: xF32, mxW: mxW, mxSc: mxSc, mxRef: mxRef,
            mxWPlain: mxWPlain, mxScPlain: mxScPlain, mxRefPlain: mxRefPlain,
            bfW: bfW, bfRef: bfRef, bfWPlain: bfWPlain, bfRefPlain: bfRefPlain
        )
    }

    private func verifyPlainMoECases(_ hal: QWHal, _ fx: MoEBlockFixture, hasNAX: Bool) throws {
        let bOff = buf(hal, fx.expertOff), bTE = buf(hal, fx.tileE), bTR = buf(hal, fx.tileR)
        let bTC = buf(hal, [Int32(fx.tileE.count)]), bST = buf(hal, fx.sortedTok), bX = buf(hal, fx.xBF16)
        let bMxWP = buf(hal, fx.mxWPlain), bMxScP = buf(hal, fx.mxScPlain), bBfWP = buf(hal, fx.bfWPlain)
        var tileBlock: UInt32 = 0
        var plainCases: [(String, Bool)] = [
            ("qwg_moe_sg_gemm_mxfp4_g32", true),
            ("qwg_moe_sg_gemm_bf16", false),
        ]
        if hasNAX {
            plainCases.append(("qwg_moe_nax_gemm_mxfp4_g32", true))
            plainCases.append(("qwg_moe_nax_gemm_bf16", false))
        }
        for (name, isMx4) in plainCases {
            let pso = try hal.pipeline(name)
            let bY = zeroBuf(hal, bytes: fx.totalRows * fx.n * 4)
            var p = MoEParams(experts: UInt32(fx.experts), n: UInt32(fx.n), k: UInt32(fx.k), yStride: UInt32(fx.n), yColOff: 0,
                              inDtype: 1, outDtype: 2, flags: 2)
            try runCmd(hal) { enc in
                enc.setComputePipelineState(pso)
                if isMx4 {
                    enc.setBuffer(bMxWP, offset: 0, index: 0); enc.setBuffer(bMxScP, offset: 0, index: 1)
                    enc.setBuffer(bX, offset: 0, index: 2); enc.setBuffer(bY, offset: 0, index: 3)
                    enc.setBuffer(bOff, offset: 0, index: 4); enc.setBuffer(bTE, offset: 0, index: 5)
                    enc.setBuffer(bTR, offset: 0, index: 6); enc.setBuffer(bTC, offset: 0, index: 7)
                    enc.setBytes(&p, length: MemoryLayout<MoEParams>.stride, index: 8)
                    enc.setBytes(&tileBlock, length: 4, index: 9); enc.setBuffer(bST, offset: 0, index: 10)
                } else {
                    enc.setBuffer(bBfWP, offset: 0, index: 0)
                    enc.setBuffer(bX, offset: 0, index: 1); enc.setBuffer(bY, offset: 0, index: 2)
                    enc.setBuffer(bOff, offset: 0, index: 3); enc.setBuffer(bTE, offset: 0, index: 4)
                    enc.setBuffer(bTR, offset: 0, index: 5); enc.setBuffer(bTC, offset: 0, index: 6)
                    enc.setBytes(&p, length: MemoryLayout<MoEParams>.stride, index: 7)
                    enc.setBytes(&tileBlock, length: 4, index: 8); enc.setBuffer(bST, offset: 0, index: 9)
                }
                enc.dispatchCheckedThreadgroups(MTLSize(width: (fx.n + 63) / 64, height: fx.tileE.count, depth: 1),
                                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1), pipeline: pso)
            }
            let got = read(bY, count: fx.totalRows * fx.n, as: Float.self)
            let wRef = isMx4 ? fx.mxRefPlain : fx.bfRefPlain
            var maxErr: Float = 0
            for e in 0..<fx.experts {
                let r0 = Int(fx.expertOff[e]), r1 = Int(fx.expertOff[e + 1])
                for r in r0..<r1 {
                    let tok = Int(fx.sortedTok[r])
                    for c in 0..<fx.n {
                        var acc: Float = 0
                        for kkIdx in 0..<fx.k {
                            acc += fx.xF32[tok * fx.k + kkIdx] * wRef[(e * fx.n + c) * fx.k + kkIdx]
                        }
                        maxErr = max(maxErr, abs(got[r * fx.n + c] - acc))
                    }
                }
            }
            XCTAssertLessThan(maxErr, 0.25, "\(name) maxErr=\(maxErr)")
        }
    }

    private func verifySwigluMoECases(_ hal: QWHal, _ fx: MoEBlockFixture, hasNAX: Bool) throws {
        let bOff = buf(hal, fx.expertOff), bTE = buf(hal, fx.tileE), bTR = buf(hal, fx.tileR)
        let bTC = buf(hal, [Int32(fx.tileE.count)]), bST = buf(hal, fx.sortedTok), bX = buf(hal, fx.xBF16)
        let bMxW = buf(hal, fx.mxW), bMxSc = buf(hal, fx.mxSc), bBfW = buf(hal, fx.bfW)
        var tileBlock: UInt32 = 0
        var swigluCases: [(String, Bool)] = [
            ("qwg_moe_sg_gemm_mxfp4_g32_swiglu", true),
            ("qwg_moe_sg_gemm_bf16_swiglu", false),
        ]
        if hasNAX {
            swigluCases.append(("qwg_moe_nax_gemm_mxfp4_g32_swiglu", true))
            swigluCases.append(("qwg_moe_nax_gemm_bf16_swiglu", false))
        }
        for (name, isMx4) in swigluCases {
            let pso = try hal.pipeline(name)
            let bY = zeroBuf(hal, bytes: fx.totalRows * fx.n * 4)
            var p = MoESwigluParams(experts: UInt32(fx.experts), n: UInt32(fx.n), k: UInt32(fx.k), wRows: UInt32(2 * fx.n),
                                    inDtype: 1, outDtype: 2, flags: 0, gateCap: 0, upCap: 0)
            try runCmd(hal) { enc in
                enc.setComputePipelineState(pso)
                if isMx4 {
                    enc.setBuffer(bMxW, offset: 0, index: 0); enc.setBuffer(bMxSc, offset: 0, index: 1)
                    enc.setBuffer(bX, offset: 0, index: 2); enc.setBuffer(bY, offset: 0, index: 3)
                    enc.setBuffer(bOff, offset: 0, index: 4); enc.setBuffer(bTE, offset: 0, index: 5)
                    enc.setBuffer(bTR, offset: 0, index: 6); enc.setBuffer(bTC, offset: 0, index: 7)
                    enc.setBytes(&p, length: MemoryLayout<MoESwigluParams>.stride, index: 8)
                    enc.setBytes(&tileBlock, length: 4, index: 9); enc.setBuffer(bST, offset: 0, index: 10)
                } else {
                    enc.setBuffer(bBfW, offset: 0, index: 0)
                    enc.setBuffer(bX, offset: 0, index: 1); enc.setBuffer(bY, offset: 0, index: 2)
                    enc.setBuffer(bOff, offset: 0, index: 3); enc.setBuffer(bTE, offset: 0, index: 4)
                    enc.setBuffer(bTR, offset: 0, index: 5); enc.setBuffer(bTC, offset: 0, index: 6)
                    enc.setBytes(&p, length: MemoryLayout<MoESwigluParams>.stride, index: 7)
                    enc.setBytes(&tileBlock, length: 4, index: 8); enc.setBuffer(bST, offset: 0, index: 9)
                }
                enc.dispatchCheckedThreadgroups(MTLSize(width: (fx.n + 31) / 32, height: fx.tileE.count, depth: 1),
                                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1), pipeline: pso)
            }
            let got = read(bY, count: fx.totalRows * fx.n, as: Float.self)
            let wRef = isMx4 ? fx.mxRef : fx.bfRef
            var maxErr: Float = 0
            for e in 0..<fx.experts {
                let r0 = Int(fx.expertOff[e]), r1 = Int(fx.expertOff[e + 1])
                for r in r0..<r1 {
                    for c in 0..<fx.n {
                        var gAcc: Float = 0, uAcc: Float = 0
                        for kkIdx in 0..<fx.k {
                            let xv = fx.xF32[r * fx.k + kkIdx]
                            gAcc += xv * wRef[(e * 2 * fx.n + c) * fx.k + kkIdx]
                            uAcc += xv * wRef[(e * 2 * fx.n + fx.n + c) * fx.k + kkIdx]
                        }
                        let ref = (gAcc / (1.0 + expf(-gAcc))) * uAcc
                        maxErr = max(maxErr, abs(got[r * fx.n + c] - ref))
                    }
                }
            }
            XCTAssertLessThan(maxErr, 0.5, "\(name) maxErr=\(maxErr)")
        }
    }

    func testFP32NormsAndAddResidualParity() throws {
        let hal = try makeHal(standardBasis: true)
        let rows = 3, h = 64, eps: Float = 1e-6
        let x: [Float] = (0..<(rows * h)).map { (i: Int) -> Float in
            let step = (i * 13) % 41 - 20
            return Float(step) * 5000.0
        }
        let resIn: [Float] = (0..<(rows * h)).map { (i: Int) -> Float in
            let step = (i * 7) % 19 - 9
            return Float(step) * 1000.0
        }
        let gamma: [Float16] = (0..<h).map { (i: Int) -> Float16 in
            let step = i % 7 - 3
            return Float16(Float(step) * 0.125)
        }
        var hiddenU4 = UInt32(h / 8), epsVal = eps

        let bY = zeroBuf(hal, bytes: rows * h * 2)
        let psoIn = try hal.pipeline("qwg_rmsnorm_f32_in")
        try runCmd(hal) { enc in
            enc.setComputePipelineState(psoIn)
            enc.setBuffer(buf(hal, x), offset: 0, index: 0); enc.setBuffer(buf(hal, gamma), offset: 0, index: 1)
            enc.setBuffer(bY, offset: 0, index: 2); enc.setBytes(&hiddenU4, length: 4, index: 3)
            enc.setBytes(&epsVal, length: 4, index: 4)
            enc.dispatchCheckedThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1), pipeline: psoIn)
        }
        let gotY = read(bY, count: rows * h, as: Float16.self)
        for r in 0..<rows {
            var ss: Double = 0
            for c in 0..<h { let v = Double(x[r * h + c]); ss += v * v }
            let rstd = Float(1.0 / sqrt(ss / Double(h) + Double(eps)))
            for c in 0..<h {
                let ref = Float(Float16(x[r * h + c] * rstd * (Float(gamma[c]) + 1.0)))
                XCTAssertEqual(Float(gotY[r * h + c]), ref, accuracy: 2e-3)
            }
        }

        let bRes = buf(hal, resIn), bY2 = zeroBuf(hal, bytes: rows * h * 2)
        let bRot = zeroBuf(hal, bytes: rows * h * 4), bPlain = zeroBuf(hal, bytes: rows * h * 4)
        var packed = UInt32(h / 8) | 0x4000_0000
        let psoRes = try hal.pipeline("qwg_rmsnorm_residual_f32")
        try runCmd(hal) { enc in
            enc.setComputePipelineState(psoRes)
            enc.setBuffer(buf(hal, x), offset: 0, index: 0); enc.setBuffer(buf(hal, gamma), offset: 0, index: 1)
            enc.setBuffer(bY2, offset: 0, index: 2); enc.setBytes(&packed, length: 4, index: 3)
            enc.setBytes(&epsVal, length: 4, index: 4); enc.setBuffer(bRes, offset: 0, index: 5)
            enc.setBuffer(bRot, offset: 0, index: 6); enc.setBuffer(bPlain, offset: 0, index: 7)
            enc.dispatchCheckedThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1), pipeline: psoRes)
        }
        let gotRes = read(bRes, count: rows * h, as: Float.self)
        let gotPlain = read(bPlain, count: rows * h, as: Float.self)
        let gotY2 = read(bY2, count: rows * h, as: Float16.self)
        for i in 0..<(rows * h) {
            XCTAssertEqual(gotRes[i], resIn[i] + x[i], accuracy: 1e-3)
            XCTAssertEqual(gotPlain[i], Float(gotY2[i]), accuracy: 1e-5)
        }

        var cnt = UInt32(rows * h)
        let bR32 = buf(hal, resIn), bB32 = buf(hal, x)
        let psoAdd32 = try hal.pipeline("qwg_add_residual_f32")
        try runCmd(hal) { enc in
            enc.setComputePipelineState(psoAdd32)
            enc.setBuffer(bR32, offset: 0, index: 0); enc.setBuffer(bB32, offset: 0, index: 1)
            enc.setBytes(&cnt, length: 4, index: 2)
            enc.dispatchCheckedThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1), pipeline: psoAdd32)
        }
        let got32 = read(bR32, count: rows * h, as: Float.self)
        for i in 0..<(rows * h) { XCTAssertEqual(got32[i], resIn[i] + x[i]) }

        let r16: [Float16] = (0..<(rows * h)).map { (i: Int) -> Float16 in Float16(Float(i % 11) * 0.25) }
        let b16: [Float16] = (0..<(rows * h)).map { (i: Int) -> Float16 in Float16(Float(i % 7) * 0.5 - 1.5) }
        let bR16 = buf(hal, r16), bB16 = buf(hal, b16)
        let psoAdd16 = try hal.pipeline("qwg_add_residual_f16")
        try runCmd(hal) { enc in
            enc.setComputePipelineState(psoAdd16)
            enc.setBuffer(bR16, offset: 0, index: 0); enc.setBuffer(bB16, offset: 0, index: 1)
            enc.setBytes(&cnt, length: 4, index: 2)
            enc.dispatchCheckedThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1), pipeline: psoAdd16)
        }
        let got16 = read(bR16, count: rows * h, as: Float16.self)
        for i in 0..<(rows * h) { XCTAssertEqual(got16[i], Float16(Float(r16[i]) + Float(b16[i]))) }
    }

    func testMHCF32FlagsParity() throws {
        let hal = try makeHal(standardBasis: true)
        let rows = 2, h = 64, cStreams = 2
        let xF32: [Float] = (0..<(rows * h)).map { (i: Int) -> Float in Float(i) * 1000.0 - 50000.0 }
        let bStream = zeroBuf(hal, bytes: rows * cStreams * h * 4)
        var hidPacked = UInt32(h) | 0x8000_0000
        let psoEnter = try hal.pipeline("qwg_mhc_enter_f16")
        try runCmd(hal) { enc in
            enc.setComputePipelineState(psoEnter)
            enc.setBuffer(buf(hal, xF32), offset: 0, index: 0); enc.setBuffer(bStream, offset: 0, index: 1)
            enc.setBytes(&hidPacked, length: 4, index: 2)
            enc.dispatchCheckedThreadgroups(MTLSize(width: 1, height: rows, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1), pipeline: psoEnter)
        }
        let st = read(bStream, count: rows * cStreams * h, as: Float.self)
        for r in 0..<rows {
            for s in 0..<cStreams {
                for j in 0..<h { XCTAssertEqual(st[(r * cStreams + s) * h + j], xF32[r * h + j]) }
            }
        }
        // Merge with flags = 1 (exit) | 2 (norm) | 4 (inIsF32) | 8 (outIsF32) | 16 (nextNormIsF32)
        let branch: [Float] = (0..<(rows * h)).map { (i: Int) -> Float in Float(i % 11) * 500.0 }
        let ctrl: [Float] = [0.5, 0.25, 0.8, 0.2, 0.3, 0.7, 0.5, 0.25, 0.8, 0.2, 0.3, 0.7]
        let gamma: [Float16] = [Float16](repeating: 0, count: h)
        let bXOut = zeroBuf(hal, bytes: rows * h * 4), bNormOut = zeroBuf(hal, bytes: rows * h * 4)
        var hU = UInt32(h), epsVal: Float = 1e-6, flags: UInt32 = 1 | 2 | 4 | 8 | 16
        let psoMerge = try hal.pipeline("qwg_mhc_merge_f16")
        try runCmd(hal) { enc in
            enc.setComputePipelineState(psoMerge)
            enc.setBuffer(bStream, offset: 0, index: 0); enc.setBuffer(buf(hal, branch), offset: 0, index: 1)
            enc.setBuffer(buf(hal, ctrl), offset: 0, index: 2); enc.setBuffer(bXOut, offset: 0, index: 3)
            enc.setBuffer(buf(hal, gamma), offset: 0, index: 4); enc.setBuffer(bNormOut, offset: 0, index: 5)
            enc.setBytes(&hU, length: 4, index: 6); enc.setBytes(&epsVal, length: 4, index: 7)
            enc.setBytes(&flags, length: 4, index: 8)
            enc.dispatchCheckedThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1), pipeline: psoMerge)
        }
        let gotXOut = read(bXOut, count: rows * h, as: Float.self)
        let gotNorm = read(bNormOut, count: rows * h, as: Float.self)
        for r in 0..<rows {
            var ss: Double = 0
            var rowExp = [Float](repeating: 0, count: h)
            for j in 0..<h {
                let xVal = xF32[r * h + j]
                let bVal = branch[r * h + j]
                let s0: Float = 0.5 * bVal + 0.8 * xVal + 0.2 * xVal
                let s1: Float = 0.25 * bVal + 0.3 * xVal + 0.7 * xVal
                let ex: Float = (s0 + s1) * 0.5
                rowExp[j] = ex
                XCTAssertEqual(gotXOut[r * h + j], ex, accuracy: 1e-1)
                ss += Double(ex) * Double(ex)
            }
            let rstd = Float(1.0 / sqrt(ss / Double(h) + Double(epsVal)))
            for j in 0..<h { XCTAssertEqual(gotNorm[r * h + j], rowExp[j] * rstd, accuracy: 1e-3) }
        }
    }
}
