// QWGemmM2M3UltraTests.swift — Parity and dispatch tests for M2 Max / M3 / M3 Max / M3 Ultra BM=64 SG, rows2, and Ultra SLC chunking.
import Foundation
import Metal
import XCTest
@testable import QWGEMM
import QWAlloc
import QWCore
import QWHAL
import QWQuant

final class QWGemmM2M3UltraTests: XCTestCase {
    private func makeHal(basis: QWWeightBasis = .rotated, geometry: QWModelGeometry = .qwen38_27b) throws -> QWHal {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Apple Silicon GPU")
        return try QWHal(geometry: geometry, weightBasis: basis)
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

    private func makeBuf<T>(_ hal: QWHal, _ values: [T]) throws -> (any MTLBuffer, QWTensorValue) {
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
        let dt: QWDType = MemoryLayout<T>.stride == 4 ? .f32 : .f16
        let tv = QWTensorValue(region: QWMRegion(buffer: buf, base: 0, length: len), offset: 0,
                               shape: QWTensorShape([max(1, values.count)], dt))
        return (buf, tv)
    }

    private func makeHQ4Data(rows: Int, k: Int, seedInit: UInt32 = 0x1234_5678) -> Data {
        var seed = seedInit
        func nextU() -> UInt32 { seed = seed &* 1664525 &+ 1013904223; return seed }
        let groups = k / 32
        var out = Data(count: rows * groups * 20)
        out.withUnsafeMutableBytes { raw in
            let p = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
            for b in 0..<(rows * groups) {
                let off = b * 20
                let sc = Float(Float16(0.01 * Float(1 + b % 5)))
                let scB = Float16(sc).bitPattern
                let biB = Float16(-1031.5 * sc).bitPattern
                p[off] = UInt8(scB & 0xFF); p[off + 1] = UInt8(scB >> 8)
                p[off + 2] = UInt8(biB & 0xFF); p[off + 3] = UInt8(biB >> 8)
                for j in 4..<20 { p[off + j] = UInt8((nextU() >> 16) & 0xFF) }
            }
        }
        return out
    }

    private func makeSHVQData(bits: Int, group: Int, rows: Int, k: Int) -> Data {
        var seed: UInt32 = 0x8765_4321
        func nextU() -> UInt32 { seed = seed &* 1664525 &+ 1013904223; return seed }
        let gb = QWSHVQBlock.bytes(bits: bits, group: group)
        let groups = k / group
        var out = Data(count: rows * groups * gb)
        out.withUnsafeMutableBytes { raw in
            let p = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
            for b in 0..<(rows * groups) {
                let off = b * gb
                let sc = Float16(0.025 * Float(1 + b % 5)).bitPattern
                p[off] = UInt8(sc & 0xFF); p[off + 1] = UInt8(sc >> 8)
                for j in 2..<gb { p[off + j] = UInt8((nextU() >> 16) & 0xFF) }
            }
        }
        return out
    }

    private func weightTensor(_ hal: QWHal, _ data: Data) throws -> QWTensorValue {
        let len = max(data.count, 64)
        guard let buf = hal.device.makeBuffer(length: len, options: .storageModeShared) else {
            throw XCTSkip("MTLBuffer allocation failed")
        }
        let dst = buf.contents()
        withExtendedLifetime(buf) {
            data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let base = raw.baseAddress { dst.copyMemory(from: base, byteCount: data.count) }
            }
        }
        return QWTensorValue(region: QWMRegion(buffer: buf, base: 0, length: len), offset: 0,
                             shape: QWTensorShape([max(1, data.count / 2)], .f16))
    }

    func testSelectDenseSGBmAndUltraRowChunk() {
        let m3Base = makeCaps(gpuCores: 10)
        let m2Max38 = makeCaps(gpuCores: 38, apple9: false)
        let m3Max40 = makeCaps(gpuCores: 40)
        let m3Ultra60 = makeCaps(gpuCores: 60)
        let m3Ultra80 = makeCaps(gpuCores: 80)

        XCTAssertEqual(QWGemm.selectDenseSGBm(rows: 16, nTiles: 64, caps: m3Max40), 16)
        XCTAssertEqual(QWGemm.selectDenseSGBm(rows: 32, nTiles: 64, caps: m3Max40), 32)
        XCTAssertEqual(QWGemm.selectDenseSGBm(rows: 64, nTiles: 64, caps: m3Base), 64)
        XCTAssertEqual(QWGemm.selectDenseSGBm(rows: 128, nTiles: 64, caps: m2Max38), 64)
        XCTAssertEqual(QWGemm.selectDenseSGBm(rows: 128, nTiles: 64, caps: m3Max40), 64)
        // Small M=48 on 80-core M3 Ultra stays at BM=32 so grid doesn't underfill 80 cores.
        XCTAssertEqual(QWGemm.selectDenseSGBm(rows: 48, nTiles: 64, caps: m3Ultra80), 32)
        XCTAssertEqual(QWGemm.selectDenseSGBm(rows: 256, nTiles: 64, caps: m3Ultra80), 64)
        XCTAssertEqual(QWGemm.selectDenseSGBm(rows: 128, nTiles: 64, caps: m3Ultra60), 64)

        // UltraFusion (>=56 cores) gets 48 MiB / 1024 SLC row chunk; 40c Max stays 24 MiB / 512.
        XCTAssertEqual(QWGemm.naxRowChunk(rows: 4096, k: 8192, gpuCores: 40), 1536)
        XCTAssertEqual(QWGemm.naxRowChunk(rows: 4096, k: 8192, gpuCores: 80), 3072)
        XCTAssertEqual(QWGemm.naxRowChunk(rows: 2048, k: 16384, gpuCores: 60), 1536)
        XCTAssertEqual(QWGemm.naxRowChunk(rows: 2048, k: 16384, gpuCores: 40), 768)
    }

    func testDenseSGBm64MatchesBm32AcrossHQ4AndSHVQ4IncludingGdnAndSwiglu() throws {
        let geom = QWModelGeometry.qwen38_27b
        let hal = try makeHal(basis: .rotated, geometry: geom)
        let m = 97, k = 128, n = 128, iDim = 64
        let xVals = (0..<(m * k)).map { Float16(sin(Double($0) * 0.07) * 0.3) }
        let (_, xTV) = try makeBuf(hal, xVals)

        let cases: [(String, Data, String, String, String)] = [
            ("HQ4", makeHQ4Data(rows: n, k: k), "qwg_gemm_q4g_sg", "qwg_gemm_q4g_sg_f32", "qwg_gemm_q4g_sg_swiglu"),
            ("SHVQ4", makeSHVQData(bits: 4, group: 32, rows: n, k: k), "qwg_gemm_shvq4_g32_sg", "qwg_gemm_shvq4_g32_sg_f32", "qwg_gemm_shvq4_g32_sg_swiglu"),
        ]
        for (label, wData, sgName, f32Name, swName) in cases {
            let wTV = try weightTensor(hal, wData)
            let pSG = try hal.pipeline(sgName)
            let pF32 = try hal.pipeline(f32Name)
            let pSW = try hal.pipeline(swName)
            let (h32Buf, h32TV) = try makeBuf(hal, [Float16](repeating: 0, count: m * n))
            let (h64Buf, h64TV) = try makeBuf(hal, [Float16](repeating: 0, count: m * n))
            let (f32Buf, f32TV) = try makeBuf(hal, [Float](repeating: 0, count: m * n))
            let (f64Buf, f64TV) = try makeBuf(hal, [Float](repeating: 0, count: m * n))
            let (sw32Buf, sw32TV) = try makeBuf(hal, [Float16](repeating: 0, count: m * iDim))
            let (sw64Buf, sw64TV) = try makeBuf(hal, [Float16](repeating: 0, count: m * iDim))

            let (cb, enc) = try XCTUnwrap(hal.begin())
            enc.setComputePipelineState(pSG)
            enc.bindTensors(wTV, xTV, h32TV, h32TV, startIndex: 0)
            enc.setUInt32s(m | 0x4000_0000, n, k, startIndex: 4); enc.setUInt32s(k, n, startIndex: 9)
            enc.dispatchThreadgroups(MTLSize(width: n / 64, height: (m + 31) / 32, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.bindTensors(wTV, xTV, h64TV, h64TV, startIndex: 0)
            enc.setUInt32s(m, n, k, startIndex: 4); enc.setUInt32s(k, n, startIndex: 9)
            enc.dispatchThreadgroups(MTLSize(width: n / 64, height: (m + 63) / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(pF32)
            enc.bindTensors(wTV, xTV, xTV, f32TV, startIndex: 0)
            enc.setUInt32s(m | 0x4000_0000, n, k, startIndex: 4)
            enc.dispatchThreadgroups(MTLSize(width: n / 64, height: (m + 31) / 32, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.bindTensors(wTV, xTV, xTV, f64TV, startIndex: 0)
            enc.setUInt32s(m, n, k, startIndex: 4)
            enc.dispatchThreadgroups(MTLSize(width: n / 64, height: (m + 63) / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            enc.setComputePipelineState(pSW)
            enc.bindTensors(wTV, xTV, sw32TV, startIndex: 0)
            enc.setUInt32s(m | 0x4000_0000, iDim, k, k, iDim, startIndex: 3)
            enc.dispatchThreadgroups(MTLSize(width: iDim / 32, height: (m + 31) / 32, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.bindTensors(wTV, xTV, sw64TV, startIndex: 0)
            enc.setUInt32s(m, iDim, k, k, iDim, startIndex: 3)
            enc.dispatchThreadgroups(MTLSize(width: iDim / 32, height: (m + 63) / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)

            let hp32 = h32Buf.contents().assumingMemoryBound(to: Float16.self)
            let hp64 = h64Buf.contents().assumingMemoryBound(to: Float16.self)
            let fp32 = f32Buf.contents().assumingMemoryBound(to: Float.self)
            let fp64 = f64Buf.contents().assumingMemoryBound(to: Float.self)
            for idx in 0..<(m * n) {
                XCTAssertEqual(hp32[idx].bitPattern, hp64[idx].bitPattern, "\(label) sg BM64 bit mismatch at \(idx)")
                XCTAssertEqual(fp32[idx].bitPattern, fp64[idx].bitPattern, "\(label) sg_f32 BM64 bit mismatch at \(idx)")
            }
            let sp32 = sw32Buf.contents().assumingMemoryBound(to: Float16.self)
            let sp64 = sw64Buf.contents().assumingMemoryBound(to: Float16.self)
            for idx in 0..<(m * iDim) {
                XCTAssertEqual(sp32[idx].bitPattern, sp64[idx].bitPattern, "\(label) sg_swiglu BM64 bit mismatch at \(idx)")
            }
        }

        // GDN in-proj BM=64 (0x4000_0000) vs BM=32 (0) bit-exact check on M=97
        let nTotal = geom.gdnTotalN, qkvC = geom.gdnQKVChannels, zC = geom.gdnZChannels, abC = max(1, nTotal - qkvC - zC)
        let gwTV = try weightTensor(hal, makeHQ4Data(rows: nTotal, k: k))
        let (q32B, q32T) = try makeBuf(hal, [Float16](repeating: 0, count: m * qkvC))
        let (z32B, z32T) = try makeBuf(hal, [Float16](repeating: 0, count: m * zC))
        let (b32B, b32T) = try makeBuf(hal, [Float](repeating: 0, count: m * abC))
        let (q64B, q64T) = try makeBuf(hal, [Float16](repeating: 0, count: m * qkvC))
        let (z64B, z64T) = try makeBuf(hal, [Float16](repeating: 0, count: m * zC))
        let (b64B, b64T) = try makeBuf(hal, [Float](repeating: 0, count: m * abC))
        let (cb2, enc2) = try XCTUnwrap(hal.begin())
        enc2.setComputePipelineState(try hal.pipeline("qwg_gemm_q4g_sg_gdn_inproj"))
        enc2.bindTensors(gwTV, xTV, q32T, b32T, startIndex: 0); z32T.bind(enc2, index: 7)
        enc2.setUInt32s(m, nTotal, k, startIndex: 4)
        enc2.dispatchThreadgroups(MTLSize(width: (nTotal + 63) / 64, height: (m + 31) / 32, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc2.bindTensors(gwTV, xTV, q64T, b64T, startIndex: 0); z64T.bind(enc2, index: 7)
        enc2.setUInt32s(m | 0x4000_0000, nTotal, k, startIndex: 4)
        enc2.dispatchThreadgroups(MTLSize(width: (nTotal + 63) / 64, height: (m + 63) / 64, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        hal.end(cb2, enc2); cb2.waitUntilCompleted()
        XCTAssertNil(cb2.error)
        XCTAssertEqual(memcmp(q32B.contents(), q64B.contents(), m * qkvC * 2), 0)
        XCTAssertEqual(memcmp(z32B.contents(), z64B.contents(), m * zC * 2), 0)
        XCTAssertEqual(memcmp(b32B.contents(), b64B.contents(), m * abC * 4), 0)
    }

    func testGdnInProjRows2MatchesRows1BitExact() throws {
        let geom = QWModelGeometry.qwen38_27b
        let hal = try makeHal(basis: .rotated, geometry: geom)
        let nTotal = geom.gdnTotalN, k = 128, vHeads = geom.gdnVHeads
        let wTV = try weightTensor(hal, makeHQ4Data(rows: nTotal, k: k))
        let (_, xTV) = try makeBuf(hal, (0..<k).map { Float16(cos(Double($0) * 0.11) * 0.25) })
        let (_, aLogTV) = try makeBuf(hal, [Float](repeating: -0.5, count: vHeads))
        let (_, dtBiasTV) = try makeBuf(hal, [Float](repeating: 0.1, count: vHeads))
        let (y1B, y1T) = try makeBuf(hal, [Float16](repeating: 0, count: nTotal))
        let (y2B, y2T) = try makeBuf(hal, [Float16](repeating: 0, count: nTotal))
        let (b1B, b1T) = try makeBuf(hal, [Float](repeating: 0, count: vHeads))
        let (b2B, b2T) = try makeBuf(hal, [Float](repeating: 0, count: vHeads))
        let (g1B, g1T) = try makeBuf(hal, [Float](repeating: 0, count: vHeads))
        let (g2B, g2T) = try makeBuf(hal, [Float](repeating: 0, count: vHeads))

        let pso = try hal.pipeline("qwg_gemv_q4g_dx_h16_gdn_inproj_t4")
        let (cb, enc) = try XCTUnwrap(hal.begin())
        enc.setComputePipelineState(pso)
        enc.bindTensors(wTV, xTV, startIndex: 0)
        y1T.bind(enc, index: 3); enc.setUInt32s(nTotal, k, startIndex: 4); y1T.bind(enc, index: 8)
        enc.bindTensors(aLogTV, dtBiasTV, b1T, g1T, startIndex: 9)
        enc.dispatchThreadgroups(MTLSize(width: (nTotal + 3) / 4, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        y2T.bind(enc, index: 3); enc.setUInt32s(nTotal | 0x8000_0000, k, startIndex: 4); y2T.bind(enc, index: 8)
        enc.bindTensors(aLogTV, dtBiasTV, b2T, g2T, startIndex: 9)
        enc.dispatchThreadgroups(MTLSize(width: (nTotal + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        XCTAssertEqual(memcmp(y1B.contents(), y2B.contents(), nTotal * 2), 0)
        XCTAssertEqual(memcmp(b1B.contents(), b2B.contents(), vHeads * 4), 0)
        XCTAssertEqual(memcmp(g1B.contents(), g2B.contents(), vHeads * 4), 0)
    }

    func testAqAndShvqGdnInProjRows2MatchesRows4BitExact() throws {
        let geom = QWModelGeometry.qwen38_27b
        let hal = try makeHal(basis: .rotated, geometry: geom)
        let nTotal = geom.gdnTotalN, k = 128, vHeads = geom.gdnVHeads
        let (_, xTV) = try makeBuf(hal, (0..<k).map { Float16(sin(Double($0) * 0.13) * 0.25) })
        let (_, aLogTV) = try makeBuf(hal, [Float](repeating: -0.5, count: vHeads))
        let (_, dtBiasTV) = try makeBuf(hal, [Float](repeating: 0.1, count: vHeads))

        let cases: [(kernel: String, data: Data)] = [
            ("qwg_gemv_aq4_g32_dx_h16_gdn_inproj_t4", makeHQ4Data(rows: nTotal, k: k)),
            ("qwg_gemv_shvq4_g32_dx_h16_gdn_inproj_t4", makeSHVQData(bits: 4, group: 32, rows: nTotal, k: k)),
        ]
        for entry in cases {
            let wTV = try weightTensor(hal, entry.data)
            let (y4B, y4T) = try makeBuf(hal, [Float16](repeating: 0, count: nTotal))
            let (y2B, y2T) = try makeBuf(hal, [Float16](repeating: 0, count: nTotal))
            let (b4B, b4T) = try makeBuf(hal, [Float](repeating: 0, count: vHeads))
            let (b2B, b2T) = try makeBuf(hal, [Float](repeating: 0, count: vHeads))
            let (g4B, g4T) = try makeBuf(hal, [Float](repeating: 0, count: vHeads))
            let (g2B, g2T) = try makeBuf(hal, [Float](repeating: 0, count: vHeads))
            let pso = try hal.pipeline(entry.kernel, aqSingleRow: true)
            let (cb, enc) = try XCTUnwrap(hal.begin())
            enc.setComputePipelineState(pso)
            enc.bindTensors(wTV, xTV, startIndex: 0)
            y4T.bind(enc, index: 3); enc.setUInt32s(nTotal | 0x4000_0000, k, startIndex: 4); y4T.bind(enc, index: 8)
            enc.bindTensors(aLogTV, dtBiasTV, b4T, g4T, startIndex: 9)
            enc.dispatchThreadgroups(MTLSize(width: (nTotal + 15) / 16, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            y2T.bind(enc, index: 3); enc.setUInt32s(nTotal | 0x8000_0000, k, startIndex: 4); y2T.bind(enc, index: 8)
            enc.bindTensors(aLogTV, dtBiasTV, b2T, g2T, startIndex: 9)
            enc.dispatchThreadgroups(MTLSize(width: (nTotal + 7) / 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error, entry.kernel)
            XCTAssertEqual(memcmp(y4B.contents(), y2B.contents(), nTotal * 2), 0, "\(entry.kernel) y16 rows2 vs rows4")
            XCTAssertEqual(memcmp(b4B.contents(), b2B.contents(), vHeads * 4), 0, "\(entry.kernel) betas rows2 vs rows4")
            XCTAssertEqual(memcmp(g4B.contents(), g2B.contents(), vHeads * 4), 0, "\(entry.kernel) glog rows2 vs rows4")
        }
    }

    func testSelectDenseNAXBmAcrossM5Family() {
        let m5Base10 = makeCaps(gpuCores: 10, apple9: true, apple10: true)
        let m5Pro20 = makeCaps(gpuCores: 20, apple9: true, apple10: true)
        let m5Max40 = makeCaps(gpuCores: 40, apple9: true, apple10: true)
        let m5Ultra80 = makeCaps(gpuCores: 80, apple9: true, apple10: true)

        XCTAssertEqual(QWGemm.selectDenseNAXBm(rows: 16, nTiles: 32, caps: m5Max40), 16)
        XCTAssertEqual(QWGemm.selectDenseNAXBm(rows: 32, nTiles: 32, caps: m5Max40), 16)
        XCTAssertEqual(QWGemm.selectDenseNAXBm(rows: 32, nTiles: 64, caps: m5Max40), 32)
        // Saturated grid keeps BM=64 across M5..M5 Ultra.
        XCTAssertEqual(QWGemm.selectDenseNAXBm(rows: 64, nTiles: 32, caps: m5Base10), 64)
        XCTAssertEqual(QWGemm.selectDenseNAXBm(rows: 64, nTiles: 32, caps: m5Pro20), 64)
        XCTAssertEqual(QWGemm.selectDenseNAXBm(rows: 128, nTiles: 40, caps: m5Max40), 64)
        XCTAssertEqual(QWGemm.selectDenseNAXBm(rows: 128, nTiles: 40, caps: m5Ultra80), 64)
        // Narrow N / moderate M underfilling 40c Max or 80c Ultra drops BM=64 -> BM=32 for 2x grid occupancy.
        XCTAssertEqual(QWGemm.selectDenseNAXBm(rows: 64, nTiles: 32, caps: m5Max40), 32)
        XCTAssertEqual(QWGemm.selectDenseNAXBm(rows: 64, nTiles: 64, caps: m5Ultra80), 32)
        XCTAssertEqual(QWGemm.selectDenseNAXBm(rows: 128, nTiles: 32, caps: m5Ultra80), 32)
    }

    func testDenseNAXBM32MultiRowParity() throws {
        let hal = try makeHal(basis: .rotated)
        let rows = 64, n = 128, k = 128
        let xVals = (0..<(rows * k)).map { Float16(sin(Double($0) * 0.03) * 0.25) }
        let (_, xTV) = try makeBuf(hal, xVals)
        let wTV = try weightTensor(hal, makeHQ4Data(rows: n, k: k))
        let (y64B, y64T) = try makeBuf(hal, [Float16](repeating: 0, count: rows * n))
        let (y32B, y32T) = try makeBuf(hal, [Float16](repeating: 0, count: rows * n))
        let pso = try hal.pipeline(hal.caps.isMetal4TensorCapable ? "qwg_gemm_q4g_h16" : "qwg_gemm_q4g_sg")
        let (cb, enc) = try XCTUnwrap(hal.begin())
        enc.setComputePipelineState(pso)
        enc.bindTensors(wTV, xTV, y64T, y64T, startIndex: 0)
        enc.setUInt32s(n, k, startIndex: 5)
        enc.setUInt32s(k, n, startIndex: 9)
        enc.setUInt32s(rows, startIndex: 4)
        enc.dispatchThreadgroups(MTLSize(width: n / 64, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.bindTensors(wTV, xTV, y32T, y32T, startIndex: 0)
        enc.setUInt32s(rows | 0x4000_0000, startIndex: 4)
        enc.dispatchThreadgroups(MTLSize(width: n / 64, height: rows / 32, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let p64 = y64B.contents().bindMemory(to: Float16.self, capacity: rows * n)
        let p32 = y32B.contents().bindMemory(to: Float16.self, capacity: rows * n)
        var maxDiff: Float = 0
        for idx in 0..<(rows * n) { maxDiff = max(maxDiff, abs(Float(p64[idx]) - Float(p32[idx]))) }
        XCTAssertLessThan(maxDiff, 1e-2)
    }
}
