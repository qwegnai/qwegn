// QWNormW4A8FusionTests.swift — 0-ULP memcmp tests for Wave 3 sandwich W4A8
// lease emission (G64/G128/G256, rotated/standard) and mHC post-branch norm fusion.
import Foundation
import Metal
import XCTest
@testable import QWNorm
import QWAlloc
import QWCore
import QWHAL

final class QWNormW4A8FusionTests: XCTestCase {
    private static func quantKernelName(groupSize: Int) -> String {
        switch groupSize {
        case 64: return "qwg_quant_a8_g64"
        case 128: return "qwg_quant_a8_g128"
        default: return "qwg_quant_a8_g256"
        }
    }

    private func assertSandwichLeaseExact(
        hal: QWHal,
        rows: Int,
        hidden: Int,
        groupSize: Int,
        applyFwht32: Bool
    ) throws {
        let count = rows * hidden
        let arena = try QWArena(hal: hal, weights: 0, activations: count * 12 + hidden * 8 + 16384, kv: 0, gdnStates: 0)
        let region = arena.activationsRegion()
        let resRef = try region.allocate(QWTensorShape([count], .f16))
        let resFused = try region.allocate(QWTensorShape([count], .f16))
        let branch = try region.allocate(QWTensorShape([count], .f16))
        let postGamma = try region.allocate(QWTensorShape([hidden], .f16))
        let preGamma = try region.allocate(QWTensorShape([hidden], .f16))
        let outRef = try region.allocate(QWTensorShape([count], .f16))
        let outFused = try region.allocate(QWTensorShape([count], .f16))

        let resRefPtr = arena.cpuPointer(of: resRef).assumingMemoryBound(to: Float16.self)
        let resFusedPtr = arena.cpuPointer(of: resFused).assumingMemoryBound(to: Float16.self)
        let brPtr = arena.cpuPointer(of: branch).assumingMemoryBound(to: Float16.self)
        let pgPtr = arena.cpuPointer(of: postGamma).assumingMemoryBound(to: Float16.self)
        let ngPtr = arena.cpuPointer(of: preGamma).assumingMemoryBound(to: Float16.self)
        for i in 0..<hidden {
            pgPtr[i] = Float16(sinf(Float(i) * 0.13 + 0.1) * 0.35)
            ngPtr[i] = Float16(cosf(Float(i) * 0.07 - 0.4) * 0.45)
        }
        for i in 0..<count {
            let rv = Float16(sinf(Float(i) * 0.029) * 1.25)
            let bv = Float16(cosf(Float(i) * 0.061) * 0.85)
            resRefPtr[i] = rv
            resFusedPtr[i] = rv
            brPtr[i] = bv
        }

        let scratchRef = try XCTUnwrap(QWW4A8Scratch(device: hal.device, maxRows: max(64, rows), maxK: hidden))
        let scratchFused = try XCTUnwrap(QWW4A8Scratch(device: hal.device, maxRows: max(64, rows), maxK: hidden))
        let postEps: Float = 1e-6
        let preEps: Float = 1e-5

        let (cb, enc) = try XCTUnwrap(hal.begin())
        try QWNorm.encodePostRMSNormSandwichResidual(
            enc, hal: hal,
            residual: resRef, branch: branch, postGamma: postGamma,
            nextPreGamma: preGamma, nextOut: outRef,
            rows: rows, hidden: hidden, postEps: postEps, preEps: preEps,
            postUnitOffset: true, preUnitOffset: true, applyFwht32: applyFwht32
        )
        let qPSO = try hal.pipeline(Self.quantKernelName(groupSize: groupSize))
        enc.setComputePipelineState(qPSO)
        enc.setBuffer(outRef.region.buffer, offset: outRef.region.base + outRef.offset, index: 0)
        enc.setBuffer(scratchRef.buffer, offset: scratchRef.xqOffset, index: 1)
        enc.setBuffer(scratchRef.buffer, offset: scratchRef.xscOffset, index: 2)
        enc.setBuffer(scratchRef.buffer, offset: scratchRef.xsumOffset, index: 3)
        var mks = SIMD4<UInt32>(UInt32(rows), UInt32(hidden), UInt32(hidden), 0)
        enc.setBytes(&mks, length: 16, index: 4)
        let qGrid = (groupSize == 64)
            ? MTLSize(width: (rows + 31) / 32, height: hidden / 64, depth: 1)
            : MTLSize(width: rows, height: 1, depth: 1)
        enc.dispatchThreadgroups(qGrid, threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        let lease = try QWNorm.encodePostRMSNormSandwichResidualA8(
            enc, hal: hal,
            residual: resFused, branch: branch, postGamma: postGamma,
            nextPreGamma: preGamma, nextOut: outFused,
            scratch: scratchFused, groupSize: groupSize,
            rows: rows, hidden: hidden, postEps: postEps, preEps: preEps,
            postUnitOffset: true, preUnitOffset: true, applyFwht32: applyFwht32
        )
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        XCTAssertEqual(lease.tag.rows, rows)
        XCTAssertEqual(lease.tag.k, hidden)
        XCTAssertEqual(lease.tag.granularity, .group(groupSize))
        XCTAssertTrue(scratchFused.matchesQuantLease(
            lease,
            xBuffer: outFused.region.buffer,
            xOffset: outFused.region.base + outFused.offset,
            rows: rows, k: hidden, granularity: .group(groupSize), flags: 0
        ))
        scratchFused.invalidateQuantTag()
        XCTAssertFalse(scratchFused.matchesQuantLease(
            lease,
            xBuffer: outFused.region.buffer,
            xOffset: outFused.region.base + outFused.offset,
            rows: rows, k: hidden, granularity: .group(groupSize), flags: 0
        ))

        XCTAssertEqual(memcmp(arena.cpuPointer(of: resRef), arena.cpuPointer(of: resFused), count * 2), 0)
        XCTAssertEqual(memcmp(arena.cpuPointer(of: outRef), arena.cpuPointer(of: outFused), count * 2), 0)
        let refBase = scratchRef.buffer.contents()
        let fusBase = scratchFused.buffer.contents()
        let groups = hidden / groupSize
        XCTAssertEqual(memcmp(refBase.advanced(by: scratchRef.xqOffset), fusBase.advanced(by: scratchFused.xqOffset), count), 0)
        XCTAssertEqual(memcmp(refBase.advanced(by: scratchRef.xscOffset), fusBase.advanced(by: scratchFused.xscOffset), groups * rows * 4), 0)
        XCTAssertEqual(memcmp(refBase.advanced(by: scratchRef.xsumOffset), fusBase.advanced(by: scratchFused.xsumOffset), groups * rows * 4), 0)
    }

    private func makeMHCGeometry(streams: Int, hidden: Int, iterations: Int) throws -> QWModelGeometry {
        let json = """
        {
          "architectures": ["SenseNovaLoopForConditionalGeneration"],
          "model_type": "sensenova_loop",
          "loop_settings": { "start": 0, "end": 1, "eval_count": 1, "counts": [1] },
          "mhc": { "start": 0, "end": 1, "streams": \(streams), "iterations": \(iterations), "fixed_identity": false, "pre_scale": 1.0 },
          "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": \(hidden),
            "intermediate_size": \(hidden * 2),
            "vocab_size": 1024,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": \(hidden / 8),
            "linear_num_key_heads": 8,
            "linear_num_value_heads": 8,
            "linear_key_head_dim": \(hidden / 8),
            "linear_value_head_dim": \(hidden / 8),
            "linear_conv_kernel_dim": 4,
            "layer_types": ["linear_attention", "full_attention"],
            "max_position_embeddings": 2048,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "eos_token_id": 2
          }
        }
        """.data(using: .utf8)!
        return QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: json))
    }

    private func assertMHCPostBranchZeroULP(streams: Int, rows: Int, hidden: Int, sinkhornIters: Int) throws {
        let geo = try makeMHCGeometry(streams: streams, hidden: hidden, iterations: sinkhornIters)
        let hal = try QWHal(geometry: geo)
        let numRows = 2 * streams + streams * streams
        let numCtrl = streams + streams * streams
        let width = streams * hidden
        let arenaBytes = (rows * width * 2 + numRows * width + numRows + rows * numCtrl * 2) * 4
            + (rows * hidden * 5 + hidden * 2) * 2 + 65536
        let arena = try QWArena(hal: hal, weights: 0, activations: arenaBytes, kv: 0, gdnStates: 0)
        let reg = arena.activationsRegion()

        let streamRef = try reg.allocate(QWTensorShape([rows * width], .f32))
        let streamFused = try reg.allocate(QWTensorShape([rows * width], .f32))
        let wT = try reg.allocate(QWTensorShape([numRows * width], .f32))
        let bT = try reg.allocate(QWTensorShape([numRows], .f32))
        let gammaT = try reg.allocate(QWTensorShape([hidden], .f16))
        let pbGammaT = try reg.allocate(QWTensorShape([hidden], .f16))
        let outRef = try reg.allocate(QWTensorShape([rows * hidden], .f16))
        let outFused = try reg.allocate(QWTensorShape([rows * hidden], .f16))
        let ctrlRef = try reg.allocate(QWTensorShape([rows * numCtrl], .f32))
        let ctrlFused = try reg.allocate(QWTensorShape([rows * numCtrl], .f32))
        let branchRef = try reg.allocate(QWTensorShape([rows * hidden], .f16))
        let branchFused = try reg.allocate(QWTensorShape([rows * hidden], .f16))

        let sRefP = arena.cpuPointer(of: streamRef).assumingMemoryBound(to: Float.self)
        let sFusP = arena.cpuPointer(of: streamFused).assumingMemoryBound(to: Float.self)
        for i in 0..<(rows * width) {
            let v = Float((i % 733) - 366) * 0.0021
            sRefP[i] = v
            sFusP[i] = v
        }
        let wP = arena.cpuPointer(of: wT).assumingMemoryBound(to: Float.self)
        for i in 0..<(numRows * width) { wP[i] = cosf(Float(i % 1024) * 0.017) * 0.04 }
        let bP = arena.cpuPointer(of: bT).assumingMemoryBound(to: Float.self)
        for i in 0..<numRows { bP[i] = sinf(Float(i) * 0.37) * 0.15 }
        let gP = arena.cpuPointer(of: gammaT).assumingMemoryBound(to: Float16.self)
        let pbGP = arena.cpuPointer(of: pbGammaT).assumingMemoryBound(to: Float16.self)
        for i in 0..<hidden {
            gP[i] = Float16(sinf(Float(i) * 0.03) * 0.25)
            pbGP[i] = Float16(cosf(Float(i) * 0.05 + 0.2) * 0.35)
        }
        let cRefP = arena.cpuPointer(of: ctrlRef).assumingMemoryBound(to: Float.self)
        let cFusP = arena.cpuPointer(of: ctrlFused).assumingMemoryBound(to: Float.self)
        for t in 0..<rows {
            for i in 0..<streams {
                let v = 0.45 + 0.12 * Float(i)
                cRefP[t * numCtrl + i] = v
                cFusP[t * numCtrl + i] = v
            }
            for m in 0..<(streams * streams) {
                let v: Float = (m % (streams + 1) == 0) ? 0.65 : 0.12
                cRefP[t * numCtrl + streams + m] = v
                cFusP[t * numCtrl + streams + m] = v
            }
        }
        let brRefP = arena.cpuPointer(of: branchRef).assumingMemoryBound(to: Float16.self)
        let brFusP = arena.cpuPointer(of: branchFused).assumingMemoryBound(to: Float16.self)
        for i in 0..<(rows * hidden) {
            let v = Float16(Float(((i * 11) % 619) - 309) * 0.0045)
            brRefP[i] = v
            brFusP[i] = v
        }

        let psoRows = try hal.pipeline("qwg_mhc_router_norm_rows_f16")
        let rpg = streams == 4 ? 8 : 4
        var uHidden = UInt32(hidden)
        var eps: Float = 1e-6
        var postEps: Float = 1e-5
        var preScale: Float = 1.0
        var uRows = UInt32(rows)
        var itersRef: UInt32 = UInt32(sinkhornIters) | 0x8000_0000
        var itersFused: UInt32 = UInt32(sinkhornIters) | 0x8000_0000 | 0x1000_0000

        let (cb, enc) = try XCTUnwrap(hal.begin())
        // Reference: standalone qwg_rmsnorm_f16 (hasUnitOffset: true) -> unfused qwg_mhc_router_norm_rows_f16
        try QWNorm.encodeArbitraryRMSNorm(
            enc, hal: hal, x: branchRef, gamma: pbGammaT, out: branchRef,
            rows: rows, hidden: hidden, eps: postEps, hasUnitOffset: true
        )
        enc.memoryBarrier(scope: .buffers)
        enc.setComputePipelineState(psoRows)
        for (i, t) in [streamRef, wT, bT, gammaT, outRef, ctrlRef].enumerated() { t.bind(enc, index: i) }
        enc.setBytes(&uHidden, length: 4, index: 6)
        enc.setBytes(&eps, length: 4, index: 7)
        enc.setBytes(&preScale, length: 4, index: 8)
        enc.setBytes(&itersRef, length: 4, index: 9)
        branchRef.bind(enc, index: 10)
        enc.setBytes(&uRows, length: 4, index: 11)
        gammaT.bind(enc, index: 12)
        enc.setBytes(&postEps, length: 4, index: 13)
        enc.dispatchThreadgroups(MTLSize(width: (rows + rpg - 1) / rpg, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // Fused: single dispatch with bit-28 postBranchGamma pre-pass
        enc.setComputePipelineState(psoRows)
        for (i, t) in [streamFused, wT, bT, gammaT, outFused, ctrlFused].enumerated() { t.bind(enc, index: i) }
        enc.setBytes(&uHidden, length: 4, index: 6)
        enc.setBytes(&eps, length: 4, index: 7)
        enc.setBytes(&preScale, length: 4, index: 8)
        enc.setBytes(&itersFused, length: 4, index: 9)
        branchFused.bind(enc, index: 10)
        enc.setBytes(&uRows, length: 4, index: 11)
        pbGammaT.bind(enc, index: 12)
        enc.setBytes(&postEps, length: 4, index: 13)
        enc.dispatchThreadgroups(MTLSize(width: (rows + rpg - 1) / rpg, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        XCTAssertEqual(
            memcmp(arena.cpuPointer(of: streamRef), arena.cpuPointer(of: streamFused), rows * width * 4), 0,
            "mHC stream mismatch C=\(streams) rows=\(rows) H=\(hidden) iters=\(sinkhornIters)"
        )
        XCTAssertEqual(
            memcmp(arena.cpuPointer(of: outRef), arena.cpuPointer(of: outFused), rows * hidden * 2), 0,
            "mHC norm mismatch C=\(streams) rows=\(rows) H=\(hidden) iters=\(sinkhornIters)"
        )
        XCTAssertEqual(
            memcmp(arena.cpuPointer(of: ctrlRef), arena.cpuPointer(of: ctrlFused), rows * numCtrl * 4), 0,
            "mHC ctrl mismatch C=\(streams) rows=\(rows) H=\(hidden) iters=\(sinkhornIters)"
        )
    }

    func testSandwichResidualA8LeaseZeroULPAcrossGroupSizesAndRotation() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Apple Silicon GPU")
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .rotated)
        for groupSize in [64, 128, 256] {
            for fwht in [false, true] {
                try assertSandwichLeaseExact(hal: hal, rows: 17, hidden: 512, groupSize: groupSize, applyFwht32: fwht)
                try assertSandwichLeaseExact(hal: hal, rows: 32, hidden: 2048, groupSize: groupSize, applyFwht32: fwht)
            }
        }
    }

    func testMHCPrefillFusedPostBranchNormZeroULPAndSinkhornMask() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Apple Silicon GPU")
        try assertMHCPostBranchZeroULP(streams: 4, rows: 17, hidden: 256, sinkhornIters: 20)
        try assertMHCPostBranchZeroULP(streams: 4, rows: 32, hidden: 512, sinkhornIters: 20)
        try assertMHCPostBranchZeroULP(streams: 4, rows: 17, hidden: 256, sinkhornIters: 0)
        try assertMHCPostBranchZeroULP(streams: 2, rows: 17, hidden: 256, sinkhornIters: 20)
    }
}
