// Qwen4Wave1ParityTests.swift — Synthetic parity tests for Wave 1 QSA 2-stage radix, GDN split, HQ4 m4, and Head HC fusion.
import Foundation
import XCTest
import QWCore
import QWHAL
import QWAlloc
import QWAttn
import QWGEMM
import QWQuant
@testable import QWHyperPLE

final class Qwen4Wave1ParityTests: XCTestCase {
    private static func makeDescriptor(hidden: Int = 2048, idxHeads: Int = 4, idxDim: Int = 128) throws -> QWModelDescriptor {
        let obj: [String: Any] = [
            "model_type": "qwen4_moe",
            "hidden_size": hidden,
            "vocab_size": 1024,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 131072,
            "eos_token_id": 248044,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "output_gate_type": "sigmoid",
            "indexer_n_heads": idxHeads,
            "indexer_kv_heads": 1,
            "indexer_head_dim": idxDim,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "hc_count": 4,
            "hc_lowrank": 256,
            "rope_parameters": ["rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25],
        ]
        return try QWModelDescriptor.decode(configJSON: try JSONSerialization.data(withJSONObject: obj))
    }

    private static func randF32(_ n: Int, seed: UInt64, scale: Float = 0.25) -> [Float] {
        var s = seed
        return (0..<n).map { _ in
            s = s &* 6364136223846793005 &+ 1442695040888963407
            return Float(Int64(bitPattern: s >> 33) % 2001 - 1000) / 1000.0 * scale
        }
    }

    func testQSATwoStageRadixMatchesSingleTGOnLongContext() throws {
        let desc = try Self.makeDescriptor()
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "QSA radix test requires Apple Silicon GPU")

        let ni = 4, di = 128, topK = 512
        let arena = try QWArena(hal: hal, weights: 4 << 20, activations: 64 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let maxBlocks = 16384
        let maxRows = 8
        let idxQ = try act.allocate(QWTensorShape([maxRows * ni * di], .f32))
        let pooled = try act.allocate(QWTensorShape([maxBlocks * di], .f16))
        let listSingle = try act.allocate(QWTensorShape([maxRows * topK], .i32))
        let listTwoStage = try act.allocate(QWTensorShape([maxRows * topK], .i32))
        let scoresSingle = try act.allocate(QWTensorShape([maxRows * maxBlocks], .i32))
        let scoresTwoStage = try act.allocate(QWTensorShape([maxRows * maxBlocks], .i32))
        let partScores = try act.allocate(QWTensorShape([maxRows * 4096], .i32))
        let partIdx = try act.allocate(QWTensorShape([maxRows * 4096], .i32))

        // Deliberately craft identical columns across groups to stress highest-index tie-breaking.
        let qVals = Self.randF32(maxRows * ni * di, seed: 0x51A1, scale: 0.5)
        let uniquePool = Self.randF32(64 * di, seed: 0x51A2, scale: 0.4).map { Float16($0).bitPattern }
        var poolVals = [UInt16](repeating: 0, count: maxBlocks * di)
        for b in 0..<maxBlocks {
            let src = (b % 64) * di
            poolVals.replaceSubrange((b * di)..<((b + 1) * di), with: uniquePool[src..<(src + di)])
        }
        arena.write(idxQ, from: qVals)
        arena.write(pooled, from: poolVals)

        for (rows, nBlocks) in [(1, 4097), (4, 8192), (8, 6144), (1, 16384)] {
            let pos0 = nBlocks * 4 - 1
            guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
            try QWQSAEncoders.encodeQSASelect(
                enc, hal: hal, idxQ: idxQ, pooled: pooled, list: listSingle,
                rows: rows, blockTopK: topK, pos0: pos0, scores: scoresSingle
            )
            try QWQSAEncoders.encodeQSASelect(
                enc, hal: hal, idxQ: idxQ, pooled: pooled, list: listTwoStage,
                rows: rows, blockTopK: topK, pos0: pos0, scores: scoresTwoStage,
                partScores: partScores, partIdx: partIdx
            )
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let want = arena.read(listSingle, as: Int32.self, count: rows * topK)
            let got = arena.read(listTwoStage, as: Int32.self, count: rows * topK)
            XCTAssertEqual(got, want, "2-stage QSA topK diverged for rows=\(rows) nBlocks=\(nBlocks)")
        }
    }

    func testHQ4F32V4RowBucketsMatchCPUAndHeadHCFusion() throws {
        let desc = try Self.makeDescriptor(hidden: 128)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "HQ4 m4 / HC head fusion test requires Apple Silicon GPU")

        let n = 64, k = 128, maxM = 4
        let arena = try QWArena(hal: hal, weights: 4 << 20, activations: 8 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion(), wReg = arena.weightsRegion()
        var s: UInt32 = 0xBEEF
        var data = Data(), wDeq = [Float](repeating: 0, count: n * k)
        for r in 0..<n {
            for g in 0..<(k / 32) {
                var blk = [UInt8](repeating: 0, count: 20)
                let sc = Float16(0.02 * (1.0 + 0.1 * Float((r + g) % 5)))
                let mn = Float16(-1031.0 * Float(sc))
                let scB = sc.bitPattern, mnB = mn.bitPattern
                blk[0] = UInt8(scB & 0xFF); blk[1] = UInt8(scB >> 8)
                blk[2] = UInt8(mnB & 0xFF); blk[3] = UInt8(mnB >> 8)
                for qIdx in 0..<4 {
                    s = s &* 1664525 &+ 1013904223
                    let word = s
                    for b in 0..<4 { blk[4 + qIdx * 4 + b] = UInt8((word >> (b * 8)) & 0xFF) }
                    for i in 0..<8 {
                        let shift = (i & 1) * 16 + (i >> 1) * 4
                        let nib = Int((word >> shift) & 0xF) + 0x6400
                        let f16 = Float(Float16(bitPattern: UInt16(nib)))
                        wDeq[(r * k) + g * 32 + qIdx * 8 + i] = f16 * Float(sc) + Float(mn)
                    }
                }
                data.append(contentsOf: blk)
            }
        }
        let wBuf = try wReg.allocate(QWTensorShape([data.count / 2], .f16))
        let wDst = arena.cpuPointer(of: wBuf)
        data.withUnsafeBytes { wDst.copyMemory(from: $0.baseAddress!, byteCount: data.count) }
        let wView = try XCTUnwrap(QWWeightView(blocks: wBuf, n: n, k: k, containerKind: .incumbentHQ4G32))

        let xVals = Self.randF32(maxM * k, seed: 0x901, scale: 0.3)
        let xT = try act.allocate(QWTensorShape([maxM * k], .f32))
        let yT = try act.allocate(QWTensorShape([maxM * n], .f32))
        arena.write(xT, from: xVals)

        for rows in 1...maxM {
            guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
            try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: wView, x: xT, y: yT, rows: rows)
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let got = arena.read(yT, as: Float.self, count: rows * n)
            var ref = [Float](repeating: 0, count: rows * n)
            for m in 0..<rows {
                for r in 0..<n {
                    var acc: Float = 0
                    for c in 0..<k { acc += wDeq[r * k + c] * xVals[m * k + c] }
                    ref[m * n + r] = acc
                }
            }
            let err = zip(got, ref).map { abs($0 - $1) }.max() ?? 0
            XCTAssertLessThan(err, 1e-3, "HQ4 m=\(rows) bucket err \(err)")
        }
    }

    func testFNGPUHeadFusedHCDownMatchesUnfused() throws {
        let desc = try Self.makeDescriptor(hidden: 128)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "FNGPUHead fusion test requires Apple Silicon GPU")

        let hidden = 128, hc = 4, width = hc * hidden, lowrank = 64, bits = 4, group = 64
        let arena = try QWArena(hal: hal, weights: 4 << 20, activations: 8 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion(), wReg = arena.weightsRegion()
        let gBytes = QWWeightView.ContainerKind.rotatedHQ(bits: bits, group: group).rowBytes(k: width) / (width / group)
        var s: UInt32 = 0xCAFE
        var raw = Data(capacity: lowrank * (width / group) * gBytes)
        for r in 0..<lowrank {
            for g in 0..<(width / group) {
                var blk = [UInt8](repeating: 0, count: gBytes)
                let sc = Float16(0.015 * (1.0 + 0.1 * Float((r + g) % 5))).bitPattern
                let mn = Float16(-0.01 * Float((r + g) % 3)).bitPattern
                blk[0] = UInt8(sc & 0xFF); blk[1] = UInt8(sc >> 8)
                blk[2] = UInt8(mn & 0xFF); blk[3] = UInt8(mn >> 8)
                for i in 4..<gBytes { s = s &* 1664525 &+ 1013904223; blk[i] = UInt8((s >> 16) & 0xFF) }
                raw.append(contentsOf: blk)
            }
        }
        let wBuf = try wReg.allocate(QWTensorShape([raw.count / 2], .f16))
        let wDst = arena.cpuPointer(of: wBuf)
        raw.withUnsafeBytes { wDst.copyMemory(from: $0.baseAddress!, byteCount: raw.count) }
        let downW = try XCTUnwrap(QWWeightView(
            blocks: wBuf, n: lowrank, k: width, containerKind: .rotatedHQ(bits: bits, group: group)))

        let maxRows = 4
        let normW = try act.allocate(QWTensorShape([width], .f32))
        let xIn = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let xnF = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let xnU = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let rotU = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let lowF = try act.allocate(QWTensorShape([maxRows * lowrank], .f32))
        let lowU = try act.allocate(QWTensorShape([maxRows * lowrank], .f32))
        arena.write(normW, from: Self.randF32(width, seed: 0x111, scale: 0.2))
        arena.write(xIn, from: Self.randF32(maxRows * width, seed: 0x222, scale: 0.3))

        for rows in [1, 4] {
            guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
            let didFuse = try QWGemm.encodeFnHCNormDownInjectDecode(
                enc, hal: hal, downWeight: downW, x: xIn, src: nil, inj: nil, xOut: nil,
                normWeight: normW, xn: xnF, yLow: lowF, injWeight: normW, yInj: lowF,
                width: width, hidden: hidden, eps: 1e-6, hc: 0, scale: Float(hc), rows: rows)
            XCTAssertTrue(didFuse)
            try QWGemm.encodeFnHCNormRot(
                enc, hal: hal, x: xIn, weight: normW, xn: xnU, rot: rotU,
                rows: rows, width: width, hidden: hidden, eps: 1e-6)
            enc.memoryBarrier(scope: .buffers)
            try QWGemm.encodeHQ4F32V4(
                enc, hal: hal, weight: downW, x: rotU, y: lowU, rows: rows, epi: 1, scale: Float(hc))
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let dx = zip(arena.read(xnF, as: Float.self, count: rows * width),
                         arena.read(xnU, as: Float.self, count: rows * width)).map { abs($0 - $1) }.max() ?? 0
            let dl = zip(arena.read(lowF, as: Float.self, count: rows * lowrank),
                         arena.read(lowU, as: Float.self, count: rows * lowrank)).map { abs($0 - $1) }.max() ?? 0
            XCTAssertLessThan(dx, 1e-6, "Head HC xn mismatch rows=\(rows): \(dx)")
            XCTAssertLessThan(dl, 1e-4, "Head HC down mismatch rows=\(rows): \(dl)")
        }
    }
}
