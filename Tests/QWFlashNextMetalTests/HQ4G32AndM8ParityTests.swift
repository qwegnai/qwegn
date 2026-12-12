// HQ4G32AndM8ParityTests.swift — GPU parity for fused HQ4_G32 HC kernels and M=5..8 halves/non-halves GEMV/argmax.
import Foundation
import XCTest
import QWCore
import QWHAL
import QWAlloc
import QWGEMM
import QWQuant
@testable import QWHyperPLE

final class HQ4G32AndM8ParityTests: XCTestCase {
    private static func makeDescriptor(hidden: Int = 128) throws -> QWModelDescriptor {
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
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "num_experts": 32,
            "num_experts_per_tok": 4,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "hc_count": 4,
            "hc_lowrank": 64,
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

    private static func makeSynthBank(
        arena: QWArena, n: Int, k: Int, kind: QWWeightView.ContainerKind, seed: UInt32
    ) throws -> QWWeightView {
        let rowBytes = kind.rowBytes(k: k)
        let group = kind.groupSize
        let gBytes = rowBytes / (k / group)
        var s = seed
        var raw = Data(capacity: n * rowBytes)
        for r in 0..<n {
            for g in 0..<(k / group) {
                var blk = [UInt8](repeating: 0, count: gBytes)
                let bitScale: Float = kind.bits == 8 ? (0.015 / 16.0) : 0.015
                let sc = Float16(bitScale * (1.0 + 0.1 * Float((r + g) % 5)))
                let mn = kind.isIncumbentContainer
                    ? Float16(-1031.0 * Float(sc))
                    : Float16(-Float(1 << (kind.bits - 1)) * Float(sc) - 0.01 * Float((r + g) % 3))
                let scB = sc.bitPattern, mnB = mn.bitPattern
                blk[0] = UInt8(scB & 0xFF); blk[1] = UInt8(scB >> 8)
                blk[2] = UInt8(mnB & 0xFF); blk[3] = UInt8(mnB >> 8)
                for i in 4..<gBytes {
                    s = s &* 1664525 &+ 1013904223
                    blk[i] = UInt8((s >> 16) & 0xFF)
                }
                raw.append(contentsOf: blk)
            }
        }
        let wBuf = try arena.weightsRegion().allocate(QWTensorShape([raw.count / 2], .f16))
        let wDst = arena.cpuPointer(of: wBuf)
        withExtendedLifetime(wBuf.region.buffer) {
            raw.withUnsafeBytes { bytes in
                wDst.copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
            }
        }
        return try XCTUnwrap(QWWeightView(blocks: wBuf, n: n, k: k, containerKind: kind))
    }

    func testFusedHQ4G32HCNormDownInjectAndUpMixMatchUnfusedRef() throws {
        let desc = try Self.makeDescriptor(hidden: 128)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")

        let hidden = 128, hc = 4, width = hc * hidden, lowrank = 64, maxRows = 8
        let arena = try QWArena(hal: hal, weights: 4 << 20, activations: 12 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let downW = try Self.makeSynthBank(arena: arena, n: lowrank, k: width, kind: .incumbentHQ4G32, seed: 0xD101)
        let upW = try Self.makeSynthBank(arena: arena, n: width, k: lowrank, kind: .incumbentHQ4G32, seed: 0xD102)

        let normW = try act.allocate(QWTensorShape([width], .f32))
        let injW = try act.allocate(QWTensorShape([hc * width], .bf16))
        let xIn = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let srcIn = try act.allocate(QWTensorShape([maxRows * hidden], .f32))
        let injIn = try act.allocate(QWTensorShape([maxRows * hc], .f32))
        let xOutRef = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let xOutGot = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let xnRef = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let xnGot = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let rotWRef = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let lowRef = try act.allocate(QWTensorShape([maxRows * lowrank], .f32))
        let lowGot = try act.allocate(QWTensorShape([maxRows * lowrank], .f32))
        let yInjRef = try act.allocate(QWTensorShape([maxRows * hc], .f32))
        let yInjGot = try act.allocate(QWTensorShape([maxRows * hc], .f32))
        let mixRef = try act.allocate(QWTensorShape([maxRows * hidden], .f32))
        let mixGot = try act.allocate(QWTensorShape([maxRows * hidden], .f32))
        let rotRef = try act.allocate(QWTensorShape([maxRows * hidden], .f32))
        let rotGot = try act.allocate(QWTensorShape([maxRows * hidden], .f32))

        arena.write(normW, from: Self.randF32(width, seed: 0x501, scale: 0.2))
        arena.write(injW, from: Self.randF32(hc * width, seed: 0x502, scale: 0.1).map { UInt16($0.bitPattern >> 16) })
        arena.write(xIn, from: Self.randF32(maxRows * width, seed: 0x503, scale: 0.3))
        arena.write(srcIn, from: Self.randF32(maxRows * hidden, seed: 0x504, scale: 0.2))
        arena.write(injIn, from: Self.randF32(maxRows * hc, seed: 0x505, scale: 0.5))

        for headOnly in [false, true] {
            let hcParam = headOnly ? 0 : hc
            guard let (cbR, encR) = hal.begin() else { throw XCTSkip("no command buffer") }
            try QWGemm.encodeFnHCInjectNormRot(
                encR, hal: hal, base: xIn, src: srcIn, inj: injIn, xOut: xOutRef,
                weight: normW, xn: xnRef, rot: rotWRef, rows: maxRows, width: width, hidden: hidden, eps: 1e-6)
            encR.memoryBarrier(scope: .buffers)
            try QWGemm.encodeFnHCDownInjectDecode(
                encR, hal: hal, downWeight: downW, xRot: rotWRef, yLow: lowRef,
                injWeight: headOnly ? normW : injW, xXn: xnRef, yInj: headOnly ? lowRef : yInjRef,
                hc: hcParam, scale: Float(hc), rows: maxRows)
            encR.memoryBarrier(scope: .buffers)
            for r in 0..<maxRows {
                try QWGemm.encodeFnHCUpMixRot(
                    encR, hal: hal, upWeight: upW,
                    hcLow: lowRef.slice(byteOffset: r * lowrank * 4, count: lowrank, dtype: .f32),
                    xn: xnRef.slice(byteOffset: r * width * 4, count: width, dtype: .f32),
                    mixed: mixRef.slice(byteOffset: r * hidden * 4, count: hidden, dtype: .f32),
                    rotMixed: rotRef.slice(byteOffset: r * hidden * 4, count: hidden, dtype: .f32),
                    rows: 1, hidden: hidden, hc: hc)
            }
            hal.end(cbR, encR); cbR.waitUntilCompleted()
            XCTAssertNil(cbR.error)
            let wantXOut = arena.read(xOutRef, as: Float.self, count: maxRows * width)
            let wantXN = arena.read(xnRef, as: Float.self, count: maxRows * width)
            let wantLow = arena.read(lowRef, as: Float.self, count: maxRows * lowrank)
            let wantYInj = arena.read(yInjRef, as: Float.self, count: maxRows * hc)
            let wantMix = arena.read(mixRef, as: Float.self, count: maxRows * hidden)
            let wantRot = arena.read(rotRef, as: Float.self, count: maxRows * hidden)

            for rows in [1, 2, 4, 6, 8] {
                guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
                let ok = try QWGemm.encodeFnHCNormDownInjectDecode(
                    enc, hal: hal, downWeight: downW,
                    x: xIn, src: srcIn, inj: injIn, xOut: xOutGot,
                    normWeight: normW, xn: xnGot, yLow: lowGot,
                    injWeight: headOnly ? normW : injW, yInj: headOnly ? lowGot : yInjGot,
                    width: width, hidden: hidden, eps: 1e-6, hc: hcParam, scale: Float(hc), rows: rows)
                XCTAssertTrue(ok, "incumbent HQ4_G32 must use fused HC norm+down+inject")
                enc.memoryBarrier(scope: .buffers)
                try QWGemm.encodeFnHCUpMixRot(
                    enc, hal: hal, upWeight: upW, hcLow: lowGot, xn: xnGot,
                    mixed: mixGot, rotMixed: rotGot, rows: rows, hidden: hidden, hc: hc)
                hal.end(cb, enc); cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
                let dXOut = zip(arena.read(xOutGot, as: Float.self, count: rows * width), wantXOut.prefix(rows * width)).map { abs($0 - $1) }.max() ?? 0
                let dXN = zip(arena.read(xnGot, as: Float.self, count: rows * width), wantXN.prefix(rows * width)).map { abs($0 - $1) }.max() ?? 0
                let dLow = zip(arena.read(lowGot, as: Float.self, count: rows * lowrank), wantLow.prefix(rows * lowrank)).map { abs($0 - $1) }.max() ?? 0
                let dMix = zip(arena.read(mixGot, as: Float.self, count: rows * hidden), wantMix.prefix(rows * hidden)).map { abs($0 - $1) }.max() ?? 0
                let dRot = zip(arena.read(rotGot, as: Float.self, count: rows * hidden), wantRot.prefix(rows * hidden)).map { abs($0 - $1) }.max() ?? 0
                XCTAssertLessThan(dXOut, 1e-5, "xOut mismatch headOnly=\(headOnly) rows=\(rows): \(dXOut)")
                XCTAssertLessThan(dXN, 1e-5, "xn mismatch headOnly=\(headOnly) rows=\(rows): \(dXN)")
                XCTAssertLessThan(dLow, 1e-4, "low mismatch headOnly=\(headOnly) rows=\(rows): \(dLow)")
                XCTAssertLessThan(dMix, 1e-4, "mix mismatch headOnly=\(headOnly) rows=\(rows): \(dMix)")
                XCTAssertLessThan(dRot, 1e-4, "rot mismatch headOnly=\(headOnly) rows=\(rows): \(dRot)")
                if !headOnly {
                    let dInj = zip(arena.read(yInjGot, as: Float.self, count: rows * hc), wantYInj.prefix(rows * hc)).map { abs($0 - $1) }.max() ?? 0
                    XCTAssertLessThan(dInj, 1e-5, "yInj mismatch rows=\(rows): \(dInj)")
                }
            }
        }
    }

    func testF32V4AndArgmaxM8HalvesAndNonHalvesMatchRow1() throws {
        let desc = try Self.makeDescriptor(hidden: 128)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")

        let maxM = 8
        let shapes: [(n: Int, k: Int)] = [
            (n: 100, k: 512),   // halves == true (512/32 = 16 % 32 == 16), non-multiple-of-16 N
            (n: 99, k: 1024),   // halves == false (1024/32 = 32 % 32 == 0), odd N
        ]
        let kinds: [QWWeightView.ContainerKind] = [
            .incumbentHQ4G32,
            .rotatedHQ(bits: 4, group: 64),
            .rotatedHQ(bits: 8, group: 32),
        ]

        for (si, shape) in shapes.enumerated() {
            let (n, k) = shape
            let slots = QWGemm.blockArgmaxSlots(n)
            let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 8 << 20, kv: 0, gdnStates: 0)
            let act = arena.activationsRegion()
            let xT = try act.allocate(QWTensorShape([maxM * k], .f32))
            let yRef = try act.allocate(QWTensorShape([maxM * n], .f32))
            let yGot = try act.allocate(QWTensorShape([maxM * n], .f32))
            let kHiRef = try act.allocate(QWTensorShape([maxM * slots], .i32))
            let kLoRef = try act.allocate(QWTensorShape([maxM * slots], .i32))
            let kHiGot = try act.allocate(QWTensorShape([maxM * slots], .i32))
            let kLoGot = try act.allocate(QWTensorShape([maxM * slots], .i32))
            let tokRef = try act.allocate(QWTensorShape([maxM], .i32))
            let tokGot = try act.allocate(QWTensorShape([maxM], .i32))
            arena.write(xT, from: Self.randF32(maxM * k, seed: UInt64(0x7000 + si), scale: 0.35))

            for (ki, kind) in kinds.enumerated() {
                let wView = try Self.makeSynthBank(arena: arena, n: n, k: k, kind: kind, seed: UInt32(0xE100 + si * 16 + ki))
                guard let (cbR, encR) = hal.begin() else { throw XCTSkip("no command buffer") }
                for m in 0..<maxM {
                    let xm = xT.slice(byteOffset: m * k * 4, count: k, dtype: .f32)
                    let ym = yRef.slice(byteOffset: m * n * 4, count: n, dtype: .f32)
                    let hm = kHiRef.slice(byteOffset: m * slots * 4, count: slots, dtype: .i32)
                    let lm = kLoRef.slice(byteOffset: m * slots * 4, count: slots, dtype: .i32)
                    let tm = tokRef.slice(byteOffset: m * 4, count: 1, dtype: .i32)
                    try QWGemm.encodeHQ4F32V4Argmax(encR, hal: hal, weight: wView, x: xm, y: ym, keysHi: hm, keysLo: lm, rows: 1)
                    encR.memoryBarrier(scope: .buffers)
                    try QWGemm.encodeArgmaxFin(encR, hal: hal, keysHi: hm, keysLo: lm, token: tm, slots: slots, rows: 1)
                }
                hal.end(cbR, encR); cbR.waitUntilCompleted()
                XCTAssertNil(cbR.error)
                let wantY = arena.read(yRef, as: Float.self, count: maxM * n)
                let wantTok = arena.read(tokRef, as: Int32.self, count: maxM)

                for rows in 5...maxM {
                    guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
                    try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: wView, x: xT, y: yGot, rows: rows)
                    hal.end(cb, enc); cb.waitUntilCompleted()
                    XCTAssertNil(cb.error)
                    let gotV4 = arena.read(yGot, as: Float.self, count: rows * n)
                    let maxDiffV4 = zip(gotV4, wantY.prefix(rows * n)).map { abs($0 - $1) }.max() ?? 0
                    XCTAssertLessThan(maxDiffV4, 1e-4, "v4 m8 mismatch kind=\(kind) n=\(n) k=\(k) rows=\(rows): \(maxDiffV4)")

                    for writeLogits in [true, false] {
                        guard let (cbA, encA) = hal.begin() else { throw XCTSkip("no command buffer") }
                        try QWGemm.encodeHQ4F32V4Argmax(
                            encA, hal: hal, weight: wView, x: xT, y: yGot,
                            keysHi: kHiGot, keysLo: kLoGot, rows: rows, writeLogits: writeLogits)
                        encA.memoryBarrier(scope: .buffers)
                        try QWGemm.encodeArgmaxFin(encA, hal: hal, keysHi: kHiGot, keysLo: kLoGot, token: tokGot, slots: slots, rows: rows)
                        hal.end(cbA, encA); cbA.waitUntilCompleted()
                        XCTAssertNil(cbA.error)
                        let gotTok = arena.read(tokGot, as: Int32.self, count: rows)
                        XCTAssertEqual(gotTok, Array(wantTok.prefix(rows)), "argmax m8 mismatch kind=\(kind) n=\(n) k=\(k) rows=\(rows) writeY=\(writeLogits)")
                        if writeLogits {
                            let gotAM = arena.read(yGot, as: Float.self, count: rows * n)
                            let maxDiffAM = zip(gotAM, wantY.prefix(rows * n)).map { abs($0 - $1) }.max() ?? 0
                            XCTAssertLessThan(maxDiffAM, 1e-4, "am m8 logits mismatch kind=\(kind) n=\(n) k=\(k) rows=\(rows): \(maxDiffAM)")
                        }
                    }
                }
            }
        }
    }

    func testF32V4ArgmaxApple9Rows1To8AndDummyLogitBuffer() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true", "Requires Apple Silicon GPU")
        let prior = getenv("QW_SIMULATE_GPU_FAMILY").map { String(cString: $0) }
        setenv("QW_SIMULATE_GPU_FAMILY", "apple9", 1)
        defer {
            if let prior { setenv("QW_SIMULATE_GPU_FAMILY", prior, 1) } else { unsetenv("QW_SIMULATE_GPU_FAMILY") }
        }
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: try Self.makeDescriptor(hidden: 128)))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")
        XCTAssertEqual(hal.caps.registerBudgetTier, .gpr96Pro)

        let n = 99, k = 128, maxM = 8
        let slots = QWGemm.blockArgmaxSlots(n)
        let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 8 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let xT = try act.allocate(QWTensorShape([maxM * k], .f32))
        let yRef = try act.allocate(QWTensorShape([maxM * n], .f32))
        let yGot = try act.allocate(QWTensorShape([maxM * n], .f32))
        let yDummy = try act.allocate(QWTensorShape([n], .f32))
        let kHiRef = try act.allocate(QWTensorShape([maxM * slots], .i32))
        let kLoRef = try act.allocate(QWTensorShape([maxM * slots], .i32))
        let kHiGot = try act.allocate(QWTensorShape([maxM * slots], .i32))
        let kLoGot = try act.allocate(QWTensorShape([maxM * slots], .i32))
        let tokRef = try act.allocate(QWTensorShape([maxM], .i32))
        let tokGot = try act.allocate(QWTensorShape([maxM], .i32))
        arena.write(xT, from: Self.randF32(maxM * k, seed: 0x9A99, scale: 0.35))

        let kinds: [QWWeightView.ContainerKind] = [
            .incumbentHQ4G32,
            .rotatedHQ(bits: 4, group: 64),
            .rotatedHQ(bits: 8, group: 32),
            .shvq(bits: 4, group: 32),
        ]
        for (ki, kind) in kinds.enumerated() {
            let wView = try Self.makeSynthBank(arena: arena, n: n, k: k, kind: kind, seed: UInt32(0xF100 + ki))
            guard let (cbR, encR) = hal.begin() else { throw XCTSkip("no command buffer") }
            for m in 0..<maxM {
                let xm = xT.slice(byteOffset: m * k * 4, count: k, dtype: .f32)
                let ym = yRef.slice(byteOffset: m * n * 4, count: n, dtype: .f32)
                let hm = kHiRef.slice(byteOffset: m * slots * 4, count: slots, dtype: .i32)
                let lm = kLoRef.slice(byteOffset: m * slots * 4, count: slots, dtype: .i32)
                let tm = tokRef.slice(byteOffset: m * 4, count: 1, dtype: .i32)
                try QWGemm.encodeHQ4F32V4Argmax(encR, hal: hal, weight: wView, x: xm, y: ym, keysHi: hm, keysLo: lm, rows: 1)
                encR.memoryBarrier(scope: .buffers)
                try QWGemm.encodeArgmaxFin(encR, hal: hal, keysHi: hm, keysLo: lm, token: tm, slots: slots, rows: 1)
            }
            hal.end(cbR, encR); cbR.waitUntilCompleted()
            XCTAssertNil(cbR.error)
            let wantY = arena.read(yRef, as: Float.self, count: maxM * n)
            let wantTok = arena.read(tokRef, as: Int32.self, count: maxM)

            for rows in 1...maxM {
                for writeLogits in [true, false] {
                    guard let (cbA, encA) = hal.begin() else { throw XCTSkip("no command buffer") }
                    try QWGemm.encodeHQ4F32V4Argmax(
                        encA, hal: hal, weight: wView, x: xT, y: writeLogits ? yGot : yDummy,
                        keysHi: kHiGot, keysLo: kLoGot, rows: rows, writeLogits: writeLogits)
                    encA.memoryBarrier(scope: .buffers)
                    try QWGemm.encodeArgmaxFin(encA, hal: hal, keysHi: kHiGot, keysLo: kLoGot, token: tokGot, slots: slots, rows: rows)
                    hal.end(cbA, encA); cbA.waitUntilCompleted()
                    XCTAssertNil(cbA.error)
                    let gotTok = arena.read(tokGot, as: Int32.self, count: rows)
                    XCTAssertEqual(gotTok, Array(wantTok.prefix(rows)), "apple9 argmax kind=\(kind) rows=\(rows) writeY=\(writeLogits)")
                    if writeLogits {
                        let gotAM = arena.read(yGot, as: Float.self, count: rows * n)
                        let maxDiff = zip(gotAM, wantY.prefix(rows * n)).map { abs($0 - $1) }.max() ?? 0
                        XCTAssertLessThan(maxDiff, 1e-4, "apple9 logits kind=\(kind) rows=\(rows): \(maxDiff)")
                    }
                }
            }
        }
    }
}
