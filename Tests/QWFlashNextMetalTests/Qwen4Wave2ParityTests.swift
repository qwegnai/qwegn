// Qwen4Wave2ParityTests.swift — Synthetic GPU parity tests for Wave 2 M=5..8 GEMV, HC fast/chunked, MoE, DFlash top-k=1/GPU PLE, and tap==numLayers.
import Foundation
import XCTest
import QWCore
import QWHAL
import QWAlloc
import QWGEMM
import QWGDN
import QWQuant
@testable import QWMTP
@testable import QWHyperPLE
@testable import QWEngine

final class Qwen4Wave2ParityTests: XCTestCase {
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
            raw.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
                wDst.copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
            }
        }
        return try XCTUnwrap(QWWeightView(blocks: wBuf, n: n, k: k, containerKind: kind))
    }

    func testF32V4AndArgmaxM5ToM8BucketsMatchRow1() throws {
        let desc = try Self.makeDescriptor(hidden: 128)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")

        let n = 96, k = 128, maxM = 8
        let arena = try QWArena(hal: hal, weights: 4 << 20, activations: 8 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let xVals = Self.randF32(maxM * k, seed: 0x2026, scale: 0.35)
        let xT = try act.allocate(QWTensorShape([maxM * k], .f32))
        let yRef = try act.allocate(QWTensorShape([maxM * n], .f32))
        let yGot = try act.allocate(QWTensorShape([maxM * n], .f32))
        let slots = QWGemm.blockArgmaxSlots(n)
        let kHiRef = try act.allocate(QWTensorShape([maxM * slots], .i32))
        let kLoRef = try act.allocate(QWTensorShape([maxM * slots], .i32))
        let kHiGot = try act.allocate(QWTensorShape([maxM * slots], .i32))
        let kLoGot = try act.allocate(QWTensorShape([maxM * slots], .i32))
        let tokRef = try act.allocate(QWTensorShape([maxM], .i32))
        let tokGot = try act.allocate(QWTensorShape([maxM], .i32))
        arena.write(xT, from: xVals)

        let kinds: [QWWeightView.ContainerKind] = [
            .incumbentHQ4G32,
            .rotatedHQ(bits: 4, group: 64),
            .rotatedHQ(bits: 8, group: 32),
        ]
        for (ki, kind) in kinds.enumerated() {
            let wView = try Self.makeSynthBank(arena: arena, n: n, k: k, kind: kind, seed: UInt32(0xA100 + ki))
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
                XCTAssertLessThan(maxDiffV4, 1e-4, "f32_v4 mismatch kind=\(kind) rows=\(rows): \(maxDiffV4)")

                guard let (cbA, encA) = hal.begin() else { throw XCTSkip("no command buffer") }
                try QWGemm.encodeHQ4F32V4Argmax(encA, hal: hal, weight: wView, x: xT, y: yGot, keysHi: kHiGot, keysLo: kLoGot, rows: rows)
                encA.memoryBarrier(scope: .buffers)
                try QWGemm.encodeArgmaxFin(encA, hal: hal, keysHi: kHiGot, keysLo: kLoGot, token: tokGot, slots: slots, rows: rows)
                hal.end(cbA, encA); cbA.waitUntilCompleted()
                XCTAssertNil(cbA.error)
                let gotAM = arena.read(yGot, as: Float.self, count: rows * n)
                let gotTok = arena.read(tokGot, as: Int32.self, count: rows)
                let maxDiffAM = zip(gotAM, wantY.prefix(rows * n)).map { abs($0 - $1) }.max() ?? 0
                XCTAssertLessThan(maxDiffAM, 1e-4, "f32_v4_am mismatch kind=\(kind) rows=\(rows): \(maxDiffAM)")
                XCTAssertEqual(gotTok, Array(wantTok.prefix(rows)), "argmax token mismatch kind=\(kind) rows=\(rows)")
            }
        }
    }

    func testChunkedHCNormDownInjectAndUpMixRows5To8MatchRow1() throws {
        let desc = try Self.makeDescriptor(hidden: 128)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")

        let hidden = 128, hc = 4, width = hc * hidden, lowrank = 64, maxRows = 8
        let arena = try QWArena(hal: hal, weights: 4 << 20, activations: 8 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let kind = QWWeightView.ContainerKind.rotatedHQ(bits: 4, group: 64)
        let downW = try Self.makeSynthBank(arena: arena, n: lowrank, k: width, kind: kind, seed: 0xC101)
        let upW = try Self.makeSynthBank(arena: arena, n: width, k: lowrank, kind: kind, seed: 0xC102)

        let normW = try act.allocate(QWTensorShape([width], .f32))
        let injW = try act.allocate(QWTensorShape([hc * width], .bf16))
        let xIn = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let srcIn = try act.allocate(QWTensorShape([maxRows * hidden], .f32))
        let injIn = try act.allocate(QWTensorShape([maxRows * hc], .f32))
        let xOutRef = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let xOutGot = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let xnRef = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let xnGot = try act.allocate(QWTensorShape([maxRows * width], .f32))
        let lowRef = try act.allocate(QWTensorShape([maxRows * lowrank], .f32))
        let lowGot = try act.allocate(QWTensorShape([maxRows * lowrank], .f32))
        let yInjRef = try act.allocate(QWTensorShape([maxRows * hc], .f32))
        let yInjGot = try act.allocate(QWTensorShape([maxRows * hc], .f32))
        let mixRef = try act.allocate(QWTensorShape([maxRows * hidden], .f32))
        let mixGot = try act.allocate(QWTensorShape([maxRows * hidden], .f32))
        let rotRef = try act.allocate(QWTensorShape([maxRows * hidden], .f32))
        let rotGot = try act.allocate(QWTensorShape([maxRows * hidden], .f32))

        arena.write(normW, from: Self.randF32(width, seed: 0x101, scale: 0.2))
        arena.write(injW, from: Self.randF32(hc * width, seed: 0x102, scale: 0.1).map { UInt16($0.bitPattern >> 16) })
        arena.write(xIn, from: Self.randF32(maxRows * width, seed: 0x103, scale: 0.3))
        arena.write(srcIn, from: Self.randF32(maxRows * hidden, seed: 0x104, scale: 0.2))
        arena.write(injIn, from: Self.randF32(maxRows * hc, seed: 0x105, scale: 0.5))

        for headOnly in [false, true] {
            let hcParam = headOnly ? 0 : hc
            guard let (cbR, encR) = hal.begin() else { throw XCTSkip("no command buffer") }
            for r in 0..<maxRows {
                let ok = try QWGemm.encodeFnHCNormDownInjectDecode(
                    encR, hal: hal, downWeight: downW,
                    x: xIn.slice(byteOffset: r * width * 4, count: width, dtype: .f32),
                    src: srcIn.slice(byteOffset: r * hidden * 4, count: hidden, dtype: .f32),
                    inj: injIn.slice(byteOffset: r * hc * 4, count: hc, dtype: .f32),
                    xOut: xOutRef.slice(byteOffset: r * width * 4, count: width, dtype: .f32),
                    normWeight: normW,
                    xn: xnRef.slice(byteOffset: r * width * 4, count: width, dtype: .f32),
                    yLow: lowRef.slice(byteOffset: r * lowrank * 4, count: lowrank, dtype: .f32),
                    injWeight: headOnly ? normW : injW,
                    yInj: headOnly ? lowRef : yInjRef.slice(byteOffset: r * hc * 4, count: hc, dtype: .f32),
                    width: width, hidden: hidden, eps: 1e-6, hc: hcParam, scale: Float(hc), rows: 1)
                XCTAssertTrue(ok)
            }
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
            let wantLow = arena.read(lowRef, as: Float.self, count: maxRows * lowrank)
            let wantYInj = arena.read(yInjRef, as: Float.self, count: maxRows * hc)
            let wantMix = arena.read(mixRef, as: Float.self, count: maxRows * hidden)
            let wantRot = arena.read(rotRef, as: Float.self, count: maxRows * hidden)

            for rows in 5...maxRows {
                guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
                let ok = try QWGemm.encodeFnHCNormDownInjectDecode(
                    enc, hal: hal, downWeight: downW,
                    x: xIn, src: srcIn, inj: injIn, xOut: xOutGot,
                    normWeight: normW, xn: xnGot, yLow: lowGot,
                    injWeight: headOnly ? normW : injW, yInj: headOnly ? lowGot : yInjGot,
                    width: width, hidden: hidden, eps: 1e-6, hc: hcParam, scale: Float(hc), rows: rows)
                XCTAssertTrue(ok)
                enc.memoryBarrier(scope: .buffers)
                try QWGemm.encodeFnHCUpMixRot(
                    enc, hal: hal, upWeight: upW, hcLow: lowGot, xn: xnGot,
                    mixed: mixGot, rotMixed: rotGot, rows: rows, hidden: hidden, hc: hc)
                hal.end(cb, enc); cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
                let dXOut = zip(arena.read(xOutGot, as: Float.self, count: rows * width), wantXOut.prefix(rows * width)).map { abs($0 - $1) }.max() ?? 0
                let dLow = zip(arena.read(lowGot, as: Float.self, count: rows * lowrank), wantLow.prefix(rows * lowrank)).map { abs($0 - $1) }.max() ?? 0
                let dMix = zip(arena.read(mixGot, as: Float.self, count: rows * hidden), wantMix.prefix(rows * hidden)).map { abs($0 - $1) }.max() ?? 0
                let dRot = zip(arena.read(rotGot, as: Float.self, count: rows * hidden), wantRot.prefix(rows * hidden)).map { abs($0 - $1) }.max() ?? 0
                XCTAssertLessThan(dXOut, 1e-6, "HC xOut mismatch headOnly=\(headOnly) rows=\(rows): \(dXOut)")
                XCTAssertLessThan(dLow, 1e-5, "HC low mismatch headOnly=\(headOnly) rows=\(rows): \(dLow)")
                XCTAssertLessThan(dMix, 1e-5, "HC mix mismatch headOnly=\(headOnly) rows=\(rows): \(dMix)")
                XCTAssertLessThan(dRot, 1e-5, "HC rot mismatch headOnly=\(headOnly) rows=\(rows): \(dRot)")
                if !headOnly {
                    let dInj = zip(arena.read(yInjGot, as: Float.self, count: rows * hc), wantYInj.prefix(rows * hc)).map { abs($0 - $1) }.max() ?? 0
                    XCTAssertLessThan(dInj, 1e-5, "HC yInj mismatch rows=\(rows): \(dInj)")
                }
            }
        }
    }

    func testHyperStreamMoERows2To8MatchesRow1AndBudgetIncludesDFlash() throws {
        let desc = try Self.makeDescriptor(hidden: 128)
        let geom = QWModelGeometry(descriptor: desc)
        let hal = try QWHal(geometry: geom)
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")

        let baseNoSpec = FNGPUScratch.MemoryBudget.arenaBaseScratchBytes(
            descriptor: desc, hasMTP: false, hasDFlash: false, capacity: 4096)
        let baseDFlash = FNGPUScratch.MemoryBudget.arenaBaseScratchBytes(
            descriptor: desc, hasMTP: false, hasDFlash: true, capacity: 4096)
        XCTAssertGreaterThan(baseDFlash, baseNoSpec, "DFlash arena budget must include verifyStack + QSA verify states")

        let hidden = 128, experts = 32, topK = 4, inter = 64, sharedInter = 64, maxRows = 8
        let kinds: [QWWeightView.ContainerKind] = [
            .incumbentHQ4G32,
            .rotatedHQ(bits: 4, group: 64),
            .rotatedHQ(bits: 8, group: 32),
        ]
        let prewarmed = QWRuntimeDoorPlanner.planHyperStream(
            geometry: geom, halCaps: hal.caps, kvModeSuffix: "_q4", pack: nil,
            containerKinds: Set(kinds), hasDFlash: false, hasMTP: false,
            hasQSACluster: false, dflashSpecs: []
        )
        try hal.prewarm(specs: prewarmed)
        let ctx = try FNGPUContext(hal: hal, doors: [], geometry: geom)
        hal.freezePipelines()
        let missesBefore = hal.postFreezeMissCount

        for (ki, kind) in kinds.enumerated() {
            let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 8 << 20, kv: 0, gdnStates: 0)
            let act = arena.activationsRegion()
            let xPlain = try act.allocate(QWTensorShape([maxRows * hidden], .f32))
            let outRef = try act.allocate(QWTensorShape([maxRows * hidden], .f32))
            let outGot = try act.allocate(QWTensorShape([maxRows * hidden], .f32))
            arena.write(xPlain, from: Self.randF32(maxRows * hidden, seed: 0x3030, scale: 0.35))
            let routerBF16 = try arena.weightsRegion().allocate(QWTensorShape([(experts + 1) * hidden], .bf16))
            arena.write(routerBF16, from: Self.randF32((experts + 1) * hidden, seed: 0x3031, scale: 0.25).map { UInt16($0.bitPattern >> 16) })
            let sharedGateScalar = routerBF16.slice(byteOffset: experts * hidden * 2, count: hidden, dtype: .bf16)

            let baseSeed = UInt32(0xD100 + ki * 16)
            let gateUp = try Self.makeSynthBank(arena: arena, n: experts * 2 * inter, k: hidden, kind: kind, seed: baseSeed + 1)
            let down = try Self.makeSynthBank(arena: arena, n: experts * hidden, k: inter, kind: kind, seed: baseSeed + 2)
            let shGU = try Self.makeSynthBank(arena: arena, n: 2 * sharedInter, k: hidden, kind: kind, seed: baseSeed + 3)
            let shDn = try Self.makeSynthBank(arena: arena, n: hidden, k: sharedInter, kind: kind, seed: baseSeed + 4)
            let moe = FNGPUMoE(
                gateAndSharedBF16: routerBF16, gateUp: gateUp, down: down,
                sharedGateUp: shGU, sharedDown: shDn, sharedGateScalar: sharedGateScalar,
                experts: experts, topK: topK, intermediate: inter, sharedIntermediate: sharedInter
            )
            let s1 = try FNGPUScratch(arena: arena, T: 1, hidden: hidden, hc: 4, lowrank: 64,
                                      ffn: .moe(moe), ple: nil, gdn: nil, attn: nil)
            let s8 = try FNGPUScratch(arena: arena, T: maxRows, hidden: hidden, hc: 4, lowrank: 64,
                                      ffn: .moe(moe), ple: nil, gdn: nil, attn: nil)

            guard let (cbR, encR) = hal.begin() else { throw XCTSkip("no command buffer") }
            var eR = encR
            for r in 0..<maxRows {
                let xm = xPlain.slice(byteOffset: r * hidden * 4, count: hidden, dtype: .f32)
                let om = outRef.slice(byteOffset: r * hidden * 4, count: hidden, dtype: .f32)
                try QWGemm.encodeH32F32(eR, hal: hal, x: xm, out: s1.rot32, rows: 1, hidden: hidden)
                eR.memoryBarrier(scope: .buffers)
                try FNGPULayerPasses.moe(&eR, ctx: ctx, m: moe, s: s1, mixed: xm, out: om, rows: 1)
            }
            hal.end(cbR, eR); cbR.waitUntilCompleted()
            XCTAssertNil(cbR.error)
            let want = arena.read(outRef, as: Float.self, count: maxRows * hidden)

            act.markSteadyState()
            let allocsBefore = act.steadyStateAllocs
            for rows in [2, 4, 5, 8] {
                guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
                var e = enc
                try QWGemm.encodeH32F32(e, hal: hal, x: xPlain, out: s8.rot32, rows: rows, hidden: hidden)
                e.memoryBarrier(scope: .buffers)
                try FNGPULayerPasses.moe(&e, ctx: ctx, m: moe, s: s8, mixed: xPlain, out: outGot, rows: rows)
                hal.end(cb, e); cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
                let got = arena.read(outGot, as: Float.self, count: rows * hidden)
                let maxDiff = zip(got, want.prefix(rows * hidden)).map { abs($0 - $1) }.max() ?? 0
                XCTAssertLessThan(maxDiff, 1e-4, "HyperStream MoE mismatch kind=\(kind) rows=\(rows): \(maxDiff)")
            }
            XCTAssertEqual(act.steadyStateAllocs, allocsBefore, "HyperStream MoE must perform zero steady-state allocations")
        }
        XCTAssertEqual(hal.postFreezeMissCount, missesBefore, "HyperStream MoE plan must hit zero post-freeze PSO misses")
    }

    private struct DummyNgramRows: FNNgramRows {
        let headDim: Int = 32
        func row(_ id: Int) -> [Float] { [Float](repeating: 0, count: headDim) }
    }

    func testPLENgramRowIdsGPUKernelBitExactAcrossNgramsAndEOS() throws {
        let desc = try Self.makeDescriptor(hidden: 128)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")

        let eos: Int64 = 248_044
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 4 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let tokBuf = try act.allocate(QWTensorShape([8], .i32))
        let rowBuf = try act.allocate(QWTensorShape([2 * 8 * 16], .i32))

        for ngram in [2, 3, 4] {
            let hpn = 4
            let hc = (ngram - 1) * hpn
            let embs = [0, 1].map { pleIdx in
                FNNgramEmbedding(
                    vocab: 248_320, ngram: ngram, headsPerNgram: hpn,
                    baseVocab: 4096, seed: 10007, eos: eos,
                    pleLayerIndex: pleIdx, rows: DummyNgramRows()
                )
            }
            let multBuf = try act.allocate(QWTensorShape([embs.count * ngram * 2], .i32))
            let sizeBuf = try act.allocate(QWTensorShape([embs.count * hc], .i32))
            let offBuf = try act.allocate(QWTensorShape([embs.count * hc], .i32))
            arena.write(multBuf, from: embs.flatMap(\.multipliers))
            arena.write(sizeBuf, from: embs.flatMap { $0.heads.sizes.map(UInt32.init) })
            arena.write(offBuf, from: embs.flatMap { $0.heads.offsets.map(UInt32.init) })

            let history: [Int64] = [42, eos, 123_456, 248_043, 7, 99_991, eos, 5, 19, 200_001, 13, 888]
            for startPos in [0, 1, 2, 4, 6] {
                for rows in [1, 2, 4, 6] where startPos + rows <= history.count {
                    var want = [UInt32](repeating: 0, count: embs.count * rows * hc)
                    want.withUnsafeMutableBufferPointer { dst in
                        QWPLEOperator.writeRowIds(embs, into: dst.baseAddress!, history: history, startPos: startPos, count: rows)
                    }
                    let sliceToks = (0..<rows).map { Int32(history[startPos + $0]) }
                    arena.write(tokBuf, from: sliceToks)
                    func histAt(_ back: Int) -> Int64 {
                        let i = startPos - 1 - back
                        return i >= 0 ? history[i] : eos
                    }
                    let prefix = (histAt(0), histAt(1), histAt(2), histAt(3))
                    guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
                    try QWGemm.encodeFnPLENgramRowIds(
                        enc, hal: hal, tokens: tokBuf, multipliers: multBuf,
                        headSizes: sizeBuf, headOffsets: offBuf, rowIds: rowBuf,
                        eosToken: eos, numTargets: embs.count, rows: rows,
                        ngram: ngram, headsPerNgram: hpn, prefix: prefix
                    )
                    hal.end(cb, enc); cb.waitUntilCompleted()
                    XCTAssertNil(cb.error)
                    let got = arena.read(rowBuf, as: UInt32.self, count: want.count)
                    XCTAssertEqual(got, want, "GPU PLE rowIds mismatch ngram=\(ngram) startPos=\(startPos) rows=\(rows)")
                }
            }
        }
    }

    func testDFlashCapture256ThreadAndAdaptiveB1Bucket() throws {
        let desc = try Self.makeDescriptor(hidden: 256)
        let geom = QWModelGeometry(descriptor: desc)
        let hal = try QWHal(geometry: geom)
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")

        let (sink, _) = try QWTapCaptureSink.makeUnrotated(
            hal: hal, geometry: geom, targetLayerIds: [0, 2], virtualLayerCapture: false, maxRows: 8
        )
        let hidden = 256, hc = 4, width = hc * hidden, rows = 6
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 4 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let baseT = try act.allocate(QWTensorShape([rows * width], .f32))
        let srcT = try act.allocate(QWTensorShape([rows * hidden], .f32))
        let injT = try act.allocate(QWTensorShape([rows * hc], .f32))
        let baseVals = Self.randF32(rows * width, seed: 0x5101, scale: 0.4)
        let srcVals = Self.randF32(rows * hidden, seed: 0x5102, scale: 0.3)
        let injVals = Self.randF32(rows * hc, seed: 0x5103, scale: 0.5)
        arena.write(baseT, from: baseVals)
        arena.write(srcT, from: srcVals)
        arena.write(injT, from: injVals)

        guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
        sink.encodeCaptureHCTargetHidden(
            enc, base: baseT, srcRowOffset: 0, dstRowOffset: 0, rows: rows, slot: 0, hc: hc, deferredInject: nil
        )
        sink.encodeCaptureHCTargetHidden(
            enc, base: baseT, srcRowOffset: 0, dstRowOffset: 0, rows: rows, slot: 1, hc: hc,
            deferredInject: (src: srcT, inj: injT, isMHC: false)
        )
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        let capBuf = sink.buffer.region.buffer
        let capPtr = capBuf.contents().advanced(by: sink.buffer.region.base + sink.buffer.offset)
            .assumingMemoryBound(to: Float16.self)
        withExtendedLifetime(capBuf) {
            for r in 0..<rows {
                for d in 0..<hidden {
                    var sum0: Float = 0, sum1: Float = 0
                    let sv = srcVals[r * hidden + d]
                    for c in 0..<hc {
                        let bv = baseVals[(r * hc + c) * hidden + d]
                        sum0 += bv
                        sum1 += bv + sv * injVals[r * hc + c]
                    }
                    let want0 = Float(Float16(sum0 / Float(hc)))
                    let want1 = Float(Float16(sum1 / Float(hc)))
                    let got0 = Float(capPtr[(r * 2 + 0) * hidden + d])
                    let got1 = Float(capPtr[(r * 2 + 1) * hidden + d])
                    XCTAssertEqual(got0, want0, accuracy: 2e-3, "256t HC capture slot0 r=\(r) d=\(d)")
                    XCTAssertEqual(got1, want1, accuracy: 2e-3, "256t HC capture slot1 r=\(r) d=\(d)")
                }
            }
        }

        XCTAssertEqual(QWLayerStackSchedule.decodeCuts(slotCount: 40, hasPLE: false), [0, 40])
        XCTAssertEqual(QWLayerStackSchedule.decodeCuts(slotCount: 40, hasPLE: true), [0, 1, 8, 40])
    }

    func testFusedTop1HeadArgmaxMatchesTop16AcrossD1To7AndSlicedVocab() throws {
        let desc = try Self.makeDescriptor(hidden: 128)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")

        let fullVocab = 192, hidden = 128, maxD = 7
        let arena = try QWArena(hal: hal, weights: 4 << 20, activations: 8 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let x32 = try act.allocate(QWTensorShape([maxD * hidden], .f32))
        let logits = try act.allocate(QWTensorShape([maxD * fullVocab], .f32))
        let dummyLogits = try act.allocate(QWTensorShape([maxD * fullVocab], .f32))
        let slotsMax = QWGemm.blockArgmaxSlots(fullVocab)
        let keysHi = try act.allocate(QWTensorShape([maxD * slotsMax], .i32))
        let keysLo = try act.allocate(QWTensorShape([maxD * slotsMax], .i32))
        let gotTok = try act.allocate(QWTensorShape([maxD], .i32))
        let pVal = try act.allocate(QWTensorShape([maxD * 256 * 16], .f32))
        let pId = try act.allocate(QWTensorShape([maxD * 256 * 16], .i32))
        let uOut = try act.allocate(QWTensorShape([maxD * 16], .f32))
        let cOut = try act.allocate(QWTensorShape([maxD * 16], .i32))
        arena.write(x32, from: Self.randF32(maxD * hidden, seed: 0x6200, scale: 0.35))

        let psoTop1 = try hal.pipeline("qwg_dflash_top16_stage1")
        let psoTop2 = try hal.pipeline("qwg_dflash_top16_stage2")
        for (ki, kind) in [QWWeightView.ContainerKind.incumbentHQ4G32, .rotatedHQ(bits: 4, group: 64), .rotatedHQ(bits: 8, group: 32)].enumerated() {
            let fullW = try Self.makeSynthBank(arena: arena, n: fullVocab, k: hidden, kind: kind, seed: UInt32(0xE100 + ki))
            for vocabRows in [fullVocab, 128] {
                let w: QWWeightView = vocabRows < fullVocab
                    ? try XCTUnwrap(fullW.subview(blocks: fullW.blocks.slice(byteOffset: 0, count: (vocabRows * fullW.rowBytes) / 2, dtype: .f16), n: vocabRows, k: hidden))
                    : fullW
                for d in 1...maxD {
                    let xSlice = x32.slice(byteOffset: 0, count: d * hidden, dtype: .f32)
                    let lSlice = logits.slice(byteOffset: 0, count: d * vocabRows, dtype: .f32)
                    guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
                    try QWGemm.encodeHQ4F32V4Argmax(
                        enc, hal: hal, weight: w, x: xSlice, y: dummyLogits,
                        keysHi: keysHi, keysLo: keysLo, rows: d, writeLogits: false
                    )
                    enc.memoryBarrier(scope: .buffers)
                    try QWGemm.encodeArgmaxFin(
                        enc, hal: hal, keysHi: keysHi, keysLo: keysLo,
                        token: gotTok, slots: QWGemm.blockArgmaxSlots(vocabRows), rows: d
                    )
                    try QWGemm.encodeHQ4F32V4(enc, hal: hal, weight: w, x: xSlice, y: lSlice, rows: d)
                    enc.memoryBarrier(scope: .buffers)
                    var vU = UInt32(vocabRows), kU = UInt32(1)
                    enc.setComputePipelineState(psoTop1)
                    lSlice.bind(enc, index: 0); pVal.bind(enc, index: 1); pId.bind(enc, index: 2)
                    enc.setBytes(&vU, length: 4, index: 3); enc.setBytes(&kU, length: 4, index: 4)
                    enc.dispatchThreadgroups(MTLSize(width: 256, height: d, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    enc.memoryBarrier(scope: .buffers)
                    enc.setComputePipelineState(psoTop2)
                    pVal.bind(enc, index: 0); pId.bind(enc, index: 1); uOut.bind(enc, index: 2); cOut.bind(enc, index: 3)
                    enc.setBytes(&kU, length: 4, index: 4); enc.setBytes(&vU, length: 4, index: 5)
                    enc.dispatchThreadgroups(MTLSize(width: d, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    hal.end(cb, enc); cb.waitUntilCompleted()
                    XCTAssertNil(cb.error)
                    let got = arena.read(gotTok, as: Int32.self, count: d)
                    let cands = arena.read(cOut, as: Int32.self, count: d * 16)
                    let want = (0..<d).map { cands[$0 * 16] }
                    XCTAssertEqual(got, want, "Fused top-1 argmax mismatch kind=\(kind) vocab=\(vocabRows) D=\(d)")
                }
            }
        }
    }

    func testCanonicalNumLayersTapCapturesFNGPUHeadMixedAcrossSingleAndMultiRow() throws {
        let desc = try Self.makeDescriptor(hidden: 128)
        let geom = QWModelGeometry(descriptor: desc)
        let hal = try QWHal(geometry: geom)
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")

        let numLayers = geom.numLayers
        let (sink1, _) = try QWTapCaptureSink.makeUnrotated(
            hal: hal, geometry: geom, targetLayerIds: [1, numLayers - 1, numLayers],
            virtualLayerCapture: false, maxRows: 12
        )
        let (sinkChunk, _) = try QWTapCaptureSink.makeUnrotated(
            hal: hal, geometry: geom, targetLayerIds: [1, numLayers - 1, numLayers],
            virtualLayerCapture: false, maxRows: 12
        )
        XCTAssertEqual(sink1.slot(forVirtualLayer: numLayers - 1, physicalLayer: numLayers - 1), 1)
        XCTAssertEqual(sink1.slot(forVirtualLayer: numLayers, physicalLayer: numLayers), 2)
        XCTAssertThrowsError(try QWTapCaptureSink.makeUnrotated(
            hal: hal, geometry: geom, targetLayerIds: [numLayers + 1],
            virtualLayerCapture: false, maxRows: 4
        ))

        let hidden = 128, hc = 4, width = hc * hidden, lowrank = 64, vocab = 256, totalRows = 12
        let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 16 << 20, kv: 0, gdnStates: 0)
        let kind = QWWeightView.ContainerKind.rotatedHQ(bits: 4, group: 64)
        let headW = try Self.makeSynthBank(arena: arena, n: vocab, k: hidden, kind: kind, seed: 0xF100)
        let mixerDown = try Self.makeSynthBank(arena: arena, n: lowrank, k: width, kind: kind, seed: 0xF101)
        let mixerUp = try Self.makeSynthBank(arena: arena, n: width, k: lowrank, kind: kind, seed: 0xF102)
        let normW = try arena.activationsRegion().allocate(QWTensorShape([width], .f32))
        arena.write(normW, from: Self.randF32(width, seed: 0xF103, scale: 0.2))

        let head = try FNGPUHead(
            arena: arena, hal: hal, head: headW, mixerDown: mixerDown, mixerUp: mixerUp,
            normWeight: normW, eps: 1e-6, hidden: hidden, hc: hc, lowrank: lowrank, maxRows: 8
        )
        let act = arena.activationsRegion()
        let stream = try act.allocate(QWTensorShape([totalRows * width], .f32))
        let base = try act.allocate(QWTensorShape([totalRows * width], .f32))
        let src = try act.allocate(QWTensorShape([totalRows * hidden], .f32))
        let inj = try act.allocate(QWTensorShape([totalRows * hc], .f32))
        arena.write(base, from: Self.randF32(totalRows * width, seed: 0xF104, scale: 0.3))
        arena.write(src, from: Self.randF32(totalRows * hidden, seed: 0xF105, scale: 0.25))
        arena.write(inj, from: Self.randF32(totalRows * hc, seed: 0xF106, scale: 0.4))

        // Reference: 1-row live FNGPUHead.encode + hc:1 capture of head.mixedHidden (row by row).
        guard let (cb1, enc1) = hal.begin() else { throw XCTSkip("no command buffer") }
        for r in 0..<totalRows {
            let sSlice = stream.slice(byteOffset: r * width * 4, count: width, dtype: .f32)
            let bSlice = base.slice(byteOffset: r * width * 4, count: width, dtype: .f32)
            let mSlice = src.slice(byteOffset: r * hidden * 4, count: hidden, dtype: .f32)
            let iSlice = inj.slice(byteOffset: r * hc * 4, count: hc, dtype: .f32)
            try head.encode(enc1, hal: hal, stream: sSlice, inInject: (bSlice, mSlice, iSlice), rows: 1, writeLogits: false)
            sink1.encodeCaptureHCTargetHidden(
                enc1, base: head.mixedHidden, srcRowOffset: 0, dstRowOffset: r,
                rows: 1, slot: 2, hc: 1, deferredInject: nil
            )
            enc1.memoryBarrier(scope: .buffers)
        }
        hal.end(cb1, enc1); cb1.waitUntilCompleted()
        XCTAssertNil(cb1.error)

        // Candidate: multi-chunk (> maxRows=8) prefill/export encodeCaptureMixedTaps over all 12 rows.
        guard let (cb2, enc2) = hal.begin() else { throw XCTSkip("no command buffer") }
        try head.encodeCaptureMixedTaps(
            enc2, hal: hal, tapSink: sinkChunk, slot: 2,
            stream: stream, deferredInject: (base, src, inj),
            srcRowOffset: 0, dstRowOffset: 0, rows: totalRows
        )
        hal.end(cb2, enc2); cb2.waitUntilCompleted()
        XCTAssertNil(cb2.error)

        let b1 = sink1.buffer.region.buffer, b2 = sinkChunk.buffer.region.buffer
        let p1 = b1.contents().advanced(by: sink1.buffer.region.base + sink1.buffer.offset).assumingMemoryBound(to: Float16.self)
        let p2 = b2.contents().advanced(by: sinkChunk.buffer.region.base + sinkChunk.buffer.offset).assumingMemoryBound(to: Float16.self)
        withExtendedLifetime((b1, b2)) {
            var maxDiff: Float = 0
            for r in 0..<totalRows {
                for d in 0..<hidden {
                    let idx = (r * 3 + 2) * hidden + d
                    maxDiff = max(maxDiff, abs(Float(p1[idx]) - Float(p2[idx])))
                }
            }
            XCTAssertLessThan(maxDiff, 2e-3, "tap==numLayers chunked head.mixed export vs live 1-row diff: \(maxDiff)")
        }
    }

    func testGDNDeferredReplayBitExactAcrossRollbacksBankFlipAndDrain() throws {
        let desc = try Self.makeDescriptor(hidden: 128)
        let geom = QWModelGeometry(descriptor: desc)
        let hal = try QWHal(geometry: geom)
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")
        try XCTSkipUnless(try QWGDNF32.supportsDeferredReplay(hal: hal), "Requires 1024-thread GDN kernel")

        let kh = geom.gdnQKHeads, vh = geom.gdnVHeads, dk = geom.gdnHeadDim
        let conv = geom.gdnQKVChannels, valDim = vh * dk, stateCount = vh * dk * dk
        let totalToks = 18
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 64 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let yAll = try act.allocate(QWTensorShape([totalToks * conv], .f32))
        let bAll = try act.allocate(QWTensorShape([totalToks * vh], .f32))
        let gAll = try act.allocate(QWTensorShape([totalToks * vh], .f32))
        let zAll = try act.allocate(QWTensorShape([totalToks * valDim], .f32))
        let nw = try act.allocate(QWTensorShape([dk], .f32))
        let stRef = try act.allocate(QWTensorShape([stateCount], .f32))
        let outRef = try act.allocate(QWTensorShape([totalToks * valDim], .f32))
        let states = try (0..<3).map { _ in try act.allocate(QWTensorShape([stateCount], .f32)) }
        let rStride = (kh + vh) * dk + vh
        let replayLog = try act.allocate(QWTensorShape([2 * QWGDNF32.deferredReplayBankRows * rStride], .f32))
        let outTmp = try act.allocate(QWTensorShape([8 * valDim], .f32))

        arena.write(yAll, from: Self.randF32(totalToks * conv, seed: 0x7101, scale: 0.25))
        arena.write(bAll, from: Self.randF32(totalToks * vh, seed: 0x7102, scale: 0.4).map { abs($0) + 0.05 })
        arena.write(gAll, from: Self.randF32(totalToks * vh, seed: 0x7103, scale: 0.3).map { -abs($0) - 0.02 })
        arena.write(zAll, from: Self.randF32(totalToks * valDim, seed: 0x7104, scale: 0.5))
        arena.write(nw, from: Self.randF32(dk, seed: 0x7105, scale: 0.5).map { $0 + 1.0 })
        let initState = Self.randF32(stateCount, seed: 0x7106, scale: 0.1)
        arena.write(stRef, from: initState)
        arena.write(states[0], from: initState)

        guard let (cbR, encR) = hal.begin() else { throw XCTSkip("no command buffer") }
        for t in 0..<totalToks {
            try QWGDNF32.encodeRecurrentF32(
                encR, hal: hal,
                y: yAll.slice(byteOffset: t * conv * 4, count: conv, dtype: .f32),
                betas: bAll.slice(byteOffset: t * vh * 4, count: vh, dtype: .f32),
                glog: gAll.slice(byteOffset: t * vh * 4, count: vh, dtype: .f32),
                state: stRef,
                z: zAll.slice(byteOffset: t * valDim * 4, count: valDim, dtype: .f32),
                normWeight: nw,
                out: outRef.slice(byteOffset: t * valDim * 4, count: valDim, dtype: .f32))
            encR.memoryBarrier(scope: .buffers)
        }
        hal.end(cbR, encR); cbR.waitUntilCompleted()
        XCTAssertNil(cbR.error)
        let wantOut = arena.read(outRef, as: UInt32.self, count: totalToks * valDim)
        let wantState = arena.read(stRef, as: UInt32.self, count: stateCount)

        // Rounds: (verifyRows, keepRows) totaling 4 + 5 + 3 + 5 + 1 = 18 tokens, crossing bank flip (9+5>12) and R=1 drain.
        let plan: [(Int, Int)] = [(8, 4), (8, 5), (6, 3), (5, 5), (1, 1)]
        var cursor = 0, baseSlot = 0, stateParity = 0, pendingReplay = 0, bank = 0
        var gotOut: [UInt32] = []
        for (r, keep) in plan {
            let ySlice = yAll.slice(byteOffset: cursor * conv * 4, count: r * conv, dtype: .f32)
            let bSlice = bAll.slice(byteOffset: cursor * vh * 4, count: r * vh, dtype: .f32)
            let gSlice = gAll.slice(byteOffset: cursor * vh * 4, count: r * vh, dtype: .f32)
            let zSlice = zAll.slice(byteOffset: cursor * valDim * 4, count: r * valDim, dtype: .f32)
            let inSlot = pendingReplay > 0 ? baseSlot : stateParity
            let needsMid = r > 1 && (pendingReplay + (r - 1)) > QWGDNF32.deferredReplayBankRows
            let midSlot = inSlot == 0 ? 1 : 0
            let endSlot = needsMid ? 2 : midSlot
            guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
            try QWGDNF32.encodeRecurrentRowsF32(
                enc, hal: hal, y: ySlice, betas: bSlice, glog: gSlice,
                state: states[inSlot], z: zSlice, zStride: valDim,
                normWeight: nw, out: outTmp, rows: r,
                deferred: .init(stateEnd: states[endSlot], replayLog: replayLog,
                                stateMid: needsMid ? states[midSlot] : nil,
                                replayCount: pendingReplay, readBank: bank))
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            gotOut.append(contentsOf: arena.read(outTmp, as: UInt32.self, count: keep * valDim))
            if keep < r {
                baseSlot = needsMid ? midSlot : inSlot
                stateParity = baseSlot
                bank = needsMid ? (1 - bank) : bank
                pendingReplay = (needsMid ? 0 : pendingReplay) + keep
            } else {
                stateParity = endSlot; baseSlot = endSlot
                if needsMid { bank = 1 - bank }
                pendingReplay = 0
            }
            cursor += keep
        }
        XCTAssertEqual(cursor, totalToks)
        XCTAssertEqual(gotOut, wantOut, "Deferred GDN replay outputs must be 0-ULP bit-exact with T=1")
        let gotState = arena.read(states[stateParity], as: UInt32.self, count: stateCount)
        XCTAssertEqual(gotState, wantState, "Deferred GDN final state must be 0-ULP bit-exact with T=1")
    }
}
