// Qwen4Day0GapsOracleTests.swift — GPU parity oracles for HyperStream dense SwiGLU MLP and non-QSA attention past 2048.
import Foundation
import Metal
import XCTest
import QWCore
import QWHAL
import QWAlloc
import QWAttn
import QWGEMM
import QWRope
import QWQuant
@testable import QWEngine

final class Qwen4Day0GapsOracleTests: XCTestCase {
    private static func makeDenseDescriptor(
        hidden: Int = 256,
        denseIntermediate: Int = 768,
        hcCount: Int = 2,
        enableQSA: Bool = false
    ) throws -> QWModelDescriptor {
        let obj: [String: Any] = [
            "model_type": "qwen4",
            "text_config": [
                "model_type": "qwen4_text",
                "hidden_size": hidden,
                "intermediate_size": denseIntermediate,
                "vocab_size": 1024,
                "num_hidden_layers": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 32768,
                "eos_token_id": 248044,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 4,
                "linear_num_value_heads": 8,
                "linear_value_head_dim": 128,
                "output_gate_type": "sigmoid",
                "enable_qwen4_qsa": enableQSA,
                "enable_qwen4_ple": false,
                "hc_count": hcCount,
                "hc_lowrank": 64,
                "rope_parameters": ["rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25],
            ],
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

    private static func fwht32(_ v: inout [Float]) {
        let invSqrt32: Float = 1.0 / sqrt(32.0)
        for base in stride(from: 0, to: v.count, by: 32) {
            var step = 1
            while step < 32 {
                for i in stride(from: 0, to: 32, by: step * 2) {
                    for j in 0..<step {
                        let a = v[base + i + j], b = v[base + i + j + step]
                        v[base + i + j] = a + b
                        v[base + i + j + step] = a - b
                    }
                }
                step <<= 1
            }
            for j in 0..<32 { v[base + j] *= invSqrt32 }
        }
    }

    private static func relErr(_ got: [Float], _ want: [Float]) -> Double {
        var errSq = 0.0, refSq = 0.0
        for i in 0..<want.count {
            let d = Double(got[i]) - Double(want[i])
            errSq += d * d
            refSq += Double(want[i]) * Double(want[i])
        }
        return (errSq / max(refSq, 1e-30)).squareRoot()
    }

    private static func makeHQ4G32Bank(
        arena: QWArena, n: Int, k: Int, seed: UInt32
    ) throws -> (view: QWWeightView, denseF32: [Float]) {
        let groups = k / 32
        var s = seed
        var raw = Data(capacity: n * groups * 20)
        var dense = [Float](repeating: 0, count: n * k)
        for r in 0..<n {
            for g in 0..<groups {
                let sc = Float16(0.012 * (1.0 + 0.1 * Float((r + g) % 5)))
                let mn = Float16(-1031.0 * Float(sc))
                var blk = [UInt8](repeating: 0, count: 20)
                let scB = sc.bitPattern, mnB = mn.bitPattern
                blk[0] = UInt8(scB & 0xFF); blk[1] = UInt8(scB >> 8)
                blk[2] = UInt8(mnB & 0xFF); blk[3] = UInt8(mnB >> 8)
                for wIdx in 0..<4 {
                    s = s &* 1664525 &+ 1013904223
                    let word = s
                    blk[4 + wIdx * 4 + 0] = UInt8(word & 0xFF)
                    blk[4 + wIdx * 4 + 1] = UInt8((word >> 8) & 0xFF)
                    blk[4 + wIdx * 4 + 2] = UInt8((word >> 16) & 0xFF)
                    blk[4 + wIdx * 4 + 3] = UInt8((word >> 24) & 0xFF)
                    let lo16 = UInt16(word & 0xFFFF)
                    let hi16 = UInt16(word >> 16)
                    for pair in 0..<4 {
                        let sh = pair * 4
                        let f0 = Float16(bitPattern: ((lo16 >> sh) & 0xF) | 0x6400)
                        let f1 = Float16(bitPattern: ((hi16 >> sh) & 0xF) | 0x6400)
                        let base = r * k + g * 32 + wIdx * 8 + pair * 2
                        dense[base + 0] = Float(mn.addingProduct(f0, sc))
                        dense[base + 1] = Float(mn.addingProduct(f1, sc))
                    }
                }
                raw.append(contentsOf: blk)
            }
        }
        let buf = try arena.weightsRegion().allocate(QWTensorShape([raw.count / 2], .f16))
        let dst = arena.cpuPointer(of: buf)
        withExtendedLifetime(buf.region.buffer) {
            raw.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
                dst.copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
            }
        }
        let view = try XCTUnwrap(QWWeightView(blocks: buf, n: n, k: k, containerKind: .incumbentHQ4G32))
        return (view, dense)
    }

    private static func makeBF16Bank(
        arena: QWArena, n: Int, k: Int, seed: UInt64
    ) throws -> (view: QWWeightView, denseF32: [Float]) {
        let vals = randF32(n * k, seed: seed, scale: 0.12)
        let u16 = vals.map { UInt16($0.bitPattern >> 16) }
        let quantized = u16.map { Float(bitPattern: UInt32($0) << 16) }
        let buf = try arena.weightsRegion().allocate(QWTensorShape([n * k], .bf16))
        arena.write(buf, from: u16)
        let view = try XCTUnwrap(QWWeightView(blocks: buf, n: n, k: k, containerKind: .bf16))
        return (view, quantized)
    }

    private static func bfloatRNE(_ f: Float) -> Float {
        let bits = f.bitPattern
        let rounded = bits &+ (0x7FFF &+ ((bits >> 16) & 1))
        return Float(bitPattern: rounded & 0xFFFF_0000)
    }

    private static func cpuDenseSwiGLU(
        x: [Float], gateUp: [Float], down: [Float],
        rows T: Int, hidden H: Int, intermediate I: Int, rotateAct: Bool, roundActBF16: Bool = false
    ) -> [Float] {
        var out = [Float](repeating: 0, count: T * H)
        for t in 0..<T {
            var act = [Float](repeating: 0, count: I)
            for j in 0..<I {
                var gAcc: Float = 0, uAcc: Float = 0
                let gRow = j * H
                let uRow = (I + j) * H
                for c in 0..<H {
                    let xv = x[t * H + c]
                    gAcc += gateUp[gRow + c] * xv
                    uAcc += gateUp[uRow + c] * xv
                }
                let sw = (gAcc / (1.0 + exp(-gAcc))) * uAcc
                act[j] = roundActBF16 ? bfloatRNE(sw) : sw
            }
            if rotateAct { fwht32(&act) }
            for o in 0..<H {
                var acc: Float = 0
                let dRow = o * I
                for j in 0..<I { acc += down[dRow + j] * act[j] }
                out[t * H + o] = acc
            }
        }
        return out
    }

    func testHyperStreamDenseMLPRotatedHQ4Parity() throws {
        let H = 256, I = 768, hc = 2
        let desc = try Self.makeDenseDescriptor(hidden: H, denseIntermediate: I, hcCount: hc, enableQSA: false)
        let geom = QWModelGeometry(descriptor: desc)
        let hal = try QWHal(geometry: geom, weightBasis: .rotated)
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")

        let maxT = 64
        let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 32 << 20, kv: 0, gdnStates: 0)
        let (guView, guDense) = try Self.makeHQ4G32Bank(arena: arena, n: 2 * I, k: H, seed: 0x4101)
        let (dnView, dnDense) = try Self.makeHQ4G32Bank(arena: arena, n: H, k: I, seed: 0x4202)
        let mlp = FNGPUDenseMLP(gateUp: guView, down: dnView, intermediate: I)
        let ffn = FNGPUFFN.dense(mlp)
        let scratch = try FNGPUScratch(arena: arena, T: maxT, hidden: H, hc: hc, lowrank: 64, ffn: ffn,
                                       ple: nil, gdn: nil, attn: nil)
        XCTAssertGreaterThanOrEqual(scratch.maxProjWidth, I, "dense scratch maxProjWidth must cover I > hc*H")
        let ctx = try FNGPUContext(hal: hal, doors: [], geometry: geom)
        let mixedBuf = try arena.activationsRegion().allocate(QWTensorShape([maxT * H], .f32))
        let outBuf = try arena.activationsRegion().allocate(QWTensorShape([maxT * H], .f32))
        let xVals = Self.randF32(maxT * H, seed: 0x4303, scale: 0.3)

        for rows in [1, 4, 64] {
            scratch.T = rows
            arena.write(scratch.rot32, from: Array(xVals.prefix(rows * H)))
            arena.write(mixedBuf, from: Array(xVals.prefix(rows * H)))
            guard let (cb, encRaw) = hal.begin() else { throw XCTSkip("no command buffer") }
            var enc = encRaw
            try FNGPULayerPasses.ffn(&enc, ctx: ctx, ffn: ffn, s: scratch, mixed: mixedBuf, out: outBuf, rows: rows)
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)

            let got = arena.read(outBuf, as: Float.self, count: rows * H)
            let want = Self.cpuDenseSwiGLU(
                x: Array(xVals.prefix(rows * H)), gateUp: guDense, down: dnDense,
                rows: rows, hidden: H, intermediate: I, rotateAct: true)
            let err = Self.relErr(got, want)
            XCTAssertLessThan(err, rows >= 64 ? 6e-3 : 2e-3, "rotated dense MLP mismatch at T=\(rows): \(err)")
        }
    }

    func testHyperStreamDenseMLPBF16Parity() throws {
        let H = 256, I = 768, hc = 2
        let desc = try Self.makeDenseDescriptor(hidden: H, denseIntermediate: I, hcCount: hc, enableQSA: false)
        let geom = QWModelGeometry(descriptor: desc)
        let hal = try QWHal(geometry: geom, weightBasis: .standard)
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")

        let maxT = 64
        let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 32 << 20, kv: 0, gdnStates: 0)
        let (guView, guDense) = try Self.makeBF16Bank(arena: arena, n: 2 * I, k: H, seed: 0x5101)
        let (dnView, dnDense) = try Self.makeBF16Bank(arena: arena, n: H, k: I, seed: 0x5202)
        let ffn = FNGPUFFN.dense(FNGPUDenseMLP(gateUp: guView, down: dnView, intermediate: I))
        let scratch = try FNGPUScratch(arena: arena, T: maxT, hidden: H, hc: hc, lowrank: 64, ffn: ffn,
                                       ple: nil, gdn: nil, attn: nil)
        let ctx = try FNGPUContext(hal: hal, doors: [], geometry: geom)
        let mixedBuf = try arena.activationsRegion().allocate(QWTensorShape([maxT * H], .f32))
        let outBuf = try arena.activationsRegion().allocate(QWTensorShape([maxT * H], .f32))
        let xVals = Self.randF32(maxT * H, seed: 0x5303, scale: 0.3)

        for rows in [1, 4, 64] {
            scratch.T = rows
            arena.write(mixedBuf, from: Array(xVals.prefix(rows * H)))
            guard let (cb, encRaw) = hal.begin() else { throw XCTSkip("no command buffer") }
            var enc = encRaw
            try FNGPULayerPasses.ffn(&enc, ctx: ctx, ffn: ffn, s: scratch, mixed: mixedBuf, out: outBuf, rows: rows)
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)

            let got = arena.read(outBuf, as: Float.self, count: rows * H)
            let useBF16Input = rows >= 48 && hal.caps.isMetal4TensorCapable
            let cpuX = useBF16Input
                ? xVals.prefix(rows * H).map(Self.bfloatRNE)
                : Array(xVals.prefix(rows * H))
            let want = Self.cpuDenseSwiGLU(
                x: cpuX, gateUp: guDense, down: dnDense,
                rows: rows, hidden: H, intermediate: I, rotateAct: false, roundActBF16: useBF16Input)
            let err = Self.relErr(got, want)
            let tol: Double = (rows >= 48 && !hal.caps.isMetal4TensorCapable) ? 2e-3 : 5e-4
            XCTAssertLessThan(err, tol, "BF16 dense MLP mismatch at T=\(rows): \(err)")
        }
    }

    private static func cpuDenseCausalGatedAttention(
        q: [Float], k: [Float], v: [Float], gate: [Float],
        rows T: Int, heads nh: Int, kvHeads nkv: Int, headDim D: Int, pos0: Int, rotated: Bool
    ) -> [Float] {
        let gqa = nh / nkv
        let scale = 1.0 / sqrt(Double(D))
        var out = [Float](repeating: 0, count: T * nh * D)
        for t in 0..<T {
            let pq = pos0 + t
            for h in 0..<nh {
                let kvh = h / gqa
                let qOff = (t * nh + h) * D
                var scores = [Double](repeating: 0, count: pq + 1)
                var maxS = -Double.infinity
                for pos in 0...pq {
                    let kOff = (pos * nkv + kvh) * D
                    var dot = 0.0
                    for d in 0..<D { dot += Double(q[qOff + d]) * Double(k[kOff + d]) }
                    let s = dot * scale
                    scores[pos] = s
                    if s > maxS { maxS = s }
                }
                var sumExp = 0.0
                for pos in 0...pq {
                    let e = exp(scores[pos] - maxS)
                    scores[pos] = e
                    sumExp += e
                }
                var row = [Float](repeating: 0, count: D)
                for d in 0..<D {
                    var acc = 0.0
                    for pos in 0...pq {
                        let vOff = (pos * nkv + kvh) * D + d
                        acc += (scores[pos] / sumExp) * Double(v[vOff])
                    }
                    let gv = Double(gate[qOff + d])
                    row[d] = Float(acc * (1.0 / (1.0 + exp(-gv))))
                }
                if rotated { fwht32(&row) }
                for d in 0..<D { out[qOff + d] = row[d] }
            }
        }
        return out
    }

    private struct NonQSAFixture {
        let arena: QWArena
        let q: QWTensorValue, gate: QWTensorValue, list: QWTensorValue
        let kF16: QWTensorValue, vF16: QWTensorValue
        let partO: QWTensorValue, partML: QWTensorValue
        let out: QWTensorValue
        let qVals: [Float], kVals: [Float], vVals: [Float], gateVals: [Float]
    }

    private static func makeNonQSAFixture(
        hal: QWHal, rows T: Int, heads nh: Int, kvHeads nkv: Int, pos0: Int, maxSplits: Int = 32
    ) throws -> NonQSAFixture {
        let D = 256, cacheLen = pos0 + T
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 96 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        var qVals = randF32(T * nh * D, seed: 0x7101, scale: 0.15)
        var kVals = randF32(cacheLen * nkv * D, seed: 0x7202, scale: 0.15)
        var vVals = randF32(cacheLen * nkv * D, seed: 0x7303, scale: 0.25)
        let gateVals = randF32(T * nh * D, seed: 0x7404, scale: 0.5)

        // Place strong query/key alignment at token 0..1 (outside any 2048 tail window) and near tail.
        for t in 0..<T {
            for h in 0..<nh {
                let qOff = (t * nh + h) * D
                qVals[qOff + 0] = 3.0; qVals[qOff + 1] = -2.5; qVals[qOff + 2] = 2.0
            }
        }
        for kvh in 0..<nkv {
            for pos in [0, 1, pos0 - 3] {
                let kOff = (pos * nkv + kvh) * D
                kVals[kOff + 0] = 3.2; kVals[kOff + 1] = -2.6; kVals[kOff + 2] = 2.1
                let vOff = (pos * nkv + kvh) * D
                let marker: Float = pos < 2 ? 4.5 : -3.5
                for d in 0..<8 { vVals[vOff + d] = marker * (d % 2 == 0 ? 1.0 : -1.0) }
            }
        }
        let kF16Raw = kVals.map { Float16($0).bitPattern }
        let vF16Raw = vVals.map { Float16($0).bitPattern }
        let kDeq = kF16Raw.map { Float(Float16(bitPattern: $0)) }
        let vDeq = vF16Raw.map { Float(Float16(bitPattern: $0)) }

        let q = try act.allocate(QWTensorShape([T * nh * D], .f32))
        let gate = try act.allocate(QWTensorShape([T * nh * D], .f32))
        // Poison list with invalid block index: any QSA list read crashes or corrupts output.
        let list = try act.allocate(QWTensorShape([1], .i32))
        let kF16 = try act.allocate(QWTensorShape([cacheLen * nkv * D], .f16))
        let vF16 = try act.allocate(QWTensorShape([cacheLen * nkv * D], .f16))
        let partO = try act.allocate(QWTensorShape([T, nh, maxSplits, D], .f32))
        let partML = try act.allocate(QWTensorShape([T, nh, maxSplits, 2], .f32))
        let out = try act.allocate(QWTensorShape([T * nh * D], .f32))
        arena.write(q, from: qVals); arena.write(gate, from: gateVals)
        arena.write(list, from: [Int32(0x3FFF_FFFF)])
        arena.write(kF16, from: kF16Raw); arena.write(vF16, from: vF16Raw)
        return NonQSAFixture(
            arena: arena, q: q, gate: gate, list: list, kF16: kF16, vF16: vF16,
            partO: partO, partML: partML, out: out,
            qVals: qVals, kVals: kDeq, vVals: vDeq, gateVals: gateVals)
    }

    func testNonQSACacheStateAndAttentionPast2048Parity() throws {
        let desc = try Self.makeDenseDescriptor(hidden: 256, denseIntermediate: 768, hcCount: 4, enableQSA: false)
        let geom = QWModelGeometry(descriptor: desc)
        XCTAssertFalse(geom.qsaAttentionEnabled)
        let hal = try QWHal(geometry: geom, weightBasis: .rotated)
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")

        let nh = 16, nkv = 2, D = 256, pos0 = 2100, maxSplits = 32
        let stateArena = try QWArena(hal: hal, weights: 1 << 20, activations: 32 << 20, kv: 32 << 20, gdnStates: 0)
        let stubW = try stateArena.weightsRegion().allocate(QWTensorShape([256], .f16))
        let stubView = try XCTUnwrap(QWWeightView(blocks: stubW, n: 16, k: 32, containerKind: .incumbentHQ4G32))
        let stubNorm = try stateArena.activationsRegion().allocate(QWTensorShape([D], .f32))
        let mixer = FNGPUAttnMixer(
            bank: stubView, oProj: stubView, qNorm: stubNorm, kNorm: stubNorm, iqNorm: nil, ikNorm: nil,
            heads: nh, kvHeads: nkv, headDim: D, indexHeads: 0, indexKVHeads: 0, indexHeadDim: 0,
            rotaryDim: 64, compress: 4, blockTopK: 0, bankRows: nh * 2 * D + 2 * nkv * D,
            rope: QWRopeCPU(rotaryDim: 64, theta: 1e7))
        XCTAssertFalse(mixer.hasQSA)
        let state = try QWQSACacheState(arena: stateArena, mixer: mixer, hidden: 256, capacity: 2304, kvMode: .f16)
        XCTAssertFalse(state.hasIndexCache)
        XCTAssertEqual(state.indexK.shape.elementCount, 1)
        XCTAssertEqual(state.pooled.shape.elementCount, 1)
        XCTAssertEqual(state.list.shape.elementCount, 1)
        let initIdxOff = state.indexK.offset
        state.selectPartition(slot: 1, totalSlots: 2, mixer: mixer)
        XCTAssertEqual(state.capacity, 1152)
        XCTAssertEqual(state.indexK.offset, initIdxOff)

        for rows in [1, 4, 16] {
            let fx = try Self.makeNonQSAFixture(hal: hal, rows: rows, heads: nh, kvHeads: nkv, pos0: pos0, maxSplits: maxSplits)
            let want = Self.cpuDenseCausalGatedAttention(
                q: fx.qVals, k: fx.kVals, v: fx.vVals, gate: fx.gateVals,
                rows: rows, heads: nh, kvHeads: nkv, headDim: D, pos0: pos0, rotated: true)
            let splitConfigs: [(QWTensorValue?, QWTensorValue?, String)] = rows <= 8
                ? [(fx.partO, fx.partML, "split"), (nil, nil, "unsplit")]
                : [(nil, nil, "prefill")]
            for (pO, pML, label) in splitConfigs {
                guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
                try QWQSAEncoders.encodeAttnSparseGatedF32(
                    enc, hal: hal, q: fx.q, k: fx.kF16, v: fx.vF16, gate: fx.gate, list: fx.list, out: fx.out,
                    rows: rows, heads: nh, kvHeads: nkv, pos0: pos0, kvMode: .f16,
                    splitPartO: pO, splitPartML: pML, maxSplits: maxSplits)
                hal.end(cb, enc)
                cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
                let got = fx.arena.read(fx.out, as: Float.self, count: rows * nh * D)
                let err = Self.relErr(got, want)
                XCTAssertLessThan(err, 2.5e-3, "non-QSA \(label) mismatch T=\(rows) pos0=\(pos0): \(err)")
            }
        }
    }

    func testNonQSADirectScalarAndMMAKernelParityPast2048() throws {
        let desc = try Self.makeDenseDescriptor(hidden: 256, denseIntermediate: 768, hcCount: 4, enableQSA: false)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc), weightBasis: .rotated)
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")

        let nh = 16, nkv = 2, D = 256, pos0 = 2100, rows = 4, splits = 8, maxSplits = 32
        let fx = try Self.makeNonQSAFixture(hal: hal, rows: rows, heads: nh, kvHeads: nkv, pos0: pos0, maxSplits: maxSplits)
        let want = Self.cpuDenseCausalGatedAttention(
            q: fx.qVals, k: fx.kVals, v: fx.vVals, gate: fx.gateVals,
            rows: rows, heads: nh, kvHeads: nkv, headDim: D, pos0: pos0, rotated: true)
        let combinePSO = try hal.pipeline(FNKVStorageMode.sparseGatedNAXCombineKernelName)

        // Direct test of scalar split-K kernel (qwattn_sparse.metal) past 2048.
        let scalarSplit = try hal.pipeline(FNKVStorageMode.f16.sparseGatedSplitKernelName)
        guard let (cb1, enc1) = hal.begin() else { throw XCTSkip("no command buffer") }
        enc1.setComputePipelineState(scalarSplit)
        enc1.bindTensors(fx.q, fx.kF16, fx.vF16, fx.list, fx.partO, fx.partML, startIndex: 0)
        enc1.setUInt32s(rows, nh, nkv, pos0, splits, startIndex: 6)
        fx.kF16.bind(enc1, index: 11); fx.vF16.bind(enc1, index: 12)
        enc1.dispatchCheckedThreadgroups(MTLSize(width: rows, height: nkv, depth: splits),
                                         threadsPerThreadgroup: MTLSize(width: scalarSplit.clampedSimdThreads((nh / nkv) * 32), height: 1, depth: 1),
                                         pipeline: scalarSplit)
        enc1.memoryBarrier(scope: .buffers)
        enc1.setComputePipelineState(combinePSO)
        enc1.bindTensors(fx.partO, fx.partML, fx.gate, fx.out, startIndex: 0)
        enc1.setUInt32s(rows, nh, splits, startIndex: 4)
        fx.out.bind(enc1, index: 7); enc1.setUInt32s(0, startIndex: 8)
        enc1.dispatchThreadgroups(MTLSize(width: rows * nh, height: 1, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        hal.end(cb1, enc1)
        cb1.waitUntilCompleted()
        XCTAssertNil(cb1.error)
        let gotScalar = fx.arena.read(fx.out, as: Float.self, count: rows * nh * D)
        XCTAssertLessThan(Self.relErr(gotScalar, want), 2e-3, "scalar split-K non-QSA mismatch past 2048")

        // Direct test of MMA unsplit + MMA split-K kernels (qwattn_sparse_mma.metal) past 2048.
        let mmaPSO = try hal.pipeline(FNKVStorageMode.f16.sparseGatedMMAKernelName)
        guard let (cb2, enc2) = hal.begin() else { throw XCTSkip("no command buffer") }
        enc2.setComputePipelineState(mmaPSO)
        enc2.bindTensors(fx.q, fx.kF16, fx.vF16, fx.gate, fx.list, fx.out, startIndex: 0)
        enc2.setUInt32s(rows, nh, nkv, pos0, startIndex: 6)
        fx.kF16.bind(enc2, index: 10); fx.vF16.bind(enc2, index: 11); fx.out.bind(enc2, index: 12)
        enc2.setUInt32s(0, startIndex: 13)
        enc2.dispatchCheckedThreadgroups(MTLSize(width: rows, height: nkv, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                                         pipeline: mmaPSO)
        hal.end(cb2, enc2)
        cb2.waitUntilCompleted()
        XCTAssertNil(cb2.error)
        let gotMMA = fx.arena.read(fx.out, as: Float.self, count: rows * nh * D)
        XCTAssertLessThan(Self.relErr(gotMMA, want), 2.5e-3, "MMA unsplit non-QSA mismatch past 2048")

        let mmaSplitPSO = try hal.pipeline(FNKVStorageMode.f16.sparseGatedMMASplitKernelName)
        guard let (cb3, enc3) = hal.begin() else { throw XCTSkip("no command buffer") }
        enc3.setComputePipelineState(mmaSplitPSO)
        enc3.bindTensors(fx.q, fx.kF16, fx.vF16, fx.list, fx.partO, fx.partML, startIndex: 0)
        enc3.setUInt32s(rows, nh, nkv, pos0, splits, startIndex: 6)
        fx.kF16.bind(enc3, index: 11); fx.vF16.bind(enc3, index: 12)
        enc3.dispatchCheckedThreadgroups(MTLSize(width: rows, height: nkv, depth: splits),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
                                         pipeline: mmaSplitPSO)
        enc3.memoryBarrier(scope: .buffers)
        enc3.setComputePipelineState(combinePSO)
        enc3.bindTensors(fx.partO, fx.partML, fx.gate, fx.out, startIndex: 0)
        enc3.setUInt32s(rows, nh, splits, startIndex: 4)
        fx.out.bind(enc3, index: 7); enc3.setUInt32s(0, startIndex: 8)
        enc3.dispatchThreadgroups(MTLSize(width: rows * nh, height: 1, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        hal.end(cb3, enc3)
        cb3.waitUntilCompleted()
        XCTAssertNil(cb3.error)
        let gotMMASplit = fx.arena.read(fx.out, as: Float.self, count: rows * nh * D)
        XCTAssertLessThan(Self.relErr(gotMMASplit, want), 2.5e-3, "MMA split-K non-QSA mismatch past 2048")
    }
}
