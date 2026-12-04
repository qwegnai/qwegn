// Qwen4Day0OracleTests.swift — Synthetic CPU reference oracles for Qwen4 GDN, QSA, and YaRN RoPE paths.
import Foundation
import XCTest
import QWCore
import QWHAL
import QWAlloc
import QWAttn
import QWGDN
import QWGEMM
import QWQuant
import QWRope
@testable import QWHyperPLE

final class Qwen4Day0OracleTests: XCTestCase {
    private static func makeQwen4Descriptor(
        hidden: Int = 2048, kh: Int = 16, vh: Int = 32, gdnDim: Int = 128,
        heads: Int = 16, kvHeads: Int = 2, headDim: Int = 256,
        idxHeads: Int = 4, idxDim: Int = 128, rotFactor: Double = 0.25,
        idxBudget: Int = 2048,
        outputGateType: String = "sigmoid"
    ) throws -> QWModelDescriptor {
        let obj: [String: Any] = [
            "model_type": "qwen4_moe",
            "hidden_size": hidden,
            "vocab_size": 248320,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "num_attention_heads": heads,
            "num_key_value_heads": kvHeads,
            "head_dim": headDim,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 1048576,
            "eos_token_id": 248044,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": gdnDim,
            "linear_num_key_heads": kh,
            "linear_num_value_heads": vh,
            "linear_value_head_dim": gdnDim,
            "output_gate_type": outputGateType,
            "indexer_n_heads": idxHeads,
            "indexer_kv_heads": 1,
            "indexer_head_dim": idxDim,
            "indexer_compress_ratio": 4,
            "indexer_budget": idxBudget,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "hc_count": 4,
            "hc_lowrank": 256,
            "rope_parameters": ["rope_theta": 10_000_000.0, "partial_rotary_factor": rotFactor],
        ]
        return try QWModelDescriptor.decode(configJSON: try JSONSerialization.data(withJSONObject: obj))
    }

    private static func lcg(_ n: Int, seed: UInt64, scale: Float = 0.4) -> [Float] {
        var s = seed
        return (0..<n).map { _ in
            s = s &* 6364136223846793005 &+ 1442695040888963407
            return Float(Int64(bitPattern: s >> 33) % 2001 - 1000) / 1000.0 * scale
        }
    }

    private static func sigmoid(_ x: Float) -> Float {
        1.0 / (1.0 + exp(-x))
    }

    private static func silu(_ x: Float) -> Float {
        x / (1.0 + exp(-x))
    }

    private static func softplus(_ x: Float) -> Float {
        x > 20.0 ? x : log1p(exp(x))
    }

    func testRopeWriteTablesBitExactWithTables() throws {
        let yarn = QWYaRNConfig(factor: 4.0, originalMaxPosition: 32768, betaFast: 32.0, betaSlow: 1.0)
        for cfg in [
            QWRopeCPU(rotaryDim: 64, theta: 10_000_000.0, yarn: yarn),
            QWRopeCPU(rotaryDim: 256, theta: 10_000_000.0, yarn: nil),
        ] {
            let count = 64, stride = cfg.rotaryDim
            let ref = cfg.tables(count: count, stride: stride)
            var cosDst = [Float](repeating: -1, count: count * stride)
            var sinDst = [Float](repeating: -1, count: count * stride)
            cosDst.withUnsafeMutableBufferPointer { cb in
                sinDst.withUnsafeMutableBufferPointer { sb in
                    cfg.writeTables(count: count, stride: stride, cosDst: cb.baseAddress!, sinDst: sb.baseAddress!)
                }
            }
            XCTAssertEqual(cosDst, ref.cos)
            XCTAssertEqual(sinDst, ref.sin)
        }
    }

    func testGDNF32SigmoidAndSiLUGatesAgainstCPU() throws {
        for gate in ["sigmoid", "silu"] {
            try verifyGDNF32Gate(outputGateType: gate)
        }
    }

    private func verifyGDNF32Gate(outputGateType: String) throws {
        let kh = 16, vh = 32, d = 128, vpk = vh / kh
        let convDim = (2 * kh + vh) * d, valDim = vh * d
        let desc = try Self.makeQwen4Descriptor(kh: kh, vh: vh, gdnDim: d, outputGateType: outputGateType)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "GDN f32 test requires Apple Silicon GPU")

        let T = 4
        let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 64 << 20, kv: 0, gdnStates: 16 << 20)
        let act = arena.activationsRegion()
        func alloc(_ vals: [Float]) throws -> QWTensorValue {
            let t = try act.allocate(QWTensorShape([vals.count], .f32))
            arena.write(t, from: vals); return t
        }
        func read(_ t: QWTensorValue, _ n: Int) -> [Float] { arena.read(t, as: Float.self, count: n) }

        let xIn = Self.lcg(T * convDim, seed: 101, scale: 0.35)
        let wIn = Self.lcg(convDim * 4, seed: 102, scale: 0.25)
        let stIn = Self.lcg(3 * convDim, seed: 103, scale: 0.2)
        let bIn = Self.lcg(T * vh, seed: 104, scale: 0.5)
        let aIn = Self.lcg(T * vh, seed: 105, scale: 0.5)
        let aLog = Self.lcg(vh, seed: 106, scale: 0.2)
        let dtBias = Self.lcg(vh, seed: 107, scale: 0.2)
        let stateInit = Self.lcg(vh * d * d, seed: 108, scale: 0.05)
        let zIn = Self.lcg(T * valDim, seed: 109, scale: 0.6)
        let normW = Self.lcg(d, seed: 110, scale: 0.8)

        let xT = try alloc(xIn), wT = try alloc(wIn), stT = try alloc(stIn)
        let stOut = try act.allocate(QWTensorShape([3 * convDim], .f32))
        let bT = try alloc(bIn), aT = try alloc(aIn), alT = try alloc(aLog), dtT = try alloc(dtBias)
        let yT = try act.allocate(QWTensorShape([T * convDim], .f32))
        let glT = try act.allocate(QWTensorShape([T * vh], .f32))
        let btT = try act.allocate(QWTensorShape([T * vh], .f32))
        let zT = try alloc(zIn), nwT = try alloc(normW)
        let stRecSeq = try alloc(stateInit), outSeq = try act.allocate(QWTensorShape([T * valDim], .f32))
        let stRecStep = try alloc(stateInit), outStep = try act.allocate(QWTensorShape([valDim], .f32))
        let stRecRows = try alloc(stateInit), outRows = try act.allocate(QWTensorShape([2 * valDim], .f32))

        guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
        try QWGDNF32.encodeConvPrepSeqF32(
            enc, hal: hal, x: xT, w: wT, stIn: stT, stOut: stOut,
            b: bT, a: aT, aLog: alT, dtBias: dtT, y: yT, glog: glT, beta: btT, rows: T, xStride: convDim
        )
        enc.memoryBarrier(scope: .buffers)
        try QWGDNF32.encodeRecurrentSeqF32(
            enc, hal: hal, y: yT, betas: btT, glog: glT, state: stRecSeq, z: zT,
            normWeight: nwT, out: outSeq, tokens: T, convDim: convDim, vHeads: vh, zStride: valDim
        )
        try QWGDNF32.encodeRecurrentF32(
            enc, hal: hal, y: yT, betas: btT, glog: glT, state: stRecStep, z: zT, normWeight: nwT, out: outStep
        )
        try QWGDNF32.encodeRecurrentRowsF32(
            enc, hal: hal, y: yT, betas: btT, glog: glT, state: stRecRows, z: zT,
            zStride: valDim, normWeight: nwT, out: outRows, rows: 2
        )
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        let yGot = read(yT, T * convDim), outGot = read(outSeq, T * valDim), stGot = read(stRecSeq, vh * d * d)
        let stepGot = read(outStep, valDim), rowsGot = read(outRows, 2 * valDim)

        // CPU reference over T tokens: 4-tap conv + Q/K L2 norm in convPrep -> delta rule -> RMSNorm * gate(z).
        var yRef = [Float](repeating: 0, count: T * convDim)
        let qScale = 1.0 / Float(d).squareRoot()
        for t in 0..<T {
            for c in 0..<convDim {
                var acc: Float = 0
                for k in 0..<4 {
                    let srcIdx = t - (3 - k)
                    let xv = srcIdx >= 0 ? xIn[srcIdx * convDim + c] : stIn[(3 + srcIdx) * convDim + c]
                    acc += xv * wIn[c * 4 + k]
                }
                yRef[t * convDim + c] = Self.silu(acc)
            }
            for khIdx in 0..<kh {
                let qOff = t * convDim + khIdx * d, kOff = t * convDim + kh * d + khIdx * d
                var q2: Float = 0, k2: Float = 0
                for i in 0..<d { q2 += yRef[qOff + i] * yRef[qOff + i]; k2 += yRef[kOff + i] * yRef[kOff + i] }
                let qInv = (1.0 / sqrt(q2 + 1e-6)) * qScale, kInv = 1.0 / sqrt(k2 + 1e-6)
                for i in 0..<d { yRef[qOff + i] *= qInv; yRef[kOff + i] *= kInv }
            }
        }
        var state = stateInit
        var outRef = [Float](repeating: 0, count: T * valDim)
        for t in 0..<T {
            let yRow = t * convDim
            for h in 0..<vh {
                let qh = h / vpk
                let qOff = yRow + qh * d, kOff = yRow + kh * d + qh * d, vOff = yRow + 2 * kh * d + h * d
                let decay = exp(-exp(aLog[h]) * Self.softplus(aIn[t * vh + h] + dtBias[h]))
                let beta = Self.sigmoid(bIn[t * vh + h])
                let sBase = h * d * d
                var kv = [Float](repeating: 0, count: d)
                for j in 0..<d {
                    var dot: Float = 0
                    for i in 0..<d {
                        state[sBase + i * d + j] *= decay
                        dot += state[sBase + i * d + j] * yRef[kOff + i]
                    }
                    kv[j] = (yRef[vOff + j] - dot) * beta
                }
                var o = [Float](repeating: 0, count: d)
                var oSq: Float = 0
                for i in 0..<d {
                    let ki = yRef[kOff + i]
                    for j in 0..<d { state[sBase + i * d + j] += ki * kv[j] }
                }
                for i in 0..<d {
                    var acc: Float = 0
                    for j in 0..<d { acc += state[sBase + j * d + i] * yRef[qOff + j] }
                    o[i] = acc; oSq += acc * acc
                }
                let r = 1.0 / sqrt(oSq / Float(d) + 1e-6)
                for b in stride(from: 0, to: d, by: 32) {
                    var w = [Float](repeating: 0, count: 32)
                    for i in 0..<32 {
                        let zv = zIn[t * valDim + h * d + b + i]
                        let g = outputGateType == "silu" ? zv * Self.sigmoid(zv) : Self.sigmoid(zv)
                        w[i] = o[b + i] * r * normW[b + i] * g
                    }
                    var step = 1
                    while step < 32 {
                        for i in 0..<32 where (i & step) == 0 {
                            let a = w[i], c = w[i + step]
                            w[i] = a + c; w[i + step] = a - c
                        }
                        step <<= 1
                    }
                    for i in 0..<32 { outRef[t * valDim + h * d + b + i] = w[i] * 0.17677669529663689 }
                }
            }
        }

        let maxYErr = zip(yGot, yRef).map { abs($0 - $1) }.max() ?? 0
        let maxOErr = zip(outGot, outRef).map { abs($0 - $1) }.max() ?? 0
        let maxSErr = zip(stGot, state).map { abs($0 - $1) }.max() ?? 0
        let stepDiff = zip(stepGot, Array(outGot[0..<valDim])).map { abs($0 - $1) }.max() ?? 0
        let rowsDiff = zip(rowsGot, Array(outGot[0..<(2 * valDim)])).map { abs($0 - $1) }.max() ?? 0
        XCTAssertLessThan(maxYErr, 1e-4, "GDN conv_prep (\(outputGateType)) err \(maxYErr)")
        XCTAssertLessThan(maxOErr, 1e-4, "GDN recurrent out (\(outputGateType)) err \(maxOErr)")
        XCTAssertLessThan(maxSErr, 1e-4, "GDN recurrent state (\(outputGateType)) err \(maxSErr)")
        XCTAssertLessThan(stepDiff, 1e-5, "single-step vs seq token 0 mismatch")
        XCTAssertLessThan(rowsDiff, 1e-5, "rows vs seq mismatch")
    }

    func testQSAPrepPoolSelectNonStandardGeometriesAgainstCPU() throws {
        try verifyQSAGeometry(idxHeads: 4, idxDim: 256, rotFactor: 1.0, rows: 16)
        try verifyQSAGeometry(idxHeads: 16, idxDim: 256, rotFactor: 1.0, rows: 16)
        try verifyQSAGeometry(idxHeads: 4, idxDim: 256, rotFactor: 1.0, rows: 16, blocks: 64, topK: 16)
        try verifyQSAGeometry(idxHeads: 16, idxDim: 256, rotFactor: 1.0, rows: 16, blocks: 64, topK: 16)
    }

    private func verifyQSAGeometry(
        idxHeads NI: Int, idxDim DI: Int, rotFactor: Double, rows T: Int,
        blocks: Int = 12, topK: Int = 512
    ) throws {
        let heads = 16, kvHeads = 2, D = 256, compress = 4
        let ROT = Int(Double(DI) * rotFactor)
        let desc = try Self.makeQwen4Descriptor(
            heads: heads, kvHeads: kvHeads, headDim: D,
            idxHeads: NI, idxDim: DI, rotFactor: rotFactor,
            idxBudget: topK * compress
        )
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "QSA Metal test requires Apple Silicon GPU")

        let iqOff = heads * 2 * D + 2 * kvHeads * D
        let ikOff = iqOff + NI * DI
        let bankRows = ikOff + DI
        let tokens = blocks * compress
        let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 64 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        func allocF32(_ vals: [Float]) throws -> QWTensorValue {
            let t = try act.allocate(QWTensorShape([vals.count], .f32))
            arena.write(t, from: vals); return t
        }

        let srcV = Self.lcg(tokens * bankRows, seed: UInt64(300 + NI), scale: 0.4)
        let normV = Self.lcg(D, seed: UInt64(400 + NI), scale: 0.8)
        let rope = QWRopeCPU(rotaryDim: ROT, theta: 10_000_000.0)
        let tables = rope.tables(count: tokens, stride: ROT)
        var bCos = [Float](repeating: 0, count: blocks * ROT), bSin = [Float](repeating: 0, count: blocks * ROT)
        for b in 0..<blocks {
            let srcOff = (b * compress + compress - 1) * ROT
            for r in 0..<ROT { bCos[b * ROT + r] = tables.cos[srcOff + r]; bSin[b * ROT + r] = tables.sin[srcOff + r] }
        }

        let srcT = try allocF32(srcV), normT = try allocF32(normV)
        let cosT = try allocF32(tables.cos), sinT = try allocF32(tables.sin)
        let bCosT = try allocF32(bCos), bSinT = try allocF32(bSin)
        let idxQ = try act.allocate(QWTensorShape([tokens * NI * DI], .f32))
        let idxK = try act.allocate(QWTensorShape([tokens * DI], .f32))
        let pooled = try act.allocate(QWTensorShape([blocks * DI], .f16))
        let list = try act.allocate(QWTensorShape([T * topK], .i32))
        let scores = try act.allocate(QWTensorShape([T * blocks], .i32))
        let qOut = try act.allocate(QWTensorShape([T * heads * D], .f32))
        let kOut = try act.allocate(QWTensorShape([T * kvHeads * D], .f32))
        let vOut = try act.allocate(QWTensorShape([T * kvHeads * D], .f32))
        let gOut = try act.allocate(QWTensorShape([T * heads * D], .f32))

        guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
        try QWQSAEncoders.encodeIndexPrep(
            enc, hal: hal, src: srcT, iqNorm: normT, cos: cosT, sin: sinT,
            idxQ: idxQ, idxK: idxK, rows: tokens, rowStride: bankRows, iqOff: iqOff, ikOff: ikOff
        )
        enc.memoryBarrier(scope: .buffers)
        try QWQSAEncoders.encodeIndexPool(
            enc, hal: hal, idxK: idxK, ikNorm: normT, bcos: bCosT, bsin: bSinT,
            pooled: pooled, blocks: blocks, compress: compress
        )
        enc.memoryBarrier(scope: .buffers)
        let idxQSlice = idxQ.slice(byteOffset: (tokens - T) * NI * DI * 4, count: T * NI * DI, dtype: .f32)
        try QWQSAEncoders.encodeQSASelect(
            enc, hal: hal, idxQ: idxQSlice, pooled: pooled, list: list,
            rows: T, blockTopK: topK, pos0: tokens - T, scores: scores
        )
        try QWQSAEncoders.encodeAttnPrepF32(
            enc, hal: hal, src: srcT, qNorm: normT, kNorm: normT, cos: cosT, sin: sinT,
            q: qOut, k: kOut, v: vOut, gate: gOut, rows: T, heads: heads, kvHeads: kvHeads,
            rowStride: bankRows, idxK: idxK, ikOff: ikOff
        )
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        // CPU reference for indexPrep (+1 RMSNorm) + raw idxK -> indexPool -> qsaSelect -> attnPrepF32.
        func rmsNormRope(_ x: ArraySlice<Float>, _ cosR: ArraySlice<Float>, _ sinR: ArraySlice<Float>, _ dim: Int) -> [Float] {
            var ss: Float = 0
            for v in x { ss += v * v }
            let scale = 1.0 / sqrt(ss / Float(dim) + 1e-6)
            var out = [Float](repeating: 0, count: dim)
            for i in 0..<dim { out[i] = x[x.startIndex + i] * scale * (1.0 + normV[i]) }
            let half = ROT / 2
            let snap = out
            for i in 0..<ROT {
                let rot = i < half ? -snap[i + half] : snap[i - half]
                out[i] = snap[i] * cosR[cosR.startIndex + i] + rot * sinR[sinR.startIndex + i]
            }
            return out
        }

        var idxQRef = [Float](repeating: 0, count: tokens * NI * DI)
        var idxKRef = [Float](repeating: 0, count: tokens * DI)
        for t in 0..<tokens {
            let cs = tables.cos[(t * ROT)..<((t + 1) * ROT)], sn = tables.sin[(t * ROT)..<((t + 1) * ROT)]
            for h in 0..<NI {
                let s = t * bankRows + iqOff + h * DI
                let r = rmsNormRope(srcV[s..<(s + DI)], cs, sn, DI)
                idxQRef.replaceSubrange((t * NI + h) * DI..<(t * NI + h + 1) * DI, with: r)
            }
            let ks = t * bankRows + ikOff
            for dIdx in 0..<DI { idxKRef[t * DI + dIdx] = Float(Float16(srcV[ks + dIdx])) }
        }
        var poolRef = [Float](repeating: 0, count: blocks * DI)
        for b in 0..<blocks {
            var sumV = [Float](repeating: 0, count: DI)
            for j in 0..<compress {
                let tok = b * compress + j
                for d in 0..<DI { sumV[d] += idxKRef[tok * DI + d] }
            }
            for d in 0..<DI { sumV[d] /= Float(compress) }
            let r = rmsNormRope(sumV[0..<DI], bCos[(b * ROT)..<((b + 1) * ROT)], bSin[(b * ROT)..<((b + 1) * ROT)], DI)
            poolRef.replaceSubrange(b * DI..<(b + 1) * DI, with: r.map { Float(Float16($0)) })
        }

        let gotIQ = arena.read(idxQ, as: Float.self, count: tokens * NI * DI)
        let gotPool = arena.read(pooled, as: UInt16.self, count: blocks * DI).map { Float(Float16(bitPattern: $0)) }
        let gotQ = arena.read(qOut, as: Float.self, count: T * heads * D)
        let iqErr = zip(gotIQ, idxQRef).map { abs($0 - $1) }.max() ?? 0
        let poolErr = zip(gotPool, poolRef).map { abs($0 - $1) }.max() ?? 0
        XCTAssertLessThan(iqErr, 1e-3, "idxQ (NI=\(NI) DI=\(DI)) err \(iqErr)")
        XCTAssertLessThan(poolErr, 2e-3, "pooled (NI=\(NI) DI=\(DI)) err \(poolErr)")

        let cs0 = tables.cos[0..<ROT], sn0 = tables.sin[0..<ROT]
        let q0Ref = rmsNormRope(srcV[0..<D], cs0, sn0, D)
        let q0Err = zip(Array(gotQ[0..<D]), q0Ref).map { abs($0 - $1) }.max() ?? 0
        XCTAssertLessThan(q0Err, 1e-3, "attnPrep q0 err \(q0Err)")

        let gotList = arena.read(list, as: Int32.self, count: T * topK)
        let invSqrt = 1.0 / Float(DI).squareRoot()
        for t in 0..<T {
            let n = (tokens - T + t + 1) / compress
            var scored: [(Int, Float)] = []
            let qBase = (tokens - T + t) * NI * DI
            for b in 0..<n {
                var sumScore: Float = 0
                for h in 0..<NI {
                    var dot: Float = 0
                    for d in 0..<DI { dot += idxQRef[qBase + h * DI + d] * poolRef[b * DI + d] }
                    if dot > 0 { sumScore += dot }
                }
                scored.append((b, sumScore * invSqrt))
            }
            scored.sort { $0.1 > $1.1 || ($0.1 == $1.1 && $0.0 > $1.0) }
            let want = scored.prefix(min(topK, n)).map { Int32($0.0) }.sorted()
            XCTAssertEqual(Array(gotList[(t * topK)..<(t * topK + want.count)]), want, "QSA NI=\(NI) row=\(t)")
        }
    }

    private func makeAQ4G64Bank(
        arena: QWArena, n: Int, k: Int, seed: UInt64
    ) throws -> (view: QWWeightView, deq: [Float]) {
        let bits = 4, group = 64
        let gPerRow = k / group
        var bank = Data(), deq: [Float] = []
        deq.reserveCapacity(n * k)
        var s = seed
        for _ in 0..<(n * gPerRow) {
            s = s &* 6364136223846793005 &+ 1442695040888963407
            let scale = Float(Float16(Double(s % 1000) / 1000.0 * 0.04 + 0.005))
            let bias = -8.0 * scale
            let vals: [UInt32] = (0..<group).map { i in
                s = s &* 6364136223846793005 &+ 1442695040888963407
                return UInt32((Int(s >> 33) + i) & 0xF)
            }
            let blk = QWAQBlock.packRoundedHeader(bits: bits, group: group, values: vals, scale: scale, bias: bias)
            bank.append(blk)
            var w: [Float] = []
            blk.withUnsafeBytes { QWAQBlock.unpack(group: $0, bits: bits, group: group, into: &w) }
            deq.append(contentsOf: w)
        }
        let buf = try arena.weightsRegion().allocate(QWTensorShape([bank.count / 2], .f16))
        let dst = arena.cpuPointer(of: buf)
        bank.withUnsafeBytes { dst.copyMemory(from: $0.baseAddress!, byteCount: bank.count) }
        let view = try XCTUnwrap(QWWeightView(blocks: buf, n: n, k: k, bits: bits, groupSize: group,
                                              isRotated: true, isIncumbentContainer: false, isSHVQ: false))
        return (view, deq)
    }

    private func fwht32CPU(_ x: [Float]) -> [Float] {
        var v = x
        var h = 1
        let scale = 1.0 / Float(32).squareRoot()
        while h < 32 {
            var i = 0
            while i < 32 {
                for j in i..<(i + h) {
                    let a = v[j], b = v[j + h]
                    v[j] = a + b
                    v[j + h] = a - b
                }
                i += h * 2
            }
            h *= 2
        }
        return v.map { $0 * scale }
    }

    func testAQHCUpMixQuarterSimdMatchesCPUOracle() throws {
        let desc = try Self.makeQwen4Descriptor(hidden: 128)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Quarter-SIMD HC test requires Apple Silicon GPU")
        let arena = try QWArena(hal: hal, weights: 4 << 20, activations: 4 << 20, kv: 1 << 16, gdnStates: 1 << 16)
        let act = arena.activationsRegion()
        let hc = 4, hidden = 128

        for (R, M) in [(256, 1), (256, 4), (512, 1)] {
            let (upW, upDeq) = try makeAQ4G64Bank(arena: arena, n: hc * hidden, k: R, seed: UInt64(1000 + R * 7 + M))
            var lcg: UInt64 = UInt64(987654 + R + M * 13)
            func nextVal(_ scale: Double) -> Float {
                lcg = lcg &* 6364136223846793005 &+ 1442695040888963407
                return Float(Double(Int(lcg >> 40) % 200 - 100) * scale)
            }
            let hcLowVals = (0..<(M * R)).map { _ in nextVal(0.01) }
            let xnVals = (0..<(M * hc * hidden)).map { _ in nextVal(0.015) }

            let hcLowT = try act.allocate(QWTensorShape([M * R], .f32))
            let xnT = try act.allocate(QWTensorShape([M * hc * hidden], .f32))
            let mixedT = try act.allocate(QWTensorShape([M * hidden], .f32))
            let rotT = try act.allocate(QWTensorShape([M * hidden], .f32))
            arena.write(hcLowT, from: hcLowVals)
            arena.write(xnT, from: xnVals)

            guard let pair = hal.begin() else { XCTFail("no cb"); return }
            let cb = pair.0, enc = pair.1
            try QWGemm.encodeFnHCUpMixRot(
                enc, hal: hal, upWeight: upW, hcLow: hcLowT, xn: xnT,
                mixed: mixedT, rotMixed: rotT, rows: M, hidden: hidden, hc: hc)
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)

            let gotMixed = arena.read(mixedT, as: Float.self, count: M * hidden)
            let gotRot = arena.read(rotT, as: Float.self, count: M * hidden)
            XCTAssertFalse(gotMixed.contains { $0.isNaN }, "NaN in mixed R=\(R) M=\(M)")
            XCTAssertFalse(gotRot.contains { $0.isNaN }, "NaN in rotMixed R=\(R) M=\(M)")

            var refMixed = [Float](repeating: 0, count: M * hidden)
            var refRot = [Float](repeating: 0, count: M * hidden)
            for m in 0..<M {
                var rotLow: [Float] = []
                for blk in 0..<(R / 32) {
                    rotLow.append(contentsOf: fwht32CPU(Array(hcLowVals[(m * R + blk * 32)..<(m * R + (blk + 1) * 32)])))
                }
                for h in 0..<hidden {
                    var sum: Float = 0
                    for c in 0..<hc {
                        let wOff = (c * hidden + h) * R
                        var dot: Float = 0
                        for r in 0..<R { dot += upDeq[wOff + r] * rotLow[r] }
                        let gate = 1.0 / (1.0 + exp(-dot))
                        sum += gate * xnVals[(m * hc + c) * hidden + h]
                    }
                    refMixed[m * hidden + h] = sum / Float(hc)
                }
                for blk in 0..<(hidden / 32) {
                    let s = m * hidden + blk * 32
                    refRot.replaceSubrange(s..<(s + 32), with: fwht32CPU(Array(refMixed[s..<(s + 32)])))
                }
            }
            let mixErr = zip(gotMixed, refMixed).map { abs($0 - $1) }.max() ?? 0
            let rotErr = zip(gotRot, refRot).map { abs($0 - $1) }.max() ?? 0
            XCTAssertLessThan(mixErr, 1e-4, "quarter-SIMD mixed CPU oracle R=\(R) M=\(M) err \(mixErr)")
            XCTAssertLessThan(rotErr, 1e-4, "quarter-SIMD rotMixed CPU oracle R=\(R) M=\(M) err \(rotErr)")
        }
    }
}
