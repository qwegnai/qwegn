// FNMetalQSAMZFParityTests.swift — Wave 2 MZF-QSA unit tests: 16K indexK ring wrap,
// wide-ikOff (>=32768) linear safety, Split-SoA Polar-LM4 + Multi-Query Apple10 NAX scoring,
// Separate-K/V Page-256 GQA-FMSA-2 (>1M multi-tile), 4-slot batching, and .qwcache parity.

import Foundation
import Metal
import XCTest
import QWAlloc
@testable import QWAttn
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWQuant
import QWRope
@testable import QWEngine

final class FNMetalQSAMZFParityTests: XCTestCase {
    private static func makeQSADescriptor(hidden: Int = 64, vocab: Int = 256, mtp: Bool = true) throws -> QWModelDescriptor {
        var obj: [String: Any] = [
            "model_type": "qwen4_moe",
            "hidden_size": hidden,
            "vocab_size": vocab,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 32_768,
            "eos_token_id": vocab - 1,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 128,
            "output_gate_type": "sigmoid",
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "intermediate_size": 128,
            "hc_count": 2,
            "hc_lowrank": 32,
            "num_nextn_predict_layers": mtp ? 1 : 0,
            "rope_parameters": ["rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25],
        ]
        if !mtp { obj["num_nextn_predict_layers"] = 0 }
        return try QWModelDescriptor.decode(configJSON: try JSONSerialization.data(withJSONObject: obj))
    }

    private static func randF32(_ n: Int, seed: UInt64, scale: Float = 0.25) -> [Float] {
        var s = seed
        return [Float](unsafeUninitializedCapacity: n) { dst, cnt in
            guard let dp = dst.baseAddress else { cnt = 0; return }
            for i in 0..<n {
                s = s &* 6364136223846793005 &+ 1442695040888963407
                dp[i] = Float(Int64(bitPattern: s >> 33) % 2001 - 1000) / 1000.0 * scale
            }
            cnt = n
        }
    }

    private static func relErr(_ got: [Float], _ want: [Float]) -> Double {
        var errSq = 0.0, refSq = 0.0
        for i in 0..<min(got.count, want.count) {
            let d = Double(got[i]) - Double(want[i])
            errSq += d * d
            refSq += Double(want[i]) * Double(want[i])
        }
        return (errSq / max(refSq, 1e-30)).squareRoot()
    }

    private static func fwht32InPlace(_ v: inout [Float]) {
        let invSqrt32: Float = 1.0 / Float(32.0).squareRoot()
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

    private static func makeAttnMixer(
        arena: QWArena, hidden: Int = 64, heads: Int = 16, kvHeads: Int = 2
    ) throws -> (mixer: FNGPUAttnMixer, ffn: FNGPUFFN) {
        let headDim = 256, idxHeads = 4, idxDim = 128
        let bankRows = heads * 2 * headDim + 2 * kvHeads * headDim + (idxHeads + 1) * idxDim
        func makeWeight(_ n: Int, _ k: Int, seed: UInt64) throws -> QWWeightView {
            let groups = n * (k / 32)
            var raw = Data(capacity: groups * 20)
            var s = seed
            for g in 0..<groups {
                s = s &* 6364136223846793005 &+ 1442695040888963407
                let vals = (0..<32).map { i -> Float in
                    let v = Float(((g &* 17 &+ i &* 13) % 31) - 15) / 96.0
                    return (s & 1 == 0) ? v : -v
                }
                raw.append(HQ4BlockTestHelper.hq4G32Block(vals))
            }
            let t = try arena.weightsRegion().allocate(QWTensorShape([raw.count / 2], .f16))
            arena.copyIn(t, from: raw)
            return try XCTUnwrap(QWWeightView(blocks: t, n: n, k: k, isRotated: true))
        }
        let bank = try makeWeight(bankRows, hidden, seed: 0x1101)
        let oProj = try makeWeight(hidden, heads * headDim, seed: 0x2202)
        let act = arena.activationsRegion()
        let qNorm = try act.allocate(QWTensorShape([headDim], .f32))
        let kNorm = try act.allocate(QWTensorShape([headDim], .f32))
        let iqNorm = try act.allocate(QWTensorShape([idxDim], .f32))
        let ikNorm = try act.allocate(QWTensorShape([idxDim], .f32))
        arena.write(qNorm, from: [Float](repeating: 1.0, count: headDim))
        arena.write(kNorm, from: [Float](repeating: 1.0, count: headDim))
        arena.write(iqNorm, from: [Float](repeating: 1.0, count: idxDim))
        arena.write(ikNorm, from: [Float](repeating: 1.0, count: idxDim))
        let mixer = FNGPUAttnMixer(
            bank: bank, oProj: oProj, qNorm: qNorm, kNorm: kNorm, iqNorm: iqNorm, ikNorm: ikNorm,
            heads: heads, kvHeads: kvHeads, headDim: headDim, indexHeads: idxHeads,
            indexKVHeads: 1, indexHeadDim: idxDim, rotaryDim: 64, compress: 4,
            blockTopK: 512, bankRows: bankRows, rope: QWRopeCPU(rotaryDim: 64, theta: 1_000_000)
        )
        let denseGU = try makeWeight(256, hidden, seed: 0x3303)
        let denseDn = try makeWeight(hidden, 128, seed: 0x4404)
        return (mixer, .dense(FNGPUDenseMLP(gateUp: denseGU, down: denseDn, intermediate: 128)))
    }

    func testWideLinearIkOffAbove32768PreservesExactIndexKCopy() throws {
        let desc = try Self.makeQSADescriptor()
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.supportsSimdgroupMMA, "Requires Apple Silicon GPU")
        let nh = 64, nkv = 2, D = 256, DI = 128, rows = 4
        let rawIkOff = nh * 2 * D + 2 * nkv * D + 4 * DI // 34,304 > 32,768 (bits 15..17 non-zero!)
        let rowStride = rawIkOff + DI
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 16 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let srcVals = Self.randF32(rows * rowStride, seed: 0x7788, scale: 0.5)
        let src = try act.allocate(QWTensorShape([rows * rowStride], .f32))
        let norm = try act.allocate(QWTensorShape([D], .f32))
        let cosT = try act.allocate(QWTensorShape([rows * 64], .f32))
        let sinT = try act.allocate(QWTensorShape([rows * 64], .f32))
        let q = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let k = try act.allocate(QWTensorShape([rows * nkv * D], .f16))
        let v = try act.allocate(QWTensorShape([rows * nkv * D], .f16))
        let gate = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let idxK = try act.allocate(QWTensorShape([rows * DI], .f16))
        arena.write(src, from: srcVals)
        arena.write(norm, from: [Float](repeating: 1.0, count: D))
        arena.write(cosT, from: [Float](repeating: 1.0, count: rows * 64))
        arena.write(sinT, from: [Float](repeating: 0.0, count: rows * 64))

        let (cb, enc) = try XCTUnwrap(hal.begin())
        try QWQSAEncoders.encodeAttnPrepF32(
            enc, hal: hal, src: src, qNorm: norm, kNorm: norm, cos: cosT, sin: sinT,
            q: q, k: k, v: v, gate: gate, rows: rows, heads: nh, kvHeads: nkv,
            rowStride: rowStride, idxK: idxK, ikOff: rawIkOff, kvMode: .f16
        )
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let gotBits = arena.read(idxK, as: UInt16.self, count: rows * DI)
        for t in 0..<rows {
            for d in 0..<DI {
                let want = Float16(srcVals[t * rowStride + rawIkOff + d]).bitPattern
                XCTAssertEqual(gotBits[t * DI + d], want, "Linear ikOff=\(rawIkOff) corrupted row=\(t) d=\(d)")
            }
        }
    }

    func testPolarRingWrapAndMultiQueryNAXScorerParityAcrossKVModes() throws {
        let desc = try Self.makeQSADescriptor()
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable, "MZF-QSA NAX scorer requires Metal 4 tensor hardware")
        let ctx = try FNGPUContext(hal: hal, doors: [], geometry: hal.geometry)
        for kvMode in [FNKVStorageMode.f16, .q8, .q4] {
            try verifyPolarRingAndNAXForKVMode(kvMode, hal: hal, ctx: ctx)
        }
    }

    private func verifyPolarRingAndNAXForKVMode(_ kvMode: FNKVStorageMode, hal: QWHal, ctx: FNGPUContext) throws {
        let hidden = 64, capacity = 18_432, preRows = 1024
        let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 512 << 20, kv: 0, gdnStates: 0)
        let (attn, ffn) = try Self.makeAttnMixer(arena: arena, hidden: hidden)
        let stOff = try QWQSACacheState(arena: arena, mixer: attn, hidden: hidden, capacity: capacity, kvMode: kvMode, mzfMode: .off)
        let stPolar = try QWQSACacheState(arena: arena, mixer: attn, hidden: hidden, capacity: capacity, kvMode: kvMode, mzfMode: .polarNAX)
        XCTAssertEqual(stPolar.indexKRingCap, QWQSACacheState.mzfMaxRingRows)
        XCTAssertEqual(stPolar.bcos.shape.elementCount, 1)

        let vOff = try QWQSACacheState(sharingCachesOf: stOff, arena: arena, mixer: attn, rows: 8)
        let vPolar = try QWQSACacheState(sharingCachesOf: stPolar, arena: arena, mixer: attn, rows: 8)
        let sOff = try FNGPUScratch(arena: arena, T: preRows, hidden: hidden, hc: 1, lowrank: 32, ffn: ffn, ple: nil, gdn: nil, attn: attn, maxCapacity: capacity)
        let sPolar = try FNGPUScratch(arena: arena, T: preRows, hidden: hidden, hc: 1, lowrank: 32, ffn: ffn, ple: nil, gdn: nil, attn: attn, maxCapacity: capacity)

        for chunkIdx in 0..<17 {
            let pos = chunkIdx * preRows
            let x = Self.randF32(preRows * hidden, seed: UInt64(0x9000 + chunkIdx), scale: 0.4)
            arena.write(sOff.rot32, from: x); arena.write(sPolar.rot32, from: x)
            let (cb, enc) = try XCTUnwrap(hal.begin(.concurrent))
            try FNGPULayerPasses.attentionPrefill(enc, ctx: ctx, a: attn, c: stOff, s: sOff, pos: pos, out: sOff.oG, cacheOnly: chunkIdx < 16)
            try FNGPULayerPasses.attentionPrefill(enc, ctx: ctx, a: attn, c: stPolar, s: sPolar, pos: pos, out: sPolar.oG, cacheOnly: chunkIdx < 16)
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
        }
        let preErr = Self.relErr(
            arena.read(sPolar.oG, as: Float.self, count: preRows * hidden),
            arena.read(sOff.oG, as: Float.self, count: preRows * hidden)
        )
        XCTAssertLessThan(preErr, 2.5e-2, "17K ring-wrapped NAX Polar prefill relErr=\(preErr) mode=\(kvMode)")

        let outOff8 = try arena.activationsRegion().allocate(QWTensorShape([8 * hidden], .f32))
        let outPol8 = try arena.activationsRegion().allocate(QWTensorShape([8 * hidden], .f32))
        for (pos, seed) in [(17_408, UInt64(0xDEAD)), (17_409, UInt64(0xBEEF))] {
            let x8 = Self.randF32(8 * hidden, seed: seed, scale: 0.45)
            arena.write(vOff.rot32, from: x8); arena.write(vPolar.rot32, from: x8)
            let (cb, enc) = try XCTUnwrap(hal.begin(.concurrent))
            try FNGPULayerPasses.attentionDecodeRows(enc, ctx: ctx, a: attn, c: vOff, pos: pos, out: outOff8, rows: 8)
            try FNGPULayerPasses.attentionDecodeRows(enc, ctx: ctx, a: attn, c: vPolar, pos: pos, out: outPol8, rows: 8)
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
        }
        let verErr = Self.relErr(
            arena.read(outPol8, as: Float.self, count: 8 * hidden),
            arena.read(outOff8, as: Float.self, count: 8 * hidden)
        )
        XCTAssertLessThan(verErr, 2.5e-2, "T=8 sub-block rollback verify relErr=\(verErr) mode=\(kvMode)")
        let listOff = arena.read(vOff.list, as: Int32.self, count: 8 * 512)
        let listPol = arena.read(vPolar.list, as: Int32.self, count: 8 * 512)
        for r in 0..<8 {
            let recall = Double(Set(listOff[(r * 512)..<((r + 1) * 512)]).intersection(listPol[(r * 512)..<((r + 1) * 512)]).count) / 512.0
            XCTAssertGreaterThan(recall, 0.93, "Polar-LM4 NAX top-512 recall=\(recall) row=\(r) mode=\(kvMode)")
        }
    }

    private static func cpuDenseGatedOracle(
        q: [Float], k: [Float], v: [Float], gate: [Float],
        rows: Int, heads: Int, kvHeads: Int, pos0: Int
    ) -> [Float] {
        let D = 256, gqa = heads / kvHeads, scale = 1.0 / Float(D).squareRoot()
        var out = [Float](repeating: 0, count: rows * heads * D)
        for t in 0..<rows {
            let pq = pos0 + t
            for h in 0..<heads {
                let kvh = h / gqa
                let qBase = (t * heads + h) * D
                var maxLogit: Float = -1e30
                var logits = [Float](repeating: 0, count: pq + 1)
                for p in 0...pq {
                    let kBase = (p * kvHeads + kvh) * D
                    var dot: Float = 0
                    for d in 0..<D { dot += q[qBase + d] * k[kBase + d] }
                    let s = dot * scale
                    logits[p] = s
                    if s > maxLogit { maxLogit = s }
                }
                var sumExp: Float = 0
                var acc = [Float](repeating: 0, count: D)
                for p in 0...pq {
                    let w = Foundation.exp(logits[p] - maxLogit)
                    sumExp += w
                    let vBase = (p * kvHeads + kvh) * D
                    for d in 0..<D { acc[d] += w * v[vBase + d] }
                }
                let invL = 1.0 / max(sumExp, 1e-20)
                var row = [Float](repeating: 0, count: D)
                for d in 0..<D {
                    let g = 1.0 / (1.0 + Foundation.exp(-gate[qBase + d]))
                    row[d] = acc[d] * invL * g
                }
                fwht32InPlace(&row)
                for d in 0..<D { out[qBase + d] = row[d] }
            }
        }
        return out
    }

    private static func makeSeparateKVDipoleInputs(totalPos: Int, rows: Int, nh: Int, nkv: Int) -> (
        srcVals: [Float], qF32: [Float], gateF32: [Float], selectedBlocks: [Int32]
    ) {
        let D = 256, rowStride = nh * 2 * D + 2 * nkv * D
        var srcVals = [Float](repeating: 0, count: totalPos * rowStride)
        for p in 0..<totalPos {
            for kh in 0..<nkv {
                let kOff = p * rowStride + nh * 2 * D + kh * D
                let vOff = kOff + nkv * D
                for d in 0..<D {
                    var h = UInt64(p &* 1315423911 &+ kh &* 2654435761 &+ d &* 97531)
                    h = (h ^ (h >> 30)) &* 0xbf58476d1ce4e5b9
                    let rad: Float = ((h >> 32) & 1 == 0) ? 1.0 : -1.0
                    let meanK: Float = (p < 1024) ? 0.16 : 0.24
                    let meanV: Float = (p < 1024) ? ((d % 2 == 0) ? 0.80 : -0.60) : 0.04
                    srcVals[kOff + d] = meanK + 0.30 * rad
                    srcVals[vOff + d] = meanV + ((p < 1024) ? (0.85 * rad) : (0.05 * rad))
                }
            }
        }
        var qF32 = [Float](repeating: 0, count: rows * nh * D)
        for i in 0..<(rows * nh) {
            for d in 0..<D { qF32[i * D + d] = (d % 3 == 0) ? 0.30 : -0.12 }
        }
        let gateF32 = randF32(rows * nh * D, seed: 0x5150, scale: 0.3)
        let selectedBlocks = (0..<rows).flatMap { _ in (256..<768).map(Int32.init) }
        return (srcVals, qF32, gateF32, selectedBlocks)
    }

    func testSeparateKVGQAFMSA2ReducesFarFieldErrorAndRollsBackAcrossPages() throws {
        let desc = try Self.makeQSADescriptor()
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable, "GQA-FMSA-2 requires Metal 4 tensor hardware")
        let totalPos = 3_072, rows = 8, nh = 16, nkv = 2
        let inp = Self.makeSeparateKVDipoleInputs(totalPos: totalPos, rows: rows, nh: nh, nkv: nkv)
        for kvMode in [FNKVStorageMode.f16, .q8, .q4] {
            try verifyFMSA2ForKVMode(kvMode, hal: hal, totalPos: totalPos, rows: rows, nh: nh, nkv: nkv,
                                     srcVals: inp.srcVals, qF32: inp.qF32, gateF32: inp.gateF32, selectedBlocks: inp.selectedBlocks)
        }
        try verifyMultiTileFMSA2BeyondOneMillionTokens(hal: hal)
    }

    private func verifyFMSA2ForKVMode(
        _ kvMode: FNKVStorageMode, hal: QWHal, totalPos: Int, rows: Int, nh: Int, nkv: Int,
        srcVals: [Float], qF32: [Float], gateF32: [Float], selectedBlocks: [Int32]
    ) throws {
        let D = 256, pos0 = totalPos - rows, rowStride = nh * 2 * D + 2 * nkv * D
        let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 512 << 20, kv: 0, gdnStates: 0)
        let (attn, _) = try Self.makeAttnMixer(arena: arena)
        let stSparse = try QWQSACacheState(arena: arena, mixer: attn, hidden: 64, capacity: 4096, kvMode: kvMode, mzfMode: .off)
        let stFull = try QWQSACacheState(arena: arena, mixer: attn, hidden: 64, capacity: 4096, kvMode: kvMode, mzfMode: .full)
        let stRef32 = try QWQSACacheState(arena: arena, mixer: attn, hidden: 64, capacity: 4096, kvMode: .f32, mzfMode: .off)
        let vSparse = try QWQSACacheState(sharingCachesOf: stSparse, arena: arena, mixer: attn, rows: rows)
        let vFull = try QWQSACacheState(sharingCachesOf: stFull, arena: arena, mixer: attn, rows: rows)

        let act = arena.activationsRegion()
        let srcBuf = try act.allocate(QWTensorShape([totalPos * rowStride], .f32))
        let onesNorm = try act.allocate(QWTensorShape([D], .f32))
        let cosOnes = try act.allocate(QWTensorShape([totalPos * 64], .f32))
        let sinZeros = try act.allocate(QWTensorShape([totalPos * 64], .f32))
        let dummyQ = try act.allocate(QWTensorShape([totalPos * nh * D], .f32))
        let dummyG = try act.allocate(QWTensorShape([totalPos * nh * D], .f32))
        arena.write(srcBuf, from: srcVals)
        arena.write(onesNorm, from: [Float](repeating: 1.0, count: D))
        arena.write(cosOnes, from: [Float](repeating: 1.0, count: totalPos * 64))
        arena.write(sinZeros, from: [Float](repeating: 0.0, count: totalPos * 64))

        for st in [stSparse, stFull, stRef32] {
            let kv = st.kvViews(pos: 0, count: totalPos, kvHeads: nkv, headDim: D)
            let (cb, enc) = try XCTUnwrap(hal.begin())
            try QWQSAEncoders.encodeAttnPrepF32(
                enc, hal: hal, src: srcBuf, qNorm: onesNorm, kNorm: onesNorm,
                cos: cosOnes, sin: sinZeros, q: dummyQ, k: kv.k, v: kv.v, gate: dummyG,
                rows: totalPos, heads: nh, kvHeads: nkv, rowStride: rowStride,
                kvMode: st.kvMode, kMeta: kv.kMeta, vMeta: kv.vMeta
            )
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
        }
        let exactDense = Self.cpuDenseGatedOracle(
            q: qF32, k: arena.read(stRef32.k, as: Float.self, count: totalPos * nkv * D),
            v: arena.read(stRef32.v, as: Float.self, count: totalPos * nkv * D),
            gate: gateF32, rows: rows, heads: nh, kvHeads: nkv, pos0: pos0
        )

        do {
            let (cb, enc) = try XCTUnwrap(hal.begin())
            try QWQSAEncoders.encodeStateUpdateMultipoles(enc, hal: hal, state: stFull, kvHeads: nkv, pos0: 0, count: totalPos)
            hal.end(cb, enc); cb.waitUntilCompleted()
            stFull.multipoleState?.clampRollback(pos0: 255)
            XCTAssertEqual(stFull.multipoleState?.builtPages, 0)
            let (cb2, enc2) = try XCTUnwrap(hal.begin())
            try QWQSAEncoders.encodeStateUpdateMultipoles(enc2, hal: hal, state: stFull, kvHeads: nkv, pos0: 255, count: totalPos - 255)
            hal.end(cb2, enc2); cb2.waitUntilCompleted()
            XCTAssertEqual(stFull.multipoleState?.builtPages, 12)
        }

        let qT = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let gT = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let listT = try act.allocate(QWTensorShape([rows * 512], .i32))
        let outSparse = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let outFullSplit = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let outFullPrefill = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let nearML = try act.allocate(QWTensorShape([rows * nh * 2], .f32))
        arena.write(qT, from: qF32); arena.write(gT, from: gateF32); arena.write(listT, from: selectedBlocks)

        let (cb, enc) = try XCTUnwrap(hal.begin())
        try QWQSAEncoders.encodeAttnSparseGatedF32(
            enc, hal: hal, q: qT, k: stSparse.k, v: stSparse.v, gate: gT, list: listT, out: outSparse,
            rows: rows, heads: nh, kvHeads: nkv, pos0: pos0, kvMode: kvMode,
            kMeta: stSparse.kMeta, vMeta: stSparse.vMeta, splitPartO: vSparse.splitPartO, splitPartML: vSparse.splitPartML
        )
        try QWQSAEncoders.encodeAttnSparseGatedF32(
            enc, hal: hal, q: qT, k: stFull.k, v: stFull.v, gate: gT, list: listT, out: outFullSplit,
            rows: rows, heads: nh, kvHeads: nkv, pos0: pos0, kvMode: kvMode,
            kMeta: stFull.kMeta, vMeta: stFull.vMeta, splitPartO: vFull.splitPartO, splitPartML: vFull.splitPartML,
            multipoleState: stFull.multipoleState
        )
        try QWQSAEncoders.encodeAttnSparseGatedF32(
            enc, hal: hal, q: qT, k: stFull.k, v: stFull.v, gate: gT, list: listT, out: outFullPrefill,
            rows: rows, heads: nh, kvHeads: nkv, pos0: pos0, kvMode: kvMode,
            kMeta: stFull.kMeta, vMeta: stFull.vMeta, splitPartO: nil, splitPartML: nil,
            multipoleState: stFull.multipoleState, fmsaNearML: nearML
        )
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        let gotSparse = arena.read(outSparse, as: Float.self, count: rows * nh * D)
        let gotSplit = arena.read(outFullSplit, as: Float.self, count: rows * nh * D)
        let gotPrefill = arena.read(outFullPrefill, as: Float.self, count: rows * nh * D)
        let errSparse = Self.relErr(gotSparse, exactDense)
        XCTAssertLessThan(Self.relErr(gotSplit, gotPrefill), 1e-3)
        XCTAssertLessThan(Self.relErr(gotSplit, exactDense), errSparse * 0.45)
        XCTAssertLessThan(Self.relErr(gotPrefill, exactDense), errSparse * 0.45)
        if kvMode == .q4 {
            try verifyMultiHead4SLCTiledAndLazyWatermark(hal: hal, stFull: stFull, arena: arena, nh: nh, nkv: nkv, totalPos: totalPos)
        }
    }

    private func verifyMultiHead4SLCTiledAndLazyWatermark(
        hal: QWHal, stFull: QWQSACacheState, arena: QWArena, nh: Int, nkv: Int, totalPos: Int
    ) throws {
        // Exercises T=264 (>256 SLC tileRows) + multiHead4 4-head lockstep epilogue (out16 != nil & == nil) + lazy e-means watermark.
        let D = 256, rows = 264, pos0 = totalPos - rows
        let act = arena.activationsRegion()
        let qT = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let gT = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let listT = try act.allocate(QWTensorShape([rows * 512], .i32))
        let out32 = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let out16 = try act.allocate(QWTensorShape([rows * nh * D], .f16))
        let outTmp = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let nearML = try act.allocate(QWTensorShape([rows * nh * 2], .f32))
        let qVals = Self.randF32(rows * nh * D, seed: 0x9911, scale: 0.25)
        let gVals = Self.randF32(rows * nh * D, seed: 0x9922, scale: 0.30)
        arena.write(qT, from: qVals); arena.write(gT, from: gVals)
        arena.write(listT, from: (0..<rows).flatMap { _ in (256..<768).map(Int32.init) })
        let (cb, enc) = try XCTUnwrap(hal.begin())
        try QWQSAEncoders.encodeAttnSparseGatedF32(
            enc, hal: hal, q: qT, k: stFull.k, v: stFull.v, gate: gT, list: listT, out: out32,
            rows: rows, heads: nh, kvHeads: nkv, pos0: pos0, kvMode: .q4,
            kMeta: stFull.kMeta, vMeta: stFull.vMeta, out16: nil,
            multipoleState: stFull.multipoleState, fmsaNearML: nearML
        )
        try QWQSAEncoders.encodeAttnSparseGatedF32(
            enc, hal: hal, q: qT, k: stFull.k, v: stFull.v, gate: gT, list: listT, out: outTmp,
            rows: rows, heads: nh, kvHeads: nkv, pos0: pos0, kvMode: .q4,
            kMeta: stFull.kMeta, vMeta: stFull.vMeta, out16: out16,
            multipoleState: stFull.multipoleState, fmsaNearML: nearML
        )
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let got32 = arena.read(out32, as: Float.self, count: rows * nh * D)
        let got16 = arena.read(out16, as: Float16.self, count: rows * nh * D).map(Float.init)
        XCTAssertLessThan(Self.relErr(got16, got32), 2e-3, "SLC-tiled multiHead4 out16 vs out32 parity failed")
        // Verify lazy e-means watermark defer + rollback clamp.
        let reg = try QWQSACacheState.allocateLSAClusters(hal: hal, kvCap: 8192, indexHeadDim: 128, states: [(stFull, nil)])
        try withExtendedLifetime(reg) {
            let cs = try XCTUnwrap(stFull.lsaClusters)
            let (cbC, encC) = try XCTUnwrap(hal.begin())
            let didDefer = try QWQSAEncoders.encodeLSAClusterRange(
                encC, hal: hal, pooled: stFull.pooled, clusters: cs, pos0: 0, count: 4096, indexDim: 128,
                polarRmsByteOff: stFull.pooledPolarRmsByteOff, deferEmeans: true)
            XCTAssertFalse(didDefer)
            XCTAssertEqual(cs.clusteredUnits, 0)
            try QWQSAEncoders.encodeEnsureLSAClustersUpToDate(
                encC, hal: hal, pooled: stFull.pooled, clusters: cs, targetMacros: 1, indexDim: 128,
                polarRmsByteOff: stFull.pooledPolarRmsByteOff)
            hal.end(cbC, encC); cbC.waitUntilCompleted()
            XCTAssertNil(cbC.error)
            XCTAssertEqual(cs.clusteredUnits, 1)
            stFull.zeroIndexCacheTail(arena: arena, from: 0, to: 4096)
            XCTAssertEqual(cs.clusteredUnits, 0)
        }
    }

    private func verifyMultiTileFMSA2BeyondOneMillionTokens(hal: QWHal) throws {
        // 4,100 completed pages = 1,049,600 tokens (> 2,048 PAGE_TILE!), proving pages 4096..<4100 integrate across tiles!
        let pages = 4_100, nh = 16, nkv = 2, D = 256, pos0 = pages * 256
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 32 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let mpBytes = pages * nkv * QWQSACacheState.mzfHeadMultipoleBytes
        let mpBuf = try act.allocate(QWTensorShape([mpBytes / 2], .f16))
        let mpBase = arena.cpuPointer(of: mpBuf)
        memset(mpBase, 0, mpBytes)
        for pg in 0..<pages {
            let isTile1 = pg >= 4_096
            let km = Float16(isTile1 ? 1.5 : -0.5).bitPattern
            let vm = Float16(isTile1 ? 2.0 : 0.1).bitPattern
            for g in 0..<nkv {
                let rec = mpBase.advanced(by: (pg * nkv + g) * QWQSACacheState.mzfHeadMultipoleBytes)
                let kPtr = rec.assumingMemoryBound(to: UInt16.self)
                let vPtr = rec.advanced(by: 512).assumingMemoryBound(to: UInt16.self)
                for d in 0..<D { kPtr[d] = km; vPtr[d] = vm }
            }
        }
        let mp = QWQSACacheState.MultipoleState(fullBuffer: mpBuf, fullMaxPages: pages, kvHeads: nkv)
        mp.builtPages = pages
        let q = try act.allocate(QWTensorShape([nh * D], .f32))
        let gate = try act.allocate(QWTensorShape([nh * D], .f32))
        let list = try act.allocate(QWTensorShape([512], .i32))
        let partO = try act.allocate(QWTensorShape([nh * D], .f32))
        let partML = try act.allocate(QWTensorShape([nh * 2], .f32))
        let out4100 = try act.allocate(QWTensorShape([nh * D], .f32))
        let out4096 = try act.allocate(QWTensorShape([nh * D], .f32))
        arena.write(q, from: [Float](repeating: 0.25, count: nh * D))
        arena.write(gate, from: [Float](repeating: 0.0, count: nh * D))
        arena.write(list, from: (0..<512).map(Int32.init))
        arena.write(partO, from: [Float](repeating: 0.0, count: nh * D))
        arena.write(partML, from: (0..<nh).flatMap { _ in [-20.0 as Float, 1.0 as Float] })

        let (cb, enc) = try XCTUnwrap(hal.begin())
        try QWQSAEncoders.encodeFMSA2Blend(
            enc, hal: hal, q: q, list: list, mp: mp, partO: partO, partML: partML,
            gate: gate, out: out4100, out16: nil, rows: 1, pos0: pos0, heads: nh, kvHeads: nkv, splits: 1, blockTopK: 512
        )
        try QWQSAEncoders.encodeFMSA2Blend(
            enc, hal: hal, q: q, list: list, mp: mp, partO: partO, partML: partML,
            gate: gate, out: out4096, out16: nil, rows: 1, pos0: 4_096 * 256, heads: nh, kvHeads: nkv, splits: 1, blockTopK: 512
        )
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let g4100 = arena.read(out4100, as: Float.self, count: nh * D)
        let g4096 = arena.read(out4096, as: Float.self, count: nh * D)
        XCTAssertGreaterThan(Self.relErr(g4100, g4096), 0.25, "Pages 4096..<4100 (>1M tokens) must contribute to FMSA-2 blend")
    }

    func testPartitionedFourSlotIsolationAndSingleModeTransition() throws {
        let desc = try Self.makeQSADescriptor()
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable, "MZF-QSA partition test requires Metal 4 tensor hardware")
        let ctx = try FNGPUContext(hal: hal, doors: [], geometry: hal.geometry)
        let hidden = 64, fullCap = 20_480, slots = 4, slotToks = 2_304
        let arena = try QWArena(hal: hal, weights: 8 << 20, activations: 512 << 20, kv: 0, gdnStates: 0)
        let (attn, ffn) = try Self.makeAttnMixer(arena: arena, hidden: hidden)

        let shared = try QWQSACacheState(arena: arena, mixer: attn, hidden: hidden, capacity: fullCap, kvMode: .q4, mzfMode: .full)
        let batchView = try QWQSACacheState(sharingCachesOf: shared, arena: arena, mixer: attn, rows: slots)
        let preScr = try FNGPUScratch(arena: arena, T: slotToks, hidden: hidden, hc: 1, lowrank: 32, ffn: ffn, ple: nil, gdn: nil, attn: attn, maxCapacity: fullCap)
        var isoRefs: [[Float]] = []
        var batchIn = [Float](repeating: 0, count: slots * hidden)

        for s in 0..<slots {
            let iso = try QWQSACacheState(arena: arena, mixer: attn, hidden: hidden, capacity: fullCap / slots, kvMode: .q4, mzfMode: .full)
            let xPre = Self.randF32(slotToks * hidden, seed: UInt64(0x700 + s), scale: 0.35)
            let xDec = Self.randF32(hidden, seed: UInt64(0x800 + s), scale: 0.35)
            batchIn.replaceSubrange((s * hidden)..<((s + 1) * hidden), with: xDec)
            shared.selectPartition(slot: s, totalSlots: slots, mixer: attn)
            XCTAssertEqual(shared.indexKRingCap, 4_096)
            arena.write(preScr.rot32, from: xPre)
            let (cb1, enc1) = try XCTUnwrap(hal.begin(.concurrent))
            try FNGPULayerPasses.attentionPrefill(enc1, ctx: ctx, a: attn, c: shared, s: preScr, pos: 0, out: preScr.oG, cacheOnly: true)
            hal.end(cb1, enc1); cb1.waitUntilCompleted()

            arena.write(preScr.rot32, from: xPre)
            let isoOut = try arena.activationsRegion().allocate(QWTensorShape([hidden], .f32))
            arena.write(iso.rot32, from: xDec)
            let (cb2, enc2) = try XCTUnwrap(hal.begin(.concurrent))
            try FNGPULayerPasses.attentionPrefill(enc2, ctx: ctx, a: attn, c: iso, s: preScr, pos: 0, out: preScr.oG, cacheOnly: true)
            try FNGPULayerPasses.attentionDecode(enc2, ctx: ctx, a: attn, c: iso, pos: slotToks, out: isoOut, row: 0)
            hal.end(cb2, enc2); cb2.waitUntilCompleted()
            isoRefs.append(arena.read(isoOut, as: Float.self, count: hidden))
        }
        arena.write(batchView.rot32, from: batchIn)
        let batchOut = try arena.activationsRegion().allocate(QWTensorShape([slots * hidden], .f32))
        let (cb, enc) = try XCTUnwrap(hal.begin(.concurrent))
        try FNGPULayerPasses.attentionDecodeBatch(
            enc, ctx: ctx, a: attn, c: batchView, out: batchOut,
            activeSlots: [0, 1, 2, 3], positions: [slotToks, slotToks, slotToks, slotToks], totalSlots: slots
        )
        hal.end(cb, enc); cb.waitUntilCompleted()
        let gotBatch = arena.read(batchOut, as: Float.self, count: slots * hidden)
        for s in 0..<slots {
            XCTAssertLessThan(Self.relErr(Array(gotBatch[(s * hidden)..<((s + 1) * hidden)]), isoRefs[s]), 1e-5)
        }
        shared.selectPartition(slot: 0, totalSlots: 1, mixer: attn)
        XCTAssertEqual(shared.indexKRingCap, QWQSACacheState.mzfMaxRingRows)
        XCTAssertEqual(shared.multipoleState?.builtPages, 0)
    }

    private static func syntheticTensorSpecs(includeMTP: Bool) -> [(String, [Int])] {
        let H = 64, V = 256, C = 2, W = C * H, R = 32, I = 128
        let NH = 16, NKV = 2, D = 256, KH = 2, VH = 4, GD = 128
        let convDim = 2 * KH * GD + VH * GD, valDim = VH * GD
        var specs: [(String, [Int])] = [
            ("model.embed_tokens.weight", [V, H]), ("lm_head.weight", [V, H]),
            ("model.hyper_connection_mixer.hc_norm.weight", [W]),
            ("model.hyper_connection_mixer.input_mix_weight_down.weight", [R, W]),
            ("model.hyper_connection_mixer.input_mix_weight_up.weight", [W, R]),
        ]
        func addHC(_ p: String) {
            specs.append(contentsOf: [
                (p + "hc_norm.weight", [W]), (p + "block_inject_weight.weight", [C]),
                (p + "input_mix_weight_down.weight", [R, W]), (p + "input_mix_weight_up.weight", [W, R]),
            ])
        }
        func addMLP(_ p: String) {
            specs.append(contentsOf: [
                (p + "mlp.gate_proj.weight", [I, H]), (p + "mlp.up_proj.weight", [I, H]), (p + "mlp.down_proj.weight", [H, I]),
            ])
        }
        func addAttn(_ p: String) {
            specs.append(contentsOf: [
                (p + "self_attn.q_proj.weight", [NH * 2 * D, H]), (p + "self_attn.k_proj.weight", [NKV * D, H]),
                (p + "self_attn.v_proj.weight", [NKV * D, H]), (p + "self_attn.o_proj.weight", [H, NH * D]),
                (p + "self_attn.q_norm.weight", [D]), (p + "self_attn.k_norm.weight", [D]),
                (p + "self_attn.indexer.index_qk_proj.weight", [5 * 128, H]),
                (p + "self_attn.indexer.q_layernorm.weight", [128]), (p + "self_attn.indexer.k_layernorm.weight", [128]),
            ])
        }
        addHC("model.layers.0.attn_hyper_connection."); addHC("model.layers.0.mlp_hyper_connection."); addMLP("model.layers.0.")
        specs.append(contentsOf: [
            ("model.layers.0.linear_attn.in_proj_qkv.weight", [convDim, H]),
            ("model.layers.0.linear_attn.in_proj_z.weight", [valDim, H]),
            ("model.layers.0.linear_attn.out_proj.weight", [H, valDim]),
            ("model.layers.0.linear_attn.in_proj_b.weight", [VH, H]),
            ("model.layers.0.linear_attn.in_proj_a.weight", [VH, H]),
            ("model.layers.0.linear_attn.conv1d.weight", [convDim, 1, 4]),
            ("model.layers.0.linear_attn.norm.weight", [GD]),
            ("model.layers.0.linear_attn.A_log", [VH]), ("model.layers.0.linear_attn.dt_bias", [VH]),
        ])
        addHC("model.layers.1.attn_hyper_connection."); addHC("model.layers.1.mlp_hyper_connection.")
        addAttn("model.layers.1."); addMLP("model.layers.1.")
        if includeMTP {
            specs.append(contentsOf: [
                ("mtp.pre_fc_norm_embedding.weight", [H]), ("mtp.pre_fc_norm_hidden.weight", [W]),
                ("mtp.fc_embedding.weight", [H, H]), ("mtp.fc_hidden.weight", [H, H]),
                ("mtp.hyper_connection_mixer.hc_norm.weight", [W]),
                ("mtp.hyper_connection_mixer.input_mix_weight_down.weight", [R, W]),
                ("mtp.hyper_connection_mixer.input_mix_weight_up.weight", [W, R]),
            ])
            addHC("mtp.layers.0.attn_hyper_connection."); addHC("mtp.layers.0.mlp_hyper_connection.")
            addAttn("mtp.layers.0."); addMLP("mtp.layers.0.")
        }
        return specs
    }

    private static func writeSyntheticHyperStreamCheckpoint(at dir: URL, includeMTP: Bool) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let cfg: [String: Any] = [
            "model_type": "qwen4", "hidden_size": 64, "vocab_size": 256, "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256, "rms_norm_eps": 1e-6,
            "max_position_embeddings": 8192, "eos_token_id": 255, "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_value_head_dim": 128, "output_gate_type": "sigmoid",
            "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "indexer_compress_ratio": 4, "indexer_budget": 2048,
            "enable_qwen4_ple": false, "ple_layer_ids": [Int](), "intermediate_size": 128,
            "hc_count": 2, "hc_lowrank": 32, "num_nextn_predict_layers": includeMTP ? 1 : 0,
            "rope_parameters": ["rope_theta": 1_000_000.0, "partial_rotary_factor": 0.25],
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appendingPathComponent("config.json"))

        var hdr: [String: Any] = [:], body = Data()
        for (idx, (name, shape)) in syntheticTensorSpecs(includeMTP: includeMTP).enumerated() {
            let count = shape.reduce(1, *), start = body.count
            let isNorm = name.contains("norm") || name.hasSuffix("dt_bias")
            let vals = randF32(count, seed: UInt64(0x1000 + idx), scale: 0.08)
            let bf16 = vals.map { QWBF16.fromFloatRNE(isNorm ? (1.0 + 0.05 * $0) : $0) }
            bf16.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in body.append(contentsOf: raw) }
            hdr[name] = ["dtype": "BF16", "shape": shape, "data_offsets": [start, body.count]]
        }
        let hdrData = try JSONSerialization.data(withJSONObject: hdr, options: [.sortedKeys])
        var file = Data(), len = UInt64(hdrData.count).littleEndian
        withUnsafeBytes(of: &len) { (raw: UnsafeRawBufferPointer) in file.append(contentsOf: raw) }
        file.append(hdrData); file.append(body)
        try file.write(to: dir.appendingPathComponent("model.safetensors"))

        var ng = [UInt8](repeating: 0, count: QWNgramFormat.headerBytes + 64)
        func put16(_ o: Int, _ v: UInt16) { ng[o] = UInt8(v & 0xFF); ng[o + 1] = UInt8(v >> 8) }
        func put32(_ o: Int, _ v: UInt32) { for b in 0..<4 { ng[o + b] = UInt8((v >> (8 * UInt32(b))) & 0xFF) } }
        func put64(_ o: Int, _ v: UInt64) { for b in 0..<8 { ng[o + b] = UInt8((v >> (8 * UInt64(b))) & 0xFF) } }
        put64(0, QWNgramFormat.magic); put16(8, 1); put32(12, QWNgramDType.bf16.rawValue)
        put64(16, 1); put16(24, 32); put16(26, 64); put32(28, 0); put64(32, UInt64(QWNgramFormat.headerBytes))
        ng[44] = UInt8(QWNgramFormat.noteBytes)
        try Data(ng).write(to: dir.appendingPathComponent("ngram.bin"))
    }

    private func runSteps(
        runtime: QWHyperStreamRuntime, prompt: [Int], genCount: Int, useSpec: Bool, usePrefixCache: Bool = true
    ) throws -> [Int] {
        var session = FNGPUSessionData(
            history: prompt.map(Int64.init), sampler: QWSampler(config: .greedy),
            useSpec: useSpec, usePrefixCache: usePrefixCache
        )
        runtime.beginSession(&session, maxNew: genCount)
        var tok = try runtime.encodePrefillChunk(&session, chunk: 0..<prompt.count, runsHead: true)
        if usePrefixCache { runtime.flushPendingPrefixCache(&session) } else { runtime.evictPrefillScratchIfNeeded() }
        var out = [tok]
        while out.count < genCount {
            tok = try runtime.encodeDecodeToken(
                &session, token: tok, position: session.history.count, remainingMaxNew: genCount - out.count
            )
            out.append(tok)
        }
        return out
    }

    func testHyperStreamPrefixCacheSaveDeferredRecurrentAndMTPReseedInMZFFull() throws {
        let probeHal = try QWHal(geometry: .qwen38_27b)
        try XCTSkipUnless(probeHal.caps.isMetal4TensorCapable, "MZF-Full runtime test requires Metal 4 tensor hardware")
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("mzf-fn-e2e-\(UUID().uuidString)")
        let mtpDir = root.appendingPathComponent("synth-mtp"), noMtpDir = root.appendingPathComponent("synth-nomtp")
        let cacheDir = root.appendingPathComponent("cache")
        defer { unsetenv("QW_MZF_MODE"); try? FileManager.default.removeItem(at: root) }
        try Self.writeSyntheticHyperStreamCheckpoint(at: mtpDir, includeMTP: true)
        try Self.writeSyntheticHyperStreamCheckpoint(at: noMtpDir, includeMTP: false)

        let basePrompt = (0..<262).map { ($0 * 7 + 3) % 250 }
        let extendedPrompt = basePrompt + (0..<18).map { ($0 * 11 + 5) % 250 }
        try verifyMTPModeIsolationAndRestore(root: root, mtpDir: mtpDir, cacheDir: cacheDir,
                                             basePrompt: basePrompt, extendedPrompt: extendedPrompt)
        try verifyDeferredAndRecurrentRestore(noMtpDir: noMtpDir, basePrompt: basePrompt, extendedPrompt: extendedPrompt)
    }

    private func verifyMTPModeIsolationAndRestore(
        root: URL, mtpDir: URL, cacheDir: URL, basePrompt: [Int], extendedPrompt: [Int]
    ) throws {
        setenv("QW_MZF_MODE", "off", 1)
        let rtOff = try QWHyperStreamRuntime(packPath: mtpDir.path, maxTokens: 2048, kvMode: "q4", prefixCacheWarmByteLimit: 64 << 20, mtpDrafts: 3)
        XCTAssertEqual(rtOff.mzfMode, .off)
        let offCacheFile = root.appendingPathComponent("off_base.qwcache")
        _ = try rtOff.buildStandalonePrefixCache(tokens: basePrompt, outputURL: offCacheFile, pinAsSharedBase: false, onPrefillProgress: nil)

        setenv("QW_MZF_MODE", "full", 1)
        let rtMTP = try QWHyperStreamRuntime(
            packPath: mtpDir.path, maxTokens: 2048, kvMode: "q4",
            prefixCacheDirectory: cacheDir, prefixCacheWarmByteLimit: 64 << 20, prefixCacheSSDByteLimit: 64 << 20, mtpDrafts: 3
        )
        XCTAssertEqual(rtMTP.mzfMode, .full)
        XCTAssertThrowsError(try rtMTP.mountStandalonePrefixCache(from: offCacheFile))

        let wantMTP = try runSteps(runtime: rtMTP, prompt: extendedPrompt, genCount: 12, useSpec: true, usePrefixCache: false)
        for prefixLen in [256, 260, 262] {
            let subPrefix = Array(extendedPrompt.prefix(prefixLen))
            let wantExact = try runSteps(runtime: rtMTP, prompt: subPrefix, genCount: 6, useSpec: true, usePrefixCache: false)
            _ = try runSteps(runtime: rtMTP, prompt: subPrefix, genCount: 2, useSpec: true)
            let gotInPlace = try runSteps(runtime: rtMTP, prompt: extendedPrompt, genCount: 12, useSpec: true)
            XCTAssertEqual(gotInPlace, wantMTP, "In-place MZF-Full MTP prefix restore diverged at N=\(prefixLen)")
            // Exact in-place hit at N=256 (N % 256 == 0) right after N=280 divergent continuation!
            let gotExactInPlace = try runSteps(runtime: rtMTP, prompt: subPrefix, genCount: 6, useSpec: true)
            XCTAssertEqual(gotExactInPlace, wantExact, "Exact in-place MZF-Full MTP restore diverged at N=\(prefixLen)")
            rtMTP.wipeSessionState()
            let gotOutPlace = try runSteps(runtime: rtMTP, prompt: extendedPrompt, genCount: 12, useSpec: true)
            XCTAssertEqual(gotOutPlace, wantMTP, "Out-of-place MZF-Full MTP prefix restore diverged at N=\(prefixLen)")
        }
    }

    private func verifyDeferredAndRecurrentRestore(noMtpDir: URL, basePrompt: [Int], extendedPrompt: [Int]) throws {
        let rtNoMTP = try QWHyperStreamRuntime(packPath: noMtpDir.path, maxTokens: 2048, kvMode: "q4", prefixCacheWarmByteLimit: 64 << 20, mtpDrafts: 0)
        let wantNoMTP = try runSteps(runtime: rtNoMTP, prompt: extendedPrompt, genCount: 8, useSpec: false, usePrefixCache: false)

        var defSess = FNGPUSessionData(
            history: basePrompt.map(Int64.init), sampler: QWSampler(config: .greedy), useSpec: false, usePrefixCache: false
        )
        rtNoMTP.beginSession(&defSess, maxNew: 6)
        var dTok = try rtNoMTP.encodePrefillChunk(&defSess, chunk: 0..<basePrompt.count, runsHead: true)
        defSess.deferredPrefixSave = rtNoMTP.captureDeferredPrefixSave(
            history: defSess.history, lastChunkRows: defSess.lastRows, useSpec: false,
            lastArgmax: defSess.lastArgmax, mtpDraft: 0, cacheDir: nil, forceDefer: true
        )
        XCTAssertNotNil(defSess.deferredPrefixSave)
        for _ in 0..<5 {
            dTok = try rtNoMTP.encodeDecodeToken(&defSess, token: dTok, position: defSess.history.count, remainingMaxNew: 5)
        }
        rtNoMTP.finalizeDeferredPrefixSave(&defSess)
        rtNoMTP.wipeSessionState()
        XCTAssertEqual(try runSteps(runtime: rtNoMTP, prompt: extendedPrompt, genCount: 8, useSpec: false), wantNoMTP)

        rtNoMTP.wipeSessionState()
        _ = try runSteps(runtime: rtNoMTP, prompt: extendedPrompt, genCount: 1, useSpec: false)
        rtNoMTP.wipeSessionState()
        var recBuild = FNGPUSessionData(
            history: basePrompt.map(Int64.init), sampler: QWSampler(config: .greedy), useSpec: false, usePrefixCache: false
        )
        rtNoMTP.beginSession(&recBuild, maxNew: 1)
        let recFirst = try rtNoMTP.encodePrefillChunk(&recBuild, chunk: 0..<basePrompt.count, runsHead: true)
        try rtNoMTP.savePrefixCacheOrThrow(
            history: recBuild.history, lastChunkRows: recBuild.lastRows, useSpec: false,
            lastArgmax: recFirst, mtpDraft: 0, cacheDir: nil,
            isIntermediate: true, hasFullDescendantCapacity: true, forceRecurrentOnly: true
        )
        rtNoMTP.wipeSessionState()
        let altSuffixPrompt = basePrompt + (0..<18).map { ($0 * 13 + 9) % 250 }
        let wantAlt = try runSteps(runtime: rtNoMTP, prompt: altSuffixPrompt, genCount: 6, useSpec: false, usePrefixCache: false)
        rtNoMTP.wipeSessionState()
        XCTAssertEqual(try runSteps(runtime: rtNoMTP, prompt: altSuffixPrompt, genCount: 6, useSpec: false), wantAlt)
    }
}
