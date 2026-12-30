// QWMLAMZFParityTests.swift — GPU parity, Split-SoA Polar memory/stash, Bipolar ZonoCone-8
// operator-norm certificate, and Page-256 FMSA-2 convergence tests for MZF-KV.
import Foundation
import Metal
import XCTest
@testable import QWAttn
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWKV
import QWQuant

final class QWMLAMZFParityTests: XCTestCase {
    private func skipUnlessNAX() throws {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true"
                || QWDeviceCaps.current?.isMetal4TensorCapable != true,
            "MZF-KV NAX kernels require Apple10+ Metal 4 tensor hardware"
        )
    }

    private static func makeGC4Geometry(
        hidden: Int = 128,
        qHeads: Int = 16,
        qLora: Int = 64,
        kvLora: Int = 512,
        nopeDim: Int = 192,
        ropeDim: Int = 64,
        vDim: Int = 256,
        idxHeads: Int = 64,
        idxDim: Int = 128,
        idxTopK: Int = 64,
        window: Int = 0,
        useFastHadamard: Bool = true
    ) throws -> QWModelGeometry {
        let cfg = """
        {
          "architectures": ["Ernie5_5_MoeForCausalLM"], "model_type": "ernie5_5_moe",
          "vocab_size": 1024, "hidden_size": \(hidden), "intermediate_size": \(hidden),
          "num_hidden_layers": 2, "max_position_embeddings": 131072, "rms_norm_eps": 1e-6,
          "num_attention_heads": \(qHeads), "num_key_value_heads": 1, "head_dim": 512,
          "compress_ratios": [4, -2], "default_compress_ratio": 4,
          "q_lora_rank": 128, "kv_lora_rank": 512,
          "compress_qk_nope_head_dim": 448, "compress_qk_rope_head_dim": 64, "compress_v_head_dim": 512,
          "o_groups": 2, "o_lora_rank": 128, "sliding_window": \(window),
          "compress_rope_theta": 160000.0, "hca_rope_type": "yarn",
          "rope_theta": 80000.0, "rotary_percent": 1.0, "rope_interleave": true,
          "hybrid_mla_attention": "mqa_dsa", "hybrid_mla_num_attention_heads": \(qHeads),
          "hybrid_mla_num_key_value_heads": \(qHeads), "hybrid_mla_q_lora_rank": \(qLora),
          "hybrid_mla_kv_lora_rank": \(kvLora), "hybrid_mla_qk_nope_head_dim": \(nopeDim),
          "hybrid_mla_qk_rope_head_dim": \(ropeDim), "hybrid_mla_v_head_dim": \(vDim),
          "mqa_split_kv_b_proj": true, "index_n_heads": \(idxHeads), "index_head_dim": \(idxDim),
          "index_topk": \(idxTopK), "use_fast_hadamard": \(useFastHadamard ? "true" : "false"), "use_vha_attention": false,
          "add_full_attention_sink_bias": false, "use_gated_attn": true, "use_attn_merger": false,
          "gated_attn_use_q_lora": false, "eos_token_id": 2
        }
        """.data(using: .utf8)!
        return QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: cfg))
    }

    private static func detRand(_ count: Int, seed: UInt64, scale: Float = 0.5) -> [Float] {
        var s = seed
        return (0..<count).map { _ in
            s = s &* 6364136223846793005 &+ 1442695040888963407
            return (Float(Int32(truncatingIfNeeded: s >> 33)) / Float(Int32.max)) * scale
        }
    }

    private static func makeF16(_ hal: QWHal, _ shape: [Int], _ values: [Float]) -> QWTensorValue {
        let bits = values.map { Float16($0).bitPattern }
        let buf = hal.device.makeBuffer(length: max(16, bits.count * 2), options: .storageModeShared)!
        bits.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            if let base = raw.baseAddress, !raw.isEmpty {
                buf.contents().copyMemory(from: base, byteCount: raw.count)
            }
        }
        return QWTensorValue(region: QWMRegion(buffer: buf, base: 0, length: buf.length), offset: 0, shape: QWTensorShape(shape, .f16))
    }

    private static func makeWeights(_ hal: QWHal, geo: QWModelGeometry, idxHeads: Int, qHeads: Int = 16) -> QWMLAAttnOperator.LayerWeights {
        let H = geo.hidden, qH = qHeads, qL = 64, kvL = 512, nopeD = 192, ropeD = 64, vD = 256, idxD = 128
        let outCols = qH * vD
        let qbRows = qH * (nopeD + ropeD) + idxHeads * idxD
        let kvbRows = qH * (nopeD + vD)
        let qbF16 = makeF16(hal, [qbRows, qL], detRand(qbRows * qL, seed: 9101, scale: 0.14))
        let kvbF16 = makeF16(hal, [kvbRows, kvL], detRand(kvbRows * kvL, seed: 9102, scale: 0.08))
        let qB = QWWeightView(blocks: qbF16, n: qbRows, k: qL, containerKind: .f16)!
        let kvB = QWWeightView(blocks: kvbF16, n: kvbRows, k: kvL, containerKind: .f16)!
        return QWMLAAttnOperator.LayerWeights(
            qANormW: makeF16(hal, [qL], detRand(qL, seed: 9103, scale: 0.3).map { 0.9 + $0 }),
            kvANormW: makeF16(hal, [kvL], detRand(kvL, seed: 9104, scale: 0.3).map { 0.9 + $0 }),
            kNormW: makeF16(hal, [idxD], detRand(idxD, seed: 9105, scale: 0.3).map { 0.9 + $0 }),
            kNormB: makeF16(hal, [idxD], [Float](repeating: 0, count: idxD)),
            wGateWeights: makeF16(hal, [idxHeads, H], detRand(idxHeads * H, seed: 9106, scale: 0.6)),
            ape: nil, qBProj: qB, kvBProj: kvB, hasOGate: true,
            oGateF16: makeF16(hal, [outCols, H], detRand(outCols * H, seed: 9107, scale: 0.2)),
            alphaQ: 0.5, alphaKV: 0.5, indexerKNormIsRMS: true, softmaxScaleOverride: 0.13086058
        )
    }

    private static func relL2(_ a: [Float], _ b: [Float]) -> Float {
        var ds: Double = 0, rs: Double = 0
        for i in 0..<a.count {
            let d = Double(a[i] - b[i])
            ds += d * d
            rs += Double(b[i]) * Double(b[i])
        }
        return Float(sqrt(ds / max(1e-30, rs)))
    }

    private static func stepForward(
        _ op: QWMLAAttnOperator,
        hal: QWHal,
        mlaW: QWMLAAttnOperator.LayerWeights,
        kv: (k: QWKVLayerView, v: QWKVLayerView),
        ln1: QWTensorValue,
        latentVals: [Float],
        pos0: Int,
        rows: Int,
        outCols: Int
    ) throws -> [Float] {
        let lp = op.region.pointer.advanced(by: op.mlaLatentScratch.offset).assumingMemoryBound(to: UInt16.self)
        for i in 0..<(rows * op.latentStride) { lp[i] = Float16(latentVals[i]).bitPattern }
        let out = makeF16(hal, [rows, outCols], [Float](repeating: 0, count: rows * outCols))
        let qStride = op.qFullStride(for: mlaW, state: op.layers[0])
        guard let (cb, enc) = hal.begin() else { XCTFail("hal.begin"); return [] }
        op.encodeLatentPrepAndPool(enc, ln1: ln1, mlaW: mlaW, kv: kv, fullAttnLayer: 0, pos0: pos0, rows: rows)
        try op.encodeMLAWeightViewH16(
            enc, x: op.qResidScratch.slice(byteOffset: 0, count: rows * op.qLoraRank, dtype: .f16),
            weight: mlaW.qBProj,
            y16: op.mlaQFullScratch.slice(byteOffset: 0, count: rows * qStride, dtype: .f16),
            rows: rows
        )
        op.encodeScoreSelectAbsorbAttendAndProjUV(
            enc, mlaW: mlaW, kv: kv, attOut: out, fullAttnLayer: 0, pos0: pos0, rows: rows, ln1: ln1
        )
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let p = out.region.pointer.assumingMemoryBound(to: UInt16.self)
        return (0..<(rows * outCols)).map { Float(Float16(bitPattern: p[$0])) }
    }

    func testExactNAXMatchesIncumbentAcrossIdxHeadsAndKVModes() throws {
        try skipUnlessNAX()
        let outCols = 16 * 256
        for idxH in [16, 32, 64] {
            let geo = try Self.makeGC4Geometry(idxHeads: idxH, idxTopK: 16, window: 4)
            let hal = try QWHal(geometry: geo)
            let mlaW = Self.makeWeights(hal, geo: geo, idxHeads: idxH)
            let preRows = 48, evalRows = 19
            let lnPre = Self.makeF16(hal, [preRows, 128], Self.detRand(preRows * 128, seed: 100 + UInt64(idxH)))
            let lnEval = Self.makeF16(hal, [evalRows, 128], Self.detRand(evalRows * 128, seed: 200 + UInt64(idxH)))

            for kvMode in [QWKVMode.f16, .q8, .q4] {
                let pBytes = QWKVCache.pageBytes(mode: kvMode, geometry: geo)
                let arena = try QWArena(
                    hal: hal, weights: 0, activations: 0,
                    kv: pBytes * 4 + QWKVCache.tableSlotBytes * 4 * QWKVCache.maxSeqs, gdnStates: 4096
                )
                let cache = try QWKVCache(hal: hal, arena: arena, layers: [0], mode: kvMode, geometry: geo)
                let opBase = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 256, maxPrefillChunk: 64, mzfMode: .off)
                let opExact = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 256, maxPrefillChunk: 64, mzfMode: .exactNAX)
                let latPre = Self.detRand(preRows * opBase.latentStride, seed: 300 + UInt64(idxH), scale: 0.9)
                let latEval = Self.detRand(evalRows * opBase.latentStride, seed: 400 + UInt64(idxH), scale: 0.9)

                let seqA = try cache.allocate(promptTokens: preRows + evalRows)
                let seqB = try cache.allocate(promptTokens: preRows + evalRows)
                _ = try Self.stepForward(opBase, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqA, layer: 0), ln1: lnPre, latentVals: latPre, pos0: 0, rows: preRows, outCols: outCols)
                _ = try Self.stepForward(opExact, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqB, layer: 0), ln1: lnPre, latentVals: latPre, pos0: 0, rows: preRows, outCols: outCols)

                let yBase = try Self.stepForward(opBase, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqA, layer: 0), ln1: lnEval, latentVals: latEval, pos0: preRows, rows: evalRows, outCols: outCols)
                let yExact = try Self.stepForward(opExact, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqB, layer: 0), ln1: lnEval, latentVals: latEval, pos0: preRows, rows: evalRows, outCols: outCols)
                let err = Self.relL2(yExact, yBase)
                XCTAssertLessThan(err, 1e-3, "Exact NAX relL2=\(err) for idxHeads=\(idxH) kv=\(kvMode)")
            }
        }
    }

    func testPolarSidecarsShrinkMemoryRoundtripStashAndBatchB4SamePosition() throws {
        try skipUnlessNAX()
        let geo = try Self.makeGC4Geometry(idxHeads: 32, idxTopK: 16, window: 4)
        let hal = try QWHal(geometry: geo)
        let mlaW = Self.makeWeights(hal, geo: geo, idxHeads: 32)
        let outCols = 16 * 256

        let opOff = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 2, maxContext: 4096, maxPrefillChunk: 32, mtpDenseOnly: true, mzfMode: .off)
        let opPolar = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 2, maxContext: 4096, maxPrefillChunk: 32, mtpDenseOnly: true, mzfMode: .polarNAX)
        XCTAssertLessThan(opPolar.region.length, opOff.region.length - 1_000_000, "Polar sidecars must shrink mla-cache buffer footprint")
        XCTAssertEqual(opPolar.indexerStateBytes(position: 100), 100 * 66 + 100 * 66 + 100 * 66)
        XCTAssertEqual(opPolar.liveSessionStashBytes(trunkPosition: 40, mtpLayerIndex: 1, mtpPosition: 12), 40 * 132 + 12 * 66)

        let pBytes = QWKVCache.pageBytes(mode: .q4, geometry: geo)
        let arena = try QWArena(
            hal: hal, weights: 0, activations: 0,
            kv: pBytes * 16 + QWKVCache.tableSlotBytes * 4 * QWKVCache.maxSeqs, gdnStates: 4096
        )
        let cache = try QWKVCache(hal: hal, arena: arena, layers: [0], mode: .q4, geometry: geo)

        // Snapshot / restore round-trip on Polar Split-SoA sidecars.
        let opSnap = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 256, maxPrefillChunk: 32, mzfMode: .zonocone)
        let seqS = try cache.allocate(promptTokens: 64)
        let kvS = try cache.layerViews(seqS, layer: 0)
        let ln32 = Self.makeF16(hal, [32, 128], Self.detRand(32 * 128, seed: 501))
        let lat32 = Self.detRand(32 * opSnap.latentStride, seed: 502, scale: 0.9)
        _ = try Self.stepForward(opSnap, hal: hal, mlaW: mlaW, kv: kvS, ln1: ln32, latentVals: lat32, pos0: 0, rows: 32, outCols: outCols)
        let snap = opSnap.captureIndexerState(position: 32)
        let ln8 = Self.makeF16(hal, [8, 128], Self.detRand(8 * 128, seed: 503))
        let lat8 = Self.detRand(8 * opSnap.latentStride, seed: 504, scale: 0.9)
        let yBefore = try Self.stepForward(opSnap, hal: hal, mlaW: mlaW, kv: kvS, ln1: ln8, latentVals: lat8, pos0: 32, rows: 8, outCols: outCols)
        XCTAssertTrue(opSnap.restoreIndexerState(snap, position: 32))
        let yAfter = try Self.stepForward(opSnap, hal: hal, mlaW: mlaW, kv: kvS, ln1: ln8, latentVals: lat8, pos0: 32, rows: 8, outCols: outCols)
        XCTAssertEqual(Self.relL2(yBefore, yAfter), 0.0, accuracy: 1e-6)

        // B=4 concurrent BatchDecode with ALL 4 slots at the EXACT SAME positions (0..24) vs serial B=1.
        let B = 4, steps = 25
        let opBat = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 128, maxPrefillChunk: 16, mzfMode: .zonocone)
        let opSer = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 128, maxPrefillChunk: 16, mzfMode: .zonocone)
        let batSess = try (0..<B).map { _ in try opBat.makeSessionState(maxContext: 128) }
        let serSess = try (0..<B).map { _ in try opSer.makeSessionState(maxContext: 128) }
        let batSeqs = try (0..<B).map { _ in try cache.allocate(promptTokens: 32) }
        let serSeqs = try (0..<B).map { _ in try cache.allocate(promptTokens: 32) }

        for pos in 0..<steps {
            let stepLn = Self.makeF16(hal, [B, 128], Self.detRand(B * 128, seed: UInt64(1000 + pos), scale: 0.7))
            let stepLat = Self.detRand(B * opBat.latentStride, seed: UInt64(2000 + pos), scale: 0.7)
            let pB = opBat.region.pointer.advanced(by: opBat.mlaLatentScratch.offset).assumingMemoryBound(to: UInt16.self)
            for i in 0..<stepLat.count { pB[i] = Float16(stepLat[i]).bitPattern }
            let outBat = Self.makeF16(hal, [B, outCols], [Float](repeating: 0, count: B * outCols))
            let slotsB = try (0..<B).map { b in
                QWMLAAttnOperator.DecodeBatchSlot(kv: try cache.layerViews(batSeqs[b], layer: 0), position: pos, state: batSess[b].layers[0])
            }
            guard let (cbB, eB) = hal.begin() else { XCTFail("hal.begin"); return }
            try opBat.encodeDecodeBatch(eB, ln1: stepLn, mlaW: mlaW, slots: slotsB, attOut: outBat)
            hal.end(cbB, eB)
            cbB.waitUntilCompleted()
            XCTAssertNil(cbB.error)

            let outSer = Self.makeF16(hal, [B, outCols], [Float](repeating: 0, count: B * outCols))
            for b in 0..<B {
                let pS = opSer.region.pointer.advanced(by: opSer.mlaLatentScratch.offset).assumingMemoryBound(to: UInt16.self)
                for c in 0..<opSer.latentStride { pS[c] = Float16(stepLat[b * opSer.latentStride + c]).bitPattern }
                let slot1 = QWMLAAttnOperator.DecodeBatchSlot(kv: try cache.layerViews(serSeqs[b], layer: 0), position: pos, state: serSess[b].layers[0])
                guard let (cb1, e1) = hal.begin() else { XCTFail("hal.begin"); return }
                try opSer.encodeDecodeBatch(
                    e1, ln1: stepLn.slice(byteOffset: b * 128 * 2, count: 128, dtype: .f16),
                    mlaW: mlaW, slots: [slot1],
                    attOut: outSer.slice(byteOffset: b * outCols * 2, count: outCols, dtype: .f16)
                )
                hal.end(cb1, e1)
                cb1.waitUntilCompleted()
                XCTAssertNil(cb1.error)
            }
            if pos == steps - 1 {
                let pBatOut = outBat.region.pointer.assumingMemoryBound(to: UInt16.self)
                let pSerOut = outSer.region.pointer.assumingMemoryBound(to: UInt16.self)
                let vB = (0..<(B * outCols)).map { Float(Float16(bitPattern: pBatOut[$0])) }
                let vS = (0..<(B * outCols)).map { Float(Float16(bitPattern: pSerOut[$0])) }
                XCTAssertLessThan(Self.relL2(vB, vS), 2e-3, "B=4 same-position Polar+ZonoCone batch vs serial parity")
            }
        }
    }

    private static func makeStructuredLatents(
        rows: Int,
        stride: Int,
        topicSeed: UInt64,
        noiseSeed: UInt64
    ) -> [Float] {
        let topic = detRand(stride, seed: topicSeed, scale: 0.65)
        let noise = detRand(rows * stride, seed: noiseSeed, scale: 0.45)
        var out = [Float](repeating: 0, count: rows * stride)
        for r in 0..<rows {
            for c in 0..<stride {
                out[r * stride + c] = topic[c] + noise[r * stride + c]
            }
        }
        return out
    }

    func testBipolarZonoCone8OperatorNormCertificateZeroViolations() throws {
        try skipUnlessNAX()
        let invSqrtD: Float = 0.08838834764831844
        for idxH in [16, 32, 64] {
            let geo = try Self.makeGC4Geometry(idxHeads: idxH, idxTopK: 16, window: 4)
            let hal = try QWHal(geometry: geo)
            let op = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 128, maxPrefillChunk: 16, mzfMode: .zonocone)
            guard let prepPSO = op.mzfPipelines.zonoPrep else { XCTFail("missing zonoPrep"); return }
            let qCh = 16 * (192 + 64)
            let qFullStride = qCh + idxH * 128
            let T = 8, nKeys = 96
            let qVals = Self.detRand(T * qFullStride, seed: 7100 + UInt64(idxH), scale: 0.9)
            let wVals = Self.detRand(T * idxH, seed: 7200 + UInt64(idxH), scale: 1.1)
            let kVals = Self.detRand(nKeys * 128, seed: 7300 + UInt64(idxH), scale: 1.0)
            let qBuf = Self.makeF16(hal, [T, qFullStride], qVals)
            let wBuf = hal.device.makeBuffer(length: T * idxH * 4, options: .storageModeShared)!
            wVals.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                wBuf.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count)
            }
            var zp = QWMLAAttnOperator.MZFZonoPrepParams(
                T: UInt32(T), idxHeads: UInt32(idxH), idxDim: 128,
                qChannels: UInt32(qCh), qFullStride: UInt32(qFullStride)
            )
            guard let (cb, enc) = hal.begin() else { XCTFail("hal.begin"); return }
            enc.setComputePipelineState(prepPSO)
            qBuf.bind(enc, index: 0)
            enc.setBuffer(wBuf, offset: 0, index: 1)
            op.mzfScratch.zonoQ.bind(enc, index: 2)
            op.mzfScratch.zonoW.bind(enc, index: 3)
            enc.setBytes(&zp, length: MemoryLayout<QWMLAAttnOperator.MZFZonoPrepParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: T, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            hal.end(cb, enc)
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)

            let zQPtr = op.region.pointer.advanced(by: op.mzfScratch.zonoQ.offset).assumingMemoryBound(to: UInt16.self)
            let zWPtr = op.region.pointer.advanced(by: op.mzfScratch.zonoW.offset).assumingMemoryBound(to: Float.self)
            for t in 0..<T {
                var axes = [[Float]](repeating: [Float](repeating: 0, count: 128), count: 8)
                var cw = [Float](repeating: 0, count: 8)
                for c in 0..<8 {
                    cw[c] = zWPtr[t * 8 + c]
                    for d in 0..<128 { axes[c][d] = Float(Float16(bitPattern: zQPtr[(t * 8 + c) * 128 + d])) }
                }
                // Frobenius norm upper-bounds operator norm ||G_t||_op <= ||G_t||_F on stored FP16 cone axes.
                var gFrobSq: Float = 0
                for h in 0..<idxH {
                    let w = wVals[t * idxH + h] * invSqrtD
                    let cRange = (w >= 0) ? (0..<4) : (4..<7)
                    var bestDot: Float = -1e30
                    var bestC = cRange.lowerBound
                    for c in cRange {
                        var dv: Float = 0
                        for d in 0..<128 { dv += Float(Float16(qVals[t * qFullStride + qCh + h * 128 + d])) * axes[c][d] }
                        if dv > bestDot { bestDot = dv; bestC = c }
                    }
                    let beta = max(0, bestDot)
                    for d in 0..<128 {
                        let qhd = Float(Float16(qVals[t * qFullStride + qCh + h * 128 + d]))
                        let gr = w * (qhd - beta * axes[bestC][d])
                        gFrobSq += gr * gr
                    }
                }
                let certCoeff = 0.5 * sqrt(Float(idxH) * gFrobSq) + 2e-3
                for j in 0..<nKeys {
                    var kNormSq: Float = 0, exact: Float = 0, approx: Float = 0
                    for d in 0..<128 { let kv = kVals[j * 128 + d]; kNormSq += kv * kv }
                    for h in 0..<idxH {
                        var dv: Float = 0
                        for d in 0..<128 { dv += Float(Float16(qVals[t * qFullStride + qCh + h * 128 + d])) * kVals[j * 128 + d] }
                        if dv > 0 { exact += wVals[t * idxH + h] * invSqrtD * dv }
                    }
                    for c in 0..<7 {
                        var dv: Float = 0
                        for d in 0..<128 { dv += axes[c][d] * kVals[j * 128 + d] }
                        if dv > 0 { approx += cw[c] * dv }
                    }
                    var gDot: Float = 0
                    for d in 0..<128 { gDot += axes[7][d] * kVals[j * 128 + d] }
                    approx += cw[7] * gDot
                    XCTAssertLessThanOrEqual(abs(exact - approx), certCoeff * sqrt(kNormSq))
                }
            }
        }
    }

    func testPage256FMSA2ReducesSparseErrorVsFullDenseAndClampsOnRollback() throws {
        try skipUnlessNAX()
        let geoDense = try Self.makeGC4Geometry(idxHeads: 64, idxTopK: 64, window: 0)
        let geo = try Self.makeGC4Geometry(idxHeads: 64, idxTopK: 64, window: 16)
        let hal = try QWHal(geometry: geo)
        let mlaW = Self.makeWeights(hal, geo: geo, idxHeads: 64)
        let outCols = 16 * 256
        let pBytes = QWKVCache.pageBytes(mode: .q4, geometry: geo)
        let arena = try QWArena(
            hal: hal, weights: 0, activations: 0,
            kv: pBytes * 24 + QWKVCache.tableSlotBytes * 8 * QWKVCache.maxSeqs, gdnStates: 4096
        )
        let cache = try QWKVCache(hal: hal, arena: arena, layers: [0], mode: .q4, geometry: geo)

        let opDense = try QWMLAAttnOperator(hal: hal, geometry: geoDense, numAttnLayers: 1, maxContext: 1024, maxPrefillChunk: 64, denseOnly: true, mzfMode: .off)
        let opStd = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 1024, maxPrefillChunk: 64, mzfMode: .off)
        let opZono = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 1024, maxPrefillChunk: 64, mzfMode: .zonocone)
        let opFull = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 1024, maxPrefillChunk: 64, mzfMode: .full)

        let seqD = try cache.allocate(promptTokens: 600)
        let seqS = try cache.allocate(promptTokens: 600)
        let seqZ = try cache.allocate(promptTokens: 600)
        let seqF = try cache.allocate(promptTokens: 600)

        // Prefill 512 tokens (2 completed 256-token pages with realistic page-topic drift) in 64-token chunks.
        for chunk in 0..<8 {
            let pos0 = chunk * 64
            let ln = Self.makeF16(hal, [64, 128], Self.detRand(64 * 128, seed: UInt64(3100 + chunk), scale: 0.75))
            let latFull = Self.makeStructuredLatents(
                rows: 64, stride: opStd.latentStride,
                topicSeed: UInt64(3900 + (chunk / 4)), noiseSeed: UInt64(3200 + chunk)
            )
            var latDense = [Float](repeating: 0, count: 64 * opDense.latentStride)
            for t in 0..<64 {
                for c in 0..<opDense.latentStride { latDense[t * opDense.latentStride + c] = latFull[t * opStd.latentStride + c] }
            }
            _ = try Self.stepForward(opDense, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqD, layer: 0), ln1: ln, latentVals: latDense, pos0: pos0, rows: 64, outCols: outCols)
            _ = try Self.stepForward(opStd, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqS, layer: 0), ln1: ln, latentVals: latFull, pos0: pos0, rows: 64, outCols: outCols)
            _ = try Self.stepForward(opZono, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqZ, layer: 0), ln1: ln, latentVals: latFull, pos0: pos0, rows: 64, outCols: outCols)
            _ = try Self.stepForward(opFull, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqF, layer: 0), ln1: ln, latentVals: latFull, pos0: pos0, rows: 64, outCols: outCols)
        }
        XCTAssertEqual(opFull.layers[0].multipoleState?.builtPages, 2)

        // Verify BOTH prefill (rows = 20 >= 16 -> NAX H16) AND decode/verify (rows = 4 <= 15 -> Split-K combine)!
        var curPos = 512
        for evalRows in [20, 4] {
            let lnE = Self.makeF16(hal, [evalRows, 128], Self.detRand(evalRows * 128, seed: UInt64(3500 + evalRows), scale: 0.75))
            let latE = Self.makeStructuredLatents(
                rows: evalRows, stride: opStd.latentStride,
                topicSeed: 3902, noiseSeed: UInt64(3600 + evalRows)
            )
            var latED = [Float](repeating: 0, count: evalRows * opDense.latentStride)
            for t in 0..<evalRows {
                for c in 0..<opDense.latentStride { latED[t * opDense.latentStride + c] = latE[t * opStd.latentStride + c] }
            }
            let yDense = try Self.stepForward(opDense, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqD, layer: 0), ln1: lnE, latentVals: latED, pos0: curPos, rows: evalRows, outCols: outCols)
            let yStd = try Self.stepForward(opStd, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqS, layer: 0), ln1: lnE, latentVals: latE, pos0: curPos, rows: evalRows, outCols: outCols)
            let yZono = try Self.stepForward(opZono, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqZ, layer: 0), ln1: lnE, latentVals: latE, pos0: curPos, rows: evalRows, outCols: outCols)
            let yFull = try Self.stepForward(opFull, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqF, layer: 0), ln1: lnE, latentVals: latE, pos0: curPos, rows: evalRows, outCols: outCols)
            let errStd = Self.relL2(yStd, yDense)
            let errZono = Self.relL2(yZono, yDense)
            let errFull = Self.relL2(yFull, yDense)
            XCTAssertLessThan(errFull, errZono, "Tweedie-Dipole FMSA-2 (rows=\(evalRows)) err=\(errFull) must beat ZonoCone Top-K err=\(errZono)")
            XCTAssertLessThan(errFull, errStd, "MZF-Full (rows=\(evalRows)) err=\(errFull) must beat uncompressed 64-head Top-K err=\(errStd) vs full Dense")
            curPos += evalRows
        }

        // Speculative rollback across a 256-token page boundary clamps multipole watermarks cleanly.
        opFull.truncatePosition(250)
        XCTAssertEqual(opFull.layers[0].multipoleState?.builtPages, 0)
        opFull.resetCoarseWatermarks()
        XCTAssertEqual(opFull.layers[0].multipoleState?.builtPages, 0)
    }

    func testBatchDecodeFMSA2With128QHeadsAtPos260MatchesSerial() throws {
        try skipUnlessNAX()
        let qH = 128, B = 3, preToks = 260, outCols = qH * 256
        let geo = try Self.makeGC4Geometry(qHeads: qH, idxHeads: 32, idxTopK: 32, window: 8)
        let hal = try QWHal(geometry: geo)
        let mlaW = Self.makeWeights(hal, geo: geo, idxHeads: 32, qHeads: qH)
        let pBytes = QWKVCache.pageBytes(mode: .q4, geometry: geo)
        let arena = try QWArena(
            hal: hal, weights: 0, activations: 0,
            kv: pBytes * 16 + QWKVCache.tableSlotBytes * 8 * QWKVCache.maxSeqs, gdnStates: 4096
        )
        let cache = try QWKVCache(hal: hal, arena: arena, layers: [0], mode: .q4, geometry: geo)
        let opBat = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 512, maxPrefillChunk: 64, mzfMode: .full)
        let opSer = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 512, maxPrefillChunk: 64, mzfMode: .full)
        let batSess = try (0..<B).map { _ in try opBat.makeSessionState(maxContext: 512) }
        let serSess = try (0..<B).map { _ in try opSer.makeSessionState(maxContext: 512) }
        let batSeqs = try (0..<B).map { _ in try cache.allocate(promptTokens: 300) }
        let serSeqs = try (0..<B).map { _ in try cache.allocate(promptTokens: 300) }

        for b in 0..<B {
            for chunk in 0..<(preToks / 65) {
                let pos0 = chunk * 65
                let ln = Self.makeF16(hal, [65, 128], Self.detRand(65 * 128, seed: UInt64(8100 + b * 10 + chunk)))
                let lat = Self.makeStructuredLatents(rows: 65, stride: opBat.latentStride, topicSeed: UInt64(8500 + b), noiseSeed: UInt64(8600 + b * 10 + chunk))
                for (op, sess, seq) in [(opBat, batSess[b], batSeqs[b]), (opSer, serSess[b], serSeqs[b])] {
                    for r in 0..<65 {
                        let pL = op.region.pointer.advanced(by: op.mlaLatentScratch.offset).assumingMemoryBound(to: UInt16.self)
                        for c in 0..<op.latentStride { pL[c] = Float16(lat[r * op.latentStride + c]).bitPattern }
                        let out1 = Self.makeF16(hal, [1, outCols], [Float](repeating: 0, count: outCols))
                        let slot = QWMLAAttnOperator.DecodeBatchSlot(kv: try cache.layerViews(seq, layer: 0), position: pos0 + r, state: sess.layers[0])
                        guard let (cb, enc) = hal.begin() else { XCTFail("hal.begin"); return }
                        try op.encodeDecodeBatch(enc, ln1: ln.slice(byteOffset: r * 128 * 2, count: 128, dtype: .f16), mlaW: mlaW, slots: [slot], attOut: out1)
                        hal.end(cb, enc)
                        cb.waitUntilCompleted()
                        XCTAssertNil(cb.error)
                    }
                }
            }
            XCTAssertEqual(batSess[b].layers[0].multipoleState?.builtPages, 1)
        }

        let stepLn = Self.makeF16(hal, [B, 128], Self.detRand(B * 128, seed: 8901))
        let stepLat = Self.detRand(B * opBat.latentStride, seed: 8902, scale: 0.75)
        let pB = opBat.region.pointer.advanced(by: opBat.mlaLatentScratch.offset).assumingMemoryBound(to: UInt16.self)
        for i in 0..<stepLat.count { pB[i] = Float16(stepLat[i]).bitPattern }
        let outBat = Self.makeF16(hal, [B, outCols], [Float](repeating: 0, count: B * outCols))
        let slotsB = try (0..<B).map { b in
            QWMLAAttnOperator.DecodeBatchSlot(kv: try cache.layerViews(batSeqs[b], layer: 0), position: preToks, state: batSess[b].layers[0])
        }
        guard let (cbB, eB) = hal.begin() else { XCTFail("hal.begin"); return }
        try opBat.encodeDecodeBatch(eB, ln1: stepLn, mlaW: mlaW, slots: slotsB, attOut: outBat)
        hal.end(cbB, eB)
        cbB.waitUntilCompleted()
        XCTAssertNil(cbB.error)

        let outSer = Self.makeF16(hal, [B, outCols], [Float](repeating: 0, count: B * outCols))
        for b in 0..<B {
            let pS = opSer.region.pointer.advanced(by: opSer.mlaLatentScratch.offset).assumingMemoryBound(to: UInt16.self)
            for c in 0..<opSer.latentStride { pS[c] = Float16(stepLat[b * opSer.latentStride + c]).bitPattern }
            let slot1 = QWMLAAttnOperator.DecodeBatchSlot(kv: try cache.layerViews(serSeqs[b], layer: 0), position: preToks, state: serSess[b].layers[0])
            guard let (cb1, e1) = hal.begin() else { XCTFail("hal.begin"); return }
            try opSer.encodeDecodeBatch(e1, ln1: stepLn.slice(byteOffset: b * 128 * 2, count: 128, dtype: .f16), mlaW: mlaW, slots: [slot1], attOut: outSer.slice(byteOffset: b * outCols * 2, count: outCols, dtype: .f16))
            hal.end(cb1, e1)
            cb1.waitUntilCompleted()
            XCTAssertNil(cb1.error)
        }
        let pBO = outBat.region.pointer.assumingMemoryBound(to: UInt16.self)
        let pSO = outSer.region.pointer.assumingMemoryBound(to: UInt16.self)
        let vB = (0..<(B * outCols)).map { Float(Float16(bitPattern: pBO[$0])) }
        let vS = (0..<(B * outCols)).map { Float(Float16(bitPattern: pSO[$0])) }
        XCTAssertLessThan(Self.relL2(vB, vS), 1e-4, "128-head B=3 BatchDecode FMSA-2 parity failed")
    }

    func testPolarLM4EmeansCoarseClusteringAndCandidateScoringParity() throws {
        try skipUnlessNAX()
        let geo = try Self.makeGC4Geometry(idxHeads: 32, idxTopK: 64, window: 32)
        let hal = try QWHal(geometry: geo)
        let mlaW = Self.makeWeights(hal, geo: geo, idxHeads: 32)
        let opCoarse = try QWMLAAttnOperator(
            hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 16_384, maxPrefillChunk: 256,
            lsaConfig: QWLSAConfig(mode: .auto), mzfMode: .full
        )
        let opFlat = try QWMLAAttnOperator(
            hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 16_384, maxPrefillChunk: 256,
            lsaConfig: QWLSAConfig(mode: .off), mzfMode: .full, emeansCoarseOverride: false
        )
        XCTAssertTrue(opCoarse.emeansCoarseEnabled)
        XCTAssertNotNil(opCoarse.layers[0].coarseCSR)
        let pBytes = QWKVCache.pageBytes(mode: .q4, geometry: geo)
        let kvBytes = pBytes * 96 + QWKVCache.tableSlotBytes * 96 * QWKVCache.maxSeqs
        let arenaC = try QWArena(hal: hal, weights: 0, activations: 0, kv: kvBytes, gdnStates: 4096)
        let arenaF = try QWArena(hal: hal, weights: 0, activations: 0, kv: kvBytes, gdnStates: 4096)
        let cacheC = try QWKVCache(hal: hal, arena: arenaC, layers: [0], mode: .q4, geometry: geo)
        let cacheF = try QWKVCache(hal: hal, arena: arenaF, layers: [0], mode: .q4, geometry: geo)
        let chunk = 256, chunks = 37, total = chunk * chunks, outCols = 16 * 256
        let seqC = try cacheC.allocate(promptTokens: total)
        let seqF = try cacheF.allocate(promptTokens: total)
        var lastC: [Float] = [], lastF: [Float] = []
        for cIdx in 0..<chunks {
            let pos0 = cIdx * chunk
            let ln = Self.makeF16(hal, [chunk, 128], Self.detRand(chunk * 128, seed: UInt64(9100 + cIdx)))
            let lat = Self.makeStructuredLatents(rows: chunk, stride: opCoarse.latentStride, topicSeed: UInt64(300 + (cIdx % 4)), noiseSeed: UInt64(9500 + cIdx))
            let kvC = try cacheC.layerViews(seqC, layer: 0)
            let kvF = try cacheF.layerViews(seqF, layer: 0)
            let vC = try Self.stepForward(opCoarse, hal: hal, mlaW: mlaW, kv: kvC, ln1: ln, latentVals: lat, pos0: pos0, rows: chunk, outCols: outCols)
            let vF = try Self.stepForward(opFlat, hal: hal, mlaW: mlaW, kv: kvF, ln1: ln, latentVals: lat, pos0: pos0, rows: chunk, outCols: outCols)
            if cIdx == chunks - 1 {
                lastC = vC
                lastF = vF
            }
        }
        XCTAssertLessThan(Self.relL2(lastC, lastF), 6e-2, "Polar-LM4 e-means coarse vs flat MZF-Full parity failed")
    }

    func testTier1AZonoConePrefillCrossoverAndLazyEmeansWatermark() throws {
        try skipUnlessNAX()
        let geo = try Self.makeGC4Geometry(idxHeads: 32, idxTopK: 64, window: 32)
        let hal = try QWHal(geometry: geo)
        let mlaW = Self.makeWeights(hal, geo: geo, idxHeads: 32)
        let multiLayerCount = max(25, hal.caps.slcBudgetBytes / (15_000 * 66) + 1)
        let opCoarse = try QWMLAAttnOperator(
            hal: hal, geometry: geo, numAttnLayers: multiLayerCount, maxContext: 20_480, maxPrefillChunk: 256,
            lsaConfig: QWLSAConfig(mode: .auto), mzfMode: .full
        )
        XCTAssertEqual(opCoarse.slcFlatScanMaxPools, 16_384)
        let opFlat = try QWMLAAttnOperator(
            hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 20_480, maxPrefillChunk: 256,
            lsaConfig: QWLSAConfig(mode: .off), mzfMode: .full, emeansCoarseOverride: false
        )
        let pBytes = QWKVCache.pageBytes(mode: .q4, geometry: geo)
        let kvBytes = pBytes * 128 + QWKVCache.tableSlotBytes * 128 * QWKVCache.maxSeqs
        let arenaC = try QWArena(hal: hal, weights: 0, activations: 0, kv: kvBytes, gdnStates: 4096)
        let arenaF = try QWArena(hal: hal, weights: 0, activations: 0, kv: kvBytes, gdnStates: 4096)
        let cacheC = try QWKVCache(hal: hal, arena: arenaC, layers: [0], mode: .q4, geometry: geo)
        let cacheF = try QWKVCache(hal: hal, arena: arenaF, layers: [0], mode: .q4, geometry: geo)
        let chunk = 256, chunks = 65, total = chunk * chunks, outCols = 16 * 256
        let seqC = try cacheC.allocate(promptTokens: total + 4)
        let seqF = try cacheF.allocate(promptTokens: total + 4)
        for cIdx in 0..<chunks {
            let pos0 = cIdx * chunk
            let ln = Self.makeF16(hal, [chunk, 128], Self.detRand(chunk * 128, seed: UInt64(19100 + cIdx)))
            let lat = Self.makeStructuredLatents(rows: chunk, stride: opCoarse.latentStride, topicSeed: UInt64(400 + (cIdx % 4)), noiseSeed: UInt64(19500 + cIdx))
            let kvC = try cacheC.layerViews(seqC, layer: 0)
            let kvF = try cacheF.layerViews(seqF, layer: 0)
            _ = try Self.stepForward(opCoarse, hal: hal, mlaW: mlaW, kv: kvC, ln1: ln, latentVals: lat, pos0: pos0, rows: chunk, outCols: outCols)
            _ = try Self.stepForward(opFlat, hal: hal, mlaW: mlaW, kv: kvF, ln1: ln, latentVals: lat, pos0: pos0, rows: chunk, outCols: outCols)
        }
        // T=256 prefill at 16,640 tokens (in [12,288, 53,248)) stays on ZonoCone-8 NAX with 0 eager e-means clustering.
        XCTAssertEqual(opCoarse.coarsePipeline?.watermarks[0], 0)
        // T=1 decode at pos=16,640 triggers lazy Polar-LM4 e-means catchup (16 macros) and matches flat MZF-Full.
        let ln1 = Self.makeF16(hal, [1, 128], Self.detRand(128, seed: 29999))
        let lat1 = Self.makeStructuredLatents(rows: 1, stride: opCoarse.latentStride, topicSeed: 401, noiseSeed: 29998)
        let dC = try Self.stepForward(opCoarse, hal: hal, mlaW: mlaW, kv: try cacheC.layerViews(seqC, layer: 0), ln1: ln1, latentVals: lat1, pos0: total, rows: 1, outCols: outCols)
        let dF = try Self.stepForward(opFlat, hal: hal, mlaW: mlaW, kv: try cacheF.layerViews(seqF, layer: 0), ln1: ln1, latentVals: lat1, pos0: total, rows: 1, outCols: outCols)
        XCTAssertEqual(opCoarse.coarsePipeline?.watermarks[0], 16)
        XCTAssertLessThan(Self.relL2(dC, dF), 6e-2, "Lazy Polar-LM4 e-means decode catchup parity failed")
        // Speculative rollback clamps watermark and re-catches up cleanly on next decode.
        opCoarse.truncatePosition(8_192)
        XCTAssertEqual(opCoarse.coarsePipeline?.watermarks[0], 8)
        let dC2 = try Self.stepForward(opCoarse, hal: hal, mlaW: mlaW, kv: try cacheC.layerViews(seqC, layer: 0), ln1: ln1, latentVals: lat1, pos0: total, rows: 1, outCols: outCols)
        XCTAssertEqual(opCoarse.coarsePipeline?.watermarks[0], 16)
        XCTAssertLessThan(Self.relL2(dC2, dC), 1e-4, "Rollback re-catchup must reproduce identical decode output")
    }

    func testAutoModeResolvesToZonoConeAtNativeBudgetAndFullAtSubBudget() throws {
        try skipUnlessNAX()
        let geo = try Self.makeGC4Geometry(idxHeads: 32, idxTopK: 1024, window: 32)
        let hal = try QWHal(geometry: geo)
        let opNative = try QWMLAAttnOperator(
            hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 16_384, maxPrefillChunk: 256,
            lsaConfig: QWLSAConfig(mode: .auto), mzfMode: .auto
        )
        XCTAssertEqual(opNative.mzfMode, .polarNAX, "Native-budget MLA-DSA .auto must resolve to .polarNAX (with internal Apple10 ZonoCone-8 prefill, skipping FMSA-2)")
        let sess = try opNative.makeSessionState(maxContext: 16_384)
        XCTAssertNotNil(sess.layers[0].coarseCSR, "BatchDecode SessionState allocates per-session coarseCSR for B=2..8 e-means")

        let opSub = try QWMLAAttnOperator(
            hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 16_384, maxPrefillChunk: 256,
            lsaConfig: QWLSAConfig(mode: .auto, budget: 512), mzfMode: .auto
        )
        XCTAssertEqual(opSub.mzfMode, .full, "Sub-budget MLA-DSA .auto must resolve to .full (enable FMSA-2 recovery)")
    }

    func testExactNAXBM8VerifyRows5AndSingleRow4SGParity() throws {
        try skipUnlessNAX()
        let outCols = 16 * 256
        for idxH in [32, 64] {
            let geo = try Self.makeGC4Geometry(idxHeads: idxH, idxTopK: 16, window: 4)
            let hal = try QWHal(geometry: geo)
            let mlaW = Self.makeWeights(hal, geo: geo, idxHeads: idxH)
            let preRows = 64
            let pBytes = QWKVCache.pageBytes(mode: .q4, geometry: geo)
            let arena = try QWArena(
                hal: hal, weights: 0, activations: 0,
                kv: pBytes * 8 + QWKVCache.tableSlotBytes * 8 * QWKVCache.maxSeqs, gdnStates: 4096
            )
            let cache = try QWKVCache(hal: hal, arena: arena, layers: [0], mode: .q4, geometry: geo)
            let opBase = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 256, maxPrefillChunk: 64, mzfMode: .off)
            let opExact = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 256, maxPrefillChunk: 64, mzfMode: .exactNAX)
            let lnPre = Self.makeF16(hal, [preRows, 128], Self.detRand(preRows * 128, seed: 7100 + UInt64(idxH)))
            let latPre = Self.detRand(preRows * opBase.latentStride, seed: 7200 + UInt64(idxH), scale: 0.9)
            for evalRows in [1, 5] {
                let seqA = try cache.allocate(promptTokens: preRows + evalRows)
                let seqB = try cache.allocate(promptTokens: preRows + evalRows)
                _ = try Self.stepForward(opBase, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqA, layer: 0), ln1: lnPre, latentVals: latPre, pos0: 0, rows: preRows, outCols: outCols)
                _ = try Self.stepForward(opExact, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqB, layer: 0), ln1: lnPre, latentVals: latPre, pos0: 0, rows: preRows, outCols: outCols)
                let lnE = Self.makeF16(hal, [evalRows, 128], Self.detRand(evalRows * 128, seed: 7300 + UInt64(idxH + evalRows)))
                let latE = Self.detRand(evalRows * opBase.latentStride, seed: 7400 + UInt64(idxH + evalRows), scale: 0.9)
                let yBase = try Self.stepForward(opBase, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqA, layer: 0), ln1: lnE, latentVals: latE, pos0: preRows, rows: evalRows, outCols: outCols)
                let yExact = try Self.stepForward(opExact, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqB, layer: 0), ln1: lnE, latentVals: latE, pos0: preRows, rows: evalRows, outCols: outCols)
                let err = Self.relL2(yExact, yBase)
                XCTAssertLessThan(err, 1e-3, "BM=8/4-SG NAX mismatch relL2=\(err) idxH=\(idxH) rows=\(evalRows)")
            }
        }
    }

    func testPolarAndZonoConeParityWhenModelDisablesFastHadamard() throws {
        try skipUnlessNAX()
        let outCols = 16 * 256
        let geo = try Self.makeGC4Geometry(idxHeads: 32, idxTopK: 16, window: 4, useFastHadamard: false)
        let hal = try QWHal(geometry: geo)
        let mlaW = Self.makeWeights(hal, geo: geo, idxHeads: 32)
        let preRows = 64, evalRows = 16
        let pBytes = QWKVCache.pageBytes(mode: .q4, geometry: geo)
        let arena = try QWArena(
            hal: hal, weights: 0, activations: 0,
            kv: pBytes * 8 + QWKVCache.tableSlotBytes * 8 * QWKVCache.maxSeqs, gdnStates: 4096
        )
        let cache = try QWKVCache(hal: hal, arena: arena, layers: [0], mode: .q4, geometry: geo)
        let opOff = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 256, maxPrefillChunk: 64, mzfMode: .off)
        let opZono = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 256, maxPrefillChunk: 64, mzfMode: .zonocone)
        let lnPre = Self.makeF16(hal, [preRows, 128], Self.detRand(preRows * 128, seed: 8101))
        let latPre = Self.detRand(preRows * opOff.latentStride, seed: 8102, scale: 0.9)
        let lnE = Self.makeF16(hal, [evalRows, 128], Self.detRand(evalRows * 128, seed: 8103))
        let latE = Self.detRand(evalRows * opOff.latentStride, seed: 8104, scale: 0.9)
        let seqA = try cache.allocate(promptTokens: preRows + evalRows)
        let seqB = try cache.allocate(promptTokens: preRows + evalRows)
        _ = try Self.stepForward(opOff, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqA, layer: 0), ln1: lnPre, latentVals: latPre, pos0: 0, rows: preRows, outCols: outCols)
        _ = try Self.stepForward(opZono, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqB, layer: 0), ln1: lnPre, latentVals: latPre, pos0: 0, rows: preRows, outCols: outCols)
        let yOff = try Self.stepForward(opOff, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqA, layer: 0), ln1: lnE, latentVals: latE, pos0: preRows, rows: evalRows, outCols: outCols)
        let yZono = try Self.stepForward(opZono, hal: hal, mlaW: mlaW, kv: try cache.layerViews(seqB, layer: 0), ln1: lnE, latentVals: latE, pos0: preRows, rows: evalRows, outCols: outCols)
        let err = Self.relL2(yZono, yOff)
        XCTAssertLessThan(err, 5e-2, "use_fast_hadamard=false Polar/ZonoCone Q/K Hadamard symmetry failed: relL2=\(err)")
    }
}
