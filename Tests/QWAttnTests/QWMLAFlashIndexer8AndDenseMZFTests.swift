// QWMLAFlashIndexer8AndDenseMZFTests.swift — Verification of BLK-1 (8-head FlashIndexer
// Polar-LM4 NAX/MMA & e-means without 256B OOB overread, T=1..32), BLK-2 (SLC-calibrated
// flat-scan crossover), BLK-3 (batched H16 external oGateProj), and Wave D #3 (non-indexed
// Decoupled-RoPE Dense MLA INT8 Polar k_pe parity & zero post-freeze PSO misses).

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

final class QWMLAFlashIndexer8AndDenseMZFTests: XCTestCase {
    private func skipUnlessMMA() throws {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true"
                || QWDeviceCaps.current?.supportsSimdgroupMMA != true,
            "Requires Apple Silicon simdgroup MMA"
        )
    }

    private static func makeDSAGeometry(idxHeads: Int = 64, idxTopK: Int = 16, window: Int = 4) throws -> QWModelGeometry {
        let cfg = """
        {
          "architectures": ["Ernie5_5_MoeForCausalLM"], "model_type": "ernie5_5_moe",
          "vocab_size": 1024, "hidden_size": 128, "intermediate_size": 128,
          "num_hidden_layers": 2, "max_position_embeddings": 131072, "rms_norm_eps": 1e-6,
          "num_attention_heads": 16, "num_key_value_heads": 1, "head_dim": 512,
          "compress_ratios": [4, -2], "default_compress_ratio": 4,
          "q_lora_rank": 128, "kv_lora_rank": 512,
          "compress_qk_nope_head_dim": 448, "compress_qk_rope_head_dim": 64, "compress_v_head_dim": 512,
          "o_groups": 2, "o_lora_rank": 128, "sliding_window": \(window),
          "compress_rope_theta": 160000.0, "hca_rope_type": "yarn",
          "rope_theta": 80000.0, "rotary_percent": 1.0, "rope_interleave": true,
          "hybrid_mla_attention": "mqa_dsa", "hybrid_mla_num_attention_heads": 16,
          "hybrid_mla_num_key_value_heads": 16, "hybrid_mla_q_lora_rank": 64,
          "hybrid_mla_kv_lora_rank": 512, "hybrid_mla_qk_nope_head_dim": 192,
          "hybrid_mla_qk_rope_head_dim": 64, "hybrid_mla_v_head_dim": 256,
          "mqa_split_kv_b_proj": true, "index_n_heads": \(idxHeads), "index_head_dim": 128,
          "index_topk": \(idxTopK), "use_fast_hadamard": true, "use_vha_attention": false,
          "add_full_attention_sink_bias": false, "use_gated_attn": true, "use_attn_merger": false,
          "gated_attn_use_q_lora": false, "eos_token_id": 2
        }
        """.data(using: .utf8)!
        return QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: cfg))
    }

    private static let lm4LUT: [Float] = [
        -2.7324, -2.0684, -1.6182, -1.2559,
        -0.9424, -0.6567, -0.3879, -0.1284,
         0.1284,  0.3879,  0.6567,  0.9424,
         1.2559,  1.6182,  2.0684,  2.7324,
    ]

    private static func makeDenseDirectQMLAGeometry() throws -> QWModelGeometry {
        let cfg = """
        {
          "architectures": ["BailingMoeV3ForCausalLM"], "model_type": "bailing_moe_v3",
          "vocab_size": 1024, "hidden_size": 128, "intermediate_size": 128,
          "moe_intermediate_size": 64, "num_experts": 4, "num_experts_per_tok": 2,
          "num_shared_experts": 1, "first_k_dense_replace": 0,
          "num_hidden_layers": 2, "full_attention_interval": 2,
          "layer_types": ["linear_attention", "full_attention"],
          "linear_num_key_heads": 4, "linear_num_value_heads": 4,
          "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
          "max_position_embeddings": 65536, "rms_norm_eps": 1e-6,
          "num_attention_heads": 16, "num_key_value_heads": 16,
          "q_lora_rank": null, "kv_lora_rank": 512,
          "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
          "rope_theta": 10000.0, "eos_token_id": 2
        }
        """.data(using: .utf8)!
        return QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: cfg))
    }

    private static func makeF16Buf(_ hal: QWHal, _ vals: [Float]) -> QWTensorValue {
        let bits = vals.map { Float16($0).bitPattern }
        let buf = hal.device.makeBuffer(length: max(64, bits.count * 2), options: .storageModeShared)!
        bits.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            if let base = raw.baseAddress, !raw.isEmpty { buf.contents().copyMemory(from: base, byteCount: raw.count) }
        }
        return QWTensorValue(region: QWMRegion(buffer: buf, base: 0, length: buf.length), offset: 0, shape: QWTensorShape([bits.count], .f16))
    }

    private static func makeF32Buf(_ hal: QWHal, _ vals: [Float]) -> QWTensorValue {
        let buf = hal.device.makeBuffer(length: max(64, vals.count * 4), options: .storageModeShared)!
        vals.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            if let base = raw.baseAddress, !raw.isEmpty { buf.contents().copyMemory(from: base, byteCount: raw.count) }
        }
        return QWTensorValue(region: QWMRegion(buffer: buf, base: 0, length: buf.length), offset: 0, shape: QWTensorShape([vals.count], .f32))
    }

    private static func detVals(_ n: Int, seed: UInt64, scale: Float = 0.6) -> [Float] {
        var s = seed
        return (0..<n).map { _ in
            s = s &* 6364136223846793005 &+ 1442695040888963407
            return (Float(Int32(truncatingIfNeeded: s >> 33)) / Float(Int32.max)) * scale
        }
    }

    func testFlashIndexer8PolarLM4PrefillDecodeVerifyAndOOBGuard() throws {
        try skipUnlessMMA()
        let geo = try Self.makeDSAGeometry(idxHeads: 64, idxTopK: 16, window: 4)
        let hal = try QWHal(geometry: geo)
        let specs = QWMLAAttnOperator.requiredPipelineSpecs(halCaps: hal.caps, isDSA: true, hasIndexer: true, hasSub2SHVQ: false)
        _ = try hal.prewarm(specs: specs)
        hal.freezePipelines()

        let modeUnderTest: QWMZFMode = hal.caps.isMetal4TensorCapable ? .zonocone : .polarNAX
        let opOff = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 128, maxPrefillChunk: 32, hasSub2KVBL: false, mzfMode: .off)
        let opPolar = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 128, maxPrefillChunk: 32, hasSub2KVBL: false, mzfMode: modeUnderTest)
        opOff.flashIndexerEnabled = true
        opPolar.flashIndexerEnabled = true

        // Poison trailing nibble plane bytes beyond valid 64 rows * 64 B so any 256B FP16 OOB read sees NaN/huge values.
        let lsPol = opPolar.layers[0]
        let poisonStart = lsPol.pooledKeys.offset + 64 * 64
        let poisonLen = max(0, lsPol.pooledPolarRmsByteOff - 64 * 64)
        if poisonLen > 0 {
            memset(opPolar.region.pointer.advanced(by: poisonStart), 0x7B, poisonLen)
        }

        let qH = 16, qL = 64, kvL = 512, nopeD = 192, ropeD = 64, vD = 256, idxH = 64, idxD = 128, H = 128, outCols = qH * vD
        let qbRows = qH * (nopeD + ropeD) + idxH * idxD, kvbRows = qH * (nopeD + vD)
        let qB = QWWeightView(blocks: Self.makeF16Buf(hal, Self.detVals(qbRows * qL, seed: 8001, scale: 0.12)), n: qbRows, k: qL, containerKind: .f16)!
        let kvB = QWWeightView(blocks: Self.makeF16Buf(hal, Self.detVals(kvbRows * kvL, seed: 8002, scale: 0.08)), n: kvbRows, k: kvL, containerKind: .f16)!
        let mlaW = QWMLAAttnOperator.LayerWeights(
            qANormW: Self.makeF16Buf(hal, Self.detVals(qL, seed: 8003, scale: 0.2).map { 1.0 + $0 }),
            kvANormW: Self.makeF16Buf(hal, Self.detVals(kvL, seed: 8004, scale: 0.2).map { 1.0 + $0 }),
            kNormW: Self.makeF16Buf(hal, Self.detVals(idxD, seed: 8005, scale: 0.2).map { 1.0 + $0 }),
            kNormB: Self.makeF16Buf(hal, [Float](repeating: 0, count: idxD)),
            wGateWeights: Self.makeF16Buf(hal, Self.detVals(idxH * H, seed: 8006, scale: 0.5)),
            ape: nil, qBProj: qB, kvBProj: kvB, hasOGate: true,
            oGateF16: Self.makeF16Buf(hal, Self.detVals(outCols * H, seed: 8007, scale: 0.2)),
            flashGateW: Self.makeF16Buf(hal, Self.detVals(idxH * H, seed: 8008, scale: 0.2)),
            flashBias: Self.makeF32Buf(hal, Self.detVals(idxH, seed: 8009, scale: 0.4)),
            alphaQ: 0.5, alphaKV: 0.5, indexerKNormIsRMS: true, softmaxScaleOverride: 0.13086058
        )
        let pBytes = QWKVCache.pageBytes(mode: .q4, geometry: geo)
        let arena = try QWArena(hal: hal, weights: 0, activations: 0,
                                kv: pBytes * 8 + QWKVCache.tableSlotBytes * 8 * QWKVCache.maxSeqs, gdnStates: 4096)
        let cache = try QWKVCache(hal: hal, arena: arena, layers: [0], mode: .q4, geometry: geo)
        let seqOff = try cache.allocate(promptTokens: 64), seqPol = try cache.allocate(promptTokens: 64)

        func runStep(_ op: QWMLAAttnOperator, seq: QWKVHandle, pos0: Int, rows: Int, seed: UInt64) throws -> ([Float], Set<Int32>) {
            let ln = Self.makeF16Buf(hal, Self.detVals(rows * H, seed: seed))
            let lat = Self.detVals(rows * op.latentStride, seed: seed + 1, scale: 0.8)
            let lp = op.region.pointer.advanced(by: op.mlaLatentScratch.offset).assumingMemoryBound(to: UInt16.self)
            for i in 0..<lat.count { lp[i] = Float16(lat[i]).bitPattern }
            let out = Self.makeF16Buf(hal, [Float](repeating: 0, count: rows * outCols))
            let qStride = op.qFullStride(for: mlaW, state: op.layers[0])
            let kv = try cache.layerViews(seq, layer: 0)
            let (cb, enc) = try XCTUnwrap(hal.begin())
            op.encodeLatentPrepAndPool(enc, ln1: ln, mlaW: mlaW, kv: kv, fullAttnLayer: 0, pos0: pos0, rows: rows)
            try op.encodeMLAWeightViewH16(
                enc, x: op.qResidScratch.slice(byteOffset: 0, count: rows * op.qLoraRank, dtype: .f16),
                weight: mlaW.qBProj, y16: op.mlaQFullScratch.slice(byteOffset: 0, count: rows * qStride, dtype: .f16), rows: rows
            )
            op.encodeScoreSelectAbsorbAttendAndProjUV(enc, mlaW: mlaW, kv: kv, attOut: out, fullAttnLayer: 0, pos0: pos0, rows: rows, ln1: ln)
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let p = out.region.pointer.assumingMemoryBound(to: UInt16.self)
            let vals = (0..<(rows * outCols)).map { Float(Float16(bitPattern: p[$0])) }
            let lastRow = rows - 1
            let cnt = Int(op.region.pointer.advanced(by: op.blockCountScratch.offset).assumingMemoryBound(to: Int32.self)[lastRow])
            let listPtr = op.region.pointer.advanced(by: op.blockListScratch.offset + lastRow * op.listStride * 4).assumingMemoryBound(to: Int32.self)
            let sel = Set((0..<max(0, cnt)).map { listPtr[$0] })
            return (vals, sel)
        }

        _ = try runStep(opOff, seq: seqOff, pos0: 0, rows: 32, seed: 8100)
        _ = try runStep(opPolar, seq: seqPol, pos0: 0, rows: 32, seed: 8100)

        // Prefill chunk (rows = 16 > topK+window), verify step (rows = 4), and decode step (rows = 1)
        for (pos0, rows, seed) in [(32, 16, UInt64(8110)), (48, 4, UInt64(8120)), (52, 1, UInt64(8130))] {
            let (outOff, selOff) = try runStep(opOff, seq: seqOff, pos0: pos0, rows: rows, seed: seed)
            let (outPol, selPol) = try runStep(opPolar, seq: seqPol, pos0: pos0, rows: rows, seed: seed)
            XCTAssertEqual(selPol.count, 20, "rows=\(rows) must select exact topK+window=20 pools")
            XCTAssertTrue(selPol.allSatisfy { $0 >= 0 && $0 < Int32(pos0 + rows) }, "Out-of-range block ID selected at rows=\(rows): \(selPol)")
            let overlap = Double(selOff.intersection(selPol).count) / Double(max(1, selOff.count))
            XCTAssertGreaterThanOrEqual(overlap, 0.70, "FlashIndexer-8 Polar-LM4 block overlap too low at rows=\(rows): \(overlap)")
            var num: Double = 0, den: Double = 0
            for i in 0..<outOff.count { let d = Double(outPol[i] - outOff[i]); num += d * d; den += Double(outOff[i]) * Double(outOff[i]) }
            XCTAssertLessThan(sqrt(num / max(1e-20, den)), 8e-2, "FlashIndexer-8 Polar-LM4 output mismatch at rows=\(rows)")
        }

        // Exact mathematical oracle on GPU 8-head Polar-LM4 scorer (T=1, 4, 16) vs CPU reference: maxErr < 1e-3.
        let nPools = 48
        let qVals = Self.detVals(16 * 8 * 128, seed: 8201, scale: 0.7)
        let wVals = Self.detVals(16 * 8, seed: 8202, scale: 0.5).map { abs($0) + 0.05 }
        var nibs = [UInt8](repeating: 0, count: nPools * 64)
        var rmsBits = [UInt16](repeating: 0, count: nPools)
        var s: UInt64 = 8203
        for p in 0..<nPools {
            rmsBits[p] = Float16(0.15 + Float(p % 7) * 0.02).bitPattern
            for b in 0..<64 {
                s = s &* 6364136223846793005 &+ 1442695040888963407
                nibs[p * 64 + b] = UInt8(truncatingIfNeeded: s >> 56)
            }
        }
        let rmsOff = (nPools * 64 + 63) & ~63
        let pkBuf = hal.device.makeBuffer(length: rmsOff + nPools * 2, options: .storageModeShared)!
        memcpy(pkBuf.contents(), nibs, nibs.count)
        rmsBits.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            pkBuf.contents().advanced(by: rmsOff).copyMemory(from: raw.baseAddress!, byteCount: raw.count)
        }
        let pkTV = QWTensorValue(region: QWMRegion(buffer: pkBuf, base: 0, length: pkBuf.length), offset: 0, shape: QWTensorShape([pkBuf.length / 2], .f16))
        let qTV = Self.makeF16Buf(hal, qVals)
        let wTV = Self.makeF32Buf(hal, wVals)
        let scTV = Self.makeF32Buf(hal, [Float](repeating: 0, count: 16 * 64))
        let invSqrt128 = Float(1.0 / sqrt(128.0))
        for tTest in [1, 4, 16] {
            memset(scTV.region.pointer, 0, 16 * 64 * 4)
            var rmsU = UInt32(rmsOff)
            var idxP = QWMLAAttnOperator.IndexerParams(
                T: UInt32(tTest), pos0: UInt32(nPools), qChannels: 0,
                idxHeads: UInt32(8) | 0x1000 | 0x4000, idxDim: 128,
                topKPools: 16, listStride: 64, scoreStride: 64
            )
            let (cb, enc) = try XCTUnwrap(hal.begin())
            if hal.caps.isMetal4TensorCapable, let zPSO = opPolar.mzfPipelines.scoreZono8LM4 {
                enc.setComputePipelineState(zPSO)
                qTV.bind(enc, index: 0); wTV.bind(enc, index: 1); pkTV.bind(enc, index: 2); scTV.bind(enc, index: 3)
                enc.setBytes(&rmsU, length: 4, index: 5)
                enc.setBytes(&idxP, length: MemoryLayout<QWMLAAttnOperator.IndexerParams>.stride, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: (tTest + 7) / 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            } else if let mPSO = opPolar.mzfPipelines.scoreExactLM4 {
                enc.setComputePipelineState(mPSO)
                qTV.bind(enc, index: 0); wTV.bind(enc, index: 1); pkTV.bind(enc, index: 2); scTV.bind(enc, index: 3)
                enc.setBytes(&rmsU, length: 4, index: 5)
                enc.setBytes(&idxP, length: MemoryLayout<QWMLAAttnOperator.IndexerParams>.stride, index: 6)
                enc.dispatchCheckedThreadgroups(MTLSize(width: 1, height: tTest, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1), pipeline: mPSO)
            }
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let gpuScores = scTV.region.pointer.assumingMemoryBound(to: Float.self)
            var maxScoreErr: Float = 0
            for t in 0..<tTest {
                for p in 0..<nPools {
                    let rms = Float(Float16(bitPattern: rmsBits[p]))
                    var ref: Float = 0
                    for h in 0..<8 {
                        var dot: Float = 0
                        for d in 0..<128 {
                            let qh = Float(Float16(qVals[(t * 8 + h) * 128 + d]))
                            let byte = nibs[p * 64 + (d >> 1)]
                            let nib = (d & 1) == 0 ? Int(byte & 0xF) : Int(byte >> 4)
                            let kh = Float(Float16(Self.lm4LUT[nib]) * Float16(bitPattern: rmsBits[p]))
                            dot += qh * kh
                            _ = rms
                        }
                        ref += wVals[t * 8 + h] * max(0, dot * invSqrt128)
                    }
                    maxScoreErr = max(maxScoreErr, abs(gpuScores[t * 64 + p] - ref))
                }
            }
            XCTAssertLessThan(maxScoreErr, 1e-3, "8-head Polar-LM4 GPU vs CPU score mismatch at T=\(tTest): \(maxScoreErr)")
        }

        // ExactNAX (--mzf-mode exact_nax) 8-head FP16 NAX scorer oracle + end-to-end FlashIndexer-8 parity.
        if hal.caps.isMetal4TensorCapable, let exactF16PSO = opOff.mzfPipelines.scoreExactF16 {
            let opExact = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 128, maxPrefillChunk: 32, hasSub2KVBL: false, mzfMode: .exactNAX)
            opExact.flashIndexerEnabled = true
            XCTAssertEqual(opExact.mzfMode, .exactNAX)
            let seqEx = try cache.allocate(promptTokens: 64)
            _ = try runStep(opExact, seq: seqEx, pos0: 0, rows: 32, seed: 8100)
            for (pos0, rows, seed) in [(32, 16, UInt64(8110)), (48, 4, UInt64(8120)), (52, 1, UInt64(8130))] {
                let (outEx, selEx) = try runStep(opExact, seq: seqEx, pos0: pos0, rows: rows, seed: seed)
                XCTAssertEqual(selEx.count, 20)
                XCTAssertTrue(outEx.allSatisfy(\.isFinite) && outEx.contains { abs($0) > 1e-4 })
            }
            let pkF16Vals = Self.detVals(nPools * 128, seed: 8204, scale: 0.6)
            // Append NaN sentinels past 8 query heads in qBase to guarantee hasHi8=false never reads sm+8.
            var qExactVals = Self.detVals(16 * 16 * 128, seed: 8205, scale: 0.7)
            for i in (16 * 8 * 128)..<qExactVals.count { qExactVals[i] = .nan }
            let qExTV = Self.makeF16Buf(hal, qExactVals)
            let pkF16TV = Self.makeF16Buf(hal, pkF16Vals)
            for tTest in [1, 4, 16] {
                memset(scTV.region.pointer, 0, 16 * 64 * 4)
                var idxP = QWMLAAttnOperator.IndexerParams(
                    T: UInt32(tTest), pos0: UInt32(nPools), qChannels: 0,
                    idxHeads: UInt32(8) | 0x1000, idxDim: 128,
                    topKPools: 16, listStride: 64, scoreStride: 64
                )
                let (cb, enc) = try XCTUnwrap(hal.begin())
                enc.setComputePipelineState(exactF16PSO)
                qExTV.bind(enc, index: 0); wTV.bind(enc, index: 1); pkF16TV.bind(enc, index: 2); scTV.bind(enc, index: 3)
                enc.setBytes(&idxP, length: MemoryLayout<QWMLAAttnOperator.IndexerParams>.stride, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: (tTest + 7) / 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                hal.end(cb, enc); cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
                let gpuScores = scTV.region.pointer.assumingMemoryBound(to: Float.self)
                var maxErr: Float = 0
                for t in 0..<tTest {
                    for p in 0..<nPools {
                        var ref: Float = 0
                        for h in 0..<8 {
                            var dot: Float = 0
                            for d in 0..<128 {
                                dot += Float(Float16(qExactVals[(t * 8 + h) * 128 + d])) * Float(Float16(pkF16Vals[p * 128 + d]))
                            }
                            ref += wVals[t * 8 + h] * max(0, dot * invSqrt128)
                        }
                        XCTAssertTrue(gpuScores[t * 64 + p].isFinite, "NaN leaked into exact_nax 8-head score at t=\(t) p=\(p)")
                        maxErr = max(maxErr, abs(gpuScores[t * 64 + p] - ref))
                    }
                }
                XCTAssertLessThan(maxErr, 1e-3, "8-head exact_nax GPU vs CPU score mismatch at T=\(tTest): \(maxErr)")
            }
        }
        XCTAssertEqual(hal.postFreezeMissCount, 0, "Zero post-freeze PSO misses: \(hal.postFreezeMissedKeys)")
    }

    func testSLCCalibratedFlatScanCrossoverAndBatchedH16Projection() throws {
        try skipUnlessMMA()
        let geo = try Self.makeDSAGeometry(idxHeads: 64, idxTopK: 16, window: 4)
        let hal = try QWHal(geometry: geo)
        let mode: QWMZFMode = hal.caps.isMetal4TensorCapable ? .zonocone : .polarNAX
        let op6 = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 6, maxContext: 32_768, maxPrefillChunk: 32, hasSub2KVBL: false, mzfMode: mode)
        let op64 = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 64, maxContext: 32_768, maxPrefillChunk: 32, hasSub2KVBL: false, mzfMode: mode)
        if hal.caps.slcBudgetBytes >= (24 << 20) {
            XCTAssertGreaterThan(op6.slcFlatScanMaxPools, 24_000, "6-MLA Polar model must keep >=24K tokens on SLC flat scan")
        }
        XCTAssertEqual(op64.slcFlatScanMaxPools, 16_384, "64-MLA model must clamp flat scan to 16,384 floor")

        // BLK-3: Verify encodeMLAWeightViewH16 batched rows=16 matches serial rows=1 on rotatedHQ(8,32) k=128 (k % 64 == 0).
        let n = 64, k = 128, rows = 16
        let group = 32, groupsPerRow = k / group
        // HQ8_G32 block layout: 4B header (half scale, half min) + 32B uint8 payload = 36B per group.
        var rawBlocks = [UInt8](repeating: 0, count: n * groupsPerRow * 36)
        let scaleBits = Float16(0.01).bitPattern, minBits = Float16(-1.28).bitPattern
        for r in 0..<n {
            for g in 0..<groupsPerRow {
                let base = (r * groupsPerRow + g) * 36
                rawBlocks[base + 0] = UInt8(scaleBits & 0xFF); rawBlocks[base + 1] = UInt8(scaleBits >> 8)
                rawBlocks[base + 2] = UInt8(minBits & 0xFF);   rawBlocks[base + 3] = UInt8(minBits >> 8)
                for j in 0..<32 { rawBlocks[base + 4 + j] = UInt8((r * 17 + g * 31 + j * 13) & 0xFF) }
            }
        }
        let wBuf = hal.device.makeBuffer(bytes: rawBlocks, length: rawBlocks.count, options: .storageModeShared)!
        let wView = try XCTUnwrap(QWWeightView(
            blocks: QWTensorValue(region: QWMRegion(buffer: wBuf, base: 0, length: wBuf.length), offset: 0, shape: QWTensorShape([rawBlocks.count / 2], .f16)),
            n: n, k: k, containerKind: .nativeAffine(bits: 8, group: 32)
        ))
        let xVals = Self.detVals(rows * k, seed: 9001, scale: 0.5)
        let xBuf = Self.makeF16Buf(hal, xVals)
        let yBatch = Self.makeF16Buf(hal, [Float](repeating: 0, count: rows * n))
        let ySerial = Self.makeF16Buf(hal, [Float](repeating: 0, count: rows * n))
        let (cb, enc) = try XCTUnwrap(hal.begin())
        try op6.encodeMLAWeightViewH16(enc, x: xBuf, weight: wView, y16: yBatch, rows: rows)
        for r in 0..<rows {
            try op6.encodeMLAWeightViewH16(
                enc,
                x: xBuf.slice(byteOffset: r * k * 2, count: k, dtype: .f16),
                weight: wView,
                y16: ySerial.slice(byteOffset: r * n * 2, count: n, dtype: .f16),
                rows: 1
            )
        }
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let pb = yBatch.region.pointer.assumingMemoryBound(to: UInt16.self)
        let ps = ySerial.region.pointer.assumingMemoryBound(to: UInt16.self)
        var maxDiff: Float = 0
        for i in 0..<(rows * n) {
            maxDiff = max(maxDiff, abs(Float(Float16(bitPattern: pb[i])) - Float(Float16(bitPattern: ps[i]))))
        }
        XCTAssertLessThan(maxDiff, 2e-2, "BLK-3 batched H16 vs serial H16 mismatch: \(maxDiff)")
    }

    func testDenseDecoupledMLANoIndexerPolarKPeParityAndZeroFreezeMisses() throws {
        try skipUnlessMMA()
        let geo = try Self.makeDenseDirectQMLAGeometry()
        XCTAssertFalse(geo.mlaHasIndexer)
        XCTAssertTrue(geo.usesDecoupledRopeMLA)

        let hal = try QWHal(geometry: geo)
        let specs = QWMLAAttnOperator.requiredPipelineSpecs(halCaps: hal.caps, isDSA: true, hasIndexer: false, hasSub2SHVQ: false)
        _ = try hal.prewarm(specs: specs)
        hal.freezePipelines()

        let bytesOff = QWMLAAttnOperator.perTokenSidecarBytes(
            geometry: geo, activeAttnLayers: 1,
            isMetal4TensorCapable: true, supportsSimdgroupMMA: true, explicitMZFMode: .off
        )
        let bytesAuto = QWMLAAttnOperator.perTokenSidecarBytes(
            geometry: geo, activeAttnLayers: 1,
            isMetal4TensorCapable: true, supportsSimdgroupMMA: true, explicitMZFMode: .auto
        )
        XCTAssertEqual(bytesOff, 128)
        XCTAssertEqual(bytesAuto, 66, "Dense Decoupled-RoPE MLA (.bailingMoeV3) must compress k_pe 128 -> 66 B/tok (-48.4%)")

        let opOff = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 128, maxPrefillChunk: 32, hasSub2KVBL: false, mzfMode: .off)
        let opPolar = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 128, maxPrefillChunk: 32, hasSub2KVBL: false, mzfMode: .polarNAX)
        XCTAssertEqual(opPolar.mzfMode, .polarNAX)
        XCTAssertGreaterThan(opPolar.layers[0].kPePolarScaleByteOff, 0)
        XCTAssertEqual(hal.postFreezeMissCount, 0, "Zero post-freeze PSO misses for !hasIndexer Polar k_pe: \(hal.postFreezeMissedKeys)")

        let qH = 16, kvL = 512, nopeD = 128, ropeD = 64, vD = 128, H = 128, outCols = qH * vD
        let qbRows = qH * (nopeD + ropeD), kvbRows = qH * (nopeD + vD)
        let qB = QWWeightView(blocks: Self.makeF16Buf(hal, Self.detVals(qbRows * H, seed: 9101, scale: 0.12)), n: qbRows, k: H, containerKind: .f16)!
        let kvB = QWWeightView(blocks: Self.makeF16Buf(hal, Self.detVals(kvbRows * kvL, seed: 9102, scale: 0.08)), n: kvbRows, k: kvL, containerKind: .f16)!
        let zeroNorm = Self.makeF16Buf(hal, [Float](repeating: 1.0, count: 128))
        let mlaW = QWMLAAttnOperator.LayerWeights(
            qANormW: zeroNorm, kvANormW: Self.makeF16Buf(hal, Self.detVals(kvL, seed: 9104, scale: 0.2).map { 1.0 + $0 }),
            kNormW: zeroNorm, kNormB: Self.makeF16Buf(hal, [Float](repeating: 0, count: 128)),
            wGateWeights: zeroNorm, ape: nil, qBProj: qB, kvBProj: kvB,
            hasOGate: false, alphaQ: 1.0, alphaKV: 0.5, denseOnly: true
        )
        let pBytes = QWKVCache.pageBytes(mode: .q4, geometry: geo)
        let arena = try QWArena(hal: hal, weights: 0, activations: 0,
                                kv: pBytes * 8 + QWKVCache.tableSlotBytes * 8 * QWKVCache.maxSeqs, gdnStates: 4096)
        let cache = try QWKVCache(hal: hal, arena: arena, layers: [0], mode: .q4, geometry: geo)
        let seqOff = try cache.allocate(promptTokens: 64), seqPol = try cache.allocate(promptTokens: 64)

        func step(_ op: QWMLAAttnOperator, seq: QWKVHandle, pos0: Int, rows: Int, seed: UInt64) throws -> [Float] {
            let ln = Self.makeF16Buf(hal, Self.detVals(rows * H, seed: seed))
            let lat = Self.detVals(rows * op.latentStride, seed: seed + 1, scale: 0.8)
            let lp = op.region.pointer.advanced(by: op.mlaLatentScratch.offset).assumingMemoryBound(to: UInt16.self)
            for i in 0..<lat.count { lp[i] = Float16(lat[i]).bitPattern }
            let out = Self.makeF16Buf(hal, [Float](repeating: 0, count: rows * outCols))
            let qStride = op.qFullStride(for: mlaW, state: op.layers[0])
            let kv = try cache.layerViews(seq, layer: 0)
            let (cb, enc) = try XCTUnwrap(hal.begin())
            op.encodeLatentPrepAndPool(enc, ln1: ln, mlaW: mlaW, kv: kv, fullAttnLayer: 0, pos0: pos0, rows: rows)
            try op.encodeMLAWeightViewH16(
                enc, x: ln, weight: mlaW.qBProj,
                y16: op.mlaQFullScratch.slice(byteOffset: 0, count: rows * qStride, dtype: .f16), rows: rows
            )
            op.encodeScoreSelectAbsorbAttendAndProjUV(enc, mlaW: mlaW, kv: kv, attOut: out, fullAttnLayer: 0, pos0: pos0, rows: rows, ln1: ln)
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let p = out.region.pointer.assumingMemoryBound(to: UInt16.self)
            return (0..<(rows * outCols)).map { Float(Float16(bitPattern: p[$0])) }
        }

        let pOff = try step(opOff, seq: seqOff, pos0: 0, rows: 24, seed: 9200)
        let pPol = try step(opPolar, seq: seqPol, pos0: 0, rows: 24, seed: 9200)
        let snap = opPolar.captureIndexerState(position: 24)
        XCTAssertEqual(snap.count, 24 * 66)
        memset(opPolar.region.pointer.advanced(by: opPolar.layers[0].kPeCache!.offset), 0, 24 * 64)
        XCTAssertTrue(opPolar.restoreIndexerState(snap, position: 24))
        let dOff = try step(opOff, seq: seqOff, pos0: 24, rows: 1, seed: 9210)
        let dPol = try step(opPolar, seq: seqPol, pos0: 24, rows: 1, seed: 9210)

        for (a, b, label) in [(pOff, pPol, "prefill"), (dOff, dPol, "decode")] {
            var num: Double = 0, den: Double = 0
            for i in 0..<a.count { let d = Double(b[i] - a[i]); num += d * d; den += Double(a[i]) * Double(a[i]) }
            XCTAssertLessThan(sqrt(num / max(1e-20, den)), 2e-2, "Dense MLA Polar k_pe \(label) mismatch")
        }
        XCTAssertEqual(hal.postFreezeMissCount, 0, "Zero post-freeze PSO misses after prefill+decode: \(hal.postFreezeMissedKeys)")
    }
}
