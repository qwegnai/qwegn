// FNMetalQSAMZFTier1Tests.swift — Tier 1.A/1.B/2 coverage: non-multiple-of-4 multiHead4 FMSA-2,
// multi-tile > 2,048 PAGE_TILE multiHead4 parity, e-means non-16-dim safety, and FNGPUPrefillProfiler.

import Foundation
import Metal
import QWAlloc
@testable import QWAttn
import QWCore
@testable import QWEngine
import QWGEMM
import QWHAL
import QWQuant
import XCTest

final class FNMetalQSAMZFTier1Tests: XCTestCase {
    private static func makeDescriptor(heads: Int = 16, kvHeads: Int = 2, idxHeads: Int = 4) throws -> QWModelDescriptor {
        let obj: [String: Any] = [
            "model_type": "qwen4_moe",
            "hidden_size": 64,
            "vocab_size": 256,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": heads,
            "num_key_value_heads": kvHeads,
            "head_dim": 256,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 8192,
            "eos_token_id": 255,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 128,
            "output_gate_type": "sigmoid",
            "indexer_n_heads": idxHeads,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "intermediate_size": 128,
            "hc_count": 2,
            "hc_lowrank": 32,
            "num_nextn_predict_layers": 0,
            "rope_parameters": ["rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25],
        ]
        return try QWModelDescriptor.decode(configJSON: try JSONSerialization.data(withJSONObject: obj))
    }

    private static func relErr(_ a: [Float], _ b: [Float]) -> Float {
        var num: Double = 0, den: Double = 0
        for i in 0..<min(a.count, b.count) {
            let d = Double(a[i] - b[i])
            num += d * d
            den += Double(b[i]) * Double(b[i])
        }
        return Float(sqrt(num / max(den, 1e-12)))
    }

    func testMultiHead4NonMultipleOfFourAndMultiTileParity() throws {
        let desc = try Self.makeDescriptor(heads: 6, kvHeads: 2)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable, "MZF-QSA Tier 1 tests require Metal 4 tensor hardware")

        // 1. Non-multiple-of-4 nh=6 with rows=16 (multiHead4 active) across 2,100 pages (> PAGE_TILE=2048).
        let pages = 2_100, rows = 16, nh = 6, nkv = 2, D = 256, pos0 = pages * 256
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 64 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let mpBytes = pages * nkv * QWQSACacheState.mzfHeadMultipoleBytes
        let mpBuf = try act.allocate(QWTensorShape([mpBytes / 2], .f16))
        let mpBase = arena.cpuPointer(of: mpBuf)
        memset(mpBase, 0, mpBytes)
        for pg in 0..<pages {
            let isTile1 = pg >= 2_048
            let km = Float16(isTile1 ? 1.2 : -0.3).bitPattern
            let vm = Float16(isTile1 ? 1.8 : 0.2).bitPattern
            for g in 0..<nkv {
                let rec = mpBase.advanced(by: (pg * nkv + g) * QWQSACacheState.mzfHeadMultipoleBytes)
                let kPtr = rec.assumingMemoryBound(to: UInt16.self)
                let vPtr = rec.advanced(by: 512).assumingMemoryBound(to: UInt16.self)
                for d in 0..<D { kPtr[d] = km; vPtr[d] = vm }
            }
        }
        let mp = QWQSACacheState.MultipoleState(fullBuffer: mpBuf, fullMaxPages: pages, kvHeads: nkv)
        mp.builtPages = pages

        let q = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let gate = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let list = try act.allocate(QWTensorShape([rows * 512], .i32))
        let partO = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let partML = try act.allocate(QWTensorShape([rows * nh * 2], .f32))
        let outMH4 = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let outRef0 = try act.allocate(QWTensorShape([nh * D], .f32))
        let outRefLast = try act.allocate(QWTensorShape([nh * D], .f32))
        var qHost = [Float](repeating: 0, count: rows * nh * D)
        var gHost = [Float](repeating: 0, count: rows * nh * D)
        var poHost = [Float](repeating: 0, count: rows * nh * D)
        var mlHost = [Float](repeating: 0, count: rows * nh * 2)
        for r in 0..<rows {
            for h in 0..<nh {
                mlHost[(r * nh + h) * 2] = -4.5 + Float(r % 5) * 0.25 + Float(h) * 0.15
                mlHost[(r * nh + h) * 2 + 1] = 1.0 + Float(h) * 0.1
                for d in 0..<D {
                    let idx = (r * nh + h) * D + d
                    qHost[idx] = 0.15 + 0.04 * Float((r + h * 3 + d) % 7) - 0.12
                    gHost[idx] = -0.3 + 0.08 * Float((r * 2 + h + d) % 9)
                    poHost[idx] = 0.03 + 0.01 * Float((r + h + d * 5) % 11)
                }
            }
        }
        arena.write(q, from: qHost)
        arena.write(gate, from: gHost)
        arena.write(list, from: (0..<rows).flatMap { _ in (0..<512).map(Int32.init) })
        arena.write(partO, from: poHost)
        arena.write(partML, from: mlHost)

        let (cb, enc) = try XCTUnwrap(hal.begin())
        try QWQSAEncoders.encodeFMSA2Blend(
            enc, hal: hal, q: q, list: list, mp: mp, partO: partO, partML: partML,
            gate: gate, out: outMH4, out16: nil, rows: rows, pos0: pos0, heads: nh, kvHeads: nkv, splits: 1, blockTopK: 512
        )
        let lastOff = (rows - 1) * nh * D * 4
        let lastListOff = (rows - 1) * 512 * 4
        let lastMLOff = (rows - 1) * nh * 2 * 4
        try QWQSAEncoders.encodeFMSA2Blend(
            enc, hal: hal,
            q: q.slice(byteOffset: 0, count: nh * D, dtype: .f32),
            list: list.slice(byteOffset: 0, count: 512, dtype: .i32),
            mp: mp,
            partO: partO.slice(byteOffset: 0, count: nh * D, dtype: .f32),
            partML: partML.slice(byteOffset: 0, count: nh * 2, dtype: .f32),
            gate: gate.slice(byteOffset: 0, count: nh * D, dtype: .f32),
            out: outRef0, out16: nil, rows: 1, pos0: pos0, heads: nh, kvHeads: nkv, splits: 1, blockTopK: 512
        )
        try QWQSAEncoders.encodeFMSA2Blend(
            enc, hal: hal,
            q: q.slice(byteOffset: lastOff, count: nh * D, dtype: .f32),
            list: list.slice(byteOffset: lastListOff, count: 512, dtype: .i32),
            mp: mp,
            partO: partO.slice(byteOffset: lastOff, count: nh * D, dtype: .f32),
            partML: partML.slice(byteOffset: lastMLOff, count: nh * 2, dtype: .f32),
            gate: gate.slice(byteOffset: lastOff, count: nh * D, dtype: .f32),
            out: outRefLast, out16: nil, rows: 1, pos0: pos0 + rows - 1, heads: nh, kvHeads: nkv, splits: 1, blockTopK: 512
        )
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let gotAll = arena.read(outMH4, as: Float.self, count: rows * nh * D)
        let gotRef0 = arena.read(outRef0, as: Float.self, count: nh * D)
        let gotRefLast = arena.read(outRefLast, as: Float.self, count: nh * D)
        XCTAssertLessThan(Self.relErr(Array(gotAll[0..<(nh * D)]), gotRef0), 1e-4, "multiHead4 row 0 mismatch")
        let lastSlice = Array(gotAll[((rows - 1) * nh * D)..<(rows * nh * D)])
        XCTAssertLessThan(Self.relErr(lastSlice, gotRefLast), 1e-4, "multiHead4 last row mismatch")
    }

    private func verifyEmeansClusterCase(hal: QWHal, rawDim: Int, polarLM4: Bool) throws {
        let pools = QWCoarsePoolIndex.macroChunkPools
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 16 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let pso = try hal.pipeline("qwg_emeans_cluster_1024")
        let polarRmsOff: Int
        let pooled: QWTensorValue
        if polarLM4 {
            let codeBytes = pools * (rawDim / 2)
            polarRmsOff = ((codeBytes + 63) / 64) * 64
            let totalF16 = (polarRmsOff + pools * 2) / 2
            pooled = try act.allocate(QWTensorShape([totalF16], .f16))
            let ptr = arena.cpuPointer(of: pooled)
            let codePtr = ptr.assumingMemoryBound(to: UInt8.self)
            for p in 0..<pools {
                let cluster = p % 8
                for b in 0..<(rawDim / 2) {
                    let hi = UInt8((cluster + b) & 15)
                    let lo = UInt8((cluster * 3 + b + 1) & 15)
                    codePtr[p * (rawDim / 2) + b] = (hi << 4) | lo
                }
            }
            let rmsPtr = ptr.advanced(by: polarRmsOff).assumingMemoryBound(to: Float16.self)
            for p in 0..<pools { rmsPtr[p] = Float16(1.0 + Float(p % 5) * 0.2) }
        } else {
            polarRmsOff = 0
            pooled = try act.allocate(QWTensorShape([pools * rawDim], .f16))
            var vals = [Float16](repeating: 0, count: pools * rawDim)
            for p in 0..<pools {
                let grp = p % 8
                for d in 0..<rawDim {
                    let v: Float = ((d % 8) == grp ? 1.5 : -0.2) + 0.01 * Float((p + d) % 7)
                    vals[p * rawDim + d] = Float16(v)
                }
            }
            arena.write(pooled, from: vals)
        }
        let centroids = try act.allocate(QWTensorShape([64 * rawDim], .f16))
        let members = try act.allocate(QWTensorShape([pools / 2], .i32))
        let spans = try act.allocate(QWTensorShape([64], .i32))
        let csr = QWCoarsePoolIndex.LayerCSR(centroids: centroids, memberPools: members, clusterSpans: spans, maxMacros: 1)
        let (cb, enc) = try XCTUnwrap(hal.begin())
        QWCoarsePoolIndex.encodeClusterMacros(
            enc, pso: pso, widePso: nil, pooledKeys: pooled, csr: csr,
            startMacro: 0, numMacros: 1, indexDim: rawDim, polarRmsByteOff: polarRmsOff)
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let spanVals = arena.read(spans, as: UInt16.self, count: 128)
        let memVals = arena.read(members, as: UInt16.self, count: pools)
        let centVals = arena.read(centroids, as: Float16.self, count: 64 * rawDim).map(Float.init)
        var totalAssigned = 0
        var nonEmpty = 0
        for j in 0..<64 {
            let cnt = Int(spanVals[j * 2 + 1])
            totalAssigned += cnt
            if cnt > 0 {
                nonEmpty += 1
                var norm2: Float = 0
                for d in 0..<rawDim {
                    let v = centVals[j * rawDim + d]
                    XCTAssertTrue(v.isFinite, "non-finite centroid for rawDim=\(rawDim) polar=\(polarLM4)")
                    norm2 += v * v
                }
                XCTAssertEqual(sqrt(norm2), 1.0, accuracy: 0.05, "centroid not unit-norm for rawDim=\(rawDim)")
            }
        }
        XCTAssertEqual(totalAssigned, pools, "CSR spans must partition all 1024 pools for rawDim=\(rawDim)")
        XCTAssertGreaterThan(nonEmpty, 1)
        for m in memVals { XCTAssertLessThan(Int(m), pools) }
    }

    func testEmeansClusterNon16DimAndVec4Parity() throws {
        let desc = try Self.makeDescriptor()
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable, "e-means Tier 1 tests require Metal 4 tensor hardware")
        // Exercise !vec4OK scalar fallbacks (rawDim=12, 20 FP16 + Polar-LM4) and vec4OK fast paths (128 FP16 + Polar-LM4).
        try verifyEmeansClusterCase(hal: hal, rawDim: 12, polarLM4: false)
        try verifyEmeansClusterCase(hal: hal, rawDim: 20, polarLM4: false)
        try verifyEmeansClusterCase(hal: hal, rawDim: 20, polarLM4: true)
        try verifyEmeansClusterCase(hal: hal, rawDim: 128, polarLM4: false)
        try verifyEmeansClusterCase(hal: hal, rawDim: 128, polarLM4: true)
    }

    func testPrefillProfilerStageSwitchingAndExclusivitySafety() throws {
        let desc = try Self.makeDescriptor()
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(QWGPUStageProfiler<String>.isSupported(on: hal.device), "stage counter sampling unsupported")
        let prof = try XCTUnwrap(FNGPUPrefillProfiler(device: hal.device, hasColdExperts: false, forceEnable: true))
        XCTAssertNil(FNGPUPrefillProfiler(device: hal.device, hasColdExperts: true, forceEnable: true))

        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 1 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let x32 = try act.allocate(QWTensorShape([256], .f32))
        let y16 = try act.allocate(QWTensorShape([256], .f16))
        arena.write(x32, from: [Float](repeating: 1.0, count: 256))

        let cb = try XCTUnwrap(hal.makeUnretainedCommandBuffer())
        var enc = try prof.beginCB(cb: cb, stage: "fn.qsa_bank", hal: hal)
        let stageMark: (String, inout any MTLComputeCommandEncoder) throws -> Void = { name, activeEnc in
            try prof.switchStage(name, cb: cb, enc: &activeEnc, hal: hal)
        }
        // Same-stage initial switch is deduplicated (no empty encoder); each stage runs real compute.
        try stageMark("fn.qsa_bank", &enc)
        try QWGemm.encodeCast(enc, hal: hal, x32: x32, y16: y16, count: 256)
        try stageMark("fn.qsa_sparse_nax", &enc)
        try QWGemm.encodeCast(enc, hal: hal, x32: x32, y16: y16, count: 256)
        try stageMark("fn.qsa_fmsa2_blend", &enc)
        try QWGemm.encodeCast(enc, hal: hal, x32: x32, y16: y16, count: 256)
        try stageMark("fn.ffn", &enc)
        try QWGemm.encodeCast(enc, hal: hal, x32: x32, y16: y16, count: 256)
        prof.markCommitted()
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let micros = prof.resolveStageMicros()
        XCTAssertTrue(micros.keys.contains("fn.qsa_bank"))
        XCTAssertTrue(micros.keys.contains("fn.qsa_sparse_nax"))
        XCTAssertTrue(micros.keys.contains("fn.qsa_fmsa2_blend"))
        XCTAssertTrue(micros.keys.contains("fn.ffn"))
    }

    func testMQFMSA2BlendMatchesScalarAcrossMultiTileAndOddRowTail() throws {
        let desc = try Self.makeDescriptor(heads: 16, kvHeads: 2)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        // rows=11 exercises full 2-row TGs + odd 1-row tail TG across 2,100 pages (> PAGE_TILE=2048).
        let pages = 2_100, rows = 11, nh = 16, nkv = 2, D = 256, pos0 = pages * 256
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 64 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let mpBytes = pages * nkv * QWQSACacheState.mzfHeadMultipoleBytes
        let mpBuf = try act.allocate(QWTensorShape([mpBytes / 2], .f16))
        let mpBase = arena.cpuPointer(of: mpBuf)
        memset(mpBase, 0, mpBytes)
        for pg in 0..<pages {
            let isTile1 = pg >= 2_048
            for g in 0..<nkv {
                let rec = mpBase.advanced(by: (pg * nkv + g) * QWQSACacheState.mzfHeadMultipoleBytes)
                let kPtr = rec.assumingMemoryBound(to: Float16.self)
                let vPtr = rec.advanced(by: 512).assumingMemoryBound(to: Float16.self)
                let dPtr = rec.advanced(by: 1024).assumingMemoryBound(to: Float16.self)
                let amp: Float = isTile1 ? 0.8 : 0.25
                for d in 0..<D {
                    kPtr[d] = Float16(amp * sin(Float(pg * 5 + g * 13 + d) * 0.11))
                    vPtr[d] = Float16(amp * cos(Float(pg * 3 + g * 7 + d) * 0.17))
                    dPtr[d] = Float16(0.15 * sin(Float(pg * 9 + g * 11 + d) * 0.19))
                }
                let st = rec.advanced(by: 1536).assumingMemoryBound(to: Float.self)
                st[0] = 0.08 + 0.02 * Float(pg % 5); st[1] = 256.0
            }
        }
        let mp = QWQSACacheState.MultipoleState(fullBuffer: mpBuf, fullMaxPages: pages, kvHeads: nkv)
        mp.builtPages = pages
        let q = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let gate = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let list = try act.allocate(QWTensorShape([rows * 512], .i32))
        let partO = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let partML = try act.allocate(QWTensorShape([rows * nh * 2], .f32))
        let outNAX32 = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let outNAX16 = try act.allocate(QWTensorShape([rows * nh * D], .f16))
        let outRef0 = try act.allocate(QWTensorShape([nh * D], .f32))
        let outRefLast = try act.allocate(QWTensorShape([nh * D], .f32))
        var qH = [Float](repeating: 0, count: rows * nh * D)
        var gH = [Float](repeating: 0, count: rows * nh * D)
        var poH = [Float](repeating: 0, count: rows * nh * D)
        var mlH = [Float](repeating: 0, count: rows * nh * 2)
        for r in 0..<rows {
            for h in 0..<nh {
                mlH[(r * nh + h) * 2] = -3.0 + Float(r % 4) * 0.4 + Float(h % 5) * 0.2
                mlH[(r * nh + h) * 2 + 1] = 1.2 + Float(h % 4) * 0.25
                for d in 0..<D {
                    let i = (r * nh + h) * D + d
                    qH[i] = 0.2 * sin(Float(r * 17 + h * 7 + d) * 0.13)
                    gH[i] = -0.4 + 0.12 * Float((r * 3 + h + d) % 9)
                    poH[i] = 0.1 * cos(Float(r * 11 + h * 5 + d) * 0.09)
                }
            }
        }
        arena.write(q, from: qH); arena.write(gate, from: gH); arena.write(partO, from: poH); arena.write(partML, from: mlH)
        var listH = [Int32](repeating: 0, count: rows * 512)
        for r in 0..<rows {
            for j in 0..<512 { listH[r * 512 + j] = Int32((r * 19 + j * 17) % (pages * 64)) }
        }
        arena.write(list, from: listH)
        let (cb, enc) = try XCTUnwrap(hal.begin())
        try QWQSAEncoders.encodeFMSA2Blend(
            enc, hal: hal, q: q, list: list, mp: mp, partO: partO, partML: partML,
            gate: gate, out: outNAX32, out16: nil, rows: rows, pos0: pos0, heads: nh, kvHeads: nkv, splits: 1, blockTopK: 512)
        try QWQSAEncoders.encodeFMSA2Blend(
            enc, hal: hal, q: q, list: list, mp: mp, partO: partO, partML: partML,
            gate: gate, out: outNAX32, out16: outNAX16, rows: rows, pos0: pos0, heads: nh, kvHeads: nkv, splits: 1, blockTopK: 512)
        let lastOff = (rows - 1) * nh * D * 4, lastLOff = (rows - 1) * 512 * 4, lastMLOff = (rows - 1) * nh * 2 * 4
        try QWQSAEncoders.encodeFMSA2Blend(
            enc, hal: hal, q: q.slice(byteOffset: 0, count: nh * D, dtype: .f32),
            list: list.slice(byteOffset: 0, count: 512, dtype: .i32), mp: mp,
            partO: partO.slice(byteOffset: 0, count: nh * D, dtype: .f32),
            partML: partML.slice(byteOffset: 0, count: nh * 2, dtype: .f32),
            gate: gate.slice(byteOffset: 0, count: nh * D, dtype: .f32),
            out: outRef0, out16: nil, rows: 1, pos0: pos0, heads: nh, kvHeads: nkv, splits: 1, blockTopK: 512)
        try QWQSAEncoders.encodeFMSA2Blend(
            enc, hal: hal, q: q.slice(byteOffset: lastOff, count: nh * D, dtype: .f32),
            list: list.slice(byteOffset: lastLOff, count: 512, dtype: .i32), mp: mp,
            partO: partO.slice(byteOffset: lastOff, count: nh * D, dtype: .f32),
            partML: partML.slice(byteOffset: lastMLOff, count: nh * 2, dtype: .f32),
            gate: gate.slice(byteOffset: lastOff, count: nh * D, dtype: .f32),
            out: outRefLast, out16: nil, rows: 1, pos0: pos0 + rows - 1, heads: nh, kvHeads: nkv, splits: 1, blockTopK: 512)
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let got32 = arena.read(outNAX32, as: Float.self, count: rows * nh * D)
        let got16 = arena.read(outNAX16, as: Float16.self, count: rows * nh * D).map(Float.init)
        let ref0 = arena.read(outRef0, as: Float.self, count: nh * D)
        let refLast = arena.read(outRefLast, as: Float.self, count: nh * D)
        XCTAssertLessThan(Self.relErr(Array(got32[0..<(nh * D)]), ref0), 2e-3, "MQ FMSA-2 row 0 mismatch vs scalar")
        XCTAssertLessThan(Self.relErr(Array(got32[((rows - 1) * nh * D)..<(rows * nh * D)]), refLast), 2e-3, "MQ FMSA-2 tail row mismatch")
        XCTAssertLessThan(Self.relErr(got16, got32), 2e-3, "MQ FMSA-2 out16 vs out32 mismatch")
    }

    func testTwoSGQSAScoresNAXVerifyRows1To4() throws {
        let desc = try Self.makeDescriptor(heads: 16, kvHeads: 2)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable, "MZF-QSA NAX tests require Metal 4 tensor hardware")
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 64 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let blocks = 140, topK = 16, pos0 = (blocks - 2) * 4
        let codeBytes = blocks * 64, rmsOff = ((codeBytes + 63) / 64) * 64
        let pooled = try act.allocate(QWTensorShape([(rmsOff + blocks * 2) / 2], .f16))
        let pPtr = arena.cpuPointer(of: pooled)
        let cPtr = pPtr.assumingMemoryBound(to: UInt8.self)
        for b in 0..<blocks {
            for j in 0..<64 { cPtr[b * 64 + j] = UInt8(((b * 7 + j * 3) & 15) << 4 | ((b * 5 + j + 1) & 15)) }
        }
        let rPtr = pPtr.advanced(by: rmsOff).assumingMemoryBound(to: Float16.self)
        for b in 0..<blocks { rPtr[b] = Float16(0.5 + 0.1 * Float(b % 7)) }
        let vecPSO = try hal.pipeline("qwg_qsa_mzf_scores_lm4")
        let naxPSO = try hal.pipeline("qwg_qsa_mzf_scores_nax_lm4")
        for rows in [1, 2, 3, 4] {
            let maxBlocks = (pos0 + rows) >> 2
            let qBuf = try act.allocate(QWTensorShape([rows * 4 * 128], .f32))
            let sNAX = try act.allocate(QWTensorShape([rows * maxBlocks], .i32))
            let sNAX128 = try act.allocate(QWTensorShape([rows * maxBlocks], .i32))
            let sVec = try act.allocate(QWTensorShape([rows * maxBlocks], .i32))
            arena.write(sNAX, from: [Int32](repeating: 0, count: rows * maxBlocks))
            arena.write(sNAX128, from: [Int32](repeating: 0, count: rows * maxBlocks))
            arena.write(sVec, from: [Int32](repeating: 0, count: rows * maxBlocks))
            var qVals = [Float](repeating: 0, count: rows * 4 * 128)
            for i in 0..<qVals.count { qVals[i] = Float(Float16(0.35 * sin(Float(i * 13 + rows) * 0.17))) }
            arena.write(qBuf, from: qVals)
            let (cb, enc) = try XCTUnwrap(hal.begin())
            try QWQSAEncoders.encodeMZFPolarQSAScores(
                enc, hal: hal, qSlice: qBuf, pooled: pooled, scores: sNAX,
                subRows: rows, blockTopK: topK, subPos0: pos0, subMaxBlocks: maxBlocks,
                polarRmsByteOff: rmsOff, idxH: 4, idxD: 128
            )
            var prm = QWQSAEncoders.QSAMZFScoreParams(
                T: UInt32(rows), topK: UInt32(topK), pos0: UInt32(pos0),
                scoreStride: UInt32(maxBlocks), polarRmsByteOff: UInt32(rmsOff)
            )
            enc.setComputePipelineState(naxPSO)
            enc.bindTensors(qBuf, pooled, sNAX128, startIndex: 0)
            enc.setBytes(&prm, length: MemoryLayout<QWQSAEncoders.QSAMZFScoreParams>.stride, index: 3)
            enc.dispatchThreadgroups(
                MTLSize(width: (maxBlocks + 63) / 64, height: (rows + 7) / 8, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            enc.setComputePipelineState(vecPSO)
            enc.bindTensors(qBuf, pooled, sVec, startIndex: 0)
            enc.setBytes(&prm, length: MemoryLayout<QWQSAEncoders.QSAMZFScoreParams>.stride, index: 3)
            enc.dispatchThreadgroups(
                MTLSize(width: max(1, (maxBlocks + 255) / 256), height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let gotBits = arena.read(sNAX, as: UInt32.self, count: rows * maxBlocks)
            let got128Bits = arena.read(sNAX128, as: UInt32.self, count: rows * maxBlocks)
            let got = arena.read(sNAX, as: Float.self, count: rows * maxBlocks)
            let ref = arena.read(sVec, as: Float.self, count: rows * maxBlocks)
            if rows >= 2 {
                XCTAssertEqual(gotBits, got128Bits, "TG=64 and TG=128 NAX QSA scorers must be 0-ULP bit-exact for rows=\(rows)")
            } else {
                XCTAssertEqual(got, ref, "rows == 1 must route to FP32 vec QSA scorer for decode parity/speed")
            }
            XCTAssertLessThan(Self.relErr(got, ref), 1e-2, "QSA scorer mismatch vs FP32 vec for rows=\(rows)")
        }
    }

    func testMQFMSA2BlendMultiSplitParity() throws {
        let desc = try Self.makeDescriptor(heads: 16, kvHeads: 2)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 64 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let pages = 32, rows = 4, nh = 16, nkv = 2, D = 256, splits = 2, pPos0 = pages * 256
        let mpBytes = pages * nkv * QWQSACacheState.mzfHeadMultipoleBytes
        let mpBuf = try act.allocate(QWTensorShape([mpBytes / 2], .f16))
        let mpBase = arena.cpuPointer(of: mpBuf)
        memset(mpBase, 0, mpBytes)
        for pg in 0..<pages {
            for g in 0..<nkv {
                let rec = mpBase.advanced(by: (pg * nkv + g) * QWQSACacheState.mzfHeadMultipoleBytes)
                let kP = rec.assumingMemoryBound(to: Float16.self)
                let vP = rec.advanced(by: 512).assumingMemoryBound(to: Float16.self)
                let dP = rec.advanced(by: 1024).assumingMemoryBound(to: Float16.self)
                for d in 0..<D {
                    kP[d] = Float16(0.4 * sin(Float(pg * 5 + g * 11 + d) * 0.13))
                    vP[d] = Float16(0.4 * cos(Float(pg * 3 + g * 7 + d) * 0.19))
                    dP[d] = Float16(0.1 * sin(Float(pg * 9 + d) * 0.11))
                }
                let st = rec.advanced(by: 1536).assumingMemoryBound(to: Float.self)
                st[0] = 0.09; st[1] = 256.0
            }
        }
        let mp = QWQSACacheState.MultipoleState(fullBuffer: mpBuf, fullMaxPages: pages, kvHeads: nkv)
        mp.builtPages = pages
        let q = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let gate = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let list = try act.allocate(QWTensorShape([rows * 512], .i32))
        let partO = try act.allocate(QWTensorShape([rows * nh * splits * D], .f32))
        let partML = try act.allocate(QWTensorShape([rows * nh * splits * 2], .f32))
        let outMQ = try act.allocate(QWTensorShape([rows * nh * D], .f32))
        let outRef0 = try act.allocate(QWTensorShape([nh * D], .f32))
        var qVals = [Float](repeating: 0, count: rows * nh * D)
        var gateVals = [Float](repeating: 0, count: rows * nh * D)
        for i in 0..<qVals.count {
            qVals[i] = 0.2 * sin(Float(i) * 0.07)
            gateVals[i] = -0.2 + 0.05 * Float(i % 9)
        }
        var listVals = [Int32](repeating: 0, count: rows * 512)
        for r in 0..<rows {
            for j in 0..<512 { listVals[r * 512 + j] = Int32((r * 7 + j * 3) % (pages * 64)) }
        }
        var partOVals = [Float](repeating: 0, count: rows * nh * splits * D)
        for i in 0..<partOVals.count { partOVals[i] = 0.15 * cos(Float(i) * 0.05) }
        var partMLVals = [Float](repeating: 0, count: rows * nh * splits * 2)
        for i in 0..<partMLVals.count {
            partMLVals[i] = (i % 2 == 0) ? (-2.5 + 0.2 * Float(i % 5)) : Float(1.1)
        }
        arena.write(q, from: qVals)
        arena.write(gate, from: gateVals)
        arena.write(list, from: listVals)
        arena.write(partO, from: partOVals)
        arena.write(partML, from: partMLVals)
        let (cb2, enc2) = try XCTUnwrap(hal.begin())
        try QWQSAEncoders.encodeFMSA2Blend(
            enc2, hal: hal, q: q, list: list, mp: mp, partO: partO, partML: partML,
            gate: gate, out: outMQ, out16: nil, rows: rows, pos0: pPos0, heads: nh, kvHeads: nkv, splits: splits, blockTopK: 512)
        try QWQSAEncoders.encodeFMSA2Blend(
            enc2, hal: hal,
            q: q.slice(byteOffset: 0, count: nh * D, dtype: .f32),
            list: list.slice(byteOffset: 0, count: 512, dtype: .i32), mp: mp,
            partO: partO.slice(byteOffset: 0, count: nh * splits * D, dtype: .f32),
            partML: partML.slice(byteOffset: 0, count: nh * splits * 2, dtype: .f32),
            gate: gate.slice(byteOffset: 0, count: nh * D, dtype: .f32),
            out: outRef0, out16: nil, rows: 1, pos0: pPos0, heads: nh, kvHeads: nkv, splits: splits, blockTopK: 512)
        hal.end(cb2, enc2); cb2.waitUntilCompleted()
        XCTAssertNil(cb2.error)
        let gotMQ0 = Array(arena.read(outMQ, as: Float.self, count: rows * nh * D)[0..<(nh * D)])
        let gotRef0 = arena.read(outRef0, as: Float.self, count: nh * D)
        XCTAssertLessThan(Self.relErr(gotMQ0, gotRef0), 2e-3, "MQ FMSA-2 splits=2 mismatch vs scalar")
    }

    func testEmeansQSANAXCoarseAndCandidateParity() throws {
        let desc = try Self.makeDescriptor(heads: 16, kvHeads: 2)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable, "QSA e-means NAX requires Apple10 Metal 4 hardware")
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 64 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let numClusters = 192, candCount = 160, pos0 = 12_288, topK = 64, candCap = 256
        let centroids = try act.allocate(QWTensorShape([numClusters * 128], .f16))
        let spans = try act.allocate(QWTensorShape([numClusters * 2], .f16))
        let pooledFP16 = try act.allocate(QWTensorShape([candCount * 128], .f16))
        let rmsOff = ((candCount * 64 + 255) & ~255)
        let pooledLM4 = try act.allocate(QWTensorShape([(rmsOff + candCount * 2 + 255) / 2], .f16))
        var centVals = [Float16](repeating: 0, count: numClusters * 128)
        for i in 0..<centVals.count { centVals[i] = Float16(0.4 * sin(Float(i * 7 + 3) * 0.13)) }
        arena.write(centroids, from: centVals)
        var spanVals = [UInt16](repeating: 0, count: numClusters * 2)
        for c in 0..<numClusters { spanVals[c * 2] = UInt16(c); spanVals[c * 2 + 1] = UInt16((c % 13 == 0) ? 0 : (4 + (c % 7))) }
        arena.write(spans, from: spanVals)
        var poolVals = [Float16](repeating: 0, count: candCount * 128)
        for i in 0..<poolVals.count { poolVals[i] = Float16(0.35 * cos(Float(i * 5 + 1) * 0.11)) }
        arena.write(pooledFP16, from: poolVals)
        let lm4Ptr = arena.cpuPointer(of: pooledLM4)
        let cPtr = lm4Ptr.assumingMemoryBound(to: UInt8.self)
        for b in 0..<candCount { for j in 0..<64 { cPtr[b * 64 + j] = UInt8(((b * 7 + j * 3) & 15) << 4 | ((b * 5 + j + 1) & 15)) } }
        let rPtr = lm4Ptr.advanced(by: rmsOff).assumingMemoryBound(to: Float16.self)
        for b in 0..<candCount { rPtr[b] = Float16(0.45 + 0.08 * Float(b % 6)) }

        let psoCoarseRef = try hal.pipeline("qwg_emeans_qsa_score_coarse")
        let psoCoarseNAX = try hal.pipeline("qwg_emeans_qsa_score_coarse_nax")
        let psoCandsRef = try hal.pipeline("qwg_emeans_qsa_score_cands")
        let psoCandsNAX = try hal.pipeline("qwg_emeans_qsa_score_cands_nax")
        let plen = MemoryLayout<QWCoarsePoolIndex.SelectParams>.stride

        for rows in [1, 2, 3, 4, 8] {
            let idxQ = try act.allocate(QWTensorShape([rows * 4 * 128], .f32))
            var idxQVals = [Float](repeating: 0, count: rows * 4 * 128)
            for i in 0..<idxQVals.count { idxQVals[i] = Float(Float16(0.3 * sin(Float(i * 11 + rows) * 0.17))) }
            arena.write(idxQ, from: idxQVals)
            let cScoreRef = try act.allocate(QWTensorShape([rows * numClusters], .i32))
            let cScoreNAX = try act.allocate(QWTensorShape([rows * numClusters], .i32))
            let cScoreNAX128 = try act.allocate(QWTensorShape([rows * numClusters], .i32))
            let histRef = try act.allocate(QWTensorShape([rows * 512], .i32))
            let histNAX = try act.allocate(QWTensorShape([rows * 512], .i32))
            let histNAX128 = try act.allocate(QWTensorShape([rows * 512], .i32))
            arena.write(cScoreRef, from: [UInt32](repeating: 0, count: rows * numClusters))
            arena.write(cScoreNAX, from: [UInt32](repeating: 0, count: rows * numClusters))
            arena.write(cScoreNAX128, from: [UInt32](repeating: 0, count: rows * numClusters))
            arena.write(histRef, from: [UInt32](repeating: 0, count: rows * 512))
            arena.write(histNAX, from: [UInt32](repeating: 0, count: rows * 512))
            arena.write(histNAX128, from: [UInt32](repeating: 0, count: rows * 512))
            var prm = QWCoarsePoolIndex.SelectParams(
                T: rows, pos0: pos0, indexDim: 128, budgetBlocks: topK, windowBlocks: 0,
                hasSink: false, writeCount: false, listStride: topK, rowStep: 1, maxRow: rows,
                clusterStride: numClusters, probeClusters: 64, candCap: candCap, idxHeads: 4)
            let (cb, enc) = try XCTUnwrap(hal.begin())
            enc.setComputePipelineState(psoCoarseRef)
            enc.bindTensors(idxQ, centroids, spans, cScoreRef, histRef, startIndex: 0)
            enc.setBytes(&prm, length: plen, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (numClusters + 255) / 256, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(psoCoarseNAX)
            enc.bindTensors(idxQ, centroids, spans, cScoreNAX, histNAX, startIndex: 0)
            enc.setBytes(&prm, length: plen, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (numClusters + 63) / 64, height: (rows + 7) / 8, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: rows <= 4 ? 64 : 128, height: 1, depth: 1))
            if rows <= 4 {
                enc.setComputePipelineState(psoCoarseNAX)
                enc.bindTensors(idxQ, centroids, spans, cScoreNAX128, histNAX128, startIndex: 0)
                enc.setBytes(&prm, length: plen, index: 5)
                enc.dispatchThreadgroups(MTLSize(width: (numClusters + 63) / 64, height: (rows + 7) / 8, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let sRef = arena.read(cScoreRef, as: UInt32.self, count: rows * numClusters)
            let sNAX = arena.read(cScoreNAX, as: UInt32.self, count: rows * numClusters)
            if rows <= 4 {
                let sNAX128 = arena.read(cScoreNAX128, as: UInt32.self, count: rows * numClusters)
                XCTAssertEqual(sNAX, sNAX128, "e-means coarse NAX TG=64 vs TG=128 must be 0-ULP bit-exact rows=\(rows)")
            }
            let fRef = sRef.map { Float(bitPattern: $0 ^ 0x8000_0000) }
            let fNAX = sNAX.map { Float(bitPattern: $0 ^ 0x8000_0000) }
            XCTAssertLessThan(Self.relErr(fNAX, fRef), 5e-3, "QSA e-means coarse NAX mismatch rows=\(rows)")
            for (usePolar, pBuf) in [(false, pooledFP16), (true, pooledLM4)] {
                let cState = try act.allocate(QWTensorShape([rows * 2], .i32))
                let cPools = try act.allocate(QWTensorShape([rows * candCap], .i32))
                let uRef = try act.allocate(QWTensorShape([rows * candCap], .i32))
                let uNAX = try act.allocate(QWTensorShape([rows * candCap], .i32))
                var cStateVals = [UInt32](repeating: 0, count: rows * 2)
                for r in 0..<rows { cStateVals[r * 2] = UInt32(candCount) }
                var cPoolVals = [UInt32](repeating: 0, count: rows * candCap)
                for r in 0..<rows {
                    for j in 0..<candCap { cPoolVals[r * candCap + j] = UInt32((r * 7 + j) % candCount) }
                }
                arena.write(cState, from: cStateVals)
                arena.write(cPools, from: cPoolVals)
                arena.write(uRef, from: [UInt32](repeating: 0, count: rows * candCap))
                arena.write(uNAX, from: [UInt32](repeating: 0, count: rows * candCap))
                var cPrm = QWCoarsePoolIndex.SelectParams(
                    T: rows, pos0: pos0, indexDim: 128, budgetBlocks: topK, windowBlocks: 0,
                    hasSink: false, writeCount: false, listStride: topK, rowStep: 1, maxRow: rows,
                    clusterStride: numClusters, probeClusters: 64, candCap: candCap, idxHeads: 4,
                    polarRmsByteOff: usePolar ? rmsOff : 0)
                let (cb2, enc2) = try XCTUnwrap(hal.begin())
                enc2.setComputePipelineState(psoCandsRef)
                enc2.bindTensors(idxQ, pBuf, cState, cPools, uRef, startIndex: 0)
                enc2.setBytes(&cPrm, length: plen, index: 5)
                enc2.dispatchThreadgroups(MTLSize(width: (candCount + 255) / 256, height: rows, depth: 1),
                                          threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc2.setComputePipelineState(psoCandsNAX)
                enc2.bindTensors(idxQ, pBuf, cState, cPools, uNAX, startIndex: 0)
                enc2.setBytes(&cPrm, length: plen, index: 5)
                enc2.dispatchThreadgroups(MTLSize(width: (candCount + 63) / 64, height: rows, depth: 1),
                                          threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                hal.end(cb2, enc2); cb2.waitUntilCompleted()
                XCTAssertNil(cb2.error)
                let gRef = arena.read(uRef, as: UInt32.self, count: rows * candCap).prefix(candCount)
                    .map { Float(bitPattern: $0 ^ 0x8000_0000) }
                let gNAX = arena.read(uNAX, as: UInt32.self, count: rows * candCap).prefix(candCount)
                    .map { Float(bitPattern: $0 ^ 0x8000_0000) }
                XCTAssertLessThan(Self.relErr(gNAX, gRef), 5e-3, "QSA e-means cands NAX mismatch rows=\(rows) polar=\(usePolar)")
            }
        }
    }

    func testQSAMZFMMALM4MatchesVecAndWideHeadChunking() throws {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true"
                || QWDeviceCaps.current?.supportsSimdgroupMMA != true,
            "MZF-QSA MMA parity tests require Apple Silicon simdgroup MMA"
        )
        let desc = try Self.makeDescriptor(heads: 16, kvHeads: 2, idxHeads: 4)
        XCTAssertEqual(QWQSACacheState.effectiveRuntimeMZFMode(
            descriptor: desc, isMetal4TensorCapable: false, supportsSimdgroupMMA: true, explicit: .auto), .off)
        XCTAssertEqual(QWQSACacheState.effectiveRuntimeMZFMode(
            descriptor: desc, isMetal4TensorCapable: false, supportsSimdgroupMMA: true, explicit: .polarNAX), .polarNAX)
        XCTAssertEqual(QWQSACacheState.effectiveRuntimeMZFMode(
            descriptor: desc, isMetal4TensorCapable: false, supportsSimdgroupMMA: true, explicit: .full), .polarNAX)
        XCTAssertEqual(QWQSACacheState.effectiveRuntimeMZFMode(
            descriptor: desc, isMetal4TensorCapable: false, supportsSimdgroupMMA: true, explicit: .exactNAX), .off)

        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 64 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let blocks = 140, topK = 16, pos0 = (blocks - 10) * 4
        let rmsOff = ((blocks * 64 + 255) & ~255)
        let pooled = try act.allocate(QWTensorShape([(rmsOff + blocks * 2 + 255) / 2], .f16))
        let pPtr = arena.cpuPointer(of: pooled)
        let cPtr = pPtr.assumingMemoryBound(to: UInt8.self)
        for b in 0..<blocks {
            for j in 0..<64 { cPtr[b * 64 + j] = UInt8(((b * 7 + j * 3) & 15) << 4 | ((b * 5 + j + 1) & 15)) }
        }
        let rPtr = pPtr.advanced(by: rmsOff).assumingMemoryBound(to: Float16.self)
        for b in 0..<blocks { rPtr[b] = Float16(0.5 + 0.08 * Float(b % 7)) }

        let vecPSO = try hal.pipeline("qwg_qsa_mzf_scores_lm4")
        let mmaPSO = try hal.pipeline("qwg_qsa_mzf_scores_mma_lm4")
        for rows in [4, 9, 16, 23, 32] {
            let maxBlocks = (pos0 + rows) >> 2
            let qBuf = try act.allocate(QWTensorShape([rows * 4 * 128], .f32))
            let sMMA = try act.allocate(QWTensorShape([rows * maxBlocks], .i32))
            let sVec = try act.allocate(QWTensorShape([rows * maxBlocks], .i32))
            arena.write(sMMA, from: [Int32](repeating: 0, count: rows * maxBlocks))
            arena.write(sVec, from: [Int32](repeating: 0, count: rows * maxBlocks))
            var qVals = [Float](repeating: 0, count: rows * 4 * 128)
            for i in 0..<qVals.count { qVals[i] = 0.35 * sin(Float(i * 13 + rows) * 0.17) }
            arena.write(qBuf, from: qVals)
            var prm = QWQSAEncoders.QSAMZFScoreParams(
                T: UInt32(rows), topK: UInt32(topK), pos0: UInt32(pos0),
                scoreStride: UInt32(maxBlocks), polarRmsByteOff: UInt32(rmsOff)
            )
            let (cb, enc) = try XCTUnwrap(hal.begin())
            enc.setComputePipelineState(mmaPSO)
            enc.bindTensors(qBuf, pooled, sMMA, startIndex: 0)
            enc.setBytes(&prm, length: MemoryLayout<QWQSAEncoders.QSAMZFScoreParams>.stride, index: 3)
            enc.dispatchThreadgroups(
                MTLSize(width: (maxBlocks + 31) / 32, height: (rows + 15) / 16, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
            enc.setComputePipelineState(vecPSO)
            enc.bindTensors(qBuf, pooled, sVec, startIndex: 0)
            enc.setBytes(&prm, length: MemoryLayout<QWQSAEncoders.QSAMZFScoreParams>.stride, index: 3)
            enc.dispatchThreadgroups(
                MTLSize(width: (maxBlocks + 255) / 256, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let got = arena.read(sMMA, as: Float.self, count: rows * maxBlocks)
            let ref = arena.read(sVec, as: Float.self, count: rows * maxBlocks)
            XCTAssertLessThan(Self.relErr(got, ref), 1e-3, "qwg_qsa_mzf_scores_mma_lm4 mismatch rows=\(rows)")
        }
    }

    func testQSAMZFWideHeadChunkingMatchesMMA() throws {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true"
                || QWDeviceCaps.current?.supportsSimdgroupMMA != true,
            "MZF-QSA MMA parity tests require Apple Silicon simdgroup MMA"
        )
        // Verify wide NI=20 (NI*DI = 2560 > 2048 TG buffer) head-chunked path in qwg_qsa_mzf_scores_lm4.
        let wideDesc = try Self.makeDescriptor(heads: 16, kvHeads: 2, idxHeads: 20)
        let wideHal = try QWHal(geometry: QWModelGeometry(descriptor: wideDesc))
        let wideArena = try QWArena(hal: wideHal, weights: 1 << 20, activations: 32 << 20, kv: 0, gdnStates: 0)
        let wAct = wideArena.activationsRegion()
        let wBlocks = 40, wTopK = 8, wPos0 = (wBlocks - 2) * 4, wRows = 2, wMaxB = (wPos0 + wRows) >> 2
        let wRmsOff = ((wBlocks * 64 + 255) & ~255)
        let wPooled = try wAct.allocate(QWTensorShape([(wRmsOff + wBlocks * 2 + 255) / 2], .f16))
        let wpPtr = wideArena.cpuPointer(of: wPooled)
        let wcPtr = wpPtr.assumingMemoryBound(to: UInt8.self)
        for b in 0..<wBlocks { for j in 0..<64 { wcPtr[b * 64 + j] = UInt8(((b * 3 + j) & 15) << 4 | ((b + j * 5) & 15)) } }
        let wrPtr = wpPtr.advanced(by: wRmsOff).assumingMemoryBound(to: Float16.self)
        for b in 0..<wBlocks { wrPtr[b] = Float16(0.4 + 0.05 * Float(b % 5)) }
        let wQ = try wAct.allocate(QWTensorShape([wRows * 20 * 128], .f32))
        let qHost = (0..<(wRows * 20 * 128)).map { 0.25 * cos(Float($0 * 7 + 1) * 0.13) }
        wideArena.write(wQ, from: qHost)
        let wVec = try wAct.allocate(QWTensorShape([wRows * wMaxB], .i32))
        let wMMA = try wAct.allocate(QWTensorShape([wRows * wMaxB], .i32))
        wideArena.write(wVec, from: [Int32](repeating: 0, count: wRows * wMaxB))
        wideArena.write(wMMA, from: [Int32](repeating: 0, count: wRows * wMaxB))
        var wPrm = QWQSAEncoders.QSAMZFScoreParams(
            T: UInt32(wRows), topK: UInt32(wTopK), pos0: UInt32(wPos0),
            scoreStride: UInt32(wMaxB), polarRmsByteOff: UInt32(wRmsOff)
        )
        let (cbW, encW) = try XCTUnwrap(wideHal.begin())
        encW.setComputePipelineState(try wideHal.pipeline("qwg_qsa_mzf_scores_lm4"))
        encW.bindTensors(wQ, wPooled, wVec, startIndex: 0)
        encW.setBytes(&wPrm, length: MemoryLayout<QWQSAEncoders.QSAMZFScoreParams>.stride, index: 3)
        encW.dispatchThreadgroups(MTLSize(width: 1, height: wRows, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encW.setComputePipelineState(try wideHal.pipeline("qwg_qsa_mzf_scores_mma_lm4"))
        encW.bindTensors(wQ, wPooled, wMMA, startIndex: 0)
        encW.setBytes(&wPrm, length: MemoryLayout<QWQSAEncoders.QSAMZFScoreParams>.stride, index: 3)
        encW.dispatchThreadgroups(MTLSize(width: (wMaxB + 31) / 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        wideHal.end(cbW, encW); cbW.waitUntilCompleted()
        XCTAssertNil(cbW.error)
        let gotWideVec = wideArena.read(wVec, as: Float.self, count: wRows * wMaxB)
        let gotWideMMA = wideArena.read(wMMA, as: Float.self, count: wRows * wMaxB)
        XCTAssertLessThan(Self.relErr(gotWideVec, gotWideMMA), 1e-3, "NI=20 (>2048 TG) head-chunked vec vs MMA mismatch")
    }
}
