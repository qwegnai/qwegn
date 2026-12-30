// FNMetalQSAMZFWave4Tests.swift — Wave 4 256d QSA (NI=16/4, DI=256) MZF-KV Polar-LM4
// allocation, prep/pool/NAX/MMA/vec scorer parity, wide e-means, and paired GPU microbench.

import Foundation
import Metal
import QWAlloc
@testable import QWAttn
import QWCore
@testable import QWEngine
import QWGEMM
import QWHAL
import QWQuant
import QWRope
import XCTest

final class FNMetalQSAMZFWave4Tests: XCTestCase {
    private static func make256dDescriptor(idxHeads: Int = 16) throws -> QWModelDescriptor {
        let obj: [String: Any] = [
            "model_type": "qwen4",
            "hidden_size": 128,
            "vocab_size": 256,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 65536,
            "eos_token_id": 255,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 128,
            "output_gate_type": "sigmoid",
            "indexer_n_heads": idxHeads,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 256,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "intermediate_size": 256,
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

    func testQSA256dCapabilitiesAdmissionAndLayoutRoundTrip() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "GPU test skipped on CI")
        let desc = try Self.make256dDescriptor(idxHeads: 16)
        XCTAssertTrue(QWQSACacheState.supportsMZF(descriptor: desc, isMetal4TensorCapable: true))
        XCTAssertTrue(QWQSACacheState.supportsMZF(
            descriptor: desc, isMetal4TensorCapable: false, supportsSimdgroupMMA: true))
        XCTAssertEqual(QWQSACacheState.effectiveRuntimeMZFMode(
            descriptor: desc, isMetal4TensorCapable: true, explicit: .auto), .polarNAX)
        XCTAssertEqual(QWQSACacheState.effectiveRuntimeMZFMode(
            descriptor: desc, isMetal4TensorCapable: true, explicit: .auto, subSampledBudget: true), .full)
        XCTAssertEqual(QWQSACacheState.effectiveRuntimeMZFMode(
            descriptor: desc, isMetal4TensorCapable: false, supportsSimdgroupMMA: true, explicit: .auto), .off)
        XCTAssertEqual(QWQSACacheState.effectiveRuntimeMZFMode(
            descriptor: desc, isMetal4TensorCapable: false, supportsSimdgroupMMA: true, explicit: .polarNAX), .polarNAX)

        let lay = QWQSACacheState.polarPooledLayout(blocks: 1024, indexHeadDim: 256)
        XCTAssertEqual(lay.rmsByteOff, 1024 * 128)
        XCTAssertEqual(lay.totalBytes, 1024 * 128 + 1024 * 2)

        let offBytes = QWQSAKVStorageMode.q4.perTokenBytes(descriptor: desc, mzfMode: .off)
        let polarBytes = QWQSAKVStorageMode.q4.perTokenBytes(descriptor: desc, mzfMode: .polarNAX)
        // 2 QSA layers (1 trunk + 1 min MTP reserve): saves (640 - 33) = 607 B/tok/layer = 1,214 B/tok.
        XCTAssertEqual(offBytes - polarBytes, 2 * (640 - 33))

        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 64 << 20, kv: 64 << 20, gdnStates: 0)
        let spec = FNAttnTestSpec(descriptor: desc)
        let st = try QWQSACacheState(
            arena: arena, mixer: spec, hidden: desc.hidden,
            capacity: 32_768, kvMode: .q4, mzfMode: .polarNAX
        )
        XCTAssertEqual(st.indexKRingCap, 16_384)
        XCTAssertEqual(st.pooledPolarRmsByteOff, 8192 * 128)
        let fnLay = QWHyperStreamRuntime.FNAttnKVLayout(st)
        XCTAssertTrue(fnLay.isMZFPolar)
        XCTAssertEqual(fnLay.polarNibbleBytes, 128)
        XCTAssertEqual(fnLay.poolBlockStride, 130)
        XCTAssertEqual(fnLay.polarPendingRowBytes, 512)

        let ringPtr = arena.cpuPointer(of: st.indexK).assumingMemoryBound(to: UInt16.self)
        for p in 9..<13 {
            for d in 0..<256 { ringPtr[p * 256 + d] = UInt16((p * 31 + d) & 0x7FFF) }
        }
        let tail = st.captureTrailingIndexKRows(arena: arena, tokenCount: 13)
        XCTAssertEqual(tail.count, 4 * 512)
        st.zeroIndexCacheTail(arena: arena, from: 0, to: 16)
        XCTAssertEqual(ringPtr[12 * 256 + 7], 0)
        tail.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            if let base = raw.baseAddress {
                _ = st.restoreTrailingIndexKRows(arena: arena, from: base, tokenCount: 13)
            }
        }
        for p in 9..<13 {
            for d in [0, 7, 127, 255] {
                XCTAssertEqual(ringPtr[p * 256 + d], UInt16((p * 31 + d) & 0x7FFF))
            }
        }
    }

    func testQSA256dPrepPoolNAXMMAAndVecScorersParity() throws {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true"
                || QWDeviceCaps.current?.supportsSimdgroupMMA != true,
            "256d MZF-QSA GPU test requires Apple Silicon"
        )
        for idxH in [4, 16] {
            try verify256dPipeline(idxHeads: idxH)
        }
    }

    private func verify256dPipeline(idxHeads: Int) throws {
        let desc = try Self.make256dDescriptor(idxHeads: idxHeads)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        let arena = try QWArena(hal: hal, weights: 4 << 20, activations: 96 << 20, kv: 96 << 20, gdnStates: 0)
        let spec = FNAttnTestSpec(descriptor: desc)
        let cap = 1024, histTokens = 600, blocks = histTokens / 4, topK = 32
        let stOff = try QWQSACacheState(
            arena: arena, mixer: spec, hidden: desc.hidden,
            capacity: cap, kvMode: .f16, mzfMode: .off)
        let stPolar = try QWQSACacheState(
            arena: arena, mixer: spec, hidden: desc.hidden,
            capacity: cap, kvMode: .f16, mzfMode: .polarNAX)
        let act = arena.activationsRegion()
        let iqOff = 0, ikOff = idxHeads * 256, rowStride = (idxHeads + 1) * 256
        let src = try act.allocate(QWTensorShape([histTokens * rowStride], .f32))
        let iqNorm = try act.allocate(QWTensorShape([256], .f32))
        let ikNorm = try act.allocate(QWTensorShape([256], .f32))
        arena.write(iqNorm, from: (0..<256).map { 1.0 + 0.05 * sin(Float($0) * 0.1) })
        arena.write(ikNorm, from: (0..<256).map { 1.0 + 0.05 * cos(Float($0) * 0.1) })
        var srcVals = [Float](repeating: 0, count: histTokens * rowStride)
        let needleBlock = 47
        for t in 0..<histTokens {
            let blk = t / 4
            let isNeedle = (blk == needleBlock)
            for h in 0...idxHeads {
                for d in 0..<256 {
                    let base = isNeedle
                        ? (2.5 * sin(Float(d) * 0.09 + 1.3))
                        : (0.35 * sin(Float(t * 17 + h * 11 + d * 3) * 0.13))
                    srcVals[t * rowStride + h * 256 + d] = base
                }
            }
        }
        arena.write(src, from: srcVals)
        let idxQOff = try act.allocate(QWTensorShape([histTokens * idxHeads * 256], .f32))
        let idxQPolar = try act.allocate(QWTensorShape([histTokens * idxHeads * 256], .f32))
        let psoCopyK = try hal.pipeline("qwg_cast_f32_to_f16")
        let kOnlyF32 = try act.allocate(QWTensorShape([histTokens * 256], .f32))
        var kOnly = [Float](repeating: 0, count: histTokens * 256)
        for t in 0..<histTokens {
            for d in 0..<256 { kOnly[t * 256 + d] = srcVals[t * rowStride + ikOff + d] }
        }
        arena.write(kOnlyF32, from: kOnly)

        let (cb0, enc0) = try XCTUnwrap(hal.begin())
        enc0.setComputePipelineState(psoCopyK)
        enc0.bindTensors(kOnlyF32, stOff.indexK, startIndex: 0)
        enc0.setUInt32s(histTokens * 256, startIndex: 2)
        enc0.dispatchThreadgroups(MTLSize(width: (histTokens * 256 + 255) / 256, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc0.bindTensors(kOnlyF32, stPolar.indexK, startIndex: 0)
        enc0.setUInt32s(histTokens * 256, startIndex: 2)
        enc0.dispatchThreadgroups(MTLSize(width: (histTokens * 256 + 255) / 256, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc0.memoryBarrier(scope: .buffers)
        try QWQSAEncoders.encodeStateIndexPrep(
            enc0, hal: hal, state: stOff, src: src, iqNorm: iqNorm, cos: stOff.cos, sin: stOff.sin,
            idxQ: idxQOff, rows: histTokens, pos0: 0, rowStride: rowStride, iqOff: iqOff, ikOff: ikOff)
        try QWQSAEncoders.encodeStateIndexPrep(
            enc0, hal: hal, state: stPolar, src: src, iqNorm: iqNorm, cos: stPolar.cos, sin: stPolar.sin,
            idxQ: idxQPolar, rows: histTokens, pos0: 0, rowStride: rowStride, iqOff: iqOff, ikOff: ikOff)
        enc0.memoryBarrier(scope: .buffers)
        try QWQSAEncoders.encodeStateIndexPool(
            enc0, hal: hal, state: stOff, ikNorm: ikNorm, startBlock: 0, blocks: blocks, compress: 4, rotaryDim: 64)
        try QWQSAEncoders.encodeStateIndexPool(
            enc0, hal: hal, state: stPolar, ikNorm: ikNorm, startBlock: 0, blocks: blocks, compress: 4, rotaryDim: 64)
        hal.end(cb0, enc0); cb0.waitUntilCompleted()
        XCTAssertNil(cb0.error)

        let rows = 9, pos0 = histTokens - rows
        let qOffSlice = idxQOff.slice(byteOffset: pos0 * idxHeads * 256 * 4, count: rows * idxHeads * 256, dtype: .f32)
        let qPolSlice = idxQPolar.slice(byteOffset: pos0 * idxHeads * 256 * 4, count: rows * idxHeads * 256, dtype: .f32)
        // Make last query strongly target needleBlock so we verify 100% needle selection recall.
        let needleQOff = idxQOff.slice(byteOffset: needleBlock * 4 * idxHeads * 256 * 4, count: idxHeads * 256, dtype: .f32)
        let needleQPol = idxQPolar.slice(byteOffset: needleBlock * 4 * idxHeads * 256 * 4, count: idxHeads * 256, dtype: .f32)
        arena.write(
            qOffSlice.slice(byteOffset: (rows - 1) * idxHeads * 256 * 4, count: idxHeads * 256, dtype: .f32),
            from: arena.read(needleQOff, as: Float.self, count: idxHeads * 256))
        arena.write(
            qPolSlice.slice(byteOffset: (rows - 1) * idxHeads * 256 * 4, count: idxHeads * 256, dtype: .f32),
            from: arena.read(needleQPol, as: Float.self, count: idxHeads * 256))

        let maxB = (pos0 + rows) / 4
        let sVec = try act.allocate(QWTensorShape([rows * maxB], .i32))
        let sMMA = try act.allocate(QWTensorShape([rows * maxB], .i32))
        let sNAX = try act.allocate(QWTensorShape([rows * maxB], .i32))
        let lOff = try act.allocate(QWTensorShape([rows * topK], .i32))
        let lPol = try act.allocate(QWTensorShape([rows * topK], .i32))
        for b in [sVec, sMMA, sNAX] { arena.write(b, from: [Int32](repeating: 0, count: rows * maxB)) }
        var prm = QWQSAEncoders.QSAMZFScoreParams(
            T: UInt32(rows), topK: UInt32(topK), pos0: UInt32(pos0),
            scoreStride: UInt32(maxB), polarRmsByteOff: UInt32(stPolar.pooledPolarRmsByteOff))
        let vecPSO = try hal.pipeline("qwg_qsa_mzf_scores_lm4")
        let mmaPSO = try hal.pipeline("qwg_qsa_mzf_scores_mma_lm4")
        let (cb1, enc1) = try XCTUnwrap(hal.begin())
        enc1.setComputePipelineState(vecPSO)
        enc1.bindTensors(qPolSlice, stPolar.pooled, sVec, startIndex: 0)
        enc1.setBytes(&prm, length: MemoryLayout<QWQSAEncoders.QSAMZFScoreParams>.stride, index: 3)
        enc1.dispatchThreadgroups(MTLSize(width: 1, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc1.setComputePipelineState(mmaPSO)
        enc1.bindTensors(qPolSlice, stPolar.pooled, sMMA, startIndex: 0)
        enc1.setBytes(&prm, length: MemoryLayout<QWQSAEncoders.QSAMZFScoreParams>.stride, index: 3)
        enc1.dispatchThreadgroups(MTLSize(width: (maxB + 31) / 32, height: (rows + 15) / 16, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        if hal.caps.isMetal4TensorCapable {
            let naxPSO = try hal.pipeline("qwg_qsa_mzf_scores_nax_lm4")
            enc1.setComputePipelineState(naxPSO)
            enc1.bindTensors(qPolSlice, stPolar.pooled, sNAX, startIndex: 0)
            enc1.setBytes(&prm, length: MemoryLayout<QWQSAEncoders.QSAMZFScoreParams>.stride, index: 3)
            enc1.dispatchThreadgroups(MTLSize(width: (maxB + 63) / 64, height: (rows + 7) / 8, depth: 1),
                                      threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        try QWQSAEncoders.encodeQSASelect(
            enc1, hal: hal, idxQ: qOffSlice, pooled: stOff.pooled, list: lOff,
            rows: rows, blockTopK: topK, pos0: pos0, scores: stOff.qsaScores,
            mzfMode: .off, polarRmsByteOff: 0)
        try QWQSAEncoders.encodeQSASelect(
            enc1, hal: hal, idxQ: qPolSlice, pooled: stPolar.pooled, list: lPol,
            rows: rows, blockTopK: topK, pos0: pos0, scores: stPolar.qsaScores,
            mzfMode: .polarNAX, polarRmsByteOff: stPolar.pooledPolarRmsByteOff)
        hal.end(cb1, enc1); cb1.waitUntilCompleted()
        XCTAssertNil(cb1.error)

        let refVec = arena.read(sVec, as: Float.self, count: rows * maxB)
        let gotMMA = arena.read(sMMA, as: Float.self, count: rows * maxB)
        XCTAssertLessThan(Self.relErr(gotMMA, refVec), 2e-3, "256d MMA vs vec mismatch idxHeads=\(idxHeads)")
        if hal.caps.isMetal4TensorCapable {
            let gotNAX = arena.read(sNAX, as: Float.self, count: rows * maxB)
            XCTAssertLessThan(Self.relErr(gotNAX, refVec), 2e-3, "256d NAX vs vec mismatch idxHeads=\(idxHeads)")
        }
        let selPolLast = Set(arena.read(lPol, as: Int32.self, count: rows * topK).suffix(topK).map(Int.init))
        XCTAssertTrue(selPolLast.contains(needleBlock), "256d MZF-QSA must select needleBlock=\(needleBlock)")
    }

    func testQSA256dWideEmeansClusterPolarLM4Parity() throws {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true"
                || QWDeviceCaps.current?.supportsSimdgroupMMA != true,
            "256d wide e-means GPU test requires Apple Silicon"
        )
        let desc = try Self.make256dDescriptor(idxHeads: 16)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 16 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let pools = QWCoarsePoolIndex.macroChunkPools
        let lay = QWQSACacheState.polarPooledLayout(blocks: pools, indexHeadDim: 256)
        let pooled = try act.allocate(QWTensorShape([lay.totalBytes / 2], .f16))
        let ptr = arena.cpuPointer(of: pooled)
        let cPtr = ptr.assumingMemoryBound(to: UInt8.self)
        for p in 0..<pools {
            let grp = p % 8
            for b in 0..<128 {
                let hi = UInt8((grp * 2 + b) & 15)
                let lo = UInt8((grp * 3 + b + 5) & 15)
                cPtr[p * 128 + b] = (hi << 4) | lo
            }
        }
        let rPtr = ptr.advanced(by: lay.rmsByteOff).assumingMemoryBound(to: Float16.self)
        for p in 0..<pools { rPtr[p] = Float16(0.8 + 0.15 * Float(p % 5)) }

        let pipes = try QWCoarsePoolIndex.Pipelines(hal: hal)
        let centroids = try act.allocate(QWTensorShape([64 * 256], .f16))
        let members = try act.allocate(QWTensorShape([pools / 2], .i32))
        let spans = try act.allocate(QWTensorShape([64], .i32))
        let csr = QWCoarsePoolIndex.LayerCSR(centroids: centroids, memberPools: members, clusterSpans: spans, maxMacros: 1)
        let (cb, enc) = try XCTUnwrap(hal.begin())
        QWCoarsePoolIndex.encodeClusterMacros(
            enc, pso: pipes.cluster1024, widePso: pipes.cluster1024Wide,
            pooledKeys: pooled, csr: csr, startMacro: 0, numMacros: 1,
            indexDim: 256, polarRmsByteOff: lay.rmsByteOff)
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let spanVals = arena.read(spans, as: UInt16.self, count: 128)
        let centVals = arena.read(centroids, as: Float16.self, count: 64 * 256).map(Float.init)
        var total = 0, nonEmpty = 0
        for j in 0..<64 {
            let cnt = Int(spanVals[j * 2 + 1])
            total += cnt
            if cnt > 0 {
                nonEmpty += 1
                var n2: Float = 0
                for d in 0..<256 {
                    let v = centVals[j * 256 + d]
                    XCTAssertTrue(v.isFinite)
                    n2 += v * v
                }
                XCTAssertEqual(sqrt(n2), 1.0, accuracy: 0.05)
            }
        }
        XCTAssertEqual(total, pools)
        XCTAssertGreaterThan(nonEmpty, 1)
    }

    func testQSA256dPairedScorerThroughputGate() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["QW_PERF_GATE"] == "1",
            "GPU microbenchmark gated by QW_PERF_GATE=1 (Law 14)"
        )
        let desc = try Self.make256dDescriptor(idxHeads: 16)
        let hal = try QWHal(geometry: QWModelGeometry(descriptor: desc))
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable, "NAX throughput benchmark requires Apple10")
        let blocks = 16_384, rows = 32, topK = 512, pos0 = blocks * 4 - rows
        let lay = QWQSACacheState.polarPooledLayout(blocks: blocks, indexHeadDim: 256)
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 64 << 20, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let q = try act.allocate(QWTensorShape([rows * 16 * 256], .f32))
        let poolF16 = try act.allocate(QWTensorShape([blocks * 256], .f16))
        let poolPol = try act.allocate(QWTensorShape([lay.totalBytes / 2], .f16))
        let scores = try act.allocate(QWTensorShape([rows * blocks], .i32))
        arena.write(q, from: (0..<(rows * 16 * 256)).map { 0.2 * sin(Float($0 % 97) * 0.1) })
        let f16PSO = try hal.pipeline("qwg_qsa_scores_tiled")
        let naxPSO = try hal.pipeline("qwg_qsa_mzf_scores_nax_lm4")
        let mmaPSO = try hal.pipeline("qwg_qsa_mzf_scores_mma_lm4")
        var prm = QWQSAEncoders.QSAMZFScoreParams(
            T: UInt32(rows), topK: UInt32(topK), pos0: UInt32(pos0),
            scoreStride: UInt32(blocks), polarRmsByteOff: UInt32(lay.rmsByteOff))
        let reps = 12

        func timeF16() throws -> Double {
            let (cb, enc) = try XCTUnwrap(hal.begin())
            for _ in 0..<reps {
                enc.setComputePipelineState(f16PSO)
                enc.bindTensors(q, poolF16, scores, startIndex: 0)
                enc.setUInt32s(rows, topK, pos0, blocks, startIndex: 3)
                enc.dispatchThreadgroups(MTLSize(width: blocks / 256, height: rows / 8, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            hal.end(cb, enc); cb.waitUntilCompleted()
            return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
        }
        func timeNAX() throws -> Double {
            let (cb, enc) = try XCTUnwrap(hal.begin())
            for _ in 0..<reps {
                enc.setComputePipelineState(naxPSO)
                enc.bindTensors(q, poolPol, scores, startIndex: 0)
                enc.setBytes(&prm, length: MemoryLayout<QWQSAEncoders.QSAMZFScoreParams>.stride, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: blocks / 64, height: rows / 8, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
            hal.end(cb, enc); cb.waitUntilCompleted()
            return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
        }
        func timeMMA() throws -> Double {
            let (cb, enc) = try XCTUnwrap(hal.begin())
            for _ in 0..<reps {
                enc.setComputePipelineState(mmaPSO)
                enc.bindTensors(q, poolPol, scores, startIndex: 0)
                enc.setBytes(&prm, length: MemoryLayout<QWQSAEncoders.QSAMZFScoreParams>.stride, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: blocks / 32, height: rows / 16, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            hal.end(cb, enc); cb.waitUntilCompleted()
            return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
        }
        for _ in 0..<3 { _ = try timeF16(); _ = try timeNAX(); _ = try timeMMA() }
        var f16Us: [Double] = [], naxUs: [Double] = [], mmaUs: [Double] = []
        for r in 0..<8 {
            if r % 2 == 0 {
                f16Us.append(try timeF16()); naxUs.append(try timeNAX()); mmaUs.append(try timeMMA())
            } else {
                mmaUs.append(try timeMMA()); naxUs.append(try timeNAX()); f16Us.append(try timeF16())
            }
        }
        let minF16 = f16Us.min() ?? 0, minNAX = naxUs.min() ?? 0, minMMA = mmaUs.min() ?? 0
        print(String(format: "[QSA-256d-64K T=32] FP16_tiled=%.1f us | Polar_NAX=%.1f us (%.2fx) | Polar_MMA=%.1f us (%.2fx)",
                     minF16, minNAX, minF16 / max(minNAX, 1e-3), minMMA, minF16 / max(minMMA, 1e-3)))
        XCTAssertLessThan(minNAX, minF16)
    }
}

private struct FNAttnTestSpec: QWQSAMixerSpec {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let indexHeads: Int
    let indexHeadDim: Int
    let rotaryDim: Int
    let compress: Int
    let blockTopK: Int
    let bankRows: Int
    let rope: QWRopeCPU

    init(descriptor d: QWModelDescriptor) {
        self.heads = d.qHeads
        self.kvHeads = d.kvHeads
        self.headDim = d.headDim
        self.indexHeads = d.indexerHeads ?? 16
        self.indexHeadDim = d.indexerHeadDim ?? 256
        self.rotaryDim = d.rotaryDims
        self.compress = d.indexerCompressRatio ?? 4
        self.blockTopK = (d.indexerBudget ?? 2048) / max(1, d.indexerCompressRatio ?? 4)
        self.bankRows = 2 * d.qHeads * d.headDim + 2 * d.kvHeads * d.headDim
            + ((d.indexerHeads ?? 16) + (d.indexerKvHeads ?? 1)) * (d.indexerHeadDim ?? 256)
        self.rope = QWRopeCPU(rotaryDim: d.rotaryDims, theta: d.ropeTheta)
    }
}
