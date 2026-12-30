// QWMZFM1M4ParityTests.swift — Opt-in M1-M4 (Apple7-Apple9 Metal 3.2 simdgroup MMA)
// policy, pipeline-spec gating, Polar-LM4 MLA indexer MMA scorer, Polar INT8 k_pe
// MMA / Split-K parity, and simulated Apple8/Apple9 end-to-end tests.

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

final class QWMZFM1M4ParityTests: XCTestCase {
    private static let lm4LUT: [Float] = [
        -2.7324, -2.0684, -1.6182, -1.2559,
        -0.9424, -0.6567, -0.3879, -0.1284,
         0.1284,  0.3879,  0.6567,  0.9424,
         1.2559,  1.6182,  2.0684,  2.7324,
    ]

    private static let apple8Caps = QWDeviceCaps(
        name: "Apple M2 Max", familyApple7: true, familyApple8: true,
        familyApple9: false, familyApple10: false, familyApple11: false,
        unifiedMemory: true, maxWorkingSetBytes: 64 << 30, maxBufferLength: 32 << 30,
        gpuCores: 38, threadsPerTG: 1024, measuredReadBWBps: nil, measuredL2BWBps: nil,
        isSimulated: true
    )

    private static let apple10Caps = QWDeviceCaps(
        name: "Apple M5 Max", familyApple7: true, familyApple8: true,
        familyApple9: true, familyApple10: true, familyApple11: false,
        unifiedMemory: true, maxWorkingSetBytes: 96 << 30, maxBufferLength: 64 << 30,
        gpuCores: 40, threadsPerTG: 1024, measuredReadBWBps: nil, measuredL2BWBps: nil,
        isSimulated: true
    )

    private func skipUnlessMMA() throws {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true"
                || QWDeviceCaps.current?.supportsSimdgroupMMA != true,
            "MZF M1-M4 MMA parity tests require Apple Silicon simdgroup MMA"
        )
    }

    private static func makeDSAGeometry(idxHeads: Int = 32, idxTopK: Int = 16, window: Int = 4) throws -> QWModelGeometry {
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

    func testM1M4OptInPolicyClampingAndPipelineSpecs() throws {
        let geo = try Self.makeDSAGeometry(idxHeads: 32)
        XCTAssertEqual(QWMLAAttnOperator.effectiveMZFMode(
            geometry: geo, isMetal4TensorCapable: false, supportsSimdgroupMMA: true, explicit: .auto), .off)
        XCTAssertEqual(QWMLAAttnOperator.effectiveMZFMode(
            geometry: geo, isMetal4TensorCapable: false, supportsSimdgroupMMA: true, explicit: .polarNAX), .polarNAX)
        XCTAssertEqual(QWMLAAttnOperator.effectiveMZFMode(
            geometry: geo, isMetal4TensorCapable: false, supportsSimdgroupMMA: true, explicit: .zonocone), .polarNAX)
        XCTAssertEqual(QWMLAAttnOperator.effectiveMZFMode(
            geometry: geo, isMetal4TensorCapable: false, supportsSimdgroupMMA: true, explicit: .full), .polarNAX)
        XCTAssertEqual(QWMLAAttnOperator.effectiveMZFMode(
            geometry: geo, isMetal4TensorCapable: false, supportsSimdgroupMMA: true, explicit: .exactNAX), .off)
        XCTAssertEqual(QWMLAAttnOperator.effectiveMZFMode(
            geometry: geo, isMetal4TensorCapable: false, supportsSimdgroupMMA: true, explicit: .off), .off)

        let m1Off = QWMLAAttnOperator.perTokenSidecarBytes(
            geometry: geo, activeAttnLayers: 4, isMetal4TensorCapable: false, supportsSimdgroupMMA: true, explicitMZFMode: .auto)
        let m1Polar = QWMLAAttnOperator.perTokenSidecarBytes(
            geometry: geo, activeAttnLayers: 4, isMetal4TensorCapable: false, supportsSimdgroupMMA: true, explicitMZFMode: .polarNAX)
        XCTAssertLessThan(m1Polar, m1Off, "M1-M4 opt-in Polar sidecars must report reduced per-token bytes")

        let a8Specs = QWMLAAttnOperator.requiredPipelineSpecs(halCaps: Self.apple8Caps, isDSA: true, hasIndexer: true, hasSub2SHVQ: false)
        XCTAssertTrue(a8Specs.contains(QWHalPipelineSpec(name: "qwg_mla_indexer_score_mma_lm4")))
        XCTAssertTrue(a8Specs.contains(QWHalPipelineSpec(name: "qwg_mla_dsa_sparse_attn_mma_split", polarKPe: true)))
        XCTAssertTrue(a8Specs.contains(QWHalPipelineSpec(name: "qwg_mla_mzf_pack_sidecars")))

        let a10Specs = QWMLAAttnOperator.requiredPipelineSpecs(halCaps: Self.apple10Caps, isDSA: true, hasIndexer: true, hasSub2SHVQ: false)
        XCTAssertFalse(a10Specs.contains(QWHalPipelineSpec(name: "qwg_mla_indexer_score_mma_lm4")))
        XCTAssertFalse(a10Specs.contains(QWHalPipelineSpec(name: "qwg_mla_dsa_sparse_attn_mma_split", polarKPe: true)))
    }

    func testMLAIndexerScoreMMALM4MatchesFP16Reference() throws {
        try skipUnlessMMA()
        let geo = try Self.makeDSAGeometry(idxHeads: 32)
        let hal = try QWHal(geometry: geo)
        let psoF16 = try hal.pipeline("qwg_mla_indexer_score_mma")
        let psoLM4 = try hal.pipeline("qwg_mla_indexer_score_mma_lm4")
        let pools = 140, qCh = 32, idxD = 128

        let rmsOff = ((pools * 64 + 255) & ~255)
        let polarBuf = hal.device.makeBuffer(length: rmsOff + pools * 2 + 256, options: .storageModeShared)!
        let cPtr = polarBuf.contents().assumingMemoryBound(to: UInt8.self)
        let rPtr = polarBuf.contents().advanced(by: rmsOff).assumingMemoryBound(to: Float16.self)
        var fp16Keys = [Float](repeating: 0, count: pools * idxD)
        for p in 0..<pools {
            let rms = Float16(0.45 + 0.09 * Float(p % 7))
            rPtr[p] = rms
            for j in 0..<64 {
                let lo = (p * 5 + j * 3 + 1) & 15
                let hi = (p * 7 + j * 5 + 2) & 15
                cPtr[p * 64 + j] = UInt8((hi << 4) | lo)
                fp16Keys[p * idxD + j * 2] = Float(Float16(Self.lm4LUT[lo]) * rms)
                fp16Keys[p * idxD + j * 2 + 1] = Float(Float16(Self.lm4LUT[hi]) * rms)
            }
        }
        let kF16 = Self.makeF16Buf(hal, fp16Keys)
        let kPolar = QWTensorValue(region: QWMRegion(buffer: polarBuf, base: 0, length: polarBuf.length), offset: 0, shape: QWTensorShape([pools, 32], .f16))

        for idxH in [16, 32, 64] {
            for expand in [false, true] {
                let poolShift = expand ? 2 : 0
                let win = expand ? 0 : 4
                let topK = 16
                let expandFlag: UInt32 = expand ? 0x2000 : 0
                let packedH = UInt32(idxH & 0xFF) | 0x1000 | expandFlag | (UInt32(poolShift) << 8) | (UInt32(win) << 16)
                for T in [1, 4, 16] {
                    let pos0 = expand ? (pools * 4 - T - 4) : (pools - T)
                    let stride = qCh + idxH * idxD
                    let qBuf = Self.makeF16Buf(hal, Self.detVals(T * stride, seed: UInt64(900 + idxH * 13 + T)))
                    let wBuf = Self.makeF32Buf(hal, Self.detVals(T * idxH, seed: UInt64(1900 + idxH * 7 + T), scale: 1.0))
                    let sF16 = Self.makeF32Buf(hal, [Float](repeating: 0, count: T * pools))
                    let sLM4 = Self.makeF32Buf(hal, [Float](repeating: 0, count: T * pools))
                    var prm = QWMLAAttnOperator.IndexerParams(
                        T: UInt32(T), pos0: UInt32(pos0), qChannels: UInt32(qCh),
                        idxHeads: packedH, idxDim: UInt32(idxD), topKPools: UInt32(topK),
                        listStride: 64, scoreStride: UInt32(pools)
                    )
                    var rmsU = UInt32(rmsOff)
                    let midPools = expand ? ((pos0 + T - 1) >> poolShift) : (((pos0 + T) >> poolShift) - win)
                    let grid = MTLSize(width: (midPools + 63) / 64, height: T, depth: 1)
                    let tg = MTLSize(width: 256, height: 1, depth: 1)
                    let (cb, enc) = try XCTUnwrap(hal.begin())
                    enc.setComputePipelineState(psoF16)
                    qBuf.bind(enc, index: 0); wBuf.bind(enc, index: 1); kF16.bind(enc, index: 2); sF16.bind(enc, index: 3)
                    enc.setBytes(&prm, length: MemoryLayout<QWMLAAttnOperator.IndexerParams>.stride, index: 6)
                    enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
                    enc.setComputePipelineState(psoLM4)
                    qBuf.bind(enc, index: 0); wBuf.bind(enc, index: 1); kPolar.bind(enc, index: 2); sLM4.bind(enc, index: 3)
                    enc.setBytes(&rmsU, length: 4, index: 5)
                    enc.setBytes(&prm, length: MemoryLayout<QWMLAAttnOperator.IndexerParams>.stride, index: 6)
                    enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
                    hal.end(cb, enc); cb.waitUntilCompleted()
                    XCTAssertNil(cb.error)
                    let ref = sF16.region.pointer.assumingMemoryBound(to: Float.self)
                    let got = sLM4.region.pointer.assumingMemoryBound(to: Float.self)
                    var maxErr: Float = 0
                    for r in 0..<T {
                        let mRow = expand ? ((pos0 + r) >> poolShift) : (((pos0 + r + 1) >> poolShift) - win)
                        for p in 0..<min(pools, mRow) {
                            maxErr = max(maxErr, abs(got[r * pools + p] - ref[r * pools + p]))
                        }
                    }
                    XCTAssertLessThan(maxErr, 1e-3, "qwg_mla_indexer_score_mma_lm4 mismatch idxH=\(idxH) T=\(T) expand=\(expand) maxErr=\(maxErr)")
                }
            }
        }
    }

    func testMLADSASparseAttnMMAAndSplitPolarKPeParity() throws {
        try skipUnlessMMA()
        let geo = try Self.makeDSAGeometry(idxHeads: 32, idxTopK: 32, window: 4)
        let hal = try QWHal(geometry: geo)
        let psoMMA = try hal.pipeline("qwg_mla_dsa_sparse_attn_mma")
        let psoSplitF16 = try hal.pipeline("qwg_mla_dsa_sparse_attn_mma_split")
        let psoSplitPolar = try hal.pipeline("qwg_mla_dsa_sparse_attn_mma_split", polarKPe: true)
        let psoCombine = try hal.pipeline("qwg_mla_dsa_sparse_attn_combine")
        let T = 16, pos0 = 40, seqLen = pos0 + T, qH = 16, kvRank = 512, ropeD = 64, qRopeOff = qH * 192, qStride = qH * 256
        let nSplits = 4

        let scaleOff = ((seqLen * 64 + 255) & ~255)
        let kPePolarBuf = hal.device.makeBuffer(length: scaleOff + seqLen * 2 + 256, options: .storageModeShared)!
        let q8P = kPePolarBuf.contents().assumingMemoryBound(to: Int8.self)
        let scP = kPePolarBuf.contents().advanced(by: scaleOff).assumingMemoryBound(to: Float16.self)
        var kPeF16Vals = [Float](repeating: 0, count: seqLen * ropeD)
        for tok in 0..<seqLen {
            let sc = Float16(0.015 + 0.002 * Float(tok % 5))
            scP[tok] = sc
            for r in 0..<ropeD {
                let q = Int8(((tok * 11 + r * 7) % 199) - 99)
                q8P[tok * ropeD + r] = q
                kPeF16Vals[tok * ropeD + r] = Float(Float16(q) * sc)
            }
        }
        let kPeF16 = Self.makeF16Buf(hal, kPeF16Vals)
        let kPePolar = QWTensorValue(region: QWMRegion(buffer: kPePolarBuf, base: 0, length: kPePolarBuf.length), offset: 0, shape: QWTensorShape([seqLen, ropeD], .f16))
        let qAbs = Self.makeF16Buf(hal, Self.detVals(T * qH * kvRank, seed: 3101, scale: 0.25))
        let qFull = Self.makeF16Buf(hal, Self.detVals(T * qStride, seed: 3102, scale: 0.25))
        let sink = Self.makeF32Buf(hal, [Float](repeating: -Float.infinity, count: qH))
        let blockList = Self.makeF32Buf(hal, [Float](repeating: 0, count: T * 64))
        let listPtr = blockList.region.pointer.assumingMemoryBound(to: Int32.self)
        for r in 0..<T { for k in 0..<36 { listPtr[r * 64 + k] = Int32((r + k) % (pos0 + r + 1)) } }

        for kvMode in [QWKVMode.f16, .q8, .q4] {
            let pBytes = QWKVCache.pageBytes(mode: kvMode, geometry: geo)
            let arena = try QWArena(hal: hal, weights: 0, activations: 0,
                                    kv: pBytes * 4 + QWKVCache.tableSlotBytes * 4 * QWKVCache.maxSeqs, gdnStates: 4096)
            let cache = try QWKVCache(hal: hal, arena: arena, layers: [0], mode: kvMode, geometry: geo)
            let seq = try cache.allocate(promptTokens: seqLen)
            let kv = try cache.layerViews(seq, layer: 0)
            let kvCode = QWMLAAttnOperator.kvModeCode(kvMode)

            let outMMAF16 = Self.makeF16Buf(hal, [Float](repeating: 0, count: T * qH * kvRank))
            let outMMAPolar = Self.makeF16Buf(hal, [Float](repeating: 0, count: T * qH * kvRank))
            let outSplitF16 = Self.makeF16Buf(hal, [Float](repeating: 0, count: T * qH * kvRank))
            let outSplitPolar = Self.makeF16Buf(hal, [Float](repeating: 0, count: T * qH * kvRank))
            let partO = Self.makeF16Buf(hal, [Float](repeating: 0, count: T * nSplits * qH * kvRank))
            let partML = Self.makeF32Buf(hal, [Float](repeating: 0, count: T * nSplits * qH * 2))

            func makeParams(_ polarOff: Int) -> QWMLAAttnOperator.DSASparseAttnParams {
                QWMLAAttnOperator.DSASparseAttnParams(
                    T: UInt32(T), pos0: UInt32(pos0), qHeads: UInt32(qH), headDim: 256,
                    kvLoraRank: UInt32(kvRank), topK: 32, windowTokens: 4, listStride: 64,
                    kvMode: kvCode, ropeDim: UInt32(ropeD), qRopeOffset: UInt32(qRopeOff),
                    qFullStride: UInt32(qStride), hasSink: UInt32(polarOff),
                    softmaxScale: 0.0625, kPeRingMask: 0
                )
            }
            var pF16 = makeParams(0), pPol = makeParams(scaleOff), nSpU = UInt32(nSplits)
            let (cb, enc) = try XCTUnwrap(hal.begin())
            for (kpe, out, prm) in [(kPeF16, outMMAF16, pF16), (kPePolar, outMMAPolar, pPol)] {
                var pCopy = prm
                enc.setComputePipelineState(psoMMA)
                qAbs.bind(enc, index: 0); kv.k.pool.bindTo(enc, index: 1); kv.v.pool.bindTo(enc, index: 2)
                kv.k.table.bind(enc, index: 3); kv.v.table.bind(enc, index: 4); blockList.bind(enc, index: 5)
                out.bind(enc, index: 6); enc.setBytes(&pCopy, length: MemoryLayout<QWMLAAttnOperator.DSASparseAttnParams>.stride, index: 7)
                qFull.bind(enc, index: 8); kpe.bind(enc, index: 9); sink.bind(enc, index: 10)
                enc.dispatchThreadgroups(MTLSize(width: T, height: qH / 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            for (pso, kpe, out, prm) in [(psoSplitF16, kPeF16, outSplitF16, pF16), (psoSplitPolar, kPePolar, outSplitPolar, pPol)] {
                var pCopy = prm
                enc.setComputePipelineState(pso)
                qAbs.bind(enc, index: 0); kv.k.pool.bindTo(enc, index: 1); kv.v.pool.bindTo(enc, index: 2)
                kv.k.table.bind(enc, index: 3); kv.v.table.bind(enc, index: 4); blockList.bind(enc, index: 5)
                partO.bind(enc, index: 6); enc.setBytes(&pCopy, length: MemoryLayout<QWMLAAttnOperator.DSASparseAttnParams>.stride, index: 7)
                partML.bind(enc, index: 8); qFull.bind(enc, index: 9); kpe.bind(enc, index: 10); sink.bind(enc, index: 11)
                enc.dispatchThreadgroups(MTLSize(width: T, height: qH / 16, depth: nSplits), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
                enc.setComputePipelineState(psoCombine)
                partO.bind(enc, index: 0); partML.bind(enc, index: 1); out.bind(enc, index: 2)
                enc.setBytes(&pCopy, length: MemoryLayout<QWMLAAttnOperator.DSASparseAttnParams>.stride, index: 3)
                enc.setBytes(&nSpU, length: 4, index: 4); sink.bind(enc, index: 5)
                enc.dispatchThreadgroups(MTLSize(width: T * qH, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
            }
            hal.end(cb, enc); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)

            let n = T * qH * kvRank
            let a1 = outMMAF16.region.pointer.assumingMemoryBound(to: UInt16.self)
            let b1 = outMMAPolar.region.pointer.assumingMemoryBound(to: UInt16.self)
            let a2 = outSplitF16.region.pointer.assumingMemoryBound(to: UInt16.self)
            let b2 = outSplitPolar.region.pointer.assumingMemoryBound(to: UInt16.self)
            var mmaErr: Float = 0, splitErr: Float = 0
            for i in 0..<n {
                mmaErr = max(mmaErr, abs(Float(Float16(bitPattern: a1[i])) - Float(Float16(bitPattern: b1[i]))))
                splitErr = max(splitErr, abs(Float(Float16(bitPattern: a2[i])) - Float(Float16(bitPattern: b2[i]))))
            }
            XCTAssertLessThan(mmaErr, 1e-3, "MMA Polar k_pe mismatch kv=\(kvMode) err=\(mmaErr)")
            XCTAssertLessThan(splitErr, 1e-3, "MMA Split Polar k_pe mismatch kv=\(kvMode) err=\(splitErr)")
        }
    }

    func testSimulatedM1M4OperatorPrefillDecodeAndFreezeParity() throws {
        try skipUnlessMMA()
        let geo = try Self.makeDSAGeometry(idxHeads: 32, idxTopK: 16, window: 4)
        let hal = try QWHal(geometry: geo)
        try XCTSkipIf(hal.caps.isMetal4TensorCapable, "Simulated M1-M4 E2E test runs under QW_SIMULATE_GPU_FAMILY=apple8|apple9")

        let specs = QWMLAAttnOperator.requiredPipelineSpecs(halCaps: hal.caps, isDSA: true, hasIndexer: true, hasSub2SHVQ: false)
        _ = try hal.prewarm(specs: specs)
        hal.freezePipelines()
        let opAuto = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 256, maxPrefillChunk: 32, hasSub2KVBL: false, mzfMode: .auto)
        XCTAssertEqual(opAuto.mzfMode, .off, "M1-M4 .auto must remain .off until physical M1-M4 A/B")

        let opPolar = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 256, maxPrefillChunk: 32, hasSub2KVBL: false, mzfMode: .polarNAX)
        XCTAssertEqual(opPolar.mzfMode, .polarNAX, "M1-M4 opt-in .polarNAX must activate")
        XCTAssertGreaterThan(opPolar.layers[0].pooledPolarRmsByteOff, 0)
        XCTAssertGreaterThan(opPolar.layers[0].kPePolarScaleByteOff, 0)
        XCTAssertEqual(hal.postFreezeMissCount, 0, "Zero post-freeze PSO misses on M1-M4 init: \(hal.postFreezeMissedKeys)")

        let qH = 16, qL = 64, kvL = 512, nopeD = 192, ropeD = 64, vD = 256, idxH = 32, idxD = 128, H = 128, outCols = qH * vD
        let qbRows = qH * (nopeD + ropeD) + idxH * idxD, kvbRows = qH * (nopeD + vD)
        let qB = QWWeightView(blocks: Self.makeF16Buf(hal, Self.detVals(qbRows * qL, seed: 5001, scale: 0.12)), n: qbRows, k: qL, containerKind: .f16)!
        let kvB = QWWeightView(blocks: Self.makeF16Buf(hal, Self.detVals(kvbRows * kvL, seed: 5002, scale: 0.08)), n: kvbRows, k: kvL, containerKind: .f16)!
        let mlaW = QWMLAAttnOperator.LayerWeights(
            qANormW: Self.makeF16Buf(hal, Self.detVals(qL, seed: 5003, scale: 0.2).map { 1.0 + $0 }),
            kvANormW: Self.makeF16Buf(hal, Self.detVals(kvL, seed: 5004, scale: 0.2).map { 1.0 + $0 }),
            kNormW: Self.makeF16Buf(hal, Self.detVals(idxD, seed: 5005, scale: 0.2).map { 1.0 + $0 }),
            kNormB: Self.makeF16Buf(hal, [Float](repeating: 0, count: idxD)),
            wGateWeights: Self.makeF16Buf(hal, Self.detVals(idxH * H, seed: 5006, scale: 0.5)),
            ape: nil, qBProj: qB, kvBProj: kvB, hasOGate: true,
            oGateF16: Self.makeF16Buf(hal, Self.detVals(outCols * H, seed: 5007, scale: 0.2)),
            alphaQ: 0.5, alphaKV: 0.5, indexerKNormIsRMS: true, softmaxScaleOverride: 0.13086058
        )
        let pBytes = QWKVCache.pageBytes(mode: .q4, geometry: geo)
        let arena = try QWArena(hal: hal, weights: 0, activations: 0,
                                kv: pBytes * 8 + QWKVCache.tableSlotBytes * 8 * QWKVCache.maxSeqs, gdnStates: 4096)
        let cache = try QWKVCache(hal: hal, arena: arena, layers: [0], mode: .q4, geometry: geo)
        let seqA = try cache.allocate(promptTokens: 64), seqB = try cache.allocate(promptTokens: 64)

        func runStep(_ op: QWMLAAttnOperator, seq: QWKVHandle, pos0: Int, rows: Int, seed: UInt64) throws -> [Float] {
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
            return (0..<(rows * outCols)).map { Float(Float16(bitPattern: p[$0])) }
        }
        _ = try runStep(opAuto, seq: seqA, pos0: 0, rows: 32, seed: 6001)
        _ = try runStep(opPolar, seq: seqB, pos0: 0, rows: 32, seed: 6001)
        let preA = try runStep(opAuto, seq: seqA, pos0: 32, rows: 16, seed: 6010)
        let preB = try runStep(opPolar, seq: seqB, pos0: 32, rows: 16, seed: 6010)
        let decA = try runStep(opAuto, seq: seqA, pos0: 48, rows: 1, seed: 6020)
        let decB = try runStep(opPolar, seq: seqB, pos0: 48, rows: 1, seed: 6020)
        XCTAssertTrue(preB.allSatisfy { $0.isFinite } && decB.allSatisfy { $0.isFinite })
        var numP: Double = 0, denP: Double = 0, numD: Double = 0, denD: Double = 0
        for i in 0..<preA.count { let d = Double(preB[i] - preA[i]); numP += d * d; denP += Double(preA[i]) * Double(preA[i]) }
        for i in 0..<decA.count { let d = Double(decB[i] - decA[i]); numD += d * d; denD += Double(decA[i]) * Double(decA[i]) }
        XCTAssertLessThan(sqrt(numP / max(1e-20, denP)), 8e-2, "Simulated M1-M4 prefill MZF-Polar vs off mismatch")
        XCTAssertLessThan(sqrt(numD / max(1e-20, denD)), 8e-2, "Simulated M1-M4 decode MZF-Polar vs off mismatch")
        let mlaMisses = hal.postFreezeMissedKeys.filter { $0.contains("mla_") || $0.contains("emeans_") }
        XCTAssertTrue(mlaMisses.isEmpty, "Zero post-freeze MLA PSO misses allowed on simulated M1-M4: \(mlaMisses)")
    }

    func testFlashIndexerPolarLM4SynergyParity() throws {
        try skipUnlessMMA()
        let geo = try Self.makeDSAGeometry(idxHeads: 64, idxTopK: 16, window: 4)
        let hal = try QWHal(geometry: geo)
        let specs = QWMLAAttnOperator.requiredPipelineSpecs(halCaps: hal.caps, isDSA: true, hasIndexer: true, hasSub2SHVQ: false)
        _ = try hal.prewarm(specs: specs)
        hal.freezePipelines()

        let opOff = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 256, maxPrefillChunk: 32, hasSub2KVBL: false, mzfMode: .off)
        let opPolar = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 256, maxPrefillChunk: 32, hasSub2KVBL: false, mzfMode: .polarNAX)
        opOff.flashIndexerEnabled = true
        opPolar.flashIndexerEnabled = true
        XCTAssertEqual(opPolar.mzfMode, .polarNAX)

        let qH = 16, qL = 64, kvL = 512, nopeD = 192, ropeD = 64, vD = 256, idxH = 64, idxD = 128, H = 128, outCols = qH * vD
        let qbRows = qH * (nopeD + ropeD) + idxH * idxD, kvbRows = qH * (nopeD + vD)
        let qB = QWWeightView(blocks: Self.makeF16Buf(hal, Self.detVals(qbRows * qL, seed: 7001, scale: 0.12)), n: qbRows, k: qL, containerKind: .f16)!
        let kvB = QWWeightView(blocks: Self.makeF16Buf(hal, Self.detVals(kvbRows * kvL, seed: 7002, scale: 0.08)), n: kvbRows, k: kvL, containerKind: .f16)!
        let mlaW = QWMLAAttnOperator.LayerWeights(
            qANormW: Self.makeF16Buf(hal, Self.detVals(qL, seed: 7003, scale: 0.2).map { 1.0 + $0 }),
            kvANormW: Self.makeF16Buf(hal, Self.detVals(kvL, seed: 7004, scale: 0.2).map { 1.0 + $0 }),
            kNormW: Self.makeF16Buf(hal, Self.detVals(idxD, seed: 7005, scale: 0.2).map { 1.0 + $0 }),
            kNormB: Self.makeF16Buf(hal, [Float](repeating: 0, count: idxD)),
            wGateWeights: Self.makeF16Buf(hal, Self.detVals(idxH * H, seed: 7006, scale: 0.5)),
            ape: nil, qBProj: qB, kvBProj: kvB, hasOGate: true,
            oGateF16: Self.makeF16Buf(hal, Self.detVals(outCols * H, seed: 7007, scale: 0.2)),
            flashGateW: Self.makeF16Buf(hal, Self.detVals(idxH * H, seed: 7008, scale: 0.2)),
            flashBias: Self.makeF32Buf(hal, Self.detVals(idxH, seed: 7009, scale: 0.4)),
            alphaQ: 0.5, alphaKV: 0.5, indexerKNormIsRMS: true, softmaxScaleOverride: 0.13086058
        )
        let pBytes = QWKVCache.pageBytes(mode: .q4, geometry: geo)
        let arena = try QWArena(hal: hal, weights: 0, activations: 0,
                                kv: pBytes * 8 + QWKVCache.tableSlotBytes * 8 * QWKVCache.maxSeqs, gdnStates: 4096)
        let cache = try QWKVCache(hal: hal, arena: arena, layers: [0], mode: .q4, geometry: geo)
        let seqOff = try cache.allocate(promptTokens: 64), seqPol = try cache.allocate(promptTokens: 64)

        func runPrefill(_ op: QWMLAAttnOperator, seq: QWKVHandle, pos0: Int, rows: Int, seed: UInt64) throws -> [Float] {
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
            return (0..<(rows * outCols)).map { Float(Float16(bitPattern: p[$0])) }
        }
        _ = try runPrefill(opOff, seq: seqOff, pos0: 0, rows: 32, seed: 7100)
        _ = try runPrefill(opPolar, seq: seqPol, pos0: 0, rows: 32, seed: 7100)
        let outOff = try runPrefill(opOff, seq: seqOff, pos0: 32, rows: 16, seed: 7110)
        let outPol = try runPrefill(opPolar, seq: seqPol, pos0: 32, rows: 16, seed: 7110)
        XCTAssertTrue(outPol.allSatisfy(\.isFinite) && outPol.contains(where: { abs($0) > 1e-4 }))
        var num: Double = 0, den: Double = 0
        for i in 0..<outOff.count { let d = Double(outPol[i] - outOff[i]); num += d * d; den += Double(outOff[i]) * Double(outOff[i]) }
        XCTAssertLessThan(sqrt(num / max(1e-20, den)), 8e-2, "FlashIndexer + Polar-LM4 synergy mismatch vs FP16 FlashIndexer")
        let cnt = Int(opPolar.region.pointer.advanced(by: opPolar.blockCountScratch.offset).assumingMemoryBound(to: Int32.self)[15])
        XCTAssertEqual(cnt, 20, "FlashIndexer + Polar-LM4 must select exact topK+window=20 blocks")
        let mlaMisses = hal.postFreezeMissedKeys.filter { $0.contains("mla_") || $0.contains("emeans_") }
        XCTAssertTrue(mlaMisses.isEmpty, "Zero post-freeze MLA PSO misses allowed for FlashIndexer+Polar: \(mlaMisses)")
    }
}
