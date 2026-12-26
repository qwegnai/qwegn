// QWHyV4EngramAndLatentTests.swift — Metal parity tests for Hy4.1 Engram head-norm/gate-add
// and LatentMoE .standard/Tile16 dispatch guards.
import Metal
import XCTest
@testable import QWAlloc
@testable import QWCore
@testable import QWHAL
@testable import QWEngine
@testable import QWHyperPLE

final class QWHyV4EngramAndLatentTests: XCTestCase {
    private static func makeGeometry(hidden: Int = 256) throws -> QWModelGeometry {
        let cfg: [String: Any] = [
            "model_type": "hy_v4_flash",
            "bos_token_id": 120000, "eos_token_id": 120025, "pad_token_id": 120002,
            "vocab_size": 512, "hidden_size": hidden, "intermediate_size": hidden * 2,
            "num_hidden_layers": 2,
            "layer_types": ["deepseek_sparse_attention", "sliding_attention"],
            "mlp_layer_types": ["dense", "sparse"],
            "num_attention_heads": 4, "num_key_value_heads": 4, "swa_num_attention_heads": 4,
            "head_dim": 64, "qk_nope_head_dim": 48, "qk_rope_head_dim": 16, "v_head_dim": 64,
            "kv_lora_rank": 64, "q_lora_rank": 64, "sliding_window": 128,
            "rms_norm_eps": 1e-5, "max_position_embeddings": 1024,
            "gated_mla": true, "learnable_sink": true, "sandwich_norm": true,
            "use_mla": true, "use_dsa": true,
            "n_routed_experts": 8, "n_shared_experts": 1, "num_experts_per_tok": 2,
            "moe_intermediate_size": 64, "routed_expert_hidden_size": 64,
            "enable_ihc": true, "hc_mult": 4, "hc_eps": 1e-6, "hc_magnitude": 2.0,
            "engram_layer_ids": [2], "engram_vocab_size": [1024],
            "engram_n_embed_per_ngram": 128, "engram_n_head_per_ngram": 2,
            "engram_max_ngram_size": 3, "engram_pad_id": 0,
            "engram_compressed_vocab_size": 512, "engram_seed": 0,
            "engram_layer_head_vocab_sizes": ["2": [[128, 128], [128, 128]]],
            "rope_parameters": [
                "deepseek_sparse_attention": ["rope_theta": 10000000, "rope_type": "default"],
                "sliding_attention": ["rope_theta": 10000, "rope_type": "default"],
            ],
        ]
        let desc = try QWModelDescriptor.decode(configJSON: try JSONSerialization.data(withJSONObject: cfg))
        return QWModelGeometry(descriptor: desc)
    }

    private func makeBuf(_ dev: any MTLDevice, _ vals: [Float], f16: Bool = false) throws -> any MTLBuffer {
        let b = try XCTUnwrap(dev.makeBuffer(length: max(256, vals.count * (f16 ? 2 : 4)), options: .storageModeShared))
        if f16 {
            let p = b.contents().bindMemory(to: Float16.self, capacity: vals.count)
            for i in 0..<vals.count { p[i] = Float16(vals[i]) }
        } else {
            let p = b.contents().bindMemory(to: Float.self, capacity: vals.count)
            for i in 0..<vals.count { p[i] = vals[i] }
        }
        return b
    }

    func testHyV4EngramHeadNormAndBiasedGateAddParity() throws {
        let h = 256, hc = 4, rows = 3, nCols = 4, hd = 64, eps: Float = 1e-5
        let geo = try Self.makeGeometry(hidden: h)
        let hal = try QWHal(geometry: geo, weightBasis: .standard)
        let pHN = try hal.pipeline("qwg_engram_hyv4_head_norm_f16")
        let pGA = try hal.pipeline("qwg_engram_hyv4_gate_add_f32")

        // 1. Per-head RMSNorm parity.
        let embVals = (0..<(rows * nCols * hd)).map { sin(Float($0 + 1) * 0.041) * 0.8 }
        let hnVals = (0..<(nCols * hd)).map { 0.7 + 0.3 * cos(Float($0) * 0.07) }
        let embBuf = try makeBuf(hal.device, embVals, f16: true)
        let hnBuf = try makeBuf(hal.device, hnVals)
        var nColsU = UInt32(nCols), hdU = UInt32(hd), epsF = eps
        do {
            let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            enc.setComputePipelineState(pHN)
            enc.setBuffer(embBuf, offset: 0, index: 0); enc.setBuffer(hnBuf, offset: 0, index: 1)
            enc.setBytes(&nColsU, length: 4, index: 2); enc.setBytes(&hdU, length: 4, index: 3)
            enc.setBytes(&epsF, length: 4, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: nCols, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)
        }
        let embOut = embBuf.contents().bindMemory(to: Float16.self, capacity: rows * nCols * hd)
        var maxHNErr: Float = 0
        for t in 0..<rows {
            for c in 0..<nCols {
                let base = (t * nCols + c) * hd
                var ss: Float = 0
                for d in 0..<hd { let v = Float(Float16(embVals[base + d])); ss += v * v }
                let rstd = 1.0 / (ss / Float(hd) + eps).squareRoot()
                for d in 0..<hd {
                    let ref = Float(Float16(embVals[base + d])) * rstd * hnVals[c * hd + d]
                    maxHNErr = max(maxHNErr, abs(Float(embOut[base + d]) - ref))
                }
            }
        }
        XCTAssertLessThan(maxHNErr, 2e-3, "Engram head_norm maxErr=\(maxHNErr)")

        // 2. Biased gate_add parity + imageMask[1] == 1 leaves row 1 untouched.
        let sVals = (0..<(rows * hc * h)).map { sin(Float($0 + 1) * 0.023) * 0.6 }
        let kvVals = (0..<(rows * (hc + 1) * h)).map { cos(Float($0 + 2) * 0.019) * 0.5 }
        let bVals = (0..<((hc + 1) * h)).map { sin(Float($0 + 3) * 0.037) * 0.1 }
        let nkVals = (0..<(hc * h)).map { 0.8 + 0.2 * sin(Float($0) * 0.05) }
        let nqVals = (0..<(hc * h)).map { 0.9 + 0.15 * cos(Float($0) * 0.06) }
        let pgVals = (0..<h).map { 1.0 + 0.25 * sin(Float($0) * 0.04) }
        let phVals = (0..<(hc * h)).map { 0.1 * sin(Float($0 + 5) * 0.03) }
        let sBuf = try makeBuf(hal.device, sVals)
        let kvBuf = try makeBuf(hal.device, kvVals, f16: true)
        let bBuf = try makeBuf(hal.device, bVals)
        let nkBuf = try makeBuf(hal.device, nkVals)
        let nqBuf = try makeBuf(hal.device, nqVals)
        let pgBuf = try makeBuf(hal.device, pgVals)
        let phBuf = try makeBuf(hal.device, phVals)
        let imBuf = try XCTUnwrap(hal.device.makeBuffer(length: 256, options: .storageModeShared))
        let imPtr = imBuf.contents().assumingMemoryBound(to: UInt8.self)
        imPtr[0] = 0; imPtr[1] = 1; imPtr[2] = 0
        var hU = UInt32(h), cU = UInt32(hc), flags: UInt32 = 1
        do {
            let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            enc.setComputePipelineState(pGA)
            enc.setBuffer(sBuf, offset: 0, index: 0); enc.setBuffer(kvBuf, offset: 0, index: 1)
            enc.setBuffer(bBuf, offset: 0, index: 2); enc.setBuffer(nkBuf, offset: 0, index: 3)
            enc.setBuffer(nqBuf, offset: 0, index: 4); enc.setBuffer(pgBuf, offset: 0, index: 5)
            enc.setBuffer(phBuf, offset: 0, index: 6); enc.setBuffer(imBuf, offset: 0, index: 7)
            enc.setBytes(&hU, length: 4, index: 8); enc.setBytes(&cU, length: 4, index: 9)
            enc.setBytes(&epsF, length: 4, index: 10); enc.setBytes(&flags, length: 4, index: 11)
            enc.dispatchThreadgroups(MTLSize(width: hc, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)
        }
        let sOut = sBuf.contents().bindMemory(to: Float.self, capacity: rows * hc * h)
        var maxGAErr: Float = 0
        for t in 0..<rows {
            for c in 0..<hc {
                let hBase = (t * hc + c) * h
                if t == 1 {
                    for d in 0..<h { maxGAErr = max(maxGAErr, abs(sOut[hBase + d] - sVals[hBase + d])) }
                    continue
                }
                let kBase = (t * (hc + 1) + c) * h, vBase = (t * (hc + 1) + hc) * h
                var hSq: Float = 0, kSq: Float = 0, vSq: Float = 0, dot: Float = 0
                for d in 0..<h {
                    let hv = sVals[hBase + d]
                    let kv = Float(Float16(kvVals[kBase + d])) + bVals[c * h + d]
                    let vv = Float(Float16(kvVals[vBase + d])) + bVals[hc * h + d]
                    hSq += hv * hv; kSq += kv * kv; vSq += vv * vv
                    dot += (hv * nqVals[c * h + d]) * (kv * nkVals[c * h + d])
                }
                let rstd = 1.0 / (hSq / Float(h) + eps).squareRoot() * (1.0 / (kSq / Float(h) + eps).squareRoot())
                let dv = dot * rstd / Float(h).squareRoot()
                let sg = 1.0 / (1.0 + exp(-(dv >= 0 ? 1 : -1) * max(abs(dv), 1e-6).squareRoot()))
                let vRstd = 1.0 / (vSq / Float(h) + eps).squareRoot()
                for d in 0..<h {
                    let vv = Float(Float16(kvVals[vBase + d])) + bVals[hc * h + d]
                    let mainSig = pgVals[d] * vv * vRstd
                    let ref = sVals[hBase + d] + (sg + phVals[c * h + d]) * mainSig
                    maxGAErr = max(maxGAErr, abs(sOut[hBase + d] - ref))
                }
            }
        }
        XCTAssertLessThan(maxGAErr, 5e-4, "Engram gate_add maxErr=\(maxGAErr)")
    }

    func testCompositeSparseStateRoundTripWithoutHCA() throws {
        let mlaSub = Data([0x01, 0x02, 0x03, 0x04, 0x05])
        let egState = QWEngramSessionState()
        egState.compressedHistory = [12, -1, 456, 7890]
        let egData = egState.snapshotData()
        let packed = QWEngineDriver.packCompositeSparseState(sub: mlaSub, hca: Data(), engram: egData)
        let unpacked = try XCTUnwrap(QWEngineDriver.unpackCompositeSparseState(packed))
        XCTAssertEqual(unpacked.sub, mlaSub)
        XCTAssertTrue(unpacked.hca.isEmpty)
        let restored = QWEngramSessionState()
        restored.restoreSnapshot(try XCTUnwrap(unpacked.engram))
        XCTAssertEqual(restored.compressedHistory, [12, -1, 456, 7890])
    }

    func testShouldMapQngramTablesHonorsUMAHeadroomAndExemptsSmallFixtures() {
        let hy41Bytes = 4 * 4_969_689_088 // ~18.51 GiB total across 4 shards (>4 GiB each)
        let mac128 = QWDeviceMemorySnapshot(physicalBytes: 128 << 30, reclaimableBytes: 100 << 30)
        let mapped = QWEngramRuntime.shouldMapQngramTables(
            totalBytes: hy41Bytes, streamNgrams: false, snapshot: mac128)
        XCTAssertTrue(mapped.map)
        XCTAssertNil(mapped.refuseReason)

        let streamed = QWEngramRuntime.shouldMapQngramTables(
            totalBytes: hy41Bytes, streamNgrams: true, snapshot: mac128)
        XCTAssertFalse(streamed.map)
        XCTAssertNil(streamed.refuseReason)

        let mac16 = QWDeviceMemorySnapshot(physicalBytes: 16 << 30, reclaimableBytes: 12 << 30)
        let refused = QWEngramRuntime.shouldMapQngramTables(
            totalBytes: hy41Bytes, streamNgrams: false, snapshot: mac16)
        XCTAssertFalse(refused.map)
        XCTAssertNotNil(refused.refuseReason)

        let tightLive = QWDeviceMemorySnapshot(physicalBytes: 128 << 30, reclaimableBytes: 16 << 30)
        let refusedLive = QWEngramRuntime.shouldMapQngramTables(
            totalBytes: hy41Bytes, streamNgrams: false, snapshot: tightLive)
        XCTAssertFalse(refusedLive.map)
        XCTAssertNotNil(refusedLive.refuseReason)

        let smallFixture = QWDeviceMemorySnapshot(physicalBytes: 8 << 30, reclaimableBytes: 1 << 30)
        let exempt = QWEngramRuntime.shouldMapQngramTables(
            totalBytes: 16 << 20, streamNgrams: false, snapshot: smallFixture)
        XCTAssertTrue(exempt.map)
        XCTAssertNil(exempt.refuseReason)
    }
}
