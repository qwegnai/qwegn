// QWHyV4MLATests.swift — Metal parity tests for heterogeneous 32h/64h MLA, 1024-slot kPe ring,
// idxHeads=16 split indexer with group expansion, and FP32 KeyCompressor rollback/snapshot.
import Metal
import XCTest
@testable import QWAlloc
@testable import QWAttn
@testable import QWCore
@testable import QWHAL

final class QWHyV4MLATests: XCTestCase {
    private static func makeGeometry() throws -> QWModelGeometry {
        let cfg: [String: Any] = [
            "model_type": "hy_v4_flash",
            "bos_token_id": 120000, "eos_token_id": 120025, "pad_token_id": 120002,
            "vocab_size": 512, "hidden_size": 256, "intermediate_size": 512,
            "num_hidden_layers": 2,
            "layer_types": ["deepseek_sparse_attention", "sliding_attention"],
            "mlp_layer_types": ["dense", "sparse"],
            "num_attention_heads": 32, "num_key_value_heads": 32, "swa_num_attention_heads": 64,
            "head_dim": 64, "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
            "kv_lora_rank": 512, "q_lora_rank": 128, "sliding_window": 512,
            "rms_norm_eps": 1e-5, "max_position_embeddings": 4096,
            "gated_mla": true, "learnable_sink": true, "sandwich_norm": true,
            "use_mla": true, "use_dsa": true,
            "use_compressed_indexer": true,
            "compressed_indexer_num_attention_heads": 16,
            "compressed_indexer_head_dim": 128,
            "compressed_indexer_group_topk": 512,
            "compressed_indexer_compress_ratio": 4,
            "index_n_heads": 16, "index_head_dim": 128, "index_topk": 2048,
            "n_routed_experts": 8, "n_shared_experts": 1, "num_experts_per_tok": 2,
            "moe_intermediate_size": 64, "routed_expert_hidden_size": 64,
            "rope_parameters": [
                "deepseek_sparse_attention": ["rope_theta": 10000000, "mrope_interleaved": true, "mrope_section": [12, 10, 10], "rope_type": "default"],
                "sliding_attention": ["rope_theta": 10000, "mrope_interleaved": true, "mrope_section": [12, 10, 10], "rope_type": "default"],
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

    private func makeI32Buf(_ dev: any MTLDevice, _ vals: [Int32]) throws -> any MTLBuffer {
        let b = try XCTUnwrap(dev.makeBuffer(length: max(256, vals.count * 4), options: .storageModeShared))
        let p = b.contents().bindMemory(to: Int32.self, capacity: vals.count)
        for i in 0..<vals.count { p[i] = vals[i] }
        return b
    }

    func testHeterogeneousLayersSWARingAndKeyCompressorState() throws {
        let geo = try Self.makeGeometry()
        let hal = try QWHal(geometry: geo, weightBasis: .standard)
        let op = try QWMLAAttnOperator(
            hal: hal, geometry: geo, numAttnLayers: 2, maxContext: 4096, maxPrefillChunk: 32,
            layerQHeads: [32, 64], layerSlidingWindows: [0, 512], mzfMode: .off
        )
        XCTAssertEqual(op.mzfMode, .off)
        XCTAssertEqual(op.maxQHeads, 64)
        XCTAssertNotNil(op.swaInvFreqBuf)
        XCTAssertNotNil(op.psoIndexerSplit)
        XCTAssertNotNil(op.psoCompressKeysGated)
        XCTAssertEqual(op.layers[0].qHeads, 32)
        XCTAssertTrue(op.layers[0].hasIndexer)
        XCTAssertTrue(op.layers[0].hasKeyCompressor)
        XCTAssertEqual(op.layers[0].kPeRingCap, 0)
        XCTAssertEqual(op.layers[1].qHeads, 64)
        XCTAssertFalse(op.layers[1].hasIndexer)
        XCTAssertEqual(op.layers[1].kPeRingCap, 1024)
        XCTAssertEqual(op.layers[1].invFreqIndex, 1)
        XCTAssertEqual(op.windowTokens, 0)
        XCTAssertEqual(op.topKPools, 2048)

        let bigOp = try QWMLAAttnOperator(
            hal: hal, geometry: geo, numAttnLayers: 2, maxContext: 4096, maxPrefillChunk: 2048,
            layerQHeads: [32, 64], layerSlidingWindows: [0, 512]
        )
        XCTAssertEqual(bigOp.layers[1].kPeRingCap, 4096)
        let bigSession = try bigOp.makeSessionState(maxContext: 4096)
        XCTAssertEqual(bigSession.layers[1].kPeRingCap, 4096)

        // Verify indexerStateBytes + snapshot/restore round-trip at pos=515 (open tail [512..515)).
        let l0 = op.layers[0]
        let mp = try XCTUnwrap(l0.mropePosPending)
        let kpBase = op.region.pointer.advanced(by: l0.kPending.offset).assumingMemoryBound(to: UInt16.self)
        let mpBase = op.region.pointer.advanced(by: mp.offset).assumingMemoryBound(to: Int32.self)
        let pkBase = op.region.pointer.advanced(by: l0.pooledKeys.offset).assumingMemoryBound(to: UInt16.self)
        for g in 0..<(515 / 4) { pkBase[g * 128] = UInt16(100 + g) }
        for p in 512..<515 {
            let r = p & (op.ringCap - 1)
            kpBase[r * 128] = UInt16(700 + p)
            mpBase[r * 3] = Int32(p * 2)
        }
        let snap = op.captureIndexerState(position: 515)
        XCTAssertEqual(snap.count, op.indexerStateBytes(position: 515))
        pkBase[0] = 0; kpBase[512 * 128] = 0; mpBase[512 * 3] = 0
        XCTAssertTrue(op.restoreIndexerState(snap, position: 515))
        XCTAssertEqual(pkBase[0], 100)
        XCTAssertEqual(kpBase[512 * 128], 1212)
        XCTAssertEqual(mpBase[512 * 3], 1024)

        if hal.caps.isMetal4TensorCapable {
            let polarOp = try QWMLAAttnOperator(
                hal: hal, geometry: geo, numAttnLayers: 2, maxContext: 4096, maxPrefillChunk: 32,
                layerQHeads: [32, 64], layerSlidingWindows: [0, 512]
            )
            XCTAssertEqual(polarOp.mzfMode, .polarNAX)
            XCTAssertGreaterThan(polarOp.layers[0].pooledPolarRmsByteOff, 0)
            XCTAssertGreaterThan(polarOp.layers[0].kPePolarScaleByteOff, 0)
            XCTAssertEqual(polarOp.layers[1].pooledPolarRmsByteOff, 0)
            XCTAssertEqual(polarOp.layers[1].kPePolarScaleByteOff, 0)
            let pl0 = polarOp.layers[0]
            let pNib = polarOp.region.pointer.advanced(by: pl0.pooledKeys.offset).assumingMemoryBound(to: UInt8.self)
            let pRms = polarOp.region.pointer.advanced(by: pl0.pooledKeys.offset + pl0.pooledPolarRmsByteOff).assumingMemoryBound(to: UInt16.self)
            pNib[0] = 0x5A; pRms[0] = 0x3C00
            let pSnap = polarOp.captureIndexerState(position: 515)
            XCTAssertEqual(pSnap.count, polarOp.indexerStateBytes(position: 515))
            pNib[0] = 0; pRms[0] = 0
            XCTAssertTrue(polarOp.restoreIndexerState(pSnap, position: 515))
            XCTAssertEqual(pNib[0], 0x5A)
            XCTAssertEqual(pRms[0], 0x3C00)
        }
    }

    func testIdxHeads16SplitIndexerAndFP32KeyCompressorParity() throws {
        let geo = try Self.makeGeometry()
        let hal = try QWHal(geometry: geo, weightBasis: .standard)
        let pComp = try hal.pipeline("qwg_mla_compress_keys_gated_f32")
        let pScore = try hal.pipeline("qwg_mla_indexer_score_mma")
        let pSel = try hal.pipeline("qwg_mla_indexer_select")

        // 1. KeyCompressor FP32 parity (kpool=4, idxDim=128, ropeDim=64, 2 groups).
        let idxDim = 128, ropeDim = 64, kp = 4, nGrp = 2, ringMask = 15
        let kPend = (0..<(16 * idxDim)).map { sin(Float($0 + 1) * 0.03) * 0.5 }
        let vProj = (0..<(idxDim * idxDim)).map { cos(Float($0 + 1) * 0.017) * 0.05 }
        let gProj = (0..<(idxDim * idxDim)).map { sin(Float($0 + 2) * 0.013) * 0.05 }
        let posBias = (0..<(kp * idxDim)).map { cos(Float($0) * 0.09) * 0.1 }
        let normW = (0..<idxDim).map { 0.8 + 0.2 * sin(Float($0) * 0.1) }
        let mrope = (0..<(16 * 3)).map { Int32($0 / 3) }
        let invFreq = QWModelDescriptor.computeRopeInvFreq(rotaryDim: ropeDim, base: 10_000_000, yarn: nil).invFreq
        let axisMap = [UInt32](repeating: 0, count: ropeDim / 2)

        let kPendBuf = try makeBuf(hal.device, kPend, f16: true)
        let mpBuf = try makeI32Buf(hal.device, mrope)
        let vBuf = try makeBuf(hal.device, vProj)
        let gBuf = try makeBuf(hal.device, gProj)
        let pbBuf = try makeBuf(hal.device, posBias)
        let nwBuf = try makeBuf(hal.device, normW)
        let ifBuf = try makeBuf(hal.device, invFreq)
        let amBuf = try makeI32Buf(hal.device, axisMap.map(Int32.init))
        let outPK = try makeBuf(hal.device, [Float](repeating: 0, count: nGrp * idxDim), f16: true)

        var cp = QWMLAAttnOperator.KeyCompressParams(
            startGroup: 0, numGroups: UInt32(nGrp), idxDim: UInt32(idxDim),
            ropeDim: UInt32(ropeDim), kpool: UInt32(kp), ringMask: UInt32(ringMask),
            ropeFlags: 2, rmsEps: 1e-5, mscale: 1.0
        )
        do {
            let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            enc.setComputePipelineState(pComp)
            enc.setBuffer(kPendBuf, offset: 0, index: 0); enc.setBuffer(mpBuf, offset: 0, index: 1)
            enc.setBuffer(vBuf, offset: 0, index: 2); enc.setBuffer(gBuf, offset: 0, index: 3)
            enc.setBuffer(pbBuf, offset: 0, index: 4); enc.setBuffer(nwBuf, offset: 0, index: 5)
            enc.setBuffer(ifBuf, offset: 0, index: 6); enc.setBuffer(amBuf, offset: 0, index: 7)
            enc.setBuffer(outPK, offset: 0, index: 8)
            enc.setBytes(&cp, length: MemoryLayout<QWMLAAttnOperator.KeyCompressParams>.stride, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: nGrp, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: idxDim, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed, "\(cb.error?.localizedDescription ?? "")")
        }
        let pkPtr = outPK.contents().bindMemory(to: Float16.self, capacity: nGrp * idxDim)
        var maxCompErr: Float = 0
        for g in 0..<nGrp {
            var pooled = [Float](repeating: 0, count: idxDim)
            for d in 0..<idxDim {
                var vals = [Float](repeating: 0, count: kp)
                var gats = [Float](repeating: 0, count: kp)
                for s in 0..<kp {
                    var vv: Float = 0, gg = posBias[s * idxDim + d]
                    let rSlot = (g * kp + s) & ringMask
                    for k in 0..<idxDim {
                        let xk = Float(Float16(kPend[rSlot * idxDim + k]))
                        vv += xk * vProj[d * idxDim + k]
                        gg += xk * gProj[d * idxDim + k]
                    }
                    vals[s] = vv; gats[s] = gg
                }
                let gm = gats.max()!
                let exps = gats.map { exp($0 - gm) }
                let gs = exps.reduce(0, +)
                for s in 0..<kp { pooled[d] += vals[s] * exps[s] / gs }
            }
            let rstd = 1.0 / (pooled.map { $0 * $0 }.reduce(0, +) / Float(idxDim) + 1e-5).squareRoot()
            var normed = (0..<idxDim).map { pooled[$0] * rstd * normW[$0] }
            let ropeStart = idxDim - ropeDim
            let rp = Float(mrope[((g * kp) & ringMask) * 3])
            for pr in 0..<(ropeDim / 2) {
                let ang = rp * invFreq[pr], c = cos(ang), s = sin(ang)
                let e = normed[ropeStart + 2 * pr], o = normed[ropeStart + 2 * pr + 1]
                normed[ropeStart + 2 * pr] = e * c - o * s
                normed[ropeStart + 2 * pr + 1] = o * c + e * s
            }
            for d in 0..<idxDim { maxCompErr = max(maxCompErr, abs(Float(pkPtr[g * idxDim + d]) - normed[d])) }
        }
        XCTAssertLessThan(maxCompErr, 2e-3, "KeyCompressor maxCompErr=\(maxCompErr)")

        // 2. idxHeads=16 split indexer + group expansion (seqLen=2050, ownGroup=512, priorGroups=511).
        let idxH = 16, ownGroup = 512, pos0 = 2049, listStride = 2048
        let qIdx = (0..<(idxH * idxDim)).map { sin(Float($0 + 1) * 0.05) * 0.3 }
        let wIdx = (0..<idxH).map { cos(Float($0) * 0.3) * 0.25 }
        let keys = (0..<(ownGroup * idxDim)).map { sin(Float($0 + 7) * 0.02) * 0.4 }
        let qBuf = try makeBuf(hal.device, qIdx, f16: true)
        let wBuf = try makeBuf(hal.device, wIdx)
        let kBuf = try makeBuf(hal.device, keys, f16: true)
        let scBuf = try makeBuf(hal.device, [Float](repeating: 0, count: ownGroup))
        let listBuf = try makeI32Buf(hal.device, [Int32](repeating: -1, count: listStride))
        let cntBuf = try makeI32Buf(hal.device, [0])
        var idxP = QWMLAAttnOperator.IndexerParams(
            T: 1, pos0: UInt32(pos0), qChannels: 0,
            idxHeads: UInt32(idxH) | 0x1000 | 0x2000 | (2 << 8),
            idxDim: UInt32(idxDim), topKPools: 2048,
            listStride: UInt32(listStride), scoreStride: UInt32(ownGroup)
        )
        do {
            let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            enc.setComputePipelineState(pScore)
            enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: 0, index: 1)
            enc.setBuffer(kBuf, offset: 0, index: 2); enc.setBuffer(scBuf, offset: 0, index: 3)
            enc.setBytes(&idxP, length: MemoryLayout<QWMLAAttnOperator.IndexerParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (ownGroup + 63) / 64, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(pSel)
            enc.setBuffer(scBuf, offset: 0, index: 3); enc.setBuffer(listBuf, offset: 0, index: 4)
            enc.setBuffer(cntBuf, offset: 0, index: 5)
            enc.setBytes(&idxP, length: MemoryLayout<QWMLAAttnOperator.IndexerParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed, "\(cb.error?.localizedDescription ?? "")")
        }
        let scPtr = scBuf.contents().bindMemory(to: Float.self, capacity: ownGroup)
        let invSqrtD = 1.0 / Float(idxDim).squareRoot()
        var maxScoreErr: Float = 0
        for g in 0..<ownGroup {
            var ref: Float = 0
            for h in 0..<idxH {
                var dot: Float = 0
                for d in 0..<idxDim { dot += Float(Float16(qIdx[h * idxDim + d])) * Float(Float16(keys[g * idxDim + d])) }
                ref += wIdx[h] * max(0, dot * invSqrtD)
            }
            maxScoreErr = max(maxScoreErr, abs(scPtr[g] - ref))
        }
        XCTAssertLessThan(maxScoreErr, 5e-3, "idxHeads=16 score maxErr=\(maxScoreErr)")
        let cnt = cntBuf.contents().bindMemory(to: Int32.self, capacity: 1)[0]
        XCTAssertEqual(cnt, 511 * 4 + 2) // 2044 prior + own tokens [2048, 2049]
        let listPtr = listBuf.contents().bindMemory(to: Int32.self, capacity: listStride)
        XCTAssertEqual(listPtr[2044], 2048)
        XCTAssertEqual(listPtr[2045], 2049)
    }

    private static func fwht128Ortho(_ x: [Float]) -> [Float] {
        var v = x
        var step = 1
        while step < 128 {
            var i = 0
            while i < 128 {
                for j in 0..<step {
                    let a = v[i + j], b = v[i + j + step]
                    v[i + j] = a + b
                    v[i + j + step] = a - b
                }
                i += step * 2
            }
            step <<= 1
        }
        let scale = 1.0 / Float(128).squareRoot()
        return v.map { $0 * scale }
    }

    private static func pseudoRand(_ seed: Int) -> Float {
        var x = UInt64(bitPattern: Int64(seed &* 6364136223846793005 &+ 1442695040888963407))
        x ^= x >> 33; x &*= 0xff51afd7ed558ccd; x ^= x >> 33; x &*= 0xc4ceb9fe1a85ec53; x ^= x >> 33
        return Float(Int64(bitPattern: x & 0x7FFF_FFFF)) / Float(0x3FFF_FFFF) - 1.0
    }

    func testCompressedIndexerPolarLM4KeyCompressParity() throws {
        let geo = try Self.makeGeometry()
        let hal = try QWHal(geometry: geo, weightBasis: .standard)
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable, "Metal 4 NAX required")
        let pComp = try hal.pipeline("qwg_mla_compress_keys_gated_f32")

        let idxDim = 128, ropeDim = 64, kp = 4, nGrp = 4, ringMask = 15
        let kPend = (0..<(16 * idxDim)).map { Self.pseudoRand($0 + 11) * 0.6 }
        let vProj = (0..<(idxDim * idxDim)).map { Self.pseudoRand($0 + 1009) * 0.08 }
        let gProj = (0..<(idxDim * idxDim)).map { Self.pseudoRand($0 + 20011) * 0.08 }
        let posBias = (0..<(kp * idxDim)).map { Self.pseudoRand($0 + 40009) * 0.1 }
        let normW = (0..<idxDim).map { 0.8 + 0.2 * Self.pseudoRand($0 + 50021) }
        let mrope = (0..<(16 * 3)).map { Int32($0 / 3) }
        let invFreq = QWModelDescriptor.computeRopeInvFreq(rotaryDim: ropeDim, base: 10_000_000, yarn: nil).invFreq
        let axisMap = [Int32](repeating: 0, count: ropeDim / 2)

        let kPendBuf = try makeBuf(hal.device, kPend, f16: true)
        let mpBuf = try makeI32Buf(hal.device, mrope)
        let vBuf = try makeBuf(hal.device, vProj)
        let gBuf = try makeBuf(hal.device, gProj)
        let pbBuf = try makeBuf(hal.device, posBias)
        let nwBuf = try makeBuf(hal.device, normW)
        let ifBuf = try makeBuf(hal.device, invFreq)
        let amBuf = try makeI32Buf(hal.device, axisMap)
        let outFP16 = try makeBuf(hal.device, [Float](repeating: 0, count: nGrp * idxDim), f16: true)
        let rmsOff = ((nGrp * 64 + 255) & ~255)
        let outPolar = try XCTUnwrap(hal.device.makeBuffer(length: rmsOff + 256, options: .storageModeShared))
        memset(outPolar.contents(), 0, outPolar.length)

        var cpFP16 = QWMLAAttnOperator.KeyCompressParams(
            startGroup: 0, numGroups: UInt32(nGrp), idxDim: UInt32(idxDim),
            ropeDim: UInt32(ropeDim), kpool: UInt32(kp), ringMask: UInt32(ringMask),
            ropeFlags: 2, rmsEps: 1e-5, mscale: 1.0, polarRmsByteOff: 0
        )
        var cpPolar = cpFP16
        cpPolar.polarRmsByteOff = UInt32(rmsOff)
        do {
            let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            enc.setComputePipelineState(pComp)
            enc.setBuffer(kPendBuf, offset: 0, index: 0); enc.setBuffer(mpBuf, offset: 0, index: 1)
            enc.setBuffer(vBuf, offset: 0, index: 2); enc.setBuffer(gBuf, offset: 0, index: 3)
            enc.setBuffer(pbBuf, offset: 0, index: 4); enc.setBuffer(nwBuf, offset: 0, index: 5)
            enc.setBuffer(ifBuf, offset: 0, index: 6); enc.setBuffer(amBuf, offset: 0, index: 7)
            enc.setBuffer(outFP16, offset: 0, index: 8)
            enc.setBytes(&cpFP16, length: MemoryLayout<QWMLAAttnOperator.KeyCompressParams>.stride, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: nGrp, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: idxDim, height: 1, depth: 1))
            enc.setBuffer(outPolar, offset: 0, index: 8)
            enc.setBytes(&cpPolar, length: MemoryLayout<QWMLAAttnOperator.KeyCompressParams>.stride, index: 9)
            enc.dispatchThreadgroups(MTLSize(width: nGrp, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: idxDim, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)
        }
        let lm4: [Float] = [
            -2.7324, -2.0684, -1.6182, -1.2559, -0.9424, -0.6567, -0.3879, -0.1284,
             0.1284,  0.3879,  0.6567,  0.9424,  1.2559,  1.6182,  2.0684,  2.7324,
        ]
        let fpPtr = outFP16.contents().bindMemory(to: Float16.self, capacity: nGrp * idxDim)
        let nibPtr = outPolar.contents().assumingMemoryBound(to: UInt8.self)
        let rmsPtr = outPolar.contents().advanced(by: rmsOff).assumingMemoryBound(to: Float16.self)
        for g in 0..<nGrp {
            let refRot = Self.fwht128Ortho((0..<idxDim).map { Float(fpPtr[g * idxDim + $0]) })
            let rms = Float(rmsPtr[g])
            var dot: Float = 0, nA: Float = 0, nB: Float = 0
            for d in 0..<idxDim {
                let b = nibPtr[g * 64 + (d >> 1)]
                let q = Int((d & 1) == 0 ? (b & 0xF) : (b >> 4))
                let rec = lm4[q] * rms
                dot += rec * refRot[d]; nA += rec * rec; nB += refRot[d] * refRot[d]
            }
            XCTAssertGreaterThan(dot / max(1e-9, (nA * nB).squareRoot()), 0.99)
        }
    }

    func testCompressedIndexerPolarLM4NAXExpandParity() throws {
        let geo = try Self.makeGeometry()
        let hal = try QWHal(geometry: geo, weightBasis: .standard)
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable, "Metal 4 NAX required")
        let pPack = try hal.pipeline("qwg_mla_mzf_pack_sidecars")
        let pScoreNAX = try hal.pipeline("qwg_mla_mzf_score_exact_nax_lm4")
        let pSel = try hal.pipeline("qwg_mla_indexer_select")
        let idxDim = 128, idxH = 16, listStride = 2048

        for pos0 in [2049, 8200] {
            let ownGroup = pos0 >> 2
            var qRaw = [Float](repeating: 0, count: idxH * idxDim)
            var qRot = [Float](repeating: 0, count: idxH * idxDim)
            for h in 0..<idxH {
                let row = (0..<idxDim).map { Self.pseudoRand(pos0 * 31 + h * idxDim + $0 + 1) * 0.5 }
                let rot = Self.fwht128Ortho(row)
                for d in 0..<idxDim { qRaw[h * idxDim + d] = row[d]; qRot[h * idxDim + d] = rot[d] }
            }
            let wIdx = (0..<idxH).map { 0.25 + 0.15 * Self.pseudoRand($0 + 991) }
            var keysRaw = [Float](repeating: 0, count: ownGroup * idxDim)
            var keysRot = [Float](repeating: 0, count: ownGroup * idxDim)
            for g in 0..<ownGroup {
                let row = (0..<idxDim).map { Self.pseudoRand(g * 131 + $0 + 7001) * 0.6 }
                let rot = Self.fwht128Ortho(row)
                for d in 0..<idxDim { keysRaw[g * idxDim + d] = row[d]; keysRot[g * idxDim + d] = rot[d] }
            }
            let qBuf = try makeBuf(hal.device, qRot, f16: true)
            let wBuf = try makeBuf(hal.device, wIdx)
            let stK = try makeBuf(hal.device, keysRot, f16: true)
            let kRmsOff = ((ownGroup * 64 + 255) & ~255)
            let kPolar = try XCTUnwrap(hal.device.makeBuffer(length: kRmsOff + ((ownGroup * 2 + 255) & ~255), options: .storageModeShared))
            let scBuf = try makeBuf(hal.device, [Float](repeating: -999, count: ownGroup))
            let listBuf = try makeI32Buf(hal.device, [Int32](repeating: -1, count: listStride))
            let cntBuf = try makeI32Buf(hal.device, [0])

            var packP = QWMLAAttnOperator.MZFPackParams(
                T: UInt32(ownGroup), pos0: 0, hasIdx: 1, hasKPe: 0,
                idxRmsByteOff: UInt32(kRmsOff), kPeScaleByteOff: 0, kPeRingMask: 0
            )
            var rmsOffU = UInt32(kRmsOff)
            var idxP = QWMLAAttnOperator.IndexerParams(
                T: 1, pos0: UInt32(pos0), qChannels: 0,
                idxHeads: UInt32(idxH) | 0x1000 | 0x2000 | (2 << 8),
                idxDim: UInt32(idxDim), topKPools: 2048,
                listStride: UInt32(listStride), scoreStride: UInt32(ownGroup)
            )
            let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            enc.setComputePipelineState(pPack)
            enc.setBuffer(stK, offset: 0, index: 0); enc.setBuffer(stK, offset: 0, index: 1)
            enc.setBuffer(kPolar, offset: 0, index: 2); enc.setBuffer(kPolar, offset: 0, index: 3)
            enc.setBytes(&packP, length: MemoryLayout<QWMLAAttnOperator.MZFPackParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: ownGroup, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(pScoreNAX)
            enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(wBuf, offset: 0, index: 1)
            enc.setBuffer(kPolar, offset: 0, index: 2); enc.setBuffer(scBuf, offset: 0, index: 3)
            enc.setBytes(&rmsOffU, length: 4, index: 5)
            enc.setBytes(&idxP, length: MemoryLayout<QWMLAAttnOperator.IndexerParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (ownGroup + 63) / 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(pSel)
            enc.setBuffer(scBuf, offset: 0, index: 3); enc.setBuffer(listBuf, offset: 0, index: 4)
            enc.setBuffer(cntBuf, offset: 0, index: 5)
            enc.setBytes(&idxP, length: MemoryLayout<QWMLAAttnOperator.IndexerParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)

            let scPtr = scBuf.contents().bindMemory(to: Float.self, capacity: ownGroup)
            let invSqrtD = 1.0 / Float(idxDim).squareRoot()
            var dot: Float = 0, nA: Float = 0, nB: Float = 0
            for g in 0..<ownGroup {
                var ref: Float = 0
                for h in 0..<idxH {
                    var dSum: Float = 0
                    for d in 0..<idxDim { dSum += qRaw[h * idxDim + d] * keysRaw[g * idxDim + d] }
                    ref += wIdx[h] * max(0, dSum * invSqrtD)
                }
                let got = scPtr[g]
                XCTAssertNotEqual(got, -999, "Unwritten score at pos0=\(pos0) g=\(g)")
                dot += got * ref; nA += got * got; nB += ref * ref
            }
            XCTAssertGreaterThan(dot / max(1e-9, (nA * nB).squareRoot()), 0.99)
            XCTAssertEqual(cntBuf.contents().bindMemory(to: Int32.self, capacity: 1)[0], Int32(511 * 4 + (pos0 & 3) + 1))
            XCTAssertEqual(listBuf.contents().bindMemory(to: Int32.self, capacity: listStride)[2044], Int32(ownGroup << 2))
        }
    }
}
