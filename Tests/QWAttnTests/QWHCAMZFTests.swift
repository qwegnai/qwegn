// QWHCAMZFTests.swift — Wave 3.3 learned-indexer HCA MZF Polar-LM4 + NAX parity,
// shared-KV Split-SoA offset propagation, snapshot round-trip, and ERNIE-5.5 isolation tests.

import XCTest
import Metal
import QWCore
import QWHAL
import QWAlloc
@testable import QWAttn

final class QWHCAMZFTests: XCTestCase {
    private static func prng(_ idx: Int) -> Float {
        var z = UInt64(bitPattern: Int64(idx)) &+ 0x9e37_79b9_7f4a_7c15
        z = (z ^ (z >> 30)) &* 0xbf58_476d_1ce4_e5b9
        z = (z ^ (z >> 27)) &* 0x94d0_49bb_1331_11eb
        z = z ^ (z >> 31)
        let u = Float(z & 0xFFFF) / 32768.0 - 1.0
        let v = Float((z >> 16) & 0xFFFF) / 32768.0 - 1.0
        let w = Float((z >> 32) & 0xFFFF) / 32768.0 - 1.0
        return (u + v + w) * 0.7
    }

    private func makeLearnedHCAGeometry(learned: Bool) throws -> QWModelGeometry {
        var textCfg: [String: Any] = [
            "model_type": "deepseek_v41_text",
            "hidden_size": 512,
            "moe_intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 16,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "kv_lora_rank": 512,
            "vocab_size": 1024,
            "max_position_embeddings": 8192,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "compress_rope_theta": 160000.0,
            "q_lora_rank": 128,
            "qk_nope_head_dim": 448,
            "qk_rope_head_dim": 64,
            "v_head_dim": 512,
            "o_lora_rank": 128,
            "o_groups": 4,
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "sliding_window": 128,
            "compress_ratios": learned ? [2, 2] : [128, 128],
        ]
        if learned {
            textCfg["kv_source_layer_ids"] = [0]
            textCfg["index_source_layer_ids"] = [0, 1]
            textCfg["index_n_heads"] = 32
            textCfg["index_head_dim"] = 128
            textCfg["index_topk"] = 64
            textCfg["candidate_source_layer_id"] = 0
            textCfg["candidate_topk_blocks"] = 16
            textCfg["candidate_block_size"] = 8
        }
        let cfg: [String: Any] = [
            "model_type": "deepseek_v41",
            "bos_token_id": 0,
            "eos_token_id": 1,
            "text_config": textCfg,
        ]
        let data = try JSONSerialization.data(withJSONObject: cfg)
        let desc = try QWModelDescriptor.decode(configJSON: data)
        return QWModelGeometry(descriptor: desc)
    }

    private func makeF16Buf(_ dev: any MTLDevice, _ vals: [Float]) throws -> any MTLBuffer {
        let buf = try XCTUnwrap(dev.makeBuffer(length: max(16, vals.count * 2), options: .storageModeShared))
        let dst = buf.contents().bindMemory(to: Float16.self, capacity: vals.count)
        for i in 0..<vals.count { dst[i] = Float16(vals[i]) }
        return buf
    }

    private func makeF32Buf(_ dev: any MTLDevice, _ vals: [Float]) throws -> any MTLBuffer {
        let buf = try XCTUnwrap(dev.makeBuffer(length: max(16, vals.count * 4), options: .storageModeShared))
        let dst = buf.contents().bindMemory(to: Float.self, capacity: vals.count)
        for i in 0..<vals.count { dst[i] = vals[i] }
        return buf
    }

    func testSplitSoAAllocationSharedKVPropagationSnapshotAndNonLearnedIsolation() throws {
        let geoLearned = try makeLearnedHCAGeometry(learned: true)
        let hal = try QWHal(geometry: geoLearned, weightBasis: .standard)
        let opAuto = try QWHCAAttnOperator(
            hal: hal, geometry: geoLearned, numHcaLayers: 2,
            maxContext: 2048, maxPrefillChunk: 32, hcaLayers: [0, 1], kvMode: .q4
        )
        let opPolar = try QWHCAAttnOperator(
            hal: hal, geometry: geoLearned, numHcaLayers: 2,
            maxContext: 2048, maxPrefillChunk: 32, hcaLayers: [0, 1], kvMode: .q4, mzfMode: .polarNAX
        )
        let opOff = try QWHCAAttnOperator(
            hal: hal, geometry: geoLearned, numHcaLayers: 2,
            maxContext: 2048, maxPrefillChunk: 32, hcaLayers: [0, 1], kvMode: .q4, mzfMode: .off
        )
        XCTAssertEqual(opAuto.mzfMode, hal.caps.isMetal4TensorCapable ? .polarNAX : .off)
        XCTAssertEqual(opPolar.mzfMode, .polarNAX)
        XCTAssertEqual(opOff.mzfMode, .off)

        // Source layer 0 and non-KV-source L2 layer 1 must share pooledKeys AND pooledPolarRmsByteOff.
        XCTAssertTrue(opPolar.layers[0].isKVSource)
        XCTAssertFalse(opPolar.layers[1].isKVSource)
        XCTAssertGreaterThan(opPolar.layers[0].pooledPolarRmsByteOff, 0)
        XCTAssertEqual(opPolar.layers[1].pooledPolarRmsByteOff, opPolar.layers[0].pooledPolarRmsByteOff)
        XCTAssertEqual(opPolar.layers[1].pooledKeys?.offset, opPolar.layers[0].pooledKeys?.offset)

        // Polar-LM4 pooledKeys shrinks 256 B/slot -> ~66 B/slot (-74.2%).
        let polarBytes = try XCTUnwrap(opPolar.layers[0].pooledKeys?.bytes)
        let fp16Bytes = try XCTUnwrap(opOff.layers[0].pooledKeys?.bytes)
        XCTAssertLessThan(Double(polarBytes) / Double(fp16Bytes), 0.27)

        // Split-SoA snapshot/restore round-trip preserves exact nibble + RMS bytes.
        let pos = 100 // 50 compressed slots at ratio=2
        let pk0 = try XCTUnwrap(opPolar.layers[0].pooledKeys)
        let rmsOff = opPolar.layers[0].pooledPolarRmsByteOff
        let base = opPolar.region.pointer
        for i in 0..<(50 * 64) { base.storeBytes(of: UInt8((i * 37 + 11) & 0xFF), toByteOffset: pk0.offset + i, as: UInt8.self) }
        for i in 0..<50 { base.storeBytes(of: UInt16(0x3C00 + i), toByteOffset: pk0.offset + rmsOff + i * 2, as: UInt16.self) }
        let snap = opPolar.captureState(position: pos)
        XCTAssertEqual(snap.count, opPolar.stateBytes(position: pos))
        memset(base.advanced(by: pk0.offset), 0, polarBytes)
        XCTAssertTrue(opPolar.restoreState(snap, position: pos))
        for i in 0..<(50 * 64) {
            XCTAssertEqual(base.load(fromByteOffset: pk0.offset + i, as: UInt8.self), UInt8((i * 37 + 11) & 0xFF))
        }
        for i in 0..<50 {
            XCTAssertEqual(base.load(fromByteOffset: pk0.offset + rmsOff + i * 2, as: UInt16.self), UInt16(0x3C00 + i))
        }

        // Non-learned HCA (ERNIE-5.5 style) must stay isolated with mzfMode == .off.
        let geoLsa = try makeLearnedHCAGeometry(learned: false)
        let opLsa = try QWHCAAttnOperator(
            hal: hal, geometry: geoLsa, numHcaLayers: 2,
            maxContext: 2048, maxPrefillChunk: 32, hcaLayers: [0, 1], kvMode: .f16
        )
        XCTAssertEqual(opLsa.mzfMode, .off)
        XCTAssertEqual(opLsa.layers[0].pooledPolarRmsByteOff, 0)
    }

    func testLearnedIndexerL1AndL2NAXAndLM4ParityAgainstFP16() throws {
        let geo = try makeLearnedHCAGeometry(learned: true)
        let hal = try QWHal(geometry: geo, weightBasis: .standard)
        let dev = hal.device
        let pComp = try hal.pipeline("qwg_hca_compress_blocks")
        let pPrep = try hal.pipeline("qwg_hca_idx_prep")
        let pL1Ref = try hal.pipeline("qwg_hca_idx_score_l1")
        let pL2Ref = try hal.pipeline("qwg_hca_idx_score_l2")
        let pL1LM4 = try hal.pipeline("qwg_hca_mzf_idx_score_l1_lm4")
        let pL2LM4 = try hal.pipeline("qwg_hca_mzf_idx_score_l2_lm4")
        let pL1NAX = hal.caps.isMetal4TensorCapable ? try hal.pipeline("qwg_hca_mzf_idx_score_l1_nax_lm4") : nil
        let pL2NAX = hal.caps.isMetal4TensorCapable ? try hal.pipeline("qwg_hca_mzf_idx_score_l2_nax_lm4") : nil

        let numBlocks = 157 // odd count crossing 64-key tiles + partial last candidate block
        let ratio = 2, headDim = 128, ropeDim = 64, idxH = 32, idxD = 128, hidden = 128
        let ringCap = 512, blkSz = 8
        let kvPend = try makeF32Buf(dev, (0..<(ringCap * headDim)).map { Self.prng($0 + 13) })
        let scPend = try makeF32Buf(dev, (0..<(ringCap * headDim)).map { Self.prng($0 + 911) * 0.4 })
        let normW = try makeF16Buf(dev, (0..<headDim).map { 0.8 + 0.2 * Self.prng($0 + 5) })
        let wkIdx = try makeF16Buf(dev, (0..<(idxD * headDim)).map { Self.prng($0 + 307) * 0.12 })
        let kNormW = try makeF16Buf(dev, (0..<idxD).map { 0.85 + 0.15 * Self.prng($0 + 701) })
        let (invArr, mscale) = QWModelDescriptor.computeRopeInvFreq(rotaryDim: ropeDim, base: 10000.0, yarn: nil)
        let invBuf = try makeF32Buf(dev, invArr)
        let compOut = try XCTUnwrap(dev.makeBuffer(length: numBlocks * headDim * 2, options: .storageModeShared))
        let poolFP16 = try XCTUnwrap(dev.makeBuffer(length: numBlocks * idxD * 2, options: .storageModeShared))
        let rmsOff = ((numBlocks * 64) + 255) & ~255
        let poolPolar = try XCTUnwrap(dev.makeBuffer(length: rmsOff + numBlocks * 2, options: .storageModeShared))

        do {
            var cpRef = QWHCAAttnOperator.CompressParams(
                startBlock: 0, numBlocks: UInt32(numBlocks), compressRatio: UInt32(ratio),
                headDim: UInt32(headDim), nopeDim: UInt32(headDim - ropeDim), ropeDim: UInt32(ropeDim),
                ringMask: UInt32(ringCap - 1), indexDim: UInt32(idxD), rmsEps: 1e-6, mscale: mscale,
                hasLSA: 2, polarRmsByteOff: 0
            )
            var cpPol = cpRef
            cpPol.polarRmsByteOff = UInt32(rmsOff)
            let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            enc.setComputePipelineState(pComp)
            enc.setBuffer(kvPend, offset: 0, index: 0); enc.setBuffer(scPend, offset: 0, index: 1)
            enc.setBuffer(normW, offset: 0, index: 2); enc.setBuffer(invBuf, offset: 0, index: 3)
            enc.setBuffer(wkIdx, offset: 0, index: 4); enc.setBuffer(compOut, offset: 0, index: 5)
            enc.setBuffer(poolFP16, offset: 0, index: 6)
            enc.setBytes(&cpRef, length: MemoryLayout<QWHCAAttnOperator.CompressParams>.stride, index: 7)
            enc.setBuffer(kNormW, offset: 0, index: 8)
            enc.dispatchThreadgroups(MTLSize(width: numBlocks, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setBuffer(poolPolar, offset: 0, index: 6)
            enc.setBytes(&cpPol, length: MemoryLayout<QWHCAAttnOperator.CompressParams>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: numBlocks, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)
        }

        for rows in [1, 4, 13] {
            try runL1L2ParityForRows(
                rows: rows, hal: hal, numBlocks: numBlocks, ratio: ratio, ropeDim: ropeDim,
                idxH: idxH, idxD: idxD, hidden: hidden, blkSz: blkSz, mscale: mscale, rmsOff: rmsOff,
                invBuf: invBuf, poolFP16: poolFP16, poolPolar: poolPolar,
                pPrep: pPrep, pL1Ref: pL1Ref, pL2Ref: pL2Ref, pL1LM4: pL1LM4, pL2LM4: pL2LM4,
                pL1NAX: pL1NAX, pL2NAX: pL2NAX
            )
        }
    }

    private func runL1L2ParityForRows(
        rows: Int, hal: QWHal, numBlocks: Int, ratio: Int, ropeDim: Int,
        idxH: Int, idxD: Int, hidden: Int, blkSz: Int, mscale: Float, rmsOff: Int,
        invBuf: any MTLBuffer, poolFP16: any MTLBuffer, poolPolar: any MTLBuffer,
        pPrep: any MTLComputePipelineState, pL1Ref: any MTLComputePipelineState,
        pL2Ref: any MTLComputePipelineState, pL1LM4: any MTLComputePipelineState,
        pL2LM4: any MTLComputePipelineState, pL1NAX: (any MTLComputePipelineState)?,
        pL2NAX: (any MTLComputePipelineState)?
    ) throws {
        let dev = hal.device
        let pos0 = numBlocks * ratio - rows
        let maxColsL1 = (pos0 + rows) / ratio
        let qInit = (0..<(rows * idxH * idxD)).map { Self.prng(rows * 8191 + $0 + 19) * 0.5 }
        let qRef = try makeF16Buf(dev, qInit)
        let qPol = try makeF16Buf(dev, qInit)
        let ln1 = try makeF16Buf(dev, (0..<(rows * hidden)).map { Self.prng(rows * 331 + $0) * 0.4 })
        let wProj = try makeF16Buf(dev, (0..<(idxH * hidden)).map { Self.prng($0 + 409) * 0.2 })
        let wRef = try XCTUnwrap(dev.makeBuffer(length: rows * idxH * 4, options: .storageModeShared))
        let wPol = try XCTUnwrap(dev.makeBuffer(length: rows * idxH * 4, options: .storageModeShared))

        let candStride = 16
        let candBlocks = try XCTUnwrap(dev.makeBuffer(length: rows * candStride * 4, options: .storageModeShared))
        let candCount = try XCTUnwrap(dev.makeBuffer(length: rows * 4, options: .storageModeShared))
        let cbPtr = candBlocks.contents().bindMemory(to: Int32.self, capacity: rows * candStride)
        let ccPtr = candCount.contents().bindMemory(to: Int32.self, capacity: rows)
        let chosenBlocks: [Int32] = [0, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19]
        for r in 0..<rows {
            ccPtr[r] = Int32(chosenBlocks.count)
            for (bi, bVal) in chosenBlocks.enumerated() { cbPtr[r * candStride + bi] = bVal }
        }
        let maxColsL2 = chosenBlocks.count * blkSz
        let scoreStride = max(maxColsL1, maxColsL2) + 3
        let scLen = rows * scoreStride * 4
        let scL1Ref = try XCTUnwrap(dev.makeBuffer(length: scLen, options: .storageModeShared))
        let scL1LM4 = try XCTUnwrap(dev.makeBuffer(length: scLen, options: .storageModeShared))
        let scL1NAX = try XCTUnwrap(dev.makeBuffer(length: scLen, options: .storageModeShared))
        let scL2Ref = try XCTUnwrap(dev.makeBuffer(length: scLen, options: .storageModeShared))
        let scL2LM4 = try XCTUnwrap(dev.makeBuffer(length: scLen, options: .storageModeShared))
        let scL2NAX = try XCTUnwrap(dev.makeBuffer(length: scLen, options: .storageModeShared))

        let wScale = 1.0 / Float(idxH * idxD).squareRoot()
        var prepRef = QWHCAAttnOperator.IdxPrepParams(
            T: UInt32(rows), pos0: UInt32(pos0), hidden: UInt32(hidden),
            indexHeads: UInt32(idxH), indexHeadDim: UInt32(idxD),
            ropeDim: UInt32(ropeDim), mscale: mscale, weightScale: wScale
        )
        var prepPol = prepRef; prepPol.ropeDim = UInt32(ropeDim) | 0x8000_0000
        var sL1Ref = QWHCAAttnOperator.IdxScoreParams(
            batchRows: UInt32(rows), rowOffset: 0, pos0: UInt32(pos0), compressRatio: UInt32(ratio),
            indexHeads: UInt32(idxH), indexHeadDim: UInt32(idxD), scoreStride: UInt32(scoreStride),
            candStride: UInt32(candStride), blockSize: UInt32(blkSz), maxCols: UInt32(maxColsL1)
        )
        var sL1Pol = QWHCAAttnOperator.IdxMZFScoreParams(
            batchRows: UInt32(rows), rowOffset: 0, pos0: UInt32(pos0), compressRatio: UInt32(ratio),
            indexHeads: UInt32(idxH), indexHeadDim: UInt32(idxD), scoreStride: UInt32(scoreStride),
            candStride: UInt32(candStride), blockSize: UInt32(blkSz), maxCols: UInt32(maxColsL1),
            polarRmsByteOff: UInt32(rmsOff)
        )
        var sL2Ref = sL1Ref; sL2Ref.maxCols = UInt32(maxColsL2)
        var sL2Pol = sL1Pol; sL2Pol.maxCols = UInt32(maxColsL2)

        let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
        enc.setComputePipelineState(pPrep)
        enc.setBuffer(qRef, offset: 0, index: 0); enc.setBuffer(ln1, offset: 0, index: 1)
        enc.setBuffer(wProj, offset: 0, index: 2); enc.setBuffer(invBuf, offset: 0, index: 3)
        enc.setBuffer(wRef, offset: 0, index: 4)
        enc.setBytes(&prepRef, length: MemoryLayout<QWHCAAttnOperator.IdxPrepParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: idxH, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.setBuffer(qPol, offset: 0, index: 0); enc.setBuffer(wPol, offset: 0, index: 4)
        enc.setBytes(&prepPol, length: MemoryLayout<QWHCAAttnOperator.IdxPrepParams>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: idxH, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        enc.setComputePipelineState(pL1Ref)
        enc.setBuffer(qRef, offset: 0, index: 0); enc.setBuffer(wRef, offset: 0, index: 1)
        enc.setBuffer(poolFP16, offset: 0, index: 2); enc.setBuffer(scL1Ref, offset: 0, index: 3)
        enc.setBytes(&sL1Ref, length: MemoryLayout<QWHCAAttnOperator.IdxScoreParams>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (maxColsL1 + 3) / 4, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pL1LM4)
        enc.setBuffer(qPol, offset: 0, index: 0); enc.setBuffer(wPol, offset: 0, index: 1)
        enc.setBuffer(poolPolar, offset: 0, index: 2); enc.setBuffer(scL1LM4, offset: 0, index: 3)
        enc.setBytes(&sL1Pol, length: MemoryLayout<QWHCAAttnOperator.IdxMZFScoreParams>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (maxColsL1 + 31) / 32, height: (rows + 3) / 4, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        if let pL1NAX {
            enc.setComputePipelineState(pL1NAX); enc.setBuffer(scL1NAX, offset: 0, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: (maxColsL1 + 63) / 64, height: (rows + 3) / 4, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        enc.setComputePipelineState(pL2Ref)
        enc.setBuffer(qRef, offset: 0, index: 0); enc.setBuffer(wRef, offset: 0, index: 1)
        enc.setBuffer(poolFP16, offset: 0, index: 2); enc.setBuffer(candBlocks, offset: 0, index: 3)
        enc.setBuffer(candCount, offset: 0, index: 4); enc.setBuffer(scL2Ref, offset: 0, index: 5)
        enc.setBytes(&sL2Ref, length: MemoryLayout<QWHCAAttnOperator.IdxScoreParams>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (maxColsL2 + 3) / 4, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(pL2LM4)
        enc.setBuffer(qPol, offset: 0, index: 0); enc.setBuffer(wPol, offset: 0, index: 1)
        enc.setBuffer(poolPolar, offset: 0, index: 2); enc.setBuffer(candBlocks, offset: 0, index: 3)
        enc.setBuffer(candCount, offset: 0, index: 4); enc.setBuffer(scL2LM4, offset: 0, index: 5)
        enc.setBytes(&sL2Pol, length: MemoryLayout<QWHCAAttnOperator.IdxMZFScoreParams>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (maxColsL2 + 31) / 32, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        if let pL2NAX {
            enc.setComputePipelineState(pL2NAX); enc.setBuffer(scL2NAX, offset: 0, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: (maxColsL2 + 63) / 64, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        verifyScores(label: "L1 T=\(rows)", rows: rows, cols: maxColsL1, stride: scoreStride,
                     ref: scL1Ref, lm4: scL1LM4, nax: pL1NAX != nil ? scL1NAX : nil)
        verifyScores(label: "L2 T=\(rows)", rows: rows, cols: maxColsL2, stride: scoreStride,
                     ref: scL2Ref, lm4: scL2LM4, nax: pL2NAX != nil ? scL2NAX : nil)
    }

    private func verifyScores(
        label: String, rows: Int, cols: Int, stride: Int,
        ref: any MTLBuffer, lm4: any MTLBuffer, nax: (any MTLBuffer)?
    ) {
        let rPtr = ref.contents().bindMemory(to: Float.self, capacity: rows * stride)
        let lPtr = lm4.contents().bindMemory(to: Float.self, capacity: rows * stride)
        let nPtr = nax?.contents().bindMemory(to: Float.self, capacity: rows * stride)
        var dotL: Float = 0, aL: Float = 0, bL: Float = 0, maxNaxDiff: Float = 0
        for r in 0..<rows {
            for c in 0..<cols {
                let idx = r * stride + c
                let rv = rPtr[idx], lv = lPtr[idx]
                if rv == -Float.infinity {
                    XCTAssertEqual(lv, -Float.infinity, "\(label) LM4 expected -inf at (\(r),\(c))")
                    if let nPtr { XCTAssertEqual(nPtr[idx], -Float.infinity, "\(label) NAX expected -inf at (\(r),\(c))") }
                } else {
                    dotL += lv * rv; aL += lv * lv; bL += rv * rv
                    if let nPtr { maxNaxDiff = max(maxNaxDiff, abs(nPtr[idx] - lv)) }
                }
            }
        }
        let cosSim = dotL / max(1e-9, (aL * bL).squareRoot())
        XCTAssertGreaterThan(cosSim, 0.99, "\(label) Polar-LM4 cosine=\(cosSim)")
        if nPtr != nil {
            XCTAssertLessThan(maxNaxDiff, 2e-3, "\(label) NAX vs LM4 maxDiff=\(maxNaxDiff)")
        }
    }

    func testHCAResolveMZFModeRejectsExactNAXAndHonorsChipTierAndUMAPromotion() throws {
        let geo = try makeLearnedHCAGeometry(learned: true)
        let hca = try XCTUnwrap(geo.hcaConfig)
        XCTAssertEqual(QWHCAAttnOperator.resolveMZFMode(requested: .exactNAX, hca: hca, isMetal4TensorCapable: true, supportsSimdgroupMMA: true), .off)
        XCTAssertEqual(QWHCAAttnOperator.resolveMZFMode(requested: .off, hca: hca, isMetal4TensorCapable: true, supportsSimdgroupMMA: true), .off)
        XCTAssertEqual(QWHCAAttnOperator.resolveMZFMode(requested: .auto, hca: hca, isMetal4TensorCapable: true, supportsSimdgroupMMA: true), .polarNAX)
        XCTAssertEqual(QWHCAAttnOperator.resolveMZFMode(requested: .auto, hca: hca, isMetal4TensorCapable: false, supportsSimdgroupMMA: true, m1m4UMAPromote: false), .off)
        XCTAssertEqual(QWHCAAttnOperator.resolveMZFMode(requested: .auto, hca: hca, isMetal4TensorCapable: false, supportsSimdgroupMMA: true, m1m4UMAPromote: true), .polarNAX)
        XCTAssertEqual(QWHCAAttnOperator.resolveMZFMode(requested: .polarNAX, hca: hca, isMetal4TensorCapable: false, supportsSimdgroupMMA: true), .polarNAX)
    }
}
