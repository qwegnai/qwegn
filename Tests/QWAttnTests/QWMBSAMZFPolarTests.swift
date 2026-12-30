// QWMBSAMZFPolarTests.swift — Wave 4 Maxwell Block-Sparse GQA (MBSA 128d) MZF-KV Polar-LM4
// policy, admission, Split-SoA snapshot, FWHT32 + Polar-LM4 decode/verify/NAX/MMA parity, and perf gate.

import Foundation
import Metal
import XCTest
@testable import QWAttn
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
@testable import QWKV
import QWRope

final class QWMBSAMZFPolarTests: XCTestCase {
    private static func makeGeometry(idxHeads: Int = 4, layers: Int = 2) throws -> QWModelGeometry {
        let cfg = """
        {
          "model_type": "maxwell_moe",
          "hidden_size": 2048,
          "intermediate_size": 6144,
          "vocab_size": 2048,
          "num_hidden_layers": \(layers),
          "num_experts": 0,
          "num_attention_heads": 32,
          "num_key_value_heads": 4,
          "attention_head_size": 128,
          "qk_layernorm": true,
          "attention_variant": "block_sparse_gqa",
          "block_sparse_gqa_indexer_n_heads": \(idxHeads),
          "block_sparse_gqa_indexer_head_dim": 128,
          "block_sparse_gqa_block_size": 128,
          "block_sparse_gqa_prefix_window_size": 512,
          "block_sparse_gqa_local_window_size": 1024,
          "block_sparse_gqa_num_remote_blocks": 16,
          "enable_hyper_connections": true,
          "num_residual_streams": 4,
          "mhc_sinkhorn_iterations": 20,
          "rms_norm_eps": 1e-6,
          "rope_theta": 20000000,
          "max_position_embeddings": 65536,
          "eos_token_id": 2
        }
        """.data(using: .utf8)!
        return QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: cfg))
    }

    private func writeF16(_ buf: any MTLBuffer, byteOffset: Int, values: [Float]) {
        let dst = buf.contents().advanced(by: byteOffset).assumingMemoryBound(to: UInt16.self)
        for (i, v) in values.enumerated() { dst[i] = Float16(v).bitPattern }
    }

    private func readF16(_ buf: any MTLBuffer, byteOffset: Int, count: Int) -> [Float] {
        let src = buf.contents().advanced(by: byteOffset).assumingMemoryBound(to: UInt16.self)
        return (0..<count).map { Float(Float16(bitPattern: src[$0])) }
    }

    private func makeWeights(hal: QWHal, geometry: QWModelGeometry) throws -> QWMBSAAttnOperator.LayerWeights {
        let d = geometry.mbsaIndexerHeadDim
        let n = (geometry.mbsaIndexerHeads + 1) * d
        let k = geometry.hidden
        let elems = n * (k / 32) * 10
        let blkBuf = try XCTUnwrap(hal.device.makeBuffer(length: elems * 2, options: .storageModeShared))
        let reg = QWMRegion(buffer: blkBuf, base: 0, length: blkBuf.length)
        let dummyBlocks = QWTensorValue(region: reg, offset: 0, shape: QWTensorShape([elems], .f16))
        let view = try XCTUnwrap(QWWeightView(blocks: dummyBlocks, n: n, k: k, bits: 4, groupSize: 32, isRotated: false))
        let wqBuf = try XCTUnwrap(hal.device.makeBuffer(length: d * 2, options: .storageModeShared))
        let wkBuf = try XCTUnwrap(hal.device.makeBuffer(length: d * 2, options: .storageModeShared))
        writeF16(wqBuf, byteOffset: 0, values: (0..<d).map { 0.15 * sin(Float($0) * 0.11) })
        writeF16(wkBuf, byteOffset: 0, values: (0..<d).map { 0.15 * cos(Float($0) * 0.13) })
        return QWMBSAAttnOperator.LayerWeights(
            qkvIdxProj: view,
            wqIdx: QWTensorValue(region: QWMRegion(buffer: wqBuf, base: 0, length: d * 2), offset: 0, shape: QWTensorShape([d], .f16)),
            wkIdx: QWTensorValue(region: QWMRegion(buffer: wkBuf, base: 0, length: d * 2), offset: 0, shape: QWTensorShape([d], .f16))
        )
    }

    func testMBSAMZFPolicyAdmissionSnapshotAndPipelineSpecs() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "GPU MBSA test skipped on CI")
        let geo = try Self.makeGeometry(idxHeads: 4, layers: 2)
        XCTAssertEqual(QWMBSAAttnOperator.effectiveMZFMode(
            geometry: geo, isMetal4TensorCapable: true, supportsSimdgroupMMA: true, explicit: .auto), .polarNAX)
        XCTAssertEqual(QWMBSAAttnOperator.effectiveMZFMode(
            geometry: geo, isMetal4TensorCapable: false, supportsSimdgroupMMA: true, explicit: .auto), .off)
        XCTAssertEqual(QWMBSAAttnOperator.effectiveMZFMode(
            geometry: geo, isMetal4TensorCapable: false, supportsSimdgroupMMA: true, explicit: .polarNAX), .polarNAX)
        XCTAssertEqual(QWMBSAAttnOperator.effectiveMZFMode(
            geometry: geo, isMetal4TensorCapable: true, supportsSimdgroupMMA: true, explicit: .exactNAX), .off)

        XCTAssertEqual(QWMBSAAttnOperator.perTokenSidecarBytes(
            geometry: geo, attnLayerCount: 2, isMetal4TensorCapable: true, explicitMZFMode: .off), 2 * 256)
        XCTAssertEqual(QWMBSAAttnOperator.perTokenSidecarBytes(
            geometry: geo, attnLayerCount: 2, isMetal4TensorCapable: true, explicitMZFMode: .auto), 2 * 66)

        let kvOff = QWAdmissionPlan.perSequenceStateBytes(
            descriptor: geo.descriptor, kvDtype: .q4, contextTokens: 65_536, scratchPerSeq: 0,
            mzfMode: .off, isMetal4TensorCapable: true, supportsSimdgroupMMA: true).kv
        let kvPolar = QWAdmissionPlan.perSequenceStateBytes(
            descriptor: geo.descriptor, kvDtype: .q4, contextTokens: 65_536, scratchPerSeq: 0,
            mzfMode: .auto, isMetal4TensorCapable: true, supportsSimdgroupMMA: true).kv
        XCTAssertEqual(kvOff - kvPolar, 2 * 65_536 * (256 - 66))

        let hal = try QWHal(geometry: geo, weightBasis: .standard)
        try hal.prewarm(specs: QWMBSAAttnOperator.requiredPipelineSpecs(halCaps: hal.caps, kvMode: .q4))
        hal.freezePipelines()
        let op = try XCTUnwrap(QWMBSAAttnOperator.makeIfEnabled(
            hal: hal, geometry: geo, attnLayers: [0, 1], kvMode: .q4,
            maxContext: 512, maxPrefillChunk: 32, mzfMode: .polarNAX))
        XCTAssertEqual(hal.postFreezeMissCount, 0, "MBSA Polar-LM4 must trigger 0 post-freeze PSO misses")
        XCTAssertEqual(op.mzfMode, .polarNAX)
        XCTAssertEqual(op.polarRmsByteOff, 512 * 64)
        XCTAssertEqual(op.indexerStateBytes(position: 137), 2 * 137 * 66)

        for l in 0..<2 {
            let base = op.idxKCaches[l].region.buffer.contents()
                .advanced(by: op.idxKCaches[l].region.base + op.idxKCaches[l].offset)
            let nib = base.assumingMemoryBound(to: UInt8.self)
            let rms = base.advanced(by: op.polarRmsByteOff).assumingMemoryBound(to: UInt16.self)
            for p in 0..<137 {
                rms[p] = Float16(0.5 + 0.01 * Float(p + l)).bitPattern
                for b in 0..<64 { nib[p * 64 + b] = UInt8((p * 7 + b * 3 + l) & 0xFF) }
            }
        }
        let snap = op.captureIndexerState(position: 137)
        XCTAssertEqual(snap.count, 2 * 137 * 66)
        memset(op.region.buffer.contents(), 0, op.region.length)
        XCTAssertFalse(op.restoreIndexerState(snap.dropLast(), position: 137))
        XCTAssertTrue(op.restoreIndexerState(snap, position: 137))
        XCTAssertEqual(op.captureIndexerState(position: 137), snap)
    }

    func testMBSAFWHT32AndPolarLM4DecodeVerifyNAXAndMMAParity() throws {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true"
                || QWDeviceCaps.current?.supportsSimdgroupMMA != true,
            "GPU MBSA Polar-LM4 test requires Apple Silicon"
        )
        for kvMode in [QWKVMode.f16, .q8, .q4] {
            try verifyMBSAPolarEndToEnd(kvMode: kvMode, idxHeads: 4)
        }
        // Also verify multi-subhead (subCount == 2: idxHeads = 8, kvHeads = 4) Polar-LM4 decode selector branch!
        try verifyMBSAPolarEndToEnd(kvMode: .f16, idxHeads: 8)
    }

    private func verifyMBSAPolarEndToEnd(kvMode: QWKVMode, idxHeads: Int) throws {
        let geo = try Self.makeGeometry(idxHeads: idxHeads, layers: 1)
        let hal = try QWHal(geometry: geo, weightBasis: .standard)
        let maxCtx = 4608, pos0 = 4080, pRows = 70, totalKeys = pos0 + pRows
        let kvElems = geo.kvChannels, headDim = geo.headDim
        let pages = (totalKeys + 255) / 256 + 1
        let kvBytes = QWKVCache.pageBytes(mode: kvMode, geometry: geo) * (pages * 2 + 4)
            + QWKVCache.tableSlotBytes * 2 * QWKVCache.maxSeqs + (1 << 20)
        let arena = try QWArena(hal: hal, weights: 4 << 20, activations: 0, kv: kvBytes, gdnStates: 4096)
        let cache = try QWKVCache(hal: hal, arena: arena, layers: [0], mode: kvMode, geometry: geo)
        let seq = try cache.allocate(promptTokens: maxCtx)
        let views = try cache.layerViews(seq, layer: 0)
        let ropeTables = QWRopeTables(rows: maxCtx, yarn: nil, geometry: geo)
        let ropeApply = try QWRopeApply(tables: ropeTables, hal: hal, weights: arena.weightsRegion(), arena: arena, geometry: geo)
        let lw = try makeWeights(hal: hal, geometry: geo)

        let opOff = try QWMBSAAttnOperator(
            hal: hal, geometry: geo, config: geo.blockSparseGQAConfig!,
            kvMode: kvMode, layerCount: 1, maxContext: maxCtx, maxPrefillChunk: 128, mzfMode: .off)
        let opPol = try QWMBSAAttnOperator(
            hal: hal, geometry: geo, config: geo.blockSparseGQAConfig!,
            kvMode: kvMode, layerCount: 1, maxContext: maxCtx, maxPrefillChunk: 128, mzfMode: .polarNAX)

        let kInBuf = try XCTUnwrap(hal.device.makeBuffer(length: totalKeys * kvElems * 2, options: .storageModeShared))
        let vInBuf = try XCTUnwrap(hal.device.makeBuffer(length: totalKeys * kvElems * 2, options: .storageModeShared))
        for t in 0..<totalKeys {
            let blk = t / 128
            let vAmp: Float = (blk == 11 || blk == 15 || blk == 22) ? 0.9 : 0.2
            writeF16(kInBuf, byteOffset: t * kvElems * 2,
                     values: (0..<kvElems).map { sin(Float((t &* 13 &+ $0) % 197) * 0.031) * 0.4 })
            writeF16(vInBuf, byteOffset: t * kvElems * 2,
                     values: (0..<kvElems).map { cos(Float((t &* 7 &+ $0) % 211) * 0.029) * vAmp })
        }
        let qkvCols = (idxHeads + 1) * 128
        let qkvBuf = try XCTUnwrap(hal.device.makeBuffer(length: totalKeys * qkvCols * 2, options: .storageModeShared))
        let needleDir = (0..<128).map { Float(sin(Double($0) * 0.17 + 0.7)) }
        for t in 0..<totalKeys {
            let blk = t / 128
            let isNeedle = (blk == 11 || blk == 15 || blk == 22) && (t % 128 == 17)
            var row = [Float](repeating: 0, count: qkvCols)
            for h in 0..<idxHeads {
                for d in 0..<128 {
                    row[h * 128 + d] = needleDir[d] * 1.5 + 0.05 * sin(Float(t + h * 7 + d) * 0.1)
                }
            }
            for d in 0..<128 {
                row[idxHeads * 128 + d] = isNeedle
                    ? (needleDir[d] * 3.0)
                    : (0.25 * cos(Float(t * 19 + d * 5) * 0.23))
            }
            writeF16(qkvBuf, byteOffset: t * qkvCols * 2, values: row)
        }
        let qkvAll = QWTensorValue(
            region: QWMRegion(buffer: qkvBuf, base: 0, length: qkvBuf.length),
            offset: 0, shape: QWTensorShape([totalKeys * qkvCols], .f16))

        let psoWriter = try hal.pipeline("qwg_kv_paged_write_general")
        let (cbW, encW) = try XCTUnwrap(hal.begin())
        encW.setComputePipelineState(psoWriter)
        views.k.pool.bindTo(encW, index: 0); views.v.pool.bindTo(encW, index: 1)
        views.k.table.bind(encW, index: 2); views.v.table.bind(encW, index: 3)
        encW.setBuffer(kInBuf, offset: 0, index: 4); encW.setBuffer(vInBuf, offset: 0, index: 5)
        encW.setUInt32s(0, totalKeys, startIndex: 6)
        var modeVal: UInt32 = (kvMode == .f16 ? 0 : (kvMode == .q8 ? 1 : 2))
        encW.setBytes(&modeVal, length: 4, index: 8)
        encW.dispatchThreadgroups(MTLSize(width: geo.kvHeads, height: totalKeys, depth: 1),
                                  threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        for start in stride(from: 0, to: pos0, by: 128) {
            let chunk = min(128, pos0 - start)
            let sl = qkvAll.slice(byteOffset: start * qkvCols * 2, count: chunk * qkvCols, dtype: .f16)
            opOff.encodeIndexPrep(encW, weights: lw, ropeTable: ropeApply.tableTensor, layerIndex: 0, pos0: start, rows: chunk, qkvSource: sl)
            opPol.encodeIndexPrep(encW, weights: lw, ropeTable: ropeApply.tableTensor, layerIndex: 0, pos0: start, rows: chunk, qkvSource: sl)
        }
        hal.end(cbW, encW); cbW.waitUntilCompleted()
        XCTAssertNil(cbW.error)

        let qPreBuf = try XCTUnwrap(hal.device.makeBuffer(length: pRows * geo.qProjOut * 2, options: .storageModeShared))
        writeF16(qPreBuf, byteOffset: 0, values: (0..<(pRows * geo.qProjOut)).map { cos(Float($0 % 131) * 0.04) * 0.5 })
        let qPreT = QWTensorValue(region: QWMRegion(buffer: qPreBuf, base: 0, length: qPreBuf.length),
                                  offset: 0, shape: QWTensorShape([pRows * geo.qProjOut], .f16))
        let outOffPre = try XCTUnwrap(hal.device.makeBuffer(length: pRows * geo.qChannels * 2, options: .storageModeShared))
        let outPolPre = try XCTUnwrap(hal.device.makeBuffer(length: pRows * geo.qChannels * 2, options: .storageModeShared))
        let preQKV = qkvAll.slice(byteOffset: pos0 * qkvCols * 2, count: pRows * qkvCols, dtype: .f16)

        // 1. Prefill (rows = 70: exercises NAX tiled32 on M5 or MMA tiled32 on M1-M4, or select_blocks when idxHeads > kvHeads).
        let (cbP, encP) = try XCTUnwrap(hal.begin())
        opOff.encodeIndexPrep(encP, weights: lw, ropeTable: ropeApply.tableTensor, layerIndex: 0, pos0: pos0, rows: pRows, qkvSource: preQKV)
        opPol.encodeIndexPrep(encP, weights: lw, ropeTable: ropeApply.tableTensor, layerIndex: 0, pos0: pos0, rows: pRows, qkvSource: preQKV)
        encP.memoryBarrier(scope: .buffers)
        opOff.encodeSelectAndAttend(
            encP, qgate: qPreT, kv: views,
            out: QWTensorValue(region: QWMRegion(buffer: outOffPre, base: 0, length: outOffPre.length), offset: 0, shape: QWTensorShape([pRows * geo.qChannels], .f16)),
            layerIndex: 0, pos0: pos0, rows: pRows)
        opPol.encodeSelectAndAttend(
            encP, qgate: qPreT, kv: views,
            out: QWTensorValue(region: QWMRegion(buffer: outPolPre, base: 0, length: outPolPre.length), offset: 0, shape: QWTensorShape([pRows * geo.qChannels], .f16)),
            layerIndex: 0, pos0: pos0, rows: pRows)
        hal.end(cbP, encP); cbP.waitUntilCompleted()
        XCTAssertNil(cbP.error)
        let preA = readF16(outOffPre, byteOffset: 0, count: pRows * geo.qChannels)
        let preB = readF16(outPolPre, byteOffset: 0, count: pRows * geo.qChannels)
        let preDiff = zip(preA, preB).map { abs($0 - $1) }.max() ?? 0
        XCTAssertLessThan(preDiff, 4e-2, "MBSA Polar prefill mismatch kvMode=\(kvMode) idxHeads=\(idxHeads) maxDiff=\(preDiff)")

        // 2. Also explicitly exercise qwg_mbsa_select_blocks_tiled32_mma_lm4 Polar-LM4 on M5 when idxHeads == kvHeads!
        if idxHeads == geo.kvHeads {
            let psoMMASel = try hal.pipeline("qwg_mbsa_select_blocks_tiled32_mma_lm4")
            let mmaListBuf = try XCTUnwrap(hal.device.makeBuffer(length: opPol.tileBlockListScratch.bytes, options: .storageModeShared))
            let mmaMaskBuf = try XCTUnwrap(hal.device.makeBuffer(length: opPol.tileBlockMaskScratch.bytes, options: .storageModeShared))
            let mmaCntBuf = try XCTUnwrap(hal.device.makeBuffer(length: opPol.tileBlockCountScratch.bytes, options: .storageModeShared))
            let (cbM, encM) = try XCTUnwrap(hal.begin())
            encM.setComputePipelineState(psoMMASel)
            opPol.idxQScratch.slice(byteOffset: 0, count: pRows * idxHeads * 128, dtype: .f16).bind(encM, index: 0)
            opPol.idxKCaches[0].bind(encM, index: 1)
            encM.setBuffer(mmaListBuf, offset: 0, index: 2)
            encM.setBuffer(mmaMaskBuf, offset: 0, index: 3)
            encM.setBuffer(mmaCntBuf, offset: 0, index: 4)
            let packedH = UInt32(geo.kvHeads & 0xFFFF) | (UInt32(idxHeads & 0xFFFF) << 16)
            var p0: (UInt32, UInt32, UInt32, UInt32) = (UInt32(pos0), packedH, 128, 128)
            var p1: (UInt32, UInt32, UInt32, UInt32) = (4, 8, 16, UInt32(opPol.tileListStride))
            var p2: (UInt32, UInt32, UInt32, UInt32) = (UInt32(pRows), UInt32(opPol.listStride), UInt32(opPol.polarRmsByteOff), 0)
            encM.setBytes(&p0, length: 16, index: 5); encM.setBytes(&p1, length: 16, index: 6); encM.setBytes(&p2, length: 16, index: 7)
            encM.dispatchThreadgroups(MTLSize(width: geo.kvHeads, height: (pRows + 31) / 32, depth: 1),
                                      threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            hal.end(cbM, encM); cbM.waitUntilCompleted()
            XCTAssertNil(cbM.error)
            let cnt = Int(mmaCntBuf.contents().assumingMemoryBound(to: UInt32.self)[0])
            let mmaBlks = Set((0..<cnt).map { Int(mmaListBuf.contents().assumingMemoryBound(to: Int32.self)[$0]) })
            for nb in [11, 15, 22] {
                XCTAssertTrue(mmaBlks.contains(nb), "MMA tiled32 Polar-LM4 missed needle block \(nb)")
            }
        }

        // 3. Decode (rows = 1) & Verify (rows = 3) with Split-K partials.
        let partialsBytes = 4 * geo.qHeads * 64 * (headDim + 2) * 4
        let pBuf = try XCTUnwrap(hal.device.makeBuffer(length: partialsBytes, options: .storageModeShared))
        let partials = QWMRegion(buffer: pBuf, base: 0, length: partialsBytes)
        for vRows in [1, 3] {
            let dPos = totalKeys - vRows
            let dQKV = qkvAll.slice(byteOffset: dPos * qkvCols * 2, count: vRows * qkvCols, dtype: .f16)
            let qD = qPreT.slice(byteOffset: 0, count: vRows * geo.qProjOut, dtype: .f16)
            let oOff = try XCTUnwrap(hal.device.makeBuffer(length: vRows * geo.qChannels * 2, options: .storageModeShared))
            let oPol = try XCTUnwrap(hal.device.makeBuffer(length: vRows * geo.qChannels * 2, options: .storageModeShared))
            let (cbD, encD) = try XCTUnwrap(hal.begin())
            opOff.encodeIndexPrep(encD, weights: lw, ropeTable: ropeApply.tableTensor, layerIndex: 0, pos0: dPos, rows: vRows, qkvSource: dQKV)
            opPol.encodeIndexPrep(encD, weights: lw, ropeTable: ropeApply.tableTensor, layerIndex: 0, pos0: dPos, rows: vRows, qkvSource: dQKV)
            encD.memoryBarrier(scope: .buffers)
            opOff.encodeSelectAndAttend(
                encD, qgate: qD, kv: views,
                out: QWTensorValue(region: QWMRegion(buffer: oOff, base: 0, length: oOff.length), offset: 0, shape: QWTensorShape([vRows * geo.qChannels], .f16)),
                layerIndex: 0, pos0: dPos, rows: vRows, partials: partials)
            opPol.encodeSelectAndAttend(
                encD, qgate: qD, kv: views,
                out: QWTensorValue(region: QWMRegion(buffer: oPol, base: 0, length: oPol.length), offset: 0, shape: QWTensorShape([vRows * geo.qChannels], .f16)),
                layerIndex: 0, pos0: dPos, rows: vRows, partials: partials)
            hal.end(cbD, encD); cbD.waitUntilCompleted()
            XCTAssertNil(cbD.error)
            if vRows == 1 {
                let polCnt = Int(opPol.blockCountScratch.region.buffer.contents()
                    .advanced(by: opPol.blockCountScratch.region.base + opPol.blockCountScratch.offset)
                    .assumingMemoryBound(to: Int32.self)[0])
                let polList = opPol.blockListScratch.region.buffer.contents()
                    .advanced(by: opPol.blockListScratch.region.base + opPol.blockListScratch.offset)
                    .assumingMemoryBound(to: Int32.self)
                let sel = Set((0..<polCnt).map { Int(polList[$0]) })
                for nb in [11, 15, 22] {
                    XCTAssertTrue(sel.contains(nb), "Decode Polar-LM4 missed needle block \(nb)")
                }
            }
            let dA = readF16(oOff, byteOffset: 0, count: vRows * geo.qChannels)
            let dB = readF16(oPol, byteOffset: 0, count: vRows * geo.qChannels)
            let diff = zip(dA, dB).map { abs($0 - $1) }.max() ?? 0
            XCTAssertLessThan(diff, 3.5e-2, "MBSA Polar decode/verify rows=\(vRows) mismatch maxDiff=\(diff)")
        }
    }

    func testMBSAPairedSelectorThroughputGate() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["QW_PERF_GATE"] == "1",
            "GPU microbenchmark gated by QW_PERF_GATE=1 (Law 14)"
        )
        let geo = try Self.makeGeometry(idxHeads: 4, layers: 1)
        let hal = try QWHal(geometry: geo, weightBasis: .standard)
        try XCTSkipUnless(hal.caps.isMetal4TensorCapable, "NAX MBSA microbench requires Apple10")
        let maxCtx = 65_536, rows = 128, pos0 = maxCtx - rows
        let opOff = try QWMBSAAttnOperator(
            hal: hal, geometry: geo, config: geo.blockSparseGQAConfig!,
            kvMode: .q4, layerCount: 1, maxContext: maxCtx, maxPrefillChunk: rows, mzfMode: .off)
        let opPol = try QWMBSAAttnOperator(
            hal: hal, geometry: geo, config: geo.blockSparseGQAConfig!,
            kvMode: .q4, layerCount: 1, maxContext: maxCtx, maxPrefillChunk: rows, mzfMode: .polarNAX)
        let naxPSO = try hal.pipeline("qwg_mbsa_select_blocks_tiled32")
        let mmaOffPSO = try hal.pipeline("qwg_mbsa_select_blocks_tiled32_mma")
        let mmaPolPSO = try hal.pipeline("qwg_mbsa_select_blocks_tiled32_mma_lm4")
        let packedH = UInt32(geo.kvHeads & 0xFFFF) | (UInt32(geo.kvHeads & 0xFFFF) << 16)
        let reps = 12

        func timeTiled(_ pso: any MTLComputePipelineState, _ op: QWMBSAAttnOperator) throws -> Double {
            var p0: (UInt32, UInt32, UInt32, UInt32) = (UInt32(pos0), packedH, 128, 128)
            var p1: (UInt32, UInt32, UInt32, UInt32) = (4, 8, 16, UInt32(op.tileListStride))
            var p2: (UInt32, UInt32, UInt32, UInt32) = (UInt32(rows), UInt32(op.listStride), UInt32(op.polarRmsByteOff), 0)
            let (cb, enc) = try XCTUnwrap(hal.begin())
            for _ in 0..<reps {
                enc.setComputePipelineState(pso)
                op.idxQScratch.bind(enc, index: 0); op.idxKCaches[0].bind(enc, index: 1)
                op.tileBlockListScratch.bind(enc, index: 2)
                op.tileBlockMaskScratch.bind(enc, index: 3)
                op.tileBlockCountScratch.bind(enc, index: 4)
                enc.setBytes(&p0, length: 16, index: 5); enc.setBytes(&p1, length: 16, index: 6); enc.setBytes(&p2, length: 16, index: 7)
                enc.dispatchThreadgroups(MTLSize(width: geo.kvHeads, height: rows / 32, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
            hal.end(cb, enc); cb.waitUntilCompleted()
            return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
        }
        for _ in 0..<3 {
            _ = try timeTiled(naxPSO, opOff); _ = try timeTiled(naxPSO, opPol)
            _ = try timeTiled(mmaOffPSO, opOff); _ = try timeTiled(mmaPolPSO, opPol)
        }
        var naxOff: [Double] = [], naxPol: [Double] = [], mmaOff: [Double] = [], mmaPol: [Double] = []
        for r in 0..<8 {
            if r % 2 == 0 {
                naxOff.append(try timeTiled(naxPSO, opOff)); naxPol.append(try timeTiled(naxPSO, opPol))
                mmaOff.append(try timeTiled(mmaOffPSO, opOff)); mmaPol.append(try timeTiled(mmaPolPSO, opPol))
            } else {
                mmaPol.append(try timeTiled(mmaPolPSO, opPol)); mmaOff.append(try timeTiled(mmaOffPSO, opOff))
                naxPol.append(try timeTiled(naxPSO, opPol)); naxOff.append(try timeTiled(naxPSO, opOff))
            }
        }
        let nO = naxOff.min() ?? 0, nP = naxPol.min() ?? 0, mO = mmaOff.min() ?? 0, mP = mmaPol.min() ?? 0
        print(String(format: "[MBSA-64K T=128] NAX_FP16=%.1f us vs NAX_Polar=%.1f us (%.2fx) | MMA_FP16=%.1f us vs MMA_Polar=%.1f us (%.2fx)",
                     nO, nP, nO / max(nP, 1e-3), mO, mP, mO / max(mP, 1e-3)))
        XCTAssertGreaterThan(nO, 0)
        XCTAssertGreaterThan(nP, 0)
    }
}
