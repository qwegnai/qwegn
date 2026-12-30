// QWMLAPass2SynergyTests.swift — GPU parity tests for NoPE MLA Polar-LM4 + NAX,
// Hy4.1 KeyCompressor 0x20 expandGroups e-means, and Stage-1 ZonoCone-8 NAX e-means.
import Foundation
import Metal
import XCTest
@testable import QWAttn
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWKV

final class QWMLAPass2SynergyTests: XCTestCase {
    private func skipUnlessNAX() throws {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true"
                || QWDeviceCaps.current?.isMetal4TensorCapable != true,
            "Pass 2 NAX synergy tests require Apple10+ Metal 4 tensor hardware"
        )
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

    private static func relL2(_ a: [Float], _ b: [Float]) -> Float {
        var ds: Double = 0, rs: Double = 0
        for i in 0..<a.count {
            let d = Double(a[i] - b[i])
            ds += d * d
            rs += Double(b[i]) * Double(b[i])
        }
        return Float(sqrt(ds / max(1e-30, rs)))
    }

    private static func makeNoPEGeometry(idxHeads: Int = 32, budget: Int = 128) throws -> QWModelGeometry {
        let desc = QWModelDescriptor(
            family: .glm5Next, modelType: "glm5_next", capabilities: [],
            hidden: 128, vocab: 1024, denseIntermediate: 256, numLayers: 2,
            layerTypes: ["linear_attention", "full_attention"], fullAttentionInterval: 2,
            rmsEps: 1e-6, maxPositionEmbeddings: 65536, qHeads: 16, kvHeads: 16,
            headDim: 128, attnOutputGate: false, partialRotaryFactor: 0.0, ropeTheta: 1e6,
            indexerHeads: idxHeads, indexerKvHeads: 1, indexerHeadDim: 128,
            indexerBudget: budget, indexerCompressRatio: 4,
            numExperts: nil, expertsPerTok: nil, moeIntermediate: nil,
            sharedExpertIntermediate: nil, expertGateType: nil, hcCount: nil, hcLowrank: nil,
            gdnQKHeads: 4, gdnVHeads: 8, gdnHeadDim: 32, gdnQKVChannels: 512, gdnZChannels: 256,
            gdnConvKernel: 4, pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil,
            ngramSize: nil, headsPerNgram: nil, ngramVocabSizeBase: nil,
            makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
            mtpLayers: 0, mtpUseDedicatedEmbeddings: false, eosTokenId: 2,
            residentExpertsPerLayer: nil, mlaUseNoPE: true, kvLoraRank: 512, qLoraRank: 64,
            hybridMLAConfig: nil
        )
        return QWModelGeometry(descriptor: desc)
    }

    func testNoPEMLAPolarSidecarsAndNAXScorerParityAndSnapshotRoundtrip() throws {
        try skipUnlessNAX()
        let geo = try Self.makeNoPEGeometry(idxHeads: 32, budget: 64)
        let hal = try QWHal(geometry: geo, weightBasis: .standard)
        let opPolar = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 4096, maxPrefillChunk: 128)
        let opOff = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 4096, maxPrefillChunk: 128, mzfMode: .off)
        XCTAssertEqual(opPolar.mzfMode, .polarNAX)
        XCTAssertGreaterThan(opPolar.layers[0].pooledPolarRmsByteOff, 0)
        XCTAssertEqual(opOff.layers[0].pooledPolarRmsByteOff, 0)
        XCTAssertLessThan(opPolar.indexerStateBytes(position: 259), opOff.indexerStateBytes(position: 259))

        let qL = 64, kvL = 512, qH = 16, headD = 128, idxH = 32, idxD = 128, H = 128
        let qbRows = qH * headD + idxH * idxD, kvbRows = qH * (headD + headD)
        let qB = QWWeightView(blocks: Self.makeF16(hal, [qbRows, qL], Self.detRand(qbRows * qL, seed: 101, scale: 0.14)), n: qbRows, k: qL, containerKind: .f16)!
        let kvB = QWWeightView(blocks: Self.makeF16(hal, [kvbRows, kvL], Self.detRand(kvbRows * kvL, seed: 102, scale: 0.08)), n: kvbRows, k: kvL, containerKind: .f16)!
        let mlaW = QWMLAAttnOperator.LayerWeights(
            qANormW: Self.makeF16(hal, [qL], Self.detRand(qL, seed: 103, scale: 0.2).map { 1.0 + $0 }),
            kvANormW: Self.makeF16(hal, [kvL], Self.detRand(kvL, seed: 104, scale: 0.2).map { 1.0 + $0 }),
            kNormW: Self.makeF16(hal, [idxD], Self.detRand(idxD, seed: 105, scale: 0.2).map { 1.0 + $0 }),
            kNormB: Self.makeF16(hal, [idxD], [Float](repeating: 0, count: idxD)),
            wGateWeights: Self.makeF16(hal, [idxD + idxH, H], Self.detRand((idxD + idxH) * H, seed: 106, scale: 0.3)),
            ape: Self.makeF16(hal, [4, idxD], Self.detRand(4 * idxD, seed: 107, scale: 0.2)),
            qBProj: qB, kvBProj: kvB
        )
        let pBytes = QWKVCache.pageBytes(mode: .f16, geometry: geo)
        let kvBytes = pBytes * 16 + QWKVCache.tableSlotBytes * 16 * QWKVCache.maxSeqs
        let arenaP = try QWArena(hal: hal, weights: 0, activations: 0, kv: kvBytes, gdnStates: 4096)
        let arenaO = try QWArena(hal: hal, weights: 0, activations: 0, kv: kvBytes, gdnStates: 4096)
        let cacheP = try QWKVCache(hal: hal, arena: arenaP, layers: [0], mode: .f16, geometry: geo)
        let cacheO = try QWKVCache(hal: hal, arena: arenaO, layers: [0], mode: .f16, geometry: geo)
        let seqP = try cacheP.allocate(promptTokens: 256), seqO = try cacheO.allocate(promptTokens: 256)
        let outCols = qH * headD

        func runStep(_ op: QWMLAAttnOperator, kv: (k: QWKVLayerView, v: QWKVLayerView), pos0: Int, rows: Int, seed: UInt64) throws -> [Float] {
            let ln = Self.makeF16(hal, [rows, H], Self.detRand(rows * H, seed: seed, scale: 0.4))
            let lat = Self.detRand(rows * op.latentStride, seed: seed + 50, scale: 0.35).map { Float16($0).bitPattern }
            lat.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let src = raw.baseAddress { op.mlaLatentScratch.region.pointer.advanced(by: op.mlaLatentScratch.offset).copyMemory(from: src, byteCount: raw.count) }
            }
            let outBuf = hal.device.makeBuffer(length: rows * outCols * 2, options: .storageModeShared)!
            let outT = QWTensorValue(region: QWMRegion(buffer: outBuf, base: 0, length: outBuf.length), offset: 0, shape: QWTensorShape([rows, outCols], .f16))
            let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            op.encodeLatentPrepAndPool(enc, ln1: ln, mlaW: mlaW, kv: kv, fullAttnLayer: 0, pos0: pos0, rows: rows)
            enc.memoryBarrier(scope: .buffers)
            try op.encodeMLAWeightViewH16(enc, x: op.qResidScratch.slice(byteOffset: 0, count: rows * qL, dtype: .f16),
                                          weight: mlaW.qBProj, y16: op.mlaQFullScratch.slice(byteOffset: 0, count: rows * op.qFullStride, dtype: .f16), rows: rows)
            enc.memoryBarrier(scope: .buffers)
            op.encodeScoreSelectAbsorbAttendAndProjUV(enc, mlaW: mlaW, kv: kv, attOut: outT, fullAttnLayer: 0, pos0: pos0, rows: rows)
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let p = outBuf.contents().assumingMemoryBound(to: UInt16.self)
            return (0..<(rows * outCols)).map { Float(Float16(bitPattern: p[$0])) }
        }
        let kvP = try cacheP.layerViews(seqP, layer: 0), kvO = try cacheO.layerViews(seqO, layer: 0)
        _ = try runStep(opPolar, kv: kvP, pos0: 0, rows: 128, seed: 200)
        _ = try runStep(opOff, kv: kvO, pos0: 0, rows: 128, seed: 200)
        let vP = try runStep(opPolar, kv: kvP, pos0: 128, rows: 64, seed: 300)
        let vO = try runStep(opOff, kv: kvO, pos0: 128, rows: 64, seed: 300)
        XCTAssertLessThan(Self.relL2(vP, vO), 3e-2, "NoPE MLA Polar-LM4 vs FP16 parity failed")

        let snap = opPolar.captureIndexerState(position: 192)
        XCTAssertEqual(snap.count, opPolar.indexerStateBytes(position: 192))
        XCTAssertTrue(opPolar.restoreIndexerState(snap, position: 192))
        let vPAfter = try runStep(opPolar, kv: kvP, pos0: 192, rows: 1, seed: 400)
        let vOAfter = try runStep(opOff, kv: kvO, pos0: 192, rows: 1, seed: 400)
        XCTAssertLessThan(Self.relL2(vPAfter, vOAfter), 3e-2, "NoPE MLA Polar-LM4 post-restore decode parity failed")
    }

    func testHy41ExpandGroupsEmeansCoarseAndOpenTailParity() throws {
        try skipUnlessNAX()
        let cfg: [String: Any] = [
            "model_type": "hy_v4_flash", "bos_token_id": 120000, "eos_token_id": 120025,
            "vocab_size": 512, "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 1,
            "layer_types": ["deepseek_sparse_attention"], "mlp_layer_types": ["dense"],
            "num_attention_heads": 16, "num_key_value_heads": 16, "head_dim": 64,
            "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
            "kv_lora_rank": 512, "q_lora_rank": 64, "rms_norm_eps": 1e-5,
            "max_position_embeddings": 131072, "gated_mla": true, "use_mla": true, "use_dsa": true,
            "use_compressed_indexer": true, "compressed_indexer_num_attention_heads": 16,
            "compressed_indexer_head_dim": 128, "compressed_indexer_group_topk": 16,
            "compressed_indexer_compress_ratio": 4, "index_n_heads": 16, "index_head_dim": 128, "index_topk": 64,
        ]
        let geo = QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: try JSONSerialization.data(withJSONObject: cfg)))
        let hal = try QWHal(geometry: geo, weightBasis: .standard)
        let op = try QWMLAAttnOperator(hal: hal, geometry: geo, numAttnLayers: 1, maxContext: 131_072, maxPrefillChunk: 32)
        XCTAssertEqual(op.mzfMode, .polarNAX)
        XCTAssertTrue(op.emeansCoarseEnabled)
        let ls = op.layers[0]
        let csr = try XCTUnwrap(ls.coarseCSR)
        let cp = try XCTUnwrap(op.coarsePipeline)

        let pos0 = 49_154, totalGroups = pos0 >> 2, numMacros = totalGroups / 1024
        let pBase = op.region.pointer.advanced(by: ls.pooledKeys.offset)
        let cPtr = pBase.assumingMemoryBound(to: UInt8.self)
        let rPtr = pBase.advanced(by: ls.pooledPolarRmsByteOff).assumingMemoryBound(to: Float16.self)
        for g in 0..<totalGroups {
            let topic = g & 3
            rPtr[g] = Float16(0.6 + 0.1 * Float(topic))
            for j in 0..<64 { cPtr[g * 64 + j] = UInt8(((topic * 3 + j) & 15) << 4 | ((topic * 5 + j + 1) & 15)) }
        }
        let qFull = Self.makeF16(hal, [1, op.qFullStride], Self.detRand(op.qFullStride, seed: 701, scale: 0.35))
        let idxW = hal.device.makeBuffer(length: 16 * 4, options: .storageModeShared)!
        let wp = idxW.contents().bindMemory(to: Float.self, capacity: 16)
        for h in 0..<16 { wp[h] = 0.25 + 0.05 * Float(h % 5) }
        let idxWT = QWTensorValue(region: QWMRegion(buffer: idxW, base: 0, length: idxW.length), offset: 0, shape: QWTensorShape([1, 16], .f32))
        let listBuf = hal.device.makeBuffer(length: op.listStride * 4, options: .storageModeShared)!
        let cntBuf = hal.device.makeBuffer(length: 64, options: .storageModeShared)!
        let listT = QWTensorValue(region: QWMRegion(buffer: listBuf, base: 0, length: listBuf.length), offset: 0, shape: QWTensorShape([op.listStride], .i32))
        let cntT = QWTensorValue(region: QWMRegion(buffer: cntBuf, base: 0, length: cntBuf.length), offset: 0, shape: QWTensorShape([1], .i32))

        let budgetPools = (op.topKPools >> op.poolShift) - 1
        let bg = QWCoarsePoolIndex.batchGeometry(
            pos0: pos0, units: 1, budgetBlocks: budgetPools, windowBlocks: 0,
            hasSink: false, writeCount: true, probeClusters: 64, poolShift: 2, expandGroups: true)
        XCTAssertTrue(bg.shouldPrune)
        XCTAssertEqual(bg.numMacros, numMacros)
        var ePrm = QWCoarsePoolIndex.SelectParams(
            T: 1, pos0: pos0, indexDim: 128, budgetBlocks: budgetPools, windowBlocks: 0,
            hasSink: false, writeCount: true, listStride: op.listStride, rowStep: 1, maxRow: 1,
            clusterStride: cp.scratch.clusterStride, probeClusters: 64, candCap: cp.scratch.candCap,
            qChannels: op.qChannels, idxHeads: 16, poolShift: 2, polarRmsByteOff: ls.pooledPolarRmsByteOff, flags: 0x20)
        let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
        cp.ensureClustersUpToDate(enc, pooledKeys: ls.pooledKeys, csr: csr, layerIndex: 0,
                                  targetMacros: numMacros, indexDim: 128, polarRmsByteOff: ls.pooledPolarRmsByteOff, postBarrier: true)
        cp.encodeSelection(enc, query: qFull, idxWeights: idxWT, pooledKeys: ls.pooledKeys,
                           csr: csr, blockList: listT, blockCount: cntT, params: &ePrm,
                           batchUnits: 1, numClusters: bg.numClusters, middleEnd: bg.middleEnd, shouldPrune: true)
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let outCount = Int(cntBuf.contents().bindMemory(to: Int32.self, capacity: 1)[0])
        XCTAssertEqual(outCount, budgetPools * 4 + ((pos0 + 1) - ((pos0 >> 2) << 2)))
        let lp = listBuf.contents().bindMemory(to: Int32.self, capacity: op.listStride)
        let ownStart = Int32((pos0 >> 2) << 2)
        XCTAssertEqual(lp[budgetPools * 4], ownStart)
        XCTAssertEqual(lp[budgetPools * 4 + 1], ownStart + 1)
        XCTAssertEqual(lp[budgetPools * 4 + 2], ownStart + 2)
        XCTAssertEqual(lp[budgetPools * 4 + 3], -1)
    }

    private func runZonoCoarseAndCandsCheck(
        hal: QWHal, cents: QWTensorValue, spansT: QWTensorValue, rows: Int
    ) throws {
        let psoPrep = try hal.pipeline("qwg_mla_mzf_zonocone_prep")
        let psoCoarseRef = try hal.pipeline("qwg_emeans_mla_score_coarse")
        let psoCoarseNAX = try hal.pipeline("qwg_emeans_mla_score_coarse_nax")
        let psoCandsRef = try hal.pipeline("qwg_emeans_mla_score_cands")
        let psoCandsNAX = try hal.pipeline("qwg_emeans_mla_score_cands_nax")
        let idxH = 64, qCh = 64, stride = qCh + idxH * 128, nC = 128, nCand = 128
        let plen = MemoryLayout<QWCoarsePoolIndex.SelectParams>.stride
        let qFull = Self.makeF16(hal, [rows, stride], Self.detRand(rows * stride, seed: UInt64(810 + rows), scale: 0.3))
        let wBuf = hal.device.makeBuffer(length: rows * idxH * 4, options: .storageModeShared)!
        let wp = wBuf.contents().bindMemory(to: Float.self, capacity: rows * idxH)
        for i in 0..<(rows * idxH) { wp[i] = 0.2 + 0.1 * Float(i % 7) }
        let wT = QWTensorValue(region: QWMRegion(buffer: wBuf, base: 0, length: wBuf.length), offset: 0, shape: QWTensorShape([rows, idxH], .f32))
        let zQBuf = hal.device.makeBuffer(length: rows * 8 * 128 * 2, options: .storageModeShared)!
        let zWBuf = hal.device.makeBuffer(length: rows * 8 * 4, options: .storageModeShared)!
        let zQT = QWTensorValue(region: QWMRegion(buffer: zQBuf, base: 0, length: zQBuf.length), offset: 0, shape: QWTensorShape([rows, 8 * 128], .f16))
        let zWT = QWTensorValue(region: QWMRegion(buffer: zWBuf, base: 0, length: zWBuf.length), offset: 0, shape: QWTensorShape([rows, 8], .f32))
        let sRef = hal.device.makeBuffer(length: rows * nC * 4, options: .storageModeShared)!
        let sExact = hal.device.makeBuffer(length: rows * nC * 4, options: .storageModeShared)!
        let sZono = hal.device.makeBuffer(length: rows * nC * 4, options: .storageModeShared)!
        let hBuf = hal.device.makeBuffer(length: rows * 512 * 4, options: .storageModeShared)!
        memset(sRef.contents(), 0, rows * nC * 4); memset(sExact.contents(), 0, rows * nC * 4); memset(sZono.contents(), 0, rows * nC * 4)
        let sRefT = QWTensorValue(region: QWMRegion(buffer: sRef, base: 0, length: sRef.length), offset: 0, shape: QWTensorShape([rows, nC], .i32))
        let sExT = QWTensorValue(region: QWMRegion(buffer: sExact, base: 0, length: sExact.length), offset: 0, shape: QWTensorShape([rows, nC], .i32))
        let sZoT = QWTensorValue(region: QWMRegion(buffer: sZono, base: 0, length: sZono.length), offset: 0, shape: QWTensorShape([rows, nC], .i32))
        let hT = QWTensorValue(region: QWMRegion(buffer: hBuf, base: 0, length: hBuf.length), offset: 0, shape: QWTensorShape([rows, 512], .i32))
        var zp = QWMLAAttnOperator.MZFZonoPrepParams(T: UInt32(rows), idxHeads: UInt32(idxH), idxDim: 128, qChannels: UInt32(qCh), qFullStride: UInt32(stride))
        var pEx = QWCoarsePoolIndex.SelectParams(
            T: rows, pos0: 16_384, indexDim: 128, budgetBlocks: 64, windowBlocks: 0,
            hasSink: false, writeCount: true, listStride: 128, rowStep: 1, maxRow: rows,
            clusterStride: nC, probeClusters: 32, candCap: nCand, qChannels: qCh, idxHeads: idxH, poolShift: 0)
        var pZo = pEx; pZo.flags |= 0x40
        let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
        enc.setComputePipelineState(psoPrep)
        qFull.bind(enc, index: 0); wT.bind(enc, index: 1); zQT.bind(enc, index: 2); zWT.bind(enc, index: 3)
        enc.setBytes(&zp, length: MemoryLayout<QWMLAAttnOperator.MZFZonoPrepParams>.stride, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.setComputePipelineState(psoCoarseRef)
        qFull.bind(enc, index: 0); wT.bind(enc, index: 1); cents.bind(enc, index: 2); spansT.bind(enc, index: 3); sRefT.bind(enc, index: 4); hT.bind(enc, index: 5)
        enc.setBytes(&pEx, length: plen, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (nC + 63) / 64, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.setComputePipelineState(psoCoarseNAX)
        qFull.bind(enc, index: 0); wT.bind(enc, index: 1); cents.bind(enc, index: 2); spansT.bind(enc, index: 3); sExT.bind(enc, index: 4); hT.bind(enc, index: 5)
        enc.setBytes(&pEx, length: plen, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (nC + 63) / 64, height: (rows + 7) / 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.setComputePipelineState(psoCoarseNAX)
        zQT.bind(enc, index: 0); zWT.bind(enc, index: 1); cents.bind(enc, index: 2); spansT.bind(enc, index: 3); sZoT.bind(enc, index: 4); hT.bind(enc, index: 5)
        enc.setBytes(&pZo, length: plen, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (nC + 63) / 64, height: (rows + 7) / 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        let cStateBuf = hal.device.makeBuffer(length: rows * 8, options: .storageModeShared)!
        let csP = cStateBuf.contents().bindMemory(to: UInt32.self, capacity: rows * 2)
        for r in 0..<rows { csP[r * 2] = UInt32(nCand); csP[r * 2 + 1] = 0 }
        let cPoolsBuf = hal.device.makeBuffer(length: rows * nCand * 4, options: .storageModeShared)!
        let cpP = cPoolsBuf.contents().bindMemory(to: UInt32.self, capacity: rows * nCand)
        for i in 0..<(rows * nCand) { cpP[i] = UInt32(i % nC) }
        let uRef = hal.device.makeBuffer(length: rows * nCand * 4, options: .storageModeShared)!
        let uNAX = hal.device.makeBuffer(length: rows * nCand * 4, options: .storageModeShared)!
        enc.setComputePipelineState(psoCandsRef)
        qFull.bind(enc, index: 0); wT.bind(enc, index: 1); cents.bind(enc, index: 2)
        enc.setBuffer(cStateBuf, offset: 0, index: 3); enc.setBuffer(cPoolsBuf, offset: 0, index: 4); enc.setBuffer(uRef, offset: 0, index: 5)
        enc.setBytes(&pEx, length: plen, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (nCand + 63) / 64, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.setComputePipelineState(psoCandsNAX)
        qFull.bind(enc, index: 0); wT.bind(enc, index: 1); cents.bind(enc, index: 2)
        enc.setBuffer(cStateBuf, offset: 0, index: 3); enc.setBuffer(cPoolsBuf, offset: 0, index: 4); enc.setBuffer(uNAX, offset: 0, index: 5)
        enc.setBytes(&pEx, length: plen, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (nCand + 63) / 64, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let pR = sRef.contents().bindMemory(to: UInt32.self, capacity: rows * nC)
        let pE = sExact.contents().bindMemory(to: UInt32.self, capacity: rows * nC)
        let pZ = sZono.contents().bindMemory(to: UInt32.self, capacity: rows * nC)
        let fR = (0..<(rows * nC)).map { pR[$0] == 0 ? Float(0) : Float(bitPattern: pR[$0] ^ 0x8000_0000) }
        let fE = (0..<(rows * nC)).map { pE[$0] == 0 ? Float(0) : Float(bitPattern: pE[$0] ^ 0x8000_0000) }
        let fZ = (0..<(rows * nC)).map { pZ[$0] == 0 ? Float(0) : Float(bitPattern: pZ[$0] ^ 0x8000_0000) }
        XCTAssertLessThan(Self.relL2(fE, fR), 5e-3, "MLA e-means exact coarse NAX mismatch rows=\(rows)")
        XCTAssertLessThan(Self.relL2(fZ, fR), 0.25, "MLA e-means ZonoCone-8 Stage-1 diverged rows=\(rows)")
        let urP = uRef.contents().bindMemory(to: UInt32.self, capacity: rows * nCand)
        let unP = uNAX.contents().bindMemory(to: UInt32.self, capacity: rows * nCand)
        let fuR = (0..<(rows * nCand)).map { Float(bitPattern: urP[$0] ^ 0x8000_0000) }
        let fuN = (0..<(rows * nCand)).map { Float(bitPattern: unP[$0] ^ 0x8000_0000) }
        XCTAssertLessThan(Self.relL2(fuN, fuR), 5e-3, "MLA e-means cands NAX mismatch rows=\(rows)")
    }

    func testZonoCone8Stage1EmeansCoarseAndCandsNAXParity() throws {
        try skipUnlessNAX()
        let cfg = """
        {
          "architectures": ["Ernie5_5_MoeForCausalLM"], "model_type": "ernie5_5_moe",
          "vocab_size": 1024, "hidden_size": 128, "intermediate_size": 128,
          "num_hidden_layers": 2, "max_position_embeddings": 131072, "rms_norm_eps": 1e-6,
          "num_attention_heads": 16, "num_key_value_heads": 1, "head_dim": 512,
          "compress_ratios": [4, -2], "default_compress_ratio": 4,
          "q_lora_rank": 128, "kv_lora_rank": 512,
          "compress_qk_nope_head_dim": 448, "compress_qk_rope_head_dim": 64, "compress_v_head_dim": 512,
          "o_groups": 2, "o_lora_rank": 128, "sliding_window": 0,
          "compress_rope_theta": 160000.0, "hca_rope_type": "yarn",
          "rope_theta": 80000.0, "rotary_percent": 1.0, "rope_interleave": true,
          "hybrid_mla_attention": "mqa_dsa", "hybrid_mla_num_attention_heads": 16,
          "hybrid_mla_num_key_value_heads": 16, "hybrid_mla_q_lora_rank": 64,
          "hybrid_mla_kv_lora_rank": 512, "hybrid_mla_qk_nope_head_dim": 192,
          "hybrid_mla_qk_rope_head_dim": 64, "hybrid_mla_v_head_dim": 256,
          "mqa_split_kv_b_proj": true, "index_n_heads": 64, "index_head_dim": 128,
          "index_topk": 64, "use_fast_hadamard": true, "use_vha_attention": false,
          "add_full_attention_sink_bias": false, "use_gated_attn": true, "use_attn_merger": false,
          "gated_attn_use_q_lora": false, "eos_token_id": 2
        }
        """.data(using: .utf8)!
        let geo = QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: cfg))
        let hal = try QWHal(geometry: geo, weightBasis: .standard)
        let nC = 128
        let cents = Self.makeF16(hal, [nC, 128], Self.detRand(nC * 128, seed: 801, scale: 0.45))
        let spansBuf = hal.device.makeBuffer(length: nC * 4, options: .storageModeShared)!
        let sp = spansBuf.contents().bindMemory(to: UInt16.self, capacity: nC * 2)
        for c in 0..<nC { sp[c * 2] = UInt16(c); sp[c * 2 + 1] = UInt16((c % 11 == 0) ? 0 : 8) }
        let spansT = QWTensorValue(region: QWMRegion(buffer: spansBuf, base: 0, length: spansBuf.length), offset: 0, shape: QWTensorShape([nC * 2], .f16))
        for rows in [1, 8] {
            try runZonoCoarseAndCandsCheck(hal: hal, cents: cents, spansT: spansT, rows: rows)
        }
    }

    func testNoPEMLABatchSessionStateStashAndReclaimRoundtrip() throws {
        try skipUnlessNAX()
        let geo = try Self.makeNoPEGeometry(idxHeads: 32, budget: 64)
        let hal = try QWHal(geometry: geo, weightBasis: .standard)
        for mzf in [QWMZFMode.off, QWMZFMode.polarNAX] {
            let op = try QWMLAAttnOperator(
                hal: hal, geometry: geo, numAttnLayers: 2, maxContext: 512, maxPrefillChunk: 16, mzfMode: mzf)
            let base = op.region.pointer
            for (li, ls) in op.layers.enumerated() {
                for (ti, t) in [ls.pooledKeys, ls.kPending, ls.gatePending].enumerated() {
                    let p = base.advanced(by: t.offset).assumingMemoryBound(to: UInt8.self)
                    for i in 0..<t.bytes { p[i] = UInt8(truncatingIfNeeded: i &* 19 &+ li &* 37 &+ ti * 13) }
                }
                if ls.pooledPolarRmsByteOff > 0 {
                    let rp = base.advanced(by: ls.pooledKeys.offset + ls.pooledPolarRmsByteOff).assumingMemoryBound(to: UInt8.self)
                    for i in 0..<(op.maxBlocks * 2) { rp[i] = UInt8(truncatingIfNeeded: i &* 29 &+ li * 11) }
                }
            }
            let stash0 = op.captureLiveSessionStash(trunkPosition: 37, mtpLayerIndex: 1, mtpPosition: 23)
            let sess = try op.makeSessionState(maxContext: 512)
            XCTAssertTrue(op.restoreLiveSessionStash(stash0, into: sess, trunkPosition: 37, mtpLayerIndex: 1, mtpPosition: 23))
            let reclaimed = op.captureLiveSessionStash(from: sess, trunkPosition: 37, mtpLayerIndex: 1, mtpPosition: 23)
            XCTAssertEqual(reclaimed, stash0, "NoPE MLA Solo->Batch->Solo stash roundtrip mismatch for \(mzf)")
            XCTAssertTrue(op.restoreLiveSessionStash(reclaimed, trunkPosition: 37, mtpLayerIndex: 1, mtpPosition: 23))
        }
    }
}
