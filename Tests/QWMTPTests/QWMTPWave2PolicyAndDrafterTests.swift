// QWMTPWave2PolicyAndDrafterTests.swift — Tests for dimensionless draft policy,
// flat-JSON QWDFlashConfig fallbacks, DSpine GPU stochastic chain, and DSpark SG HCA attention.
import Foundation
import Metal
import XCTest
import QWAlloc
import QWCore
import QWHAL
import QWHead
@testable import QWMTP

final class QWMTPWave2PolicyAndDrafterTests: XCTestCase {
    private struct DSpineChainP {
        var draftCount: UInt32; var topK: UInt32; var vocab: UInt32; var temperature: Float
        var filterTopK: UInt32; var filterTopP: Float; var seedHi: UInt32; var seedLo: UInt32
        var philoxBaseLo: UInt32; var philoxBaseHi: UInt32; var pad0: UInt32; var pad1: UInt32
    }

    private struct DSparkAttnP {
        var B: UInt32; var qHeads: UInt32; var headDim: UInt32; var qUpStride: UInt32
        var pos0: UInt32; var ringSize: UInt32; var slidingWindow: UInt32
        var hasSink: UInt32; var swaMaskMode: UInt32
    }

    private struct DSparkAttnSGP {
        var B: UInt32; var qHeads: UInt32; var headDim: UInt32; var qUpStride: UInt32
        var pos0: UInt32; var ringSize: UInt32; var slidingWindow: UInt32
        var hasSink: UInt32; var swaMaskMode: UInt32; var nSplits: UInt32
    }

    func testDimensionlessDraftPolicyPreservesDepthOnSlowM1Base() {
        var policy = QWAdaptiveDraftPolicy(
            mode: .blockDiffusion(isSparseMoE: false),
            geometry: .qwen38_27b,
            drafterWeightBytes: 900_000_000.0
        )
        XCTAssertEqual(policy.selectDraftCount(maxDrafts: 7), 7)
        policy.observeRound(draftCount: 7, accepted: 5, roundMs: 180.0, isGreedy: false, hasExplicitSeed: false)
        policy.observeRound(draftCount: 7, accepted: 5, roundMs: 182.0, isGreedy: false, hasExplicitSeed: false)
        let next = policy.selectDraftCount(maxDrafts: 7)
        XCTAssertGreaterThanOrEqual(next, 5, "slow M1-Base 180 ms timing must not collapse dense 27B to d=3")
    }

    func testFlatNAXTile16RetainsFullDepthForDenseBlockDiffusionOnly() {
        var flatDense = QWAdaptiveDraftPolicy(mode: .blockDiffusion(isSparseMoE: false), flatNAXTile16: true)
        var adaptiveDense = QWAdaptiveDraftPolicy(mode: .blockDiffusion(isSparseMoE: false), flatNAXTile16: false)
        var moePolicy = QWAdaptiveDraftPolicy(mode: .blockDiffusion(isSparseMoE: true), flatNAXTile16: true)
        for _ in 0..<8 {
            XCTAssertEqual(flatDense.selectDraftCount(maxDrafts: 15), 15)
            flatDense.observeRound(draftCount: 15, accepted: 1, roundMs: 56.0)
            _ = adaptiveDense.selectDraftCount(maxDrafts: 15)
            adaptiveDense.observeRound(draftCount: 15, accepted: 1, roundMs: 105.0)
            _ = moePolicy.selectDraftCount(maxDrafts: 15)
            moePolicy.observeRound(draftCount: 15, accepted: 1, roundMs: 95.0)
        }
        XCTAssertEqual(flatDense.selectDraftCount(maxDrafts: 15), 15)
        XCTAssertLessThan(adaptiveDense.selectDraftCount(maxDrafts: 15), 15)
        XCTAssertLessThan(moePolicy.selectDraftCount(maxDrafts: 15), 15)
    }

    func testDFlashConfigFlatJsonFallbacksAndSafeWindowCap() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("qwdflash_cfg_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let cfgObj: [String: Any] = [
            "hidden_size": 1024, "num_hidden_layers": 2, "num_attention_heads": 8,
            "num_key_value_heads": 4, "head_dim": 128, "intermediate_size": 2048,
            "vocab_size": 32000, "max_position_embeddings": 131072,
            "use_sliding_window": false,
            "mask_token_id": 12345, "target_layer_ids": [2, 6, 10],
            "conv_kernel_size": 4, "conv_group_size": 8, "selector_rank": 128,
        ]
        try JSONSerialization.data(withJSONObject: cfgObj).write(to: tmpDir.appendingPathComponent("config.json"))
        let cfg = QWDFlashConfig.load(from: tmpDir)
        XCTAssertEqual(cfg.maskTokenId, 12345)
        XCTAssertEqual(cfg.targetLayerIds, [2, 6, 10])
        XCTAssertEqual(cfg.convKernelSize, 4)
        XCTAssertEqual(cfg.convGroupSize, 8)
        XCTAssertEqual(cfg.selectorRank, 128)
        XCTAssertEqual(cfg.slidingWindow, 8192)
    }

    func testDSpineStochasticChainExportsValidSortedProposals() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("no Metal device") }
        let hal = try QWHal(geometry: .qwen38_27b)
        let pso = try hal.pipeline("qwg_dspine_refine_chain_stochastic")
        let dCount = 4, topK = 8, vocab = 512
        let arena = try QWArena(hal: hal, weights: 256, activations: 2 << 20, kv: 256, gdnStates: 256)
        let act = arena.activationsRegion()
        let refineTable = try act.allocate(QWTensorShape([dCount * 16 * 16], .f32))
        let candidates = try act.allocate(QWTensorShape([dCount * 16], .i32))
        let draftOut = try act.allocate(QWTensorShape([dCount], .i32))
        let propBufs = try QWSparseProposalBuffers(allocator: act, maxRows: dCount)
        let rtPtr = refineTable.region.buffer.contents().advanced(by: refineTable.region.base + refineTable.offset).assumingMemoryBound(to: Float.self)
        let cPtr = candidates.region.buffer.contents().advanced(by: candidates.region.base + candidates.offset).assumingMemoryBound(to: Int32.self)
        withExtendedLifetime(refineTable.region.buffer) {
            for i in 0..<(dCount * 16 * 16) { rtPtr[i] = sin(Float(i) * 0.17) * 2.5 }
            for d in 0..<dCount {
                for k in 0..<16 { cPtr[d * 16 + k] = k < topK ? Int32((d * 37 + k * 13 + 5) % vocab) : 0x7fff_ffff }
            }
        }
        let seed: UInt64 = 0x55AA_33CC_1122_7788
        var params = DSpineChainP(
            draftCount: UInt32(dCount), topK: UInt32(topK), vocab: UInt32(vocab), temperature: 0.8,
            filterTopK: 6, filterTopP: 0.92,
            seedHi: UInt32(truncatingIfNeeded: seed >> 32), seedLo: UInt32(truncatingIfNeeded: seed),
            philoxBaseLo: 10, philoxBaseHi: 0, pad0: 0, pad1: 0
        )
        guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
        enc.setComputePipelineState(pso)
        refineTable.bind(enc, index: 0); candidates.bind(enc, index: 1); draftOut.bind(enc, index: 2)
        propBufs.proposalHeaders.bind(enc, index: 3); propBufs.proposalIds.bind(enc, index: 4); propBufs.proposalProbs.bind(enc, index: 5)
        enc.setBytes(&params, length: MemoryLayout<DSpineChainP>.stride, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let outPtr = draftOut.region.buffer.contents().advanced(by: draftOut.region.base + draftOut.offset).assumingMemoryBound(to: Int32.self)
        for d in 0..<dCount {
            let sp = try propBufs.readSparseProposal(row: d, vocabulary: vocab)
            let tok = withExtendedLifetime(draftOut.region.buffer) { Int(outPtr[d]) }
            XCTAssertEqual(sp.token, tok)
            XCTAssertTrue(sp.header.isSparse && !sp.header.overflow)
            XCTAssertGreaterThan(sp.ids.count, 0)
            XCTAssertEqual(sp.ids, sp.ids.sorted())
            XCTAssertEqual(sp.probs.reduce(0, +), 1.0, accuracy: 1e-4)
            XCTAssertTrue(sp.ids.contains(tok))
        }
    }

    func testDSparkBlockHCAAttnSGAndSplitCombineParityAgainstScalar() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("no Metal device") }
        let hal = try QWHal(geometry: .qwen38_27b)
        let psoRef = try hal.pipeline("qwg_dspark_block_hca_attn")
        let psoSG = try hal.pipeline("qwg_dspark_block_hca_attn_sg")
        let psoComb = try hal.pipeline("qwg_dspark_block_hca_combine")
        let B = 4, qHeads = 16, hd = 512, ring = 128, pos0 = 72
        let arena = try QWArena(hal: hal, weights: 256, activations: 8 << 20, kv: 256, gdnStates: 256)
        let act = arena.activationsRegion()
        let qUp = try act.allocate(QWTensorShape([B * qHeads * hd], .f16))
        let swaKV = try act.allocate(QWTensorShape([ring * hd], .f16))
        let blkKV = try act.allocate(QWTensorShape([B * hd], .f16))
        let sink = try act.allocate(QWTensorShape([qHeads], .f32))
        let outRef = try act.allocate(QWTensorShape([B * qHeads * hd], .f16))
        let outSG1 = try act.allocate(QWTensorShape([B * qHeads * hd], .f16))
        let outSG4 = try act.allocate(QWTensorShape([B * qHeads * hd], .f16))
        let splitO = try act.allocate(QWTensorShape([B * qHeads * 4 * hd], .f16))
        let splitML = try act.allocate(QWTensorShape([B * qHeads * 4 * 2], .f32))
        func fillF16(_ t: QWTensorValue, _ seed: Float) {
            let p = t.region.buffer.contents().advanced(by: t.region.base + t.offset).assumingMemoryBound(to: Float16.self)
            withExtendedLifetime(t.region.buffer) {
                for i in 0..<t.shape.elementCount { p[i] = Float16(sin(Float(i) * seed) * 0.4) }
            }
        }
        fillF16(qUp, 0.031); fillF16(swaKV, 0.019); fillF16(blkKV, 0.053)
        let sinkPtr = sink.region.buffer.contents().advanced(by: sink.region.base + sink.offset).assumingMemoryBound(to: Float.self)
        withExtendedLifetime(sink.region.buffer) {
            for h in 0..<qHeads { sinkPtr[h] = -0.5 + Float(h) * 0.1 }
        }
        guard let (cb, enc) = hal.begin() else { throw XCTSkip("no command buffer") }
        var refP = DSparkAttnP(B: UInt32(B), qHeads: UInt32(qHeads), headDim: UInt32(hd),
                               qUpStride: UInt32(qHeads * hd), pos0: UInt32(pos0), ringSize: UInt32(ring),
                               slidingWindow: UInt32(ring), hasSink: 1, swaMaskMode: 1)
        enc.setComputePipelineState(psoRef)
        enc.bindTensors(qUp, swaKV, blkKV, sink, outRef, startIndex: 0)
        enc.setBytes(&refP, length: MemoryLayout<DSparkAttnP>.stride, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (qHeads + 7) / 8, height: B, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        for (splits, dst) in [(1, outSG1), (4, outSG4)] {
            var sgP = DSparkAttnSGP(B: UInt32(B), qHeads: UInt32(qHeads), headDim: UInt32(hd),
                                    qUpStride: UInt32(qHeads * hd), pos0: UInt32(pos0), ringSize: UInt32(ring),
                                    slidingWindow: UInt32(ring), hasSink: 1, swaMaskMode: 1, nSplits: UInt32(splits))
            enc.setComputePipelineState(psoSG)
            enc.bindTensors(qUp, swaKV, blkKV, sink, dst, splitO, splitML, startIndex: 0)
            enc.setBytes(&sgP, length: MemoryLayout<DSparkAttnSGP>.stride, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: (qHeads + 15) / 16, height: B, depth: splits), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            if splits > 1 {
                enc.memoryBarrier(scope: .buffers)
                var qhU = UInt32(qHeads), spU = UInt32(splits)
                enc.setComputePipelineState(psoComb)
                enc.bindTensors(splitO, splitML, dst, startIndex: 0)
                enc.setBytes(&qhU, length: 4, index: 3); enc.setBytes(&spU, length: 4, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: qHeads, height: B, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
        }
        hal.end(cb, enc); cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        func readF16(_ t: QWTensorValue) -> [Float] {
            let p = t.region.buffer.contents().advanced(by: t.region.base + t.offset).assumingMemoryBound(to: Float16.self)
            return withExtendedLifetime(t.region.buffer) { (0..<t.shape.elementCount).map { Float(p[$0]) } }
        }
        let ref = readF16(outRef), sg1 = readF16(outSG1), sg4 = readF16(outSG4)
        var maxErr1: Float = 0, maxErr4: Float = 0
        for i in 0..<ref.count {
            maxErr1 = max(maxErr1, abs(ref[i] - sg1[i]))
            maxErr4 = max(maxErr4, abs(ref[i] - sg4[i]))
        }
        XCTAssertLessThan(maxErr1, 3e-3, "nSplits=1 SG max abs err=\(maxErr1)")
        XCTAssertLessThan(maxErr4, 3e-3, "nSplits=4 SG+combine max abs err=\(maxErr4)")
    }

    func testDFlashAQMatmulMinSimdRowsPolicy() {
        XCTAssertEqual(QWDFlashDrafter.aqMatmulMinSimdRows(isMetal4TensorCapable: true), 4)
        XCTAssertEqual(QWDFlashDrafter.aqMatmulMinSimdRows(isMetal4TensorCapable: false), 9)
    }
}
