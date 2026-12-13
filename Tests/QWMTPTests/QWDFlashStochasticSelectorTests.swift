// QWDFlashStochasticSelectorTests.swift — Tests for DFlash config causal/HC-tap decoding,
// geometry-seeded adaptive policy, and GPU stochastic selector + LC verify parity.
import Foundation
import Metal
import XCTest
@testable import QWMTP
import QWAlloc
import QWCore
import QWHAL
import QWHead

final class QWDFlashStochasticSelectorTests: XCTestCase {
    private static func bf16Bits(_ value: Float) -> UInt16 {
        UInt16((value.bitPattern &+ 0x8000) >> 16)
    }

    private func writeConfig(_ dict: [String: Any]) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwg-dflash-cfg-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        let data = try JSONSerialization.data(withJSONObject: dict)
        try data.write(to: dir.appendingPathComponent("config.json"))
        return dir
    }

    func testDFlashConfigCausalAndHCTapReductionPrecedence() throws {
        let sglangDir = try writeConfig([
            "hidden_size": 2560, "num_hidden_layers": 5,
            "is_causal": true,
            "specforge_artifact": ["format": "sglang"],
            "dflash_config": ["block_size": 8, "target_layer_ids": [5, 13, 21, 29, 37]],
        ])
        let sglangCfg = QWDFlashConfig.load(from: sglangDir)
        XCTAssertTrue(sglangCfg.draftBlockCausal)
        XCTAssertEqual(sglangCfg.hcTapReduction, .nextAttnHC)

        let defaultDir = try writeConfig([
            "hidden_size": 2560, "num_hidden_layers": 5,
            "dflash_config": ["block_size": 8, "target_layer_ids": [5, 13, 21, 29, 37]],
        ])
        let defaultCfg = QWDFlashConfig.load(from: defaultDir)
        XCTAssertFalse(defaultCfg.draftBlockCausal)
        XCTAssertEqual(defaultCfg.hcTapReduction, .streamMean)

        let overrideDir = try writeConfig([
            "hidden_size": 2560, "num_hidden_layers": 5,
            "is_causal": false,
            "specforge_artifact": ["format": "sglang"],
            "dflash_config": [
                "is_causal": true,
                "hc_tap_reduction": "stream_mean",
                "block_size": 8,
            ],
        ])
        let overrideCfg = QWDFlashConfig.load(from: overrideDir)
        XCTAssertTrue(overrideCfg.draftBlockCausal)
        XCTAssertEqual(overrideCfg.hcTapReduction, .streamMean)

        let explicitCausalDir = try writeConfig([
            "hidden_size": 2560, "num_hidden_layers": 5,
            "is_causal": true,
            "dflash_config": [
                "draft_block_causal": false,
                "is_causal": true,
                "hc_tap_reduction": "next_attn_hc",
                "block_size": 8,
            ],
        ])
        let explicitCfg = QWDFlashConfig.load(from: explicitCausalDir)
        XCTAssertFalse(explicitCfg.draftBlockCausal)
        XCTAssertEqual(explicitCfg.hcTapReduction, .nextAttnHC)
    }

    private func makeSparseMoEGeometry() throws -> QWModelGeometry {
        var text: [String: Any] = [
            "model_type": "qwen4_exp_text", "hidden_size": 2560, "vocab_size": 248_320,
            "num_hidden_layers": 40, "full_attention_interval": 4, "rms_norm_eps": 1e-6,
            "max_position_embeddings": 262_144, "num_attention_heads": 24, "num_key_value_heads": 2,
            "head_dim": 256, "partial_rotary_factor": 0.25, "rope_theta": 10_000_000.0,
            "output_gate_type": "sigmoid", "linear_key_head_dim": 128, "linear_num_key_heads": 16,
            "linear_num_value_heads": 48, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512, "eos_token_id": 248_044,
        ]
        text["layer_types"] = (0..<40).map { ($0 + 1) % 4 == 0 ? "full_attention" : "linear_attention" }
        let data = try JSONSerialization.data(withJSONObject: ["model_type": "qwen4_exp", "text_config": text])
        return QWModelGeometry(descriptor: try QWModelDescriptor.decode(configJSON: data))
    }

    func testAdaptiveDraftPolicyGeometrySeedingAndDepth7Reachability() throws {
        let geom = try makeSparseMoEGeometry()
        var policy = QWAdaptiveDraftPolicy(mode: .blockDiffusion(isSparseMoE: true), geometry: geom)
        // High-acceptance rounds on fastSparse (b3 < 28ms) must reach d=7 (previously capped at 5 when reach(5) < 0.65).
        var reached7 = false
        for round in 0..<24 {
            let d = policy.selectDraftCount(maxDrafts: 7)
            if d == 7 { reached7 = true }
            let acc = (round % 5 == 0) ? max(0, d - 1) : d
            policy.observeRound(draftCount: d, accepted: acc, roundMs: 18.0 + Double(d) * 1.1, isGreedy: false, hasExplicitSeed: false)
        }
        XCTAssertTrue(reached7)

        // Low-acceptance rounds should step down below 7.
        var lowPolicy = QWAdaptiveDraftPolicy(mode: .blockDiffusion(isSparseMoE: true), geometry: geom)
        var lastD = 7
        for _ in 0..<12 {
            let d = lowPolicy.selectDraftCount(maxDrafts: 7)
            lastD = d
            lowPolicy.observeRound(draftCount: d, accepted: 0, roundMs: nil, isGreedy: false, hasExplicitSeed: true)
        }
        XCTAssertLessThan(lastD, 7)
    }

    private func sharedBuffer<T>(_ dev: any MTLDevice, _ values: [T]) throws -> any MTLBuffer {
        let len = max(256, ((values.count * MemoryLayout<T>.stride + 255) / 256) * 256)
        let buf = try XCTUnwrap(dev.makeBuffer(length: len, options: .storageModeShared))
        let dst = buf.contents()
        withExtendedLifetime(buf) {
            values.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                guard let base = raw.baseAddress else { return }
                dst.copyMemory(from: base, byteCount: raw.count)
            }
        }
        return buf
    }

    private func dispatchStochasticSelector(
        hal: QWHal,
        hiddenProj: [Float], unary: [Float], candidates: [Int32],
        predBook: [UInt16], succBook: [UInt16],
        anchor: Int, draftCount: Int, topK: Int, vocab: Int, rank: Int,
        softcap: Float = 0, softcapMode: UInt32 = 0,
        temperature: Float = 1.0, filterTopK: Int = 8, filterTopP: Float = 0.9,
        seed: UInt64 = 0x1234_5678_9ABC_DEF0, philoxBase: UInt64 = 17
    ) throws -> (drafts: [Int], propBuf: any MTLBuffer, proposals: QWSparseProposalBuffers) {
        let dev = hal.device
        let pso = try hal.pipeline("qwg_dflash_selector_stochastic")
        let hBuf = try sharedBuffer(dev, hiddenProj)
        let uBuf = try sharedBuffer(dev, unary)
        let cBuf = try sharedBuffer(dev, candidates)
        let pBookBuf = try sharedBuffer(dev, predBook)
        let sBookBuf = try sharedBuffer(dev, succBook)
        let dOutBuf = try sharedBuffer(dev, [Int32](repeating: -1, count: draftCount))
        let propBytes = QWSparseProposalBuffers.allocationBytes(maxRows: draftCount)
        let propBacking = try XCTUnwrap(dev.makeBuffer(length: max(256, propBytes), options: .storageModeShared))
        let sub = QWSubAllocator(region: QWMRegion(buffer: propBacking, base: 0, length: propBacking.length))
        let propBufs = try QWSparseProposalBuffers(allocator: sub, maxRows: draftCount)

        var params = QWDFlashDrafter.DFlashStochasticSelectorP(
            anchorToken: Int32(anchor), draftCount: UInt32(draftCount),
            topK: UInt32(topK), vocab: UInt32(vocab),
            softcap: softcap, softcapMode: softcapMode,
            rank: UInt32(rank), codebookVocab: UInt32(vocab),
            temperature: temperature, filterTopK: UInt32(filterTopK), filterTopP: filterTopP,
            seedHi: UInt32(truncatingIfNeeded: seed >> 32),
            seedLo: UInt32(truncatingIfNeeded: seed),
            philoxBaseLo: UInt32(truncatingIfNeeded: philoxBase),
            philoxBaseHi: UInt32(truncatingIfNeeded: philoxBase >> 32),
            reserved: 0
        )
        let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
        enc.setComputePipelineState(pso)
        enc.setBuffer(hBuf, offset: 0, index: 0)
        enc.setBuffer(uBuf, offset: 0, index: 1)
        enc.setBuffer(cBuf, offset: 0, index: 2)
        enc.setBuffer(pBookBuf, offset: 0, index: 3)
        enc.setBuffer(sBookBuf, offset: 0, index: 4)
        enc.setBuffer(dOutBuf, offset: 0, index: 5)
        propBufs.proposalHeaders.bind(enc, index: 6)
        propBufs.proposalIds.bind(enc, index: 7)
        propBufs.proposalProbs.bind(enc, index: 8)
        enc.setBytes(&params, length: MemoryLayout<QWDFlashDrafter.DFlashStochasticSelectorP>.stride, index: 9)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        let dPtr = dOutBuf.contents().assumingMemoryBound(to: Int32.self)
        let drafts: [Int] = withExtendedLifetime(dOutBuf) { (0..<draftCount).map { Int(dPtr[$0]) } }
        return (drafts, propBacking, propBufs)
    }

    func testGPUStochasticSelectorSortedDeduplicatedAndLCVerifyParity() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Metal GPU")
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .rotated)
        let vocab = 64, draftCount = 3, topK = 8, rank = 256
        let hProj = [Float](repeating: 0.05, count: draftCount * rank)
        let book = [UInt16](repeating: Self.bf16Bits(0.05), count: vocab * rank)
        // Deliberately unsorted IDs with duplicate token ID 42 in row 0.
        let candidates: [Int32] = [
            42, 7, 42, 19, 3, 55, 11, 28,
            31, 4, 15, 2, 50, 18, 9, 60,
            12, 6, 25, 1, 44, 33, 8, 5,
        ]
        let unary: [Float] = [
            5.0, 4.2, 1.0, 3.5, 2.0, 1.5, 0.5, 0.1,
            4.8, 3.9, 3.1, 2.5, 1.0, 0.8, 0.4, 0.2,
            4.6, 4.0, 3.2, 2.2, 1.1, 0.7, 0.3, 0.1,
        ]
        let r1 = try dispatchStochasticSelector(
            hal: hal, hiddenProj: hProj, unary: unary, candidates: candidates,
            predBook: book, succBook: book, anchor: 5,
            draftCount: draftCount, topK: topK, vocab: vocab, rank: rank,
            softcap: 30.0, softcapMode: 1, temperature: 0.8, filterTopK: 6, filterTopP: 0.92,
            seed: 0xCAFE_BABE, philoxBase: 100
        )
        let r2 = try dispatchStochasticSelector(
            hal: hal, hiddenProj: hProj, unary: unary, candidates: candidates,
            predBook: book, succBook: book, anchor: 5,
            draftCount: draftCount, topK: topK, vocab: vocab, rank: rank,
            softcap: 30.0, softcapMode: 1, temperature: 0.8, filterTopK: 6, filterTopP: 0.92,
            seed: 0xCAFE_BABE, philoxBase: 100
        )
        XCTAssertEqual(r1.drafts, r2.drafts)
        for row in 0..<draftCount {
            let sp = try r1.proposals.readSparseProposal(row: row, vocabulary: vocab)
            XCTAssertTrue(sp.isSparse)
            XCTAssertTrue(sp.isFinite)
            XCTAssertEqual(sp.token, r1.drafts[row])
            XCTAssertTrue(sp.ids.contains(sp.token))
            XCTAssertGreaterThanOrEqual(sp.ids.count, 1)
            XCTAssertLessThanOrEqual(sp.ids.count, 6)
            for i in 1..<sp.ids.count { XCTAssertLessThan(sp.ids[i - 1], sp.ids[i]) }
            let sum = sp.probs.reduce(0.0, +)
            XCTAssertEqual(sum, 1.0, accuracy: 1e-4)
        }

        // Feed r1.proposals directly into QWTokenSelector.encodeStochasticVerifyLC.
        let selBytes = QWTokenSelector.allocationBytes(vocabLimit: vocab, vocabulary: vocab, maxRows: draftCount + 1)
        let selBacking = try XCTUnwrap(hal.device.makeBuffer(length: max(256, selBytes), options: .storageModeShared))
        let selSub = QWSubAllocator(region: QWMRegion(buffer: selBacking, base: 0, length: selBacking.length))
        let selector = try QWTokenSelector(vocabLimit: vocab, allocator: selSub, vocabulary: vocab, maxRows: draftCount + 1)

        var targetLogits = [Float](repeating: -20.0, count: (draftCount + 1) * vocab)
        for row in 0..<draftCount { targetLogits[row * vocab + r1.drafts[row]] = 20.0 }
        let bonusTok = 13
        targetLogits[draftCount * vocab + bonusTok] = 20.0
        let logitsBuf = try sharedBuffer(hal.device, targetLogits)
        let logitsTV = QWTensorValue(
            region: QWMRegion(buffer: logitsBuf, base: 0, length: logitsBuf.length),
            offset: 0, shape: QWTensorShape([(draftCount + 1) * vocab], .f32)
        )
        let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
        try selector.encodeStochasticVerifyLC(
            enc, hal: hal, logits: logitsTV, draftProposals: r1.proposals, draftCount: draftCount,
            params: QWStochasticSelectionParams(
                temperature: 0.8, topK: 6, topP: 0.92, repetitionPenalty: 1.0,
                seed: 0xCAFE_BABE, philoxOffsetBase: 200
            )
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        let verifyRes = try selector.readGPUVerifyResolution(draftCount: draftCount)
        XCTAssertTrue(verifyRes.resolved)
        XCTAssertEqual(verifyRes.acceptedCount, draftCount)
        XCTAssertEqual(verifyRes.tokens, r1.drafts + [bonusTok])
        _ = r1.propBuf
        _ = selBacking
    }

    func testGPUStochasticSelectorGeneralRankAndSoftcapMode2() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Metal GPU")
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .rotated)
        let vocab = 32, draftCount = 2, topK = 6, rank = 128
        let hProj = [Float](repeating: 0.1, count: draftCount * rank)
        let book = [UInt16](repeating: Self.bf16Bits(0.1), count: vocab * rank)
        let candidates: [Int32] = [20, 5, 14, 9, 2, 27, 18, 3, 25, 11, 1, 30]
        let unary: [Float] = [8.0, 7.5, 4.0, 2.0, 1.0, 0.5, 6.0, 5.5, 3.0, 2.0, 1.0, 0.2]
        let res = try dispatchStochasticSelector(
            hal: hal, hiddenProj: hProj, unary: unary, candidates: candidates,
            predBook: book, succBook: book, anchor: 3,
            draftCount: draftCount, topK: topK, vocab: vocab, rank: rank,
            softcap: 20.0, softcapMode: 2, temperature: 1.0, filterTopK: 4, filterTopP: 0.95,
            seed: 0xDEAD_BEEF, philoxBase: 42
        )
        for row in 0..<draftCount {
            let sp = try res.proposals.readSparseProposal(row: row, vocabulary: vocab)
            XCTAssertTrue(sp.isSparse && sp.isFinite)
            XCTAssertEqual(sp.token, res.drafts[row])
            XCTAssertLessThanOrEqual(sp.ids.count, 4)
            XCTAssertEqual(sp.probs.reduce(0.0, +), 1.0, accuracy: 1e-4)
        }
        _ = res.propBuf
    }
}
