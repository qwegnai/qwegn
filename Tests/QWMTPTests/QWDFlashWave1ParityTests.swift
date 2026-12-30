// QWDFlashWave1ParityTests.swift — Synthetic parity tests for unrotated DFlash
// capture (`FC_DRAFTER_ROTATED = false`) and dynamic `selectorRank` (`!= 256`).
import Foundation
import Metal
import XCTest
@testable import QWMTP
import QWCore
import QWHAL
import QWHead

final class QWDFlashWave1ParityTests: XCTestCase {
    private static func bf16Bits(_ x: Float) -> UInt16 {
        UInt16(truncatingIfNeeded: x.bitPattern >> 16)
    }

    private static func bf16ToF32(_ b: UInt16) -> Float {
        Float(bitPattern: UInt32(b) << 16)
    }

    private func sharedBuffer<T>(_ dev: any MTLDevice, _ values: [T]) throws -> any MTLBuffer {
        let bytes = max(16, values.count * MemoryLayout<T>.stride)
        let buf = try XCTUnwrap(dev.makeBuffer(length: bytes, options: .storageModeShared))
        let dst = buf.contents()
        withExtendedLifetime(buf) {
            values.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                if let base = raw.baseAddress, raw.count > 0 {
                    dst.copyMemory(from: base, byteCount: raw.count)
                }
            }
        }
        return buf
    }

    private func zeroBuffer(_ dev: any MTLDevice, byteCount: Int) throws -> any MTLBuffer {
        let buf = try XCTUnwrap(dev.makeBuffer(length: max(16, byteCount), options: .storageModeShared))
        memset(buf.contents(), 0, buf.length)
        return buf
    }

    func testCaptureTargetAndHCHiddenUnrotatedFC() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.supportsSimdgroupMMA == true,
            "Metal capture parity requires bare-metal Apple Silicon GPU"
        )
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .rotated)
        let dev = hal.device
        let psoTarget = try hal.pipeline("qwg_dflash_capture_target_hidden", fcDrafterRotated: false, fcHeadRotated: false)
        let psoHC = try hal.pipeline("qwg_dflash_capture_hc_hidden", fcDrafterRotated: false, fcHeadRotated: false)

        let H = 256, totalSlots = 3, slot = 1, srcRows = 3, dstRows = 4
        let srcOff = 1, dstOff = 1, rows = 2, hc = 4

        var srcF16 = [UInt16](repeating: 0, count: srcRows * H)
        for i in 0..<srcF16.count {
            srcF16[i] = Float16(Float(((i * 11 + 5) % 23) - 11) * 0.25).bitPattern
        }
        let srcBuf = try sharedBuffer(dev, srcF16)
        let dstTargetBuf = try zeroBuffer(dev, byteCount: dstRows * totalSlots * H * 2)

        var baseVals = [Float](repeating: 0, count: srcRows * hc * H)
        for i in 0..<baseVals.count {
            baseVals[i] = Float(((i * 13 + 3) % 19) - 9) * 0.125
        }
        var injSrc = [Float](repeating: 0, count: srcRows * H)
        for i in 0..<injSrc.count {
            injSrc[i] = Float(((i * 7 + 1) % 13) - 6) * 0.25
        }
        var injScales = [Float](repeating: 0, count: srcRows * hc)
        for i in 0..<injScales.count {
            injScales[i] = Float(((i * 3 + 2) % 5) + 1) * 0.25
        }
        let baseBuf = try sharedBuffer(dev, baseVals)
        let injSrcBuf = try sharedBuffer(dev, injSrc)
        let injScaleBuf = try sharedBuffer(dev, injScales)
        let dstHCMeanBuf = try zeroBuffer(dev, byteCount: dstRows * totalSlots * H * 2)
        let dstHCInjectBuf = try zeroBuffer(dev, byteCount: dstRows * totalSlots * H * 2)

        let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
        var sOffU = UInt32(srcOff), dOffU = UInt32(dstOff), slotU = UInt32(slot)
        var hU4 = UInt32(H / 8), tsU = UInt32(totalSlots), hcU = UInt32(hc)

        enc.setComputePipelineState(psoTarget)
        enc.setBuffer(srcBuf, offset: 0, index: 0)
        enc.setBuffer(dstTargetBuf, offset: 0, index: 1)
        enc.setBytes(&sOffU, length: 4, index: 2)
        enc.setBytes(&dOffU, length: 4, index: 3)
        enc.setBytes(&slotU, length: 4, index: 4)
        enc.setBytes(&hU4, length: 4, index: 5)
        enc.setBytes(&tsU, length: 4, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        for (flagsVal, outBuf) in [(UInt32(0), dstHCMeanBuf), (UInt32(1), dstHCInjectBuf)] {
            var flagsU = flagsVal
            enc.setComputePipelineState(psoHC)
            enc.setBuffer(baseBuf, offset: 0, index: 0)
            enc.setBuffer(flagsVal == 0 ? baseBuf : injSrcBuf, offset: 0, index: 1)
            enc.setBuffer(flagsVal == 0 ? baseBuf : injScaleBuf, offset: 0, index: 2)
            enc.setBuffer(outBuf, offset: 0, index: 3)
            enc.setBytes(&sOffU, length: 4, index: 4)
            enc.setBytes(&dOffU, length: 4, index: 5)
            enc.setBytes(&slotU, length: 4, index: 6)
            enc.setBytes(&hU4, length: 4, index: 7)
            enc.setBytes(&tsU, length: 4, index: 8)
            enc.setBytes(&hcU, length: 4, index: 9)
            enc.setBytes(&flagsU, length: 4, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        let tPtr = dstTargetBuf.contents().assumingMemoryBound(to: UInt16.self)
        let mPtr = dstHCMeanBuf.contents().assumingMemoryBound(to: UInt16.self)
        let iPtr = dstHCInjectBuf.contents().assumingMemoryBound(to: UInt16.self)
        for r in 0..<rows {
            let sRow = srcOff + r
            let dBase = (dstOff + r) * totalSlots * H + slot * H
            for h in 0..<H {
                XCTAssertEqual(tPtr[dBase + h], srcF16[sRow * H + h],
                               "unrotated target capture mismatch at r=\(r) h=\(h)")
                var sum0: Float = 0, sum1: Float = 0
                for c in 0..<hc {
                    let b = baseVals[(sRow * hc + c) * H + h]
                    sum0 += b
                    sum1 += b + injSrc[sRow * H + h] * injScales[sRow * hc + c]
                }
                XCTAssertEqual(mPtr[dBase + h], Float16(sum0 / Float(hc)).bitPattern,
                               "unrotated HC mean mismatch at r=\(r) h=\(h)")
                XCTAssertEqual(iPtr[dBase + h], Float16(sum1 / Float(hc)).bitPattern,
                               "unrotated HC inject mismatch at r=\(r) h=\(h)")
            }
        }
    }

    func testSelectorGreedyDynamicRank() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.supportsSimdgroupMMA == true,
            "Metal selector parity requires bare-metal Apple Silicon GPU"
        )
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .rotated)
        let dev = hal.device
        let psoSel = try hal.pipeline("qwg_dflash_selector_greedy")

        for rank in [128, 384] {
            let vocab = 6, topK = 3, D = 2, anchor = 1
            var unary = [Float](repeating: -10.0, count: D * 16)
            var cands = [Int32](repeating: -1, count: D * 16)
            unary[0] = 2.0; unary[1] = 1.5; unary[2] = 0.5
            cands[0] = 2; cands[1] = 3; cands[2] = 4
            unary[16 + 0] = 1.0; unary[16 + 1] = 1.2; unary[16 + 2] = 0.8
            cands[16 + 0] = 0; cands[16 + 1] = 4; cands[16 + 2] = 5

            var hProj = [Float](repeating: 0, count: D * rank)
            for p in 0..<D {
                for r in 0..<rank {
                    hProj[p * rank + r] = Float(((p * 37 + r * 13) % 19) - 9) * 0.05
                }
            }
            var pred = [UInt16](repeating: 0, count: vocab * rank)
            var succ = [UInt16](repeating: 0, count: vocab * rank)
            for v in 0..<vocab {
                for r in 0..<rank {
                    pred[v * rank + r] = Self.bf16Bits(Float(((v * 11 + r * 5) % 17) - 8) * 0.1)
                    succ[v * rank + r] = Self.bf16Bits(Float(((v * 7 + r * 3) % 15) - 7) * 0.1)
                }
            }

            // CPU greedy reference over exact rank.
            var expected = [Int]()
            var curPred = anchor
            for p in 0..<D {
                var bestScore: Float = -.greatestFiniteMagnitude
                var bestTok = 0
                for k in 0..<topK {
                    let cand = Int(cands[p * 16 + k])
                    var edge: Float = 0
                    for r in 0..<rank {
                        let pv = Self.bf16ToF32(pred[curPred * rank + r]) * hProj[p * rank + r]
                        let sv = Self.bf16ToF32(succ[cand * rank + r])
                        edge += pv * sv
                    }
                    let score = unary[p * 16 + k] + edge
                    if score > bestScore {
                        bestScore = score
                        bestTok = cand
                    }
                }
                expected.append(bestTok)
                curPred = bestTok
            }

            let hBuf = try sharedBuffer(dev, hProj)
            let uBuf = try sharedBuffer(dev, unary)
            let cBuf = try sharedBuffer(dev, cands)
            let pBuf = try sharedBuffer(dev, pred)
            let sBuf = try sharedBuffer(dev, succ)
            let outBuf = try zeroBuffer(dev, byteCount: D * 4)

            let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            var anchorI = Int32(anchor), dU = UInt32(D), tkU = UInt32(topK)
            var vU = UInt32(vocab), capF: Float = 0, modeU: UInt32 = 0, rankU = UInt32(rank)
            enc.setComputePipelineState(psoSel)
            enc.setBuffer(hBuf, offset: 0, index: 0)
            enc.setBuffer(uBuf, offset: 0, index: 1)
            enc.setBuffer(cBuf, offset: 0, index: 2)
            enc.setBuffer(pBuf, offset: 0, index: 3)
            enc.setBuffer(sBuf, offset: 0, index: 4)
            enc.setBuffer(outBuf, offset: 0, index: 5)
            enc.setBytes(&anchorI, length: 4, index: 6)
            enc.setBytes(&dU, length: 4, index: 7)
            enc.setBytes(&tkU, length: 4, index: 8)
            enc.setBytes(&vU, length: 4, index: 9)
            enc.setBytes(&capF, length: 4, index: 10)
            enc.setBytes(&modeU, length: 4, index: 11)
            enc.setBytes(&rankU, length: 4, index: 12)
            enc.setBytes(&vU, length: 4, index: 13)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)

            let dPtr = outBuf.contents().assumingMemoryBound(to: Int32.self)
            XCTAssertEqual((0..<D).map { Int(dPtr[$0]) }, expected, "selector rank=\(rank) mismatch")
        }
    }

    func testResolveProposalVocabsAndSlicedGumbelRoundParity() throws {
        // 1. Qwen3.8-Flash-Next + DFlash2 sliced head: codebook=248320, draftVocab=98304, targetVocab=248320.
        let fnVocabs = QWDFlashDrafter.resolveProposalVocabs(
            codebookVocab: 248_320, draftVocab: 98_304, targetVocab: 248_320
        )
        XCTAssertEqual(fnVocabs.codebookVocab, 248_320)
        XCTAssertEqual(fnVocabs.distributionVocab, 248_320)
        XCTAssertEqual(fnVocabs.scoreVocab, 98_304)

        // 2. Inkling-2 padded vs unpadded vocab: codebook=201024, draftVocab=nil, targetVocab=200058.
        let inkVocabs = QWDFlashDrafter.resolveProposalVocabs(
            codebookVocab: 201_024, draftVocab: nil, targetVocab: 200_058
        )
        XCTAssertEqual(inkVocabs.codebookVocab, 201_024)
        XCTAssertEqual(inkVocabs.distributionVocab, 200_058)
        XCTAssertEqual(inkVocabs.scoreVocab, 200_058)

        // 3. End-to-end Gumbel round with sliced draft candidates (98304) inside full target vocab (248320).
        let stream = QWMTPRandomStream(seed: 0x1234_5678, drawIndex: 0)
        let draftCount = 3
        let draftStream = QWMTPRandomStream(
            seed: stream.seed,
            drawIndex: try stream.reserveDraws(UInt64(draftCount + 1) * UInt64(fnVocabs.distributionVocab))
        )
        try draftStream.beginGumbelRound(
            drafts: draftCount, vocabulary: fnVocabs.distributionVocab, maxDrafts: 7
        )
        var proposals: [QWSpeculativeRoundResolver.DraftProposal] = []
        for pos in 0..<draftCount {
            let cands: [(id: Int, score: Double)] = [
                (100 + pos, 3.2),
                (50_000 + pos, 2.4),
                (98_303, 1.1)
            ]
            let dist = try QWDFlashDrafter.buildSparseDistribution(
                vocab: fnVocabs.distributionVocab, candidates: cands, temperature: 1.0
            )
            XCTAssertEqual(dist.vocabulary, 248_320)
            let prop = try draftStream.sampleGumbelProposal(dist)
            XCTAssertLessThan(prop.token, fnVocabs.scoreVocab)
            proposals.append(.distribution(token: prop.token, distribution: prop.distribution))
        }
        let targetDist = try QWSamplingDistribution.sparse(
            vocabulary: fnVocabs.distributionVocab,
            ids: [proposals[0].token, 200_000],
            weights: [0.8, 0.2]
        )
        let res = try QWSpeculativeRoundResolver.resolve(
            draftProposals: proposals, stream: stream, isGreedy: false, maxNew: 8, stopIDs: []
        ) { _, _, _ in targetDist }
        XCTAssertFalse(res.tokens.isEmpty)
    }

    func testSelectorGreedyPreservesAnchorAboveSlicedVocabWhileFilteringPaddedCandidates() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.supportsSimdgroupMMA == true,
            "Metal selector parity requires bare-metal Apple Silicon GPU"
        )
        let hal = try QWHal(geometry: .qwen38_27b, weightBasis: .rotated)
        let dev = hal.device
        let psoSel = try hal.pipeline("qwg_dflash_selector_greedy")

        for rank in [256, 128] {
            let codebookVocab = 8
            let candVocab = 4
            let anchor = 6 // >= candVocab (4), < codebookVocab (8)
            let topK = 3, D = 1
            var unary = [Float](repeating: -10.0, count: 16)
            var cands = [Int32](repeating: -1, count: 16)
            unary[0] = 1.0; cands[0] = 1
            unary[1] = 1.0; cands[1] = 2
            unary[2] = 50.0; cands[2] = 5 // >= candVocab (must be rejected despite huge unary)

            let hProj = [Float](repeating: 1.0, count: rank)
            var pred = [UInt16](repeating: 0, count: codebookVocab * rank)
            var succ = [UInt16](repeating: 0, count: codebookVocab * rank)
            for r in 0..<rank {
                // Wrongly clamped pred=0 favors token 1; true pred=6 favors token 2.
                pred[0 * rank + r] = Self.bf16Bits(1.0)
                pred[anchor * rank + r] = Self.bf16Bits(-1.0)
                succ[1 * rank + r] = Self.bf16Bits(0.5)
                succ[2 * rank + r] = Self.bf16Bits(-0.5)
                succ[5 * rank + r] = Self.bf16Bits(-1.0)
            }

            let hBuf = try sharedBuffer(dev, hProj)
            let uBuf = try sharedBuffer(dev, unary)
            let cBuf = try sharedBuffer(dev, cands)
            let pBuf = try sharedBuffer(dev, pred)
            let sBuf = try sharedBuffer(dev, succ)
            let outBuf = try zeroBuffer(dev, byteCount: 4)

            let cb = try XCTUnwrap(hal.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            var anchorI = Int32(anchor), dU = UInt32(D), tkU = UInt32(topK)
            var candVU = UInt32(candVocab), cbVU = UInt32(codebookVocab)
            var capF: Float = 0, modeU: UInt32 = 0, rankU = UInt32(rank)
            enc.setComputePipelineState(psoSel)
            enc.setBuffer(hBuf, offset: 0, index: 0)
            enc.setBuffer(uBuf, offset: 0, index: 1)
            enc.setBuffer(cBuf, offset: 0, index: 2)
            enc.setBuffer(pBuf, offset: 0, index: 3)
            enc.setBuffer(sBuf, offset: 0, index: 4)
            enc.setBuffer(outBuf, offset: 0, index: 5)
            enc.setBytes(&anchorI, length: 4, index: 6)
            enc.setBytes(&dU, length: 4, index: 7)
            enc.setBytes(&tkU, length: 4, index: 8)
            enc.setBytes(&candVU, length: 4, index: 9)
            enc.setBytes(&capF, length: 4, index: 10)
            enc.setBytes(&modeU, length: 4, index: 11)
            enc.setBytes(&rankU, length: 4, index: 12)
            enc.setBytes(&cbVU, length: 4, index: 13)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)

            let winner = outBuf.contents().assumingMemoryBound(to: Int32.self)[0]
            XCTAssertEqual(winner, 2, "rank=\(rank) failed to preserve anchor>=candVocab or filter cand>=candVocab")
        }
    }

    func testDFlashConfigValidatesConvKernelSizeAndContextInputNorm() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qwdflash_cfg_val_\(UUID().uuidString)")
        let assets = tmp.appendingPathComponent("assets")
        try FileManager.default.createDirectory(at: assets, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        FileManager.default.createFile(atPath: tmp.appendingPathComponent("model.qwp").path, contents: Data())

        let target = QWModelDescriptor.qwen38_27b
        let badConv: [String: Any] = [
            "hidden_size": target.hidden, "num_hidden_layers": 5, "vocab_size": target.vocab, "head_dim": 128,
            "dflash_config": ["block_size": 8, "target_layer_ids": [5, 19, 33, 47, 61], "conv_kernel_size": 3]
        ]
        try JSONSerialization.data(withJSONObject: badConv).write(to: assets.appendingPathComponent("config.json"))
        XCTAssertThrowsError(try QWDFlashConfig.validateDrafter(targetDescriptor: target, packPath: tmp.path, drafts: 4)) { err in
            XCTAssertTrue("\(err)".contains("convKernelSize"), "Unexpected error: \(err)")
        }

        let badNorm: [String: Any] = [
            "hidden_size": target.hidden, "num_hidden_layers": 5, "vocab_size": target.vocab, "head_dim": 128,
            "dflash_config": [
                "block_size": 8, "target_layer_ids": [5, 19, 33, 47, 61],
                "conv_kernel_size": 2, "context_input_norm": "rms_norm"
            ]
        ]
        try JSONSerialization.data(withJSONObject: badNorm).write(to: assets.appendingPathComponent("config.json"))
        XCTAssertThrowsError(try QWDFlashConfig.validateDrafter(targetDescriptor: target, packPath: tmp.path, drafts: 4)) { err in
            XCTAssertTrue("\(err)".contains("context_input_norm"), "Unexpected error: \(err)")
        }
    }

    func testMuseGlimmerAssistantDFlash2ConfigLoad() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qwdflash_mg_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let cfgObj: [String: Any] = [
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_hidden_layers": 5,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rms_norm_eps": 1e-5,
            "rope_parameters": ["rope_theta": 500000.0, "rope_type": "default"],
            "vocab_size": 202048,
            "sliding_window": 2048,
            "use_sliding_window": true,
            "dflash_config": [
                "block_size": 16,
                "mask_token_id": 201818,
                "target_layer_ids": [1, 13, 25, 37, 49],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16,
            ]
        ]
        try JSONSerialization.data(withJSONObject: cfgObj).write(to: tmp.appendingPathComponent("config.json"))
        let cfg = QWDFlashConfig.load(from: tmp)
        XCTAssertEqual(cfg.hiddenSize, 6656)
        XCTAssertEqual(cfg.intermediateSize, 19968)
        XCTAssertEqual(cfg.numLayers, 5)
        XCTAssertEqual(cfg.numAttentionHeads, 32)
        XCTAssertEqual(cfg.numKeyValueHeads, 8)
        XCTAssertEqual(cfg.headDim, 128)
        XCTAssertEqual(cfg.blockSize, 16)
        XCTAssertEqual(cfg.maskTokenId, 201818)
        XCTAssertEqual(cfg.targetLayerIds, [1, 13, 25, 37, 49])
        XCTAssertEqual(cfg.selectorTopK, 16)
        XCTAssertEqual(cfg.selectorRank, 256)
        XCTAssertEqual(QWDFlashConfig.inferBackendAndMaxDrafts(packPath: tmp.path).maxDrafts, 15)
    }

    func testDFlashConfigInheritsTargetLogitScaleAndSoftcap() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwg-dflash-scale-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let targetJSON = """
        {
          "architectures": ["MuseGlimmerForConditionalGeneration"],
          "model_type": "muse_glimmer",
          "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 1024,
            "bos_token_id": 200000,
            "eos_token_id": 200001,
            "pad_token_id": 200018,
            "attention_bias": false,
            "hidden_activation": "silu",
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "sliding_window": 2048,
            "max_position_embeddings": 1024,
            "tie_word_embeddings": false,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}
          }
        }
        """
        let target = try QWModelDescriptor.decode(configJSON: Data(targetJSON.utf8))
        let baseDraft: [String: Any] = [
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 1024,
            "dflash_config": ["block_size": 16, "target_layer_ids": [0, 2]],
        ]
        try JSONSerialization.data(withJSONObject: baseDraft).write(to: tmp.appendingPathComponent("config.json"))
        let defaults = QWDFlashConfig.load(from: tmp, target: target)
        XCTAssertEqual(defaults.logitOutputMultiplier, Float(1.0), accuracy: 1e-6)
        XCTAssertEqual(defaults.finalLogitSoftcapping, Float(0.0), accuracy: 1e-5)
        XCTAssertEqual(defaults.selectorSoftcapMode, .none)

        var overriddenDraft = baseDraft
        overriddenDraft["output_multiplier"] = 0.5
        overriddenDraft["final_logit_softcapping"] = 30.0
        try JSONSerialization.data(withJSONObject: overriddenDraft).write(to: tmp.appendingPathComponent("config.json"))
        let overridden = QWDFlashConfig.load(from: tmp, target: target)
        XCTAssertEqual(overridden.logitOutputMultiplier, Float(0.5), accuracy: 1e-6)
        XCTAssertEqual(overridden.finalLogitSoftcapping, Float(30.0), accuracy: 1e-5)
        XCTAssertEqual(overridden.selectorSoftcapMode, .beforeCorrection)

        var noneDraft = baseDraft
        noneDraft["final_logit_softcapping"] = 20.0
        noneDraft["dflash_config"] = [
            "block_size": 16,
            "target_layer_ids": [0, 2],
            "selector_softcap_mode": "none",
        ]
        try JSONSerialization.data(withJSONObject: noneDraft).write(to: tmp.appendingPathComponent("config.json"))
        let noneCfg = QWDFlashConfig.load(from: tmp, target: target)
        XCTAssertEqual(noneCfg.finalLogitSoftcapping, Float(20.0), accuracy: 1e-5)
        XCTAssertEqual(noneCfg.selectorSoftcapMode, .none)

        var afterDraft = baseDraft
        afterDraft["final_logit_softcapping"] = 20.0
        afterDraft["dflash_config"] = [
            "block_size": 16,
            "target_layer_ids": [0, 2],
            "selector_softcap_mode": "after_correction",
        ]
        try JSONSerialization.data(withJSONObject: afterDraft).write(to: tmp.appendingPathComponent("config.json"))
        let afterCfg = QWDFlashConfig.load(from: tmp, target: target)
        XCTAssertEqual(afterCfg.selectorSoftcapMode, .afterCorrection)
    }
}
