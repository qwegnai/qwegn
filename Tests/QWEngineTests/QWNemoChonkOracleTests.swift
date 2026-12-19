// QWNemoChonkOracleTests.swift — PyTorch-to-Metal end-to-end parity tests for NemoChonk WideResidual + MTP + Pixtral.
import Foundation
import Metal
import XCTest
import QWCore
import QWHAL
import QWHead
import QWKV
import QWMTP
@testable import QWEngine
@testable import QWVision

final class QWNemoChonkOracleTests: XCTestCase {
    private struct PrefillCase: Decodable {
        let tokens: [Int]
        let last_logits: [Float]
        let greedy_token: Int
    }

    private struct DecodeStep: Decodable {
        let step: Int
        let token_in: Int
        let greedy_token: Int
        let logits: [Float]
    }

    private struct OracleData: Decodable {
        let pack_dir: String
        let prefill_cases: [String: PrefillCase]
        let decode_prompt: [Int]
        let decode_steps: [DecodeStep]
        let mtp_step0_token: Int
        let mtp_step0_greedy: Int
        let mtp_step0_logits: [Float]
        let pixtral_patches: [Float]
        let pixtral_out: [Float]
    }

    private func loadOracle() throws -> OracleData {
        let isCI = ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true"
        try XCTSkipIf(isCI, "Hardware Metal oracle skipped on CI virtualized runners")
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let oracleURL = repoRoot.appendingPathComponent("out/nemochonk_oracle/oracle.json")
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: oracleURL.path),
            "Missing \(oracleURL.path); run gen_nemochonk_oracle.py first"
        )
        let data = try Data(contentsOf: oracleURL)
        return try JSONDecoder().decode(OracleData.self, from: data)
    }

    private func makeRuntime(
        packDir: String,
        rawKVMode: String = "f16",
        kvMode: QWKVMode = .f16,
        mtpDrafts: Int = 3,
        warmBytes: Int = 0
    ) throws -> QWWideResidualRuntime {
        try QWWideResidualRuntime(
            packPath: packDir,
            maxTokens: 256,
            kvMode: kvMode,
            rawKVMode: rawKVMode,
            osReserveGiB: 1.0,
            prewarmDoors: [],
            prefixCacheWarmByteLimit: warmBytes,
            maxConcurrentSessions: 1,
            mtpDrafts: mtpDrafts
        )
    }

    private func readF32(_ buf: any MTLBuffer, count: Int) -> [Float] {
        let ptr = buf.contents().assumingMemoryBound(to: Float.self)
        return withExtendedLifetime(buf) {
            Array(UnsafeBufferPointer(start: ptr, count: count))
        }
    }

    private func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count)
        var worst: Float = 0
        for i in 0..<a.count { worst = max(worst, abs(a[i] - b[i])) }
        return worst
    }

    private func cosSim(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count)
        var dot: Float = 0
        var na: Float = 0
        var nb: Float = 0
        for i in 0..<a.count {
            dot += a[i] * b[i]
            na += a[i] * a[i]
            nb += b[i] * b[i]
        }
        return dot / (sqrt(na) * sqrt(nb))
    }

    private func argmax(_ v: [Float]) -> Int {
        var bestIdx = 0
        var bestVal = -Float.infinity
        for (i, x) in v.enumerated() where x > bestVal {
            bestVal = x
            bestIdx = i
        }
        return bestIdx
    }

    func testPrefillDecodeMTPAndPixtralOracleParity() throws {
        let oracle = try loadOracle()
        let rt = try makeRuntime(packDir: oracle.pack_dir)
        let v = rt.descriptor.vocab
        XCTAssertEqual(rt.loadTiming.postFreezeMissCount, 0)
        XCTAssertEqual(rt.steadyStateAllocations, 0)

        for key in ["1", "17", "70"] {
            let pCase = try XCTUnwrap(oracle.prefill_cases[key])
            rt.session.primarySlot.resetRecurrentStates()
            try rt.forwardPass.forward(
                tokens: pCase.tokens, posOffset: 0, runHeadRows: 1,
                greedyHead: false, updateState: true
            )
            let got = readF32(rt.session.headLogitsF32Buf, count: v)
            let diff = maxAbsDiff(got, pCase.last_logits)
            // Law 11 ruling: 4-block WideResidual BF16+HQ8+MXFP4 oracle allows 1.5e-2 maxAbsDiff with cosSim >= 0.9995 and exact argmax.
            XCTAssertLessThan(diff, 1.5e-2, "prefill T=\(key) maxAbsDiff=\(diff)")
            XCTAssertGreaterThanOrEqual(cosSim(got, pCase.last_logits), 0.9995, "prefill T=\(key) cosSim")
            XCTAssertEqual(argmax(got), pCase.greedy_token, "prefill T=\(key) argmax mismatch")
        }

        // Decode + MTP step 0 across sparse boundary (prompt=20 > indexTopK=16).
        rt.session.primarySlot.resetRecurrentStates()
        let mtp = try XCTUnwrap(rt.mtpRunner)
        try rt.forwardPass.forward(
            tokens: oracle.decode_prompt, posOffset: 0, runHeadRows: 1,
            greedyHead: false, updateState: true,
            captureLastHiddenBF16: mtp.verifyHiddenBuf, captureLastHiddenRows: 1
        )
        let pLogits = readF32(rt.session.headLogitsF32Buf, count: v)
        let firstTok = argmax(pLogits)
        XCTAssertEqual(firstTok, oracle.mtp_step0_token)

        // Seed MTP using last row hidden state + single-step forwardMTPStep check.
        try mtp.forwardMTPStep(
            nextTokens: [oracle.mtp_step0_token],
            hiddenSrcBuf: mtp.verifyHiddenBuf,
            hiddenSrcOffsetRows: 0,
            mtpPosOffset: 0,
            runHeadLastRow: true,
            greedyHead: false
        )
        let mtpLogits = readF32(rt.session.headLogitsF32Buf, count: v)
        let mtpDiff = maxAbsDiff(mtpLogits, oracle.mtp_step0_logits)
        XCTAssertLessThan(mtpDiff, 1.5e-2, "MTP step0 maxAbsDiff=\(mtpDiff)")
        XCTAssertGreaterThanOrEqual(cosSim(mtpLogits, oracle.mtp_step0_logits), 0.9995)
        XCTAssertEqual(argmax(mtpLogits), oracle.mtp_step0_greedy)

        var pos = oracle.decode_prompt.count
        for step in oracle.decode_steps {
            try rt.forwardPass.forward(
                tokens: [step.token_in], posOffset: pos, runHeadRows: 1,
                greedyHead: false, updateState: true
            )
            let got = readF32(rt.session.headLogitsF32Buf, count: v)
            let diff = maxAbsDiff(got, step.logits)
            XCTAssertLessThan(diff, 1.5e-2, "decode step \(step.step) maxAbsDiff=\(diff)")
            XCTAssertGreaterThanOrEqual(cosSim(got, step.logits), 0.9995)
            XCTAssertEqual(argmax(got), step.greedy_token, "decode step \(step.step) argmax")
            pos += 1
        }
    }

    func testMTPGreedyParityAndWarmPrefixCacheAcrossKVModes() throws {
        let oracle = try loadOracle()
        let prompt = Array(oracle.decode_prompt.prefix(18))
        let greedyCfg = QWSamplerConfig(temperature: 0)

        for (rawKV, kvMode) in [("f16", QWKVMode.f16), ("q8", QWKVMode.q8), ("q4", QWKVMode.q4)] {
            let rt0 = try makeRuntime(packDir: oracle.pack_dir, rawKVMode: rawKV, kvMode: kvMode, mtpDrafts: 0)
            let res0 = try rt0.runGeneration(
                request: QWGenerationRequest(prompt: prompt, maxNew: 12, sampling: greedyCfg),
                onToken: nil, onStopToken: nil
            )
            XCTAssertEqual(res0.tokens.count, 12)

            let rt3 = try makeRuntime(
                packDir: oracle.pack_dir, rawKVMode: rawKV, kvMode: kvMode,
                mtpDrafts: 3, warmBytes: 32 << 20
            )
            let spec = QWSpeculativeParameters(enabled: true, mtpDrafts: 3)
            let res3Cold = try rt3.runGeneration(
                request: QWGenerationRequest(prompt: prompt, maxNew: 12, sampling: greedyCfg,
                                             usePrefixCache: true, speculative: spec),
                onToken: nil, onStopToken: nil
            )
            XCTAssertEqual(res3Cold.tokens, res0.tokens, "MTP d=0 vs d=3 mismatch for KV=\(rawKV)")

            let res3Warm = try rt3.runGeneration(
                request: QWGenerationRequest(prompt: prompt, maxNew: 12, sampling: greedyCfg,
                                             usePrefixCache: true, speculative: spec),
                onToken: nil, onStopToken: nil
            )
            XCTAssertEqual(res3Warm.cache?.hit, true, "expected warm cache hit for KV=\(rawKV)")
            XCTAssertEqual(res3Warm.tokens, res0.tokens, "warm cache mismatch for KV=\(rawKV)")
        }
    }

    func testLongPrefillMTPGreedyParity() throws {
        let oracle = try loadOracle()
        let pCase = try XCTUnwrap(oracle.prefill_cases["70"])
        XCTAssertGreaterThan(pCase.tokens.count, 24)
        let greedyCfg = QWSamplerConfig(temperature: 0)
        let rt0 = try makeRuntime(packDir: oracle.pack_dir, rawKVMode: "q4", kvMode: .q4, mtpDrafts: 0)
        let res0 = try rt0.runGeneration(
            request: QWGenerationRequest(prompt: pCase.tokens, maxNew: 12, sampling: greedyCfg),
            onToken: nil, onStopToken: nil
        )
        let rt3 = try makeRuntime(packDir: oracle.pack_dir, rawKVMode: "q4", kvMode: .q4, mtpDrafts: 3)
        let res3 = try rt3.runGeneration(
            request: QWGenerationRequest(
                prompt: pCase.tokens, maxNew: 12, sampling: greedyCfg,
                speculative: QWSpeculativeParameters(enabled: true, mtpDrafts: 3)
            ),
            onToken: nil, onStopToken: nil
        )
        XCTAssertEqual(res0.tokens.count, 12)
        XCTAssertEqual(res3.tokens, res0.tokens, "long prefill MTP d=0 vs d=3 mismatch")
    }

    func testT1vsT4LogitConsistency() throws {
        let oracle = try loadOracle()
        let prefix = Array(oracle.decode_prompt.prefix(12))
        let fourToks = Array(oracle.decode_prompt.suffix(4))
        for (rawKV, kvMode) in [("f16", QWKVMode.f16), ("q8", QWKVMode.q8), ("q4", QWKVMode.q4)] {
            let rt = try makeRuntime(packDir: oracle.pack_dir, rawKVMode: rawKV, kvMode: kvMode, mtpDrafts: 0)
            let v = rt.descriptor.vocab
            rt.session.primarySlot.resetRecurrentStates()
            try rt.forwardPass.forward(tokens: prefix, posOffset: 0, runHeadRows: 0, greedyHead: false, updateState: true)
            var p = prefix.count
            for tok in fourToks {
                try rt.forwardPass.forward(tokens: [tok], posOffset: p, runHeadRows: 1, greedyHead: false, updateState: true)
                p += 1
            }
            let seqLast = readF32(rt.session.headLogitsF32Buf, count: v)

            rt.session.primarySlot.resetRecurrentStates()
            try rt.forwardPass.forward(tokens: prefix, posOffset: 0, runHeadRows: 0, greedyHead: false, updateState: true)
            try rt.forwardPass.forward(tokens: fourToks, posOffset: prefix.count, runHeadRows: 4, greedyHead: false, updateState: true)
            let batchRow3 = Array(readF32(rt.session.headLogitsF32Buf, count: 4 * v)[(3 * v)..<(4 * v)])
            let diff = maxAbsDiff(seqLast, batchRow3)
            let sim = cosSim(seqLast, batchRow3)
            XCTAssertLessThan(diff, 1e-2, "T=1 vs T=4 maxAbsDiff=\(diff) for KV=\(rawKV)")
            XCTAssertGreaterThanOrEqual(sim, 0.9999, "T=1 vs T=4 cosSim=\(sim) for KV=\(rawKV)")
        }
    }

    func testPixtralVisionOracleParity() throws {
        let oracle = try loadOracle()
        XCTAssertTrue(QWVisionOnDemandBackend.hasVisionWeights(modelPath: oracle.pack_dir))
        let backend = try QWVisionOnDemandBackend(modelPath: oracle.pack_dir, keepResident: true)
        let grid = QWVisionGridPlan(t: 1, h: 2, w: 2, merge: 2)
        let bins = QWVisionRef.InterpBins(
            idx: [Int32](repeating: 0, count: 4 * 4),
            wgt: [Float](repeating: 0, count: 4 * 4)
        )
        let posIds: [Int32] = [0, 0, 0, 1, 1, 0, 1, 1]
        let out = try backend.encodeSync(patches: oracle.pixtral_patches, grid: grid, bins: bins, posIds: posIds)
        XCTAssertEqual(out.count, oracle.pixtral_out.count)
        let diff = maxAbsDiff(out, oracle.pixtral_out)
        XCTAssertLessThan(diff, 5e-3, "Pixtral vision maxAbsDiff=\(diff)")
    }

    func testGrowingConversationPartialPrefixCacheHitParity() throws {
        let oracle = try loadOracle()
        let pCase = try XCTUnwrap(oracle.prefill_cases["70"])
        XCTAssertEqual(pCase.tokens.count, 70)
        let tailExtra = Array(oracle.decode_prompt.prefix(8))
        let growingPrompt = Array(pCase.tokens.dropLast(2)) + tailExtra
        let greedyCfg = QWSamplerConfig(temperature: 0)

        let rtCold = try makeRuntime(packDir: oracle.pack_dir, rawKVMode: "q4", kvMode: .q4, mtpDrafts: 3)
        let resCold = try rtCold.runGeneration(
            request: QWGenerationRequest(
                prompt: growingPrompt, maxNew: 8, sampling: greedyCfg,
                speculative: QWSpeculativeParameters(enabled: true, mtpDrafts: 3)
            ),
            onToken: nil, onStopToken: nil
        )

        let rtWarm = try makeRuntime(
            packDir: oracle.pack_dir, rawKVMode: "q4", kvMode: .q4,
            mtpDrafts: 3, warmBytes: 32 << 20
        )
        let nonMtpCfg = QWSamplerConfig(temperature: 0.7, topK: 40, topP: 0.9)
        _ = try rtWarm.runGeneration(
            request: QWGenerationRequest(
                prompt: pCase.tokens, maxNew: 2, sampling: nonMtpCfg,
                usePrefixCache: true, retainPrefixLength: 68
            ),
            onToken: nil, onStopToken: nil
        )
        let resPartialAfterNonMtp = try rtWarm.runGeneration(
            request: QWGenerationRequest(
                prompt: growingPrompt, maxNew: 8, sampling: greedyCfg,
                usePrefixCache: true, speculative: QWSpeculativeParameters(enabled: true, mtpDrafts: 3)
            ),
            onToken: nil, onStopToken: nil
        )
        XCTAssertEqual(resPartialAfterNonMtp.cache?.hit, true)
        XCTAssertEqual(resPartialAfterNonMtp.cache?.matchedTokens, 68)
        XCTAssertEqual(resPartialAfterNonMtp.tokens, resCold.tokens)

        let rtWarmMtp = try makeRuntime(
            packDir: oracle.pack_dir, rawKVMode: "q4", kvMode: .q4,
            mtpDrafts: 3, warmBytes: 32 << 20
        )
        let spec = QWSpeculativeParameters(enabled: true, mtpDrafts: 3)
        _ = try rtWarmMtp.runGeneration(
            request: QWGenerationRequest(
                prompt: pCase.tokens, maxNew: 2, sampling: greedyCfg,
                usePrefixCache: true, speculative: spec
            ),
            onToken: nil, onStopToken: nil
        )
        let resPartialAutoRetain = try rtWarmMtp.runGeneration(
            request: QWGenerationRequest(
                prompt: growingPrompt, maxNew: 8, sampling: greedyCfg,
                usePrefixCache: true, speculative: spec
            ),
            onToken: nil, onStopToken: nil
        )
        XCTAssertEqual(resPartialAutoRetain.cache?.hit, true)
        XCTAssertEqual(resPartialAutoRetain.cache?.matchedTokens, 66)
        XCTAssertEqual(resPartialAutoRetain.tokens, resCold.tokens)
    }

    func testGDPChunkwiseWYPrefillParity() throws {
        let oracle = try loadOracle()
        let pCase = try XCTUnwrap(oracle.prefill_cases["70"])
        let baseTokens = pCase.tokens + pCase.tokens
        XCTAssertGreaterThanOrEqual(baseTokens.count, 96)
        let greedyCfg = QWSamplerConfig(temperature: 0)

        for len in [64, 96] {
            let prompt = Array(baseTokens.prefix(len))
            let rtRec = try makeRuntime(packDir: oracle.pack_dir, rawKVMode: "f16", kvMode: .f16, mtpDrafts: 0)
            let v = rtRec.descriptor.vocab
            var pos = 0
            while pos < prompt.count {
                let end = min(prompt.count, pos + 8)
                let last = (end == prompt.count)
                try rtRec.forwardPass.forward(
                    tokens: Array(prompt[pos..<end]), posOffset: pos,
                    runHeadRows: last ? 1 : 0, greedyHead: false, updateState: true
                )
                pos = end
            }
            let recLogits = readF32(rtRec.session.headLogitsF32Buf, count: v)
            let rtWY = try makeRuntime(packDir: oracle.pack_dir, rawKVMode: "f16", kvMode: .f16, mtpDrafts: 0)
            try rtWY.forwardPass.forward(
                tokens: prompt, posOffset: 0, runHeadRows: 1, greedyHead: false, updateState: true
            )
            let wyLogits = readF32(rtWY.session.headLogitsF32Buf, count: v)
            let diff = maxAbsDiff(wyLogits, recLogits)
            let cos = cosSim(wyLogits, recLogits)
            XCTAssertLessThan(diff, 1.5e-2, "WY T=\(len) maxAbsDiff=\(diff)")
            XCTAssertGreaterThanOrEqual(cos, 0.9995, "WY T=\(len) cos=\(cos)")
            XCTAssertEqual(argmax(wyLogits), argmax(recLogits), "WY T=\(len) greedy argmax mismatch")

            let rtRecGen = try makeRuntime(packDir: oracle.pack_dir, rawKVMode: "f16", kvMode: .f16, mtpDrafts: 0)
            let rtWYGen = try makeRuntime(packDir: oracle.pack_dir, rawKVMode: "f16", kvMode: .f16, mtpDrafts: 0)
            let genReq = QWGenerationRequest(prompt: prompt, maxNew: 8, sampling: greedyCfg)
            let wyTokens = try rtWYGen.runGeneration(request: genReq, onToken: nil, onStopToken: nil).tokens
            XCTAssertEqual(wyTokens.count, 8)
            var chunkPos = 0
            while chunkPos < prompt.count {
                let end = min(prompt.count, chunkPos + 8)
                try rtRecGen.forwardPass.forward(
                    tokens: Array(prompt[chunkPos..<end]), posOffset: chunkPos,
                    runHeadRows: end == prompt.count ? 1 : 0, greedyHead: true, updateState: true
                )
                chunkPos = end
            }
            let firstRecTok = Int(rtRecGen.session.headTokensBuf.contents().assumingMemoryBound(to: Int32.self)[0])
            XCTAssertEqual(wyTokens[0], firstRecTok, "WY T=\(len) first decode token mismatch")
            var curTok = firstRecTok
            var recSeq = [curTok]
            for step in 1..<8 {
                try rtRecGen.forwardPass.forward(
                    tokens: [curTok], posOffset: prompt.count + step - 1,
                    runHeadRows: 1, greedyHead: true, updateState: true
                )
                curTok = Int(rtRecGen.session.headTokensBuf.contents().assumingMemoryBound(to: Int32.self)[0])
                recSeq.append(curTok)
            }
            XCTAssertEqual(wyTokens, recSeq, "WY T=\(len) 8-token decode sequence mismatch")
        }
    }

    func testWideResidualSessionBoundsSMQASplitScratchForLargePrefillChunk() throws {
        let isCI = ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true"
        try XCTSkipIf(isCI, "Hardware Metal session test skipped on CI virtualized runners")
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device")
        }
        let cfgObj: [String: Any] = [
            "model_type": "mistral_large5",
            "hidden_size": 512,
            "vocab_size": 1024,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "ffn_layer_types": ["dense", "moe"],
            "intermediate_size": 1024,
            "num_attention_heads": 16,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "eos_token_id": 2,
            "max_position_embeddings": 1048576,
            "num_residual_streams": 3,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "linear_num_householder": 3,
            "index_topk": 2048,
            "index_n_heads": 4,
            "index_head_dim": 128,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 256,
            "shared_expert_intermediate_size": 256,
            "moe_latent_size": 128,
        ]
        let desc = try QWModelDescriptor.decode(configJSON: JSONSerialization.data(withJSONObject: cfgObj))
        let wr = try XCTUnwrap(desc.wideResidualConfig)
        let session = try QWWideResidualSession(
            device: device,
            descriptor: desc,
            wrConfig: wr,
            gdpConfig: desc.gdpConfig,
            smqaConfig: desc.sparseMQAConfig,
            hasMTP: false,
            mtpDrafts: 0,
            capacity: 4096,
            kvModeRaw: 2,
            prefillChunkSize: 4096
        )
        XCTAssertEqual(session.smqaMaxSplits, 32)
        XCTAssertEqual(session.smqaPartOBuf.length, 16 * 32 * 16 * 256 * 4)
        XCTAssertEqual(session.smqaPartMLBuf.length, 16 * 32 * 16 * 8)
        XCTAssertLessThan(session.scratchBytes, 1 << 30)
    }
}
