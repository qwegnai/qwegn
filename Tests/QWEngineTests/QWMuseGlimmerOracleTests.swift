// QWMuseGlimmerOracleTests.swift — PyTorch-to-Metal parity oracle for Muse-Glimmer-1.5 (text, batch, verify, DFlash-2, ViT).
import Foundation
import Metal
import XCTest
import QWAlloc
import QWCore
import QWHAL
import QWHead
import QWKV
import QWMTP
@testable import QWEngine
@testable import QWVision

final class QWMuseGlimmerOracleTests: XCTestCase {
    private struct DecodeStep: Decodable {
        let step: Int
        let token_in: Int
        let greedy_token: Int
        let logits: [Float]
    }

    private struct OracleData: Decodable {
        let pack_hq8_dir: String
        let pack_shvq4_dir: String
        let dflash_hq8_dir: String
        let prefill_prompt: [Int]
        let prefill_last_logits: [Float]
        let prefill_greedy_token: Int
        let decode_steps: [DecodeStep]
        let verify_prefix: [Int]
        let verify_tokens: [Int]
        let verify_logits: [Float]
        let verify_greedy_tokens: [Int]
        let vision_patches_raster: [Float]
        let vision_pos_ids_raster: [Int32]
        let vision_out: [Float]
        let mm_prompt_tokens: [Int]
        let mm_last_logits: [Float]
        let mm_greedy_token: Int
    }

    private func loadOracle() throws -> OracleData {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Metal oracle skipped on CI")
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let url = repoRoot.appendingPathComponent("out/muse_glimmer_oracle/oracle.json")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: url.path), "Missing \(url.path); run muse_glimmer_oracle.py")
        return try JSONDecoder().decode(OracleData.self, from: try Data(contentsOf: url))
    }

    private func readF32(_ t: QWTensorValue, count: Int) -> [Float] {
        let ptr = t.region.buffer.contents().advanced(by: t.region.base + t.offset).assumingMemoryBound(to: Float.self)
        return withExtendedLifetime(t.region.buffer) { Array(UnsafeBufferPointer(start: ptr, count: count)) }
    }

    private func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count)
        var worst: Float = 0
        for i in 0..<a.count { worst = max(worst, abs(a[i] - b[i])) }
        return worst
    }

    private func cosSim(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count)
        var dot: Float = 0, na: Float = 0, nb: Float = 0
        for i in 0..<a.count { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i] }
        return dot / max(1e-12, sqrt(na) * sqrt(nb))
    }

    private func argmax(_ v: [Float]) -> Int {
        var bestIdx = 0, bestVal = -Float.infinity
        for (i, x) in v.enumerated() where x > bestVal { bestVal = x; bestIdx = i }
        return bestIdx
    }

    func testMuseGlimmerTextPrefillDecodeBatchAndVerifyOracle() throws {
        let oracle = try loadOracle()
        let v = 512
        let drv = try QWEngineDriver(
            packPath: oracle.pack_hq8_dir, maxTokens: 256, ropeRows: 512,
            kvMode: .f16, mtpDrafts: 0, prefillChunkSize: 32
        )
        XCTAssertEqual(drv.geometry.useUnitEmbedNorm, true)
        XCTAssertEqual(drv.geometry.finalNormIsPlusOne, false)
        XCTAssertEqual(drv.geometry.layerIsNoPE(0), false)
        XCTAssertEqual(drv.geometry.layerIsNoPE(1), true)
        drv.activeCollectLogprobs = true

        let s0 = try drv.makeSession(promptTokens: oracle.prefill_prompt.count)
        let preTok = try drv.prefill(s0, tokens: oracle.prefill_prompt)
        let preLogits = readF32(drv.sc.logits, count: v)
        XCTAssertLessThan(maxAbsDiff(preLogits, oracle.prefill_last_logits), 5e-3, "prefill maxAbsDiff")
        XCTAssertGreaterThanOrEqual(cosSim(preLogits, oracle.prefill_last_logits), 0.9999)
        XCTAssertEqual(preTok, oracle.prefill_greedy_token)
        XCTAssertEqual(argmax(preLogits), oracle.prefill_greedy_token)

        var cur = preTok
        for step in oracle.decode_steps {
            XCTAssertEqual(cur, step.token_in, "step \(step.step) token_in")
            let nextTok = try drv.decodeStep(s0, token: cur)
            let got = readF32(drv.sc.logits, count: v)
            XCTAssertLessThan(maxAbsDiff(got, step.logits), 5e-3, "decode step \(step.step) maxAbsDiff")
            XCTAssertGreaterThanOrEqual(cosSim(got, step.logits), 0.9999)
            XCTAssertEqual(nextTok, step.greedy_token, "decode step \(step.step) greedy")
            cur = nextTok
        }
        drv.finishSession(s0)

        // B=2 batched decode matches single-stream greedy decode.
        if drv.canRunBatchedDecode {
            drv.activeCollectLogprobs = false
            let b0 = try drv.makeSession(promptTokens: oracle.prefill_prompt.count)
            let b1 = try drv.makeSession(promptTokens: oracle.prefill_prompt.count)
            defer { drv.finishSession(b0); drv.finishSession(b1) }
            let t0 = try drv.prefill(b0, tokens: oracle.prefill_prompt)
            let t1 = try drv.prefill(b1, tokens: oracle.prefill_prompt)
            let batchOut = try drv.forwardBatchStep([b0, b1], tokens: [t0, t1], greedyOnly: false)
            XCTAssertEqual(batchOut.rawIds[0], oracle.decode_steps[0].greedy_token)
            XCTAssertEqual(batchOut.rawIds[1], oracle.decode_steps[0].greedy_token)
            for b in 0..<2 {
                let slice = Array(batchOut.scratch.logitBuffer(b))
                XCTAssertLessThan(maxAbsDiff(slice, oracle.decode_steps[0].logits), 5e-3, "batch row \(b) diff")
            }
        }

        // Verify window (M=8) matches PyTorch logits across SWA (sw=4) and NoPE L1.
        let vDrv = try QWEngineDriver(
            packPath: oracle.pack_hq8_dir, maxTokens: 256, ropeRows: 512,
            kvMode: .f16, mtpDrafts: 7, mtpBackend: .standard,
            mtpDraftStrategy: "ngram", prefillChunkSize: 32
        )
        let vs = try vDrv.makeSession(promptTokens: oracle.verify_prefix.count)
        _ = try vDrv.prefill(vs, tokens: oracle.verify_prefix)
        let win = try vDrv.verifyTokensLocked(vs, tokens: oracle.verify_tokens, greedyArgmaxOnly: false)
        for row in 0..<oracle.verify_tokens.count {
            let got = readF32(try win.logitRow(row), count: v)
            let want = Array(oracle.verify_logits[(row * v)..<((row + 1) * v)])
            let diff = maxAbsDiff(got, want)
            XCTAssertLessThan(diff, 5e-3, "verify row \(row) maxAbsDiff=\(diff)")
            XCTAssertEqual(argmax(got), oracle.verify_greedy_tokens[row], "verify row \(row) argmax")
        }
        vDrv.finishSession(vs)

        // End-to-end DFlash-2 greedy parity (d=0 == d=3) on hq8_g32 and shvq4_g64.
        for (label, packPath) in [("hq8_g32", oracle.pack_hq8_dir), ("shvq4_g64", oracle.pack_shvq4_dir)] {
            let serial = try QWEngineDriver(
                packPath: packPath, maxTokens: 256, ropeRows: 512,
                kvMode: .f16, mtpDrafts: 0, prefillChunkSize: 32
            )
            let baseReq = QWGenerationRequest(
                prompt: oracle.prefill_prompt, maxNew: 8, stopIDs: [2], sampling: .greedy
            )
            let base = try serial.generate(request: baseReq, onToken: nil).tokens
            let spec = try QWEngineDriver(
                packPath: packPath, maxTokens: 256, ropeRows: 512,
                kvMode: .f16, mtpDrafts: 3, mtpBackend: .dflash2,
                dflashDraftPackPath: oracle.dflash_hq8_dir, prefillChunkSize: 32
            )
            let specReq = QWGenerationRequest(
                prompt: oracle.prefill_prompt, maxNew: 8, stopIDs: [2], sampling: .greedy,
                speculative: QWSpeculativeParameters(
                    enabled: true, mtpDrafts: 3, mtpBackend: "dflash2",
                    mtpRelaxedMargin: 0.0, dflashDraftPackPath: oracle.dflash_hq8_dir
                )
            )
            let specOut = try spec.generate(request: specReq, onToken: nil).tokens
            XCTAssertEqual(specOut, base, "DFlash-2 greedy parity mismatch on \(label)")
        }
    }

    func testMuseGlimmerVisionAndMultimodalOracle() throws {
        let oracle = try loadOracle()
        let v = 512
        let ck = try QWVisionCheckpoint(pack: oracle.pack_hq8_dir)
        let metal = try QWVisionMetalBackend(checkpoint: ck)
        let plan = QWVisionGridPlan(t: 1, h: 6, w: 6, merge: 2)
        let visOut = try metal.encodeSync(
            patches: oracle.vision_patches_raster, grid: plan,
            bins: QWVisionRef.InterpBins(idx: [], wgt: []), posIds: oracle.vision_pos_ids_raster
        )
        let visDiff = maxAbsDiff(visOut, oracle.vision_out)
        XCTAssertLessThan(visDiff, 5e-3, "vision maxAbsDiff=\(visDiff)")
        XCTAssertGreaterThan(cosSim(visOut, oracle.vision_out), 0.9999, "vision cosSim")

        let drv = try QWEngineDriver(
            packPath: oracle.pack_hq8_dir, maxTokens: 256, ropeRows: 512,
            kvMode: .f16, mtpDrafts: 0, prefillChunkSize: 32
        )
        let span = QWVisualSpan(
            tokenOffset: 2, tokenCount: 9, embeddings: visOut,
            gridT: 1, gridH: 6, gridW: 6, spatialMergeSize: 2
        )
        drv.activeCollectLogprobs = true
        drv.activeVisualSpans = [span]
        defer { drv.activeVisualSpans = [] }
        let s0 = try drv.makeSession(promptTokens: oracle.mm_prompt_tokens.count)
        defer { drv.finishSession(s0) }
        let mmTok = try drv.prefill(s0, tokens: oracle.mm_prompt_tokens)
        let mmLogits = readF32(drv.sc.logits, count: v)
        let mmDiff = maxAbsDiff(mmLogits, oracle.mm_last_logits)
        XCTAssertLessThan(mmDiff, 5e-3, "mm prefill maxAbsDiff=\(mmDiff)")
        XCTAssertEqual(mmTok, oracle.mm_greedy_token, "mm prefill argmax")
    }
}
