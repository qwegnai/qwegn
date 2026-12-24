// QWDeepSeekV41OracleTests.swift — End-to-end tiny PyTorch-to-Metal parity tests for DeepSeek-V4.1:
// shared-KV HCA, 2-level indexer, shifted mHC, sqrtsoftplus MoE + bias_vl, Engram, Vision, and DSpark.
import Foundation
import Metal
import XCTest
import QWAlloc
import QWCore
import QWHAL
import QWKV
import QWMM
import QWMTP
import QWVision
@testable import QWEngine

final class QWDeepSeekV41OracleTests: XCTestCase {
    private struct DSparkStepGolden: Decodable {
        let pos: Int
        let anchor_token: Int
        let draft_ids: [Int]
        let draft_logits: [[Float]]
        let confidence: [Float]
    }

    private struct VisionGolden: Decodable {
        let n_vit_h: Int
        let n_vit_w: Int
        let n_llm_h: Int
        let n_llm_w: Int
        let patches: [Float]
        let aligner_output: [Float]
        let delimited_output: [Float]
        let mm_prompt_tokens: [Int]
        let mm_image_start: Int
        let mm_image_count: Int
        let mm_argmax: Int
        let mm_logits: [Float]
    }

    private struct OracleGoldens: Decodable {
        let pack_hq8: String
        let pack_qngram_bf16: String
        let prompt_tokens: [Int]
        let prefill_argmax: Int
        let prefill_logits: [Float]
        let decode_argmax: [Int]
        let decode_logits: [[Float]]
        let dspark_steps: [DSparkStepGolden]
        let vision: VisionGolden
    }

    private static var repoRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private func loadGoldens() throws -> (goldens: OracleGoldens, hq8Path: String, qngramPath: String) {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.supportsSimdgroupMMA == true,
            "DeepSeek-V4.1 GPU oracle requires bare-metal Apple Silicon Metal GPU"
        )
        let root = Self.repoRoot
        let oracleURL = root.appendingPathComponent("out/deepseek_v41_oracle/oracle.json")
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: oracleURL.path),
            "Tiny DeepSeek-V4.1 oracle not generated at \(oracleURL.path)"
        )
        let goldens = try JSONDecoder().decode(OracleGoldens.self, from: Data(contentsOf: oracleURL))
        func resolve(_ relOrAbs: String) -> String {
            relOrAbs.hasPrefix("/") ? relOrAbs : root.appendingPathComponent(relOrAbs).path
        }
        return (goldens, resolve(goldens.pack_hq8), resolve(goldens.pack_qngram_bf16))
    }

    private func readLogits(_ tv: QWTensorValue, count: Int) -> [Float] {
        let ptr = tv.region.pointer.advanced(by: tv.offset).assumingMemoryBound(to: Float.self)
        return Array(UnsafeBufferPointer(start: ptr, count: count))
    }

    private func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count)
        var worst: Float = 0
        for i in 0..<a.count {
            worst = max(worst, abs(a[i] - b[i]))
        }
        return worst
    }

    private func cosineSim(_ a: [Float], _ b: [Float]) -> Double {
        precondition(a.count == b.count)
        var dot: Double = 0, na: Double = 0, nb: Double = 0
        for i in 0..<a.count {
            let x = Double(a[i]), y = Double(b[i])
            dot += x * y; na += x * x; nb += y * y
        }
        let denom = (na * nb).squareRoot()
        return denom > 0 ? dot / denom : 0
    }

    private func verifyPrefillAndDecode(
        driver: QWEngineDriver,
        goldens: OracleGoldens,
        logitTol: Float,
        label: String
    ) throws -> (preDiff: Float, decDiff: Float) {
        let vocab = goldens.prefill_logits.count
        driver.activeCollectLogprobs = true
        let session = try driver.makeSession(promptTokens: goldens.prompt_tokens.count)
        defer {
            driver.finishSession(session)
            driver.activeCollectLogprobs = false
        }
        let preTok = try driver.prefill(session, tokens: goldens.prompt_tokens)
        let preLogits = readLogits(driver.sc.logits, count: vocab)
        let preDiff = maxAbsDiff(preLogits, goldens.prefill_logits)
        let preCos = cosineSim(preLogits, goldens.prefill_logits)
        XCTAssertEqual(preTok, goldens.prefill_argmax, "[\(label)] prefill argmax mismatch")
        XCTAssertLessThan(preDiff, logitTol, "[\(label)] prefill maxAbsDiff=\(preDiff) cos=\(preCos)")

        var curTok = preTok
        var worstDec: Float = 0
        for (step, wantTok) in goldens.decode_argmax.enumerated() {
            let nxt = try driver.decodeStep(session, token: curTok)
            let logits = readLogits(driver.sc.logits, count: vocab)
            let diff = maxAbsDiff(logits, goldens.decode_logits[step])
            worstDec = max(worstDec, diff)
            XCTAssertEqual(nxt, wantTok, "[\(label)] decode step \(step) argmax mismatch")
            XCTAssertLessThan(diff, logitTol, "[\(label)] decode step \(step) maxAbsDiff=\(diff)")
            curTok = nxt
        }
        XCTAssertEqual(driver.hal.postFreezeMissCount, 0, "[\(label)] missed PSOs: \(driver.hal.postFreezeMissedKeys)")
        XCTAssertEqual(driver.standardSteadyStateAllocations, 0, "[\(label)] steady-state allocs > 0")
        return (preDiff, worstDec)
    }

    func testPrefillDecodeChunkedAndKVModeParity() throws {
        let (goldens, hq8Path, _) = try loadGoldens()

        let f16Driver = try QWEngineDriver(
            packPath: hq8Path, maxTokens: 128, ropeRows: 256, kvMode: .f16, mtpDrafts: 0, prefillChunkSize: 64
        )
        let (preF16, decF16) = try verifyPrefillAndDecode(driver: f16Driver, goldens: goldens, logitTol: 5e-3, label: "f16")

        let chunkDriver = try QWEngineDriver(
            packPath: hq8Path, maxTokens: 128, ropeRows: 256, kvMode: .f16, mtpDrafts: 0, prefillChunkSize: 8
        )
        let (preChunk, decChunk) = try verifyPrefillAndDecode(driver: chunkDriver, goldens: goldens, logitTol: 5e-3, label: "f16-chunk8")

        let q8Driver = try QWEngineDriver(
            packPath: hq8Path, maxTokens: 128, ropeRows: 256, kvMode: .q8, mtpDrafts: 0, prefillChunkSize: 64
        )
        let (preQ8, decQ8) = try verifyPrefillAndDecode(driver: q8Driver, goldens: goldens, logitTol: 5e-2, label: "q8")

        let q4Driver = try QWEngineDriver(
            packPath: hq8Path, maxTokens: 128, ropeRows: 256, kvMode: .q4, mtpDrafts: 0, prefillChunkSize: 64
        )
        let (preQ4, decQ4) = try verifyPrefillAndDecode(driver: q4Driver, goldens: goldens, logitTol: 1.5e-1, label: "q4")

        print(String(
            format: "[DeepSeekV41Oracle] f16=(%.5f,%.5f) chunk8=(%.5f,%.5f) q8=(%.5f,%.5f) q4=(%.5f,%.5f)",
            preF16, decF16, preChunk, decChunk, preQ8, decQ8, preQ4, decQ4
        ))
    }

    func testQNGRAMAndColdExpertStreamingParity() throws {
        let (goldens, hq8Path, qngramPath) = try loadGoldens()

        for streamFlag in [true, false] {
            var tuning = QWEngineTuning.default
            tuning.streamNgrams = streamFlag
            tuning.streamNgramsExplicit = true
            let drv = try QWEngineDriver(
                packPath: qngramPath, maxTokens: 128, ropeRows: 256,
                kvMode: .f16, mtpDrafts: 0, prefillChunkSize: 64, tuning: tuning
            )
            let (pd, dd) = try verifyPrefillAndDecode(
                driver: drv, goldens: goldens, logitTol: 5e-3, label: "qngram-stream=\(streamFlag)"
            )
            print(String(format: "[DeepSeekV41Oracle] qngram(stream=%d) pre=%.5f dec=%.5f", streamFlag ? 1 : 0, pd, dd))
        }

        let coldDriver = try QWEngineDriver(
            packPath: hq8Path, maxTokens: 128, ropeRows: 256,
            kvMode: .f16, mtpDrafts: 0, prefillChunkSize: 8, residentExpertsPerLayer: 16
        )
        let (coldPre, coldDec) = try verifyPrefillAndDecode(
            driver: coldDriver, goldens: goldens, logitTol: 5e-3, label: "cold-16of32"
        )
        print(String(format: "[DeepSeekV41Oracle] cold(16/32) pre=%.5f dec=%.5f", coldPre, coldDec))
    }

    func testVisionAndMultimodalBiasVLAndEngramMaskParity() throws {
        let (goldens, hq8Path, _) = try loadGoldens()
        let v = goldens.vision

        let ck = try QWVisionCheckpoint(pack: hq8Path + "/model.qwp")
        XCTAssertEqual(ck.config.architecture, .deepseekV41)
        let refW = try QWDeepSeekV41VisionWeights(checkpoint: ck)
        let ref = QWDeepSeekV41VisionRef(weights: refW)
        let spec = QWMMSpec(visionConfig: ck.config)
        let grid = try QWVisionGrid(t: 1, h: v.n_vit_h, w: v.n_vit_w, spec: spec)
        let posIds = qwDelimitedRasterRopePositions(grid: grid)
        let plan = QWVisionGridPlan(t: 1, h: v.n_vit_h, w: v.n_vit_w, merge: ck.config.merge)

        let cpuOut = ref.encode(patches: v.patches, plan: plan, posIds: posIds)
        let cpuDiff = maxAbsDiff(cpuOut, v.delimited_output)
        XCTAssertLessThan(cpuDiff, 5e-3, "CPU Vision maxAbsDiff=\(cpuDiff)")

        let metalVis = try QWVisionMetalBackend(checkpoint: try QWVisionCheckpoint(pack: hq8Path + "/model.qwp"))
        let emptyBins = QWVisionRef.InterpBins(idx: [], wgt: [])
        let gpuOut = try metalVis.encodeSync(patches: v.patches, grid: plan, bins: emptyBins, posIds: posIds)
        let gpuDiff = maxAbsDiff(gpuOut, v.delimited_output)
        XCTAssertLessThan(gpuDiff, 5e-3, "Metal Vision maxAbsDiff=\(gpuDiff)")

        let onDemand = try QWVisionOnDemandBackend(modelPath: hq8Path, keepResident: false, allowOnDemand: true)
        XCTAssertFalse(onDemand.isLoaded)
        try onDemand.setVisionLoaded(true)
        XCTAssertTrue(onDemand.isLoaded)
        try onDemand.setVisionLoaded(false)
        XCTAssertFalse(onDemand.isLoaded)

        let driver = try QWEngineDriver(
            packPath: hq8Path, maxTokens: 128, ropeRows: 256, kvMode: .f16, mtpDrafts: 0, prefillChunkSize: 64
        )
        let span = QWVisualSpan(
            tokenOffset: v.mm_image_start,
            tokenCount: v.mm_image_count,
            embeddings: gpuOut,
            gridT: 1, gridH: v.n_vit_h, gridW: v.n_vit_w,
            spatialMergeSize: ck.config.merge,
            isVideo: false
        )
        driver.activeCollectLogprobs = true
        driver.activeVisualSpans = [span]
        let session = try driver.makeSession(promptTokens: v.mm_prompt_tokens.count)
        defer {
            driver.finishSession(session)
            driver.activeVisualSpans = []
            driver.activeCollectLogprobs = false
        }
        let mmTok = try driver.prefill(session, tokens: v.mm_prompt_tokens)
        let mmLogits = readLogits(driver.sc.logits, count: v.mm_logits.count)
        let mmDiff = maxAbsDiff(mmLogits, v.mm_logits)
        XCTAssertEqual(mmTok, v.mm_argmax, "Multimodal argmax mismatch")
        XCTAssertLessThan(mmDiff, 5e-3, "Multimodal logits maxAbsDiff=\(mmDiff)")
        XCTAssertEqual(driver.hal.postFreezeMissCount, 0, "missed PSOs: \(driver.hal.postFreezeMissedKeys)")
        print(String(format: "[DeepSeekV41Oracle] vision cpu=%.5f gpu=%.5f mm_logits=%.5f", cpuDiff, gpuDiff, mmDiff))
    }

    func testDSparkDirectProposalAndSpeculativeRoundTripParity() throws {
        let (goldens, hq8Path, _) = try loadGoldens()
        let step0 = try XCTUnwrap(goldens.dspark_steps.first)

        // Direct DSpark proposal check at pos0=25 matching oracle.dspark_steps[0].
        let dsDriver = try QWEngineDriver(
            packPath: hq8Path, maxTokens: 128, ropeRows: 256,
            kvMode: .f16, mtpDrafts: 5, mtpBackend: .dspark,
            mtpAdaptiveDepth: false, mtpRelaxedMargin: 0,
            mtpDraftStrategy: "mtp", dsparkConfidenceSchedule: true,
            prefillChunkSize: 64
        )
        let drafter = try XCTUnwrap(dsDriver.dsparkDrafter)
        let s0 = try dsDriver.makeSession(promptTokens: goldens.prompt_tokens.count + 1)
        defer { dsDriver.finishSession(s0) }
        let anchor = try dsDriver.prefill(s0, tokens: goldens.prompt_tokens + [goldens.prefill_argmax])
        XCTAssertEqual(anchor, step0.anchor_token)
        XCTAssertEqual(s0.dsparkCacheOffset, goldens.prompt_tokens.count + 1)
        let dsSlot = try XCTUnwrap(s0.dsparkSlot)
        let enq = try drafter.enqueueGreedyPropose(
            driver: dsDriver, slot: dsSlot, pos0: s0.dsparkCacheOffset,
            anchorToken: anchor, requestedDrafts: 5,
            copyEmbedRow: { tok, dst in try dsDriver.copyEmbedRow(tok, to: dst) }
        )
        _ = try drafter.readGreedyDraftsAndSelectCount(
            completedCB: enq.cb, maxDrafts: enq.maxDrafts, requestedDrafts: 5
        )
        let seqPtr = drafter.tokSeqBuf.contents().assumingMemoryBound(to: Int32.self)
        let proposed = (1...5).map { Int(seqPtr[$0]) }
        XCTAssertEqual(proposed, Array(step0.draft_ids.dropFirst()), "DSpark step0 draft IDs mismatch")

        let cPtr = drafter.confOut.region.buffer.contents()
            .advanced(by: drafter.confOut.region.base + drafter.confOut.offset)
            .assumingMemoryBound(to: Float.self)
        let gotConf = (0..<5).map { cPtr[$0] }
        let wantConf = step0.confidence.map { Float(1.0 / (1.0 + exp(-Double($0)))) }
        let confDiff = maxAbsDiff(gotConf, wantConf)
        XCTAssertLessThan(confDiff, 5e-3, "DSpark confidence maxAbsDiff=\(confDiff)")

        // End-to-end speculative vs serial bit-exact greedy parity across f16 / q8 / q4 KV modes.
        for mode in [QWKVMode.f16, QWKVMode.q8, QWKVMode.q4] {
            let baseDrv = try QWEngineDriver(
                packPath: hq8Path, maxTokens: 128, ropeRows: 256,
                kvMode: mode, mtpDrafts: 0, prefillChunkSize: 64
            )
            let specDrv = try QWEngineDriver(
                packPath: hq8Path, maxTokens: 128, ropeRows: 256,
                kvMode: mode, mtpDrafts: 5, mtpBackend: .dspark,
                mtpAdaptiveDepth: false, mtpRelaxedMargin: 0,
                mtpDraftStrategy: "mtp", dsparkConfidenceSchedule: false,
                prefillChunkSize: 64
            )
            let baseSeq = try baseDrv.generate(
                request: QWGenerationRequest(prompt: goldens.prompt_tokens, maxNew: 8, sampling: .greedy),
                onToken: nil
            ).tokens
            let specRes = try specDrv.generate(
                request: QWGenerationRequest(
                    prompt: goldens.prompt_tokens, maxNew: 8, sampling: .greedy,
                    speculative: QWSpeculativeParameters(
                        enabled: true, mtpDrafts: 5, mtpBackend: "dspark",
                        mtpRelaxedMargin: 0, mtpDraftStrategy: "mtp"
                    )
                ),
                onToken: nil
            )
            XCTAssertEqual(specRes.tokens, baseSeq, "DSpark speculative diverged from serial in kvMode=\(mode)")
            XCTAssertFalse(specRes.stepTokenCounts.isEmpty)
            XCTAssertEqual(specDrv.hal.postFreezeMissCount, 0, "missed PSOs: \(specDrv.hal.postFreezeMissedKeys)")
        }
        print(String(format: "[DeepSeekV41Oracle] dspark step0_drafts=%@ conf_diff=%.5f", "\(proposed)", confDiff))
    }

    func testColdStreamingDSparkBitExactParity() throws {
        let (goldens, hq8Path, _) = try loadGoldens()
        let shvqPath = hq8Path.replacingOccurrences(of: "/pack_hq8", with: "/pack_shvq15")
        let paths = FileManager.default.fileExists(atPath: shvqPath + "/model.qwp") ? [hq8Path, shvqPath] : [hq8Path]
        for packPath in paths {
            let resBase = try QWEngineDriver(
                packPath: packPath, maxTokens: 128, ropeRows: 256, kvMode: .f16,
                mtpDrafts: 0, prefillChunkSize: 64, residentExpertsPerLayer: 32
            )
            let resBaseSeq = try resBase.generate(
                request: QWGenerationRequest(prompt: goldens.prompt_tokens, maxNew: 8, sampling: .greedy),
                onToken: nil
            ).tokens
            let coldBase = try QWEngineDriver(
                packPath: packPath, maxTokens: 128, ropeRows: 256, kvMode: .f16,
                mtpDrafts: 0, prefillChunkSize: 64, residentExpertsPerLayer: 16
            )
            let coldBaseSeq = try coldBase.generate(
                request: QWGenerationRequest(prompt: goldens.prompt_tokens, maxNew: 8, sampling: .greedy),
                onToken: nil
            ).tokens
            XCTAssertEqual(coldBaseSeq, resBaseSeq, "Cold-MoE serial diverged from resident on \(packPath)")
            for drafts in [2, 5] {
                let resSpec = try QWEngineDriver(
                    packPath: packPath, maxTokens: 128, ropeRows: 256, kvMode: .f16,
                    mtpDrafts: drafts, mtpBackend: .dspark,
                    mtpAdaptiveDepth: false, mtpRelaxedMargin: 0,
                    mtpDraftStrategy: "mtp", dsparkConfidenceSchedule: false,
                    prefillChunkSize: 64, residentExpertsPerLayer: 32
                )
                let resSpecSeq = try resSpec.generate(
                    request: QWGenerationRequest(
                        prompt: goldens.prompt_tokens, maxNew: 8, sampling: .greedy,
                        speculative: QWSpeculativeParameters(
                            enabled: true, mtpDrafts: drafts, mtpBackend: "dspark",
                            mtpRelaxedMargin: 0, mtpDraftStrategy: "mtp"
                        )
                    ),
                    onToken: nil
                ).tokens
                let coldSpec = try QWEngineDriver(
                    packPath: packPath, maxTokens: 128, ropeRows: 256, kvMode: .f16,
                    mtpDrafts: drafts, mtpBackend: .dspark,
                    mtpAdaptiveDepth: false, mtpRelaxedMargin: 0,
                    mtpDraftStrategy: "mtp", dsparkConfidenceSchedule: false,
                    prefillChunkSize: 64, residentExpertsPerLayer: 16
                )
                let coldRes = try coldSpec.generate(
                    request: QWGenerationRequest(
                        prompt: goldens.prompt_tokens, maxNew: 8, sampling: .greedy,
                        speculative: QWSpeculativeParameters(
                            enabled: true, mtpDrafts: drafts, mtpBackend: "dspark",
                            mtpRelaxedMargin: 0, mtpDraftStrategy: "mtp"
                        )
                    ),
                    onToken: nil
                )
                XCTAssertEqual(coldRes.tokens, resSpecSeq, "Cold-MoE DSpark B=\(drafts) diverged from resident on \(packPath)")
                if packPath == hq8Path {
                    XCTAssertEqual(coldRes.tokens, coldBaseSeq, "Cold-MoE DSpark B=\(drafts) diverged from serial on \(packPath)")
                }
                XCTAssertEqual(resSpec.hal.postFreezeMissCount, 0, "missed PSOs: \(resSpec.hal.postFreezeMissedKeys)")
                XCTAssertEqual(coldSpec.hal.postFreezeMissCount, 0, "missed PSOs: \(coldSpec.hal.postFreezeMissedKeys)")
            }
        }
    }
}
