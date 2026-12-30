// QWPackedSpeculativeBatchTests.swift — Bit-exact parity, isolation, staggered exit, and interleaved prefill tests.
import Foundation
import QWCore
import QWHAL
import QWHead
import XCTest
@testable import QWEngine

final class QWPackedSpeculativeBatchTests: XCTestCase {
    func testPackedSpeculativeBatchBitExactParityAndInterleavedPrefill() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.isMetal4TensorCapable == true,
            "Packed speculative batch test requires bare-metal Apple Silicon Metal 4 GPU"
        )
        let rootDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qw-packed-spec-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: rootDir) }
        try QWDriverBatchSchedulerTests.buildSyntheticHybridPack(at: rootDir, includeMTP: true)

        let driver = try QWEngineDriver(
            packPath: rootDir.path, maxTokens: 2048, ropeRows: 2048,
            kvMode: .q4, mtpDrafts: 4, prefillChunkSize: 32
        )
        XCTAssertTrue(driver.canRunBatchedDecode)
        XCTAssertGreaterThanOrEqual(driver.maxBatchSlots, 4)
        Self.seedPackedSpeculativeRegime(driver: driver, widths: [2, 3, 4], stochastic: false)

        let prompts: [[Int]] = [
            [1, 10, 20, 30, 40, 50],
            [2, 15, 25, 35, 45, 55, 65],
            [5, 19, 31, 47, 61, 73],
            [4, 18, 32, 44, 58],
        ]
        let longPrompt = (0..<80).map { 10 + ($0 % 200) }
        let exactSpec = QWSpeculativeParameters(
            enabled: true, mtpDrafts: 4, mtpBackend: "standard", mtpRelaxedMargin: 0.0
        )
        let maxSteps = 10
        let serialOutputs = try collectSerialOutputs(driver: driver, prompts: prompts, maxNew: maxSteps, spec: exactSpec)
        let longSerial = try collectSerialOutputs(driver: driver, prompts: [longPrompt], maxNew: 6, spec: exactSpec)[0]
        Self.seedPackedSpeculativeRegime(driver: driver, widths: [2, 3, 4], stochastic: false)

        let module = DenseModule(engine: driver)
        let unified = try QWEngine(engine: module, descriptor: driver.geometry.descriptor, plan: driver.plan)
        let scheduler = unified.batchScheduler

        // Wave 1: B=2 distinct prompts (exercises Tile16 2x5 packed verify).
        let beforeB2Proposals = driver.mtpDraftProposals
        let b2Results = try runConcurrentWave(
            scheduler: scheduler,
            requests: [
                QWGenerationRequest(prompt: prompts[0], maxNew: maxSteps, sampling: .greedy, speculative: exactSpec),
                QWGenerationRequest(prompt: prompts[1], maxNew: maxSteps, sampling: .greedy, speculative: exactSpec),
            ]
        )
        XCTAssertNotNil(driver.standardState?.packedSpecScratch, "Wave 1 must actually run packed speculative")
        XCTAssertGreaterThanOrEqual(scheduler.peakCoalescedWaveSize, 2)
        XCTAssertGreaterThan(driver.mtpDraftProposals, beforeB2Proposals)
        XCTAssertEqual(b2Results[0]?.tokens, serialOutputs[0])
        XCTAssertEqual(b2Results[1]?.tokens, serialOutputs[1])

        // Wave 2: B=4 staggered lengths (maxNew=2 -> remaining==1 mid-batch) + stopIDs + default variational spec.
        let beforeB4Proposals = driver.mtpDraftProposals
        let stopTok = serialOutputs[2][3]
        let b4Requests: [QWGenerationRequest] = [
            QWGenerationRequest(prompt: prompts[0], maxNew: 2, sampling: .greedy),
            QWGenerationRequest(prompt: prompts[1], maxNew: maxSteps, sampling: .greedy),
            QWGenerationRequest(prompt: prompts[2], maxNew: maxSteps, stopIDs: [stopTok], sampling: .greedy),
            QWGenerationRequest(prompt: prompts[3], maxNew: 7, sampling: .greedy),
        ]
        let b4Results = try runConcurrentWave(scheduler: scheduler, requests: b4Requests)
        XCTAssertGreaterThan(driver.mtpDraftProposals, beforeB4Proposals)
        XCTAssertEqual(b4Results[0]?.tokens, Array(serialOutputs[0].prefix(2)))
        XCTAssertEqual(b4Results[1]?.tokens, serialOutputs[1])
        XCTAssertEqual(b4Results[2]?.tokens, Array(serialOutputs[2].prefix(3)))
        XCTAssertEqual(b4Results[2]?.stopTokenID, stopTok)
        XCTAssertEqual(b4Results[3]?.tokens, Array(serialOutputs[3].prefix(7)))

        // Wave 3: B=2 short decoding peers + 1 multi-chunk prefilling peer (must not starve prefill!).
        let beforeInterleaveProposals = driver.mtpDraftProposals
        let interleaveResults = try runConcurrentWave(
            scheduler: scheduler,
            requests: [
                QWGenerationRequest(prompt: prompts[0], maxNew: maxSteps, sampling: .greedy, speculative: exactSpec),
                QWGenerationRequest(prompt: prompts[1], maxNew: maxSteps, sampling: .greedy, speculative: exactSpec),
                QWGenerationRequest(prompt: longPrompt, maxNew: 6, sampling: .greedy, speculative: exactSpec),
            ]
        )
        XCTAssertGreaterThan(driver.mtpDraftProposals, beforeInterleaveProposals)
        XCTAssertEqual(interleaveResults[0]?.tokens, serialOutputs[0])
        XCTAssertEqual(interleaveResults[1]?.tokens, serialOutputs[1])
        XCTAssertEqual(interleaveResults[2]?.tokens, longSerial)
        XCTAssertEqual(scheduler.inFlightRequests, 0)
        XCTAssertEqual(driver.freeSlots.count, driver.maxBatchSlots)
    }

    func testDFlashSlotCountScaling() {
        XCTAssertEqual(QWEngineDriver.dflashSlotCount(physicalMemoryBytes: 16 << 30, requestedSessions: nil), 2)
        XCTAssertEqual(QWEngineDriver.dflashSlotCount(physicalMemoryBytes: 32 << 30, requestedSessions: nil), 4)
        XCTAssertEqual(QWEngineDriver.dflashSlotCount(physicalMemoryBytes: 64 << 30, requestedSessions: nil), 8)
        XCTAssertEqual(QWEngineDriver.dflashSlotCount(physicalMemoryBytes: 128 << 30, requestedSessions: nil), 8)
        XCTAssertEqual(QWEngineDriver.dflashSlotCount(physicalMemoryBytes: 128 << 30, requestedSessions: 12), 8)
        XCTAssertEqual(QWEngineDriver.dflashSlotCount(physicalMemoryBytes: 128 << 30, requestedSessions: 3), 3)
    }

    func testPackedSpeculativeBatchB6AndB8Parity() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.isMetal4TensorCapable == true,
            "B=6..8 Tile16 packed speculative test requires bare-metal Metal 4 GPU"
        )
        let rootDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qw-packed-spec-b8-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: rootDir) }
        try QWDriverBatchSchedulerTests.buildSyntheticHybridPack(at: rootDir, includeMTP: true)

        let driver = try QWEngineDriver(
            packPath: rootDir.path, maxTokens: 4096, ropeRows: 2048,
            kvMode: .q4, mtpDrafts: 4, prefillChunkSize: 32, maxConcurrentSessions: 8
        )
        XCTAssertGreaterThanOrEqual(driver.maxBatchSlots, 8)
        Self.seedPackedSpeculativeRegime(driver: driver, widths: [6, 8], stochastic: false)
        let prompts: [[Int]] = (0..<8).map { s in
            [1 + s, 10 + s * 3, 20 + s * 5, 30 + s * 2, 40 + s * 7, 50 + s]
        }
        let exactSpec = QWSpeculativeParameters(
            enabled: true, mtpDrafts: 4, mtpBackend: "standard", mtpRelaxedMargin: 0.0
        )
        let serialOutputs = try collectSerialOutputs(driver: driver, prompts: prompts, maxNew: 8, spec: exactSpec)
        Self.seedPackedSpeculativeRegime(driver: driver, widths: [6, 8], stochastic: false)
        let module = DenseModule(engine: driver)
        let unified = try QWEngine(engine: module, descriptor: driver.geometry.descriptor, plan: driver.plan)
        let scheduler = unified.batchScheduler

        for waveSize in [6, 8] {
            let beforeProp = driver.mtpDraftProposals
            let reqs = (0..<waveSize).map { i in
                QWGenerationRequest(prompt: prompts[i], maxNew: 8, sampling: .greedy, speculative: exactSpec)
            }
            let res = try runConcurrentWave(scheduler: scheduler, requests: reqs)
            XCTAssertNotNil(driver.standardState?.packedSpecScratch, "B=\(waveSize) must execute packed speculative")
            XCTAssertGreaterThan(driver.mtpDraftProposals, beforeProp, "B=\(waveSize) must run packed speculative")
            for i in 0..<waveSize {
                XCTAssertEqual(try XCTUnwrap(res[i]?.tokens), serialOutputs[i], "B=\(waveSize) slot \(i) parity mismatch")
            }
        }
        XCTAssertEqual(scheduler.inFlightRequests, 0)
        XCTAssertEqual(driver.freeSlots.count, driver.maxBatchSlots)
    }

    func testPackedSpeculativeBatchStochasticAndMixedWave() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.isMetal4TensorCapable == true,
            "Stochastic packed speculative test requires bare-metal Metal 4 GPU"
        )
        let rootDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qw-packed-spec-stoch-\(UUID().uuidString)")
        defer {
            if FileManager.default.fileExists(atPath: rootDir.path) {
                try? FileManager.default.removeItem(at: rootDir)
            }
        }
        try QWDriverBatchSchedulerTests.buildSyntheticHybridPack(at: rootDir, includeMTP: true)

        let driver = try QWEngineDriver(
            packPath: rootDir.path, maxTokens: 2048, ropeRows: 2048,
            kvMode: .q4, mtpDrafts: 4, prefillChunkSize: 32, maxConcurrentSessions: 4
        )
        Self.seedPackedSpeculativeRegime(driver: driver, widths: [2, 4], stochastic: false)
        Self.seedPackedSpeculativeRegime(driver: driver, widths: [2, 4], stochastic: true)
        let prompts: [[Int]] = [
            [1, 10, 20, 30, 40, 50],
            [2, 15, 25, 35, 45, 55, 65],
            [5, 19, 31, 47, 61, 73],
            [4, 18, 32, 44, 58],
        ]
        let exactSpec = QWSpeculativeParameters(
            enabled: true, mtpDrafts: 4, mtpBackend: "standard", mtpRelaxedMargin: 0.0
        )
        let greedyRepCfg = QWSamplerConfig(
            temperature: 0.0, topK: 0, topP: 1.0, seed: 11, repetitionPenalty: 1.15, hasExplicitSeed: false
        )
        let stochCfg = QWSamplerConfig(
            temperature: 0.7, topK: 40, topP: 0.9, seed: 19, repetitionPenalty: 1.05, hasExplicitSeed: false
        )
        let serialGreedy0 = try driver.generate(
            request: QWGenerationRequest(prompt: prompts[0], maxNew: 8, sampling: .greedy, speculative: exactSpec),
            onToken: nil
        ).tokens
        let serialGreedyRep1 = try driver.generate(
            request: QWGenerationRequest(prompt: prompts[1], maxNew: 8, sampling: greedyRepCfg, speculative: exactSpec),
            onToken: nil
        ).tokens
        Self.seedPackedSpeculativeRegime(driver: driver, widths: [2, 4], stochastic: false)
        Self.seedPackedSpeculativeRegime(driver: driver, widths: [2, 4], stochastic: true)

        let unified = try QWEngine(engine: DenseModule(engine: driver), descriptor: driver.geometry.descriptor, plan: driver.plan)
        let scheduler = unified.batchScheduler

        // First warm a pure greedy wave so packed scratch starts greedy-only, then upgrade to full-logits on stochastic.
        let warmRes = try runConcurrentWave(
            scheduler: scheduler,
            requests: [
                QWGenerationRequest(prompt: prompts[0], maxNew: 8, sampling: .greedy, speculative: exactSpec),
                QWGenerationRequest(prompt: prompts[1], maxNew: 8, sampling: .greedy, speculative: exactSpec),
            ]
        )
        XCTAssertEqual(try XCTUnwrap(warmRes[0]?.tokens), serialGreedy0)
        let greedyScratch = try XCTUnwrap(driver.standardState?.packedSpecScratch)
        let greedyTrunkBuf = greedyScratch.batchedTrunk.outputInputs.region.buffer
        let greedyPartialsBuf = greedyScratch.partials?.buffer
        let greedyJournal = greedyScratch.draftJournalBuffer
        let wasGreedyOnly = !greedyScratch.hasFullLogits

        // All-stochastic B=4 wave must run packed speculative, reuse shared scratch without leaking, and emit valid tokens.
        let beforeStochProps = driver.mtpDraftProposals
        let stochWave = try runConcurrentWave(
            scheduler: scheduler,
            requests: prompts.map {
                QWGenerationRequest(prompt: $0, maxNew: 8, sampling: stochCfg, speculative: exactSpec)
            }
        )
        XCTAssertGreaterThan(driver.mtpDraftProposals, beforeStochProps, "stochastic B=4 must run packed speculative")
        let upgradedScratch = try XCTUnwrap(driver.standardState?.packedSpecScratch)
        XCTAssertTrue(upgradedScratch.hasFullLogits)
        XCTAssertTrue(wasGreedyOnly, "initial greedy wave must allocate greedy-only scratch before stochastic upgrade")
        XCTAssertTrue(upgradedScratch.batchedTrunk.outputInputs.region.buffer === greedyTrunkBuf, "upgrade must reuse batchedTrunk")
        XCTAssertTrue(upgradedScratch.partials?.buffer === greedyPartialsBuf, "upgrade must reuse partials")
        XCTAssertTrue(upgradedScratch.draftJournalBuffer === greedyJournal, "upgrade must reuse draftJournal")
        XCTAssertTrue(greedyScratch.checkpoints.isEmpty, "superseded greedy scratch must transfer checkpoints cleanly")
        for i in 0..<4 {
            let toks = try XCTUnwrap(stochWave[i]?.tokens)
            XCTAssertEqual(toks.count, 8)
            XCTAssertTrue(toks.allSatisfy { (0..<driver.geometry.vocab).contains($0) })
        }

        // Mixed wave: pure greedy + greedy-with-repPenalty + 2 stochastic peers must preserve exact parity on greedy slots.
        let beforeMixedProps = driver.mtpDraftProposals
        let mixedWave = try runConcurrentWave(
            scheduler: scheduler,
            requests: [
                QWGenerationRequest(prompt: prompts[0], maxNew: 8, sampling: .greedy, speculative: exactSpec),
                QWGenerationRequest(prompt: prompts[1], maxNew: 8, sampling: greedyRepCfg, speculative: exactSpec),
                QWGenerationRequest(prompt: prompts[2], maxNew: 8, sampling: stochCfg, speculative: exactSpec),
                QWGenerationRequest(prompt: prompts[3], maxNew: 8, sampling: stochCfg, speculative: exactSpec),
            ]
        )
        XCTAssertGreaterThan(driver.mtpDraftProposals, beforeMixedProps, "mixed greedy+stochastic wave must run packed spec")
        XCTAssertEqual(try XCTUnwrap(mixedWave[0]?.tokens), serialGreedy0, "greedy peer in mixed wave drifted")
        XCTAssertEqual(try XCTUnwrap(mixedWave[1]?.tokens), serialGreedyRep1, "greedy+repPenalty peer in mixed wave drifted")
        for i in 2..<4 {
            let toks = try XCTUnwrap(mixedWave[i]?.tokens)
            XCTAssertEqual(toks.count, 8)
            XCTAssertTrue(toks.allSatisfy { (0..<driver.geometry.vocab).contains($0) })
        }
        XCTAssertEqual(scheduler.inFlightRequests, 0)
        XCTAssertEqual(driver.freeSlots.count, driver.maxBatchSlots)
    }

    func testPackedSpeculativeBatchLSASparseSharedListFallback() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true",
            "Sparse packed speculative Metal test requires bare-metal GPU"
        )
        let rootDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qw-packed-spec-lsa-\(UUID().uuidString)")
        defer {
            if FileManager.default.fileExists(atPath: rootDir.path) {
                try? FileManager.default.removeItem(at: rootDir)
            }
        }
        try QWDriverBatchSchedulerTests.buildSyntheticHybridPack(at: rootDir, includeMTP: true)

        let lsaCfg = QWLSAConfig(mode: .auto, budget: 512, clusterBlock: 512)
        let driver = try QWEngineDriver(
            packPath: rootDir.path, maxTokens: 2048, ropeRows: 2048,
            kvMode: .q4, mtpDrafts: 2, prefillChunkSize: 128, lsaConfig: lsaCfg,
            maxConcurrentSessions: 4
        )
        try driver.configurePrefixCache(
            config: QWCacheConfig(warmByteLimit: 64 << 20, ssdByteLimit: 0, entryLimit: 16, maxConcurrentSessions: 4)
        )
        let lsa = try XCTUnwrap(driver.lsaOperator)
        XCTAssertEqual(lsa.config.denseBypassThreshold, 1028)
        Self.seedPackedSpeculativeRegime(driver: driver, widths: [2, 4], stochastic: false)

        // Prompts of length 1152 > denseBypassThreshold (1028) with mtpDrafts=2 exercise shared-list encodeSparseBatched.
        // Shared 1120-token prefix + 32-token suffix lets all B slots finish prefill in admitQueue and decode together.
        let sharedPrefix = (0..<1120).map { j in 1 + ((j * 7) % 120) }
        let prompts: [[Int]] = (0..<4).map { s in
            sharedPrefix + (0..<32).map { j in 1 + (((j + 17) * 11 + s * 29) % 120) }
        }
        let exactSpec = QWSpeculativeParameters(
            enabled: true, mtpDrafts: 2, mtpBackend: "standard", mtpRelaxedMargin: 0.0
        )
        let serialOutputs = try collectSerialOutputs(driver: driver, prompts: prompts, maxNew: 6, spec: exactSpec)
        let supportedWidths = driver.denseVerifyMaxPairRows >= 8 ? [2, 4] : [2]
        Self.seedPackedSpeculativeRegime(driver: driver, widths: supportedWidths, stochastic: false)
        let unified = try QWEngine(
            engine: DenseModule(engine: driver), descriptor: driver.geometry.descriptor, plan: driver.plan
        )
        let scheduler = unified.batchScheduler

        for waveSize in supportedWidths {
            let beforeProp = driver.mtpDraftProposals
            let reqs = (0..<waveSize).map { i in
                QWGenerationRequest(
                    prompt: prompts[i], maxNew: 6, sampling: .greedy,
                    usePrefixCache: true, speculative: exactSpec
                )
            }
            let res = try runConcurrentWave(scheduler: scheduler, requests: reqs)
            XCTAssertNotNil(
                driver.standardState?.packedSpecScratch,
                "B=\(waveSize) sparse LSA must execute packed speculative (not round-robin)"
            )
            XCTAssertGreaterThanOrEqual(scheduler.peakCoalescedWaveSize, waveSize)
            XCTAssertGreaterThan(driver.mtpDraftProposals, beforeProp, "B=\(waveSize) sparse LSA must run packed spec")
            for i in 0..<waveSize {
                let toks = try XCTUnwrap(res[i]).tokens
                XCTAssertEqual(toks.count, 6)
                XCTAssertEqual(toks, serialOutputs[i], "B=\(waveSize) sparse LSA slot \(i) parity mismatch")
            }
        }
        XCTAssertEqual(scheduler.inFlightRequests, 0)
        XCTAssertEqual(driver.freeSlots.count, driver.maxBatchSlots)
    }

    func testPackedSpeculativeBatchHighDraftCountSharedPrefixChunking() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.isMetal4TensorCapable == true,
            "High-draft packed shared-prefix chunking test requires bare-metal Metal 4 GPU"
        )
        let rootDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qw-packed-spec-d15-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: rootDir) }
        try QWDriverBatchSchedulerTests.buildSyntheticHybridPack(at: rootDir, includeMTP: false)

        let driver = try QWEngineDriver(
            packPath: rootDir.path, maxTokens: 2048, ropeRows: 2048,
            kvMode: .q4, mtpDrafts: 15, mtpDraftStrategy: "ngram",
            prefillChunkSize: 32, maxConcurrentSessions: 2
        )
        Self.seedPackedSpeculativeRegime(driver: driver, widths: [2], stochastic: false)
        let base0 = [1, 10, 20, 30, 40, 50, 60, 70]
        let probe0 = try driver.generate(
            request: QWGenerationRequest(prompt: base0, maxNew: 1, sampling: .greedy), onToken: nil
        )
        // Repeat a 20-token motif so slot 0 drafts >= 10 tokens (rCount > sharedPrefixRows=8) at pos < 128.
        let tail0 = [probe0.tokens[0], 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93]
        let prompt0 = base0 + tail0 + base0
        let prompt1 = [2, 15, 25, 35, 45, 55, 65, 75]
        let spec = QWSpeculativeParameters(enabled: true, mtpDrafts: 15, mtpBackend: "standard", mtpRelaxedMargin: 0.0)
        let serial0 = try driver.generate(
            request: QWGenerationRequest(prompt: prompt0, maxNew: 16, sampling: .greedy, speculative: spec),
            onToken: nil
        ).tokens
        let serial1 = try driver.generate(
            request: QWGenerationRequest(prompt: prompt1, maxNew: 2, sampling: .greedy, speculative: spec),
            onToken: nil
        ).tokens
        Self.seedPackedSpeculativeRegime(driver: driver, widths: [2], stochastic: false)

        let unified = try QWEngine(engine: DenseModule(engine: driver), descriptor: driver.geometry.descriptor, plan: driver.plan)
        let beforeProp = driver.mtpDraftProposals
        let res = try runConcurrentWave(
            scheduler: unified.batchScheduler,
            requests: [
                QWGenerationRequest(prompt: prompt0, maxNew: 16, sampling: .greedy, speculative: spec),
                QWGenerationRequest(prompt: prompt1, maxNew: 2, sampling: .greedy, speculative: spec),
            ]
        )
        XCTAssertNotNil(driver.standardState?.packedSpecScratch, "B=2 d=15 must execute packed speculative")
        XCTAssertGreaterThan(driver.mtpDraftProposals, beforeProp, "B=2 d=15 must run packed spec")
        XCTAssertEqual(try XCTUnwrap(res[0]?.tokens), serial0, "slot 0 rCount>8 shared-prefix chunking drifted")
        XCTAssertEqual(try XCTUnwrap(res[1]?.tokens), serial1, "slot 1 drifted")
    }

    func testPackedSpeculativeBatchPlainSandwichAndMoEParity() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.isMetal4TensorCapable == true,
            "Sandwich & MoE packed speculative test requires bare-metal Metal 4 GPU"
        )
        try verifyPlainSandwichPackedSpecParity()
        try verifyResidentMoEPackedSpecParity()
    }

    private func verifyPlainSandwichPackedSpecParity() throws {
        let rootDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qw-packed-sandwich-\(UUID().uuidString)")
        defer {
            if FileManager.default.fileExists(atPath: rootDir.path) {
                try? FileManager.default.removeItem(at: rootDir)
            }
        }
        try Self.buildSyntheticPlainSandwichPack(at: rootDir)
        let driver = try QWEngineDriver(
            packPath: rootDir.path, maxTokens: 2048, ropeRows: 1024,
            kvMode: .f16, mtpDrafts: 4, mtpDraftStrategy: "ngram",
            prefillChunkSize: 32, maxConcurrentSessions: 4
        )
        Self.seedPackedSpeculativeRegime(driver: driver, widths: [4], stochastic: false)
        XCTAssertTrue(driver.geometry.useSandwichNorm)
        XCTAssertFalse(driver.hasSandwichGatedNorm)
        let basePrompts: [[Int]] = [
            [1, 10, 20, 30, 40, 50, 60, 70],
            [2, 15, 25, 35, 45, 55, 65, 75],
            [3, 12, 22, 32, 42, 52, 62, 72],
            [4, 18, 28, 38, 48, 58, 68, 78],
        ]
        let pldSpec = QWSpeculativeParameters(enabled: true, mtpDrafts: 4, mtpBackend: "standard", mtpRelaxedMargin: 0.0)
        // Embed an exact 8-token repeated motif including the predicted first token so PLD triggers on step 1.
        let seededPrompts = try basePrompts.map { p -> [Int] in
            let r = try driver.generate(
                request: QWGenerationRequest(prompt: p, maxNew: 1, sampling: .greedy), onToken: nil
            )
            return p + [r.tokens[0], 91, 92, 93, 94] + p
        }
        let serialOutputs = try collectSerialOutputs(driver: driver, prompts: seededPrompts, maxNew: 8, spec: pldSpec)
        Self.seedPackedSpeculativeRegime(driver: driver, widths: [4], stochastic: false)
        let unified = try QWEngine(engine: DenseModule(engine: driver), descriptor: driver.geometry.descriptor, plan: driver.plan)
        let beforeProp = driver.mtpDraftProposals
        let b4 = try runConcurrentWave(
            scheduler: unified.batchScheduler,
            requests: seededPrompts.map {
                QWGenerationRequest(prompt: $0, maxNew: 8, sampling: .greedy, speculative: pldSpec)
            }
        )
        XCTAssertNotNil(driver.standardState?.packedSpecScratch, "plain sandwich B=4 must execute packed speculative")
        XCTAssertGreaterThan(driver.mtpDraftProposals, beforeProp, "plain sandwich B=4 must run packed spec")
        for i in 0..<4 {
            XCTAssertEqual(try XCTUnwrap(b4[i]?.tokens), serialOutputs[i], "plain sandwich slot \(i) mismatch")
        }
    }

    private func verifyResidentMoEPackedSpecParity() throws {
        let rootDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qw-packed-moe-\(UUID().uuidString)")
        defer {
            if FileManager.default.fileExists(atPath: rootDir.path) {
                try? FileManager.default.removeItem(at: rootDir)
            }
        }
        try Self.buildSyntheticResidentMoEPack(at: rootDir)
        let driver = try QWEngineDriver(
            packPath: rootDir.path, maxTokens: 2048, ropeRows: 512,
            kvMode: .q4, mtpDrafts: 4, mtpDraftStrategy: "ngram",
            prefillChunkSize: 32, maxConcurrentSessions: 4
        )
        Self.seedPackedSpeculativeRegime(driver: driver, widths: [4], stochastic: false)
        XCTAssertEqual(driver.geometry.numExperts, 32)
        let basePrompts: [[Int]] = [
            [1, 11, 21, 31, 41, 51, 61, 71],
            [2, 14, 24, 34, 44, 54, 64, 74],
            [3, 17, 27, 37, 47, 57, 67, 77],
            [4, 19, 29, 39, 49, 59, 69, 79],
        ]
        let pldSpec = QWSpeculativeParameters(enabled: true, mtpDrafts: 4, mtpBackend: "standard", mtpRelaxedMargin: 0.0)
        // Embed an exact 8-token repeated motif so MoE PLD (minMatch=6) triggers deterministic drafts.
        let seededPrompts = try basePrompts.map { p -> [Int] in
            let r = try driver.generate(
                request: QWGenerationRequest(prompt: p, maxNew: 1, sampling: .greedy), onToken: nil
            )
            let tok = r.tokens[0]
            return p + [tok, 91, 92, 93, 94] + p
        }
        let serialOutputs = try collectSerialOutputs(driver: driver, prompts: seededPrompts, maxNew: 8, spec: pldSpec)
        Self.seedPackedSpeculativeRegime(driver: driver, widths: [4], stochastic: false)
        let unified = try QWEngine(engine: DenseModule(engine: driver), descriptor: driver.geometry.descriptor, plan: driver.plan)
        let beforeProp = driver.mtpDraftProposals
        let b4 = try runConcurrentWave(
            scheduler: unified.batchScheduler,
            requests: seededPrompts.map {
                QWGenerationRequest(prompt: $0, maxNew: 8, sampling: .greedy, speculative: pldSpec)
            }
        )
        XCTAssertNotNil(driver.standardState?.packedSpecScratch, "resident MoE B=4 must execute packed speculative")
        XCTAssertGreaterThan(driver.mtpDraftProposals, beforeProp, "resident MoE B=4 must run packed spec")
        for i in 0..<4 {
            XCTAssertEqual(try XCTUnwrap(b4[i]?.tokens), serialOutputs[i], "resident MoE slot \(i) mismatch")
        }
    }

    private static func buildSyntheticPlainSandwichPack(at rootDir: URL) throws {
        let h = 256, v = 256, inter = 256, qHeads = 4, kvHeads = 2, headDim = 64
        let cfgJSON = """
        {
          "architectures": ["MuseGlimmerForCausalLM"],
          "model_type": "muse_glimmer",
          "vocab_size": \(v),
          "hidden_size": \(h),
          "intermediate_size": \(inter),
          "num_hidden_layers": 2,
          "num_attention_heads": \(qHeads),
          "num_key_value_heads": \(kvHeads),
          "head_dim": \(headDim),
          "sliding_window": 128,
          "layer_types": ["sliding_attention", "full_attention"],
          "layer_rope_theta": [10000.0, 0.0],
          "max_position_embeddings": 1024,
          "rms_norm_eps": 1e-6,
          "rope_theta": 10000.0,
          "final_logit_softcapping": 20.0,
          "output_multiplier": 0.25,
          "tie_word_embeddings": false,
          "bos_token_id": 1,
          "eos_token_id": 2
        }
        """.data(using: .utf8)!
        let desc = try QWModelDescriptor.decode(configJSON: cfgJSON)
        let g = QWModelGeometry(descriptor: desc)
        let mf = try SyntheticPackFixtures.writeAssets(at: rootDir, configJSON: cfgJSON)
        var planes: [(String, SyntheticPackFixtures.PlaneSpec)] = [
            ("model.embed_tokens.weight", .bf16(shape: [v, h], values: SyntheticPackFixtures.detVec(v * h, seedInit: 11, amp: 0.25))),
            ("model.norm.weight", .bf16(shape: [h], values: SyntheticPackFixtures.detVec(h, seedInit: 12, amp: 0.05, offset: 1.0))),
            ("lm_head.weight", .hq4(n: v, k: h, seed: 13, scale: 0.02)),
        ]
        for l in 0..<2 {
            let b = "model.layers.\(l)."
            let s = UInt32(100 + l * 40)
            planes.append((b + "input_layernorm.weight", .bf16(shape: [h], values: SyntheticPackFixtures.detVec(h, seedInit: s + 1, amp: 0.05, offset: 1.0))))
            planes.append((b + "post_attention_layernorm.weight", .bf16(shape: [h], values: SyntheticPackFixtures.detVec(h, seedInit: s + 2, amp: 0.05, offset: 1.0))))
            planes.append((b + "pre_feedforward_layernorm.weight", .bf16(shape: [h], values: SyntheticPackFixtures.detVec(h, seedInit: s + 3, amp: 0.05, offset: 1.0))))
            planes.append((b + "post_feedforward_layernorm.weight", .bf16(shape: [h], values: SyntheticPackFixtures.detVec(h, seedInit: s + 4, amp: 0.05, offset: 1.0))))
            planes.append((b + "self_attn.q_proj.weight", .hq4(n: g.qProjOut, k: h, seed: s + 5, scale: 0.01)))
            planes.append((b + "self_attn.k_proj.weight", .hq4(n: g.kvChannels, k: h, seed: s + 6, scale: 0.01)))
            planes.append((b + "self_attn.v_proj.weight", .hq4(n: g.kvChannels, k: h, seed: s + 7, scale: 0.01)))
            planes.append((b + "self_attn.o_proj.weight", .hq4(n: h, k: g.qHeads * g.headDim, seed: s + 8, scale: 0.01)))
            planes.append((b + "self_attn.q_norm.weight", .bf16(shape: [headDim], values: [Float](repeating: 1.0, count: headDim))))
            planes.append((b + "self_attn.k_norm.weight", .bf16(shape: [headDim], values: [Float](repeating: 1.0, count: headDim))))
            planes.append((b + "mlp.gate_proj.weight", .hq4(n: inter, k: h, seed: s + 9, scale: 0.01)))
            planes.append((b + "mlp.up_proj.weight", .hq4(n: inter, k: h, seed: s + 10, scale: 0.01)))
            planes.append((b + "mlp.down_proj.weight", .hq4(n: h, k: inter, seed: s + 11, scale: 0.01)))
        }
        try SyntheticPackFixtures.writeQWP1(
            at: rootDir,
            provenance: [
                "model_id": "muse_glimmer", "geometry_digest": desc.geometryDigestV2Hex,
                "source": "synthetic-packed-sandwich", "sha256_source": "synthetic",
                "quant_recorded": "q4g", "assets_dir": "assets",
                "assets_manifest_sha256": SyntheticPackFixtures.sha256Hex(mf),
            ],
            planes: planes
        )
    }

    private static func buildSyntheticResidentMoEPack(at rootDir: URL) throws {
        let h = 256, v = 256, moeInter = 64, qHeads = 8, kvHeads = 2, headDim = 32, experts = 32, topK = 4
        let cfgJSON = """
        {
          "model_type": "qwen3_moe",
          "vocab_size": \(v),
          "hidden_size": \(h),
          "intermediate_size": \(moeInter),
          "moe_intermediate_size": \(moeInter),
          "num_experts": \(experts),
          "num_experts_per_tok": \(topK),
          "norm_topk_prob": true,
          "num_hidden_layers": 2,
          "num_attention_heads": \(qHeads),
          "num_key_value_heads": \(kvHeads),
          "head_dim": \(headDim),
          "max_position_embeddings": 512,
          "rms_norm_eps": 1e-6,
          "rope_theta": 500000.0,
          "tie_word_embeddings": false,
          "bos_token_id": 1,
          "eos_token_id": 2
        }
        """.data(using: .utf8)!
        let desc = try QWModelDescriptor.decode(configJSON: cfgJSON)
        let g = QWModelGeometry(descriptor: desc)
        let mf = try SyntheticPackFixtures.writeAssets(at: rootDir, configJSON: cfgJSON)
        var planes: [(String, SyntheticPackFixtures.PlaneSpec)] = [
            ("model.embed_tokens.weight", .bf16(shape: [v, h], values: SyntheticPackFixtures.detVec(v * h, seedInit: 11, amp: 0.25))),
            ("model.norm.weight", .bf16(shape: [h], values: SyntheticPackFixtures.detVec(h, seedInit: 12, amp: 0.05, offset: 1.0))),
            ("lm_head.weight", .hq4(n: v, k: h, seed: 13, scale: 0.02)),
        ]
        for l in 0..<2 {
            let b = "model.layers.\(l)."
            let s = UInt32(200 + l * 40)
            planes.append((b + "input_layernorm.weight", .bf16(shape: [h], values: SyntheticPackFixtures.detVec(h, seedInit: s + 1, amp: 0.05, offset: 1.0))))
            planes.append((b + "post_attention_layernorm.weight", .bf16(shape: [h], values: SyntheticPackFixtures.detVec(h, seedInit: s + 2, amp: 0.05, offset: 1.0))))
            planes.append((b + "self_attn.q_proj.weight", .hq4(n: g.qProjOut, k: h, seed: s + 3, scale: 0.01)))
            planes.append((b + "self_attn.k_proj.weight", .hq4(n: kvHeads * headDim, k: h, seed: s + 4, scale: 0.01)))
            planes.append((b + "self_attn.v_proj.weight", .hq4(n: kvHeads * headDim, k: h, seed: s + 5, scale: 0.01)))
            planes.append((b + "self_attn.o_proj.weight", .hq4(n: h, k: qHeads * headDim, seed: s + 6, scale: 0.01)))
            planes.append((b + "self_attn.q_norm.weight", .bf16(shape: [headDim], values: [Float](repeating: 1.0, count: headDim))))
            planes.append((b + "self_attn.k_norm.weight", .bf16(shape: [headDim], values: [Float](repeating: 1.0, count: headDim))))
            planes.append((b + "mlp.gate.weight", .f32(shape: [experts, h], values: SyntheticPackFixtures.detVec(experts * h, seedInit: s + 7, amp: 0.1))))
            planes.append((b + "mlp.experts.gate_up_proj", .hq4(n: experts * 2 * moeInter, k: h, seed: s + 8, scale: 0.01)))
            planes.append((b + "mlp.experts.down_proj", .hq4(n: experts * h, k: moeInter, seed: s + 9, scale: 0.01)))
        }
        try SyntheticPackFixtures.writeQWP1(
            at: rootDir,
            provenance: [
                "model_id": "qwen3_moe", "geometry_digest": desc.geometryDigestV2Hex,
                "source": "synthetic-packed-moe", "sha256_source": "synthetic",
                "quant_recorded": "q4g", "assets_dir": "assets",
                "assets_manifest_sha256": SyntheticPackFixtures.sha256Hex(mf),
            ],
            planes: planes
        )
    }

    private static func seedPackedSpeculativeRegime(
        driver: QWEngineDriver, widths: [Int], stochastic: Bool
    ) {
        let sel = driver.sharedBatchModeSelector()
        let rowBudget = min(16, driver.denseVerifyMaxPairRows)
        // Override fast 2-layer solo timings recorded during serial baselines so packed wins clearly over round-robin.
        for _ in 0..<12 {
            sel.observeSingleSpecStep(
                isStochastic: stochastic, roundMs: 120.0,
                accepted: 1, proposed: max(1, driver.mtpDrafts)
            )
        }
        for w in widths {
            let slotIDs = Array(0..<w)
            let maxDrafts = Array(repeating: driver.mtpDrafts, count: w)
            let alloc = sel.allocatePackedDrafts(
                slotIDs: slotIDs, slotMaxDrafts: maxDrafts, rowBudget: rowBudget, isStochastic: stochastic
            )
            let totalD = max(w, alloc.reduce(0, +))
            let obs = (0..<w).map { i in
                QWBatchSlotSpecObservation(slotID: i, accepted: max(1, alloc[i]), proposed: max(1, alloc[i]))
            }
            sel.observeBatchStep(rows: w, isStochastic: stochastic, ms: 42.0)
            for td in Set([totalD, w, max(w, min(rowBudget - w, w * driver.mtpDrafts))]) {
                sel.observePackedStep(
                    batchSize: w, totalDrafts: td, isStochastic: stochastic,
                    ms: 24.0, slotObservations: obs
                )
            }
        }
    }

    private func collectSerialOutputs(
        driver: QWEngineDriver, prompts: [[Int]], maxNew: Int, spec: QWSpeculativeParameters
    ) throws -> [[Int]] {
        try prompts.map { prompt in
            let res = try driver.generate(
                request: QWGenerationRequest(prompt: prompt, maxNew: maxNew, sampling: .greedy, speculative: spec),
                onToken: nil
            )
            XCTAssertEqual(res.tokens.count, maxNew)
            return res.tokens
        }
    }

    private func runConcurrentWave(
        scheduler: QWBatchScheduler,
        requests: [QWGenerationRequest]
    ) throws -> [Int: QWGenerationResult] {
        let box = PackedWaveResultBox()
        let started = DispatchSemaphore(value: 0)
        let group = DispatchGroup()
        QWBatchAdmissionCounter.beginPreparing()
        for (idx, req) in requests.enumerated() {
            group.enter()
            DispatchQueue.global().async {
                defer { group.leave() }
                started.signal()
                do {
                    let res = try scheduler.generate(request: req)
                    box.set(idx, res)
                } catch {
                    box.setError(idx, error)
                }
            }
        }
        for _ in requests { started.wait() }
        QWBatchAdmissionCounter.endPreparing()
        group.wait()
        if let err = box.firstError() { throw err }
        return box.snapshot()
    }
}

private final class PackedWaveResultBox: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [Int: QWGenerationResult] = [:]
    private var errors: [Int: any Error] = [:]
    func set(_ index: Int, _ result: QWGenerationResult) {
        lock.withLock { storage[index] = result }
    }
    func setError(_ index: Int, _ error: any Error) {
        lock.withLock { errors[index] = error }
    }
    func firstError() -> (any Error)? {
        lock.withLock { errors.values.first }
    }
    func snapshot() -> [Int: QWGenerationResult] {
        lock.withLock { storage }
    }
}
