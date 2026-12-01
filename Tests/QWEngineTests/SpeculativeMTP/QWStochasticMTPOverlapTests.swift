// QWStochasticMTPOverlapTests.swift — Async T>0 overlap, rep-penalty fallback, sparse-MoE cap, and prefix-retain tests.

import CryptoKit
import Foundation
import Metal
import XCTest
import QWAlloc
import QWCore
import QWHAL
import QWHead
import QWMTP
@testable import QWEngine

final class QWStochasticMTPOverlapTests: XCTestCase {
    private final class BoundedConstraint: QWTokenConstraint, @unchecked Sendable {
        private static let allowedPerStep: [[Int]] = [
            [10, 11], [20, 21, 22], [30], [40, 41], [50], [60, 61, 62], [70], [80, 81],
        ]
        private(set) var step: Int

        init(step: Int = 0) { self.step = step }
        var allowsSpeculation: Bool { QWConstrainedSpeculationGate.isEnabled }
        var isUnconstrainedNow: Bool { step >= Self.allowedPerStep.count }
        var speculationBoundaryToken: Int? { nil }
        func makeSpeculativeProbe() -> (any QWTokenConstraint)? { BoundedConstraint(step: step) }
        func proposeCanonicalDrafts(maxCount: Int) -> [Int] {
            guard QWConstrainedSpeculationGate.isEnabled, maxCount > 0 else { return [] }
            var out: [Int] = []
            var idx = step
            while out.count < maxCount, idx < Self.allowedPerStep.count {
                out.append(Self.allowedPerStep[idx][0])
                idx += 1
            }
            return out
        }
        func allowedTokens() throws -> [Int]? {
            step < Self.allowedPerStep.count ? Self.allowedPerStep[step] : nil
        }
        func accept(_ token: Int) throws {
            guard step < Self.allowedPerStep.count else { return }
            guard Self.allowedPerStep[step].contains(token) else {
                throw QWTokenConstraintError.rejectedToken(token)
            }
            step += 1
        }
    }

    func testSparseMoENeuralDepthCapMatchesAcrossGreedyAndStochasticModes() {
        for isStochastic in [false, true] {
            XCTAssertEqual(
                QWAdaptiveDraftPolicy.neuralDepthCap(
                    isStochastic: isStochastic, stageProfiling: false, hasDeviceEmbedding: true, numExperts: 288
                ),
                1
            )
            XCTAssertNil(
                QWAdaptiveDraftPolicy.neuralDepthCap(
                    isStochastic: isStochastic, stageProfiling: false, hasDeviceEmbedding: true, numExperts: 0
                )
            )
            XCTAssertEqual(
                QWAdaptiveDraftPolicy.neuralDepthCap(
                    isStochastic: isStochastic, stageProfiling: false, hasDeviceEmbedding: false, numExperts: 0
                ),
                1
            )
            XCTAssertNil(
                QWAdaptiveDraftPolicy.neuralDepthCap(
                    isStochastic: isStochastic, stageProfiling: true, hasDeviceEmbedding: true, numExperts: 288
                )
            )
        }
    }

    func testStochasticOverlapRepetitionFallbackConstrainedAndGreedyUntouched() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.isMetal4TensorCapable == true,
            "Stochastic MTP GPU overlap tests require bare-metal Apple Silicon GPU"
        )
        let rootDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qw-stoch-mtp-overlap-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: rootDir) }
        try Self.buildSyntheticNextNPack(at: rootDir)

        let prompt = [1, 10, 20, 30, 40, 50, 60, 10, 20, 30, 40]
        let maxNew = 12
        let driver = try QWEngineDriver(
            packPath: rootDir.path, maxTokens: 512, ropeRows: 2048,
            kvMode: .q4, mtpDrafts: 3, mtpAdaptiveDepth: false,
            mtpDraftStrategy: "hybrid", mtpQuadraticSeeding: true, prefillChunkSize: 32
        )
        try driver.configurePrefixCache(byteLimit: 64 << 20, entryLimit: 8)

        // 1. T = 0 untouched greedy parity vs serial baseline.
        let baseDriver = try QWEngineDriver(
            packPath: rootDir.path, maxTokens: 512, ropeRows: 2048,
            kvMode: .q4, mtpDrafts: 0, prefillChunkSize: 32
        )
        let baseSession = try baseDriver.makeSession(promptTokens: prompt.count)
        let greedyBase = try baseDriver.generate(session: baseSession, prompt: prompt, maxNew: maxNew)
        baseDriver.finishSession(baseSession)

        let greedySpecSession = try driver.makeSession(promptTokens: prompt.count)
        let greedySpec = try driver.generateExperimentalGreedy(session: greedySpecSession, prompt: prompt, maxNew: maxNew)
        driver.finishSession(greedySpecSession)
        XCTAssertEqual(greedySpec, greedyBase)

        // 2. T > 0 async GPU LC + drain:false overlap: deterministic replay, early abort, and cached multi-turn.
        let lcConfig = QWSamplerConfig(
            QWSamplingParameters(temperature: 0.8, topP: 0.9, topK: 8, repetitionPenalty: 1.0, seed: 42),
            vocabulary: 256
        )
        let lcS1 = try driver.makeStochasticSession(promptTokens: prompt.count, config: lcConfig)
        let lcOut1 = try driver.generateExperimentalStochastic(session: lcS1, prompt: prompt, maxNew: maxNew, speculative: true)
        driver.finishSession(lcS1)

        let lcS2 = try driver.makeStochasticSession(promptTokens: prompt.count, config: lcConfig)
        let lcOut2 = try driver.generateExperimentalStochastic(session: lcS2, prompt: prompt, maxNew: maxNew, speculative: true)
        driver.finishSession(lcS2)
        XCTAssertEqual(lcOut1.count, maxNew)
        XCTAssertEqual(lcOut1, lcOut2, "async GPU stochastic LC speculative output must be seed-deterministic")

        let abortS = try driver.makeStochasticSession(promptTokens: prompt.count, config: lcConfig)
        var streamed = 0
        let aborted = try driver.generateExperimentalStochastic(
            session: abortS, prompt: prompt, maxNew: maxNew, speculative: true
        ) { _ in
            streamed += 1
            return streamed < 4
        }
        driver.finishSession(abortS)
        XCTAssertLessThanOrEqual(aborted.count, maxNew)
        XCTAssertGreaterThanOrEqual(aborted.count, 4)

        let unseededLC = QWSamplerConfig(
            QWSamplingParameters(temperature: 0.8, topP: 0.9, topK: 8, repetitionPenalty: 1.0, seed: -1),
            vocabulary: 256
        )
        let cachedTurn1 = try driver.generate(
            request: QWGenerationRequest(
                prompt: prompt, maxNew: 6, sampling: unseededLC,
                usePrefixCache: true,
                speculative: QWSpeculativeParameters(enabled: true, mtpDrafts: 3)
            ),
            onToken: nil
        )
        let cachedTurn2 = try driver.generate(
            request: QWGenerationRequest(
                prompt: prompt + [15, 25], maxNew: 6, sampling: unseededLC,
                usePrefixCache: true,
                speculative: QWSpeculativeParameters(enabled: true, mtpDrafts: 3)
            ),
            onToken: nil
        )
        XCTAssertEqual(cachedTurn1.tokens.count, 6)
        XCTAssertEqual(cachedTurn2.tokens.count, 6)

        // 3. repetitionPenalty > 1.0 CPU fallback parity (T = 0 rep=1.25 through stochastic pipeline).
        let repDetConfig = QWSamplerConfig(
            QWSamplingParameters(temperature: 0.0, topP: 1.0, topK: 1, repetitionPenalty: 1.25, seed: 7),
            vocabulary: 256
        )
        let repSerialS = try driver.makeStochasticSession(promptTokens: prompt.count, config: repDetConfig)
        let repSerial = try driver.generateExperimentalStochastic(session: repSerialS, prompt: prompt, maxNew: maxNew, speculative: false)
        driver.finishSession(repSerialS)

        let repSpecS = try driver.makeStochasticSession(promptTokens: prompt.count, config: repDetConfig)
        let repSpec = try driver.generateExperimentalStochastic(session: repSpecS, prompt: prompt, maxNew: maxNew, speculative: true)
        driver.finishSession(repSpecS)
        XCTAssertEqual(repSpec, repSerial, "repetitionPenalty > 1.0 lazy CPU resolver fallback must match serial")

        // 4. Constrained T > 0 (rep == 1.0) zero-escape through lazy CPU resolver guardrail.
        let constrainedRes = try driver.generate(
            request: QWGenerationRequest(
                prompt: prompt, maxNew: 8,
                sampling: lcConfig,
                speculative: QWSpeculativeParameters(enabled: true, mtpDrafts: 3, mtpBackend: "standard"),
                constraint: BoundedConstraint()
            ),
            onToken: nil
        )
        let verifier = BoundedConstraint()
        for tok in constrainedRes.tokens {
            XCTAssertNoThrow(try verifier.accept(tok))
        }
    }

    private static func buildSyntheticNextNPack(at rootDir: URL) throws {
        try SyntheticPackFixtures.buildSyntheticNextNPack(
            at: rootDir, maxPos: 2048, includeMTP: true, sourceTag: "synthetic-stoch-mtp"
        )
    }
}
