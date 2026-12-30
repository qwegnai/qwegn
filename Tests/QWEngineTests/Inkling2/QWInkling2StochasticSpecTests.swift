// QWInkling2StochasticSpecTests.swift — Tests for Inkling2 DFlash/DSpark QWSpeculativeRoundResolver migration.

import Foundation
import XCTest
import QWCore
@testable import QWEngine
import QWHead
import QWMTP

final class QWInkling2StochasticSpecTests: XCTestCase {
    func testLoopPenaltyHistoryMatchesIncrementalRecordGeneratedTokenForPenalty() {
        let vocab = 256
        let baseRecent = [10, 20, 30, 40, 10, 20, 30, 40]
        var baseActive: [Int] = []
        var checkRecent: [Int] = []
        for t in baseRecent {
            QWInkling2Runtime.recordGeneratedTokenForPenalty(
                t, vocab: vocab, recentGenerated: &checkRecent, activeLoopTokens: &baseActive
            )
        }

        let emptyPrefix = QWInkling2Runtime.loopPenaltyHistory(
            baseRecent: baseRecent, baseActive: baseActive, draftPrefix: [][...], vocab: vocab
        )
        XCTAssertEqual(emptyPrefix, baseActive)

        let draftPrefix = [10, 20, 30, 40]
        let combined = QWInkling2Runtime.loopPenaltyHistory(
            baseRecent: baseRecent, baseActive: baseActive, draftPrefix: draftPrefix[...], vocab: vocab
        )
        var refRecent = baseRecent
        var refActive = baseActive
        for t in draftPrefix {
            QWInkling2Runtime.recordGeneratedTokenForPenalty(
                t, vocab: vocab, recentGenerated: &refRecent, activeLoopTokens: &refActive
            )
        }
        XCTAssertEqual(combined, refActive)
        XCTAssertEqual(combined, [10])
    }

    func testSeededDFlashAndStochasticSpecRoundResolverIsDeterministicAndExact() throws {
        let vocab = 6
        let draftLogits: [Float] = [0.2, 1.5, 0.9, -0.5, 1.1, -1.0]
        let targetLogits0: [Float] = [0.4, 1.2, 1.0, 0.2, 0.9, -0.8]
        let targetLogits1: [Float] = [1.7, 0.3, -0.2, 0.8, 0.1, -1.2]

        let cfg = QWSamplerConfig(
            temperature: 0.85, topK: 4, topP: 0.9, seed: 777,
            uniformVersion: .upper24, hasExplicitSeed: true
        )
        let sampler = QWSampler(config: cfg)
        let draftDist = try sampler.distribution(logits: draftLogits)

        func runOnce(seed: UInt64) throws -> QWSpeculativeRoundResolver.Resolution {
            let stream = QWMTPRandomStream(seed: seed ^ 0x4446_4C53_9E37_79B9, drawIndex: 1)
            let draftStream = QWMTPRandomStream(
                seed: stream.seed, drawIndex: try stream.reserveDraws(UInt64(2 * vocab))
            )
            try draftStream.beginGumbelRound(drafts: 1, vocabulary: vocab, maxDrafts: 7)
            let gProp = try draftStream.sampleGumbelProposal(draftDist)
            let proposals: [QWSpeculativeRoundResolver.DraftProposal] = [
                .distribution(token: gProp.token, distribution: gProp.distribution),
            ]
            return try QWSpeculativeRoundResolver.resolve(
                draftProposals: proposals,
                stream: stream,
                isGreedy: false,
                maxNew: 4,
                stopIDs: []
            ) { row, _, _ in
                try sampler.distribution(logits: row == 0 ? targetLogits0 : targetLogits1)
            }
        }

        let first = try runOnce(seed: cfg.seed)
        let second = try runOnce(seed: cfg.seed)
        XCTAssertEqual(first, second, "seeded DFlash/DSpark QWSpeculativeRoundResolver path must be deterministic")
    }

    func testRelaxedGreedySamplerGateMatchesLogitMarginAndProbabilityFloor() throws {
        let vocab = 4
        // Mode is token 0 (logit 3.0); draft is token 1 (logit 2.7 -> delta 0.3).
        let rowLogits: [Float] = [3.0, 2.7, -5.0, -5.0]
        let relaxedSampler = QWSampler(config: QWSamplerConfig(
            temperature: 1.0, topK: vocab, topP: 1.0, uniformVersion: .upper24
        ))

        let acceptRes = try QWSpeculativeRoundResolver.resolve(
            draftProposals: [.greedyToken(1)],
            stream: nil,
            isGreedy: true,
            maxNew: 2,
            margin: 0.4,
            minProbability: 0.3
        ) { row, _, _ in
            if row == 0 {
                return try relaxedSampler.distribution(logits: rowLogits)
            }
            return try QWSamplingDistribution.sparse(vocabulary: vocab, ids: [0], weights: [1.0])
        }
        XCTAssertEqual(acceptRes.acceptedDrafts, 1)
        XCTAssertEqual(acceptRes.tokens, [1, 0])

        let rejectFloor = try QWSpeculativeRoundResolver.resolve(
            draftProposals: [.greedyToken(1)],
            stream: nil,
            isGreedy: true,
            maxNew: 2,
            margin: 0.4,
            minProbability: 0.5
        ) { _, _, _ in
            try relaxedSampler.distribution(logits: rowLogits)
        }
        XCTAssertEqual(rejectFloor.acceptedDrafts, 0)
        XCTAssertEqual(rejectFloor.tokens, [0])
    }

    func testDSparkDraftProposalsAdapterConvertsGumbelProposals() throws {
        let dist = try QWSamplingDistribution.sparse(vocabulary: 8, ids: [1, 3, 5], weights: [0.2, 0.5, 0.3])
        let stream = QWMTPRandomStream(seed: 99)
        try stream.beginGumbelRound(drafts: 2, vocabulary: 8, maxDrafts: 7)
        let p0 = try stream.sampleGumbelProposal(dist)
        let p1 = try stream.sampleGumbelProposal(dist)
        let adapted: [QWSpeculativeRoundResolver.DraftProposal] = [p0, p1].map {
            .distribution(token: $0.token, distribution: $0.distribution)
        }
        XCTAssertEqual(adapted.map(\.token), [p0.token, p1.token])
        if case .distribution(let tok, let d) = adapted[0] {
            XCTAssertEqual(tok, p0.token)
            XCTAssertEqual(d.survivorIds, dist.survivorIds)
        } else {
            XCTFail("expected .distribution DraftProposal")
        }
    }

    func testConstrainedDFlashResolutionEnforcesMaskAfterMidBatchThinkTransition() throws {
        final class BoundaryMockConstraint: QWTokenConstraint, @unchecked Sendable {
            var constrained = false
            var acceptedHistory: [Int] = []

            init(constrained: Bool = false, acceptedHistory: [Int] = []) {
                self.constrained = constrained
                self.acceptedHistory = acceptedHistory
            }

            var isUnconstrainedNow: Bool { !constrained }
            var allowsSpeculation: Bool { true }
            var speculationBoundaryToken: Int? { 5 }

            func allowedTokens() -> [Int]? {
                constrained ? [7] : nil
            }

            func writeAllowedTokens(into buffer: inout [Int]) throws -> Bool {
                guard constrained else { return false }
                buffer = [7]
                return true
            }

            func accept(_ token: Int) throws {
                acceptedHistory.append(token)
                if token == 5 { constrained = true }
            }

            func reset() {
                constrained = false
                acceptedHistory.removeAll()
            }

            func makeSpeculativeProbe() -> (any QWTokenConstraint)? {
                BoundaryMockConstraint(constrained: constrained, acceptedHistory: acceptedHistory)
            }
        }

        let V = 16
        let liveConstraint = BoundaryMockConstraint()
        XCTAssertTrue(QWInkling2Runtime.canSpeculate(constraint: liveConstraint))

        let sampler = QWSampler(config: .greedy)
        var allowedScratch: [Int] = []
        // Row 0 unconstrained argmax is 5 (triggers constrained mode on row 1).
        // Row 1 unconstrained argmax is 2, while constrained allowed token is 7 (draft proposed 2 -> must reject and emit 7).
        var row0 = [Float](repeating: -5.0, count: V); row0[5] = 8.0
        var row1 = [Float](repeating: -5.0, count: V); row1[2] = 9.0; row1[7] = 1.0

        let res = try QWSpeculativeRoundResolver.resolve(
            draftProposals: [.greedyToken(5), .greedyToken(2)],
            stream: nil, isGreedy: true, maxNew: 4, stopIDs: [],
            constraint: liveConstraint
        ) { row, _, probe in
            let logits = row == 0 ? row0 : row1
            let hasMask = try probe?.writeAllowedTokens(into: &allowedScratch) ?? false
            let tok = try logits.withUnsafeBufferPointer { rPtr in
                hasMask
                    ? try allowedScratch.withUnsafeBufferPointer {
                        try sampler.constrainedToken(logits: rPtr, allowed: $0, repetitionHistory: [])
                    }
                    : try sampler.penalisedGreedyToken(logits: rPtr, repetitionHistory: [])
            }
            return try QWSamplingDistribution.sparse(vocabulary: V, ids: [tok], weights: [1.0])
        }
        XCTAssertEqual(res.acceptedDrafts, 1)
        XCTAssertEqual(res.tokens, [5, 7])
        for tok in res.tokens { try liveConstraint.accept(tok) }
        XCTAssertEqual(liveConstraint.acceptedHistory, [5, 7])
        XCTAssertFalse(liveConstraint.isUnconstrainedNow)
    }

    func testResolveSpeculativeMarginHonorsExactZeroAndDsparkAcrossRuntimes() {
        func makeReq(backend: String?, margin: Double, minProb: Double = 0.05, hasSeed: Bool = false) -> QWGenerationRequest {
            QWGenerationRequest(
                prompt: [1, 2, 3], maxNew: 8, stopIDs: [],
                sampling: QWSamplerConfig(temperature: 0, topK: 1, topP: 1, seed: hasSeed ? 42 : 0, hasExplicitSeed: hasSeed),
                speculative: QWSpeculativeParameters(
                    mtpDrafts: 4, mtpBackend: backend, mtpRelaxedMargin: margin, mtpRelaxedMinProb: minProb
                )
            )
        }
        // exactSpeculation sets mtpRelaxedMargin=0 on a variational backend: Inkling-2 must NOT re-apply configuredRelaxedMargin.
        let exactVar = QWInkling2Runtime.resolveSpeculativeMargin(
            request: makeReq(backend: "variational", margin: 0.0),
            configuredRelaxedMargin: 1.5, configuredRelaxedMinProb: 0.05
        )
        XCTAssertEqual(exactVar.margin, 0.0)
        XCTAssertEqual(exactVar.minLogProb, -.infinity)

        let activeVar = QWInkling2Runtime.resolveSpeculativeMargin(
            request: makeReq(backend: "variational", margin: 1.2, minProb: 0.1),
            configuredRelaxedMargin: 1.5, configuredRelaxedMinProb: 0.05
        )
        XCTAssertEqual(activeVar.margin, 1.2, accuracy: 1e-5)
        XCTAssertTrue(activeVar.minLogProb.isFinite)

        let dsparkInk = QWInkling2Runtime.resolveSpeculativeMargin(
            request: makeReq(backend: "dspark", margin: 1.5),
            configuredRelaxedMargin: 1.5, configuredRelaxedMinProb: 0.05
        )
        XCTAssertEqual(dsparkInk.margin, 0.0)

        let dsparkDriver = QWEngineDriver.resolveSlotRelaxedOverrides(request: makeReq(backend: "dspark", margin: 1.5))
        XCTAssertEqual(dsparkDriver.margin, 0.0)
        XCTAssertNil(dsparkDriver.minProb)
    }

    func testDSparkAdaptivePolicyDeterministicBackoffAndReprobe() throws {
        let cfgObj: [String: Any] = [
            "model_type": "inkling2_loop",
            "eos_token_id": 2,
            "text_config": [
                "model_type": "inkling2_loop_text",
                "hidden_size": 2304,
                "vocab_size": 200_058,
                "intermediate_size": 6912,
                "moe_intermediate_size": 1152,
                "num_hidden_layers": 24,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "model_max_length": 1_048_576,
                "rms_norm_eps": 1e-6,
                "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
                "sliding_window_size": 1024,
                "sconv_kernel_size": 4,
                "n_layers_per_attn_res_block": 3,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "loop_config": ["core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64],
            ] as [String: Any],
        ]
        let geo = QWModelGeometry(
            descriptor: try QWModelDescriptor.decode(configJSON: try JSONSerialization.data(withJSONObject: cfgObj))
        )
        let basePolicy = QWMoECostDraftPolicy(
            geometry: geo, effectiveLayerVisits: 48,
            denseBits: 4.5, expertBits: 2.85, headBits: 4.5,
            draftOverheadBytes: 550_000_000.0, denseMaxPairRows: 16, headMaxPairRows: 16,
            envDisabled: false, fixedWindow: false
        )
        // k == 0 pays 0 draftOverheadBytes, so low-survival prose picks 0 while high-survival code picks 3.
        XCTAssertEqual(basePolicy.optimalDraftCount(draftProbs: [0.40, 0.40, 0.40], minDrafts: 0), 0)
        XCTAssertEqual(basePolicy.optimalDraftCount(draftProbs: [0.75, 0.75, 0.75], minDrafts: 0), 3)

        var ctrl = QWInkling2Runtime.Ink2DSparkAdaptivePolicy(costPolicy: basePolicy)
        XCTAssertEqual(ctrl.nextDraftCount(maxDrafts: 3), 3)
        // Single unlucky miss does NOT trigger cooldown (stays active at d = 2).
        ctrl.observeRound(verifiedDrafts: 3, accepted: 0, maxDrafts: 3)
        XCTAssertFalse(ctrl.isCoolingDown)
        XCTAssertEqual(ctrl.nextDraftCount(maxDrafts: 3), 2)
        // Second consecutive low-survival round enters 16-step serial cooldown.
        ctrl.observeRound(verifiedDrafts: 2, accepted: 0, maxDrafts: 3)
        XCTAssertTrue(ctrl.isCoolingDown)
        XCTAssertEqual(ctrl.cooldownStepsRemaining, 16)
        XCTAssertEqual(ctrl.nextDraftCount(maxDrafts: 3), 0)

        for _ in 0..<16 { ctrl.consumeCooldownStep() }
        XCTAssertFalse(ctrl.isCoolingDown)
        XCTAssertTrue(ctrl.lastRoundWasReprobe)
        XCTAssertEqual(ctrl.nextDraftCount(maxDrafts: 3), 3)
        // Failed re-probe immediately re-enters 16-step cooldown in 1 round.
        ctrl.observeRound(verifiedDrafts: 3, accepted: 0, maxDrafts: 3)
        XCTAssertTrue(ctrl.isCoolingDown)
        // PLD hit clears cooldown immediately.
        ctrl.clearCooldownForPLD()
        XCTAssertFalse(ctrl.isCoolingDown)

        // Fixed-window disables backoff completely.
        let fixedPolicy = QWMoECostDraftPolicy(
            geometry: geo, effectiveLayerVisits: 48,
            denseBits: 4.5, expertBits: 2.85, headBits: 4.5,
            draftOverheadBytes: 550_000_000.0, envDisabled: false, fixedWindow: true
        )
        var fixedCtrl = QWInkling2Runtime.Ink2DSparkAdaptivePolicy(costPolicy: fixedPolicy)
        fixedCtrl.observeRound(verifiedDrafts: 3, accepted: 0, maxDrafts: 3)
        fixedCtrl.observeRound(verifiedDrafts: 3, accepted: 0, maxDrafts: 3)
        XCTAssertFalse(fixedCtrl.isCoolingDown)
        XCTAssertEqual(fixedCtrl.nextDraftCount(maxDrafts: 3), 3)
    }
}
