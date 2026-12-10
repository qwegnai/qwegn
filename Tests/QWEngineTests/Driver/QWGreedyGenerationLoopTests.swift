import XCTest
import Metal
import QWCore
@testable import QWEngine

final class QWGreedyGenerationLoopTests: XCTestCase {
    func testBudgetsAndCommittedBatchAccounting() throws {
        for budget in 0...8 {
            var next = 11, budgets: [Int] = []
            let output = try QWGreedyGenerationLoop.run(vocab: QWTestGeometry.g27.vocab, 
                first: 10, maxNew: budget, stopIDs: [], onToken: nil,
                ordinary: { _ in XCTFail("unexpected ordinary path"); return 0 },
                committedRound: { remaining in
                    budgets.append(remaining)
                    let count = min(3, remaining)
                    let tokens = Array(next..<(next + count))
                    next += count
                    return QWGreedyRoundDecision(acceptedDrafts: 2, tokens: tokens, stopped: false)
                })
            XCTAssertEqual(output.tokens, Array(10..<(10 + budget)))
            XCTAssertEqual(output.stepMs.count, output.stepTokenCounts.count)
            XCTAssertEqual(output.stepTokenCounts.reduce(0, +), max(0, budget - 1))
            XCTAssertTrue(output.stepMs.allSatisfy { $0 >= 0 && $0.isFinite })
            XCTAssertEqual(budgets.first, budget > 1 ? budget - 1 : nil)
        }
    }

    func testSpeculativeCallbacksDeliverOnlyCommittedBatches() throws {
        for cancelAfter in 1...7 {
            var delivered: [Int] = [], committed: [Int] = [], rounds = 0
            let result = try QWGreedyGenerationLoop.run(vocab: QWTestGeometry.g27.vocab, 
                first: 10, maxNew: 7, stopIDs: [],
                onToken: { token in
                    if token != 10 { XCTAssertTrue(committed.contains(token), "callback ran before round commit") }
                    delivered.append(token)
                    return delivered.count < cancelAfter
                },
                ordinary: { _ in XCTFail("speculative callbacks must not use ordinary decode"); return 0 },
                committedRound: { _ in
                    rounds += 1
                    let start = 11 + (rounds - 1) * 3
                    let tokens = Array(start..<min(start + 3, 17))
                    committed.append(contentsOf: tokens)
                    return QWGreedyRoundDecision(acceptedDrafts: 2, tokens: tokens, stopped: false)
                },
                streamsCommittedRounds: true)
            XCTAssertEqual(result.tokens, delivered)
            let expectedCount: Int
            if cancelAfter == 1 {
                expectedCount = 1
            } else {
                expectedCount = min(7, 1 + ((cancelAfter - 2) / 3 + 1) * 3)
            }
            XCTAssertEqual(delivered.count, expectedCount)
            XCTAssertEqual(rounds, max(0, (expectedCount - 1 + 2) / 3))
            XCTAssertEqual(result.stepTokenCounts.reduce(0, +), expectedCount - 1)
        }
    }

    func testOrdinaryCallbackStillUsesOrdinaryDecodeByDefault() throws {
        var delivered: [Int] = [], consumed: [Int] = []
        let result = try QWGreedyGenerationLoop.run(vocab: QWTestGeometry.g27.vocab, 
            first: 10, maxNew: 5, stopIDs: [],
            onToken: { token in delivered.append(token); return delivered.count < 3 },
            ordinary: { token in consumed.append(token); return token + 1 },
            committedRound: { _ in XCTFail("committed rounds require explicit streaming opt-in"); throw Probe.failure })
        XCTAssertEqual(result.tokens, [10, 11, 12])
        XCTAssertEqual(delivered, result.tokens)
        XCTAssertEqual(consumed, [10, 11])
    }

    private enum Probe: Error { case failure }

    func testEmptyStoppedRoundPreservesEmittedPrefix() throws {
        var rounds = 0, stoppedToken: Int?
        let result = try QWGreedyGenerationLoop.run(vocab: QWTestGeometry.g27.vocab, 
            first: 10, maxNew: 7, stopIDs: [11], onToken: nil,
            ordinary: { _ in XCTFail("unexpected ordinary path"); return 0 },
            committedRound: { remaining in
                rounds += 1
                XCTAssertEqual(remaining, 6)
                return try QWGreedyRoundDecision.make(geometry: QWTestGeometry.g27, 
                    drafts: [11, 12], targetTokens: [11, 12, 13], maxNew: remaining, stopIDs: [11])
            },
            onStopToken: { stoppedToken = $0 })
        XCTAssertEqual(result.tokens, [10])
        XCTAssertEqual(result.stepTokenCounts, [0])
        XCTAssertEqual(result.stepMs.count, 1)
        XCTAssertEqual(rounds, 1)
        XCTAssertEqual(stoppedToken, 11)
    }

    func testFailureIsNotReturnedAsSuccessfulPartialOutput() throws {
        var rounds = 0
        XCTAssertThrowsError(try QWGreedyGenerationLoop.run(vocab: QWTestGeometry.g27.vocab, 
            first: 10, maxNew: 8, stopIDs: [], onToken: nil, ordinary: { $0 + 1 },
            committedRound: { _ in
                rounds += 1
                if rounds == 2 { throw Probe.failure }
                return QWGreedyRoundDecision(acceptedDrafts: 1, tokens: [11, 12], stopped: false)
            }))
        XCTAssertEqual(rounds, 2)
    }

    func testStopAndMalformedRoundRefusal() throws {
        let empty = try QWGreedyGenerationLoop.run(vocab: QWTestGeometry.g27.vocab, first: 10, maxNew: 3, stopIDs: [10], onToken: nil,
                                                   ordinary: { _ in XCTFail(); return 0 }, committedRound: nil)
        XCTAssertTrue(empty.tokens.isEmpty)
        let stopped = try QWGreedyGenerationLoop.run(vocab: QWTestGeometry.g27.vocab, 
            first: 10, maxNew: 8, stopIDs: [13], onToken: nil, ordinary: { $0 + 1 },
            committedRound: { _ in
                QWGreedyRoundDecision(acceptedDrafts: 2, tokens: [11, 12], stopped: true, stoppedToken: 13)
            })
        XCTAssertEqual(stopped.tokens, [10, 11, 12])
        XCTAssertEqual(stopped.stepTokenCounts, [2])
        for decision in [
            QWGreedyRoundDecision(acceptedDrafts: 0, tokens: [], stopped: false),
            QWGreedyRoundDecision(acceptedDrafts: 0, tokens: [13], stopped: true, stoppedToken: 13),
            QWGreedyRoundDecision(acceptedDrafts: 2, tokens: [11, 12, 14], stopped: false),
            QWGreedyRoundDecision(acceptedDrafts: 0, tokens: [-1], stopped: false)
        ] {
            XCTAssertThrowsError(try QWGreedyGenerationLoop.run(vocab: QWTestGeometry.g27.vocab, 
                first: 10, maxNew: 3, stopIDs: [13], onToken: nil, ordinary: { $0 + 1 },
                committedRound: { _ in decision }))
        }
    }
    func testSpeculationBackoffFallsBackToSerialOnLowAcceptance() throws {
        var trace: [String] = [], next = 11
        let backoff = QWSpeculationBackoff(drafts: 3, minAcceptance: 0.35, window: 2,
                                           initialCooldown: 3, maxCooldown: 6)
        let result = try QWGreedyGenerationLoop.run(vocab: QWTestGeometry.g27.vocab,
            first: 10, maxNew: 30, stopIDs: [], onToken: nil,
            ordinary: { token in trace.append("o"); XCTAssertEqual(token, next - 1); next += 1; return next - 1 },
            committedRound: { remaining in
                trace.append("r")
                let tokens = Array(next..<(next + min(1, remaining)))
                next += tokens.count
                return QWGreedyRoundDecision(acceptedDrafts: 0, tokens: tokens, stopped: false)
            }, backoff: backoff)
        XCTAssertEqual(result.tokens, Array(10..<40))
        XCTAssertEqual(trace.joined(), "rrooo" + "rroooooo" + "rroooooo" + "rroooooo")
    }

    func testSpeculationBackoffKeepsSpeculatingOnHighAcceptance() throws {
        var next = 11
        let result = try QWGreedyGenerationLoop.run(vocab: QWTestGeometry.g27.vocab,
            first: 10, maxNew: 41, stopIDs: [], onToken: nil,
            ordinary: { _ in XCTFail("high acceptance must not back off"); return 0 },
            committedRound: { remaining in
                let tokens = Array(next..<(next + min(4, remaining)))
                next += tokens.count
                return QWGreedyRoundDecision(acceptedDrafts: tokens.count - 1, tokens: tokens, stopped: false)
            }, backoff: QWSpeculationBackoff(drafts: 3))
        XCTAssertEqual(result.tokens, Array(10..<51))
    }

    func testSpeculationBackoffArmsOnlyForLongContext() {
        XCTAssertNil(QWSpeculationBackoff.armed(position: 131_071, drafts: 3))
        XCTAssertNil(QWSpeculationBackoff.armed(position: 1_000_000, drafts: 0))
        XCTAssertEqual(QWSpeculationBackoff.armed(position: 131_072, drafts: 3)?.drafts, 3)
    }

    func testSpeculationBackoffStateMachineAndColdEventShutdown() throws {
        var backoff = QWSpeculationBackoff(drafts: 4, minAcceptance: 0.35, window: 2, initialCooldown: 4, maxCooldown: 16)
        XCTAssertEqual(backoff.recommendedDrafts, 4)
        backoff.recordSpeculativeRound(acceptedDrafts: 2)
        backoff.recordSpeculativeRound(acceptedDrafts: 2)
        XCTAssertEqual(backoff.serialLeft, 0)
        XCTAssertEqual(backoff.recommendedDrafts, 3)

        backoff.recordSpeculativeRound(acceptedDrafts: 0)
        backoff.recordSpeculativeRound(acceptedDrafts: 0)
        XCTAssertEqual(backoff.serialLeft, 4)
        XCTAssertEqual(backoff.recommendedDrafts, 2)
        backoff.recordSerialStep()
        XCTAssertEqual(backoff.serialLeft, 3)

        if let device = MTLCreateSystemDefaultDevice(),
           let pipeline = ColdEventPipeline(device: device) {
            pipeline.shutdown()
            pipeline.shutdown()
        }
    }

    func testResidencyBudgetHonorsPolicyReserveAndLiveHeadroom() throws {
        let gib = 1 << 30
        XCTAssertEqual(QWEngineDriver.effectiveOSReserveGiB(policy: .maxResident, explicitReserveGiB: nil), 16.0)
        XCTAssertEqual(QWEngineDriver.effectiveOSReserveGiB(policy: .safe, explicitReserveGiB: nil), 24.0)
        XCTAssertEqual(QWEngineDriver.effectiveOSReserveGiB(policy: .maxResident, explicitReserveGiB: 20.0), 20.0)
        try XCTSkipUnless(ProcessInfo.processInfo.physicalMemory >= UInt64(110) << 30,
                          "Live 90 GiB headroom test requires >= 110 GiB physical host RAM")

        let maxResCappedByLive = QWEngineDriver.residencyBudgetBytes(
            policy: .maxResident,
            osReserveGiB: nil,
            arenaCap: 120 * gib,
            liveReclaimableBytes: 90 * gib
        )
        XCTAssertEqual(maxResCappedByLive, 86 * gib)

        let safeCappedByLive = QWEngineDriver.residencyBudgetBytes(
            policy: .safe,
            osReserveGiB: nil,
            arenaCap: 120 * gib,
            liveReclaimableBytes: 90 * gib
        )
        XCTAssertEqual(safeCappedByLive, 84 * gib)
    }

    func testAdaptiveOSReserveAndResidencyBudgetScalesFor16To32GiBHosts() {
        let gib = 1 << 30
        XCTAssertEqual(QWCapacityBudget.defaultOSReserveBytes(physicalBytes: 8 * gib), 7 << 29)
        XCTAssertEqual(QWCapacityBudget.defaultOSReserveBytes(physicalBytes: 16 * gib), 4 * gib)
        XCTAssertEqual(QWCapacityBudget.defaultOSReserveBytes(physicalBytes: 24 * gib), 5 * gib)
        XCTAssertEqual(QWCapacityBudget.defaultOSReserveBytes(physicalBytes: 32 * gib), 6 * gib)
        XCTAssertEqual(QWCapacityBudget.defaultOSReserveBytes(physicalBytes: 128 * gib), 8 * gib)

        XCTAssertEqual(QWEngineDriver.effectiveOSReserveGiB(
            policy: .maxResident, explicitReserveGiB: nil, physicalMemoryBytes: 16 * gib), 6.25)
        XCTAssertEqual(QWEngineDriver.effectiveOSReserveGiB(
            policy: .safe, explicitReserveGiB: nil, physicalMemoryBytes: 16 * gib), 7.5)
        XCTAssertEqual(QWEngineDriver.effectiveOSReserveGiB(
            policy: .maxResident, explicitReserveGiB: nil, physicalMemoryBytes: 24 * gib), 6.0)
        XCTAssertEqual(QWEngineDriver.effectiveOSReserveGiB(
            policy: .maxResident, explicitReserveGiB: nil, physicalMemoryBytes: 32 * gib), 8.0)

        let budget16Max = QWEngineDriver.residencyBudgetBytes(
            policy: .maxResident,
            osReserveGiB: nil,
            arenaCap: 10 * gib,
            liveReclaimableBytes: 12 * gib,
            physicalMemoryBytes: 16 * gib
        )
        XCTAssertEqual(budget16Max, Int((9.75 * Double(gib)).rounded()))

        let budget16Safe = QWEngineDriver.residencyBudgetBytes(
            policy: .safe,
            osReserveGiB: nil,
            arenaCap: 10 * gib,
            liveReclaimableBytes: 12 * gib,
            physicalMemoryBytes: 16 * gib
        )
        XCTAssertEqual(budget16Safe, Int((8.5 * Double(gib)).rounded()))

        let budget16TightLive = QWEngineDriver.residencyBudgetBytes(
            policy: .maxResident,
            osReserveGiB: nil,
            arenaCap: 10 * gib,
            liveReclaimableBytes: 7 * gib,
            physicalMemoryBytes: 16 * gib
        )
        XCTAssertEqual(budget16TightLive, 5 * gib)
    }

    func testSpeculationBackoffIntegerThresholdAndDeterminism() {
        XCTAssertNil(QWSpeculationBackoff.armed(position: QWSpeculationBackoff.minPosition - 1, drafts: 3))
        XCTAssertNotNil(QWSpeculationBackoff.armed(position: QWSpeculationBackoff.minPosition, drafts: 3))

        var b = QWSpeculationBackoff(
            drafts: 1, minAcceptance: 0.25, window: 8, initialCooldown: 16, maxCooldown: 128
        )
        XCTAssertEqual(b.minAcceptancePercent, 25)
        // Exact 2/8 == 25% stays active (no cooldown).
        for i in 0..<8 { b.recordSpeculativeRound(acceptedDrafts: i < 2 ? 1 : 0, draftedPairs: 1) }
        XCTAssertTrue(b.shouldSpeculate)
        XCTAssertEqual(b.serialLeft, 0)

        // 1/8 == 12% < 25% triggers exponential backoff 16 -> 32 -> 64 -> 128 -> 128.
        for expectedCooldown in [16, 32, 64, 128, 128] {
            for i in 0..<8 { b.recordSpeculativeRound(acceptedDrafts: i == 0 ? 1 : 0, draftedPairs: 1) }
            XCTAssertFalse(b.shouldSpeculate)
            XCTAssertEqual(b.serialLeft, expectedCooldown)
            for _ in 0..<expectedCooldown { b.recordSerialStep() }
            XCTAssertTrue(b.shouldSpeculate)
        }

        // Passing a window resets cooldown back to initialCooldown.
        for i in 0..<8 { b.recordSpeculativeRound(acceptedDrafts: i < 3 ? 1 : 0, draftedPairs: 1) }
        XCTAssertTrue(b.shouldSpeculate)
        for _ in 0..<8 { b.recordSpeculativeRound(acceptedDrafts: 0, draftedPairs: 1) }
        XCTAssertEqual(b.serialLeft, 16)
    }

    func testCooldownBypassedWhenZeroCostPLDAvailable() throws {
        var backoff = QWSpeculationBackoff(
            drafts: 1, minAcceptance: 0.25, window: 4, initialCooldown: 3, maxCooldown: 12
        )
        for _ in 0..<4 { backoff.recordSpeculativeRound(acceptedDrafts: 0, draftedPairs: 1) }
        XCTAssertFalse(backoff.shouldSpeculate)
        XCTAssertEqual(backoff.serialLeft, 3)

        var step = 0
        var events: [String] = []
        let out = try QWGreedyGenerationLoop.run(
            vocab: QWTestGeometry.g27.vocab,
            first: 10,
            maxNew: 8,
            stopIDs: [],
            onToken: nil,
            ordinary: { pending in
                step += 1
                backoff.recordSerialStep()
                events.append("serial:\(pending)")
                return pending + 1
            },
            committedRound: { remaining in
                step += 1
                let wasCooldown = !backoff.shouldSpeculate
                events.append(wasCooldown ? "pld-during-cooldown" : "neural-resumed")
                let candidate = [30, 31]
                let toks = Array(candidate.prefix(min(remaining, candidate.count)))
                return QWGreedyRoundDecision(
                    acceptedDrafts: max(0, toks.count - 1),
                    tokens: toks,
                    stopped: false
                )
            },
            canSpeculate: {
                let pldHit = (step == 1)
                return backoff.shouldSpeculate || pldHit
            }
        )
        XCTAssertEqual(events, [
            "serial:10",
            "pld-during-cooldown",
            "serial:31",
            "serial:32",
            "neural-resumed",
        ])
        XCTAssertEqual(out.tokens, [10, 11, 30, 31, 32, 33, 30, 31])
        XCTAssertTrue(backoff.shouldSpeculate)
    }
}
