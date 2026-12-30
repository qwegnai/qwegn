// QWControlSeamsTests.swift — Unit tests for QWCore L0 batch, cache, and speculative control seams.

import Dispatch
import Foundation
import XCTest
@testable import QWCore

private struct SeamTestKey: Hashable, Sendable {
    let tokens: [Int]
    let mode: String
}

private final class SeamTestJob: @unchecked Sendable {
    let id: Int
    init(_ id: Int) { self.id = id }
}

private final class LockedFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var flag = false
    var value: Bool {
        get { lock.withLock { flag } }
        set { lock.withLock { flag = newValue } }
    }
}

final class QWControlSeamsTests: XCTestCase {
    func testBatchAdmissionCounterAndPromiseBehavior() throws {
        while QWBatchAdmissionCounter.preparingCount > 0 { QWBatchAdmissionCounter.endPreparing() }
        XCTAssertEqual(QWBatchAdmissionCounter.preparingCount, 0)
        QWBatchAdmissionCounter.beginPreparing()
        XCTAssertEqual(QWBatchAdmissionCounter.preparingCount, 1)
        QWBatchAdmissionCounter.coalescePreparingBurst(
            maxSlots: 4, maxWaitUs: 1_000, pollIntervalUs: 250, queuedCount: { 4 }
        )
        QWBatchAdmissionCounter.endPreparing()
        QWBatchAdmissionCounter.endPreparing()
        XCTAssertEqual(QWBatchAdmissionCounter.preparingCount, 0)

        let promise = QWBatchJobPromise<Int>()
        promise.complete(.success(42))
        promise.complete(.failure(QWBatchSchedulerError.missingJobOutcome))
        XCTAssertEqual(try promise.wait(), 42)

        let errPromise = QWBatchJobPromise<Int>()
        errPromise.complete(.failure(QWBatchSchedulerError.missingJobOutcome))
        XCTAssertThrowsError(try errPromise.wait())
    }

    func testBatchPartitionSelectionAndPlanAdmissions() {
        XCTAssertEqual(QWBatchPartitionSelection.slotCapacity(fullCapacity: 4096, totalSlots: 4, alignment: 16), 1024)
        XCTAssertEqual(QWBatchPartitionSelection.slotCapacity(fullCapacity: 4096, totalSlots: 1, alignment: 16), 4096)
        XCTAssertEqual(QWBatchPartitionSelection.clampedMaxNew(requested: 100, promptCount: 90, activeCapacity: 128), 38)
        XCTAssertEqual(QWBatchPartitionSelection.clampedMaxNew(requested: -5, promptCount: 90, activeCapacity: 128), 0)
        XCTAssertTrue(QWBatchPartitionSelection.validateRequestBounds(prompt: [1, 2], maxNew: 0, stopIDs: [3], vocab: 10))
        XCTAssertFalse(QWBatchPartitionSelection.validateRequestBounds(prompt: [], maxNew: 1, stopIDs: [], vocab: 10))
        XCTAssertFalse(QWBatchPartitionSelection.validateRequestBounds(prompt: [10], maxNew: 1, stopIDs: [], vocab: 10))

        let eligible = QWBatchPartitionSelection.eligibleSlotIndices(count: 5, maxRows: 2) { $0 % 2 == 1 }
        XCTAssertEqual(eligible, [1, 3])
        XCTAssertEqual(
            QWBatchPartitionSelection.nextRoundRobinIndex(current: 0, stepIndices: [1, 3], activeCount: 5, mixedShortAndLong: true),
            4
        )

        let singleSolo = QWBatchPartitionSelection.planAdmissions(
            maxSlots: 4, slotCapacity: 256, slot0ActiveInBatchMode: false, slot0FitsInBatch: true,
            occupiedSlots: [false, false, false, false],
            pendingDemands: [.init(promptCount: 16, maxNew: 16)]
        )
        XCTAssertEqual(singleSolo, [.init(slot: 0, queueIndex: 0, inBatchMode: false)])

        let multi = QWBatchPartitionSelection.planAdmissions(
            maxSlots: 4, slotCapacity: 256, slot0ActiveInBatchMode: true, slot0FitsInBatch: true,
            occupiedSlots: [false, false, false, false],
            pendingDemands: [.init(promptCount: 32, maxNew: 32), .init(promptCount: 64, maxNew: 32)]
        )
        XCTAssertEqual(multi, [.init(slot: 0, queueIndex: 0, inBatchMode: true), .init(slot: 1, queueIndex: 1, inBatchMode: true)])

        let oversizedSolo = QWBatchPartitionSelection.planAdmissions(
            maxSlots: 4, slotCapacity: 256, slot0ActiveInBatchMode: false, slot0FitsInBatch: false,
            occupiedSlots: [false, false, false, false],
            pendingDemands: [.init(promptCount: 300, maxNew: 16), .init(promptCount: 16, maxNew: 16)]
        )
        XCTAssertEqual(oversizedSolo, [.init(slot: 0, queueIndex: 0, inBatchMode: false)])

        let blockedBySlot0 = QWBatchPartitionSelection.planAdmissions(
            maxSlots: 4, slotCapacity: 256, slot0ActiveInBatchMode: false, slot0FitsInBatch: false,
            occupiedSlots: [true, false, false, false],
            pendingDemands: [.init(promptCount: 16, maxNew: 16)]
        )
        XCTAssertTrue(blockedBySlot0.isEmpty)

        // Q4: Dynamic Slot-0 promotion admits waiting request to Slot 1 when eligible and fitting.
        let promotedSlot0 = QWBatchPartitionSelection.planAdmissions(
            maxSlots: 4, slotCapacity: 256, slot0ActiveInBatchMode: false, slot0FitsInBatch: true,
            canPromoteSlot0ToBatch: true,
            occupiedSlots: [true, false, false, false],
            pendingDemands: [.init(promptCount: 32, maxNew: 32)]
        )
        XCTAssertEqual(promotedSlot0, [.init(slot: 1, queueIndex: 0, inBatchMode: true)])

        let blockedByNoPromote = QWBatchPartitionSelection.planAdmissions(
            maxSlots: 4, slotCapacity: 256, slot0ActiveInBatchMode: false, slot0FitsInBatch: true,
            canPromoteSlot0ToBatch: false,
            occupiedSlots: [true, false, false, false],
            pendingDemands: [.init(promptCount: 32, maxNew: 32)]
        )
        XCTAssertTrue(blockedByNoPromote.isEmpty)

        let blockedBySlot0Oversize = QWBatchPartitionSelection.planAdmissions(
            maxSlots: 4, slotCapacity: 256, slot0ActiveInBatchMode: false, slot0FitsInBatch: false,
            canPromoteSlot0ToBatch: true,
            occupiedSlots: [true, false, false, false],
            pendingDemands: [.init(promptCount: 32, maxNew: 32)]
        )
        XCTAssertTrue(blockedBySlot0Oversize.isEmpty)
    }

    func testBatchSlotCoordinatorWaveAndOutputState() {
        let coord = QWBatchSlotCoordinator<SeamTestJob>(maxSlots: 2)
        let j1 = SeamTestJob(1), j2 = SeamTestJob(2), j3 = SeamTestJob(3)
        XCTAssertTrue(coord.submit(j1))
        XCTAssertFalse(coord.submit(j2))
        XCTAssertEqual(coord.queuedCount, 2)
        let polled = coord.pollPending(maxCount: 1)
        XCTAssertEqual(polled.map(\.id), [1])
        XCTAssertEqual(coord.queuedCount, 1)
        XCTAssertFalse(coord.tryParkDriverIfIdle { _ = coord.submit(j3) })
        _ = coord.pollPending(maxCount: 2)
        XCTAssertTrue(coord.tryParkDriverIfIdle {})

        let ranExclusive = LockedFlag()
        coord.runExclusive { ranExclusive.value = true }
        XCTAssertTrue(ranExclusive.value)

        var wave = QWBatchWaveState()
        wave.markBlocked(freeWatermark: 10)
        XCTAssertFalse(wave.canPollPending(openSlots: 1))
        wave.refreshBlock(currentFree: 11)
        XCTAssertTrue(wave.canPollPending(openSlots: 1))

        var out = QWBatchSlotOutputState()
        out.markDecodeStartedIfNeeded()
        XCTAssertTrue(out.beginPredictedToken(5, stopIDs: [99], stepMsValue: 1.5))
        out.finishPredictedToken(maxNew: 2, accepted: true)
        XCTAssertFalse(out.finished)
        XCTAssertFalse(out.beginPredictedToken(99, stopIDs: [99], stepMsValue: 2.0))
        XCTAssertTrue(out.finished)
        XCTAssertEqual(out.stoppedToken, 99)
        out.recordSpeculativeRound(tokens: [7, 8], stepMsValue: 3.0, maxNew: 10, stopped: false, stoppedToken: nil, onToken: nil)
        XCTAssertEqual(out.speculativeSummary(enabled: true, proposals: 4, accepted: 2), "rounds=1, mean=2.00 tok/rnd")

        // Per-slot speculative deltas isolate concurrent slots and format active drafter label.
        var slotA = QWBatchSlotOutputState()
        var slotB = QWBatchSlotOutputState()
        slotA.recordSpeculativeRound(
            tokens: [1, 2, 3, 4], stepMsValue: 4.0, maxNew: 20, stopped: false, stoppedToken: nil,
            onToken: nil, acceptedDelta: 3, proposalsDelta: 7
        )
        slotB.recordSpeculativeRound(
            tokens: [9, 10, 11], stepMsValue: 3.0, maxNew: 20, stopped: false, stoppedToken: nil,
            onToken: nil, acceptedDelta: 2, proposalsDelta: 7
        )
        slotA.recordSpeculativeRound(
            tokens: [5, 6, 7], stepMsValue: 3.5, maxNew: 20, stopped: false, stoppedToken: nil,
            onToken: nil, acceptedDelta: 2, proposalsDelta: 7
        )
        XCTAssertEqual(
            slotA.speculativeSummary(
                enabled: true, proposals: slotA.speculativeProposals,
                accepted: slotA.speculativeAccepted, label: "dflash2"
            ),
            "dflash2=5/14, rounds=2, mean=3.50 tok/rnd"
        )
        XCTAssertEqual(
            slotB.speculativeSummary(
                enabled: true, proposals: slotB.speculativeProposals,
                accepted: slotB.speculativeAccepted, label: "dspine"
            ),
            "dspine=2/7, rounds=1, mean=3.00 tok/rnd"
        )
        let emptySlot = QWBatchSlotOutputState()
        XCTAssertNil(emptySlot.speculativeSummary(enabled: true, proposals: 0, accepted: 0, label: "dflash2"))
    }

    func testAsyncColdWriteControllerAndColdCacheIndex() throws {
        let ctrl = QWAsyncColdWriteController()
        XCTAssertFalse(ctrl.reserve(bytes: 600 << 20))
        XCTAssertTrue(ctrl.reserve(bytes: 64))
        let ran = LockedFlag()
        ctrl.submitReserved(bytes: 64) { ran.value = true }
        ctrl.waitUntilIdle()
        XCTAssertTrue(ran.value)
        ctrl.closeAndDrain()
        XCTAssertFalse(ctrl.reserve(bytes: 1))
        ctrl.reopenAndDrain()
        XCTAssertTrue(ctrl.reserve(bytes: 1, tokenCount: 512))
        XCTAssertTrue(ctrl.reserve(bytes: 1, tokenCount: 512))
        XCTAssertTrue(ctrl.hasInFlightWrite(longerThan: 256, upTo: 1024))
        XCTAssertFalse(ctrl.hasInFlightWrite(longerThan: 512, upTo: 1024))
        ctrl.cancelReservation(bytes: 1, tokenCount: 512)
        XCTAssertTrue(ctrl.hasInFlightWrite(longerThan: 256, upTo: 1024))
        ctrl.cancelReservation(bytes: 1, tokenCount: 512)
        XCTAssertFalse(ctrl.hasInFlightWrite(longerThan: 256, upTo: 1024))

        let idx = QWColdCacheIndex<String>(ssdByteLimit: 100, entryLimit: 2)
        let u1 = URL(fileURLWithPath: "/tmp/a.qwcache")
        let u2 = URL(fileURLWithPath: "/tmp/b.qwcache")
        let u3 = URL(fileURLWithPath: "/tmp/c.qwcache")
        var evicted: [URL] = []
        XCTAssertTrue(try idx.record(key: "k1", metadata: "m1", fileURL: u1, bytes: 60) { } onEvict: { evicted.append($0) })
        XCTAssertTrue(try idx.record(key: "k2", metadata: "m2", fileURL: u2, bytes: 60) { } onEvict: { evicted.append($0) })
        XCTAssertEqual(evicted, [u1])
        XCTAssertEqual(idx.chargedBytes, 60)
        XCTAssertEqual(idx.lookupExact("k2", verify: { $0 == "m2" })?.fileURL, u2)
        XCTAssertTrue(try idx.record(key: "k3", metadata: "m3", fileURL: u3, bytes: 40) { } onEvict: { evicted.append($0) })
        XCTAssertEqual(idx.entryCount, 2)
        XCTAssertEqual(idx.lookupBestPrefix { k, _ in k == "k3" ? 40 : 10 }?.key, "k3")
        idx.purgeAll { evicted.append($0) }
        XCTAssertEqual(idx.entryCount, 0)
        XCTAssertEqual(idx.chargedBytes, 0)
    }

    func testTwoTierPrefixCacheLookupPinningAndBudgets() {
        let store = QWSlotPinnedLRUStore<SeamTestKey, String>(byteLimit: 4096, entryLimit: 8, maxSlots: 2, rootPrefixTokenCount: 4)
        let baseKey = SeamTestKey(tokens: [1, 2, 3, 4], mode: "unsalted")
        let exactKey = SeamTestKey(tokens: [1, 2, 3, 4, 5, 6], mode: "salted")
        let saltedBase = SeamTestKey(tokens: [1, 2, 3, 4, 100], mode: "salted")
        XCTAssertTrue(QWTwoTierPrefixCache.storeWithSlotPinning(
            in: store, key: baseKey, value: "base", charge: 128, tokenCount: 4,
            allowsSuffix: true, rootHash: 99, history: [1, 2, 3, 4], isSharedBase: true,
            matchesPrefix: { _, _ in true }
        ))
        let exactHit = QWTwoTierPrefixCache.lookupWarmPrefix(
            in: store, exactKey: baseKey, saltedBaseKey: nil, tokenCount: 4,
            queryRootHash: 99, allowExact: true, allowPrefix: true,
            isCandidate: { _, _, _ in true }, matchesPrefix: { _, _, _ in true }
        )
        XCTAssertEqual(exactHit?.value, "base")

        let noExact = QWTwoTierPrefixCache.lookupWarmPrefix(
            in: store, exactKey: baseKey, saltedBaseKey: nil, tokenCount: 4,
            queryRootHash: 99, allowExact: false, allowPrefix: true,
            isCandidate: { _, _, _ in true }, matchesPrefix: { _, _, _ in true }
        )
        XCTAssertNil(noExact)

        let sharedFallback = QWTwoTierPrefixCache.lookupWarmPrefix(
            in: store, exactKey: exactKey, saltedBaseKey: saltedBase, tokenCount: 6,
            queryRootHash: nil, allowExact: true, allowPrefix: true,
            isCandidate: { k, _, sharedOnly in sharedOnly ? (k.mode == "unsalted") : (k.mode == "salted") },
            matchesPrefix: { k, _, _ in k == baseKey }
        )
        XCTAssertEqual(sharedFallback?.matchedTokens, 4)
        XCTAssertEqual(sharedFallback?.isUnsaltedSharedBase, true)

        XCTAssertTrue(QWTwoTierPrefixCache.shouldSpillToCold(
            isSharedBase: false, warmHasSharedBase: false, ssdByteLimit: 1024, entryBytes: 512, maxSpillBytes: 1024
        ))
        // Q1: Non-shared session entries spill to Cold SSD even when a shared Memory Pack is mounted.
        XCTAssertTrue(QWTwoTierPrefixCache.shouldSpillToCold(
            isSharedBase: false, warmHasSharedBase: true, ssdByteLimit: 1024, entryBytes: 512, maxSpillBytes: 1024
        ))
        // Shared base entries themselves never re-spill to Cold SSD.
        XCTAssertFalse(QWTwoTierPrefixCache.shouldSpillToCold(
            isSharedBase: true, warmHasSharedBase: true, ssdByteLimit: 1024, entryBytes: 512, maxSpillBytes: 1024
        ))
        XCTAssertEqual(QWTwoTierPrefixCache.incrementalCharge(fullBytes: 500, sharedBaseBytes: 200), 300)
        XCTAssertEqual(
            QWTwoTierPrefixCache.computeRetainPoints(
                explicitRetainLength: 20, matchedTokens: 0, firstVisualTokenOffset: 100,
                promptCount: 120, sharedBranchPrefixLength: 50
            ),
            [20, 96]
        )
    }

    func testSpeculativeTokenResolverParityAndRollbacks() throws {
        // Numerical draft canonicalizes -0/+0 while shippingTarget treats +0 as greater bit key.
        let zeros: [Float] = [-0.0, 0.0]
        try zeros.withUnsafeBufferPointer { buf in
            XCTAssertEqual(try QWSpeculativeTokenResolver.greedyToken(buf, ordering: .numericalDraft), 0)
            XCTAssertEqual(try QWSpeculativeTokenResolver.greedyToken(buf, ordering: .shippingTarget), 1)
        }
        let nonFinite: [Float] = [1.0, .nan]
        XCTAssertThrowsError(try nonFinite.withUnsafeBufferPointer { buf in
            try QWSpeculativeTokenResolver.greedyToken(buf, ordering: .numericalDraft)
        })

        let relaxedRow: [Float] = [0.0, 4.9, 5.0, -5.0]
        relaxedRow.withUnsafeBufferPointer { buf in
            XCTAssertTrue(
                QWSpeculativeTokenResolver.clearsProbabilityFloor(
                    buf, draftScore: 4.9, maxScore: 5.0, minProbability: 0.1
                )
            )
            XCTAssertFalse(
                QWSpeculativeTokenResolver.clearsProbabilityFloor(
                    buf, draftScore: 0.0, maxScore: 5.0, minProbability: 0.1
                )
            )
        }

        XCTAssertThrowsError(
            try QWSpeculativeTokenResolver.resolveVerifiedRound(
                drafts: [], targetArgmaxes: [1], vocabulary: 16,
                isGreedy: true, isUnconstrainedNow: { true }, boundaryToken: nil,
                isRepetitionBlocked: { _ in false }, acceptConstrained: { _ in },
                sampleRow: { _, tok in tok }, onCommittedToken: { _ in }
            )
        )
        XCTAssertThrowsError(
            try QWSpeculativeTokenResolver.resolveVerifiedRound(
                drafts: [1], targetArgmaxes: [1], vocabulary: 16,
                isGreedy: true, isUnconstrainedNow: { true }, boundaryToken: nil,
                isRepetitionBlocked: { _ in false }, acceptConstrained: { _ in },
                sampleRow: { _, tok in tok }, onCommittedToken: { _ in }
            )
        )

        var boundaryHit = false
        var committed: [Int] = []
        let verified = try QWSpeculativeTokenResolver.resolveVerifiedRound(
            drafts: [3, 4], targetArgmaxes: [3, 4, 5], vocabulary: 16,
            isGreedy: true, isUnconstrainedNow: { !boundaryHit }, boundaryToken: 4,
            isRepetitionBlocked: { _ in false },
            acceptConstrained: { tok in if tok == 4 { boundaryHit = true } },
            sampleRow: { _, tok in tok },
            onCommittedToken: { committed.append($0) }
        )
        XCTAssertEqual(verified.acceptedDrafts, 1)
        XCTAssertEqual(verified.rollbackCount, 1)
        XCTAssertEqual(committed, [3, 4])
        XCTAssertEqual(try QWSpeculativeTokenResolver.retainedPairRows(retainedRows: 3, draftCount: 2, acceptedDrafts: 1), 2)
    }

    func testBatchExecutionModeRooflineSelectorAcrossFleet() {
        // 1. Non-packed MoE runtimes (Qwen4-35B without PLE inflation, Flash-Next, GigaChat4): batched wins B>=2.
        let qwen4MoE = QWBatchExecutionModeSelector(geometry: QWBatchRooflineGeometry(
            sharedTrunkBytes: 1.5e9, numExperts: 256, expertsPerTok: 8, perExpertBytes: 68e6,
            drafterStepBytes: 300e6, lmHeadBytes: 420e6, vocabSize: 151_936, numLayers: 40,
            dramBandwidthBps: 585e9, drafterKind: .nativeMTP, maxDrafts: 3
        ))
        let flashNextMoE = QWBatchExecutionModeSelector(geometry: QWBatchRooflineGeometry(
            sharedTrunkBytes: 3.2e9, numExperts: 512, expertsPerTok: 10, perExpertBytes: 85e6,
            drafterStepBytes: 750e6, lmHeadBytes: 500e6, vocabSize: 151_936, numLayers: 48,
            dramBandwidthBps: 585e9, drafterKind: .blockDiffusion, maxDrafts: 7
        ))
        let gigaChatMoE = QWBatchExecutionModeSelector(geometry: QWBatchRooflineGeometry(
            sharedTrunkBytes: 1.8e9, numExperts: 64, expertsPerTok: 6, perExpertBytes: 260e6,
            drafterStepBytes: 600e6, lmHeadBytes: 500e6, vocabSize: 131_072, numLayers: 32,
            dramBandwidthBps: 585e9, drafterKind: .blockDiffusion, maxDrafts: 7
        ))
        for (label, sel) in [("Qwen4-35B", qwen4MoE), ("Flash-Next", flashNextMoE), ("GigaChat4", gigaChatMoE)] {
            for stoch in [false, true] {
                for b in [2, 4, 8] {
                    let ids = Array(0..<b)
                    XCTAssertEqual(
                        sel.selectMode(slotIDs: ids, packedDraftsPerSlot: Array(repeating: 0, count: b),
                                       isStochastic: stoch, supportsBatched: true,
                                       supportsPacked: false, supportsRoundRobin: true),
                        .batched, "\(label) stoch=\(stoch) B=\(b) must select parallel batched decode"
                    )
                }
            }
        }

        // 2. Bounded 1-step calibration probe eliminates cold-start lock-out AND exits immediately on losing B=8 DF2.
        let denseDF2 = QWBatchExecutionModeSelector(geometry: QWBatchRooflineGeometry(
            sharedTrunkBytes: 16.0e9, kvBytesPerToken: 16 * 2 * 4 * 256 * 0.5625,
            drafterStepBytes: 750e6, lmHeadBytes: 827e6, vocabSize: 151_936, numLayers: 64,
            dramBandwidthBps: 585e9, drafterKind: .blockDiffusion, maxDrafts: 7
        ))
        denseDF2.observeBatchStep(rows: 2, isStochastic: true, ms: 42.0)
        // Step 1 probes stoch B=2 even with unmeasured packedMsEMA; real fast measurement locks win.
        XCTAssertEqual(
            denseDF2.selectMode(slotIDs: [10, 11], packedDraftsPerSlot: [7, 7], isStochastic: true,
                                supportsBatched: true, supportsPacked: true, supportsRoundRobin: true),
            .packedSpeculative, "stoch B=2 must probe once rather than staying locked out"
        )
        denseDF2.observePackedStep(
            batchSize: 2, totalDrafts: 14, isStochastic: true, ms: 68.0,
            slotObservations: [
                QWBatchSlotSpecObservation(slotID: 10, accepted: 2, proposed: 7),
                QWBatchSlotSpecObservation(slotID: 11, accepted: 2, proposed: 7),
            ]
        )
        XCTAssertEqual(
            denseDF2.selectMode(slotIDs: [10, 11], packedDraftsPerSlot: [7, 7], isStochastic: true,
                                supportsBatched: true, supportsPacked: true, supportsRoundRobin: true),
            .packedSpeculative, "confirmed fast stoch B=2 stays packed"
        )
        // B=8 DFlash-2 prose probes once, sees clearly losing real 112 ms vs batched 48 ms (<80%), exits immediately.
        denseDF2.observeBatchStep(rows: 8, isStochastic: false, ms: 48.0)
        let ids8 = Array(100..<108)
        let drafts8 = Array(repeating: 1, count: 8)
        XCTAssertEqual(
            denseDF2.selectMode(slotIDs: ids8, packedDraftsPerSlot: drafts8, isStochastic: false,
                                supportsBatched: true, supportsPacked: true, supportsRoundRobin: true),
            .packedSpeculative, "B=8 probes once to calibrate real hardware latency"
        )
        denseDF2.observePackedStep(
            batchSize: 8, totalDrafts: 8, isStochastic: false, ms: 112.0,
            slotObservations: ids8.map { QWBatchSlotSpecObservation(slotID: $0, accepted: 1, proposed: 1) }
        )
        XCTAssertEqual(
            denseDF2.selectMode(slotIDs: ids8, packedDraftsPerSlot: drafts8, isStochastic: false,
                                supportsBatched: true, supportsPacked: true, supportsRoundRobin: true),
            .batched, "clearly losing B=8 probe must immediately exit to batched on step 2"
        )

        // Borderline cold step-1 warmup (94%-104%) gets 1 warm confirmation step that replaces cold latency.
        let ids6 = Array(110..<116)
        denseDF2.observeBatchStep(rows: 6, isStochastic: false, ms: 45.0)
        _ = denseDF2.selectMode(slotIDs: ids6, packedDraftsPerSlot: Array(repeating: 1, count: 6), isStochastic: false,
                                supportsBatched: true, supportsPacked: true, supportsRoundRobin: true)
        denseDF2.observePackedStep(
            batchSize: 6, totalDrafts: 6, isStochastic: false, ms: 82.0,
            slotObservations: ids6.map { QWBatchSlotSpecObservation(slotID: $0, accepted: 1, proposed: 1) }
        )
        XCTAssertEqual(
            denseDF2.selectMode(slotIDs: ids6, packedDraftsPerSlot: Array(repeating: 1, count: 6), isStochastic: false,
                                supportsBatched: true, supportsPacked: true, supportsRoundRobin: true),
            .packedSpeculative, "borderline cold step-1 probe gets 1 warm confirmation step"
        )
        denseDF2.observePackedStep(
            batchSize: 6, totalDrafts: 6, isStochastic: false, ms: 62.0,
            slotObservations: ids6.map { QWBatchSlotSpecObservation(slotID: $0, accepted: 1, proposed: 1) }
        )
        XCTAssertEqual(
            denseDF2.selectMode(slotIDs: ids6, packedDraftsPerSlot: Array(repeating: 1, count: 6), isStochastic: false,
                                supportsBatched: true, supportsPacked: true, supportsRoundRobin: true),
            .packedSpeculative, "warm step-2 latency replaces cold step-1 and locks win"
        )

        // 3. Schmitt-trigger hysteresis blocks 1-round noisy dips from killing packed spec mid-request.
        let ids4 = [20, 21, 22, 23]
        denseDF2.observeBatchStep(rows: 4, isStochastic: false, ms: 42.5)
        _ = denseDF2.selectMode(slotIDs: ids4, packedDraftsPerSlot: [3, 3, 3, 3], isStochastic: false,
                                supportsBatched: true, supportsPacked: true, supportsRoundRobin: true)
        denseDF2.observePackedStep(
            batchSize: 4, totalDrafts: 12, isStochastic: false, ms: 72.0,
            slotObservations: ids4.map { QWBatchSlotSpecObservation(slotID: $0, accepted: 2, proposed: 3) }
        )
        XCTAssertEqual(
            denseDF2.selectMode(slotIDs: ids4, packedDraftsPerSlot: [3, 3, 3, 3], isStochastic: false,
                                supportsBatched: true, supportsPacked: true, supportsRoundRobin: true),
            .packedSpeculative
        )
        // One noisy 0/3 round must NOT flip active packed B=4 to batched.
        denseDF2.observePackedStep(
            batchSize: 4, totalDrafts: 12, isStochastic: false, ms: 72.0,
            slotObservations: ids4.map { QWBatchSlotSpecObservation(slotID: $0, accepted: 0, proposed: 3) }
        )
        XCTAssertEqual(
            denseDF2.selectMode(slotIDs: ids4, packedDraftsPerSlot: [3, 3, 3, 3], isStochastic: false,
                                supportsBatched: true, supportsPacked: true, supportsRoundRobin: true),
            .packedSpeculative, "single noisy low-accept round must not trigger irreversible batched fallback"
        )
    }

    func testBatchExecutionModeBetaPosteriorKVAndHeterogeneousDrafts() {
        let denseDF2 = QWBatchExecutionModeSelector(geometry: QWBatchRooflineGeometry(
            sharedTrunkBytes: 16.0e9, kvBytesPerToken: 16 * 2 * 4 * 256 * 0.5625,
            drafterStepBytes: 750e6, lmHeadBytes: 827e6, vocabSize: 151_936, numLayers: 64,
            dramBandwidthBps: 585e9, drafterKind: .blockDiffusion, maxDrafts: 7
        ))
        // 4. Right-censored Beta-Geometric posterior: 2/15 does NOT collapse, and greedy never poisons stochastic.
        let glimmerDF2 = QWBatchExecutionModeSelector(geometry: QWBatchRooflineGeometry(
            sharedTrunkBytes: 12.74e9, kvBytesPerToken: 52 * 2 * 2 * 256 * 2.0,
            drafterStepBytes: 550e6, lmHeadBytes: 680e6, vocabSize: 202_048, numLayers: 52,
            dramBandwidthBps: 585e9, drafterKind: .blockDiffusion, maxDrafts: 15
        ))
        glimmerDF2.observeBatchStep(rows: 2, isStochastic: false, ms: 38.0)
        glimmerDF2.observePackedStep(
            batchSize: 2, totalDrafts: 14, isStochastic: false, ms: 62.0,
            slotObservations: [
                QWBatchSlotSpecObservation(slotID: 1, accepted: 2, proposed: 15),
                QWBatchSlotSpecObservation(slotID: 2, accepted: 2, proposed: 15),
            ]
        )
        for _ in 0..<8 {
            glimmerDF2.observeSingleSpecStep(slotID: 1, isStochastic: false, roundMs: 55.0, accepted: 2, proposed: 15)
        }
        XCTAssertEqual(
            glimmerDF2.selectMode(slotIDs: [1, 2], packedDraftsPerSlot: [7, 7], isStochastic: false,
                                  supportsBatched: true, supportsPacked: true, supportsRoundRobin: true),
            .packedSpeculative, "2/15 right-censored posterior (~0.67) keeps packed B=2 active"
        )
        // Greedy 0/15 rejection streak collapses greedy ONLY — stochastic posterior stays completely isolated!
        for _ in 0..<15 {
            glimmerDF2.observeSingleSpecStep(slotID: 1, isStochastic: false, roundMs: 55.0, accepted: 0, proposed: 15)
            glimmerDF2.observeSingleSpecStep(slotID: 2, isStochastic: false, roundMs: 55.0, accepted: 0, proposed: 15)
        }
        for _ in 0..<4 {
            _ = glimmerDF2.selectMode(slotIDs: [1, 2], packedDraftsPerSlot: [7, 7], isStochastic: false,
                                      supportsBatched: true, supportsPacked: true, supportsRoundRobin: true)
        }
        XCTAssertEqual(
            glimmerDF2.selectMode(slotIDs: [1, 2], packedDraftsPerSlot: [7, 7], isStochastic: false,
                                  supportsBatched: true, supportsPacked: true, supportsRoundRobin: true),
            .batched, "sustained greedy 0/15 rejection streak must exit to batched"
        )
        XCTAssertEqual(
            glimmerDF2.selectMode(slotIDs: [1, 2], packedDraftsPerSlot: [7, 7], isStochastic: true,
                                  supportsBatched: true, supportsPacked: true, supportsRoundRobin: true),
            .packedSpeculative, "greedy collapse must not poison stochastic posterior"
        )

        // 5. Long-context KV amortization makes packed B=8 win at 16K f16 KV even after losing at short context.
        let glimmerKV = QWBatchExecutionModeSelector(geometry: QWBatchRooflineGeometry(
            sharedTrunkBytes: 12.74e9, kvBytesPerToken: 52 * 2 * 2 * 256 * 2.0,
            drafterStepBytes: 550e6, lmHeadBytes: 680e6, vocabSize: 202_048, numLayers: 52,
            dramBandwidthBps: 585e9, drafterKind: .blockDiffusion, maxDrafts: 15
        ))
        let gIds8 = Array(200..<208)
        glimmerKV.observeBatchStep(rows: 8, isStochastic: false, ms: 40.0, totalKVTokens: 0)
        glimmerKV.observePackedStep(
            batchSize: 8, totalDrafts: 8, isStochastic: false, ms: 85.0, totalKVTokens: 0,
            slotObservations: gIds8.map { QWBatchSlotSpecObservation(slotID: $0, accepted: 1, proposed: 1) }
        )
        glimmerKV.observePackedStep(
            batchSize: 8, totalDrafts: 8, isStochastic: false, ms: 85.0, totalKVTokens: 0,
            slotObservations: gIds8.map { QWBatchSlotSpecObservation(slotID: $0, accepted: 1, proposed: 1) }
        )
        XCTAssertEqual(
            glimmerKV.selectMode(slotIDs: gIds8, packedDraftsPerSlot: Array(repeating: 1, count: 8),
                                 isStochastic: false, supportsBatched: true, supportsPacked: true,
                                 supportsRoundRobin: true, effectiveKVTokens: Array(repeating: 128, count: 8)),
            .batched, "short-context Glimmer B=8 loses due to serial draft cost"
        )
        XCTAssertEqual(
            glimmerKV.selectMode(slotIDs: gIds8, packedDraftsPerSlot: Array(repeating: 1, count: 8),
                                 isStochastic: false, supportsBatched: true, supportsPacked: true,
                                 supportsRoundRobin: true, effectiveKVTokens: Array(repeating: 16_384, count: 8)),
            .packedSpeculative, "long-context f16 KV scan amortization makes packed B=8 win"
        )

        // 5b. Observed single-spec draft depth prevents round-robin overestimation on Qwen4-35B (proposed=1 vs max=3).
        let qwen4Obs = QWBatchExecutionModeSelector(geometry: QWBatchRooflineGeometry(
            sharedTrunkBytes: 1.5e9, numExperts: 256, expertsPerTok: 8, perExpertBytes: 68e6,
            drafterStepBytes: 300e6, lmHeadBytes: 420e6, vocabSize: 151_936, numLayers: 40,
            dramBandwidthBps: 585e9, drafterKind: .nativeMTP, maxDrafts: 3
        ))
        for _ in 0..<6 {
            qwen4Obs.observeSingleSpecStep(slotID: 1, isStochastic: false, roundMs: 9.8, accepted: 1, proposed: 1)
        }
        // Symmetric 1-step batched calibration runs before comparing against measured single-spec.
        XCTAssertEqual(
            qwen4Obs.selectMode(slotIDs: [1, 2], packedDraftsPerSlot: [0, 0], isStochastic: false,
                                supportsBatched: true, supportsPacked: false, supportsRoundRobin: true),
            .batched
        )
        qwen4Obs.observeBatchStep(rows: 2, isStochastic: false, ms: 11.2)
        XCTAssertEqual(
            qwen4Obs.selectMode(slotIDs: [1, 2], packedDraftsPerSlot: [0, 0], isStochastic: false,
                                supportsBatched: true, supportsPacked: false, supportsRoundRobin: true),
            .batched, "actual observed proposed=1 (170 tok/s) must lose to measured B=2 batch (179 tok/s)"
        )

        // 5c. Read-only sizing query (`allowCalibrationProbe: false`) is never poisoned by prior solo spec,
        // and an unmeasured packed probe that skips does not permanently lock out `.packedSpeculative`.
        let fastSoloRR = QWBatchExecutionModeSelector(geometry: QWBatchRooflineGeometry(
            sharedTrunkBytes: 1.2e9, numExperts: 128, expertsPerTok: 8, perExpertBytes: 85e6,
            drafterStepBytes: 250e6, lmHeadBytes: 400e6, vocabSize: 151_936, numLayers: 40,
            dramBandwidthBps: 585e9, drafterKind: .blockDiffusion, maxDrafts: 7
        ))
        for _ in 0..<4 {
            fastSoloRR.observeSingleSpecStep(slotID: 1, isStochastic: false, roundMs: 14.0, accepted: 5, proposed: 7)
        }
        XCTAssertEqual(
            fastSoloRR.selectMode(slotIDs: [0, 1], packedDraftsPerSlot: [0, 0], isStochastic: false,
                                  supportsBatched: true, supportsPacked: false, supportsRoundRobin: true,
                                  allowCalibrationProbe: false),
            .speculativeRoundRobin, "read-only sizing query must not be hijacked by 1-step batched calibration"
        )
        let skippedProbe = QWBatchExecutionModeSelector(geometry: denseDF2.geometry)
        skippedProbe.observeBatchStep(rows: 2, isStochastic: false, ms: 38.0)
        XCTAssertEqual(
            skippedProbe.selectMode(slotIDs: [1, 2], packedDraftsPerSlot: [7, 7], isStochastic: false,
                                    supportsBatched: true, supportsPacked: true, supportsRoundRobin: true),
            .packedSpeculative
        )
        XCTAssertEqual(
            skippedProbe.selectMode(slotIDs: [1, 2], packedDraftsPerSlot: [7, 7], isStochastic: false,
                                    supportsBatched: true, supportsPacked: true, supportsRoundRobin: true),
            .packedSpeculative, "unmeasured probe skip must not permanently lock out packedSpeculative"
        )

        // 6. Heterogeneous allocatePackedDrafts fills all 16 Tile16 rows at B=6 and favors high-accept code slots.
        let b6Drafts = denseDF2.allocatePackedDrafts(
            slotIDs: [300, 301, 302, 303, 304, 305], slotMaxDrafts: Array(repeating: 7, count: 6),
            rowBudget: 16, isStochastic: false
        )
        XCTAssertEqual(b6Drafts.reduce(0, +), 10, "B=6 DFlash-2 must utilize all 16 Tile16 rows (6 + 10 = 16)")
        // Train slot 400 (code: 5/5) vs slot 401 (high-entropy prose: 0/5).
        for _ in 0..<8 {
            denseDF2.observeSingleSpecStep(slotID: 400, isStochastic: false, roundMs: 40.0, accepted: 5, proposed: 5)
            denseDF2.observeSingleSpecStep(slotID: 401, isStochastic: false, roundMs: 40.0, accepted: 0, proposed: 5)
        }
        let mixedAlloc = denseDF2.allocatePackedDrafts(
            slotIDs: [400, 401], slotMaxDrafts: [7, 7], rowBudget: 10, isStochastic: false
        )
        XCTAssertGreaterThan(mixedAlloc[0], mixedAlloc[1], "high-accept code slot must receive more verify rows")
    }

    func testInterleavedPrefillAdaptiveSliceAndDecodeCadencePlanner() {
        XCTAssertEqual(QWInterleavedPrefillGate.contextDepthSliceTokens(prefillCursor: 0), 512)
        XCTAssertEqual(QWInterleavedPrefillGate.contextDepthSliceTokens(prefillCursor: 32_767), 512)
        XCTAssertEqual(QWInterleavedPrefillGate.contextDepthSliceTokens(prefillCursor: 48_000), 256)
        XCTAssertEqual(QWInterleavedPrefillGate.contextDepthSliceTokens(prefillCursor: 120_000), 128)
        XCTAssertEqual(QWInterleavedPrefillGate.contextDepthSliceTokens(prefillCursor: 200_000), 64)

        // Smooth shrink as measured msPerToken or prefillCursor grows, always 32-token aligned.
        let sFast = QWInterleavedPrefillGate.adaptiveSliceTokens(
            prefillCursor: 8_192, measuredMsPerToken: 0.05, maxChunkRows: 4096, environment: [:]
        )
        let sMid = QWInterleavedPrefillGate.adaptiveSliceTokens(
            prefillCursor: 65_536, measuredMsPerToken: 0.16, maxChunkRows: 4096, environment: [:]
        )
        let sDeep = QWInterleavedPrefillGate.adaptiveSliceTokens(
            prefillCursor: 140_000, measuredMsPerToken: 0.31, maxChunkRows: 4096, environment: [:]
        )
        let sHeavy = QWInterleavedPrefillGate.adaptiveSliceTokens(
            prefillCursor: 228_000, measuredMsPerToken: 0.45, maxChunkRows: 4096, environment: [:]
        )
        XCTAssertEqual(sFast, 512)
        XCTAssertEqual(sMid, 160)
        XCTAssertEqual(sDeep, 96)
        XCTAssertEqual(sHeavy, 64)
        for s in [sFast, sMid, sDeep, sHeavy] {
            XCTAssertEqual(s % 32, 0)
        }

        // Explicit QW_INTERLEAVED_PREFILL_SLICE overrides auto depth/feedback and aligns to 32.
        XCTAssertEqual(
            QWInterleavedPrefillGate.adaptiveSliceTokens(
                prefillCursor: 228_000, measuredMsPerToken: 0.5, maxChunkRows: 4096,
                environment: ["QW_INTERLEAVED_PREFILL_SLICE": "200"]
            ),
            192
        )
        XCTAssertEqual(
            QWInterleavedPrefillGate.adaptiveSliceTokens(
                prefillCursor: 228_000, measuredMsPerToken: 0.5, maxChunkRows: 4096,
                environment: ["QW_INTERLEAVED_PREFILL_SLICE": "0"]
            ),
            4096
        )

        // Decode cadence yields >= 4 decode steps before heavy deep-context prefill slices.
        XCTAssertGreaterThanOrEqual(
            QWInterleavedPrefillGate.decodeStepsBeforePrefillSlice(
                lastPrefillSliceMs: 45.0, lastDecodeStepMs: 14.0
            ),
            4
        )
        XCTAssertGreaterThanOrEqual(
            QWInterleavedPrefillGate.decodeStepsBeforePrefillSlice(
                lastPrefillSliceMs: nil, lastDecodeStepMs: 14.0, prefillCursor: 175_000
            ),
            4
        )
        XCTAssertEqual(
            QWInterleavedPrefillGate.decodeStepsBeforePrefillSlice(
                lastPrefillSliceMs: 1.2, lastDecodeStepMs: 1.1, prefillCursor: 512
            ),
            1
        )
    }

    func testBatchRooflineNonFiniteGuardsAndRoundRobinHysteresis() {
        // Non-finite inputs (+Inf, -Inf, NaN) clamp safely without producing NaN latencies.
        let infGeom = QWBatchRooflineGeometry(
            sharedTrunkBytes: .infinity,
            perExpertBytes: .nan,
            kvBytesPerToken: .infinity,
            drafterStepBytes: -.infinity,
            lmHeadBytes: .infinity,
            dramBandwidthBps: .infinity,
            drafterKind: .blockDiffusion,
            maxDrafts: 7
        )
        XCTAssertTrue(infGeom.sharedTrunkBytes.isFinite && infGeom.sharedTrunkBytes == 0)
        XCTAssertTrue(infGeom.kvBytesPerToken.isFinite && infGeom.kvBytesPerToken == 0)
        XCTAssertTrue(infGeom.dramBandwidthBps.isFinite && infGeom.dramBandwidthBps >= 1e9)
        XCTAssertTrue(infGeom.kvScanMs(totalKVTokens: 65_536).isFinite)
        XCTAssertTrue(infGeom.priorTrunkBaseMs(rows: 4, isStochastic: false).isFinite)

        // Symmetric Schmitt-trigger hysteresis holds round-robin for 4 consecutive borderline losses before exiting.
        let rrSel = QWBatchExecutionModeSelector(geometry: QWBatchRooflineGeometry(
            sharedTrunkBytes: 12.0e9, numExperts: 0, expertsPerTok: 0, perExpertBytes: 0,
            drafterStepBytes: 250e6, lmHeadBytes: 400e6, vocabSize: 151_936, numLayers: 40,
            dramBandwidthBps: 585e9, drafterKind: .blockDiffusion, maxDrafts: 7
        ))
        rrSel.observeBatchStep(rows: 2, isStochastic: false, ms: 30.0)
        for _ in 0..<4 {
            rrSel.observeSingleSpecStep(slotID: 1, isStochastic: false, roundMs: 25.0, accepted: 4, proposed: 7)
        }
        // Round-robin enters cleanly (~200 tok/s vs ~66.7 tok/s batched).
        XCTAssertEqual(
            rrSel.selectMode(slotIDs: [1, 2], packedDraftsPerSlot: [0, 0], isStochastic: false,
                             supportsBatched: true, supportsPacked: false, supportsRoundRobin: true),
            .speculativeRoundRobin
        )
        // Drive batched faster (~222 tok/s vs ~180 tok/s RR) -> hysteresis holds for 3 waves, exits on 4th.
        // Verify mutateHysteresis: false peers inside wave 3 (streak=3) stay unified on RR and do NOT double-increment!
        for _ in 0..<8 { rrSel.observeBatchStep(rows: 2, isStochastic: false, ms: 8.0) }
        for _ in 0..<3 {
            XCTAssertEqual(
                rrSel.selectMode(slotIDs: [1, 2], packedDraftsPerSlot: [0, 0], isStochastic: false,
                                 supportsBatched: true, supportsPacked: false, supportsRoundRobin: true,
                                 mutateHysteresis: true),
                .speculativeRoundRobin
            )
            for _ in 0..<2 {
                XCTAssertEqual(
                    rrSel.selectMode(slotIDs: [1, 2], packedDraftsPerSlot: [0, 0], isStochastic: false,
                                     supportsBatched: true, supportsPacked: false, supportsRoundRobin: true,
                                     mutateHysteresis: false),
                    .speculativeRoundRobin,
                    "read-only wave peer must see the same streak as wave leader without off-by-one increment"
                )
            }
        }
        XCTAssertEqual(
            rrSel.selectMode(slotIDs: [1, 2], packedDraftsPerSlot: [0, 0], isStochastic: false,
                             supportsBatched: true, supportsPacked: false, supportsRoundRobin: true,
                             mutateHysteresis: true),
            .batched
        )
        XCTAssertEqual(
            rrSel.selectMode(slotIDs: [1, 2], packedDraftsPerSlot: [0, 0], isStochastic: false,
                             supportsBatched: true, supportsPacked: false, supportsRoundRobin: true,
                             mutateHysteresis: false),
            .batched, "read-only peer after 4th wave transition sees .batched cleanly"
        )

        // Packed read-only probe (supportsPacked: true, mutateHysteresis: false) must not consume warmProbeGranted or exit hysteresis.
        let pkSel = QWBatchExecutionModeSelector(geometry: QWBatchRooflineGeometry(
            sharedTrunkBytes: 16.0e9, kvBytesPerToken: 0,
            drafterStepBytes: 750e6, lmHeadBytes: 827e6, vocabSize: 151_936, numLayers: 64,
            dramBandwidthBps: 585e9, drafterKind: .blockDiffusion, maxDrafts: 7
        ))
        pkSel.observeBatchStep(rows: 2, isStochastic: false, ms: 40.0)
        pkSel.observePackedStep(
            batchSize: 2, totalDrafts: 6, isStochastic: false, ms: 95.0,
            slotObservations: [
                QWBatchSlotSpecObservation(slotID: 1, accepted: 1, proposed: 3),
                QWBatchSlotSpecObservation(slotID: 2, accepted: 1, proposed: 3),
            ]
        )
        // Borderline step-1 probe (~96% of batched): read-only probes must NOT consume warmProbeGranted.
        for _ in 0..<3 {
            XCTAssertEqual(
                pkSel.selectMode(slotIDs: [1, 2], packedDraftsPerSlot: [3, 3], isStochastic: false,
                                 supportsBatched: true, supportsPacked: true, supportsRoundRobin: false,
                                 mutateHysteresis: false),
                .packedSpeculative, "read-only packed probe must not consume warmProbeGranted"
            )
        }
        // First mutating call consumes warmProbeGranted; second mutating call with same step-1 sample exits.
        XCTAssertEqual(
            pkSel.selectMode(slotIDs: [1, 2], packedDraftsPerSlot: [3, 3], isStochastic: false,
                             supportsBatched: true, supportsPacked: true, supportsRoundRobin: false,
                             mutateHysteresis: true),
            .packedSpeculative
        )
        XCTAssertEqual(
            pkSel.selectMode(slotIDs: [1, 2], packedDraftsPerSlot: [3, 3], isStochastic: false,
                             supportsBatched: true, supportsPacked: true, supportsRoundRobin: false,
                             mutateHysteresis: true),
            .batched
        )
    }
}
