// QWSlotPinnedLRUStoreReconfigureTests.swift — Tests reconfigure shrink/grow/zero-purge and removeAll.
import Foundation
import XCTest
@testable import QWCore

final class QWSlotPinnedLRUStoreReconfigureTests: XCTestCase {
    func testReconfigureShrinkRespectsStrictLimitAndTwoPassPriorityOutsideLock() {
        let store = QWSlotPinnedLRUStore<String, Int>(byteLimit: 1000, entryLimit: 10, maxSlots: 4, rootPrefixTokenCount: 4)
        var evicted: [(String, Int)] = []
        store.onEvict = { key, entry in
            // Verify callback runs outside the lock so re-entrant reads do not deadlock.
            XCTAssertFalse(store.contains(key))
            evicted.append((key, entry.charge))
        }

        // Unslotted (non-protected), slot-0 protected, and shared-base entries.
        XCTAssertTrue(store.store(key: "plain-old", value: 1, charge: 100, tokenCount: 10))
        XCTAssertTrue(store.store(key: "slot0-last", value: 2, charge: 100, tokenCount: 12, slot: 0, history: Array(0..<12)))
        XCTAssertTrue(store.store(key: "shared-base", value: 3, charge: 100, tokenCount: 8, isSharedBase: true))
        XCTAssertTrue(store.store(key: "plain-new", value: 4, charge: 100, tokenCount: 14))
        XCTAssertEqual(store.count, 4)
        XCTAssertEqual(store.chargedBytes, 400)

        // Exact boundary (entryLimit: 4, byteLimit: 400) must not evict (strict >).
        store.reconfigure(byteLimit: 400, entryLimit: 4)
        XCTAssertEqual(store.count, 4)
        XCTAssertTrue(evicted.isEmpty)

        // Shrink to 2 entries / 200 bytes: evicts plain-old and plain-new first; slot0-last & shared-base remain.
        store.reconfigure(byteLimit: 200, entryLimit: 2)
        XCTAssertEqual(evicted.map(\.0), ["plain-old", "plain-new"])
        XCTAssertEqual(store.count, 2)
        XCTAssertEqual(store.chargedBytes, 200)
        XCTAssertTrue(store.contains("slot0-last"))
        XCTAssertTrue(store.contains("shared-base"))

        // Shrink further to byteLimit: 100 -> pass 2 evicts slot0-last; shared-base remains pinned.
        store.reconfigure(byteLimit: 100, entryLimit: 2)
        XCTAssertEqual(evicted.map(\.0), ["plain-old", "plain-new", "slot0-last"])
        XCTAssertEqual(store.count, 1)
        XCTAssertTrue(store.contains("shared-base"))
    }

    func testReconfigureGrowRetainsExistingAndAcceptsLargerEntries() {
        let store = QWSlotPinnedLRUStore<String, Int>(byteLimit: 200, entryLimit: 2, maxSlots: 2, rootPrefixTokenCount: 4)
        XCTAssertTrue(store.store(key: "a", value: 1, charge: 100, tokenCount: 5))
        XCTAssertTrue(store.store(key: "b", value: 2, charge: 100, tokenCount: 6))
        XCTAssertFalse(store.store(key: "too-big", value: 3, charge: 250, tokenCount: 7))

        store.reconfigure(byteLimit: 600, entryLimit: 5)
        XCTAssertEqual(store.byteLimit, 600)
        XCTAssertEqual(store.entryLimit, 5)
        XCTAssertEqual(store.count, 2)
        XCTAssertTrue(store.store(key: "c", value: 4, charge: 250, tokenCount: 7))
        XCTAssertEqual(store.count, 3)
        XCTAssertEqual(store.chargedBytes, 450)
    }

    func testReconfigureZeroPurgesAllIncludingSharedAndFiresOnEvictOutsideLock() {
        let store = QWSlotPinnedLRUStore<String, Int>(byteLimit: 512, entryLimit: 8, maxSlots: 2, rootPrefixTokenCount: 4)
        var evicted: [String] = []
        store.onEvict = { key, _ in
            XCTAssertFalse(store.isEnabled)
            XCTAssertEqual(store.count, 0)
            evicted.append(key)
        }
        XCTAssertTrue(store.store(key: "slot0", value: 1, charge: 64, tokenCount: 8, slot: 0, history: Array(0..<8)))
        XCTAssertTrue(store.store(key: "shared", value: 2, charge: 64, tokenCount: 4, isSharedBase: true))

        store.reconfigure(byteLimit: 0, entryLimit: 4)
        XCTAssertFalse(store.isEnabled)
        XCTAssertEqual(store.byteLimit, 0)
        XCTAssertEqual(store.entryLimit, 4)
        XCTAssertEqual(store.count, 0)
        XCTAssertEqual(store.chargedBytes, 0)
        XCTAssertFalse(store.hasSharedBase)
        XCTAssertFalse(store.isProtectedLastKey("slot0"))
        XCTAssertEqual(Set(evicted), Set(["slot0", "shared"]))
    }

    func testRemoveAllClearsEntriesMetadataAndFiresOnRemoveWithoutOnEvict() {
        let store = QWSlotPinnedLRUStore<String, Int>(byteLimit: 512, entryLimit: 8, maxSlots: 2, rootPrefixTokenCount: 4)
        var evicted = 0
        var removed: Set<String> = []
        store.onEvict = { _, _ in evicted += 1 }
        store.onRemove = { key in removed.insert(key) }

        let h0: [Int64] = [1, 2, 3, 4, 5, 6]
        XCTAssertTrue(store.store(key: "k1", value: 1, charge: 64, tokenCount: 6, slot: 0, rootHash: 42, history: h0, isBranchCheckpoint: true))
        XCTAssertTrue(store.store(key: "k2", value: 2, charge: 64, tokenCount: 4, isSharedBase: true))
        XCTAssertEqual(store.sharedBranchPrefixLength(for: [1, 2, 3, 4, 7, 8]), 4)

        store.removeAll()
        XCTAssertEqual(evicted, 0)
        XCTAssertEqual(removed, Set(["k1", "k2"]))
        XCTAssertEqual(store.count, 0)
        XCTAssertEqual(store.chargedBytes, 0)
        XCTAssertTrue(store.order.isEmpty)
        XCTAssertFalse(store.hasSharedBase)
        XCTAssertFalse(store.isProtectedLastKey("k1"))
        XCTAssertNil(store.sharedBranchPrefixLength(for: [1, 2, 3, 4, 7, 8]))
    }

    func testReconfigureShrinkFallbackEvictsSharedBasesWhenBudgetRequires() {
        let store = QWSlotPinnedLRUStore<String, Int>(byteLimit: 500, entryLimit: 10, maxSlots: 2, rootPrefixTokenCount: 4)
        var evicted: [String] = []
        var removed: [String] = []
        store.onEvict = { key, _ in evicted.append(key) }
        store.onRemove = { key in removed.append(key) }

        XCTAssertTrue(store.store(key: "shared-old", value: 1, charge: 120, tokenCount: 4, isSharedBase: true))
        XCTAssertTrue(store.store(key: "shared-new", value: 2, charge: 120, tokenCount: 4, isSharedBase: true))
        XCTAssertTrue(store.store(key: "slot0-last", value: 3, charge: 100, tokenCount: 8, slot: 0, history: Array(0..<8)))
        XCTAssertEqual(store.chargedBytes, 340)

        // Shrink below shared-base footprint: pass 2 evicts slot0-last, pass 3 evicts shared-old to fit 120 B.
        store.reconfigure(byteLimit: 150, entryLimit: 4)
        XCTAssertEqual(store.count, 1)
        XCTAssertEqual(store.chargedBytes, 120)
        XCTAssertFalse(store.contains("slot0-last"))
        XCTAssertFalse(store.contains("shared-old"))
        XCTAssertTrue(store.contains("shared-new"))
        XCTAssertEqual(evicted, ["slot0-last", "shared-old"])
        XCTAssertEqual(removed, ["slot0-last", "shared-old"])

        // Entry-limit shrink with shared bases only: pass 3 brings count down to entryLimit.
        XCTAssertTrue(store.store(key: "shared-a", value: 4, charge: 10, tokenCount: 4, isSharedBase: true))
        XCTAssertTrue(store.store(key: "shared-b", value: 5, charge: 10, tokenCount: 4, isSharedBase: true))
        XCTAssertEqual(store.count, 3)
        store.reconfigure(byteLimit: 150, entryLimit: 1)
        XCTAssertEqual(store.count, 1)
        XCTAssertLessThanOrEqual(store.chargedBytes, 150)
        XCTAssertTrue(store.contains("shared-b"))
    }

    func testOnRemoveCallbacksRunOutsideLockWithoutCrossThreadDeadlock() {
        let store = QWSlotPinnedLRUStore<String, Int>(byteLimit: 512, entryLimit: 8, maxSlots: 2, rootPrefixTokenCount: 4)
        let queue = DispatchQueue(label: "qw.lru.reentrant.test")
        var observedOutsideLock: [String] = []
        store.onRemove = { key in
            // Cross-thread read deadlocks if the store lock is held during onRemove.
            let isStillPresent = queue.sync { store.contains(key) }
            XCTAssertFalse(isStillPresent)
            observedOutsideLock.append(key)
        }

        XCTAssertTrue(store.store(key: "a", value: 1, charge: 64, tokenCount: 4))
        XCTAssertTrue(store.store(key: "b", value: 2, charge: 64, tokenCount: 4))
        XCTAssertTrue(store.store(key: "c", value: 3, charge: 64, tokenCount: 4, isSharedBase: true))

        store.forget("a")
        XCTAssertEqual(observedOutsideLock, ["a"])

        store.removeSharedBaseEntries()
        XCTAssertEqual(observedOutsideLock, ["a", "c"])

        store.removeAll()
        XCTAssertEqual(observedOutsideLock, ["a", "c", "b"])
    }

    func testMakeRoomEvictsBranchCheckpointsIncrementallyBeforeActiveSlots() {
        let store = QWSlotPinnedLRUStore<String, Int>(byteLimit: 3880, entryLimit: 32, maxSlots: 4, rootPrefixTokenCount: 4)
        XCTAssertTrue(store.store(key: "slot0", value: 1, charge: 1450, tokenCount: 97_487, slot: 0, history: Array(0..<10)))
        for idx in 1...5 {
            XCTAssertTrue(store.store(
                key: "anchor-\(idx)", value: 10 + idx, charge: 74, tokenCount: 20_000 * idx,
                slot: nil, isBranchCheckpoint: true
            ))
        }
        XCTAssertTrue(store.store(key: "slot1", value: 2, charge: 1450, tokenCount: 97_501, slot: 1, history: Array(100..<110)))
        XCTAssertEqual(store.chargedBytes, 3270)

        // Incoming 1450 needs 840 bytes; Pass 2 incrementally evicts all 5 stale branch checkpoints (370 B)
        // before Pass 3 evicts slot0, leaving zero stale branch clutter alongside surviving slot1 and slot2.
        XCTAssertTrue(store.store(key: "slot2", value: 3, charge: 1450, tokenCount: 97_511, slot: 2, history: Array(200..<210)))
        XCTAssertFalse(store.contains("slot0"))
        XCTAssertTrue(store.contains("slot1"))
        XCTAssertTrue(store.contains("slot2"))
        for idx in 1...5 {
            XCTAssertFalse(store.contains("anchor-\(idx)"), "stale branch anchor-\(idx) must evict before active slots")
        }
        XCTAssertEqual(store.chargedBytes, 2900)
    }

    func testMakeRoomIncrementalBranchEvictionSavesLargeActiveSlotWhenPairedWithShortSlot() {
        // Reproduces qwg.log:L461885: stale 74-unit branches + short slot cover deficit so large active slot survives.
        let store = QWSlotPinnedLRUStore<String, Int>(byteLimit: 4096, entryLimit: 32, maxSlots: 4, rootPrefixTokenCount: 4)
        XCTAssertTrue(store.store(key: "shared", value: 0, charge: 813, tokenCount: 32_723, isSharedBase: true))
        XCTAssertTrue(store.store(key: "s3-large", value: 1, charge: 2459, tokenCount: 105_600, slot: 0, history: Array(0..<10)))
        XCTAssertTrue(store.store(key: "s4-short", value: 2, charge: 300, tokenCount: 512, slot: 1, history: Array(50..<60)))
        for idx in 1...5 {
            XCTAssertTrue(store.store(
                key: "branch-\(idx)", value: 10 + idx, charge: 74, tokenCount: 10_000 * idx,
                slot: nil, isBranchCheckpoint: true
            ))
        }
        XCTAssertEqual(store.chargedBytes, 3942)

        // Incoming 600 needs 446 (> 370 branch bytes). Incremental Pass 2 evicts all 5 branches (370),
        // then Pass 3 evicts only s4-short (300), preserving s3-large (2459) and shared base (813).
        XCTAssertTrue(store.store(key: "s2-new", value: 3, charge: 600, tokenCount: 20_000, slot: 2, history: Array(200..<210)))
        XCTAssertTrue(store.contains("shared"))
        XCTAssertTrue(store.contains("s3-large"))
        XCTAssertTrue(store.contains("s2-new"))
        XCTAssertFalse(store.contains("s4-short"))
        for idx in 1...5 {
            XCTAssertFalse(store.contains("branch-\(idx)"))
        }

        // Unslotted (slot: nil) stores must also prefer evicting a newer short (<1024 tok) slot over an older large slot.
        let unslottedStore = QWSlotPinnedLRUStore<String, Int>(byteLimit: 3600, entryLimit: 32, maxSlots: 4, rootPrefixTokenCount: 4)
        XCTAssertTrue(unslottedStore.store(key: "shared", value: 0, charge: 800, tokenCount: 32_723, isSharedBase: true))
        XCTAssertTrue(unslottedStore.store(key: "slot0-large", value: 1, charge: 2400, tokenCount: 105_600, slot: 0, history: Array(0..<10)))
        XCTAssertTrue(unslottedStore.store(key: "slot1-short", value: 2, charge: 300, tokenCount: 512, slot: 1, history: Array(50..<60)))
        XCTAssertTrue(unslottedStore.store(key: "mid-ckpt", value: 3, charge: 250, tokenCount: 40_000, slot: nil, isBranchCheckpoint: true))
        XCTAssertTrue(unslottedStore.contains("shared"))
        XCTAssertTrue(unslottedStore.contains("slot0-large"), "unslotted store must prefer evicting short slot over older large slot")
        XCTAssertFalse(unslottedStore.contains("slot1-short"))
        XCTAssertTrue(unslottedStore.contains("mid-ckpt"))
    }

    func testMakeRoomEvictsBranchCheckpointsWhenTheyAloneSatisfyDeficit() {
        let store = QWSlotPinnedLRUStore<String, Int>(byteLimit: 2970, entryLimit: 32, maxSlots: 4, rootPrefixTokenCount: 4)
        XCTAssertTrue(store.store(key: "slot0", value: 1, charge: 1450, tokenCount: 97_487, slot: 0, history: Array(0..<10)))
        for idx in 1...5 {
            XCTAssertTrue(store.store(
                key: "anchor-\(idx)", value: 10 + idx, charge: 11, tokenCount: 20_000 * idx,
                slot: nil, isBranchCheckpoint: true
            ))
        }
        XCTAssertTrue(store.store(key: "slot1", value: 2, charge: 1450, tokenCount: 97_501, slot: 1, history: Array(100..<110)))

        // Incoming 20 bytes needs 5 bytes (<= 55 branch bytes): Pass 2 evicts 1 oldest anchor, keeping both full slots.
        XCTAssertTrue(store.store(key: "anchor-6", value: 16, charge: 20, tokenCount: 97_472, slot: nil, isBranchCheckpoint: true))
        XCTAssertTrue(store.contains("slot0"))
        XCTAssertTrue(store.contains("slot1"))
        XCTAssertFalse(store.contains("anchor-1"))
        for idx in 2...6 {
            XCTAssertTrue(store.contains("anchor-\(idx)"))
        }
    }

    func testMakeRoomEvictsAllBranchCheckpointsThenBothSlotsWhenIncomingNeedsFullBudget() {
        let store = QWSlotPinnedLRUStore<String, Int>(byteLimit: 3000, entryLimit: 32, maxSlots: 4, rootPrefixTokenCount: 4)
        XCTAssertTrue(store.store(key: "slot0", value: 1, charge: 1450, tokenCount: 97_487, slot: 0, history: Array(0..<10)))
        for idx in 1...5 {
            XCTAssertTrue(store.store(
                key: "anchor-\(idx)", value: 10 + idx, charge: 11, tokenCount: 20_000 * idx,
                slot: nil, isBranchCheckpoint: true
            ))
        }
        XCTAssertTrue(store.store(key: "slot1", value: 2, charge: 1450, tokenCount: 97_501, slot: 1, history: Array(100..<110)))

        // Incoming 2960 needs 2915 bytes: Pass 2 clears all 5 anchors (55 B), Pass 3 clears both full slots.
        XCTAssertTrue(store.store(key: "huge", value: 9, charge: 2960, tokenCount: 120_000, slot: 2, history: Array(300..<310)))
        XCTAssertFalse(store.contains("slot0"))
        XCTAssertFalse(store.contains("slot1"))
        for idx in 1...5 {
            XCTAssertFalse(store.contains("anchor-\(idx)"))
        }
        XCTAssertTrue(store.contains("huge"))
        XCTAssertEqual(store.chargedBytes, 2960)
    }

    func testReconfigureEvictsBranchCheckpointsBeforeActiveSlotsAndEvictOldestProtectsActiveSlots() {
        let store = QWSlotPinnedLRUStore<String, Int>(byteLimit: 3000, entryLimit: 16, maxSlots: 4, rootPrefixTokenCount: 4)
        XCTAssertTrue(store.store(key: "slot0", value: 1, charge: 1450, tokenCount: 90_000, slot: 0, history: Array(0..<10)))
        XCTAssertTrue(store.store(key: "anchor-1", value: 2, charge: 11, tokenCount: 24_000, slot: nil, isBranchCheckpoint: true))
        XCTAssertTrue(store.store(key: "anchor-2", value: 3, charge: 11, tokenCount: 48_000, slot: nil, isBranchCheckpoint: true))
        XCTAssertTrue(store.store(key: "slot1", value: 4, charge: 1450, tokenCount: 95_000, slot: 1, history: Array(50..<60)))

        // Shrinking to 1600 needs 1322 bytes: Pass 2 evicts anchor-1..2 first, Pass 3 evicts slot0, keeping slot1.
        store.reconfigure(byteLimit: 1600)
        XCTAssertFalse(store.contains("anchor-1"))
        XCTAssertFalse(store.contains("anchor-2"))
        XCTAssertFalse(store.contains("slot0"))
        XCTAssertTrue(store.contains("slot1"))

        // Adding fresh branch anchors and calling evictOldest still evicts unpinned anchors ahead of active slots.
        XCTAssertTrue(store.store(key: "anchor-3", value: 5, charge: 11, tokenCount: 30_000, slot: nil, isBranchCheckpoint: true))
        XCTAssertTrue(store.evictOldest())
        XCTAssertFalse(store.contains("anchor-3"))
        XCTAssertTrue(store.contains("slot1"))
        XCTAssertTrue(store.evictOldest())
        XCTAssertFalse(store.contains("slot1"))
    }

    func testColdStoreTouchRefreshesMtimeSoHotEntrySurvivesMakeRoom() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qw-cold-touch-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let hot = dir.appendingPathComponent("fn_entry_0000000000000001_100.qwcache")
        let stale = dir.appendingPathComponent("fn_entry_0000000000000002_200.qwcache")
        let newer = dir.appendingPathComponent("fn_entry_0000000000000003_300.qwcache")
        for (url, ts) in [(hot, 1_000.0), (stale, 1_100.0), (newer, 1_200.0)] {
            try Data(repeating: 7, count: 100).write(to: url)
            QWPrefixColdStore.touch(url, now: Date(timeIntervalSince1970: ts))
        }
        // Touch the oldest entry so it becomes freshest in cold SSD LRU order.
        QWPrefixColdStore.touch(hot, now: Date(timeIntervalSince1970: 2_000.0))

        QWPrefixColdStore.makeRoom(in: dir, for: 100, limit: 300)
        let remaining = try FileManager.default.contentsOfDirectory(atPath: dir.path).sorted()
        XCTAssertEqual(remaining, [hot.lastPathComponent, newer.lastPathComponent].sorted())
    }

    func testResolveSlotReusesSlotOnNMinusOneDivergenceWithoutLeakingOrEvictingCheckpoints() {
        let store = QWSlotPinnedLRUStore<String, Int>(byteLimit: 4000, entryLimit: 32, maxSlots: 4, rootPrefixTokenCount: 128)
        let root: UInt64 = 0xCAFE_BABE
        for idx in 1...3 {
            XCTAssertTrue(store.store(
                key: "ckpt-\(idx)", value: idx, charge: 114, tokenCount: 128 * idx,
                slot: nil, rootHash: root, isBranchCheckpoint: true
            ))
        }

        let lengths = [500, 600, 700, 800, 900, 1000]
        var prevHistory: [Int64] = []
        var entryHistory: [String: [Int64]] = [:]
        var assignedSlots: [Int] = []
        for (turn, length) in lengths.enumerated() {
            let history: [Int64]
            if turn == 0 {
                history = (0..<length).map { Int64(1000 + $0) }
            } else {
                var next = Array(prevHistory.dropLast())
                next.append(Int64(900_000 + turn))
                next.append(contentsOf: (next.count..<length).map { Int64(1000 * (turn + 1) + $0) })
                history = next
            }
            let slot = store.resolveSlot(rootHash: root, history: history) { key, count in
                guard let stored = entryHistory[key], stored.count >= count else { return false }
                return history.starts(with: stored.prefix(count))
            }
            assignedSlots.append(slot)
            store.prepareSlotForStore(slot: slot, history: history, incomingBytes: 1000) { key, count in
                guard let stored = entryHistory[key], stored.count >= count else { return false }
                return history.starts(with: stored.prefix(count))
            }
            let key = "turn-\(turn)"
            entryHistory[key] = history
            XCTAssertTrue(store.store(key: key, value: 100 + turn, charge: 1000, tokenCount: length, slot: slot, rootHash: root, history: history))
            prevHistory = history
        }

        XCTAssertEqual(assignedSlots, Array(repeating: 0, count: 6))
        XCTAssertEqual(store.evictions, 0)
        for idx in 1...3 { XCTAssertTrue(store.contains("ckpt-\(idx)")) }
        XCTAssertEqual(store.count, 4)
        XCTAssertTrue(store.contains("turn-5"))
        XCTAssertEqual(store.chargedBytes, 1000 + 3 * 114)
    }

    func testResolveSlotReusesSlotAfterPostDecodeStrippedThinkingAndPreservesParallelBranches() {
        let store = QWSlotPinnedLRUStore<String, Int>(byteLimit: 4000, entryLimit: 32, maxSlots: 4, rootPrefixTokenCount: 128)
        let root: UInt64 = 0x1234_5678
        let prompt = (0..<500).map { Int64(10 + $0) }
        let postDecode = prompt + (0..<150).map { Int64(50_000 + $0) }
        var histByKey: [String: [Int64]] = [:]

        func matches(_ hist: [Int64]) -> (String, Int) -> Bool {
            { key, count in
                guard let stored = histByKey[key], stored.count >= count else { return false }
                return hist.starts(with: stored.prefix(count))
            }
        }

        let s0 = store.resolveSlot(rootHash: root, history: prompt, isContinuationOf: matches(prompt))
        store.prepareSlotForStore(slot: s0, history: prompt, incomingBytes: 800, isPrefixEntry: matches(prompt))
        histByKey["p0"] = prompt
        XCTAssertTrue(store.store(key: "p0", value: 1, charge: 800, tokenCount: prompt.count, slot: s0, rootHash: root, history: prompt))

        let sPost = store.resolveSlot(rootHash: root, history: postDecode, isContinuationOf: matches(postDecode))
        XCTAssertEqual(sPost, s0)
        store.prepareSlotForStore(slot: sPost, history: postDecode, incomingBytes: 900, isPrefixEntry: matches(postDecode))
        histByKey["pPost"] = postDecode
        XCTAssertTrue(store.store(key: "pPost", value: 2, charge: 900, tokenCount: postDecode.count, slot: sPost, rootHash: root, history: postDecode))
        store.forget("p0")

        // Turn 2 strips thinking and diverges at P-1 (499); _slotPriorTokenCount (500) keeps it on slot 0.
        var stripped = Array(prompt.dropLast())
        stripped.append(999_999)
        stripped.append(contentsOf: (0..<180).map { Int64(70_000 + $0) })
        let sStripped = store.resolveSlot(rootHash: root, history: stripped, isContinuationOf: matches(stripped))
        XCTAssertEqual(sStripped, s0)

        // Divergence of 32 tokens from prior prompt boundary still reuses slot 0 without evicting.
        var stripped32 = Array(prompt.dropLast(32))
        stripped32.append(888_888)
        stripped32.append(contentsOf: (0..<120).map { Int64(80_000 + $0) })
        let sStripped32 = store.resolveSlot(rootHash: root, history: stripped32, isContinuationOf: matches(stripped32))
        XCTAssertEqual(sStripped32, s0)

        // Parallel subagents sharing a 2,000-token system prompt + distinct 100-token user turns must NOT collapse.
        let branchStore = QWSlotPinnedLRUStore<String, Int>(byteLimit: 10_000, entryLimit: 32, maxSlots: 4, rootPrefixTokenCount: 128)
        let sysPrompt = (0..<2000).map { Int64(5 + $0) }
        var branchHist: [String: [Int64]] = [:]
        var branchSlots: [Int] = []
        for idx in 0..<4 {
            let h = sysPrompt + (0..<100).map { Int64(100_000 * (idx + 1) + $0) }
            let slot = branchStore.resolveSlot(rootHash: root, history: h) { key, count in
                guard let stored = branchHist[key], stored.count >= count else { return false }
                return h.starts(with: stored.prefix(count))
            }
            branchSlots.append(slot)
            let k = "agent-\(idx)"
            branchHist[k] = h
            XCTAssertTrue(branchStore.store(key: k, value: idx, charge: 500, tokenCount: h.count, slot: slot, rootHash: root, history: h))
        }
        XCTAssertEqual(branchSlots, [0, 1, 2, 3])
    }

    func testPrepareSlotForStoreForgetsSupersededFullKVAndRetainsCompactBaseLeavingPeerUntouched() {
        let mb = 1_048_576
        let store = QWSlotPinnedLRUStore<String, Int>(
            byteLimit: 6_144 * mb, entryLimit: 32, maxSlots: 4, rootPrefixTokenCount: 4
        )
        var histByKey: [String: [Int64]] = [:]
        func matches(_ hist: [Int64]) -> (String, Int) -> Bool {
            { key, count in
                guard let stored = histByKey[key], stored.count >= count else { return false }
                return hist.starts(with: stored.prefix(count))
            }
        }

        // Peer session A holds 3.5 GB on slot 0.
        let peerHist: [Int64] = [10, 11, 12, 13, 14, 15]
        histByKey["peer-175k"] = peerHist
        XCTAssertTrue(store.store(
            key: "peer-175k", value: 1, charge: 3_523 * mb, tokenCount: 175_127,
            slot: 0, rootHash: 0xAA, history: peerHist
        ))

        // Session B stores 119,929 tok (2.4 GB) then 121,207 tok (2.45 GB) on slot 1.
        let b1Hist: [Int64] = [20, 21, 22, 23, 24, 25]
        let b2Hist: [Int64] = [20, 21, 22, 23, 24, 25, 26, 27]
        let sB1 = store.resolveSlot(rootHash: 0xBB, history: b1Hist, isContinuationOf: matches(b1Hist))
        XCTAssertEqual(sB1, 1)
        store.prepareSlotForStore(slot: sB1, history: b1Hist, incomingBytes: 2_426 * mb, isPrefixEntry: matches(b1Hist))
        histByKey["b-119k"] = b1Hist
        XCTAssertTrue(store.store(
            key: "b-119k", value: 2, charge: 2_426 * mb, tokenCount: 119_929,
            slot: sB1, rootHash: 0xBB, history: b1Hist
        ))

        let sB2 = store.resolveSlot(rootHash: 0xBB, history: b2Hist, isContinuationOf: matches(b2Hist))
        XCTAssertEqual(sB2, 1)
        store.prepareSlotForStore(slot: sB2, history: b2Hist, incomingBytes: 2_451 * mb, isPrefixEntry: matches(b2Hist))
        XCTAssertFalse(store.contains("b-119k"), "Superseded full-KV entry must be forgotten immediately")
        histByKey["b-121k"] = b2Hist
        XCTAssertTrue(store.store(
            key: "b-121k", value: 3, charge: 2_451 * mb, tokenCount: 121_207,
            slot: sB2, rootHash: 0xBB, history: b2Hist
        ))
        XCTAssertTrue(store.contains("peer-175k"), "3.5 GB peer session must survive without self-duplication eviction")
        XCTAssertEqual(store.chargedBytes, (3_523 + 2_451) * mb)
        XCTAssertEqual(store.evictions, 0)

        // Compact 65 MB checkpoint on slot 2 IS retained as keepBaseKey across a 2.45 GB full-KV store when room allows.
        let compactStore = QWSlotPinnedLRUStore<String, Int>(
            byteLimit: 6_144 * mb, entryLimit: 32, maxSlots: 4, rootPrefixTokenCount: 4
        )
        let c1Hist: [Int64] = [30, 31, 32, 33, 34]
        let c2Hist: [Int64] = [30, 31, 32, 33, 34, 35, 36]
        histByKey["c-ckpt-65mb"] = c1Hist
        XCTAssertTrue(compactStore.store(
            key: "c-ckpt-65mb", value: 10, charge: 65 * mb, tokenCount: c1Hist.count,
            slot: 0, rootHash: 0xCC, history: c1Hist
        ))
        compactStore.prepareSlotForStore(slot: 0, history: c2Hist, incomingBytes: 2_451 * mb, isPrefixEntry: matches(c2Hist))
        histByKey["c-full-2451mb"] = c2Hist
        XCTAssertTrue(compactStore.store(
            key: "c-full-2451mb", value: 11, charge: 2_451 * mb, tokenCount: c2Hist.count,
            slot: 0, rootHash: 0xCC, history: c2Hist
        ))
        XCTAssertTrue(compactStore.contains("c-ckpt-65mb"))
        XCTAssertTrue(compactStore.contains("c-full-2451mb"))
        XCTAssertEqual(compactStore.chargedBytes, (65 + 2_451) * mb)
    }

    func testEvictIdleEntriesUsesInjectedClockSpillsUntouchedAndPreservesTouchedAndSharedBases() {
        final class TestClock: @unchecked Sendable {
            private let lock = NSLock()
            private var current: Date
            init(_ start: Date) { self.current = start }
            var now: Date { lock.withLock { current } }
            func advance(seconds: TimeInterval) { lock.withLock { current = current.addingTimeInterval(seconds) } }
        }

        let clock = TestClock(Date(timeIntervalSince1970: 1_000_000))
        let store = QWSlotPinnedLRUStore<String, Int>(
            byteLimit: 4096, entryLimit: 16, maxSlots: 4, rootPrefixTokenCount: 4,
            nowProvider: { clock.now }
        )
        var spilled: [(String, Int)] = []
        store.onEvict = { key, entry in
            spilled.append((key, entry.charge))
        }

        XCTAssertTrue(store.store(key: "shared-pack", value: 0, charge: 500, tokenCount: 8, isSharedBase: true))
        XCTAssertTrue(store.store(key: "stale-slot0", value: 1, charge: 800, tokenCount: 16, slot: 0, history: Array(0..<16)))
        XCTAssertTrue(store.store(key: "active-slot1", value: 2, charge: 900, tokenCount: 20, slot: 1, history: Array(10..<30)))

        clock.advance(seconds: 1_200)
        // Touch active-slot1 at t + 20m so its lastTouchedAt refreshes.
        XCTAssertNotNil(store.value(for: "active-slot1", touchOnHit: true))

        clock.advance(seconds: 600)
        // At t + 30m, evict entries idle >= 25m (cutoff = t + 5m -> 1_000_300).
        let cutoff = clock.now.addingTimeInterval(-1_500)
        let evictedCount = store.evictIdleEntries(olderThan: cutoff)
        XCTAssertEqual(evictedCount, 1)
        XCTAssertEqual(spilled.map(\.0), ["stale-slot0"])
        XCTAssertEqual(spilled.map(\.1), [800])
        XCTAssertFalse(store.contains("stale-slot0"))
        XCTAssertTrue(store.contains("active-slot1"))
        XCTAssertTrue(store.contains("shared-pack"))
        XCTAssertEqual(store.chargedBytes, 1_400)
    }
}

private extension QWSlotPinnedLRUStore {
    func isProtectedLastKey(_ key: Key, excludingSlot: Int? = nil) -> Bool {
        lock.withLock { isProtectedLastKeyLocked(key, excludingSlot: excludingSlot) }
    }
}
