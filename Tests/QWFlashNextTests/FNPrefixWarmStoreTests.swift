import XCTest
import QWAttn
@testable import QWCore
@testable import QWEngine

/// The warm tier of the HyperStream prefix cache: the RAM holds the hot
/// prefixes, the disk answers the ones it does not, and both stay inside
/// the limits the settings gave.
final class FNPrefixWarmStoreTests: XCTestCase {
    /// The name the disk uses for a saved prefix.
    private func entryName(tokens: [Int64], kvMode: FNKVStorageMode = .q4,
                            hasMTP: Bool = false) -> String {
        let hash = QWHyperStreamRuntime.fnPrefixHash(tokens: tokens[...], kvMode: kvMode, hasMTP: hasMTP)
        return String(format: "fn_entry_%016llx_%d.qwcache", hash, tokens.count)
    }

    func testTheTierCountsWhatItHolds() {
        let store = FNPrefixWarmStore(byteLimit: 1024)
        store.store(name: "fn_entry_0000000000000001_4.qwcache", blob: Data(repeating: 1, count: 100))
        store.store(name: "fn_entry_0000000000000002_8.qwcache", blob: Data(repeating: 2, count: 200))
        XCTAssertEqual(store.state.entries, 2)
        XCTAssertEqual(store.state.bytes, 300)
    }

    /// The RAM is the hot tier: the oldest entry goes when the limit is
    /// reached, so the newest prefixes are the ones it keeps.
    func testTheTierDropsItsOldestEntryWhenTheLimitIsReached() {
        let store = FNPrefixWarmStore(byteLimit: 250)
        store.store(name: "fn_entry_0000000000000001_4.qwcache", blob: Data(repeating: 1, count: 100))
        store.store(name: "fn_entry_0000000000000002_8.qwcache", blob: Data(repeating: 2, count: 100))
        store.store(name: "fn_entry_0000000000000003_12.qwcache", blob: Data(repeating: 3, count: 100))
        XCTAssertEqual(store.state.bytes, 200)
        XCTAssertNil(store.blob(name: "fn_entry_0000000000000001_4.qwcache"))
        XCTAssertNotNil(store.blob(name: "fn_entry_0000000000000002_8.qwcache"))
        XCTAssertNotNil(store.blob(name: "fn_entry_0000000000000003_12.qwcache"))
    }

    /// A hit makes an entry the newest one: the RAM keeps what is hot.
    func testTheTierKeepsWhatIsUsed() {
        let store = FNPrefixWarmStore(byteLimit: 250)
        store.store(name: "fn_entry_0000000000000001_4.qwcache", blob: Data(repeating: 1, count: 100))
        store.store(name: "fn_entry_0000000000000002_8.qwcache", blob: Data(repeating: 2, count: 100))
        _ = store.blob(name: "fn_entry_0000000000000001_4.qwcache")
        store.store(name: "fn_entry_0000000000000003_12.qwcache", blob: Data(repeating: 3, count: 100))
        XCTAssertNotNil(store.blob(name: "fn_entry_0000000000000001_4.qwcache"))
        XCTAssertNil(store.blob(name: "fn_entry_0000000000000002_8.qwcache"))
    }

    /// A prefix the RAM cannot hold lives on the disk, not in a tier
    /// that would break its own limit. It must not take a prefix that
    /// does fit with it.
    func testAPrefixBiggerThanTheLimitIsNotKept() {
        let store = FNPrefixWarmStore(byteLimit: 100)
        store.store(name: "fn_entry_0000000000000001_4.qwcache", blob: Data(repeating: 1, count: 100))
        store.store(name: "fn_entry_0000000000000002_8.qwcache", blob: Data(repeating: 2, count: 101))
        XCTAssertEqual(store.state.entries, 1)
        XCTAssertEqual(store.state.bytes, 100)
        XCTAssertNil(store.blob(name: "fn_entry_0000000000000002_8.qwcache"))
        XCTAssertNotNil(store.blob(name: "fn_entry_0000000000000001_4.qwcache"))
    }

    /// A limit of zero is no tier: the RAM holds nothing at all.
    func testATierWithoutRoomIsOff() {
        let store = FNPrefixWarmStore(byteLimit: 0)
        store.store(name: "fn_entry_0000000000000001_4.qwcache", blob: Data(repeating: 1, count: 10))
        XCTAssertFalse(store.isEnabled)
        XCTAssertEqual(store.state.entries, 0)
        XCTAssertNil(store.blob(name: "fn_entry_0000000000000001_4.qwcache"))
    }

    /// The tier answers with the longest prefix of this prompt it holds,
    /// and with nothing else.
    func testTheTierFindsTheLongestPrefixOfThePrompt() {
        let store = FNPrefixWarmStore(byteLimit: 4096)
        let prompt: [Int64] = [11, 22, 33, 44, 55, 66]
        store.store(name: entryName(tokens: Array(prompt.prefix(2))), blob: Data(repeating: 1, count: 10))
        store.store(name: entryName(tokens: Array(prompt.prefix(4))), blob: Data(repeating: 2, count: 10))
        let match = store.lookupWarmHit(exactName: "", history: prompt, rawHistory: prompt,
                                        kvMode: .q4, hasMTP: false, allowExact: false)
        XCTAssertEqual(match?.matchedTokens, 4)
        XCTAssertEqual(match?.value, Data(repeating: 2, count: 10))
    }

    /// A prefix of another prompt is not a prefix of this one, however
    /// many tokens it holds.
    func testTheTierDoesNotAnswerForAnotherPrompt() {
        let store = FNPrefixWarmStore(byteLimit: 4096)
        let other: [Int64] = [99, 98, 97, 96]
        store.store(name: entryName(tokens: other), blob: Data(repeating: 1, count: 10))
        let query: [Int64] = [11, 22, 33, 44]
        let match = store.lookupWarmHit(exactName: "", history: query, rawHistory: query,
                                        kvMode: .q4, hasMTP: false, allowExact: false)
        XCTAssertNil(match)
    }

    /// The tier names are the ones the server counts.
    func testTheTierNamesAreTheOnesTheServerCounts() {
        XCTAssertEqual(FNPrefixCacheTier.warmRAM.rawValue, "warm_ram")
        XCTAssertEqual(FNPrefixCacheTier.coldSSD.rawValue, "cold_ssd")
    }

    /// Warm and cold tiers are independently configurable: clamping warm RAM to 0 preserves Cold SSD.
    func testTheWarmLimitDecidesWhetherTheCacheRuns() {
        let ssdOnly = FNPrefixCacheTiers(warmByteLimit: 0, ssdByteLimit: 1024)
        XCTAssertTrue(ssdOnly.isEnabled)
        XCTAssertFalse(ssdOnly.hasWarmTier)
        XCTAssertTrue(ssdOnly.hasColdTier)
        XCTAssertEqual(ssdOnly.ssdByteLimit, 1024)
        XCTAssertFalse(FNPrefixCacheTiers(warmByteLimit: 0, ssdByteLimit: 0).isEnabled)
        let warmOnly = FNPrefixCacheTiers(warmByteLimit: 1024, ssdByteLimit: 0)
        XCTAssertTrue(warmOnly.isEnabled)
        XCTAssertTrue(warmOnly.hasWarmTier)
        XCTAssertFalse(warmOnly.hasColdTier)
        XCTAssertEqual(warmOnly.ssdByteLimit, 0)
        XCTAssertEqual(FNPrefixCacheTiers(warmByteLimit: 1024, ssdByteLimit: 2048).ssdByteLimit, 2048)
    }

    /// The cold tier is the overflow: it stays inside the limit, and the
    /// oldest prefixes go first.
    func testTheColdTierMakesRoomForTheNewPrefix() throws {
        let dir = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("fn-cache-room-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let names = ["fn_entry_0000000000000001_4.qwcache",
                     "fn_entry_0000000000000002_8.qwcache",
                     "fn_entry_0000000000000003_12.qwcache"]
        for (index, name) in names.enumerated() {
            let url = dir.appendingPathComponent(name)
            try Data(repeating: 1, count: 100).write(to: url)
            let date = Date(timeIntervalSince1970: 1_000 + TimeInterval(index))
            try FileManager.default.setAttributes([.modificationDate: date], ofItemAtPath: url.path)
        }
        // A directory that does not hold the cache's files is not counted.
        try Data(repeating: 1, count: 500).write(to: dir.appendingPathComponent("other.txt"))

        // Three prefixes of 100 bytes and a new one of 100 bytes do not
        // fit under 250 bytes: the two oldest go, the newest stays.
        QWHyperStreamRuntime.makeRoom(in: dir, for: 100, limit: 250)

        let left = try FileManager.default.contentsOfDirectory(atPath: dir.path).sorted()
        XCTAssertEqual(left, ["fn_entry_0000000000000003_12.qwcache", "other.txt"])
    }

    /// Each request slot's last entry is protected from eviction while the
    /// engine is running; older/non-last entries ("the rest") are evicted first.
    func testLastEntryPerRequestSlotIsProtectedWhileRestAreEvicted() {
        let store = FNPrefixWarmStore(byteLimit: 350)
        var evictedTokens: [Int] = []
        store.onEvict = { tokens, _ in evictedTokens.append(tokens) }

        let slot0Turn1 = (0..<160).map { Int64(1000 + $0) }
        let slot0Turn2 = slot0Turn1 + (0..<40).map { Int64(2000 + $0) }
        let slot0Root = FNPrefixWarmStore.rootHash(history: slot0Turn1, kvMode: .q8, hasMTP: true)
        let s0 = store.resolveSlot(rootHash: slot0Root, history: slot0Turn1, kvMode: .q8, hasMTP: true)

        let name0_1 = entryName(tokens: slot0Turn1, kvMode: .q8, hasMTP: true)
        store.prepareSlotForStore(slot: s0, rootHash: slot0Root, history: slot0Turn1,
                                  incomingBytes: 100, kvMode: .q8, hasMTP: true)
        store.store(name: name0_1, blob: Data(repeating: 1, count: 100), slot: s0, rootHash: slot0Root)

        // Advance Slot 0 to Turn 2: Turn 1 stays as the evictable base entry, Turn 2 becomes the protected last entry.
        let name0_2 = entryName(tokens: slot0Turn2, kvMode: .q8, hasMTP: true)
        store.prepareSlotForStore(slot: s0, rootHash: slot0Root, history: slot0Turn2,
                                  incomingBytes: 100, kvMode: .q8, hasMTP: true)
        store.store(name: name0_2, blob: Data(repeating: 2, count: 100), slot: s0, rootHash: slot0Root)
        XCTAssertTrue(store.isProtectedLastEntry(name0_2))
        XCTAssertFalse(store.isProtectedLastEntry(name0_1))
        XCTAssertEqual(evictedTokens, [], "In-place slot progression must not fire false eviction callbacks")

        // Touch Turn 1 so it is MORE recently used than Turn 2 in raw LRU order,
        // verifying that slot-last protection overrides raw LRU and keeps Turn 2!
        _ = store.blob(name: name0_1)

        // Now Slot 1 arrives needing 200 bytes (total would be 400 > 350 limit).
        // Slot 0's non-last entry (name0_1) must be evicted, while Slot 0's last entry (name0_2) is preserved.
        let slot1Turn1 = (0..<180).map { Int64(5000 + $0) }
        let slot1Root = FNPrefixWarmStore.rootHash(history: slot1Turn1, kvMode: .q8, hasMTP: true)
        let s1 = store.resolveSlot(rootHash: slot1Root, history: slot1Turn1, kvMode: .q8, hasMTP: true)
        XCTAssertNotEqual(s0, s1)
        let name1_1 = entryName(tokens: slot1Turn1, kvMode: .q8, hasMTP: true)
        store.prepareSlotForStore(slot: s1, rootHash: slot1Root, history: slot1Turn1,
                                  incomingBytes: 200, kvMode: .q8, hasMTP: true)
        store.store(name: name1_1, blob: Data(repeating: 3, count: 200), slot: s1, rootHash: slot1Root)

        XCTAssertNil(store.blob(name: name0_1), "Older non-last entry must be evicted first")
        XCTAssertNotNil(store.blob(name: name0_2), "Slot 0 last entry must not be evicted")
        XCTAssertNotNil(store.blob(name: name1_1), "Slot 1 last entry must be stored")
    }

    /// Five concurrent sessions (1 main agent + 4 subagents) sharing an identical 1,024-token
    /// system prompt must receive 5 distinct slots (0..<5) instead of colliding on Slot 0,
    /// with zero evictions and 100% cache hit rate on subsequent turns.
    func testConcurrentSubagentsSharingSystemPromptGetDistinctSlotsAndZeroEvictions() {
        let store = FNPrefixWarmStore(byteLimit: 10_000, maxSlots: 8)
        var evictedCount = 0
        store.onEvict = { _, _ in evictedCount += 1 }

        let sharedSystemPrompt: [Int64] = (0..<1024).map { Int64(100 + $0) }
        let root = FNPrefixWarmStore.rootHash(history: sharedSystemPrompt, kvMode: .f16, hasMTP: true)

        var assignedSlots: [Int] = []
        var turn1Histories: [[Int64]] = []
        for agentIdx in 0..<5 {
            let userTurn: [Int64] = (0..<128).map { Int64(10_000 * (agentIdx + 1) + $0) }
            let h1 = sharedSystemPrompt + userTurn
            turn1Histories.append(h1)

            let slot = store.resolveSlot(rootHash: root, history: h1, kvMode: .f16, hasMTP: true)
            assignedSlots.append(slot)
            let name1 = entryName(tokens: h1, kvMode: .f16, hasMTP: true)
            store.prepareSlotForStore(slot: slot, rootHash: root, history: h1,
                                      incomingBytes: 500, kvMode: .f16, hasMTP: true)
            store.store(name: name1, blob: Data(repeating: UInt8(agentIdx + 1), count: 500),
                        slot: slot, rootHash: root, history: h1)
        }

        XCTAssertEqual(Set(assignedSlots).count, 5, "All 5 concurrent sessions sharing a system prompt must get distinct slots")
        XCTAssertEqual(assignedSlots, [0, 1, 2, 3, 4])
        XCTAssertEqual(evictedCount, 0, "No evictions may occur when 5 concurrent sessions populate their Turn 1 slots")

        // Turn 2 for all 5 concurrent sessions: each must hit its own Turn 1 prefix and stay in its assigned slot.
        for agentIdx in 0..<5 {
            let h1 = turn1Histories[agentIdx]
            let turn2Delta: [Int64] = (0..<96).map { Int64(90_000 * (agentIdx + 1) + $0) }
            let h2 = h1 + turn2Delta

            let match = store.lookupWarmHit(exactName: "", history: h2, rawHistory: h2,
                                            kvMode: .f16, hasMTP: true, allowExact: false)
            XCTAssertEqual(match?.matchedTokens, h1.count, "Session \(agentIdx) Turn 2 must match its full Turn 1 checkpoint")

            let slot2 = store.resolveSlot(rootHash: root, history: h2, kvMode: .f16, hasMTP: true)
            XCTAssertEqual(slot2, assignedSlots[agentIdx], "Session \(agentIdx) Turn 2 must resolve to its existing slot")

            let name2 = entryName(tokens: h2, kvMode: .f16, hasMTP: true)
            store.prepareSlotForStore(slot: slot2, rootHash: root, history: h2,
                                      incomingBytes: 600, kvMode: .f16, hasMTP: true)
            store.store(name: name2, blob: Data(repeating: UInt8(10 + agentIdx), count: 600),
                        slot: slot2, rootHash: root, history: h2)
        }
        XCTAssertEqual(evictedCount, 0)
    }

    /// A shared base checkpoint (`isSharedBase: true`) for `system + tools` is preserved across
    /// multi-turn slot progressions so newly spawned subagents always hit the base prefix on Turn 1.
    func testSharedBaseCheckpointIsProtectedAndServesBranchingSubagents() {
        let store = FNPrefixWarmStore(byteLimit: 10_000, maxSlots: 8)
        let sharedBase: [Int64] = (0..<512).map { Int64(500 + $0) }
        let baseName = entryName(tokens: sharedBase, kvMode: .f16, hasMTP: true)
        store.store(name: baseName, blob: Data(repeating: 0xAA, count: 400),
                    slot: nil, rootHash: nil, history: sharedBase, isSharedBase: true)
        XCTAssertTrue(store.isSharedBaseEntry(baseName))
        XCTAssertTrue(store.contains(name: baseName))

        let root = FNPrefixWarmStore.rootHash(history: sharedBase, kvMode: .f16, hasMTP: true)
        for agentIdx in 0..<5 {
            let t1 = sharedBase + (0..<100).map { Int64(20_000 * (agentIdx + 1) + $0) }
            // Turn 1 of every subagent must hit the 512-token shared base checkpoint!
            let baseMatch = store.lookupWarmHit(exactName: "", history: t1, rawHistory: t1,
                                                kvMode: .f16, hasMTP: true, allowExact: false)
            XCTAssertEqual(baseMatch?.matchedTokens, sharedBase.count)
            XCTAssertEqual(baseMatch?.value, Data(repeating: 0xAA, count: 400))

            let s = store.resolveSlot(rootHash: root, history: t1, kvMode: .f16, hasMTP: true)
            let n1 = entryName(tokens: t1, kvMode: .f16, hasMTP: true)
            store.prepareSlotForStore(slot: s, rootHash: root, history: t1,
                                      incomingBytes: 500, kvMode: .f16, hasMTP: true)
            store.store(name: n1, blob: Data(repeating: 1, count: 500), slot: s, rootHash: root, history: t1)

            // Advance each subagent through Turn 2 and Turn 3 (which evicts superseded per-slot intermediates).
            let t2 = t1 + (0..<80).map { Int64(30_000 * (agentIdx + 1) + $0) }
            let n2 = entryName(tokens: t2, kvMode: .f16, hasMTP: true)
            store.prepareSlotForStore(slot: s, rootHash: root, history: t2,
                                      incomingBytes: 550, kvMode: .f16, hasMTP: true)
            store.store(name: n2, blob: Data(repeating: 2, count: 550), slot: s, rootHash: root, history: t2)

            let t3 = t2 + (0..<80).map { Int64(40_000 * (agentIdx + 1) + $0) }
            let n3 = entryName(tokens: t3, kvMode: .f16, hasMTP: true)
            store.prepareSlotForStore(slot: s, rootHash: root, history: t3,
                                      incomingBytes: 600, kvMode: .f16, hasMTP: true)
            store.store(name: n3, blob: Data(repeating: 3, count: 600), slot: s, rootHash: root, history: t3)
        }

        // A 6th subagent spawning later must still find the shared base checkpoint intact.
        let subagent6Turn1 = sharedBase + (0..<120).map { Int64(99_000 + $0) }
        let match6 = store.lookupWarmHit(exactName: "", history: subagent6Turn1, rawHistory: subagent6Turn1,
                                         kvMode: .f16, hasMTP: true, allowExact: false)
        XCTAssertEqual(match6?.matchedTokens, sharedBase.count)
        XCTAssertEqual(match6?.value, Data(repeating: 0xAA, count: 400))
    }

    func testOrderedPrefixCandidatesAndBranchCheckpointsSupportFallback() {
        let store = FNPrefixWarmStore(byteLimit: 8_000, maxSlots: 4)
        let p256 = (0..<256).map { Int64(100 + $0) }
        let p512 = p256 + (0..<256).map { Int64(1000 + $0) }
        let p700 = p512 + (0..<188).map { Int64(2000 + $0) }
        let root = FNPrefixWarmStore.rootHash(history: p700, kvMode: .q8, hasMTP: true)

        let n256 = entryName(tokens: p256, kvMode: .q8, hasMTP: true)
        let n512 = entryName(tokens: p512, kvMode: .q8, hasMTP: true)
        let n700 = entryName(tokens: p700, kvMode: .q8, hasMTP: true)
        store.store(name: n256, blob: Data(repeating: 1, count: 200), slot: nil, rootHash: nil,
                    history: p256, isSharedBase: false, isBranchCheckpoint: true)
        store.store(name: n512, blob: Data(repeating: 2, count: 200), slot: nil, rootHash: nil,
                    history: p512, isSharedBase: false, isBranchCheckpoint: true)
        let s0 = store.resolveSlot(rootHash: root, history: p700, kvMode: .q8, hasMTP: true)
        store.prepareSlotForStore(slot: s0, rootHash: root, history: p700, incomingBytes: 800, kvMode: .q8, hasMTP: true)
        store.store(name: n700, blob: Data(repeating: 3, count: 800), slot: s0, rootHash: root, history: p700)

        // Branching query diverging after 512 tokens sees both 512 and 256 ordered longest-first,
        // and fullCandidates(minTokens: 512) excludes p256 and returns candidates shortest-first.
        let query = p512 + (0..<120).map { Int64(9000 + $0) }
        let cands = store.orderedPrefixCandidates(history: query, rawHistory: query, kvMode: .q8, hasMTP: true)
        XCTAssertEqual(cands.map(\.hit.matchedTokens), [512, 256])
        let fullCands = store.fullCandidates(minTokens: 512).map(\.blob)
        XCTAssertEqual(fullCands.count, 2)
        XCTAssertEqual(fullCands.first, Data(repeating: 2, count: 200))
        XCTAssertEqual(fullCands.last, Data(repeating: 3, count: 800))
    }

    func testFullCandidatesExcludesRecurrentOnlyAndFiltersRootHash() {
        func makeHeaderBlob(tokenCount: UInt32, flags: UInt32, extraBytes: Int) -> Data {
            var hdr = QWHyperStreamRuntime.FNPrefixHeader(
                magic: QWHyperStreamRuntime.FNPrefixHeader.magic,
                version: QWHyperStreamRuntime.FNPrefixHeader.version,
                tokenCount: tokenCount, kvModeCode: 2, hasMTP: flags,
                lastArgmax: 1, mtpDraft: 2, vocabCount: 16, hiddenSize: 8, widthSize: 8, hcSize: 4
            )
            var out = Data(count: MemoryLayout<QWHyperStreamRuntime.FNPrefixHeader>.size + extraBytes)
            out.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
                guard let dst = raw.baseAddress else { return }
                withUnsafeBytes(of: &hdr) { (src: UnsafeRawBufferPointer) in
                    if let p = src.baseAddress { dst.copyMemory(from: p, byteCount: src.count) }
                }
            }
            return out
        }

        let store = FNPrefixWarmStore(byteLimit: 16_000, maxSlots: 4)
        let p512 = (0..<512).map { Int64(100 + $0) }
        let p768 = p512 + (0..<256).map { Int64(900 + $0) }
        let other768 = (0..<768).map { Int64(50_000 + $0) }
        let rootA = FNPrefixWarmStore.rootHash(history: p768, kvMode: .q8, hasMTP: true)
        let rootB = FNPrefixWarmStore.rootHash(history: other768, kvMode: .q8, hasMTP: true)

        let recBlob = makeHeaderBlob(tokenCount: 512, flags: 1 | QWHyperStreamRuntime.FNPrefixHeader.recurrentOnlyBit, extraBytes: 64)
        let fullA = makeHeaderBlob(tokenCount: 768, flags: 1, extraBytes: 256)
        let fullB = makeHeaderBlob(tokenCount: 768, flags: 1, extraBytes: 128)
        store.store(name: entryName(tokens: p512, kvMode: .q8, hasMTP: true), blob: recBlob,
                    slot: nil, rootHash: rootA, history: p512, isBranchCheckpoint: true)
        store.store(name: entryName(tokens: p768, kvMode: .q8, hasMTP: true), blob: fullA,
                    slot: 0, rootHash: rootA, history: p768)
        store.store(name: entryName(tokens: other768, kvMode: .q8, hasMTP: true), blob: fullB,
                    slot: 1, rootHash: rootB, history: other768)

        let filtered = store.fullCandidates(minTokens: 512, rootHash: rootA).map(\.blob)
        XCTAssertEqual(filtered.count, 1)
        XCTAssertEqual(filtered.first, fullA)
        XCTAssertTrue(store.isRecurrentOnly(name: entryName(tokens: p512, kvMode: .q8, hasMTP: true)))
        XCTAssertFalse(store.isNoLogits(name: entryName(tokens: p768, kvMode: .q8, hasMTP: true)))

        // Periodic checkpoint with noLogitsBit is tracked by isNoLogits and cleared when upgraded.
        let noLogitsBlob = makeHeaderBlob(
            tokenCount: 512,
            flags: 1 | QWHyperStreamRuntime.FNPrefixHeader.recurrentOnlyBit | QWHyperStreamRuntime.FNPrefixHeader.noLogitsBit,
            extraBytes: 64
        )
        let n512 = entryName(tokens: p512, kvMode: .q8, hasMTP: true)
        store.store(name: n512, blob: noLogitsBlob, slot: nil, rootHash: rootA, history: p512, isBranchCheckpoint: true)
        XCTAssertTrue(store.isNoLogits(name: n512))
        store.store(name: n512, blob: makeHeaderBlob(tokenCount: 512, flags: 1, extraBytes: 64), slot: 0, rootHash: rootA, history: p512)
        XCTAssertFalse(store.isNoLogits(name: n512))
        XCTAssertFalse(store.isRecurrentOnly(name: n512))

        // Header round-trip, file header read, and short-buffer guard.
        let parsed = fullA.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            raw.baseAddress.flatMap { QWHyperStreamRuntime.FNPrefixHeader.read(from: $0, count: raw.count) }
        }
        XCTAssertEqual(parsed?.tokenCount, 768)
        let tmpFile = FileManager.default.temporaryDirectory.appendingPathComponent("fn_hdr_\(UUID().uuidString).qwcache")
        defer { try? FileManager.default.removeItem(at: tmpFile) }
        try? fullA.write(to: tmpFile)
        XCTAssertEqual(QWHyperStreamRuntime.FNPrefixHeader.readFromFile(at: tmpFile)?.tokenCount, 768)
        let shortParsed = Data([1, 2, 3]).withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            raw.baseAddress.flatMap { QWHyperStreamRuntime.FNPrefixHeader.read(from: $0, count: raw.count) }
        }
        XCTAssertNil(shortParsed)
    }

    func testPlanSparsePeriodicCheckpointsCapsAtFourIncludesTailAnchorAndRespectsBudget() {
        let points97K = QWHyperStreamRuntime.planSparsePeriodicCheckpoints(
            matchedTokens: 0, firstVis: 97_511, promptCount: 97_511,
            fullBytes: 1_500 << 20, recurrentBytes: 65 << 20, activeTierBudget: 6 << 30
        )
        XCTAssertLessThanOrEqual(points97K.count, QWHyperStreamRuntime.maxHyperStreamPeriodicCheckpoints)
        XCTAssertFalse(points97K.isEmpty)
        XCTAssertEqual(points97K.last, 94_208)
        XCTAssertEqual(points97K, points97K.sorted())

        // Insufficient budget for full descendant + 2 recurrent checkpoints suppresses periodic saves.
        let tight = QWHyperStreamRuntime.planSparsePeriodicCheckpoints(
            matchedTokens: 0, firstVis: 97_511, promptCount: 97_511,
            fullBytes: 1_500 << 20, recurrentBytes: 65 << 20, activeTierBudget: 1_550 << 20
        )
        XCTAssertTrue(tight.isEmpty)

        // Short uncached suffix (< 8192 tokens) emits zero periodic checkpoints.
        let short = QWHyperStreamRuntime.planSparsePeriodicCheckpoints(
            matchedTokens: 92_000, firstVis: 97_511, promptCount: 97_511,
            fullBytes: 1_500 << 20, recurrentBytes: 65 << 20, activeTierBudget: 6 << 30
        )
        XCTAssertTrue(short.isEmpty)
    }

    func testPlanNearTailRecurrentCheckpointAlignsTo64AndRespectsExistingAndBudget() {
        let anchor10K = QWHyperStreamRuntime.planNearTailRecurrentCheckpoint(
            matchedTokens: 0, firstVis: 10_580, promptCount: 10_580,
            existingPoints: [4_096, 8_192],
            fullBytes: 310 << 20, recurrentBytes: 65 << 20, activeTierBudget: 4 << 30
        )
        XCTAssertEqual(anchor10K, 10_368)

        let anchor4K = QWHyperStreamRuntime.planNearTailRecurrentCheckpoint(
            matchedTokens: 0, firstVis: 4_196, promptCount: 4_196,
            existingPoints: [],
            fullBytes: 160 << 20, recurrentBytes: 65 << 20, activeTierBudget: 4 << 30
        )
        XCTAssertEqual(anchor4K, 3_968)

        // Existing checkpoint within [firstVis - 512, firstVis - 32) suppresses duplicate near-tail anchor.
        let alreadyCovered = QWHyperStreamRuntime.planNearTailRecurrentCheckpoint(
            matchedTokens: 0, firstVis: 10_580, promptCount: 10_580,
            existingPoints: [10_240],
            fullBytes: 310 << 20, recurrentBytes: 65 << 20, activeTierBudget: 4 << 30
        )
        XCTAssertNil(alreadyCovered)

        // Tight budget or short prompt/suffix suppresses the near-tail anchor cleanly.
        let tight = QWHyperStreamRuntime.planNearTailRecurrentCheckpoint(
            matchedTokens: 0, firstVis: 4_196, promptCount: 4_196,
            existingPoints: [],
            fullBytes: 160 << 20, recurrentBytes: 65 << 20, activeTierBudget: 200 << 20
        )
        XCTAssertNil(tight)
        let shortPrompt = QWHyperStreamRuntime.planNearTailRecurrentCheckpoint(
            matchedTokens: 0, firstVis: 512, promptCount: 512,
            existingPoints: [],
            fullBytes: 80 << 20, recurrentBytes: 65 << 20, activeTierBudget: 4 << 30
        )
        XCTAssertNil(shortPrompt)
    }

    func testWarmFullCandidatesReturnNamesAndTouchRefreshesDonorLRU() {
        let store = FNPrefixWarmStore(byteLimit: 1_000, maxSlots: 4)
        let donorTokens = (0..<512).map { Int64(100 + $0) }
        let rivalTokens = (0..<512).map { Int64(9_000 + $0) }
        let thirdTokens = (0..<512).map { Int64(20_000 + $0) }
        let donorRoot = FNPrefixWarmStore.rootHash(history: donorTokens, kvMode: .q8, hasMTP: true)
        let rivalRoot = FNPrefixWarmStore.rootHash(history: rivalTokens, kvMode: .q8, hasMTP: true)
        let thirdRoot = FNPrefixWarmStore.rootHash(history: thirdTokens, kvMode: .q8, hasMTP: true)

        let donorName = entryName(tokens: donorTokens, kvMode: .q8, hasMTP: true)
        let rivalName = entryName(tokens: rivalTokens, kvMode: .q8, hasMTP: true)
        let thirdName = entryName(tokens: thirdTokens, kvMode: .q8, hasMTP: true)
        store.store(name: donorName, blob: Data(repeating: 1, count: 400), slot: 0, rootHash: donorRoot, history: donorTokens)
        store.store(name: rivalName, blob: Data(repeating: 2, count: 400), slot: 1, rootHash: rivalRoot, history: rivalTokens)

        let candidates = store.fullCandidates(minTokens: 256, rootHash: donorRoot)
        XCTAssertEqual(candidates.map(\.name), [donorName])
        // Touching the sliced full donor refreshes its LRU order so rivalName evicts first.
        store.touch(name: candidates[0].name)
        store.store(name: thirdName, blob: Data(repeating: 3, count: 400), slot: 2, rootHash: thirdRoot, history: thirdTokens)
        XCTAssertTrue(store.contains(name: donorName))
        XCTAssertFalse(store.contains(name: rivalName))
        XCTAssertTrue(store.contains(name: thirdName))
    }

    func testRestoreDiagnosticsSuppressesBenignNoLogitsAndDedupesIOFailure() {
        var diag = QWHyperStreamRuntime.FNRestoreDiagnostics()
        diag.recordReject(
            tier: "warm RAM", tokenCount: 24_576,
            rejection: .init("exact match has no logits (periodic checkpoint)", isBenign: true)
        )
        XCTAssertNil(diag.unrecoveredFailureMessage, "benign exact noLogits skip must not warn on miss")

        // A substantive failure supersedes a prior benign skip.
        diag.recordReject(
            tier: "warm RAM", tokenCount: 97_472,
            rejection: .init("recurrent checkpoint has no surviving full KV donor")
        )
        XCTAssertEqual(
            diag.unrecoveredFailureMessage,
            "warm RAM (97472 tok): recurrent checkpoint has no surviving full KV donor"
        )

        // A later rejection does not overwrite the first substantive failure.
        diag.recordReject(tier: "cold SSD", tokenCount: 49_152, rejection: .init("truncated KV payload"))
        XCTAssertEqual(
            diag.unrecoveredFailureMessage,
            "warm RAM (97472 tok): recurrent checkpoint has no surviving full KV donor"
        )

        // Once an immediate I/O or GPU error was emitted, unrecoveredFailureMessage suppresses duplicate logging.
        diag.emittedIOFailure = true
        XCTAssertNil(diag.unrecoveredFailureMessage)
    }

    func testInFlightColdWriteTrackerOnlySyncsMatchingFilename() {
        let activeFile = "fn_entry_active_\(UUID().uuidString)_512.qwcache"
        let otherFile = "fn_entry_other_\(UUID().uuidString)_512.qwcache"
        let gate = DispatchSemaphore(value: 0)
        let entered = DispatchSemaphore(value: 0)
        let finished = DispatchSemaphore(value: 0)

        QWHyperStreamRuntime.beginInFlightColdWrite(activeFile)
        QWHyperStreamRuntime.ssdWriteQueue.async {
            entered.signal()
            gate.wait()
            QWHyperStreamRuntime.endInFlightColdWrite(activeFile)
            finished.signal()
        }
        entered.wait()

        // A different filename must not block behind the stalled write on ssdWriteQueue.
        QWHyperStreamRuntime.syncColdWriteIfInFlight(otherFile)

        // Releasing the gate lets the matching filename drain deterministically.
        gate.signal()
        QWHyperStreamRuntime.syncColdWriteIfInFlight(activeFile)
        XCTAssertEqual(finished.wait(timeout: .now() + 2), .success)
    }

    func testNMinusOneStrippedThinkingTurnsReuseSingleSlotAndPreserveRecurrentCheckpoints() {
        let store = FNPrefixWarmStore(byteLimit: 4000, maxSlots: 4)
        var evictedCount = 0
        store.onEvict = { _, _ in evictedCount += 1 }
        let baseSys = (0..<256).map { Int64(10 + $0) }
        let root = FNPrefixWarmStore.rootHash(history: baseSys, kvMode: .q4, hasMTP: true)

        var checkpointNames: [String] = []
        for idx in 1...4 {
            let ckptHist = baseSys + (0..<(64 * idx)).map { Int64(20_000 + $0) }
            let ckptName = entryName(tokens: ckptHist, kvMode: .q4, hasMTP: true)
            checkpointNames.append(ckptName)
            store.store(
                name: ckptName, blob: Data(repeating: UInt8(idx), count: 114),
                slot: nil, rootHash: root, history: ckptHist, isBranchCheckpoint: true
            )
        }

        let lengths = [500, 600, 700, 800, 900, 1000]
        var prevHistory: [Int64] = []
        var assignedSlots: [Int] = []
        for (turn, length) in lengths.enumerated() {
            let history: [Int64]
            if turn == 0 {
                history = baseSys + (0..<(length - baseSys.count)).map { Int64(5000 + $0) }
            } else {
                var next = Array(prevHistory.dropLast())
                next.append(Int64(900_000 + turn))
                next.append(contentsOf: (next.count..<length).map { Int64(10_000 * (turn + 1) + $0) })
                history = next
            }
            let slot = store.resolveSlot(rootHash: root, history: history, kvMode: .q4, hasMTP: true)
            assignedSlots.append(slot)
            store.prepareSlotForStore(
                slot: slot, rootHash: root, history: history, incomingBytes: 1000, kvMode: .q4, hasMTP: true
            )
            let name = entryName(tokens: history, kvMode: .q4, hasMTP: true)
            store.store(name: name, blob: Data(repeating: UInt8(10 + turn), count: 1000), slot: slot, rootHash: root, history: history)
            prevHistory = history
        }

        XCTAssertEqual(assignedSlots, Array(repeating: 0, count: 6))
        XCTAssertEqual(evictedCount, 0)
        for ckpt in checkpointNames { XCTAssertTrue(store.contains(name: ckpt)) }
        XCTAssertEqual(store.state.entries, 5)
        XCTAssertEqual(store.state.bytes, 1000 + 4 * 114)
    }

    func testForgetRemovesEntryAndClearsRecurrentAndNoLogitsMetadata() {
        var hdr = QWHyperStreamRuntime.FNPrefixHeader(
            magic: QWHyperStreamRuntime.FNPrefixHeader.magic,
            version: QWHyperStreamRuntime.FNPrefixHeader.version,
            tokenCount: 512,
            kvModeCode: 2,
            hasMTP: 1 | QWHyperStreamRuntime.FNPrefixHeader.recurrentOnlyBit | QWHyperStreamRuntime.FNPrefixHeader.noLogitsBit,
            lastArgmax: 1, mtpDraft: 2, vocabCount: 16, hiddenSize: 8, widthSize: 8, hcSize: 4
        )
        var blob = Data(count: MemoryLayout<QWHyperStreamRuntime.FNPrefixHeader>.size + 64)
        blob.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            guard let dst = raw.baseAddress else { return }
            withUnsafeBytes(of: &hdr) { (src: UnsafeRawBufferPointer) in
                if let p = src.baseAddress { dst.copyMemory(from: p, byteCount: src.count) }
            }
        }
        let store = FNPrefixWarmStore(byteLimit: 8_000, maxSlots: 4)
        let hist = (0..<512).map { Int64(100 + $0) }
        let name = entryName(tokens: hist, kvMode: .q8, hasMTP: true)
        store.store(name: name, blob: blob, slot: nil, rootHash: nil, history: hist, isBranchCheckpoint: true)
        XCTAssertTrue(store.contains(name: name))
        XCTAssertTrue(store.isRecurrentOnly(name: name))
        XCTAssertTrue(store.isNoLogits(name: name))

        store.forget(name: name)
        XCTAssertFalse(store.contains(name: name))
        XCTAssertFalse(store.isRecurrentOnly(name: name))
        XCTAssertFalse(store.isNoLogits(name: name))
        XCTAssertEqual(store.state.entries, 0)
        XCTAssertEqual(store.state.bytes, 0)
    }

    func testQ2RetainPlanAndSaveTierFlagsSuppressGuaranteedOrphansAndUnblockColdSSD() {
        // When neither warm RAM nor Cold SSD can hold fullBytes, retain plan emits zero intermediate points.
        let orphanPlan = QWHyperStreamRuntime.planRetainPoints(
            explicitRetainLength: 180_000,
            matchedTokens: 32_723,
            firstVisualTokenOffset: 196_000,
            promptCount: 196_000,
            sharedBranchPrefixLength: 150_000,
            includeTrailingAutoRetain: true,
            fullBytes: 4_600 << 20,
            recurrentBytes: 75 << 20,
            warmCanHoldFull: false,
            warmByteLimit: 4_096 << 20,
            ssdByteLimit: 0,
            hasCacheDir: true
        )
        XCTAssertEqual(orphanPlan, QWHyperStreamRuntime.FNRetainPlan(points: [], periodicPoints: [], canHoldFullDescendant: false))

        // Q1: When Cold SSD can hold fullBytes, retain plan enables full-descendant planning even when Warm RAM cannot.
        let ssdBackedPlan = QWHyperStreamRuntime.planRetainPoints(
            explicitRetainLength: 180_000,
            matchedTokens: 32_723,
            firstVisualTokenOffset: 196_000,
            promptCount: 196_000,
            sharedBranchPrefixLength: nil,
            includeTrailingAutoRetain: true,
            fullBytes: 4_600 << 20,
            recurrentBytes: 75 << 20,
            warmCanHoldFull: false,
            warmByteLimit: 4_096 << 20,
            ssdByteLimit: 20_480 << 20,
            hasCacheDir: true
        )
        XCTAssertTrue(ssdBackedPlan.canHoldFullDescendant)
        XCTAssertFalse(ssdBackedPlan.points.isEmpty)

        // Q2: Terminal save that fits neither warm nor cold must NOT downgrade to an orphaned recurrent-only blob.
        let terminalOrphan = QWHyperStreamRuntime.resolvePrefixSaveTierFlags(
            hasCustomOutput: false, isSharedBase: false, isIntermediate: false,
            hasFullDescendantCapacity: false, forceRecurrentOnly: false,
            kvOnlyBytes: 4_500 << 20, fullTotalBytes: 4_600 << 20, recTotalBytes: 75 << 20,
            warmCanHoldFull: false, warmCanHoldRec: true, ssdByteLimit: 0, hasCacheDir: false
        )
        XCTAssertFalse(terminalOrphan.isRecurrentOnly)
        XCTAssertFalse(terminalOrphan.fitsWarm)
        XCTAssertFalse(terminalOrphan.fitsCold)

        // Q1: Terminal save exceeding warm RAM spills full KV to Cold SSD when SSD is enabled.
        let terminalColdFull = QWHyperStreamRuntime.resolvePrefixSaveTierFlags(
            hasCustomOutput: false, isSharedBase: false, isIntermediate: false,
            hasFullDescendantCapacity: true, forceRecurrentOnly: false,
            kvOnlyBytes: 4_500 << 20, fullTotalBytes: 4_600 << 20, recTotalBytes: 75 << 20,
            warmCanHoldFull: false, warmCanHoldRec: true, ssdByteLimit: 20_480 << 20, hasCacheDir: true
        )
        XCTAssertFalse(terminalColdFull.isRecurrentOnly)
        XCTAssertFalse(terminalColdFull.fitsWarm)
        XCTAssertTrue(terminalColdFull.fitsCold)

        // Q2: Intermediate checkpoint with full-descendant capacity still writes compact recurrent-only.
        let backedIntermediate = QWHyperStreamRuntime.resolvePrefixSaveTierFlags(
            hasCustomOutput: false, isSharedBase: false, isIntermediate: true,
            hasFullDescendantCapacity: true, forceRecurrentOnly: false,
            kvOnlyBytes: 200 << 20, fullTotalBytes: 275 << 20, recTotalBytes: 75 << 20,
            warmCanHoldFull: true, warmCanHoldRec: true, ssdByteLimit: 20_480 << 20, hasCacheDir: true
        )
        XCTAssertTrue(backedIntermediate.isRecurrentOnly)
        XCTAssertTrue(backedIntermediate.fitsWarm)
        XCTAssertTrue(backedIntermediate.fitsCold)

        // Q3: Producer deduplication skips short-delta post-decode full-KV writes on long prompts.
        XCTAssertFalse(FNGPUBatchScheduler.shouldPersistPostDecodeSnapshot(promptTokens: 45_147, generatedTokens: 74))
        XCTAssertTrue(FNGPUBatchScheduler.shouldPersistPostDecodeSnapshot(promptTokens: 45_147, generatedTokens: 512))
        XCTAssertTrue(FNGPUBatchScheduler.shouldPersistPostDecodeSnapshot(promptTokens: 512, generatedTokens: 74))
        XCTAssertFalse(FNGPUBatchScheduler.shouldPersistPostDecodeSnapshot(promptTokens: 512, generatedTokens: 3))
    }

    func testInFlightColdWriteLongerThanChecksTokenLengthBounds() {
        let name = "fn_entry_000000000000abcd_196000.qwcache"
        QWHyperStreamRuntime.beginInFlightColdWrite(name)
        defer { QWHyperStreamRuntime.endInFlightColdWrite(name) }
        XCTAssertTrue(QWHyperStreamRuntime.hasAnyInFlightColdWrite())
        XCTAssertTrue(QWHyperStreamRuntime.hasInFlightColdWriteLongerThan(32_723, maxTokens: 197_000))
        XCTAssertFalse(QWHyperStreamRuntime.hasInFlightColdWriteLongerThan(196_000, maxTokens: 197_000))
        XCTAssertFalse(QWHyperStreamRuntime.hasInFlightColdWriteLongerThan(32_723, maxTokens: 150_000))
    }

    func testDFlashMarkerTransitionReusesSlotAndForgetsSupersededFullKVWithoutEvictingPeer() {
        let store = FNPrefixWarmStore(byteLimit: 6_144)
        var evictedTokens: [Int] = []
        store.onEvict = { tokCount, _ in evictedTokens.append(tokCount) }

        let dflashMarker = "dspine_v1"
        let peerHist = (0..<200).map { Int64(10_000 + $0) }
        let peerRoot = FNPrefixWarmStore.rootHash(history: peerHist, kvMode: .f16, hasMTP: false, dflashMarker: dflashMarker)
        let peerSlot = store.resolveSlot(rootHash: peerRoot, history: peerHist, kvMode: .f16, hasMTP: false, dflashMarker: dflashMarker)
        let peerHash = QWHyperStreamRuntime.fnPrefixHash(tokens: peerHist[...], kvMode: .f16, hasMTP: false, dflashMarker: dflashMarker)
        let peerName = String(format: "fn_entry_%016llx_175127.qwcache", peerHash)
        store.store(name: peerName, blob: Data(repeating: 0x11, count: 3_523), slot: peerSlot, rootHash: peerRoot, history: peerHist)

        // Session B Turn 1 in single-stream mode (dflashMarker = "dspine_v1", 1,329 units).
        let bTurn1 = (0..<180).map { Int64(50_000 + $0) }
        let rB1 = FNPrefixWarmStore.rootHash(history: bTurn1, kvMode: .f16, hasMTP: false, dflashMarker: dflashMarker)
        let sB1 = store.resolveSlot(rootHash: rB1, history: bTurn1, kvMode: .f16, hasMTP: false, dflashMarker: dflashMarker)
        XCTAssertNotEqual(sB1, peerSlot)
        store.prepareSlotForStore(slot: sB1, rootHash: rB1, history: bTurn1, incomingBytes: 1_329,
                                  kvMode: .f16, hasMTP: false, dflashMarker: dflashMarker)
        let hB1 = QWHyperStreamRuntime.fnPrefixHash(tokens: bTurn1[...], kvMode: .f16, hasMTP: false, dflashMarker: dflashMarker)
        let nameB1 = String(format: "fn_entry_%016llx_%d.qwcache", hB1, bTurn1.count)
        store.store(name: nameB1, blob: Data(repeating: 0x22, count: 1_329), slot: sB1, rootHash: rB1, history: bTurn1)

        // Session B Turn 2 promoted to Dual-Slot batch mode (dflashMarker = nil, 1,376 units).
        // Must match the SAME slot sB1, forget nameB1 (1,329 units), and keep peerName (3,523 units) intact!
        let bTurn2 = bTurn1 + (0..<32).map { Int64(60_000 + $0) }
        let rB2 = FNPrefixWarmStore.rootHash(history: bTurn2, kvMode: .f16, hasMTP: false, dflashMarker: nil)
        XCTAssertEqual(rB1, rB2)
        let sB2 = store.resolveSlot(rootHash: rB2, history: bTurn2, kvMode: .f16, hasMTP: false, dflashMarker: nil)
        XCTAssertEqual(sB2, sB1)
        store.prepareSlotForStore(slot: sB2, rootHash: rB2, history: bTurn2, incomingBytes: 1_376,
                                  kvMode: .f16, hasMTP: false, dflashMarker: nil)
        XCTAssertFalse(store.contains(name: nameB1), "Single-stream full-KV entry must be replaced on batch promotion")
        let hB2 = QWHyperStreamRuntime.fnPrefixHash(tokens: bTurn2[...], kvMode: .f16, hasMTP: false, dflashMarker: nil)
        let nameB2 = String(format: "fn_entry_%016llx_%d.qwcache", hB2, bTurn2.count)
        store.store(name: nameB2, blob: Data(repeating: 0x33, count: 1_376), slot: sB2, rootHash: rB2, history: bTurn2)

        XCTAssertTrue(store.contains(name: peerName), "Peer session must not be evicted on DFlash-marker transition")
        XCTAssertTrue(store.contains(name: nameB2))
        XCTAssertEqual(store.state.bytes, 3_523 + 1_376)
        XCTAssertTrue(evictedTokens.isEmpty)

        // Session B Turn 3 returning to single-stream mode (dflashMarker = "dspine_v1") also reuses sB1 and replaces nameB2.
        let bTurn3 = bTurn2 + (0..<16).map { Int64(70_000 + $0) }
        let rB3 = FNPrefixWarmStore.rootHash(history: bTurn3, kvMode: .f16, hasMTP: false, dflashMarker: dflashMarker)
        let sB3 = store.resolveSlot(rootHash: rB3, history: bTurn3, kvMode: .f16, hasMTP: false, dflashMarker: dflashMarker)
        XCTAssertEqual(sB3, sB1)
        store.prepareSlotForStore(slot: sB3, rootHash: rB3, history: bTurn3, incomingBytes: 1_400,
                                  kvMode: .f16, hasMTP: false, dflashMarker: dflashMarker)
        XCTAssertFalse(store.contains(name: nameB2))

        // Polar suffix ("+mzf_polar" <-> "mzf_polar") preserves structural marker isolation.
        XCTAssertEqual(FNPrefixWarmStore.slotRootMarker(of: "dspine_v1+mzf_polar"), "mzf_polar")
        XCTAssertEqual(FNPrefixWarmStore.slotRootMarker(of: "mzf_polar"), "mzf_polar")
        XCTAssertNil(FNPrefixWarmStore.slotRootMarker(of: "dspine_v1"))
        XCTAssertNil(FNPrefixWarmStore.slotRootMarker(of: nil))
    }

    func testWarmStoreEvictIdleEntriesFiresOnEvictBlobWithDeterministicClock() {
        final class TestClock: @unchecked Sendable {
            private let lock = NSLock()
            private var current: Date
            init(_ start: Date) { self.current = start }
            var now: Date { lock.withLock { current } }
            func advance(_ sec: TimeInterval) { lock.withLock { current = current.addingTimeInterval(sec) } }
        }
        let clock = TestClock(Date(timeIntervalSince1970: 500_000))
        let store = FNPrefixWarmStore(byteLimit: 4_096, maxSlots: 4, nowProvider: { clock.now })
        var spilledNames: [String] = []
        store.onEvictBlob = { name, _, _ in spilledNames.append(name) }

        let sharedName = "fn_entry_00000000000000aa_256.qwcache"
        let idleName = "fn_entry_00000000000000bb_512.qwcache"
        let freshName = "fn_entry_00000000000000cc_768.qwcache"
        store.store(name: sharedName, blob: Data(repeating: 1, count: 256), isSharedBase: true)
        store.store(name: idleName, blob: Data(repeating: 2, count: 512), slot: 0)
        clock.advance(1_000)
        store.store(name: freshName, blob: Data(repeating: 3, count: 512), slot: 1)

        clock.advance(600)
        let evicted = store.evictIdleEntries(olderThan: clock.now.addingTimeInterval(-1_200))
        XCTAssertEqual(evicted, 1)
        XCTAssertEqual(spilledNames, [idleName])
        XCTAssertTrue(store.contains(name: sharedName))
        XCTAssertFalse(store.contains(name: idleName))
        XCTAssertTrue(store.contains(name: freshName))
    }
}

private extension FNPrefixWarmStore {
    func isProtectedLastEntry(_ name: String, excludingSlot: Int? = nil) -> Bool {
        core.lock.withLock { core.isProtectedLastKeyLocked(name, excludingSlot: excludingSlot) }
    }
}
