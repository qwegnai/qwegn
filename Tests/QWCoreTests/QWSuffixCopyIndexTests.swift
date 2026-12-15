// QWSuffixCopyIndexTests.swift — Unit tests for O(1) committed-only 4-gram hash-chain PLD.

import XCTest
@testable import QWCore

final class QWSuffixCopyIndexTests: XCTestCase {
    private static func makeDistinctHistory(count: Int) -> [Int64] {
        var out = [Int64](repeating: 0, count: count)
        var x: UInt64 = 0x1234_5678_9ABC_DEF0
        for i in 0..<count {
            x = x &* 6364136223846793005 &+ 1442695040888963407
            out[i] = Int64((x >> 33) % 100_000) + 10_000
        }
        return out
    }

    func testFindsEvictedEarlyPrefixNeedleBeyond131KCap() {
        let total = 262_144
        var history = Self.makeDistinctHistory(count: total)
        let needle: [Int64] = [701, 702, 703, 704, 705, 706, 707, 708, 709, 710, 711, 712, 713]
        for (i, tok) in needle.enumerated() {
            history[512 + i] = tok
        }
        // Append the first 5 tokens of the needle to history and pass the 6th as pendingToken.
        history.append(contentsOf: needle[0..<5])
        let pending = Int(needle[5])
        let recycler = QWTokenRecycler()
        let index = QWSuffixCopyIndex()

        let drafts = QWContextCopyDrafter.selectHybridPLDDrafts(
            history: history,
            extraToken: Int64(pending),
            previousToken: Int(needle[4]),
            pendingToken: pending,
            mode: .hybrid,
            maxDrafts: 7,
            recycler: recycler,
            dflashContextWindow: 2048,
            suffixIndex: index
        )
        XCTAssertEqual(drafts, [707, 708, 709, 710, 711, 712, 713])
        XCTAssertEqual(index.indexedCount, history.count)
    }

    func testFinds4GramEvictedPrefixCopyAt1Point5M() {
        let total = 1_500_000
        var history = Self.makeDistinctHistory(count: total)
        let needle: [Int64] = [801, 802, 803, 804, 805, 806, 807, 808]
        for (i, tok) in needle.enumerated() {
            history[120 + i] = tok
        }
        history.append(contentsOf: needle[0..<3])
        let pending = Int(needle[3])
        let recycler = QWTokenRecycler()
        let index = QWSuffixCopyIndex()

        let drafts = QWContextCopyDrafter.selectHybridPLDDrafts(
            history: history,
            extraToken: Int64(pending),
            previousToken: Int(needle[2]),
            pendingToken: pending,
            mode: .hybrid,
            maxDrafts: 7,
            recycler: recycler,
            dflashContextWindow: 2048,
            suffixIndex: index
        )
        XCTAssertEqual(drafts.count, 7)
        XCTAssertEqual(Array(drafts.prefix(4)), [805, 806, 807, 808])
    }

    func testIncrementalIngestAndResetOnDivergence() {
        var history = Self.makeDistinctHistory(count: 8192)
        let index = QWSuffixCopyIndex()
        index.ingestCommitted(history)
        XCTAssertEqual(index.indexedCount, 8192)

        let phrase: [Int64] = [901, 902, 903, 904, 905, 906, 907, 908, 909, 910]
        history.append(contentsOf: phrase)
        index.ingestCommitted(history)
        XCTAssertEqual(index.indexedCount, 8202)

        // Append prefix of phrase and query via incremental index.
        history.append(contentsOf: phrase[0..<5])
        index.ingestCommitted(history)
        let hit = index.matchSuffix(
            history: history, extraToken: phrase[5],
            maxCount: 4, minMatchLen: 6, maxMatchLen: 20
        )
        XCTAssertEqual(hit?.tokens, [907, 908, 909, 910])
        XCTAssertEqual(hit?.matchLen, 6)

        // Mutate first token to simulate a brand new session without explicit reset.
        var fresh = Self.makeDistinctHistory(count: 5000)
        fresh[0] = 42
        index.ingestCommitted(fresh)
        XCTAssertEqual(index.indexedCount, 5000)
        let miss = index.matchSuffix(
            history: fresh, extraToken: phrase[5],
            maxCount: 4, minMatchLen: 6, maxMatchLen: 20
        )
        XCTAssertNil(miss)
    }

    func testNoFalsePositiveReturnsEmptyForNovelTokens() {
        let history = Self.makeDistinctHistory(count: 16_384)
        let recycler = QWTokenRecycler()
        let index = QWSuffixCopyIndex()
        let drafts = QWContextCopyDrafter.selectHybridPLDDrafts(
            history: history,
            extraToken: 999_999,
            previousToken: Int(history.last ?? 0),
            pendingToken: 999_999,
            mode: .hybrid,
            maxDrafts: 7,
            recycler: recycler,
            dflashContextWindow: 2048,
            suffixIndex: index
        )
        XCTAssertTrue(drafts.isEmpty)
    }

    func testMidpointSentinelResetAndBoundedSkipWalk() {
        var history = Self.makeDistinctHistory(count: 8192)
        let needle: [Int64] = [771, 772, 773, 774, 775, 776]
        for (i, tok) in needle.enumerated() { history[200 + i] = tok }
        let index = QWSuffixCopyIndex()
        index.ingestCommitted(history)
        XCTAssertEqual(index.indexedCount, 8192)

        // Mutate midpoint while preserving first & last tokens (same BOS/header).
        var mutated = history
        mutated[4096] = 999_123
        mutated[200] = 888_001
        index.ingestCommitted(mutated)
        let miss = index.matchSuffix(
            history: mutated, extraToken: needle[3],
            maxCount: 4, minMatchLen: 4, maxMatchLen: 16
        )
        XCTAssertNil(miss)

        // Repeated 4-grams inside the skipped window [maxEndPos+1 ..< count) stay strictly O(1)-bounded.
        var repHistory = Self.makeDistinctHistory(count: 10_000)
        for (i, tok) in needle.enumerated() { repHistory[100 + i] = tok }
        let pat: [Int64] = [771, 772, 773, 774]
        for off in stride(from: 8000, to: 9900, by: 4) {
            for j in 0..<4 { repHistory[off + j] = pat[j] }
        }
        repHistory.append(contentsOf: pat[0..<3])
        index.reset()
        index.ingestCommitted(repHistory)
        // >256 copies of `pat` sit in the skipped window (> maxEndPos=7950), so total walk stops cleanly.
        let skipped = index.matchSuffix(
            history: repHistory, extraToken: pat[3],
            maxCount: 4, minMatchLen: 4, maxMatchLen: 16, maxEndPos: 7950
        )
        XCTAssertNil(skipped)
    }
}
