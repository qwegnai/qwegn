// QWInkling2PrefixCacheStoreTests.swift — Tests QWSlotPinnedLRUStore-backed QWInkling2PrefixCache behaviors.
import Darwin
import Foundation
import Metal
import XCTest
import QWAlloc
import QWAttn
import QWCore
@testable import QWEngine
import QWHAL
import QWMTP
import QWQuant

final class QWInkling2PrefixCacheStoreTests: XCTestCase {
    private func makeEntry(
        tokens: [Int],
        salt: String? = nil,
        finalNormRow: Data? = nil,
        dflashState: Data? = nil,
        convData: Data = Data(repeating: 1, count: 16),
        bytes: Int = 64
    ) -> QWInkling2PrefixCache.Entry {
        QWInkling2PrefixCache.Entry(
            key: QWInkling2PrefixCache.Key(salt: salt, tokens: tokens),
            convData: convData,
            visitSlices: [],
            dflashState: dflashState,
            finalNormRow: finalNormRow,
            byteCount: bytes + (finalNormRow?.count ?? 0) + (dflashState?.count ?? 0)
        )
    }

    func testCallbackOrderingOnEvictBeforeOnRetainAndSkipOversize() {
        let cache = QWInkling2PrefixCache(warmByteLimit: 150, maxEntries: 4)
        var events: [String] = []
        cache.onEvict = { tokens, freed in
            events.append("evict:\(tokens):\(freed)")
        }
        cache.onRetain = { tokens, charged, total, limit in
            events.append("retain:\(tokens):\(charged):\(total):\(limit)")
        }
        cache.onSkipOversize = { tokens, charge, limit in
            events.append("skip:\(tokens):\(charge):\(limit)")
        }

        cache.store(entry: makeEntry(tokens: [1, 2], bytes: 64))
        cache.store(entry: makeEntry(tokens: [3, 4, 5], bytes: 64))
        cache.store(entry: makeEntry(tokens: [6, 7, 8, 9], bytes: 64))
        cache.store(entry: makeEntry(tokens: [10, 11], bytes: 200))

        XCTAssertEqual(events, [
            "retain:2:64:64:150",
            "retain:3:64:128:150",
            "evict:2:64",
            "retain:4:64:128:150",
            "skip:2:200:150"
        ])
    }

    func testExactMatchWithoutFinalNormRowDoesNotTouchLRUWhenFallingBack() {
        let cache = QWInkling2PrefixCache(warmByteLimit: 256, maxEntries: 2)
        let prefix = makeEntry(tokens: [1, 2], finalNormRow: Data(repeating: 5, count: 8), bytes: 64)
        let exactNoNorm = makeEntry(tokens: [1, 2, 3], finalNormRow: nil, bytes: 64)
        cache.store(entry: prefix)
        cache.store(entry: exactNoNorm)

        // Exact hit has finalNormRow == nil -> falls back to [1, 2] and touches [1, 2], leaving [1, 2, 3] oldest.
        let hit = cache.matchLongestPrefix(tokens: [1, 2, 3], salt: nil, limit: 3, allowExact: true)
        XCTAssertEqual(hit?.key.tokens, [1, 2])

        // Storing a third entry with maxEntries=2 must evict [1, 2, 3], not [1, 2].
        var evictedTokens: [Int] = []
        cache.onEvict = { tokens, _ in evictedTokens.append(tokens) }
        cache.store(entry: makeEntry(tokens: [9, 10, 11, 12], finalNormRow: Data(repeating: 3, count: 8), bytes: 64))

        XCTAssertEqual(evictedTokens, [3])
        XCTAssertNotNil(cache.matchLongestPrefix(tokens: [1, 2], salt: nil, limit: 2, allowExact: true))
    }

    func testReconfigureShrinkGrowZeroPurgeAndClear() {
        let cache = QWInkling2PrefixCache(warmByteLimit: 400, maxEntries: 4)
        var evicted: [Int] = []
        cache.onEvict = { tokens, _ in evicted.append(tokens) }

        cache.store(entry: makeEntry(tokens: [1], bytes: 100))
        cache.store(entry: makeEntry(tokens: [2, 3], bytes: 100))
        cache.store(entry: makeEntry(tokens: [4, 5, 6], bytes: 100))
        XCTAssertEqual(cache.state?.entries, 3)
        XCTAssertEqual(cache.state?.bytes, 300)
        XCTAssertEqual(cache.state?.limit, 400)

        cache.reconfigure(warmByteLimit: 200, maxEntries: 2)
        XCTAssertEqual(evicted, [1])
        XCTAssertEqual(cache.state?.entries, 2)
        XCTAssertEqual(cache.state?.bytes, 200)
        XCTAssertEqual(cache.state?.limit, 200)

        cache.reconfigure(warmByteLimit: 500, maxEntries: 6)
        cache.store(entry: makeEntry(tokens: [7, 8, 9, 10], bytes: 250))
        XCTAssertEqual(cache.state?.entries, 3)
        XCTAssertEqual(cache.state?.bytes, 450)
        XCTAssertEqual(cache.state?.limit, 500)

        cache.reconfigure(warmByteLimit: 0, maxEntries: 6)
        XCTAssertFalse(cache.isEnabled)
        XCTAssertNil(cache.state)
        XCTAssertEqual(evicted, [1, 2, 3, 4])

        cache.reconfigure(warmByteLimit: 500, maxEntries: 6)
        cache.store(entry: makeEntry(tokens: [11, 12], finalNormRow: Data(repeating: 1, count: 4), bytes: 64))
        XCTAssertEqual(cache.state?.entries, 1)

        evicted.removeAll()
        cache.clear()
        XCTAssertEqual(evicted, [])
        XCTAssertEqual(cache.state?.entries, 0)
        XCTAssertEqual(cache.state?.bytes, 0)
        XCTAssertNil(cache.matchLongestPrefix(tokens: [11, 12], salt: nil, limit: 2, allowExact: true))
    }

    func testDFlashStateRoundTripThroughCacheAndRestore() throws {
        let cache = QWInkling2PrefixCache(warmByteLimit: 4096, maxEntries: 4)
        let dflashBlob = Data((0..<48).map { UInt8($0 & 0xFF) })
        let convBytes = Data((0..<32).map { UInt8(($0 + 7) & 0xFF) })
        let normRow = Data([0xAA, 0xBB, 0xCC, 0xDD])
        let entry = makeEntry(
            tokens: [10, 20, 30, 40],
            salt: "sys-a",
            finalNormRow: normRow,
            dflashState: dflashBlob,
            convData: convBytes,
            bytes: 32
        )
        cache.store(entry: entry)

        let matched = cache.matchLongestPrefix(tokens: [10, 20, 30, 40, 50], salt: "sys-a", limit: 5, allowExact: false)
        XCTAssertEqual(matched?.dflashState, dflashBlob)
        XCTAssertEqual(matched?.finalNormRow, normRow)
        XCTAssertEqual(matched?.convData, convBytes)
        XCTAssertNil(cache.matchLongestPrefix(tokens: [10, 20, 30, 40], salt: "other", limit: 4, allowExact: true))

        guard let device = MTLCreateSystemDefaultDevice(),
              let slab = device.makeBuffer(length: convBytes.count, options: .storageModeShared),
              let restoredEntry = matched else {
            return
        }
        let slot = Ink2SlotState(
            slotIndex: 0, capacity: 16, visitKVs: [],
            convStatesSlab: slab, residentStateBytes: convBytes.count, stateBuffers: [slab]
        )
        let outcome = QWInkling2PrefixCache.restore(entry: restoredEntry, into: slot, kvModeRaw: 0)
        XCTAssertTrue(outcome.baseOk)
        XCTAssertFalse(outcome.dflashOk)
        let restoredConv = Data(bytes: slab.contents(), count: convBytes.count)
        XCTAssertEqual(restoredConv, convBytes)
    }

    func testExactMatchRequiresFinalNormRowAndHonorsAllowExactLimitAndMaxEntries() {
        let cache = QWInkling2PrefixCache(warmByteLimit: 1024 * 1024, maxEntries: 8)
        cache.store(entry: makeEntry(tokens: [1, 2, 3], finalNormRow: Data(repeating: 7, count: 8)))
        cache.store(entry: makeEntry(tokens: [1, 2, 3, 4, 5], finalNormRow: nil))

        let fallback = cache.matchLongestPrefix(tokens: [1, 2, 3, 4, 5], salt: nil, limit: 5, allowExact: true)
        XCTAssertEqual(fallback?.key.tokens, [1, 2, 3])

        cache.store(entry: makeEntry(tokens: [1, 2, 3, 4, 5], finalNormRow: Data(repeating: 9, count: 8)))
        let exact = cache.matchLongestPrefix(tokens: [1, 2, 3, 4, 5], salt: nil, limit: 5, allowExact: true)
        XCTAssertEqual(exact?.key.tokens, [1, 2, 3, 4, 5])
        XCTAssertEqual(exact?.finalNormRow, Data(repeating: 9, count: 8))

        let grown = cache.matchLongestPrefix(tokens: [1, 2, 3, 4, 5, 6], salt: nil, limit: 6, allowExact: true)
        XCTAssertEqual(grown?.key.tokens, [1, 2, 3, 4, 5])
        let disallowedExact = cache.matchLongestPrefix(tokens: [1, 2, 3, 4, 5], salt: nil, limit: 4, allowExact: true)
        XCTAssertEqual(disallowedExact?.key.tokens, [1, 2, 3])

        cache.reconfigure(warmByteLimit: 1024 * 1024, maxEntries: 32)
        for i in 1...16 {
            cache.store(entry: makeEntry(tokens: [100 + i, 200 + i], finalNormRow: Data(repeating: 2, count: 8)))
        }
        XCTAssertEqual(cache.state?.entries, 18)
        XCTAssertEqual(
            cache.matchLongestPrefix(tokens: [101, 201], salt: nil, limit: 2, allowExact: true)?.key.tokens,
            [101, 201]
        )
    }

    private func makeStandaloneSlot(
        device: any MTLDevice,
        capacity: Int,
        convBytes: Int,
        visitSpecs: [(isSliding: Bool, ringCap: Int, rowBytes: Int, metaRowBytes: Int)]
    ) throws -> Ink2SlotState {
        let convBuf = try XCTUnwrap(device.makeBuffer(length: convBytes, options: .storageModeShared))
        var stateBufs: [any MTLBuffer] = [convBuf]
        let visits: [Ink2VisitKV] = try visitSpecs.map { spec in
            let payBytes = max(16, spec.ringCap * spec.rowBytes)
            let metaBytes = max(16, spec.ringCap * max(4, spec.metaRowBytes))
            let kBuf = try XCTUnwrap(device.makeBuffer(length: payBytes, options: .storageModeShared))
            let vBuf = try XCTUnwrap(device.makeBuffer(length: payBytes, options: .storageModeShared))
            let kmBuf = try XCTUnwrap(device.makeBuffer(length: metaBytes, options: .storageModeShared))
            let vmBuf = try XCTUnwrap(device.makeBuffer(length: metaBytes, options: .storageModeShared))
            stateBufs.append(contentsOf: [kBuf, vBuf, kmBuf, vmBuf])
            let kvView = QWSinkRelKVCache(
                kCache: QWMRegion(buffer: kBuf, base: 0, length: payBytes),
                vCache: QWMRegion(buffer: vBuf, base: 0, length: payBytes),
                kMeta: spec.metaRowBytes > 0 ? QWMRegion(buffer: kmBuf, base: 0, length: metaBytes) : nil,
                vMeta: spec.metaRowBytes > 0 ? QWMRegion(buffer: vmBuf, base: 0, length: metaBytes) : nil,
                ringCap: spec.ringCap,
                mode: spec.metaRowBytes > 0 ? .q8 : .f16
            )
            return Ink2VisitKV(
                isSliding: spec.isSliding, ringCap: spec.ringCap,
                kCache: kBuf, vCache: vBuf, kMeta: kmBuf, vMeta: vmBuf,
                rowBytes: spec.rowBytes, metaRowBytes: spec.metaRowBytes, kvCacheView: kvView
            )
        }
        return Ink2SlotState(
            slotIndex: 0, capacity: capacity, visitKVs: visits,
            convStatesSlab: convBuf, residentStateBytes: convBytes, stateBuffers: stateBufs
        )
    }

    func testStandaloneFileRoundTripPermissionsAndValidation() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice(), "Metal device required")
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qw-ink2-save-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let tokens = [11, 22, 33, 44, 55, 66]
        let slidingWindow = 4, capacity = 32, hidden = 8, vocab = 256, convBytes = 24
        let digest = "geom-v3-ink2-test"

        for (modeRaw, metaRowBytes) in [(UInt32(0), 0), (UInt32(1), 8)] {
            let slot = try makeStandaloneSlot(
                device: device, capacity: capacity, convBytes: convBytes,
                visitSpecs: [
                    (isSliding: true, ringCap: slidingWindow, rowBytes: 32, metaRowBytes: metaRowBytes),
                    (isSliding: false, ringCap: capacity, rowBytes: 32, metaRowBytes: metaRowBytes),
                ]
            )
            let convData = Data((0..<convBytes).map { UInt8(($0 * 7 + Int(modeRaw)) & 0xFF) })
            let s0Rows = slidingWindow
            let s1Rows = tokens.count
            let s0 = QWInkling2PrefixCache.VisitSlice(
                isSliding: true, startAbsPos: tokens.count - slidingWindow, rowCount: s0Rows,
                kPay: Data((0..<(s0Rows * 32)).map { UInt8(($0 + 1) & 0xFF) }),
                vPay: Data((0..<(s0Rows * 32)).map { UInt8(($0 + 2) & 0xFF) }),
                kMeta: Data((0..<(s0Rows * metaRowBytes)).map { UInt8(($0 + 3) & 0xFF) }),
                vMeta: Data((0..<(s0Rows * metaRowBytes)).map { UInt8(($0 + 4) & 0xFF) })
            )
            let s1 = QWInkling2PrefixCache.VisitSlice(
                isSliding: false, startAbsPos: 0, rowCount: s1Rows,
                kPay: Data((0..<(s1Rows * 32)).map { UInt8(($0 + 5) & 0xFF) }),
                vPay: Data((0..<(s1Rows * 32)).map { UInt8(($0 + 6) & 0xFF) }),
                kMeta: Data((0..<(s1Rows * metaRowBytes)).map { UInt8(($0 + 7) & 0xFF) }),
                vMeta: Data((0..<(s1Rows * metaRowBytes)).map { UInt8(($0 + 8) & 0xFF) })
            )
            let normRow = Data((0..<(hidden * 2)).map { UInt8(($0 + 0x20) & 0xFF) })
            let dTap = Data([0xA1, 0xB2, 0xC3, 0xD4])
            let ds0 = QWInkling2DSpark.KVSlice(
                isSliding: true, startPos: 2, count: 4,
                kData: Data([1, 2, 3, 4]), vData: Data([5, 6, 7, 8])
            )
            let ds1 = QWInkling2DSpark.KVSlice(
                isSliding: false, startPos: 0, count: 6,
                kData: Data([9, 10]), vData: Data([11, 12])
            )
            let dfBlob = Data([0xD1, 0xD2, 0xD3, 0xD4, 0xD5])
            let lsaBlob = Data([0xE1, 0xE2, 0xE3, 0xE4])
            let entry = QWInkling2PrefixCache.Entry(
                key: QWInkling2PrefixCache.Key(salt: "ignored-on-save", tokens: tokens),
                convData: convData, visitSlices: [s0, s1],
                dsparkSlices: [ds0, ds1], dsparkLastTap: dTap,
                dflashState: dfBlob, lsaIndexerData: lsaBlob, finalNormRow: normRow,
                byteCount: 1
            )

            let fileURL = tmpDir.appendingPathComponent("cache-mode-\(modeRaw).qwcache")
            let written = try QWInkling2PrefixCache.writeStandaloneFile(
                entry: entry, to: fileURL, geometryDigest: digest,
                kvModeRaw: modeRaw, slidingWindow: slidingWindow, hidden: hidden, vocab: vocab
            )
            XCTAssertGreaterThan(written, 0)

            let attrs = try FileManager.default.attributesOfItem(atPath: fileURL.path)
            XCTAssertEqual((attrs[.posixPermissions] as? NSNumber)?.intValue, 0o600)

            let loaded = try QWInkling2PrefixCache.readStandaloneFile(
                from: fileURL, expectedGeometryDigest: digest, expectedKVModeRaw: modeRaw,
                expectedSlidingWindow: slidingWindow, expectedHidden: hidden, expectedVocab: vocab,
                slot: slot, lsaOperator: nil, hasDFlash: true
            )
            XCTAssertNil(loaded.key.salt)
            XCTAssertEqual(loaded.key.tokens, tokens)
            XCTAssertEqual(loaded.convData, convData)
            XCTAssertEqual(loaded.visitSlices.count, 2)
            for (gotSlice, wantSlice) in zip(loaded.visitSlices, [s0, s1]) {
                XCTAssertEqual(gotSlice.isSliding, wantSlice.isSliding)
                XCTAssertEqual(gotSlice.startAbsPos, wantSlice.startAbsPos)
                XCTAssertEqual(gotSlice.rowCount, wantSlice.rowCount)
                XCTAssertEqual(gotSlice.kPay, wantSlice.kPay)
                XCTAssertEqual(gotSlice.vPay, wantSlice.vPay)
                XCTAssertEqual(gotSlice.kMeta, wantSlice.kMeta)
                XCTAssertEqual(gotSlice.vMeta, wantSlice.vMeta)
            }
            XCTAssertEqual(loaded.finalNormRow, normRow)
            XCTAssertEqual(loaded.dsparkLastTap, dTap)
            XCTAssertEqual(loaded.dsparkSlices?.count, 2)
            XCTAssertEqual(loaded.dsparkSlices?[0].kData, ds0.kData)
            XCTAssertEqual(loaded.dsparkSlices?[1].vData, ds1.vData)
            XCTAssertEqual(loaded.dflashState, dfBlob)
            XCTAssertEqual(loaded.lsaIndexerData, lsaBlob)

            if modeRaw == 0 {
                // Reject mismatched geometryDigest and kvModeRaw.
                XCTAssertThrowsError(try QWInkling2PrefixCache.readStandaloneFile(
                    from: fileURL, expectedGeometryDigest: "wrong-digest", expectedKVModeRaw: modeRaw,
                    expectedSlidingWindow: slidingWindow, expectedHidden: hidden, expectedVocab: vocab,
                    slot: slot, lsaOperator: nil, hasDFlash: true
                ))
                XCTAssertThrowsError(try QWInkling2PrefixCache.readStandaloneFile(
                    from: fileURL, expectedGeometryDigest: digest, expectedKVModeRaw: 2,
                    expectedSlidingWindow: slidingWindow, expectedHidden: hidden, expectedVocab: vocab,
                    slot: slot, lsaOperator: nil, hasDFlash: true
                ))

                let rawData = try Data(contentsOf: fileURL)
                let badMagicURL = tmpDir.appendingPathComponent("bad-magic.qwcache")
                var badMagic = rawData; badMagic[0] ^= 0xFF
                try badMagic.write(to: badMagicURL)
                XCTAssertThrowsError(try QWInkling2PrefixCache.readStandaloneFile(
                    from: badMagicURL, expectedGeometryDigest: digest, expectedKVModeRaw: modeRaw,
                    expectedSlidingWindow: slidingWindow, expectedHidden: hidden, expectedVocab: vocab,
                    slot: slot, lsaOperator: nil, hasDFlash: true
                ))

                let truncatedURL = tmpDir.appendingPathComponent("truncated.qwcache")
                try rawData.dropLast(1).write(to: truncatedURL)
                XCTAssertThrowsError(try QWInkling2PrefixCache.readStandaloneFile(
                    from: truncatedURL, expectedGeometryDigest: digest, expectedKVModeRaw: modeRaw,
                    expectedSlidingWindow: slidingWindow, expectedHidden: hidden, expectedVocab: vocab,
                    slot: slot, lsaOperator: nil, hasDFlash: true
                ))
            }
        }
    }

    func testStoreSharedBaseAndRemoveSharedBaseEntriesPreservesWarmEntries() {
        let cache = QWInkling2PrefixCache(warmByteLimit: 1024, maxEntries: 8)
        let warmEntry = makeEntry(
            tokens: [1, 2, 3], salt: "turn-a", finalNormRow: Data(repeating: 1, count: 8), bytes: 64
        )
        let sharedEntry = makeEntry(
            tokens: [10, 20, 30, 40], salt: nil, finalNormRow: Data(repeating: 2, count: 8), bytes: 64
        )
        cache.store(entry: warmEntry)
        cache.storeSharedBase(entry: sharedEntry)

        XCTAssertEqual(
            cache.matchLongestPrefix(tokens: [10, 20, 30, 40, 50], salt: "any-turn", limit: 5)?.key.tokens,
            [10, 20, 30, 40]
        )
        XCTAssertEqual(
            cache.matchLongestPrefix(tokens: [1, 2, 3, 4], salt: "turn-a", limit: 4)?.key.tokens,
            [1, 2, 3]
        )

        cache.removeSharedBaseEntries()
        XCTAssertNil(cache.matchLongestPrefix(tokens: [10, 20, 30, 40, 50], salt: "any-turn", limit: 5))
        XCTAssertEqual(
            cache.matchLongestPrefix(tokens: [1, 2, 3, 4], salt: "turn-a", limit: 4)?.key.tokens,
            [1, 2, 3]
        )
    }

    func testSharedBranchPrefixLengthRespectsSaltMinPrefixAndExcludesExact() {
        let cache = QWInkling2PrefixCache(warmByteLimit: 16_384, maxEntries: 8, maxSlots: 2)
        XCTAssertEqual(cache.core.maxSlots, 2)
        let base200 = Array(1...200)
        let turnA = base200 + Array(1000..<1060)
        cache.store(entry: makeEntry(tokens: turnA, salt: "s1", finalNormRow: Data(repeating: 1, count: 8), bytes: 64))

        // Diverging query finds exact 200-token fork boundary on matching salt.
        let turnB = base200 + Array(2000..<2060)
        XCTAssertEqual(cache.sharedBranchPrefixLength(for: turnB, salt: "s1"), 200)
        // Different salt must not cross-leak.
        XCTAssertNil(cache.sharedBranchPrefixLength(for: turnB, salt: "s2"))
        // Exact match is excluded (not a fork).
        XCTAssertNil(cache.sharedBranchPrefixLength(for: turnA, salt: "s1"))
        // Short common prefix (< 128) is ignored.
        let shortDiverge = Array(1...80) + Array(3000..<3100)
        XCTAssertNil(cache.sharedBranchPrefixLength(for: shortDiverge, salt: "s1"))
    }

    func testWavefrontStrippedEntryNeverDowngradesSoloAndSoloSkipsIncompatibleEntries() {
        let cache = QWInkling2PrefixCache(warmByteLimit: 4096, maxEntries: 8, maxSlots: 2)
        let soloP2 = QWInkling2PrefixCache.Entry(
            key: QWInkling2PrefixCache.Key(salt: nil, tokens: [1, 2]),
            convData: Data(repeating: 1, count: 16), visitSlices: [],
            dflashState: Data(repeating: 9, count: 16),
            lsaIndexerData: Data(repeating: 7, count: 16),
            finalNormRow: Data(repeating: 3, count: 8), byteCount: 96
        )
        cache.store(entry: soloP2)

        // Stripped wavefront snapshot (no LSA/DFlash/finalNormRow) at the exact same key must NOT overwrite solo entry.
        let strippedP2 = makeEntry(tokens: [1, 2], finalNormRow: nil, bytes: 64)
        cache.store(entry: strippedP2, isBranchCheckpoint: true)
        let kept = cache.matchLongestPrefix(tokens: [1, 2], salt: nil, limit: 2, allowExact: true,
                                            requireLSA: true, requireDFlash: true)
        XCTAssertEqual(kept?.lsaIndexerData, Data(repeating: 7, count: 16))
        XCTAssertEqual(kept?.dflashState, Data(repeating: 9, count: 16))
        XCTAssertEqual(kept?.finalNormRow, Data(repeating: 3, count: 8))

        // Longer stripped wavefront snapshot at [1, 2, 3, 4] is usable by wavefront (requireLSA: false)
        // while solo (requireLSA: true, requireDFlash: true) cleanly falls back to [1, 2].
        let strippedP4 = makeEntry(tokens: [1, 2, 3, 4], finalNormRow: Data(repeating: 5, count: 8), bytes: 64)
        cache.store(entry: strippedP4, isBranchCheckpoint: true)
        XCTAssertEqual(
            cache.matchLongestPrefix(tokens: [1, 2, 3, 4, 5], salt: nil, limit: 5)?.key.tokens,
            [1, 2, 3, 4]
        )
        XCTAssertEqual(
            cache.matchLongestPrefix(tokens: [1, 2, 3, 4, 5], salt: nil, limit: 5,
                                     requireLSA: true, requireDFlash: true)?.key.tokens,
            [1, 2]
        )

        cache.reconfigure(warmByteLimit: 4096, maxEntries: 8, maxSlots: 1)
        XCTAssertEqual(cache.core.maxSlots, 1)
    }

    func testWavefrontUnpinnedFullSnapshotEvictsBeforePinnedSoloSlotAndReadOnlyProbePreservesLRU() {
        let cache = QWInkling2PrefixCache(warmByteLimit: 2000, maxEntries: 8, maxSlots: 2)
        let solo0 = QWInkling2PrefixCache.Entry(
            key: QWInkling2PrefixCache.Key(salt: nil, tokens: [1, 2, 3, 4]),
            convData: Data(repeating: 1, count: 16), visitSlices: [],
            dflashState: Data(repeating: 9, count: 16),
            lsaIndexerData: Data(repeating: 7, count: 16),
            finalNormRow: Data(repeating: 3, count: 8), byteCount: 1000
        )
        let wave1 = makeEntry(tokens: [10, 11, 12, 13], finalNormRow: Data(repeating: 4, count: 8), bytes: 850)
        cache.store(entry: solo0)
        cache.store(entry: wave1, isBranchCheckpoint: false, pinToSlot: false)

        // Read-only probe (`touchOnHit: false`) must not promote wave1 ahead of solo0.
        XCTAssertNotNil(cache.matchLongestPrefix(tokens: [10, 11, 12, 13], salt: nil, limit: 4,
                                                 allowExact: true, touchOnHit: false))

        // Incoming 1000-byte solo1 needs 850 bytes: unslotted wave1 evicts in Pass 1 while rich pinned solo0 survives.
        let solo1 = QWInkling2PrefixCache.Entry(
            key: QWInkling2PrefixCache.Key(salt: nil, tokens: [20, 21, 22, 23]),
            convData: Data(repeating: 2, count: 16), visitSlices: [],
            dflashState: Data(repeating: 8, count: 16),
            lsaIndexerData: Data(repeating: 6, count: 16),
            finalNormRow: Data(repeating: 5, count: 8), byteCount: 1000
        )
        cache.store(entry: solo1)
        XCTAssertNotNil(cache.matchLongestPrefix(tokens: [1, 2, 3, 4], salt: nil, limit: 4,
                                                 allowExact: true, requireLSA: true, requireDFlash: true))
        XCTAssertNil(cache.matchLongestPrefix(tokens: [10, 11, 12, 13], salt: nil, limit: 4, allowExact: true))
        XCTAssertNotNil(cache.matchLongestPrefix(tokens: [20, 21, 22, 23], salt: nil, limit: 4,
                                                 allowExact: true, requireLSA: true, requireDFlash: true))
    }

    func testPlanCompanionWaveSlotsPreservesScaledWarmHeadroom() throws {
        let giB = 1 << 30
        let plan = try QWCapacityPlan.plan(
            nativeWindow: 131_072, requested: 32_768, perTokenBytes: 65_536,
            fixedBytes: 30 * giB, availableBytes: 52 * giB, yarnAllowed: false
        )
        let sizing = QWInkling2Runtime.AdmissionSizing(
            payRowBytes: 256, metaRowBytes: 16, kvRowTotal: 544,
            slidingVisits: 4, globalVisits: 4, slidingCap: 4096, convBytes: 16 << 20,
            weightsEst: 28 * giB, fixedScratchEst: 2 * giB, perTokBytes: 65_536,
            availableBytes: 52 * giB, capacityPlan: plan, alignedCap: 32_768, finalCap: 32_768,
            totalPlannedBytes: 42 * giB
        )
        // With 10 GiB free and 12 GiB requested warm cache, companion wave slots must stay at 1.
        let tight = QWInkling2Runtime.planCompanionWaveSlots(
            sizing: sizing, maxConcurrentSessions: 4, requestedWarmCacheBytes: 12 * giB
        )
        XCTAssertEqual(tight.targetSlots, 1)
        // With 2 GiB requested warm cache, companion wave slots fit cleanly within 10 GiB headroom.
        let roomy = QWInkling2Runtime.planCompanionWaveSlots(
            sizing: sizing, maxConcurrentSessions: 4, requestedWarmCacheBytes: 2 * giB
        )
        XCTAssertGreaterThan(roomy.targetSlots, 1)
    }

    func testLSAMZFPolarWarmKeyAndStandaloneCacheFailClosed() throws {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true", "Requires Metal HAL")
        guard let device = MTLCreateSystemDefaultDevice(),
              let slab = device.makeBuffer(length: 16, options: .storageModeShared) else { return }
        let cache = QWInkling2PrefixCache(warmByteLimit: 8192, maxEntries: 8)
        let polarEntry = QWInkling2PrefixCache.Entry(
            key: QWInkling2PrefixCache.Key(salt: "s1", lsaMZFPolar: true, tokens: [1, 2, 3, 4]),
            convData: Data(repeating: 1, count: 16), visitSlices: [],
            lsaIndexerData: Data(repeating: 7, count: 34),
            finalNormRow: Data(repeating: 3, count: 16), byteCount: 128
        )
        cache.store(entry: polarEntry)
        XCTAssertNil(cache.matchLongestPrefix(
            tokens: [1, 2, 3, 4], salt: "s1", limit: 4, allowExact: true, requireLSA: true, lsaMZFPolar: false))
        XCTAssertNotNil(cache.matchLongestPrefix(
            tokens: [1, 2, 3, 4], salt: "s1", limit: 4, allowExact: true, requireLSA: true, lsaMZFPolar: true))

        let hal = try QWHal(geometry: .qwen38_27b)
        let basis = QWLSASidecar.synthesizeDeterministicOrthogonalBasis(
            inDim: QWModelGeometry.qwen38_27b.lsaInputDim, indexDim: 64, seed: 9)
        let lw = QWLSAOperator.LayerWeights(physicalLayer: 3, wqIdxF16: basis, wkIdxF16: basis)
        let opPolar = try QWLSAOperator(
            hal: hal, geometry: .qwen38_27b,
            config: QWLSAConfig(mode: .svd, budget: 512, clusterBlock: 512, mzfMode: .polarNAX),
            indexDim: 64, layerWeights: [lw], maxContext: 4096, maxPrefillChunk: 128, mzfMode: .polarNAX)
        let opOff = try QWLSAOperator(
            hal: hal, geometry: .qwen38_27b,
            config: QWLSAConfig(mode: .svd, budget: 512, clusterBlock: 512, mzfMode: .off),
            indexDim: 64, layerWeights: [lw], maxContext: 4096, maxPrefillChunk: 128, mzfMode: .off)

        let slot = Ink2SlotState(
            slotIndex: 0, capacity: 64, visitKVs: [],
            convStatesSlab: slab, residentStateBytes: 16, stateBuffers: [slab]
        )
        let captured = QWInkling2PrefixCache.capture(
            slot: slot, kvModeRaw: 0, lsaOperator: opPolar,
            tokens: [1, 2, 3, 4], salt: nil, slidingWindow: 64,
            finalNormRow: Data(repeating: 2, count: 16)
        )
        XCTAssertTrue(captured.key.lsaMZFPolar)
        let tmpURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("ink2-polar-\(UUID().uuidString).qwcache")
        defer { try? FileManager.default.removeItem(at: tmpURL) }
        _ = try QWInkling2PrefixCache.writeStandaloneFile(
            entry: captured, to: tmpURL, geometryDigest: "dig1",
            kvModeRaw: 0, slidingWindow: 64, hidden: 8, vocab: 64)
        let readPolar = try QWInkling2PrefixCache.readStandaloneFile(
            from: tmpURL, expectedGeometryDigest: "dig1", expectedKVModeRaw: 0,
            expectedSlidingWindow: 64, expectedHidden: 8, expectedVocab: 64,
            slot: slot, lsaOperator: opPolar, hasDFlash: false)
        XCTAssertTrue(readPolar.key.lsaMZFPolar)
        XCTAssertThrowsError(try QWInkling2PrefixCache.readStandaloneFile(
            from: tmpURL, expectedGeometryDigest: "dig1", expectedKVModeRaw: 0,
            expectedSlidingWindow: 64, expectedHidden: 8, expectedVocab: 64,
            slot: slot, lsaOperator: opOff, hasDFlash: false))
    }
}
