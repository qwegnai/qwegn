import XCTest
@testable import QWEngine

/// The HyperStream prefix cache's wiring: the RAM answers while it has
/// room, the disk answers the rest, and neither tier is advertised
/// without the plumbing that feeds it.
final class FNPrefixCacheWiringTests: XCTestCase {
    private static let cacheSources = [
        "Sources/Runtime/QWEngine/Driver/HyperStream/FNPrefixCache.swift",
        "Sources/Runtime/QWEngine/Driver/HyperStream/FNPrefixCache+Save.swift",
    ]
    private static let engineSources = [
        "Sources/Runtime/QWEngine/Driver/HyperStream/QWHyperStreamRuntime.swift",
        "Sources/Runtime/QWEngine/Driver/HyperStream/QWHyperStreamRuntime+Seam.swift",
    ]
    private static let moduleSource = "Sources/Runtime/QWEngine/Module/DenseModule.swift"
    private static let generationSource = "Sources/Runtime/QWEngine/Driver/HyperStream/QWHyperStreamRuntime+Generation.swift"
    private static let conformanceSource = "Sources/Runtime/QWEngine/Generation/QWEngineDriverConformance.swift"

    /// The source of a file (or split family of files), read from the package root.
    private static func read(_ relativePaths: [String]) throws -> String {
        try relativePaths.map { try read($0) }.joined(separator: "\n")
    }

    /// The source of a file, read from the package root.
    private static func read(_ relativePath: String) throws -> String {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()   // QWFlashNextTests
            .deletingLastPathComponent()   // Tests
            .deletingLastPathComponent()   // package root
        return try String(contentsOf: root.appendingPathComponent(relativePath), encoding: .utf8)
    }

    /// The RAM answers before the disk does. The order is the policy: a
    /// hit in the RAM costs no disk at all.
    func testTheRamTierIsAskedBeforeTheDisk() throws {
        let source = try Self.read(Self.cacheSources)
        let warmDispatch = try XCTUnwrap(source.range(of: "lookupWarmPrefixTier("),
                                          "the lookup no longer asks the warm RAM tier")
        let coldDispatch = try XCTUnwrap(source.range(of: "lookupColdPrefixTier("),
                                          "the lookup no longer falls back to the cold SSD tier")
        XCTAssertLessThan(warmDispatch.lowerBound, coldDispatch.lowerBound,
                           "the RAM must answer before the disk does")
        let warm = try XCTUnwrap(source.range(of: "warm.blob(name:"),
                                  "the warm tier lookup no longer reads blobs from RAM")
        let cold = try XCTUnwrap(source.range(of: "readPrefixFile(url:"),
                                  "the cold tier lookup no longer reads blobs from disk")
        XCTAssertLessThan(warm.lowerBound, cold.lowerBound,
                           "the warm tier implementation must precede disk reads")
    }

    /// The disk tier is read only when it is on. With no room on the
    /// disk there is nothing to read.
    func testTheDiskIsOnlyReadWhenTheColdTierIsOn() throws {
        let source = try Self.read(Self.cacheSources)
        XCTAssertTrue(source.contains("guard prefixCacheSSDByteLimit > 0, let cacheDir else { return nil }"),
                      "the disk tier must be gated on the cold limit")
    }

    /// With no tier to hold it, the prefix is not built at all: the
    /// blob is a hundred megabytes of copy.
    func testNothingIsBuiltWhenNoTierCanHoldIt() throws {
        let source = try Self.read(Self.cacheSources)
        XCTAssertTrue(source.contains("guard prefixCacheSSDByteLimit > 0 || prefixCacheWarmStore != nil else { return }"),
                      "the save path must not build a prefix no tier can hold")
    }

    /// A prefix the cold tier cannot hold is not written to it: the
    /// tier stays inside the limit the settings gave it.
    func testTheColdTierNeverGrowsPastItsLimit() throws {
        let source = try Self.read(Self.cacheSources)
        XCTAssertTrue(source.contains("out.count <= prefixCacheSSDByteLimit"),
                      "a prefix bigger than the cold limit must not be written to it")
    }

    /// The tier is the one that served the prefix. The name is not
    /// written down where the engine can be.
    func testTheTierIsNotAWrittenDownName() throws {
        for path in [Self.moduleSource, Self.generationSource, Self.conformanceSource] {
            let source = try Self.read(path)
            XCTAssertFalse(source.contains("\"cold_ssd\""),
                           "\(path) writes the tier down instead of reporting the one that served it")
        }
    }

    /// The engine runs its cache paths when a tier is on, not when a
    /// directory happens to be there.
    func testTheEngineRunsItsCacheWhenATierIsOn() throws {
        let source = try Self.read(Self.engineSources)
        XCTAssertTrue(source.contains("let canUsePrefixCache = hasPrefixCacheTier && session.usePrefixCache"),
                      "the cache gate must combine tier availability with session opt-in")
        XCTAssertTrue(source.contains("if canUsePrefixCache,"),
                      "the lookup must run when a tier is on")
        XCTAssertFalse(source.contains("if let cacheDir = prefixCacheDirectory,\n               let restored"),
                       "the lookup must not wait for a cache directory")
    }

    func testPromptsAbove4096TokensAreNotRejectedBySavePrefixCache() throws {
        let source = try Self.read(Self.cacheSources)
        XCTAssertFalse(source.contains("N <= 4096"),
                       "savePrefixCache must not cap cached prefixes at 4096 tokens")
        XCTAssertTrue(source.contains("guard N >= 128 else { return }"),
                      "savePrefixCache must retain prefixes >= 128 tokens")
    }

    func testColdSSDSavesEvenWhenWarmStoreIsPresent() throws {
        let source = try Self.read(Self.cacheSources)
        XCTAssertFalse(source.contains("prefixCacheWarmStore == nil"),
                       "Cold SSD write must not be skipped when Warm RAM store is enabled")
    }

    func testWarmStoreEvictsOldestEntriesAndNotifiesCallback() {
        let store = FNPrefixWarmStore(byteLimit: 100)
        var evictedRecords: [(Int, Int)] = []
        store.onEvict = { tokCount, freedBytes in
            evictedRecords.append((tokCount, freedBytes))
        }
        store.store(name: "fn_entry_0000000000000001_1024.qwcache", blob: Data(count: 60))
        XCTAssertEqual(store.state.entries, 1)
        XCTAssertEqual(store.state.bytes, 60)

        // Storing a second 60-byte blob exceeds the 100-byte limit and must evict the first entry
        store.store(name: "fn_entry_0000000000000002_2048.qwcache", blob: Data(count: 60))
        XCTAssertEqual(store.state.entries, 1)
        XCTAssertEqual(store.state.bytes, 60)
        XCTAssertFalse(store.contains(name: "fn_entry_0000000000000001_1024.qwcache"))
        XCTAssertTrue(store.contains(name: "fn_entry_0000000000000002_2048.qwcache"))
        XCTAssertEqual(evictedRecords.count, 1)
        XCTAssertEqual(evictedRecords.first?.0, 1024)
        XCTAssertEqual(evictedRecords.first?.1, 60)
    }

    func testSerialMountCanReuseDFlashPrefixCacheWhileDFlashRequiresBlob() throws {
        XCTAssertEqual(QWHyperStreamRuntime.FNPrefixHeader.version, 2,
                       "FNPrefixHeader.version must be bumped to 2 for unified HyperStream runtime")

        let restoreSource = try Self.read("Sources/Runtime/QWEngine/Driver/HyperStream/FNPrefixCache.swift")
        XCTAssertTrue(restoreSource.contains("return dflashPrefixMarker.map { [$0, nil] } ?? [nil]"),
                      "DFlash engines must fall back to drafter-less .qwcache entries when no DFlash-tagged entry matches")
        XCTAssertTrue(restoreSource.contains("dSlot.validStart = N"),
                      "restoring a drafter-less .qwcache under DFlash must clamp validStart to N")

        let mountSource = try Self.read("Sources/Runtime/QWEngine/Driver/HyperStream/FNPrefixCache+Save.swift")
        XCTAssertTrue(mountSource.contains("if fileHasDFlash, let dflash = self.dflash"),
                      "non-DFlash engines must skip DFlash payload check so --mtp-drafts 0 can mount a DFlash .qwcache")
        XCTAssertFalse(mountSource.contains("rebuild with qwg index --mtp-backend dflash2"),
                       "DFlash engines must accept drafter-less standalone .qwcache via validStart decoupling")
    }

    func testRestoreDefersWatermarkUntilAfterGPUFinalizationAndLogsFailures() throws {
        let restoreSource = try Self.read("Sources/Runtime/QWEngine/Driver/HyperStream/FNPrefixCache.swift")
        let finalizeRange = try XCTUnwrap(restoreSource.range(of: "let hit = try finalizeRestoredGPUState("))
        let watermarkRange = try XCTUnwrap(restoreSource.range(of: "residentKVWatermark.recordRestored("))
        XCTAssertLessThan(finalizeRange.lowerBound, watermarkRange.lowerBound,
                          "residentKVWatermark must update only after LSA/MTP GPU finalization succeeds")
        XCTAssertTrue(restoreSource.contains("emitRestoreFailure("))
        XCTAssertTrue(restoreSource.contains("if QWHal.isCommandQueuePoisonError(error) { throw error }"))
        XCTAssertTrue(restoreSource.contains("highWaterPos = max(highWaterPos, prevHighWater)"))
        XCTAssertTrue(restoreSource.contains("warm.blob(name: name, touchOnHit: false)"))
        XCTAssertTrue(restoreSource.contains("QWPrefixColdStore.touch(url)"))

        let saveSource = try Self.read("Sources/Runtime/QWEngine/Driver/HyperStream/FNPrefixCache+Save.swift")
        XCTAssertTrue(saveSource.contains("if !inWarm, diskURL != nil { Self.syncColdWriteIfInFlight(filename) }"))
        XCTAssertTrue(saveSource.contains("Self.beginInFlightColdWrite(filename)"))
        XCTAssertTrue(saveSource.contains("onEvent(.ioFailure(operation: .write, message: message))"))

        let recurrentSource = try Self.read("Sources/Runtime/QWEngine/Driver/HyperStream/FNPrefixCache+Recurrent.swift")
        XCTAssertTrue(recurrentSource.contains("warm.touch(name: candidate.name)"))
        XCTAssertTrue(recurrentSource.contains("QWPrefixColdStore.touch(donorURL)"))
        XCTAssertTrue(recurrentSource.contains("Self.syncColdWriteIfInFlight(name)"))

        let genSource = try Self.read(Self.generationSource)
        XCTAssertTrue(genSource.contains("Self.drainSSDWriteQueue()"))
        XCTAssertTrue(genSource.contains("Self.syncColdWriteIfInFlight(name)"))
        let runtimeSource = try Self.read("Sources/Runtime/QWEngine/Driver/HyperStream/QWHyperStreamRuntime.swift")
        XCTAssertTrue(runtimeSource.contains("Self.drainSSDWriteQueue()"))

        let ink2Source = try Self.read("Sources/Runtime/QWEngine/Driver/Inkling2/QWInkling2Runtime+TrunkConformance.swift")
        XCTAssertTrue(ink2Source.contains("sink(.ioFailure(operation: .restore, message: message))"))
    }

    func testDeferredPrefixSavePoolSplitParityAndSchedulerWiring() throws {
        let stride = 64
        let capBytes = 1024
        for n in [1, 2, 3, 4, 5, 7, 8, 13, 16, 63, 64, 65, 100] {
            let split = QWHyperStreamRuntime.splitPooledBytesForDeferredSave(
                tokenCount: n, poolBlockStride: stride, pooledBufferBytes: capBytes
            )
            let expectedTotal = min(capBytes, stride * ((n + 3) / 4))
            XCTAssertEqual(split.fullBytes + split.tailBytes, expectedTotal, "N=\(n)")
            if n % 4 == 0 {
                XCTAssertEqual(split.tailBytes, 0, "aligned N=\(n) must have zero partial block")
            } else if expectedTotal > stride * (n / 4) {
                XCTAssertEqual(split.tailBytes, expectedTotal - stride * (n / 4), "unaligned N=\(n)")
            }
            // Simulate T0 capture + decode mutation of partial block (N-1)/4 + T1 assembly.
            var pooled = Data((0..<capBytes).map { UInt8(($0 &* 31 &+ n) & 0xFF) })
            let syncSlice = pooled.prefix(expectedTotal)
            let tailSnap = split.tailBytes > 0 ? Data(pooled[split.fullBytes..<(split.fullBytes + split.tailBytes)]) : Data()
            if split.tailBytes > 0 {
                for b in split.fullBytes..<(split.fullBytes + split.tailBytes) { pooled[b] ^= 0xAA }
            }
            var assembled = Data(pooled.prefix(split.fullBytes))
            assembled.append(tailSnap)
            XCTAssertEqual(assembled, Data(syncSlice), "deferred pool reassembly must be byte-exact for N=\(n)")
        }

        let driveSrc = try Self.read("Sources/Runtime/QWEngine/Driver/HyperStream/FNGPUBatchScheduler+Drive.swift")
        let promoFinalize = try XCTUnwrap(driveSrc.range(of: "engine.finalizeDeferredPrefixSave(&job0.session)"))
        let setBatch = try XCTUnwrap(driveSrc.range(of: "for s in allActiveSlots { coordinator.job(at: s)?.inBatchMode = true }"))
        XCTAssertLessThan(promoFinalize.lowerBound, setBatch.lowerBound)
        XCTAssertTrue(driveSrc.contains("let canDeferKV = !done && job.generatedTokens.count < effectiveMaxNew"))

        let schedSrc = try Self.read("Sources/Runtime/QWEngine/Driver/HyperStream/FNGPUBatchScheduler.swift")
        let promiseDone = try XCTUnwrap(schedSrc.range(of: "job.promise.complete(.success(out))"))
        let finishFinalize = try XCTUnwrap(schedSrc.range(of: "engine.finalizeDeferredPrefixSave(&job.session)"))
        let postDecode = try XCTUnwrap(schedSrc.range(of: "engine.savePostDecodePrefixCache(&job.session)"))
        XCTAssertLessThan(promiseDone.lowerBound, finishFinalize.lowerBound)
        XCTAssertLessThan(finishFinalize.lowerBound, postDecode.lowerBound)
        XCTAssertTrue(schedSrc.contains("job.session.deferredPrefixSave = nil"))

        let trunkSrc = try Self.read("Sources/Runtime/QWEngine/Core/QWTrunkExecutor.swift")
        XCTAssertTrue(trunkSrc.contains("var supportsInterleavedSolo: Bool { batchMaxSlots >= 2 }"))
    }
}
