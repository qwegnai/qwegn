// QWEngineTests — C21 leg 1: the orchestrator's planning laws.
//
// Cadence (L1), prefill chunking + head-at-last (L2), decode-step ordering
// Full note: docs/STYLE_NOTES.md#QWEngineTests.swift.
import XCTest
import Metal
import QWCore
import QWAlloc
import QWMM
import QWQuant
import QWGEMM
@testable import QWEngine

final class QWEngineTests: XCTestCase {

    // MARK: - CPU-tail ledger

    func testEncodeLedger() {
        let led = QWEncodeLedger(budgetMicros: 300)
        XCTAssertEqual(led.summary().n, 0)
        for v in [120.0, 80.0, 310.0, 90.0, 100.0] { led.record(micros: v) }
        let s = led.summary()
        XCTAssertEqual(s.n, 5)
        XCTAssertEqual(s.p50, 100.0)
        XCTAssertEqual(s.max, 310.0)
        XCTAssertEqual(s.overBudget, 1)                          // exactly the one over
    }

    func testPrefillTimingLedgerRecordsOptionalGpuTimeAndResets() {
        let ledger = QWPrefillTimingLedger()
        ledger.record(encodeMicros: 999, gpuMicros: 999)
        XCTAssertTrue(ledger.values().isEmpty)
        ledger.setEnabled(true)
        ledger.record(encodeMicros: 120, gpuMicros: 80)
        ledger.record(encodeMicros: 100, gpuMicros: nil)
        XCTAssertEqual(ledger.values().map(\.encodeMicros), [120, 100])
        XCTAssertEqual(ledger.values().map(\.gpuMicros), [80, nil])
        ledger.reset()
        ledger.setEnabled(false)
        XCTAssertTrue(ledger.values().isEmpty)
    }

    func testPrefillScratchEvictionAutoTriggersOnHighWiredArenaRatio() {
        let uma128 = UInt64(128) << 30
        XCTAssertFalse(
            QWPrefillScratchEvictionPolicy.auto.shouldEvict(
                totalMemoryBytes: uma128,
                wiredEngineBytes: 22 << 30))
        XCTAssertTrue(
            QWPrefillScratchEvictionPolicy.auto.shouldEvict(
                totalMemoryBytes: uma128,
                wiredEngineBytes: 100 << 30))
        XCTAssertTrue(
            QWPrefillScratchEvictionPolicy.always.shouldEvict(
                totalMemoryBytes: uma128,
                wiredEngineBytes: 0))
        XCTAssertFalse(
            QWPrefillScratchEvictionPolicy.never.shouldEvict(
                totalMemoryBytes: UInt64(32) << 30,
                wiredEngineBytes: 28 << 30))
        // 36 GiB Macs (M3 Pro / M4 Pro = 38.65 GB decimal) must trigger <= 36.5 GiB eviction.
        XCTAssertTrue(
            QWPrefillScratchEvictionPolicy.auto.shouldEvict(
                totalMemoryBytes: UInt64(36) << 30,
                wiredEngineBytes: 12 << 30))
    }

    func testPrefixCacheCoordinatorSupportsSSDOnlyAndReportsDiskChargedBytes() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("qw-ssd-only-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let cfg = QWCacheConfig(warmByteLimit: 0, ssdByteLimit: 64 << 20, entryLimit: 8, cacheDirectory: tmp, wipeOnStart: true)
        let coord = try QWPrefixCacheCoordinator(config: cfg, vocab: 128)
        XCTAssertTrue(coord.isEnabled)
        XCTAssertNil(coord.warmStore)
        XCTAssertNotNil(coord.diskManager)

        let dummyResult = QWGreedyGenerationLoop.Result(tokens: [1, 2], stepMs: [1.0], stepTokenCounts: [1])
        let snap = QWPrefixCacheCoordinator.buildMetricsSnapshot(
            promptCount: 32, output: dummyResult, prefillSec: 0.1, decodeSec: 0.1, firstTokenSec: 0.1,
            speculative: false, matchedTokens: 16, tier: QWPrefixCacheTier.coldSSD.rawValue,
            skippedOversize: false, store: nil, diskManager: coord.diskManager
        )
        XCTAssertTrue(snap.cache.hit)
        XCTAssertEqual(snap.cache.tier, QWPrefixCacheTier.coldSSD.rawValue)
        XCTAssertEqual(snap.cache.chargedBytes, coord.diskManager?.chargedBytes ?? -1)
    }
}
