// QWResidencyAdmissionTests.swift — Deterministic unit tests for unified 128 GB UMA residency admission.

import XCTest
@testable import QWCore

final class QWResidencyAdmissionTests: XCTestCase {
    private let GiB = 1 << 30
    private let MiB = 1 << 20

    func testFlashNextDeduplicatesPackDiskSizeAndGPUPLE() {
        // Reproduces F5: QWP pack tensor-table under-report (~3.5 GiB) vs real 67.71 GiB .qwp + 27.13 GiB VQ2 PLE.
        let synthetic = QWSyntheticDeviceMemorySnapshot(
            physicalBytes: 128 * GiB,
            reclaimableBytes: 108 * GiB,
            maxWorkingSetBytes: 118 * GiB
        )
        let qwpDiskBytes = 68 * GiB
        let pleBytes = 27 * GiB
        let scratchBytes = 2244 * MiB
        let admission = QWResidencyAdmission.planHyperStream(
            weightsEstimate: 3500 * MiB,
            packDiskBytes: qwpDiskBytes,
            gpuPLEBytes: pleBytes,
            ngramRowCacheBytes: 0,
            baseScratchBytes: scratchBytes,
            retainedPrefillBytes: 512 * MiB,
            lsaClusterBytes: 0,
            minKVBytes: 512 * MiB,
            requestedWarmCacheBytes: 8 * GiB,
            requestedSessions: 8,
            snapshot: synthetic.capture()
        )
        XCTAssertEqual(admission.weightsBytes, qwpDiskBytes)
        XCTAssertEqual(admission.pleResidentBytes, pleBytes)
        XCTAssertEqual(admission.fixedScratchBytes, (2244 + 512) * MiB)
        XCTAssertGreaterThan(admission.totalFixedBytes, 97 * GiB)
        // Post-wire reclaimable = 108 - ~98.2 = ~9.8 GiB; minus 6 GiB floor leaves ~3.8 GiB warm cache (< 8 GiB).
        XCTAssertTrue(admission.warmCache.clamped)
        XCTAssertLessThan(admission.warmCache.admittedWarmBytes, 5 * GiB)
        XCTAssertGreaterThan(admission.warmCache.admittedWarmBytes, 2 * GiB)
    }

    func testGLM53FlashPostWireClampsWarmCacheToZero() {
        // Reproduces P0.1: GLM-5.3-Flash SHVQ3/4 wires ~104 GiB on 128 GiB UMA, leaving ~4 GiB reclaimable.
        let postWireSnapshot = QWSyntheticDeviceMemorySnapshot(
            physicalBytes: 128 * GiB,
            reclaimableBytes: 4 * GiB,
            maxWorkingSetBytes: 118 * GiB
        )
        let res = QWResidencyAdmission.clampWarmCache(
            requestedWarmBytes: 8 * GiB,
            requestedSessions: 8,
            wiredEngineBytes: 104 * GiB,
            measuredAfterWire: true,
            snapshot: postWireSnapshot.capture()
        )
        XCTAssertEqual(res.admittedWarmBytes, 0)
        XCTAssertEqual(res.maxConcurrentSessions, 1)
        XCTAssertTrue(res.clamped)
    }

    func testMediumModelPreservesRequestedWarmCache() {
        let postWireSnapshot = QWSyntheticDeviceMemorySnapshot(
            physicalBytes: 128 * GiB,
            reclaimableBytes: 86 * GiB,
            maxWorkingSetBytes: 118 * GiB
        )
        let res = QWResidencyAdmission.clampWarmCache(
            requestedWarmBytes: 8 * GiB,
            requestedSessions: 8,
            wiredEngineBytes: 18 * GiB,
            measuredAfterWire: true,
            snapshot: postWireSnapshot.capture()
        )
        XCTAssertEqual(res.admittedWarmBytes, 8 * GiB)
        XCTAssertEqual(res.maxConcurrentSessions, 8)
        XCTAssertFalse(res.clamped)
    }

    func testSmallUnitFixtureUnderOneGiBIsNeverClamped() {
        let contendedSnapshot = QWSyntheticDeviceMemorySnapshot(
            physicalBytes: 16 * GiB,
            reclaimableBytes: 512 * MiB
        )
        let res = QWResidencyAdmission.clampWarmCache(
            requestedWarmBytes: 256 * MiB,
            requestedSessions: 4,
            wiredEngineBytes: 128 * MiB,
            measuredAfterWire: true,
            snapshot: contendedSnapshot.capture()
        )
        XCTAssertEqual(res.admittedWarmBytes, 256 * MiB)
        XCTAssertEqual(res.maxConcurrentSessions, 4)
        XCTAssertFalse(res.clamped)
    }

    func testPLEAdmissibilityHonorsPhysicalAndReclaimableCaps() {
        let fit128 = QWSyntheticDeviceMemorySnapshot(
            physicalBytes: 128 * GiB,
            reclaimableBytes: 108 * GiB,
            maxWorkingSetBytes: 118 * GiB
        )
        XCTAssertTrue(QWResidencyAdmission.isPLEAdmissible(
            weightsEstimate: 4 * GiB,
            packDiskBytes: 68 * GiB,
            fixedScratchBytes: 2 * GiB,
            pleFileBytes: 27 * GiB,
            minKVBytes: 1 * GiB,
            snapshot: fit128.capture()
        ))

        let contended128 = QWSyntheticDeviceMemorySnapshot(
            physicalBytes: 128 * GiB,
            reclaimableBytes: 72 * GiB,
            maxWorkingSetBytes: 118 * GiB
        )
        XCTAssertFalse(QWResidencyAdmission.isPLEAdmissible(
            weightsEstimate: 4 * GiB,
            packDiskBytes: 68 * GiB,
            fixedScratchBytes: 2 * GiB,
            pleFileBytes: 27 * GiB,
            minKVBytes: 1 * GiB,
            snapshot: contended128.capture()
        ))
    }

    func testDecisionSidecarAdmissionOnSmallHostEnforcesLargeAndAllowsTinyFixture() {
        let smallHost = QWDeviceMemorySnapshot(physicalBytes: 7 * GiB, reclaimableBytes: 2 * GiB)
        let tiny = QWResidencyAdmission.admitDecisionSidecar(
            primaryWiredBytes: 0,
            sidecarEstimateBytes: 256 * MiB,
            requestedWarmCacheBytes: 1 * GiB,
            requestedSessions: 4,
            snapshot: smallHost
        )
        XCTAssertTrue(tiny.admitted)

        let large = QWResidencyAdmission.admitDecisionSidecar(
            primaryWiredBytes: 0,
            sidecarEstimateBytes: 2 * GiB,
            requestedWarmCacheBytes: 1 * GiB,
            requestedSessions: 4,
            snapshot: smallHost
        )
        XCTAssertFalse(large.admitted)

        let explicitReserveRefused = QWResidencyAdmission.admitDecisionSidecar(
            primaryWiredBytes: 0,
            sidecarEstimateBytes: 256 * MiB,
            requestedWarmCacheBytes: 1 * GiB,
            requestedSessions: 4,
            osReserveGiB: 8.0,
            snapshot: smallHost
        )
        XCTAssertFalse(explicitReserveRefused.admitted)
    }

    func testPLEAdmissibilityRespectsExplicitOSReserveOverride() {
        let tight128 = QWSyntheticDeviceMemorySnapshot(
            physicalBytes: 128 * GiB,
            reclaimableBytes: 104 * GiB,
            maxWorkingSetBytes: 118 * GiB
        )
        XCTAssertTrue(QWResidencyAdmission.isPLEAdmissible(
            weightsEstimate: 4 * GiB,
            packDiskBytes: 68 * GiB,
            fixedScratchBytes: 2 * GiB,
            pleFileBytes: 27 * GiB,
            minKVBytes: 1 * GiB,
            osReserveGiB: 8.0,
            snapshot: tight128.capture()
        ))
        XCTAssertFalse(QWResidencyAdmission.isPLEAdmissible(
            weightsEstimate: 4 * GiB,
            packDiskBytes: 68 * GiB,
            fixedScratchBytes: 2 * GiB,
            pleFileBytes: 27 * GiB,
            minKVBytes: 1 * GiB,
            osReserveGiB: 32.0,
            snapshot: tight128.capture()
        ))
    }

    func testHyperStreamOnDiskFootprintSupportsFlatAndLegacyNgram() throws {
        let fm = FileManager.default
        let base = fm.temporaryDirectory.appendingPathComponent("qw-footprint-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: base) }

        let flatDir = base.appendingPathComponent("flat-pack", isDirectory: true)
        try fm.createDirectory(at: flatDir, withIntermediateDirectories: true)
        try Data(repeating: 0xAA, count: 4096).write(to: flatDir.appendingPathComponent("model.qwp"))
        try Data(repeating: 0xBB, count: 2048).write(to: flatDir.appendingPathComponent("ngram.bin"))
        let flatFootprint = QWResidencyAdmission.hyperStreamOnDiskFootprint(packPath: flatDir.path, minWeightsBytes: 1024)
        XCTAssertEqual(flatFootprint.weightsBytes, 4096)
        XCTAssertEqual(flatFootprint.pleBytes, 2048)

        let legacyDir = base.appendingPathComponent("legacy-pack", isDirectory: true)
        let legacyAssets = legacyDir.appendingPathComponent("assets", isDirectory: true)
        try fm.createDirectory(at: legacyAssets, withIntermediateDirectories: true)
        try Data(repeating: 0xCC, count: 4096).write(to: legacyDir.appendingPathComponent("model.qwp"))
        try Data(repeating: 0xDD, count: 3072).write(to: legacyAssets.appendingPathComponent("ngram.bin"))
        let legacyFootprint = QWResidencyAdmission.hyperStreamOnDiskFootprint(packPath: legacyDir.path, minWeightsBytes: 1024)
        XCTAssertEqual(legacyFootprint.weightsBytes, 4096)
        XCTAssertEqual(legacyFootprint.pleBytes, 3072)

        let streamedFootprint = QWResidencyAdmission.hyperStreamOnDiskFootprint(
            packPath: flatDir.path, minWeightsBytes: 1024, streamNgrams: true
        )
        XCTAssertEqual(streamedFootprint.pleBytes, 64 * MiB)
    }

    func testClampWarmCacheScalesReservesAcross16To128GiBHosts() {
        let snap16 = QWDeviceMemorySnapshot(physicalBytes: 16 * GiB, reclaimableBytes: 5 * GiB)
        let res16 = QWResidencyAdmission.clampWarmCache(
            requestedWarmBytes: 4 * GiB, requestedSessions: 4,
            wiredEngineBytes: 9 * GiB, measuredAfterWire: true, snapshot: snap16
        )
        XCTAssertEqual(res16.admittedWarmBytes, 3 * GiB)
        XCTAssertTrue(res16.clamped)

        let snap32 = QWDeviceMemorySnapshot(physicalBytes: 32 * GiB, reclaimableBytes: 7 * GiB)
        let res32 = QWResidencyAdmission.clampWarmCache(
            requestedWarmBytes: 4 * GiB, requestedSessions: 4,
            wiredEngineBytes: 22 * GiB, measuredAfterWire: true, snapshot: snap32
        )
        XCTAssertEqual(res32.admittedWarmBytes, 3 * GiB)
    }

    func testShouldAutoStreamPLETriggersOn64GiBM1MaxAndPreserves128GiBIdle() {
        let m1Max64 = QWDeviceMemorySnapshot(physicalBytes: 64 * GiB, reclaimableBytes: 46 * GiB, maxWorkingSetBytes: 48 * GiB)
        XCTAssertTrue(QWResidencyAdmission.shouldAutoStreamPLE(
            weightsEstimate: 20 * GiB, packDiskBytes: 21 * GiB, baseScratchBytes: 3 * GiB,
            retainedPrefillWithPLE: 2 * GiB, retainedPrefillStreaming: 2 * GiB,
            pleFileBytes: 11 * GiB, ngramRowCacheBytes: 64 * MiB, minKVBytes: 4 * GiB,
            requestedWarmCacheBytes: 6 * GiB, requestedSessions: 4, snapshot: m1Max64
        ))

        XCTAssertFalse(QWResidencyAdmission.shouldAutoStreamPLE(
            weightsEstimate: 20 * GiB, packDiskBytes: 21 * GiB, baseScratchBytes: 3 * GiB,
            retainedPrefillWithPLE: 2 * GiB, retainedPrefillStreaming: 2 * GiB,
            pleFileBytes: 11 * GiB, ngramRowCacheBytes: 64 * MiB, minKVBytes: 4 * GiB,
            requestedWarmCacheBytes: 0, requestedSessions: 4, snapshot: m1Max64
        ))

        let m5Max128 = QWDeviceMemorySnapshot(physicalBytes: 128 * GiB, reclaimableBytes: 108 * GiB, maxWorkingSetBytes: 118 * GiB)
        XCTAssertFalse(QWResidencyAdmission.shouldAutoStreamPLE(
            weightsEstimate: 4 * GiB, packDiskBytes: 68 * GiB, baseScratchBytes: 2 * GiB,
            retainedPrefillWithPLE: 0, retainedPrefillStreaming: 2 * GiB,
            pleFileBytes: 27 * GiB, ngramRowCacheBytes: 64 * MiB, minKVBytes: 1 * GiB,
            requestedWarmCacheBytes: 8 * GiB, requestedSessions: 8, snapshot: m5Max128
        ))
    }

    func testPostWireReclaimableFloorScalesAcrossAllHostTiers() {
        XCTAssertEqual(QWResidencyAdmission.postWireReclaimableFloorBytes(physicalBytes: 0), 6 * GiB)
        XCTAssertEqual(QWResidencyAdmission.postWireReclaimableFloorBytes(physicalBytes: 8 * GiB), 1 * GiB)
        XCTAssertEqual(QWResidencyAdmission.postWireReclaimableFloorBytes(physicalBytes: 16 * GiB), 2 * GiB)
        XCTAssertEqual(QWResidencyAdmission.postWireReclaimableFloorBytes(physicalBytes: 24 * GiB), 3 * GiB)
        XCTAssertEqual(QWResidencyAdmission.postWireReclaimableFloorBytes(physicalBytes: 36 * GiB), 4 * GiB)
        XCTAssertEqual(QWResidencyAdmission.postWireReclaimableFloorBytes(physicalBytes: 48 * GiB), 4 * GiB)
        XCTAssertEqual(QWResidencyAdmission.postWireReclaimableFloorBytes(physicalBytes: 64 * GiB), 6 * GiB)
        XCTAssertEqual(QWResidencyAdmission.postWireReclaimableFloorBytes(physicalBytes: 128 * GiB), 6 * GiB)
    }

    func testClampWarmCacheSmoothRampBetween48And64GiBWired() {
        // 96 GiB host: reserve ramps smoothly between 48 GiB and 64 GiB wired instead of jumping by 6.4 GiB at 64 GiB.
        let snap96 = QWDeviceMemorySnapshot(physicalBytes: 96 * GiB, reclaimableBytes: nil)
        let at63 = QWResidencyAdmission.clampWarmCache(
            requestedWarmBytes: 32 * GiB, requestedSessions: 4,
            wiredEngineBytes: 63 * GiB, measuredAfterWire: false, snapshot: snap96
        )
        let at64 = QWResidencyAdmission.clampWarmCache(
            requestedWarmBytes: 32 * GiB, requestedSessions: 4,
            wiredEngineBytes: 64 * GiB, measuredAfterWire: false, snapshot: snap96
        )
        XCTAssertLessThan(abs(at63.admittedWarmBytes - at64.admittedWarmBytes), 2 * GiB)
    }

    func testShouldAutoStreamPLEEdgeCasesAndCrushFloor() {
        // When even streaming PLE cannot restore >= minViableWarmCacheBytes, do not auto-stream.
        let tight32 = QWDeviceMemorySnapshot(physicalBytes: 32 * GiB, reclaimableBytes: 24 * GiB)
        XCTAssertFalse(QWResidencyAdmission.shouldAutoStreamPLE(
            weightsEstimate: 20 * GiB, packDiskBytes: 21 * GiB, baseScratchBytes: 2 * GiB,
            retainedPrefillWithPLE: 0, retainedPrefillStreaming: 0,
            pleFileBytes: 11 * GiB, ngramRowCacheBytes: 64 * MiB, minKVBytes: 2 * GiB,
            requestedWarmCacheBytes: 4 * GiB, requestedSessions: 4, snapshot: tight32
        ))

        // Explicit high osReserveGiB can push resident PLE over the warm-clamp cliff while streaming fits.
        let host64 = QWDeviceMemorySnapshot(physicalBytes: 64 * GiB, reclaimableBytes: 56 * GiB)
        XCTAssertFalse(QWResidencyAdmission.shouldAutoStreamPLE(
            weightsEstimate: 20 * GiB, packDiskBytes: 21 * GiB, baseScratchBytes: 3 * GiB,
            retainedPrefillWithPLE: 2 * GiB, retainedPrefillStreaming: 2 * GiB,
            pleFileBytes: 11 * GiB, ngramRowCacheBytes: 64 * MiB, minKVBytes: 4 * GiB,
            requestedWarmCacheBytes: 6 * GiB, requestedSessions: 4, osReserveGiB: 8.0, snapshot: host64
        ))
        XCTAssertTrue(QWResidencyAdmission.shouldAutoStreamPLE(
            weightsEstimate: 20 * GiB, packDiskBytes: 21 * GiB, baseScratchBytes: 3 * GiB,
            retainedPrefillWithPLE: 2 * GiB, retainedPrefillStreaming: 2 * GiB,
            pleFileBytes: 11 * GiB, ngramRowCacheBytes: 64 * MiB, minKVBytes: 4 * GiB,
            requestedWarmCacheBytes: 6 * GiB, requestedSessions: 4, osReserveGiB: 24.0, snapshot: host64
        ))

        // Severe warm crush (256 MiB out of 6 GiB requested while streaming gives 6 GiB) triggers auto-stream.
        let crushed64 = QWDeviceMemorySnapshot(physicalBytes: 64 * GiB, reclaimableBytes: 47 * GiB + 256 * MiB)
        XCTAssertTrue(QWResidencyAdmission.shouldAutoStreamPLE(
            weightsEstimate: 20 * GiB, packDiskBytes: 21 * GiB, baseScratchBytes: 3 * GiB,
            retainedPrefillWithPLE: 2 * GiB, retainedPrefillStreaming: 2 * GiB,
            pleFileBytes: 11 * GiB, ngramRowCacheBytes: 64 * MiB, minKVBytes: 4 * GiB,
            requestedWarmCacheBytes: 6 * GiB, requestedSessions: 4, snapshot: crushed64
        ))
    }

    func testBoundedPeriodicIntervalAndSlotPinnedReconfigureMaxSlots() {
        XCTAssertEqual(QWTwoTierPrefixCache.boundedPeriodicInterval(uncachedTokens: 16_384), 4096)
        XCTAssertEqual(QWTwoTierPrefixCache.boundedPeriodicInterval(uncachedTokens: 97_511), 24_576)
        XCTAssertEqual(QWTwoTierPrefixCache.boundedPeriodicInterval(uncachedTokens: 512), 4096)

        let store = QWSlotPinnedLRUStore<String, Int>(byteLimit: 1024, entryLimit: 16, maxSlots: 8)
        XCTAssertEqual(store.maxSlots, 8)
        _ = store.store(key: "a", value: 1, charge: 100, tokenCount: 128, slot: 5, rootHash: 42)
        store.reconfigure(byteLimit: 1024, entryLimit: 16, maxSlots: 2)
        XCTAssertEqual(store.maxSlots, 2)
        XCTAssertEqual(store.state.entries, 1)

        // Pinned shared base leaving < incoming charge must NOT evict existing warm entries before failing.
        let sharedStore = QWSlotPinnedLRUStore<String, Int>(byteLimit: 1000, entryLimit: 8, maxSlots: 2)
        XCTAssertTrue(sharedStore.store(key: "base", value: 1, charge: 700, tokenCount: 512, isSharedBase: true))
        XCTAssertTrue(sharedStore.store(key: "warm1", value: 2, charge: 200, tokenCount: 600, slot: 0, rootHash: 9))
        var evictedCount = 0
        sharedStore.onEvict = { _, _ in evictedCount += 1 }
        XCTAssertFalse(sharedStore.store(key: "tooBig", value: 3, charge: 400, tokenCount: 700, slot: 1, rootHash: 11))
        XCTAssertEqual(evictedCount, 0)
        XCTAssertTrue(sharedStore.contains("warm1"))
    }
}

private struct QWSyntheticDeviceMemorySnapshot: QWDeviceMemorySnapshotSource, Equatable {
    let snapshot: QWDeviceMemorySnapshot

    init(physicalBytes: Int, reclaimableBytes: Int?, maxWorkingSetBytes: Int? = nil) {
        self.snapshot = QWDeviceMemorySnapshot(
            physicalBytes: physicalBytes,
            reclaimableBytes: reclaimableBytes,
            maxWorkingSetBytes: maxWorkingSetBytes
        )
    }

    func capture() -> QWDeviceMemorySnapshot { snapshot }
}
