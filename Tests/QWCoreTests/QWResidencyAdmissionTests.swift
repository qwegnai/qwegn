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
