// QWDSparkColdResidencyTests.swift — Unit tests for cold-streaming residency
// and staging-cliff calibration in QWDSparkConfidenceScheduler.

import Foundation
import XCTest
@testable import QWCore

final class QWDSparkColdResidencyTests: XCTestCase {
    func testFullUMABitIdenticalToBaselineFormula() {
        let sched = QWDSparkConfidenceScheduler(maxDrafts: 7, emaAlpha: 0.25, numExperts: 512, expertsPerTok: 10)
        XCTAssertFalse(sched.isColdStreaming)
        for r in 1...8 {
            let e = 512.0, k = 10.0
            let expected = 1.0 + 0.28 * ((e * (1.0 - pow(1.0 - k / e, Double(r)))) / k - 1.0)
            let gotNil = QWDSparkConfidenceScheduler.verifyCostFactor(
                verifyRows: r, numExperts: 512, expertsPerTok: 10, residentExpertsPerLayer: nil)
            let gotFull = QWDSparkConfidenceScheduler.verifyCostFactor(
                verifyRows: r, numExperts: 512, expertsPerTok: 10, residentExpertsPerLayer: 512)
            XCTAssertEqual(gotNil, expected, accuracy: 1e-12)
            XCTAssertEqual(gotFull, expected, accuracy: 1e-12)
        }
    }

    func testColdStreamingAndStagingCliffSteerOptimalDraftBudgetDown() {
        let umaF4 = QWDSparkConfidenceScheduler.verifyCostFactor(
            verifyRows: 4, numExperts: 512, expertsPerTok: 10)
        let coldNoCliffF4 = QWDSparkConfidenceScheduler.verifyCostFactor(
            verifyRows: 4, numExperts: 512, expertsPerTok: 10,
            residentExpertsPerLayer: 64, coldStagingSlots: 64, coldMissCostMultiplier: 24.0)
        let coldCliffF4 = QWDSparkConfidenceScheduler.verifyCostFactor(
            verifyRows: 4, numExperts: 512, expertsPerTok: 10,
            residentExpertsPerLayer: 64, coldStagingSlots: 32, coldMissCostMultiplier: 24.0)
        XCTAssertGreaterThan(coldNoCliffF4, umaF4)
        XCTAssertGreaterThan(coldCliffF4, coldNoCliffF4 * 1.35)

        var umaSched = QWDSparkConfidenceScheduler(
            maxDrafts: 7, emaAlpha: 0.5, numExperts: 512, expertsPerTok: 10)
        var coldSched = QWDSparkConfidenceScheduler(
            maxDrafts: 7, emaAlpha: 0.5, numExperts: 512, expertsPerTok: 10,
            residentExpertsPerLayer: 64, coldStagingSlots: 32, coldMissCostMultiplier: 24.0)
        XCTAssertTrue(coldSched.isColdStreaming)
        umaSched.recordDraft(seconds: 0.008)
        coldSched.recordDraft(seconds: 0.008)

        let decaying: [Float] = [0.95, 0.90, 0.85, 0.78, 0.72, 0.68, 0.65]
        let umaK = umaSched.optimalDraftCount(confidences: decaying)
        let coldK = coldSched.optimalDraftCount(confidences: decaying)
        XCTAssertGreaterThanOrEqual(coldK, 1)
        XCTAssertLessThan(coldK, umaK, "Cold NVMe + staging cliff should reduce optimal DSpark verify window")
    }

    func testObservedColdMissRateEMASmoothsAndAdapts() {
        var sched = QWDSparkConfidenceScheduler(
            maxDrafts: 7, emaAlpha: 0.5, numExperts: 256, expertsPerTok: 8,
            residentExpertsPerLayer: 64, coldStagingSlots: 32, coldMissCostMultiplier: 24.0)
        XCTAssertNil(sched.emaColdMissRate)
        sched.observeColdMissRate(0.80)
        XCTAssertEqual(sched.emaColdMissRate ?? -1, 0.80, accuracy: 1e-12)
        sched.observeColdMissRate(0.20)
        XCTAssertEqual(sched.emaColdMissRate ?? -1, 0.85 * 0.80 + 0.15 * 0.20, accuracy: 1e-12)

        let zeroMissF6 = QWDSparkConfidenceScheduler.verifyCostFactor(
            verifyRows: 6, numExperts: 256, expertsPerTok: 8,
            residentExpertsPerLayer: 64, coldStagingSlots: 64, observedColdMissRate: 0.0)
        let hotF6 = QWDSparkConfidenceScheduler.verifyCostFactor(
            verifyRows: 6, numExperts: 256, expertsPerTok: 8,
            residentExpertsPerLayer: 64, coldStagingSlots: 64, observedColdMissRate: 0.05)
        let coldF6 = QWDSparkConfidenceScheduler.verifyCostFactor(
            verifyRows: 6, numExperts: 256, expertsPerTok: 8,
            residentExpertsPerLayer: 64, coldStagingSlots: 64, observedColdMissRate: 0.75)
        XCTAssertGreaterThan(hotF6, zeroMissF6 * 1.3)
        XCTAssertGreaterThan(coldF6, hotF6 * 1.4)
        XCTAssertGreaterThan(coldF6, zeroMissF6 * 2.0)
    }

    func testDefaultColdMissMultiplierMatchesNVMeToUMABandwidthRatio() {
        XCTAssertEqual(QWDSparkConfidenceScheduler.defaultColdMissCostMultiplier, 24.0, accuracy: 1e-12)
    }
}
