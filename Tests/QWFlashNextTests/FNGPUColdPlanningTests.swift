// FNGPUColdPlanningTests.swift — Unit tests for HyperStream cold-expert sizing and staging pool budgets.
import Foundation
import XCTest
import QWCore
@testable import QWEngine

final class FNGPUColdPlanningTests: XCTestCase {
    private let perExpertBytes = 1_770_496
    private let moeLayers = 40
    private let totalExperts = 256
    private let topK = 8

    func testAutoPlanStaysAllResidentWhenModelFits() {
        let totalExpertBytes = moeLayers * totalExperts * perExpertBytes
        let totalWeights = totalExpertBytes + (2_500 << 20)
        let plan = FNGPUColdPlanning.plan(
            totalWeightsBytes: totalWeights,
            totalExpertBytes: totalExpertBytes,
            perExpertBytes: perExpertBytes,
            moeLayers: moeLayers,
            totalExperts: totalExperts,
            topK: topK,
            requestedResidentExperts: nil,
            availableBytes: 96 << 30,
            fixedOverheadBytes: 1 << 30,
            minKVBytes: 64 << 20
        )
        XCTAssertFalse(plan.isStreaming)
        XCTAssertEqual(plan.residentExperts, totalExperts)
        XCTAssertEqual(plan.stagingSlots, 0)
        XCTAssertEqual(plan.effectiveWeightsBytes, totalWeights)
    }

    func testAutoPlanStepsDownUnder16GiBBudget() {
        let totalExpertBytes = moeLayers * totalExperts * perExpertBytes
        let totalWeights = totalExpertBytes + (2_500 << 20)
        let avail = 10_800 << 20
        let fixedOverhead = 900 << 20
        let minKV = 48 << 20
        let safety = 256 << 20
        let plan = FNGPUColdPlanning.plan(
            totalWeightsBytes: totalWeights,
            totalExpertBytes: totalExpertBytes,
            perExpertBytes: perExpertBytes,
            moeLayers: moeLayers,
            totalExperts: totalExperts,
            topK: topK,
            requestedResidentExperts: nil,
            availableBytes: avail,
            fixedOverheadBytes: fixedOverhead,
            minKVBytes: minKV,
            safetyMarginBytes: safety
        )
        XCTAssertTrue(plan.isStreaming)
        XCTAssertGreaterThanOrEqual(plan.residentExperts, 80)
        XCTAssertLessThan(plan.residentExperts, totalExperts)
        XCTAssertEqual(plan.residentExperts % 4, 0)
        XCTAssertLessThanOrEqual(plan.effectiveWeightsBytes + fixedOverhead + minKV + safety, avail)
        XCTAssertGreaterThanOrEqual(plan.stagingSlots, topK)
    }

    func testExplicitResidentExpertsClampsAndComputesStaging() {
        let totalExpertBytes = moeLayers * totalExperts * perExpertBytes
        let totalWeights = totalExpertBytes + (2_500 << 20)

        let low = FNGPUColdPlanning.plan(
            totalWeightsBytes: totalWeights,
            totalExpertBytes: totalExpertBytes,
            perExpertBytes: perExpertBytes,
            moeLayers: moeLayers,
            totalExperts: totalExperts,
            topK: topK,
            requestedResidentExperts: 2,
            availableBytes: 96 << 30,
            fixedOverheadBytes: 0,
            minKVBytes: 0
        )
        XCTAssertTrue(low.isStreaming)
        XCTAssertEqual(low.residentExperts, topK)
        XCTAssertEqual(low.stagingSlots, 64)

        let high = FNGPUColdPlanning.plan(
            totalWeightsBytes: totalWeights,
            totalExpertBytes: totalExpertBytes,
            perExpertBytes: perExpertBytes,
            moeLayers: moeLayers,
            totalExperts: totalExperts,
            topK: topK,
            requestedResidentExperts: 128,
            availableBytes: 96 << 30,
            fixedOverheadBytes: 0,
            minKVBytes: 0
        )
        XCTAssertTrue(high.isStreaming)
        XCTAssertEqual(high.residentExperts, 128)
        XCTAssertEqual(high.stagingSlots, 128)

        let full = FNGPUColdPlanning.plan(
            totalWeightsBytes: totalWeights,
            totalExpertBytes: totalExpertBytes,
            perExpertBytes: perExpertBytes,
            moeLayers: moeLayers,
            totalExperts: totalExperts,
            topK: topK,
            requestedResidentExperts: 512,
            availableBytes: 96 << 30,
            fixedOverheadBytes: 0,
            minKVBytes: 0
        )
        XCTAssertFalse(full.isStreaming)
        XCTAssertEqual(full.residentExperts, totalExperts)
        XCTAssertEqual(full.stagingSlots, 0)
    }

    func testSingleSessionBatchArenaBudgetIsZero() {
        let d = QWModelDescriptor.qwen38_27b
        XCTAssertEqual(FNGPUScratch.MemoryBudget.batchArenaBytes(descriptor: d, maxSlots: 1, capacity: 4096), 0)
        XCTAssertGreaterThan(FNGPUScratch.MemoryBudget.batchArenaBytes(descriptor: d, maxSlots: 4, capacity: 4096), 0)
    }
}
