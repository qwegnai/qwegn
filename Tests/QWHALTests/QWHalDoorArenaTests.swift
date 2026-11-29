import XCTest
import Metal
@testable import QWHAL

/// Post-freeze pipeline cache hits must short-circuit without taking the lock.
final class QWHalDoorArenaTests: XCTestCase {
    private func makeHAL() throws -> QWHal {
        try QWHal(metallibPath: QWHALTests.anyMetallib(), geometry: .qwen38_27b)
    }

    func testFrozenPipelineHitsTakeNoLock() throws {
        let hal = try makeHAL()
        _ = try hal.pipeline("qw_probe")
        hal.freezePipelines()
        let before = hal.psoState.withLock { $0.lockCount }
        for _ in 0..<100 { _ = try hal.pipeline("qw_probe") }
        let after = hal.psoState.withLock { $0.lockCount }
        XCTAssertEqual(after, before,
                       "post-freeze hits must short-circuit before the lock")
    }

    func testParallelPrewarmUpdatesMetricsAndAvoidsPostFreezeMisses() throws {
        let hal = try QWHal(geometry: .qwen38_27b)
        let specs = [
            QWHalPipelineSpec(name: "qwg_rmsnorm"),
            QWHalPipelineSpec(name: "qwg_rmsnorm"),
            QWHalPipelineSpec(name: "qwg_bf16_to_f16"),
            QWHalPipelineSpec(name: "qwg_cast_f16_to_f32"),
            QWHalPipelineSpec(name: "qwg_cast_f32_to_f16"),
        ]
        let first = try hal.prewarm(specs: specs)
        XCTAssertEqual(first.compiledCount, 4)
        XCTAssertEqual(first.cachedCount, 0)
        let metricsAfterPrewarm = hal.psoMetrics
        XCTAssertEqual(metricsAfterPrewarm.compiled, 4)
        XCTAssertGreaterThanOrEqual(first.wallSeconds, 0)

        let second = try hal.prewarm(specs: specs)
        XCTAssertEqual(second.compiledCount, 0)
        XCTAssertEqual(second.cachedCount, 4)

        hal.freezePipelines()
        _ = try hal.pipeline("qwg_rmsnorm")
        _ = try hal.pipeline("qwg_bf16_to_f16")
        XCTAssertEqual(hal.postFreezeMissCount, 0)

        _ = try hal.pipeline("qwg_fwht32_f16")
        XCTAssertEqual(hal.postFreezeMissCount, 1)
    }

    func testMetallibContainsPrecompiledKeepaliveNop() throws {
        let hal = try QWHal(geometry: .qwen38_27b)
        XCTAssertNotNil(hal.metallib.makeFunction(name: "qw_keepalive_nop"))
    }

    func testPrewarmAfterFreezeRecordsPostFreezeMissesOnce() throws {
        let hal = try QWHal(geometry: .qwen38_27b)
        _ = try hal.prewarm(specs: [QWHalPipelineSpec(name: "qwg_rmsnorm_f16")])
        hal.freezePipelines()
        XCTAssertEqual(hal.postFreezeMissCount, 0)

        let late = try hal.prewarm(specs: [QWHalPipelineSpec(name: "qwg_fwht32_f16")])
        XCTAssertEqual(late.compiledCount, 1)
        XCTAssertEqual(hal.postFreezeMissCount, 1)
        XCTAssertTrue(hal.postFreezeMissedKeys.contains("qwg_fwht32_f16"))

        let repeatCall = try hal.prewarm(specs: [QWHalPipelineSpec(name: "qwg_fwht32_f16")])
        XCTAssertEqual(repeatCall.compiledCount, 0)
        XCTAssertEqual(repeatCall.cachedCount, 1)
        XCTAssertEqual(hal.postFreezeMissCount, 1)
    }

    func testParallelPrewarmHandlesDuplicateSpecsCleanly() throws {
        let hal = try QWHal(geometry: .qwen38_27b)
        let res = try hal.prewarm(specs: [
            QWHalPipelineSpec(name: "qwg_rmsnorm_f16"),
            QWHalPipelineSpec(name: "qwg_rmsnorm_f16"),
            QWHalPipelineSpec(name: "qwg_fwht32_f16"),
        ])
        hal.freezePipelines()
        XCTAssertEqual(res.compiledCount, 2)
        XCTAssertEqual(res.cachedCount, 0)
        _ = try hal.pipeline("qwg_rmsnorm_f16")
        _ = try hal.pipeline("qwg_fwht32_f16")
        XCTAssertEqual(hal.postFreezeMissCount, 0)
    }
}
