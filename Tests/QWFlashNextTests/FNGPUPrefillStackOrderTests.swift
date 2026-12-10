import Foundation
import XCTest
import QWAlloc
import QWCore
@testable import QWEngine
import QWHAL

final class FNGPUPrefillStackOrderTests: XCTestCase {
    private static func readSource(_ relativePath: String) throws -> String {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        return try String(contentsOf: root.appendingPathComponent(relativePath), encoding: .utf8)
    }

    func testSplitOccursOnlyBeforeTheFirstConsumer() {
        XCTAssertEqual(FNGPUPrefillStack.chunkEnd(start: 0, count: 48, layersPerCB: 12, firstPLE: 1), 1)
        XCTAssertEqual(FNGPUPrefillStack.chunkEnd(start: 1, count: 48, layersPerCB: 12, firstPLE: nil), 2)
        XCTAssertEqual(FNGPUPrefillStack.chunkEnd(start: 0, count: 48, layersPerCB: 12, firstPLE: 12), 1)
        XCTAssertEqual(FNGPUPrefillStack.chunkEnd(start: 0, count: 48, layersPerCB: 12, firstPLE: 0), 1)
        XCTAssertEqual(FNGPUPrefillStack.chunkEnd(start: 12, count: 48, layersPerCB: 12, firstPLE: 17), 17)
        XCTAssertEqual(FNGPUPrefillStack.chunkEnd(start: 40, count: 48, layersPerCB: 12, firstPLE: nil), 48)
    }

    func testCommandBufferSizesRampUpToLayersPerCB() {
        var start = 0
        var spans: [Int] = []
        while start < 48 {
            let end = FNGPUPrefillStack.chunkEnd(start: start, count: 48, layersPerCB: 12, firstPLE: nil)
            spans.append(end - start)
            start = end
        }
        XCTAssertEqual(spans, [1, 1, 2, 4, 8, 12, 12, 8])
    }

    func testEveryLayerIsCoveredAndFirstConsumerStartsAChunk() {
        for count in 1...48 {
            for consumer in 0..<count {
                var start = 0
                var covered: [Int] = []
                while start < count {
                    let end = FNGPUPrefillStack.chunkEnd(start: start, count: count,
                                                          layersPerCB: 12, firstPLE: consumer)
                    XCTAssertGreaterThan(end, start)
                    XCTAssertLessThanOrEqual(end, count)
                    if start < consumer { XCTAssertLessThanOrEqual(end, consumer) }
                    covered.append(contentsOf: start..<end)
                    start = end
                }
                XCTAssertEqual(covered, Array(0..<count))
            }
        }
    }

    func testResolvePLEBufferFallsBackWhenAltIsNil() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.supportsSimdgroupMMA == true,
            "Tensor buffer check requires bare-metal Apple Silicon GPU"
        )
        let hal = try QWHal(geometry: .qwen38_27b)
        let arena = try QWArena(hal: hal, weights: 4 << 10, activations: 16 << 10, kv: 0, gdnStates: 0)
        let act = arena.activationsRegion()
        let primary = try act.allocate(QWTensorShape([8], .f32))
        let alt = try act.allocate(QWTensorShape([8], .f32))

        XCTAssertEqual(
            FNGPUPrefillStack.resolvePLEBuffer(pleEmbed: primary, pleEmbedAlt: nil, parity: 0)?.offset,
            primary.offset
        )
        XCTAssertEqual(
            FNGPUPrefillStack.resolvePLEBuffer(pleEmbed: primary, pleEmbedAlt: nil, parity: 1)?.offset,
            primary.offset
        )
        XCTAssertEqual(
            FNGPUPrefillStack.resolvePLEBuffer(pleEmbed: primary, pleEmbedAlt: alt, parity: 0)?.offset,
            primary.offset
        )
        XCTAssertEqual(
            FNGPUPrefillStack.resolvePLEBuffer(pleEmbed: primary, pleEmbedAlt: alt, parity: 1)?.offset,
            alt.offset
        )
        XCTAssertNil(FNGPUPrefillStack.resolvePLEBuffer(pleEmbed: nil, pleEmbedAlt: nil, parity: 1))
    }

    func testGPUResidentPLEDisablesMultiChunkParityFlip() throws {
        let seam = try Self.readSource(
            "Sources/Runtime/QWEngine/Driver/HyperStream/QWHyperStreamRuntime+Seam.swift"
        )
        XCTAssertTrue(seam.contains("if nextChunkPos != nil && gpuPLETable == nil"))
        XCTAssertTrue(seam.contains("session.pleParity = 0"))
        let stack = try Self.readSource(
            "Sources/Runtime/QWEngine/Driver/HyperStream/FNGPUPrefillStack.swift"
        )
        XCTAssertTrue(stack.contains("Self.resolvePLEBuffer("))
    }

    func testShouldSkipGreedyLogitsRequiresNoConstraint() {
        XCTAssertTrue(
            QWHyperStreamRuntime.shouldSkipGreedyLogits(
                isGreedy: true, hasConstraint: false, trackRepetition: false,
                collectLogprobs: false, relaxedMargin: 0, debugTopK: false, traceActivations: false
            )
        )
        XCTAssertFalse(
            QWHyperStreamRuntime.shouldSkipGreedyLogits(
                isGreedy: true, hasConstraint: true, trackRepetition: false,
                collectLogprobs: false, relaxedMargin: 0, debugTopK: false, traceActivations: false
            )
        )
        XCTAssertFalse(
            QWHyperStreamRuntime.shouldSkipGreedyLogits(
                isGreedy: false, hasConstraint: false, trackRepetition: false,
                collectLogprobs: false, relaxedMargin: 0, debugTopK: false, traceActivations: false
            )
        )
    }
}
