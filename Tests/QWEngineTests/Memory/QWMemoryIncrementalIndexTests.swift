// QWMemoryIncrementalIndexTests.swift — Tests for incremental SymbolGraph,
// InvertedIndex, candidate counting, and manifest discovery reuse.

import Foundation
import XCTest
@testable import QWEngine

final class QWMemoryIncrementalIndexTests: XCTestCase {
    func testIncrementalSymbolGraphMatchesFullBuildAcrossEditAddDelete() {
        let initialFiles: [(relativePath: String, content: String)] = [
            ("Sources/Alpha.swift", """
            public struct AlphaConfig {
                public let timeout: Int
            }
            """),
            ("Sources/Beta.swift", """
            public struct BetaWorker {
                public func run(cfg: AlphaConfig) -> Int { cfg.timeout }
            }
            """),
            ("Sources/Gamma.swift", """
            public struct GammaHelper {
                public func compute() -> Int { 42 }
            }
            """),
            ("README.md", "# Docs\nMentions AlphaConfig.\n"),
        ]
        let baseGraph = QWMemorySymbolGraph.build(files: initialFiles)

        // Edit Beta.swift (now also calls GammaHelper), add Delta.swift (declares DeltaRouter + GammaHelper), delete Gamma.swift?
        // First test: edit Beta + add Delta, keep Alpha unchanged.
        let editedFiles: [(relativePath: String, content: String)] = [
            initialFiles[0],
            ("Sources/Beta.swift", """
            public struct BetaWorker {
                public func run(cfg: AlphaConfig, delta: DeltaRouter) -> Int { cfg.timeout + delta.route() }
            }
            """),
            ("Sources/Delta.swift", """
            public struct DeltaRouter {
                public func route() -> Int { AlphaConfig(timeout: 1).timeout }
            }
            """),
            initialFiles[3],
        ]
        let unchanged: Set<String> = ["Sources/Alpha.swift", "README.md"]
        let incGraph = QWMemorySymbolGraph.updateIncremental(
            existing: baseGraph,
            files: editedFiles,
            unchangedPaths: unchanged
        )
        let fullGraph = QWMemorySymbolGraph.build(files: editedFiles)
        XCTAssertEqual(incGraph, fullGraph)
    }

    func testIncrementalSymbolGraphHandlesNewlySharedSelfDeclaredSymbol() {
        let initialFiles: [(relativePath: String, content: String)] = [
            ("Sources/One.swift", """
            public struct SharedMarker {
                public let value: Int
            }
            public func useMarker() -> SharedMarker { SharedMarker(value: 1) }
            """),
            ("Sources/Two.swift", "public struct TwoOnly {}\n"),
        ]
        let baseGraph = QWMemorySymbolGraph.build(files: initialFiles)

        // Two.swift now also declares SharedMarker, so One.swift now references a symbol declared in another file.
        let nextFiles: [(relativePath: String, content: String)] = [
            initialFiles[0],
            ("Sources/Two.swift", """
            public struct SharedMarker {
                public let value: Int
            }
            """),
        ]
        let incGraph = QWMemorySymbolGraph.updateIncremental(
            existing: baseGraph,
            files: nextFiles,
            unchangedPaths: ["Sources/One.swift"]
        )
        let fullGraph = QWMemorySymbolGraph.build(files: nextFiles)
        XCTAssertEqual(incGraph, fullGraph)
    }

    func testIncrementalInvertedIndexMatchesFullBuildAndRoundTripsZeroCopy() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("qwg_inc_idx_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let aText = "public struct AlphaKernelEngine {\n    public func dispatchGEMM() -> Int { 7 }\n}\n"
        let bText = "public struct BetaPlanner {\n    public func planStep() -> Int { 9 }\n}\n"
        let cText = "public struct GammaObserver {\n    public func watch() -> Int { 3 }\n}\n"
        try aText.write(to: root.appendingPathComponent("Alpha.swift"), atomically: true, encoding: .utf8)
        try bText.write(to: root.appendingPathComponent("Beta.swift"), atomically: true, encoding: .utf8)
        try cText.write(to: root.appendingPathComponent("Gamma.swift"), atomically: true, encoding: .utf8)

        let entries1 = [
            QWMemoryManifest.FileEntry(relativePath: "Alpha.swift", tier: 0, sha256: "a1", mtimeEpochSec: 1, byteCount: aText.utf8.count, tokenOffset: -1, tokenCount: 10, inCortex: false),
            QWMemoryManifest.FileEntry(relativePath: "Beta.swift", tier: 0, sha256: "b1", mtimeEpochSec: 1, byteCount: bText.utf8.count, tokenOffset: -1, tokenCount: 10, inCortex: false),
            QWMemoryManifest.FileEntry(relativePath: "Gamma.swift", tier: 0, sha256: "c1", mtimeEpochSec: 1, byteCount: cText.utf8.count, tokenOffset: -1, tokenCount: 10, inCortex: false),
        ]
        let idx1 = QWMemoryInvertedIndex.build(
            entries: entries1,
            rootURL: root,
            contentsByPath: ["Alpha.swift": aText, "Beta.swift": bText, "Gamma.swift": cText]
        )
        let idxURL = QWMemoryManifest.spanIndexURL(in: root)
        try idx1.save(to: idxURL)
        let loaded1 = try XCTUnwrap(QWMemoryInvertedIndex.load(from: idxURL))
        XCTAssertEqual(loaded1, idx1)

        // Edit Beta.swift, delete Gamma.swift, add Delta.swift, keep Alpha.swift unchanged.
        let b2Text = "public struct BetaPlanner {\n    public func planUpdatedRoute() -> Int { 11 }\n}\n"
        let dText = "public struct DeltaCache {\n    public func warmLoad() -> Int { 5 }\n}\n"
        let entries2 = [
            entries1[0],
            QWMemoryManifest.FileEntry(relativePath: "Beta.swift", tier: 0, sha256: "b2", mtimeEpochSec: 2, byteCount: b2Text.utf8.count, tokenOffset: -1, tokenCount: 10, inCortex: false),
            QWMemoryManifest.FileEntry(relativePath: "Delta.swift", tier: 0, sha256: "d1", mtimeEpochSec: 2, byteCount: dText.utf8.count, tokenOffset: -1, tokenCount: 10, inCortex: false),
        ]
        let contents2 = ["Alpha.swift": aText, "Beta.swift": b2Text, "Delta.swift": dText]
        let incIdx = QWMemoryInvertedIndex.updateIncremental(
            existing: loaded1,
            entries: entries2,
            rootURL: root,
            contentsByPath: contents2,
            unchangedPaths: ["Alpha.swift"]
        )
        let fullIdx = QWMemoryInvertedIndex.build(entries: entries2, rootURL: root, contentsByPath: contents2)
        XCTAssertEqual(incIdx.units, fullIdx.units)
        XCTAssertEqual(incIdx.avgUnitLength, fullIdx.avgUnitLength, accuracy: 1e-9)
        XCTAssertEqual(
            incIdx.searchBM25(query: "AlphaKernelEngine dispatchGEMM").map(\.unit.relativePath),
            ["Alpha.swift"]
        )
        XCTAssertEqual(
            incIdx.searchBM25(query: "planUpdatedRoute").map(\.unit.relativePath),
            ["Beta.swift"]
        )
        XCTAssertTrue(incIdx.searchBM25(query: "GammaObserver").isEmpty)
        XCTAssertEqual(
            incIdx.searchBM25(query: "DeltaCache").map(\.unit.relativePath),
            ["Delta.swift"]
        )
    }

    func testCountCandidateFilesAndDiscoverFilesPreviousManifestReuse() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("qwg_count_reuse_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: root.appendingPathComponent("Sources", isDirectory: true), withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let aURL = root.appendingPathComponent("Sources/A.swift")
        let bURL = root.appendingPathComponent("Sources/B.swift")
        try "public struct A { let x = 1 }\n".write(to: aURL, atomically: true, encoding: .utf8)
        try "public struct B { let y = 2 }\n".write(to: bURL, atomically: true, encoding: .utf8)

        let discovered = try QWMemoryPack.discoverFiles(in: root)
        XCTAssertEqual(QWMemoryPack.countCandidateFiles(in: root), discovered.count)

        let sentinelAnchor = [QWMemoryManifest.SpanAnchor(label: "reused-sentinel", startLine: 1, endLine: 1)]
        let fakePrevManifest = QWMemoryManifest(
            packName: "test",
            rootPath: root.path,
            files: discovered.map { f in
                QWMemoryManifest.FileEntry(
                    relativePath: f.relativePath,
                    tier: f.tier,
                    sha256: f.relativePath == "Sources/A.swift" ? "cached-sha-a" : f.sha256,
                    mtimeEpochSec: f.mtimeEpochSec,
                    byteCount: f.byteCount,
                    tokenOffset: 0,
                    tokenCount: 8,
                    inCortex: true,
                    symbols: ["CachedSym"],
                    sourceKind: f.sourceKind,
                    spanAnchors: f.relativePath == "Sources/A.swift" ? sentinelAnchor : f.spanAnchors
                )
            }
        )

        // Modify B.swift (different size + content), leave A.swift untouched.
        try "public struct B { let y = 200; func extra() -> Int { 3 } }\n".write(to: bURL, atomically: true, encoding: .utf8)

        let rediscovered = try QWMemoryPack.discoverFiles(in: root, previousManifest: fakePrevManifest)
        let aEntry = try XCTUnwrap(rediscovered.first { $0.relativePath == "Sources/A.swift" })
        let bEntry = try XCTUnwrap(rediscovered.first { $0.relativePath == "Sources/B.swift" })
        XCTAssertEqual(aEntry.sha256, "cached-sha-a")
        XCTAssertEqual(aEntry.spanAnchors, sentinelAnchor)
        XCTAssertNotEqual(bEntry.sha256, fakePrevManifest.files.first { $0.relativePath == "Sources/B.swift" }?.sha256)
    }

    func testDenseVectorStoreRawF16InitAndRowRangesByPath() {
        let store = QWMemoryDenseVectorStore(
            dimension: 4,
            relativePaths: ["a.swift", "b.swift", "a.swift"],
            anchors: ["top", "only", "bottom"],
            vectors: [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
            ]
        )
        let ranges = store.rowRangesByPath()
        XCTAssertEqual(ranges["a.swift"], [0, 2])
        XCTAssertEqual(ranges["b.swift"], [1])

        let copied = QWMemoryDenseVectorStore(
            dimension: 4,
            relativePaths: store.relativePaths,
            anchors: store.anchors,
            rawVectorsF16: store.vectorsF16
        )
        XCTAssertEqual(copied, store)
    }
}
