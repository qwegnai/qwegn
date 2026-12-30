// QWModelRootIncompletePackTests.swift — Tests for Law-26-safe incomplete .part pack
// detection, catalog classification, and companion drafter repo candidate derivation.

import Foundation
import QWCore
import XCTest

final class QWModelRootIncompletePackTests: XCTestCase {
    func testFirstIncompletePartFileDetectsVisibleAndHiddenPartFilesWithoutParentCrawl() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("part-detect-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        // Put a stray .part in parent directory; missing child path must NOT crawl parent (Law 26).
        try Data("stray".utf8).write(to: root.appendingPathComponent("parent.qwp.part"))
        let missingChild = root.appendingPathComponent("NonExistent-Model", isDirectory: true)
        XCTAssertNil(QWModelRoot(url: missingChild).firstIncompletePartFile(fileManager: fm))

        // Visible model.qwp.part inside incomplete directory is detected.
        let visDir = root.appendingPathComponent("Qwen3.8-27B-QWP_4", isDirectory: true)
        try fm.createDirectory(at: visDir, withIntermediateDirectories: true)
        let visPart = visDir.appendingPathComponent("model.qwp.part")
        try Data("partial".utf8).write(to: visPart)
        XCTAssertEqual(QWModelRoot(url: visDir).firstIncompletePartFile(fileManager: fm)?.lastPathComponent, "model.qwp.part")

        let catalogEntry = QWModelCatalog.classify(name: "Qwen3.8-27B-QWP_4", path: visDir.path)
        XCTAssertFalse(catalogEntry.supported)
        XCTAssertTrue(catalogEntry.reason?.contains("Incomplete weight download") == true)

        // Hidden dotfile staging .model.qwp.<pid>.<tok>.part is also detected.
        let hidDir = root.appendingPathComponent("Muse-Glimmer-QWP_4", isDirectory: true)
        try fm.createDirectory(at: hidDir, withIntermediateDirectories: true)
        let hidPart = hidDir.appendingPathComponent(".model.qwp.1234.abcd.part")
        try Data("partial".utf8).write(to: hidPart)
        XCTAssertEqual(QWModelRoot(url: hidDir).firstIncompletePartFile(fileManager: fm)?.lastPathComponent, ".model.qwp.1234.abcd.part")

        // Complete pack with model.qwp returns nil even if a stray .part lingers.
        try Data("complete".utf8).write(to: hidDir.appendingPathComponent("model.qwp"))
        XCTAssertNil(QWModelRoot(url: hidDir).firstIncompletePartFile(fileManager: fm))
    }

    func testCompanionDrafterRepoCandidatesPrefersConfigAndStripsRevisionAndQuantSuffixes() {
        let withCfg = QWModelRoot.companionDrafterRepoCandidates(
            primaryRepo: "qwegnai/Qwen4-35B-A3B-QAT-v2-QWP_4",
            configuredCompanion: "qwegnai/Custom-Companion-DFlash2-QWP_4"
        )
        XCTAssertEqual(withCfg.first, "qwegnai/Custom-Companion-DFlash2-QWP_4")
        XCTAssertTrue(withCfg.contains("qwegnai/Qwen4-35B-A3B-QAT-v2-DFlash2-QWP_4"))
        XCTAssertTrue(withCfg.contains("qwegnai/Qwen4-35B-A3B-QAT-DFlash2-QWP_4"))
        XCTAssertTrue(withCfg.contains("qwegnai/Qwen4-35B-A3B-QAT-DSpine-QWP_4"))
        XCTAssertTrue(QWModelRoot.companionDrafterRepoCandidates(primaryRepo: "qwegnai/Demo-DFlash2-QWP_4").isEmpty)
        XCTAssertTrue(QWModelRoot.companionDrafterRepoCandidates(primaryRepo: "/local/path/model").isEmpty)
    }
}
