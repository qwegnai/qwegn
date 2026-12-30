// QWModelLocationIncompleteTests.swift — Tests QWModelLocation incomplete .part resume diagnostics.

import Foundation
import QWQuant
import XCTest

final class QWModelLocationIncompleteTests: XCTestCase {
    func testModelLocationThrowsIncompleteDownloadWithReceiptResumeHint() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("loc-part-\(UUID().uuidString)", isDirectory: true)
        let packDir = root.appendingPathComponent("Qwen3.8-27B-QWP_4", isDirectory: true)
        try fm.createDirectory(at: packDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let partURL = packDir.appendingPathComponent("model.qwp.part")
        try Data("partial".utf8).write(to: partURL)
        try Data("{\"repoId\":\"customorg/Qwen3.8-27B-QWP_4\"}".utf8)
            .write(to: packDir.appendingPathComponent(".qwg-pull-receipt.json"))

        do {
            _ = try QWModelLocation(url: packDir)
            XCTFail("Expected incompleteDownload error")
        } catch QWQuantError.incompleteDownload(let path, let hint) {
            XCTAssertTrue(path.hasSuffix("model.qwp.part"))
            XCTAssertEqual(hint, "qwg pull customorg/Qwen3.8-27B-QWP_4")
        }
    }
}
