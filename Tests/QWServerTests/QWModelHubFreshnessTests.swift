// QWModelHubFreshnessTests.swift — Tests commit-SHA tree reuse, fallback diffs,
// 8 MiB inline LFS hashing, and Updated/Rev card rendering in models-hub.js.

import CryptoKit
import Foundation
import JavaScriptCore
import XCTest
@testable import QWCli
@testable import QWServer

final class QWModelHubFreshnessTests: XCTestCase {
    private final class CountingHubTransport: QWHubHTTPTransport, @unchecked Sendable {
        private let lock = NSLock()
        private var modelsList: [[String: Any]]
        private var trees: [String: (status: Int, entries: [[String: Any]])]
        private var treeCounts: [String: Int] = [:]

        init(
            modelsList: [[String: Any]],
            trees: [String: (status: Int, entries: [[String: Any]])]
        ) {
            self.modelsList = modelsList
            self.trees = trees
        }

        func update(
            modelsList: [[String: Any]],
            trees: [String: (status: Int, entries: [[String: Any]])]
        ) {
            lock.withLock {
                self.modelsList = modelsList
                self.trees = trees
            }
        }

        func treeFetchCount(for repo: String) -> Int {
            lock.withLock { treeCounts[repo] ?? 0 }
        }

        func data(for request: URLRequest) async throws -> (Data, HTTPURLResponse) {
            let url = try XCTUnwrap(request.url)
            let path = url.path
            if path == "/api/models" {
                let list = lock.withLock { modelsList }
                let data = try JSONSerialization.data(withJSONObject: list)
                return (data, HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil)!)
            }
            if path.hasPrefix("/api/models/"), path.hasSuffix("/tree/main") {
                let trimmed = String(path.dropFirst("/api/models/".count).dropLast("/tree/main".count))
                let entry = lock.withLock { () -> (status: Int, entries: [[String: Any]]) in
                    treeCounts[trimmed, default: 0] += 1
                    return trees[trimmed] ?? (404, [])
                }
                let data = try JSONSerialization.data(withJSONObject: entry.entries)
                return (data, HTTPURLResponse(url: url, statusCode: entry.status, httpVersion: nil, headerFields: nil)!)
            }
            return (Data(), HTTPURLResponse(url: url, statusCode: 404, httpVersion: nil, headerFields: nil)!)
        }
    }

    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwg-hub-fresh-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    func testCatalogReusesCachedTreeOnMatchingCommitShaAndRefetchesOnChange() async throws {
        let tmp = try makeTempDir()
        let cacheURL = tmp.appendingPathComponent("hub-cache.json")
        let repoA = "qwegnai/Alpha-QWP_4"
        let sha1 = String(repeating: "a", count: 40)
        let sha2 = String(repeating: "b", count: 40)
        let fileV1: [[String: Any]] = [["type": "file", "path": "model.qwp", "lfs": ["size": 2048, "oid": String(repeating: "1", count: 64)]]]
        let fileV2: [[String: Any]] = [["type": "file", "path": "model.qwp", "lfs": ["size": 4096, "oid": String(repeating: "2", count: 64)]]]

        let transport = CountingHubTransport(
            modelsList: [["id": repoA, "sha": sha1, "tags": ["qwegn"], "private": false, "gated": false]],
            trees: [repoA: (200, fileV1)]
        )
        let service = QWModelPullService(transport: transport, cacheFileURL: cacheURL)
        let first = await service.catalog(forceRefresh: true)
        XCTAssertEqual(transport.treeFetchCount(for: repoA), 1)
        XCTAssertEqual(first.entries.first?.sizeBytes, 2048)

        // Matching commitSha reuses cached tree without hitting /tree/main.
        let second = await service.catalog(forceRefresh: true)
        XCTAssertEqual(transport.treeFetchCount(for: repoA), 1)
        XCTAssertEqual(second.entries.first?.sizeBytes, 2048)

        // Changed commitSha refetches /tree/main and updates cached files.
        transport.update(
            modelsList: [["id": repoA, "sha": sha2, "tags": ["qwegn"], "private": false, "gated": false]],
            trees: [repoA: (200, fileV2)]
        )
        let third = await service.catalog(forceRefresh: true)
        XCTAssertEqual(transport.treeFetchCount(for: repoA), 2)
        XCTAssertEqual(third.entries.first?.sizeBytes, 4096)

        // Unchanged commitSha skips /tree/main even if remote tree would 404.
        transport.update(
            modelsList: [["id": repoA, "sha": sha2, "tags": ["qwegn"], "private": false, "gated": false]],
            trees: [repoA: (404, [])]
        )
        let fourth = await service.catalog(forceRefresh: true)
        XCTAssertEqual(transport.treeFetchCount(for: repoA), 2)
        XCTAssertEqual(fourth.entries.first?.sizeBytes, 4096)
        XCTAssertEqual(fourth.entries.first?.files?.count, 1)

        // Changed commitSha with failed tree fetch must refetch and must NOT reuse stale files.
        let sha3 = String(repeating: "c", count: 40)
        transport.update(
            modelsList: [["id": repoA, "sha": sha3, "tags": ["qwegn"], "private": false, "gated": false]],
            trees: [repoA: (404, [])]
        )
        let fifth = await service.catalog(forceRefresh: true)
        XCTAssertEqual(transport.treeFetchCount(for: repoA), 3)
        XCTAssertNil(fifth.entries.first?.files)
    }

    func testCommitShaFallbackFlagsUpdateWhenTreeUnavailableWithReceipt() throws {
        let tmp = try makeTempDir()
        let packDir = tmp.appendingPathComponent("Alpha-QWP_4", isDirectory: true)
        try FileManager.default.createDirectory(at: packDir, withIntermediateDirectories: true)
        QWPullReceipt.save(
            QWPullReceipt(repoId: "qwegnai/Alpha-QWP_4", commitSha: "oldsha1234", pulledAt: "2026-12-01T00:00:00Z", files: [:]),
            to: packDir
        )
        let remoteDiff = QWHubRepoEntry(
            repoId: "qwegnai/Alpha-QWP_4", name: "Alpha-QWP_4", role: "primary",
            sizeBytes: nil, cardURL: "https://huggingface.co/qwegnai/Alpha-QWP_4",
            commitSha: "newsha5678", files: nil
        )
        let freshness = QWModelHubDiff.evaluate(installed: true, packPath: packDir.path, remote: remoteDiff)
        XCTAssertTrue(freshness.updateAvailable)
        XCTAssertNil(freshness.updateBytes)
        XCTAssertEqual(freshness.updateFileCount, 0)

        let remoteSame = QWHubRepoEntry(
            repoId: "qwegnai/Alpha-QWP_4", name: "Alpha-QWP_4", role: "primary",
            sizeBytes: nil, cardURL: "https://huggingface.co/qwegnai/Alpha-QWP_4",
            commitSha: "oldsha1234", files: nil
        )
        XCTAssertFalse(QWModelHubDiff.evaluate(installed: true, packPath: packDir.path, remote: remoteSame).updateAvailable)
    }

    func testInlineHashDetectsSameSizeModelQLSAUpdateUpTo8MiB() throws {
        let tmp = try makeTempDir()
        let packDir = tmp.appendingPathComponent("LSA-Pack-QWP_4", isDirectory: true)
        try FileManager.default.createDirectory(at: packDir, withIntermediateDirectories: true)
        let size = 1024 * 1024
        let localData = Data(repeating: 0x11, count: size)
        let remoteData = Data(repeating: 0x22, count: size)
        let remoteSha = SHA256.hash(data: remoteData).map { String(format: "%02x", $0) }.joined()
        try localData.write(to: packDir.appendingPathComponent("model.qlsa"))

        let summary = QWPullDiff.diff(
            remoteFiles: [QWPullFileFingerprint(path: "model.qlsa", size: Int64(size), gitOid: nil, lfsOid: remoteSha)],
            localPackPath: packDir.path
        )
        XCTAssertTrue(summary.updateAvailable)
        XCTAssertEqual(summary.updateFileCount, 1)
        XCTAssertEqual(summary.updateBytes, Int64(size))
    }

    func testModelsHubJSRendersUpdatedStickerAndRevisionDatePill() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let hubJS = try String(
            contentsOf: root.appendingPathComponent("Sources/Apps/QWServer/Resources/js/models-hub.js"),
            encoding: .utf8
        )
        let ctx = try XCTUnwrap(JSContext())
        var jsError: String?
        ctx.exceptionHandler = { _, exc in jsError = exc?.toString() }
        ctx.evaluateScript("""
        var API_BASE = "http://127.0.0.1:8080";
        var publishedModel = null;
        var elements = {
          "models-cards-grid": { innerHTML: "" },
          "models-search": { value: "" },
          "models-dest-path": { textContent: "", title: "" },
          "models-free-disk": { textContent: "" },
          "models-hub-banner": { textContent: "", hidden: true }
        };
        function escapeHtml(s) {
          return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
        }
        function middleTruncate(s, n) { return String(s); }
        function setInterval() { return 1; }
        function clearInterval() {}
        var document = {
          getElementById: function(id) { return elements[id] || null; },
          querySelector: function() { return null; },
          querySelectorAll: function() { return []; },
          addEventListener: function() {}
        };
        """)
        ctx.evaluateScript(hubJS)
        XCTAssertNil(jsError, "models-hub.js failed: \(jsError ?? "")")
        let res = ctx.evaluateScript("""
        (function() {
          modelsHubPayload = {
            modelsDir: "/tmp/models", resolvedModelsDir: "/tmp/models",
            freeDiskBytes: 214748364800, physicalMemoryBytes: 137438953472,
            loopbackActionsAllowed: true, hubSyncState: "live",
            items: [
              {
                id: "qwegnai/Older-Avail", name: "Older-Avail", repoId: "qwegnai/Older-Avail",
                role: "primary", installed: false, supported: true, active: false,
                sizeBytes: 4000000000, isNew: false, isRecentlyUpdated: false,
                updateAvailable: false, updateFileCount: 0, lastModified: "2026-11-01T00:00:00.000Z", capabilities: ["QWP_4"]
              },
              {
                id: "qwegnai/Refreshed-Avail", name: "Refreshed-Avail", repoId: "qwegnai/Refreshed-Avail",
                role: "primary", installed: false, supported: true, active: false,
                sizeBytes: 4000000000, isNew: false, isRecentlyUpdated: true,
                updateAvailable: false, updateFileCount: 0, lastModified: "2026-12-20T16:05:29.000Z", capabilities: ["QWP_4"]
              }
            ]
          };
          renderModelsHubView();
          var allHtml = elements["models-cards-grid"].innerHTML;
          var orderedNames = filteredModelsHubItems(modelsHubPayload.items).map(function(i) { return i.name; });
          elements["models-search"].value = "updated";
          var searchNames = filteredModelsHubItems(modelsHubPayload.items).map(function(i) { return i.name; });
          return { allHtml: allHtml, orderedNames: orderedNames, searchNames: searchNames };
        })();
        """)?.toDictionary()
        XCTAssertNil(jsError)
        let html = try XCTUnwrap(res?["allHtml"] as? String)
        XCTAssertTrue(html.contains("model-sticker is-updated"))
        XCTAssertTrue(html.contains("Rev 2026-12-20"))
        XCTAssertTrue(html.contains("Rev 2026-11-01"))
        XCTAssertEqual(res?["orderedNames"] as? [String], ["Refreshed-Avail", "Older-Avail"])
        XCTAssertEqual(res?["searchNames"] as? [String], ["Refreshed-Avail"])
    }
}
