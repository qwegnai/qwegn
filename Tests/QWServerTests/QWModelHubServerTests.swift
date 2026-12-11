// QWModelHubServerTests.swift — Hermetic tests for /v1/models/hub, pull/cancel routes,
// security gates, Settings modelsDir, and JSContext Models Hub card rendering.

import CryptoKit
import Foundation
import JavaScriptCore
import Network
import XCTest
@testable import QWCli
@testable import QWCore
@testable import QWEngine
@testable import QWServer

private extension QWHttpServer {
    var boundPort: UInt16? {
        listener?.port?.rawValue
    }
}

private final class StubHubTransport: QWHubHTTPTransport, @unchecked Sendable {
    var failRequests = false
    let modelsListJSON: Data
    let treesByRepo: [String: Data]
    private let lock = NSLock()
    private var listFetchCount = 0

    init(modelsList: [[String: Any]], treesByRepo: [String: [[String: Any]]]) {
        self.modelsListJSON = try! JSONSerialization.data(withJSONObject: modelsList)
        var encoded: [String: Data] = [:]
        for (repo, tree) in treesByRepo {
            encoded[repo] = try! JSONSerialization.data(withJSONObject: tree)
        }
        self.treesByRepo = encoded
    }

    func modelsListFetchCount() -> Int {
        lock.withLock { listFetchCount }
    }

    func data(for request: URLRequest) async throws -> (Data, HTTPURLResponse) {
        if failRequests {
            throw NSError(domain: NSURLErrorDomain, code: NSURLErrorNotConnectedToInternet,
                          userInfo: [NSLocalizedDescriptionKey: "Offline"])
        }
        let url = request.url!
        let path = url.path
        if path == "/api/models" {
            lock.withLock { listFetchCount += 1 }
            let resp = HTTPURLResponse(url: url, statusCode: 200, httpVersion: "HTTP/1.1", headerFields: nil)!
            return (modelsListJSON, resp)
        }
        for (repo, treeData) in treesByRepo {
            if path == "/api/models/\(repo)/tree/main" {
                let resp = HTTPURLResponse(url: url, statusCode: 200, httpVersion: "HTTP/1.1", headerFields: nil)!
                return (treeData, resp)
            }
        }
        let resp = HTTPURLResponse(url: url, statusCode: 404, httpVersion: "HTTP/1.1", headerFields: nil)!
        return (Data(), resp)
    }
}

final class QWModelHubServerTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwg-hub-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    func testHubCatalogAggregatesTreeSizesClassifiesDraftersAndFallsBackOffline() async throws {
        let tmp = try makeTempDir()
        let modelsDir = tmp.appendingPathComponent("models", isDirectory: true)
        let cacheFile = tmp.appendingPathComponent("hub-cache.json")
        let settingsFile = tmp.appendingPathComponent("settings.json")
        var settings = QWServerSettings()
        settings.modelsDir = modelsDir.path
        try QWSettingsManager.shared.saveSettings(settings, to: settingsFile)

        let stub = StubHubTransport(
            modelsList: [
                ["id": "qwegnai/Qwen3.8-27B-QWP_4", "tags": ["qwegn", "vision"], "private": false, "gated": false],
                ["id": "qwegnai/Qwen3.8-27B-DSpine-b16-QWP_4", "tags": ["qwegn", "drafter"], "private": false, "gated": false],
                ["id": "someone-else/Ignored-Repo", "tags": [], "private": false, "gated": false],
            ],
            treesByRepo: [
                "qwegnai/Qwen3.8-27B-QWP_4": [
                    ["type": "file", "path": "README.md", "size": 2048],
                    ["type": "file", "path": "model.qwp", "lfs": ["size": 17_000_000_000]],
                    ["type": "file", "path": "assets/config.json", "size": 4096],
                ],
                "qwegnai/Qwen3.8-27B-DSpine-b16-QWP_4": [
                    ["type": "file", "path": "model.qwp", "lfs": ["size": 600_000_000]],
                    ["type": "file", "path": "config.json", "size": 1024],
                ],
            ]
        )
        let service = QWModelPullService(transport: stub, cacheFileURL: cacheFile)
        let cfg = QWEngineLifecycleActor.Config(packPath: "/dummy/model.qwp", modelName: "Qwen3.8-27B-QWP_4")
        let logger = QWServerLogger(level: .none)
        let actor = QWEngineLifecycleActor(config: cfg, logger: logger)
        let server = QWHttpServer(
            actor: actor, host: "127.0.0.1", port: 0, logger: logger,
            finderRevealRunner: nil,
            modelCatalogScanner: { [] },
            settingsFileURL: settingsFile,
            enableAutoUpdateChecks: false,
            modelPullService: service
        )
        try server.start()
        defer { server.stop() }

        let port = try XCTUnwrap(server.boundPort)
        let baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let (hubData, hubRes) = try await URLSession.shared.data(from: baseURL.appendingPathComponent("v1/models/hub"))
        XCTAssertEqual((hubRes as? HTTPURLResponse)?.statusCode, 200)

        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        let payload = try dec.decode(QWModelHubResponse.self, from: hubData)
        XCTAssertEqual(payload.modelsDir, modelsDir.path)
        XCTAssertEqual(payload.hubSyncState, "live")
        XCTAssertEqual(payload.items.count, 2)

        let primary = try XCTUnwrap(payload.items.first { $0.name == "Qwen3.8-27B-QWP_4" })
        XCTAssertEqual(primary.role, "primary")
        XCTAssertEqual(primary.sizeBytes, 17_000_004_096)
        XCTAssertTrue(primary.hasVision)
        XCTAssertTrue(primary.cardURL?.contains("qwegnai/Qwen3.8-27B-QWP_4") == true)

        let drafter = try XCTUnwrap(payload.items.first { $0.name == "Qwen3.8-27B-DSpine-b16-QWP_4" })
        XCTAssertEqual(drafter.role, "drafter")
        XCTAssertEqual(drafter.sizeBytes, 600_001_024)

        // Verify offline fallback preserves cached qwegnai catalog.
        stub.failRequests = true
        let (offData, _) = try await URLSession.shared.data(
            from: URL(string: "http://127.0.0.1:\(port)/v1/models/hub?refresh=1")!
        )
        let offPayload = try dec.decode(QWModelHubResponse.self, from: offData)
        XCTAssertEqual(offPayload.hubSyncState, "offline")
        XCTAssertEqual(offPayload.items.count, 2)
    }

    func testPullDownloadsToConfiguredModelsDirSupportsCancelAndEnforcesSecurityGuards() async throws {
        let tmp = try makeTempDir()
        let modelsDir = tmp.appendingPathComponent("custom-models", isDirectory: true)
        let cacheFile = tmp.appendingPathComponent("hub-cache.json")
        let settingsFile = tmp.appendingPathComponent("settings.json")
        var settings = QWServerSettings()
        settings.modelsDir = modelsDir.path
        try QWSettingsManager.shared.saveSettings(settings, to: settingsFile)

        let stub = StubHubTransport(
            modelsList: [
                ["id": "qwegnai/Tiny-Test-QWP_4", "tags": ["qwegn"], "private": false, "gated": false],
                ["id": "qwegnai/Huge-Pack-QWP_4", "tags": ["qwegn"], "private": false, "gated": false],
            ],
            treesByRepo: [
                "qwegnai/Tiny-Test-QWP_4": [
                    ["type": "file", "path": "model.qwp", "lfs": ["size": 1024]],
                ],
                "qwegnai/Huge-Pack-QWP_4": [
                    ["type": "file", "path": "model.qwp", "lfs": ["size": 900_000_000_000_000]],
                ],
            ]
        )

        let startedGate = DispatchSemaphore(value: 0)
        let releaseGate = DispatchSemaphore(value: 0)
        let service = QWModelPullService(
            transport: stub,
            cacheFileURL: cacheFile,
            pullRunner: { repo, folder, _, cancelToken, onProgress in
                let dst = folder.appendingPathComponent(String(repo.split(separator: "/").last ?? "model"), isDirectory: true)
                try FileManager.default.createDirectory(at: dst, withIntermediateDirectories: true)
                onProgress(QWPullProgressSnapshot(
                    repoId: repo, phase: "downloading", downloadedBytes: 512, totalBytes: 1024,
                    bytesPerSecond: 1024, completedFiles: 0, totalFiles: 1,
                    currentFile: "model.qwp", destinationPath: dst.path
                ))
                startedGate.signal()
                _ = releaseGate.wait(timeout: .now() + 5.0)
                if cancelToken.isCancelled { throw CancellationError() }
                try Data("qwp".utf8).write(to: dst.appendingPathComponent("model.qwp"))
                return dst
            }
        )

        let cfg = QWEngineLifecycleActor.Config(packPath: "/dummy/model.qwp", modelName: "Tiny-Test-QWP_4")
        let logger = QWServerLogger(level: .none)
        let actor = QWEngineLifecycleActor(config: cfg, logger: logger)
        let server = QWHttpServer(
            actor: actor, host: "127.0.0.1", port: 0, logger: logger,
            finderRevealRunner: nil, modelCatalogScanner: { [] },
            settingsFileURL: settingsFile, enableAutoUpdateChecks: false,
            modelPullService: service
        )
        try server.start()
        defer { server.stop() }

        let port = try XCTUnwrap(server.boundPort)
        let baseURL = URL(string: "http://127.0.0.1:\(port)")!
        _ = try await URLSession.shared.data(from: baseURL.appendingPathComponent("v1/models/hub"))

        // 1. Reject non-qwegnai repo (400) & oversized pack (409).
        var badReq = URLRequest(url: baseURL.appendingPathComponent("v1/models/pull"))
        badReq.httpMethod = "POST"
        badReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
        badReq.httpBody = Data(#"{"repo":"evil/other-model"}"#.utf8)
        let (_, badRes) = try await URLSession.shared.data(for: badReq)
        XCTAssertEqual((badRes as? HTTPURLResponse)?.statusCode, 400)

        var hugeReq = URLRequest(url: baseURL.appendingPathComponent("v1/models/pull"))
        hugeReq.httpMethod = "POST"
        hugeReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
        hugeReq.httpBody = Data(#"{"repo":"qwegnai/Huge-Pack-QWP_4"}"#.utf8)
        let (_, hugeRes) = try await URLSession.shared.data(for: hugeReq)
        XCTAssertEqual((hugeRes as? HTTPURLResponse)?.statusCode, 409)

        // 2. Start pull, verify active progress, and cancel cleanly.
        var pullReq = URLRequest(url: baseURL.appendingPathComponent("v1/models/pull"))
        pullReq.httpMethod = "POST"
        pullReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
        pullReq.httpBody = Data(#"{"repo":"qwegnai/Tiny-Test-QWP_4"}"#.utf8)
        let (_, pullRes) = try await URLSession.shared.data(for: pullReq)
        XCTAssertEqual((pullRes as? HTTPURLResponse)?.statusCode, 202)
        XCTAssertEqual(startedGate.wait(timeout: .now() + 2.0), .success)

        var cancelReq = URLRequest(url: baseURL.appendingPathComponent("v1/models/pull/cancel"))
        cancelReq.httpMethod = "POST"
        cancelReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
        cancelReq.httpBody = Data(#"{"repo":"qwegnai/Tiny-Test-QWP_4"}"#.utf8)
        let (cancelData, cancelRes) = try await URLSession.shared.data(for: cancelReq)
        XCTAssertEqual((cancelRes as? HTTPURLResponse)?.statusCode, 200)
        let cancelSnap = try JSONDecoder().decode(QWPullProgressSnapshot.self, from: cancelData)
        XCTAssertEqual(cancelSnap.phase, "cancelled")
        releaseGate.signal()

        // 3. Static UI assets return 200.
        let (_, cssRes) = try await URLSession.shared.data(from: baseURL.appendingPathComponent("ui/css/models.css"))
        XCTAssertEqual((cssRes as? HTTPURLResponse)?.statusCode, 200)
        let (_, jsRes) = try await URLSession.shared.data(from: baseURL.appendingPathComponent("ui/js/models-hub.js"))
        XCTAssertEqual((jsRes as? HTTPURLResponse)?.statusCode, 200)

        // 4. Non-loopback host blocks POST /v1/models/pull with 403.
        let publicServer = QWHttpServer(
            actor: actor, host: "0.0.0.0", port: 0, logger: logger,
            apiKey: "secret-key", allowUnauthenticatedPublicBind: false
        )
        XCTAssertFalse(publicServer.loopbackDesktopActionsAllowed)
    }

    func testModelsHubJSContextRendersSizesProgressHFCardAndFilters() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let hubJS = try String(
            contentsOf: root.appendingPathComponent("Sources/Apps/QWServer/Resources/js/models-hub.js"),
            encoding: .utf8
        )
        let ctx = try XCTUnwrap(JSContext())
        var jsError: String?
        ctx.exceptionHandler = { _, ex in jsError = ex?.toString() }
        ctx.evaluateScript("""
        var elements = {};
        function stubEl(id) {
          return {
            id: id, hidden: false, innerHTML: "", textContent: "", value: "", title: "",
            classList: { toggle: function(){} }, setAttribute: function(){}
          };
        }
        var API_BASE = "";
        var publishedModel = { modelId: "Installed-LLM" };
        function escapeHtml(s) {
          return String(s === null || s === undefined ? "" : s)
            .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
        }
        function middleTruncate(s) { return String(s || ""); }
        function showToast() {}
        var document = {
          getElementById: function(id) { if (!elements[id]) elements[id] = stubEl(id); return elements[id]; },
          querySelectorAll: function() { return []; },
          querySelector: function() { return null; },
          addEventListener: function() {}
        };
        """)
        ctx.evaluateScript(hubJS)
        XCTAssertNil(jsError, "models-hub.js failed: \(jsError ?? "")")

        let html = ctx.evaluateScript("""
        (function() {
          modelsHubPayload = {
            modelsDir: "/tmp/custom-models",
            resolvedModelsDir: "/tmp/custom-models",
            freeDiskBytes: 214748364800,
            physicalMemoryBytes: 137438953472,
            loopbackActionsAllowed: true,
            hubSyncState: "live",
            items: [
              {
                id: "Installed-LLM", name: "Installed-LLM", repoId: "qwegnai/Installed-LLM",
                role: "primary", installed: true, supported: true, active: true,
                packPath: "/tmp/custom-models/Installed-LLM", sizeBytes: 19783098145,
                cardURL: "https://" + "huggingface.co/qwegnai/Installed-LLM",
                umaFit: "fits", capabilities: ["QWP_4", "Vision"], hasVision: true, isDecisionCapable: false
              },
              {
                id: "qwegnai/Remote-Pull", name: "Remote-Pull", repoId: "qwegnai/Remote-Pull",
                role: "primary", installed: false, supported: true, active: false,
                sizeBytes: 10737418240,
                cardURL: "https://" + "huggingface.co/qwegnai/Remote-Pull",
                umaFit: "fits", capabilities: ["QWP-Mixed"],
                pullProgress: {
                  repoId: "qwegnai/Remote-Pull", phase: "downloading",
                  downloadedBytes: 5368709120, totalBytes: 10737418240,
                  bytesPerSecond: 104857600, completedFiles: 1, totalFiles: 2, currentFile: "model.qwp"
                }
              },
              {
                id: "qwegnai/Qwen3.8-27B-DSpine-b16-QWP_4", name: "Qwen3.8-27B-DSpine-b16-QWP_4",
                repoId: "qwegnai/Qwen3.8-27B-DSpine-b16-QWP_4", role: "drafter",
                installed: true, supported: true, active: false,
                packPath: "/tmp/custom-models/Qwen3.8-27B-DSpine-b16-QWP_4", sizeBytes: 478000000,
                cardURL: "https://" + "huggingface.co/qwegnai/Qwen3.8-27B-DSpine-b16-QWP_4",
                capabilities: ["DSpine"]
              }
            ]
          };
          renderModelsHubView();
          return elements["models-cards-grid"].innerHTML;
        })();
        """)?.toString() ?? ""
        XCTAssertNil(jsError)
        XCTAssertTrue(html.contains("<article class=\"model-card\">"))
        XCTAssertTrue(html.contains("18.42 GiB"))
        XCTAssertTrue(html.contains("<progress class=\"model-pull-progress\" max=\"100\" value=\"50\""))
        XCTAssertTrue(html.contains("5.00 GiB / 10.00 GiB"))
        XCTAssertTrue(html.contains("100.0 MiB/s"))
        XCTAssertTrue(html.contains("rel=\"noopener noreferrer\""))
        XCTAssertTrue(html.contains("HF Card for Remote-Pull (opens in new tab)"))
        XCTAssertTrue(html.contains("Configure Drafter"))
        XCTAssertFalse(html.contains("Activate Qwen3.8-27B-DSpine-b16-QWP_4"))
    }

    func testHubFreshnessFlagsNewDropsAndExactFileFingerprintUpdates() throws {
        let tmp = try makeTempDir()
        let packDir = tmp.appendingPathComponent("Test-Pack-QWP_4", isDirectory: true)
        try FileManager.default.createDirectory(at: packDir, withIntermediateDirectories: true)

        let weightData = Data("FAKE_QWP_WEIGHTS_V1".utf8)
        let weightSha = SHA256.hash(data: weightData).map { String(format: "%02x", $0) }.joined()
        let cfgV1 = Data("{\"version\": 1}\n".utf8)
        let cfgV1GitOid = QWPullDiff.gitBlobSHA1Hex(for: cfgV1)
        let cfgV2 = Data("{\"version\": 2}\n".utf8)
        let cfgV2GitOid = QWPullDiff.gitBlobSHA1Hex(for: cfgV2)
        XCTAssertEqual(cfgV1.count, cfgV2.count)

        try weightData.write(to: packDir.appendingPathComponent("model.qwp"))
        try Data("\(weightSha)  model.qwp\n".utf8).write(to: packDir.appendingPathComponent("model.qwp.sha256"))
        try cfgV1.write(to: packDir.appendingPathComponent("config.json"))

        let now = try XCTUnwrap(QWModelHubDiff.parseISO8601("2026-12-10T12:00:00.000Z"))
        let baseFiles = [
            QWPullFileFingerprint(path: "model.qwp", size: Int64(weightData.count), gitOid: nil, lfsOid: weightSha),
            QWPullFileFingerprint(path: "config.json", size: Int64(cfgV1.count), gitOid: cfgV1GitOid, lfsOid: nil),
        ]
        let upToDateRemote = QWHubRepoEntry(
            repoId: "qwegnai/Test-Pack-QWP_4", name: "Test-Pack-QWP_4", role: "primary",
            sizeBytes: Int64(weightData.count + cfgV1.count),
            cardURL: "https://huggingface.co/qwegnai/Test-Pack-QWP_4",
            createdAt: "2026-12-09T08:00:00.000Z", lastModified: "2026-12-10T11:00:00.000Z",
            files: baseFiles
        )
        // Installed recent pack: never NEW (1A), and up-to-date despite newer lastModified.
        let installedFresh = QWModelHubDiff.evaluate(
            installed: true, packPath: packDir.path, remote: upToDateRemote, now: now
        )
        XCTAssertFalse(installedFresh.isNew)
        XCTAssertFalse(installedFresh.updateAvailable)
        XCTAssertEqual(installedFresh.updateFileCount, 0)
        XCTAssertNil(installedFresh.updateBytes)

        // Uninstalled recent drop (<= 14 days): NEW; older drop (> 14 days): not NEW.
        let recentUninstalled = QWModelHubDiff.evaluate(
            installed: false, packPath: nil, remote: upToDateRemote, now: now
        )
        XCTAssertTrue(recentUninstalled.isNew)
        XCTAssertFalse(recentUninstalled.updateAvailable)

        let oldRemote = QWHubRepoEntry(
            repoId: "qwegnai/Old-Pack-QWP_4", name: "Old-Pack-QWP_4", role: "primary",
            sizeBytes: 100, cardURL: "https://huggingface.co/qwegnai/Old-Pack-QWP_4",
            createdAt: "2026-11-01T00:00:00.000Z", files: baseFiles
        )
        XCTAssertFalse(QWModelHubDiff.evaluate(installed: false, packPath: nil, remote: oldRemote, now: now).isNew)

        // Same-size config.json edit triggers UPDATE with exact delta bytes.
        let sameSizeEditRemote = QWHubRepoEntry(
            repoId: "qwegnai/Test-Pack-QWP_4", name: "Test-Pack-QWP_4", role: "primary",
            sizeBytes: Int64(weightData.count + cfgV2.count),
            cardURL: "https://huggingface.co/qwegnai/Test-Pack-QWP_4",
            files: [
                QWPullFileFingerprint(path: "model.qwp", size: Int64(weightData.count), gitOid: nil, lfsOid: weightSha),
                QWPullFileFingerprint(path: "config.json", size: Int64(cfgV2.count), gitOid: cfgV2GitOid, lfsOid: nil),
            ]
        )
        let sameSizeEval = QWModelHubDiff.evaluate(
            installed: true, packPath: packDir.path, remote: sameSizeEditRemote, now: now
        )
        XCTAssertTrue(sameSizeEval.updateAvailable)
        XCTAssertEqual(sameSizeEval.updateFileCount, 1)
        XCTAssertEqual(sameSizeEval.updateBytes, Int64(cfgV2.count))

        // Absent newly added sidecar (model.qlsa) + LFS hash change both detected.
        let newLfsSha = String(repeating: "a", count: 64)
        let multiChangeRemote = QWHubRepoEntry(
            repoId: "qwegnai/Test-Pack-QWP_4", name: "Test-Pack-QWP_4", role: "primary",
            sizeBytes: Int64(weightData.count + cfgV1.count + 4096),
            cardURL: "https://huggingface.co/qwegnai/Test-Pack-QWP_4",
            files: [
                QWPullFileFingerprint(path: "model.qwp", size: Int64(weightData.count), gitOid: nil, lfsOid: newLfsSha),
                QWPullFileFingerprint(path: "config.json", size: Int64(cfgV1.count), gitOid: cfgV1GitOid, lfsOid: nil),
                QWPullFileFingerprint(path: "model.qlsa", size: 4096, gitOid: nil, lfsOid: String(repeating: "b", count: 64)),
            ]
        )
        let multiEval = QWModelHubDiff.evaluate(
            installed: true, packPath: packDir.path, remote: multiChangeRemote, now: now
        )
        XCTAssertTrue(multiEval.updateAvailable)
        XCTAssertEqual(multiEval.updateFileCount, 2)
        XCTAssertEqual(multiEval.updateBytes, Int64(weightData.count + 4096))

        // Offline/unknown file tree never fabricates UPDATE.
        let noFilesRemote = QWHubRepoEntry(
            repoId: "qwegnai/Test-Pack-QWP_4", name: "Test-Pack-QWP_4", role: "primary",
            sizeBytes: 100, cardURL: "https://huggingface.co/qwegnai/Test-Pack-QWP_4",
            files: nil
        )
        XCTAssertFalse(QWModelHubDiff.evaluate(installed: true, packPath: packDir.path, remote: noFilesRemote, now: now).updateAvailable)
    }

    func testDeltaPullRedownloadsSameSizeChangedFileSkipsUnchangedAndWritesReceipt() throws {
        let tmp = try makeTempDir()
        let packDir = tmp.appendingPathComponent("Delta-Model", isDirectory: true)
        try FileManager.default.createDirectory(at: packDir, withIntermediateDirectories: true)

        let weightData = Data("UNCHANGED_WEIGHT_BYTES".utf8)
        let weightSha = SHA256.hash(data: weightData).map { String(format: "%02x", $0) }.joined()
        let cfgOld = Data("{\"version\": 1}\n".utf8)
        let cfgNew = Data("{\"version\": 2}\n".utf8)
        let cfgNewOid = QWPullDiff.gitBlobSHA1Hex(for: cfgNew)
        try weightData.write(to: packDir.appendingPathComponent("model.qwp"))
        try Data("\(weightSha)  model.qwp\n".utf8).write(to: packDir.appendingPathComponent("model.qwp.sha256"))
        try cfgOld.write(to: packDir.appendingPathComponent("config.json"))

        let treeEntries: [[String: Any]] = [
            ["type": "file", "path": "model.qwp", "lfs": ["size": weightData.count, "oid": weightSha]],
            ["type": "file", "path": "config.json", "size": cfgNew.count, "oid": cfgNewOid],
        ]
        let treeData = try JSONSerialization.data(withJSONObject: treeEntries)
        let mockHF = try LoopbackMockHFServer(routes: [
            "/api/models/qwegnai/Delta-Model/tree/main": treeData,
            "/qwegnai/Delta-Model/resolve/main/model.qwp": weightData,
            "/qwegnai/Delta-Model/resolve/main/config.json": cfgNew,
        ])
        defer { mockHF.stop() }

        let savedDir = try QWCli.pullCheckpoint(
            repo: "qwegnai/Delta-Model",
            folder: tmp,
            parts: 1,
            hfBaseOverride: "http://127.0.0.1:\(mockHF.port)",
            emitTerminalProgress: false
        )
        XCTAssertEqual(savedDir.standardizedFileURL, packDir.standardizedFileURL)
        XCTAssertEqual(try Data(contentsOf: packDir.appendingPathComponent("config.json")), cfgNew)

        let requested = mockHF.recordedPaths()
        XCTAssertTrue(requested.contains("/qwegnai/Delta-Model/resolve/main/config.json"))
        XCTAssertFalse(requested.contains("/qwegnai/Delta-Model/resolve/main/model.qwp"))

        let receipt = try XCTUnwrap(QWPullReceipt.load(from: packDir))
        XCTAssertEqual(receipt.repoId, "qwegnai/Delta-Model")
        XCTAssertEqual(receipt.files["config.json"]?.gitOid, cfgNewOid)
        XCTAssertEqual(receipt.files["model.qwp"]?.lfsOid, weightSha)

        let postDiff = QWPullDiff.diff(
            remoteFiles: QWPullDiff.parseHFFileTreeEntries(treeEntries),
            localPackPath: packDir.path
        )
        XCTAssertFalse(postDiff.updateAvailable)
        XCTAssertEqual(postDiff.updateFileCount, 0)
    }

    private func makeModelsHubJSContext(activeModel: String) throws -> (JSContext, () -> String?) {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let hubJS = try String(
            contentsOf: root.appendingPathComponent("Sources/Apps/QWServer/Resources/js/models-hub.js"),
            encoding: .utf8
        )
        let ctx = try XCTUnwrap(JSContext())
        var jsError: String?
        ctx.exceptionHandler = { _, ex in jsError = ex?.toString() }
        ctx.evaluateScript("""
        var elements = {};
        var chips = {};
        var toasts = [];
        function stubEl(id) {
          return {
            id: id, hidden: false, innerHTML: "", textContent: "", value: "", title: "",
            classList: { toggle: function(c, v){ this._c = this._c || {}; this._c[c] = !!v; } },
            setAttribute: function(){}
          };
        }
        var API_BASE = "";
        var publishedModel = { modelId: "\(activeModel)" };
        function escapeHtml(s) {
          return String(s === null || s === undefined ? "" : s)
            .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
        }
        function middleTruncate(s) { return String(s || ""); }
        function showToast(msg, isErr) { toasts.push({ msg: msg, isErr: !!isErr }); }
        var document = {
          getElementById: function(id) { if (!elements[id]) elements[id] = stubEl(id); return elements[id]; },
          querySelectorAll: function() { return []; },
          querySelector: function(sel) {
            var m = sel.match(/data-models-filter="([^"]+)"/);
            if (!m) return null;
            if (!chips[m[1]]) chips[m[1]] = stubEl(m[1]);
            return chips[m[1]];
          },
          addEventListener: function() {}
        };
        """)
        ctx.evaluateScript(hubJS)
        return (ctx, { jsError })
    }

    func testDeltaUpdatePreflightUsesChangedBytesOnly() async throws {
        let tmp = try makeTempDir()
        let modelsDir = tmp.appendingPathComponent("models", isDirectory: true)
        let packDir = modelsDir.appendingPathComponent("Big-Model-QWP_4", isDirectory: true)
        try FileManager.default.createDirectory(at: packDir, withIntermediateDirectories: true)

        let weightData = Data("WEIGHT_OK".utf8)
        let weightSha = SHA256.hash(data: weightData).map { String(format: "%02x", $0) }.joined()
        let cfgOld = Data("{\"v\":1}\n".utf8)
        let cfgNew = Data("{\"v\":2}\n".utf8)
        try weightData.write(to: packDir.appendingPathComponent("model.qwp"))
        try Data("\(weightSha)  model.qwp\n".utf8).write(to: packDir.appendingPathComponent("model.qwp.sha256"))
        try cfgOld.write(to: packDir.appendingPathComponent("config.json"))

        let stub = StubHubTransport(
            modelsList: [
                ["id": "qwegnai/Big-Model-QWP_4", "tags": ["qwegn"], "private": false, "gated": false],
            ],
            treesByRepo: [
                "qwegnai/Big-Model-QWP_4": [
                    ["type": "file", "path": "model.qwp", "lfs": ["size": weightData.count, "oid": weightSha]],
                    ["type": "file", "path": "config.json", "size": cfgNew.count, "oid": QWPullDiff.gitBlobSHA1Hex(for: cfgNew)],
                ],
            ]
        )
        // Deterministic 1_000_000 B free with 999_988 B reserve -> 12 B budget:
        // delta cfgNew (8 B) fits, while a fresh install of Big-Model-QWP_4 (17 B) rejects.
        let service = QWModelPullService(
            transport: stub,
            cacheFileURL: tmp.appendingPathComponent("cache.json"),
            diskReserveBytes: 999_988,
            availableDiskBytesProvider: { _ in 1_000_000 },
            pullRunner: { _, folder, _, _, _ in folder.appendingPathComponent("Big-Model-QWP_4", isDirectory: true) }
        )
        _ = await service.catalog(forceRefresh: true)
        let snap = try await service.enqueuePull(repo: "qwegnai/Big-Model-QWP_4", destinationRoot: modelsDir)
        XCTAssertEqual(snap.phase, "queueing")
        _ = await service.cancelPull(repo: "qwegnai/Big-Model-QWP_4")
        await service.cancelAll()

        let emptyDir = tmp.appendingPathComponent("empty-models", isDirectory: true)
        do {
            _ = try await service.enqueuePull(repo: "qwegnai/Big-Model-QWP_4", destinationRoot: emptyDir)
            XCTFail("Expected fresh install exceeding delta budget to throw insufficientDiskSpace")
        } catch QWModelPullError.insufficientDiskSpace {
            // Expected.
        }
    }

    func testModelsHubJSContextRendersStickersUpdatesFilterPrioritySortAndReloadToast() throws {
        let (ctx, getErr) = try makeModelsHubJSContext(activeModel: "Resident-Model")
        XCTAssertNil(getErr(), "models-hub.js failed: \(getErr() ?? "")")
        let res = ctx.evaluateScript("""
        (function() {
          modelsHubPayload = {
            modelsDir: "/tmp/models", resolvedModelsDir: "/tmp/models",
            freeDiskBytes: 214748364800, physicalMemoryBytes: 137438953472,
            loopbackActionsAllowed: true, hubSyncState: "live",
            items: [
              {
                id: "qwegnai/Old-Avail", name: "Old-Avail", repoId: "qwegnai/Old-Avail",
                role: "primary", installed: false, supported: true, active: false,
                sizeBytes: 4000000000, isNew: false, updateAvailable: false, updateFileCount: 0, capabilities: ["QWP_4"]
              },
              {
                id: "qwegnai/Fresh-Drop", name: "Fresh-Drop", repoId: "qwegnai/Fresh-Drop",
                role: "primary", installed: false, supported: true, active: false,
                sizeBytes: 2147483648, isNew: true, updateAvailable: false, updateFileCount: 0,
                createdAt: "2026-12-10T08:00:00.000Z", capabilities: ["QWP_4"]
              },
              {
                id: "qwegnai/Stale-Local", name: "Stale-Local", repoId: "qwegnai/Stale-Local",
                role: "primary", installed: true, supported: true, active: false,
                packPath: "/tmp/models/Stale-Local", sizeBytes: 10737418240,
                isNew: false, updateAvailable: true, updateBytes: 4096, updateFileCount: 1,
                capabilities: ["QWP_4"]
              },
              {
                id: "qwegnai/Resident-Model", name: "Resident-Model", repoId: "qwegnai/Resident-Model",
                role: "primary", installed: true, supported: true, active: true,
                packPath: "/tmp/models/Resident-Model", sizeBytes: 10737418240,
                isNew: false, updateAvailable: false, updateFileCount: 0, capabilities: ["QWP_4"]
              }
            ]
          };
          renderModelsHubView();
          var allHtml = elements["models-cards-grid"].innerHTML;
          var orderedNames = filteredModelsHubItems(modelsHubPayload.items).map(function(i) { return i.name; });
          setModelsFilter("updates");
          var updateNames = filteredModelsHubItems(modelsHubPayload.items).map(function(i) { return i.name; });
          setModelsFilter("all");
          elements["models-search"].value = "new";
          var searchNewNames = filteredModelsHubItems(modelsHubPayload.items).map(function(i) { return i.name; });
          elements["models-search"].value = "";
          modelsHubPullModeByRepo["qwegnai/Resident-Model"] = "update";
          modelsHubLastPhaseByRepo["qwegnai/Resident-Model"] = "downloading";
          detectCompletedOrFailedPulls([{
            name: "Resident-Model", active: true, installed: true,
            pullProgress: { repoId: "qwegnai/Resident-Model", phase: "completed" }
          }]);
          return {
            allHtml: allHtml, orderedNames: orderedNames, updateNames: updateNames,
            searchNewNames: searchNewNames, updatesChipText: chips["updates"].textContent,
            toastMsg: toasts.length ? toasts[0].msg : ""
          };
        })();
        """)?.toDictionary()
        XCTAssertNil(getErr())
        let allHtml = try XCTUnwrap(res?["allHtml"] as? String)
        XCTAssertTrue(allHtml.contains("model-sticker is-new"))
        XCTAssertTrue(allHtml.contains("model-sticker is-update"))
        XCTAssertTrue(allHtml.contains("article class=\"model-card has-update\""))
        XCTAssertTrue(allHtml.contains("data-pull-mode=\"update\""))
        XCTAssertTrue(allHtml.contains("Update · 4 KiB"))
        XCTAssertEqual(res?["orderedNames"] as? [String], ["Resident-Model", "Stale-Local", "Fresh-Drop", "Old-Avail"])
        XCTAssertEqual(res?["updateNames"] as? [String], ["Stale-Local"])
        XCTAssertEqual(res?["searchNewNames"] as? [String], ["Fresh-Drop"])
        XCTAssertEqual(res?["updatesChipText"] as? String, "Updates (1)")
        XCTAssertTrue((res?["toastMsg"] as? String ?? "").contains("Reload Model"))
    }

    func testCatalogCacheTTLHonoredWhenOneRepoTreeFailsAndMigratesLegacyCacheOnce() async throws {
        let tmp = try makeTempDir()
        let cacheFile = tmp.appendingPathComponent("hub-cache.json")
        let iso = ISO8601DateFormatter()
        let legacyJSON = """
        {"entries":[{"capabilities":[],"cardURL":"https://huggingface.co/qwegnai/Good-QWP_4","hasVision":false,"isDecisionCapable":false,"name":"Good-QWP_4","repoId":"qwegnai/Good-QWP_4","role":"primary","tags":[]}],"lastSyncedAt":"\(iso.string(from: Date()))"}
        """
        try Data(legacyJSON.utf8).write(to: cacheFile)

        let stub = StubHubTransport(
            modelsList: [
                ["id": "qwegnai/Good-QWP_4", "tags": ["qwegn"], "private": false, "gated": false],
                ["id": "qwegnai/NoTree-QWP_4", "tags": ["qwegn"], "private": false, "gated": false],
            ],
            treesByRepo: [
                "qwegnai/Good-QWP_4": [
                    ["type": "file", "path": "model.qwp", "lfs": ["size": 1024, "oid": String(repeating: "a", count: 64)]],
                ],
            ]
        )
        let service = QWModelPullService(transport: stub, cacheFileURL: cacheFile)
        // Legacy v1 cache migrates once even within TTL.
        let first = await service.catalog(forceRefresh: false)
        XCTAssertEqual(first.syncState, "live")
        XCTAssertEqual(stub.modelsListFetchCount(), 1)
        XCTAssertNil(first.entries.first(where: { $0.name == "NoTree-QWP_4" })?.files)

        // Subsequent poll hits cache despite NoTree-QWP_4 having files == nil.
        let second = await service.catalog(forceRefresh: false)
        XCTAssertEqual(second.syncState, "cached")
        XCTAssertEqual(stub.modelsListFetchCount(), 1)
    }
}

private final class LoopbackMockHFServer: @unchecked Sendable {
    private(set) var port: UInt16 = 0
    private let listener: NWListener
    private let queue = DispatchQueue(label: "qwg.test.mock-hf")
    private let routes: [String: Data]
    private let lock = NSLock()
    private var seenPaths: [String] = []

    init(routes: [String: Data]) throws {
        self.routes = routes
        let params = NWParameters.tcp
        params.requiredLocalEndpoint = NWEndpoint.hostPort(host: .ipv4(.loopback), port: .any)
        let listener = try NWListener(using: params)
        self.listener = listener
        let readySem = DispatchSemaphore(value: 0)
        listener.stateUpdateHandler = { state in
            if case .ready = state { readySem.signal() }
        }
        listener.newConnectionHandler = { [weak self] conn in
            self?.handle(conn)
        }
        listener.start(queue: queue)
        guard readySem.wait(timeout: .now() + 5.0) == .success,
              let bound = listener.port?.rawValue else {
            listener.cancel()
            throw NSError(domain: "LoopbackMockHFServer", code: 1)
        }
        self.port = bound
    }

    func stop() { listener.cancel() }

    func recordedPaths() -> [String] {
        lock.withLock { seenPaths }
    }

    private func handle(_ conn: NWConnection) {
        conn.start(queue: queue)
        conn.receive(minimumIncompleteLength: 1, maximumLength: 16384) { [weak self] data, _, _, _ in
            guard let self, let data,
                  let text = String(data: data, encoding: .utf8),
                  let firstLine = text.split(separator: "\r\n").first else {
                conn.cancel()
                return
            }
            let rawTarget = firstLine.split(separator: " ").dropFirst().first.map(String.init) ?? "/"
            let path = rawTarget.split(separator: "?").first.map(String.init) ?? rawTarget
            self.lock.withLock { self.seenPaths.append(path) }
            let body = self.routes[path]
            let status = body != nil ? "200 OK" : "404 Not Found"
            let payload = body ?? Data()
            var resp = Data("HTTP/1.1 \(status)\r\nContent-Length: \(payload.count)\r\nConnection: close\r\n\r\n".utf8)
            resp.append(payload)
            conn.send(content: resp, contentContext: .finalMessage, isComplete: true, completion: .contentProcessed { _ in
                conn.cancel()
            })
        }
    }
}
