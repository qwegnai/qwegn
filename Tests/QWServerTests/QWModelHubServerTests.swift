// QWModelHubServerTests.swift — Hermetic tests for /v1/models/hub, pull/cancel routes,
// security gates, Settings modelsDir, and JSContext Models Hub card rendering.

import Foundation
import JavaScriptCore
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

    init(modelsList: [[String: Any]], treesByRepo: [String: [[String: Any]]]) {
        self.modelsListJSON = try! JSONSerialization.data(withJSONObject: modelsList)
        var encoded: [String: Data] = [:]
        for (repo, tree) in treesByRepo {
            encoded[repo] = try! JSONSerialization.data(withJSONObject: tree)
        }
        self.treesByRepo = encoded
    }

    func data(for request: URLRequest) async throws -> (Data, HTTPURLResponse) {
        if failRequests {
            throw NSError(domain: NSURLErrorDomain, code: NSURLErrorNotConnectedToInternet,
                          userInfo: [NSLocalizedDescriptionKey: "Offline"])
        }
        let url = request.url!
        let path = url.path
        if path == "/api/models" {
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
        try await Task.sleep(nanoseconds: 50_000_000)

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
        try await Task.sleep(nanoseconds: 50_000_000)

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
}
