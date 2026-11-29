// QWWorkspaceOverrideTests.swift — Verify live allowedWorkspaceRoots override, security guards, and parity.

import Foundation
import XCTest
@testable import QWServer

private extension QWHttpServer {
    var workspaceTestBoundPort: UInt16? {
        listener?.port?.rawValue
    }
}

final class QWWorkspaceOverrideTests: XCTestCase {
    func testValidateSafeWorkspaceRootRejectsBroadSystemAndCredentialPaths() throws {
        let fm = FileManager.default
        let home = fm.homeDirectoryForCurrentUser.path
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("qwg-ws-safe-\(UUID().uuidString)", isDirectory: true)
        let tmpFile = fm.temporaryDirectory.appendingPathComponent("qwg-ws-file-\(UUID().uuidString)")
        try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        try Data("x".utf8).write(to: tmpFile)
        defer {
            try? fm.removeItem(at: tmpDir)
            try? fm.removeItem(at: tmpFile)
        }

        XCTAssertNoThrow(try QWHttpSecurity.validateSafeWorkspaceRoot(tmpDir.path))
        for rejected in [
            "",
            "/",
            "/Users",
            "/Volumes",
            "/System",
            "/etc",
            "/dev",
            home,
            (home as NSString).appendingPathComponent(".ssh"),
            (home as NSString).appendingPathComponent(".aws"),
            (home as NSString).appendingPathComponent("Library/Keychains"),
            "/Applications/Qwegn.app/Contents/Resources",
            tmpFile.path,
        ] {
            XCTAssertThrowsError(
                try QWHttpSecurity.validateSafeWorkspaceRoot(rejected),
                "Expected validateSafeWorkspaceRoot to reject '\(rejected)'"
            )
        }
    }

    func testLegacySettingsDecodeAllowedWorkspaceRootsAsEmpty() throws {
        let legacyJson = Data(#"{"host":"127.0.0.1","port":8080,"modelName":"Qwen3.8-27B"}"#.utf8)
        let decoded = try JSONDecoder().decode(QWServerSettings.self, from: legacyJson)
        XCTAssertEqual(decoded.allowedWorkspaceRoots, [])
    }

    func testSaveSettingsAppliesAllowedWorkspaceRootsLiveForMemoryInspect() async throws {
        let fm = FileManager.default
        let baseTmp = fm.temporaryDirectory.appendingPathComponent("qwg-ws-live-\(UUID().uuidString)", isDirectory: true)
        let externalRepo = baseTmp.appendingPathComponent("external_repo", isDirectory: true)
        let settingsURL = baseTmp.appendingPathComponent("settings.json")
        try fm.createDirectory(at: externalRepo, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: baseTmp) }

        let initial = QWServerSettings(host: "127.0.0.1", port: 8080, modelPackPath: "", modelName: "")
        try QWSettingsManager.shared.saveSettings(initial, to: settingsURL)

        let cfg = QWEngineLifecycleActor.Config(packPath: "/dummy/model.qwp", modelName: "test-model")
        let logger = QWServerLogger(level: .none)
        let actor = QWEngineLifecycleActor(config: cfg, logger: logger)
        let server = QWHttpServer(
            actor: actor,
            host: "127.0.0.1",
            port: 0,
            logger: logger,
            finderRevealRunner: nil,
            settingsFileURL: settingsURL
        )
        try server.start()
        defer { server.stop() }
        var boundPort: UInt16?
        for _ in 0..<40 {
            if let raw = server.workspaceTestBoundPort, raw > 0 {
                boundPort = raw
                break
            }
            try await Task.sleep(nanoseconds: 25_000_000)
        }

        let port = try XCTUnwrap(boundPort)
        let inspectURL = try XCTUnwrap(URL(string: "http://127.0.0.1:\(port)/v1/memory/inspect"))
        let settingsRouteURL = try XCTUnwrap(URL(string: "http://127.0.0.1:\(port)/v1/settings"))

        func postJSON(_ url: URL, body: Data) async throws -> (Int, [String: Any]) {
            var req = URLRequest(url: url)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = body
            let (data, resp) = try await URLSession.shared.data(for: req)
            let code = (resp as? HTTPURLResponse)?.statusCode ?? -1
            let obj = (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
            return (code, obj)
        }

        let inspectBody = try JSONSerialization.data(withJSONObject: ["path": externalRepo.path])
        let (beforeCode, beforeObj) = try await postJSON(inspectURL, body: inspectBody)
        XCTAssertEqual(beforeCode, 403)
        let errDetail = beforeObj["error"] as? [String: Any]
        let errMessage = (errDetail?["message"] as? String) ?? ""
        XCTAssertTrue(errMessage.contains("Allowed Workspace Roots"), "Unexpected 403 message: \(errMessage)")

        // Reject unsafe root via /v1/settings.
        var badSettings = initial
        badSettings.allowedWorkspaceRoots = ["/System"]
        let (badSaveCode, _) = try await postJSON(settingsRouteURL, body: try JSONEncoder().encode(badSettings))
        XCTAssertEqual(badSaveCode, 400)

        // Authorizing externalRepo parent applies immediately without restart.
        var goodSettings = initial
        goodSettings.allowedWorkspaceRoots = [baseTmp.path]
        let (saveCode, _) = try await postJSON(settingsRouteURL, body: try JSONEncoder().encode(goodSettings))
        XCTAssertEqual(saveCode, 200)

        let (afterCode, afterObj) = try await postJSON(inspectURL, body: inspectBody)
        XCTAssertEqual(afterCode, 200)
        XCTAssertEqual(afterObj["status"] as? String, "missing")
    }
}
