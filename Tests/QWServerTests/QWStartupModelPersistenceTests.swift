// QWStartupModelPersistenceTests.swift — Default lazyLoad=false, load persistence, and clear_default tests.

import Foundation
import Network
import QWCore
import QWDecision
@testable import QWEngine
@testable import QWServer
import QWToken
import XCTest

private extension QWHttpServer {
    var testListenPort: UInt16? { listener?.port?.rawValue }
}

final class QWStartupModelPersistenceTests: XCTestCase {
    private func makeTempSettingsURL() throws -> (dir: URL, file: URL) {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwg_startup_persist_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return (dir, dir.appendingPathComponent("settings.json"))
    }

    private func makeTokenizerAndTemplate() throws -> (QWTokenizer, QWChatTemplate) {
        var vocab: [String: Int] = [:]
        for b in 0..<256 { vocab[String(format: "<0x%02X>", b)] = b }
        let tokObj: [String: Any] = [
            "model": [
                "type": "BPE",
                "byte_fallback": true,
                "vocab": vocab,
                "merges": [String]()
            ],
            "pre_tokenizer": [
                "type": "Metaspace",
                "replacement": " ",
                "prepend_scheme": "never",
                "split": false
            ],
            "added_tokens": [
                ["id": 256, "content": "<|im_start|>", "special": true],
                ["id": 257, "content": "<|im_end|>", "special": true]
            ]
        ]
        let tok = try QWTokenizer(json: try JSONSerialization.data(withJSONObject: tokObj))
        let tpl = try QWChatTemplate(source: "{% for m in messages %}{{ m.content }}{% endfor %}")
        return (tok, tpl)
    }

    private func postJSON(_ url: URL, body: [String: Any]? = nil) async throws -> Int {
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        if let body {
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        let (_, resp) = try await URLSession.shared.data(for: req)
        return (resp as? HTTPURLResponse)?.statusCode ?? 0
    }

    func testLazyLoadDefaultsFalseAcrossSettingsKnobAndResolver() throws {
        XCTAssertFalse(QWServerSettings().lazyLoad)
        XCTAssertEqual(QWKnobRegistry.descriptor("lazyLoad")?.defaultValue, .bool(false))

        let decoded = try JSONDecoder().decode(QWServerSettings.self, from: Data("{\"port\": 8080}".utf8))
        XCTAssertFalse(decoded.lazyLoad)

        let (dir, settingsURL) = try makeTempSettingsURL()
        defer { try? FileManager.default.removeItem(at: dir) }
        try "{}".write(to: settingsURL, atomically: true, encoding: .utf8)

        let resolvedDefault = try QWServerConfigurationResolver.resolve(
            cliConfigPath: settingsURL.path,
            environment: [:]
        )
        XCTAssertFalse(resolvedDefault.lazy)
        XCTAssertEqual(resolvedDefault.sourceSummary["lazyLoad"], "config-file")

        let resolvedCLI = try QWServerConfigurationResolver.resolve(
            cliConfigPath: settingsURL.path,
            cliLazy: true,
            environment: [:]
        )
        XCTAssertTrue(resolvedCLI.lazy)
        XCTAssertEqual(resolvedCLI.sourceSummary["lazyLoad"], "cli")
    }

    func testPrimaryLoadPersistsByDefaultAndHonorsPersistFalseAndClearDefault() async throws {
        let (dir, settingsURL) = try makeTempSettingsURL()
        defer { try? FileManager.default.removeItem(at: dir) }
        let (tok, tpl) = try makeTokenizerAndTemplate()

        let cfg = QWEngineLifecycleActor.Config(
            packPath: "/dummy/primary-restore.qwp",
            modelName: "PrimaryRestoreTest",
            maxContext: 2048,
            host: "127.0.0.1",
            port: 0
        )
        let backend = StubModelBackend(config: cfg)
        let actor = QWEngineLifecycleActor(
            config: cfg,
            logger: QWServerLogger(level: .none),
            load: { _, _, _ in QWEngineLifecycleActor.LoadedState(modelBackend: backend, tokenizer: tok, chatTemplate: tpl) }
        )
        let server = QWHttpServer(
            actor: actor, host: "127.0.0.1", port: 0,
            logger: QWServerLogger(level: .none), settingsFileURL: settingsURL
        )
        try server.start()
        defer { server.stop() }
        let base = try XCTUnwrap(URL(string: "http://127.0.0.1:\(try XCTUnwrap(server.testListenPort))"))

        let loadStatus = try await postJSON(base.appendingPathComponent("v1/models/load"))
        XCTAssertEqual(loadStatus, 200)
        let afterLoad = QWSettingsManager.shared.loadSettings(from: settingsURL)
        XCTAssertEqual(afterLoad.modelPackPath, "/dummy/primary-restore.qwp")
        XCTAssertEqual(afterLoad.modelName, "PrimaryRestoreTest")

        let unloadStatus = try await postJSON(base.appendingPathComponent("v1/models/unload"))
        XCTAssertEqual(unloadStatus, 200)
        XCTAssertEqual(QWSettingsManager.shared.loadSettings(from: settingsURL).modelPackPath, "/dummy/primary-restore.qwp")

        let clearStatus = try await postJSON(base.appendingPathComponent("v1/models/unload"), body: ["clear_default": true])
        XCTAssertEqual(clearStatus, 200)
        XCTAssertEqual(QWSettingsManager.shared.loadSettings(from: settingsURL).modelPackPath, "")

        let ephemeralStatus = try await postJSON(base.appendingPathComponent("v1/models/load"), body: ["persist": false])
        XCTAssertEqual(ephemeralStatus, 200)
        XCTAssertEqual(QWSettingsManager.shared.loadSettings(from: settingsURL).modelPackPath, "")
    }

    func testDecisionLoadPersistsByDefaultAndHonorsPersistFalse() async throws {
        let (dir, settingsURL) = try makeTempSettingsURL()
        defer { try? FileManager.default.removeItem(at: dir) }
        let (tok, _) = try makeTokenizerAndTemplate()
        let loader: QWEngineLifecycleActor.DecisionRunnerLoader = { packPath, computeUnit, _, _, _ in
            let backend = StubDecisionBackend(
                decisionConfig: QWDecisionModelConfig.synthesizedVerbalizer(vocabSize: 258),
                maxContextLength: 2048
            ) { _ in QWDecisionBackendOutput(slotOutputs: [], promptTokens: 2, latencyMs: 1.0) }
            return QWLoadedDecisionSidecar(
                runner: QWDecisionRunner(tokenizer: tok, backend: backend),
                modelName: URL(fileURLWithPath: packPath).lastPathComponent,
                packPath: packPath,
                backendKind: "metal4",
                computeUnit: computeUnit.rawValue,
                estimatedBytes: 64 << 20
            )
        }
        let actor = QWEngineLifecycleActor(
            config: QWEngineLifecycleActor.Config(packPath: "/dummy/primary.qwp", modelName: "primary", host: "127.0.0.1", port: 0),
            logger: QWServerLogger(level: .none),
            decisionLoader: loader
        )
        let server = QWHttpServer(
            actor: actor, host: "127.0.0.1", port: 0,
            logger: QWServerLogger(level: .none), settingsFileURL: settingsURL
        )
        try server.start()
        defer { server.stop() }
        let port = try XCTUnwrap(server.testListenPort)
        setenv("QWG_ALLOW_UNREGISTERED_MODEL_PATHS", "1", 1)
        defer { unsetenv("QWG_ALLOW_UNREGISTERED_MODEL_PATHS") }

        let base = try XCTUnwrap(URL(string: "http://127.0.0.1:\(port)"))
        let decEphemeralStatus = try await postJSON(
            base.appendingPathComponent("v1/decisions/model/load"),
            body: ["pack_path": "/tmp/mock-dec-ephemeral", "persist": false]
        )
        XCTAssertEqual(decEphemeralStatus, 200)
        XCTAssertEqual(QWSettingsManager.shared.loadSettings(from: settingsURL).decisionModelPackPath, "")

        let decDefaultStatus = try await postJSON(
            base.appendingPathComponent("v1/decisions/model/load"),
            body: ["pack_path": "/tmp/mock-dec-default"]
        )
        XCTAssertEqual(decDefaultStatus, 200)
        XCTAssertEqual(QWSettingsManager.shared.loadSettings(from: settingsURL).decisionModelPackPath, "/tmp/mock-dec-default")
    }
}
