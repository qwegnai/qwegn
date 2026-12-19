// QWServerMemoryArtifactDeleteTests.swift — Tests for deleting existing, missing,
// untracked, and active `.qwcache` artifacts via HTTP and the modal UI.

import Foundation
import JavaScriptCore
import QWCore
import QWEngine
import QWHAL
import QWKV
import QWToken
import XCTest
@testable import QWServer

final class QWServerMemoryArtifactDeleteTests: XCTestCase {
    private static func makeStubBackend(
        config: QWEngineLifecycleActor.Config,
        stubTokens: [Int],
        stubBytes: Int
    ) -> StubModelBackend {
        let box = LockedStateBox<StubModelBackend?>(nil)
        let backend = StubModelBackend(
            config: config,
            onMountPrefixCache: { _ in
                box.get()?.prefixCache = QWPrefixCacheState(
                    isConfigured: true, warmBytes: stubBytes, ssdBytes: 0, warmEntries: 1, ssdEntries: 0
                )
                return (stubTokens, stubBytes)
            },
            onUnmountPrefixCache: {
                QWPrefixCacheState(isConfigured: true, warmBytes: 0, ssdBytes: 0, warmEntries: 0, ssdEntries: 0)
            }
        )
        box.set(backend)
        return backend
    }

    private func makeTokenizerAndTemplate() throws -> (QWTokenizer, QWChatTemplate) {
        var vocab: [String: Int] = ["<|im_start|>": 0, "<|im_end|>": 1]
        for b in 0..<256 { vocab[String(format: "<0x%02X>", b)] = 2 + b }
        let root: [String: Any] = [
            "version": "1.0",
            "pre_tokenizer": [
                "type": "Sequence",
                "pretokenizers": [
                    ["type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": false]
                ]
            ],
            "model": ["type": "BPE", "byte_fallback": true, "vocab": vocab, "merges": [] as [String]],
            "added_tokens": [
                ["id": 0, "content": "<|im_start|>", "special": true],
                ["id": 1, "content": "<|im_end|>", "special": true]
            ]
        ]
        let tok = try QWTokenizer(json: JSONSerialization.data(withJSONObject: root))
        let tpl = try QWChatTemplate(source: "{% for m in messages %}{{ m.content }}{% endfor %}")
        return (tok, tpl)
    }

    private func postJSON(
        baseURL: URL,
        path: String,
        payload: [String: Any]
    ) async throws -> (Data, Int) {
        var req = URLRequest(url: baseURL.appendingPathComponent(path))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(withJSONObject: payload)
        let (data, resp) = try await URLSession.shared.data(for: req)
        return (data, (resp as? HTTPURLResponse)?.statusCode ?? -1)
    }

    private func seedTestWorkspace(at tempRoot: URL) throws -> (existingURL: URL, orphanURL: URL) {
        let qwgDir = QWMemoryManifest.qwgDirectoryURL(in: tempRoot)
        try FileManager.default.createDirectory(at: qwgDir, withIntermediateDirectories: true)

        let existingURL = qwgDir.appendingPathComponent("demo_model-a_q4.qwcache")
        try Data(repeating: 0x41, count: 4096).write(to: existingURL)
        let orphanURL = qwgDir.appendingPathComponent("orphan_extra_q4.qwcache")
        try Data(repeating: 0x42, count: 2048).write(to: orphanURL)

        let artExisting = QWMemoryManifest.CacheArtifact(
            modelName: "model-a",
            geometryDigest: QWModelDescriptor.qwen38_27b.geometryDigestV2Hex,
            kvMode: "q4",
            lsaMode: "auto",
            tokenCount: 512,
            cacheFileName: existingURL.lastPathComponent,
            cacheFileBytes: 4096
        )
        let artMissing = QWMemoryManifest.CacheArtifact(
            modelName: "model-missing",
            geometryDigest: "deadbeef",
            kvMode: "q8",
            lsaMode: "off",
            tokenCount: 1024,
            cacheFileName: "demo_model-missing_q8.qwcache",
            cacheFileBytes: 8192
        )
        let manifest = QWMemoryManifest(packName: "demo", rootPath: tempRoot.path, files: [], caches: [artExisting, artMissing])
        try manifest.save(to: tempRoot)
        return (existingURL, orphanURL)
    }

    func testDeleteExistingMissingAndUntrackedArtifactsOverHTTP() async throws {
        let fm = FileManager.default
        let tempRoot = fm.temporaryDirectory.appendingPathComponent("qwg_del_art_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tempRoot) }
        let (existingURL, orphanURL) = try seedTestWorkspace(at: tempRoot)

        let actor = QWEngineLifecycleActor(
            config: QWEngineLifecycleActor.Config(
                packPath: "/dummy/ModelA.qwp", modelName: "model-a", maxContext: 16384, kvMode: .q4, host: "127.0.0.1", port: 0
            ),
            logger: QWServerLogger(level: .none)
        )
        let server = QWHttpServer(
            actor: actor, host: "127.0.0.1", port: 0, logger: QWServerLogger(level: .none), allowedWorkspaceRoots: [tempRoot.path]
        )
        try server.start()
        defer { server.stop() }
        let port = try XCTUnwrap(server.listener?.port?.rawValue)
        let baseURL = URL(string: "http://127.0.0.1:\(port)")!

        // 1. Inspect lists existing, missing, and untracked `.qwcache` files.
        let (inspData, inspCode) = try await postJSON(baseURL: baseURL, path: "v1/memory/inspect", payload: ["path": tempRoot.path])
        XCTAssertEqual(inspCode, 200)
        let insp = try JSONDecoder().decode(QWMemoryInspectResponse.self, from: inspData)
        XCTAssertEqual(insp.availableArtifacts.count, 3)
        XCTAssertEqual(insp.availableArtifacts.first(where: { $0.artifact.cacheFileName == "demo_model-missing_q8.qwcache" })?.cacheFileExists, false)
        XCTAssertEqual(insp.availableArtifacts.first(where: { $0.artifact.cacheFileName == orphanURL.lastPathComponent })?.artifact.kvMode, "untracked")

        // 2. Delete missing entry (removes stale manifest entry cleanly).
        let (delMissData, delMissCode) = try await postJSON(
            baseURL: baseURL, path: "v1/memory/artifact/delete",
            payload: ["path": tempRoot.path, "cacheFileName": "demo_model-missing_q8.qwcache"]
        )
        XCTAssertEqual(delMissCode, 200)
        let delMiss = try JSONDecoder().decode(QWMemoryDeleteArtifactResponse.self, from: delMissData)
        XCTAssertTrue(delMiss.removedFromManifest)
        XCTAssertFalse(delMiss.deletedFile)
        XCTAssertEqual(delMiss.reclaimedBytes, 0)
        XCTAssertEqual(delMiss.inspect.availableArtifacts.count, 2)

        // 3. Delete existing tracked `.qwcache` file (deletes disk file + manifest entry).
        let (delExistData, delExistCode) = try await postJSON(
            baseURL: baseURL, path: "v1/memory/artifact/delete",
            payload: ["path": tempRoot.path, "cacheFileName": existingURL.lastPathComponent]
        )
        XCTAssertEqual(delExistCode, 200)
        let delExist = try JSONDecoder().decode(QWMemoryDeleteArtifactResponse.self, from: delExistData)
        XCTAssertTrue(delExist.removedFromManifest)
        XCTAssertTrue(delExist.deletedFile)
        XCTAssertEqual(delExist.reclaimedBytes, 4096)
        XCTAssertFalse(fm.fileExists(atPath: existingURL.path))
        XCTAssertEqual(delExist.inspect.availableArtifacts.map(\.artifact.cacheFileName), [orphanURL.lastPathComponent])

        // 4. Delete untracked `.qwcache` file from `.qwg/`.
        let (delOrphanData, delOrphanCode) = try await postJSON(
            baseURL: baseURL, path: "v1/memory/artifact/delete",
            payload: ["path": tempRoot.path, "cacheFileName": orphanURL.lastPathComponent]
        )
        XCTAssertEqual(delOrphanCode, 200)
        let delOrphan = try JSONDecoder().decode(QWMemoryDeleteArtifactResponse.self, from: delOrphanData)
        XCTAssertFalse(delOrphan.removedFromManifest)
        XCTAssertTrue(delOrphan.deletedFile)
        XCTAssertEqual(delOrphan.reclaimedBytes, 2048)
        XCTAssertFalse(fm.fileExists(atPath: orphanURL.path))
        XCTAssertTrue(delOrphan.inspect.availableArtifacts.isEmpty)
        XCTAssertEqual(delOrphan.inspect.status, "missing")

        // 5. Deleting an absent artifact not in manifest returns 404.
        let (_, notFoundCode) = try await postJSON(
            baseURL: baseURL, path: "v1/memory/artifact/delete",
            payload: ["path": tempRoot.path, "cacheFileName": "never_existed.qwcache"]
        )
        XCTAssertEqual(notFoundCode, 404)
    }

    func testDeleteArtifactRejectsTraversalSymlinkNonQwcacheAndWorkspaceEscape() async throws {
        let fm = FileManager.default
        let tempRoot = fm.temporaryDirectory.appendingPathComponent("qwg_del_sec_\(UUID().uuidString)", isDirectory: true)
        let outsideRoot = fm.temporaryDirectory.appendingPathComponent("qwg_del_out_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: QWMemoryManifest.qwgDirectoryURL(in: tempRoot), withIntermediateDirectories: true)
        try fm.createDirectory(at: outsideRoot, withIntermediateDirectories: true)
        defer {
            try? fm.removeItem(at: tempRoot)
            try? fm.removeItem(at: outsideRoot)
        }

        let victimFile = outsideRoot.appendingPathComponent("victim.txt")
        try "keep".write(to: victimFile, atomically: true, encoding: .utf8)
        let symlinkURL = QWMemoryManifest.qwgDirectoryURL(in: tempRoot).appendingPathComponent("escape.qwcache")
        try fm.createSymbolicLink(at: symlinkURL, withDestinationURL: victimFile)

        let actor = QWEngineLifecycleActor(
            config: QWEngineLifecycleActor.Config(
                packPath: "/dummy/ModelA.qwp", modelName: "model-a", maxContext: 16384, kvMode: .q4, host: "127.0.0.1", port: 0
            ),
            logger: QWServerLogger(level: .none)
        )
        let server = QWHttpServer(
            actor: actor, host: "127.0.0.1", port: 0, logger: QWServerLogger(level: .none), allowedWorkspaceRoots: [tempRoot.path]
        )
        try server.start()
        defer { server.stop() }
        let port = try XCTUnwrap(server.listener?.port?.rawValue)
        let baseURL = URL(string: "http://127.0.0.1:\(port)")!

        for badName in ["manifest.json", "../secret.qwcache", "sub/file.qwcache", "escape.qwcache", ""] {
            let (_, code) = try await postJSON(
                baseURL: baseURL, path: "v1/memory/artifact/delete",
                payload: ["path": tempRoot.path, "cacheFileName": badName]
            )
            XCTAssertEqual(code, 400, "Expected 400 for cacheFileName '\(badName)'")
        }
        XCTAssertTrue(fm.fileExists(atPath: victimFile.path), "Symlink target outside .qwg must remain untouched")

        let (_, forbiddenCode) = try await postJSON(
            baseURL: baseURL, path: "v1/memory/artifact/delete",
            payload: ["path": outsideRoot.path, "cacheFileName": "any.qwcache"]
        )
        XCTAssertEqual(forbiddenCode, 403)
    }

    func testDeleteActiveMountedArtifactUnmountsCleanly() async throws {
        let fm = FileManager.default
        let tempRoot = fm.temporaryDirectory.appendingPathComponent("qwg_del_mnt_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: QWMemoryManifest.qwgDirectoryURL(in: tempRoot), withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tempRoot) }

        let cacheURL = QWMemoryManifest.qwgDirectoryURL(in: tempRoot).appendingPathComponent("mounted_model_q4.qwcache")
        try Data(repeating: 0x55, count: 4096).write(to: cacheURL)
        let artifact = QWMemoryManifest.CacheArtifact(
            modelName: "model-a",
            geometryDigest: QWModelDescriptor.qwen38_27b.geometryDigestV2Hex,
            kvMode: "q4",
            lsaMode: "auto",
            tokenCount: 512,
            cacheFileName: cacheURL.lastPathComponent,
            cacheFileBytes: 4096
        )
        try QWMemoryManifest(packName: "demo", rootPath: tempRoot.path, files: [], caches: [artifact]).save(to: tempRoot)

        let (tok, tpl) = try makeTokenizerAndTemplate()
        let stubTokens = Array(repeating: 2, count: 512)
        let actor = QWEngineLifecycleActor(
            config: QWEngineLifecycleActor.Config(
                packPath: "/dummy/ModelA.qwp", modelName: "model-a", maxContext: 4096, kvMode: .f16, host: "127.0.0.1", port: 0
            ),
            logger: QWServerLogger(level: .none),
            load: { cfg, _, _ in
                QWEngineLifecycleActor.LoadedState(
                    modelBackend: Self.makeStubBackend(config: cfg, stubTokens: stubTokens, stubBytes: 4096),
                    tokenizer: tok,
                    chatTemplate: tpl
                )
            }
        )
        actor.configureAllowedWorkspaceRoots([tempRoot.path])

        let mounted = try await actor.mountMemoryPack(at: tempRoot.path)
        XCTAssertEqual(mounted.enforcedKVMode, "q4")
        XCTAssertNotNil(actor.getMountedMemoryPackInfo())

        let deleted = try await actor.deleteMemoryPackArtifact(at: tempRoot.path, cacheFileName: cacheURL.lastPathComponent)
        XCTAssertTrue(deleted.unmountedActive)
        XCTAssertTrue(deleted.deletedFile)
        XCTAssertTrue(deleted.removedFromManifest)
        XCTAssertNil(actor.getMountedMemoryPackInfo())
        XCTAssertEqual(actor.getConfig().kvMode, .f16)
        XCTAssertEqual(actor.getConfig().maxContext, 4096)
        XCTAssertFalse(fm.fileExists(atPath: cacheURL.path))
    }

    func testModalRendersDeleteButtonsForExistingMissingAndUntrackedArtifactsInJSContext() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let ctx = try XCTUnwrap(JSContext())
        var jsError: String?
        ctx.exceptionHandler = { _, exc in jsError = exc?.toString() ?? "unknown JS error" }
        ctx.evaluateScript("""
        var elements = {};
        function stubEl() {
          return { hidden: false, innerHTML: "", textContent: "", value: "", disabled: false,
            style: {}, setAttribute: function(){}, querySelectorAll: function(){ return []; } };
        }
        var document = {
          getElementById: function(id) { if (!elements[id]) elements[id] = stubEl(); return elements[id]; },
          addEventListener: function() {}
        };
        """)
        let stateJS = try String(contentsOf: root.appendingPathComponent("Sources/Apps/QWServer/Resources/js/state.js"), encoding: .utf8)
        ctx.evaluateScript(stateJS)
        XCTAssertNil(jsError)

        let payload = #"bad"'><img src=x>.qwcache"#
        ctx.setObject(payload, forKeyedSubscript: "xssFile" as NSString)
        let html = ctx.evaluateScript("""
        (() => {
          openMemoryPackModalWithInspection({
            status: "stale",
            rootPath: "/tmp/repo",
            availableArtifacts: [
              { cacheFileExists: true, matchesActiveModel: true, modelInstalled: true,
                artifact: { modelName: "model-a", kvMode: "q4", lsaMode: "auto", tokenCount: 100, cacheFileBytes: 1048576, cacheFileName: "a.qwcache" } },
              { cacheFileExists: false, matchesActiveModel: false, modelInstalled: false,
                artifact: { modelName: "model-missing", kvMode: "q8", lsaMode: "off", tokenCount: 50, cacheFileBytes: 2048, cacheFileName: "missing.qwcache" } },
              { cacheFileExists: true, matchesActiveModel: false, modelInstalled: false,
                artifact: { modelName: xssFile, kvMode: "untracked", lsaMode: "—", tokenCount: 0, cacheFileBytes: 4096, cacheFileName: xssFile } }
            ]
          });
          return elements["mempack-artifacts-list"].innerHTML;
        })()
        """)?.toString() ?? ""
        XCTAssertNil(jsError, "Modal JS error: \(jsError ?? "")")
        XCTAssertTrue(html.contains(#"data-mempack-delete-artifact="a.qwcache""#))
        XCTAssertTrue(html.contains(#"data-mempack-delete-artifact="missing.qwcache""#))
        XCTAssertTrue(html.contains("data-mempack-delete-artifact=\"bad&quot;&#39;&gt;&lt;img src=x&gt;.qwcache\""))
        XCTAssertTrue(html.contains("File missing"))
        XCTAssertTrue(html.contains("Untracked"))
        XCTAssertFalse(html.lowercased().contains("onclick="))
    }
}
