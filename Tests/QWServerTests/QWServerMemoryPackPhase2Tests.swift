// QWServerMemoryPackPhase2Tests.swift — Regression tests for server tail <|memory_delta|>
// freeze across 3 turns, Vault v2 turn span + 1-hop AST recall, and mount lsaConfig enforcement.
import CryptoKit
import Foundation
import XCTest
@testable import QWServer
import QWCore
import QWEngine
import QWKV
import QWToken

final class QWServerMemoryPackPhase2Tests: XCTestCase {
    private func makeMinimalTokenizerAndTemplate() throws -> (QWTokenizer, QWChatTemplate) {
        var vocab: [String: Int] = ["<|im_start|>": 0, "<|im_end|>": 1]
        for b in 0..<256 {
            vocab[String(format: "<0x%02X>", b)] = 2 + b
        }
        let root: [String: Any] = [
            "version": "1.0",
            "pre_tokenizer": [
                "type": "Sequence",
                "pretokenizers": [
                    ["type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": false]
                ]
            ],
            "model": [
                "type": "BPE",
                "byte_fallback": true,
                "vocab": vocab,
                "merges": [] as [String]
            ],
            "added_tokens": [
                ["id": 0, "content": "<|im_start|>", "special": true],
                ["id": 1, "content": "<|im_end|>", "special": true]
            ]
        ]
        let tok = try QWTokenizer(json: try JSONSerialization.data(withJSONObject: root))
        let tpl = try QWChatTemplate(source: """
        {% for message in messages %}<|im_start|>{{ message.role }}
        {{ message.content }}<|im_end|>
        {% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
        {% endif %}
        """)
        return (tok, tpl)
    }

    private func sha256Hex(_ text: String) -> String {
        SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    func testThreeTurnLiveCortexDeltaPreservesPrefixAndSuppressesDuplicateDiffs() throws {
        QWMemoryVault.clearTurnRecallCaches()
        defer { QWMemoryVault.clearTurnRecallCaches() }

        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("qwg_delta3_\(UUID().uuidString)", isDirectory: true)
        let srcDir = root.appendingPathComponent("Sources", isDirectory: true)
        try fm.createDirectory(at: srcDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let origA = "public let versionTag = \"v1\"\n"
        let origB = "public let configFlag = false\n"
        let fileA = srcDir.appendingPathComponent("A.swift")
        let fileB = srcDir.appendingPathComponent("B.swift")
        try origA.write(to: fileA, atomically: true, encoding: .utf8)
        try origB.write(to: fileB, atomically: true, encoding: .utf8)

        let manifest = QWMemoryManifest(
            packName: "delta-repo",
            rootPath: root.path,
            files: [
                QWMemoryManifest.FileEntry(
                    relativePath: "Sources/A.swift", tier: 0, sha256: sha256Hex(origA),
                    mtimeEpochSec: 1, byteCount: origA.utf8.count, tokenOffset: 0, tokenCount: 16, inCortex: true
                ),
                QWMemoryManifest.FileEntry(
                    relativePath: "Sources/B.swift", tier: 0, sha256: sha256Hex(origB),
                    mtimeEpochSec: 1, byteCount: origB.utf8.count, tokenOffset: 16, tokenCount: 16, inCortex: true
                ),
            ]
        )
        let (tok, tpl) = try makeMinimalTokenizerAndTemplate()
        let cfg = QWEngineLifecycleActor.Config(
            packPath: "/dummy/Qwen3.8-27B-hq4g32.qwp", modelName: "test-model",
            maxContext: 32768, kvMode: .q4, host: "127.0.0.1", port: 0
        )

        // External disk edit to Cortex file A before Turn 1.
        try "public let versionTag = \"v2-external\"\n".write(to: fileA, atomically: true, encoding: .utf8)
        let req1 = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data("""
        {"model":"test-model","messages":[{"role":"user","content":"What is versionTag?"}]}
        """.utf8))
        let prep1 = try QWChatTurnPreparer.preparePrompt(
            request: req1, config: cfg, chatTemplate: tpl, tokenizer: tok,
            descriptor: .qwen38_27b, supportsTokenConstraints: false, memoryManifest: manifest
        )
        XCTAssertTrue(prep1.wire.contains("<|memory_delta|>"))
        XCTAssertTrue(prep1.wire.contains("v2-external"))

        // Turn 2 with no new edits: Turn 1 prefix MUST stay byte-identical and A must not be duplicated.
        let req2 = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data("""
        {"model":"test-model","messages":[
          {"role":"user","content":"What is versionTag?"},
          {"role":"assistant","content":"It is v2-external."},
          {"role":"user","content":"And configFlag?"}
        ]}
        """.utf8))
        let prep2 = try QWChatTurnPreparer.preparePrompt(
            request: req2, config: cfg, chatTemplate: tpl, tokenizer: tok,
            descriptor: .qwen38_27b, supportsTokenConstraints: false, memoryManifest: manifest
        )
        XCTAssertTrue(prep2.wire.hasPrefix(prep1.wire))
        XCTAssertEqual(prep2.wire.components(separatedBy: "<|memory_delta|>").count - 1, 1)

        // Turn 3 after external edit to Cortex file B: Turn 1 & Turn 2 prefixes remain identical, B delta appended.
        try "public let configFlag = true\n".write(to: fileB, atomically: true, encoding: .utf8)
        let req3 = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data("""
        {"model":"test-model","messages":[
          {"role":"user","content":"What is versionTag?"},
          {"role":"assistant","content":"It is v2-external."},
          {"role":"user","content":"And configFlag?"},
          {"role":"assistant","content":"It is false."},
          {"role":"user","content":"Check configFlag again."}
        ]}
        """.utf8))
        let prep3 = try QWChatTurnPreparer.preparePrompt(
            request: req3, config: cfg, chatTemplate: tpl, tokenizer: tok,
            descriptor: .qwen38_27b, supportsTokenConstraints: false, memoryManifest: manifest
        )
        XCTAssertTrue(prep3.wire.hasPrefix(prep2.wire))
        XCTAssertTrue(prep3.wire.contains("configFlag = true"))
        XCTAssertEqual(prep3.wire.components(separatedBy: "<|memory_delta|>").count - 1, 2)
    }

    func testVaultV2SurgicalSpanAndOneHopASTTurnRecall() throws {
        QWMemoryVault.clearTurnRecallCaches()
        defer { QWMemoryVault.clearTurnRecallCaches() }

        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("qwg_v2turn_\(UUID().uuidString)", isDirectory: true)
        let srcDir = root.appendingPathComponent("Sources", isDirectory: true)
        try fm.createDirectory(at: srcDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let helperCode = "public struct ConicalBoundMath {\n    public static func upperEnvelope(norm: Float, radius: Float) -> Float { norm * (1 + radius) }\n}\n"
        let callerCode = "public struct QSARouter {\n    public func selectBlocks() -> Float { ConicalBoundMath.upperEnvelope(norm: 1.0, radius: 0.2) }\n}\n"
        try helperCode.write(to: srcDir.appendingPathComponent("ConicalBoundMath.swift"), atomically: true, encoding: .utf8)
        try callerCode.write(to: srcDir.appendingPathComponent("QSARouter.swift"), atomically: true, encoding: .utf8)

        let entries = [
            QWMemoryManifest.FileEntry(
                relativePath: "Sources/ConicalBoundMath.swift", tier: 1, sha256: sha256Hex(helperCode),
                mtimeEpochSec: 1, byteCount: helperCode.utf8.count, tokenOffset: -1, tokenCount: 30,
                inCortex: false, symbols: ["ConicalBoundMath", "upperEnvelope"]
            ),
            QWMemoryManifest.FileEntry(
                relativePath: "Sources/QSARouter.swift", tier: 1, sha256: sha256Hex(callerCode),
                mtimeEpochSec: 1, byteCount: callerCode.utf8.count, tokenOffset: -1, tokenCount: 30,
                inCortex: false, symbols: ["QSARouter", "selectBlocks"]
            ),
        ]
        var manifest = QWMemoryManifest(packName: "v2-repo", rootPath: root.path, files: entries)
        let files = [("Sources/ConicalBoundMath.swift", helperCode), ("Sources/QSARouter.swift", callerCode)]
        let graph = QWMemorySymbolGraph.build(files: files)
        try graph.save(to: root)
        manifest.symbolGraphFile = "symbol_graph.json"
        let spanIdx = QWMemoryInvertedIndex.build(
            entries: entries, rootURL: root, contentsByPath: Dictionary(uniqueKeysWithValues: files)
        )
        try spanIdx.save(to: QWMemoryManifest.spanIndexURL(in: root))
        manifest.spanIndexFile = "span_index.qidx"

        let vaultSet = QWMountedVaultSet(packs: [
            QWMountedVaultSet.PackMount(rootURL: root, manifest: manifest, isPrimaryCortex: true)
        ])
        let res = QWMemoryVault.recallTurnContext(
            query: "How does QSARouter selectBlocks work?",
            manifest: manifest,
            vaultSet: vaultSet,
            maxFiles: 1
        )
        XCTAssertTrue(res.recallBlock.contains("[VAULT SPAN: Sources/QSARouter.swift#L"))
        XCTAssertTrue(res.recallBlock.contains("[AST 1-HOP SLICE: "))
        XCTAssertTrue(res.recallBlock.contains("ConicalBoundMath"))
    }

    func testMountMemoryPackEnforcesLSAConfigWhenKVAndContextAlreadyMatch() async throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("qwg_lsa_mount_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: QWMemoryManifest.qwgDirectoryURL(in: root), withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let cacheURL = QWMemoryManifest.qwgDirectoryURL(in: root).appendingPathComponent("pack_q4.qwcache")
        try Data("stub".utf8).write(to: cacheURL)
        let manifest = QWMemoryManifest(
            packName: "lsa-enforced",
            rootPath: root.path,
            clusterBlockTokens: 4096,
            files: [],
            caches: [
                QWMemoryManifest.CacheArtifact(
                    modelName: "test-model", geometryDigest: QWModelDescriptor.qwen38_27b.geometryDigestV2Hex,
                    kvMode: "q4", lsaMode: "auto", lsaSidecarDigest: nil, tokenCount: 2048,
                    cacheFileName: cacheURL.lastPathComponent, cacheFileBytes: 4
                )
            ]
        )
        try manifest.save(to: root)

        let cfg = QWEngineLifecycleActor.Config(
            packPath: "/dummy/test.qwp", modelName: "test-model",
            maxContext: 65536, kvMode: .q4, lsaConfig: QWLSAConfig(mode: .off),
            host: "127.0.0.1", port: 0
        )
        let (tok, tpl) = try makeMinimalTokenizerAndTemplate()
        let stubTokens = Array(repeating: 6, count: 2048)
        let actor = QWEngineLifecycleActor(
            config: cfg,
            logger: QWServerLogger(level: .none),
            load: { loadedCfg, _, _ in
                let backend = StubModelBackend(
                    config: loadedCfg,
                    onMountPrefixCache: { _ in (stubTokens, 4096) }
                )
                return QWEngineLifecycleActor.LoadedState(
                    modelBackend: backend, tokenizer: tok, chatTemplate: tpl
                )
            }
        )
        actor.configureAllowedWorkspaceRoots([root.path])
        _ = try await actor.mountMemoryPack(at: root.path, waitForInFlight: false)
        XCTAssertEqual(actor.getConfig().lsaConfig.mode, .auto)
        XCTAssertEqual(actor.getConfig().lsaConfig.clusterBlock, 4096)

        await actor.unmountMemoryPack()
        XCTAssertEqual(actor.getConfig().lsaConfig.mode, .off)
    }

    func testMidSessionMemoryPackMountDoesNotRetroactivelyRecallHistoricalTurns() throws {
        QWMemoryVault.clearTurnRecallCaches()
        defer { QWMemoryVault.clearTurnRecallCaches() }

        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("qwg_midmount_\(UUID().uuidString)", isDirectory: true)
        let srcDir = root.appendingPathComponent("Sources", isDirectory: true)
        try fm.createDirectory(at: srcDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        var entries: [QWMemoryManifest.FileEntry] = []
        var files: [(String, String)] = []
        for idx in 0..<20 {
            let rel = "Sources/VaultMod\(idx).swift"
            let body = "public struct VaultMod\(idx) {\n"
                + String(repeating: "    public let field\(idx) = \"scheduler cache telemetry\"\n", count: 35)
                + "}\n"
            try body.write(to: root.appendingPathComponent(rel), atomically: true, encoding: .utf8)
            files.append((rel, body))
            entries.append(QWMemoryManifest.FileEntry(
                relativePath: rel, tier: 1, sha256: sha256Hex(body),
                mtimeEpochSec: 1, byteCount: body.utf8.count, tokenOffset: -1, tokenCount: 400,
                inCortex: false, symbols: ["VaultMod\(idx)", "field\(idx)"]
            ))
        }

        let semIndex = QWMemorySemanticIndex.build(entries: entries, rootPath: root.path)
        var manifest = QWMemoryManifest(
            packName: "midmount-repo", rootPath: root.path, files: entries, semanticIndex: semIndex
        )
        let graph = QWMemorySymbolGraph.build(files: files)
        try graph.save(to: root)
        manifest.symbolGraphFile = "symbol_graph.json"
        let spanIdx = QWMemoryInvertedIndex.build(
            entries: entries, rootURL: root, contentsByPath: Dictionary(uniqueKeysWithValues: files)
        )
        try spanIdx.save(to: QWMemoryManifest.spanIndexURL(in: root))
        manifest.spanIndexFile = "span_index.qidx"
        QWMemoryVault.clearTurnRecallCaches()

        var messages: [[String: Any]] = []
        for turn in 0..<10 {
            messages.append(["role": "user", "content": "Check scheduler cache telemetry step \(turn)"])
            messages.append([
                "role": "assistant",
                "content": "Inspecting module \(turn)",
                "tool_calls": [[
                    "id": "call_\(turn)",
                    "type": "function",
                    "function": ["name": "terminal", "arguments": "{\"command\":\"echo ok\"}"]
                ]]
            ])
            messages.append(["role": "tool", "tool_call_id": "call_\(turn)", "content": "ok \(turn)"])
        }
        messages.append(["role": "user", "content": "Continue."])
        let payload = try JSONSerialization.data(withJSONObject: ["model": "test-model", "messages": messages])
        let req = try JSONDecoder().decode(ChatCompletionRequest.self, from: payload)
        let (tok, tpl) = try makeMinimalTokenizerAndTemplate()
        let cfg = QWEngineLifecycleActor.Config(
            packPath: "/dummy/test.qwp", modelName: "test-model",
            maxContext: 131072, kvMode: .q4, host: "127.0.0.1", port: 0
        )

        let prepared = try QWChatTurnPreparer.preparePrompt(
            request: req, config: cfg, chatTemplate: tpl, tokenizer: tok,
            descriptor: .qwen38_27b, supportsTokenConstraints: false, memoryManifest: manifest
        )
        XCTAssertFalse(prepared.wire.contains("[VAULT FILE:"))
        let historical = prepared.messages.dropLast()
        for msg in historical {
            if case .string(let text) = msg.get("content") {
                XCTAssertFalse(text.contains("<|memory_vault_recall|>"))
                XCTAssertFalse(text.contains("[VAULT FILE:"))
            }
        }
        XCTAssertLessThan(prepared.wire.utf8.count, 16_384)
    }

    func testMultiTurnConversationCapsCumulativeVaultRecallAndPreservesPrefix() throws {
        QWMemoryVault.clearTurnRecallCaches()
        defer { QWMemoryVault.clearTurnRecallCaches() }

        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("qwg_cap_\(UUID().uuidString)", isDirectory: true)
        let srcDir = root.appendingPathComponent("Sources", isDirectory: true)
        try fm.createDirectory(at: srcDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        var entries: [QWMemoryManifest.FileEntry] = []
        let line = String(repeating: "a", count: 60) + "\n"
        let filler = String(repeating: line, count: 260)
        for idx in 1...8 {
            let rel = "Sources/VaultCap\(idx).swift"
            let body = "public struct VaultCap\(idx) { public func runCap\(idx)() {} }\n" + filler
            try body.write(to: root.appendingPathComponent(rel), atomically: true, encoding: .utf8)
            entries.append(QWMemoryManifest.FileEntry(
                relativePath: rel, tier: 1, sha256: sha256Hex(body),
                mtimeEpochSec: 1, byteCount: body.utf8.count, tokenOffset: -1, tokenCount: 4_000,
                inCortex: false, symbols: ["VaultCap\(idx)", "runCap\(idx)"]
            ))
        }
        let manifest = QWMemoryManifest(packName: "cap-repo", rootPath: root.path, files: entries)
        let (tok, tpl) = try makeMinimalTokenizerAndTemplate()
        let cfg = QWEngineLifecycleActor.Config(
            packPath: "/dummy/test.qwp", modelName: "test-model",
            maxContext: 131072, kvMode: .q4, host: "127.0.0.1", port: 0
        )

        var history: [[String: Any]] = []
        var prevWire = ""
        var recallCounts: [Int] = []
        for idx in 1...6 {
            history.append(["role": "user", "content": "Explain runCap\(idx) in VaultCap\(idx).swift"])
            let payload = try JSONSerialization.data(withJSONObject: ["model": "test-model", "messages": history])
            let req = try JSONDecoder().decode(ChatCompletionRequest.self, from: payload)
            let prep = try QWChatTurnPreparer.preparePrompt(
                request: req, config: cfg, chatTemplate: tpl, tokenizer: tok,
                descriptor: .qwen38_27b, supportsTokenConstraints: false, memoryManifest: manifest
            )
            if !prevWire.isEmpty {
                XCTAssertTrue(prep.wire.hasPrefix(prevWire))
            }
            prevWire = prep.wire
            recallCounts.append(prep.wire.components(separatedBy: "<|memory_vault_recall|>").count - 1)
            history.append(["role": "assistant", "content": "Done \(idx)."])
        }
        XCTAssertGreaterThanOrEqual(recallCounts.first ?? 0, 1)
        XCTAssertLessThan(recallCounts.last ?? 0, 6)
        XCTAssertEqual(recallCounts[4], recallCounts[5])
    }

    func testFreshConversationSeesInPlaceCortexEditAfterIdenticalFirstPrompt() throws {
        QWMemoryVault.clearTurnRecallCaches()
        defer { QWMemoryVault.clearTurnRecallCaches() }

        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("qwg_fresh_delta_\(UUID().uuidString)", isDirectory: true)
        let srcDir = root.appendingPathComponent("Sources", isDirectory: true)
        try fm.createDirectory(at: srcDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let origA = "public let versionTag = \"v1\"\n"
        let fileA = srcDir.appendingPathComponent("A.swift")
        try origA.write(to: fileA, atomically: true, encoding: .utf8)
        let manifest = QWMemoryManifest(
            packName: "fresh-delta",
            rootPath: root.path,
            files: [
                QWMemoryManifest.FileEntry(
                    relativePath: "Sources/A.swift", tier: 0, sha256: sha256Hex(origA),
                    mtimeEpochSec: 1, byteCount: origA.utf8.count, tokenOffset: 0, tokenCount: 16, inCortex: true
                ),
            ]
        )
        let (tok, tpl) = try makeMinimalTokenizerAndTemplate()
        let cfg = QWEngineLifecycleActor.Config(
            packPath: "/dummy/test.qwp", modelName: "test-model",
            maxContext: 32768, kvMode: .q4, host: "127.0.0.1", port: 0
        )
        let firstMsg: [[String: Any]] = [["role": "user", "content": "What is versionTag?"]]
        let req1 = try JSONDecoder().decode(ChatCompletionRequest.self, from: JSONSerialization.data(withJSONObject: ["model": "test-model", "messages": firstMsg]))

        try "public let versionTag = \"v2\"\n".write(to: fileA, atomically: true, encoding: .utf8)
        let prep1 = try QWChatTurnPreparer.preparePrompt(
            request: req1, config: cfg, chatTemplate: tpl, tokenizer: tok,
            descriptor: .qwen38_27b, supportsTokenConstraints: false, memoryManifest: manifest
        )
        XCTAssertTrue(prep1.wire.contains("versionTag = \"v2\""))

        // New conversation with identical first prompt after another in-place edit MUST see v3, not stale v2.
        try "public let versionTag = \"v3\"\n".write(to: fileA, atomically: true, encoding: .utf8)
        let prep2 = try QWChatTurnPreparer.preparePrompt(
            request: req1, config: cfg, chatTemplate: tpl, tokenizer: tok,
            descriptor: .qwen38_27b, supportsTokenConstraints: false, memoryManifest: manifest
        )
        XCTAssertTrue(prep2.wire.contains("versionTag = \"v3\""))
        XCTAssertFalse(prep2.wire.contains("versionTag = \"v2\""))

        // Turn 2 of conversation 2 MUST freeze Turn 1's v3 prefix and append v4.
        try "public let versionTag = \"v4\"\n".write(to: fileA, atomically: true, encoding: .utf8)
        let conv2Turn2: [[String: Any]] = firstMsg + [
            ["role": "assistant", "content": "It is v3."],
            ["role": "user", "content": "Check again."],
        ]
        let req3 = try JSONDecoder().decode(ChatCompletionRequest.self, from: JSONSerialization.data(withJSONObject: ["model": "test-model", "messages": conv2Turn2]))
        let prep3 = try QWChatTurnPreparer.preparePrompt(
            request: req3, config: cfg, chatTemplate: tpl, tokenizer: tok,
            descriptor: .qwen38_27b, supportsTokenConstraints: false, memoryManifest: manifest
        )
        XCTAssertTrue(prep3.wire.hasPrefix(prep2.wire))
        XCTAssertTrue(prep3.wire.contains("versionTag = \"v4\""))
    }

    func testIncrementalVaultRefreshUpdatesActiveTurnWhilePreservingHistoricalPrefix() throws {
        QWMemoryVault.clearTurnRecallCaches()
        defer { QWMemoryVault.clearTurnRecallCaches() }

        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("qwg_incr_chat_\(UUID().uuidString)", isDirectory: true)
        let srcDir = root.appendingPathComponent("Sources", isDirectory: true)
        try fm.createDirectory(at: srcDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let oldCode = "public struct OldModule { public func oldUniqueToken() -> Int { 1 } }\n"
        let oldURL = srcDir.appendingPathComponent("OldModule.swift")
        try oldCode.write(to: oldURL, atomically: true, encoding: .utf8)
        let entries = [
            QWMemoryManifest.FileEntry(
                relativePath: "Sources/OldModule.swift", tier: 1, sha256: sha256Hex(oldCode),
                mtimeEpochSec: 1, byteCount: oldCode.utf8.count, tokenOffset: -1, tokenCount: 24,
                inCortex: false, symbols: ["OldModule", "oldUniqueToken"]
            ),
        ]
        var manifest = QWMemoryManifest(packName: "incr-chat", rootPath: root.path, files: entries)
        let graph = QWMemorySymbolGraph.build(files: [("Sources/OldModule.swift", oldCode)])
        try graph.save(to: root)
        manifest.symbolGraphFile = "symbol_graph.json"
        let spanIdx = QWMemoryInvertedIndex.build(
            entries: entries, rootURL: root, contentsByPath: ["Sources/OldModule.swift": oldCode]
        )
        try spanIdx.save(to: QWMemoryManifest.spanIndexURL(in: root))
        manifest.spanIndexFile = "span_index.qidx"

        let mount = QWMountedVaultSet.PackMount(
            rootURL: root, manifest: manifest, isPrimaryCortex: true,
            symbolGraph: graph, spanIndex: spanIdx
        )
        var tracker = QWMemoryIncrementalTracker(rootURL: root, manifest: manifest)
        let (tok, tpl) = try makeMinimalTokenizerAndTemplate()
        let cfg = QWEngineLifecycleActor.Config(
            packPath: "/dummy/test.qwp", modelName: "test-model",
            maxContext: 32768, kvMode: .q4, host: "127.0.0.1", port: 0
        )

        let msg1: [[String: Any]] = [["role": "user", "content": "Explain oldUniqueToken in OldModule.swift"]]
        let req1 = try JSONDecoder().decode(ChatCompletionRequest.self, from: JSONSerialization.data(withJSONObject: ["model": "test-model", "messages": msg1]))
        let prep1 = try QWChatTurnPreparer.preparePrompt(
            request: req1, config: cfg, chatTemplate: tpl, tokenizer: tok,
            descriptor: .qwen38_27b, supportsTokenConstraints: false,
            memoryManifest: mount.manifest, mountedVaultSet: QWMountedVaultSet(packs: [mount])
        )
        XCTAssertTrue(prep1.wire.contains("oldUniqueToken"))

        let newCode = "public struct NewModule { public func newUniqueToken() -> Int { 2 } }\n"
        try newCode.write(to: srcDir.appendingPathComponent("NewModule.swift"), atomically: true, encoding: .utf8)
        try "public struct OldModule { public func editedUniqueToken() -> Int { 3 } }\n".write(to: oldURL, atomically: true, encoding: .utf8)
        let refreshed = try XCTUnwrap(tracker.refreshIfNeeded(
            mount: mount,
            nowUptimeNs: tracker.lastCheckedUptimeNs + QWMemoryIncrementalTracker.debounceNanoseconds + 1_000
        ))
        XCTAssertEqual(refreshed.cacheIdentityStamp, mount.cacheIdentityStamp)

        let msg2 = msg1 + [
            ["role": "assistant", "content": "oldUniqueToken returns 1."],
            ["role": "user", "content": "Explain newUniqueToken in NewModule.swift"],
        ]
        let req2 = try JSONDecoder().decode(ChatCompletionRequest.self, from: JSONSerialization.data(withJSONObject: ["model": "test-model", "messages": msg2]))
        let prep2 = try QWChatTurnPreparer.preparePrompt(
            request: req2, config: cfg, chatTemplate: tpl, tokenizer: tok,
            descriptor: .qwen38_27b, supportsTokenConstraints: false,
            memoryManifest: refreshed.manifest, mountedVaultSet: QWMountedVaultSet(packs: [refreshed])
        )
        XCTAssertTrue(prep2.wire.hasPrefix(prep1.wire))
        XCTAssertTrue(prep2.wire.contains("[VAULT SPAN: Sources/NewModule.swift#L"))
        XCTAssertTrue(prep2.wire.contains("newUniqueToken"))
    }

    func testTurnRecallCacheEvictsLeastRecentlyUsedNotFIFO() throws {
        QWMemoryVault.clearTurnRecallCaches()
        defer { QWMemoryVault.clearTurnRecallCaches() }

        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("qwg_lru_\(UUID().uuidString)", isDirectory: true)
        let srcDir = root.appendingPathComponent("Sources", isDirectory: true)
        try fm.createDirectory(at: srcDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let origA = "public let lruTag = \"v1\"\n"
        let fileA = srcDir.appendingPathComponent("A.swift")
        try origA.write(to: fileA, atomically: true, encoding: .utf8)
        let manifest = QWMemoryManifest(
            packName: "lru-repo",
            rootPath: root.path,
            files: [
                QWMemoryManifest.FileEntry(
                    relativePath: "Sources/A.swift", tier: 0, sha256: sha256Hex(origA),
                    mtimeEpochSec: 1, byteCount: origA.utf8.count, tokenOffset: 0, tokenCount: 16, inCortex: true
                ),
            ]
        )
        try "public let lruTag = \"v2\"\n".write(to: fileA, atomically: true, encoding: .utf8)

        let k0 = QWMemoryVault.resolveTurnTailDelta(manifest: manifest, turnKey: "k_0", isHistorical: false)
        let k1 = QWMemoryVault.resolveTurnTailDelta(manifest: manifest, turnKey: "k_1", isHistorical: false)
        XCTAssertFalse(k0.deltaBlock.isEmpty)
        XCTAssertFalse(k1.deltaBlock.isEmpty)

        for i in 2..<1_024 {
            _ = QWMemoryVault.resolveTurnTailDelta(
                manifest: manifest, turnKey: "k_\(i)", excludingPaths: ["Sources/A.swift"], isHistorical: false
            )
        }
        // Promote k_0 to MRU tail via a historical hit before triggering eviction.
        let promoted = QWMemoryVault.resolveTurnTailDelta(manifest: manifest, turnKey: "k_0", isHistorical: true)
        XCTAssertEqual(promoted.deltaBlock, k0.deltaBlock)

        _ = QWMemoryVault.resolveTurnTailDelta(
            manifest: manifest, turnKey: "k_1024", excludingPaths: ["Sources/A.swift"], isHistorical: false
        )
        let afterEvict0 = QWMemoryVault.resolveTurnTailDelta(manifest: manifest, turnKey: "k_0", isHistorical: true)
        let afterEvict1 = QWMemoryVault.resolveTurnTailDelta(manifest: manifest, turnKey: "k_1", isHistorical: true)
        XCTAssertEqual(afterEvict0.deltaBlock, k0.deltaBlock)
        XCTAssertTrue(afterEvict1.deltaBlock.isEmpty)
    }
}
