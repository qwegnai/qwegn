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
}
