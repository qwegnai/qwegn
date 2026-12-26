// QWChatMetadataTests.swift — Tests for Chat-to-Engine request metadata schema,
// prefix cache bypass/salting, .qwcache per-turn routing, Request Ledger, and WebUI helpers.

import Foundation
import JavaScriptCore
import QWCore
@testable import QWEngine
import QWHAL
import QWKV
import QWToken
import QWVision
import XCTest
@testable import QWServer

final class QWChatMetadataTests: XCTestCase {
    private func makeMetadataBackend(
        config: QWEngineLifecycleActor.Config, stubTokens: [Int], stubBytes: Int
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
            },
            onGenerate: { request, cfg, _, _ in
                QWModelCompletionMetrics(
                    tokens: [1], prefillSec: 0.01, decodeSec: 0.01, firstTokenSec: 0.01,
                    activeContextCapacity: cfg.maxContext,
                    cacheHitTokens: request.usePrefixCache ? stubTokens.count : 0,
                    cacheTier: request.usePrefixCache ? "warm_ram" : nil,
                    cacheActive: request.usePrefixCache,
                    warmCacheBytes: stubBytes, ssdCacheBytes: 0
                )
            }
        )
        box.set(backend)
        return backend
    }
    override func tearDown() {
        QWTelemetryRegistry.shared.reset()
        let reg = QWEngineTelemetryRegistry.shared
        reg.resetToIdle()
        reg.lock.withLock {
            reg.tokensInTotal = 0
            reg.tokensOutTotal = 0
            reg.lastPrefillTokPerSec = 0
            reg.lastDecodeTokPerSec = 0
            reg.lastPrefillSampledAt = nil
            reg.lastDecodeSampledAt = nil
            reg.ema1mPrefillTokPerSec = 0
            reg.ema1mDecodeTokPerSec = 0
            reg.totalPrefillComputedTokens = 0
            reg.totalPrefillSeconds = 0
            reg.totalDecodeTokens = 0
            reg.totalDecodeSeconds = 0
            reg.lastTurnSampledAt = nil
            reg.lastTtftMs = 0
            reg.totalTtftMs = 0
            reg.totalRequestsWithTtft = 0
            reg.lastTtftSampledAt = nil
            reg.contextTokensActive = nil
            reg.contextSampledAt = nil
        }
        QWRequestRecordStore.shared.clear()
        super.tearDown()
    }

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
        let vocabData = try JSONSerialization.data(withJSONObject: root)
        let tok = try QWTokenizer(json: vocabData)
        let tpl = try QWChatTemplate(
            source: "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n"
        )
        return (tok, tpl)
    }

    func testSchemaDecodesCoercesAndValidatesMetadata() throws {
        let json = """
        {
          "model": "qwegn",
          "messages": [{"role": "user", "content": "hi"}],
          "user": "alice_01",
          "session_id": "sess-99",
          "prompt_cache_key": "cache-primary",
          "cache_salt": "salt-override",
          "cache_prompt": false,
          "store": false,
          "metadata": {
            "use_memory_pack": false,
            "attempt": 3,
            "weight": 0.75,
            "workspace_path": "/tmp/qwg-ws",
            "preset_id": "coding-agent",
            "exact_speculation": true
          }
        }
        """
        var req = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(json.utf8))
        req.httpHeaders = ["x-request-id": "req-hdr-123", "x-session-id": "sess-hdr"]
        try req.validateMetadata()

        XCTAssertEqual(req.effectiveRequestId, "req-hdr-123")
        XCTAssertEqual(req.effectiveSessionId, "sess-99")
        XCTAssertEqual(req.effectiveUser, "alice_01")
        XCTAssertEqual(req.effectivePresetId, "coding-agent")
        XCTAssertFalse(req.effectiveCachePrompt)
        XCTAssertEqual(req.effectiveCacheSalt, "salt-override")
        XCTAssertFalse(req.effectiveUseMemoryPack)
        XCTAssertEqual(req.effectiveWorkspacePath, "/tmp/qwg-ws")
        XCTAssertFalse(req.effectiveStore)
        XCTAssertTrue(req.effectiveExactSpeculation)
        XCTAssertEqual(req.metadataValue(for: "attempt"), "3")
        XCTAssertEqual(req.metadataValue(for: "weight"), "0.75")

        let headerFallbackJSON = """
        {
          "messages": [{"role": "user", "content": "hi"}],
          "prompt_cache_key": "pk-1"
        }
        """
        var fallback = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(headerFallbackJSON.utf8))
        fallback.httpHeaders = ["x-session-id": "hdr-session-7"]
        XCTAssertEqual(fallback.effectiveSessionId, "hdr-session-7")
        XCTAssertEqual(fallback.effectiveCacheSalt, "pk-1")
        XCTAssertTrue(fallback.effectiveCachePrompt)
        XCTAssertTrue(fallback.effectiveStore)
        XCTAssertTrue(fallback.effectiveUseMemoryPack)
        XCTAssertFalse(fallback.effectiveExactSpeculation)

        // Nested metadata values are rejected at decode time.
        let nestedJSON = """
        {"messages":[{"role":"user","content":"x"}],"metadata":{"bad":[1,2]}}
        """
        XCTAssertThrowsError(try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(nestedJSON.utf8)))

        // Bounds checks (>16 keys, key >64, value >512).
        let manyKeys = (0..<17).map { "\"k\($0)\":\"v\"" }.joined(separator: ",")
        let tooManyReq = try JSONDecoder().decode(
            ChatCompletionRequest.self,
            from: Data("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"metadata\":{\(manyKeys)}}".utf8)
        )
        XCTAssertThrowsError(try tooManyReq.validateMetadata())

        let longKey = String(repeating: "k", count: 65)
        let longKeyReq = try JSONDecoder().decode(
            ChatCompletionRequest.self,
            from: Data("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"metadata\":{\"\(longKey)\":\"v\"}}".utf8)
        )
        XCTAssertThrowsError(try longKeyReq.validateMetadata())

        let longVal = String(repeating: "v", count: 513)
        let longValReq = try JSONDecoder().decode(
            ChatCompletionRequest.self,
            from: Data("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"metadata\":{\"ok\":\"\(longVal)\"}}".utf8)
        )
        XCTAssertThrowsError(try longValReq.validateMetadata())
    }

    func testActorRoutesCacheSaltMemoryPackBypassExactSpecAndLedger() async throws {
        let fm = FileManager.default
        let tempRoot = fm.temporaryDirectory.appendingPathComponent("qwg_meta_repo_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tempRoot) }

        let qwgDir = QWMemoryManifest.qwgDirectoryURL(in: tempRoot)
        try fm.createDirectory(at: qwgDir, withIntermediateDirectories: true)
        let cacheFile = qwgDir.appendingPathComponent("meta_test_q4.qwcache")
        try Data([0x51, 0x57, 0x43, 0x48]).write(to: cacheFile)

        let artifact = QWMemoryManifest.CacheArtifact(
            modelName: "test-model",
            geometryDigest: QWModelDescriptor.qwen38_27b.geometryDigestV2Hex,
            kvMode: "q4",
            lsaMode: "auto",
            tokenCount: 512,
            cacheFileName: cacheFile.lastPathComponent,
            cacheFileBytes: 1_048_576
        )
        let manifest = QWMemoryManifest(packName: "meta-repo", rootPath: tempRoot.path, files: [], caches: [artifact])
        try manifest.save(to: tempRoot)

        let (tok, tpl) = try makeMinimalTokenizerAndTemplate()
        let stubTokens = Array(repeating: 4, count: 512)
        let config = QWEngineLifecycleActor.Config(
            packPath: "/dummy/Qwen3.8-27B-hq4g32.qwp",
            modelName: "test-model",
            maxContext: 4096,
            kvMode: .f16,
            host: "127.0.0.1",
            port: 0
        )
        let backend = makeMetadataBackend(config: config, stubTokens: stubTokens, stubBytes: 1_048_576)
        let actor = QWEngineLifecycleActor(
            config: config,
            logger: QWServerLogger(level: .none),
            load: { _, _, _ in
                QWEngineLifecycleActor.LoadedState(modelBackend: backend, tokenizer: tok, chatTemplate: tpl)
            }
        )
        actor.configureAllowedWorkspaceRoots([tempRoot.path])

        let req1Id = "meta-req-1-\(UUID().uuidString.prefix(8))"
        let req1JSON = """
        {
          "messages": [{"role": "user", "content": "Hello workspace"}],
          "max_tokens": 1,
          "session_id": "sess-meta-1",
          "prompt_cache_key": "ns-alpha",
          "store": true,
          "metadata": {
            "workspace_path": "\(tempRoot.path)",
            "preset_id": "coding-agent",
            "exact_speculation": "true"
          }
        }
        """
        var req1 = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(req1JSON.utf8))
        req1.httpHeaders = ["x-request-id": req1Id]
        _ = try await actor.handleChatCompletion(request: req1)

        XCTAssertEqual(actor.getMountedMemoryPackInfo()?.packName, "meta-repo")
        let cap1 = try XCTUnwrap(backend.capturedRequests.last)
        XCTAssertTrue(cap1.usePrefixCache)
        XCTAssertEqual(cap1.cacheSalt, "ns-alpha")
        XCTAssertTrue(cap1.exactSpeculation)
        XCTAssertGreaterThan(cap1.promptTokens.count, 512)

        let rec1 = try XCTUnwrap(QWRequestRecordStore.shared.recent(100).first { $0.id == req1Id })
        XCTAssertEqual(rec1.config["cacheKey"], "ns-alpha")
        XCTAssertEqual(rec1.config["preset"], "coding-agent")
        XCTAssertEqual(rec1.config["sessionId"], "sess-meta-1")
        XCTAssertEqual(rec1.config["memPack"], "mounted")
        XCTAssertEqual(rec1.config["exactSpec"], "on")
        XCTAssertEqual(rec1.config["cachePrompt"], "on")

        // Second turn disables cache_prompt, store, and per-turn use_memory_pack.
        let req2Id = "meta-req-2-\(UUID().uuidString.prefix(8))"
        let req2JSON = """
        {
          "messages": [{"role": "user", "content": "Stateless turn"}],
          "max_tokens": 1,
          "cache_prompt": false,
          "store": false,
          "metadata": {
            "use_memory_pack": "false"
          }
        }
        """
        var req2 = try JSONDecoder().decode(ChatCompletionRequest.self, from: Data(req2JSON.utf8))
        req2.httpHeaders = ["x-request-id": req2Id]
        _ = try await actor.handleChatCompletion(request: req2)

        XCTAssertEqual(actor.getMountedMemoryPackInfo()?.packName, "meta-repo")
        let cap2 = try XCTUnwrap(backend.capturedRequests.last)
        XCTAssertFalse(cap2.usePrefixCache)
        XCTAssertNil(cap2.retainPrefixLength)
        XCTAssertLessThan(cap2.promptTokens.count, 512)
        XCTAssertFalse(QWRequestRecordStore.shared.recent(100).contains { $0.id == req2Id })
    }

    func testWirePrefixCacheSaltIsolationAndCachePromptBypass() async throws {
        let (tok, _) = try makeMinimalTokenizerAndTemplate()
        let actor = QWEngineLifecycleActor(
            config: QWEngineLifecycleActor.Config(packPath: "/dummy/model.qwp", modelName: "test", host: "127.0.0.1", port: 0),
            logger: QWServerLogger(level: .none)
        )
        let wireA = "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi A<|im_end|>\n<|im_start|>assistant\n"
        let wireB = "<|im_start|>system\nYou are strict.<|im_end|>\n<|im_start|>user\nHi B<|im_end|>\n<|im_start|>assistant\n"

        let firstA = try actor.encodeWireIncrementallyWithSystemPrefix(
            wire: wireA, tokenizer: tok, packPath: "/dummy/model.qwp", cachePrompt: true, cacheSalt: "tenant-a"
        )
        let secondA = try actor.encodeWireIncrementallyWithSystemPrefix(
            wire: wireA + " follow-up", tokenizer: tok, packPath: "/dummy/model.qwp", cachePrompt: true, cacheSalt: "tenant-a"
        )
        let firstB = try actor.encodeWireIncrementallyWithSystemPrefix(
            wire: wireB, tokenizer: tok, packPath: "/dummy/model.qwp", cachePrompt: true, cacheSalt: "tenant-b"
        )
        XCTAssertNotNil(firstA.systemPrefixTokenCount)
        XCTAssertEqual(firstA.systemPrefixTokenCount, secondA.systemPrefixTokenCount)
        XCTAssertTrue(secondA.tokens.starts(with: firstA.tokens.dropLast()))
        XCTAssertNotNil(firstB.systemPrefixTokenCount)
        XCTAssertNotEqual(firstA.tokens, firstB.tokens)

        let bypassResult = try actor.encodeWireIncrementallyWithSystemPrefix(
            wire: wireA + " stateless", tokenizer: tok, packPath: "/dummy/model.qwp", cachePrompt: false, cacheSalt: "tenant-c"
        )
        XCTAssertNil(bypassResult.systemPrefixTokenCount)
        XCTAssertNil(bypassResult.penultimateTurnTokenCount)
    }

    func testMultiTurnPenultimateBoundaryExtractionAndPolicySelection() async throws {
        let (tok, _) = try makeMinimalTokenizerAndTemplate()
        let actor = QWEngineLifecycleActor(
            config: QWEngineLifecycleActor.Config(packPath: "/dummy/model.qwp", modelName: "test", host: "127.0.0.1", port: 0),
            logger: QWServerLogger(level: .none)
        )
        let baseHistory = "<|im_start|>system\nYou are helpful.<|im_end|>\n"
            + "<|im_start|>user\nLarge shared context block.<|im_end|>\n"
            + "<|im_start|>assistant\nAcknowledged.<|im_end|>\n"
        let turn2A = baseHistory + "<|im_start|>user\nQuestion A<|im_end|>\n<|im_start|>assistant\n"
        let turn2B = baseHistory + "<|im_start|>user\nQuestion B<|im_end|>\n<|im_start|>assistant\n"
        let turn3 = baseHistory + "<|im_start|>user\nQuestion A<|im_end|>\n<|im_start|>assistant\nAnswer A<|im_end|>\n<|im_start|>user\nQuestion C<|im_end|>\n<|im_start|>assistant\n"

        let enc2A = try actor.encodeWireIncrementallyWithSystemPrefix(wire: turn2A, tokenizer: tok, packPath: "/dummy/m.qwp")
        XCTAssertEqual(enc2A.tokens, try tok.encode(turn2A))
        XCTAssertEqual(enc2A.penultimateTurnTokenCount, try tok.encode(baseHistory).count)

        let enc2AExact = try actor.encodeWireIncrementallyWithSystemPrefix(wire: turn2A, tokenizer: tok, packPath: "/dummy/m.qwp")
        XCTAssertEqual(enc2AExact.penultimateTurnTokenCount, enc2A.penultimateTurnTokenCount)

        let enc2B = try actor.encodeWireIncrementallyWithSystemPrefix(wire: turn2B, tokenizer: tok, packPath: "/dummy/m.qwp")
        XCTAssertEqual(enc2B.tokens, try tok.encode(turn2B))
        XCTAssertEqual(enc2B.penultimateTurnTokenCount, enc2A.penultimateTurnTokenCount)

        let enc3 = try actor.encodeWireIncrementallyWithSystemPrefix(wire: turn3, tokenizer: tok, packPath: "/dummy/m.qwp")
        XCTAssertEqual(enc3.tokens, try tok.encode(turn3))
        let base3 = baseHistory + "<|im_start|>user\nQuestion A<|im_end|>\n<|im_start|>assistant\nAnswer A<|im_end|>\n"
        XCTAssertEqual(enc3.penultimateTurnTokenCount, try tok.encode(base3).count)

        let req = ChatCompletionRequest(model: "test", messages: [ChatMessage(role: "user", text: "hi")])
        let penPolicy = QWChatPolicyResolver.resolveCacheAndSpeculation(
            for: req, systemPrefixTokenCount: 200, penultimateTurnTokenCount: 97_473,
            totalPromptTokens: 97_511, firstVisualTokenOffset: 97_511,
            isConstrainedJson: false, hasExplicitSeed: false
        )
        XCTAssertEqual(penPolicy.retainPrefixLength, 97_473)

        let visFallback = QWChatPolicyResolver.resolveCacheAndSpeculation(
            for: req, systemPrefixTokenCount: 200, penultimateTurnTokenCount: 500,
            totalPromptTokens: 600, firstVisualTokenOffset: 350,
            isConstrainedJson: false, hasExplicitSeed: false
        )
        XCTAssertEqual(visFallback.retainPrefixLength, 200)
    }

    func testEnginePrefixStoreIsolatesSaltsAndPreservesSharedBase() throws {
        let baseMode = QWEngineDriver.prefixPolicyKey(backend: .standard, drafts: 4, mode: .chunked, cacheSalt: nil)
        let saltAMode = QWEngineDriver.prefixPolicyKey(backend: .standard, drafts: 4, mode: .chunked, cacheSalt: "tenant-a")
        let saltBMode = QWEngineDriver.prefixPolicyKey(backend: .standard, drafts: 4, mode: .chunked, cacheSalt: "tenant-b")
        XCTAssertEqual(QWEnginePrefixStore<Int>.baseMode(of: saltAMode), baseMode)
        XCTAssertNotEqual(saltAMode, saltBMode)

        let store = try QWEnginePrefixStore<String>(byteLimit: 65536, entryLimit: 16, vocab: 1000)
        let sharedTokens = [1, 2, 3, 4]
        XCTAssertTrue(try store.insert(tokens: sharedTokens, mode: baseMode, value: "shared-mempack", payloadBytes: 16, allowsSuffix: true, isSharedBase: true))
        XCTAssertTrue(try store.insert(tokens: [1, 2, 3, 4, 10, 11], mode: saltAMode, value: "turn-a", payloadBytes: 16, allowsSuffix: true, isSharedBase: false))

        let fullQueryA = [1, 2, 3, 4, 10, 11, 99]
        let hitA = try store.lookup(tokens: fullQueryA, mode: saltAMode)
        XCTAssertEqual(hitA?.value, "turn-a")
        XCTAssertEqual(hitA?.tokenCount, 6)

        // Different salt must not hit tenant-a's conversation prefix, only the unsalted shared base.
        let hitB = try store.lookup(tokens: fullQueryA, mode: saltBMode)
        XCTAssertEqual(hitB?.value, "shared-mempack")
        XCTAssertEqual(hitB?.tokenCount, 4)

        let sharedHit = store.sharedBasePrefix(matching: fullQueryA, mode: saltBMode)
        XCTAssertEqual(sharedHit?.value, "shared-mempack")
    }

    func testSaltedCacheHistoryIsolatesCacheSaltValues() {
        let history: [Int64] = [10, 20, 30, 40]
        let unsalted = QWVisualSpan.saltedCacheHistory(history: history, visualSpans: [], cacheSalt: nil)
        XCTAssertEqual(unsalted, history)

        let blankSalt = QWVisualSpan.saltedCacheHistory(history: history, visualSpans: [], cacheSalt: "   ")
        XCTAssertEqual(blankSalt, history)

        let saltA = QWVisualSpan.saltedCacheHistory(history: history, visualSpans: [], cacheSalt: "sess-a")
        let saltB = QWVisualSpan.saltedCacheHistory(history: history, visualSpans: [], cacheSalt: "sess-b")
        XCTAssertNotEqual(saltA[0], history[0])
        XCTAssertNotEqual(saltA[0], saltB[0])
        XCTAssertEqual(Array(saltA.dropFirst()), Array(history.dropFirst()))
        XCTAssertEqual(saltA, QWVisualSpan.saltedCacheHistory(history: history, visualSpans: [], cacheSalt: "sess-a"))
    }

    func testWebUIChatMetadataHelpersInJSContext() throws {
        let ctx = try XCTUnwrap(JSContext())
        var jsError: String?
        ctx.exceptionHandler = { _, exc in
            jsError = exc?.toString() ?? "unknown JS error"
        }

        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let presetsJS = try String(contentsOf: root.appendingPathComponent("Sources/Apps/QWServer/Resources/js/chat-presets.js"), encoding: .utf8)
        let chatJS = try String(contentsOf: root.appendingPathComponent("Sources/Apps/QWServer/Resources/js/chat.js"), encoding: .utf8)
        ctx.evaluateScript(presetsJS)
        XCTAssertNil(jsError, "JS error in chat-presets.js: \(jsError ?? "")")
        ctx.evaluateScript(chatJS)
        XCTAssertNil(jsError, "JS error in chat.js: \(jsError ?? "")")

        let res = ctx.evaluateScript("""
        (() => {
          const kv = parseCustomMetadataInput('agent=local, priority=2');
          const jsonObj = parseCustomMetadataInput('{"env":"prod","trace":true,"n":4}');
          let badThrew = false;
          try { parseCustomMetadataInput('{"arr":[1,2]}'); } catch (_) { badThrew = true; }
          const s = createBlankChatSession("Meta", "coding-agent", "Work inside /tmp/repo");
          applyPresetHarnessToSession(s, "coding-agent");
          const codingExactSpec = s.params.exactSpeculation;
          s.workspacePath = "/tmp/repo";
          s.useMemoryPackHarness = false;
          s.params.cachePrompt = false;
          s.params.promptCacheKey = "team-key";
          s.params.store = false;
          s.params.customMetadata = '{"env":"dev"}';
          s.messages.push({ id: "u1", role: "user", content: "hi" });
          const payload = buildChatCompletionPayload(s, {});
          return { kv, jsonObj, badThrew, codingExactSpec, payload };
        })()
        """)?.toDictionary()

        let kv = try XCTUnwrap(res?["kv"] as? [String: Any])
        XCTAssertEqual(kv["agent"] as? String, "local")
        XCTAssertEqual(kv["priority"] as? String, "2")

        let jsonObj = try XCTUnwrap(res?["jsonObj"] as? [String: Any])
        XCTAssertEqual(jsonObj["env"] as? String, "prod")
        XCTAssertEqual(jsonObj["trace"] as? String, "true")
        XCTAssertEqual(jsonObj["n"] as? String, "4")
        XCTAssertEqual(res?["badThrew"] as? Bool, true)
        XCTAssertEqual(res?["codingExactSpeculation"] as? String ?? res?["codingExactSpec"] as? String, "true")

        let payload = try XCTUnwrap(res?["payload"] as? [String: Any])
        XCTAssertEqual(payload["cache_prompt"] as? Bool, false)
        XCTAssertEqual(payload["prompt_cache_key"] as? String, "team-key")
        XCTAssertEqual(payload["cache_salt"] as? String, "team-key")
        XCTAssertEqual(payload["store"] as? Bool, false)
        let meta = try XCTUnwrap(payload["metadata"] as? [String: Any])
        XCTAssertEqual(meta["client"] as? String, "qwegn-webui")
        XCTAssertEqual(meta["preset_id"] as? String, "coding-agent")
        XCTAssertEqual(meta["workspace_path"] as? String, "/tmp/repo")
        XCTAssertEqual(meta["use_memory_pack"] as? String, "false")
        XCTAssertEqual(meta["exact_speculation"] as? String, "true")
        XCTAssertEqual(meta["env"] as? String, "dev")
    }

    private func makeCustomSpecialTokenizer(specials: [String]) throws -> QWTokenizer {
        var vocab: [String: Int] = [:]
        var nextId = 10
        var n = 0
        for b in 0..<256 {
            let printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)
            let sc = printable ? Unicode.Scalar(UInt8(b)) : Unicode.Scalar(0x100 + n)!
            if !printable { n += 1 }
            if b == 0xC0 || b == 0xC1 || b >= 0xF5 { continue }
            vocab[String(sc)] = nextId
            nextId += 1
        }
        var added: [[String: Any]] = []
        for (i, s) in specials.enumerated() {
            added.append(["id": 1000 + i, "content": s, "special": true])
        }
        let obj: [String: Any] = [
            "version": "1.0",
            "model": ["type": "BPE", "vocab": vocab, "merges": [[String]]()],
            "pre_tokenizer": [
                "type": "Sequence",
                "pretokenizers": [
                    ["type": "Split", "pattern": ["Regex": #"[A-Za-z]+|\s+|."#], "behavior": "Isolated", "invert": false] as [String: Any],
                    ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false] as [String: Any],
                ],
            ] as [String: Any],
            "added_tokens": added,
        ]
        return try QWTokenizer(json: try JSONSerialization.data(withJSONObject: obj))
    }

    func testPenWExactReplayNeverReturnsSelfLengthAndPreservesPriorBoundary() throws {
        let tok = try makeCustomSpecialTokenizer(specials: ["<|im_start|>", "<|im_end|>"])
        let actor = QWEngineLifecycleActor(
            config: QWEngineLifecycleActor.Config(packPath: "/dummy/m.qwp", modelName: "test", host: "127.0.0.1", port: 0),
            logger: QWServerLogger(level: .none)
        )
        let sys = "<|im_start|>system\nSys<|im_end|>\n"
        let pen = sys + "<|im_start|>user\nU1<|im_end|>\n"
        let full = pen + "<|im_start|>assistant\nA1<|im_end|>\n<|im_start|>user\nU2<|im_end|>\n<|im_start|>assistant\n"
        let encFull = try actor.encodeWireIncrementallyWithSystemPrefix(wire: full, tokenizer: tok, packPath: "/dummy/m.qwp")
        let penWithA1 = pen + "<|im_start|>assistant\nA1<|im_end|>\n"
        XCTAssertEqual(encFull.penultimateTurnTokenCount, try tok.encode(penWithA1).count)

        // Exact replay ending right at `penWithA1` (stored as an intermediate `penW`) must NEVER return `penWithA1.count`.
        let replayAtPen = penWithA1 + "<|im_start|>assistant\n<think>\n</think>\n"
        let encReplay = try actor.encodeWireIncrementallyWithSystemPrefix(wire: replayAtPen, tokenizer: tok, packPath: "/dummy/m.qwp")
        XCTAssertEqual(encReplay.tokens, try tok.encode(replayAtPen))
        XCTAssertNotEqual(encReplay.penultimateTurnTokenCount, try tok.encode(penWithA1).count)

        // Policy ceiling: penultimateTurnTokenCount >= totalPromptTokens - 4 falls back to systemPrefixTokenCount.
        let req = ChatCompletionRequest(model: "test", messages: [ChatMessage(role: "user", text: "hi")])
        let fallback = QWChatPolicyResolver.resolveCacheAndSpeculation(
            for: req, systemPrefixTokenCount: 150, penultimateTurnTokenCount: 598,
            totalPromptTokens: 600, firstVisualTokenOffset: 600,
            isConstrainedJson: false, hasExplicitSeed: false
        )
        XCTAssertEqual(fallback.retainPrefixLength, 150)
    }

    func testGeneralizedTurnBoundariesAcrossInkling2GemmaLlama3AndGigaChat() throws {
        let actor = QWEngineLifecycleActor(
            config: QWEngineLifecycleActor.Config(packPath: "/dummy/m.qwp", modelName: "test", host: "127.0.0.1", port: 0),
            logger: QWServerLogger(level: .none)
        )
        // Inkling-2 role-specific start tokens + <|end_message|>.
        let inkTok = try makeCustomSpecialTokenizer(specials: [
            "<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>", "<|end_message|>",
        ])
        let inkSys = "<|message_system|>Sys<|end_message|>\n"
        let inkBase = inkSys + "<|message_user|>U1<|end_message|>\n<|message_model|>A1<|end_message|>\n"
        let inkWire = inkBase + "<|message_user|>U2<|end_message|>\n<|message_model|>"
        let inkEnc = try actor.encodeWireIncrementallyWithSystemPrefix(wire: inkWire, tokenizer: inkTok, packPath: "/dummy/ink.qwp")
        XCTAssertEqual(inkEnc.tokens, try inkTok.encode(inkWire))
        XCTAssertEqual(inkEnc.systemPrefixTokenCount, try inkTok.encode(inkSys).count)
        XCTAssertEqual(inkEnc.penultimateTurnTokenCount, try inkTok.encode(inkBase).count)

        // Gemma <bos><start_of_turn> / <end_of_turn> (BOS-prefixed).
        let gemTok = try makeCustomSpecialTokenizer(specials: ["<bos>", "<start_of_turn>", "<end_of_turn>"])
        let gemSys = "<bos><start_of_turn>system\nSys<end_of_turn>\n"
        let gemBase = gemSys + "<start_of_turn>user\nU1<end_of_turn>\n<start_of_turn>model\nA1<end_of_turn>\n"
        let gemWire = gemBase + "<start_of_turn>user\nU2<end_of_turn>\n<start_of_turn>model\n"
        let gemEnc = try actor.encodeWireIncrementallyWithSystemPrefix(wire: gemWire, tokenizer: gemTok, packPath: "/dummy/gem.qwp")
        XCTAssertEqual(gemEnc.tokens, try gemTok.encode(gemWire))
        XCTAssertEqual(gemEnc.systemPrefixTokenCount, try gemTok.encode(gemSys).count)
        XCTAssertEqual(gemEnc.penultimateTurnTokenCount, try gemTok.encode(gemBase).count)

        // Llama-3 <|begin_of_text|><|start_header_id|> (BOS-prefixed + unused <|im_start|> must not shadow).
        let llamaTok = try makeCustomSpecialTokenizer(specials: ["<|begin_of_text|>", "<|start_header_id|>", "<|eot_id|>", "<|im_start|>"])
        let llamaSys = "<|begin_of_text|><|start_header_id|>system\nSys<|eot_id|>"
        let llamaBase = llamaSys + "<|start_header_id|>user\nU1<|eot_id|><|start_header_id|>assistant\nA1<|eot_id|>"
        let llamaWire = llamaBase + "<|start_header_id|>user\nU2<|eot_id|><|start_header_id|>assistant\n"
        let llamaEnc = try actor.encodeWireIncrementallyWithSystemPrefix(wire: llamaWire, tokenizer: llamaTok, packPath: "/dummy/llama.qwp")
        XCTAssertEqual(llamaEnc.tokens, try llamaTok.encode(llamaWire))
        XCTAssertEqual(llamaEnc.systemPrefixTokenCount, try llamaTok.encode(llamaSys).count)
        XCTAssertEqual(llamaEnc.penultimateTurnTokenCount, try llamaTok.encode(llamaBase).count)

        // Kimi K2 (<|im_system|>, <|im_user|>, <|im_assistant|>) must NOT split on <|im_middle|>.
        let kimiTok = try makeCustomSpecialTokenizer(specials: ["<|im_system|>", "<|im_user|>", "<|im_assistant|>", "<|im_middle|>", "<|im_end|>"])
        let kimiSys = "<|im_system|>system<|im_middle|>Sys<|im_end|>"
        let kimiBase = kimiSys + "<|im_user|>user<|im_middle|>U1<|im_end|><|im_assistant|>assistant<|im_middle|>A1<|im_end|>"
        let kimiWire = kimiBase + "<|im_user|>user<|im_middle|>U2<|im_end|><|im_assistant|>assistant<|im_middle|>"
        let kimiEnc = try actor.encodeWireIncrementallyWithSystemPrefix(wire: kimiWire, tokenizer: kimiTok, packPath: "/dummy/kimi.qwp")
        XCTAssertEqual(kimiEnc.tokens, try kimiTok.encode(kimiWire))
        XCTAssertEqual(kimiEnc.systemPrefixTokenCount, try kimiTok.encode(kimiSys).count)
        XCTAssertEqual(kimiEnc.penultimateTurnTokenCount, try kimiTok.encode(kimiBase).count)

        // GigaChat <|message_sep|>\n\n splits AFTER message separator (before next turn's role word "user"/"tool").
        let gcTok = try makeCustomSpecialTokenizer(specials: ["<s>", "<|role_sep|>\n", "<|message_sep|>\n\n"])
        let gcSys = "<s>system<|role_sep|>\nSys<|message_sep|>\n\n"
        let gcBase = gcSys + "user<|role_sep|>\nU1<|message_sep|>\n\nassistant<|role_sep|>\nA1<|message_sep|>\n\n"
        let gcUser = gcBase + "user<|role_sep|>\nU2<|message_sep|>\n\nassistant<|role_sep|>\n"
        let gcTool = gcBase + "tool<|role_sep|>\nT2<|message_sep|>\n\nassistant<|role_sep|>\n"
        let encU = try actor.encodeWireIncrementallyWithSystemPrefix(wire: gcUser, tokenizer: gcTok, packPath: "/dummy/gc.qwp")
        let encT = try actor.encodeWireIncrementallyWithSystemPrefix(wire: gcTool, tokenizer: gcTok, packPath: "/dummy/gc.qwp")
        XCTAssertEqual(encU.tokens, try gcTok.encode(gcUser))
        XCTAssertEqual(encT.tokens, try gcTok.encode(gcTool))
        XCTAssertEqual(encU.penultimateTurnTokenCount, try gcTok.encode(gcBase).count)
        XCTAssertEqual(encT.penultimateTurnTokenCount, encU.penultimateTurnTokenCount)

        // Metaspace prepend_scheme="first" rejects .afterEnd splitting so zero phantom "▁" is prepended.
        var msVocab: [String: Int] = ["<unk>": 0, "▁": 1]
        var nextMsId = 2
        for b in 0..<256 {
            msVocab[String(format: "<0x%02X>", b)] = nextMsId; nextMsId += 1
        }
        for scalar in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789\n".unicodeScalars {
            msVocab[String(scalar)] = nextMsId; nextMsId += 1
        }
        let msObj: [String: Any] = [
            "version": "1.0",
            "model": ["type": "BPE", "vocab": msVocab, "merges": [[String]](), "byte_fallback": true] as [String: Any],
            "pre_tokenizer": ["type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": true] as [String: Any],
            "added_tokens": [
                ["id": 500, "content": "<|message_sep|>\n\n", "special": true, "normalized": false],
                ["id": 501, "content": "<|role_sep|>\n", "special": true, "normalized": false],
            ],
        ]
        let msTok = try QWTokenizer(json: try JSONSerialization.data(withJSONObject: msObj))
        XCTAssertFalse(msTok.isIncrementalBoundarySafe(marker: "<|message_sep|>\n\n", afterEnd: true))
        XCTAssertTrue(msTok.isIncrementalBoundarySafe(marker: "<|role_sep|>\n", afterEnd: false))
        let msWire = "system<|role_sep|>\nSys<|message_sep|>\n\nuser<|role_sep|>\nHi<|message_sep|>\n\nassistant<|role_sep|>\n"
        let msEnc = try actor.encodeWireIncrementallyWithSystemPrefix(wire: msWire, tokenizer: msTok, packPath: "/dummy/ms.qwp")
        XCTAssertEqual(msEnc.tokens, try msTok.encode(msWire))

        // Normalized non-special turn markers (DeepSeek-V4.1 style) must split cleanly and report systemPrefixTokenCount.
        var dsVocab: [String: Int] = [:]
        var dsExtra = 256
        for b in 0..<256 {
            let direct = (33...126).contains(b) || (161...172).contains(b) || (174...255).contains(b)
            let cp = direct ? b : dsExtra
            if !direct { dsExtra += 1 }
            dsVocab[String(UnicodeScalar(cp)!)] = b
        }
        let dsObj: [String: Any] = [
            "version": "1.0",
            "normalizer": ["type": "Sequence", "normalizers": [] as [Any]],
            "pre_tokenizer": [
                "type": "Sequence",
                "pretokenizers": [
                    ["type": "Split", "pattern": ["Regex": "[^\\s]+"], "behavior": "Isolated", "invert": false],
                    ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false],
                ],
            ],
            "model": ["type": "BPE", "vocab": dsVocab, "merges": [[String]]()],
            "added_tokens": [
                ["id": 500, "content": "<｜begin▁of▁sentence｜>", "special": true, "normalized": false],
                ["id": 501, "content": "<｜System｜>", "special": false, "normalized": true, "lstrip": false, "rstrip": false, "single_word": false],
                ["id": 502, "content": "<｜User｜>", "special": false, "normalized": true, "lstrip": false, "rstrip": false, "single_word": false],
                ["id": 503, "content": "<｜Assistant｜>", "special": false, "normalized": true, "lstrip": false, "rstrip": false, "single_word": false],
            ],
        ]
        let dsTok = try QWTokenizer(json: try JSONSerialization.data(withJSONObject: dsObj))
        let dsSys = "<｜begin▁of▁sentence｜><｜System｜>You are helpful."
        let dsWire = dsSys + "<｜User｜>Hi<｜Assistant｜><think>"
        let dsEnc = try actor.encodeWireIncrementallyWithSystemPrefix(wire: dsWire, tokenizer: dsTok, packPath: "/dummy/ds.qwp")
        XCTAssertEqual(dsEnc.tokens, try dsTok.encode(dsWire))
        XCTAssertEqual(dsEnc.systemPrefixTokenCount, try dsTok.encode(dsSys).count)
    }

    func testCacheReportingAllBranchesColdSSDEventsAndExplicitNoStreamNgrams() {
        let tmpDir = FileManager.default.temporaryDirectory
        let baseCfg = QWEngineLifecycleActor.Config(
            packPath: "/dummy/m.qwp", modelName: "m",
            cacheConfig: QWCacheConfig(warmByteLimit: 4 << 30, ssdByteLimit: 0, entryLimit: 16, cacheDirectory: tmpDir),
            host: "127.0.0.1", port: 0
        )
        let warmOk = QWCacheReporting.configurationSummary(
            state: QWPrefixCacheState(isConfigured: true, warmLimitBytes: 2 << 30, ssdLimitBytes: 0),
            pleResidencyNote: nil, config: baseCfg
        )
        XCTAssertEqual(warmOk.level, QWLogLevel.info)
        XCTAssertTrue(warmOk.message.contains("warmLimit=2.00 GB"))

        // Clamped warm RAM with active Cold SSD emits .warn; intentional warm=0 SSD-only emits .info.
        let clampedSSD = QWCacheReporting.configurationSummary(
            state: QWPrefixCacheState(isConfigured: true, warmLimitBytes: 0, ssdLimitBytes: 8 << 30),
            pleResidencyNote: nil, config: baseCfg
        )
        XCTAssertEqual(clampedSSD.level, QWLogLevel.warn)
        XCTAssertTrue(clampedSSD.message.contains("Cold SSD tier active"))

        let intentSSDCfg = QWEngineLifecycleActor.Config(
            packPath: "/dummy/m.qwp", modelName: "m",
            cacheConfig: QWCacheConfig(warmByteLimit: 0, ssdByteLimit: 8 << 30, entryLimit: 16, cacheDirectory: tmpDir),
            host: "127.0.0.1", port: 0
        )
        let intentSSD = QWCacheReporting.configurationSummary(
            state: QWPrefixCacheState(isConfigured: true, warmLimitBytes: 0, ssdLimitBytes: 8 << 30),
            pleResidencyNote: nil, config: intentSSDCfg
        )
        XCTAssertEqual(intentSSD.level, QWLogLevel.info)
        XCTAssertTrue(intentSSD.message.contains("Cold SSD-only mode"))

        // Clamped to 0 with PLE+SSD suggests both; warm-only Inkling-2 (ssdLimitBytes == nil) omits --ssd-cache-limit.
        let clampedPLE = QWCacheReporting.configurationSummary(
            state: QWPrefixCacheState(isConfigured: false, warmLimitBytes: 0, ssdLimitBytes: 0),
            pleResidencyNote: "GPU resident 10.90 GiB", config: baseCfg
        )
        XCTAssertEqual(clampedPLE.level, QWLogLevel.warn)
        XCTAssertTrue(clampedPLE.message.contains("--stream-ngrams"))
        XCTAssertTrue(clampedPLE.message.contains("--ssd-cache-limit"))

        let clampedInk2 = QWCacheReporting.configurationSummary(
            state: QWPrefixCacheState(isConfigured: false, warmLimitBytes: 0, ssdLimitBytes: nil),
            pleResidencyNote: nil, config: baseCfg
        )
        XCTAssertEqual(clampedInk2.level, QWLogLevel.warn)
        XCTAssertFalse(clampedInk2.message.contains("--ssd-cache-limit"))

        // Event formatting differentiates cold SSD vs warm RAM cleanly.
        let coldRet = QWCacheReporting.formatEvent(.retained(
            tokens: 512, chargedBytes: 10 << 20, storeTotalBytes: 20 << 20, warmLimitBytes: 64 << 20, tier: .coldSSD
        ))
        XCTAssertTrue(coldRet.message.contains("in cold SSD"))
        let coldSkip = QWCacheReporting.formatEvent(.skippedOversize(
            tokens: 512, charge: 100 << 20, warmLimitBytes: 64 << 20, tier: .coldSSD
        ))
        XCTAssertTrue(coldSkip.message.contains("cold SSD limit"))
        let warmRestoreFail = QWCacheReporting.formatEvent(.ioFailure(
            operation: .restore, message: "warm RAM (97472 tok): recurrent checkpoint has no surviving full KV donor"
        ))
        XCTAssertEqual(warmRestoreFail.level, QWLogLevel.warn)
        XCTAssertTrue(warmRestoreFail.message.contains("[PrefixCache] restore failed: warm RAM (97472 tok):"))
        XCTAssertFalse(warmRestoreFail.message.contains("SSD restore failed"))

        // Server resolver sets streamNgramsExplicit when --no-stream-ngrams is passed explicitly.
        var sources: [String: String] = [:]
        let resolved = QWServerConfigurationResolver.resolveSpeculativeAndTuning(
            fileSettings: QWServerSettings(), environment: [:], sources: &sources,
            resolvedPack: "/dummy/m.qwp", resolvedMaxContext: 4096,
            cliMTPBackend: nil, cliDFlashDraftPack: nil, cliDFlashBlockSize: nil, cliDFlashTopK: nil,
            cliGDNPrefill: nil, cliEvictScratch: nil, cliPrefillChunkSize: nil, cliMaxConcurrentSessions: nil,
            cliLSAMode: nil, cliLSABudget: nil, cliLSAClusterBlock: nil, cliLSASidecarPath: nil,
            cliWarmRAMLimitGB: nil, cliSSDCacheLimitGB: nil, cliCacheDir: nil, cliLogDir: nil,
            cliLogFileName: nil, cliLogLevel: nil, cliLazy: nil, cliMTPAdaptiveDepth: nil,
            cliMTPEntropyThreshold: nil, cliMTPRelaxedMargin: nil, cliMTPRelaxedMinProb: nil,
            cliMTPDraftStrategy: nil, cliMTPQuadraticSeeding: nil, cliLoadVision: nil,
            cliMemoryPolicy: nil, cliOSReserveGiB: nil, cliResidentExpertsPerLayer: nil,
            cliMoESpecBudget: nil, cliStreamNgrams: false, drafters: []
        )
        XCTAssertFalse(resolved.tuning.streamNgrams)
        XCTAssertTrue(resolved.tuning.streamNgramsExplicit)
        XCTAssertEqual(sources["streamNgrams"], "cli (--no-stream-ngrams)")
    }
}
