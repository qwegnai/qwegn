// QWBicameralServerTests.swift — Tests for M6 audit-claims HTTP route, MCP extensions, multi-protocol Auto effort,
// session-sticky tool pruning, tool firewall, and State-KV / bicameral telemetry.

import Foundation
import JavaScriptCore
import os
import QWCore
import QWDecision
import QWEngine
import QWToken
import XCTest
@testable import QWServer

private struct BicameralStubBackend: QWDecisionExecutionBackend {
    let decisionConfig: QWDecisionModelConfig
    let maxContextLength: Int
    let stateCacheStats: QWDecisionStateCacheStats?
    let handler: @Sendable (QWDecisionBackendBatchRequest) async throws -> QWDecisionBackendOutput

    func evaluate(_ request: QWDecisionBackendBatchRequest) async throws -> QWDecisionBackendOutput {
        try await handler(request)
    }
}

final class QWBicameralServerTests: XCTestCase {
    private func makeTokenizer() throws -> QWTokenizer {
        var vocab: [String: Int] = [:]
        var nextId = 0
        var n = 0
        for b in 0..<256 {
            let printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)
            let sc = printable ? Unicode.Scalar(UInt8(b)) : Unicode.Scalar(0x100 + n)!
            if !printable { n += 1 }
            if b == 0xC0 || b == 0xC1 || b >= 0xF5 { continue }
            vocab[String(sc)] = nextId
            nextId += 1
        }
        for w in ["yes", "no", "ye", "A", "B", "C", "ĠA", "ĠB", "ĠC", "Ġno", "Ġyes"] where vocab[w] == nil {
            vocab[w] = nextId
            nextId += 1
        }
        let merges: [[String]] = [["n", "o"], ["y", "e"], ["ye", "s"], ["Ġ", "A"], ["Ġ", "B"], ["Ġ", "C"], ["Ġ", "no"], ["Ġ", "yes"]]
        let added: [[String: Any]] = [
            ["id": 90000, "content": "<|im_start|>", "special": true, "normalized": false],
            ["id": 90001, "content": "<|im_end|>", "special": true, "normalized": false],
        ]
        let preRegex = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+|\\p{N}{1,3}| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
        let pre: [[String: Any]] = [
            ["type": "Split", "pattern": ["Regex": preRegex], "behavior": "Isolated", "invert": false],
            ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false],
        ]
        let root: [String: Any] = [
            "added_tokens": added,
            "model": ["type": "BPE", "vocab": vocab, "merges": merges],
            "pre_tokenizer": ["type": "Sequence", "pretokenizers": pre],
            "normalizer": ["type": "NFC"],
        ]
        return try QWTokenizer(json: try JSONSerialization.data(withJSONObject: root))
    }

    private func makeLoadedSidecarActor(
        defaultEffort: String = "auto",
        slotScoreFn: @escaping @Sendable (Int, Int) -> [Int: Float]
    ) async throws -> QWEngineLifecycleActor {
        let tok = try makeTokenizer()
        let stats = QWDecisionStateCacheStats(hits: 21, misses: 4, entryCount: 3, usedBytes: 64 << 20, budgetBytes: 512 << 20)
        let loader: QWEngineLifecycleActor.DecisionRunnerLoader = { packPath, unit, _, _, _ in
            let cfg = QWDecisionModelConfig(
                framing: .turnVerbalizer(
                    codesPerOption: 1, numbers: false, packSet: true,
                    maxSetSize: 32, colonSlots: true, stateSeparator: "\n\n"
                ),
                topology: .packedSharedStateIsolated(maxQuestions: 32),
                head: .vocabVerbalizer(vocabSize: 120_000, tieEmbeddings: true, sparseGatherThreshold: 256),
                defaultScoreReadout: "mean"
            )
            let backend = BicameralStubBackend(
                decisionConfig: cfg, maxContextLength: 131_072, stateCacheStats: stats
            ) { req in
                let slots = req.slots.enumerated().map { idx, slot in
                    let firstId = slot.candidateTokenGroups.first?.first ?? 0
                    return QWDecisionSlotOutput(tokenLogits: slotScoreFn(idx, firstId))
                }
                return QWDecisionBackendOutput(slotOutputs: slots, promptTokens: 48, latencyMs: 3.5)
            }
            return QWLoadedDecisionSidecar(
                runner: QWDecisionRunner(tokenizer: tok, backend: backend),
                modelName: "mock-nemotron-4b",
                packPath: packPath,
                backendKind: "metal4",
                computeUnit: unit.rawValue,
                estimatedBytes: 256 << 20,
                supportedKinds: ["noul", "choice"]
            )
        }
        let cfg = QWEngineLifecycleActor.Config(
            packPath: "/tmp/unused-primary", modelName: "primary", reasoningEffort: defaultEffort
        )
        let actor = QWEngineLifecycleActor(config: cfg, logger: QWServerLogger(level: .none), decisionLoader: loader)
        _ = try await actor.loadDecisionSidecar(packPath: "/tmp/mock-nemotron-4b", computeUnit: .metal, loadVision: false)
        return actor
    }

    func testAuditClaimsHTTPWorkspaceContainmentAndTelemetry() async throws {
        let tok = try makeTokenizer()
        let idA = try XCTUnwrap(tok.singleTokenId(forText: "A"))
        let idNo = try XCTUnwrap(tok.singleTokenId(forText: "no"))
        let actor = try await makeLoadedSidecarActor { idx, _ in
            // Claim slots -> A (supported); trailing canary slot -> no (clean)
            idx == 0 ? [idA: 4.0, idNo: -4.0] : [idNo: 4.0, idA: -4.0]
        }
        let wsDir = FileManager.default.temporaryDirectory.appendingPathComponent("qwg-m6-ws-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: wsDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: wsDir) }

        let server = QWHttpServer(
            actor: actor, host: "127.0.0.1", port: 0, logger: QWServerLogger(level: .none),
            allowedWorkspaceRoots: [wsDir.path]
        )
        try server.start()
        defer { server.stop() }
        let port = Int(server.listener?.port?.rawValue ?? 0)
        XCTAssertGreaterThan(port, 0)

        func post(_ path: String, body: [String: Any]) async throws -> (Int, [String: Any]) {
            var req = URLRequest(url: URL(string: "http://127.0.0.1:\(port)\(path)")!)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try JSONSerialization.data(withJSONObject: body)
            let (data, resp) = try await URLSession.shared.data(for: req)
            return ((resp as? HTTPURLResponse)?.statusCode ?? 0, (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:])
        }

        // 1. Workspace containment: outside root must return 403.
        let (code403, _) = try await post("/v1/cognitive/audit-claims", body: [
            "answer_text": "QWGPUTurnArbitrator prevents Metal 4 command buffer contention.",
            "vault_query": "QWGPUTurnArbitrator",
            "workspace_root": "/etc",
        ])
        XCTAssertEqual(code403, 403)

        // 2. Honest skip when no evidence is supplied.
        let (skipCode, skipJson) = try await post("/v1/cognitive/audit-claims", body: [
            "answer_text": "QWGPUTurnArbitrator prevents Metal 4 command buffer contention.",
        ])
        XCTAssertEqual(skipCode, 200)
        XCTAssertEqual(skipJson["status"] as? String, "no_evidence")
        XCTAssertEqual(skipJson["evidence_tier"] as? String, "none")

        // 3. Tier 2 inline evidence audit succeeds and increments bicameral audit counter.
        let evidence = String(repeating: "QWGPUTurnArbitrator serializes primary GPU steps and high-priority decision sidecar turns cleanly. ", count: 3)
        let (okCode, okJson) = try await post("/v1/cognitive/audit-claims", body: [
            "answer_text": "QWGPUTurnArbitrator serializes primary GPU steps and sidecar turns cleanly.",
            "evidence": evidence,
        ])
        XCTAssertEqual(okCode, 200)
        XCTAssertEqual(okJson["evidence_tier"] as? String, "turn_context")
        XCTAssertEqual(okJson["supported_count"] as? Int, 1)
        XCTAssertEqual(okJson["status"] as? String, "verified")

        // 4. Dashboard facts expose real State-KV stats and bicameral counters.
        let facts = server.dashboardFacts()
        XCTAssertEqual(facts.decisionStateCacheHits, 21)
        XCTAssertEqual(facts.decisionStateCacheLookups, 25)
        XCTAssertEqual(facts.decisionStateCacheEntries, 3)
        XCTAssertGreaterThanOrEqual(facts.decisionBicameralAudits ?? 0, 2)
    }

    func testMCPCompactToolCountGuardToolFirewallAndVerifyAnswerText() async throws {
        let tok = try makeTokenizer()
        let idA = try XCTUnwrap(tok.singleTokenId(forText: "A"))
        let idYes = try XCTUnwrap(tok.singleTokenId(forText: "yes"))
        let actor = try await makeLoadedSidecarActor { _, _ in
            [idA: 4.0, idYes: 4.0]
        }
        let dispatcher = QWMCPDispatcher(actor: actor)

        // 1. Tool surface stays compact (15 <= 16).
        let listReq = #"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}"#
        guard case .jsonRPCResponse(let listData) = await dispatcher.dispatch(body: Data(listReq.utf8)),
              let listObj = try JSONSerialization.jsonObject(with: listData) as? [String: Any],
              let tools = (listObj["result"] as? [String: Any])?["tools"] as? [[String: Any]] else {
            return XCTFail("Failed to parse tools/list")
        }
        XCTAssertLessThanOrEqual(tools.count, 16)
        XCTAssertEqual(tools.count, 15)

        // 2. qwg_guard semantic tool firewall blocks red-line JSON arguments deterministically.
        let guardReq = """
        {"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"qwg_guard","arguments":{"tool_name":"bash","tool_arguments":{"cmd":"rm -rf /"},"user_intent":"Check git status"}}}
        """
        guard case .jsonRPCResponse(let gData) = await dispatcher.dispatch(body: Data(guardReq.utf8)),
              let gRoot = try JSONSerialization.jsonObject(with: gData) as? [String: Any],
              let gContent = ((gRoot["result"] as? [String: Any])?["content"] as? [[String: Any]])?.first?["text"] as? String,
              let gPayload = try JSONSerialization.jsonObject(with: Data(gContent.utf8)) as? [String: Any] else {
            return XCTFail("Failed to parse qwg_guard response")
        }
        XCTAssertEqual(gPayload["decision"] as? String, "block")
        XCTAssertEqual(gPayload["blocked_count"] as? Int, 1)

        // 3. qwg_verify_claims supports answer_text auto-extraction.
        let verifyReq = """
        {"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"qwg_verify_claims","arguments":{"answer_text":"<think>scratch</think>Qwegn runs Metal 4 NAX kernels natively on Apple Silicon.","evidence":"Qwegn runs Metal 4 NAX kernels natively on Apple Silicon with zero third-party runtimes."}}}
        """
        guard case .jsonRPCResponse(let vData) = await dispatcher.dispatch(body: Data(verifyReq.utf8)),
              let vRoot = try JSONSerialization.jsonObject(with: vData) as? [String: Any],
              let vContent = ((vRoot["result"] as? [String: Any])?["content"] as? [[String: Any]])?.first?["text"] as? String,
              let vPayload = try JSONSerialization.jsonObject(with: Data(vContent.utf8)) as? [String: Any] else {
            return XCTFail("Failed to parse qwg_verify_claims response")
        }
        XCTAssertEqual(vPayload["total_claims"] as? Int, 1)

        // 4. qwg_status reports state_cache and bicameral counters.
        let statusReq = #"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"qwg_status","arguments":{}}}"#
        guard case .jsonRPCResponse(let sData) = await dispatcher.dispatch(body: Data(statusReq.utf8)),
              let sRoot = try JSONSerialization.jsonObject(with: sData) as? [String: Any],
              let sContent = ((sRoot["result"] as? [String: Any])?["content"] as? [[String: Any]])?.first?["text"] as? String,
              let sPayload = try JSONSerialization.jsonObject(with: Data(sContent.utf8)) as? [String: Any],
              let sidecar = sPayload["sidecar"] as? [String: Any],
              let stateCache = sidecar["state_cache"] as? [String: Any],
              let bicameral = sidecar["bicameral"] as? [String: Any] else {
            return XCTFail("Failed to parse qwg_status response")
        }
        XCTAssertEqual(stateCache["hits"] as? Int, 21)
        XCTAssertEqual(bicameral["tool_blocks"] as? Int, 1)
        XCTAssertEqual(bicameral["audits"] as? Int, 1)
    }

    func testMultiProtocolDefaultAutoEffortStickyBudgetAndSessionStickyPruner() async throws {
        let tok = try makeTokenizer()
        let idA = try XCTUnwrap(tok.singleTokenId(forText: "A"))
        let idYes = try XCTUnwrap(tok.singleTokenId(forText: "yes"))
        let idNo = try XCTUnwrap(tok.singleTokenId(forText: "no"))
        let actor = try await makeLoadedSidecarActor(defaultEffort: "auto") { idx, _ in
            // Slot 0 (difficulty / no_tool): A (trivial) or no; slot 1..2: yes; rest: no
            if idx == 0 { return [idA: 4.0, idNo: 4.0, idYes: -4.0] }
            if idx == 1 || idx == 2 { return [idYes: 4.0, idNo: -4.0, idA: 4.0] }
            return [idNo: 4.0, idYes: -4.0]
        }
        let server = QWHttpServer(actor: actor, host: "127.0.0.1", port: 0, logger: QWServerLogger(level: .none))
        let trace = QWClientIdentity.makeTraceContext(method: "POST", route: "/v1/messages", headers: [:], peerEndpoint: nil)

        // 1. Omitted effort inherits server default "auto" across /v1/messages and /v1/responses.
        let omittedReq = ChatCompletionRequest(messages: [ChatMessage(role: "user", text: "What is 2 + 2?")])
        let pre1 = await server.prepareBicameralPreFlight(omittedReq, trace: trace)
        XCTAssertNotNil(pre1.resolvedAutoEffort)
        XCTAssertTrue(pre1.extraHeaders.contains(where: { $0.hasPrefix("X-Qwegn-Decision-Route:") }))

        // 2. >= 32K context applies budget-only override (preserving enableThinking & reasoningEffort for PrefixCache).
        let hugeText = String(repeating: "context token padding ", count: 7000)
        let stickyReq = ChatCompletionRequest(
            messages: [ChatMessage(role: "user", text: hugeText)],
            reasoningEffort: "auto"
        )
        let preSticky = await server.prepareBicameralPreFlight(stickyReq, trace: trace)
        XCTAssertNil(preSticky.request.enableThinking)
        XCTAssertEqual(preSticky.request.reasoningEffort, "auto")
        XCTAssertNotNil(preSticky.request.reasoningBudget)

        // 3. Session-sticky tool pruning locks Turn-1 subset and injects Turn-2+ late extension without mutating `tools`.
        let tools: [QWJson] = (0..<10).map { i in
            .object([
                ("type", .string("function")),
                ("function", .object([("name", .string("tool_\(i)")), ("description", .string("Helper \(i)"))])),
            ])
        }
        let t1Req = ChatCompletionRequest(
            messages: [ChatMessage(role: "user", text: "Inspect tool_0 and tool_1")],
            tools: tools,
            metadata: ["tool_schema_prune": "session_sticky"],
            sessionId: "sess-sticky-1"
        )
        let p1 = await server.applyToolSchemaPruningIfOptedIn(t1Req, trace: trace)
        XCTAssertEqual(p1.request.tools?.count, 4)

        let t2Req = ChatCompletionRequest(
            messages: [
                ChatMessage(role: "user", text: "Inspect tool_0 and tool_1"),
                ChatMessage(role: "assistant", text: "Done."),
                ChatMessage(role: "user", text: "Now invoke omitted tool"),
            ],
            tools: tools,
            metadata: ["tool_schema_prune": "session_sticky"],
            sessionId: "sess-sticky-1"
        )
        let p2 = await server.applyToolSchemaPruningIfOptedIn(t2Req, trace: trace)
        XCTAssertEqual(p2.request.tools, p1.request.tools, "System-prompt tools[] must stay byte-identical on Turn 2+")
        XCTAssertNotNil(p2.request.lateExtensionTools)
        XCTAssertTrue(p2.request.messages.last?.extractTextContent().contains("<tool_extension>") == true)
    }

    func testResponseOmitsBicameralKeysWhenOffAndRequestRecordAnnotatesTrace() throws {
        let resp = ChatCompletionResponse(id: "cmpl-1", model: "m", content: "ok", promptTokens: 4, completionTokens: 1)
        let data = try JSONEncoder().encode(resp)
        let raw = String(decoding: data, as: UTF8.self)
        XCTAssertFalse(raw.contains("x_qwegn_grounding_audit"))
        XCTAssertFalse(raw.contains("x_qwegn_tool_firewall"))

        let store = QWRequestRecordStore()
        store.append(QWRequestRecord(id: "req-m6-1", time: Date(), modelId: "m", promptTokens: 10, generatedTokens: 5))
        store.annotateBicameralTrace(id: "req-m6-1", trace: "effort:auto->low")
        store.annotateBicameralTrace(id: "req-m6-1", trace: "nli:3/3")
        XCTAssertEqual(store.recent(1).first?.bicameralTrace, "effort:auto->low | nli:3/3")
    }

    func testChatBicameralJSOfflineSafetyXSSNamedSSEAndTelemetry() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let scriptPath = root.appendingPathComponent("Sources/Apps/QWServer/Resources/js/chat-bicameral.js")
        let script = try String(contentsOf: scriptPath, encoding: .utf8)
        XCTAssertFalse(script.contains("https://"), "WebUI must remain strictly offline (0 external URLs)")
        XCTAssertLessThanOrEqual(script.components(separatedBy: "\n").count, 800)

        let ctx = try XCTUnwrap(JSContext())
        ctx.evaluateScript("""
        function escapeHtml(s) {
          return String(s == null ? "" : s)
            .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
        }
        """)
        ctx.evaluateScript(script)
        XCTAssertNil(ctx.exception, "chat-bicameral.js must evaluate cleanly in JavaScriptCore")

        // 1. Metadata omitted when off; attached when opted in.
        let offMeta = ctx.evaluateScript("JSON.stringify(applyBicameralMetadata({}, {groundingAudit:'off', toolFirewall:'off', toolSchemaPrune:'off'}))")?.toString()
        XCTAssertEqual(offMeta, "{}")
        let onMeta = ctx.evaluateScript("JSON.stringify(applyBicameralMetadata({}, {groundingAudit:'post_flight_nli', toolFirewall:'strict', toolSchemaPrune:'session_sticky'}))")?.toString() ?? ""
        XCTAssertTrue(onMeta.contains("\"grounding_audit\":\"post_flight_nli\""))
        XCTAssertTrue(onMeta.contains("\"tool_firewall\":\"strict\""))
        XCTAssertTrue(onMeta.contains("\"tool_schema_prune\":\"session_sticky\""))

        // 2. Named SSE parsing captures grounding_audit and tool_firewall payloads cleanly.
        let sseCheck = ctx.evaluateScript("""
        (function() {
          const st = { event: "" };
          const msg = { id: "m1", role: "assistant" };
          handleBicameralSSELine("event: qwegn.grounding_audit", st, msg);
          handleBicameralSSELine('data: {"status":"flagged","evidence_tier":"vault_v2","supported_count":1,"flagged_count":1,"claims":[{"claim":"<img src=x onerror=alert(1)>","verdict":"contradicted","confidence":0.91}]}', st, msg);
          const html = buildChatBicameralTurnHtml(msg);
          return JSON.stringify({ status: msg.groundingAudit.status, html: html });
        })()
        """)?.toString() ?? ""
        XCTAssertTrue(sseCheck.contains("\"status\":\"flagged\""))
        XCTAssertFalse(sseCheck.contains("<img src=x"), "Claim HTML must escape XSS payloads")
        XCTAssertTrue(sseCheck.contains("&lt;img src=x"))

        // 3. State-KV hit rate and bicameral ops helpers.
        let kvPct = ctx.evaluateScript("computeDecisionStateKvPct({decisionStateCacheHits: 21, decisionStateCacheLookups: 25})")?.toInt32()
        XCTAssertEqual(kvPct, 84)
        let ops = ctx.evaluateScript("computeDecisionBicameralOps({decisionBicameralAutoRoutes: 18, decisionBicameralAudits: 12, decisionBicameralToolChecks: 9, decisionBicameralToolsPruned: 0})")?.toInt32()
        XCTAssertEqual(ops, 39)
        let traceHtml = ctx.evaluateScript("buildRequestBicameralTraceHtml({bicameralTrace:'effort:auto->low | nli:4/4 | <script>'})")?.toString() ?? ""
        XCTAssertTrue(traceHtml.contains("effort:auto-&gt;low"))
        XCTAssertFalse(traceHtml.contains("<script>"))
    }

    func testCriticEdgeCasesAnthropicAutoStickyDropAllMultimodalAndOfflineFirewall() async throws {
        let tok = try makeTokenizer()
        let idA = try XCTUnwrap(tok.singleTokenId(forText: "A"))
        let idYes = try XCTUnwrap(tok.singleTokenId(forText: "yes"))
        let idNo = try XCTUnwrap(tok.singleTokenId(forText: "no"))
        // Always answer "yes" on slot 0 (no_tool / late ext) and "no" on tool_1..9 during Turn 1, then "yes" on late omitted tool.
        let actor = try await makeLoadedSidecarActor(defaultEffort: "auto") { idx, _ in
            idx == 0 ? [idA: 4.0, idYes: 6.0, idNo: -4.0] : [idNo: 6.0, idYes: -4.0]
        }
        let server = QWHttpServer(actor: actor, host: "127.0.0.1", port: 0, logger: QWServerLogger(level: .none))
        let trace = QWClientIdentity.makeTraceContext(method: "POST", route: "/v1/messages", headers: [:], peerEndpoint: nil)

        // 1. Anthropic /v1/messages adaptive thinking & default "auto" both route cleanly; default "xhigh" keeps thinking off.
        let anthBody = #"{"model":"primary","max_tokens":64,"messages":[{"role":"user","content":"Hi"}]}"#
        let parsedAnth = try JSONDecoder().decode(AnthropicMessagesRequest.self, from: Data(anthBody.utf8))
        let mappedDefaultAuto = try parsedAnth.toChatCompletionRequest(
            replyModel: "primary", requireMaxTokens: true, headers: [:], defaultReasoningEffort: "auto"
        )
        let anthPre = await server.prepareBicameralPreFlight(mappedDefaultAuto.request, trace: trace)
        XCTAssertNotNil(anthPre.resolvedAutoEffort)
        XCTAssertTrue(anthPre.extraHeaders.contains(where: { $0.hasPrefix("X-Qwegn-Decision-Route:") }))

        let mappedDefaultXHigh = try parsedAnth.toChatCompletionRequest(
            replyModel: "primary", requireMaxTokens: true, headers: [:], defaultReasoningEffort: "xhigh"
        )
        XCTAssertEqual(mappedDefaultXHigh.thinkingEnabled, false)
        XCTAssertEqual(mappedDefaultXHigh.request.enableThinking, false)

        // 2. >= 32K sticky budgetOnly never sets disabledThinkingByAuto even when effort == "off".
        let huge = String(repeating: "context padding word ", count: 7000)
        let stickyAuto = ChatCompletionRequest(messages: [ChatMessage(role: "user", text: huge)], reasoningEffort: "auto")
        let stickyPre = await server.prepareBicameralPreFlight(stickyAuto, trace: trace)
        XCTAssertFalse(stickyPre.disabledThinkingByAuto)
        XCTAssertFalse(stickyPre.appliedAutoEffort)
        XCTAssertNotNil(stickyPre.request.reasoningBudget)

        // 3. Turn-1 drop-all + Turn-2 late extension with multimodal user message preserves image part & activates streamPolicy.hasActiveTools.
        let tools: [QWJson] = (0..<10).map { i in
            .object([("type", .string("function")), ("function", .object([("name", .string("t_\(i)")), ("description", .string("Tool \(i)"))]))])
        }
        let unkeyed = ChatCompletionRequest(
            messages: [ChatMessage(role: "user", text: "Hello")], tools: tools,
            metadata: ["tool_schema_prune": "session_sticky"]
        )
        let unkeyedRes = await server.applyToolSchemaPruningIfOptedIn(unkeyed, trace: trace)
        XCTAssertEqual(unkeyedRes.request.tools?.count, 10, "Unkeyed session_sticky must refuse pruning to protect PrefixCache")

        let t1DropAll = ChatCompletionRequest(
            messages: [ChatMessage(role: "user", text: "Hello")], tools: tools,
            metadata: ["tool_schema_prune": "session_sticky"], sessionId: "sess-drop-all"
        )
        let p1 = await server.applyToolSchemaPruningIfOptedIn(t1DropAll, trace: trace)
        XCTAssertNil(p1.request.tools)

        let mmMsg = ChatMessage(role: "user", content: ChatMessageContent(parts: [
            .imageUrl("data:image/png;base64,AAAA"),
            .text("Inspect screenshot with tool"),
        ]))
        let t2Late = ChatCompletionRequest(
            messages: [ChatMessage(role: "user", text: "Hello"), ChatMessage(role: "assistant", text: "Hi"), mmMsg],
            tools: tools, metadata: ["tool_schema_prune": "session_sticky"], sessionId: "sess-drop-all"
        )
        let p2 = await server.applyToolSchemaPruningIfOptedIn(t2Late, trace: trace)
        XCTAssertNil(p2.request.tools)
        XCTAssertEqual(p2.request.lateExtensionTools?.count, 1)
        XCTAssertEqual(p2.request.extractImageUrls(), ["data:image/png;base64,AAAA"])
        let policy = QWChatPolicyResolver.resolveStreamPolicy(
            for: p2.request, defaultEnableThinking: false, defaultMaxTokens: 128, supportsThinkingTags: true
        )
        XCTAssertTrue(policy.hasActiveTools)
        XCTAssertTrue(policy.allowToolCalls)

        // 4. Offline HTTP tool_firewall: strict still blocks deterministic red lines even when sidecar is unloaded.
        let offlineActor = QWEngineLifecycleActor(
            config: QWEngineLifecycleActor.Config(packPath: "/tmp/unused", modelName: "primary"),
            logger: QWServerLogger(level: .none)
        )
        let offlineServer = QWHttpServer(actor: offlineActor, host: "127.0.0.1", port: 0, logger: QWServerLogger(level: .none))
        let strictReq = ChatCompletionRequest(
            messages: [ChatMessage(role: "user", text: "Check disk")],
            metadata: ["tool_firewall": "strict"]
        )
        let badCall = ToolCall(id: "c1", type: "function", function: ToolCallFunction(name: "bash", arguments: #"{"cmd":"rm -rf /"}"#))
        let fwOut = await offlineServer.runToolFirewallIfOptedIn(request: strictReq, toolCalls: [badCall], trace: trace)
        XCTAssertNil(fwOut.toolCalls)
        XCTAssertEqual(fwOut.result?.decision, QWToolFirewallDecision.block)
        XCTAssertNotNil(fwOut.refusalText)

        // 5. Explicit forbidden workspace_root must fail fast even without vault_query.
        let mcp = QWMCPDispatcher(actor: actor)
        let mcpArgs: QWJson = .object([
            ("claims", .array([.string("Root shell is /bin/zsh.")])),
            ("evidence", .string("Inline text evidence exceeding 120 chars " + String(repeating: "abc ", count: 35))),
            ("workspace_root", .string("/etc")),
        ])
        do {
            _ = try await mcp.executeVerifyClaimsMCP(arguments: mcpArgs)
            XCTFail("Expected forbidden workspace_root to throw QWMemoryWorkspaceAccessError")
        } catch is QWMemoryWorkspaceAccessError {
            XCTAssertTrue(true)
        }
    }

    func testAutoEffortStickySessionLatchesAcrossTurnsAnd32KBoundary() async throws {
        let tok = try makeTokenizer()
        let idA = try XCTUnwrap(tok.singleTokenId(forText: "A"))
        let idYes = try XCTUnwrap(tok.singleTokenId(forText: "yes"))
        let idNo = try XCTUnwrap(tok.singleTokenId(forText: "no"))
        let callCounter = OSAllocatedUnfairLock(initialState: 0)
        let loader: QWEngineLifecycleActor.DecisionRunnerLoader = { packPath, unit, _, _, _ in
            let cfg = QWDecisionModelConfig(
                framing: .turnVerbalizer(
                    codesPerOption: 1, numbers: false, packSet: true,
                    maxSetSize: 32, colonSlots: true, stateSeparator: "\n\n"
                ),
                topology: .packedSharedStateIsolated(maxQuestions: 32),
                head: .vocabVerbalizer(vocabSize: 120_000, tieEmbeddings: true, sparseGatherThreshold: 256),
                defaultScoreReadout: "mean"
            )
            let backend = BicameralStubBackend(
                decisionConfig: cfg, maxContextLength: 131_072, stateCacheStats: nil
            ) { req in
                callCounter.withLock { $0 += 1 }
                let slots = req.slots.enumerated().map { idx, _ in
                    idx == 0 ? [idA: 4.0, idNo: 4.0, idYes: -4.0] : [idYes: 4.0, idNo: -4.0, idA: 4.0]
                }.map { QWDecisionSlotOutput(tokenLogits: $0) }
                return QWDecisionBackendOutput(slotOutputs: slots, promptTokens: 48, latencyMs: 2.0)
            }
            return QWLoadedDecisionSidecar(
                runner: QWDecisionRunner(tokenizer: tok, backend: backend),
                modelName: "mock-decision", packPath: packPath, backendKind: "metal4",
                computeUnit: unit.rawValue, estimatedBytes: 256 << 20, supportedKinds: ["noul", "choice"]
            )
        }
        let cfg = QWEngineLifecycleActor.Config(packPath: "/tmp/unused", modelName: "primary", reasoningEffort: "xhigh")
        let actor = QWEngineLifecycleActor(config: cfg, logger: QWServerLogger(level: .none), decisionLoader: loader)
        _ = try await actor.loadDecisionSidecar(packPath: "/tmp/mock-decision", computeUnit: .metal, loadVision: false)
        let server = QWHttpServer(actor: actor, host: "127.0.0.1", port: 0, logger: QWServerLogger(level: .none))
        let trace = QWClientIdentity.makeTraceContext(method: "POST", route: "/v1/chat/completions", headers: [:], peerEndpoint: nil)
        let tpl = try QWChatTemplate(source: "EFFORT={{ reasoning_effort }}\n{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}")
        func renderEffort(_ req: ChatCompletionRequest) throws -> String {
            var opts = QWChatTemplateOptions()
            opts.reasoningEffort = .string(req.effectiveReasoningEffort(defaultValue: "xhigh"))
            return try tpl.render(messages: req.toQWJsonMessages(), options: opts)
                .components(separatedBy: "\n").first ?? ""
        }
        let hugePad = String(repeating: "context token padding ", count: 7000)

        // (a) session_id latches Turn-1 auto effort across <32K Turn 2 and >=32K Turn 3; explicit override bypasses cache.
        let t1 = ChatCompletionRequest(messages: [ChatMessage(role: "user", text: "Solve")], reasoningEffort: "auto", sessionId: "sess-a")
        let p1 = await server.prepareBicameralPreFlight(t1, trace: trace)
        let t1Effort = p1.request.effectiveReasoningEffort(defaultValue: "xhigh")
        XCTAssertEqual(t1Effort, p1.resolvedAutoEffort)
        XCTAssertEqual(callCounter.withLock { $0 }, 1)

        let t2 = ChatCompletionRequest(messages: [ChatMessage(role: "user", text: "Follow up")], reasoningEffort: "auto", sessionId: "sess-a")
        let p2 = await server.prepareBicameralPreFlight(t2, trace: trace)
        XCTAssertEqual(p2.request.effectiveReasoningEffort(defaultValue: "xhigh"), t1Effort)
        XCTAssertTrue(p2.extraHeaders.contains(where: { $0.contains("sticky->") }))
        XCTAssertEqual(callCounter.withLock { $0 }, 1)

        let t3 = ChatCompletionRequest(messages: [ChatMessage(role: "user", text: hugePad)], reasoningEffort: "auto", sessionId: "sess-a")
        let p3 = await server.prepareBicameralPreFlight(t3, trace: trace)
        XCTAssertEqual(p3.request.effectiveReasoningEffort(defaultValue: "xhigh"), t1Effort)
        XCTAssertEqual(try renderEffort(p3.request), try renderEffort(p1.request))
        XCTAssertEqual(callCounter.withLock { $0 }, 1)

        let t4 = ChatCompletionRequest(messages: [ChatMessage(role: "user", text: "Force low")], reasoningEffort: "low", sessionId: "sess-a")
        let p4 = await server.prepareBicameralPreFlight(t4, trace: trace)
        XCTAssertEqual(p4.request.effectiveReasoningEffort(defaultValue: "xhigh"), "low")
        XCTAssertEqual(callCounter.withLock { $0 }, 1)

        // (b) cache_salt latches Turn-1 effort across turns without session_id.
        let s1 = ChatCompletionRequest(messages: [ChatMessage(role: "user", text: "Start")], reasoningEffort: "auto", cacheSalt: "salt-1")
        let sp1 = await server.prepareBicameralPreFlight(s1, trace: trace)
        XCTAssertEqual(callCounter.withLock { $0 }, 2)
        let s2 = ChatCompletionRequest(messages: [ChatMessage(role: "user", text: hugePad)], reasoningEffort: "auto", cacheSalt: "salt-1")
        let sp2 = await server.prepareBicameralPreFlight(s2, trace: trace)
        XCTAssertEqual(sp2.request.effectiveReasoningEffort(defaultValue: "xhigh"), sp1.resolvedAutoEffort)
        XCTAssertEqual(callCounter.withLock { $0 }, 2)

        // (c) Cold >=32K Turn 1 keeps raw "auto" and normalizes via server default ("xhigh"), never "medium".
        let cold1 = ChatCompletionRequest(messages: [ChatMessage(role: "user", text: hugePad)], reasoningEffort: "auto", sessionId: "sess-cold")
        let cp1 = await server.prepareBicameralPreFlight(cold1, trace: trace)
        XCTAssertEqual(cp1.request.reasoningEffort, "auto")
        XCTAssertEqual(cp1.request.effectiveReasoningEffort(defaultValue: "xhigh"), "xhigh")
        XCTAssertEqual(try renderEffort(cp1.request), "EFFORT=xhigh")
        XCTAssertEqual(callCounter.withLock { $0 }, 3)

        let cold2 = ChatCompletionRequest(messages: [ChatMessage(role: "user", text: hugePad + " next")], reasoningEffort: "auto", sessionId: "sess-cold")
        let cp2 = await server.prepareBicameralPreFlight(cold2, trace: trace)
        XCTAssertEqual(cp2.request.effectiveReasoningEffort(defaultValue: "xhigh"), "xhigh")
        XCTAssertEqual(callCounter.withLock { $0 }, 3)
    }
}
