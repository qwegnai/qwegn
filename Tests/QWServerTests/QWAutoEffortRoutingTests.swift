// QWAutoEffortRoutingTests.swift — Verify auto-effort router context, always-emit route headers, and cognitive request logging.

import Foundation
import XCTest
@testable import QWDecision
@testable import QWServer

private extension QWHttpServer {
    var cognitiveTestBoundPort: UInt16? {
        listener?.port?.rawValue
    }
}

final class QWAutoEffortRoutingTests: XCTestCase {
    func testBuildAutoEffortRouterPromptIncludesPriorContextForShortFollowUpsOnly() {
        let followUpMessages = [
            ChatMessage(role: "system", text: "You are a helpful assistant."),
            ChatMessage(role: "user", text: "Explain a lock-free SPSC ring buffer in Go."),
            ChatMessage(role: "assistant", text: "Here is a Go SPSC ring buffer using sync/atomic."),
            ChatMessage(role: "user", text: "how it would look like on ASM?"),
        ]
        let routedFollowUp = QWChatPolicyResolver.buildAutoEffortRouterPrompt(messages: followUpMessages)
        XCTAssertNotNil(routedFollowUp)
        XCTAssertTrue(routedFollowUp?.contains("Prior context:") == true)
        XCTAssertTrue(routedFollowUp?.contains("lock-free SPSC") == true)
        XCTAssertTrue(routedFollowUp?.contains("Current request:\nhow it would look like on ASM?") == true)
        XCTAssertFalse(routedFollowUp?.contains("You are a helpful assistant.") == true)

        let longPrompt = String(repeating: "Detailed standalone specification. ", count: 12)
        let longMessages = [
            ChatMessage(role: "user", text: "Earlier turn"),
            ChatMessage(role: "assistant", text: "Earlier answer"),
            ChatMessage(role: "user", text: longPrompt),
        ]
        let routedLong = QWChatPolicyResolver.buildAutoEffortRouterPrompt(messages: longMessages)
        XCTAssertNotNil(routedLong)
        XCTAssertFalse(routedLong?.contains("Prior context:") == true)
        XCTAssertTrue((routedLong?.count ?? 0) <= 1200)
    }

    func testResolveAutoDecisionRouteEmitsOverrideFallbackCostlyRiskAndStickyReasons() throws {
        func decodeResult(
            effort: String,
            difficulty: String,
            confidence: Double,
            costlyRisk: Double = 0.2,
            sticky: Bool = false
        ) throws -> QWRouteTurnResult {
            let json = """
            {"recommended_tier":"balanced","recommended_effort":"\(effort)","difficulty":"\(difficulty)","domain":"code","costly_risk":\(costlyRisk),"confidence":\(confidence),"sticky_guard_applied":\(sticky),"mode":"on","would_switch":true,"latency_ms":12.5}
            """
            return try JSONDecoder().decode(QWRouteTurnResult.self, from: Data(json.utf8))
        }

        let highConf = try decodeResult(effort: "xhigh", difficulty: "deep", confidence: 0.88)
        let highDecision = QWChatPolicyResolver.resolveAutoDecisionRoute(from: highConf)
        XCTAssertEqual(highDecision.effort, "xhigh")
        XCTAssertEqual(highDecision.headerValue, "deep->xhigh (0.88)")
        XCTAssertEqual(highDecision.reason, "override")
        XCTAssertTrue(highDecision.applyEffort)

        let lowConf = try decodeResult(effort: "medium", difficulty: "moderate", confidence: 0.42)
        let lowDecision = QWChatPolicyResolver.resolveAutoDecisionRoute(from: lowConf)
        XCTAssertEqual(lowDecision.effort, "medium")
        XCTAssertEqual(lowDecision.headerValue, "moderate->medium (0.42, fallback)")
        XCTAssertEqual(lowDecision.reason, "fallback")
        XCTAssertTrue(lowDecision.applyEffort)

        let risky = try decodeResult(effort: "xhigh", difficulty: "moderate", confidence: 0.45, costlyRisk: 0.85)
        let riskyDecision = QWChatPolicyResolver.resolveAutoDecisionRoute(from: risky)
        XCTAssertEqual(riskyDecision.effort, "xhigh")
        XCTAssertEqual(riskyDecision.headerValue, "moderate->xhigh (0.45)")
        XCTAssertEqual(riskyDecision.reason, "override")
        XCTAssertTrue(riskyDecision.applyEffort)

        let sticky = try decodeResult(effort: "medium", difficulty: "deep", confidence: 0.80, sticky: true)
        let stickyDecision = QWChatPolicyResolver.resolveAutoDecisionRoute(from: sticky)
        XCTAssertEqual(stickyDecision.effort, "medium")
        XCTAssertEqual(stickyDecision.headerValue, "sticky->medium (0.80)")
        XCTAssertEqual(stickyDecision.reason, "sticky")
        XCTAssertFalse(stickyDecision.applyEffort)
    }

    func testCognitiveRouteWritesServerLogEntry() async throws {
        let fm = FileManager.default
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("qwg-cog-log-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpDir) }
        let logFile = tmpDir.appendingPathComponent("server.log")

        let logger = QWServerLogger(level: .info)
        logger.configureFileSink(path: logFile.path)
        let cfg = QWEngineLifecycleActor.Config(packPath: "/dummy/model.qwp", modelName: "test-model")
        let actor = QWEngineLifecycleActor(config: cfg, logger: logger)
        let server = QWHttpServer(actor: actor, host: "127.0.0.1", port: 0, logger: logger)
        try server.start()
        defer { server.stop() }

        var boundPort: UInt16?
        for _ in 0..<40 {
            if let raw = server.cognitiveTestBoundPort, raw > 0 {
                boundPort = raw
                break
            }
            try await Task.sleep(nanoseconds: 25_000_000)
        }
        let port = try XCTUnwrap(boundPort)
        let url = try XCTUnwrap(URL(string: "http://127.0.0.1:\(port)/v1/cognitive/route"))

        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.setValue("req-cog-test-1", forHTTPHeaderField: "X-Request-ID")
        req.httpBody = Data(#"{"prompt":"hello","context_tokens":10,"current_tier":"balanced","has_tools":false,"policy":{"mode":"on","sticky_context_tokens":32768,"confidence_floor":0.7,"costly_risk_threshold":0.7}}"#.utf8)
        let (_, resp) = try await URLSession.shared.data(for: req)
        XCTAssertEqual((resp as? HTTPURLResponse)?.statusCode, 200)

        let logText = try String(contentsOf: logFile, encoding: .utf8)
        XCTAssertTrue(logText.contains("POST /v1/cognitive/route -> 200 OK"), "Expected HTTP log entry, got:\n\(logText)")
        XCTAssertTrue(logText.contains("effort="), "Expected effort detail in log entry, got:\n\(logText)")
    }

    func testBuildAutoEffortRouterPromptPreservesInitialSubstantiveTaskAcrossToolLoop() {
        let messages = [
            ChatMessage(role: "user", text: "Solve this 7-part reasoning, math, lipogram, and programming evaluation in full."),
            ChatMessage(role: "assistant", text: "Running tool checks."),
            ChatMessage(role: "tool", text: "[TIMEOUT exit_code=-1]"),
            ChatMessage(role: "assistant", text: "Retrying computation."),
            ChatMessage(role: "tool", text: "[TIMEOUT exit_code=-1]"),
            ChatMessage(role: "user", text: "resume"),
        ]
        let routed = QWChatPolicyResolver.buildAutoEffortRouterPrompt(messages: messages)
        XCTAssertNotNil(routed)
        XCTAssertTrue(routed?.contains("Prior context:") == true)
        XCTAssertTrue(routed?.contains("7-part reasoning, math, lipogram") == true)
        XCTAssertTrue(routed?.contains("[TIMEOUT exit_code=-1]") == true)
        XCTAssertTrue(routed?.contains("Current request:\nresume") == true)
    }

    func testResolveAutoDecisionRoutePreservesFallbackEffortOnLowConfidence() throws {
        let json = """
        {"recommended_tier":"balanced","recommended_effort":"medium","difficulty":"moderate","domain":"tool","costly_risk":0.31,"confidence":0.48,"sticky_guard_applied":false,"mode":"on","would_switch":false,"latency_ms":10.0}
        """
        let lowConf = try JSONDecoder().decode(QWRouteTurnResult.self, from: Data(json.utf8))

        let preserved = QWChatPolicyResolver.resolveAutoDecisionRoute(from: lowConf, fallbackEffort: "xhigh")
        XCTAssertEqual(preserved.effort, "xhigh")
        XCTAssertEqual(preserved.reason, "fallback")
        XCTAssertEqual(preserved.headerValue, "moderate->xhigh (0.48, fallback)")
        XCTAssertTrue(preserved.applyEffort)

        let autoDefault = QWChatPolicyResolver.resolveAutoDecisionRoute(from: lowConf, fallbackEffort: "auto")
        XCTAssertEqual(autoDefault.effort, "medium")
        XCTAssertEqual(autoDefault.reason, "fallback")

        let highJson = """
        {"recommended_tier":"fast","recommended_effort":"low","difficulty":"moderate","domain":"general","costly_risk":0.1,"confidence":0.92,"sticky_guard_applied":false,"mode":"on","would_switch":true,"latency_ms":10.0}
        """
        let highConf = try JSONDecoder().decode(QWRouteTurnResult.self, from: Data(highJson.utf8))
        let overridden = QWChatPolicyResolver.resolveAutoDecisionRoute(from: highConf, fallbackEffort: "xhigh")
        XCTAssertEqual(overridden.effort, "low")
        XCTAssertEqual(overridden.reason, "override")
    }

    func testNormalizeReasoningEffortAutoAndDefaultDelegateToFallback() {
        XCTAssertEqual(QWChatPolicyResolver.normalizeReasoningEffort("auto", fallback: "xhigh"), "xhigh")
        XCTAssertEqual(QWChatPolicyResolver.normalizeReasoningEffort("default", fallback: "xhigh"), "xhigh")
        XCTAssertEqual(QWChatPolicyResolver.normalizeReasoningEffort("auto", fallback: "low"), "low")
        XCTAssertEqual(QWChatPolicyResolver.normalizeReasoningEffort("auto", fallback: "medium"), "medium")
        XCTAssertEqual(QWChatPolicyResolver.normalizeReasoningEffort("auto", fallback: "auto"), "xhigh")
        XCTAssertEqual(QWChatPolicyResolver.normalizeReasoningEffort("auto", fallback: "default"), "xhigh")

        let allEfforts: Set<String> = ["low", "medium", "high", "xhigh"]
        XCTAssertEqual(QWChatPolicyResolver.normalizeReasoningEffort("auto", fallback: "xhigh", supportedEfforts: allEfforts), "xhigh")
        XCTAssertEqual(QWChatPolicyResolver.normalizeReasoningEffort("auto", fallback: "low", supportedEfforts: allEfforts), "low")
        XCTAssertEqual(QWChatPolicyResolver.normalizeReasoningEffort("auto", fallback: "auto", supportedEfforts: allEfforts), "xhigh")
        XCTAssertEqual(QWChatPolicyResolver.normalizeReasoningEffort("default", fallback: "auto", supportedEfforts: allEfforts), "xhigh")

        let noXHigh: Set<String> = ["low", "medium", "high"]
        XCTAssertEqual(QWChatPolicyResolver.normalizeReasoningEffort("auto", fallback: "xhigh", supportedEfforts: noXHigh), "high")
    }

    func testStickyGuardHeaderReportsPreservedTemplateEffortAndBudget() throws {
        let json = """
        {"recommended_tier":"balanced","recommended_effort":"medium","difficulty":"moderate","domain":"code","costly_risk":0.2,"confidence":0.80,"sticky_guard_applied":true,"mode":"on","would_switch":true,"latency_ms":12.5}
        """
        let sticky = try JSONDecoder().decode(QWRouteTurnResult.self, from: Data(json.utf8))
        let mismatch = QWChatPolicyResolver.resolveAutoDecisionRoute(from: sticky, fallbackEffort: "xhigh")
        XCTAssertEqual(mismatch.effort, "medium")
        XCTAssertEqual(mismatch.headerValue, "sticky->xhigh (0.80, budget=medium)")
        XCTAssertEqual(mismatch.reason, "sticky")
        XCTAssertFalse(mismatch.applyEffort)

        let autoFallback = QWChatPolicyResolver.resolveAutoDecisionRoute(from: sticky, fallbackEffort: "auto")
        XCTAssertEqual(autoFallback.headerValue, "sticky->xhigh (0.80, budget=medium)")

        let same = QWChatPolicyResolver.resolveAutoDecisionRoute(from: sticky, fallbackEffort: "medium")
        XCTAssertEqual(same.headerValue, "sticky->medium (0.80)")
        XCTAssertFalse(same.applyEffort)
    }

    func testEstimateContextTokensIncludesReasoningToolCallsToolsAndMedia() throws {
        let bigText = String(repeating: "a", count: 80_000)
        let imgContent = try JSONDecoder().decode(
            ChatMessageContent.self,
            from: Data(#"[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},{"type":"text","text":"look"}]"#.utf8)
        )
        let req = ChatCompletionRequest(
            messages: [
                ChatMessage(role: "user", content: imgContent),
                ChatMessage(
                    role: "assistant",
                    content: ChatMessageContent(string: "ok"),
                    toolCalls: [ToolCall(id: "tc_1", function: ToolCallFunction(name: "run", arguments: bigText))],
                    reasoningContent: bigText
                ),
            ],
            tools: [.object([("type", .string("function")), ("description", .string(bigText))])]
        )
        let est = QWChatPolicyResolver.estimateContextTokens(for: req)
        XCTAssertGreaterThan(est, 60_000)

        let plain = ChatCompletionRequest(messages: [ChatMessage(role: "user", text: "hi")])
        XCTAssertLessThan(QWChatPolicyResolver.estimateContextTokens(for: plain), 10)
    }

    func testSessionStickyEffortStoreLockTemplateIfAbsentAndSidecarLoadTransition() async throws {
        let store = QWSessionStickyEffortStore()
        store.lockTemplateIfAbsent(key: "s1", templateEffort: "xhigh")
        let locked = try XCTUnwrap(store.lookup(key: "s1"))
        XCTAssertNil(locked.effort)
        XCTAssertEqual(locked.templateEffort, "xhigh")
        XCTAssertTrue(locked.budgetOnly)

        store.lockTemplateIfAbsent(key: "s1", templateEffort: "low")
        XCTAssertEqual(store.lookup(key: "s1")?.templateEffort, "xhigh")

        store.store(key: "s1", effort: "low", templateEffort: "xhigh", budgetOnly: true)
        store.lockTemplateIfAbsent(key: "s1", templateEffort: "medium")
        let stored = try XCTUnwrap(store.lookup(key: "s1"))
        XCTAssertEqual(stored.effort, "low")
        XCTAssertEqual(stored.templateEffort, "xhigh")
        XCTAssertTrue(stored.budgetOnly)

        // Sidecar unloaded on Turn 1 locks the template effort so a mid-session load stays budgetOnly.
        let logger = QWServerLogger(level: .info)
        let cfg = QWEngineLifecycleActor.Config(
            packPath: "/dummy/model.qwp", modelName: "test-model", reasoningEffort: "xhigh"
        )
        let actor = QWEngineLifecycleActor(config: cfg, logger: logger)
        let server = QWHttpServer(actor: actor, host: "127.0.0.1", port: 0, logger: logger)
        let req = ChatCompletionRequest(
            messages: [ChatMessage(role: "user", text: "hello")],
            reasoningEffort: "auto",
            sessionId: "sess-mid-load"
        )
        let trace = QWRequestTraceContext(
            method: "POST", route: "/v1/chat/completions", client: "test",
            requestId: "r1", sessionId: "sess-mid-load"
        )
        let turn1 = await server.resolveAutoReasoningEffortIfNeeded(req, trace: trace, defaultEffort: "xhigh")
        XCTAssertNil(turn1.decisionRoute)
        XCTAssertFalse(turn1.appliedAutoEffort)
        let entry = try XCTUnwrap(server.stickyEffortStore.lookup(key: "session:sess-mid-load|test-model|"))
        XCTAssertNil(entry.effort)
        XCTAssertEqual(entry.templateEffort, "xhigh")
        XCTAssertTrue(entry.budgetOnly)
    }

    func testResolveAutoSamplingBucketAndCallerPrecedence() throws {
        func route(domain: String, difficulty: String, confidence: Double = 0.85, mode: String = "on") throws -> QWRouteTurnResult {
            let json = """
            {"recommended_tier":"balanced","recommended_effort":"medium","difficulty":"\(difficulty)","domain":"\(domain)","costly_risk":0.2,"confidence":\(confidence),"sticky_guard_applied":false,"mode":"\(mode)","would_switch":true,"latency_ms":10.0}
            """
            return try JSONDecoder().decode(QWRouteTurnResult.self, from: Data(json.utf8))
        }

        let code = QWChatPolicyResolver.resolveAutoSamplingBucket(from: try route(domain: "code", difficulty: "moderate"), hasTools: false)
        XCTAssertEqual(code, .init(temperature: 0.2, topP: 0.95, label: "precise"))
        let math = QWChatPolicyResolver.resolveAutoSamplingBucket(from: try route(domain: "math", difficulty: "deep"), hasTools: false)
        XCTAssertEqual(math, .init(temperature: 0.2, topP: 0.95, label: "precise"))
        let tools = QWChatPolicyResolver.resolveAutoSamplingBucket(from: try route(domain: "creative", difficulty: "moderate"), hasTools: true)
        XCTAssertEqual(tools, .init(temperature: 0.2, topP: 0.95, label: "precise"))
        let creative = QWChatPolicyResolver.resolveAutoSamplingBucket(from: try route(domain: "creative", difficulty: "moderate"), hasTools: false)
        XCTAssertEqual(creative, .init(temperature: 0.8, topP: 0.95, label: "creative"))
        let deep = QWChatPolicyResolver.resolveAutoSamplingBucket(from: try route(domain: "general", difficulty: "deep"), hasTools: false)
        XCTAssertEqual(deep, .init(temperature: 0.5, topP: 0.95, label: "reasoning"))
        let balanced = QWChatPolicyResolver.resolveAutoSamplingBucket(from: try route(domain: "general", difficulty: "moderate"), hasTools: false)
        XCTAssertEqual(balanced, .init(temperature: 0.4, topP: 0.95, label: "balanced"))
        XCTAssertNil(QWChatPolicyResolver.resolveAutoSamplingBucket(from: try route(domain: "code", difficulty: "deep", confidence: 0.5), hasTools: false))
        XCTAssertNil(QWChatPolicyResolver.resolveAutoSamplingBucket(from: try route(domain: "code", difficulty: "deep", mode: "off"), hasTools: false))

        let unset = ChatCompletionRequest(messages: [ChatMessage(role: "user", text: "hi")])
        let applied = unset.withResolvedReasoningEffort("medium", autoTemperature: 0.2, autoTopP: 0.95)
        XCTAssertEqual(applied.temperature, 0.2)
        XCTAssertEqual(applied.topP, 0.95)

        let explicitTemp = ChatCompletionRequest(messages: [ChatMessage(role: "user", text: "hi")], temperature: 0.7)
        let keptTemp = explicitTemp.withResolvedReasoningEffort("medium", autoTemperature: 0.2, autoTopP: 0.95)
        XCTAssertEqual(keptTemp.temperature, 0.7)
        XCTAssertNil(keptTemp.topP)

        let explicitTopP = ChatCompletionRequest(messages: [ChatMessage(role: "user", text: "hi")], topP: 0.85)
        let keptTopP = explicitTopP.withResolvedReasoningEffort("medium", autoTemperature: 0.2, autoTopP: 0.95)
        XCTAssertNil(keptTopP.temperature)
        XCTAssertEqual(keptTopP.topP, 0.85)

        // Q6: High-temperature calibrated models (>= 0.8) and greedy servers (<= 0.0) inherit defaults unmodified.
        XCTAssertNil(QWChatPolicyResolver.resolveAutoSamplingBucket(
            from: try route(domain: "code", difficulty: "deep"), hasTools: true, baseTemperature: 1.0
        ))
        XCTAssertNil(QWChatPolicyResolver.resolveAutoSamplingBucket(
            from: try route(domain: "general", difficulty: "moderate"), hasTools: false, baseTemperature: 0.8
        ))
        XCTAssertNil(QWChatPolicyResolver.resolveAutoSamplingBucket(
            from: try route(domain: "code", difficulty: "deep"), hasTools: true, baseTemperature: 0.0
        ))
        // Mid-temperature models (< 0.8) floor precise buckets relative to baseTemperature instead of 0.2.
        let midPrecise = QWChatPolicyResolver.resolveAutoSamplingBucket(
            from: try route(domain: "code", difficulty: "moderate"), hasTools: true, baseTemperature: 0.6
        )
        XCTAssertEqual(midPrecise, .init(temperature: 0.42, topP: 0.95, label: "precise"))
    }
}
