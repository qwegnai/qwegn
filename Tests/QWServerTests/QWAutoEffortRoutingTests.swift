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
}
