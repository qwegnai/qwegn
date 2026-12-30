// QWThinkingLoopAndSafetyCapTests.swift — Tests effort-derived thinking safety ceilings,
// guaranteed tool output reserves, downward context clamping, and <think> paraphrase loop-breaking.

import Foundation
import XCTest
@testable import QWCore
@testable import QWHead
@testable import QWServer
@testable import QWToken

final class QWThinkingLoopAndSafetyCapTests: XCTestCase {
    private let sampleTool: QWJson = .object([
        ("type", .string("function")),
        ("function", .object([
            ("name", .string("edit_file")),
            ("parameters", .object([
                ("type", .string("object")),
                ("properties", .object([("path", .object([("type", .string("string"))]))])),
            ])),
        ])),
    ])

    func testTemplateNativeReasoningEffortSafetyCapsAndToolReserve() throws {
        func makeReq(maxTokens: Int, effort: String?, withTools: Bool = true, budget: Int? = nil) -> ChatCompletionRequest {
            ChatCompletionRequest(
                messages: [ChatMessage(role: "user", text: "Fix the bug")],
                tools: withTools ? [sampleTool] : nil,
                maxTokens: maxTokens,
                enableThinking: true,
                reasoningEffort: effort,
                reasoningBudget: budget
            )
        }

        // Q5: Template-native reasoning_effort applies effort-derived safety caps instead of 16,128 runaway.
        let pLow = QWChatPolicyResolver.resolveThinkingPolicy(
            for: makeReq(maxTokens: 16_384, effort: "low"),
            defaultEnableThinking: true, defaultMaxTokens: 512, templateHandlesReasoningEffort: true
        )
        XCTAssertEqual(pLow.thinkingBudget, 1024)

        let pMed = QWChatPolicyResolver.resolveThinkingPolicy(
            for: makeReq(maxTokens: 16_384, effort: "medium"),
            defaultEnableThinking: true, defaultMaxTokens: 512, templateHandlesReasoningEffort: true
        )
        XCTAssertEqual(pMed.thinkingBudget, 2048)

        let pHigh = QWChatPolicyResolver.resolveThinkingPolicy(
            for: makeReq(maxTokens: 16_384, effort: "high"),
            defaultEnableThinking: true, defaultMaxTokens: 512, templateHandlesReasoningEffort: true
        )
        XCTAssertEqual(pHigh.thinkingBudget, 6144)

        let pXHigh = QWChatPolicyResolver.resolveThinkingPolicy(
            for: makeReq(maxTokens: 16_384, effort: "xhigh"),
            defaultEnableThinking: true, defaultMaxTokens: 512, templateHandlesReasoningEffort: true
        )
        XCTAssertEqual(pXHigh.thinkingBudget, 10240)

        // Default server effort applies when request omits reasoning_effort on native-effort templates.
        let pDefaultXHigh = QWChatPolicyResolver.resolveThinkingPolicy(
            for: makeReq(maxTokens: 16_384, effort: nil),
            defaultEnableThinking: true, defaultMaxTokens: 512,
            templateHandlesReasoningEffort: true, defaultReasoningEffort: "xhigh"
        )
        XCTAssertEqual(pDefaultXHigh.thinkingBudget, 10240)

        // "auto" with unloaded sidecar must NOT silently clamp to 2048; reserves >= 2048 tool tokens at 16,384.
        let pAutoOff = QWChatPolicyResolver.resolveThinkingPolicy(
            for: makeReq(maxTokens: 16_384, effort: "auto"),
            defaultEnableThinking: true, defaultMaxTokens: 512, templateHandlesReasoningEffort: true
        )
        XCTAssertEqual(pAutoOff.thinkingBudget, 14_336)

        // Tool-call requests at max_tokens=2048 guarantee >= 1024 post-</think> tokens.
        let pTools2K = QWChatPolicyResolver.resolveThinkingPolicy(
            for: makeReq(maxTokens: 2048, effort: "xhigh", withTools: true),
            defaultEnableThinking: true, defaultMaxTokens: 512, templateHandlesReasoningEffort: true
        )
        XCTAssertEqual(pTools2K.thinkingBudget, 1024)

        // Explicit reasoning_budget always takes precedence.
        let pExplicit = QWChatPolicyResolver.resolveThinkingPolicy(
            for: makeReq(maxTokens: 16_384, effort: "low", budget: 3333),
            defaultEnableThinking: true, defaultMaxTokens: 512, templateHandlesReasoningEffort: true
        )
        XCTAssertEqual(pExplicit.thinkingBudget, 3333)
    }

    func testResolveActiveConstraintClampsStrictlyDownwardOnContextShrink() throws {
        let tok = try makeByteLevelTokenizer()
        let tpl = try QWChatTemplate(source: """
        {%- if reasoning_effort == 'low' -%}LOW{%- else -%}HIGH{%- endif -%}
        {%- for m in messages -%}{{ m['role'] }}:{{ m['content'] }}{%- endfor -%}<think>
        """)
        let cfg = QWEngineLifecycleActor.Config(
            packPath: "/dummy/model.qwp", modelName: "test", enableThinking: true, reasoningEffort: "xhigh"
        )

        // 1. Tighter effort cap (low=1024) must NOT be raised when clampedMaxNew=8192 (reserve=7168).
        let lowReq = ChatCompletionRequest(
            messages: [ChatMessage(role: "user", text: "hi")],
            maxTokens: 16_384, enableThinking: true, reasoningEffort: "low"
        )
        let prepLow = try QWChatTurnPreparer.preparePrompt(
            request: lowReq, config: cfg, chatTemplate: tpl, tokenizer: tok,
            vocabularySize: 262, supportsTokenConstraints: true, effectiveMaxNewTokens: 16_384
        )
        XCTAssertEqual(prepLow.thinkingBudget, 1024)
        let keptLow = QWChatPolicyResolver.resolveActiveConstraint(
            prepared: prepLow, request: lowReq, didHealPeel: false, healConstraint: prepLow.activeConstraint,
            requestedMaxNew: 16_384, clampedMaxNew: 8192,
            tokenizer: tok, vocabularySize: 262, supportsTokenConstraints: true
        )
        XCTAssertTrue(keptLow as AnyObject === prepLow.activeConstraint as AnyObject)

        // 2. Explicit xhigh (10240) MUST clamp downward when context shrinks clampedMaxNew to 2048.
        let xhighReq = ChatCompletionRequest(
            messages: [ChatMessage(role: "user", text: "hi")],
            tools: [sampleTool], maxTokens: 16_384, enableThinking: true, reasoningEffort: "xhigh"
        )
        let prepXHigh = try QWChatTurnPreparer.preparePrompt(
            request: xhighReq, config: cfg, chatTemplate: tpl, tokenizer: tok,
            vocabularySize: 262, supportsTokenConstraints: true, effectiveMaxNewTokens: 16_384
        )
        XCTAssertEqual(prepXHigh.thinkingBudget, 10240)
        let clampedXHigh = try XCTUnwrap(QWChatPolicyResolver.resolveActiveConstraint(
            prepared: prepXHigh, request: xhighReq, didHealPeel: false, healConstraint: prepXHigh.activeConstraint,
            requestedMaxNew: 16_384, clampedMaxNew: 2048,
            tokenizer: tok, vocabularySize: 262, supportsTokenConstraints: true
        ) as? QWThinkingBudgetConstraint)
        XCTAssertFalse(clampedXHigh === prepXHigh.activeConstraint as AnyObject)
    }

    func testParaphraseLoopBreakerForcesEarlyCloseInThinkingBudgetConstraint() throws {
        let clauses = [
            "OK, I will call edit_file now.\n",
            "Actually, let me double check the arguments first.\n",
            "Making the call to edit_file right now.\n",
            "Wait, let me reconsider the exact line numbers.\n",
            "Let me invoke edit_file with those changes.\n",
            "Hold on, let me verify the context once more.\n",
        ]
        var pieces: [String?] = ["\n", "\n\n", "</think>"]
        let nlId = 0, doubleNLId = 1, endThinkId = 2
        var clauseTokenIds: [[Int]] = []
        for clause in clauses {
            var ids: [Int] = []
            for word in clause.split(separator: " ", omittingEmptySubsequences: false) {
                let piece = ids.isEmpty ? String(word) : (" " + String(word))
                let tokId = pieces.count
                pieces.append(piece)
                ids.append(tokId)
            }
            clauseTokenIds.append(ids)
        }
        let table = QWJSONTokenTable(tokenBytes: pieces.map { $0.map { Array($0.utf8) } }, vocabulary: pieces.count)
        let constraint = QWThinkingBudgetConstraint(
            maxThinkingTokens: 10_240,
            endThinkTokenId: endThinkId,
            vocabularySize: pieces.count,
            table: table,
            newlineTokenId: nlId,
            postEndThinkTokenIds: [doubleNLId],
            softCloseGraceTokens: 32
        )

        var accepted = 0
        var tripped = false
        // Strictly non-periodic sequence (LFSR-like mixing over 6 clauses) exercising clauseNoveltyCollapse.
        var lfsr: UInt32 = 0xACE1
        for _ in 0..<120 {
            let bit = ((lfsr >> 0) ^ (lfsr >> 2) ^ (lfsr >> 3) ^ (lfsr >> 5)) & 1
            lfsr = (lfsr >> 1) | (bit << 15)
            let seq = clauseTokenIds[Int(lfsr) % clauses.count]
            for tok in seq {
                if let allowed = try constraint.allowedTokens() {
                    XCTAssertTrue(allowed == [nlId] || allowed == [endThinkId])
                    tripped = true
                    break
                }
                try constraint.accept(tok)
                accepted += 1
            }
            if tripped { break }
        }
        XCTAssertTrue(tripped, "paraphrastic hesitation loop must force </think> well before 10,240 tokens")
        XCTAssertLessThan(accepted, 1_500)
        XCTAssertEqual(constraint.triggeredLoopBreakReason, .clauseNoveltyCollapse)
        XCTAssertFalse(constraint.isUnconstrainedNow)

        // Speculative probe inherits tripped force-close state without mutating live constraint.
        let probe = try XCTUnwrap(constraint.makeSpeculativeProbe())
        XCTAssertEqual(try probe.allowedTokens(), try constraint.allowedTokens())

        // Complete forced close sequence -> hands off cleanly to post-</think> output.
        if try constraint.allowedTokens() == [nlId] {
            try constraint.accept(nlId)
        }
        XCTAssertEqual(try constraint.allowedTokens(), [endThinkId])
        try constraint.accept(endThinkId)
        XCTAssertEqual(try constraint.allowedTokens(), [doubleNLId])
        try constraint.accept(doubleNLId)
        XCTAssertNil(try constraint.allowedTokens())
        XCTAssertTrue(constraint.isUnconstrainedNow)
    }

    func testLoopDetectorDistinguishesExactPeriodicLongLoopsAndHealthyReasoning() {
        // 1. Exact periodic tail (period ~56 bytes repeated 5x >= 4x).
        let periodicUnit = "Let me check the file path carefully before calling edit_file. "
        let periodicText = String(repeating: "Initial analysis step with unique context. ", count: 70)
            + String(repeating: periodicUnit, count: 5)
        let periodicBytes = Array(periodicText.utf8)
        XCTAssertEqual(
            QWThinkingLoopDetector.detect(tailUTF8: periodicBytes, totalThinkingBytes: periodicBytes.count),
            .exactPeriodicTail
        )

        // 2. Long reasoning (> 16 KiB) with low 3-gram uniqueness triggers longReasoning3GramCollapse.
        let vocab = [
            "check", "verify", "confirm", "inspect", "review", "double",
            "path", "file", "line", "edit", "patch", "call",
        ]
        var longLoopParts: [String] = []
        for i in 0..<260 {
            let a = vocab[i % 6]
            let b = vocab[6 + (i % 6)]
            let c = vocab[(i * 3) % 6]
            longLoopParts.append("Step \(i): \(a) the \(b) and \(c) the \(b) before making the tool call now")
        }
        let longLoopText = longLoopParts.joined(separator: ", ")
        let longLoopBytes = Array(longLoopText.utf8)
        XCTAssertGreaterThanOrEqual(longLoopBytes.count, QWThinkingLoopDetector.longReasoningMinBytes)
        let longReason = QWThinkingLoopDetector.detect(tailUTF8: longLoopBytes, totalThinkingBytes: longLoopBytes.count)
        XCTAssertNotNil(longReason)

        // 3. Healthy long diverse reasoning (> 22 KiB, > 200 distinct clauses) must NOT false-trigger.
        var healthyLines: [String] = []
        for i in 0..<240 {
            healthyLines.append(
                "Observation \(i): subsystem_\(i) module_\(i * 7 + 3) allocates buffer_\(i * 13 + 5) "
                + "at offset_\(i * 19 + 11) with invariant_\(i * 23 + 17) verified against spec_\(i * 29 + 2)."
            )
        }
        let healthyText = healthyLines.joined(separator: "\n")
        let healthyBytes = Array(healthyText.utf8)
        XCTAssertGreaterThan(healthyBytes.count, 22_000)
        XCTAssertNil(
            QWThinkingLoopDetector.detect(tailUTF8: healthyBytes, totalThinkingBytes: healthyBytes.count),
            "diverse non-looping reasoning must never trigger false loop-break"
        )
    }

    private func makeByteLevelTokenizer() throws -> QWTokenizer {
        var vocabMap: [String: Int] = [:]
        var nextExtra = 256
        for b in 0..<256 {
            let direct = (33...126).contains(b) || (161...172).contains(b) || (174...255).contains(b)
            let cp = direct ? b : nextExtra
            if !direct { nextExtra += 1 }
            vocabMap[String(UnicodeScalar(cp)!)] = b
        }
        let tokObj: [String: Any] = [
            "version": "1.0",
            "pre_tokenizer": [
                "type": "Sequence",
                "pretokenizers": [
                    ["type": "Split", "pattern": ["Regex": "[^\\s]+"], "behavior": "Isolated", "invert": false],
                    ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false],
                ],
            ],
            "model": ["type": "BPE", "vocab": vocabMap, "merges": [[String]]()],
            "added_tokens": [
                ["id": 260, "content": "<think>", "special": true, "normalized": false],
                ["id": 261, "content": "</think>", "special": true, "normalized": false],
            ],
        ]
        return try QWTokenizer(json: try JSONSerialization.data(withJSONObject: tokObj))
    }
}
