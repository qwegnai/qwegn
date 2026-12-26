// QWCrossDialectToolAndThinkTests.swift — Cross-dialect parity tests for
// think tags, tool-call envelopes, constraints, WebUI splitters, and streaming.

import Foundation
import Testing
@testable import QWCore
@testable import QWHead
@testable import QWServer
@testable import QWToken

private func makeMockTokenTable(vocab: [String]) -> (QWJSONTokenTable, [String: Int]) {
    var byText: [String: Int] = [:]
    var bytes: [[UInt8]?] = []
    for (idx, piece) in vocab.enumerated() {
        byText[piece] = idx
        bytes.append(Array(piece.utf8))
    }
    let table = QWJSONTokenTable(tokenBytes: bytes, vocabulary: bytes.count)
    return (table, byText)
}

@Suite("Cross-Dialect Think & Tool Parity")
struct QWCrossDialectToolAndThinkTests {

    @Test("All think close tags recognized uniformly")
    func testThinkCloseTagPredicate() {
        for tag in ["</think>", "</think:opensource>", "</ernie:think>", "[/THINK]"] {
            #expect(QWChatStreamParser.isThinkCloseTag(tag), "Expected \(tag) to be recognized")
        }
        for bad in ["<think>", "[THINK]", "</", "</>", "[/]"] {
            #expect(!QWChatStreamParser.isThinkCloseTag(bad), "Did not expect \(bad) to match")
        }
    }

    @Test("QWChatStreamParser handles all think dialects across split chunks")
    func testStreamParserAllThinkDialects() {
        let cases: [(open: String, close: String)] = [
            ("<think>", "</think>"),
            ("<think:opensource>", "</think:opensource>"),
            ("<ernie:think>", "</ernie:think>"),
            ("[THINK]", "[/THINK]"),
        ]
        for pair in cases {
            let parser = QWChatStreamParser(
                startsInReasoning: false,
                allowToolCalls: true,
                allowReasoningTags: true,
                thinkTags: QWChatStreamParser.thinkTags(prioritizing: pair)
            )
            let full = "\(pair.open)step 1\nstep 2\(pair.close)\nfinal answer"
            var streamedReasoning = ""
            var streamedContent = ""
            for ch in full {
                for delta in parser.feed(String(ch)) {
                    switch delta {
                    case .reasoning(let s): streamedReasoning += s
                    case .content(let s): streamedContent += s
                    }
                }
            }
            for delta in parser.finish() {
                switch delta {
                case .reasoning(let s): streamedReasoning += s
                case .content(let s): streamedContent += s
                }
            }
            #expect(streamedReasoning.contains("step 1"))
            #expect(streamedReasoning.contains("step 2"))
            #expect(streamedContent.trimmingCharacters(in: .whitespacesAndNewlines) == "final answer")
        }
    }

    @Test("QWToolCallParser parses zero-arg and multi-call across all known envelopes with thinking ON")
    func testAllEnvelopesZeroArgMultiCallThinkingOn() {
        let tools: [QWJson] = [
            .object([
                ("type", .string("function")),
                ("function", .object([
                    ("name", .string("list_files")),
                    ("parameters", .object([("type", .string("object")), ("properties", .object([]))])),
                ])),
            ]),
            .object([
                ("type", .string("function")),
                ("function", .object([
                    ("name", .string("get_weather")),
                    ("parameters", .object([
                        ("type", .string("object")),
                        ("properties", .object([("city", .object([("type", .string("string"))]))])),
                    ])),
                ])),
            ]),
        ]

        let samples: [(QWToolCallEnvelope, String, Int)] = [
            (.standard, "<think>hmm</think><tool_call><function=list_files></function><function=get_weather><parameter=city>Paris</parameter></function></tool_call>", 2),
            (.ernie, "<ernie:think>hmm</ernie:think><ernie:tool_call>{\"name\":\"list_files\",\"arguments\":{}}</ernie:tool_call><ernie:tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</ernie:tool_call>", 2),
            (.gcml, "<think>hmm</think><｜GCML｜tool_calls><｜GCML｜invoke name=\"list_files\"></｜GCML｜invoke><｜GCML｜invoke name=\"get_weather\"><｜GCML｜parameter name=\"city\" string=\"true\">Paris</｜GCML｜parameter></｜GCML｜invoke></｜GCML｜tool_calls>", 2),
            (.dsmlSpaced, "<think>hmm</think><｜DSML｜ calls><｜DSML｜ invoke name=\"list_files\"></｜DSML｜ invoke><｜DSML｜ invoke name=\"get_weather\"><｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>", 2),
            (.mistral, "[THINK]hmm[/THINK][TOOL_CALLS]list_files[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}", 2),
            (.atem, "<think>hmm</think><atem:function_calls><atem:invoke name=\"list_files\"/><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Paris</atem:parameter></atem:invoke></atem:function_calls>", 2),
            (.hyV4, "<think:opensource>hmm</think:opensource><tool_calls:opensource><tool_call:opensource>list_files</tool_call:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource></tool_call:opensource></tool_calls:opensource>", 2),
        ]

        for (env, wire, expectedCount) in samples {
            let parsed = QWToolCallParser.parse(
                text: wire,
                tools: tools,
                startsInThinking: false,
                toolEnvelopes: QWToolCallEnvelope.envelopes(prioritizing: env)
            )
            #expect(parsed.reasoningContent == "hmm", "reasoning mismatch for \(env.openTag)")
            let calls = parsed.toolCalls ?? []
            #expect(calls.count == expectedCount, "call count mismatch for \(env.openTag): got \(calls)")
            if calls.count == expectedCount {
                #expect(calls[0].function.name == "list_files")
                #expect(calls[0].function.arguments == "{}")
                #expect(calls[1].function.name == "get_weather")
                #expect(calls[1].function.arguments.contains("Paris"))
            }
        }
    }

    @Test("Delimiter and stray close tag inside argument values do not truncate tool call")
    func testDelimiterInsideArgumentValues() {
        let tools: [QWJson] = [
            .object([
                ("type", .string("function")),
                ("function", .object([
                    ("name", .string("write_note")),
                    ("parameters", .object([
                        ("type", .string("object")),
                        ("properties", .object([("text", .object([("type", .string("string"))]))])),
                    ])),
                ])),
            ]),
        ]
        let hyWire = "<tool_calls:opensource><tool_call:opensource>write_note<arg_key:opensource>text</arg_key:opensource><arg_value:opensource>literal </tool_call:opensource> inside value</arg_value:opensource></tool_call:opensource></tool_calls:opensource>"
        let hyParsed = QWToolCallParser.parse(text: hyWire, tools: tools, toolEnvelopes: [.hyV4])
        #expect(hyParsed.toolCalls?.count == 1)
        #expect(hyParsed.toolCalls?.first?.function.arguments.contains("inside value") == true)

        let jsonWire = "<tool_call>{\"name\":\"write_note\",\"arguments\":{\"text\":\"a </tool_call> b\"}}</tool_call>"
        let jsonParsed = QWToolCallParser.parse(text: jsonWire, tools: tools, toolEnvelopes: [.standard])
        #expect(jsonParsed.toolCalls?.count == 1)
        #expect(jsonParsed.toolCalls?.first?.function.arguments.contains("b") == true)
    }

    @Test("QWToolCallConstraint guards JSON and XML parameter bodies and supports DSML/atem")
    func testToolCallConstraintBodyGuardsAndDialects() throws {
        let vocab = [
            "<|end|>", "<tool_call>", "</tool_call>",
            "{", "}", "\"name\":\"", "write_note", "\",\"arguments\":{\"text\":\"",
            "hello ", " world", "\"}}",
            "<｜DSML｜ calls>", "</｜DSML｜ calls>",
            "<｜DSML｜ invoke", " name=\"write_note\">",
            "<｜DSML｜ parameter", " name=\"text\" string=\"true\">",
            "</｜DSML｜", " calls>",
            "abc", "</｜DSML｜ parameter>", "</｜DSML｜ invoke>",
        ]
        let (table, ids) = makeMockTokenTable(vocab: vocab)
        let tools: [QWJson] = [
            .object([
                ("type", .string("function")),
                ("function", .object([
                    ("name", .string("write_note")),
                    ("parameters", .object([
                        ("type", .string("object")),
                        ("properties", .object([("text", .object([("type", .string("string"))]))])),
                    ])),
                ])),
            ]),
        ]
        guard let cJson = QWToolCallConstraint(
            tools: tools, forcedToolName: nil, table: table,
            toolCallOpenTokens: [ids["<tool_call>"]!], toolCallEndToken: ids["</tool_call>"]!,
            toolCallCloseTag: "</tool_call>", requireToolCall: false
        ) else {
            Issue.record("Failed to construct JSON QWToolCallConstraint")
            return
        }
        try cJson.accept(ids["<tool_call>"]!)
        #expect(!cJson.isUnconstrainedNow)
        for p in ["{", "\"name\":\"", "write_note", "\",\"arguments\":{\"text\":\"", "hello ", "</tool_call>"] {
            try cJson.accept(ids[p]!)
        }
        #expect(!cJson.isUnconstrainedNow)
        for p in [" world", "\"}}"] {
            try cJson.accept(ids[p]!)
        }
        try cJson.accept(ids["</tool_call>"]!)
        #expect(cJson.isUnconstrainedNow)

        guard let cDsml = QWToolCallConstraint(
            tools: tools, forcedToolName: nil, table: table,
            toolCallOpenTokens: [ids["<｜DSML｜ calls>"]!], toolCallEndToken: ids["</｜DSML｜ calls>"]!,
            toolCallCloseTag: "</｜DSML｜ calls>", requireToolCall: false
        ) else {
            Issue.record("Failed to construct DSML QWToolCallConstraint")
            return
        }
        try cDsml.accept(ids["<｜DSML｜ calls>"]!)
        try cDsml.accept(ids["<｜DSML｜ invoke"]!)
        try cDsml.accept(ids[" name=\"write_note\">"]!)
        try cDsml.accept(ids["<｜DSML｜ parameter"]!)
        try cDsml.accept(ids[" name=\"text\" string=\"true\">"]!)
        try cDsml.accept(ids["</｜DSML｜"]!)
        try cDsml.accept(ids[" calls>"]!)
        try cDsml.accept(ids["<｜DSML｜ invoke"]!)
        try cDsml.accept(ids[" name=\"write_note\">"]!)
        #expect(!cDsml.isUnconstrainedNow)
        #expect(try cDsml.allowedTokens() == nil)
        try cDsml.accept(ids["</｜DSML｜ parameter>"]!)
        try cDsml.accept(ids["</｜DSML｜ invoke>"]!)
        try cDsml.accept(ids["</｜DSML｜ calls>"]!)
        #expect(cDsml.isUnconstrainedNow)
    }

    @Test("QWStructuredOutputConstraint detects multi-token non-standard think close tag")
    func testStructuredOutputMultiTokenThinkClose() throws {
        let vocab = ["[/", "THINK", "]", "{", "\"ok\"", ":", "true", "}", "<|end|>"]
        let (table, ids) = makeMockTokenTable(vocab: vocab)
        let schema: QWJson = .object([
            ("type", .string("object")),
            ("properties", .object([("ok", .object([("type", .string("boolean"))]))])),
            ("required", .array([.string("ok")])),
        ])
        let grammar = try QWJSONGrammar.compile(schema: schema)
        let constraint = QWStructuredOutputConstraint(
            grammar: grammar, table: table, stopTokens: [ids["<|end|>"]!],
            startsInThinking: true, endThinkToken: nil, endThinkCloseTag: "[/THINK]"
        )
        #expect(try constraint.allowedTokens() == nil)
        try constraint.accept(ids["[/"]!)
        try constraint.accept(ids["THINK"]!)
        #expect(try constraint.allowedTokens() == nil)
        try constraint.accept(ids["]"]!)
        let afterClose = try constraint.allowedTokens()
        #expect(afterClose != nil && afterClose!.contains(ids["{"]!))
    }

    @Test("WebUI JS think splitters support <think:opensource>, <ernie:think>, and [THINK]")
    func testWebUIThinkSplitters() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let presetsPath = root.appendingPathComponent("Sources/Apps/QWServer/Resources/js/chat-presets.js").path
        let markdownPath = root.appendingPathComponent("Sources/Apps/QWServer/Resources/js/markdown.js").path
        let presetsJS = try String(contentsOfFile: presetsPath, encoding: .utf8)
        let markdownJS = try String(contentsOfFile: markdownPath, encoding: .utf8)
        #expect(presetsJS.contains("<think:opensource>"))
        #expect(presetsJS.contains("<ernie:think>"))
        #expect(presetsJS.contains("[THINK]"))
        #expect(markdownJS.contains("<think:opensource>"))
        #expect(markdownJS.contains("<ernie:think>"))
        #expect(markdownJS.contains("\\[THINK\\]"))
    }

    @Test("Active dialect isolation ignores foreign </think> and </tool_call> literals")
    func testActiveDialectIsolationIgnoresForeignDelimiters() throws {
        let vocab = [
            "</ernie:think>", "<ernie:tool_call>", "</ernie:tool_call>",
            "</tool_call>", " and", "</", "think", ">",
            "{", "\"ok\"", ":", "true", "}", "<|end|>",
        ]
        let (table, ids) = makeMockTokenTable(vocab: vocab)
        let tools: [QWJson] = [
            .object([
                ("type", .string("function")),
                ("function", .object([
                    ("name", .string("write_file")),
                    ("parameters", .object([
                        ("type", .string("object")),
                        ("properties", .object([("content", .object([("type", .string("string"))]))])),
                    ])),
                ])),
            ]),
        ]
        guard let tc = QWToolCallConstraint(
            tools: tools, forcedToolName: "write_file", table: table,
            toolCallOpenTokens: [ids["<ernie:tool_call>"]!],
            toolCallEndToken: ids["</ernie:tool_call>"]!,
            toolCallCloseTag: "</ernie:tool_call>",
            requireToolCall: true, startsInThinking: true,
            endThinkToken: ids["</ernie:think>"]!, endThinkCloseTag: "</ernie:think>"
        ) else {
            Issue.record("Failed to construct ERNIE QWToolCallConstraint")
            return
        }
        let budget = QWThinkingBudgetConstraint(
            maxThinkingTokens: 64, endThinkTokenId: ids["</ernie:think>"]!,
            endThinkCloseTag: "</ernie:think>", startsInThinking: true,
            vocabularySize: vocab.count, table: table, inner: tc
        )
        for piece in ["</tool_call>", " and", "</", "think", ">", " and"] {
            try budget.accept(ids[piece]!)
            #expect(budget.isUnconstrainedNow, "foreign delimiter \(piece) must not close ERNIE thinking")
        }
        try budget.accept(ids["</ernie:think>"]!)
        #expect(!budget.isUnconstrainedNow)
        #expect(try budget.allowedTokens() == [ids["<ernie:tool_call>"]!])
        #expect(throws: QWTokenConstraintError.self) {
            try budget.accept(ids[" and"]!)
        }

        let schema: QWJson = .object([
            ("type", .string("object")),
            ("properties", .object([("ok", .object([("type", .string("boolean"))]))])),
            ("required", .array([.string("ok")])),
        ])
        let grammar = try QWJSONGrammar.compile(schema: schema)
        let jsonConstraint = QWStructuredOutputConstraint(
            grammar: grammar, table: table, stopTokens: [ids["<|end|>"]!],
            startsInThinking: true, endThinkToken: ids["</ernie:think>"]!,
            endThinkCloseTag: "</ernie:think>"
        )
        for piece in ["</", "think", ">", " and"] {
            try jsonConstraint.accept(ids[piece]!)
            #expect(try jsonConstraint.allowedTokens() == nil)
        }
        try jsonConstraint.accept(ids["</ernie:think>"]!)
        let afterClose = try jsonConstraint.allowedTokens()
        #expect(afterClose != nil && afterClose!.contains(ids["{"]!))

        let parser = QWChatStreamParser(
            startsInReasoning: true, allowToolCalls: true, allowReasoningTags: true,
            thinkTags: QWChatStreamParser.activeThinkTags(for: ("<ernie:think>", "</ernie:think>"))
        )
        _ = parser.feed("quoting </think> and more</ernie:think>done")
        _ = parser.finish()
        let parsed = parser.result(tools: nil, truncated: false)
        #expect(parsed.reasoningContent == "quoting </think> and more")
        #expect(parsed.content == "done")
    }

    @Test("Template-native reasoning_effort skips low hard cap and disables post-think double newline for tools")
    func testTemplateHandlesReasoningEffortPolicy() throws {
        let effortTpl = try QWChatTemplate(source: """
        {%- if reasoning_effort == 'low' -%}LOW{%- else -%}HIGH{%- endif -%}
        {%- for m in messages -%}{{ m['role'] }}:{{ m['content'] }}{%- endfor -%}<think>
        """)
        let singleEffortTpl = try QWChatTemplate(source: """
        {%- if reasoning_effort not in ['no_think', 'high'] -%}{{ raise_exception('bad') }}{%- endif -%}
        {%- for m in messages -%}{{ m['role'] }}:{{ m['content'] }}{%- endfor -%}<think>
        """)
        let plainTpl = try QWChatTemplate(source: "{%- for m in messages -%}{{ m['role'] }}:{{ m['content'] }}{%- endfor -%}<think>")
        #expect(effortTpl.handlesReasoningEffortInTemplate)
        #expect(!singleEffortTpl.handlesReasoningEffortInTemplate)
        #expect(!plainTpl.handlesReasoningEffortInTemplate)

        let lowReq = try JSONDecoder().decode(
            ChatCompletionRequest.self,
            from: Data(#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":1024,"enable_thinking":true,"reasoning_effort":"low"}"#.utf8)
        )
        let pNative = QWChatPolicyResolver.resolveThinkingPolicy(
            for: lowReq, defaultEnableThinking: true, defaultMaxTokens: 512, templateHandlesReasoningEffort: true
        )
        #expect(pNative.shouldThink)
        #expect(pNative.thinkingBudget == 768)

        let pCapped = QWChatPolicyResolver.resolveThinkingPolicy(
            for: lowReq, defaultEnableThinking: true, defaultMaxTokens: 512, templateHandlesReasoningEffort: false
        )
        #expect(pCapped.thinkingBudget == 256)

        let explicitReq = try JSONDecoder().decode(
            ChatCompletionRequest.self,
            from: Data(#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":1024,"enable_thinking":true,"reasoning_effort":"low","reasoning_budget":200}"#.utf8)
        )
        let pExplicit = QWChatPolicyResolver.resolveThinkingPolicy(
            for: explicitReq, defaultEnableThinking: true, defaultMaxTokens: 512, templateHandlesReasoningEffort: true
        )
        #expect(pExplicit.thinkingBudget == 200)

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
                ["id": 260, "content": "</think>", "special": true, "normalized": false],
            ],
        ]
        let tok = try QWTokenizer(json: try JSONSerialization.data(withJSONObject: tokObj))
        guard let noPost = QWChatPolicyResolver.makeThinkingBudgetConstraint(
            maxThinkingTokens: 128, endThinkTokenId: 260, endThinkCloseTag: "</think>",
            startsInThinking: true, vocabularySize: 261, tokenizer: tok,
            supportsTokenConstraints: true, inner: nil, emitPostEndThinkNewlines: false
        ) else {
            Issue.record("Failed to construct QWThinkingBudgetConstraint")
            return
        }
        let aTok = Int(UInt8(ascii: "a"))
        let nlTok = (try? tok.encode("\n", addSpecialTokens: false).first) ?? 10
        for _ in 0..<160 { try noPost.accept(aTok) }
        if try noPost.allowedTokens() == [nlTok] { try noPost.accept(nlTok) }
        try noPost.accept(260)
        #expect(try noPost.allowedTokens() == nil)
    }

    @Test("QWToolCallConstraint enforces strict zero-arg schemas across XML, DSML, and JSON")
    func testZeroArgToolSchemaEnforcement() throws {
        let vocab = [
            "<ernie:tool_call>", "</ernie:tool_call>",
            "<invoke", " name=\"list_files\">", " name=\"get_weather\">", " name=\"open_tool\">",
            "<parameter", " name=\"path\">", " ", "\n", "</invoke>",
            "<｜DSML｜ calls>", "</｜DSML｜ calls>",
            "<｜DSML｜ invoke", "</｜DSML｜ invoke>", "<｜DSML｜ parameter",
            "<tool_call>", "</tool_call>",
            "{", "}", "{}", "{ }", "\"name\":\"", "list_files", "open_tool",
            "\",\"arguments\":", "{\"path\":\"x\"}",
        ]
        let (table, ids) = makeMockTokenTable(vocab: vocab)
        let tools: [QWJson] = [
            .object([
                ("type", .string("function")),
                ("function", .object([
                    ("name", .string("list_files")),
                    ("parameters", .object([("type", .string("object")), ("properties", .object([]))])),
                ])),
            ]),
            .object([
                ("type", .string("function")),
                ("function", .object([
                    ("name", .string("get_weather")),
                    ("parameters", .object([
                        ("type", .string("object")),
                        ("properties", .object([("city", .object([("type", .string("string"))]))])),
                    ])),
                ])),
            ]),
            .object([
                ("type", .string("function")),
                ("function", .object([
                    ("name", .string("open_tool")),
                    ("parameters", .object([
                        ("type", .string("object")),
                        ("properties", .object([])),
                        ("additionalProperties", .bool(true)),
                    ])),
                ])),
            ]),
        ]
        guard let cErnie = QWToolCallConstraint(
            tools: tools, forcedToolName: nil, table: table,
            toolCallOpenTokens: [ids["<ernie:tool_call>"]!], toolCallEndToken: ids["</ernie:tool_call>"]!,
            toolCallCloseTag: "</ernie:tool_call>", requireToolCall: false
        ) else {
            Issue.record("Failed to create ERNIE constraint")
            return
        }
        try cErnie.accept(ids["<ernie:tool_call>"]!)
        try cErnie.accept(ids["<invoke"]!)
        try cErnie.accept(ids[" name=\"list_files\">"]!)
        let ernieAllowed = try cErnie.allowedTokens() ?? []
        #expect(ernieAllowed.contains(ids["</invoke>"]!))
        #expect(ernieAllowed.contains(ids[" "]!))
        #expect(!ernieAllowed.contains(ids["<parameter"]!))
        try cErnie.accept(ids["</invoke>"]!)
        try cErnie.accept(ids["</ernie:tool_call>"]!)
        #expect(cErnie.isUnconstrainedNow)

        try cErnie.accept(ids["<ernie:tool_call>"]!)
        try cErnie.accept(ids["<invoke"]!)
        try cErnie.accept(ids[" name=\"open_tool\">"]!)
        #expect(try cErnie.allowedTokens() == nil)

        guard let cDsml = QWToolCallConstraint(
            tools: tools, forcedToolName: nil, table: table,
            toolCallOpenTokens: [ids["<｜DSML｜ calls>"]!], toolCallEndToken: ids["</｜DSML｜ calls>"]!,
            toolCallCloseTag: "</｜DSML｜ calls>", requireToolCall: false
        ) else {
            Issue.record("Failed to create DSML constraint")
            return
        }
        try cDsml.accept(ids["<｜DSML｜ calls>"]!)
        try cDsml.accept(ids["<｜DSML｜ invoke"]!)
        try cDsml.accept(ids[" name=\"list_files\">"]!)
        let dsmlAllowed = try cDsml.allowedTokens() ?? []
        #expect(dsmlAllowed.contains(ids["</｜DSML｜ invoke>"]!))
        #expect(!dsmlAllowed.contains(ids["<｜DSML｜ parameter"]!))

        guard let cJson = QWToolCallConstraint(
            tools: tools, forcedToolName: nil, table: table,
            toolCallOpenTokens: [ids["<tool_call>"]!], toolCallEndToken: ids["</tool_call>"]!,
            toolCallCloseTag: "</tool_call>", requireToolCall: false
        ) else {
            Issue.record("Failed to create JSON constraint")
            return
        }
        try cJson.accept(ids["<tool_call>"]!)
        for piece in ["{", "\"name\":\"", "list_files", "\",\"arguments\":"] {
            try cJson.accept(ids[piece]!)
        }
        let jsonAllowed = try cJson.allowedTokens() ?? []
        #expect(jsonAllowed.contains(ids["{}"]!))
        #expect(jsonAllowed.contains(ids["{ }"]!))
        #expect(!jsonAllowed.contains(ids["{\"path\":\"x\"}"]!))
        try cJson.accept(ids["{}"]!)
        try cJson.accept(ids["}"]!)
        try cJson.accept(ids["</tool_call>"]!)
        #expect(cJson.isUnconstrainedNow)
    }

    @Test("StructuredOutput delegates multi-token DSML tool calls and keeps JSON mode strict")
    func testStructuredOutputDelegatesToToolCallConstraintAndScopesHeaders() throws {
        let vocab = [
            "<|end|>", "<", "｜DSML｜", " calls", ">",
            "</", " calls>", "\n", "{", "}", "get_weather",
            "<｜DSML｜ invoke", " name=\"get_weather\">", " name=\"bad_fn\">",
            "<｜DSML｜ parameter", " name=\"location\" string=\"true\">", " name=\"bogus\" string=\"true\">",
            "Tokyo", "</｜DSML｜ parameter>", "</｜DSML｜ invoke>", "</｜DSML｜ calls>",
            "\"ok\"", ":", "true",
        ]
        let (table, ids) = makeMockTokenTable(vocab: vocab)
        let tools: [QWJson] = [
            .object([
                ("type", .string("function")),
                ("function", .object([
                    ("name", .string("get_weather")),
                    ("parameters", .object([
                        ("type", .string("object")),
                        ("properties", .object([("location", .object([("type", .string("string"))]))])),
                        ("required", .array([.string("location")])),
                    ])),
                ])),
            ]),
        ]
        let schema: QWJson = .object([
            ("type", .string("object")),
            ("properties", .object([("ok", .object([("type", .string("boolean"))]))])),
            ("required", .array([.string("ok")])),
            ("additionalProperties", .bool(false)),
        ])
        let grammar = try QWJSONGrammar.compile(schema: schema)
        let openSeq = [ids["<"]!, ids["｜DSML｜"]!, ids[" calls"]!, ids[">"]!]

        guard let tc = QWToolCallConstraint(
            tools: tools, forcedToolName: nil, table: table,
            toolCallOpenTokens: openSeq, toolCallEndToken: nil,
            toolCallCloseTag: "</｜DSML｜ calls>", requireToolCall: false
        ) else {
            Issue.record("Failed to construct DSML tool constraint")
            return
        }
        let composed = QWStructuredOutputConstraint(
            grammar: grammar, table: table, stopTokens: [ids["<|end|>"]!],
            toolCallOpenTokens: openSeq, toolCallConstraint: tc
        )
        let startAllowed = try composed.allowedTokens() ?? []
        #expect(startAllowed.contains(ids["<"]!))
        #expect(startAllowed.contains(ids["{"]!))

        for tok in openSeq { try composed.accept(tok) }
        let headerAllowed = try composed.allowedTokens() ?? []
        #expect(!headerAllowed.contains(ids["get_weather"]!), "bare tool name must be blocked in DSML")
        #expect(!headerAllowed.contains(ids["{"]!), "free JSON header must be blocked in DSML")
        #expect(headerAllowed.contains(ids["<｜DSML｜ invoke"]!))

        guard let probe = composed.makeSpeculativeProbe() else {
            Issue.record("Expected speculative probe")
            return
        }
        try probe.accept(ids["<｜DSML｜ invoke"]!)
        #expect(try probe.allowedTokens() == [ids[" name=\"get_weather\">"]!])
        #expect(try (composed.allowedTokens() ?? []).contains(ids["<｜DSML｜ invoke"]!), "probe must not mutate live state")

        try composed.accept(ids["<｜DSML｜ invoke"]!)
        #expect(try composed.allowedTokens() == [ids[" name=\"get_weather\">"]!])
        try composed.accept(ids[" name=\"get_weather\">"]!)
        try composed.accept(ids["<｜DSML｜ parameter"]!)
        #expect(try composed.allowedTokens() == [ids[" name=\"location\" string=\"true\">"]!])
        try composed.accept(ids[" name=\"location\" string=\"true\">"]!)
        try composed.accept(ids["Tokyo"]!)
        try composed.accept(ids["</｜DSML｜ parameter>"]!)
        try composed.accept(ids["</｜DSML｜ invoke>"]!)
        try composed.accept(ids["</｜DSML｜ calls>"]!)
        #expect(composed.isUnconstrainedNow)

        let jsonPath = QWStructuredOutputConstraint(
            grammar: grammar, table: table, stopTokens: [ids["<|end|>"]!],
            toolCallOpenTokens: openSeq, toolCallConstraint: QWToolCallConstraint(
                tools: tools, forcedToolName: nil, table: table,
                toolCallOpenTokens: openSeq, toolCallEndToken: nil,
                toolCallCloseTag: "</｜DSML｜ calls>", requireToolCall: false
            )
        )
        for tok in [ids["{"]!, ids["\"ok\""]!, ids[":"]!, ids["true"]!, ids["}"]!] {
            try jsonPath.accept(tok)
        }
        #expect(jsonPath.isComplete)
    }

    @Test("QWChatTurnPreparer prefers multi-token envelope open tag and honors forced tool with json_schema")
    func testTurnPreparerEnvelopeTokensAndForcedToolWithJsonSchema() throws {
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
                ["id": 260, "content": "<tool_call>", "special": true, "normalized": false],
                ["id": 261, "content": "</tool_call>", "special": true, "normalized": false],
                ["id": 262, "content": "｜DSML｜", "special": false, "normalized": true],
                ["id": 263, "content": "<|end|>", "special": true, "normalized": false],
            ],
        ]
        let tok = try QWTokenizer(json: try JSONSerialization.data(withJSONObject: tokObj))
        let tpl = try QWChatTemplate(source: """
        {# <｜DSML｜ calls></｜DSML｜ calls> #}
        {%- for m in messages -%}{{ m['role'] }}:{{ m['content'] }}{%- endfor -%}
        """)
        #expect(tpl.toolCallEnvelope == .dsmlSpaced)

        let tool: QWJson = .object([
            ("type", .string("function")),
            ("function", .object([
                ("name", .string("get_weather")),
                ("parameters", .object([
                    ("type", .string("object")),
                    ("properties", .object([("location", .object([("type", .string("string"))]))])),
                ])),
            ])),
        ])
        let cfg = QWEngineLifecycleActor.Config(packPath: "/tmp/nonexistent", modelName: "test")
        let reqAuto = ChatCompletionRequest(
            messages: [ChatMessage(role: "user", text: "weather?")],
            tools: [tool],
            responseFormat: .object([
                ("type", .string("json_schema")),
                ("json_schema", .object([
                    ("name", .string("out")),
                    ("strict", .bool(true)),
                    ("schema", .object([
                        ("type", .string("object")),
                        ("properties", .object([("ok", .object([("type", .string("boolean"))]))])),
                        ("required", .array([.string("ok")])),
                    ])),
                ])),
            ]),
            enableThinking: false
        )
        let prepAuto = try QWChatTurnPreparer.preparePrompt(
            request: reqAuto, config: cfg, chatTemplate: tpl, tokenizer: tok,
            vocabularySize: 264, supportsTokenConstraints: true
        )
        let expectedOpen = try tok.encode(QWToolCallEnvelope.dsmlSpaced.openTag, addSpecialTokens: false)
        #expect(prepAuto.jsonConstraint?.toolCallOpenTokens == expectedOpen)
        #expect(prepAuto.jsonConstraint?.toolCallConstraint != nil)
        #expect(prepAuto.jsonConstraint?.toolCallOpenTokens != [260])

        let reqForced = ChatCompletionRequest(
            messages: [ChatMessage(role: "user", text: "weather?")],
            tools: [tool],
            toolChoice: .string("required"),
            responseFormat: reqAuto.responseFormat,
            enableThinking: false
        )
        let prepForced = try QWChatTurnPreparer.preparePrompt(
            request: reqForced, config: cfg, chatTemplate: tpl, tokenizer: tok,
            vocabularySize: 264, supportsTokenConstraints: true
        )
        #expect(prepForced.jsonConstraint == nil)
        #expect(prepForced.innerConstraint is QWToolCallConstraint)
        #expect(try prepForced.innerConstraint?.allowedTokens() == [expectedOpen[0]])
    }
}
