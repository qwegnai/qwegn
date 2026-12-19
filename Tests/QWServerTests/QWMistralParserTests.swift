// QWMistralParserTests.swift — Tests Mistral v15 [THINK]/[/THINK] reasoning and [TOOL_CALLS] parser.
import XCTest
@testable import QWServer
import QWCore
import QWHead
import QWToken

final class QWMistralParserTests: XCTestCase {
    private static let mistralV15Template = """
    {%- set _bos = bos_token if bos_token is defined else '<s>' -%}
    {%- set _eos = eos_token if eos_token is defined else '</s>' -%}
    {{- _bos -}}
    {%- if (enable_thinking is defined and enable_thinking == false) or (reasoning_effort is defined and reasoning_effort == 'none') -%}
    {%- set _reasoning_effort = 'none' -%}
    {%- elif reasoning_effort is defined and reasoning_effort -%}
    {%- if reasoning_effort == 'xhigh' -%}{%- set _reasoning_effort = 'max' -%}
    {%- elif reasoning_effort == 'medium' -%}{%- set _reasoning_effort = 'high' -%}
    {%- elif reasoning_effort == 'minimal' -%}{%- set _reasoning_effort = 'low' -%}
    {%- else -%}{%- set _reasoning_effort = reasoning_effort -%}{%- endif -%}
    {%- else -%}
    {%- set _reasoning_effort = 'high' -%}
    {%- endif -%}
    {%- if _reasoning_effort not in ['none', 'low', 'high', 'max'] -%}
    {%- set _reasoning_effort = 'high' -%}
    {%- endif -%}
    {%- set _available_tools = '' -%}
    {%- if tools is defined and tools is not none and tools|length > 0 -%}
    {%- set _ns_t = namespace(list=[]) -%}
    {%- for tool in tools -%}
    {%- set _fn = tool['function'] if tool['function'] is defined else tool -%}
    {%- set _desc = _fn['description'] if (_fn['description'] is defined and _fn['description'] is not none) else '' -%}
    {%- set _params = _fn['parameters'] if (_fn['parameters'] is defined and _fn['parameters'] is not none) else {} -%}
    {%- set _ns_t.list = _ns_t.list + [{'type': tool['type'] if tool['type'] is defined else 'function', 'function': {'name': _fn['name'], 'description': _desc, 'parameters': _params}}] -%}
    {%- endfor -%}
    {%- set _available_tools = '[AVAILABLE_TOOLS]' + (_ns_t.list | tojson) + '[/AVAILABLE_TOOLS]' -%}
    {%- endif -%}
    {%- set _model_settings = '[MODEL_SETTINGS]{"reasoning_effort": "' + _reasoning_effort + '"}[/MODEL_SETTINGS]' -%}
    {%- set _loop_messages = messages -%}
    {%- if messages and messages[0]['role'] in ['system', 'developer'] -%}
    {{- '[SYSTEM_PROMPT]' -}}{{- messages[0]['content'] -}}{{- '[/SYSTEM_PROMPT]' -}}
    {%- set _loop_messages = messages[1:] -%}
    {%- endif -%}
    {%- set _ns_p = namespace(emitted_prefix=false) -%}
    {%- for m in _loop_messages -%}
    {%- if m['role'] == 'user' -%}
    {%- if not _ns_p.emitted_prefix -%}{{- _available_tools + _model_settings -}}{%- set _ns_p.emitted_prefix = true -%}{%- endif -%}
    {{- '[INST]' -}}{{- m['content'] -}}{{- '[/INST]' -}}
    {%- elif m['role'] == 'assistant' -%}
    {%- set _think = m['reasoning_content'] if m['reasoning_content'] is defined and m['reasoning_content'] else (m['reasoning'] if m['reasoning'] is defined else '') -%}
    {%- if _think -%}{{- '[THINK]' + _think + '[/THINK]' -}}{%- endif -%}
    {%- if m['content'] -%}{{- m['content'] -}}{%- endif -%}
    {%- if m['tool_calls'] is defined and m['tool_calls'] -%}
    {%- for tc in m['tool_calls'] -%}
    {%- set fn = tc['function'] if tc['function'] is defined else tc -%}
    {%- set args_str = fn['arguments'] if fn['arguments'] is string else (fn['arguments'] | tojson) -%}
    {%- if args_str == '' -%}{%- set args_str = '{}' -%}{%- endif -%}
    {{- '[TOOL_CALLS]' + fn['name'] + '[ARGS]' + args_str -}}
    {%- endfor -%}
    {%- endif -%}{{- _eos -}}
    {%- elif m['role'] == 'tool' -%}
    {{- '[TOOL_RESULTS]' -}}{{- m['content'] -}}{{- '[/TOOL_RESULTS]' -}}
    {%- endif -%}
    {%- endfor -%}
    """

    func testTemplateDetectsMistralThinkAndToolEnvelope() throws {
        let jinja = """
        [INST] {{ messages[0].content }} [/INST]{% if thinking %}[THINK]{% endif %}[TOOL_CALLS]fn[ARGS]{}
        """
        let tpl = try QWChatTemplate(source: jinja)
        XCTAssertEqual(tpl.thinkOpenTag, "[THINK]")
        XCTAssertEqual(tpl.thinkCloseTag, "[/THINK]")
        XCTAssertTrue(tpl.supportsThinkingTags)
        XCTAssertEqual(tpl.toolCallEnvelope, .mistral)
    }

    func testMistralV15TemplateEffortToolsAndHistoryWire() throws {
        let tpl = try QWChatTemplate(source: Self.mistralV15Template)
        XCTAssertTrue(tpl.supportsThinkingTags)
        XCTAssertFalse(tpl.prefillsThinkingOpenTag)
        XCTAssertEqual(tpl.toolCallEnvelope, .mistral)
        XCTAssertEqual(tpl.supportedReasoningEfforts, Set(["none", "low", "high", "max"]))
        XCTAssertEqual(tpl.resolveReasoningEffort("xhigh"), "max")
        XCTAssertEqual(tpl.resolveReasoningEffort("high"), "high")
        XCTAssertEqual(tpl.resolveReasoningEffort("low"), "low")

        let fnSpec: QWJson = .object([
            ("name", .string("write_file")),
            ("description", .string("Write a file")),
            ("parameters", .object([("type", .string("object"))])),
            ("strict", .bool(true)),
        ])
        let toolDef: QWJson = .object([
            ("type", .string("function")),
            ("function", fnSpec),
        ])
        var opts = QWChatTemplateOptions()
        opts.tools = .array([toolDef])
        opts.reasoningEffort = .string("xhigh")
        let renderedMax = try tpl.render(
            messages: [
                .object([("role", .string("system")), ("content", .string("Use tools."))]),
                .object([("role", .string("user")), ("content", .string("Write out.svg"))]),
            ],
            options: opts
        )
        XCTAssertTrue(renderedMax.contains("[AVAILABLE_TOOLS]"))
        XCTAssertFalse(renderedMax.contains("\"strict\""))
        XCTAssertTrue(renderedMax.contains("[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]"))
        XCTAssertFalse(renderedMax.hasSuffix("[THINK]"))

        opts.enableThinking = .bool(false)
        let renderedNone = try tpl.render(
            messages: [.object([("role", .string("user")), ("content", .string("hi"))])],
            options: opts
        )
        XCTAssertTrue(renderedNone.contains("[MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS]"))
        XCTAssertFalse(renderedNone.contains("[THINK]"))

        opts.enableThinking = .bool(true)
        let fnCall: QWJson = .object([("name", .string("ping")), ("arguments", .string("{}"))])
        let toolCall: QWJson = .object([
            ("id", .string("call_1")),
            ("type", .string("function")),
            ("function", fnCall),
        ])
        let history: [QWJson] = [
            .object([("role", .string("user")), ("content", .string("go"))]),
            .object([("role", .string("assistant")), ("content", .string("")), ("tool_calls", .array([toolCall]))]),
            .object([("role", .string("tool")), ("tool_call_id", .string("call_1")), ("content", .string("pong"))]),
        ]
        let multi = try tpl.render(messages: history, options: opts)
        XCTAssertTrue(multi.contains("[TOOL_CALLS]ping[ARGS]{}</s>[TOOL_RESULTS]pong[/TOOL_RESULTS]"))
        XCTAssertFalse(multi.contains("[CALL_ID]"))
        XCTAssertFalse(multi.contains("[TOOL_CONTENT]"))
    }

    func testMistralThinkingAndMultipleToolCalls() {
        let output = "[THINK]Checking weather and time.[/THINK][TOOL_CALLS]get_weather[CALL_ID]c123[ARGS]{\"city\":\"Paris\",\"days\":2}[TOOL_CALLS]get_time[ARGS]{\"tz\":\"CET\"}"
        let parsed = QWToolCallParser.parse(
            text: output,
            tools: nil,
            startsInThinking: false,
            toolEnvelopes: [.mistral]
        )
        XCTAssertEqual(parsed.reasoningContent, "Checking weather and time.")
        XCTAssertNil(parsed.content)
        XCTAssertEqual(parsed.finishReason, "tool_calls")
        XCTAssertEqual(parsed.toolCalls?.count, 2)
        XCTAssertEqual(parsed.toolCalls?[0].id, "c123")
        XCTAssertEqual(parsed.toolCalls?[0].function.name, "get_weather")
        XCTAssertEqual(parsed.toolCalls?[0].function.arguments, #"{"city":"Paris","days":2}"#)
        XCTAssertEqual(parsed.toolCalls?[1].function.name, "get_time")
        XCTAssertEqual(parsed.toolCalls?[1].function.arguments, #"{"tz":"CET"}"#)
    }

    func testMistralNonPrefilledStreamingThinkToolAndPlainText() {
        let parserTool = QWChatStreamParser(
            startsInReasoning: false, allowToolCalls: true, allowReasoningTags: true, toolEnvelopes: [.mistral]
        )
        _ = parserTool.feed("[THINK]Plan.[/THINK][TOOL_CALLS]run_shell[ARGS]{\"cmd\":\"ls\"}")
        _ = parserTool.finish()
        let resTool = parserTool.result(tools: nil, truncated: false)
        XCTAssertEqual(resTool.reasoningContent, "Plan.")
        XCTAssertNil(resTool.content)
        XCTAssertEqual(resTool.finishReason, "tool_calls")
        XCTAssertEqual(resTool.toolCalls?.first?.function.name, "run_shell")

        let directTool = QWToolCallParser.parse(
            text: "[TOOL_CALLS]run_shell[ARGS]{\"cmd\":\"ls\"}",
            tools: nil, startsInThinking: false, toolEnvelopes: [.mistral]
        )
        XCTAssertNil(directTool.reasoningContent)
        XCTAssertEqual(directTool.toolCalls?.first?.function.name, "run_shell")

        let plain = QWToolCallParser.parse(
            text: "<svg/>", tools: nil, startsInThinking: false, toolEnvelopes: [.mistral]
        )
        XCTAssertNil(plain.reasoningContent)
        XCTAssertEqual(plain.content, "<svg/>")
        XCTAssertEqual(plain.finishReason, "stop")
    }

    func testMistralJSONObjectAndBareToolCalls() {
        let objParsed = QWToolCallParser.parse(
            text: #"[TOOL_CALLS]{"name":"ping","arguments":{"x":1}}"#,
            tools: nil, startsInThinking: false, toolEnvelopes: [.mistral]
        )
        XCTAssertEqual(objParsed.finishReason, "tool_calls")
        XCTAssertEqual(objParsed.toolCalls?.count, 1)
        XCTAssertEqual(objParsed.toolCalls?[0].function.name, "ping")
        XCTAssertEqual(objParsed.toolCalls?[0].function.arguments, #"{"x":1}"#)

        let bareParsed = QWToolCallParser.parse(
            text: "[TOOL_CALLS]list_files",
            tools: nil, startsInThinking: false, truncated: false, toolEnvelopes: [.mistral]
        )
        XCTAssertEqual(bareParsed.finishReason, "tool_calls")
        XCTAssertEqual(bareParsed.toolCalls?.first?.function.name, "list_files")
        XCTAssertEqual(bareParsed.toolCalls?.first?.function.arguments, "{}")
    }

    func testNonPrefilledThinkingBudgetConstraintOpenVsSkip() throws {
        var bytes: [[UInt8]?] = Array(repeating: nil, count: 64)
        bytes[34] = Array("[THINK]".utf8)
        bytes[35] = Array("[/THINK]".utf8)
        bytes[40] = Array("hello".utf8)
        let enterBudget = QWThinkingBudgetConstraint(
            maxThinkingTokens: 1, endThinkTokenId: 35, endThinkCloseTag: "[/THINK]",
            startsInThinking: false, openThinkTokenId: 34, vocabularySize: 64, tokenBytes: bytes
        )
        XCTAssertTrue(enterBudget.isUnconstrainedNow)
        XCTAssertNil(try enterBudget.allowedTokens())
        try enterBudget.accept(34)
        try enterBudget.accept(40)
        XCTAssertEqual(try enterBudget.allowedTokens(), [35])

        let skipBudget = QWThinkingBudgetConstraint(
            maxThinkingTokens: 1, endThinkTokenId: 35, endThinkCloseTag: "[/THINK]",
            startsInThinking: false, openThinkTokenId: 34, vocabularySize: 64, tokenBytes: bytes
        )
        try skipBudget.accept(40)
        XCTAssertNil(try skipBudget.allowedTokens())
    }

    func testMistralStreamingSplitsThinkAndToolAcrossChunks() {
        let parser = QWChatStreamParser(
            startsInReasoning: true,
            allowToolCalls: true,
            allowReasoningTags: true,
            toolEnvelopes: [.mistral]
        )
        var deltas: [QWChatStreamParser.Delta] = []
        for ch in ["Let me", " check.[/TH", "INK]Hi![TOOL_", "CALLS]search[ARGS]{\"q\":\"", "[TOOL_CALLS]\"}" ] {
            deltas.append(contentsOf: parser.feed(ch))
        }
        deltas.append(contentsOf: parser.finish())
        let res = parser.result(tools: nil, truncated: false)
        XCTAssertEqual(res.reasoningContent, "Let me check.")
        XCTAssertEqual(res.content, "Hi!")
        XCTAssertEqual(res.finishReason, "tool_calls")
        XCTAssertEqual(res.toolCalls?.count, 1)
        XCTAssertEqual(res.toolCalls?[0].function.name, "search")
        XCTAssertEqual(res.toolCalls?[0].function.arguments, #"{"q":"[TOOL_CALLS]"}"#)
        XCTAssertTrue(deltas.contains(.reasoning("Let me")))
        XCTAssertTrue(deltas.contains(.content("Hi!")))
    }

    func testMistralTruncatedIncompleteToolCallDropped() {
        let truncated = "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Par"
        let parsed = QWToolCallParser.parse(
            text: truncated,
            tools: nil,
            truncated: true,
            toolEnvelopes: [.mistral]
        )
        XCTAssertEqual(parsed.finishReason, "length")
        XCTAssertNil(parsed.toolCalls)
    }
}
