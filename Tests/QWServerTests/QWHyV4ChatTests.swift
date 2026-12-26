// QWHyV4ChatTests.swift — SHA-256 golden tests for Hy4.1-flash chat wire renderer against HF apply_chat_template.
import CryptoKit
import Foundation
import QWServer
import QWToken
import XCTest

final class QWHyV4ChatTests: XCTestCase {
    private let markerTemplate = "{%- set s = ':opensource' -%}<｜hy_start{{ s }}｜>system<｜hy_middle{{ s }}｜><｜hy_end{{ s }}｜>"

    private func sha256Hex(_ s: String) -> String {
        SHA256.hash(data: Data(s.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    func testHyV4ChatTemplateMatchesHFGoldens() throws {
        let tpl = try QWChatTemplate(source: markerTemplate)
        XCTAssertTrue(tpl.supportsThinkingTags)
        XCTAssertEqual(tpl.thinkOpenTag, "<think:opensource>")
        XCTAssertEqual(tpl.thinkCloseTag, "</think:opensource>")
        XCTAssertEqual(tpl.toolCallEnvelope, .hyV4)

        var optHigh = QWChatTemplateOptions()
        optHigh.reasoningEffort = .string("high")
        let singleHigh = try tpl.render(
            messages: [.object([("role", .string("user")), ("content", .string("What is 2+2?"))])],
            options: optHigh
        )
        XCTAssertEqual(sha256Hex(singleHigh), "db96e26bf17a270ac8b0ff17e40c8b38e74791ac47f7de5c5e6440def957d34d")

        var optOff = QWChatTemplateOptions()
        optOff.reasoningEffort = .string("no_think")
        let singleOff = try tpl.render(
            messages: [.object([("role", .string("user")), ("content", .string("What is 2+2?"))])],
            options: optOff
        )
        XCTAssertEqual(sha256Hex(singleOff), "05dcca8a67c343518ee323623070083ef8efac82b23dd5fac3eb7f87a3abe853")

        let multi = try tpl.render(
            messages: [
                .object([("role", .string("system")), ("content", .string("You are helpful."))]),
                .object([("role", .string("user")), ("content", .string("Hello"))]),
                .object([("role", .string("assistant")), ("content", .string("Hi there!"))]),
                .object([("role", .string("user")), ("content", .string("Summarize."))]),
            ],
            options: optHigh
        )
        XCTAssertEqual(sha256Hex(multi), "4f76c764c5617c96619bd0de6caccb9fad2b7ac358ccde597123996b106783f3")

        var optTool = optHigh
        optTool.tools = .array([
            .object([
                ("type", .string("function")),
                ("function", .object([
                    ("name", .string("get_weather")),
                    ("description", .string("Get weather")),
                    ("parameters", .object([
                        ("type", .string("object")),
                        ("properties", .object([
                            ("city", .object([("type", .string("string"))])),
                        ])),
                    ])),
                ])),
            ]),
        ])
        let toolOut = try tpl.render(
            messages: [
                .object([("role", .string("user")), ("content", .string("Check weather in Paris."))]),
                .object([
                    ("role", .string("assistant")),
                    ("content", .string("")),
                    ("reasoning_content", .string("I should call the weather tool.")),
                    ("tool_calls", .array([
                        .object([
                            ("id", .string("call_1")),
                            ("type", .string("function")),
                            ("function", .object([
                                ("name", .string("get_weather")),
                                ("arguments", .object([("city", .string("Paris"))])),
                            ])),
                        ]),
                    ])),
                ]),
                .object([
                    ("role", .string("tool")),
                    ("tool_call_id", .string("call_1")),
                    ("content", .string("{\"temp_c\": 18}")),
                ]),
            ],
            options: optTool
        )
        XCTAssertEqual(sha256Hex(toolOut), "46f37e9d1ca626a3e137ff34d36a0f83f3a502642094cd81b03fdce5029b7e1c")
    }

    func testRealHFChatTemplateCompilesIfPresent() throws {
        let path = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/huggingface/hub/models--tencent--Hy4.1-flash-INT4/snapshots/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/chat_template.jinja")
            .path
        guard FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("Hy4.1-flash snapshot not present")
        }
        let src = try String(contentsOfFile: path, encoding: .utf8)
        let tpl = try QWChatTemplate(source: src)
        XCTAssertTrue(tpl.supportsThinkingTags)
        XCTAssertEqual(tpl.thinkOpenTag, "<think:opensource>")
        XCTAssertEqual(tpl.thinkCloseTag, "</think:opensource>")
        XCTAssertEqual(tpl.toolCallEnvelope, .hyV4)
    }

    func testHyV4ToolCallParsingSingleAndParallelWithThinkStrip() {
        let singleRaw = "<think:opensource>check paris</think:opensource>"
            + "<tool_calls:opensource><tool_call:opensource>get_weather"
            + "<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource>"
            + "</tool_call:opensource></tool_calls:opensource>"
        let single = QWToolCallParser.parse(
            text: singleRaw,
            toolEnvelopes: [.hyV4],
            thinkTags: [(open: "<think:opensource>", close: "</think:opensource>")]
        )
        XCTAssertEqual(single.reasoningContent, "check paris")
        XCTAssertEqual(single.toolCalls?.count, 1)
        XCTAssertEqual(single.toolCalls?.first?.function.name, "get_weather")
        XCTAssertEqual(single.toolCalls?.first?.function.arguments, "{\"city\":\"Paris\"}")

        let parallelRaw = "<tool_calls:opensource>"
            + "<tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource></tool_call:opensource>"
            + "<tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource></tool_call:opensource>"
            + "</tool_calls:opensource>"
        let parallel = QWToolCallParser.parse(text: parallelRaw, toolEnvelopes: [.hyV4])
        XCTAssertEqual(parallel.toolCalls?.count, 2)
        XCTAssertEqual(parallel.toolCalls?.map { $0.function.arguments }, ["{\"city\":\"Paris\"}", "{\"city\":\"Tokyo\"}"])

        let unclosedRaw = "<tool_calls:opensource>get_weather"
            + "<arg_key:opensource>city</arg_key:opensource>"
            + "<arg_value:opensource>Paris</arg_value:opensource></tool_call:opensource></tool_calls:opensource>"
        let unclosed = QWToolCallParser.parse(text: unclosedRaw, toolEnvelopes: [.hyV4])
        XCTAssertEqual(unclosed.toolCalls?.first?.function.name, "get_weather")
        XCTAssertEqual(unclosed.toolCalls?.first?.function.arguments, "{\"city\":\"Paris\"}")
    }

    func testHyV4StreamParserAndToolCallConstraint() throws {
        let parser = QWChatStreamParser(startsInReasoning: true)
        var deltas = parser.feed("thought")
        deltas.append(contentsOf: parser.feed("</think:open"))
        deltas.append(contentsOf: parser.feed("source>hello"))
        deltas.append(contentsOf: parser.finish())
        XCTAssertEqual(parser.reasoning, "thought")
        XCTAssertEqual(parser.content, "hello")
        XCTAssertFalse(deltas.isEmpty)

        let pieces = [
            "<tool_calls:opensource>", "</tool_calls:opensource>",
            "<tool_call:opensource>", "</tool_call:opensource>",
            "get_weather", "ping", "bogus",
            "<arg_key:opensource>", "city", "</arg_key:opensource>",
            "<arg_value:opensource>", "Paris", "</arg_value:opensource>",
        ]
        let table = QWJSONTokenTable(tokenBytes: pieces.map { Array($0.utf8) }, vocabulary: pieces.count)
        let weatherTool: QWJson = .object([
            ("type", .string("function")),
            ("function", .object([
                ("name", .string("get_weather")),
                ("parameters", .object([
                    ("type", .string("object")),
                    ("properties", .object([("city", .object([("type", .string("string"))]))])),
                ])),
            ])),
        ])
        let pingTool: QWJson = .object([
            ("type", .string("function")),
            ("function", .object([("name", .string("ping"))])),
        ])
        let c = try XCTUnwrap(QWToolCallConstraint(
            tools: [weatherTool, pingTool], forcedToolName: nil, table: table,
            toolCallOpenTokens: [0], toolCallEndToken: 1,
            toolCallCloseTag: "</tool_calls:opensource>"
        ))
        try c.accept(0) // <tool_calls:opensource>
        let afterOpen = try XCTUnwrap(try c.allowedTokens())
        XCTAssertTrue(afterOpen.contains(2), "must allow <tool_call:opensource>")
        XCTAssertFalse(afterOpen.contains(6), "must block undeclared tool")
        try c.accept(2) // <tool_call:opensource>
        let afterInnerOpen = try XCTUnwrap(try c.allowedTokens())
        XCTAssertTrue(afterInnerOpen.contains(4), "must allow get_weather")
        XCTAssertTrue(afterInnerOpen.contains(5), "must allow ping")
        try c.accept(4) // get_weather
        try c.accept(7) // <arg_key:opensource>
        XCTAssertEqual(try c.allowedTokens(), [8], "must allow only city")
        try c.accept(8) // city
        try c.accept(9) // </arg_key:opensource>
        try c.accept(10) // <arg_value:opensource>
        try c.accept(11) // Paris
        try c.accept(12) // </arg_value:opensource>
        try c.accept(3) // </tool_call:opensource>
        try c.accept(2) // second parallel <tool_call:opensource>
        try c.accept(5) // ping (zero-arg)
        let afterPing = try XCTUnwrap(try c.allowedTokens())
        XCTAssertTrue(afterPing.contains(3), "must allow </tool_call:opensource> after zero-arg tool")
        try c.accept(3) // </tool_call:opensource>
        try c.accept(1) // </tool_calls:opensource>
        XCTAssertTrue(c.isUnconstrainedNow)
    }

    func testQuotedToolTagsInsideThinkingDoNotHijackRealToolCall() throws {
        let hyRaw = "Format is <tool_calls:opensource><tool_call:opensource>{function-name}"
            + "<arg_key:opensource>k</arg_key:opensource><arg_value:opensource>v</arg_value:opensource>"
            + "</tool_call:opensource></tool_calls:opensource>. Now call it.</think:opensource>"
            + "<tool_calls:opensource><tool_call:opensource>get_weather"
            + "<arg_key:opensource>location</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource>"
            + "</tool_call:opensource></tool_calls:opensource>"
        let parsed = QWToolCallParser.parse(text: hyRaw, tools: nil, startsInThinking: true, toolEnvelopes: [.hyV4])
        XCTAssertTrue(parsed.reasoningContent?.contains("{function-name}") == true)
        XCTAssertNil(parsed.content)
        XCTAssertEqual(parsed.finishReason, "tool_calls")
        XCTAssertEqual(parsed.toolCalls?.count, 1)
        XCTAssertEqual(parsed.toolCalls?[0].function.name, "get_weather")
        let hyArgs = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(parsed.toolCalls![0].function.arguments.utf8)) as? [String: Any]
        )
        XCTAssertEqual(hyArgs["location"] as? String, "Paris")

        let stream = QWChatStreamParser(
            startsInReasoning: true, allowToolCalls: true, allowReasoningTags: true, toolEnvelopes: [.hyV4]
        )
        for ch in hyRaw { _ = stream.feed(String(ch)) }
        _ = stream.finish()
        let streamed = stream.result(tools: nil, truncated: false)
        XCTAssertTrue(streamed.reasoningContent?.contains("{function-name}") == true)
        XCTAssertNil(streamed.content)
        XCTAssertEqual(streamed.finishReason, "tool_calls")
        XCTAssertEqual(streamed.toolCalls?.count, 1)
        XCTAssertEqual(streamed.toolCalls?[0].function.name, "get_weather")
        let streamArgs = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(streamed.toolCalls![0].function.arguments.utf8)) as? [String: Any]
        )
        XCTAssertEqual(streamArgs["location"] as? String, "Paris")

        let stdRaw = "<think>Example: <tool_call>{\"name\":\"{fn}\",\"arguments\":{}}</tool_call> end.</think>"
            + "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"location\":\"Paris\"}}</tool_call>"
        let stdParsed = QWToolCallParser.parse(text: stdRaw, tools: nil, startsInThinking: false)
        XCTAssertTrue(stdParsed.reasoningContent?.contains("{fn}") == true)
        XCTAssertNil(stdParsed.content)
        XCTAssertEqual(stdParsed.finishReason, "tool_calls")
        XCTAssertEqual(stdParsed.toolCalls?.count, 1)
        XCTAssertEqual(stdParsed.toolCalls?[0].function.name, "get_weather")
    }

    func testAutoToolCallConstraintIgnoresQuotedToolOpenDuringThinking() throws {
        let pieces = [
            "<tool_calls:opensource>", "</tool_calls:opensource>",
            "<tool_call:opensource>", "</tool_call:opensource>",
            "</think:opensource>", "thinking", "get_weather", "bogus",
        ]
        let table = QWJSONTokenTable(tokenBytes: pieces.map { Array($0.utf8) }, vocabulary: pieces.count)
        let weatherTool: QWJson = .object([
            ("type", .string("function")),
            ("function", .object([
                ("name", .string("get_weather")),
                ("parameters", .object([
                    ("type", .string("object")),
                    ("properties", .object([("location", .object([("type", .string("string"))]))])),
                ])),
            ])),
        ])
        let c = try XCTUnwrap(QWToolCallConstraint(
            tools: [weatherTool], forcedToolName: nil, table: table,
            toolCallOpenTokens: [0], toolCallEndToken: 1,
            toolCallCloseTag: "</tool_calls:opensource>",
            requireToolCall: false, startsInThinking: true,
            endThinkToken: 4, endThinkCloseTag: "</think:opensource>"
        ))
        try c.accept(0) // quoted <tool_calls:opensource> inside thinking
        try c.accept(5) // arbitrary thinking token
        XCTAssertNil(try c.allowedTokens())
        XCTAssertTrue(c.isUnconstrainedNow)

        try c.accept(4) // </think:opensource>
        try c.accept(0) // real <tool_calls:opensource>
        try c.accept(2) // <tool_call:opensource>
        let allowed = try XCTUnwrap(try c.allowedTokens())
        XCTAssertTrue(allowed.contains(6), "must allow declared get_weather after thinking ends")
        XCTAssertFalse(allowed.contains(7), "must block undeclared bogus tool")
    }

    func testToolCallConstraintBlocksFreeJSONInHyV4AndProtectsGuardedEndToken() throws {
        let pieces = [
            "<tool_calls:opensource>", "</tool_calls:opensource>",
            "<tool_call:opensource>", "</tool_call:opensource>",
            "get_weather", "<arg_key:opensource>", "</arg_key:opensource>",
            "<arg_value:opensource>", "</arg_value:opensource>",
            "{", "location", "value",
        ]
        let table = QWJSONTokenTable(tokenBytes: pieces.map { Array($0.utf8) }, vocabulary: pieces.count)
        let weatherTool: QWJson = .object([
            ("type", .string("function")),
            ("function", .object([
                ("name", .string("get_weather")),
                ("parameters", .object([
                    ("type", .string("object")),
                    ("properties", .object([("location", .object([("type", .string("string"))]))])),
                ])),
            ])),
        ])
        let c = try XCTUnwrap(QWToolCallConstraint(
            tools: [weatherTool], forcedToolName: nil, table: table,
            toolCallOpenTokens: [0], toolCallEndToken: 1,
            toolCallCloseTag: "</tool_calls:opensource>",
            requireToolCall: false, startsInThinking: false
        ))
        try c.accept(0)
        let hdrAllowed = try XCTUnwrap(try c.allowedTokens())
        XCTAssertTrue(hdrAllowed.contains(2), "must allow <tool_call:opensource>")
        XCTAssertFalse(hdrAllowed.contains(9), "must block free '{' JSON header inside <tool_calls:opensource>")

        try c.accept(2) // <tool_call:opensource>
        try c.accept(4) // get_weather
        try c.accept(5) // <arg_key:opensource>
        try c.accept(10) // location
        try c.accept(6) // </arg_key:opensource>
        try c.accept(7) // <arg_value:opensource>
        try c.accept(1) // literal </tool_calls:opensource> inside guarded arg_value body
        try c.accept(11) // still inside arg_value
        XCTAssertNil(try c.allowedTokens(), "must remain unconstrained inside guarded arg_value body")
        try c.accept(8) // </arg_value:opensource>
        try c.accept(1) // now outside guarded body — closes tool call
        XCTAssertTrue(c.isUnconstrainedNow)
    }
}
