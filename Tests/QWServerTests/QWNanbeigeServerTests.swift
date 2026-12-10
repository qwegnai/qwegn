// QWNanbeigeServerTests.swift — Tests Nanbeige chat template, thinking toggles, and XML tool calls.
import CryptoKit
import Foundation
import XCTest
import QWCore
import QWToken
@testable import QWServer

final class QWNanbeigeServerTests: XCTestCase {
    private static let defaultSnapshot =
        NSHomeDirectory()
        + "/.cache/huggingface/hub/models--Nanbeige--Nanbeige4.3-3B/snapshots/e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de"

    func testNanbeigeXMLToolCallParsingAndThinkingTags() throws {
        let sample = """
        <think>
        Need to check the weather in Tokyo.
        </think>
        <tool_call>
        <function=get_weather>
        <parameter=city>
        Tokyo
        </parameter>
        <parameter=days>
        3
        </parameter>
        </function>
        </tool_call>
        """
        let tool = try QWJson.parse("""
        {"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}
        """)
        let parsed = QWToolCallParser.parse(text: sample, tools: [tool], startsInThinking: true)
        XCTAssertEqual(parsed.reasoningContent?.trimmingCharacters(in: .whitespacesAndNewlines), "Need to check the weather in Tokyo.")
        let calls = try XCTUnwrap(parsed.toolCalls)
        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls[0].function.name, "get_weather")
        let args = try JSONSerialization.jsonObject(with: Data(calls[0].function.arguments.utf8)) as? [String: Any]
        XCTAssertEqual(args?["city"] as? String, "Tokyo")
        XCTAssertEqual(args?["days"] as? Int, 3)
    }

    func testRealNanbeigeChatTemplateMatchesHuggingFaceIfPresent() throws {
        let tokCfgPath = Self.defaultSnapshot + "/tokenizer_config.json"
        try XCTSkipUnless(FileManager.default.fileExists(atPath: tokCfgPath), "local Nanbeige4.3-3B tokenizer_config.json absent")

        let tokObj = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: tokCfgPath))) as? [String: Any]
        let tplSource = try XCTUnwrap(tokObj?["chat_template"] as? String)
        let tpl = try QWChatTemplate(
            source: tplSource,
            tokenizerContext: ["bos_token": .string("<|im_start|>"), "eos_token": .string("<|im_end|>")]
        )
        XCTAssertEqual(tpl.toolCallEnvelope, .standard)
        XCTAssertTrue(tpl.supportsThinkingTags)
        XCTAssertEqual(tpl.thinkOpenTag, "<think>")
        XCTAssertEqual(tpl.thinkCloseTag, "</think>")

        let msgs: [QWJson] = [.object([("role", .string("user")), ("content", .string("Which number is bigger, 9.11 or 9.8?"))])]
        var thinkOpts = QWChatTemplateOptions()
        thinkOpts.enableThinking = .bool(true)
        let renderedThink = try tpl.render(messages: msgs, options: thinkOpts)
        XCTAssertTrue(renderedThink.hasPrefix("<|im_start|>"), "prefix: \(renderedThink.prefix(30).debugDescription)")
        XCTAssertTrue(renderedThink.hasSuffix("<|im_start|>assistant\n<think>\n"), "got: \(renderedThink.suffix(80))")
        XCTAssertEqual(sha256Hex(renderedThink), "e2888819cb354a346b43ffc7cf1a53d39884c08b9072ece4ea95c0f57ced8422")

        var noThinkOpts = QWChatTemplateOptions()
        noThinkOpts.enableThinking = .bool(false)
        let renderedNoThink = try tpl.render(messages: msgs, options: noThinkOpts)
        XCTAssertTrue(renderedNoThink.hasSuffix("<|im_start|>assistant\n<think>\n\n</think>\n\n"), "got: \(renderedNoThink.suffix(80))")
        XCTAssertEqual(sha256Hex(renderedNoThink), "1d2a23fa58cef2741d5b93b7ef7bb8a63e20a16360c09251e74a334bfafd1cc9")

        let tool = try QWJson.parse("""
        {"type":"function","function":{"name":"get_weather","description":"Fetch forecast","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}
        """)
        var toolOpts = QWChatTemplateOptions()
        toolOpts.tools = .array([tool])
        toolOpts.enableThinking = .bool(true)
        let renderedTools = try tpl.render(messages: msgs, options: toolOpts)
        XCTAssertTrue(renderedTools.contains("<tools>"))
        XCTAssertTrue(renderedTools.contains("get_weather"))
        XCTAssertTrue(renderedTools.hasSuffix("<|im_start|>assistant\n<think>\n"), "got: \(renderedTools.suffix(80))")
        XCTAssertEqual(sha256Hex(renderedTools), "5034fdb244d429c446ceb6d398cf3933918df85eb66e9e7e1816ac52541ea0fa")

        let multiTurn: [QWJson] = [
            .object([("role", .string("user")), ("content", .string("Weather in Tokyo?"))]),
            .object([
                ("role", .string("assistant")),
                ("content", .string("")),
                ("tool_calls", .array([
                    .object([
                        ("type", .string("function")),
                        ("function", .object([
                            ("name", .string("get_weather")),
                            ("arguments", .object([("city", .string("Tokyo")), ("days", .int(3))])),
                        ])),
                    ]),
                ])),
            ]),
            .object([("role", .string("tool")), ("name", .string("get_weather")), ("content", .string("{\"temp\":22}"))]),
        ]
        let renderedMulti = try tpl.render(messages: multiTurn, options: toolOpts)
        XCTAssertEqual(sha256Hex(renderedMulti), "894cef62df106441f0397191f45e123d5d5529775a11fc0f4955c48a10d36c77")
    }

    private func sha256Hex(_ text: String) -> String {
        SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined()
    }
}
