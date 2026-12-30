// QWOCC4BChatTemplateTests.swift — Tests structural default-thinking detection & OCC-4B HF template SHA-256 parity.
import CryptoKit
import Foundation
import XCTest
import QWCore
import QWToken
@testable import QWServer

final class QWOCC4BChatTemplateTests: XCTestCase {
    private static let packedTemplateURL = URL(
        fileURLWithPath: NSHomeDirectory() + "/.qwg/models/OCC-4B-QWP_8/chat_template.jinja"
    )
    private static let hfTemplateURL = URL(
        fileURLWithPath: NSHomeDirectory()
            + "/.cache/huggingface/hub/models--occ-ai--OCC-4B/snapshots/4dcad63aff62cb87d86f5c7c7899cd438f95db53/chat_template.jinja"
    )

    private static let syntheticInstructDefaultTemplate = """
    {%- for message in messages -%}
    {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}
    {%- endfor -%}
    {%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\\n' -}}
    {%- if enable_thinking is undefined or enable_thinking is false -%}
    {{- '<think>\\n\\n</think>\\n\\n' -}}
    {%- else -%}
    {{- '<think>\\n' -}}
    {%- endif -%}
    {%- endif -%}
    """

    private static let syntheticThinkingDefaultTemplate = """
    {%- for message in messages -%}
    {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}
    {%- endfor -%}
    {%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\\n' -}}
    {%- if enable_thinking is defined and enable_thinking is false -%}
    {{- '<think>\\n\\n</think>\\n\\n' -}}
    {%- else -%}
    {{- '<think>\\n' -}}
    {%- endif -%}
    {%- endif -%}
    """

    func testStructuralDefaultsToThinkingDetection() throws {
        let instructTpl = try QWChatTemplate(source: Self.syntheticInstructDefaultTemplate)
        XCTAssertTrue(instructTpl.supportsThinkingTags)
        XCTAssertFalse(instructTpl.defaultsToThinking)
        XCTAssertTrue(instructTpl.prefillsThinkingOpenTag)
        XCTAssertEqual(instructTpl.toolCallEnvelope, .standard)

        let thinkTpl = try QWChatTemplate(source: Self.syntheticThinkingDefaultTemplate)
        XCTAssertTrue(thinkTpl.supportsThinkingTags)
        XCTAssertTrue(thinkTpl.defaultsToThinking)
        XCTAssertTrue(thinkTpl.prefillsThinkingOpenTag)

        let plainTpl = try QWChatTemplate(source: "{% for m in messages %}{{ m.content }}{% endfor %}")
        XCTAssertFalse(plainTpl.supportsThinkingTags)
        XCTAssertFalse(plainTpl.defaultsToThinking)
    }

    func testResolverHonorsTemplateDefaultThinkingAndOverrides() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwg-occ4b-tpl-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        try Self.syntheticInstructDefaultTemplate.write(
            to: tmp.appendingPathComponent("chat_template.jinja"),
            atomically: true,
            encoding: .utf8
        )
        try Data().write(to: tmp.appendingPathComponent("model.qwp"))
        let stubConfig = """
        {
          "model_type": "llama",
          "hidden_size": 128,
          "intermediate_size": 256,
          "num_hidden_layers": 1,
          "num_attention_heads": 2,
          "num_key_value_heads": 2,
          "head_dim": 64,
          "vocab_size": 1024,
          "rms_norm_eps": 1e-6,
          "max_position_embeddings": 2048,
          "eos_token_id": 2,
          "rope_theta": 10000.0
        }
        """
        try stubConfig.write(
            to: tmp.appendingPathComponent("config.json"),
            atomically: true,
            encoding: .utf8
        )
        let cfgURL = tmp.appendingPathComponent("settings.json")
        try #"{"modelsDir": "\#(tmp.path)"}"#.write(to: cfgURL, atomically: true, encoding: .utf8)

        let resolvedDefault = try QWServerConfigurationResolver.resolve(
            cliConfigPath: cfgURL.path,
            cliPack: tmp.path,
            environment: [:]
        )
        XCTAssertFalse(resolvedDefault.enableThinking)
        XCTAssertEqual(resolvedDefault.sourceSummary["enableThinking"], "model-template")

        let resolvedCLI = try QWServerConfigurationResolver.resolve(
            cliConfigPath: cfgURL.path,
            cliPack: tmp.path,
            cliEnableThinking: true,
            environment: [:]
        )
        XCTAssertTrue(resolvedCLI.enableThinking)
        XCTAssertEqual(resolvedCLI.sourceSummary["enableThinking"], "cli")

        let resolvedEnv = try QWServerConfigurationResolver.resolve(
            cliConfigPath: cfgURL.path,
            cliPack: tmp.path,
            environment: ["QWG_ENABLE_THINKING": "1"]
        )
        XCTAssertTrue(resolvedEnv.enableThinking)
        XCTAssertEqual(resolvedEnv.sourceSummary["enableThinking"], "env")

        try #"{"modelsDir": "\#(tmp.path)", "enableThinking": true}"#.write(to: cfgURL, atomically: true, encoding: .utf8)
        let resolvedFile = try QWServerConfigurationResolver.resolve(
            cliConfigPath: cfgURL.path,
            cliPack: tmp.path,
            environment: [:]
        )
        XCTAssertTrue(resolvedFile.enableThinking)
        XCTAssertEqual(resolvedFile.sourceSummary["enableThinking"], "config-file")
    }

    func testRealOCC4BChatTemplateMatchesHuggingFaceSHA256() throws {
        let fm = FileManager.default
        let url: URL
        if fm.fileExists(atPath: Self.packedTemplateURL.path) {
            url = Self.packedTemplateURL
        } else if fm.fileExists(atPath: Self.hfTemplateURL.path) {
            url = Self.hfTemplateURL
        } else {
            throw XCTSkip("OCC-4B chat_template.jinja absent locally")
        }

        let source = try String(contentsOf: url, encoding: .utf8)
        let tpl = try QWChatTemplate(source: source)
        XCTAssertTrue(tpl.supportsThinkingTags)
        XCTAssertFalse(tpl.defaultsToThinking)
        XCTAssertTrue(tpl.prefillsThinkingOpenTag)
        XCTAssertEqual(tpl.toolCallEnvelope, .standard)
        XCTAssertEqual(tpl.thinkOpenTag, "<think>")
        XCTAssertEqual(tpl.thinkCloseTag, "</think>")

        let simpleMsgs: [QWJson] = [.object([("role", .string("user")), ("content", .string("Hello!"))])]
        var defOpts = QWChatTemplateOptions()
        defOpts.addGenerationPrompt = true
        XCTAssertEqual(
            sha256Hex(try tpl.render(messages: simpleMsgs, options: defOpts)),
            "6bca58c71ae6de495b9761da8523d39fbfc7631bae0e432b1528e69dd893cbe9"
        )

        var offOpts = defOpts
        offOpts.enableThinking = .bool(false)
        XCTAssertEqual(
            sha256Hex(try tpl.render(messages: simpleMsgs, options: offOpts)),
            "6bca58c71ae6de495b9761da8523d39fbfc7631bae0e432b1528e69dd893cbe9"
        )

        var onOpts = defOpts
        onOpts.enableThinking = .bool(true)
        XCTAssertEqual(
            sha256Hex(try tpl.render(messages: simpleMsgs, options: onOpts)),
            "8c05713a710dcf51a2b9bd899c77bb7ca188c9719f60b9f4f46756ee914a48c2"
        )

        let weatherTool = try QWJson.parse("""
        {"type":"function","function":{"name":"get_weather","description":"Get the current weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}
        """)
        var toolsOff = offOpts
        toolsOff.tools = .array([weatherTool])
        XCTAssertEqual(
            sha256Hex(try tpl.render(messages: simpleMsgs, options: toolsOff)),
            "b2083e34eb67610af542c3a3541e33adc98c08ea86a8d9ca22cf9888cdd1a5c0"
        )

        var toolsOn = onOpts
        toolsOn.tools = .array([weatherTool])
        XCTAssertEqual(
            sha256Hex(try tpl.render(messages: simpleMsgs, options: toolsOn)),
            "c9f2eb6b5215247f28d8b2393708d3b139f4f53d7e9a9f55b8a5d2febaa30558"
        )

        let multiTurn: [QWJson] = [
            .object([("role", .string("user")), ("content", .string("What is the weather in Kazan?"))]),
            .object([
                ("role", .string("assistant")),
                ("content", .string("")),
                ("tool_calls", .array([
                    .object([
                        ("id", .string("call_1")),
                        ("type", .string("function")),
                        ("function", .object([
                            ("name", .string("get_weather")),
                            ("arguments", .object([("city", .string("Kazan"))])),
                        ])),
                    ]),
                ])),
            ]),
            .object([("role", .string("tool")), ("name", .string("get_weather")), ("content", .string("{\"temp_c\": -3}"))]),
        ]
        XCTAssertEqual(
            sha256Hex(try tpl.render(messages: multiTurn, options: toolsOff)),
            "520f516285d8ab6c7194a0fcc1334a96dc1a88f1fc2784d3d13aeb78e6078dd0"
        )
        XCTAssertEqual(
            sha256Hex(try tpl.render(messages: multiTurn, options: toolsOn)),
            "2ad2319ca813011216a5136559611b274f58845f4a5ba4b37e4df9377c77d290"
        )
    }

    private func sha256Hex(_ text: String) -> String {
        SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined()
    }
}
