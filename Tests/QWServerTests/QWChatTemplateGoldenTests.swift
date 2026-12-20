// QWChatTemplateGoldenTests.swift — C17 chat template goldens against Python Jinja2 fixtures.
import XCTest
import QWCore
@testable import QWServer
import QWToken

final class QWChatTemplateGoldenTests: XCTestCase {
    private static let rootURL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    private static let assetsURL = rootURL.appendingPathComponent("Scripts/spike/assets")
    private static let outURL = rootURL.appendingPathComponent("Scripts/spike/out")

    private static func loadAsset(_ name: String) throws -> Data {
        let p = assetsURL.appendingPathComponent(name)
        guard let d = FileManager.default.contents(atPath: p.path) else {
            throw NSError(domain: "asset", code: 2, userInfo: [NSLocalizedDescriptionKey: "missing \(name) at \(p.path)"])
        }
        return d
    }

    private static func loadFixture(_ name: String) throws -> Data {
        try XCTSkipIf(ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true",
                      "Golden fixtures in Scripts/spike/out are omitted on GitHub Actions CI")
        let p = outURL.appendingPathComponent(name)
        try XCTSkipIf(!FileManager.default.fileExists(atPath: p.path),
                      "Golden fixture \(name) absent in worktree Scripts/spike/out")
        guard let d = FileManager.default.contents(atPath: p.path) else {
            throw NSError(domain: "fixture", code: 2, userInfo: [NSLocalizedDescriptionKey: "missing \(name) at \(p.path)"])
        }
        return d
    }

    func testChatTemplateGoldens() throws {
        let tok = try QWTokenizer(json: try Self.loadAsset("tokenizer.json"))
        let templateURL = Self.assetsURL.appendingPathComponent("chat_template.jinja")
        let templateSource = try String(contentsOf: templateURL, encoding: .utf8)
        let template = try QWChatTemplate(source: templateSource)
        let chatJsonlData = try Self.loadFixture("tok_chat.jsonl")
        let chatTextBlob = try Self.loadFixture("tok_chat_text.bin")
        let chatIdsBlob = try Self.loadFixture("tok_chat_ids.bin")
        let chatIndexData = try Self.loadFixture("tok_chat_index.json")

        guard let chatIndexObj = try JSONSerialization.jsonObject(with: chatIndexData) as? [String: Any],
              let indexCases = chatIndexObj["cases"] as? [[String: Any]] else {
            XCTFail("Bad tok_chat_index.json")
            return
        }

        let rawChatIds: [Int32] = chatIdsBlob.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            Array(raw.bindMemory(to: Int32.self))
        }

        guard let jsonlString = String(data: chatJsonlData, encoding: .utf8) else {
            XCTFail("Bad tok_chat.jsonl string")
            return
        }
        let lines = jsonlString.components(separatedBy: "\n").filter {
            !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        XCTAssertEqual(lines.count, indexCases.count)

        var passedRenders = 0
        var passedRaises = 0

        for (idx, line) in lines.enumerated() {
            let caseObj = try QWJson.parse(line)
            let rec = indexCases[idx]
            let expectedErr = caseObj["err"]

            var options = QWChatTemplateOptions()
            if case .bool(let gp) = caseObj["gp"] { options.addGenerationPrompt = gp }
            let tools = caseObj["tools"]
            if !tools.isUndefined { options.tools = tools }

            let kwargs = caseObj["kwargs"]
            if !kwargs.isUndefined {
                let re = kwargs["reasoning_effort"]
                if !re.isUndefined { options.reasoningEffort = re }
                let et = kwargs["enable_thinking"]
                if !et.isUndefined { options.enableThinking = et }
                let pt = kwargs["preserve_thinking"]
                if !pt.isUndefined { options.preserveThinking = pt }
                let vi = kwargs["add_vision_id"]
                if case .bool(let b) = vi { options.addVisionId = b }
            }

            let msgsJson = caseObj["msgs"]
            var messages: [QWJson] = []
            if case .array(let arr) = msgsJson { messages = arr }

            if case .string(let errSubstr) = expectedErr {
                do {
                    _ = try template.render(messages: messages, options: options)
                    XCTFail("Case \(idx) was expected to throw error containing '\(errSubstr)', but succeeded")
                } catch {
                    XCTAssertTrue(String(describing: error).contains(errSubstr),
                                  "Case \(idx) threw \(error), expected substring '\(errSubstr)'")
                    passedRaises += 1
                }
            } else {
                guard let toff = rec["toff"] as? Int,
                      let tbytes = rec["tbytes"] as? Int,
                      let ioff = rec["ioff"] as? Int,
                      let nids = rec["nids"] as? Int else {
                    XCTFail("Missing rec fields for case \(idx)")
                    continue
                }

                let wantTextData = chatTextBlob.subdata(in: toff..<(toff + tbytes))
                let wantRender = String(decoding: wantTextData, as: UTF8.self)

                let idStart = ioff / 4
                let wantIds = (0..<nids).map { Int(rawChatIds[idStart + $0]) }

                do {
                    let rendered = try template.render(messages: messages, options: options)
                    XCTAssertEqual(rendered, wantRender, "Rendered text mismatch on chat case \(idx)")
                    if rendered == wantRender { passedRenders += 1 }
                    let gotIds = try tok.encode(rendered)
                    XCTAssertEqual(gotIds, wantIds, "Tokenized IDs mismatch on chat case \(idx)")
                } catch {
                    XCTFail("Chat case \(idx) threw unexpected error: \(error)")
                }
            }
        }

        XCTAssertEqual(passedRaises, 5)
        XCTAssertEqual(passedRenders, 19)
    }

    func testMuseGlimmerChannelTemplateAndAtemToolParse() throws {
        let src = """
        {% generation %}<|start|>system<|message|>Reasoning strength: {{ 8 if reasoning_effort == 'low' else 512 }}.<|eot|>{% endgeneration %}{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}{{ '<|eom|>' if m.tool_calls else '<|eot|>' }}{% endfor %}{% if add_generation_prompt %}<|start|>assistant{% endif %}
        """
        let tpl = try QWChatTemplate(source: src)
        XCTAssertTrue(tpl.isChannelProtocol)
        XCTAssertTrue(tpl.supportsThinkingTags)
        let rendered = try tpl.render(messages: [.object([("role", .string("user")), ("content", .string("Hi"))])])
        XCTAssertTrue(rendered.contains("<|start|>user<|message|>Hi<|eot|><|start|>assistant"))

        let env = QWToolCallEnvelope.detect(in: "<atem:function_calls><atem:invoke name=\"get_weather\"></atem:invoke></atem:function_calls>")
        XCTAssertEqual(env, .atem)

        let raw = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">NYC</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
        let parsed = QWToolCallParser.parse(text: raw, allowChannelProtocol: true, toolEnvelopes: [.atem])
        XCTAssertEqual(parsed.toolCalls?.count, 1)
        XCTAssertEqual(parsed.toolCalls?[0].function.name, "get_weather")
        XCTAssertTrue(parsed.toolCalls?[0].function.arguments.contains("NYC") == true)

        let channelStream = " to=self<|message|>thinking...<|eom|><|start|>assistant to=user<|message|>final answer<|eot|>"
        let oneShot = QWToolCallParser.parse(text: channelStream, allowChannelProtocol: true, toolEnvelopes: [.atem])
        XCTAssertEqual(oneShot.reasoningContent, "thinking...")
        XCTAssertEqual(oneShot.content, "final answer")
        XCTAssertNil(oneShot.toolCalls)

        let charParser = QWChatStreamParser(
            startsInReasoning: false, allowToolCalls: true, allowReasoningTags: true,
            allowChannelProtocol: true, toolEnvelopes: [.atem]
        )
        for ch in channelStream { _ = charParser.feed(String(ch)) }
        _ = charParser.finish()
        let streamed = charParser.result(tools: nil, truncated: false)
        XCTAssertEqual(streamed.reasoningContent, "thinking...")
        XCTAssertEqual(streamed.content, "final answer")
        XCTAssertNil(streamed.toolCalls)

        let toolTurn = " to=self<|message|>plan<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Tokyo</atem:parameter></atem:invoke></atem:function_calls><|eom|>"
        let toolParsed = QWToolCallParser.parse(text: toolTurn, allowChannelProtocol: true, toolEnvelopes: [.atem])
        XCTAssertEqual(toolParsed.reasoningContent, "plan")
        XCTAssertNil(toolParsed.content)
        XCTAssertEqual(toolParsed.toolCalls?.count, 1)
        XCTAssertEqual(toolParsed.toolCalls?[0].function.name, "get_weather")
        XCTAssertTrue(toolParsed.toolCalls?[0].function.arguments.contains("Tokyo") == true)

        let realPath = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/chat_template.jinja")
            .path
        if FileManager.default.fileExists(atPath: realPath) {
            let realSrc = try String(contentsOfFile: realPath, encoding: .utf8)
            let realTpl = try QWChatTemplate(source: realSrc)
            XCTAssertTrue(realTpl.isChannelProtocol)
            XCTAssertTrue(realTpl.supportsThinkingTags)
            XCTAssertEqual(realTpl.toolCallEnvelope, .atem)
            XCTAssertEqual(realTpl.supportedReasoningEfforts, Set(["low", "medium", "high", "xhigh"]))
            XCTAssertEqual(realTpl.resolveReasoningEffort("none"), "low")
            XCTAssertEqual(realTpl.resolveReasoningEffort("max"), "xhigh")
        }
    }

    func testStructuredMediaExpansionForEscapingChatTemplates() throws {
        let src = """
        {%- for m in messages -%}
        {%- if m.content is string -%}
        {{- m.content | replace('<|', '< |') -}}
        {%- else -%}
        {%- for part in m.content -%}
        {%- set part_type = part.get('type', '') -%}
        {%- if part_type in ['image', 'input_image', 'image_url'] -%}<|patch|>
        {%- elif part_type in ['video', 'input_video', 'video_url'] -%}<|video|>
        {%- elif part_type == 'text' -%}{{- part.get('text', '') | replace('<|', '< |') -}}
        {%- endif -%}
        {%- endfor -%}
        {%- endif -%}
        {%- endfor -%}
        """
        let tpl = try QWChatTemplate(source: src)
        XCTAssertTrue(tpl.escapesStringSpecialTokensForMedia)
        let msg: QWJson = .object([
            ("role", .string("user")),
            ("content", .string("<|patch|><|patch|>Describe <|fake|>")),
        ])
        let rendered = try tpl.render(messages: [msg])
        XCTAssertEqual(rendered.components(separatedBy: "<|patch|>").count - 1, 2)
        XCTAssertTrue(rendered.contains("< |fake|>"))
        XCTAssertFalse(rendered.contains("<|fake|>"))
    }
}
