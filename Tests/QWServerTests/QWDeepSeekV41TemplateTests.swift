// QWDeepSeekV41TemplateTests.swift — Tests spaced DSML tool calls, delimited ViT grid planning,
// and official DeepSeek-V4.1 chat_template.jinja parity against encoding.py goldens.
import CryptoKit
import Foundation
import XCTest
import QWCore
import QWMM
@testable import QWServer
import QWToken
import QWVision

final class QWDeepSeekV41TemplateTests: XCTestCase {
    private static let defaultSnapshot = NSHomeDirectory()
        + "/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/"
        + "snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522"

    private static func sha256Hex(_ text: String) -> String {
        let digest = SHA256.hash(data: Data(text.utf8))
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    func testSpacedDSMLEnvelopeDetectionAndParsing() throws {
        let env = QWToolCallEnvelope.detect(
            in: "<｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\"></｜DSML｜ invoke></｜DSML｜ calls>"
        )
        XCTAssertEqual(env, .dsmlSpaced)

        let lookupTool = try QWJson.parse("""
        {"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"},"limit":{"type":"integer"},"strict":{"type":"boolean"}}}}}
        """)
        let sample = "<think>Check query.</think>Running lookup.\n"
            + "<｜DSML｜ calls>\n"
            + "<｜DSML｜ invoke name=\"lookup\">\n"
            + "<｜DSML｜ parameter name=\"q\" string=\"true\">42</｜DSML｜ parameter>\n"
            + "<｜DSML｜ parameter name=\"limit\" string=\"false\">5</｜DSML｜ parameter>\n"
            + "<｜DSML｜ parameter name=\"strict\" string=\"false\">true</｜DSML｜ parameter>\n"
            + "</｜DSML｜ invoke>\n"
            + "</｜DSML｜ calls>"

        let parsed = QWToolCallParser.parse(
            text: sample, tools: [lookupTool], startsInThinking: false,
            toolEnvelopes: [.dsmlSpaced, .standard]
        )
        XCTAssertEqual(parsed.reasoningContent, "Check query.")
        XCTAssertEqual(parsed.content, "Running lookup.")
        XCTAssertEqual(parsed.finishReason, "tool_calls")
        XCTAssertEqual(parsed.toolCalls?.count, 1)
        XCTAssertEqual(parsed.toolCalls?[0].function.name, "lookup")
        XCTAssertEqual(parsed.toolCalls?[0].function.arguments, "{\"q\":\"42\",\"limit\":5,\"strict\":true}")

        let stream = QWChatStreamParser(
            startsInReasoning: false, allowToolCalls: true, allowReasoningTags: true,
            toolEnvelopes: [.dsmlSpaced, .standard]
        )
        var idx = sample.startIndex
        while idx < sample.endIndex {
            let next = sample.index(idx, offsetBy: 3, limitedBy: sample.endIndex) ?? sample.endIndex
            _ = stream.feed(String(sample[idx..<next]))
            idx = next
        }
        _ = stream.finish()
        let streamed = stream.result(tools: [lookupTool], truncated: false)
        XCTAssertEqual(streamed.reasoningContent, "Check query.")
        XCTAssertEqual(streamed.content, "Running lookup.")
        XCTAssertEqual(streamed.finishReason, "tool_calls")
        XCTAssertEqual(streamed.toolCalls?.count, 1)
        XCTAssertEqual(streamed.toolCalls?[0].function.arguments, "{\"q\":\"42\",\"limit\":5,\"strict\":true}")

        let coercedSample = "<｜DSML｜ calls>\n"
            + "<｜DSML｜ invoke name=\"lookup\">\n"
            + "<｜DSML｜ parameter name=\"q\" string=\"true\">42</｜DSML｜ parameter>\n"
            + "<｜DSML｜ parameter name=\"limit\" string=\"true\">5</｜DSML｜ parameter>\n"
            + "<｜DSML｜ parameter name=\"strict\" string=\"true\">true</｜DSML｜ parameter>\n"
            + "</｜DSML｜ invoke>\n"
            + "</｜DSML｜ calls>"
        let coerced = QWToolCallParser.parse(
            text: coercedSample, tools: [lookupTool], startsInThinking: false,
            toolEnvelopes: [.dsmlSpaced, .standard]
        )
        XCTAssertEqual(coerced.toolCalls?[0].function.arguments, "{\"q\":\"42\",\"limit\":5,\"strict\":true}")
    }

    func testDelimitedImageGridPlanningMatchesReference() throws {
        let spec = QWMMSpec(
            patch: 14, temporal: 1, merge: 3, posSide: 0,
            imageToken: 129264, videoToken: -1, minPixels: 1764, maxPixels: 16_777_216,
            usesUnfoldedPatchEmbed: false, hasLearnedDelimiters: true,
            maxImageTokens: 1500, maxWhRatio: 16.0, mropeLayout: .none1D
        )
        let cases: [(w: Int, h: Int, bh: Int, bw: Int, vh: Int, vw: Int, lh: Int, lw: Int, toks: Int, direct: Bool)] = [
            (42, 42, 42, 42, 3, 3, 1, 1, 4, false),
            (56, 70, 70, 56, 5, 4, 2, 2, 8, false),
            (1024, 768, 770, 1036, 55, 74, 19, 25, 496, false),
            (2000, 100, 112, 1610, 8, 115, 3, 39, 122, true),
            (20, 20, 42, 42, 3, 3, 1, 1, 4, false),
            (4096, 4096, 1596, 1596, 114, 114, 38, 38, 1484, false),
        ]
        for c in cases {
            let plan = try qwPlanDelimitedImageGrid(width: c.w, height: c.h, spec: spec)
            XCTAssertEqual(plan.bestHeight, c.bh, "bestH mismatch for \(c.w)x\(c.h)")
            XCTAssertEqual(plan.bestWidth, c.bw, "bestW mismatch for \(c.w)x\(c.h)")
            XCTAssertEqual(plan.nVitH, c.vh, "nVitH mismatch for \(c.w)x\(c.h)")
            XCTAssertEqual(plan.nVitW, c.vw, "nVitW mismatch for \(c.w)x\(c.h)")
            XCTAssertEqual(plan.nLlmH, c.lh, "nLlmH mismatch for \(c.w)x\(c.h)")
            XCTAssertEqual(plan.nLlmW, c.lw, "nLlmW mismatch for \(c.w)x\(c.h)")
            XCTAssertEqual(plan.totalTokens, c.toks, "tokens mismatch for \(c.w)x\(c.h)")
            XCTAssertEqual(plan.grid.tokens, c.toks, "grid.tokens mismatch for \(c.w)x\(c.h)")
            XCTAssertEqual(plan.useDirectResize, c.direct, "directResize mismatch for \(c.w)x\(c.h)")
        }
    }

    func testOfficialChatTemplateMatchesEncodingPyGoldens() throws {
        try XCTSkipIf(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] == "true",
            "Local HF snapshot absent on CI"
        )
        let snapshot = ProcessInfo.processInfo.environment["QW_DEEPSEEK_V41_HF_SNAPSHOT"] ?? Self.defaultSnapshot
        let jinjaPath = snapshot + "/chat_template.jinja"
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: jinjaPath),
            "DeepSeek-V4.1 HF snapshot chat_template.jinja not present on this host"
        )

        let src = try String(contentsOfFile: jinjaPath, encoding: .utf8)
        let tpl = try QWChatTemplate(source: src)
        XCTAssertEqual(tpl.toolCallEnvelope, .dsmlSpaced)
        XCTAssertTrue(tpl.supportsThinkingTags)
        XCTAssertTrue(tpl.prefillsThinkingOpenTag)
        XCTAssertTrue(tpl.escapesStringSpecialTokensForMedia)
        // Official DeepSeek-V4.1 template natively maps all 7 OpenAI reasoning efforts (none..max).
        XCTAssertNil(tpl.supportedReasoningEfforts)
        XCTAssertTrue(tpl.handlesReasoningEffortInTemplate)

        let hello: [QWJson] = [.object([("role", .string("user")), ("content", .string("Hello"))])]
        var oSimple = QWChatTemplateOptions()
        oSimple.enableThinking = .bool(false)
        let rSimple = try tpl.render(messages: hello, options: oSimple)
        XCTAssertEqual(Self.sha256Hex(rSimple), "afa5497cfd279bf5742dd64e8883fbccfacfd1a84a5b6451b00ca7fb77d286cc",
                       "chat_simple mismatch (len=\(rSimple.utf8.count))")

        for (effort, wantHash) in [
            ("low", "cbea02f6104f3fab1856d5239acb74566f208efbe5bce8aae68cea171ed12a15"),
            ("high", "07aa7538f5ad045b5cbd3576b12bf878c2f6f5ad7b6dfdda051b21980f3324e5"),
            ("max", "d325cc40e680e6f4e9c10f02914df1ff5da1b7e1940e1e9ad78bb61713b6d7bf"),
        ] {
            var opts = QWChatTemplateOptions()
            opts.enableThinking = .bool(true)
            opts.reasoningEffort = .string(effort)
            let r = try tpl.render(messages: hello, options: opts)
            XCTAssertEqual(Self.sha256Hex(r), wantHash, "think_\(effort) mismatch (len=\(r.utf8.count))")
        }
        for aliasEffort in ["none", "minimal", "medium", "xhigh"] {
            var opts = QWChatTemplateOptions()
            opts.enableThinking = .bool(true)
            opts.reasoningEffort = .string(aliasEffort)
            let r = try tpl.render(messages: hello, options: opts)
            XCTAssertTrue(r.hasSuffix("<think>"), "alias effort \(aliasEffort) failed")
        }

        let weatherTool = try QWJson.parse("""
        {"type":"function","function":{"description":"Get weather","name":"get_weather","parameters":{"properties":{"city":{"type":"string"}},"required":["city"],"type":"object"}}}
        """)
        var oTools = QWChatTemplateOptions()
        oTools.enableThinking = .bool(false)
        oTools.tools = .array([weatherTool])
        let rTools = try tpl.render(
            messages: [.object([("role", .string("user")), ("content", .string("Weather in Paris?"))])],
            options: oTools
        )
        XCTAssertEqual(Self.sha256Hex(rTools), "c10577a40212695b5ca428ccf78fdc97b4a1fb319d188121f5e4c17146c169fb",
                       "tools_chat mismatch (len=\(rTools.utf8.count))")

        let mmMsgs: [QWJson] = [.object([
            ("role", .string("user")),
            ("content", .array([
                .object([("type", .string("image"))]),
                .object([("type", .string("text")), ("text", .string("Describe this."))]),
            ])),
        ])]
        var oMM = QWChatTemplateOptions()
        oMM.enableThinking = .bool(true)
        oMM.reasoningEffort = .string("high")
        let rMM = try tpl.render(messages: mmMsgs, options: oMM)
        XCTAssertEqual(Self.sha256Hex(rMM), "37e9350708a409a20bdb5abb9ed7504e020f4dadd7e461f1204b29047cdb6563",
                       "multimodal mismatch (len=\(rMM.utf8.count))")
    }

    func testEmptySequenceNormalizerAccepted() throws {
        var vocab: [String: Int] = [:]
        var nextExtra = 256
        for b in 0..<256 {
            let direct = (33...126).contains(b) || (161...172).contains(b) || (174...255).contains(b)
            let cp = direct ? b : nextExtra
            if !direct { nextExtra += 1 }
            vocab[String(UnicodeScalar(cp)!)] = b
        }
        vocab["Hi"] = 256
        let obj: [String: Any] = [
            "version": "1.0",
            "normalizer": ["type": "Sequence", "normalizers": [] as [Any]],
            "pre_tokenizer": [
                "type": "Sequence",
                "pretokenizers": [
                    ["type": "Split", "pattern": ["Regex": "[A-Za-z]+"], "behavior": "Isolated", "invert": false],
                    ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false],
                ],
            ],
            "model": ["type": "BPE", "vocab": vocab, "merges": ["H i"]],
            "added_tokens": [] as [Any],
        ]
        let tok = try QWTokenizer(json: try JSONSerialization.data(withJSONObject: obj))
        XCTAssertEqual(try tok.encode("Hi"), [256])
        XCTAssertEqual(try tok.decode([256]), "Hi")
    }

    func testSpacedDSMLAcceptsBareClosingTagsWhilePreservingLiteralCloseInString() throws {
        let bookTool = try QWJson.parse("""
        {"type":"function","function":{"name":"book_table","parameters":{"type":"object","properties":{"outdoor":{"type":"boolean"},"note":{"type":"string"}},"required":["outdoor"]}}}
        """)
        let bareClose = "<｜DSML｜ calls>\n"
            + "<｜DSML｜ invoke name=\"book_table\">\n"
            + "<｜DSML｜ parameter name=\"outdoor\" string=\"false\">true</parameter>\n"
            + "</invoke>\n"
            + "</｜DSML｜ calls>"
        let parsed = QWToolCallParser.parse(
            text: bareClose, tools: [bookTool], startsInThinking: false,
            toolEnvelopes: [.dsmlSpaced, .standard]
        )
        XCTAssertEqual(parsed.toolCalls?.count, 1)
        XCTAssertEqual(parsed.toolCalls?[0].function.name, "book_table")
        XCTAssertEqual(parsed.toolCalls?[0].function.arguments, "{\"outdoor\":true}")

        let literalInString = "<｜DSML｜ calls>\n"
            + "<｜DSML｜ invoke name=\"book_table\">\n"
            + "<｜DSML｜ parameter name=\"outdoor\" string=\"false\">true</｜DSML｜ parameter>\n"
            + "<｜DSML｜ parameter name=\"note\" string=\"true\">literal </parameter> kept</｜DSML｜ parameter>\n"
            + "</｜DSML｜ invoke>\n"
            + "</｜DSML｜ calls>"
        let litParsed = QWToolCallParser.parse(
            text: literalInString, tools: [bookTool], startsInThinking: false,
            toolEnvelopes: [.dsmlSpaced, .standard]
        )
        XCTAssertEqual(litParsed.toolCalls?.count, 1)
        XCTAssertEqual(litParsed.toolCalls?[0].function.arguments, "{\"outdoor\":true,\"note\":\"literal </parameter> kept\"}")
    }

    func testCrossEnvelopeBareCloseTagMultiParamMultiInvokeAndLiteralSafety() throws {
        let tool = try QWJson.parse("""
        {"type":"function","function":{"name":"create_note","parameters":{"type":"object","properties":{"title":{"type":"string"},"body":{"type":"string"}}}}}
        """)
        let families: [(env: QWToolCallEnvelope, invOpen: String, invClose: String, pOpen: String, pClose: String)] = [
            (.dsmlSpaced, "<｜DSML｜ invoke", "</｜DSML｜ invoke>", "<｜DSML｜ parameter", "</｜DSML｜ parameter>"),
            (.gcml, "<｜GCML｜invoke", "</｜GCML｜invoke>", "<｜GCML｜parameter", "</｜GCML｜parameter>"),
            (.atem, "<atem:invoke", "</atem:invoke>", "<atem:parameter", "</atem:parameter>"),
        ]
        for fam in families {
            let mixedClose = "\(fam.env.openTag)\n"
                + "\(fam.invOpen) name=\"create_note\">\n"
                + "\(fam.pOpen) name=\"title\" string=\"true\">Hi</parameter>\n"
                + "\(fam.pOpen) name=\"body\" string=\"true\">World\(fam.pClose)\n"
                + "\(fam.invClose)\n"
                + "\(fam.env.closeTag)"
            let pMixed = QWToolCallParser.parse(text: mixedClose, tools: [tool], toolEnvelopes: [fam.env])
            XCTAssertEqual(pMixed.toolCalls?.count, 1, "mixed close count for \(fam.env.openTag)")
            XCTAssertEqual(pMixed.toolCalls?[0].function.arguments, "{\"title\":\"Hi\",\"body\":\"World\"}", "mixed close for \(fam.env.openTag)")
            XCTAssertTrue(QWToolCallParser.isBalancedToolPayload(Substring(mixedClose.dropFirst(fam.env.openTag.count).dropLast(fam.env.closeTag.count))))
            XCTAssertFalse(QWToolCallParser.hasUnclosedLiteralContainer(Substring(mixedClose.dropFirst(fam.env.openTag.count).dropLast(fam.env.closeTag.count))))

            let bothBare = "\(fam.env.openTag)\n"
                + "\(fam.invOpen) name=\"create_note\">\n"
                + "\(fam.pOpen) name=\"title\" string=\"true\">A</parameter>\n"
                + "\(fam.pOpen) name=\"body\" string=\"true\">B</parameter>\n"
                + "</invoke>\n"
                + "\(fam.invOpen) name=\"create_note\">\n"
                + "\(fam.pOpen) name=\"title\" string=\"true\">C</parameter>\n"
                + "\(fam.pOpen) name=\"body\" string=\"true\">D\(fam.pClose)\n"
                + "\(fam.invClose)\n"
                + "\(fam.env.closeTag)"
            let pBothBare = QWToolCallParser.parse(text: bothBare, tools: [tool], toolEnvelopes: [fam.env])
            XCTAssertEqual(pBothBare.toolCalls?.count, 2, "both-bare invoke count for \(fam.env.openTag)")
            XCTAssertEqual(pBothBare.toolCalls?[0].function.arguments, "{\"title\":\"A\",\"body\":\"B\"}", "invoke 1 for \(fam.env.openTag)")
            XCTAssertEqual(pBothBare.toolCalls?[1].function.arguments, "{\"title\":\"C\",\"body\":\"D\"}", "invoke 2 for \(fam.env.openTag)")

            let stream = QWChatStreamParser(startsInReasoning: false, allowToolCalls: true, toolEnvelopes: [fam.env])
            _ = stream.feed(bothBare)
            _ = stream.finish()
            let sRes = stream.result(tools: [tool], truncated: false)
            XCTAssertEqual(sRes.toolCalls?.count, 2, "stream bare-close count for \(fam.env.openTag)")

            let literalEnd = "\(fam.env.openTag)\n"
                + "\(fam.invOpen) name=\"create_note\">\n"
                + "\(fam.pOpen) name=\"title\" string=\"true\">ends with </parameter>\(fam.pClose)\n"
                + "\(fam.pOpen) name=\"body\" string=\"true\">literal </parameter> mid\(fam.pClose)\n"
                + "\(fam.invClose)\n"
                + "\(fam.env.closeTag)"
            let pLit = QWToolCallParser.parse(text: literalEnd, tools: [tool], toolEnvelopes: [fam.env])
            XCTAssertEqual(pLit.toolCalls?.count, 1, "literal end count for \(fam.env.openTag)")
            XCTAssertEqual(
                pLit.toolCalls?[0].function.arguments,
                "{\"title\":\"ends with </parameter>\",\"body\":\"literal </parameter> mid\"}",
                "literal </parameter> must survive for \(fam.env.openTag)"
            )
        }
    }
}
