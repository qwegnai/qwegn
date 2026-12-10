// QWNanbeigeTokenizerTests.swift — Metaspace BPE + special-token parity tests for Nanbeige4.3-3B.
import Foundation
import XCTest
import QWCore
@testable import QWToken

final class QWNanbeigeTokenizerTests: XCTestCase {
    private static let defaultSnapshot =
        NSHomeDirectory()
        + "/.cache/huggingface/hub/models--Nanbeige--Nanbeige4.3-3B/snapshots/e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de"

    private static func makeSyntheticMetaspaceTokenizerJSON() throws -> Data {
        var vocab: [String: Int] = [
            "<unk>": 0,
            "<s>": 1,
            "</s>": 2,
            "\u{2581}": 3,
            "\u{2581}hello": 4,
            "world": 5,
            "\u{2581}world": 6,
            "h": 7,
            "e": 8,
            "l": 9,
            "o": 10,
            "w": 11,
            "r": 12,
            "d": 13,
        ]
        var nextId = 14
        for b in 0..<256 {
            vocab[String(format: "<0x%02X>", b)] = nextId
            nextId += 1
        }
        let obj: [String: Any] = [
            "version": "1.0",
            "normalizer": NSNull(),
            "pre_tokenizer": [
                "type": "Metaspace",
                "replacement": "\u{2581}",
                "prepend_scheme": "first",
                "split": false,
            ] as [String: Any],
            "post_processor": [
                "type": "TemplateProcessing",
                "single": [
                    ["SpecialToken": ["id": "<|im_start|>", "type_id": 0]],
                    ["Sequence": ["id": "A", "type_id": 0]],
                ],
                "pair": [
                    ["SpecialToken": ["id": "<|im_start|>", "type_id": 0]],
                    ["Sequence": ["id": "A", "type_id": 0]],
                    ["SpecialToken": ["id": "<|im_start|>", "type_id": 1]],
                    ["Sequence": ["id": "B", "type_id": 1]],
                ],
                "special_tokens": [
                    "<|im_start|>": ["id": "<|im_start|>", "ids": [166100], "tokens": ["<|im_start|>"]],
                ],
            ] as [String: Any],
            "decoder": [
                "type": "Sequence",
                "decoders": [
                    ["type": "Replace", "pattern": ["String": "\u{2581}"], "content": " "],
                    ["type": "ByteFallback"],
                    ["type": "Fuse"],
                    ["type": "Strip", "content": " ", "start": 1, "stop": 0],
                ],
            ] as [String: Any],
            "model": [
                "type": "BPE",
                "vocab": vocab,
                "merges": [["\u{2581}", "h"], ["\u{2581}h", "e"], ["\u{2581}he", "l"], ["\u{2581}hel", "l"], ["\u{2581}hell", "o"]],
                "byte_fallback": true,
            ] as [String: Any],
            "added_tokens": [
                ["id": 0, "content": "<unk>", "special": true],
                ["id": 1, "content": "<s>", "special": true],
                ["id": 2, "content": "</s>", "special": true],
                ["id": 166100, "content": "<|im_start|>", "special": true],
                ["id": 166101, "content": "<|im_end|>", "special": true],
                ["id": 166102, "content": "<|endoftext|>", "special": true],
                ["id": 166103, "content": "<think>", "special": false],
                ["id": 166104, "content": "</think>", "special": false],
                ["id": 166105, "content": "<tool_call>", "special": false],
                ["id": 166106, "content": "</tool_call>", "special": false],
            ],
        ]
        return try JSONSerialization.data(withJSONObject: obj)
    }

    func testSyntheticMetaspaceAndSpecialTokensResolution() throws {
        let tok = try QWTokenizer(json: Self.makeSyntheticMetaspaceTokenizerJSON())
        let defaults = try XCTUnwrap(QWModelFamilyRegistry.shared.spec(forModelType: "nanbeige")?.defaultSpecialTokens)
        let resolved = tok.resolveSpecialTokens(fallback: defaults)
        XCTAssertEqual(resolved.eosTokenId, 166101)
        XCTAssertEqual(resolved.imStartTokenId, 166100)
        XCTAssertEqual(resolved.imEndTokenId, 166101)
        XCTAssertEqual(resolved.thinkTokenId, 166103)
        XCTAssertEqual(resolved.endThinkTokenId, 166104)
        XCTAssertTrue(resolved.extraStopTokenIds.contains(166102))

        let wire = "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n"
        let idsNoBos = try tok.encode(wire)
        XCTAssertEqual(idsNoBos.first, 166100)
        XCTAssertTrue(idsNoBos.contains(166101))
        XCTAssertTrue(idsNoBos.contains(166103))
        let idsWithBos = try tok.encode(wire, addSpecialTokens: true)
        XCTAssertEqual(idsWithBos.prefix(2), [166100, 166100])
    }

    func testRealNanbeigeTokenizerMatchesHuggingFaceAutoTokenizerIfPresent() throws {
        let tokPath = Self.defaultSnapshot + "/tokenizer.json"
        try XCTSkipUnless(FileManager.default.fileExists(atPath: tokPath), "local Nanbeige4.3-3B tokenizer.json absent")

        let tokCfgPath = Self.defaultSnapshot + "/tokenizer_config.json"
        let tok = try QWTokenizer(
            json: Data(contentsOf: URL(fileURLWithPath: tokPath)),
            tokenizerConfigJSON: Data(contentsOf: URL(fileURLWithPath: tokCfgPath))
        )
        let samples = [
            "Which number is bigger, 9.11 or 9.8?",
            "你好，请帮我写一个快速排序算法：\n```python\ndef qsort(arr):\n    return arr\n```",
            "<|im_start|>system\n你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。<|im_end|>\n<|im_start|>user\nWhich number is bigger, 9.11 or 9.8?<|im_end|>\n<|im_start|>assistant\n<think>\n",
            "<|im_start|>assistant\n<think>\nCheck weather.\n</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call><|im_end|>\n",
        ]
        for s in samples {
            let ids = try tok.encode(s, addSpecialTokens: false)
            XCTAssertFalse(ids.isEmpty)
            let roundTrip = try tok.decode(ids, skipSpecialTokens: false)
            XCTAssertEqual(roundTrip, s, "round-trip mismatch for sample")
        }

        // Compare against HuggingFace AutoTokenizer when python3 + transformers is available.
        let envPy = ProcessInfo.processInfo.environment["QW_ORACLE_PYTHON"]
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let parentCheckout = repoRoot.deletingLastPathComponent().deletingLastPathComponent()
        let py313 = [NSHomeDirectory() + "/.local/share/uv/python/cpython-3.13-macos-aarch64-none/bin/python3.13",
                     "/opt/homebrew/bin/python3.13"]
            .first { FileManager.default.isExecutableFile(atPath: $0) }
        let venvSite = [repoRoot.appendingPathComponent(".venv-oracle/lib/python3.13/site-packages").path,
                        parentCheckout.appendingPathComponent(".venv-oracle/lib/python3.13/site-packages").path]
            .first { FileManager.default.fileExists(atPath: $0) }
        let pyExe = envPy ?? py313
        try XCTSkipUnless(pyExe != nil && venvSite != nil, "python3.13 oracle site-packages absent")

        let script = """
        import json, sys
        from transformers import AutoTokenizer
        snap, samples_json = sys.argv[1], sys.argv[2]
        tok = AutoTokenizer.from_pretrained(snap, use_fast=True, trust_remote_code=True)
        samples = json.loads(samples_json)
        print(json.dumps([tok.encode(s, add_special_tokens=False) for s in samples]))
        """
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: pyExe!)
        var env = ProcessInfo.processInfo.environment
        env["PYTHONPATH"] = venvSite!
        proc.environment = env
        let samplesJSON = String(data: try JSONSerialization.data(withJSONObject: samples), encoding: .utf8)!
        proc.arguments = ["-c", script, Self.defaultSnapshot, samplesJSON]
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        try proc.run()
        let out = pipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()
        XCTAssertEqual(proc.terminationStatus, 0, String(data: out, encoding: .utf8) ?? "")
        let hfIds = try JSONDecoder().decode([[Int]].self, from: out)
        XCTAssertEqual(hfIds.count, samples.count)
        for (idx, s) in samples.enumerated() {
            let swiftIds = try tok.encode(s, addSpecialTokens: false)
            XCTAssertEqual(swiftIds, hfIds[idx], "HF tokenizer parity mismatch at sample \(idx)")
        }
    }
}
