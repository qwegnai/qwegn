// QWTekkenTokenizerTests.swift — Tests native Mistral Tekken v15 encoding, decoding, special tokens, and offsets.
import Foundation
import XCTest
import QWCore
@testable import QWToken

final class QWTekkenTokenizerTests: XCTestCase {
    private static func makeSyntheticTekkenJSON() throws -> Data {
        var vocab: [[String: Any]] = []
        for b in 0..<256 {
            vocab.append([
                "rank": b,
                "token_bytes": Data([UInt8(b)]).base64EncodedString(),
                "token_str": String(decoding: [UInt8(b)], as: UTF8.self),
            ])
        }
        let extraPieces: [(Int, [UInt8])] = [
            (256, Array("th".utf8)),
            (257, Array("e".utf8)),
            (258, Array("he".utf8)),
            (259, Array("the".utf8)),
            (260, Array("llo".utf8)),
            (261, Array("🔥".utf8)),
            (262, Array(" world".utf8)),
            // Stale-candidate regression graph for " gated" (full piece absent from vocab):
            // "at" (263), "ed" (264), " g" (265), "ated" (266), and higher-rank " gat" (267).
            (263, Array("at".utf8)),
            (264, Array("ed".utf8)),
            (265, Array(" g".utf8)),
            (266, Array("ated".utf8)),
            (267, Array(" gat".utf8)),
        ]
        var nextRank = 256
        for (_, bytes) in extraPieces {
            if bytes.count == 1 { continue }
            vocab.append([
                "rank": nextRank,
                "token_bytes": Data(bytes).base64EncodedString(),
                "token_str": String(decoding: bytes, as: UTF8.self),
            ])
            nextRank += 1
        }
        let specials: [[String: Any]] = [
            ["rank": 0, "token_str": "<unk>", "is_control": true],
            ["rank": 1, "token_str": "<s>", "is_control": true],
            ["rank": 2, "token_str": "</s>", "is_control": true],
            ["rank": 3, "token_str": "[INST]", "is_control": true],
            ["rank": 4, "token_str": "[/INST]", "is_control": true],
            ["rank": 5, "token_str": "[SYSTEM_PROMPT]", "is_control": true],
            ["rank": 6, "token_str": "[/SYSTEM_PROMPT]", "is_control": true],
            ["rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": true],
            ["rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true],
            ["rank": 32, "token_str": "[ARGS]", "is_control": true],
            ["rank": 33, "token_str": "[CALL_ID]", "is_control": true],
            ["rank": 34, "token_str": "[THINK]", "is_control": false],
            ["rank": 35, "token_str": "[/THINK]", "is_control": false],
            ["rank": 36, "token_str": "<SPECIAL_36>", "is_control": true],
        ]
        let root: [String: Any] = [
            "config": [
                "pattern": #"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#,
                "num_vocab_tokens": 1000 + nextRank,
                "default_num_special_tokens": 1000,
                "version": "v15",
            ] as [String: Any],
            "special_tokens": specials,
            "vocab": vocab,
        ]
        return try JSONSerialization.data(withJSONObject: root)
    }

    func testTekkenSpecialControlAndThinkTokens() throws {
        let tok = try QWTokenizer(json: try Self.makeSyntheticTekkenJSON())
        XCTAssertEqual(tok.tokenId(for: "<s>"), 1)
        XCTAssertEqual(tok.tokenId(for: "</s>"), 2)
        XCTAssertEqual(tok.tokenId(for: "[TOOL_CALLS]"), 9)
        XCTAssertEqual(tok.tokenId(for: "[ARGS]"), 32)
        XCTAssertEqual(tok.tokenId(for: "[CALL_ID]"), 33)
        XCTAssertEqual(tok.tokenId(for: "[THINK]"), 34)
        XCTAssertEqual(tok.tokenId(for: "[/THINK]"), 35)

        let ids = try tok.encode("<s>[INST][THINK]the[/THINK][/INST]", addSpecialTokens: false)
        XCTAssertEqual(ids.prefix(3), [1, 3, 34])
        XCTAssertEqual(ids.suffix(2), [35, 4])
        XCTAssertEqual(try tok.decode(ids, skipSpecialTokens: false), "<s>[INST][THINK]the[/THINK][/INST]")
        XCTAssertEqual(try tok.decode(ids, skipSpecialTokens: true), "[THINK]the[/THINK]")

        let sp = tok.resolveSpecialTokens(fallback: QWModelSpecialTokens(eosTokenId: 2, imStartTokenId: 3, imEndTokenId: 2))
        XCTAssertEqual(sp.thinkTokenId, 34)
        XCTAssertEqual(sp.endThinkTokenId, 35)
        XCTAssertTrue(sp.defaultStopTokenIds.contains(2))
    }

    func testTekkenMinRankMergeAndStreamUTF8Decoding() throws {
        let tok = try QWTokenizer(json: try Self.makeSyntheticTekkenJSON())
        let ids = try tok.encode("the world🔥", addSpecialTokens: false)
        let theId = tok.tokenId(for: "the")
        let worldId = tok.tokenId(for: " world")
        let fireId = tok.tokenId(for: "🔥")
        XCTAssertNotNil(theId)
        XCTAssertNotNil(worldId)
        XCTAssertNotNil(fireId)
        XCTAssertEqual(ids, [theId!, worldId!, fireId!])
        XCTAssertEqual(try tok.decode(ids), "the world🔥")

        let fireBytes = Array("🔥".utf8)
        let byteIds = fireBytes.map { 1000 + Int($0) }
        var stream = QWStreamDecoder(tok)
        for b in byteIds.dropLast() {
            XCTAssertEqual(try stream.decode(b), "")
        }
        XCTAssertEqual(try stream.decode(byteIds.last!), "🔥")
        XCTAssertEqual(stream.flush(), "")

        let spanned = try tok.encodeWithOffsets("the world")
        XCTAssertEqual(spanned.ids, [theId!, worldId!])
        XCTAssertEqual(spanned.spans.count, 2)
        XCTAssertEqual(spanned.spans[0].utf8Range, 0..<3)
        XCTAssertEqual(spanned.spans[1].utf8Range, 3..<9)
    }

    func testResolveTokenizerFileFallbackToTekken() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qw_tekken_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let tekkenURL = dir.appendingPathComponent("tekken.json")
        try Self.makeSyntheticTekkenJSON().write(to: tekkenURL)
        XCTAssertEqual(QWTokenizer.resolveTokenizerFile(in: dir)?.lastPathComponent, "tekken.json")

        let tokURL = dir.appendingPathComponent("tokenizer.json")
        try Data("{}".utf8).write(to: tokURL)
        XCTAssertEqual(QWTokenizer.resolveTokenizerFile(in: dir)?.lastPathComponent, "tokenizer.json")
    }

    func testTekkenStaleHeapCandidateDoesNotEmitUnmergedSpan() throws {
        let tok = try QWTokenizer(json: try Self.makeSyntheticTekkenJSON())
        let ids = try tok.encode(" gated linear", addSpecialTokens: false)
        let gId = tok.tokenId(for: " g")
        let atedId = tok.tokenId(for: "ated")
        XCTAssertNotNil(gId)
        XCTAssertNotNil(atedId)
        XCTAssertEqual(Array(ids.prefix(2)), [gId!, atedId!])
        XCTAssertEqual(try tok.decode(ids), " gated linear")
    }

    func testTekkenTurnMarkersAreIncrementalBoundarySafe() throws {
        let tok = try QWTokenizer(json: try Self.makeSyntheticTekkenJSON())
        XCTAssertTrue(tok.isIncrementalBoundarySafe(marker: "[INST]", afterEnd: false))
        XCTAssertTrue(tok.isIncrementalBoundarySafe(marker: "[SYSTEM_PROMPT]", afterEnd: false))
        XCTAssertTrue(tok.isIncrementalBoundarySafe(marker: "[TOOL_RESULTS]", afterEnd: false))

        let sysPart = "<s>[SYSTEM_PROMPT]the"
        let turnPart = "[/SYSTEM_PROMPT][INST]the world[/INST]"
        let splitToks = try tok.encode(sysPart, addSpecialTokens: false) + tok.encode(turnPart, addSpecialTokens: false)
        let wholeToks = try tok.encode(sysPart + turnPart, addSpecialTokens: false)
        XCTAssertEqual(splitToks, wholeToks)
    }
}
