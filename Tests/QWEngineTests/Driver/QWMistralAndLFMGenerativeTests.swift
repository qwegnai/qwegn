// QWMistralAndLFMGenerativeTests.swift — Synthetic E2E driver tests for Mistral, LFM2, and LFM3.

import CryptoKit
import Foundation
import Metal
import XCTest
import QWCore
@testable import QWEngine

final class QWMistralAndLFMGenerativeTests: XCTestCase {
    private static func deterministicQ4Bytes(n: Int, k: Int, seed: Int) -> Data {
        let blocks = n * (k / 32)
        var data = Data(capacity: blocks * 20)
        var scale = Float16(1.0 / 256.0).bitPattern.littleEndian
        var bias = Float16(-4.02734375).bitPattern.littleEndian
        for b in 0..<blocks {
            withUnsafeBytes(of: &scale) { data.append(contentsOf: $0) }
            withUnsafeBytes(of: &bias) { data.append(contentsOf: $0) }
            for j in 0..<16 {
                let nib0 = UInt8((b * 7 + j * 3 + seed) & 0x0F)
                let nib1 = UInt8((b * 11 + j * 5 + seed + 3) & 0x0F)
                data.append(nib0 | (nib1 << 4))
            }
        }
        return data
    }

    private static func deterministicBF16Bytes(count: Int, seed: Int, isNorm: Bool = false) -> Data {
        var data = Data(capacity: count * 2)
        for i in 0..<count {
            let val: Float = isNorm
                ? (1.0 + 0.05 * Float(((i + seed) % 7) - 3))
                : (0.04 * Float(((i * 5 + seed * 13) % 19) - 9))
            var bits = val.bitPattern
            if (bits & 0x7F80_0000) != 0x7F80_0000 {
                bits = bits &+ 0x7FFF &+ ((bits >> 16) & 1)
            }
            var bf = UInt16(truncatingIfNeeded: bits >> 16).littleEndian
            withUnsafeBytes(of: &bf) { data.append(contentsOf: $0) }
        }
        return data
    }

    private static func writeSyntheticPack(
        at rootDir: URL,
        modelId: String,
        configJSON: String,
        planes: [(name: String, isQ4: Bool, shape: [Int])],
        seedBase: Int
    ) throws {
        let cfgData = Data(configJSON.utf8)
        let desc = try QWModelDescriptor.decode(configJSON: cfgData)
        let assets = rootDir.appendingPathComponent("assets")
        try FileManager.default.createDirectory(at: assets, withIntermediateDirectories: true)
        try cfgData.write(to: assets.appendingPathComponent("config.json"))
        try Data("{\"version\":\"1.0\"}".utf8).write(to: assets.appendingPathComponent("tokenizer.json"))
        try Data("bos".utf8).write(to: assets.appendingPathComponent("chat_template.jinja"))
        var mf: [String: [String: Any]] = [:]
        for name in ["config.json", "tokenizer.json", "chat_template.jinja"] {
            let d = try Data(contentsOf: assets.appendingPathComponent(name))
            let hex = SHA256.hash(data: d).map { String(format: "%02x", $0) }.joined()
            mf[name] = ["sha256": hex, "bytes": d.count]
        }
        let mfData = try JSONSerialization.data(withJSONObject: mf, options: [.sortedKeys])
        try mfData.write(to: assets.appendingPathComponent("manifest.json"))

        var file = Data("QWP1".utf8) + Data(repeating: 0, count: 8)
        var entries: [String: [String: Any]] = [:]
        func pad(_ align: Int) {
            let r = file.count % align
            if r != 0 { file.append(Data(repeating: 0, count: align - r)) }
        }
        for (idx, plane) in planes.enumerated() {
            if plane.isQ4 {
                pad(16_384)
                let off = file.count
                file.append(deterministicQ4Bytes(n: plane.shape[0], k: plane.shape[1], seed: seedBase + idx))
                pad(16_384)
                entries[plane.name] = ["shape": plane.shape, "hq4_off": off]
            } else {
                pad(256)
                let off = file.count
                let count = plane.shape.reduce(1, *)
                let isNorm = plane.name.contains("norm")
                file.append(deterministicBF16Bytes(count: count, seed: seedBase + idx, isNorm: isNorm))
                pad(256)
                entries[plane.name] = ["shape": plane.shape, "kind": "bf16", "raw_off": off]
            }
        }
        let mfHex = SHA256.hash(data: mfData).map { String(format: "%02x", $0) }.joined()
        let hdr = try JSONSerialization.data(withJSONObject: [
            "provenance": [
                "model_id": modelId,
                "geometry_digest": desc.geometryDigestV2Hex,
                "source": "synthetic",
                "sha256_source": "synthetic",
                "quant_recorded": "q4g",
                "assets_dir": "assets",
                "assets_manifest_sha256": mfHex,
            ],
            "tensors": entries,
        ], options: [.sortedKeys])
        var hdrLen = UInt64(hdr.count).littleEndian
        withUnsafeBytes(of: &hdrLen) { (raw: UnsafeRawBufferPointer) in
            file.replaceSubrange(4..<12, with: raw)
        }
        file.append(hdr)
        try file.write(to: rootDir.appendingPathComponent("model.qwp"))
    }

    private static func runGreedyTokens(
        driver: QWEngineDriver,
        prompt: [Int],
        decodeSteps: Int
    ) throws -> [Int] {
        let sess = try driver.makeSession(promptTokens: prompt.count)
        defer { driver.finishSession(sess) }
        var tok = try driver.prefill(sess, tokens: prompt)
        var out = [tok]
        for _ in 0..<decodeSteps {
            tok = try driver.decodeStep(sess, token: tok)
            out.append(tok)
        }
        return out
    }

    func testMistralDenseSlidingWindowPrefillAndDecode() throws {
        guard MTLCreateSystemDefaultDevice() != nil,
              ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true" else {
            throw XCTSkip("Requires bare-metal Apple Silicon GPU")
        }
        let h = 256, v = 256, inter = 256, qHeads = 4, kvHeads = 2, headDim = 64
        let cfg = """
        {"architectures":["MistralForCausalLM"],"model_type":"mistral","vocab_size":\(v),"hidden_size":\(h),
         "intermediate_size":\(inter),"num_hidden_layers":2,"num_attention_heads":\(qHeads),
         "num_key_value_heads":\(kvHeads),"head_dim":\(headDim),"sliding_window":8,
         "max_position_embeddings":512,"rms_norm_eps":1e-6,"rope_theta":10000.0,
         "tie_word_embeddings":false,"bos_token_id":1,"eos_token_id":2}
        """
        var planes: [(String, Bool, [Int])] = [
            ("model.embed_tokens.weight", false, [v, h]),
            ("model.norm.weight", false, [h]),
            ("lm_head.weight", true, [v, h]),
        ]
        for l in 0..<2 {
            let p = "model.layers.\(l)."
            planes += [
                (p + "input_layernorm.weight", false, [h]),
                (p + "post_attention_layernorm.weight", false, [h]),
                (p + "self_attn.q_proj.weight", true, [qHeads * headDim, h]),
                (p + "self_attn.k_proj.weight", true, [kvHeads * headDim, h]),
                (p + "self_attn.v_proj.weight", true, [kvHeads * headDim, h]),
                (p + "self_attn.o_proj.weight", true, [h, qHeads * headDim]),
                (p + "mlp.gate_proj.weight", true, [inter, h]),
                (p + "mlp.up_proj.weight", true, [inter, h]),
                (p + "mlp.down_proj.weight", true, [h, inter]),
            ]
        }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qwg-mistral-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try Self.writeSyntheticPack(at: dir, modelId: "mistral", configJSON: cfg, planes: planes, seedBase: 11)

        let driver = try QWEngineDriver(packPath: dir.path, maxTokens: 256, ropeRows: 256, kvMode: .f16, mtpDrafts: 0)
        let prompt = [1, 7, 13, 29, 31, 43, 59, 61, 71, 83, 97, 101]
        let run1 = try Self.runGreedyTokens(driver: driver, prompt: prompt, decodeSteps: 4)
        let run2 = try Self.runGreedyTokens(driver: driver, prompt: prompt, decodeSteps: 4)
        XCTAssertEqual(run1.count, 5)
        XCTAssertEqual(run1, run2)
        XCTAssertTrue(run1.allSatisfy { (0..<v).contains($0) })
    }

    func testLFM2HybridShortConvAndRollbackParity() throws {
        guard MTLCreateSystemDefaultDevice() != nil,
              ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true" else {
            throw XCTSkip("Requires bare-metal Apple Silicon GPU")
        }
        let h = 256, v = 256, inter = 256, qHeads = 4, kvHeads = 2, headDim = 64, kSize = 3
        let cfg = """
        {"architectures":["Lfm2ForCausalLM"],"model_type":"lfm2","vocab_size":\(v),"hidden_size":\(h),
         "intermediate_size":\(inter),"num_hidden_layers":2,"num_attention_heads":\(qHeads),
         "num_key_value_heads":\(kvHeads),"head_dim":\(headDim),"conv_L_cache":\(kSize),"conv_bias":false,
         "layer_types":["conv","full_attention"],"block_auto_adjust_ff_dim":false,
         "max_position_embeddings":512,"rms_norm_eps":1e-5,"rope_theta":100000.0,
         "tie_word_embeddings":false,"bos_token_id":1,"eos_token_id":2}
        """
        var planes: [(String, Bool, [Int])] = [
            ("model.embed_tokens.weight", false, [v, h]),
            ("model.embedding_norm.weight", false, [h]),
            ("lm_head.weight", true, [v, h]),
            ("model.layers.0.operator_norm.weight", false, [h]),
            ("model.layers.0.ffn_norm.weight", false, [h]),
            ("model.layers.0.conv.in_proj.weight", true, [3 * h, h]),
            ("model.layers.0.conv.conv.weight", false, [h, kSize]),
            ("model.layers.0.conv.out_proj.weight", true, [h, h]),
            ("model.layers.1.operator_norm.weight", false, [h]),
            ("model.layers.1.ffn_norm.weight", false, [h]),
            ("model.layers.1.self_attn.q_proj.weight", true, [qHeads * headDim, h]),
            ("model.layers.1.self_attn.k_proj.weight", true, [kvHeads * headDim, h]),
            ("model.layers.1.self_attn.v_proj.weight", true, [kvHeads * headDim, h]),
            ("model.layers.1.self_attn.o_proj.weight", true, [h, qHeads * headDim]),
        ]
        for l in 0..<2 {
            let p = "model.layers.\(l)."
            planes += [
                (p + "feed_forward.w1.weight", true, [inter, h]),
                (p + "feed_forward.w3.weight", true, [inter, h]),
                (p + "feed_forward.w2.weight", true, [h, inter]),
            ]
        }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qwg-lfm2-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try Self.writeSyntheticPack(at: dir, modelId: "lfm2", configJSON: cfg, planes: planes, seedBase: 37)

        let driver = try QWEngineDriver(packPath: dir.path, maxTokens: 256, ropeRows: 256, kvMode: .f16, mtpDrafts: 0)
        let prompt = [1, 5, 19, 42, 77, 88]
        let expected = try Self.runGreedyTokens(driver: driver, prompt: prompt, decodeSteps: 4)

        let sess = try driver.makeSession(promptTokens: prompt.count)
        defer { driver.finishSession(sess) }
        let tok0 = try driver.prefill(sess, tokens: prompt)
        let snap = try driver.snapshotSession(sess)
        _ = try driver.decodeStep(sess, token: tok0)
        _ = try driver.decodeStep(sess, token: 9)
        try driver.rollbackSession(sess, to: snap)
        var restored = [tok0]
        var cur = tok0
        for _ in 0..<4 {
            cur = try driver.decodeStep(sess, token: cur)
            restored.append(cur)
        }
        XCTAssertEqual(restored, expected, "ShortConv snapshot/rollback must be bit-exact")
    }

    func testLFM3HybridSandwichPerKindRoPEHeadwiseGateAndBatchParity() throws {
        guard MTLCreateSystemDefaultDevice() != nil,
              ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true" else {
            throw XCTSkip("Requires bare-metal Apple Silicon GPU")
        }
        let h = 256, v = 256, inter = 256, qHeads = 4, kvHeads = 2, headDim = 64, kSize = 3
        let cfg = """
        {"architectures":["Lfm3ForCausalLM"],"model_type":"lfm3","vocab_size":\(v),"hidden_size":\(h),
         "intermediate_size":\(inter),"num_hidden_layers":3,"num_attention_heads":\(qHeads),
         "num_key_value_heads":\(kvHeads),"head_dim":\(headDim),"conv_L_cache":\(kSize),"conv_bias":false,
         "use_sandwich_norm":true,"attn_output_gate":true,"attn_gate_granularity":"head_wise",
         "layer_types":["conv","full_attention","sliding_attention"],"sliding_window":6,
         "block_auto_adjust_ff_dim":false,"max_position_embeddings":512,"rms_norm_eps":1e-5,
         "rope_parameters":{
           "full_attention":{"rope_theta":1000000.0,"partial_rotary_factor":0.5,"rope_type":"default"},
           "sliding_attention":{"rope_theta":10000.0,"partial_rotary_factor":0.5,"rope_type":"default"}
         },
         "tie_word_embeddings":false,"bos_token_id":1,"eos_token_id":2}
        """
        var planes: [(String, Bool, [Int])] = [
            ("model.embed_tokens.weight", false, [v, h]),
            ("model.embedding_norm.weight", false, [h]),
            ("lm_head.weight", true, [v, h]),
        ]
        for l in 0..<3 {
            let p = "model.layers.\(l)."
            planes += [
                (p + "operator_norm.weight", false, [h]),
                (p + "ffn_norm.weight", false, [h]),
                (p + "post_operator_norm.weight", false, [h]),
                (p + "post_ffn_norm.weight", false, [h]),
            ]
            if l == 0 {
                planes += [
                    (p + "conv.in_proj.weight", true, [3 * h, h]),
                    (p + "conv.conv.weight", false, [h, kSize]),
                    (p + "conv.out_proj.weight", true, [h, h]),
                ]
            } else {
                planes += [
                    (p + "self_attn.q_proj.weight", true, [qHeads * headDim, h]),
                    (p + "self_attn.k_proj.weight", true, [kvHeads * headDim, h]),
                    (p + "self_attn.v_proj.weight", true, [kvHeads * headDim, h]),
                    (p + "self_attn.o_proj.weight", true, [h, qHeads * headDim]),
                    (p + "self_attn.q_layernorm.weight", false, [headDim]),
                    (p + "self_attn.k_layernorm.weight", false, [headDim]),
                    (p + "self_attn.gate_proj.weight", true, [qHeads, h]),
                ]
            }
            planes += [
                (p + "feed_forward.w1.weight", true, [inter, h]),
                (p + "feed_forward.w3.weight", true, [inter, h]),
                (p + "feed_forward.w2.weight", true, [h, inter]),
            ]
        }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qwg-lfm3-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try Self.writeSyntheticPack(at: dir, modelId: "lfm3", configJSON: cfg, planes: planes, seedBase: 71)

        let driver = try QWEngineDriver(packPath: dir.path, maxTokens: 256, ropeRows: 256, kvMode: .f16, mtpDrafts: 0)
        XCTAssertTrue(driver.canRunBatchedDecode)
        let promptA = [1, 4, 15, 23, 42]
        let promptB = [1, 9, 27, 51, 63, 75]
        let seqA = try Self.runGreedyTokens(driver: driver, prompt: promptA, decodeSteps: 3)
        let seqB = try Self.runGreedyTokens(driver: driver, prompt: promptB, decodeSteps: 3)

        let sA = try driver.makeSession(promptTokens: promptA.count)
        let sB = try driver.makeSession(promptTokens: promptB.count)
        defer { driver.finishSession(sA); driver.finishSession(sB) }
        var tA = try driver.prefill(sA, tokens: promptA)
        var tB = try driver.prefill(sB, tokens: promptB)
        var batA = [tA], batB = [tB]
        for _ in 0..<3 {
            let res = try driver.forwardBatchStep([sA, sB], tokens: [tA, tB], greedyOnly: true)
            tA = res.rawIds[0]
            tB = res.rawIds[1]
            batA.append(tA)
            batB.append(tB)
        }
        XCTAssertEqual(batA, seqA, "LFM3 B=2 batch decode must match sequential decode for stream A")
        XCTAssertEqual(batB, seqB, "LFM3 B=2 batch decode must match sequential decode for stream B")
    }
}
