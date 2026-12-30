// QWRank1EngineE2ETests.swift — Synthetic 2-layer Muse-Glimmer E2E rank-1 parity tests.
import XCTest
@testable import QWEngine
import QWCore
import QWHead
import QWKV
import QWQuant

final class QWRank1EngineE2ETests: XCTestCase {
    private static func buildPack(at rootDir: URL, withAdapter: Bool) throws {
        let h = 256, v = 256, inter = 256, qHeads = 4, kvHeads = 2, headDim = 64
        let qC = qHeads * headDim
        let cfgJSON = """
        {
          "architectures": ["MuseGlimmerForCausalLM"],
          "model_type": "muse_glimmer",
          "vocab_size": \(v),
          "hidden_size": \(h),
          "intermediate_size": \(inter),
          "num_hidden_layers": 2,
          "num_attention_heads": \(qHeads),
          "num_key_value_heads": \(kvHeads),
          "head_dim": \(headDim),
          "sliding_window": 128,
          "layer_types": ["sliding_attention", "full_attention"],
          "layer_rope_theta": [10000.0, 0.0],
          "max_position_embeddings": 1024,
          "rms_norm_eps": 1e-6,
          "rope_theta": 10000.0,
          "final_logit_softcapping": 20.0,
          "output_multiplier": 0.25,
          "tie_word_embeddings": false,
          "bos_token_id": 1,
          "eos_token_id": 2
        }
        """.data(using: .utf8)!
        let desc = try QWModelDescriptor.decode(configJSON: cfgJSON)
        let g = QWModelGeometry(descriptor: desc)
        let mf = try SyntheticPackFixtures.writeAssets(at: rootDir, configJSON: cfgJSON)
        var planes: [(String, SyntheticPackFixtures.PlaneSpec)] = [
            ("model.embed_tokens.weight", .bf16(shape: [v, h], values: SyntheticPackFixtures.detVec(v * h, seedInit: 11, amp: 0.25))),
            ("model.norm.weight", .bf16(shape: [h], values: SyntheticPackFixtures.detVec(h, seedInit: 12, amp: 0.05, offset: 1.0))),
            ("lm_head.weight", .hq4(n: v, k: h, seed: 13, scale: 0.02)),
        ]
        for l in 0..<2 {
            let b = "model.layers.\(l)."
            let s = UInt32(100 + l * 40)
            planes.append((b + "input_layernorm.weight", .bf16(shape: [h], values: SyntheticPackFixtures.detVec(h, seedInit: s + 1, amp: 0.05, offset: 1.0))))
            planes.append((b + "post_attention_layernorm.weight", .bf16(shape: [h], values: SyntheticPackFixtures.detVec(h, seedInit: s + 2, amp: 0.05, offset: 1.0))))
            planes.append((b + "pre_feedforward_layernorm.weight", .bf16(shape: [h], values: SyntheticPackFixtures.detVec(h, seedInit: s + 3, amp: 0.05, offset: 1.0))))
            planes.append((b + "post_feedforward_layernorm.weight", .bf16(shape: [h], values: SyntheticPackFixtures.detVec(h, seedInit: s + 4, amp: 0.05, offset: 1.0))))
            planes.append((b + "self_attn.q_proj.weight", .hq4(n: g.qProjOut, k: h, seed: s + 5, scale: 0.01)))
            planes.append((b + "self_attn.k_proj.weight", .hq4(n: g.kvChannels, k: h, seed: s + 6, scale: 0.01)))
            planes.append((b + "self_attn.v_proj.weight", .hq4(n: g.kvChannels, k: h, seed: s + 7, scale: 0.01)))
            planes.append((b + "self_attn.o_proj.weight", .hq4(n: h, k: qC, seed: s + 8, scale: 0.01)))
            planes.append((b + "self_attn.q_norm.weight", .bf16(shape: [headDim], values: [Float](repeating: 1.0, count: headDim))))
            planes.append((b + "self_attn.k_norm.weight", .bf16(shape: [headDim], values: [Float](repeating: 1.0, count: headDim))))
            planes.append((b + "mlp.gate_proj.weight", .hq4(n: inter, k: h, seed: s + 9, scale: 0.01)))
            planes.append((b + "mlp.up_proj.weight", .hq4(n: inter, k: h, seed: s + 10, scale: 0.01)))
            planes.append((b + "mlp.down_proj.weight", .hq4(n: h, k: inter, seed: s + 11, scale: 0.01)))
        }
        var prov: [String: Any] = [
            "model_id": "muse_glimmer", "geometry_digest": desc.geometryDigestV2Hex,
            "source": "synthetic-rank1", "sha256_source": "synthetic",
            "quant_recorded": "q4g", "assets_dir": "assets",
            "assets_manifest_sha256": SyntheticPackFixtures.sha256Hex(mf),
        ]
        if withAdapter {
            let b1 = "model.layers.1.self_attn."
            planes.append((b1 + "o_proj.lora_A.weight", .bf16(shape: [1, qC], values: SyntheticPackFixtures.detVec(qC, seedInit: 501, amp: 1.5))))
            planes.append((b1 + "o_proj.lora_B.weight", .bf16(shape: [h, 1], values: SyntheticPackFixtures.detVec(h, seedInit: 502, amp: 1.5))))
            planes.append((b1 + "gate_proj.lora_A.weight", .bf16(shape: [1, h], values: SyntheticPackFixtures.detVec(h, seedInit: 503, amp: 1.5))))
            planes.append((b1 + "gate_proj.lora_B.weight", .bf16(shape: [qC, 1], values: SyntheticPackFixtures.detVec(qC, seedInit: 504, amp: 1.5))))
            prov["rank1_adapter"] = [
                "name": "thinkingless",
                "alpha": 1.0,
                "rank": 1,
                "default_efforts": ["high", "xhigh"],
            ]
        }
        try SyntheticPackFixtures.writeQWP1(at: rootDir, provenance: prov, planes: planes)
    }

    func testZeroScaleBitExactAndActiveScaleMatchesSerialAndBatch() throws {
        let baseDir = FileManager.default.temporaryDirectory.appendingPathComponent("qwg_r1_base_\(UUID().uuidString)")
        let adpDir = FileManager.default.temporaryDirectory.appendingPathComponent("qwg_r1_adp_\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: baseDir)
            try? FileManager.default.removeItem(at: adpDir)
        }
        try Self.buildPack(at: baseDir, withAdapter: false)
        try Self.buildPack(at: adpDir, withAdapter: true)

        let baseDriver = try QWEngineDriver(
            packPath: baseDir.path, maxTokens: 128, ropeRows: 128, kvMode: .f16,
            mtpDrafts: 0, prewarmDoors: []
        )
        let adpDriver = try QWEngineDriver(
            packPath: adpDir.path, maxTokens: 128, ropeRows: 128, kvMode: .f16,
            mtpDrafts: 0, prewarmDoors: [],
            maxConcurrentSessions: 2
        )
        try adpDriver.configurePrefixCache(
            config: QWCacheConfig(warmByteLimit: 16 << 20, ssdByteLimit: 0, entryLimit: 8)
        )
        XCTAssertTrue(adpDriver.hasRank1Adapters)
        XCTAssertFalse(baseDriver.hasRank1Adapters)
        XCTAssertEqual(adpDriver.rank1AdapterProvenance?.name, "thinkingless")

        let prompt = [5, 12, 23, 44, 7]
        let greedy = QWSamplerConfig(temperature: 0, topK: 1, topP: 1, repetitionPenalty: 1.0)
        let baseRes = try baseDriver.generate(
            request: QWGenerationRequest(prompt: prompt, maxNew: 6, sampling: greedy),
            onToken: nil
        )
        let zeroRes = try adpDriver.generate(
            request: QWGenerationRequest(prompt: prompt, maxNew: 6, sampling: greedy, usePrefixCache: true, rank1AdapterScale: 0.0),
            onToken: nil
        )
        XCTAssertEqual(zeroRes.tokens, baseRes.tokens, "scale=0 must match unpatched base token-for-token")

        let activeRes = try adpDriver.generate(
            request: QWGenerationRequest(prompt: prompt, maxNew: 6, sampling: greedy, usePrefixCache: true, rank1AdapterScale: 1.0),
            onToken: nil
        )
        XCTAssertNotEqual(activeRes.tokens, baseRes.tokens, "active rank-1 adapter should alter greedy outputs")
        XCTAssertNotEqual(adpDriver.effectiveCacheSalt(base: nil, rank1Scale: 0.0),
                          adpDriver.effectiveCacheSalt(base: nil, rank1Scale: 1.0))

        // Verify mixed-scale cache entries remain isolated on identical prompt tokens.
        let zeroAgain = try adpDriver.generate(
            request: QWGenerationRequest(prompt: prompt, maxNew: 6, sampling: greedy, usePrefixCache: true, rank1AdapterScale: 0.0),
            onToken: nil
        )
        XCTAssertEqual(zeroAgain.tokens, baseRes.tokens)
        XCTAssertEqual(
            try adpDriver.generate(
                request: QWGenerationRequest(prompt: prompt, maxNew: 6, sampling: greedy, usePrefixCache: true, rank1AdapterScale: 1.0),
                onToken: nil
            ).tokens,
            activeRes.tokens
        )

        // Verify concurrent mixed-scale batch execution through QWEngine (slot 0 = 0.0, slot 1 = 1.0).
        final class Box: @unchecked Sendable {
            let lock = NSLock()
            var slot0: [Int] = []
            var slot1: [Int] = []
            var error: (any Error)?
        }
        let unified = try QWEngine(engine: DenseModule(engine: adpDriver), descriptor: adpDriver.geometry.descriptor)
        let box = Box()
        let group = DispatchGroup()
        group.enter()
        DispatchQueue.global().async {
            defer { group.leave() }
            do {
                let res = try unified.generate(
                    request: QWGenerationRequest(prompt: prompt, maxNew: 6, sampling: greedy, usePrefixCache: true, rank1AdapterScale: 0.0),
                    onToken: nil
                )
                box.lock.withLock { box.slot0 = res.tokens }
            } catch {
                box.lock.withLock { box.error = error }
            }
        }
        group.enter()
        DispatchQueue.global().async {
            defer { group.leave() }
            do {
                let res = try unified.generate(
                    request: QWGenerationRequest(prompt: prompt, maxNew: 6, sampling: greedy, usePrefixCache: true, rank1AdapterScale: 1.0),
                    onToken: nil
                )
                box.lock.withLock { box.slot1 = res.tokens }
            } catch {
                box.lock.withLock { box.error = error }
            }
        }
        group.wait()
        if let err = box.error { throw err }
        XCTAssertEqual(box.slot0, baseRes.tokens)
        XCTAssertEqual(box.slot1, activeRes.tokens)
    }
}
