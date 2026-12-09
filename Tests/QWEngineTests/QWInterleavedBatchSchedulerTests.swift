// QWInterleavedBatchSchedulerTests.swift — GPU parity tests for H1.3 B=8 batching, Radix KV, and interleaved prefill.

import CryptoKit
import Darwin
import Foundation
import Metal
import XCTest
import QWCore
import QWHAL
import QWHead
@testable import QWEngine

final class QWInterleavedBatchSchedulerTests: XCTestCase {
    private typealias PlaneSpec = SyntheticPackFixtures.PlaneSpec

    func testEightWayBatchedDecodeRadixSiblingDeduplicationAndInterleavedPrefillParity() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.isMetal4TensorCapable == true,
            "GPU batch scheduler parity tests require bare-metal Apple Silicon GPU"
        )
        let rootDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qw-h13-hybrid-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: rootDir) }
        try Self.buildSyntheticPack(at: rootDir, pureAttention: false)

        let driver = try QWEngineDriver(
            packPath: rootDir.path, maxTokens: 4096, ropeRows: 4096,
            kvMode: .q8, mtpDrafts: 0, prefillChunkSize: 256, maxConcurrentSessions: 8
        )
        try driver.configurePrefixCache(
            config: QWCacheConfig(warmByteLimit: 64 << 20, ssdByteLimit: 0, entryLimit: 32, maxConcurrentSessions: 8)
        )
        XCTAssertEqual(driver.maxBatchSlots, 8)
        XCTAssertTrue(driver.canRunBatchedDecode)

        // 1. Direct B=8 forwardBatchStep 0-ULP parity vs serial decode.
        let eightPrompts: [[Int]] = (0..<8).map { idx in
            (0..<12).map { pos in (1 + idx * 7 + pos * 13) % 250 }
        }
        var serialEight: [[Int]] = []
        for p in eightPrompts {
            let res = try driver.generate(
                request: QWGenerationRequest(prompt: p, maxNew: 5, sampling: .greedy, usePrefixCache: false),
                onToken: nil
            )
            serialEight.append(res.tokens)
        }

        do {
            var sessions: [QWEngineSession] = []
            var pending: [Int] = []
            defer { for s in sessions where !s.sessionFinished { driver.finishSession(s) } }
            for b in 0..<8 {
                let sess = try driver.makeSession(promptTokens: eightPrompts[b].count)
                sessions.append(sess)
                pending.append(try driver.prefill(sess, tokens: eightPrompts[b]))
            }
            var batched = pending.map { [$0] }
            for _ in 1..<5 {
                let (nextIds, _, _) = try driver.forwardBatchStep(sessions, tokens: pending, greedyOnly: true)
                pending = nextIds
                for b in 0..<8 { batched[b].append(nextIds[b]) }
            }
            for b in 0..<8 {
                XCTAssertEqual(batched[b], serialEight[b], "B=8 stream \(b) diverged from serial")
            }
        }

        let module = DenseModule(engine: driver)
        let unified = try QWEngine(engine: module, descriptor: driver.geometry.descriptor, plan: driver.plan)
        let scheduler = unified.batchScheduler

        // 2. 8-sibling subagent shared-prefix wave (512 shared + 32 unique): Radix hit + deduplicated page bytes + 0-ULP parity.
        let shared512 = (0..<512).map { ($0 * 5 + 11) % 240 + 1 }
        let siblingPrompts: [[Int]] = (0..<8).map { sib in
            shared512 + (0..<32).map { t in ((sib * 19 + t * 3) % 240) + 1 }
        }
        var expectedSiblings: [[Int]] = []
        for p in siblingPrompts {
            let uncached = try driver.generate(
                request: QWGenerationRequest(prompt: p, maxNew: 6, sampling: .greedy, usePrefixCache: false),
                onToken: nil
            )
            expectedSiblings.append(uncached.tokens)
        }

        let waveResults = LockedBox<[Int: QWGenerationResult]>([:])
        let waveGroup = DispatchGroup()
        QWBatchAdmissionCounter.beginPreparing()
        for sib in 0..<8 {
            waveGroup.enter()
            DispatchQueue.global().async {
                defer { waveGroup.leave() }
                let req = QWGenerationRequest(
                    prompt: siblingPrompts[sib], maxNew: 6, sampling: .greedy, usePrefixCache: true
                )
                if let res = try? scheduler.generate(request: req) {
                    waveResults.mutate { $0[sib] = res }
                }
            }
        }
        // lint:allow-sleep(synthetic batch-window delay in test stub)
        usleep(3000)
        QWBatchAdmissionCounter.endPreparing()
        waveGroup.wait()

        var hitsAt512 = 0
        for sib in 0..<8 {
            let res = try XCTUnwrap(waveResults.value[sib])
            XCTAssertEqual(res.tokens, expectedSiblings[sib], "Sibling \(sib) Radix cached output diverged")
            if res.cache?.matchedTokens == 512 { hitsAt512 += 1 }
        }
        XCTAssertGreaterThanOrEqual(hitsAt512, 7, "Expected >=7 siblings to hit 512-tok Radix wave node, got \(hitsAt512)")

        // Verify deduplicated physical page accounting: 8 siblings + 1 shared checkpoint must NOT double-charge
        // the 2 shared 256-token KV pages (saving >= 7 * shared512KVBytes compared to per-entry charging).
        let shared512KVBytes = driver.kvCache.sharedPrefixBytes(tokenCount: 512)
        let singleFullKVBytes = driver.kvCache.sharedPrefixBytes(tokenCount: 544)
        let perEntryStateAndLogits = driver.gdnLayers.count * (
            QWSlotGeometry.recElems(geometry: driver.geometry) * 4
                + QWSlotGeometry.ringElems(geometry: driver.geometry) * 2
        ) + driver.sc.logits.bytes
        let undeduplicatedEstimate = (shared512KVBytes + perEntryStateAndLogits)
            + 8 * (singleFullKVBytes + perEntryStateAndLogits)
        XCTAssertLessThanOrEqual(
            driver.prefixCacheChargedBytes,
            undeduplicatedEstimate - 7 * shared512KVBytes + 65_536,
            "Expected >= 7x shared-page deduplication savings, got charged=\(driver.prefixCacheChargedBytes) vs undedup=\(undeduplicatedEstimate)"
        )

        // 3. Concurrent foreground streaming decode + background 768-tok chunked prefill (slice = 64):
        // verify foreground emits tokens DURING background prefill and both streams are 0-ULP bit-exact.
        setenv("QW_INTERLEAVED_PREFILL_SLICE", "64", 1)
        defer { unsetenv("QW_INTERLEAVED_PREFILL_SLICE") }

        let fgPrompt = (0..<40).map { ($0 * 7 + 9) % 240 + 1 }
        let bgPrompt = (0..<768).map { ($0 * 17 + 23) % 240 + 1 }
        let expectedFG = try driver.generate(
            request: QWGenerationRequest(prompt: fgPrompt, maxNew: 16, sampling: .greedy, usePrefixCache: false),
            onToken: nil
        ).tokens
        let expectedBG = try driver.generate(
            request: QWGenerationRequest(prompt: bgPrompt, maxNew: 6, sampling: .greedy, usePrefixCache: false),
            onToken: nil
        ).tokens

        let fgTokenTimes = LockedBox<[Double]>([])
        let bgPrefillSliceTimes = LockedBox<(first: Double, last: Double)>((0, 0))
        let fgOut = LockedBox<[Int]>([])
        let bgOut = LockedBox<[Int]>([])
        let tBase = Date()
        let interleaveGroup = DispatchGroup()

        interleaveGroup.enter()
        DispatchQueue.global().async {
            defer { interleaveGroup.leave() }
            let req = QWGenerationRequest(prompt: fgPrompt, maxNew: 16, sampling: .greedy, usePrefixCache: false)
            if let res = try? scheduler.generate(request: req, onToken: { _ in
                let now = Date().timeIntervalSince(tBase) * 1000.0
                fgTokenTimes.mutate { $0.append(now) }
                // lint:allow-sleep(synthetic token pacing in test stub)
                usleep(1500)
                return true
            }) {
                fgOut.mutate { $0 = res.tokens }
            }
        }
        // lint:allow-sleep(synthetic batch-window delay in test stub)
        usleep(2000)
        interleaveGroup.enter()
        DispatchQueue.global().async {
            defer { interleaveGroup.leave() }
            let req = QWGenerationRequest(
                prompt: bgPrompt, maxNew: 6, sampling: .greedy, usePrefixCache: false,
                onPrefillProgress: { done, total in
                    guard total > 0, done > 0 else { return }
                    let now = Date().timeIntervalSince(tBase) * 1000.0
                    bgPrefillSliceTimes.mutate { cur in
                        let first = cur.first == 0 ? now : cur.first
                        cur = (first, now)
                    }
                }
            )
            if let res = try? scheduler.generate(request: req) {
                bgOut.mutate { $0 = res.tokens }
            }
        }
        interleaveGroup.wait()

        XCTAssertEqual(fgOut.value, expectedFG, "Foreground interleaved decode diverged from serial")
        XCTAssertEqual(bgOut.value, expectedBG, "Background interleaved prefill+decode diverged from serial")
        let bgWindow = bgPrefillSliceTimes.value
        let fgDuringBG = fgTokenTimes.value.filter { $0 >= bgWindow.first && $0 <= bgWindow.last }
        XCTAssertGreaterThan(bgWindow.last, bgWindow.first, "Background prefill should span multiple 64-tok slices")
        XCTAssertFalse(fgDuringBG.isEmpty, "Foreground decode should emit tokens between background prefill slices")
    }

    func testPureAttentionZeroCopyPageSlicingInRadixPrefixCache() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && QWDeviceCaps.current?.isMetal4TensorCapable == true,
            "Requires bare-metal Apple Silicon GPU"
        )
        let rootDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qw-h13-pure-attn-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: rootDir) }
        try Self.buildSyntheticPack(at: rootDir, pureAttention: true)

        let driver = try QWEngineDriver(
            packPath: rootDir.path, maxTokens: 2048, ropeRows: 2048,
            kvMode: .q8, mtpDrafts: 0, prefillChunkSize: 256
        )
        try driver.configurePrefixCache(
            config: QWCacheConfig(warmByteLimit: 32 << 20, ssdByteLimit: 0, entryLimit: 16, maxConcurrentSessions: 8)
        )
        XCTAssertTrue(driver.canSlicePureAttentionPages)

        let shared512 = (0..<512).map { ($0 * 11 + 3) % 240 + 1 }
        let agentA = shared512 + (0..<45).map { ($0 * 3 + 7) % 240 + 1 }
        let agentB = shared512 + (0..<45).map { ($0 * 5 + 19) % 240 + 1 }

        let expectedB = try driver.generate(
            request: QWGenerationRequest(prompt: agentB, maxNew: 6, sampling: .greedy, usePrefixCache: false),
            onToken: nil
        ).tokens

        // Agent A populates a single 557-token entry (no explicit checkpoint at 512).
        _ = try driver.generate(
            request: QWGenerationRequest(prompt: agentA, maxNew: 4, sampling: .greedy, usePrefixCache: true),
            onToken: nil
        )
        // Agent B diverges at token 512, but pure-attention Radix page slicing adopts pages 0..1 (512 tokens)!
        let resB = try driver.generate(
            request: QWGenerationRequest(prompt: agentB, maxNew: 6, sampling: .greedy, usePrefixCache: true),
            onToken: nil
        )
        XCTAssertEqual(resB.cache?.hit, true)
        XCTAssertEqual(resB.cache?.matchedTokens, 512)
        XCTAssertEqual(resB.tokens, expectedB)
    }

    private static func detVec(_ count: Int, seedInit: UInt32, amp: Float, offset: Float = 0) -> [Float] {
        SyntheticPackFixtures.detVec(count, seedInit: seedInit, amp: amp, offset: offset)
    }

    private static func buildSyntheticPack(at rootDir: URL, pureAttention: Bool) throws {
        let h = 256, v = 256, inter = 256, qHeads = 4, kvHeads = 2, headDim = 64
        let gdnKHeads = 2, gdnVHeads = 4, gdnKDim = 128, gdnVDim = 128, convK = 4
        let layerTypes = pureAttention
            ? "[\"full_attention\", \"full_attention\"]"
            : "[\"linear_attention\", \"full_attention\"]"
        let cfgJSON = """
        {
          "architectures": ["Qwen3_5ForCausalLM"],
          "model_type": "qwen3_5",
          "vocab_size": \(v),
          "hidden_size": \(h),
          "intermediate_size": \(inter),
          "num_hidden_layers": 2,
          "num_attention_heads": \(qHeads),
          "num_key_value_heads": \(kvHeads),
          "head_dim": \(headDim),
          "linear_num_key_heads": \(gdnKHeads),
          "linear_num_value_heads": \(gdnVHeads),
          "linear_key_head_dim": \(gdnKDim),
          "linear_value_head_dim": \(gdnVDim),
          "linear_conv_kernel_dim": \(convK),
          "layer_types": \(layerTypes),
          "max_position_embeddings": 4096,
          "rms_norm_eps": 1e-6,
          "rope_theta": 1000000.0,
          "partial_rotary_factor": 1.0,
          "tie_word_embeddings": false,
          "bos_token_id": 1,
          "eos_token_id": 2
        }
        """.data(using: .utf8)!

        let descriptor = try QWModelDescriptor.decode(configJSON: cfgJSON)
        let g = QWModelGeometry(descriptor: descriptor)
        let mfData = try SyntheticPackFixtures.writeAssets(at: rootDir, configJSON: cfgJSON)

        var planes: [(String, PlaneSpec)] = [
            ("model.embed_tokens.weight", .bf16(shape: [v, h], values: detVec(v * h, seedInit: 11, amp: 0.25))),
            ("model.norm.weight", .bf16(shape: [h], values: detVec(h, seedInit: 12, amp: 0.05, offset: 1.0))),
            ("lm_head.weight", .hq4(n: v, k: h, seed: 13, scale: 0.02)),
        ]

        let qRows = g.qProjOut, kvRows = g.kvHeads * g.headDim, oCols = g.qHeads * g.headDim
        func appendFullAttnLayer(_ idx: Int, seedBase: UInt32) {
            let pfx = "model.layers.\(idx)."
            planes.append((pfx + "input_layernorm.weight", .bf16(shape: [h], values: detVec(h, seedInit: seedBase, amp: 0.05, offset: 1.0))))
            planes.append((pfx + "post_attention_layernorm.weight", .bf16(shape: [h], values: detVec(h, seedInit: seedBase + 1, amp: 0.05, offset: 1.0))))
            planes.append((pfx + "self_attn.q_proj.weight", .hq4(n: qRows, k: h, seed: seedBase + 2, scale: 0.008)))
            planes.append((pfx + "self_attn.k_proj.weight", .hq4(n: kvRows, k: h, seed: seedBase + 3, scale: 0.008)))
            planes.append((pfx + "self_attn.v_proj.weight", .hq4(n: kvRows, k: h, seed: seedBase + 4, scale: 0.008)))
            planes.append((pfx + "self_attn.o_proj.weight", .hq4(n: h, k: oCols, seed: seedBase + 5, scale: 0.008)))
            planes.append((pfx + "self_attn.q_norm.weight", .bf16(shape: [headDim], values: [Float](repeating: 1.0, count: headDim))))
            planes.append((pfx + "self_attn.k_norm.weight", .bf16(shape: [headDim], values: [Float](repeating: 1.0, count: headDim))))
            planes.append((pfx + "mlp.gate_proj.weight", .hq4(n: inter, k: h, seed: seedBase + 6, scale: 0.008)))
            planes.append((pfx + "mlp.up_proj.weight", .hq4(n: inter, k: h, seed: seedBase + 7, scale: 0.008)))
            planes.append((pfx + "mlp.down_proj.weight", .hq4(n: h, k: inter, seed: seedBase + 8, scale: 0.008)))
        }

        if pureAttention {
            appendFullAttnLayer(0, seedBase: 100)
        } else {
            let b0 = "model.layers.0."
            planes.append((b0 + "input_layernorm.weight", .bf16(shape: [h], values: detVec(h, seedInit: 100, amp: 0.05, offset: 1.0))))
            planes.append((b0 + "post_attention_layernorm.weight", .bf16(shape: [h], values: detVec(h, seedInit: 101, amp: 0.05, offset: 1.0))))
            planes.append((b0 + "linear_attn.in_proj_qkv.weight", .hq4(n: g.gdnQKVChannels, k: h, seed: 102, scale: 0.008)))
            planes.append((b0 + "linear_attn.in_proj_z.weight", .hq4(n: g.gdnZChannels, k: h, seed: 103, scale: 0.008)))
            planes.append((b0 + "linear_attn.in_proj_a.weight", .hq4(n: g.gdnVHeads, k: h, seed: 104, scale: 0.008)))
            planes.append((b0 + "linear_attn.in_proj_b.weight", .hq4(n: g.gdnVHeads, k: h, seed: 105, scale: 0.008)))
            planes.append((b0 + "linear_attn.conv1d.weight", .bf16(shape: [g.gdnQKVChannels, 1, convK],
                                                                   values: detVec(g.gdnQKVChannels * convK, seedInit: 106, amp: 0.05))))
            planes.append((b0 + "linear_attn.norm.weight", .bf16(shape: [g.gdnHeadDim], values: [Float](repeating: 1.0, count: g.gdnHeadDim))))
            planes.append((b0 + "linear_attn.A_log", .f32(shape: [g.gdnVHeads], values: [Float](repeating: -1.0, count: g.gdnVHeads))))
            planes.append((b0 + "linear_attn.dt_bias", .f32(shape: [g.gdnVHeads], values: [Float](repeating: 0.0, count: g.gdnVHeads))))
            planes.append((b0 + "linear_attn.out_proj.weight", .hq4(n: h, k: g.gdnZChannels, seed: 107, scale: 0.008)))
            planes.append((b0 + "mlp.gate_proj.weight", .hq4(n: inter, k: h, seed: 108, scale: 0.008)))
            planes.append((b0 + "mlp.up_proj.weight", .hq4(n: inter, k: h, seed: 109, scale: 0.008)))
            planes.append((b0 + "mlp.down_proj.weight", .hq4(n: h, k: inter, seed: 110, scale: 0.008)))
        }
        appendFullAttnLayer(1, seedBase: 200)

        let provenance: [String: Any] = [
            "model_id": "qwen3_5",
            "geometry_digest": descriptor.geometryDigestV2Hex,
            "source": "synthetic-h13-parity",
            "sha256_source": "synthetic",
            "quant_recorded": "q4g",
            "assets_dir": "assets",
            "assets_manifest_sha256": SyntheticPackFixtures.sha256Hex(mfData),
        ]
        try SyntheticPackFixtures.writeQWP1(at: rootDir, provenance: provenance, planes: planes)
    }
}

private final class LockedBox<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: T
    init(_ value: T) { self.storage = value }
    var value: T { lock.withLock { storage } }
    func mutate(_ body: (inout T) -> Void) { lock.withLock { body(&storage) } }
}
