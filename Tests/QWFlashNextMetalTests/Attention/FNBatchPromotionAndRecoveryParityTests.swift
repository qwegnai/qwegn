// FNBatchPromotionAndRecoveryParityTests.swift — Synthetic GPU parity tests for Polar Slot-0 promotion,
// interleaved prefill/decode, Slot 0/1 single-survivor recovery, and idle Warm-to-Cold spillover.

import Foundation
import Metal
import XCTest
import QWCore
import QWHAL
import QWHead
import QWQuant
@testable import QWEngine

final class FNBatchPromotionAndRecoveryParityTests: XCTestCase {
    private static func randF32(_ n: Int, seed: UInt64, scale: Float = 0.08) -> [Float] {
        var s = seed
        return (0..<n).map { _ in
            s = s &* 6364136223846793005 &+ 1442695040888963407
            return Float(Int64(bitPattern: s >> 33) % 2001 - 1000) / 1000.0 * scale
        }
    }

    private static func syntheticTensorSpecs() -> [(String, [Int])] {
        let H = 64, V = 256, C = 2, W = C * H, R = 32, I = 128
        let NH = 16, NKV = 2, D = 256, KH = 2, VH = 4, GD = 128
        let convDim = 2 * KH * GD + VH * GD, valDim = VH * GD
        var specs: [(String, [Int])] = [
            ("model.embed_tokens.weight", [V, H]), ("lm_head.weight", [V, H]),
            ("model.hyper_connection_mixer.hc_norm.weight", [W]),
            ("model.hyper_connection_mixer.input_mix_weight_down.weight", [R, W]),
            ("model.hyper_connection_mixer.input_mix_weight_up.weight", [W, R]),
        ]
        func addHC(_ p: String) {
            specs.append(contentsOf: [
                (p + "hc_norm.weight", [W]), (p + "block_inject_weight.weight", [C]),
                (p + "input_mix_weight_down.weight", [R, W]), (p + "input_mix_weight_up.weight", [W, R]),
            ])
        }
        func addMLP(_ p: String) {
            specs.append(contentsOf: [
                (p + "mlp.gate_proj.weight", [I, H]),
                (p + "mlp.up_proj.weight", [I, H]),
                (p + "mlp.down_proj.weight", [H, I]),
            ])
        }
        addHC("model.layers.0.attn_hyper_connection.")
        addHC("model.layers.0.mlp_hyper_connection.")
        addMLP("model.layers.0.")
        specs.append(contentsOf: [
            ("model.layers.0.linear_attn.in_proj_qkv.weight", [convDim, H]),
            ("model.layers.0.linear_attn.in_proj_z.weight", [valDim, H]),
            ("model.layers.0.linear_attn.out_proj.weight", [H, valDim]),
            ("model.layers.0.linear_attn.in_proj_b.weight", [VH, H]),
            ("model.layers.0.linear_attn.in_proj_a.weight", [VH, H]),
            ("model.layers.0.linear_attn.conv1d.weight", [convDim, 1, 4]),
            ("model.layers.0.linear_attn.norm.weight", [GD]),
            ("model.layers.0.linear_attn.A_log", [VH]),
            ("model.layers.0.linear_attn.dt_bias", [VH]),
        ])
        addHC("model.layers.1.attn_hyper_connection.")
        addHC("model.layers.1.mlp_hyper_connection.")
        specs.append(contentsOf: [
            ("model.layers.1.self_attn.q_proj.weight", [NH * 2 * D, H]),
            ("model.layers.1.self_attn.k_proj.weight", [NKV * D, H]),
            ("model.layers.1.self_attn.v_proj.weight", [NKV * D, H]),
            ("model.layers.1.self_attn.o_proj.weight", [H, NH * D]),
            ("model.layers.1.self_attn.q_norm.weight", [D]),
            ("model.layers.1.self_attn.k_norm.weight", [D]),
            ("model.layers.1.self_attn.indexer.index_qk_proj.weight", [5 * 128, H]),
            ("model.layers.1.self_attn.indexer.q_layernorm.weight", [128]),
            ("model.layers.1.self_attn.indexer.k_layernorm.weight", [128]),
        ])
        addMLP("model.layers.1.")
        return specs
    }

    private static func writeSyntheticCheckpoint(at dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let cfg: [String: Any] = [
            "model_type": "qwen4", "hidden_size": 64, "vocab_size": 256, "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256, "rms_norm_eps": 1e-6,
            "max_position_embeddings": 8192, "eos_token_id": 255, "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_value_head_dim": 128, "output_gate_type": "sigmoid",
            "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "indexer_compress_ratio": 4, "indexer_budget": 2048,
            "enable_qwen4_ple": false, "ple_layer_ids": [Int](), "intermediate_size": 128,
            "hc_count": 2, "hc_lowrank": 32, "num_nextn_predict_layers": 0,
            "rope_parameters": ["rope_theta": 1_000_000.0, "partial_rotary_factor": 0.25],
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appendingPathComponent("config.json"))
        var hdr: [String: Any] = [:], body = Data()
        for (idx, (name, shape)) in syntheticTensorSpecs().enumerated() {
            let count = shape.reduce(1, *), start = body.count
            let isNorm = name.contains("norm") || name.hasSuffix("dt_bias")
            let vals = randF32(count, seed: UInt64(0x2100 + idx))
            let bf16 = vals.map { QWBF16.fromFloatRNE(isNorm ? (1.0 + 0.05 * $0) : $0) }
            bf16.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in body.append(contentsOf: raw) }
            hdr[name] = ["dtype": "BF16", "shape": shape, "data_offsets": [start, body.count]]
        }
        let hdrData = try JSONSerialization.data(withJSONObject: hdr, options: [.sortedKeys])
        var file = Data(), len = UInt64(hdrData.count).littleEndian
        withUnsafeBytes(of: &len) { (raw: UnsafeRawBufferPointer) in file.append(contentsOf: raw) }
        file.append(hdrData); file.append(body)
        try file.write(to: dir.appendingPathComponent("model.safetensors"))

        var ng = [UInt8](repeating: 0, count: QWNgramFormat.headerBytes + 64)
        func put16(_ o: Int, _ v: UInt16) { ng[o] = UInt8(v & 0xFF); ng[o + 1] = UInt8(v >> 8) }
        func put32(_ o: Int, _ v: UInt32) { for b in 0..<4 { ng[o + b] = UInt8((v >> (8 * UInt32(b))) & 0xFF) } }
        func put64(_ o: Int, _ v: UInt64) { for b in 0..<8 { ng[o + b] = UInt8((v >> (8 * UInt64(b))) & 0xFF) } }
        put64(0, QWNgramFormat.magic); put16(8, 1); put32(12, QWNgramDType.bf16.rawValue)
        put64(16, 1); put16(24, 32); put16(26, 64); put32(28, 0); put64(32, UInt64(QWNgramFormat.headerBytes))
        ng[44] = UInt8(QWNgramFormat.noteBytes)
        try Data(ng).write(to: dir.appendingPathComponent("ngram.bin"))
    }

    private func runSerialGreedy(runtime: QWHyperStreamRuntime, prompt: [Int], maxNew: Int) throws -> [Int] {
        var session = FNGPUSessionData(
            history: prompt.map(Int64.init), sampler: QWSampler(config: .greedy),
            useSpec: false, usePrefixCache: false
        )
        runtime.beginSession(&session, maxNew: maxNew)
        var tok = try runtime.encodePrefillChunk(&session, chunk: 0..<prompt.count, runsHead: true)
        runtime.evictPrefillScratchIfNeeded()
        var out = [tok]
        while out.count < maxNew {
            tok = try runtime.encodeDecodeToken(
                &session, token: tok, position: session.history.count, remainingMaxNew: maxNew - out.count
            )
            out.append(tok)
        }
        return out
    }

    func testPolarSlot0PromotionInterleavedPrefillRecoveryAndIdleWarmSpillParity() throws {
        let probeHal = try QWHal(geometry: .qwen38_27b)
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["GITHUB_ACTIONS"] != "true"
                && probeHal.caps.isMetal4TensorCapable,
            "Polar-NAX batch promotion & recovery test requires Metal 4 Apple Silicon GPU"
        )
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("fn-polar-promo-\(UUID().uuidString)")
        let packDir = root.appendingPathComponent("synth")
        let cacheDir = root.appendingPathComponent("cache")
        defer {
            unsetenv("QW_MZF_MODE")
            unsetenv("QW_INTERLEAVED_PREFILL_SLICE")
            try? FileManager.default.removeItem(at: root)
        }
        try Self.writeSyntheticCheckpoint(at: packDir)

        setenv("QW_MZF_MODE", "polar_nax", 1)
        setenv("QW_INTERLEAVED_PREFILL_SLICE", "64", 1)
        let rt = try QWHyperStreamRuntime(
            packPath: packDir.path, maxTokens: 2048, kvMode: "q4",
            prefixCacheDirectory: cacheDir,
            prefixCacheWarmByteLimit: 64 << 20,
            prefixCacheSSDByteLimit: 64 << 20,
            maxConcurrentSessions: 4,
            mtpDrafts: 0
        )
        XCTAssertEqual(rt.mzfMode, .polarNAX)
        XCTAssertTrue(rt.supportsInterleavedSolo)

        try verifySlot0PromotionInterleavedPrefillAndRecovery(runtime: rt)
        try verifyExtraSlot1MigrationToFullSlot0(runtime: rt)
        try verifyIdleWarmSpillAndColdSSDRestore(runtime: rt)
    }

    private func verifySlot0PromotionInterleavedPrefillAndRecovery(runtime rt: QWHyperStreamRuntime) throws {
        let promptA = (0..<42).map { ($0 * 7 + 5) % 240 + 1 }
        let promptB = (0..<196).map { ($0 * 13 + 11) % 240 + 1 }
        let expectedA = try runSerialGreedy(runtime: rt, prompt: promptA, maxNew: 20)
        let expectedB = try runSerialGreedy(runtime: rt, prompt: promptB, maxNew: 8)
        rt.wipeSessionState()

        let startedA = DispatchSemaphore(value: 0)
        let outA = LockedValue<[Int]>([])
        let outB = LockedValue<[Int]>([])
        let errBox = LockedValue<(any Error)?>(nil)
        let grp = DispatchGroup()

        grp.enter()
        DispatchQueue.global().async {
            defer { grp.leave() }
            var emitted = 0
            let jobA = FNBatchJob(
                prompt: promptA, maxNew: 20, stopIDs: [], sampling: .greedy,
                useSpec: false, draftMode: .hybrid,
                onToken: { _ in
                    emitted += 1
                    if emitted == 2 { startedA.signal() }
                    // lint:allow-sleep(synthetic token pacing in test stub)
                    usleep(1200)
                    return true
                },
                onStopToken: nil, usePrefixCache: false
            )
            do { outA.set(try rt.batchScheduler.submit(jobA).tokens) } catch { errBox.set(error) }
        }
        _ = startedA.wait(timeout: .now() + 5.0)
        grp.enter()
        DispatchQueue.global().async {
            defer { grp.leave() }
            let jobB = FNBatchJob(
                prompt: promptB, maxNew: 8, stopIDs: [], sampling: .greedy,
                useSpec: false, draftMode: .hybrid, onToken: nil, onStopToken: nil, usePrefixCache: false
            )
            do { outB.set(try rt.batchScheduler.submit(jobB).tokens) } catch { errBox.set(error) }
        }
        grp.wait()
        if let err = errBox.get() { throw err }
        XCTAssertEqual(outA.get(), expectedA, "Promoted + recovered Slot-0 stream A diverged from serial")
        XCTAssertEqual(outB.get(), expectedB, "Interleaved prefill stream B diverged from serial")
    }

    private func verifyExtraSlot1MigrationToFullSlot0(runtime rt: QWHyperStreamRuntime) throws {
        let promptShort = (0..<42).map { ($0 * 7 + 5) % 240 + 1 }
        let promptC = (0..<68).map { ($0 * 17 + 3) % 240 + 1 }
        let expectedC = try runSerialGreedy(runtime: rt, prompt: promptC, maxNew: 28)
        rt.wipeSessionState()

        let startedShort = DispatchSemaphore(value: 0)
        let sawMultiSlot = LockedValue<Bool>(false)
        let sawRecoveredSingleSlot = LockedValue<Bool>(false)
        let errBox = LockedValue<(any Error)?>(nil)
        let outC = LockedValue<[Int]>([])
        let grp = DispatchGroup()

        grp.enter()
        DispatchQueue.global().async {
            defer { grp.leave() }
            var c = 0
            let short0 = FNBatchJob(
                prompt: promptShort, maxNew: 4, stopIDs: [], sampling: .greedy,
                useSpec: false, draftMode: .hybrid,
                onToken: { _ in
                    c += 1
                    if c == 1 { startedShort.signal() }
                    // lint:allow-sleep(synthetic token pacing in test stub)
                    usleep(1800)
                    return true
                },
                onStopToken: nil, usePrefixCache: false
            )
            _ = try? rt.batchScheduler.submit(short0)
        }
        _ = startedShort.wait(timeout: .now() + 5.0)
        grp.enter()
        DispatchQueue.global().async {
            defer { grp.leave() }
            let jobC = FNBatchJob(
                prompt: promptC, maxNew: 28, stopIDs: [], sampling: .greedy,
                useSpec: false, draftMode: .hybrid,
                onToken: { _ in
                    if rt.currentPartitionTotalSlots > 1 { sawMultiSlot.set(true) }
                    if sawMultiSlot.get() && rt.currentPartitionTotalSlots == 1 {
                        sawRecoveredSingleSlot.set(true)
                    }
                    return true
                },
                onStopToken: nil, usePrefixCache: false
            )
            do { outC.set(try rt.batchScheduler.submit(jobC).tokens) } catch { errBox.set(error) }
        }
        grp.wait()
        if let err = errBox.get() { throw err }
        XCTAssertTrue(sawMultiSlot.get(), "jobC must enter 4-slot batch partition on Slot 1")
        XCTAssertTrue(sawRecoveredSingleSlot.get(), "jobC must migrate from Slot 1 to single-stream Slot 0 once Slot 0 drains")
        XCTAssertEqual(outC.get(), expectedC, "Migrated Slot 1 -> Slot 0 stream C diverged from serial")
    }

    private func verifyIdleWarmSpillAndColdSSDRestore(runtime rt: QWHyperStreamRuntime) throws {
        let cachedBase = (0..<128).map { ($0 * 9 + 7) % 240 + 1 }
        let cachedCont = cachedBase + (0..<16).map { ($0 * 5 + 13) % 240 + 1 }
        let expectedCont = try runSerialGreedy(runtime: rt, prompt: cachedCont, maxNew: 6)
        rt.wipeSessionState()

        let populateJob = FNBatchJob(
            prompt: cachedBase, maxNew: 2, stopIDs: [], sampling: .greedy,
            useSpec: false, draftMode: .hybrid, onToken: nil, onStopToken: nil, usePrefixCache: true
        )
        _ = try rt.batchScheduler.submit(populateJob)
        XCTAssertGreaterThan(rt.prefixCacheState.warmEntries ?? 0, 0)
        let evicted = rt.evictIdleWarmPrefixes(olderThan: Date().addingTimeInterval(60))
        XCTAssertGreaterThan(evicted, 0)
        XCTAssertEqual(rt.prefixCacheState.warmEntries, 0)
        rt.wipeSessionState()

        let coldHitJob = FNBatchJob(
            prompt: cachedCont, maxNew: 6, stopIDs: [], sampling: .greedy,
            useSpec: false, draftMode: .hybrid, onToken: nil, onStopToken: nil, usePrefixCache: true
        )
        let coldOut = try rt.batchScheduler.submit(coldHitJob)
        XCTAssertTrue(coldOut.prefixCacheHit)
        XCTAssertEqual(coldOut.prefixCacheTier, .coldSSD)
        XCTAssertEqual(coldOut.tokens, expectedCont, "Cold-SSD restore after idle warm spillover diverged")
    }
}

private final class LockedValue<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var value: T
    init(_ value: T) { self.value = value }
    func get() -> T { lock.withLock { value } }
    func set(_ next: T) { lock.withLock { value = next } }
}
