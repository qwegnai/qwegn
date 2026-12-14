// QWBeyond1MOracleTests.swift — Fast synthetic >1M KV page-table, YaRN extrapolation,
// and exact-vs-ULSA softmax mass-retention (1 - eps) & KL/JSD oracle tests.
import Foundation
import XCTest
@testable import QWAlloc
@testable import QWAttn
@testable import QWCore
@testable import QWHAL
@testable import QWKV

final class QWBeyond1MOracleTests: XCTestCase {
    private static func makeTinyGeometry() throws -> QWModelGeometry {
        let json = """
        {
          "architectures": ["Qwen2ForCausalLM"],
          "model_type": "qwen2",
          "hidden_size": 256,
          "intermediate_size": 512,
          "num_hidden_layers": 2,
          "num_attention_heads": 4,
          "num_key_value_heads": 2,
          "head_dim": 64,
          "vocab_size": 1024,
          "max_position_embeddings": 262144,
          "rms_norm_eps": 1e-6,
          "rope_theta": 10000000.0,
          "eos_token_id": 2
        }
        """
        let desc = try QWModelDescriptor.decode(configJSON: Data(json.utf8))
        return QWModelGeometry(descriptor: desc)
    }

    func testDynamicPageTableSizingZeroOverheadAt1MAndScalesTo4M() throws {
        XCTAssertEqual(QWKVCache.tableSlotBytes(forMaxTokens: 4_096), 16_384)
        XCTAssertEqual(QWKVCache.tableSlotBytes(forMaxTokens: 1_048_576), 16_384)
        XCTAssertEqual(QWKVCache.tableSlotBytes(forMaxTokens: 2_097_152), 32_768)
        XCTAssertEqual(QWKVCache.tableSlotBytes(forMaxTokens: 4_194_304), 65_536)
        XCTAssertEqual(QWKVCache.tableSlotBytes(forMaxTokens: 16_777_216), 262_144)

        let geo = try Self.makeTinyGeometry()
        let hal = try QWHal(geometry: geo)
        let max4M = 4_194_304
        let slot4M = QWKVCache.tableSlotBytes(forMaxTokens: max4M)
        let pageBytes = QWKVCache.pageBytes(mode: .q4, geometry: geo)
        let pages = (max4M / QWKVCache.pageTokens) + 8
        let kvBytes = slot4M * 2 * 1 * QWKVCache.maxSeqs + pages * 2 * pageBytes
        let arena = try QWArena(hal: hal, weights: 1 << 20, activations: 1 << 20, kv: kvBytes, gdnStates: 4096)
        let cache = try QWKVCache(
            hal: hal, arena: arena, layers: [0], mode: .q4, geometry: geo, maxTokens: max4M
        )
        XCTAssertEqual(cache.tableSlotBytes, 65_536)
        XCTAssertEqual(cache.maxTokensPerSeq, 4_194_304)

        let h = try cache.allocate(promptTokens: 2_097_152)
        XCTAssertEqual(h.tokenCapacity, 2_097_152)
        try cache.grow(h, to: 4_194_304)
        XCTAssertEqual(h.tokenCapacity, 4_194_304)
        XCTAssertThrowsError(try cache.grow(h, to: 4_194_304 + 256))
        cache.finish(h)
    }

    func testBeyond1MYaRNExtrapolationForCapacityPlanAndMLADSA() throws {
        let plan4M = try QWCapacityPlan.plan(
            nativeWindow: 1_048_576,
            requested: 4_194_304,
            perTokenBytes: 4_096,
            fixedBytes: 24 << 30,
            availableBytes: 120 << 30,
            yarnAllowed: true
        )
        XCTAssertTrue(plan4M.fits)
        XCTAssertEqual(plan4M.context, 4_194_304)
        XCTAssertEqual(try XCTUnwrap(plan4M.yarnFactor), 4.0, accuracy: 1e-9)
        XCTAssertGreaterThan(plan4M.maxFittingContext, 16_000_000)

        let yarn1M = QWModelDescriptor.YarnRopeConfig(
            factor: 32.0, originalMaxPositionEmbeddings: 32_768,
            betaFast: 32.0, betaSlow: 1.0, mscale: 1.0, mscaleAllDim: 1.0
        )
        let yarn4M = QWModelDescriptor.YarnRopeConfig(
            factor: 128.0, originalMaxPositionEmbeddings: 32_768,
            betaFast: 32.0, betaSlow: 1.0, mscale: 1.0, mscaleAllDim: 1.0
        )
        let (f1M, amp1M) = QWModelDescriptor.computeRopeInvFreq(rotaryDim: 64, base: 100_000.0, yarn: yarn1M)
        let (f4M, amp4M) = QWModelDescriptor.computeRopeInvFreq(rotaryDim: 64, base: 100_000.0, yarn: yarn4M)
        XCTAssertEqual(f1M.count, 32)
        XCTAssertEqual(f4M.count, 32)
        XCTAssertEqual(amp1M, 1.0, accuracy: 1e-6)
        XCTAssertEqual(amp4M, 1.0, accuracy: 1e-6)
        XCTAssertEqual(f4M[0], f1M[0], accuracy: 1e-7, "High-frequency local band remains unscaled")
        XCTAssertLessThan(f4M[31], f1M[31] * 0.30, "Low-frequency global band compresses by 4x from 1M to 4M")
    }

    func testExactVsULSASoftmaxMassRetentionAndKLDivergenceOracle() throws {
        let n = 4_096
        var logits = [Float](repeating: -2.0, count: n)
        for i in 0..<n {
            logits[i] = -3.0 + 0.4 * sin(Float(i) * 0.17)
        }
        // Plant 4 sharp needle keys dominating exact softmax mass.
        let needles = [17, 1023, 2500, 4095]
        for (idx, pos) in needles.enumerated() {
            logits[pos] = 9.5 - Float(idx) * 0.4
        }

        // Case 1: High-recall sparse mask keeping all needles + recent tail -> 1 - eps >= 0.99.
        var goodMask = [Bool](repeating: false, count: n)
        for pos in needles { goodMask[pos] = true }
        for pos in (n - 128)..<n { goodMask[pos] = true }
        let good = QWLSAExactMassProbe.summarize(logits: logits, selectedMask: goodMask)
        XCTAssertGreaterThan(good.massRetention, 0.99)
        XCTAssertLessThan(good.reverseKL, 0.01)
        XCTAssertLessThan(good.jsd, 0.005)
        XCTAssertTrue(good.top1Hit)
        XCTAssertGreaterThanOrEqual(good.top10Recall, 0.4)

        // Verify numerical parity against naive float64 exact softmax + element-wise JSD.
        let mExact = Double(logits.max() ?? 0)
        let expAll = logits.map { Foundation.exp(Double($0) - mExact) }
        let zExact = expAll.reduce(0.0, +)
        var zSel = 0.0
        for i in 0..<n where goodMask[i] { zSel += expAll[i] }
        let refR = zSel / zExact
        var refJSD = 0.0
        for i in 0..<n {
            let p = expAll[i] / zExact
            let q = goodMask[i] ? (expAll[i] / zSel) : 0.0
            let mid = 0.5 * (p + q)
            if p > 0 { refJSD += 0.5 * p * Foundation.log(p / mid) }
            if q > 0 { refJSD += 0.5 * q * Foundation.log(q / mid) }
        }
        XCTAssertEqual(good.massRetention, refR, accuracy: 1e-10)
        XCTAssertEqual(good.reverseKL, -Foundation.log(refR), accuracy: 1e-10)
        XCTAssertEqual(good.jsd, refJSD, accuracy: 1e-10)

        // Case 2: Sharded parallel online-softmax merge reproduces exact single-pass metrics.
        var s0 = QWLSAExactMassProbe.OnlineHeadAccumulator()
        var s1 = QWLSAExactMassProbe.OnlineHeadAccumulator()
        for i in 0..<(n / 2) { s0.add(score: logits[i], selected: goodMask[i]) }
        for i in (n / 2)..<n { s1.add(score: logits[i], selected: goodMask[i]) }
        s0.merge(s1)
        let merged = s0.finalize()
        XCTAssertEqual(merged.massRetention, good.massRetention, accuracy: 1e-12)
        XCTAssertEqual(merged.jsd, good.jsd, accuracy: 1e-12)
        XCTAssertEqual(merged.top1Hit, good.top1Hit)
        XCTAssertEqual(merged.top10Recall, good.top10Recall, accuracy: 1e-12)

        // Case 3: Deliberate needle miss (selector failure) drops 1 - eps well below 0.95.
        var badMask = goodMask
        badMask[needles[0]] = false
        badMask[needles[1]] = false
        let bad = QWLSAExactMassProbe.summarize(logits: logits, selectedMask: badMask)
        XCTAssertLessThan(bad.massRetention, 0.50)
        XCTAssertGreaterThan(bad.reverseKL, 0.69)
        XCTAssertFalse(bad.top1Hit)

        // Case 4: Sink-Rel sink logit is retained in both exact and sparse denominators.
        let withSink = QWLSAExactMassProbe.summarize(logits: logits, selectedMask: badMask, sinkLogit: 13.0)
        XCTAssertGreaterThan(withSink.massRetention, 0.95)
    }
}
