// QWNanbeigeDescriptorTests.swift — Tests config decoding, loop norm boundaries, V2/V3 digests, and defaults for Nanbeige.
import Foundation
import XCTest
@testable import QWCore

final class QWNanbeigeDescriptorTests: XCTestCase {
    private func decodeJSON(_ obj: [String: Any]) throws -> QWModelDescriptor {
        try QWModelDescriptor.decode(configJSON: try JSONSerialization.data(withJSONObject: obj))
    }

    private static func makeConfig(
        numLoops: Int = 2,
        skipLoopFinalNorm: Bool = false,
        loopLossWeights: [Double] = []
    ) -> [String: Any] {
        [
            "architectures": ["NanbeigeForCausalLM"],
            "attention_bias": false,
            "auto_map": [
                "AutoConfig": "configuration_nanbeige.NanbeigeConfig",
                "AutoModel": "modeling_nanbeige.NanbeigeModel",
                "AutoModelForCausalLM": "modeling_nanbeige.NanbeigeForCausalLM",
            ],
            "bos_token_id": 166100,
            "eos_token_id": 166101,
            "head_dim": 128,
            "hidden_act": "silu",
            "hidden_size": 3072,
            "intermediate_size": 10752,
            "loop_loss_weights": loopLossWeights,
            "max_position_embeddings": 524288,
            "model_type": "nanbeige",
            "num_attention_heads": 48,
            "num_hidden_layers": 22,
            "num_key_value_heads": 8,
            "num_loops": numLoops,
            "pad_token_id": 0,
            "rms_norm_eps": 1e-5,
            "rope_theta": 120000000,
            "skip_loop_final_norm": skipLoopFinalNorm,
            "tie_word_embeddings": false,
            "vocab_size": 166144,
        ]
    }

    func testDecodeNanbeige43ConfigAndInterLoopFinalNormBoundaries() throws {
        let d = try decodeJSON(Self.makeConfig())
        XCTAssertEqual(d.family, .nanbeige)
        XCTAssertEqual(d.role, .causalLM)
        XCTAssertEqual(d.hidden, 3072)
        XCTAssertEqual(d.denseIntermediate, 10752)
        XCTAssertEqual(d.numLayers, 22)
        XCTAssertEqual(d.qHeads, 48)
        XCTAssertEqual(d.kvHeads, 8)
        XCTAssertEqual(d.headDim, 128)
        XCTAssertEqual(d.qProjOut, 6144)
        XCTAssertEqual(d.vocab, 166144)
        XCTAssertEqual(d.maxPositionEmbeddings, 524288)
        XCTAssertEqual(d.ropeTheta, 120_000_000)
        XCTAssertEqual(d.rmsEps, 1e-5, accuracy: 1e-9)
        XCTAssertFalse(d.usesPlusOneRMSNorm)
        XCTAssertFalse(d.hasQKNorm)
        XCTAssertFalse(d.attnOutputGate)
        XCTAssertFalse(d.tieWordEmbeddings)
        XCTAssertEqual(d.executionPlan, Array(0..<22) + Array(0..<22))
        XCTAssertEqual(d.executionPlan.count, 44)

        let loop = try XCTUnwrap(d.loopSettings)
        XCTAssertEqual(loop.start, 0)
        XCTAssertEqual(loop.end, 22)
        XCTAssertEqual(loop.evalCount, 2)
        XCTAssertTrue(loop.applyFinalNormBetweenLoops)
        for v in 0..<44 {
            XCTAssertEqual(loop.isInterLoopFinalNormBoundary(afterVirtualLayer: v), v == 21, "virtual layer \(v)")
        }

        let spec = try XCTUnwrap(QWModelFamilyRegistry.shared.spec(forModelType: "nanbeige"))
        let defaults = QWSpeculativeParameters.topPerformanceDefaults(for: d)
        XCTAssertTrue(defaults.enabled)
        XCTAssertEqual(defaults.mtpDraftStrategy, "ngram")
        XCTAssertEqual(defaults.mtpDrafts, 5)
        XCTAssertEqual(defaults.mtpRelaxedMargin, 0.0)
        XCTAssertEqual(spec.defaultSpecialTokens?.eosTokenId, 166101)
        XCTAssertEqual(spec.defaultSpecialTokens?.imStartTokenId, 166100)
        XCTAssertEqual(spec.defaultSpecialTokens?.imEndTokenId, 166101)
        XCTAssertEqual(spec.defaultSpecialTokens?.thinkTokenId, 166103)
        XCTAssertEqual(spec.defaultSpecialTokens?.endThinkTokenId, 166104)
    }

    func testSkipLoopFinalNormAndLoopLossWeightsDigestV3Separation() throws {
        let base = try decodeJSON(Self.makeConfig(numLoops: 2, skipLoopFinalNorm: false))
        let skipped = try decodeJSON(Self.makeConfig(numLoops: 2, skipLoopFinalNorm: true))
        XCTAssertEqual(skipped.loopSettings?.applyFinalNormBetweenLoops, false)
        XCTAssertFalse(skipped.loopSettings?.isInterLoopFinalNormBoundary(afterVirtualLayer: 21) ?? true)
        XCTAssertEqual(skipped.geometryDigestV2Hex, base.geometryDigestV2Hex)
        XCTAssertNotEqual(skipped.geometryDigestV3Hex, base.geometryDigestV3Hex)

        let singleLoop = try decodeJSON(Self.makeConfig(numLoops: 1, skipLoopFinalNorm: false))
        XCTAssertNil(singleLoop.loopSettings)
        XCTAssertEqual(singleLoop.executionPlan, Array(0..<22))

        let weighted = try decodeJSON(Self.makeConfig(numLoops: 1, skipLoopFinalNorm: false, loopLossWeights: [0.5, 1.0]))
        let wLoop = try XCTUnwrap(weighted.loopSettings)
        XCTAssertEqual(wLoop.evalCount, 3)
        XCTAssertEqual(weighted.executionPlan.count, 66)
        XCTAssertTrue(wLoop.isInterLoopFinalNormBoundary(afterVirtualLayer: 21))
        XCTAssertTrue(wLoop.isInterLoopFinalNormBoundary(afterVirtualLayer: 43))
        XCTAssertFalse(wLoop.isInterLoopFinalNormBoundary(afterVirtualLayer: 65))
    }

    func testRealNanbeigeSnapshotConfigMatchesDescriptorAndPackIdentityIfPresent() throws {
        let snap = NSHomeDirectory()
            + "/.cache/huggingface/hub/models--Nanbeige--Nanbeige4.3-3B/snapshots/e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de"
        let cfgPath = snap + "/config.json"
        try XCTSkipUnless(FileManager.default.fileExists(atPath: cfgPath), "local Nanbeige4.3-3B config.json absent")

        let data = try Data(contentsOf: URL(fileURLWithPath: cfgPath))
        let d = try QWModelDescriptor.decode(configJSON: data)
        XCTAssertEqual(d.family, .nanbeige)
        XCTAssertEqual(d.executionPlan.count, 44)
        XCTAssertEqual(d.loopSettings?.applyFinalNormBetweenLoops, true)

        let py = ProcessInfo.processInfo.environment["QW_ORACLE_PYTHON"] ?? "/usr/bin/python3"
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let script = repoRoot.appendingPathComponent("Scripts/oracle/emit_pack_identity.py")
        let tmpOut = FileManager.default.temporaryDirectory.appendingPathComponent("nb-id-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: tmpOut) }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: py)
        proc.arguments = [script.path, cfgPath, tmpOut.path]
        try proc.run()
        proc.waitUntilExit()
        XCTAssertEqual(proc.terminationStatus, 0)
        let idObj = try JSONSerialization.jsonObject(with: Data(contentsOf: tmpOut)) as? [String: Any]
        XCTAssertEqual(idObj?["model_id"] as? String, "nanbeige")
        XCTAssertEqual(idObj?["geometry_digest"] as? String, d.geometryDigestV2Hex)
    }
}
