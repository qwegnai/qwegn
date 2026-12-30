// QWServerDrafterDiscoveryTests.swift — Tests for unified speculative priority ladder,
// engine-load UMA admission step-down, and greedy exactSpeculation policy enforcement.

import Foundation
import QWCore
import QWEngine
import QWKV
import QWServer
import XCTest

final class QWServerDrafterDiscoveryTests: XCTestCase {
    private func makeDescriptor(json: [String: Any]) throws -> QWModelDescriptor {
        var full = json
        if full["rms_norm_eps"] == nil { full["rms_norm_eps"] = 1e-6 }
        if full["rope_theta"] == nil { full["rope_theta"] = 1_000_000.0 }
        if full["eos_token_id"] == nil { full["eos_token_id"] = 0 }
        let data = try JSONSerialization.data(withJSONObject: full)
        return try QWModelDescriptor.decode(configJSON: data)
    }

    func testSpeculationPriorityLadderAcrossBundledDFlashNativeMTPWideResidualAndPLD() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("spec-ladder-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        // 1. Dense model with installed companion DFlash-2 -> dflash2 d=15
        let denseDesc = try makeDescriptor(json: [
            "model_type": "qwen2", "hidden_size": 1024, "intermediate_size": 2048,
            "num_hidden_layers": 16, "num_attention_heads": 8, "num_key_value_heads": 2,
            "vocab_size": 512, "max_position_embeddings": 32768
        ])
        let draftDir = root.appendingPathComponent("Muse-Glimmer-DFlash2-QWP_4", isDirectory: true)
        try fm.createDirectory(at: draftDir, withIntermediateDirectories: true)
        let draftCfg: [String: Any] = [
            "architectures": ["DFlash2DraftModel"], "model_type": "qwen3",
            "hidden_size": 1024, "intermediate_size": 2048, "num_hidden_layers": 4,
            "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 128,
            "vocab_size": 512, "dflash_config": ["block_size": 16, "target_layer_ids": [1, 5, 9, 13]]
        ]
        try JSONSerialization.data(withJSONObject: draftCfg).write(to: draftDir.appendingPathComponent("config.json"))
        let discDrafters = [QWServerSettings.DiscoveredModel(name: "Muse-Glimmer-DFlash2-QWP_4", packPath: draftDir.path)]

        let denseRec = QWServerSettings.resolveRecommendedSpeculation(
            for: denseDesc, packPath: "", drafters: discDrafters, targetModelName: "Muse-Glimmer-QWP_4"
        )
        XCTAssertTrue(denseRec.speculation.enabled)
        XCTAssertEqual(denseRec.speculation.mtpBackend, "dflash2")
        XCTAssertEqual(denseRec.speculation.mtpDrafts, 15)
        XCTAssertEqual(denseRec.dflashPackPath, draftDir.path)

        // 2. Dense model with NO external drafter -> weight-free PLD (.ngram, d=5, standard)
        let densePLD = QWServerSettings.resolveRecommendedSpeculation(
            for: denseDesc, packPath: "", drafters: [], targetModelName: "Dense-30B"
        )
        XCTAssertTrue(densePLD.speculation.enabled)
        XCTAssertEqual(densePLD.speculation.mtpBackend, "standard")
        XCTAssertEqual(densePLD.speculation.mtpDraftStrategy, "ngram")
        XCTAssertEqual(densePLD.speculation.mtpDrafts, 5)
        XCTAssertEqual(densePLD.speculation.mtpRelaxedMargin, 0.0)

        // 3. MoE model with NO external drafter -> weight-free PLD (.ngram, d=3, standard)
        let moeDesc = try makeDescriptor(json: [
            "model_type": "qwen3_moe", "hidden_size": 1024, "intermediate_size": 2048,
            "moe_intermediate_size": 512, "num_experts": 64, "num_experts_per_tok": 2,
            "num_hidden_layers": 16, "num_attention_heads": 8, "num_key_value_heads": 2,
            "vocab_size": 512, "max_position_embeddings": 32768
        ])
        let moePLD = QWServerSettings.resolveRecommendedSpeculation(
            for: moeDesc, packPath: "", drafters: [], targetModelName: "MoE-35B"
        )
        XCTAssertEqual(moePLD.speculation.mtpDraftStrategy, "ngram")
        XCTAssertEqual(moePLD.speculation.mtpDrafts, 3)

        // 4. Native MTP model prefers variational on stochastic and standard (margin=0) on preferExactBackend
        let mtpDesc = try makeDescriptor(json: [
            "model_type": "qwen3_5_moe_text", "hidden_size": 1024, "intermediate_size": 2048,
            "moe_intermediate_size": 512, "num_experts": 64, "num_experts_per_tok": 2,
            "num_hidden_layers": 16, "num_attention_heads": 8, "num_key_value_heads": 2,
            "head_dim": 128, "vocab_size": 512, "max_position_embeddings": 32768,
            "layer_types": Array(repeating: "full_attention", count: 16),
            "partial_rotary_factor": 0.25,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_num_key_heads": 4, "linear_num_value_heads": 8,
            "linear_conv_kernel_dim": 4,
            "mtp_num_hidden_layers": 1
        ])
        let mtpExact = QWServerSettings.resolveRecommendedSpeculation(
            for: mtpDesc, packPath: "", drafters: [], preferExactBackend: true
        )
        XCTAssertEqual(mtpExact.speculation.mtpBackend, "standard")
        XCTAssertEqual(mtpExact.speculation.mtpRelaxedMargin, 0.0)
        XCTAssertEqual(mtpExact.speculation.mtpDrafts, min(3, mtpDesc.maxSpeculativeDrafts))

        // 4. Sparse MoE with built-in native MTP keeps native MTP instead of overriding with sibling DFlash-2.
        let moeDraftDir = root.appendingPathComponent("Qwen4-35B-DFlash2-QWP_4", isDirectory: true)
        try fm.createDirectory(at: moeDraftDir, withIntermediateDirectories: true)
        try Data([0]).write(to: moeDraftDir.appendingPathComponent("model.qwp"))
        try JSONSerialization.data(withJSONObject: draftCfg).write(to: moeDraftDir.appendingPathComponent("config.json"))
        let moeSiblingDrafters = [QWServerSettings.DiscoveredModel(name: "Qwen4-35B-DFlash2-QWP_4", packPath: moeDraftDir.path)]
        let moeNativePreferred = QWServerSettings.resolveRecommendedSpeculation(
            for: mtpDesc, packPath: "", drafters: moeSiblingDrafters, targetModelName: "Qwen4-35B-QWP_4",
            preferExactBackend: true
        )
        XCTAssertEqual(moeNativePreferred.speculation.mtpBackend, "standard")
        XCTAssertNil(moeNativePreferred.dflashPackPath)
    }

    func testUMAStepDownDropsExternalDrafterOnOverflowOrColdExpertReduction() throws {
        let moeDesc = try makeDescriptor(json: [
            "model_type": "qwen3_moe", "hidden_size": 1024, "intermediate_size": 2048,
            "moe_intermediate_size": 512, "num_experts": 64, "num_experts_per_tok": 2,
            "num_hidden_layers": 16, "num_attention_heads": 8, "num_key_value_heads": 2,
            "vocab_size": 512, "max_position_embeddings": 32768
        ])
        let initial = QWSpeculativeParameters(
            enabled: true, mtpDrafts: 7, mtpBackend: "dflash2",
            mtpRelaxedMargin: 0.0, mtpDraftStrategy: "hybrid", mtpQuadraticSeeding: false,
            dflashDraftPackPath: "/tmp/fake-dflash"
        )
        let gib = 1_073_741_824

        // Case A: Adding drafter causes resident weightsBytes to drop (cold-expert streaming triggered)
        var logs: [String] = []
        let steppedCold = QWServerSettings.stepDownAutoDrafterIfUMAConstrained(
            speculation: initial, dflashPackPath: "/tmp/fake-dflash",
            descriptor: moeDesc, packPath: "/tmp/MoE-70B",
            contextTokens: 32768, kvMode: .q4, prefillChunkSize: 2048, osReserveGiB: 8.0,
            estimateProvider: { drafts, _ in
                if drafts == 0 {
                    return QWContextMemoryEstimate(
                        contextTokens: 32768, weightsBytes: 70 * gib, kvBytes: 2 * gib,
                        scratchAndStateBytes: 4 * gib, requiredBytes: 76 * gib,
                        availableBytes: 80 * gib, maxFittingContext: 32768, fits: true
                    )
                }
                return QWContextMemoryEstimate(
                    contextTokens: 32768, weightsBytes: 62 * gib, kvBytes: 2 * gib,
                    scratchAndStateBytes: 6 * gib, requiredBytes: 70 * gib,
                    availableBytes: 80 * gib, maxFittingContext: 32768, fits: true
                )
            },
            log: { logs.append($0) }
        )
        XCTAssertTrue(steppedCold.steppedDown)
        XCTAssertEqual(steppedCold.speculation.mtpBackend, "standard")
        XCTAssertEqual(steppedCold.speculation.mtpDraftStrategy, "ngram")
        XCTAssertNil(steppedCold.dflashPackPath)
        XCTAssertFalse(logs.isEmpty)

        // Case B: Both fit with full resident weights -> keep dflash2
        let kept = QWServerSettings.stepDownAutoDrafterIfUMAConstrained(
            speculation: initial, dflashPackPath: "/tmp/fake-dflash",
            descriptor: moeDesc, packPath: "/tmp/MoE-35B",
            contextTokens: 32768, kvMode: .q4, prefillChunkSize: 2048, osReserveGiB: 8.0,
            estimateProvider: { drafts, _ in
                QWContextMemoryEstimate(
                    contextTokens: 32768, weightsBytes: 20 * gib, kvBytes: 2 * gib,
                    scratchAndStateBytes: (drafts > 0 ? 4 : 3) * gib,
                    requiredBytes: (drafts > 0 ? 26 : 25) * gib,
                    availableBytes: 80 * gib, maxFittingContext: 32768, fits: true
                )
            },
            log: { _ in }
        )
        XCTAssertFalse(kept.steppedDown)
        XCTAssertEqual(kept.speculation.mtpBackend, "dflash2")
        XCTAssertEqual(kept.speculation.mtpDrafts, 7)

        // Case C: Drafter evicts trunk experts even while total weightsBytes (trunk + drafter) increases -> must step down!
        let steppedMaskedEviction = QWServerSettings.stepDownAutoDrafterIfUMAConstrained(
            speculation: initial, dflashPackPath: "/tmp/fake-dflash",
            descriptor: moeDesc, packPath: "/tmp/MoE-80B",
            contextTokens: 32768, kvMode: .q4, prefillChunkSize: 2048, osReserveGiB: 8.0,
            estimateProvider: { drafts, _ in
                if drafts == 0 {
                    return QWContextMemoryEstimate(
                        contextTokens: 32768, weightsBytes: 70 * gib, kvBytes: 2 * gib,
                        scratchAndStateBytes: 4 * gib, requiredBytes: 76 * gib,
                        availableBytes: 80 * gib, maxFittingContext: 32768, fits: true,
                        residentExpertsPerLayer: 64
                    )
                }
                return QWContextMemoryEstimate(
                    contextTokens: 32768, weightsBytes: 71 * gib, kvBytes: 2 * gib,
                    scratchAndStateBytes: 5 * gib, requiredBytes: 78 * gib,
                    availableBytes: 80 * gib, maxFittingContext: 32768, fits: true,
                    residentExpertsPerLayer: 62
                )
            },
            log: { _ in }
        )
        XCTAssertTrue(steppedMaskedEviction.steppedDown)
        XCTAssertEqual(steppedMaskedEviction.speculation.mtpBackend, "standard")
        XCTAssertNil(steppedMaskedEviction.dflashPackPath)
    }

    func testGreedyHTTPPolicyForcesExactSpeculation() throws {
        let reqData = Data("{\"model\":\"test\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}".utf8)
        let req = try JSONDecoder().decode(ChatCompletionRequest.self, from: reqData)
        let greedyPolicy = QWChatPolicyResolver.resolveCacheAndSpeculation(
            for: req, systemPrefixTokenCount: nil, firstVisualTokenOffset: 10,
            isConstrainedJson: false, hasExplicitSeed: false, isGreedy: true
        )
        XCTAssertTrue(greedyPolicy.exactSpeculation)

        let stochPolicy = QWChatPolicyResolver.resolveCacheAndSpeculation(
            for: req, systemPrefixTokenCount: nil, firstVisualTokenOffset: 10,
            isConstrainedJson: false, hasExplicitSeed: false, isGreedy: false
        )
        XCTAssertFalse(stochPolicy.exactSpeculation)
    }

    private func makeNativeMTPMoEDescriptor(
        hidden: Int, moeInter: Int, experts: Int, topK: Int, layers: Int, heads: Int
    ) throws -> QWModelDescriptor {
        try makeDescriptor(json: [
            "model_type": "qwen3_5_moe_text", "hidden_size": hidden, "intermediate_size": moeInter,
            "moe_intermediate_size": moeInter, "num_experts": experts, "num_experts_per_tok": topK,
            "num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": 2,
            "head_dim": 256, "vocab_size": 512, "max_position_embeddings": 32768,
            "layer_types": Array(repeating: "full_attention", count: layers),
            "partial_rotary_factor": 0.25, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_num_key_heads": 4, "linear_num_value_heads": 8, "linear_conv_kernel_dim": 4,
            "mtp_num_hidden_layers": 1
        ])
    }

    func testHeavyNativeMTPMoEAutoSelectsSiblingDFlashAndStepsDownUnderTightUMA() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("heavy-moe-spec-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let heavyDesc = try makeNativeMTPMoEDescriptor(hidden: 2560, moeInter: 640, experts: 512, topK: 10, layers: 48, heads: 24)
        let lightDesc = try makeNativeMTPMoEDescriptor(hidden: 2048, moeInter: 512, experts: 256, topK: 8, layers: 40, heads: 16)
        XCTAssertFalse(heavyDesc.prefersNativeMTPOverSiblingDFlash)
        XCTAssertTrue(lightDesc.prefersNativeMTPOverSiblingDFlash)

        let draftDir = root.appendingPathComponent("HeavyMoE-DFlash2-QWP_8", isDirectory: true)
        try fm.createDirectory(at: draftDir, withIntermediateDirectories: true)
        let draftCfg: [String: Any] = [
            "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": 2560,
            "intermediate_size": 640, "num_hidden_layers": 4, "num_attention_heads": 24,
            "num_key_value_heads": 2, "head_dim": 256, "vocab_size": 512,
            "dflash_config": ["block_size": 8, "target_layer_ids": [1, 13, 25, 37]]
        ]
        try Data([0]).write(to: draftDir.appendingPathComponent("model.qwp"))
        try JSONSerialization.data(withJSONObject: draftCfg).write(to: draftDir.appendingPathComponent("config.json"))
        let drafters = [QWServerSettings.DiscoveredModel(name: "HeavyMoE-DFlash2-QWP_8", packPath: draftDir.path)]

        let rec = QWServerSettings.resolveRecommendedSpeculation(
            for: heavyDesc, packPath: "", drafters: drafters, targetModelName: "HeavyMoE-QWP-Mixed",
            preferExactBackend: true
        )
        XCTAssertEqual(rec.speculation.mtpBackend, "dflash2")
        XCTAssertEqual(rec.speculation.mtpDrafts, 7)
        XCTAssertEqual(rec.dflashPackPath, draftDir.path)

        let gib = 1_073_741_824
        func runStepDown(_ provider: @escaping (Int, String) -> QWContextMemoryEstimate) -> (speculation: QWSpeculativeParameters, dflashPackPath: String?, steppedDown: Bool) {
            QWServerSettings.stepDownAutoDrafterIfUMAConstrained(
                speculation: rec.speculation, dflashPackPath: rec.dflashPackPath,
                descriptor: heavyDesc, packPath: "/tmp/HeavyMoE-QWP-Mixed",
                contextTokens: 32768, kvMode: .q4, prefillChunkSize: 2048, osReserveGiB: 8.0,
                preferExactBackend: true, estimateProvider: provider, log: { _ in }
            )
        }

        let stepped = runStepDown { drafts, _ in
            QWContextMemoryEstimate(
                contextTokens: 32768, weightsBytes: 70 * gib, kvBytes: 2 * gib,
                scratchAndStateBytes: (drafts > 0 ? 6 : 4) * gib, requiredBytes: (drafts > 0 ? 78 : 76) * gib,
                availableBytes: 77 * gib, maxFittingContext: 32768, fits: drafts == 0
            )
        }
        XCTAssertTrue(stepped.steppedDown)
        XCTAssertEqual(stepped.speculation.mtpBackend, "standard")
        XCTAssertNil(stepped.dflashPackPath)

        // Identical residentExpertsPerLayer (512 == 512) with lower weightsBytes (native MTP skipped) keeps dflash2.
        let kept = runStepDown { drafts, _ in
            QWContextMemoryEstimate(
                contextTokens: 32768, weightsBytes: (drafts > 0 ? 96 : 97) * gib, kvBytes: 2 * gib,
                scratchAndStateBytes: 2 * gib, requiredBytes: (drafts > 0 ? 100 : 101) * gib,
                availableBytes: 112 * gib, maxFittingContext: 32768, fits: true, residentExpertsPerLayer: 512
            )
        }
        XCTAssertFalse(kept.steppedDown)
        XCTAssertEqual(kept.speculation.mtpBackend, "dflash2")
        XCTAssertEqual(kept.dflashPackPath, draftDir.path)

        // Dropping residentExpertsPerLayer (512 -> 448) still steps down even when fits == true.
        let evicted = runStepDown { drafts, _ in
            QWContextMemoryEstimate(
                contextTokens: 32768, weightsBytes: (drafts > 0 ? 90 : 97) * gib, kvBytes: 2 * gib,
                scratchAndStateBytes: 2 * gib, requiredBytes: 100 * gib,
                availableBytes: 112 * gib, maxFittingContext: 32768, fits: true,
                residentExpertsPerLayer: drafts > 0 ? 448 : 512
            )
        }
        XCTAssertTrue(evicted.steppedDown)
        XCTAssertEqual(evicted.speculation.mtpBackend, "standard")
    }

    private func writeSyntheticDrafterPack(
        at dir: URL, hidden: Int, vocab: Int, numTargetLayers: Int, blockSize: Int
    ) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let cfg: [String: Any] = [
            "architectures": ["DFlash2DraftModel"], "model_type": "qwen3",
            "hidden_size": hidden, "intermediate_size": hidden * 2,
            "num_hidden_layers": 4, "num_attention_heads": 16,
            "num_key_value_heads": 4, "head_dim": 128, "vocab_size": vocab,
            "num_target_layers": numTargetLayers,
            "dflash_config": [
                "block_size": blockSize,
                "target_layer_ids": [1, max(2, numTargetLayers / 4), max(3, numTargetLayers / 2), max(4, numTargetLayers - 2)],
            ],
        ]
        try Data([0]).write(to: dir.appendingPathComponent("model.qwp"))
        try JSONSerialization.data(withJSONObject: cfg)
            .write(to: dir.appendingPathComponent("config.json"))
    }

    func testReconcileDrafterSwitchAutoSyncsMtpDraftsBlock8To16AndBack() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("drafter-sync-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let descA = try makeDescriptor(json: [
            "model_type": "llama", "hidden_size": 2048, "intermediate_size": 4096,
            "num_hidden_layers": 32, "num_attention_heads": 16, "num_key_value_heads": 4,
            "head_dim": 128, "vocab_size": 1024, "max_position_embeddings": 32768,
        ])
        let descB = try makeDescriptor(json: [
            "model_type": "llama", "hidden_size": 4096, "intermediate_size": 8192,
            "num_hidden_layers": 52, "num_attention_heads": 32, "num_key_value_heads": 2,
            "head_dim": 128, "vocab_size": 2048, "max_position_embeddings": 1048576,
        ])

        let draftB8 = root.appendingPathComponent("ModelA-DFlash2-QWP_4", isDirectory: true)
        let draftB16 = root.appendingPathComponent("ModelB-DFlash2-QWP_4", isDirectory: true)
        try writeSyntheticDrafterPack(at: draftB8, hidden: 2048, vocab: 1024, numTargetLayers: 32, blockSize: 8)
        try writeSyntheticDrafterPack(at: draftB16, hidden: 4096, vocab: 2048, numTargetLayers: 52, blockSize: 16)
        let drafters = [
            QWServerSettings.DiscoveredModel(name: "ModelA-DFlash2-QWP_4", packPath: draftB8.path),
            QWServerSettings.DiscoveredModel(name: "ModelB-DFlash2-QWP_4", packPath: draftB16.path),
        ]

        // Switch block_size=8 (d=7) -> block_size=16 (d=15): must raise mtpDrafts to 15.
        var s = QWServerSettings()
        s.modelName = "ModelB"
        s.mtpBackend = "dflash2"
        s.dflashDraftPackPath = draftB8.path
        s.mtpDrafts = 7
        XCTAssertTrue(s.reconcileStaleDrafterSelection(for: descB, drafters: drafters))
        XCTAssertEqual(s.dflashDraftPackPath, draftB16.path)
        XCTAssertEqual(s.mtpDrafts, 15)

        // Switch block_size=16 (d=15) -> block_size=8 (d=7): must lower mtpDrafts to 7.
        s.modelName = "ModelA"
        XCTAssertTrue(s.reconcileStaleDrafterSelection(for: descA, drafters: drafters))
        XCTAssertEqual(s.dflashDraftPackPath, draftB8.path)
        XCTAssertEqual(s.mtpDrafts, 7)

        // Explicit per-model override preserves custom drafts <= maxDrafts, still clamps > maxDrafts.
        s.modelName = "ModelB"
        s.dflashDraftPackPath = draftB8.path
        s.mtpDrafts = 9
        XCTAssertTrue(s.reconcileStaleDrafterSelection(for: descB, drafters: drafters, preserveExplicitDrafts: true))
        XCTAssertEqual(s.dflashDraftPackPath, draftB16.path)
        XCTAssertEqual(s.mtpDrafts, 9)

        // CLI --dflash-draft-pack overrides stale config-file mtpDrafts=7 to 15 for block_size=16.
        let settingsURL = root.appendingPathComponent("settings.json")
        var fileSettings = QWServerSettings()
        fileSettings.mtpBackend = "dflash2"
        fileSettings.mtpDrafts = 7
        fileSettings.dflashDraftPackPath = draftB8.path
        try JSONEncoder().encode(fileSettings).write(to: settingsURL)

        let resolved16 = try QWServerConfigurationResolver.resolve(
            cliConfigPath: settingsURL.path,
            cliDFlashDraftPack: draftB16.path,
            environment: [:]
        )
        XCTAssertEqual(resolved16.mtpDrafts, 15)
        XCTAssertEqual(resolved16.dflashDraftPackPath, draftB16.path)

        // Reverse: stale config-file mtpDrafts=15 with CLI block_size=8 pack resolves to 7.
        fileSettings.mtpDrafts = 15
        fileSettings.dflashDraftPackPath = draftB16.path
        try JSONEncoder().encode(fileSettings).write(to: settingsURL)
        let resolved8 = try QWServerConfigurationResolver.resolve(
            cliConfigPath: settingsURL.path,
            cliDFlashDraftPack: draftB8.path,
            environment: [:]
        )
        XCTAssertEqual(resolved8.mtpDrafts, 7)
    }

    func testResolverDrafterAutoSyncGuardsNonExternalAndExplicitOverrides() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("drafter-guard-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let targetDir = root.appendingPathComponent("ModelB-QWP_4", isDirectory: true)
        try fm.createDirectory(at: targetDir, withIntermediateDirectories: true)
        try Data([0]).write(to: targetDir.appendingPathComponent("model.qwp"))
        let targetCfg: [String: Any] = [
            "model_type": "llama", "hidden_size": 4096, "intermediate_size": 8192,
            "num_hidden_layers": 52, "num_attention_heads": 32, "num_key_value_heads": 2,
            "head_dim": 128, "vocab_size": 2048, "max_position_embeddings": 1048576,
            "rms_norm_eps": 1e-6, "rope_theta": 1_000_000.0, "eos_token_id": 0,
            "num_nextn_predict_layers": 4,
        ]
        try JSONSerialization.data(withJSONObject: targetCfg)
            .write(to: targetDir.appendingPathComponent("config.json"))
        try Data("{{ messages[0].content }}".utf8)
            .write(to: targetDir.appendingPathComponent("chat_template.jinja"))

        let draftB8 = root.appendingPathComponent("ModelA-DSpine-QWP_4", isDirectory: true)
        let draftB16 = root.appendingPathComponent("ModelB-DFlash2-QWP_4", isDirectory: true)
        try writeSyntheticDrafterPack(at: draftB8, hidden: 2048, vocab: 1024, numTargetLayers: 32, blockSize: 8)
        try writeSyntheticDrafterPack(at: draftB16, hidden: 4096, vocab: 2048, numTargetLayers: 52, blockSize: 16)
        let settingsURL = root.appendingPathComponent("settings.json")

        // 1. Non-external backend ("standard") with installed DFlash2 b16 pack must NOT hijack mtpDrafts.
        var stdSettings = QWServerSettings()
        stdSettings.modelsDir = root.path
        stdSettings.modelName = "ModelB-QWP_4"
        stdSettings.modelPackPath = targetDir.path
        stdSettings.mtpBackend = "standard"
        stdSettings.mtpDrafts = 4
        stdSettings.dflashDraftPackPath = ""
        try JSONEncoder().encode(stdSettings).write(to: settingsURL)
        let resStd = try QWServerConfigurationResolver.resolve(
            cliConfigPath: settingsURL.path, environment: [:]
        )
        XCTAssertEqual(resStd.mtpBackend, "standard")
        XCTAssertEqual(resStd.mtpDrafts, 4)

        // 2. Disabled speculation (mtpDrafts = 0) with installed DFlash2 b16 pack must stay 0.
        stdSettings.mtpBackend = "dflash2"
        stdSettings.mtpDrafts = 0
        stdSettings.speculativeDecodingEnabled = false
        try JSONEncoder().encode(stdSettings).write(to: settingsURL)
        let resOff = try QWServerConfigurationResolver.resolve(
            cliConfigPath: settingsURL.path, environment: [:]
        )
        XCTAssertEqual(resOff.mtpDrafts, 0)

        // 3. Stale dspine pack replaced by compatible dflash2 b16 pack syncs BOTH mtpBackend and mtpDrafts.
        var staleSettings = QWServerSettings()
        staleSettings.modelsDir = root.path
        staleSettings.modelName = "ModelB-QWP_4"
        staleSettings.modelPackPath = targetDir.path
        staleSettings.mtpBackend = "dspine"
        staleSettings.mtpDrafts = 7
        staleSettings.dflashDraftPackPath = draftB8.path
        try JSONEncoder().encode(staleSettings).write(to: settingsURL)
        let resHealed = try QWServerConfigurationResolver.resolve(
            cliConfigPath: settingsURL.path, environment: [:]
        )
        XCTAssertEqual(resHealed.mtpBackend, "dflash2")
        XCTAssertEqual(resHealed.dflashDraftPackPath, draftB16.path)
        XCTAssertEqual(resHealed.mtpDrafts, 15)

        // 4. Env QWG_DFLASH_DRAFT_PACK does NOT hijack mtpDrafts when CLI requests --mtp-backend standard.
        let resEnvGuard = try QWServerConfigurationResolver.resolve(
            cliConfigPath: settingsURL.path,
            cliMTPBackend: "standard",
            environment: ["QWG_DFLASH_DRAFT_PACK": draftB16.path]
        )
        XCTAssertEqual(resEnvGuard.mtpBackend, "standard")
        XCTAssertEqual(resEnvGuard.mtpDrafts, 7)

        // 5. Explicit per-model profile mtpDrafts=9 is preserved on model switch even when stale drafter pack is replaced.
        let profileStore = QWProfileStore(root: root.appendingPathComponent("profiles", isDirectory: true))
        try profileStore.save(QWKnobProfile(modelId: "ModelB-QWP_4", values: [
            "mtpBackend": .string("dflash2"),
            "dflashDraftPackPath": .string(draftB8.path),
            "mtpDrafts": .int(9),
        ]))
        var prevModelSettings = staleSettings
        prevModelSettings.modelName = "ModelA-QWP_4"
        try JSONEncoder().encode(prevModelSettings).write(to: settingsURL)
        let resProf = try QWServerConfigurationResolver.resolve(
            cliConfigPath: settingsURL.path, cliPack: targetDir.path, environment: [:]
        )
        XCTAssertEqual(resProf.dflashDraftPackPath, draftB16.path)
        XCTAssertEqual(resProf.mtpDrafts, 9)
    }
}
