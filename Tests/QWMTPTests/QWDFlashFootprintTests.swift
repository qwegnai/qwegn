// QWDFlashFootprintTests.swift — Unit tests for unified QWDFlashFootprint helpers.
import Foundation
import XCTest
@testable import QWMTP
import QWCore
import QWQuant

final class QWDFlashFootprintTests: XCTestCase {
    func testIsDFlashNameAndKVSizingHelpers() {
        XCTAssertTrue(QWDFlashFootprint.isDFlashName("dflash2"))
        XCTAssertTrue(QWDFlashFootprint.isDFlashName(" dflash "))
        XCTAssertTrue(QWDFlashFootprint.isDFlashName("DSPINE\n"))
        XCTAssertFalse(QWDFlashFootprint.isDFlashName("variational"))
        XCTAssertFalse(QWDFlashFootprint.isDFlashName(nil))

        XCTAssertEqual(QWDFlashFootprint.adjustedPerTokenKVBytes(31_296, usesDFlash: false), 31_296)
        XCTAssertEqual(QWDFlashFootprint.adjustedPerTokenKVBytes(31_296, usesDFlash: true), 28_928)
        XCTAssertEqual(QWDFlashFootprint.adjustedPerTokenKVBytes(18_096, usesDFlash: true), 16_744)
        XCTAssertEqual(QWDFlashFootprint.maxFittingContext(activeCapacity: 0), 0)
        XCTAssertEqual(QWDFlashFootprint.maxFittingContext(activeCapacity: 4096), 4095)
    }

    func testResolveDrafterPackPathPrecedenceAndWeightEstimation() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qw-footprint-st-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let envPath = "/tmp/env-dflash-\(UUID().uuidString)"
        let resolvedExplicit = QWDFlashFootprint.resolveDrafterPackPath(
            targetDescriptor: nil,
            explicitPath: "  \(dir.path)  ",
            environment: ["QW_DFLASH_DRAFT_PACK": envPath]
        )
        XCTAssertEqual(resolvedExplicit, dir.path)

        let resolvedEnv = QWDFlashFootprint.resolveDrafterPackPath(
            targetDescriptor: nil,
            explicitPath: "  ",
            environment: ["QW_DFLASH_DRAFT_PACK": " \(envPath) "]
        )
        XCTAssertEqual(resolvedEnv, envPath)

        XCTAssertEqual(
            QWDFlashFootprint.drafterWeightBytes(packPath: "/tmp/missing-\(UUID().uuidString)", isDSpine: false),
            QWDFlashFootprint.defaultDFlashWeightBytes
        )

        let tensorBytes = 64 * 64 * 2
        let hdrObj: [String: Any] = [
            "fc.weight": ["dtype": "BF16", "shape": [64, 64], "data_offsets": [0, tensorBytes]]
        ]
        let hdrData = try JSONSerialization.data(withJSONObject: hdrObj, options: [.sortedKeys])
        var stData = Data()
        var hdrLen = UInt64(hdrData.count).littleEndian
        withUnsafeBytes(of: &hdrLen) { (raw: UnsafeRawBufferPointer) in
            stData.append(contentsOf: raw)
        }
        stData.append(hdrData)
        stData.append(Data(repeating: 0, count: tensorBytes))
        try stData.write(to: dir.appendingPathComponent("model.safetensors"))
        let cfgObj: [String: Any] = [
            "model_type": "qwen3",
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "vocab_size": 1024,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "intermediate_size": 128,
            "dflash_config": ["block_size": 8, "target_layer_ids": [0]]
        ]
        try JSONSerialization.data(withJSONObject: cfgObj).write(to: dir.appendingPathComponent("config.json"))

        let st = try QWSafeTensorsContainer(url: dir.appendingPathComponent("model.safetensors"))
        let expected = QWDFlashDrafter.computeSafeTensorsWeightCapacity(st: st)
        XCTAssertEqual(QWDFlashFootprint.drafterWeightBytes(packPath: dir.path, isDSpine: false), expected)

        let dflashCfg = QWDFlashConfig(
            hiddenSize: 2048, numLayers: 4, numAttentionHeads: 16, numKeyValueHeads: 8,
            headDim: 128, intermediateSize: 4096, vocabSize: 151_936,
            slidingWindow: 2048, blockSize: 8, targetLayerIds: [0, 1, 2, 3]
        )
        let dspineCfg = QWDFlashConfig(
            hiddenSize: 2048, numLayers: 4, numAttentionHeads: 16, numKeyValueHeads: 8,
            headDim: 128, intermediateSize: 4096, vocabSize: 151_936,
            slidingWindow: 4096, blockSize: 16, targetLayerIds: [0, 1, 2, 3], isDSpine: true
        )
        XCTAssertGreaterThan(QWDFlashFootprint.estimateScratchBytes(config: dflashCfg), 32 << 20)
        XCTAssertGreaterThan(
            QWDFlashFootprint.estimateScratchBytes(config: dspineCfg, sessionSlotCount: 4),
            QWDFlashFootprint.estimateScratchBytes(config: dspineCfg, sessionSlotCount: 1)
        )
    }

    func testEstimateFootprintHandlesOffAndMissingPaths() {
        let missing = "/tmp/nonexistent-dflash-\(UUID().uuidString)"
        let off = QWDFlashFootprint.estimateFootprint(
            targetDescriptor: .qwen38_27b, targetPackPath: nil, dflashPackPath: nil, isDFlash: false
        )
        XCTAssertEqual(off.nativeMTPWeightBytes, 0)
        XCTAssertEqual(off.dflashWeightBytes, 0)
        XCTAssertEqual(off.dflashScratchBytes, 0)

        let on = QWDFlashFootprint.estimateFootprint(
            targetDescriptor: .qwen38_27b, targetPackPath: missing, dflashPackPath: missing, isDFlash: true
        )
        XCTAssertEqual(on.nativeMTPWeightBytes, QWDFlashFootprint.defaultMTPPackSavingsBytes)
        XCTAssertEqual(on.dflashWeightBytes, QWDFlashFootprint.defaultDFlashWeightBytes)
        XCTAssertEqual(on.dflashScratchBytes, QWDFlashFootprint.defaultDFlashScratchBytes)
    }

    func testSelectHybridPLDDraftsIntSequenceParity() {
        let recycler = QWTokenRecycler()
        let periodic = [10, 11, 12, 13, 14, 10, 11, 12, 13, 14, 10, 11, 12, 13, 14]
        XCTAssertEqual(
            QWContextCopyDrafter.selectHybridPLDDrafts(
                history: periodic, extraToken: 10, previousToken: 14, pendingToken: 10,
                mode: .mtp, maxDrafts: 7, recycler: recycler),
            []
        )
        XCTAssertEqual(
            QWContextCopyDrafter.selectHybridPLDDrafts(
                history: periodic, extraToken: 10, previousToken: 14, pendingToken: 10,
                mode: .hybrid, maxDrafts: 7, recycler: recycler),
            [11, 12, 13, 14, 10, 11, 12]
        )

        recycler.ingestSequence([500, 501, 502, 503, 504, 505])
        XCTAssertEqual(
            QWContextCopyDrafter.selectHybridPLDDrafts(
                history: [1, 2, 500, 501], extraToken: nil, previousToken: 500, pendingToken: 501,
                mode: .ngram, maxDrafts: 4, recycler: recycler),
            [502, 503, 504, 505]
        )
    }

    func testSelectHybridPLDDraftsEvictedWindowFallbackOnlyOutsideSlidingWindow() {
        let recycler = QWTokenRecycler()
        // A 4-token match inside the sliding window (2048) must NOT bypass DFlash.
        var inWindow = [Int](repeating: 1, count: 100)
        inWindow.append(contentsOf: [70, 71, 72, 73, 74, 75, 76, 77])
        inWindow.append(contentsOf: (200..<250))
        inWindow.append(contentsOf: [70, 71, 72])
        XCTAssertEqual(
            QWContextCopyDrafter.selectHybridPLDDrafts(
                history: inWindow, extraToken: 73, previousToken: 72, pendingToken: 73,
                mode: .hybrid, maxDrafts: 7, recycler: recycler, dflashContextWindow: 2048),
            []
        )

        // The exact same 4-token match strictly outside a 64-token sliding window fires cleanly.
        var outWindow = [Int]([70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80])
        outWindow.append(contentsOf: (1000..<1120))
        outWindow.append(contentsOf: [70, 71, 72])
        XCTAssertEqual(
            QWContextCopyDrafter.selectHybridPLDDrafts(
                history: outWindow, extraToken: 73, previousToken: 72, pendingToken: 73,
                mode: .hybrid, maxDrafts: 7, recycler: recycler, dflashContextWindow: 64),
            [74, 75, 76, 77, 78, 79, 80]
        )
    }

    func testRevisionSuffixTargetAutoDiscoversSiblingDFlash2AndDSpine() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("qw-rev-drafter-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let targetObj: [String: Any] = [
            "model_type": "qwen4_moe",
            "hidden_size": 2048,
            "vocab_size": 248_320,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 131_072,
            "eos_token_id": 248_044,
            "moe_intermediate_size": 512,
            "num_experts": 256,
            "num_experts_per_tok": 8
        ]
        let targetDesc = try QWModelDescriptor.decode(
            configJSON: try JSONSerialization.data(withJSONObject: targetObj)
        )
        let targetDir = root.appendingPathComponent("Qwen4-35B-A3B-QAT-v2-QWP_4")
        try FileManager.default.createDirectory(at: targetDir, withIntermediateDirectories: true)

        func writeDrafter(_ dirName: String, isDSpine: Bool) throws -> URL {
            let dURL = root.appendingPathComponent(dirName)
            try FileManager.default.createDirectory(at: dURL, withIntermediateDirectories: true)
            let bytes = 64 * 64 * 2
            let hdr: [String: Any] = [
                "fc.weight": ["dtype": "BF16", "shape": [64, 64], "data_offsets": [0, bytes]]
            ]
            let hdrData = try JSONSerialization.data(withJSONObject: hdr, options: [.sortedKeys])
            var st = Data()
            var len = UInt64(hdrData.count).littleEndian
            withUnsafeBytes(of: &len) { (raw: UnsafeRawBufferPointer) in st.append(contentsOf: raw) }
            st.append(hdrData)
            st.append(Data(repeating: 0, count: bytes))
            try st.write(to: dURL.appendingPathComponent("model.safetensors"))
            let dfCfg: [String: Any] = ["block_size": isDSpine ? 16 : 8, "target_layer_ids": [19, 23, 27, 31, 35]]
            var cfg: [String: Any] = [
                "model_type": "qwen3",
                "hidden_size": 2048,
                "num_hidden_layers": 5,
                "vocab_size": 248_320,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "intermediate_size": 4096,
                "dflash_config": dfCfg
            ]
            if isDSpine { cfg["selected_prefix_code_bridge"] = true }
            try JSONSerialization.data(withJSONObject: cfg)
                .write(to: dURL.appendingPathComponent("config.json"))
            return dURL
        }

        _ = try writeDrafter("AAA-Unrelated-DFlash2-QWP_4", isDSpine: false)
        _ = try writeDrafter("AAA-Unrelated-DSpine-QWP_4", isDSpine: true)
        let baseDFlash = try writeDrafter("Qwen4-35B-A3B-QAT-DFlash2-QWP_4", isDSpine: false)
        let baseDSpine = try writeDrafter("Qwen4-35B-A3B-QAT-DSpine-QWP_4", isDSpine: true)

        func canon(_ p: String) -> String { URL(fileURLWithPath: p).resolvingSymlinksInPath().path }
        XCTAssertEqual(
            canon(QWDFlashConfig.resolveAutoDrafterPath(
                for: targetDesc, targetPackPath: targetDir.path,
                modelsDirectory: root, preferDSpine: false
            )),
            canon(baseDFlash.path)
        )
        XCTAssertEqual(
            canon(QWDFlashConfig.resolveAutoDrafterPath(
                for: targetDesc, targetPackPath: targetDir.path,
                modelsDirectory: root, preferDSpine: true
            )),
            canon(baseDSpine.path)
        )

        let v2DFlash = try writeDrafter("Qwen4-35B-A3B-QAT-v2-DFlash2-QWP_4", isDSpine: false)
        XCTAssertEqual(
            canon(QWDFlashConfig.resolveAutoDrafterPath(
                for: targetDesc, targetPackPath: targetDir.path,
                modelsDirectory: root, preferDSpine: false
            )),
            canon(v2DFlash.path)
        )
    }
}
