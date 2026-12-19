// QWDecisionConfigTests.swift — Tests for LFM2/LFM3/LFM2-Encoder/ModernBERT decoding, .aimodel discovery, UMA sidecar admission, and GPU preemption.
import XCTest
import Foundation
@testable import QWCore

final class QWDecisionConfigTests: XCTestCase {
    func testDecodesRealD1_2BConfig() throws {
        let json = """
        {
          "architectures": ["D1Model"],
          "bos_token_id": 124894,
          "eos_token_id": 124900,
          "image_token_id": 125030,
          "model_type": "lfm3_vl",
          "pad_token_id": 124893,
          "text_config": {
            "bos_token_id": 124894,
            "conv_L_cache": 7,
            "conv_bias": false,
            "eos_token_id": 124900,
            "head_dim": 128,
            "hidden_size": 2048,
            "intermediate_size": 7680,
            "layer_types": ["conv", "conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv"],
            "max_position_embeddings": 128000,
            "model_type": "lfm3",
            "norm_eps": 1e-5,
            "num_attention_heads": 16,
            "num_hidden_layers": 8,
            "num_key_value_heads": 4,
            "rope_parameters": {
              "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
              "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
            },
            "sliding_window": 256,
            "tie_word_embeddings": true,
            "use_sandwich_norm": true,
            "vocab_size": 128000
          },
          "tie_word_embeddings": true,
          "video_token_id": 125029,
          "vision_config": {
            "conv_kernel_size": 3,
            "hidden_size": 1024,
            "intermediate_size": 2560,
            "model_type": "lfm3_vl_vision",
            "norm_eps": 1e-5,
            "num_attention_heads": 16,
            "num_hidden_layers": 14,
            "patch_size": 16,
            "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "axial"},
            "spatial_merge_size": 2,
            "temporal_patch_size": 2
          },
          "projector_bias": true,
          "projector_hidden_size": 4096,
          "projector_layer_norm_eps": 1e-6,
          "d1_codes": 2,
          "d1_attention": "set",
          "d1_numbers": true,
          "d1_set_size": 16,
          "d1_vision_max_pixels": 1638400
        }
        """
        let desc = try QWModelDescriptor.decode(configJSON: Data(json.utf8))
        XCTAssertEqual(desc.family, .lfm3)
        XCTAssertEqual(desc.role, .multimodalConditionalLM)
        XCTAssertTrue(desc.capabilities.contains(.vision))
        XCTAssertTrue(desc.capabilities.contains(.decision))
        XCTAssertTrue(desc.attnOutputGate)
        XCTAssertEqual(desc.attnGateMode, .separateHeadWiseSigmoid)
        XCTAssertTrue(desc.hasQKNorm)
        XCTAssertFalse(desc.hasMropeSection)
        XCTAssertEqual(desc.shortConvConfig, ShortConvConfig(kernelSize: 7, hasBias: false, isCentered: false, stateKey: "conv"))
        XCTAssertTrue(desc.useSandwichNorm)
        XCTAssertEqual(desc.normKind, .rmsNorm(eps: 1e-5, hasUnitOffset: false))
        XCTAssertEqual(desc.perKindRoPEConfig?.entry(forLayerKind: "full_attention")?.partialRotaryFactor, 0.5)
        XCTAssertEqual(desc.perKindRoPEConfig?.entry(forLayerKind: "sliding_attention")?.ropeTheta, 10000.0)
        XCTAssertEqual(desc.perKindRoPEConfig?.zeroTailPartialRotation, true)
        XCTAssertEqual(desc.layerSlidingWindow(4), 256)
        XCTAssertEqual(desc.layerSlidingWindow(2), 0)
        XCTAssertEqual(desc.visDepth, 14)
        XCTAssertEqual(desc.visHeads, 16)
        XCTAssertEqual(desc.visTemporal, 2)
        XCTAssertEqual(desc.visPosEmbeds, 0)
        XCTAssertEqual(desc.visionTowerConfig?.mergerIntermediateDim, 4096)
        XCTAssertEqual(desc.visionTowerConfig?.projectorNormEps ?? 0, 1e-6, accuracy: 1e-9)

        guard let dc = desc.decisionConfig else { return XCTFail("expected decisionConfig") }
        XCTAssertEqual(dc.topology, .packedSet(maxSetSize: 16))
        XCTAssertEqual(dc.visionMaxPixels, 1638400)
        XCTAssertTrue(dc.hasStatePointer)
        XCTAssertTrue(dc.hasGridReadout)
        XCTAssertTrue(dc.usesNumbersThousandthsGrid)
        if case .turnVerbalizer(let codes, let numbers, let packSet, let setSize, _, _, let lead, let chatML) = dc.framing {
            XCTAssertEqual(codes, 2)
            XCTAssertTrue(numbers)
            XCTAssertTrue(packSet)
            XCTAssertEqual(setSize, 16)
            XCTAssertEqual(lead, "<think></think>")
            XCTAssertTrue(chatML)
        } else {
            XCTFail("expected turnVerbalizer framing")
        }

        // Pin Python emit_pack_identity.py == Swift geometryDigestV2Hex byte-for-byte.
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let script = repoRoot.appendingPathComponent("Scripts/oracle/emit_pack_identity.py")
        if FileManager.default.fileExists(atPath: script.path) {
            let tmpCfg = FileManager.default.temporaryDirectory.appendingPathComponent("d1_2b_cfg_\(UUID().uuidString).json")
            let tmpOut = FileManager.default.temporaryDirectory.appendingPathComponent("d1_2b_id_\(UUID().uuidString).json")
            defer {
                try? FileManager.default.removeItem(at: tmpCfg)
                try? FileManager.default.removeItem(at: tmpOut)
            }
            try Data(json.utf8).write(to: tmpCfg)
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
            proc.arguments = [script.path, tmpCfg.path, tmpOut.path]
            let errPipe = Pipe()
            proc.standardOutput = Pipe()
            proc.standardError = errPipe
            try proc.run()
            proc.waitUntilExit()
            let errText = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
            XCTAssertEqual(proc.terminationStatus, 0, "emit_pack_identity stderr: \(errText)")
            if proc.terminationStatus == 0 {
                let obj = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: tmpOut)) as? [String: Any])
                XCTAssertEqual(obj["_canonical_string"] as? String, desc.geometryDigestV2)
                XCTAssertEqual(obj["geometry_digest"] as? String, desc.geometryDigestV2Hex)
                XCTAssertEqual(obj["model_id"] as? String, "lfm3")
            }
        }
    }

    func testDecodesRealD1_3BConfigAndLFM2AutoAdjustFF() throws {
        let json = """
        {
          "architectures": ["Lfm2VlForConditionalGeneration"],
          "auto_map": {"AutoModel": "modeling_d1.D1Model"},
          "eos_token_id": 124900,
          "image_token_id": 124907,
          "model_type": "lfm2_vl",
          "text_config": {
            "architectures": ["Lfm2ForCausalLM"],
            "block_auto_adjust_ff_dim": false,
            "block_multiple_of": 256,
            "conv_L_cache": 3,
            "conv_bias": false,
            "eos_token_id": 124900,
            "hidden_size": 2048,
            "intermediate_size": 10752,
            "layer_types": ["conv", "conv", "full_attention", "conv"],
            "max_position_embeddings": 32768,
            "model_type": "lfm2",
            "norm_eps": 1e-5,
            "num_attention_heads": 32,
            "num_hidden_layers": 4,
            "num_key_value_heads": 8,
            "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
            "tie_word_embeddings": true,
            "vocab_size": 128000
          },
          "vision_config": {
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "model_type": "siglip2_vision_model",
            "num_attention_heads": 16,
            "num_hidden_layers": 27,
            "num_patches": 256,
            "patch_size": 16
          }
        }
        """
        let desc = try QWModelDescriptor.decode(configJSON: Data(json.utf8))
        XCTAssertEqual(desc.family, .lfm2)
        XCTAssertEqual(desc.headDim, 64)
        XCTAssertEqual(desc.denseIntermediate, 10752)
        XCTAssertEqual(desc.visDepth, 27)
        XCTAssertEqual(desc.visPosEmbeds, 256)
        XCTAssertTrue(desc.capabilities.contains(.decision))
        XCTAssertEqual(desc.decisionConfig?.topology, .causal(supportsPrefixCache: true))

        // Verify block_auto_adjust_ff_dim: true adjustment (2 * 3072 / 3 = 2048).
        let adjustedJSON = json.replacingOccurrences(of: "\"block_auto_adjust_ff_dim\": false", with: "\"block_auto_adjust_ff_dim\": true")
            .replacingOccurrences(of: "\"intermediate_size\": 10752", with: "\"intermediate_size\": 3072")
        let adjusted = try QWModelDescriptor.decode(configJSON: Data(adjustedJSON.utf8))
        XCTAssertEqual(adjusted.denseIntermediate, 2048)
    }

    func testDecodesRealD1Omni600MEncoderConfig() throws {
        let json = """
        {
          "architectures": ["D1OmniModel"],
          "model_type": "d1_omni",
          "max_length": 16384,
          "image_text_length": 896,
          "audio_text_length": 15360,
          "head_layers": 2,
          "temperatures": {"choice:3-5": 1.3998981714248657, "noul:2": 1.666},
          "bos_token_id": 1,
          "pad_token_id": 0,
          "text_config": {
            "vocab_size": 65536,
            "hidden_size": 1024,
            "intermediate_size": 6656,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "layer_types": ["conv", "conv", "full_attention", "conv"],
            "norm_eps": 1e-5,
            "conv_L_cache": 3,
            "max_position_embeddings": 128000,
            "rope_theta": 1000000.0
          },
          "vision_config": {
            "hidden_size": 768,
            "intermediate_size": 3072,
            "model_type": "siglip2_vision_model",
            "num_attention_heads": 12,
            "num_hidden_layers": 12,
            "num_patches": 256,
            "patch_size": 16
          }
        }
        """
        let desc = try QWModelDescriptor.decode(configJSON: Data(json.utf8))
        XCTAssertEqual(desc.family, .lfm2Encoder)
        XCTAssertEqual(desc.role, .decisionEncoder)
        XCTAssertEqual(desc.headDim, 64)
        XCTAssertEqual(desc.shortConvConfig, ShortConvConfig(kernelSize: 3, hasBias: false, isCentered: true, stateKey: "conv"))
        guard let dc = desc.decisionConfig else { return XCTFail("expected decisionConfig") }
        XCTAssertEqual(dc.topology, .bidirectionalEncoder(isolateMediaPrefix: true))
        XCTAssertEqual(dc.inlineTemperatures["choice:3-5"], 1.3998981714248657)
        if case .optionMarkers(let layout, _, _, let maxLen, let imgLen, let audLen) = dc.framing {
            XCTAssertEqual(layout, .stateQuestionOptions)
            XCTAssertEqual(maxLen, 16384)
            XCTAssertEqual(imgLen, 896)
            XCTAssertEqual(audLen, 15360)
        } else {
            XCTFail("expected optionMarkers framing")
        }
    }

    func testDecodesModernBERTSequenceClassification() throws {
        let json = """
        {
          "architectures": ["ModernBertForSequenceClassification"],
          "model_type": "modernbert",
          "hidden_size": 768,
          "vocab_size": 50368,
          "num_hidden_layers": 6,
          "num_attention_heads": 12,
          "intermediate_size": 1152,
          "max_position_embeddings": 8192,
          "norm_eps": 1e-5,
          "norm_bias": false,
          "global_rope_theta": 160000.0,
          "local_rope_theta": 10000.0,
          "local_attention": 128,
          "global_attn_every_n_layers": 3,
          "classifier_pooling": "mean",
          "id2label": {"0": "entailment", "1": "neutral", "2": "contradiction"}
        }
        """
        let desc = try QWModelDescriptor.decode(configJSON: Data(json.utf8))
        XCTAssertEqual(desc.family, .modernBert)
        XCTAssertEqual(desc.role, .decisionEncoder)
        XCTAssertEqual(desc.normKind, .layerNorm(eps: 1e-5, hasBias: false))
        XCTAssertEqual(desc.layerTypes, ["full_attention", "sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "sliding_attention"])
        XCTAssertEqual(desc.layerSlidingWindow(0), 0)
        XCTAssertEqual(desc.layerSlidingWindow(1), 128)
        XCTAssertEqual(desc.perKindRoPEConfig?.entry(forLayerKind: "full_attention")?.ropeTheta, 160000.0)
        XCTAssertEqual(desc.perKindRoPEConfig?.entry(forLayerKind: "sliding_attention")?.ropeTheta, 10000.0)
        if case .pooledClassifier(let pool, let n, let map) = desc.decisionConfig?.head {
            XCTAssertEqual(pool, .meanNonPad)
            XCTAssertEqual(n, 3)
            XCTAssertEqual(map[1], "neutral")
        } else {
            XCTFail("expected pooledClassifier head")
        }
    }

    func testExistingDigestPreservationAndWithDecisionSensitivity() {
        let base = QWModelDescriptor.qwen38_27b
        let modified = base.withDecisionConfig(QWDecisionModelConfig.synthesizedVerbalizer(vocabSize: base.vocab))
        XCTAssertEqual(base.geometryDigestV2Hex, modified.geometryDigestV2Hex)
        XCTAssertNotEqual(base.geometryDigestV3Hex, modified.geometryDigestV3Hex)
    }

    func testCoreAIBundleDiscoveryAndSidecarAdmission() throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appendingPathComponent("qw_coreai_test_\(UUID().uuidString)")
        let bundle = tmp.appendingPathComponent("qwegn-edge-ane")
        let aimodel = bundle.appendingPathComponent("rl_agent.aimodel")
        try fm.createDirectory(at: aimodel, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }
        try "{\"sequence_length\": 1024}".write(to: bundle.appendingPathComponent("combined_provenance.json"), atomically: true, encoding: .utf8)

        let root = QWModelRoot(url: bundle)
        XCTAssertEqual(root.kind, .coreAIModel)
        XCTAssertEqual(QWModelRoot.canonicalModelName(for: aimodel), "qwegn-edge-ane")

        let entries = QWModelCatalog.scan(directory: tmp.path)
        XCTAssertEqual(entries.count, 1)
        XCTAssertTrue(entries[0].supported)
        XCTAssertTrue(entries[0].isCoreAIBundle)
        XCTAssertTrue(entries[0].isDecisionCapable)
        XCTAssertEqual(entries[0].nativeWindow, 1024)

        let snap128 = QWDeviceMemorySnapshot(physicalBytes: 128 << 30, reclaimableBytes: 90 << 30)
        let ok = QWResidencyAdmission.admitDecisionSidecar(
            primaryWiredBytes: 70 << 30,
            sidecarEstimateBytes: 4 << 30,
            requestedWarmCacheBytes: 16 << 30,
            requestedSessions: 4,
            osReserveGiB: 16.0,
            snapshot: snap128
        )
        XCTAssertTrue(ok.admitted)
        XCTAssertGreaterThan(ok.warmCache.admittedWarmBytes, 0)

        let refused = QWResidencyAdmission.admitDecisionSidecar(
            primaryWiredBytes: 110 << 30,
            sidecarEstimateBytes: 8 << 30,
            requestedWarmCacheBytes: 4 << 30,
            requestedSessions: 2,
            osReserveGiB: 16.0,
            snapshot: snap128
        )
        XCTAssertFalse(refused.admitted)
        XCTAssertEqual(refused.warmCache.admittedWarmBytes, 0)
    }

    func testGPUTurnArbitratorStepPreemption() async {
        let arb = QWGPUTurnArbitrator()
        arb.acquirePrimaryStepSync()
        XCTAssertEqual(arb.activePrimarySteps, 1)

        let events = EventBox()
        let sidecarTask = Task {
            await arb.runHighPrioritySidecar {
                await events.append("sidecar-run")
            }
        }
        let deadline = ContinuousClock.now + .seconds(5)
        while arb.waiterCounts.sidecars < 1 && ContinuousClock.now < deadline {
            try? await Task.sleep(for: .milliseconds(1))
        }
        await events.append("primary-release")
        arb.releasePrimaryStep()
        await sidecarTask.value

        arb.withPrimaryStepSync {
            // Synchronous primary executes after sidecar releases GPU.
        }
        await events.append("primary-2")
        let log = await events.snapshot()
        XCTAssertEqual(log, ["primary-release", "sidecar-run", "primary-2"])
        XCTAssertGreaterThanOrEqual(arb.totalPreemptionsServed, 1)
    }

    func testDecodesMinistral3NemotronForDecisionAndCompanionOverlay() throws {
        let cfgJSON = """
        {
          "architectures": ["NemotronForDecision"],
          "model_type": "ministral3",
          "hidden_size": 4096,
          "intermediate_size": 14336,
          "num_hidden_layers": 34,
          "num_attention_heads": 32,
          "num_key_value_heads": 8,
          "head_dim": 128,
          "vocab_size": 131072,
          "rms_norm_eps": 1e-5,
          "max_position_embeddings": 262144,
          "model_max_length": 131073,
          "is_causal": false,
          "mask_token_id": 100,
          "state_end_token_id": 101,
          "tie_word_embeddings": false,
          "eos_token_id": 2,
          "rope_parameters": {
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "factor": 16.0,
            "llama_4_scaling_beta": 0.1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 16384,
            "rope_theta": 5000000.0,
            "rope_type": "yarn",
            "type": "yarn"
          }
        }
        """
        let decJSON = """
        {
          "decision_attention_layout": "state_sees_own_question",
          "labels": {
            "choice": ["A", "B", "C", "D"],
            "noul": ["A", "B"],
            "score": ["A", "B", "C"]
          },
          "noul_options": ["false", "true"],
          "readout_token_id": 100,
          "state_end_token_id": 101,
          "max_input_tokens": 131072,
          "max_questions": 512,
          "max_candidates_per_read": 1024,
          "temperature": {"choice": 1.02, "noul": 0.98, "score": 1.05}
        }
        """
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appendingPathComponent("qwg_nemotron_dec_\(UUID().uuidString)")
        try fm.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }
        let cfgURL = tmp.appendingPathComponent("config.json")
        try Data(cfgJSON.utf8).write(to: cfgURL)
        try Data(decJSON.utf8).write(to: tmp.appendingPathComponent("decision.json"))

        let desc = try QWModelDescriptor.decode(configURL: cfgURL)
        XCTAssertEqual(desc.family, .ministral3)
        XCTAssertEqual(desc.role, .decisionEncoder)
        XCTAssertTrue(desc.capabilities.contains(.decision))
        XCTAssertEqual(desc.maxPositionEmbeddings, 262_144)
        XCTAssertEqual(desc.effectiveDecisionContextLength, 131_072)
        XCTAssertEqual(desc.queryPosScaling, QueryPosScalingConfig(beta: 0.1, originalMaxPosition: 16_384))
        XCTAssertTrue(desc.geometryDigestV3.contains("qscale="))

        let dc = try XCTUnwrap(desc.decisionConfig)
        XCTAssertEqual(dc.topology, .packedSharedStateIsolated(maxQuestions: 512))
        XCTAssertEqual(dc.inlineTemperatures["choice"], 1.02)
        let caps = dc.capabilities(maxContextLength: desc.effectiveDecisionContextLength, hasVision: false)
        XCTAssertEqual(caps.supportedKinds, ["noul", "choice", "score"])
        XCTAssertTrue(caps.supportsIsolatedPacking)
        XCTAssertTrue(caps.supportsCoupledPacking)
        XCTAssertFalse(caps.hasVision)
        XCTAssertFalse(caps.hasStatePointer)
        XCTAssertFalse(caps.hasGridReadout)
        XCTAssertEqual(caps.maxInputTokens, 131_072)
        XCTAssertEqual(caps.maxOptionsByKind["choice"], 4)
        XCTAssertEqual(caps.maxOptionsByKind["score"], 3)
        XCTAssertEqual(caps.maxOptionsByKind["noul"], 2)

        // Pin Python emit_pack_identity.py == Swift geometryDigestV2Hex for ministral3.
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let script = repoRoot.appendingPathComponent("Scripts/oracle/emit_pack_identity.py")
        if fm.fileExists(atPath: script.path) {
            let outURL = tmp.appendingPathComponent("id.json")
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
            proc.arguments = [script.path, cfgURL.path, outURL.path]
            proc.standardOutput = Pipe()
            proc.standardError = Pipe()
            try proc.run()
            proc.waitUntilExit()
            XCTAssertEqual(proc.terminationStatus, 0)
            let obj = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: outURL)) as? [String: Any])
            XCTAssertEqual(obj["_canonical_string"] as? String, desc.geometryDigestV2)
            XCTAssertEqual(obj["geometry_digest"] as? String, desc.geometryDigestV2Hex)
            XCTAssertEqual(obj["model_id"] as? String, "ministral3")
        }
    }

    func testGPUTurnArbitratorYieldsSidecarToWaitingPrimaryDeterministically() async {
        let arb = QWGPUTurnArbitrator()
        let events = EventBox()
        let primaryWaiting = DispatchSemaphore(value: 0)
        let primaryDone = DispatchSemaphore(value: 0)

        DispatchQueue.global(qos: .userInitiated).async {
            primaryWaiting.wait()
            arb.withPrimaryStepSync {
                // Primary runs one step cleanly between sidecar CB1 and CB2.
            }
            primaryDone.signal()
        }

        await arb.runHighPrioritySidecar {
            await events.append("sidecar-cb1")
            primaryWaiting.signal()
            let deadline = ContinuousClock.now + .seconds(5)
            while arb.waiterCounts.primaries < 1 && ContinuousClock.now < deadline {
                try? await Task.sleep(for: .milliseconds(1))
            }
            await arb.yieldSidecarToWaitingPrimary()
            await events.append("sidecar-cb2")
        }

        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            DispatchQueue.global().async {
                primaryDone.wait()
                cont.resume()
            }
        }
        await events.append("primary-done")
        let log = await events.snapshot()
        XCTAssertEqual(log, ["sidecar-cb1", "sidecar-cb2", "primary-done"])
        XCTAssertEqual(arb.activePrimarySteps, 0)
        XCTAssertEqual(arb.waiterCounts.sidecars, 0)
        XCTAssertEqual(arb.waiterCounts.primaries, 0)
    }

    func testGPUTurnArbitratorPrimaryResidentTracksLoadLifecycleAndActiveSteps() {
        let arb = QWGPUTurnArbitrator()
        XCTAssertFalse(arb.isPrimaryResident)
        arb.setPrimaryResident(true)
        XCTAssertTrue(arb.isPrimaryResident)
        arb.setPrimaryResident(false)
        XCTAssertFalse(arb.isPrimaryResident)
        arb.withPrimaryStepSync {
            XCTAssertTrue(arb.isPrimaryResident)
        }
        XCTAssertFalse(arb.isPrimaryResident)
    }

    func testArbitratorBackgroundParksDuringPrimaryRequestAndResumesOnEnd() async throws {
        let arb = QWGPUTurnArbitrator(backgroundIdleGraceNs: 0)
        arb.beginPrimaryRequest()
        XCTAssertFalse(arb.tryAcquireBackgroundSidecarTurn())

        let bgAcquired = EventBox()
        let bgTask = Task {
            try await arb.waitForBackgroundIdle()
            if arb.tryAcquireBackgroundSidecarTurn() {
                await bgAcquired.append("acquired")
                arb.releaseSidecarTurn()
            }
        }

        await Task.yield()
        for _ in 0..<4 {
            arb.withPrimaryStepSync {}
        }
        XCTAssertEqual(arb.totalPreemptionsServed, 0)
        let duringPrimary = await bgAcquired.snapshot()
        XCTAssertTrue(duringPrimary.isEmpty)

        arb.endPrimaryRequest()
        try await bgTask.value
        let afterPrimary = await bgAcquired.snapshot()
        XCTAssertEqual(afterPrimary, ["acquired"])
        XCTAssertEqual(arb.totalPreemptionsServed, 0)
    }

    func testArbitratorBackgroundWaitCancelsCleanly() async {
        let arb = QWGPUTurnArbitrator(backgroundIdleGraceNs: 0)
        arb.beginPrimaryRequest()
        let cancelled = EventBox()
        let bgTask = Task {
            do {
                try await arb.waitForBackgroundIdle()
                await cancelled.append("unexpected")
            } catch is CancellationError {
                await cancelled.append("cancelled")
            } catch {
                await cancelled.append("other")
            }
        }
        await Task.yield()
        bgTask.cancel()
        await bgTask.value
        let log = await cancelled.snapshot()
        XCTAssertEqual(log, ["cancelled"])
        arb.endPrimaryRequest()
    }

    func testArbitratorForegroundSidecarPreemptsBackground() async throws {
        let arb = QWGPUTurnArbitrator(backgroundIdleGraceNs: 0)
        XCTAssertTrue(arb.tryAcquireBackgroundSidecarTurn())
        let order = EventBox()
        let fgDone = EventBox()

        let fgTask = Task {
            await arb.runHighPrioritySidecar {
                await order.append("fg")
                await fgDone.append("done")
            }
        }
        await Task.yield()
        let deadline = ContinuousClock.now + .seconds(5)
        while arb.waiterCounts.sidecars < 1 && ContinuousClock.now < deadline {
            try? await Task.sleep(for: .milliseconds(1))
        }
        XCTAssertEqual(arb.waiterCounts.sidecars, 1)
        XCTAssertFalse(arb.tryAcquireBackgroundSidecarTurn())

        arb.releaseSidecarTurn()
        await fgTask.value
        let events = await order.snapshot()
        XCTAssertEqual(events, ["fg"])
        XCTAssertEqual(arb.waiterCounts.sidecars, 0)
    }
}

private extension QWModelDescriptor {
    func withDecisionConfig(_ updated: QWDecisionModelConfig?) -> QWModelDescriptor {
        var nextCaps = capabilities
        if updated != nil { nextCaps.insert(.decision) } else { nextCaps.remove(.decision) }
        return QWModelDescriptor(
            family: family, modelType: modelType, capabilities: nextCaps,
            hidden: hidden, vocab: vocab, denseIntermediate: denseIntermediate,
            numLayers: numLayers, layerTypes: layerTypes, fullAttentionInterval: fullAttentionInterval,
            rmsEps: rmsEps, maxPositionEmbeddings: maxPositionEmbeddings,
            qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
            attnOutputGate: attnOutputGate, partialRotaryFactor: partialRotaryFactor, ropeTheta: ropeTheta,
            indexerHeads: indexerHeads, indexerKvHeads: indexerKvHeads, indexerHeadDim: indexerHeadDim,
            indexerBudget: indexerBudget, indexerCompressRatio: indexerCompressRatio,
            numExperts: numExperts, expertsPerTok: expertsPerTok, moeIntermediate: moeIntermediate,
            sharedExpertIntermediate: sharedExpertIntermediate, expertGateType: expertGateType,
            hcCount: hcCount, hcLowrank: hcLowrank,
            gdnQKHeads: gdnQKHeads, gdnVHeads: gdnVHeads, gdnHeadDim: gdnHeadDim,
            gdnQKVChannels: gdnQKVChannels, gdnZChannels: gdnZChannels, gdnConvKernel: gdnConvKernel,
            pleLayerIds: pleLayerIds, pleEmbedDim: pleEmbedDim, pleConvKernel: pleConvKernel,
            ngramSize: ngramSize, headsPerNgram: headsPerNgram, ngramVocabSizeBase: ngramVocabSizeBase,
            makeNgramVocabDivisibleBy: makeNgramVocabDivisibleBy, splitNgramParts: splitNgramParts,
            mtpLayers: mtpLayers, mtpUseDedicatedEmbeddings: mtpUseDedicatedEmbeddings, eosTokenId: eosTokenId,
            mropeSection: mropeSection,
            visDepth: visDepth, visHidden: visHidden, visHeads: visHeads,
            visIntermediate: visIntermediate, visPatch: visPatch, visTemporal: visTemporal,
            visMerge: visMerge, visPosEmbeds: visPosEmbeds, visOut: visOut,
            imageTokenId: imageTokenId, videoTokenId: videoTokenId,
            visionStartTokenId: visionStartTokenId, visionEndTokenId: visionEndTokenId,
            hasQKNorm: hasQKNorm, hasQKVBias: hasQKVBias, hasAttnOutputBias: hasAttnOutputBias,
            usesPlusOneRMSNorm: usesPlusOneRMSNorm,
            quantization: quantization, hasMropeSection: hasMropeSection,
            tieWordEmbeddings: tieWordEmbeddings, normTopKProb: normTopKProb,
            eosTokenIds: eosTokenIds, envelopeModelType: envelopeModelType,
            loopSettings: loopSettings, mhcConfig: mhcConfig,
            firstKDenseReplace: firstKDenseReplace, mlpOnlyLayers: mlpOnlyLayers,
            decoderSparseStep: decoderSparseStep, moeLayerFreq: moeLayerFreq,
            routedScalingFactor: routedScalingFactor, swigluLimit: swigluLimit,
            topkMethod: topkMethod, residentExpertsPerLayer: residentExpertsPerLayer,
            sharedExpertHasGate: sharedExpertHasGate,
            mlaUseNoPE: mlaUseNoPE, kvLoraRank: kvLoraRank, qLoraRank: qLoraRank,
            qkNopeHeadDim: qkNopeHeadDim, qkRopeHeadDim: qkRopeHeadDim, vHeadDim: vHeadDim,
            indexKPoolCompress: indexKPoolCompress, indexKPoolAlwaysSelectTail: indexKPoolAlwaysSelectTail,
            indexShareForMTP: indexShareForMTP, indexerRopeInterleave: indexerRopeInterleave,
            gdnVectorDecay: gdnVectorDecay, gdnLowRankDim: gdnLowRankDim,
            gdnGateLowerBound: gdnGateLowerBound, gdnSeparateConv: gdnSeparateConv,
            hcaConfig: hcaConfig, hybridMLAConfig: hybridMLAConfig,
            blockSparseGQAConfig: blockSparseGQAConfig,
            yarnRopeConfig: yarnRopeConfig, ropeScaling: ropeScaling,
            slidingWindow: slidingWindow, layerSlidingWindows: layerSlidingWindows,
            activationKind: activationKind, moeLatentSize: moeLatentSize,
            latentMoeUseNorm: latentMoeUseNorm,
            moeSplitFeatureRouting: moeSplitFeatureRouting,
            moeRouterEnableExpertBias: moeRouterEnableExpertBias,
            routedScalingFactorLearnable: routedScalingFactorLearnable,
            multimaxHead: multimaxHead, mtpSharedLastLayer: mtpSharedLastLayer,
            inkling2Config: inkling2Config, dsparkConfig: dsparkConfig,
            mlaConfig: mlaConfig, kdaConfig: kdaConfig, attentionSinkRelConfig: attentionSinkRelConfig,
            moeRoutingConfig: moeRoutingConfig, swigluClampConfig: swigluClampConfig,
            mtpConfig: mtpConfig, visionTowerConfig: visionTowerConfig,
            ropeInterleave: ropeInterleave, role: role,
            shortConvConfig: shortConvConfig, normKind: normKind,
            useSandwichNorm: useSandwichNorm, perKindRoPEConfig: perKindRoPEConfig,
            attnGateMode: attnGateMode, decisionConfig: updated,
            gatedNormConfig: gatedNormConfig, gdnGatingConfig: gdnGatingConfig,
            finalLogitSoftcapping: finalLogitSoftcapping, v2DigestHeadDim: v2DigestHeadDim
        )
    }
}

private actor EventBox {
    private var log: [String] = []
    func append(_ s: String) { log.append(s) }
    func snapshot() -> [String] { log }
}
