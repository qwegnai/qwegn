// QWDriverDeepeningTests.swift — Unit tests for deepened Driver components and data-driven registry.
import XCTest
import Metal
@testable import QWEngine
import QWCore
import QWHAL
import QWMTP

final class QWDriverDeepeningTests: XCTestCase {
    private static func makeDescriptor(
        family: QWModelDescriptor.Family,
        modelType: String,
        numExperts: Int? = nil,
        expertsPerTok: Int? = nil,
        residentExperts: Int? = nil,
        mlaUseNoPE: Bool = false,
        indexerHeadDim: Int? = nil,
        indexerCompressRatio: Int? = nil,
        hybridMLAConfig: QWModelDescriptor.HybridMLAConfig? = nil
    ) -> QWModelDescriptor {
        let isMoE = (numExperts ?? 0) > 0
        return QWModelDescriptor(
            family: family, modelType: modelType, capabilities: [],
            hidden: 2048, vocab: 32768, denseIntermediate: isMoE ? nil : 6144,
            numLayers: 4,
            layerTypes: ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            fullAttentionInterval: 4, rmsEps: 1e-6, maxPositionEmbeddings: 131072,
            qHeads: 16, kvHeads: 4, headDim: 128, attnOutputGate: true,
            partialRotaryFactor: 0.25, ropeTheta: 1e6,
            indexerHeads: indexerHeadDim != nil ? 32 : nil,
            indexerKvHeads: indexerHeadDim != nil ? 1 : nil,
            indexerHeadDim: indexerHeadDim,
            indexerBudget: indexerHeadDim != nil ? 2048 : nil,
            indexerCompressRatio: indexerCompressRatio,
            numExperts: numExperts, expertsPerTok: expertsPerTok,
            moeIntermediate: isMoE ? 512 : nil,
            sharedExpertIntermediate: isMoE ? 512 : nil,
            expertGateType: isMoE ? "sigmoid" : nil,
            hcCount: nil, hcLowrank: nil,
            gdnQKHeads: 16, gdnVHeads: 32, gdnHeadDim: 64,
            gdnQKVChannels: 6144, gdnZChannels: 2048, gdnConvKernel: 4,
            pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil,
            ngramSize: nil, headsPerNgram: nil, ngramVocabSizeBase: nil,
            makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
            mtpLayers: 1, mtpUseDedicatedEmbeddings: false, eosTokenId: 2,
            residentExpertsPerLayer: residentExperts,
            mlaUseNoPE: mlaUseNoPE, kvLoraRank: mlaUseNoPE ? 512 : nil, qLoraRank: mlaUseNoPE ? 1024 : nil,
            hybridMLAConfig: hybridMLAConfig
        )
    }

    func testModuleRegistryAndHybridTraitsAreDrivenByFamilyRegistry() throws {
        XCTAssertEqual(Set(QWModuleRegistry.supportedFamilies), Set(QWModelDescriptor.Family.allCases))
        for family in QWModuleRegistry.supportedFamilies {
            XCTAssertNotNil(QWModuleRegistry.familySpec(for: family), family.rawValue)
            XCTAssertEqual(QWModuleRegistry.capabilities(for: family),
                           QWModuleRegistry.moduleType(for: family)?.capabilities ?? [])
            let expectedModule: any QWInferenceModule.Type = DenseModule.self
            XCTAssertEqual(ObjectIdentifier(try XCTUnwrap(QWModuleRegistry.moduleType(for: family))),
                           ObjectIdentifier(expectedModule), family.rawValue)
        }
        for modelType in ["qwen3_5_moe", "glm5_next", "ernie5_5_moe", "maxwell_moe"] {
            let fam = try XCTUnwrap(QWModuleRegistry.family(forPackModelId: modelType))
            let mod = try XCTUnwrap(QWModuleRegistry.moduleType(for: fam))
            XCTAssertEqual(ObjectIdentifier(mod), ObjectIdentifier(DenseModule.self), modelType)
            let moeDesc = Self.makeDescriptor(
                family: fam, modelType: modelType,
                numExperts: 32, expertsPerTok: 4, residentExperts: 32)
            XCTAssertTrue(QWModelCapabilities.resolve(descriptor: moeDesc).contains(.expertStreaming), modelType)
        }
        let loopDesc = Self.makeDescriptor(
            family: .senseNovaLoop, modelType: "sensenova_loop",
            numExperts: nil, expertsPerTok: nil, residentExperts: nil)
        XCTAssertFalse(QWModelCapabilities.resolve(descriptor: loopDesc).contains(.expertStreaming))
        XCTAssertFalse(DenseModule.capabilities.contains(.expertStreaming))
        XCTAssertEqual(QWModuleRegistry.family(forPackModelId: "qwen3_moe"), .qwen3MoE)
        XCTAssertEqual(QWModuleRegistry.family(forPackModelId: "sensenova_loop"), .senseNovaLoop)
    }

    func testScratchArenaBuilderConsistencyAcrossPrefillAndMoEPlans() {
        let moeDesc = Self.makeDescriptor(
            family: .qwen38MoE, modelType: "qwen3_5_moe",
            numExperts: 64, expertsPerTok: 8, residentExperts: 64)
        let moeGeo = QWModelGeometry(descriptor: moeDesc)

        let aliased = QWScratchArenaBuilder.prefillBytesPerToken(
            geometry: moeGeo, maxPrefillChunk: 512, useGroupedNAX: true, aliasBranches: true)
        let unaliased = QWScratchArenaBuilder.prefillBytesPerToken(
            geometry: moeGeo, maxPrefillChunk: 512, useGroupedNAX: true, aliasBranches: false)
        let breakdown = QWScratchArenaBuilder.prefillTransientBreakdown(
            geometry: moeGeo, maxPrefillChunk: 512, useGroupedNAX: true)
        XCTAssertEqual(aliased, breakdown.persistent + max(breakdown.attnTransient, breakdown.mlpTransient))
        XCTAssertEqual(unaliased, breakdown.persistent + breakdown.attnTransient + breakdown.mlpTransient)

        let decodePlan = QWScratchArenaBuilder.MoEScratchPlan(
            rows: 1, geometry: moeGeo, useGroupedNAX: true)
        XCTAssertFalse(decodePlan.isPrefill)
        XCTAssertEqual(decodePlan.allocationBytes,
                       QWEngineDriver.moeScratchAllocationBytes(rows: 1, geometry: moeGeo, useGroupedNAX: true))

        let prefillPlan = QWScratchArenaBuilder.MoEScratchPlan(
            rows: 256, geometry: moeGeo, useGroupedNAX: true)
        XCTAssertEqual(prefillPlan.allocationBytes,
                       QWEngineDriver.moeScratchAllocationBytes(rows: 256, geometry: moeGeo, useGroupedNAX: true))

        let nopeDesc = Self.makeDescriptor(
            family: .glm5Next, modelType: "glm5_next",
            numExperts: 32, expertsPerTok: 4, residentExperts: 32,
            mlaUseNoPE: true, indexerHeadDim: 128, indexerCompressRatio: 4)
        let nopeGeo = QWModelGeometry(descriptor: nopeDesc)
        let expectNoPE = (QWDeviceCaps.current?.isMetal4TensorCapable == true)
            ? (2 * ((66 + 3) / 4)) : (2 * ((128 * 2) / 4))
        XCTAssertEqual(QWScratchArenaBuilder.mlaPerTokenBytes(geometry: nopeGeo, activeAttnLayers: 2), expectNoPE)

        let hybridCfg = QWModelDescriptor.HybridMLAConfig(
            qHeads: 16, qLoraRank: 1024, kvLoraRank: 512,
            qkNopeHeadDim: 128, qkRopeHeadDim: 64, vHeadDim: 128, slidingWindow: 128)
        let dsaDesc = Self.makeDescriptor(
            family: .ernie55MoE, modelType: "ernie5_5_moe",
            numExperts: 32, expertsPerTok: 4, residentExperts: 32,
            mlaUseNoPE: false, indexerHeadDim: 128, indexerCompressRatio: 128,
            hybridMLAConfig: hybridCfg)
        let dsaGeo = QWModelGeometry(descriptor: dsaDesc)
        XCTAssertEqual(QWScratchArenaBuilder.mlaPerTokenBytes(geometry: dsaGeo, activeAttnLayers: 2),
                       2 * ((128 + 64) * 2))

        // Explicit --mzf-mode off prices FP16 sidecars even on Apple10 NAX hosts.
        let nopeOff = QWScratchArenaBuilder.mlaPerTokenBytes(
            geometry: nopeGeo, activeAttnLayers: 2, mzfMode: .off)
        XCTAssertEqual(nopeOff, 2 * ((128 * 2) / 4))
        let caps = QWDeviceCaps.current
        let nopeAuto = QWScratchArenaBuilder.mlaPerTokenBytes(
            geometry: nopeGeo, activeAttnLayers: 2, mzfMode: .auto)
        if caps?.isMetal4TensorCapable == true {
            XCTAssertLessThan(nopeAuto, nopeOff)
        } else {
            XCTAssertEqual(nopeAuto, nopeOff)
        }
        let nopeFull = QWScratchArenaBuilder.mlaPerTokenBytes(
            geometry: nopeGeo, activeAttnLayers: 2, mzfMode: .full)
        let expectExplicitFull = (caps?.isMetal4TensorCapable == true || caps?.supportsSimdgroupMMA == true)
            ? (2 * ((66 + 3) / 4)) : nopeOff
        XCTAssertEqual(nopeFull, expectExplicitFull)
    }

    func testAdmissionManagerAndSpeculativeCoordinatorLifecycle() throws {
        let admission = QWSessionAdmissionManager()
        let executed = try admission.withFlight {
            XCTAssertThrowsError(try admission.withFlight { 1 }) { err in
                guard case QWEngineDriverError.busy = err else {
                    XCTFail("expected busy, got \(err)")
                    return
                }
            }
            return 42
        }
        XCTAssertEqual(executed, 42)
        XCTAssertTrue(admission.flight.try())
        admission.flight.unlock()

        admission.recordCommandBufferError(for: nil)
        admission.recordCommandBufferError(for: nil)
        XCTAssertEqual(admission.commandBufferErrors, 2)

        let permit = try admission.acquireRequest()
        try admission.requestGate.validate(permit)
        admission.releaseRequest(permit)

        let coord = QWSpeculativeSessionCoordinator()
        coord.mtpDraftProposals = 5
        coord.mtpDraftAccepted = 3
        XCTAssertEqual(coord.mtpDraftProposals, 5)
        XCTAssertEqual(coord.mtpDraftAccepted, 3)

        coord.beginRoundPreparation(collectAdaptiveEntropy: true)
        XCTAssertEqual(coord.pendingMTPAdaptiveEntropy, [])
        coord.lastRoundUsedPLD = true
        coord.lastDraftedPairs = 4
        coord.verifiedInputs = [1, 2, 3]
        coord.finishCommit(profile: nil)
        XCTAssertFalse(coord.lastRoundUsedPLD)
        XCTAssertEqual(coord.lastDraftedPairs, 0)
        XCTAssertTrue(coord.verifiedInputs.isEmpty)
        XCTAssertNil(coord.pendingMTPAdaptiveEntropy)

        let frame = QWCommandFrame()
        frame.decodeTel.coldStaged = 9
        frame.resetColdTelemetry()
        XCTAssertEqual(frame.decodeTel.coldStaged, 0)
        frame.abortIncomplete(admission: admission, session: nil, clearPrefillProfiler: true)
        XCTAssertNil(frame.activeCB)
        XCTAssertNil(frame.activeEnc)
        XCTAssertNil(frame.stepCBs)
    }

    func testMZFMemoryManifestCacheArtifactAndWideResidualSizing() throws {
        // Legacy CacheArtifact JSON without mzfPolar must decode cleanly with mzfPolar == nil.
        let legacyJSON = """
        {
          "modelName": "Qwen4-35B", "geometryDigest": "abc123", "kvMode": "q4",
          "lsaMode": "auto", "tokenCount": 8192, "cacheFileName": "p.qwcache",
          "cacheFileBytes": 1048576, "createdAtEpochSec": 1700000000
        }
        """.data(using: .utf8)!
        let legacy = try JSONDecoder().decode(QWMemoryManifest.CacheArtifact.self, from: legacyJSON)
        XCTAssertNil(legacy.mzfPolar)

        for polarFlag in [true, false] {
            let art = QWMemoryManifest.CacheArtifact(
                modelName: "Qwen4-35B", geometryDigest: "abc123", kvMode: "q4",
                lsaMode: "auto", mzfPolar: polarFlag, tokenCount: 8192,
                cacheFileName: "p.qwcache", cacheFileBytes: 1048576
            )
            let roundTrip = try JSONDecoder().decode(
                QWMemoryManifest.CacheArtifact.self, from: JSONEncoder().encode(art)
            )
            XCTAssertEqual(roundTrip.mzfPolar, polarFlag)
        }

        // WideResidual context-memory estimation must price Polar 66 B/tok vs FP16 256 B/tok.
        let wrJSON = """
        {
          "model_type": "mistral_large5", "hidden_size": 3072, "vocab_size": 262144,
          "num_hidden_layers": 4,
          "layer_types": ["linear_attention", "linear_attention", "indexed_attention", "linear_attention"],
          "num_attention_heads": 16, "num_key_value_heads": 1, "head_dim": 256,
          "rms_norm_eps": 1e-5, "max_position_embeddings": 1048576, "eos_token_id": 2,
          "hidden_act": "clamped_relu2", "squared_relu_tanh_clamp_scale": 16.0,
          "num_residual_streams": 3, "wide_residual_max_forget": 0.1,
          "ffn_layer_types": ["dense", "moe", "moe", "none"], "shortcut_moe_pos1": true,
          "linear_num_key_heads": 24, "linear_num_value_heads": 24,
          "linear_key_head_dim": 128, "linear_value_head_dim": 64,
          "linear_conv_kernel_dim": 4, "linear_num_householder": 3,
          "index_topk": 2048, "index_n_heads": 4, "index_head_dim": 128, "nope": "nope",
          "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 768,
          "shared_expert_intermediate_size": 2048, "routed_scaling_factor": 3.16,
          "router_bias_space": "score", "moe_latent_size": 768, "latent_moe_use_norm": true,
          "mtp": {"num_hidden_layers": 1, "depth": 3, "norm_strategy": "split", "shortcut_moe": true, "layer_types": ["indexed_attention"]}
        }
        """.data(using: .utf8)!
        let wrDesc = try QWModelDescriptor.decode(configJSON: wrJSON)
        let estAuto = QWEngineDriver.estimateDriverContextMemory(
            descriptor: wrDesc, contextTokens: 65_536, kvMode: .q4,
            physicalMemoryBytes: 128 << 30, mzfMode: .auto)
        let estPolar = QWEngineDriver.estimateDriverContextMemory(
            descriptor: wrDesc, contextTokens: 65_536, kvMode: .q4,
            physicalMemoryBytes: 128 << 30, mzfMode: .polarNAX)
        let estOff = QWEngineDriver.estimateDriverContextMemory(
            descriptor: wrDesc, contextTokens: 65_536, kvMode: .q4,
            physicalMemoryBytes: 128 << 30, mzfMode: .off)
        XCTAssertLessThan(estPolar.requiredBytes, estOff.requiredBytes)
        XCTAssertLessThan(estPolar.kvBytes, estOff.kvBytes)
        XCTAssertEqual(estOff.kvBytes - estPolar.kvBytes, 65_536 * (256 - 66))
        if QWDeviceCaps.current?.isMetal4TensorCapable == true {
            XCTAssertEqual(estAuto.kvBytes, estPolar.kvBytes)
        } else {
            XCTAssertEqual(estAuto.kvBytes, estOff.kvBytes)
        }

        let glimmerJSON = """
        {
          "architectures": ["MuseGlimmerForCausalLM"], "model_type": "muse_glimmer",
          "vocab_size": 151936, "hidden_size": 2048, "intermediate_size": 6144,
          "num_hidden_layers": 6, "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128,
          "layer_types": ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "sliding_attention", "full_attention"],
          "sliding_window": 4096, "max_position_embeddings": 1048576, "rms_norm_eps": 1e-6, "eos_token_id": 2
        }
        """.data(using: .utf8)!
        let glDesc = try QWModelDescriptor.decode(configJSON: glimmerJSON)
        let lsaAuto = QWLSAConfig(mode: .auto, mzfMode: .auto)
        let lsaOff = QWLSAConfig(mode: .auto, mzfMode: .off)
        let glPolar = QWEngine.estimateContextMemory(
            descriptor: glDesc, contextTokens: 65_536, kvMode: .q4,
            physicalMemoryBytes: 128 << 30, lsaConfig: lsaAuto, mzfMode: .polarNAX)
        let glFp16 = QWEngine.estimateContextMemory(
            descriptor: glDesc, contextTokens: 65_536, kvMode: .q4,
            physicalMemoryBytes: 128 << 30, lsaConfig: lsaOff, mzfMode: .off)
        if QWDeviceCaps.current?.supportsSimdgroupMMA == true {
            XCTAssertLessThan(glPolar.kvBytes, glFp16.kvBytes, "LSA Polar-LM4 sidecar savings must reflect in QWEngine.estimateContextMemory")
            XCTAssertLessThan(glPolar.requiredBytes, glFp16.requiredBytes)
        }
    }
}
