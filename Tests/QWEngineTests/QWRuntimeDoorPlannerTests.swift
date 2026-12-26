import XCTest
import QWAlloc
import QWAttn
import QWCore
import QWHAL
import QWKV
import QWMTP
import QWQuant
@testable import QWEngine

final class QWRuntimeDoorPlannerTests: XCTestCase {
    private static let naxCaps = QWDeviceCaps(
        name: "Apple M5 Max",
        familyApple7: true,
        familyApple8: true,
        familyApple9: true,
        familyApple10: true,
        familyApple11: false,
        unifiedMemory: true,
        maxWorkingSetBytes: 96 << 30,
        maxBufferLength: 64 << 30,
        gpuCores: 40,
        threadsPerTG: 1024,
        measuredReadBWBps: nil,
        measuredL2BWBps: nil,
        isSimulated: true
    )

    private func makeMLAMoEGeometry(
        mlaConfig: QWModelDescriptor.MLAConfig? = QWModelDescriptor.MLAConfig(
            qHeads: 16,
            qProjection: .factored(rank: 1536),
            kvLoraRank: 512,
            qkNopeHeadDim: 128,
            qkRopeHeadDim: 64,
            vHeadDim: 128,
            sparsity: .dsa(slidingWindow: 0),
            outputGateMode: .none
        )
    ) -> QWModelGeometry {
        let desc = QWModelDescriptor(
            family: .glm5Next,
            modelType: "glm5_next",
            capabilities: [.moe],
            hidden: 2048,
            vocab: 32768,
            denseIntermediate: nil,
            numLayers: 4,
            layerTypes: Array(repeating: "full_attention", count: 4),
            fullAttentionInterval: 1,
            rmsEps: 1e-6,
            maxPositionEmbeddings: 131072,
            qHeads: 16,
            kvHeads: 16,
            headDim: 192,
            attnOutputGate: false,
            partialRotaryFactor: 1.0,
            ropeTheta: 1e6,
            indexerHeads: 32,
            indexerKvHeads: 1,
            indexerHeadDim: 128,
            indexerBudget: 2048,
            indexerCompressRatio: 4,
            numExperts: 32,
            expertsPerTok: 4,
            moeIntermediate: 1024,
            sharedExpertIntermediate: nil,
            expertGateType: "sigmoid",
            hcCount: nil,
            hcLowrank: nil,
            gdnQKHeads: 0,
            gdnVHeads: 0,
            gdnHeadDim: 0,
            gdnQKVChannels: 0,
            gdnZChannels: 0,
            gdnConvKernel: 0,
            pleLayerIds: nil,
            pleEmbedDim: nil,
            pleConvKernel: nil,
            ngramSize: nil,
            headsPerNgram: nil,
            ngramVocabSizeBase: nil,
            makeNgramVocabDivisibleBy: nil,
            splitNgramParts: nil,
            mtpLayers: 0,
            mtpUseDedicatedEmbeddings: false,
            eosTokenId: 2,
            mlaConfig: mlaConfig
        )
        return QWModelGeometry(descriptor: desc)
    }

    private func makeHybridGDNGeometry(numExperts: Int? = nil) -> QWModelGeometry {
        let desc = QWModelDescriptor(
            family: numExperts != nil ? .qwen4MoE : .qwen38Dense,
            modelType: numExperts != nil ? "qwen4_moe" : "qwen3_5",
            capabilities: numExperts != nil ? [.moe] : [],
            hidden: 2048,
            vocab: 32768,
            denseIntermediate: numExperts == nil ? 6144 : nil,
            numLayers: 4,
            layerTypes: ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            fullAttentionInterval: 4,
            rmsEps: 1e-6,
            maxPositionEmbeddings: 131072,
            qHeads: 16,
            kvHeads: 4,
            headDim: 128,
            attnOutputGate: false,
            partialRotaryFactor: 0.25,
            ropeTheta: 1e6,
            indexerHeads: nil,
            indexerKvHeads: nil,
            indexerHeadDim: nil,
            indexerBudget: nil,
            indexerCompressRatio: nil,
            numExperts: numExperts,
            expertsPerTok: numExperts != nil ? 8 : nil,
            moeIntermediate: numExperts != nil ? 512 : nil,
            sharedExpertIntermediate: numExperts != nil ? 512 : nil,
            expertGateType: nil,
            hcCount: numExperts != nil ? 4 : nil,
            hcLowrank: numExperts != nil ? 256 : nil,
            gdnQKHeads: 16,
            gdnVHeads: 32,
            gdnHeadDim: 64,
            gdnQKVChannels: 6144,
            gdnZChannels: 2048,
            gdnConvKernel: 4,
            pleLayerIds: nil,
            pleEmbedDim: nil,
            pleConvKernel: nil,
            ngramSize: nil,
            headsPerNgram: nil,
            ngramVocabSizeBase: nil,
            makeNgramVocabDivisibleBy: nil,
            splitNgramParts: nil,
            mtpLayers: 0,
            mtpUseDedicatedEmbeddings: false,
            eosTokenId: 2,
            gdnGatingConfig: QWModelDescriptor.GDNGatingConfig(outputNormAct: .sigmoid, outputGateScale: 2.0)
        )
        return QWModelGeometry(descriptor: desc)
    }

    func testPlanStandardPrunesUnusedParadigmsOnPureMLAMoE() {
        let geometry = makeMLAMoEGeometry()
        let profile = QWRuntimeDoorPlanner.ActiveQuantProfile(
            containerKinds: [.nativeAffine(bits: 4, group: 32), .incumbentHQ4G32],
            headKind: .q4g(isIncumbent: false, isAQ4: true, bits: 4, group: 32, isSHVQ: false),
            hasFPQuant: false,
            hasSub2SHVQ: false,
            hasDenseLayers: false,
            hasMoELayers: true,
            hasSharedExpert: false,
            hasColdExperts: false,
            isOnlineQuantized: false
        )
        let specs = QWRuntimeDoorPlanner.planStandard(
            geometry: geometry,
            halCaps: Self.naxCaps,
            kvMode: .q4,
            weightFormat: .hqBlock(bits: 4, groupSize: 32),
            profile: profile,
            hasLSA: false,
            mtpDrafts: 0,
            hasDSpark: false,
            hasEcho: false,
            dflashSpecs: [],
            swigluClamps: [],
            gdnNormSigmoid: nil,
            gdnGateScale: nil
        )
        let names = Set(specs.map(\.name))
        XCTAssertLessThan(names.count, 320, "expected substantial pruning below 730 doors")
        XCTAssertFalse(names.contains { QWRuntimeDoorPlanner.hasKernelPrefix($0, "gdn_") })
        XCTAssertFalse(names.contains { QWRuntimeDoorPlanner.hasKernelPrefix($0, "hca_") })
        XCTAssertFalse(names.contains { QWRuntimeDoorPlanner.hasKernelPrefix($0, "mbsa_") })
        XCTAssertFalse(names.contains { QWRuntimeDoorPlanner.hasKernelPrefix($0, "ink2_") })
        XCTAssertFalse(names.contains { QWRuntimeDoorPlanner.hasKernelPrefix($0, "decision_") })
        XCTAssertFalse(names.contains { QWRuntimeDoorPlanner.hasKernelPrefix($0, "dflash_") || QWRuntimeDoorPlanner.hasKernelPrefix($0, "dspine_") })
        XCTAssertFalse(names.contains { $0.contains("shvq") || $0.contains("nvfp4") || $0.contains("mxfp8") })
        XCTAssertTrue(names.contains("qwg_mla_dsa_latent_prep"))
        XCTAssertFalse(names.contains("qwg_mla_latent_prep"))

        let headM2 = specs.filter { $0.name == "qwg_head_q4g_m2" }
        XCTAssertEqual(headM2.count, 1)
        XCTAssertEqual(headM2.first?.isAQ4, true)
    }

    func testPlanStandardSpecializesGDNAndExcludesMLAHCAOnHybrid() {
        let geometry = makeHybridGDNGeometry()
        let profile = QWRuntimeDoorPlanner.ActiveQuantProfile(
            containerKinds: [.incumbentHQ4G32],
            headKind: .q4g(isIncumbent: true, isAQ4: false, bits: 4, group: 32, isSHVQ: false),
            hasFPQuant: false,
            hasSub2SHVQ: false,
            hasDenseLayers: true,
            hasMoELayers: false,
            hasSharedExpert: false,
            hasColdExperts: false,
            isOnlineQuantized: false
        )
        let specs = QWRuntimeDoorPlanner.planStandard(
            geometry: geometry,
            halCaps: Self.naxCaps,
            kvMode: .q8,
            weightFormat: .hq4G32,
            profile: profile,
            hasLSA: false,
            mtpDrafts: 0,
            hasDSpark: false,
            hasEcho: false,
            dflashSpecs: [],
            swigluClamps: [],
            gdnNormSigmoid: true,
            gdnGateScale: 2.0
        )
        let names = Set(specs.map(\.name))
        XCTAssertTrue(names.contains("qwg_gdn_recurrent"))
        XCTAssertTrue(names.contains("qwg_attn_decode_q8"))
        XCTAssertFalse(names.contains("qwg_attn_decode_f16"))
        XCTAssertFalse(names.contains { QWRuntimeDoorPlanner.hasKernelPrefix($0, "mla_") })
        XCTAssertFalse(names.contains { QWRuntimeDoorPlanner.hasKernelPrefix($0, "hca_") })
        XCTAssertFalse(names.contains { QWRuntimeDoorPlanner.hasKernelPrefix($0, "ink2_") })

        let rec = specs.first { $0.name == "qwg_gdn_recurrent" }
        XCTAssertEqual(rec?.gdnNormSigmoid, true)
        XCTAssertEqual(rec?.gdnGateScale, 2.0)

        let headM2 = specs.filter { $0.name == "qwg_head_q4g_m2" }
        XCTAssertEqual(headM2.first?.isAQ4, false)
    }

    func testRuntimePlannersScopeToTheirTargetSubsystems() {
        let geometry = makeHybridGDNGeometry()
        let hyperSpecs = QWRuntimeDoorPlanner.planHyperStream(
            geometry: geometry,
            halCaps: Self.naxCaps,
            kvModeSuffix: "_q4",
            pack: nil,
            hasDFlash: false,
            hasMTP: false,
            hasQSACluster: false,
            dflashSpecs: []
        )
        let hyperNames = Set(hyperSpecs.map(\.name))
        XCTAssertTrue(hyperNames.contains("qwg_attn_sparse_gated_nax_q4"))
        XCTAssertFalse(hyperNames.contains("qwg_attn_sparse_gated_nax_f16"))
        XCTAssertFalse(hyperNames.contains { QWRuntimeDoorPlanner.hasKernelPrefix($0, "ink2_") })

        let inkSpecs = QWRuntimeDoorPlanner.planInkling2(
            geometry: geometry,
            halCaps: Self.naxCaps,
            kvMode: .q8,
            isQuantizedQWP: false,
            hasLSA: false,
            hasDSpark: false,
            hasDFlash: false,
            dflashSpecs: []
        )
        let inkNames = Set(inkSpecs.map(\.name))
        XCTAssertTrue(inkNames.contains("qwg_ink2_embed_norm"))
        XCTAssertFalse(inkNames.contains { QWRuntimeDoorPlanner.hasKernelPrefix($0, "ink2_dspark_") })

        let decSpecs = QWRuntimeDoorPlanner.planDecision(
            halCaps: Self.naxCaps,
            hasShortConv: true,
            hasAttn: true,
            activationKind: .gelu,
            isRotated: false
        )
        let decNames = Set(decSpecs.map(\.name))
        XCTAssertTrue(decNames.contains("qwg_shortconv_causal_f16"))
        XCTAssertTrue(decNames.contains("qwg_attn_topology_prefill_f16"))
        XCTAssertTrue(decNames.contains("qwg_vis_gelu_erf_f16"))
        XCTAssertFalse(decNames.contains("qwg_vis_gelu_tanh_f16"))
    }

    func testPlanStandardCoversSwiGLUClampMBSAAndExcludesNAXOnApple7() {
        let apple7Caps = QWDeviceCaps(
            name: "Apple M1 Max",
            familyApple7: true,
            familyApple8: false,
            familyApple9: false,
            familyApple10: false,
            familyApple11: false,
            unifiedMemory: true,
            maxWorkingSetBytes: 16 << 30,
            maxBufferLength: 16 << 30,
            gpuCores: 32,
            threadsPerTG: 1024,
            measuredReadBWBps: nil,
            measuredL2BWBps: nil,
            isSimulated: true
        )
        let clamp = QWSwiGLUClampSpec(limit: 7.0)
        let mbsa = QWModelDescriptor.BlockSparseGQAConfig(
            blockSize: 16, prefixBlocks: 1, localBlocks: 4, remoteBlocks: 2, indexerHeads: 4, indexerHeadDim: 64
        )
        let mbsaDesc = QWModelDescriptor(
            family: .qwen38Dense,
            modelType: "qwen3_5",
            capabilities: [],
            hidden: 2048,
            vocab: 32768,
            denseIntermediate: 6144,
            numLayers: 2,
            layerTypes: ["full_attention", "full_attention"],
            fullAttentionInterval: 1,
            rmsEps: 1e-6,
            maxPositionEmbeddings: 32768,
            qHeads: 16,
            kvHeads: 4,
            headDim: 128,
            attnOutputGate: false,
            partialRotaryFactor: 1.0,
            ropeTheta: 1e6,
            indexerHeads: nil,
            indexerKvHeads: nil,
            indexerHeadDim: nil,
            indexerBudget: nil,
            indexerCompressRatio: nil,
            numExperts: nil,
            expertsPerTok: nil,
            moeIntermediate: nil,
            sharedExpertIntermediate: nil,
            expertGateType: nil,
            hcCount: nil,
            hcLowrank: nil,
            gdnQKHeads: 0,
            gdnVHeads: 0,
            gdnHeadDim: 0,
            gdnQKVChannels: 0,
            gdnZChannels: 0,
            gdnConvKernel: 0,
            pleLayerIds: nil,
            pleEmbedDim: nil,
            pleConvKernel: nil,
            ngramSize: nil,
            headsPerNgram: nil,
            ngramVocabSizeBase: nil,
            makeNgramVocabDivisibleBy: nil,
            splitNgramParts: nil,
            mtpLayers: 2,
            mtpUseDedicatedEmbeddings: false,
            eosTokenId: 2,
            blockSparseGQAConfig: mbsa
        )
        let geometry = QWModelGeometry(descriptor: mbsaDesc)
        let profile = QWRuntimeDoorPlanner.ActiveQuantProfile(
            containerKinds: [.nativeAffine(bits: 4, group: 32), .shvq(bits: 4, group: 32), .incumbentHQ4G32],
            headKind: .q4g(isIncumbent: true, isAQ4: false, bits: 4, group: 32, isSHVQ: false),
            hasFPQuant: false,
            hasSub2SHVQ: false,
            hasDenseLayers: true,
            hasMoELayers: false,
            hasSharedExpert: false,
            hasColdExperts: false,
            isOnlineQuantized: false
        )
        let stdSpecs = QWRuntimeDoorPlanner.planStandard(
            geometry: geometry,
            halCaps: apple7Caps,
            kvMode: .q4,
            weightFormat: .hq4G32,
            profile: profile,
            hasLSA: false,
            mtpDrafts: 4,
            hasDSpark: false,
            hasEcho: false,
            dflashSpecs: [],
            swigluClamps: [clamp],
            gdnNormSigmoid: nil,
            gdnGateScale: nil
        )
        let stdNames = Set(stdSpecs.map(\.name))
        XCTAssertTrue(stdNames.isDisjoint(with: QWNaxKernelRegistry.names))
        XCTAssertTrue(stdNames.contains("qwg_mbsa_index_prep_f16"))
        XCTAssertTrue(stdNames.contains("qwg_mbsa_attn_q4"))
        XCTAssertFalse(stdNames.contains("qwg_mbsa_attn_f16"))

        let clampedHybrid = QWRuntimeDoorPlanner.planStandard(
            geometry: makeHybridGDNGeometry(),
            halCaps: apple7Caps,
            kvMode: .q8,
            weightFormat: .hq4G32,
            profile: profile,
            hasLSA: false,
            mtpDrafts: 4,
            hasDSpark: false,
            hasEcho: false,
            dflashSpecs: [],
            swigluClamps: [clamp],
            gdnNormSigmoid: true,
            gdnGateScale: 2.0
        )
        for name in ["qwm_mlp_gate_up_m2", "qwm_mlp_gate_up_fwht32_m2", "qwm_mlp_gate_up_rp_m4"] {
            for isAQ4 in [false, true] {
                XCTAssertTrue(
                    clampedHybrid.contains(QWHalPipelineSpec(name: name, isAQ4: isAQ4, swigluClamp: clamp)),
                    "missing clamped batched spec \(name) isAQ4=\(isAQ4)"
                )
            }
        }
        XCTAssertTrue(clampedHybrid.contains(QWHalPipelineSpec(name: "qwg_gemm_q4g_sg_swiglu", swigluClamp: clamp)))
        XCTAssertTrue(Set(clampedHybrid.map(\.name)).isDisjoint(with: QWNaxKernelRegistry.names))
    }

    func testPlanInkling2DecisionAndScopedSinkRelCoverApple7AndQuant() throws {
        let apple7Caps = QWDeviceCaps(
            name: "Apple M1 Max",
            familyApple7: true,
            familyApple8: false,
            familyApple9: false,
            familyApple10: false,
            familyApple11: false,
            unifiedMemory: true,
            maxWorkingSetBytes: 16 << 30,
            maxBufferLength: 16 << 30,
            gpuCores: 32,
            threadsPerTG: 1024,
            measuredReadBWBps: nil,
            measuredL2BWBps: nil,
            isSimulated: true
        )
        let inkSpecs = QWRuntimeDoorPlanner.planInkling2(
            geometry: makeHybridGDNGeometry(),
            halCaps: apple7Caps,
            kvMode: .q4,
            isQuantizedQWP: true,
            hasLSA: false,
            hasDSpark: false,
            hasDFlash: false,
            dflashSpecs: []
        )
        let inkNames = Set(inkSpecs.map(\.name))
        XCTAssertTrue(inkNames.isDisjoint(with: QWNaxKernelRegistry.names))
        XCTAssertTrue(inkNames.contains("qwg_gemm_q4g_sg"))
        XCTAssertTrue(inkNames.contains("qwg_gemm_q4g_sg_swiglu"))
        XCTAssertTrue(inkNames.contains("qwg_moe_down_reduce_combine_f32_nofma"))

        let decSpecs = QWRuntimeDoorPlanner.planDecision(
            halCaps: apple7Caps,
            hasShortConv: true,
            hasAttn: true,
            activationKind: .silu,
            isRotated: false,
            containerKinds: [.nativeAffine(bits: 4, group: 64)]
        )
        let decNames = Set(decSpecs.map(\.name))
        XCTAssertTrue(decNames.isDisjoint(with: QWNaxKernelRegistry.names))
        XCTAssertTrue(decNames.contains("qwg_gemv_aq4_g64_dx_h16_t4"))
        XCTAssertTrue(decNames.contains("qwg_gemv_q4g_v4"))

        let hal = try QWHal(geometry: .qwen38_27b)
        _ = try QWAttnSinkRel(hal: hal, kvMode: .q8)
    }

    func testPlanHyperStreamIncludesContainerHCBMAndArgmaxKernelsAndMissedKeySummary() {
        let apple7Caps = QWDeviceCaps(
            name: "Apple M1 Max",
            familyApple7: true,
            familyApple8: false,
            familyApple9: false,
            familyApple10: false,
            familyApple11: false,
            unifiedMemory: true,
            maxWorkingSetBytes: 16 << 30,
            maxBufferLength: 16 << 30,
            gpuCores: 32,
            threadsPerTG: 1024,
            measuredReadBWBps: nil,
            measuredL2BWBps: nil,
            isSimulated: true
        )
        let containers: Set<QWWeightView.ContainerKind> = [
            .rotatedHQ(bits: 8, group: 32),
            .rotatedHQ(bits: 4, group: 64),
        ]
        let moeGeom = makeHybridGDNGeometry(numExperts: 256)
        let naxSpecs = QWRuntimeDoorPlanner.planHyperStream(
            geometry: moeGeom,
            halCaps: Self.naxCaps,
            kvModeSuffix: "_q4",
            pack: nil,
            containerKinds: containers,
            hasDFlash: false,
            hasMTP: true,
            hasQSACluster: false,
            dflashSpecs: []
        )
        let naxNames = Set(naxSpecs.map(\.name))
        for expected in [
            "qwg_gemv_aq8_g32_f32_v4_am",
            "qwg_gemv_aq8_g32_f32_v4_am2",
            "qwg_gemm_aq8_g32_f32_bm",
            "qwg_gemm_aq8_g32_f32_bm32",
            "qwg_gemm_aq4_g64_f32_bm",
            "qwg_gemm_aq4_g64_f32_bm32",
            "qwg_hc_down_inject_aq8_g32_f32",
            "qwg_hc_norm_down_inject_aq8_g32_f32",
            "qwg_moe_route",
            "qwg_moe_route_decode",
        ] {
            XCTAssertTrue(naxNames.contains(expected), "missing HyperStream container door \(expected)")
        }

        let denseSpecs = QWRuntimeDoorPlanner.planHyperStream(
            geometry: makeHybridGDNGeometry(numExperts: nil),
            halCaps: Self.naxCaps,
            kvModeSuffix: "_q4",
            pack: nil,
            containerKinds: containers,
            hasDFlash: false,
            hasMTP: false,
            hasQSACluster: false,
            dflashSpecs: []
        )
        let denseNames = Set(denseSpecs.map(\.name))
        XCTAssertFalse(denseNames.contains("qwg_moe_route"))
        XCTAssertTrue(denseNames.contains("qwg_swiglu_softcap_f16"))
        XCTAssertTrue(denseNames.contains("qwg_gemm_q4g_h16_swiglu"))

        let m1Specs = QWRuntimeDoorPlanner.planHyperStream(
            geometry: moeGeom,
            halCaps: apple7Caps,
            kvModeSuffix: "_q4",
            pack: nil,
            containerKinds: containers,
            hasDFlash: false,
            hasMTP: true,
            hasQSACluster: false,
            dflashSpecs: []
        )
        let m1Names = Set(m1Specs.map(\.name))
        XCTAssertTrue(m1Names.isDisjoint(with: QWNaxKernelRegistry.names))
        XCTAssertTrue(m1Names.contains("qwg_hc_down_inject_aq8_g32_f32"))
        XCTAssertTrue(m1Names.contains("qwg_moe_route_decode"))

        let breakdown = QWLoadTimingBreakdown(
            totalSeconds: 1.5,
            assetsAndPackSeconds: 0.1,
            weightLoadSeconds: 1.0,
            kvAndScratchInitSeconds: 0.1,
            drafterInitSeconds: 0.1,
            psoPrewarmSeconds: 0.2,
            psoCompiledCount: 10,
            psoCachedCount: 2,
            postFreezeMissCount: 1,
            postFreezeMissedKeys: ["qwg_hc_down_inject_aq8_g32_f32"],
            residencySeconds: 0.0
        )
        XCTAssertTrue(breakdown.summaryLine.contains("missed=[qwg_hc_down_inject_aq8_g32_f32]"))
    }

    func testVariationalArgmaxGatedOnMTPAndBackend() {
        let geometry = makeHybridGDNGeometry()
        let profile = QWRuntimeDoorPlanner.ActiveQuantProfile(
            containerKinds: [.incumbentHQ4G32],
            headKind: .q4g(isIncumbent: true, isAQ4: false, bits: 4, group: 32, isSHVQ: false),
            hasFPQuant: false,
            hasSub2SHVQ: false,
            hasDenseLayers: true,
            hasMoELayers: false,
            hasSharedExpert: false,
            hasColdExperts: false,
            isOnlineQuantized: false
        )
        let noMtpNames = Set(QWRuntimeDoorPlanner.planStandard(
            geometry: geometry, halCaps: Self.naxCaps, kvMode: .f16, weightFormat: .hq4G32,
            profile: profile, hasLSA: false, mtpDrafts: 0, isVariationalMTP: true,
            hasDSpark: false, hasEcho: false, dflashSpecs: [], swigluClamps: [],
            gdnNormSigmoid: true, gdnGateScale: 2.0
        ).map(\.name))
        XCTAssertFalse(noMtpNames.contains("qwg_head_argmax_fin_variational"))

        let stdMtpNames = Set(QWRuntimeDoorPlanner.planStandard(
            geometry: geometry, halCaps: Self.naxCaps, kvMode: .f16, weightFormat: .hq4G32,
            profile: profile, hasLSA: false, mtpDrafts: 4, isVariationalMTP: false,
            hasDSpark: false, hasEcho: false, dflashSpecs: [], swigluClamps: [],
            gdnNormSigmoid: true, gdnGateScale: 2.0
        ).map(\.name))
        XCTAssertFalse(stdMtpNames.contains("qwg_head_argmax_fin_variational"))

        let varMtpNames = Set(QWRuntimeDoorPlanner.planStandard(
            geometry: geometry, halCaps: Self.naxCaps, kvMode: .f16, weightFormat: .hq4G32,
            profile: profile, hasLSA: false, mtpDrafts: 4, isVariationalMTP: true,
            hasDSpark: false, hasEcho: false, dflashSpecs: [], swigluClamps: [],
            gdnNormSigmoid: true, gdnGateScale: 2.0
        ).map(\.name))
        XCTAssertTrue(varMtpNames.contains("qwg_head_argmax_fin_variational"))

        let hyperNoVar = Set(QWRuntimeDoorPlanner.planHyperStream(
            geometry: geometry, halCaps: Self.naxCaps, kvModeSuffix: "_f16", pack: nil,
            containerKinds: [], hasDFlash: false, hasMTP: true, isVariationalMTP: false,
            hasQSACluster: false, dflashSpecs: []
        ).map(\.name))
        XCTAssertFalse(hyperNoVar.contains("qwg_head_argmax_fin_variational"))

        let hyperWithVar = Set(QWRuntimeDoorPlanner.planHyperStream(
            geometry: geometry, halCaps: Self.naxCaps, kvModeSuffix: "_f16", pack: nil,
            containerKinds: [], hasDFlash: false, hasMTP: true, isVariationalMTP: true,
            hasQSACluster: false, dflashSpecs: []
        ).map(\.name))
        XCTAssertTrue(hyperWithVar.contains("qwg_head_argmax_fin_variational"))
    }

    func testPlanStandardCoversInventoryMinusExcluded() {
        let apple7Caps = QWDeviceCaps(
            name: "Apple M1 Max", familyApple7: true, familyApple8: false,
            familyApple9: false, familyApple10: false, familyApple11: false,
            unifiedMemory: true, maxWorkingSetBytes: 16 << 30, maxBufferLength: 16 << 30,
            gpuCores: 32, threadsPerTG: 1024, measuredReadBWBps: nil, measuredL2BWBps: nil, isSimulated: true
        )
        let mhc = QWModelDescriptor.MHCConfig(start: 0, end: 4, streams: 4, iterations: 20, hcEps: 1e-6, hasExitHead: true)
        let gatedNorm = GatedNormConfig(rank: 16, gatingWeight: 2.0, zeroCentered: false)
        let kda = QWModelDescriptor.KDAConfig(
            qkHeads: 16, vHeads: 32, headDim: 64, convKernel: 4, gateProjection: .lowRank(dim: 64)
        )
        let mbsa = QWModelDescriptor.BlockSparseGQAConfig(
            blockSize: 16, prefixBlocks: 1, localBlocks: 4, remoteBlocks: 2, indexerHeads: 4, indexerHeadDim: 64
        )
        let sinkRel = QWModelDescriptor.AttentionSinkRelConfig(hasSink: true, dRel: 64, relExtent: 128)
        let hca = QWModelDescriptor.HCAConfig(
            compressRatios: [4], defaultCompressRatio: 4, qHeads: 16, kvHeads: 4, headDim: 128,
            qLoraRank: 512, kvLoraRank: 512, qkNopeHeadDim: 128, qkRopeHeadDim: 64,
            vHeadDim: 128, oGroups: 8, oLoraRank: 512, slidingWindow: 1024, compressRopeTheta: 1e6,
            kvSourceLayerIds: [0], indexSourceLayerIds: [0], indexHeads: 32, indexHeadDim: 128, indexTopK: 512
        )
        let engram = QWModelDescriptor.EngramConfig(
            layerIds: [1], numEmbeddings: [1024], maxNgramSize: 4, vocabSize: 1024,
            nHeads: 8, headDim: 256, padTokenId: 2, compressedVocabSize: 512
        )
        func makeGeo(
            headDim: Int = 128,
            mla: QWModelDescriptor.MLAConfig? = nil,
            hca: QWModelDescriptor.HCAConfig? = nil,
            mbsa: QWModelDescriptor.BlockSparseGQAConfig? = nil,
            sinkRel: QWModelDescriptor.AttentionSinkRelConfig? = nil,
            useSandwichNorm: Bool = false,
            includeGatedNorm: Bool = true,
            normScaleConfig: QWModelDescriptor.NormScaleConfig? = nil
        ) -> QWModelGeometry {
            QWModelGeometry(descriptor: QWModelDescriptor(
                family: .qwen38Dense, modelType: "qwen3_5", capabilities: [.moe],
                hidden: 2048, vocab: 32768, denseIntermediate: 6144, numLayers: 4,
                layerTypes: ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                fullAttentionInterval: 4, rmsEps: 1e-6, maxPositionEmbeddings: 131072,
                qHeads: 16, kvHeads: 4, headDim: headDim, attnOutputGate: false,
                partialRotaryFactor: 0.25, ropeTheta: 1e6,
                indexerHeads: 32, indexerKvHeads: 1, indexerHeadDim: 128, indexerBudget: 2048, indexerCompressRatio: 4,
                numExperts: 32, expertsPerTok: 4, moeIntermediate: 1024, sharedExpertIntermediate: 1024, expertGateType: "sigmoid",
                hcCount: nil, hcLowrank: nil,
                gdnQKHeads: 16, gdnVHeads: 32, gdnHeadDim: 64, gdnQKVChannels: 6144, gdnZChannels: 2048, gdnConvKernel: 4,
                pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil,
                ngramSize: nil, headsPerNgram: nil, ngramVocabSizeBase: nil, makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
                mtpLayers: 2, mtpUseDedicatedEmbeddings: false, eosTokenId: 2,
                mhcConfig: mhc, hcaConfig: hca, blockSparseGQAConfig: mbsa,
                engramConfig: hca != nil ? engram : nil, mlaConfig: mla, kdaConfig: kda,
                attentionSinkRelConfig: sinkRel, useSandwichNorm: useSandwichNorm,
                gatedNormConfig: includeGatedNorm ? gatedNorm : nil,
                normScaleConfig: normScaleConfig
            ))
        }
        let mlaSparse = QWModelDescriptor.MLAConfig(
            qHeads: 16, qProjection: .factored(rank: 1536), kvLoraRank: 512,
            qkNopeHeadDim: 128, qkRopeHeadDim: 0, vHeadDim: 128, sparsity: .keyPool, outputGateMode: .none
        )
        let geometries = [
            makeGeo(headDim: 128),
            makeGeo(headDim: 256),
            makeMLAMoEGeometry(),
            makeGeo(mla: mlaSparse),
            makeGeo(hca: hca),
            makeGeo(mbsa: mbsa),
            makeGeo(sinkRel: sinkRel),
            makeGeo(
                useSandwichNorm: true,
                includeGatedNorm: false,
                normScaleConfig: .init(useUnitEmbedNorm: true, postNormEps: 1e-8)
            ),
        ]
        let allContainers: Set<QWWeightView.ContainerKind> = [
            .incumbentHQ4G32,
            .nativeAffine(bits: 4, group: 32), .nativeAffine(bits: 4, group: 64),
            .nativeAffine(bits: 8, group: 32), .nativeAffine(bits: 8, group: 64),
            .shvq(bits: 1, group: 32), .shvq(bits: 1, group: 64),
            .shvq(bits: 15, group: 32), .shvq(bits: 15, group: 64), .shvq(bits: 15, group: 128),
            .shvq(bits: 2, group: 32), .shvq(bits: 2, group: 64), .shvq(bits: 2, group: 128),
            .shvq(bits: 3, group: 32), .shvq(bits: 3, group: 64),
            .shvq(bits: 4, group: 32), .shvq(bits: 4, group: 64),
            .w4a8Swiz(group: 64, rotated: false), .w4a8Swiz(group: 128, rotated: false), .w4a8Swiz(group: 256, rotated: false),
            .w8a8Swiz(group: 64, rotated: false), .w8a8Swiz(group: 128, rotated: false),
            .w4a8Swiz(group: 64, rotated: true), .w4a8Swiz(group: 128, rotated: true), .w4a8Swiz(group: 256, rotated: true),
            .w8a8Swiz(group: 64, rotated: true), .w8a8Swiz(group: 128, rotated: true), .swar(bits: 3, group: 64),
        ]
        let profiles: [QWRuntimeDoorPlanner.ActiveQuantProfile] = [
            .init(containerKinds: allContainers,
                  headKind: .q4g(isIncumbent: true, isAQ4: false, bits: 4, group: 32, isSHVQ: false),
                  hasFPQuant: true, hasSub2SHVQ: true, hasDenseLayers: true, hasMoELayers: true,
                  hasSharedExpert: true, hasColdExperts: true, isOnlineQuantized: true),
            .init(containerKinds: allContainers, headKind: .bf16,
                  hasFPQuant: false, hasSub2SHVQ: true, hasDenseLayers: true, hasMoELayers: true,
                  hasSharedExpert: true, hasColdExperts: false, isOnlineQuantized: false),
            .init(containerKinds: [.incumbentHQ4G32], headKind: .f16,
                  hasFPQuant: false, hasSub2SHVQ: false, hasDenseLayers: true, hasMoELayers: true,
                  hasSharedExpert: false, hasColdExperts: false, isOnlineQuantized: false),
        ]

        var covered = Set<String>()
        var apple7Covered = Set<String>()
        for caps in [Self.naxCaps, apple7Caps] {
            for kv in QWKVMode.allCases {
                let wrNames = QWRuntimeDoorPlanner.planWideResidual(
                    geometry: geometries[0], halCaps: caps, kvMode: kv, pack: nil, hasMTP: true
                ).map(\.name)
                covered.formUnion(wrNames)
                if !caps.isMetal4TensorCapable { apple7Covered.formUnion(wrNames) }
                for geo in geometries {
                    for profile in profiles {
                        let names = QWRuntimeDoorPlanner.planStandard(
                            geometry: geo, halCaps: caps, kvMode: kv, weightFormat: .hq4G32,
                            profile: profile, hasLSA: true, mtpDrafts: 4, isVariationalMTP: true,
                            hasDSpark: true, hasDFly: true, hasEcho: true, dflashSpecs: [],
                            swigluClamps: [QWSwiGLUClampSpec(limit: 7.0)],
                            gdnNormSigmoid: true, gdnGateScale: 2.0
                        ).map(\.name)
                        covered.formUnion(names)
                        if !caps.isMetal4TensorCapable { apple7Covered.formUnion(names) }
                    }
                }
            }
        }
        XCTAssertTrue(apple7Covered.isDisjoint(with: QWNaxKernelRegistry.names))
        let decisionApple7 = Set(QWRuntimeDoorPlanner.planDecision(
            halCaps: apple7Caps, hasShortConv: false, hasAttn: true,
            activationKind: .silu, isRotated: true, containerKinds: [.nativeAffine(bits: 4, group: 32)]
        ).map(\.name))
        XCTAssertTrue(decisionApple7.contains("qwg_attn_topology_prefill_mma_d64"))
        XCTAssertTrue(decisionApple7.contains("qwg_attn_topology_prefill_mma_d128"))

        let decisionNax = Set(QWRuntimeDoorPlanner.planDecision(
            halCaps: Self.naxCaps, hasShortConv: false, hasAttn: true,
            activationKind: .silu, isRotated: true, containerKinds: [.nativeAffine(bits: 4, group: 32)]
        ).map(\.name))
        XCTAssertTrue(decisionNax.contains("qwg_attn_topology_splitk_combine_f16"))
        XCTAssertTrue(decisionNax.contains("qwg_decision_split_rope_qkv_f16"))

        let excluded: Set<String> = Set(QWKernelInventory.dense.filter { name in
            QWRuntimeDoorPlanner.hasKernelPrefix(name, "decision_")
                || QWRuntimeDoorPlanner.hasKernelPrefix(name, "shortconv_")
                || QWRuntimeDoorPlanner.hasKernelPrefix(name, "vis_")
                || QWRuntimeDoorPlanner.hasKernelPrefix(name, "dflash_")
                || QWRuntimeDoorPlanner.hasKernelPrefix(name, "dspine_")
                || QWRuntimeDoorPlanner.hasKernelPrefix(name, "attn_topology_")
                || [
                    "qwg_layernorm_f16", "qwg_post_rmsnorm_residual_add_f16", "qwg_head_sparse_vocab_rows_bf16",
                    "qwg_hf_f32_to_bf16_tap", "qwg_attn_headwise_sigmoid_gate_f16",
                    "qwg_embed_aq_f32", "qwg_embed_bf16_f32", "qwg_f32_gemv", "qwg_f32_gemv_bm",
                    "qwg_h32_f32", "qwg_latent_norm_h32_f32", "qwg_add_f32",
                ].contains(name)
        })
        let expected = Set(QWKernelInventory.dense).subtracting(excluded)
        let missing = expected.subtracting(covered)
        XCTAssertTrue(missing.isEmpty, "Missing standard inventory kernels: \(missing.sorted())")
    }

    func testDFlashRequiredSpecsGateNAXByCapabilityAndHeadDim() {
        let apple7Caps = QWDeviceCaps(
            name: "Apple M1 Max", familyApple7: true, familyApple8: false, familyApple9: false,
            familyApple10: false, familyApple11: false, unifiedMemory: true,
            maxWorkingSetBytes: 64 << 30, maxBufferLength: 32 << 30, gpuCores: 32,
            threadsPerTG: 1024, measuredReadBWBps: nil, measuredL2BWBps: nil, isSimulated: true
        )
        let geo = makeHybridGDNGeometry()
        let cfg128 = QWDFlashConfig(headDim: 128)
        let cfg256 = QWDFlashConfig(headDim: 256)
        let a7Names = Set(QWDFlashDrafter.requiredPipelineSpecs(
            config: cfg128, geometry: geo, halCaps: apple7Caps,
            drafterContainers: [.incumbentHQ4G32], drafterRotated: true, headRotated: true
        ).map(\.name))
        XCTAssertTrue(a7Names.isDisjoint(with: QWNaxKernelRegistry.names))
        XCTAssertTrue(a7Names.contains("qwg_dflash_attn_split"))
        XCTAssertTrue(a7Names.contains("qwg_dflash_attn_combine"))

        let m5D128 = Set(QWDFlashDrafter.requiredPipelineSpecs(
            config: cfg128, geometry: geo, halCaps: Self.naxCaps,
            drafterContainers: [.incumbentHQ4G32], drafterRotated: true, headRotated: true
        ).map(\.name))
        XCTAssertTrue(m5D128.contains("qwg_dflash_attn_nax_split_d128"))

        let m5D256 = Set(QWDFlashDrafter.requiredPipelineSpecs(
            config: cfg256, geometry: geo, halCaps: Self.naxCaps,
            drafterContainers: [.incumbentHQ4G32], drafterRotated: true, headRotated: true
        ).map(\.name))
        XCTAssertFalse(m5D256.contains("qwg_dflash_attn_nax_split_d128"))
        XCTAssertTrue(m5D256.contains("qwg_dflash_attn_split_d256"))
    }
}
