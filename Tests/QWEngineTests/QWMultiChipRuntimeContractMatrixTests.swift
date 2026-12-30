// QWMultiChipRuntimeContractMatrixTests.swift — Pure-host 6-chip runtime, planner, GEMM, and telemetry matrix.
import Foundation
import XCTest
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWHead
@testable import QWEngine

final class QWMultiChipRuntimeContractMatrixTests: XCTestCase {
    private static let allChipTiers: [QWDeviceCaps] = [
        QWDeviceCaps(
            name: "Apple M1 Max", familyApple7: true, familyApple8: false, familyApple9: false,
            familyApple10: false, familyApple11: false, unifiedMemory: true,
            maxWorkingSetBytes: 48 << 30, maxBufferLength: 32 << 30, gpuCores: 32, threadsPerTG: 512,
            measuredReadBWBps: nil, measuredL2BWBps: nil, isSimulated: true,
            supportsMetal4OSFloor: true, architectureName: "applegpu_g13x"
        ),
        QWDeviceCaps(
            name: "Apple M2 Max", familyApple7: true, familyApple8: true, familyApple9: false,
            familyApple10: false, familyApple11: false, unifiedMemory: true,
            maxWorkingSetBytes: 64 << 30, maxBufferLength: 32 << 30, gpuCores: 38, threadsPerTG: 1024,
            measuredReadBWBps: nil, measuredL2BWBps: nil, isSimulated: true,
            supportsMetal4OSFloor: true, architectureName: "applegpu_g14x"
        ),
        QWDeviceCaps(
            name: "Apple M4 Max", familyApple7: true, familyApple8: true, familyApple9: true,
            familyApple10: false, familyApple11: false, unifiedMemory: true,
            maxWorkingSetBytes: 107 << 30, maxBufferLength: 64 << 30, gpuCores: 40, threadsPerTG: 1024,
            measuredReadBWBps: nil, measuredL2BWBps: nil, isSimulated: true,
            supportsMetal4OSFloor: true, architectureName: "applegpu_g16x"
        ),
        QWDeviceCaps(
            name: "Apple M5 Pro", familyApple7: true, familyApple8: true, familyApple9: true,
            familyApple10: true, familyApple11: false, unifiedMemory: true,
            maxWorkingSetBytes: 48 << 30, maxBufferLength: 32 << 30, gpuCores: 20, threadsPerTG: 1024,
            measuredReadBWBps: nil, measuredL2BWBps: nil, isSimulated: true,
            supportsMetal4OSFloor: true, architectureName: "applegpu_g17p"
        ),
        QWDeviceCaps(
            name: "Apple M5 Max", familyApple7: true, familyApple8: true, familyApple9: true,
            familyApple10: true, familyApple11: false, unifiedMemory: true,
            maxWorkingSetBytes: 96 << 30, maxBufferLength: 64 << 30, gpuCores: 40, threadsPerTG: 1024,
            measuredReadBWBps: nil, measuredL2BWBps: nil, isSimulated: true,
            supportsMetal4OSFloor: true, architectureName: "applegpu_g17s"
        ),
        QWDeviceCaps(
            name: "Apple M5 Max (macOS < 26.2)", familyApple7: true, familyApple8: true, familyApple9: true,
            familyApple10: true, familyApple11: false, unifiedMemory: true,
            maxWorkingSetBytes: 96 << 30, maxBufferLength: 64 << 30, gpuCores: 40, threadsPerTG: 1024,
            measuredReadBWBps: nil, measuredL2BWBps: nil, isSimulated: true,
            supportsMetal4OSFloor: false, architectureName: "applegpu_g17s"
        ),
    ]

    private static let allNonIncumbentContainers: Set<QWWeightView.ContainerKind> = [
        .rotatedHQ(bits: 4, group: 64),
        .rotatedHQ(bits: 8, group: 32),
        .nativeAffine(bits: 4, group: 64),
        .nativeAffine(bits: 8, group: 32),
        .shvq(bits: 4, group: 64),
        .w4a8Swiz(group: 64, rotated: false),
        .w4a8Swiz(group: 64, rotated: true),
        .w8a8Swiz(group: 64, rotated: false),
        .w8a8Swiz(group: 64, rotated: true),
        .swar(bits: 3, group: 64),
    ]

    func testChipTierClassificationAndRegisterBudgets() {
        let tiers = Self.allChipTiers
        XCTAssertEqual(tiers[0].registerBudgetTier, .staticM1M2)
        XCTAssertEqual(tiers[1].registerBudgetTier, .staticM1M2)
        XCTAssertEqual(tiers[2].registerBudgetTier, .gpr96Pro)
        XCTAssertEqual(tiers[3].registerBudgetTier, .gpr96Pro)
        XCTAssertTrue(tiers[3].isMetal4TensorCapable)
        XCTAssertEqual(tiers[4].registerBudgetTier, .gpr128Max)
        XCTAssertTrue(tiers[4].isMetal4TensorCapable)
        XCTAssertFalse(tiers[5].isMetal4TensorCapable)
        XCTAssertFalse(tiers[5].supportsMetal4Library)
    }

    func testZeroNAXKernelsPlannedOnNonMetal4TiersAcrossAllQuantContainers() {
        let clamp = QWSwiGLUClampSpec(limit: 7.0)
        let geometry = QWModelGeometry(descriptor: QWModelDescriptor.qwen38_27b)
        for caps in Self.allChipTiers {
            let gemmSpecs = QWGemm.requiredQuantContainerSpecs(
                halCaps: caps,
                containers: Self.allNonIncumbentContainers,
                hasGDN: true,
                hasMoE: true,
                hasHyperConnections: true,
                hasMoESoftcap: true,
                swigluClamps: [clamp],
                weightBasis: .standard
            )
            let headKinds: [QWHeadPipelineKind] = [
                .q4g(isIncumbent: false, isAQ4: false, bits: 4, group: 64, isSHVQ: false, isW4A8: true),
                .q4g(isIncumbent: false, isAQ4: false, bits: 8, group: 64, isSHVQ: false, isW8A8: true),
                .q4g(isIncumbent: false, isAQ4: false, bits: 3, group: 64, isSHVQ: false, isSWAR: true),
                .q4g(isIncumbent: false, isAQ4: true, bits: 4, group: 64, isSHVQ: false),
                .q4g(isIncumbent: false, isAQ4: false, bits: 4, group: 64, isSHVQ: true),
            ]
            let headSpecs = headKinds.flatMap {
                QWHead.requiredStandardSpecs(
                    kind: $0, geometry: geometry, includeM16: true, includeVariational: true,
                    useNAX: caps.isMetal4TensorCapable
                )
            }
            let allSpecs = gemmSpecs + headSpecs
            let naxSpecs = allSpecs.filter { QWNaxKernelRegistry.names.contains($0.name) }
            if !caps.isMetal4TensorCapable {
                XCTAssertTrue(
                    naxSpecs.isEmpty,
                    "\(caps.name) must never plan NAX kernels, found: \(naxSpecs.map { $0.name })"
                )
            } else {
                XCTAssertFalse(naxSpecs.isEmpty, "\(caps.name) must plan NAX kernels")
            }
            XCTAssertTrue(
                gemmSpecs.contains { $0.name == "qwg_gemv_w4a16_g64" && $0.tile16DirectBias == true },
                "\(caps.name) must prewarm tile16DirectBias w4a16_g64"
            )
            XCTAssertTrue(
                gemmSpecs.contains { $0.name == "qwg_gemv_swar3_a16_swiglu" && $0.swigluRotated == true },
                "\(caps.name) must prewarm swigluRotated SWAR SwiGLU"
            )
            // Compact W4A8/W8A8/SWAR MoE kernels select rotation via runtime p.flags, never FC swigluRotated.
            XCTAssertFalse(
                gemmSpecs.contains { $0.name == "qwg_moe_compact_w4a8_g64_gateup_f32" && $0.swigluRotated != nil },
                "\(caps.name) compact W4A8 MoE must not prewarm with FC swigluRotated"
            )
            XCTAssertFalse(
                gemmSpecs.contains { $0.name == "qwg_moe_compact_swar3_gateup_f32" && $0.swigluRotated != nil },
                "\(caps.name) compact SWAR MoE must not prewarm with FC swigluRotated"
            )

            let hyperSpecs = QWRuntimeDoorPlanner.planHyperStream(
                geometry: geometry, halCaps: caps, kvModeSuffix: "_q4", pack: nil,
                containerKinds: [.w4a8Swiz(group: 64, rotated: true), .swar(bits: 3, group: 64)],
                hasDFlash: false, hasMTP: true, hasQSACluster: false, dflashSpecs: [],
                weightBasis: .standard
            )
            XCTAssertTrue(
                hyperSpecs.contains { $0.name == "qwg_head_softcap_f32" },
                "\(caps.name) planHyperStream must prewarm qwg_head_softcap_f32"
            )
            XCTAssertTrue(
                hyperSpecs.contains { $0.name == "qwg_gemv_w4a16_g64" && $0.tile16DirectBias == true },
                "\(caps.name) planHyperStream must forward weightBasis for mixed-basis packs"
            )
            if !caps.isMetal4TensorCapable {
                let hyperNAX = hyperSpecs.filter { QWNaxKernelRegistry.names.contains($0.name) }
                XCTAssertTrue(hyperNAX.isEmpty, "\(caps.name) planHyperStream leaked NAX: \(hyperNAX.map { $0.name })")
            }
        }
    }

    func testFixedComponentFootprintHonorsInjectedHalCapsForMZF() {
        let mbsa = QWModelDescriptor.BlockSparseGQAConfig(
            blockSize: 16, prefixBlocks: 1, localBlocks: 4, remoteBlocks: 2,
            indexerHeads: 8, indexerHeadDim: 128
        )
        let desc = QWModelDescriptor(
            family: .qwen38Dense, modelType: "qwen3_5", capabilities: [],
            hidden: 2048, vocab: 32768, denseIntermediate: 4096, numLayers: 2,
            layerTypes: ["full_attention", "full_attention"], fullAttentionInterval: 1,
            rmsEps: 1e-6, maxPositionEmbeddings: 131_072,
            qHeads: 16, kvHeads: 4, headDim: 128, attnOutputGate: false,
            partialRotaryFactor: 1.0, ropeTheta: 1e6,
            indexerHeads: nil, indexerKvHeads: nil, indexerHeadDim: nil,
            indexerBudget: nil, indexerCompressRatio: nil,
            numExperts: 0, expertsPerTok: 0, moeIntermediate: 0, sharedExpertIntermediate: 0,
            expertGateType: nil, hcCount: nil, hcLowrank: nil,
            gdnQKHeads: 0, gdnVHeads: 0, gdnHeadDim: 0, gdnQKVChannels: 0, gdnZChannels: 0, gdnConvKernel: 0,
            pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil,
            ngramSize: nil, headsPerNgram: nil, ngramVocabSizeBase: nil,
            makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
            mtpLayers: 0, mtpUseDedicatedEmbeddings: false, eosTokenId: 2,
            blockSparseGQAConfig: mbsa
        )
        let geo = QWModelGeometry(descriptor: desc)
        let m4Caps = Self.allChipTiers[2]
        let m5Caps = Self.allChipTiers[4]
        let fpM4 = QWScratchArenaBuilder.FixedComponentFootprint.compute(
            geometry: geo, prefillChunkSize: 512, maxTokens: 32_768, mtpDrafts: 0, mtpWeightDrafts: 0,
            dflashFootprint: (0, 0), tuning: .default, physicalMemoryBytes: 128 << 30,
            kvMode: .q4, mzfMode: .auto, halCaps: m4Caps
        )
        let fpM5 = QWScratchArenaBuilder.FixedComponentFootprint.compute(
            geometry: geo, prefillChunkSize: 512, maxTokens: 32_768, mtpDrafts: 0, mtpWeightDrafts: 0,
            dflashFootprint: (0, 0), tuning: .default, physicalMemoryBytes: 128 << 30,
            kvMode: .q4, mzfMode: .auto, halCaps: m5Caps
        )
        XCTAssertGreaterThan(fpM4.perTokenBytes, fpM5.perTokenBytes,
                             "Injected M4 caps (.off auto MZF) must price larger MBSA sidecars than M5 (.polarNAX)")
    }

    func testEstimateDriverContextMemoryNilHalCapsCoalescesToCurrentHost() {
        let mbsa = QWModelDescriptor.BlockSparseGQAConfig(
            blockSize: 16, prefixBlocks: 1, localBlocks: 4, remoteBlocks: 2,
            indexerHeads: 8, indexerHeadDim: 128
        )
        let mbsaDesc = QWModelDescriptor(
            family: .qwen38Dense, modelType: "qwen3_5", capabilities: [],
            hidden: 2048, vocab: 32768, denseIntermediate: 4096, numLayers: 2,
            layerTypes: ["full_attention", "full_attention"], fullAttentionInterval: 1,
            rmsEps: 1e-6, maxPositionEmbeddings: 131_072,
            qHeads: 16, kvHeads: 4, headDim: 128, attnOutputGate: false,
            partialRotaryFactor: 1.0, ropeTheta: 1e6,
            indexerHeads: nil, indexerKvHeads: nil, indexerHeadDim: nil,
            indexerBudget: nil, indexerCompressRatio: nil,
            numExperts: 0, expertsPerTok: 0, moeIntermediate: 0, sharedExpertIntermediate: 0,
            expertGateType: nil, hcCount: nil, hcLowrank: nil,
            gdnQKHeads: 0, gdnVHeads: 0, gdnHeadDim: 0, gdnQKVChannels: 0, gdnZChannels: 0, gdnConvKernel: 0,
            pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil,
            ngramSize: nil, headsPerNgram: nil, ngramVocabSizeBase: nil,
            makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
            mtpLayers: 0, mtpUseDedicatedEmbeddings: false, eosTokenId: 2,
            blockSparseGQAConfig: mbsa
        )
        let estNilMBSA = QWEngineDriver.estimateDriverContextMemory(
            descriptor: mbsaDesc, contextTokens: 32_768, kvMode: .q4, mzfMode: .auto, halCaps: nil
        )
        let estCurMBSA = QWEngineDriver.estimateDriverContextMemory(
            descriptor: mbsaDesc, contextTokens: 32_768, kvMode: .q4, mzfMode: .auto, halCaps: QWDeviceCaps.current
        )
        let estOffMBSA = QWEngineDriver.estimateDriverContextMemory(
            descriptor: mbsaDesc, contextTokens: 32_768, kvMode: .q4, mzfMode: .off, halCaps: QWDeviceCaps.current
        )
        XCTAssertEqual(estNilMBSA.kvBytes, estCurMBSA.kvBytes,
                       "halCaps: nil must coalesce to QWDeviceCaps.current on MBSA")
        if QWDeviceCaps.current?.isMetal4TensorCapable == true {
            XCTAssertLessThan(estNilMBSA.kvBytes, estOffMBSA.kvBytes,
                              "On Metal 4 hosts, halCaps: nil must resolve Polar auto MZF rather than .off")
        }

        let mla = QWModelDescriptor.MLAConfig(
            qHeads: 16, qProjection: .factored(rank: 1024),
            kvLoraRank: 512, qkNopeHeadDim: 128, qkRopeHeadDim: 64, vHeadDim: 128,
            sparsity: .dsa(slidingWindow: 0), outputGateMode: .none
        )
        let mlaDesc = QWModelDescriptor(
            family: .glm5Next, modelType: "glm5_next", capabilities: [],
            hidden: 2048, vocab: 32768, denseIntermediate: 4096, numLayers: 2,
            layerTypes: ["full_attention", "full_attention"], fullAttentionInterval: 1,
            rmsEps: 1e-6, maxPositionEmbeddings: 131_072,
            qHeads: 16, kvHeads: 16, headDim: 192, attnOutputGate: false,
            partialRotaryFactor: 1.0, ropeTheta: 1e6,
            indexerHeads: 32, indexerKvHeads: 1, indexerHeadDim: 128,
            indexerBudget: 2048, indexerCompressRatio: 4,
            numExperts: 0, expertsPerTok: 0, moeIntermediate: 0, sharedExpertIntermediate: 0,
            expertGateType: nil, hcCount: nil, hcLowrank: nil,
            gdnQKHeads: 0, gdnVHeads: 0, gdnHeadDim: 0, gdnQKVChannels: 0, gdnZChannels: 0, gdnConvKernel: 0,
            pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil,
            ngramSize: nil, headsPerNgram: nil, ngramVocabSizeBase: nil,
            makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
            mtpLayers: 0, mtpUseDedicatedEmbeddings: false, eosTokenId: 2,
            mlaConfig: mla
        )
        let estNilMLA = QWEngineDriver.estimateDriverContextMemory(
            descriptor: mlaDesc, contextTokens: 32_768, kvMode: .q4, mzfMode: .auto, halCaps: nil
        )
        let estCurMLA = QWEngineDriver.estimateDriverContextMemory(
            descriptor: mlaDesc, contextTokens: 32_768, kvMode: .q4, mzfMode: .auto, halCaps: QWDeviceCaps.current
        )
        XCTAssertEqual(estNilMLA.kvBytes, estCurMLA.kvBytes,
                       "halCaps: nil must coalesce to QWDeviceCaps.current on MLA")

        let qsaDesc = QWModelDescriptor(
            family: .qwen38MoE, modelType: "qwen3_next", capabilities: [],
            hidden: 2048, vocab: 32768, denseIntermediate: 4096, numLayers: 2,
            layerTypes: ["full_attention", "full_attention"], fullAttentionInterval: 1,
            rmsEps: 1e-6, maxPositionEmbeddings: 131_072,
            qHeads: 16, kvHeads: 4, headDim: 256, attnOutputGate: false,
            partialRotaryFactor: 0.25, ropeTheta: 1e6,
            indexerHeads: 16, indexerKvHeads: 1, indexerHeadDim: 128,
            indexerBudget: 2048, indexerCompressRatio: 4,
            numExperts: 0, expertsPerTok: 0, moeIntermediate: 0, sharedExpertIntermediate: 0,
            expertGateType: nil, hcCount: 4, hcLowrank: 64,
            gdnQKHeads: 0, gdnVHeads: 0, gdnHeadDim: 0, gdnQKVChannels: 0, gdnZChannels: 0, gdnConvKernel: 0,
            pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil,
            ngramSize: nil, headsPerNgram: nil, ngramVocabSizeBase: nil,
            makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
            mtpLayers: 1, mtpUseDedicatedEmbeddings: false, eosTokenId: 2
        )
        let estNilQSA = QWEngineDriver.estimateDriverContextMemory(
            descriptor: qsaDesc, contextTokens: 32_768, kvMode: .q4, mzfMode: .auto, halCaps: nil
        )
        let estCurQSA = QWEngineDriver.estimateDriverContextMemory(
            descriptor: qsaDesc, contextTokens: 32_768, kvMode: .q4, mzfMode: .auto, halCaps: QWDeviceCaps.current
        )
        XCTAssertEqual(estNilQSA.kvBytes, estCurQSA.kvBytes,
                       "halCaps: nil must coalesce to QWDeviceCaps.current on HyperStream QSA")
    }

    func testDenseVerifySinglePassRowsAndDirectA16BoundsAcrossTiers() {
        XCTAssertEqual(QWGemmW4A8.directA16MaxRows(useNAX: false), 4)
        XCTAssertEqual(QWGemmW4A8.directA16MaxRows(useNAX: true), 1)
        for caps in Self.allChipTiers {
            let rows = QWGemm.denseVerifySinglePassRows(caps: caps, weight: nil)
            if caps.isMetal4TensorCapable {
                XCTAssertEqual(rows, 16, caps.name)
            } else {
                XCTAssertEqual(rows, 4, "\(caps.name) must stay at 4 to avoid Apple9 2-pass HC / A8-repack cliff")
            }
        }
    }

    func testInkling2SpeculativeMarginDoesNotBypassDFlashOnDefaultRelaxedMargin() {
        let reqDefault = QWGenerationRequest(
            prompt: [1, 2, 3], maxNew: 16, sampling: .greedy,
            speculative: QWSpeculativeParameters(enabled: true, mtpDrafts: 7, mtpBackend: nil, mtpRelaxedMargin: 1.5)
        )
        let nonVariational = QWInkling2Runtime.resolveSpeculativeMargin(
            request: reqDefault, configuredRelaxedMargin: 0.0, configuredRelaxedMinProb: 0.0
        )
        XCTAssertEqual(nonVariational.margin, 0.0,
                       "Non-variational startup (DFlash-2/DSpark) must not inherit default 1.5 margin")

        let reqVariational = QWGenerationRequest(
            prompt: [1, 2, 3], maxNew: 16, sampling: .greedy,
            speculative: QWSpeculativeParameters(enabled: true, mtpDrafts: 7, mtpBackend: "variational", mtpRelaxedMargin: 1.5)
        )
        let explicitVariational = QWInkling2Runtime.resolveSpeculativeMargin(
            request: reqVariational, configuredRelaxedMargin: 0.0, configuredRelaxedMinProb: 0.0
        )
        XCTAssertEqual(explicitVariational.margin, 1.5, accuracy: 1e-5)

        let reqSeeded = QWGenerationRequest(
            prompt: [1, 2, 3], maxNew: 16,
            sampling: QWSamplerConfig(temperature: 0.7, topK: 40, topP: 0.9, seed: 42, hasExplicitSeed: true),
            speculative: QWSpeculativeParameters(enabled: true, mtpDrafts: 7, mtpBackend: "variational", mtpRelaxedMargin: 1.5)
        )
        let seeded = QWInkling2Runtime.resolveSpeculativeMargin(
            request: reqSeeded, configuredRelaxedMargin: 1.5, configuredRelaxedMinProb: 0.1
        )
        XCTAssertEqual(seeded.margin, 0.0, "Explicit --seed must force zero relaxed margin")
    }

    func testEngineReportCarriesActiveSpeculationAndDeclineReason() {
        let report = QWEngineReport(
            capacityLog: "cap", arenaBytes: 1024, weightUsedBytes: 512, weightReservedBytes: 512,
            weightFormat: "W4A8_G64", weightFormatDeclineReason: "test-decline",
            resolvedMZFMode: .polarNAX, activeSpeculativeDrafts: 0, activeSpeculativeBackend: nil
        )
        XCTAssertEqual(report.weightFormatDeclineReason, "test-decline")
        XCTAssertEqual(report.activeSpeculativeDrafts, 0)
        XCTAssertNil(report.activeSpeculativeBackend)
        XCTAssertEqual(report.resolvedMZFMode, .polarNAX)
    }

    func testM1M4EstimateDriverContextMemoryPromotesAutoToPolarUnderTightUMA() {
        let m4Caps = Self.allChipTiers[2]
        let qsaDesc = QWModelDescriptor(
            family: .qwen38MoE, modelType: "qwen3_next", capabilities: [],
            hidden: 2048, vocab: 32768, denseIntermediate: 4096, numLayers: 8,
            layerTypes: Array(repeating: "full_attention", count: 8), fullAttentionInterval: 1,
            rmsEps: 1e-6, maxPositionEmbeddings: 262_144,
            qHeads: 16, kvHeads: 4, headDim: 256, attnOutputGate: false,
            partialRotaryFactor: 0.25, ropeTheta: 1e6,
            indexerHeads: 16, indexerKvHeads: 1, indexerHeadDim: 128,
            indexerBudget: 2048, indexerCompressRatio: 4,
            numExperts: 0, expertsPerTok: 0, moeIntermediate: 0, sharedExpertIntermediate: 0,
            expertGateType: nil, hcCount: 4, hcLowrank: 64,
            gdnQKHeads: 0, gdnVHeads: 0, gdnHeadDim: 0, gdnQKVChannels: 0, gdnZChannels: 0, gdnConvKernel: 0,
            pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil,
            ngramSize: nil, headsPerNgram: nil, ngramVocabSizeBase: nil,
            makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
            mtpLayers: 1, mtpUseDedicatedEmbeddings: false, eosTokenId: 2
        )
        let tuning = QWEngineTuning(values: ["osReserveGiB": .double(0.0)])
        let estOff = QWEngineDriver.estimateDriverContextMemory(
            descriptor: qsaDesc, contextTokens: 131_072, kvMode: .q4,
            tuning: tuning, physicalMemoryBytes: 64 << 30, mzfMode: .off, halCaps: m4Caps
        )
        let estPolar = QWEngineDriver.estimateDriverContextMemory(
            descriptor: qsaDesc, contextTokens: 131_072, kvMode: .q4,
            tuning: tuning, physicalMemoryBytes: 64 << 30, mzfMode: .polarNAX, halCaps: m4Caps
        )
        XCTAssertLessThan(estPolar.requiredBytes, estOff.requiredBytes)

        let tightRAM = (estOff.requiredBytes + estPolar.requiredBytes) / 2
        let estTightOff = QWEngineDriver.estimateDriverContextMemory(
            descriptor: qsaDesc, contextTokens: 131_072, kvMode: .q4,
            tuning: tuning, physicalMemoryBytes: tightRAM, mzfMode: .off, halCaps: m4Caps
        )
        let estTightAuto = QWEngineDriver.estimateDriverContextMemory(
            descriptor: qsaDesc, contextTokens: 131_072, kvMode: .q4,
            tuning: tuning, physicalMemoryBytes: tightRAM, mzfMode: .auto, halCaps: m4Caps
        )
        XCTAssertFalse(estTightOff.fits)
        XCTAssertTrue(estTightAuto.fits, "M1-M4 .auto must promote to .polarNAX when .off fails UMA fit")
        XCTAssertEqual(estTightAuto.kvBytes, estPolar.kvBytes)
    }
}
