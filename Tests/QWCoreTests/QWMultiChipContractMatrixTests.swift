// QWMultiChipContractMatrixTests.swift — Pure-host multi-chip admission and MZF contract matrix.
import Foundation
import XCTest
import QWCore

final class QWMultiChipContractMatrixTests: XCTestCase {
    private struct ChipTier {
        let label: String
        let isMetal4TensorCapable: Bool
        let supportsSimdgroupMMA: Bool
    }

    private static let tiers: [ChipTier] = [
        ChipTier(label: "Apple7-M1", isMetal4TensorCapable: false, supportsSimdgroupMMA: true),
        ChipTier(label: "Apple8-M2", isMetal4TensorCapable: false, supportsSimdgroupMMA: true),
        ChipTier(label: "Apple9-M4Max", isMetal4TensorCapable: false, supportsSimdgroupMMA: true),
        ChipTier(label: "Apple10-M5Pro", isMetal4TensorCapable: true, supportsSimdgroupMMA: true),
        ChipTier(label: "Apple10-M5Max", isMetal4TensorCapable: true, supportsSimdgroupMMA: true),
        ChipTier(label: "Apple10-Pre26.2", isMetal4TensorCapable: false, supportsSimdgroupMMA: true),
    ]

    private func makeBaseDescriptor(
        layerTypes: [String] = ["full_attention"],
        headDim: Int = 128,
        indexerHeads: Int? = nil,
        indexerHeadDim: Int? = nil,
        indexerCompressRatio: Int? = nil,
        mlaUseNoPE: Bool = false,
        kvLoraRank: Int? = nil,
        mlaConfig: QWModelDescriptor.MLAConfig? = nil,
        hcaConfig: QWModelDescriptor.HCAConfig? = nil,
        mbsaConfig: QWModelDescriptor.BlockSparseGQAConfig? = nil,
        wideResidualConfig: QWModelDescriptor.WideResidualConfig? = nil,
        sparseMQAConfig: QWModelDescriptor.SparseMQAConfig? = nil
    ) -> QWModelDescriptor {
        QWModelDescriptor(
            family: .qwen38Dense, modelType: "qwen3_5", capabilities: [],
            hidden: 2048, vocab: 32768, denseIntermediate: 4096, numLayers: layerTypes.count,
            layerTypes: layerTypes, fullAttentionInterval: 1,
            rmsEps: 1e-6, maxPositionEmbeddings: 131_072,
            qHeads: 16, kvHeads: 4, headDim: headDim, attnOutputGate: false,
            partialRotaryFactor: 1.0, ropeTheta: 1e6,
            indexerHeads: indexerHeads, indexerKvHeads: indexerHeads != nil ? 1 : nil,
            indexerHeadDim: indexerHeadDim, indexerBudget: indexerHeadDim != nil ? 2048 : nil,
            indexerCompressRatio: indexerCompressRatio,
            numExperts: 0, expertsPerTok: 0, moeIntermediate: 0, sharedExpertIntermediate: 0,
            expertGateType: nil, hcCount: nil, hcLowrank: nil,
            gdnQKHeads: 0, gdnVHeads: 0, gdnHeadDim: 0, gdnQKVChannels: 0, gdnZChannels: 0, gdnConvKernel: 0,
            pleLayerIds: nil, pleEmbedDim: nil, pleConvKernel: nil,
            ngramSize: nil, headsPerNgram: nil, ngramVocabSizeBase: nil,
            makeNgramVocabDivisibleBy: nil, splitNgramParts: nil,
            mtpLayers: 0, mtpUseDedicatedEmbeddings: false, eosTokenId: 2,
            mlaUseNoPE: mlaUseNoPE, kvLoraRank: kvLoraRank,
            hcaConfig: hcaConfig, blockSparseGQAConfig: mbsaConfig,
            mlaConfig: mlaConfig, wideResidualConfig: wideResidualConfig,
            sparseMQAConfig: sparseMQAConfig
        )
    }

    func testMLAMZFMatrixAcrossAllChipTiers() throws {
        let mla = QWModelDescriptor.MLAConfig(
            qHeads: 16, qProjection: .factored(rank: 1024),
            kvLoraRank: 512, qkNopeHeadDim: 128, qkRopeHeadDim: 64, vHeadDim: 128,
            sparsity: .dsa(slidingWindow: 0), outputGateMode: .none
        )
        let desc = makeBaseDescriptor(
            headDim: 192, indexerHeads: 32, indexerHeadDim: 128, indexerCompressRatio: 4, mlaConfig: mla
        )
        for tier in Self.tiers {
            let planAuto = try QWAdmissionPlan(
                descriptor: desc, contextTokens: 65_536, kvDtype: .q4, scratchPerSeq: 0,
                workingSetCapBytes: 128 << 30, mzfMode: .auto,
                isMetal4TensorCapable: tier.isMetal4TensorCapable,
                supportsSimdgroupMMA: tier.supportsSimdgroupMMA
            )
            let planOff = try QWAdmissionPlan(
                descriptor: desc, contextTokens: 65_536, kvDtype: .q4, scratchPerSeq: 0,
                workingSetCapBytes: 128 << 30, mzfMode: .off,
                isMetal4TensorCapable: tier.isMetal4TensorCapable,
                supportsSimdgroupMMA: tier.supportsSimdgroupMMA
            )
            let planPolar = try QWAdmissionPlan(
                descriptor: desc, contextTokens: 65_536, kvDtype: .q4, scratchPerSeq: 0,
                workingSetCapBytes: 128 << 30, mzfMode: .polarNAX,
                isMetal4TensorCapable: tier.isMetal4TensorCapable,
                supportsSimdgroupMMA: tier.supportsSimdgroupMMA
            )
            let expectedAuto: QWMZFMode = tier.isMetal4TensorCapable ? .polarNAX : .off
            XCTAssertEqual(planAuto.resolvedMZFMode, expectedAuto, tier.label)
            XCTAssertEqual(planAuto.report()["resolved_mzf_mode"] as? String, expectedAuto.rawValue, tier.label)
            XCTAssertEqual(planPolar.resolvedMZFMode, .polarNAX, tier.label)
            XCTAssertLessThan(planPolar.components.kvBytes, planOff.components.kvBytes, tier.label)
            if tier.isMetal4TensorCapable {
                XCTAssertLessThan(planAuto.components.kvBytes, planOff.components.kvBytes, tier.label)
            } else {
                XCTAssertEqual(planAuto.components.kvBytes, planOff.components.kvBytes, tier.label)
            }
        }
    }

    func testMBSAAdmissionAndResolvedMZFMatrixAcrossChipTiers() throws {
        let mbsa = QWModelDescriptor.BlockSparseGQAConfig(
            blockSize: 16, prefixBlocks: 1, localBlocks: 4, remoteBlocks: 2,
            indexerHeads: 8, indexerHeadDim: 128
        )
        let desc = makeBaseDescriptor(mbsaConfig: mbsa)
        for tier in Self.tiers {
            let planAuto = try QWAdmissionPlan(
                descriptor: desc, contextTokens: 65_536, kvDtype: .q4, scratchPerSeq: 0,
                workingSetCapBytes: 128 << 30, mzfMode: .auto,
                isMetal4TensorCapable: tier.isMetal4TensorCapable,
                supportsSimdgroupMMA: tier.supportsSimdgroupMMA
            )
            let expected: QWMZFMode = tier.isMetal4TensorCapable ? .polarNAX : .off
            XCTAssertEqual(planAuto.resolvedMZFMode, expected, tier.label)
            XCTAssertEqual(planAuto.report()["resolved_mzf_mode"] as? String, expected.rawValue, tier.label)
        }
    }

    func testHCACompressedKVAndQSAAdmissionMatrixAcrossChipTiers() throws {
        let hcaHigh = QWModelDescriptor.HCAConfig(
            compressRatios: [128], defaultCompressRatio: 128, qHeads: 16, kvHeads: 4, headDim: 128,
            qLoraRank: 512, kvLoraRank: 512, qkNopeHeadDim: 64, qkRopeHeadDim: 64,
            vHeadDim: 128, oGroups: 8, oLoraRank: 512, slidingWindow: 512, compressRopeTheta: 1e6,
            kvSourceLayerIds: [0], indexSourceLayerIds: [0], indexHeads: 16, indexHeadDim: 128, indexTopK: 512
        )
        let hcaDesc = makeBaseDescriptor(layerTypes: ["compressed_attention"], hcaConfig: hcaHigh)
        let qsaDesc = makeBaseDescriptor(headDim: 256, indexerHeads: 16, indexerHeadDim: 128, indexerCompressRatio: 4)
        for tier in Self.tiers {
            let hcaF16 = QWAdmissionPlan.perSequenceStateBytes(
                descriptor: hcaDesc, kvDtype: .f16, contextTokens: 32_768, scratchPerSeq: 0,
                mzfMode: .auto, isMetal4TensorCapable: tier.isMetal4TensorCapable,
                supportsSimdgroupMMA: tier.supportsSimdgroupMMA
            )
            let hcaQ4 = QWAdmissionPlan.perSequenceStateBytes(
                descriptor: hcaDesc, kvDtype: .q4, contextTokens: 32_768, scratchPerSeq: 0,
                mzfMode: .auto, isMetal4TensorCapable: tier.isMetal4TensorCapable,
                supportsSimdgroupMMA: tier.supportsSimdgroupMMA
            )
            XCTAssertEqual(hcaQ4.kv, hcaF16.kv, "HCA minRatio > 2 forces f16 on \(tier.label)")

            let qsaPlan = try QWAdmissionPlan(
                descriptor: qsaDesc, contextTokens: 65_536, kvDtype: .q4, scratchPerSeq: 0,
                workingSetCapBytes: 128 << 30, mzfMode: .auto,
                isMetal4TensorCapable: tier.isMetal4TensorCapable,
                supportsSimdgroupMMA: tier.supportsSimdgroupMMA
            )
            let expectedQSA: QWMZFMode = tier.isMetal4TensorCapable ? .polarNAX : .off
            XCTAssertEqual(qsaPlan.resolvedMZFMode, expectedQSA, tier.label)
        }
    }

    func testMLA8HeadFlashIndexerAndDenseDecoupledMZFParityAcrossTiers() throws {
        let mla8H = QWModelDescriptor.MLAConfig(
            qHeads: 16, qProjection: .factored(rank: 1024),
            kvLoraRank: 512, qkNopeHeadDim: 128, qkRopeHeadDim: 64, vHeadDim: 128,
            sparsity: .dsa(slidingWindow: 0), outputGateMode: .none
        )
        let desc8H = makeBaseDescriptor(
            headDim: 192, indexerHeads: 8, indexerHeadDim: 128, indexerCompressRatio: 4, mlaConfig: mla8H
        )
        let mlaDense = QWModelDescriptor.MLAConfig(
            qHeads: 16, qProjection: .factored(rank: 1024),
            kvLoraRank: 512, qkNopeHeadDim: 128, qkRopeHeadDim: 64, vHeadDim: 128,
            sparsity: .dense(slidingWindow: 0), outputGateMode: .none
        )
        let descDense = makeBaseDescriptor(headDim: 192, mlaConfig: mlaDense)
        for tier in Self.tiers {
            let plan8H = try QWAdmissionPlan(
                descriptor: desc8H, contextTokens: 65_536, kvDtype: .q4, scratchPerSeq: 0,
                workingSetCapBytes: 128 << 30, mzfMode: .auto,
                isMetal4TensorCapable: tier.isMetal4TensorCapable,
                supportsSimdgroupMMA: tier.supportsSimdgroupMMA
            )
            let expected8H: QWMZFMode = tier.isMetal4TensorCapable ? .polarNAX : .off
            XCTAssertEqual(plan8H.resolvedMZFMode, expected8H, "8-head FlashIndexer \(tier.label)")
            XCTAssertEqual(plan8H.report()["resolved_mzf_mode"] as? String, expected8H.rawValue, tier.label)

            let planDense = try QWAdmissionPlan(
                descriptor: descDense, contextTokens: 65_536, kvDtype: .q4, scratchPerSeq: 0,
                workingSetCapBytes: 128 << 30, mzfMode: .auto,
                isMetal4TensorCapable: tier.isMetal4TensorCapable,
                supportsSimdgroupMMA: tier.supportsSimdgroupMMA
            )
            let expectedDense: QWMZFMode = tier.isMetal4TensorCapable ? .polarNAX : .off
            XCTAssertEqual(planDense.resolvedMZFMode, expectedDense, "Dense decoupled MLA \(tier.label)")
            XCTAssertEqual(planDense.report()["resolved_mzf_mode"] as? String, expectedDense.rawValue, tier.label)
        }
    }

    func testHCAAndSMQAM1M4TierParityAndUMAConstrainedAutoPromotion() throws {
        let hca = QWModelDescriptor.HCAConfig(
            compressRatios: [2], defaultCompressRatio: 2, qHeads: 16, kvHeads: 1, headDim: 512,
            qLoraRank: 512, kvLoraRank: 512, qkNopeHeadDim: 448, qkRopeHeadDim: 64,
            vHeadDim: 512, oGroups: 4, oLoraRank: 256, slidingWindow: 128, compressRopeTheta: 1e6,
            kvSourceLayerIds: [0], indexSourceLayerIds: [0], indexHeads: 32, indexHeadDim: 128, indexTopK: 512
        )
        let hcaDesc = makeBaseDescriptor(layerTypes: ["compressed_attention"], headDim: 512, hcaConfig: hca)
        let wrCfg = QWModelDescriptor.WideResidualConfig(
            numStreams: 3, maxForget: 1.0, ffnLayerTypes: ["dense"], shortcutMoE: false, clampedReLU2Scale: 1.0
        )
        let smqaCfg = QWModelDescriptor.SparseMQAConfig(indexTopK: 2048, indexNHeads: 4, indexHeadDim: 128, indexNormEps: 1e-5)
        let wrDesc = makeBaseDescriptor(headDim: 256, wideResidualConfig: wrCfg, sparseMQAConfig: smqaCfg)

        for tier in Self.tiers {
            let expectedRoomy: QWMZFMode = tier.isMetal4TensorCapable ? .polarNAX : .off
            let hcaRoomy = try QWAdmissionPlan(
                descriptor: hcaDesc, contextTokens: 65_536, kvDtype: .q4, scratchPerSeq: 0,
                workingSetCapBytes: 128 << 30, mzfMode: .auto,
                isMetal4TensorCapable: tier.isMetal4TensorCapable,
                supportsSimdgroupMMA: tier.supportsSimdgroupMMA
            )
            let wrRoomy = try QWAdmissionPlan(
                descriptor: wrDesc, contextTokens: 65_536, kvDtype: .q4, scratchPerSeq: 0,
                workingSetCapBytes: 128 << 30, mzfMode: .auto,
                isMetal4TensorCapable: tier.isMetal4TensorCapable,
                supportsSimdgroupMMA: tier.supportsSimdgroupMMA
            )
            XCTAssertEqual(hcaRoomy.resolvedMZFMode, expectedRoomy, "HCA roomy \(tier.label)")
            XCTAssertEqual(wrRoomy.resolvedMZFMode, expectedRoomy, "sMQA roomy \(tier.label)")
        }

        // On M1-M4, when .off exceeds workingSetCapBytes while .polarNAX fits, .auto promotes to .polarNAX!
        let wrOffM4 = try QWAdmissionPlan(
            descriptor: wrDesc, contextTokens: 131_072, kvDtype: .q4, scratchPerSeq: 0,
            workingSetCapBytes: 128 << 30, mzfMode: .off,
            isMetal4TensorCapable: false, supportsSimdgroupMMA: true
        )
        let wrPolarM4 = try QWAdmissionPlan(
            descriptor: wrDesc, contextTokens: 131_072, kvDtype: .q4, scratchPerSeq: 0,
            workingSetCapBytes: 128 << 30, mzfMode: .polarNAX,
            isMetal4TensorCapable: false, supportsSimdgroupMMA: true
        )
        let tightCap = (wrOffM4.components.total + wrPolarM4.components.total) / 2
        let wrTightAutoM4 = try QWAdmissionPlan(
            descriptor: wrDesc, contextTokens: 131_072, kvDtype: .q4, scratchPerSeq: 0,
            workingSetCapBytes: tightCap, mzfMode: .auto,
            isMetal4TensorCapable: false, supportsSimdgroupMMA: true
        )
        XCTAssertTrue(wrTightAutoM4.m1m4UMAPromoted)
        XCTAssertEqual(wrTightAutoM4.resolvedMZFMode, QWMZFMode.polarNAX)
        XCTAssertEqual(wrTightAutoM4.admit(), QWAdmissionVerdict.admitted(headroomBytes: tightCap - wrPolarM4.components.total))

        // Low-KV GQA (QWLSAOperator) prices LSA sidecars and promotes M1-M4 .auto -> .polarNAX when .off overflows UMA:
        // 1) 32-aligned MH-Direct at 64K (<= mhOneStageCap: Polar skips coarse pool, saving 20% sidecar RAM).
        // 2) Unaligned GQA (sliceDim % 32 != 0, Rank-64 SVD) at 128K (Polar 34 B vs FP16 128 B pooled keys).
        let lsaCases: [(label: String, desc: QWModelDescriptor, ctx: Int)] = [
            ("mh64k", makeBaseDescriptor(layerTypes: Array(repeating: "full_attention", count: 8), headDim: 128), 65_536),
            ("svd128k", makeBaseDescriptor(layerTypes: Array(repeating: "full_attention", count: 8), headDim: 112), 131_072),
        ]
        for (label, lsaDesc, ctx) in lsaCases {
            let lsaOffM4 = try QWAdmissionPlan(
                descriptor: lsaDesc, contextTokens: ctx, kvDtype: .q4, scratchPerSeq: 0,
                workingSetCapBytes: 128 << 30, mzfMode: .off,
                isMetal4TensorCapable: false, supportsSimdgroupMMA: true
            )
            let lsaPolarM4 = try QWAdmissionPlan(
                descriptor: lsaDesc, contextTokens: ctx, kvDtype: .q4, scratchPerSeq: 0,
                workingSetCapBytes: 128 << 30, mzfMode: .polarNAX,
                isMetal4TensorCapable: false, supportsSimdgroupMMA: true
            )
            XCTAssertLessThan(lsaPolarM4.components.kvBytes, lsaOffM4.components.kvBytes, label)
            let lsaTightCap = (lsaOffM4.components.total + lsaPolarM4.components.total) / 2
            let lsaTightAutoM4 = try QWAdmissionPlan(
                descriptor: lsaDesc, contextTokens: ctx, kvDtype: .q4, scratchPerSeq: 0,
                workingSetCapBytes: lsaTightCap, mzfMode: .auto,
                isMetal4TensorCapable: false, supportsSimdgroupMMA: true
            )
            XCTAssertTrue(lsaTightAutoM4.m1m4UMAPromoted, label)
            XCTAssertEqual(lsaTightAutoM4.resolvedMZFMode, QWMZFMode.polarNAX, label)
            XCTAssertEqual(lsaTightAutoM4.admit(), QWAdmissionVerdict.admitted(headroomBytes: lsaTightCap - lsaPolarM4.components.total), label)
        }
    }
}
