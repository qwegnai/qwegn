// FNGPUHostConvergenceTests.swift — Deterministic tests for HyperStream budgets and stage contracts.
import XCTest
import QWCore
@testable import QWEngine

final class FNGPUHostConvergenceTests: XCTestCase {
    private static func makeHyperStreamDescriptor(
        hidden: Int = 2560,
        denseIntermediate: Int? = nil,
        numLayers: Int = 48,
        hcCount: Int? = 4,
        hcLowrank: Int? = 320,
        indexerHeads: Int? = 4,
        indexerKvHeads: Int? = 1,
        indexerHeadDim: Int? = 128,
        indexerBudget: Int? = 2048,
        indexerCompressRatio: Int? = 4,
        numExperts: Int? = 512,
        expertsPerTok: Int? = 10,
        moeIntermediate: Int? = 640,
        sharedExpertIntermediate: Int? = 640,
        gdnVHeads: Int = 48,
        gdnHeadDim: Int = 128,
        gdnQKVChannels: Int = 8192,
        gdnZChannels: Int = 6144,
        headDim: Int = 256,
        qHeads: Int = 24,
        pleLayerIds: [Int]? = [4],
        pleEmbedDim: Int? = 2560
    ) -> QWModelDescriptor {
        let types = (0..<numLayers).map { ($0 + 1) % 4 == 0 ? "full_attention" : "linear_attention" }
        return QWModelDescriptor(
            family: numExperts == nil ? .qwen4Dense : .qwen38FlashNext,
            modelType: numExperts == nil ? "qwen4_text" : "qwen4_exp",
            capabilities: [.mtp],
            hidden: hidden, vocab: 248320,
            denseIntermediate: denseIntermediate, numLayers: numLayers,
            layerTypes: types, fullAttentionInterval: 4, rmsEps: 1e-6,
            maxPositionEmbeddings: 262_144,
            qHeads: qHeads, kvHeads: 2, headDim: headDim,
            attnOutputGate: true, partialRotaryFactor: 0.25, ropeTheta: 1e7,
            indexerHeads: indexerHeads, indexerKvHeads: indexerKvHeads, indexerHeadDim: indexerHeadDim,
            indexerBudget: indexerBudget, indexerCompressRatio: indexerCompressRatio,
            numExperts: numExperts, expertsPerTok: expertsPerTok, moeIntermediate: moeIntermediate,
            sharedExpertIntermediate: sharedExpertIntermediate, expertGateType: nil,
            hcCount: hcCount, hcLowrank: hcLowrank,
            gdnQKHeads: 16, gdnVHeads: gdnVHeads, gdnHeadDim: gdnHeadDim,
            gdnQKVChannels: gdnQKVChannels, gdnZChannels: gdnZChannels, gdnConvKernel: 4,
            pleLayerIds: pleLayerIds, pleEmbedDim: pleEmbedDim, pleConvKernel: 4,
            ngramSize: 3, headsPerNgram: 4, ngramVocabSizeBase: 1024,
            makeNgramVocabDivisibleBy: 64, splitNgramParts: nil,
            mtpLayers: 1, mtpUseDedicatedEmbeddings: false, eosTokenId: 248044
        )
    }

    func testScratchBudgetScalesMonotonicallyWithGeometry() {
        let tiny = Self.makeHyperStreamDescriptor(
            hidden: 512, numLayers: 4, hcLowrank: 64, numExperts: 16, expertsPerTok: 4,
            moeIntermediate: 256, sharedExpertIntermediate: 256, gdnVHeads: 8,
            gdnQKVChannels: 2048, gdnZChannels: 1024, qHeads: 8, pleLayerIds: [4], pleEmbedDim: 512
        )
        let med35B = Self.makeHyperStreamDescriptor(
            hidden: 2048, numLayers: 40, hcLowrank: 256, numExperts: 256, expertsPerTok: 8,
            moeIntermediate: 512, sharedExpertIntermediate: 512, gdnVHeads: 32,
            gdnQKVChannels: 6144, gdnZChannels: 4096, qHeads: 16, pleLayerIds: [4], pleEmbedDim: 2048
        )
        let largeFlash = Self.makeHyperStreamDescriptor()

        let tinyPrefill = FNGPUScratch.MemoryBudget.prefillActivationBytes(descriptor: tiny, maxRows: 512, capacity: 4096)
        let medPrefill = FNGPUScratch.MemoryBudget.prefillActivationBytes(descriptor: med35B, maxRows: 512, capacity: 4096)
        let largePrefill = FNGPUScratch.MemoryBudget.prefillActivationBytes(descriptor: largeFlash, maxRows: 512, capacity: 4096)
        XCTAssertLessThan(tinyPrefill, medPrefill)
        XCTAssertLessThan(medPrefill, largePrefill)

        let tinyBase = FNGPUScratch.MemoryBudget.arenaBaseScratchBytes(descriptor: tiny, hasMTP: true, capacity: 4096)
        let medBase = FNGPUScratch.MemoryBudget.arenaBaseScratchBytes(descriptor: med35B, hasMTP: true, capacity: 4096)
        let largeBase = FNGPUScratch.MemoryBudget.arenaBaseScratchBytes(descriptor: largeFlash, hasMTP: true, capacity: 4096)
        XCTAssertLessThanOrEqual(tinyBase, medBase)
        XCTAssertLessThan(medBase, largeBase)
        XCTAssertLessThan(medBase, 1344 << 20)

        let tinyBatch = FNGPUScratch.MemoryBudget.batchArenaBytes(descriptor: tiny, capacity: 4096)
        let medBatch = FNGPUScratch.MemoryBudget.batchArenaBytes(descriptor: med35B, capacity: 4096)
        let largeBatch = FNGPUScratch.MemoryBudget.batchArenaBytes(descriptor: largeFlash, capacity: 4096)
        XCTAssertLessThanOrEqual(tinyBatch, medBatch)
        XCTAssertLessThan(medBatch, largeBatch)
        XCTAssertLessThan(medBatch, 512 << 20)
    }

    func testEstimateHyperStreamContextMemoryUsesGeometryBudget() {
        let med35B = Self.makeHyperStreamDescriptor(
            hidden: 2048, numLayers: 40, hcLowrank: 256, numExperts: 256, expertsPerTok: 8,
            moeIntermediate: 512, sharedExpertIntermediate: 512, gdnVHeads: 32,
            gdnQKVChannels: 6144, gdnZChannels: 4096, qHeads: 16, pleLayerIds: [4], pleEmbedDim: 2048
        )
        let est = QWEngineDriver.estimateContextMemory(
            descriptor: med35B, contextTokens: 8192, kvMode: .f16, mtpDrafts: 3, mtpBackend: "mtp"
        )
        let hostCaps = QWEngineDriver.currentHostMZFHardwareCaps
        let effMZF = QWMZFPolicy.resolvedMode(
            descriptor: med35B, requested: .auto,
            isMetal4TensorCapable: hostCaps.isMetal4TensorCapable,
            supportsSimdgroupMMA: hostCaps.supportsSimdgroupMMA
        )
        let expectedFixed = QWHyperStreamRuntime.fixedRuntimeScratchBytes(
            descriptor: med35B, hasMTP: true, hasDFlash: false, dflashScratchBytes: 0,
            capacity: 8192, mzfMode: effMZF
        )
        let expectedPrefill = QWHyperStreamRuntime.prefillActivationBytes(
            descriptor: med35B, maxRows: 512, capacity: 8192
        )
        XCTAssertGreaterThanOrEqual(est.scratchAndStateBytes, expectedFixed + expectedPrefill)
    }

    func testStageGraphValidatesRotatedAndStandardBasesAndPrecastElision() throws {
        let desc = Self.makeHyperStreamDescriptor(hidden: 2048, numLayers: 4, pleLayerIds: [4])

        // GDN layer with PLE on layer 3 (1-based id 4 -> index 3) + QSA on index 3: test index 0 (GDN) & index 3 (QSA + PLE).
        let rotNaxGDN = try FNGPULayerStageGraph.stages(
            descriptor: desc, layerIndex: 0, rotatesActivations: true, supportsNaxPrecast: true
        )
        XCTAssertEqual(rotNaxGDN.map(\.stage), ["attn_hc", "gdn", "mlp_hc", "moe"])
        XCTAssertEqual(rotNaxGDN[0].inputShape, .hyper(streams: 4, hidden: 2048))
        XCTAssertEqual(rotNaxGDN[0].outputShape, .single(hidden: 2048))
        XCTAssertEqual(rotNaxGDN[0].outputDomain, .fwht32)
        XCTAssertEqual(rotNaxGDN[0].precastOut, .f16)
        XCTAssertEqual(rotNaxGDN[1].inputDomain, .fwht32)
        XCTAssertEqual(rotNaxGDN[1].precastIn, .f16)
        XCTAssertEqual(rotNaxGDN[1].outputDomain, .linear)

        let stdM1QSA = try FNGPULayerStageGraph.stages(
            descriptor: desc, layerIndex: 3, rotatesActivations: false, supportsNaxPrecast: false
        )
        XCTAssertEqual(stdM1QSA.map(\.stage), ["ple", "attn_hc", "qsa_attention", "mlp_hc", "moe"])
        XCTAssertEqual(stdM1QSA[0].outputDomain, .linear)
        XCTAssertEqual(stdM1QSA[1].outputDomain, .linear)
        XCTAssertEqual(stdM1QSA[1].precastOut, .none)
        XCTAssertEqual(stdM1QSA[2].precastIn, .none)
    }

    func testStageGraphRejectsInvalidHyperStreamGeometry() {
        let badHC = Self.makeHyperStreamDescriptor(hcCount: 1)
        XCTAssertThrowsError(try FNGPULayerStageGraph.validate(descriptor: badHC, rotatesActivations: true, supportsNaxPrecast: true)) { err in
            guard case FNGPUError.unsupportedStageContract = err else { return XCTFail("unexpected error \(err)") }
        }

        let badGDN = Self.makeHyperStreamDescriptor(gdnHeadDim: 64)
        XCTAssertThrowsError(try FNGPULayerStageGraph.validate(descriptor: badGDN, rotatesActivations: true, supportsNaxPrecast: true)) { err in
            guard case FNGPUError.unsupportedStageContract = err else { return XCTFail("unexpected error \(err)") }
        }

        let badHeadDim = Self.makeHyperStreamDescriptor(headDim: 128)
        XCTAssertThrowsError(try FNGPULayerStageGraph.validate(descriptor: badHeadDim, rotatesActivations: true, supportsNaxPrecast: true)) { err in
            guard case FNGPUError.unsupportedStageContract = err else { return XCTFail("unexpected error \(err)") }
        }

        let noMoE = Self.makeHyperStreamDescriptor(numExperts: nil, expertsPerTok: nil, moeIntermediate: nil)
        XCTAssertThrowsError(try FNGPULayerStageGraph.validate(descriptor: noMoE, rotatesActivations: true, supportsNaxPrecast: true)) { err in
            guard case FNGPUError.unsupportedStageContract = err else { return XCTFail("unexpected error \(err)") }
        }

        let unalignedDense = Self.makeHyperStreamDescriptor(
            denseIntermediate: 100, numExperts: nil, expertsPerTok: nil, moeIntermediate: nil
        )
        XCTAssertThrowsError(try FNGPULayerStageGraph.validate(descriptor: unalignedDense, rotatesActivations: true, supportsNaxPrecast: true)) { err in
            guard case FNGPUError.unsupportedStageContract = err else { return XCTFail("unexpected error \(err)") }
        }
    }

    func testStageGraphValidatesDenseMLPAndNonQSAFullAttention() throws {
        let denseQSA = Self.makeHyperStreamDescriptor(
            hidden: 4096, denseIntermediate: 12288, numLayers: 4,
            numExperts: nil, expertsPerTok: nil, moeIntermediate: nil, sharedExpertIntermediate: nil,
            pleLayerIds: [4], pleEmbedDim: 4096
        )
        let denseGDN = try FNGPULayerStageGraph.stages(
            descriptor: denseQSA, layerIndex: 0, rotatesActivations: true, supportsNaxPrecast: true
        )
        XCTAssertEqual(denseGDN.map(\.stage), ["attn_hc", "gdn", "mlp_hc", "dense_mlp"])
        let denseAttnQSA = try FNGPULayerStageGraph.stages(
            descriptor: denseQSA, layerIndex: 3, rotatesActivations: true, supportsNaxPrecast: true
        )
        XCTAssertEqual(denseAttnQSA.map(\.stage), ["ple", "attn_hc", "qsa_attention", "mlp_hc", "dense_mlp"])

        let denseNoQSA = Self.makeHyperStreamDescriptor(
            hidden: 4096, denseIntermediate: 12288, numLayers: 4,
            indexerHeads: nil, indexerKvHeads: nil, indexerHeadDim: nil,
            indexerBudget: nil, indexerCompressRatio: nil,
            numExperts: nil, expertsPerTok: nil, moeIntermediate: nil, sharedExpertIntermediate: nil,
            pleLayerIds: [4], pleEmbedDim: 4096
        )
        let denseAttnFull = try FNGPULayerStageGraph.stages(
            descriptor: denseNoQSA, layerIndex: 3, rotatesActivations: true, supportsNaxPrecast: true
        )
        XCTAssertEqual(denseAttnFull.map(\.stage), ["ple", "attn_hc", "full_attention", "mlp_hc", "dense_mlp"])

        let smallDense = Self.makeHyperStreamDescriptor(
            hidden: 1024, denseIntermediate: 2048, numLayers: 4,
            indexerHeads: nil, indexerKvHeads: nil, indexerHeadDim: nil,
            indexerBudget: nil, indexerCompressRatio: nil,
            numExperts: nil, expertsPerTok: nil, moeIntermediate: nil, sharedExpertIntermediate: nil,
            pleLayerIds: nil, pleEmbedDim: nil
        )
        let smallPrefill = FNGPUScratch.MemoryBudget.prefillActivationBytes(descriptor: smallDense, maxRows: 512, capacity: 4096)
        let largePrefill = FNGPUScratch.MemoryBudget.prefillActivationBytes(descriptor: denseNoQSA, maxRows: 512, capacity: 4096)
        XCTAssertLessThan(smallPrefill, largePrefill)

        let moeNoQSA = Self.makeHyperStreamDescriptor(
            hidden: 2048, numLayers: 4,
            indexerHeads: nil, indexerKvHeads: nil, indexerHeadDim: nil,
            indexerBudget: nil, indexerCompressRatio: nil,
            pleLayerIds: [4], pleEmbedDim: 2048
        )
        let moeAttnFull = try FNGPULayerStageGraph.stages(
            descriptor: moeNoQSA, layerIndex: 3, rotatesActivations: true, supportsNaxPrecast: true
        )
        XCTAssertEqual(moeAttnFull.map(\.stage), ["ple", "attn_hc", "full_attention", "mlp_hc", "moe"])
    }
}
