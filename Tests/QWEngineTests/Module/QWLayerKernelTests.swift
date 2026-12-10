// QWLayerKernelTests.swift — The layer-kind dispatch and the third module.
//
// These tests never touch a model pack: the third module is a toy whose
// plan is built from a descriptor, and the registry is pure.

import XCTest
import QWCore
import QWHyperPLE
import QWHead
@testable import QWEngine

final class QWLayerKernelTests: XCTestCase {
    /// The kinds this engine serves. Everything else is absent on purpose:
    /// a kernel that runs the wrong numerics is worse than no kernel.
    private static let served: Set<QWEnginePlan.LayerKernelKey> = [
        .init(attention: .gdn, mlp: .dense, ple: false),
        .init(attention: .gdn, mlp: .moe, ple: false),
        .init(attention: .kda, mlp: .dense, ple: false),
        .init(attention: .kda, mlp: .moe, ple: false),
        .init(attention: .fullAttention, mlp: .dense, ple: false),
        .init(attention: .fullAttention, mlp: .moe, ple: false),
        .init(attention: .qsaSparse, mlp: .dense, ple: false),
        .init(attention: .qsaSparse, mlp: .moe, ple: false),
        .init(attention: .mlaCompressed, mlp: .dense, ple: false),
        .init(attention: .mlaCompressed, mlp: .moe, ple: false),
        .init(attention: .hcaCompressed, mlp: .dense, ple: false),
        .init(attention: .hcaCompressed, mlp: .moe, ple: false),
        .init(attention: .shortConv, mlp: .dense, ple: false),
        .init(attention: .shortConv, mlp: .moe, ple: false),
    ]

    func testEveryKindIsEitherServedOrAbsent() {
        // The lists are derived from the kinds themselves, so a kind added
        // later cannot slip past: it must be served or it must be absent.
        for attention in QWEnginePlan.LayerAttentionKind.allCases {
            for mlp in QWEnginePlan.LayerMLPKind.allCases {
                for ple in [false, true] {
                    let key = QWEnginePlan.LayerKernelKey(attention: attention, mlp: mlp, ple: ple)
                    let kernel = QWLayerKernelRegistry.kernel(for: key)
                    if Self.served.contains(key) {
                        XCTAssertNotNil(kernel,
                                        "no kernel registered for \(key.attention.rawValue)/\(key.mlp.rawValue)")
                    } else {
                        XCTAssertNil(kernel,
                                     "a kernel is registered for \(key.attention.rawValue)/\(key.mlp.rawValue)")
                    }
                }
            }
        }
    }

    func testThePlanTimeResolutionServesQSAPlans() throws {
        let qsaPlan = try ToyModule.makePlan(hidden: 64, layers: 2, kvStorageMode: "f32",
                                             capabilities: [.qsaIndexer])
        XCTAssertEqual(qsaPlan.layers.first?.attention, .qsaSparse)
        let kernels = try QWLayerKernelRegistry.resolve(plan: qsaPlan)
        XCTAssertEqual(kernels.count, qsaPlan.layers.count)
    }

    func testThePlanTimeResolutionServesAPlanTheEngineCanServe() throws {
        let plan = try ToyModule.makePlan(hidden: 64, layers: 2, kvStorageMode: "f32")
        let kernels = try QWLayerKernelRegistry.resolve(plan: plan)
        XCTAssertEqual(kernels.count, plan.layers.count)
    }

    func testThirdModuleWithNoGDNLoadsAndDecodes() throws {
        // A toy Llama-style config: 4 layers, all full attention.
        let module = try ToyModule.make(hidden: 64, layers: 4, kvStorageMode: "f32")
        let state = module.makeSessionState()
        _ = module.encodePrefill(state, tokens: [1, 2, 3], chunk: 0..<3, runsHead: true)
        let token = module.encodeDecodeStep(state, token: 3, position: 3)
        XCTAssertGreaterThanOrEqual(token, 0)
        XCTAssertLessThan(token, module.plan.vocab)
        XCTAssertEqual(ToyModule.supportedKVStorageModes, ["f32"],
                       "the toy module must declare a KV mode the dense model lacks")
    }

    func testTheThirdModulesPlanHasNoGDNAtAll() throws {
        let module = try ToyModule.make(hidden: 64, layers: 4, kvStorageMode: "f32")
        XCTAssertEqual(module.plan.layers.count, 4)
        for layer in module.plan.layers {
            XCTAssertEqual(layer.attention, .fullAttention)
            XCTAssertEqual(layer.mlp, .dense)
            XCTAssertFalse(layer.hasPLE)
        }
        // Its layers resolve through the production registry.
        XCTAssertEqual(module.layerKernels.count, 4)
        for kernel in module.layerKernels {
            XCTAssertEqual(type(of: kernel).key.attention, .fullAttention)
        }
    }

    func testTheThirdModulesLayersDecideItsOutput() throws {
        // The plan drives the numerics: a deeper toy answers differently.
        let shallow = try ToyModule.make(hidden: 64, layers: 2, kvStorageMode: "f32")
        let deep = try ToyModule.make(hidden: 64, layers: 6, kvStorageMode: "f32")
        let shallowState = shallow.makeSessionState()
        let deepState = deep.makeSessionState()
        _ = shallow.encodePrefill(shallowState, tokens: [1, 2, 3], chunk: 0..<3, runsHead: true)
        _ = deep.encodePrefill(deepState, tokens: [1, 2, 3], chunk: 0..<3, runsHead: true)
        let shallowToken = shallow.encodeDecodeStep(shallowState, token: 3, position: 3)
        let deepToken = deep.encodeDecodeStep(deepState, token: 3, position: 3)
        XCTAssertNotEqual(shallowToken, deepToken,
                          "the layer count must reach the module's output")
    }

    func testTheDenseEngineResolvesItsKernelsAtPlanTime() throws {
        // The 27B plan names GDN and full attention; both have kernels, and
        // the table is built once when the model is loaded.
        let plan = try QWEnginePlan(geometry: QWModelGeometry.qwen38_27b, modelId: "toy",
                                    geometryDigest: "d", prefillChunkRows: 512,
                                    kvStorageMode: "f16")
        let kernels = try QWLayerKernelRegistry.resolve(plan: plan)
        XCTAssertEqual(kernels.count, plan.layers.count)
        XCTAssertEqual(kernels.count, QWModelGeometry.qwen38_27b.numLayers)
    }

    func testLayerStackScheduleAndRollbackRing() throws {
        let densePlan = try QWEnginePlan(geometry: QWModelGeometry.qwen38_27b, modelId: "toy-27b",
                                         geometryDigest: "d", prefillChunkRows: 512,
                                         kvStorageMode: "f16")
        XCTAssertEqual(densePlan.layers.count, QWModelGeometry.qwen38_27b.numLayers)
        XCTAssertTrue(densePlan.layers.allSatisfy { $0.mlp == .dense && !$0.hasPLE })
        XCTAssertEqual(QWLayerStackSchedule.decodeCuts(slotCount: densePlan.layers.count, hasPLE: false),
                       [0, densePlan.layers.count])
        XCTAssertEqual(QWLayerStackSchedule.stepOrder(chunkHasPLE: [false]), [[.commit]])
        XCTAssertTrue(QWFourSlotRollbackRing.supportsWindow(4))
        XCTAssertTrue(QWFourSlotRollbackRing.supportsWindow(8))
        XCTAssertFalse(QWFourSlotRollbackRing.supportsWindow(9))
    }

    func testHyperStreamLayerKindValidationAcceptsPLEPlans() throws {
        func makeHyperPlan(
            capabilities: Set<QWModelDescriptor.Capability>,
            pleLayerIds: [Int],
            hybridMLAConfig: QWModelDescriptor.HybridMLAConfig? = nil
        ) throws -> QWEnginePlan {
            let desc = QWModelDescriptor(
                family: .qwen38Dense, modelType: "qwen4_exp", capabilities: capabilities,
                hidden: 64, vocab: 32, denseIntermediate: 128, numLayers: 2,
                layerTypes: ["linear_attention", "full_attention"],
                fullAttentionInterval: 2, rmsEps: 1e-6, maxPositionEmbeddings: 2048,
                qHeads: 4, kvHeads: 2, headDim: 16, attnOutputGate: false,
                partialRotaryFactor: 1.0, ropeTheta: 10000,
                indexerHeads: 4, indexerKvHeads: 1, indexerHeadDim: 128,
                indexerBudget: 512, indexerCompressRatio: 4,
                numExperts: 8, expertsPerTok: 2, moeIntermediate: 64,
                sharedExpertIntermediate: 64, expertGateType: "sigmoid",
                hcCount: 4, hcLowrank: 32,
                gdnQKHeads: 2, gdnVHeads: 4, gdnHeadDim: 16, gdnQKVChannels: 64,
                gdnZChannels: 64, gdnConvKernel: 4,
                pleLayerIds: pleLayerIds, pleEmbedDim: 64, pleConvKernel: 2,
                ngramSize: 2, headsPerNgram: 1, ngramVocabSizeBase: 32,
                makeNgramVocabDivisibleBy: 1, splitNgramParts: nil,
                mtpLayers: 0, mtpUseDedicatedEmbeddings: false, eosTokenId: 0,
                hybridMLAConfig: hybridMLAConfig
            )
            return try QWEnginePlan(geometry: QWModelGeometry(descriptor: desc), modelId: "toy-hyper-ple",
                                    geometryDigest: "d", prefillChunkRows: 8, kvStorageMode: "q4")
        }

        let plePlan = try makeHyperPlan(capabilities: [.moe, .qsaIndexer, .hyperConnections, .ple], pleLayerIds: [1, 2])
        XCTAssertTrue(plePlan.layers.allSatisfy { $0.hasPLE })
        XCTAssertThrowsError(try QWLayerKernelRegistry.resolve(plan: plePlan))
        XCTAssertNoThrow(try QWHyperStreamRuntime.validateLayerKinds(plan: plePlan))

        let mlaCfg = QWModelDescriptor.HybridMLAConfig(
            qHeads: 4, qLoraRank: 32, kvLoraRank: 32,
            qkNopeHeadDim: 16, qkRopeHeadDim: 16, vHeadDim: 16
        )
        let mlaPlan = try makeHyperPlan(capabilities: [.moe], pleLayerIds: [], hybridMLAConfig: mlaCfg)
        XCTAssertThrowsError(try QWHyperStreamRuntime.validateLayerKinds(plan: mlaPlan))
    }
}
