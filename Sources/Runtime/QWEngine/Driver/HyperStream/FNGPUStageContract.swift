// FNGPUStageContract.swift — Domain-typed inter-stage contracts for QWHyperStreamRuntime.

import Foundation
import QWCore

/// Tensor width contract entering or exiting a HyperStream decoder stage.
public enum FNGPUStreamShape: Sendable, Equatable {
    case single(hidden: Int)
    case hyper(streams: Int, hidden: Int)

    public var hidden: Int {
        switch self {
        case .single(let h), .hyper(_, let h): return h
        }
    }

    public var streams: Int {
        switch self {
        case .single: return 1
        case .hyper(let c, _): return c
        }
    }

    public var width: Int { streams * hidden }
}

/// Activation coordinate domain expected across adjacent HyperStream stages.
public enum FNGPUActivationDomain: Sendable, Equatable {
    case linear
    case fwht32

    public static func forWeightBasis(rotatesActivations: Bool) -> FNGPUActivationDomain {
        rotatesActivations ? .fwht32 : .linear
    }
}

/// Fused FP16 precast handoff state across `hcMix` and matrix-consuming stages (`naxX16`).
public enum FNGPUPrecastState: Sendable, Equatable {
    case none
    case f16
}

/// Explicit boundary contract for a single stage inside one HyperStream layer pass.
public struct FNGPUStageContract: Sendable, Equatable {
    public let stage: String
    public let inputShape: FNGPUStreamShape
    public let outputShape: FNGPUStreamShape
    public let inputDomain: FNGPUActivationDomain
    public let outputDomain: FNGPUActivationDomain
    public let precastIn: FNGPUPrecastState
    public let precastOut: FNGPUPrecastState

    public init(
        stage: String,
        inputShape: FNGPUStreamShape,
        outputShape: FNGPUStreamShape,
        inputDomain: FNGPUActivationDomain,
        outputDomain: FNGPUActivationDomain,
        precastIn: FNGPUPrecastState,
        precastOut: FNGPUPrecastState
    ) {
        self.stage = stage
        self.inputShape = inputShape
        self.outputShape = outputShape
        self.inputDomain = inputDomain
        self.outputDomain = outputDomain
        self.precastIn = precastIn
        self.precastOut = precastOut
    }
}

/// Builds and validates domain/precast handoff invariants across HyperStream layers at init time.
public enum FNGPULayerStageGraph {
    /// Returns the ordered stage contracts for `layerIndex`, throwing `FNGPUError.unsupportedStageContract` if invalid.
    public static func stages(
        descriptor d: QWModelDescriptor,
        layerIndex: Int,
        rotatesActivations: Bool,
        supportsNaxPrecast: Bool
    ) throws -> [FNGPUStageContract] {
        guard d.hidden > 0, let hc = d.hcCount, hc > 1, let lowrank = d.hcLowrank, lowrank > 0 else {
            throw FNGPUError.unsupportedStageContract("layer \(layerIndex): invalid hyper_connections geometry")
        }
        let isFull = d.isFullAttention(layerIndex)
        if !isFull {
            guard d.gdnHeadDim == 128 else {
                throw FNGPUError.unsupportedStageContract(
                    "layer \(layerIndex): linear_attn head_dim=\(d.gdnHeadDim) unsupported (expected 128)"
                )
            }
        } else {
            guard d.headDim == 256 else {
                throw FNGPUError.unsupportedStageContract(
                    "layer \(layerIndex): self_attn head_dim=\(d.headDim) unsupported (expected 256)"
                )
            }
            guard d.kvHeads > 0, d.qHeads % d.kvHeads == 0 else {
                throw FNGPUError.unsupportedStageContract(
                    "layer \(layerIndex): invalid GQA heads=\(d.qHeads) kvHeads=\(d.kvHeads)"
                )
            }
            if let ixHeads = d.indexerHeads {
                guard d.indexerKvHeads != nil,
                      let ixDim = d.indexerHeadDim,
                      let ixCompress = d.indexerCompressRatio,
                      let ixBudget = d.indexerBudget,
                      ixCompress == 4, ixBudget / ixCompress == 512,
                      ixDim > 0 && ixDim <= 256 && ixDim % 32 == 0,
                      ixHeads * ixDim <= 4096 else {
                    throw FNGPUError.unsupportedStageContract(
                        "layer \(layerIndex): HyperStream self_attn QSA requires compress=4, topK=512, headDim<=256, idxH*idxD<=4096"
                    )
                }
            }
        }
        let isMoE = d.numExperts != nil && d.moeIntermediate != nil
            && d.sharedExpertIntermediate != nil && d.expertsPerTok != nil
        let isDense = d.numExperts == nil && (d.denseIntermediate ?? 0) > 0 && ((d.denseIntermediate ?? 0) % 32 == 0)
        guard isMoE || isDense else {
            throw FNGPUError.unsupportedStageContract(
                "layer \(layerIndex): HyperStream requires MoE or 32-aligned dense MLP geometry"
            )
        }
        let h = d.hidden
        let domain = FNGPUActivationDomain.forWeightBasis(rotatesActivations: rotatesActivations)
        let precast: FNGPUPrecastState = supportsNaxPrecast ? .f16 : .none
        var list: [FNGPUStageContract] = []
        if d.pleModuleIndices.contains(layerIndex) {
            list.append(FNGPUStageContract(
                stage: "ple",
                inputShape: .hyper(streams: hc, hidden: h), outputShape: .hyper(streams: hc, hidden: h),
                inputDomain: .linear, outputDomain: .linear,
                precastIn: .none, precastOut: .none
            ))
        }
        list.append(FNGPUStageContract(
            stage: "attn_hc",
            inputShape: .hyper(streams: hc, hidden: h), outputShape: .single(hidden: h),
            inputDomain: .linear, outputDomain: domain,
            precastIn: .none, precastOut: precast
        ))
        let attnStage = isFull ? (d.indexerHeads != nil ? "qsa_attention" : "full_attention") : "gdn"
        list.append(FNGPUStageContract(
            stage: attnStage,
            inputShape: .single(hidden: h), outputShape: .single(hidden: h),
            inputDomain: domain, outputDomain: .linear,
            precastIn: precast, precastOut: .none
        ))
        list.append(FNGPUStageContract(
            stage: "mlp_hc",
            inputShape: .hyper(streams: hc, hidden: h), outputShape: .single(hidden: h),
            inputDomain: .linear, outputDomain: domain,
            precastIn: .none, precastOut: precast
        ))
        list.append(FNGPUStageContract(
            stage: isMoE ? "moe" : "dense_mlp",
            inputShape: .single(hidden: h), outputShape: .single(hidden: h),
            inputDomain: domain, outputDomain: .linear,
            precastIn: precast, precastOut: .none
        ))
        try validateHandoffs(list, layerIndex: layerIndex)
        return list
    }

    /// Validates stage contracts across every decoder layer in `descriptor`.
    public static func validate(
        descriptor d: QWModelDescriptor,
        rotatesActivations: Bool,
        supportsNaxPrecast: Bool
    ) throws {
        guard d.numLayers > 0 else {
            throw FNGPUError.unsupportedStageContract("descriptor must declare at least 1 layer")
        }
        for i in 0..<d.numLayers {
            _ = try stages(
                descriptor: d, layerIndex: i,
                rotatesActivations: rotatesActivations,
                supportsNaxPrecast: supportsNaxPrecast
            )
        }
    }

    private static func validateHandoffs(_ stages: [FNGPUStageContract], layerIndex: Int) throws {
        for (idx, cur) in stages.enumerated() where idx > 0 {
            let prev = stages[idx - 1]
            let isResidualBoundary = cur.stage == "attn_hc" || cur.stage == "mlp_hc"
            if !isResidualBoundary {
                guard prev.outputShape == cur.inputShape,
                      prev.outputDomain == cur.inputDomain,
                      prev.precastOut == cur.precastIn else {
                    throw FNGPUError.unsupportedStageContract(
                        "layer \(layerIndex): incompatible handoff \(prev.stage) -> \(cur.stage)"
                    )
                }
            } else {
                guard cur.inputDomain == .linear, cur.precastIn == .none else {
                    throw FNGPUError.unsupportedStageContract(
                        "layer \(layerIndex): residual boundary \(cur.stage) requires linear domain"
                    )
                }
            }
        }
    }
}
