// QWLayerKernel.swift — One layer kind's kernels.
//
// The plan resolves the dispatch. A layer's kind is read once, when the
// model is loaded, and the table it names is built once — the hot loop looks
// a kernel up instead of switching on the kind.

import Foundation
import Metal
import QWCore
import QWMTP

/// One layer kind's kernels.
public protocol QWLayerKernel: AnyObject, Sendable {
    /// The plan key this kernel serves.
    static var key: QWEnginePlan.LayerKernelKey { get }
    /// A kernel of this kind.
    static func make() -> any QWLayerKernel
    /// Encodes one layer of one decode step.
    func encodeDecode(_ context: QWLayerDecodeContext) throws
    /// Encodes one layer of one prefill chunk.
    func encodePrefillChunk(_ context: QWLayerPrefillContext) throws
}

/// The kernels a plan can name.
public enum QWLayerKernelRegistry {
    /// The kernel that serves a plan key, or nil when the plan names a kind
    /// this engine does not implement. A plan that names a kind nobody
    /// implements is a load-time error, never a silent fallback.
    public static func kernel(for key: QWEnginePlan.LayerKernelKey) -> (any QWLayerKernel.Type)? {
        switch key {
        case QWEnginePlan.LayerKernelKey(attention: .gdn, mlp: .dense, ple: false),
             QWEnginePlan.LayerKernelKey(attention: .kda, mlp: .dense, ple: false):
            return GDNLayerKernel.self
        case QWEnginePlan.LayerKernelKey(attention: .gdn, mlp: .moe, ple: false),
             QWEnginePlan.LayerKernelKey(attention: .kda, mlp: .moe, ple: false):
            return GDNMoELayerKernel.self
        case QWEnginePlan.LayerKernelKey(attention: .fullAttention, mlp: .dense, ple: false),
             QWEnginePlan.LayerKernelKey(attention: .qsaSparse, mlp: .dense, ple: false),
             QWEnginePlan.LayerKernelKey(attention: .mlaCompressed, mlp: .dense, ple: false):
            return FullAttentionLayerKernel.self
        case QWEnginePlan.LayerKernelKey(attention: .fullAttention, mlp: .moe, ple: false),
             QWEnginePlan.LayerKernelKey(attention: .qsaSparse, mlp: .moe, ple: false),
             QWEnginePlan.LayerKernelKey(attention: .mlaCompressed, mlp: .moe, ple: false):
            return MoELayerKernel.self
        case QWEnginePlan.LayerKernelKey(attention: .hcaCompressed, mlp: .dense, ple: false):
            return HCALayerKernel.self
        case QWEnginePlan.LayerKernelKey(attention: .hcaCompressed, mlp: .moe, ple: false):
            return HCAMoELayerKernel.self
        case QWEnginePlan.LayerKernelKey(attention: .shortConv, mlp: .dense, ple: false):
            return ShortConvLayerKernel.self
        case QWEnginePlan.LayerKernelKey(attention: .shortConv, mlp: .moe, ple: false):
            return ShortConvMoELayerKernel.self
        default:
            return nil
        }
    }

    /// The kernel each layer of a plan runs.
    /// The dispatch is resolved here, once, when the model is loaded. A plan
    /// that names a kind this engine does not implement is a load-time error.
    public static func resolve(plan: QWEnginePlan) throws -> [any QWLayerKernel] {
        try plan.layers.map { layer in
            let key = layer.kernelKey
            guard let kind = kernel(for: key) else {
                throw QWModuleError.notImplemented(
                    "no layer kernel for \(key.attention.rawValue)/\(key.mlp.rawValue) (ple=\(key.ple))")
            }
            return kind.make()
        }
    }

    /// The kernel each layer of a loaded model runs.
    /// The plan and the weights must agree about the kind: one says linear
    /// attention, the other says full attention, and the load fails loud.
    static func resolve(layers: [QWEngineDriver.LayerW],
                        plan: QWEnginePlan) throws -> [any QWLayerKernel] {
        guard plan.layers.count == layers.count else {
            throw QWEngineDriverError.state(
                "the plan names \(plan.layers.count) layers, the weights carry \(layers.count)")
        }
        let kernels = try resolve(plan: plan)
        let linearAttnKey = plan.gdnVectorDecay ? "kda" : "gdn"
        let fullAttnKey = plan.usesAnyMLA
            ? "mlaCompressed"
            : (plan.modelCapabilities.contains(.qsaIndexer) ? "qsaSparse" : "fullAttention")
        for (index, weights) in layers.enumerated() {
            let key = plan.layers[index].kernelKey
            // The plan and the weights must agree about the kind — the
            // attention mixer AND the MLP family: a plan that says `.moe`
            // against dense weights is a different model.
            let runtime: (attention: String, mlp: String) = switch weights.kind {
            case .gdn: (linearAttnKey, "dense")
            case .gdnMoe: (linearAttnKey, "moe")
            case .fullAttention: (fullAttnKey, "dense")
            case .moe: (fullAttnKey, "moe")
            case .hca: ("hcaCompressed", "dense")
            case .hcaMoe: ("hcaCompressed", "moe")
            case .shortConv: ("shortConv", "dense")
            case .shortConvMoe: ("shortConv", "moe")
            }
            guard runtime.attention == key.attention.rawValue,
                  runtime.mlp == key.mlp.rawValue else {
                throw QWEngineDriverError.state(
                    "layer \(index) is \(runtime.attention)/\(runtime.mlp) in the weights and "
                    + "\(key.attention.rawValue)/\(key.mlp.rawValue) in the plan")
            }
        }
        return kernels
    }
}

/// What a layer kernel needs to encode one decode step.
/// A value, not a reference: the step allocates nothing, so a kernel call
/// may not put one of these on the heap.
public struct QWLayerDecodeContext {
    /// The engine the layer belongs to.
    let driver: QWEngineDriver
    private let _enc: any MTLComputeCommandEncoder
    /// The encoder the step writes into (tracks `driver.activeEnc` when cold experts rotate the encoder).
    var enc: any MTLComputeCommandEncoder { driver.activeEnc ?? _enc }
    /// The session the step belongs to.
    let session: QWEngineSession
    /// The absolute position the step encodes.
    let position: Int
    /// The layer being encoded.
    let layer: Int
    /// The layer's weights.
    let weights: QWEngineDriver.LayerW
    /// Optional activation trace step index when `QW_TRACE_ACTIVATIONS=1`.
    let traceStep: Int?
    /// True when pre-layer DSpark target taps should be captured during decode.
    let seedDSparkTap: Bool

    init(driver: QWEngineDriver, enc: any MTLComputeCommandEncoder,
         session: QWEngineSession, position: Int, layer: Int, weights: QWEngineDriver.LayerW,
         traceStep: Int? = nil, seedDSparkTap: Bool = false) {
        self.driver = driver
        self._enc = enc
        self.session = session
        self.position = position
        self.layer = layer
        self.weights = weights
        self.traceStep = traceStep
        self.seedDSparkTap = seedDSparkTap
    }
}

/// What a layer kernel needs to encode one prefill chunk.
/// A value, for the same reason as the decode context.
public struct QWLayerPrefillContext {
    /// The engine the layer belongs to.
    let driver: QWEngineDriver
    private let _enc: any MTLComputeCommandEncoder
    /// The encoder the chunk writes into (tracks `driver.activeEnc` when cold experts rotate the encoder).
    var enc: any MTLComputeCommandEncoder { driver.activeEnc ?? _enc }
    /// The session the chunk belongs to.
    let session: QWEngineSession
    /// The absolute position the chunk starts at.
    let position: Int
    /// The layer being encoded.
    let layer: Int
    /// The layer's weights.
    let weights: QWEngineDriver.LayerW
    /// The rows in this chunk.
    let rows: Int
    /// Which prefill path the recurrent layers take.
    let mode: GDNPrefillMode
    /// Trailing tap capture sink + slice for this prefill chunk (DFlash2 or offline tap export).
    let tapCapture: (sink: QWTapCaptureSink, slice: QWDFlashConfig.PrefillCaptureSlice)?
    /// Optional activation trace step index when `QW_TRACE_ACTIVATIONS=1`.
    let traceStep: Int?
    /// True during layer-major streaming visits where only one layer is loaded at a time.
    let isIsolatedLayerVisit: Bool
    /// Optional DSpark prefill capture slice for pre-layer tap capture.
    let dsparkCapture: QWDSparkDrafter.PrefillCaptureSlice?

    init(driver: QWEngineDriver, enc: any MTLComputeCommandEncoder,
         session: QWEngineSession, position: Int, layer: Int, weights: QWEngineDriver.LayerW,
         rows: Int, mode: GDNPrefillMode,
         tapCapture: (sink: QWTapCaptureSink, slice: QWDFlashConfig.PrefillCaptureSlice)? = nil,
         traceStep: Int? = nil,
         isIsolatedLayerVisit: Bool = false,
         dsparkCapture: QWDSparkDrafter.PrefillCaptureSlice? = nil) {
        self.driver = driver
        self._enc = enc
        self.session = session
        self.position = position
        self.layer = layer
        self.weights = weights
        self.rows = rows
        self.mode = mode
        self.tapCapture = tapCapture
        self.traceStep = traceStep
        self.isIsolatedLayerVisit = isIsolatedLayerVisit
        self.dsparkCapture = dsparkCapture
    }
}
