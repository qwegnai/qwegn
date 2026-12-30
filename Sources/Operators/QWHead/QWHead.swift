// QWHead.swift — C15 encoder: split-K LM-head GEMV (raced S) + greedy
// argmax (two-stage deterministic — no 64-bit atomics exist on this
// toolchain, measured; see qwg_head_argmax's law). The distribution path
// (T>0) is QWSampler on the CPU-mapped logits (spec 15 race, DECISIONS).
//
// ENCODER NEVER ALLOCATES (C09 steady-state law): y
// scratch is a caller-owned QWTensorValue; size via yElems.
import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWGEMM

public enum QWHeadError: Error, CustomStringConvertible {
    case badShape(String)
    /// A path that reads the incumbent's container was handed the family's.
    /// Refused BY NAME: the two layouts differ, and the incumbent's kernel
    /// would read the family's blocks as if they were its own.
    case unsupportedContainer(String)
    public var description: String {
        switch self {
        case .badShape(let s): return "QWHeadError badShape: \(s)"
        case .unsupportedContainer(let s): return "QWHeadError unsupportedContainer: \(s)"
        }
    }
}

public typealias QWHeadWeight = QWWeightView

public enum QWHeadStorage: Sendable {
    case f16(QWTensorValue)
    case bf16(QWTensorValue)
    case q4g(QWHeadWeight)

    /// Loaded LM-head container label reported in startup telemetry and banners.
    public var formatName: String {
        switch self {
        case .f16: return "F16"
        case .bf16: return "BF16"
        case .q4g(let weight): return weight.formatName
        }
    }

    /// Effective storage bits per weight element for LM-head DRAM bandwidth modeling.
    public var bitsPerWeight: Double {
        switch self {
        case .f16, .bf16:
            return 16.0
        case .q4g(let weight):
            let k = max(1, weight.k)
            return 8.0 * Double(weight.containerKind.rowBytes(k: k)) / Double(k)
        }
    }

    /// Maximum batched greedy-argmax rows the loaded LM head executes in a single weight pass.
    public func singlePassMaxRows(vocab: Int = 0) -> Int {
        guard vocab < (1 << 24) else { return 8 }
        if case .q4g(let weight) = self {
            if weight.isSHVQ || weight.isInt8NAX || weight.isSWAR
                || weight.isIncumbentContainer || (weight.bits == 4 && weight.groupSize == 32) {
                return 16
            }
            return 8
        }
        return 16
    }
}

public final class QWHead {
    public static let rowsPerTG = 8

    public let geometry: QWModelGeometry
    internal let hal: QWHal
    private let psoGemvArgmax: any MTLComputePipelineState
    private let psoArgmax: any MTLComputePipelineState
    private let psoArgmaxChecked: any MTLComputePipelineState
    private let psoArgmaxSoftcap: any MTLComputePipelineState
    private let psoArgmaxFin: any MTLComputePipelineState
    private let psoMultiMax: any MTLComputePipelineState
    private let psoSoftcap: any MTLComputePipelineState
    private let f2plan: QWGemmPlan

    public init(hal: QWHal, geometry: QWModelGeometry) throws {
        self.geometry = geometry
        self.hal = hal
        self.psoGemvArgmax = try hal.pipeline("qwg_head_gemv_q4g_argmax")
        self.psoArgmax = try hal.pipeline("qwg_head_argmax")
        self.psoArgmaxChecked = try hal.pipeline("qwg_mtp_argmax_target_checked")
        self.psoArgmaxSoftcap = try hal.pipeline("qwg_head_argmax_softcap")
        self.psoArgmaxFin = try hal.pipeline("qwg_head_argmax_fin")
        self.psoMultiMax = try hal.pipeline("qwg_multimax_f32")
        self.psoSoftcap = try hal.pipeline("qwg_head_softcap_f32")
        self.f2plan = QWGemm.plan(QWGemmShape(m: 1, n: geometry.vocab, k: geometry.hidden),
                                  dtype: .q4g, epi: .none, vocab: geometry.vocab)
    }

    public static func yElems(_ N: Int) -> Int { N }                       // f32
    public static func argmaxSlots(_ N: Int) -> Int { (N + 255) / 256 }
    public static func gemvArgmaxSlots(_ N: Int) -> Int { bandFor(N) }
    public static func bandFor(_ N: Int) -> Int { (N + rowsPerTG - 1) / rowsPerTG }

    internal static func validateTensor(_ tensor: QWTensorValue, alignment: Int,
                                        label: String = "head buffer") throws {
        guard tensor.offset >= 0, tensor.region.base >= 0,
              tensor.offset <= tensor.region.length,
              tensor.bytes <= tensor.region.length - tensor.offset,
              tensor.region.base <= tensor.region.buffer.length,
              tensor.region.length <= tensor.region.buffer.length - tensor.region.base,
              (tensor.region.base + tensor.offset) % alignment == 0 else {
            throw QWHeadError.badShape("\(label) extent or alignment is invalid")
        }
    }

    /// Small verify windows share each FP16 weight load across all input rows.
    /// The widths come from the model's **own** geometry — the 27B's used to
    /// stand in for them here.
    public static func encodeF16(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                 w: QWTensorValue, x: QWTensorValue, y: QWTensorValue,
                                 geometry: QWModelGeometry,
                                 M: Int = 1, N: Int? = nil,
                                 softcap: Float = 0.0,
                                 logitScale: Float = 1.0) throws {
        let hidden = geometry.hidden
        let N = N ?? geometry.vocab
        guard (1...16).contains(M), N > 0, N <= geometry.vocab,
              w.shape.dtype == .f16, w.shape.elementCount == N * hidden,
              x.shape.dtype == .f16, x.shape.elementCount == M * hidden,
              y.shape.dtype == .f32, y.shape.elementCount == M * N else {
            throw QWHeadError.badShape("FP16 head requires M=1...16, W[N,H], X[M,H], Y[M,N]")
        }
        try validateTensor(w, alignment: 16, label: "FP16 head weight")
        try validateTensor(x, alignment: 16, label: "FP16 head input")
        try validateTensor(y, alignment: 4, label: "FP16 head output")
        if M > 8 {
            let c0 = M / 2
            let c1 = M - c0
            let x0 = QWTensorValue(region: x.region, offset: x.offset, shape: QWTensorShape([c0 * hidden], .f16))
            let y0 = QWTensorValue(region: y.region, offset: y.offset, shape: QWTensorShape([c0 * N], .f32))
            let x1 = QWTensorValue(region: x.region, offset: x.offset + c0 * hidden * 2, shape: QWTensorShape([c1 * hidden], .f16))
            let y1 = QWTensorValue(region: y.region, offset: y.offset + c0 * N * 4, shape: QWTensorShape([c1 * N], .f32))
            try encodeF16(enc, hal: hal, w: w, x: x0, y: y0, geometry: geometry, M: c0, N: N, softcap: 0.0)
            try encodeF16(enc, hal: hal, w: w, x: x1, y: y1, geometry: geometry, M: c1, N: N, softcap: 0.0)
            if softcap > 0 || logitScale != 1.0 {
                enc.memoryBarrier(scope: .buffers)
                try encodeSoftcapF32(enc, hal: hal, logits: y, count: M * N,
                                     softcap: softcap, logitScale: logitScale)
            }
            return
        }
        let kernel = M == 1 ? "qwg_gemv_f16_v4"
            : "qwg_head_f16_m\(M)"
        let pipeline = try hal.pipeline(kernel)
        enc.setComputePipelineState(pipeline)
        w.bind(enc, index: 0)
        x.bind(enc, index: 1)
        y.bind(enc, index: 3)
        var n = UInt32(N), k = UInt32(hidden)
        enc.setBytes(&n, length: 4, index: 4)
        enc.setBytes(&k, length: 4, index: 5)
        let tgCount = M == 1 ? N : (N + 7) / 8
        let tgThreads = M == 1 ? 32 : 128
        enc.dispatchThreadgroups(MTLSize(width: tgCount, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: tgThreads, height: 1, depth: 1))
        if softcap > 0 || logitScale != 1.0 {
            enc.memoryBarrier(scope: .buffers)
            try encodeSoftcapF32(enc, hal: hal, logits: y, count: M * N,
                                 softcap: softcap, logitScale: logitScale)
        }
    }

    public func encode(_ enc: any MTLComputeCommandEncoder, storage: QWHeadStorage,
                       x: QWTensorValue, gs: QWTensorValue? = nil, y: QWTensorValue,
                       M: Int = 1, softcap: Float = 0.0,
                       logitScale: Float = 1.0) throws {
        switch storage {
        case .f16(let weight):
            try Self.encodeF16(enc, hal: hal, w: weight, x: x, y: y,
                               geometry: geometry, M: M, softcap: softcap, logitScale: logitScale)
        case .bf16(let weight):
            try Self.encodeBF16(enc, hal: hal, w: weight, x: x, y: y,
                                geometry: geometry, M: M, softcap: softcap, logitScale: logitScale)
        case .q4g(let weight):
            if M == 1 {
                try encode(enc, x: x, gs: gs, w: weight, y: y, softcap: softcap, logitScale: logitScale)
            } else {
                try Self.encodeBatched(
                    enc, hal: hal, view: weight,
                    x: x, gs: gs, y: y, m: M,
                    softcap: softcap, logitScale: logitScale
                )
            }
        }
    }

    public static func encodeBatched(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                     view: QWWeightView, x: QWTensorValue,
                                     gs: QWTensorValue? = nil, y: QWTensorValue,
                                     m: Int, preferNAX: Bool = false,
                                     softcap: Float = 0.0,
                                     logitScale: Float = 1.0,
                                     w4a8Scratch: QWW4A8Scratch? = nil) throws {
        _ = gs
        guard (2...16).contains(m) else {
            throw QWHeadError.badShape("batched HQ4_G32 head requires m=2…16 (got \(m))")
        }
        guard x.shape.dtype == .f16, x.shape.elementCount == m * view.k,
              y.shape.dtype == .f32, y.shape.elementCount >= m * view.n else {
            throw QWHeadError.badShape("batched HQ4_G32 head x/y shape-dtype mismatch")
        }
        if view.isSWAR {
            try QWGemmSWAR.encodeProjection(enc, hal: hal, weight: view, x: x, y: y, rows: m, logitScale: logitScale, softcap: softcap, scratch: w4a8Scratch); return
        }
        if view.isInt8NAX {
            try QWGemmW4A8.encodeProjection(
                enc, hal: hal, weight: view, x: x, y: y, rows: m,
                logitScale: logitScale, softcap: softcap, scratch: w4a8Scratch
            )
            return
        }
        let hasNaxKernel = view.isIncumbentContainer
            || QWGemmAQ.naxF32KernelName(bits: view.bits, group: view.groupSize,
                                         isSHVQ: view.isSHVQ,
                                         useNAX: hal.caps.isMetal4TensorCapable) != nil
        let allowSGHead = hal.caps.isMetal4TensorCapable
            || (hal.caps.supportsSimdgroupMMA && (m >= 9 || (view.isSHVQ && m >= 5)))
        if preferNAX && allowSGHead && (view.k % 64) == 0 && hasNaxKernel {
            try QWGemm.encodeNaxF32(enc, hal: hal, weight: view, x16: x, y16: x, y32: y, rows: m)
            if softcap > 0 || logitScale != 1.0 {
                enc.memoryBarrier(scope: .buffers)
                try encodeSoftcapF32(enc, hal: hal, logits: y, count: m * view.n,
                                     softcap: softcap, logitScale: logitScale)
            }
            return
        }
        if !view.isIncumbentContainer && (view.isSHVQ || !(view.bits == 4 && view.groupSize == 32)) {
            var r0 = 0
            while r0 < m {
                let rem = m - r0
                let chunk = (rem > 8 && rem - 8 == 1) ? 5 : min(8, rem)
                let xSlice = QWTensorValue(region: x.region,
                                           offset: x.offset + r0 * view.k * 2,
                                           shape: QWTensorShape([chunk, view.k], .f16))
                let ySlice = QWTensorValue(region: y.region,
                                           offset: y.offset + r0 * view.n * 4,
                                           shape: QWTensorShape([chunk, view.n], .f32))
                try QWGemmAQ.encode(enc, hal: hal, blocks: view.blocks, x: xSlice, y: ySlice,
                                    n: view.n, k: view.k, bits: view.bits, group: view.groupSize,
                                    rows: chunk, isSHVQ: view.isSHVQ)
                r0 += chunk
            }
            if softcap > 0 || logitScale != 1.0 {
                enc.memoryBarrier(scope: .buffers)
                try encodeSoftcapF32(enc, hal: hal, logits: y, count: m * view.n,
                                     softcap: softcap, logitScale: logitScale)
            }
            return
        }
        try encodeBatchedQ4GKernel(enc, hal: hal, view: view, x: x, y: y, m: m)
        if softcap > 0 || logitScale != 1.0 {
            enc.memoryBarrier(scope: .buffers)
            try encodeSoftcapF32(enc, hal: hal, logits: y, count: m * view.n,
                                 softcap: softcap, logitScale: logitScale)
        }
    }

    /// Dispatches the one-pass HQ4_G32/AQ4_G32 batched head; at m >= 4 each x load is
    /// shared across two rows (bit-identical per row).
    public static func encodeBatchedQ4GKernel(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                              view: QWWeightView, x: QWTensorValue,
                                              y: QWTensorValue, m: Int) throws {
        if m > 8 {
            let c0 = m / 2
            let c1 = m - c0
            let x0 = QWTensorValue(region: x.region, offset: x.offset, shape: QWTensorShape([c0 * view.k], .f16))
            let y0 = QWTensorValue(region: y.region, offset: y.offset, shape: QWTensorShape([c0 * view.n], .f32))
            let x1 = QWTensorValue(region: x.region, offset: x.offset + c0 * view.k * 2, shape: QWTensorShape([c1 * view.k], .f16))
            let y1 = QWTensorValue(region: y.region, offset: y.offset + c0 * view.n * 4, shape: QWTensorShape([c1 * view.n], .f32))
            try encodeBatchedQ4GKernel(enc, hal: hal, view: view, x: x0, y: y0, m: c0)
            try encodeBatchedQ4GKernel(enc, hal: hal, view: view, x: x1, y: y1, m: c1)
            return
        }
        let isAQ4 = !view.isIncumbentContainer
        let rowPaired = (view.isIncumbentContainer || (view.bits == 4 && view.groupSize == 32)) && m >= 4
        let name = rowPaired ? "qwg_head_q4g_rp_m\(m)" : "qwg_head_q4g_m\(m)"
        let pso = try hal.pipeline(name, isAQ4: isAQ4)
        enc.setComputePipelineState(pso)
        view.blocks.bind(enc, index: 0)
        x.bind(enc, index: 1)
        y.bind(enc, index: 3)
        var n = UInt32(view.n) | (isAQ4 ? 0x8000_0000 : 0), k = UInt32(view.k)
        enc.setBytes(&n, length: 4, index: 4)
        enc.setBytes(&k, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: (view.n + 7) / 8, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: rowPaired ? 128 : 256, height: 1, depth: 1))
    }

    public static func encodeQ4g(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                 weight: QWHeadWeight, x: QWTensorValue,
                                 gs: QWTensorValue? = nil, y: QWTensorValue,
                                 softcap: Float = 0.0,
                                 logitScale: Float = 1.0,
                                 w4a8Scratch: QWW4A8Scratch? = nil) throws {
        let view = weight
        if view.isSWAR {
            try QWGemmSWAR.encodeProjection(enc, hal: hal, weight: view, x: x, y: y, rows: 1, logitScale: logitScale, softcap: softcap, scratch: w4a8Scratch); return
        }
        if view.isInt8NAX {
            try QWGemmW4A8.encodeProjection(
                enc, hal: hal, weight: view, x: x, y: y, rows: 1,
                logitScale: logitScale, softcap: softcap, scratch: w4a8Scratch
            )
            return
        }
        if !view.isIncumbentContainer {
            try QWGemmAQ.encode(enc, hal: hal, blocks: view.blocks, x: x, y: y,
                                n: view.n, k: view.k, bits: view.bits, group: view.groupSize,
                                isSHVQ: view.isSHVQ)
            if softcap > 0 || logitScale != 1.0 {
                enc.memoryBarrier(scope: .buffers)
                try encodeSoftcapF32(enc, hal: hal, logits: y, count: view.n,
                                     softcap: softcap, logitScale: logitScale)
            }
            return
        }
        let plan = QWGemm.plan(QWGemmShape(m: 1, n: view.n, k: view.k),
                               dtype: .q4g, epi: .none, vocab: view.n)
        try QWGemm.encode(enc, hal: hal, plan: plan, x: x,
                          xGroupSum: gs, wQ4: view, y: y)
        if softcap > 0 || logitScale != 1.0 {
            enc.memoryBarrier(scope: .buffers)
            try encodeSoftcapF32(enc, hal: hal, logits: y, count: view.n,
                                 softcap: softcap, logitScale: logitScale)
        }
    }

    /// GEMV: x [K] f16 → y [N] f32. One dispatch (S=1) or GEMV+combine (S>1), plus optional softcap.
    public func encode(_ enc: any MTLComputeCommandEncoder,
                       x: QWTensorValue, gs: QWTensorValue? = nil, w: QWHeadWeight,
                       y: QWTensorValue, partials: QWTensorValue? = nil,
                       softcap: Float = 0.0,
                       logitScale: Float = 1.0) throws {
        _ = partials
        let K = w.k, N = w.n
        guard K == geometry.hidden else { throw QWHeadError.badShape("head K=\(K) ≠ hidden") }
        guard x.shape.elementCount == K, x.shape.dtype == .f16,
              y.shape.elementCount >= Self.yElems(N), y.shape.dtype == .f32 else {
            throw QWHeadError.badShape("x/y shape-dtype mismatch")
        }
        if w.isSWAR {
            try QWGemmSWAR.encodeProjection(enc, hal: hal, weight: w, x: x, y: y, rows: 1, logitScale: logitScale, softcap: softcap); return
        }
        if w.isInt8NAX {
            try QWGemmW4A8.encodeProjection(
                enc, hal: hal, weight: w, x: x, y: y, rows: 1,
                logitScale: logitScale, softcap: softcap
            )
            return
        }
        if !w.isIncumbentContainer {
            try QWGemmAQ.encode(enc, hal: hal, blocks: w.blocks, x: x, y: y,
                                n: N, k: K, bits: w.bits, group: w.groupSize,
                                isSHVQ: w.isSHVQ)
            if softcap > 0 || logitScale != 1.0 {
                enc.memoryBarrier(scope: .buffers)
                try encodeSoftcapF32(enc, logits: y, count: N,
                                     softcap: softcap, logitScale: logitScale)
            }
            return
        }
        try QWGemm.encode(enc, hal: hal, plan: f2plan, x: x,
                          xGroupSum: gs, wQ4: w, y: y)
        if softcap > 0 || logitScale != 1.0 {
            enc.memoryBarrier(scope: .buffers)
            try encodeSoftcapF32(enc, logits: y, count: N,
                                 softcap: softcap, logitScale: logitScale)
        }
    }

    /// Greedy argmax (T=0): y [N] f32 → token u32. Two dispatches; the
    /// key-slot buffers (u32 ×2 arrays) are caller-owned. No 64-bit atomics.
    public static func encodeArgmax(_ enc: any MTLComputeCommandEncoder,
                                    psoArgmax: any MTLComputePipelineState,
                                    psoArgmaxFin: any MTLComputePipelineState,
                                    psoArgmaxSoftcap: (any MTLComputePipelineState)? = nil,
                                    y: QWTensorValue, keysHi: QWTensorValue, keysLo: QWTensorValue,
                                    token: QWTensorValue, N: Int,
                                    softcap: Float = 0.0,
                                    logitScale: Float = 1.0) throws {
        let nTG = argmaxSlots(N)
        guard y.shape.elementCount >= N, y.shape.dtype == .f32,
              keysHi.shape.elementCount >= nTG, keysHi.shape.dtype == .i32,
              keysLo.shape.elementCount >= nTG, keysLo.shape.dtype == .i32,
              token.shape.elementCount >= 1, token.shape.dtype == .i32 else {
            throw QWHeadError.badShape("argmax buffers mismatch (N=\(N))")
        }
        var nU = UInt32(N)
        if softcap > 0 || logitScale != 1.0 {
            guard let psoCap = psoArgmaxSoftcap else {
                throw QWHeadError.badShape("psoArgmaxSoftcap required when softcap > 0 or logitScale != 1")
            }
            var cap = softcap
            var scale = logitScale
            enc.setComputePipelineState(psoCap)
            y.bind(enc, index: 0)
            keysHi.bind(enc, index: 1)
            keysLo.bind(enc, index: 2)
            enc.setBytes(&nU, length: 4, index: 3)
            enc.setBytes(&cap, length: 4, index: 4)
            enc.setBytes(&scale, length: 4, index: 5)
        } else {
            enc.setComputePipelineState(psoArgmax)
            y.bind(enc, index: 0)
            keysHi.bind(enc, index: 1)
            keysLo.bind(enc, index: 2)
            enc.setBytes(&nU, length: 4, index: 3)
        }
        enc.dispatchThreadgroups(MTLSize(width: nTG, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)
        var nTG32 = UInt32(nTG)
        enc.setComputePipelineState(psoArgmaxFin)
        keysHi.bind(enc, index: 0)
        keysLo.bind(enc, index: 1)
        token.bind(enc, index: 2)
        enc.setBytes(&nTG32, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: psoArgmaxFin.clampedSimdThreads(1024), height: 1, depth: 1))
    }

    public static func encodeArgmax(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                    y: QWTensorValue, keysHi: QWTensorValue, keysLo: QWTensorValue,
                                    token: QWTensorValue, N: Int,
                                    softcap: Float = 0.0,
                                    logitScale: Float = 1.0,
                                    rejectNonFinite: Bool = false) throws {
        if rejectNonFinite && (softcap > 0 || logitScale != 1.0) {
            throw QWHeadError.badShape("encodeArgmax cannot combine rejectNonFinite with softcap/logitScale")
        }
        let psoAmax = try hal.pipeline(
            rejectNonFinite ? "qwg_mtp_argmax_target_checked" : "qwg_head_argmax"
        )
        let needCap = softcap > 0 || logitScale != 1.0
        try encodeArgmax(enc,
                         psoArgmax: psoAmax,
                         psoArgmaxFin: try hal.pipeline("qwg_head_argmax_fin"),
                         psoArgmaxSoftcap: needCap ? try hal.pipeline("qwg_head_argmax_softcap") : nil,
                         y: y, keysHi: keysHi, keysLo: keysLo, token: token, N: N,
                         softcap: softcap, logitScale: logitScale)
    }

    public func encodeArgmax(_ enc: any MTLComputeCommandEncoder,
                             y: QWTensorValue, keysHi: QWTensorValue, keysLo: QWTensorValue,
                             token: QWTensorValue, N: Int,
                             softcap: Float = 0.0,
                             logitScale: Float = 1.0,
                             rejectNonFinite: Bool = false) throws {
        if rejectNonFinite && (softcap > 0 || logitScale != 1.0) {
            throw QWHeadError.badShape("encodeArgmax cannot combine rejectNonFinite with softcap/logitScale")
        }
        try Self.encodeArgmax(enc,
                              psoArgmax: rejectNonFinite ? psoArgmaxChecked : psoArgmax,
                              psoArgmaxFin: psoArgmaxFin,
                              psoArgmaxSoftcap: psoArgmaxSoftcap,
                              y: y, keysHi: keysHi, keysLo: keysLo, token: token, N: N,
                              softcap: softcap, logitScale: logitScale)
    }

    /// Fused LM-head GEMV + block argmax epilogue followed by final key
    /// reduction. The bank's own basis says which kernel reads it: the
    /// incumbent's over `Block_HQ4_G32`, the family's twin over its blocks.
    public func encodeGreedyQ4g(_ enc: any MTLComputeCommandEncoder,
                                x: QWTensorValue, w: QWHeadWeight,
                                y: QWTensorValue, keysHi: QWTensorValue, keysLo: QWTensorValue,
                                token: QWTensorValue,
                                writeLogits: Bool = true,
                                softcap: Float = 0.0,
                                logitScale: Float = 1.0,
                                multimaxParams: QWTensorValue? = nil) throws {
        let K = w.k, N = w.n
        let hasMultiMax = (multimaxParams != nil)
        if hasMultiMax {
            guard let mm = multimaxParams, mm.shape.dtype == .f32, mm.shape.elementCount >= 8 else {
                throw QWHeadError.badShape("encodeGreedyQ4g multimaxParams requires >= 8 f32 elements")
            }
            if w.isSHVQ || w.isSWAR || w.isInt8NAX || softcap > 0 || logitScale != 1.0 {
                try Self.encodeQ4g(enc, hal: hal, weight: w, x: x, y: y,
                                   softcap: softcap, logitScale: logitScale)
                enc.memoryBarrier(scope: .buffers)
                try encodeMultiMax(enc, logits: y, params: mm, count: N)
                enc.memoryBarrier(scope: .buffers)
                try encodeArgmax(enc, y: y, keysHi: keysHi, keysLo: keysLo, token: token,
                                 N: N, softcap: 0.0, rejectNonFinite: true)
                return
            }
        }
        let nTG = w.isSWAR
            ? QWGemmSWAR.headArgmaxSlots(vocabN: N, rows: 1, useNAX: hal.caps.isMetal4TensorCapable)
            : (w.isInt8NAX
                ? QWGemmW4A8.headArgmaxSlots(vocabN: N, rows: 1, useNAX: hal.caps.isMetal4TensorCapable)
                : (N + 31) / 32)
        guard K == geometry.hidden,
              x.shape.elementCount == K, x.shape.dtype == .f16,
              y.shape.elementCount >= Self.yElems(N), y.shape.dtype == .f32,
              keysHi.shape.elementCount >= nTG, keysHi.shape.dtype == .i32,
              keysLo.shape.elementCount >= nTG, keysLo.shape.dtype == .i32,
              token.shape.elementCount >= 1, token.shape.dtype == .i32 else {
            throw QWHeadError.badShape("encodeGreedyQ4g buffers mismatch (N=\(N), K=\(K))")
        }
        if w.isSWAR || w.isInt8NAX {
            let slots = w.isSWAR
                ? try QWGemmSWAR.encodeHeadStage1Argmax(
                    enc, hal: hal, weight: w, x: x, y: writeLogits ? y : nil,
                    keysHi: keysHi, keysLo: keysLo, dummyY: token,
                    rows: 1, vocabN: N, logitScale: logitScale, softcap: softcap
                )
                : try QWGemmW4A8.encodeHeadStage1Argmax(
                    enc, hal: hal, weight: w, x: x, y: writeLogits ? y : nil,
                    keysHi: keysHi, keysLo: keysLo, dummyY: token,
                    rows: 1, vocabN: N, logitScale: logitScale, softcap: softcap
                )
            var slots32 = UInt32(slots)
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(psoArgmaxFin)
            keysHi.bind(enc, index: 0)
            keysLo.bind(enc, index: 1)
            token.bind(enc, index: 2)
            enc.setBytes(&slots32, length: 4, index: 3)
            enc.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: psoArgmaxFin.clampedSimdThreads(1024), height: 1, depth: 1)
            )
            return
        }
        if (softcap > 0 || logitScale != 1.0) && !w.isSHVQ {
            let fastSlots = (N + 7) / 8
            if !writeLogits,
               keysHi.shape.elementCount >= fastSlots,
               keysLo.shape.elementCount >= fastSlots,
               (w.isIncumbentContainer || (w.bits == 4 && w.groupSize == 32)) {
                try Self.encodeBatchedGreedyArgmax(
                    enc, hal: hal, storage: .q4g(w), x: x,
                    keysHi: keysHi, keysLo: keysLo, tokens: token,
                    geometry: geometry, M: 1, N: N, softcap: softcap, logitScale: logitScale
                )
                return
            }
            try Self.encodeQ4g(enc, hal: hal, weight: w, x: x, y: y,
                               softcap: softcap, logitScale: logitScale)
            enc.memoryBarrier(scope: .buffers)
            try encodeArgmax(enc, y: y, keysHi: keysHi, keysLo: keysLo, token: token,
                             N: N, softcap: 0.0, rejectNonFinite: true)
            return
        }
        var nU = UInt32(N) | 0x8000_0000 | (writeLogits ? 0 : 0x4000_0000), kU = UInt32(K), nTG32 = UInt32(nTG)
        if w.isIncumbentContainer {
            enc.setComputePipelineState(
                hasMultiMax ? try hal.pipeline("qwg_head_gemv_q4g_argmax", hasSoftcap: true) : psoGemvArgmax
            )
        } else {
            guard let name = QWGemmAQ.headArgmaxKernelName(bits: w.bits,
                                                           group: w.groupSize,
                                                           isSHVQ: w.isSHVQ) else {
                throw QWHeadError.badShape("no affine-quantised head kernel for "
                                           + "\(w.bits)-bit group \(w.groupSize)")
            }
            enc.setComputePipelineState(try hal.pipeline(name, aqSingleRow: w.isSHVQ, hasSoftcap: hasMultiMax))
        }
        w.blocks.bind(enc, index: 0)
        x.bind(enc, index: 1)
        y.bind(enc, index: 3)
        enc.setBytes(&nU, length: 4, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        keysHi.bind(enc, index: 6)
        keysLo.bind(enc, index: 7)
        if let mm = multimaxParams {
            mm.bind(enc, index: 8)
        } else if w.isSHVQ {
            var sc = SIMD2<Float>(logitScale, softcap)
            enc.setBytes(&sc, length: 8, index: 8)
        }
        enc.dispatchThreadgroups(MTLSize(width: nTG, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)
        enc.setComputePipelineState(psoArgmaxFin)
        keysHi.bind(enc, index: 0)
        keysLo.bind(enc, index: 1)
        token.bind(enc, index: 2)
        enc.setBytes(&nTG32, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: psoArgmaxFin.clampedSimdThreads(1024), height: 1, depth: 1))
    }

    /// Applies in-place `cap * precise::tanh(clamp((v * logitScale) / cap, -15, 15))` (or `v * logitScale`) over `count` `f32` logits.
    public static func encodeSoftcapF32(_ enc: any MTLComputeCommandEncoder,
                                        psoSoftcap: any MTLComputePipelineState,
                                        logits: QWTensorValue, count: Int,
                                        softcap: Float,
                                        logitScale: Float = 1.0) throws {
        guard count > 0,
              logits.shape.dtype == .f32, logits.shape.elementCount >= count else {
            throw QWHeadError.badShape("encodeSoftcapF32 requires logits[count] f32")
        }
        guard softcap > 0 || logitScale != 1.0 else { return }
        var countU = UInt32(count)
        var cap = softcap
        var scale = logitScale
        enc.setComputePipelineState(psoSoftcap)
        logits.bind(enc, index: 0)
        enc.setBytes(&countU, length: 4, index: 1)
        enc.setBytes(&cap, length: 4, index: 2)
        enc.setBytes(&scale, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: (count + 255) / 256, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    public static func encodeSoftcapF32(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                        logits: QWTensorValue, count: Int,
                                        softcap: Float,
                                        logitScale: Float = 1.0) throws {
        try encodeSoftcapF32(enc, psoSoftcap: try hal.pipeline("qwg_head_softcap_f32"),
                             logits: logits, count: count, softcap: softcap, logitScale: logitScale)
    }

    public func encodeSoftcapF32(_ enc: any MTLComputeCommandEncoder,
                                 logits: QWTensorValue, count: Int,
                                 softcap: Float,
                                 logitScale: Float = 1.0) throws {
        try Self.encodeSoftcapF32(enc, psoSoftcap: psoSoftcap,
                                  logits: logits, count: count, softcap: softcap, logitScale: logitScale)
    }

    /// Applies in-place piecewise linear-quadratic `MultiMax` logit calibration over `count` `f32` logits.
    public static func encodeMultiMax(_ enc: any MTLComputeCommandEncoder,
                                      psoMultiMax: any MTLComputePipelineState,
                                      logits: QWTensorValue, params: QWTensorValue,
                                      count: Int) throws {
        guard count > 0,
              logits.shape.dtype == .f32, logits.shape.elementCount >= count,
              params.shape.dtype == .f32, params.shape.elementCount >= 8 else {
            throw QWHeadError.badShape("encodeMultiMax requires logits[count] f32 and params[8] f32")
        }
        var countU = UInt32(count)
        enc.setComputePipelineState(psoMultiMax)
        logits.bind(enc, index: 0)
        params.bind(enc, index: 1)
        enc.setBytes(&countU, length: 4, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: (count + 255) / 256, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    public static func encodeMultiMax(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                      logits: QWTensorValue, params: QWTensorValue,
                                      count: Int) throws {
        try encodeMultiMax(enc, psoMultiMax: try hal.pipeline("qwg_multimax_f32"),
                           logits: logits, params: params, count: count)
    }

    public func encodeMultiMax(_ enc: any MTLComputeCommandEncoder,
                               logits: QWTensorValue, params: QWTensorValue,
                               count: Int) throws {
        try Self.encodeMultiMax(enc, psoMultiMax: psoMultiMax,
                                logits: logits, params: params, count: count)
    }
}
