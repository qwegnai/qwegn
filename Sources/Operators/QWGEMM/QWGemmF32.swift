// QWGemmF32.swift — Shared f32 and NAX/MPP dense projection encoders, Walsh-Hadamard rotations, and SwiGLU/Add.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

/// On-device Variational MTP relaxed acceptance (arXiv:2610.26693) for `encodeArgmaxFin`.
/// A draft that differs from the row argmax is accepted when its logit is within `margin` of the
/// maximum and, if `minLogProb` is finite, its softmax log-probability is at least `minLogProb`.
public struct QWVariationalAcceptance {
    public var logits: QWTensorValue
    public var draftTokens: QWTensorValue
    public var vocab: Int
    public var totalRows: Int
    public var margin: Float
    public var minLogProb: Float

    public init(logits: QWTensorValue, draftTokens: QWTensorValue, vocab: Int, totalRows: Int,
                margin: Float, minLogProb: Float = -.infinity) {
        self.logits = logits
        self.draftTokens = draftTokens
        self.vocab = vocab
        self.totalRows = totalRows
        self.margin = margin
        self.minLogProb = minLogProb
    }

    /// `log(minProbability)`, or `-inf` when the probability floor is off (`<= 0`).
    public static func minLogProb(forMinProbability p: Float) -> Float {
        p > 0 ? log(min(p, 1)) : -.infinity
    }
}

extension QWGemm {
    /// Resolves and applies the active Dense NAX kernel mode for the given sampling hyperparameters.
    @discardableResult
    public static func configureDenseNax(
        temperature: Double, topP: Double = 1.0, topK: Int = 0
    ) -> (mode: QWDenseNaxMode, logMessage: String) {
        let sampling = QWSamplingParameters(temperature: temperature, topP: topP, topK: topK)
        return (sampling.resolveDenseNaxMode(),
                sampling.denseNaxSelectionLogMessage(kernelName: "qwg_gemm_q4g_nax_f32"))
    }

    /// out f32 [rows, hidden] = rotate(x f32 [rows, hidden]) in the normalized Walsh-Hadamard domain.
    public static func encodeH32F32(_ enc: any MTLComputeCommandEncoder, hal: QWHal, x: QWTensorValue,
                                    out: QWTensorValue, rows: Int, hidden: Int) throws {
        enc.setComputePipelineState(try hal.pipeline("qwg_h32_f32"))
        enc.bindTensors(x, out, startIndex: 0)
        enc.setUInt32s(hidden, startIndex: 2)
        enc.dispatchThreadgroups(MTLSize(width: hidden / 32, height: rows, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// Optional RMSNorm (1 + gamma) + H_32 rotation on f32 [rows, latent], emitting f32 and/or f16.
    public static func encodeLatentNormH32F32(
        _ enc: any MTLComputeCommandEncoder, hal: QWHal, x: QWTensorValue,
        gamma: QWTensorValue?, out32: QWTensorValue, out16: QWTensorValue? = nil,
        rows: Int, latent: Int, eps: Float = 1e-6, skipOut32: Bool = false
    ) throws {
        precondition(latent > 0 && latent % 32 == 0, "latent norm H32 needs latent % 32 == 0")
        let hasNorm = gamma != nil
        let flags = (hasNorm ? 1 : 0) | (out16 != nil ? 2 : 0) | (skipOut32 ? 4 : 0)
        enc.setComputePipelineState(try hal.pipeline("qwg_latent_norm_h32_f32"))
        x.bind(enc, index: 0)
        (gamma ?? x).bind(enc, index: 1)
        out32.bind(enc, index: 2)
        (out16 ?? out32).bind(enc, index: 3)
        enc.setUInt32s(latent, startIndex: 4)
        enc.setPod(eps, index: 5)
        enc.setUInt32s(flags, startIndex: 6)
        if hasNorm {
            enc.dispatchThreadgroups(MTLSize(width: 1, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else {
            enc.dispatchThreadgroups(MTLSize(width: (latent + 255) / 256, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    }

    /// silu(gate) * up followed by the 32-point WHT, f32. Requires intermediate % 32 == 0.
    public static func encodeSiluMulF32(_ enc: any MTLComputeCommandEncoder, hal: QWHal, gu: QWTensorValue,
                                        act: QWTensorValue, rows: Int, intermediate: Int,
                                        act16: QWTensorValue? = nil,
                                        swigluClamp: QWSwiGLUClampSpec? = nil) throws {
        precondition(intermediate % 32 == 0, "f32 silu-mul needs intermediate % 32 == 0")
        enc.setComputePipelineState(try hal.pipeline("qwg_silu_mul_f32", swigluClamp: swigluClamp))
        enc.bindTensors(gu, act, startIndex: 0)
        enc.setUInt32s(rows, intermediate, startIndex: 2)
        (act16 ?? act).bind(enc, index: 4)
        enc.setUInt32s(act16 != nil ? 1 : 0, startIndex: 5)
        enc.dispatchThreads(MTLSize(width: intermediate / 8, height: rows, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// silu(gate) * up in f32 + 32-point WHT, emitting hi/lo f16 split halves (outHi + outLo).
    public static func encodeSiluMulSplitF16(_ enc: any MTLComputeCommandEncoder, hal: QWHal, gu: QWTensorValue,
                                             outHi: QWTensorValue, outLo: QWTensorValue,
                                             rows: Int, intermediate: Int,
                                             swigluClamp: QWSwiGLUClampSpec? = nil) throws {
        enc.setComputePipelineState(try hal.pipeline("qwg_silu_mul_split_f16", swigluClamp: swigluClamp))
        enc.bindTensors(gu, outHi, outLo, startIndex: 0)
        enc.setUInt32s(rows, intermediate, startIndex: 3)
        enc.dispatchThreads(MTLSize(width: (intermediate + 7) / 8, height: rows, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 32, height: 4, depth: 1))
    }

    /// out = a + b over count f32 elements.
    public static func encodeAddF32(_ enc: any MTLComputeCommandEncoder, hal: QWHal, a: QWTensorValue, b: QWTensorValue,
                                    out: QWTensorValue, count: Int) throws {
        enc.setComputePipelineState(try hal.pipeline("qwg_add_f32"))
        enc.bindTensors(a, b, out, startIndex: 0)
        enc.setUInt32s(count, startIndex: 3)
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// Y[t, n] = epilogue(sum_k W[n, k] * X[t, k]); epilogue 0 none, 1 silu(y/scale), 2 sigmoid(y), 3 2*sigmoid(y/scale).
    public static func encodeF32Gemv(_ enc: any MTLComputeCommandEncoder, hal: QWHal, weight: QWTensorValue,
                                     x: QWTensorValue, y: QWTensorValue, rows: Int, n: Int, k: Int,
                                     epilogue: UInt32, scale: Float) throws {
        enc.bindTensors(weight, x, y, startIndex: 0)
        enc.setUInt32s(n, k, Int(epilogue), startIndex: 3)
        enc.setPod(scale, index: 6)
        if rows >= 4 {
            enc.setComputePipelineState(try hal.pipeline("qwg_f32_gemv_bm"))
            enc.setUInt32s(rows, startIndex: 7)
            let grid: MTLSize
            if rows >= 16 && n >= 16 && (k & 31) == 0 {
                grid = MTLSize(width: (n + 31) / 32, height: (rows + 31) / 32, depth: 1)
            } else if rows >= 16 && n < 16 && (k & 3) == 0 {
                grid = MTLSize(width: (rows + 31) / 32, height: (n + 3) / 4, depth: 1)
            } else {
                grid = MTLSize(width: (rows + 3) / 4, height: n, depth: 1)
            }
            enc.dispatchThreadgroups(grid, threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            return
        }
        enc.setComputePipelineState(try hal.pipeline("qwg_f32_gemv"))
        enc.dispatchThreadgroups(MTLSize(width: n, height: rows, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    private static func v4RowBucket(for rows: Int) -> UInt8 {
        if rows == 2 { return 2 }
        if rows >= 3 && rows <= 4 { return 4 }
        return 0
    }

    /// Maximum verify rows processed in one `encodeHQ4F32V4` pass before chunking.
    public static func f32V4MaxPairRows(hal: QWHal, weight: QWWeightView) -> Int {
        (hal.caps.registerBudgetTier == .gpr96Pro && !weight.isIncumbentContainer && !weight.isSHVQ) ? 2 : 4
    }

    /// Single-pass dense verification row capacity across Metal 4 NAX and Metal 3.2 containers.
    public static func denseVerifySinglePassRows(
        caps: QWDeviceCaps,
        containerKind: QWWeightView.ContainerKind?
    ) -> Int {
        if caps.isMetal4TensorCapable { return 16 }
        guard let kind = containerKind else { return 4 }
        if kind.isInt8NAX || kind.isSWAR || kind.isIncumbentContainer || kind.isSHVQ
            || kind == .bf16 || kind == .f16 {
            return 4
        }
        return caps.registerBudgetTier == .gpr96Pro ? 2 : 4
    }

    /// Single-pass dense verification row capacity for a resolved weight view.
    public static func denseVerifySinglePassRows(caps: QWDeviceCaps, weight: QWWeightView?) -> Int {
        denseVerifySinglePassRows(caps: caps, containerKind: weight?.containerKind)
    }

    private static func encodeHQ4Gemv(_ enc: any MTLComputeCommandEncoder, hal: QWHal, kernel: String,
                                      weight: QWWeightView, x: QWTensorValue, y: QWTensorValue,
                                      rows: Int, rowsPerTG: Int, epi: UInt32, scale: Float,
                                      v4: Bool = false) throws {
        let maxPairRows = v4 ? f32V4MaxPairRows(hal: hal, weight: weight) : 4
        if rows > maxPairRows && v4 {
            let xBytes = x.shape.dtype == .f16 ? 2 : 4
            let yBytes = y.shape.dtype == .f16 ? 2 : 4
            var r0 = 0
            while r0 < rows {
                let r = min(maxPairRows, rows - r0)
                let fuse = r >= 2
                let packedEpi = fuse ? (Int(epi) | (r << 8)) : Int(epi)
                enc.setComputePipelineState(try hal.pipeline(kernel, aqSingleRow: r == 1, aqRowBucket: v4RowBucket(for: r)))
                weight.blocks.bind(enc, index: 0)
                x.slice(byteOffset: r0 * weight.k * xBytes, count: r * weight.k, dtype: x.shape.dtype).bind(enc, index: 1)
                y.slice(byteOffset: r0 * weight.n * yBytes, count: r * weight.n, dtype: y.shape.dtype).bind(enc, index: 2)
                enc.setUInt32s(weight.n, weight.k, packedEpi, startIndex: 3)
                enc.setPod(scale, index: 6)
                enc.dispatchThreadgroups(MTLSize(width: (weight.n + rowsPerTG - 1) / rowsPerTG,
                                                 height: fuse ? 1 : r, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                r0 += r
            }
            return
        }
        let rowBucket: UInt8 = v4 ? v4RowBucket(for: rows) : 0
        enc.setComputePipelineState(try hal.pipeline(kernel, aqSingleRow: v4 && rows == 1, aqRowBucket: rowBucket))
        enc.bindTensors(weight.blocks, x, y, startIndex: 0)
        let fuseMultiRow = (rows >= 2 && rows <= 4 && v4)
        let packedEpi = (fuseMultiRow ? (Int(epi) | (rows << 8)) : Int(epi))
        enc.setUInt32s(weight.n, weight.k, packedEpi, startIndex: 3)
        enc.setPod(scale, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: (weight.n + rowsPerTG - 1) / rowsPerTG,
                                         height: fuseMultiRow ? 1 : rows, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    /// HQ4 rot-domain GEMV, f32 activations, 4 rows per simdgroup. epi: 0 none, 1 silu(y/scale), 2 sigmoid, 3 silu(y/scale) + H_32.
    public static func encodeHQ4F32V4(_ enc: any MTLComputeCommandEncoder, hal: QWHal, weight: QWWeightView,
                                      x: QWTensorValue, y: QWTensorValue, rows: Int = 1,
                                      epi: UInt32 = 0, scale: Float = 1) throws {
        let name: String
        switch weight.containerKind {
        case .incumbentHQ4G32:
            name = "qwg_gemv_q4g_f32_v4"
        case .swar:
            guard epi <= 2 else {
                throw QWGemmError.badWeights("encodeHQ4F32V4 does not support \(weight.formatName) with epi=\(epi)")
            }
            try QWGemmSWAR.encodeProjection(
                enc, hal: hal, weight: weight, x: x, y: y, rows: rows, epi: epi, scale: scale
            )
            return
        case .w4a8Swiz, .w8a8Swiz:
            guard epi <= 2 else {
                throw QWGemmError.badWeights("encodeHQ4F32V4 does not support \(weight.formatName) with epi=\(epi)")
            }
            try QWGemmW4A8.encodeProjection(
                enc, hal: hal, weight: weight, x: x, y: y, rows: rows, epi: epi, scale: scale
            )
            return
        case .shvq(let bits, let group), .rotatedHQ(let bits, let group), .nativeAffine(let bits, let group):
            guard let aqName = QWGemmAQ.f32V4KernelName(bits: bits, group: group,
                                                        isSHVQ: weight.containerKind.isSHVQ) else {
                throw QWGemmError.badWeights("no affine-quantised f32 v4 kernel for \(bits)-bit group \(group)")
            }
            name = aqName
        case .bf16:
            guard epi == 0, scale == 1,
                  let inDt = QWFPElemDtype(qwdType: x.shape.dtype),
                  let outDt = QWFPElemDtype(qwdType: y.shape.dtype) else {
                throw QWGemmError.badWeights("encodeHQ4F32V4 does not support \(weight.formatName) with epi=\(epi)")
            }
            try QWGemmFP.encodeBF16(enc, hal: hal,
                                    weight: QWGemmFP.BF16Bank(weights: weight.blocks, n: weight.n, k: weight.k),
                                    x: QWFPBufferSlice(x), y: QWFPBufferSlice(y),
                                    m: rows, inDtype: inDt, outDtype: outDt)
            return
        case .f16:
            throw QWGemmError.badWeights("no f32 v4 kernel for \(weight.formatName)")
        }
        // The v4 body runs 16-lane halves (32 rows per threadgroup) when K / 32 is an odd multiple of 16.
        let halves = (weight.k / 32) % 32 == 16
        let rowsPerTG = (epi == 3 || halves) ? 32 : 16
        try encodeHQ4Gemv(enc, hal: hal, kernel: name,
                          weight: weight, x: x, y: y,
                          rows: rows, rowsPerTG: rowsPerTG, epi: epi, scale: scale, v4: true)
    }

    /// Threadgroups the v4-GEMV argmax epilogue writes one key pair per: (N + 15) / 16 (16 rows/TG).
    public static func blockArgmaxSlots(_ N: Int) -> Int { (N + 15) / 16 }

    private static func f32V4Argmax2KernelName(for weight: QWWeightView) throws -> String {
        switch weight.containerKind {
        case .incumbentHQ4G32:
            return "qwg_gemv_q4g_f32_v4_am2"
        case .shvq(let bits, let group), .rotatedHQ(let bits, let group), .nativeAffine(let bits, let group):
            guard let aqName = QWGemmAQ.f32V4Argmax2KernelName(bits: bits, group: group,
                                                               isSHVQ: weight.containerKind.isSHVQ) else {
                throw QWGemmError.badWeights("no affine-quantised f32 v4_am2 kernel for \(bits)-bit group \(group)")
            }
            return aqName
        case .bf16, .f16, .w4a8Swiz, .w8a8Swiz, .swar:
            throw QWGemmError.badWeights("no f32 v4_am2 kernel for \(weight.formatName)")
        }
    }

    private static func f32V4ArgmaxKernelName(for weight: QWWeightView) throws -> String {
        switch weight.containerKind {
        case .incumbentHQ4G32:
            return "qwg_gemv_q4g_f32_v4_am"
        case .shvq(let bits, let group), .rotatedHQ(let bits, let group), .nativeAffine(let bits, let group):
            guard let aqName = QWGemmAQ.f32V4ArgmaxKernelName(bits: bits, group: group,
                                                              isSHVQ: weight.containerKind.isSHVQ) else {
                throw QWGemmError.badWeights("no affine-quantised f32 v4_am kernel for \(bits)-bit group \(group)")
            }
            return aqName
        case .bf16, .f16, .w4a8Swiz, .w8a8Swiz, .swar:
            throw QWGemmError.badWeights("no f32 v4_am kernel for \(weight.formatName)")
        }
    }

    private static func encodeHQ4F32V4Argmax2(_ enc: any MTLComputeCommandEncoder, hal: QWHal, weight: QWWeightView,
                                              x: QWTensorValue, y: QWTensorValue,
                                              keysHi: QWTensorValue, keysLo: QWTensorValue,
                                              slots: Int, writeLogits: Bool) throws {
        let name = try f32V4Argmax2KernelName(for: weight)
        enc.setComputePipelineState(try hal.pipeline(name))
        enc.bindTensors(weight.blocks, x, keysHi, keysLo, startIndex: 0)
        let nPacked = writeLogits ? weight.n : (weight.n | 0x8000_0000)
        enc.setUInt32s(nPacked, weight.k, startIndex: 4)
        y.bind(enc, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: slots, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    /// HQ4 rot-domain GEMV with the greedy argmax folded into the epilogue: one sortable
    /// (logit, row) key pair per threadgroup (ties → lowest row; = qwg_head_argmax encoding).
    /// Follow with encodeArgmaxFin. epi: 0 none, 1 silu(y/scale), 2 sigmoid.
    public static func encodeHQ4F32V4Argmax(_ enc: any MTLComputeCommandEncoder, hal: QWHal, weight: QWWeightView,
                                            x: QWTensorValue, y: QWTensorValue,
                                            keysHi: QWTensorValue, keysLo: QWTensorValue,
                                            rows: Int = 1, epi: UInt32 = 0, scale: Float = 1,
                                            writeLogits: Bool = true) throws {
        let slots = blockArgmaxSlots(weight.n)
        precondition(keysHi.shape.elementCount >= rows * slots && keysLo.shape.elementCount >= rows * slots,
                     "v4 argmax key buffers need \(rows * slots) slots")
        if rows == 2 && epi == 0 && (!hal.caps.isMetal4TensorCapable || weight.isSHVQ) {
            try encodeHQ4F32V4Argmax2(enc, hal: hal, weight: weight, x: x, y: y,
                                      keysHi: keysHi, keysLo: keysLo, slots: slots, writeLogits: writeLogits)
            return
        }
        let name = try f32V4ArgmaxKernelName(for: weight)
        let logitSkipBit = writeLogits ? 0 : 0x10000
        let singlePassMinRows = hal.caps.isMetal4TensorCapable ? 2 : 5
        if rows >= singlePassMinRows && rows <= 8 && !weight.isSHVQ {
            let bucket: UInt8 = rows <= 4 ? 4 : 8
            let packedEpi = Int(epi) | (rows << 8) | logitSkipBit
            enc.setComputePipelineState(try hal.pipeline(name, aqSingleRow: false, aqRowBucket: bucket))
            enc.bindTensors(weight.blocks, x, y, startIndex: 0)
            keysHi.bind(enc, index: 7)
            keysLo.bind(enc, index: 8)
            enc.setUInt32s(weight.n, weight.k, packedEpi, startIndex: 3)
            enc.setPod(scale, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: slots, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            return
        }
        if rows > 4 {
            var r0 = 0
            while r0 < rows {
                let r = min(4, rows - r0)
                let xSlice = x.slice(byteOffset: r0 * weight.k * 4, count: r * weight.k, dtype: .f32)
                let ySlice = writeLogits ? y.slice(byteOffset: r0 * weight.n * 4, count: r * weight.n, dtype: .f32) : y
                let hiSlice = keysHi.slice(byteOffset: r0 * slots * 4, count: r * slots, dtype: keysHi.shape.dtype)
                let loSlice = keysLo.slice(byteOffset: r0 * slots * 4, count: r * slots, dtype: keysLo.shape.dtype)
                if r == 2 && epi == 0 {
                    try encodeHQ4F32V4Argmax2(enc, hal: hal, weight: weight, x: xSlice, y: ySlice,
                                              keysHi: hiSlice, keysLo: loSlice, slots: slots, writeLogits: writeLogits)
                } else {
                    let fuse = r > 1
                    let packedEpi = (fuse ? (Int(epi) | (r << 8)) : Int(epi)) | logitSkipBit
                    let chunkBucket: UInt8 = (r >= 2 && r <= 4) ? 4 : 0
                    enc.setComputePipelineState(try hal.pipeline(name, aqSingleRow: r == 1, aqRowBucket: chunkBucket))
                    weight.blocks.bind(enc, index: 0)
                    xSlice.bind(enc, index: 1)
                    ySlice.bind(enc, index: 2)
                    hiSlice.bind(enc, index: 7)
                    loSlice.bind(enc, index: 8)
                    enc.setUInt32s(weight.n, weight.k, packedEpi, startIndex: 3)
                    enc.setPod(scale, index: 6)
                    enc.dispatchThreadgroups(MTLSize(width: slots, height: fuse ? 1 : r, depth: 1),
                                             threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                r0 += r
            }
            return
        }
        let rowBucket: UInt8 = (rows >= 2 && rows <= 4) ? 4 : 0
        enc.setComputePipelineState(try hal.pipeline(name, aqSingleRow: rows == 1, aqRowBucket: rowBucket))
        enc.bindTensors(weight.blocks, x, y, startIndex: 0)
        keysHi.bind(enc, index: 7)   // the kernel's key slots sit past the scalar constants (3-6)
        keysLo.bind(enc, index: 8)
        let fuseRows = rows > 1 && rows <= 4
        let packedEpi = (fuseRows ? (Int(epi) | (rows << 8)) : Int(epi)) | logitSkipBit
        enc.setUInt32s(weight.n, weight.k, packedEpi, startIndex: 3)
        enc.setPod(scale, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: slots, height: fuseRows ? 1 : rows, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    /// Second argmax stage: folds per-threadgroup keys into the final token id, or dispatches
    /// `qwg_head_argmax_fin_variational` when `variational` has `margin > 0` and `rows > 1`.
    /// `minLogProb` gates relaxed acceptance on the draft's own log-probability (`-inf` disables it).
    public static func encodeArgmaxFin(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        keysHi: QWTensorValue,
        keysLo: QWTensorValue,
        token: QWTensorValue,
        slots: Int,
        rows: Int = 1,
        variational: QWVariationalAcceptance? = nil
    ) throws {
        precondition(keysHi.shape.elementCount >= rows * slots && keysLo.shape.elementCount >= rows * slots &&
                     token.shape.elementCount >= rows,
                     "argmax-fin buffers mismatch (slots=\(slots), rows=\(rows))")
        let pso: any MTLComputePipelineState
        if let v = variational, v.margin > 0, rows > 1 {
            pso = try hal.pipeline("qwg_head_argmax_fin_variational")
            enc.setComputePipelineState(pso)
            enc.bindTensors(keysHi, keysLo, token, startIndex: 0)
            enc.setUInt32s(slots, startIndex: 3)
            enc.bindTensors(v.logits, v.draftTokens, startIndex: 4)
            enc.setUInt32s(v.vocab, v.totalRows, startIndex: 6)
            enc.setPod(v.margin, index: 8)
            enc.setPod(v.minLogProb, index: 9)
        } else {
            pso = try hal.pipeline("qwg_head_argmax_fin")
            enc.setComputePipelineState(pso)
            enc.bindTensors(keysHi, keysLo, token, startIndex: 0)
            enc.setUInt32s(slots, startIndex: 3)
        }
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: 1, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: pso.clampedSimdThreads(1024), height: 1, depth: 1),
            pipeline: pso
        )
    }

    /// HQ4/AQ4/AQ8/SHVQ4 f32 GEMM: Apple10 uses 32-token tiles at 32 rows, or 33--63 rows when K >= 2N, for epi 0--3.
    /// epi: 0 none, 1 silu(y / scale), 2 sigmoid, 3 silu(y / scale) + H_32.
    public static func encodeHQ4F32BM(_ enc: any MTLComputeCommandEncoder, hal: QWHal, weight: QWWeightView,
                                      x: QWTensorValue, y: QWTensorValue, rows: Int,
                                      epi: UInt32 = 0, scale: Float = 1) throws {
        if weight.isSWAR {
            guard epi <= 2 else {
                throw QWGemmError.badWeights("encodeHQ4F32BM does not support \(weight.formatName) with epi=\(epi)")
            }
            try QWGemmSWAR.encodeProjection(
                enc, hal: hal, weight: weight, x: x, y: y, rows: rows, epi: epi, scale: scale
            )
            return
        }
        if weight.isInt8NAX {
            guard epi <= 2 else {
                throw QWGemmError.badWeights("encodeHQ4F32BM does not support \(weight.formatName) with epi=\(epi)")
            }
            try QWGemmW4A8.encodeProjection(
                enc, hal: hal, weight: weight, x: x, y: y, rows: rows, epi: epi, scale: scale
            )
            return
        }
        if weight.containerKind == .bf16 && epi == 0 && scale == 1 {
            let inDt = QWFPElemDtype(qwdType: x.shape.dtype) ?? .f32
            let outDt = QWFPElemDtype(qwdType: y.shape.dtype) ?? .f32
            try QWGemmFP.encodeBF16(enc, hal: hal,
                                    weight: QWGemmFP.BF16Bank(weights: weight.blocks, n: weight.n, k: weight.k),
                                    x: QWFPBufferSlice(x), y: QWFPBufferSlice(y),
                                    m: rows, inDtype: inDt, outDtype: outDt)
            return
        }
        let bmNTiles = (weight.n + 31) / 32
        let smallRows = rows <= 32
            || (rows < 64 && (bmNTiles < max(1, hal.caps.gpuCores) || weight.k / 2 >= weight.n))
        let smallEligible = smallRows && epi <= 3 && hal.caps.supportsSimdgroupMMA
        let bm32Name: String? = switch weight.containerKind {
        case .incumbentHQ4G32 where smallEligible:
            "qwg_gemm_q4g_f32_bm32"
        case .nativeAffine(4, let g) where smallEligible && (g == 32 || g == 64),
             .rotatedHQ(4, let g) where smallEligible && (g == 32 || g == 64):
            "qwg_gemm_aq4_g\(g)_f32_bm32"
        case .nativeAffine(8, 32) where smallEligible,
             .rotatedHQ(8, 32) where smallEligible:
            "qwg_gemm_aq8_g32_f32_bm32"
        case .shvq(4, let g) where smallEligible && (g == 32 || g == 64):
            "qwg_gemm_shvq4_g\(g)_f32_bm32"
        default:
            nil
        }
        let smallTile = bm32Name != nil
        let name: String
        if let bm32Name {
            name = bm32Name
        } else if weight.containerKind == .incumbentHQ4G32 {
            name = "qwg_gemm_q4g_f32_bm"
        } else {
            guard let aqName = QWGemmAQ.f32BMKernelName(bits: weight.bits, group: weight.groupSize,
                                                        isSHVQ: weight.containerKind.isSHVQ) else {
                throw QWGemmError.badWeights("no affine-quantised f32 bm kernel for \(weight.bits)-bit group \(weight.groupSize)")
            }
            name = aqName
        }
        enc.setComputePipelineState(try hal.pipeline(name))
        enc.bindTensors(weight.blocks, x, y, startIndex: 0)
        enc.setUInt32s(rows, weight.n, weight.k, Int(epi), startIndex: 3)
        enc.setPod(scale, index: 7)
        let tileRows = smallTile ? 32 : 64
        enc.dispatchThreadgroups(MTLSize(width: (weight.n + 31) / 32, height: (rows + tileRows - 1) / tileRows, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: smallTile ? 128 : 256, height: 1, depth: 1))
    }

    /// Embedding gather from a raw-bf16 table: out[c*hidden + d] = bf16(table[token*hidden + d])
    /// tiled over hc streams. The token id is read on-device (head token tensor), so the
    /// decode step needs no host staging of the input stream.
    public static func encodeEmbedBf16F32(_ enc: any MTLComputeCommandEncoder, hal: QWHal,
                                          table: QWTensorValue, token: QWTensorValue, out: QWTensorValue,
                                          hidden: Int, hc: Int, rows: Int = 1) throws {
        enc.setComputePipelineState(try hal.pipeline("qwg_embed_bf16_f32"))
        enc.bindTensors(table, token, out, startIndex: 0)
        enc.setUInt32s(hidden, hc, startIndex: 3)
        enc.dispatchThreadgroups(MTLSize(width: (hidden * hc + 255) / 256, height: rows, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// Dense HQ4/AQ/SHVQ GEMM on the NAX/MPP units with single-pass f16 activations: y32[rows, N] = x16 . W^T.
    public static func encodeNaxF32(_ enc: any MTLComputeCommandEncoder, hal: QWHal, weight: QWWeightView,
                                    x16: QWTensorValue, y16: QWTensorValue, y32: QWTensorValue, rows: Int,
                                    w4a8Scratch: QWW4A8Scratch? = nil) throws {
        if weight.isSWAR {
            try QWGemmSWAR.encodeProjection(
                enc, hal: hal, weight: weight, x: x16, y: y32, rows: rows, scratch: w4a8Scratch
            )
            return
        }
        if weight.isInt8NAX {
            try QWGemmW4A8.encodeProjection(
                enc, hal: hal, weight: weight, x: x16, y: y32, rows: rows, scratch: w4a8Scratch
            )
            return
        }
        if weight.containerKind == .bf16 {
            let inDt = QWFPElemDtype(qwdType: x16.shape.dtype) ?? .f16
            let outDt = QWFPElemDtype(qwdType: y32.shape.dtype) ?? .f32
            try QWGemmFP.encodeBF16(enc, hal: hal,
                                    weight: QWGemmFP.BF16Bank(weights: weight.blocks, n: weight.n, k: weight.k),
                                    x: QWFPBufferSlice(x16), y: QWFPBufferSlice(y32),
                                    m: rows, inDtype: inDt, outDtype: outDt)
            return
        }
        precondition(weight.k % 64 == 0, "dense NAX needs K multiple of 64")
        // BM64 measures faster than BM128 at every M for both containers (M5 Max: 60-64 vs 26-56 TFLOPS).
        let useNAX = hal.caps.isMetal4TensorCapable
        let name: String
        var isSHVQTG16 = false
        switch weight.containerKind {
        case .incumbentHQ4G32:
            name = useNAX ? "qwg_gemm_q4g_nax_f32" : "qwg_gemm_q4g_sg_f32"
        case .shvq(let bits, let group), .rotatedHQ(let bits, let group), .nativeAffine(let bits, let group):
            if useNAX, rows <= 16, weight.n >= 1024, weight.k >= 1024,
               let tg16Name = QWGemmAQ.naxTG16F32KernelName(bits: bits, group: group, isSHVQ: weight.containerKind.isSHVQ) {
                name = tg16Name
                isSHVQTG16 = true
            } else {
                guard let aqName = QWGemmAQ.naxF32KernelName(bits: bits, group: group,
                                                             isSHVQ: weight.containerKind.isSHVQ,
                                                             useNAX: useNAX) else {
                    throw QWGemmError.badWeights("no affine-quantised nax f32 kernel for \(bits)-bit group \(group)")
                }
                name = aqName
            }
        case .bf16:
            let inDt = QWFPElemDtype(qwdType: x16.shape.dtype) ?? .f16
            let outDt = QWFPElemDtype(qwdType: y32.shape.dtype) ?? .f32
            try QWGemmFP.encodeBF16(enc, hal: hal,
                                    weight: QWGemmFP.BF16Bank(weights: weight.blocks, n: weight.n, k: weight.k),
                                    x: QWFPBufferSlice(x16), y: QWFPBufferSlice(y32),
                                    m: rows, inDtype: inDt, outDtype: outDt)
            return
        case .f16, .w4a8Swiz, .w8a8Swiz, .swar:
            throw QWGemmError.badWeights("no nax f32 kernel for \(weight.formatName)")
        }
        enc.setComputePipelineState(try hal.pipeline(name))
        enc.bindTensors(weight.blocks, x16, y16, y32, startIndex: 0)
        let outBytes = (y32.shape.dtype == .f16 || y32.shape.dtype == .bf16) ? 2 : 4
        let flag = y32.shape.dtype == .f16 ? Int(bitPattern: 0x8000_0000)
            : (y32.shape.dtype == .bf16 ? 0x1000_0000 : 0)
        enc.setUInt32s(weight.n, weight.k, startIndex: 5)
        let chunk = naxRowChunk(rows: rows, k: weight.k, gpuCores: hal.caps.gpuCores)
        let nTiles = (weight.n + 63) / 64
        var r0 = 0
        while r0 < rows {
            let r = min(chunk, rows - r0)
            let bm = useNAX
                ? selectDenseNAXBm(rows: r, nTiles: nTiles, caps: hal.caps)
                : selectDenseSGBm(rows: r, nTiles: nTiles, caps: hal.caps)
            let useNarrowBN32 = useNAX && !weight.isSHVQ && bm == 16
                && weight.n % 32 == 0 && nTiles < max(1, hal.caps.gpuCores)
            let useSHVQWK4 = isSHVQTG16 && weight.n % 16 == 0 && weight.k % 256 == 0
                && nTiles < max(1, hal.caps.gpuCores) * 4
            let useSHVQWK2 = isSHVQTG16 && !useSHVQWK4 && weight.n % 32 == 0 && weight.k % 128 == 0
                && nTiles < max(1, hal.caps.gpuCores) * 4
            let modeBits = useSHVQWK4 ? 0x6000_0000
                : (useSHVQWK2 ? 0x4000_0000
                : (useNarrowBN32 ? 0x6000_0000 : (bm == 16 ? 0x2000_0000 : (bm == 32 ? 0x4000_0000 : 0))))
            if r0 > 0 {
                x16.slice(byteOffset: r0 * weight.k * 2, count: r * weight.k).bind(enc, index: 1)
                y32.slice(byteOffset: r0 * weight.n * outBytes, count: r * weight.n).bind(enc, index: 3)
            }
            enc.setUInt32s(r | flag | modeBits, startIndex: 4)
            let gridW = useSHVQWK4 ? ((weight.n + 15) / 16)
                : ((useSHVQWK2 || useNarrowBN32) ? ((weight.n + 31) / 32) : nTiles)
            let tptg = useNarrowBN32 ? 64 : 128
            enc.dispatchThreadgroups(MTLSize(width: gridW, height: (r + bm - 1) / bm, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: tptg, height: 1, depth: 1))
            r0 += r
        }
    }

    private static let sgBM64Override: String? = ProcessInfo.processInfo.environment["QW_SG_BM64"]

    /// Selects BM tile height (16, 32, or 64) for M1-M4 simdgroup dense prefill GEMMs.
    /// Uses BM=64 when the resulting grid keeps >= 2 TGs/core busy (scales cleanly from 10c M3 to 80c M3 Ultra).
    public static func selectDenseSGBm(rows: Int, nTiles: Int, caps: QWDeviceCaps) -> Int {
        let cores = max(1, caps.gpuCores)
        if rows <= 16 { return 16 }
        if rows <= 32 { return nTiles < cores ? 16 : 32 }
        if sgBM64Override == "0" { return 32 }
        if nTiles * ((rows + 63) / 64) >= cores * 2 {
            return 64
        }
        return 32
    }

    /// Selects BM tile height (16, 32, or 64) for Metal 4 NAX dense prefill GEMMs across M5..M5 Ultra.
    /// Drops BM=64 to BM=32 (or BM=32 to BM=16 for rows <= 32) when the grid would leave GPU cores idle (`grid < gpuCores`).
    public static func selectDenseNAXBm(
        rows: Int, nTiles: Int, gpuCores: Int, supportsSmallTile: Bool = true
    ) -> Int {
        guard supportsSmallTile else { return 64 }
        let cores = max(1, gpuCores)
        if rows <= 16 { return 16 }
        if rows <= 32 { return nTiles < cores ? 16 : 32 }
        if nTiles * ((rows + 63) / 64) < cores { return 32 }
        return 64
    }

    /// Convenience overload deriving GPU core count and small-tile support from `QWDeviceCaps`.
    public static func selectDenseNAXBm(rows: Int, nTiles: Int, caps: QWDeviceCaps) -> Int {
        selectDenseNAXBm(rows: rows, nTiles: nTiles, gpuCores: caps.gpuCores, supportsSmallTile: caps.supportsSimdgroupMMA)
    }

    /// Row chunk that keeps the f16 activation panel re-read by every column tile resident in the SLC.
    /// Scales cache budget by GPU tier: 48 MiB (>=56c Ultra), 24 MiB (25..55c Max), 12 MiB (13..24c Pro), 6 MiB (<13c Base).
    public static func naxRowChunk(rows: Int, k: Int, gpuCores: Int = 40) -> Int {
        let budget = QWDeviceCaps.slcBudgetBytes(forGPUCores: gpuCores)
        let minChunk: Int
        if gpuCores >= 56 {
            minChunk = 1024
        } else if gpuCores >= 25 {
            minChunk = 512
        } else if gpuCores >= 13 {
            minChunk = 256
        } else {
            minChunk = 128
        }
        guard rows * k * 2 > budget else { return rows }
        return max(minChunk, (budget / (k * 2)) / 64 * 64)
    }

    /// Unified dense HQ4 projection over `rows` f32 activations, automatically selecting Single-Pass NAX (`rows >= minNaxRows`),
    /// batched weight-stationary f32 GEMM (`rows >= 32`), or 4-row f32 GEMV.
    public static func encodeDenseProjF32(_ enc: any MTLComputeCommandEncoder, hal: QWHal, weight: QWWeightView,
                                          x: QWTensorValue, y: QWTensorValue,
                                          naxX16: QWTensorValue, naxY16: QWTensorValue, maxTileWidth: Int,
                                          rows: Int, epi: UInt32 = 0, scale: Float = 1,
                                          x16Precast: QWTensorValue? = nil,
                                          minNaxRows: Int = 64) throws {
        if weight.containerKind == .bf16 && epi == 0 && scale == 1 {
            let src = x16Precast ?? x
            let inDt = QWFPElemDtype(qwdType: src.shape.dtype) ?? .f32
            let outDt = QWFPElemDtype(qwdType: y.shape.dtype) ?? .f32
            try QWGemmFP.encodeBF16(enc, hal: hal,
                                    weight: QWGemmFP.BF16Bank(weights: weight.blocks, n: weight.n, k: weight.k),
                                    x: QWFPBufferSlice(src), y: QWFPBufferSlice(y),
                                    m: rows, inDtype: inDt, outDtype: outDt)
            return
        }
        if weight.isSWAR {
            try QWGemmSWAR.encodeProjection(
                enc, hal: hal, weight: weight, x: x16Precast ?? x, y: y, rows: rows, epi: epi, scale: scale
            )
            return
        }
        if weight.isInt8NAX {
            try QWGemmW4A8.encodeProjection(
                enc, hal: hal, weight: weight, x: x16Precast ?? x, y: y, rows: rows, epi: epi, scale: scale
            )
            return
        }
        let count = rows * weight.k
        let hasNaxScratch = x16Precast != nil
            || (naxX16.shape.dtype == .f16 && naxX16.shape.elementCount >= count
                && naxY16.shape.dtype == .f16 && naxY16.shape.elementCount >= count)
        if hal.caps.supportsSimdgroupMMA && rows >= minNaxRows && epi == 0 && scale == 1 &&
           weight.k % 64 == 0 && weight.k <= maxTileWidth && hasNaxScratch {
            if let precast = x16Precast {
                let xHi = precast.slice(byteOffset: 0, count: count, dtype: .f16)
                try encodeNaxF32(enc, hal: hal, weight: weight, x16: xHi, y16: xHi, y32: y, rows: rows)
            } else {
                let xHi = naxX16.slice(byteOffset: 0, count: count, dtype: .f16)
                let xLo = naxY16.slice(byteOffset: 0, count: count, dtype: .f16)
                try encodeCast(enc, hal: hal, x32: x, y16: xHi, count: count)
                enc.memoryBarrier(scope: .buffers)
                try encodeNaxF32(enc, hal: hal, weight: weight, x16: xHi, y16: xLo, y32: y, rows: rows)
            }
        } else if rows >= 32 {
            try encodeHQ4F32BM(enc, hal: hal, weight: weight, x: x, y: y, rows: rows, epi: epi, scale: scale)
        } else {
            try encodeHQ4F32V4(enc, hal: hal, weight: weight, x: x, y: y, rows: rows, epi: epi, scale: scale)
        }
    }
}
