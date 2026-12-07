// QWHFTensorCanonicalizer.swift — GPU dequant/permute wrappers and 1:1 HF tensor canonicalizer.
// Maps raw HF, VLM, HCA, MLA, GDN/KDA, mHC, and Inkling-2 names onto canonical engine tensors.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL
import QWQuant

/// Host compute-encoder wrappers for all 11 kernels in `Sources/QWMetal/quant/qw_hf_dequant.metal`.
public final class QWHFDequantEncoder: @unchecked Sendable {
    private struct FP8B128Params {
        var slices, N, K, blockN, blockK, scaleRows, scaleCols, scaleDtype, outIsF16: UInt32
    }
    private struct BlockDequantParams {
        var rows, K, outIsF16, flags, rowsPerExpert, experts: UInt32
    }
    private struct MlaQParams { var qHeads, nopeDim, ropeDim, inDim: UInt32 }
    private struct GdnParams { var qkHeads, vHeads, kDim, vDim, hidden, hasBA: UInt32 }
    private struct SplitW13Params { var experts, intermediate, wRowBytes, scRowBytes, dstExpertRows, upRowBase: UInt32 }
    private struct F32TapParams {
        var rows, hidden, streams, meanStreams, dstRowStride, dstColOffset, srcRowOffset, dstRowOffset: UInt32
    }

    public let hal: QWHal
    private let errBuf: any MTLBuffer
    private let lock = NSLock()
    private static let max1DChunkElems = 65535 * 256 * 4

    public init(hal: QWHal) throws {
        self.hal = hal
        guard let buf = hal.device.makeBuffer(length: 16, options: .storageModeShared) else {
            throw QWStreamingSourceError.invalidLayout(name: "errFlag", reason: "cannot allocate GPU error flag")
        }
        self.errBuf = buf
    }

    private func runChecked(name: String, _ encode: (any MTLComputeCommandEncoder) throws -> Void) throws {
        try lock.withLock {
            let errPtr = errBuf.contents()
            try withExtendedLifetime(errBuf) {
                errPtr.storeBytes(of: UInt32(0), as: UInt32.self)
                guard let (cb, enc) = hal.begin() else {
                    throw QWStreamingSourceError.invalidLayout(name: name, reason: "no Metal command buffer")
                }
                try encode(enc)
                hal.end(cb, enc)
                cb.waitUntilCompleted()
                if cb.error != nil || cb.status == .error {
                    throw hal.annotatedCommandBufferError(cb, context: "QWHFDequantEncoder(\(name))")
                }
                let flag = errPtr.load(as: UInt32.self)
                if (flag & 1) != 0 {
                    throw QWStreamingSourceError.invalidLayout(
                        name: name, reason: "non-finite value (NaN/Inf or FP8 0x7F / UE8M0 0xFF sentinel) in GPU dequant/cast")
                }
                if (flag & 2) != 0 {
                    throw QWStreamingSourceError.invalidLayout(
                        name: name, reason: "value exceeds FP16 range (|x| > 65504) during GPU dequant/cast")
                }
            }
        }
    }

    private func runUnchecked(name: String, _ encode: (any MTLComputeCommandEncoder) throws -> Void) throws {
        guard let (cb, enc) = hal.begin() else {
            throw QWStreamingSourceError.invalidLayout(name: name, reason: "no Metal command buffer")
        }
        try encode(enc)
        hal.end(cb, enc)
        cb.waitUntilCompleted()
        if cb.error != nil || cb.status == .error {
            throw hal.annotatedCommandBufferError(cb, context: "QWHFDequantEncoder(\(name))")
        }
    }

    public func dequantFP8B128(
        name: String, src: any MTLBuffer, srcOffset: Int, scaleInv: any MTLBuffer, scaleOffset: Int,
        dst: any MTLBuffer, dstOffset: Int, slices: Int, n: Int, k: Int,
        blockN: Int, blockK: Int, scaleDtype: UInt32, outIsF16: Bool
    ) throws {
        guard slices > 0, n > 0, k > 0, blockN > 0, blockK > 0 else { return }
        let pso = try hal.pipeline("qwg_hf_dequant_fp8_b128")
        let sRows = (n + blockN - 1) / blockN, sCols = (k + blockK - 1) / blockK
        var p = FP8B128Params(slices: UInt32(slices), N: UInt32(n), K: UInt32(k),
                              blockN: UInt32(blockN), blockK: UInt32(blockK),
                              scaleRows: UInt32(sRows), scaleCols: UInt32(sCols),
                              scaleDtype: scaleDtype, outIsF16: outIsF16 ? 1 : 0)
        let tg = MTLSize(width: 32, height: 8, depth: 1)
        let cols4 = (k + 3) / 4
        let grid = MTLSize(width: (cols4 + 31) / 32, height: (n + 7) / 8, depth: slices)
        try runChecked(name: name) { enc in
            enc.setComputePipelineState(pso)
            enc.setBuffer(src, offset: srcOffset, index: 0)
            enc.setBuffer(scaleInv, offset: scaleOffset, index: 1)
            enc.setBuffer(dst, offset: dstOffset, index: 2)
            enc.setBuffer(errBuf, offset: 0, index: 3)
            enc.setBytes(&p, length: MemoryLayout<FP8B128Params>.stride, index: 4)
            enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
        }
    }

    public func dequantMXFP4G32(
        name: String, weights: any MTLBuffer, wOffset: Int, scales: any MTLBuffer, scOffset: Int,
        dst: any MTLBuffer, dstOffset: Int, rows: Int, k: Int, outIsF16: Bool
    ) throws {
        guard rows > 0, k > 0 else { return }
        let pso = try hal.pipeline("qwg_hf_dequant_mxfp4_g32")
        var p = BlockDequantParams(rows: UInt32(rows), K: UInt32(k), outIsF16: outIsF16 ? 1 : 0,
                                   flags: 0, rowsPerExpert: 0, experts: 0)
        let tg = MTLSize(width: 32, height: 8, depth: 1)
        let grid = MTLSize(width: (((k + 7) / 8) + 31) / 32, height: (rows + 7) / 8, depth: 1)
        try runChecked(name: name) { enc in
            enc.setComputePipelineState(pso)
            enc.setBuffer(weights, offset: wOffset, index: 0)
            enc.setBuffer(scales, offset: scOffset, index: 1)
            enc.setBuffer(dst, offset: dstOffset, index: 2)
            enc.setBuffer(errBuf, offset: 0, index: 3)
            enc.setBytes(&p, length: MemoryLayout<BlockDequantParams>.stride, index: 4)
            enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
        }
    }

    public func dequantMXFP8G32(
        name: String, weights: any MTLBuffer, wOffset: Int, scales: any MTLBuffer, scOffset: Int,
        dst: any MTLBuffer, dstOffset: Int, rows: Int, k: Int, outIsF16: Bool
    ) throws {
        guard rows > 0, k > 0 else { return }
        let pso = try hal.pipeline("qwg_hf_dequant_mxfp8_g32")
        var p = BlockDequantParams(rows: UInt32(rows), K: UInt32(k), outIsF16: outIsF16 ? 1 : 0,
                                   flags: 0, rowsPerExpert: 0, experts: 0)
        let tg = MTLSize(width: 32, height: 8, depth: 1)
        let grid = MTLSize(width: (((k + 3) / 4) + 31) / 32, height: (rows + 7) / 8, depth: 1)
        try runChecked(name: name) { enc in
            enc.setComputePipelineState(pso)
            enc.setBuffer(weights, offset: wOffset, index: 0)
            enc.setBuffer(scales, offset: scOffset, index: 1)
            enc.setBuffer(dst, offset: dstOffset, index: 2)
            enc.setBuffer(errBuf, offset: 0, index: 3)
            enc.setBytes(&p, length: MemoryLayout<BlockDequantParams>.stride, index: 4)
            enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
        }
    }

    public func dequantNVFP4G16(
        name: String, weights: any MTLBuffer, wOffset: Int, scales: any MTLBuffer, scOffset: Int,
        scales2: (any MTLBuffer)?, s2Offset: Int = 0, dst: any MTLBuffer, dstOffset: Int,
        rows: Int, k: Int, outIsF16: Bool, splitGateUpS2: Bool = false, rowsPerExpert: Int = 0, experts: Int = 0
    ) throws {
        guard rows > 0, k > 0 else { return }
        let pso = try hal.pipeline("qwg_hf_dequant_nvfp4_g16")
        let flags: UInt32 = (scales2 != nil ? 1 : 0) | (splitGateUpS2 ? 2 : 0)
        var p = BlockDequantParams(rows: UInt32(rows), K: UInt32(k), outIsF16: outIsF16 ? 1 : 0,
                                   flags: flags, rowsPerExpert: UInt32(rowsPerExpert), experts: UInt32(experts))
        let tg = MTLSize(width: 32, height: 8, depth: 1)
        let grid = MTLSize(width: (((k + 7) / 8) + 31) / 32, height: (rows + 7) / 8, depth: 1)
        let s2Buf = scales2 ?? scales
        let s2Off = scales2 != nil ? s2Offset : scOffset
        try runChecked(name: name) { enc in
            enc.setComputePipelineState(pso)
            enc.setBuffer(weights, offset: wOffset, index: 0)
            enc.setBuffer(scales, offset: scOffset, index: 1)
            enc.setBuffer(s2Buf, offset: s2Off, index: 2)
            enc.setBuffer(dst, offset: dstOffset, index: 3)
            enc.setBuffer(errBuf, offset: 0, index: 4)
            enc.setBytes(&p, length: MemoryLayout<BlockDequantParams>.stride, index: 5)
            enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
        }
    }

    private func runCastKernel(
        kernel: String, name: String, src: any MTLBuffer, srcOffset: Int, srcElemBytes: Int,
        dst: any MTLBuffer, dstOffset: Int, dstElemBytes: Int, count: Int
    ) throws {
        guard count > 0 else { return }
        let pso = try hal.pipeline(kernel)
        let tg = MTLSize(width: 256, height: 1, depth: 1)
        var done = 0
        while done < count {
            let chunk = min(Self.max1DChunkElems, count - done)
            var cnt = UInt32(chunk)
            let tgs = (((chunk + 3) / 4) + 255) / 256
            try runChecked(name: name) { enc in
                enc.setComputePipelineState(pso)
                enc.setBuffer(src, offset: srcOffset + done * srcElemBytes, index: 0)
                enc.setBuffer(dst, offset: dstOffset + done * dstElemBytes, index: 1)
                enc.setBuffer(errBuf, offset: 0, index: 2)
                enc.setBytes(&cnt, length: 4, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: tgs, height: 1, depth: 1), threadsPerThreadgroup: tg)
            }
            done += chunk
        }
    }

    public func castF32ToBF16(name: String, src: any MTLBuffer, srcOffset: Int,
                              dst: any MTLBuffer, dstOffset: Int, count: Int) throws {
        try runCastKernel(kernel: "qwg_hf_cast_f32_to_bf16", name: name,
                          src: src, srcOffset: srcOffset, srcElemBytes: 4,
                          dst: dst, dstOffset: dstOffset, dstElemBytes: 2, count: count)
    }

    public func castF16ToBF16(name: String, src: any MTLBuffer, srcOffset: Int,
                              dst: any MTLBuffer, dstOffset: Int, count: Int) throws {
        try runCastKernel(kernel: "qwg_hf_cast_f16_to_bf16", name: name,
                          src: src, srcOffset: srcOffset, srcElemBytes: 2,
                          dst: dst, dstOffset: dstOffset, dstElemBytes: 2, count: count)
    }

    public func castBF16ToF16(name: String, src: any MTLBuffer, srcOffset: Int,
                              dst: any MTLBuffer, dstOffset: Int, count: Int) throws {
        try runCastKernel(kernel: "qwg_hf_cast_bf16_to_f16", name: name,
                          src: src, srcOffset: srcOffset, srcElemBytes: 2,
                          dst: dst, dstOffset: dstOffset, dstElemBytes: 2, count: count)
    }

    public func deinterleaveMLAQBF16(
        name: String, src: any MTLBuffer, srcOffset: Int,
        dstNope: any MTLBuffer, nopeOffset: Int, dstRope: any MTLBuffer, ropeOffset: Int,
        qHeads: Int, nopeDim: Int, ropeDim: Int, inDim: Int
    ) throws {
        let totalRows = qHeads * (nopeDim + ropeDim)
        guard totalRows > 0, inDim > 0 else { return }
        let pso = try hal.pipeline("qwg_hf_deinterleave_mla_q_bf16")
        var p = MlaQParams(qHeads: UInt32(qHeads), nopeDim: UInt32(nopeDim),
                           ropeDim: UInt32(ropeDim), inDim: UInt32(inDim))
        let tg = MTLSize(width: 32, height: 8, depth: 1)
        let grid = MTLSize(width: (((inDim + 3) / 4) + 31) / 32, height: (totalRows + 7) / 8, depth: 1)
        try runUnchecked(name: name) { enc in
            enc.setComputePipelineState(pso)
            enc.setBuffer(src, offset: srcOffset, index: 0)
            enc.setBuffer(dstNope, offset: nopeOffset, index: 1)
            enc.setBuffer(dstRope, offset: ropeOffset, index: 2)
            enc.setBytes(&p, length: MemoryLayout<MlaQParams>.stride, index: 3)
            enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
        }
    }

    public func deinterleaveGDNQkvzBABF16(
        name: String, srcQkvz: any MTLBuffer, qkvzOffset: Int, srcBA: any MTLBuffer, baOffset: Int,
        dstQkv: any MTLBuffer, qkvOffset: Int, dstZ: any MTLBuffer, zOffset: Int,
        dstA: any MTLBuffer, aOffset: Int, dstB: any MTLBuffer, bOffset: Int,
        qkHeads: Int, vHeads: Int, kDim: Int, vDim: Int, hidden: Int, hasBA: Bool
    ) throws {
        guard qkHeads > 0, vHeads > 0, hidden > 0 else { return }
        let pso = try hal.pipeline("qwg_hf_deinterleave_gdn_qkvz_ba_bf16")
        let vPerK = vHeads / qkHeads
        let totalRows = qkHeads * (2 * kDim + 2 * vPerK * vDim) + (hasBA ? (2 * vHeads) : 0)
        var p = GdnParams(qkHeads: UInt32(qkHeads), vHeads: UInt32(vHeads), kDim: UInt32(kDim),
                          vDim: UInt32(vDim), hidden: UInt32(hidden), hasBA: hasBA ? 1 : 0)
        let tg = MTLSize(width: 32, height: 8, depth: 1)
        let grid = MTLSize(width: (((hidden + 3) / 4) + 31) / 32, height: (totalRows + 7) / 8, depth: 1)
        try runUnchecked(name: name) { enc in
            enc.setComputePipelineState(pso)
            enc.setBuffer(srcQkvz, offset: qkvzOffset, index: 0)
            enc.setBuffer(srcBA, offset: baOffset, index: 1)
            enc.setBuffer(dstQkv, offset: qkvOffset, index: 2)
            enc.setBuffer(dstZ, offset: zOffset, index: 3)
            enc.setBuffer(dstA, offset: aOffset, index: 4)
            enc.setBuffer(dstB, offset: bOffset, index: 5)
            enc.setBytes(&p, length: MemoryLayout<GdnParams>.stride, index: 6)
            enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
        }
    }

    public func splitW13Interleaved(
        name: String, srcW: any MTLBuffer, srcWOffset: Int, srcSc: any MTLBuffer, srcScOffset: Int,
        dstGateW: any MTLBuffer, gateWOffset: Int, dstUpW: any MTLBuffer, upWOffset: Int,
        dstGateSc: any MTLBuffer, gateScOffset: Int, dstUpSc: any MTLBuffer, upScOffset: Int,
        experts: Int, intermediate: Int, wRowBytes: Int, scRowBytes: Int,
        dstExpertRows: Int, upRowBase: Int
    ) throws {
        let totalRows = experts * 2 * intermediate
        let maxRowB = max(wRowBytes, scRowBytes)
        guard totalRows > 0, maxRowB > 0 else { return }
        let pso = try hal.pipeline("qwg_hf_split_w13_nvfp4")
        var p = SplitW13Params(experts: UInt32(experts), intermediate: UInt32(intermediate),
                               wRowBytes: UInt32(wRowBytes), scRowBytes: UInt32(scRowBytes),
                               dstExpertRows: UInt32(dstExpertRows), upRowBase: UInt32(upRowBase))
        let tg = MTLSize(width: 32, height: 8, depth: 1)
        let grid = MTLSize(width: (((maxRowB + 3) / 4) + 31) / 32, height: (totalRows + 7) / 8, depth: 1)
        try runUnchecked(name: name) { enc in
            enc.setComputePipelineState(pso)
            enc.setBuffer(srcW, offset: srcWOffset, index: 0)
            enc.setBuffer(srcSc, offset: srcScOffset, index: 1)
            enc.setBuffer(dstGateW, offset: gateWOffset, index: 2)
            enc.setBuffer(dstUpW, offset: upWOffset, index: 3)
            enc.setBuffer(dstGateSc, offset: gateScOffset, index: 4)
            enc.setBuffer(dstUpSc, offset: upScOffset, index: 5)
            enc.setBytes(&p, length: MemoryLayout<SplitW13Params>.stride, index: 6)
            enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
        }
    }

    public func encodeF32ToBF16Tap(
        on enc: any MTLComputeCommandEncoder,
        src: any MTLBuffer, srcOffset: Int, dst: any MTLBuffer, dstOffset: Int,
        errFlag: any MTLBuffer, errOffset: Int = 0,
        rows: Int, hidden: Int, streams: Int = 1, meanStreams: Bool = false,
        dstRowStride: Int, dstColOffset: Int = 0, srcRowOffset: Int = 0, dstRowOffset: Int = 0
    ) throws {
        guard rows > 0, hidden > 0 else { return }
        let pso = try hal.pipeline("qwg_hf_f32_to_bf16_tap")
        let s = max(1, streams), outCols = meanStreams ? hidden : (s * hidden)
        var p = F32TapParams(rows: UInt32(rows), hidden: UInt32(hidden), streams: UInt32(s),
                             meanStreams: meanStreams ? 1 : 0, dstRowStride: UInt32(dstRowStride),
                             dstColOffset: UInt32(dstColOffset), srcRowOffset: UInt32(srcRowOffset),
                             dstRowOffset: UInt32(dstRowOffset))
        let tg = MTLSize(width: 32, height: 8, depth: 1)
        let grid = MTLSize(width: (((outCols + 3) / 4) + 31) / 32, height: (rows + 7) / 8, depth: 1)
        enc.setComputePipelineState(pso)
        enc.setBuffer(src, offset: srcOffset, index: 0)
        enc.setBuffer(dst, offset: dstOffset, index: 1)
        enc.setBuffer(errFlag, offset: errOffset, index: 2)
        enc.setBytes(&p, length: MemoryLayout<F32TapParams>.stride, index: 3)
        enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
    }
}

/// Capability-driven canonicalizer resolving raw HF / VLM / MLX names and virtual fusions.
public enum QWHFTensorCanonicalizer {
    public static let prefixes = ["model.language_model.", "language_model.model.", "model.llm.", "model.", "language_model.", ""]

    public enum GDNPart: Sendable, Hashable { case qkv, z, a, b }

    public enum ResolvedPlan: Sendable {
        case direct(QWHFSafeTensorsIndex.TensorSlice)
        case concat([QWHFSafeTensorsIndex.TensorSlice])
        case mlaDeinterleavePart(src: QWHFSafeTensorsIndex.TensorSlice, wantNope: Bool, qHeads: Int, nopeDim: Int, ropeDim: Int)
        case mlaFusedQBGateIdx(qBParts: [QWHFSafeTensorsIndex.TensorSlice], needsDeinterleave: Bool,
                               qHeads: Int, nopeDim: Int, ropeDim: Int, extraParts: [QWHFSafeTensorsIndex.TensorSlice])
        case gdnDeinterleavePart(qkvz: QWHFSafeTensorsIndex.TensorSlice, ba: QWHFSafeTensorsIndex.TensorSlice?,
                                 part: GDNPart, qkHeads: Int, vHeads: Int, kDim: Int, vDim: Int, hidden: Int)
        case mhcBranchWeight(mappingProj: QWHFSafeTensorsIndex.TensorSlice, alphaPre: QWHFSafeTensorsIndex.TensorSlice?,
                             alphaPost: QWHFSafeTensorsIndex.TensorSlice?, alphaRes: QWHFSafeTensorsIndex.TensorSlice?,
                             streams: Int, hidden: Int, fixedIdentity: Bool)
        case mhcContractWeight(fn: QWHFSafeTensorsIndex.TensorSlice, scale: QWHFSafeTensorsIndex.TensorSlice?,
                               streams: Int, hidden: Int)
        case vhaFold(u: QWHFSafeTensorsIndex.TensorSlice, v: QWHFSafeTensorsIndex.TensorSlice, qHeads: Int)
        case ink2MessageQueries(cpq: QWHFSafeTensorsIndex.TensorSlice, cpkv: QWHFSafeTensorsIndex.TensorSlice)
        case zerosF32(count: Int)
    }

    public static func normGammaShift(for name: String, descriptor: QWModelDescriptor, isMLXCheckpoint: Bool) -> Float {
        if descriptor.inkling2Config != nil { return 0.0 }
        if name.hasSuffix("linear_attn.norm.weight") || name.hasSuffix(".o_norm.weight") { return 0.0 }
        return QWCheckpointTensorLoader.normGammaShift(
            normGammaIsPlusOne: descriptor.usesPlusOneRMSNorm, isMLXCheckpoint: isMLXCheckpoint)
    }

    public static func stripPrefix(_ name: String) -> String {
        for p in prefixes where !p.isEmpty && name.hasPrefix(p) { return String(name.dropFirst(p.count)) }
        return name
    }

    public static func splitLayerTail(_ name: String) -> (layer: Int, tail: String)? {
        let bare = stripPrefix(name)
        guard bare.hasPrefix("layers.") else { return nil }
        let rest = bare.dropFirst("layers.".count)
        guard let dot = rest.firstIndex(of: "."), let l = Int(rest[..<dot]) else { return nil }
        return (l, String(rest[rest.index(after: dot)...]))
    }

    public static func isLinearAttentionLayer(_ layer: Int, descriptor: QWModelDescriptor) -> Bool {
        guard layer >= 0 && layer < descriptor.layerTypes.count else { return false }
        let k = descriptor.layerTypes[layer].lowercased()
        return k == "linear_attention" || k == "gdn" || k == "kda"
    }

    public static func resolveDirect(
        _ name: String, index: QWHFSafeTensorsIndex, descriptor: QWModelDescriptor
    ) -> QWHFSafeTensorsIndex.TensorSlice? {
        if let hit = index.slice(name) { return hit }
        let bare = stripPrefix(name)
        for p in prefixes { if let hit = index.slice(p + bare) { return hit } }
        if let ink = ink2RawName(forBare: bare), let hit = index.slice(ink) { return hit }
        for alt in aliasTails(forBare: bare, descriptor: descriptor) {
            for p in prefixes { if let hit = index.slice(p + alt) { return hit } }
        }
        if bare == "lm_head.weight", descriptor.tieWordEmbeddings {
            return resolveDirect("embed_tokens.weight", index: index, descriptor: descriptor)
        }
        return nil
    }

    public static func resolve(
        _ name: String, index: QWHFSafeTensorsIndex, descriptor: QWModelDescriptor
    ) -> ResolvedPlan? {
        if let hit = resolveDirect(name, index: index, descriptor: descriptor) { return .direct(hit) }
        let bare = stripPrefix(name)
        if bare == "message_queries",
           let cpq = index.slice("model.llm.middle_cycle_cross_pass_queries"),
           let cpkv = index.slice("model.llm.middle_cycle_cross_pass_kv_queries") {
            return .ink2MessageQueries(cpq: cpq, cpkv: cpkv)
        }
        if bare == "lm_head.multimax",
           let ranges = resolveDirect("lm_head.multimax_ranges", index: index, descriptor: descriptor),
           let ts = resolveDirect("lm_head.multimax_ts", index: index, descriptor: descriptor) {
            return .concat([ranges, ts])
        }
        if (bare == "mhc_contract.weight" || bare == "hc_head.weight"), let mhc = descriptor.mhcConfig {
            if let fn = resolveDirect("mhc_contract.hc_head_fn", index: index, descriptor: descriptor)
                ?? resolveDirect("hc_head.hc_head_fn", index: index, descriptor: descriptor) {
                let sc = resolveDirect("mhc_contract.hc_head_scale", index: index, descriptor: descriptor)
                    ?? resolveDirect("hc_head.hc_head_scale", index: index, descriptor: descriptor)
                return .mhcContractWeight(fn: fn, scale: sc, streams: mhc.streams, hidden: descriptor.hidden)
            }
        }
        guard let (layer, tail) = splitLayerTail(bare) else { return nil }
        return resolveLayerVirtual(layer: layer, tail: tail, index: index, descriptor: descriptor)
    }

    private static func resolveLayerVirtual(
        layer l: Int, tail: String, index: QWHFSafeTensorsIndex, descriptor: QWModelDescriptor
    ) -> ResolvedPlan? {
        let blk = "layers.\(l)."
        let find: (String) -> QWHFSafeTensorsIndex.TensorSlice? = {
            resolveDirect(blk + $0, index: index, descriptor: descriptor)
        }
        if let attn = resolveAttentionVirtual(tail: tail, find: find, descriptor: descriptor) { return attn }
        return resolveBlockAndMoEVirtual(tail: tail, find: find, descriptor: descriptor)
    }

    private static func resolveAttentionVirtual(
        tail: String,
        find: (String) -> QWHFSafeTensorsIndex.TensorSlice?,
        descriptor: QWModelDescriptor
    ) -> ResolvedPlan? {
        let gdnMap: [String: GDNPart] = [
            "linear_attn.in_proj_qkv.weight": .qkv, "linear_attn.in_proj_z.weight": .z,
            "linear_attn.in_proj_a.weight": .a, "linear_attn.in_proj_b.weight": .b,
        ]
        if let part = gdnMap[tail],
           let qkvz = find("self_attn.in_proj_qkvz.weight") ?? find("linear_attn.in_proj_qkvz.weight") {
            let ba = find("self_attn.in_proj_ba.weight") ?? find("linear_attn.in_proj_ba.weight")
            return .gdnDeinterleavePart(
                qkvz: qkvz, ba: ba, part: part, qkHeads: max(1, descriptor.gdnQKHeads),
                vHeads: max(1, descriptor.gdnVHeads), kDim: descriptor.gdnHeadDim,
                vDim: descriptor.gdnHeadDim, hidden: descriptor.hidden)
        }
        if tail == "linear_attn.conv1d.weight" || tail == "self_attn.conv1d.weight" {
            if let q = find("self_attn.q_conv1d.weight") ?? find("attention.q_conv1d.weight"),
               let k = find("self_attn.k_conv1d.weight") ?? find("attention.k_conv1d.weight"),
               let v = find("self_attn.v_conv1d.weight") ?? find("attention.v_conv1d.weight") {
                return .concat([q, k, v])
            }
        }
        let mla = descriptor.mlaConfig
        let qHeads = mla?.qHeads ?? descriptor.hybridMLAConfig?.qHeads ?? descriptor.qHeads
        let nopeD = mla?.qkNopeHeadDim ?? descriptor.hybridMLAConfig?.qkNopeHeadDim ?? descriptor.qkNopeHeadDim ?? 0
        let ropeD = mla?.qkRopeHeadDim ?? descriptor.hybridMLAConfig?.qkRopeHeadDim ?? descriptor.qkRopeHeadDim ?? 0
        if (tail == "self_attn.q_b_nope_proj.weight" || tail == "self_attn.q_b_rope_proj.weight"
            || tail == "self_attn.q_nope_proj.weight" || tail == "self_attn.q_rope_proj.weight") {
            let useDirectQ = (tail.contains("q_nope") || tail.contains("q_rope")) || ((mla?.qLoraRank ?? descriptor.qLoraRank ?? 0) == 0)
            let qSrc = useDirectQ
                ? (find("self_attn.q_proj.weight") ?? find("attention.q_proj.weight") ?? find("self_attn.q_b_proj.weight"))
                : (find("self_attn.q_b_proj.weight") ?? find("attention.q_b_proj.weight"))
            if let qb = qSrc {
                return .mlaDeinterleavePart(src: qb, wantNope: tail.contains("nope"),
                                            qHeads: qHeads, nopeDim: nopeD, ropeDim: ropeD)
            }
        }
        if tail == "self_attn.q_b_gate_idx_proj.weight" {
            var extra: [QWHFSafeTensorsIndex.TensorSlice] = []
            let outGateMode = mla?.outputGateMode ?? (descriptor.attnOutputGate ? .elementWiseFromQLora : .none)
            if outGateMode == .elementWiseFromQLora, let gate = find("self_attn.gate_proj.weight") {
                extra.append(gate)
            }
            if let wqb = find("self_attn.indexer.wq_b.weight") ?? find("self_attn.core_attention.indexer.wq_b.weight") {
                extra.append(wqb)
            }
            if let qn = find("self_attn.q_b_nope_proj.weight"), let qr = find("self_attn.q_b_rope_proj.weight") {
                return .mlaFusedQBGateIdx(qBParts: [qn, qr], needsDeinterleave: false,
                                          qHeads: qHeads, nopeDim: nopeD, ropeDim: ropeD, extraParts: extra)
            }
            if let qb = find("self_attn.q_b_proj.weight") {
                return .mlaFusedQBGateIdx(qBParts: [qb], needsDeinterleave: true,
                                          qHeads: qHeads, nopeDim: nopeD, ropeDim: ropeD, extraParts: extra)
            }
        }
        if tail == "self_attn.fused_in_proj.weight",
           let qd = find("self_attn.linear_q_down_proj.weight"), let kv = find("self_attn.linear_kv_proj.weight"),
           let wkv = find("self_attn.core_attention.compressor.linear_wkv.weight") ?? find("self_attn.compress_kv.wkv.weight"),
           let wg = find("self_attn.core_attention.compressor.linear_wgate.weight") ?? find("self_attn.compress_kv.wgate.weight") {
            return .concat([qd, kv, wkv, wg])
        }
        if tail == "self_attn.q_up_gate_proj.weight",
           let qup = find("self_attn.linear_q_up_proj.weight"), let gate = find("self_attn.gate_proj.weight") {
            return .concat([qup, gate])
        }
        if tail == "self_attn.vha_mix.weight",
           let u = find("self_attn.vha_postmix_U"), let v = find("self_attn.vha_postmix_V") {
            return .vhaFold(u: u, v: v, qHeads: u.shape.first ?? descriptor.hcaConfig?.qHeads ?? qHeads)
        }
        return nil
    }

    private static func resolveBlockAndMoEVirtual(
        tail: String,
        find: (String) -> QWHFSafeTensorsIndex.TensorSlice?,
        descriptor: QWModelDescriptor
    ) -> ResolvedPlan? {
        if (tail == "mhc_attn.weight" || tail == "mhc_ffn.weight"), let mhc = descriptor.mhcConfig {
            let subs = tail == "mhc_attn.weight"
                ? ["self_attention_hyper_connection", "self_attn_hyper_connection"]
                : ["mlp_hyper_connection"]
            for sub in subs {
                if let mp = find("\(sub).mapping_proj.weight") {
                    return .mhcBranchWeight(
                        mappingProj: mp, alphaPre: find("\(sub).alpha_pre"),
                        alphaPost: find("\(sub).alpha_post"), alphaRes: find("\(sub).alpha_res"),
                        streams: mhc.streams, hidden: descriptor.hidden, fixedIdentity: mhc.fixedIdentity)
                }
            }
        }
        if tail == "mlp.gate.weight", descriptor.moeSplitFeatureRouting,
           let g0 = find("block_sparse_moe.gate.weight"), let g1 = find("block_sparse_moe.gate.weight_1") {
            return .concat([g0, g1])
        }
        if tail == "mlp.gate.e_score_correction_bias",
           (descriptor.topkMethod == "noaux_tc" || descriptor.moeRoutingConfig?.enableExpertBias == true),
           let nExp = descriptor.numExperts, nExp > 0 {
            return .zerosF32(count: nExp)
        }
        return nil
    }

    private static let ink2Globals: [String: String] = [
        "embed_tokens.weight": "model.llm.embed.weight", "embed_norm.weight": "model.llm.embed_norm.weight",
        "norm.weight": "model.llm.norm.weight", "lm_head.weight": "model.llm.unembed.weight",
        "final_input.query": "model.llm.attn_res.output_query",
    ]
    private static let ink2LayerTails: [String: String] = [
        "input_layernorm.weight": "attn_norm.weight", "q_input_layernorm.weight": "q_input_norm.weight",
        "k_input_layernorm.weight": "k_input_norm.weight", "v_input_layernorm.weight": "v_input_norm.weight",
        "post_attention_layernorm.weight": "mlp_norm.weight", "attn_sconv.conv.weight": "attn_sconv.weight",
        "mlp_sconv.conv.weight": "mlp_sconv.weight", "self_attn.q_proj.weight": "attn.wq_du.weight",
        "self_attn.k_proj.weight": "attn.wk_dv.weight", "self_attn.v_proj.weight": "attn.wv_dv.weight",
        "self_attn.o_proj.weight": "attn.wo_ud.weight", "self_attn.gate_proj.weight": "attn.gate_attn.weight",
        "self_attn.r_proj.weight": "attn.wr_du.weight", "self_attn.sink_proj.weight": "attn.attn_sink_proj.weight",
        "self_attn.q_proj.bias": "attn.wq_du.bias", "self_attn.o_proj.bias": "attn.wo_ud.bias",
        "self_attn.q_scale": "attn.q_l2_clip.scale", "self_attn.rel_scale": "attn.rel_l2_clip.scale",
        "self_attn.rel_proj": "attn.rel_logits_proj.proj", "self_attn.k_sconv.conv.weight": "attn.k_sconv.weight",
        "self_attn.v_sconv.conv.weight": "attn.v_sconv.weight", "self_attn.k_sconv.static_weight": "attn.k_sconv.static_w",
        "self_attn.v_sconv.static_weight": "attn.v_sconv.static_w", "self_attn.k_sconv.weight_proj.weight": "attn.k_sconv.weight_proj",
        "self_attn.v_sconv.weight_proj.weight": "attn.v_sconv.weight_proj", "mlp.gate_weight": "mlp.gate.weight",
        "mlp.e_score_correction_bias": "mlp.gate.bias",
    ]

    public static func ink2RawName(forBare bare: String) -> String? {
        if let g = ink2Globals[bare] { return g }
        guard let (l, tail) = splitLayerTail(bare) else { return nil }
        if tail == "mlp_input.query" { return "model.llm.attn_res.mlp_queries.\(l)" }
        if tail == "attention_input.query", l > 0 { return "model.llm.attn_res.attn_queries.\(l - 1)" }
        if let sub = ink2LayerTails[tail] { return "model.llm.layers.\(l).\(sub)" }
        return "model.llm.layers.\(l).\(tail)"
    }

    private static func aliasTails(forBare bare: String, descriptor: QWModelDescriptor) -> [String] {
        var out: [String] = []
        if bare == "embed_tokens.weight" { out.append("word_embeddings.weight") }
        if bare == "mhc_contract.bias" || bare == "hc_head.bias" {
            out.append(contentsOf: ["mhc_contract.hc_head_base", "hc_head.hc_head_base"])
        }
        guard let (l, tail) = splitLayerTail(bare) else { return out }
        let blk = "layers.\(l)."
        let staticMap: [String: [String]] = [
            "mlp.shared_expert_gate.weight": ["mlp.shared_expert_sigmoid.weight"],
            "mlp.shared_expert_sigmoid.weight": ["mlp.shared_expert_gate.weight"],
            "mlp.gate.weight": ["block_sparse_moe.gate.weight"],
            "mlp.gate.e_score_correction_bias": ["mlp.gate.expert_bias", "block_sparse_moe.e_score_correction_bias"],
            "mlp.routed_scaling_factor_param": ["block_sparse_moe.gate.routed_scaling_factor_param"],
            "mlp.fc1.weight": ["block_sparse_moe.fc1_latent_proj.weight"],
            "mlp.latent_norm.weight": ["block_sparse_moe.latent_norm.weight"],
            "mlp.fc2.weight": ["block_sparse_moe.fc2_latent_proj.weight"],
            "mlp.shared_experts.gate_proj.weight": ["mlp.shared_expert.gate_proj.weight", "block_sparse_moe.shared_experts.w1.weight", "block_sparse_moe.shared_expert.w1.weight"],
            "mlp.shared_experts.up_proj.weight": ["mlp.shared_expert.up_proj.weight", "block_sparse_moe.shared_experts.w3.weight", "block_sparse_moe.shared_expert.w3.weight"],
            "mlp.shared_experts.down_proj.weight": ["mlp.shared_expert.down_proj.weight", "block_sparse_moe.shared_experts.w2.weight", "block_sparse_moe.shared_expert.w2.weight"],
            "self_attn.q_norm.weight": ["self_attn.q_layernorm.weight"],
            "self_attn.kv_norm.weight": ["self_attn.kv_layernorm.weight"],
            "self_attn.comp_norm.weight": ["self_attn.core_attention.compressor.norm.weight", "self_attn.compress_kv.norm.weight"],
            "self_attn.compressor.ape": ["self_attn.core_attention.compressor.ape"],
            "self_attn.wo_a.weight": ["self_attn.linear_o_group_proj.weight", "self_attn.linear_o_group_proj"],
            "self_attn.attn_sink": ["self_attn.core_attention.attn_sink", "self_attn.core_attention.softmax_offset"],
            "self_attn.o_proj.weight": ["attention.o_proj.weight", "attention.dense.weight", "self_attn.dense.weight"],
            "mhc_attn.bias": ["self_attention_hyper_connection.bias", "self_attn_hyper_connection.bias"],
            "mhc_ffn.bias": ["mlp_hyper_connection.bias"],
        ]
        if let mapped = staticMap[tail] { out.append(contentsOf: mapped.map { blk + $0 }) }
        if tail.hasPrefix("self_attn.indexer.") {
            let sub = String(tail.dropFirst("self_attn.indexer.".count))
            out.append(contentsOf: [blk + "self_attn.core_attention.indexer." + sub, blk + "attn.indexer." + sub])
        } else if tail.hasPrefix("self_attn.") {
            out.append(blk + "attention." + String(tail.dropFirst("self_attn.".count)))
        }
        if tail.hasPrefix("linear_attn.") {
            let sub = String(tail.dropFirst("linear_attn.".count))
            if isLinearAttentionLayer(l, descriptor: descriptor) || descriptor.layerTypes.isEmpty {
                out.append(contentsOf: [blk + "self_attn." + sub, blk + "attention." + sub])
                if sub == "out_proj.weight" {
                    out.append(contentsOf: [blk + "self_attn.o_proj.weight", blk + "attention.o_proj.weight", blk + "attention.dense.weight"])
                }
            }
        }
        return out
    }

    public static func foldMHCBranch(
        mappingProj: [Float], projShape: [Int], alphaPre: Float, alphaPost: Float, alphaRes: Float,
        streams c: Int, hidden h: Int, fixedIdentity: Bool
    ) -> [Float] {
        let rows = 2 * c + (fixedIdentity ? 0 : c * c), width = c * h
        let transpose = (projShape == [width, rows])
        var out = [Float](repeating: 0, count: rows * width)
        for r in 0..<rows {
            let sc: Float = (r < c) ? alphaPre : ((r < 2 * c) ? alphaPost : alphaRes)
            for col in 0..<width {
                let src = transpose ? mappingProj[col * rows + r] : mappingProj[r * width + col]
                out[r * width + col] = src * sc
            }
        }
        return out
    }

    public static func foldMHCContract(
        fn: [Float], fnShape: [Int], scales: [Float], streams c: Int, hidden h: Int
    ) -> [Float] {
        let width = c * h, transpose = (fnShape == [width, c])
        var out = [Float](repeating: 0, count: c * width)
        for s in 0..<c {
            let sc = (s < scales.count) ? scales[s] : (scales.first ?? 1.0)
            for col in 0..<width {
                let src = transpose ? fn[col * c + s] : fn[s * width + col]
                out[s * width + col] = src * sc
            }
        }
        return out
    }

    public static func foldVHAMix(u: [Float], v: [Float], qHeads: Int, rank: Int) -> [Float] {
        var mix = [Float](repeating: 0, count: qHeads * qHeads)
        for i in 0..<qHeads {
            mix[i * qHeads + i] = 1.0
            for j in 0..<qHeads {
                var acc: Float = 0
                for r in 0..<rank { acc += v[i * rank + r] * u[j * rank + r] }
                mix[i * qHeads + j] += acc
            }
        }
        return mix
    }

    public static func interleaveInk2MessageQueries(cpq: Data, cpkv: Data, sliceCount: Int, rowBytes: Int) -> Data {
        let pairs = sliceCount / 2
        var out = Data(count: pairs * 4 * rowBytes)
        out.withUnsafeMutableBytes { (dstRaw: UnsafeMutableRawBufferPointer) in
            guard let dst = dstRaw.baseAddress else { return }
            cpq.withUnsafeBytes { (qRaw: UnsafeRawBufferPointer) in
                cpkv.withUnsafeBytes { (kvRaw: UnsafeRawBufferPointer) in
                    guard let q = qRaw.baseAddress, let kv = kvRaw.baseAddress else { return }
                    for p in 0..<pairs {
                        let base = p * 4 * rowBytes
                        dst.advanced(by: base + 0 * rowBytes).copyMemory(from: q.advanced(by: (2 * p) * rowBytes), byteCount: rowBytes)
                        dst.advanced(by: base + 1 * rowBytes).copyMemory(from: kv.advanced(by: (2 * p) * rowBytes), byteCount: rowBytes)
                        dst.advanced(by: base + 2 * rowBytes).copyMemory(from: kv.advanced(by: (2 * p + 1) * rowBytes), byteCount: rowBytes)
                        dst.advanced(by: base + 3 * rowBytes).copyMemory(from: q.advanced(by: (2 * p + 1) * rowBytes), byteCount: rowBytes)
                    }
                }
            }
        }
        return out
    }
}
