// QWAttnDecodeApply.swift — engine-side encoder for the C09 split-K decode.
//
// Contract mirrors qwattn_decode.metal: TWO launches per (token, layer):
//   1. qwg_attn_decode        grid = (24 q-heads × splits) × 32 threads —
//      online fp32 softmax over this split's key range (paged gather via the
//      C10 view) + new-token K/V write fused into the epilogue (split-0,
//      head%6==0 → one writer per kv-head; every split would store identical
import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWKV

public enum QWAttnDecodeError: Error, CustomStringConvertible {
    case badShape(String)
    public var description: String { switch self { case .badShape(let s): return "QWAttnDecodeError badShape: \(s)" } }
}

/// Encoder for `qwg_attn_decode` + `qwg_attn_decode_combine`. Stateless
/// after init; scratch is caller-owned.
public final class QWAttnDecode {
    public static let maxSplits = 64
    public static let maxLongContextSplits = 256
    /// Minimum verify rows where single-pass NAX sparse verify beats per-row sparse scans.
    public static let verifyNAXMinRows = 4
    /// Minimum attended keys where dense NAX verify (BK=32 tiles) beats shared-prefix scalar decode
    /// and avoids q4/q8 self-key quantization drift at tiny contexts (< 4 tiles).
    public static let denseVerifyNAXMinKeys = 128
    /// Minimum dense verify rows where single-pass NAX beats multi-pass shared-prefix KV reads.
    /// Shared-prefix scalar decode caps at 4 rows (`T <= 4` runs in 1 KV pass with 0 B spill),
    /// so `T >= 5` avoids `>= 2` KV scans across all GQA ratios and head dimensions.
    public static func denseVerifyNAXMinRows(gqaRatio: Int) -> Int {
        _ = gqaRatio
        return 5
    }
    /// Floats per partial row: O[256] + m + l.
    /// The partial row's stride: the head's floats plus the two softmax
    /// accumulators. The kernel derives it from QW_HEAD_DIM.
    public static func partialRowFloats(geometry: QWModelGeometry) -> Int { geometry.headDim + 2 }

    public let geometry: QWModelGeometry
    /// One simdgroup per q head of a kv head: the GQA ratio x 32 lanes.
    public let threadsPerGroup: Int
    private let hal: QWHal
    private let isGeneral: Bool
    private let hasSlidingWindow: Bool
    private let psoDecode: any MTLComputePipelineState
    private let psoDecodeSparse: any MTLComputePipelineState
    private let psoCombine: any MTLComputePipelineState
    private let psoSharedPrefixByRows: [Int: any MTLComputePipelineState]
    let psoSharedCombine: (any MTLComputePipelineState)?
    private let psoVerifyNAX: (any MTLComputePipelineState)?
    let psoVerifyNAXSparse: (any MTLComputePipelineState)?
    private let sharedPrefixRows: Int?
    public var maxSharedPrefixRows: Int? { sharedPrefixRows }
    public var supportsVerifyNAX: Bool { psoVerifyNAX != nil && psoSharedCombine != nil }
    public var supportsVerifyNAXSparse: Bool { psoVerifyNAXSparse != nil && psoSharedCombine != nil }
    /// 4c: pool addressing is a COMPILE-TIME template parameter of the
    /// kernels (exact-bit law), so the engine's KV mode picks the pipeline
    /// VARIANT at init; encode() asserts any caller's view matches it.
    public let kvMode: QWKVMode

    static func decodeKernelName(_ mode: QWKVMode) -> String {
        switch mode {
        case .f16: return "qwg_attn_decode"
        case .q8:  return "qwg_attn_decode_q8"
        case .q4:  return "qwg_attn_decode_q4"
        }
    }
    static func sparseDecodeKernelName(_ mode: QWKVMode) -> String {
        switch mode {
        case .f16: return "qwg_attn_decode_sparse"
        case .q8:  return "qwg_attn_decode_sparse_q8"
        case .q4:  return "qwg_attn_decode_sparse_q4"
        }
    }
    static func sparseBatchedKernelName(_ mode: QWKVMode) -> String {
        switch mode {
        case .f16: return "qwg_attn_decode_sparse_batched"
        case .q8:  return "qwg_attn_decode_sparse_batched_q8"
        case .q4:  return "qwg_attn_decode_sparse_batched_q4"
        }
    }
    static func sharedKernelName(_ mode: QWKVMode, _ b: Int) -> String {
        switch mode {
        case .f16: return "qwg_attn_decode_shared_m\(b)"
        case .q8:  return "qwg_attn_decode_shared_m\(b)_q8"
        case .q4:  return "qwg_attn_decode_shared_m\(b)_q4"
        }
    }
    static func generalDecodeKernelName(_ mode: QWKVMode, headDim: Int) -> String {
        if headDim <= 128 {
            switch mode {
            case .f16: return "qwg_attn_decode_general_hd128"
            case .q8:  return "qwg_attn_decode_general_hd128_q8"
            case .q4:  return "qwg_attn_decode_general_hd128_q4"
            }
        }
        switch mode {
        case .f16: return "qwg_attn_decode_general"
        case .q8:  return "qwg_attn_decode_general_q8"
        case .q4:  return "qwg_attn_decode_general_q4"
        }
    }
    static func verifyNAXKernelName(_ mode: QWKVMode, headDim: Int) -> String {
        let hdTag = headDim <= 128 ? "hd128" : "hd256"
        switch mode {
        case .f16: return "qwg_attn_verify_nax_\(hdTag)"
        case .q8:  return "qwg_attn_verify_nax_\(hdTag)_q8"
        case .q4:  return "qwg_attn_verify_nax_\(hdTag)_q4"
        }
    }
    public static func verifyNAXSplits(
        keys: Int, kvHeads: Int, gqaRatio: Int, gpuCores: Int = 40, maxSplits: Int = maxSplits
    ) -> Int {
        let totalBlocks = max(1, (max(0, keys) + 31) / 32)
        if totalBlocks <= 2 { return 1 }
        let headGroups = (max(1, gqaRatio) + 3) / 4
        let baseTGs = max(1, kvHeads) * headGroups
        let targetWaves = keys >= 65_536 ? 3 : (keys >= 1024 ? 2 : 1)
        let want = max(1, (max(1, gpuCores) * targetWaves + baseTGs - 1) / baseTGs)
        return max(1, min(min(maxSplits, totalBlocks), want))
    }
    static func generalSharedKernelName(_ mode: QWKVMode, _ b: Int, headDim: Int) -> String {
        if headDim <= 128 {
            switch mode {
            case .f16: return "qwg_attn_decode_general_shared_hd128_m\(b)"
            case .q8:  return "qwg_attn_decode_general_shared_hd128_m\(b)_q8"
            case .q4:  return "qwg_attn_decode_general_shared_hd128_m\(b)_q4"
            }
        }
        switch mode {
        case .f16: return "qwg_attn_decode_general_shared_m\(b)"
        case .q8:  return "qwg_attn_decode_general_shared_m\(b)_q8"
        case .q4:  return "qwg_attn_decode_general_shared_m\(b)_q4"
        }
    }
    /// EXP-9 sub-item 3 (opt-in, NOT default): batched-dispatch variants of
    /// the two kernels above. Lazily resolved so callers that never use the
    /// batched path pay no extra pipeline-build cost.
    private var cachedDecodeSparseBatched: (any MTLComputePipelineState)?

    private func decodeSparseBatchedPipeline() throws -> any MTLComputePipelineState {
        if let p = cachedDecodeSparseBatched { return p }
        let p = try hal.pipeline(Self.sparseBatchedKernelName(self.kvMode))
        cachedDecodeSparseBatched = p
        return p
    }

    /// `forceGeneral` is the test seam: it selects the general kernels at a
    /// geometry the frozen ones could serve, so the equivalence test can
    /// compare the two on the SAME data. It changes no computation.
    public init(hal: QWHal, sharedPrefixRows: Int? = nil, kvMode: QWKVMode = .f16,
                geometry: QWModelGeometry,
                forceGeneral: Bool = false) throws {
        if let rows = sharedPrefixRows, !(2...8).contains(rows) {
            throw QWAttnDecodeError.badShape("shared prefix requires B=2...8")
        }
        self.geometry = geometry
        self.threadsPerGroup = max(1, geometry.qHeads / max(1, geometry.kvHeads)) * 32
        self.hal = hal
        self.kvMode = kvMode
        // The specialized decode serves 4×256 GQA-6 gated attention without sliding window;
        // other geometries use the general kernels supporting headDim in 32...256, gqa <= 16.
        let gqa = geometry.gqaRatio
        let hasSlidingWindow = geometry.hasAnySlidingWindow
        let general = forceGeneral || !geometry.matchesHead256GQA6Kernel
            || !geometry.hasPackedAttnOutputGate || hasSlidingWindow
        self.isGeneral = general
        self.hasSlidingWindow = hasSlidingWindow
        if general {
            guard geometry.headDim >= 32, geometry.headDim <= 256, geometry.headDim % 32 == 0 else {
                throw QWAttnDecodeError.badShape(
                    "general decode requires headDim in 32...256 multiple of 32, got \(geometry.headDim)")
            }
            // The general kernel stages min(16, 2 × gqaRatio) keys across gqaRatio × 32 threads.
            guard gqa <= 16 else {
                throw QWAttnDecodeError.badShape(
                    "general decode supports gqaRatio <= 16, got \(gqa)")
            }
            guard kvMode == .f16 || kvMode == .q8 || kvMode == .q4 else {
                throw QWAttnDecodeError.badShape(
                    "a \(geometry.headDim)-half head supports f16, q8, or q4 KV only")
            }
        }
        let generalDecodeName = Self.generalDecodeKernelName(kvMode, headDim: geometry.headDim)
        self.psoDecode = try hal.pipeline(general ? generalDecodeName
                                                   : Self.decodeKernelName(kvMode))
        self.psoDecodeSparse = try hal.pipeline(Self.sparseDecodeKernelName(kvMode))
        self.psoCombine = try hal.pipeline(general ? "qwg_attn_decode_combine_general"
                                                     : "qwg_attn_decode_combine")
        self.sharedPrefixRows = sharedPrefixRows
        if hal.caps.isMetal4TensorCapable && geometry.headDim >= 32 && geometry.headDim <= 256 && geometry.headDim % 32 == 0 {
            self.psoVerifyNAX = try hal.pipeline(Self.verifyNAXKernelName(kvMode, headDim: geometry.headDim))
        } else {
            self.psoVerifyNAX = nil
        }
        if hal.caps.isMetal4TensorCapable && geometry.headDim >= 32 && geometry.headDim <= 256 && geometry.headDim % 32 == 0 {
            self.psoVerifyNAXSparse = try hal.pipeline(Self.verifyNAXSparseKernelName(kvMode, headDim: geometry.headDim))
        } else {
            self.psoVerifyNAXSparse = nil
        }
        if let sharedPrefixRows, general || !hasSlidingWindow {
            // Cap shared-prefix runs at B <= 4 (0 B spill across M1-M5; m5..m8 spill 176-304 B).
            let maxLoadRows = min(4, sharedPrefixRows)
            var map: [Int: any MTLComputePipelineState] = [:]
            for r in 2...maxLoadRows {
                let name = general
                    ? Self.generalSharedKernelName(kvMode, r, headDim: geometry.headDim)
                    : Self.sharedKernelName(kvMode, r)
                let pso = try hal.pipeline(name)
                if self.threadsPerGroup <= pso.effectiveMaxThreadsPerThreadgroup {
                    map[r] = pso
                }
            }
            psoSharedPrefixByRows = map
            psoSharedCombine = (!map.isEmpty || self.psoVerifyNAX != nil || self.psoVerifyNAXSparse != nil)
                ? try hal.pipeline(general ? "qwg_attn_decode_combine_batched_general"
                                           : "qwg_attn_decode_combine_batched")
                : nil
        } else {
            psoSharedPrefixByRows = [:]
            psoSharedCombine = (self.psoVerifyNAX != nil || self.psoVerifyNAXSparse != nil)
                ? try hal.pipeline(general ? "qwg_attn_decode_combine_batched_general"
                                           : "qwg_attn_decode_combine_batched")
                : nil
        }
        let decodeLimit = self.psoDecode.effectiveMaxThreadsPerThreadgroup
        guard self.threadsPerGroup <= decodeLimit else {
            throw QWAttnDecodeError.badShape(
                "decode threadsPerGroup \(self.threadsPerGroup) (gqaRatio \(gqa)) exceeds pipeline limit \(decodeLimit)")
        }
    }

    /// Partials region bytes for `splits` (all 24 heads × maxSplits slots —
    /// a fixed-size scratch keeps the host plan stateless across tokens;
    /// 24·64·258·4 B = 1.54 MiB per concurrent decode).
    public static func decodePartialsBytes(geometry: QWModelGeometry, maxSplits: Int = maxSplits) -> Int {
        geometry.qHeads * maxSplits * (partialRowFloats(geometry: geometry) * 4)
    }

    /// EXP-9 sub-item 3: partials bytes for a BATCHED call of `T` queries
    /// (same per-query stride as `decodePartialsBytes()`, repeated T times —
    /// keep T small, see `encodeBatched` header; T=32 ≈ 49 MiB).
    public static func decodePartialsBytesBatched(T: Int, geometry: QWModelGeometry, maxSplits: Int = maxSplits) -> Int {
        T * decodePartialsBytes(geometry: geometry, maxSplits: maxSplits)
    }

    /// Split plan (ADR knob): P5 FIX — the old 2048 keys/split left the
    /// grid at 4 threadgroups below 2k context (16 attn layers × 4 TG ×
    /// 192 threads = the GPU mostly idle; kernel header records 311 GB/s at
    public static func splits(forKeys keys: Int, tokensPerSplit: Int = 256) -> Int {
        if keys > 262_144 {
            return min(maxLongContextSplits, max(64, (keys + 4095) / 4096))
        }
        return max(8, min(64, (keys + tokensPerSplit - 1) / tokensPerSplit))
    }

    /// Wave-aligned split plan for `gpuCores` GPU cores across `kvHeads` threadgroups per split.
    public static func splits(
        forKeys keys: Int,
        kvHeads: Int,
        gpuCores: Int = 40,
        tokensPerSplit: Int = 256
    ) -> Int {
        QWAttnSplitPolicy.denseDecodeSplits(
            keys: keys, kvHeads: kvHeads, gpuCores: gpuCores,
            tokensPerSplit: tokensPerSplit, maxSplits: maxSplits,
            maxLongContextSplits: maxLongContextSplits
        )
    }

    /// Encode one decode step: qgate [12288] f16 (q̂‖gate interleaved,
    /// rope/norm applied by C06.4/C07 upstream), the C10 (layer, kind) views
    /// for this sequence, the new token's k̂/v̂ [1024] f16 rows, out [6144]
    public func encode(_ enc: any MTLComputeCommandEncoder,
                       qgate: QWTensorValue,
                       kv: (k: QWKVLayerView, v: QWKVLayerView),
                       knew: QWTensorValue, vnew: QWTensorValue,
                       partials: QWMRegion,
                       out: QWTensorValue,
                       C: Int, splits: Int,
                       slidingWindow: Int? = nil) throws {
        guard C >= 0, splits >= 1, splits <= Self.maxLongContextSplits,
              qgate.shape.elementCount == geometry.qProjOut,
              knew.shape.elementCount == geometry.kvHeads * geometry.headDim,
              vnew.shape.elementCount == geometry.kvHeads * geometry.headDim,
              out.shape.elementCount == geometry.qHeads * geometry.headDim,
              partials.length >= Self.decodePartialsBytes(geometry: geometry, maxSplits: max(Self.maxSplits, splits)),
              kv.k.pageBytes == QWKVCache.pageBytes(mode: kv.k.mode, geometry: geometry),
              kv.k.mode == kv.v.mode,
              kv.k.pool.buffer === kv.v.pool.buffer || true   // pools may share a buffer
        else { throw QWAttnDecodeError.badShape("C=\(C) splits=\(splits)") }
        // page count the kernel will index must exist in the table tensor
        let pages = (C + 1 + 255) / 256
        guard kv.k.table.shape.elementCount >= pages,
              kv.v.table.shape.elementCount >= pages
        else { throw QWAttnDecodeError.badShape("page table too short for C=\(C)") }

        let resolvedSW = max(0, slidingWindow ?? geometry.descriptor.slidingWindow ?? 0)
        if resolvedSW > 0 && !isGeneral {
            throw QWAttnDecodeError.badShape("slidingWindow \(resolvedSW) requires general decode pipeline")
        }
        var cU = UInt32(C), sU = UInt32(splits), swU = UInt32(resolvedSW)
        // 4c: pool mode comes from the KV view; q8 uses byte offsets.
        // Mismatched modes throw rather than silently fall back to f16.
        guard kv.k.mode == kvMode else {
            throw QWAttnDecodeError.badShape("view mode \(kv.k.mode) != pipeline mode \(kvMode)")
        }

        guard threadsPerGroup <= psoDecode.effectiveMaxThreadsPerThreadgroup else {
            throw QWAttnDecodeError.badShape(
                "decode threadsPerGroup \(threadsPerGroup) exceeds pipeline limit \(psoDecode.effectiveMaxThreadsPerThreadgroup)")
        }
        enc.setComputePipelineState(psoDecode)
        qgate.bind(enc, index: 0)
        kv.k.pool.bindTo(enc, index: 1)          // pool extent (buffer, base)
        kv.v.pool.bindTo(enc, index: 2)
        kv.k.table.bind(enc, index: 3)
        kv.v.table.bind(enc, index: 4)
        knew.bind(enc, index: 5)
        vnew.bind(enc, index: 6)
        enc.setBuffer(partials.buffer, offset: partials.base, index: 7)
        enc.setBytes(&cU, length: 4, index: 8)
        enc.setBytes(&sU, length: 4, index: 9)
        if isGeneral {
            out.bind(enc, index: 10)
            enc.setBytes(&swU, length: 4, index: 11)
        }
        // v3 shape: one workgroup = ONE kv-head's six q-heads (192 lanes =
        // 6 simdgroups) — the spec's head fusion. Grid = 4 × splits.
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: geometry.kvHeads, height: splits, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threadsPerGroup, height: 1, depth: 1),
            pipeline: psoDecode
        )

        if !isGeneral || splits > 1 {
            enc.setComputePipelineState(psoCombine)
            qgate.bind(enc, index: 0)
            out.bind(enc, index: 1)
            enc.setBuffer(partials.buffer, offset: partials.base, index: 2)
            enc.setBytes(&sU, length: 4, index: 3)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: geometry.qHeads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1),
                pipeline: psoCombine
            )
        }
    }

    static func sparseStageBytes(headDim: Int, mode _: QWKVMode) -> Int {
        let stageDim = headDim <= 128 ? 128 : 256
        return 2 * 16 * stageDim * 2
    }

    /// Encode one LSA sparse decode step over `blockList[0..<blockCount]` + tail `[4*((C+1)/4) .. C]`.
    public func encodeSparse(_ enc: any MTLComputeCommandEncoder,
                             qgate: QWTensorValue,
                             kv: (k: QWKVLayerView, v: QWKVLayerView),
                             knew: QWTensorValue, vnew: QWTensorValue,
                             partials: QWMRegion,
                             out: QWTensorValue,
                             blockList: QWTensorValue,
                             blockCount: QWTensorValue,
                             C: Int, splits: Int, listStride: Int) throws {
        guard C >= 0, splits >= 1, splits <= Self.maxLongContextSplits, listStride >= 0,
              qgate.shape.elementCount == geometry.qProjOut,
              knew.shape.elementCount == geometry.kvHeads * geometry.headDim,
              vnew.shape.elementCount == geometry.kvHeads * geometry.headDim,
              out.shape.elementCount == geometry.qHeads * geometry.headDim,
              blockList.shape.elementCount >= listStride,
              blockCount.shape.elementCount >= 1,
              partials.length >= Self.decodePartialsBytes(geometry: geometry, maxSplits: max(Self.maxSplits, splits)),
              kv.k.pageBytes == QWKVCache.pageBytes(mode: kv.k.mode, geometry: geometry),
              kv.k.mode == kv.v.mode,
              kv.k.mode == kvMode
        else { throw QWAttnDecodeError.badShape("sparse C=\(C) splits=\(splits)") }
        let pages = (C + 1 + 255) / 256
        guard kv.k.table.shape.elementCount >= pages,
              kv.v.table.shape.elementCount >= pages
        else { throw QWAttnDecodeError.badShape("page table too short for C=\(C)") }

        var cU = UInt32(C), sU = UInt32(splits), strideU = UInt32(listStride)
        guard threadsPerGroup <= psoDecodeSparse.effectiveMaxThreadsPerThreadgroup else {
            throw QWAttnDecodeError.badShape(
                "sparse decode threadsPerGroup \(threadsPerGroup) exceeds pipeline limit \(psoDecodeSparse.effectiveMaxThreadsPerThreadgroup)")
        }
        enc.setComputePipelineState(psoDecodeSparse)
        qgate.bind(enc, index: 0)
        kv.k.pool.bindTo(enc, index: 1)
        kv.v.pool.bindTo(enc, index: 2)
        kv.k.table.bind(enc, index: 3)
        kv.v.table.bind(enc, index: 4)
        knew.bind(enc, index: 5)
        vnew.bind(enc, index: 6)
        enc.setBuffer(partials.buffer, offset: partials.base, index: 7)
        enc.setBytes(&cU, length: 4, index: 8)
        enc.setBytes(&sU, length: 4, index: 9)
        out.bind(enc, index: 10)
        blockList.bind(enc, index: 11)
        blockCount.bind(enc, index: 12)
        enc.setBytes(&strideU, length: 4, index: 13)
        enc.setThreadgroupMemoryLength(Self.sparseStageBytes(headDim: geometry.headDim, mode: kvMode), index: 0)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: geometry.kvHeads, height: splits, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threadsPerGroup, height: 1, depth: 1),
            pipeline: psoDecodeSparse
        )

        if splits > 1 {
            enc.setComputePipelineState(psoCombine)
            qgate.bind(enc, index: 0)
            out.bind(enc, index: 1)
            enc.setBuffer(partials.buffer, offset: partials.base, index: 2)
            enc.setBytes(&sU, length: 4, index: 3)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: geometry.qHeads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1),
                pipeline: psoCombine
            )
        }
    }

    /// Encode a batched LSA sparse verification/decode pass for `T` queries `cBase ..< cBase + T`.
    public func encodeSparseBatched(_ enc: any MTLComputeCommandEncoder,
                                    qgate: QWTensorValue,
                                    kv: (k: QWKVLayerView, v: QWKVLayerView),
                                    knew: QWTensorValue, vnew: QWTensorValue,
                                    partials: QWMRegion,
                                    out: QWTensorValue,
                                    blockList: QWTensorValue,
                                    blockCount: QWTensorValue,
                                    cBase: Int, T: Int, splits: Int, listStride: Int,
                                    writeKV: Bool = true) throws {
        guard cBase >= 0, T >= 1, splits >= 1, splits <= Self.maxLongContextSplits, listStride >= 0,
              qgate.shape.elementCount == T * geometry.qProjOut,
              knew.shape.elementCount == T * geometry.kvHeads * geometry.headDim,
              vnew.shape.elementCount == T * geometry.kvHeads * geometry.headDim,
              out.shape.elementCount == T * geometry.qHeads * geometry.headDim,
              blockList.shape.elementCount >= (listStride == 0 ? 1 : T * listStride),
              blockCount.shape.elementCount >= (listStride == 0 ? 1 : T),
              partials.length >= Self.decodePartialsBytesBatched(T: T, geometry: geometry, maxSplits: max(Self.maxSplits, splits)),
              kv.k.pageBytes == QWKVCache.pageBytes(mode: kv.k.mode, geometry: geometry),
              kv.k.mode == kv.v.mode,
              kv.k.mode == kvMode
        else { throw QWAttnDecodeError.badShape("sparseBatched cBase=\(cBase) T=\(T) splits=\(splits)") }
        let pages = (cBase + T + 255) / 256
        guard kv.k.table.shape.elementCount >= pages,
              kv.v.table.shape.elementCount >= pages
        else { throw QWAttnDecodeError.badShape("page table too short for sparseBatched cBase=\(cBase) T=\(T)") }

        var cU = UInt32(cBase), sU = UInt32(splits), strideU = UInt32(listStride), writeU = UInt32(writeKV ? 1 : 0)
        let sparseBatchedPSO = try decodeSparseBatchedPipeline()
        guard threadsPerGroup <= sparseBatchedPSO.effectiveMaxThreadsPerThreadgroup else {
            throw QWAttnDecodeError.badShape(
                "decode threadsPerGroup \(threadsPerGroup) exceeds sparseBatched pipeline limit \(sparseBatchedPSO.effectiveMaxThreadsPerThreadgroup)")
        }
        enc.setComputePipelineState(sparseBatchedPSO)
        qgate.bind(enc, index: 0)
        kv.k.pool.bindTo(enc, index: 1)
        kv.v.pool.bindTo(enc, index: 2)
        kv.k.table.bind(enc, index: 3)
        kv.v.table.bind(enc, index: 4)
        knew.bind(enc, index: 5)
        vnew.bind(enc, index: 6)
        enc.setBuffer(partials.buffer, offset: partials.base, index: 7)
        enc.setBytes(&cU, length: 4, index: 8)
        enc.setBytes(&sU, length: 4, index: 9)
        out.bind(enc, index: 10)
        blockList.bind(enc, index: 11)
        blockCount.bind(enc, index: 12)
        enc.setBytes(&strideU, length: 4, index: 13)
        enc.setBytes(&writeU, length: 4, index: 14)
        enc.setThreadgroupMemoryLength(Self.sparseStageBytes(headDim: geometry.headDim, mode: kvMode), index: 0)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: geometry.kvHeads, height: splits, depth: T),
            threadsPerThreadgroup: MTLSize(width: threadsPerGroup, height: 1, depth: 1),
            pipeline: sparseBatchedPSO
        )

        if splits > 1 {
            enc.memoryBarrier(scope: .buffers)
            let combPSO = try psoSharedCombine ?? hal.pipeline(
                isGeneral ? "qwg_attn_decode_combine_batched_general" : "qwg_attn_decode_combine_batched"
            )
            enc.setComputePipelineState(combPSO)
            qgate.bind(enc, index: 0)
            out.bind(enc, index: 1)
            enc.setBuffer(partials.buffer, offset: partials.base, index: 2)
            enc.setBytes(&sU, length: 4, index: 3)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: geometry.qHeads, height: T, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1),
                pipeline: combPSO
            )
        }
    }

    /// EXP-9 sub-item 3 (OPT-IN, NOT default): ONE dispatch pair for a
    /// T-query CONTINUATION CHUNK (pos>0), replacing a Swift-level loop of
    /// T `encode(...)` calls. Each query qi (0..<T) attends EXACTLY
    public func encodeBatched(_ enc: any MTLComputeCommandEncoder,
                              qgate: QWTensorValue,
                              kv: (k: QWKVLayerView, v: QWKVLayerView),
                              knew: QWTensorValue, vnew: QWTensorValue,
                              partials: QWMRegion,
                              out: QWTensorValue,
                              cBase: Int, T: Int, splits: Int, sharedPrefix: Bool = false,
                              slidingWindow: Int? = nil) throws {
        if sharedPrefix {
            func valid(_ value: QWTensorValue, dtype: QWDType = .f16) -> Bool {
                let region = value.region
                let alignment = dtype == .i32 ? 4 : 2
                return value.shape.dtype == dtype && value.offset >= 0 &&
                    value.offset % alignment == 0 && region.base % alignment == 0 &&
                    region.base >= 0 && region.length >= 0 && region.base <= region.buffer.length &&
                    region.length <= region.buffer.length - region.base &&
                    value.offset <= region.length && value.bytes <= region.length - value.offset
            }
            func overlaps(_ buffer: any MTLBuffer, _ start: Int, _ bytes: Int,
                          _ other: any MTLBuffer, _ otherStart: Int, _ otherBytes: Int) -> Bool {
                buffer === other && start < otherStart + otherBytes && otherStart < start + bytes
            }
            guard let maxShared = sharedPrefixRows, (2...maxShared).contains(T), (2...16).contains(T),
                  cBase >= 0, cBase <= Int(UInt32.max) - T - Self.maxLongContextSplits,
                  valid(qgate), valid(knew), valid(vnew), valid(out),
                  valid(kv.k.table, dtype: .i32), valid(kv.v.table, dtype: .i32),
                  partials.base >= 0, partials.base % 4 == 0,
                  partials.base <= partials.buffer.length,
                  partials.length >= 0, partials.length <= partials.buffer.length - partials.base,
                  kv.v.pageBytes == QWKVCache.pageBytes(mode: kv.v.mode, geometry: geometry)
            else { throw QWAttnDecodeError.badShape("shared prefix configuration or tensor extent") }
            for value in [qgate, knew, vnew, out] {
                guard !overlaps(partials.buffer, partials.base, partials.length,
                                value.region.buffer, value.region.base + value.offset, value.bytes)
                else { throw QWAttnDecodeError.badShape("shared prefix partials alias a tensor") }
            }
            for value in [qgate, knew, vnew] {
                guard !overlaps(out.region.buffer, out.region.base + out.offset, out.bytes,
                                value.region.buffer, value.region.base + value.offset, value.bytes)
                else { throw QWAttnDecodeError.badShape("shared prefix output aliases input") }
            }
            for pool in [kv.k.pool, kv.v.pool] {
                guard !overlaps(pool.buffer, pool.base, pool.length, partials.buffer, partials.base, partials.length),
                      !overlaps(pool.buffer, pool.base, pool.length,
                                out.region.buffer, out.region.base + out.offset, out.bytes)
                else { throw QWAttnDecodeError.badShape("shared prefix scratch aliases a KV pool") }
            }
        }
        guard cBase >= 0, T >= 1, splits >= 1, splits <= Self.maxLongContextSplits,
              qgate.shape.elementCount == T * geometry.qProjOut,
              knew.shape.elementCount == T * geometry.kvHeads * geometry.headDim,
              vnew.shape.elementCount == T * geometry.kvHeads * geometry.headDim,
              out.shape.elementCount == T * geometry.qHeads * geometry.headDim,
              partials.length >= Self.decodePartialsBytesBatched(T: T, geometry: geometry, maxSplits: max(Self.maxSplits, splits)),
              kv.k.pageBytes == QWKVCache.pageBytes(mode: kv.k.mode, geometry: geometry),
              kv.k.mode == kv.v.mode
        else { throw QWAttnDecodeError.badShape("cBase=\(cBase) T=\(T) splits=\(splits)") }
        let pages = (cBase + T + 255) / 256   // last query's C = cBase+T-1, nKeys = cBase+T
        guard kv.k.table.shape.elementCount >= pages,
              kv.v.table.shape.elementCount >= pages
        else { throw QWAttnDecodeError.badShape("page table too short for cBase=\(cBase) T=\(T)") }

        // Shared-prefix paths partition split-stride transitions into exact contiguous sub-ranges.
        let resolvedSW = max(0, slidingWindow ?? geometry.descriptor.slidingWindow ?? 0)
        if resolvedSW > 0 && !isGeneral {
            throw QWAttnDecodeError.badShape("slidingWindow \(resolvedSW) requires general decode pipeline")
        }
        let useSequentialFallback = !sharedPrefix
            || psoSharedPrefixByRows.isEmpty
            || psoSharedCombine == nil
            || (!isGeneral && (resolvedSW > 0 || hasSlidingWindow))
        func row(_ tensor: QWTensorValue, _ index: Int, _ columns: Int) -> QWTensorValue {
            QWTensorValue(region: tensor.region, offset: tensor.offset + index * columns * 2,
                          shape: QWTensorShape([columns], .f16))
        }
        if useSequentialFallback {
            for query in 0..<T {
                try encode(enc, qgate: row(qgate, query, geometry.qProjOut), kv: kv,
                    knew: row(knew, query, geometry.kvHeads * geometry.headDim),
                    vnew: row(vnew, query, geometry.kvHeads * geometry.headDim),
                    partials: partials, out: row(out, query, geometry.qHeads * geometry.headDim),
                    C: cBase + query, splits: splits, slidingWindow: resolvedSW)
                enc.memoryBarrier(scope: .buffers)
            }
            return
        }
        guard kv.k.mode == kvMode else {
            throw QWAttnDecodeError.badShape("view mode \(kv.k.mode) != pipeline mode \(kvMode)")
        }
        try encodeSharedPrefixBatched(
            enc, qgate: qgate, kv: kv, knew: knew, vnew: vnew, partials: partials, out: out,
            cBase: cBase, T: T, splits: splits, resolvedSW: resolvedSW
        )
    }

    private func encodeSharedPrefixBatched(
        _ enc: any MTLComputeCommandEncoder,
        qgate: QWTensorValue,
        kv: (k: QWKVLayerView, v: QWKVLayerView),
        knew: QWTensorValue,
        vnew: QWTensorValue,
        partials: QWMRegion,
        out: QWTensorValue,
        cBase: Int,
        T: Int,
        splits: Int,
        resolvedSW: Int
    ) throws {
        guard let psoSharedCombine else { throw QWAttnDecodeError.badShape("shared combine pipeline absent") }
        func row(_ tensor: QWTensorValue, _ index: Int, _ columns: Int) -> QWTensorValue {
            QWTensorValue(region: tensor.region, offset: tensor.offset + index * columns * 2,
                          shape: QWTensorShape([columns], .f16))
        }
        func sliceRows(_ tensor: QWTensorValue, start: Int, count: Int, columns: Int) -> QWTensorValue {
            QWTensorValue(region: tensor.region, offset: tensor.offset + start * columns * 2,
                          shape: QWTensorShape([count * columns], .f16))
        }
        func splitStrideFor(_ query: Int) -> Int {
            let active = resolvedSW > 0 ? min(cBase + query + 1, resolvedSW) : (cBase + query + 1)
            return (active + splits - 1) / splits
        }
        let maxRunLen = min(4, sharedPrefixRows ?? 4)
        var ranges: [(start: Int, len: Int)] = []
        var qIdx = 0
        while qIdx < T {
            let per0 = splitStrideFor(qIdx)
            var qEnd = qIdx + 1
            while qEnd < T && qEnd - qIdx < maxRunLen && splitStrideFor(qEnd) == per0 {
                qEnd += 1
            }
            var runLen = qEnd - qIdx
            while runLen >= 2 && psoSharedPrefixByRows[runLen] == nil {
                runLen -= 1
            }
            ranges.append((qIdx, runLen))
            qIdx += runLen
        }

        let rowPartialsBytes = Self.decodePartialsBytes(geometry: geometry, maxSplits: max(Self.maxSplits, splits))
        let allSharedRuns = ranges.allSatisfy { $0.len >= 2 }
        var sU = UInt32(splits), swU = UInt32(resolvedSW)
        for (rangeIdx, range) in ranges.enumerated() {
            let subPartials = QWMRegion(
                buffer: partials.buffer,
                base: partials.base + range.start * rowPartialsBytes,
                length: range.len * rowPartialsBytes
            )
            if range.len == 1 {
                if rangeIdx > 0 && ranges[rangeIdx - 1].len > 1 { enc.memoryBarrier(scope: .buffers) }
                try encode(enc, qgate: row(qgate, range.start, geometry.qProjOut), kv: kv,
                    knew: row(knew, range.start, geometry.kvHeads * geometry.headDim),
                    vnew: row(vnew, range.start, geometry.kvHeads * geometry.headDim),
                    partials: subPartials, out: row(out, range.start, geometry.qHeads * geometry.headDim),
                    C: cBase + range.start, splits: splits, slidingWindow: resolvedSW)
                if rangeIdx + 1 < ranges.count { enc.memoryBarrier(scope: .buffers) }
                continue
            }
            guard let psoSharedPrefix = psoSharedPrefixByRows[range.len] else {
                throw QWAttnDecodeError.badShape("shared prefix pipeline absent for rows=\(range.len)")
            }
            guard threadsPerGroup <= psoSharedPrefix.effectiveMaxThreadsPerThreadgroup else {
                throw QWAttnDecodeError.badShape(
                    "decode threadsPerGroup \(threadsPerGroup) exceeds batched pipeline limit \(psoSharedPrefix.effectiveMaxThreadsPerThreadgroup)")
            }
            let subQ = (range.start == 0 && range.len == T) ? qgate
                : sliceRows(qgate, start: range.start, count: range.len, columns: geometry.qProjOut)
            let subK = (range.start == 0 && range.len == T) ? knew
                : sliceRows(knew, start: range.start, count: range.len, columns: geometry.kvHeads * geometry.headDim)
            let subV = (range.start == 0 && range.len == T) ? vnew
                : sliceRows(vnew, start: range.start, count: range.len, columns: geometry.kvHeads * geometry.headDim)
            var cSubU = UInt32(cBase + range.start)
            enc.setComputePipelineState(psoSharedPrefix)
            subQ.bind(enc, index: 0)
            kv.k.pool.bindTo(enc, index: 1)
            kv.v.pool.bindTo(enc, index: 2)
            kv.k.table.bind(enc, index: 3)
            kv.v.table.bind(enc, index: 4)
            subK.bind(enc, index: 5)
            subV.bind(enc, index: 6)
            enc.setBuffer(subPartials.buffer, offset: subPartials.base, index: 7)
            enc.setBytes(&cSubU, length: 4, index: 8)
            enc.setBytes(&sU, length: 4, index: 9)
            if isGeneral { enc.setBytes(&swU, length: 4, index: 10) }
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: geometry.kvHeads, height: splits, depth: 1),
                threadsPerThreadgroup: MTLSize(width: threadsPerGroup, height: 1, depth: 1),
                pipeline: psoSharedPrefix
            )
            if !allSharedRuns {
                let subOut = sliceRows(out, start: range.start, count: range.len, columns: geometry.qHeads * geometry.headDim)
                enc.memoryBarrier(scope: .buffers)
                enc.setComputePipelineState(psoSharedCombine)
                subQ.bind(enc, index: 0)
                subOut.bind(enc, index: 1)
                enc.setBuffer(subPartials.buffer, offset: subPartials.base, index: 2)
                enc.setBytes(&sU, length: 4, index: 3)
                enc.dispatchCheckedThreadgroups(
                    MTLSize(width: geometry.qHeads, height: range.len, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1),
                    pipeline: psoSharedCombine
                )
            }
        }
        if allSharedRuns {
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(psoSharedCombine)
            qgate.bind(enc, index: 0)
            out.bind(enc, index: 1)
            enc.setBuffer(partials.buffer, offset: partials.base, index: 2)
            enc.setBytes(&sU, length: 4, index: 3)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: geometry.qHeads, height: T, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1),
                pipeline: psoSharedCombine
            )
        }
    }

    /// Encode split-KV NAX M<=16 paged verify attention (requires KV rows already written).
    public func encodeVerifyNAX(
        _ enc: any MTLComputeCommandEncoder,
        qgate: QWTensorValue,
        kv: (k: QWKVLayerView, v: QWKVLayerView),
        partials: QWMRegion,
        out: QWTensorValue,
        pos: Int, T: Int, splits: Int,
        slidingWindow: Int? = nil
    ) throws {
        guard let psoVerifyNAX, let psoSharedCombine else {
            throw QWAttnDecodeError.badShape("verify NAX pipeline absent")
        }
        let pages = (pos + T + 255) / 256
        guard pos >= 0, (2...16).contains(T), splits >= 1, splits <= Self.maxLongContextSplits,
              geometry.headDim <= 256, kv.k.mode == kvMode, kv.k.mode == kv.v.mode,
              qgate.shape.elementCount == T * geometry.qProjOut,
              out.shape.elementCount == T * geometry.qHeads * geometry.headDim,
              partials.length >= Self.decodePartialsBytesBatched(T: T, geometry: geometry, maxSplits: max(Self.maxSplits, splits)),
              kv.k.table.shape.elementCount >= pages, kv.v.table.shape.elementCount >= pages
        else { throw QWAttnDecodeError.badShape("verifyNAX pos=\(pos) T=\(T) splits=\(splits)") }
        let resolvedSW = max(0, slidingWindow ?? geometry.descriptor.slidingWindow ?? 0)
        var posU = UInt32(pos), tU = UInt32(T), sU = UInt32(splits), swU = UInt32(resolvedSW)
        let headGroups = (max(1, geometry.gqaRatio) + 3) / 4
        enc.setComputePipelineState(psoVerifyNAX)
        qgate.bind(enc, index: 0)
        kv.k.pool.bindTo(enc, index: 1)
        kv.v.pool.bindTo(enc, index: 2)
        kv.k.table.bind(enc, index: 3)
        kv.v.table.bind(enc, index: 4)
        enc.setBuffer(partials.buffer, offset: partials.base, index: 5)
        enc.setBytes(&posU, length: 4, index: 6)
        enc.setBytes(&tU, length: 4, index: 7)
        enc.setBytes(&sU, length: 4, index: 8)
        enc.setBytes(&swU, length: 4, index: 9)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: geometry.kvHeads * headGroups, height: splits, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
            pipeline: psoVerifyNAX
        )
        enc.memoryBarrier(scope: .buffers)
        enc.setComputePipelineState(psoSharedCombine)
        qgate.bind(enc, index: 0)
        out.bind(enc, index: 1)
        enc.setBuffer(partials.buffer, offset: partials.base, index: 2)
        enc.setBytes(&sU, length: 4, index: 3)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: geometry.qHeads, height: T, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1),
            pipeline: psoSharedCombine
        )
    }
}

extension QWMRegion {
    /// Bind the WHOLE region extent (pool buffers carry base offsets).
    func bindTo(_ e: any MTLComputeCommandEncoder, index: Int) {
        e.setBuffer(buffer, offset: base, index: index)
    }
}
