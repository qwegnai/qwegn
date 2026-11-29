import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc
import QWKV

public enum QWAttnPagedPrefillError: Error, CustomStringConvertible {
    case badShape(String)
    public var description: String { switch self { case .badShape(let s): return "QWAttnPagedPrefillError badShape: \(s)" } }
}

/// Metal encoder for paged prefill FlashAttention (`qwg_attn_prefill_paged_nax_pair`).
/// Attends a chunk of T queries starting at `pos` against all keys in [0, pos+T)
/// residing in the paged KV cache pools.
public final class QWAttnPagedPrefill: Sendable {
    public let geometry: QWModelGeometry
    private let hal: QWHal
    private let psoF16: (any MTLComputePipelineState)?
    private let psoQ8: (any MTLComputePipelineState)?
    private let psoQ4: (any MTLComputePipelineState)?
    private let psoSparseF16: (any MTLComputePipelineState)?
    private let psoSparseQ8: (any MTLComputePipelineState)?
    private let psoSparseQ4: (any MTLComputePipelineState)?

    public init(hal: QWHal, geometry: QWModelGeometry, kvMode: QWKVMode? = nil, enabled: Bool = true) throws {
        self.geometry = geometry
        self.hal = hal
        let useNAX = hal.caps.isMetal4TensorCapable
        if enabled && (useNAX || hal.caps.supportsSimdgroupMMA) {
            let tag = useNAX ? "nax" : "mma"
            let hd128 = geometry.headDim <= 128
            let pairHDTag = (!useNAX && hd128) ? "_hd128" : ""
            let wantF16 = kvMode == nil || kvMode == .f16
            let wantQ8 = kvMode == nil || kvMode == .q8
            let wantQ4 = kvMode == nil || kvMode == .q4
            self.psoF16 = wantF16 ? try hal.pipeline("qwg_attn_prefill_paged_\(tag)_pair\(pairHDTag)") : nil
            self.psoQ8 = wantQ8 ? try hal.pipeline("qwg_attn_prefill_paged_\(tag)_pair\(pairHDTag)_q8") : nil
            self.psoQ4 = wantQ4 ? try hal.pipeline("qwg_attn_prefill_paged_\(tag)_pair\(pairHDTag)_q4") : nil
            self.psoSparseF16 = wantF16 ? try hal.pipeline(
                hd128 ? "qwg_attn_prefill_paged_\(tag)_sparse_pair_hd128" : "qwg_attn_prefill_paged_\(tag)_sparse_pair") : nil
            self.psoSparseQ8 = wantQ8 ? try hal.pipeline(
                hd128 ? "qwg_attn_prefill_paged_\(tag)_sparse_pair_hd128_q8" : "qwg_attn_prefill_paged_\(tag)_sparse_pair_q8") : nil
            self.psoSparseQ4 = wantQ4 ? try hal.pipeline(
                hd128 ? "qwg_attn_prefill_paged_\(tag)_sparse_pair_hd128_q4" : "qwg_attn_prefill_paged_\(tag)_sparse_pair_q4") : nil
        } else {
            self.psoF16 = nil
            self.psoQ8 = nil
            self.psoQ4 = nil
            self.psoSparseF16 = nil
            self.psoSparseQ8 = nil
            self.psoSparseQ4 = nil
        }
    }

    /// Returns whether `64 * gqaRatio` (NAX) or `32 * gqaRatio` (MMA 1-SG fallback) fits `pso.effectiveMaxThreadsPerThreadgroup`.
    public static func supportsGQA(_ gqaRatio: Int, pso: any MTLComputePipelineState, useNAX: Bool = true) -> Bool {
        let minThreads = (useNAX ? 64 : 32) * gqaRatio
        return gqaRatio > 0 && gqaRatio <= 16 && minThreads <= pso.effectiveMaxThreadsPerThreadgroup
    }

    /// Returns whether the configured geometry and KV mode fit this pipeline's threadgroup ceiling.
    public func supportsPrefill(mode: QWKVMode, sparse: Bool = false) -> Bool {
        let maybePSO: (any MTLComputePipelineState)? = switch (mode, sparse) {
        case (.f16, false): psoF16
        case (.q8, false):  psoQ8
        case (.q4, false):  psoQ4
        case (.f16, true):  psoSparseF16
        case (.q8, true):   psoSparseQ8
        case (.q4, true):   psoSparseQ4
        }
        guard let pso = maybePSO else { return false }
        return Self.supportsGQA(geometry.gqaRatio, pso: pso, useNAX: hal.caps.isMetal4TensorCapable)
    }

    /// Encode paged FlashAttention over the KV cache.
    /// - Parameters:
    ///   - enc: active compute command encoder
    public func encode(_ enc: any MTLComputeCommandEncoder,
                       qgate: QWTensorValue,
                       kv: (k: QWKVLayerView, v: QWKVLayerView),
                       out: QWTensorValue,
                       pos: Int, T: Int,
                       slidingWindow: Int? = nil) throws {
        let sp = (T + 31) / 32 * 32
        let wantQGate = sp * geometry.qProjOut
        let wantOut = T * geometry.qHeads * geometry.headDim
        guard pos >= 0, T > 0,
              qgate.shape.dtype == .f16, out.shape.dtype == .f16,
              qgate.shape.elementCount >= wantQGate,
              out.shape.elementCount >= wantOut,
              kv.k.mode == kv.v.mode,
              kv.k.pageBytes == QWKVCache.pageBytes(mode: kv.k.mode, geometry: geometry),
              kv.v.pageBytes == QWKVCache.pageBytes(mode: kv.v.mode, geometry: geometry)
        else {
            throw QWAttnPagedPrefillError.badShape("pos=\(pos) T=\(T) qgate=\(qgate.shape.elementCount) wantQ=\(wantQGate) out=\(out.shape.elementCount) wantOut=\(wantOut)")
        }

        let neededPages = (pos + T + 255) / 256
        guard kv.k.table.shape.elementCount >= neededPages,
              kv.v.table.shape.elementCount >= neededPages
        else {
            throw QWAttnPagedPrefillError.badShape("page table too short: needed=\(neededPages) k=\(kv.k.table.shape.elementCount) v=\(kv.v.table.shape.elementCount)")
        }

        let maybePSO: (any MTLComputePipelineState)?
        switch kv.k.mode {
        case .f16: maybePSO = psoF16
        case .q8:  maybePSO = psoQ8
        case .q4:  maybePSO = psoQ4
        }
        guard let pso = maybePSO else {
            throw QWAttnPagedPrefillError.badShape("Paged prefill requires Apple7+ simdgroup or Apple10+ NAX hardware")
        }

        enc.setComputePipelineState(pso)
        qgate.bind(enc, index: 0)
        enc.setBuffer(kv.k.pool.buffer, offset: kv.k.pool.base, index: 1)
        enc.setBuffer(kv.v.pool.buffer, offset: kv.v.pool.base, index: 2)
        kv.k.table.bind(enc, index: 3)
        kv.v.table.bind(enc, index: 4)
        out.bind(enc, index: 5)
        var posU = UInt32(pos)
        var tU = UInt32(T)
        var swU = UInt32(max(0, slidingWindow ?? geometry.descriptor.slidingWindow ?? 0))
        enc.setBytes(&posU, length: 4, index: 6)
        enc.setBytes(&tU, length: 4, index: 7)
        enc.setBytes(&swU, length: 4, index: 8)

        let useNAX = hal.caps.isMetal4TensorCapable
        let gqaRatio = max(1, geometry.qHeads / max(1, geometry.kvHeads))
        guard gqaRatio <= 16 else {
            throw QWAttnPagedPrefillError.badShape("gqaRatio \(gqaRatio) exceeds 16")
        }
        let limit = pso.effectiveMaxThreadsPerThreadgroup
        let twoSG = useNAX || (64 * gqaRatio <= limit)
        let tileRows = useNAX ? 32 : (twoSG ? 16 : 8)
        let tgWidth = (twoSG ? 64 : 32) * gqaRatio
        guard tgWidth <= limit else {
            throw QWAttnPagedPrefillError.badShape(
                "paged prefill threadgroup \(tgWidth) (gqaRatio \(gqaRatio)) exceeds PSO max \(limit)")
        }
        let numTiles = (T + tileRows - 1) / tileRows
        let totalThreadgroups = numTiles * geometry.kvHeads
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: totalThreadgroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1),
            pipeline: pso
        )
    }

    /// Encode LSA sparse paged FlashAttention over `blockList` + local chunk tail.
    public func encodeSparse(_ enc: any MTLComputeCommandEncoder,
                             qgate: QWTensorValue,
                             kv: (k: QWKVLayerView, v: QWKVLayerView),
                             out: QWTensorValue,
                             blockList: QWTensorValue,
                             blockCount: QWTensorValue,
                             pos: Int, T: Int, listStride: Int) throws {
        let sp = (T + 31) / 32 * 32
        let wantQGate = sp * geometry.qProjOut
        let wantOut = T * geometry.qHeads * geometry.headDim
        guard pos >= 0, T > 0,
              qgate.shape.dtype == .f16, out.shape.dtype == .f16,
              qgate.shape.elementCount >= wantQGate,
              out.shape.elementCount >= wantOut,
              kv.k.mode == kv.v.mode,
              kv.k.pageBytes == QWKVCache.pageBytes(mode: kv.k.mode, geometry: geometry),
              kv.v.pageBytes == QWKVCache.pageBytes(mode: kv.v.mode, geometry: geometry)
        else {
            throw QWAttnPagedPrefillError.badShape("sparse pos=\(pos) T=\(T)")
        }
        let neededPages = (pos + T + 255) / 256
        guard kv.k.table.shape.elementCount >= neededPages,
              kv.v.table.shape.elementCount >= neededPages
        else {
            throw QWAttnPagedPrefillError.badShape("page table too short: needed=\(neededPages)")
        }

        let maybePSO: (any MTLComputePipelineState)?
        switch kv.k.mode {
        case .f16: maybePSO = psoSparseF16
        case .q8:  maybePSO = psoSparseQ8
        case .q4:  maybePSO = psoSparseQ4
        }
        guard let pso = maybePSO else {
            throw QWAttnPagedPrefillError.badShape("Sparse paged prefill requires Apple7+ simdgroup or Apple10+ NAX hardware")
        }

        enc.setComputePipelineState(pso)
        qgate.bind(enc, index: 0)
        enc.setBuffer(kv.k.pool.buffer, offset: kv.k.pool.base, index: 1)
        enc.setBuffer(kv.v.pool.buffer, offset: kv.v.pool.base, index: 2)
        kv.k.table.bind(enc, index: 3)
        kv.v.table.bind(enc, index: 4)
        out.bind(enc, index: 5)
        var posU = UInt32(pos)
        var tU = UInt32(T)
        var strideU = UInt32(listStride)
        enc.setBytes(&posU, length: 4, index: 6)
        enc.setBytes(&tU, length: 4, index: 7)
        blockList.bind(enc, index: 8)
        blockCount.bind(enc, index: 9)
        enc.setBytes(&strideU, length: 4, index: 10)

        let useNAX = hal.caps.isMetal4TensorCapable
        let gqaRatio = max(1, geometry.qHeads / max(1, geometry.kvHeads))
        guard gqaRatio <= 16 else {
            throw QWAttnPagedPrefillError.badShape("gqaRatio \(gqaRatio) exceeds 16")
        }
        let limit = pso.effectiveMaxThreadsPerThreadgroup
        let twoSG = useNAX || (64 * gqaRatio <= limit)
        let tileRows = useNAX ? 32 : (twoSG ? 16 : 8)
        let tgWidth = (twoSG ? 64 : 32) * gqaRatio
        guard tgWidth <= limit else {
            throw QWAttnPagedPrefillError.badShape(
                "paged prefill threadgroup \(tgWidth) (gqaRatio \(gqaRatio)) exceeds PSO max \(limit)")
        }
        let numTiles = (T + tileRows - 1) / tileRows
        let totalThreadgroups = numTiles * geometry.kvHeads
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: totalThreadgroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1),
            pipeline: pso
        )
    }
}
