// QWAttnDecodeApply+VerifySparse.swift — Split-KV NAX M<=16 sparse paged verify attention.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL
import QWKV

extension QWAttnDecode {
    static func verifyNAXSparseKernelName(_ mode: QWKVMode, headDim: Int) -> String {
        let hdTag = headDim <= 128 ? "hd128" : "hd256"
        switch mode {
        case .f16: return "qwg_attn_verify_nax_sparse_\(hdTag)"
        case .q8:  return "qwg_attn_verify_nax_sparse_\(hdTag)_q8"
        case .q4:  return "qwg_attn_verify_nax_sparse_\(hdTag)_q4"
        }
    }

    /// Encode split-KV NAX M<=16 sparse paged verify over verified anchor-row (`qRef = 0`) LSA
    /// block list (`blockList[0]`/`blockCount[0]`), covering `[0 ..< anchorCompleteBlocks*4)` plus
    /// dense causal tail `[anchorCompleteBlocks*4 ..< pos + T)`.
    public func encodeVerifyNAXSparse(
        _ enc: any MTLComputeCommandEncoder,
        qgate: QWTensorValue,
        kv: (k: QWKVLayerView, v: QWKVLayerView),
        partials: QWMRegion,
        out: QWTensorValue,
        blockList: QWTensorValue,
        blockCount: QWTensorValue,
        pos: Int, T: Int, splits: Int, listStride: Int
    ) throws {
        guard let psoVerifyNAXSparse, let psoSharedCombine else {
            throw QWAttnDecodeError.badShape("verify NAX sparse pipeline absent")
        }
        let pages = (pos + T + 255) / 256
        guard pos >= 0, (2...16).contains(T), splits >= 1, splits <= Self.maxLongContextSplits,
              listStride > 0, geometry.headDim <= 256, kv.k.mode == kvMode, kv.k.mode == kv.v.mode,
              qgate.shape.elementCount == T * geometry.qProjOut,
              out.shape.elementCount == T * geometry.qHeads * geometry.headDim,
              blockList.shape.elementCount >= listStride,
              blockCount.shape.elementCount >= 1,
              partials.length >= Self.decodePartialsBytesBatched(T: T, geometry: geometry, maxSplits: max(Self.maxSplits, splits)),
              kv.k.table.shape.elementCount >= pages, kv.v.table.shape.elementCount >= pages
        else { throw QWAttnDecodeError.badShape("verifyNAXSparse pos=\(pos) T=\(T) splits=\(splits)") }
        var posU = UInt32(pos), tU = UInt32(T), sU = UInt32(splits), strideU = UInt32(listStride)
        let headGroups = (max(1, geometry.gqaRatio) + 3) / 4
        enc.setComputePipelineState(psoVerifyNAXSparse)
        qgate.bind(enc, index: 0)
        kv.k.pool.bindTo(enc, index: 1)
        kv.v.pool.bindTo(enc, index: 2)
        kv.k.table.bind(enc, index: 3)
        kv.v.table.bind(enc, index: 4)
        enc.setBuffer(partials.buffer, offset: partials.base, index: 5)
        blockList.bind(enc, index: 6)
        blockCount.bind(enc, index: 7)
        enc.setBytes(&posU, length: 4, index: 8)
        enc.setBytes(&tU, length: 4, index: 9)
        enc.setBytes(&sU, length: 4, index: 10)
        enc.setBytes(&strideU, length: 4, index: 11)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: geometry.kvHeads * headGroups, height: splits, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1),
            pipeline: psoVerifyNAXSparse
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
