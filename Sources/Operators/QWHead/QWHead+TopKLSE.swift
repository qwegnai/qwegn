// QWHead+TopKLSE.swift — 2-PSO overflow-free GPU logsumexp + partition-radix top-K encoder.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

public struct QWHeadTopKLSEScratchLayout: Sendable, Equatable {
    public let rows: Int
    public let vocab: Int
    public let topK: Int
    public let partitions: Int
    public let partMaxOffset: Int
    public let partSumExpOffset: Int
    public let partFiniteOffset: Int
    public let partKeysOffset: Int
    public let partIdsOffset: Int
    public let totalBytes: Int
}

extension QWHead {
    private struct TopKLSEParams {
        var rows: UInt32
        var vocab: UInt32
        var logitsStride: UInt32
        var topK: UInt32
        var partitions: UInt32
    }

    public static let maxGPUTopK = 256

    /// Computes aligned scratch offsets for `encodeTopKLSE` (zero steady-state allocations).
    public static func topKLSEScratchLayout(
        rows: Int,
        vocab: Int,
        topK: Int
    ) throws -> QWHeadTopKLSEScratchLayout {
        guard rows > 0, vocab > 0 else {
            throw QWHeadError.badShape("topKLSE requires positive rows (\(rows)) and vocab (\(vocab))")
        }
        guard topK >= 1, topK <= min(maxGPUTopK, vocab) else {
            throw QWHeadError.badShape("topKLSE topK \(topK) must be in 1...\(min(maxGPUTopK, vocab))")
        }
        let partitions = max(1, (vocab + 4095) / 4096)
        @inline(__always) func align16(_ x: Int) -> Int { (x + 15) & ~15 }
        let statBytes = align16(rows * partitions * 4)
        let candBytes = align16(rows * partitions * topK * 4)
        let partMaxOffset = 0
        let partSumExpOffset = partMaxOffset + statBytes
        let partFiniteOffset = partSumExpOffset + statBytes
        let partKeysOffset = partFiniteOffset + statBytes
        let partIdsOffset = partKeysOffset + candBytes
        let totalBytes = partIdsOffset + candBytes
        return QWHeadTopKLSEScratchLayout(
            rows: rows,
            vocab: vocab,
            topK: topK,
            partitions: partitions,
            partMaxOffset: partMaxOffset,
            partSumExpOffset: partSumExpOffset,
            partFiniteOffset: partFiniteOffset,
            partKeysOffset: partKeysOffset,
            partIdsOffset: partIdsOffset,
            totalBytes: totalBytes
        )
    }

    /// Encodes 2-stage overflow-free GPU logsumexp + partition-radix top-K (`K <= 256`).
    /// Caller zeroes `nonFiniteCount` (`[1] u32/i32`) before the batch; outputs descending
    /// `Int32[rows, topK]` IDs and `Float16[rows, topK]` `max(-65504, logit - logZ)`.
    public static func encodeTopKLSE(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        logits: QWTensorValue,
        scratch: any MTLBuffer,
        scratchOffset: Int = 0,
        outIndices: QWTensorValue,
        outLogprobsF16: QWTensorValue,
        nonFiniteCount: QWTensorValue,
        rows: Int,
        vocab: Int,
        topK: Int,
        logitsStride: Int? = nil
    ) throws {
        let layout = try topKLSEScratchLayout(rows: rows, vocab: vocab, topK: topK)
        let stride = logitsStride ?? vocab
        guard stride >= vocab else {
            throw QWHeadError.badShape("topKLSE logitsStride \(stride) < vocab \(vocab)")
        }
        guard logits.shape.dtype == .f32, logits.shape.elementCount >= rows * stride else {
            throw QWHeadError.badShape("topKLSE logits must be f32 with >= \(rows * stride) elements")
        }
        guard outIndices.shape.dtype == .i32, outIndices.shape.elementCount >= rows * topK else {
            throw QWHeadError.badShape("topKLSE outIndices must be i32[\(rows * topK)]")
        }
        guard outLogprobsF16.shape.dtype == .f16,
              outLogprobsF16.shape.elementCount >= rows * topK else {
            throw QWHeadError.badShape("topKLSE outLogprobsF16 must be f16[\(rows * topK)]")
        }
        guard nonFiniteCount.shape.elementCount >= 1, nonFiniteCount.bytes >= 4 else {
            throw QWHeadError.badShape("topKLSE nonFiniteCount requires at least 4 bytes")
        }
        guard scratchOffset >= 0, (scratchOffset & 15) == 0,
              scratch.length - scratchOffset >= layout.totalBytes else {
            throw QWHeadError.badShape("topKLSE scratch buffer too small (\(scratch.length - scratchOffset) < \(layout.totalBytes))")
        }
        try validateTensor(logits, alignment: 4, label: "topKLSE logits")
        try validateTensor(outIndices, alignment: 4, label: "topKLSE outIndices")
        try validateTensor(outLogprobsF16, alignment: 2, label: "topKLSE outLogprobsF16")
        try validateTensor(nonFiniteCount, alignment: 4, label: "topKLSE nonFiniteCount")

        let psoPart = try hal.pipeline("qwg_head_lse_part_topk")
        let psoMerge = try hal.pipeline("qwg_head_lse_merge_topk")
        var params = TopKLSEParams(
            rows: UInt32(rows),
            vocab: UInt32(vocab),
            logitsStride: UInt32(stride),
            topK: UInt32(topK),
            partitions: UInt32(layout.partitions)
        )

        enc.setComputePipelineState(psoPart)
        logits.bind(enc, index: 0)
        enc.setBuffer(scratch, offset: scratchOffset + layout.partMaxOffset, index: 1)
        enc.setBuffer(scratch, offset: scratchOffset + layout.partSumExpOffset, index: 2)
        enc.setBuffer(scratch, offset: scratchOffset + layout.partFiniteOffset, index: 3)
        enc.setBuffer(scratch, offset: scratchOffset + layout.partKeysOffset, index: 4)
        enc.setBuffer(scratch, offset: scratchOffset + layout.partIdsOffset, index: 5)
        enc.setBytes(&params, length: MemoryLayout<TopKLSEParams>.stride, index: 6)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: layout.partitions, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
            pipeline: psoPart
        )
        enc.memoryBarrier(scope: .buffers)

        enc.setComputePipelineState(psoMerge)
        enc.setBuffer(scratch, offset: scratchOffset + layout.partMaxOffset, index: 0)
        enc.setBuffer(scratch, offset: scratchOffset + layout.partSumExpOffset, index: 1)
        enc.setBuffer(scratch, offset: scratchOffset + layout.partFiniteOffset, index: 2)
        enc.setBuffer(scratch, offset: scratchOffset + layout.partKeysOffset, index: 3)
        enc.setBuffer(scratch, offset: scratchOffset + layout.partIdsOffset, index: 4)
        outIndices.bind(enc, index: 5)
        outLogprobsF16.bind(enc, index: 6)
        nonFiniteCount.bind(enc, index: 7)
        enc.setBytes(&params, length: MemoryLayout<TopKLSEParams>.stride, index: 8)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: 1, height: rows, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
            pipeline: psoMerge
        )
    }
}
