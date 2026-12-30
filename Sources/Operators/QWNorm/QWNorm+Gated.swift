// QWNorm+Gated.swift — Fused low-rank GatedNorm and sandwich-residual GatedNorm encoders.
// Supports raw BF16 or FP16 weights, cooperative 4-row prefill tiling, in-register FWHT32,
// and optional fused MoE `(xRot32, xPlain32)` F32 bridge.
import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc

/// Low-rank bottleneck `GatedNorm` parameters (`modeling_gigachat4.py:161-173`).
public struct QWGatedNormWeights: Sendable {
    public let weight: QWTensorValue
    public let gateUp: QWTensorValue
    public let gateDown: QWTensorValue
    public let rank: Int
    public let gatingWeight: Float
    public let zeroCentered: Bool

    public init(
        weight: QWTensorValue,
        gateUp: QWTensorValue,
        gateDown: QWTensorValue,
        rank: Int = 16,
        gatingWeight: Float = 2.0,
        zeroCentered: Bool = false
    ) {
        self.weight = weight
        self.gateUp = gateUp
        self.gateDown = gateDown
        self.rank = rank
        self.gatingWeight = gatingWeight
        self.zeroCentered = zeroCentered
    }
}

extension QWNorm {
    private struct GatedNormParams {
        var rows: UInt32
        var hidden: UInt32
        var rank: UInt32
        var flags: UInt32
        var eps: Float
        var gatingWeight: Float
        var rowTile: UInt32
        var outRowStride: UInt32 = 0
    }

    private struct GatedSandwichParams {
        var rows: UInt32
        var hidden: UInt32
        var postRank: UInt32
        var preRank: UInt32
        var flags: UInt32
        var rowTile: UInt32
        var postEps: Float
        var postGatingWeight: Float
        var preEps: Float
        var preGatingWeight: Float
    }

    private static func validateGatedWeights(
        _ w: QWGatedNormWeights,
        hidden: Int,
        bitShift: UInt32
    ) throws -> UInt32 {
        guard (1...32).contains(w.rank) else {
            throw QWNormError.badShape("GatedNorm rank \(w.rank) must be in 1...32")
        }
        let validW = (w.weight.shape.dtype == .bf16 || w.weight.shape.dtype == .f16)
            && w.weight.shape.elementCount == hidden
        let validUp = (w.gateUp.shape.dtype == .bf16 || w.gateUp.shape.dtype == .f16)
            && w.gateUp.shape.elementCount == w.rank * hidden
        let validDown = (w.gateDown.shape.dtype == .bf16 || w.gateDown.shape.dtype == .f16)
            && w.gateDown.shape.elementCount == hidden * w.rank
        guard validW && validUp && validDown else {
            throw QWNormError.badShape(
                "GatedNorm weights require bf16|f16 shapes weight[\(hidden)], gateUp[\(w.rank), \(hidden)], gateDown[\(hidden), \(w.rank)]"
            )
        }
        var bits: UInt32 = 0
        if w.weight.shape.dtype == .bf16 { bits |= 1 }
        if w.gateUp.shape.dtype == .bf16 { bits |= 2 }
        if w.gateDown.shape.dtype == .bf16 { bits |= 4 }
        if w.zeroCentered { bits |= 8 }
        return bits << bitShift
    }

    private static func optimalRowTile(rows: Int, hidden D: Int, rank: Int = 16) -> Int {
        guard rows >= 64 else { return 1 }
        // At tptg=512 (rank>=16), max AGX residency is 2 TGs/core (<= 24 KiB/TG); at 256T keep <= 11.4 KiB.
        let budget = (rank >= 16) ? 22_000 : 11_468
        let maxTile = max(1, (budget - 640) / max(1, D * 2))
        return min(4, maxTile)
    }

    private static func encodeMultiTGStageHG1(
        _ enc: any MTLComputeCommandEncoder,
        scratch: any MTLBuffer,
        g1ByteOffset: Int,
        xSlice: QWTensorValue,
        weights: QWGatedNormWeights,
        params: inout GatedNormParams,
        chunkRows: Int,
        hidden D: Int,
        useWideG1: Bool,
        psoHG1: (any MTLComputePipelineState)?,
        psoH: (any MTLComputePipelineState)?,
        psoG1: (any MTLComputePipelineState)?
    ) {
        if let psoHG1 {
            enc.setComputePipelineState(psoHG1)
            xSlice.bind(enc, index: 0)
            weights.weight.bind(enc, index: 1)
            weights.gateUp.bind(enc, index: 2)
            enc.setBuffer(scratch, offset: 0, index: 3)
            enc.setBuffer(scratch, offset: g1ByteOffset, index: 4)
            enc.setBytes(&params, length: MemoryLayout<GatedNormParams>.stride, index: 5)
            enc.setThreadgroupMemoryLength(max(32, ((min(D, 4096) * 4 + 15) & ~15)), index: 0)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: weights.rank, height: chunkRows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                pipeline: psoHG1
            )
            enc.memoryBarrier(scope: .buffers)
        } else if let psoH, let psoG1 {
            let g1Tptg = useWideG1 ? 256 : ((chunkRows >= 32) ? 256 : 32)
            let g1RowGroups = useWideG1
                ? ((chunkRows + 3) / 4)
                : ((chunkRows + (g1Tptg / 32) * 4 - 1) / ((g1Tptg / 32) * 4))
            enc.setComputePipelineState(psoH)
            xSlice.bind(enc, index: 0)
            weights.weight.bind(enc, index: 1)
            enc.setBuffer(scratch, offset: 0, index: 2)
            enc.setBytes(&params, length: MemoryLayout<GatedNormParams>.stride, index: 3)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: chunkRows, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
                pipeline: psoH
            )
            enc.memoryBarrier(scope: .buffers)
            enc.setComputePipelineState(psoG1)
            enc.setBuffer(scratch, offset: 0, index: 0)
            weights.gateUp.bind(enc, index: 1)
            enc.setBuffer(scratch, offset: g1ByteOffset, index: 2)
            enc.setBytes(&params, length: MemoryLayout<GatedNormParams>.stride, index: 3)
            enc.setThreadgroupMemoryLength(useWideG1 ? ((D * 4 + 15) & ~15) : 16, index: 0)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: weights.rank, height: g1RowGroups, depth: 1),
                threadsPerThreadgroup: MTLSize(width: g1Tptg, height: 1, depth: 1),
                pipeline: psoG1
            )
            enc.memoryBarrier(scope: .buffers)
        }
    }

    private static func encodeMultiTGGatedPass(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        x: QWTensorValue,
        weights: QWGatedNormWeights,
        outOrRes: QWTensorValue,
        rows: Int,
        hidden D: Int,
        eps: Float,
        flags: UInt32,
        xRot32: QWTensorValue?,
        xPlain32: QWTensorValue?,
        outRowStride: Int? = nil
    ) throws {
        let resolvedOutStride = outRowStride ?? D
        let scratch = hal.gatedNormScratch
        let maxHScratchBytes = 4_194_304
        let g1ByteOffset = 4_194_304
        let rawCap = min(512, maxHScratchBytes / max(2, D * 2))
        let maxChunkRows = max(4, (rawCap / 4) * 4)
        let useFusedHG1 = (D <= 4096 && rows <= 32)
        let psoHG1 = useFusedHG1 ? try hal.pipeline("qwg_gated_stage_h_g1_f16") : nil
        let psoH = useFusedHG1 ? nil : try hal.pipeline("qwg_gated_stage_h_f16")
        let psoG1 = useFusedHG1 ? nil : try hal.pipeline("qwg_gated_stage_g1_f16")
        let psoDown = try hal.pipeline("qwg_gated_apply_down_f16")
        let xIsF32 = (x.shape.dtype == .f32)
        let outIsF32 = (outOrRes.shape.dtype == .f32)
        let xElemBytes = xIsF32 ? 4 : 2
        let outElemBytes = outIsF32 ? 4 : 2

        var r0 = 0
        while r0 < rows {
            let chunkRows = min(maxChunkRows, rows - r0)
            let useWideG1 = !useFusedHG1 && (D <= 4096) && (chunkRows <= 32)
            let downRowTile = (chunkRows >= 32) ? 32 : 4
            let downTptg = (chunkRows <= 4) ? 64 : 256
            var chunkFlags = flags
            if useWideG1 { chunkFlags |= 512 }
            if xIsF32 { chunkFlags |= 4096 }
            if outIsF32 { chunkFlags |= 8192 }
            let xSlice = (r0 == 0 && chunkRows == rows)
                ? x : x.slice(byteOffset: r0 * D * xElemBytes, count: chunkRows * D, dtype: x.shape.dtype)
            let outSlice = (r0 == 0 && chunkRows == rows)
                ? outOrRes : outOrRes.slice(
                    byteOffset: r0 * resolvedOutStride * outElemBytes,
                    count: (chunkRows - 1) * resolvedOutStride + D,
                    dtype: outOrRes.shape.dtype)
            let rotSlice = xRot32.map {
                (r0 == 0 && chunkRows == rows) ? $0 : $0.slice(byteOffset: r0 * D * 4, count: chunkRows * D, dtype: .f32)
            }
            let plainSlice = xPlain32.map {
                (r0 == 0 && chunkRows == rows) ? $0 : $0.slice(byteOffset: r0 * D * 4, count: chunkRows * D, dtype: .f32)
            }
            var params = GatedNormParams(
                rows: UInt32(chunkRows), hidden: UInt32(D), rank: UInt32(weights.rank),
                flags: chunkFlags, eps: eps, gatingWeight: weights.gatingWeight,
                rowTile: UInt32(downRowTile), outRowStride: UInt32(resolvedOutStride)
            )
            encodeMultiTGStageHG1(
                enc, scratch: scratch, g1ByteOffset: g1ByteOffset, xSlice: xSlice,
                weights: weights, params: &params, chunkRows: chunkRows, hidden: D,
                useWideG1: useWideG1, psoHG1: psoHG1, psoH: psoH, psoG1: psoG1
            )
            enc.setComputePipelineState(psoDown)
            enc.setBuffer(scratch, offset: 0, index: 0)
            enc.setBuffer(scratch, offset: g1ByteOffset, index: 1)
            weights.gateDown.bind(enc, index: 2)
            outSlice.bind(enc, index: 3)
            enc.setBytes(&params, length: MemoryLayout<GatedNormParams>.stride, index: 4)
            (rotSlice ?? plainSlice ?? outSlice).bind(enc, index: 5)
            (plainSlice ?? rotSlice ?? outSlice).bind(enc, index: 6)
            enc.dispatchCheckedThreadgroups(
                MTLSize(width: (D + downTptg - 1) / downTptg, height: (chunkRows + downRowTile - 1) / downRowTile, depth: 1),
                threadsPerThreadgroup: MTLSize(width: downTptg, height: 1, depth: 1),
                pipeline: psoDown
            )
            r0 += chunkRows
            if r0 < rows { enc.memoryBarrier(scope: .buffers) }
        }
    }

    /// Encodes standalone / multi-row cooperative `GatedNorm` (`qwg_gated_rmsnorm_f16`).
    public static func encodeGatedRMSNorm(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        x: QWTensorValue,
        weights: QWGatedNormWeights,
        out: QWTensorValue,
        eps: Float? = nil,
        hidden: Int? = nil,
        applyFwht32: Bool = true,
        xRot32: QWTensorValue? = nil,
        xPlain32: QWTensorValue? = nil,
        skipRot32: Bool = false,
        outRowStride: Int? = nil
    ) throws {
        let D = hidden ?? hal.geometry.hidden
        let outStride = outRowStride ?? D
        guard D > 0, D <= 8192, outStride >= D else {
            throw QWNormError.geometryTooWide("GatedNorm hidden \(D) must be in 1...8192 with outRowStride >= hidden")
        }
        if applyFwht32 && D % 32 != 0 {
            throw QWNormError.geometryTooWide("GatedNorm applyFwht32 requires hidden (\(D)) % 32 == 0")
        }
        let elems = x.shape.elementCount
        guard (x.shape.dtype == .f16 || x.shape.dtype == .f32), out.shape.dtype == .f16,
              elems > 0, elems % D == 0 else {
            throw QWNormError.badShape("GatedNorm requires f16|f32 x and f16 out multiples of hidden \(D)")
        }
        let rows = elems / D
        guard out.shape.elementCount >= (rows - 1) * outStride + D else {
            throw QWNormError.badShape("GatedNorm out length \(out.shape.elementCount) < required \((rows - 1) * outStride + D)")
        }
        var flags = try validateGatedWeights(weights, hidden: D, bitShift: 0)
        if applyFwht32 { flags |= 16 }
        if x.shape.dtype == .f32 { flags |= 4096 }
        let emitMoE = (xPlain32 != nil || xRot32 != nil)
        if emitMoE {
            guard outStride == D else {
                throw QWNormError.badShape("GatedNorm MoE bridge requires contiguous outRowStride == hidden")
            }
            guard let plain = xPlain32, plain.shape.dtype == .f32, plain.shape.elementCount >= elems else {
                throw QWNormError.badShape("GatedNorm MoE bridge requires xPlain32[\(elems)] f32")
            }
            if !skipRot32 {
                guard let rot = xRot32, rot.shape.dtype == .f32, rot.shape.elementCount >= elems else {
                    throw QWNormError.badShape("GatedNorm MoE bridge requires xRot32[\(elems)] f32 unless skipRot32")
                }
            }
            flags |= 32
            if skipRot32 { flags |= 64 }
        }

        let resolvedEps = eps ?? hal.geometry.rmsEps
        if rows <= 32 || (D > 3072 && rows <= 256) {
            try encodeMultiTGGatedPass(
                enc, hal: hal, x: x, weights: weights, outOrRes: out,
                rows: rows, hidden: D, eps: resolvedEps, flags: flags,
                xRot32: xRot32, xPlain32: xPlain32, outRowStride: outStride
            )
            return
        }

        let rowTile = optimalRowTile(rows: rows, hidden: D, rank: weights.rank)
        let tgHBytes = ((max(256, rowTile * D * 2) + 15) & ~15)
        var params = GatedNormParams(
            rows: UInt32(rows),
            hidden: UInt32(D),
            rank: UInt32(weights.rank),
            flags: flags,
            eps: resolvedEps,
            gatingWeight: weights.gatingWeight,
            rowTile: UInt32(rowTile),
            outRowStride: UInt32(outStride)
        )
        let pso = try hal.pipeline("qwg_gated_rmsnorm_f16")
        let effMax = pso.effectiveMaxThreadsPerThreadgroup
        guard effMax >= 256 else {
            throw QWNormError.badShape("qwg_gated_rmsnorm_f16 requires >= 256 threads/TG, limit=\(effMax)")
        }
        let tptg = (weights.rank >= 16 && effMax >= 512) ? 512 : 256
        enc.setComputePipelineState(pso)
        x.bind(enc, index: 0)
        weights.weight.bind(enc, index: 1)
        weights.gateUp.bind(enc, index: 2)
        weights.gateDown.bind(enc, index: 3)
        out.bind(enc, index: 4)
        enc.setBytes(&params, length: MemoryLayout<GatedNormParams>.stride, index: 5)
        (xRot32 ?? xPlain32 ?? out).bind(enc, index: 6)
        (xPlain32 ?? xRot32 ?? out).bind(enc, index: 7)
        enc.setThreadgroupMemoryLength(tgHBytes, index: 0)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: (rows + rowTile - 1) / rowTile, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tptg, height: 1, depth: 1),
            pipeline: pso
        )
    }

    /// Encodes fused sandwich residual `x_new = half(residual + GatedNorm_post(branchOut))`
    /// and optional immediate `out = optional_fwht32(GatedNorm_pre(x_new))` + MoE F32 bridge.
    public static func encodeGatedSandwichResidual(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        branchOut: QWTensorValue,
        residual: QWTensorValue,
        postWeights: QWGatedNormWeights,
        nextPreWeights: QWGatedNormWeights? = nil,
        out: QWTensorValue? = nil,
        postEps: Float? = nil,
        preEps: Float? = nil,
        hidden: Int? = nil,
        applyFwht32: Bool = true,
        xRot32: QWTensorValue? = nil,
        xPlain32: QWTensorValue? = nil,
        skipRot32: Bool = false
    ) throws {
        let D = hidden ?? hal.geometry.hidden
        guard D > 0, D <= 8192 else {
            throw QWNormError.geometryTooWide("GatedNorm sandwich hidden \(D) must be in 1...8192")
        }
        let elems = branchOut.shape.elementCount
        guard (branchOut.shape.dtype == .f16 || branchOut.shape.dtype == .f32),
              (residual.shape.dtype == .f16 || residual.shape.dtype == .f32),
              elems > 0, elems % D == 0, residual.shape.elementCount >= elems else {
            throw QWNormError.badShape("GatedNorm sandwich branchOut/residual must be f16|f32 multiples of hidden \(D)")
        }
        let rows = elems / D
        var flags = try validateGatedWeights(postWeights, hidden: D, bitShift: 0)
        if branchOut.shape.dtype == .f32 { flags |= 4096 }
        if residual.shape.dtype == .f32 { flags |= 8192 }
        let preW: QWGatedNormWeights
        if let nextPre = nextPreWeights {
            if applyFwht32 && D % 32 != 0 {
                throw QWNormError.geometryTooWide("GatedNorm sandwich applyFwht32 requires hidden (\(D)) % 32 == 0")
            }
            guard let outTensor = out, outTensor.shape.dtype == .f16, outTensor.shape.elementCount >= elems else {
                throw QWNormError.badShape("GatedNorm sandwich with nextPreWeights requires out[\(elems)] f16")
            }
            flags |= 128
            if applyFwht32 { flags |= 16 }
            flags |= try validateGatedWeights(nextPre, hidden: D, bitShift: 8)
            preW = nextPre
        } else {
            preW = postWeights
        }
        let emitMoE = (nextPreWeights != nil) && (xPlain32 != nil || xRot32 != nil)
        if emitMoE {
            guard let plain = xPlain32, plain.shape.dtype == .f32, plain.shape.elementCount >= elems else {
                throw QWNormError.badShape("GatedNorm sandwich MoE bridge requires xPlain32[\(elems)] f32")
            }
            if !skipRot32 {
                guard let rot = xRot32, rot.shape.dtype == .f32, rot.shape.elementCount >= elems else {
                    throw QWNormError.badShape("GatedNorm sandwich MoE bridge requires xRot32[\(elems)] f32 unless skipRot32")
                }
            }
            flags |= 32
            if skipRot32 { flags |= 64 }
        }

        let resolvedPostEps = postEps ?? hal.geometry.rmsEps
        let resolvedPreEps = preEps ?? resolvedPostEps
        if rows <= 32 || (D > 3072 && rows <= 256) {
            let postFlags = (flags & 0x0F) | 128
            try encodeMultiTGGatedPass(
                enc, hal: hal, x: branchOut, weights: postWeights, outOrRes: residual,
                rows: rows, hidden: D, eps: resolvedPostEps, flags: postFlags,
                xRot32: nil, xPlain32: nil
            )
            if let nextPre = nextPreWeights, let outTensor = out {
                enc.memoryBarrier(scope: .buffers)
                let preFlags = ((flags >> 8) & 0x0F) | (flags & (16 | 32 | 64))
                try encodeMultiTGGatedPass(
                    enc, hal: hal, x: residual, weights: nextPre, outOrRes: outTensor,
                    rows: rows, hidden: D, eps: resolvedPreEps, flags: preFlags,
                    xRot32: xRot32, xPlain32: xPlain32
                )
            }
            return
        }

        let rowTile = optimalRowTile(rows: rows, hidden: D, rank: max(postWeights.rank, preW.rank))
        let tgHBytes = ((max(256, rowTile * D * 2) + 15) & ~15)
        var params = GatedSandwichParams(
            rows: UInt32(rows),
            hidden: UInt32(D),
            postRank: UInt32(postWeights.rank),
            preRank: UInt32(preW.rank),
            flags: flags,
            rowTile: UInt32(rowTile),
            postEps: resolvedPostEps,
            postGatingWeight: postWeights.gatingWeight,
            preEps: resolvedPreEps,
            preGatingWeight: preW.gatingWeight
        )
        let outBind = out ?? residual
        let pso = try hal.pipeline("qwg_gated_rmsnorm_sandwich_residual_f16")
        let effMax = pso.effectiveMaxThreadsPerThreadgroup
        guard effMax >= 256 else {
            throw QWNormError.badShape("qwg_gated_rmsnorm_sandwich_residual_f16 requires >= 256 threads/TG, limit=\(effMax)")
        }
        let maxRank = max(postWeights.rank, preW.rank)
        let tptg = (maxRank >= 16 && effMax >= 512) ? 512 : 256
        enc.setComputePipelineState(pso)
        branchOut.bind(enc, index: 0)
        residual.bind(enc, index: 1)
        postWeights.weight.bind(enc, index: 2)
        postWeights.gateUp.bind(enc, index: 3)
        postWeights.gateDown.bind(enc, index: 4)
        preW.weight.bind(enc, index: 5)
        preW.gateUp.bind(enc, index: 6)
        preW.gateDown.bind(enc, index: 7)
        outBind.bind(enc, index: 8)
        enc.setBytes(&params, length: MemoryLayout<GatedSandwichParams>.stride, index: 9)
        (xRot32 ?? xPlain32 ?? outBind).bind(enc, index: 10)
        (xPlain32 ?? xRot32 ?? outBind).bind(enc, index: 11)
        enc.setThreadgroupMemoryLength(tgHBytes, index: 0)
        enc.dispatchCheckedThreadgroups(
            MTLSize(width: (rows + rowTile - 1) / rowTile, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tptg, height: 1, depth: 1),
            pipeline: pso
        )
    }
}
