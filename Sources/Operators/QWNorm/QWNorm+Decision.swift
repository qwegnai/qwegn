// QWNorm+Decision.swift — Generalized LayerNorm & sandwich post-RMSNorm residual add.

import Foundation
import Metal
import QWCore
import QWHAL
import QWAlloc

extension QWNorm {
    /// Encodes arbitrary-width FP16 `LayerNorm` with FP32 mean/variance reduction.
    public static func encodeLayerNorm(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        x: QWTensorValue,
        gamma: QWTensorValue,
        beta: QWTensorValue?,
        out: QWTensorValue,
        rows: Int,
        hidden: Int,
        eps: Float = 1e-5
    ) throws {
        guard rows > 0, hidden > 0,
              x.shape.dtype == .f16, gamma.shape.dtype == .f16, out.shape.dtype == .f16,
              x.shape.elementCount == rows * hidden,
              out.shape.elementCount == rows * hidden,
              gamma.shape.elementCount == hidden else {
            throw QWNormError.badShape("LayerNorm requires [rows, hidden] f16 tensors")
        }
        if let beta {
            guard beta.shape.dtype == .f16, beta.shape.elementCount == hidden else {
                throw QWNormError.badShape("LayerNorm beta must be [\(hidden)] f16")
            }
        }
        let pso = try hal.pipeline("qwg_layernorm_f16")
        var hiddenU = UInt32(hidden)
        var epsVal = eps
        var hasBiasU: UInt32 = beta != nil ? 1 : 0
        enc.setComputePipelineState(pso)
        x.bind(enc, index: 0)
        gamma.bind(enc, index: 1)
        (beta ?? gamma).bind(enc, index: 2)
        out.bind(enc, index: 3)
        enc.setBytes(&hiddenU, length: 4, index: 4)
        enc.setBytes(&epsVal, length: 4, index: 5)
        enc.setBytes(&hasBiasU, length: 4, index: 6)
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
    }

    /// Encodes fused sandwich post-RMSNorm + residual add (`residual += rmsnorm(branch)`).
    public static func encodePostRMSNormResidualAdd(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        residual: QWTensorValue,
        branch: QWTensorValue,
        gamma: QWTensorValue,
        rows: Int,
        hidden: Int,
        eps: Float = 1e-6,
        hasUnitOffset: Bool = false
    ) throws {
        guard rows > 0, hidden > 0,
              residual.shape.dtype == .f16, branch.shape.dtype == .f16, gamma.shape.dtype == .f16,
              residual.shape.elementCount == rows * hidden,
              branch.shape.elementCount == rows * hidden,
              gamma.shape.elementCount == hidden else {
            throw QWNormError.badShape("postRMSNormResidualAdd requires [rows, hidden] f16 tensors")
        }
        let pso = try hal.pipeline("qwg_post_rmsnorm_residual_add_f16")
        var hiddenU = UInt32(hidden)
        var epsVal = eps
        var unitOffset: Float = hasUnitOffset ? 1.0 : 0.0
        enc.setComputePipelineState(pso)
        residual.bind(enc, index: 0)
        branch.bind(enc, index: 1)
        gamma.bind(enc, index: 2)
        enc.setBytes(&hiddenU, length: 4, index: 3)
        enc.setBytes(&epsVal, length: 4, index: 4)
        enc.setBytes(&unitOffset, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
    }

    /// Encodes weightless FP32-accumulated FP16 RMSNorm (`out = x * rsqrt(mean(x^2) + eps)`).
    public static func encodeUnitRMSNorm(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        x: QWTensorValue,
        out: QWTensorValue,
        rows: Int,
        hidden: Int,
        eps: Float = 1e-5
    ) throws {
        guard rows > 0, hidden > 0,
              x.shape.dtype == .f16, out.shape.dtype == .f16,
              x.shape.elementCount >= rows * hidden,
              out.shape.elementCount >= rows * hidden else {
            throw QWNormError.badShape("unitRMSNorm requires [rows, hidden] f16 tensors")
        }
        let pso = try hal.pipeline("qwg_rmsnorm_unit_f16")
        var hiddenU = UInt32(hidden)
        var epsVal = eps
        enc.setComputePipelineState(pso)
        x.bind(enc, index: 0)
        out.bind(enc, index: 1)
        enc.setBytes(&hiddenU, length: 4, index: 2)
        enc.setBytes(&epsVal, length: 4, index: 3)
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        hal.w4a8Scratch?.invalidateQuantTag()
    }

    /// Encodes fused plain sandwich post-RMSNorm residual add + optional next pre-RMSNorm (+ FWHT-32).
    public static func encodePostRMSNormSandwichResidual(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        residual: QWTensorValue,
        branch: QWTensorValue,
        postGamma: QWTensorValue,
        nextPreGamma: QWTensorValue?,
        nextOut: QWTensorValue?,
        rows: Int,
        hidden: Int,
        postEps: Float,
        preEps: Float,
        postUnitOffset: Bool = true,
        preUnitOffset: Bool = true,
        applyFwht32: Bool = false
    ) throws {
        guard rows > 0, hidden > 0,
              residual.shape.dtype == .f16, branch.shape.dtype == .f16, postGamma.shape.dtype == .f16,
              residual.shape.elementCount >= rows * hidden,
              branch.shape.elementCount >= rows * hidden,
              postGamma.shape.elementCount >= hidden else {
            throw QWNormError.badShape("postRMSNormSandwichResidual requires [rows, hidden] f16 tensors")
        }
        let hasNext = (nextPreGamma != nil && nextOut != nil)
        if hasNext {
            guard let ng = nextPreGamma, let no = nextOut,
                  ng.shape.dtype == .f16, no.shape.dtype == .f16,
                  ng.shape.elementCount >= hidden,
                  no.shape.elementCount >= rows * hidden else {
                throw QWNormError.badShape("postRMSNormSandwichResidual next norm mismatch")
            }
        }
        let pso = try hal.pipeline("qwg_post_rmsnorm_sandwich_residual_f16")
        var hiddenU = UInt32(hidden)
        var postEpsV = postEps
        var preEpsV = preEps
        var flags: UInt32 = (hasNext ? 1 : 0)
            | ((hasNext && applyFwht32) ? 2 : 0)
            | (postUnitOffset ? 4 : 0)
            | (preUnitOffset ? 8 : 0)
        enc.setComputePipelineState(pso)
        residual.bind(enc, index: 0)
        branch.bind(enc, index: 1)
        postGamma.bind(enc, index: 2)
        (nextPreGamma ?? postGamma).bind(enc, index: 3)
        (nextOut ?? residual).bind(enc, index: 4)
        enc.setBytes(&hiddenU, length: 4, index: 5)
        enc.setBytes(&postEpsV, length: 4, index: 6)
        enc.setBytes(&preEpsV, length: 4, index: 7)
        enc.setBytes(&flags, length: 4, index: 8)
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        hal.w4a8Scratch?.invalidateQuantTag()
    }

    /// Encodes fused plain sandwich post-RMSNorm residual add + next pre-RMSNorm (+ FWHT-32)
    /// and emits per-group INT8 A8 scratch (`Xq`/`Xsc`/`Xsum`) returning a monotonic `QWA8QuantLease`.
    @discardableResult
    public static func encodePostRMSNormSandwichResidualA8(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        residual: QWTensorValue,
        branch: QWTensorValue,
        postGamma: QWTensorValue,
        nextPreGamma: QWTensorValue,
        nextOut: QWTensorValue,
        scratch: QWW4A8Scratch,
        groupSize: Int,
        rows: Int,
        hidden: Int,
        postEps: Float,
        preEps: Float,
        postUnitOffset: Bool = true,
        preUnitOffset: Bool = true,
        applyFwht32: Bool = false
    ) throws -> QWA8QuantLease {
        let groupMode: UInt32
        switch groupSize {
        case 64: groupMode = 0
        case 128: groupMode = 1
        case 256: groupMode = 2
        default:
            throw QWNormError.badShape("postRMSNormSandwichResidualA8 unsupported groupSize \(groupSize)")
        }
        guard rows > 0, rows <= scratch.maxRows, hidden > 0, hidden % 256 == 0, hidden % groupSize == 0,
              scratch.maxK >= hidden,
              residual.shape.dtype == .f16, branch.shape.dtype == .f16,
              postGamma.shape.dtype == .f16, nextPreGamma.shape.dtype == .f16, nextOut.shape.dtype == .f16,
              residual.shape.elementCount >= rows * hidden,
              branch.shape.elementCount >= rows * hidden,
              postGamma.shape.elementCount >= hidden,
              nextPreGamma.shape.elementCount >= hidden,
              nextOut.shape.elementCount >= rows * hidden,
              ((residual.region.base + residual.offset) & 15) == 0,
              ((branch.region.base + branch.offset) & 15) == 0,
              ((postGamma.region.base + postGamma.offset) & 15) == 0,
              ((nextPreGamma.region.base + nextPreGamma.offset) & 15) == 0,
              ((nextOut.region.base + nextOut.offset) & 15) == 0 else {
            throw QWNormError.badShape("postRMSNormSandwichResidualA8 requires aligned [rows, hidden] f16 tensors (hidden % 256 == 0)")
        }
        if enc.dispatchType == .concurrent {
            enc.memoryBarrier(resources: [scratch.buffer])
        }
        let pso = try hal.pipeline("qwg_post_rmsnorm_sandwich_residual_a8_f16")
        var rowsU = UInt32(rows)
        var hiddenU = UInt32(hidden)
        var postEpsV = postEps
        var preEpsV = preEps
        var flags: UInt32 = 1
            | (applyFwht32 ? 2 : 0)
            | (postUnitOffset ? 4 : 0)
            | (preUnitOffset ? 8 : 0)
            | (groupMode << 4)
        enc.setComputePipelineState(pso)
        residual.bind(enc, index: 0)
        branch.bind(enc, index: 1)
        postGamma.bind(enc, index: 2)
        nextPreGamma.bind(enc, index: 3)
        nextOut.bind(enc, index: 4)
        enc.setBuffer(scratch.buffer, offset: scratch.xqOffset, index: 5)
        enc.setBuffer(scratch.buffer, offset: scratch.xscOffset, index: 6)
        enc.setBuffer(scratch.buffer, offset: scratch.xsumOffset, index: 7)
        enc.setBytes(&rowsU, length: 4, index: 8)
        enc.setBytes(&hiddenU, length: 4, index: 9)
        enc.setBytes(&postEpsV, length: 4, index: 10)
        enc.setBytes(&preEpsV, length: 4, index: 11)
        enc.setBytes(&flags, length: 4, index: 12)
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        if enc.dispatchType == .concurrent {
            enc.memoryBarrier(resources: [scratch.buffer])
        }
        return scratch.recordQuantTag(
            xBuffer: nextOut.region.buffer,
            xOffset: nextOut.region.base + nextOut.offset,
            rows: rows,
            k: hidden,
            granularity: .group(groupSize),
            flags: 0
        )
    }

    /// Encodes arbitrary-width unrotated FP16 `RMSNorm` with FP32 variance reduction.
    public static func encodeArbitraryRMSNorm(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        x: QWTensorValue,
        gamma: QWTensorValue,
        out: QWTensorValue,
        rows: Int,
        hidden: Int,
        eps: Float = 1e-6,
        hasUnitOffset: Bool = false
    ) throws {
        guard rows > 0, hidden > 0,
              x.shape.dtype == .f16, gamma.shape.dtype == .f16, out.shape.dtype == .f16,
              x.shape.elementCount == rows * hidden,
              out.shape.elementCount == rows * hidden,
              gamma.shape.elementCount == hidden else {
            throw QWNormError.badShape("arbitraryRMSNorm requires [rows, hidden] f16 tensors")
        }
        let pso = try hal.pipeline("qwg_rmsnorm_f16")
        var hiddenU = UInt32(hidden)
        var epsVal = eps
        var unitOffset: Float = hasUnitOffset ? 1.0 : 0.0
        enc.setComputePipelineState(pso)
        x.bind(enc, index: 0)
        gamma.bind(enc, index: 1)
        out.bind(enc, index: 2)
        enc.setBytes(&hiddenU, length: 4, index: 3)
        enc.setBytes(&epsVal, length: 4, index: 4)
        enc.setBytes(&unitOffset, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
    }

    /// Fused `residual32 (+= branch)` + RMSNorm + optional FWHT-32 emitting FP16 `out` (`hidden % 8 == 0`, `% 32 == 0` when rotating).
    public static func encodeDecisionRMSNormResidualF32(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        branch: QWTensorValue?,
        gamma: QWTensorValue,
        out: QWTensorValue,
        residual32: QWTensorValue,
        rows: Int,
        hidden: Int,
        eps: Float = 1e-6,
        hasUnitOffset: Bool = false,
        applyFwht32: Bool = false
    ) throws {
        guard rows > 0, hidden > 0, hidden % 8 == 0,
              (!applyFwht32 || hidden % 32 == 0),
              residual32.shape.dtype == .f32, gamma.shape.dtype == .f16, out.shape.dtype == .f16,
              residual32.shape.elementCount >= rows * hidden,
              out.shape.elementCount >= rows * hidden,
              gamma.shape.elementCount >= hidden else {
            throw QWNormError.badShape("decisionRMSNormResidualF32 shape/dtype mismatch for [\(rows), \(hidden)]")
        }
        var flags: UInt32 = 0
        if let branch {
            guard branch.shape.elementCount >= rows * hidden else {
                throw QWNormError.badShape("decisionRMSNormResidualF32 branch too small")
            }
            if branch.shape.dtype == .f16 {
                flags |= 1
            } else if branch.shape.dtype != .f32 {
                throw QWNormError.badShape("decisionRMSNormResidualF32 branch must be f32 or f16")
            }
            flags |= 2
        }
        if applyFwht32 { flags |= 4 }
        let pso = try hal.pipeline("qwg_decision_rmsnorm_residual_f32")
        var hiddenU4 = UInt32(hidden / 8)
        var epsVal = eps
        var unitOff: Float = hasUnitOffset ? 1.0 : 0.0
        enc.setComputePipelineState(pso)
        (branch ?? residual32).bind(enc, index: 0)
        gamma.bind(enc, index: 1)
        out.bind(enc, index: 2)
        residual32.bind(enc, index: 3)
        enc.setBytes(&hiddenU4, length: 4, index: 4)
        enc.setBytes(&epsVal, length: 4, index: 5)
        enc.setBytes(&unitOff, length: 4, index: 6)
        enc.setBytes(&flags, length: 4, index: 7)
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
    }
}
