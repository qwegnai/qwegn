// QWNorm+F32.swift — FP32-residual RMSNorm and isolated residual-add encoders for layer-major streaming.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

extension QWNorm {
    /// Standalone RMSNorm consuming an FP32 residual stream (`x [rows, hidden] f32` -> `out [rows, hidden] f16`).
    public static func encodeRMSNormF32In(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        x32: QWTensorValue,
        gamma: QWTensorValue,
        out: QWTensorValue,
        rows: Int,
        geometry: QWModelGeometry
    ) throws {
        guard rows > 0 else { return }
        let hidden = geometry.hidden
        guard hidden % 256 == 0 else {
            throw QWNormError.geometryTooWide("qwg_rmsnorm_f32_in requires hidden \(hidden) % 256 == 0")
        }
        guard x32.shape.dtype == .f32, gamma.shape.dtype == .f16, out.shape.dtype == .f16,
              x32.shape.elementCount >= rows * hidden,
              out.shape.elementCount >= rows * hidden,
              gamma.shape.elementCount >= hidden else {
            throw QWNormError.badShape("qwg_rmsnorm_f32_in requires f32 x, f16 gamma/out of size [\(rows), \(hidden)]")
        }
        let pso = try hal.pipeline("qwg_rmsnorm_f32_in")
        enc.setComputePipelineState(pso)
        x32.bind(enc, index: 0)
        gamma.bind(enc, index: 1)
        out.bind(enc, index: 2)
        var hiddenU4 = UInt32(hidden / 8)
        var eps = geometry.rmsEps
        enc.setBytes(&hiddenU4, length: 4, index: 3)
        enc.setBytes(&eps, length: 4, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
    }

    /// Fused `residual32 += x` (FP32 or FP16) + RMSNorm into `out` (`f16`) + optional FP32 MoE bridge outputs.
    public static func encodeRMSNormResidualF32(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        x: QWTensorValue,
        gamma: QWTensorValue,
        out: QWTensorValue,
        residual32: QWTensorValue,
        rows: Int,
        geometry: QWModelGeometry,
        moeBridge: (xRot32: QWTensorValue, xPlain32: QWTensorValue, skipRot32: Bool)? = nil
    ) throws {
        guard rows > 0 else { return }
        let hidden = geometry.hidden
        guard hidden % 256 == 0 else {
            throw QWNormError.geometryTooWide("qwg_rmsnorm_residual_f32 requires hidden \(hidden) % 256 == 0")
        }
        let xIsF16: Bool
        switch x.shape.dtype {
        case .f32: xIsF16 = false
        case .f16: xIsF16 = true
        default: throw QWNormError.badShape("qwg_rmsnorm_residual_f32 x must be f32 or f16")
        }
        guard residual32.shape.dtype == .f32, gamma.shape.dtype == .f16, out.shape.dtype == .f16,
              x.shape.elementCount >= rows * hidden,
              residual32.shape.elementCount >= rows * hidden,
              out.shape.elementCount >= rows * hidden,
              gamma.shape.elementCount >= hidden else {
            throw QWNormError.badShape("qwg_rmsnorm_residual_f32 buffer shape/dtype mismatch for [\(rows), \(hidden)]")
        }
        let pso = try hal.pipeline("qwg_rmsnorm_residual_f32")
        enc.setComputePipelineState(pso)
        x.bind(enc, index: 0)
        gamma.bind(enc, index: 1)
        out.bind(enc, index: 2)
        var packed = UInt32(hidden / 8)
        if xIsF16 { packed |= 0x2000_0000 }
        if let bridge = moeBridge {
            packed |= 0x4000_0000
            if bridge.skipRot32 { packed |= 0x8000_0000 }
        }
        var eps = geometry.rmsEps
        enc.setBytes(&packed, length: 4, index: 3)
        enc.setBytes(&eps, length: 4, index: 4)
        residual32.bind(enc, index: 5)
        (moeBridge?.xRot32 ?? residual32).bind(enc, index: 6)
        (moeBridge?.xPlain32 ?? residual32).bind(enc, index: 7)
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
    }

    /// In-place FP32 residual addition `residual[i] += branch[i]` across `count` elements.
    public static func encodeAddResidualF32(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        residual: QWTensorValue,
        branch: QWTensorValue,
        count: Int
    ) throws {
        guard count > 0 else { return }
        guard residual.shape.dtype == .f32, branch.shape.dtype == .f32,
              residual.shape.elementCount >= count, branch.shape.elementCount >= count else {
            throw QWNormError.badShape("qwg_add_residual_f32 requires f32 buffers with >= \(count) elements")
        }
        let pso = try hal.pipeline("qwg_add_residual_f32")
        enc.setComputePipelineState(pso)
        residual.bind(enc, index: 0)
        branch.bind(enc, index: 1)
        var countU = UInt32(count)
        enc.setBytes(&countU, length: 4, index: 2)
        let gridX = (count + 1023) / 1024
        enc.dispatchThreadgroups(
            MTLSize(width: gridX, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    /// In-place FP16 residual addition `residual[i] = half(residual[i] + branch[i])` across `count` elements.
    public static func encodeAddResidualF16(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        residual: QWTensorValue,
        branch: QWTensorValue,
        count: Int
    ) throws {
        guard count > 0 else { return }
        guard residual.shape.dtype == .f16, branch.shape.dtype == .f16,
              residual.shape.elementCount >= count, branch.shape.elementCount >= count else {
            throw QWNormError.badShape("qwg_add_residual_f16 requires f16 buffers with >= \(count) elements")
        }
        let pso = try hal.pipeline("qwg_add_residual_f16")
        enc.setComputePipelineState(pso)
        residual.bind(enc, index: 0)
        branch.bind(enc, index: 1)
        var countU = UInt32(count)
        enc.setBytes(&countU, length: 4, index: 2)
        let gridX = (count + 2047) / 2048
        enc.dispatchThreadgroups(
            MTLSize(width: gridX, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }
}
