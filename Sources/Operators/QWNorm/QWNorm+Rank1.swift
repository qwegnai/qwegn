// QWNorm+Rank1.swift — Inline rank-1 adapter kernel launcher.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

private struct QWRank1MetalParams {
    var inDim: UInt32
    var outDim: UInt32
    var xRowStride: UInt32
    var yRowStride: UInt32
    var gateInterleaveHeadDim: UInt32
    var uniformScale: Float
    var usePerRowScales: UInt32
}

extension QWNorm {
    /// Applies in-place `y[r] += scale[r] * dot(x[r], a) * b` in FP32 accumulation.
    public static func encodeRank1AddF16(
        _ enc: any MTLComputeCommandEncoder,
        hal: QWHal,
        x: QWTensorValue,
        a: QWTensorValue,
        b: QWTensorValue,
        y: QWTensorValue,
        rows: Int,
        inDim: Int,
        outDim: Int,
        xRowStride: Int,
        yRowStride: Int,
        gateInterleaveHeadDim: Int = 0,
        uniformScale: Float = 1.0,
        perRowScales: [Float]? = nil
    ) throws {
        guard rows > 0, inDim > 0, outDim > 0 else {
            throw QWNormError.badShape("rank1AddF16 requires positive rows, inDim, and outDim")
        }
        let minYStride = gateInterleaveHeadDim > 0 ? outDim * 2 : outDim
        guard xRowStride >= inDim, yRowStride >= minYStride else {
            throw QWNormError.badShape("rank1AddF16 row stride smaller than active width")
        }
        if gateInterleaveHeadDim > 0 {
            guard outDim % gateInterleaveHeadDim == 0 else {
                throw QWNormError.badShape("rank1AddF16 outDim must be divisible by gateInterleaveHeadDim")
            }
        }
        guard x.shape.dtype == .f16, y.shape.dtype == .f16,
              a.shape.dtype == .f32, b.shape.dtype == .f32,
              a.shape.elementCount == inDim, b.shape.elementCount == outDim,
              x.shape.elementCount >= rows * xRowStride,
              y.shape.elementCount >= rows * yRowStride else {
            throw QWNormError.badShape("rank1AddF16 tensor dtype or shape mismatch")
        }

        let usePerRow: Bool
        if let scales = perRowScales {
            guard scales.count == rows else {
                throw QWNormError.badShape("rank1AddF16 perRowScales count \(scales.count) != rows \(rows)")
            }
            if scales.allSatisfy({ $0 == 0 }) { return }
            guard scales.count <= 1024 else {
                throw QWNormError.badShape("rank1AddF16 perRowScales exceeds 1024 inline limit")
            }
            usePerRow = true
        } else {
            if uniformScale == 0 { return }
            usePerRow = false
        }

        let pso = try hal.pipeline("qwg_rank1_add_f16")
        var params = QWRank1MetalParams(
            inDim: UInt32(inDim),
            outDim: UInt32(outDim),
            xRowStride: UInt32(xRowStride),
            yRowStride: UInt32(yRowStride),
            gateInterleaveHeadDim: UInt32(gateInterleaveHeadDim),
            uniformScale: uniformScale,
            usePerRowScales: usePerRow ? 1 : 0
        )
        enc.setComputePipelineState(pso)
        x.bind(enc, index: 0)
        a.bind(enc, index: 1)
        b.bind(enc, index: 2)
        y.bind(enc, index: 3)
        if usePerRow, let scales = perRowScales {
            scales.withUnsafeBytes { raw in
                enc.setBytes(raw.baseAddress!, length: raw.count, index: 4)
            }
        } else {
            var zero: Float = 0
            enc.setBytes(&zero, length: MemoryLayout<Float>.stride, index: 4)
        }
        enc.setBytes(&params, length: MemoryLayout<QWRank1MetalParams>.stride, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }
}
