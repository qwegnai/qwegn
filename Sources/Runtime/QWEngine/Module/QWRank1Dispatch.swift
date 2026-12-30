// QWRank1Dispatch.swift — Inline rank-1 adapter dispatch and cache-salt helpers.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWNorm
import QWQuant

extension QWEngineDriver {
    var hasRank1Adapters: Bool {
        layersW.contains { $0.attn?.oRank1 != nil || $0.attn?.gateRank1 != nil }
    }

    public var rank1AdapterProvenance: QWRank1AdapterProvenance? {
        standardState?.pack?.rank1AdapterProvenance
    }

    func resolvedRank1AdapterScale(for request: QWGenerationRequest) -> Float {
        guard hasRank1Adapters else { return 0.0 }
        if let explicit = request.rank1AdapterScale {
            return explicit
        }
        if let envStr = ProcessInfo.processInfo.environment["QW_ADAPTER_SCALE"],
           let envVal = Float(envStr.trimmingCharacters(in: .whitespacesAndNewlines)) {
            return envVal
        }
        return 0.0
    }

    func effectiveCacheSalt(base: String?, rank1Scale: Float) -> String? {
        guard hasRank1Adapters else { return base }
        let tag = rank1Scale == 0 ? "r1:0" : String(format: "r1:%.4g", rank1Scale)
        if let trimmed = base?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty {
            return "\(trimmed)|\(tag)"
        }
        return tag
    }

    func encodeAttnGateRank1IfNeeded(
        _ enc: any MTLComputeCommandEncoder,
        attn: AttnW,
        x: QWTensorValue,
        y: QWTensorValue,
        rows: Int,
        yRowStride: Int,
        uniformScale: Float = 0,
        perRowScales: [Float]? = nil,
        emitBarrier: Bool = false
    ) throws {
        guard let r1 = attn.gateRank1 else { return }
        let mult = r1.alphaOverRank
        let scaledRows = perRowScales?.map { $0 * mult }
        let scaledUniform = uniformScale * mult
        if let scaledRows {
            if scaledRows.allSatisfy({ $0 == 0 }) { return }
        } else if scaledUniform == 0 {
            return
        }
        if emitBarrier { enc.memoryBarrier(scope: .buffers) }
        try QWNorm.encodeRank1AddF16(
            enc, hal: hal, x: x, a: r1.a, b: r1.b, y: y,
            rows: rows, inDim: r1.inDim, outDim: r1.outDim,
            xRowStride: r1.inDim, yRowStride: yRowStride,
            gateInterleaveHeadDim: geometry.headDim,
            uniformScale: scaledUniform,
            perRowScales: scaledRows
        )
        if emitBarrier { enc.memoryBarrier(scope: .buffers) }
    }

    func encodeAttnORank1IfNeeded(
        _ enc: any MTLComputeCommandEncoder,
        attn: AttnW,
        x: QWTensorValue,
        y: QWTensorValue,
        rows: Int,
        uniformScale: Float = 0,
        perRowScales: [Float]? = nil,
        emitBarrier: Bool = false
    ) throws {
        guard let r1 = attn.oRank1 else { return }
        let mult = r1.alphaOverRank
        let scaledRows = perRowScales?.map { $0 * mult }
        let scaledUniform = uniformScale * mult
        if let scaledRows {
            if scaledRows.allSatisfy({ $0 == 0 }) { return }
        } else if scaledUniform == 0 {
            return
        }
        if emitBarrier { enc.memoryBarrier(scope: .buffers) }
        try QWNorm.encodeRank1AddF16(
            enc, hal: hal, x: x, a: r1.a, b: r1.b, y: y,
            rows: rows, inDim: r1.inDim, outDim: r1.outDim,
            xRowStride: r1.inDim, yRowStride: r1.outDim,
            gateInterleaveHeadDim: 0,
            uniformScale: scaledUniform,
            perRowScales: scaledRows
        )
        if emitBarrier { enc.memoryBarrier(scope: .buffers) }
    }
}
