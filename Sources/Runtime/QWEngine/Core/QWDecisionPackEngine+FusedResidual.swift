// QWDecisionPackEngine+FusedResidual.swift — Fused FP32 residual + RMSNorm + FWHT-32 & dense SwiGLU NAX helpers.

import Foundation
import Metal
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWNorm
import QWRope

extension QWDecisionPackEngine {
    var rmsNormEps: Float {
        descriptor.normKind?.eps ?? descriptor.rmsEps
    }

    var rmsNormUnitOffset: Bool {
        if case .rmsNorm(_, let u) = descriptor.normKind { return u }
        return descriptor.usesPlusOneRMSNorm
    }

    /// True when the backbone uses pre-norm RMSNorm with aligned hidden width eligible for fused FP32 residual+norm.
    var supportsFusedRMSResidualStream: Bool {
        if case .layerNorm = descriptor.normKind { return false }
        guard descriptor.hidden >= 32, descriptor.hidden % 32 == 0 else { return false }
        return weights.layers.allSatisfy { layer in
            layer.postBlockNorm == nil && layer.postFFNNorm == nil
                && layer.preBlockNorm != nil && layer.preFFNNorm != nil
        }
    }

    /// True when a layer's pre-block RMSNorm can fuse FWHT-32 rotation directly into its FP16 output.
    func preBlockFusesFwht(_ layer: QWDecisionLoadedLayer) -> Bool {
        guard hal.weightBasis.rotatesActivations else { return false }
        switch layer.op {
        case .conv(let cw):
            return cw.inProj?.needsRotation ?? false
        case .attn(let aw):
            guard aw.gateProj == nil else { return false }
            return aw.qProj.needsRotation || aw.kProj.needsRotation || aw.vProj.needsRotation
        }
    }

    /// True when a layer's FFN `w13` can execute fused quantized NAX/SG gate_up + SwiGLU (+ FWHT-32).
    func canUseFusedDenseSwiGLU(w13: QWLinearWeight, w2: QWLinearWeight, ffnDim: Int) -> Bool {
        guard case .quant(let view) = w13 else { return false }
        guard hal.caps.supportsSimdgroupMMA,
              view.k % 64 == 0,
              ffnDim % 32 == 0,
              w2.needsRotation == hal.weightBasis.rotatesActivations else {
            return false
        }
        return QWGemm.supportsDenseSwiGLUNax(view, useNAX: hal.caps.isMetal4TensorCapable)
    }

    /// True when a layer's BF16 `w13` can execute fused BF16 NAX gate_up + SwiGLU without an intermediate `ffnGuTile16`.
    func canUseFusedBF16SwiGLU(w13: QWLinearWeight, w2: QWLinearWeight, ffnDim: Int, rows: Int) -> Bool {
        guard case .bf16(let bank) = w13 else { return false }
        return hal.caps.isMetal4TensorCapable
            && rows >= 9
            && ffnDim > 0
            && bank.k % 32 == 0
            && bank.n == 2 * ffnDim
            && (bank.weights.offset & 7) == 0
            && !(w2.needsRotation && hal.weightBasis.rotatesActivations)
    }

    /// Reads FP32 `residual32`, applies RMSNorm (+ optional FWHT-32), and writes FP16 `out16`.
    func encodeFusedPreNormFromResidual(
        _ enc: any MTLComputeCommandEncoder,
        residual32: QWTensorValue,
        norm: QWDecisionNormTensor,
        out16: QWTensorValue,
        rows: Int,
        applyFwht32: Bool
    ) throws {
        try QWNorm.encodeDecisionRMSNormResidualF32(
            enc, hal: hal, branch: nil, gamma: norm.weight, out: out16, residual32: residual32,
            rows: rows, hidden: descriptor.hidden,
            eps: rmsNormEps, hasUnitOffset: rmsNormUnitOffset, applyFwht32: applyFwht32
        )
        enc.memoryBarrier(scope: .buffers)
    }

    /// Projects `in16` via `w` (+ optional `bias`), adds into FP32 `residual32`, and optionally fuses `nextNorm` (+ FWHT-32) into `nextOut16`.
    func encodeFusedOutResidual(
        _ enc: any MTLComputeCommandEncoder,
        w: QWLinearWeight,
        bias: QWTensorValue?,
        in16: QWTensorValue,
        residual32: QWTensorValue,
        branch16: QWTensorValue,
        scratch32: QWTensorValue,
        rows: Int,
        nextNorm: QWDecisionNormTensor?,
        nextOut16: QWTensorValue?,
        applyFwht32: Bool,
        castToX16: QWTensorValue? = nil
    ) throws {
        let hidden = descriptor.hidden
        let count = rows * hidden
        let fusedNorm = (nextNorm != nil && nextOut16 != nil)

        if bias == nil, case .bf16(let bank) = w {
            try QWGemmFP.encodeBF16(
                enc, hal: hal, weight: bank,
                x: QWFPBufferSlice(in16), y: QWFPBufferSlice(residual32),
                m: rows, inDtype: .f16, outDtype: .f32, addResidual: true
            )
            enc.memoryBarrier(scope: .buffers)
            if let nextNorm, let nextOut16 {
                try QWNorm.encodeDecisionRMSNormResidualF32(
                    enc, hal: hal, branch: nil, gamma: nextNorm.weight, out: nextOut16, residual32: residual32,
                    rows: rows, hidden: hidden,
                    eps: rmsNormEps, hasUnitOffset: rmsNormUnitOffset, applyFwht32: applyFwht32
                )
            } else if let castToX16 {
                try QWGemm.encodeCast(enc, hal: hal, x32: residual32, y16: castToX16, count: count)
            }
            enc.memoryBarrier(scope: .buffers)
            return
        }

        let branchTensor: QWTensorValue
        if let bias {
            let b16 = branch16.slice(byteOffset: 0, count: count, dtype: .f16)
            try encodeLinear(enc, w: w, x16: in16, y16: b16, scratch32: scratch32, rows: rows)
            enc.memoryBarrier(scope: .buffers)
            try addBiasIfAligned(enc, x16: b16, bias: bias, rows: rows, cols: hidden)
            enc.memoryBarrier(scope: .buffers)
            if fusedNorm {
                branchTensor = b16
            } else {
                let b32 = scratch32.slice(byteOffset: 0, count: count, dtype: .f32)
                try QWGemm.encodeCastF16ToF32(enc, hal: hal, x16: b16, y32: b32, count: count)
                enc.memoryBarrier(scope: .buffers)
                branchTensor = b32
            }
        } else {
            let b32 = scratch32.slice(byteOffset: 0, count: count, dtype: .f32)
            try encodeLinearF32(enc, w: w, x16: in16, y32: b32, rows: rows)
            enc.memoryBarrier(scope: .buffers)
            branchTensor = b32
        }

        if let nextNorm, let nextOut16 {
            try QWNorm.encodeDecisionRMSNormResidualF32(
                enc, hal: hal, branch: branchTensor, gamma: nextNorm.weight, out: nextOut16, residual32: residual32,
                rows: rows, hidden: hidden,
                eps: rmsNormEps, hasUnitOffset: rmsNormUnitOffset, applyFwht32: applyFwht32
            )
            enc.memoryBarrier(scope: .buffers)
        } else {
            try QWNorm.encodeAddResidualF32(enc, hal: hal, residual: residual32, branch: branchTensor, count: count)
            enc.memoryBarrier(scope: .buffers)
            if let castToX16 {
                try QWGemm.encodeCast(enc, hal: hal, x32: residual32, y16: castToX16, count: count)
                enc.memoryBarrier(scope: .buffers)
            }
        }
    }

    /// Computes look-ahead next norm/output target after FFN `w2` inside a fused residual CB.
    func fusedPostFFNTarget(
        layerIndex: Int,
        cbEndLayer: Int,
        normedSlice: QWTensorValue,
        x16Slice: QWTensorValue
    ) -> (nextNorm: QWDecisionNormTensor?, nextOut16: QWTensorValue?, applyFwht32: Bool, castToX16: QWTensorValue?, didFinalNorm: Bool) {
        if layerIndex + 1 < cbEndLayer {
            let nextLayer = weights.layers[layerIndex + 1]
            return (nextLayer.preBlockNorm, normedSlice, preBlockFusesFwht(nextLayer), nil, false)
        }
        if layerIndex + 1 == weights.layers.count {
            if let fn = weights.finalNorm {
                return (fn, x16Slice, false, nil, true)
            }
            return (nil, nil, false, x16Slice, false)
        }
        return (nil, nil, false, nil, false)
    }

    /// Encodes FFN projection + activation (using fused quantized NAX SwiGLU when eligible) + `w2` residual.
    func encodeFusedFFNBlock(
        _ enc: any MTLComputeCommandEncoder,
        layer: QWDecisionLoadedLayer,
        rows: Int,
        ffnSrc16: QWTensorValue,
        residual32: QWTensorValue,
        branch16: QWTensorValue,
        ffnGu16: QWTensorValue,
        ffnAct16: QWTensorValue,
        scratch32: QWTensorValue,
        nextNorm: QWDecisionNormTensor?,
        nextOut16: QWTensorValue?,
        nextApplyFwht32: Bool,
        castToX16: QWTensorValue?
    ) throws {
        let ffnDim = descriptor.denseIntermediate ?? descriptor.hidden
        let actSlice = ffnAct16.slice(byteOffset: 0, count: rows * ffnDim, dtype: .f16)
        try encodeFFNBody(
            enc, layer: layer, rows: rows, ffnSrc16: ffnSrc16,
            ffnGu16: ffnGu16, actSlice: actSlice, scratch32: scratch32,
            srcAlreadyRotated: true
        )
        enc.memoryBarrier(scope: .buffers)
        try encodeFusedOutResidual(
            enc, w: layer.w2, bias: layer.ffnDownBias, in16: actSlice,
            residual32: residual32, branch16: branch16, scratch32: scratch32, rows: rows,
            nextNorm: nextNorm, nextOut16: nextOut16, applyFwht32: nextApplyFwht32, castToX16: castToX16
        )
    }

    /// Shared FFN gate/up + activation body (fuses quantized dense SwiGLU NAX when eligible).
    func encodeFFNBody(
        _ enc: any MTLComputeCommandEncoder,
        layer: QWDecisionLoadedLayer,
        rows: Int,
        ffnSrc16: QWTensorValue,
        ffnGu16: QWTensorValue,
        actSlice: QWTensorValue,
        scratch32: QWTensorValue,
        srcAlreadyRotated: Bool
    ) throws {
        let hidden = descriptor.hidden
        let ffnDim = descriptor.denseIntermediate ?? descriptor.hidden
        if let w13 = layer.w13 {
            if !srcAlreadyRotated && w13.needsRotation && hal.weightBasis.rotatesActivations {
                try QWGemm.encodeFwht32(enc, hal: hal, x: ffnSrc16, count: rows * hidden)
                enc.memoryBarrier(scope: .buffers)
            }
            if case .quant(let view) = w13, canUseFusedDenseSwiGLU(w13: w13, w2: layer.w2, ffnDim: ffnDim) {
                try QWGemm.encodeDenseSwiGLUNax(
                    enc, hal: hal, weight: view, x16: ffnSrc16, out16: actSlice,
                    rows: rows, intermediate: ffnDim
                )
            } else if case .bf16(let bank) = w13,
                      canUseFusedBF16SwiGLU(w13: w13, w2: layer.w2, ffnDim: ffnDim, rows: rows),
                      (ffnSrc16.offset & 7) == 0 {
                try QWGemmFP.encodeBF16SwiGLUNAX(
                    enc, hal: hal, weight: bank,
                    x: QWFPBufferSlice(ffnSrc16), y: QWFPBufferSlice(actSlice),
                    m: rows, intermediate: ffnDim, inDtype: .f16, outDtype: .f16
                )
            } else {
                let guSlice = ffnGu16.slice(byteOffset: 0, count: rows * 2 * ffnDim, dtype: .f16)
                try encodeLinear(enc, w: w13, x16: ffnSrc16, y16: guSlice, scratch32: scratch32, rows: rows)
                enc.memoryBarrier(scope: .buffers)
                let fuseActRot = layer.w2.needsRotation && hal.weightBasis.rotatesActivations
                try QWGemmFP.encodeSwiGLUSoftcap(
                    enc, hal: hal, gu: QWFPBufferSlice(guSlice), act: QWFPBufferSlice(actSlice),
                    rows: rows, intermediate: ffnDim, gateCap: 0, upCap: 0,
                    inDtype: .f16, outDtype: .f16, rotateFwht32: fuseActRot
                )
            }
        } else if let w1 = layer.w1 {
            if !srcAlreadyRotated && w1.needsRotation && hal.weightBasis.rotatesActivations {
                try QWGemm.encodeFwht32(enc, hal: hal, x: ffnSrc16, count: rows * hidden)
                enc.memoryBarrier(scope: .buffers)
            }
            try encodeLinear(enc, w: w1, x16: ffnSrc16, y16: actSlice, scratch32: scratch32, rows: rows)
            enc.memoryBarrier(scope: .buffers)
            if let upB = layer.ffnUpBias {
                try addBiasIfAligned(enc, x16: actSlice, bias: upB, rows: rows, cols: ffnDim)
                enc.memoryBarrier(scope: .buffers)
            }
            let tanhApprox = (descriptor.activationKind == .geluTanh)
            try encodeGeluF16(enc, x: actSlice, count: rows * ffnDim, tanhApprox: tanhApprox)
        }
    }

    /// Projects Q/K/V, applies optional bias, Q/K RMSNorm, and RoPE (using fused `qkvProj` + `qwg_decision_split_rope_qkv_f16` when eligible).
    func encodeAttentionQKVProjection(
        _ enc: any MTLComputeCommandEncoder,
        aw: QWDecisionAttnLayerWeights,
        blockIn16: QWTensorValue,
        bufs: DecisionBackboneBuffers,
        items: [PreparedDecisionSeq],
        seqOffsets: [Int],
        posTensor: QWTensorValue?,
        rt: QWDecisionScratchArena.RopeTableEntry?,
        rows: Int
    ) throws -> (qActive: QWTensorValue, kActive: QWTensorValue) {
        let qHeads = descriptor.qHeads
        let kvHeads = descriptor.kvHeads
        let headDim = descriptor.headDim
        let qDim = qHeads * headDim
        let kvDim = kvHeads * headDim
        let qScale = descriptor.queryPosScaling

        if let qkvProj = aw.qkvProj,
           QWRopeApply.supportsDecisionSplitRopeQKV(headDim: headDim, rotaryDims: rt?.rotaryDims) {
            let qkvSlice = bufs.qkvTile16.slice(byteOffset: 0, count: rows * (qDim + 2 * kvDim), dtype: .f16)
            try encodeLinear(enc, w: qkvProj, x16: blockIn16, y16: qkvSlice, scratch32: bufs.scratchTile32, rows: rows)
            enc.memoryBarrier(scope: .buffers)
            let qOut = bufs.qRotTile16.slice(byteOffset: 0, count: rows * qDim, dtype: .f16)
            let kOut = bufs.kRot16.slice(byteOffset: 0, count: rows * kvDim, dtype: .f16)
            let vOut = bufs.vBuf16.slice(byteOffset: 0, count: rows * kvDim, dtype: .f16)
            try QWRopeApply.encodeDecisionSplitRopeQKV(
                enc, hal: hal, qkvIn: qkvSlice, qOut: qOut, kOut: kOut, vOut: vOut,
                qkvBias: aw.qkvBias, qNorm: aw.qNorm, kNorm: aw.kNorm,
                table: rt?.table, tableRows: rt?.rows ?? 0,
                posIds: posTensor, posOffset: 0,
                seqLen: rows, qHeads: qHeads, kvHeads: kvHeads, headDim: headDim,
                rotaryDims: rt?.rotaryDims ?? 0, zeroTail: rt?.zeroTailArg ?? false,
                eps: descriptor.rmsEps, unitOffset: 0,
                llama4Beta: qScale?.beta ?? 0,
                llama4OrigMaxPos: qScale?.originalMaxPosition ?? 0
            )
            enc.memoryBarrier(scope: .buffers)
            return (qOut, kOut)
        }

        return try encodeUnfusedAttentionQKVProjection(
            enc, aw: aw, blockIn16: blockIn16, bufs: bufs,
            items: items, seqOffsets: seqOffsets, posTensor: posTensor, rt: rt, rows: rows
        )
    }

    private func encodeUnfusedAttentionQKVProjection(
        _ enc: any MTLComputeCommandEncoder,
        aw: QWDecisionAttnLayerWeights,
        blockIn16: QWTensorValue,
        bufs: DecisionBackboneBuffers,
        items: [PreparedDecisionSeq],
        seqOffsets: [Int],
        posTensor: QWTensorValue?,
        rt: QWDecisionScratchArena.RopeTableEntry?,
        rows: Int
    ) throws -> (qActive: QWTensorValue, kActive: QWTensorValue) {
        let qHeads = descriptor.qHeads
        let kvHeads = descriptor.kvHeads
        let headDim = descriptor.headDim
        let qDim = qHeads * headDim
        let kvDim = kvHeads * headDim
        let qScale = descriptor.queryPosScaling
        let kRawDst = (rt != nil) ? bufs.kTile16 : bufs.kRot16
        try encodeLinear(enc, w: aw.qProj, x16: blockIn16, y16: bufs.qTile16, scratch32: bufs.scratchTile32, rows: rows)
        try encodeLinear(enc, w: aw.kProj, x16: blockIn16, y16: kRawDst, scratch32: bufs.scratchTile32, rows: rows)
        try encodeLinear(enc, w: aw.vProj, x16: blockIn16, y16: bufs.vBuf16, scratch32: bufs.scratchTile32, rows: rows)
        enc.memoryBarrier(scope: .buffers)
        if let qb = aw.qBias { try addBiasIfAligned(enc, x16: bufs.qTile16, bias: qb, rows: rows, cols: qDim) }
        if let kb = aw.kBias { try addBiasIfAligned(enc, x16: kRawDst, bias: kb, rows: rows, cols: kvDim) }
        if let vb = aw.vBias { try addBiasIfAligned(enc, x16: bufs.vBuf16, bias: vb, rows: rows, cols: kvDim) }
        if aw.qBias != nil || aw.kBias != nil || aw.vBias != nil { enc.memoryBarrier(scope: .buffers) }
        if let qN = aw.qNorm {
            try QWNorm.encodeArbitraryRMSNorm(
                enc, hal: hal, x: bufs.qTile16, gamma: qN, out: bufs.qTile16,
                rows: rows * qHeads, hidden: headDim, eps: descriptor.rmsEps, hasUnitOffset: false
            )
        }
        if let kN = aw.kNorm {
            try QWNorm.encodeArbitraryRMSNorm(
                enc, hal: hal, x: kRawDst, gamma: kN, out: kRawDst,
                rows: rows * kvHeads, hidden: headDim, eps: descriptor.rmsEps, hasUnitOffset: false
            )
        }
        if aw.qNorm != nil || aw.kNorm != nil { enc.memoryBarrier(scope: .buffers) }
        if let rt {
            if let posTensor {
                try QWRopeApply.encodeIndexed(
                    enc, hal: hal, x: bufs.qTile16, out: bufs.qRotTile16,
                    table: rt.table, tableRows: rt.rows, posIds: posTensor,
                    seqLen: rows, numHeads: qHeads, headDim: headDim, rotaryDims: rt.rotaryDims,
                    zeroTail: rt.zeroTailArg, llama4Beta: qScale?.beta ?? 0,
                    llama4OrigMaxPos: qScale?.originalMaxPosition ?? 0
                )
                try QWRopeApply.encodeIndexed(
                    enc, hal: hal, x: kRawDst, out: bufs.kRot16,
                    table: rt.table, tableRows: rt.rows, posIds: posTensor,
                    seqLen: rows, numHeads: kvHeads, headDim: headDim, rotaryDims: rt.rotaryDims,
                    zeroTail: rt.zeroTailArg
                )
            } else {
                for (idx, item) in items.enumerated() {
                    let sLen = item.tokens.count
                    let off = seqOffsets[idx]
                    let rtSlice = rt.table.slice(byteOffset: 0, count: sLen * rt.rotaryDims, dtype: .f32)
                    try QWRopeApply.encodeZeroTail(
                        enc, hal: hal,
                        x: bufs.qTile16.slice(byteOffset: off * qDim * 2, count: sLen * qDim, dtype: .f16),
                        out: bufs.qRotTile16.slice(byteOffset: off * qDim * 2, count: sLen * qDim, dtype: .f16),
                        table: rtSlice, seqLen: sLen, numHeads: qHeads, headDim: headDim,
                        rotaryDims: rt.rotaryDims, posOffset: 0, zeroTail: rt.zeroTailArg
                    )
                    try QWRopeApply.encodeZeroTail(
                        enc, hal: hal,
                        x: kRawDst.slice(byteOffset: off * kvDim * 2, count: sLen * kvDim, dtype: .f16),
                        out: bufs.kRot16.slice(byteOffset: off * kvDim * 2, count: sLen * kvDim, dtype: .f16),
                        table: rtSlice, seqLen: sLen, numHeads: kvHeads, headDim: headDim,
                        rotaryDims: rt.rotaryDims, posOffset: 0, zeroTail: rt.zeroTailArg
                    )
                }
            }
            enc.memoryBarrier(scope: .buffers)
        }
        return ((rt != nil) ? bufs.qRotTile16 : bufs.qTile16, (rt != nil) ? bufs.kRot16 : kRawDst)
    }
}
