// QWShortConvLayerKernel.swift — Stateful LFM2/LFM3 ShortConv mixer layer kernels.

import Foundation
import Metal
import QWAlloc
import QWCore
import QWGDN
import QWGEMM
import QWHAL

/// Dense layer whose token mixer is a causal (optionally gated) 1D depthwise ShortConv.
final class ShortConvLayerKernel: DenseLayerKernel, QWLayerKernel, @unchecked Sendable {
    static let key = QWEnginePlan.LayerKernelKey(attention: .shortConv, mlp: .dense, ple: false)
    static func make() -> any QWLayerKernel { ShortConvLayerKernel() }

    override func encodeAttention(_ context: QWLayerDecodeContext) throws {
        let driver = context.driver
        let sc = driver.sc
        let H = driver.geometry.hidden
        guard let w = context.weights.shortConv,
              let convOp = driver.shortConvOp else {
            throw QWEngineDriverError.state("ShortConv decode missing weights or operator")
        }
        let scIdx = driver.shortConvIndexMap[context.layer]
        guard scIdx >= 0, scIdx < context.session.shortConvRing.count else {
            throw QWEngineDriverError.state("ShortConv decode missing session ring state")
        }
        let ring = context.session.shortConvRing[scIdx]
        driver.profileStage("attn.shortconv")
        let enc = driver.activeEnc ?? context.enc
        let convIn = driver.prefixRows(sc.shortConvIn16, rows: 1, cols: w.inProj.n, dt: .f16)
        let convOut = driver.prefixRows(sc.shortConvOut16, rows: 1, cols: H, dt: .f16)
        try driver.gemvH16T4(enc, n: w.inProj.n, k: H, x: sc.ln1, gs: sc.gs, wQ4: w.inProj, y16: convIn)
        if w.isGated {
            try convOp.encodeGatedCausal(
                enc, bcx: convIn, weight: w.convW, bias: w.convB,
                stateIn: ring, out: convOut, stateOut: ring,
                seqLen: 1, channels: H, kernelSize: w.kernelSize)
        } else {
            try convOp.encodeCausal(
                enc, x: convIn, weight: w.convW, bias: w.convB,
                stateIn: ring, out: convOut, stateOut: ring,
                seqLen: 1, channels: H, kernelSize: w.kernelSize)
        }
        if w.outProj.isRotated {
            driver.encodeFwht32Fast(enc, x: convOut)
        }
        try driver.gemvH16T4(enc, n: H, k: H, x: convOut, gs: sc.gs, wQ4: w.outProj, y16: sc.o16)
    }

    override func encodeAttentionPrefill(_ context: QWLayerPrefillContext) throws {
        let driver = context.driver
        let psc = driver.psc
        let H = driver.geometry.hidden
        let T = context.rows
        guard let w = context.weights.shortConv,
              let convOp = driver.shortConvOp else {
            throw QWEngineDriverError.state("ShortConv prefill missing weights or operator")
        }
        let scIdx = driver.shortConvIndexMap[context.layer]
        guard scIdx >= 0, scIdx < context.session.shortConvRing.count else {
            throw QWEngineDriverError.state("ShortConv prefill missing session ring state")
        }
        let ring = context.session.shortConvRing[scIdx]
        driver.profileStage("attn.shortconv")
        let enc = driver.activeEnc ?? context.enc
        let convIn = driver.prefixRows(psc.shortConvIn16, rows: T, cols: w.inProj.n, dt: .f16)
        let convOut = driver.prefixRows(psc.shortConvOut16, rows: T, cols: H, dt: .f16)
        try driver.gemmBatchedH16(
            enc, m: T, n: w.inProj.n, k: H,
            x: driver.prefixRows(psc.ln1, rows: T, cols: H, dt: .f16),
            wQ4: w.inProj, y16: convIn)
        if w.isGated {
            try convOp.encodeGatedCausal(
                enc, bcx: convIn, weight: w.convW, bias: w.convB,
                stateIn: ring, out: convOut, stateOut: ring,
                seqLen: T, channels: H, kernelSize: w.kernelSize)
        } else {
            try convOp.encodeCausal(
                enc, x: convIn, weight: w.convW, bias: w.convB,
                stateIn: ring, out: convOut, stateOut: ring,
                seqLen: T, channels: H, kernelSize: w.kernelSize)
        }
        if w.outProj.isRotated {
            driver.encodeFwht32Fast(enc, x: convOut)
        }
        let o32Out: QWTensorValue? = (context.isIsolatedLayerVisit && psc.o32 != nil)
            ? driver.prefixRows(psc.o32!, rows: T, cols: H, dt: .f32) : nil
        try driver.gemmBatchedH16(
            enc, m: T, n: H, k: H, x: convOut, wQ4: w.outProj,
            y16: driver.prefixRows(psc.o16, rows: T, cols: H, dt: .f16),
            y32Out: o32Out)
    }

    static func encodeAttentionBatch(
        driver: QWEngineDriver,
        enc: any MTLComputeCommandEncoder,
        sessions: [QWEngineSession],
        layer l: Int,
        weights lw: QWEngineDriver.LayerW
    ) throws {
        let B = sessions.count
        let psc = driver.psc
        let H = driver.geometry.hidden
        guard let w = lw.shortConv,
              let convOp = driver.shortConvOp else {
            throw QWEngineDriverError.state("ShortConv batch missing weights or operator")
        }
        let scIdx = driver.shortConvIndexMap[l]
        let batchMLP = try driver.sharedBatchMLP()
        enc.useResource(batchMLP.downRows.region.buffer, usage: [.read, .write])
        enc.useResource(batchMLP.sums.region.buffer, usage: [.read, .write])
        let activeConvIn = driver.prefixRows(psc.shortConvIn16, rows: B, cols: w.inProj.n, dt: .f16)
        let activeConvOut = driver.prefixRows(psc.shortConvOut16, rows: B, cols: H, dt: .f16)
        try batchMLP.encodeProjection(
            enc, input: driver.prefixRows(psc.ln1, rows: B, cols: H, dt: .f16),
            weight: w.inProj, output: activeConvIn, activeRows: B)
        enc.memoryBarrier(scope: .buffers)
        for b in 0..<B {
            let sess = sessions[b]
            guard scIdx >= 0, scIdx < sess.shortConvRing.count else {
                throw QWEngineDriverError.state("ShortConv batch missing session ring state")
            }
            let ring = sess.shortConvRing[scIdx]
            let inRow = driver.stridedRow(psc.shortConvIn16, row: b, cols: w.inProj.n, dt: .f16)
            let outRow = driver.stridedRow(psc.shortConvOut16, row: b, cols: H, dt: .f16)
            if w.isGated {
                try convOp.encodeGatedCausal(
                    enc, bcx: inRow, weight: w.convW, bias: w.convB,
                    stateIn: ring, out: outRow, stateOut: ring,
                    seqLen: 1, channels: H, kernelSize: w.kernelSize)
            } else {
                try convOp.encodeCausal(
                    enc, x: inRow, weight: w.convW, bias: w.convB,
                    stateIn: ring, out: outRow, stateOut: ring,
                    seqLen: 1, channels: H, kernelSize: w.kernelSize)
            }
        }
        enc.memoryBarrier(scope: .buffers)
        if w.outProj.isRotated {
            driver.encodeFwht32Fast(enc, x: activeConvOut)
            enc.memoryBarrier(scope: .buffers)
        }
        try batchMLP.encodeProjection(
            enc, input: activeConvOut, weight: w.outProj,
            output: driver.prefixRows(psc.o16, rows: B, cols: H, dt: .f16), activeRows: B)
        enc.memoryBarrier(scope: .buffers)
    }
}

/// Sparse-MoE layer with a ShortConv token mixer and routed experts.
final class ShortConvMoELayerKernel: DenseLayerKernel, QWLayerKernel, @unchecked Sendable {
    static let key = QWEnginePlan.LayerKernelKey(attention: .shortConv, mlp: .moe, ple: false)
    static func make() -> any QWLayerKernel { ShortConvMoELayerKernel() }

    private let attention = ShortConvLayerKernel()
    private let moeMLP = MoELayerKernel()

    override func encodeAttention(_ context: QWLayerDecodeContext) throws {
        try attention.encodeAttention(context)
    }

    override func encodeAttentionPrefill(_ context: QWLayerPrefillContext) throws {
        try attention.encodeAttentionPrefill(context)
    }

    override func encodeMLP(_ context: QWLayerDecodeContext) throws {
        try moeMLP.encodeMLP(context)
    }

    override func encodeMLPPrefill(_ context: QWLayerPrefillContext) throws {
        try moeMLP.encodeMLPPrefill(context)
    }
}
