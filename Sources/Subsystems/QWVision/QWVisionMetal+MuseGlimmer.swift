// QWVisionMetal+MuseGlimmer.swift — Metal FP16/NAX packing & execution for Muse-Glimmer ViT-G/14.
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

extension QWVisionMetalBackend {
    struct MuseGlimmerBlockTensors: Sendable {
        let norm1G: QWTensorValue, norm1B: QWTensorValue
        let norm2G: QWTensorValue, norm2B: QWTensorValue
        let qkvW: QWTensorValue, qkvB: QWTensorValue
        let projW: QWTensorValue, projB: QWTensorValue
        let fc1W: QWTensorValue, fc1B: QWTensorValue
        let fc2W: QWTensorValue, fc2B: QWTensorValue
    }

    struct MuseGlimmerMetalWeights: @unchecked Sendable {
        let buffer: any MTLBuffer
        let patchEmbW: QWTensorValue
        let posEmbTable: [Float]
        let posSide: Int
        let lnPreG: QWTensorValue, lnPreB: QWTensorValue
        let lnPostG: QWTensorValue, lnPostB: QWTensorValue
        let layers: [MuseGlimmerBlockTensors]
        let adapterFc1W: QWTensorValue
        let adapterFc2W: QWTensorValue
        let projectionW: QWTensorValue
        let unitGamma: QWTensorValue
        let invFreq: QWTensorValue
        let adapterHidden: Int
        let patchInputChannels: Int
        let outDim: Int
    }

    static func packMuseGlimmer(
        _ w: QWMuseGlimmerVisionWeights, device: any MTLDevice
    ) throws -> MuseGlimmerMetalWeights {
        let c = w.config
        let d = c.dim, mlp = c.mlpInner, outD = c.outDim
        let adapterH = w.adapterHidden, merged = c.merged, pc = w.patchInputChannels
        let invFreqs = QWMuseGlimmerVisionRef.buildInvFreqs2D(headDim: c.headDim, ropeTheta: c.ropeTheta)
        var bytes = qwAlignUp(d * pc * 2) + qwAlignUp(d * 2) * 4
        bytes += qwAlignUp(adapterH * merged * 2) + qwAlignUp(adapterH * adapterH * 2)
        bytes += qwAlignUp(outD * adapterH * 2) + qwAlignUp(outD * 2) + qwAlignUp(invFreqs.count * 4)
        bytes += w.layers.count * (
            qwAlignUp(d * 2) * 4 + qwAlignUp(3 * d * d * 2) + qwAlignUp(3 * d * 2)
            + qwAlignUp(d * d * 2) + qwAlignUp(d * 2)
            + qwAlignUp(mlp * d * 2) + qwAlignUp(mlp * 2)
            + qwAlignUp(d * mlp * 2) + qwAlignUp(d * 2)
        )
        guard let buf = device.makeBuffer(length: max(256, bytes), options: .storageModeShared) else {
            throw QWHalError.noDevice
        }
        let sub = QWSubAllocator(region: QWMRegion(buffer: buf, base: 0, length: buf.length))
        let patchEmbWT = try uploadF16(w.patchEmbW, expectedCount: d * pc, sub: sub)
        let lnPreGT = try uploadF16(w.lnPreW, expectedCount: d, sub: sub)
        let lnPreBT = try uploadF16(w.lnPreB, expectedCount: d, sub: sub)
        let lnPostGT = try uploadF16(w.lnPostW, expectedCount: d, sub: sub)
        let lnPostBT = try uploadF16(w.lnPostB, expectedCount: d, sub: sub)
        let layers = try w.layers.map { blk in
            MuseGlimmerBlockTensors(
                norm1G: try uploadF16(blk.norm1W, expectedCount: d, sub: sub),
                norm1B: try uploadF16(blk.norm1B, expectedCount: d, sub: sub),
                norm2G: try uploadF16(blk.norm2W, expectedCount: d, sub: sub),
                norm2B: try uploadF16(blk.norm2B, expectedCount: d, sub: sub),
                qkvW: try uploadF16(concatF32(blk.qW, blk.kW, blk.vW), expectedCount: 3 * d * d, sub: sub),
                qkvB: try uploadF16(concatF32(blk.qB, blk.kB, blk.vB), expectedCount: 3 * d, sub: sub),
                projW: try uploadF16(blk.projW, expectedCount: d * d, sub: sub),
                projB: try uploadF16(blk.projB, expectedCount: d, sub: sub),
                fc1W: try uploadF16(blk.fc1W, expectedCount: mlp * d, sub: sub),
                fc1B: try uploadF16(blk.fc1B, expectedCount: mlp, sub: sub),
                fc2W: try uploadF16(blk.fc2W, expectedCount: d * mlp, sub: sub),
                fc2B: try uploadF16(blk.fc2B, expectedCount: d, sub: sub)
            )
        }
        let adapterFc1WT = try uploadF16(w.adapterFc1W, expectedCount: adapterH * merged, sub: sub)
        let adapterFc2WT = try uploadF16(w.adapterFc2W, expectedCount: adapterH * adapterH, sub: sub)
        let projectionWT = try uploadF16(w.projectionW, expectedCount: outD * adapterH, sub: sub)
        let unitGammaT = try uploadF16([Float](repeating: 1.0, count: outD), expectedCount: outD, sub: sub)
        let invFreqT = try sub.allocate(QWTensorShape([invFreqs.count], .f32))
        writePODArray(invFreqs, into: invFreqT)
        return MuseGlimmerMetalWeights(
            buffer: buf, patchEmbW: patchEmbWT, posEmbTable: w.posEmbTable, posSide: max(1, c.posSide),
            lnPreG: lnPreGT, lnPreB: lnPreBT, lnPostG: lnPostGT, lnPostB: lnPostBT, layers: layers,
            adapterFc1W: adapterFc1WT, adapterFc2W: adapterFc2WT, projectionW: projectionWT,
            unitGamma: unitGammaT, invFreq: invFreqT,
            adapterHidden: adapterH, patchInputChannels: pc, outDim: outD
        )
    }

    private static func buildMuseGlimmerGather4(
        t: Int, height: Int, width: Int, merge: Int, winSlotOfRaster: [Int32]
    ) -> [Int32] {
        let mH = height / merge, mW = width / merge, perFrame = height * width
        var out: [Int32] = []
        out.reserveCapacity(t * mH * mW * merge * merge)
        for f in 0..<t {
            for br in 0..<mH {
                for bc in 0..<mW {
                    for sr in 0..<merge {
                        for sc in 0..<merge {
                            let r = br * merge + sr, col = bc * merge + sc
                            out.append(winSlotOfRaster[f * perFrame + r * width + col])
                        }
                    }
                }
            }
        }
        return out
    }

    private static func maxSegLen(of cu: [Int32]) -> Int {
        var best = 0
        for i in 0..<max(0, cu.count - 1) { best = max(best, Int(cu[i + 1] - cu[i])) }
        return best
    }

    func runMuseGlimmerLocked(
        hal: QWHal, pipelines: Pipelines, w: MuseGlimmerMetalWeights,
        patches: [Float], grid: QWVisionGridPlan, posIds: [Int32]
    ) throws -> [Float] {
        let c = config
        let d = c.dim, mlp = c.mlpInner, nPatch = grid.nPatch
        let gt = max(1, grid.thw.t), gh = max(1, grid.thw.h), gw = max(1, grid.thw.w)
        let merge = max(1, c.merge), nToken = max(1, nPatch / (merge * merge))
        let pc = w.patchInputChannels, adapterH = w.adapterHidden, outD = w.outDim
        var normIn = patches
        if patches.count == nPatch * (pc / 2) && pc % 2 == 0 {
            let half = pc / 2
            normIn = [Float](repeating: 0, count: nPatch * pc)
            for p in 0..<nPatch {
                for i in 0..<half {
                    let v = patches[p * half + i]
                    normIn[p * pc + i] = v
                    normIn[p * pc + half + i] = v
                }
            }
        }
        let posEmbRaw = QWMuseGlimmerVisionRef.interpolatePosEmbeds(
            table: w.posEmbTable, posSide: w.posSide, dim: d,
            gridH: gh, gridW: gw, posIds: posIds, useIJOrder: c.useIJPosEncoding)
        let layout = QWMuseGlimmerVisionRef.buildWindowLayout(
            t: gt, gridH: gh, gridW: gw, winSide: max(1, w.posSide), posIds: posIds)
        var patchesWin = [Float](repeating: 0, count: nPatch * pc)
        var posEmbWin = [Float](repeating: 0, count: nPatch * d)
        var shiftedPos = [Int32](repeating: 0, count: nPatch * 2)
        for (slot, srcP) in layout.windowOrder.enumerated() {
            patchesWin.replaceSubrange((slot * pc)..<((slot + 1) * pc), with: normIn[(srcP * pc)..<((srcP + 1) * pc)])
            posEmbWin.replaceSubrange((slot * d)..<((slot + 1) * d), with: posEmbRaw[(srcP * d)..<((srcP + 1) * d)])
            shiftedPos[slot * 2] = posIds[srcP * 2 + 1] + 1
            shiftedPos[slot * 2 + 1] = posIds[srcP * 2] + 1
        }
        let gather = Self.buildMuseGlimmerGather4(
            t: gt, height: gh, width: gw, merge: merge, winSlotOfRaster: layout.winSlotOfRaster)
        let workACount = max(nPatch * max(3 * d, mlp), max(nToken * c.merged, nToken * adapterH))
        let total = qwAlignUp(nPatch * pc * 2) + qwAlignUp(nPatch * d * 2) * 4
            + qwAlignUp(shiftedPos.count * 4) + qwAlignUp(layout.cuFull.count * 4)
            + qwAlignUp(layout.cuWindow.count * 4) + qwAlignUp(gather.count * 4)
            + qwAlignUp(workACount * 2) + qwAlignUp(nToken * adapterH * 2) + qwAlignUp(nToken * outD * 2)
        let sub = QWSubAllocator(region: try ensureScratchLocked(device: hal.device, totalBytes: total))
        let patchesT = try sub.allocate(QWTensorShape([nPatch * pc], .f16))
        let posEmbT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let posT = try sub.allocate(QWTensorShape([shiftedPos.count], .i32))
        let cuFullT = try sub.allocate(QWTensorShape([layout.cuFull.count], .i32))
        let cuWinT = try sub.allocate(QWTensorShape([layout.cuWindow.count], .i32))
        let gatherT = try sub.allocate(QWTensorShape([gather.count], .i32))
        let sT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let normedT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let attnOutT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let workAT = try sub.allocate(QWTensorShape([workACount], .f16))
        let workBT = try sub.allocate(QWTensorShape([nToken * adapterH], .f16))
        let outT = try sub.allocate(QWTensorShape([nToken * outD], .f16))

        Self.writeF16(patchesWin, into: patchesT)
        Self.writeF16(posEmbWin, into: posEmbT)
        Self.writePODArray(shiftedPos, into: posT)
        Self.writePODArray(layout.cuFull, into: cuFullT)
        Self.writePODArray(layout.cuWindow, into: cuWinT)
        Self.writePODArray(gather, into: gatherT)

        let maxFullLen = Self.maxSegLen(of: layout.cuFull)
        let maxWinLen = Self.maxSegLen(of: layout.cuWindow)
        let scale = Float(1.0 / Double(c.headDim).squareRoot())
        guard let (cb, enc) = hal.begin() else { throw QWHalError.noDevice }
        encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: patchesT, w: w.patchEmbW,
                   bias: nil, residual: posEmbT, y: sT, m: nPatch, n: d, k: pc)
        encodeLayerNorm(enc, pso: pipelines.layernorm, x: sT, gamma: w.lnPreG, beta: w.lnPreB,
                        out: sT, rows: nPatch, dim: d, eps: c.eps)
        for (layerIdx, blk) in w.layers.enumerated() {
            let isFull = QWMuseGlimmerVisionRef.isFullAttentionLayer(layerIdx, config: c)
            let cuT = isFull ? cuFullT : cuWinT
            let numSegs = (isFull ? layout.cuFull.count : layout.cuWindow.count) - 1
            let maxSegLen = isFull ? maxFullLen : maxWinLen
            encodeLayerNorm(enc, pso: pipelines.layernorm, x: sT, gamma: blk.norm1G, beta: blk.norm1B,
                            out: normedT, rows: nPatch, dim: d, eps: c.eps)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: blk.qkvW,
                       bias: blk.qkvB, residual: nil, y: workAT, m: nPatch, n: 3 * d, k: d)
            encodeRoPEEx(enc, pso: pipelines.ropeQkvEx, qkv: workAT, posIds: posT, invFreq: w.invFreq,
                         nPatch: nPatch, heads: c.heads, kvHeads: c.heads, headDim: c.headDim,
                         invFreqCount: max(1, c.headDim / 4), rowOffset: 0, mode: 0)
            encodeFlashAttn(enc, pso: pipelines.flashAttn, psoNax: pipelines.flashAttnNax, qkv: workAT,
                            out: attnOutT, cuSeqlens: cuT, numSegs: numSegs, maxSegLen: maxSegLen,
                            heads: c.heads, kvHeads: c.heads, headDim: c.headDim, dim: d, scale: scale)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: attnOutT, w: blk.projW,
                       bias: blk.projB, residual: sT, y: sT, m: nPatch, n: d, k: d)
            encodeLayerNorm(enc, pso: pipelines.layernorm, x: sT, gamma: blk.norm2G, beta: blk.norm2B,
                            out: normedT, rows: nPatch, dim: d, eps: c.eps)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: blk.fc1W,
                       bias: blk.fc1B, residual: nil, y: workAT, m: nPatch, n: mlp, k: d)
            encodeGelu(enc, pso: pipelines.geluErf, x: workAT, count: nPatch * mlp)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: blk.fc2W,
                       bias: blk.fc2B, residual: sT, y: sT, m: nPatch, n: d, k: mlp)
        }
        encodeLayerNorm(enc, pso: pipelines.layernorm, x: sT, gamma: w.lnPostG, beta: w.lnPostB,
                        out: normedT, rows: nPatch, dim: d, eps: c.eps)
        enc.setComputePipelineState(pipelines.patchMerge)
        normedT.bind(enc, index: 0)
        gatherT.bind(enc, index: 1)
        workAT.bind(enc, index: 2)
        var nTU = UInt32(nToken), dU = UInt32(d)
        enc.setBytes(&nTU, length: 4, index: 3)
        enc.setBytes(&dU, length: 4, index: 4)
        enc.dispatchThreadgroups(MTLSize(width: (d + 255) / 256, height: nToken, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: w.adapterFc1W,
                   bias: nil, residual: nil, y: workBT, m: nToken, n: adapterH, k: c.merged)
        encodeGelu(enc, pso: pipelines.geluErf, x: workBT, count: nToken * adapterH)
        encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workBT, w: w.adapterFc2W,
                   bias: nil, residual: nil, y: workAT, m: nToken, n: adapterH, k: adapterH)
        encodeGelu(enc, pso: pipelines.geluErf, x: workAT, count: nToken * adapterH)
        encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: w.projectionW,
                   bias: nil, residual: nil, y: outT, m: nToken, n: outD, k: adapterH)
        encodeRMSNorm(enc, pso: pipelines.rmsnorm, x: outT, gamma: w.unitGamma, out: outT,
                      rows: nToken, heads: 1, headDim: outD, colOffset: 0, rowStride: outD, eps: c.eps)
        hal.end(cb, enc); cb.waitUntilCompleted()
        if let err = cb.error { throw err }
        return Self.readF16(from: outT, count: nToken * outD)
    }
}
