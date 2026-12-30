// QWPixtralVision.swift — Pixtral ViT (conv2d patches, 2D interleaved RoPE, SwiGLU, 2x2 PatchMerger, tanh-GELU adapter).
import Accelerate
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

public struct QWPixtralBlockWeights: Sendable {
    public let attnNormW: [Float]
    public let qW: [Float], kW: [Float], vW: [Float], oW: [Float]
    public let ffnNormW: [Float]
    public let w1W: [Float], w2W: [Float], w3W: [Float]
}

public struct QWPixtralVisionWeights: Sendable {
    public let config: QWVisionConfig
    public let patchConvW: [Float]
    public let lnPreW: [Float]
    public let layers: [QWPixtralBlockWeights]
    public let preProjNormW: [Float]
    public let patchMergerW: [Float]
    public let adapterInW: [Float]
    public let adapterOutW: [Float]

    public var residentBytes: Int {
        var baseCount: Int = patchConvW.count + lnPreW.count
        baseCount += preProjNormW.count + patchMergerW.count
        baseCount += adapterInW.count + adapterOutW.count
        var layerCount: Int = 0
        for layer in layers {
            layerCount += layer.attnNormW.count + layer.ffnNormW.count
            layerCount += layer.qW.count + layer.kW.count
            layerCount += layer.vW.count + layer.oW.count
            layerCount += layer.w1W.count + layer.w2W.count
            layerCount += layer.w3W.count
        }
        return (baseCount + layerCount) * MemoryLayout<Float>.stride
    }

    init(checkpoint ck: QWVisionCheckpoint) throws {
        let c = ck.config
        let d = c.dim, mlp = c.mlpInner, pc = c.patchChannels, merged = c.merged, outD = c.outDim
        self.config = c
        self.patchConvW = try loadFirstTensor(ck, keys: ["patch_conv.weight"], want: nil)
        self.lnPreW = try loadFirstTensor(ck, keys: ["ln_pre.weight"], want: [d])
        var blks: [QWPixtralBlockWeights] = []
        blks.reserveCapacity(c.depth)
        for i in 0..<c.depth {
            let p = "transformer.layers.\(i)"
            blks.append(QWPixtralBlockWeights(
                attnNormW: try loadFirstTensor(ck, keys: ["\(p).attention_norm.weight"], want: [d]),
                qW: try loadFirstTensor(ck, keys: ["\(p).attention.wq.weight"], want: [d, d]),
                kW: try loadFirstTensor(ck, keys: ["\(p).attention.wk.weight"], want: [d, d]),
                vW: try loadFirstTensor(ck, keys: ["\(p).attention.wv.weight"], want: [d, d]),
                oW: try loadFirstTensor(ck, keys: ["\(p).attention.wo.weight"], want: [d, d]),
                ffnNormW: try loadFirstTensor(ck, keys: ["\(p).ffn_norm.weight"], want: [d]),
                w1W: try loadFirstTensor(ck, keys: ["\(p).feed_forward.w1.weight"], want: [mlp, d]),
                w2W: try loadFirstTensor(ck, keys: ["\(p).feed_forward.w2.weight"], want: [d, mlp]),
                w3W: try loadFirstTensor(ck, keys: ["\(p).feed_forward.w3.weight"], want: [mlp, d])
            ))
        }
        guard blks.count == c.depth else { throw QWVisionError.badLayout("pixtral depth mismatch") }
        self.layers = blks
        self.preProjNormW = try loadFirstTensor(ck, keys: ["pre_mm_projector_norm.weight"], want: [d])
        self.patchMergerW = try loadFirstTensor(ck, keys: ["patch_merger.merging_layer.weight"], want: [d, merged])
        self.adapterInW = try loadFirstTensor(ck, keys: ["vision_language_adapter.w_in.weight"], want: [outD, d])
        self.adapterOutW = try loadFirstTensor(ck, keys: ["vision_language_adapter.w_out.weight"], want: [outD, outD])
        guard patchConvW.count == d * pc else {
            throw QWVisionError.shapeMismatch("patch_conv.weight \(patchConvW.count) != \(d * pc)")
        }
    }
}

public final class QWPixtralVisionRef: @unchecked Sendable {
    public let w: QWPixtralVisionWeights
    public init(weights: QWPixtralVisionWeights) { self.w = weights }

    static func buildInvFreqs2D(headDim: Int, ropeTheta: Double) -> [Float] {
        let half = max(2, headDim / 2)
        let quarter = max(1, half / 2)
        var freqsH = [Float](repeating: 0, count: quarter)
        var freqsW = [Float](repeating: 0, count: quarter)
        for j in 0..<quarter {
            freqsH[j] = Float(1.0 / pow(ropeTheta, Double(4 * j) / Double(headDim)))
            freqsW[j] = Float(1.0 / pow(ropeTheta, Double(4 * j + 2) / Double(headDim)))
        }
        return freqsH + freqsW
    }

    static func buildMergeGather4(height: Int, width: Int, merge: Int) -> [Int32] {
        let mH = height / merge, mW = width / merge
        var out: [Int32] = []
        out.reserveCapacity(mH * mW * merge * merge)
        for br in 0..<mH {
            for bc in 0..<mW {
                for sr in 0..<merge {
                    for sc in 0..<merge {
                        out.append(Int32((br * merge + sr) * width + (bc * merge + sc)))
                    }
                }
            }
        }
        return out
    }

    public func encode(patches: [Float], plan: QWVisionGridPlan, posIds: [Int32]) -> [Float] {
        let c = w.config
        let d = c.dim, nPatch = plan.nPatch, mlp = c.mlpInner
        let merge = max(1, c.merge), nToken = max(1, nPatch / (merge * merge)), outD = c.outDim
        let invFreqs = Self.buildInvFreqs2D(headDim: c.headDim, ropeTheta: c.ropeTheta)
        let quarter = c.headDim / 4

        var s = [Float](repeating: 0, count: nPatch * d)
        var normed = [Float](repeating: 0, count: nPatch * d)
        runLinearProj(out: &s, x: patches, rows: nPatch, w: w.patchConvW, bias: nil, nOut: d, nIn: c.patchChannels)
        normed = s
        qwRMSNorm(normed, into: &s, gamma: w.lnPreW, rows: nPatch, dim: d, eps: c.eps)

        var q = [Float](repeating: 0, count: nPatch * d)
        var k = [Float](repeating: 0, count: nPatch * d)
        var v = [Float](repeating: 0, count: nPatch * d)
        var attnOut = [Float](repeating: 0, count: nPatch * d)
        var gBuf = [Float](repeating: 0, count: nPatch * mlp)
        var uBuf = [Float](repeating: 0, count: nPatch * mlp)
        let scale = Float(1.0 / Double(c.headDim).squareRoot())

        for blk in w.layers {
            qwRMSNorm(s, into: &normed, gamma: blk.attnNormW, rows: nPatch, dim: d, eps: c.eps)
            runLinearProj(out: &q, x: normed, rows: nPatch, w: blk.qW, bias: nil, nOut: d, nIn: d)
            runLinearProj(out: &k, x: normed, rows: nPatch, w: blk.kW, bias: nil, nOut: d, nIn: d)
            runLinearProj(out: &v, x: normed, rows: nPatch, w: blk.vW, bias: nil, nOut: d, nIn: d)
            applyInterleaved2DRoPE(q: &q, k: &k, posIds: posIds, invFreqs: invFreqs,
                                   nPatch: nPatch, heads: c.heads, headDim: c.headDim, quarter: quarter)
            runBidirectionalFullAttn(q: q, k: k, v: v, out: &attnOut, nSeq: nPatch, heads: c.heads, headDim: c.headDim, scale: scale)
            runLinearProj(out: &normed, x: attnOut, rows: nPatch, w: blk.oW, bias: nil, nOut: d, nIn: d)
            addRowInto(&s, src: normed)

            qwRMSNorm(s, into: &normed, gamma: blk.ffnNormW, rows: nPatch, dim: d, eps: c.eps)
            runLinearProj(out: &gBuf, x: normed, rows: nPatch, w: blk.w1W, bias: nil, nOut: mlp, nIn: d)
            runLinearProj(out: &uBuf, x: normed, rows: nPatch, w: blk.w3W, bias: nil, nOut: mlp, nIn: d)
            for idx in 0..<(nPatch * mlp) {
                let gv = gBuf[idx]
                gBuf[idx] = (gv / (1.0 + expf(-gv))) * uBuf[idx]
            }
            runLinearProj(out: &normed, x: gBuf, rows: nPatch, w: blk.w2W, bias: nil, nOut: d, nIn: mlp)
            addRowInto(&s, src: normed)
        }

        qwRMSNorm(s, into: &normed, gamma: w.preProjNormW, rows: nPatch, dim: d, eps: c.projectorNormEps)
        let gather = Self.buildMergeGather4(height: plan.thw.h, width: plan.thw.w, merge: merge)
        let mSq = merge * merge
        var mergedBuf = [Float](repeating: 0, count: nToken * c.merged)
        for t in 0..<nToken {
            for ch in 0..<d {
                for m in 0..<mSq {
                    let pIdx = Int(gather[t * mSq + m])
                    mergedBuf[t * c.merged + ch * mSq + m] = normed[pIdx * d + ch]
                }
            }
        }
        var proj = [Float](repeating: 0, count: nToken * d)
        runLinearProj(out: &proj, x: mergedBuf, rows: nToken, w: w.patchMergerW, bias: nil, nOut: d, nIn: c.merged)
        var mid = [Float](repeating: 0, count: nToken * outD)
        let geluAct: (Float) -> Float = c.projectorGeluTanh
            ? { v in let z = 0.7978845608028654 * (v + 0.044715 * v * v * v); return 0.5 * v * (1.0 + tanhf(z)) }
            : { v in 0.5 * v * (1.0 + erff(v * 0.7071067811865475)) }
        runLinearProj(out: &mid, x: proj, rows: nToken, w: w.adapterInW, bias: nil, nOut: outD, nIn: d, act: geluAct)
        var out = [Float](repeating: 0, count: nToken * outD)
        runLinearProj(out: &out, x: mid, rows: nToken, w: w.adapterOutW, bias: nil, nOut: outD, nIn: outD)
        return out
    }

    private func applyInterleaved2DRoPE(
        q: inout [Float], k: inout [Float], posIds: [Int32], invFreqs: [Float],
        nPatch: Int, heads: Int, headDim: Int, quarter: Int
    ) {
        let half = headDim / 2, d = heads * headDim
        for p in 0..<nPatch {
            let py = Float(posIds[p * 2]), px = Float(posIds[p * 2 + 1])
            for h in 0..<heads {
                let rowBase = p * d + h * headDim
                for i in 0..<half {
                    let angle = (i < quarter) ? (py * invFreqs[i]) : (px * invFreqs[i])
                    let cs = cosf(angle), sn = sinf(angle)
                    let i0 = rowBase + 2 * i, i1 = i0 + 1
                    let q0 = q[i0], q1 = q[i1]
                    q[i0] = q0 * cs - q1 * sn
                    q[i1] = q1 * cs + q0 * sn
                    let k0 = k[i0], k1 = k[i1]
                    k[i0] = k0 * cs - k1 * sn
                    k[i1] = k1 * cs + k0 * sn
                }
            }
        }
    }

    private func runBidirectionalFullAttn(
        q: [Float], k: [Float], v: [Float], out: inout [Float],
        nSeq: Int, heads: Int, headDim: Int, scale: Float
    ) {
        let d = heads * headDim
        for h in 0..<heads {
            for qi in 0..<nSeq {
                let qOff = qi * d + h * headDim
                var scores = [Float](repeating: 0, count: nSeq)
                var mx: Float = -Float.greatestFiniteMagnitude
                for ki in 0..<nSeq {
                    let kOff = ki * d + h * headDim
                    var dot: Float = 0
                    for j in 0..<headDim { dot += q[qOff + j] * k[kOff + j] }
                    let s = dot * scale
                    scores[ki] = s
                    if s > mx { mx = s }
                }
                var sum: Float = 0
                for ki in 0..<nSeq {
                    let e = expf(scores[ki] - mx)
                    scores[ki] = e
                    sum += e
                }
                let inv = sum > 0 ? (1.0 / sum) : 0
                let oOff = qi * d + h * headDim
                for j in 0..<headDim { out[oOff + j] = 0 }
                for ki in 0..<nSeq {
                    let p = scores[ki] * inv
                    let vOff = ki * d + h * headDim
                    for j in 0..<headDim { out[oOff + j] += p * v[vOff + j] }
                }
            }
        }
    }
}

extension QWVisionMetalBackend {
    struct PixtralBlockTensors: Sendable {
        let attnNormW: QWTensorValue, ffnNormW: QWTensorValue
        let qkvW: QWTensorValue, oW: QWTensorValue
        let w1W: QWTensorValue, w2W: QWTensorValue, w3W: QWTensorValue
    }

    struct PixtralMetalWeights: @unchecked Sendable {
        let buffer: any MTLBuffer
        let patchConvW: QWTensorValue, lnPreW: QWTensorValue
        let layers: [PixtralBlockTensors]
        let preProjNormW: QWTensorValue, patchMergerW: QWTensorValue
        let adapterInW: QWTensorValue, adapterOutW: QWTensorValue
        let invFreq: QWTensorValue
    }

    static func packPixtral(_ w: QWPixtralVisionWeights, device: any MTLDevice) throws -> PixtralMetalWeights {
        let c = w.config
        let d = c.dim, mlp = c.mlpInner, pc = c.patchChannels, merged = c.merged, outD = c.outDim
        let invFreqs = QWPixtralVisionRef.buildInvFreqs2D(headDim: c.headDim, ropeTheta: c.ropeTheta)
        let baseBytes = qwAlignUp(d * pc * 2) + qwAlignUp(d * 2) * 2
            + qwAlignUp(d * merged * 2) + qwAlignUp(outD * d * 2)
            + qwAlignUp(outD * outD * 2) + qwAlignUp(invFreqs.count * 4)
        let perLayerBytes = qwAlignUp(d * 2) * 2 + qwAlignUp(3 * d * d * 2)
            + qwAlignUp(d * d * 2) + qwAlignUp(mlp * d * 2) * 2 + qwAlignUp(d * mlp * 2)
        let bytes = baseBytes + w.layers.count * perLayerBytes
        guard let buf = device.makeBuffer(length: max(256, bytes), options: .storageModeShared) else {
            throw QWHalError.noDevice
        }
        let sub = QWSubAllocator(region: QWMRegion(buffer: buf, base: 0, length: buf.length))
        let patchT = try uploadF16(w.patchConvW, expectedCount: d * pc, sub: sub)
        let lnPreT = try uploadF16(w.lnPreW, expectedCount: d, sub: sub)
        let layers = try w.layers.map { blk in
            PixtralBlockTensors(
                attnNormW: try uploadF16(blk.attnNormW, expectedCount: d, sub: sub),
                ffnNormW: try uploadF16(blk.ffnNormW, expectedCount: d, sub: sub),
                qkvW: try uploadF16(concatF32(blk.qW, blk.kW, blk.vW), expectedCount: 3 * d * d, sub: sub),
                oW: try uploadF16(blk.oW, expectedCount: d * d, sub: sub),
                w1W: try uploadF16(blk.w1W, expectedCount: mlp * d, sub: sub),
                w2W: try uploadF16(blk.w2W, expectedCount: d * mlp, sub: sub),
                w3W: try uploadF16(blk.w3W, expectedCount: mlp * d, sub: sub)
            )
        }
        let preProjT = try uploadF16(w.preProjNormW, expectedCount: d, sub: sub)
        let mergerT = try uploadF16(w.patchMergerW, expectedCount: d * merged, sub: sub)
        let inT = try uploadF16(w.adapterInW, expectedCount: outD * d, sub: sub)
        let outT = try uploadF16(w.adapterOutW, expectedCount: outD * outD, sub: sub)
        let invT = try sub.allocate(QWTensorShape([invFreqs.count], .f32))
        writePODArray(invFreqs, into: invT)
        return PixtralMetalWeights(
            buffer: buf, patchConvW: patchT, lnPreW: lnPreT, layers: layers,
            preProjNormW: preProjT, patchMergerW: mergerT, adapterInW: inT, adapterOutW: outT, invFreq: invT
        )
    }

    func runPixtralLocked(
        hal: QWHal, pipelines: Pipelines, w: PixtralMetalWeights,
        patches: [Float], grid: QWVisionGridPlan, posIds: [Int32]
    ) throws -> [Float] {
        let c = config
        let nPatch = grid.nPatch, nToken = max(1, grid.nToken)
        let d = c.dim, mlp = c.mlpInner, outD = c.outDim
        let workACount = max(nPatch * max(3 * d, mlp), max(nToken * c.merged, nToken * outD))
        let scratchA = qwAlignUp(nPatch * c.patchChannels * 2) + qwAlignUp(nPatch * 2 * 4) + qwAlignUp(8)
        let scratchB = qwAlignUp(nToken * 4 * 4) + qwAlignUp(nPatch * d * 2) * 3
        let scratchC = qwAlignUp(workACount * 2) + qwAlignUp(nPatch * mlp * 2) + qwAlignUp(nToken * outD * 2)
        let total = scratchA + scratchB + scratchC
        let region = try ensureScratchLocked(device: hal.device, totalBytes: total)
        let sub = QWSubAllocator(region: region)
        let patchesT = try sub.allocate(QWTensorShape([nPatch * c.patchChannels], .f16))
        let posT = try sub.allocate(QWTensorShape([nPatch * 2], .i32))
        let cuT = try sub.allocate(QWTensorShape([2], .i32))
        let gatherT = try sub.allocate(QWTensorShape([nToken * 4], .i32))
        let sT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let normedT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let attnOutT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let workAT = try sub.allocate(QWTensorShape([workACount], .f16))
        let workBT = try sub.allocate(QWTensorShape([nPatch * mlp], .f16))
        let outT = try sub.allocate(QWTensorShape([nToken * outD], .f16))

        Self.writeF16(patches, into: patchesT)
        Self.writePODArray(posIds, into: posT)
        Self.writePODArray([Int32(0), Int32(nPatch)], into: cuT)
        Self.writePODArray(QWPixtralVisionRef.buildMergeGather4(height: grid.thw.h, width: grid.thw.w, merge: max(1, c.merge)), into: gatherT)

        let scale = Float(1.0 / Double(c.headDim).squareRoot())
        guard let (cb, enc) = hal.begin() else { throw QWHalError.noDevice }
        encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: patchesT, w: w.patchConvW,
                   bias: nil, residual: nil, y: sT, m: nPatch, n: d, k: c.patchChannels)
        encodeRMSNorm(enc, pso: pipelines.rmsnorm, x: sT, gamma: w.lnPreW, out: sT,
                      rows: nPatch, heads: 1, headDim: d, colOffset: 0, rowStride: d, eps: c.eps)
        for blk in w.layers {
            encodeRMSNorm(enc, pso: pipelines.rmsnorm, x: sT, gamma: blk.attnNormW, out: normedT,
                          rows: nPatch, heads: 1, headDim: d, colOffset: 0, rowStride: d, eps: c.eps)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: blk.qkvW,
                       bias: nil, residual: nil, y: workAT, m: nPatch, n: 3 * d, k: d)
            encodeRoPEEx(enc, pso: pipelines.ropeQkvEx, qkv: workAT, posIds: posT, invFreq: w.invFreq,
                         nPatch: nPatch, heads: c.heads, kvHeads: c.heads, headDim: c.headDim,
                         invFreqCount: max(1, c.headDim / 4), rowOffset: 0, mode: 2)
            encodeFlashAttn(enc, pso: pipelines.flashAttn, psoNax: pipelines.flashAttnNax, qkv: workAT, out: attnOutT,
                            cuSeqlens: cuT, numSegs: 1, maxSegLen: nPatch, heads: c.heads, kvHeads: c.heads,
                            headDim: c.headDim, dim: d, scale: scale)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: attnOutT, w: blk.oW,
                       bias: nil, residual: sT, y: sT, m: nPatch, n: d, k: d)

            encodeRMSNorm(enc, pso: pipelines.rmsnorm, x: sT, gamma: blk.ffnNormW, out: normedT,
                          rows: nPatch, heads: 1, headDim: d, colOffset: 0, rowStride: d, eps: c.eps)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: blk.w1W,
                       bias: nil, residual: nil, y: workAT, m: nPatch, n: mlp, k: d)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: blk.w3W,
                       bias: nil, residual: nil, y: workBT, m: nPatch, n: mlp, k: d)
            encodeSwiGLU(enc, pso: pipelines.swiglu, gate: workAT, up: workBT, count: nPatch * mlp)
            encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: blk.w2W,
                       bias: nil, residual: sT, y: sT, m: nPatch, n: d, k: mlp)
        }
        encodeRMSNorm(enc, pso: pipelines.rmsnorm, x: sT, gamma: w.preProjNormW, out: normedT,
                      rows: nPatch, heads: 1, headDim: d, colOffset: 0, rowStride: d, eps: c.projectorNormEps)
        encodePatchMerge(enc, pso: pipelines.patchMerge, src: normedT, gather4: gatherT, dst: workAT, nToken: nToken, dim: d)
        encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: w.patchMergerW,
                   bias: nil, residual: nil, y: sT, m: nToken, n: d, k: c.merged)
        encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: sT, w: w.adapterInW,
                   bias: nil, residual: nil, y: workAT, m: nToken, n: outD, k: d)
        encodeGelu(enc, pso: c.projectorGeluTanh ? pipelines.geluTanh : pipelines.geluErf, x: workAT, count: nToken * outD)
        encodeGemm(enc, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: w.adapterOutW,
                   bias: nil, residual: nil, y: outT, m: nToken, n: outD, k: outD)
        hal.end(cb, enc); cb.waitUntilCompleted()
        if let err = cb.error { throw err }
        return Self.readF16(from: outT, count: nToken * outD)
    }

    private func encodePatchMerge(
        _ enc: any MTLComputeCommandEncoder,
        pso: any MTLComputePipelineState,
        src: QWTensorValue,
        gather4: QWTensorValue,
        dst: QWTensorValue,
        nToken: Int,
        dim: Int
    ) {
        enc.setComputePipelineState(pso)
        src.bind(enc, index: 0)
        gather4.bind(enc, index: 1)
        dst.bind(enc, index: 2)
        var nT = UInt32(nToken)
        var dU = UInt32(dim)
        enc.setBytes(&nT, length: 4, index: 3)
        enc.setBytes(&dU, length: 4, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: (dim + 255) / 256, height: nToken, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }
}
