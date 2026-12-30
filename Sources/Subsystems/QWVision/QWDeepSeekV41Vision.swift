// QWDeepSeekV41Vision.swift — DeepSeek-V4.1 ViT (linear patch embed, half-split 2D RoPE, SwiGLU,
// channel-outer 3x3 unfold Aligner with ERF GELU, and learned image_start/end/newline delimiters).
import Accelerate
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

public struct QWDeepSeekV41BlockWeights: Sendable {
    public let norm1W: [Float]
    public let qkvW: [Float], qkvB: [Float]
    public let oW: [Float], oB: [Float]
    public let norm2W: [Float]
    public let wGateW: [Float], wUpW: [Float], w2W: [Float]
}

public struct QWDeepSeekV41VisionWeights: Sendable {
    public let config: QWVisionConfig
    public let patchW: [Float], patchB: [Float]
    public let layers: [QWDeepSeekV41BlockWeights]
    public let normW: [Float]
    public let alignerW1W: [Float], alignerW1B: [Float]
    public let alignerW2W: [Float], alignerW2B: [Float]
    public let imageStart: [Float], imageEnd: [Float], imageNewline: [Float]

    public var residentBytes: Int {
        var count: Int = patchW.count + patchB.count
        count += normW.count
        count += alignerW1W.count + alignerW1B.count
        count += alignerW2W.count + alignerW2B.count
        count += imageStart.count + imageEnd.count
        count += imageNewline.count
        for blk in layers {
            count += blk.norm1W.count + blk.norm2W.count
            count += blk.qkvW.count + blk.qkvB.count
            count += blk.oW.count + blk.oB.count
            count += blk.wGateW.count + blk.wUpW.count
            count += blk.w2W.count
        }
        return count * MemoryLayout<Float>.stride
    }

    public init(checkpoint ck: QWVisionCheckpoint) throws {
        let c = ck.config
        let d = c.dim, mlp = c.mlpInner, pc = c.patchChannels, merged = c.merged, outD = c.outDim
        self.config = c
        self.patchW = try ck.f32("patch_embed.proj.weight", want: [d, pc])
        self.patchB = try ck.f32("patch_embed.proj.bias", want: [d])
        var blks: [QWDeepSeekV41BlockWeights] = []
        blks.reserveCapacity(c.depth)
        let halfW1 = mlp * d
        for i in 0..<c.depth {
            let p = "blocks.\(i)"
            let w1 = try ck.f32("\(p).mlp.w1.weight", want: [2 * mlp, d])
            blks.append(QWDeepSeekV41BlockWeights(
                norm1W: try ck.f32("\(p).norm1.weight", want: [d]),
                qkvW: try ck.f32("\(p).attn.wqkv.weight", want: [3 * d, d]),
                qkvB: try ck.f32("\(p).attn.wqkv.bias", want: [3 * d]),
                oW: try ck.f32("\(p).attn.wo.weight", want: [d, d]),
                oB: try ck.f32("\(p).attn.wo.bias", want: [d]),
                norm2W: try ck.f32("\(p).norm2.weight", want: [d]),
                wGateW: Array(w1[0..<halfW1]),
                wUpW: Array(w1[halfW1..<(2 * halfW1)]),
                w2W: try ck.f32("\(p).mlp.w2.weight", want: [d, mlp])
            ))
        }
        self.layers = blks
        self.normW = try ck.f32("norm.weight", want: [d])
        self.alignerW1W = try ck.f32("aligner.w1.weight", want: [outD, merged])
        self.alignerW1B = try ck.f32("aligner.w1.bias", want: [outD])
        self.alignerW2W = try ck.f32("aligner.w2.weight", want: [outD, outD])
        self.alignerW2B = try ck.f32("aligner.w2.bias", want: [outD])
        self.imageStart = try ck.f32("image_start", want: [outD])
        self.imageEnd = try ck.f32("image_end", want: [outD])
        self.imageNewline = try ck.f32("image_newline", want: [outD])
    }
}

public final class QWDeepSeekV41VisionRef: @unchecked Sendable {
    public let w: QWDeepSeekV41VisionWeights
    public init(weights: QWDeepSeekV41VisionWeights) { self.w = weights }

    public static func llmGrid(nVitH: Int, nVitW: Int, merge: Int) -> (h: Int, w: Int) {
        let r = max(1, merge)
        return ((nVitH + r - 1) / r, (nVitW + r - 1) / r)
    }

    public static func totalTokens(nVitH: Int, nVitW: Int, merge: Int) -> Int {
        let (lh, lw) = llmGrid(nVitH: nVitH, nVitW: nVitW, merge: merge)
        return lh * (lw + 1) + 2
    }

    public static func buildInvFreqs(headDim: Int, ropeTheta: Double) -> [Float] {
        let ropeDim = max(2, headDim / 2)
        let count = max(1, ropeDim / 2)
        return (0..<count).map { j in
            Float(1.0 / pow(ropeTheta, Double(2 * j) / Double(ropeDim)))
        }
    }

    /// Channel-outer r×r F.unfold with bottom/right zero-padding matching `inference/vision.py:Aligner.forward`.
    public static func unfoldChannelOuter(
        _ src: [Float], nH: Int, nW: Int, dim: Int, merge: Int
    ) -> [Float] {
        let r = max(1, merge)
        let (lh, lw) = llmGrid(nVitH: nH, nVitW: nW, merge: r)
        let r2 = r * r
        let outCols = dim * r2
        var dst = [Float](repeating: 0, count: lh * lw * outCols)
        for br in 0..<lh {
            for bc in 0..<lw {
                let rowBase = (br * lw + bc) * outCols
                for sr in 0..<r {
                    let y = br * r + sr
                    guard y < nH else { continue }
                    for sc in 0..<r {
                        let x = bc * r + sc
                        guard x < nW else { continue }
                        let srcBase = (y * nW + x) * dim
                        let subOff = sr * r + sc
                        for ch in 0..<dim {
                            dst[rowBase + ch * r2 + subOff] = src[srcBase + ch]
                        }
                    }
                }
            }
        }
        return dst
    }

    /// Assembles `[image_start] + ([aligned]*nLlmW + [image_newline])*nLlmH + [image_end]`.
    public static func assembleDelimitedTokens(
        aligned: [Float], nLlmH: Int, nLlmW: Int, outDim: Int,
        imageStart: [Float], imageEnd: [Float], imageNewline: [Float]
    ) -> [Float] {
        let total = nLlmH * (nLlmW + 1) + 2
        var out = [Float](repeating: 0, count: total * outDim)
        var cursor = 0
        func appendRow(_ src: [Float], offset: Int = 0) {
            for i in 0..<outDim { out[cursor + i] = src[offset + i] }
            cursor += outDim
        }
        appendRow(imageStart)
        for br in 0..<nLlmH {
            for bc in 0..<nLlmW {
                appendRow(aligned, offset: (br * nLlmW + bc) * outDim)
            }
            appendRow(imageNewline)
        }
        appendRow(imageEnd)
        return out
    }

    public func encode(patches: [Float], plan: QWVisionGridPlan, posIds: [Int32]) -> [Float] {
        let c = w.config
        let d = c.dim, nPatch = plan.nPatch, mlp = c.mlpInner, outD = c.outDim
        let merge = max(1, c.merge)
        let (lh, lw) = Self.llmGrid(nVitH: plan.thw.h, nVitW: plan.thw.w, merge: merge)
        let nAligned = lh * lw
        let invFreqs = Self.buildInvFreqs(headDim: c.headDim, ropeTheta: c.ropeTheta)

        var s = [Float](repeating: 0, count: nPatch * d)
        var normed = [Float](repeating: 0, count: nPatch * d)
        runLinearProj(out: &s, x: patches, rows: nPatch, w: w.patchW, bias: w.patchB, nOut: d, nIn: c.patchChannels)

        var qkv = [Float](repeating: 0, count: nPatch * 3 * d)
        var q = [Float](repeating: 0, count: nPatch * d)
        var k = [Float](repeating: 0, count: nPatch * d)
        var v = [Float](repeating: 0, count: nPatch * d)
        var attnOut = [Float](repeating: 0, count: nPatch * d)
        var gBuf = [Float](repeating: 0, count: nPatch * mlp)
        var uBuf = [Float](repeating: 0, count: nPatch * mlp)
        let scale = Float(1.0 / Double(c.headDim).squareRoot())

        for blk in w.layers {
            qwRMSNorm(s, into: &normed, gamma: blk.norm1W, rows: nPatch, dim: d, eps: c.eps)
            runLinearProj(out: &qkv, x: normed, rows: nPatch, w: blk.qkvW, bias: blk.qkvB, nOut: 3 * d, nIn: d)
            for p in 0..<nPatch {
                let row = p * 3 * d
                for i in 0..<d {
                    q[p * d + i] = qkv[row + i]
                    k[p * d + i] = qkv[row + d + i]
                    v[p * d + i] = qkv[row + 2 * d + i]
                }
            }
            applyHalfSplit2DRoPE(q: &q, k: &k, posIds: posIds, invFreqs: invFreqs,
                                 nPatch: nPatch, heads: c.heads, headDim: c.headDim)
            runFullAttn(q: q, k: k, v: v, out: &attnOut, nSeq: nPatch, heads: c.heads, headDim: c.headDim, scale: scale)
            runLinearProj(out: &normed, x: attnOut, rows: nPatch, w: blk.oW, bias: blk.oB, nOut: d, nIn: d)
            addRowInto(&s, src: normed)

            qwRMSNorm(s, into: &normed, gamma: blk.norm2W, rows: nPatch, dim: d, eps: c.eps)
            runLinearProj(out: &gBuf, x: normed, rows: nPatch, w: blk.wGateW, bias: nil, nOut: mlp, nIn: d)
            runLinearProj(out: &uBuf, x: normed, rows: nPatch, w: blk.wUpW, bias: nil, nOut: mlp, nIn: d)
            for idx in 0..<(nPatch * mlp) {
                let gv = gBuf[idx]
                gBuf[idx] = (gv / (1.0 + expf(-gv))) * uBuf[idx]
            }
            runLinearProj(out: &normed, x: gBuf, rows: nPatch, w: blk.w2W, bias: nil, nOut: d, nIn: mlp)
            addRowInto(&s, src: normed)
        }

        qwRMSNorm(s, into: &normed, gamma: w.normW, rows: nPatch, dim: d, eps: c.eps)
        let unfolded = Self.unfoldChannelOuter(normed, nH: plan.thw.h, nW: plan.thw.w, dim: d, merge: merge)
        var mid = [Float](repeating: 0, count: nAligned * outD)
        runLinearProj(out: &mid, x: unfolded, rows: nAligned, w: w.alignerW1W, bias: w.alignerW1B,
                      nOut: outD, nIn: c.merged, act: qwGeluErf)
        var aligned = [Float](repeating: 0, count: nAligned * outD)
        runLinearProj(out: &aligned, x: mid, rows: nAligned, w: w.alignerW2W, bias: w.alignerW2B, nOut: outD, nIn: outD)
        return Self.assembleDelimitedTokens(
            aligned: aligned, nLlmH: lh, nLlmW: lw, outDim: outD,
            imageStart: w.imageStart, imageEnd: w.imageEnd, imageNewline: w.imageNewline
        )
    }

    private func applyHalfSplit2DRoPE(
        q: inout [Float], k: inout [Float], posIds: [Int32], invFreqs: [Float],
        nPatch: Int, heads: Int, headDim: Int
    ) {
        let half = headDim / 2, quarter = invFreqs.count, d = heads * headDim
        for p in 0..<nPatch {
            let py = Float(posIds[p * 2]), px = Float(posIds[p * 2 + 1])
            for h in 0..<heads {
                let base = p * d + h * headDim
                for i in 0..<half {
                    let angle = (i < quarter) ? (py * invFreqs[i]) : (px * invFreqs[i - quarter])
                    let cs = cosf(angle), sn = sinf(angle)
                    let e0 = base + i, e1 = base + i + half
                    let q0 = q[e0], q1 = q[e1]
                    q[e0] = q0 * cs - q1 * sn
                    q[e1] = q1 * cs + q0 * sn
                    let k0 = k[e0], k1 = k[e1]
                    k[e0] = k0 * cs - k1 * sn
                    k[e1] = k1 * cs + k0 * sn
                }
            }
        }
    }

    private func runFullAttn(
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
    struct DeepSeekV41BlockTensors: Sendable {
        let norm1W: QWTensorValue, norm2W: QWTensorValue
        let qkvW: QWTensorValue, qkvB: QWTensorValue
        let oW: QWTensorValue, oB: QWTensorValue
        let wGateW: QWTensorValue, wUpW: QWTensorValue, w2W: QWTensorValue
    }

    struct DeepSeekV41MetalWeights: @unchecked Sendable {
        let buffer: any MTLBuffer
        let patchW: QWTensorValue, patchB: QWTensorValue
        let layers: [DeepSeekV41BlockTensors]
        let normW: QWTensorValue
        let alignerW1W: QWTensorValue, alignerW1B: QWTensorValue
        let alignerW2W: QWTensorValue, alignerW2B: QWTensorValue
        let invFreq: QWTensorValue
        let imageStart: [Float], imageEnd: [Float], imageNewline: [Float]
    }

    static func packDeepSeekV41(_ w: QWDeepSeekV41VisionWeights, device: any MTLDevice) throws -> DeepSeekV41MetalWeights {
        let c = w.config
        let d = c.dim, mlp = c.mlpInner, pc = c.patchChannels, merged = c.merged, outD = c.outDim
        let invFreqs = QWDeepSeekV41VisionRef.buildInvFreqs(headDim: c.headDim, ropeTheta: c.ropeTheta)
        let baseBytes = qwAlignUp(d * pc * 2) + qwAlignUp(d * 2) * 2
            + qwAlignUp(outD * merged * 2) + qwAlignUp(outD * 2) * 2
            + qwAlignUp(outD * outD * 2) + qwAlignUp(invFreqs.count * 4)
        let perLayerBytes = qwAlignUp(d * 2) * 3 + qwAlignUp(3 * d * d * 2) + qwAlignUp(3 * d * 2)
            + qwAlignUp(d * d * 2) + qwAlignUp(mlp * d * 2) * 2 + qwAlignUp(d * mlp * 2)
        let bytes = baseBytes + w.layers.count * perLayerBytes
        guard let buf = device.makeBuffer(length: max(256, bytes), options: .storageModeShared) else {
            throw QWHalError.noDevice
        }
        let sub = QWSubAllocator(region: QWMRegion(buffer: buf, base: 0, length: buf.length))
        let patchWT = try uploadF16(w.patchW, expectedCount: d * pc, sub: sub)
        let patchBT = try uploadF16(w.patchB, expectedCount: d, sub: sub)
        let layers = try w.layers.map { blk in
            DeepSeekV41BlockTensors(
                norm1W: try uploadF16(blk.norm1W, expectedCount: d, sub: sub),
                norm2W: try uploadF16(blk.norm2W, expectedCount: d, sub: sub),
                qkvW: try uploadF16(blk.qkvW, expectedCount: 3 * d * d, sub: sub),
                qkvB: try uploadF16(blk.qkvB, expectedCount: 3 * d, sub: sub),
                oW: try uploadF16(blk.oW, expectedCount: d * d, sub: sub),
                oB: try uploadF16(blk.oB, expectedCount: d, sub: sub),
                wGateW: try uploadF16(blk.wGateW, expectedCount: mlp * d, sub: sub),
                wUpW: try uploadF16(blk.wUpW, expectedCount: mlp * d, sub: sub),
                w2W: try uploadF16(blk.w2W, expectedCount: d * mlp, sub: sub)
            )
        }
        let normWT = try uploadF16(w.normW, expectedCount: d, sub: sub)
        let w1WT = try uploadF16(w.alignerW1W, expectedCount: outD * merged, sub: sub)
        let w1BT = try uploadF16(w.alignerW1B, expectedCount: outD, sub: sub)
        let w2WT = try uploadF16(w.alignerW2W, expectedCount: outD * outD, sub: sub)
        let w2BT = try uploadF16(w.alignerW2B, expectedCount: outD, sub: sub)
        let invT = try sub.allocate(QWTensorShape([invFreqs.count], .f32))
        writePODArray(invFreqs, into: invT)
        return DeepSeekV41MetalWeights(
            buffer: buf, patchW: patchWT, patchB: patchBT, layers: layers, normW: normWT,
            alignerW1W: w1WT, alignerW1B: w1BT, alignerW2W: w2WT, alignerW2B: w2BT, invFreq: invT,
            imageStart: w.imageStart, imageEnd: w.imageEnd, imageNewline: w.imageNewline
        )
    }

    func runDeepSeekV41Locked(
        hal: QWHal, pipelines: Pipelines, w: DeepSeekV41MetalWeights,
        patches: [Float], grid: QWVisionGridPlan, posIds: [Int32]
    ) throws -> [Float] {
        let c = config
        let nH = grid.thw.h, nW = grid.thw.w, nPatch = grid.nPatch
        let d = c.dim, mlp = c.mlpInner, outD = c.outDim, merge = max(1, c.merge)
        let (lh, lw) = QWDeepSeekV41VisionRef.llmGrid(nVitH: nH, nVitW: nW, merge: merge)
        let nAligned = lh * lw
        let workACount = max(nPatch * max(3 * d, mlp), nAligned * outD)
        let total = qwAlignUp(nPatch * c.patchChannels * 2) + qwAlignUp(nPatch * 2 * 4) + qwAlignUp(8)
            + qwAlignUp(nPatch * d * 2) * 3 + qwAlignUp(workACount * 2) + qwAlignUp(nPatch * mlp * 2)
            + qwAlignUp(nAligned * c.merged * 2) + qwAlignUp(nAligned * outD * 2)
        let region = try ensureScratchLocked(device: hal.device, totalBytes: total)
        let sub = QWSubAllocator(region: region)
        let patchesT = try sub.allocate(QWTensorShape([nPatch * c.patchChannels], .f16))
        let posT = try sub.allocate(QWTensorShape([nPatch * 2], .i32))
        let cuT = try sub.allocate(QWTensorShape([2], .i32))
        let sT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let normedT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let attnOutT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let workAT = try sub.allocate(QWTensorShape([workACount], .f16))
        let workBT = try sub.allocate(QWTensorShape([nPatch * mlp], .f16))
        let unfoldT = try sub.allocate(QWTensorShape([nAligned * c.merged], .f16))
        let outT = try sub.allocate(QWTensorShape([nAligned * outD], .f16))

        Self.writeF16(patches, into: patchesT)
        Self.writePODArray(posIds, into: posT)
        Self.writePODArray([Int32(0), Int32(nPatch)], into: cuT)

        let scale = Float(1.0 / Double(c.headDim).squareRoot())
        guard let (cb1, enc1) = hal.begin() else { throw QWHalError.noDevice }
        encodeGemm(enc1, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: patchesT, w: w.patchW,
                   bias: w.patchB, residual: nil, y: sT, m: nPatch, n: d, k: c.patchChannels)
        for blk in w.layers {
            encodeRMSNorm(enc1, pso: pipelines.rmsnorm, x: sT, gamma: blk.norm1W, out: normedT,
                          rows: nPatch, heads: 1, headDim: d, colOffset: 0, rowStride: d, eps: c.eps)
            encodeGemm(enc1, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: blk.qkvW,
                       bias: blk.qkvB, residual: nil, y: workAT, m: nPatch, n: 3 * d, k: d)
            encodeRoPE(enc1, pso: pipelines.ropeQkv, qkv: workAT, posIds: posT, invFreq: w.invFreq,
                       nPatch: nPatch, heads: c.heads, headDim: c.headDim, dim: d, invFreqCount: c.invFreqCount)
            encodeFlashAttn(enc1, pso: pipelines.flashAttn, psoNax: pipelines.flashAttnNax, qkv: workAT, out: attnOutT,
                            cuSeqlens: cuT, numSegs: 1, maxSegLen: nPatch, heads: c.heads,
                            headDim: c.headDim, dim: d, scale: scale)
            encodeGemm(enc1, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: attnOutT, w: blk.oW,
                       bias: blk.oB, residual: sT, y: sT, m: nPatch, n: d, k: d)

            encodeRMSNorm(enc1, pso: pipelines.rmsnorm, x: sT, gamma: blk.norm2W, out: normedT,
                          rows: nPatch, heads: 1, headDim: d, colOffset: 0, rowStride: d, eps: c.eps)
            encodeGemm(enc1, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: blk.wGateW,
                       bias: nil, residual: nil, y: workAT, m: nPatch, n: mlp, k: d)
            encodeGemm(enc1, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: blk.wUpW,
                       bias: nil, residual: nil, y: workBT, m: nPatch, n: mlp, k: d)
            encodeSwiGLU(enc1, pso: pipelines.swiglu, gate: workAT, up: workBT, count: nPatch * mlp)
            encodeGemm(enc1, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: blk.w2W,
                       bias: nil, residual: sT, y: sT, m: nPatch, n: d, k: mlp)
        }
        encodeRMSNorm(enc1, pso: pipelines.rmsnorm, x: sT, gamma: w.normW, out: normedT,
                      rows: nPatch, heads: 1, headDim: d, colOffset: 0, rowStride: d, eps: c.eps)
        hal.end(cb1, enc1); cb1.waitUntilCompleted()
        if let err = cb1.error { throw err }

        Self.unfoldF16ChannelOuter(src: normedT, dst: unfoldT, nH: nH, nW: nW, lh: lh, lw: lw, dim: d, merge: merge)

        guard let (cb2, enc2) = hal.begin() else { throw QWHalError.noDevice }
        encodeGemm(enc2, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: unfoldT, w: w.alignerW1W,
                   bias: w.alignerW1B, residual: nil, y: workAT, m: nAligned, n: outD, k: c.merged)
        encodeGelu(enc2, pso: pipelines.geluErf, x: workAT, count: nAligned * outD)
        encodeGemm(enc2, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: w.alignerW2W,
                   bias: w.alignerW2B, residual: nil, y: outT, m: nAligned, n: outD, k: outD)
        hal.end(cb2, enc2); cb2.waitUntilCompleted()
        if let err = cb2.error { throw err }

        let aligned = Self.readF16(from: outT, count: nAligned * outD)
        return QWDeepSeekV41VisionRef.assembleDelimitedTokens(
            aligned: aligned, nLlmH: lh, nLlmW: lw, outDim: outD,
            imageStart: w.imageStart, imageEnd: w.imageEnd, imageNewline: w.imageNewline
        )
    }

    private static func unfoldF16ChannelOuter(
        src: QWTensorValue, dst: QWTensorValue, nH: Int, nW: Int, lh: Int, lw: Int, dim: Int, merge: Int
    ) {
        let r = max(1, merge), r2 = r * r, outCols = dim * r2
        let srcPtr = src.region.pointer.advanced(by: src.offset).assumingMemoryBound(to: UInt16.self)
        let dstPtr = dst.region.pointer.advanced(by: dst.offset).assumingMemoryBound(to: UInt16.self)
        withExtendedLifetime(src.region.buffer) {
            memset(dstPtr, 0, lh * lw * outCols * 2)
            for br in 0..<lh {
                for bc in 0..<lw {
                    let rowBase = (br * lw + bc) * outCols
                    for sr in 0..<r {
                        let y = br * r + sr
                        guard y < nH else { continue }
                        for sc in 0..<r {
                            let x = bc * r + sc
                            guard x < nW else { continue }
                            let sBase = (y * nW + x) * dim
                            let subOff = sr * r + sc
                            for ch in 0..<dim {
                                dstPtr[rowBase + ch * r2 + subOff] = srcPtr[sBase + ch]
                            }
                        }
                    }
                }
            }
        }
    }
}
