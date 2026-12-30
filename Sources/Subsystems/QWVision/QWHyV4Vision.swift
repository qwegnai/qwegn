// QWHyV4Vision.swift — Hy4.1-flash 27L SigLIP2-So400m ViT (2D RoPE, LayerNorm, GELU MLP,
// 2x2 merge + rmsnorm_mlp_adapter `vit.perceive` projector, 3D interleaved M-RoPE [12,10,10]).
import Accelerate
import Foundation
import Metal
import QWAlloc
import QWCore
import QWHAL

public struct QWHyV4VisionBlockWeights: Sendable {
    public let ln1G: [Float], ln1B: [Float]
    public let qkvW: [Float], qkvB: [Float]
    public let oW: [Float], oB: [Float]
    public let ln2G: [Float], ln2B: [Float]
    public let fc1W: [Float], fc1B: [Float]
    public let fc2W: [Float], fc2B: [Float]
}

public struct QWHyV4VisionWeights: Sendable {
    public let config: QWVisionConfig
    public let patchW: [Float], patchB: [Float]
    public let posEmbed: [Float]?
    public let imageNewline: [Float]?
    public let layers: [QWHyV4VisionBlockWeights]
    public let projNormW: [Float]
    public let preNormBeforeMerge: Bool
    public let convMerge: Bool
    public let projFC1W: [Float], projFC1B: [Float]?
    public let projFC2W: [Float], projFC2B: [Float]?
    public let projMid: Int

    public var residentBytes: Int {
        var count: Int = patchW.count + patchB.count
        count += posEmbed?.count ?? 0
        count += imageNewline?.count ?? 0
        count += projNormW.count + projFC1W.count
        count += projFC1B?.count ?? 0
        count += projFC2W.count
        count += projFC2B?.count ?? 0
        for blk in layers {
            count += blk.ln1G.count + blk.ln1B.count
            count += blk.qkvW.count + blk.qkvB.count
            count += blk.oW.count + blk.oB.count
            count += blk.ln2G.count + blk.ln2B.count
            count += blk.fc1W.count + blk.fc1B.count
            count += blk.fc2W.count + blk.fc2B.count
        }
        return count * MemoryLayout<Float>.stride
    }

    public init(checkpoint ck: QWVisionCheckpoint) throws {
        let c = ck.config
        let d = c.dim, mlp = c.mlpInner, pc = c.patchChannels, merged = c.merged, outD = c.outDim
        self.config = c
        let pwShape = ck.shape("embeddings.patch_embedding.weight") == [d, 3, c.patch, c.patch]
            ? [d, 3, c.patch, c.patch] : [d, pc]
        self.patchW = try ck.f32("embeddings.patch_embedding.weight", want: pwShape)
        self.patchB = try loadOptionalTensor(ck, keys: ["embeddings.patch_embedding.bias"], want: [d])
            ?? [Float](repeating: 0, count: d)
        if let peShape = ck.shape("embeddings.position_embedding.weight"), peShape.count == 2, peShape[1] == d {
            let full = try ck.f32("embeddings.position_embedding.weight", want: peShape)
            let nPos = peShape[0]
            let side = Int(Double(max(0, nPos - 1)).squareRoot().rounded())
            if nPos > 1 && side * side + 1 == nPos {
                // Real Hy4.1 [16385, 1152]: row 0 is non-spatial, rows 1..16384 form 128x128 2D grid.
                self.posEmbed = Array(full[d..<full.count])
            } else {
                self.posEmbed = full
            }
        } else {
            self.posEmbed = nil
        }
        self.imageNewline = try loadOptionalTensor(ck, keys: ["perceive.image_newline"], want: [outD])

        var blks: [QWHyV4VisionBlockWeights] = []
        blks.reserveCapacity(c.depth)
        for i in 0..<c.depth {
            let p = "layers.\(i)"
            let qW = try ck.f32("\(p).self_attn.q_proj.weight", want: [d, d])
            let kW = try ck.f32("\(p).self_attn.k_proj.weight", want: [d, d])
            let vW = try ck.f32("\(p).self_attn.v_proj.weight", want: [d, d])
            let qB = try loadOptionalTensor(ck, keys: ["\(p).self_attn.q_proj.bias"], want: [d]) ?? [Float](repeating: 0, count: d)
            let kB = try loadOptionalTensor(ck, keys: ["\(p).self_attn.k_proj.bias"], want: [d]) ?? [Float](repeating: 0, count: d)
            let vB = try loadOptionalTensor(ck, keys: ["\(p).self_attn.v_proj.bias"], want: [d]) ?? [Float](repeating: 0, count: d)
            blks.append(QWHyV4VisionBlockWeights(
                ln1G: try ck.f32("\(p).input_layernorm.weight", want: [d]),
                ln1B: try loadOptionalTensor(ck, keys: ["\(p).input_layernorm.bias"], want: [d]) ?? [Float](repeating: 0, count: d),
                qkvW: qW + kW + vW,
                qkvB: qB + kB + vB,
                oW: try ck.f32("\(p).self_attn.o_proj.weight", want: [d, d]),
                oB: try loadOptionalTensor(ck, keys: ["\(p).self_attn.o_proj.bias"], want: [d]) ?? [Float](repeating: 0, count: d),
                ln2G: try ck.f32("\(p).post_attention_layernorm.weight", want: [d]),
                ln2B: try loadOptionalTensor(ck, keys: ["\(p).post_attention_layernorm.bias"], want: [d]) ?? [Float](repeating: 0, count: d),
                fc1W: try ck.f32("\(p).mlp.dense_h_to_4h.weight", want: [mlp, d]),
                fc1B: try loadOptionalTensor(ck, keys: ["\(p).mlp.dense_h_to_4h.bias"], want: [mlp]) ?? [Float](repeating: 0, count: mlp),
                fc2W: try ck.f32("\(p).mlp.dense_4h_to_h.weight", want: [d, mlp]),
                fc2B: try loadOptionalTensor(ck, keys: ["\(p).mlp.dense_4h_to_h.bias"], want: [d]) ?? [Float](repeating: 0, count: d)
            ))
        }
        self.layers = blks

        let normKeys = ["perceive.norm.weight", "perceive.pre_norm.weight", "perceive.ln.weight"]
        let normKey = normKeys.first(where: { ck.has($0) }) ?? normKeys[0]
        let normLen = ck.shape(normKey)?.first ?? merged
        self.preNormBeforeMerge = (normLen == d)
        self.projNormW = try ck.f32(normKey, want: [normLen])

        let conv0Key = "perceive.proj.0.weight"
        let conv2Key = "perceive.proj.2.weight"
        if ck.has(conv0Key), let s0 = ck.shape(conv0Key), s0.count == 4 {
            let mid = s0[0]
            self.convMerge = true
            self.projMid = mid
            self.projFC1W = try ck.f32(conv0Key, want: s0)
            self.projFC1B = try loadOptionalTensor(ck, keys: ["perceive.proj.0.bias"], want: [mid])
            let s2 = ck.shape(conv2Key) ?? [outD, mid, 1, 1]
            self.projFC2W = try ck.f32(conv2Key, want: s2)
            self.projFC2B = try loadOptionalTensor(ck, keys: ["perceive.proj.2.bias"], want: [outD])
        } else {
            self.convMerge = false
            let fc1Keys = ["perceive.fc1.weight", "perceive.linear_1.weight", "perceive.mlp.0.weight"]
            let fc2Keys = ["perceive.fc2.weight", "perceive.linear_2.weight", "perceive.mlp.2.weight"]
            let fc1Key = fc1Keys.first(where: { ck.has($0) }) ?? fc1Keys[0]
            let mid = ck.shape(fc1Key)?.first ?? merged
            self.projMid = mid
            self.projFC1W = try ck.f32(fc1Key, want: [mid, merged])
            self.projFC1B = try loadOptionalTensor(
                ck, keys: ["perceive.fc1.bias", "perceive.linear_1.bias", "perceive.mlp.0.bias"], want: [mid])
            self.projFC2W = try loadFirstTensor(ck, keys: fc2Keys, want: [outD, mid])
            self.projFC2B = try loadOptionalTensor(
                ck, keys: ["perceive.fc2.bias", "perceive.linear_2.bias", "perceive.mlp.2.bias"], want: [outD])
        }
        ck.releaseBacking()
    }
}

public final class QWHyV4VisionRef: @unchecked Sendable {
    public let w: QWHyV4VisionWeights
    public init(weights: QWHyV4VisionWeights) { self.w = weights }

    public static func merge2x2(_ src: [Float], nH: Int, nW: Int, dim: Int, merge: Int) -> [Float] {
        let r = max(1, merge), lh = nH / r, lw = nW / r, outCols = r * r * dim
        var dst = [Float](repeating: 0, count: lh * lw * outCols)
        for br in 0..<lh {
            for bc in 0..<lw {
                let dBase = (br * lw + bc) * outCols
                var off = 0
                for sr in 0..<r {
                    for sc in 0..<r {
                        let sBase = ((br * r + sr) * nW + (bc * r + sc)) * dim
                        dst.replaceSubrange((dBase + off)..<(dBase + off + dim), with: src[sBase..<(sBase + dim)])
                        off += dim
                    }
                }
            }
        }
        return dst
    }

    private static func rmsNormRows(_ x: [Float], gamma: [Float], rows: Int, dim: Int, eps: Float) -> [Float] {
        var out = [Float](repeating: 0, count: rows * dim)
        for r in 0..<rows {
            let b = r * dim
            var ss: Float = 0
            for d in 0..<dim { ss += x[b + d] * x[b + d] }
            let rstd = 1.0 / (ss / Float(dim) + eps).squareRoot()
            for d in 0..<dim { out[b + d] = x[b + d] * rstd * gamma[d] }
        }
        return out
    }

    public func encode(
        patches: [Float], plan: QWVisionGridPlan, posIds: [Int32], bins: QWVisionRef.InterpBins? = nil
    ) -> [Float] {
        let c = w.config
        let d = c.dim, mlp = c.mlpInner, outD = c.outDim, nPatch = plan.nPatch
        let nH = plan.thw.h, nW = plan.thw.w, merge = max(1, c.merge)
        let nTok = (nH / merge) * (nW / merge)
        guard nPatch > 0, nTok > 0 else { return [] }

        let invFreq = QWDeepSeekV41VisionRef.buildInvFreqs(headDim: c.headDim, ropeTheta: c.ropeTheta)
        var s = [Float](repeating: 0, count: nPatch * d)
        runLinearProj(out: &s, x: patches, rows: nPatch, w: w.patchW, bias: w.patchB, nOut: d, nIn: c.patchChannels)
        if let pe = w.posEmbed, let bins, bins.nPatch == nPatch {
            let numPos = pe.count / d
            let vDim = vDSP_Length(d)
            for p in 0..<nPatch {
                for ch in 0..<4 {
                    let idx = Int(bins.idx[p * 4 + ch])
                    guard idx >= 0, idx < numPos else { continue }
                    var wc = bins.wgt[p * 4 + ch]
                    s.withUnsafeMutableBufferPointer { sb in
                        pe.withUnsafeBufferPointer { pb in
                            vDSP_vsma(pb.baseAddress! + idx * d, 1, &wc,
                                      sb.baseAddress! + p * d, 1, sb.baseAddress! + p * d, 1, vDim)
                        }
                    }
                }
            }
        }
        var normed = [Float](repeating: 0, count: nPatch * d)
        var qkv = [Float](repeating: 0, count: nPatch * 3 * d)
        var attnOut = [Float](repeating: 0, count: nPatch * d)
        var branch = [Float](repeating: 0, count: nPatch * d)
        var h1 = [Float](repeating: 0, count: nPatch * mlp)
        let ropeCS = build2DRoPECosSin(posIds: posIds, invFreq: invFreq, nPatch: nPatch, spatial: c.spatial, invFreqCount: c.invFreqCount)

        for blk in w.layers {
            qwLayerNorm(s, into: &normed, gamma: blk.ln1G, beta: blk.ln1B, rows: nPatch, dim: d, eps: c.eps)
            runLinearProj(out: &qkv, x: normed, rows: nPatch, w: blk.qkvW, bias: blk.qkvB, nOut: 3 * d, nIn: d)
            var q = [Float](repeating: 0, count: nPatch * d)
            var k = [Float](repeating: 0, count: nPatch * d)
            var v = [Float](repeating: 0, count: nPatch * d)
            for p in 0..<nPatch {
                let s0 = p * 3 * d
                q.replaceSubrange((p * d)..<((p + 1) * d), with: qkv[s0..<(s0 + d)])
                k.replaceSubrange((p * d)..<((p + 1) * d), with: qkv[(s0 + d)..<(s0 + 2 * d)])
                v.replaceSubrange((p * d)..<((p + 1) * d), with: qkv[(s0 + 2 * d)..<(s0 + 3 * d)])
            }
            runBidirectionalGQAAttn(
                qBuf: q, kBuf: k, vBuf: v, out: &attnOut,
                nSeq: nPatch, heads: c.heads, kvHeads: c.heads, headDim: c.headDim, ropeCosSin: ropeCS
            )
            runLinearProj(out: &branch, x: attnOut, rows: nPatch, w: blk.oW, bias: blk.oB, nOut: d, nIn: d)
            addRowInto(&s, src: branch)

            qwLayerNorm(s, into: &normed, gamma: blk.ln2G, beta: blk.ln2B, rows: nPatch, dim: d, eps: c.eps)
            runLinearProj(out: &h1, x: normed, rows: nPatch, w: blk.fc1W, bias: blk.fc1B, nOut: mlp, nIn: d)
            for i in 0..<h1.count { h1[i] = qwGeluErf(h1[i]) }
            runLinearProj(out: &branch, x: h1, rows: nPatch, w: blk.fc2W, bias: blk.fc2B, nOut: d, nIn: mlp)
            addRowInto(&s, src: branch)
        }
        let normMerged: [Float]
        if w.preNormBeforeMerge {
            let preNormed = Self.rmsNormRows(s, gamma: w.projNormW, rows: nPatch, dim: d, eps: c.projectorNormEps)
            normMerged = w.convMerge
                ? QWDeepSeekV41VisionRef.unfoldChannelOuter(preNormed, nH: nH, nW: nW, dim: d, merge: merge)
                : Self.merge2x2(preNormed, nH: nH, nW: nW, dim: d, merge: merge)
        } else {
            let merged = w.convMerge
                ? QWDeepSeekV41VisionRef.unfoldChannelOuter(s, nH: nH, nW: nW, dim: d, merge: merge)
                : Self.merge2x2(s, nH: nH, nW: nW, dim: d, merge: merge)
            normMerged = Self.rmsNormRows(merged, gamma: w.projNormW, rows: nTok, dim: c.merged, eps: c.projectorNormEps)
        }
        var midOut = [Float](repeating: 0, count: nTok * w.projMid)
        runLinearProj(out: &midOut, x: normMerged, rows: nTok, w: w.projFC1W, bias: w.projFC1B, nOut: w.projMid, nIn: c.merged)
        for i in 0..<midOut.count { midOut[i] = qwGeluErf(midOut[i]) }
        var out = [Float](repeating: 0, count: nTok * outD)
        runLinearProj(out: &out, x: midOut, rows: nTok, w: w.projFC2W, bias: w.projFC2B, nOut: outD, nIn: w.projMid)
        return out
    }

    private func build2DRoPECosSin(posIds: [Int32], invFreq: [Float], nPatch: Int, spatial: Int, invFreqCount: Int) -> (cos: [Float], sin: [Float]) {
        var cs = [Float](repeating: 1, count: nPatch * spatial)
        var sn = [Float](repeating: 0, count: nPatch * spatial)
        for p in 0..<nPatch {
            let py = Float(posIds[p * 2]), px = Float(posIds[p * 2 + 1])
            let base = p * spatial
            for j in 0..<invFreqCount {
                let ay = py * invFreq[j], ax = px * invFreq[j]
                cs[base + j] = cos(ay); sn[base + j] = sin(ay)
                cs[base + invFreqCount + j] = cos(ax); sn[base + invFreqCount + j] = sin(ax)
            }
        }
        return (cs, sn)
    }
}

extension QWVisionMetalBackend {
    struct HyV4BlockTensors: Sendable {
        let ln1G: QWTensorValue, ln1B: QWTensorValue
        let ln2G: QWTensorValue, ln2B: QWTensorValue
        let qkvW: QWTensorValue, qkvB: QWTensorValue
        let oW: QWTensorValue, oB: QWTensorValue
        let fc1W: QWTensorValue, fc1B: QWTensorValue
        let fc2W: QWTensorValue, fc2B: QWTensorValue
    }

    struct HyV4MetalWeights: @unchecked Sendable {
        let buffer: any MTLBuffer
        let patchW: QWTensorValue, patchB: QWTensorValue
        let posEmbed: QWTensorValue?, posEmbedCount: Int
        let layers: [HyV4BlockTensors]
        let projNormW: QWTensorValue
        let preNormBeforeMerge: Bool
        let convMerge: Bool
        let projFC1W: QWTensorValue, projFC1B: QWTensorValue?
        let projFC2W: QWTensorValue, projFC2B: QWTensorValue?
        let invFreq: QWTensorValue
        let projMid: Int, outDim: Int
    }

    static func packHyV4(_ w: QWHyV4VisionWeights, device: any MTLDevice) throws -> HyV4MetalWeights {
        let c = w.config
        let d = c.dim, mlp = c.mlpInner, pc = c.patchChannels, merged = c.merged, outD = c.outDim
        let normDim = w.projNormW.count
        let peCount = w.posEmbed?.count ?? 0
        let invFreqs = QWDeepSeekV41VisionRef.buildInvFreqs(headDim: c.headDim, ropeTheta: c.ropeTheta)
        var bytes = qwAlignUp(d * pc * 2) + qwAlignUp(d * 2) + (peCount > 0 ? qwAlignUp(peCount * 2) : 0)
            + qwAlignUp(normDim * 2) + qwAlignUp(invFreqs.count * 4)
        bytes += qwAlignUp(w.projMid * merged * 2) + qwAlignUp(w.projMid * 2) + qwAlignUp(outD * w.projMid * 2) + qwAlignUp(outD * 2)
        bytes += w.layers.count * (
            qwAlignUp(d * 2) * 4 + qwAlignUp(3 * d * d * 2) + qwAlignUp(3 * d * 2)
            + qwAlignUp(d * d * 2) + qwAlignUp(d * 2)
            + qwAlignUp(mlp * d * 2) + qwAlignUp(mlp * 2) + qwAlignUp(d * mlp * 2) + qwAlignUp(d * 2)
        )
        guard let buf = device.makeBuffer(length: max(256, bytes), options: .storageModeShared) else {
            throw QWHalError.noDevice
        }
        let sub = QWSubAllocator(region: QWMRegion(buffer: buf, base: 0, length: buf.length))
        func opt(_ v: [Float]?, _ n: Int) throws -> QWTensorValue? {
            guard let v else { return nil }
            return try uploadF16(v, expectedCount: n, sub: sub)
        }
        let patchWT = try uploadF16(w.patchW, expectedCount: d * pc, sub: sub)
        let patchBT = try uploadF16(w.patchB, expectedCount: d, sub: sub)
        let posEmbedT = try opt(w.posEmbed, peCount)
        let layers = try w.layers.map { blk in
            HyV4BlockTensors(
                ln1G: try uploadF16(blk.ln1G, expectedCount: d, sub: sub),
                ln1B: try uploadF16(blk.ln1B, expectedCount: d, sub: sub),
                ln2G: try uploadF16(blk.ln2G, expectedCount: d, sub: sub),
                ln2B: try uploadF16(blk.ln2B, expectedCount: d, sub: sub),
                qkvW: try uploadF16(blk.qkvW, expectedCount: 3 * d * d, sub: sub),
                qkvB: try uploadF16(blk.qkvB, expectedCount: 3 * d, sub: sub),
                oW: try uploadF16(blk.oW, expectedCount: d * d, sub: sub),
                oB: try uploadF16(blk.oB, expectedCount: d, sub: sub),
                fc1W: try uploadF16(blk.fc1W, expectedCount: mlp * d, sub: sub),
                fc1B: try uploadF16(blk.fc1B, expectedCount: mlp, sub: sub),
                fc2W: try uploadF16(blk.fc2W, expectedCount: d * mlp, sub: sub),
                fc2B: try uploadF16(blk.fc2B, expectedCount: d, sub: sub)
            )
        }
        let projNormWT = try uploadF16(w.projNormW, expectedCount: normDim, sub: sub)
        let fc1WT = try uploadF16(w.projFC1W, expectedCount: w.projMid * merged, sub: sub)
        let fc1BT = try opt(w.projFC1B, w.projMid)
        let fc2WT = try uploadF16(w.projFC2W, expectedCount: outD * w.projMid, sub: sub)
        let fc2BT = try opt(w.projFC2B, outD)
        let invT = try sub.allocate(QWTensorShape([invFreqs.count], .f32))
        writePODArray(invFreqs, into: invT)
        return HyV4MetalWeights(
            buffer: buf, patchW: patchWT, patchB: patchBT,
            posEmbed: posEmbedT, posEmbedCount: peCount / max(1, d), layers: layers,
            projNormW: projNormWT, preNormBeforeMerge: w.preNormBeforeMerge, convMerge: w.convMerge,
            projFC1W: fc1WT, projFC1B: fc1BT, projFC2W: fc2WT, projFC2B: fc2BT,
            invFreq: invT, projMid: w.projMid, outDim: outD)
    }

    func runHyV4Locked(
        hal: QWHal, pipelines: Pipelines, w: HyV4MetalWeights,
        patches: [Float], grid: QWVisionGridPlan, posIds: [Int32], bins: QWVisionRef.InterpBins
    ) throws -> [Float] {
        let c = config
        let nH = grid.thw.h, nW = grid.thw.w, nPatch = grid.nPatch
        let d = c.dim, mlp = c.mlpInner, merge = max(1, c.merge), outD = w.outDim
        let lh = nH / merge, lw = nW / merge, nTok = lh * lw
        let workACount = max(nPatch * max(3 * d, mlp), nTok * w.projMid)
        let total = qwAlignUp(nPatch * c.patchChannels * 2) + qwAlignUp(nPatch * 2 * 4) + qwAlignUp(8)
            + qwAlignUp(nPatch * 4 * 4) + qwAlignUp(nPatch * 4 * 4)
            + qwAlignUp(nPatch * d * 2) * 3 + qwAlignUp(workACount * 2)
            + qwAlignUp(nTok * c.merged * 2) * 2 + qwAlignUp(nTok * outD * 2)
        let region = try ensureScratchLocked(device: hal.device, totalBytes: total)
        let sub = QWSubAllocator(region: region)
        let patchesT = try sub.allocate(QWTensorShape([nPatch * c.patchChannels], .f16))
        let posT = try sub.allocate(QWTensorShape([nPatch * 2], .i32))
        let cuT = try sub.allocate(QWTensorShape([2], .i32))
        let binsIdxT = try sub.allocate(QWTensorShape([nPatch * 4], .i32))
        let binsWgtT = try sub.allocate(QWTensorShape([nPatch * 4], .f32))
        let sT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let normedT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let attnOutT = try sub.allocate(QWTensorShape([nPatch * d], .f16))
        let workAT = try sub.allocate(QWTensorShape([workACount], .f16))
        let mergedT = try sub.allocate(QWTensorShape([nTok * c.merged], .f16))
        let mergedNormT = try sub.allocate(QWTensorShape([nTok * c.merged], .f16))
        let outT = try sub.allocate(QWTensorShape([nTok * outD], .f16))

        Self.writeF16(patches, into: patchesT)
        Self.writePODArray(posIds, into: posT)
        Self.writePODArray([Int32(0), Int32(nPatch)], into: cuT)
        if w.posEmbed != nil && bins.nPatch == nPatch {
            Self.writePODArray(bins.idx, into: binsIdxT)
            Self.writePODArray(bins.wgt, into: binsWgtT)
        }

        let scale = Float(1.0 / Double(c.headDim).squareRoot())
        guard let (cb1, enc1) = hal.begin() else { throw QWHalError.noDevice }
        encodeGemm(enc1, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: patchesT, w: w.patchW,
                   bias: w.patchB, residual: nil, y: sT, m: nPatch, n: d, k: c.patchChannels)
        if let peT = w.posEmbed, bins.nPatch == nPatch {
            encodePosEmbed(enc1, pso: pipelines.posEmbed, s: sT, posEmbed: peT,
                           binsIdx: binsIdxT, binsWgt: binsWgtT, nPatch: nPatch, dim: d, numPos: w.posEmbedCount)
        }
        for blk in w.layers {
            encodeLayerNorm(enc1, pso: pipelines.layernorm, x: sT, gamma: blk.ln1G, beta: blk.ln1B,
                            out: normedT, rows: nPatch, dim: d, eps: c.eps)
            encodeGemm(enc1, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: blk.qkvW,
                       bias: blk.qkvB, residual: nil, y: workAT, m: nPatch, n: 3 * d, k: d)
            encodeRoPE(enc1, pso: pipelines.ropeQkv, qkv: workAT, posIds: posT, invFreq: w.invFreq,
                       nPatch: nPatch, heads: c.heads, headDim: c.headDim, dim: d, invFreqCount: c.invFreqCount)
            encodeFlashAttn(enc1, pso: pipelines.flashAttn, psoNax: pipelines.flashAttnNax, qkv: workAT, out: attnOutT,
                            cuSeqlens: cuT, numSegs: 1, maxSegLen: nPatch, heads: c.heads,
                            headDim: c.headDim, dim: d, scale: scale)
            encodeGemm(enc1, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: attnOutT, w: blk.oW,
                       bias: blk.oB, residual: sT, y: sT, m: nPatch, n: d, k: d)
            encodeLayerNorm(enc1, pso: pipelines.layernorm, x: sT, gamma: blk.ln2G, beta: blk.ln2B,
                            out: normedT, rows: nPatch, dim: d, eps: c.eps)
            encodeGemm(enc1, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: normedT, w: blk.fc1W,
                       bias: blk.fc1B, residual: nil, y: workAT, m: nPatch, n: mlp, k: d)
            encodeGelu(enc1, pso: pipelines.geluErf, x: workAT, count: nPatch * mlp)
            encodeGemm(enc1, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: blk.fc2W,
                       bias: blk.fc2B, residual: sT, y: sT, m: nPatch, n: d, k: mlp)
        }
        if w.preNormBeforeMerge {
            encodeRMSNorm(enc1, pso: pipelines.rmsnorm, x: sT, gamma: w.projNormW, out: normedT,
                          rows: nPatch, heads: 1, headDim: d, colOffset: 0, rowStride: d, eps: c.projectorNormEps)
        }
        hal.end(cb1, enc1); cb1.waitUntilCompleted()
        if let err = cb1.error { throw err }

        // Spatial merge into [lh * lw, merge * merge * d] (channel-outer for Conv2d proj.0).
        let srcT = w.preNormBeforeMerge ? normedT : sT
        let srcPtr = srcT.region.pointer.advanced(by: srcT.offset).assumingMemoryBound(to: UInt16.self)
        let dstPtr = mergedT.region.pointer.advanced(by: mergedT.offset).assumingMemoryBound(to: UInt16.self)
        let outCols = c.merged
        let r2 = merge * merge
        for br in 0..<lh {
            for bc in 0..<lw {
                let dBase = (br * lw + bc) * outCols
                if w.convMerge {
                    for sr in 0..<merge {
                        for sc in 0..<merge {
                            let sBase = ((br * merge + sr) * nW + (bc * merge + sc)) * d
                            let subOff = sr * merge + sc
                            for ch in 0..<d {
                                dstPtr[dBase + ch * r2 + subOff] = srcPtr[sBase + ch]
                            }
                        }
                    }
                } else {
                    var off = 0
                    for sr in 0..<merge {
                        for sc in 0..<merge {
                            let sBase = ((br * merge + sr) * nW + (bc * merge + sc)) * d
                            dstPtr.advanced(by: dBase + off).update(from: srcPtr.advanced(by: sBase), count: d)
                            off += d
                        }
                    }
                }
            }
        }

        guard let (cb2, enc2) = hal.begin() else { throw QWHalError.noDevice }
        let fc1Input: QWTensorValue
        if w.preNormBeforeMerge {
            fc1Input = mergedT
        } else {
            encodeRMSNorm(enc2, pso: pipelines.rmsnorm, x: mergedT, gamma: w.projNormW, out: mergedNormT,
                          rows: nTok, heads: 1, headDim: outCols, colOffset: 0, rowStride: outCols, eps: c.projectorNormEps)
            fc1Input = mergedNormT
        }
        encodeGemm(enc2, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: fc1Input, w: w.projFC1W,
                   bias: w.projFC1B, residual: nil, y: workAT, m: nTok, n: w.projMid, k: outCols)
        encodeGelu(enc2, pso: pipelines.geluErf, x: workAT, count: nTok * w.projMid)
        encodeGemm(enc2, pso: pipelines.gemm, psoNax: pipelines.gemmNax, x: workAT, w: w.projFC2W,
                   bias: w.projFC2B, residual: nil, y: outT, m: nTok, n: outD, k: w.projMid)
        hal.end(cb2, enc2); cb2.waitUntilCompleted()
        if let err = cb2.error { throw err }
        return Self.readF16(from: outT, count: nTok * outD)
    }
}
