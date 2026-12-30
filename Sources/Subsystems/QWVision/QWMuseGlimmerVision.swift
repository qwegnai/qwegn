// QWMuseGlimmerVision.swift — Muse-Glimmer ViT-G/14 (linear patch embed, ij-order pos interp,
// 2D axial RoPE, window/full attention, pixel_shuffle, GELU adapter, unit perception RMSNorm).
import Accelerate
import Foundation
import QWCore

public struct QWMuseGlimmerBlockWeights: Sendable {
    public let norm1W: [Float], norm1B: [Float]
    public let norm2W: [Float], norm2B: [Float]
    public let qW: [Float], qB: [Float]
    public let kW: [Float], kB: [Float]
    public let vW: [Float], vB: [Float]
    public let projW: [Float], projB: [Float]
    public let fc1W: [Float], fc1B: [Float]
    public let fc2W: [Float], fc2B: [Float]
}

public struct QWMuseGlimmerVisionWeights: Sendable {
    public let config: QWVisionConfig
    public let patchEmbW: [Float]
    public let posEmbTable: [Float]
    public let lnPreW: [Float], lnPreB: [Float]
    public let lnPostW: [Float], lnPostB: [Float]
    public let layers: [QWMuseGlimmerBlockWeights]
    public let adapterFc1W: [Float]
    public let adapterFc2W: [Float]
    public let projectionW: [Float]
    public let adapterHidden: Int
    public let visionOutHidden: Int

    public var residentBytes: Int {
        var count: Int = patchEmbW.count + posEmbTable.count
        count += lnPreW.count + lnPreB.count
        count += lnPostW.count + lnPostB.count
        count += adapterFc1W.count + adapterFc2W.count
        count += projectionW.count
        for l in layers {
            count += l.norm1W.count + l.norm1B.count
            count += l.norm2W.count + l.norm2B.count
            count += l.qW.count + l.qB.count
            count += l.kW.count + l.kB.count
            count += l.vW.count + l.vB.count
            count += l.projW.count + l.projB.count
            count += l.fc1W.count + l.fc1B.count
            count += l.fc2W.count + l.fc2B.count
        }
        return count * MemoryLayout<Float>.stride
    }

    init(checkpoint ck: QWVisionCheckpoint) throws {
        let c = ck.config
        let d = c.dim, mlp = c.mlpInner, merged = c.merged, outD = c.outDim
        let adapterH = c.projectionHiddenDim > 0 ? c.projectionHiddenDim : outD
        self.config = c
        self.adapterHidden = adapterH
        self.visionOutHidden = merged
        self.patchEmbW = try loadFirstTensor(ck, keys: [
            "patch_embedder.patch_embedding.weight", "patch_embedding.weight"
        ], want: nil)
        self.posEmbTable = try loadFirstTensor(ck, keys: [
            "patch_embedder.position_embedding_table.weight", "position_embedding_table.weight"
        ], want: [c.numPosEmbeds, d])
        self.lnPreW = try loadFirstTensor(ck, keys: ["ln_pre.weight"], want: [d])
        self.lnPreB = try loadFirstTensor(ck, keys: ["ln_pre.bias"], want: [d])
        self.lnPostW = try loadFirstTensor(ck, keys: ["ln_post.weight"], want: [d])
        self.lnPostB = try loadFirstTensor(ck, keys: ["ln_post.bias"], want: [d])
        var blks: [QWMuseGlimmerBlockWeights] = []
        blks.reserveCapacity(c.depth)
        for i in 0..<c.depth {
            let p = "layers.\(i)"
            blks.append(QWMuseGlimmerBlockWeights(
                norm1W: try loadFirstTensor(ck, keys: ["\(p).norm1.weight"], want: [d]),
                norm1B: try loadFirstTensor(ck, keys: ["\(p).norm1.bias"], want: [d]),
                norm2W: try loadFirstTensor(ck, keys: ["\(p).norm2.weight"], want: [d]),
                norm2B: try loadFirstTensor(ck, keys: ["\(p).norm2.bias"], want: [d]),
                qW: try loadFirstTensor(ck, keys: ["\(p).attn.q_proj.weight"], want: [d, d]),
                qB: try loadFirstTensor(ck, keys: ["\(p).attn.q_proj.bias"], want: [d]),
                kW: try loadFirstTensor(ck, keys: ["\(p).attn.k_proj.weight"], want: [d, d]),
                kB: try loadFirstTensor(ck, keys: ["\(p).attn.k_proj.bias"], want: [d]),
                vW: try loadFirstTensor(ck, keys: ["\(p).attn.v_proj.weight"], want: [d, d]),
                vB: try loadFirstTensor(ck, keys: ["\(p).attn.v_proj.bias"], want: [d]),
                projW: try loadFirstTensor(ck, keys: ["\(p).attn.proj.weight"], want: [d, d]),
                projB: try loadFirstTensor(ck, keys: ["\(p).attn.proj.bias"], want: [d]),
                fc1W: try loadFirstTensor(ck, keys: ["\(p).mlp.fc1.weight"], want: [mlp, d]),
                fc1B: try loadFirstTensor(ck, keys: ["\(p).mlp.fc1.bias"], want: [mlp]),
                fc2W: try loadFirstTensor(ck, keys: ["\(p).mlp.fc2.weight"], want: [d, mlp]),
                fc2B: try loadFirstTensor(ck, keys: ["\(p).mlp.fc2.bias"], want: [d])
            ))
        }
        self.layers = blks
        self.adapterFc1W = try loadFirstTensor(ck, keys: ["vision_adapter.fc1.weight"], want: [adapterH, merged])
        self.adapterFc2W = try loadFirstTensor(ck, keys: ["vision_adapter.fc2.weight"], want: [adapterH, adapterH])
        self.projectionW = try loadFirstTensor(ck, keys: ["vision_projection.weight"], want: [outD, adapterH])
    }

    var patchInputChannels: Int {
        config.dim > 0 ? (patchEmbW.count / config.dim) : 0
    }
}

public final class QWMuseGlimmerVisionRef: @unchecked Sendable {
    public let w: QWMuseGlimmerVisionWeights
    public init(weights: QWMuseGlimmerVisionWeights) { self.w = weights }

    /// Bilinear interpolation (`align_corners=False, padding=zeros`) over a `[posSide, posSide, dim]` table.
    static func interpolatePosEmbeds(
        table: [Float],
        posSide: Int,
        dim: Int,
        gridH: Int,
        gridW: Int,
        posIds: [Int32],
        useIJOrder: Bool = true
    ) -> [Float] {
        let nPatch = posIds.count / 2
        var out = [Float](repeating: 0, count: nPatch * dim)
        let s = Float(posSide)
        for p in 0..<nPatch {
            let r = Int(posIds[p * 2])
            let c = Int(posIds[p * 2 + 1])
            let ny = (Float(r) + 0.5) / Float(gridH) * s - 0.5
            let nx = (Float(c) + 0.5) / Float(gridW) * s - 0.5
            let sy = useIJOrder ? ny : nx
            let sx = useIJOrder ? nx : ny
            let y0 = Int(floorf(sy)), x0 = Int(floorf(sx))
            let fy = sy - Float(y0), fx = sx - Float(x0)
            let dstBase = p * dim
            let ys = [(y0, 1.0 - fy), (y0 + 1, fy)]
            let xs = [(x0, 1.0 - fx), (x0 + 1, fx)]
            for (yy, wy) in ys where yy >= 0 && yy < posSide {
                for (xx, wx) in xs where xx >= 0 && xx < posSide {
                    let wgt = wy * wx
                    let srcBase = (yy * posSide + xx) * dim
                    for d in 0..<dim {
                        out[dstBase + d] += wgt * table[srcBase + d]
                    }
                }
            }
        }
        return out
    }

    static func buildWindowLayout(
        t: Int,
        gridH: Int,
        gridW: Int,
        winSide: Int,
        posIds: [Int32]
    ) -> (windowOrder: [Int], cuWindow: [Int32], cuFull: [Int32], winSlotOfRaster: [Int32]) {
        let perFrame = max(1, gridH * gridW)
        let nPatch = posIds.count / 2
        let win = max(1, winSide)
        struct Entry { let patch: Int; let frame: Int; let wh: Int; let ww: Int; let lr: Int; let lc: Int; let r: Int; let c: Int }
        var entries: [Entry] = []
        entries.reserveCapacity(nPatch)
        for p in 0..<nPatch {
            let f = p / perFrame
            let r = Int(posIds[p * 2])
            let c = Int(posIds[p * 2 + 1])
            entries.append(Entry(patch: p, frame: f, wh: r / win, ww: c / win, lr: r % win, lc: c % win, r: r, c: c))
        }
        entries.sort { a, b in
            if a.frame != b.frame { return a.frame < b.frame }
            if a.wh != b.wh { return a.wh < b.wh }
            if a.ww != b.ww { return a.ww < b.ww }
            if a.lr != b.lr { return a.lr < b.lr }
            return a.lc < b.lc
        }
        var windowOrder: [Int] = []
        windowOrder.reserveCapacity(nPatch)
        var cuWindow: [Int32] = [0]
        var winSlotOfRaster = [Int32](repeating: 0, count: t * perFrame)
        var lastKey: (Int, Int, Int)? = nil
        for (slot, e) in entries.enumerated() {
            let key = (e.frame, e.wh, e.ww)
            if let prev = lastKey, prev != key {
                cuWindow.append(Int32(slot))
            }
            lastKey = key
            windowOrder.append(e.patch)
            let rasterIdx = e.frame * perFrame + e.r * gridW + e.c
            if rasterIdx >= 0 && rasterIdx < winSlotOfRaster.count {
                winSlotOfRaster[rasterIdx] = Int32(slot)
            }
        }
        if cuWindow.last != Int32(nPatch) {
            cuWindow.append(Int32(nPatch))
        }
        var cuFull: [Int32] = [0]
        for f in 0..<t {
            let next = Int32(min(nPatch, (f + 1) * perFrame))
            if next > cuFull.last! { cuFull.append(next) }
        }
        return (windowOrder, cuWindow, cuFull, winSlotOfRaster)
    }

    static func isFullAttentionLayer(_ idx: Int, config: QWVisionConfig) -> Bool {
        if idx < config.visionLayerTypes.count {
            return config.visionLayerTypes[idx] == "full_attention"
        }
        return (idx + 1) % 4 == 0 || idx == config.depth - 1
    }

    static func buildInvFreqs2D(headDim: Int, ropeTheta: Double) -> [Float] {
        let half = max(2, headDim / 2)
        let quarter = max(1, half / 2)
        var inv = [Float](repeating: 0, count: quarter)
        for i in 0..<quarter {
            inv[i] = Float(1.0 / pow(ropeTheta, Double(2 * i) / Double(half)))
        }
        return inv
    }

    static func unitRMSNorm(_ x: inout [Float], rows: Int, dim: Int, eps: Float) {
        for r in 0..<rows {
            let base = r * dim
            var sq: Float = 0
            for c in 0..<dim { let v = x[base + c]; sq += v * v }
            let rstd = Float(1.0 / (Double(sq) / Double(dim) + Double(eps)).squareRoot())
            for c in 0..<dim { x[base + c] *= rstd }
        }
    }

    public func encode(patches: [Float], plan: QWVisionGridPlan, posIds: [Int32]) -> [Float] {
        let c = w.config
        let d = c.dim, mlp = c.mlpInner, nPatch = plan.nPatch
        let gt = max(1, plan.thw.t), gh = max(1, plan.thw.h), gw = max(1, plan.thw.w)
        let merge = max(1, c.merge), mSq = merge * merge, nToken = max(1, nPatch / mSq)
        let pc = max(1, w.patchInputChannels)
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
        let posEmbRaw = Self.interpolatePosEmbeds(
            table: w.posEmbTable, posSide: max(1, c.posSide), dim: d,
            gridH: gh, gridW: gw, posIds: posIds, useIJOrder: c.useIJPosEncoding)
        let layout = Self.buildWindowLayout(
            t: gt, gridH: gh, gridW: gw, winSide: max(1, c.posSide), posIds: posIds)
        var patchesWin = [Float](repeating: 0, count: nPatch * pc)
        var posEmbWin = [Float](repeating: 0, count: nPatch * d)
        var posIdsWin = [Int32](repeating: 0, count: nPatch * 2)
        for (slot, srcP) in layout.windowOrder.enumerated() {
            patchesWin.replaceSubrange((slot * pc)..<((slot + 1) * pc), with: normIn[(srcP * pc)..<((srcP + 1) * pc)])
            posEmbWin.replaceSubrange((slot * d)..<((slot + 1) * d), with: posEmbRaw[(srcP * d)..<((srcP + 1) * d)])
            posIdsWin[slot * 2] = posIds[srcP * 2]
            posIdsWin[slot * 2 + 1] = posIds[srcP * 2 + 1]
        }

        var s = [Float](repeating: 0, count: nPatch * d)
        runLinearProj(out: &s, x: patchesWin, rows: nPatch, w: w.patchEmbW, bias: nil, nOut: d, nIn: pc)
        for i in 0..<min(s.count, posEmbWin.count) { s[i] += posEmbWin[i] }

        var normed = [Float](repeating: 0, count: nPatch * d)
        qwLayerNorm(s, into: &normed, gamma: w.lnPreW, beta: w.lnPreB, rows: nPatch, dim: d, eps: c.eps)
        s = normed

        var q = [Float](repeating: 0, count: nPatch * d)
        var k = [Float](repeating: 0, count: nPatch * d)
        var v = [Float](repeating: 0, count: nPatch * d)
        var attnOut = [Float](repeating: 0, count: nPatch * d)
        var mid = [Float](repeating: 0, count: nPatch * mlp)
        let scale = Float(1.0 / Double(c.headDim).squareRoot())
        let invFreqs = Self.buildInvFreqs2D(headDim: c.headDim, ropeTheta: c.ropeTheta)

        for (layerIdx, blk) in w.layers.enumerated() {
            qwLayerNorm(s, into: &normed, gamma: blk.norm1W, beta: blk.norm1B, rows: nPatch, dim: d, eps: c.eps)
            runLinearProj(out: &q, x: normed, rows: nPatch, w: blk.qW, bias: blk.qB, nOut: d, nIn: d)
            runLinearProj(out: &k, x: normed, rows: nPatch, w: blk.kW, bias: blk.kB, nOut: d, nIn: d)
            runLinearProj(out: &v, x: normed, rows: nPatch, w: blk.vW, bias: blk.vB, nOut: d, nIn: d)
            applyAxial2DRoPE(q: &q, k: &k, posIds: posIdsWin, invFreqs: invFreqs,
                             nPatch: nPatch, heads: c.heads, headDim: c.headDim)
            let cu = Self.isFullAttentionLayer(layerIdx, config: c) ? layout.cuFull : layout.cuWindow
            runSegmentedAttn(q: q, k: k, v: v, out: &attnOut, cuSeqlens: cu,
                             heads: c.heads, headDim: c.headDim, scale: scale)
            runLinearProj(out: &normed, x: attnOut, rows: nPatch, w: blk.projW, bias: blk.projB, nOut: d, nIn: d)
            addRowInto(&s, src: normed)

            qwLayerNorm(s, into: &normed, gamma: blk.norm2W, beta: blk.norm2B, rows: nPatch, dim: d, eps: c.eps)
            runLinearProj(out: &mid, x: normed, rows: nPatch, w: blk.fc1W, bias: blk.fc1B, nOut: mlp, nIn: d, act: qwGeluErf)
            runLinearProj(out: &normed, x: mid, rows: nPatch, w: blk.fc2W, bias: blk.fc2B, nOut: d, nIn: mlp)
            addRowInto(&s, src: normed)
        }
        qwLayerNorm(s, into: &normed, gamma: w.lnPostW, beta: w.lnPostB, rows: nPatch, dim: d, eps: c.eps)

        var mergedBuf = [Float](repeating: 0, count: nToken * c.merged)
        let mH = max(1, gh / merge), mW = max(1, gw / merge)
        for f in 0..<gt {
            for br in 0..<mH {
                for bc in 0..<mW {
                    let tIdx = (f * mH + br) * mW + bc
                    for sr in 0..<merge {
                        for sc in 0..<merge {
                            let sub = sr * merge + sc
                            let r = br * merge + sr
                            let col = bc * merge + sc
                            let winSlot = Int(layout.winSlotOfRaster[f * gh * gw + r * gw + col])
                            let srcOff = winSlot * d
                            let dstBase = tIdx * c.merged
                            for ch in 0..<d {
                                mergedBuf[dstBase + ch * mSq + sub] = normed[srcOff + ch]
                            }
                        }
                    }
                }
            }
        }
        var a1 = [Float](repeating: 0, count: nToken * w.adapterHidden)
        var a2 = [Float](repeating: 0, count: nToken * w.adapterHidden)
        var out = [Float](repeating: 0, count: nToken * c.outDim)
        runLinearProj(out: &a1, x: mergedBuf, rows: nToken, w: w.adapterFc1W, bias: nil,
                      nOut: w.adapterHidden, nIn: c.merged, act: qwGeluErf)
        runLinearProj(out: &a2, x: a1, rows: nToken, w: w.adapterFc2W, bias: nil,
                      nOut: w.adapterHidden, nIn: w.adapterHidden, act: qwGeluErf)
        runLinearProj(out: &out, x: a2, rows: nToken, w: w.projectionW, bias: nil,
                      nOut: c.outDim, nIn: w.adapterHidden)
        Self.unitRMSNorm(&out, rows: nToken, dim: c.outDim, eps: c.eps)
        return out
    }

    private func applyAxial2DRoPE(
        q: inout [Float], k: inout [Float], posIds: [Int32], invFreqs: [Float],
        nPatch: Int, heads: Int, headDim: Int
    ) {
        let half = headDim / 2, quarter = invFreqs.count, d = heads * headDim
        for p in 0..<nPatch {
            // Upstream flips (h, w) -> (w + 1, h + 1) before axial 2D RoPE.
            let p0 = Float(posIds[p * 2 + 1] + 1), p1 = Float(posIds[p * 2] + 1)
            for h in 0..<heads {
                let rowBase = p * d + h * headDim
                for i in 0..<quarter {
                    let a0 = p0 * invFreqs[i], a1 = p1 * invFreqs[i]
                    let c0 = cosf(a0), s0 = sinf(a0), c1 = cosf(a1), s1 = sinf(a1)
                    let hx0 = rowBase + i, hx1 = hx0 + half
                    let qx0 = q[hx0], qx1 = q[hx1]; q[hx0] = qx0 * c0 - qx1 * s0; q[hx1] = qx1 * c0 + qx0 * s0
                    let kx0 = k[hx0], kx1 = k[hx1]; k[hx0] = kx0 * c0 - kx1 * s0; k[hx1] = kx1 * c0 + kx0 * s0
                    let hy0 = rowBase + quarter + i, hy1 = hy0 + half
                    let qy0 = q[hy0], qy1 = q[hy1]; q[hy0] = qy0 * c1 - qy1 * s1; q[hy1] = qy1 * c1 + qy0 * s1
                    let ky0 = k[hy0], ky1 = k[hy1]; k[hy0] = ky0 * c1 - ky1 * s1; k[hy1] = ky1 * c1 + ky0 * s1
                }
            }
        }
    }

    private func runSegmentedAttn(
        q: [Float], k: [Float], v: [Float], out: inout [Float],
        cuSeqlens: [Int32], heads: Int, headDim: Int, scale: Float
    ) {
        let d = heads * headDim
        for seg in 0..<(cuSeqlens.count - 1) {
            let lo = Int(cuSeqlens[seg]), hi = Int(cuSeqlens[seg + 1])
            let segLen = hi - lo
            guard segLen > 0 else { continue }
            for h in 0..<heads {
                for qi in lo..<hi {
                    let qOff = qi * d + h * headDim
                    var scores = [Float](repeating: 0, count: segLen)
                    var mx: Float = -Float.greatestFiniteMagnitude
                    for ki in lo..<hi {
                        let kOff = ki * d + h * headDim
                        var dot: Float = 0
                        for j in 0..<headDim { dot += q[qOff + j] * k[kOff + j] }
                        let sc = dot * scale
                        scores[ki - lo] = sc
                        if sc > mx { mx = sc }
                    }
                    var sum: Float = 0
                    for idx in 0..<segLen { let e = expf(scores[idx] - mx); scores[idx] = e; sum += e }
                    let inv = sum > 0 ? (1.0 / sum) : 0
                    let oOff = qi * d + h * headDim
                    for j in 0..<headDim { out[oOff + j] = 0 }
                    for ki in lo..<hi {
                        let p = scores[ki - lo] * inv
                        let vOff = ki * d + h * headDim
                        for j in 0..<headDim { out[oOff + j] += p * v[vOff + j] }
                    }
                }
            }
        }
    }
}
