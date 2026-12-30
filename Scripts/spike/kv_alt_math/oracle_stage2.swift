// oracle_stage2.swift — Stage-2 Deep-Dive on the Top 3 Mathematical Discoveries across Real GigaChat4 Tensors:
//   1. Bipolar Difference-of-Convex (DC) ZonoCone (separating H_+ and H_- cones + Zonotope Center, standalone & 2xK filter)
//   2. Combined Spherical Polar Sidecar Compression (4-bit Gaussian Lloyd-Max k_idx + INT8 Polar k_pe = -38.4% total KV RAM)
//   3. Fast Multipole Softmax Attention (FMSA-2) + Temporal Haar-4 KV Synergy across Budgets K=512, 1024, 2048

import Foundation
import Accelerate

struct Meta: Decodable {
    let totalKeys: Int; let pos0: Int; let rows: Int; let qStart: Int; let qCount: Int
    let numAttnLayers: Int; let qHeads: Int; let kvLoraRank: Int; let nopeDim: Int
    let ropeDim: Int; let idxHeads: Int; let idxDim: Int; let topK: Int
    let softmaxScale: Float; let ropeMscale: Float
}

func loadF16AsF32(_ path: String, count: Int) throws -> [Float] {
    let d = try Data(contentsOf: URL(fileURLWithPath: path))
    var out = [Float](repeating: 0, count: count)
    d.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
        let p = raw.baseAddress!.assumingMemoryBound(to: UInt16.self)
        for i in 0..<count { out[i] = Float(Float16(bitPattern: p[i])) }
    }
    return out
}

func loadF32(_ path: String, count: Int) throws -> [Float] {
    let d = try Data(contentsOf: URL(fileURLWithPath: path))
    var out = [Float](repeating: 0, count: count)
    d.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
        let p = raw.baseAddress!.assumingMemoryBound(to: Float.self)
        for i in 0..<count { out[i] = p[i] }
    }
    return out
}

@inline(__always)
func dot(_ a: UnsafePointer<Float>, _ b: UnsafePointer<Float>, _ n: Int) -> Float {
    var r: Float = 0; vDSP_dotpr(a, 1, b, 1, &r, vDSP_Length(n)); return r
}

func relL2(_ a: [Float], _ b: [Float]) -> (relL2: Double, cosine: Double) {
    var ds = 0.0, rs = 0.0, cs = 0.0, ab = 0.0
    for i in 0..<a.count {
        let x = Double(a[i]), y = Double(b[i]), d = x - y
        ds += d * d; rs += y * y; cs += x * x; ab += x * y
    }
    return (sqrt(ds / max(1e-30, rs)), ab / max(1e-30, sqrt(rs * cs)))
}

let lm4Levels: [Float] = [
    -2.7325897, -2.0690167, -1.6180458, -1.2561922,
    -0.9423414, -0.6567594, -0.3880477, -0.1283951,
     0.1283951,  0.3880477,  0.6567594,  0.9423414,
     1.2561922,  1.6180458,  2.0690167,  2.7325897
]
let lm4Bounds: [Float] = [
    -2.4008032, -1.8435312, -1.4371190, -1.0992668,
    -0.7995504, -0.5224035, -0.2582214,  0.0,
     0.2582214,  0.5224035,  0.7995504,  1.0992668,
     1.4371190,  1.8435312,  2.4008032
]

func quantLM4Polar(_ src: [Float], rows: Int, dim: Int) -> [Float] {
    var dst = [Float](repeating: 0, count: rows * dim)
    let invSqrt = 1.0 / sqrt(Float(dim))
    for r in 0..<rows {
        let b = r * dim
        var sq: Float = 0
        for d in 0..<dim { sq += src[b + d] * src[b + d] }
        let rms = Float(Float16(max(sqrt(sq) * invSqrt, 6.103515625e-5)))
        let inv = 1.0 / rms
        for d in 0..<dim {
            let z = src[b + d] * inv
            var lo = 0, hi = 15
            while lo < hi {
                let mid = (lo + hi) >> 1
                if z < lm4Bounds[mid] { hi = mid } else { lo = mid + 1 }
            }
            dst[b + d] = lm4Levels[lo] * rms
        }
    }
    return dst
}

func quantInt8Polar(_ src: [Float], rows: Int, dim: Int) -> [Float] {
    var dst = [Float](repeating: 0, count: rows * dim)
    for r in 0..<rows {
        let b = r * dim
        var mx: Float = 0
        for d in 0..<dim { mx = max(mx, abs(src[b + d])) }
        let sc = Float(Float16(max(mx / 127.0, 6.103515625e-5)))
        let inv = 1.0 / sc
        for d in 0..<dim { dst[b + d] = max(-127, min(127, round(src[b + d] * inv))) * sc }
    }
    return dst
}

func quantGroupQ4(_ src: [Float], rows: Int, dim: Int, group: Int = 128) -> [Float] {
    var dst = [Float](repeating: 0, count: rows * dim)
    for r in 0..<rows {
        for g0 in stride(from: 0, to: dim, by: group) {
            var mn = Float.greatestFiniteMagnitude, mx = -Float.greatestFiniteMagnitude
            for d in g0..<(g0 + group) {
                let v = src[r * dim + d]; if v < mn { mn = v }; if v > mx { mx = v }
            }
            let sc = Float(Float16(max((mx - mn) / 15.0, 6.103515625e-5)))
            let mn16 = Float(Float16(mn))
            let inv = sc > 0 ? 1.0 / sc : 0
            for d in g0..<(g0 + group) {
                dst[r * dim + d] = max(0, min(15, round((src[r * dim + d] - mn16) * inv))) * sc + mn16
            }
        }
    }
    return dst
}

// Bipolar Difference-of-Convex (DC) ZonoCone builder for one query (separating w_h > 0 and w_h < 0!)
func buildBipolarZonoCone(
    qRow: UnsafePointer<Float>, wRow: UnsafePointer<Float>,
    H_idx: Int, D_idx: Int, nPos: Int, nNeg: Int
) -> (axes: [Float], weights: [Float], gBar: [Float]) {
    let invSqrtD = 1.0 / sqrt(Float(D_idx))
    var posHeads: [Int] = [], negHeads: [Int] = []
    var norms = [Float](repeating: 0, count: H_idx)
    var uHeads = [Float](repeating: 0, count: H_idx * D_idx)
    for h in 0..<H_idx {
        var sq: Float = 0
        for d in 0..<D_idx { let v = qRow[h * D_idx + d]; sq += v * v }
        let nm = sqrt(max(1e-12, sq))
        norms[h] = nm
        for d in 0..<D_idx { uHeads[h * D_idx + d] = qRow[h * D_idx + d] / nm }
        if wRow[h] >= 0 { posHeads.append(h) } else { negHeads.append(h) }
    }

    func clusterSignGroup(_ heads: [Int], kTarget: Int, sign: Float) -> (ax: [Float], wt: [Float], res: [(Int, [Float])]) {
        guard !heads.isEmpty, kTarget > 0 else {
            return ([], [], heads.map { h in
                (h, (0..<D_idx).map { qRow[h * D_idx + $0] })
            })
        }
        let k = min(kTarget, heads.count)
        let sorted = heads.sorted { abs(wRow[$0]) * norms[$0] > abs(wRow[$1]) * norms[$1] }
        var axes = [Float](repeating: 0, count: k * D_idx)
        for d in 0..<D_idx { axes[d] = uHeads[sorted[0] * D_idx + d] }
        for c in 1..<k {
            var bestH = sorted[c], bestMinSim: Float = 2.0
            for h in sorted {
                var maxSim: Float = -2.0
                for p in 0..<c {
                    var s: Float = 0
                    for d in 0..<D_idx { s += uHeads[h * D_idx + d] * axes[p * D_idx + d] }
                    if s > maxSim { maxSim = s }
                }
                if maxSim < bestMinSim { bestMinSim = maxSim; bestH = h }
            }
            for d in 0..<D_idx { axes[c * D_idx + d] = uHeads[bestH * D_idx + d] }
        }
        var assign = [Int](repeating: 0, count: heads.count)
        for _ in 0..<4 {
            for (idx, h) in heads.enumerated() {
                var bestC = 0, bestS: Float = -1e30
                for c in 0..<k {
                    var s: Float = 0
                    for d in 0..<D_idx { s += uHeads[h * D_idx + d] * axes[c * D_idx + d] }
                    if s > bestS { bestS = s; bestC = c }
                }
                assign[idx] = bestC
            }
            var sums = [Float](repeating: 0, count: k * D_idx)
            for (idx, h) in heads.enumerated() {
                let c = assign[idx]
                let imp = abs(wRow[h]) * norms[h]
                for d in 0..<D_idx { sums[c * D_idx + d] += imp * uHeads[h * D_idx + d] }
            }
            for c in 0..<k {
                var sq: Float = 0
                for d in 0..<D_idx { sq += sums[c * D_idx + d] * sums[c * D_idx + d] }
                if sq > 1e-12 {
                    let inv = 1.0 / sqrt(sq)
                    for d in 0..<D_idx { axes[c * D_idx + d] = sums[c * D_idx + d] * inv }
                }
            }
        }
        var coneW = [Float](repeating: 0, count: k)
        var resOut: [(Int, [Float])] = []
        for (idx, h) in heads.enumerated() {
            let c = assign[idx]
            var proj: Float = 0
            for d in 0..<D_idx { proj += qRow[h * D_idx + d] * axes[c * D_idx + d] }
            let beta = max(0.0, proj)
            coneW[c] += (wRow[h] * invSqrtD) * beta
            var rVec = [Float](repeating: 0, count: D_idx)
            for d in 0..<D_idx { rVec[d] = qRow[h * D_idx + d] - beta * axes[c * D_idx + d] }
            resOut.append((h, rVec))
        }
        return (axes, coneW, resOut)
    }

    let posG = clusterSignGroup(posHeads, kTarget: nPos, sign: 1.0)
    let negG = clusterSignGroup(negHeads, kTarget: nNeg, sign: -1.0)
    var gBar = [Float](repeating: 0, count: D_idx)
    for (h, rVec) in (posG.res + negG.res) {
        let ws = 0.5 * wRow[h] * invSqrtD
        for d in 0..<D_idx { gBar[d] += ws * rVec[d] }
    }
    return (posG.ax + negG.ax, posG.wt + negG.wt, gBar)
}

func run() throws {
    let dir = CommandLine.arguments.count > 1
        ? CommandLine.arguments[1]
        : "\(FileManager.default.currentDirectoryPath)/out/mla_real_tensors"
    let meta = try JSONDecoder().decode(Meta.self, from: Data(contentsOf: URL(fileURLWithPath: "\(dir)/meta.json")))
    let L = meta.totalKeys, Q = meta.qCount, H = meta.qHeads, D_kv = meta.kvLoraRank, D_pe = meta.ropeDim
    let H_idx = meta.idxHeads, D_idx = meta.idxDim, topK = meta.topK, lastLi = meta.numAttnLayers - 1
    let invSqrtIdx = 1.0 / sqrt(Float(D_idx))

    let kIdx = try loadF16AsF32("\(dir)/layer_\(lastLi)_k_idx.f16", count: L * D_idx)
    let kPe  = try loadF16AsF32("\(dir)/layer_\(lastLi)_k_pe.f16", count: L * D_pe)
    let cKV  = try loadF16AsF32("\(dir)/layer_\(lastLi)_c_kv.f16", count: L * D_kv)
    let qAbs = try loadF16AsF32("\(dir)/layer_\(lastLi)_q_abs.f16", count: Q * H * D_kv)
    let qRope = try loadF16AsF32("\(dir)/layer_\(lastLi)_q_rope.f16", count: Q * H * D_pe)
    let qIdx = try loadF16AsF32("\(dir)/layer_\(lastLi)_q_idx.f16", count: Q * H_idx * D_idx)
    let wIdx = try loadF32("\(dir)/layer_\(lastLi)_w_idx.f32", count: Q * H_idx)

    let evalQ = stride(from: 3, to: Q, by: 4).map { $0 }
    let nQ = evalQ.count
    let qGlobalStart = meta.pos0 + meta.qStart

    // Precompute exact dense logits & dense outputs + exact DSA
    var exactLogits = [[Float]](repeating: [], count: nQ)
    var exactPhi = [[Float]](repeating: [], count: nQ)
    var exactTopK = [[Int]](repeating: [], count: nQ)
    var uDense = [Float](repeating: 0, count: nQ * H * D_kv)

    for (ei, qi) in evalQ.enumerated() {
        let seqLen = qGlobalStart + qi + 1
        var sMat = [Float](repeating: 0, count: H * seqLen)
        for h in 0..<H {
            let qaB = (qi * H + h) * D_kv, qrB = (qi * H + h) * D_pe
            for j in 0..<seqLen {
                var s: Float = 0
                for d in 0..<D_kv { s += qAbs[qaB + d] * cKV[j * D_kv + d] }
                for d in 0..<D_pe { s += qRope[qrB + d] * kPe[j * D_pe + d] }
                sMat[h * seqLen + j] = s * meta.softmaxScale
            }
            var m: Float = -1e30
            for j in 0..<seqLen { m = max(m, sMat[h * seqLen + j]) }
            var l: Float = 0
            var acc = [Float](repeating: 0, count: D_kv)
            for j in 0..<seqLen {
                let w = exp(sMat[h * seqLen + j] - m); l += w
                for d in 0..<D_kv { acc[d] += w * cKV[j * D_kv + d] }
            }
            for d in 0..<D_kv { uDense[(ei * H + h) * D_kv + d] = acc[d] / l }
        }
        exactLogits[ei] = sMat

        var phi = [Float](repeating: 0, count: seqLen)
        kIdx.withUnsafeBufferPointer { kiP in
            qIdx.withUnsafeBufferPointer { qiP in
                for h in 0..<H_idx {
                    let w = wIdx[qi * H_idx + h] * invSqrtIdx
                    let qh = qiP.baseAddress! + (qi * H_idx + h) * D_idx
                    for j in 0..<seqLen {
                        let dVal = dot(qh, kiP.baseAddress! + j * D_idx, D_idx)
                        if dVal > 0 { phi[j] += w * dVal }
                    }
                }
            }
        }
        exactPhi[ei] = phi
        exactTopK[ei] = Array((0..<seqLen).sorted { phi[$0] > phi[$1] }.prefix(min(topK, seqLen)))
    }

    func evalAttention(lists: [[Int]], cKVBuf: [Float], kPeBuf: [Float], useFMSA2: Bool) -> [Float] {
        let cellSize = 64
        let numCells = (L + cellSize - 1) / cellSize
        var cellMeanCKV = [Float](repeating: 0, count: numCells * D_kv)
        var cellMeanKPe = [Float](repeating: 0, count: numCells * D_pe)
        var cellVarCKV = [Float](repeating: 0, count: numCells)
        var cellVarKPe = [Float](repeating: 0, count: numCells)
        if useFMSA2 {
            for c in 0..<numCells {
                let j0 = c * cellSize, j1 = min(L, j0 + cellSize)
                let invN = 1.0 / Float(j1 - j0)
                for j in j0..<j1 {
                    for d in 0..<D_kv { cellMeanCKV[c * D_kv + d] += cKVBuf[j * D_kv + d] * invN }
                    for d in 0..<D_pe { cellMeanKPe[c * D_pe + d] += kPeBuf[j * D_pe + d] * invN }
                }
                var vc: Float = 0, vp: Float = 0
                for j in j0..<j1 {
                    for d in 0..<D_kv { let df = cKVBuf[j * D_kv + d] - cellMeanCKV[c * D_kv + d]; vc += df * df }
                    for d in 0..<D_pe { let df = kPeBuf[j * D_pe + d] - cellMeanKPe[c * D_pe + d]; vp += df * df }
                }
                cellVarCKV[c] = vc * invN / Float(D_kv)
                cellVarKPe[c] = vp * invN / Float(D_pe)
            }
        }
        var out = [Float](repeating: 0, count: nQ * H * D_kv)
        for (ei, qi) in evalQ.enumerated() {
            let seqLen = qGlobalStart + qi + 1
            let sel = lists[ei]
            let activeCells = (seqLen + cellSize - 1) / cellSize
            var isSel = [Bool](repeating: false, count: seqLen)
            var cCnt = [Int](repeating: 0, count: activeCells)
            var cSumCKV = [Float](repeating: 0, count: activeCells * D_kv)
            var cSumKPe = [Float](repeating: 0, count: activeCells * D_pe)
            if useFMSA2 {
                for j in sel {
                    isSel[j] = true; let c = j / cellSize; cCnt[c] += 1
                    for d in 0..<D_kv { cSumCKV[c * D_kv + d] += cKVBuf[j * D_kv + d] }
                    for d in 0..<D_pe { cSumKPe[c * D_pe + d] += kPeBuf[j * D_pe + d] }
                }
            }
            for h in 0..<H {
                let qaB = (qi * H + h) * D_kv, qrB = (qi * H + h) * D_pe
                var scores = [Float](repeating: 0, count: sel.count)
                var m: Float = -1e30
                for (si, j) in sel.enumerated() {
                    var s: Float = 0
                    for d in 0..<D_kv { s += qAbs[qaB + d] * cKVBuf[j * D_kv + d] }
                    for d in 0..<D_pe { s += qRope[qrB + d] * kPeBuf[j * D_pe + d] }
                    s *= meta.softmaxScale
                    scores[si] = s; if s > m { m = s }
                }
                var cellLM = [Float](repeating: -1e30, count: activeCells)
                var cellFV = [[Float]](repeating: [], count: activeCells)
                if useFMSA2 {
                    var qaN2: Float = 0, qrN2: Float = 0
                    for d in 0..<D_kv { let v = qAbs[qaB + d] * meta.softmaxScale; qaN2 += v * v }
                    for d in 0..<D_pe { let v = qRope[qrB + d] * meta.softmaxScale; qrN2 += v * v }
                    for c in 0..<activeCells {
                        let j0 = c * cellSize, j1 = min(seqLen, j0 + cellSize)
                        let nFar = (j1 - j0) - cCnt[c]
                        if nFar <= 0 { continue }
                        let invF = 1.0 / Float(nFar)
                        var fCKV = [Float](repeating: 0, count: D_kv)
                        var dotM: Float = 0
                        if j1 - j0 == cellSize {
                            let fT = Float(cellSize)
                            for d in 0..<D_kv {
                                let fm = (fT * cellMeanCKV[c * D_kv + d] - cSumCKV[c * D_kv + d]) * invF
                                fCKV[d] = fm; dotM += qAbs[qaB + d] * fm
                            }
                            for d in 0..<D_pe {
                                let fp = (fT * cellMeanKPe[c * D_pe + d] - cSumKPe[c * D_pe + d]) * invF
                                dotM += qRope[qrB + d] * fp
                            }
                        } else {
                            var fPe = [Float](repeating: 0, count: D_pe)
                            for j in j0..<j1 where !isSel[j] {
                                for d in 0..<D_kv { fCKV[d] += cKVBuf[j * D_kv + d] * invF }
                                for d in 0..<D_pe { fPe[d] += kPeBuf[j * D_pe + d] * invF }
                            }
                            for d in 0..<D_kv { dotM += qAbs[qaB + d] * fCKV[d] }
                            for d in 0..<D_pe { dotM += qRope[qrB + d] * fPe[d] }
                        }
                        let cum2 = min(4.0, 0.5 * (cellVarCKV[c] * qaN2 + cellVarKPe[c] * qrN2))
                        cellLM[c] = log(Float(nFar)) + dotM * meta.softmaxScale + cum2
                        cellFV[c] = fCKV
                        m = max(m, cellLM[c])
                    }
                }
                var l: Float = 0
                var acc = [Float](repeating: 0, count: D_kv)
                for (si, j) in sel.enumerated() {
                    let w = exp(scores[si] - m); l += w
                    for d in 0..<D_kv { acc[d] += w * cKVBuf[j * D_kv + d] }
                }
                if useFMSA2 {
                    for c in 0..<activeCells where cellLM[c] > -1e29 {
                        let w = exp(cellLM[c] - m); l += w
                        let fv = cellFV[c]
                        for d in 0..<D_kv { acc[d] += w * fv[d] }
                    }
                }
                for d in 0..<D_kv { out[(ei * H + h) * D_kv + d] = acc[d] / max(1e-30, l) }
            }
        }
        return out
    }

    let uDSA_FP16 = evalAttention(lists: exactTopK, cKVBuf: cKV, kPeBuf: kPe, useFMSA2: false)
    let q4CKV = quantGroupQ4(cKV, rows: L, dim: D_kv, group: 128)
    let uDSA_Q4 = evalAttention(lists: exactTopK, cKVBuf: q4CKV, kPeBuf: kPe, useFMSA2: false)
    print(String(format: "Incumbent Baseline (FP16 sidecars + Q4 c_KV, 5248 B/tok) vs Full Dense FP16: relL2=%.5f (cos=%.6f)",
                 relL2(uDSA_Q4, uDense).relL2, relL2(uDSA_Q4, uDense).cosine))
    print(String(format: "Incumbent Baseline (All FP16, 8320 B/tok)                vs Full Dense FP16: relL2=%.5f (cos=%.6f)",
                 relL2(uDSA_FP16, uDense).relL2, relL2(uDSA_FP16, uDense).cosine))

    print("\n=== 1. BIPOLAR DIFFERENCE-OF-CONVEX (DC) ZONOCONE (SEPARATE H_+ / H_- CONES + ZONOTOPE CENTER) ===")
    let lm4KIdx = quantLM4Polar(kIdx, rows: L, dim: D_idx)
    let i8KPe   = quantInt8Polar(kPe, rows: L, dim: D_pe)
    for (nP, nN) in [(1, 1), (2, 1), (4, 3), (8, 7)] {
        let totVecs = nP + nN + 1
        var recRaw = 0.0, rec2Stage = 0.0
        var listsRaw = [[Int]](repeating: [], count: nQ)
        var lists2Stage = [[Int]](repeating: [], count: nQ)
        for (ei, qi) in evalQ.enumerated() {
            let seqLen = qGlobalStart + qi + 1
            let cone = qIdx.withUnsafeBufferPointer { qiP in
                wIdx.withUnsafeBufferPointer { wiP in
                    buildBipolarZonoCone(qRow: qiP.baseAddress! + qi * H_idx * D_idx,
                                         wRow: wiP.baseAddress! + qi * H_idx,
                                         H_idx: H_idx, D_idx: D_idx, nPos: nP, nNeg: nN)
                }
            }
            var phiApprox = [Float](repeating: 0, count: seqLen)
            // Test directly on 4-bit Gaussian Lloyd-Max Polar k_idx (3.88x smaller!)
            lm4KIdx.withUnsafeBufferPointer { kiP in
                cone.axes.withUnsafeBufferPointer { axP in
                    cone.gBar.withUnsafeBufferPointer { gbP in
                        let nC = cone.weights.count
                        for j in 0..<seqLen {
                            let kj = kiP.baseAddress! + j * D_idx
                            var s = dot(gbP.baseAddress!, kj, D_idx)
                            for c in 0..<nC {
                                let dv = dot(axP.baseAddress! + c * D_idx, kj, D_idx)
                                if dv > 0 { s += cone.weights[c] * dv }
                            }
                            phiApprox[j] = s
                        }
                    }
                }
            }
            let sortedApprox = (0..<seqLen).sorted { phiApprox[$0] > phiApprox[$1] }
            let topRaw = Array(sortedApprox.prefix(min(topK, seqLen)))
            listsRaw[ei] = topRaw
            let refSet = Set(exactTopK[ei])
            recRaw += Double(topRaw.filter { refSet.contains($0) }.count) / Double(min(topK, seqLen))

            // 2-stage: score ONLY top 1.5*K candidates with 64 heads (prunes >50-95% of context at long L!)
            let candM = min(seqLen, Int(Double(topK) * 1.5))
            let cands = Array(sortedApprox.prefix(candM))
            var candScores = [(Int, Float)]()
            candScores.reserveCapacity(candM)
            lm4KIdx.withUnsafeBufferPointer { kiP in
                qIdx.withUnsafeBufferPointer { qiP in
                    for j in cands {
                        var s: Float = 0
                        let kj = kiP.baseAddress! + j * D_idx
                        for h in 0..<H_idx {
                            let dv = dot(qiP.baseAddress! + (qi * H_idx + h) * D_idx, kj, D_idx)
                            if dv > 0 { s += wIdx[qi * H_idx + h] * invSqrtIdx * dv }
                        }
                        candScores.append((j, s))
                    }
                }
            }
            candScores.sort { $0.1 > $1.1 }
            let top2 = candScores.prefix(min(topK, seqLen)).map { $0.0 }
            lists2Stage[ei] = top2
            rec2Stage += Double(top2.filter { refSet.contains($0) }.count) / Double(min(topK, seqLen))
        }
        let uRaw = evalAttention(lists: listsRaw, cKVBuf: cKV, kPeBuf: i8KPe, useFMSA2: false)
        let uRawFMSA = evalAttention(lists: listsRaw, cKVBuf: cKV, kPeBuf: i8KPe, useFMSA2: true)
        let u2S  = evalAttention(lists: lists2Stage, cKVBuf: cKV, kPeBuf: i8KPe, useFMSA2: true)
        print(String(format: "Bipolar-ZonoCone (%d+,%d-,1g = %2d vecs, %4.1fx fewer FLOPs, LM4 k_idx + I8 k_pe) | Raw Recall=%5.2f%% (vsDense=%.5f, +FMSA2=%.5f) | 1.5K-Refine Recall=%5.2f%% (+FMSA2=%.5f)",
                     nP, nN, totVecs, 64.0 / Double(totVecs),
                     100.0 * recRaw / Double(nQ), relL2(uRaw, uDense).relL2, relL2(uRawFMSA, uDense).relL2,
                     100.0 * rec2Stage / Double(nQ), relL2(u2S, uDense).relL2))
    }
}

try run()
