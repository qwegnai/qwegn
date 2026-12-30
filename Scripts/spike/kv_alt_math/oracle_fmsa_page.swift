import Foundation
import Accelerate

struct Meta: Decodable {
    let totalKeys: Int; let pos0: Int; let rows: Int; let qStart: Int; let qCount: Int
    let numAttnLayers: Int; let qHeads: Int; let kvLoraRank: Int; let nopeDim: Int
    let ropeDim: Int; let idxHeads: Int; let idxDim: Int; let topK: Int
    let softmaxScale: Float; let ropeMscale: Float
}
func loadF16(_ path: String, count: Int) throws -> [Float] {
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
func relL2(_ a: [Float], _ b: [Float]) -> Double {
    var ds = 0.0, rs = 0.0
    for i in 0..<a.count { let d = Double(a[i] - b[i]); ds += d * d; rs += Double(b[i]) * Double(b[i]) }
    return sqrt(ds / max(1e-30, rs))
}

let dir = CommandLine.arguments.count > 1
    ? CommandLine.arguments[1]
    : "\(FileManager.default.currentDirectoryPath)/out/mla_real_tensors"
let meta = try JSONDecoder().decode(Meta.self, from: Data(contentsOf: URL(fileURLWithPath: "\(dir)/meta.json")))
let L = meta.totalKeys, Q = meta.qCount, H = meta.qHeads, D_kv = meta.kvLoraRank, D_pe = meta.ropeDim
let H_idx = meta.idxHeads, D_idx = meta.idxDim, lastLi = meta.numAttnLayers - 1
let kIdx = try loadF16("\(dir)/layer_\(lastLi)_k_idx.f16", count: L * D_idx)
let kPe  = try loadF16("\(dir)/layer_\(lastLi)_k_pe.f16", count: L * D_pe)
let cKV  = try loadF16("\(dir)/layer_\(lastLi)_c_kv.f16", count: L * D_kv)
let qAbs = try loadF16("\(dir)/layer_\(lastLi)_q_abs.f16", count: Q * H * D_kv)
let qRope = try loadF16("\(dir)/layer_\(lastLi)_q_rope.f16", count: Q * H * D_pe)
let qIdx = try loadF16("\(dir)/layer_\(lastLi)_q_idx.f16", count: Q * H_idx * D_idx)
let wIdx = try loadF32("\(dir)/layer_\(lastLi)_w_idx.f32", count: Q * H_idx)

let evalQ = stride(from: 3, to: Q, by: 4).map { $0 }
let nQ = evalQ.count
let qGlobalStart = meta.pos0 + meta.qStart
let invSqrtIdx = 1.0 / sqrt(Float(D_idx))

var exactPhi = [[Float]](repeating: [], count: nQ)
var uDense = [Float](repeating: 0, count: nQ * H * D_kv)
for (ei, qi) in evalQ.enumerated() {
    let seqLen = qGlobalStart + qi + 1
    for h in 0..<H {
        let qaB = (qi * H + h) * D_kv, qrB = (qi * H + h) * D_pe
        var sRow = [Float](repeating: 0, count: seqLen)
        var m: Float = -1e30
        for j in 0..<seqLen {
            var s: Float = 0
            for d in 0..<D_kv { s += qAbs[qaB + d] * cKV[j * D_kv + d] }
            for d in 0..<D_pe { s += qRope[qrB + d] * kPe[j * D_pe + d] }
            s *= meta.softmaxScale; sRow[j] = s; m = max(m, s)
        }
        var l: Float = 0; var acc = [Float](repeating: 0, count: D_kv)
        for j in 0..<seqLen {
            let w = exp(sRow[j] - m); l += w
            for d in 0..<D_kv { acc[d] += w * cKV[j * D_kv + d] }
        }
        for d in 0..<D_kv { uDense[(ei * H + h) * D_kv + d] = acc[d] / l }
    }
    var phi = [Float](repeating: 0, count: seqLen)
    for h in 0..<H_idx {
        let w = wIdx[qi * H_idx + h] * invSqrtIdx
        for j in 0..<seqLen {
            var dv: Float = 0
            for d in 0..<D_idx { dv += qIdx[(qi * H_idx + h) * D_idx + d] * kIdx[j * D_idx + d] }
            if dv > 0 { phi[j] += w * dv }
        }
    }
    exactPhi[ei] = phi
}

for cellSize in [64, 128, 256] {
    let nCells = L / cellSize // completed cells only! (0 host/tail complexity!)
    var cMeanCKV = [Float](repeating: 0, count: nCells * D_kv)
    var cMeanKPe = [Float](repeating: 0, count: nCells * D_pe)
    var cVarCKV  = [Float](repeating: 0, count: nCells)
    var cVarKPe  = [Float](repeating: 0, count: nCells)
    for c in 0..<nCells {
        let j0 = c * cellSize, invN = 1.0 / Float(cellSize)
        for j in j0..<(j0 + cellSize) {
            for d in 0..<D_kv { cMeanCKV[c * D_kv + d] += cKV[j * D_kv + d] * invN }
            for d in 0..<D_pe { cMeanKPe[c * D_pe + d] += kPe[j * D_pe + d] * invN }
        }
        var vc: Float = 0, vp: Float = 0
        for j in j0..<(j0 + cellSize) {
            for d in 0..<D_kv { let df = cKV[j * D_kv + d] - cMeanCKV[c * D_kv + d]; vc += df * df }
            for d in 0..<D_pe { let df = kPe[j * D_pe + d] - cMeanKPe[c * D_pe + d]; vp += df * df }
        }
        cVarCKV[c] = vc * invN / Float(D_kv)
        cVarKPe[c] = vp * invN / Float(D_pe)
    }
    print("--- CellSize = \(cellSize) (Zero-Subtraction GPU-Direct Page Multipole!) ---")
    for K in [256, 512, 1024, 2048] {
        var uStd = [Float](repeating: 0, count: nQ * H * D_kv)
        var uDirectFMSA2 = [Float](repeating: 0, count: nQ * H * D_kv)
        for (ei, qi) in evalQ.enumerated() {
            let seqLen = qGlobalStart + qi + 1
            let activeFullCells = seqLen / cellSize
            let sel = Array((0..<seqLen).sorted { exactPhi[ei][$0] > exactPhi[ei][$1] }.prefix(min(K, seqLen)))
            var cCnt = [Int](repeating: 0, count: activeFullCells)
            for j in sel { let c = j / cellSize; if c < activeFullCells { cCnt[c] += 1 } }
            for h in 0..<H {
                let qaB = (qi * H + h) * D_kv, qrB = (qi * H + h) * D_pe
                var qaN2: Float = 0, qrN2: Float = 0
                for d in 0..<D_kv { let v = qAbs[qaB + d] * meta.softmaxScale; qaN2 += v * v }
                for d in 0..<D_pe { let v = qRope[qrB + d] * meta.softmaxScale; qrN2 += v * v }
                var scores = [Float](repeating: 0, count: sel.count)
                var mStd: Float = -1e30
                for (si, j) in sel.enumerated() {
                    var s: Float = 0
                    for d in 0..<D_kv { s += qAbs[qaB + d] * cKV[j * D_kv + d] }
                    for d in 0..<D_pe { s += qRope[qrB + d] * kPe[j * D_pe + d] }
                    s *= meta.softmaxScale; scores[si] = s; mStd = max(mStd, s)
                }
                var mF = mStd
                var cLM = [Float](repeating: -1e30, count: activeFullCells)
                var cDipole = [Float](repeating: 0, count: activeFullCells)
                for c in 0..<activeFullCells {
                    let nFar = cellSize - cCnt[c]
                    if nFar <= 0 { continue }
                    var dotM: Float = 0
                    for d in 0..<D_kv { dotM += qAbs[qaB + d] * cMeanCKV[c * D_kv + d] }
                    for d in 0..<D_pe { dotM += qRope[qrB + d] * cMeanKPe[c * D_pe + d] }
                    let fracFar = Float(nFar) / Float(cellSize)
                    let rawCum2 = 0.5 * fracFar * (cVarCKV[c] * qaN2 + cVarKPe[c] * qrN2)
                    let clampSc: Float = (rawCum2 > 3.0) ? (3.0 / rawCum2) : 1.0
                    let cum2 = rawCum2 * clampSc
                    cLM[c] = log(Float(nFar)) + dotM * meta.softmaxScale + cum2
                    cDipole[c] = clampSc * fracFar * meta.softmaxScale * cVarCKV[c]
                    mF = max(mF, cLM[c])
                }
                var lS: Float = 0, lF: Float = 0
                var aS = [Float](repeating: 0, count: D_kv), aF = [Float](repeating: 0, count: D_kv)
                for (si, j) in sel.enumerated() {
                    let ws = exp(scores[si] - mStd), wf = exp(scores[si] - mF)
                    lS += ws; lF += wf
                    for d in 0..<D_kv {
                        let v = cKV[j * D_kv + d]
                        aS[d] += ws * v; aF[d] += wf * v
                    }
                }
                for c in 0..<activeFullCells where cLM[c] > -1e29 {
                    let wf = exp(cLM[c] - mF); lF += wf
                    let dip = cDipole[c]
                    for d in 0..<D_kv { aF[d] += wf * (cMeanCKV[c * D_kv + d] + dip * qAbs[qaB + d]) }
                }
                for d in 0..<D_kv {
                    uStd[(ei * H + h) * D_kv + d] = aS[d] / lS
                    uDirectFMSA2[(ei * H + h) * D_kv + d] = aF[d] / lF
                }
            }
        }
        let eS = relL2(uStd, uDense), eF = relL2(uDirectFMSA2, uDense)
        print(String(format: "  K=%4d | Std Top-K relL2=%.5f | Zero-Sub GPU-Direct FMSA-2 relL2=%.5f (%.2fx lower error!)",
                     K, eS, eF, eS / eF))
    }
}
