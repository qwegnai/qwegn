// oracle_tournament.swift — Empirical Mathematical Tournament on Authentic GigaChat4-37B-A4B Tensors
// Tests 4 novel KV & Attention mathematical frameworks against exact FP32 dense & incumbent DSA baselines:
//   0. Manifold Physics: FWHT-128 Berry-Esseen Kurtosis, Co-Rotating RoPE Autocorrelation & Haar Wavelet Compaction, Softmax Entropy
//   I. ZonoCone & Spectral-ReLU Envelope Algebra for Non-Linear 64-Head ReLU-Sum Indexers
//  II. Fast Multipole Softmax Attention (FMSA): Near-Field Sparse KV + Far-Field 2nd-Order Cumulant & Dipole Partition Field
// III. Spherical Gaussian Lloyd-Max Polar & Co-Rotating Wavelet KV Sidecar/Latent Compression
//  IV. Anchor-Primed Certified Log-Mass Envelope Value-Tile Skipping

import Foundation
import Accelerate

struct Meta: Decodable {
    let totalKeys: Int
    let pos0: Int
    let rows: Int
    let qStart: Int
    let qCount: Int
    let numAttnLayers: Int
    let qHeads: Int
    let kvLoraRank: Int
    let nopeDim: Int
    let ropeDim: Int
    let idxHeads: Int
    let idxDim: Int
    let topK: Int
    let softmaxScale: Float
    let ropeMscale: Float
}

func loadF16AsF32(_ path: String, count: Int) throws -> [Float] {
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    precondition(data.count >= count * 2, "File \(path) too small: \(data.count) < \(count * 2)")
    var out = [Float](repeating: 0, count: count)
    data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
        let p = raw.baseAddress!.assumingMemoryBound(to: UInt16.self)
        for i in 0..<count {
            out[i] = Float(Float16(bitPattern: p[i]))
        }
    }
    return out
}

func loadF32(_ path: String, count: Int) throws -> [Float] {
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    precondition(data.count >= count * 4, "File \(path) too small: \(data.count) < \(count * 4)")
    var out = [Float](repeating: 0, count: count)
    data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
        let p = raw.baseAddress!.assumingMemoryBound(to: Float.self)
        for i in 0..<count { out[i] = p[i] }
    }
    return out
}

@inline(__always)
func dot(_ a: UnsafePointer<Float>, _ b: UnsafePointer<Float>, _ n: Int) -> Float {
    var res: Float = 0
    vDSP_dotpr(a, 1, b, 1, &res, vDSP_Length(n))
    return res
}

@inline(__always)
func l2Norm(_ a: UnsafePointer<Float>, _ n: Int) -> Float {
    return sqrt(max(0, dot(a, a, n)))
}

func relL2(_ a: [Float], _ b: [Float]) -> (relL2: Double, cosine: Double) {
    var diffSq = 0.0, refSq = 0.0, candSq = 0.0, ab = 0.0
    for i in 0..<a.count {
        let x = Double(a[i]), y = Double(b[i])
        let d = x - y
        diffSq += d * d
        refSq += y * y
        candSq += x * x
        ab += x * y
    }
    let rl2 = sqrt(diffSq / max(1e-30, refSq))
    let cosv = ab / max(1e-30, sqrt(refSq * candSq))
    return (rl2, cosv)
}

// Optimal Lloyd-Max centroids & thresholds for standard normal N(0, 1)
let lloydMax2BitLevels: [Float] = [-1.5104176, -0.4527800, 0.4527800, 1.5104176]
let lloydMax2BitBounds: [Float] = [-0.9815988, 0.0, 0.9815988]

let lloydMax3BitLevels: [Float] = [
    -2.1519457, -1.3439093, -0.7560053, -0.2450942,
     0.2450942,  0.7560053,  1.3439093,  2.1519457
]
let lloydMax3BitBounds: [Float] = [
    -1.7479275, -1.0499573, -0.5005498, 0.0, 0.5005498, 1.0499573, 1.7479275
]

let lloydMax4BitLevels: [Float] = [
    -2.7325897, -2.0690167, -1.6180458, -1.2561922,
    -0.9423414, -0.6567594, -0.3880477, -0.1283951,
     0.1283951,  0.3880477,  0.6567594,  0.9423414,
     1.2561922,  1.6180458,  2.0690167,  2.7325897
]
let lloydMax4BitBounds: [Float] = [
    -2.4008032, -1.8435312, -1.4371190, -1.0992668,
    -0.7995504, -0.5224035, -0.2582214,  0.0,
     0.2582214,  0.5224035,  0.7995504,  1.0992668,
     1.4371190,  1.8435312,  2.4008032
]

@inline(__always)
func quantizeLloydMax(_ z: Float, levels: [Float], bounds: [Float]) -> (idx: Int, val: Float) {
    var lo = 0, hi = bounds.count
    while lo < hi {
        let mid = (lo + hi) >> 1
        if z < bounds[mid] { hi = mid } else { lo = mid + 1 }
    }
    return (lo, levels[lo])
}

func quantizePolarGaussian(_ src: [Float], rows: Int, dim: Int, bits: Int) -> [Float] {
    var dst = [Float](repeating: 0, count: rows * dim)
    let invSqrtD = 1.0 / sqrt(Float(dim))
    for r in 0..<rows {
        let base = r * dim
        if bits == 8 {
            var maxAbs: Float = 0
            for d in 0..<dim { maxAbs = max(maxAbs, abs(src[base + d])) }
            let sc = Float(Float16(max(maxAbs / 127.0, 6.103515625e-5)))
            let inv = sc > 0 ? 1.0 / sc : 0
            for d in 0..<dim {
                let q = max(-127.0, min(127.0, round(src[base + d] * inv)))
                dst[base + d] = q * sc
            }
        } else if bits == 1 {
            // Asymmetric 1-bit Sign-Sphere (RaBitQ-1): optimal scale is mean(|x|) = ||x||_1 / dim!
            var l1: Float = 0
            for d in 0..<dim { l1 += abs(src[base + d]) }
            let sc = Float(Float16(max(l1 / Float(dim), 6.103515625e-5)))
            for d in 0..<dim {
                dst[base + d] = (src[base + d] >= 0 ? 1.0 : -1.0) * sc
            }
        } else {
            var sq: Float = 0
            for d in 0..<dim { sq += src[base + d] * src[base + d] }
            let rms = Float(Float16(max(sqrt(sq) * invSqrtD, 6.103515625e-5)))
            let inv = 1.0 / rms
            let levels = (bits == 4) ? lloydMax4BitLevels : ((bits == 3) ? lloydMax3BitLevels : lloydMax2BitLevels)
            let bounds = (bits == 4) ? lloydMax4BitBounds : ((bits == 3) ? lloydMax3BitBounds : lloydMax2BitBounds)
            for d in 0..<dim {
                let (_, qv) = quantizeLloydMax(src[base + d] * inv, levels: levels, bounds: bounds)
                dst[base + d] = qv * rms
            }
        }
    }
    return dst
}

func quantizeUniformGroupQ4(_ src: [Float], rows: Int, dim: Int, group: Int = 128) -> [Float] {
    var dst = [Float](repeating: 0, count: rows * dim)
    for r in 0..<rows {
        for g0 in stride(from: 0, to: dim, by: group) {
            let g1 = min(dim, g0 + group)
            var mn = Float.greatestFiniteMagnitude, mx = -Float.greatestFiniteMagnitude
            for d in g0..<g1 {
                let v = src[r * dim + d]
                if v < mn { mn = v }
                if v > mx { mx = v }
            }
            let sc = Float(Float16(max((mx - mn) / 15.0, 6.103515625e-5)))
            let mn16 = Float(Float16(mn))
            let inv = sc > 0 ? 1.0 / sc : 0
            for d in g0..<g1 {
                let q = max(0.0, min(15.0, round((src[r * dim + d] - mn16) * inv)))
                dst[r * dim + d] = q * sc + mn16
            }
        }
    }
    return dst
}

// 4-token Orthonormal Temporal Haar Wavelet quantization
func quantizeTemporalHaar4(_ src: [Float], rows: Int, dim: Int, subbandBits: (Int, Int, Int, Int)) -> [Float] {
    var dst = src
    let nBlocks = rows / 4
    let bList = [subbandBits.0, subbandBits.1, subbandBits.2, subbandBits.3]
    for b in 0..<nBlocks {
        let r0 = (4 * b + 0) * dim
        let r1 = (4 * b + 1) * dim
        let r2 = (4 * b + 2) * dim
        let r3 = (4 * b + 3) * dim
        var coeffs = [[Float]](repeating: [Float](repeating: 0, count: dim), count: 4)
        for d in 0..<dim {
            let x0 = src[r0 + d], x1 = src[r1 + d], x2 = src[r2 + d], x3 = src[r3 + d]
            let s0 = (x0 + x1) * 0.70710678, d0 = (x0 - x1) * 0.70710678
            let s1 = (x2 + x3) * 0.70710678, d1 = (x2 - x3) * 0.70710678
            coeffs[0][d] = (s0 + s1) * 0.70710678 // w0 (DC)
            coeffs[1][d] = (s0 - s1) * 0.70710678 // d_coarse
            coeffs[2][d] = d0                     // d_fine0
            coeffs[3][d] = d1                     // d_fine1
        }
        var qCoeffs = coeffs
        for sb in 0..<4 {
            let bits = bList[sb]
            if bits <= 0 {
                qCoeffs[sb] = [Float](repeating: 0, count: dim)
            } else if bits >= 6 {
                let levels = Float((1 << bits) - 1) / 2.0
                var mx: Float = 0
                for d in 0..<dim { mx = max(mx, abs(coeffs[sb][d])) }
                let sc = Float(Float16(max(mx / levels, 6.103515625e-5)))
                for d in 0..<dim {
                    qCoeffs[sb][d] = max(-levels, min(levels, round(coeffs[sb][d] / sc))) * sc
                }
            } else {
                qCoeffs[sb] = quantizePolarGaussian(coeffs[sb], rows: 1, dim: dim, bits: bits)
            }
        }
        for d in 0..<dim {
            let s0 = (qCoeffs[0][d] + qCoeffs[1][d]) * 0.70710678
            let s1 = (qCoeffs[0][d] - qCoeffs[1][d]) * 0.70710678
            dst[r0 + d] = (s0 + qCoeffs[2][d]) * 0.70710678
            dst[r1 + d] = (s0 - qCoeffs[2][d]) * 0.70710678
            dst[r2 + d] = (s1 + qCoeffs[3][d]) * 0.70710678
            dst[r3 + d] = (s1 - qCoeffs[3][d]) * 0.70710678
        }
    }
    return dst
}

// Co-Rotating RoPE Frame unrotation / rotation (interleaved pairs: GigaChat4 rope_interleave=true)
func unrotateRoPEInterleaved(_ kPe: [Float], rows: Int, ropeDim: Int, invFreq: [Float], mscale: Float) -> [Float] {
    var out = [Float](repeating: 0, count: rows * ropeDim)
    let half = ropeDim / 2
    let invM2 = 1.0 / max(1e-12, mscale * mscale)
    for pos in 0..<rows {
        for p in 0..<half {
            let ang = Float(pos) * invFreq[p]
            let c = cos(ang) * mscale * invM2
            let s = sin(ang) * mscale * invM2
            let y0 = kPe[pos * ropeDim + 2 * p]
            let y1 = kPe[pos * ropeDim + 2 * p + 1]
            out[pos * ropeDim + 2 * p]     =  y0 * c + y1 * s
            out[pos * ropeDim + 2 * p + 1] = -y0 * s + y1 * c
        }
    }
    return out
}

func rotateRoPEInterleaved(_ kPre: [Float], rows: Int, ropeDim: Int, invFreq: [Float], mscale: Float) -> [Float] {
    var out = [Float](repeating: 0, count: rows * ropeDim)
    let half = ropeDim / 2
    for pos in 0..<rows {
        for p in 0..<half {
            let ang = Float(pos) * invFreq[p]
            let c = cos(ang) * mscale
            let s = sin(ang) * mscale
            let x0 = kPre[pos * ropeDim + 2 * p]
            let x1 = kPre[pos * ropeDim + 2 * p + 1]
            out[pos * ropeDim + 2 * p]     = x0 * c - x1 * s
            out[pos * ropeDim + 2 * p + 1] = x1 * c + x0 * s
        }
    }
    return out
}

// Compute SVD of [M, N] row-major matrix via Accelerate sgesvd_
func svdRowMajor(_ mat: [Float], m: Int, n: Int) -> (u: [Float], s: [Float], vt: [Float]) {
    // Column-major view of mat^T is [N, M]; simpler: copy to col-major [M, N]
    var aCol = [Float](repeating: 0, count: m * n)
    for r in 0..<m {
        for c in 0..<n { aCol[c * m + r] = mat[r * n + c] }
    }
    let k = min(m, n)
    var s = [Float](repeating: 0, count: k)
    var uCol = [Float](repeating: 0, count: m * k)
    var vtCol = [Float](repeating: 0, count: k * n)
    var jobu: Int8 = Int8(UnicodeScalar("S").value)
    var jobvt: Int8 = Int8(UnicodeScalar("S").value)
    var mm = __CLPK_integer(m), nn = __CLPK_integer(n)
    var lda = mm, ldu = mm, ldvt = __CLPK_integer(k)
    var info: __CLPK_integer = 0
    var wkQuery: Float = 0
    var lwork: __CLPK_integer = -1
    sgesvd_(&jobu, &jobvt, &mm, &nn, &aCol, &lda, &s, &uCol, &ldu, &vtCol, &ldvt, &wkQuery, &lwork, &info)
    lwork = __CLPK_integer(wkQuery)
    var work = [Float](repeating: 0, count: Int(max(1, lwork)))
    sgesvd_(&jobu, &jobvt, &mm, &nn, &aCol, &lda, &s, &uCol, &ldu, &vtCol, &ldvt, &work, &lwork, &info)
    var uRow = [Float](repeating: 0, count: m * k)
    var vtRow = [Float](repeating: 0, count: k * n)
    for r in 0..<m { for c in 0..<k { uRow[r * k + c] = uCol[c * m + r] } }
    for r in 0..<k { for c in 0..<n { vtRow[r * n + c] = vtCol[c * k + r] } }
    return (uRow, s, vtRow)
}

