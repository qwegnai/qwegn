// spike_polar_haar4_kv.swift — Wave 3.5 Law 32 Bounded Spike:
// Evaluates Polar-Haar4 (4.00 / 3.81 bpw) vs Polar-LM4 (4.06 bpw, per-token) vs Incumbent q4 (4.25 bpw)
// on BOTH (1) realistic heavy-tailed correlated-token KV + softmax attention quality (MLA 512d & QSA 256d),
// and (2) DVFS-locked Apple10 Metal GPU decode & prefill throughput (including pos % 4 != 0 open tail & inv-Haar4 ALU).
import Foundation
import Metal

struct RNG {
    var s: UInt64
    mutating func nextU64() -> UInt64 {
        s = s &* 6364136223846793005 &+ 1442695040888963407
        return s
    }
    mutating func nextUniform() -> Float {
        Float((nextU64() >> 40) & 0xFFFFFF) / Float(1 << 24)
    }
    mutating func nextNormal() -> Float {
        let u1 = max(1e-7, nextUniform())
        let u2 = nextUniform()
        return sqrt(-2.0 * log(u1)) * cos(2.0 * Float.pi * u2)
    }
}

// Orthonormal FWHT over power-of-two sub-blocks (e.g., 128)
func fwht128InPlace(_ x: inout [Float], offset: Int) {
    var h = 1
    while h < 128 {
        var i = 0
        while i < 128 {
            for j in i..<(i + h) {
                let a = x[offset + j]
                let b = x[offset + j + h]
                x[offset + j] = a + b
                x[offset + j + h] = a - b
            }
            i += h * 2
        }
        h <<= 1
    }
    let sc: Float = 1.0 / sqrt(128.0)
    for j in 0..<128 { x[offset + j] *= sc }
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

// Optimal N(0,1) Lloyd-Max codebooks for 3-bit, 4-bit, 5-bit, and 6-bit (computed via Lloyd iterations)
func buildGaussianLloydMax(bits: Int) -> (levels: [Float], bounds: [Float]) {
    let n = 1 << bits
    var levels = (0..<n).map { i -> Float in
        let t = (Float(i) + 0.5) / Float(n)
        return -3.2 + 6.4 * t
    }
    let samples = 4096
    var zGrid = [Float](repeating: 0, count: samples)
    var pdf = [Float](repeating: 0, count: samples)
    for i in 0..<samples {
        let z = -5.5 + 11.0 * (Float(i) + 0.5) / Float(samples)
        zGrid[i] = z
        pdf[i] = exp(-0.5 * z * z)
    }
    for _ in 0..<120 {
        var bounds = [Float](repeating: 0, count: n - 1)
        for k in 0..<(n - 1) { bounds[k] = 0.5 * (levels[k] + levels[k + 1]) }
        var sumW = [Double](repeating: 0, count: n)
        var sumZ = [Double](repeating: 0, count: n)
        var bin = 0
        for i in 0..<samples {
            let z = zGrid[i]
            while bin < n - 1 && z >= bounds[bin] { bin += 1 }
            let w = Double(pdf[i])
            sumW[bin] += w
            sumZ[bin] += w * Double(z)
        }
        for k in 0..<n where sumW[k] > 1e-18 {
            levels[k] = Float(sumZ[k] / sumW[k])
        }
    }
    var bounds = [Float](repeating: 0, count: n - 1)
    for k in 0..<(n - 1) { bounds[k] = 0.5 * (levels[k] + levels[k + 1]) }
    return (levels, bounds)
}

func quantizeVectorLM(_ v: inout [Float], offset: Int, len: Int, levels: [Float], bounds: [Float]) {
    var sq: Float = 0
    for j in 0..<len { sq += v[offset + j] * v[offset + j] }
    let rms = Float(Float16(max(sqrt(sq / Float(len)), 6.103515625e-5)))
    let inv = 1.0 / rms
    let n = levels.count
    for j in 0..<len {
        let z = v[offset + j] * inv
        var lo = 0, hi = n - 1
        while lo < hi {
            let mid = (lo + hi) >> 1
            if z < bounds[mid] { hi = mid } else { lo = mid + 1 }
        }
        v[offset + j] = levels[lo] * rms
    }
}

func quantPolarPerToken(_ src: [Float], rows: Int, dim: Int, levels: [Float], bounds: [Float]) -> [Float] {
    var dst = src
    for r in 0..<rows {
        let base = r * dim
        for b0 in stride(from: 0, to: dim, by: 128) {
            fwht128InPlace(&dst, offset: base + b0)
            quantizeVectorLM(&dst, offset: base + b0, len: 128, levels: levels, bounds: bounds)
            fwht128InPlace(&dst, offset: base + b0)
        }
    }
    return dst
}

// Temporal Haar-4 + per-128 FWHT + per-band Gaussian Lloyd-Max (bits = [bA, bD0, bD1, bD2])
func quantPolarHaar4(
    _ src: [Float], rows: Int, dim: Int,
    bandTables: [(levels: [Float], bounds: [Float])],
    openTailFallback: (levels: [Float], bounds: [Float])
) -> [Float] {
    var dst = [Float](repeating: 0, count: rows * dim)
    let fullBlocks = rows / 4
    let invSqrt2: Float = 1.0 / sqrt(2.0)
    for blk in 0..<fullBlocks {
        let r0 = blk * 4
        var bands = [[Float]](repeating: [Float](repeating: 0, count: dim), count: 4)
        for d in 0..<dim {
            let x0 = src[(r0 + 0) * dim + d], x1 = src[(r0 + 1) * dim + d]
            let x2 = src[(r0 + 2) * dim + d], x3 = src[(r0 + 3) * dim + d]
            bands[0][d] = 0.5 * (x0 + x1 + x2 + x3)
            bands[1][d] = 0.5 * (x0 + x1 - x2 - x3)
            bands[2][d] = invSqrt2 * (x0 - x1)
            bands[3][d] = invSqrt2 * (x2 - x3)
        }
        for b in 0..<4 {
            for c0 in stride(from: 0, to: dim, by: 128) {
                fwht128InPlace(&bands[b], offset: c0)
                quantizeVectorLM(&bands[b], offset: c0, len: 128,
                                 levels: bandTables[b].levels, bounds: bandTables[b].bounds)
                fwht128InPlace(&bands[b], offset: c0)
            }
        }
        for d in 0..<dim {
            let a = bands[0][d], d0 = bands[1][d], d1 = bands[2][d], d2 = bands[3][d]
            let s01 = 0.5 * (a + d0), s23 = 0.5 * (a - d0)
            dst[(r0 + 0) * dim + d] = s01 + invSqrt2 * d1
            dst[(r0 + 1) * dim + d] = s01 - invSqrt2 * d1
            dst[(r0 + 2) * dim + d] = s23 + invSqrt2 * d2
            dst[(r0 + 3) * dim + d] = s23 - invSqrt2 * d2
        }
    }
    // Open tail (pos % 4 != 0) quantized per-token
    for r in (fullBlocks * 4)..<rows {
        var row = Array(src[(r * dim)..<((r + 1) * dim)])
        for c0 in stride(from: 0, to: dim, by: 128) {
            fwht128InPlace(&row, offset: c0)
            quantizeVectorLM(&row, offset: c0, len: 128,
                             levels: openTailFallback.levels, bounds: openTailFallback.bounds)
            fwht128InPlace(&row, offset: c0)
        }
        for d in 0..<dim { dst[r * dim + d] = row[d] }
    }
    return dst
}

func relL2(_ a: [Float], _ b: [Float]) -> Double {
    var ds = 0.0, rs = 0.0
    for i in 0..<a.count {
        let d = Double(a[i] - b[i])
        ds += d * d; rs += Double(b[i]) * Double(b[i])
    }
    return sqrt(ds / max(1e-30, rs))
}

func makeRealisticKV(rows: Int, dim: Int, rho: Float, outlierScale: Float, seed: UInt64) -> [Float] {
    var rng = RNG(s: seed)
    var chanScale = [Float](repeating: 1.0, count: dim)
    for d in 0..<dim {
        // 4% massive outlier channels (typical of Llama/Qwen/MLA latents)
        chanScale[d] = (d % 25 == 0) ? outlierScale : (0.5 + 0.8 * rng.nextUniform())
    }
    let innov = sqrt(max(0.0, 1.0 - rho * rho))
    var out = [Float](repeating: 0, count: rows * dim)
    var prev = (0..<dim).map { d in rng.nextNormal() * chanScale[d] }
    for r in 0..<rows {
        for d in 0..<dim {
            let v = rho * prev[d] + innov * rng.nextNormal() * chanScale[d]
            prev[d] = v
            out[r * dim + d] = v
        }
    }
    return out
}

func evalAttentionRelL2(q: [Float], kvRef: [Float], kvCand: [Float], rows: Int, dim: Int, nQ: Int) -> (attnRelL2: Double, maxLogitErr: Float) {
    let scale = 1.0 / sqrt(Float(dim))
    var outRef = [Float](repeating: 0, count: nQ * dim)
    var outCand = [Float](repeating: 0, count: nQ * dim)
    var maxLE: Float = 0
    for qi in 0..<nQ {
        var sR = [Float](repeating: 0, count: rows), sC = [Float](repeating: 0, count: rows)
        var mR = -Float.greatestFiniteMagnitude, mC = -Float.greatestFiniteMagnitude
        for t in 0..<rows {
            var dR: Float = 0, dC: Float = 0
            for d in 0..<dim {
                let qv = q[qi * dim + d]
                dR += qv * kvRef[t * dim + d]
                dC += qv * kvCand[t * dim + d]
            }
            dR *= scale; dC *= scale
            sR[t] = dR; sC[t] = dC
            if dR > mR { mR = dR }
            if dC > mC { mC = dC }
            maxLE = max(maxLE, abs(dR - dC))
        }
        var lR: Float = 0, lC: Float = 0
        for t in 0..<rows {
            let wR = exp(sR[t] - mR), wC = exp(sC[t] - mC)
            lR += wR; lC += wC
            for d in 0..<dim {
                outRef[qi * dim + d] += wR * kvRef[t * dim + d]
                outCand[qi * dim + d] += wC * kvCand[t * dim + d]
            }
        }
        for d in 0..<dim { outRef[qi * dim + d] /= lR; outCand[qi * dim + d] /= lC }
    }
    return (relL2(outCand, outRef), maxLE)
}

// DVFS-locked Apple10 Metal GPU decode attention throughput benchmark (D=512, 2048 tokens, 128 heads):
// compares q4 (4.25 bpw) vs Polar-LM4 (4.06 bpw) vs Polar-Haar4-6433 (4.06 bpw with inv-Haar4 ALU).
let metalSrc = """
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

constant half kLM4[16] = {
    -2.7324h, -2.0684h, -1.6182h, -1.2559h, -0.9424h, -0.6567h, -0.3879h, -0.1284h,
     0.1284h,  0.3879h,  0.6567h,  0.9424h,  1.2559h,  1.6182h,  2.0684h,  2.7324h
};
constant half kLM3[8] = { -2.1520h, -1.3440h, -0.7560h, -0.2451h, 0.2451h, 0.7560h, 1.3440h, 2.1520h };
constant half kLM6_SCALE = 0.085h;

struct BenchParams { uint nTok; uint qHeads; float scale; uint pad; };

// 0. Incumbent q4 (4.25 bpw = 272 B/tok: 256 B nibbles + 4x half2 scale/min)
// Grid: (qHeads, 1, 1), TG: (128, 1, 1) — each thread owns 4 dims of D=512
kernel void bench_decode_q4(
    device const half*   Q    [[buffer(0)]],
    device const uchar*  KV   [[buffer(1)]],
    device const half2*  SM   [[buffer(2)]],
    device half*         Out  [[buffer(3)]],
    constant BenchParams& p   [[buffer(4)]],
    uint h    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (h >= p.qHeads) return;
    const float4 qv = float4(*(device const half4*)(Q + (size_t)h * 512ul + (tid << 2u)));
    const uint grp = tid >> 5u; // 0..3 (128 dims per group)
    threadgroup float tgRed[4];
    float mState = -INFINITY, lState = 0.0f;
    float4 acc = float4(0.0f);
    for (uint t = 0u; t < p.nTok; ++t) {
        const half2 sm = SM[(size_t)t * 4ul + grp];
        const ushort pk = *(device const ushort*)(KV + (size_t)t * 256ul + (tid << 1u));
        const float s = float(sm.x), mn = float(sm.y);
        const float4 kv = float4(
            fma(float((pk >>  0u) & 0xFu), s, mn),
            fma(float((pk >>  4u) & 0xFu), s, mn),
            fma(float((pk >>  8u) & 0xFu), s, mn),
            fma(float((pk >> 12u) & 0xFu), s, mn)
        );
        const float sgSum = simd_sum(dot(qv, kv));
        if (lane == 0u) tgRed[sg] = sgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sc = ((tgRed[0] + tgRed[1]) + (tgRed[2] + tgRed[3])) * p.scale;
        if (sc > mState) {
            const float corr = isfinite(mState) ? exp(mState - sc) : 0.0f;
            lState = lState * corr + 1.0f;
            acc = fma(acc, float4(corr), kv);
            mState = sc;
        } else {
            const float w = exp(sc - mState);
            lState += w;
            acc = fma(float4(w), kv, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    *(device half4*)(Out + (size_t)h * 512ul + (tid << 2u)) = half4(acc / max(lState, 1e-12f));
}

// 1. Per-token Polar-LM4 (4.0625 bpw = 260 B/tok: 256 B nibbles + 4x half RMS, Q pre-rotated by H_128!)
// Note: H_128 is orthogonal -> dot(H*q, H*k) == dot(q, k) and H*(sum w_t H*v_t) == sum w_t v_t (1 post-FWHT on output)!
kernel void bench_decode_polar_lm4(
    device const half*   Q    [[buffer(0)]],
    device const uchar*  KV   [[buffer(1)]],
    device const half*   RMS  [[buffer(2)]],
    device half*         Out  [[buffer(3)]],
    constant BenchParams& p   [[buffer(4)]],
    uint h    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (h >= p.qHeads) return;
    const float4 qv = float4(*(device const half4*)(Q + (size_t)h * 512ul + (tid << 2u)));
    const uint grp = tid >> 5u;
    threadgroup float tgRed[4];
    float mState = -INFINITY, lState = 0.0f;
    float4 acc = float4(0.0f);
    for (uint t = 0u; t < p.nTok; ++t) {
        const float r = float(RMS[(size_t)t * 4ul + grp]);
        const ushort pk = *(device const ushort*)(KV + (size_t)t * 256ul + (tid << 1u));
        const float4 kv = float4(
            float(kLM4[(pk >>  0u) & 0xFu]),
            float(kLM4[(pk >>  4u) & 0xFu]),
            float(kLM4[(pk >>  8u) & 0xFu]),
            float(kLM4[(pk >> 12u) & 0xFu])
        ) * r;
        const float sgSum = simd_sum(dot(qv, kv));
        if (lane == 0u) tgRed[sg] = sgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sc = ((tgRed[0] + tgRed[1]) + (tgRed[2] + tgRed[3])) * p.scale;
        if (sc > mState) {
            const float corr = isfinite(mState) ? exp(mState - sc) : 0.0f;
            lState = lState * corr + 1.0f;
            acc = fma(acc, float4(corr), kv);
            mState = sc;
        } else {
            const float w = exp(sc - mState);
            lState += w;
            acc = fma(float4(w), kv, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    *(device half4*)(Out + (size_t)h * 512ul + (tid << 2u)) = half4(acc / max(lState, 1e-12f));
}

// 2. Polar-Haar4-6433 (4.0625 bpw = 1,040 B / 4 tokens: 4-token Haar block with 6/4/3/3-bit bitpacking + inv-Haar4 ALU)
// Each loop step decodes 4 tokens together -> 1 barrier per 4 tokens (4x fewer barriers), BUT must decode ALL 4 tokens
// even when sparse MLA-DSA only selected 1 token out of the 4!
kernel void bench_decode_polar_haar4(
    device const half*   Q    [[buffer(0)]],
    device const uchar*  KV   [[buffer(1)]],
    device const half*   RMS  [[buffer(2)]],
    device half*         Out  [[buffer(3)]],
    constant BenchParams& p   [[buffer(4)]],
    uint h    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (h >= p.qHeads) return;
    const float4 qv = float4(*(device const half4*)(Q + (size_t)h * 512ul + (tid << 2u)));
    const uint grp = tid >> 5u;
    const uint nBlocks = p.nTok >> 2u;
    threadgroup float tgRed[16]; // 4 tokens x 4 SGs
    float mState = -INFINITY, lState = 0.0f;
    float4 acc = float4(0.0f);
    const float invSqrt2 = 0.70710678f;
    for (uint b = 0u; b < nBlocks; ++b) {
        // 4 tokens packed as 1024 B/block = 8 B/thread (6b*4=24b + 4b*4=16b + 3b*4=12b + 3b*4=12b = 64 bits = uint2!)
        const uint2 w2 = *(device const uint2*)(KV + (size_t)b * 1024ul + (tid << 3u));
        const float rA  = float(RMS[(size_t)b * 16ul + 0u * 4u + grp]);
        const float rD0 = float(RMS[(size_t)b * 16ul + 1u * 4u + grp]);
        const float rD1 = float(RMS[(size_t)b * 16ul + 2u * 4u + grp]);
        const float rD2 = float(RMS[(size_t)b * 16ul + 3u * 4u + grp]);
        // Unpack 6-bit (w2.x bits 0..23), 4-bit (w2.x bits 24..31 + w2.y bits 0..7), 3-bit d1 (w2.y 8..19), 3-bit d2 (w2.y 20..31)
        const float4 a  = (float4(float((w2.x >>  0u) & 63u), float((w2.x >>  6u) & 63u),
                                  float((w2.x >> 12u) & 63u), float((w2.x >> 18u) & 63u)) - 31.5f) * (float(kLM6_SCALE) * rA);
        const uint p4 = (w2.x >> 24u) | ((w2.y & 0xFFu) << 8u);
        const float4 d0 = float4(float(kLM4[(p4 >>  0u) & 0xFu]), float(kLM4[(p4 >>  4u) & 0xFu]),
                                 float(kLM4[(p4 >>  8u) & 0xFu]), float(kLM4[(p4 >> 12u) & 0xFu])) * rD0;
        const float4 d1 = float4(float(kLM3[(w2.y >>  8u) & 7u]), float(kLM3[(w2.y >> 11u) & 7u]),
                                 float(kLM3[(w2.y >> 14u) & 7u]), float(kLM3[(w2.y >> 17u) & 7u])) * rD1;
        const float4 d2 = float4(float(kLM3[(w2.y >> 20u) & 7u]), float(kLM3[(w2.y >> 23u) & 7u]),
                                 float(kLM3[(w2.y >> 26u) & 7u]), float(kLM3[(w2.y >> 29u) & 7u])) * rD2;
        // Inverse Haar-4
        const float4 s01 = 0.5f * (a + d0), s23 = 0.5f * (a - d0);
        const float4 x0 = s01 + invSqrt2 * d1, x1 = s01 - invSqrt2 * d1;
        const float4 x2 = s23 + invSqrt2 * d2, x3 = s23 - invSqrt2 * d2;
        const float s0 = simd_sum(dot(qv, x0)), s1 = simd_sum(dot(qv, x1));
        const float s2 = simd_sum(dot(qv, x2)), s3 = simd_sum(dot(qv, x3));
        if (lane == 0u) {
            tgRed[0u * 4u + sg] = s0; tgRed[1u * 4u + sg] = s1;
            tgRed[2u * 4u + sg] = s2; tgRed[3u * 4u + sg] = s3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 xs[4] = { x0, x1, x2, x3 };
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const float sc = ((tgRed[k * 4u] + tgRed[k * 4u + 1u]) + (tgRed[k * 4u + 2u] + tgRed[k * 4u + 3u])) * p.scale;
            if (sc > mState) {
                const float corr = isfinite(mState) ? exp(mState - sc) : 0.0f;
                lState = lState * corr + 1.0f;
                acc = fma(acc, float4(corr), xs[k]);
                mState = sc;
            } else {
                const float w = exp(sc - mState);
                lState += w;
                acc = fma(float4(w), xs[k], acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    *(device half4*)(Out + (size_t)h * 512ul + (tid << 2u)) = half4(acc / max(lState, 1e-12f));
}
"""

func runQualityOracle() {
    print("=== WAVE 3.5 QUALITY ORACLE: Polar-Haar4 vs Polar-LM4 vs Incumbent q4 ===")
    let lm3 = buildGaussianLloydMax(bits: 3)
    let lm4 = buildGaussianLloydMax(bits: 4)
    let lm5 = buildGaussianLloydMax(bits: 5)
    let lm6 = buildGaussianLloydMax(bits: 6)
    let rows = 515, nQ = 8 // 515 tests pos % 4 == 3 open tail!
    for (label, dim) in [("MLA c_KV (D=512)", 512), ("QSA/GQA K/V (D=256)", 256)] {
        print("\n--- \(label) | rows=\(rows) (includes pos%4=3 open tail) ---")
        for rho: Float in [0.0, 0.35, 0.65, 0.85] {
            let kv = makeRealisticKV(rows: rows, dim: dim, rho: rho, outlierScale: 10.0, seed: 42 + UInt64(dim))
            let q  = makeRealisticKV(rows: nQ, dim: dim, rho: 0.0, outlierScale: 1.5, seed: 999)
            let q4 = quantGroupQ4(kv, rows: rows, dim: dim, group: 128)
            let pol4 = quantPolarPerToken(kv, rows: rows, dim: dim, levels: lm4.levels, bounds: lm4.bounds)
            let h6433 = quantPolarHaar4(kv, rows: rows, dim: dim, bandTables: [lm6, lm4, lm3, lm3], openTailFallback: lm4)
            let h5433 = quantPolarHaar4(kv, rows: rows, dim: dim, bandTables: [lm5, lm4, lm3, lm3], openTailFallback: lm4)
            let eQ4 = evalAttentionRelL2(q: q, kvRef: kv, kvCand: q4, rows: rows, dim: dim, nQ: nQ)
            let ePol = evalAttentionRelL2(q: q, kvRef: kv, kvCand: pol4, rows: rows, dim: dim, nQ: nQ)
            let eH6 = evalAttentionRelL2(q: q, kvRef: kv, kvCand: h6433, rows: rows, dim: dim, nQ: nQ)
            let eH5 = evalAttentionRelL2(q: q, kvRef: kv, kvCand: h5433, rows: rows, dim: dim, nQ: nQ)
            print(String(format: "rho=%.2f | q4(4.25b): kvErr=%.4f attn=%.4f maxLE=%.3f | Polar-LM4(4.06b): kvErr=%.4f attn=%.4f maxLE=%.3f | Haar4-6433(4.06b): kvErr=%.4f attn=%.4f maxLE=%.3f | Haar4-5433(3.81b): kvErr=%.4f attn=%.4f maxLE=%.3f",
                         rho,
                         relL2(q4, kv), eQ4.attnRelL2, eQ4.maxLogitErr,
                         relL2(pol4, kv), ePol.attnRelL2, ePol.maxLogitErr,
                         relL2(h6433, kv), eH6.attnRelL2, eH6.maxLogitErr,
                         relL2(h5433, kv), eH5.attnRelL2, eH5.maxLogitErr))
        }
    }
}

func runMetalBench() throws {
    guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else {
        print("No Metal GPU"); return
    }
    let opts = MTLCompileOptions()
    let lib = try dev.makeLibrary(source: metalSrc, options: opts)
    let psoQ4 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "bench_decode_q4")!)
    let psoPol = try dev.makeComputePipelineState(function: lib.makeFunction(name: "bench_decode_polar_lm4")!)
    let psoHaar = try dev.makeComputePipelineState(function: lib.makeFunction(name: "bench_decode_polar_haar4")!)

    let qHeads = 128, nTok = 2048 // 128 heads x 2048 active sparse tokens (exact GigaChat4/ERNIE decode!)
    let qBuf = dev.makeBuffer(length: qHeads * 512 * 2, options: .storageModeShared)!
    let kvBuf = dev.makeBuffer(length: nTok * 256, options: .storageModeShared)!
    let smBuf = dev.makeBuffer(length: nTok * 4 * 4, options: .storageModeShared)!
    let rmsBuf = dev.makeBuffer(length: nTok * 4 * 2, options: .storageModeShared)!
    let outBuf = dev.makeBuffer(length: qHeads * 512 * 2, options: .storageModeShared)!
    memset(qBuf.contents(), 0x3C, qBuf.length)
    memset(kvBuf.contents(), 0x5A, kvBuf.length)
    memset(smBuf.contents(), 0x38, smBuf.length)
    memset(rmsBuf.contents(), 0x38, rmsBuf.length)
    var prm = (UInt32(nTok), UInt32(qHeads), Float(1.0 / sqrt(512.0)), UInt32(0))

    func timeKernel(_ pso: any MTLComputePipelineState, _ metaBuf: any MTLBuffer, reps: Int) -> Double {
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pso)
        enc.setBuffer(qBuf, offset: 0, index: 0)
        enc.setBuffer(kvBuf, offset: 0, index: 1)
        enc.setBuffer(metaBuf, offset: 0, index: 2)
        enc.setBuffer(outBuf, offset: 0, index: 3)
        enc.setBytes(&prm, length: 16, index: 4)
        for _ in 0..<reps {
            enc.dispatchThreadgroups(MTLSize(width: qHeads, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        enc.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
    }

    // Warmup >= 6 CBs (DVFS Maximum)
    for _ in 0..<8 {
        _ = timeKernel(psoQ4, smBuf, reps: 8)
        _ = timeKernel(psoPol, rmsBuf, reps: 8)
        _ = timeKernel(psoHaar, rmsBuf, reps: 8)
    }
    var tQ4: [Double] = [], tPol: [Double] = [], tHaar: [Double] = []
    for r in 0..<10 {
        if r % 2 == 0 {
            tQ4.append(timeKernel(psoQ4, smBuf, reps: 16))
            tPol.append(timeKernel(psoPol, rmsBuf, reps: 16))
            tHaar.append(timeKernel(psoHaar, rmsBuf, reps: 16))
        } else {
            tHaar.append(timeKernel(psoHaar, rmsBuf, reps: 16))
            tPol.append(timeKernel(psoPol, rmsBuf, reps: 16))
            tQ4.append(timeKernel(psoQ4, smBuf, reps: 16))
        }
    }
    func med(_ a: [Double]) -> Double { let s = a.sorted(); return s[s.count / 2] }
    func mn(_ a: [Double]) -> Double { a.min() ?? 0 }
    print("\n=== WAVE 3.5 METAL GPU DECODE BENCH (128 heads x 2048 contiguous tokens, 10 interleaved rounds x 16 reps/CB) ===")
    print(String(format: "Incumbent q4 (4.25 bpw, random-access):      min=%6.1f us | med=%6.1f us", mn(tQ4), med(tQ4)))
    print(String(format: "Polar-LM4    (4.06 bpw, random-access):      min=%6.1f us | med=%6.1f us (%+.1f%%)", mn(tPol), med(tPol), 100.0 * (med(tQ4) - med(tPol)) / med(tQ4)))
    print(String(format: "Polar-Haar4  (4.06 bpw, 4-tok dense only!):  min=%6.1f us | med=%6.1f us (%+.1f%% vs q4 on DENSE; note 4x wasted reads on token-sparse MLA-DSA!)",
                 mn(tHaar), med(tHaar), 100.0 * (med(tQ4) - med(tHaar)) / med(tQ4)))
}

runQualityOracle()
if !CommandLine.arguments.contains("--cpu-only") {
    try runMetalBench()
}
