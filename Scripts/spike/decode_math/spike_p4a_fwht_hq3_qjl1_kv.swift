// spike_p4a_fwht_hq3_qjl1_kv.swift — Law 32 Bounded Spike for Phase D (P4a):
// Post-RoPE Orthonormal FWHT + 3-bit Lloyd-Max (Rotated-HQ3_G128, 3.25 bpw) + Fast-JL 1-bit QJL1
// vs Incumbent q4_G128 (4.25 bpw) and q8 (8.25 bpw) on:
// (1) Heavy-tailed + outlier + needle attention quality oracle (d=128 & d=256),
// (2) Realistic M5 Max Metal paged-KV decode attention INCLUDING H_D on Q, K_new/V_new,
//     and inverse H_D on O before output gating (o * sigmoid(g)), <= 32 KiB constant space (Law 27).
import Foundation
import Metal

struct RNG {
    var s: UInt64
    mutating func nextU64() -> UInt64 {
        s = s &* 6364136223846793005 &+ 1442695040888963407
        return s
    }
    mutating func nextFloat() -> Float {
        Float((nextU64() >> 40) & 0xFFFFFF) / Float(1 << 24)
    }
    mutating func nextNormal() -> Float {
        let u1 = max(1e-7, nextFloat())
        let u2 = nextFloat()
        return sqrt(-2.0 * log(u1)) * cos(2.0 * Float.pi * u2)
    }
}

func fwhtInPlace(_ x: inout [Float], offset: Int, dim: Int) {
    var h = 1
    while h < dim {
        var i = 0
        while i < dim {
            for j in i..<(i + h) {
                let a = x[offset + j], b = x[offset + j + h]
                x[offset + j] = a + b
                x[offset + j + h] = a - b
            }
            i += h * 2
        }
        h <<= 1
    }
    let sc = 1.0 / sqrt(Float(dim))
    for j in 0..<dim { x[offset + j] *= sc }
}

func buildGaussianLloydMax(bits: Int) -> (levels: [Float], bounds: [Float]) {
    let n = 1 << bits
    var levels = (0..<n).map { -3.0 + 6.0 * (Float($0) + 0.5) / Float(n) }
    let samples = 4096
    let zGrid = (0..<samples).map { -5.5 + 11.0 * (Float($0) + 0.5) / Float(samples) }
    let pdf = zGrid.map { exp(-0.5 * $0 * $0) }
    for _ in 0..<120 {
        let bounds = (0..<(n - 1)).map { 0.5 * (levels[$0] + levels[$0 + 1]) }
        var sumW = [Double](repeating: 0, count: n)
        var sumZ = [Double](repeating: 0, count: n)
        var bin = 0
        for i in 0..<samples {
            while bin < n - 1 && zGrid[i] >= bounds[bin] { bin += 1 }
            sumW[bin] += Double(pdf[i])
            sumZ[bin] += Double(pdf[i] * zGrid[i])
        }
        for k in 0..<n where sumW[k] > 1e-18 { levels[k] = Float(sumZ[k] / sumW[k]) }
    }
    let bounds = (0..<(n - 1)).map { 0.5 * (levels[$0] + levels[$0 + 1]) }
    return (levels, bounds)
}

func softmax(_ s: [Double]) -> [Double] {
    let m = s.max() ?? 0
    let e = s.map { exp($0 - m) }
    let sum = e.reduce(0, +)
    return e.map { $0 / sum }
}

func klDiv(p: [Double], q: [Double]) -> Double {
    var kl = 0.0
    for i in 0..<p.count where p[i] > 1e-15 {
        kl += p[i] * log(p[i] / max(q[i], 1e-15))
    }
    return kl
}

// 1) Offline Quality Oracle: q4_G128 (4.25 bpw) vs Rotated-HQ3 (3.25 bpw) vs Rotated-HQ2+QJL1 (3.25) vs HQ3+QJL1 (4.25) vs HQ4 (4.25)
func runQualityOracle(dim: Int, seqLen: Int = 2048, queries: Int = 32) {
    var rng = RNG(s: 0xFACEB00C ^ UInt64(dim))
    let lm2 = buildGaussianLloydMax(bits: 2)
    let lm3 = buildGaussianLloydMax(bits: 3)
    let lm4 = buildGaussianLloydMax(bits: 4)
    let qjlSigns = (0..<dim).map { _ -> Float in rng.nextFloat() < 0.5 ? -1.0 : 1.0 }

    // Heavy-tailed channel outlier profile (post-RoPE LLM keys typically have 6x-12x outlier channels).
    var chanScale = [Float](repeating: 1.0, count: dim)
    for d in 0..<dim {
        if d % 16 == 0 || d % 16 == 1 { chanScale[d] = 9.0 }
        else if d % 8 == 0 { chanScale[d] = 3.5 }
    }
    var K = [Float](repeating: 0, count: seqLen * dim)
    for t in 0..<seqLen {
        for d in 0..<dim { K[t * dim + d] = rng.nextNormal() * chanScale[d] }
    }

    // Quantize K under all 5 schemes:
    var kQ4 = [Float](repeating: 0, count: seqLen * dim)
    var kHQ3 = [Float](repeating: 0, count: seqLen * dim)
    var kHQ4 = [Float](repeating: 0, count: seqLen * dim)
    var kHQ2 = [Float](repeating: 0, count: seqLen * dim)
    var qjlBits2 = [Float](repeating: 0, count: seqLen * dim)
    var qjlNorm2 = [Float](repeating: 0, count: seqLen)
    var qjlBits3 = [Float](repeating: 0, count: seqLen * dim)
    var qjlNorm3 = [Float](repeating: 0, count: seqLen)

    for t in 0..<seqLen {
        let base = t * dim
        // Incumbent q4_G128 (per-128 asymmetric)
        for g0 in stride(from: 0, to: dim, by: 128) {
            var mn = Float.greatestFiniteMagnitude, mx = -Float.greatestFiniteMagnitude
            for d in g0..<(g0 + 128) {
                let v = K[base + d]; if v < mn { mn = v }; if v > mx { mx = v }
            }
            let sc = Float(Float16(max((mx - mn) / 15.0, 6.103515625e-5)))
            let mn16 = Float(Float16(mn))
            let inv = sc > 0 ? 1.0 / sc : 0
            for d in g0..<(g0 + 128) {
                kQ4[base + d] = max(0, min(15, round((K[base + d] - mn16) * inv))) * sc + mn16
            }
        }
        // Rotated space (orthonormal FWHT per vector)
        var rot = Array(K[base..<(base + dim)])
        fwhtInPlace(&rot, offset: 0, dim: dim)
        var sq: Float = 0
        for d in 0..<dim { sq += rot[d] * rot[d] }
        let rms = Float(Float16(max(sqrt(sq / Float(dim)), 6.103515625e-5)))
        let invR = 1.0 / rms

        func quantLM(_ tbl: (levels: [Float], bounds: [Float])) -> [Float] {
            var out = [Float](repeating: 0, count: dim)
            for d in 0..<dim {
                let z = rot[d] * invR
                var lo = 0, hi = tbl.levels.count - 1
                while lo < hi { let mid = (lo + hi) >> 1; if z < tbl.bounds[mid] { hi = mid } else { lo = mid + 1 } }
                out[d] = tbl.levels[lo] * rms
            }
            return out
        }
        let q2 = quantLM(lm2), q3 = quantLM(lm3), q4 = quantLM(lm4)
        for d in 0..<dim {
            kHQ2[base + d] = q2[d]
            kHQ3[base + d] = q3[d]
            kHQ4[base + d] = q4[d]
        }
        // Fast-JL 1-bit residual sign sketch: S(r) = FWHT(D_rademacher * r)
        func buildQJL(quant: [Float], outBits: inout [Float], outNorm: inout [Float]) {
            var res = [Float](repeating: 0, count: dim)
            var rSq: Float = 0
            for d in 0..<dim { let r = rot[d] - quant[d]; rSq += r * r; res[d] = r * qjlSigns[d] }
            outNorm[t] = Float(Float16(sqrt(rSq)))
            fwhtInPlace(&res, offset: 0, dim: dim)
            for d in 0..<dim { outBits[base + d] = res[d] >= 0 ? 1.0 : -1.0 }
        }
        buildQJL(quant: q2, outBits: &qjlBits2, outNorm: &qjlNorm2)
        buildQJL(quant: q3, outBits: &qjlBits3, outNorm: &qjlNorm3)
    }

    let invSqrtD = 1.0 / sqrt(Double(dim))
    let qjlScale = sqrt(Double.pi / 2.0) / Double(dim)
    var klQ4 = 0.0, klHQ3 = 0.0, klHQ2QJL = 0.0, klHQ3QJL = 0.0, klHQ4 = 0.0
    var mseQ4 = 0.0, mseHQ3 = 0.0, mseHQ2QJL = 0.0, mseHQ3QJL = 0.0, mseHQ4 = 0.0
    var needleHit = [0, 0, 0, 0, 0]

    for qi in 0..<queries {
        let needleT = (qi * 53 + 17) % seqLen
        var q = [Float](repeating: 0, count: dim)
        // Plant realistic needle query aligned with K[needleT]
        for d in 0..<dim { q[d] = 0.42 * K[needleT * dim + d] / (chanScale[d] * chanScale[d]) + rng.nextNormal() * 0.45 }
        var qRot = q
        fwhtInPlace(&qRot, offset: 0, dim: dim)
        var qJL = (0..<dim).map { qRot[$0] * qjlSigns[$0] }
        fwhtInPlace(&qJL, offset: 0, dim: dim)

        var sEx = [Double](repeating: 0, count: seqLen)
        var sQ4 = [Double](repeating: 0, count: seqLen)
        var sHQ3 = [Double](repeating: 0, count: seqLen)
        var sHQ2Q = [Double](repeating: 0, count: seqLen)
        var sHQ3Q = [Double](repeating: 0, count: seqLen)
        var sHQ4 = [Double](repeating: 0, count: seqLen)

        for t in 0..<seqLen {
            let base = t * dim
            var dEx = 0.0, dQ4 = 0.0, d3 = 0.0, d2 = 0.0, d4 = 0.0, j2 = 0.0, j3 = 0.0
            for d in 0..<dim {
                let qv = Double(q[d]), qr = Double(qRot[d]), qj = Double(qJL[d])
                dEx += qv * Double(K[base + d])
                dQ4 += qv * Double(kQ4[base + d])
                d2 += qr * Double(kHQ2[base + d])
                d3 += qr * Double(kHQ3[base + d])
                d4 += qr * Double(kHQ4[base + d])
                j2 += qj * Double(qjlBits2[base + d])
                j3 += qj * Double(qjlBits3[base + d])
            }
            let est2Q = d2 + qjlScale * Double(qjlNorm2[t]) * j2
            let est3Q = d3 + qjlScale * Double(qjlNorm3[t]) * j3
            sEx[t] = dEx * invSqrtD
            sQ4[t] = dQ4 * invSqrtD
            sHQ3[t] = d3 * invSqrtD
            sHQ2Q[t] = est2Q * invSqrtD
            sHQ3Q[t] = est3Q * invSqrtD
            sHQ4[t] = d4 * invSqrtD
            mseQ4 += (sQ4[t] - sEx[t]) * (sQ4[t] - sEx[t])
            mseHQ3 += (sHQ3[t] - sEx[t]) * (sHQ3[t] - sEx[t])
            mseHQ2QJL += (sHQ2Q[t] - sEx[t]) * (sHQ2Q[t] - sEx[t])
            mseHQ3QJL += (sHQ3Q[t] - sEx[t]) * (sHQ3Q[t] - sEx[t])
            mseHQ4 += (sHQ4[t] - sEx[t]) * (sHQ4[t] - sEx[t])
        }
        let pEx = softmax(sEx)
        klQ4 += klDiv(p: pEx, q: softmax(sQ4))
        klHQ3 += klDiv(p: pEx, q: softmax(sHQ3))
        klHQ2QJL += klDiv(p: pEx, q: softmax(sHQ2Q))
        klHQ3QJL += klDiv(p: pEx, q: softmax(sHQ3Q))
        klHQ4 += klDiv(p: pEx, q: softmax(sHQ4))

        let topEx = sEx.indices.max(by: { sEx[$0] < sEx[$1] })!
        let cands = [sQ4, sHQ3, sHQ2Q, sHQ3Q, sHQ4]
        for i in 0..<5 { if cands[i].indices.max(by: { cands[i][$0] < cands[i][$1] }) == topEx { needleHit[i] += 1 } }
    }
    let N = Double(queries * seqLen), Q = Double(queries)
    print(String(format: "=== P4a KV Quality Oracle (d=%d, seq=%d, heavy-tailed 9x outliers) ===", dim, seqLen))
    print(String(format: "  q4_G128       (4.25 bpw): KL=%.5f  scoreRMSE=%.4f  top1=%d/%d", klQ4/Q, sqrt(mseQ4/N), needleHit[0], queries))
    print(String(format: "  Rot-HQ3_G128  (3.25 bpw): KL=%.5f (%.2fx vs q4)  scoreRMSE=%.4f  top1=%d/%d", klHQ3/Q, (klQ4/Q)/max(1e-9, klHQ3/Q), sqrt(mseHQ3/N), needleHit[1], queries))
    print(String(format: "  Rot-HQ2+QJL1  (3.25 bpw): KL=%.5f (%.2fx vs q4)  scoreRMSE=%.4f  top1=%d/%d", klHQ2QJL/Q, (klQ4/Q)/max(1e-9, klHQ2QJL/Q), sqrt(mseHQ2QJL/N), needleHit[2], queries))
    print(String(format: "  Rot-HQ3+QJL1  (4.25 bpw): KL=%.5f (%.2fx vs q4)  scoreRMSE=%.4f  top1=%d/%d", klHQ3QJL/Q, (klQ4/Q)/max(1e-9, klHQ3QJL/Q), sqrt(mseHQ3QJL/N), needleHit[3], queries))
    print(String(format: "  Rot-HQ4_G128  (4.25 bpw): KL=%.5f (%.2fx vs q4)  scoreRMSE=%.4f  top1=%d/%d", klHQ4/Q, (klQ4/Q)/max(1e-9, klHQ4/Q), sqrt(mseHQ4/N), needleHit[4], queries))
}

runQualityOracle(dim: 128)
runQualityOracle(dim: 256)

// 2) Real M5 Max Metal Paged-KV Decode Benchmark (64K context, hd=128, nKV=8, gqa=4, splits=16 -> 128 TGs)
// Includes full H_D on Q, inverse H_D on O + sigmoid output gate, and paged page-table indirection!
let metalSrc = """
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

constant half kLM3[8] = {
    -2.1519h, -1.3439h, -0.7560h, -0.2451h, 0.2451h, 0.7560h, 1.3439h, 2.1519h
};

// In-register 128-point orthonormal FWHT across 32 simdgroup lanes (4 floats/lane, 0 TG SRAM).
inline void fwht128_sg(thread float4& v, uint lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma unroll
    for (ushort s = 1u; s < 32u; s <<= 1u) {
        const bool neg = (lane & s) != 0u;
        float4 p = float4(
            simd_shuffle_xor(v.x, s), simd_shuffle_xor(v.y, s),
            simd_shuffle_xor(v.z, s), simd_shuffle_xor(v.w, s)
        );
        v = neg ? (p - v) : (v + p);
    }
    v *= 0.08838834764831844f; // 1 / sqrt(128)
}

struct KVBenchParams {
    uint nTokens;
    uint nKV;
    uint gqaRatio;
    uint splits;
};

// Incumbent paged q4_G128 (64 B K + 4 B meta, 64 B V + 4 B meta = 136 B/tok/kvHead).
kernel void qwg_spike_paged_q4_decode(
    device const half*  qBuf      [[buffer(0)]],
    device const half*  gateBuf   [[buffer(1)]],
    device const uint*  pageTable [[buffer(2)]],
    device const uchar* kPool     [[buffer(3)]],
    device const uchar* vPool     [[buffer(4)]],
    device const half2* kMeta     [[buffer(5)]],
    device const half2* vMeta     [[buffer(6)]],
    device float*       partOut   [[buffer(7)]],
    constant KVBenchParams& p     [[buffer(8)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    const uint sp = tg.x, kvh = tg.y;
    const uint sg = tid >> 5u, lane = tid & 31u;
    if (sg >= p.gqaRatio) return;
    const uint qh = kvh * p.gqaRatio + sg;
    const uint perSp = (p.nTokens + p.splits - 1u) / p.splits;
    const uint t0 = sp * perSp, t1 = min(p.nTokens, t0 + perSp);
    const float4 qv = float4(((device const half4*)(qBuf + qh * 128u))[lane]) * 0.08838834764831844f;
    float4 accO = float4(0.0f);
    float m = -1e30f, l = 0.0f;

    for (uint t = t0; t < t1; ++t) {
        const uint phys = (pageTable[t >> 8u] << 8u) + (t & 255u);
        const size_t rowH = size_t(phys) * p.nKV + kvh;
        const half2 km = kMeta[rowH], vm = vMeta[rowH];
        const uchar2 kb = *(device const uchar2*)(kPool + rowH * 64u + lane * 2u);
        const uchar2 vb = *(device const uchar2*)(vPool + rowH * 64u + lane * 2u);
        const float4 kv = float4(float(kb.x & 0xFu), float(kb.x >> 4u),
                                 float(kb.y & 0xFu), float(kb.y >> 4u)) * float(km.x) + float(km.y);
        const float4 vv = float4(float(vb.x & 0xFu), float(vb.x >> 4u),
                                 float(vb.y & 0xFu), float(vb.y >> 4u)) * float(vm.x) + float(vm.y);
        const float sc = simd_sum(dot(qv, kv));
        const float newM = max(m, sc);
        const float alpha = (m > -1e20f) ? exp(m - newM) : 0.0f;
        const float w = exp(sc - newM);
        accO = accO * alpha + vv * w;
        l = l * alpha + w;
        m = newM;
    }
    const float4 gv = float4(((device const half4*)(gateBuf + qh * 128u))[lane]);
    accO *= 1.0f / (1.0f + exp(-gv));
    const size_t outB = (size_t(qh) * p.splits + sp) * 130u;
    *(device float4*)(partOut + outB + lane * 4u) = accO;
    if (lane == 0u) { partOut[outB + 128u] = m; partOut[outB + 129u] = l; }
}

// Rotated-HQ3_G128 (48 B K + 2 B rms, 48 B V + 2 B rms = 100 B/tok/kvHead -> -26.5% KV DRAM!).
// Packed 12 bits/lane = 48 B/row (stored as 16 x uint24 -> 12 uint32s/row; 3-bit unpack via 2 loads/row).
kernel void qwg_spike_paged_hq3_decode(
    device const half*   qBuf      [[buffer(0)]],
    device const half*   gateBuf   [[buffer(1)]],
    device const uint*   pageTable [[buffer(2)]],
    device const uint*   kPool     [[buffer(3)]], // [N, nKV, 12] u32 (384 bits = 128 * 3 bits)
    device const uint*   vPool     [[buffer(4)]], // [N, nKV, 12] u32
    device const half2*  kvRms     [[buffer(5)]], // [N, nKV] (kRms, vRms)
    device float*        partOut   [[buffer(6)]],
    constant KVBenchParams& p      [[buffer(7)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    const uint sp = tg.x, kvh = tg.y;
    const uint sg = tid >> 5u, lane = tid & 31u;
    if (sg >= p.gqaRatio) return;
    const uint qh = kvh * p.gqaRatio + sg;
    const uint perSp = (p.nTokens + p.splits - 1u) / p.splits;
    const uint t0 = sp * perSp, t1 = min(p.nTokens, t0 + perSp);

    // Rotate Q ONCE before the entire KV loop (orthogonal invariance: <Hq, Hk> == <q, k>!).
    float4 qv = float4(((device const half4*)(qBuf + qh * 128u))[lane]);
    fwht128_sg(qv, lane);
    qv *= 0.08838834764831844f;

    // Precompute lane's 12-bit slice location inside the 12-word (384-bit) row:
    const uint bitPos = lane * 12u;
    const uint wIdx = bitPos >> 5u;
    const uint bOff = bitPos & 31u;
    const bool crosses = (bOff > 20u);

    float4 accO = float4(0.0f);
    float m = -1e30f, l = 0.0f;
    for (uint t = t0; t < t1; ++t) {
        const uint phys = (pageTable[t >> 8u] << 8u) + (t & 255u);
        const size_t rowH = size_t(phys) * p.nKV + kvh;
        const half2 rms = kvRms[rowH];
        device const uint* kp = kPool + rowH * 12u;
        device const uint* vp = vPool + rowH * 12u;
        uint kw = kp[wIdx] >> bOff;
        uint vw = vp[wIdx] >> bOff;
        if (crosses) {
            kw |= kp[wIdx + 1u] << (32u - bOff);
            vw |= vp[wIdx + 1u] << (32u - bOff);
        }
        const float4 kv = float4(float(kLM3[kw & 7u]), float(kLM3[(kw >> 3u) & 7u]),
                                 float(kLM3[(kw >> 6u) & 7u]), float(kLM3[(kw >> 9u) & 7u])) * float(rms.x);
        const float4 vv = float4(float(kLM3[vw & 7u]), float(kLM3[(vw >> 3u) & 7u]),
                                 float(kLM3[(vw >> 6u) & 7u]), float(kLM3[(vw >> 9u) & 7u])) * float(rms.y);
        const float sc = simd_sum(dot(qv, kv));
        const float newM = max(m, sc);
        const float alpha = (m > -1e20f) ? exp(m - newM) : 0.0f;
        const float w = exp(sc - newM);
        accO = accO * alpha + vv * w;
        l = l * alpha + w;
        m = newM;
    }
    // Inverse FWHT ONCE on final split accumulator before sigmoid output gating (exact non-commuting order!).
    fwht128_sg(accO, lane);
    const float4 gv = float4(((device const half4*)(gateBuf + qh * 128u))[lane]);
    accO *= 1.0f / (1.0f + exp(-gv));
    const size_t outB = (size_t(qh) * p.splits + sp) * 130u;
    *(device float4*)(partOut + outB + lane * 4u) = accO;
    if (lane == 0u) { partOut[outB + 128u] = m; partOut[outB + 129u] = l; }
}

// Rotated-HQ3 + QJL1 (adds 16 B/tok/kvHead 1-bit K residual + 2 B resNorm -> 118 B/tok/kvHead vs 136 B q4).
kernel void qwg_spike_paged_hq3_qjl1_decode(
    device const half*   qBuf      [[buffer(0)]],
    device const half*   gateBuf   [[buffer(1)]],
    device const uint*   pageTable [[buffer(2)]],
    device const uint*   kPool     [[buffer(3)]],
    device const uint*   vPool     [[buffer(4)]],
    device const half2*  kvRms     [[buffer(5)]],
    device const uint*   qjlBits   [[buffer(6)]], // [N, nKV, 4] u32 (128 bits = 4 bits/lane)
    device const half*   qjlNorm   [[buffer(7)]], // [N, nKV]
    device float*        partOut   [[buffer(8)]],
    constant KVBenchParams& p      [[buffer(9)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    const uint sp = tg.x, kvh = tg.y;
    const uint sg = tid >> 5u, lane = tid & 31u;
    if (sg >= p.gqaRatio) return;
    const uint qh = kvh * p.gqaRatio + sg;
    const uint perSp = (p.nTokens + p.splits - 1u) / p.splits;
    const uint t0 = sp * perSp, t1 = min(p.nTokens, t0 + perSp);

    float4 qv = float4(((device const half4*)(qBuf + qh * 128u))[lane]);
    fwht128_sg(qv, lane);
    // Fast-JL query projection S*q = FWHT(D_rademacher * H*q) (0 constant LUT!)
    float4 sq = qv * float4((lane & 1u) ? -1.0f : 1.0f, (lane & 2u) ? -1.0f : 1.0f,
                            (lane & 4u) ? -1.0f : 1.0f, (lane & 8u) ? -1.0f : 1.0f);
    fwht128_sg(sq, lane);
    qv *= 0.08838834764831844f;
    sq *= (0.0097915f * 0.08838834764831844f); // sqrt(pi/2)/128 * 1/sqrt(128)

    const uint bitPos = lane * 12u;
    const uint wIdx = bitPos >> 5u;
    const uint bOff = bitPos & 31u;
    const bool crosses = (bOff > 20u);
    const uint jWord = lane >> 3u;
    const uint jShift = (lane & 7u) * 4u;

    float4 accO = float4(0.0f);
    float m = -1e30f, l = 0.0f;
    for (uint t = t0; t < t1; ++t) {
        const uint phys = (pageTable[t >> 8u] << 8u) + (t & 255u);
        const size_t rowH = size_t(phys) * p.nKV + kvh;
        const half2 rms = kvRms[rowH];
        device const uint* kp = kPool + rowH * 12u;
        device const uint* vp = vPool + rowH * 12u;
        uint kw = kp[wIdx] >> bOff, vw = vp[wIdx] >> bOff;
        if (crosses) { kw |= kp[wIdx + 1u] << (32u - bOff); vw |= vp[wIdx + 1u] << (32u - bOff); }
        const float4 kv = float4(float(kLM3[kw & 7u]), float(kLM3[(kw >> 3u) & 7u]),
                                 float(kLM3[(kw >> 6u) & 7u]), float(kLM3[(kw >> 9u) & 7u])) * float(rms.x);
        const float4 vv = float4(float(kLM3[vw & 7u]), float(kLM3[(vw >> 3u) & 7u]),
                                 float(kLM3[(vw >> 6u) & 7u]), float(kLM3[(vw >> 9u) & 7u])) * float(rms.y);
        const uint jb = (qjlBits[rowH * 4u + jWord] >> jShift) & 0xFu;
        const float4 sgn = float4((jb & 1u) ? 1.0f : -1.0f, (jb & 2u) ? 1.0f : -1.0f,
                                  (jb & 4u) ? 1.0f : -1.0f, (jb & 8u) ? 1.0f : -1.0f);
        const float sc = simd_sum(dot(qv, kv) + dot(sq, sgn) * float(qjlNorm[rowH]));
        const float newM = max(m, sc);
        const float alpha = (m > -1e20f) ? exp(m - newM) : 0.0f;
        const float w = exp(sc - newM);
        accO = accO * alpha + vv * w;
        l = l * alpha + w;
        m = newM;
    }
    fwht128_sg(accO, lane);
    const float4 gv = float4(((device const half4*)(gateBuf + qh * 128u))[lane]);
    accO *= 1.0f / (1.0f + exp(-gv));
    const size_t outB = (size_t(qh) * p.splits + sp) * 130u;
    *(device float4*)(partOut + outB + lane * 4u) = accO;
    if (lane == 0u) { partOut[outB + 128u] = m; partOut[outB + 129u] = l; }
}
// Attempt 2: Branchless 3-bit planar unpack (16 lanes x 2-bit low plane + 1-bit high plane, 0 branches, 0 LUT).
// Stores 128 x 3 bits = 48 B as 32B (2-bit plane: 1 byte/lane) + 16B (1-bit plane: 4 bits/lane) -> coalesced!
kernel void qwg_spike_paged_hq3_branchless_decode(
    device const half*   qBuf      [[buffer(0)]],
    device const half*   gateBuf   [[buffer(1)]],
    device const uint*   pageTable [[buffer(2)]],
    device const uchar*  kPlaneLo  [[buffer(3)]], // [N, nKV, 32] 2-bit plane (4 x 2-bit per lane)
    device const uchar*  kPlaneHi  [[buffer(4)]], // [N, nKV, 16] 1-bit plane (4 x 1-bit per lane)
    device const uchar*  vPlaneLo  [[buffer(5)]],
    device const uchar*  vPlaneHi  [[buffer(6)]],
    device const half2*  kvSc      [[buffer(7)]], // [N, nKV] (kSc, vSc)
    device float*        partOut   [[buffer(8)]],
    constant KVBenchParams& p      [[buffer(9)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]]
) {
    const uint sp = tg.x, kvh = tg.y;
    const uint sg = tid >> 5u, lane = tid & 31u;
    if (sg >= p.gqaRatio) return;
    const uint qh = kvh * p.gqaRatio + sg;
    const uint perSp = (p.nTokens + p.splits - 1u) / p.splits;
    const uint t0 = sp * perSp, t1 = min(p.nTokens, t0 + perSp);

    float4 qv = float4(((device const half4*)(qBuf + qh * 128u))[lane]);
    fwht128_sg(qv, lane);
    qv *= 0.08838834764831844f;

    const uint hiByte = lane >> 1u;
    const uint hiShift = (lane & 1u) * 4u;
    float4 accO = float4(0.0f);
    float m = -1e30f, l = 0.0f;
    for (uint t = t0; t < t1; ++t) {
        const uint phys = (pageTable[t >> 8u] << 8u) + (t & 255u);
        const size_t rowH = size_t(phys) * p.nKV + kvh;
        const half2 sc = kvSc[rowH];
        const uint klo = kPlaneLo[rowH * 32u + lane];
        const uint khi = (kPlaneHi[rowH * 16u + hiByte] >> hiShift) & 0xFu;
        const uint vlo = vPlaneLo[rowH * 32u + lane];
        const uint vhi = (vPlaneHi[rowH * 16u + hiByte] >> hiShift) & 0xFu;
        const float4 kv = (float4(float((klo & 3u) | ((khi & 1u) << 2u)),
                                  float(((klo >> 2u) & 3u) | ((khi & 2u) << 1u)),
                                  float(((klo >> 4u) & 3u) | (khi & 4u)),
                                  float(((klo >> 6u) & 3u) | ((khi & 8u) >> 1u))) - 3.5f) * float(sc.x);
        const float4 vv = (float4(float((vlo & 3u) | ((vhi & 1u) << 2u)),
                                  float(((vlo >> 2u) & 3u) | ((vhi & 2u) << 1u)),
                                  float(((vlo >> 4u) & 3u) | (vhi & 4u)),
                                  float(((vlo >> 6u) & 3u) | ((vhi & 8u) >> 1u))) - 3.5f) * float(sc.y);
        const float scv = simd_sum(dot(qv, kv));
        const float newM = max(m, scv);
        const float alpha = (m > -1e20f) ? exp(m - newM) : 0.0f;
        const float w = exp(scv - newM);
        accO = accO * alpha + vv * w;
        l = l * alpha + w;
        m = newM;
    }
    fwht128_sg(accO, lane);
    const float4 gv = float4(((device const half4*)(gateBuf + qh * 128u))[lane]);
    accO *= 1.0f / (1.0f + exp(-gv));
    const size_t outB = (size_t(qh) * p.splits + sp) * 130u;
    *(device float4*)(partOut + outB + lane * 4u) = accO;
    if (lane == 0u) { partOut[outB + 128u] = m; partOut[outB + 129u] = l; }
}
"""

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else {
    fputs("ERROR: No Metal device\n", stderr); exit(1)
}
let lib = try dev.makeLibrary(source: metalSrc, options: nil)
let psoQ4 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "qwg_spike_paged_q4_decode")!)
let psoHQ3 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "qwg_spike_paged_hq3_decode")!)
let psoHQ3B = try dev.makeComputePipelineState(function: lib.makeFunction(name: "qwg_spike_paged_hq3_branchless_decode")!)
let psoHQ3QJL = try dev.makeComputePipelineState(function: lib.makeFunction(name: "qwg_spike_paged_hq3_qjl1_decode")!)

struct KVBenchParams { var nTokens: UInt32; var nKV: UInt32; var gqaRatio: UInt32; var splits: UInt32 }
let nTokens = 65_536, nKV = 8, gqaRatio = 4, qHeads = nKV * gqaRatio, splits = 16
let numPages = nTokens / 256
var pages = Array(0..<UInt32(numPages))
pages.reverse() // realistic non-contiguous paged permutation
let ptBuf = dev.makeBuffer(bytes: pages, length: numPages * 4, options: .storageModeShared)!
let qBuf = dev.makeBuffer(length: qHeads * 128 * 2, options: .storageModeShared)!
let gBuf = dev.makeBuffer(length: qHeads * 128 * 2, options: .storageModeShared)!
let kQ4Buf = dev.makeBuffer(length: nTokens * nKV * 64, options: .storageModeShared)!
let vQ4Buf = dev.makeBuffer(length: nTokens * nKV * 64, options: .storageModeShared)!
let kMetaBuf = dev.makeBuffer(length: nTokens * nKV * 4, options: .storageModeShared)!
let vMetaBuf = dev.makeBuffer(length: nTokens * nKV * 4, options: .storageModeShared)!
let k3Buf = dev.makeBuffer(length: nTokens * nKV * 48, options: .storageModeShared)!
let v3Buf = dev.makeBuffer(length: nTokens * nKV * 48, options: .storageModeShared)!
let kLoBuf = dev.makeBuffer(length: nTokens * nKV * 32, options: .storageModeShared)!
let kHiBuf = dev.makeBuffer(length: nTokens * nKV * 16, options: .storageModeShared)!
let vLoBuf = dev.makeBuffer(length: nTokens * nKV * 32, options: .storageModeShared)!
let vHiBuf = dev.makeBuffer(length: nTokens * nKV * 16, options: .storageModeShared)!
let rmsBuf = dev.makeBuffer(length: nTokens * nKV * 4, options: .storageModeShared)!
let qjlBitBuf = dev.makeBuffer(length: nTokens * nKV * 16, options: .storageModeShared)!
let qjlNormBuf = dev.makeBuffer(length: nTokens * nKV * 2, options: .storageModeShared)!
let partOut = dev.makeBuffer(length: qHeads * splits * 130 * 4, options: .storageModeShared)!

var prm = KVBenchParams(nTokens: UInt32(nTokens), nKV: UInt32(nKV), gqaRatio: UInt32(gqaRatio), splits: UInt32(splits))
let reps = 8
func runBench(_ mode: Int) -> Double {
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    if mode == 0 {
        enc.setComputePipelineState(psoQ4)
        enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(gBuf, offset: 0, index: 1)
        enc.setBuffer(ptBuf, offset: 0, index: 2); enc.setBuffer(kQ4Buf, offset: 0, index: 3)
        enc.setBuffer(vQ4Buf, offset: 0, index: 4); enc.setBuffer(kMetaBuf, offset: 0, index: 5)
        enc.setBuffer(vMetaBuf, offset: 0, index: 6); enc.setBuffer(partOut, offset: 0, index: 7)
        enc.setBytes(&prm, length: MemoryLayout<KVBenchParams>.stride, index: 8)
    } else if mode == 1 {
        enc.setComputePipelineState(psoHQ3)
        enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(gBuf, offset: 0, index: 1)
        enc.setBuffer(ptBuf, offset: 0, index: 2); enc.setBuffer(k3Buf, offset: 0, index: 3)
        enc.setBuffer(v3Buf, offset: 0, index: 4); enc.setBuffer(rmsBuf, offset: 0, index: 5)
        enc.setBuffer(partOut, offset: 0, index: 6)
        enc.setBytes(&prm, length: MemoryLayout<KVBenchParams>.stride, index: 7)
    } else if mode == 2 {
        enc.setComputePipelineState(psoHQ3QJL)
        enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(gBuf, offset: 0, index: 1)
        enc.setBuffer(ptBuf, offset: 0, index: 2); enc.setBuffer(k3Buf, offset: 0, index: 3)
        enc.setBuffer(v3Buf, offset: 0, index: 4); enc.setBuffer(rmsBuf, offset: 0, index: 5)
        enc.setBuffer(qjlBitBuf, offset: 0, index: 6); enc.setBuffer(qjlNormBuf, offset: 0, index: 7)
        enc.setBuffer(partOut, offset: 0, index: 8)
        enc.setBytes(&prm, length: MemoryLayout<KVBenchParams>.stride, index: 9)
    } else {
        enc.setComputePipelineState(psoHQ3B)
        enc.setBuffer(qBuf, offset: 0, index: 0); enc.setBuffer(gBuf, offset: 0, index: 1)
        enc.setBuffer(ptBuf, offset: 0, index: 2); enc.setBuffer(kLoBuf, offset: 0, index: 3)
        enc.setBuffer(kHiBuf, offset: 0, index: 4); enc.setBuffer(vLoBuf, offset: 0, index: 5)
        enc.setBuffer(vHiBuf, offset: 0, index: 6); enc.setBuffer(rmsBuf, offset: 0, index: 7)
        enc.setBuffer(partOut, offset: 0, index: 8)
        enc.setBytes(&prm, length: MemoryLayout<KVBenchParams>.stride, index: 9)
    }
    for _ in 0..<reps {
        enc.dispatchThreadgroups(MTLSize(width: splits, height: nKV, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: gqaRatio * 32, height: 1, depth: 1))
    }
    enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}

for _ in 0..<4 { _ = runBench(0); _ = runBench(1); _ = runBench(2); _ = runBench(3) }
var t0 = [Double](), t1 = [Double](), t2 = [Double](), t3 = [Double]()
for _ in 0..<10 {
    t0.append(runBench(0))
    t1.append(runBench(1))
    t2.append(runBench(2))
    t3.append(runBench(3))
}
t0.sort(); t1.sort(); t2.sort(); t3.sort()
print(String(format: "M5 Max Metal Paged KV Decode (64K, 8kvH, gqa=4, hd=128, w/ H_D Q+O+Gate): q4_G128=%.1f us | Rot-HQ3(LM3)=%.1f us (%.2fx) | Rot-HQ3(branchless2+1)=%.1f us (%.2fx) | Rot-HQ3+QJL1=%.1f us (%.2fx)",
             t0[5], t1[5], t0[5] / t1[5], t3[5], t0[5] / t3[5], t2[5], t0[5] / t2[5]))
