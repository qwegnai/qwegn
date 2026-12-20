// ── General RoPE — the standard families' path (spec specs/07-qwrope.md) ──
// The 27B's fused norm+rope kernel is frozen: generalising it in place moved
// the golden's logits. This is the general kernel — the head's data window
// is runtime, the per-head norm is optional, the rope width is the model's
// rotary dims, and the partner exchange reads the partner from memory.
#include <metal_stdlib>
#include "include/qw_geometry_constants.metalh"
#include "include/qw_vec_pack.metalh"
using namespace metal;

typedef QWH8 H8;
static inline H8 asH8(uint4 w) { return qwg_u4_to_h8(w); }

template <bool RUNTIME_ROPE>
static inline void qwg_rope_qk_general_body(device const uint4* qIn,
                                            device const uint4* kIn,
                                            device uint4* qOut,
                                            device uint4* kOut,
                                            device const uint4* wq,
                                            device const uint4* wk,
                                            device const float* table,
                                            device uint4* normOut,
                                            constant uint4& flags,
                                            constant float& eps,
                                            device const uint4* qkvBias,
                                            uint2 tg,
                                            uint ti) {
    const uint s = tg.x;
    const bool isQ = tg.y < QW_Q_HEADS;
    const uint row = isQ ? tg.y : (tg.y - QW_Q_HEADS);
    const uint head = isQ ? (row * QW_Q_STRIDE) : row;
    const uint headU4 = flags.x;                          // headDim/8 uint4s per head
    const uint qRow = QW_QPROJ_OUT / 8u;                   // uint4s per q row
    const uint kRow = (QW_KV_HEADS * QW_HEAD_DIM) / 8u;    // uint4s per k row
    const size_t uOff = isQ ? ((size_t)s * qRow + (size_t)head * headU4)
                            : ((size_t)s * kRow + (size_t)row * headU4);
    device const uint4* src = (isQ ? qIn : kIn) + uOff;
    device uint4* dst = (isQ ? qOut : kOut) + uOff;
    device const uint4* w = (isQ ? wq : (wk + (size_t)row * headU4));
    const bool active = ti < headU4;
    const bool hasNorm = (flags.w & 1u) != 0u;
    const bool hasBias = (flags.w & 2u) != 0u;
    const size_t biasOff = isQ ? ((size_t)head * headU4)
                               : ((size_t)(QW_QPROJ_OUT / 8u) + (size_t)row * headU4);
    device const uint4* bPtr = qkvBias + biasOff;

    uint4 xw = active ? src[ti] : uint4(0u);
    H8 xv = asH8(xw);
    float xf[8];
    if (hasBias && active) {
        H8 bv = asH8(bPtr[ti]);
        for (int i = 0; i < 8; i++) xf[i] = float(xv.v[i]) + float(bv.v[i]);
    } else {
        for (int i = 0; i < 8; i++) xf[i] = float(xv.v[i]);
    }
    float xn[8];
    float rstd = 1.0f;
    if (hasNorm) {                                        // per-head norm (Qwen3 class)
        H8 wv = active ? asH8(w[ti]) : asH8(uint4(0u));
        float acc = 0.0f;
        for (int i = 0; i < 8; i++) { float v = xf[i]; acc += v * v; }
        rstd = rsqrt(simd_sum(acc) / float(headU4 * 8u) + eps);
        for (int i = 0; i < 8; i++) xn[i] = xf[i] * rstd * (float(wv.v[i]) + 1.0f);
    } else {
        for (int i = 0; i < 8; i++) xn[i] = xf[i];
    }

    if (flags.y && active) {
        H8 n16;
        for (int i = 0; i < 8; i++) n16.v[i] = half(xn[i]);
        const size_t qRowU4 = (size_t)QW_QPROJ_OUT / 8u;
        const size_t kRowU4 = (size_t)QW_KV_HEADS * headU4;
        const size_t nBase = isQ ? ((size_t)s * qRowU4 + (size_t)head * headU4)
                                 : ((size_t)flags.z + (size_t)s * kRowU4 + (size_t)row * headU4);
        normOut[nBase + ti] = qwg_h8_to_u4(n16);
    }

    // The roped dims pair k with k + ropeDims/2, which is ropeDims/16 uint4s
    // away — the partner lane in the 32-lane simdgroup. Bits 8..15 of flags.w
    // optionally override rotaryDims/8; bit 2 zeroes passthrough tail dims;
    // bit 3 skips RoPE completely (per-layer NoPE).
    const bool skipRope = RUNTIME_ROPE ? ((flags.w & 8u) != 0u) : false;
    const uint ropeOverride = RUNTIME_ROPE ? ((flags.w >> 8u) & 0xFFu) : 0u;
    const uint ropeSlots = RUNTIME_ROPE
        ? (skipRope ? 0u : (((ropeOverride != 0u) ? ropeOverride : (QW_ROPE_DIMS / 8u)) & ~1u))
        : (QW_ROPE_DIMS / 8u);
    const uint ropeDims = RUNTIME_ROPE ? (ropeSlots * 8u) : QW_ROPE_DIMS;
    const uint partnerHalf = RUNTIME_ROPE ? (ropeSlots >> 1u) : (QW_ROPE_DIMS / 16u);
    const bool zeroTail = RUNTIME_ROPE ? ((flags.w & 4u) != 0u) : false;

    uint4 o;
    if (ti < ropeSlots) {
        const bool firstHalf = ti < partnerHalf;
        const ushort srcLane = ushort((firstHalf ? (ti + partnerHalf) : (ti - partnerHalf)) & 31u);
        device const float* cs = table + (size_t)s * ropeDims;
        const uint pBase = (firstHalf ? ti : (ti - partnerHalf)) * 8u;
        H8 out8;
        for (int i = 0; i < 8; i++) {
            float pfi = simd_shuffle(xn[i], srcLane);
            uint p = pBase + uint(i);
            float c = cs[p], sn = cs[ropeDims / 2u + p];
            float rotv = firstHalf ? -pfi : pfi;
            out8.v[i] = half(xn[i] * c + rotv * sn);
        }
        o = qwg_h8_to_u4(out8);
    } else if (zeroTail) {
        o = uint4(0u);
    } else {                                               // passthrough dims
        H8 out8;
        for (int i = 0; i < 8; i++) out8.v[i] = half(xn[i]);
        o = qwg_h8_to_u4(out8);
    }
    if (active) dst[ti] = o;
    // The gate half of an interleaved [Q‖gate] row is never roped.
    if (isQ && QW_HAS_Q_GATE && active) {
        if (hasBias) {
            H8 gx = asH8(src[headU4 + ti]);
            H8 gb = asH8(qkvBias[(size_t)(head + 1u) * headU4 + ti]);
            H8 go;
            for (int i = 0; i < 8; i++) go.v[i] = half(float(gx.v[i]) + float(gb.v[i]));
            dst[headU4 + ti] = qwg_h8_to_u4(go);
        } else {
            dst[headU4 + ti] = src[headU4 + ti];
        }
    }
}

kernel void qwg_rope_qk_general(device const uint4* qIn      [[buffer(0)]],
                                device const uint4* kIn      [[buffer(1)]],
                                device uint4* qOut           [[buffer(2)]],
                                device uint4* kOut           [[buffer(3)]],
                                device const uint4* wq       [[buffer(4)]],
                                device const uint4* wk       [[buffer(5)]],
                                device const float* table    [[buffer(6)]],
                                device uint4* normOut        [[buffer(7)]],
                                constant uint4& flags        [[buffer(8)]],
                                constant float& eps          [[buffer(9)]],
                                device const uint4* qkvBias  [[buffer(10)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint ti [[thread_index_in_threadgroup]]) {
    qwg_rope_qk_general_body<false>(qIn, kIn, qOut, kOut, wq, wk, table, normOut, flags, eps, qkvBias, tg, ti);
}

kernel void qwg_rope_qk_general_override(device const uint4* qIn      [[buffer(0)]],
                                         device const uint4* kIn      [[buffer(1)]],
                                         device uint4* qOut           [[buffer(2)]],
                                         device uint4* kOut           [[buffer(3)]],
                                         device const uint4* wq       [[buffer(4)]],
                                         device const uint4* wk       [[buffer(5)]],
                                         device const float* table    [[buffer(6)]],
                                         device uint4* normOut        [[buffer(7)]],
                                         constant uint4& flags        [[buffer(8)]],
                                         constant float& eps          [[buffer(9)]],
                                         device const uint4* qkvBias  [[buffer(10)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         uint ti [[thread_index_in_threadgroup]]) {
    qwg_rope_qk_general_body<true>(qIn, kIn, qOut, kOut, wq, wk, table, normOut, flags, eps, qkvBias, tg, ti);
}

// ── General extract + RoPE (+ optional norm) + V copy ─────────────────────
// Reads the packed attnY row (attnTotalN halfs) and emits q, k and v.
template <bool RUNTIME_ROPE>
static inline void qwg_extract_rope_qk_general_body(device const uint4* attnY,
                                                    device uint4* qOut,
                                                    device uint4* kOut,
                                                    device uint4* vOut,
                                                    device const uint4* wq,
                                                    device const uint4* wk,
                                                    device const float* table,
                                                    constant uint4& flags,
                                                    constant float& eps,
                                                    device const uint4* qkvBias,
                                                    uint2 tg,
                                                    uint ti) {
    const uint s = tg.x;
    const bool isQ = tg.y < QW_Q_HEADS;
    const uint row = isQ ? tg.y : (tg.y - QW_Q_HEADS);
    const uint head = isQ ? (row * QW_Q_STRIDE) : row;
    const uint headU4 = flags.x;

    const uint inRowU4 = (flags.y != 0u) ? flags.y : ((QW_QPROJ_OUT + 2u * QW_KV_HEADS * QW_HEAD_DIM) / 8u);
    const size_t inRow = (size_t)s * inRowU4;
    const size_t srcOff = isQ ? (inRow + (size_t)head * headU4)
                              : (inRow + (size_t)QW_QPROJ_OUT / 8u + (size_t)row * headU4);
    device const uint4* src = attnY + srcOff;

    const size_t dstOff = isQ ? ((size_t)s * QW_QPROJ_OUT / 8u + (size_t)head * headU4)
                              : ((size_t)s * QW_KV_HEADS * QW_HEAD_DIM / 8u + (size_t)row * headU4);
    device uint4* dst = (isQ ? qOut : kOut) + dstOff;
    device const uint4* w = (isQ ? wq : (wk + (size_t)row * headU4));
    const bool active = ti < headU4;
    const bool hasNorm = (flags.w & 1u) != 0u;
    const bool hasBias = (flags.w & 2u) != 0u;
    const size_t biasOff = isQ ? ((size_t)head * headU4)
                               : ((size_t)(QW_QPROJ_OUT / 8u) + (size_t)row * headU4);
    device const uint4* bPtr = qkvBias + biasOff;

    uint4 xw = active ? src[ti] : uint4(0u);
    H8 xv = asH8(xw);
    float xf[8];
    if (hasBias && active) {
        H8 bv = asH8(bPtr[ti]);
        for (int i = 0; i < 8; i++) xf[i] = float(xv.v[i]) + float(bv.v[i]);
    } else {
        for (int i = 0; i < 8; i++) xf[i] = float(xv.v[i]);
    }
    float xn[8];
    float rstd = 1.0f;
    if (hasNorm) {
        float acc = 0.0f;
        for (int i = 0; i < 8; i++) { float v = xf[i]; acc += v * v; }
        rstd = rsqrt(simd_sum(acc) / float(headU4 * 8u) + eps);
        H8 wv = active ? asH8(w[ti]) : asH8(uint4(0u));
        for (int i = 0; i < 8; i++) xn[i] = xf[i] * rstd * (float(wv.v[i]) + 1.0f);
    } else {
        for (int i = 0; i < 8; i++) xn[i] = xf[i];
    }

    const bool skipRope = RUNTIME_ROPE ? ((flags.w & 8u) != 0u) : false;
    const uint ropeOverride = RUNTIME_ROPE ? ((flags.w >> 8u) & 0xFFu) : 0u;
    const uint ropeSlots = RUNTIME_ROPE
        ? (skipRope ? 0u : (((ropeOverride != 0u) ? ropeOverride : (QW_ROPE_DIMS / 8u)) & ~1u))
        : (QW_ROPE_DIMS / 8u);
    const uint ropeDims = RUNTIME_ROPE ? (ropeSlots * 8u) : QW_ROPE_DIMS;
    const uint partnerHalf = RUNTIME_ROPE ? (ropeSlots >> 1u) : (QW_ROPE_DIMS / 16u);
    const bool zeroTail = RUNTIME_ROPE ? ((flags.w & 4u) != 0u) : false;

    uint4 o;
    if (ti < ropeSlots) {
        const bool firstHalf = ti < partnerHalf;
        const ushort srcLane = ushort((firstHalf ? (ti + partnerHalf) : (ti - partnerHalf)) & 31u);
        device const float* cs = table + (size_t)s * ropeDims;
        const uint pBase = (firstHalf ? ti : (ti - partnerHalf)) * 8u;
        H8 out8;
        for (int i = 0; i < 8; i++) {
            float pfi = simd_shuffle(xn[i], srcLane);
            uint p = pBase + uint(i);
            float c = cs[p], sn = cs[ropeDims / 2u + p];
            float rotv = firstHalf ? -pfi : pfi;
            out8.v[i] = half(xn[i] * c + rotv * sn);
        }
        o = qwg_h8_to_u4(out8);
    } else if (zeroTail) {
        o = uint4(0u);
    } else {
        H8 out8;
        for (int i = 0; i < 8; i++) out8.v[i] = half(xn[i]);
        o = qwg_h8_to_u4(out8);
    }
    if (active) dst[ti] = o;
    if (isQ) {
        if (QW_HAS_Q_GATE && active) {
            if (hasBias) {
                H8 gx = asH8(src[headU4 + ti]);
                H8 gb = asH8(qkvBias[(size_t)(head + 1u) * headU4 + ti]);
                H8 go;
                for (int i = 0; i < 8; i++) go.v[i] = half(float(gx.v[i]) + float(gb.v[i]));
                dst[headU4 + ti] = qwg_h8_to_u4(go);
            } else {
                dst[headU4 + ti] = src[headU4 + ti];
            }
        }
    } else {
        if (active) {
            const size_t vOff = (size_t)row * headU4 + ti;
            const size_t vSrcOff = inRow + (size_t)(QW_QPROJ_OUT + QW_KV_HEADS * QW_HEAD_DIM) / 8u + vOff;
            const size_t vDstOff = (size_t)s * QW_KV_HEADS * QW_HEAD_DIM / 8u + vOff;
            if (hasBias) {
                H8 vx = asH8(attnY[vSrcOff]);
                H8 vb = asH8(qkvBias[(size_t)(QW_QPROJ_OUT + QW_KV_HEADS * QW_HEAD_DIM) / 8u + vOff]);
                H8 vo;
                for (int i = 0; i < 8; i++) vo.v[i] = half(float(vx.v[i]) + float(vb.v[i]));
                vOut[vDstOff] = qwg_h8_to_u4(vo);
            } else {
                vOut[vDstOff] = attnY[vSrcOff];
            }
        }
    }
}

kernel void qwg_extract_rope_qk_general(device const uint4* attnY   [[buffer(0)]],
                                        device uint4* qOut           [[buffer(1)]],
                                        device uint4* kOut           [[buffer(2)]],
                                        device uint4* vOut           [[buffer(3)]],
                                        device const uint4* wq       [[buffer(4)]],
                                        device const uint4* wk       [[buffer(5)]],
                                        device const float* table    [[buffer(6)]],
                                        constant uint4& flags        [[buffer(8)]],
                                        constant float& eps          [[buffer(7)]],
                                        device const uint4* qkvBias  [[buffer(9)]],
                                        uint2 tg [[threadgroup_position_in_grid]],
                                        uint ti [[thread_index_in_threadgroup]]) {
    qwg_extract_rope_qk_general_body<false>(attnY, qOut, kOut, vOut, wq, wk, table, flags, eps, qkvBias, tg, ti);
}

kernel void qwg_extract_rope_qk_general_override(device const uint4* attnY   [[buffer(0)]],
                                                 device uint4* qOut           [[buffer(1)]],
                                                 device uint4* kOut           [[buffer(2)]],
                                                 device uint4* vOut           [[buffer(3)]],
                                                 device const uint4* wq       [[buffer(4)]],
                                                 device const uint4* wk       [[buffer(5)]],
                                                 device const float* table    [[buffer(6)]],
                                                 constant uint4& flags        [[buffer(8)]],
                                                 constant float& eps          [[buffer(7)]],
                                                 device const uint4* qkvBias  [[buffer(9)]],
                                                 uint2 tg [[threadgroup_position_in_grid]],
                                                 uint ti [[thread_index_in_threadgroup]]) {
    qwg_extract_rope_qk_general_body<true>(attnY, qOut, kOut, vOut, wq, wk, table, flags, eps, qkvBias, tg, ti);
}

struct QWRopeZeroTailParams {
    uint seqLen;
    uint numHeads;
    uint headDim;
    uint rotaryDims;
    uint posOffset;
    uint zeroTail;
};

// Half-split RoPE over dims [0..<rotaryDims], copying or zeroing tail [rotaryDims..<headDim].
kernel void qwg_rope_zero_tail_f16(device const half*          x      [[buffer(0)]],
                                   device half*                out    [[buffer(1)]],
                                   device const float*         table  [[buffer(2)]],
                                   constant QWRopeZeroTailParams& p   [[buffer(3)]],
                                   uint2 tg [[threadgroup_position_in_grid]],
                                   uint ti  [[thread_index_in_threadgroup]]) {
    const uint hIdx = tg.x;
    const uint s = tg.y;
    if (hIdx >= p.numHeads || s >= p.seqLen) return;

    const size_t base = ((size_t)s * p.numHeads + hIdx) * p.headDim;
    device const float* cs = table + (size_t)(p.posOffset + s) * p.rotaryDims;
    const uint halfR = p.rotaryDims / 2u;

    for (uint d = ti; d < p.headDim; d += 32u) {
        if (d < halfR) {
            float x0 = float(x[base + d]);
            float x1 = float(x[base + d + halfR]);
            float c = cs[d];
            float sn = cs[d + halfR];
            out[base + d] = half(x0 * c - x1 * sn);
        } else if (d < p.rotaryDims) {
            uint pair = d - halfR;
            float x0 = float(x[base + pair]);
            float x1 = float(x[base + d]);
            float c = cs[pair];
            float sn = cs[pair + halfR];
            out[base + d] = half(x1 * c + x0 * sn);
        } else {
            out[base + d] = (p.zeroTail != 0u) ? half(0.0h) : x[base + d];
        }
    }
}

struct QWRopeIndexedParams {
    uint seqLen;
    uint numHeads;
    uint headDim;
    uint rotaryDims;
    uint zeroTail;
    uint llama4OrigMaxPos;
    float llama4Beta;
    uint tableRows;
};

// Half-split RoPE indexed by explicit per-token `posIds`, with optional Q-only Llama-4 scaling.
kernel void qwg_rope_indexed_f16(device const half*            x      [[buffer(0)]],
                                 device half*                  out    [[buffer(1)]],
                                 device const float*           table  [[buffer(2)]],
                                 device const uint*            posIds [[buffer(3)]],
                                 constant QWRopeIndexedParams& p      [[buffer(4)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint ti  [[thread_index_in_threadgroup]]) {
    const uint hIdx = tg.x;
    const uint s = tg.y;
    if (hIdx >= p.numHeads || s >= p.seqLen) return;

    const uint pos = min(posIds[s], (p.tableRows > 0u) ? (p.tableRows - 1u) : 0u);
    const size_t base = ((size_t)s * p.numHeads + hIdx) * p.headDim;
    device const float* cs = table + (size_t)pos * p.rotaryDims;
    const uint halfR = p.rotaryDims / 2u;
    const float qScale = (p.llama4Beta > 0.0f && p.llama4OrigMaxPos > 0u)
        ? (1.0f + p.llama4Beta * log(1.0f + float(pos / p.llama4OrigMaxPos)))
        : 1.0f;

    for (uint d = ti; d < p.headDim; d += 32u) {
        if (d < halfR) {
            float x0 = float(x[base + d]);
            float x1 = float(x[base + d + halfR]);
            float c = cs[d];
            float sn = cs[d + halfR];
            out[base + d] = half((x0 * c - x1 * sn) * qScale);
        } else if (d < p.rotaryDims) {
            uint pair = d - halfR;
            float x0 = float(x[base + pair]);
            float x1 = float(x[base + d]);
            float c = cs[pair];
            float sn = cs[pair + halfR];
            out[base + d] = half((x1 * c + x0 * sn) * qScale);
        } else {
            out[base + d] = (p.zeroTail != 0u) ? half(0.0h) : half(float(x[base + d]) * qScale);
        }
    }
}

struct QWDecisionSplitRopeQKVParams {
    uint seqLen;
    uint qHeads;
    uint kvHeads;
    uint headU4;
    uint rotaryDims;
    uint tableRows;
    uint posOffset;
    uint flags;
    float eps;
    float unitOffset;
    float llama4Beta;
    uint llama4OrigMaxPos;
};

// Fused QKV (or KV-only when qHeads == 0) split + optional bias + optional Q/K RMSNorm + optional half-split RoPE + V copy.
// flags: bit0=hasBias, bit1=hasQNorm, bit2=hasKNorm, bit3=hasRoPE, bit4=hasPosIds, bit5=zeroTail.
kernel void qwg_decision_split_rope_qkv_f16(device const uint4*                  qkvIn   [[buffer(0)]],
                                            device uint4*                        qOut    [[buffer(1)]],
                                            device uint4*                        kOut    [[buffer(2)]],
                                            device uint4*                        vOut    [[buffer(3)]],
                                            device const uint4*                  qkvBias [[buffer(4)]],
                                            device const uint4*                  qNorm   [[buffer(5)]],
                                            device const uint4*                  kNorm   [[buffer(6)]],
                                            device const float*                  table   [[buffer(7)]],
                                            device const uint*                   posIds  [[buffer(8)]],
                                            constant QWDecisionSplitRopeQKVParams& p     [[buffer(9)]],
                                            uint2 tg [[threadgroup_position_in_grid]],
                                            uint ti  [[thread_index_in_threadgroup]]) {
    const uint hIdx = tg.x;
    const uint s = tg.y;
    const uint totalHeads = p.qHeads + p.kvHeads;
    if (s >= p.seqLen || hIdx >= totalHeads) return;

    const bool isQ = (hIdx < p.qHeads);
    const uint localH = isQ ? hIdx : (hIdx - p.qHeads);
    const uint headU4 = p.headU4;
    const uint qRowU4 = p.qHeads * headU4;
    const uint kvRowU4 = p.kvHeads * headU4;
    const uint inRowU4 = qRowU4 + 2u * kvRowU4;
    const bool active = (ti < headU4);

    const bool hasBias = (p.flags & 1u) != 0u;
    const bool doNorm = isQ ? ((p.flags & 2u) != 0u) : ((p.flags & 4u) != 0u);
    const bool hasRoPE = (p.flags & 8u) != 0u;
    const bool hasPosIds = (p.flags & 16u) != 0u;
    const bool zeroTail = (p.flags & 32u) != 0u;

    const size_t headBiasOff = isQ ? ((size_t)localH * headU4) : ((size_t)qRowU4 + (size_t)localH * headU4);
    const size_t inBase = (size_t)s * inRowU4 + headBiasOff;
    const uint4 xw = active ? qkvIn[inBase + ti] : uint4(0u);
    const H8 xv = asH8(xw);

    float xf[8];
    if (hasBias && active) {
        const H8 bv = asH8(qkvBias[headBiasOff + ti]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) xf[i] = float(xv.v[i]) + float(bv.v[i]);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) xf[i] = float(xv.v[i]);
    }

    float xn[8];
    if (doNorm) {
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc += xf[i] * xf[i];
        const float rstd = rsqrt(simd_sum(acc) / float(headU4 * 8u) + p.eps);
        device const uint4* nw = isQ ? qNorm : kNorm;
        const H8 wv = active ? asH8(nw[ti]) : asH8(uint4(0u));
        #pragma unroll
        for (int i = 0; i < 8; ++i) xn[i] = xf[i] * rstd * (float(wv.v[i]) + p.unitOffset);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) xn[i] = xf[i];
    }

    uint4 outU4;
    if (hasRoPE) {
        const uint rawPos = hasPosIds ? posIds[s] : (p.posOffset + s);
        const uint pos = min(rawPos, (p.tableRows > 0u) ? (p.tableRows - 1u) : 0u);
        const float qScale = (isQ && p.llama4Beta > 0.0f && p.llama4OrigMaxPos > 0u)
            ? (1.0f + p.llama4Beta * log(1.0f + float(pos / p.llama4OrigMaxPos)))
            : 1.0f;
        const uint ropeSlots = p.rotaryDims >> 3u;
        const uint partnerHalf = ropeSlots >> 1u;
        const bool firstHalf = (ti < partnerHalf);
        const ushort srcLane = ushort((firstHalf ? (ti + partnerHalf) : (ti - partnerHalf)) & 31u);
        float pfi[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) pfi[i] = simd_shuffle(xn[i], srcLane);

        if (ti < ropeSlots) {
            device const float* cs = table + (size_t)pos * p.rotaryDims;
            const uint pBase = (firstHalf ? ti : (ti - partnerHalf)) * 8u;
            const uint halfR = p.rotaryDims >> 1u;
            H8 out8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint idx = pBase + uint(i);
                const float c = cs[idx];
                const float sn = cs[halfR + idx];
                const float rv = firstHalf ? -pfi[i] : pfi[i];
                out8.v[i] = half((xn[i] * c + rv * sn) * qScale);
            }
            outU4 = qwg_h8_to_u4(out8);
        } else if (zeroTail) {
            outU4 = uint4(0u);
        } else {
            H8 out8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) out8.v[i] = half(xn[i] * qScale);
            outU4 = qwg_h8_to_u4(out8);
        }
    } else {
        H8 out8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) out8.v[i] = half(xn[i]);
        outU4 = qwg_h8_to_u4(out8);
    }

    if (active) {
        if (isQ) {
            qOut[(size_t)s * qRowU4 + (size_t)localH * headU4 + ti] = outU4;
        } else {
            kOut[(size_t)s * kvRowU4 + (size_t)localH * headU4 + ti] = outU4;
            const size_t vBiasOff = (size_t)(qRowU4 + kvRowU4) + (size_t)localH * headU4;
            const size_t vInOff = (size_t)s * inRowU4 + vBiasOff + ti;
            const size_t vOutOff = (size_t)s * kvRowU4 + (size_t)localH * headU4 + ti;
            if (hasBias) {
                const H8 vx = asH8(qkvIn[vInOff]);
                const H8 vb = asH8(qkvBias[vBiasOff + ti]);
                H8 vo;
                #pragma unroll
                for (int i = 0; i < 8; ++i) vo.v[i] = half(float(vx.v[i]) + float(vb.v[i]));
                vOut[vOutOff] = qwg_h8_to_u4(vo);
            } else {
                vOut[vOutOff] = qkvIn[vInOff];
            }
        }
    }
}

