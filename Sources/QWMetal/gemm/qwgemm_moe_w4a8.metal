// qwgemm_moe_w4a8.metal — Compact decode (T<=16) and Metal 3 fallback MoE W4A8 (G64/G128/G256) kernels.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_w4a8_tile16.metalh"
#include "../include/qw_moe_f32_common.metalh"
using namespace metal;

struct QWMoECompactW4A8Params {
    uint N;
    uint K;
    uint numExperts;
    uint residentE;
    uint flags;
    float gateCap;
    float upCap;
};

static inline int8_t qw_moe_m3_rint(float v, float invSc) {
    return qw_is_finite_bits(v) ? int8_t(clamp(rint(v * invSc), -127.0f, 127.0f)) : int8_t(0);
}

static inline float qw_moe_m3_fabs(float v) {
    return qw_is_finite_bits(v) ? fabs(v) : 0.0f;
}

template <uint BITS, uint SUBS>
METAL_FUNC float2 qw_moe_w4a8_tile16_dot_tg(
    device const Tile16_IntNAX<BITS, SUBS>* wTile,
    threadgroup const int8_t* xq,
    float xsc,
    float xsum,
    uint lane, uint fm, uint fn)
{
    int sum0 = 0, sum1 = 0;
    _Pragma("clang loop unroll_count(4)")
    for (uint sub = 0; sub < SUBS; ++sub) {
        threadgroup const int8_t* xG = xq + (sub << 5u) + fn;
        const char4 xLo = *(threadgroup const char4*)xG;
        const char4 xHi = *(threadgroup const char4*)(xG + 16u);
        char4 w0Lo, w0Hi, w1Lo, w1Hi;
        if constexpr (BITS == 8u) {
            const uint4 w = wTile->qs[sub][lane];
            w0Lo = as_type<char4>(w.x);
            w1Lo = as_type<char4>(w.y);
            w0Hi = as_type<char4>(w.z);
            w1Hi = as_type<char4>(w.w);
        } else {
            const uint2 w = wTile->qs[sub][lane];
            w0Lo = as_type<char4>(w.x & 0x0F0F0F0Fu);
            w0Hi = as_type<char4>((w.x >> 4u) & 0x0F0F0F0Fu);
            w1Lo = as_type<char4>(w.y & 0x0F0F0F0Fu);
            w1Hi = as_type<char4>((w.y >> 4u) & 0x0F0F0F0Fu);
        }
        sum0 += int(w0Lo.x) * int(xLo.x) + int(w0Lo.y) * int(xLo.y) + int(w0Lo.z) * int(xLo.z) + int(w0Lo.w) * int(xLo.w)
              + int(w0Hi.x) * int(xHi.x) + int(w0Hi.y) * int(xHi.y) + int(w0Hi.z) * int(xHi.z) + int(w0Hi.w) * int(xHi.w);
        sum1 += int(w1Lo.x) * int(xLo.x) + int(w1Lo.y) * int(xLo.y) + int(w1Lo.z) * int(xLo.z) + int(w1Lo.w) * int(xLo.w)
              + int(w1Hi.x) * int(xHi.x) + int(w1Hi.y) * int(xHi.y) + int(w1Hi.z) * int(xHi.z) + int(w1Hi.w) * int(xHi.w);
    }
    sum0 += simd_shuffle_xor(sum0, ushort(1));
    sum0 += simd_shuffle_xor(sum0, ushort(8));
    sum1 += simd_shuffle_xor(sum1, ushort(1));
    sum1 += simd_shuffle_xor(sum1, ushort(8));
    if (fn == 0u) {
        const half2 sb0 = wTile->sb[fm];
        const half2 sb1 = wTile->sb[fm + 8u];
        if constexpr (BITS == 8u) {
            const float xbs = xsc * xsum;
            return float2(fma(float(sum0), float(sb0.x) * xsc, float(sb0.y) * xbs),
                          fma(float(sum1), float(sb1.x) * xsc, float(sb1.y) * xbs));
        } else {
            return float2(fma(float(sb0.y), xsum, float(sum0)) * (float(sb0.x) * xsc),
                          fma(float(sb1.y), xsum, float(sum1)) * (float(sb1.x) * xsc));
        }
    }
    return float2(0.0f);
}

template <uint SUBS>
METAL_FUNC void qw_moe_w4a8_quant_row_f32_tg(
    device const float* xRow, uint g, uint tid, uint sgi, uint lane,
    threadgroup int8_t* tgXq, threadgroup float* tgScSum)
{
    constexpr uint GRP = SUBS * 32u;
    if (sgi == 0u) {
        device const float* src = xRow + size_t(g) * GRP;
        if constexpr (SUBS == 2u) {
            const float2 f0 = *(device const float2*)(src + lane * 2u);
            const float lm = fmax(qw_moe_m3_fabs(f0.x), qw_moe_m3_fabs(f0.y));
            const float sc = float(half(fmax(simd_max(lm) / 127.0f, 5.96046448e-8f)));
            const float inv = 1.0f / sc;
            const char2 q0 = char2(qw_moe_m3_rint(f0.x, inv), qw_moe_m3_rint(f0.y, inv));
            *(threadgroup char2*)(tgXq + lane * 2u) = q0;
            const int sum = simd_sum(int(q0.x) + int(q0.y));
            if (lane == 0u) { tgScSum[0] = sc; tgScSum[1] = float(sum); }
        } else if constexpr (SUBS == 4u) {
            const float4 f0 = *(device const float4*)(src + lane * 4u);
            const float lm = fmax(fmax(qw_moe_m3_fabs(f0.x), qw_moe_m3_fabs(f0.y)),
                                  fmax(qw_moe_m3_fabs(f0.z), qw_moe_m3_fabs(f0.w)));
            const float sc = float(half(fmax(simd_max(lm) / 127.0f, 5.96046448e-8f)));
            const float inv = 1.0f / sc;
            const char4 q0 = char4(qw_moe_m3_rint(f0.x, inv), qw_moe_m3_rint(f0.y, inv),
                                   qw_moe_m3_rint(f0.z, inv), qw_moe_m3_rint(f0.w, inv));
            *(threadgroup char4*)(tgXq + lane * 4u) = q0;
            const int sum = simd_sum(int(q0.x) + int(q0.y) + int(q0.z) + int(q0.w));
            if (lane == 0u) { tgScSum[0] = sc; tgScSum[1] = float(sum); }
        } else {
            const float4 f0 = *(device const float4*)(src + lane * 8u);
            const float4 f1 = *(device const float4*)(src + lane * 8u + 4u);
            float lm = fmax(fmax(qw_moe_m3_fabs(f0.x), qw_moe_m3_fabs(f0.y)),
                            fmax(qw_moe_m3_fabs(f0.z), qw_moe_m3_fabs(f0.w)));
            lm = fmax(lm, fmax(fmax(qw_moe_m3_fabs(f1.x), qw_moe_m3_fabs(f1.y)),
                               fmax(qw_moe_m3_fabs(f1.z), qw_moe_m3_fabs(f1.w))));
            const float sc = float(half(fmax(simd_max(lm) / 127.0f, 5.96046448e-8f)));
            const float inv = 1.0f / sc;
            const char4 q0 = char4(qw_moe_m3_rint(f0.x, inv), qw_moe_m3_rint(f0.y, inv),
                                   qw_moe_m3_rint(f0.z, inv), qw_moe_m3_rint(f0.w, inv));
            const char4 q1 = char4(qw_moe_m3_rint(f1.x, inv), qw_moe_m3_rint(f1.y, inv),
                                   qw_moe_m3_rint(f1.z, inv), qw_moe_m3_rint(f1.w, inv));
            *(threadgroup char4*)(tgXq + lane * 8u) = q0;
            *(threadgroup char4*)(tgXq + lane * 8u + 4u) = q1;
            const int sum = simd_sum(int(q0.x) + int(q0.y) + int(q0.z) + int(q0.w)
                                   + int(q1.x) + int(q1.y) + int(q1.z) + int(q1.w));
            if (lane == 0u) { tgScSum[0] = sc; tgScSum[1] = float(sum); }
        }
    }
    (void)tid;
}

template <uint BITS, uint SUBS>
METAL_FUNC void qw_moe_compact_w4a8_gateup_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const float* x,
    device const int32_t* expertOff,
    device const int32_t* activeExperts,
    device const uint* activeArgs,
    device const int32_t* sortedTok,
    device const int32_t* sortedPairIdx,
    device float* actOut,
    device const Tile16_IntNAX<BITS, SUBS>* coldW,
    constant QWMoECompactW4A8Params& p,
    uint2 tg, uint tid, uint sgi, uint lane,
    threadgroup int8_t* tgXq,
    threadgroup float* tgScSum)
{
    if (tg.y >= activeArgs[0]) return;
    const uint rawExpert = uint(activeExperts[tg.y]);
    if (rawExpert >= p.numExperts) return;
    const int off = expertOff[rawExpert];
    const int cnt = expertOff[rawExpert + 1] - off;
    if (cnt <= 0) return;

    const uint I = p.N >> 1u;
    const uint c0 = tg.x * 32u;
    if (c0 >= I) return;
    const bool isCold = (p.residentE > 0u) && (rawExpert >= p.residentE);
    const uint expert = isCold ? (rawExpert - p.residentE) : rawExpert;
    const uint Kg = p.K / (SUBS * 32u);
    const size_t expTiles = size_t(p.N >> 4u) * Kg;
    device const Tile16_IntNAX<BITS, SUBS>* wExp = (isCold ? coldW : W) + size_t(expert) * expTiles;

    const uint tileInChunk = sgi >> 2u;
    const bool isValidSg = (tileInChunk < 2u) && (sgi < 4u);
    const uint rowTile = (c0 >> 4u) + (sgi & 1u);
    const bool isUp = (sgi & 2u) != 0u;
    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const bool sortedOut = (p.flags & 2u) != 0u;
    const float2 softcaps = float2(p.gateCap, p.upCap);

    // 4 simdgroups compute 32 gate+up cols: sgi 0,1 = gate tiles 0,1; sgi 2,3 = up tiles 0,1.
    const uint outTile = isUp ? ((c0 + I) >> 4u) + (sgi & 1u) : rowTile;
    for (uint bi = 0u; bi < uint(cnt); ++bi) {
        const uint idx = uint(off) + bi;
        const uint tok = uint(sortedTok[idx]);
        const uint pairSlot = sortedOut ? idx : uint(sortedPairIdx[idx]);
        float2 acc = float2(0.0f);
        device const float* xRow = x + size_t(tok) * p.K;
        for (uint g = 0u; g < Kg; ++g) {
            qw_moe_w4a8_quant_row_f32_tg<SUBS>(xRow, g, tid, sgi, lane, tgXq, tgScSum);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (isValidSg && ((c0 + (sgi & 1u) * 16u) < I)) {
                acc += qw_moe_w4a8_tile16_dot_tg<BITS, SUBS>(
                    wExp + size_t(outTile) * Kg + g, tgXq, tgScSum[0], tgScSum[1], lane, fm, fn);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Share up results via tgScSum[2..65] and write activated outputs.
        if (fn == 0u && sgi >= 2u && sgi < 4u) {
            const uint base = 2u + (sgi & 1u) * 16u + fm;
            tgScSum[base] = acc.x;
            tgScSum[base + 8u] = acc.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (fn == 0u && sgi < 2u) {
            const uint col = c0 + (sgi & 1u) * 16u + fm;
            const uint base = 2u + (sgi & 1u) * 16u + fm;
            const float u0 = tgScSum[base], u1 = tgScSum[base + 8u];
            if (col < I) {
                const float v0 = QW_HAS_SOFTCAP ? qwg_moe_softcap_swiglu_val(acc.x, u0, softcaps) : qwg_swiglu_mul(acc.x, u0);
                actOut[size_t(pairSlot) * I + col] = v0;
            }
            if (col + 8u < I) {
                const float v1 = QW_HAS_SOFTCAP ? qwg_moe_softcap_swiglu_val(acc.y, u1, softcaps) : qwg_swiglu_mul(acc.y, u1);
                actOut[size_t(pairSlot) * I + col + 8u] = v1;
            }
        }
        if (bi + 1u < uint(cnt)) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint BITS, uint SUBS>
METAL_FUNC void qw_moe_compact_w4a8_down_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const float* x,
    device const int32_t* expertOff,
    device const int32_t* activeExperts,
    device const uint* activeArgs,
    device const int32_t* sortedPairIdx,
    device float* dnSlotOut,
    device const Tile16_IntNAX<BITS, SUBS>* coldW,
    constant QWMoECompactW4A8Params& p,
    uint2 tg, uint tid, uint sgi, uint lane,
    threadgroup int8_t* tgXq,
    threadgroup float* tgScSum)
{
    if (tg.y >= activeArgs[0]) return;
    const uint rawExpert = uint(activeExperts[tg.y]);
    if (rawExpert >= p.numExperts) return;
    const int off = expertOff[rawExpert];
    const int cnt = expertOff[rawExpert + 1] - off;
    if (cnt <= 0) return;

    const uint n0 = tg.x * 32u;
    if (n0 >= p.N) return;
    const bool isCold = (p.residentE > 0u) && (rawExpert >= p.residentE);
    const uint expert = isCold ? (rawExpert - p.residentE) : rawExpert;
    const uint Kg = p.K / (SUBS * 32u);
    const size_t expTiles = size_t(p.N >> 4u) * Kg;
    device const Tile16_IntNAX<BITS, SUBS>* wExp = (isCold ? coldW : W) + size_t(expert) * expTiles;

    const uint rowTile = (n0 >> 4u) + sgi;
    const bool isValidSg = (sgi < 2u) && (n0 + sgi * 16u < p.N);
    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const bool sortedOut = (p.flags & 2u) != 0u;

    for (uint bi = 0u; bi < uint(cnt); ++bi) {
        const uint idx = uint(off) + bi;
        const uint pairSlot = sortedOut ? idx : uint(sortedPairIdx[idx]);
        float2 acc = float2(0.0f);
        device const float* xRow = x + size_t(pairSlot) * p.K;
        for (uint g = 0u; g < Kg; ++g) {
            qw_moe_w4a8_quant_row_f32_tg<SUBS>(xRow, g, tid, sgi, lane, tgXq, tgScSum);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (isValidSg) {
                acc += qw_moe_w4a8_tile16_dot_tg<BITS, SUBS>(
                    wExp + size_t(rowTile) * Kg + g, tgXq, tgScSum[0], tgScSum[1], lane, fm, fn);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (fn == 0u && isValidSg) {
            const uint col = n0 + sgi * 16u + fm;
            if (col < p.N) dnSlotOut[size_t(pairSlot) * p.N + col] = acc.x;
            if (col + 8u < p.N) dnSlotOut[size_t(pairSlot) * p.N + col + 8u] = acc.y;
        }
    }
}

#define QW_MOE_INT_M3_SUITE(PREFIX, BITS, TAG, SUBS)                                    \
    kernel void qwg_moe_compact_##PREFIX##_##TAG##_gateup_f32(                          \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                        \
        device const float* x [[buffer(1)]], device const int32_t* expertOff [[buffer(2)]], \
        device const int32_t* activeExperts [[buffer(3)]], device const uint* activeArgs [[buffer(4)]], \
        device const int32_t* sortedTok [[buffer(5)]], device const int32_t* sortedPairIdx [[buffer(6)]], \
        device float* actOut [[buffer(7)]], device const Tile16_IntNAX<BITS, SUBS>* coldW [[buffer(8)]], \
        constant QWMoECompactW4A8Params& p [[buffer(9)]],                               \
        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
        uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
    {                                                                                   \
        threadgroup int8_t tgXq[SUBS * 32];                                             \
        threadgroup float tgScSum[68];                                                  \
        qw_moe_compact_w4a8_gateup_impl<BITS, SUBS>(                                    \
            W, x, expertOff, activeExperts, activeArgs, sortedTok, sortedPairIdx,       \
            actOut, coldW, p, tg, tid, sgi, lane, tgXq, tgScSum);                       \
    }                                                                                   \
    kernel void qwg_moe_compact_##PREFIX##_##TAG##_down_f32(                            \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                        \
        device const float* x [[buffer(1)]], device const int32_t* expertOff [[buffer(2)]], \
        device const int32_t* activeExperts [[buffer(3)]], device const uint* activeArgs [[buffer(4)]], \
        device const int32_t* sortedPairIdx [[buffer(5)]], device float* dnSlotOut [[buffer(6)]], \
        device const Tile16_IntNAX<BITS, SUBS>* coldW [[buffer(7)]],                    \
        constant QWMoECompactW4A8Params& p [[buffer(8)]],                               \
        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
        uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
    {                                                                                   \
        threadgroup int8_t tgXq[SUBS * 32];                                             \
        threadgroup float tgScSum[4];                                                   \
        qw_moe_compact_w4a8_down_impl<BITS, SUBS>(                                      \
            W, x, expertOff, activeExperts, activeArgs, sortedPairIdx,                  \
            dnSlotOut, coldW, p, tg, tid, sgi, lane, tgXq, tgScSum);                    \
    }

QW_MOE_INT_M3_SUITE(w4a8, 4u, g64,  2)
QW_MOE_INT_M3_SUITE(w4a8, 4u, g128, 4)
QW_MOE_INT_M3_SUITE(w4a8, 4u, g256, 8)
QW_MOE_INT_M3_SUITE(w8a8, 8u, g64,  2)
QW_MOE_INT_M3_SUITE(w8a8, 8u, g128, 4)
