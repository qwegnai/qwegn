// qwgemm_moe_w4a8.metal — Direct W*A16 compact (T<=8) and T=1 routed MoE kernels on Tile16_W{4,8}A8.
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

template <uint BITS, uint SUBS>
METAL_FUNC void qw_moe_w4a16_accum_sub(
    uint4 w8, uint2 w4, device const float* xf,
    thread float& dot0, thread float& dot1, thread float& xSum)
{
    const float4 xLo = *(device const float4*)(xf);
    const float4 xHi = *(device const float4*)(xf + 16u);
    xSum += (xLo.x + xLo.y) + (xLo.z + xLo.w) + (xHi.x + xHi.y) + (xHi.z + xHi.w);
    if constexpr (BITS == 8u) {
        dot0 += dot(float4(as_type<char4>(w8.x)), xLo) + dot(float4(as_type<char4>(w8.z)), xHi);
        dot1 += dot(float4(as_type<char4>(w8.y)), xLo) + dot(float4(as_type<char4>(w8.w)), xHi);
    } else {
        dot0 += dot(float4(as_type<uchar4>(w4.x & 0x0F0F0F0Fu)), xLo)
              + dot(float4(as_type<uchar4>((w4.x >> 4u) & 0x0F0F0F0Fu)), xHi);
        dot1 += dot(float4(as_type<uchar4>(w4.y & 0x0F0F0F0Fu)), xLo)
              + dot(float4(as_type<uchar4>((w4.y >> 4u) & 0x0F0F0F0Fu)), xHi);
    }
}

template <uint BITS>
METAL_FUNC void qw_moe_w4a16_fold_sb(
    float dot0, float dot1, float xSum, half2 sb0, half2 sb1,
    thread float& acc0, thread float& acc1)
{
    if (BITS == 8u || QW_TILE16_DIRECT_BIAS) {
        acc0 = fma(dot0, float(sb0.x), fma(float(sb0.y), xSum, acc0));
        acc1 = fma(dot1, float(sb1.x), fma(float(sb1.y), xSum, acc1));
    } else {
        acc0 = fma(fma(float(sb0.y), xSum, dot0), float(sb0.x), acc0);
        acc1 = fma(fma(float(sb1.y), xSum, dot1), float(sb1.x), acc1);
    }
}

template <uint BITS, uint SUBS>
METAL_FUNC float2 qw_moe_w4a16_tile16_dot_slice(
    device const Tile16_IntNAX<BITS, SUBS>* wRowTile,
    device const float* xRow,
    uint gStart, uint gEnd, uint lane, uint fm, uint fn)
{
    constexpr uint GRP = SUBS * 32u;
    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (SUBS == 2u || SUBS == 4u) {
        if (gStart < gEnd) {
            uint4 w8[SUBS]; uint2 w4[SUBS];
            #pragma unroll
            for (uint s = 0u; s < SUBS; ++s) {
                if constexpr (BITS == 8u) w8[s] = wRowTile[gStart].qs[s][lane];
                else w4[s] = wRowTile[gStart].qs[s][lane];
            }
            half2 sb0 = wRowTile[gStart].sb[fm], sb1 = wRowTile[gStart].sb[fm + 8u];
            _Pragma("clang loop unroll(disable)")
            for (uint g = gStart; g < gEnd; ++g) {
                uint4 nw8[SUBS]; uint2 nw4[SUBS];
                half2 nsb0 = sb0, nsb1 = sb1;
                if ((g + 1u) < gEnd) {
                    #pragma unroll
                    for (uint s = 0u; s < SUBS; ++s) {
                        if constexpr (BITS == 8u) nw8[s] = wRowTile[g + 1u].qs[s][lane];
                        else nw4[s] = wRowTile[g + 1u].qs[s][lane];
                    }
                    nsb0 = wRowTile[g + 1u].sb[fm]; nsb1 = wRowTile[g + 1u].sb[fm + 8u];
                }
                float dot0 = 0.0f, dot1 = 0.0f, xSum = 0.0f;
                device const float* xf = xRow + size_t(g) * GRP + fn;
                #pragma unroll
                for (uint s = 0u; s < SUBS; ++s) {
                    qw_moe_w4a16_accum_sub<BITS, SUBS>(w8[s], w4[s], xf + (s << 5u), dot0, dot1, xSum);
                }
                qw_moe_w4a16_fold_sb<BITS>(dot0, dot1, xSum, sb0, sb1, acc0, acc1);
                #pragma unroll
                for (uint s = 0u; s < SUBS; ++s) { w8[s] = nw8[s]; w4[s] = nw4[s]; }
                sb0 = nsb0; sb1 = nsb1;
            }
        }
    } else {
        _Pragma("clang loop unroll(disable)")
        for (uint g = gStart; g < gEnd; ++g) {
            float dot0 = 0.0f, dot1 = 0.0f, xSum = 0.0f;
            const size_t gOff = size_t(g) * GRP + fn;
            #pragma unroll
            for (uint sub = 0u; sub < SUBS; ++sub) {
                uint4 w8 = uint4(0u);
                uint2 w4 = uint2(0u);
                if constexpr (BITS == 8u) w8 = wRowTile[g].qs[sub][lane];
                else w4 = wRowTile[g].qs[sub][lane];
                qw_moe_w4a16_accum_sub<BITS, SUBS>(w8, w4, xRow + gOff + (sub << 5u), dot0, dot1, xSum);
            }
            qw_moe_w4a16_fold_sb<BITS>(dot0, dot1, xSum, wRowTile[g].sb[fm], wRowTile[g].sb[fm + 8u], acc0, acc1);
        }
    }
    acc0 += simd_shuffle_xor(acc0, ushort(1));
    acc0 += simd_shuffle_xor(acc0, ushort(8));
    acc1 += simd_shuffle_xor(acc1, ushort(1));
    acc1 += simd_shuffle_xor(acc1, ushort(8));
    return float2(acc0, acc1);
}

template <uint BITS, uint SUBS>
METAL_FUNC float4 qw_moe_w4a16_tile16_dot_slice2(
    device const Tile16_IntNAX<BITS, SUBS>* wRowTile,
    device const float* xRowA, device const float* xRowB,
    uint gStart, uint gEnd, uint lane, uint fm, uint fn)
{
    constexpr uint GRP = SUBS * 32u;
    float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
    auto accumPair = [&](uint4 w8, uint2 w4, device const float* xfA, device const float* xfB,
                         thread float& d0A, thread float& d1A, thread float& sA,
                         thread float& d0B, thread float& d1B, thread float& sB) {
        qw_moe_w4a16_accum_sub<BITS, SUBS>(w8, w4, xfA, d0A, d1A, sA);
        qw_moe_w4a16_accum_sub<BITS, SUBS>(w8, w4, xfB, d0B, d1B, sB);
    };
    if constexpr (BITS == 4u && (SUBS == 2u || SUBS == 4u)) {
        if (gStart < gEnd) {
            uint2 w4[SUBS];
            #pragma unroll
            for (uint s = 0u; s < SUBS; ++s) w4[s] = wRowTile[gStart].qs[s][lane];
            half2 sb0 = wRowTile[gStart].sb[fm], sb1 = wRowTile[gStart].sb[fm + 8u];
            _Pragma("clang loop unroll(disable)")
            for (uint g = gStart; g < gEnd; ++g) {
                uint2 nw4[SUBS]; half2 nsb0 = sb0, nsb1 = sb1;
                if ((g + 1u) < gEnd) {
                    #pragma unroll
                    for (uint s = 0u; s < SUBS; ++s) nw4[s] = wRowTile[g + 1u].qs[s][lane];
                    nsb0 = wRowTile[g + 1u].sb[fm]; nsb1 = wRowTile[g + 1u].sb[fm + 8u];
                }
                float d0A = 0.0f, d1A = 0.0f, sA = 0.0f, d0B = 0.0f, d1B = 0.0f, sB = 0.0f;
                const size_t gOff = size_t(g) * GRP + fn;
                #pragma unroll
                for (uint s = 0u; s < SUBS; ++s) {
                    accumPair(uint4(0u), w4[s], xRowA + gOff + (s << 5u), xRowB + gOff + (s << 5u), d0A, d1A, sA, d0B, d1B, sB);
                }
                qw_moe_w4a16_fold_sb<BITS>(d0A, d1A, sA, sb0, sb1, a0, a1);
                qw_moe_w4a16_fold_sb<BITS>(d0B, d1B, sB, sb0, sb1, b0, b1);
                #pragma unroll
                for (uint s = 0u; s < SUBS; ++s) w4[s] = nw4[s];
                sb0 = nsb0; sb1 = nsb1;
            }
        }
    } else {
        _Pragma("clang loop unroll(disable)")
        for (uint g = gStart; g < gEnd; ++g) {
            float d0A = 0.0f, d1A = 0.0f, sA = 0.0f, d0B = 0.0f, d1B = 0.0f, sB = 0.0f;
            const size_t gOff = size_t(g) * GRP + fn;
            #pragma unroll
            for (uint s = 0u; s < SUBS; ++s) {
                uint4 w8 = uint4(0u); uint2 w4 = uint2(0u);
                if constexpr (BITS == 8u) w8 = wRowTile[g].qs[s][lane]; else w4 = wRowTile[g].qs[s][lane];
                accumPair(w8, w4, xRowA + gOff + (s << 5u), xRowB + gOff + (s << 5u), d0A, d1A, sA, d0B, d1B, sB);
            }
            const half2 sb0 = wRowTile[g].sb[fm], sb1 = wRowTile[g].sb[fm + 8u];
            qw_moe_w4a16_fold_sb<BITS>(d0A, d1A, sA, sb0, sb1, a0, a1);
            qw_moe_w4a16_fold_sb<BITS>(d0B, d1B, sB, sb0, sb1, b0, b1);
        }
    }
    a0 += simd_shuffle_xor(a0, ushort(1)); a0 += simd_shuffle_xor(a0, ushort(8));
    a1 += simd_shuffle_xor(a1, ushort(1)); a1 += simd_shuffle_xor(a1, ushort(8));
    b0 += simd_shuffle_xor(b0, ushort(1)); b0 += simd_shuffle_xor(b0, ushort(8));
    b1 += simd_shuffle_xor(b1, ushort(1)); b1 += simd_shuffle_xor(b1, ushort(8));
    return float4(a0, a1, b0, b1);
}

template <uint BITS, uint SUBS>
METAL_FUNC float4 qw_moe_w4a16_tile16_swiglu_slice(
    device const Tile16_IntNAX<BITS, SUBS>* wG,
    device const Tile16_IntNAX<BITS, SUBS>* wU,
    device const float* xRow,
    uint gStart, uint gEnd, uint lane, uint fm, uint fn)
{
    constexpr uint GRP = SUBS * 32u;
    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    if constexpr (BITS == 4u && (SUBS == 2u || SUBS == 4u)) {
        if (gStart < gEnd) {
            uint2 wg[SUBS], wu[SUBS];
            #pragma unroll
            for (uint s = 0u; s < SUBS; ++s) { wg[s] = wG[gStart].qs[s][lane]; wu[s] = wU[gStart].qs[s][lane]; }
            half2 sbg0 = wG[gStart].sb[fm], sbg1 = wG[gStart].sb[fm + 8u];
            half2 sbu0 = wU[gStart].sb[fm], sbu1 = wU[gStart].sb[fm + 8u];
            _Pragma("clang loop unroll(disable)")
            for (uint g = gStart; g < gEnd; ++g) {
                uint2 nwg[SUBS], nwu[SUBS];
                half2 nsbg0 = sbg0, nsbg1 = sbg1, nsbu0 = sbu0, nsbu1 = sbu1;
                if ((g + 1u) < gEnd) {
                    #pragma unroll
                    for (uint s = 0u; s < SUBS; ++s) { nwg[s] = wG[g + 1u].qs[s][lane]; nwu[s] = wU[g + 1u].qs[s][lane]; }
                    nsbg0 = wG[g + 1u].sb[fm]; nsbg1 = wG[g + 1u].sb[fm + 8u];
                    nsbu0 = wU[g + 1u].sb[fm]; nsbu1 = wU[g + 1u].sb[fm + 8u];
                }
                float gd0 = 0.0f, gd1 = 0.0f, ud0 = 0.0f, ud1 = 0.0f, xSum = 0.0f;
                const size_t gOff = size_t(g) * GRP + fn;
                #pragma unroll
                for (uint sub = 0u; sub < SUBS; ++sub) {
                    device const float* xf = xRow + gOff + (sub << 5u);
                    const float4 xLo = *(device const float4*)(xf);
                    const float4 xHi = *(device const float4*)(xf + 16u);
                    xSum += (xLo.x + xLo.y) + (xLo.z + xLo.w) + (xHi.x + xHi.y) + (xHi.z + xHi.w);
                    gd0 += dot(float4(as_type<uchar4>(wg[sub].x & 0x0F0F0F0Fu)), xLo)
                         + dot(float4(as_type<uchar4>((wg[sub].x >> 4u) & 0x0F0F0F0Fu)), xHi);
                    gd1 += dot(float4(as_type<uchar4>(wg[sub].y & 0x0F0F0F0Fu)), xLo)
                         + dot(float4(as_type<uchar4>((wg[sub].y >> 4u) & 0x0F0F0F0Fu)), xHi);
                    ud0 += dot(float4(as_type<uchar4>(wu[sub].x & 0x0F0F0F0Fu)), xLo)
                         + dot(float4(as_type<uchar4>((wu[sub].x >> 4u) & 0x0F0F0F0Fu)), xHi);
                    ud1 += dot(float4(as_type<uchar4>(wu[sub].y & 0x0F0F0F0Fu)), xLo)
                         + dot(float4(as_type<uchar4>((wu[sub].y >> 4u) & 0x0F0F0F0Fu)), xHi);
                }
                qw_moe_w4a16_fold_sb<BITS>(gd0, gd1, xSum, sbg0, sbg1, ga0, ga1);
                qw_moe_w4a16_fold_sb<BITS>(ud0, ud1, xSum, sbu0, sbu1, ua0, ua1);
                #pragma unroll
                for (uint s = 0u; s < SUBS; ++s) { wg[s] = nwg[s]; wu[s] = nwu[s]; }
                sbg0 = nsbg0; sbg1 = nsbg1; sbu0 = nsbu0; sbu1 = nsbu1;
            }
        }
    } else {
    _Pragma("clang loop unroll(disable)")
    for (uint g = gStart; g < gEnd; ++g) {
        float gd0 = 0.0f, gd1 = 0.0f, ud0 = 0.0f, ud1 = 0.0f, xSum = 0.0f;
        const size_t gOff = size_t(g) * GRP + fn;
        #pragma unroll
        for (uint sub = 0u; sub < SUBS; ++sub) {
            device const float* xf = xRow + gOff + (sub << 5u);
            const float4 xLo = *(device const float4*)(xf);
            const float4 xHi = *(device const float4*)(xf + 16u);
            xSum += (xLo.x + xLo.y) + (xLo.z + xLo.w) + (xHi.x + xHi.y) + (xHi.z + xHi.w);
            if constexpr (BITS == 8u) {
                const uint4 wg = wG[g].qs[sub][lane], wu = wU[g].qs[sub][lane];
                gd0 += dot(float4(as_type<char4>(wg.x)), xLo) + dot(float4(as_type<char4>(wg.z)), xHi);
                gd1 += dot(float4(as_type<char4>(wg.y)), xLo) + dot(float4(as_type<char4>(wg.w)), xHi);
                ud0 += dot(float4(as_type<char4>(wu.x)), xLo) + dot(float4(as_type<char4>(wu.z)), xHi);
                ud1 += dot(float4(as_type<char4>(wu.y)), xLo) + dot(float4(as_type<char4>(wu.w)), xHi);
            } else {
                const uint2 wg = wG[g].qs[sub][lane], wu = wU[g].qs[sub][lane];
                gd0 += dot(float4(as_type<uchar4>(wg.x & 0x0F0F0F0Fu)), xLo)
                     + dot(float4(as_type<uchar4>((wg.x >> 4u) & 0x0F0F0F0Fu)), xHi);
                gd1 += dot(float4(as_type<uchar4>(wg.y & 0x0F0F0F0Fu)), xLo)
                     + dot(float4(as_type<uchar4>((wg.y >> 4u) & 0x0F0F0F0Fu)), xHi);
                ud0 += dot(float4(as_type<uchar4>(wu.x & 0x0F0F0F0Fu)), xLo)
                     + dot(float4(as_type<uchar4>((wu.x >> 4u) & 0x0F0F0F0Fu)), xHi);
                ud1 += dot(float4(as_type<uchar4>(wu.y & 0x0F0F0F0Fu)), xLo)
                     + dot(float4(as_type<uchar4>((wu.y >> 4u) & 0x0F0F0F0Fu)), xHi);
            }
        }
        qw_moe_w4a16_fold_sb<BITS>(gd0, gd1, xSum, wG[g].sb[fm], wG[g].sb[fm + 8u], ga0, ga1);
        qw_moe_w4a16_fold_sb<BITS>(ud0, ud1, xSum, wU[g].sb[fm], wU[g].sb[fm + 8u], ua0, ua1);
    }
    }
    ga0 += simd_shuffle_xor(ga0, ushort(1)); ga0 += simd_shuffle_xor(ga0, ushort(8));
    ga1 += simd_shuffle_xor(ga1, ushort(1)); ga1 += simd_shuffle_xor(ga1, ushort(8));
    ua0 += simd_shuffle_xor(ua0, ushort(1)); ua0 += simd_shuffle_xor(ua0, ushort(8));
    ua1 += simd_shuffle_xor(ua1, ushort(1)); ua1 += simd_shuffle_xor(ua1, ushort(8));
    return float4(ga0, ga1, ua0, ua1);
}

template <uint BITS, uint SUBS>
METAL_FUNC void qw_moe_w4a16_swiglu_epilogue(
    device const Tile16_IntNAX<BITS, SUBS>* wExp,
    device const float* xRow,
    device float* outRow,
    uint c0, uint I, uint Kg, uint sgi, uint lane, uint fm, uint fn,
    bool doFwht, float2 softcaps,
    threadgroup float* tgPart,
    threadgroup float* tgAct)
{
    const uint tilePair = sgi >> 2u;
    const uint kSplit = sgi & 3u;
    const bool validTile = (c0 + tilePair * 16u) < I;
    float4 gu = float4(0.0f);
    if (validTile) {
        device const Tile16_IntNAX<BITS, SUBS>* wG = wExp + size_t((c0 >> 4u) + tilePair) * Kg;
        device const Tile16_IntNAX<BITS, SUBS>* wU = wExp + size_t(((c0 + I) >> 4u) + tilePair) * Kg;
        const uint gStart = (Kg * kSplit) >> 2u;
        const uint gEnd = (Kg * (kSplit + 1u)) >> 2u;
        gu = qw_moe_w4a16_tile16_swiglu_slice<BITS, SUBS>(wG, wU, xRow, gStart, gEnd, lane, fm, fn);
    }
    if (fn == 0u) {
        const uint colOff = tilePair * 16u + fm;
        tgPart[kSplit * 32u + colOff] = gu.x;
        tgPart[kSplit * 32u + colOff + 8u] = gu.y;
        tgPart[128u + kSplit * 32u + colOff] = gu.z;
        tgPart[128u + kSplit * 32u + colOff + 8u] = gu.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (doFwht) {
        if (kSplit == 0u && fn == 0u) {
            const uint colOff = tilePair * 16u + fm;
            const uint col0 = c0 + colOff;
            const uint col1 = col0 + 8u;
            const float g0 = tgPart[colOff] + tgPart[32u + colOff] + tgPart[64u + colOff] + tgPart[96u + colOff];
            const float u0 = tgPart[128u + colOff] + tgPart[160u + colOff] + tgPart[192u + colOff] + tgPart[224u + colOff];
            const float g1 = tgPart[colOff + 8u] + tgPart[32u + colOff + 8u] + tgPart[64u + colOff + 8u] + tgPart[96u + colOff + 8u];
            const float u1 = tgPart[128u + colOff + 8u] + tgPart[160u + colOff + 8u] + tgPart[192u + colOff + 8u] + tgPart[224u + colOff + 8u];
            tgAct[colOff] = (col0 < I) ? (QW_HAS_SOFTCAP ? qwg_moe_softcap_swiglu_val(g0, u0, softcaps) : qwg_swiglu_mul(g0, u0)) : 0.0f;
            tgAct[colOff + 8u] = (col1 < I) ? (QW_HAS_SOFTCAP ? qwg_moe_softcap_swiglu_val(g1, u1, softcaps) : qwg_swiglu_mul(g1, u1)) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            const float rot = qwg_fwht32_lane_always_f32(tgAct[lane], lane);
            if (c0 + lane < I) outRow[c0 + lane] = rot;
        }
    } else if (kSplit == 0u && fn == 0u && validTile) {
        const uint colOff = tilePair * 16u + fm;
        const uint col0 = c0 + colOff;
        const uint col1 = col0 + 8u;
        const float g0 = tgPart[colOff] + tgPart[32u + colOff] + tgPart[64u + colOff] + tgPart[96u + colOff];
        const float u0 = tgPart[128u + colOff] + tgPart[160u + colOff] + tgPart[192u + colOff] + tgPart[224u + colOff];
        const float g1 = tgPart[colOff + 8u] + tgPart[32u + colOff + 8u] + tgPart[64u + colOff + 8u] + tgPart[96u + colOff + 8u];
        const float u1 = tgPart[128u + colOff + 8u] + tgPart[160u + colOff + 8u] + tgPart[192u + colOff + 8u] + tgPart[224u + colOff + 8u];
        if (col0 < I) outRow[col0] = QW_HAS_SOFTCAP ? qwg_moe_softcap_swiglu_val(g0, u0, softcaps) : qwg_swiglu_mul(g0, u0);
        if (col1 < I) outRow[col1] = QW_HAS_SOFTCAP ? qwg_moe_softcap_swiglu_val(g1, u1, softcaps) : qwg_swiglu_mul(g1, u1);
    }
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
    uint2 tg, uint sgi, uint lane,
    threadgroup float* tgPart,
    threadgroup float* tgAct)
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

    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const bool doFwht = (p.flags & 1u) != 0u;
    const bool sortedOut = (p.flags & 2u) != 0u;
    const float2 softcaps = QW_HAS_SOFTCAP ? float2(p.gateCap, p.upCap) : float2(0.0f);

    for (uint bi = 0u; bi < uint(cnt); ++bi) {
        const uint idx = uint(off) + bi;
        const uint tok = uint(sortedTok[idx]);
        const uint pairSlot = sortedOut ? idx : uint(sortedPairIdx[idx]);
        qw_moe_w4a16_swiglu_epilogue<BITS, SUBS>(
            wExp, x + size_t(tok) * p.K, actOut + size_t(pairSlot) * I,
            c0, I, Kg, sgi, lane, fm, fn, doFwht, softcaps, tgPart, tgAct);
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
    uint2 tg, uint sgi, uint lane,
    threadgroup float* tgPart)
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

    // All 8 SGs active: 2 output tiles (16 rows each) x 4-way contiguous K-split.
    const uint tileIdx = sgi >> 2u;
    const uint kSplit = sgi & 3u;
    const uint gStart = (Kg * kSplit) >> 2u;
    const uint gEnd = (Kg * (kSplit + 1u)) >> 2u;
    const bool validTile = (n0 + tileIdx * 16u) < p.N;
    const uint rowTile = (n0 >> 4u) + tileIdx;
    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const bool sortedOut = (p.flags & 2u) != 0u;

    auto reduceOut = [&](float2 acc, uint pairSlot) {
        if (fn == 0u) {
            const uint colOff = tileIdx * 16u + fm;
            tgPart[kSplit * 32u + colOff] = acc.x;
            tgPart[kSplit * 32u + colOff + 8u] = acc.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kSplit == 0u && fn == 0u && validTile) {
            const uint colOff = tileIdx * 16u + fm;
            const uint col0 = n0 + colOff;
            const float v0 = tgPart[colOff] + tgPart[32u + colOff] + tgPart[64u + colOff] + tgPart[96u + colOff];
            const float v1 = tgPart[colOff + 8u] + tgPart[32u + colOff + 8u] + tgPart[64u + colOff + 8u] + tgPart[96u + colOff + 8u];
            if (col0 < p.N) dnSlotOut[size_t(pairSlot) * p.N + col0] = v0;
            if (col0 + 8u < p.N) dnSlotOut[size_t(pairSlot) * p.N + col0 + 8u] = v1;
        }
    };
    for (uint bi = 0u; bi < uint(cnt); ) {
        const uint idxA = uint(off) + bi;
        const uint slotA = sortedOut ? idxA : uint(sortedPairIdx[idxA]);
        if (bi + 1u < uint(cnt)) {
            const uint idxB = idxA + 1u;
            const uint slotB = sortedOut ? idxB : uint(sortedPairIdx[idxB]);
            float4 accAB = float4(0.0f);
            if (validTile) {
                accAB = qw_moe_w4a16_tile16_dot_slice2<BITS, SUBS>(
                    wExp + size_t(rowTile) * Kg, x + size_t(slotA) * p.K, x + size_t(slotB) * p.K,
                    gStart, gEnd, lane, fm, fn);
            }
            reduceOut(accAB.xy, slotA);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            reduceOut(accAB.zw, slotB);
            bi += 2u;
        } else {
            float2 acc = float2(0.0f);
            if (validTile) {
                acc = qw_moe_w4a16_tile16_dot_slice<BITS, SUBS>(
                    wExp + size_t(rowTile) * Kg, x + size_t(slotA) * p.K, gStart, gEnd, lane, fm, fn);
            }
            reduceOut(acc, slotA);
            bi += 1u;
        }
        if (bi < uint(cnt)) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint BITS, uint SUBS>
METAL_FUNC void qw_moe_gateup_w4a8_r1_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const float* x,
    device const int* ids,
    device float* out,
    uint N, uint K, uint E,
    device const Tile16_IntNAX<BITS, SUBS>* coldW,
    float2 softcaps,
    uint3 tg, uint sgi, uint lane, uint tptgX,
    threadgroup float* tgPart,
    threadgroup float* tgAct)
{
    const bool fuseSiluFwht = (E & 0x80000000u) != 0u;
    const uint residentE = (E >> 16u) & 0x7FFFu;
    const uint realE = E & 0x3FFu;
    const bool skipCold = (E & 0x4000u) != 0u;
    const bool onlyCold = (E & 0x8000u) != 0u;
    const uint k = tg.y, t = tg.z;
    const int rawExpSigned = ids[t * realE + k];
    if (rawExpSigned < 0) return;
    const uint rawExpUnsigned = uint(rawExpSigned);
    const uint rawExpert = rawExpUnsigned & 0xFFFFu;
    const uint gIdx = (rawExpUnsigned >> 16u) & 0x7Fu;
    const uint gStride = (rawExpUnsigned >> 23u) & 0x7Fu;
    const size_t xRow0 = (gStride > 0u) ? (size_t(t) * gStride + gIdx) : size_t(t);
    const bool isCold = (residentE > 0u) && (rawExpert >= residentE);
    if ((skipCold && isCold) || (onlyCold && !isCold)) return;

    const uint expert = isCold ? (rawExpert - residentE) : rawExpert;
    const uint Kg = K / (SUBS * 32u);
    const size_t expTiles = size_t(N >> 4u) * Kg;
    device const Tile16_IntNAX<BITS, SUBS>* wExp = (isCold ? coldW : W) + size_t(expert) * expTiles;
    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;

    if (fuseSiluFwht) {
        const uint I = N >> 1u;
        const uint c0 = tg.x * 32u;
        if (c0 >= I) return;
        if (tptgX >= 256u) {
            // T == 1: 8 SGs (256 threads), 2 row-tiles x 4-way contiguous K-split, fused gate+up.
            qw_moe_w4a16_swiglu_epilogue<BITS, SUBS>(
                wExp, x + xRow0 * K, out + size_t(t * realE + k) * I,
                c0, I, Kg, sgi, lane, fm, fn, QW_SWIGLU_ROTATE_OUT, softcaps, tgPart, tgAct);
        } else {
            // T > 1: 4 SGs (128 threads), 2 row-tiles x (gate, up), zero K-split, 1 barrier.
            const uint tilePair = sgi >> 1u;
            const uint isUp = sgi & 1u;
            const bool validTile = (c0 + tilePair * 16u) < I;
            const uint wTileIdx = ((c0 + (isUp != 0u ? I : 0u)) >> 4u) + tilePair;
            float2 acc = float2(0.0f);
            if (validTile) {
                acc = qw_moe_w4a16_tile16_dot_slice<BITS, SUBS>(
                    wExp + size_t(wTileIdx) * Kg, x + xRow0 * K, 0u, Kg, lane, fm, fn);
            }
            if (fn == 0u) {
                threadgroup float* tgDst = (isUp != 0u) ? tgAct : tgPart;
                const uint colOff = tilePair * 16u + fm;
                tgDst[colOff] = acc.x;
                tgDst[colOff + 8u] = acc.y;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgi == 0u) {
                const uint col = c0 + lane;
                const float gVal = (col < I) ? tgPart[lane] : 0.0f;
                const float uVal = (col < I) ? tgAct[lane] : 0.0f;
                const float act = (col < I)
                    ? (QW_HAS_SOFTCAP ? qwg_moe_softcap_swiglu_val(gVal, uVal, softcaps) : qwg_swiglu_mul(gVal, uVal))
                    : 0.0f;
                const float v = QW_SWIGLU_ROTATE_OUT ? qwg_fwht32_lane_always_f32(act, lane) : act;
                if (col < I) out[size_t(t * realE + k) * I + col] = v;
            }
        }
    } else {
        const uint n0 = tg.x * 16u;
        if (n0 >= N) return;
        const uint gStart = (Kg * sgi) >> 2u;
        const uint gEnd = (Kg * (sgi + 1u)) >> 2u;
        const float2 acc = qw_moe_w4a16_tile16_dot_slice<BITS, SUBS>(
            wExp + size_t(n0 >> 4u) * Kg, x + xRow0 * K, gStart, gEnd, lane, fm, fn);
        if (fn == 0u) {
            tgPart[sgi * 16u + fm] = acc.x;
            tgPart[sgi * 16u + fm + 8u] = acc.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u && fn == 0u) {
            const float v0 = tgPart[fm] + tgPart[16u + fm] + tgPart[32u + fm] + tgPart[48u + fm];
            const float v1 = tgPart[fm + 8u] + tgPart[16u + fm + 8u] + tgPart[32u + fm + 8u] + tgPart[48u + fm + 8u];
            device float* dst = out + size_t(t * realE + k) * N;
            if (n0 + fm < N) dst[n0 + fm] = v0;
            if (n0 + fm + 8u < N) dst[n0 + fm + 8u] = v1;
        }
    }
}

template <uint BITS, uint SUBS>
METAL_FUNC void qw_moe_w4a16_tile16_group_acc(
    device const Tile16_IntNAX<BITS, SUBS>* wTile,
    device const float* xfBase,
    uint lane, uint fm,
    thread float& acc0, thread float& acc1)
{
    float dot0 = 0.0f, dot1 = 0.0f, xSum = 0.0f;
    #pragma unroll
    for (uint sub = 0u; sub < SUBS; ++sub) {
        uint4 w8 = uint4(0u);
        uint2 w4 = uint2(0u);
        if constexpr (BITS == 8u) w8 = wTile->qs[sub][lane];
        else w4 = wTile->qs[sub][lane];
        qw_moe_w4a16_accum_sub<BITS, SUBS>(w8, w4, xfBase + (sub << 5u), dot0, dot1, xSum);
    }
    qw_moe_w4a16_fold_sb<BITS>(dot0, dot1, xSum, wTile->sb[fm], wTile->sb[fm + 8u], acc0, acc1);
}

template <uint BITS, uint SUBS>
METAL_FUNC void qw_moe_down_shared_combine_w4a8_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const float* x,
    device const float* weights,
    device const float* shared,
    device const float* gate,
    device float* out,
    uint N, uint K, uint E,
    device const int* ids,
    device half* out16,
    uint combineFlags,
    device const Tile16_IntNAX<BITS, SUBS>* coldW,
    uint2 tg, uint sgi, uint lane,
    threadgroup float* tgSum)
{
    const uint n0 = tg.x * 16u;
    if (n0 >= N) return;
    const uint t = tg.y;
    const uint routes = E & 0xFFu;
    const uint residentE = (E >> 16u) & 0x3FFFu;
    const uint filterMode = E >> 30u;
    const bool writeOut16 = (combineFlags & 1u) != 0u;
    const bool routeOutput = (combineFlags & 2u) != 0u;
    const bool skipShared = (combineFlags & 4u) != 0u;
    const bool tokenIndexedX = (combineFlags & 8u) != 0u;
    const bool outBF16 = (combineFlags & 16u) != 0u;

    constexpr uint GRP = SUBS * 32u;
    const uint Kg = K / GRP;
    const size_t expTiles = size_t(N >> 4u) * Kg;
    const uint tileIdx = n0 >> 4u;
    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;

    float acc0 = 0.0f, acc1 = 0.0f;
    if (routes >= 4u) {
        // Hoist route weight `wk` outside the K-group loop and reuse the prefetched G64/G128 dot helper.
        for (uint r = sgi; r < routes; r += 4u) {
            const int rawExpSigned = ids[t * routes + r];
            if (rawExpSigned < 0) continue;
            const uint rawExpert = uint(rawExpSigned) & 0xFFFFu;
            const bool isCold = (residentE > 0u) && (rawExpert >= residentE);
            if ((filterMode == 1u && isCold) || (filterMode == 2u && !isCold)) continue;
            const float wk = routeOutput ? 1.0f : weights[t * routes + r];
            if (wk == 0.0f) continue;

            const uint expert = isCold ? (rawExpert - residentE) : rawExpert;
            device const Tile16_IntNAX<BITS, SUBS>* wRow =
                (isCold ? coldW : W) + size_t(expert) * expTiles + size_t(tileIdx) * Kg;
            device const float* xRow = x + size_t(tokenIndexedX ? t : (t * routes + r)) * K + fn;
            float r0 = 0.0f, r1 = 0.0f;
            if constexpr (SUBS == 2u || SUBS == 4u) {
                uint4 w8[SUBS]; uint2 w4[SUBS];
                #pragma unroll
                for (uint s = 0u; s < SUBS; ++s) {
                    if constexpr (BITS == 8u) w8[s] = wRow[0].qs[s][lane];
                    else w4[s] = wRow[0].qs[s][lane];
                }
                half2 sb0 = wRow[0].sb[fm], sb1 = wRow[0].sb[fm + 8u];
                _Pragma("clang loop unroll(disable)")
                for (uint g = 0u; g < Kg; ++g) {
                    uint4 nw8[SUBS]; uint2 nw4[SUBS];
                    half2 nsb0 = sb0, nsb1 = sb1;
                    if ((g + 1u) < Kg) {
                        #pragma unroll
                        for (uint s = 0u; s < SUBS; ++s) {
                            if constexpr (BITS == 8u) nw8[s] = wRow[g + 1u].qs[s][lane];
                            else nw4[s] = wRow[g + 1u].qs[s][lane];
                        }
                        nsb0 = wRow[g + 1u].sb[fm]; nsb1 = wRow[g + 1u].sb[fm + 8u];
                    }
                    float dot0 = 0.0f, dot1 = 0.0f, xSum = 0.0f;
                    device const float* xf = xRow + size_t(g) * GRP;
                    #pragma unroll
                    for (uint s = 0u; s < SUBS; ++s) {
                        qw_moe_w4a16_accum_sub<BITS, SUBS>(w8[s], w4[s], xf + (s << 5u), dot0, dot1, xSum);
                    }
                    qw_moe_w4a16_fold_sb<BITS>(dot0, dot1, xSum, sb0, sb1, r0, r1);
                    #pragma unroll
                    for (uint s = 0u; s < SUBS; ++s) { w8[s] = nw8[s]; w4[s] = nw4[s]; }
                    sb0 = nsb0; sb1 = nsb1;
                }
            } else {
                _Pragma("clang loop unroll(disable)")
                for (uint g = 0u; g < Kg; ++g) {
                    qw_moe_w4a16_tile16_group_acc<BITS, SUBS>(wRow + g, xRow + size_t(g) * GRP, lane, fm, r0, r1);
                }
            }
            acc0 = fma(wk, r0, acc0);
            acc1 = fma(wk, r1, acc1);
        }
    } else {
        const uint totalWork = routes * Kg;
        for (uint work = sgi; work < totalWork; work += 4u) {
            const uint r = work / Kg;
            const uint g = work - r * Kg;
            const int rawExpSigned = ids[t * routes + r];
            if (rawExpSigned < 0) continue;
            const uint rawExpert = uint(rawExpSigned) & 0xFFFFu;
            const bool isCold = (residentE > 0u) && (rawExpert >= residentE);
            if ((filterMode == 1u && isCold) || (filterMode == 2u && !isCold)) continue;
            const float wk = routeOutput ? 1.0f : weights[t * routes + r];
            if (wk == 0.0f) continue;

            const uint expert = isCold ? (rawExpert - residentE) : rawExpert;
            device const Tile16_IntNAX<BITS, SUBS>* wTile =
                (isCold ? coldW : W) + size_t(expert) * expTiles + size_t(tileIdx) * Kg + g;
            device const float* xfBase = x + size_t(tokenIndexedX ? t : (t * routes + r)) * K + size_t(g) * GRP + fn;
            float r0 = 0.0f, r1 = 0.0f;
            qw_moe_w4a16_tile16_group_acc<BITS, SUBS>(wTile, xfBase, lane, fm, r0, r1);
            acc0 = fma(wk, r0, acc0);
            acc1 = fma(wk, r1, acc1);
        }
    }
    acc0 += simd_shuffle_xor(acc0, ushort(1));
    acc0 += simd_shuffle_xor(acc0, ushort(8));
    acc1 += simd_shuffle_xor(acc1, ushort(1));
    acc1 += simd_shuffle_xor(acc1, ushort(8));
    if (fn == 0u) {
        tgSum[sgi * 16u + fm] = acc0;
        tgSum[sgi * 16u + fm + 8u] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u && fn == 0u) {
        const float gVal = skipShared ? 0.0f : gate[t];
        const uint cols[2] = {n0 + fm, n0 + fm + 8u};
        const uint offs[2] = {fm, fm + 8u};
        for (uint i = 0u; i < 2u; ++i) {
            const uint col = cols[i];
            if (col >= N) continue;
            const uint o = offs[i];
            float val = tgSum[o] + tgSum[16u + o] + tgSum[32u + o] + tgSum[48u + o];
            if (!skipShared) {
#pragma clang fp contract(off)
                val = val + (gVal * shared[size_t(t) * N + col]);
            }
            const size_t idx = size_t(t) * N + col;
            out[idx] = val;
            if (writeOut16) {
                if (outBF16) ((device bfloat*)out16)[idx] = qwg_moe_f32_to_bf16(val);
                else out16[idx] = half(val);
            }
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
        uint2 tg [[threadgroup_position_in_grid]], uint sgi [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                        \
    {                                                                                   \
        threadgroup float tgPart[256];                                                  \
        threadgroup float tgAct[32];                                                    \
        qw_moe_compact_w4a8_gateup_impl<BITS, SUBS>(                                    \
            W, x, expertOff, activeExperts, activeArgs, sortedTok, sortedPairIdx,       \
            actOut, coldW, p, tg, sgi, lane, tgPart, tgAct);                            \
    }                                                                                   \
    kernel void qwg_moe_compact_##PREFIX##_##TAG##_down_f32(                            \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                        \
        device const float* x [[buffer(1)]], device const int32_t* expertOff [[buffer(2)]], \
        device const int32_t* activeExperts [[buffer(3)]], device const uint* activeArgs [[buffer(4)]], \
        device const int32_t* sortedPairIdx [[buffer(5)]], device float* dnSlotOut [[buffer(6)]], \
        device const Tile16_IntNAX<BITS, SUBS>* coldW [[buffer(7)]],                    \
        constant QWMoECompactW4A8Params& p [[buffer(8)]],                               \
        uint2 tg [[threadgroup_position_in_grid]], uint sgi [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                        \
    {                                                                                   \
        threadgroup float tgPart[128];                                                  \
        qw_moe_compact_w4a8_down_impl<BITS, SUBS>(                                      \
            W, x, expertOff, activeExperts, activeArgs, sortedPairIdx,                  \
            dnSlotOut, coldW, p, tg, sgi, lane, tgPart);                                \
    }                                                                                   \
    kernel void qwg_moe_gateup_##PREFIX##_##TAG##_f32_r1(                               \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                        \
        device const float* x [[buffer(1)]], device const int* ids [[buffer(2)]],       \
        device float* out [[buffer(3)]], constant uint& N [[buffer(4)]],                \
        constant uint& K [[buffer(5)]], constant uint& E [[buffer(6)]],                 \
        device const Tile16_IntNAX<BITS, SUBS>* coldW [[buffer(7)]],                    \
        constant float2& softcaps [[buffer(8), function_constant(QW_FC_HAS_SOFTCAP)]],  \
        uint3 tg [[threadgroup_position_in_grid]], uint sgi [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]], uint3 tptg [[threads_per_threadgroup]])       \
    {                                                                                   \
        threadgroup float tgPart[256];                                                  \
        threadgroup float tgAct[32];                                                    \
        qw_moe_gateup_w4a8_r1_impl<BITS, SUBS>(                                         \
            W, x, ids, out, N, K, E, coldW, QW_HAS_SOFTCAP ? softcaps : float2(0.0f),   \
            tg, sgi, lane, tptg.x, tgPart, tgAct);                                      \
    }                                                                                   \
    kernel void qwg_moe_down_shared_combine_##PREFIX##_##TAG##_f32(                     \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                        \
        device const float* x [[buffer(1)]], device const float* w [[buffer(2)]],       \
        device const float* shared [[buffer(3)]], device const float* gate [[buffer(4)]], \
        device float* out [[buffer(5)]], constant uint& N [[buffer(6)]],                \
        constant uint& K [[buffer(7)]], constant uint& E [[buffer(8)]],                 \
        device const int* ids [[buffer(9)]], device half* out16 [[buffer(10)]],         \
        constant uint& hasOut16 [[buffer(11)]],                                         \
        device const Tile16_IntNAX<BITS, SUBS>* coldW [[buffer(12)]],                   \
        uint2 tg [[threadgroup_position_in_grid]], uint sgi [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                        \
    {                                                                                   \
        threadgroup float tgSum[64];                                                    \
        qw_moe_down_shared_combine_w4a8_impl<BITS, SUBS>(                               \
            W, x, w, shared, gate, out, N, K, E, ids, out16, hasOut16, coldW,           \
            tg, sgi, lane, tgSum);                                                      \
    }

QW_MOE_INT_M3_SUITE(w4a8, 4u, g64,  2)
QW_MOE_INT_M3_SUITE(w4a8, 4u, g128, 4)
QW_MOE_INT_M3_SUITE(w4a8, 4u, g256, 8)
QW_MOE_INT_M3_SUITE(w8a8, 8u, g64,  2)
QW_MOE_INT_M3_SUITE(w8a8, 8u, g128, 4)
