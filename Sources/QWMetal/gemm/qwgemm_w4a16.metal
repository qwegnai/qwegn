// qwgemm_w4a16.metal — Zero-repack direct FP16/FP32-activation GEMV, SwiGLU, and head argmax on Tile16_W{4,8}A8.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_w4a8_tile16.metalh"
#include "../include/qw_weight_basis.metalh"
using namespace metal;

template <uint BITS>
static inline void qw_w4a16_fold_sb(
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

static inline void qw_w4a16_store_pair(
    device void* Y, uint m, uint yStride, uint n0, uint N, uint fm,
    float s0, float s1, constant QWW4A16Params& p)
{
    const uint epi = p.flags & 0xFFu;
    const float v0 = (epi != 0u) ? qw_w4a8_apply_epilogue(s0, epi, p.scale, p.logitScale, p.softcap) : s0;
    const float v1 = (epi != 0u) ? qw_w4a8_apply_epilogue(s1, epi, p.scale, p.logitScale, p.softcap) : s1;
    const size_t yBase = size_t(m) * yStride;
    if ((p.flags & 0x100u) != 0u) {
        device float* y32 = (device float*)Y + yBase;
        if (n0 + fm < N) y32[n0 + fm] = v0;
        if (n0 + fm + 8u < N) y32[n0 + fm + 8u] = v1;
    } else if ((p.flags & 0x400u) != 0u) {
        device bfloat* ybf = (device bfloat*)Y + yBase;
        if (n0 + fm < N) ybf[n0 + fm] = qw_w4a8_bf16(v0);
        if (n0 + fm + 8u < N) ybf[n0 + fm + 8u] = qw_w4a8_bf16(v1);
    } else {
        device half* y16 = (device half*)Y + yBase;
        if (n0 + fm < N) y16[n0 + fm] = half(v0);
        if (n0 + fm + 8u < N) y16[n0 + fm + 8u] = half(v1);
    }
}

template <uint BITS, uint SUBS, bool IN_F32>
static inline void qw_w4a16_accum_sub(
    uint4 w8, uint2 w4, device const void* xRow, size_t xOff,
    thread float& dot0, thread float& dot1, thread float& xSum)
{
    float4 xLo, xHi;
    if constexpr (IN_F32) {
        device const float* xf = (device const float*)xRow + xOff;
        xLo = *(device const float4*)(xf);
        xHi = *(device const float4*)(xf + 16u);
    } else {
        device const half* xh = (device const half*)xRow + xOff;
        xLo = float4(*(device const half4*)(xh));
        xHi = float4(*(device const half4*)(xh + 16u));
    }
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

template <uint BITS, uint SUBS, bool IN_F32>
static inline float2 qw_w4a16_tile16_dot_range(
    device const Tile16_IntNAX<BITS, SUBS>* wRowTile,
    device const void* xRow,
    uint gStart, uint gEnd, uint lane, uint fm, uint fn)
{
    constexpr uint GRP = SUBS * 32u;
    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (SUBS == 2u) {
        if (gStart < gEnd) {
            uint4 w8_0 = uint4(0u), w8_1 = uint4(0u);
            uint2 w4_0 = uint2(0u), w4_1 = uint2(0u);
            if constexpr (BITS == 8u) { w8_0 = wRowTile[gStart].qs[0][lane]; w8_1 = wRowTile[gStart].qs[1][lane]; }
            else { w4_0 = wRowTile[gStart].qs[0][lane]; w4_1 = wRowTile[gStart].qs[1][lane]; }
            half2 sb0 = wRowTile[gStart].sb[fm], sb1 = wRowTile[gStart].sb[fm + 8u];
            _Pragma("clang loop unroll(disable)")
            for (uint g = gStart; g < gEnd; ++g) {
                uint4 nw8_0 = w8_0, nw8_1 = w8_1;
                uint2 nw4_0 = w4_0, nw4_1 = w4_1;
                half2 nsb0 = sb0, nsb1 = sb1;
                if ((g + 1u) < gEnd) {
                    if constexpr (BITS == 8u) { nw8_0 = wRowTile[g + 1u].qs[0][lane]; nw8_1 = wRowTile[g + 1u].qs[1][lane]; }
                    else { nw4_0 = wRowTile[g + 1u].qs[0][lane]; nw4_1 = wRowTile[g + 1u].qs[1][lane]; }
                    nsb0 = wRowTile[g + 1u].sb[fm]; nsb1 = wRowTile[g + 1u].sb[fm + 8u];
                }
                float dot0 = 0.0f, dot1 = 0.0f, xSum = 0.0f;
                const size_t xOff = size_t(g) * GRP + fn;
                qw_w4a16_accum_sub<BITS, SUBS, IN_F32>(w8_0, w4_0, xRow, xOff, dot0, dot1, xSum);
                qw_w4a16_accum_sub<BITS, SUBS, IN_F32>(w8_1, w4_1, xRow, xOff + 32u, dot0, dot1, xSum);
                qw_w4a16_fold_sb<BITS>(dot0, dot1, xSum, sb0, sb1, acc0, acc1);
                w8_0 = nw8_0; w8_1 = nw8_1; w4_0 = nw4_0; w4_1 = nw4_1; sb0 = nsb0; sb1 = nsb1;
            }
        }
    } else {
        _Pragma("clang loop unroll(disable)")
        for (uint g = gStart; g < gEnd; ++g) {
            float dot0 = 0.0f, dot1 = 0.0f, xSum = 0.0f;
            const size_t gOff = size_t(g) * GRP + fn;
            _Pragma("clang loop unroll(disable)")
            for (uint sub = 0u; sub < SUBS; ++sub) {
                uint4 w8 = uint4(0u); uint2 w4 = uint2(0u);
                if constexpr (BITS == 8u) w8 = wRowTile[g].qs[sub][lane];
                else w4 = wRowTile[g].qs[sub][lane];
                qw_w4a16_accum_sub<BITS, SUBS, IN_F32>(w8, w4, xRow, gOff + (sub << 5u), dot0, dot1, xSum);
            }
            qw_w4a16_fold_sb<BITS>(dot0, dot1, xSum, wRowTile[g].sb[fm], wRowTile[g].sb[fm + 8u], acc0, acc1);
        }
    }
    acc0 += simd_shuffle_xor(acc0, ushort(1));
    acc0 += simd_shuffle_xor(acc0, ushort(8));
    acc1 += simd_shuffle_xor(acc1, ushort(1));
    acc1 += simd_shuffle_xor(acc1, ushort(8));
    return float2(acc0, acc1);
}

template <uint BITS, uint SUBS, bool IN_F32>
static inline float4 qw_w4a16_tile16_swiglu_range(
    device const Tile16_IntNAX<BITS, SUBS>* wG,
    device const Tile16_IntNAX<BITS, SUBS>* wU,
    device const void* xRow,
    uint gStart, uint gEnd, uint lane, uint fm, uint fn)
{
    constexpr uint GRP = SUBS * 32u;
    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    _Pragma("clang loop unroll(disable)")
    for (uint g = gStart; g < gEnd; ++g) {
        float gd0 = 0.0f, gd1 = 0.0f, ud0 = 0.0f, ud1 = 0.0f, xSum = 0.0f;
        const size_t gOff = size_t(g) * GRP + fn;
        _Pragma("clang loop unroll(disable)")
        for (uint sub = 0u; sub < SUBS; ++sub) {
            const size_t xOff = gOff + (sub << 5u);
            float4 xLo, xHi;
            if constexpr (IN_F32) {
                device const float* xf = (device const float*)xRow + xOff;
                xLo = *(device const float4*)(xf);
                xHi = *(device const float4*)(xf + 16u);
            } else {
                device const half* xh = (device const half*)xRow + xOff;
                xLo = float4(*(device const half4*)(xh));
                xHi = float4(*(device const half4*)(xh + 16u));
            }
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
        const half2 gs0 = wG[g].sb[fm], gs1 = wG[g].sb[fm + 8u];
        const half2 us0 = wU[g].sb[fm], us1 = wU[g].sb[fm + 8u];
        if (BITS == 8u || QW_TILE16_DIRECT_BIAS) {
            ga0 = fma(gd0, float(gs0.x), fma(float(gs0.y), xSum, ga0));
            ga1 = fma(gd1, float(gs1.x), fma(float(gs1.y), xSum, ga1));
            ua0 = fma(ud0, float(us0.x), fma(float(us0.y), xSum, ua0));
            ua1 = fma(ud1, float(us1.x), fma(float(us1.y), xSum, ua1));
        } else {
            ga0 = fma(fma(float(gs0.y), xSum, gd0), float(gs0.x), ga0);
            ga1 = fma(fma(float(gs1.y), xSum, gd1), float(gs1.x), ga1);
            ua0 = fma(fma(float(us0.y), xSum, ud0), float(us0.x), ua0);
            ua1 = fma(fma(float(us1.y), xSum, ud1), float(us1.x), ua1);
        }
    }
    ga0 += simd_shuffle_xor(ga0, ushort(1)); ga0 += simd_shuffle_xor(ga0, ushort(8));
    ga1 += simd_shuffle_xor(ga1, ushort(1)); ga1 += simd_shuffle_xor(ga1, ushort(8));
    ua0 += simd_shuffle_xor(ua0, ushort(1)); ua0 += simd_shuffle_xor(ua0, ushort(8));
    ua1 += simd_shuffle_xor(ua1, ushort(1)); ua1 += simd_shuffle_xor(ua1, ushort(8));
    return float4(ga0, ga1, ua0, ua1);
}

template <uint BITS, uint SUBS>
static inline void qw_gemv_w4a16_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const void* X,
    device void* Y,
    constant QWW4A16Params& p,
    uint2 tgid, uint sgid, uint lane,
    threadgroup float* tgPart)
{
    const uint m = tgid.y;
    if (m >= p.M) return;

    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint Kg = p.K / (SUBS * 32u);
    const bool inF32 = (p.flags & 0x200u) != 0u;
    const bool noKSplit = (p.flags & 0x800u) != 0u;
    const uint bTile = noKSplit ? (tgid.x * 4u + sgid) : tgid.x;
    const uint n0 = bTile << 4u;
    if (n0 >= p.N) return;

    device const void* xRow = inF32
        ? (device const void*)((device const float*)X + size_t(m) * p.xStride)
        : (device const void*)((device const half*)X + size_t(m) * p.xStride);
    const uint gStart = noKSplit ? 0u : ((Kg * sgid) >> 2u);
    const uint gEnd = noKSplit ? Kg : ((Kg * (sgid + 1u)) >> 2u);
    const float2 res = inF32
        ? qw_w4a16_tile16_dot_range<BITS, SUBS, true>(W + size_t(bTile) * Kg, xRow, gStart, gEnd, lane, fm, fn)
        : qw_w4a16_tile16_dot_range<BITS, SUBS, false>(W + size_t(bTile) * Kg, xRow, gStart, gEnd, lane, fm, fn);

    if (noKSplit) {
        if (fn == 0u) qw_w4a16_store_pair(Y, m, p.yStride, n0, p.N, fm, res.x, res.y, p);
        return;
    }

    if (fn == 0u) {
        tgPart[sgid * 16u + fm] = res.x;
        tgPart[sgid * 16u + fm + 8u] = res.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && fn == 0u) {
        const float s0 = (tgPart[fm] + tgPart[16u + fm]) + (tgPart[32u + fm] + tgPart[48u + fm]);
        const float s1 = (tgPart[8u + fm] + tgPart[24u + fm]) + (tgPart[40u + fm] + tgPart[56u + fm]);
        qw_w4a16_store_pair(Y, m, p.yStride, n0, p.N, fm, s0, s1, p);
    }
}

template <uint BITS, uint SUBS>
static inline void qw_gemv_w4a16_swiglu_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const void* X,
    device half* Y,
    constant QWW4A16SwiGLUParams& p,
    uint2 tgid, uint sgid, uint lane,
    threadgroup float* tgPart)
{
    const uint m = tgid.y;
    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint Kg = p.K / (SUBS * 32u);
    const uint gStart = (Kg * sgid) >> 2u;
    const uint gEnd = (Kg * (sgid + 1u)) >> 2u;
    const bool inF32 = (p.flags & 0x200u) != 0u;
    if (QW_SWIGLU_ROTATE_OUT) {
        const uint bTileBase = tgid.x << 1u;
        const uint n0 = bTileBase << 4u;
        if (m >= p.M || n0 >= p.I) return;
        device const void* xRow = inF32
            ? (device const void*)((device const float*)X + size_t(m) * p.xStride)
            : (device const void*)((device const half*)X + size_t(m) * p.xStride);
        for (uint subT = 0u; subT < 2u; ++subT) {
            const uint bTileG = bTileBase + subT;
            const uint base = subT * 128u;
            float4 res = float4(0.0f);
            if ((bTileG << 4u) < p.I) {
                device const Tile16_IntNAX<BITS, SUBS>* wG = W + size_t(bTileG) * Kg;
                device const Tile16_IntNAX<BITS, SUBS>* wU = W + size_t(bTileG + (p.I >> 4u)) * Kg;
                res = inF32
                    ? qw_w4a16_tile16_swiglu_range<BITS, SUBS, true>(wG, wU, xRow, gStart, gEnd, lane, fm, fn)
                    : qw_w4a16_tile16_swiglu_range<BITS, SUBS, false>(wG, wU, xRow, gStart, gEnd, lane, fm, fn);
            }
            if (fn == 0u) {
                tgPart[base + sgid * 16u + fm] = res.x;
                tgPart[base + sgid * 16u + fm + 8u] = res.y;
                tgPart[base + 64u + sgid * 16u + fm] = res.z;
                tgPart[base + 64u + sgid * 16u + fm + 8u] = res.w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            const uint subT = lane >> 4u, r16 = lane & 15u, base = subT * 128u;
            const float ga = (tgPart[base + r16] + tgPart[base + 16u + r16])
                           + (tgPart[base + 32u + r16] + tgPart[base + 48u + r16]);
            const float ua = (tgPart[base + 64u + r16] + tgPart[base + 80u + r16])
                           + (tgPart[base + 96u + r16] + tgPart[base + 112u + r16]);
            const float act = (n0 + lane < p.I) ? qwg_swiglu_mul(float(half(ga)), float(half(ua))) : 0.0f;
            const float rot = qwg_fwht32_lane_always_f32(act, lane);
            if (n0 + lane < p.I) Y[size_t(m) * p.yStride + n0 + lane] = half(rot);
        }
        return;
    }
    const uint bTileG = tgid.x;
    const uint n0 = bTileG << 4u;
    if (m >= p.M || n0 >= p.I) return;
    device const void* xRow = inF32
        ? (device const void*)((device const float*)X + size_t(m) * p.xStride)
        : (device const void*)((device const half*)X + size_t(m) * p.xStride);
    device const Tile16_IntNAX<BITS, SUBS>* wG = W + size_t(bTileG) * Kg;
    device const Tile16_IntNAX<BITS, SUBS>* wU = W + size_t(bTileG + (p.I >> 4u)) * Kg;
    const float4 res = inF32
        ? qw_w4a16_tile16_swiglu_range<BITS, SUBS, true>(wG, wU, xRow, gStart, gEnd, lane, fm, fn)
        : qw_w4a16_tile16_swiglu_range<BITS, SUBS, false>(wG, wU, xRow, gStart, gEnd, lane, fm, fn);

    if (fn == 0u) {
        tgPart[sgid * 16u + fm] = res.x;
        tgPart[sgid * 16u + fm + 8u] = res.y;
        tgPart[64u + sgid * 16u + fm] = res.z;
        tgPart[64u + sgid * 16u + fm + 8u] = res.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && fn == 0u) {
        const float ga0 = (tgPart[fm] + tgPart[16u + fm]) + (tgPart[32u + fm] + tgPart[48u + fm]);
        const float ga1 = (tgPart[8u + fm] + tgPart[24u + fm]) + (tgPart[40u + fm] + tgPart[56u + fm]);
        const float ua0 = (tgPart[64u + fm] + tgPart[80u + fm]) + (tgPart[96u + fm] + tgPart[112u + fm]);
        const float ua1 = (tgPart[72u + fm] + tgPart[88u + fm]) + (tgPart[104u + fm] + tgPart[120u + fm]);
        device half* yRow = Y + size_t(m) * p.yStride;
        if (n0 + fm < p.I) yRow[n0 + fm] = half(qwg_swiglu_mul(float(half(ga0)), float(half(ua0))));
        if (n0 + fm + 8u < p.I) yRow[n0 + fm + 8u] = half(qwg_swiglu_mul(float(half(ga1)), float(half(ua1))));
    }
}

template <uint BITS, uint SUBS>
static inline void qw_head_w4a16_argmax_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const void* X,
    device float* Y,
    device uint* keysHi,
    device uint* keysLo,
    constant QWW4A16Params& p,
    uint2 tgid, uint sgid, uint lane,
    threadgroup uint* sh, threadgroup uint* sl)
{
    const uint m = tgid.y;
    if (m >= p.M) return;

    const uint bTile = tgid.x * 4u + sgid;
    const uint n0 = bTile << 4u;
    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint Kg = p.K / (SUBS * 32u);
    const bool writeLogits = (p.flags & 1u) != 0u;
    const bool inF32 = (p.flags & 0x200u) != 0u;

    uint bh = qw_sortable_f32_u32(-INFINITY), bl = 0u;
    if (n0 < p.N) {
        device const void* xRow = inF32
            ? (device const void*)((device const float*)X + size_t(m) * p.xStride)
            : (device const void*)((device const half*)X + size_t(m) * p.xStride);
        const float2 res = inF32
            ? qw_w4a16_tile16_dot_range<BITS, SUBS, true>(W + size_t(bTile) * Kg, xRow, 0u, Kg, lane, fm, fn)
            : qw_w4a16_tile16_dot_range<BITS, SUBS, false>(W + size_t(bTile) * Kg, xRow, 0u, Kg, lane, fm, fn);
        if (fn == 0u) {
            const uint r0 = n0 + fm, r1 = n0 + fm + 8u;
            if (r0 < p.N) {
                const float v0 = qw_w4a8_apply_epilogue(res.x, 4u, 1.0f, p.logitScale, p.softcap);
                if (writeLogits) Y[size_t(m) * p.N + r0] = v0;
                qw_w4a8_argmax_step(v0, r0, bh, bl);
            }
            if (r1 < p.N) {
                const float v1 = qw_w4a8_apply_epilogue(res.y, 4u, 1.0f, p.logitScale, p.softcap);
                if (writeLogits) Y[size_t(m) * p.N + r1] = v1;
                qw_w4a8_argmax_step(v1, r1, bh, bl);
            }
        }
    }
    for (ushort mask = 16u; mask >= 1u; mask >>= 1u) {
        const uint oh = simd_shuffle_xor(bh, mask);
        const uint ol = simd_shuffle_xor(bl, mask);
        if (oh > bh || (oh == bh && ol > bl)) { bh = oh; bl = ol; }
    }
    if (lane == 0u) { sh[sgid] = bh; sl[sgid] = bl; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        uint th = (lane < 4u) ? sh[lane] : qw_sortable_f32_u32(-INFINITY);
        uint tl = (lane < 4u) ? sl[lane] : 0u;
        for (ushort mask = 2u; mask >= 1u; mask >>= 1u) {
            const uint oh = simd_shuffle_xor(th, mask);
            const uint ol = simd_shuffle_xor(tl, mask);
            if (oh > th || (oh == th && ol > tl)) { th = oh; tl = ol; }
        }
        if (lane == 0u) {
            const size_t slotIdx = size_t(m) * p.yStride + tgid.x;
            keysHi[slotIdx] = th;
            keysLo[slotIdx] = tl;
        }
    }
}

template <uint BITS, uint SUBS, bool IN_F32, uint ROWS>
static inline void qw_w4a16_tile16_dot_mr(
    device const Tile16_IntNAX<BITS, SUBS>* wRowTile,
    device const void* X,
    uint M, uint mBase, uint xStride,
    uint gStart, uint gEnd, uint lane, uint fm, uint fn,
    thread float (&acc0)[4], thread float (&acc1)[4])
{
    constexpr uint GRP = SUBS * 32u;
    const uint mMax = M - 1u;
    uint rows[ROWS];
    #pragma unroll
    for (uint i = 0u; i < ROWS; ++i) { rows[i] = min(mBase + i, mMax); acc0[i] = 0.0f; acc1[i] = 0.0f; }

    auto stepSub = [&](uint4 w8, uint2 w4, size_t xOff, thread float (&d0)[ROWS], thread float (&d1)[ROWS], thread float (&xs)[ROWS]) {
        float4 w0Lo, w0Hi, w1Lo, w1Hi;
        if constexpr (BITS == 8u) {
            w0Lo = float4(as_type<char4>(w8.x)); w1Lo = float4(as_type<char4>(w8.y));
            w0Hi = float4(as_type<char4>(w8.z)); w1Hi = float4(as_type<char4>(w8.w));
        } else {
            w0Lo = float4(as_type<uchar4>(w4.x & 0x0F0F0F0Fu)); w0Hi = float4(as_type<uchar4>((w4.x >> 4u) & 0x0F0F0F0Fu));
            w1Lo = float4(as_type<uchar4>(w4.y & 0x0F0F0F0Fu)); w1Hi = float4(as_type<uchar4>((w4.y >> 4u) & 0x0F0F0F0Fu));
        }
        #pragma unroll
        for (uint i = 0u; i < ROWS; ++i) {
            float4 xLo, xHi;
            if constexpr (IN_F32) {
                device const float* xf = (device const float*)X + size_t(rows[i]) * xStride + xOff;
                xLo = *(device const float4*)(xf); xHi = *(device const float4*)(xf + 16u);
            } else {
                device const half* xh = (device const half*)X + size_t(rows[i]) * xStride + xOff;
                xLo = float4(*(device const half4*)(xh)); xHi = float4(*(device const half4*)(xh + 16u));
            }
            xs[i] += (xLo.x + xLo.y) + (xLo.z + xLo.w) + (xHi.x + xHi.y) + (xHi.z + xHi.w);
            d0[i] += dot(w0Lo, xLo) + dot(w0Hi, xHi); d1[i] += dot(w1Lo, xLo) + dot(w1Hi, xHi);
        }
    };
    auto foldM = [&](half2 sb0, half2 sb1, thread const float (&d0)[ROWS], thread const float (&d1)[ROWS], thread const float (&xs)[ROWS]) {
        const float s0x = float(sb0.x), s0y = float(sb0.y), s1x = float(sb1.x), s1y = float(sb1.y);
        #pragma unroll
        for (uint i = 0u; i < ROWS; ++i) {
            if (BITS == 8u || QW_TILE16_DIRECT_BIAS) {
                acc0[i] = fma(d0[i], s0x, fma(s0y, xs[i], acc0[i]));
                acc1[i] = fma(d1[i], s1x, fma(s1y, xs[i], acc1[i]));
            } else {
                acc0[i] = fma(fma(s0y, xs[i], d0[i]), s0x, acc0[i]);
                acc1[i] = fma(fma(s1y, xs[i], d1[i]), s1x, acc1[i]);
            }
        }
    };

    _Pragma("clang loop unroll(disable)")
    for (uint g = gStart; g < gEnd; ++g) {
        float d0[ROWS], d1[ROWS], xs[ROWS];
        #pragma unroll
        for (uint i = 0u; i < ROWS; ++i) { d0[i] = 0.0f; d1[i] = 0.0f; xs[i] = 0.0f; }
        const size_t gOff = size_t(g) * GRP + fn;
        _Pragma("clang loop unroll(disable)")
        for (uint sub = 0u; sub < SUBS; ++sub) {
            uint4 w8 = uint4(0u); uint2 w4 = uint2(0u);
            if constexpr (BITS == 8u) w8 = wRowTile[g].qs[sub][lane]; else w4 = wRowTile[g].qs[sub][lane];
            stepSub(w8, w4, gOff + (sub << 5u), d0, d1, xs);
        }
        foldM(wRowTile[g].sb[fm], wRowTile[g].sb[fm + 8u], d0, d1, xs);
    }
    #pragma unroll
    for (uint i = 0u; i < ROWS; ++i) {
        acc0[i] += simd_shuffle_xor(acc0[i], ushort(1));
        acc0[i] += simd_shuffle_xor(acc0[i], ushort(8));
        acc1[i] += simd_shuffle_xor(acc1[i], ushort(1));
        acc1[i] += simd_shuffle_xor(acc1[i], ushort(8));
    }
}

template <uint BITS, uint SUBS, bool IN_F32>
static inline void qw_w4a16_tile16_dot_m4(
    device const Tile16_IntNAX<BITS, SUBS>* wRowTile,
    device const void* X,
    uint M, uint mBase, uint xStride, uint chunkM,
    uint gStart, uint gEnd, uint lane, uint fm, uint fn,
    thread float (&acc0)[4], thread float (&acc1)[4])
{
    if (chunkM <= 2u) {
        qw_w4a16_tile16_dot_mr<BITS, SUBS, IN_F32, 2u>(wRowTile, X, M, mBase, xStride, gStart, gEnd, lane, fm, fn, acc0, acc1);
    } else {
        qw_w4a16_tile16_dot_mr<BITS, SUBS, IN_F32, 4u>(wRowTile, X, M, mBase, xStride, gStart, gEnd, lane, fm, fn, acc0, acc1);
    }
}

template <uint BITS, uint SUBS>
static inline void qw_gemv_w4a16_m4_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const void* X,
    device void* Y,
    constant QWW4A16Params& p,
    uint2 tgid, uint sgid, uint lane,
    threadgroup float* tgPart)
{
    const uint mBase = tgid.y * 4u;
    const bool noKSplit = (p.flags & 0x800u) != 0u;
    const uint bTile = noKSplit ? (tgid.x * 4u + sgid) : tgid.x;
    const uint n0 = bTile << 4u;
    if (mBase >= p.M || n0 >= p.N) return;
    const uint chunkM = min(4u, p.M - mBase);
    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint Kg = p.K / (SUBS * 32u);
    const uint gStart = noKSplit ? 0u : ((Kg * sgid) >> 2u);
    const uint gEnd = noKSplit ? Kg : ((Kg * (sgid + 1u)) >> 2u);
    const bool inF32 = (p.flags & 0x200u) != 0u;
    float acc0[4], acc1[4];
    if (inF32) qw_w4a16_tile16_dot_m4<BITS, SUBS, true>(W + size_t(bTile) * Kg, X, p.M, mBase, p.xStride, chunkM, gStart, gEnd, lane, fm, fn, acc0, acc1);
    else qw_w4a16_tile16_dot_m4<BITS, SUBS, false>(W + size_t(bTile) * Kg, X, p.M, mBase, p.xStride, chunkM, gStart, gEnd, lane, fm, fn, acc0, acc1);
    if (noKSplit) {
        if (fn == 0u) for (uint i = 0u; i < chunkM; ++i) qw_w4a16_store_pair(Y, mBase + i, p.yStride, n0, p.N, fm, acc0[i], acc1[i], p);
        return;
    }
    if (fn == 0u) {
        for (uint i = 0u; i < chunkM; ++i) {
            tgPart[(sgid * 4u + i) * 16u + fm] = acc0[i];
            tgPart[(sgid * 4u + i) * 16u + fm + 8u] = acc1[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && fn == 0u) {
        for (uint i = 0u; i < chunkM; ++i) {
            const float s0 = (tgPart[i * 16u + fm] + tgPart[(4u + i) * 16u + fm])
                           + (tgPart[(8u + i) * 16u + fm] + tgPart[(12u + i) * 16u + fm]);
            const float s1 = (tgPart[i * 16u + 8u + fm] + tgPart[(4u + i) * 16u + 8u + fm])
                           + (tgPart[(8u + i) * 16u + 8u + fm] + tgPart[(12u + i) * 16u + 8u + fm]);
            qw_w4a16_store_pair(Y, mBase + i, p.yStride, n0, p.N, fm, s0, s1, p);
        }
    }
}

template <uint BITS, uint SUBS>
static inline void qw_gemv_w4a16_m4_swiglu_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const void* X,
    device half* Y,
    constant QWW4A16SwiGLUParams& p,
    uint2 tgid, uint sgid, uint lane,
    threadgroup float* tgPart)
{
    const uint mBase = tgid.y * 4u;
    if (mBase >= p.M) return;
    const uint chunkM = min(4u, p.M - mBase);
    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint Kg = p.K / (SUBS * 32u);
    const uint gStart = (Kg * sgid) >> 2u;
    const uint gEnd = (Kg * (sgid + 1u)) >> 2u;
    const bool inF32 = (p.flags & 0x200u) != 0u;
    if (QW_SWIGLU_ROTATE_OUT) {
        const uint bTileBase = tgid.x << 1u;
        const uint n0 = bTileBase << 4u;
        if (n0 >= p.I) return;
        for (uint subT = 0u; subT < 2u; ++subT) {
            const uint bTileG = bTileBase + subT;
            const uint tOff = subT * 512u;
            const bool active = (bTileG << 4u) < p.I;
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (active) {
                device const Tile16_IntNAX<BITS, SUBS>* wG = W + size_t(bTileG) * Kg;
                if (inF32) qw_w4a16_tile16_dot_m4<BITS, SUBS, true>(wG, X, p.M, mBase, p.xStride, chunkM, gStart, gEnd, lane, fm, fn, acc0, acc1);
                else qw_w4a16_tile16_dot_m4<BITS, SUBS, false>(wG, X, p.M, mBase, p.xStride, chunkM, gStart, gEnd, lane, fm, fn, acc0, acc1);
            }
            if (fn == 0u) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    tgPart[tOff + (sgid * 4u + i) * 16u + fm] = acc0[i];
                    tgPart[tOff + (sgid * 4u + i) * 16u + fm + 8u] = acc1[i];
                }
            }
            if (active) {
                device const Tile16_IntNAX<BITS, SUBS>* wU = W + size_t(bTileG + (p.I >> 4u)) * Kg;
                if (inF32) qw_w4a16_tile16_dot_m4<BITS, SUBS, true>(wU, X, p.M, mBase, p.xStride, chunkM, gStart, gEnd, lane, fm, fn, acc0, acc1);
                else qw_w4a16_tile16_dot_m4<BITS, SUBS, false>(wU, X, p.M, mBase, p.xStride, chunkM, gStart, gEnd, lane, fm, fn, acc0, acc1);
            }
            if (fn == 0u) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    tgPart[tOff + 256u + (sgid * 4u + i) * 16u + fm] = acc0[i];
                    tgPart[tOff + 256u + (sgid * 4u + i) * 16u + fm + 8u] = acc1[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            const uint subT = lane >> 4u, r16 = lane & 15u, tOff = subT * 512u;
            for (uint i = 0u; i < chunkM; ++i) {
                const float ga = (tgPart[tOff + i * 16u + r16] + tgPart[tOff + (4u + i) * 16u + r16])
                               + (tgPart[tOff + (8u + i) * 16u + r16] + tgPart[tOff + (12u + i) * 16u + r16]);
                const float ua = (tgPart[tOff + 256u + i * 16u + r16] + tgPart[tOff + 256u + (4u + i) * 16u + r16])
                               + (tgPart[tOff + 256u + (8u + i) * 16u + r16] + tgPart[tOff + 256u + (12u + i) * 16u + r16]);
                const float act = (n0 + lane < p.I) ? qwg_swiglu_mul(float(half(ga)), float(half(ua))) : 0.0f;
                const float rot = qwg_fwht32_lane_always_f32(act, lane);
                if (n0 + lane < p.I) Y[size_t(mBase + i) * p.yStride + n0 + lane] = half(rot);
            }
        }
        return;
    }
    const uint bTileG = tgid.x;
    const uint n0 = bTileG << 4u;
    if (n0 >= p.I) return;
    device const Tile16_IntNAX<BITS, SUBS>* wG = W + size_t(bTileG) * Kg;
    device const Tile16_IntNAX<BITS, SUBS>* wU = W + size_t(bTileG + (p.I >> 4u)) * Kg;

    float acc0[4], acc1[4];
    if (inF32) {
        qw_w4a16_tile16_dot_m4<BITS, SUBS, true>(wG, X, p.M, mBase, p.xStride, chunkM, gStart, gEnd, lane, fm, fn, acc0, acc1);
    } else {
        qw_w4a16_tile16_dot_m4<BITS, SUBS, false>(wG, X, p.M, mBase, p.xStride, chunkM, gStart, gEnd, lane, fm, fn, acc0, acc1);
    }
    if (fn == 0u) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            tgPart[(sgid * 4u + i) * 16u + fm] = acc0[i];
            tgPart[(sgid * 4u + i) * 16u + fm + 8u] = acc1[i];
        }
    }
    if (inF32) {
        qw_w4a16_tile16_dot_m4<BITS, SUBS, true>(wU, X, p.M, mBase, p.xStride, chunkM, gStart, gEnd, lane, fm, fn, acc0, acc1);
    } else {
        qw_w4a16_tile16_dot_m4<BITS, SUBS, false>(wU, X, p.M, mBase, p.xStride, chunkM, gStart, gEnd, lane, fm, fn, acc0, acc1);
    }
    if (fn == 0u) {
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            tgPart[256u + (sgid * 4u + i) * 16u + fm] = acc0[i];
            tgPart[256u + (sgid * 4u + i) * 16u + fm + 8u] = acc1[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && fn == 0u) {
        for (uint i = 0u; i < chunkM; ++i) {
            const float ga0 = (tgPart[i * 16u + fm] + tgPart[(4u + i) * 16u + fm])
                            + (tgPart[(8u + i) * 16u + fm] + tgPart[(12u + i) * 16u + fm]);
            const float ga1 = (tgPart[i * 16u + 8u + fm] + tgPart[(4u + i) * 16u + 8u + fm])
                            + (tgPart[(8u + i) * 16u + 8u + fm] + tgPart[(12u + i) * 16u + 8u + fm]);
            const float ua0 = (tgPart[256u + i * 16u + fm] + tgPart[256u + (4u + i) * 16u + fm])
                            + (tgPart[256u + (8u + i) * 16u + fm] + tgPart[256u + (12u + i) * 16u + fm]);
            const float ua1 = (tgPart[256u + i * 16u + 8u + fm] + tgPart[256u + (4u + i) * 16u + 8u + fm])
                            + (tgPart[256u + (8u + i) * 16u + 8u + fm] + tgPart[256u + (12u + i) * 16u + 8u + fm]);
            device half* yRow = Y + size_t(mBase + i) * p.yStride;
            if (n0 + fm < p.I) yRow[n0 + fm] = half(qwg_swiglu_mul(float(half(ga0)), float(half(ua0))));
            if (n0 + fm + 8u < p.I) yRow[n0 + fm + 8u] = half(qwg_swiglu_mul(float(half(ga1)), float(half(ua1))));
        }
    }
}

template <uint BITS, uint SUBS>
static inline void qw_head_w4a16_m4_argmax_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const void* X,
    device float* Y,
    device uint* keysHi,
    device uint* keysLo,
    constant QWW4A16Params& p,
    uint2 tgid, uint sgid, uint lane,
    threadgroup uint* sh, threadgroup uint* sl)
{
    const uint mBase = tgid.y * 4u;
    if (mBase >= p.M) return;
    const uint chunkM = min(4u, p.M - mBase);

    const uint bTile = tgid.x * 4u + sgid;
    const uint n0 = bTile << 4u;
    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint Kg = p.K / (SUBS * 32u);
    const bool writeLogits = (p.flags & 1u) != 0u;
    const bool inF32 = (p.flags & 0x200u) != 0u;

    float acc0[4], acc1[4];
    if (n0 < p.N) {
        if (inF32) {
            qw_w4a16_tile16_dot_m4<BITS, SUBS, true>(W + size_t(bTile) * Kg, X, p.M, mBase, p.xStride, chunkM, 0u, Kg, lane, fm, fn, acc0, acc1);
        } else {
            qw_w4a16_tile16_dot_m4<BITS, SUBS, false>(W + size_t(bTile) * Kg, X, p.M, mBase, p.xStride, chunkM, 0u, Kg, lane, fm, fn, acc0, acc1);
        }
    }
    const uint r0 = n0 + fm, r1 = n0 + fm + 8u;
    for (uint i = 0u; i < chunkM; ++i) {
        uint bh = qw_sortable_f32_u32(-INFINITY), bl = 0u;
        if (n0 < p.N && fn == 0u) {
            const uint m = mBase + i;
            if (r0 < p.N) {
                const float v0 = qw_w4a8_apply_epilogue(acc0[i], 4u, 1.0f, p.logitScale, p.softcap);
                if (writeLogits) Y[size_t(m) * p.N + r0] = v0;
                qw_w4a8_argmax_step(v0, r0, bh, bl);
            }
            if (r1 < p.N) {
                const float v1 = qw_w4a8_apply_epilogue(acc1[i], 4u, 1.0f, p.logitScale, p.softcap);
                if (writeLogits) Y[size_t(m) * p.N + r1] = v1;
                qw_w4a8_argmax_step(v1, r1, bh, bl);
            }
        }
        for (ushort mask = 16u; mask >= 1u; mask >>= 1u) {
            const uint oh = simd_shuffle_xor(bh, mask);
            const uint ol = simd_shuffle_xor(bl, mask);
            if (oh > bh || (oh == bh && ol > bl)) { bh = oh; bl = ol; }
        }
        if (lane == 0u) { sh[i * 4u + sgid] = bh; sl[i * 4u + sgid] = bl; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && lane < 16u) {
        const uint r = lane >> 2u;
        const uint s = lane & 3u;
        uint th = (r < chunkM) ? sh[r * 4u + s] : qw_sortable_f32_u32(-INFINITY);
        uint tl = (r < chunkM) ? sl[r * 4u + s] : 0u;
        for (ushort mask = 2u; mask >= 1u; mask >>= 1u) {
            const uint oh = simd_shuffle_xor(th, mask);
            const uint ol = simd_shuffle_xor(tl, mask);
            if (oh > th || (oh == th && ol > tl)) { th = oh; tl = ol; }
        }
        if (s == 0u && r < chunkM) {
            const size_t slotIdx = size_t(mBase + r) * p.yStride + tgid.x;
            keysHi[slotIdx] = th;
            keysLo[slotIdx] = tl;
        }
    }
}

#define QW_INT_A16_PROJS(PREFIX, BITS, SUBS, TAG)                               \
    kernel void qwg_gemv_##PREFIX##_##TAG(                                      \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const void* X [[buffer(1)]], device void* Y [[buffer(2)]],       \
        constant QWW4A16Params& p [[buffer(3)]],                                \
        uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                \
    {                                                                           \
        threadgroup float tgPart[64];                                           \
        qw_gemv_w4a16_impl<BITS, SUBS>(W, X, Y, p, tgid, sgid, lane, tgPart);   \
    }                                                                           \
    kernel void qwg_gemv_##PREFIX##_##TAG##_m4(                                 \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const void* X [[buffer(1)]], device void* Y [[buffer(2)]],       \
        constant QWW4A16Params& p [[buffer(3)]],                                \
        uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                \
    {                                                                           \
        threadgroup float tgPart[256];                                          \
        qw_gemv_w4a16_m4_impl<BITS, SUBS>(W, X, Y, p, tgid, sgid, lane, tgPart); \
    }                                                                           \
    kernel void qwg_gemv_##PREFIX##_##TAG##_swiglu(                             \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const void* X [[buffer(1)]], device half* Y [[buffer(2)]],       \
        constant QWW4A16SwiGLUParams& p [[buffer(3)]],                          \
        uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                \
    {                                                                           \
        threadgroup float tgPart[256];                                          \
        qw_gemv_w4a16_swiglu_impl<BITS, SUBS>(W, X, Y, p, tgid, sgid, lane, tgPart); \
    }                                                                           \
    kernel void qwg_gemv_##PREFIX##_##TAG##_m4_swiglu(                          \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const void* X [[buffer(1)]], device half* Y [[buffer(2)]],       \
        constant QWW4A16SwiGLUParams& p [[buffer(3)]],                          \
        uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                \
    {                                                                           \
        threadgroup float tgPart[1024];                                         \
        qw_gemv_w4a16_m4_swiglu_impl<BITS, SUBS>(W, X, Y, p, tgid, sgid, lane, tgPart); \
    }                                                                           \
    kernel void qwg_head_##PREFIX##_##TAG##_argmax(                             \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const void* X [[buffer(1)]], device float* Y [[buffer(2)]],      \
        device uint* keysHi [[buffer(3)]], device uint* keysLo [[buffer(4)]],   \
        constant QWW4A16Params& p [[buffer(5)]],                                \
        uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                \
    {                                                                           \
        threadgroup uint sh[4], sl[4];                                          \
        qw_head_w4a16_argmax_impl<BITS, SUBS>(W, X, Y, keysHi, keysLo, p, tgid, sgid, lane, sh, sl); \
    }                                                                           \
    kernel void qwg_head_##PREFIX##_##TAG##_m4_argmax(                          \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const void* X [[buffer(1)]], device float* Y [[buffer(2)]],      \
        device uint* keysHi [[buffer(3)]], device uint* keysLo [[buffer(4)]],   \
        constant QWW4A16Params& p [[buffer(5)]],                                \
        uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                \
    {                                                                           \
        threadgroup uint sh[16], sl[16];                                        \
        qw_head_w4a16_m4_argmax_impl<BITS, SUBS>(W, X, Y, keysHi, keysLo, p, tgid, sgid, lane, sh, sl); \
    }

QW_INT_A16_PROJS(w4a16, 4u, 2u, g64)
QW_INT_A16_PROJS(w4a16, 4u, 4u, g128)
QW_INT_A16_PROJS(w4a16, 4u, 8u, g256)
QW_INT_A16_PROJS(w8a16, 8u, 2u, g64)
QW_INT_A16_PROJS(w8a16, 8u, 4u, g128)
