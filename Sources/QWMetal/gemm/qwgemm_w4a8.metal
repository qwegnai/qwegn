// qwgemm_w4a8.metal — Per-group INT8 activation quantizer and Metal 3/4 W4A8 GEMV/SwiGLU/head/GDN kernels.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_w4a8_tile16.metalh"
#include "../include/qw_weight_basis.metalh"
using namespace metal;

template <uint GROUP>
static inline void qw_quant_a8_impl(
    device const void* X,
    device int8_t* Xq,
    device float* Xsc,
    device float* Xsum,
    constant uint4& mks,
    uint2 tg, uint sgi, uint lane,
    threadgroup float* tgSc,
    threadgroup float* tgSum)
{
    const uint M = mks.x, K = mks.y, xStride = mks.z;
    const bool inF32 = (mks.w & 1u) != 0u;
    if constexpr (GROUP == 64u) {
        const uint mBase = tg.x * 32u;
        const uint g = tg.y;
        const uint hw = (sgi << 1u) | (lane >> 4u);
        const uint subLane = lane & 15u;
        for (uint r = 0u; r < 2u; ++r) {
            const uint rowIdx = (r << 4u) + hw;
            const uint m = mBase + rowIdx;
            if (m < M) {
                const uint k0 = (g << 6u) + (subLane << 2u);
                float4 f0 = inF32
                    ? *(device const float4*)((device const float*)X + size_t(m) * xStride + k0)
                    : float4(*(device const half4*)((device const half*)X + size_t(m) * xStride + k0));
                float grpMax = fmax(fmax(qw_finite_abs(f0.x), qw_finite_abs(f0.y)),
                                    fmax(qw_finite_abs(f0.z), qw_finite_abs(f0.w)));
                grpMax = fmax(grpMax, simd_shuffle_xor(grpMax, ushort(8)));
                grpMax = fmax(grpMax, simd_shuffle_xor(grpMax, ushort(4)));
                grpMax = fmax(grpMax, simd_shuffle_xor(grpMax, ushort(2)));
                grpMax = fmax(grpMax, simd_shuffle_xor(grpMax, ushort(1)));
                const float sc = float(half(fmax(grpMax / 127.0f, 5.96046448e-8f)));
                const float invSc = 1.0f / sc;
                char4 q0;
                q0.x = qw_q8_quant_rint_i8(f0.x, invSc);
                q0.y = qw_q8_quant_rint_i8(f0.y, invSc);
                q0.z = qw_q8_quant_rint_i8(f0.z, invSc);
                q0.w = qw_q8_quant_rint_i8(f0.w, invSc);
                *(device char4*)(Xq + size_t(m) * K + k0) = q0;
                int grpSum = int(q0.x) + int(q0.y) + int(q0.z) + int(q0.w);
                grpSum += simd_shuffle_xor(grpSum, ushort(8));
                grpSum += simd_shuffle_xor(grpSum, ushort(4));
                grpSum += simd_shuffle_xor(grpSum, ushort(2));
                grpSum += simd_shuffle_xor(grpSum, ushort(1));
                if (subLane == 0u) {
                    tgSc[rowIdx] = sc;
                    tgSum[rowIdx] = float(grpSum);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u && (mBase + lane) < M) {
            const size_t gmIdx = size_t(g) * M + mBase + lane;
            Xsc[gmIdx] = tgSc[lane];
            Xsum[gmIdx] = tgSum[lane];
        }
    } else if constexpr (GROUP == 128u) {
        const uint m = tg.x;
        if (m >= M) return;
        device int8_t* xqRow = Xq + size_t(m) * K;
        const uint Kg = K >> 7u;
        for (uint g = sgi; g < Kg; g += 8u) {
            const uint k0 = (g << 7u) + (lane << 2u);
            float4 f0;
            if (inF32) {
                f0 = *(device const float4*)((device const float*)X + size_t(m) * xStride + k0);
            } else {
                f0 = float4(*(device const half4*)((device const half*)X + size_t(m) * xStride + k0));
            }
            const float localMax = fmax(fmax(qw_finite_abs(f0.x), qw_finite_abs(f0.y)),
                                        fmax(qw_finite_abs(f0.z), qw_finite_abs(f0.w)));
            const float grpMax = simd_max(localMax);
            const float sc = float(half(fmax(grpMax / 127.0f, 5.96046448e-8f)));
            const float invSc = 1.0f / sc;
            char4 q0;
            q0.x = qw_q8_quant_rint_i8(f0.x, invSc);
            q0.y = qw_q8_quant_rint_i8(f0.y, invSc);
            q0.z = qw_q8_quant_rint_i8(f0.z, invSc);
            q0.w = qw_q8_quant_rint_i8(f0.w, invSc);
            *(device char4*)(xqRow + k0) = q0;
            const int laneSum = int(q0.x) + int(q0.y) + int(q0.z) + int(q0.w);
            const int grpSum = simd_sum(laneSum);
            if (lane == 0u) {
                const size_t gmIdx = size_t(g) * M + m;
                Xsc[gmIdx] = sc;
                Xsum[gmIdx] = float(grpSum);
            }
        }
    } else {
        const uint m = tg.x;
        if (m >= M) return;
        device int8_t* xqRow = Xq + size_t(m) * K;
        const uint Kg = K >> 8u;
        for (uint g = sgi; g < Kg; g += 8u) {
            const uint k0 = (g << 8u) + (lane << 3u);
            float4 f0, f1;
            if (inF32) {
                device const float* xRow = (device const float*)X + size_t(m) * xStride;
                f0 = *(device const float4*)(xRow + k0);
                f1 = *(device const float4*)(xRow + k0 + 4u);
            } else {
                device const half* xRow = (device const half*)X + size_t(m) * xStride;
                f0 = float4(*(device const half4*)(xRow + k0));
                f1 = float4(*(device const half4*)(xRow + k0 + 4u));
            }
            float localMax = fmax(fmax(qw_finite_abs(f0.x), qw_finite_abs(f0.y)),
                                  fmax(qw_finite_abs(f0.z), qw_finite_abs(f0.w)));
            localMax = fmax(localMax, fmax(fmax(qw_finite_abs(f1.x), qw_finite_abs(f1.y)),
                                           fmax(qw_finite_abs(f1.z), qw_finite_abs(f1.w))));
            const float grpMax = simd_max(localMax);
            const float sc = float(half(fmax(grpMax / 127.0f, 5.96046448e-8f)));
            const float invSc = 1.0f / sc;
            char4 q0, q1;
            q0.x = qw_q8_quant_rint_i8(f0.x, invSc);
            q0.y = qw_q8_quant_rint_i8(f0.y, invSc);
            q0.z = qw_q8_quant_rint_i8(f0.z, invSc);
            q0.w = qw_q8_quant_rint_i8(f0.w, invSc);
            q1.x = qw_q8_quant_rint_i8(f1.x, invSc);
            q1.y = qw_q8_quant_rint_i8(f1.y, invSc);
            q1.z = qw_q8_quant_rint_i8(f1.z, invSc);
            q1.w = qw_q8_quant_rint_i8(f1.w, invSc);
            *(device char4*)(xqRow + k0) = q0;
            *(device char4*)(xqRow + k0 + 4u) = q1;
            const int laneSum = int(q0.x) + int(q0.y) + int(q0.z) + int(q0.w)
                              + int(q1.x) + int(q1.y) + int(q1.z) + int(q1.w);
            const int grpSum = simd_sum(laneSum);
            if (lane == 0u) {
                const size_t gmIdx = size_t(g) * M + m;
                Xsc[gmIdx] = sc;
                Xsum[gmIdx] = float(grpSum);
            }
        }
    }
}

template <uint BITS, uint SUBS>
static inline float2 qw_w4a8_tile16_dot_row(
    device const Tile16_IntNAX<BITS, SUBS>* wRowTile,
    device const int8_t* xqRow,
    device const float* Xsc,
    device const float* Xsum,
    uint M, uint m, uint Kg, uint lane, uint fm, uint fn)
{
    constexpr uint GRP = SUBS * 32u;
    float acc0 = 0.0f, acc1 = 0.0f;
    _Pragma("clang loop unroll(disable)")
    for (uint g = 0; g < Kg; ++g) {
        int sum0 = 0, sum1 = 0;
        device const int8_t* xqG = xqRow + size_t(g) * GRP + fn;
        _Pragma("clang loop unroll_count(4)")
        for (uint sub = 0; sub < SUBS; ++sub) {
            const char4 xLo = *(device const char4*)(xqG + (sub << 5u));
            const char4 xHi = *(device const char4*)(xqG + (sub << 5u) + 16u);
            char4 w0Lo, w0Hi, w1Lo, w1Hi;
            if constexpr (BITS == 8u) {
                const uint4 w = wRowTile[g].qs[sub][lane];
                w0Lo = as_type<char4>(w.x);
                w1Lo = as_type<char4>(w.y);
                w0Hi = as_type<char4>(w.z);
                w1Hi = as_type<char4>(w.w);
            } else {
                const uint2 w = wRowTile[g].qs[sub][lane];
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
            const half2 sb0 = wRowTile[g].sb[fm];
            const half2 sb1 = wRowTile[g].sb[fm + 8u];
            const size_t gmIdx = size_t(g) * M + m;
            const float xsc = Xsc[gmIdx];
            const float xs  = Xsum[gmIdx];
            if (BITS == 8u || QW_TILE16_DIRECT_BIAS) {
                const float xbs = xsc * xs;
                acc0 = fma(float(sum0), float(sb0.x) * xsc, fma(float(sb0.y), xbs, acc0));
                acc1 = fma(float(sum1), float(sb1.x) * xsc, fma(float(sb1.y), xbs, acc1));
            } else {
                acc0 = fma(fma(float(sb0.y), xs, float(sum0)), float(sb0.x) * xsc, acc0);
                acc1 = fma(fma(float(sb1.y), xs, float(sum1)), float(sb1.x) * xsc, acc1);
            }
        }
    }
    return float2(acc0, acc1);
}

template <uint BITS, uint SUBS>
static inline void qw_gemv_w4a8_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const int8_t* Xq,
    device const float* Xsc,
    device const float* Xsum,
    device void* Y,
    constant QWW4A8Params& p,
    uint2 tgid, uint sgid, uint lane)
{
    const uint m = tgid.y;
    const uint bTile = tgid.x * 2u + sgid;
    const uint n0 = bTile << 4u;
    if (m >= p.M || n0 >= p.N) return;

    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint Kg = p.K / (SUBS * 32u);
    const float2 res = qw_w4a8_tile16_dot_row<BITS, SUBS>(
        W + size_t(bTile) * Kg, Xq + size_t(m) * p.K, Xsc, Xsum, p.M, m, Kg, lane, fm, fn);

    if (fn == 0u) {
        const uint epi = p.flags & 0xFFu;
        const bool outF32 = (p.flags & 0x100u) != 0u;
        const bool outBF16 = (p.flags & 0x400u) != 0u;
        const float v0 = (epi != 0u) ? qw_w4a8_apply_epilogue(res.x, epi, p.scale, p.logitScale, p.softcap) : res.x;
        const float v1 = (epi != 0u) ? qw_w4a8_apply_epilogue(res.y, epi, p.scale, p.logitScale, p.softcap) : res.y;
        const size_t yBase = size_t(m) * p.yStride;
        if (outF32) {
            device float* y32 = (device float*)Y + yBase;
            if (n0 + fm < p.N) y32[n0 + fm] = v0;
            if (n0 + fm + 8u < p.N) y32[n0 + fm + 8u] = v1;
        } else if (outBF16) {
            device bfloat* ybf = (device bfloat*)Y + yBase;
            if (n0 + fm < p.N) ybf[n0 + fm] = qw_w4a8_bf16(v0);
            if (n0 + fm + 8u < p.N) ybf[n0 + fm + 8u] = qw_w4a8_bf16(v1);
        } else {
            device half* y16 = (device half*)Y + yBase;
            if (n0 + fm < p.N) y16[n0 + fm] = half(v0);
            if (n0 + fm + 8u < p.N) y16[n0 + fm + 8u] = half(v1);
        }
    }
}

template <uint BITS, uint SUBS>
static inline void qw_gemv_w4a8_swiglu_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const int8_t* Xq,
    device const float* Xsc,
    device const float* Xsum,
    device half* Y,
    constant uint4& miks,
    uint2 tgid, uint sgid, uint lane,
    threadgroup float* tgAct)
{
    const uint M = miks.x, I = miks.y, K = miks.z, yStride = miks.w;
    const uint m = tgid.y;
    const uint c0 = tgid.x * 32u;
    if (m >= M || c0 >= I) return;
    const uint bTileGate = tgid.x * 2u + sgid;
    const uint n0 = bTileGate << 4u;

    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint Kg = K / (SUBS * 32u);
    const uint bTileUp = bTileGate + (I >> 4u);
    device const int8_t* xqRow = Xq + size_t(m) * K;

    float2 gRes = float2(0.0f), uRes = float2(0.0f);
    if (n0 < I) {
        gRes = qw_w4a8_tile16_dot_row<BITS, SUBS>(
            W + size_t(bTileGate) * Kg, xqRow, Xsc, Xsum, M, m, Kg, lane, fm, fn);
        uRes = qw_w4a8_tile16_dot_row<BITS, SUBS>(
            W + size_t(bTileUp) * Kg, xqRow, Xsc, Xsum, M, m, Kg, lane, fm, fn);
    }

    if (QW_SWIGLU_ROTATE_OUT) {
        if (fn == 0u) {
            tgAct[sgid * 16u + fm] = (n0 + fm < I)
                ? qwg_swiglu_mul(float(half(gRes.x)), float(half(uRes.x))) : 0.0f;
            tgAct[sgid * 16u + fm + 8u] = (n0 + fm + 8u < I)
                ? qwg_swiglu_mul(float(half(gRes.y)), float(half(uRes.y))) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            const float rot = qwg_fwht32_lane_always_f32(tgAct[lane], lane);
            if (c0 + lane < I) Y[size_t(m) * yStride + c0 + lane] = half(rot);
        }
    } else if (n0 < I && fn == 0u) {
        device half* yRow = Y + size_t(m) * yStride;
        if (n0 + fm < I) {
            yRow[n0 + fm] = half(qwg_swiglu_mul(float(half(gRes.x)), float(half(uRes.x))));
        }
        if (n0 + fm + 8u < I) {
            yRow[n0 + fm + 8u] = half(qwg_swiglu_mul(float(half(gRes.y)), float(half(uRes.y))));
        }
    }
}

template <uint BITS, uint SUBS>
static inline void qw_head_w4a8_argmax_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const int8_t* Xq,
    device const float* Xsc,
    device const float* Xsum,
    device float* Y,
    device uint* keysHi,
    device uint* keysLo,
    constant QWW4A8Params& p,
    uint2 tgid, uint sgid, uint lane,
    threadgroup uint* sh, threadgroup uint* sl)
{
    const uint m = tgid.y;
    if (m >= p.M) return;

    const uint bTile = tgid.x * 8u + sgid;
    const uint n0 = bTile << 4u;
    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint Kg = p.K / (SUBS * 32u);
    const bool writeLogits = (p.flags & 1u) != 0u;

    uint bh = qw_sortable_f32_u32(-INFINITY), bl = 0u;
    if (n0 < p.N) {
        const float2 res = qw_w4a8_tile16_dot_row<BITS, SUBS>(
            W + size_t(bTile) * Kg, Xq + size_t(m) * p.K, Xsc, Xsum, p.M, m, Kg, lane, fm, fn);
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
        uint th = (lane < 8u) ? sh[lane] : qw_sortable_f32_u32(-INFINITY);
        uint tl = (lane < 8u) ? sl[lane] : 0u;
        for (ushort mask = 4u; mask >= 1u; mask >>= 1u) {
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

#define QW_INT_M3_PROJS(PREFIX, BITS, SUBS, TAG)                                \
    kernel void qwg_gemv_##PREFIX##_##TAG(                                      \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const int8_t* Xq [[buffer(1)]], device const float* Xsc [[buffer(2)]], \
        device const float* Xsum [[buffer(3)]], device void* Y [[buffer(4)]],   \
        constant QWW4A8Params& p [[buffer(5)]],                                 \
        uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                \
    { qw_gemv_w4a8_impl<BITS, SUBS>(W, Xq, Xsc, Xsum, Y, p, tgid, sgid, lane); } \
    kernel void qwg_gemv_##PREFIX##_##TAG##_swiglu(                             \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const int8_t* Xq [[buffer(1)]], device const float* Xsc [[buffer(2)]], \
        device const float* Xsum [[buffer(3)]], device half* Y [[buffer(4)]],   \
        constant uint4& miks [[buffer(5)]],                                     \
        uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                \
    { threadgroup float tgAct[32]; qw_gemv_w4a8_swiglu_impl<BITS, SUBS>(W, Xq, Xsc, Xsum, Y, miks, tgid, sgid, lane, tgAct); } \
    kernel void qwg_head_##PREFIX##_##TAG##_argmax(                             \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const int8_t* Xq [[buffer(1)]], device const float* Xsc [[buffer(2)]], \
        device const float* Xsum [[buffer(3)]], device float* Y [[buffer(4)]],  \
        device uint* keysHi [[buffer(5)]], device uint* keysLo [[buffer(6)]],   \
        constant QWW4A8Params& p [[buffer(7)]],                                 \
        uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                \
    {                                                                           \
        threadgroup uint sh[8], sl[8];                                          \
        qw_head_w4a8_argmax_impl<BITS, SUBS>(W, Xq, Xsc, Xsum, Y, keysHi, keysLo, p, tgid, sgid, lane, sh, sl); \
    }

#define QW_QUANT_A8_KERNEL(TAG, GRP)                                            \
    kernel void qwg_quant_a8_##TAG(                                             \
        device const void* X [[buffer(0)]], device int8_t* Xq [[buffer(1)]],    \
        device float* Xsc [[buffer(2)]], device float* Xsum [[buffer(3)]],      \
        constant uint4& mks [[buffer(4)]],                                      \
        uint2 tg [[threadgroup_position_in_grid]], uint sgi [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                \
    {                                                                           \
        threadgroup float tgSc[32];                                             \
        threadgroup float tgSum[32];                                            \
        qw_quant_a8_impl<GRP>(X, Xq, Xsc, Xsum, mks, tg, sgi, lane, tgSc, tgSum); \
    }

QW_QUANT_A8_KERNEL(g64,  64u)
QW_QUANT_A8_KERNEL(g128, 128u)
QW_QUANT_A8_KERNEL(g256, 256u)
QW_INT_M3_PROJS(w4a8, 4u, 2u, g64)
QW_INT_M3_PROJS(w4a8, 4u, 4u, g128)
QW_INT_M3_PROJS(w4a8, 4u, 8u, g256)
QW_INT_M3_PROJS(w8a8, 8u, 2u, g64)
QW_INT_M3_PROJS(w8a8, 8u, 4u, g128)

kernel void qwg_w4a8_gdn_controls(
    device const float*          ab32   [[buffer(0)]],
    device half*                 y16    [[buffer(1)]],
    device float*                y32    [[buffer(2)]],
    device const float*          aLog   [[buffer(3)]],
    device const float*          dtBias [[buffer(4)]],
    device float*                betas  [[buffer(5)]],
    device float*                glog   [[buffer(6)]],
    constant QWW4A8GdnCtrlParams& p     [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    #pragma clang fp contract(off) reassociate(off)
    const uint c = gid.x, m = gid.y;
    const uint abCols = 2u * p.vHeads;
    if (m >= p.rows || c >= abCols) return;
    const float vx = ab32[size_t(m) * abCols + c];
    const size_t yOff = size_t(m) * p.totalN + p.aRow0 + c;
    y16[yOff] = half(vx);
    if ((p.flags & 1u) != 0u) {
        y32[yOff] = vx;
    }
    const bool packedControls = (p.flags & 2u) != 0u;
    if (c < p.vHeads) {
        const float spIn = vx + dtBias[c];
        const float sp = (spIn > 20.0f) ? spIn : log(1.0f + exp(spIn));
        const float gl = -exp(aLog[c]) * sp;
        if (packedControls) {
            betas[size_t(m) * abCols + p.vHeads + c] = gl;
        } else {
            glog[size_t(m) * p.vHeads + c] = gl;
        }
    } else {
        const uint h = c - p.vHeads;
        const float bt = 1.0f / (1.0f + exp(-vx));
        if (packedControls) {
            betas[size_t(m) * abCols + h] = bt;
        } else {
            betas[size_t(m) * p.vHeads + h] = bt;
        }
    }
}
