// qwgemm_swar_a16.metal — Per-row INT8 quantizer and direct W*A16 GEMV/SwiGLU/argmax for SWAR_W3.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_swar_tile16.metalh"
using namespace metal;

kernel void qwg_quant_a8_perrow(
    device const void* X    [[buffer(0)]],
    device int8_t*     Xq   [[buffer(1)]],
    device float*      Xsc  [[buffer(2)]],
    constant uint4&    mksf [[buffer(3)]],
    uint m    [[threadgroup_position_in_grid]],
    uint sgi  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint M = mksf.x, K = mksf.y, xStride = mksf.z, flags = mksf.w;
    if (m >= M) return;
    const bool inF32 = (flags & 1u) != 0u;
    const bool doFwht = (flags & 2u) != 0u;
    device int8_t* xqRow = Xq + size_t(m) * K;
    threadgroup float tgMax[8];

    float lm = 0.0f;
    if (doFwht) {
        const uint nChunks = K >> 5u;
        for (uint c = sgi; c < nChunks; c += 8u) {
            const uint k = (c << 5u) + lane;
            const float raw = inF32
                ? ((device const float*)X)[size_t(m) * xStride + k]
                : float(((device const half*)X)[size_t(m) * xStride + k]);
            const float v = qwg_fwht32_lane_always_f32(raw, lane);
            lm = fmax(lm, qw_finite_abs(v));
        }
    } else {
        const uint kVecs = K >> 2u;
        for (uint kv = sgi * 32u + lane; kv < kVecs; kv += 256u) {
            const uint k = kv << 2u;
            const float4 f0 = inF32
                ? *(device const float4*)((device const float*)X + size_t(m) * xStride + k)
                : float4(*(device const half4*)((device const half*)X + size_t(m) * xStride + k));
            const float vMax = fmax(fmax(qw_finite_abs(f0.x), qw_finite_abs(f0.y)),
                                    fmax(qw_finite_abs(f0.z), qw_finite_abs(f0.w)));
            lm = fmax(lm, vMax);
        }
    }
    const float sgM = simd_max(lm);
    if (lane == 0u) tgMax[sgi] = sgM;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float rowMax = max(
        max(max(tgMax[0], tgMax[1]), max(tgMax[2], tgMax[3])),
        max(max(tgMax[4], tgMax[5]), max(tgMax[6], tgMax[7]))
    );
    const float sc = float(half(fmax(rowMax / 127.0f, 5.96046448e-8f)));
    const float invSc = 1.0f / sc;

    if (doFwht) {
        const uint nChunks = K >> 5u;
        for (uint c = sgi; c < nChunks; c += 8u) {
            const uint k = (c << 5u) + lane;
            const float raw = inF32
                ? ((device const float*)X)[size_t(m) * xStride + k]
                : float(((device const half*)X)[size_t(m) * xStride + k]);
            const float v = qwg_fwht32_lane_always_f32(raw, lane);
            xqRow[k] = qw_q8_quant_rint_i8(v, invSc);
        }
    } else {
        const uint kVecs = K >> 2u;
        for (uint kv = sgi * 32u + lane; kv < kVecs; kv += 256u) {
            const uint k = kv << 2u;
            const float4 f0 = inF32
                ? *(device const float4*)((device const float*)X + size_t(m) * xStride + k)
                : float4(*(device const half4*)((device const half*)X + size_t(m) * xStride + k));
            const char4 q0 = char4(
                qw_q8_quant_rint_i8(f0.x, invSc), qw_q8_quant_rint_i8(f0.y, invSc),
                qw_q8_quant_rint_i8(f0.z, invSc), qw_q8_quant_rint_i8(f0.w, invSc)
            );
            *(device char4*)(xqRow + k) = q0;
        }
    }
    if (sgi == 0u && lane == 0u) Xsc[m] = sc;
}

template <bool IN_F32>
METAL_FUNC float2 qw_swar3_a16_dot_range(
    device const Tile16_SWAR_W3_K64* tiles,
    device const void* xRow,
    uint gStart, uint gEnd, uint lane, uint fn)
{
    float acc0 = 0.0f, acc1 = 0.0f;
    if (gStart < gEnd) {
        uint st = (gStart > 0u) ? qw_swar_bswap32(tiles[gStart - 1u].c1[lane]) : 0u;
        uint pk0 = tiles[gStart].c0[lane];
        uint pk1 = tiles[gStart].c1[lane];
        uint f = tiles[gStart].fine[lane];
        _Pragma("clang loop unroll(disable)")
        for (uint g = gStart; g < gEnd; ++g) {
            uint npk0 = 0u, npk1 = 0u, nf = 0u;
            if (g + 1u < gEnd) {
                npk0 = tiles[g + 1u].c0[lane];
                npk1 = tiles[g + 1u].c1[lane];
                nf = tiles[g + 1u].fine[lane];
            }
            const size_t kBase = size_t(g) * 64u + fn;
            float4 x0, x1, x2, x3;
            if constexpr (IN_F32) {
                device const float* xf = (device const float*)xRow + kBase;
                x0 = *(device const float4*)(xf);
                x1 = *(device const float4*)(xf + 16u);
                x2 = *(device const float4*)(xf + 32u);
                x3 = *(device const float4*)(xf + 48u);
            } else {
                device const half* xh = (device const half*)xRow + kBase;
                x0 = float4(*(device const half4*)(xh));
                x1 = float4(*(device const half4*)(xh + 16u));
                x2 = float4(*(device const half4*)(xh + 32u));
                x3 = float4(*(device const half4*)(xh + 48u));
            }
            const uint4 qA = qw_swar_w3_unpack_sub_s8(st, pk0, f);
            const uint4 qB = qw_swar_w3_unpack_sub_s8(st, pk1, f >> 4u);
            acc0 += dot(float4(as_type<char4>(qA.x)), x0) + dot(float4(as_type<char4>(qA.z)), x1)
                  + dot(float4(as_type<char4>(qB.x)), x2) + dot(float4(as_type<char4>(qB.z)), x3);
            acc1 += dot(float4(as_type<char4>(qA.y)), x0) + dot(float4(as_type<char4>(qA.w)), x1)
                  + dot(float4(as_type<char4>(qB.y)), x2) + dot(float4(as_type<char4>(qB.w)), x3);
            pk0 = npk0; pk1 = npk1; f = nf;
        }
    }
    acc0 += simd_shuffle_xor(acc0, ushort(1));
    acc0 += simd_shuffle_xor(acc0, ushort(8));
    acc1 += simd_shuffle_xor(acc1, ushort(1));
    acc1 += simd_shuffle_xor(acc1, ushort(8));
    return float2(acc0, acc1);
}

template <bool IN_F32>
METAL_FUNC float4 qw_swar3_a16_gu_range(
    device const Tile16_SWAR_W3_K64* tilesG,
    device const Tile16_SWAR_W3_K64* tilesU,
    device const void* xRow,
    uint gStart, uint gEnd, uint lane, uint fn)
{
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    if (gStart < gEnd) {
        uint stG = (gStart > 0u) ? qw_swar_bswap32(tilesG[gStart - 1u].c1[lane]) : 0u;
        uint stU = (gStart > 0u) ? qw_swar_bswap32(tilesU[gStart - 1u].c1[lane]) : 0u;
        _Pragma("clang loop unroll(disable)")
        for (uint g = gStart; g < gEnd; ++g) {
            const size_t kBase = size_t(g) * 64u + fn;
            float4 x0, x1, x2, x3;
            if constexpr (IN_F32) {
                device const float* xf = (device const float*)xRow + kBase;
                x0 = *(device const float4*)(xf);
                x1 = *(device const float4*)(xf + 16u);
                x2 = *(device const float4*)(xf + 32u);
                x3 = *(device const float4*)(xf + 48u);
            } else {
                device const half* xh = (device const half*)xRow + kBase;
                x0 = float4(*(device const half4*)(xh));
                x1 = float4(*(device const half4*)(xh + 16u));
                x2 = float4(*(device const half4*)(xh + 32u));
                x3 = float4(*(device const half4*)(xh + 48u));
            }
            const uint fG = tilesG[g].fine[lane];
            const uint4 qGA = qw_swar_w3_unpack_sub_s8(stG, tilesG[g].c0[lane], fG);
            const uint4 qGB = qw_swar_w3_unpack_sub_s8(stG, tilesG[g].c1[lane], fG >> 4u);
            g0 += dot(float4(as_type<char4>(qGA.x)), x0) + dot(float4(as_type<char4>(qGA.z)), x1)
                + dot(float4(as_type<char4>(qGB.x)), x2) + dot(float4(as_type<char4>(qGB.z)), x3);
            g1 += dot(float4(as_type<char4>(qGA.y)), x0) + dot(float4(as_type<char4>(qGA.w)), x1)
                + dot(float4(as_type<char4>(qGB.y)), x2) + dot(float4(as_type<char4>(qGB.w)), x3);

            const uint fU = tilesU[g].fine[lane];
            const uint4 qUA = qw_swar_w3_unpack_sub_s8(stU, tilesU[g].c0[lane], fU);
            const uint4 qUB = qw_swar_w3_unpack_sub_s8(stU, tilesU[g].c1[lane], fU >> 4u);
            u0 += dot(float4(as_type<char4>(qUA.x)), x0) + dot(float4(as_type<char4>(qUA.z)), x1)
                + dot(float4(as_type<char4>(qUB.x)), x2) + dot(float4(as_type<char4>(qUB.z)), x3);
            u1 += dot(float4(as_type<char4>(qUA.y)), x0) + dot(float4(as_type<char4>(qUA.w)), x1)
                + dot(float4(as_type<char4>(qUB.y)), x2) + dot(float4(as_type<char4>(qUB.w)), x3);
        }
    }
    g0 += simd_shuffle_xor(g0, ushort(1)); g0 += simd_shuffle_xor(g0, ushort(8));
    g1 += simd_shuffle_xor(g1, ushort(1)); g1 += simd_shuffle_xor(g1, ushort(8));
    u0 += simd_shuffle_xor(u0, ushort(1)); u0 += simd_shuffle_xor(u0, ushort(8));
    u1 += simd_shuffle_xor(u1, ushort(1)); u1 += simd_shuffle_xor(u1, ushort(8));
    return float4(g0, g1, u0, u1);
}

kernel void qwg_gemv_swar3_a16(
    device const uchar*      W [[buffer(0)]],
    device const void*       X [[buffer(1)]],
    device void*             Y [[buffer(2)]],
    constant QWSWARA16Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint m = tgid.y, bt = tgid.x, n0 = bt << 4u;
    if (m >= p.M || n0 >= p.N) return;
    const uint Kg = p.K >> 6u;
    const size_t stripOff = size_t(bt) * qw_swar_w3_strip_bytes(p.K);
    device const float* sRow = qw_swar_strip_srow(W, stripOff);
    device const Tile16_SWAR_W3_K64* tiles = qw_swar_strip_tiles(W, stripOff);

    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const uint gStart = (Kg * sgid) >> 2u;
    const uint gEnd = (Kg * (sgid + 1u)) >> 2u;
    const bool inF32 = (p.flags & 0x200u) != 0u;
    device const void* xRow = inF32
        ? (device const void*)((device const float*)X + size_t(m) * p.xStride)
        : (device const void*)((device const half*)X + size_t(m) * p.xStride);
    const float2 res = inF32
        ? qw_swar3_a16_dot_range<true>(tiles, xRow, gStart, gEnd, lane, fn)
        : qw_swar3_a16_dot_range<false>(tiles, xRow, gStart, gEnd, lane, fn);

    threadgroup float tgPart[64];
    if (fn == 0u) {
        tgPart[sgid * 16u + fm] = res.x;
        tgPart[sgid * 16u + fm + 8u] = res.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && fn == 0u) {
        const float r0 = ((tgPart[fm] + tgPart[16u + fm]) + (tgPart[32u + fm] + tgPart[48u + fm])) * sRow[fm];
        const float r1 = ((tgPart[8u + fm] + tgPart[24u + fm]) + (tgPart[40u + fm] + tgPart[56u + fm])) * sRow[fm + 8u];
        const uint epi = p.flags & 0xFFu;
        const float v0 = (epi != 0u) ? qw_w4a8_apply_epilogue(r0, epi, p.scale, p.logitScale, p.softcap) : r0;
        const float v1 = (epi != 0u) ? qw_w4a8_apply_epilogue(r1, epi, p.scale, p.logitScale, p.softcap) : r1;
        const size_t yBase = size_t(m) * p.yStride;
        if ((p.flags & 0x100u) != 0u) {
            device float* y32 = (device float*)Y + yBase;
            if (n0 + fm < p.N) y32[n0 + fm] = v0;
            if (n0 + fm + 8u < p.N) y32[n0 + fm + 8u] = v1;
        } else if ((p.flags & 0x400u) != 0u) {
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

kernel void qwg_gemv_swar3_a16_m4(
    device const uchar*      W [[buffer(0)]],
    device const void*       X [[buffer(1)]],
    device void*             Y [[buffer(2)]],
    constant QWSWARA16Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint mBase = tgid.y * 4u, bt = tgid.x, n0 = bt << 4u;
    if (mBase >= p.M || n0 >= p.N) return;
    const uint validM = min(4u, p.M - mBase);
    const uint Kg = p.K >> 6u;
    const size_t stripOff = size_t(bt) * qw_swar_w3_strip_bytes(p.K);
    device const float* sRow = qw_swar_strip_srow(W, stripOff);
    device const Tile16_SWAR_W3_K64* tiles = qw_swar_strip_tiles(W, stripOff);

    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const uint gStart = (Kg * sgid) >> 2u;
    const uint gEnd = (Kg * (sgid + 1u)) >> 2u;
    const bool inF32 = (p.flags & 0x200u) != 0u;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (gStart < gEnd) {
        uint st = (gStart > 0u) ? qw_swar_bswap32(tiles[gStart - 1u].c1[lane]) : 0u;
        for (uint g = gStart; g < gEnd; ++g) {
            const uint f = tiles[g].fine[lane];
            const uint4 qA = qw_swar_w3_unpack_sub_s8(st, tiles[g].c0[lane], f);
            const uint4 qB = qw_swar_w3_unpack_sub_s8(st, tiles[g].c1[lane], f >> 4u);
            const float4 wA0 = float4(as_type<char4>(qA.x)), wA1 = float4(as_type<char4>(qA.y));
            const float4 wA2 = float4(as_type<char4>(qA.z)), wA3 = float4(as_type<char4>(qA.w));
            const float4 wB0 = float4(as_type<char4>(qB.x)), wB1 = float4(as_type<char4>(qB.y));
            const float4 wB2 = float4(as_type<char4>(qB.z)), wB3 = float4(as_type<char4>(qB.w));
            const size_t kBase = size_t(g) * 64u + fn;
            for (uint r = 0u; r < validM; ++r) {
                float4 x0, x1, x2, x3;
                if (inF32) {
                    device const float* xf = (device const float*)X + size_t(mBase + r) * p.xStride + kBase;
                    x0 = *(device const float4*)(xf);       x1 = *(device const float4*)(xf + 16u);
                    x2 = *(device const float4*)(xf + 32u); x3 = *(device const float4*)(xf + 48u);
                } else {
                    device const half* xh = (device const half*)X + size_t(mBase + r) * p.xStride + kBase;
                    x0 = float4(*(device const half4*)(xh));       x1 = float4(*(device const half4*)(xh + 16u));
                    x2 = float4(*(device const half4*)(xh + 32u)); x3 = float4(*(device const half4*)(xh + 48u));
                }
                acc0[r] += dot(wA0, x0) + dot(wA2, x1) + dot(wB0, x2) + dot(wB2, x3);
                acc1[r] += dot(wA1, x0) + dot(wA3, x1) + dot(wB1, x2) + dot(wB3, x3);
            }
        }
    }
    threadgroup float tgPart[256];
    for (uint r = 0u; r < 4u; ++r) {
        acc0[r] += simd_shuffle_xor(acc0[r], ushort(1));
        acc0[r] += simd_shuffle_xor(acc0[r], ushort(8));
        acc1[r] += simd_shuffle_xor(acc1[r], ushort(1));
        acc1[r] += simd_shuffle_xor(acc1[r], ushort(8));
        if (fn == 0u) {
            tgPart[r * 64u + sgid * 16u + fm] = acc0[r];
            tgPart[r * 64u + sgid * 16u + fm + 8u] = acc1[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && fn == 0u) {
        const uint epi = p.flags & 0xFFu;
        const float sw0 = sRow[fm], sw1 = sRow[fm + 8u];
        for (uint r = 0u; r < validM; ++r) {
            const uint base = r * 64u;
            const float s0 = ((tgPart[base + fm] + tgPart[base + 16u + fm]) + (tgPart[base + 32u + fm] + tgPart[base + 48u + fm])) * sw0;
            const float s1 = ((tgPart[base + 8u + fm] + tgPart[base + 24u + fm]) + (tgPart[base + 40u + fm] + tgPart[base + 56u + fm])) * sw1;
            const float v0 = (epi != 0u) ? qw_w4a8_apply_epilogue(s0, epi, p.scale, p.logitScale, p.softcap) : s0;
            const float v1 = (epi != 0u) ? qw_w4a8_apply_epilogue(s1, epi, p.scale, p.logitScale, p.softcap) : s1;
            const size_t yBase = size_t(mBase + r) * p.yStride;
            if ((p.flags & 0x100u) != 0u) {
                device float* y32 = (device float*)Y + yBase;
                if (n0 + fm < p.N) y32[n0 + fm] = v0;
                if (n0 + fm + 8u < p.N) y32[n0 + fm + 8u] = v1;
            } else if ((p.flags & 0x400u) != 0u) {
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
}

kernel void qwg_gemv_swar3_a16_swiglu(
    device const uchar*           W [[buffer(0)]],
    device const void*            X [[buffer(1)]],
    device half*                  Y [[buffer(2)]],
    constant QWSWARA16SwiGLUParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint m = tgid.y;
    const uint nTiles = QW_SWIGLU_ROTATE_OUT ? 2u : 1u;
    const uint n0 = tgid.x * (QW_SWIGLU_ROTATE_OUT ? 32u : 16u);
    if (m >= p.M || n0 >= p.I) return;
    const uint Kg = p.K >> 6u;
    const size_t stripBytes = qw_swar_w3_strip_bytes(p.K);
    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const uint gStart = (Kg * sgid) >> 2u;
    const uint gEnd = (Kg * (sgid + 1u)) >> 2u;
    const bool inF32 = (p.flags & 0x200u) != 0u;
    device const void* xRow = inF32
        ? (device const void*)((device const float*)X + size_t(m) * p.xStride)
        : (device const void*)((device const half*)X + size_t(m) * p.xStride);

    threadgroup float tgPart[256];
    for (uint nt = 0u; nt < nTiles; ++nt) {
        const uint colBase = n0 + nt * 16u;
        const size_t gOff = size_t(colBase >> 4u) * stripBytes;
        const size_t uOff = size_t((p.I + colBase) >> 4u) * stripBytes;
        const float4 res = inF32
            ? qw_swar3_a16_gu_range<true>(qw_swar_strip_tiles(W, gOff), qw_swar_strip_tiles(W, uOff), xRow, gStart, gEnd, lane, fn)
            : qw_swar3_a16_gu_range<false>(qw_swar_strip_tiles(W, gOff), qw_swar_strip_tiles(W, uOff), xRow, gStart, gEnd, lane, fn);
        if (fn == 0u) {
            const uint base = nt * 128u + sgid * 16u;
            tgPart[base + fm] = res.x;
            tgPart[base + fm + 8u] = res.y;
            tgPart[base + 64u + fm] = res.z;
            tgPart[base + 64u + fm + 8u] = res.w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (QW_SWIGLU_ROTATE_OUT) {
        if (sgid == 0u && fn == 0u) {
            for (uint nt = 0u; nt < 2u; ++nt) {
                const uint colBase = n0 + nt * 16u;
                const size_t gOff = size_t(colBase >> 4u) * stripBytes;
                const size_t uOff = size_t((p.I + colBase) >> 4u) * stripBytes;
                device const float* gs = qw_swar_strip_srow(W, gOff);
                device const float* us = qw_swar_strip_srow(W, uOff);
                const uint b = nt * 128u;
                const float g0 = ((tgPart[b + fm] + tgPart[b + 16u + fm]) + (tgPart[b + 32u + fm] + tgPart[b + 48u + fm])) * gs[fm];
                const float g1 = ((tgPart[b + 8u + fm] + tgPart[b + 24u + fm]) + (tgPart[b + 40u + fm] + tgPart[b + 56u + fm])) * gs[fm + 8u];
                const float u0 = ((tgPart[b + 64u + fm] + tgPart[b + 80u + fm]) + (tgPart[b + 96u + fm] + tgPart[b + 112u + fm])) * us[fm];
                const float u1 = ((tgPart[b + 72u + fm] + tgPart[b + 88u + fm]) + (tgPart[b + 104u + fm] + tgPart[b + 120u + fm])) * us[fm + 8u];
                tgPart[nt * 16u + fm] = (colBase + fm < p.I) ? qwg_swiglu_mul(g0, u0) : 0.0f;
                tgPart[nt * 16u + fm + 8u] = (colBase + fm + 8u < p.I) ? qwg_swiglu_mul(g1, u1) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            const float rot = qwg_fwht32_lane_always_f32(tgPart[lane], lane);
            if (n0 + lane < p.I) Y[size_t(m) * p.yStride + n0 + lane] = half(rot);
        }
    } else if (sgid == 0u && fn == 0u) {
        const size_t gOff = size_t(n0 >> 4u) * stripBytes;
        const size_t uOff = size_t((p.I + n0) >> 4u) * stripBytes;
        device const float* gs = qw_swar_strip_srow(W, gOff);
        device const float* us = qw_swar_strip_srow(W, uOff);
        const float g0 = ((tgPart[fm] + tgPart[16u + fm]) + (tgPart[32u + fm] + tgPart[48u + fm])) * gs[fm];
        const float g1 = ((tgPart[8u + fm] + tgPart[24u + fm]) + (tgPart[40u + fm] + tgPart[56u + fm])) * gs[fm + 8u];
        const float u0 = ((tgPart[64u + fm] + tgPart[80u + fm]) + (tgPart[96u + fm] + tgPart[112u + fm])) * us[fm];
        const float u1 = ((tgPart[72u + fm] + tgPart[88u + fm]) + (tgPart[104u + fm] + tgPart[120u + fm])) * us[fm + 8u];
        device half* outRow = Y + size_t(m) * p.yStride;
        if (n0 + fm < p.I) outRow[n0 + fm] = half(qwg_swiglu_mul(g0, u0));
        if (n0 + fm + 8u < p.I) outRow[n0 + fm + 8u] = half(qwg_swiglu_mul(g1, u1));
    }
}

kernel void qwg_gemv_swar3_a16_m4_swiglu(
    device const uchar*           W [[buffer(0)]],
    device const void*            X [[buffer(1)]],
    device half*                  Y [[buffer(2)]],
    constant QWSWARA16SwiGLUParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint mBase = tgid.y * 4u;
    const uint nTiles = QW_SWIGLU_ROTATE_OUT ? 2u : 1u;
    const uint n0 = tgid.x * (QW_SWIGLU_ROTATE_OUT ? 32u : 16u);
    if (mBase >= p.M || n0 >= p.I) return;
    const uint validM = min(4u, p.M - mBase);
    const uint Kg = p.K >> 6u;
    const size_t stripBytes = qw_swar_w3_strip_bytes(p.K);
    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const uint gStart = (Kg * sgid) >> 2u;
    const uint gEnd = (Kg * (sgid + 1u)) >> 2u;
    const bool inF32 = (p.flags & 0x200u) != 0u;

    threadgroup float tgPart[1024];
    for (uint r = 0u; r < validM; ++r) {
        device const void* xRow = inF32
            ? (device const void*)((device const float*)X + size_t(mBase + r) * p.xStride)
            : (device const void*)((device const half*)X + size_t(mBase + r) * p.xStride);
        for (uint nt = 0u; nt < nTiles; ++nt) {
            const uint colBase = n0 + nt * 16u;
            const size_t gOff = size_t(colBase >> 4u) * stripBytes;
            const size_t uOff = size_t((p.I + colBase) >> 4u) * stripBytes;
            const float4 res = inF32
                ? qw_swar3_a16_gu_range<true>(qw_swar_strip_tiles(W, gOff), qw_swar_strip_tiles(W, uOff), xRow, gStart, gEnd, lane, fn)
                : qw_swar3_a16_gu_range<false>(qw_swar_strip_tiles(W, gOff), qw_swar_strip_tiles(W, uOff), xRow, gStart, gEnd, lane, fn);
            if (fn == 0u) {
                const uint base = r * 256u + nt * 128u + sgid * 16u;
                tgPart[base + fm] = res.x;
                tgPart[base + fm + 8u] = res.y;
                tgPart[base + 64u + fm] = res.z;
                tgPart[base + 64u + fm + 8u] = res.w;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (QW_SWIGLU_ROTATE_OUT) {
        if (sgid == 0u && fn == 0u) {
            for (uint r = 0u; r < validM; ++r) {
                for (uint nt = 0u; nt < 2u; ++nt) {
                    const uint colBase = n0 + nt * 16u;
                    const size_t gOff = size_t(colBase >> 4u) * stripBytes;
                    const size_t uOff = size_t((p.I + colBase) >> 4u) * stripBytes;
                    device const float* gs = qw_swar_strip_srow(W, gOff);
                    device const float* us = qw_swar_strip_srow(W, uOff);
                    const uint b = r * 256u + nt * 128u;
                    const float g0 = ((tgPart[b + fm] + tgPart[b + 16u + fm]) + (tgPart[b + 32u + fm] + tgPart[b + 48u + fm])) * gs[fm];
                    const float g1 = ((tgPart[b + 8u + fm] + tgPart[b + 24u + fm]) + (tgPart[b + 40u + fm] + tgPart[b + 56u + fm])) * gs[fm + 8u];
                    const float u0 = ((tgPart[b + 64u + fm] + tgPart[b + 80u + fm]) + (tgPart[b + 96u + fm] + tgPart[b + 112u + fm])) * us[fm];
                    const float u1 = ((tgPart[b + 72u + fm] + tgPart[b + 88u + fm]) + (tgPart[b + 104u + fm] + tgPart[b + 120u + fm])) * us[fm + 8u];
                    tgPart[r * 32u + nt * 16u + fm] = (colBase + fm < p.I) ? qwg_swiglu_mul(g0, u0) : 0.0f;
                    tgPart[r * 32u + nt * 16u + fm + 8u] = (colBase + fm + 8u < p.I) ? qwg_swiglu_mul(g1, u1) : 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = sgid; r < validM; r += 4u) {
            const float rot = qwg_fwht32_lane_always_f32(tgPart[r * 32u + lane], lane);
            if (n0 + lane < p.I) Y[size_t(mBase + r) * p.yStride + n0 + lane] = half(rot);
        }
    } else if (sgid == 0u && fn == 0u) {
        const size_t gOff = size_t(n0 >> 4u) * stripBytes;
        const size_t uOff = size_t((p.I + n0) >> 4u) * stripBytes;
        device const float* gs = qw_swar_strip_srow(W, gOff);
        device const float* us = qw_swar_strip_srow(W, uOff);
        for (uint r = 0u; r < validM; ++r) {
            const uint b = r * 256u;
            const float g0 = ((tgPart[b + fm] + tgPart[b + 16u + fm]) + (tgPart[b + 32u + fm] + tgPart[b + 48u + fm])) * gs[fm];
            const float g1 = ((tgPart[b + 8u + fm] + tgPart[b + 24u + fm]) + (tgPart[b + 40u + fm] + tgPart[b + 56u + fm])) * gs[fm + 8u];
            const float u0 = ((tgPart[b + 64u + fm] + tgPart[b + 80u + fm]) + (tgPart[b + 96u + fm] + tgPart[b + 112u + fm])) * us[fm];
            const float u1 = ((tgPart[b + 72u + fm] + tgPart[b + 88u + fm]) + (tgPart[b + 104u + fm] + tgPart[b + 120u + fm])) * us[fm + 8u];
            device half* outRow = Y + size_t(mBase + r) * p.yStride;
            if (n0 + fm < p.I) outRow[n0 + fm] = half(qwg_swiglu_mul(g0, u0));
            if (n0 + fm + 8u < p.I) outRow[n0 + fm + 8u] = half(qwg_swiglu_mul(g1, u1));
        }
    }
}

kernel void qwg_head_swar3_a16_argmax(
    device const uchar*      W      [[buffer(0)]],
    device const void*       X      [[buffer(1)]],
    device float*            Y      [[buffer(2)]],
    device uint*             keysHi [[buffer(3)]],
    device uint*             keysLo [[buffer(4)]],
    constant QWSWARA16Params& p     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint m = tgid.y;
    const uint nStart = tgid.x * 64u;
    if (m >= p.M || nStart >= p.N) return;
    const uint Kg = p.K >> 6u;
    const size_t stripBytes = qw_swar_w3_strip_bytes(p.K);
    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const bool inF32 = (p.flags & 0x200u) != 0u;
    const bool writeLogits = (p.flags & 0x800u) != 0u;
    const uint epi = p.flags & 0xFFu;
    device const void* xRow = inF32
        ? (device const void*)((device const float*)X + size_t(m) * p.xStride)
        : (device const void*)((device const half*)X + size_t(m) * p.xStride);

    const uint bt = (nStart >> 4u) + sgid;
    const uint col0 = bt << 4u;
    uint bh = 0u, bl = 0u;
    if (col0 < p.N) {
        const size_t stripOff = size_t(bt) * stripBytes;
        device const float* sRow = qw_swar_strip_srow(W, stripOff);
        device const Tile16_SWAR_W3_K64* tiles = qw_swar_strip_tiles(W, stripOff);
        const float2 res = inF32
            ? qw_swar3_a16_dot_range<true>(tiles, xRow, 0u, Kg, lane, fn)
            : qw_swar3_a16_dot_range<false>(tiles, xRow, 0u, Kg, lane, fn);
        if (fn == 0u) {
            const float v0 = (epi != 0u) ? qw_w4a8_apply_epilogue(res.x * sRow[fm], epi, p.scale, p.logitScale, p.softcap) : res.x * sRow[fm];
            const float v1 = (epi != 0u) ? qw_w4a8_apply_epilogue(res.y * sRow[fm + 8u], epi, p.scale, p.logitScale, p.softcap) : res.y * sRow[fm + 8u];
            if (col0 + fm < p.N) {
                if (writeLogits) Y[size_t(m) * p.yStride + col0 + fm] = v0;
                qw_w4a8_argmax_step(v0, col0 + fm, bh, bl);
            }
            if (col0 + fm + 8u < p.N) {
                if (writeLogits) Y[size_t(m) * p.yStride + col0 + fm + 8u] = v1;
                qw_w4a8_argmax_step(v1, col0 + fm + 8u, bh, bl);
            }
        }
    }
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        const uint oh = simd_shuffle_xor(bh, off);
        const uint ol = simd_shuffle_xor(bl, off);
        if (oh > bh || (oh == bh && ol > bl)) { bh = oh; bl = ol; }
    }
    threadgroup uint tgHi[4], tgLo[4];
    if (lane == 0u) { tgHi[sgid] = bh; tgLo[sgid] = bl; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && lane == 0u) {
        uint fhi = tgHi[0], flo = tgLo[0];
        for (uint i = 1u; i < 4u; ++i) {
            if (tgHi[i] > fhi || (tgHi[i] == fhi && tgLo[i] > flo)) { fhi = tgHi[i]; flo = tgLo[i]; }
        }
        const uint nSlots = (p.N + 63u) / 64u;
        keysHi[size_t(m) * nSlots + tgid.x] = fhi;
        keysLo[size_t(m) * nSlots + tgid.x] = flo;
    }
}

kernel void qwg_head_swar3_a16_m4_argmax(
    device const uchar*      W      [[buffer(0)]],
    device const void*       X      [[buffer(1)]],
    device float*            Y      [[buffer(2)]],
    device uint*             keysHi [[buffer(3)]],
    device uint*             keysLo [[buffer(4)]],
    constant QWSWARA16Params& p     [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid  [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint m = tgid.y;
    if (m >= p.M) return;
    const uint nStart = tgid.x * 64u;
    if (nStart >= p.N) return;
    const uint Kg = p.K >> 6u;
    const size_t stripBytes = qw_swar_w3_strip_bytes(p.K);
    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const bool inF32 = (p.flags & 0x200u) != 0u;
    const bool writeLogits = (p.flags & 0x800u) != 0u;
    const uint epi = p.flags & 0xFFu;
    device const void* xRow = inF32
        ? (device const void*)((device const float*)X + size_t(m) * p.xStride)
        : (device const void*)((device const half*)X + size_t(m) * p.xStride);

    const uint bt = (nStart >> 4u) + sgid;
    const uint col0 = bt << 4u;
    uint bh = 0u, bl = 0u;
    if (col0 < p.N) {
        const size_t stripOff = size_t(bt) * stripBytes;
        device const float* sRow = qw_swar_strip_srow(W, stripOff);
        device const Tile16_SWAR_W3_K64* tiles = qw_swar_strip_tiles(W, stripOff);
        const float2 res = inF32
            ? qw_swar3_a16_dot_range<true>(tiles, xRow, 0u, Kg, lane, fn)
            : qw_swar3_a16_dot_range<false>(tiles, xRow, 0u, Kg, lane, fn);
        if (fn == 0u) {
            const float v0 = (epi != 0u) ? qw_w4a8_apply_epilogue(res.x * sRow[fm], epi, p.scale, p.logitScale, p.softcap) : res.x * sRow[fm];
            const float v1 = (epi != 0u) ? qw_w4a8_apply_epilogue(res.y * sRow[fm + 8u], epi, p.scale, p.logitScale, p.softcap) : res.y * sRow[fm + 8u];
            if (col0 + fm < p.N) {
                if (writeLogits) Y[size_t(m) * p.yStride + col0 + fm] = v0;
                qw_w4a8_argmax_step(v0, col0 + fm, bh, bl);
            }
            if (col0 + fm + 8u < p.N) {
                if (writeLogits) Y[size_t(m) * p.yStride + col0 + fm + 8u] = v1;
                qw_w4a8_argmax_step(v1, col0 + fm + 8u, bh, bl);
            }
        }
    }
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        const uint oh = simd_shuffle_xor(bh, off);
        const uint ol = simd_shuffle_xor(bl, off);
        if (oh > bh || (oh == bh && ol > bl)) { bh = oh; bl = ol; }
    }
    threadgroup uint tgHi[4], tgLo[4];
    if (lane == 0u) { tgHi[sgid] = bh; tgLo[sgid] = bl; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && lane == 0u) {
        uint fhi = tgHi[0], flo = tgLo[0];
        for (uint i = 1u; i < 4u; ++i) {
            if (tgHi[i] > fhi || (tgHi[i] == fhi && tgLo[i] > flo)) { fhi = tgHi[i]; flo = tgLo[i]; }
        }
        const uint nSlots = (p.N + 63u) / 64u;
        keysHi[size_t(m) * nSlots + tgid.x] = fhi;
        keysLo[size_t(m) * nSlots + tgid.x] = flo;
    }
}
