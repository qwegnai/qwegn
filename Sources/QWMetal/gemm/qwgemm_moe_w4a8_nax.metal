// qwgemm_moe_w4a8_nax.metal — Metal 4 INT8 NAX grouped-tile MoE W4A8 (G64/G128/G256) kernels.
#if !defined(QW_DISABLE_NAX)
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || (__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200)
#error "Metal 4 NAX MoE W4A8 kernels require -mmacosx-version-min=26.2 or newer (Law 29)"
#endif

#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_gemm_nax.metalh"
#include "../include/qw_w4a8_tile16.metalh"
#include "../include/qw_moe_tile.metalh"
#include "../include/qw_weight_basis.metalh"
using namespace metal;

struct QWNaxGroupedW4A8Params {
    uint experts;
    uint n;
    uint k;
    uint blocksPerRow;
    uint rowTiles;
    uint colTiles;
};

static inline int8_t qw_moe_a8_rint(float v, float invSc) {
    return qw_is_finite_bits(v) ? int8_t(clamp(rint(v * invSc), -127.0f, 127.0f)) : int8_t(0);
}

static inline float qw_moe_a8_fabs(float v) {
    return qw_is_finite_bits(v) ? fabs(v) : 0.0f;
}

template <uint SUBS>
METAL_FUNC void qw_moe_quant_group_tg(
    device const half* X,
    device const int32_t* sortedTok,
    uint hasGather,
    uint rowBase,
    uint validM,
    uint bm,
    uint K,
    uint g,
    uint sgid,
    uint lane,
    threadgroup int8_t* tgXq,
    threadgroup float* tgXsc,
    threadgroup float* tgXsum)
{
    constexpr uint GRP = SUBS * 32u;
    const uint kOff = g * GRP;
    for (uint r = sgid; r < bm; r += 4u) {
        threadgroup int8_t* dst = tgXq + r * GRP;
        if (r >= validM) {
            if constexpr (SUBS == 2u) {
                *(threadgroup char2*)(dst + lane * 2u) = char2(0);
            } else if constexpr (SUBS == 4u) {
                *(threadgroup char4*)(dst + lane * 4u) = char4(0);
            } else {
                *(threadgroup char4*)(dst + lane * 8u) = char4(0);
                *(threadgroup char4*)(dst + lane * 8u + 4u) = char4(0);
            }
            if (lane == 0u) {
                tgXsc[r] = 0.0f;
                tgXsum[r] = 0.0f;
            }
            continue;
        }
        const int tok = (hasGather != 0u) ? sortedTok[rowBase + r] : int(rowBase + r);
        if (tok < 0) {
            if constexpr (SUBS == 2u) {
                *(threadgroup char2*)(dst + lane * 2u) = char2(0);
            } else if constexpr (SUBS == 4u) {
                *(threadgroup char4*)(dst + lane * 4u) = char4(0);
            } else {
                *(threadgroup char4*)(dst + lane * 8u) = char4(0);
                *(threadgroup char4*)(dst + lane * 8u + 4u) = char4(0);
            }
            if (lane == 0u) {
                tgXsc[r] = 0.0f;
                tgXsum[r] = 0.0f;
            }
            continue;
        }
        device const half* src = X + size_t(tok) * K + kOff;
        if constexpr (SUBS == 2u) {
            const float2 f0 = float2(*(device const half2*)(src + lane * 2u));
            const float lm = fmax(qw_moe_a8_fabs(f0.x), qw_moe_a8_fabs(f0.y));
            const float sc = float(half(fmax(simd_max(lm) / 127.0f, 5.96046448e-8f)));
            const float invSc = precise::divide(1.0f, sc);
            const char2 q0 = char2(qw_moe_a8_rint(f0.x, invSc), qw_moe_a8_rint(f0.y, invSc));
            *(threadgroup char2*)(dst + lane * 2u) = q0;
            const int sum = simd_sum(int(q0.x) + int(q0.y));
            if (lane == 0u) { tgXsc[r] = sc; tgXsum[r] = float(sum); }
        } else if constexpr (SUBS == 4u) {
            const float4 f0 = float4(*(device const half4*)(src + lane * 4u));
            const float lm = fmax(fmax(qw_moe_a8_fabs(f0.x), qw_moe_a8_fabs(f0.y)),
                                  fmax(qw_moe_a8_fabs(f0.z), qw_moe_a8_fabs(f0.w)));
            const float sc = float(half(fmax(simd_max(lm) / 127.0f, 5.96046448e-8f)));
            const float invSc = precise::divide(1.0f, sc);
            const char4 q0 = char4(qw_moe_a8_rint(f0.x, invSc), qw_moe_a8_rint(f0.y, invSc),
                                   qw_moe_a8_rint(f0.z, invSc), qw_moe_a8_rint(f0.w, invSc));
            *(threadgroup char4*)(dst + lane * 4u) = q0;
            const int sum = simd_sum(int(q0.x) + int(q0.y) + int(q0.z) + int(q0.w));
            if (lane == 0u) { tgXsc[r] = sc; tgXsum[r] = float(sum); }
        } else {
            const float4 f0 = float4(*(device const half4*)(src + lane * 8u));
            const float4 f1 = float4(*(device const half4*)(src + lane * 8u + 4u));
            float lm = fmax(fmax(qw_moe_a8_fabs(f0.x), qw_moe_a8_fabs(f0.y)),
                            fmax(qw_moe_a8_fabs(f0.z), qw_moe_a8_fabs(f0.w)));
            lm = fmax(lm, fmax(fmax(qw_moe_a8_fabs(f1.x), qw_moe_a8_fabs(f1.y)),
                               fmax(qw_moe_a8_fabs(f1.z), qw_moe_a8_fabs(f1.w))));
            const float sc = float(half(fmax(simd_max(lm) / 127.0f, 5.96046448e-8f)));
            const float invSc = precise::divide(1.0f, sc);
            const char4 q0 = char4(qw_moe_a8_rint(f0.x, invSc), qw_moe_a8_rint(f0.y, invSc),
                                   qw_moe_a8_rint(f0.z, invSc), qw_moe_a8_rint(f0.w, invSc));
            const char4 q1 = char4(qw_moe_a8_rint(f1.x, invSc), qw_moe_a8_rint(f1.y, invSc),
                                   qw_moe_a8_rint(f1.z, invSc), qw_moe_a8_rint(f1.w, invSc));
            *(threadgroup char4*)(dst + lane * 8u) = q0;
            *(threadgroup char4*)(dst + lane * 8u + 4u) = q1;
            const int sum = simd_sum(int(q0.x) + int(q0.y) + int(q0.z) + int(q0.w)
                                   + int(q1.x) + int(q1.y) + int(q1.z) + int(q1.w));
            if (lane == 0u) { tgXsc[r] = sc; tgXsum[r] = float(sum); }
        }
    }
}

template <uint BITS, uint SUBS, int TM, int TN>
METAL_FUNC void qw_moe_w4a8_nax_step(
    device const Tile16_IntNAX<BITS, SUBS>* wExp,
    threadgroup const int8_t* tgXq,
    threadgroup const float* tgXsc,
    threadgroup const float* tgXsum,
    uint Kg, uint nTiles, uint g, uint bTileBase, uint tm, uint lane, short2 sc,
    thread NAXTile<float, TM, TN>& Dtile)
{
    constexpr uint GRP = SUBS * 32u;
    NAXTile<int32_t, TM, TN> Iacc;
    Iacc.clear();
    _Pragma("clang loop unroll_count(2)")
    for (uint sub = 0; sub < SUBS; ++sub) {
        NAXTile<int8_t, TM, 2> Atile;
        Atile.template load<int8_t, int(GRP), 1>(tgXq + tm * GRP + sub * 32u);
        NAXTile<int8_t, TN, 2> Btile;
        const_for_loop<0, TN, 1>([&](auto idx_n) {
            const uint bt = bTileBase + idx_n.value;
            if constexpr (BITS == 8u) {
                const uint4 w = (bt < nTiles) ? wExp[size_t(bt) * Kg + g].qs[sub][lane] : uint4(0u);
                Btile.template frag_at<idx_n.value, 0>() = as_type<vec<int8_t, 8>>(uint2(w.x, w.y));
                Btile.template frag_at<idx_n.value, 1>() = as_type<vec<int8_t, 8>>(uint2(w.z, w.w));
            } else {
                const uint2 w = (bt < nTiles) ? wExp[size_t(bt) * Kg + g].qs[sub][lane] : uint2(0u);
                Btile.template frag_at<idx_n.value, 0>() = as_type<vec<int8_t, 8>>(uint2(w.x & 0x0F0F0F0Fu, w.y & 0x0F0F0F0Fu));
                Btile.template frag_at<idx_n.value, 1>() = as_type<vec<int8_t, 8>>(uint2((w.x >> 4u) & 0x0F0F0F0Fu, (w.y >> 4u) & 0x0F0F0F0Fu));
            }
        });
        tile_matmad_nax(Iacc, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{});
    }
    const_for_loop<0, TN, 1>([&](auto idx_n) {
        constexpr short nn = idx_n.value;
        const uint bt = bTileBase + nn;
        const uint4 raw = (bt < nTiles) ? *(device const uint4*)(wExp[size_t(bt) * Kg + g].sb + sc.x) : uint4(0u);
        const half2 h0 = as_type<half2>(raw.x), h1 = as_type<half2>(raw.y);
        const half2 h2 = as_type<half2>(raw.z), h3 = as_type<half2>(raw.w);
        const float sw[4] = {float(h0.x), float(h1.x), float(h2.x), float(h3.x)};
        const float sb[4] = {float(h0.y), float(h1.y), float(h2.y), float(h3.y)};
        _Pragma("clang loop unroll(full)")
        for (short mm = 0; mm < TM; ++mm) {
            thread auto& d = Dtile.frag_at(mm, nn);
            thread auto& iv = Iacc.frag_at(mm, nn);
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < 2; ++i) {
                const uint rLocal = tm + uint(mm * 16 + sc.y + i * 8);
                const float xsc = tgXsc[rLocal];
                const float xs  = tgXsum[rLocal];
                if constexpr (BITS == 8u) {
                    const float xbs = xsc * xs;
                    _Pragma("clang loop unroll(full)")
                    for (short j = 0; j < 4; ++j) {
                        d[i * 4 + j] = fma(float(iv[i * 4 + j]), sw[j] * xsc, fma(sb[j], xbs, d[i * 4 + j]));
                    }
                } else {
                    _Pragma("clang loop unroll(full)")
                    for (short j = 0; j < 4; ++j) {
                        const float grpDot = fma(sb[j], xs, float(iv[i * 4 + j]));
                        d[i * 4 + j] = fma(grpDot, sw[j] * xsc, d[i * 4 + j]);
                    }
                }
            }
        }
    });
}

template <uint BITS, uint SUBS>
METAL_FUNC void qw_moe_w4a8_nax_proj_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const Tile16_IntNAX<BITS, SUBS>* coldW,
    device const half* X,
    device void* Y,
    device const int32_t* expertOff,
    device const int32_t* tileE,
    device const int32_t* tileR,
    device const int32_t* tileCount,
    constant QWNaxGroupedW4A8Params& p,
    uint tileBlock,
    device const int32_t* sortedTok,
    uint hasGather,
    bool outF16,
    threadgroup int8_t* tgXq,
    threadgroup float* tgXsc,
    threadgroup float* tgXsum,
    uint2 tg, uint sgid, uint lane)
{
    const uint t = tg.y + ((tileBlock >> 8u) & 0x7FFFFFu);
    if (int(t) >= tileCount[0]) return;
    const uint rawE = uint(tileE[t]);
    const uint resE = p.experts >> 16u;
    const uint totE = (resE > 0u) ? (p.experts & 0xFFFFu) : p.experts;
    if (rawE >= totE) return;
    const uint filt = tileBlock & 0xC0u;
    const bool isCold = (resE > 0u) && (rawE >= resE);
    if ((filt == 0x40u && isCold) || (filt == 0x80u && !isCold)) return;

    const int expStart = expertOff[rawE];
    const int expRows = expertOff[rawE + 1] - expStart;
    if (expRows <= 0) return;

    int bm; uint tidY;
    qw_moe_decode_tile(tileR[t], expRows, int(tileBlock & 0x3Fu), bm, tidY);
    const uint rStart = tidY * uint(bm);
    if (int(rStart) >= expRows) return;
    const uint validM = min(uint(bm), uint(expRows) - rStart);
    const uint n0 = tg.x * 64u;
    if (n0 >= p.n) return;

    const uint wExpIdx = isCold ? (rawE - resE) : rawE;
    const uint Kg = p.k / (SUBS * 32u);
    const size_t expTiles = size_t(p.n >> 4u) * Kg;
    device const Tile16_IntNAX<BITS, SUBS>* wExp = (isCold ? coldW : W) + size_t(wExpIdx) * expTiles;

    const uint rowBase = uint(expStart) + rStart;
    const uint sm = (bm == 16) ? 16u : 32u;
    const uint wm = (bm == 64) ? 2u : 1u;
    const uint wn = 4u / wm;
    const uint sgM = (bm == 16) ? 0u : (sgid / wn);
    const uint sgN = (bm == 16) ? sgid : (sgid % wn);
    const uint tm = sgM * sm;
    const uint sn = 64u / wn;
    const uint bTileBase = (n0 + sgN * sn) >> 4u;
    const short2 sc = BaseNAXFrag::get_coord();

    NAXTile<float, 2, 2> D64;
    NAXTile<float, 2, 1> D32;
    NAXTile<float, 1, 1> D16;
    if (bm == 64) D64.clear();
    else if (bm == 32) D32.clear();
    else D16.clear();

    const uint nTiles = p.n >> 4u;
    for (uint g = 0; g < Kg; ++g) {
        qw_moe_quant_group_tg<SUBS>(X, sortedTok, hasGather, rowBase, validM, uint(bm), p.k, g, sgid, lane, tgXq, tgXsc, tgXsum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (bm == 64) {
            qw_moe_w4a8_nax_step<BITS, SUBS, 2, 2>(wExp, tgXq, tgXsc, tgXsum, Kg, nTiles, g, bTileBase, tm, lane, sc, D64);
        } else if (bm == 32) {
            if (sgN * sn + n0 < p.n) {
                qw_moe_w4a8_nax_step<BITS, SUBS, 2, 1>(wExp, tgXq, tgXsc, tgXsum, Kg, nTiles, g, bTileBase, 0u, lane, sc, D32);
            }
        } else {
            if (sgN * sn + n0 < p.n) {
                qw_moe_w4a8_nax_step<BITS, SUBS, 1, 1>(wExp, tgXq, tgXsc, tgXsum, Kg, nTiles, g, bTileBase, 0u, lane, sc, D16);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint yCol0 = n0 + sgN * sn;
    if (bm == 64) {
        _Pragma("clang loop unroll(full)")
        for (short mm = 0; mm < 2; ++mm)
            for (short nn = 0; nn < 2; ++nn) {
                thread auto& d = D64.frag_at(mm, nn);
                for (short i = 0; i < 2; ++i) {
                    const uint r = tm + uint(mm * 16 + sc.y + i * 8);
                    if (r >= validM) continue;
                    const size_t yBase = size_t(rowBase + r) * p.n + yCol0 + uint(nn * 16 + sc.x);
                    for (short j = 0; j < 4; ++j) {
                        if (yCol0 + uint(nn * 16 + sc.x + j) >= p.n) continue;
                        if (outF16) ((device half*)Y)[yBase + j] = half(d[i * 4 + j]);
                        else ((device float*)Y)[yBase + j] = d[i * 4 + j];
                    }
                }
            }
    } else if (bm == 32) {
        if (yCol0 >= p.n) return;
        for (short mm = 0; mm < 2; ++mm) {
            thread auto& d = D32.frag_at(mm, 0);
            for (short i = 0; i < 2; ++i) {
                const uint r = uint(mm * 16 + sc.y + i * 8);
                if (r >= validM) continue;
                const size_t yBase = size_t(rowBase + r) * p.n + yCol0 + uint(sc.x);
                for (short j = 0; j < 4; ++j) {
                    if (yCol0 + uint(sc.x + j) >= p.n) continue;
                    if (outF16) ((device half*)Y)[yBase + j] = half(d[i * 4 + j]);
                    else ((device float*)Y)[yBase + j] = d[i * 4 + j];
                }
            }
        }
    } else {
        if (yCol0 >= p.n) return;
        thread auto& d = D16.frag_at(0, 0);
        for (short i = 0; i < 2; ++i) {
            const uint r = uint(sc.y + i * 8);
            if (r >= validM) continue;
            const size_t yBase = size_t(rowBase + r) * p.n + yCol0 + uint(sc.x);
            for (short j = 0; j < 4; ++j) {
                if (yCol0 + uint(sc.x + j) >= p.n) continue;
                if (outF16) ((device half*)Y)[yBase + j] = half(d[i * 4 + j]);
                else ((device float*)Y)[yBase + j] = d[i * 4 + j];
            }
        }
    }
}

template <uint BITS, uint SUBS>
METAL_FUNC void qw_moe_w4a8_nax_swiglu_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const Tile16_IntNAX<BITS, SUBS>* coldW,
    device const half* X,
    device half* out16,
    device const int32_t* expertOff,
    device const int32_t* tileE,
    device const int32_t* tileR,
    device const int32_t* tileCount,
    constant QWNaxGroupedW4A8Params& p,
    uint tileBlock,
    device const int32_t* sortedTok,
    uint hasGather,
    threadgroup int8_t* tgXq,
    threadgroup float* tgXsc,
    threadgroup float* tgXsum,
    uint2 tg, uint sgid, uint lane)
{
    const uint t = tg.y + ((tileBlock >> 8u) & 0x7FFFFFu);
    if (int(t) >= tileCount[0]) return;
    const uint rawE = uint(tileE[t]);
    const uint resE = p.experts >> 16u;
    const uint totE = (resE > 0u) ? (p.experts & 0xFFFFu) : p.experts;
    if (rawE >= totE) return;
    const uint filt = tileBlock & 0xC0u;
    const bool isCold = (resE > 0u) && (rawE >= resE);
    if ((filt == 0x40u && isCold) || (filt == 0x80u && !isCold)) return;

    const int expStart = expertOff[rawE];
    const int expRows = expertOff[rawE + 1] - expStart;
    if (expRows <= 0) return;

    int bm; uint tidY;
    qw_moe_decode_tile(tileR[t], expRows, int(tileBlock & 0x3Fu), bm, tidY);
    const uint rStart = tidY * uint(bm);
    if (int(rStart) >= expRows) return;
    const uint validM = min(uint(bm), uint(expRows) - rStart);
    const uint I = p.n >> 1u;
    const uint c0 = tg.x * 32u;
    if (c0 >= I) return;

    const uint wExpIdx = isCold ? (rawE - resE) : rawE;
    const uint Kg = p.k / (SUBS * 32u);
    const size_t expTiles = size_t(p.n >> 4u) * Kg;
    device const Tile16_IntNAX<BITS, SUBS>* wExp = (isCold ? coldW : W) + size_t(wExpIdx) * expTiles;

    const uint rowBase = uint(expStart) + rStart;
    const uint gateTile = c0 >> 4u;
    const uint upTile = (c0 + I) >> 4u;
    const short2 sc = BaseNAXFrag::get_coord();
    const uint tm = sgid * 16u;

    NAXTile<float, 1, 2> Dgate, Dup;
    Dgate.clear();
    Dup.clear();
    const uint nTiles = p.n >> 4u;
    for (uint g = 0; g < Kg; ++g) {
        qw_moe_quant_group_tg<SUBS>(X, sortedTok, hasGather, rowBase, validM, uint(bm), p.k, g, sgid, lane, tgXq, tgXsc, tgXsum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tm < uint(bm)) {
            qw_moe_w4a8_nax_step<BITS, SUBS, 1, 2>(wExp, tgXq, tgXsc, tgXsum, Kg, nTiles, g, gateTile, tm, lane, sc, Dgate);
            qw_moe_w4a8_nax_step<BITS, SUBS, 1, 2>(wExp, tgXq, tgXsc, tgXsum, Kg, nTiles, g, upTile, tm, lane, sc, Dup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tm >= uint(bm)) return;
    _Pragma("clang loop unroll(full)")
    for (short nn = 0; nn < 2; ++nn) {
        thread auto& dg = Dgate.frag_at(0, nn);
        thread auto& du = Dup.frag_at(0, nn);
        for (short i = 0; i < 2; ++i) {
            const uint r = tm + uint(sc.y + i * 8);
            if (r >= validM) continue;
            const size_t yBase = size_t(rowBase + r) * I + c0 + uint(nn * 16 + sc.x);
            for (short j = 0; j < 4; ++j) {
                if (c0 + uint(nn * 16 + sc.x + j) >= I) continue;
                out16[yBase + j] = half(qwg_swiglu_mul(dg[i * 4 + j], du[i * 4 + j]));
            }
        }
    }
}

#define QW_MOE_INT_NAX_SUITE(PREFIX, BITS, TAG, SUBS)                                           \
    kernel void qwg_moe_##PREFIX##_##TAG##_gateup_nax(                                          \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                                \
        device const half* xe [[buffer(1)]], device half* gu16 [[buffer(2)]],                   \
        device const int32_t* expertOff [[buffer(3)]], device const int32_t* tileE [[buffer(4)]], \
        device const int32_t* tileR [[buffer(5)]], device const int32_t* tileCount [[buffer(6)]], \
        constant QWNaxGroupedW4A8Params& p [[buffer(7)]], constant uint& tileBlock [[buffer(8)]], \
        device const int32_t* sortedTok [[buffer(9)]], constant uint& hasGather [[buffer(10)]], \
        device const Tile16_IntNAX<BITS, SUBS>* coldW [[buffer(11)]],                           \
        uint2 tg [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                                \
    {                                                                                           \
        threadgroup int8_t tgXq[64 * SUBS * 32];                                                \
        threadgroup float tgXsc[64], tgXsum[64];                                                \
        qw_moe_w4a8_nax_proj_impl<BITS, SUBS>(W, coldW, xe, gu16, expertOff, tileE, tileR, tileCount, \
            p, tileBlock, sortedTok, hasGather, true, tgXq, tgXsc, tgXsum, tg, sgid, lane);     \
    }                                                                                           \
    kernel void qwg_moe_##PREFIX##_##TAG##_gateup_swiglu_nax(                                   \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                                \
        device const half* xe [[buffer(1)]], device half* out16 [[buffer(2)]],                  \
        device const int32_t* expertOff [[buffer(3)]], device const int32_t* tileE [[buffer(4)]], \
        device const int32_t* tileR [[buffer(5)]], device const int32_t* tileCount [[buffer(6)]], \
        constant QWNaxGroupedW4A8Params& p [[buffer(7)]], constant uint& tileBlock [[buffer(8)]], \
        device const int32_t* sortedTok [[buffer(9)]], constant uint& hasGather [[buffer(10)]], \
        device const Tile16_IntNAX<BITS, SUBS>* coldW [[buffer(11)]],                           \
        uint2 tg [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                                \
    {                                                                                           \
        threadgroup int8_t tgXq[64 * SUBS * 32];                                                \
        threadgroup float tgXsc[64], tgXsum[64];                                                \
        qw_moe_w4a8_nax_swiglu_impl<BITS, SUBS>(W, coldW, xe, out16, expertOff, tileE, tileR, tileCount, \
            p, tileBlock, sortedTok, hasGather, tgXq, tgXsc, tgXsum, tg, sgid, lane);           \
    }                                                                                           \
    kernel void qwg_moe_##PREFIX##_##TAG##_down_nax(                                            \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                                \
        device const half* xHi [[buffer(1)]], device void* y [[buffer(2)]],                     \
        device const int32_t* expertOff [[buffer(3)]], device const int32_t* tileE [[buffer(4)]], \
        device const int32_t* tileR [[buffer(5)]], device const int32_t* tileCount [[buffer(6)]], \
        constant QWNaxGroupedW4A8Params& p [[buffer(7)]], constant uint& tileBlock [[buffer(8)]], \
        device const Tile16_IntNAX<BITS, SUBS>* coldW [[buffer(9)]],                            \
        uint2 tg [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                                \
    {                                                                                           \
        threadgroup int8_t tgXq[64 * SUBS * 32];                                                \
        threadgroup float tgXsc[64], tgXsum[64];                                                \
        const bool outF16 = (tileBlock & 0x80000000u) != 0u;                                    \
        qw_moe_w4a8_nax_proj_impl<BITS, SUBS>(W, coldW, xHi, y, expertOff, tileE, tileR, tileCount, \
            p, tileBlock & 0x7FFFFFFFu, nullptr, 0u, outF16, tgXq, tgXsc, tgXsum, tg, sgid, lane); \
    }

QW_MOE_INT_NAX_SUITE(w4a8, 4u, g64,  2)
QW_MOE_INT_NAX_SUITE(w4a8, 4u, g128, 4)
QW_MOE_INT_NAX_SUITE(w4a8, 4u, g256, 8)
QW_MOE_INT_NAX_SUITE(w8a8, 8u, g64,  2)
QW_MOE_INT_NAX_SUITE(w8a8, 8u, g128, 4)
#endif
