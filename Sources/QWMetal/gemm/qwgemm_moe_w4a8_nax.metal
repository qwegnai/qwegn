// qwgemm_moe_w4a8_nax.metal — Metal 4 INT8 NAX grouped-tile MoE W4A8/W8A8 with global pre-quantized Xq.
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
    uint xRows;
    uint colTiles;
};

union QWMoeW4A8SwigluActBuf {
    half act[64 * 32];
    struct {
        float up16[16 * 32];
        half act16[16 * 32];
    } m16;
};

template <uint BITS, uint SUBS, int TN>
METAL_FUNC void qw_moe_w4a8_nax_load_btile(
    device const Tile16_IntNAX<BITS, SUBS>* wExp,
    uint Kg, uint nTiles, uint g, uint sub, uint bTileBase, uint lane,
    thread NAXTile<int8_t, TN, 2>& Btile)
{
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
}

template <uint BITS, uint SUBS, int TM>
METAL_FUNC void qw_moe_w4a8_nax_epilogue_col(
    device const Tile16_IntNAX<BITS, SUBS>* wExp,
    uint Kg, uint nTiles, uint g, uint bTile, short2 sc,
    thread const float* xscArr, thread const float* xsArr,
    thread const NAXTile<int32_t, TM, 1>& Iacc,
    thread NAXTile<float, TM, 1>& Dtile)
{
    const uint4 raw = (bTile < nTiles) ? *(device const uint4*)(wExp[size_t(bTile) * Kg + g].sb + sc.x) : uint4(0u);
    const half2 h0 = as_type<half2>(raw.x), h1 = as_type<half2>(raw.y);
    const half2 h2 = as_type<half2>(raw.z), h3 = as_type<half2>(raw.w);
    const float sw[4] = {float(h0.x), float(h1.x), float(h2.x), float(h3.x)};
    const float sb[4] = {float(h0.y), float(h1.y), float(h2.y), float(h3.y)};
    const_for_loop<0, TM, 1>([&](auto idx_m) {
        constexpr short mm = idx_m.value;
        const float xsc0 = xscArr[mm * 2 + 0], xs0 = xsArr[mm * 2 + 0];
        const float xsc1 = xscArr[mm * 2 + 1], xs1 = xsArr[mm * 2 + 1];
        thread auto& d = Dtile.template frag_at<mm, 0>();
        thread const auto& iv = Iacc.template frag_at<mm, 0>();
        if (BITS == 8u || QW_TILE16_DIRECT_BIAS) {
            const float xbs0 = xsc0 * xs0, xbs1 = xsc1 * xs1;
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 4; ++j) {
                d[j]     = fma(float(iv[j]),     sw[j] * xsc0, fma(sb[j], xbs0, d[j]));
                d[4 + j] = fma(float(iv[4 + j]), sw[j] * xsc1, fma(sb[j], xbs1, d[4 + j]));
            }
        } else {
            _Pragma("clang loop unroll(full)")
            for (short j = 0; j < 4; ++j) {
                d[j]     = fma(fma(sb[j], xs0, float(iv[j])),     sw[j] * xsc0, d[j]);
                d[4 + j] = fma(fma(sb[j], xs1, float(iv[4 + j])), sw[j] * xsc1, d[4 + j]);
            }
        }
    });
}

template <uint BITS, uint SUBS, int TM>
METAL_FUNC void qw_moe_w4a8_nax_step_gu_global(
    device const Tile16_IntNAX<BITS, SUBS>* wExp,
    device const int8_t* Xq,
    device const float* Xsc,
    device const float* Xsum,
    uint K, uint xRows, uint Kg, uint nTiles, uint g,
    uint gateTile, uint upTile, uint lane, short2 sc, thread const int* tok_idx,
    thread NAXTile<float, TM, 1>& Dgate,
    thread NAXTile<float, TM, 1>& Dup)
{
    constexpr uint GRP = SUBS * 32u;
    NAXTile<int32_t, TM, 1> IaccG, IaccU;
    IaccG.clear();
    IaccU.clear();
    const uint kGrpBase = g * GRP + uint(sc.x);
    _Pragma("clang loop unroll(disable)")
    for (uint sub = 0u; sub < SUBS; ++sub) {
        const uint kCol0 = kGrpBase + (sub << 5u);
        NAXTile<int8_t, TM, 2> Atile;
        const_for_loop<0, TM, 1>([&](auto idx_m) {
            constexpr short mm = idx_m.value;
            const int t0 = tok_idx[mm * 2 + 0];
            const int t1 = tok_idx[mm * 2 + 1];
            const uint a00 = (t0 >= 0) ? *(device const uint*)(Xq + size_t(t0) * K + kCol0) : 0u;
            const uint a10 = (t1 >= 0) ? *(device const uint*)(Xq + size_t(t1) * K + kCol0) : 0u;
            const uint a01 = (t0 >= 0) ? *(device const uint*)(Xq + size_t(t0) * K + kCol0 + 16u) : 0u;
            const uint a11 = (t1 >= 0) ? *(device const uint*)(Xq + size_t(t1) * K + kCol0 + 16u) : 0u;
            Atile.template frag_at<mm, 0>() = as_type<vec<int8_t, 8>>(uint2(a00, a10));
            Atile.template frag_at<mm, 1>() = as_type<vec<int8_t, 8>>(uint2(a01, a11));
        });
        NAXTile<int8_t, 1, 2> Btile;
        qw_moe_w4a8_nax_load_btile<BITS, SUBS, 1>(wExp, Kg, nTiles, g, sub, gateTile, lane, Btile);
        tile_matmad_nax(IaccG, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{});
        qw_moe_w4a8_nax_load_btile<BITS, SUBS, 1>(wExp, Kg, nTiles, g, sub, upTile, lane, Btile);
        tile_matmad_nax(IaccU, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{});
    }
    const size_t gBase = size_t(g) * xRows;
    float xscArr[TM * 2], xsArr[TM * 2];
    _Pragma("clang loop unroll(full)")
    for (int mm = 0; mm < TM; ++mm) {
        const int t0 = tok_idx[mm * 2 + 0];
        const int t1 = tok_idx[mm * 2 + 1];
        xscArr[mm * 2 + 0] = (t0 >= 0) ? Xsc[gBase + uint(t0)] : 0.0f;
        xsArr[mm * 2 + 0]  = (t0 >= 0) ? Xsum[gBase + uint(t0)] : 0.0f;
        xscArr[mm * 2 + 1] = (t1 >= 0) ? Xsc[gBase + uint(t1)] : 0.0f;
        xsArr[mm * 2 + 1]  = (t1 >= 0) ? Xsum[gBase + uint(t1)] : 0.0f;
    }
    qw_moe_w4a8_nax_epilogue_col<BITS, SUBS, TM>(wExp, Kg, nTiles, g, gateTile, sc, xscArr, xsArr, IaccG, Dgate);
    qw_moe_w4a8_nax_epilogue_col<BITS, SUBS, TM>(wExp, Kg, nTiles, g, upTile, sc, xscArr, xsArr, IaccU, Dup);
}

template <uint BITS, uint SUBS, int TM, int TN>
METAL_FUNC void qw_moe_w4a8_nax_step_global(
    device const Tile16_IntNAX<BITS, SUBS>* wExp,
    device const int8_t* Xq,
    device const float* Xsc,
    device const float* Xsum,
    uint K, uint xRows, uint Kg, uint nTiles, uint g, uint bTileBase,
    uint lane, short2 sc, thread const int* tok_idx,
    thread NAXTile<float, TM, TN>& Dtile)
{
    constexpr uint GRP = SUBS * 32u;
    NAXTile<int32_t, TM, TN> Iacc;
    Iacc.clear();
    const uint kGrpBase = g * GRP + uint(sc.x);
    _Pragma("clang loop unroll(disable)")
    for (uint sub = 0u; sub < SUBS; ++sub) {
        const uint kCol0 = kGrpBase + (sub << 5u);
        NAXTile<int8_t, TM, 2> Atile;
        const_for_loop<0, TM, 1>([&](auto idx_m) {
            constexpr short mm = idx_m.value;
            const int t0 = tok_idx[mm * 2 + 0];
            const int t1 = tok_idx[mm * 2 + 1];
            const uint a00 = (t0 >= 0) ? *(device const uint*)(Xq + size_t(t0) * K + kCol0) : 0u;
            const uint a10 = (t1 >= 0) ? *(device const uint*)(Xq + size_t(t1) * K + kCol0) : 0u;
            const uint a01 = (t0 >= 0) ? *(device const uint*)(Xq + size_t(t0) * K + kCol0 + 16u) : 0u;
            const uint a11 = (t1 >= 0) ? *(device const uint*)(Xq + size_t(t1) * K + kCol0 + 16u) : 0u;
            Atile.template frag_at<mm, 0>() = as_type<vec<int8_t, 8>>(uint2(a00, a10));
            Atile.template frag_at<mm, 1>() = as_type<vec<int8_t, 8>>(uint2(a01, a11));
        });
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
    const size_t gBase = size_t(g) * xRows;
    float xscArr[TM * 2], xsArr[TM * 2];
    _Pragma("clang loop unroll(full)")
    for (int mm = 0; mm < TM; ++mm) {
        const int t0 = tok_idx[mm * 2 + 0];
        const int t1 = tok_idx[mm * 2 + 1];
        xscArr[mm * 2 + 0] = (t0 >= 0) ? Xsc[gBase + uint(t0)] : 0.0f;
        xsArr[mm * 2 + 0]  = (t0 >= 0) ? Xsum[gBase + uint(t0)] : 0.0f;
        xscArr[mm * 2 + 1] = (t1 >= 0) ? Xsc[gBase + uint(t1)] : 0.0f;
        xsArr[mm * 2 + 1]  = (t1 >= 0) ? Xsum[gBase + uint(t1)] : 0.0f;
    }
    const_for_loop<0, TN, 1>([&](auto idx_n) {
        constexpr short nn = idx_n.value;
        const uint bt = bTileBase + nn;
        const uint4 raw = (bt < nTiles) ? *(device const uint4*)(wExp[size_t(bt) * Kg + g].sb + sc.x) : uint4(0u);
        const half2 h0 = as_type<half2>(raw.x), h1 = as_type<half2>(raw.y);
        const half2 h2 = as_type<half2>(raw.z), h3 = as_type<half2>(raw.w);
        const float sw[4] = {float(h0.x), float(h1.x), float(h2.x), float(h3.x)};
        const float sb[4] = {float(h0.y), float(h1.y), float(h2.y), float(h3.y)};
        const_for_loop<0, TM, 1>([&](auto idx_m) {
            constexpr short mm = idx_m.value;
            const float xsc0 = xscArr[mm * 2 + 0], xs0 = xsArr[mm * 2 + 0];
            const float xsc1 = xscArr[mm * 2 + 1], xs1 = xsArr[mm * 2 + 1];
            thread auto& d = Dtile.template frag_at<mm, nn>();
            thread auto& iv = Iacc.template frag_at<mm, nn>();
            if (BITS == 8u || QW_TILE16_DIRECT_BIAS) {
                const float xbs0 = xsc0 * xs0, xbs1 = xsc1 * xs1;
                _Pragma("clang loop unroll(full)")
                for (short j = 0; j < 4; ++j) {
                    d[j]     = fma(float(iv[j]),     sw[j] * xsc0, fma(sb[j], xbs0, d[j]));
                    d[4 + j] = fma(float(iv[4 + j]), sw[j] * xsc1, fma(sb[j], xbs1, d[4 + j]));
                }
            } else {
                _Pragma("clang loop unroll(full)")
                for (short j = 0; j < 4; ++j) {
                    d[j]     = fma(fma(sb[j], xs0, float(iv[j])),     sw[j] * xsc0, d[j]);
                    d[4 + j] = fma(fma(sb[j], xs1, float(iv[4 + j])), sw[j] * xsc1, d[4 + j]);
                }
            }
        });
    });
}

template <int TM>
METAL_FUNC void qw_moe_fill_tok_idx(
    device const int32_t* sortedTok, uint hasGather, uint rowBase, uint tm, uint validM,
    short2 sc, thread int* tok_idx)
{
    _Pragma("clang loop unroll(full)")
    for (int mm = 0; mm < TM; ++mm) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < 2; ++i) {
            const uint r = tm + uint(mm * 16 + sc.y + i * 8);
            tok_idx[mm * 2 + i] = (r < validM)
                ? ((hasGather != 0u) ? sortedTok[rowBase + r] : int(rowBase + r))
                : -1;
        }
    }
}

template <uint BITS, uint SUBS, int TM, int TN>
METAL_FUNC void qw_moe_w4a8_nax_proj_run(
    device const Tile16_IntNAX<BITS, SUBS>* wExp,
    device const int8_t* Xq,
    device const float* Xsc,
    device const float* Xsum,
    device void* Y,
    device const int32_t* sortedTok,
    uint hasGather,
    bool outF16,
    uint nOut, uint kIn, uint xRows, uint Kg, uint nTiles,
    uint rowBase, uint validM, uint tm, uint yCol0, uint lane, short2 sc)
{
    if (yCol0 >= nOut || tm >= validM) return;
    int tok_idx[TM * 2];
    qw_moe_fill_tok_idx<TM>(sortedTok, hasGather, rowBase, tm, validM, sc, tok_idx);
    NAXTile<float, TM, TN> Dtile;
    Dtile.clear();
    const uint bTileBase = yCol0 >> 4u;
    _Pragma("clang loop unroll(disable)")
    for (uint g = 0u; g < Kg; ++g) {
        qw_moe_w4a8_nax_step_global<BITS, SUBS, TM, TN>(
            wExp, Xq, Xsc, Xsum, kIn, xRows, Kg, nTiles, g, bTileBase, lane, sc, tok_idx, Dtile);
    }
    if (outF16 && validM >= tm + uint(TM * 16) && yCol0 + uint(TN * 16) <= nOut) {
        Dtile.store((device half*)Y + size_t(rowBase + tm) * nOut + yCol0, int(nOut));
        return;
    }
    const_for_loop<0, TM, 1>([&](auto idx_m) {
        constexpr short mm = idx_m.value;
        const_for_loop<0, TN, 1>([&](auto idx_n) {
            constexpr short nn = idx_n.value;
            thread auto& d = Dtile.template frag_at<mm, nn>();
            STEEL_PRAGMA_NO_UNROLL
            for (short i = 0; i < 2; ++i) {
                const uint r = tm + uint(mm * 16 + sc.y + i * 8);
                if (r >= validM) continue;
                const size_t yBase = size_t(rowBase + r) * nOut + yCol0 + uint(nn * 16 + sc.x);
                STEEL_PRAGMA_NO_UNROLL
                for (short j = 0; j < 4; ++j) {
                    if (yCol0 + uint(nn * 16 + sc.x + j) >= nOut) continue;
                    if (outF16) ((device half*)Y)[yBase + j] = half(d[i * 4 + j]);
                    else ((device float*)Y)[yBase + j] = d[i * 4 + j];
                }
            }
        });
    });
}

template <uint BITS, uint SUBS>
METAL_FUNC void qw_moe_w4a8_nax_proj_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const Tile16_IntNAX<BITS, SUBS>* coldW,
    device const int8_t* Xq,
    device const float* Xsc,
    device const float* Xsum,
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
    const uint nTiles = p.n >> 4u;
    const size_t expTiles = size_t(nTiles) * Kg;
    device const Tile16_IntNAX<BITS, SUBS>* wExp = (isCold ? coldW : W) + size_t(wExpIdx) * expTiles;
    const uint rowBase = uint(expStart) + rStart;
    const short2 sc = BaseNAXFrag::get_coord();

    // Separate scoped helpers ensure only one NAXTile accumulator lives at a time.
    if (bm == 64) {
        const uint tm = (sgid >> 1u) * 32u;
        const uint yCol0 = n0 + (sgid & 1u) * 32u;
        qw_moe_w4a8_nax_proj_run<BITS, SUBS, 2, 2>(
            wExp, Xq, Xsc, Xsum, Y, sortedTok, hasGather, outF16,
            p.n, p.k, p.xRows, Kg, nTiles, rowBase, validM, tm, yCol0, lane, sc);
    } else if (bm == 32) {
        const uint yCol0 = n0 + sgid * 16u;
        qw_moe_w4a8_nax_proj_run<BITS, SUBS, 2, 1>(
            wExp, Xq, Xsc, Xsum, Y, sortedTok, hasGather, outF16,
            p.n, p.k, p.xRows, Kg, nTiles, rowBase, validM, 0u, yCol0, lane, sc);
    } else {
        const uint yCol0 = n0 + sgid * 16u;
        qw_moe_w4a8_nax_proj_run<BITS, SUBS, 1, 1>(
            wExp, Xq, Xsc, Xsum, Y, sortedTok, hasGather, outF16,
            p.n, p.k, p.xRows, Kg, nTiles, rowBase, validM, 0u, yCol0, lane, sc);
    }
}

template <uint BITS, uint SUBS, int TM>
METAL_FUNC void qw_moe_w4a8_nax_swiglu_gu_run(
    device const Tile16_IntNAX<BITS, SUBS>* wExp,
    device const int8_t* Xq,
    device const float* Xsc,
    device const float* Xsum,
    device half* out16,
    device const int32_t* sortedTok,
    uint hasGather,
    uint nOut, uint kIn, uint xRows, uint Kg, uint nTiles,
    uint I, uint c0, uint cOff, uint rowBase, uint validM, uint tm, uint lane, short2 sc,
    threadgroup half* tgAct)
{
    int tok_idx[TM * 2];
    qw_moe_fill_tok_idx<TM>(sortedTok, hasGather, rowBase, tm, validM, sc, tok_idx);
    NAXTile<float, TM, 1> Dgate, Dup;
    Dgate.clear();
    Dup.clear();
    const uint gateTile = (c0 + cOff) >> 4u;
    const uint upTile = (c0 + cOff + I) >> 4u;
    _Pragma("clang loop unroll(disable)")
    for (uint g = 0u; g < Kg; ++g) {
        qw_moe_w4a8_nax_step_gu_global<BITS, SUBS, TM>(
            wExp, Xq, Xsc, Xsum, kIn, xRows, Kg, nTiles, g, gateTile, upTile, lane, sc, tok_idx, Dgate, Dup);
    }
    (void)nOut;
    const_for_loop<0, TM, 1>([&](auto idx_m) {
        constexpr short mm = idx_m.value;
        thread auto& dg = Dgate.template frag_at<mm, 0>();
        thread auto& du = Dup.template frag_at<mm, 0>();
        STEEL_PRAGMA_NO_UNROLL
        for (short i = 0; i < 2; ++i) {
            const uint r = tm + uint(mm * 16 + sc.y + i * 8);
            if (r >= validM) continue;
            const uint colBase = cOff + uint(sc.x);
            if (c0 + colBase + 4u <= I) {
                const half4 outv = half4(
                    half(qwg_swiglu_mul(dg[i * 4 + 0], du[i * 4 + 0])),
                    half(qwg_swiglu_mul(dg[i * 4 + 1], du[i * 4 + 1])),
                    half(qwg_swiglu_mul(dg[i * 4 + 2], du[i * 4 + 2])),
                    half(qwg_swiglu_mul(dg[i * 4 + 3], du[i * 4 + 3])));
                if (QW_SWIGLU_ROTATE_OUT) {
                    *(threadgroup half4*)(tgAct + r * 32u + colBase) = outv;
                } else {
                    *(device half4*)(out16 + size_t(rowBase + r) * I + c0 + colBase) = outv;
                }
            } else {
                STEEL_PRAGMA_NO_UNROLL
                for (short j = 0; j < 4; ++j) {
                    const uint col = colBase + uint(j);
                    const float val = (c0 + col < I) ? qwg_swiglu_mul(dg[i * 4 + j], du[i * 4 + j]) : 0.0f;
                    if (QW_SWIGLU_ROTATE_OUT) {
                        tgAct[r * 32u + col] = half(val);
                    } else if (c0 + col < I) {
                        out16[size_t(rowBase + r) * I + c0 + col] = half(val);
                    }
                }
            }
        }
    });
}

template <uint BITS, uint SUBS>
METAL_FUNC void qw_moe_w4a8_nax_swiglu_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const Tile16_IntNAX<BITS, SUBS>* coldW,
    device const int8_t* Xq,
    device const float* Xsc,
    device const float* Xsum,
    device half* out16,
    device const int32_t* expertOff,
    device const int32_t* tileE,
    device const int32_t* tileR,
    device const int32_t* tileCount,
    constant QWNaxGroupedW4A8Params& p,
    uint tileBlock,
    device const int32_t* sortedTok,
    uint hasGather,
    threadgroup QWMoeW4A8SwigluActBuf& tgBuf,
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
    const uint nTiles = p.n >> 4u;
    const size_t expTiles = size_t(nTiles) * Kg;
    device const Tile16_IntNAX<BITS, SUBS>* wExp = (isCold ? coldW : W) + size_t(wExpIdx) * expTiles;
    const uint rowBase = uint(expStart) + rStart;
    const short2 sc = BaseNAXFrag::get_coord();

    if (bm == 64) {
        const uint tm = (sgid >> 1u) * 32u;
        const uint cOff = (sgid & 1u) * 16u;
        qw_moe_w4a8_nax_swiglu_gu_run<BITS, SUBS, 2>(
            wExp, Xq, Xsc, Xsum, out16, sortedTok, hasGather,
            p.n, p.k, p.xRows, Kg, nTiles, I, c0, cOff, rowBase, validM, tm, lane, sc, tgBuf.act);
        if (QW_SWIGLU_ROTATE_OUT) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            STEEL_PRAGMA_NO_UNROLL
            for (uint r = sgid; r < validM; r += 4u) {
                const float rot = qwg_fwht32_lane_always_f32(float(tgBuf.act[r * 32u + lane]), lane);
                if (c0 + lane < I) out16[size_t(rowBase + r) * I + c0 + lane] = half(rot);
            }
        }
    } else if (bm == 32) {
        const uint tm = (sgid >> 1u) * 16u;
        const uint cOff = (sgid & 1u) * 16u;
        qw_moe_w4a8_nax_swiglu_gu_run<BITS, SUBS, 1>(
            wExp, Xq, Xsc, Xsum, out16, sortedTok, hasGather,
            p.n, p.k, p.xRows, Kg, nTiles, I, c0, cOff, rowBase, validM, tm, lane, sc, tgBuf.act);
        if (QW_SWIGLU_ROTATE_OUT) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            STEEL_PRAGMA_NO_UNROLL
            for (uint r = sgid; r < validM; r += 4u) {
                const float rot = qwg_fwht32_lane_always_f32(float(tgBuf.act[r * 32u + lane]), lane);
                if (c0 + lane < I) out16[size_t(rowBase + r) * I + c0 + lane] = half(rot);
            }
        }
    } else {
        // bm == 16: 2 (gate/up) x 2 (col tile) so all 4 SGs hold one 1x1 NAXTile.
        const bool isUp = (sgid >> 1u) != 0u;
        const uint cOff = (sgid & 1u) * 16u;
        const uint bTile = ((c0 + cOff) + (isUp ? I : 0u)) >> 4u;
        int tok_idx[2];
        qw_moe_fill_tok_idx<1>(sortedTok, hasGather, rowBase, 0u, validM, sc, tok_idx);
        NAXTile<float, 1, 1> D;
        D.clear();
        _Pragma("clang loop unroll(disable)")
        for (uint g = 0u; g < Kg; ++g) {
            qw_moe_w4a8_nax_step_global<BITS, SUBS, 1, 1>(
                wExp, Xq, Xsc, Xsum, p.k, p.xRows, Kg, nTiles, g, bTile, lane, sc, tok_idx, D);
        }
        thread auto& dv = D.template frag_at<0, 0>();
        if (isUp) {
            STEEL_PRAGMA_NO_UNROLL
            for (short i = 0; i < 2; ++i) {
                const uint r = uint(sc.y + i * 8);
                if (r >= validM) continue;
                const uint colBase = cOff + uint(sc.x);
                STEEL_PRAGMA_NO_UNROLL
                for (short j = 0; j < 4; ++j) tgBuf.m16.up16[r * 32u + colBase + uint(j)] = dv[i * 4 + j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!isUp) {
            STEEL_PRAGMA_NO_UNROLL
            for (short i = 0; i < 2; ++i) {
                const uint r = uint(sc.y + i * 8);
                if (r >= validM) continue;
                const uint colBase = cOff + uint(sc.x);
                STEEL_PRAGMA_NO_UNROLL
                for (short j = 0; j < 4; ++j) {
                    const uint col = colBase + uint(j);
                    const float val = (c0 + col < I)
                        ? qwg_swiglu_mul(dv[i * 4 + j], tgBuf.m16.up16[r * 32u + col]) : 0.0f;
                    if (QW_SWIGLU_ROTATE_OUT) {
                        tgBuf.m16.act16[r * 32u + col] = half(val);
                    } else if (c0 + col < I) {
                        out16[size_t(rowBase + r) * I + c0 + col] = half(val);
                    }
                }
            }
        }
        if (QW_SWIGLU_ROTATE_OUT) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            STEEL_PRAGMA_NO_UNROLL
            for (uint r = sgid; r < validM; r += 4u) {
                const float rot = qwg_fwht32_lane_always_f32(float(tgBuf.m16.act16[r * 32u + lane]), lane);
                if (c0 + lane < I) out16[size_t(rowBase + r) * I + c0 + lane] = half(rot);
            }
        }
    }
}

#define QW_MOE_INT_NAX_SUITE(PREFIX, BITS, TAG, SUBS)                                           \
    kernel void qwg_moe_##PREFIX##_##TAG##_gateup_nax(                                          \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                                \
        device const int8_t* xq [[buffer(1)]], device half* gu16 [[buffer(2)]],                 \
        device const int32_t* expertOff [[buffer(3)]], device const int32_t* tileE [[buffer(4)]], \
        device const int32_t* tileR [[buffer(5)]], device const int32_t* tileCount [[buffer(6)]], \
        constant QWNaxGroupedW4A8Params& p [[buffer(7)]], constant uint& tileBlock [[buffer(8)]], \
        device const int32_t* sortedTok [[buffer(9)]], constant uint& hasGather [[buffer(10)]], \
        device const Tile16_IntNAX<BITS, SUBS>* coldW [[buffer(11)]],                           \
        device const float* xsc [[buffer(12)]], device const float* xsum [[buffer(13)]],        \
        uint2 tg [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                                \
    {                                                                                           \
        qw_moe_w4a8_nax_proj_impl<BITS, SUBS>(W, coldW, xq, xsc, xsum, gu16, expertOff, tileE,  \
            tileR, tileCount, p, tileBlock, sortedTok, hasGather, true, tg, sgid, lane);        \
    }                                                                                           \
    kernel void qwg_moe_##PREFIX##_##TAG##_gateup_swiglu_nax(                                   \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                                \
        device const int8_t* xq [[buffer(1)]], device half* out16 [[buffer(2)]],                \
        device const int32_t* expertOff [[buffer(3)]], device const int32_t* tileE [[buffer(4)]], \
        device const int32_t* tileR [[buffer(5)]], device const int32_t* tileCount [[buffer(6)]], \
        constant QWNaxGroupedW4A8Params& p [[buffer(7)]], constant uint& tileBlock [[buffer(8)]], \
        device const int32_t* sortedTok [[buffer(9)]], constant uint& hasGather [[buffer(10)]], \
        device const Tile16_IntNAX<BITS, SUBS>* coldW [[buffer(11)]],                           \
        device const float* xsc [[buffer(12)]], device const float* xsum [[buffer(13)]],        \
        uint2 tg [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                                \
    {                                                                                           \
        threadgroup QWMoeW4A8SwigluActBuf tgBuf;                                                \
        qw_moe_w4a8_nax_swiglu_impl<BITS, SUBS>(W, coldW, xq, xsc, xsum, out16, expertOff,      \
            tileE, tileR, tileCount, p, tileBlock, sortedTok, hasGather, tgBuf, tg, sgid, lane); \
    }                                                                                           \
    kernel void qwg_moe_##PREFIX##_##TAG##_down_nax(                                            \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                                \
        device const int8_t* xq [[buffer(1)]], device void* y [[buffer(2)]],                    \
        device const int32_t* expertOff [[buffer(3)]], device const int32_t* tileE [[buffer(4)]], \
        device const int32_t* tileR [[buffer(5)]], device const int32_t* tileCount [[buffer(6)]], \
        constant QWNaxGroupedW4A8Params& p [[buffer(7)]], constant uint& tileBlock [[buffer(8)]], \
        device const Tile16_IntNAX<BITS, SUBS>* coldW [[buffer(9)]],                            \
        device const float* xsc [[buffer(10)]], device const float* xsum [[buffer(11)]],        \
        uint2 tg [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                                \
    {                                                                                           \
        const bool outF16 = (tileBlock & 0x80000000u) != 0u;                                    \
        qw_moe_w4a8_nax_proj_impl<BITS, SUBS>(W, coldW, xq, xsc, xsum, y, expertOff, tileE,     \
            tileR, tileCount, p, tileBlock & 0x7FFFFFFFu, nullptr, 0u, outF16, tg, sgid, lane); \
    }

QW_MOE_INT_NAX_SUITE(w4a8, 4u, g64,  2)
QW_MOE_INT_NAX_SUITE(w4a8, 4u, g128, 4)
QW_MOE_INT_NAX_SUITE(w4a8, 4u, g256, 8)
QW_MOE_INT_NAX_SUITE(w8a8, 8u, g64,  2)
QW_MOE_INT_NAX_SUITE(w8a8, 8u, g128, 4)
#endif
