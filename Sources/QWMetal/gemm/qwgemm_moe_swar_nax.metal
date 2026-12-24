// qwgemm_moe_swar_nax.metal — Metal 4 INT8 NAX grouped-tile MoE kernels for RowStrip16_SWAR (SWAR_W3_G64).
#if !defined(QW_DISABLE_NAX)
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || (__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200)
#error "Metal 4 NAX MoE SWAR kernels require -mmacosx-version-min=26.2 or newer (Law 29)"
#endif

#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_gemm_nax.metalh"
#include "../include/qw_swar_tile16.metalh"
#include "../include/qw_moe_tile.metalh"
using namespace metal;

union QWMoeSwarSwigluTgBuf {
    uint _align[1];
    int8_t xq[64 * 64];
    half act[64 * 32];
};

METAL_FUNC void qw_moe_swar_gather_xq64_tg(
    device const int8_t* Xq,
    device const int32_t* sortedTok,
    uint rowBase, uint validM, uint bm, uint K, uint g,
    uint sgid, uint lane,
    threadgroup int8_t* tgXq)
{
    const uint kOff = g * 64u;
    for (uint r = sgid; r < bm; r += 4u) {
        threadgroup int8_t* dst = tgXq + r * 64u;
        if (r >= validM) {
            *(threadgroup char2*)(dst + lane * 2u) = char2(0);
            continue;
        }
        const int tok = sortedTok[rowBase + r];
        if (tok < 0) {
            *(threadgroup char2*)(dst + lane * 2u) = char2(0);
            continue;
        }
        *(threadgroup char2*)(dst + lane * 2u) = *(device const char2*)(Xq + size_t(tok) * K + kOff + lane * 2u);
    }
}

METAL_FUNC void qw_moe_swar3_nax_gather_step(
    device const uchar* wExp,
    threadgroup const int8_t* tgXq,
    uint g, uint bTileBase, uint nTiles, uint tm, uint K, uint lane,
    thread uint& st,
    thread NAXTile<int32_t, 2, 1>& Iacc)
{
    const size_t stripBytes = qw_swar_w3_strip_bytes(K);
    NAXTile<int8_t, 2, 2> A0, A1;
    A0.template load<int8_t, 64, 1>(tgXq + tm * 64u);
    A1.template load<int8_t, 64, 1>(tgXq + tm * 64u + 32u);
    NAXTile<int8_t, 1, 2> B0, B1;
    if (bTileBase < nTiles) {
        device const Tile16_SWAR_W3_K64* t = qw_swar_strip_tiles(wExp, size_t(bTileBase) * stripBytes) + g;
        const uint f = t->fine[lane];
        const uint4 qA = qw_swar_w3_unpack_sub_s8(st, t->c0[lane], f);
        const uint4 qB = qw_swar_w3_unpack_sub_s8(st, t->c1[lane], f >> 4u);
        B0.template frag_at<0, 0>() = as_type<vec<int8_t, 8>>(uint2(qA.x, qA.y));
        B0.template frag_at<0, 1>() = as_type<vec<int8_t, 8>>(uint2(qA.z, qA.w));
        B1.template frag_at<0, 0>() = as_type<vec<int8_t, 8>>(uint2(qB.x, qB.y));
        B1.template frag_at<0, 1>() = as_type<vec<int8_t, 8>>(uint2(qB.z, qB.w));
    } else {
        B0.template frag_at<0, 0>() = vec<int8_t, 8>(0);
        B0.template frag_at<0, 1>() = vec<int8_t, 8>(0);
        B1.template frag_at<0, 0>() = vec<int8_t, 8>(0);
        B1.template frag_at<0, 1>() = vec<int8_t, 8>(0);
    }
    tile_matmad_nax(Iacc, A0, metal::bool_constant<false>{}, B0, metal::bool_constant<true>{});
    tile_matmad_nax(Iacc, A1, metal::bool_constant<false>{}, B1, metal::bool_constant<true>{});
}

template <int TM>
METAL_FUNC void qw_moe_swar3_nax_epilogue_store(
    device const uchar* wExp,
    device const float* Xsc,
    device const int32_t* sortedTok,
    uint hasGather, uint rowBase, uint tm, uint validM,
    uint bTileBase, uint nTiles, uint K, short2 sc,
    thread NAXTile<int32_t, TM, 1>& Iacc,
    thread NAXTile<float, TM, 1>& Dtile)
{
    const size_t stripBytes = qw_swar_w3_strip_bytes(K);
    const float4 sw = (bTileBase < nTiles)
        ? *(device const float4*)(qw_swar_strip_srow(wExp, size_t(bTileBase) * stripBytes) + sc.x)
        : float4(0.0f);
    for (short mm = 0; mm < TM; ++mm) {
        for (short i = 0; i < 2; ++i) {
            const uint rLoc = tm + uint(mm * 16 + sc.y + i * 8);
            float xsc = 0.0f;
            if (rLoc < validM) {
                const int tok = (hasGather != 0u) ? sortedTok[rowBase + rLoc] : int(rowBase + rLoc);
                xsc = (tok >= 0) ? Xsc[tok] : 0.0f;
            }
            thread auto& d = Dtile.frag_at(mm, 0);
            thread auto& iv = Iacc.frag_at(mm, 0);
            STEEL_PRAGMA_NO_UNROLL
            for (short j = 0; j < 4; ++j) {
                d[i * 4 + j] = float(iv[i * 4 + j]) * (sw[j] * xsc);
            }
        }
    }
}

kernel void qwg_moe_swar3_gateup_nax(
    device const uchar* W [[buffer(0)]],
    device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]],
    device half* Y [[buffer(3)]],
    device const int32_t* expertOff [[buffer(4)]],
    device const int32_t* tileE [[buffer(5)]],
    device const int32_t* tileR [[buffer(6)]],
    device const int32_t* tileCount [[buffer(7)]],
    constant QWSWARMoENaxParams& p [[buffer(8)]],
    constant uint& tileBlock [[buffer(9)]],
    device const int32_t* sortedTok [[buffer(10)]],
    constant uint& hasGather [[buffer(11)]],
    device const uchar* coldW [[buffer(12)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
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
    const size_t stripBytes = qw_swar_w3_strip_bytes(p.k);
    const uint nTiles = p.n >> 4u;
    device const uchar* wExp = (isCold ? coldW : W) + size_t(wExpIdx) * size_t(nTiles) * stripBytes;
    const uint rowBase = uint(expStart) + rStart;
    const uint wm = (bm == 64) ? 2u : 1u;
    const uint tm = (bm == 64) ? ((sgid >> 1u) * 32u) : 0u;
    const uint tn = (bm == 64) ? ((sgid & 1u) * 32u) : (sgid * 16u);
    const uint bTile = (n0 + tn) >> 4u;
    const short2 sc = BaseNAXFrag::get_coord();
    threadgroup int8_t tgXq[64 * 64];

    if (bm == 64) {
        NAXTile<int32_t, 2, 2> Iacc;
        Iacc.clear();
        uint st0 = 0u, st1 = 0u;
        _Pragma("clang loop unroll(disable)")
        for (uint g = 0u; g < p.kg; ++g) {
            qw_moe_swar_gather_xq64_tg(Xq, sortedTok, rowBase, validM, 64u, p.k, g, sgid, lane, tgXq);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            NAXTile<int8_t, 2, 2> A0, A1;
            A0.template load<int8_t, 64, 1>(tgXq + tm * 64u);
            A1.template load<int8_t, 64, 1>(tgXq + tm * 64u + 32u);
            NAXTile<int8_t, 2, 2> B0, B1;
            const_for_loop<0, 2, 1>([&](auto idx_n) {
                const uint bt = bTile + idx_n.value;
                thread uint& stRef = (idx_n.value == 0) ? st0 : st1;
                if (bt < nTiles) {
                    device const Tile16_SWAR_W3_K64* tPtr = qw_swar_strip_tiles(wExp, size_t(bt) * stripBytes) + g;
                    const uint f = tPtr->fine[lane];
                    const uint4 qA = qw_swar_w3_unpack_sub_s8(stRef, tPtr->c0[lane], f);
                    const uint4 qB = qw_swar_w3_unpack_sub_s8(stRef, tPtr->c1[lane], f >> 4u);
                    B0.template frag_at<idx_n.value, 0>() = as_type<vec<int8_t, 8>>(uint2(qA.x, qA.y));
                    B0.template frag_at<idx_n.value, 1>() = as_type<vec<int8_t, 8>>(uint2(qA.z, qA.w));
                    B1.template frag_at<idx_n.value, 0>() = as_type<vec<int8_t, 8>>(uint2(qB.x, qB.y));
                    B1.template frag_at<idx_n.value, 1>() = as_type<vec<int8_t, 8>>(uint2(qB.z, qB.w));
                } else {
                    B0.template frag_at<idx_n.value, 0>() = vec<int8_t, 8>(0);
                    B0.template frag_at<idx_n.value, 1>() = vec<int8_t, 8>(0);
                    B1.template frag_at<idx_n.value, 0>() = vec<int8_t, 8>(0);
                    B1.template frag_at<idx_n.value, 1>() = vec<int8_t, 8>(0);
                }
            });
            tile_matmad_nax(Iacc, A0, metal::bool_constant<false>{}, B0, metal::bool_constant<true>{});
            tile_matmad_nax(Iacc, A1, metal::bool_constant<false>{}, B1, metal::bool_constant<true>{});
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        NAXTile<float, 2, 2> Dtile;
        for (short nn = 0; nn < 2; ++nn) {
            const uint bt = bTile + uint(nn);
            const float4 sw = (bt < nTiles) ? *(device const float4*)(qw_swar_strip_srow(wExp, size_t(bt) * stripBytes) + sc.x) : float4(0.0f);
            for (short mm = 0; mm < 2; ++mm) {
                for (short i = 0; i < 2; ++i) {
                    const uint rLoc = tm + uint(mm * 16 + sc.y + i * 8);
                    float xsc = 0.0f;
                    if (rLoc < validM) {
                        const int tok = (hasGather != 0u) ? sortedTok[rowBase + rLoc] : int(rowBase + rLoc);
                        xsc = (tok >= 0) ? Xsc[tok] : 0.0f;
                    }
                    thread auto& d = Dtile.frag_at(mm, nn);
                    thread auto& iv = Iacc.frag_at(mm, nn);
                    STEEL_PRAGMA_NO_UNROLL
                    for (short j = 0; j < 4; ++j) d[i * 4 + j] = float(iv[i * 4 + j]) * (sw[j] * xsc);
                }
            }
        }
        if (tm < validM && n0 + tn < p.n) {
            const short vM = short(min(32u, validM - tm));
            const short vN = short(min(32u, p.n - (n0 + tn)));
            device half* out16 = Y + size_t(rowBase + tm) * p.n + n0 + tn;
            if (vM == 32 && vN == 32) Dtile.store(out16, int(p.n));
            else Dtile.store_safe(out16, int(p.n), short2(vN, vM));
        }
    } else {
        // Unify bm=32 and bm=16 on 2x1 tiles; tgXq holds 64 rows so mm=1 stays in-bounds and masked by store_safe.
        NAXTile<int32_t, 2, 1> Iacc;
        Iacc.clear();
        uint st = 0u;
        _Pragma("clang loop unroll(disable)")
        for (uint g = 0u; g < p.kg; ++g) {
            qw_moe_swar_gather_xq64_tg(Xq, sortedTok, rowBase, validM, uint(bm), p.k, g, sgid, lane, tgXq);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qw_moe_swar3_nax_gather_step(wExp, tgXq, g, bTile, nTiles, 0u, p.k, lane, st, Iacc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        NAXTile<float, 2, 1> Dtile;
        qw_moe_swar3_nax_epilogue_store<2>(wExp, Xsc, sortedTok, hasGather, rowBase, 0u, validM, bTile, nTiles, p.k, sc, Iacc, Dtile);
        if (n0 + tn < p.n) {
            const short vM = short(validM), vN = short(min(16u, p.n - (n0 + tn)));
            device half* out16 = Y + size_t(rowBase) * p.n + n0 + tn;
            if (vM == 32 && vN == 16) Dtile.store(out16, int(p.n));
            else Dtile.store_safe(out16, int(p.n), short2(vN, vM));
        }
    }
    (void)wm;
}

kernel void qwg_moe_swar3_gateup_swiglu_nax(
    device const uchar* W [[buffer(0)]],
    device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]],
    device half* out16 [[buffer(3)]],
    device const int32_t* expertOff [[buffer(4)]],
    device const int32_t* tileE [[buffer(5)]],
    device const int32_t* tileR [[buffer(6)]],
    device const int32_t* tileCount [[buffer(7)]],
    constant QWSWARMoENaxParams& p [[buffer(8)]],
    constant uint& tileBlock [[buffer(9)]],
    device const int32_t* sortedTok [[buffer(10)]],
    constant uint& hasGather [[buffer(11)]],
    device const uchar* coldW [[buffer(12)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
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
    const uint I = p.n >> 1u, c0 = tg.x * 32u;
    if (c0 >= I) return;

    const uint wExpIdx = isCold ? (rawE - resE) : rawE;
    const size_t stripBytes = qw_swar_w3_strip_bytes(p.k);
    const uint nTiles = p.n >> 4u;
    device const uchar* wExp = (isCold ? coldW : W) + size_t(wExpIdx) * size_t(nTiles) * stripBytes;
    const uint rowBase = uint(expStart) + rStart;
    const uint tm = (sgid >> 1u) * 32u;
    const uint sub = (sgid & 1u) * 16u;
    const uint bTileG = (c0 + sub) >> 4u;
    const uint bTileU = (I + c0 + sub) >> 4u;
    const short2 sc = BaseNAXFrag::get_coord();
    threadgroup QWMoeSwarSwigluTgBuf tgBuf;

    NAXTile<int32_t, 2, 1> gAcc, uAcc;
    gAcc.clear(); uAcc.clear();
    uint stG = 0u, stU = 0u;
    _Pragma("clang loop unroll(disable)")
    for (uint g = 0u; g < p.kg; ++g) {
        qw_moe_swar_gather_xq64_tg(Xq, sortedTok, rowBase, validM, uint(bm), p.k, g, sgid, lane, tgBuf.xq);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tm < uint(bm)) {
            NAXTile<int8_t, 2, 2> A0, A1;
            A0.template load<int8_t, 64, 1>(tgBuf.xq + tm * 64u);
            A1.template load<int8_t, 64, 1>(tgBuf.xq + tm * 64u + 32u);
            const_for_loop<0, 2, 1>([&](auto idx_gu) {
                const uint bt = (idx_gu.value == 0) ? bTileG : bTileU;
                thread uint& stRef = (idx_gu.value == 0) ? stG : stU;
                thread NAXTile<int32_t, 2, 1>& acc = (idx_gu.value == 0) ? gAcc : uAcc;
                NAXTile<int8_t, 1, 2> B0, B1;
                if (bt < nTiles) {
                    device const Tile16_SWAR_W3_K64* t = qw_swar_strip_tiles(wExp, size_t(bt) * stripBytes) + g;
                    const uint f = t->fine[lane];
                    const uint4 qA = qw_swar_w3_unpack_sub_s8(stRef, t->c0[lane], f);
                    const uint4 qB = qw_swar_w3_unpack_sub_s8(stRef, t->c1[lane], f >> 4u);
                    B0.template frag_at<0, 0>() = as_type<vec<int8_t, 8>>(uint2(qA.x, qA.y));
                    B0.template frag_at<0, 1>() = as_type<vec<int8_t, 8>>(uint2(qA.z, qA.w));
                    B1.template frag_at<0, 0>() = as_type<vec<int8_t, 8>>(uint2(qB.x, qB.y));
                    B1.template frag_at<0, 1>() = as_type<vec<int8_t, 8>>(uint2(qB.z, qB.w));
                } else {
                    B0.template frag_at<0, 0>() = vec<int8_t, 8>(0);
                    B0.template frag_at<0, 1>() = vec<int8_t, 8>(0);
                    B1.template frag_at<0, 0>() = vec<int8_t, 8>(0);
                    B1.template frag_at<0, 1>() = vec<int8_t, 8>(0);
                }
                tile_matmad_nax(acc, A0, metal::bool_constant<false>{}, B0, metal::bool_constant<true>{});
                tile_matmad_nax(acc, A1, metal::bool_constant<false>{}, B1, metal::bool_constant<true>{});
            });
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // No early return before barrier so all 4 simdgroups arrive cleanly.
    if (tm < uint(bm)) {
        const float4 swG = (bTileG < nTiles)
            ? *(device const float4*)(qw_swar_strip_srow(wExp, size_t(bTileG) * stripBytes) + sc.x)
            : float4(0.0f);
        const float4 swU = (bTileU < nTiles)
            ? *(device const float4*)(qw_swar_strip_srow(wExp, size_t(bTileU) * stripBytes) + sc.x)
            : float4(0.0f);
        STEEL_PRAGMA_NO_UNROLL
        for (short mm = 0; mm < 2; ++mm) {
            thread auto& gd = gAcc.frag_at(mm, 0);
            thread auto& ud = uAcc.frag_at(mm, 0);
            STEEL_PRAGMA_NO_UNROLL
            for (short i = 0; i < 2; ++i) {
                const uint rLoc = tm + uint(mm * 16 + sc.y + i * 8);
                if (rLoc < validM) {
                    const int tok = (hasGather != 0u) ? sortedTok[rowBase + rLoc] : int(rowBase + rLoc);
                    const float xsc = (tok >= 0) ? Xsc[tok] : 0.0f;
                    STEEL_PRAGMA_NO_UNROLL
                    for (short j = 0; j < 4; ++j) {
                        const uint col = sub + uint(sc.x) + uint(j);
                        const float gv = float(gd[i * 4 + j]) * (swG[j] * xsc);
                        const float uv = float(ud[i * 4 + j]) * (swU[j] * xsc);
                        tgBuf.act[rLoc * 32u + col] = (c0 + col < I) ? half(qwg_swiglu_mul(gv, uv)) : half(0.0h);
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (QW_SWIGLU_ROTATE_OUT) {
        for (uint r = sgid; r < validM; r += 4u) {
            const float rot = qwg_fwht32_lane_always_f32(float(tgBuf.act[r * 32u + lane]), lane);
            if (c0 + lane < I) out16[size_t(rowBase + r) * I + c0 + lane] = half(rot);
        }
    } else {
        for (uint r = sgid; r < validM; r += 4u) {
            if (c0 + lane < I) out16[size_t(rowBase + r) * I + c0 + lane] = tgBuf.act[r * 32u + lane];
        }
    }
}

// Down projection consumes globally pre-quantized contiguous Xq[T*K, I] — zero tgXq SRAM, zero K-loop barriers.
template <int TM, int TN>
METAL_FUNC void qw_moe_swar3_nax_down_kloop(
    device const uchar* W,
    device const int8_t* xq_ptr,
    device const float* Xsc,
    uint K, uint kg, uint bTileBase, uint nTiles, uint vM, short2 sc, uint lane,
    thread const uint* r_idx,
    thread NAXTile<float, TM, TN>& Dtile)
{
    const size_t stripBytes = qw_swar_w3_strip_bytes(K);
    NAXTile<int32_t, TM, TN> Iacc;
    Iacc.clear();
    uint st[TN];
    const_for_loop<0, TN, 1>([&](auto idx_n) { st[idx_n.value] = 0u; });

    _Pragma("clang loop unroll(disable)")
    for (uint g = 0u; g < kg; ++g) {
        NAXTile<int8_t, TM, 2> A0, A1;
        A0.load_safe(xq_ptr, int(K), short2(32, short(vM)));
        A1.load_safe(xq_ptr + 32, int(K), short2(32, short(vM)));
        NAXTile<int8_t, TN, 2> B0, B1;
        const_for_loop<0, TN, 1>([&](auto idx_n) {
            constexpr short nn = idx_n.value;
            const uint bt = bTileBase + nn;
            if (bt < nTiles) {
                device const Tile16_SWAR_W3_K64* t = qw_swar_strip_tiles(W, size_t(bt) * stripBytes) + g;
                const uint f = t->fine[lane];
                const uint4 qA = qw_swar_w3_unpack_sub_s8(st[nn], t->c0[lane], f);
                const uint4 qB = qw_swar_w3_unpack_sub_s8(st[nn], t->c1[lane], f >> 4u);
                B0.template frag_at<nn, 0>() = as_type<vec<int8_t, 8>>(uint2(qA.x, qA.y));
                B0.template frag_at<nn, 1>() = as_type<vec<int8_t, 8>>(uint2(qA.z, qA.w));
                B1.template frag_at<nn, 0>() = as_type<vec<int8_t, 8>>(uint2(qB.x, qB.y));
                B1.template frag_at<nn, 1>() = as_type<vec<int8_t, 8>>(uint2(qB.z, qB.w));
            } else {
                B0.template frag_at<nn, 0>() = vec<int8_t, 8>(0);
                B0.template frag_at<nn, 1>() = vec<int8_t, 8>(0);
                B1.template frag_at<nn, 0>() = vec<int8_t, 8>(0);
                B1.template frag_at<nn, 1>() = vec<int8_t, 8>(0);
            }
        });
        tile_matmad_nax(Iacc, A0, metal::bool_constant<false>{}, B0, metal::bool_constant<true>{});
        tile_matmad_nax(Iacc, A1, metal::bool_constant<false>{}, B1, metal::bool_constant<true>{});
        xq_ptr += 64;
    }

    const_for_loop<0, TM, 1>([&](auto idx_m) {
        constexpr short mm = idx_m.value;
        const float xsc0 = Xsc[r_idx[mm * 2 + 0]];
        const float xsc1 = Xsc[r_idx[mm * 2 + 1]];
        const_for_loop<0, TN, 1>([&](auto idx_n) {
            constexpr short nn = idx_n.value;
            const uint bt = bTileBase + nn;
            const float4 sw = (bt < nTiles)
                ? *(device const float4*)(qw_swar_strip_srow(W, size_t(bt) * stripBytes) + sc.x)
                : float4(0.0f);
            thread auto& d = Dtile.template frag_at<mm, nn>();
            thread auto& iv = Iacc.template frag_at<mm, nn>();
            STEEL_PRAGMA_NO_UNROLL
            for (short j = 0; j < 4; ++j) {
                d[j] = float(iv[j]) * (sw[j] * xsc0);
                d[4 + j] = float(iv[4 + j]) * (sw[j] * xsc1);
            }
        });
    });
}

kernel void qwg_moe_swar3_down_nax(
    device const uchar* W [[buffer(0)]],
    device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]],
    device void* Y [[buffer(3)]],
    device const int32_t* expertOff [[buffer(4)]],
    device const int32_t* tileE [[buffer(5)]],
    device const int32_t* tileR [[buffer(6)]],
    device const int32_t* tileCount [[buffer(7)]],
    constant QWSWARMoENaxParams& p [[buffer(8)]],
    constant uint& tileBlock [[buffer(9)]],
    device const uchar* coldW [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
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
    const size_t stripBytes = qw_swar_w3_strip_bytes(p.k);
    const uint nTiles = p.n >> 4u;
    device const uchar* wExp = (isCold ? coldW : W) + size_t(wExpIdx) * size_t(nTiles) * stripBytes;
    const uint rowBase = uint(expStart) + rStart;
    const bool outF16 = (tileBlock & 0x80000000u) != 0u;
    const short2 sc = BaseNAXFrag::get_coord();

    const uint tm = (bm == 64) ? ((sgid >> 1u) * 32u) : 0u;
    const uint tn = (bm == 64) ? ((sgid & 1u) * 32u) : (sgid * 16u);
    if (tm >= validM || n0 + tn >= p.n) return;
    const uint bTile = (n0 + tn) >> 4u;
    const uint vM = (bm == 64) ? min(32u, validM - tm) : validM;
    const uint vN = (bm == 64) ? min(32u, p.n - (n0 + tn)) : min(16u, p.n - (n0 + tn));
    const uint lastRow = rowBase + tm + vM - 1u;

    const uint rTileBase = (bm == 64) ? (rowBase + tm) : rowBase;
    uint r_idx[4];
    for (int mm = 0; mm < 2; ++mm)
        for (int i = 0; i < 2; ++i)
            r_idx[mm * 2 + i] = min(rTileBase + uint(mm * 16 + sc.y + i * 8), lastRow);

    const uint nSub = (bm == 64) ? 2u : 1u;
    STEEL_PRAGMA_NO_UNROLL
    for (uint nn = 0u; nn < nSub; ++nn) {
        const uint colOff = n0 + tn + nn * 16u;
        if (colOff >= p.n) break;
        const uint curN = min(16u, p.n - colOff);
        NAXTile<float, 2, 1> Dtile;
        Dtile.clear();
        qw_moe_swar3_nax_down_kloop<2, 1>(
            wExp, Xq + size_t(rTileBase) * p.k, Xsc,
            p.k, p.kg, bTile + nn, nTiles, vM, sc, lane, r_idx, Dtile
        );
        if (outF16) {
            device half* out16 = (device half*)Y + size_t(rTileBase) * p.n + colOff;
            if (vM == 32u && curN == 16u) Dtile.store(out16, int(p.n));
            else Dtile.store_safe(out16, int(p.n), short2(short(curN), short(vM)));
        } else {
            device float* out32 = (device float*)Y + size_t(rTileBase) * p.n + colOff;
            if (vM == 32u && curN == 16u) Dtile.store(out32, int(p.n));
            else Dtile.store_safe(out32, int(p.n), short2(short(curN), short(vM)));
        }
    }
}
#endif
