// qwgemm_fp_moe_block.metal — 8-PSO uniform-barrier MXFP4_G32 & BF16 grouped MoE (NAX + Apple7-9 SG).
// NAX specializes to X_T=bfloat (3 bm copies < 16 KiB G17 I-cache); BF16 omits tgLut (4,608 B = 12 TGs/core).
#include <metal_stdlib>
#include <metal_simdgroup>
#include "include/qw_moe_fp_sg.metalh"
#include "include/qw_moe_compact_block_fp.metalh"
using namespace metal;

#if !defined(QW_DISABLE_NAX)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "NAX cooperative_tensor kernels require -mmacosx-version-min=26.2 or newer (Apple MPP operand_index ABI)."
#endif
#include "mlx/backend/metal/kernels/steel/defines.h"
#include "mlx/backend/metal/kernels/steel/utils/integral_constant.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "include/qw_moe_fp_nax.metalh"
using namespace mlx::steel;

template <int TM>
METAL_FUNC void qwg_moe_nax_init_x_rows(
    thread const device bfloat** x_rows, device const bfloat* xBase, device const int32_t* sortedTok,
    int y_row, short tm, int rowCount, uint k, short2 sc, bool hasGather, bool sgActive) {
    if (!sgActive) return;
    STEEL_PRAGMA_UNROLL
    for (short m = 0; m < TM; ++m) {
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 2; ++i) {
            const int r = y_row + int(tm) + int(m) * 16 + int(sc.y) + int(i) * 8;
            const int tok = (r < rowCount) ? (hasGather ? sortedTok[r] : r) : -1;
            x_rows[m * 2 + i] = (tok >= 0) ? (xBase + size_t(tok) * k + int(sc.x)) : nullptr;
        }
    }
}

template <int TM>
METAL_FUNC void qwg_moe_nax_load_a_unified(
    thread NAXTile<bfloat, TM, 2>& Atile, thread const device bfloat* const (&x_rows)[TM * 2],
    uint k0, uint k, uint scx, bool alignedX) {
    const bool fast0 = alignedX && (k0 + scx + 4u <= k);
    const bool fast1 = alignedX && (k0 + 16u + scx + 4u <= k);
    const_for_loop<0, TM, 1>([&](auto mm) {
        thread auto& a0 = Atile.template frag_at<mm.value, 0>();
        thread auto& a1 = Atile.template frag_at<mm.value, 1>();
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 2; ++i) {
            const device bfloat* xr = x_rows[mm.value * 2 + i];
            if (xr != nullptr && fast0) {
                const vec<bfloat, 4> v0 = *(const device vec<bfloat, 4>*)(xr + k0);
                a0[i*4+0] = v0.x; a0[i*4+1] = v0.y; a0[i*4+2] = v0.z; a0[i*4+3] = v0.w;
            } else {
                STEEL_PRAGMA_NO_UNROLL
                for (short j = 0; j < 4; ++j) a0[i*4+j] = (xr && k0 + scx + uint(j) < k) ? xr[k0 + uint(j)] : bfloat(0);
            }
            if (xr != nullptr && fast1) {
                const vec<bfloat, 4> v1 = *(const device vec<bfloat, 4>*)(xr + k0 + 16u);
                a1[i*4+0] = v1.x; a1[i*4+1] = v1.y; a1[i*4+2] = v1.z; a1[i*4+3] = v1.w;
            } else {
                STEEL_PRAGMA_NO_UNROLL
                for (short j = 0; j < 4; ++j) a1[i*4+j] = (xr && k0 + 16u + scx + uint(j) < k) ? xr[k0 + 16u + uint(j)] : bfloat(0);
            }
        }
    });
}

template <int FP_KIND, int BM, int WM, int WN, bool CLAMPED_RELU2 = false>
METAL_FUNC void qwg_moe_nax_blk_tile_impl(
    device const uint32_t* wExp, device const uchar* scExp,
    device const bfloat* xBase, device char* yBase, int rowCount, uint yCol,
    constant QWGemmFPSgMoEParams& p, device const int32_t* sortedTok,
    threadgroup const half2* fp4Lut, threadgroup ushort4* bShU4,
    uint tidY, uint lid, uint simd_gid) {
    constexpr int BN = 64, SK = 32;
    constexpr short SM = BM / WM, SN = BN / WN, TM = SM / 16, TN = SN / 16;
    const short tm = SM * short(simd_gid / WN), tn = SN * short(simd_gid % WN);
    const int y_row = int(tidY) * BM, tgp_bn = min(BN, int(p.n) - int(yCol));
    if (rowCount <= y_row || tgp_bn <= 0) return;
    const short sgp_sm = short(min(int(SM), rowCount - (y_row + int(tm))));
    const short sgp_sn = short(min(int(SN), int(p.n) - (int(yCol) + int(tn))));
    const bool sgActive = (sgp_sm > 0 && sgp_sn > 0), hasGather = (p.flags & 2u) != 0u;
    const short2 sc = BaseNAXFrag::get_coord();
    const uint kGroups = (FP_KIND == 2) ? (p.k >> 5u) : 0u, wWordsPerRow = kGroups * 4u;
    const bool alignedW = (FP_KIND == 2) ? ((size_t(wExp) & 7u) == 0u)
                                         : (((size_t(wExp) & 15u) == 0u) && ((p.k & 7u) == 0u));
    const bool alignedX = (((size_t(xBase) & 7u) == 0u) && ((p.k & 3u) == 0u));
    NAXTile<float, TM, TN> Dtile; Dtile.clear();
    const device bfloat* x_rows[TM * 2];
    qwg_moe_nax_init_x_rows<TM>(x_rows, xBase, sortedTok, y_row, tm, rowCount, p.k, sc, hasGather, sgActive);
    STEEL_PRAGMA_NO_UNROLL
    for (uint k0 = 0u; k0 < p.k; k0 += uint(SK)) {
        if constexpr (FP_KIND == 2) {
            if (sgActive) {
                NAXTile<bfloat, TM, 2> Atile;
                qwg_moe_nax_load_a_unified<TM>(Atile, x_rows, k0, p.k, uint(sc.x), alignedX);
                NAXTile<bfloat, TN, 2> Btile;
                qwg_moe_nax_mxfp4_load_btile<TN>(Btile, wExp, scExp, fp4Lut, yCol, int(tn), tgp_bn, k0 >> 5u, kGroups, wWordsPerRow, sc);
                tile_matmad_nax(Dtile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{});
            }
        } else {
            qwg_moe_stage_b_k32<FP_KIND, bfloat, false>(
                bShU4, fp4Lut, nullptr, wExp, scExp, size_t(yCol), 0u, k0, p.k, kGroups, wWordsPerRow, tgp_bn, alignedW, lid);
            NAXTile<bfloat, TM, 2> Atile;
            if (sgActive) qwg_moe_nax_load_a_unified<TM>(Atile, x_rows, k0, p.k, uint(sc.x), alignedX);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgActive) {
                NAXTile<bfloat, TN, 2> Btile;
                Btile.template load<bfloat, 36, 1>((threadgroup const bfloat*)(bShU4 + size_t(tn) * 9u));
                tile_matmad_nax(Dtile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{});
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (!sgActive) return;
    const uint yStr = (p.yStride > 0u) ? p.yStride : p.n;
    const size_t yAlign = (p.outDtype == 2u) ? 15u : 7u;
    const_for_loop<0, TM, 1>([&](auto mm) {
        const_for_loop<0, TN, 1>([&](auto nn) {
            thread const auto& df = Dtile.template frag_at<mm.value, nn.value>();
            STEEL_PRAGMA_NO_UNROLL
            for (short i = 0; i < 2; ++i) {
                const int gr = y_row + int(tm) + mm.value * 16 + int(sc.y) + int(i) * 8;
                if (gr >= rowCount) continue;
                const uint gc0 = yCol + uint(tn) + uint(nn.value * 16 + int(sc.x));
                const size_t baseIdx = size_t(gr) * size_t(yStr) + size_t(p.yColOff + gc0);
                float4 v4(df[i*4], df[i*4+1], df[i*4+2], df[i*4+3]);
                if constexpr (CLAMPED_RELU2) {
                    v4 = float4(
                        qwg_fp_clamped_relu2_noinline(v4.x), qwg_fp_clamped_relu2_noinline(v4.y),
                        qwg_fp_clamped_relu2_noinline(v4.z), qwg_fp_clamped_relu2_noinline(v4.w));
                }
                if (gc0 + 4u <= p.n && (baseIdx & 3u) == 0u && ((size_t(yBase) & yAlign) == 0u)) {
                    qwg_fp_write4(yBase, baseIdx, v4, p.outDtype);
                } else {
                    STEEL_PRAGMA_NO_UNROLL
                    for (short j = 0; j < 4; ++j) if (gc0 + uint(j) < p.n) {
                        qwg_fp_write(yBase, baseIdx + uint(j), v4[j], p.outDtype);
                    }
                }
            }
        });
    });
}

template <int FP_KIND, int BM, int WM, int WN>
METAL_FUNC void qwg_moe_nax_blk_swiglu_tile_impl(
    device const uint32_t* wExp, device const uchar* scExp,
    device const bfloat* xBase, device char* yBase, int rowCount, uint yCol,
    constant QWGemmFPSgMoESwigluParams& p, device const int32_t* sortedTok,
    threadgroup const half2* fp4Lut, threadgroup ushort4* bShU4,
    uint tidY, uint lid, uint simd_gid) {
    constexpr int BN = 32, SK = 32;
    constexpr short SM = BM / WM, SN = BN / WN, TM = SM / 16, TN = SN / 16;
    const short tm = SM * short(simd_gid / WN), tn = SN * short(simd_gid % WN);
    const int y_row = int(tidY) * BM, tgp_bn = min(BN, int(p.n) - int(yCol));
    if (rowCount <= y_row || tgp_bn <= 0) return;
    const short sgp_sm = short(min(int(SM), rowCount - (y_row + int(tm))));
    const short sgp_sn = short(min(int(SN), int(p.n) - (int(yCol) + int(tn))));
    const bool sgActive = (sgp_sm > 0 && sgp_sn > 0 && (BM != 16 || simd_gid < 2u));
    const bool hasGather = (p.flags & 2u) != 0u;
    const short2 sc = BaseNAXFrag::get_coord();
    const uint kGroups = (FP_KIND == 2) ? (p.k >> 5u) : 0u, wWordsPerRow = kGroups * 4u;
    const size_t gateRowBase = size_t(yCol), upRowBase = size_t(p.n) + size_t(yCol);
    const bool alignedW = (FP_KIND == 2) ? ((size_t(wExp) & 7u) == 0u)
                                         : (((size_t(wExp) & 15u) == 0u) && ((p.k & 7u) == 0u));
    const bool alignedX = (((size_t(xBase) & 7u) == 0u) && ((p.k & 3u) == 0u));
    NAXTile<float, TM, TN> Dgate, Dup; Dgate.clear(); Dup.clear();
    const device bfloat* x_rows[TM * 2];
    qwg_moe_nax_init_x_rows<TM>(x_rows, xBase, sortedTok, y_row, tm, rowCount, p.k, sc, hasGather, sgActive);
    STEEL_PRAGMA_NO_UNROLL
    for (uint k0 = 0u; k0 < p.k; k0 += uint(SK)) {
        if constexpr (FP_KIND == 2) {
            if (sgActive) {
                NAXTile<bfloat, TM, 2> Atile;
                qwg_moe_nax_load_a_unified<TM>(Atile, x_rows, k0, p.k, uint(sc.x), alignedX);
                NAXTile<bfloat, TN, 2> Bgate, Bup;
                qwg_moe_nax_mxfp4_load_btile<TN>(Bgate, wExp, scExp, fp4Lut, uint(gateRowBase), int(tn), tgp_bn, k0 >> 5u, kGroups, wWordsPerRow, sc);
                tile_matmad_nax(Dgate, Atile, metal::bool_constant<false>{}, Bgate, metal::bool_constant<true>{});
                qwg_moe_nax_mxfp4_load_btile<TN>(Bup, wExp, scExp, fp4Lut, uint(upRowBase), int(tn), tgp_bn, k0 >> 5u, kGroups, wWordsPerRow, sc);
                tile_matmad_nax(Dup, Atile, metal::bool_constant<false>{}, Bup, metal::bool_constant<true>{});
            }
        } else {
            qwg_moe_stage_b_k32<FP_KIND, bfloat, true>(
                bShU4, fp4Lut, nullptr, wExp, scExp, gateRowBase, upRowBase, k0, p.k, kGroups, wWordsPerRow, tgp_bn, alignedW, lid);
            NAXTile<bfloat, TM, 2> Atile;
            if (sgActive) qwg_moe_nax_load_a_unified<TM>(Atile, x_rows, k0, p.k, uint(sc.x), alignedX);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgActive) {
                NAXTile<bfloat, TN, 2> Bgate, Bup;
                Bgate.template load<bfloat, 36, 1>((threadgroup const bfloat*)(bShU4 + size_t(tn) * 9u));
                tile_matmad_nax(Dgate, Atile, metal::bool_constant<false>{}, Bgate, metal::bool_constant<true>{});
                Bup.template load<bfloat, 36, 1>((threadgroup const bfloat*)(bShU4 + size_t(32 + tn) * 9u));
                tile_matmad_nax(Dup, Atile, metal::bool_constant<false>{}, Bup, metal::bool_constant<true>{});
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (!sgActive) return;
    const size_t yAlign = (p.outDtype == 2u) ? 15u : 7u;
    const_for_loop<0, TM, 1>([&](auto mm) {
        const_for_loop<0, TN, 1>([&](auto nn) {
            thread const auto& gf = Dgate.template frag_at<mm.value, nn.value>();
            thread const auto& uf = Dup.template frag_at<mm.value, nn.value>();
            STEEL_PRAGMA_NO_UNROLL
            for (short i = 0; i < 2; ++i) {
                const int gr = y_row + int(tm) + mm.value * 16 + int(sc.y) + int(i) * 8;
                if (gr >= rowCount) continue;
                const uint gc0 = yCol + uint(tn) + uint(nn.value * 16 + int(sc.x));
                const size_t baseIdx = size_t(gr) * size_t(p.n) + size_t(gc0);
                float4 ov;
                STEEL_PRAGMA_NO_UNROLL
                for (short j = 0; j < 4; ++j) ov[j] = qwg_fp_softcap_swiglu(gf[i*4+j], uf[i*4+j], p.gateCap, p.upCap);
                if (gc0 + 4u <= p.n && (baseIdx & 3u) == 0u && ((size_t(yBase) & yAlign) == 0u)) {
                    qwg_fp_write4(yBase, baseIdx, ov, p.outDtype);
                } else {
                    STEEL_PRAGMA_NO_UNROLL
                    for (short j = 0; j < 4; ++j) if (gc0 + uint(j) < p.n) qwg_fp_write(yBase, baseIdx + uint(j), ov[j], p.outDtype);
                }
            }
        });
    });
}

template <int FP_KIND, bool CLAMPED_RELU2 = false>
METAL_FUNC void qwg_moe_nax_blk_dispatch(
    device const uint32_t* w, device const uchar* sc, device const char* x, device char* y,
    device const int32_t* expertOff, device const int32_t* tileE, device const int32_t* tileR,
    device const int32_t* tileCount, constant QWGemmFPSgMoEParams& p, uint tileBlock,
    device const int32_t* sortedTok, threadgroup QWGFPTgFP4Lut* tgLut, threadgroup ushort4* bShU4,
    uint3 tg, uint lid, uint simd_gid) {
    const uint t = tg.y + ((tileBlock >> 8) & 0x7FFFFFu);
    if (int(t) >= tileCount[0]) return;
    const uint e = uint(tileE[t]);
    if (e >= p.experts) return;
    const int rowBase = int(expertOff[e]), rowCount = int(expertOff[e + 1]) - rowBase;
    if (rowCount <= 0) return;
    threadgroup const half2* fp4Lut = nullptr;
    if constexpr (FP_KIND == 2) { tgLut->load(lid); threadgroup_barrier(mem_flags::mem_threadgroup); fp4Lut = tgLut->fp4Pair; }
    const uint kGroups = (FP_KIND == 2) ? (p.k >> 5u) : 0u;
    const size_t expRows = size_t(e) * size_t(p.n);
    device const uint32_t* wExp = (FP_KIND == 3)
        ? (device const uint32_t*)(((device const bfloat*)w) + expRows * size_t(p.k))
        : (w + expRows * (kGroups * 4u));
    device const uchar* scExp = (FP_KIND == 3) ? nullptr : (sc + expRows * kGroups);
    const uint yStr = (p.yStride > 0u) ? p.yStride : p.n;
    device const bfloat* xb = (device const bfloat*)x + (((p.flags & 2u) != 0u) ? 0 : size_t(rowBase) * p.k);
    device char* yExp = y + size_t(rowBase) * size_t(yStr) * ((p.outDtype == 2u) ? 4u : 2u);
    int bm; uint tidY;
    qw_moe_decode_tile(tileR[t], rowCount, int(tileBlock & 0x3Fu), bm, tidY);
    const uint yCol = tg.x * 64u;
    if (bm == 16) qwg_moe_nax_blk_tile_impl<FP_KIND, 16, 1, 4, CLAMPED_RELU2>(wExp, scExp, xb, yExp, rowCount, yCol, p, sortedTok + rowBase, fp4Lut, bShU4, tidY, lid, simd_gid);
    else if (bm == 32) qwg_moe_nax_blk_tile_impl<FP_KIND, 32, 2, 2, CLAMPED_RELU2>(wExp, scExp, xb, yExp, rowCount, yCol, p, sortedTok + rowBase, fp4Lut, bShU4, tidY, lid, simd_gid);
    else qwg_moe_nax_blk_tile_impl<FP_KIND, 64, 2, 2, CLAMPED_RELU2>(wExp, scExp, xb, yExp, rowCount, yCol, p, sortedTok + rowBase, fp4Lut, bShU4, tidY, lid, simd_gid);
}

template <int FP_KIND>
METAL_FUNC void qwg_moe_nax_blk_relu2_dispatch(
    device const uint32_t* w, device const uchar* sc, device const char* x, device char* y,
    device const int32_t* expertOff, device const int32_t* tileE, device const int32_t* tileR,
    device const int32_t* tileCount, constant QWGemmFPSgMoEParams& p, uint tileBlock,
    device const int32_t* sortedTok, threadgroup QWGFPTgFP4Lut* tgLut, threadgroup ushort4* bShU4,
    uint3 tg, uint lid, uint simd_gid) {
    qwg_moe_nax_blk_dispatch<FP_KIND, true>(w, sc, x, y, expertOff, tileE, tileR, tileCount, p, tileBlock, sortedTok, tgLut, bShU4, tg, lid, simd_gid);
}

template <int FP_KIND>
METAL_FUNC void qwg_moe_nax_blk_swiglu_dispatch(
    device const uint32_t* w, device const uchar* sc, device const char* x, device char* y,
    device const int32_t* expertOff, device const int32_t* tileE, device const int32_t* tileR,
    device const int32_t* tileCount, constant QWGemmFPSgMoESwigluParams& p, uint tileBlock,
    device const int32_t* sortedTok, threadgroup QWGFPTgFP4Lut* tgLut, threadgroup ushort4* bShU4,
    uint3 tg, uint lid, uint simd_gid) {
    const uint t = tg.y + ((tileBlock >> 8) & 0x7FFFFFu);
    if (int(t) >= tileCount[0]) return;
    const uint e = uint(tileE[t]);
    if (e >= p.experts) return;
    const int rowBase = int(expertOff[e]), rowCount = int(expertOff[e + 1]) - rowBase;
    if (rowCount <= 0) return;
    threadgroup const half2* fp4Lut = nullptr;
    if constexpr (FP_KIND == 2) { tgLut->load(lid); threadgroup_barrier(mem_flags::mem_threadgroup); fp4Lut = tgLut->fp4Pair; }
    const uint kGroups = (FP_KIND == 2) ? (p.k >> 5u) : 0u;
    const size_t expRows = size_t(e) * size_t(p.wRows);
    device const uint32_t* wExp = (FP_KIND == 3)
        ? (device const uint32_t*)(((device const bfloat*)w) + expRows * size_t(p.k))
        : (w + expRows * (kGroups * 4u));
    device const uchar* scExp = (FP_KIND == 3) ? nullptr : (sc + expRows * kGroups);
    device const bfloat* xb = (device const bfloat*)x + (((p.flags & 2u) != 0u) ? 0 : size_t(rowBase) * p.k);
    device char* yExp = y + size_t(rowBase) * size_t(p.n) * ((p.outDtype == 2u) ? 4u : 2u);
    int bm; uint tidY;
    qw_moe_decode_tile(tileR[t], rowCount, int(tileBlock & 0x3Fu), bm, tidY);
    const uint yCol = tg.x * 32u;
    if (bm == 16) qwg_moe_nax_blk_swiglu_tile_impl<FP_KIND, 16, 1, 2>(wExp, scExp, xb, yExp, rowCount, yCol, p, sortedTok + rowBase, fp4Lut, bShU4, tidY, lid, simd_gid);
    else if (bm == 32) qwg_moe_nax_blk_swiglu_tile_impl<FP_KIND, 32, 2, 2>(wExp, scExp, xb, yExp, rowCount, yCol, p, sortedTok + rowBase, fp4Lut, bShU4, tidY, lid, simd_gid);
    else qwg_moe_nax_blk_swiglu_tile_impl<FP_KIND, 64, 4, 1>(wExp, scExp, xb, yExp, rowCount, yCol, p, sortedTok + rowBase, fp4Lut, bShU4, tidY, lid, simd_gid);
}

#define QWG_MOE_NAX_MXFP4_KERNEL(NAME, PTYPE, FN) \
kernel void NAME( \
    device const uint32_t* w [[buffer(0)]], device const uchar* sc [[buffer(1)]], \
    device const char* x [[buffer(2)]], device char* y [[buffer(3)]], \
    device const int32_t* expertOff [[buffer(4)]], device const int32_t* tileE [[buffer(5)]], \
    device const int32_t* tileR [[buffer(6)]], device const int32_t* tileCount [[buffer(7)]], \
    constant PTYPE& p [[buffer(8)]], constant uint& tileBlock [[buffer(9)]], \
    device const int32_t* sortedTok [[buffer(10)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint lid [[thread_index_in_threadgroup]], uint simd_gid [[simdgroup_index_in_threadgroup]]) { \
    threadgroup QWGFPTgFP4Lut tgLut; \
    FN<2>(w, sc, x, y, expertOff, tileE, tileR, tileCount, p, tileBlock, sortedTok, &tgLut, nullptr, tg, lid, simd_gid); \
}

#define QWG_MOE_NAX_BF16_KERNEL(NAME, PTYPE, FN) \
kernel void NAME( \
    device const uint32_t* w [[buffer(0)]], device const char* x [[buffer(1)]], \
    device char* y [[buffer(2)]], device const int32_t* expertOff [[buffer(3)]], \
    device const int32_t* tileE [[buffer(4)]], device const int32_t* tileR [[buffer(5)]], \
    device const int32_t* tileCount [[buffer(6)]], constant PTYPE& p [[buffer(7)]], \
    constant uint& tileBlock [[buffer(8)]], device const int32_t* sortedTok [[buffer(9)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], \
    uint simd_gid [[simdgroup_index_in_threadgroup]]) { \
    threadgroup ushort4 bShU4[64 * 9]; \
    FN<3>(w, nullptr, x, y, expertOff, tileE, tileR, tileCount, p, tileBlock, sortedTok, nullptr, bShU4, tg, lid, simd_gid); \
}

QWG_MOE_NAX_MXFP4_KERNEL(qwg_moe_nax_gemm_mxfp4_g32, QWGemmFPSgMoEParams, qwg_moe_nax_blk_dispatch)
QWG_MOE_NAX_MXFP4_KERNEL(qwg_moe_nax_gemm_mxfp4_g32_relu2, QWGemmFPSgMoEParams, qwg_moe_nax_blk_relu2_dispatch)
QWG_MOE_NAX_MXFP4_KERNEL(qwg_moe_nax_gemm_mxfp4_g32_swiglu, QWGemmFPSgMoESwigluParams, qwg_moe_nax_blk_swiglu_dispatch)
QWG_MOE_NAX_BF16_KERNEL(qwg_moe_nax_gemm_bf16, QWGemmFPSgMoEParams, qwg_moe_nax_blk_dispatch)
QWG_MOE_NAX_BF16_KERNEL(qwg_moe_nax_gemm_bf16_swiglu, QWGemmFPSgMoESwigluParams, qwg_moe_nax_blk_swiglu_dispatch)
#endif // !defined(QW_DISABLE_NAX)

#define QWG_MOE_SG_MXFP4_KERNEL(NAME, PTYPE, TGMEM, FN) \
kernel void NAME( \
    device const uint32_t* w [[buffer(0)]], device const uchar* sc [[buffer(1)]], \
    device const char* x [[buffer(2)]], device char* y [[buffer(3)]], \
    device const int32_t* expertOff [[buffer(4)]], device const int32_t* tileE [[buffer(5)]], \
    device const int32_t* tileR [[buffer(6)]], device const int32_t* tileCount [[buffer(7)]], \
    constant PTYPE& p [[buffer(8)]], constant uint& tileBlock [[buffer(9)]], \
    device const int32_t* sortedTok [[buffer(10)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint lid [[thread_index_in_threadgroup]], uint simd_gid [[simdgroup_index_in_threadgroup]]) { \
    threadgroup QWGFPSgTgLut tgLut; threadgroup TGMEM tgMem; \
    FN<2>(w, sc, nullptr, x, y, expertOff, tileE, tileR, tileCount, p, tileBlock, sortedTok, &tgLut, tgMem, tg, lid, simd_gid); \
}

#define QWG_MOE_SG_BF16_KERNEL(NAME, PTYPE, TGMEM, FN) \
kernel void NAME( \
    device const uint32_t* w [[buffer(0)]], device const char* x [[buffer(1)]], \
    device char* y [[buffer(2)]], device const int32_t* expertOff [[buffer(3)]], \
    device const int32_t* tileE [[buffer(4)]], device const int32_t* tileR [[buffer(5)]], \
    device const int32_t* tileCount [[buffer(6)]], constant PTYPE& p [[buffer(7)]], \
    constant uint& tileBlock [[buffer(8)]], device const int32_t* sortedTok [[buffer(9)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], \
    uint simd_gid [[simdgroup_index_in_threadgroup]]) { \
    threadgroup TGMEM tgMem; \
    FN<3>(w, nullptr, nullptr, x, y, expertOff, tileE, tileR, tileCount, p, tileBlock, sortedTok, nullptr, tgMem, tg, lid, simd_gid); \
}

QWG_MOE_SG_MXFP4_KERNEL(qwg_moe_sg_gemm_mxfp4_g32, QWGemmFPSgMoEParams, QWGFPSgMoETileMem, qwg_moe_sg_fp_dispatch)
QWG_MOE_SG_MXFP4_KERNEL(qwg_moe_sg_gemm_mxfp4_g32_relu2, QWGemmFPSgMoEParams, QWGFPSgMoETileMem, qwg_moe_sg_fp_relu2_dispatch)
QWG_MOE_SG_MXFP4_KERNEL(qwg_moe_sg_gemm_mxfp4_g32_swiglu, QWGemmFPSgMoESwigluParams, QWGFPSgSwigluMem, qwg_moe_sg_fp_swiglu_dispatch)
QWG_MOE_SG_BF16_KERNEL(qwg_moe_sg_gemm_bf16, QWGemmFPSgMoEParams, QWGFPSgMoETileMem, qwg_moe_sg_fp_dispatch)
QWG_MOE_SG_BF16_KERNEL(qwg_moe_sg_gemm_bf16_swiglu, QWGemmFPSgMoESwigluParams, QWGFPSgSwigluMem, qwg_moe_sg_fp_swiglu_dispatch)

kernel void qwg_moe_compact_mxfp4_gate_up_swiglu(
    device const char* x [[buffer(0)]], device const uint32_t* gateW [[buffer(1)]],
    device const uchar* gateSc [[buffer(2)]], device const uint32_t* upW [[buffer(3)]],
    device const uchar* upSc [[buffer(4)]], device const int32_t* expertOff [[buffer(5)]],
    device const int32_t* activeExperts [[buffer(6)]], device const uint* activeArgs [[buffer(7)]],
    device const int32_t* sortedTok [[buffer(8)]], device const int32_t* sortedPairIdx [[buffer(9)]],
    device char* actOut [[buffer(10)]], constant QWGemmFPCompactMoEParams& p [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    qwg_moe_cb_gu_entry<false, false>(x, gateW, gateSc, upW, upSc, expertOff, activeExperts, activeArgs, sortedTok, sortedPairIdx, actOut, p, tg, simd_id, lane);
}

kernel void qwg_moe_compact_mxfp4_gate_up_swiglu_t1(
    device const char* x [[buffer(0)]], device const uint32_t* gateW [[buffer(1)]],
    device const uchar* gateSc [[buffer(2)]], device const uint32_t* upW [[buffer(3)]],
    device const uchar* upSc [[buffer(4)]], device const int32_t* activeExperts [[buffer(6)]],
    device char* actOut [[buffer(10)]], constant QWGemmFPCompactMoEParams& p [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    qwg_moe_cb_gu_entry<false, true>(x, gateW, gateSc, upW, upSc, nullptr, activeExperts, nullptr, nullptr, nullptr, actOut, p, tg, simd_id, lane);
}

kernel void qwg_moe_compact_mxfp4_down(
    device const char* actIn [[buffer(0)]], device const uint32_t* downW [[buffer(1)]],
    device const uchar* downSc [[buffer(2)]], device const int32_t* expertOff [[buffer(3)]],
    device const int32_t* activeExperts [[buffer(4)]], device const uint* activeArgs [[buffer(5)]],
    device const int32_t* sortedPairIdx [[buffer(6)]], device char* slotOut [[buffer(7)]],
    constant QWGemmFPCompactMoEParams& p [[buffer(8)]],
    device const int32_t* sortedTok [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    qwg_moe_cb_dn_entry<false, false>(actIn, downW, downSc, expertOff, activeExperts, activeArgs, sortedPairIdx, slotOut, p, sortedTok, tg, simd_id, lane);
}

kernel void qwg_moe_compact_mxfp4_down_t1(
    device const char* actIn [[buffer(0)]], device const uint32_t* downW [[buffer(1)]],
    device const uchar* downSc [[buffer(2)]], device const int32_t* activeExperts [[buffer(4)]],
    device char* slotOut [[buffer(7)]], constant QWGemmFPCompactMoEParams& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    qwg_moe_cb_dn_entry<false, true>(actIn, downW, downSc, nullptr, activeExperts, nullptr, nullptr, slotOut, p, nullptr, tg, simd_id, lane);
}

kernel void qwg_moe_compact_mxfp4_down_relu2(
    device const char* actIn [[buffer(0)]], device const uint32_t* downW [[buffer(1)]],
    device const uchar* downSc [[buffer(2)]], device const int32_t* expertOff [[buffer(3)]],
    device const int32_t* activeExperts [[buffer(4)]], device const uint* activeArgs [[buffer(5)]],
    device const int32_t* sortedPairIdx [[buffer(6)]], device char* slotOut [[buffer(7)]],
    constant QWGemmFPCompactMoEParams& p [[buffer(8)]],
    device const int32_t* sortedTok [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    qwg_moe_cb_dn_entry<false, false, true>(actIn, downW, downSc, expertOff, activeExperts, activeArgs, sortedPairIdx, slotOut, p, sortedTok, tg, simd_id, lane);
}

kernel void qwg_moe_compact_mxfp4_down_t1_relu2(
    device const char* actIn [[buffer(0)]], device const uint32_t* downW [[buffer(1)]],
    device const uchar* downSc [[buffer(2)]], device const int32_t* activeExperts [[buffer(4)]],
    device char* slotOut [[buffer(7)]], constant QWGemmFPCompactMoEParams& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    qwg_moe_cb_dn_entry<false, true, true>(actIn, downW, downSc, nullptr, activeExperts, nullptr, nullptr, slotOut, p, nullptr, tg, simd_id, lane);
}

kernel void qwg_moe_compact_bf16_gate_up_swiglu(
    device const char* x [[buffer(0)]], device const uint32_t* gateW [[buffer(1)]],
    device const uint32_t* upW [[buffer(2)]], device const int32_t* expertOff [[buffer(3)]],
    device const int32_t* activeExperts [[buffer(4)]], device const uint* activeArgs [[buffer(5)]],
    device const int32_t* sortedTok [[buffer(6)]], device const int32_t* sortedPairIdx [[buffer(7)]],
    device char* actOut [[buffer(8)]], constant QWGemmFPCompactMoEParams& p [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    qwg_moe_cb_gu_entry<true, false>(x, gateW, nullptr, upW, nullptr, expertOff, activeExperts, activeArgs, sortedTok, sortedPairIdx, actOut, p, tg, simd_id, lane);
}

kernel void qwg_moe_compact_bf16_gate_up_swiglu_t1(
    device const char* x [[buffer(0)]], device const uint32_t* gateW [[buffer(1)]],
    device const uint32_t* upW [[buffer(2)]], device const int32_t* activeExperts [[buffer(4)]],
    device char* actOut [[buffer(8)]], constant QWGemmFPCompactMoEParams& p [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    qwg_moe_cb_gu_entry<true, true>(x, gateW, nullptr, upW, nullptr, nullptr, activeExperts, nullptr, nullptr, nullptr, actOut, p, tg, simd_id, lane);
}

kernel void qwg_moe_compact_bf16_down(
    device const char* actIn [[buffer(0)]], device const uint32_t* downW [[buffer(1)]],
    device const int32_t* expertOff [[buffer(2)]], device const int32_t* activeExperts [[buffer(3)]],
    device const uint* activeArgs [[buffer(4)]], device const int32_t* sortedPairIdx [[buffer(5)]],
    device char* slotOut [[buffer(6)]], constant QWGemmFPCompactMoEParams& p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    qwg_moe_cb_dn_entry<true, false>(actIn, downW, nullptr, expertOff, activeExperts, activeArgs, sortedPairIdx, slotOut, p, nullptr, tg, simd_id, lane);
}

kernel void qwg_moe_compact_bf16_down_t1(
    device const char* actIn [[buffer(0)]], device const uint32_t* downW [[buffer(1)]],
    device const int32_t* activeExperts [[buffer(3)]], device char* slotOut [[buffer(6)]],
    constant QWGemmFPCompactMoEParams& p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    qwg_moe_cb_dn_entry<true, true>(actIn, downW, nullptr, nullptr, activeExperts, nullptr, nullptr, slotOut, p, nullptr, tg, simd_id, lane);
}
