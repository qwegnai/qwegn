// qwgemm_shvq23_tg16_nax.metal — Low-SRAM NAX small-M (M <= 16) GEMM
// for SHVQ{2,3}_G{32,64,128,256} (BN=64 and intra-TG BN=32 WK=2 modes).
#if !defined(QW_DISABLE_NAX)
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "Metal 4 NAX kernels require -mmacosx-version-min=26.2"
#endif
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "include/qw_shvq_tables.metalh"
#include "include/qw_gemm_nax.metalh"
using namespace metal;

template <int BITS>
METAL_FUNC void qwg_shvq23_frag8_sc(const device uchar* p, uint q0, half sc,
                                    threadgroup const ushort4* lut16,
                                    thread half4 &lo, thread half4 &hi) {
    if constexpr (BITS == 2) {
        const uint oct0 = q0 >> 1u, h0 = q0 & 1u;
        const uint oct1 = (q0 + 4u) >> 1u, h1 = (q0 + 4u) & 1u;
        const ushort pk0 = *(const device ushort*)(p + 2u * oct0);
        const ushort pk1 = *(const device ushort*)(p + 2u * oct1);
        const uint s0 = (uint(pk0 & 0xFFu) >> (h0 * 4u)) & 0x0Fu;
        const uint s1 = (uint(pk1 & 0xFFu) >> (h1 * 4u)) & 0x0Fu;
        const ushort4 p0 = lut16[(uint(pk0 >> 8u) << 1u) + h0];
        const ushort4 p1 = lut16[(uint(pk1 >> 8u) << 1u) + h1];
        lo = as_type<half4>(p0 | ((ushort4(ushort(s0)) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u))) * sc;
        hi = as_type<half4>(p1 | ((ushort4(ushort(s1)) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u))) * sc;
    } else {
        const uint oct0 = q0 >> 1u, h0 = q0 & 1u;
        const uint oct1 = (q0 + 4u) >> 1u, h1 = (q0 + 4u) & 1u;
        const uint s0 = (uint(p[3u * oct0]) >> (h0 * 4u)) & 0x0Fu;
        const uint s1 = (uint(p[3u * oct1]) >> (h1 * 4u)) & 0x0Fu;
        const ushort4 p0 = lut16[uint(p[3u * oct0 + 1u + h0])];
        const ushort4 p1 = lut16[uint(p[3u * oct1 + 1u + h1])];
        lo = as_type<half4>(p0 | ((ushort4(ushort(s0)) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u))) * sc;
        hi = as_type<half4>(p1 | ((ushort4(ushort(s1)) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u))) * sc;
    }
}

template <int BITS, short TN, bool ALIGNED_M, bool ALIGNED_N>
METAL_FUNC void qwg_shvq23_g64_step(
    const device half* xh, int K, short sgp_sm,
    const device char* aqGroupBase, uint aqRowBytes, short tn, short tgp_bn, short2 sc,
    threadgroup const ushort4* lut16,
    thread mlx::steel::NAXTile<float, 1, TN>& Dtile) {
    mlx::steel::NAXTile<half, 1, 2> Ah0, Ah1;
    mlx::steel::NAXTile<half, TN, 2> Bt0, Bt1;
    if constexpr (ALIGNED_M) { Ah0.load(xh, K); Ah1.load(xh + 32, K); }
    else { Ah0.load_safe(xh, K, short2(32, sgp_sm)); Ah1.load_safe(xh + 32, K, short2(32, sgp_sm)); }
    const uint qBase = uint(sc.x) >> 2u;
    mlx::steel::const_for_loop<0, TN, 1>([&](auto idx_row) {
        thread auto& f00 = Bt0.template frag_at<idx_row.value, 0>();
        thread auto& f01 = Bt0.template frag_at<idx_row.value, 1>();
        thread auto& f10 = Bt1.template frag_at<idx_row.value, 0>();
        thread auto& f11 = Bt1.template frag_at<idx_row.value, 1>();
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 2; ++i) {
            const int r_tile = tn + idx_row.value * 16 + int(sc.y) + int(i) * 8;
            if (ALIGNED_N || r_tile < tgp_bn) {
                const device char* gp = aqGroupBase + static_cast<int64_t>(r_tile) * aqRowBytes;
                const half scH = *(const device half*)gp;
                const device uchar* p = (const device uchar*)(gp + 2);
                half4 lo0, hi0, lo1, hi1;
                qwg_shvq23_frag8_sc<BITS>(p, qBase, scH, lut16, lo0, hi0);
                qwg_shvq23_frag8_sc<BITS>(p, qBase + 8u, scH, lut16, lo1, hi1);
                f00[i * 4 + 0] = lo0.x; f00[i * 4 + 1] = lo0.y; f00[i * 4 + 2] = lo0.z; f00[i * 4 + 3] = lo0.w;
                f01[i * 4 + 0] = hi0.x; f01[i * 4 + 1] = hi0.y; f01[i * 4 + 2] = hi0.z; f01[i * 4 + 3] = hi0.w;
                f10[i * 4 + 0] = lo1.x; f10[i * 4 + 1] = lo1.y; f10[i * 4 + 2] = lo1.z; f10[i * 4 + 3] = lo1.w;
                f11[i * 4 + 0] = hi1.x; f11[i * 4 + 1] = hi1.y; f11[i * 4 + 2] = hi1.z; f11[i * 4 + 3] = hi1.w;
            } else {
                for (short z = 0; z < 4; ++z) {
                    f00[i * 4 + z] = half(0); f01[i * 4 + z] = half(0);
                    f10[i * 4 + z] = half(0); f11[i * 4 + z] = half(0);
                }
            }
        }
    });
    mlx::steel::tile_matmad_nax(Dtile, Ah0, metal::bool_constant<false>{}, Bt0, metal::bool_constant<true>{});
    mlx::steel::tile_matmad_nax(Dtile, Ah1, metal::bool_constant<false>{}, Bt1, metal::bool_constant<true>{});
}

template <int BITS, int GROUP, typename OutT>
METAL_FUNC void qwg_shvq23_nax_tg16_m16_impl(const device char* w, const device half* xh, device OutT* y,
                                             int K, int N, int M, uint3 tid, uint simd_gid,
                                             threadgroup const ushort4* lut16) {
    constexpr int BM = 16, BN = 64, WM = 1, WN = 4;
    constexpr short SM = BM / WM, SN = BN / WN, TM = SM / 16, TN = SN / 16, TK = 2;
    constexpr uint aqGroupBytes = qwg_shvq_group_bytes(BITS, GROUP);
    constexpr uint slicesPerGroup = uint(GROUP) >> 5u;
    const int K_g = K / 32, y_row = int(tid.y) * BM, y_col = int(tid.x) * BN;
    const short tm = SM * short(simd_gid / WN), tn = SN * short(simd_gid % WN);
    const short sgp_sm = short(min(int(SM), M - (y_row + int(tm))));
    const short sgp_sn = short(min(int(SN), N - (y_col + int(tn))));
    const short tgp_bn = short(min(BN, N - y_col));
    if (sgp_sm <= 0 || sgp_sn <= 0) return;

    xh += (y_row + tm) * static_cast<int64_t>(K);
    y += y_row * static_cast<int64_t>(N) + y_col;
    const uint aqRowBytes = uint(K / GROUP) * aqGroupBytes;
    const device char* w_aq_tile = w + static_cast<int64_t>(y_col) * aqRowBytes;
    const short2 sc = mlx::steel::BaseNAXFrag::get_coord();
    mlx::steel::NAXTile<float, TM, TN> Dtile;
    Dtile.clear();

    mlx::steel::dispatch_bool(sgp_sm == SM, [&](auto kAlignedM) {
        mlx::steel::dispatch_bool(tgp_bn == BN, [&](auto kAlignedN) {
            if constexpr (GROUP == 64) {
                const int K_grp = K / 64;
                for (int grp = 0; grp < K_grp; ++grp) {
                    const device char* aqGroupBase = w_aq_tile + static_cast<int64_t>(grp) * aqGroupBytes;
                    qwg_shvq23_g64_step<BITS, TN, kAlignedM.value, kAlignedN.value>(
                        xh, K, sgp_sm, aqGroupBase, aqRowBytes, tn, tgp_bn, sc, lut16, Dtile);
                    xh += 64;
                }
            } else {
                for (int g = 0; g < K_g; ++g) {
                    mlx::steel::NAXTile<half, TM, TK> Ah;
                    mlx::steel::NAXTile<half, TN, TK> Btile;
                    if constexpr (kAlignedM.value) Ah.load(xh, K);
                    else Ah.load_safe(xh, K, short2(32, sgp_sm));
                    const uint groupIdx = uint(g) / slicesPerGroup;
                    const uint colInGroup = ((uint(g) & (slicesPerGroup - 1u)) << 5u) + uint(sc.x);
                    const device char* aqGroupBase = w_aq_tile + static_cast<int64_t>(groupIdx) * aqGroupBytes;
                    mlx::steel::const_for_loop<0, TN, 1>([&](auto idx_row) {
                        thread auto& f0 = Btile.template frag_at<idx_row.value, 0>();
                        thread auto& f1 = Btile.template frag_at<idx_row.value, 1>();
                        STEEL_PRAGMA_UNROLL
                        for (short i = 0; i < 2; ++i) {
                            const int r_tile = tn + idx_row.value * 16 + int(sc.y) + int(i) * 8;
                            if (kAlignedN.value || r_tile < tgp_bn) {
                                const device char* gp = aqGroupBase + static_cast<int64_t>(r_tile) * aqRowBytes;
                                const half scH = *(const device half*)gp;
                                half4 lo, hi;
                                qwg_shvq23_frag8_sc<BITS>((const device uchar*)(gp + 2), colInGroup >> 2u, scH, lut16, lo, hi);
                                f0[i * 4 + 0] = lo.x; f0[i * 4 + 1] = lo.y; f0[i * 4 + 2] = lo.z; f0[i * 4 + 3] = lo.w;
                                f1[i * 4 + 0] = hi.x; f1[i * 4 + 1] = hi.y; f1[i * 4 + 2] = hi.z; f1[i * 4 + 3] = hi.w;
                            } else {
                                for (short z = 0; z < 4; ++z) { f0[i * 4 + z] = half(0); f1[i * 4 + z] = half(0); }
                            }
                        }
                    });
                    mlx::steel::tile_matmad_nax(Dtile, Ah, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{});
                    xh += 32;
                }
            }
            if constexpr (kAlignedM.value && kAlignedN.value) Dtile.store(y + tm * N + tn, N);
            else Dtile.store_safe(y + tm * N + tn, N, short2(sgp_sn, sgp_sm));
        });
    });
}

template <int BITS, int GROUP, typename OutT>
METAL_FUNC void qwg_shvq23_nax_tg16_wk2_impl(const device char* w, const device half* xh, device OutT* y,
                                             int K, int N, int M, uint3 tid, uint simd_gid,
                                             threadgroup const ushort4* lut16, threadgroup float* red) {
    constexpr uint aqGroupBytes = qwg_shvq_group_bytes(BITS, GROUP);
    constexpr uint slicesPerGroup = uint(GROUP) >> 5u;
    const int y_row = int(tid.y) * 16, y_col = int(tid.x) * 32;
    const short sgp_sm = short(min(16, M - y_row));
    if (sgp_sm <= 0) return;

    const uint nSub = simd_gid >> 1u, kSub = simd_gid & 1u;
    const short tn = short(nSub) * 16;
    xh += static_cast<int64_t>(y_row) * K;
    y += static_cast<int64_t>(y_row) * N + y_col;
    const uint aqRowBytes = uint(K / GROUP) * aqGroupBytes;
    const device char* w_aq_tile = w + static_cast<int64_t>(y_col) * aqRowBytes;
    const short2 sc = mlx::steel::BaseNAXFrag::get_coord();
    mlx::steel::NAXTile<float, 1, 1> Dtile;
    Dtile.clear();

    mlx::steel::dispatch_bool(sgp_sm == 16, [&](auto kAlignedM) {
        if constexpr (GROUP == 64) {
            const int K_grp = K / 64;
            for (int grp = int(kSub); grp < K_grp; grp += 2) {
                qwg_shvq23_g64_step<BITS, 1, kAlignedM.value, true>(
                    xh + grp * 64, K, sgp_sm,
                    w_aq_tile + static_cast<int64_t>(grp) * aqGroupBytes,
                    aqRowBytes, tn, 32, sc, lut16, Dtile);
            }
        } else {
            const int K_g = K / 32;
            for (int g = int(kSub); g < K_g; g += 2) {
                mlx::steel::NAXTile<half, 1, 2> Ah, Btile;
                if constexpr (kAlignedM.value) Ah.load(xh + g * 32, K);
                else Ah.load_safe(xh + g * 32, K, short2(32, sgp_sm));
                const uint groupIdx = uint(g) / slicesPerGroup;
                const uint colInGroup = ((uint(g) & (slicesPerGroup - 1u)) << 5u) + uint(sc.x);
                const device char* aqGroupBase = w_aq_tile + static_cast<int64_t>(groupIdx) * aqGroupBytes;
                thread auto& f0 = Btile.template frag_at<0, 0>();
                thread auto& f1 = Btile.template frag_at<0, 1>();
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < 2; ++i) {
                    const int r_tile = tn + int(sc.y) + int(i) * 8;
                    const device char* gp = aqGroupBase + static_cast<int64_t>(r_tile) * aqRowBytes;
                    const half scH = *(const device half*)gp;
                    half4 lo, hi;
                    qwg_shvq23_frag8_sc<BITS>((const device uchar*)(gp + 2), colInGroup >> 2u, scH, lut16, lo, hi);
                    f0[i * 4 + 0] = lo.x; f0[i * 4 + 1] = lo.y; f0[i * 4 + 2] = lo.z; f0[i * 4 + 3] = lo.w;
                    f1[i * 4 + 0] = hi.x; f1[i * 4 + 1] = hi.y; f1[i * 4 + 2] = hi.z; f1[i * 4 + 3] = hi.w;
                }
                mlx::steel::tile_matmad_nax(Dtile, Ah, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{});
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* redSlice = red + int(nSub) * 256;
        thread auto& df = Dtile.template frag_at<0, 0>();
        if (kSub == 1u) {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 2; ++i) {
                const int rr = int(sc.y) + int(i) * 8;
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < 4; ++j) redSlice[rr * 16 + int(sc.x) + int(j)] = df[i * 4 + j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kSub == 0u) {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 2; ++i) {
                const int rr = int(sc.y) + int(i) * 8;
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < 4; ++j) df[i * 4 + j] += redSlice[rr * 16 + int(sc.x) + int(j)];
            }
            if constexpr (kAlignedM.value) Dtile.store(y + tn, N);
            else Dtile.store_safe(y + tn, N, short2(16, sgp_sm));
        }
    });
}

template <int BITS, int GROUP, typename OutT>
METAL_FUNC void qwg_shvq23_nax_tg16_wk4_impl(const device char* w, const device half* xh, device OutT* y,
                                             int K, int N, int M, uint3 tid, uint simd_gid,
                                             threadgroup const ushort4* lut16, threadgroup float* red) {
    constexpr uint aqGroupBytes = qwg_shvq_group_bytes(BITS, GROUP);
    constexpr uint slicesPerGroup = uint(GROUP) >> 5u;
    const int y_row = int(tid.y) * 16, y_col = int(tid.x) * 16;
    const short sgp_sm = short(min(16, M - y_row));
    if (sgp_sm <= 0) return;

    xh += static_cast<int64_t>(y_row) * K;
    y += static_cast<int64_t>(y_row) * N + y_col;
    const uint aqRowBytes = uint(K / GROUP) * aqGroupBytes;
    const device char* w_aq_tile = w + static_cast<int64_t>(y_col) * aqRowBytes;
    const short2 sc = mlx::steel::BaseNAXFrag::get_coord();
    mlx::steel::NAXTile<float, 1, 1> Dtile;
    Dtile.clear();

    mlx::steel::dispatch_bool(sgp_sm == 16, [&](auto kAlignedM) {
        if constexpr (GROUP == 64) {
            const int K_grp = K / 64;
            for (int grp = int(simd_gid); grp < K_grp; grp += 4) {
                qwg_shvq23_g64_step<BITS, 1, kAlignedM.value, true>(
                    xh + grp * 64, K, sgp_sm,
                    w_aq_tile + static_cast<int64_t>(grp) * aqGroupBytes,
                    aqRowBytes, 0, 16, sc, lut16, Dtile);
            }
        } else {
            const int K_g = K / 32;
            for (int g = int(simd_gid); g < K_g; g += 4) {
                mlx::steel::NAXTile<half, 1, 2> Ah, Btile;
                if constexpr (kAlignedM.value) Ah.load(xh + g * 32, K);
                else Ah.load_safe(xh + g * 32, K, short2(32, sgp_sm));
                const uint groupIdx = uint(g) / slicesPerGroup;
                const uint colInGroup = ((uint(g) & (slicesPerGroup - 1u)) << 5u) + uint(sc.x);
                const device char* aqGroupBase = w_aq_tile + static_cast<int64_t>(groupIdx) * aqGroupBytes;
                thread auto& f0 = Btile.template frag_at<0, 0>();
                thread auto& f1 = Btile.template frag_at<0, 1>();
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < 2; ++i) {
                    const int r_tile = int(sc.y) + int(i) * 8;
                    const device char* gp = aqGroupBase + static_cast<int64_t>(r_tile) * aqRowBytes;
                    const half scH = *(const device half*)gp;
                    half4 lo, hi;
                    qwg_shvq23_frag8_sc<BITS>((const device uchar*)(gp + 2), colInGroup >> 2u, scH, lut16, lo, hi);
                    f0[i * 4 + 0] = lo.x; f0[i * 4 + 1] = lo.y; f0[i * 4 + 2] = lo.z; f0[i * 4 + 3] = lo.w;
                    f1[i * 4 + 0] = hi.x; f1[i * 4 + 1] = hi.y; f1[i * 4 + 2] = hi.z; f1[i * 4 + 3] = hi.w;
                }
                mlx::steel::tile_matmad_nax(Dtile, Ah, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{});
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        thread auto& df = Dtile.template frag_at<0, 0>();
        if (simd_gid > 0u) {
            threadgroup float* redSlice = red + int(simd_gid - 1u) * 256;
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 2; ++i) {
                const int rr = int(sc.y) + int(i) * 8;
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < 4; ++j) redSlice[rr * 16 + int(sc.x) + int(j)] = df[i * 4 + j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_gid == 0u) {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 2; ++i) {
                const int rr = int(sc.y) + int(i) * 8;
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < 4; ++j) {
                    const int idx = rr * 16 + int(sc.x) + int(j);
                    df[i * 4 + j] += red[idx] + red[256 + idx] + red[512 + idx];
                }
            }
            if constexpr (kAlignedM.value) Dtile.store(y, N);
            else Dtile.store_safe(y, N, short2(16, sgp_sm));
        }
    });
}

#define QW_SHVQ23_NAX_TG16(BITS, GROUP)                                                \
    kernel void qwg_gemm_shvq##BITS##_g##GROUP##_nax_tg16_f32(                         \
        device const char* w   [[buffer(0)]],                                          \
        device const half* xh  [[buffer(1)]],                                          \
        device const half* xl  [[buffer(2)]],                                          \
        device float*      y32 [[buffer(3)]],                                          \
        constant uint& M [[buffer(4)]], constant uint& N [[buffer(5)]],                \
        constant uint& K [[buffer(6)]],                                                \
        uint3 tg       [[threadgroup_position_in_grid]],                               \
        uint  lid      [[thread_index_in_threadgroup]],                                \
        uint  simd_gid [[simdgroup_index_in_threadgroup]]) {                           \
        (void)xl;                                                                      \
        threadgroup union { ShvqTgLut<BITS> tgLut; float red[768]; } tgShared;         \
        tgShared.tgLut.load(lid, 128u);                                                \
        threadgroup_barrier(mem_flags::mem_threadgroup);                               \
        const int realM = int(M & 0x0FFFFFFFu);                                        \
        if ((M & 0x60000000u) == 0x60000000u) {                                        \
            if ((M & 0x80000000u) != 0u) {                                             \
                qwg_shvq23_nax_tg16_wk4_impl<BITS, GROUP, half>(w, xh, (device half*)y32, int(K), int(N), realM, tg, simd_gid, tgShared.tgLut.ptr16(), tgShared.red); \
            } else if ((M & 0x10000000u) != 0u) {                                      \
                qwg_shvq23_nax_tg16_wk4_impl<BITS, GROUP, bfloat>(w, xh, (device bfloat*)y32, int(K), int(N), realM, tg, simd_gid, tgShared.tgLut.ptr16(), tgShared.red); \
            } else {                                                                   \
                qwg_shvq23_nax_tg16_wk4_impl<BITS, GROUP, float>(w, xh, y32, int(K), int(N), realM, tg, simd_gid, tgShared.tgLut.ptr16(), tgShared.red); \
            }                                                                          \
            return;                                                                    \
        }                                                                              \
        if ((M & 0x40000000u) != 0u) {                                                 \
            if ((M & 0x80000000u) != 0u) {                                             \
                qwg_shvq23_nax_tg16_wk2_impl<BITS, GROUP, half>(w, xh, (device half*)y32, int(K), int(N), realM, tg, simd_gid, tgShared.tgLut.ptr16(), tgShared.red); \
            } else if ((M & 0x10000000u) != 0u) {                                      \
                qwg_shvq23_nax_tg16_wk2_impl<BITS, GROUP, bfloat>(w, xh, (device bfloat*)y32, int(K), int(N), realM, tg, simd_gid, tgShared.tgLut.ptr16(), tgShared.red); \
            } else {                                                                   \
                qwg_shvq23_nax_tg16_wk2_impl<BITS, GROUP, float>(w, xh, y32, int(K), int(N), realM, tg, simd_gid, tgShared.tgLut.ptr16(), tgShared.red); \
            }                                                                          \
            return;                                                                    \
        }                                                                              \
        if ((M & 0x80000000u) != 0u) {                                                 \
            qwg_shvq23_nax_tg16_m16_impl<BITS, GROUP, half>(w, xh, (device half*)y32, int(K), int(N), realM, tg, simd_gid, tgShared.tgLut.ptr16()); \
        } else if ((M & 0x10000000u) != 0u) {                                          \
            qwg_shvq23_nax_tg16_m16_impl<BITS, GROUP, bfloat>(w, xh, (device bfloat*)y32, int(K), int(N), realM, tg, simd_gid, tgShared.tgLut.ptr16()); \
        } else {                                                                       \
            qwg_shvq23_nax_tg16_m16_impl<BITS, GROUP, float>(w, xh, y32, int(K), int(N), realM, tg, simd_gid, tgShared.tgLut.ptr16()); \
        }                                                                              \
    }

QW_SHVQ23_NAX_TG16(2, 32)
QW_SHVQ23_NAX_TG16(2, 64)
QW_SHVQ23_NAX_TG16(2, 128)
QW_SHVQ23_NAX_TG16(2, 256)
QW_SHVQ23_NAX_TG16(3, 32)
QW_SHVQ23_NAX_TG16(3, 64)
QW_SHVQ23_NAX_TG16(3, 128)
QW_SHVQ23_NAX_TG16(3, 256)
#endif
