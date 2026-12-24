// qwgemm_w4a8_nax.metal — Metal 4 INT8 NAX matmul2d W4A8 (G64/G128/G256) GEMM, SwiGLU, and LM-head argmax.
#if !defined(QW_DISABLE_NAX)
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || (__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200)
#error "Metal 4 NAX W4A8 kernels require -mmacosx-version-min=26.2 or newer (Law 29)"
#endif

#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_gemm_nax.metalh"
#include "../include/qw_w4a8_tile16.metalh"
#include "../include/qw_weight_basis.metalh"
using namespace metal;

template <uint BITS, uint SUBS, int TM, int TN>
METAL_FUNC void qw_w4a8_nax_sub_step(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const int8_t* xq_ptr,
    uint K, uint g, uint sub, uint bTileBase, uint nTiles, uint lane,
    thread NAXTile<int32_t, TM, TN>& Iacc)
{
    const uint Kg = K / (SUBS * 32u);
    NAXTile<int8_t, TM, 2> Atile;
    Atile.load(xq_ptr, int(K));

    NAXTile<int8_t, TN, 2> Btile;
    const_for_loop<0, TN, 1>([&](auto idx_n) {
        const uint bt = bTileBase + idx_n.value;
        if constexpr (BITS == 8u) {
            const uint4 w = (bt < nTiles) ? W[size_t(bt) * Kg + g].qs[sub][lane] : uint4(0u);
            Btile.template frag_at<idx_n.value, 0>() = as_type<vec<int8_t, 8>>(uint2(w.x, w.y));
            Btile.template frag_at<idx_n.value, 1>() = as_type<vec<int8_t, 8>>(uint2(w.z, w.w));
        } else {
            const uint2 w = (bt < nTiles) ? W[size_t(bt) * Kg + g].qs[sub][lane] : uint2(0u);
            Btile.template frag_at<idx_n.value, 0>() = as_type<vec<int8_t, 8>>(uint2(w.x & 0x0F0F0F0Fu, w.y & 0x0F0F0F0Fu));
            Btile.template frag_at<idx_n.value, 1>() = as_type<vec<int8_t, 8>>(uint2((w.x >> 4u) & 0x0F0F0F0Fu, (w.y >> 4u) & 0x0F0F0F0Fu));
        }
    });

    tile_matmad_nax(Iacc, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{});
}

template <uint BITS, uint SUBS, int TM, int TN>
METAL_FUNC void qw_w4a8_nax_kloop(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const int8_t* xq_ptr,
    device const float* Xsc,
    device const float* Xsum,
    uint M, uint K, uint gStart, uint gEnd, uint bTileBase, uint nTiles, short2 sc, uint lane,
    thread const uint* r_idx,
    thread NAXTile<float, TM, TN>& Dtile)
{
    constexpr uint GRP = SUBS * 32u;
    const uint Kg = K / GRP;
    _Pragma("clang loop unroll(disable)")
    for (uint g = gStart; g < gEnd; ++g) {
        NAXTile<int32_t, TM, TN> Iacc;
        Iacc.clear();

        if constexpr (TM == 1 && TN == 1) {
            _Pragma("clang loop unroll_count(2)")
            for (uint sub = 0; sub < SUBS; ++sub) {
                qw_w4a8_nax_sub_step<BITS, SUBS, TM, TN>(W, xq_ptr, K, g, sub, bTileBase, nTiles, lane, Iacc);
                xq_ptr += 32;
            }
        } else {
            _Pragma("clang loop unroll(disable)")
            for (uint sub = 0; sub < SUBS; ++sub) {
                qw_w4a8_nax_sub_step<BITS, SUBS, TM, TN>(W, xq_ptr, K, g, sub, bTileBase, nTiles, lane, Iacc);
                xq_ptr += 32;
            }
        }

        const size_t gBase = size_t(g) * M;
        float xscArr[TM * 2], xsArr[TM * 2];
        _Pragma("clang loop unroll(full)")
        for (int mm = 0; mm < TM; ++mm) {
            const size_t gm0 = gBase + r_idx[mm * 2 + 0];
            const size_t gm1 = gBase + r_idx[mm * 2 + 1];
            xscArr[mm * 2 + 0] = Xsc[gm0]; xsArr[mm * 2 + 0] = Xsum[gm0];
            xscArr[mm * 2 + 1] = Xsc[gm1]; xsArr[mm * 2 + 1] = Xsum[gm1];
        }
        const_for_loop<0, TN, 1>([&](auto idx_n) {
            constexpr short nn = idx_n.value;
            const uint bt = bTileBase + nn;
            const uint4 raw = (bt < nTiles) ? *(device const uint4*)(W[size_t(bt) * Kg + g].sb + sc.x) : uint4(0u);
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
                        d[j]      = fma(float(iv[j]),      sw[j] * xsc0, fma(sb[j], xbs0, d[j]));
                        d[4 + j]  = fma(float(iv[4 + j]),  sw[j] * xsc1, fma(sb[j], xbs1, d[4 + j]));
                    }
                } else {
                    _Pragma("clang loop unroll(full)")
                    for (short j = 0; j < 4; ++j) {
                        d[j]      = fma(fma(sb[j], xs0, float(iv[j])),      sw[j] * xsc0, d[j]);
                        d[4 + j]  = fma(fma(sb[j], xs1, float(iv[4 + j])),  sw[j] * xsc1, d[4 + j]);
                    }
                }
            });
        });
    }
}

template <uint BITS, uint SUBS, int BM, int BN, int WM, int WN>
METAL_FUNC void qw_w4a8_nax_gemm_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const int8_t* Xq,
    device const float* Xsc,
    device const float* Xsum,
    device void* Y,
    constant QWW4A8Params& p,
    uint2 tgid, uint sgid, uint lane)
{
    constexpr int SM = BM / WM, SN = BN / WN;
    constexpr int TM = SM / 16, TN = SN / 16;
    const uint m0 = tgid.y * BM, n0 = tgid.x * BN;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint tm = (sgid / WN) * SM, tn = (sgid % WN) * SN;
    if (m0 + tm >= p.M || n0 + tn >= p.N) return;

    const short2 sc = BaseNAXFrag::get_coord();
    NAXTile<float, TM, TN> Dtile;
    Dtile.clear();

    const uint Kg = p.K / (SUBS * 32u);
    const uint bTileBase = (n0 + tn) >> 4u;
    const short validM = short(min(uint(SM), p.M - (m0 + tm)));
    const bool alignedM = (validM == SM);

    uint r_idx[TM * 2];
    _Pragma("clang loop unroll(full)")
    for (int mm = 0; mm < TM; ++mm)
        for (int i = 0; i < 2; ++i)
            r_idx[mm * 2 + i] = min(m0 + tm + uint(mm * 16 + sc.y + i * 8), p.M - 1u);

    device const int8_t* xq_ptr = Xq + size_t(m0 + tm) * p.K;
    const uint nTiles = (p.N + 15u) >> 4u;
    qw_w4a8_nax_kloop<BITS, SUBS, TM, TN>(W, xq_ptr, Xsc, Xsum, p.M, p.K, 0u, Kg, bTileBase, nTiles, sc, lane, r_idx, Dtile);

    const uint epi = p.flags & 0xFFu;
    if (epi != 0u) {
        _Pragma("clang loop unroll(full)")
        for (short mm = 0; mm < TM; ++mm) {
            _Pragma("clang loop unroll(full)")
            for (short nn = 0; nn < TN; ++nn) {
                thread auto& d = Dtile.frag_at(mm, nn);
                _Pragma("clang loop unroll(full)")
                for (short idx = 0; idx < 8; ++idx) {
                    d[idx] = qw_w4a8_apply_epilogue(d[idx], epi, p.scale, p.logitScale, p.softcap);
                }
            }
        }
    }

    const short validN = short(min(uint(SN), p.N - (n0 + tn)));
    if ((p.flags & 0x100u) != 0u) {
        device float* out32 = (device float*)Y + size_t(m0 + tm) * p.yStride + (n0 + tn);
        if (alignedM && validN == SN) Dtile.store(out32, int(p.yStride));
        else Dtile.store_safe(out32, int(p.yStride), short2(validN, validM));
    } else if ((p.flags & 0x400u) != 0u) {
        device bfloat* outBF = (device bfloat*)Y + size_t(m0 + tm) * p.yStride + (n0 + tn);
        if (alignedM && validN == SN) Dtile.store(outBF, int(p.yStride));
        else Dtile.store_safe(outBF, int(p.yStride), short2(validN, validM));
    } else {
        device half* out16 = (device half*)Y + size_t(m0 + tm) * p.yStride + (n0 + tn);
        if (alignedM && validN == SN) Dtile.store(out16, int(p.yStride));
        else Dtile.store_safe(out16, int(p.yStride), short2(validN, validM));
    }
}

template <uint BITS, uint SUBS>
METAL_FUNC void qw_w4a8_nax_m16_wk2_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const int8_t* Xq,
    device const float* Xsc,
    device const float* Xsum,
    device void* Y,
    constant QWW4A8Params& p,
    uint2 tgid, uint sgid, uint lane,
    threadgroup float* tgPart)
{
    constexpr uint GRP = SUBS * 32u;
    const uint m0 = tgid.y * 16u, n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint nSub = sgid & 1u;
    const uint kSplit = sgid >> 1u;
    const uint tn = nSub * 16u;
    const short2 sc = BaseNAXFrag::get_coord();
    const short validM = short(min(16u, p.M - m0));
    const bool alignedM = (validM == 16);

    const uint Kg = p.K / GRP;
    const uint gMid = Kg >> 1u;
    const uint gStart = (kSplit == 0u) ? 0u : gMid;
    const uint gEnd   = (kSplit == 0u) ? gMid : Kg;
    const uint r_idx[2] = {min(m0 + uint(sc.y), p.M - 1u), min(m0 + uint(sc.y + 8), p.M - 1u)};

    NAXTile<float, 1, 1> Dtile;
    Dtile.clear();
    if (n0 + tn < p.N) {
        device const int8_t* xq_ptr = Xq + size_t(m0) * p.K + size_t(gStart) * GRP;
        const uint bTile = (n0 + tn) >> 4u;
        const uint nTiles = (p.N + 15u) >> 4u;
        qw_w4a8_nax_kloop<BITS, SUBS, 1, 1>(W, xq_ptr, Xsc, Xsum, p.M, p.K, gStart, gEnd, bTile, nTiles, sc, lane, r_idx, Dtile);
    }

    if (kSplit == 1u && n0 + tn < p.N) {
        Dtile.template store<float, 32, 1>(tgPart + tn);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kSplit == 0u && n0 + tn < p.N) {
        NAXTile<float, 1, 1> Ptile;
        Ptile.template load<float, 32, 1>(tgPart + tn);
        const uint epi = p.flags & 0xFFu;
        thread auto& d = Dtile.frag_at(0, 0);
        thread auto& pt = Ptile.frag_at(0, 0);
        _Pragma("clang loop unroll(full)")
        for (short idx = 0; idx < 8; ++idx) {
            float v = d[idx] + pt[idx];
            if (epi != 0u) v = qw_w4a8_apply_epilogue(v, epi, p.scale, p.logitScale, p.softcap);
            d[idx] = v;
        }
        const short validN = short(min(16u, p.N - (n0 + tn)));
        if ((p.flags & 0x100u) != 0u) {
            device float* out32 = (device float*)Y + size_t(m0) * p.yStride + (n0 + tn);
            if (alignedM && validN == 16) Dtile.store(out32, int(p.yStride));
            else Dtile.store_safe(out32, int(p.yStride), short2(validN, validM));
        } else if ((p.flags & 0x400u) != 0u) {
            device bfloat* outBF = (device bfloat*)Y + size_t(m0) * p.yStride + (n0 + tn);
            if (alignedM && validN == 16) Dtile.store(outBF, int(p.yStride));
            else Dtile.store_safe(outBF, int(p.yStride), short2(validN, validM));
        } else {
            device half* out16 = (device half*)Y + size_t(m0) * p.yStride + (n0 + tn);
            if (alignedM && validN == 16) Dtile.store(out16, int(p.yStride));
            else Dtile.store_safe(out16, int(p.yStride), short2(validN, validM));
        }
    }
}

METAL_FUNC void qw_w4a8_swiglu_store_row8(
    threadgroup const half* tgGateRow,
    threadgroup const half* tgUpRow,
    device half* outRow,
    uint col0, uint validCols)
{
    const half4 g0 = *(threadgroup const half4*)(tgGateRow + col0);
    const half4 g1 = *(threadgroup const half4*)(tgGateRow + col0 + 4u);
    const half4 u0 = *(threadgroup const half4*)(tgUpRow + col0);
    const half4 u1 = *(threadgroup const half4*)(tgUpRow + col0 + 4u);
    const half4 o0 = half4(
        half(qwg_swiglu_mul(float(g0.x), float(u0.x))),
        half(qwg_swiglu_mul(float(g0.y), float(u0.y))),
        half(qwg_swiglu_mul(float(g0.z), float(u0.z))),
        half(qwg_swiglu_mul(float(g0.w), float(u0.w))));
    const half4 o1 = half4(
        half(qwg_swiglu_mul(float(g1.x), float(u1.x))),
        half(qwg_swiglu_mul(float(g1.y), float(u1.y))),
        half(qwg_swiglu_mul(float(g1.z), float(u1.z))),
        half(qwg_swiglu_mul(float(g1.w), float(u1.w))));
    if (col0 + 8u <= validCols) {
        device half4* op = (device half4*)(outRow + col0);
        op[0] = o0;
        op[1] = o1;
    } else {
        for (uint j = 0; j < 4u; ++j) {
            if (col0 + j < validCols) outRow[col0 + j] = o0[j];
            if (col0 + 4u + j < validCols) outRow[col0 + 4u + j] = o1[j];
        }
    }
}

template <uint BITS, uint SUBS, int BM, int BN_OUT, int WM, int WN>
METAL_FUNC void qw_w4a8_nax_swiglu_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const int8_t* Xq,
    device const float* Xsc,
    device const float* Xsum,
    device half* Y,
    uint M, uint I, uint K, uint yStride,
    uint2 tgid, uint lid, uint sgid, uint lane,
    threadgroup half* tgGU)
{
    constexpr int SM = BM / WM;
    constexpr int SN = BN_OUT / (WN >> 1);
    constexpr int TM = SM / 16, TN = SN / 16;

    const uint yRow = tgid.y * uint(BM);
    const uint yCol = tgid.x * uint(BN_OUT);
    if (yRow >= M || yCol >= I) return;

    const uint isUp = (WN == 4) ? (sgid >> 1u) : (sgid & 1u);
    const uint wm   = (WN == 4) ? 0u : (sgid >> 1u);
    const uint sub  = (WN == 4) ? ((sgid & 1u) * uint(SN)) : 0u;
    const uint tm   = uint(SM) * wm;
    const uint wRowBase = (isUp != 0u ? I : 0u) + yCol + sub;
    threadgroup half* tgDst = tgGU + (isUp * uint(BM) + tm) * uint(BN_OUT) + sub;

    const short validM = (yRow + tm < M) ? short(min(uint(SM), M - (yRow + tm))) : short(0);
    NAXTile<float, TM, TN> Dtile;
    Dtile.clear();

    if (wm < uint(WM) && validM > 0 && yCol + sub < I) {
        const short2 sc = BaseNAXFrag::get_coord();
        const uint Kg = K / (SUBS * 32u);
        const uint bTileBase = wRowBase >> 4u;
        uint r_idx[TM * 2];
        _Pragma("clang loop unroll(full)")
        for (int mm = 0; mm < TM; ++mm)
            for (int i = 0; i < 2; ++i)
                r_idx[mm * 2 + i] = min(yRow + tm + uint(mm * 16 + sc.y + i * 8), M - 1u);

        device const int8_t* xq_ptr = Xq + size_t(yRow + tm) * K;
        const uint nTiles = (isUp != 0u ? (2u * I) : I) >> 4u;
        qw_w4a8_nax_kloop<BITS, SUBS, TM, TN>(W, xq_ptr, Xsc, Xsum, M, K, 0u, Kg, bTileBase, nTiles, sc, lane, r_idx, Dtile);
        Dtile.template store<half, BN_OUT, 1>(tgDst);
    }

    const uint actualM = min(uint(BM), M - yRow);
    const uint validCols = min(uint(BN_OUT), I - yCol);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const half* tgGate = tgGU;
    threadgroup const half* tgUp   = tgGU + BM * BN_OUT;
    if (QW_SWIGLU_ROTATE_OUT) {
        constexpr uint numSG = uint(WM * WN);
        _Pragma("clang loop unroll(disable)")
        for (uint rr = sgid; rr < actualM; rr += numSG) {
            device half* outRow = Y + size_t(yRow + rr) * yStride + yCol;
            if constexpr (BN_OUT == 64) {
                const float r0 = qwg_fwht32_lane_always_f32(
                    qwg_swiglu_mul(float(tgGate[rr * 64u + lane]), float(tgUp[rr * 64u + lane])), lane);
                if (lane < validCols) outRow[lane] = half(r0);
                if (32u < validCols) {
                    const float r1 = qwg_fwht32_lane_always_f32(
                        qwg_swiglu_mul(float(tgGate[rr * 64u + 32u + lane]), float(tgUp[rr * 64u + 32u + lane])), lane);
                    if (32u + lane < validCols) outRow[32u + lane] = half(r1);
                }
            } else {
                const float r0 = qwg_fwht32_lane_always_f32(
                    qwg_swiglu_mul(float(tgGate[rr * 32u + lane]), float(tgUp[rr * 32u + lane])), lane);
                if (lane < validCols) outRow[lane] = half(r0);
            }
        }
    } else if constexpr (BN_OUT == 64) {
        const uint col0 = (lid & 7u) * 8u;
        constexpr uint rowStep = uint(WM * WN * 4);
        _Pragma("clang loop unroll(disable)")
        for (uint rr = (lid >> 3u); rr < actualM; rr += rowStep) {
            device half* outRow = Y + size_t(yRow + rr) * yStride + yCol;
            qw_w4a8_swiglu_store_row8(tgGate + rr * 64u, tgUp + rr * 64u, outRow, col0, validCols);
        }
    } else {
        const uint col0 = (lid & 3u) * 8u;
        constexpr uint rowStep = uint(WM * WN * 8);
        _Pragma("clang loop unroll(disable)")
        for (uint rr = (lid >> 2u); rr < actualM; rr += rowStep) {
            device half* outRow = Y + size_t(yRow + rr) * yStride + yCol;
            qw_w4a8_swiglu_store_row8(tgGate + rr * 32u, tgUp + rr * 32u, outRow, col0, validCols);
        }
    }
}

template <uint BITS, uint SUBS>
METAL_FUNC void qw_w4a8_nax_head_argmax_impl(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const int8_t* Xq,
    device const float* Xsc,
    device const float* Xsum,
    device float* Y,
    device uint* keysHi,
    device uint* keysLo,
    constant QWW4A8Params& p,
    uint tgx, uint sgid, uint lane,
    threadgroup float* tgLogits)
{
    const uint n0 = tgx * 64u;
    if (p.M == 0u || n0 >= p.N) return;

    const uint tn = sgid * 16u;
    const short2 sc = BaseNAXFrag::get_coord();
    const uint r_idx[2] = {min(uint(sc.y), p.M - 1u), min(uint(sc.y + 8), p.M - 1u)};

    NAXTile<float, 1, 1> Dtile;
    Dtile.clear();
    if (n0 + tn < p.N) {
        const uint Kg = p.K / (SUBS * 32u);
        const uint bTile = (n0 + tn) >> 4u;
        const uint nTiles = (p.N + 15u) >> 4u;
        qw_w4a8_nax_kloop<BITS, SUBS, 1, 1>(W, Xq, Xsc, Xsum, p.M, p.K, 0u, Kg, bTile, nTiles, sc, lane, r_idx, Dtile);
        Dtile.template store<float, 64, 1>(tgLogits + tn);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool writeLogits = (p.flags & 1u) != 0u;
    const uint c0 = lane * 2u, c1 = c0 + 1u;
    const uint row0 = n0 + c0, row1 = n0 + c1;
    _Pragma("clang loop unroll(disable)")
    for (uint m = sgid; m < p.M; m += 4u) {
        uint bh = qw_sortable_f32_u32(-INFINITY), bl = 0u;
        if (row0 < p.N) {
            const float v0 = qw_w4a8_apply_epilogue(tgLogits[m * 64u + c0], 4u, 1.0f, p.logitScale, p.softcap);
            if (writeLogits) Y[size_t(m) * p.N + row0] = v0;
            qw_w4a8_argmax_step(v0, row0, bh, bl);
        }
        if (row1 < p.N) {
            const float v1 = qw_w4a8_apply_epilogue(tgLogits[m * 64u + c1], 4u, 1.0f, p.logitScale, p.softcap);
            if (writeLogits) Y[size_t(m) * p.N + row1] = v1;
            qw_w4a8_argmax_step(v1, row1, bh, bl);
        }
        for (ushort mask = 16u; mask >= 1u; mask >>= 1u) {
            const uint oh = simd_shuffle_xor(bh, mask);
            const uint ol = simd_shuffle_xor(bl, mask);
            if (oh > bh || (oh == bh && ol > bl)) { bh = oh; bl = ol; }
        }
        if (lane == 0u) {
            const size_t slotIdx = size_t(m) * p.yStride + tgx;
            keysHi[slotIdx] = bh;
            keysLo[slotIdx] = bl;
        }
    }
}

#define QW_INT_NAX_SUITE(PREFIX, BITS, SUBS, TAG)                               \
    kernel void qwg_gemm_##PREFIX##_##TAG##_nax_m16_wk2(                        \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const int8_t* Xq [[buffer(1)]], device const float* Xsc [[buffer(2)]], \
        device const float* Xsum [[buffer(3)]], device void* Y [[buffer(4)]],   \
        constant QWW4A8Params& p [[buffer(5)]],                                 \
        uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                \
    {                                                                           \
        threadgroup float tgPart[512];                                          \
        qw_w4a8_nax_m16_wk2_impl<BITS, SUBS>(W, Xq, Xsc, Xsum, Y, p, tgid, sgid, lane, tgPart); \
    }                                                                           \
    kernel void qwg_gemm_##PREFIX##_##TAG##_nax_m16(                            \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const int8_t* Xq [[buffer(1)]], device const float* Xsc [[buffer(2)]], \
        device const float* Xsum [[buffer(3)]], device void* Y [[buffer(4)]],   \
        constant QWW4A8Params& p [[buffer(5)]],                                 \
        uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                \
    {                                                                           \
        qw_w4a8_nax_gemm_impl<BITS, SUBS, 16, 64, 1, 4>(W, Xq, Xsc, Xsum, Y, p, tgid, sgid, lane); \
    }                                                                           \
    kernel void qwg_gemm_##PREFIX##_##TAG##_nax_m32(                            \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const int8_t* Xq [[buffer(1)]], device const float* Xsc [[buffer(2)]], \
        device const float* Xsum [[buffer(3)]], device void* Y [[buffer(4)]],   \
        constant QWW4A8Params& p [[buffer(5)]],                                 \
        uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                \
    {                                                                           \
        qw_w4a8_nax_gemm_impl<BITS, SUBS, 32, 64, 2, 2>(W, Xq, Xsc, Xsum, Y, p, tgid, sgid, lane); \
    }                                                                           \
    kernel void qwg_gemm_##PREFIX##_##TAG##_nax(                                \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const int8_t* Xq [[buffer(1)]], device const float* Xsc [[buffer(2)]], \
        device const float* Xsum [[buffer(3)]], device void* Y [[buffer(4)]],   \
        constant QWW4A8Params& p [[buffer(5)]],                                 \
        uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                \
    {                                                                           \
        qw_w4a8_nax_gemm_impl<BITS, SUBS, 64, 64, 2, 2>(W, Xq, Xsc, Xsum, Y, p, tgid, sgid, lane); \
    }                                                                           \
    kernel void qwg_gemm_##PREFIX##_##TAG##_swiglu_nax_m16(                     \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const int8_t* Xq [[buffer(1)]], device const float* Xsc [[buffer(2)]], \
        device const float* Xsum [[buffer(3)]], device half* Y [[buffer(4)]],   \
        constant uint4& miks [[buffer(5)]],                                     \
        uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], \
        uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
    {                                                                           \
        threadgroup half tgGU[2048];                                            \
        const uint M = miks.x & 0x00FFFFFFu, I = miks.y, K = miks.z, yStride = miks.w; \
        if ((I & 63u) == 0u) {                                                  \
            qw_w4a8_nax_swiglu_impl<BITS, SUBS, 16, 64, 1, 4>(W, Xq, Xsc, Xsum, Y, M, I, K, yStride, tgid, lid, sgid, lane, tgGU); \
        } else {                                                                \
            qw_w4a8_nax_swiglu_impl<BITS, SUBS, 16, 32, 1, 4>(W, Xq, Xsc, Xsum, Y, M, I, K, yStride, tgid, lid, sgid, lane, tgGU); \
        }                                                                       \
    }                                                                           \
    kernel void qwg_gemm_##PREFIX##_##TAG##_swiglu_nax_m32(                     \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const int8_t* Xq [[buffer(1)]], device const float* Xsc [[buffer(2)]], \
        device const float* Xsum [[buffer(3)]], device half* Y [[buffer(4)]],   \
        constant uint4& miks [[buffer(5)]],                                     \
        uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], \
        uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
    {                                                                           \
        threadgroup half tgGU[2048];                                            \
        const uint M = miks.x & 0x00FFFFFFu, I = miks.y, K = miks.z, yStride = miks.w; \
        qw_w4a8_nax_swiglu_impl<BITS, SUBS, 32, 32, 2, 2>(W, Xq, Xsc, Xsum, Y, M, I, K, yStride, tgid, lid, sgid, lane, tgGU); \
    }                                                                           \
    kernel void qwg_gemm_##PREFIX##_##TAG##_swiglu_nax(                         \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const int8_t* Xq [[buffer(1)]], device const float* Xsc [[buffer(2)]], \
        device const float* Xsum [[buffer(3)]], device half* Y [[buffer(4)]],   \
        constant uint4& miks [[buffer(5)]],                                     \
        uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], \
        uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
    {                                                                           \
        threadgroup half tgGU[4096];                                            \
        const uint M = miks.x & 0x00FFFFFFu, I = miks.y, K = miks.z, yStride = miks.w; \
        qw_w4a8_nax_swiglu_impl<BITS, SUBS, 64, 32, 2, 2>(W, Xq, Xsc, Xsum, Y, M, I, K, yStride, tgid, lid, sgid, lane, tgGU); \
    }                                                                           \
    kernel void qwg_head_##PREFIX##_##TAG##_nax_argmax(                         \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const int8_t* Xq [[buffer(1)]], device const float* Xsc [[buffer(2)]], \
        device const float* Xsum [[buffer(3)]], device float* Y [[buffer(4)]],  \
        device uint* keysHi [[buffer(5)]], device uint* keysLo [[buffer(6)]],   \
        constant QWW4A8Params& p [[buffer(7)]],                                 \
        uint tgx [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]])                                \
    {                                                                           \
        threadgroup float tgLogits[1024];                                       \
        qw_w4a8_nax_head_argmax_impl<BITS, SUBS>(W, Xq, Xsc, Xsum, Y, keysHi, keysLo, p, tgx, sgid, lane, tgLogits); \
    }

QW_INT_NAX_SUITE(w4a8, 4u, 2u, g64)
QW_INT_NAX_SUITE(w4a8, 4u, 4u, g128)
QW_INT_NAX_SUITE(w4a8, 4u, 8u, g256)
QW_INT_NAX_SUITE(w8a8, 8u, 2u, g64)
QW_INT_NAX_SUITE(w8a8, 8u, 4u, g128)
#endif
