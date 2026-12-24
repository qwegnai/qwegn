// qwgemm_swar_nax.metal — Metal 4 INT8 NAX matmul2d kernels for RowStrip16_SWAR (SWAR_W3_G64).
#if !defined(QW_DISABLE_NAX)
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || (__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200)
#error "Metal 4 NAX SWAR kernels require -mmacosx-version-min=26.2 or newer (Law 29)"
#endif

#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_gemm_nax.metalh"
#include "../include/qw_swar_tile16.metalh"
using namespace metal;

template <int TM, int TN>
METAL_FUNC void qw_swar3_nax_kloop(
    device const uchar* W,
    device const int8_t* xq_ptr,
    device const float* Xsc,
    uint M, uint K, uint gStart, uint gEnd, uint bTileBase, uint nTiles, short2 sc, uint lane,
    thread const uint* r_idx,
    thread NAXTile<float, TM, TN>& Dtile)
{
    const size_t stripBytes = qw_swar_w3_strip_bytes(K);
    NAXTile<int32_t, TM, TN> Iacc;
    Iacc.clear();

    if (gStart < gEnd) {
        uint st[TN];
        const_for_loop<0, TN, 1>([&](auto idx_n) {
            const uint bt = bTileBase + idx_n.value;
            if (bt < nTiles && gStart > 0u) {
                device const Tile16_SWAR_W3_K64* tiles = qw_swar_strip_tiles(W, size_t(bt) * stripBytes);
                st[idx_n.value] = qw_swar_bswap32(tiles[gStart - 1u].c1[lane]);
            } else {
                st[idx_n.value] = 0u;
            }
        });

        _Pragma("clang loop unroll(disable)")
        for (uint g = gStart; g < gEnd; ++g) {
            NAXTile<int8_t, TM, 2> A0, A1;
            A0.load(xq_ptr, int(K));
            A1.load(xq_ptr + 32, int(K));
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
    }

    // Single post-K FP32 scale epilogue: zero per-group drains, zero Xsum.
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

template <int BM, int BN, int WM, int WN>
METAL_FUNC void qw_swar3_nax_gemm_impl(
    device const uchar* W,
    device const int8_t* Xq,
    device const float* Xsc,
    device void* Y,
    constant QWSWARParams& p,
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
    const uint Kg = p.K >> 6u;
    const uint bTileBase = (n0 + tn) >> 4u;
    const uint nTiles = (p.N + 15u) >> 4u;
    const short validM = short(min(uint(SM), p.M - (m0 + tm)));
    const bool alignedM = (validM == SM);

    uint r_idx[TM * 2];
    for (int mm = 0; mm < TM; ++mm)
        for (int i = 0; i < 2; ++i)
            r_idx[mm * 2 + i] = min(m0 + tm + uint(mm * 16 + sc.y + i * 8), p.M - 1u);

    qw_swar3_nax_kloop<TM, TN>(W, Xq + size_t(m0 + tm) * p.K, Xsc, p.M, p.K, 0u, Kg, bTileBase, nTiles, sc, lane, r_idx, Dtile);

    const uint epi = p.flags & 0xFFu;
    if (epi != 0u) {
        for (short mm = 0; mm < TM; ++mm) {
            for (short nn = 0; nn < TN; ++nn) {
                thread auto& d = Dtile.frag_at(mm, nn);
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

kernel void qwg_gemm_swar3_nax(
    device const uchar* W [[buffer(0)]], device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]], device void* Y [[buffer(3)]],
    constant QWSWARParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    qw_swar3_nax_gemm_impl<64, 64, 2, 2>(W, Xq, Xsc, Y, p, tgid, sgid, lane);
}

kernel void qwg_gemm_swar3_nax_m32(
    device const uchar* W [[buffer(0)]], device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]], device void* Y [[buffer(3)]],
    constant QWSWARParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    qw_swar3_nax_gemm_impl<32, 64, 2, 2>(W, Xq, Xsc, Y, p, tgid, sgid, lane);
}

kernel void qwg_gemm_swar3_nax_m16(
    device const uchar* W [[buffer(0)]], device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]], device void* Y [[buffer(3)]],
    constant QWSWARParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    qw_swar3_nax_gemm_impl<16, 64, 1, 4>(W, Xq, Xsc, Y, p, tgid, sgid, lane);
}

kernel void qwg_gemm_swar3_nax_m16_wk2(
    device const uchar* W [[buffer(0)]], device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]], device void* Y [[buffer(3)]],
    constant QWSWARParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid.y * 16u, n0 = tgid.x * 32u;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint nSub = sgid & 1u, kSplit = sgid >> 1u;
    const uint tn = nSub * 16u;
    const short2 sc = BaseNAXFrag::get_coord();
    const short validM = short(min(16u, p.M - m0));
    const bool alignedM = (validM == 16);
    const uint Kg = p.K >> 6u;
    const uint gMid = Kg >> 1u;
    const uint gStart = (kSplit == 0u) ? 0u : gMid;
    const uint gEnd   = (kSplit == 0u) ? gMid : Kg;
    const uint r_idx[2] = {min(m0 + uint(sc.y), p.M - 1u), min(m0 + uint(sc.y + 8), p.M - 1u)};

    NAXTile<float, 1, 1> Dtile;
    Dtile.clear();
    if (n0 + tn < p.N) {
        qw_swar3_nax_kloop<1, 1>(
            W, Xq + size_t(m0) * p.K + size_t(gStart) * 64u, Xsc,
            p.M, p.K, gStart, gEnd, (n0 + tn) >> 4u, (p.N + 15u) >> 4u, sc, lane, r_idx, Dtile);
    }
    threadgroup float tgPart[16 * 32];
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

template <int BM, int BN_OUT, int WM, int WN>
METAL_FUNC void qw_swar3_nax_swiglu_impl(
    device const uchar* W, device const int8_t* Xq, device const float* Xsc,
    device half* Y, uint M, uint I, uint K, uint yStride,
    uint2 tgid, uint lid, uint sgid, uint lane, threadgroup half* tgGU)
{
    constexpr int SM = BM / WM;
    constexpr int SN = BN_OUT / (WN >> 1);
    constexpr int TM = SM / 16, TN = SN / 16;
    const uint yRow = tgid.y * uint(BM), yCol = tgid.x * uint(BN_OUT);
    if (yRow >= M || yCol >= I) return;

    const uint isUp = (WN == 4) ? (sgid >> 1u) : (sgid & 1u);
    const uint wm = (WN == 4) ? 0u : (sgid >> 1u);
    const uint sub = (WN == 4) ? ((sgid & 1u) * uint(SN)) : 0u;
    const uint tm = uint(SM) * wm;
    const uint wRowBase = (isUp != 0u ? I : 0u) + yCol + sub;
    const uint nTiles = (2u * I + 15u) >> 4u;
    const uint Kg = K >> 6u;
    const short2 sc = BaseNAXFrag::get_coord();
    uint r_idx[TM * 2];
    for (int mm = 0; mm < TM; ++mm)
        for (int i = 0; i < 2; ++i)
            r_idx[mm * 2 + i] = min(yRow + tm + uint(mm * 16 + sc.y + i * 8), M - 1u);

    NAXTile<float, TM, TN> Dtile;
    Dtile.clear();
    qw_swar3_nax_kloop<TM, TN>(
        W, Xq + size_t(yRow + tm) * K, Xsc, M, K, 0u, Kg,
        wRowBase >> 4u, nTiles, sc, lane, r_idx, Dtile);

    threadgroup half* tgDst = tgGU + (isUp * uint(BM) + tm) * uint(BN_OUT) + sub;
    Dtile.template store<half, BN_OUT, 1>(tgDst);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint validM = min(uint(BM), M - yRow);
    const uint validN = min(uint(BN_OUT), I - yCol);
    if (QW_SWIGLU_ROTATE_OUT) {
        const uint nChunks = uint(BN_OUT) >> 5u;
        for (uint rr = sgid; rr < validM; rr += 4u) {
            for (uint ch = 0u; ch < nChunks; ++ch) {
                const uint col = ch * 32u + lane;
                const float g = float(tgGU[rr * uint(BN_OUT) + col]);
                const float u = float(tgGU[(uint(BM) + rr) * uint(BN_OUT) + col]);
                const float v = (col < validN) ? qwg_swiglu_mul(g, u) : 0.0f;
                const float rot = qwg_fwht32_lane_always_f32(v, lane);
                if (col < validN) Y[size_t(yRow + rr) * yStride + yCol + col] = half(rot);
            }
        }
    } else {
        const uint vecsPerRow = uint(BN_OUT) >> 3u;
        const uint total = validM * vecsPerRow;
        for (uint idx = lid; idx < total; idx += 128u) {
            const uint rr = idx / vecsPerRow;
            const uint col0 = (idx - rr * vecsPerRow) << 3u;
            threadgroup const half* gRow = tgGU + rr * uint(BN_OUT);
            threadgroup const half* uRow = tgGU + (uint(BM) + rr) * uint(BN_OUT);
            device half* outRow = Y + size_t(yRow + rr) * yStride + yCol;
            for (uint j = 0u; j < 8u; ++j) {
                if (col0 + j < validN) {
                    outRow[col0 + j] = half(qwg_swiglu_mul(float(gRow[col0 + j]), float(uRow[col0 + j])));
                }
            }
        }
    }
}

kernel void qwg_gemm_swar3_swiglu_nax(
    device const uchar* W [[buffer(0)]], device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]], device half* Y [[buffer(3)]],
    constant QWSWARParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half tgGU[2 * 64 * 32];
    qw_swar3_nax_swiglu_impl<64, 32, 2, 2>(W, Xq, Xsc, Y, p.M, p.N, p.K, p.yStride, tgid, lid, sgid, lane, tgGU);
}

kernel void qwg_gemm_swar3_swiglu_nax_m32(
    device const uchar* W [[buffer(0)]], device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]], device half* Y [[buffer(3)]],
    constant QWSWARParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half tgGU[2 * 32 * 64];
    qw_swar3_nax_swiglu_impl<32, 64, 1, 4>(W, Xq, Xsc, Y, p.M, p.N, p.K, p.yStride, tgid, lid, sgid, lane, tgGU);
}

kernel void qwg_gemm_swar3_swiglu_nax_m16(
    device const uchar* W [[buffer(0)]], device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]], device half* Y [[buffer(3)]],
    constant QWSWARParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half tgGU[2 * 16 * 64];
    qw_swar3_nax_swiglu_impl<16, 64, 1, 4>(W, Xq, Xsc, Y, p.M, p.N, p.K, p.yStride, tgid, lid, sgid, lane, tgGU);
}

kernel void qwg_head_swar3_nax_argmax(
    device const uchar* W [[buffer(0)]], device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]], device float* Y [[buffer(3)]],
    device uint* keysHi [[buffer(4)]], device uint* keysLo [[buffer(5)]],
    constant QWSWARParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid.y * 16u, n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    const uint tn = sgid * 16u;
    const short2 sc = BaseNAXFrag::get_coord();
    const uint Kg = p.K >> 6u;
    const uint nTiles = (p.N + 15u) >> 4u;
    const bool writeLogits = (p.flags & 0x800u) != 0u;
    const uint epi = p.flags & 0xFFu;
    const uint nSlots = (p.N + 63u) >> 6u;
    const uint r_idx[2] = {min(m0 + uint(sc.y), p.M - 1u), min(m0 + uint(sc.y + 8), p.M - 1u)};

    uint bh[2] = {0u, 0u}, bl[2] = {0u, 0u};
    if (n0 + tn < p.N) {
        NAXTile<float, 1, 1> Dtile;
        Dtile.clear();
        qw_swar3_nax_kloop<1, 1>(W, Xq + size_t(m0) * p.K, Xsc, p.M, p.K, 0u, Kg, (n0 + tn) >> 4u, nTiles, sc, lane, r_idx, Dtile);
        thread auto& d = Dtile.frag_at(0, 0);
        for (uint i = 0u; i < 2u; ++i) {
            const uint row = m0 + uint(sc.y + i * 8);
            if (row < p.M) {
                for (short j = 0; j < 4; ++j) {
                    const uint col = n0 + tn + uint(sc.x) + uint(j);
                    if (col < p.N) {
                        const float v = (epi != 0u) ? qw_w4a8_apply_epilogue(d[i * 4 + j], epi, p.scale, p.logitScale, p.softcap) : d[i * 4 + j];
                        if (writeLogits) Y[size_t(row) * p.yStride + col] = v;
                        qw_w4a8_argmax_step(v, col, bh[i], bl[i]);
                    }
                }
            }
        }
    }
    threadgroup uint tgHi[16 * 4], tgLo[16 * 4];
    for (uint i = 0u; i < 2u; ++i) {
        uint h = bh[i], l = bl[i];
        const uint row = uint(sc.y) + i * 8u;
        const uint oh1 = simd_shuffle_xor(h, ushort(1)), ol1 = simd_shuffle_xor(l, ushort(1));
        if (oh1 > h || (oh1 == h && ol1 > l)) { h = oh1; l = ol1; }
        const uint oh2 = simd_shuffle_xor(h, ushort(8)), ol2 = simd_shuffle_xor(l, ushort(8));
        if (oh2 > h || (oh2 == h && ol2 > l)) { h = oh2; l = ol2; }
        if ((lane & 9u) == 0u) {
            tgHi[row * 4u + sgid] = h;
            tgLo[row * 4u + sgid] = l;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && lane < 16u && m0 + lane < p.M) {
        uint fh = tgHi[lane * 4u], fl = tgLo[lane * 4u];
        for (uint s = 1u; s < 4u; ++s) {
            const uint ch = tgHi[lane * 4u + s], cl = tgLo[lane * 4u + s];
            if (ch > fh || (ch == fh && cl > fl)) { fh = ch; fl = cl; }
        }
        keysHi[size_t(m0 + lane) * nSlots + tgid.x] = fh;
        keysLo[size_t(m0 + lane) * nSlots + tgid.x] = fl;
    }
}
#endif
