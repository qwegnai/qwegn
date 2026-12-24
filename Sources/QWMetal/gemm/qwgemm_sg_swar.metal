// qwgemm_sg_swar.metal — Metal 3.2 simdgroup_half8x8 dense, SwiGLU, head, and MoE kernels for SWAR_W3.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "../include/qw_swar_tile16.metalh"
#include "../include/qw_moe_tile.metalh"
using namespace metal;

#define QW_SG_SWAR_LD 40u

struct QWSGSWARMem {
    half a[32u * QW_SG_SWAR_LD];
    half b[64u * QW_SG_SWAR_LD];
    float c[4u * 8u * 32u];
};

union QWSGSWARM8Mem {
    struct {
        half a[8u * QW_SG_SWAR_LD];
        half b[16u * QW_SG_SWAR_LD];
    } ab;
    float c[8u * 16u];
};

union QWSGSWARM8SwigluMem {
    struct {
        half a[8u * QW_SG_SWAR_LD];
        half bG[16u * QW_SG_SWAR_LD];
        half bU[16u * QW_SG_SWAR_LD];
    } ab;
    float c[2u * 8u * 16u];
};

METAL_FUNC void qw_sg_swar_unpack_sub_to_tg(
    uint4 q, uint lane, uint fm, uint fn, threadgroup half* dst16)
{
    *(threadgroup half4*)(dst16 + fm * QW_SG_SWAR_LD + fn) = half4(as_type<char4>(q.x));
    *(threadgroup half4*)(dst16 + fm * QW_SG_SWAR_LD + fn + 16u) = half4(as_type<char4>(q.z));
    *(threadgroup half4*)(dst16 + (fm + 8u) * QW_SG_SWAR_LD + fn) = half4(as_type<char4>(q.y));
    *(threadgroup half4*)(dst16 + (fm + 8u) * QW_SG_SWAR_LD + fn + 16u) = half4(as_type<char4>(q.w));
    (void)lane;
}

METAL_FUNC void qw_sg_swar_zero_tg(uint fm, uint fn, threadgroup half* dst16) {
    *(threadgroup half4*)(dst16 + fm * QW_SG_SWAR_LD + fn) = half4(0.0h);
    *(threadgroup half4*)(dst16 + fm * QW_SG_SWAR_LD + fn + 16u) = half4(0.0h);
    *(threadgroup half4*)(dst16 + (fm + 8u) * QW_SG_SWAR_LD + fn) = half4(0.0h);
    *(threadgroup half4*)(dst16 + (fm + 8u) * QW_SG_SWAR_LD + fn + 16u) = half4(0.0h);
}

METAL_FUNC void qw_sg_swar_load_xq32(
    device const int8_t* Xq, uint m0, uint M, uint K, uint kBase, uint lid, threadgroup half* As)
{
    const uint kIn = (lid & 7u) * 4u;
    const uint r0 = lid >> 3u;
    for (uint r = r0; r < 32u; r += 16u) {
        const uint row = m0 + r;
        half4 v = half4(0.0h);
        if (row < M) v = half4(*(device const char4*)(Xq + size_t(row) * K + kBase + kIn));
        *(threadgroup half4*)(As + r * QW_SG_SWAR_LD + kIn) = v;
    }
}

METAL_FUNC void qw_sg_swar_load_xq8_sg(
    device const int8_t* Xq, uint m0, uint M, uint K, uint kBase, uint lane, threadgroup half* As)
{
    const uint kIn = (lane & 7u) * 4u;
    const uint r0 = lane >> 3u;
    for (uint step = 0u; step < 2u; ++step) {
        const uint r = r0 + step * 4u;
        const uint row = m0 + r;
        half4 v = half4(0.0h);
        if (row < M) v = half4(*(device const char4*)(Xq + size_t(row) * K + kBase + kIn));
        *(threadgroup half4*)(As + r * QW_SG_SWAR_LD + kIn) = v;
    }
}

METAL_FUNC void qw_sg_swar_store_elem(device void* Y, uint flags, size_t off, float v) {
    if ((flags & 0x100u) != 0u) ((device float*)Y)[off] = v;
    else if ((flags & 0x400u) != 0u) ((device bfloat*)Y)[off] = qw_w4a8_bf16(v);
    else ((device half*)Y)[off] = half(v);
}

kernel void qwg_gemm_swar3_sg(
    device const uchar* W [[buffer(0)]], device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]], device void* Y [[buffer(3)]],
    constant QWSWARParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid.y * 32u, n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    threadgroup QWSGSWARMem tgMem;
    const uint sgM = sgid >> 1u, sgN = sgid & 1u;
    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const uint Kg = p.K >> 6u;
    const size_t stripBytes = qw_swar_w3_strip_bytes(p.K);
    const uint bTile = tgid.x * 4u + sgid;
    const bool wActive = (bTile << 4u) < p.N;
    device const Tile16_SWAR_W3_K64* tiles = wActive ? qw_swar_strip_tiles(W, size_t(bTile) * stripBytes) : nullptr;
    uint st = 0u;

    simdgroup_float8x8 acc[2][4];
    for (uint tm = 0u; tm < 2u; ++tm)
        for (uint tn = 0u; tn < 4u; ++tn)
            acc[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = 0u; g < Kg; ++g) {
        uint4 qA = uint4(0u), qB = uint4(0u);
        if (wActive) {
            const uint f = tiles[g].fine[lane];
            qA = qw_swar_w3_unpack_sub_s8(st, tiles[g].c0[lane], f);
            qB = qw_swar_w3_unpack_sub_s8(st, tiles[g].c1[lane], f >> 4u);
        }
        for (uint sub = 0u; sub < 2u; ++sub) {
            qw_sg_swar_load_xq32(Xq, m0, p.M, p.K, g * 64u + sub * 32u, lid, tgMem.a);
            if (wActive) qw_sg_swar_unpack_sub_to_tg(sub == 0u ? qA : qB, lane, fm, fn, tgMem.b + sgid * 16u * QW_SG_SWAR_LD);
            else qw_sg_swar_zero_tg(fm, fn, tgMem.b + sgid * 16u * QW_SG_SWAR_LD);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1;
                simdgroup_load(a0, tgMem.a + (sgM * 16u) * QW_SG_SWAR_LD + kk, QW_SG_SWAR_LD);
                simdgroup_load(a1, tgMem.a + (sgM * 16u + 8u) * QW_SG_SWAR_LD + kk, QW_SG_SWAR_LD);
                for (uint tn = 0u; tn < 4u; ++tn) {
                    simdgroup_half8x8 bMat;
                    simdgroup_load(bMat, tgMem.b + (sgN * 32u + tn * 8u) * QW_SG_SWAR_LD + kk, QW_SG_SWAR_LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[0][tn], a0, bMat, acc[0][tn]);
                    simdgroup_multiply_accumulate(acc[1][tn], a1, bMat, acc[1][tn]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint nCol = n0 + sgN * 32u + lane;
    const bool colValid = nCol < p.N;
    const float sw = colValid ? qw_swar_strip_srow(W, size_t(nCol >> 4u) * stripBytes)[nCol & 15u] : 0.0f;
    const uint xLaneRow = m0 + sgM * 16u + lane;
    const float myXsc = (lane < 16u && xLaneRow < p.M) ? Xsc[xLaneRow] : 0.0f;
    threadgroup float* cBuf = tgMem.c + sgid * 256u;
    const uint epi = p.flags & 0xFFu;
    for (uint tm = 0u; tm < 2u; ++tm) {
        for (uint tn = 0u; tn < 4u; ++tn) simdgroup_store(acc[tm][tn], cBuf + tn * 8u, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            const uint row = m0 + sgM * 16u + tm * 8u + r;
            const float xsc = simd_shuffle(myXsc, ushort(tm * 8u + r));
            if (row < p.M && colValid) {
                float v = cBuf[r * 32u + lane] * (sw * xsc);
                if (epi != 0u) v = qw_w4a8_apply_epilogue(v, epi, p.scale, p.logitScale, p.softcap);
                qw_sg_swar_store_elem(Y, p.flags, size_t(row) * p.yStride + nCol, v);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwg_gemm_swar3_sg_m8(
    device const uchar* W [[buffer(0)]], device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]], device void* Y [[buffer(3)]],
    constant QWSWARParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid.y * 8u, bTile = tgid.x * 4u + sgid, n0 = bTile << 4u;
    if (m0 >= p.M || n0 >= p.N) return;
    threadgroup QWSGSWARM8Mem tgMem[4];
    threadgroup QWSGSWARM8Mem& m = tgMem[sgid];
    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const uint Kg = p.K >> 6u;
    const size_t stripOff = size_t(bTile) * qw_swar_w3_strip_bytes(p.K);
    device const Tile16_SWAR_W3_K64* tiles = qw_swar_strip_tiles(W, stripOff);
    uint st = 0u;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = 0u; g < Kg; ++g) {
        const uint f = tiles[g].fine[lane];
        const uint4 qA = qw_swar_w3_unpack_sub_s8(st, tiles[g].c0[lane], f);
        const uint4 qB = qw_swar_w3_unpack_sub_s8(st, tiles[g].c1[lane], f >> 4u);
        for (uint sub = 0u; sub < 2u; ++sub) {
            qw_sg_swar_load_xq8_sg(Xq, m0, p.M, p.K, g * 64u + sub * 32u, lane, m.ab.a);
            qw_sg_swar_unpack_sub_to_tg(sub == 0u ? qA : qB, lane, fm, fn, m.ab.b);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 aMat, b0, b1;
                simdgroup_load(aMat, m.ab.a + kk, QW_SG_SWAR_LD);
                simdgroup_load(b0, m.ab.b + kk, QW_SG_SWAR_LD, ulong2(0, 0), true);
                simdgroup_load(b1, m.ab.b + 8u * QW_SG_SWAR_LD + kk, QW_SG_SWAR_LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, aMat, b0, acc0);
                simdgroup_multiply_accumulate(acc1, aMat, b1, acc1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc0, m.c, 16);
    simdgroup_store(acc1, m.c + 8u, 16);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device const float* sRow = qw_swar_strip_srow(W, stripOff);
    const uint validM = min(8u, p.M - m0);
    const uint epi = p.flags & 0xFFu;
    for (uint r = 0u; r < validM; ++r) {
        const float xsc = Xsc[m0 + r];
        if (lane < 16u && n0 + lane < p.N) {
            float v = m.c[r * 16u + lane] * (sRow[lane] * xsc);
            if (epi != 0u) v = qw_w4a8_apply_epilogue(v, epi, p.scale, p.logitScale, p.softcap);
            qw_sg_swar_store_elem(Y, p.flags, size_t(m0 + r) * p.yStride + n0 + lane, v);
        }
    }
}

kernel void qwg_gemm_swar3_sg_swiglu(
    device const uchar* W [[buffer(0)]], device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]], device half* Y [[buffer(3)]],
    constant QWSWARParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid.y * 32u, n0 = tgid.x * 32u, I = p.N;
    if (m0 >= p.M || n0 >= I) return;
    threadgroup QWSGSWARMem tgMem;
    threadgroup float tgAct[32 * 32];
    const uint isUp = sgid >> 1u, sgN = sgid & 1u;
    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const uint Kg = p.K >> 6u;
    const size_t stripBytes = qw_swar_w3_strip_bytes(p.K);
    const uint wColBase = (isUp != 0u ? I : 0u) + n0 + sgN * 16u;
    const uint bTile = wColBase >> 4u;
    const bool wActive = (n0 + sgN * 16u) < I;
    device const Tile16_SWAR_W3_K64* tiles = wActive ? qw_swar_strip_tiles(W, size_t(bTile) * stripBytes) : nullptr;
    uint st = 0u;
    simdgroup_float8x8 acc[4][2];
    for (uint tm = 0u; tm < 4u; ++tm)
        for (uint tn = 0u; tn < 2u; ++tn)
            acc[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint g = 0u; g < Kg; ++g) {
        uint4 qA = uint4(0u), qB = uint4(0u);
        if (wActive) {
            const uint f = tiles[g].fine[lane];
            qA = qw_swar_w3_unpack_sub_s8(st, tiles[g].c0[lane], f);
            qB = qw_swar_w3_unpack_sub_s8(st, tiles[g].c1[lane], f >> 4u);
        }
        for (uint sub = 0u; sub < 2u; ++sub) {
            qw_sg_swar_load_xq32(Xq, m0, p.M, p.K, g * 64u + sub * 32u, lid, tgMem.a);
            if (wActive) qw_sg_swar_unpack_sub_to_tg(sub == 0u ? qA : qB, lane, fm, fn, tgMem.b + sgid * 16u * QW_SG_SWAR_LD);
            else qw_sg_swar_zero_tg(fm, fn, tgMem.b + sgid * 16u * QW_SG_SWAR_LD);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 b0, b1;
                simdgroup_load(b0, tgMem.b + (sgid * 16u) * QW_SG_SWAR_LD + kk, QW_SG_SWAR_LD, ulong2(0, 0), true);
                simdgroup_load(b1, tgMem.b + (sgid * 16u + 8u) * QW_SG_SWAR_LD + kk, QW_SG_SWAR_LD, ulong2(0, 0), true);
                for (uint tm = 0u; tm < 4u; ++tm) {
                    simdgroup_half8x8 aMat;
                    simdgroup_load(aMat, tgMem.a + (tm * 8u) * QW_SG_SWAR_LD + kk, QW_SG_SWAR_LD);
                    simdgroup_multiply_accumulate(acc[tm][0], aMat, b0, acc[tm][0]);
                    simdgroup_multiply_accumulate(acc[tm][1], aMat, b1, acc[tm][1]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const float sw = (lane < 16u && wActive) ? qw_swar_strip_srow(W, size_t(bTile) * stripBytes)[lane] : 0.0f;
    threadgroup float* cBuf = tgMem.c + sgid * 128u;
    const uint validM = min(32u, p.M - m0);
    for (uint tm = 0u; tm < 4u; ++tm) {
        simdgroup_store(acc[tm][0], cBuf, 16);
        simdgroup_store(acc[tm][1], cBuf + 8u, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (isUp != 0u) {
            for (uint r = 0u; r < 8u; ++r) {
                const uint rr = tm * 8u + r;
                if (rr < validM && lane < 16u) tgAct[rr * 32u + sgN * 16u + lane] = cBuf[r * 16u + lane] * (sw * Xsc[m0 + rr]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint tm = 0u; tm < 4u; ++tm) {
        simdgroup_store(acc[tm][0], cBuf, 16);
        simdgroup_store(acc[tm][1], cBuf + 8u, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (isUp == 0u) {
            for (uint r = 0u; r < 8u; ++r) {
                const uint rr = tm * 8u + r;
                if (rr < validM && lane < 16u) {
                    const uint col = sgN * 16u + lane;
                    const float g = cBuf[r * 16u + lane] * (sw * Xsc[m0 + rr]);
                    const float u = tgAct[rr * 32u + col];
                    tgAct[rr * 32u + col] = (n0 + col < I) ? qwg_swiglu_mul(g, u) : 0.0f;
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (QW_SWIGLU_ROTATE_OUT) {
        qw_w4a8_fwht32_rows_store(tgAct, Y, m0, p.M, n0, I, p.yStride, 32u, sgid, 4u, lane);
    } else {
        for (uint rr = sgid; rr < validM; rr += 4u) {
            if (n0 + lane < I) Y[size_t(m0 + rr) * p.yStride + n0 + lane] = half(tgAct[rr * 32u + lane]);
        }
    }
}

kernel void qwg_gemm_swar3_sg_m8_swiglu(
    device const uchar* W [[buffer(0)]], device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]], device half* Y [[buffer(3)]],
    constant QWSWARParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid.y * 8u, n0 = tgid.x * 32u, I = p.N;
    if (m0 >= p.M || n0 >= I) return;
    threadgroup QWSGSWARM8SwigluMem tgMem[2];
    threadgroup float tgAct[8 * 32];
    const uint sgN = sgid & 1u;
    const uint colBase = n0 + sgN * 16u;
    const bool validCol = colBase < I;
    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const uint Kg = p.K >> 6u;
    const size_t stripBytes = qw_swar_w3_strip_bytes(p.K);
    const size_t gOff = size_t(colBase >> 4u) * stripBytes;
    const size_t uOff = size_t((I + colBase) >> 4u) * stripBytes;
    if (sgid < 2u && validCol) {
        threadgroup QWSGSWARM8SwigluMem& m = tgMem[sgN];
        device const Tile16_SWAR_W3_K64* tG = qw_swar_strip_tiles(W, gOff);
        device const Tile16_SWAR_W3_K64* tU = qw_swar_strip_tiles(W, uOff);
        uint stG = 0u, stU = 0u;
        simdgroup_float8x8 g0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 g1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 u1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint g = 0u; g < Kg; ++g) {
            const uint fG = tG[g].fine[lane], fU = tU[g].fine[lane];
            const uint4 qGA = qw_swar_w3_unpack_sub_s8(stG, tG[g].c0[lane], fG);
            const uint4 qGB = qw_swar_w3_unpack_sub_s8(stG, tG[g].c1[lane], fG >> 4u);
            const uint4 qUA = qw_swar_w3_unpack_sub_s8(stU, tU[g].c0[lane], fU);
            const uint4 qUB = qw_swar_w3_unpack_sub_s8(stU, tU[g].c1[lane], fU >> 4u);
            for (uint sub = 0u; sub < 2u; ++sub) {
                qw_sg_swar_load_xq8_sg(Xq, m0, p.M, p.K, g * 64u + sub * 32u, lane, m.ab.a);
                qw_sg_swar_unpack_sub_to_tg(sub == 0u ? qGA : qGB, lane, fm, fn, m.ab.bG);
                qw_sg_swar_unpack_sub_to_tg(sub == 0u ? qUA : qUB, lane, fm, fn, m.ab.bU);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 aMat, bg0, bg1, bu0, bu1;
                    simdgroup_load(aMat, m.ab.a + kk, QW_SG_SWAR_LD);
                    simdgroup_load(bg0, m.ab.bG + kk, QW_SG_SWAR_LD, ulong2(0, 0), true);
                    simdgroup_load(bg1, m.ab.bG + 8u * QW_SG_SWAR_LD + kk, QW_SG_SWAR_LD, ulong2(0, 0), true);
                    simdgroup_load(bu0, m.ab.bU + kk, QW_SG_SWAR_LD, ulong2(0, 0), true);
                    simdgroup_load(bu1, m.ab.bU + 8u * QW_SG_SWAR_LD + kk, QW_SG_SWAR_LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(g0, aMat, bg0, g0);
                    simdgroup_multiply_accumulate(g1, aMat, bg1, g1);
                    simdgroup_multiply_accumulate(u0, aMat, bu0, u0);
                    simdgroup_multiply_accumulate(u1, aMat, bu1, u1);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        simdgroup_store(g0, m.c, 16); simdgroup_store(g1, m.c + 8u, 16);
        simdgroup_store(u0, m.c + 128u, 16); simdgroup_store(u1, m.c + 136u, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device const float* gs = qw_swar_strip_srow(W, gOff);
        device const float* us = qw_swar_strip_srow(W, uOff);
        const uint validM = min(8u, p.M - m0);
        for (uint r = 0u; r < validM; ++r) {
            const float xsc = Xsc[m0 + r];
            if (lane < 16u) {
                const float gv = m.c[r * 16u + lane] * (gs[lane] * xsc);
                const float uv = m.c[128u + r * 16u + lane] * (us[lane] * xsc);
                tgAct[r * 32u + sgN * 16u + lane] = (colBase + lane < I) ? qwg_swiglu_mul(gv, uv) : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint validM = min(8u, p.M - m0);
    if (QW_SWIGLU_ROTATE_OUT) {
        qw_w4a8_fwht32_rows_store(tgAct, Y, m0, p.M, n0, I, p.yStride, 8u, sgid, 2u, lane);
    } else if (sgid < 2u) {
        for (uint r = sgid; r < validM; r += 2u) {
            if (n0 + lane < I) Y[size_t(m0 + r) * p.yStride + n0 + lane] = half(tgAct[r * 32u + lane]);
        }
    }
}

kernel void qwg_head_swar3_sg_m8_argmax(
    device const uchar* W [[buffer(0)]], device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]], device float* Y [[buffer(3)]],
    device uint* keysHi [[buffer(4)]], device uint* keysLo [[buffer(5)]],
    constant QWSWARParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const uint m0 = tgid.y * 8u, n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    threadgroup QWSGSWARM8Mem tgMem[4];
    const uint bTile = tgid.x * 4u + sgid, col0 = bTile << 4u;
    const uint validM = min(8u, p.M - m0);
    const bool writeLogits = (p.flags & 0x800u) != 0u;
    const uint epi = p.flags & 0xFFu;
    const uint nSlots = (p.N + 63u) >> 6u;
    uint bh[8] = {0u}, bl[8] = {0u};

    if (col0 < p.N) {
        threadgroup QWSGSWARM8Mem& m = tgMem[sgid];
        const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
        const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
        const uint Kg = p.K >> 6u;
        const size_t stripOff = size_t(bTile) * qw_swar_w3_strip_bytes(p.K);
        device const Tile16_SWAR_W3_K64* tiles = qw_swar_strip_tiles(W, stripOff);
        uint st = 0u;
        simdgroup_float8x8 a0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint g = 0u; g < Kg; ++g) {
            const uint f = tiles[g].fine[lane];
            const uint4 qA = qw_swar_w3_unpack_sub_s8(st, tiles[g].c0[lane], f);
            const uint4 qB = qw_swar_w3_unpack_sub_s8(st, tiles[g].c1[lane], f >> 4u);
            for (uint sub = 0u; sub < 2u; ++sub) {
                qw_sg_swar_load_xq8_sg(Xq, m0, p.M, p.K, g * 64u + sub * 32u, lane, m.ab.a);
                qw_sg_swar_unpack_sub_to_tg(sub == 0u ? qA : qB, lane, fm, fn, m.ab.b);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 am, b0, b1;
                    simdgroup_load(am, m.ab.a + kk, QW_SG_SWAR_LD);
                    simdgroup_load(b0, m.ab.b + kk, QW_SG_SWAR_LD, ulong2(0, 0), true);
                    simdgroup_load(b1, m.ab.b + 8u * QW_SG_SWAR_LD + kk, QW_SG_SWAR_LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(a0, am, b0, a0);
                    simdgroup_multiply_accumulate(a1, am, b1, a1);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        simdgroup_store(a0, m.c, 16); simdgroup_store(a1, m.c + 8u, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device const float* sRow = qw_swar_strip_srow(W, stripOff);
        for (uint r = 0u; r < validM; ++r) {
            if (lane < 16u && col0 + lane < p.N) {
                float v = m.c[r * 16u + lane] * (sRow[lane] * Xsc[m0 + r]);
                if (epi != 0u) v = qw_w4a8_apply_epilogue(v, epi, p.scale, p.logitScale, p.softcap);
                if (writeLogits) Y[size_t(m0 + r) * p.yStride + col0 + lane] = v;
                qw_w4a8_argmax_step(v, col0 + lane, bh[r], bl[r]);
            }
        }
    }
    threadgroup uint tgHi[8 * 4], tgLo[8 * 4];
    for (uint r = 0u; r < validM; ++r) {
        uint h = bh[r], l = bl[r];
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            const uint oh = simd_shuffle_xor(h, off), ol = simd_shuffle_xor(l, off);
            if (oh > h || (oh == h && ol > l)) { h = oh; l = ol; }
        }
        if (lane == 0u) { tgHi[r * 4u + sgid] = h; tgLo[r * 4u + sgid] = l; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && lane < validM) {
        uint fh = tgHi[lane * 4u], fl = tgLo[lane * 4u];
        for (uint s = 1u; s < 4u; ++s) {
            const uint ch = tgHi[lane * 4u + s], cl = tgLo[lane * 4u + s];
            if (ch > fh || (ch == fh && cl > fl)) { fh = ch; fl = cl; }
        }
        keysHi[size_t(m0 + lane) * nSlots + tgid.x] = fh;
        keysLo[size_t(m0 + lane) * nSlots + tgid.x] = fl;
    }
}

METAL_FUNC void qw_moe_swar3_sg_proj_impl(
    device const uchar* W, device const uchar* coldW,
    device const int8_t* Xq, device const float* Xsc,
    device void* Y, device const int32_t* expertOff,
    device const int32_t* tileE, device const int32_t* tileR,
    device const int32_t* tileCount, constant QWSWARMoENaxParams& p,
    uint tileBlock, device const int32_t* sortedTok, uint hasGather, bool outF16,
    threadgroup QWSGSWARMem& tgMem,
    uint2 tg, uint lid, uint sgid, uint lane)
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
    device const uchar* wExp = (isCold ? coldW : W) + size_t(wExpIdx) * size_t(p.n >> 4u) * stripBytes;
    const uint rowBase = uint(expStart) + rStart;
    const uint sgM = sgid >> 1u, sgN = sgid & 1u;
    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const uint bTile = (n0 >> 4u) + sgid;
    const bool wActive = (bTile << 4u) < p.n;
    device const Tile16_SWAR_W3_K64* tiles = wActive ? qw_swar_strip_tiles(wExp, size_t(bTile) * stripBytes) : nullptr;
    const uint nCol = n0 + sgN * 32u + lane;
    const bool colValid = nCol < p.n;
    const float sw = colValid ? qw_swar_strip_srow(wExp, size_t(nCol >> 4u) * stripBytes)[nCol & 15u] : 0.0f;

    for (uint mSub = 0u; mSub < validM; mSub += 32u) {
        const uint subM = min(32u, validM - mSub);
        uint st = 0u;
        simdgroup_float8x8 acc[2][4];
        for (uint tm = 0u; tm < 2u; ++tm)
            for (uint tn = 0u; tn < 4u; ++tn)
                acc[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint g = 0u; g < p.kg; ++g) {
            uint4 qA = uint4(0u), qB = uint4(0u);
            if (wActive) {
                const uint f = tiles[g].fine[lane];
                qA = qw_swar_w3_unpack_sub_s8(st, tiles[g].c0[lane], f);
                qB = qw_swar_w3_unpack_sub_s8(st, tiles[g].c1[lane], f >> 4u);
            }
            for (uint sub = 0u; sub < 2u; ++sub) {
                const uint kIn = (lid & 7u) * 4u, r0 = lid >> 3u;
                for (uint r = r0; r < 32u; r += 16u) {
                    half4 v = half4(0.0h);
                    if (r < subM) {
                        const int tok = (hasGather != 0u) ? sortedTok[rowBase + mSub + r] : int(rowBase + mSub + r);
                        if (tok >= 0) v = half4(*(device const char4*)(Xq + size_t(tok) * p.k + g * 64u + sub * 32u + kIn));
                    }
                    *(threadgroup half4*)(tgMem.a + r * QW_SG_SWAR_LD + kIn) = v;
                }
                if (wActive) qw_sg_swar_unpack_sub_to_tg(sub == 0u ? qA : qB, lane, fm, fn, tgMem.b + sgid * 16u * QW_SG_SWAR_LD);
                else qw_sg_swar_zero_tg(fm, fn, tgMem.b + sgid * 16u * QW_SG_SWAR_LD);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 a0, a1;
                    simdgroup_load(a0, tgMem.a + (sgM * 16u) * QW_SG_SWAR_LD + kk, QW_SG_SWAR_LD);
                    simdgroup_load(a1, tgMem.a + (sgM * 16u + 8u) * QW_SG_SWAR_LD + kk, QW_SG_SWAR_LD);
                    for (uint tn = 0u; tn < 4u; ++tn) {
                        simdgroup_half8x8 bm8;
                        simdgroup_load(bm8, tgMem.b + (sgN * 32u + tn * 8u) * QW_SG_SWAR_LD + kk, QW_SG_SWAR_LD, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(acc[0][tn], a0, bm8, acc[0][tn]);
                        simdgroup_multiply_accumulate(acc[1][tn], a1, bm8, acc[1][tn]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup float* cBuf = tgMem.c + sgid * 256u;
        for (uint tm = 0u; tm < 2u; ++tm) {
            for (uint tn = 0u; tn < 4u; ++tn) simdgroup_store(acc[tm][tn], cBuf + tn * 8u, 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0u; r < 8u; ++r) {
                const uint rr = sgM * 16u + tm * 8u + r;
                if (rr < subM && colValid) {
                    const int tok = (hasGather != 0u) ? sortedTok[rowBase + mSub + rr] : int(rowBase + mSub + rr);
                    const float xsc = (tok >= 0) ? Xsc[tok] : 0.0f;
                    const float v = cBuf[r * 32u + lane] * (sw * xsc);
                    if (outF16) ((device half*)Y)[size_t(rowBase + mSub + rr) * p.n + nCol] = half(v);
                    else ((device float*)Y)[size_t(rowBase + mSub + rr) * p.n + nCol] = v;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void qwg_moe_swar3_gateup_sg(
    device const uchar* W [[buffer(0)]], device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]], device half* Y [[buffer(3)]],
    device const int32_t* expertOff [[buffer(4)]], device const int32_t* tileE [[buffer(5)]],
    device const int32_t* tileR [[buffer(6)]], device const int32_t* tileCount [[buffer(7)]],
    constant QWSWARMoENaxParams& p [[buffer(8)]], constant uint& tileBlock [[buffer(9)]],
    device const int32_t* sortedTok [[buffer(10)]], constant uint& hasGather [[buffer(11)]],
    device const uchar* coldW [[buffer(12)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup QWSGSWARMem tgMem;
    qw_moe_swar3_sg_proj_impl(W, coldW, Xq, Xsc, Y, expertOff, tileE, tileR, tileCount, p, tileBlock, sortedTok, hasGather, true, tgMem, tg, lid, sgid, lane);
}

kernel void qwg_moe_swar3_down_sg(
    device const uchar* W [[buffer(0)]], device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]], device void* Y [[buffer(3)]],
    device const int32_t* expertOff [[buffer(4)]], device const int32_t* tileE [[buffer(5)]],
    device const int32_t* tileR [[buffer(6)]], device const int32_t* tileCount [[buffer(7)]],
    constant QWSWARMoENaxParams& p [[buffer(8)]], constant uint& tileBlock [[buffer(9)]],
    device const uchar* coldW [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup QWSGSWARMem tgMem;
    const bool outF16 = (tileBlock & 0x80000000u) != 0u;
    qw_moe_swar3_sg_proj_impl(W, coldW, Xq, Xsc, Y, expertOff, tileE, tileR, tileCount, p, tileBlock, tileE, 0u, outF16, tgMem, tg, lid, sgid, lane);
}

kernel void qwg_moe_swar3_gateup_swiglu_sg(
    device const uchar* W [[buffer(0)]], device const int8_t* Xq [[buffer(1)]],
    device const float* Xsc [[buffer(2)]], device half* Y [[buffer(3)]],
    device const int32_t* expertOff [[buffer(4)]], device const int32_t* tileE [[buffer(5)]],
    device const int32_t* tileR [[buffer(6)]], device const int32_t* tileCount [[buffer(7)]],
    constant QWSWARMoENaxParams& p [[buffer(8)]], constant uint& tileBlock [[buffer(9)]],
    device const int32_t* sortedTok [[buffer(10)]], constant uint& hasGather [[buffer(11)]],
    device const uchar* coldW [[buffer(12)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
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
    device const uchar* wExp = (isCold ? coldW : W) + size_t(wExpIdx) * size_t(p.n >> 4u) * stripBytes;
    const uint rowBase = uint(expStart) + rStart;

    threadgroup QWSGSWARMem tgMem;
    threadgroup float tgAct[32 * 32];
    const uint isUp = sgid >> 1u, sgN = sgid & 1u;
    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const uint bTile = ((isUp != 0u ? I : 0u) + c0 + sgN * 16u) >> 4u;
    const bool wActive = (c0 + sgN * 16u) < I;
    device const Tile16_SWAR_W3_K64* tiles = wActive ? qw_swar_strip_tiles(wExp, size_t(bTile) * stripBytes) : nullptr;
    const float sw = (lane < 16u && wActive) ? qw_swar_strip_srow(wExp, size_t(bTile) * stripBytes)[lane] : 0.0f;

    for (uint mSub = 0u; mSub < validM; mSub += 32u) {
        const uint subM = min(32u, validM - mSub);
        uint st = 0u;
        simdgroup_float8x8 acc[4][2];
        for (uint tm = 0u; tm < 4u; ++tm)
            for (uint tn = 0u; tn < 2u; ++tn)
                acc[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint g = 0u; g < p.kg; ++g) {
            uint4 qA = uint4(0u), qB = uint4(0u);
            if (wActive) {
                const uint f = tiles[g].fine[lane];
                qA = qw_swar_w3_unpack_sub_s8(st, tiles[g].c0[lane], f);
                qB = qw_swar_w3_unpack_sub_s8(st, tiles[g].c1[lane], f >> 4u);
            }
            for (uint sub = 0u; sub < 2u; ++sub) {
                const uint kIn = (lid & 7u) * 4u, r0 = lid >> 3u;
                for (uint r = r0; r < 32u; r += 16u) {
                    half4 v = half4(0.0h);
                    if (r < subM) {
                        const int tok = (hasGather != 0u) ? sortedTok[rowBase + mSub + r] : int(rowBase + mSub + r);
                        if (tok >= 0) v = half4(*(device const char4*)(Xq + size_t(tok) * p.k + g * 64u + sub * 32u + kIn));
                    }
                    *(threadgroup half4*)(tgMem.a + r * QW_SG_SWAR_LD + kIn) = v;
                }
                if (wActive) qw_sg_swar_unpack_sub_to_tg(sub == 0u ? qA : qB, lane, fm, fn, tgMem.b + sgid * 16u * QW_SG_SWAR_LD);
                else qw_sg_swar_zero_tg(fm, fn, tgMem.b + sgid * 16u * QW_SG_SWAR_LD);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 b0, b1;
                    simdgroup_load(b0, tgMem.b + (sgid * 16u) * QW_SG_SWAR_LD + kk, QW_SG_SWAR_LD, ulong2(0, 0), true);
                    simdgroup_load(b1, tgMem.b + (sgid * 16u + 8u) * QW_SG_SWAR_LD + kk, QW_SG_SWAR_LD, ulong2(0, 0), true);
                    for (uint tm = 0u; tm < 4u; ++tm) {
                        simdgroup_half8x8 am;
                        simdgroup_load(am, tgMem.a + (tm * 8u) * QW_SG_SWAR_LD + kk, QW_SG_SWAR_LD);
                        simdgroup_multiply_accumulate(acc[tm][0], am, b0, acc[tm][0]);
                        simdgroup_multiply_accumulate(acc[tm][1], am, b1, acc[tm][1]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup float* cBuf = tgMem.c + sgid * 128u;
        for (uint tm = 0u; tm < 4u; ++tm) {
            simdgroup_store(acc[tm][0], cBuf, 16); simdgroup_store(acc[tm][1], cBuf + 8u, 16);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (isUp != 0u) {
                for (uint r = 0u; r < 8u; ++r) {
                    const uint rr = tm * 8u + r;
                    if (rr < subM && lane < 16u) {
                        const int tok = (hasGather != 0u) ? sortedTok[rowBase + mSub + rr] : int(rowBase + mSub + rr);
                        tgAct[rr * 32u + sgN * 16u + lane] = cBuf[r * 16u + lane] * (sw * (tok >= 0 ? Xsc[tok] : 0.0f));
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint tm = 0u; tm < 4u; ++tm) {
            simdgroup_store(acc[tm][0], cBuf, 16); simdgroup_store(acc[tm][1], cBuf + 8u, 16);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (isUp == 0u) {
                for (uint r = 0u; r < 8u; ++r) {
                    const uint rr = tm * 8u + r;
                    if (rr < subM && lane < 16u) {
                        const uint col = sgN * 16u + lane;
                        const int tok = (hasGather != 0u) ? sortedTok[rowBase + mSub + rr] : int(rowBase + mSub + rr);
                        const float gVal = cBuf[r * 16u + lane] * (sw * (tok >= 0 ? Xsc[tok] : 0.0f));
                        tgAct[rr * 32u + col] = (c0 + col < I) ? qwg_swiglu_mul(gVal, tgAct[rr * 32u + col]) : 0.0f;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (QW_SWIGLU_ROTATE_OUT) {
            for (uint r = sgid; r < subM; r += 4u) {
                const float rot = qwg_fwht32_lane_always_f32(tgAct[r * 32u + lane], lane);
                if (c0 + lane < I) Y[size_t(rowBase + mSub + r) * I + c0 + lane] = half(rot);
            }
        } else {
            for (uint r = sgid; r < subM; r += 4u) {
                if (c0 + lane < I) Y[size_t(rowBase + mSub + r) * I + c0 + lane] = half(tgAct[r * 32u + lane]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
