// qwgemm_sg_w4a8.metal — Zero-ULP Metal 3.2 simdgroup_half8x8 GEMM and SwiGLU on Tile16_W{4,8}A8.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "../include/qw_w4a8_tile16.metalh"
#include "../include/qw_weight_basis.metalh"
using namespace metal;

#define QW_SG_W4A8_LD 40u

union QWSGW4A8Mem {
    struct {
        half a[32u * QW_SG_W4A8_LD];
        half b[64u * QW_SG_W4A8_LD];
    } ab;
    float c[4u * 8u * 32u];
};

union QWSGW4A8M8SGMem {
    struct {
        half a[8u * QW_SG_W4A8_LD];
        half b[16u * QW_SG_W4A8_LD];
    } ab;
    float c[8u * 16u];
};

union QWSGW4A8M8SwigluSGMem {
    struct {
        half a[8u * QW_SG_W4A8_LD];
        half bG[16u * QW_SG_W4A8_LD];
        half bU[16u * QW_SG_W4A8_LD];
    } ab;
    float c[2u * 8u * 16u];
};

METAL_FUNC void qw_sg_w4a8_load_xq_m8_sg(
    device const int8_t* Xq,
    uint m0, uint M, uint K, uint kBase, uint lane,
    threadgroup half* As)
{
    const uint kIn = (lane & 7u) * 4u;
    const uint r0 = lane >> 3u;
    #pragma unroll
    for (uint step = 0u; step < 2u; ++step) {
        const uint r = r0 + step * 4u;
        const uint row = m0 + r;
        half4 v = half4(0.0h);
        if (row < M) {
            const char4 q = *(device const char4*)(Xq + size_t(row) * K + kBase + kIn);
            v = half4(q);
        }
        *(threadgroup half4*)(As + r * QW_SG_W4A8_LD + kIn) = v;
    }
}

METAL_FUNC void qw_sg_w4a8_load_xq(
    device const int8_t* Xq,
    uint m0, uint M, uint K, uint kBase, uint lid,
    threadgroup half* As)
{
    const uint kIn = (lid & 7u) * 4u;
    const uint r0 = lid >> 3u;
    #pragma unroll
    for (uint r = r0; r < 32u; r += 16u) {
        const uint row = m0 + r;
        half4 v = half4(0.0h);
        if (row < M) {
            const char4 q = *(device const char4*)(Xq + size_t(row) * K + kBase + kIn);
            v = half4(q);
        }
        *(threadgroup half4*)(As + r * QW_SG_W4A8_LD + kIn) = v;
    }
}

template <uint BITS, uint SUBS>
METAL_FUNC void qw_sg_w4a8_load_wq_tile16(
    device const Tile16_IntNAX<BITS, SUBS>* tilePtr,
    bool active, uint sub, uint lane, uint fm, uint fn,
    threadgroup half* dst16)
{
    half4 v0Lo = half4(0.0h), v0Hi = half4(0.0h), v1Lo = half4(0.0h), v1Hi = half4(0.0h);
    if (active) {
        if constexpr (BITS == 8u) {
            const uint4 w = tilePtr->qs[sub][lane];
            v0Lo = half4(as_type<char4>(w.x));
            v0Hi = half4(as_type<char4>(w.z));
            v1Lo = half4(as_type<char4>(w.y));
            v1Hi = half4(as_type<char4>(w.w));
        } else {
            const uint2 w = tilePtr->qs[sub][lane];
            v0Lo = half4(as_type<uchar4>(w.x & 0x0F0F0F0Fu));
            v0Hi = half4(as_type<uchar4>((w.x >> 4u) & 0x0F0F0F0Fu));
            v1Lo = half4(as_type<uchar4>(w.y & 0x0F0F0F0Fu));
            v1Hi = half4(as_type<uchar4>((w.y >> 4u) & 0x0F0F0F0Fu));
        }
    }
    *(threadgroup half4*)(dst16 + fm * QW_SG_W4A8_LD + fn) = v0Lo;
    *(threadgroup half4*)(dst16 + fm * QW_SG_W4A8_LD + fn + 16u) = v0Hi;
    *(threadgroup half4*)(dst16 + (fm + 8u) * QW_SG_W4A8_LD + fn) = v1Lo;
    *(threadgroup half4*)(dst16 + (fm + 8u) * QW_SG_W4A8_LD + fn + 16u) = v1Hi;
}

template <uint BITS>
METAL_FUNC float qw_sg_w4a8_fold_group(float acc, float sum, float xsc, float xs, half2 sb) {
    if (BITS == 8u || QW_TILE16_DIRECT_BIAS) {
        return fma(sum, float(sb.x) * xsc, fma(float(sb.y), xsc * xs, acc));
    } else {
        return fma(fma(float(sb.y), xs, sum), float(sb.x) * xsc, acc);
    }
}

template <uint BITS, uint SUBS>
static inline void qw_gemm_w4a8_sg_body(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const int8_t* Xq,
    device const float* Xsc,
    device const float* Xsum,
    device void* Y,
    constant QWW4A8Params& p,
    uint2 tgid, uint lid, uint sgid, uint lane,
    threadgroup QWSGW4A8Mem& tgMem)
{
    const uint m0 = tgid.y * 32u;
    const uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint sgM = sgid >> 1u;
    const uint sgN = sgid & 1u;
    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint Kg = p.K / (SUBS * 32u);
    const uint bTile = tgid.x * 4u + sgid;
    const bool wActive = (bTile << 4u) < p.N;
    device const Tile16_IntNAX<BITS, SUBS>* wBase = W + size_t(bTile) * Kg;

    const uint nCol = n0 + sgN * 32u + lane;
    const bool colValid = nCol < p.N;
    const uint colTile = nCol >> 4u;
    const uint colRow = nCol & 15u;
    device const Tile16_IntNAX<BITS, SUBS>* wColBase = W + size_t(colTile) * Kg;
    threadgroup float* cBuf = tgMem.c + sgid * 256u;
    const uint xLaneRow = m0 + sgM * 16u + lane;
    const bool xLaneValid = (lane < 16u) && (xLaneRow < p.M);

    float acc[2][8];
    #pragma unroll
    for (uint tm = 0u; tm < 2u; ++tm) {
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) acc[tm][r] = 0.0f;
    }

    for (uint g = 0u; g < Kg; ++g) {
        simdgroup_float8x8 grpAcc[2][4];
        #pragma unroll
        for (uint tm = 0u; tm < 2u; ++tm) {
            #pragma unroll
            for (uint tn = 0u; tn < 4u; ++tn) grpAcc[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        device const Tile16_IntNAX<BITS, SUBS>* wTile = wBase + g;
        for (uint sub = 0u; sub < SUBS; ++sub) {
            const uint kBase = (g * SUBS + sub) << 5u;
            qw_sg_w4a8_load_xq(Xq, m0, p.M, p.K, kBase, lid, tgMem.ab.a);
            qw_sg_w4a8_load_wq_tile16<BITS, SUBS>(
                wTile, wActive, sub, lane, fm, fn, tgMem.ab.b + sgid * 16u * QW_SG_W4A8_LD);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1;
                simdgroup_load(a0, tgMem.ab.a + (sgM * 16u) * QW_SG_W4A8_LD + kk, QW_SG_W4A8_LD);
                simdgroup_load(a1, tgMem.ab.a + (sgM * 16u + 8u) * QW_SG_W4A8_LD + kk, QW_SG_W4A8_LD);
                #pragma unroll
                for (uint tn = 0u; tn < 4u; ++tn) {
                    simdgroup_half8x8 bMat;
                    simdgroup_load(bMat,
                        tgMem.ab.b + (sgN * 32u + tn * 8u) * QW_SG_W4A8_LD + kk,
                        QW_SG_W4A8_LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(grpAcc[0][tn], a0, bMat, grpAcc[0][tn]);
                    simdgroup_multiply_accumulate(grpAcc[1][tn], a1, bMat, grpAcc[1][tn]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const half2 sb = colValid ? wColBase[g].sb[colRow] : half2(0.0h);
        const size_t gRowOff = size_t(g) * p.M;
        const float myXsc = xLaneValid ? Xsc[gRowOff + xLaneRow] : 0.0f;
        const float myXs  = xLaneValid ? Xsum[gRowOff + xLaneRow] : 0.0f;
        #pragma unroll
        for (uint tm = 0u; tm < 2u; ++tm) {
            #pragma unroll
            for (uint tn = 0u; tn < 4u; ++tn) {
                simdgroup_store(grpAcc[tm][tn], cBuf + tn * 8u, 32);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint rowBase = m0 + sgM * 16u + tm * 8u;
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                const float xsc = simd_shuffle(myXsc, ushort(tm * 8u + r));
                const float xs  = simd_shuffle(myXs,  ushort(tm * 8u + r));
                if (colValid && (rowBase + r < p.M)) {
                    acc[tm][r] = qw_sg_w4a8_fold_group<BITS>(acc[tm][r], cBuf[r * 32u + lane], xsc, xs, sb);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!colValid) return;
    const uint epi = p.flags & 0xFFu;
    const bool outF32 = (p.flags & 0x100u) != 0u;
    const bool outBF16 = (p.flags & 0x400u) != 0u;
    #pragma unroll
    for (uint tm = 0u; tm < 2u; ++tm) {
        const uint rowBase = m0 + sgM * 16u + tm * 8u;
        for (uint r = 0u; r < 8u; ++r) {
            const uint row = rowBase + r;
            if (row >= p.M) break;
            const float raw = acc[tm][r];
            const float val = (epi != 0u) ? qw_w4a8_apply_epilogue(raw, epi, p.scale, p.logitScale, p.softcap) : raw;
            const size_t yIdx = size_t(row) * p.yStride + nCol;
            if (outF32)       ((device float*)Y)[yIdx] = val;
            else if (outBF16) ((device bfloat*)Y)[yIdx] = qw_w4a8_bf16(val);
            else              ((device half*)Y)[yIdx] = half(val);
        }
    }
}

template <uint BITS, uint SUBS>
static inline void qw_gemm_w4a8_sg_swiglu_body(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const int8_t* Xq,
    device const float* Xsc,
    device const float* Xsum,
    device half* Y,
    constant uint4& miks,
    uint2 tgid, uint lid, uint sgid, uint lane,
    threadgroup QWSGW4A8Mem& tgMem)
{
    const uint M = miks.x & 0x1FFFFFFFu;
    const uint I = miks.y, K = miks.z, yStride = miks.w;
    const uint m0 = tgid.y * 32u;
    const uint n0 = tgid.x * 32u;
    if (m0 >= M || n0 >= I) return;

    const uint sgM = sgid >> 1u;
    const uint sgN = sgid & 1u;
    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint Kg = K / (SUBS * 32u);
    const uint bTileG0 = tgid.x * 2u;
    const uint localTile = sgid & 1u;
    const bool isUp = (sgid >= 2u);
    const uint bTile = bTileG0 + localTile + (isUp ? (I >> 4u) : 0u);
    const bool wActive = ((bTileG0 + localTile) << 4u) < I;
    device const Tile16_IntNAX<BITS, SUBS>* wBase = W + size_t(bTile) * Kg;

    const uint cOff = lane & 15u;
    const uint rOff = lane >> 4u;
    const uint nCol = n0 + sgN * 16u + cOff;
    const bool colValid = nCol < I;
    const uint colTileG = nCol >> 4u;
    const uint colTileU = colTileG + (I >> 4u);
    const uint colRow = nCol & 15u;
    device const Tile16_IntNAX<BITS, SUBS>* wColG = W + size_t(colTileG) * Kg;
    device const Tile16_IntNAX<BITS, SUBS>* wColU = W + size_t(colTileU) * Kg;
    threadgroup float* cBuf = tgMem.c + sgid * 256u;
    const uint xLaneRow = m0 + sgM * 16u + lane;
    const bool xLaneValid = (lane < 16u) && (xLaneRow < M);

    float accG[2][4], accU[2][4];
    #pragma unroll
    for (uint tm = 0u; tm < 2u; ++tm) {
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) { accG[tm][k] = 0.0f; accU[tm][k] = 0.0f; }
    }

    for (uint g = 0u; g < Kg; ++g) {
        simdgroup_float8x8 grpG[2][2], grpU[2][2];
        #pragma unroll
        for (uint tm = 0u; tm < 2u; ++tm) {
            #pragma unroll
            for (uint tn = 0u; tn < 2u; ++tn) {
                grpG[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                grpU[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        device const Tile16_IntNAX<BITS, SUBS>* wTile = wBase + g;
        for (uint sub = 0u; sub < SUBS; ++sub) {
            const uint kBase = (g * SUBS + sub) << 5u;
            qw_sg_w4a8_load_xq(Xq, m0, M, K, kBase, lid, tgMem.ab.a);
            qw_sg_w4a8_load_wq_tile16<BITS, SUBS>(
                wTile, wActive, sub, lane, fm, fn, tgMem.ab.b + sgid * 16u * QW_SG_W4A8_LD);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1;
                simdgroup_load(a0, tgMem.ab.a + (sgM * 16u) * QW_SG_W4A8_LD + kk, QW_SG_W4A8_LD);
                simdgroup_load(a1, tgMem.ab.a + (sgM * 16u + 8u) * QW_SG_W4A8_LD + kk, QW_SG_W4A8_LD);
                #pragma unroll
                for (uint tn = 0u; tn < 2u; ++tn) {
                    simdgroup_half8x8 bG, bU;
                    simdgroup_load(bG,
                        tgMem.ab.b + (sgN * 16u + tn * 8u) * QW_SG_W4A8_LD + kk,
                        QW_SG_W4A8_LD, ulong2(0, 0), true);
                    simdgroup_load(bU,
                        tgMem.ab.b + (32u + sgN * 16u + tn * 8u) * QW_SG_W4A8_LD + kk,
                        QW_SG_W4A8_LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(grpG[0][tn], a0, bG, grpG[0][tn]);
                    simdgroup_multiply_accumulate(grpG[1][tn], a1, bG, grpG[1][tn]);
                    simdgroup_multiply_accumulate(grpU[0][tn], a0, bU, grpU[0][tn]);
                    simdgroup_multiply_accumulate(grpU[1][tn], a1, bU, grpU[1][tn]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const half2 sbG = colValid ? wColG[g].sb[colRow] : half2(0.0h);
        const half2 sbU = colValid ? wColU[g].sb[colRow] : half2(0.0h);
        const size_t gRowOff = size_t(g) * M;
        const float myXsc = xLaneValid ? Xsc[gRowOff + xLaneRow] : 0.0f;
        const float myXs  = xLaneValid ? Xsum[gRowOff + xLaneRow] : 0.0f;
        #pragma unroll
        for (uint tm = 0u; tm < 2u; ++tm) {
            #pragma unroll
            for (uint tn = 0u; tn < 2u; ++tn) {
                simdgroup_store(grpG[tm][tn], cBuf + tn * 8u, 32);
                simdgroup_store(grpU[tm][tn], cBuf + 16u + tn * 8u, 32);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint rowBase = m0 + sgM * 16u + tm * 8u;
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                const uint r = rOff + k * 2u;
                const float xsc = simd_shuffle(myXsc, ushort(tm * 8u + r));
                const float xs  = simd_shuffle(myXs,  ushort(tm * 8u + r));
                if (colValid && (rowBase + r < M)) {
                    accG[tm][k] = qw_sg_w4a8_fold_group<BITS>(accG[tm][k], cBuf[r * 32u + cOff], xsc, xs, sbG);
                    accU[tm][k] = qw_sg_w4a8_fold_group<BITS>(accU[tm][k], cBuf[r * 32u + 16u + cOff], xsc, xs, sbU);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (QW_SWIGLU_ROTATE_OUT) {
        #pragma unroll
        for (uint tm = 0u; tm < 2u; ++tm) {
            const uint rowBase = m0 + sgM * 16u + tm * 8u;
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                const uint rLocal = sgM * 16u + tm * 8u + rOff + k * 2u;
                const uint row = rowBase + rOff + k * 2u;
                tgMem.c[rLocal * 32u + sgN * 16u + cOff] = (colValid && row < M)
                    ? qwg_swiglu_mul(float(half(accG[tm][k])), float(half(accU[tm][k]))) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qw_w4a8_fwht32_rows_store(tgMem.c, Y, m0, M, n0, I, yStride, 32u, sgid, 4u, lane);
        return;
    }
    if (!colValid) return;
    #pragma unroll
    for (uint tm = 0u; tm < 2u; ++tm) {
        const uint rowBase = m0 + sgM * 16u + tm * 8u;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const uint row = rowBase + rOff + k * 2u;
            if (row < M) {
                Y[size_t(row) * yStride + nCol] = half(qwg_swiglu_mul(float(half(accG[tm][k])), float(half(accU[tm][k]))));
            }
        }
    }
}

template <uint BITS, uint SUBS>
static inline void qw_gemm_w4a8_sg_m8_body(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const int8_t* Xq,
    device const float* Xsc,
    device const float* Xsum,
    device void* Y,
    constant QWW4A8Params& p,
    uint2 tgid, uint sgid, uint lane,
    threadgroup QWSGW4A8M8SGMem& sgMem)
{
    const uint m0 = tgid.y * 8u;
    const uint bTile = tgid.x * 2u + sgid;
    const uint n0 = bTile << 4u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint Kg = p.K / (SUBS * 32u);
    device const Tile16_IntNAX<BITS, SUBS>* wBase = W + size_t(bTile) * Kg;

    const uint cOff = lane & 15u;
    const uint rHalf = lane >> 4u;
    const uint nCol = n0 + cOff;
    const bool colValid = nCol < p.N;
    const uint xLaneRow = m0 + lane;
    const bool xLaneValid = (lane < 8u) && (xLaneRow < p.M);

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint g = 0u; g < Kg; ++g) {
        simdgroup_float8x8 grp0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 grp1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const Tile16_IntNAX<BITS, SUBS>* wTile = wBase + g;
        for (uint sub = 0u; sub < SUBS; ++sub) {
            const uint kBase = (g * SUBS + sub) << 5u;
            qw_sg_w4a8_load_xq_m8_sg(Xq, m0, p.M, p.K, kBase, lane, sgMem.ab.a);
            qw_sg_w4a8_load_wq_tile16<BITS, SUBS>(
                wTile, true, sub, lane, fm, fn, sgMem.ab.b);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, b0, b1;
                simdgroup_load(a0, sgMem.ab.a + kk, QW_SG_W4A8_LD);
                simdgroup_load(b0, sgMem.ab.b + kk, QW_SG_W4A8_LD, ulong2(0, 0), true);
                simdgroup_load(b1, sgMem.ab.b + 8u * QW_SG_W4A8_LD + kk, QW_SG_W4A8_LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(grp0, a0, b0, grp0);
                simdgroup_multiply_accumulate(grp1, a0, b1, grp1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        const half2 sb = colValid ? wBase[g].sb[cOff] : half2(0.0h);
        const size_t gRowOff = size_t(g) * p.M;
        const float myXsc = xLaneValid ? Xsc[gRowOff + xLaneRow] : 0.0f;
        const float myXs  = xLaneValid ? Xsum[gRowOff + xLaneRow] : 0.0f;
        simdgroup_store(grp0, sgMem.c, 16);
        simdgroup_store(grp1, sgMem.c + 8u, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = rHalf + k * 2u;
            const float xsc = simd_shuffle(myXsc, ushort(r));
            const float xs  = simd_shuffle(myXs,  ushort(r));
            if (colValid && (m0 + r < p.M)) {
                acc[k] = qw_sg_w4a8_fold_group<BITS>(acc[k], sgMem.c[r * 16u + cOff], xsc, xs, sb);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!colValid) return;
    const uint epi = p.flags & 0xFFu;
    const bool outF32 = (p.flags & 0x100u) != 0u;
    const bool outBF16 = (p.flags & 0x400u) != 0u;
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const uint row = m0 + rHalf + k * 2u;
        if (row < p.M) {
            const float raw = acc[k];
            const float val = (epi != 0u) ? qw_w4a8_apply_epilogue(raw, epi, p.scale, p.logitScale, p.softcap) : raw;
            const size_t yIdx = size_t(row) * p.yStride + nCol;
            if (outF32)       ((device float*)Y)[yIdx] = val;
            else if (outBF16) ((device bfloat*)Y)[yIdx] = qw_w4a8_bf16(val);
            else              ((device half*)Y)[yIdx] = half(val);
        }
    }
}

template <uint BITS, uint SUBS>
static inline void qw_gemm_w4a8_sg_m8_swiglu_body(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const int8_t* Xq,
    device const float* Xsc,
    device const float* Xsum,
    device half* Y,
    constant uint4& miks,
    uint2 tgid, uint sgid, uint lane,
    threadgroup QWSGW4A8M8SwigluSGMem& sgMem,
    threadgroup float* tgAct)
{
    const uint M = miks.x & 0x1FFFFFFFu;
    const uint I = miks.y, K = miks.z, yStride = miks.w;
    const uint m0 = tgid.y * 8u;
    const uint c0 = tgid.x * 32u;
    const uint bTileG = tgid.x * 2u + sgid;
    const uint n0 = bTileG << 4u;
    if (m0 >= M || c0 >= I) return;

    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint Kg = K / (SUBS * 32u);
    device const Tile16_IntNAX<BITS, SUBS>* wBaseG = W + size_t(bTileG) * Kg;
    device const Tile16_IntNAX<BITS, SUBS>* wBaseU = W + size_t(bTileG + (I >> 4u)) * Kg;

    const uint cOff = lane & 15u;
    const uint rHalf = lane >> 4u;
    const uint nCol = n0 + cOff;
    const bool colValid = nCol < I;
    const uint xLaneRow = m0 + lane;
    const bool xLaneValid = (lane < 8u) && (xLaneRow < M);

    float accG[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float accU[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (n0 < I) for (uint g = 0u; g < Kg; ++g) {
        simdgroup_float8x8 grpG0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 grpG1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 grpU0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 grpU1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const Tile16_IntNAX<BITS, SUBS>* wTileG = wBaseG + g;
        device const Tile16_IntNAX<BITS, SUBS>* wTileU = wBaseU + g;
        for (uint sub = 0u; sub < SUBS; ++sub) {
            const uint kBase = (g * SUBS + sub) << 5u;
            qw_sg_w4a8_load_xq_m8_sg(Xq, m0, M, K, kBase, lane, sgMem.ab.a);
            qw_sg_w4a8_load_wq_tile16<BITS, SUBS>(wTileG, true, sub, lane, fm, fn, sgMem.ab.bG);
            qw_sg_w4a8_load_wq_tile16<BITS, SUBS>(wTileU, true, sub, lane, fm, fn, sgMem.ab.bU);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, b0, b1;
                simdgroup_load(a0, sgMem.ab.a + kk, QW_SG_W4A8_LD);
                simdgroup_load(b0, sgMem.ab.bG + kk, QW_SG_W4A8_LD, ulong2(0, 0), true);
                simdgroup_load(b1, sgMem.ab.bG + 8u * QW_SG_W4A8_LD + kk, QW_SG_W4A8_LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(grpG0, a0, b0, grpG0);
                simdgroup_multiply_accumulate(grpG1, a0, b1, grpG1);
                simdgroup_load(b0, sgMem.ab.bU + kk, QW_SG_W4A8_LD, ulong2(0, 0), true);
                simdgroup_load(b1, sgMem.ab.bU + 8u * QW_SG_W4A8_LD + kk, QW_SG_W4A8_LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(grpU0, a0, b0, grpU0);
                simdgroup_multiply_accumulate(grpU1, a0, b1, grpU1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        const half2 sbG = colValid ? wBaseG[g].sb[cOff] : half2(0.0h);
        const half2 sbU = colValid ? wBaseU[g].sb[cOff] : half2(0.0h);
        const size_t gRowOff = size_t(g) * M;
        const float myXsc = xLaneValid ? Xsc[gRowOff + xLaneRow] : 0.0f;
        const float myXs  = xLaneValid ? Xsum[gRowOff + xLaneRow] : 0.0f;
        simdgroup_store(grpG0, sgMem.c, 16);
        simdgroup_store(grpG1, sgMem.c + 8u, 16);
        simdgroup_store(grpU0, sgMem.c + 128u, 16);
        simdgroup_store(grpU1, sgMem.c + 136u, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = rHalf + k * 2u;
            const float xsc = simd_shuffle(myXsc, ushort(r));
            const float xs  = simd_shuffle(myXs,  ushort(r));
            if (colValid && (m0 + r < M)) {
                accG[k] = qw_sg_w4a8_fold_group<BITS>(accG[k], sgMem.c[r * 16u + cOff], xsc, xs, sbG);
                accU[k] = qw_sg_w4a8_fold_group<BITS>(accU[k], sgMem.c[128u + r * 16u + cOff], xsc, xs, sbU);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (QW_SWIGLU_ROTATE_OUT) {
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const uint r = rHalf + k * 2u;
            tgAct[r * 32u + sgid * 16u + cOff] = (colValid && m0 + r < M)
                ? qwg_swiglu_mul(float(half(accG[k])), float(half(accU[k]))) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qw_w4a8_fwht32_rows_store(tgAct, Y, m0, M, c0, I, yStride, 8u, sgid, 2u, lane);
        return;
    }
    if (!colValid) return;
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const uint row = m0 + rHalf + k * 2u;
        if (row < M) {
            Y[size_t(row) * yStride + nCol] = half(qwg_swiglu_mul(float(half(accG[k])), float(half(accU[k]))));
        }
    }
}

template <uint BITS, uint SUBS>
static inline void qw_head_w4a8_sg_m8_argmax_body(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const int8_t* Xq,
    device const float* Xsc,
    device const float* Xsum,
    device float* Y,
    device uint* keysHi,
    device uint* keysLo,
    constant QWW4A8Params& p,
    uint2 tgid, uint sgid, uint lane,
    threadgroup QWSGW4A8M8SGMem& sgMem,
    threadgroup uint* sh, threadgroup uint* sl)
{
    const uint m0 = tgid.y * 8u;
    const uint n0 = tgid.x * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    const uint qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u));
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;
    const uint Kg = p.K / (SUBS * 32u);
    const uint bTile = tgid.x * 4u + sgid;
    const bool wActive = (bTile << 4u) < p.N;
    device const Tile16_IntNAX<BITS, SUBS>* wBase = W + size_t(bTile) * Kg;

    const uint cOff = lane & 15u;
    const uint rHalf = lane >> 4u;
    const uint nCol = n0 + sgid * 16u + cOff;
    const bool colValid = nCol < p.N;
    const uint xLaneRow = m0 + lane;
    const bool xLaneValid = (lane < 8u) && (xLaneRow < p.M);

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (wActive) {
        for (uint g = 0u; g < Kg; ++g) {
            simdgroup_float8x8 grp0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 grp1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            device const Tile16_IntNAX<BITS, SUBS>* wTile = wBase + g;
            for (uint sub = 0u; sub < SUBS; ++sub) {
                const uint kBase = (g * SUBS + sub) << 5u;
                qw_sg_w4a8_load_xq_m8_sg(Xq, m0, p.M, p.K, kBase, lane, sgMem.ab.a);
                qw_sg_w4a8_load_wq_tile16<BITS, SUBS>(wTile, true, sub, lane, fm, fn, sgMem.ab.b);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 a0, b0, b1;
                    simdgroup_load(a0, sgMem.ab.a + kk, QW_SG_W4A8_LD);
                    simdgroup_load(b0, sgMem.ab.b + kk, QW_SG_W4A8_LD, ulong2(0, 0), true);
                    simdgroup_load(b1, sgMem.ab.b + 8u * QW_SG_W4A8_LD + kk, QW_SG_W4A8_LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(grp0, a0, b0, grp0);
                    simdgroup_multiply_accumulate(grp1, a0, b1, grp1);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            const half2 sb = colValid ? wBase[g].sb[cOff] : half2(0.0h);
            const size_t gRowOff = size_t(g) * p.M;
            const float myXsc = xLaneValid ? Xsc[gRowOff + xLaneRow] : 0.0f;
            const float myXs  = xLaneValid ? Xsum[gRowOff + xLaneRow] : 0.0f;
            simdgroup_store(grp0, sgMem.c, 16);
            simdgroup_store(grp1, sgMem.c + 8u, 16);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                const uint r = rHalf + k * 2u;
                const float xsc = simd_shuffle(myXsc, ushort(r));
                const float xs  = simd_shuffle(myXs,  ushort(r));
                if (colValid && (m0 + r < p.M)) {
                    acc[k] = qw_sg_w4a8_fold_group<BITS>(acc[k], sgMem.c[r * 16u + cOff], xsc, xs, sb);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const bool writeLogits = (p.flags & 1u) != 0u;
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const uint r = rHalf + k * 2u;
        const uint m = m0 + r;
        uint bh = qw_sortable_f32_u32(-INFINITY), bl = 0u;
        if (colValid && m < p.M) {
            const float val = qw_w4a8_apply_epilogue(acc[k], 4u, 1.0f, p.logitScale, p.softcap);
            if (writeLogits) Y[size_t(m) * p.N + nCol] = val;
            qw_w4a8_argmax_step(val, nCol, bh, bl);
        }
        for (ushort mask = 8u; mask >= 1u; mask >>= 1u) {
            const uint oh = simd_shuffle_xor(bh, mask);
            const uint ol = simd_shuffle_xor(bl, mask);
            if (oh > bh || (oh == bh && ol > bl)) { bh = oh; bl = ol; }
        }
        if (cOff == 0u) { sh[r * 4u + sgid] = bh; sl[r * 4u + sgid] = bl; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u) {
        const uint r = lane >> 2u;
        const uint s = lane & 3u;
        uint th = sh[r * 4u + s], tl = sl[r * 4u + s];
        for (ushort mask = 2u; mask >= 1u; mask >>= 1u) {
            const uint oh = simd_shuffle_xor(th, mask);
            const uint ol = simd_shuffle_xor(tl, mask);
            if (oh > th || (oh == th && ol > tl)) { th = oh; tl = ol; }
        }
        if (s == 0u && (m0 + r) < p.M) {
            const size_t slotIdx = size_t(m0 + r) * p.yStride + tgid.x;
            keysHi[slotIdx] = th;
            keysLo[slotIdx] = tl;
        }
    }
}

#define QW_INT_A8_SG_KERNELS(PREFIX, BITS, SUBS, TAG)                           \
    kernel void qwg_gemm_##PREFIX##_##TAG##_sg(                                 \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const int8_t* Xq [[buffer(1)]],                                  \
        device const float* Xsc [[buffer(2)]],                                  \
        device const float* Xsum [[buffer(3)]],                                 \
        device void* Y [[buffer(4)]],                                           \
        constant QWW4A8Params& p [[buffer(5)]],                                 \
        uint2 tgid [[threadgroup_position_in_grid]],                            \
        uint lid [[thread_index_in_threadgroup]],                               \
        uint sgid [[simdgroup_index_in_threadgroup]],                           \
        uint lane [[thread_index_in_simdgroup]])                                \
    {                                                                           \
        threadgroup QWSGW4A8Mem tgMem;                                          \
        qw_gemm_w4a8_sg_body<BITS, SUBS>(W, Xq, Xsc, Xsum, Y, p, tgid, lid, sgid, lane, tgMem); \
    }                                                                           \
    kernel void qwg_gemm_##PREFIX##_##TAG##_sg_m8(                              \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const int8_t* Xq [[buffer(1)]],                                  \
        device const float* Xsc [[buffer(2)]],                                  \
        device const float* Xsum [[buffer(3)]],                                 \
        device void* Y [[buffer(4)]],                                           \
        constant QWW4A8Params& p [[buffer(5)]],                                 \
        uint2 tgid [[threadgroup_position_in_grid]],                            \
        uint sgid [[simdgroup_index_in_threadgroup]],                           \
        uint lane [[thread_index_in_simdgroup]])                                \
    {                                                                           \
        threadgroup QWSGW4A8M8SGMem tgMem[2];                                   \
        qw_gemm_w4a8_sg_m8_body<BITS, SUBS>(W, Xq, Xsc, Xsum, Y, p, tgid, sgid, lane, tgMem[sgid]); \
    }                                                                           \
    kernel void qwg_gemm_##PREFIX##_##TAG##_sg_swiglu(                          \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const int8_t* Xq [[buffer(1)]],                                  \
        device const float* Xsc [[buffer(2)]],                                  \
        device const float* Xsum [[buffer(3)]],                                 \
        device half* Y [[buffer(4)]],                                           \
        constant uint4& miks [[buffer(5)]],                                     \
        uint2 tgid [[threadgroup_position_in_grid]],                            \
        uint lid [[thread_index_in_threadgroup]],                               \
        uint sgid [[simdgroup_index_in_threadgroup]],                           \
        uint lane [[thread_index_in_simdgroup]])                                \
    {                                                                           \
        threadgroup QWSGW4A8Mem tgMem;                                          \
        qw_gemm_w4a8_sg_swiglu_body<BITS, SUBS>(W, Xq, Xsc, Xsum, Y, miks, tgid, lid, sgid, lane, tgMem); \
    }                                                                           \
    kernel void qwg_gemm_##PREFIX##_##TAG##_sg_m8_swiglu(                       \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const int8_t* Xq [[buffer(1)]],                                  \
        device const float* Xsc [[buffer(2)]],                                  \
        device const float* Xsum [[buffer(3)]],                                 \
        device half* Y [[buffer(4)]],                                           \
        constant uint4& miks [[buffer(5)]],                                     \
        uint2 tgid [[threadgroup_position_in_grid]],                            \
        uint sgid [[simdgroup_index_in_threadgroup]],                           \
        uint lane [[thread_index_in_simdgroup]])                                \
    {                                                                           \
        threadgroup QWSGW4A8M8SwigluSGMem tgMem[2];                             \
        threadgroup float tgAct[8u * 32u];                                      \
        qw_gemm_w4a8_sg_m8_swiglu_body<BITS, SUBS>(W, Xq, Xsc, Xsum, Y, miks, tgid, sgid, lane, tgMem[sgid], tgAct); \
    }                                                                           \
    kernel void qwg_head_##PREFIX##_##TAG##_sg_m8_argmax(                       \
        device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]],                \
        device const int8_t* Xq [[buffer(1)]],                                  \
        device const float* Xsc [[buffer(2)]],                                  \
        device const float* Xsum [[buffer(3)]],                                 \
        device float* Y [[buffer(4)]],                                          \
        device uint* keysHi [[buffer(5)]],                                      \
        device uint* keysLo [[buffer(6)]],                                      \
        constant QWW4A8Params& p [[buffer(7)]],                                 \
        uint2 tgid [[threadgroup_position_in_grid]],                            \
        uint sgid [[simdgroup_index_in_threadgroup]],                           \
        uint lane [[thread_index_in_simdgroup]])                                \
    {                                                                           \
        threadgroup QWSGW4A8M8SGMem tgMem[4];                                   \
        threadgroup uint sh[32], sl[32];                                        \
        qw_head_w4a8_sg_m8_argmax_body<BITS, SUBS>(W, Xq, Xsc, Xsum, Y, keysHi, keysLo, p, tgid, sgid, lane, tgMem[sgid], sh, sl); \
    }

QW_INT_A8_SG_KERNELS(w4a8, 4u, 2u, g64)
QW_INT_A8_SG_KERNELS(w4a8, 4u, 4u, g128)
QW_INT_A8_SG_KERNELS(w4a8, 4u, 8u, g256)
QW_INT_A8_SG_KERNELS(w8a8, 8u, 2u, g64)
QW_INT_A8_SG_KERNELS(w8a8, 8u, 4u, g128)
