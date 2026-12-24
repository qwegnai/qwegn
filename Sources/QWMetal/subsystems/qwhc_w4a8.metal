// qwhc_w4a8.metal — Single-row 256-thread HyperConnection kernels over Tile16_W{4,8}A8 weights, f32 end to end.
// Zero NAX tensor ops, zero constant LUTs, zero inner-loop barriers: ships in Metal 4 and Metal 3.2 metallibs.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_w4a8_tile16.metalh"
#include "../include/qw_weight_basis.metalh"
#include "../include/qwhc_common.metalh"
using namespace metal;

template <uint BITS>
static inline void qw_w4a8_hc_fold_sb(
    float dot0, float dot1, float xSum, half2 sb0, half2 sb1,
    thread float& acc0, thread float& acc1)
{
    if (BITS == 8u || QW_TILE16_DIRECT_BIAS) {
        acc0 = fma(dot0, float(sb0.x), fma(float(sb0.y), xSum, acc0));
        acc1 = fma(dot1, float(sb1.x), fma(float(sb1.y), xSum, acc1));
    } else {
        acc0 = fma(fma(float(sb0.y), xSum, dot0), float(sb0.x), acc0);
        acc1 = fma(fma(float(sb1.y), xSum, dot1), float(sb1.x), acc1);
    }
}

template <uint BITS>
static inline void qw_w4a8_hc_accum_f4(
    uint4 w8, uint2 w4, float4 xLo, float4 xHi,
    thread float& dot0, thread float& dot1, thread float& xSum)
{
    xSum += (xLo.x + xLo.y) + (xLo.z + xLo.w) + (xHi.x + xHi.y) + (xHi.z + xHi.w);
    if constexpr (BITS == 8u) {
        dot0 += dot(float4(as_type<char4>(w8.x)), xLo) + dot(float4(as_type<char4>(w8.z)), xHi);
        dot1 += dot(float4(as_type<char4>(w8.y)), xLo) + dot(float4(as_type<char4>(w8.w)), xHi);
    } else {
        dot0 += dot(float4(as_type<uchar4>(w4.x & 0x0F0F0F0Fu)), xLo)
              + dot(float4(as_type<uchar4>((w4.x >> 4u) & 0x0F0F0F0Fu)), xHi);
        dot1 += dot(float4(as_type<uchar4>(w4.y & 0x0F0F0F0Fu)), xLo)
              + dot(float4(as_type<uchar4>((w4.y >> 4u) & 0x0F0F0F0Fu)), xHi);
    }
}

template <uint BITS, uint SUBS>
static inline void qwg_hc_down_inject_tile16_body(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const float* xRot, device float* yLow,
    device const ushort* injW, device const float* xXn, device float* yInj,
    uint NDown, uint K, float scale, uint CH, uint2 tgp, uint sg, uint lane,
    threadgroup float (*sAcc)[4][8], threadgroup float (*partial)[8])
{
    constexpr uint GRP = SUBS * 32u;
    const uint tg = tgp.x, rwBase = tgp.y * 4u, realCH = CH & 0xFFu, rows = max(1u, CH >> 8u);
    if (rwBase >= rows) return;
    const uint M = min(4u, rows - rwBase);
    const uint nDownTG = ((NDown + 15u) >> 4u) << 1u, tid = sg * 32u + lane;

    if (tg >= nDownTG) {
        if (realCH == 0u) return;
        const uint n = tg - nDownTG, K4 = K >> 2u;
        device const ushort4* wRow4 = (device const ushort4*)(injW + (size_t)n * K);
        if (M == 1u) {
            device const float4* xn4 = (device const float4*)(xXn + (size_t)rwBase * K);
            float acc = 0.0f;
            for (uint k4 = tid; k4 < K4; k4 += 256u) {
                const ushort4 u = wRow4[k4];
                const float4 w = float4(as_type<float>(uint(u.x) << 16u), as_type<float>(uint(u.y) << 16u),
                                        as_type<float>(uint(u.z) << 16u), as_type<float>(uint(u.w) << 16u));
                acc += dot(w, xn4[k4]);
            }
            acc = simd_sum(acc);
            if (lane == 0u) partial[0][sg] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                const float y = (partial[0][0] + partial[0][1]) + (partial[0][2] + partial[0][3])
                              + (partial[0][4] + partial[0][5]) + (partial[0][6] + partial[0][7]);
                yInj[(size_t)rwBase * realCH + n] = 2.0f / (1.0f + exp(-(y / scale)));
            }
            return;
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k4 = tid; k4 < K4; k4 += 256u) {
            const ushort4 u = wRow4[k4];
            const float4 w = float4(as_type<float>(uint(u.x) << 16u), as_type<float>(uint(u.y) << 16u),
                                    as_type<float>(uint(u.z) << 16u), as_type<float>(uint(u.w) << 16u));
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                if (m < M) {
                    acc[m] += dot(w, ((device const float4*)(xXn + (size_t)(rwBase + m) * K))[k4]);
                }
            }
        }
        #pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            if (m < M) {
                const float s = simd_sum(acc[m]);
                if (lane == 0u) partial[m][sg] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < M) {
            const float y = (partial[tid][0] + partial[tid][1]) + (partial[tid][2] + partial[tid][3])
                          + (partial[tid][4] + partial[tid][5]) + (partial[tid][6] + partial[tid][7]);
            yInj[(size_t)(rwBase + tid) * realCH + n] = 2.0f / (1.0f + exp(-(y / scale)));
        }
        return;
    }

    const uint bTile = tg >> 1u, halfRow = tg & 1u, n0 = bTile << 4u, Kg = K / GRP;
    const uint mySub = lane >> 4u, lane16 = lane & 15u;
    const uint wLane = (halfRow << 4u) | lane16;
    const uint fm = (halfRow << 2u) | ((lane16 >> 1u) & 3u);
    const uint fn = (((lane16 >> 2u) & 2u) | (lane16 & 1u)) * 4u;
    device const Tile16_IntNAX<BITS, SUBS>* wTile = W + (size_t)bTile * Kg;

    if (M == 1u) {
        const uint gStart = (Kg * sg) >> 3u, gEnd = (Kg * (sg + 1u)) >> 3u;
        device const float* xr0 = xRot + (size_t)rwBase * K;
        float acc0 = 0.0f, acc1 = 0.0f;
        if constexpr (SUBS == 2u) {
            if (gStart < gEnd) {
                uint4 w8 = uint4(0u); uint2 w4 = uint2(0u);
                if constexpr (BITS == 8u) w8 = wTile[gStart].qs[mySub][wLane];
                else w4 = wTile[gStart].qs[mySub][wLane];
                half2 sb0 = wTile[gStart].sb[fm], sb1 = wTile[gStart].sb[fm + 8u];
                for (uint g = gStart; g < gEnd; ++g) {
                    uint4 nw8 = w8; uint2 nw4 = w4;
                    half2 nsb0 = sb0, nsb1 = sb1;
                    if ((g + 1u) < gEnd) {
                        if constexpr (BITS == 8u) nw8 = wTile[g + 1u].qs[mySub][wLane];
                        else nw4 = wTile[g + 1u].qs[mySub][wLane];
                        nsb0 = wTile[g + 1u].sb[fm];
                        nsb1 = wTile[g + 1u].sb[fm + 8u];
                    }
                    device const float* xr = xr0 + (size_t)g * GRP + (mySub << 5u) + fn;
                    float dot0 = 0.0f, dot1 = 0.0f, xSum = 0.0f;
                    qw_w4a8_hc_accum_f4<BITS>(w8, w4, *(device const float4*)xr, *(device const float4*)(xr + 16u),
                                              dot0, dot1, xSum);
                    qw_w4a8_hc_fold_sb<BITS>(dot0, dot1, xSum, sb0, sb1, acc0, acc1);
                    w8 = nw8; w4 = nw4; sb0 = nsb0; sb1 = nsb1;
                }
            }
        } else {
            for (uint g = gStart; g < gEnd; ++g) {
                float dot0 = 0.0f, dot1 = 0.0f, xSum = 0.0f;
                #pragma unroll
                for (uint sPair = 0u; sPair < SUBS; sPair += 2u) {
                    const uint sub = sPair + mySub;
                    uint4 w8 = uint4(0u); uint2 w4 = uint2(0u);
                    if constexpr (BITS == 8u) w8 = wTile[g].qs[sub][wLane];
                    else w4 = wTile[g].qs[sub][wLane];
                    device const float* xr = xr0 + (size_t)g * GRP + (sub << 5u) + fn;
                    qw_w4a8_hc_accum_f4<BITS>(w8, w4, *(device const float4*)xr, *(device const float4*)(xr + 16u),
                                              dot0, dot1, xSum);
                }
                qw_w4a8_hc_fold_sb<BITS>(dot0, dot1, xSum, wTile[g].sb[fm], wTile[g].sb[fm + 8u], acc0, acc1);
            }
        }
        acc0 += simd_shuffle_xor(acc0, ushort(1));
        acc0 += simd_shuffle_xor(acc0, ushort(8));
        acc0 += simd_shuffle_xor(acc0, ushort(16));
        acc1 += simd_shuffle_xor(acc1, ushort(1));
        acc1 += simd_shuffle_xor(acc1, ushort(8));
        acc1 += simd_shuffle_xor(acc1, ushort(16));
        if (mySub == 0u && fn == 0u) {
            const uint r = (lane16 >> 1u) & 3u;
            sAcc[sg][0][r] = acc0;
            sAcc[sg][0][r + 4u] = acc1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 8u) {
            const uint row = n0 + halfRow * 4u + ((lane < 4u) ? lane : (lane + 4u));
            if (row < NDown) {
                const float y = (sAcc[0][0][lane] + sAcc[1][0][lane]) + (sAcc[2][0][lane] + sAcc[3][0][lane])
                              + (sAcc[4][0][lane] + sAcc[5][0][lane]) + (sAcc[6][0][lane] + sAcc[7][0][lane]);
                const float z = y / scale;
                yLow[(size_t)rwBase * NDown + row] = z / (1.0f + exp(-z));
            }
        }
        return;
    }

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint g = sg; g < Kg; g += 8u) {
        float dot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float xSum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint sPair = 0u; sPair < SUBS; sPair += 2u) {
            const uint sub = sPair + mySub;
            uint4 w8 = uint4(0u); uint2 w4 = uint2(0u);
            if constexpr (BITS == 8u) w8 = wTile[g].qs[sub][wLane];
            else w4 = wTile[g].qs[sub][wLane];
            const size_t xOff = (size_t)g * GRP + (sub << 5u) + fn;
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                if (m < M) {
                    device const float* xr = xRot + (size_t)(rwBase + m) * K + xOff;
                    qw_w4a8_hc_accum_f4<BITS>(w8, w4, *(device const float4*)xr, *(device const float4*)(xr + 16u),
                                              dot0[m], dot1[m], xSum[m]);
                }
            }
        }
        const half2 sb0 = wTile[g].sb[fm], sb1 = wTile[g].sb[fm + 8u];
        #pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            if (m < M) qw_w4a8_hc_fold_sb<BITS>(dot0[m], dot1[m], xSum[m], sb0, sb1, acc0[m], acc1[m]);
        }
    }
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        if (m < M) {
            acc0[m] += simd_shuffle_xor(acc0[m], ushort(1));
            acc0[m] += simd_shuffle_xor(acc0[m], ushort(8));
            acc0[m] += simd_shuffle_xor(acc0[m], ushort(16));
            acc1[m] += simd_shuffle_xor(acc1[m], ushort(1));
            acc1[m] += simd_shuffle_xor(acc1[m], ushort(8));
            acc1[m] += simd_shuffle_xor(acc1[m], ushort(16));
            if (mySub == 0u && fn == 0u) {
                const uint r = (lane16 >> 1u) & 3u;
                sAcc[sg][m][r] = acc0[m];
                sAcc[sg][m][r + 4u] = acc1[m];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 8u) {
        const uint row = n0 + halfRow * 4u + ((lane < 4u) ? lane : (lane + 4u));
        if (row < NDown) {
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                if (m < M) {
                    const float y = (sAcc[0][m][lane] + sAcc[1][m][lane]) + (sAcc[2][m][lane] + sAcc[3][m][lane])
                                  + (sAcc[4][m][lane] + sAcc[5][m][lane]) + (sAcc[6][m][lane] + sAcc[7][m][lane]);
                    const float z = y / scale;
                    yLow[(size_t)(rwBase + m) * NDown + row] = z / (1.0f + exp(-z));
                }
            }
        }
    }
}

template <uint BITS, uint SUBS>
static inline void qwg_hc_up_mix_h32_tile16_body(
    device const Tile16_IntNAX<BITS, SUBS>* W,
    device const float* hcLow, device const float* xn,
    device float* mixed, device float* rotMixed,
    uint hidden, uint hc, uint R, uint2 tg, uint sg, uint lane,
    threadgroup float* sRot, threadgroup float (*sPart)[32])
{
    constexpr uint GRP = SUBS * 32u;
    const uint rw = tg.y, realHC = hc & 0xFFu;
    if (R > 512u || (R % GRP) != 0u || realHC == 0u) return;
    const uint nBlocks = R >> 5u, Kg = R / GRP, h0 = tg.x * 32u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) | ((lane >> 1u) & 3u);
    const uint fn = ((qid & 2u) | (lane & 1u)) * 4u;

    for (uint jb = sg; jb < nBlocks; jb += 8u) {
        sRot[jb * 32u + lane] = qwg_fwht32_lane_f32(hcLow[(size_t)rw * R + jb * 32u + lane], lane);
    }
    if (sg < 4u) sPart[sg][lane] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mix0 = 0.0f, mix1 = 0.0f;
    for (uint idx = sg; idx < realHC * 2u; idx += 8u) {
        const uint c = idx >> 1u, halfTile = idx & 1u;
        const uint bTile = ((c * hidden + h0) >> 4u) + halfTile;
        device const Tile16_IntNAX<BITS, SUBS>* wTile = W + (size_t)bTile * Kg;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint g = 0u; g < Kg; ++g) {
            float dot0 = 0.0f, dot1 = 0.0f, xSum = 0.0f;
            #pragma unroll
            for (uint sub = 0u; sub < SUBS; ++sub) {
                uint4 w8 = uint4(0u); uint2 w4 = uint2(0u);
                if constexpr (BITS == 8u) w8 = wTile[g].qs[sub][lane];
                else w4 = wTile[g].qs[sub][lane];
                const uint xOff = g * GRP + (sub << 5u) + fn;
                const float4 xLo = *(threadgroup const float4*)(sRot + xOff);
                const float4 xHi = *(threadgroup const float4*)(sRot + xOff + 16u);
                qw_w4a8_hc_accum_f4<BITS>(w8, w4, xLo, xHi, dot0, dot1, xSum);
            }
            qw_w4a8_hc_fold_sb<BITS>(dot0, dot1, xSum, wTile[g].sb[fm], wTile[g].sb[fm + 8u], acc0, acc1);
        }
        acc0 += simd_shuffle_xor(acc0, ushort(1));
        acc0 += simd_shuffle_xor(acc0, ushort(8));
        acc1 += simd_shuffle_xor(acc1, ushort(1));
        acc1 += simd_shuffle_xor(acc1, ushort(8));
        if (fn == 0u) {
            const uint l0 = halfTile * 16u + fm, l1 = l0 + 8u;
            const size_t xBase = ((size_t)rw * realHC + c) * hidden + h0;
            mix0 = fma(1.0f / (1.0f + exp(-acc0)), xn[xBase + l0], mix0);
            mix1 = fma(1.0f / (1.0f + exp(-acc1)), xn[xBase + l1], mix1);
        }
    }
    if (fn == 0u && sg < realHC * 2u) {
        const uint l0 = (sg & 1u) * 16u + fm;
        sPart[sg >> 1u][l0] = mix0;
        sPart[sg >> 1u][l0 + 8u] = mix1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float mv = ((sPart[0][lane] + sPart[1][lane]) + (sPart[2][lane] + sPart[3][lane])) / float(realHC);
        const size_t outIdx = (size_t)rw * hidden + h0 + lane;
        mixed[outIdx] = mv;
        rotMixed[outIdx] = qwg_fwht32_lane_f32(mv, lane);
    }
}

#define QW_TILE16_HC_F32_KERNELS(PREFIX, BITS, SUBS, TAG) \
kernel void qwg_hc_down_inject_##PREFIX##_##TAG##_f32( \
    device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]], \
    device const float* xRot [[buffer(1)]], device float* yLow [[buffer(2)]], \
    device const ushort* injW [[buffer(3)]], device const float* xXn [[buffer(4)]], \
    device float* yInj [[buffer(5)]], constant uint& NDown [[buffer(6)]], \
    constant uint& K [[buffer(7)]], constant float& scale [[buffer(8)]], \
    constant uint& CH [[buffer(9)]], uint2 tgp [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float sAcc[8][4][8]; threadgroup float partial[4][8]; \
    qwg_hc_down_inject_tile16_body<BITS, SUBS>(W, xRot, yLow, injW, xXn, yInj, \
        NDown, K, scale, CH, tgp, sg, lane, sAcc, partial); \
} \
kernel void qwg_hc_up_mix_h32_##PREFIX##_##TAG##_f32( \
    device const Tile16_IntNAX<BITS, SUBS>* W [[buffer(0)]], \
    device const float* hcLow [[buffer(1)]], device const float* xn [[buffer(2)]], \
    device float* mixed [[buffer(3)]], device float* rotMixed [[buffer(4)]], \
    constant uint& hidden [[buffer(5)]], constant uint& hc [[buffer(6)]], \
    constant uint& R [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float sRot[512]; threadgroup float sPart[4][32]; \
    qwg_hc_up_mix_h32_tile16_body<BITS, SUBS>(W, hcLow, xn, mixed, rotMixed, \
        hidden, hc, R, tg, sg, lane, sRot, sPart); \
}

QW_TILE16_HC_F32_KERNELS(w4a8, 4u, 2u, g64)
QW_TILE16_HC_F32_KERNELS(w4a8, 4u, 4u, g128)
QW_TILE16_HC_F32_KERNELS(w4a8, 4u, 8u, g256)
QW_TILE16_HC_F32_KERNELS(w8a8, 8u, 2u, g64)
QW_TILE16_HC_F32_KERNELS(w8a8, 8u, 4u, g128)
