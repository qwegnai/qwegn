// qwgemm_aq_mlp.metal — the size-preserving family's MLP gate/up GEMV.
//
// The incumbent's `qwg_gemv_q4g_silu_pair_dx_h16` geometry over the family's
// blocks: the same silu·up epilogue, and NO rotation — the family's weights
// carry none, so the intermediate must not be rotated either.
//
// buffers: 0 blocks | 1 x f16 | 4 N | 5 K | 8 h16

#include <metal_stdlib>
#include <metal_simdgroup>
#include "qw_dequant_multi.metalh"
using namespace metal;

/// The gate and up dots of four rows, one simdgroup's worth.
struct QWAQSiluPair {
    float4 gate;
    float4 up;
};

/// Two gate+up row pairs (4 weight rows total) sharing prescaled activations.
template <int BITS, int GROUP>
static inline float4 qwg_aq_silu_pair_rows2(device const char* blocks,
                                            device const half* x,
                                            uint r0, uint I, uint K, uint lane) {
#pragma clang fp contract(off) reassociate(off)
    const uint nBlocks = K >> 5u;
    const uint groupBytes = GROUP * BITS / 8 + 4u;
    const uint rowBytes = (K / GROUP) * groupBytes;
    device const char* g0 = blocks + (size_t)r0 * rowBytes;
    device const char* u0 = blocks + (size_t)(I + r0) * rowBytes;
    const uint s1 = (r0 + 1u < I) ? rowBytes : 0u;
    float4 acc = float4(0.0f);
    for (uint g = lane; g < nBlocks; g += 32u) {
        const uint col = g << 5u;
        half4 xlo[4], xhi[4];
        const float sumX = qwg_aq_load_prescaled32<BITS>(x + col, xlo, xhi);
        const size_t groupOff = size_t(col / GROUP) * groupBytes;
        const uint byteInGroup = (col % GROUP) * BITS / 8u;
        device const char* gp0 = g0 + groupOff;
        device const char* up0 = u0 + groupOff;
        if (QW_LOW_GPR) {
            #pragma clang loop unroll(disable)
            for (uint idx = 0u; idx < 4u; ++idx) {
                device const char* p = ((idx < 2u) ? gp0 : up0) + (((idx & 1u) != 0u) ? s1 : 0u);
                const float d = qwg_aq_slice_dot<BITS>(p, byteInGroup, xlo, xhi, sumX);
                if (idx == 0u) acc.x += d;
                else if (idx == 1u) acc.y += d;
                else if (idx == 2u) acc.z += d;
                else acc.w += d;
            }
        } else {
            acc.x += qwg_aq_slice_dot<BITS>(gp0, byteInGroup, xlo, xhi, sumX);
            acc.y += qwg_aq_slice_dot<BITS>(gp0 + s1, byteInGroup, xlo, xhi, sumX);
            acc.z += qwg_aq_slice_dot<BITS>(up0, byteInGroup, xlo, xhi, sumX);
            acc.w += qwg_aq_slice_dot<BITS>(up0 + s1, byteInGroup, xlo, xhi, sumX);
        }
    }
    acc += simd_shuffle_down(acc, 16);
    acc += simd_shuffle_down(acc, 8);
    acc += simd_shuffle_down(acc, 4);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 1);
    return acc;
}

/// Multi-row (M = 2..4) gate/up SwiGLU over 4 pairs per simdgroup (32 intermediate channels per TG),
/// reading each weight block once across all M activation rows.
template <int BITS, int GROUP>
static inline void qwg_aq_silu_pair_rows4_m(device const char* blocks,
                                            device const half* x,
                                            device half* h16,
                                            threadgroup half* tgAct,
                                            uint I, uint K, uint mRows,
                                            bool fuseFwht,
                                            uint tg, uint sgi, uint lane) {
#pragma clang fp contract(off) reassociate(off)
    const uint rBase = tg * 32u;
    const uint r0 = rBase + sgi * 4u;
    if (r0 < I) {
        const uint nBlocks = K >> 5u;
        const uint groupBytes = GROUP * BITS / 8 + 4u;
        const uint rowBytes = (K / GROUP) * groupBytes;
        device const char* g0 = blocks + (size_t)r0 * rowBytes;
        device const char* u0 = blocks + (size_t)(I + r0) * rowBytes;
        if (QW_LOW_GPR) {
            constexpr uint lowStep = (BITS < 8 || GROUP == 32) ? 2u : 1u;
            for (uint mBase = 0u; mBase < mRows; mBase += lowStep) {
                const bool hasSecond = (lowStep == 2u) && ((mBase + 1u) < mRows);
                float4 gate0 = float4(0.0f), gate1 = float4(0.0f);
                float4 up0 = float4(0.0f), up1 = float4(0.0f);
                if constexpr (BITS < 8 || GROUP == 32) {
                    if (hasSecond) {
                        for (uint g = lane; g < nBlocks; g += 32u) {
                            const uint col = g << 5u;
                            const size_t groupOff = size_t(col / GROUP) * groupBytes;
                            const uint byteInGroup = (col % GROUP) * BITS / 8u;
                            device const char* gp = g0 + groupOff;
                            device const char* up_p = u0 + groupOff;
                            half4 xlo0[4], xhi0[4], xlo1[4], xhi1[4];
                            const float2 sumX = float2(
                                qwg_aq_load_prescaled32<BITS>(x + (size_t)mBase * K + col, xlo0, xhi0),
                                qwg_aq_load_prescaled32<BITS>(x + (size_t)(mBase + 1u) * K + col, xlo1, xhi1));
                            #pragma clang loop unroll(disable)
                            for (uint idx = 0u; idx < 8u; ++idx) {
                                const uint r = idx & 3u;
                                const size_t step = (r0 + r < I) ? (size_t)r * rowBytes : 0u;
                                device const char* p = ((idx < 4u) ? gp : up_p) + step;
                                const float2 d = qwg_aq_slice_dot2<BITS>(p, byteInGroup, xlo0, xhi0, xlo1, xhi1, sumX);
                                if (idx == 0u)      { gate0.x += d.x; gate1.x += d.y; }
                                else if (idx == 1u) { gate0.y += d.x; gate1.y += d.y; }
                                else if (idx == 2u) { gate0.z += d.x; gate1.z += d.y; }
                                else if (idx == 3u) { gate0.w += d.x; gate1.w += d.y; }
                                else if (idx == 4u) { up0.x += d.x;   up1.x += d.y; }
                                else if (idx == 5u) { up0.y += d.x;   up1.y += d.y; }
                                else if (idx == 6u) { up0.z += d.x;   up1.z += d.y; }
                                else                { up0.w += d.x;   up1.w += d.y; }
                            }
                        }
                    } else {
                        for (uint g = lane; g < nBlocks; g += 32u) {
                            const uint col = g << 5u;
                            const size_t groupOff = size_t(col / GROUP) * groupBytes;
                            const uint byteInGroup = (col % GROUP) * BITS / 8u;
                            device const char* gp = g0 + groupOff;
                            device const char* up_p = u0 + groupOff;
                            half4 xlo0[4], xhi0[4];
                            const float sumX = qwg_aq_load_prescaled32<BITS>(x + (size_t)mBase * K + col, xlo0, xhi0);
                            #pragma clang loop unroll(disable)
                            for (uint idx = 0u; idx < 8u; ++idx) {
                                const uint r = idx & 3u;
                                const size_t step = (r0 + r < I) ? (size_t)r * rowBytes : 0u;
                                device const char* p = ((idx < 4u) ? gp : up_p) + step;
                                const float d = qwg_aq_slice_dot<BITS>(p, byteInGroup, xlo0, xhi0, sumX);
                                if (idx == 0u)      gate0.x += d;
                                else if (idx == 1u) gate0.y += d;
                                else if (idx == 2u) gate0.z += d;
                                else if (idx == 3u) gate0.w += d;
                                else if (idx == 4u) up0.x += d;
                                else if (idx == 5u) up0.y += d;
                                else if (idx == 6u) up0.z += d;
                                else                up0.w += d;
                            }
                        }
                    }
                } else {
                    for (uint g = lane; g < nBlocks; g += 32u) {
                        const uint col = g << 5u;
                        const size_t groupOff = size_t(col / GROUP) * groupBytes;
                        const uint byteInGroup = (col % GROUP) * BITS / 8u;
                        device const char* gp = g0 + groupOff;
                        device const char* up_p = u0 + groupOff;
                        half4 xlo0[4], xhi0[4];
                        const float sumX = qwg_aq_load_prescaled32<BITS>(x + (size_t)mBase * K + col, xlo0, xhi0);
                        #pragma clang loop unroll(disable)
                        for (uint idx = 0u; idx < 8u; ++idx) {
                            const uint r = idx & 3u;
                            const size_t step = (r0 + r < I) ? (size_t)r * rowBytes : 0u;
                            device const char* p = ((idx < 4u) ? gp : up_p) + step;
                            const float d = qwg_aq_slice_dot<BITS>(p, byteInGroup, xlo0, xhi0, sumX);
                            if (idx == 0u)      gate0.x += d;
                            else if (idx == 1u) gate0.y += d;
                            else if (idx == 2u) gate0.z += d;
                            else if (idx == 3u) gate0.w += d;
                            else if (idx == 4u) up0.x += d;
                            else if (idx == 5u) up0.y += d;
                            else if (idx == 6u) up0.z += d;
                            else                up0.w += d;
                        }
                    }
                }
                gate0 += simd_shuffle_down(gate0, 16); up0 += simd_shuffle_down(up0, 16);
                gate0 += simd_shuffle_down(gate0, 8);  up0 += simd_shuffle_down(up0, 8);
                gate0 += simd_shuffle_down(gate0, 4);  up0 += simd_shuffle_down(up0, 4);
                gate0 += simd_shuffle_down(gate0, 2);  up0 += simd_shuffle_down(up0, 2);
                gate0 += simd_shuffle_down(gate0, 1);  up0 += simd_shuffle_down(up0, 1);
                if (hasSecond) {
                    gate1 += simd_shuffle_down(gate1, 16); up1 += simd_shuffle_down(up1, 16);
                    gate1 += simd_shuffle_down(gate1, 8);  up1 += simd_shuffle_down(up1, 8);
                    gate1 += simd_shuffle_down(gate1, 4);  up1 += simd_shuffle_down(up1, 4);
                    gate1 += simd_shuffle_down(gate1, 2);  up1 += simd_shuffle_down(up1, 2);
                    gate1 += simd_shuffle_down(gate1, 1);  up1 += simd_shuffle_down(up1, 1);
                }
                if (lane == 0u) {
                    const uint c = sgi * 4u;
                    tgAct[mBase * 32u + c + 0u] = half(qwg_swiglu_mul(gate0.x, up0.x));
                    tgAct[mBase * 32u + c + 1u] = half(qwg_swiglu_mul(gate0.y, up0.y));
                    tgAct[mBase * 32u + c + 2u] = half(qwg_swiglu_mul(gate0.z, up0.z));
                    tgAct[mBase * 32u + c + 3u] = half(qwg_swiglu_mul(gate0.w, up0.w));
                    if (hasSecond) {
                        tgAct[(mBase + 1u) * 32u + c + 0u] = half(qwg_swiglu_mul(gate1.x, up1.x));
                        tgAct[(mBase + 1u) * 32u + c + 1u] = half(qwg_swiglu_mul(gate1.y, up1.y));
                        tgAct[(mBase + 1u) * 32u + c + 2u] = half(qwg_swiglu_mul(gate1.z, up1.z));
                        tgAct[(mBase + 1u) * 32u + c + 3u] = half(qwg_swiglu_mul(gate1.w, up1.w));
                    }
                }
            }
        } else {
            const uint st1 = (r0 + 1u < I) ? rowBytes : 0u;
            const uint st2 = (r0 + 2u < I) ? 2u * rowBytes : 0u;
            const uint st3 = (r0 + 3u < I) ? 3u * rowBytes : 0u;
            for (uint mBase = 0u; mBase < mRows; mBase += 2u) {
                const uint chunkM = min(2u, mRows - mBase);
                float4 gate0 = float4(0.0f), gate1 = float4(0.0f);
                float4 up0 = float4(0.0f), up1 = float4(0.0f);
                for (uint g = lane; g < nBlocks; g += 32u) {
                    const uint col = g << 5u;
                    const size_t groupOff = size_t(col / GROUP) * groupBytes;
                    const uint byteInGroup = (col % GROUP) * BITS / 8u;
                    device const char* gp = g0 + groupOff;
                    device const char* up_p = u0 + groupOff;
                    if (chunkM == 2u) {
                        half4 xlo0[4], xhi0[4], xlo1[4], xhi1[4];
                        const float2 sumX = float2(
                            qwg_aq_load_prescaled32<BITS>(x + (size_t)mBase * K + col, xlo0, xhi0),
                            qwg_aq_load_prescaled32<BITS>(x + (size_t)(mBase + 1u) * K + col, xlo1, xhi1));
                        { const float2 d = qwg_aq_slice_dot2<BITS>(gp, byteInGroup, xlo0, xhi0, xlo1, xhi1, sumX); gate0.x += d.x; gate1.x += d.y; }
                        { const float2 d = qwg_aq_slice_dot2<BITS>(gp + st1, byteInGroup, xlo0, xhi0, xlo1, xhi1, sumX); gate0.y += d.x; gate1.y += d.y; }
                        { const float2 d = qwg_aq_slice_dot2<BITS>(gp + st2, byteInGroup, xlo0, xhi0, xlo1, xhi1, sumX); gate0.z += d.x; gate1.z += d.y; }
                        { const float2 d = qwg_aq_slice_dot2<BITS>(gp + st3, byteInGroup, xlo0, xhi0, xlo1, xhi1, sumX); gate0.w += d.x; gate1.w += d.y; }
                        { const float2 d = qwg_aq_slice_dot2<BITS>(up_p, byteInGroup, xlo0, xhi0, xlo1, xhi1, sumX); up0.x += d.x; up1.x += d.y; }
                        { const float2 d = qwg_aq_slice_dot2<BITS>(up_p + st1, byteInGroup, xlo0, xhi0, xlo1, xhi1, sumX); up0.y += d.x; up1.y += d.y; }
                        { const float2 d = qwg_aq_slice_dot2<BITS>(up_p + st2, byteInGroup, xlo0, xhi0, xlo1, xhi1, sumX); up0.z += d.x; up1.z += d.y; }
                        { const float2 d = qwg_aq_slice_dot2<BITS>(up_p + st3, byteInGroup, xlo0, xhi0, xlo1, xhi1, sumX); up0.w += d.x; up1.w += d.y; }
                    } else {
                        half4 xlo0[4], xhi0[4];
                        const float sumX = qwg_aq_load_prescaled32<BITS>(x + (size_t)mBase * K + col, xlo0, xhi0);
                        gate0.x += qwg_aq_slice_dot<BITS>(gp, byteInGroup, xlo0, xhi0, sumX);
                        gate0.y += qwg_aq_slice_dot<BITS>(gp + st1, byteInGroup, xlo0, xhi0, sumX);
                        gate0.z += qwg_aq_slice_dot<BITS>(gp + st2, byteInGroup, xlo0, xhi0, sumX);
                        gate0.w += qwg_aq_slice_dot<BITS>(gp + st3, byteInGroup, xlo0, xhi0, sumX);
                        up0.x += qwg_aq_slice_dot<BITS>(up_p, byteInGroup, xlo0, xhi0, sumX);
                        up0.y += qwg_aq_slice_dot<BITS>(up_p + st1, byteInGroup, xlo0, xhi0, sumX);
                        up0.z += qwg_aq_slice_dot<BITS>(up_p + st2, byteInGroup, xlo0, xhi0, sumX);
                        up0.w += qwg_aq_slice_dot<BITS>(up_p + st3, byteInGroup, xlo0, xhi0, sumX);
                    }
                }
                gate0 += simd_shuffle_down(gate0, 16); up0 += simd_shuffle_down(up0, 16);
                gate0 += simd_shuffle_down(gate0, 8);  up0 += simd_shuffle_down(up0, 8);
                gate0 += simd_shuffle_down(gate0, 4);  up0 += simd_shuffle_down(up0, 4);
                gate0 += simd_shuffle_down(gate0, 2);  up0 += simd_shuffle_down(up0, 2);
                gate0 += simd_shuffle_down(gate0, 1);  up0 += simd_shuffle_down(up0, 1);
                if (chunkM == 2u) {
                    gate1 += simd_shuffle_down(gate1, 16); up1 += simd_shuffle_down(up1, 16);
                    gate1 += simd_shuffle_down(gate1, 8);  up1 += simd_shuffle_down(up1, 8);
                    gate1 += simd_shuffle_down(gate1, 4);  up1 += simd_shuffle_down(up1, 4);
                    gate1 += simd_shuffle_down(gate1, 2);  up1 += simd_shuffle_down(up1, 2);
                    gate1 += simd_shuffle_down(gate1, 1);  up1 += simd_shuffle_down(up1, 1);
                }
                if (lane == 0u) {
                    const uint c = sgi * 4u;
                    #pragma unroll
                    for (uint r = 0u; r < 4u; ++r) {
                        tgAct[mBase * 32u + c + r] = half(qwg_swiglu_mul(gate0[r], up0[r]));
                    }
                    if (chunkM == 2u) {
                        #pragma unroll
                        for (uint r = 0u; r < 4u; ++r) {
                            tgAct[(mBase + 1u) * 32u + c + r] = half(qwg_swiglu_mul(gate1[r], up1[r]));
                        }
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi < mRows) {
        const half val = (rBase + lane < I) ? tgAct[sgi * 32u + lane] : half(0.0h);
        const half rot = fuseFwht ? simd_fwht32(val, lane) : val;
        if (rBase + lane < I) h16[(size_t)sgi * I + rBase + lane] = rot;
    }
}

/// One row's dot: the lane's 32-column block's activations against the
/// row's weights, reduced over the simdgroup.
template <int BITS, int GROUP>
static inline float qwg_aq_silu_row1(device const char* blocks,
                                     device const half* x,
                                     uint row, uint K, uint lane) {
    const uint nBlocks = K >> 5u;
    const uint groupBytes = GROUP * BITS / 8 + 4u;
    const uint rowBytes = (K / GROUP) * groupBytes;
    device const char* rowBase = blocks + (size_t)row * rowBytes;
    float acc = 0.0f;
    for (uint g = lane; g < nBlocks; g += 32u) {
        const uint col = g << 5u;
        device const half* xg = x + col;
        half4 lo[4], hi[4];
        #pragma unroll
        for (uint w = 0; w < 4; ++w) {
            qwg_load_half8(xg + w * 8u, lo[w], hi[w]);
        }
        const uint groupIndex = col / GROUP;
        const uint byteInGroup = (col % GROUP) * BITS / 8u;
        acc += qwg_aq_block_dot<BITS, GROUP>(rowBase, groupIndex, byteInGroup, lo, hi);
    }
    acc += simd_shuffle_down(acc, 16);
    acc += simd_shuffle_down(acc, 8);
    acc += simd_shuffle_down(acc, 4);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 1);
    return acc;
}

/// One row a side: the gate row and the up row, the lane's block's
/// activations shared by both.
template <int BITS, int GROUP>
static inline float2 qwg_aq_silu_pair_row1(device const char* blocks,
                                           device const half* x,
                                           uint row, uint I, uint K, uint lane) {
#pragma clang fp contract(off) reassociate(off)
    const uint nBlocks = K >> 5u;
    const uint groupBytes = GROUP * BITS / 8 + 4u;
    const uint rowBytes = (K / GROUP) * groupBytes;
    device const char* gRow = blocks + (size_t)row * rowBytes;
    device const char* uRow = blocks + (size_t)(I + row) * rowBytes;
    float gAcc = 0.0f;
    float uAcc = 0.0f;
    for (uint g = lane; g < nBlocks; g += 32u) {
        const uint col = g << 5u;
        half4 xlo[4], xhi[4];
        const float sumX = qwg_aq_load_prescaled32<BITS>(x + col, xlo, xhi);
        const size_t groupOff = size_t(col / GROUP) * groupBytes;
        const uint byteInGroup = (col % GROUP) * BITS / 8u;
        gAcc += qwg_aq_slice_dot<BITS>(gRow + groupOff, byteInGroup, xlo, xhi, sumX);
        uAcc += qwg_aq_slice_dot<BITS>(uRow + groupOff, byteInGroup, xlo, xhi, sumX);
    }
    gAcc += simd_shuffle_down(gAcc, 16);
    gAcc += simd_shuffle_down(gAcc, 8);
    gAcc += simd_shuffle_down(gAcc, 4);
    gAcc += simd_shuffle_down(gAcc, 2);
    gAcc += simd_shuffle_down(gAcc, 1);
    uAcc += simd_shuffle_down(uAcc, 16);
    uAcc += simd_shuffle_down(uAcc, 8);
    uAcc += simd_shuffle_down(uAcc, 4);
    uAcc += simd_shuffle_down(uAcc, 2);
    uAcc += simd_shuffle_down(uAcc, 1);
    return float2(gAcc, uAcc);
}

#define QW_AQ_SILU_PAIR(BITS, GROUP, NAME)                                   \
    kernel void NAME(device const char* blocks [[buffer(0)]],                 \
                     device const half* x         [[buffer(1)]],             \
                     constant uint& N             [[buffer(4)]],             \
                     constant uint& K             [[buffer(5)]],             \
                     device half* h16             [[buffer(8)]],             \
                     uint tg [[threadgroup_position_in_grid]],                \
                     uint ti [[thread_index_in_threadgroup]],                 \
                     uint tptg [[threads_per_threadgroup]]) {                 \
        if ((N & 0x40000000u) != 0u) {                                       \
            const bool fuseFwht = (N & 0x80000000u) != 0u;                   \
            const uint mRows = (N >> 24u) & 0x3Fu;                           \
            if (!QW_AQ_SINGLE_ROW && mRows >= 2u) {                          \
                threadgroup half tgActM[8 * 32];                             \
                const uint realN = N & 0x00FFFFFFu;                          \
                const uint I = realN >> 1u;                                  \
                qwg_aq_silu_pair_rows4_m<BITS, GROUP>(                       \
                    blocks, x, h16, tgActM, I, K, mRows, fuseFwht,           \
                    tg, ti >> 5u, ti & 31u);                                 \
                return;                                                      \
            }                                                                \
            threadgroup half tgAct[32];                                      \
            const uint realN = N & 0x3FFFFFFFu;                              \
            const uint I = realN >> 1u;                                      \
            const uint rBase = tg * 32u;                                      \
            const uint sgi = ti >> 5u;                                        \
            const uint lane = ti & 31u;                                      \
            for (uint p = 0u; p < 2u; p++) {                                 \
                const uint r0 = rBase + sgi * 4u + p * 2u;                   \
                if (r0 < I) {                                                \
                    const float4 acc = qwg_aq_silu_pair_rows2<BITS, GROUP>(  \
                        blocks, x, r0, I, K, lane);                          \
                    if (lane == 0u) {                                        \
                        const uint c = sgi * 4u + p * 2u;                    \
                        tgAct[c + 0u] = half(qwg_swiglu_mul(acc.x, acc.z));  \
                        tgAct[c + 1u] = half(qwg_swiglu_mul(acc.y, acc.w));  \
                    }                                                        \
                }                                                            \
            }                                                                \
            threadgroup_barrier(mem_flags::mem_threadgroup);                 \
            if (sgi == 0u) {                                                 \
                const half val = (rBase + lane < I) ? tgAct[lane] : half(0.0h); \
                const half rot = fuseFwht ? simd_fwht32(val, lane) : val;    \
                if (rBase + lane < I) h16[rBase + lane] = rot;               \
            }                                                                \
            return;                                                          \
        }                                                                    \
        if ((N & 0x80000000u) != 0u) {                                       \
            const uint realN = N & 0x7FFFFFFFu;                              \
            const uint I = realN >> 1u;                                      \
            const uint pairs_per_tg = max(1u, tptg >> 5u);                   \
            const uint sgi = ti >> 5u;                                        \
            const uint lane = ti & 31u;                                      \
            const uint row = tg * pairs_per_tg + sgi;                        \
            if (row < I) {                                                   \
                const float2 acc = qwg_aq_silu_pair_row1<BITS, GROUP>(       \
                    blocks, x, row, I, K, lane);                              \
                if (lane == 0u) {                                            \
                    h16[row] = half(qwg_swiglu_mul(acc.x, acc.y));           \
                }                                                            \
            }                                                                \
            return;                                                          \
        }                                                                    \
        threadgroup float part[16];                                          \
        const uint realN = N & 0x3FFFFFFFu;                                  \
        const uint I = realN >> 1u;                                          \
        const uint pairs_per_tg = max(1u, tptg >> 6u);                       \
        const uint pair_id = ti >> 6u;                                       \
        const uint sub = (ti >> 5u) & 1u;                                    \
        const uint lane = ti & 31u;                                          \
        const uint row = tg * pairs_per_tg + pair_id;                        \
        if (row < I) {                                                       \
            const uint outRow = (sub == 0u) ? row : row + I;                  \
            const float v = qwg_aq_silu_row1<BITS, GROUP>(blocks, x, outRow,  \
                                                          K, lane);           \
            if (lane == 0u) {                                                \
                part[pair_id * 2u + sub] = v;                                \
            }                                                                \
        }                                                                    \
        threadgroup_barrier(mem_flags::mem_threadgroup);                     \
        if (sub == 0u && lane == 0u && row < I) {                             \
            const float gate = part[pair_id * 2u], up = part[pair_id * 2u + 1u]; \
            h16[row] = half(qwg_swiglu_mul(gate, up));                       \
        }                                                                    \
    }

QW_AQ_SILU_PAIR(2, 32, qwg_gemv_aq2_g32_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(2, 64, qwg_gemv_aq2_g64_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(2, 128, qwg_gemv_aq2_g128_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(2, 256, qwg_gemv_aq2_g256_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(3, 32, qwg_gemv_aq3_g32_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(3, 64, qwg_gemv_aq3_g64_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(3, 128, qwg_gemv_aq3_g128_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(3, 256, qwg_gemv_aq3_g256_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(4, 32, qwg_gemv_aq4_g32_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(4, 64, qwg_gemv_aq4_g64_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(4, 128, qwg_gemv_aq4_g128_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(4, 256, qwg_gemv_aq4_g256_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(6, 32, qwg_gemv_aq6_g32_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(6, 64, qwg_gemv_aq6_g64_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(6, 128, qwg_gemv_aq6_g128_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(6, 256, qwg_gemv_aq6_g256_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(8, 32, qwg_gemv_aq8_g32_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(8, 64, qwg_gemv_aq8_g64_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(8, 128, qwg_gemv_aq8_g128_silu_pair_dx_h16)
QW_AQ_SILU_PAIR(8, 256, qwg_gemv_aq8_g256_silu_pair_dx_h16)
