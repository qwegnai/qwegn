// qwgemm_shvq_mlp_gdn.metal — SwiGLU gate/up GEMV and GDN in-projection
// decode twins for SHVQ{1,15,2,3,4}_G{32,64,128,256}.

#include <metal_stdlib>
#include <metal_simdgroup>
#define QW_SHVQ_ROUTED_DIRECT_LUT 1
#include "qw_dequant_shvq_23.metalh"
#include "include/qw_geometry_constants.metalh"
using namespace metal;

struct QWSHVQSiluPair {
    float4 gate;
    float4 up;
};

template <int BITS>
static inline float qwg_shvq_slice_dot1_h16_stream_tg(device const char* gp, uint byteInGroup,
                                                      device const half* xg,
                                                      threadgroup const ShvqTgLut<BITS> &tgLut) {
    const float sc = qwg_shvq_eff_scale<BITS>(gp);
    device const uchar* p = (device const uchar*)(gp + 2u + byteInGroup);
    float dm = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint w = 0u; w < 4u; ++w) {
        half4 xlo, xhi;
        qwg_load_half8(xg + w * 8u, xlo, xhi);
        float4 fLo, fHi;
        bool neg = false;
        if constexpr (BITS == 15) {
            neg = qwg_shvq15_oct_f4(qwg_shvq15_u12(p, w), fLo, fHi);
        } else {
            half4 uLo, uHi;
            qwg_shvq_unpack_oct8_tg<BITS>(p, w, tgLut, uLo, uHi);
            fLo = float4(uLo); fHi = float4(uHi);
        }
        const float d = dot(fLo, float4(xlo)) + dot(fHi, float4(xhi));
        dm += neg ? -d : d;
    }
    return dm * sc;
}

template <int BITS>
static inline float2 qwg_shvq_slice_dot2_h16_stream_tg(device const char* gp, uint byteInGroup,
                                                       device const half* xg0, device const half* xg1,
                                                       threadgroup const ShvqTgLut<BITS> &tgLut) {
    const float sc = qwg_shvq_eff_scale<BITS>(gp);
    device const uchar* p = (device const uchar*)(gp + 2u + byteInGroup);
    uint u15[4];
    if constexpr (BITS == 15) qwg_shvq15_slice_u12x4(p, u15);
    float2 dm = float2(0.0f);
    #pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        half4 xlo0, xhi0, xlo1, xhi1;
        qwg_load_half8(xg0 + w * 8u, xlo0, xhi0);
        qwg_load_half8(xg1 + w * 8u, xlo1, xhi1);
        float4 fLo, fHi;
        bool neg = false;
        if constexpr (BITS == 15) {
            neg = qwg_shvq15_oct_f4(u15[w], fLo, fHi);
        } else {
            half4 uLo, uHi;
            qwg_shvq_unpack_oct8_tg<BITS>(p, w, tgLut, uLo, uHi);
            fLo = float4(uLo); fHi = float4(uHi);
        }
        const float d0 = dot(fLo, float4(xlo0)) + dot(fHi, float4(xhi0));
        const float d1 = dot(fLo, float4(xlo1)) + dot(fHi, float4(xhi1));
        dm.x += neg ? -d0 : d0;
        dm.y += neg ? -d1 : d1;
    }
    return dm * sc;
}

template <int BITS, int GROUP>
static inline QWSHVQSiluPair qwg_shvq_silu_pair_rows4(device const char* blocks,
                                                      device const half* x,
                                                      uint r0, uint I, uint K, uint lane,
                                                      threadgroup const ShvqTgLut<BITS> &tgLut) {
    const uint nBlocks = K >> 5u;
    constexpr uint groupBytes = qwg_shvq_group_bytes(BITS, GROUP);
    const uint rowBytes = (K / uint(GROUP)) * groupBytes;
    device const char* g0 = blocks + (size_t)r0 * rowBytes;
    device const char* u0 = blocks + (size_t)(I + r0) * rowBytes;
    const uint st1 = (r0 + 1u < I) ? rowBytes : 0u;
    const uint st2 = (r0 + 2u < I) ? 2u * rowBytes : 0u;
    const uint st3 = (r0 + 3u < I) ? 3u * rowBytes : 0u;
    QWSHVQSiluPair acc = { float4(0.0f), float4(0.0f) };
    for (uint g = lane; g < nBlocks; g += 32u) {
        const uint col = g << 5u;
        const size_t groupOff = size_t(col / uint(GROUP)) * groupBytes;
        const uint byteInGroup = qwg_shvq_byte_in_group<BITS, GROUP>(col);
        device const char* gp = g0 + groupOff;
        device const char* up = u0 + groupOff;
#if __METAL_VERSION__ < 400
        if (QW_LOW_GPR || BITS == 4) {
#else
        if (QW_LOW_GPR && BITS != 4) {
#endif
            #pragma clang loop unroll(disable)
            for (uint idx = 0u; idx < 8u; ++idx) {
                const uint r = idx & 3u;
                const size_t step = (r0 + r < I) ? (size_t)r * rowBytes : 0u;
                device const char* p = ((idx < 4u) ? g0 : u0) + step + groupOff;
                const float d = qwg_shvq_slice_dot1_h16_stream_tg<BITS>(p, byteInGroup, x + col, tgLut);
                if (idx == 0u)      acc.gate.x += d;
                else if (idx == 1u) acc.gate.y += d;
                else if (idx == 2u) acc.gate.z += d;
                else if (idx == 3u) acc.gate.w += d;
                else if (idx == 4u) acc.up.x += d;
                else if (idx == 5u) acc.up.y += d;
                else if (idx == 6u) acc.up.z += d;
                else                acc.up.w += d;
            }
            continue;
        }
        if constexpr (BITS == 15) {
            const uint steps[4] = { 0u, st1, st2, st3 };
            float4 dmG = float4(0.0f), dmU = float4(0.0f);
            float scG[4], scU[4];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                scG[r] = qwg_shvq_eff_scale<15>(gp + steps[r]);
                scU[r] = qwg_shvq_eff_scale<15>(up + steps[r]);
            }
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                half4 xlo, xhi;
                qwg_load_half8(x + col + w * 8u, xlo, xhi);
                const float4 fxLo = float4(xlo), fxHi = float4(xhi);
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    float4 fLo, fHi;
                    const uint u12 = qwg_shvq15_u12((device const uchar*)(gp + steps[r] + 2u + byteInGroup), w);
                    const bool neg = qwg_shvq15_oct_f4(u12, fLo, fHi);
                    const float d = dot(fLo, fxLo) + dot(fHi, fxHi);
                    dmG[r] += neg ? -d : d;
                }
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    float4 fLo, fHi;
                    const uint u12 = qwg_shvq15_u12((device const uchar*)(up + steps[r] + 2u + byteInGroup), w);
                    const bool neg = qwg_shvq15_oct_f4(u12, fLo, fHi);
                    const float d = dot(fLo, fxLo) + dot(fHi, fxHi);
                    dmU[r] += neg ? -d : d;
                }
            }
            acc.gate += dmG * float4(scG[0], scG[1], scG[2], scG[3]);
            acc.up += dmU * float4(scU[0], scU[1], scU[2], scU[3]);
        } else {
            half4 xlo[4], xhi[4];
            qwg_shvq_load_half32(x + col, xlo, xhi);
            acc.gate.x += qwg_shvq_slice_dot_tg<BITS>(gp, byteInGroup, xlo, xhi, tgLut);
            acc.gate.y += qwg_shvq_slice_dot_tg<BITS>(gp + st1, byteInGroup, xlo, xhi, tgLut);
            acc.gate.z += qwg_shvq_slice_dot_tg<BITS>(gp + st2, byteInGroup, xlo, xhi, tgLut);
            acc.gate.w += qwg_shvq_slice_dot_tg<BITS>(gp + st3, byteInGroup, xlo, xhi, tgLut);
            acc.up.x += qwg_shvq_slice_dot_tg<BITS>(up, byteInGroup, xlo, xhi, tgLut);
            acc.up.y += qwg_shvq_slice_dot_tg<BITS>(up + st1, byteInGroup, xlo, xhi, tgLut);
            acc.up.z += qwg_shvq_slice_dot_tg<BITS>(up + st2, byteInGroup, xlo, xhi, tgLut);
            acc.up.w += qwg_shvq_slice_dot_tg<BITS>(up + st3, byteInGroup, xlo, xhi, tgLut);
        }
    }
    acc.gate += simd_shuffle_down(acc.gate, 16);
    acc.gate += simd_shuffle_down(acc.gate, 8);
    acc.gate += simd_shuffle_down(acc.gate, 4);
    acc.gate += simd_shuffle_down(acc.gate, 2);
    acc.gate += simd_shuffle_down(acc.gate, 1);
    acc.up += simd_shuffle_down(acc.up, 16);
    acc.up += simd_shuffle_down(acc.up, 8);
    acc.up += simd_shuffle_down(acc.up, 4);
    acc.up += simd_shuffle_down(acc.up, 2);
    acc.up += simd_shuffle_down(acc.up, 1);
    return acc;
}

template <int BITS, int GROUP>
static inline void qwg_shvq_silu_pair_rows4_m(device const char* blocks,
                                              device const half* x,
                                              device half* h16,
                                              threadgroup half* tgAct,
                                              uint I, uint K, uint mRows,
                                              bool fuseFwht,
                                              uint tg, uint sgi, uint lane,
                                              threadgroup const ShvqTgLut<BITS> &tgLut) {
    const uint rBase = tg * 32u;
    const uint r0 = rBase + sgi * 4u;
    if (r0 < I) {
        const uint nBlocks = K >> 5u;
        constexpr uint groupBytes = qwg_shvq_group_bytes(BITS, GROUP);
        const uint rowBytes = (K / uint(GROUP)) * groupBytes;
        device const char* g0 = blocks + (size_t)r0 * rowBytes;
        device const char* u0 = blocks + (size_t)(I + r0) * rowBytes;
        const uint st1 = (r0 + 1u < I) ? rowBytes : 0u;
        const uint st2 = (r0 + 2u < I) ? 2u * rowBytes : 0u;
        const uint st3 = (r0 + 3u < I) ? 3u * rowBytes : 0u;
        const uint mLim = min(mRows, 4u);
        #pragma clang loop unroll(disable)
        for (uint mBase = 0u; mBase < mLim; mBase += 2u) {
            const uint chunkM = min(2u, mLim - mBase);
            float4 gate0 = float4(0.0f), gate1 = float4(0.0f);
            float4 up0 = float4(0.0f), up1 = float4(0.0f);
            for (uint g = lane; g < nBlocks; g += 32u) {
                const uint col = g << 5u;
                const size_t groupOff = size_t(col / uint(GROUP)) * groupBytes;
                const uint byteInGroup = qwg_shvq_byte_in_group<BITS, GROUP>(col);
                device const char* gp = g0 + groupOff;
                device const char* up_p = u0 + groupOff;
                if (chunkM == 2u) {
                    #pragma clang loop unroll(disable)
                    for (uint idx = 0u; idx < 8u; ++idx) {
                        const uint r = idx & 3u;
                        const uint step = (r == 0u) ? 0u : ((r == 1u) ? st1 : ((r == 2u) ? st2 : st3));
                        device const char* p = ((idx < 4u) ? gp : up_p) + step;
                        const float2 d = qwg_shvq_slice_dot2_h16_stream_tg<BITS>(
                            p, byteInGroup, x + (size_t)mBase * K + col, x + (size_t)(mBase + 1u) * K + col, tgLut);
                        if (idx == 0u)      { gate0.x += d.x; gate1.x += d.y; }
                        else if (idx == 1u) { gate0.y += d.x; gate1.y += d.y; }
                        else if (idx == 2u) { gate0.z += d.x; gate1.z += d.y; }
                        else if (idx == 3u) { gate0.w += d.x; gate1.w += d.y; }
                        else if (idx == 4u) { up0.x += d.x;   up1.x += d.y; }
                        else if (idx == 5u) { up0.y += d.x;   up1.y += d.y; }
                        else if (idx == 6u) { up0.z += d.x;   up1.z += d.y; }
                        else                { up0.w += d.x;   up1.w += d.y; }
                    }
                } else {
                    #pragma clang loop unroll(disable)
                    for (uint idx = 0u; idx < 8u; ++idx) {
                        const uint r = idx & 3u;
                        const uint step = (r == 0u) ? 0u : ((r == 1u) ? st1 : ((r == 2u) ? st2 : st3));
                        device const char* p = ((idx < 4u) ? gp : up_p) + step;
                        const float d = qwg_shvq_slice_dot1_h16_stream_tg<BITS>(
                            p, byteInGroup, x + (size_t)mBase * K + col, tgLut);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi < min(mRows, 4u)) {
        const half val = (rBase + lane < I) ? tgAct[sgi * 32u + lane] : half(0.0h);
        const half rot = fuseFwht ? simd_fwht32(val, lane) : val;
        if (rBase + lane < I) h16[(size_t)sgi * I + rBase + lane] = rot;
    }
}

template <int BITS, int GROUP>
static inline float2 qwg_shvq_silu_pair_row1(device const char* blocks,
                                             device const half* x,
                                             uint row, uint I, uint K, uint lane,
                                             threadgroup const ShvqTgLut<BITS> &tgLut) {
    const uint nBlocks = K >> 5u;
    constexpr uint groupBytes = qwg_shvq_group_bytes(BITS, GROUP);
    const uint rowBytes = (K / uint(GROUP)) * groupBytes;
    device const char* gRow = blocks + (size_t)row * rowBytes;
    device const char* uRow = blocks + (size_t)(I + row) * rowBytes;
    float gAcc = 0.0f, uAcc = 0.0f;
    for (uint g = lane; g < nBlocks; g += 32u) {
        const uint col = g << 5u;
        half4 xlo[4], xhi[4];
        qwg_shvq_load_half32(x + col, xlo, xhi);
        const size_t groupOff = size_t(col / uint(GROUP)) * groupBytes;
        const uint byteInGroup = qwg_shvq_byte_in_group<BITS, GROUP>(col);
        gAcc += qwg_shvq_slice_dot_tg<BITS>(gRow + groupOff, byteInGroup, xlo, xhi, tgLut);
        uAcc += qwg_shvq_slice_dot_tg<BITS>(uRow + groupOff, byteInGroup, xlo, xhi, tgLut);
    }
    gAcc += simd_shuffle_down(gAcc, 16); uAcc += simd_shuffle_down(uAcc, 16);
    gAcc += simd_shuffle_down(gAcc, 8);  uAcc += simd_shuffle_down(uAcc, 8);
    gAcc += simd_shuffle_down(gAcc, 4);  uAcc += simd_shuffle_down(uAcc, 4);
    gAcc += simd_shuffle_down(gAcc, 2);  uAcc += simd_shuffle_down(gAcc, 2);
    gAcc += simd_shuffle_down(gAcc, 1);  uAcc += simd_shuffle_down(gAcc, 1);
    return float2(gAcc, uAcc);
}

static inline void qwg_shvq_gdn_store_row(uint row, float vx, device half* y16,
                                          device float* y32, device const float* aLog,
                                          device const float* dtBias, device float* betas,
                                          device float* glog) {
    const uint aRow0 = QW_GDN_QKV_CH + QW_GDN_Z_CH;
    const uint bRow0 = aRow0 + QW_GDN_V_HEADS;
    const uint totalN = bRow0 + QW_GDN_V_HEADS;
    if (row < aRow0) {
        y16[row] = half(vx);
    } else if (row < bRow0) {
        const uint h = row - aRow0;
        const float spIn = vx + dtBias[h];
        const float sp = (spIn > 20.0f) ? spIn : log(1.0f + exp(spIn));
        glog[h] = -exp(aLog[h]) * sp;
        if (y32) y32[row] = vx;
        y16[row] = half(vx);
    } else if (row < totalN) {
        const uint h = row - bRow0;
        betas[h] = 1.0f / (1.0f + exp(-vx));
        if (y32) y32[row] = vx;
        y16[row] = half(vx);
    }
}

template <int BITS, int GROUP>
static inline void qwg_gemv_shvq_gdn_rows4_m_body(device const char* blocks,
                                                  device const half* x,
                                                  uint realN,
                                                  constant uint& K,
                                                  device half* y16,
                                                  device const float* aLog,
                                                  device const float* dtBias,
                                                  device float* controls,
                                                  uint mRows,
                                                  uint tg,
                                                  uint ti,
                                                  uint tptg,
                                                  threadgroup const ShvqTgLut<BITS> &tgLut) {
    const uint simdPerTG = max(1u, tptg >> 5u);
    const uint simdId = ti >> 5u;
    const uint lane = ti & 31u;
    const uint realK = K & 0xFFFFu;
    const uint tgEff = tg + (K >> 16u);
    const uint row0 = (tgEff * simdPerTG + simdId) * 4u;
    if (row0 >= realN) return;
    const uint ctrlStride = 2u * QW_GDN_V_HEADS;
    if (mRows <= 4u) {
        float4 acc4[4];
        qwg_gemv_shvq_rows4_m_acc<BITS, GROUP, 4u>(blocks, x, row0, realN, realK, mRows, lane, tgLut, acc4);
        if (lane == 0u) {
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                if (m < mRows) {
                    device half* ym = y16 + (size_t)m * realN;
                    device float* bm = controls + (size_t)m * ctrlStride;
                    device float* gm = bm + QW_GDN_V_HEADS;
                    #pragma unroll
                    for (uint r = 0u; r < 4u; ++r) {
                        if (row0 + r < realN) {
                            qwg_shvq_gdn_store_row(row0 + r, acc4[m][r], ym, nullptr, aLog, dtBias, bm, gm);
                        }
                    }
                }
            }
        }
        return;
    }
    float4 acc[8];
    qwg_gemv_shvq_rows4_m_acc<BITS, GROUP, 8u>(blocks, x, row0, realN, realK, mRows, lane, tgLut, acc);
    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0u; m < 8u; ++m) {
            if (m < mRows) {
                device half* ym = y16 + (size_t)m * realN;
                device float* bm = controls + (size_t)m * ctrlStride;
                device float* gm = bm + QW_GDN_V_HEADS;
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    if (row0 + r < realN) {
                        qwg_shvq_gdn_store_row(row0 + r, acc[m][r], ym, nullptr, aLog, dtBias, bm, gm);
                    }
                }
            }
        }
    }
}

#define QW_SHVQ_MLP_GDN_KERNELS(BITS, GROUP)                                           \
    kernel void qwg_gemv_shvq##BITS##_g##GROUP##_silu_pair_dx_h16(                     \
        device const char* blocks [[buffer(0)]],                                       \
        device const half* x      [[buffer(1)]],                                       \
        constant uint&     N      [[buffer(4)]],                                       \
        constant uint&     K      [[buffer(5)]],                                       \
        device half*       h16    [[buffer(8)]],                                       \
        uint tg   [[threadgroup_position_in_grid]],                                    \
        uint ti   [[thread_index_in_threadgroup]],                                     \
        uint tptg [[threads_per_threadgroup]]) {                                       \
        threadgroup ShvqTgLut<BITS> tgLut;                                             \
        if constexpr (QW_SHVQ_HAS_TG(BITS)) {                                                     \
            tgLut.load(ti, tptg);                                                      \
            threadgroup_barrier(mem_flags::mem_threadgroup);                           \
        }                                                                              \
        if ((N & 0x40000000u) != 0u) {                                                 \
            const bool fuseFwht = (N & 0x80000000u) != 0u;                             \
            const uint mRows = (N >> 24u) & 0x3Fu;                                     \
            if (!QW_AQ_SINGLE_ROW && mRows >= 2u) {                                    \
                threadgroup half tgActM[4 * 32];                                       \
                const uint realN = N & 0x00FFFFFFu;                                    \
                qwg_shvq_silu_pair_rows4_m<BITS, GROUP>(                               \
                    blocks, x, h16, tgActM, realN >> 1u, K, mRows, fuseFwht,           \
                    tg, ti >> 5u, ti & 31u, tgLut);                                    \
                return;                                                                \
            }                                                                          \
            threadgroup half tgAct[32];                                                \
            const uint I = (N & 0x3FFFFFFFu) >> 1u;                                    \
            const uint rBase = tg * 32u;                                               \
            const uint sgi = ti >> 5u;                                                 \
            const uint lane = ti & 31u;                                                \
            const uint r0 = rBase + sgi * 4u;                                          \
            if (r0 < I) {                                                              \
                const QWSHVQSiluPair acc = qwg_shvq_silu_pair_rows4<BITS, GROUP>(      \
                    blocks, x, r0, I, K, lane, tgLut);                                 \
                if (lane == 0u) {                                                      \
                    const uint c = sgi * 4u;                                           \
                    tgAct[c + 0u] = half(qwg_swiglu_mul(acc.gate.x, acc.up.x));        \
                    tgAct[c + 1u] = half(qwg_swiglu_mul(acc.gate.y, acc.up.y));        \
                    tgAct[c + 2u] = half(qwg_swiglu_mul(acc.gate.z, acc.up.z));        \
                    tgAct[c + 3u] = half(qwg_swiglu_mul(acc.gate.w, acc.up.w));        \
                }                                                                      \
            }                                                                          \
            threadgroup_barrier(mem_flags::mem_threadgroup);                           \
            if (sgi == 0u) {                                                           \
                const half val = (rBase + lane < I) ? tgAct[lane] : half(0.0h);        \
                const half rot = fuseFwht ? simd_fwht32(val, lane) : val;              \
                if (rBase + lane < I) h16[rBase + lane] = rot;                         \
            }                                                                          \
            return;                                                                    \
        }                                                                              \
        if ((N & 0x80000000u) != 0u) {                                                 \
            const uint I = (N & 0x7FFFFFFFu) >> 1u;                                    \
            const uint row = tg * max(1u, tptg >> 5u) + (ti >> 5u);                    \
            const uint lane = ti & 31u;                                                \
            if (row < I) {                                                             \
                const float2 acc = qwg_shvq_silu_pair_row1<BITS, GROUP>(               \
                    blocks, x, row, I, K, lane, tgLut);                                \
                if (lane == 0u) h16[row] = half(qwg_swiglu_mul(acc.x, acc.y));         \
            }                                                                          \
            return;                                                                    \
        }                                                                              \
        threadgroup float part[16];                                                    \
        const uint I = (N & 0x3FFFFFFFu) >> 1u;                                        \
        const uint pairId = ti >> 6u;                                                  \
        const uint sub = (ti >> 5u) & 1u;                                              \
        const uint lane = ti & 31u;                                                    \
        const uint row = tg * max(1u, tptg >> 6u) + pairId;                            \
        if (row < I) {                                                                 \
            const uint outRow = (sub == 0u) ? row : (row + I);                         \
            const float v = qwg_gemv_shvq_rowsN_tg<BITS, GROUP, 1u>(                   \
                blocks, x, outRow, outRow + 1u, K, lane, tgLut).x;                     \
            if (lane == 0u) part[pairId * 2u + sub] = v;                               \
        }                                                                              \
        threadgroup_barrier(mem_flags::mem_threadgroup);                               \
        if (sub == 0u && lane == 0u && row < I) {                                      \
            h16[row] = half(qwg_swiglu_mul(part[pairId * 2u], part[pairId * 2u + 1u])); \
        }                                                                              \
    }                                                                                  \
    kernel void qwg_gemv_shvq##BITS##_g##GROUP##_dx_h16_gdn_inproj_t4(                 \
        device const char*  blocks [[buffer(0)]],                                      \
        device const half*  x      [[buffer(1)]],                                      \
        device float*       y32    [[buffer(3)]],                                      \
        constant uint&      N      [[buffer(4)]],                                      \
        constant uint&      K      [[buffer(5)]],                                      \
        device half*        y16    [[buffer(8)]],                                      \
        device const float* aLog   [[buffer(9)]],                                      \
        device const float* dtBias [[buffer(10)]],                                     \
        device float*       betas  [[buffer(11)]],                                     \
        device float*       glog   [[buffer(12)]],                                     \
        uint tg   [[threadgroup_position_in_grid]],                                    \
        uint ti   [[thread_index_in_threadgroup]],                                     \
        uint tptg [[threads_per_threadgroup]]) {                                       \
        threadgroup ShvqTgLut<BITS> tgLut;                                             \
        if constexpr (QW_SHVQ_HAS_TG(BITS)) {                                                     \
            tgLut.load(ti, tptg);                                                      \
            threadgroup_barrier(mem_flags::mem_threadgroup);                           \
        }                                                                              \
        if ((N & 0x40000000u) != 0u) {                                                 \
            const uint mRows = (N >> 24u) & 0x3Fu;                                     \
            if (!QW_AQ_SINGLE_ROW && mRows >= 2u) {                                    \
                qwg_gemv_shvq_gdn_rows4_m_body<BITS, GROUP>(                           \
                    blocks, x, N & 0x00FFFFFFu, K, y16, aLog, dtBias, betas, mRows,    \
                    tg, ti, tptg, tgLut);                                              \
                return;                                                                \
            }                                                                          \
            const uint realN = N & 0x3FFFFFFFu;                                        \
            const uint row0 = (tg * max(1u, tptg >> 5u) + (ti >> 5u)) * 4u;            \
            const uint lane = ti & 31u;                                                \
            if (row0 >= realN) return;                                                 \
            const float4 acc = qwg_gemv_shvq_rowsN_tg<BITS, GROUP, 4u>(                \
                blocks, x, row0, realN, K, lane, tgLut);                               \
            if (lane == 0u) {                                                          \
                qwg_shvq_gdn_store_row(row0, acc.x, y16, y32, aLog, dtBias, betas, glog); \
                if (row0 + 1u < realN) qwg_shvq_gdn_store_row(row0 + 1u, acc.y, y16, y32, aLog, dtBias, betas, glog); \
                if (row0 + 2u < realN) qwg_shvq_gdn_store_row(row0 + 2u, acc.z, y16, y32, aLog, dtBias, betas, glog); \
                if (row0 + 3u < realN) qwg_shvq_gdn_store_row(row0 + 3u, acc.w, y16, y32, aLog, dtBias, betas, glog); \
            }                                                                          \
            return;                                                                    \
        } else if ((N & 0x80000000u) != 0u) {                                          \
            const uint realN = N & 0x7FFFFFFFu;                                        \
            const uint row0 = (tg * max(1u, tptg >> 5u) + (ti >> 5u)) * 2u;            \
            const uint lane = ti & 31u;                                                \
            if (row0 >= realN) return;                                                 \
            const float2 acc = qwg_gemv_shvq_rowsN_tg<BITS, GROUP, 2u>(                \
                blocks, x, row0, realN, K, lane, tgLut).xy;                            \
            if (lane == 0u) {                                                          \
                qwg_shvq_gdn_store_row(row0, acc.x, y16, y32, aLog, dtBias, betas, glog); \
                if (row0 + 1u < realN) qwg_shvq_gdn_store_row(row0 + 1u, acc.y, y16, y32, aLog, dtBias, betas, glog); \
            }                                                                          \
            return;                                                                    \
        }                                                                              \
        const uint row = tg * max(1u, tptg >> 5u) + (ti >> 5u);                        \
        const uint lane = ti & 31u;                                                    \
        if (row >= N) return;                                                          \
        const float vx = qwg_gemv_shvq_rowsN_tg<BITS, GROUP, 1u>(                      \
            blocks, x, row, N, K, lane, tgLut).x;                                      \
        if (lane == 0u) {                                                              \
            qwg_shvq_gdn_store_row(row, vx, y16, y32, aLog, dtBias, betas, glog);      \
        }                                                                              \
    }

QW_SHVQ_MLP_GDN_KERNELS(1, 32)
QW_SHVQ_MLP_GDN_KERNELS(1, 64)
QW_SHVQ_MLP_GDN_KERNELS(1, 128)
QW_SHVQ_MLP_GDN_KERNELS(1, 256)
QW_SHVQ_MLP_GDN_KERNELS(15, 32)
QW_SHVQ_MLP_GDN_KERNELS(15, 64)
QW_SHVQ_MLP_GDN_KERNELS(15, 128)
QW_SHVQ_MLP_GDN_KERNELS(15, 256)
QW_SHVQ_MLP_GDN_KERNELS(2, 32)
QW_SHVQ_MLP_GDN_KERNELS(2, 64)
QW_SHVQ_MLP_GDN_KERNELS(2, 128)
QW_SHVQ_MLP_GDN_KERNELS(2, 256)
QW_SHVQ_MLP_GDN_KERNELS(3, 32)
QW_SHVQ_MLP_GDN_KERNELS(3, 64)
QW_SHVQ_MLP_GDN_KERNELS(3, 128)
QW_SHVQ_MLP_GDN_KERNELS(3, 256)
QW_SHVQ_MLP_GDN_KERNELS(4, 32)
QW_SHVQ_MLP_GDN_KERNELS(4, 64)
QW_SHVQ_MLP_GDN_KERNELS(4, 128)
QW_SHVQ_MLP_GDN_KERNELS(4, 256)
