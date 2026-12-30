// qwgemm_moe_shvq4_f32.metal — Routed MoE f32 gate/up and down+shared-combine
// kernels for SHVQ4_G{32,64,128,256} with direct 32 KiB half4 constant LUT (Law 27).
#define QW_SHVQ_ROUTED_DIRECT_LUT 1
#include <metal_stdlib>
#include <metal_simdgroup>
#include "qw_quant_traits_shvq.metalh"
#include "qw_moe_f32_common.metalh"
using namespace metal;

#define QW_SHVQ4_MOE_F32_KERNELS(GROUP)                                                \
    kernel void qwg_moe_gateup_shvq4_g##GROUP##_f32_r1(                                \
        device const char*  w     [[buffer(0)]],                                       \
        device const float* x     [[buffer(1)]],                                       \
        device const int*   ids   [[buffer(2)]],                                       \
        device float*       out   [[buffer(3)]],                                       \
        constant uint&      N     [[buffer(4)]],                                       \
        constant uint&      K     [[buffer(5)]],                                       \
        constant uint&      E     [[buffer(6)]],                                       \
        device const char*  coldW    [[buffer(7)]],                                    \
        constant float2&    softcaps [[buffer(8), function_constant(QW_FC_HAS_SOFTCAP)]], \
        uint3 tg   [[threadgroup_position_in_grid]],                                   \
        uint  tid  [[thread_index_in_threadgroup]],                                    \
        uint  sgi  [[simdgroup_index_in_threadgroup]],                                 \
        uint  lane [[thread_index_in_simdgroup]]) {                                    \
        threadgroup union {                                                            \
            ShvqTgLut<4> lut;                                                          \
            float act[128];                                                            \
        } tgMem;                                                                       \
        const QWMoEGateUpF32Params p = { N, K, E };                                    \
        qwg_moe_gateup_f32_r1_body<QWQuantSHVQ<4, GROUP>>(                             \
            w, x, ids, out, p, coldW, QW_HAS_SOFTCAP ? softcaps : float2(0.0f), tg, tid, sgi, lane, tgMem.act, tgMem.lut); \
    }                                                                                  \
    kernel void qwg_moe_down_shared_combine_shvq4_g##GROUP##_f32(                      \
        device const char*  wBytes     [[buffer(0)]],                                  \
        device const float* x          [[buffer(1)]],                                  \
        device const float* w          [[buffer(2)]],                                  \
        device const float* shared     [[buffer(3)]],                                  \
        device const float* gate       [[buffer(4)]],                                  \
        device float*       out        [[buffer(5)]],                                  \
        constant uint&      N          [[buffer(6)]],                                  \
        constant uint&      K          [[buffer(7)]],                                  \
        constant uint&      E          [[buffer(8)]],                                  \
        device const int*   ids        [[buffer(9)]],                                  \
        device half*        out16      [[buffer(10)]],                                 \
        constant uint&      hasOut16   [[buffer(11)]],                                 \
        device const char*  coldWBytes [[buffer(12)]],                                 \
        uint2 tg   [[threadgroup_position_in_grid]],                                   \
        uint  tid  [[thread_index_in_threadgroup]],                                    \
        uint  sgi  [[simdgroup_index_in_threadgroup]],                                 \
        uint  lane [[thread_index_in_simdgroup]]) {                                    \
        threadgroup ShvqTgLut<4> tgLut;                                                \
        const QWMoEDownF32Params p = { N, K, E, hasOut16 };                            \
        qwg_moe_down_shared_combine_f32_body<QWQuantSHVQ<4, GROUP>>(                   \
            wBytes, x, w, shared, gate, out, p, ids, out16, coldWBytes,                \
            tg, tid, sgi, lane, tgLut);                                                \
    }

QW_SHVQ4_MOE_F32_KERNELS(32)
QW_SHVQ4_MOE_F32_KERNELS(64)
QW_SHVQ4_MOE_F32_KERNELS(128)
QW_SHVQ4_MOE_F32_KERNELS(256)
