// qwgemm_shvq_swiglu_nax.metal — Paired-tile NAX gate_up + SwiGLU for SHVQ{1,15,2,3,4}_G{32,64,128,256}.
#if !defined(QW_DISABLE_NAX)
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "Metal 4 NAX kernels require -mmacosx-version-min=26.2"
#endif
#define QW_SHVQ_ROUTED_DIRECT_LUT 1
#include <metal_stdlib>
#include <metal_simdgroup>
#include "include/qw_moe_tile.metalh"
#include "include/qw_gemm_nax_swiglu.metalh"

#define QW_SHVQ_SWIGLU_IMPL(BITS, GROUP, HAS_TG, DECL_TG, PREP_TG, LUT_PTR)             \
  kernel void qwg_gemm_shvq##BITS##_g##GROUP##_h16_swiglu(                              \
      device const char* blocks [[buffer(0)]],                                          \
      device const half* x      [[buffer(1)]],                                          \
      device half*       out16  [[buffer(2)]],                                          \
      constant uint&     M      [[buffer(3)]],                                          \
      constant uint&     I      [[buffer(4)]],                                          \
      constant uint&     K      [[buffer(5)]],                                          \
      constant uint&     xStride [[buffer(6)]],                                         \
      constant uint&     yStride [[buffer(7)]],                                         \
      uint3 tg       [[threadgroup_position_in_grid]],                                  \
      uint  lid      [[thread_index_in_threadgroup]],                                   \
      uint  simd_gid [[simdgroup_index_in_threadgroup]],                                \
      uint  simd_lid [[thread_index_in_simdgroup]]) {                                   \
    threadgroup half tgGU[4096];                                                        \
    DECL_TG                                                                             \
    PREP_TG                                                                             \
    const uint mode = (M >> 29u) & 3u;                                                  \
    const int realM = int(M & 0x1FFFFFFFu);                                             \
    if (mode == 1u) {                                                                   \
      qmm_t_nax_swiglu_impl<16, 64, 1, 4, BITS, GROUP, true, HAS_TG>(                   \
          blocks, x, out16, int(K), int(I), realM, int(xStride), int(yStride),          \
          tg, lid, simd_gid, simd_lid, tgGU, LUT_PTR);                                  \
    } else if (mode == 2u) {                                                            \
      qmm_t_nax_swiglu_impl<32, 32, 2, 2, BITS, GROUP, true, HAS_TG>(                   \
          blocks, x, out16, int(K), int(I), realM, int(xStride), int(yStride),          \
          tg, lid, simd_gid, simd_lid, tgGU, LUT_PTR);                                  \
    } else {                                                                            \
      qmm_t_nax_swiglu_impl<64, 32, 2, 2, BITS, GROUP, true, HAS_TG>(                   \
          blocks, x, out16, int(K), int(I), realM, int(xStride), int(yStride),          \
          tg, lid, simd_gid, simd_lid, tgGU, LUT_PTR);                                  \
    }                                                                                   \
  }

#define QW_SHVQ_SWIGLU_TG(BITS, GROUP)                                                  \
  QW_SHVQ_SWIGLU_IMPL(BITS, GROUP, true,                                                \
      threadgroup ShvqTgLut<BITS> tgLut;,                                               \
      tgLut.load(lid, 128u); threadgroup_barrier(mem_flags::mem_threadgroup);,          \
      tgLut.ptr16())

#define QW_SHVQ_SWIGLU_TG4(GROUP)                                                       \
  kernel void qwg_gemm_shvq4_g##GROUP##_h16_swiglu(                                     \
      device const char* blocks [[buffer(0)]],                                          \
      device const half* x      [[buffer(1)]],                                          \
      device half*       out16  [[buffer(2)]],                                          \
      constant uint&     M      [[buffer(3)]],                                          \
      constant uint&     I      [[buffer(4)]],                                          \
      constant uint&     K      [[buffer(5)]],                                          \
      constant uint&     xStride [[buffer(6)]],                                         \
      constant uint&     yStride [[buffer(7)]],                                         \
      uint3 tg       [[threadgroup_position_in_grid]],                                  \
      uint  lid      [[thread_index_in_threadgroup]],                                   \
      uint  simd_gid [[simdgroup_index_in_threadgroup]],                                \
      uint  simd_lid [[thread_index_in_simdgroup]]) {                                   \
    threadgroup union { uint lut4[4096]; half tgGU[4096]; } tgShared;                   \
    for (uint i = lid; i < 4096u; i += 128u) tgShared.lut4[i] = kShvqLut4PackedU8[i];   \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                    \
    const uint mode = (M >> 29u) & 3u;                                                  \
    const int realM = int(M & 0x1FFFFFFFu);                                             \
    if (mode == 1u) {                                                                   \
      qmm_t_nax_swiglu_impl<16, 64, 1, 4, 4, GROUP, true, true>(                        \
          blocks, x, out16, int(K), int(I), realM, int(xStride), int(yStride),          \
          tg, lid, simd_gid, simd_lid, tgShared.tgGU,                                   \
          (threadgroup const ushort4*)tgShared.lut4);                                   \
    } else if (mode == 2u) {                                                            \
      qmm_t_nax_swiglu_impl<32, 32, 2, 2, 4, GROUP, true, true>(                        \
          blocks, x, out16, int(K), int(I), realM, int(xStride), int(yStride),          \
          tg, lid, simd_gid, simd_lid, tgShared.tgGU,                                   \
          (threadgroup const ushort4*)tgShared.lut4);                                   \
    } else {                                                                            \
      qmm_t_nax_swiglu_impl<64, 32, 2, 2, 4, GROUP, true, true>(                        \
          blocks, x, out16, int(K), int(I), realM, int(xStride), int(yStride),          \
          tg, lid, simd_gid, simd_lid, tgShared.tgGU,                                   \
          (threadgroup const ushort4*)tgShared.lut4);                                   \
    }                                                                                   \
  }

#define QW_SHVQ_SWIGLU_TG15(GROUP)                                                      \
  kernel void qwg_gemm_shvq15_g##GROUP##_h16_swiglu(                                    \
      device const char* blocks [[buffer(0)]],                                          \
      device const half* x      [[buffer(1)]],                                          \
      device half*       out16  [[buffer(2)]],                                          \
      constant uint&     M      [[buffer(3)]],                                          \
      constant uint&     I      [[buffer(4)]],                                          \
      constant uint&     K      [[buffer(5)]],                                          \
      constant uint&     xStride [[buffer(6)]],                                         \
      constant uint&     yStride [[buffer(7)]],                                         \
      uint3 tg       [[threadgroup_position_in_grid]],                                  \
      uint  lid      [[thread_index_in_threadgroup]],                                   \
      uint  simd_gid [[simdgroup_index_in_threadgroup]],                                \
      uint  simd_lid [[thread_index_in_simdgroup]]) {                                   \
    threadgroup union { uint lut15[4096]; half tgGU[4096]; } tgShared;                  \
    for (uint i = lid; i < 4096u; i += 128u) tgShared.lut15[i] = kShvqLut15PackedI8[i]; \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                    \
    const uint mode = (M >> 29u) & 3u;                                                  \
    const int realM = int(M & 0x1FFFFFFFu);                                             \
    if (mode == 1u) {                                                                   \
      qmm_t_nax_swiglu_impl<16, 64, 1, 4, 15, GROUP, true, true>(                       \
          blocks, x, out16, int(K), int(I), realM, int(xStride), int(yStride),          \
          tg, lid, simd_gid, simd_lid, tgShared.tgGU,                                   \
          (threadgroup const ushort4*)tgShared.lut15);                                  \
    } else if (mode == 2u) {                                                            \
      qmm_t_nax_swiglu_impl<32, 32, 2, 2, 15, GROUP, true, true>(                       \
          blocks, x, out16, int(K), int(I), realM, int(xStride), int(yStride),          \
          tg, lid, simd_gid, simd_lid, tgShared.tgGU,                                   \
          (threadgroup const ushort4*)tgShared.lut15);                                  \
    } else {                                                                            \
      qmm_t_nax_swiglu_impl<64, 32, 2, 2, 15, GROUP, true, true>(                       \
          blocks, x, out16, int(K), int(I), realM, int(xStride), int(yStride),          \
          tg, lid, simd_gid, simd_lid, tgShared.tgGU,                                   \
          (threadgroup const ushort4*)tgShared.lut15);                                  \
    }                                                                                   \
  }

#define QW_SHVQ_SWIGLU_DIRECT(BITS, GROUP)                                              \
  QW_SHVQ_SWIGLU_IMPL(BITS, GROUP, false, , , nullptr)

QW_SHVQ_SWIGLU_TG(1, 32)
QW_SHVQ_SWIGLU_TG(1, 64)
QW_SHVQ_SWIGLU_TG(1, 128)
QW_SHVQ_SWIGLU_TG(1, 256)
QW_SHVQ_SWIGLU_TG15(32)
QW_SHVQ_SWIGLU_TG15(64)
QW_SHVQ_SWIGLU_TG15(128)
QW_SHVQ_SWIGLU_TG15(256)
QW_SHVQ_SWIGLU_TG(2, 32)
QW_SHVQ_SWIGLU_TG(2, 64)
QW_SHVQ_SWIGLU_TG(2, 128)
QW_SHVQ_SWIGLU_TG(2, 256)
QW_SHVQ_SWIGLU_TG(3, 32)
QW_SHVQ_SWIGLU_TG(3, 64)
QW_SHVQ_SWIGLU_TG(3, 128)
QW_SHVQ_SWIGLU_TG(3, 256)
QW_SHVQ_SWIGLU_TG4(32)
QW_SHVQ_SWIGLU_TG4(64)
QW_SHVQ_SWIGLU_TG4(128)
QW_SHVQ_SWIGLU_TG4(256)

#define QW_SHVQ_MOE_SWIGLU_IMPL(BITS, GROUP, HAS_TG, DECL_TG, PREP_TG, LUT_PTR)            \
  kernel void qwg_moe_nax_swiglu_shvq##BITS##_g##GROUP(                                    \
      device const char*            w         [[buffer(0)]],                               \
      device const half*            x         [[buffer(1)]],                               \
      device half*                  y         [[buffer(2)]],                               \
      device const int32_t*         expertOff [[buffer(3)]],                               \
      device const int32_t*         tileE     [[buffer(4)]],                               \
      device const int32_t*         tileR     [[buffer(5)]],                               \
      device const int32_t*         tileCount [[buffer(6)]],                               \
      constant QWGemmGroupedParams& p         [[buffer(7)]],                               \
      constant uint&                tileBlock [[buffer(8)]],                               \
      device const int32_t*         sortedTok [[buffer(9)]],                               \
      constant uint&                hasGather [[buffer(10)]],                              \
      device const char*            coldW     [[buffer(11)]],                              \
      uint3 tg       [[threadgroup_position_in_grid]],                                     \
      uint  lid      [[thread_index_in_threadgroup]],                                      \
      uint  simd_gid [[simdgroup_index_in_threadgroup]],                                   \
      uint  simd_lid [[thread_index_in_simdgroup]]) {                                      \
    threadgroup half tgGU[4096];                                                           \
    DECL_TG                                                                                \
    PREP_TG                                                                                \
    qwg_moe_nax_swiglu_body<BITS, GROUP, true, HAS_TG>(                                    \
        w, x, y, expertOff, tileE, tileR, tileCount,                                       \
        p, tileBlock, sortedTok, hasGather, coldW,                                         \
        tg, lid, simd_gid, simd_lid, tgGU, LUT_PTR);                                       \
  }

#define QW_SHVQ_MOE_SWIGLU_TG(BITS, GROUP)                                                 \
  QW_SHVQ_MOE_SWIGLU_IMPL(BITS, GROUP, true,                                               \
      threadgroup ShvqTgLut<BITS> tgLut;,                                                  \
      tgLut.load(lid, 128u); threadgroup_barrier(mem_flags::mem_threadgroup);,             \
      tgLut.ptr16())

#define QW_SHVQ_MOE_SWIGLU_DIRECT(BITS, GROUP)                                             \
  QW_SHVQ_MOE_SWIGLU_IMPL(BITS, GROUP, false, , , nullptr)

QW_SHVQ_MOE_SWIGLU_TG(1, 32)
QW_SHVQ_MOE_SWIGLU_TG(1, 64)
QW_SHVQ_MOE_SWIGLU_DIRECT(15, 32)
QW_SHVQ_MOE_SWIGLU_DIRECT(15, 64)
QW_SHVQ_MOE_SWIGLU_TG(2, 32)
QW_SHVQ_MOE_SWIGLU_TG(2, 64)
QW_SHVQ_MOE_SWIGLU_TG(3, 32)
QW_SHVQ_MOE_SWIGLU_TG(3, 64)
QW_SHVQ_MOE_SWIGLU_DIRECT(4, 32)
QW_SHVQ_MOE_SWIGLU_DIRECT(4, 64)
#endif // !defined(QW_DISABLE_NAX)
