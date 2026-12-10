// qwvision_nax.metal — Metal 4 NAX tensor kernels (qwg_vis_gemm_nax_f16 & qwg_vis_flash_attn_nax_f16).
#if !defined(QW_DISABLE_NAX)
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "NAX cooperative_tensor kernels require -mmacosx-version-min=26.2 or newer (Apple MPP operand_index ABI)."
#endif
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "qw_fastmath_safe.metalh"
using namespace metal;
using namespace mlx::steel;

// Metal 4 NAX FP16 GEMM (BM=64, BN=64, BK=32, 4 SGs -> 9,216 B TG SRAM): Y = X*W^T (+ bias) (+ residual).
kernel void qwg_vis_gemm_nax_f16(
    device const half* x        [[buffer(0)]],
    device const half* w        [[buffer(1)]],
    device const half* bias     [[buffer(2)]],
    device const half* residual [[buffer(3)]],
    device half*       y        [[buffer(4)]],
    constant uint&     M        [[buffer(5)]],
    constant uint&     N        [[buffer(6)]],
    constant uint&     K        [[buffer(7)]],
    constant uint&     flags    [[buffer(8)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]],
    uint  sgi [[simdgroup_index_in_threadgroup]]) {
    constexpr short BM = 64, BN = 64, BK = 32, WM = 2, WN = 2;
    constexpr short SM = BM / WM, SN = BN / WN, TM = SM / 16, TN = SN / 16, TK = BK / 16;
    const uint tgM0 = tg.y * uint(BM), tgN0 = tg.x * uint(BN);
    if (tgM0 >= M || tgN0 >= N || K == 0u) return;

    const short sgM = short(sgi / WN), sgN = short(sgi % WN);
    const uint m0 = tgM0 + uint(sgM * SM), n0 = tgN0 + uint(sgN * SN);
    const bool sgActive = (m0 < M && n0 < N);
    const bool vecSafe = (K & 3u) == 0u && ((size_t(x) & 7u) == 0u) && ((size_t(w) & 7u) == 0u);

    threadgroup half aSh[64 * 36];
    threadgroup half bSh[64 * 36];

    NAXTile<float, TM, TN> Dtile;
    Dtile.clear();

    const uint localRow = lid >> 1u;
    const uint col0 = (lid & 1u) * 16u;
    const uint gm = tgM0 + localRow;
    const uint gn = tgN0 + localRow;

    STEEL_PRAGMA_NO_UNROLL
    for (uint k0 = 0u; k0 < K; k0 += uint(BK)) {
        const bool fullK = (k0 + uint(BK) <= K);
        threadgroup half* aDst = aSh + localRow * 36u + col0;
        threadgroup half* bDst = bSh + localRow * 36u + col0;
        if (gm < M && fullK && vecSafe) {
            device const ushort4* xp = (device const ushort4*)(x + (size_t)gm * K + k0 + col0);
            *(threadgroup ushort4*)(aDst) = xp[0];
            *(threadgroup ushort4*)(aDst + 4u) = xp[1];
            *(threadgroup ushort4*)(aDst + 8u) = xp[2];
            *(threadgroup ushort4*)(aDst + 12u) = xp[3];
        } else {
            STEEL_PRAGMA_NO_UNROLL
            for (uint i = 0u; i < 16u; ++i) {
                const uint gk = k0 + col0 + i;
                aDst[i] = (gm < M && gk < K) ? x[(size_t)gm * K + gk] : half(0.0h);
            }
        }
        if (gn < N && fullK && vecSafe) {
            device const ushort4* wp = (device const ushort4*)(w + (size_t)gn * K + k0 + col0);
            *(threadgroup ushort4*)(bDst) = wp[0];
            *(threadgroup ushort4*)(bDst + 4u) = wp[1];
            *(threadgroup ushort4*)(bDst + 8u) = wp[2];
            *(threadgroup ushort4*)(bDst + 12u) = wp[3];
        } else {
            STEEL_PRAGMA_NO_UNROLL
            for (uint i = 0u; i < 16u; ++i) {
                const uint gk = k0 + col0 + i;
                bDst[i] = (gn < N && gk < K) ? w[(size_t)gn * K + gk] : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgActive) {
            NAXTile<half, TM, TK> Atile;
            NAXTile<half, TN, TK> Btile;
            Atile.template load<half, 36, 1>(aSh + (sgM * SM) * 36);
            Btile.template load<half, 36, 1>(bSh + (sgN * SN) * 36);
            tile_matmad_nax(Dtile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{});
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sgActive) return;
    const short2 sc = BaseNAXFrag::get_coord();
    const bool hasBias = (flags & 1u) != 0u;
    const bool hasResidual = (flags & 2u) != 0u;
    const_for_loop<0, TM, 1>([&](auto mm) {
        const_for_loop<0, TN, 1>([&](auto nn) {
            thread const auto& df = Dtile.template frag_at<mm.value, nn.value>();
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 2; ++i) {
                const uint gr = m0 + uint(mm.value * 16 + int(sc.y) + i * 8);
                if (gr >= M) continue;
                const uint gc0 = n0 + uint(nn.value * 16 + int(sc.x));
                STEEL_PRAGMA_NO_UNROLL
                for (short j = 0; j < 4; ++j) {
                    const uint gc = gc0 + uint(j);
                    if (gc < N) {
                        float val = df[i * 4 + j];
                        if (hasBias) val += float(bias[gc]);
                        const size_t yIdx = (size_t)gr * N + gc;
                        if (hasResidual) val += float(residual[yIdx]);
                        y[yIdx] = half(val);
                    }
                }
            }
        });
    });
}

// Metal 4 NAX GQA bidirectional FlashAttention (BM=64, BN=32, 4 SGs -> 8,960 B TG SRAM).
kernel void qwg_vis_flash_attn_nax_f16(
    device const half* qkv       [[buffer(0)]],
    device half*       out       [[buffer(1)]],
    device const int*  cuSeqlens [[buffer(2)]],
    constant uint&     numSegs   [[buffer(3)]],
    constant uint&     heads     [[buffer(4)]],
    constant uint&     kvHeads   [[buffer(5)]],
    constant uint&     headDim   [[buffer(6)]],
    constant float&    scale     [[buffer(7)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  tid [[thread_index_in_threadgroup]],
    uint  sgi [[simdgroup_index_in_threadgroup]]) {
    if (tg.z >= numSegs || tg.y >= heads || kvHeads == 0u || headDim == 0u) return;
    const int loRaw = cuSeqlens[tg.z];
    const int hiRaw = cuSeqlens[tg.z + 1u];
    if (loRaw < 0 || hiRaw <= loRaw) return;
    const uint lo = uint(loRaw), hi = uint(hiRaw);
    const uint q0 = lo + tg.x * 64u;
    if (q0 >= hi) return;

    const uint qDim = heads * headDim;
    const uint kvDim = kvHeads * headDim;
    const uint qkvStride = (heads + 2u * kvHeads) * headDim;
    const uint kvHead = min(kvHeads - 1u, (tg.y * kvHeads) / heads);
    device const half* qBase = qkv + tg.y * headDim;
    device const half* kBase = qkv + qDim + kvHead * headDim;
    device const half* vBase = qkv + qDim + kvDim + kvHead * headDim;
    device half* oBase = out + tg.y * headDim;

    threadgroup half qSh[64u * 36u];
    threadgroup half kvSh[32u * 68u];

    const short2 sc = BaseNAXFrag::get_coord();
    const uint sgQ0 = q0 + sgi * 16u;
    const bool sgActive = (sgQ0 < hi);

    const uint qr = tid >> 1u, qc0 = (tid & 1u) * 16u;
    const uint kr = tid >> 2u, kc0 = (tid & 3u) * 8u;
    const uint vr = tid >> 2u, vc0 = (tid & 3u) * 16u;

    for (uint dPass = 0u; dPass < headDim; dPass += 64u) {
        float rowMax[2] = {-1e30f, -1e30f};
        float rowSum[2] = {0.0f, 0.0f};
        bool rowBad[2] = {false, false};
        NAXTile<float, 1, 4> Otile;
        Otile.clear();

        for (uint k0 = lo; k0 < hi; k0 += 32u) {
            NAXTile<float, 1, 2> Stile;
            Stile.clear();

            for (uint d0 = 0u; d0 < headDim; d0 += 32u) {
                for (uint i = 0u; i < 16u; ++i) {
                    const uint gq = q0 + qr, gd = d0 + qc0 + i;
                    qSh[qr * 36u + qc0 + i] = (gq < hi && gd < headDim)
                        ? qBase[(size_t)gq * qkvStride + gd] : half(0.0h);
                }
                for (uint i = 0u; i < 8u; ++i) {
                    const uint gk = k0 + kr, gd = d0 + kc0 + i;
                    kvSh[kr * 36u + kc0 + i] = (gk < hi && gd < headDim)
                        ? kBase[(size_t)gk * qkvStride + gd] : half(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sgActive) {
                    NAXTile<half, 1, 2> Qtile;
                    NAXTile<half, 2, 2> Ktile;
                    Qtile.template load<half, 36, 1>(qSh + sgi * 16u * 36u);
                    Ktile.template load<half, 36, 1>(kvSh);
                    tile_matmad_nax(Stile, Qtile, metal::bool_constant<false>{}, Ktile, metal::bool_constant<true>{});
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            NAXTile<half, 1, 2> Ptile;
            Ptile.clear();
            if (sgActive) {
                float localMax[2] = {-1e30f, -1e30f};
                const_for_loop<0, 2, 1>([&](auto nn) {
                    thread auto& sf = Stile.template frag_at<0, nn.value>();
                    #pragma unroll
                    for (short i = 0; i < 2; ++i) {
                        #pragma unroll
                        for (short j = 0; j < 4; ++j) {
                            const uint gCol = k0 + uint(nn.value * 16 + int(sc.x) + j);
                            if (gCol < hi) {
                                float v = sf[i * 4 + j] * scale;
                                if (!qw_is_finite_bits(v)) {
                                    rowBad[i] = true;
                                    v = -1e30f;
                                }
                                sf[i * 4 + j] = v;
                                localMax[i] = max(localMax[i], v);
                            } else {
                                sf[i * 4 + j] = -1e30f;
                            }
                        }
                    }
                });
                #pragma unroll
                for (short i = 0; i < 2; ++i) {
                    localMax[i] = max(localMax[i], simd_shuffle_xor(localMax[i], ushort(1)));
                    localMax[i] = max(localMax[i], simd_shuffle_xor(localMax[i], ushort(8)));
                    float corr = 1.0f;
                    if (k0 == lo) {
                        rowMax[i] = localMax[i];
                    } else {
                        const float mnew = max(rowMax[i], localMax[i]);
                        if (mnew > rowMax[i] && qw_is_finite_bits(mnew)) {
                            const float c = metal::exp(rowMax[i] - mnew);
                            if (!qw_is_finite_bits(c)) rowBad[i] = true;
                            else { rowSum[i] *= c; corr = c; }
                        }
                        rowMax[i] = mnew;
                    }
                    if (k0 > lo && corr != 1.0f) {
                        const_for_loop<0, 4, 1>([&](auto nd) {
                            thread auto& of = Otile.template frag_at<0, nd.value>();
                            #pragma unroll
                            for (short j = 0; j < 4; ++j) of[i * 4 + j] *= corr;
                        });
                    }
                }

                float localSum[2] = {0.0f, 0.0f};
                const_for_loop<0, 2, 1>([&](auto nn) {
                    thread const auto& sf = Stile.template frag_at<0, nn.value>();
                    thread auto& pf = Ptile.template frag_at<0, nn.value>();
                    #pragma unroll
                    for (short i = 0; i < 2; ++i) {
                        #pragma unroll
                        for (short j = 0; j < 4; ++j) {
                            const uint gCol = k0 + uint(nn.value * 16 + int(sc.x) + j);
                            float pVal = (gCol < hi && !rowBad[i]) ? metal::exp(sf[i * 4 + j] - rowMax[i]) : 0.0f;
                            if (!qw_is_finite_bits(pVal)) { pVal = 0.0f; rowBad[i] = true; }
                            pf[i * 4 + j] = half(pVal);
                            localSum[i] += pVal;
                        }
                    }
                });
                #pragma unroll
                for (short i = 0; i < 2; ++i) {
                    localSum[i] += simd_shuffle_xor(localSum[i], ushort(1));
                    localSum[i] += simd_shuffle_xor(localSum[i], ushort(8));
                    rowSum[i] += localSum[i];
                    if (!qw_is_finite_bits(rowSum[i])) rowBad[i] = true;
                }
            }

            for (uint i = 0u; i < 16u; ++i) {
                const uint gv = k0 + vr, gd = dPass + vc0 + i;
                kvSh[vr * 68u + vc0 + i] = (gv < hi && gd < headDim)
                    ? vBase[(size_t)gv * qkvStride + gd] : half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgActive) {
                NAXTile<half, 2, 4> Vtile;
                Vtile.template load<half, 68, 1>(kvSh);
                tile_matmad_nax(Otile, Ptile, metal::bool_constant<false>{}, Vtile, metal::bool_constant<false>{});
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgActive) {
            #pragma unroll
            for (short i = 0; i < 2; ++i) {
                const uint gRow = sgQ0 + uint(int(sc.y) + i * 8);
                if (gRow >= hi) continue;
                const bool ok = !rowBad[i] && qw_is_finite_bits(rowSum[i]) && (rowSum[i] > 0.0f);
                const float invSum = ok ? (1.0f / rowSum[i]) : 0.0f;
                const_for_loop<0, 4, 1>([&](auto nd) {
                    thread const auto& of = Otile.template frag_at<0, nd.value>();
                    const uint gc0 = dPass + uint(nd.value * 16 + int(sc.x));
                    #pragma unroll
                    for (short j = 0; j < 4; ++j) {
                        const uint gc = gc0 + uint(j);
                        if (gc < headDim) {
                            float v = of[i * 4 + j] * invSum;
                            if (!qw_is_finite_bits(v)) v = 0.0f;
                            oBase[(size_t)gRow * qDim + gc] = half(v);
                        }
                    }
                });
            }
        }
        if (dPass + 64u < headDim) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif // !defined(QW_DISABLE_NAX)
