// qw_ink2_ctrl_sg_batch.metal — Simdgroup MMA batched Inkling-2 loop controller kernels (M1-M4).
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "inkling2/qw_ink2_common.metalh"

using namespace metal;

struct QWInk2CtrlSgBatchParams {
    uint T, H, rank, thStride;
    float eps;
    uint numBranches, msgBaseSlot, pad1;
    uint4 arIdx;
    uint4 downElemOff;
    uint4 forgetElemOff;
    uint4 gainElemOff;
    uint4 normElemOff;
};

inline float qw_ink2_sg_tanh_precise(float x) {
    return precise::tanh(clamp(x, -15.0f, 15.0f));
}

inline void qw_ink2_sg_stage_bf16_64x32(
    threadgroup half* dst,
    device const bfloat* src,
    uint validRows,
    uint rowBase,
    uint colEnd,
    uint colBase,
    uint strideK,
    bool fullCol,
    uint tid
) {
    const uint r = tid >> 1u;
    const uint kLoc = (tid & 1u) << 4u;
    const uint gRow = rowBase + r;
    const uint gCol = colBase + kLoc;
    threadgroup half* d = dst + r * 36u + kLoc;
    if (gRow < validRows && fullCol) {
        device const ushort4* p = (device const ushort4*)(src + size_t(gRow) * strideK + gCol);
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const ushort4 v = p[c];
            *(threadgroup half4*)(d + (c << 2u)) = half4(
                float(as_type<bfloat>(v.x)), float(as_type<bfloat>(v.y)),
                float(as_type<bfloat>(v.z)), float(as_type<bfloat>(v.w)));
        }
    } else if (gRow < validRows) {
        device const bfloat* row = src + size_t(gRow) * strideK;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            const uint k = gCol + i;
            d[i] = (k < colEnd) ? half(float(row[k])) : 0.0h;
        }
    } else {
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            *(threadgroup half4*)(d + (c << 2u)) = half4(0.0h);
        }
    }
}

inline void qw_ink2_sg_stage_f32_64x32(
    threadgroup half* dst,
    device const float* src,
    uint validRows,
    uint rowBase,
    uint colEnd,
    uint colBase,
    uint strideK,
    bool fullCol,
    uint tid
) {
    const uint r = tid >> 1u;
    const uint kLoc = (tid & 1u) << 4u;
    const uint gRow = rowBase + r;
    const uint gCol = colBase + kLoc;
    threadgroup half* d = dst + r * 36u + kLoc;
    if (gRow < validRows && fullCol) {
        device const float4* p = (device const float4*)(src + size_t(gRow) * strideK + gCol);
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            *(threadgroup half4*)(d + (c << 2u)) = half4(p[c]);
        }
    } else if (gRow < validRows) {
        device const float* row = src + size_t(gRow) * strideK;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            const uint k = gCol + i;
            d[i] = (k < colEnd) ? half(row[k]) : 0.0h;
        }
    } else {
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            *(threadgroup half4*)(d + (c << 2u)) = half4(0.0h);
        }
    }
}

inline void qw_ink2_sg_stage_bf16_32x32(
    threadgroup half* dst,
    device const bfloat* src,
    uint validRows,
    uint rowBase,
    uint colEnd,
    uint colBase,
    uint strideK,
    bool fullCol,
    uint tid
) {
    const uint r = tid >> 2u;
    const uint kLoc = (tid & 3u) << 3u;
    const uint gRow = rowBase + r;
    const uint gCol = colBase + kLoc;
    threadgroup half* d = dst + r * 36u + kLoc;
    if (gRow < validRows && fullCol) {
        device const ushort4* p = (device const ushort4*)(src + size_t(gRow) * strideK + gCol);
        const ushort4 v0 = p[0], v1 = p[1];
        *(threadgroup half4*)d = half4(
            float(as_type<bfloat>(v0.x)), float(as_type<bfloat>(v0.y)),
            float(as_type<bfloat>(v0.z)), float(as_type<bfloat>(v0.w)));
        *(threadgroup half4*)(d + 4u) = half4(
            float(as_type<bfloat>(v1.x)), float(as_type<bfloat>(v1.y)),
            float(as_type<bfloat>(v1.z)), float(as_type<bfloat>(v1.w)));
    } else if (gRow < validRows) {
        device const bfloat* row = src + size_t(gRow) * strideK;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint k = gCol + i;
            d[i] = (k < colEnd) ? half(float(row[k])) : 0.0h;
        }
    } else {
        *(threadgroup half4*)d = half4(0.0h);
        *(threadgroup half4*)(d + 4u) = half4(0.0h);
    }
}

kernel void qwg_ink2_ctrl_down_sg_batch(device const bfloat* pairBF16 [[buffer(0)]],
                                         device const bfloat* weightSlab [[buffer(1)]],
                                         device float* hidF32 [[buffer(2)]],
                                         constant QWInk2CtrlSgBatchParams& p [[buffer(3)]],
                                         uint3 tg [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint b = tg.z;
    const uint rowBase = tg.y * 64u;
    const uint colBase = tg.x * 64u;
    if (b >= p.numBranches || b >= 3u || rowBase >= p.T || colBase >= p.rank) return;

    const uint inK = 2u * p.H;
    device const bfloat* xBase = pairBF16 + size_t(b * p.T) * inK;
    device const bfloat* wBase = weightSlab + size_t(p.downElemOff[b]);
    device float* yBase = hidF32 + size_t(b * p.T) * p.rank;

    union DownSgMem {
        struct {
            half a[64u * 36u];
            half b[64u * 36u];
        } ab;
        float c[32u * 64u];
    };
    threadgroup DownSgMem smem;

    const uint sgM = sg >> 1u;
    const uint sgN = sg & 1u;
    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0u; k0 < inK; k0 += 32u) {
        const bool fullK = (k0 + 32u <= inK);
        qw_ink2_sg_stage_bf16_64x32(smem.ab.a, xBase, p.T, rowBase, inK, k0, inK, fullK, tid);
        qw_ink2_sg_stage_bf16_64x32(smem.ab.b, wBase, p.rank, colBase, inK, k0, inK, fullK, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 av[4], bv[4];
            #pragma unroll
            for (uint tm = 0u; tm < 4u; ++tm) {
                simdgroup_load(av[tm], smem.ab.a + (sgM * 32u + tm * 8u) * 36u + ks, 36u, ulong2(0), false);
            }
            #pragma unroll
            for (uint tn = 0u; tn < 4u; ++tn) {
                simdgroup_load(bv[tn], smem.ab.b + (sgN * 32u + tn * 8u) * 36u + ks, 36u, ulong2(0), true);
            }
            #pragma unroll
            for (uint tm = 0u; tm < 4u; ++tm) {
                #pragma unroll
                for (uint tn = 0u; tn < 4u; ++tn) {
                    simdgroup_multiply_accumulate(acc[tm][tn], av[tm], bv[tn], acc[tm][tn]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint rOut = tid >> 2u;
    const uint cOff = (tid & 3u) << 4u;
    for (uint ph = 0u; ph < 2u; ++ph) {
        const uint mOff = ph * 32u;
        if (rowBase + mOff >= p.T) break;
        if (ph > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgM == ph) {
            #pragma unroll
            for (uint tm = 0u; tm < 4u; ++tm) {
                #pragma unroll
                for (uint tn = 0u; tn < 4u; ++tn) {
                    simdgroup_store(acc[tm][tn], smem.c + (tm * 8u) * 64u + sgN * 32u + tn * 8u, 64u, ulong2(0), false);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gRow = rowBase + mOff + rOut;
        if (gRow < p.T) {
            const uint gCol = colBase + cOff;
            threadgroup const float* cSrc = smem.c + rOut * 64u + cOff;
            device float* yDst = yBase + size_t(gRow) * p.rank + gCol;
            if (gCol + 16u <= p.rank) {
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    *(device float4*)(yDst + (c << 2u)) = *(threadgroup const float4*)(cSrc + (c << 2u));
                }
            } else {
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    if (gCol + i < p.rank) yDst[i] = cSrc[i];
                }
            }
        }
    }
}

kernel void qwg_ink2_ctrl_fg_blend_sg_batch(device const float* xF32 [[buffer(0)]],
                                             device const float* msgF32 [[buffer(1)]],
                                             device const float* hidF32 [[buffer(2)]],
                                             device const bfloat* weightSlab [[buffer(3)]],
                                             device float* outF32 [[buffer(4)]],
                                             constant QWInk2CtrlSgBatchParams& p [[buffer(5)]],
                                             uint3 tg [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint b = tg.z;
    const uint rowBase = tg.y * 64u;
    const uint colBase = tg.x * 32u;
    if (b >= p.numBranches || b >= 3u || rowBase >= p.T || colBase >= p.H) return;

    device const float* hp = hidF32 + size_t(b * p.T) * p.rank;
    device const bfloat* wf = weightSlab + size_t(p.forgetElemOff[b]);
    device const bfloat* wg = weightSlab + size_t(p.gainElemOff[b]);
    device const float* xBase = xF32 + size_t(p.arIdx[b] * p.T) * p.H;
    device const float* mBase = msgF32 + size_t((p.msgBaseSlot + b) * p.T) * p.H;
    device float* oBase = outF32 + size_t(b * p.T) * p.H;

    union FgBlendSgMem {
        struct {
            half a[64u * 36u];
            half bf[32u * 36u];
            half bg[32u * 36u];
        } ab;
        float c[2048u];
    };
    threadgroup FgBlendSgMem smem;

    simdgroup_float8x8 fc[2][4], gc[2][4];
    #pragma unroll
    for (uint tm = 0u; tm < 2u; ++tm) {
        #pragma unroll
        for (uint tn = 0u; tn < 4u; ++tn) {
            fc[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            gc[tm][tn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0u; k0 < p.rank; k0 += 32u) {
        const bool fullK = (k0 + 32u <= p.rank);
        qw_ink2_sg_stage_f32_64x32(smem.ab.a, hp, p.T, rowBase, p.rank, k0, p.rank, fullK, tid);
        qw_ink2_sg_stage_bf16_32x32(smem.ab.bf, wf, p.H, colBase, p.rank, k0, p.rank, fullK, tid);
        qw_ink2_sg_stage_bf16_32x32(smem.ab.bg, wg, p.H, colBase, p.rank, k0, p.rank, fullK, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 av[2], bfv[4], bgv[4];
            #pragma unroll
            for (uint tm = 0u; tm < 2u; ++tm) {
                simdgroup_load(av[tm], smem.ab.a + (sg * 16u + tm * 8u) * 36u + ks, 36u, ulong2(0), false);
            }
            #pragma unroll
            for (uint tn = 0u; tn < 4u; ++tn) {
                simdgroup_load(bfv[tn], smem.ab.bf + (tn * 8u) * 36u + ks, 36u, ulong2(0), true);
                simdgroup_load(bgv[tn], smem.ab.bg + (tn * 8u) * 36u + ks, 36u, ulong2(0), true);
            }
            #pragma unroll
            for (uint tm = 0u; tm < 2u; ++tm) {
                #pragma unroll
                for (uint tn = 0u; tn < 4u; ++tn) {
                    simdgroup_multiply_accumulate(fc[tm][tn], av[tm], bfv[tn], fc[tm][tn]);
                    simdgroup_multiply_accumulate(gc[tm][tn], av[tm], bgv[tn], gc[tm][tn]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint rOut = tid >> 2u;
    const uint dOff = (tid & 3u) << 3u;
    const uint sLocal = sg & 1u;
    for (uint ph = 0u; ph < 2u; ++ph) {
        const uint mOff = ph * 32u;
        if (rowBase + mOff >= p.T) break;
        if (ph > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sg >> 1u) == ph) {
            #pragma unroll
            for (uint tm = 0u; tm < 2u; ++tm) {
                #pragma unroll
                for (uint tn = 0u; tn < 4u; ++tn) {
                    const uint tileOff = (sLocal * 16u + tm * 8u) * 32u + tn * 8u;
                    simdgroup_store(fc[tm][tn], smem.c + tileOff, 32u, ulong2(0), false);
                    simdgroup_store(gc[tm][tn], smem.c + 1024u + tileOff, 32u, ulong2(0), false);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gRow = rowBase + mOff + rOut;
        if (gRow < p.T) {
            const uint gCol = colBase + dOff;
            const size_t rowElem = size_t(gRow) * p.H + gCol;
            device const float* xp = xBase + rowElem;
            device const float* mp = mBase + rowElem;
            device float* op = oBase + rowElem;
            threadgroup const float* fSrc = smem.c + rOut * 32u + dOff;
            threadgroup const float* gSrc = smem.c + 1024u + rOut * 32u + dOff;
            if (gCol + 8u <= p.H) {
                #pragma unroll
                for (uint v = 0u; v < 2u; ++v) {
                    const uint off = v << 2u;
                    const float4 fv = *(threadgroup const float4*)(fSrc + off);
                    const float4 gv = *(threadgroup const float4*)(gSrc + off);
                    const float4 xv = *(device const float4*)(xp + off);
                    const float4 mv = *(device const float4*)(mp + off);
                    const float4 ft = float4(qw_ink2_sg_tanh_precise(fv.x), qw_ink2_sg_tanh_precise(fv.y),
                                             qw_ink2_sg_tanh_precise(fv.z), qw_ink2_sg_tanh_precise(fv.w));
                    const float4 gt = float4(qw_ink2_sg_tanh_precise(gv.x), qw_ink2_sg_tanh_precise(gv.y),
                                             qw_ink2_sg_tanh_precise(gv.z), qw_ink2_sg_tanh_precise(gv.w));
                    *(device float4*)(op + off) = fma(1.0f - ft, xv, gt * mv);
                }
            } else {
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    if (gCol + i < p.H) {
                        const float f = qw_ink2_sg_tanh_precise(fSrc[i]);
                        const float g = qw_ink2_sg_tanh_precise(gSrc[i]);
                        op[i] = fma(1.0f - f, xp[i], g * mp[i]);
                    }
                }
            }
        }
    }
}
