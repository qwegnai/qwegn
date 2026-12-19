// qwgdp_wy.metal — Decay-factorized chunkwise WY parallel prefill (L_c=8, H_hh=3) for Gated Delta Product.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include "qw_dequant_fp.metalh"
using namespace metal;

struct QWGDPWYParams {
    uint T;
    uint nQKHeads;
    uint nVHeads;
    uint qkDim;
    uint vDim;
    uint nH;
    uint qkvDim;
    uint decayBetaStride;
    uint decayOffset;
    uint numChunks;
    float qScale;
    float decayLowerBound;
};

// Stage 1: per-(head, chunk) WY setup for L_c=8, nH=3 (M<=24): stores U, W, K_carry, A, B, expGammaL.
kernel void qwg_gdp_wy_k1(
    device const bfloat* siluQKV    [[buffer(0)]],
    device const bfloat* decayBeta  [[buffer(1)]],
    device const float*  aLog       [[buffer(2)]],
    device const float*  dtBias     [[buffer(3)]],
    device float*        outU       [[buffer(4)]],
    device float*        outW       [[buffer(5)]],
    device float*        outKCarry  [[buffer(6)]],
    device float*        outA       [[buffer(7)]],
    device float*        outB       [[buffer(8)]],
    device float*        outDecayL  [[buffer(9)]],
    constant QWGDPWYParams& p       [[buffer(10)]],
    uint2                tg         [[threadgroup_position_in_grid]],
    uint                 tid        [[thread_index_in_threadgroup]],
    uint                 sg         [[simdgroup_index_in_threadgroup]],
    uint                 lane       [[thread_index_in_simdgroup]]
) {
    const uint h = tg.x;
    const uint ch = tg.y;
    if (h >= p.nVHeads || ch >= p.numChunks || p.nH != 3u || p.qkDim != 128u || p.vDim != 64u) return;

    const uint t0 = ch * 8u;
    const uint L = min(8u, p.T - t0);
    const uint M = L * 3u;
    const size_t chIdx = (size_t)h * p.numChunks + ch;

    threadgroup float kNorm[24 * 128];
    threadgroup float mTri[276];
    threadgroup float qkScaled[8 * 24];
    threadgroup float gamma[8];
    threadgroup float beta[24];

    if (tid < L) {
        device const bfloat* dbT = decayBeta + (size_t)(t0 + tid) * p.decayBetaStride + p.decayOffset;
        const float dtArg = float(dbT[h]) + dtBias[h];
        const float sp = (dtArg <= 20.0f) ? log(1.0f + exp(dtArg)) : dtArg;
        float g = -exp(aLog[h]) * sp;
        if (p.decayLowerBound > -1e20f) g = max(g, p.decayLowerBound);
        gamma[tid] = g;
    }
    if (tid < M) {
        const uint rt = tid / 3u;
        const uint ru = tid - rt * 3u;
        device const bfloat* dbT = decayBeta + (size_t)(t0 + rt) * p.decayBetaStride + p.decayOffset;
        beta[tid] = 1.0f / (1.0f + exp(-float(dbT[p.nVHeads + (size_t)h * 3u + ru])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float acc = 0.0f;
        for (uint rt = 0u; rt < L; ++rt) {
            acc += gamma[rt];
            gamma[rt] = acc;
        }
        outDecayL[chIdx] = exp(acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint qDimTotal = p.nQKHeads * 128u;
    const uint kDimTotal = p.nQKHeads * 3u * 128u;
    const uint cBase = lane * 4u;
    const float gEnd = gamma[L - 1u];

    for (uint r = sg; r < M; r += 8u) {
        const uint rt = r / 3u;
        const uint ru = r - rt * 3u;
        device const bfloat* kPtr = siluQKV + (size_t)(t0 + rt) * p.qkvDim + qDimTotal + ((size_t)h * 3u + ru) * 128u;
        float4 kv = float4(*(device const vec<bfloat, 4>*)(kPtr + cBase));
        kv *= rsqrt(simd_sum(dot(kv, kv)) + 1e-6f);
        *(threadgroup float4*)(kNorm + (size_t)r * 128u + cBase) = kv;
        *(device float4*)(outKCarry + (chIdx * 24u + r) * 128u + cBase) = kv * exp(gEnd - gamma[rt]);
    }
    if (L < 8u) {
        for (uint r = M + sg; r < 24u; r += 8u) {
            *(device float4*)(outKCarry + (chIdx * 24u + r) * 128u + cBase) = float4(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint numPairs = (M * (M - 1u)) >> 1u;
    for (uint idx = sg; idx < numPairs; idx += 8u) {
        uint r = uint(sqrt(2.0f * float(idx) + 0.25f) + 0.5f);
        if (r * (r - 1u) > 2u * idx) --r;
        if ((r + 1u) * r <= 2u * idx) ++r;
        const uint c = idx - ((r * (r - 1u)) >> 1u);
        const float4 a = *(threadgroup const float4*)(kNorm + (size_t)r * 128u + cBase);
        const float4 b = *(threadgroup const float4*)(kNorm + (size_t)c * 128u + cBase);
        const float d = simd_sum(dot(a, b));
        if (lane == 0u) {
            mTri[idx] = beta[r] * exp(gamma[r / 3u] - gamma[c / 3u]) * d;
        }
    }

    if (sg < L) {
        const uint rt = sg;
        device const bfloat* qPtr = siluQKV + (size_t)(t0 + rt) * p.qkvDim + (size_t)h * 128u;
        float4 qv = float4(*(device const vec<bfloat, 4>*)(qPtr + cBase));
        qv *= rsqrt(simd_sum(dot(qv, qv)) + 1e-6f) * p.qScale;
        const float eG = exp(gamma[rt]);
        *(device float4*)(outB + (chIdx * 8u + rt) * 128u + cBase) = qv * eG;
        const uint maxC = rt * 3u + 3u;
        for (uint c = 0u; c < maxC; ++c) {
            const float4 kv = *(threadgroup const float4*)(kNorm + (size_t)c * 128u + cBase);
            const float d = simd_sum(dot(qv, kv));
            if (lane == 0u) {
                qkScaled[rt * 24u + c] = exp(gamma[rt] - gamma[c / 3u]) * d;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const uint d = tid;
        device float* uHead = outU + chIdx * (24u * 64u);
        for (uint r = 0u; r < M; ++r) {
            const uint rt = r / 3u;
            const uint ru = r - rt * 3u;
            device const bfloat* vPtr = siluQKV + (size_t)(t0 + rt) * p.qkvDim + qDimTotal + kDimTotal + ((size_t)h * 3u + ru) * 64u;
            float s = beta[r] * float(vPtr[d]);
            const uint rowTri = (r * (r - 1u)) >> 1u;
            for (uint c = 0u; c < r; ++c) {
                s = fma(-mTri[rowTri + c], uHead[(size_t)c * 64u + d], s);
            }
            uHead[(size_t)r * 64u + d] = s;
        }
        for (uint r = M; r < 24u; ++r) {
            uHead[(size_t)r * 64u + d] = 0.0f;
        }
        for (uint rt = 0u; rt < L; ++rt) {
            float a = 0.0f;
            const uint maxC = rt * 3u + 3u;
            for (uint c = 0u; c < maxC; ++c) {
                a = fma(qkScaled[rt * 24u + c], uHead[(size_t)c * 64u + d], a);
            }
            outA[(chIdx * 8u + rt) * 64u + d] = a;
        }
        for (uint rt = L; rt < 8u; ++rt) {
            outA[(chIdx * 8u + rt) * 64u + d] = 0.0f;
        }
    } else if (tid < 192u) {
        const uint k = tid - 64u;
        for (uint r = 0u; r < M; ++r) {
            const uint rt = r / 3u;
            float s = beta[r] * exp(gamma[rt]) * kNorm[r * 128u + k];
            const uint rowTri = (r * (r - 1u)) >> 1u;
            for (uint c = 0u; c < r; ++c) {
                s = fma(-mTri[rowTri + c], kNorm[c * 128u + k], s);
            }
            kNorm[r * 128u + k] = s;
            outW[(chIdx * 24u + r) * 128u + k] = s;
        }
        for (uint r = M; r < 24u; ++r) {
            outW[(chIdx * 24u + r) * 128u + k] = 0.0f;
        }
        for (uint rt = 0u; rt < L; ++rt) {
            const size_t bOff = (chIdx * 8u + rt) * 128u + k;
            float b = outB[bOff];
            const uint maxC = rt * 3u + 3u;
            for (uint c = 0u; c < maxC; ++c) {
                b = fma(-qkScaled[rt * 24u + c], kNorm[c * 128u + k], b);
            }
            outB[bOff] = b;
        }
        for (uint rt = L; rt < 8u; ++rt) {
            outB[(chIdx * 8u + rt) * 128u + k] = 0.0f;
        }
    }
}

// Stage 2: chunk-sequential state carry S_band[16x128] using simdgroup_float8x8 (96 TGs = 24 heads x 4 bands).
kernel void qwg_gdp_wy_k2(
    device float*       state      [[buffer(0)]],
    device const float* inU        [[buffer(1)]],
    device const float* inW        [[buffer(2)]],
    device const float* inKCarry   [[buffer(3)]],
    device const float* inA        [[buffer(4)]],
    device const float* inB        [[buffer(5)]],
    device const float* inDecayL   [[buffer(6)]],
    device float*       outRawF32  [[buffer(7)]],
    constant QWGDPWYParams& p      [[buffer(8)]],
    uint2               tg         [[threadgroup_position_in_grid]],
    uint                tid        [[thread_index_in_threadgroup]],
    uint                sg         [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tg.x;
    const uint band = tg.y;
    if (h >= p.nVHeads || band >= 4u || p.qkDim != 128u || p.vDim != 64u) return;

    const uint vBase = band * 16u;
    device float* bandState = state + ((size_t)h * 64u + vBase) * 128u;

    threadgroup float sBand[16 * 128];
    threadgroup float dSh[24 * 16];
    threadgroup float oSh[8 * 16];

    for (uint i = tid; i < 512u; i += 256u) {
        *(threadgroup float4*)(sBand + i * 4u) = *(device const float4*)(bandState + i * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t headChBase = (size_t)h * p.numChunks;
    for (uint ch = 0u; ch < p.numChunks; ++ch) {
        const size_t chIdx = headChBase + ch;
        const uint L = min(8u, p.T - ch * 8u);
        device const float* Aptr = inA + chIdx * (8u * 64u) + vBase;
        device const float* Uptr = inU + chIdx * (24u * 64u) + vBase;
        device const float* Bptr = inB + chIdx * (8u * 128u);
        device const float* Wptr = inW + chIdx * (24u * 128u);
        device const float* Kptr = inKCarry + chIdx * (24u * 128u);

        const uint mb = sg >> 1u;
        const uint vc = (sg & 1u) * 8u;
        if (mb < 3u) {
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
            #pragma unroll
            for (uint kk = 0u; kk < 128u; kk += 8u) {
                simdgroup_float8x8 wTile, sTile;
                simdgroup_load(wTile, Wptr + mb * 8u * 128u + kk, 128ul);
                simdgroup_load(sTile, sBand + vc * 128u + kk, 128ul, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, wTile, sTile, acc);
            }
            simdgroup_float8x8 uTile;
            simdgroup_load(uTile, Uptr + mb * 8u * 64u + vc, 64ul);
            auto uEl = uTile.thread_elements();
            auto aEl = acc.thread_elements();
            uEl[0] -= aEl[0];
            uEl[1] -= aEl[1];
            uTile.thread_elements() = uEl;
            simdgroup_store(uTile, dSh + mb * 8u * 16u + vc, 16ul);
        } else {
            simdgroup_float8x8 acc;
            simdgroup_load(acc, Aptr + vc, 64ul);
            #pragma unroll
            for (uint kk = 0u; kk < 128u; kk += 8u) {
                simdgroup_float8x8 bTile, sTile;
                simdgroup_load(bTile, Bptr + kk, 128ul);
                simdgroup_load(sTile, sBand + vc * 128u + kk, 128ul, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, bTile, sTile, acc);
            }
            simdgroup_store(acc, oSh + vc, 16ul);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < L * 16u) {
            const uint rt = tid >> 4u;
            const uint vi = tid & 15u;
            outRawF32[((size_t)(ch * 8u + rt) * p.nVHeads + h) * 64u + vBase + vi] = oSh[tid];
        }

        const float gL = inDecayL[chIdx];
        const uint kBase = sg * 16u;
        #pragma unroll
        for (uint rb = 0u; rb < 2u; ++rb) {
            #pragma unroll
            for (uint ci = 0u; ci < 2u; ++ci) {
                const uint col = kBase + ci * 8u;
                simdgroup_float8x8 sAcc;
                simdgroup_load(sAcc, sBand + rb * 8u * 128u + col, 128ul);
                auto se = sAcc.thread_elements();
                se[0] *= gL;
                se[1] *= gL;
                sAcc.thread_elements() = se;
                #pragma unroll
                for (uint mb2 = 0u; mb2 < 3u; ++mb2) {
                    simdgroup_float8x8 dTile, kTile;
                    simdgroup_load(dTile, dSh + mb2 * 8u * 16u + rb * 8u, 16ul, ulong2(0, 0), true);
                    simdgroup_load(kTile, Kptr + mb2 * 8u * 128u + col, 128ul);
                    simdgroup_multiply_accumulate(sAcc, dTile, kTile, sAcc);
                }
                simdgroup_store(sAcc, sBand + rb * 8u * 128u + col, 128ul);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < 512u; i += 256u) {
        *(device float4*)(bandState + i * 4u) = *(threadgroup const float4*)(sBand + i * 4u);
    }
}
