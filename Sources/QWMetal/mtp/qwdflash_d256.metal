// qwdflash_d256.metal — 256-dim DFlash2 / DSpine RoPE + rotating KV write and GQA-shared KV attention.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_dflash_fwht.metalh"
using namespace metal;

constant bool FC_DRAFTER_ROTATED [[function_constant(236)]];

static inline void dflash_norm_rope_d256(
        device const half* inVec,
        device const half* weight,
        device const float* invFreq,
        device half* outVec,
        uint pos,
        float eps,
        uint lane) {
    float x[8];
    float acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        x[i] = float(inVec[lane + i * 32u]);
        acc = fma(x[i], x[i], acc);
    }
    const float rstd = rsqrt(simd_sum(acc) * (1.0f / 256.0f) + eps);
    float n[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        n[i] = x[i] * rstd * float(weight[lane + i * 32u]);
    }
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float angle = float(pos) * invFreq[lane + i * 32u];
        const float c = cos(angle), s = sin(angle);
        const float lo = n[i], hi = n[i + 4u];
        outVec[lane + i * 32u]        = half(lo * c - hi * s);
        outVec[lane + (i + 4u) * 32u] = half(hi * c + lo * s);
    }
}

// Context K norm + 256-dim RoPE + rotating KV cache write.
kernel void qwg_dflash_rope_kv_ctx_d256(
        device const half* kvCtxIn   [[buffer(0)]],
        device const half* wk        [[buffer(1)]],
        device const float* invFreq  [[buffer(2)]],
        device half* kCache          [[buffer(3)]],
        device half* vCache          [[buffer(4)]],
        constant uint& cacheOffset   [[buffer(5)]],
        constant float& eps          [[buffer(6)]],
        constant uint& maxCacheSize  [[buffer(7)]],
        constant uint& kvHeads       [[buffer(8)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]]) {
    const uint s = tg.x, h = tg.y, pos = cacheOffset + s;
    const uint slot = pos % maxCacheSize;
    const uint kvDim = kvHeads * 256u, kvInStride = kvDim * 2u;
    device const half* kh = kvCtxIn + (size_t)s * kvInStride + h * 256u;
    device const half* vh = kvCtxIn + (size_t)s * kvInStride + kvDim + h * 256u;
    device half* kDst = kCache + (size_t)slot * kvDim + h * 256u;
    device half* vDst = vCache + (size_t)slot * kvDim + h * 256u;
    dflash_norm_rope_d256(kh, wk, invFreq, kDst, pos, eps, lane);
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        vDst[lane + i * 32u] = vh[lane + i * 32u];
    }
}

// Proposal Q & K norm + 256-dim RoPE in-place on qkvProp.
kernel void qwg_dflash_rope_qk_prop_d256(
        device half* qkvProp         [[buffer(0)]],
        device const half* wq        [[buffer(1)]],
        device const half* wk        [[buffer(2)]],
        device const float* invFreq  [[buffer(3)]],
        constant uint& propOffset    [[buffer(4)]],
        constant float& eps          [[buffer(5)]],
        constant uint& qHeads        [[buffer(6)]],
        constant uint& kvHeads       [[buffer(7)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_threadgroup]]) {
    const uint m = tg.x;
    const bool isQ = tg.y < qHeads;
    const uint h = isQ ? tg.y : (tg.y - qHeads);
    const uint pos = propOffset + m;
    const uint qDim = qHeads * 256u, kvDim = kvHeads * 256u, qkvStride = qDim + 2u * kvDim;
    device half* vec = isQ ? (qkvProp + (size_t)m * qkvStride + h * 256u)
                           : (qkvProp + (size_t)m * qkvStride + qDim + h * 256u);
    dflash_norm_rope_d256(vec, isQ ? wq : wk, invFreq, vec, pos, eps, lane);
}

// 128-thread multi-warp GQA-shared KV attention for D=256 (4 KiB TG SRAM).
kernel void qwg_dflash_attn_d256(
        device const half* qkvProp   [[buffer(0)]],
        device const half* kCache    [[buffer(1)]],
        device const half* vCache    [[buffer(2)]],
        device half* out             [[buffer(3)]],
        constant uint& newOffset     [[buffer(4)]],
        constant uint& M             [[buffer(5)]],
        constant uint& maxCacheSize  [[buffer(6)]],
        constant uint& isCausal      [[buffer(7)]],
        constant uint& qHeads        [[buffer(8)]],
        constant uint& kvHeads       [[buffer(9)]],
        constant uint& validStart    [[buffer(10)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half shK[4][256];
    threadgroup half shV[4][256];
    const uint sg = tid >> 5u, lane = tid & 31u, rTile = sg, c4 = lane * 4u;
    const uint gqaRatio = max(1u, qHeads / max(1u, kvHeads));
    const uint kvh = tg.x, totalQ = gqaRatio * M, qIdxBase = tg.y * 4u, qIdx = qIdxBase + sg;
    const uint m = (gqaRatio > 0u) ? (qIdx / gqaRatio) : 0u;
    const uint qh = kvh * gqaRatio + (qIdx % gqaRatio);
    const bool validQ = (kvh < kvHeads) && (qIdx < totalQ) && (qh < qHeads);
    const uint qDim = qHeads * 256u, kvDim = kvHeads * 256u, qkvStride = qDim + 2u * kvDim;
    constexpr float scale = 0.0625f;

    float qv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (validQ) {
        device const half* qp = qkvProp + (size_t)m * qkvStride + qh * 256u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) qv[i] = float(qp[lane + i * 32u]) * scale;
    }

    float maxLogit = -3.4e38f, lsum = 0.0f;
    float ov[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    bool hasLogit = false;
    const uint absQ = newOffset + m;
    const uint myStartK = max(validStart, (absQ > maxCacheSize) ? (absQ - maxCacheSize) : 0u);
    const uint mMin = min(M > 0u ? (M - 1u) : 0u, qIdxBase / gqaRatio);
    const uint tgStartK = max(validStart, ((newOffset + mMin) > maxCacheSize) ? (newOffset + mMin - maxCacheSize) : 0u);

    uint tileSlot = (maxCacheSize > 0u) ? (tgStartK % maxCacheSize) : 0u;
    for (uint t0 = tgStartK; t0 < newOffset; t0 += 4u) {
        const uint kPosR = t0 + rTile;
        if (kPosR < newOffset) {
            uint rSlot = tileSlot + rTile;
            if (maxCacheSize >= 4u) { if (rSlot >= maxCacheSize) rSlot -= maxCacheSize; }
            else { rSlot = kPosR % maxCacheSize; }
            device const half* kBase = kCache + (size_t)rSlot * kvDim + kvh * 256u + c4;
            device const half* vBase = vCache + (size_t)rSlot * kvDim + kvh * 256u + c4;
            *(threadgroup half4*)(&shK[rTile][c4]) = *(device const half4*)kBase;
            *(threadgroup half4*)(&shK[rTile][c4 + 128u]) = *(device const half4*)(kBase + 128u);
            *(threadgroup half4*)(&shV[rTile][c4]) = *(device const half4*)vBase;
            *(threadgroup half4*)(&shV[rTile][c4 + 128u]) = *(device const half4*)(vBase + 128u);
        } else {
            *(threadgroup half4*)(&shK[rTile][c4]) = half4(0.0h);
            *(threadgroup half4*)(&shK[rTile][c4 + 128u]) = half4(0.0h);
            *(threadgroup half4*)(&shV[rTile][c4]) = half4(0.0h);
            *(threadgroup half4*)(&shV[rTile][c4 + 128u]) = half4(0.0h);
        }
        if (maxCacheSize >= 4u) { tileSlot += 4u; if (tileSlot >= maxCacheSize) tileSlot -= maxCacheSize; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (validQ) {
            float4 dot4;
            #pragma unroll
            for (uint u = 0u; u < 4u; ++u) {
                float dacc = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) dacc = fma(qv[i], float(shK[u][lane + i * 32u]), dacc);
                dot4[u] = dacc;
            }
            float4 s4 = simd_sum(dot4);
            const bool v0 = (t0 + 0u >= myStartK) && (t0 + 0u < newOffset);
            const bool v1 = (t0 + 1u >= myStartK) && (t0 + 1u < newOffset);
            const bool v2 = (t0 + 2u >= myStartK) && (t0 + 2u < newOffset);
            const bool v3 = (t0 + 3u >= myStartK) && (t0 + 3u < newOffset);
            if (!v0) s4.x = -3.4e38f;
            if (!v1) s4.y = -3.4e38f;
            if (!v2) s4.z = -3.4e38f;
            if (!v3) s4.w = -3.4e38f;
            const float blkMax = max(max(s4.x, s4.y), max(s4.z, s4.w));
            if (v0 || v1 || v2 || v3) {
                const float newMax = hasLogit ? max(maxLogit, blkMax) : blkMax;
                const float corr = hasLogit ? exp(maxLogit - newMax) : 0.0f;
                const float4 p4 = float4(v0 ? exp(s4.x - newMax) : 0.0f, v1 ? exp(s4.y - newMax) : 0.0f,
                                         v2 ? exp(s4.z - newMax) : 0.0f, v3 ? exp(s4.w - newMax) : 0.0f);
                lsum = lsum * corr + (p4.x + p4.y + p4.z + p4.w);
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) ov[i] *= corr;
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    const float pu = p4[u];
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) ov[i] = fma(pu, float(shV[u][lane + i * 32u]), ov[i]);
                }
                maxLogit = newMax;
                hasLogit = true;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint myPLimit = (isCausal != 0u) ? (m + 1u) : M;
    for (uint p0 = 0u; p0 < M; p0 += 4u) {
        const uint pIdxR = p0 + rTile;
        if (pIdxR < M) {
            device const half* pBase = qkvProp + (size_t)pIdxR * qkvStride + qDim + kvh * 256u + c4;
            *(threadgroup half4*)(&shK[rTile][c4]) = *(device const half4*)pBase;
            *(threadgroup half4*)(&shK[rTile][c4 + 128u]) = *(device const half4*)(pBase + 128u);
            *(threadgroup half4*)(&shV[rTile][c4]) = *(device const half4*)(pBase + kvDim);
            *(threadgroup half4*)(&shV[rTile][c4 + 128u]) = *(device const half4*)(pBase + kvDim + 128u);
        } else {
            *(threadgroup half4*)(&shK[rTile][c4]) = half4(0.0h);
            *(threadgroup half4*)(&shK[rTile][c4 + 128u]) = half4(0.0h);
            *(threadgroup half4*)(&shV[rTile][c4]) = half4(0.0h);
            *(threadgroup half4*)(&shV[rTile][c4 + 128u]) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (validQ) {
            float4 dot4;
            #pragma unroll
            for (uint u = 0u; u < 4u; ++u) {
                float dacc = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) dacc = fma(qv[i], float(shK[u][lane + i * 32u]), dacc);
                dot4[u] = dacc;
            }
            float4 s4 = simd_sum(dot4);
            const bool v0 = (p0 + 0u < myPLimit), v1 = (p0 + 1u < myPLimit);
            const bool v2 = (p0 + 2u < myPLimit), v3 = (p0 + 3u < myPLimit);
            if (!v0) s4.x = -3.4e38f;
            if (!v1) s4.y = -3.4e38f;
            if (!v2) s4.z = -3.4e38f;
            if (!v3) s4.w = -3.4e38f;
            const float blkMax = max(max(s4.x, s4.y), max(s4.z, s4.w));
            if (v0 || v1 || v2 || v3) {
                const float newMax = hasLogit ? max(maxLogit, blkMax) : blkMax;
                const float corr = hasLogit ? exp(maxLogit - newMax) : 0.0f;
                const float4 p4 = float4(v0 ? exp(s4.x - newMax) : 0.0f, v1 ? exp(s4.y - newMax) : 0.0f,
                                         v2 ? exp(s4.z - newMax) : 0.0f, v3 ? exp(s4.w - newMax) : 0.0f);
                lsum = lsum * corr + (p4.x + p4.y + p4.z + p4.w);
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) ov[i] *= corr;
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    const float pu = p4[u];
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) ov[i] = fma(pu, float(shV[u][lane + i * 32u]), ov[i]);
                }
                maxLogit = newMax;
                hasLogit = true;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!validQ) return;
    const float invL = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    device half* dst = out + (size_t)m * qDim + qh * 256u;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        half hi = half(ov[i] * invL);
        if (FC_DRAFTER_ROTATED) hi = dflash_simd_fwht32_always(hi, lane);
        dst[lane + i * 32u] = hi;
    }
}
