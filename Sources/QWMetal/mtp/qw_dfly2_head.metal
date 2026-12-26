// qw_dfly2_head.metal — DFly2.1 Tile16_W4A8_G128 Top-128 head shortlist & logit_correction kernels.
// Pure .standard basis; Metal 3.2 compatible; TG SRAM <= 18 KiB per kernel.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_w4a8_tile16.metalh"
using namespace metal;

struct DFlyHeadTopKChunkParams {
    uint B;
    uint V;
    uint K;
    uint topK;
    uint startSlot;
    uint numChunks;
    uint chunkTopK;
};

struct DFlyLCPrepZParams {
    uint  slot;
    uint  H;
    uint  embedIsBF16;
    float rmsEps;
};

struct DFlyLCScoreSlotParams {
    uint slot;
    uint H;
    uint rank;
    uint topK;
    uint outMode; // 0: bf16, 1: aq8_g32, 2: w4a8_g128
    uint hasConf;
};

static inline float qw_dfly_tile16_w4a8_row_dot_tg_f32(
    device const Tile16_W4A8_G128* W,
    uint row,
    uint K,
    threadgroup const float* xTG)
{
    const uint bTile = row >> 4u;
    const uint rm = row & 15u;
    const uint upper = (rm >= 8u) ? 1u : 0u;
    const uint fm = rm & 7u;
    const uint Kg = K >> 7u;
    device const Tile16_W4A8_G128* rowTiles = W + size_t(bTile) * Kg;
    float acc = 0.0f;
    for (uint g = 0u; g < Kg; ++g) {
        const half2 sb = rowTiles[g].sb[rm];
        const float sc = float(sb.x);
        const float off = float(sb.y);
        float gsum = 0.0f;
        const uint kBase = g << 7u;
        for (uint fnIdx = 0u; fnIdx < 4u; ++fnIdx) {
            const uint tl = ((fm & 4u) << 2u) | ((fnIdx & 2u) << 2u) | ((fm & 3u) << 1u) | (fnIdx & 1u);
            const uint fn = fnIdx << 2u;
            for (uint sub = 0u; sub < 4u; ++sub) {
                const uint2 qpair = rowTiles[g].qs[sub][tl];
                const uint word = (upper == 0u) ? qpair.x : qpair.y;
                const uint k0 = kBase + (sub << 5u) + fn;
                const uint k1 = k0 + 16u;
                gsum += (float((word >>  0u) & 0xFu) + off) * xTG[k0 + 0u];
                gsum += (float((word >>  8u) & 0xFu) + off) * xTG[k0 + 1u];
                gsum += (float((word >> 16u) & 0xFu) + off) * xTG[k0 + 2u];
                gsum += (float((word >> 24u) & 0xFu) + off) * xTG[k0 + 3u];
                gsum += (float((word >>  4u) & 0xFu) + off) * xTG[k1 + 0u];
                gsum += (float((word >> 12u) & 0xFu) + off) * xTG[k1 + 1u];
                gsum += (float((word >> 20u) & 0xFu) + off) * xTG[k1 + 2u];
                gsum += (float((word >> 28u) & 0xFu) + off) * xTG[k1 + 3u];
            }
        }
        acc += gsum * sc;
    }
    return acc;
}

template <uint SLOTS>
static inline void qw_dfly_head_topk_chunks_impl(
    device const half* h, device const Tile16_W4A8_G128* lmHead,
    device int* chunkIds, device float* chunkVals,
    constant DFlyHeadTopKChunkParams& p,
    uint chunk, uint ti, uint sg, uint lane, uint numSlots,
    threadgroup float tgVals[7][32], threadgroup int tgIds[7][32], threadgroup float tgBatch[7][128])
{
    const uint chunkTopK = min(32u, min(p.chunkTopK, p.V));
    const uint totalTiles = (p.V + 15u) >> 4u;
    const uint tilesPerChunk = (totalTiles + p.numChunks - 1u) / p.numChunks;
    const uint tStart = chunk * tilesPerChunk, tEnd = min(totalTiles, tStart + tilesPerChunk);
    const uint Kg = p.K >> 7u, qid = lane >> 2u;
    const uint fm = ((qid & 4u) | ((lane >> 1u) & 3u)), fn = ((qid & 2u) | (lane & 1u)) * 4u;
    #pragma unroll
    for (uint s = 0u; s < SLOTS; ++s) {
        if (ti < 32u) { tgVals[s][ti] = -INFINITY; tgIds[s][ti] = -1; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint tBase = tStart; tBase < tEnd; tBase += 8u) {
        const uint bTile = tBase + sg;
        if (bTile < tEnd && Kg > 0u) {
            device const Tile16_W4A8_G128* wRowTile = lmHead + size_t(bTile) * Kg;
            float acc0[SLOTS], acc1[SLOTS];
            #pragma unroll
            for (uint s = 0u; s < SLOTS; ++s) { acc0[s] = 0.0f; acc1[s] = 0.0f; }
            uint2 w4[4];
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) w4[sub] = wRowTile[0].qs[sub][lane];
            half2 sb0 = wRowTile[0].sb[fm], sb1 = wRowTile[0].sb[fm + 8u];
            _Pragma("clang loop unroll(disable)")
            for (uint g = 0u; g < Kg; ++g) {
                uint2 nw4[4]; half2 nsb0 = sb0, nsb1 = sb1;
                if ((g + 1u) < Kg) {
                    #pragma unroll
                    for (uint sub = 0u; sub < 4u; ++sub) nw4[sub] = wRowTile[g + 1u].qs[sub][lane];
                    nsb0 = wRowTile[g + 1u].sb[fm]; nsb1 = wRowTile[g + 1u].sb[fm + 8u];
                }
                float d0[SLOTS], d1[SLOTS], xs[SLOTS];
                #pragma unroll
                for (uint s = 0u; s < SLOTS; ++s) { d0[s] = 0.0f; d1[s] = 0.0f; xs[s] = 0.0f; }
                const size_t gOff = size_t(g) * 128u + fn;
                #pragma unroll
                for (uint sub = 0u; sub < 4u; ++sub) {
                    const float4 w0Lo = float4(as_type<uchar4>(w4[sub].x & 0x0F0F0F0Fu));
                    const float4 w0Hi = float4(as_type<uchar4>((w4[sub].x >> 4u) & 0x0F0F0F0Fu));
                    const float4 w1Lo = float4(as_type<uchar4>(w4[sub].y & 0x0F0F0F0Fu));
                    const float4 w1Hi = float4(as_type<uchar4>((w4[sub].y >> 4u) & 0x0F0F0F0Fu));
                    const size_t xOff = gOff + (sub << 5u);
                    #pragma unroll
                    for (uint s = 0u; s < SLOTS; ++s) {
                        if (s < numSlots) {
                            device const half* xh = h + size_t(p.startSlot + s) * p.K + xOff;
                            const float4 xLo = float4(*(device const half4*)(xh));
                            const float4 xHi = float4(*(device const half4*)(xh + 16u));
                            xs[s] += (xLo.x + xLo.y) + (xLo.z + xLo.w) + (xHi.x + xHi.y) + (xHi.z + xHi.w);
                            d0[s] += dot(w0Lo, xLo) + dot(w0Hi, xHi);
                            d1[s] += dot(w1Lo, xLo) + dot(w1Hi, xHi);
                        }
                    }
                }
                const float s0x = float(sb0.x), s0y = float(sb0.y), s1x = float(sb1.x), s1y = float(sb1.y);
                #pragma unroll
                for (uint s = 0u; s < SLOTS; ++s) {
                    acc0[s] = fma(fma(s0y, xs[s], d0[s]), s0x, acc0[s]);
                    acc1[s] = fma(fma(s1y, xs[s], d1[s]), s1x, acc1[s]);
                }
                #pragma unroll
                for (uint sub = 0u; sub < 4u; ++sub) w4[sub] = nw4[sub];
                sb0 = nsb0; sb1 = nsb1;
            }
            const uint r0 = (bTile << 4u) + fm, r1 = r0 + 8u;
            #pragma unroll
            for (uint s = 0u; s < SLOTS; ++s) {
                acc0[s] += simd_shuffle_xor(acc0[s], ushort(1)); acc0[s] += simd_shuffle_xor(acc0[s], ushort(8));
                acc1[s] += simd_shuffle_xor(acc1[s], ushort(1)); acc1[s] += simd_shuffle_xor(acc1[s], ushort(8));
                if (fn == 0u && s < numSlots) {
                    tgBatch[s][sg * 16u + fm] = (r0 < p.V) ? acc0[s] : -INFINITY;
                    tgBatch[s][sg * 16u + fm + 8u] = (r1 < p.V) ? acc1[s] : -INFINITY;
                }
            }
        } else if (fn == 0u) {
            #pragma unroll
            for (uint s = 0u; s < SLOTS; ++s) {
                tgBatch[s][sg * 16u + fm] = -INFINITY;
                tgBatch[s][sg * 16u + fm + 8u] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < numSlots) {
            const uint rowBase = tBase << 4u;
            const uint batchCount = min(128u, (p.V > rowBase) ? (p.V - rowBase) : 0u);
            const float thresh = tgVals[sg][chunkTopK - 1u];
            const int threshId = tgIds[sg][chunkTopK - 1u];
            bool qual = false;
            #pragma unroll
            for (uint off = 0u; off < 128u; off += 32u) {
                const uint idx = lane + off;
                if (idx < batchCount) {
                    const float sc = tgBatch[sg][idx];
                    const int r = int(rowBase + idx);
                    if (sc > thresh || (sc == thresh && r < threshId)) qual = true;
                }
            }
            if (simd_any(qual) && lane == 0u) {
                for (uint i = 0u; i < batchCount; ++i) {
                    const float sc = tgBatch[sg][i];
                    const int r = int(rowBase + i);
                    if (sc > tgVals[sg][chunkTopK - 1u] || (sc == tgVals[sg][chunkTopK - 1u] && r < tgIds[sg][chunkTopK - 1u])) {
                        uint pos = chunkTopK - 1u;
                        while (pos > 0u && (sc > tgVals[sg][pos - 1u] || (sc == tgVals[sg][pos - 1u] && r < tgIds[sg][pos - 1u]))) {
                            tgVals[sg][pos] = tgVals[sg][pos - 1u];
                            tgIds[sg][pos] = tgIds[sg][pos - 1u];
                            --pos;
                        }
                        tgVals[sg][pos] = sc;
                        tgIds[sg][pos] = r;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ti < chunkTopK) {
        #pragma unroll
        for (uint s = 0u; s < SLOTS; ++s) {
            if (s < numSlots) {
                const size_t oBase = ((size_t)s * p.numChunks + chunk) * p.chunkTopK;
                chunkIds[oBase + ti] = tgIds[s][ti];
                chunkVals[oBase + ti] = tgVals[s][ti];
            }
        }
    }
}

kernel void qwg_head_w4a8_g128_topk_chunks(
    device const half* h [[buffer(0)]], device const Tile16_W4A8_G128* lmHead [[buffer(1)]],
    device int* chunkIds [[buffer(2)]], device float* chunkVals [[buffer(3)]],
    constant DFlyHeadTopKChunkParams& p [[buffer(4)]],
    uint chunk [[threadgroup_position_in_grid]], uint ti [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const uint numSlots = min(7u, (p.B > p.startSlot) ? (p.B - p.startSlot) : 0u);
    if (chunk >= p.numChunks || numSlots == 0u) return;
    threadgroup float tgVals[7][32]; threadgroup int tgIds[7][32]; threadgroup float tgBatch[7][128];
    if (numSlots <= 3u) qw_dfly_head_topk_chunks_impl<3u>(h, lmHead, chunkIds, chunkVals, p, chunk, ti, sg, lane, numSlots, tgVals, tgIds, tgBatch);
    else qw_dfly_head_topk_chunks_impl<7u>(h, lmHead, chunkIds, chunkVals, p, chunk, ti, sg, lane, numSlots, tgVals, tgIds, tgBatch);
}

// 256-thread parallel Top-128 extraction over <= 2048 chunk winners (serial fallback above 2048).
kernel void qwg_head_w4a8_g128_topk_merge(
    device const int*                      chunkIds  [[buffer(0)]],
    device const float*                    chunkVals [[buffer(1)]],
    device int*                            candIds   [[buffer(2)]],
    device float*                          candVals  [[buffer(3)]],
    constant DFlyHeadTopKChunkParams&      p         [[buffer(4)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint ti   [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint slotIdx = tg;
    if (p.startSlot + slotIdx >= p.B) return;
    const uint topK = min(128u, min(p.topK, p.V));
    const uint total = p.numChunks * p.chunkTopK;
    const size_t inBase = (size_t)slotIdx * total;
    const size_t oBase = (size_t)slotIdx * p.topK;

    if (total <= 2048u) {
        threadgroup float tgAllVals[2048];
        threadgroup int   tgAllIds[2048];
        threadgroup float tgSGVal[8];
        threadgroup int   tgSGId[8];
        threadgroup uint  tgSGPos[8];
        for (uint i = ti; i < total; i += 256u) {
            const int cid = chunkIds[inBase + i];
            tgAllIds[i] = cid;
            tgAllVals[i] = (cid >= 0) ? chunkVals[inBase + i] : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < topK; ++k) {
            float bestV = -INFINITY;
            int bestId = 0x7FFFFFFF;
            uint bestPos = 0u;
            for (uint i = ti; i < total; i += 256u) {
                const int id = tgAllIds[i];
                if (id < 0) continue;
                const float v = tgAllVals[i];
                if (v > bestV || (v == bestV && id < bestId)) {
                    bestV = v;
                    bestId = id;
                    bestPos = i;
                }
            }
            #pragma unroll
            for (ushort off = 16u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_xor(bestV, off);
                const int oi = simd_shuffle_xor(bestId, off);
                const uint op = simd_shuffle_xor(bestPos, off);
                if (ov > bestV || (ov == bestV && oi < bestId)) {
                    bestV = ov;
                    bestId = oi;
                    bestPos = op;
                }
            }
            if (lane == 0u) {
                tgSGVal[sg] = bestV;
                tgSGId[sg] = bestId;
                tgSGPos[sg] = bestPos;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ti == 0u) {
                float gv = tgSGVal[0];
                int gi = tgSGId[0];
                uint gp = tgSGPos[0];
                for (uint q = 1u; q < 8u; ++q) {
                    const float qv = tgSGVal[q];
                    const int qi = tgSGId[q];
                    if (qv > gv || (qv == gv && qi < gi)) {
                        gv = qv;
                        gi = qi;
                        gp = tgSGPos[q];
                    }
                }
                const bool valid = (gi < 0x7FFFFFFF) && isfinite(gv);
                candIds[oBase + k] = valid ? gi : -1;
                candVals[oBase + k] = valid ? gv : -INFINITY;
                if (valid) {
                    tgAllIds[gp] = -1;
                    tgAllVals[gp] = -INFINITY;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    threadgroup float tgVals[128];
    threadgroup int   tgIds[128];
    if (ti < 128u) { tgVals[ti] = -INFINITY; tgIds[ti] = -1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti == 0u) {
        for (uint i = 0u; i < total; ++i) {
            const int cid = chunkIds[inBase + i];
            if (cid < 0) continue;
            const float sc = chunkVals[inBase + i];
            if (sc > tgVals[topK - 1u] || (sc == tgVals[topK - 1u] && cid < tgIds[topK - 1u])) {
                uint pos = topK - 1u;
                while (pos > 0u && (sc > tgVals[pos - 1u] || (sc == tgVals[pos - 1u] && cid < tgIds[pos - 1u]))) {
                    tgVals[pos] = tgVals[pos - 1u];
                    tgIds[pos] = tgIds[pos - 1u];
                    --pos;
                }
                tgVals[pos] = sc;
                tgIds[pos] = cid;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti < topK) {
        candIds[oBase + ti] = tgIds[ti];
        candVals[oBase + ti] = tgVals[ti];
    }
}

kernel void qwg_dfly_lc_prep_z(
    device const half*              h           [[buffer(0)]],
    device const void*              embedTokens [[buffer(1)]],
    device const int*               prevTok     [[buffer(2)]],
    device const half*              hNorm       [[buffer(3)]],
    device const half*              eNorm       [[buffer(4)]],
    device half*                    zOut        [[buffer(5)]],
    constant DFlyLCPrepZParams&     p           [[buffer(6)]],
    uint ti   [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tgRed[8];
    const uint prev = uint(prevTok[0]);
    device const half* hs = h + (size_t)p.slot * p.H;
    float ssH = 0.0f, ssE = 0.0f;
    for (uint d = ti; d < p.H; d += 256u) {
        const float hv = float(hs[d]);
        ssH += hv * hv;
        float ev;
        if (p.embedIsBF16 != 0u) {
            const ushort bits = ((device const ushort*)embedTokens)[(size_t)prev * p.H + d];
            ev = as_type<float>(uint(bits) << 16u);
        } else {
            ev = float(((device const half*)embedTokens)[(size_t)prev * p.H + d]);
        }
        ssE += ev * ev;
    }
    const float rH = simd_sum(ssH);
    if (lane == 0u) tgRed[sg] = rH;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totH = 0.0f;
    for (uint i = 0u; i < 8u; ++i) totH += tgRed[i];
    const float rstdH = rsqrt(totH / float(p.H) + p.rmsEps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rE = simd_sum(ssE);
    if (lane == 0u) tgRed[sg] = rE;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float totE = 0.0f;
    for (uint i = 0u; i < 8u; ++i) totE += tgRed[i];
    const float rstdE = rsqrt(totE / float(p.H) + p.rmsEps);
    for (uint d = ti; d < p.H; d += 256u) {
        zOut[d] = half(float(hs[d]) * rstdH * float(hNorm[d]));
        float ev;
        if (p.embedIsBF16 != 0u) {
            const ushort bits = ((device const ushort*)embedTokens)[(size_t)prev * p.H + d];
            ev = as_type<float>(uint(bits) << 16u);
        } else {
            ev = float(((device const half*)embedTokens)[(size_t)prev * p.H + d]);
        }
        zOut[p.H + d] = half(ev * rstdE * float(eNorm[d]));
    }
}

kernel void qwg_dfly_lc_score_slot(
    device const half*              h         [[buffer(0)]],
    device const half*              uVec      [[buffer(1)]],
    device const float*             slotScale [[buffer(2)]],
    device const uchar*             outProj   [[buffer(3)]],
    device const int*               candIds   [[buffer(4)]],
    device const float*             candVals  [[buffer(5)]],
    device const float*             confW     [[buffer(6)]],
    device const float*             confB     [[buffer(7)]],
    device int*                     prevTok   [[buffer(8)]],
    device int*                     draftOut  [[buffer(9)]],
    device float*                   confOut   [[buffer(10)]],
    constant DFlyLCScoreSlotParams& p         [[buffer(11)]],
    uint ti   [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint topK = min(128u, p.topK);
    const uint s = p.slot;
    threadgroup float tgU[256];
    threadgroup float tgScores[128];
    threadgroup float tgRed[8];

    for (uint r = ti; r < p.rank; r += 256u) tgU[r] = float(uVec[r]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t cBase = (size_t)(s - 1u) * p.topK;
    const float ss = slotScale[s - 1u];
    if (ti < topK) {
        const int vidI = candIds[cBase + ti];
        float delta = 0.0f;
        if (vidI >= 0) {
            const uint vid = uint(vidI);
            if (p.outMode == 0u) {
                device const ushort* row = (device const ushort*)outProj + (size_t)vid * p.rank;
                for (uint r = 0u; r < p.rank; ++r) {
                    delta += as_type<float>(uint(row[r]) << 16u) * tgU[r];
                }
            } else if (p.outMode == 1u) {
                const uint nGroups = p.rank >> 5u;
                device const uchar* rowPtr = outProj + (size_t)vid * nGroups * 36u;
                for (uint g = 0u; g < nGroups; ++g) {
                    device const uchar* gp = rowPtr + g * 36u;
                    const float sc = float(*(device const half*)gp);
                    const float bi = float(*(device const half*)(gp + 2u));
                    device const uchar* qs = gp + 4u;
                    float gsum = 0.0f;
                    for (uint j = 0u; j < 32u; ++j) {
                        gsum += fma(float(qs[j]), sc, bi) * tgU[g * 32u + j];
                    }
                    delta += gsum;
                }
            } else {
                delta = qw_dfly_tile16_w4a8_row_dot_tg_f32((device const Tile16_W4A8_G128*)outProj, vid, p.rank, tgU);
            }
        }
        tgScores[ti] = candVals[cBase + ti] + ss * delta;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ti == 0u) {
        uint best = 0u;
        float bestV = tgScores[0];
        for (uint j = 1u; j < topK; ++j) {
            if (tgScores[j] > bestV) { bestV = tgScores[j]; best = j; }
        }
        const int chosen = candIds[cBase + best];
        draftOut[s - 1u] = chosen;
        prevTok[0] = chosen;
    }

    if (p.hasConf != 0u) {
        device const half* hs = h + (size_t)s * p.H;
        float cAcc = 0.0f;
        for (uint d = ti; d < p.H; d += 256u) cAcc += confW[d] * float(hs[d]);
        for (uint r = ti; r < p.rank; r += 256u) cAcc += confW[p.H + r] * tgU[r];
        const float cSG = simd_sum(cAcc);
        if (lane == 0u) tgRed[sg] = cSG;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ti == 0u) {
            float tot = confB[0];
            for (uint i = 0u; i < 8u; ++i) tot += tgRed[i];
            confOut[s - 1u] = 1.0f / (1.0f + exp(-tot));
        }
    }
}
