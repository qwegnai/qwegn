// qwemeans_coarse.metal — Capacity-balanced e-means (arXiv:2611.09501) macro-chunk
// clustering (1024 pools -> 64 CSR clusters) and shared radix/CSR prune+finalize stages.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_emeans_coarse.metalh"
using namespace metal;

// 1. qwg_emeans_cluster_1024: partitions each newly completed 1024-pool (4096-token)
// macro-chunk into 64 CSR clusters (56 balanced e-means + 8 max-residual outliers).
kernel void qwg_emeans_cluster_1024(device const half* pooledKeys   [[buffer(0)]],
                                    device half*       centroids    [[buffer(1)]],
                                    device ushort*     memberPools  [[buffer(2)]],
                                    device ushort2*    clusterSpans [[buffer(3)]],
                                    constant uint&     startMacro   [[buffer(4)]],
                                    constant uint&     numMacros    [[buffer(5)]],
                                    constant uint&     indexDim     [[buffer(6)]],
                                    uint tg  [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    if (tg >= numMacros) return;
    constexpr uint K_ALL = 64u, K_BASE = 56u, B = 128u, STEPS = 16u;
    const uint macroIdx = startMacro + tg;
    const uint basePool = macroIdx * 1024u;
    const uint64_t polarRmsByteOff = uint64_t(indexDim >> 9u) << 6u;
    const uint rawDim = indexDim & 0x1FFu;
    const uint dLim = min(rawDim, 128u);
    const bool vec4OK = ((rawDim & 3u) == 0u) && ((dLim & 15u) == 0u);
    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint cId = tid >> 2u, sub = tid & 3u;
    const uint subDim = dLim >> 2u, dBase = sub * subDim;
    const uint bId = tid >> 1u, halfSide = tid & 1u;
    const uint halfDim = dLim >> 1u, hBase = halfSide * halfDim;

    alignas(16) threadgroup half tgCent[64 * 128];
    threadgroup float       tgInvNorm[1024];
    threadgroup float       tgCountEma[64];
    threadgroup float       tgLastCount[64];
    threadgroup float       tgBias[64];
    threadgroup float       tgNorm2[64];
    threadgroup ushort      tgAssign[1024];
    threadgroup float       tgMaxSim[1024];
    threadgroup atomic_uint tgCnt[64];
    threadgroup ushort      tgOff[65];
    threadgroup float       sgVal[8];
    threadgroup uint        sgIdx[8];
    threadgroup uint        tgChosen;

    for (uint i = tid; i < 1024u; i += 256u) {
        const float n2 = emeans_pool_norm2(pooledKeys, polarRmsByteOff, basePool + i, dLim, rawDim, vec4OK);
        tgInvNorm[i] = (n2 > 1e-12f) ? rsqrt(n2) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float regSumEma[32];
    float regLastSum[32];
    const uint initPool = (cId * 197u + 13u) & 1023u;
    const float invInit = tgInvNorm[initPool];
    float initNorm2 = 0.0f;
    #pragma unroll
    for (uint d = 0u; d < 32u; d++) {
        regSumEma[d] = 0.0f;
        regLastSum[d] = 0.0f;
        if (d < subDim) {
            const float rawV = emeans_read_pool_elem(pooledKeys, polarRmsByteOff, basePool + initPool, dBase + d, rawDim);
            const float v = (cId < K_BASE) ? (rawV * invInit) : 0.0f;
            regSumEma[d] = v * 1e-5f;
            const half h = half(v);
            tgCent[cId * 128u + dBase + d] = h;
            const float hf = float(h);
            initNorm2 = fma(hf, hf, initNorm2);
        }
    }
    initNorm2 += simd_shuffle_xor(initNorm2, 1u);
    initNorm2 += simd_shuffle_xor(initNorm2, 2u);
    if (sub == 0u) {
        tgCountEma[cId] = 1e-5f;
        tgLastCount[cId] = 0.0f;
        tgBias[cId] = 0.0f;
        tgNorm2[cId] = initNorm2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0u; step < STEPS; step++) {
        if (tid < K_ALL) atomic_store_explicit(&tgCnt[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint poolIdx = ((bId + (step & 7u) * B) * 197u + (step >> 3u) * 37u) & 1023u;
        const float invB = tgInvNorm[poolIdx];
        float bestDist = 1e30f;
        uint bestJ = 0u;
        for (uint j = 0u; j < K_BASE; j += 4u) {
            float4 s = emeans_dot_cent4(pooledKeys, polarRmsByteOff, basePool + poolIdx, tgCent, j, hBase, halfDim, rawDim, invB, vec4OK);
            s.x += simd_shuffle_xor(s.x, 1u);
            s.y += simd_shuffle_xor(s.y, 1u);
            s.z += simd_shuffle_xor(s.z, 1u);
            s.w += simd_shuffle_xor(s.w, 1u);
            const float d0 = tgNorm2[j + 0u] - 2.0f * s.x;
            const float d1 = tgNorm2[j + 1u] - 2.0f * s.y;
            const float d2 = tgNorm2[j + 2u] - 2.0f * s.z;
            const float d3 = tgNorm2[j + 3u] - 2.0f * s.w;
            if (d0 < bestDist) { bestDist = d0; bestJ = j + 0u; }
            if (d1 < bestDist) { bestDist = d1; bestJ = j + 1u; }
            if (d2 < bestDist) { bestDist = d2; bestJ = j + 2u; }
            if (d3 < bestDist) { bestDist = d3; bestJ = j + 3u; }
        }
        if (halfSide == 0u) {
            tgAssign[bId] = ushort(bestJ);
            atomic_fetch_add_explicit(&tgCnt[bestJ], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float cosD = 0.5f * (1.0f + cos(3.14159265f * float(step) / float(STEPS)));
        const float alphaT = 0.45f * (0.1f + 0.9f * cosD);
        const float gammaT = 1.0f - alphaT;

        if (cId < K_BASE) {
            const float bCnt = float(atomic_load_explicit(&tgCnt[cId], memory_order_relaxed));
            const float newCnt = gammaT * tgCountEma[cId] + alphaT * bCnt;
            const float targetB = float(B) / float(K_BASE);
            if (sub == 0u) {
                tgCountEma[cId] = newCnt;
                tgBias[cId] += 0.025f * clamp((targetB - bCnt) / targetB, -1.5f, 1.5f);
                if (step >= (STEPS >> 1u)) tgLastCount[cId] += bCnt;
            }
            const float invCnt = 1.0f / max(newCnt, 1e-12f);
            float n2 = 0.0f;
            #pragma unroll
            for (uint blk = 0u; blk < 32u; blk += 8u) {
                if (blk < subDim) {
                    float bSum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    if (bCnt > 0.0f) {
                        for (uint b = 0u; b < B; b++) {
                            if (tgAssign[b] == cId) {
                                const uint pIdx = ((b + (step & 7u) * B) * 197u + (step >> 3u) * 37u) & 1023u;
                                const float invP = tgInvNorm[pIdx];
                                if (vec4OK) {
                                    const float scP = emeans_pool_rms(pooledKeys, polarRmsByteOff, basePool + pIdx) * invP;
                                    const uint d4a = (dBase + blk) >> 2u;
                                    const float4 v0 = emeans_read_pool_f4(pooledKeys, polarRmsByteOff, basePool + pIdx, d4a, rawDim, scP);
                                    bSum[0] += v0.x; bSum[1] += v0.y; bSum[2] += v0.z; bSum[3] += v0.w;
                                    if (blk + 4u < subDim) {
                                        const float4 v1 = emeans_read_pool_f4(pooledKeys, polarRmsByteOff, basePool + pIdx, d4a + 1u, rawDim, scP);
                                        bSum[4] += v1.x; bSum[5] += v1.y; bSum[6] += v1.z; bSum[7] += v1.w;
                                    }
                                } else {
                                    #pragma unroll
                                    for (uint k = 0u; k < 8u; k++) {
                                        if (blk + k < subDim) {
                                            bSum[k] += emeans_read_pool_elem(pooledKeys, polarRmsByteOff, basePool + pIdx, dBase + blk + k, rawDim) * invP;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    #pragma unroll
                    for (uint k = 0u; k < 8u; k++) {
                        if (blk + k < subDim) {
                            const uint d = blk + k;
                            regSumEma[d] = gammaT * regSumEma[d] + alphaT * bSum[k];
                            if (step >= (STEPS >> 1u)) regLastSum[d] += bSum[k];
                            const half ch = half(regSumEma[d] * invCnt);
                            tgCent[cId * 128u + dBase + d] = ch;
                            const float cf = float(ch);
                            n2 = fma(cf, cf, n2);
                        }
                    }
                }
            }
            n2 += simd_shuffle_xor(n2, 1u);
            n2 += simd_shuffle_xor(n2, 2u);
            if (sub == 0u) tgNorm2[cId] = n2 - tgBias[cId];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (((step + 1u) % 5u) == 0u && step < 12u) {
            if (cId < K_BASE && tgCountEma[cId] < 0.05f) {
                const uint rPool = (cId * 397u + step * 131u + 59u) & 1023u;
                const float invR = tgInvNorm[rPool];
                float n2 = 0.0f;
                #pragma unroll
                for (uint d = 0u; d < 32u; d++) {
                    if (d < subDim) {
                        const float xr = emeans_read_pool_elem(pooledKeys, polarRmsByteOff, basePool + rPool, dBase + d, rawDim);
                        const float rv = xr * invR;
                        regSumEma[d] = 0.5f * rv;
                        const half ch = half(rv);
                        tgCent[cId * 128u + dBase + d] = ch;
                        n2 = fma(float(ch), float(ch), n2);
                    }
                }
                n2 += simd_shuffle_xor(n2, 1u);
                n2 += simd_shuffle_xor(n2, 2u);
                if (sub == 0u) {
                    tgCountEma[cId] = 0.5f;
                    tgBias[cId] = 0.02f;
                    tgNorm2[cId] = n2 - 0.02f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (cId < K_BASE) {
        const bool useLast = (tgLastCount[cId] > 0.0f);
        const float denom = 1.0f / max(useLast ? tgLastCount[cId] : tgCountEma[cId], 1e-12f);
        float n2 = 0.0f;
        #pragma unroll
        for (uint d = 0u; d < 32u; d++) {
            if (d < subDim) {
                regSumEma[d] = (useLast ? regLastSum[d] : regSumEma[d]) * denom;
                n2 = fma(regSumEma[d], regSumEma[d], n2);
            }
        }
        n2 += simd_shuffle_xor(n2, 1u);
        n2 += simd_shuffle_xor(n2, 2u);
        const float invN = rsqrt(max(n2, 1e-12f));
        #pragma unroll
        for (uint d = 0u; d < 32u; d++) {
            if (d < subDim) {
                tgCent[cId * 128u + dBase + d] = half(regSumEma[d] * invN);
            }
        }
        if (sub == 0u) tgBias[cId] = 0.0f;
    } else if (sub == 0u) {
        tgBias[cId] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 1024u; i += 256u) {
        const float invI = tgInvNorm[i];
        if (invI == 0.0f) {
            tgMaxSim[i] = 2.0f;
        } else {
            float maxS = -1e30f;
            for (uint j = 0u; j < K_BASE; j += 4u) {
                const float4 s = emeans_dot_cent4(pooledKeys, polarRmsByteOff, basePool + i, tgCent, j, 0u, dLim, rawDim, 1.0f, vec4OK);
                maxS = max(maxS, max(max(s.x, s.y), max(s.z, s.w)));
            }
            tgMaxSim[i] = maxS * invI;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint o = 0u; o < (K_ALL - K_BASE); o++) {
        float minS = 1e30f;
        uint minI = tid;
        for (uint i = tid; i < 1024u; i += 256u) {
            const float s = tgMaxSim[i];
            if (s < minS || (s == minS && i < minI)) { minS = s; minI = i; }
        }
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float os = simd_shuffle_down(minS, off);
            const uint  oi = simd_shuffle_down(minI, off);
            if (os < minS || (os == minS && oi < minI)) { minS = os; minI = oi; }
        }
        if (lane == 0u) { sgVal[sg] = minS; sgIdx[sg] = minI; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float wS = sgVal[0]; uint wI = sgIdx[0];
            for (uint s = 1u; s < 8u; s++) {
                if (sgVal[s] < wS || (sgVal[s] == wS && sgIdx[s] < wI)) { wS = sgVal[s]; wI = sgIdx[s]; }
            }
            tgChosen = wI;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint outSlot = K_BASE + o;
        const uint winPool = tgChosen;
        const float invW = tgInvNorm[winPool];
        if (tid < dLim) {
            const float xw = emeans_read_pool_elem(pooledKeys, polarRmsByteOff, basePool + winPool, tid, rawDim);
            tgCent[outSlot * 128u + tid] = half(xw * invW);
        }
        if (tid == 0u) {
            tgMaxSim[winPool] = 2.0f;
            reinterpret_cast<threadgroup uint*>(tgCountEma)[outSlot] = winPool;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < 1024u; i += 256u) {
            if (tgMaxSim[i] <= 1.5f) {
                threadgroup const half* co = tgCent + outSlot * 128u;
                float dot = 0.0f;
                for (uint d = 0u; d < dLim; d++) {
                    const float xd = emeans_read_pool_elem(pooledKeys, polarRmsByteOff, basePool + i, d, rawDim);
                    dot = fma(xd, float(co[d]), dot);
                }
                tgMaxSim[i] = max(tgMaxSim[i], dot * tgInvNorm[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint pol = 0u; pol < 4u; pol++) {
        if (tid < K_ALL) atomic_store_explicit(&tgCnt[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < 1024u; i += 256u) {
            const float invI = tgInvNorm[i];
            float bestS = -1e30f;
            uint bestJ = 0u;
            for (uint j = 0u; j < K_ALL; j += 4u) {
                const float4 s = emeans_dot_cent4(pooledKeys, polarRmsByteOff, basePool + i, tgCent, j, 0u, dLim, rawDim, 1.0f, vec4OK);
                const float sc0 = s.x * invI + tgBias[j + 0u];
                const float sc1 = s.y * invI + tgBias[j + 1u];
                const float sc2 = s.z * invI + tgBias[j + 2u];
                const float sc3 = s.w * invI + tgBias[j + 3u];
                if (sc0 > bestS) { bestS = sc0; bestJ = j + 0u; }
                if (sc1 > bestS) { bestS = sc1; bestJ = j + 1u; }
                if (sc2 > bestS) { bestS = sc2; bestJ = j + 2u; }
                if (sc3 > bestS) { bestS = sc3; bestJ = j + 3u; }
            }
            tgAssign[i] = ushort(bestJ);
            atomic_fetch_add_explicit(&tgCnt[bestJ], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pol < 3u && tid < K_ALL) {
            const float eta = (pol == 0u) ? 0.04f : ((pol == 1u) ? 0.03f : 0.02f);
            const float c = float(atomic_load_explicit(&tgCnt[tid], memory_order_relaxed));
            if (tid < K_BASE) {
                tgBias[tid] += eta * clamp((17.5f - c) / 17.5f, -1.5f, 1.5f);
            } else if (c > 16.0f) {
                tgBias[tid] += eta * clamp((16.0f - c) / 16.0f, -1.5f, 0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Hard capacity rebalance (<= EMEANS_MAX_CLUSTER_CAP pools/cluster) on skewed macros.
    // Fast-path skips completely when balanced; overflow targets base slots 0..<K_BASE only.
    if (tid == 0u) {
        uint over = 0u;
        for (uint j = 0u; j < K_ALL; j++) {
            if (atomic_load_explicit(&tgCnt[j], memory_order_relaxed) > EMEANS_MAX_CLUSTER_CAP) {
                over = 1u;
                break;
            }
        }
        tgChosen = over;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tgChosen != 0u) {
        for (uint s = 0u; s < K_ALL; s++) {
            const uint srcCnt = atomic_load_explicit(&tgCnt[s], memory_order_relaxed);
            if (srcCnt <= EMEANS_MAX_CLUSTER_CAP) continue;
            const uint excess0 = srcCnt - EMEANS_MAX_CLUSTER_CAP;
            if (tid == 0u) {
                uint emptyCap = 0u;
                for (uint d = 0u; d < K_BASE; d++) {
                    if (d != s && atomic_load_explicit(&tgCnt[d], memory_order_relaxed) == 0u) {
                        emptyCap += EMEANS_MAX_CLUSTER_CAP;
                    }
                }
                tgChosen = (emptyCap < excess0) ? 1u : 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tgChosen != 0u) {
                if (cId < K_BASE) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (uint d = 0u; d < 32u; d++) {
                        if (d < subDim) {
                            dot = fma(float(tgCent[s * 128u + dBase + d]),
                                      float(tgCent[cId * 128u + dBase + d]), dot);
                        }
                    }
                    dot += simd_shuffle_xor(dot, 1u);
                    dot += simd_shuffle_xor(dot, 2u);
                    if (sub == 0u) tgBias[cId] = dot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (tid == 0u) {
                uint rem = excess0;
                const uint pinPool = (s >= K_BASE)
                    ? reinterpret_cast<threadgroup const uint*>(tgCountEma)[s]
                    : 0xFFFFFFFFu;
                const bool pinInSrc = (pinPool < 1024u) && (uint(tgAssign[pinPool]) == s);
                const uint keepOther = pinInSrc ? (EMEANS_MAX_CLUSTER_CAP - 1u) : EMEANS_MAX_CLUSTER_CAP;
                uint seenOther = 0u;
                uint scanI = 0u;
                while (rem > 0u) {
                    uint dst = K_BASE;
                    for (uint d = 0u; d < K_BASE; d++) {
                        if (d != s && atomic_load_explicit(&tgCnt[d], memory_order_relaxed) == 0u) {
                            dst = d;
                            break;
                        }
                    }
                    if (dst == K_BASE) {
                        float bestSim = -1e30f;
                        for (uint d = 0u; d < K_BASE; d++) {
                            if (d == s) continue;
                            const uint dc = atomic_load_explicit(&tgCnt[d], memory_order_relaxed);
                            if (dc < EMEANS_MAX_CLUSTER_CAP && tgBias[d] > bestSim) {
                                bestSim = tgBias[d];
                                dst = d;
                            }
                        }
                    }
                    if (dst == K_BASE) break;
                    const uint dstCnt = atomic_load_explicit(&tgCnt[dst], memory_order_relaxed);
                    const uint take = min(rem, EMEANS_MAX_CLUSTER_CAP - dstCnt);
                    uint moved = 0u;
                    while (moved < take && scanI < 1024u) {
                        if (uint(tgAssign[scanI]) == s && scanI != pinPool) {
                            if (seenOther < keepOther) {
                                seenOther++;
                            } else {
                                tgAssign[scanI] = ushort(dst);
                                moved++;
                            }
                        }
                        scanI++;
                    }
                    atomic_store_explicit(&tgCnt[dst], dstCnt + moved, memory_order_relaxed);
                    rem -= moved;
                    if (moved == 0u) break;
                }
                atomic_store_explicit(&tgCnt[s], EMEANS_MAX_CLUSTER_CAP + rem, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0u) {
        ushort run = 0u;
        for (uint j = 0u; j < K_ALL; j++) {
            tgOff[j] = run;
            const ushort cnt = ushort(atomic_load_explicit(&tgCnt[j], memory_order_relaxed));
            clusterSpans[uint64_t(macroIdx) * K_ALL + j] = ushort2(run, cnt);
            run += cnt;
        }
        tgOff[K_ALL] = run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup ushort* tgMem = reinterpret_cast<threadgroup ushort*>(tgMaxSim);
    if (tid < K_ALL) {
        ushort pos = tgOff[tid];
        device ushort* dstMem = memberPools + uint64_t(macroIdx) * 1024u;
        for (uint i = 0u; i < 1024u; i++) {
            if (tgAssign[i] == tid) {
                tgMem[pos] = ushort(i);
                dstMem[pos] = ushort(i);
                pos++;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ushort startM = tgOff[cId];
    const ushort countM = tgOff[cId + 1u] - startM;
    float meanSub[32];
    #pragma unroll
    for (uint d = 0u; d < 32u; d++) meanSub[d] = 0.0f;
    for (ushort k = 0u; k < countM; k++) {
        const uint pLocal = uint(tgMem[startM + k]);
        const float invP = tgInvNorm[pLocal];
        if (vec4OK) {
            const float scP = emeans_pool_rms(pooledKeys, polarRmsByteOff, basePool + pLocal) * invP;
            const uint subDim4 = subDim >> 2u, dBase4 = dBase >> 2u;
            for (uint d4 = 0u; d4 < subDim4; d4++) {
                const float4 v = emeans_read_pool_f4(pooledKeys, polarRmsByteOff, basePool + pLocal, dBase4 + d4, rawDim, scP);
                meanSub[d4 * 4u + 0u] += v.x;
                meanSub[d4 * 4u + 1u] += v.y;
                meanSub[d4 * 4u + 2u] += v.z;
                meanSub[d4 * 4u + 3u] += v.w;
            }
        } else {
            #pragma unroll
            for (uint d = 0u; d < 32u; d++) {
                if (d < subDim) {
                    meanSub[d] += emeans_read_pool_elem(pooledKeys, polarRmsByteOff, basePool + pLocal, dBase + d, rawDim) * invP;
                }
            }
        }
    }
    float mNorm2 = 0.0f;
    #pragma unroll
    for (uint d = 0u; d < 32u; d++) {
        if (d < subDim) {
            if (countM == 0u) meanSub[d] = float(tgCent[cId * 128u + dBase + d]);
            mNorm2 = fma(meanSub[d], meanSub[d], mNorm2);
        }
    }
    mNorm2 += simd_shuffle_xor(mNorm2, 1u);
    mNorm2 += simd_shuffle_xor(mNorm2, 2u);
    const float invM = rsqrt(max(mNorm2, 1e-12f));
    device half* dstC = centroids + uint64_t(macroIdx * K_ALL + cId) * rawDim + dBase;
    #pragma unroll
    for (uint d = 0u; d < 32u; d++) {
        if (d < subDim) dstC[d] = half(meanSub[d] * invM);
    }
}

// 2. Single-TG deterministic CSR candidate collection (fuses 2nd-byte radix + ascending tie-break + overflow flag).
kernel void qwg_emeans_collect(device const ushort*      memberPools  [[buffer(0)]],
                               device const ushort2*     clusterSpans [[buffer(1)]],
                               device const uint*        cScore       [[buffer(2)]],
                               device atomic_uint*       uHist        [[buffer(3)]],
                               device uint*              candState    [[buffer(4)]],
                               device uint*              candPools    [[buffer(5)]],
                               constant EmeansSelParams& p            [[buffer(6)]],
                               uint2 tg  [[threadgroup_position_in_grid]],
                               uint  tid [[thread_index_in_threadgroup]]) {
    const uint unit = tg.y;
    if (unit >= p.T || tg.x > 0u) return;
    const EmeansSelGeom g = emeans_sel_geom(p, unit);
    if (g.dense) return;
    if (p.probeClusters == 0u) {
        if (tid == 0u) {
            candState[unit * 2u] = min(g.numMiddle, p.candCap);
            candState[unit * 2u + 1u] = (g.numMiddle > p.candCap) ? 1u : 0u;
        }
        return;
    }

    threadgroup uint hist[256];
    threadgroup uint scanSum[8];
    threadgroup uint greaterAccum, chosenBin, sgTotal;
    threadgroup uint runningTies, runningCandCount;
    const uint sg = tid >> 5u, lane = tid & 31u;

    if (tid == 0u) {
        runningTies = 0u;
        runningCandCount = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (g.numClusters > 0u) {
        const uint hVal = atomic_load_explicit(&uHist[unit * 512u + tid], memory_order_relaxed);
        hist[tid] = hVal;
        const uint sgH = simd_sum(hVal);
        if (lane == 0u) scanSum[sg] = sgH;
        if (tid == 0u) { greaterAccum = 0u; chosenBin = 0u; sgTotal = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint totalHistPools = 0u;
        for (uint s = 0u; s < 8u; s++) totalHistPools += scanSum[s];
        uint targetPools = min(totalHistPools, max(g.probeEff * 12u, g.kEff + 512u));
        const uint safeTargetCap = (p.candCap > 1024u + EMEANS_MAX_CLUSTER_CAP)
            ? (p.candCap - 1024u - EMEANS_MAX_CLUSTER_CAP)
            : 0u;
        if (safeTargetCap >= g.kEff + 64u) targetPools = min(targetPools, safeTargetCap);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (targetPools > 0u) {
            emeans_pick_radix_bin(hist, scanSum, greaterAccum, chosenBin, sgTotal, targetPools, false, tid, sg, lane);
            const uint topByte = chosenBin << 24u;

            hist[tid] = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint b = tid; b < g.numClusters; b += 256u) {
                const uint u = cScore[uint64_t(unit) * p.clusterStride + b];
                if ((u & 0xFF000000u) == topByte && u != 0u) {
                    const uint spanCnt = uint(clusterSpans[b].y);
                    if (spanCnt > 0u) {
                        atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[(u >> 16u) & 0xFFu],
                                                  spanCnt, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            emeans_pick_radix_bin(hist, scanSum, greaterAccum, chosenBin, sgTotal, targetPools, true, tid, sg, lane);
            const uint thresh16 = topByte | (chosenBin << 16u);
            const uint safePoolBudget = (p.candCap > 1024u) ? (p.candCap - 1024u) : 0u;
            const bool takeAllTies = (sgTotal <= min(safePoolBudget, targetPools + 256u));
            const uint maxTiePools = (targetPools > greaterAccum) ? (targetPools - greaterAccum) : 0u;

            const uint numChunks = (g.numClusters + 255u) >> 8u;
            for (uint c = 0u; c < numChunks; c++) {
                const uint b = (c << 8u) + tid;
                const ushort2 span = (b < g.numClusters) ? clusterSpans[b] : ushort2(0u, 0u);
                const bool nonEmpty = (span.y > 0u);
                const uint u16 = nonEmpty ? (cScore[uint64_t(unit) * p.clusterStride + b] & 0xFFFF0000u) : 0u;
                const bool isGt = nonEmpty && (takeAllTies ? (u16 >= thresh16) : (u16 > thresh16));
                const bool isTie = nonEmpty && !takeAllTies && (u16 == thresh16) && (maxTiePools > 0u);

                const uint tieVal = isTie ? uint(span.y) : 0u;
                const uint tieRank = simd_prefix_exclusive_sum(tieVal);
                const uint tieSum = simd_sum(tieVal);
                if (lane == 0u) scanSum[sg] = tieSum;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint tieBase = runningTies;
                for (uint s = 0u; s < sg; s++) tieBase += scanSum[s];
                const bool keepTie = isTie && ((tieBase + tieRank) < maxTiePools);
                if (tid == 0u) {
                    uint chunkTies = 0u;
                    for (uint s = 0u; s < 8u; s++) chunkTies += scanSum[s];
                    runningTies += chunkTies;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint validCnt = 0u;
                const uint macroIdx = b >> 6u;
                const uint basePool = macroIdx * 1024u;
                device const ushort* mem = nonEmpty ? (memberPools + uint64_t(macroIdx) * 1024u + uint(span.x)) : nullptr;
                if (isGt || keepTie) {
                    for (ushort k = 0u; k < span.y; k++) {
                        const uint m = basePool + uint(mem[k]);
                        if (m >= g.minPool && m < g.middleEnd) validCnt++;
                    }
                }

                const uint candPrefix = simd_prefix_exclusive_sum(validCnt);
                const uint candSum = simd_sum(validCnt);
                if (lane == 0u) scanSum[sg] = candSum;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint slot0 = runningCandCount + candPrefix;
                for (uint s = 0u; s < sg; s++) slot0 += scanSum[s];
                if (validCnt > 0u && slot0 < p.candCap) {
                    uint w = 0u;
                    for (ushort k = 0u; k < span.y; k++) {
                        const uint m = basePool + uint(mem[k]);
                        if (m >= g.minPool && m < g.middleEnd) {
                            if (slot0 + w < p.candCap) candPools[uint64_t(unit) * p.candCap + slot0 + w] = m;
                            w++;
                        }
                    }
                }
                if (tid == 0u) {
                    uint chunkValid = 0u;
                    for (uint s = 0u; s < 8u; s++) chunkValid += scanSum[s];
                    runningCandCount += chunkValid;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    const uint tailStart = max(g.minPool, g.numMacros * 1024u);
    const uint tailLen = (g.middleEnd > tailStart) ? (g.middleEnd - tailStart) : 0u;
    const uint baseTail = runningCandCount;
    for (uint i = tid; i < tailLen; i += 256u) {
        if (baseTail + i < p.candCap) candPools[uint64_t(unit) * p.candCap + baseTail + i] = tailStart + i;
    }
    if (tid == 0u) {
        const uint totalValid = baseTail + tailLen;
        candState[unit * 2u] = min(totalValid, p.candCap);
        candState[unit * 2u + 1u] = (totalValid > p.candCap || totalValid < g.kEff) ? 1u : 0u;
    }
}

// 3. Final top-k radix selection + bitonic ascending pool writeout + zero-at-rest cleanup.
kernel void qwg_emeans_finalize(device int*               blockList  [[buffer(0)]],
                                device uint*              blockCount [[buffer(1)]],
                                device atomic_uint*       uHist      [[buffer(2)]],
                                device uint*              candState  [[buffer(3)]],
                                device const uint*        candPools  [[buffer(4)]],
                                device const uint*        candU      [[buffer(5)]],
                                constant EmeansSelParams& p          [[buffer(6)]],
                                uint unit [[threadgroup_position_in_grid]],
                                uint tid  [[thread_index_in_threadgroup]]) {
    if (unit >= p.T) return;
    const EmeansSelGeom g = emeans_sel_geom(p, unit);
    device int* outRow = blockList + uint64_t(g.qRow) * p.listStride;
    if (g.dense) {
        const bool expandGroups = (p.flags & 0x20u) != 0u;
        const uint emitCnt = expandGroups ? (p.pos0 + g.qRow + 1u) : g.totalBlocks;
        for (uint b = tid; b < emitCnt; b += 256u) outRow[b] = int(b);
        if (p.writeCount != 0u && tid == 0u) blockCount[g.qRow] = emitCnt;
        return;
    }

    const bool flatContig = (p.probeClusters == 0u && g.numMiddle <= p.candCap);
    const bool overflow = (candState[unit * 2u + 1u] != 0u) || (p.probeClusters == 0u && g.numMiddle > p.candCap);
    if (overflow) {
        atomic_store_explicit(&uHist[unit * 512u + tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&uHist[unit * 512u + 256u + tid], 0u, memory_order_relaxed);
        if (tid == 0u) candState[unit * 2u + 1u] = 1u;
        return;
    }

    constexpr uint MAX_KEEP = 2048u;
    threadgroup uint hist[256];
    threadgroup uint scanSum[8];
    threadgroup uint greaterAccum, chosenBin, sgTotal;
    threadgroup uint keep[MAX_KEEP];
    threadgroup atomic_uint gtSlot;

    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint nCand = flatContig ? g.numMiddle : min(candState[unit * 2u], p.candCap);
    const uint kTarget = min(min(g.kEff, nCand), MAX_KEEP);
    device const uint* cm = candPools + uint64_t(unit) * p.candCap;
    device const uint* cu = candU + uint64_t(unit) * p.candCap;

    uint nPow2 = 256u;
    while (nPow2 < kTarget) nPow2 <<= 1u;
    for (uint i = tid; i < nPow2; i += 256u) keep[i] = 0xFFFFFFFFu;
    if (tid == 0u) {
        greaterAccum = 0u; chosenBin = 0u; sgTotal = 0u;
        atomic_store_explicit(&gtSlot, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (kTarget > 0u) {
        uint threshU = 0u, mask = 0u;
        for (uint pass = 0u; pass < 4u; pass++) {
            const uint shift = 24u - (pass << 3u);
            hist[tid] = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < nCand; i += 256u) {
                const uint u = cu[i];
                if ((u & mask) == threshU) {
                    atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[(u >> shift) & 0xFFu], 1u,
                                              memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            emeans_pick_radix_bin(hist, scanSum, greaterAccum, chosenBin, sgTotal, kTarget,
                                  pass == 3u, tid, sg, lane);
            threshU |= (chosenBin << shift);
            mask |= (0xFFu << shift);
        }

        const uint needTies = kTarget - greaterAccum;
        const uint totalAtOrAbove = sgTotal;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint minTiePool = 0u;
        if (totalAtOrAbove > kTarget && needTies > 0u) {
            if (tid == 0u) greaterAccum = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tieMask = 0u;
            for (uint p2 = 0u; p2 < 3u; p2++) {
                const uint sh2 = 16u - (p2 << 3u);
                hist[tid] = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < nCand; i += 256u) {
                    if (cu[i] == threshU) {
                        const uint m = flatContig ? (g.minPool + i) : cm[i];
                        if ((m & tieMask) == minTiePool) {
                            atomic_fetch_add_explicit((threadgroup atomic_uint*)&hist[(m >> sh2) & 0xFFu], 1u,
                                                      memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                emeans_pick_radix_bin(hist, scanSum, greaterAccum, chosenBin, sgTotal, needTies,
                                      p2 == 2u, tid, sg, lane);
                minTiePool |= (chosenBin << sh2);
                tieMask |= (0xFFu << sh2);
            }
        }

        for (uint i = tid; i < nCand; i += 256u) {
            const uint u = cu[i];
            const uint m = flatContig ? (g.minPool + i) : cm[i];
            if (u > threshU || (u == threshU && needTies > 0u && m >= minTiePool)) {
                const uint s = atomic_fetch_add_explicit(&gtSlot, 1u, memory_order_relaxed);
                if (s < kTarget) keep[s] = m;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    emeans_sort_and_emit(outRow, blockCount, p, g, keep, kTarget, nPow2, tid);

    atomic_store_explicit(&uHist[unit * 512u + tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&uHist[unit * 512u + 256u + tid], 0u, memory_order_relaxed);
    if (tid < 2u) candState[unit * 2u + tid] = 0u;
}
