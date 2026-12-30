// qwemeans_coarse_wide.metal — Wide-dim (128 < indexDim <= 256) capacity-balanced
// e-means macro-chunk clustering (512 threads, L1-resident working centroids).
#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_emeans_coarse.metalh"
using namespace metal;

kernel void qwg_emeans_cluster_1024_wide(device const half* pooledKeys   [[buffer(0)]],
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
    const uint dLim = min(rawDim, 256u);
    const bool vec4OK = ((rawDim & 3u) == 0u) && ((dLim & 3u) == 0u);
    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint cId = tid >> 3u, sub = tid & 7u;
    const uint subDim = (dLim + 7u) >> 3u, dBase = sub * subDim;
    const uint subEnd = min(dBase + subDim, dLim);
    const uint subLen = (dBase < subEnd) ? (subEnd - dBase) : 0u;
    const uint bId = tid >> 2u, qSub = tid & 3u;
    const uint qSubDim = (dLim + 3u) >> 2u, qBase = qSub * qSubDim;
    const uint qEnd = min(qBase + qSubDim, dLim);
    const uint qLen = (qBase < qEnd) ? (qEnd - qBase) : 0u;

    threadgroup float       tgInvNorm[1024];
    threadgroup float       tgCountEma[64];
    threadgroup float       tgBias[64];
    threadgroup ushort      tgAssign[1024];
    threadgroup float       tgMaxSim[1024];
    threadgroup float*      tgLastCount = tgMaxSim;
    threadgroup float*      tgNorm2 = tgMaxSim + 64u;
    threadgroup atomic_uint tgCnt[64];
    threadgroup ushort      tgOff[65];
    threadgroup float       sgVal[16];
    threadgroup uint        sgIdx[16];
    threadgroup uint        tgChosen;

    device half* workCent = centroids + uint64_t(macroIdx * K_ALL) * rawDim;
    for (uint i = tid; i < 1024u; i += 512u) {
        const float n2 = emeans_pool_norm2(pooledKeys, polarRmsByteOff, basePool + i, dLim, rawDim, vec4OK);
        tgInvNorm[i] = (n2 > 1e-12f) ? rsqrt(n2) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float regSumEma[32];
    float regLastSum[32];
    const uint initPool = (cId * 197u + 13u) & 1023u;
    const float invInit = tgInvNorm[initPool];
    float initNorm2 = 0.0f;
    for (uint d = 0u; d < subLen; d++) {
        const float rawV = emeans_read_pool_elem(pooledKeys, polarRmsByteOff, basePool + initPool, dBase + d, rawDim);
        const float v = (cId < K_BASE) ? (rawV * invInit) : 0.0f;
        regSumEma[d] = v * 1e-5f;
        regLastSum[d] = 0.0f;
        const half h = half(v);
        workCent[cId * rawDim + dBase + d] = h;
        initNorm2 = fma(float(h), float(h), initNorm2);
    }
    initNorm2 += simd_shuffle_xor(initNorm2, 1u);
    initNorm2 += simd_shuffle_xor(initNorm2, 2u);
    initNorm2 += simd_shuffle_xor(initNorm2, 4u);
    if (sub == 0u) {
        tgCountEma[cId] = 1e-5f;
        tgLastCount[cId] = 0.0f;
        tgBias[cId] = 0.0f;
        tgNorm2[cId] = initNorm2;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint step = 0u; step < STEPS; step++) {
        if (tid < K_ALL) atomic_store_explicit(&tgCnt[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint poolIdx = ((bId + (step & 7u) * B) * 197u + (step >> 3u) * 37u) & 1023u;
        const float invB = tgInvNorm[poolIdx];
        float bestDist = 1e30f;
        uint bestJ = 0u;
        for (uint j = 0u; j < K_BASE; j++) {
            float dot = 0.0f;
            device const half* cj = workCent + j * rawDim + qBase;
            for (uint d = 0u; d < qLen; d++) {
                const float xv = emeans_read_pool_elem(pooledKeys, polarRmsByteOff, basePool + poolIdx, qBase + d, rawDim);
                dot = fma(xv * invB, float(cj[d]), dot);
            }
            dot += simd_shuffle_xor(dot, 1u);
            dot += simd_shuffle_xor(dot, 2u);
            const float dist = tgNorm2[j] - 2.0f * dot;
            if (dist < bestDist) { bestDist = dist; bestJ = j; }
        }
        if (qSub == 0u) {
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
            for (uint chunk0 = 0u; chunk0 < subLen; chunk0 += 16u) {
                const uint cLen = min(16u, subLen - chunk0);
                float bSum[16];
                for (uint d = 0u; d < cLen; d++) bSum[d] = 0.0f;
                if (bCnt > 0.0f) {
                    for (uint b = 0u; b < B; b++) {
                        if (tgAssign[b] == cId) {
                            const uint pIdx = ((b + (step & 7u) * B) * 197u + (step >> 3u) * 37u) & 1023u;
                            const float invP = tgInvNorm[pIdx];
                            for (uint d = 0u; d < cLen; d++) {
                                bSum[d] += emeans_read_pool_elem(pooledKeys, polarRmsByteOff, basePool + pIdx, dBase + chunk0 + d, rawDim) * invP;
                            }
                        }
                    }
                }
                for (uint d = 0u; d < cLen; d++) {
                    const uint di = chunk0 + d;
                    regSumEma[di] = gammaT * regSumEma[di] + alphaT * bSum[d];
                    if (step >= (STEPS >> 1u)) regLastSum[di] += bSum[d];
                    const half ch = half(regSumEma[di] * invCnt);
                    workCent[cId * rawDim + dBase + di] = ch;
                    n2 = fma(float(ch), float(ch), n2);
                }
            }
            n2 += simd_shuffle_xor(n2, 1u);
            n2 += simd_shuffle_xor(n2, 2u);
            n2 += simd_shuffle_xor(n2, 4u);
            if (sub == 0u) tgNorm2[cId] = n2 - tgBias[cId];
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        if (((step + 1u) % 5u) == 0u && step < 12u) {
            if (cId < K_BASE && tgCountEma[cId] < 0.05f) {
                const uint rPool = (cId * 397u + step * 131u + 59u) & 1023u;
                const float invR = tgInvNorm[rPool];
                float n2 = 0.0f;
                for (uint d = 0u; d < subLen; d++) {
                    const float rv = emeans_read_pool_elem(pooledKeys, polarRmsByteOff, basePool + rPool, dBase + d, rawDim) * invR;
                    regSumEma[d] = 0.5f * rv;
                    const half ch = half(rv);
                    workCent[cId * rawDim + dBase + d] = ch;
                    n2 = fma(float(ch), float(ch), n2);
                }
                n2 += simd_shuffle_xor(n2, 1u);
                n2 += simd_shuffle_xor(n2, 2u);
                n2 += simd_shuffle_xor(n2, 4u);
                if (sub == 0u) {
                    tgCountEma[cId] = 0.5f;
                    tgBias[cId] = 0.02f;
                    tgNorm2[cId] = n2 - 0.02f;
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }

    if (cId < K_BASE) {
        const bool useLast = (tgLastCount[cId] > 0.0f);
        const float denom = 1.0f / max(useLast ? tgLastCount[cId] : tgCountEma[cId], 1e-12f);
        float n2 = 0.0f;
        float vals[32];
        for (uint d = 0u; d < subLen; d++) {
            vals[d] = (useLast ? regLastSum[d] : regSumEma[d]) * denom;
            n2 = fma(vals[d], vals[d], n2);
        }
        n2 += simd_shuffle_xor(n2, 1u);
        n2 += simd_shuffle_xor(n2, 2u);
        n2 += simd_shuffle_xor(n2, 4u);
        const float invN = rsqrt(max(n2, 1e-12f));
        for (uint d = 0u; d < subLen; d++) {
            workCent[cId * rawDim + dBase + d] = half(vals[d] * invN);
        }
        if (sub == 0u) tgBias[cId] = 0.0f;
    } else if (sub == 0u) {
        tgBias[cId] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint i = tid; i < 1024u; i += 512u) {
        const float invI = tgInvNorm[i];
        if (invI == 0.0f) {
            tgMaxSim[i] = 2.0f;
        } else {
            float maxS = -1e30f;
            for (uint j = 0u; j < K_BASE; j++) {
                device const half* cj = workCent + j * rawDim;
                float dot = 0.0f;
                for (uint d = 0u; d < dLim; d++) {
                    dot = fma(emeans_read_pool_elem(pooledKeys, polarRmsByteOff, basePool + i, d, rawDim), float(cj[d]), dot);
                }
                maxS = max(maxS, dot);
            }
            tgMaxSim[i] = maxS * invI;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint o = 0u; o < (K_ALL - K_BASE); o++) {
        float minS = 1e30f;
        uint minI = tid;
        for (uint i = tid; i < 1024u; i += 512u) {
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
            for (uint s = 1u; s < 16u; s++) {
                if (sgVal[s] < wS || (sgVal[s] == wS && sgIdx[s] < wI)) { wS = sgVal[s]; wI = sgIdx[s]; }
            }
            tgChosen = wI;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint outSlot = K_BASE + o;
        const uint winPool = tgChosen;
        const float invW = tgInvNorm[winPool];
        if (tid < dLim) {
            workCent[outSlot * rawDim + tid] = half(emeans_read_pool_elem(pooledKeys, polarRmsByteOff, basePool + winPool, tid, rawDim) * invW);
        }
        if (tid == 0u) {
            tgMaxSim[winPool] = 2.0f;
            reinterpret_cast<threadgroup uint*>(tgCountEma)[outSlot] = winPool;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        for (uint i = tid; i < 1024u; i += 512u) {
            if (tgMaxSim[i] <= 1.5f) {
                device const half* co = workCent + outSlot * rawDim;
                float dot = 0.0f;
                for (uint d = 0u; d < dLim; d++) {
                    dot = fma(emeans_read_pool_elem(pooledKeys, polarRmsByteOff, basePool + i, d, rawDim), float(co[d]), dot);
                }
                tgMaxSim[i] = max(tgMaxSim[i], dot * tgInvNorm[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint pol = 0u; pol < 4u; pol++) {
        if (tid < K_ALL) atomic_store_explicit(&tgCnt[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < 1024u; i += 512u) {
            const float invI = tgInvNorm[i];
            float bestS = -1e30f;
            uint bestJ = 0u;
            for (uint j = 0u; j < K_ALL; j++) {
                device const half* cj = workCent + j * rawDim;
                float dot = 0.0f;
                for (uint d = 0u; d < dLim; d++) {
                    dot = fma(emeans_read_pool_elem(pooledKeys, polarRmsByteOff, basePool + i, d, rawDim), float(cj[d]), dot);
                }
                const float sc = dot * invI + tgBias[j];
                if (sc > bestS) { bestS = sc; bestJ = j; }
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
                    for (uint d = 0u; d < subLen; d++) {
                        dot = fma(float(workCent[s * rawDim + dBase + d]),
                                  float(workCent[cId * rawDim + dBase + d]), dot);
                    }
                    dot += simd_shuffle_xor(dot, 1u);
                    dot += simd_shuffle_xor(dot, 2u);
                    dot += simd_shuffle_xor(dot, 4u);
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
    for (uint d = 0u; d < subLen; d++) meanSub[d] = 0.0f;
    for (ushort k = 0u; k < countM; k++) {
        const uint pLocal = uint(tgMem[startM + k]);
        const float invP = tgInvNorm[pLocal];
        for (uint d = 0u; d < subLen; d++) {
            meanSub[d] += emeans_read_pool_elem(pooledKeys, polarRmsByteOff, basePool + pLocal, dBase + d, rawDim) * invP;
        }
    }
    float mNorm2 = 0.0f;
    for (uint d = 0u; d < subLen; d++) {
        if (countM == 0u) meanSub[d] = float(workCent[cId * rawDim + dBase + d]);
        mNorm2 = fma(meanSub[d], meanSub[d], mNorm2);
    }
    mNorm2 += simd_shuffle_xor(mNorm2, 1u);
    mNorm2 += simd_shuffle_xor(mNorm2, 2u);
    mNorm2 += simd_shuffle_xor(mNorm2, 4u);
    const float invM = rsqrt(max(mNorm2, 1e-12f));
    device half* dstC = centroids + uint64_t(macroIdx * K_ALL + cId) * rawDim + dBase;
    for (uint d = 0u; d < subLen; d++) {
        dstC[d] = half(meanSub[d] * invM);
    }
}
