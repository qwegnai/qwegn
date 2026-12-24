// qwrouter.metal — Sparse-MoE router on GPU: precise f32 softmax and top-k selection.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;
#include "include/qw_weight_basis.metalh"
#include "include/qw_fastmath_safe.metalh"
#include "include/qw_router_union.metalh"

// 32-point normalized WHT in f32 (8 elements per thread across 4 threads).
inline void qwg_route_fwht32_f32(thread float (&f)[8], uint lane_id) {
    if (!QW_FWHT_ROTATED) return;
    #pragma unroll
    for (int i = 0; i < 8; i += 2) { float a = f[i], b = f[i + 1]; f[i] = a + b; f[i + 1] = a - b; }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = f[i], a1 = f[i + 1], b0 = f[i + 2], b1 = f[i + 3];
        f[i] = a0 + b0; f[i + 1] = a1 + b1; f[i + 2] = a0 - b0; f[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float a = f[i], b = f[i + 4]; f[i] = a + b; f[i + 4] = a - b; }
    bool neg1 = (lane_id & 1u) != 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { float p = simd_shuffle_xor(f[i], ushort(1)); f[i] = neg1 ? (p - f[i]) : (f[i] + p); }
    bool neg2 = (lane_id & 2u) != 0;
    constexpr float inv_sqrt32 = 0.17677669529663689f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float p = simd_shuffle_xor(f[i], ushort(2));
        f[i] = (neg2 ? (p - f[i]) : (f[i] + p)) * inv_sqrt32;
    }
}

// Batched router top-k for prefill (T threadgroups x 32 threads; 1 simdgroup per token row, zero barrier).
kernel void qwg_moe_route(device const float* logits     [[buffer(0)]],
                          device int*         idx        [[buffer(1)]],
                          device float*       wts        [[buffer(2)]],
                          constant uint&      E          [[buffer(3)]],
                          constant uint&      K          [[buffer(4)]],
                          constant uint&      normTopK   [[buffer(5)]],
                          device const float* bias       [[buffer(6)]],
                          device const float* scaleParam [[buffer(7)]],
                          device const int*   latentLabels [[buffer(8)]],
                          device int*         groupIds     [[buffer(9)]],
                          constant uint&      numGroups    [[buffer(10)]],
                          device const float* biasVL       [[buffer(11)]], device const uchar* imageMask [[buffer(12)]],
                          uint t    [[threadgroup_position_in_grid]],
                          uint lane [[thread_position_in_threadgroup]]) {
    const bool doNorm = (normTopK & 1u) != 0u, hasBias = (normTopK & 2u) != 0u;
    const bool splitFeature = (normTopK & 8u) != 0u, hasScaleParam = (normTopK & 16u) != 0u;
    const bool useSqrtSoftplus = (normTopK & 64u) != 0u, hasBiasVL = (normTopK & 128u) != 0u;
    const bool useSigmoid = !useSqrtSoftplus && (((normTopK & 32u) != 0u) || hasBias || splitFeature);
    const bool useElem = useSigmoid || useSqrtSoftplus;
    const uint nGroup = (normTopK >> 8u) & 0xFFu, topkGroup = (normTopK >> 16u) & 0xFFu;
    const bool groupTop2 = (normTopK & (1u << 24u)) != 0u;
    const uint logitStride = splitFeature ? (2u * E) : E;
    const uint JN = min((E + 31u) >> 5u, 32u);
    threadgroup float tgP[1024];
    threadgroup float tgEx[1024];
    threadgroup float tgGScores[64];
    threadgroup float tgWsel[32];
    uint validMask = 0u;
    float mx = -3.4e38f;
    bool hasFiniteLogit = false;
    if (!useElem) {
        for (uint j = 0u; j < JN; j++) {
            const uint id = lane + 32u * j;
            if (id < E) {
                const float v = logits[(size_t)t * logitStride + id];
                if (qw_is_finite_bits(v)) {
                    mx = hasFiniteLogit ? max(mx, v) : v;
                    hasFiniteLogit = true;
                }
            }
        }
    }
    if (useElem) {
        device const float* activeBias = (hasBiasVL && imageMask[t] != 0u) ? biasVL : bias;
        for (uint j = 0u; j < JN; j++) {
            const uint id = lane + 32u * j;
            if (id < E) {
                const float lv = logits[(size_t)t * logitStride + id];
                float s = useSqrtSoftplus ? qwg_sqrt_softplus(lv) : (1.0f / (1.0f + exp(-lv)));
                bool sfOk = true;
                if (splitFeature) {
                    const float lv1 = logits[(size_t)t * logitStride + E + id];
                    s += 1.0f / (1.0f + exp(-lv1));
                    sfOk = qw_is_finite_bits(lv1);
                }
                tgEx[id] = s;
                const float score = hasBias ? (s + activeBias[id]) : s;
                tgP[id] = score;
                if (qw_is_finite_bits(lv) && sfOk && qw_is_finite_bits(s) && qw_is_finite_bits(score)) {
                    validMask |= (1u << j);
                }
            }
        }
    } else {
        const bool anyFinite = simd_any(hasFiniteLogit);
        const float maxLogit = anyFinite ? simd_max(hasFiniteLogit ? mx : -3.4e38f) : 0.0f;
        float total = 0.0f;
        for (uint j = 0u; j < JN; j++) {
            const uint id = lane + 32u * j;
            const float lv = (id < E) ? logits[(size_t)t * logitStride + id] : 0.0f;
            const bool fin = (id < E) && qw_is_finite_bits(lv);
            const float e = fin ? exp(lv - maxLogit) : 0.0f;
            if (id < E) tgEx[id] = e;
            if (fin) validMask |= (1u << j);
            total += simd_sum(e);
        }
        if (total <= 0.0f) validMask = 0u;
        for (uint j = 0u; j < JN; j++) {
            const uint id = lane + 32u * j;
            if (id < E) {
                const bool ok = (validMask & (1u << j)) != 0u;
                tgP[id] = ok ? (tgEx[id] / total) : -1e30f;
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (nGroup > 1u && topkGroup > 0u && topkGroup < nGroup && nGroup <= 64u && (E % nGroup) == 0u) {
        const uint epg = E / nGroup;
        uint gHasLo = 0u, gHasHi = 0u;
        for (uint g = 0u; g < nGroup; ++g) {
            float m1 = -3.4e38f, m2 = -3.4e38f;
            uint i1 = 0xFFFFFFFFu;
            bool has1 = false, has2 = false;
            for (uint j = 0u; j < JN; ++j) {
                const uint id = lane + 32u * j;
                if (id < E && (id / epg) == g && ((validMask & (1u << j)) != 0u)) {
                    const float v = tgP[id];
                    if (!has1 || v > m1) {
                        if (has1) { m2 = m1; has2 = true; }
                        m1 = v; i1 = id; has1 = true;
                    } else if (!has2 || v > m2) {
                        m2 = v; has2 = true;
                    }
                }
            }
            const bool any1 = simd_any(has1);
            const float gMax1 = simd_max(has1 ? m1 : -3.4e38f);
            const uint gIdx1 = any1 ? simd_min((has1 && m1 == gMax1) ? i1 : 0xFFFFFFFFu) : 0xFFFFFFFFu;
            float score = -3.4e38f;
            if (any1) {
                if (groupTop2 && epg > 1u) {
                    const bool laneHas2 = (i1 == gIdx1) ? has2 : has1;
                    const float cand2 = (i1 == gIdx1) ? m2 : m1;
                    const bool any2 = simd_any(laneHas2);
                    const float gMax2 = simd_max(laneHas2 ? cand2 : -3.4e38f);
                    score = any2 ? (gMax1 + gMax2) : gMax1;
                } else {
                    score = gMax1;
                }
                if (g < 32u) gHasLo |= (1u << g); else gHasHi |= (1u << (g - 32u));
            }
            if (lane == 0u) tgGScores[g] = score;
        }
        uint winLo = 0u, winHi = 0u;
        if (lane == 0u) {
            uint gTakenLo = 0u, gTakenHi = 0u;
            for (uint r = 0u; r < topkGroup; ++r) {
                int bestG = -1;
                float bestS = -3.4e38f;
                for (uint g = 0u; g < nGroup; ++g) {
                    const uint bit = 1u << (g & 31u);
                    const bool hasG = (g < 32u) ? ((gHasLo & bit) != 0u) : ((gHasHi & bit) != 0u);
                    const bool takenG = (g < 32u) ? ((gTakenLo & bit) != 0u) : ((gTakenHi & bit) != 0u);
                    if (!takenG && hasG && (bestG < 0 || tgGScores[g] > bestS)) {
                        bestS = tgGScores[g];
                        bestG = int(g);
                    }
                }
                if (bestG >= 0) {
                    const uint bg = uint(bestG);
                    const uint bit = 1u << (bg & 31u);
                    if (bg < 32u) { gTakenLo |= bit; winLo |= bit; }
                    else { gTakenHi |= bit; winHi |= bit; }
                }
            }
        }
        winLo = simd_broadcast(winLo, 0);
        winHi = simd_broadcast(winHi, 0);
        for (uint j = 0u; j < JN; ++j) {
            const uint id = lane + 32u * j;
            if (id < E) {
                const uint g = id / epg;
                const uint bit = 1u << (g & 31u);
                const bool won = (g < 32u) ? ((winLo & bit) != 0u) : ((winHi & bit) != 0u);
                if (!won) validMask &= ~(1u << j);
            }
        }
    }
    uint takenMask = 0u;
    uint activeMask = 0u;
    for (uint r = 0u; r < K; r++) {
        float bv = -3.4e38f;
        uint bi = 0xFFFFFFFFu;
        bool hasCand = false;
        const uint availMask = validMask & ~takenMask;
        for (uint j = 0u; j < JN; j++) {
            const uint id = lane + 32u * j;
            if (id < E && ((availMask & (1u << j)) != 0u)) {
                const float pv = tgP[id];
                if (!hasCand || pv > bv || (pv == bv && id < bi)) {
                    bv = pv;
                    bi = id;
                    hasCand = true;
                }
            }
        }
        const bool anyCand = simd_any(hasCand);
        const float vMax = simd_max(hasCand ? bv : -3.4e38f);
        const uint w = anyCand ? simd_min((hasCand && bv == vMax) ? bi : 0xFFFFFFFFu) : 0xFFFFFFFFu;
        if (w < E && (w & 31u) == lane) {
            const uint wj = w >> 5u;
            if (wj < 32u) takenMask |= (1u << wj);
        }
        const float pw = (w < E) ? (useElem ? tgEx[w] : tgP[w]) : 0.0f;
        if (lane == 0u) {
            const size_t slot = (size_t)t * K + r;
            if (w < E) {
                if (numGroups > 0u) {
                    const int g = latentLabels[w];
                    activeMask |= (1u << uint(g));
                    idx[slot] = (int(numGroups) << 23) | (g << 16) | int(w);
                } else {
                    idx[slot] = int(w);
                }
                tgWsel[r] = pw;
            } else {
                idx[slot] = -1;
                tgWsel[r] = 0.0f;
            }
        }
    }
    if (lane == 0u) {
        const float rScale = (QW_FC_ROUTED_SCALE > 0.0f) ? QW_FC_ROUTED_SCALE : 1.0f;
        float acc = 0.0f;
        if (doNorm) {
            for (uint r = 0u; r < K; r++) acc += tgWsel[r];
            if (useElem) acc += 1e-20f;
        }
        for (uint r = 0u; r < K; r++) {
            const size_t slot = (size_t)t * K + r;
            const int rawId = idx[slot];
            const float scale = (hasScaleParam && rawId >= 0) ? scaleParam[uint(rawId) & 0xFFFFu] : rScale;
            const float normW = doNorm ? ((acc > 0.0f) ? (tgWsel[r] / acc) : 0.0f) : tgWsel[r];
            wts[slot] = normW * scale;
        }
        if (numGroups > 0u) {
            for (uint g = 0u; g < numGroups; ++g) {
                groupIds[(size_t)t * numGroups + g] = ((activeMask & (1u << g)) != 0u) ? int(g) : -1;
            }
        }
    }
}

// Single-token decode router top-k (tg 0, 512 threads = 16 simdgroups, 1 expert/thread) + optional fused
// shared-expert silu_mul + H_32 (tg 1 when IS > 0).
kernel void qwg_moe_route_decode(device const float* logits0    [[buffer(0)]],
                                 device int*         idx0       [[buffer(1)]],
                                 device float*       wts0       [[buffer(2)]],
                                 constant uint&      E          [[buffer(3)]],
                                 constant uint&      K          [[buffer(4)]],
                                 constant uint&      normTopK   [[buffer(5)]],
                                 device const float* guSh0      [[buffer(6)]],
                                 device float*       actSh0     [[buffer(7)]],
                                 constant uint&      IS         [[buffer(8)]],
                                 device const float* bias       [[buffer(9)]],
                                 device const float* scaleParam [[buffer(10)]],
                                 device const int*   latentLabels [[buffer(11)]],
                                 device int*         groupIds     [[buffer(12)]],
                                 constant uint&      numGroups    [[buffer(13)]],
                                 uint2 tgp  [[threadgroup_position_in_grid]],
                                 uint2 tpt  [[thread_position_in_threadgroup]],
                                 uint sgi  [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    // tgp.y = row (verify batches): each row is an independent T = 1 route on its own slices.
    const uint tg = tgp.x, row = tgp.y, tid = tpt.x;
    threadgroup union {
        QWRUnionScratch unionSc;
        struct {
            float sGroupP[1024];
            uchar sGroupValid[1024];
            float sGroupScore[64];
            uchar sGroupHas[64];
        } route;
    } tgShared;
    if ((normTopK & 4u) != 0u) {
        // MoE-Spec (arXiv:2602.16052) union-aware budgeting across verify window (256-thread 1-TG):
        // E holds verify rows M (2..16), K holds topK (<= 16, M*K <= 256), IS holds expertBudget B.
        qwg_router_union_prune_tg(idx0, wts0, E, K, IS, (normTopK & 1u) != 0u, tid, sgi, lane, tgShared.unionSc);
        return;
    }
    const bool splitFeature = (normTopK & 8u) != 0u;
    const bool hasScaleParam = (normTopK & 16u) != 0u;
    const uint logitStride = splitFeature ? (2u * E) : E;
    device const float* logits = logits0 + (size_t)row * logitStride;
    device int*         idx    = idx0 + (size_t)row * K;
    device float*       wts    = wts0 + (size_t)row * K;
    device const float* guSh   = guSh0 + (size_t)row * 2u * IS;
    device float*       actSh  = actSh0 + (size_t)row * IS;
    if (tg == 1u) {
        const uint mi = tid * 8u;
        const bool active = (mi < IS);
        float ov[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        if (active) {
            device const float* g = guSh + mi;
            device const float* u = g + IS;
            #pragma unroll
            for (uint k = 0; k < 8u; ++k) {
                ov[k] = (mi + k < IS) ? qwg_swiglu_mul(g[k], u[k]) : 0.0f;
            }
        }
        if ((IS & 31u) == 0u) qwg_route_fwht32_f32(ov, tid & 31u);
        if (active) {
            device float* o = actSh + mi;
            #pragma unroll
            for (uint k = 0; k < 8u; ++k) {
                if (mi + k < IS) o[k] = ov[k];
            }
        }
        return;
    }

    const bool doNorm = (normTopK & 1u) != 0u, hasBias = (normTopK & 2u) != 0u;
    const bool useElem = ((normTopK & 96u) != 0u) || hasBias || splitFeature;
    const uint nGroup = (normTopK >> 8u) & 0xFFu, topkGroup = (normTopK >> 16u) & 0xFFu;
    const bool groupTop2 = (normTopK & (1u << 24u)) != 0u;
    threadgroup float sMaxArr[16], sSumArr[16], sVal[2][16], wsel[32];
    threadgroup uint  sIdx[2][16], sWinMask[2];

    const uint JN = min((E + 31u) >> 5u, 16u);
    const uint e0 = tid, e1 = tid + 512u;
    const bool valid0 = e0 < E, valid1 = e1 < E;
    const float lv0 = valid0 ? logits[e0] : -1e30f;
    const float lv1 = valid1 ? logits[e1] : -1e30f;
    const bool lvFinite0 = valid0 && qw_is_finite_bits(lv0);
    const bool lvFinite1 = valid1 && qw_is_finite_bits(lv1);
    float p0 = -1e30f, p1 = -1e30f;
    bool cand0 = false, cand1 = false;
    if (useElem) {
        const bool isSqrtSp = (normTopK & 64u) != 0u;
        {
            float sig = lvFinite0 ? (isSqrtSp ? qwg_sqrt_softplus(lv0) : (1.0f / (1.0f + exp(-lv0)))) : 0.0f;
            bool sfOk = true;
            if (splitFeature && valid0) {
                const float lvSecond = logits[E + e0];
                sig += 1.0f / (1.0f + exp(-lvSecond));
                sfOk = qw_is_finite_bits(lvSecond);
            }
            const float score = valid0 ? (hasBias ? (sig + bias[e0]) : sig) : -1e30f;
            cand0 = lvFinite0 && sfOk && qw_is_finite_bits(sig) && qw_is_finite_bits(score);
            p0 = cand0 ? score : -1e30f;
        }
        {
            float sig = lvFinite1 ? (isSqrtSp ? qwg_sqrt_softplus(lv1) : (1.0f / (1.0f + exp(-lv1)))) : 0.0f;
            bool sfOk = true;
            if (splitFeature && valid1) {
                const float lvSecond = logits[E + e1];
                sig += 1.0f / (1.0f + exp(-lvSecond));
                sfOk = qw_is_finite_bits(lvSecond);
            }
            const float score = valid1 ? (hasBias ? (sig + bias[e1]) : sig) : -1e30f;
            cand1 = lvFinite1 && sfOk && qw_is_finite_bits(sig) && qw_is_finite_bits(score);
            p1 = cand1 ? score : -1e30f;
        }
    } else {
        float myMax = -3.4e38f;
        bool myHas = false;
        if (lvFinite0) { myMax = lv0; myHas = true; }
        if (lvFinite1) { myMax = myHas ? max(myMax, lv1) : lv1; myHas = true; }
        const float sgMax = simd_max(myMax);
        const bool sgHas = simd_any(myHas);
        if (lane == 0u) sMaxArr[sgi] = sgHas ? sgMax : -3.4e38f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float maxLogit = simd_max((lane < JN) ? sMaxArr[lane] : -3.4e38f);
        const float ex0 = lvFinite0 ? exp(lv0 - maxLogit) : 0.0f;
        const float ex1 = lvFinite1 ? exp(lv1 - maxLogit) : 0.0f;
        const float sgSum = simd_sum(ex0 + ex1);
        if (lane == 0u) sSumArr[sgi] = sgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float total = 0.0f;
        for (uint j = 0u; j < JN; j++) total += sSumArr[j];
        cand0 = lvFinite0 && (total > 0.0f);
        cand1 = lvFinite1 && (total > 0.0f);
        p0 = cand0 ? (ex0 / total) : -1e30f;
        p1 = cand1 ? (ex1 / total) : -1e30f;
    }
    if (nGroup > 1u && topkGroup > 0u && topkGroup < nGroup && nGroup <= 64u && (E % nGroup) == 0u) {
        if (valid0) { tgShared.route.sGroupP[e0] = p0; tgShared.route.sGroupValid[e0] = cand0 ? 1u : 0u; }
        if (valid1) { tgShared.route.sGroupP[e1] = p1; tgShared.route.sGroupValid[e1] = cand1 ? 1u : 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint epg = E / nGroup;
        for (uint g = sgi; g < nGroup; g += 16u) {
            const uint gBase = g * epg;
            float m1 = -3.4e38f, m2 = -3.4e38f;
            uint i1 = 0xFFFFFFFFu;
            bool has1 = false, has2 = false;
            for (uint k = lane; k < epg; k += 32u) {
                const uint id = gBase + k;
                if (tgShared.route.sGroupValid[id] != 0u) {
                    const float v = tgShared.route.sGroupP[id];
                    if (!has1 || v > m1) {
                        if (has1) { m2 = m1; has2 = true; }
                        m1 = v; i1 = id; has1 = true;
                    } else if (!has2 || v > m2) {
                        m2 = v; has2 = true;
                    }
                }
            }
            const bool any1 = simd_any(has1);
            const float gMax1 = simd_max(has1 ? m1 : -3.4e38f);
            const uint gIdx1 = any1 ? simd_min((has1 && m1 == gMax1) ? i1 : 0xFFFFFFFFu) : 0xFFFFFFFFu;
            float score = -3.4e38f;
            if (any1) {
                if (groupTop2 && epg > 1u) {
                    const bool laneHas2 = (i1 == gIdx1) ? has2 : has1;
                    const float cand2 = (i1 == gIdx1) ? m2 : m1;
                    const bool any2 = simd_any(laneHas2);
                    const float gMax2 = simd_max(laneHas2 ? cand2 : -3.4e38f);
                    score = any2 ? (gMax1 + gMax2) : gMax1;
                } else {
                    score = gMax1;
                }
            }
            if (lane == 0u) { tgShared.route.sGroupScore[g] = score; tgShared.route.sGroupHas[g] = any1 ? 1u : 0u; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            if (lane < 2u) sWinMask[lane] = 0u;
            uint gTakenMask = 0u;
            for (uint r = 0u; r < topkGroup; ++r) {
                float bv = -3.4e38f;
                uint bi = 0xFFFFFFFFu;
                bool bhas = false;
                #pragma unroll
                for (uint pass = 0u; pass < 2u; ++pass) {
                    const uint g = lane + 32u * pass;
                    if (g < nGroup && ((gTakenMask & (1u << pass)) == 0u) && tgShared.route.sGroupHas[g] != 0u) {
                        const float v = tgShared.route.sGroupScore[g];
                        if (!bhas || v > bv) { bv = v; bi = g; bhas = true; }
                    }
                }
                const bool anyG = simd_any(bhas);
                const float gMax = simd_max(bhas ? bv : -3.4e38f);
                const uint gw = anyG ? simd_min((bhas && bv == gMax) ? bi : 0xFFFFFFFFu) : 0xFFFFFFFFu;
                if (gw < nGroup) {
                    if ((gw & 31u) == lane) gTakenMask |= (1u << (gw >> 5u));
                    if (lane == 0u) sWinMask[gw >> 5u] |= (1u << (gw & 31u));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid0) {
            const uint g0 = e0 / epg;
            if ((sWinMask[g0 >> 5u] & (1u << (g0 & 31u))) == 0u) cand0 = false;
        }
        if (valid1) {
            const uint g1 = e1 / epg;
            if ((sWinMask[g1 >> 5u] & (1u << (g1 & 31u))) == 0u) cand1 = false;
        }
    }
    {
        float myVal = -3.4e38f;
        uint myIdx = 0xFFFFFFFFu;
        bool myHas = false;
        if (cand0) { myVal = p0; myIdx = e0; myHas = true; }
        if (cand1 && (!myHas || p1 > myVal)) { myVal = p1; myIdx = e1; myHas = true; }
        const float bMax = simd_max(myHas ? myVal : -3.4e38f);
        const bool sgHas = simd_any(myHas);
        const uint bIdx = sgHas ? simd_min((myHas && myVal == bMax) ? myIdx : 0xFFFFFFFFu) : 0xFFFFFFFFu;
        if (lane == 0u) {
            sVal[0][sgi] = sgHas ? bMax : -1e30f;
            sIdx[0][sgi] = bIdx;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool activeSG = (lane < JN);
    uint activeMask = 0u;
    for (uint r = 0u; r < K; r++) {
        const uint cur = r & 1u;
        const uint nxt = cur ^ 1u;
        const uint bi = activeSG ? sIdx[cur][lane] : 0xFFFFFFFFu;
        const bool hasSG = (bi != 0xFFFFFFFFu);
        const float bv = hasSG ? sVal[cur][lane] : -3.4e38f;
        const bool anyCand = simd_any(hasSG);
        const float vMax = simd_max(bv);
        const uint w = anyCand ? simd_min((hasSG && bv == vMax) ? bi : 0xFFFFFFFFu) : 0xFFFFFFFFu;
        if (tid == 0u) {
            if (w < E) {
                if (numGroups > 0u) {
                    const int g = latentLabels[w];
                    activeMask |= (1u << uint(g));
                    idx[r] = (int(numGroups) << 23) | (g << 16) | int(w);
                } else {
                    idx[r] = int(w);
                }
                if (useElem) {
                    float s = ((normTopK & 64u) != 0u) ? qwg_sqrt_softplus(logits[w]) : (1.0f / (1.0f + exp(-logits[w])));
                    if (splitFeature) s += 1.0f / (1.0f + exp(-logits[E + w]));
                    wsel[r] = s;
                } else {
                    wsel[r] = vMax;
                }
            } else {
                idx[r] = -1;
                wsel[r] = 0.0f;
            }
        }
        if (r + 1u == K) break;
        const uint winSG = (w < E) ? ((w & 511u) >> 5u) : 0xFFFFFFFFu;
        if (sgi == winSG) {
            if (e0 == w) cand0 = false;
            if (e1 == w) cand1 = false;
            float myVal = -3.4e38f;
            uint myIdx = 0xFFFFFFFFu;
            bool myHas = false;
            if (cand0) { myVal = p0; myIdx = e0; myHas = true; }
            if (cand1 && (!myHas || p1 > myVal)) { myVal = p1; myIdx = e1; myHas = true; }
            const float bMax = simd_max(myHas ? myVal : -3.4e38f);
            const bool sgHas = simd_any(myHas);
            const uint bIdx = sgHas ? simd_min((myHas && myVal == bMax) ? myIdx : 0xFFFFFFFFu) : 0xFFFFFFFFu;
            if (lane == 0u) {
                sVal[nxt][sgi] = sgHas ? bMax : -1e30f;
                sIdx[nxt][sgi] = bIdx;
            }
        } else if (lane == 0u) {
            sVal[nxt][sgi] = sVal[cur][sgi];
            sIdx[nxt][sgi] = sIdx[cur][sgi];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const float rScale = (QW_FC_ROUTED_SCALE > 0.0f) ? QW_FC_ROUTED_SCALE : 1.0f;
        float acc = 0.0f;
        if (doNorm) {
            for (uint r = 0u; r < K; r++) acc += wsel[r];
            if (useElem) acc += 1e-20f;
        }
        for (uint r = 0u; r < K; r++) {
            const int rawId = idx[r];
            const float scale = (hasScaleParam && rawId >= 0) ? scaleParam[uint(rawId) & 0xFFFFu] : rScale;
            const float normW = doNorm ? ((acc > 0.0f) ? (wsel[r] / acc) : 0.0f) : wsel[r];
            wts[r] = normW * scale;
        }
        if (numGroups > 0u) {
            device int* gOut = groupIds + (size_t)row * numGroups;
            for (uint g = 0u; g < numGroups; ++g) {
                gOut[g] = ((activeMask & (1u << g)) != 0u) ? int(g) : -1;
            }
        }
    }
}

// Decode router logits + shared-expert sigmoid gate from BF16 weights [E + 1, K] (K % 4 == 0).
// Dispatch: ((E + 1 + 3) / 4, T) threadgroups x 128 threads (1 simdgroup = 1 row, 4 rows per TG, zero barrier).
kernel void qwg_moe_router_bf16_f32(device const ushort* W      [[buffer(0)]],
                                    device const float*  X      [[buffer(1)]],
                                    device float*        logits [[buffer(2)]],
                                    device float*        sg     [[buffer(3)]],
                                    constant uint&       E      [[buffer(4)]],
                                    constant uint&       K      [[buffer(5)]],
                                    uint2 tg   [[threadgroup_position_in_grid]],
                                    uint  sgi  [[simdgroup_index_in_threadgroup]],
                                    uint  lane [[thread_index_in_simdgroup]]) {
    const uint n = tg.x * 4u + sgi, t = tg.y;
    if (n > E) return;
    const uint K4 = K >> 2u;
    device const ushort4* Wn4 = (device const ushort4*)(W + (size_t)n * K);
    device const float4* Xt4 = (device const float4*)(X + (size_t)t * K);
    float acc = 0.0f;
    for (uint k4 = lane; k4 < K4; k4 += 32u) {
        const ushort4 w16 = Wn4[k4];
        const float4 x4 = Xt4[k4];
        const float4 w4 = as_type<float4>(uint4(w16) << 16u);
        acc = fma(w4.x, x4.x, acc);
        acc = fma(w4.y, x4.y, acc);
        acc = fma(w4.z, x4.z, acc);
        acc = fma(w4.w, x4.w, acc);
    }
    const float y = simd_sum(acc);
    if (lane == 0u) {
        if (n < E) {
            logits[(size_t)t * E + n] = y;
        } else {
            sg[t] = 1.0f / (1.0f + exp(-y));
        }
    }
}

// Decode / MTP verify router (`M <= 8`): one expert per simdgroup, 0 B threadgroup SRAM for 16 TGs/core.
kernel void qwg_router_gemv(device const float* W [[buffer(0)]],
                            device const float* X [[buffer(1)]],
                            device float*       Y [[buffer(2)]],
                            constant uint&      M [[buffer(3)]],
                            constant uint&      N [[buffer(4)]],
                            constant uint&      K [[buffer(5)]],
                            constant uint&      weightMode [[buffer(6)]],
                            device const float* shGateW [[buffer(7)]],
                            device float*       shGateOut [[buffer(8)]],
                            constant uint&      hasShGate [[buffer(9)]],
                            uint2 tg  [[threadgroup_position_in_grid]],
                            uint  lid [[thread_index_in_threadgroup]],
                            uint2 tpg [[threads_per_threadgroup]]) {
    device const ushort* W16 = (device const ushort*)W;
    const uint sgi = lid >> 5u;
    const uint lane = lid & 31u;
    const uint e = tg.x * (tpg.x >> 5u) + sgi;
    const uint K4 = K >> 2u;
    device const float4* X4 = (device const float4*)X;
    const bool computeSh = (hasShGate != 0u && e == N);
    device const float4* shW4 = (device const float4*)shGateW;
    if (e < N) {
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        if (weightMode == 1u) {
            device const ushort4* w4p = (device const ushort4*)(W16 + (size_t)e * K);
            for (uint k4 = lane; k4 < K4; k4 += 32u) {
                const float4 wv = as_type<float4>(uint4(w4p[k4]) << 16u);
                acc0.x += dot(wv, X4[k4]);
                if (M > 1u) acc0.y += dot(wv, X4[(size_t)K4 + k4]);
                if (M > 2u) acc0.z += dot(wv, X4[(size_t)2u * K4 + k4]);
                if (M > 3u) acc0.w += dot(wv, X4[(size_t)3u * K4 + k4]);
                if (M > 4u) {
                    acc1.x += dot(wv, X4[(size_t)4u * K4 + k4]);
                    if (M > 5u) acc1.y += dot(wv, X4[(size_t)5u * K4 + k4]);
                    if (M > 6u) acc1.z += dot(wv, X4[(size_t)6u * K4 + k4]);
                    if (M > 7u) acc1.w += dot(wv, X4[(size_t)7u * K4 + k4]);
                }
            }
        } else if (weightMode == 2u) {
            device const ushort4* w4p = (device const ushort4*)(W16 + (size_t)e * K);
            for (uint k4 = lane; k4 < K4; k4 += 32u) {
                const float4 wv = float4(as_type<half4>(w4p[k4]));
                acc0.x += dot(wv, X4[k4]);
                if (M > 1u) acc0.y += dot(wv, X4[(size_t)K4 + k4]);
                if (M > 2u) acc0.z += dot(wv, X4[(size_t)2u * K4 + k4]);
                if (M > 3u) acc0.w += dot(wv, X4[(size_t)3u * K4 + k4]);
                if (M > 4u) {
                    acc1.x += dot(wv, X4[(size_t)4u * K4 + k4]);
                    if (M > 5u) acc1.y += dot(wv, X4[(size_t)5u * K4 + k4]);
                    if (M > 6u) acc1.z += dot(wv, X4[(size_t)6u * K4 + k4]);
                    if (M > 7u) acc1.w += dot(wv, X4[(size_t)7u * K4 + k4]);
                }
            }
        } else {
            device const float4* w4p = (device const float4*)(W + (size_t)e * K);
            for (uint k4 = lane; k4 < K4; k4 += 32u) {
                const float4 wv = w4p[k4];
                acc0.x += dot(wv, X4[k4]);
                if (M > 1u) acc0.y += dot(wv, X4[(size_t)K4 + k4]);
                if (M > 2u) acc0.z += dot(wv, X4[(size_t)2u * K4 + k4]);
                if (M > 3u) acc0.w += dot(wv, X4[(size_t)3u * K4 + k4]);
                if (M > 4u) {
                    acc1.x += dot(wv, X4[(size_t)4u * K4 + k4]);
                    if (M > 5u) acc1.y += dot(wv, X4[(size_t)5u * K4 + k4]);
                    if (M > 6u) acc1.z += dot(wv, X4[(size_t)6u * K4 + k4]);
                    if (M > 7u) acc1.w += dot(wv, X4[(size_t)7u * K4 + k4]);
                }
            }
        }
        acc0 = simd_sum(acc0);
        if (M > 4u) acc1 = simd_sum(acc1);
        if (lane == 0u) {
            Y[e] = acc0.x;
            if (M > 1u) Y[(size_t)N + e] = acc0.y;
            if (M > 2u) Y[(size_t)2u * N + e] = acc0.z;
            if (M > 3u) Y[(size_t)3u * N + e] = acc0.w;
            if (M > 4u) {
                Y[(size_t)4u * N + e] = acc1.x;
                if (M > 5u) Y[(size_t)5u * N + e] = acc1.y;
                if (M > 6u) Y[(size_t)6u * N + e] = acc1.z;
                if (M > 7u) Y[(size_t)7u * N + e] = acc1.w;
            }
        }
    } else if (computeSh) {
        float4 sh0 = float4(0.0f);
        float4 sh1 = float4(0.0f);
        for (uint k4 = lane; k4 < K4; k4 += 32u) {
            const float4 wv = shW4[k4];
            sh0.x += dot(wv, X4[k4]);
            if (M > 1u) sh0.y += dot(wv, X4[(size_t)K4 + k4]);
            if (M > 2u) sh0.z += dot(wv, X4[(size_t)2u * K4 + k4]);
            if (M > 3u) sh0.w += dot(wv, X4[(size_t)3u * K4 + k4]);
            if (M > 4u) {
                sh1.x += dot(wv, X4[(size_t)4u * K4 + k4]);
                if (M > 5u) sh1.y += dot(wv, X4[(size_t)5u * K4 + k4]);
                if (M > 6u) sh1.z += dot(wv, X4[(size_t)6u * K4 + k4]);
                if (M > 7u) sh1.w += dot(wv, X4[(size_t)7u * K4 + k4]);
            }
        }
        sh0 = simd_sum(sh0);
        if (M > 4u) sh1 = simd_sum(sh1);
        if (lane == 0u) {
            shGateOut[0] = 1.0f / (1.0f + exp(-sh0.x));
            if (M > 1u) shGateOut[1] = 1.0f / (1.0f + exp(-sh0.y));
            if (M > 2u) shGateOut[2] = 1.0f / (1.0f + exp(-sh0.z));
            if (M > 3u) shGateOut[3] = 1.0f / (1.0f + exp(-sh0.w));
            if (M > 4u) {
                shGateOut[4] = 1.0f / (1.0f + exp(-sh1.x));
                if (M > 5u) shGateOut[5] = 1.0f / (1.0f + exp(-sh1.y));
                if (M > 6u) shGateOut[6] = 1.0f / (1.0f + exp(-sh1.z));
                if (M > 7u) shGateOut[7] = 1.0f / (1.0f + exp(-sh1.w));
            }
        }
    }
}

// Router logits for a batch of rows (`M > 8`): Y[t, e] = sum_k X[t, k] * W[e, k] (f32, bf16, or f16 weights). Tiled 32 tokens x 32 experts per
// threadgroup, so each router weight tile is read once per 32 tokens instead of once per token. K % 32 == 0.
kernel void qwg_router_gemm(device const float* W [[buffer(0)]],
                            device const float* X [[buffer(1)]],
                            device float*       Y [[buffer(2)]],
                            constant uint&      M [[buffer(3)]],
                            constant uint&      N [[buffer(4)]],
                            constant uint&      K [[buffer(5)]],
                            constant uint&      weightMode [[buffer(6)]],
                            device const float* shGateW [[buffer(7)]],
                            device float*       shGateOut [[buffer(8)]],
                            constant uint&      flags [[buffer(9)]],
                            uint2 tg  [[threadgroup_position_in_grid]],
                            uint  lid [[thread_index_in_threadgroup]],
                            uint2 tpg [[threads_per_threadgroup]]) {
    device const ushort* W16 = (device const ushort*)W;
    device const half* X16 = (device const half*)X;
    threadgroup float As[32][36];
    threadgroup float Bs[32][36];
    threadgroup float shWs[32];
    const uint t0 = tg.y * 32u, e0 = tg.x * 32u;
    const uint tx = lid & 31u, ty = lid >> 5u;
    const uint sgM = ty >> 1u, sgN = ty & 1u;
    const uint r = lid >> 3u, c = (lid & 7u) << 2u;
    const bool computeSh = ((flags & 1u) != 0u && tg.x == 0u);
    const bool xIsF16 = (flags & 2u) != 0u;
    float shAcc = 0.0f;
    simdgroup_float8x8 acc0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc1 = simdgroup_float8x8(0.0f);
    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        float4 xv = float4(0.0f);
        if (t0 + r < M) {
            const size_t xOff = (size_t)(t0 + r) * K + k0 + c;
            xv = xIsF16 ? float4(*(device const half4*)(X16 + xOff))
                        : *(device const float4*)(X + xOff);
        }
        float4 wv = float4(0.0f);
        if (e0 + r < N) {
            if (weightMode == 1u) {
                const ushort4 w16 = *(device const ushort4*)(W16 + (size_t)(e0 + r) * K + k0 + c);
                wv = as_type<float4>(uint4(w16) << 16u);
            } else if (weightMode == 2u) {
                const ushort4 w16 = *(device const ushort4*)(W16 + (size_t)(e0 + r) * K + k0 + c);
                wv = float4(as_type<half4>(w16));
            } else {
                wv = *(device const float4*)(W + (size_t)(e0 + r) * K + k0 + c);
            }
        }
        As[r][c + 0u] = xv.x; As[r][c + 1u] = xv.y; As[r][c + 2u] = xv.z; As[r][c + 3u] = xv.w;
        Bs[r][c + 0u] = wv.x; Bs[r][c + 1u] = wv.y; Bs[r][c + 2u] = wv.z; Bs[r][c + 3u] = wv.w;
        if (computeSh && lid < 32u) shWs[lid] = shGateW[k0 + lid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k8 = 0u; k8 < 4u; k8++) {
            simdgroup_float8x8 a, b0, b1;
            simdgroup_load(a,  &As[sgM * 8u][k8 * 8u], 36, ulong2(0, 0), false);
            simdgroup_load(b0, &Bs[sgN * 16u + 0u][k8 * 8u], 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, a, b0, acc0);
            simdgroup_load(b1, &Bs[sgN * 16u + 8u][k8 * 8u], 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc1, a, b1, acc1);
        }
        if (computeSh && lid < 32u) {
            #pragma unroll
            for (uint kk = 0u; kk < 32u; ++kk) shAcc = fma(As[lid][kk], shWs[kk], shAcc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc0, &As[sgM * 8u][sgN * 16u + 0u], 36, ulong2(0, 0), false);
    simdgroup_store(acc1, &As[sgM * 8u][sgN * 16u + 8u], 36, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < 4u; i++) {
        const uint m = ty * 4u + i;
        const uint row = t0 + m, col = e0 + tx;
        if (row < M && col < N) Y[(size_t)row * N + col] = As[m][tx];
    }
    if (computeSh && lid < 32u && t0 + lid < M) {
        shGateOut[t0 + lid] = 1.0f / (1.0f + exp(-shAcc));
    }
}
