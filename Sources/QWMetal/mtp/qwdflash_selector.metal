// ── QWDFlash Selector — Top-16 candidate extraction & greedy/stochastic selector
#include <metal_stdlib>
#include <metal_simdgroup>
#include "include/qw_fastmath_safe.metalh"
#include "include/qw_spec_common.metalh"
using namespace metal;

static inline float dflash_bf16_to_f32(ushort b) { return as_type<float>(uint(b) << 16u); }

static inline void dflash_tg_argmax(
        float localVal, int localId, uint ti,
        threadgroup float* sVal, threadgroup int* sId,
        thread float& outVal, thread int& outId) {
    const uint simd_id = ti >> 5u;
    const uint lane = ti & 31u;
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        float otherVal = simd_shuffle_down(localVal, offset);
        int otherId = simd_shuffle_down(localId, offset);
        if (otherVal > localVal || (otherVal == localVal && otherId < localId)) {
            localVal = otherVal;
            localId = otherId;
        }
    }
    if (lane == 0u) {
        sVal[simd_id] = localVal;
        sId[simd_id] = localId;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float v = (lane < 8u) ? sVal[lane] : -3.4e38f;
        int id = (lane < 8u) ? sId[lane] : 0x7fffffff;
        for (ushort offset = 4; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset);
            int oid = simd_shuffle_down(id, offset);
            if (ov > v || (ov == v && oid < id)) {
                v = ov;
                id = oid;
            }
        }
        if (lane == 0u) {
            sVal[0] = v;
            sId[0] = id;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    outVal = sVal[0];
    outId = sId[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Top-16 Stage 1 over vocab logits per draft row (fast register path <= 393216, general loop above).
// Grid = (256, D, 1), threadsPerThreadgroup = (256, 1, 1).
kernel void qwg_dflash_top16_stage1(
        device const float* logits   [[buffer(0)]],
        device float* partialVals    [[buffer(1)]],
        device int* partialIds       [[buffer(2)]],
        constant uint& vocab         [[buffer(3)]],
        constant uint& topK          [[buffer(4)]],
        uint2 tg [[threadgroup_position_in_grid]],
        uint ti [[thread_index_in_threadgroup]],
        uint2 tptg [[threads_per_threadgroup]]) {
    const uint chunk = tg.x;
    const uint row = tg.y;
    const uint safeTopK = min(topK, 16u);
    const uint outBase = (row * 256u + chunk) * 16u;
    if (vocab == 0u) {
        if (ti < safeTopK) {
            partialVals[outBase + ti] = -3.4e38f;
            partialIds[outBase + ti] = 0x7fffffff;
        }
        return;
    }
    const uint chunkStride = (vocab + 255u) >> 8u;
    const uint base = chunk * chunkStride;
    const uint chunkEnd = min(vocab, base + chunkStride);
    device const float* rowLogits = logits + (size_t)row * vocab;

    if (tptg.x == 32u) {
        if (chunkStride <= 1024u) {
            const uint nSteps = (chunkEnd > base + ti) ? ((chunkEnd - base - ti + 31u) >> 5u) : 0u;
            uint excluded = 0u;
            for (uint k = 0u; k < safeTopK; ++k) {
                float bestVal = -3.4e38f;
                int bestId = 0x7fffffff;
                uint bestStep = 32u;
                for (uint s = 0u; s < nSteps; ++s) {
                    if ((excluded & (1u << s)) != 0u) continue;
                    const uint idx = base + (s << 5u) + ti;
                    const float raw = rowLogits[idx];
                    const float v = qw_is_finite_bits(raw) ? max(raw, -1e30f) : -1e30f;
                    if (v > bestVal || (v == bestVal && int(idx) < bestId)) {
                        bestVal = v;
                        bestId = int(idx);
                        bestStep = s;
                    }
                }
                float winVal = bestVal;
                int winId = bestId;
                for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
                    const float ov = simd_shuffle_xor(winVal, offset);
                    const int oid = simd_shuffle_xor(winId, offset);
                    if (ov > winVal || (ov == winVal && oid < winId)) {
                        winVal = ov;
                        winId = oid;
                    }
                }
                if (ti == 0u) {
                    partialVals[outBase + k] = winVal;
                    partialIds[outBase + k] = winId;
                }
                if (bestId == winId && bestStep < 32u) {
                    excluded |= (1u << bestStep);
                }
            }
            return;
        }
        int chosenIds[16];
        for (uint k = 0u; k < safeTopK; ++k) {
            float bestVal = -3.4e38f;
            int bestId = 0x7fffffff;
            for (uint idx = base + ti; idx < chunkEnd; idx += 32u) {
                bool already = false;
                for (uint p = 0u; p < k; ++p) {
                    if (chosenIds[p] == int(idx)) { already = true; break; }
                }
                if (already) continue;
                const float raw = rowLogits[idx];
                const float v = qw_is_finite_bits(raw) ? max(raw, -1e30f) : -1e30f;
                if (v > bestVal || (v == bestVal && int(idx) < bestId)) {
                    bestVal = v;
                    bestId = int(idx);
                }
            }
            float winVal = bestVal;
            int winId = bestId;
            for (ushort offset = 16u; offset > 0u; offset >>= 1u) {
                const float ov = simd_shuffle_xor(winVal, offset);
                const int oid = simd_shuffle_xor(winId, offset);
                if (ov > winVal || (ov == winVal && oid < winId)) {
                    winVal = ov;
                    winId = oid;
                }
            }
            chosenIds[k] = winId;
            if (ti == 0u) {
                partialVals[outBase + k] = winVal;
                partialIds[outBase + k] = winId;
            }
        }
        return;
    }

    threadgroup float sVal[8];
    threadgroup int sId[8];

    if (chunkStride <= 1536u) {
        float regVal[6];
        int regId[6];
        #pragma unroll
        for (uint i = 0; i < 6u; ++i) {
            uint idx = base + i * 256u + ti;
            if (idx < chunkEnd) {
                float v = rowLogits[idx];
                regVal[i] = qw_is_finite_bits(v) ? max(v, -1e30f) : -1e30f;
                regId[i] = int(idx);
            } else {
                regVal[i] = -3.4e38f;
                regId[i] = 0x7fffffff;
            }
        }

        for (uint k = 0; k < safeTopK; ++k) {
            float bestLocalVal = -3.4e38f;
            int bestLocalId = 0x7fffffff;
            #pragma unroll
            for (uint i = 0; i < 6u; ++i) {
                if (regVal[i] > bestLocalVal || (regVal[i] == bestLocalVal && regId[i] < bestLocalId)) {
                    bestLocalVal = regVal[i];
                    bestLocalId = regId[i];
                }
            }
            float winVal;
            int winId;
            dflash_tg_argmax(bestLocalVal, bestLocalId, ti, sVal, sId, winVal, winId);
            if (ti == 0u) {
                partialVals[outBase + k] = winVal;
                partialIds[outBase + k] = winId;
            }
            #pragma unroll
            for (uint i = 0; i < 6u; ++i) {
                if (regId[i] == winId) {
                    regVal[i] = -3.4e38f;
                    regId[i] = 0x7fffffff;
                }
            }
        }
        return;
    }

    int chosenIds[16];
    for (uint k = 0; k < safeTopK; ++k) {
        float bestLocalVal = -3.4e38f;
        int bestLocalId = 0x7fffffff;
        for (uint idx = base + ti; idx < chunkEnd; idx += 256u) {
            bool already = false;
            for (uint p = 0; p < k; ++p) {
                if (chosenIds[p] == int(idx)) { already = true; break; }
            }
            if (already) continue;
            float raw = rowLogits[idx];
            float v = qw_is_finite_bits(raw) ? max(raw, -1e30f) : -1e30f;
            if (v > bestLocalVal || (v == bestLocalVal && int(idx) < bestLocalId)) {
                bestLocalVal = v;
                bestLocalId = int(idx);
            }
        }
        float winVal;
        int winId;
        dflash_tg_argmax(bestLocalVal, bestLocalId, ti, sVal, sId, winVal, winId);
        chosenIds[k] = winId;
        if (ti == 0u) {
            partialVals[outBase + k] = winVal;
            partialIds[outBase + k] = winId;
        }
    }
}

// Kernel 9: Top-16 Stage 2 reducing 256*16 partial candidates per draft row to topK.
// Grid = (D, 1, 1), threadsPerThreadgroup = (256, 1, 1).
kernel void qwg_dflash_top16_stage2(
        device const float* partialVals [[buffer(0)]],
        device const int* partialIds    [[buffer(1)]],
        device float* unaryOut          [[buffer(2)]],
        device int* candidatesOut       [[buffer(3)]],
        constant uint& topK             [[buffer(4)]],
        constant uint& vocab            [[buffer(5)]],
        uint tg [[threadgroup_position_in_grid]],
        uint ti [[thread_index_in_threadgroup]]) {
    const uint row = tg;
    const uint inBase = row * 256u * 16u;
    const uint safeTopK = min(topK, 16u);

    float regVal[16];
    int regId[16];
    for (uint i = 0; i < 16u; ++i) {
        if (i < safeTopK) {
            float pv = partialVals[inBase + ti * 16u + i];
            int pid = partialIds[inBase + ti * 16u + i];
            if (pid >= 0 && pid < int(vocab) && pid != 0x7fffffff) {
                regVal[i] = qw_is_finite_bits(pv) ? max(pv, -1e30f) : -1e30f;
                regId[i] = pid;
            } else {
                regVal[i] = -3.4e38f;
                regId[i] = 0x7fffffff;
            }
        } else {
            regVal[i] = -3.4e38f;
            regId[i] = 0x7fffffff;
        }
    }

    threadgroup float sVal[8];
    threadgroup int sId[8];
    const uint outBase = row * 16u;

    for (uint k = 0; k < safeTopK; ++k) {
        float bestLocalVal = -3.4e38f;
        int bestLocalId = 0x7fffffff;
        for (uint i = 0; i < 16u; ++i) {
            if (regVal[i] > bestLocalVal || (regVal[i] == bestLocalVal && regId[i] < bestLocalId)) {
                bestLocalVal = regVal[i];
                bestLocalId = regId[i];
            }
        }
        float winVal;
        int winId;
        dflash_tg_argmax(bestLocalVal, bestLocalId, ti, sVal, sId, winVal, winId);
        if (ti == 0u) {
            bool valid = (winId >= 0 && winId < int(vocab) && winId != 0x7fffffff);
            unaryOut[outBase + k] = valid ? (qw_is_finite_bits(winVal) ? max(winVal, -1e30f) : -1e30f) : -1e30f;
            candidatesOut[outBase + k] = valid ? winId : 0;
        }
        for (uint i = 0; i < 16u; ++i) {
            if (regId[i] == winId) {
                regVal[i] = -3.4e38f;
                regId[i] = 0x7fffffff;
            }
        }
    }
}

static inline float dflash_apply_softcap(float x, float cap) {
    if (cap <= 0.0f) return x;
    return cap * tanh(clamp(x / cap, -15.0f, 15.0f));
}

// Greedy sequential pairwise CandidateSelector over BF16 codebooks [codebookVocab, rank].
// Grid = (1, 1, 1), threadsPerThreadgroup = (256, 1, 1).
kernel void qwg_dflash_selector_greedy(
        device const float* hiddenProj   [[buffer(0)]],
        device const float* unary        [[buffer(1)]],
        device const int* candidates     [[buffer(2)]],
        device const ushort* predBook    [[buffer(3)]],
        device const ushort* succBook    [[buffer(4)]],
        device int* draftTokensOut       [[buffer(5)]],
        constant int& anchorToken        [[buffer(6)]],
        constant uint& draftCount        [[buffer(7)]],
        constant uint& topK              [[buffer(8)]],
        constant uint& vocab             [[buffer(9)]],
        constant float& softcap          [[buffer(10)]],
        constant uint& softcapMode       [[buffer(11)]],
        constant uint& rank              [[buffer(12)]],
        constant uint& codebookVocab     [[buffer(13)]],
        uint ti [[thread_index_in_threadgroup]]) {
    const uint candVocab = min(vocab, codebookVocab);
    if (candVocab == 0u || codebookVocab == 0u) {
        if (ti == 0u) {
            for (uint pos = 0; pos < draftCount; ++pos) draftTokensOut[pos] = 0;
        }
        return;
    }
    const uint simd_id = ti >> 5u;
    const uint lane = ti & 31u;
    const uint safeTopK = min(topK, 16u);
    threadgroup float sScores[16];
    threadgroup int   sCands[16];
    threadgroup float sSums[8];
    threadgroup int   sWinner;

    int pred = (anchorToken >= 0 && anchorToken < int(codebookVocab) && anchorToken != 0x7fffffff) ? anchorToken : 0;
    const bool fastRank256 = (rank == 256u)
        && (((size_t)predBook & 15u) == 0u)
        && (((size_t)succBook & 15u) == 0u)
        && (((size_t)hiddenProj & 15u) == 0u);

    if (fastRank256) {
        const uint r8 = lane * 8u;
        for (uint pos = 0; pos < draftCount; ++pos) {
            device const float4* hp4 = (device const float4*)(hiddenProj + (size_t)pos * 256u + r8);
            const float4 h0 = hp4[0], h1 = hp4[1];
            const uint4 pb = *((device const uint4*)(predBook + (size_t)pred * 256u + r8));
            const float4 p0 = float4(
                dflash_bf16_to_f32(ushort(pb.x & 0xFFFFu)),
                dflash_bf16_to_f32(ushort(pb.x >> 16u)),
                dflash_bf16_to_f32(ushort(pb.y & 0xFFFFu)),
                dflash_bf16_to_f32(ushort(pb.y >> 16u))) * h0;
            const float4 p1 = float4(
                dflash_bf16_to_f32(ushort(pb.z & 0xFFFFu)),
                dflash_bf16_to_f32(ushort(pb.z >> 16u)),
                dflash_bf16_to_f32(ushort(pb.w & 0xFFFFu)),
                dflash_bf16_to_f32(ushort(pb.w >> 16u))) * h1;

            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint k = simd_id + pass * 8u;
                if (k < safeTopK) {
                    const int rawCand = candidates[pos * 16u + k];
                    const bool validCand = (rawCand >= 0 && rawCand < int(candVocab) && rawCand != 0x7fffffff);
                    const int cand = validCand ? rawCand : 0;
                    const uint4 sb = *((device const uint4*)(succBook + (size_t)cand * 256u + r8));
                    const float4 s0 = float4(
                        dflash_bf16_to_f32(ushort(sb.x & 0xFFFFu)),
                        dflash_bf16_to_f32(ushort(sb.x >> 16u)),
                        dflash_bf16_to_f32(ushort(sb.y & 0xFFFFu)),
                        dflash_bf16_to_f32(ushort(sb.y >> 16u)));
                    const float4 s1 = float4(
                        dflash_bf16_to_f32(ushort(sb.z & 0xFFFFu)),
                        dflash_bf16_to_f32(ushort(sb.z >> 16u)),
                        dflash_bf16_to_f32(ushort(sb.w & 0xFFFFu)),
                        dflash_bf16_to_f32(ushort(sb.w >> 16u)));
                    const float edge = simd_sum(dot(p0, s0) + dot(p1, s1));
                    if (lane == 0u) {
                        if (validCand) {
                            float u = unary[pos * 16u + k];
                            const bool ok = qw_is_finite_bits(u) && qw_is_finite_bits(edge);
                            if (softcapMode == 1u && softcap > 0.0f) {
                                u = dflash_apply_softcap(u, softcap);
                            }
                            float rawScore = u + edge;
                            if (softcapMode == 2u && softcap > 0.0f) {
                                rawScore = dflash_apply_softcap(rawScore, softcap);
                            }
                            sScores[k] = (ok && qw_is_finite_bits(rawScore)) ? max(rawScore, -1e30f) : -1e30f;
                            sCands[k] = cand;
                        } else {
                            sScores[k] = -3.4e38f;
                            sCands[k] = 0;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ti == 0u) {
                float bestScore = -3.4e38f;
                int bestToken = 0;
                for (uint k = 0; k < safeTopK; ++k) {
                    if (sScores[k] > bestScore) {
                        bestScore = sScores[k];
                        bestToken = sCands[k];
                    }
                }
                sWinner = bestToken;
                draftTokensOut[pos] = bestToken;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            pred = sWinner;
        }
        return;
    }
    for (uint pos = 0; pos < draftCount; ++pos) {
        float bestScore = -3.4e38f;
        int bestToken = 0;

        for (uint k = 0; k < safeTopK; ++k) {
            int rawCand = candidates[pos * 16u + k];
            bool validCand = (rawCand >= 0 && rawCand < int(candVocab) && rawCand != 0x7fffffff);
            int cand = validCand ? rawCand : 0;
            float localSum = 0.0f;
            for (uint r = ti; r < rank; r += 256u) {
                float hVal = hiddenProj[(size_t)pos * rank + r];
                float pVal = dflash_bf16_to_f32(predBook[(size_t)pred * rank + r]) * hVal;
                float sVal = dflash_bf16_to_f32(succBook[(size_t)cand * rank + r]);
                localSum += pVal * sVal;
            }
            float prod = simd_sum(localSum);
            if (lane == 0u) sSums[simd_id] = prod;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ti == 0u && validCand) {
                float edge = 0.0f;
                for (uint s = 0; s < 8u; ++s) edge += sSums[s];
                float u = unary[pos * 16u + k];
                bool ok = qw_is_finite_bits(u) && qw_is_finite_bits(edge);
                if (softcapMode == 1u && softcap > 0.0f) {
                    u = dflash_apply_softcap(u, softcap);
                }
                float rawScore = u + edge;
                if (softcapMode == 2u && softcap > 0.0f) {
                    rawScore = dflash_apply_softcap(rawScore, softcap);
                }
                float score = (ok && qw_is_finite_bits(rawScore)) ? max(rawScore, -1e30f) : -1e30f;
                if (score > bestScore) {
                    bestScore = score;
                    bestToken = cand;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (ti == 0u) {
            sWinner = bestToken;
            draftTokensOut[pos] = bestToken;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pred = sWinner;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct DFlashStochasticSelectorP {
    int   anchorToken;
    uint  draftCount;
    uint  topK;
    uint  vocab;
    float softcap;
    uint  softcapMode;
    uint  rank;
    uint  codebookVocab;
    float temperature;
    uint  filterTopK;
    float filterTopP;
    uint  seedHi;
    uint  seedLo;
    uint  philoxBaseLo;
    uint  philoxBaseHi;
    uint  reserved;
};

static inline void dflash_score_candidates(
        device const float* hiddenProj,
        device const float* unary,
        device const int* candidates,
        device const ushort* predBook,
        device const ushort* succBook,
        uint pos, int pred, uint safeTopK, uint candVocab,
        float softcap, uint softcapMode, uint rank, bool fastRank256,
        uint ti, threadgroup float* sScores, threadgroup int* sCands,
        threadgroup uint* sValid, threadgroup float* sSums) {
    const uint simd_id = ti >> 5u;
    const uint lane = ti & 31u;
    if (fastRank256) {
        const uint r8 = lane * 8u;
        device const float4* hp4 = (device const float4*)(hiddenProj + (size_t)pos * 256u + r8);
        const float4 h0 = hp4[0], h1 = hp4[1];
        const uint4 pb = *((device const uint4*)(predBook + (size_t)pred * 256u + r8));
        const float4 p0 = float4(
            dflash_bf16_to_f32(ushort(pb.x & 0xFFFFu)),
            dflash_bf16_to_f32(ushort(pb.x >> 16u)),
            dflash_bf16_to_f32(ushort(pb.y & 0xFFFFu)),
            dflash_bf16_to_f32(ushort(pb.y >> 16u))) * h0;
        const float4 p1 = float4(
            dflash_bf16_to_f32(ushort(pb.z & 0xFFFFu)),
            dflash_bf16_to_f32(ushort(pb.z >> 16u)),
            dflash_bf16_to_f32(ushort(pb.w & 0xFFFFu)),
            dflash_bf16_to_f32(ushort(pb.w >> 16u))) * h1;
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint k = simd_id + pass * 8u;
            if (k < safeTopK) {
                const int rawCand = candidates[pos * 16u + k];
                const bool validCand = (rawCand >= 0 && rawCand < int(candVocab) && rawCand != 0x7fffffff);
                const int cand = validCand ? rawCand : 0;
                const uint4 sb = *((device const uint4*)(succBook + (size_t)cand * 256u + r8));
                const float4 s0 = float4(
                    dflash_bf16_to_f32(ushort(sb.x & 0xFFFFu)),
                    dflash_bf16_to_f32(ushort(sb.x >> 16u)),
                    dflash_bf16_to_f32(ushort(sb.y & 0xFFFFu)),
                    dflash_bf16_to_f32(ushort(sb.y >> 16u)));
                const float4 s1 = float4(
                    dflash_bf16_to_f32(ushort(sb.z & 0xFFFFu)),
                    dflash_bf16_to_f32(ushort(sb.z >> 16u)),
                    dflash_bf16_to_f32(ushort(sb.w & 0xFFFFu)),
                    dflash_bf16_to_f32(ushort(sb.w >> 16u)));
                const float edge = simd_sum(dot(p0, s0) + dot(p1, s1));
                if (lane == 0u) {
                    if (validCand) {
                        float u = unary[pos * 16u + k];
                        const bool ok = qw_is_finite_bits(u) && qw_is_finite_bits(edge);
                        if (softcapMode == 1u && softcap > 0.0f) u = dflash_apply_softcap(u, softcap);
                        float rawScore = u + edge;
                        if (softcapMode == 2u && softcap > 0.0f) rawScore = dflash_apply_softcap(rawScore, softcap);
                        sScores[k] = (ok && qw_is_finite_bits(rawScore)) ? max(rawScore, -1e30f) : -1e30f;
                        sCands[k] = cand;
                        sValid[k] = 1u;
                    } else {
                        sScores[k] = -3.4e38f;
                        sCands[k] = 0;
                        sValid[k] = 0u;
                    }
                }
            }
        }
        return;
    }
    for (uint k = 0u; k < safeTopK; ++k) {
        const int rawCand = candidates[pos * 16u + k];
        const bool validCand = (rawCand >= 0 && rawCand < int(candVocab) && rawCand != 0x7fffffff);
        const int cand = validCand ? rawCand : 0;
        float localSum = 0.0f;
        for (uint r = ti; r < rank; r += 256u) {
            float hVal = hiddenProj[(size_t)pos * rank + r];
            float pVal = dflash_bf16_to_f32(predBook[(size_t)pred * rank + r]) * hVal;
            localSum += pVal * dflash_bf16_to_f32(succBook[(size_t)cand * rank + r]);
        }
        float prod = simd_sum(localSum);
        if (lane == 0u) sSums[simd_id] = prod;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ti == 0u) {
            if (validCand) {
                float edge = 0.0f;
                for (uint s = 0u; s < 8u; ++s) edge += sSums[s];
                float u = unary[pos * 16u + k];
                bool ok = qw_is_finite_bits(u) && qw_is_finite_bits(edge);
                if (softcapMode == 1u && softcap > 0.0f) u = dflash_apply_softcap(u, softcap);
                float rawScore = u + edge;
                if (softcapMode == 2u && softcap > 0.0f) rawScore = dflash_apply_softcap(rawScore, softcap);
                sScores[k] = (ok && qw_is_finite_bits(rawScore)) ? max(rawScore, -1e30f) : -1e30f;
                sCands[k] = cand;
                sValid[k] = 1u;
            } else {
                sScores[k] = -3.4e38f;
                sCands[k] = 0;
                sValid[k] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Stochastic sequential pairwise CandidateSelector exporting sorted sparse proposals for GPU LC verify.
// Grid = (1, 1, 1), threadsPerThreadgroup = (256, 1, 1).
kernel void qwg_dflash_selector_stochastic(
        device const float* hiddenProj         [[buffer(0)]],
        device const float* unary              [[buffer(1)]],
        device const int* candidates           [[buffer(2)]],
        device const ushort* predBook          [[buffer(3)]],
        device const ushort* succBook          [[buffer(4)]],
        device int* draftTokensOut             [[buffer(5)]],
        device QWSpecHeader* proposalHeaders   [[buffer(6)]],
        device uint* proposalIds               [[buffer(7)]],
        device float* proposalProbs            [[buffer(8)]],
        constant DFlashStochasticSelectorP& p  [[buffer(9)]],
        uint ti [[thread_index_in_threadgroup]]) {
    const uint candVocab = min(p.vocab, p.codebookVocab);
    const float safeTemp = max(p.temperature, 1e-6f);
    if (candVocab == 0u || p.codebookVocab == 0u) {
        if (ti == 0u) {
            for (uint pos = 0u; pos < p.draftCount; ++pos) {
                draftTokensOut[pos] = 0;
                QWSpecHeader hdr = {0, 0u, 1u, 0u, 1u, 0.0f, 0.0f, 0.0f, 1.0f, -3.4e38f,
                                    safeTemp, p.filterTopK, p.filterTopP, 0, 0.0f, 0u};
                proposalHeaders[pos] = hdr;
                proposalIds[(size_t)pos * QW_SPEC_MAX_CAND] = 0u;
                proposalProbs[(size_t)pos * QW_SPEC_MAX_CAND] = 1.0f;
            }
        }
        return;
    }

    const uint safeTopK = min(max(1u, p.topK), 16u);
    threadgroup float sScores[16];
    threadgroup int   sCands[16];
    threadgroup uint  sValid[16];
    threadgroup uint  sIds[16];
    threadgroup float sVals[16];
    threadgroup float sSums[8];
    threadgroup int   sWinner;

    int pred = (p.anchorToken >= 0 && p.anchorToken < int(p.codebookVocab) && p.anchorToken != 0x7fffffff)
        ? p.anchorToken : 0;
    const bool fastRank256 = (p.rank == 256u)
        && (((size_t)predBook & 15u) == 0u)
        && (((size_t)succBook & 15u) == 0u)
        && (((size_t)hiddenProj & 15u) == 0u);
    const float invT = 1.0f / safeTemp;

    for (uint pos = 0u; pos < p.draftCount; ++pos) {
        dflash_score_candidates(
            hiddenProj, unary, candidates, predBook, succBook,
            pos, pred, safeTopK, candVocab, p.softcap, p.softcapMode,
            p.rank, fastRank256, ti, sScores, sCands, sValid, sSums);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ti == 0u) {
            uint n = 0u;
            for (uint k = 0u; k < safeTopK; ++k) {
                if (sValid[k] == 0u) continue;
                uint id = uint(sCands[k]);
                float sc = sScores[k];
                bool dup = false;
                for (uint j = 0u; j < n; ++j) {
                    if (sIds[j] == id) {
                        if (sc > sVals[j]) sVals[j] = sc;
                        dup = true;
                        break;
                    }
                }
                if (!dup) { sIds[n] = id; sVals[n] = sc; ++n; }
            }
            float maxScore = 0.0f;
            uint keepN = 1u;
            if (n == 0u) {
                sIds[0] = 0u;
                sVals[0] = 1.0f;
            } else {
                for (uint i = 1u; i < n; ++i) {
                    uint keyId = sIds[i];
                    float keyV = sVals[i];
                    uint j = i;
                    while (j > 0u && (sVals[j - 1u] < keyV || (sVals[j - 1u] == keyV && sIds[j - 1u] > keyId))) {
                        sIds[j] = sIds[j - 1u];
                        sVals[j] = sVals[j - 1u];
                        --j;
                    }
                    sIds[j] = keyId;
                    sVals[j] = keyV;
                }
                maxScore = sVals[0];
                float sumP = 0.0f;
                for (uint i = 0u; i < n; ++i) {
                    float w = qw_safe_exp((sVals[i] - maxScore) * invT);
                    sVals[i] = qw_is_finite_bits(w) ? w : 0.0f;
                    sumP += sVals[i];
                }
                if (!(sumP > 0.0f && qw_is_finite_bits(sumP))) {
                    sVals[0] = 1.0f;
                    keepN = 1u;
                } else {
                    float invS = 1.0f / sumP;
                    for (uint i = 0u; i < n; ++i) sVals[i] *= invS;
                    uint effK = (p.filterTopK > 0u) ? min(n, p.filterTopK) : n;
                    keepN = effK;
                    if (p.filterTopP > 0.0f && p.filterTopP < 1.0f) {
                        float cum = 0.0f;
                        keepN = effK;
                        for (uint i = 0u; i < effK; ++i) {
                            cum += sVals[i];
                            if (cum >= p.filterTopP) { keepN = i + 1u; break; }
                        }
                    }
                    float normMass = 0.0f;
                    for (uint i = 0u; i < keepN; ++i) normMass += sVals[i];
                    if (normMass > 0.0f && qw_is_finite_bits(normMass)) {
                        float invM = 1.0f / normMass;
                        for (uint i = 0u; i < keepN; ++i) sVals[i] *= invM;
                    } else {
                        sVals[0] = 1.0f;
                        keepN = 1u;
                    }
                }
                for (uint i = 1u; i < keepN; ++i) {
                    uint keyId = sIds[i];
                    float keyP = sVals[i];
                    uint j = i;
                    while (j > 0u && sIds[j - 1u] > keyId) {
                        sIds[j] = sIds[j - 1u];
                        sVals[j] = sVals[j - 1u];
                        --j;
                    }
                    sIds[j] = keyId;
                    sVals[j] = keyP;
                }
            }

            float u = qw_philox_u24_offset(p.philoxBaseLo, p.philoxBaseHi, ulong(pos), p.seedHi, p.seedLo);
            float cdf = 0.0f;
            uint chosen = sIds[keepN - 1u];
            for (uint i = 0u; i < keepN; ++i) {
                cdf += sVals[i];
                if (u < cdf) { chosen = sIds[i]; break; }
            }
            draftTokensOut[pos] = int(chosen);
            QWSpecHeader hdr = {
                int(chosen), 0u, keepN, 0u, 1u,
                maxScore, 0.0f, 0.0f, 1.0f, -3.4e38f,
                safeTemp, p.filterTopK, p.filterTopP,
                int(chosen), 0.0f, 0u
            };
            proposalHeaders[pos] = hdr;
            device uint* dstIds = proposalIds + (size_t)pos * QW_SPEC_MAX_CAND;
            device float* dstProbs = proposalProbs + (size_t)pos * QW_SPEC_MAX_CAND;
            for (uint i = 0u; i < keepN; ++i) {
                dstIds[i] = sIds[i];
                dstProbs[i] = sVals[i];
            }
            sWinner = int(chosen);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pred = (sWinner >= 0 && sWinner < int(p.codebookVocab)) ? sWinner : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
