// qw_dfly2_attn_split.metal — Split-K Shared-Slot coalesced block attention for DFly2.1 (kvLoraRank == 512).
// Shares each coalesced target KV read across up to 5 draft slots (4 tokens/barrier, 0 spills, < 5 KiB text).
#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_fastmath_safe.metalh"
#include "../include/qw_mla_params.metalh"
using namespace metal;

struct DFlySplitAttnParams {
    uint  B;
    uint  qHeads;
    uint  kvLoraRank;
    uint  ropeDim;
    uint  indexTopK;
    uint  kPeRingMask;
    uint  hasSink;
    uint  denseCtxLen;
    float scale;
    uint  kPePolarScaleByteOff;
    uint  splits;
    uint  reserved;
};

template <uint KV_MODE>
METAL_FUNC float4 qw_dfly_load_kv4(
    device const uchar* poolBytes,
    uint pg, uint pageOff, uint col4, uint halfRank)
{
    if constexpr (KV_MODE == 0u) {
        return float4(*(device const half4*)(((device const half*)poolBytes)
            + ((size_t)pg * 256ul + pageOff) * halfRank + col4));
    } else if constexpr (KV_MODE == 1u) {
        const size_t dataBytes = 256ul * halfRank;
        const size_t pageBytes = dataBytes + 512ul;
        device const uchar* pb = poolBytes + (size_t)pg * pageBytes;
        const float sc = float(*((device const half*)(pb + dataBytes + (size_t)pageOff * 2ul)));
        const char4 q4 = *(device const char4*)(pb + (size_t)pageOff * halfRank + col4);
        return float4(float(q4.x), float(q4.y), float(q4.z), float(q4.w)) * sc;
    } else {
        const size_t halfBytes = halfRank >> 1u;
        const size_t dataBytes = 256ul * halfBytes;
        const uint nGroups = max(1u, halfRank >> 7u);
        const size_t scaleBytes = 256ul * nGroups * 4ul;
        const size_t pageBytes = dataBytes + scaleBytes;
        device const uchar* pb = poolBytes + (size_t)pg * pageBytes;
        const uint gIdx = col4 >> 7u;
        const half2 sm = *((device const half2*)(pb + dataBytes) + (size_t)pageOff * nGroups + gIdx);
        const ushort pk = *(device const ushort*)(pb + (size_t)pageOff * halfBytes + (col4 >> 1u));
        const float s = float(sm.x), mn = float(sm.y);
        return float4(
            fma(float((pk >>  0u) & 0xFu), s, mn),
            fma(float((pk >>  4u) & 0xFu), s, mn),
            fma(float((pk >>  8u) & 0xFu), s, mn),
            fma(float((pk >> 12u) & 0xFu), s, mn)
        );
    }
}

METAL_FUNC float2 qw_dfly_load_kpe2(
    device const half* kPeCache, uint peRow, uint ropeDim, uint r2, uint kPePolarScaleByteOff)
{
    if (kPePolarScaleByteOff == 0u) {
        return float2(*(device const half2*)(kPeCache + (size_t)peRow * ropeDim + r2));
    }
    device const uchar* base = (device const uchar*)kPeCache;
    const float sc = float(*((device const half*)(base + kPePolarScaleByteOff) + peRow));
    const char2 q2 = *(device const char2*)(base + (size_t)peRow * 64ul + r2);
    return float2(float(q2.x), float(q2.y)) * sc;
}

// Grid: (qHeads, splits, (B + 4) / 5), TG: (128, 1, 1).
// Each TG owns 1 head x up to 5 slots and processes 2 target KV tokens per barrier (800 B TG SRAM, 0 spills).
template <uint KV_MODE>
METAL_FUNC void qw_dfly_mla_block_attn_split_impl(
    device const half*            qAbs,
    device const half*            qRope,
    device const uchar*           kPool,
    device const uchar*           vPool,
    device const int*             kTable,
    device const int*             vTable,
    device const half*            kPeCache,
    device const int*             idxSnapshots,
    device const int*             idxCounts,
    device float*                 partO,
    device float2*                partML,
    constant DFlySplitAttnParams& p,
    uint3 tgid, uint ti, uint sg, uint lane,
    threadgroup half*             shQRope,
    threadgroup float*            tgRed)
{
    constexpr uint BS = 5u;
    const uint h = tgid.x;
    const uint sp = tgid.y;
    const uint sBase = tgid.z * BS;
    if (h >= p.qHeads || sp >= p.splits || sBase >= p.B || p.kvLoraRank != 512u || p.ropeDim > 64u) return;
    const uint sCnt = min(BS, p.B - sBase);

    const uint ctxCnt = (p.denseCtxLen > 0u) ? p.denseCtxLen : uint(max(0, idxCounts[0]));
    const uint perSplit = (ctxCnt + p.splits - 1u) / p.splits;
    const uint ciStart = min(ctxCnt, sp * perSplit);
    const uint ciEnd = min(ctxCnt, ciStart + perSplit);

    const bool isLo = (ti < 64u);
    const uint col4 = (ti & 63u) << 2u;
    const uint halfRank = 256u;
    const float scale = p.scale;

    const uint ropeElems = BS * p.ropeDim;
    for (uint idx = ti; idx < (ropeElems >> 1u); idx += 128u) {
        const uint e = idx << 1u;
        const uint sl = e / p.ropeDim;
        const uint r = e - sl * p.ropeDim;
        half2 qv = half2(0.0h);
        if (sl < sCnt) {
            qv = *(device const half2*)(qRope + ((size_t)(sBase + sl) * p.qHeads + h) * p.ropeDim + r);
        }
        *(threadgroup half2*)(shQRope + sl * p.ropeDim + r) = qv;
    }

    half4  qReg[BS];
    float4 accReg[BS];
    float  mState[BS];
    float  lState[BS];
    #pragma unroll
    for (uint sl = 0u; sl < BS; ++sl) {
        mState[sl] = -INFINITY;
        lState[sl] = 0.0f;
        accReg[sl] = float4(0.0f);
        if (sl < sCnt) {
            device const half* qa = qAbs + ((size_t)(sBase + sl) * p.qHeads + h) * 512ul;
            qReg[sl] = *(device const half4*)(qa + (ti << 2u));
        } else {
            qReg[sl] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool hasRopeLane = ((ti << 1u) < p.ropeDim);
    const uint r2 = ti << 1u;
    uint ci = ciStart;
    while (ci < ciEnd) {
        const uint kCnt = min(2u, ciEnd - ci);
        float4 kv0 = float4(0.0f), kv1 = float4(0.0f);
        bool v0 = false, v1 = false;

        {
            const int posI = (p.denseCtxLen > 0u) ? int(ci) : idxSnapshots[ci];
            if (posI >= 0) {
                v0 = true;
                const uint pos = uint(posI);
                const uint pg = uint(isLo ? kTable[pos >> 8u] : vTable[pos >> 8u]);
                kv0 = qw_dfly_load_kv4<KV_MODE>(isLo ? kPool : vPool, pg, pos & 255u, col4, halfRank);
                float2 kp2 = float2(0.0f);
                if (hasRopeLane) {
                    const uint peRow = (p.kPeRingMask != 0u) ? (pos & p.kPeRingMask) : pos;
                    kp2 = qw_dfly_load_kpe2(kPeCache, peRow, p.ropeDim, r2, p.kPePolarScaleByteOff);
                }
                #pragma unroll
                for (uint sl = 0u; sl < BS; ++sl) {
                    float d = dot(float4(qReg[sl]), kv0);
                    if (hasRopeLane) {
                        const float2 qr2 = float2(*(threadgroup const half2*)(shQRope + sl * p.ropeDim + r2));
                        d = fma(qr2.x, kp2.x, fma(qr2.y, kp2.y, d));
                    }
                    const float sgSum = simd_sum(d);
                    if (lane == 0u) tgRed[sl * 4u + sg] = sgSum;
                }
            }
        }
        if (kCnt > 1u) {
            const int posI = (p.denseCtxLen > 0u) ? int(ci + 1u) : idxSnapshots[ci + 1u];
            if (posI >= 0) {
                v1 = true;
                const uint pos = uint(posI);
                const uint pg = uint(isLo ? kTable[pos >> 8u] : vTable[pos >> 8u]);
                kv1 = qw_dfly_load_kv4<KV_MODE>(isLo ? kPool : vPool, pg, pos & 255u, col4, halfRank);
                float2 kp2 = float2(0.0f);
                if (hasRopeLane) {
                    const uint peRow = (p.kPeRingMask != 0u) ? (pos & p.kPeRingMask) : pos;
                    kp2 = qw_dfly_load_kpe2(kPeCache, peRow, p.ropeDim, r2, p.kPePolarScaleByteOff);
                }
                #pragma unroll
                for (uint sl = 0u; sl < BS; ++sl) {
                    float d = dot(float4(qReg[sl]), kv1);
                    if (hasRopeLane) {
                        const float2 qr2 = float2(*(threadgroup const half2*)(shQRope + sl * p.ropeDim + r2));
                        d = fma(qr2.x, kp2.x, fma(qr2.y, kp2.y, d));
                    }
                    const float sgSum = simd_sum(d);
                    if (lane == 0u) tgRed[(BS + sl) * 4u + sg] = sgSum;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (v0) {
            #pragma unroll
            for (uint sl = 0u; sl < BS; ++sl) {
                if (sl < sCnt) {
                    const uint rBase = sl * 4u;
                    const float tot = ((tgRed[rBase] + tgRed[rBase + 1u])
                                     + (tgRed[rBase + 2u] + tgRed[rBase + 3u])) * scale;
                    if (tot > mState[sl]) {
                        const float corr = isfinite(mState[sl]) ? exp(mState[sl] - tot) : 0.0f;
                        lState[sl] = lState[sl] * corr + 1.0f;
                        accReg[sl] = fma(accReg[sl], float4(corr), kv0);
                        mState[sl] = tot;
                    } else {
                        const float w = exp(tot - mState[sl]);
                        lState[sl] += w;
                        accReg[sl] = fma(float4(w), kv0, accReg[sl]);
                    }
                }
            }
        }
        if (v1) {
            #pragma unroll
            for (uint sl = 0u; sl < BS; ++sl) {
                if (sl < sCnt) {
                    const uint rBase = (BS + sl) * 4u;
                    const float tot = ((tgRed[rBase] + tgRed[rBase + 1u])
                                     + (tgRed[rBase + 2u] + tgRed[rBase + 3u])) * scale;
                    if (tot > mState[sl]) {
                        const float corr = isfinite(mState[sl]) ? exp(mState[sl] - tot) : 0.0f;
                        lState[sl] = lState[sl] * corr + 1.0f;
                        accReg[sl] = fma(accReg[sl], float4(corr), kv1);
                        mState[sl] = tot;
                    } else {
                        const float w = exp(tot - mState[sl]);
                        lState[sl] += w;
                        accReg[sl] = fma(float4(w), kv1, accReg[sl]);
                    }
                }
            }
        }
        if (ci + kCnt < ciEnd) threadgroup_barrier(mem_flags::mem_threadgroup);
        ci += kCnt;
    }

    const size_t splitHeadBase = (size_t)sp * p.B * p.qHeads;
    #pragma unroll
    for (uint sl = 0u; sl < BS; ++sl) {
        if (sl < sCnt) {
            const size_t outIdx = splitHeadBase + (size_t)(sBase + sl) * p.qHeads + h;
            *(device float4*)(partO + outIdx * 512ul + (ti << 2u)) = accReg[sl];
            if (ti == 0u) partML[outIdx] = float2(mState[sl], lState[sl]);
        }
    }
}

#define QW_DFLY_SPLIT_KERNEL(SUFFIX, MODE) \
kernel void qwg_dfly_mla_block_attn_split_##SUFFIX( \
    device const half*            qAbs         [[buffer(0)]], \
    device const half*            qRope        [[buffer(1)]], \
    device const uchar*           kPool        [[buffer(2)]], \
    device const uchar*           vPool        [[buffer(3)]], \
    device const int*             kTable       [[buffer(4)]], \
    device const int*             vTable       [[buffer(5)]], \
    device const half*            kPeCache     [[buffer(6)]], \
    device const int*             idxSnapshots [[buffer(7)]], \
    device const int*             idxCounts    [[buffer(8)]], \
    device float*                 partO        [[buffer(9)]], \
    device float2*                partML       [[buffer(10)]], \
    constant DFlySplitAttnParams& p            [[buffer(11)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint ti    [[thread_index_in_threadgroup]], \
    uint sg    [[simdgroup_index_in_threadgroup]], \
    uint lane  [[thread_index_in_simdgroup]]) { \
    threadgroup half  shQRope[5u * 64u]; \
    threadgroup float tgRed[2u * 5u * 4u]; \
    qw_dfly_mla_block_attn_split_impl<MODE>( \
        qAbs, qRope, kPool, vPool, kTable, vTable, kPeCache, \
        idxSnapshots, idxCounts, partO, partML, p, tgid, ti, sg, lane, shQRope, tgRed); \
}

QW_DFLY_SPLIT_KERNEL(f16, 0u)
QW_DFLY_SPLIT_KERNEL(q8,  1u)
QW_DFLY_SPLIT_KERNEL(q4,  2u)

// Combines Split-K target partials with optional attention sinks and causal draft tokens (0..s).
// Grid: (qHeads, B, 1), TG: (128, 1, 1).
kernel void qwg_dfly_mla_block_attn_combine(
    device const half*            qAbs      [[buffer(0)]],
    device const half*            qRope     [[buffer(1)]],
    device const float*           sinks     [[buffer(2)]],
    device const half*            draftCKV  [[buffer(3)]],
    device const half*            draftKPe  [[buffer(4)]],
    device const float*           partO     [[buffer(5)]],
    device const float2*          partML    [[buffer(6)]],
    device half*                  outLatent [[buffer(7)]],
    constant DFlySplitAttnParams& p         [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint ti    [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x, s = tgid.y;
    if (h >= p.qHeads || s >= p.B || p.kvLoraRank != 512u) return;

    float mState = (p.hasSink != 0u) ? sinks[h] : -INFINITY;
    float lState = (p.hasSink != 0u) ? 1.0f : 0.0f;
    float4 acc = float4(0.0f);

    const size_t shOff = (size_t)s * p.qHeads + h;
    const size_t splitStride = (size_t)p.B * p.qHeads;
    for (uint sp = 0u; sp < p.splits; ++sp) {
        const size_t idx = (size_t)sp * splitStride + shOff;
        const float2 ml = partML[idx];
        if (ml.y <= 0.0f) continue;
        const float4 po = *(device const float4*)(partO + idx * 512ul + (ti << 2u));
        if (ml.x > mState) {
            const float corr = isfinite(mState) ? exp(mState - ml.x) : 0.0f;
            lState = lState * corr + ml.y;
            acc = fma(acc, float4(corr), po);
            mState = ml.x;
        } else {
            const float corr = exp(ml.x - mState);
            lState += ml.y * corr;
            acc = fma(po, float4(corr), acc);
        }
    }

    const float4 qv = float4(*(device const half4*)(qAbs + shOff * 512ul + (ti << 2u)));
    const bool hasRopeLane = ((ti << 1u) < p.ropeDim);
    const float2 qrv = hasRopeLane
        ? float2(*(device const half2*)(qRope + shOff * p.ropeDim + (ti << 1u)))
        : float2(0.0f);
    threadgroup float tgRed[4];

    for (uint j = 0u; j <= s; ++j) {
        const float4 ck = float4(*(device const half4*)(draftCKV + (size_t)j * 512ul + (ti << 2u)));
        float d = dot(qv, ck);
        if (hasRopeLane) {
            const float2 kr = float2(*(device const half2*)(draftKPe + (size_t)j * p.ropeDim + (ti << 1u)));
            d = fma(qrv.x, kr.x, fma(qrv.y, kr.y, d));
        }
        const float sgSum = simd_sum(d);
        if (lane == 0u) tgRed[sg] = sgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = ((tgRed[0] + tgRed[1]) + (tgRed[2] + tgRed[3])) * p.scale;
        if (tot > mState) {
            const float corr = isfinite(mState) ? exp(mState - tot) : 0.0f;
            lState = lState * corr + 1.0f;
            acc = fma(acc, float4(corr), ck);
            mState = tot;
        } else {
            const float w = exp(tot - mState);
            lState += w;
            acc = fma(float4(w), ck, acc);
        }
        if (j < s) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float invL = (lState > 0.0f) ? (1.0f / lState) : 0.0f;
    *(device half4*)(outLatent + shOff * 512ul + (ti << 2u)) = half4(acc * invL);
}
