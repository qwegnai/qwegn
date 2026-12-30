// qw_dfly2.metal — DFly2.1 core kernels (fuse012, RoPE prep, 4-slot shared-KV MLA, index capture).
// Head Top-K and logit_correction kernels live in qw_dfly2_head.metal.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_fastmath_safe.metalh"
#include "../include/qw_mla_params.metalh"
using namespace metal;

struct DFlyFuse012Params {
    uint B;
    uint H;
    uint flags; // bit 0: add gate1*f to row 1, bit 1: add gate2*f to row 2
};

struct DFlyBlockAttnParams {
    uint  B;
    uint  qHeads;
    uint  kvLoraRank;
    uint  ropeDim;
    uint  indexTopK;
    uint  kPeRingMask;
    uint  hasSink;
    uint  denseCtxLen; // > 0: attend target positions 0..<denseCtxLen directly
    float scale;
    uint  kPePolarScaleByteOff;
};

struct DFlyKVRopePrepParams {
    uint  B;
    uint  qHeads;
    uint  nopeDim;
    uint  kvLoraRank;
    uint  ropeDim;
    uint  pos0;
    float rmsEps;
    float mscale;
};

struct DFlyGateMulParams {
    uint count;
    uint mode; // 0: a *= sigmoid(b), 1: a = silu(a) * b
};

struct DFlyCaptureIndexParams {
    uint srcRowOffset;
    uint dstSlotOffset;
    uint rows;
    uint listStride;
    uint topK;
};

static inline float qw_dfly_load_kv_scalar(
    device const uchar* poolBytes,
    uint pg, uint pageOff, uint col, uint halfRank, uint kvMode)
{
    if (kvMode == 0u) {
        return float(((device const half*)poolBytes)[((size_t)pg * 256u + pageOff) * halfRank + col]);
    } else if (kvMode == 1u) {
        const size_t dataBytes = 256ul * halfRank;
        const size_t pageBytes = dataBytes + 512ul;
        device const uchar* pb = poolBytes + (size_t)pg * pageBytes;
        const float sc = float(*((device const half*)(pb + dataBytes + (size_t)pageOff * 2ul)));
        return float(((device const char*)(pb + (size_t)pageOff * halfRank))[col]) * sc;
    } else {
        const size_t halfBytes = halfRank >> 1u;
        const size_t dataBytes = 256ul * halfBytes;
        const uint nGroups = max(1u, halfRank >> 7u);
        const size_t scaleBytes = 256ul * nGroups * 4ul;
        const size_t pageBytes = dataBytes + scaleBytes;
        device const uchar* pb = poolBytes + (size_t)pg * pageBytes;
        const uint gIdx = col >> 7u;
        const half2 sm = *((device const half2*)(pb + dataBytes) + (size_t)pageOff * nGroups + gIdx);
        const uchar b = pb[(size_t)pageOff * halfBytes + (col >> 1u)];
        const uint nib = ((col & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
        return fma(float(nib), float(sm.x), float(sm.y));
    }
}

kernel void qwg_dfly_mtp_fuse012(
    device half*                  x       [[buffer(0)]],
    device const half*            f       [[buffer(1)]],
    device const float*           gate0   [[buffer(2)]],
    device const float*           gate1   [[buffer(3)]],
    device const float*           gate2   [[buffer(4)]],
    constant DFlyFuse012Params&   p       [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.H) return;
    const float fv = float(f[tid]);
    x[tid] = half(float(x[tid]) + gate0[tid] * fv);
    if ((p.flags & 1u) != 0u && p.B > 1u) {
        x[p.H + tid] = half(float(x[p.H + tid]) + gate1[tid] * fv);
    }
    if ((p.flags & 2u) != 0u && p.B > 2u) {
        x[2u * p.H + tid] = half(float(x[2u * p.H + tid]) + gate2[tid] * fv);
    }
}

kernel void qwg_dfly_kv_rope_prep(
    device const half*              qBOut    [[buffer(0)]],
    device const half*              kvAOut   [[buffer(1)]],
    device const half*              kvANorm  [[buffer(2)]],
    device const float*             invFreq  [[buffer(3)]],
    device half*                    qRopeOut [[buffer(4)]],
    device half*                    dCKVOut  [[buffer(5)]],
    device half*                    dKPeOut  [[buffer(6)]],
    constant DFlyKVRopePrepParams&  p        [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint ti    [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint s = tgid.x;
    if (s >= p.B) return;
    const uint halfRope = p.ropeDim >> 1u;
    const uint kvStride = p.kvLoraRank + p.ropeDim;
    const uint qStride = p.qHeads * (p.nopeDim + p.ropeDim);
    const uint qRopeBase = p.qHeads * p.nopeDim;
    const float posF = float(p.pos0 + s);

    threadgroup float tgRed[4];
    device const half* kvRow = kvAOut + (size_t)s * kvStride;
    float ss = 0.0f;
    for (uint d = ti; d < p.kvLoraRank; d += 128u) {
        const float v = float(kvRow[d]);
        ss += v * v;
    }
    const float sgSum = simd_sum(ss);
    if (lane == 0u) tgRed[sg] = sgSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rstd = rsqrt((tgRed[0] + tgRed[1] + tgRed[2] + tgRed[3]) / float(p.kvLoraRank) + p.rmsEps);
    device half* cOut = dCKVOut + (size_t)s * p.kvLoraRank;
    for (uint d = ti; d < p.kvLoraRank; d += 128u) {
        cOut[d] = half(float(kvRow[d]) * rstd * float(kvANorm[d]));
    }

    device const half* krIn = kvRow + p.kvLoraRank;
    device half* krOut = dKPeOut + (size_t)s * p.ropeDim;
    for (uint j = ti; j < halfRope; j += 128u) {
        const float ang = posF * invFreq[j];
        const float c = cos(ang) * p.mscale, sn = sin(ang) * p.mscale;
        const float x0 = float(krIn[2u * j]);
        const float x1 = float(krIn[2u * j + 1u]);
        krOut[2u * j] = half(x0 * c - x1 * sn);
        krOut[2u * j + 1u] = half(x1 * c + x0 * sn);
    }

    device const half* qrInBase = qBOut + (size_t)s * qStride + qRopeBase;
    device half* qrOutBase = qRopeOut + (size_t)s * (p.qHeads * p.ropeDim);
    for (uint idx = ti; idx < p.qHeads * halfRope; idx += 128u) {
        const uint h = idx / halfRope;
        const uint j = idx - h * halfRope;
        const float ang = posF * invFreq[j];
        const float c = cos(ang) * p.mscale, sn = sin(ang) * p.mscale;
        const float x0 = float(qrInBase[h * p.ropeDim + 2u * j]);
        const float x1 = float(qrInBase[h * p.ropeDim + 2u * j + 1u]);
        qrOutBase[h * p.ropeDim + 2u * j] = half(x0 * c - x1 * sn);
        qrOutBase[h * p.ropeDim + 2u * j + 1u] = half(x1 * c + x0 * sn);
    }
}

kernel void qwg_dfly_gate_mul_f16(
    device half*                a   [[buffer(0)]],
    device const half*          b   [[buffer(1)]],
    constant DFlyGateMulParams& p   [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.count) return;
    const float av = float(a[tid]);
    const float bv = float(b[tid]);
    if (p.mode == 0u) {
        a[tid] = half(av * (1.0f / (1.0f + exp(-bv))));
    } else {
        a[tid] = half((av / (1.0f + exp(-av))) * bv);
    }
}

// 4-slot shared-KV MLA block attention (reads each target KV token once for up to 4 draft slots).
template <uint KV_MODE>
static inline void qw_dfly_mla_block_attn_impl(
    device const half*            qAbs,
    device const half*            qRope,
    device const uchar*           kPool,
    device const uchar*           vPool,
    device const int*             kTable,
    device const int*             vTable,
    device const half*            kPeCache,
    device const int*             idxSnapshots,
    device const int*             idxCounts,
    device const float*           sinks,
    device const half*            draftCKV,
    device const half*            draftKPe,
    device half*                  outLatent,
    constant DFlyBlockAttnParams& p,
    uint2 tgid, uint ti, uint sg, uint lane,
    threadgroup float* tgAcc,
    threadgroup float tgRed[2][4][4])
{
    const uint h = tgid.x;
    if (h >= p.qHeads) return;

    const uint halfRank = p.kvLoraRank >> 1u;
    const uint ctxCnt = (p.denseCtxLen > 0u) ? p.denseCtxLen : uint(max(0, idxCounts[0]));
    device const int* rowIdx = idxSnapshots;
    const float scale = p.scale;

    if (p.kvLoraRank <= 512u) {
        const uint sBase = tgid.y * 4u;
        if (sBase >= p.B) return;
        const uint sCnt = min(4u, p.B - sBase);
        const uint kMax = (p.kvLoraRank + 127u) >> 7u;
        float qReg[4][4];
        float accReg[4][4];
        float mState[4];
        float lState[4];
        float kvReg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint sl = 0u; sl < 4u; ++sl) {
            mState[sl] = (p.hasSink != 0u) ? sinks[h] : -INFINITY;
            lState[sl] = (p.hasSink != 0u) ? 1.0f : 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                qReg[sl][k] = 0.0f;
                accReg[sl][k] = 0.0f;
            }
            if (sl < sCnt) {
                device const half* qaRow = qAbs + ((size_t)(sBase + sl) * p.qHeads + h) * p.kvLoraRank;
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    const uint d = ti + (k << 7u);
                    if (d < p.kvLoraRank) qReg[sl][k] = float(qaRow[d]);
                }
            }
        }

        uint step = 0u;
        auto onlineUpdate = [&](uint sl, float score) {
            if (score > mState[sl]) {
                const float corr = isfinite(mState[sl]) ? exp(mState[sl] - score) : 0.0f;
                lState[sl] = lState[sl] * corr + 1.0f;
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    if (k < kMax) accReg[sl][k] = fma(accReg[sl][k], corr, kvReg[k]);
                }
                mState[sl] = score;
            } else {
                const float w = exp(score - mState[sl]);
                lState[sl] += w;
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    if (k < kMax) accReg[sl][k] = fma(w, kvReg[k], accReg[sl][k]);
                }
            }
        };

        for (uint ci = 0u; ci < ctxCnt; ++ci) {
            const int posI = (p.denseCtxLen > 0u) ? int(ci) : rowIdx[ci];
            if (posI < 0) continue;
            const uint pos = uint(posI);
            const uint pgK = uint(kTable[pos >> 8u]), pgV = uint(vTable[pos >> 8u]);
            const uint pageOff = pos & 255u;
            const uint peRow = (p.kPeRingMask != 0u) ? (pos & p.kPeRingMask) : pos;
            float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                const uint d = ti + (k << 7u);
                if (d < p.kvLoraRank) {
                    const bool lo = (d < halfRank);
                    kvReg[k] = qw_dfly_load_kv_scalar(
                        lo ? kPool : vPool, lo ? pgK : pgV, pageOff, lo ? d : (d - halfRank), halfRank, KV_MODE);
                    #pragma unroll
                    for (uint sl = 0u; sl < 4u; ++sl) part[sl] = fma(qReg[sl][k], kvReg[k], part[sl]);
                }
            }
            for (uint r = ti; r < p.ropeDim; r += 128u) {
                const float kp = qw_mla_dsa_load_kpe_scalar(kPeCache, peRow, p.ropeDim, r, p.kPePolarScaleByteOff);
                #pragma unroll
                for (uint sl = 0u; sl < 4u; ++sl) {
                    if (sl < sCnt) {
                        device const half* qrRow = qRope + ((size_t)(sBase + sl) * p.qHeads + h) * p.ropeDim;
                        part[sl] = fma(float(qrRow[r]), kp, part[sl]);
                    }
                }
            }
            const uint ping = step & 1u;
            #pragma unroll
            for (uint sl = 0u; sl < 4u; ++sl) {
                const float sgSum = simd_sum(part[sl]);
                if (lane == 0u) tgRed[ping][sl][sg] = sgSum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint sl = 0u; sl < 4u; ++sl) {
                if (sl < sCnt) {
                    const float tot = (tgRed[ping][sl][0] + tgRed[ping][sl][1])
                                    + (tgRed[ping][sl][2] + tgRed[ping][sl][3]);
                    onlineUpdate(sl, tot * scale);
                }
            }
            ++step;
        }

        const uint maxS = sBase + sCnt - 1u;
        for (uint j = 0u; j <= maxS; ++j) {
            device const half* ckRow = draftCKV + (size_t)j * p.kvLoraRank;
            device const half* krRow = draftKPe + (size_t)j * p.ropeDim;
            float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                const uint d = ti + (k << 7u);
                if (d < p.kvLoraRank) {
                    kvReg[k] = float(ckRow[d]);
                    #pragma unroll
                    for (uint sl = 0u; sl < 4u; ++sl) part[sl] = fma(qReg[sl][k], kvReg[k], part[sl]);
                }
            }
            for (uint r = ti; r < p.ropeDim; r += 128u) {
                const float kp = float(krRow[r]);
                #pragma unroll
                for (uint sl = 0u; sl < 4u; ++sl) {
                    if (sl < sCnt) {
                        device const half* qrRow = qRope + ((size_t)(sBase + sl) * p.qHeads + h) * p.ropeDim;
                        part[sl] = fma(float(qrRow[r]), kp, part[sl]);
                    }
                }
            }
            const uint ping = step & 1u;
            #pragma unroll
            for (uint sl = 0u; sl < 4u; ++sl) {
                const float sgSum = simd_sum(part[sl]);
                if (lane == 0u) tgRed[ping][sl][sg] = sgSum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint sl = 0u; sl < 4u; ++sl) {
                if (sl < sCnt && j <= (sBase + sl)) {
                    const float tot = (tgRed[ping][sl][0] + tgRed[ping][sl][1])
                                    + (tgRed[ping][sl][2] + tgRed[ping][sl][3]);
                    onlineUpdate(sl, tot * scale);
                }
            }
            ++step;
        }

        #pragma unroll
        for (uint sl = 0u; sl < 4u; ++sl) {
            if (sl < sCnt) {
                const float invL = (lState[sl] > 0.0f) ? (1.0f / lState[sl]) : 0.0f;
                device half* dst = outLatent + ((size_t)(sBase + sl) * p.qHeads + h) * p.kvLoraRank;
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    const uint d = ti + (k << 7u);
                    if (d < p.kvLoraRank) dst[d] = half(accReg[sl][k] * invL);
                }
            }
        }
        return;
    }

    const uint s = tgid.y;
    if (s >= p.B) return;
    device const half* qaRow = qAbs + ((size_t)s * p.qHeads + h) * p.kvLoraRank;
    device const half* qrRow = qRope + ((size_t)s * p.qHeads + h) * p.ropeDim;
    float mState = -INFINITY, lState = 0.0f;
    if (p.hasSink != 0u) { mState = sinks[h]; lState = 1.0f; }
    device half* dst = outLatent + ((size_t)s * p.qHeads + h) * p.kvLoraRank;
    for (uint d = ti; d < p.kvLoraRank; d += 128u) tgAcc[d] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ci = 0u; ci < ctxCnt; ++ci) {
        const int posI = (p.denseCtxLen > 0u) ? int(ci) : rowIdx[ci];
        if (posI < 0) continue;
        const uint pos = uint(posI);
        const uint pgK = uint(kTable[pos >> 8u]), pgV = uint(vTable[pos >> 8u]);
        const uint pageOff = pos & 255u;
        const uint peRow = (p.kPeRingMask != 0u) ? (pos & p.kPeRingMask) : pos;
        float part = 0.0f;
        for (uint d = ti; d < p.kvLoraRank; d += 128u) {
            const bool lo = (d < halfRank);
            part += float(qaRow[d]) * qw_dfly_load_kv_scalar(lo ? kPool : vPool, lo ? pgK : pgV, pageOff, lo ? d : (d - halfRank), halfRank, KV_MODE);
        }
        for (uint r = ti; r < p.ropeDim; r += 128u) {
            part += float(qrRow[r]) * qw_mla_dsa_load_kpe_scalar(kPeCache, peRow, p.ropeDim, r, p.kPePolarScaleByteOff);
        }
        const float sgSum = simd_sum(part);
        if (lane == 0u) tgRed[0][0][sg] = sgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float score = (tgRed[0][0][0] + tgRed[0][0][1] + tgRed[0][0][2] + tgRed[0][0][3]) * p.scale;
        if (score > mState) {
            const float corr = isfinite(mState) ? exp(mState - score) : 0.0f;
            lState = lState * corr + 1.0f;
            for (uint d = ti; d < p.kvLoraRank; d += 128u) tgAcc[d] *= corr;
            mState = score;
        } else {
            lState += exp(score - mState);
        }
        const float w = exp(score - mState);
        for (uint d = ti; d < p.kvLoraRank; d += 128u) {
            const bool lo = (d < halfRank);
            tgAcc[d] += w * qw_dfly_load_kv_scalar(lo ? kPool : vPool, lo ? pgK : pgV, pageOff, lo ? d : (d - halfRank), halfRank, KV_MODE);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0u; j <= s; ++j) {
        device const half* ckRow = draftCKV + (size_t)j * p.kvLoraRank;
        device const half* krRow = draftKPe + (size_t)j * p.ropeDim;
        float part = 0.0f;
        for (uint d = ti; d < p.kvLoraRank; d += 128u) part += float(qaRow[d]) * float(ckRow[d]);
        for (uint r = ti; r < p.ropeDim; r += 128u) part += float(qrRow[r]) * float(krRow[r]);
        const float sgSum = simd_sum(part);
        if (lane == 0u) tgRed[0][0][sg] = sgSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float score = (tgRed[0][0][0] + tgRed[0][0][1] + tgRed[0][0][2] + tgRed[0][0][3]) * p.scale;
        if (score > mState) {
            const float corr = isfinite(mState) ? exp(mState - score) : 0.0f;
            lState = lState * corr + 1.0f;
            for (uint d = ti; d < p.kvLoraRank; d += 128u) tgAcc[d] *= corr;
            mState = score;
        } else {
            lState += exp(score - mState);
        }
        const float w = exp(score - mState);
        for (uint d = ti; d < p.kvLoraRank; d += 128u) tgAcc[d] += w * float(ckRow[d]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float invL = (lState > 0.0f) ? (1.0f / lState) : 0.0f;
    for (uint d = ti; d < p.kvLoraRank; d += 128u) dst[d] = half(tgAcc[d] * invL);
}

#define QW_DFLY_MLA_KERNEL(SUFFIX, MODE) \
kernel void qwg_dfly_mla_block_attn_##SUFFIX( \
    device const half*            qAbs         [[buffer(0)]], \
    device const half*            qRope        [[buffer(1)]], \
    device const uchar*           kPool        [[buffer(2)]], \
    device const uchar*           vPool        [[buffer(3)]], \
    device const int*             kTable       [[buffer(4)]], \
    device const int*             vTable       [[buffer(5)]], \
    device const half*            kPeCache     [[buffer(6)]], \
    device const int*             idxSnapshots [[buffer(7)]], \
    device const int*             idxCounts    [[buffer(8)]], \
    device const float*           sinks        [[buffer(9)]], \
    device const half*            draftCKV     [[buffer(10)]], \
    device const half*            draftKPe     [[buffer(11)]], \
    device half*                  outLatent    [[buffer(12)]], \
    constant DFlyBlockAttnParams& p            [[buffer(13)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint ti    [[thread_index_in_threadgroup]], \
    uint sg    [[simdgroup_index_in_threadgroup]], \
    uint lane  [[thread_index_in_simdgroup]]) { \
    threadgroup float tgAcc[1024]; \
    threadgroup float tgRed[2][4][4]; \
    qw_dfly_mla_block_attn_impl<MODE>( \
        qAbs, qRope, kPool, vPool, kTable, vTable, kPeCache, \
        idxSnapshots, idxCounts, sinks, draftCKV, draftKPe, outLatent, p, tgid, ti, sg, lane, tgAcc, tgRed); \
}

QW_DFLY_MLA_KERNEL(f16, 0u)
QW_DFLY_MLA_KERNEL(q8,  1u)
QW_DFLY_MLA_KERNEL(q4,  2u)

kernel void qwg_dfly_capture_index_snapshot(
    device const int*                blockList  [[buffer(0)]],
    device const int*                blockCount [[buffer(1)]],
    device int*                      snapOut    [[buffer(2)]],
    device int*                      cntOut     [[buffer(3)]],
    constant DFlyCaptureIndexParams& p          [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint ti [[thread_index_in_threadgroup]])
{
    if (tg >= p.rows) return;
    const uint srcRow = p.srcRowOffset + tg;
    const uint dstSlot = p.dstSlotOffset + tg;
    const uint cnt = min(uint(max(0, blockCount[srcRow])), p.topK);
    device const int* src = blockList + (size_t)srcRow * p.listStride;
    device int* dst = snapOut + (size_t)dstSlot * p.topK;
    for (uint i = ti; i < cnt; i += 256u) {
        dst[i] = src[i];
    }
    if (ti == 0u) {
        cntOut[dstSlot] = int(cnt);
    }
}
