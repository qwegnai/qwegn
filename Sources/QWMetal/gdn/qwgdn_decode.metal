#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "include/qw_dequant.metalh"
#include "include/qw_geometry_constants.metalh"
#include "include/qw_gdn_norm.metalh"
#include "qwgdn_decode_types.metalh"
using namespace metal;

// qwgdn_decode.metal — C12: GDN recurrent decode step (post-conv q̂k̂vz,
// state S[48][128k][128v] fp32, in place) + gated-norm epilogue.
//
// Recurrence (golden T0.3, oracle GatedDeltaNet == HF :159-173), per v-head
// h sharing key-head i = h/3 (oracle repeat_interleave(3)):
//   S ← S·exp(g);  kv[v]=Σ_k S[k,v]·k̂[k];  δ=(v−kv)·β;  S[k,v]+=k̂[k]·δ;
//   o[v]=Σ_k S[k,v]·q̂[k] (AFTER update).
// Then per-head GatedRMSNorm (kernel 2): o·rsqrt(mean(o²)+1e-6)·w ⊙ silu(z).
//
// v2 DESIGN (spec-12 "tile split … raced"): v1's column-ownership form
// (lane owns a v-column, 48 TG × 128 lanes) was MEASURED thread-starved —
// 6144 threads issue only 128 strided 4 B accesses each, and the 512 B
// inter-lane stride fragmented every k-row into 16 B sectors (p50 34.4 µs,
// ~2× slower than the state could physically stream). v2 splits the k-axis
// 8-way: 48 TG × 1024 lanes = 49,152 threads; lane = (v-column c = tid&127,
// k-chunk = tid>>7). Within a simdgroup the 32 lanes span 32 CONSECUTIVE
// columns ⇒ every k-row read is one fully coalesced 128 B line. Chunk
// folds cross simdgroups ⇒ two threadgroup-staged reductions (4 KiB red
// buffer, one barrier per phase) — the C09 staged-broadcast doctrine.
//
// ORDER LAW: the staged fold re-associates the fp32 k-sums vs the oracle's
// torch .sum(dim=0) tree. Deltas are fp32-rounding (~1e-7 relative); the
// binding question is whether 1000 compounding steps amplify them past the
// 1e-4 state gate — the parity test is the empirical verdict, and it was
// green with this exact fold order.
//
// Numerics: fp32 from load; q̂ already ×128^-0.5, k̂ already l2-normed
// (norming contract — the producer is the upstream prologue).

#define QW_CHUNKS 8u
#define QW_KC 16u            // k rows per chunk (128 / 8)

// Rejection replay only updates state; it omits readout, norm, and projections.
kernel void qwg_gdn_replay_state(
        device const half* y [[buffer(0)]],
        device const float* betas [[buffer(1)]],
        device const float* glog [[buffer(2)]],
        device float* state [[buffer(3)]],
        uint h [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint tptg [[threads_per_threadgroup]]) {
    const uint c = tid & 127u;
    const uint kch = tid >> 7u;
    const uint kChunks = max(1u, tptg >> 7u);
    const uint qCh = QW_GDN_QK_HEADS * 128u;
    const uint qkCh = 2u * qCh;
    device float* S = state + (uint64_t)h * 16384u;
    device const half* krow = y + qCh + (uint64_t)(h / QW_GDN_V_PER_QK) * 128u;
    const float eg_scalar = QW_GDN_VECTOR_DECAY ? 1.0f : exp(glog[h]);
    threadgroup float red[1024];
    float sreg[QW_KC];
    if (kChunks == 8u) {
        const uint k0 = kch * QW_KC;
        float kvp = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < QW_KC; ++j) {
            const uint k = k0 + j;
            const float eg = QW_GDN_VECTOR_DECAY ? glog[h * 128u + k] : eg_scalar;
            const float s = S[k * 128u + c] * eg;
            sreg[j] = s;
            kvp = fma(s, float(krow[k]), kvp);
        }
        red[tid] = kvp;
    } else {
        for (uint tile = kch; tile < QW_CHUNKS; tile += kChunks) {
            const uint tk0 = tile * QW_KC;
            float kvp = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < QW_KC; ++j) {
                const uint k = tk0 + j;
                const float eg = QW_GDN_VECTOR_DECAY ? glog[h * 128u + k] : eg_scalar;
                kvp = fma(S[k * 128u + c] * eg, float(krow[k]), kvp);
            }
            red[tile * 128u + c] = kvp;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float kv = 0.0f;
    for (uint q = 0u; q < QW_CHUNKS; q++) kv += red[q * 128u + c];
    const float delta = (float(y[qkCh + (uint64_t)h * 128u + c]) - kv) * betas[h];
    if (kChunks == 8u) {
        const uint k0 = kch * QW_KC;
        #pragma unroll
        for (uint j = 0u; j < QW_KC; ++j) {
            const uint k = k0 + j;
            S[k * 128u + c] = sreg[j] + float(krow[k]) * delta;
        }
    } else {
        for (uint tile = kch; tile < QW_CHUNKS; tile += kChunks) {
            const uint tk0 = tile * QW_KC;
            #pragma unroll
            for (uint j = 0u; j < QW_KC; ++j) {
                const uint k = tk0 + j;
                const float eg = QW_GDN_VECTOR_DECAY ? glog[h * 128u + k] : eg_scalar;
                S[k * 128u + c] = (S[k * 128u + c] * eg) + float(krow[k]) * delta;
            }
        }
    }
}

static inline void qwg_gdn_recurrent_row(
        device const half* y,
        device const float* betas,
        device const float* glog,
        device float* state,
        device float* o_raw,
        device const half* zrow,
        device const half* w,
        device half* o_out,
        device float* out_gs,
        device float* innovation,
        threadgroup float2* red,
        threadgroup float& rho_shared,
        threadgroup float* redNorm,
        uint h,
        uint tid,
        uint tptg) {
    const uint c = tid & 127u;           // v-column (32 consecutive per SG)
    const uint kch = tid >> 7u;          // k-chunk 0..7
    const uint kChunks = max(1u, tptg >> 7u);
    const uint i = h / QW_GDN_V_PER_QK;  // KEY head it shares
    const uint qCh = QW_GDN_QK_HEADS * 128u;
    const uint qkCh = 2u * qCh;
    const float beta = betas[h];
    const float eg_scalar = QW_GDN_VECTOR_DECAY ? 1.0f : exp(glog[h]);
    device float* S = state + (uint64_t)h * 16384u;          // S[k][c] at k*128+c
    device const half* qrow = y + (uint64_t)i * 128u;
    device const half* krow = y + qCh + (uint64_t)i * 128u;

    // SIMD group 0 computes scalar rho = dot(k̂, q̂) across the 128 dims in parallel (4 halves per lane)
    if (tid < 32u) {
        device const half4* k4 = (device const half4*)krow;
        device const half4* q4 = (device const half4*)qrow;
        half4 kh = k4[tid];
        half4 qh = q4[tid];
        float partial = float(kh.x) * float(qh.x) + float(kh.y) * float(qh.y)
                      + float(kh.z) * float(qh.z) + float(kh.w) * float(qh.w);
        float rho_sum = simd_sum(partial);
        if (tid == 0u) {
            rho_shared = rho_sum;
        }
    }

    // phase 1: decay + kv partial + u partial (lane owns rows of column c)
    float sreg[QW_KC];
    if (kChunks == 8u) {
        const uint k0 = kch * QW_KC;
        float kvp = 0.0f;
        float up  = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < QW_KC; ++j) {
            const uint k = k0 + j;
            const float eg = QW_GDN_VECTOR_DECAY ? glog[h * 128u + k] : eg_scalar;
            const float s = S[k * 128u + c] * eg;
            sreg[j] = s;
            kvp = fma(s, float(krow[k]), kvp);
            up  = fma(s, float(qrow[k]), up);
        }
        red[tid] = float2(kvp, up);
    } else {
        for (uint tile = kch; tile < QW_CHUNKS; tile += kChunks) {
            const uint tk0 = tile * QW_KC;
            float kvp = 0.0f;
            float up  = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < QW_KC; ++j) {
                const uint k = tk0 + j;
                const float eg = QW_GDN_VECTOR_DECAY ? glog[h * 128u + k] : eg_scalar;
                const float s = S[k * 128u + c] * eg;
                kvp = fma(s, float(krow[k]), kvp);
                up  = fma(s, float(qrow[k]), up);
            }
            red[tile * 128u + c] = float2(kvp, up);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // fold the 8 chunk-partials of MY column (strided read, 8 loads)
    float2 kv_u = float2(0.0f, 0.0f);
    for (uint q = 0u; q < QW_CHUNKS; q++) {
        kv_u += red[q * 128u + c];
    }
    const float kv = kv_u.x;
    const float u  = kv_u.y;
    const float delta = (float(y[qkCh + (uint64_t)h * 128u + c]) - kv) * beta;

    // Rank-1 readout: o = u + rho * delta (eliminates phase 2 S·q matrix mult + 2 barriers)
    const float o = u + rho_shared * delta;
    const bool hasInnovation = (innovation != nullptr) && ((device const void*)innovation != (device const void*)state);
    const bool hasOutGs = (out_gs != nullptr) && ((device const void*)out_gs != (device const void*)state);
    if (kch == 0u) {
        if (hasInnovation) {
            innovation[(uint64_t)h * 128u + c] = delta;
        }
        if (o_raw != nullptr) {
            o_raw[(uint64_t)h * 128u + c] = o;
        }
        // In-kernel GatedRMSNorm partials: 4 simdgroups in chunk 0
        const float sq = simd_sum(o * o);
        if ((tid & 31u) == 0u) {
            redNorm[tid >> 5u] = sq;
        }
    }

    // phase 2: pure rank-1 state update in place (no reduction)
    if (kChunks == 8u) {
        const uint k0 = kch * QW_KC;
        #pragma unroll
        for (uint j = 0u; j < QW_KC; ++j) {
            const uint k = k0 + j;
            S[k * 128u + c] = sreg[j] + float(krow[k]) * delta;
        }
    } else {
        for (uint tile = kch; tile < QW_CHUNKS; tile += kChunks) {
            const uint tk0 = tile * QW_KC;
            #pragma unroll
            for (uint j = 0u; j < QW_KC; ++j) {
                const uint k = tk0 + j;
                const float eg = QW_GDN_VECTOR_DECAY ? glog[h * 128u + k] : eg_scalar;
                S[k * 128u + c] = (S[k * 128u + c] * eg) + float(krow[k]) * delta;
            }
        }
    }

    // GatedRMSNorm finish: synchronize redNorm across chunk 0 simdgroups
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half* hg_buf = (threadgroup half*)red;
    if (kch == 0u && o_out != nullptr) {
        const float total = redNorm[0] + redNorm[1] + redNorm[2] + redNorm[3];
        const float rms = rsqrt(total * (1.0f / 128.0f) + QW_RMS_EPS);
        const half hg = qw_gdn_gated_norm_elem(o, rms, w[c], zrow[(uint64_t)h * 128u + c], c & 31u);
        o_out[(uint64_t)h * 128u + c] = hg;
        if (hasOutGs) {
            hg_buf[c] = hg;
        }
    }

    if (hasOutGs) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            const uint ti = tid;
            float s = 0.0f;
            s += float(hg_buf[ti]);
            s += float(hg_buf[ti + 32u]);
            s += float(hg_buf[ti + 64u]);
            s += float(hg_buf[ti + 96u]);
            float4 v = float4(s, 0.0f, 0.0f, 0.0f);
            v += simd_shuffle_down(v, 16);
            v += simd_shuffle_down(v, 8);
            v += simd_shuffle_down(v, 4);
            v += simd_shuffle_down(v, 2);
            v += simd_shuffle_down(v, 1);
            if (ti == 0u) {
                out_gs[h] = v.x;
            }
        }
    }
}

kernel void qwg_gdn_recurrent(
        device const half* y        [[buffer(0)]],   // this step: q̂‖k̂‖v (10240)
        device const float* betas   [[buffer(1)]],   // [48]
        device const float* glog    [[buffer(2)]],   // [48]
        device float* state         [[buffer(3)]],   // [48][128][128] in place
        device float* o_raw         [[buffer(4)]],   // [48][128] fp32 (pre-norm) optional
        device const half*  zrow    [[buffer(5)]],   // this step's z (6144)
        device const half*  w       [[buffer(6)]],   // norm weight (128)
        device half*        o_out   [[buffer(7)]],   // [48][128] f16 (gated norm out)
        device float*       out_gs  [[buffer(8)]],   // [48] f32 optional OutProj group-sums
        device float*       innovation [[buffer(9)]], // [48][128] optional rank-1 update vector
        uint3 tg                    [[threadgroup_position_in_grid]],
        uint tid                    [[thread_index_in_threadgroup]],
        uint3 tptg3                 [[threads_per_threadgroup]]) {
    threadgroup float2 red[1024];
    threadgroup float rho_shared;
    threadgroup float redNorm[4];
    qwg_gdn_recurrent_row(y, betas, glog, state, o_raw, zrow, w, o_out, out_gs,
                          innovation, red, rho_shared, redNorm, tg.x, tid, tptg3.x);
}

kernel void qwg_gdn_recurrent_batch(
        device const half* y                    [[buffer(0)]],
        device const float* betas               [[buffer(1)]],
        device const float* glog                [[buffer(2)]],
        device const half* zBase                [[buffer(3)]],
        device const half* w                    [[buffer(4)]],
        device half* o_out                      [[buffer(5)]],
        device float* o_raw                     [[buffer(6)]],
        constant QWGDNBatchPtrTable8& states    [[buffer(7)]],
        constant QWGDNBatchStrides& strides     [[buffer(8)]],
        uint3 tg                                [[threadgroup_position_in_grid]],
        uint tid                                [[thread_index_in_threadgroup]],
        uint3 tptg3                             [[threads_per_threadgroup]]) {
    threadgroup float2 red[1024];
    threadgroup float rho_shared;
    threadgroup float redNorm[4];
    const uint b = tg.z;
    device float* state = (device float*)states.addrs[b];
    device float* oRawRow = (o_raw != nullptr && strides.oRawStride > 0u) ? (o_raw + (uint64_t)b * strides.oRawStride) : nullptr;
    qwg_gdn_recurrent_row(
        y + (uint64_t)b * strides.yStride,
        betas + (uint64_t)b * strides.betasStride,
        glog + (uint64_t)b * strides.glogStride,
        state, oRawRow,
        zBase + (uint64_t)b * strides.zStride,
        w,
        o_out + (uint64_t)b * strides.oStride,
        nullptr, nullptr, red, rho_shared, redNorm, tg.x, tid, tptg3.x);
}

// Verify rows: R tokens through the T = 1 recurrence (qwg_gdn_recurrent) in ONE dispatch.
// Carries S in registers across rows, optionally writing to separate `stateOut` and computing suffix stability.
kernel void qwg_gdn_recurrent_rows(
        device const half*        y                  [[buffer(0)]],   // [R][10240] post-conv q̂‖k̂‖v
        device const float*       betas              [[buffer(1)]],   // [R][48]
        device const float*       glog               [[buffer(2)]],   // [R][48] or [R][Z_CH]
        device const float*       state              [[buffer(3)]],   // [48][128][128] input
        device const half*        zBase              [[buffer(4)]],   // row r at zBase + r * zStride
        device const half*        w                  [[buffer(5)]],   // norm weight [128]
        device half*              o_out              [[buffer(6)]],   // [R][48][128] f16 (gated norm + fwht32 out)
        device float*             innovation         [[buffer(7)]],   // optional [R][48][128] rank-1 update vector
        constant uint&            R                  [[buffer(8)]],
        constant uint&            zStride            [[buffer(9)]],
        device float*             stateOut           [[buffer(10)]],  // [48][128][128] output (may alias state)
        device atomic_uint*       unstableSuffixMask [[buffer(11)]],  // optional bit s => suffix s..<R unstable
        uint3 tg                                     [[threadgroup_position_in_grid]],
        uint tid                                     [[thread_index_in_threadgroup]],
        uint3 tptg3                                  [[threads_per_threadgroup]]) {
    const uint h = tg.x;                 // v-head 0..V_HEADS-1
    const uint c = tid & 127u;           // v-column (32 consecutive per SG)
    const uint kch = tid >> 7u;          // k-chunk 0..7
    const uint kChunks = max(1u, tptg3.x >> 7u);
    const uint i = h / QW_GDN_V_PER_QK;  // KEY head it shares
    const uint qCh = QW_GDN_QK_HEADS * 128u;
    const uint qkCh = 2u * qCh;
    const uint k0 = kch * QW_KC;
    device const float* S_in = state + (uint64_t)h * 16384u;
    device float* S_out = ((stateOut != nullptr) ? stateOut : (device float*)state) + (uint64_t)h * 16384u;

    float sreg[QW_KC];
    if (kChunks == 8u) {
        #pragma unroll
        for (uint j = 0u; j < QW_KC; ++j) sreg[j] = S_in[(k0 + j) * 128u + c];
    }

    const bool hasInnovation = (R & 0x80000000u) == 0u;
    const bool hasUnstableMask = (R & 0x40000000u) == 0u;
    const uint rowCount = R & 0x3FFFFFFFu;
    threadgroup float2 red[1024];
    threadgroup float rho_shared;
    threadgroup float redNorm[4];
    uint badMask = 0u;

    for (uint r = 0u; r < rowCount; ++r) {
        device const half* yRow = y + (uint64_t)r * QW_GDN_QKV_CH;
        device const half* qrow = yRow + (uint64_t)i * 128u;
        device const half* krow = yRow + qCh + (uint64_t)i * 128u;
        const float beta = betas[(uint64_t)r * QW_GDN_V_HEADS + h];
        const float eg_scalar = QW_GDN_VECTOR_DECAY ? 1.0f : exp(glog[(uint64_t)r * QW_GDN_V_HEADS + h]);
        device const float* grow = QW_GDN_VECTOR_DECAY ? (glog + ((uint64_t)r * QW_GDN_V_HEADS + h) * 128u) : nullptr;
        device const float* S_src = (r == 0u) ? S_in : S_out;

        if (tid < 32u) {
            device const half4* k4 = (device const half4*)krow;
            device const half4* q4 = (device const half4*)qrow;
            half4 kh = k4[tid];
            half4 qh = q4[tid];
            float partial = float(kh.x) * float(qh.x) + float(kh.y) * float(qh.y)
                          + float(kh.z) * float(qh.z) + float(kh.w) * float(qh.w);
            float rho_sum = simd_sum(partial);
            if (tid == 0u) {
                rho_shared = rho_sum;
            }
        }

        if (kChunks == 8u) {
            float kvp = 0.0f;
            float up  = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < QW_KC; ++j) {
                const uint k = k0 + j;
                const float eg = QW_GDN_VECTOR_DECAY ? grow[k] : eg_scalar;
                const float s = sreg[j] * eg;
                sreg[j] = s;
                kvp = fma(s, float(krow[k]), kvp);
                up  = fma(s, float(qrow[k]), up);
            }
            red[tid] = float2(kvp, up);
        } else {
            for (uint tile = kch; tile < QW_CHUNKS; tile += kChunks) {
                const uint tk0 = tile * QW_KC;
                float kvp = 0.0f;
                float up  = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < QW_KC; ++j) {
                    const uint k = tk0 + j;
                    const float eg = QW_GDN_VECTOR_DECAY ? grow[k] : eg_scalar;
                    const float s = S_src[k * 128u + c] * eg;
                    kvp = fma(s, float(krow[k]), kvp);
                    up  = fma(s, float(qrow[k]), up);
                }
                red[tile * 128u + c] = float2(kvp, up);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 kv_u = float2(0.0f, 0.0f);
        for (uint q = 0u; q < QW_CHUNKS; q++) {
            kv_u += red[q * 128u + c];
        }
        const float kv = kv_u.x;
        const float u  = kv_u.y;
        const float delta = (float(yRow[qkCh + (uint64_t)h * 128u + c]) - kv) * beta;

        const float o = u + rho_shared * delta;
        if (kch == 0u) {
            if (hasInnovation && innovation != nullptr) {
                innovation[(uint64_t)r * QW_GDN_Z_CH + (uint64_t)h * 128u + c] = delta;
            }
            if (hasUnstableMask && unstableSuffixMask != nullptr && rowCount <= 16u) {
                badMask |= qwg_gdn_row_bad_mask(delta, krow[c], r);
            }
            const float sq = simd_sum(o * o);
            if ((tid & 31u) == 0u) {
                redNorm[tid >> 5u] = sq;
            }
        }

        if (kChunks == 8u) {
            #pragma unroll
            for (uint j = 0u; j < QW_KC; ++j) {
                const uint k = k0 + j;
                sreg[j] = sreg[j] + float(krow[k]) * delta;
            }
        } else {
            for (uint tile = kch; tile < QW_CHUNKS; tile += kChunks) {
                const uint tk0 = tile * QW_KC;
                #pragma unroll
                for (uint j = 0u; j < QW_KC; ++j) {
                    const uint k = tk0 + j;
                    const float eg = QW_GDN_VECTOR_DECAY ? grow[k] : eg_scalar;
                    S_out[k * 128u + c] = (S_src[k * 128u + c] * eg) + float(krow[k]) * delta;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kch == 0u && o_out != nullptr) {
            const uint idx = h * 128u + c;
            const float total = redNorm[0] + redNorm[1] + redNorm[2] + redNorm[3];
            const float rms = rsqrt(total * (1.0f / 128.0f) + QW_RMS_EPS);
            const half hg = qw_gdn_gated_norm_elem(o, rms, w[c], zBase[(uint64_t)r * zStride + idx], c & 31u);
            o_out[(uint64_t)r * QW_GDN_Z_CH + idx] = hg;
        }
    }

    if (kChunks == 8u) {
        #pragma unroll
        for (uint j = 0u; j < QW_KC; ++j) S_out[(k0 + j) * 128u + c] = sreg[j];
    }

    if (hasUnstableMask && unstableSuffixMask != nullptr && rowCount <= 16u) {
        qwg_gdn_finalize_unstable_suffix(
            glog, unstableSuffixMask, badMask, rowCount,
            QW_GDN_V_HEADS, QW_GDN_VECTOR_DECAY, h, c, kch, tid);
    }
}

// Undo R normalized GDN rank-1 updates in reverse order (r = R - 1 down to 0) in registers.
kernel void qwg_gdn_rollback_rows(
        device const half*  y          [[buffer(0)]],   // [R][QKV_CH]
        device const float* innovation [[buffer(1)]],   // [R][Z_CH]
        device const float* glog       [[buffer(2)]],   // [R][V_HEADS] or [R][Z_CH]
        device const float* state      [[buffer(3)]],   // [V_HEADS][128][128] input
        constant uint&      R          [[buffer(4)]],
        device float*       stateOut   [[buffer(5)]],   // [V_HEADS][128][128] output (may alias state)
        uint h                         [[threadgroup_position_in_grid]],
        uint tid                       [[thread_index_in_threadgroup]],
        uint tptg                      [[threads_per_threadgroup]]) {
    const uint c = tid & 127u;
    const uint kChunk = tid >> 7u;
    const uint kChunks = max(1u, tptg >> 7u);
    const uint qCh = QW_GDN_QK_HEADS * 128u;
    device const float* S_in = state + (uint64_t)h * 16384u;
    device float* S_out = ((stateOut != nullptr) ? stateOut : (device float*)state) + (uint64_t)h * 16384u;
    for (uint tile = kChunk; tile < QW_CHUNKS; tile += kChunks) {
        const uint k0 = tile * 16u;
        float sreg[16];
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            sreg[j] = S_in[(k0 + j) * 128u + c];
        }
        for (int r = int(R) - 1; r >= 0; --r) {
            device const half* key = y + (uint64_t)r * QW_GDN_QKV_CH + qCh + (uint64_t)(h / QW_GDN_V_PER_QK) * 128u;
            const float alpha_scalar = QW_GDN_VECTOR_DECAY ? 1.0f : exp(glog[(uint64_t)r * QW_GDN_V_HEADS + h]);
            device const float* grow = QW_GDN_VECTOR_DECAY ? (glog + ((uint64_t)r * QW_GDN_V_HEADS + h) * 128u) : nullptr;
            const float delta = innovation[(uint64_t)r * QW_GDN_Z_CH + (uint64_t)h * 128u + c];
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                const float alpha = QW_GDN_VECTOR_DECAY ? grow[k0 + j] : alpha_scalar;
                sreg[j] = (sreg[j] - float(key[k0 + j]) * delta) / alpha;
            }
        }
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            S_out[(k0 + j) * 128u + c] = sreg[j];
        }
    }
}
