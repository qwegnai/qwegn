// qw_hf_dequant.metal — 0-spill GPU dequantization, layout permute, and direct F32->BF16 tap kernels.
// Supports FP8_B128, MXFP4_G32, MXFP8_G32, NVFP4_G16, cast/range guards, MLA/GDN/w13 de-interleave,
// and F32->BF16 multi-stream tap capture with bit-exact non-finite and FP16 overflow detection.
#include <metal_stdlib>
#include <metal_simdgroup>
#include "include/qw_dequant_fp.metalh"
#include "include/qw_vec_pack.metalh"
using namespace metal;

struct QWHFFP8B128Params {
    uint slices, N, K, blockN, blockK, scaleRows, scaleCols;
    uint scaleDtype; // 0 = F32, 1 = BF16, 2 = F16
    uint outIsF16;   // 0 = BF16, 1 = FP16
};

struct QWHFBlockDequantParams {
    uint rows, K, outIsF16; // outIsF16: 0 = BF16, 1 = FP16
    uint flags;             // bit 0: hasS2, bit 1: splitGateUpS2
    uint rowsPerExpert;     // 0 = scalar s2[0] when hasS2, else e = row / rowsPerExpert
    uint experts;
};

struct QWHFMlaQDeinterleaveParams { uint qHeads, nopeDim, ropeDim, inDim; };
struct QWHFGdnDeinterleaveParams { uint qkHeads, vHeads, kDim, vDim, hidden, hasBA; };
struct QWHFSplitW13Params { uint experts, intermediate, wRowBytes, scRowBytes, dstExpertRows, upRowBase; };
struct QWHFF32TapParams { uint rows, hidden, streams, meanStreams, dstRowStride, dstColOffset, srcRowOffset, dstRowOffset; };

// Bit-exact non-finite / FP16-65504 check immune to -ffast-math (bit 0 = NaN/Inf, bit 1 = FP16 overflow).
METAL_FUNC uint qwg_hf_val_err(float val, uint outIsF16) {
    const uint bits = as_type<uint>(val);
    if ((bits & 0x7F800000u) == 0x7F800000u) return 1u;
    if (outIsF16 != 0u && (bits & 0x7FFFFFFFu) > 0x477FE000u) return 2u;
    return 0u;
}

METAL_FUNC ushort qwg_hf_pack_out(float val, uint outIsF16) {
    return (outIsF16 != 0u) ? as_type<ushort>(half(val)) : as_type<ushort>(qwg_fp_bf16(val));
}

METAL_FUNC void qwg_hf_init_err(uint lid, threadgroup atomic_uint& tgErr) {
    if (lid == 0u) atomic_store_explicit(&tgErr, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

METAL_FUNC void qwg_hf_commit_err(uint bad, uint lid, uint lane,
                                  threadgroup atomic_uint& tgErr, device atomic_uint* errFlag) {
    const uint sgBad = simd_or(bad);
    if (lane == 0u && sgBad != 0u) atomic_fetch_or_explicit(&tgErr, sgBad, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        const uint e = atomic_load_explicit(&tgErr, memory_order_relaxed);
        if (e != 0u) atomic_fetch_or_explicit(errFlag, e, memory_order_relaxed);
    }
}

METAL_FUNC float qwg_hf_read_scale(device const char* scaleInv, size_t idx, uint scaleDtype) {
    if (scaleDtype == 1u) return as_type<float>(uint(((device const ushort*)scaleInv)[idx]) << 16u);
    if (scaleDtype == 2u) return float(((device const half*)scaleInv)[idx]);
    return ((device const float*)scaleInv)[idx];
}

// Block-scaled FP8_E4M3FN + scale_inv [slices, ceil(N/blockN), ceil(K/blockK)] -> BF16 or FP16.
kernel void qwg_hf_dequant_fp8_b128(
    device const uchar* src [[buffer(0)]], device const char* scaleInv [[buffer(1)]],
    device ushort* dst [[buffer(2)]], device atomic_uint* errFlag [[buffer(3)]],
    constant QWHFFP8B128Params& p [[buffer(4)]], uint3 gid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint tgErr;
    qwg_hf_init_err(lid, tgErr);
    uint bad = 0u;
    const uint slice = gid.z, row = gid.y, col0 = gid.x * 4u;
    if (slice < p.slices && row < p.N && col0 < p.K) {
        const size_t rowBase = (size_t(slice) * p.N + row) * p.K;
        const size_t scRowBase = (size_t(slice) * p.scaleRows + (row / p.blockN)) * p.scaleCols;
        if ((col0 + 4u <= p.K) && ((p.blockK & 3u) == 0u)) {
            const float sc = qwg_hf_read_scale(scaleInv, scRowBase + (col0 / p.blockK), p.scaleDtype);
            if ((as_type<uint>(sc) & 0x7F800000u) == 0x7F800000u) bad |= 1u;
            const uchar b0 = src[rowBase + col0], b1 = src[rowBase + col0 + 1u];
            const uchar b2 = src[rowBase + col0 + 2u], b3 = src[rowBase + col0 + 3u];
            if (((b0 & 0x7Fu) == 0x7Fu) || ((b1 & 0x7Fu) == 0x7Fu) ||
                ((b2 & 0x7Fu) == 0x7Fu) || ((b3 & 0x7Fu) == 0x7Fu)) bad |= 1u;
            const float v0 = kQWGFP8E4M3FN[b0] * sc, v1 = kQWGFP8E4M3FN[b1] * sc;
            const float v2 = kQWGFP8E4M3FN[b2] * sc, v3 = kQWGFP8E4M3FN[b3] * sc;
            bad |= qwg_hf_val_err(v0, p.outIsF16) | qwg_hf_val_err(v1, p.outIsF16) |
                   qwg_hf_val_err(v2, p.outIsF16) | qwg_hf_val_err(v3, p.outIsF16);
            dst[rowBase + col0 + 0u] = qwg_hf_pack_out(v0, p.outIsF16);
            dst[rowBase + col0 + 1u] = qwg_hf_pack_out(v1, p.outIsF16);
            dst[rowBase + col0 + 2u] = qwg_hf_pack_out(v2, p.outIsF16);
            dst[rowBase + col0 + 3u] = qwg_hf_pack_out(v3, p.outIsF16);
        } else {
            for (uint j = 0u; j < 4u && col0 + j < p.K; ++j) {
                const uint col = col0 + j;
                const uchar b = src[rowBase + col];
                if ((b & 0x7Fu) == 0x7Fu) bad |= 1u;
                const float sc = qwg_hf_read_scale(scaleInv, scRowBase + (col / p.blockK), p.scaleDtype);
                if ((as_type<uint>(sc) & 0x7F800000u) == 0x7F800000u) bad |= 1u;
                const float v = kQWGFP8E4M3FN[b] * sc;
                bad |= qwg_hf_val_err(v, p.outIsF16);
                dst[rowBase + col] = qwg_hf_pack_out(v, p.outIsF16);
            }
        }
    }
    qwg_hf_commit_err(bad, lid, lane, tgErr, errFlag);
}

// OCP MXFP4_G32 (packed E2M1 nibbles + UE8M0 scale_inv [rows, K/32]) -> BF16 or FP16.
kernel void qwg_hf_dequant_mxfp4_g32(
    device const uchar* w [[buffer(0)]], device const uchar* scaleInv [[buffer(1)]],
    device ushort* dst [[buffer(2)]], device atomic_uint* errFlag [[buffer(3)]],
    constant QWHFBlockDequantParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint tgErr;
    qwg_hf_init_err(lid, tgErr);
    uint bad = 0u;
    const uint row = gid.y, col8 = gid.x * 8u;
    if (row < p.rows && col8 < p.K) {
        const uchar scByte = scaleInv[size_t(row) * (p.K >> 5u) + (col8 >> 5u)];
        if (scByte == 0xFFu) bad |= 1u;
        const float sc = qwg_ue8m0_to_float(scByte);
        const size_t srcBase = size_t(row) * (p.K >> 1u) + (col8 >> 1u);
        const size_t dstBase = size_t(row) * p.K + col8;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (col8 + j * 2u >= p.K) break;
            const half2 pair = kQWGFP4Pair_H2[w[srcBase + j]];
            const float v0 = float(pair.x) * sc, v1 = float(pair.y) * sc;
            bad |= qwg_hf_val_err(v0, p.outIsF16) | qwg_hf_val_err(v1, p.outIsF16);
            dst[dstBase + j * 2u + 0u] = qwg_hf_pack_out(v0, p.outIsF16);
            dst[dstBase + j * 2u + 1u] = qwg_hf_pack_out(v1, p.outIsF16);
        }
    }
    qwg_hf_commit_err(bad, lid, lane, tgErr, errFlag);
}

// OCP MXFP8_G32 (E4M3FN + UE8M0 scale_inv [rows, K/32]) -> BF16 or FP16.
kernel void qwg_hf_dequant_mxfp8_g32(
    device const uchar* w [[buffer(0)]], device const uchar* scaleInv [[buffer(1)]],
    device ushort* dst [[buffer(2)]], device atomic_uint* errFlag [[buffer(3)]],
    constant QWHFBlockDequantParams& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint tgErr;
    qwg_hf_init_err(lid, tgErr);
    uint bad = 0u;
    const uint row = gid.y, col4 = gid.x * 4u;
    if (row < p.rows && col4 < p.K) {
        const uchar scByte = scaleInv[size_t(row) * (p.K >> 5u) + (col4 >> 5u)];
        if (scByte == 0xFFu) bad |= 1u;
        const float sc = qwg_ue8m0_to_float(scByte);
        const size_t base = size_t(row) * p.K + col4;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (col4 + j >= p.K) break;
            const uchar b = w[base + j];
            if ((b & 0x7Fu) == 0x7Fu) bad |= 1u;
            const float v = kQWGFP8E4M3FN[b] * sc;
            bad |= qwg_hf_val_err(v, p.outIsF16);
            dst[base + j] = qwg_hf_pack_out(v, p.outIsF16);
        }
    }
    qwg_hf_commit_err(bad, lid, lane, tgErr, errFlag);
}

// NVFP4_G16 (packed E2M1 nibbles + E4M3FN scale [rows, K/16] + optional s2) -> BF16 or FP16.
kernel void qwg_hf_dequant_nvfp4_g16(
    device const uchar* w [[buffer(0)]], device const uchar* scale [[buffer(1)]],
    device const float* s2 [[buffer(2)]], device ushort* dst [[buffer(3)]],
    device atomic_uint* errFlag [[buffer(4)]], constant QWHFBlockDequantParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint tgErr;
    qwg_hf_init_err(lid, tgErr);
    uint bad = 0u;
    const uint row = gid.y, col8 = gid.x * 8u;
    if (row < p.rows && col8 < p.K) {
        const uchar scByte = scale[size_t(row) * (p.K >> 4u) + (col8 >> 4u)];
        if ((scByte & 0x7Fu) == 0x7Fu) bad |= 1u;
        float s2Val = 1.0f;
        if ((p.flags & 1u) != 0u) {
            if (p.rowsPerExpert == 0u) {
                s2Val = s2[0];
            } else {
                const uint e = row / p.rowsPerExpert, lr = row - e * p.rowsPerExpert;
                const bool isUp = ((p.flags & 2u) != 0u) && (lr >= (p.rowsPerExpert >> 1u));
                s2Val = isUp ? s2[p.experts + e] : s2[e];
            }
            if ((as_type<uint>(s2Val) & 0x7F800000u) == 0x7F800000u) bad |= 1u;
        }
        const float sc = kQWGFP8E4M3FN[scByte] * s2Val;
        const size_t srcBase = size_t(row) * (p.K >> 1u) + (col8 >> 1u);
        const size_t dstBase = size_t(row) * p.K + col8;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (col8 + j * 2u >= p.K) break;
            const half2 pair = kQWGFP4Pair_H2[w[srcBase + j]];
            const float v0 = float(pair.x) * sc, v1 = float(pair.y) * sc;
            bad |= qwg_hf_val_err(v0, p.outIsF16) | qwg_hf_val_err(v1, p.outIsF16);
            dst[dstBase + j * 2u + 0u] = qwg_hf_pack_out(v0, p.outIsF16);
            dst[dstBase + j * 2u + 1u] = qwg_hf_pack_out(v1, p.outIsF16);
        }
    }
    qwg_hf_commit_err(bad, lid, lane, tgErr, errFlag);
}

// Direct F32 -> BF16 cast with atomic non-finite flag.
kernel void qwg_hf_cast_f32_to_bf16(
    device const float* src [[buffer(0)]], device ushort* dst [[buffer(1)]],
    device atomic_uint* errFlag [[buffer(2)]], constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint tgErr;
    qwg_hf_init_err(lid, tgErr);
    uint bad = 0u;
    const uint idx0 = gid * 4u;
    if (idx0 < count) {
        for (uint j = 0u; j < 4u && idx0 + j < count; ++j) {
            const float v = src[idx0 + j];
            bad |= qwg_hf_val_err(v, 0u);
            dst[idx0 + j] = as_type<ushort>(qwg_fp_bf16(v));
        }
    }
    qwg_hf_commit_err(bad, lid, lane, tgErr, errFlag);
}

// Direct FP16 -> BF16 cast with atomic non-finite flag.
kernel void qwg_hf_cast_f16_to_bf16(
    device const ushort* src [[buffer(0)]], device ushort* dst [[buffer(1)]],
    device atomic_uint* errFlag [[buffer(2)]], constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint tgErr;
    qwg_hf_init_err(lid, tgErr);
    uint bad = 0u;
    const uint idx0 = gid * 4u;
    if (idx0 < count) {
        for (uint j = 0u; j < 4u && idx0 + j < count; ++j) {
            const ushort raw = src[idx0 + j];
            if ((raw & 0x7C00u) == 0x7C00u) bad |= 1u;
            dst[idx0 + j] = as_type<ushort>(qwg_fp_bf16(float(as_type<half>(raw))));
        }
    }
    qwg_hf_commit_err(bad, lid, lane, tgErr, errFlag);
}

// Direct BF16 -> FP16 cast with atomic non-finite & 65504 overflow flag.
kernel void qwg_hf_cast_bf16_to_f16(
    device const ushort* src [[buffer(0)]], device half* dst [[buffer(1)]],
    device atomic_uint* errFlag [[buffer(2)]], constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint tgErr;
    qwg_hf_init_err(lid, tgErr);
    uint bad = 0u;
    const uint idx0 = gid * 4u;
    if (idx0 < count) {
        for (uint j = 0u; j < 4u && idx0 + j < count; ++j) {
            const float v = as_type<float>(uint(src[idx0 + j]) << 16u);
            bad |= qwg_hf_val_err(v, 1u);
            dst[idx0 + j] = half(v);
        }
    }
    qwg_hf_commit_err(bad, lid, lane, tgErr, errFlag);
}

// Split fused HF q_b_proj [qHeads, nopeDim + ropeDim, inDim] -> planar nope & rope.
kernel void qwg_hf_deinterleave_mla_q_bf16(
    device const ushort* src [[buffer(0)]], device ushort* dstNope [[buffer(1)]],
    device ushort* dstRope [[buffer(2)]], constant QWHFMlaQDeinterleaveParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint strideH = p.nopeDim + p.ropeDim, srcRow = gid.y, col0 = gid.x * 4u;
    if (srcRow >= p.qHeads * strideH || col0 >= p.inDim) return;
    const uint h = srcRow / strideH, d = srcRow - h * strideH;
    device ushort* dst = (d < p.nopeDim)
        ? (dstNope + size_t(h * p.nopeDim + d) * p.inDim)
        : (dstRope + size_t(h * p.ropeDim + (d - p.nopeDim)) * p.inDim);
    device const ushort* s = src + size_t(srcRow) * p.inDim;
    for (uint j = 0u; j < 4u && col0 + j < p.inDim; ++j) dst[col0 + j] = s[col0 + j];
}

// Permute HF per-qk_head [Q,K,V,Z] and [b,a] into planar [Q;K;V], [Z], [A], [B].
kernel void qwg_hf_deinterleave_gdn_qkvz_ba_bf16(
    device const ushort* srcQkvz [[buffer(0)]], device const ushort* srcBA [[buffer(1)]],
    device ushort* dstQkv [[buffer(2)]], device ushort* dstZ [[buffer(3)]],
    device ushort* dstA [[buffer(4)]], device ushort* dstB [[buffer(5)]],
    constant QWHFGdnDeinterleaveParams& p [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    const uint vPerK = p.vHeads / p.qkHeads, vBlk = vPerK * p.vDim;
    const uint grpQkvz = 2u * p.kDim + 2u * vBlk, totalQkvz = p.qkHeads * grpQkvz;
    const uint totalBa = (p.hasBA != 0u) ? (p.qkHeads * 2u * vPerK) : 0u;
    const uint row = gid.y, col0 = gid.x * 4u;
    if (row >= totalQkvz + totalBa || col0 >= p.hidden) return;
    device const ushort* srcPtr;
    device ushort* dstPtr;
    if (row < totalQkvz) {
        const uint h = row / grpQkvz, d = row - h * grpQkvz;
        srcPtr = srcQkvz + size_t(row) * p.hidden;
        if (d < p.kDim) dstPtr = dstQkv + size_t(h * p.kDim + d) * p.hidden;
        else if (d < 2u * p.kDim) dstPtr = dstQkv + size_t(p.qkHeads * p.kDim + h * p.kDim + (d - p.kDim)) * p.hidden;
        else if (d < 2u * p.kDim + vBlk) dstPtr = dstQkv + size_t(2u * p.qkHeads * p.kDim + h * vBlk + (d - 2u * p.kDim)) * p.hidden;
        else dstPtr = dstZ + size_t(h * vBlk + (d - 2u * p.kDim - vBlk)) * p.hidden;
    } else {
        const uint baRow = row - totalQkvz, grpBA = 2u * vPerK, h = baRow / grpBA, r = baRow - h * grpBA;
        srcPtr = srcBA + size_t(baRow) * p.hidden;
        dstPtr = (r < vPerK) ? (dstB + size_t(h * vPerK + r) * p.hidden)
                             : (dstA + size_t(h * vPerK + (r - vPerK)) * p.hidden);
    }
    for (uint j = 0u; j < 4u && col0 + j < p.hidden; ++j) dstPtr[col0 + j] = srcPtr[col0 + j];
}

// De-interleave Inkling-2 w13_weight + w13_scales (0::2 gate, 1::2 up) into gate/up banks.
kernel void qwg_hf_split_w13_nvfp4(
    device const uchar* srcW [[buffer(0)]], device const uchar* srcSc [[buffer(1)]],
    device uchar* dstGateW [[buffer(2)]], device uchar* dstUpW [[buffer(3)]],
    device uchar* dstGateSc [[buffer(4)]], device uchar* dstUpSc [[buffer(5)]],
    constant QWHFSplitW13Params& p [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
    const uint rowsPerExp = 2u * p.intermediate, srcRow = gid.y, byte0 = gid.x * 4u;
    if (srcRow >= p.experts * rowsPerExp) return;
    const uint e = srcRow / rowsPerExp, r2 = srcRow - e * rowsPerExp;
    const bool isUp = (r2 & 1u) != 0u;
    const uint dstRow = e * p.dstExpertRows + (isUp ? p.upRowBase : 0u) + (r2 >> 1u);
    if (byte0 < p.wRowBytes) {
        device const uchar* s = srcW + size_t(srcRow) * p.wRowBytes + byte0;
        device uchar* d = (isUp ? dstUpW : dstGateW) + size_t(dstRow) * p.wRowBytes + byte0;
        for (uint j = 0u; j < 4u && byte0 + j < p.wRowBytes; ++j) d[j] = s[j];
    }
    if (p.scRowBytes > 0u && byte0 < p.scRowBytes) {
        device const uchar* s = srcSc + size_t(srcRow) * p.scRowBytes + byte0;
        device uchar* d = (isUp ? dstUpSc : dstGateSc) + size_t(dstRow) * p.scRowBytes + byte0;
        for (uint j = 0u; j < 4u && byte0 + j < p.scRowBytes; ++j) d[j] = s[j];
    }
}

// Direct GPU F32 -> BF16 tap capture with optional 1/C multi-stream mean + atomic non-finite check.
kernel void qwg_hf_f32_to_bf16_tap(
    device const float* src [[buffer(0)]], device ushort* dst [[buffer(1)]],
    device atomic_uint* errFlag [[buffer(2)]], constant QWHFF32TapParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint tgErr;
    qwg_hf_init_err(lid, tgErr);
    uint bad = 0u;
    const uint r = gid.y, streams = max(1u, p.streams);
    const uint outCols = (p.meanStreams != 0u) ? p.hidden : (streams * p.hidden);
    const uint col0 = gid.x * 4u;
    if (r < p.rows && col0 < outCols) {
        const size_t srcRow = size_t(p.srcRowOffset + r) * size_t(streams) * size_t(p.hidden);
        const size_t dstRow = size_t(p.dstRowOffset + r) * size_t(p.dstRowStride) + size_t(p.dstColOffset);
        if (p.meanStreams != 0u && streams > 1u) {
            const float invC = 1.0f / float(streams);
            for (uint j = 0u; j < 4u && col0 + j < p.hidden; ++j) {
                const uint cIdx = col0 + j;
                float sum = 0.0f;
                for (uint s = 0u; s < streams; ++s) {
                    const float x = src[srcRow + size_t(s) * p.hidden + cIdx];
                    bad |= qwg_hf_val_err(x, 0u);
                    sum += x;
                }
                const float meanVal = sum * invC;
                bad |= qwg_hf_val_err(meanVal, 0u);
                dst[dstRow + cIdx] = as_type<ushort>(qwg_fp_bf16(meanVal));
            }
        } else {
            for (uint j = 0u; j < 4u && col0 + j < outCols; ++j) {
                const float x = src[srcRow + col0 + j];
                bad |= qwg_hf_val_err(x, 0u);
                dst[dstRow + col0 + j] = as_type<ushort>(qwg_fp_bf16(x));
            }
        }
    }
    qwg_hf_commit_err(bad, lid, lane, tgErr, errFlag);
}
