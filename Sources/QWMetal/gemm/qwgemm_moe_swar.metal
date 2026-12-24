// qwgemm_moe_swar.metal — Non-NAX compact decode (T<=8) MoE kernels for RowStrip16_SWAR (SWAR_W3_G64).
#include <metal_stdlib>
#include <metal_simdgroup>
#include "../include/qw_swar_tile16.metalh"
#include "../include/qw_moe_f32_common.metalh"
using namespace metal;

METAL_FUNC float2 qw_moe_swar3_tile_dot_f32(
    device const uchar* wExp,
    uint tileIdx,
    device const float* xRow,
    uint K, uint lane, uint fm, uint fn)
{
    const uint Kg = K >> 6u;
    const size_t stripOff = size_t(tileIdx) * qw_swar_w3_strip_bytes(K);
    device const float* sRow = qw_swar_strip_srow(wExp, stripOff);
    device const Tile16_SWAR_W3_K64* tiles = qw_swar_strip_tiles(wExp, stripOff);
    float acc0 = 0.0f, acc1 = 0.0f;
    uint st = 0u;
    for (uint g = 0u; g < Kg; ++g) {
        const size_t kBase = size_t(g) * 64u + fn;
        const float4 x0 = *(device const float4*)(xRow + kBase);
        const float4 x1 = *(device const float4*)(xRow + kBase + 16u);
        const float4 x2 = *(device const float4*)(xRow + kBase + 32u);
        const float4 x3 = *(device const float4*)(xRow + kBase + 48u);
        const uint f = tiles[g].fine[lane];
        const uint4 qA = qw_swar_w3_unpack_sub_s8(st, tiles[g].c0[lane], f);
        const uint4 qB = qw_swar_w3_unpack_sub_s8(st, tiles[g].c1[lane], f >> 4u);
        acc0 += dot(float4(as_type<char4>(qA.x)), x0) + dot(float4(as_type<char4>(qA.z)), x1)
              + dot(float4(as_type<char4>(qB.x)), x2) + dot(float4(as_type<char4>(qB.z)), x3);
        acc1 += dot(float4(as_type<char4>(qA.y)), x0) + dot(float4(as_type<char4>(qA.w)), x1)
              + dot(float4(as_type<char4>(qB.y)), x2) + dot(float4(as_type<char4>(qB.w)), x3);
    }
    acc0 += simd_shuffle_xor(acc0, ushort(1));
    acc0 += simd_shuffle_xor(acc0, ushort(8));
    acc1 += simd_shuffle_xor(acc1, ushort(1));
    acc1 += simd_shuffle_xor(acc1, ushort(8));
    return float2(acc0 * sRow[fm], acc1 * sRow[fm + 8u]);
}

kernel void qwg_moe_compact_swar3_gateup_f32(
    device const uchar*           W             [[buffer(0)]],
    device const float*           x             [[buffer(1)]],
    device const int32_t*         expertOff     [[buffer(2)]],
    device const int32_t*         activeExperts [[buffer(3)]],
    device const uint*            activeArgs    [[buffer(4)]],
    device const int32_t*         sortedTok     [[buffer(5)]],
    device const int32_t*         sortedPairIdx [[buffer(6)]],
    device float*                 actOut        [[buffer(7)]],
    constant QWSWARMoECompactParams& p          [[buffer(8)]],
    device const uchar*           coldW         [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg.y >= activeArgs[0]) return;
    const uint rawExpert = uint(activeExperts[tg.y]);
    if (rawExpert >= p.numExperts) return;
    const int off = expertOff[rawExpert];
    const int cnt = expertOff[rawExpert + 1] - off;
    if (cnt <= 0) return;

    const uint I = p.N >> 1u;
    const uint c0 = tg.x * 32u;
    if (c0 >= I) return;
    const bool isCold = (p.residentE > 0u) && (rawExpert >= p.residentE);
    const uint expert = isCold ? (rawExpert - p.residentE) : rawExpert;
    const size_t expBytes = size_t(p.N >> 4u) * qw_swar_w3_strip_bytes(p.K);
    device const uchar* wExp = (isCold ? coldW : W) + size_t(expert) * expBytes;

    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const bool isUp = (sgi & 2u) != 0u;
    const uint subTile = sgi & 1u;
    const uint colTile = isUp ? ((c0 + I) >> 4u) + subTile : ((c0 >> 4u) + subTile);
    const bool colActive = (c0 + subTile * 16u) < I;
    const bool sortedOut = (p.flags & 2u) != 0u;
    const bool doFwht = (p.flags & 1u) != 0u;
    const float2 softcaps = float2(p.gateCap, p.upCap);

    threadgroup float tgUp[32];
    for (uint bi = 0u; bi < uint(cnt); ++bi) {
        const uint idx = uint(off) + bi;
        const uint tok = uint(sortedTok[idx]);
        const uint pairSlot = sortedOut ? idx : uint(sortedPairIdx[idx]);
        device const float* xRow = x + size_t(tok) * p.K;
        float2 res = float2(0.0f);
        if (sgi < 4u && colActive) {
            res = qw_moe_swar3_tile_dot_f32(wExp, colTile, xRow, p.K, lane, fm, fn);
        }
        if (fn == 0u && sgi >= 2u && sgi < 4u) {
            tgUp[subTile * 16u + fm] = res.x;
            tgUp[subTile * 16u + fm + 8u] = res.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (doFwht) {
            if (fn == 0u && sgi < 2u) {
                const uint col = c0 + subTile * 16u + fm;
                const uint base = subTile * 16u + fm;
                const float u0 = tgUp[base], u1 = tgUp[base + 8u];
                tgUp[base] = (col < I) ? (QW_HAS_SOFTCAP ? qwg_moe_softcap_swiglu_val(res.x, u0, softcaps) : qwg_swiglu_mul(res.x, u0)) : 0.0f;
                tgUp[base + 8u] = (col + 8u < I) ? (QW_HAS_SOFTCAP ? qwg_moe_softcap_swiglu_val(res.y, u1, softcaps) : qwg_swiglu_mul(res.y, u1)) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgi == 0u) {
                const float rot = qwg_fwht32_lane_always_f32(tgUp[lane], lane);
                if (c0 + lane < I) actOut[size_t(pairSlot) * I + c0 + lane] = rot;
            }
        } else if (fn == 0u && sgi < 2u) {
            const uint col = c0 + subTile * 16u + fm;
            const uint base = subTile * 16u + fm;
            const float u0 = tgUp[base], u1 = tgUp[base + 8u];
            if (col < I) {
                actOut[size_t(pairSlot) * I + col] = QW_HAS_SOFTCAP ? qwg_moe_softcap_swiglu_val(res.x, u0, softcaps) : qwg_swiglu_mul(res.x, u0);
            }
            if (col + 8u < I) {
                actOut[size_t(pairSlot) * I + col + 8u] = QW_HAS_SOFTCAP ? qwg_moe_softcap_swiglu_val(res.y, u1, softcaps) : qwg_swiglu_mul(res.y, u1);
            }
        }
        if (bi + 1u < uint(cnt)) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwg_moe_compact_swar3_down_f32(
    device const uchar*           W             [[buffer(0)]],
    device const float*           x             [[buffer(1)]],
    device const int32_t*         expertOff     [[buffer(2)]],
    device const int32_t*         activeExperts [[buffer(3)]],
    device const uint*            activeArgs    [[buffer(4)]],
    device const int32_t*         sortedPairIdx [[buffer(5)]],
    device float*                 dnSlotOut     [[buffer(6)]],
    constant QWSWARMoECompactParams& p          [[buffer(7)]],
    device const uchar*           coldW         [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg.y >= activeArgs[0]) return;
    const uint rawExpert = uint(activeExperts[tg.y]);
    if (rawExpert >= p.numExperts) return;
    const int off = expertOff[rawExpert];
    const int cnt = expertOff[rawExpert + 1] - off;
    if (cnt <= 0) return;

    const uint n0 = tg.x * 64u;
    if (n0 >= p.N) return;
    const bool isCold = (p.residentE > 0u) && (rawExpert >= p.residentE);
    const uint expert = isCold ? (rawExpert - p.residentE) : rawExpert;
    const size_t expBytes = size_t(p.N >> 4u) * qw_swar_w3_strip_bytes(p.K);
    device const uchar* wExp = (isCold ? coldW : W) + size_t(expert) * expBytes;

    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const uint colBase = n0 + sgi * 16u;
    const bool colActive = (colBase < p.N);
    const bool sortedOut = (p.flags & 2u) != 0u;
    for (uint bi = 0u; bi < uint(cnt); ++bi) {
        const uint idx = uint(off) + bi;
        const uint pairSlot = sortedOut ? idx : uint(sortedPairIdx[idx]);
        if (colActive) {
            const float2 res = qw_moe_swar3_tile_dot_f32(wExp, colBase >> 4u, x + size_t(pairSlot) * p.K, p.K, lane, fm, fn);
            if (fn == 0u) {
                device float* dst = dnSlotOut + size_t(pairSlot) * p.N;
                if (colBase + fm < p.N) dst[colBase + fm] = res.x;
                if (colBase + fm + 8u < p.N) dst[colBase + fm + 8u] = res.y;
            }
        }
    }
}
