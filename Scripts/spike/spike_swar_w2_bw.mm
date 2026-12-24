#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>
#include <vector>

static const char* kBenchMsl = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

constant uint QW_SWAR_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};

struct Tile16_SWAR_W2_K32 { uint w[32]; };

static inline uint qw_swar_q2_s8(uint st, uint phase) {
    const uint A = st * QW_SWAR_K0[phase];
    const uint u = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
    return (u + 0x71717171u) ^ 0x80808080u;
}
static inline uint qw_swar_bswap32(uint x) {
    return ((x & 0xFFu) << 24u) | ((x & 0xFF00u) << 8u)
         | ((x >> 8u) & 0xFF00u) | (x >> 24u);
}

kernel void bench_swar_w2_m1_a16_1sg(
    device const uchar* W     [[buffer(0)]],
    device const half*  X     [[buffer(1)]],
    device half*        Y     [[buffer(2)]],
    constant uint2&     nk    [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint N = nk.x, K = nk.y;
    const uint bt = tgid;
    const uint n0 = bt << 4u;
    if (n0 >= N) return;
    const uint Kg = K >> 5u;
    const size_t stripBytes = 64u + size_t(Kg) * 128u;
    device const uchar* strip = W + size_t(bt) * stripBytes;
    device const float* sRow = (device const float*)strip;
    device const Tile16_SWAR_W2_K32* tiles = (device const Tile16_SWAR_W2_K32*)(strip + 64u);

    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint st = 0u;
    _Pragma("clang loop unroll_count(2)")
    for (uint g = 0u; g < Kg; ++g) {
        const uint pk = tiles[g].w[lane];
        const size_t kBase = size_t(g) * 32u + fn;
        const half4 x0 = *(device const half4*)(X + kBase);
        const half4 x1 = *(device const half4*)(X + kBase + 16u);
        const uint st0 = (st << 8u) | (pk & 0xFFu);
        const uint st1 = (st << 16u) | ((pk & 0xFFu) << 8u) | ((pk >> 8u) & 0xFFu);
        const uint st2 = (st << 24u) | ((pk & 0xFFu) << 16u) | (((pk >> 8u) & 0xFFu) << 8u) | ((pk >> 16u) & 0xFFu);
        const uint st3 = qw_swar_bswap32(pk);
        st = st3;
        acc0 += dot(float4(as_type<char4>(qw_swar_q2_s8(st0, 0u))), float4(x0))
              + dot(float4(as_type<char4>(qw_swar_q2_s8(st2, 2u))), float4(x1));
        acc1 += dot(float4(as_type<char4>(qw_swar_q2_s8(st1, 1u))), float4(x0))
              + dot(float4(as_type<char4>(qw_swar_q2_s8(st3, 3u))), float4(x1));
    }
    acc0 += simd_shuffle_xor(acc0, ushort(1));
    acc0 += simd_shuffle_xor(acc0, ushort(8));
    acc1 += simd_shuffle_xor(acc1, ushort(1));
    acc1 += simd_shuffle_xor(acc1, ushort(8));
    if (fn == 0u) {
        Y[n0 + fm] = half(acc0 * sRow[fm]);
        Y[n0 + fm + 8u] = half(acc1 * sRow[fm + 8u]);
    }
}

kernel void bench_swar_w2_m1_a16_ilp(
    device const uchar* W     [[buffer(0)]],
    device const half*  X     [[buffer(1)]],
    device half*        Y     [[buffer(2)]],
    constant uint2&     nk    [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint N = nk.x, K = nk.y;
    const uint bt = tgid;
    const uint n0 = bt << 4u;
    if (n0 >= N) return;
    const uint Kg = K >> 5u;
    const size_t stripBytes = 64u + size_t(Kg) * 128u;
    device const uchar* strip = W + size_t(bt) * stripBytes;
    device const float* sRow = (device const float*)strip;
    device const Tile16_SWAR_W2_K32* tiles = (device const Tile16_SWAR_W2_K32*)(strip + 64u);

    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const uint gStart = (Kg * sgid) >> 2u;
    const uint gEnd = (Kg * (sgid + 1u)) >> 2u;

    float acc0 = 0.0f, acc1 = 0.0f;
    if (gStart < gEnd) {
        uint st = (gStart > 0u) ? qw_swar_bswap32(tiles[gStart - 1u].w[lane]) : 0u;
        _Pragma("clang loop unroll_count(2)")
        for (uint g = gStart; g < gEnd; ++g) {
            const uint pk = tiles[g].w[lane];
            const size_t kBase = size_t(g) * 32u + fn;
            const half4 x0 = *(device const half4*)(X + kBase);
            const half4 x1 = *(device const half4*)(X + kBase + 16u);
            const uint st0 = (st << 8u) | (pk & 0xFFu);
            const uint st1 = (st << 16u) | ((pk & 0xFFu) << 8u) | ((pk >> 8u) & 0xFFu);
            const uint st2 = (st << 24u) | ((pk & 0xFFu) << 16u) | (((pk >> 8u) & 0xFFu) << 8u) | ((pk >> 16u) & 0xFFu);
            const uint st3 = qw_swar_bswap32(pk);
            st = st3;

            const uint q0 = qw_swar_q2_s8(st0, 0u);
            const uint q1 = qw_swar_q2_s8(st1, 1u);
            const uint q2 = qw_swar_q2_s8(st2, 2u);
            const uint q3 = qw_swar_q2_s8(st3, 3u);
            acc0 += dot(float4(as_type<char4>(q0)), float4(x0))
                  + dot(float4(as_type<char4>(q2)), float4(x1));
            acc1 += dot(float4(as_type<char4>(q1)), float4(x0))
                  + dot(float4(as_type<char4>(q3)), float4(x1));
        }
    }
    acc0 += simd_shuffle_xor(acc0, ushort(1));
    acc0 += simd_shuffle_xor(acc0, ushort(8));
    acc1 += simd_shuffle_xor(acc1, ushort(1));
    acc1 += simd_shuffle_xor(acc1, ushort(8));

    threadgroup float tgPart[64];
    if (fn == 0u) {
        tgPart[sgid * 16u + fm] = acc0;
        tgPart[sgid * 16u + fm + 8u] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && fn == 0u) {
        const float r0 = (tgPart[fm] + tgPart[16u + fm]) + (tgPart[32u + fm] + tgPart[48u + fm]);
        const float r1 = (tgPart[8u + fm] + tgPart[24u + fm]) + (tgPart[40u + fm] + tgPart[56u + fm]);
        Y[n0 + fm] = half(r0 * sRow[fm]);
        Y[n0 + fm + 8u] = half(r1 * sRow[fm + 8u]);
    }
}

kernel void bench_swar_w2_m1_a16_2sg(
    device const uchar* W     [[buffer(0)]],
    device const half*  X     [[buffer(1)]],
    device half*        Y     [[buffer(2)]],
    constant uint2&     nk    [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint N = nk.x, K = nk.y;
    const uint bt = tgid;
    const uint n0 = bt << 4u;
    if (n0 >= N) return;
    const uint Kg = K >> 5u;
    const size_t stripBytes = 64u + size_t(Kg) * 128u;
    device const uchar* strip = W + size_t(bt) * stripBytes;
    device const float* sRow = (device const float*)strip;
    device const Tile16_SWAR_W2_K32* tiles = (device const Tile16_SWAR_W2_K32*)(strip + 64u);

    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const uint gStart = (Kg * sgid) >> 1u;
    const uint gEnd = (Kg * (sgid + 1u)) >> 1u;

    float acc0 = 0.0f, acc1 = 0.0f;
    if (gStart < gEnd) {
        uint st = (gStart > 0u) ? qw_swar_bswap32(tiles[gStart - 1u].w[lane]) : 0u;
        _Pragma("clang loop unroll_count(2)")
        for (uint g = gStart; g < gEnd; ++g) {
            const uint pk = tiles[g].w[lane];
            const size_t kBase = size_t(g) * 32u + fn;
            const half4 x0 = *(device const half4*)(X + kBase);
            const half4 x1 = *(device const half4*)(X + kBase + 16u);
            const uint st0 = (st << 8u) | (pk & 0xFFu);
            const uint st1 = (st << 16u) | ((pk & 0xFFu) << 8u) | ((pk >> 8u) & 0xFFu);
            const uint st2 = (st << 24u) | ((pk & 0xFFu) << 16u) | (((pk >> 8u) & 0xFFu) << 8u) | ((pk >> 16u) & 0xFFu);
            const uint st3 = qw_swar_bswap32(pk);
            st = st3;
            acc0 += dot(float4(as_type<char4>(qw_swar_q2_s8(st0, 0u))), float4(x0))
                  + dot(float4(as_type<char4>(qw_swar_q2_s8(st2, 2u))), float4(x1));
            acc1 += dot(float4(as_type<char4>(qw_swar_q2_s8(st1, 1u))), float4(x0))
                  + dot(float4(as_type<char4>(qw_swar_q2_s8(st3, 3u))), float4(x1));
        }
    }
    acc0 += simd_shuffle_xor(acc0, ushort(1));
    acc0 += simd_shuffle_xor(acc0, ushort(8));
    acc1 += simd_shuffle_xor(acc1, ushort(1));
    acc1 += simd_shuffle_xor(acc1, ushort(8));

    threadgroup float tgPart[32];
    if (fn == 0u) {
        tgPart[sgid * 16u + fm] = acc0;
        tgPart[sgid * 16u + fm + 8u] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && fn == 0u) {
        Y[n0 + fm] = half((tgPart[fm] + tgPart[16u + fm]) * sRow[fm]);
        Y[n0 + fm + 8u] = half((tgPart[8u + fm] + tgPart[24u + fm]) * sRow[fm + 8u]);
    }
}

struct Tile16_SWAR_W3_K64 { uint c0[32]; uint c1[32]; uint fine[32]; };

static inline uint qw_swar_q2_f1_s8(uint st, uint phase, uint fmask) {
    const uint A = st * QW_SWAR_K0[phase];
    const uint c = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
    const uint u = c + ((fmask & 0x01010101u) << 3u);
    return (u + 0x6D6D6D6Du) ^ 0x80808080u;
}

kernel void bench_swar_w3_m1_a16(
    device const uchar* W     [[buffer(0)]],
    device const half*  X     [[buffer(1)]],
    device half*        Y     [[buffer(2)]],
    constant uint2&     nk    [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint N = nk.x, K = nk.y;
    const uint bt = tgid;
    const uint n0 = bt << 4u;
    if (n0 >= N) return;
    const uint Kg = K >> 6u;
    const size_t stripBytes = 64u + size_t(Kg) * 384u;
    device const uchar* strip = W + size_t(bt) * stripBytes;
    device const float* sRow = (device const float*)strip;
    device const Tile16_SWAR_W3_K64* tiles = (device const Tile16_SWAR_W3_K64*)(strip + 64u);

    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const uint gStart = (Kg * sgid) >> 2u;
    const uint gEnd = (Kg * (sgid + 1u)) >> 2u;

    float acc0 = 0.0f, acc1 = 0.0f;
    if (gStart < gEnd) {
        uint st = (gStart > 0u) ? qw_swar_bswap32(tiles[gStart - 1u].c1[lane]) : 0u;
        for (uint g = gStart; g < gEnd; ++g) {
            const uint f = tiles[g].fine[lane];
            const uint pk0 = tiles[g].c0[lane];
            const uint pk1 = tiles[g].c1[lane];
            const size_t kBase = size_t(g) * 64u + fn;
            {
                const half4 x0 = *(device const half4*)(X + kBase);
                const half4 x1 = *(device const half4*)(X + kBase + 16u);
                const uint st0 = (st << 8u) | (pk0 & 0xFFu);
                const uint st1 = (st << 16u) | ((pk0 & 0xFFu) << 8u) | ((pk0 >> 8u) & 0xFFu);
                const uint st2 = (st << 24u) | ((pk0 & 0xFFu) << 16u) | (((pk0 >> 8u) & 0xFFu) << 8u) | ((pk0 >> 16u) & 0xFFu);
                const uint st3 = qw_swar_bswap32(pk0);
                st = st3;
                acc0 += dot(float4(as_type<char4>(qw_swar_q2_f1_s8(st0, 0u, f))), float4(x0))
                      + dot(float4(as_type<char4>(qw_swar_q2_f1_s8(st2, 2u, f >> 2u))), float4(x1));
                acc1 += dot(float4(as_type<char4>(qw_swar_q2_f1_s8(st1, 1u, f >> 1u))), float4(x0))
                      + dot(float4(as_type<char4>(qw_swar_q2_f1_s8(st3, 3u, f >> 3u))), float4(x1));
            }
            {
                const half4 x0 = *(device const half4*)(X + kBase + 32u);
                const half4 x1 = *(device const half4*)(X + kBase + 48u);
                const uint st0 = (st << 8u) | (pk1 & 0xFFu);
                const uint st1 = (st << 16u) | ((pk1 & 0xFFu) << 8u) | ((pk1 >> 8u) & 0xFFu);
                const uint st2 = (st << 24u) | ((pk1 & 0xFFu) << 16u) | (((pk1 >> 8u) & 0xFFu) << 8u) | ((pk1 >> 16u) & 0xFFu);
                const uint st3 = qw_swar_bswap32(pk1);
                st = st3;
                acc0 += dot(float4(as_type<char4>(qw_swar_q2_f1_s8(st0, 0u, f >> 4u))), float4(x0))
                      + dot(float4(as_type<char4>(qw_swar_q2_f1_s8(st2, 2u, f >> 6u))), float4(x1));
                acc1 += dot(float4(as_type<char4>(qw_swar_q2_f1_s8(st1, 1u, f >> 5u))), float4(x0))
                      + dot(float4(as_type<char4>(qw_swar_q2_f1_s8(st3, 3u, f >> 7u))), float4(x1));
            }
        }
    }
    acc0 += simd_shuffle_xor(acc0, ushort(1));
    acc0 += simd_shuffle_xor(acc0, ushort(8));
    acc1 += simd_shuffle_xor(acc1, ushort(1));
    acc1 += simd_shuffle_xor(acc1, ushort(8));

    threadgroup float tgPart[64];
    if (fn == 0u) {
        tgPart[sgid * 16u + fm] = acc0;
        tgPart[sgid * 16u + fm + 8u] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && fn == 0u) {
        const float r0 = (tgPart[fm] + tgPart[16u + fm]) + (tgPart[32u + fm] + tgPart[48u + fm]);
        const float r1 = (tgPart[8u + fm] + tgPart[24u + fm]) + (tgPart[40u + fm] + tgPart[56u + fm]);
        Y[n0 + fm] = half(r0 * sRow[fm]);
        Y[n0 + fm + 8u] = half(r1 * sRow[fm + 8u]);
    }
}

kernel void bench_swar_w2_m1_a16(
    device const uchar* W     [[buffer(0)]],
    device const half*  X     [[buffer(1)]],
    device half*        Y     [[buffer(2)]],
    constant uint2&     nk    [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint N = nk.x, K = nk.y;
    const uint bt = tgid;
    const uint n0 = bt << 4u;
    if (n0 >= N) return;
    const uint Kg = K >> 5u;
    const size_t stripBytes = 64u + size_t(Kg) * 128u;
    device const uchar* strip = W + size_t(bt) * stripBytes;
    device const float* sRow = (device const float*)strip;
    device const Tile16_SWAR_W2_K32* tiles = (device const Tile16_SWAR_W2_K32*)(strip + 64u);

    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const uint gStart = (Kg * sgid) >> 2u;
    const uint gEnd = (Kg * (sgid + 1u)) >> 2u;

    float acc0 = 0.0f, acc1 = 0.0f;
    if (gStart < gEnd) {
        uint st = (gStart > 0u) ? qw_swar_bswap32(tiles[gStart - 1u].w[lane]) : 0u;
        for (uint g = gStart; g < gEnd; ++g) {
            const uint pk = tiles[g].w[lane];
            const size_t kBase = size_t(g) * 32u + fn;
            const float4 x0 = float4(*(device const half4*)(X + kBase));
            const float4 x1 = float4(*(device const half4*)(X + kBase + 16u));

            st = (st << 8u) | (pk & 0xFFu);
            acc0 += dot(float4(as_type<char4>(qw_swar_q2_s8(st, 0u))), x0);
            st = (st << 8u) | ((pk >> 8u) & 0xFFu);
            acc1 += dot(float4(as_type<char4>(qw_swar_q2_s8(st, 1u))), x0);
            st = (st << 8u) | ((pk >> 16u) & 0xFFu);
            acc0 += dot(float4(as_type<char4>(qw_swar_q2_s8(st, 2u))), x1);
            st = (st << 8u) | ((pk >> 24u) & 0xFFu);
            acc1 += dot(float4(as_type<char4>(qw_swar_q2_s8(st, 3u))), x1);
        }
    }
    acc0 += simd_shuffle_xor(acc0, ushort(1));
    acc0 += simd_shuffle_xor(acc0, ushort(8));
    acc1 += simd_shuffle_xor(acc1, ushort(1));
    acc1 += simd_shuffle_xor(acc1, ushort(8));

    threadgroup float tgPart[64];
    if (fn == 0u) {
        tgPart[sgid * 16u + fm] = acc0;
        tgPart[sgid * 16u + fm + 8u] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0u && fn == 0u) {
        const float r0 = (tgPart[fm] + tgPart[16u + fm]) + (tgPart[32u + fm] + tgPart[48u + fm]);
        const float r1 = (tgPart[8u + fm] + tgPart[24u + fm]) + (tgPart[40u + fm] + tgPart[56u + fm]);
        Y[n0 + fm] = half(r0 * sRow[fm]);
        Y[n0 + fm + 8u] = half(r1 * sRow[fm + 8u]);
    }
}
)MSL";

int main(int argc, char** argv) {
    @autoreleasepool {
        const uint32_t N = 4096, K = 4096, RING = 48, REPS = 16, WARMUP = 6, SAMPLES = 10;
        const size_t stripBytes = 64 + (K / 32) * 128;
        const size_t matBytes = (N / 16) * stripBytes;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kBenchMsl] options:nil error:&err];
        if (!lib) { fprintf(stderr, "compile err: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLBuffer> xBuf = [dev newBufferWithLength:K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> yBuf = [dev newBufferWithLength:REPS * N * 2 options:MTLResourceStorageModeShared];
        _Float16* xp = (_Float16*)xBuf.contents;
        uint32_t xseed = 0x9E3779B9u;
        for (uint32_t k = 0; k < K; ++k) {
            xseed ^= xseed << 13; xseed ^= xseed >> 17; xseed ^= xseed << 5;
            xp[k] = (_Float16)(float(int(xseed & 0xFF) - 128) * 0.005f);
        }
        uint32_t nk[2] = {N, K};
        auto run_k = [&](const char* kname, size_t matB, uint32_t tptg, const char* tag) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:kname]];
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) { fprintf(stderr, "pso err: %s\n", err.localizedDescription.UTF8String); exit(1); }
            std::vector<id<MTLBuffer>> ring(RING);
            uint32_t seed = 0x12345678u;
            auto xorshift = [&]() { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
            for (uint32_t i = 0; i < RING; ++i) {
                ring[i] = [dev newBufferWithLength:matB options:MTLResourceStorageModeShared];
                uint32_t* p = (uint32_t*)ring[i].contents;
                for (size_t j = 0; j < matB / 4; ++j) p[j] = xorshift();
                uint8_t* bp = (uint8_t*)ring[i].contents;
                size_t sb = matB / (N / 16);
                for (uint32_t bt = 0; bt < N / 16; ++bt) {
                    float* s = (float*)(bp + size_t(bt) * sb);
                    for (int r = 0; r < 16; ++r) s[r] = 0.01f;
                }
            }
            uint32_t slot = 0;
            for (uint32_t w = 0; w < WARMUP; ++w) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [enc setComputePipelineState:pso];
                [enc setBuffer:xBuf offset:0 atIndex:1];
                [enc setBytes:nk length:sizeof(nk) atIndex:3];
                for (uint32_t r = 0; r < REPS; ++r) {
                    [enc setBuffer:ring[slot % RING] offset:0 atIndex:0];
                    [enc setBuffer:yBuf offset:size_t(r) * N * 2 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
                    slot++;
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            std::vector<double> ms_samples;
            for (uint32_t s = 0; s < SAMPLES; ++s) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [enc setComputePipelineState:pso];
                [enc setBuffer:xBuf offset:0 atIndex:1];
                [enc setBytes:nk length:sizeof(nk) atIndex:3];
                for (uint32_t r = 0; r < REPS; ++r) {
                    [enc setBuffer:ring[slot % RING] offset:0 atIndex:0];
                    [enc setBuffer:yBuf offset:size_t(r) * N * 2 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(N / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
                    slot++;
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                double dt = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                ms_samples.push_back(dt / double(REPS));
            }
            std::sort(ms_samples.begin(), ms_samples.end());
            double min_ms = ms_samples.front();
            double med_ms = ms_samples[ms_samples.size() / 2];
            double total_bytes = double(matB + K * 2 + N * 2);
            double min_gbs = (total_bytes / (min_ms * 1e-3)) / 1e9;
            double med_gbs = (total_bytes / (med_ms * 1e-3)) / 1e9;
            printf("\"%s\": {\"mat_bytes\": %zu, \"ring_mib\": %.2f, \"min_ms\": %.6f, \"med_ms\": %.6f, \"peak_gbs\": %.2f, \"med_gbs\": %.2f}",
                   tag, matB, double(matB * RING) / (1024.0 * 1024.0), min_ms, med_ms, min_gbs, med_gbs);
        };
        const size_t matBytesW3 = (N / 16) * (64 + (K / 64) * 384);
        printf("{");
        run_k("bench_swar_w2_m1_a16", matBytes, 128, "w2_4sg_serial");
        printf(", ");
        run_k("bench_swar_w2_m1_a16_ilp", matBytes, 128, "w2_4sg_ilp");
        printf(", ");
        run_k("bench_swar_w2_m1_a16_2sg", matBytes, 64, "w2_2sg_ilp");
        printf(", ");
        run_k("bench_swar_w2_m1_a16_1sg", matBytes, 32, "w2_1sg_ilp");
        printf(", ");
        run_k("bench_swar_w3_m1_a16", matBytesW3, 128, "w3_4sg_ilp");
        printf("}\n");
    }
    return 0;
}
