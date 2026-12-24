// swar_metal_enc.mm — Compiled Metal stateful block-64/32 beam encoder for RowStrip16_SWAR.
// Device-memory backtrack & beam buffers support beam>=64 with zero TG SRAM overflow.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <string.h>
#include <algorithm>
#include <mutex>

static const char* kSwarEncMetalSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint QW_SWAR_K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};

struct SwarEncParams {
    uint n_rows;
    uint k_blk;
    uint n_tiles;
    uint n_steps;
    uint beam;
    uint bits;
    uint total_lanes;
};

static inline uint swar_bswap32(uint x) {
    return ((x & 0xFFu) << 24u) | ((x & 0xFF00u) << 8u)
         | ((x >> 8u) & 0xFF00u) | (x >> 24u);
}

static inline float swar_step_err(
    uint st_next, uint phase, uint bits, float sc,
    float w0, float w1, float w2, float w3, thread uint& fine4)
{
    const uint A = st_next * QW_SWAR_K0[phase];
    const uint c = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
    const int c0 = int(c & 0xFFu);
    const int c1 = int((c >> 8u) & 0xFFu);
    const int c2 = int((c >> 16u) & 0xFFu);
    const int c3 = int((c >> 24u) & 0xFFu);
    if (bits == 3u) {
        const float q0a = float(c0 - 19) * sc - w0;
        const float q0b = float(c0 - 11) * sc - w0;
        const float q1a = float(c1 - 19) * sc - w1;
        const float q1b = float(c1 - 11) * sc - w1;
        const float q2a = float(c2 - 19) * sc - w2;
        const float q2b = float(c2 - 11) * sc - w2;
        const float q3a = float(c3 - 19) * sc - w3;
        const float q3b = float(c3 - 11) * sc - w3;
        const float e0a = q0a * q0a, e0b = q0b * q0b;
        const float e1a = q1a * q1a, e1b = q1b * q1b;
        const float e2a = q2a * q2a, e2b = q2b * q2b;
        const float e3a = q3a * q3a, e3b = q3b * q3b;
        const uint f0 = (e0b < e0a) ? 1u : 0u;
        const uint f1 = (e1b < e1a) ? 1u : 0u;
        const uint f2 = (e2b < e2a) ? 1u : 0u;
        const uint f3 = (e3b < e3a) ? 1u : 0u;
        fine4 = f0 | (f1 << 1u) | (f2 << 2u) | (f3 << 3u);
        return (f0 ? e0b : e0a) + (f1 ? e1b : e1a)
             + (f2 ? e2b : e2a) + (f3 ? e3b : e3a);
    }
    fine4 = 0u;
    const float d0 = float(c0 - 15) * sc - w0;
    const float d1 = float(c1 - 15) * sc - w1;
    const float d2 = float(c2 - 15) * sc - w2;
    const float d3 = float(c3 - 15) * sc - w3;
    return fma(d0, d0, fma(d1, d1, fma(d2, d2, d3 * d3)));
}

static inline void heap_sift_down(
    device float* hErr, device uint* hSt, device ushort* hPrev,
    device uchar* hByte, device uchar* hFine,
    uint stride, uint size, uint idx)
{
    const float e = hErr[idx * stride];
    const uint st = hSt[idx * stride];
    const ushort pv = hPrev[idx * stride];
    const uchar by = hByte[idx * stride];
    const uchar fn = hFine[idx * stride];
    while (true) {
        uint lc = idx * 2u + 1u;
        if (lc >= size) break;
        uint rc = lc + 1u;
        uint big = lc;
        float bigE = hErr[lc * stride];
        uchar bigB = hByte[lc * stride];
        if (rc < size) {
            const float rcE = hErr[rc * stride];
            const uchar rcB = hByte[rc * stride];
            if (rcE > bigE || (rcE == bigE && rcB > bigB)) {
                big = rc; bigE = rcE; bigB = rcB;
            }
        }
        if (bigE > e || (bigE == e && bigB > by)) {
            hErr[idx * stride] = bigE;
            hSt[idx * stride] = hSt[big * stride];
            hPrev[idx * stride] = hPrev[big * stride];
            hByte[idx * stride] = bigB;
            hFine[idx * stride] = hFine[big * stride];
            idx = big;
        } else {
            break;
        }
    }
    hErr[idx * stride] = e;
    hSt[idx * stride] = st;
    hPrev[idx * stride] = pv;
    hByte[idx * stride] = by;
    hFine[idx * stride] = fn;
}

kernel void swar_encode_block_kernel(
    device const float*  w_rot    [[buffer(0)]],
    device const float*  s_row    [[buffer(1)]],
    device const uint*   st_in    [[buffer(2)]],
    device uint*         tile_out [[buffer(3)]],
    device int8_t*       q_out    [[buffer(4)]],
    device uint*         st_out   [[buffer(5)]],
    device float*        beam_err [[buffer(6)]],
    device uint*         beam_st  [[buffer(7)]],
    device ushort*       bt_prev  [[buffer(8)]],
    device uchar*        bt_byte  [[buffer(9)]],
    device uchar*        bt_fine  [[buffer(10)]],
    constant SwarEncParams& p     [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.total_lanes) return;
    const uint bt = gid >> 5u;
    const uint lane = gid & 31u;
    const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    const uint r0 = bt * 16u + fm;
    const uint r1 = r0 + 8u;
    const float sc0 = s_row[r0];
    const float sc1 = s_row[r1];
    const uint stride = p.total_lanes;
    const uint beam = p.beam;
    const uint nSteps = p.n_steps;

    device float* curErr = beam_err + gid;
    device float* nxtErr = beam_err + size_t(beam) * stride + gid;
    device uint*  curSt  = beam_st + gid;
    device uint*  nxtSt  = beam_st + size_t(beam) * stride + gid;

    curErr[0] = 0.0f;
    curSt[0] = st_in[gid];
    uint curN = 1u;

    for (uint step = 0u; step < nSteps; ++step) {
        const uint sub = step >> 2u;
        const uint s = step & 3u;
        const uint row = ((s & 1u) != 0u) ? r1 : r0;
        const float sc = ((s & 1u) != 0u) ? sc1 : sc0;
        const uint kOff = sub * 32u + fn + ((s >= 2u) ? 16u : 0u);
        const size_t wIdx = size_t(row) * p.k_blk + kOff;
        const float w0 = w_rot[wIdx + 0u];
        const float w1 = w_rot[wIdx + 1u];
        const float w2 = w_rot[wIdx + 2u];
        const float w3 = w_rot[wIdx + 3u];

        const size_t stepOff = size_t(step) * beam * stride + gid;
        device ushort* hPrev = bt_prev + stepOff;
        device uchar*  hByte = bt_byte + stepOff;
        device uchar*  hFine = bt_fine + stepOff;

        uint nxtN = 0u;
        float topErr = INFINITY;
        uchar topByte = 255u;

        for (uint bi = 0u; bi < curN; ++bi) {
            const float pe = curErr[bi * stride];
            if (nxtN == beam && pe > topErr) continue;
            const uint pst = curSt[bi * stride];
            const uint baseSt = pst << 8u;
            for (uint cbyte = 0u; cbyte < 256u; ++cbyte) {
                uint f4 = 0u;
                const uint nst = baseSt | cbyte;
                const float totE = pe + swar_step_err(nst, s, p.bits, sc, w0, w1, w2, w3, f4);
                if (nxtN < beam) {
                    const uint ins = nxtN++;
                    nxtErr[ins * stride] = totE;
                    nxtSt[ins * stride] = nst;
                    hPrev[ins * stride] = ushort(bi);
                    hByte[ins * stride] = uchar(cbyte);
                    hFine[ins * stride] = uchar(f4);
                    // Sift up to maintain max-heap on (err, byte).
                    uint idx = ins;
                    while (idx > 0u) {
                        const uint par = (idx - 1u) >> 1u;
                        const float parE = nxtErr[par * stride];
                        const uchar parB = hByte[par * stride];
                        if (totE > parE || (totE == parE && uchar(cbyte) > parB)) {
                            nxtErr[idx * stride] = parE;
                            nxtSt[idx * stride] = nxtSt[par * stride];
                            hPrev[idx * stride] = hPrev[par * stride];
                            hByte[idx * stride] = parB;
                            hFine[idx * stride] = hFine[par * stride];
                            idx = par;
                        } else {
                            break;
                        }
                    }
                    nxtErr[idx * stride] = totE;
                    nxtSt[idx * stride] = nst;
                    hPrev[idx * stride] = ushort(bi);
                    hByte[idx * stride] = uchar(cbyte);
                    hFine[idx * stride] = uchar(f4);
                    topErr = nxtErr[0];
                    topByte = hByte[0];
                } else if (totE < topErr || (totE == topErr && uchar(cbyte) < topByte)) {
                    nxtErr[0] = totE;
                    nxtSt[0] = nst;
                    hPrev[0] = ushort(bi);
                    hByte[0] = uchar(cbyte);
                    hFine[0] = uchar(f4);
                    heap_sift_down(nxtErr, nxtSt, hPrev, hByte, hFine, stride, beam, 0u);
                    topErr = nxtErr[0];
                    topByte = hByte[0];
                }
            }
        }
        // Swap cur/nxt buffers in place for the next step.
        device float* tmpE = curErr; curErr = nxtErr; nxtErr = tmpE;
        device uint*  tmpS = curSt;  curSt  = nxtSt;  nxtSt  = tmpS;
        curN = nxtN;
    }

    // Find best final beam entry (lowest error, tie-break lower index).
    uint bestBi = 0u;
    float bestE = curErr[0];
    for (uint bi = 1u; bi < curN; ++bi) {
        const float e = curErr[bi * stride];
        if (e < bestE) { bestE = e; bestBi = bi; }
    }

    // Backtrack chosen coarse bytes and fine bits.
    uchar chosenByte[8];
    uchar chosenFine[8];
    uint cur = bestBi;
    for (int step = int(nSteps) - 1; step >= 0; --step) {
        const size_t off = (size_t(step) * beam + cur) * stride + gid;
        chosenByte[step] = bt_byte[off];
        chosenFine[step] = bt_fine[off];
        cur = uint(bt_prev[off]);
    }

    // Reconstruct exact q_out and pack tiles.
    uint st = st_in[gid];
    uint words[2] = {0u, 0u};
    uint fineWord = 0u;
    for (uint step = 0u; step < nSteps; ++step) {
        const uint sub = step >> 2u;
        const uint s = step & 3u;
        const uint b = uint(chosenByte[step]);
        const uint f4 = uint(chosenFine[step]);
        st = (st << 8u) | b;
        words[sub] |= (b << (s * 8u));
        if (p.bits == 3u) {
            const uint fmask = ((f4 & 1u) | ((f4 & 2u) << 7u)
                              | ((f4 & 4u) << 14u) | ((f4 & 8u) << 21u));
            fineWord |= (fmask << (4u * sub + s));
            const uint A = st * QW_SWAR_K0[s];
            const uint c = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
            const uint u = c + (fmask << 3u);
            const uint qWord = (u + 0x6D6D6D6Du) ^ 0x80808080u;
            const uint row = ((s & 1u) != 0u) ? r1 : r0;
            const uint kOff = sub * 32u + fn + ((s >= 2u) ? 16u : 0u);
            const size_t qIdx = size_t(row) * p.k_blk + kOff;
            q_out[qIdx + 0u] = int8_t(qWord & 0xFFu);
            q_out[qIdx + 1u] = int8_t((qWord >> 8u) & 0xFFu);
            q_out[qIdx + 2u] = int8_t((qWord >> 16u) & 0xFFu);
            q_out[qIdx + 3u] = int8_t((qWord >> 24u) & 0xFFu);
        } else {
            const uint A = st * QW_SWAR_K0[s];
            const uint u = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
            const uint qWord = (u + 0x71717171u) ^ 0x80808080u;
            const uint row = ((s & 1u) != 0u) ? r1 : r0;
            const uint kOff = sub * 32u + fn + ((s >= 2u) ? 16u : 0u);
            const size_t qIdx = size_t(row) * p.k_blk + kOff;
            q_out[qIdx + 0u] = int8_t(qWord & 0xFFu);
            q_out[qIdx + 1u] = int8_t((qWord >> 8u) & 0xFFu);
            q_out[qIdx + 2u] = int8_t((qWord >> 16u) & 0xFFu);
            q_out[qIdx + 3u] = int8_t((qWord >> 24u) & 0xFFu);
        }
    }

    if (p.bits == 3u) {
        device uint* tPtr = tile_out + size_t(bt) * 96u;
        tPtr[lane] = words[0];
        tPtr[32u + lane] = words[1];
        tPtr[64u + lane] = fineWord;
        st_out[gid] = swar_bswap32(words[1]);
    } else if (p.k_blk == 64u) {
        device uint* tPtr = tile_out + size_t(bt) * 64u;
        tPtr[lane] = words[0];
        tPtr[32u + lane] = words[1];
        st_out[gid] = swar_bswap32(words[1]);
    } else {
        device uint* tPtr = tile_out + size_t(bt) * 32u;
        tPtr[lane] = words[0];
        st_out[gid] = swar_bswap32(words[0]);
    }
}
)MSL";

struct SwarEncParams {
    uint32_t n_rows;
    uint32_t k_blk;
    uint32_t n_tiles;
    uint32_t n_steps;
    uint32_t beam;
    uint32_t bits;
    uint32_t total_lanes;
};

static std::mutex g_swar_mtx;
static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_pso = nil;

static id<MTLBuffer> g_w_buf = nil;
static id<MTLBuffer> g_s_buf = nil;
static id<MTLBuffer> g_stin_buf = nil;
static id<MTLBuffer> g_tile_buf = nil;
static id<MTLBuffer> g_q_buf = nil;
static id<MTLBuffer> g_stout_buf = nil;
static id<MTLBuffer> g_berr_buf = nil;
static id<MTLBuffer> g_bst_buf = nil;
static id<MTLBuffer> g_btprev_buf = nil;
static id<MTLBuffer> g_btbyte_buf = nil;
static id<MTLBuffer> g_btfine_buf = nil;

static id<MTLBuffer> ensure_buf(id<MTLBuffer> __strong& slot, size_t need) {
    if (need < 64) need = 64;
    if (slot == nil || slot.length < need) {
        size_t alloc = need + (need >> 2);
        slot = [g_dev newBufferWithLength:alloc options:MTLResourceStorageModeShared];
    }
    return slot;
}

extern "C" int swar_metal_init(void) {
    std::lock_guard<std::mutex> lock(g_swar_mtx);
    if (g_pso != nil) return 0;
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) return -1;
        g_queue = [g_dev newCommandQueue];
        if (!g_queue) return -2;
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:[NSString stringWithUTF8String:kSwarEncMetalSrc]
                                                 options:opts
                                                   error:&err];
        if (!lib) {
            NSLog(@"swar_metal_enc compile error: %@", err);
            return -3;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"swar_encode_block_kernel"];
        if (!fn) return -4;
        g_pso = [g_dev newComputePipelineStateWithFunction:fn error:&err];
        if (!g_pso) {
            NSLog(@"swar_metal_enc pso error: %@", err);
            return -5;
        }
    }
    return 0;
}

extern "C" int swar_metal_encode_block(
    const float* w_rot_blk,
    const float* s_row,
    const uint32_t* st_in,
    uint32_t* tile_out,
    int8_t* q_signed_out,
    uint32_t* st_out,
    uint32_t n_rows,
    uint32_t k_blk,
    uint32_t beam,
    uint32_t bits)
{
    if (!w_rot_blk || !s_row || !st_in || !tile_out || !q_signed_out || !st_out) return -1;
    if (n_rows == 0 || (n_rows % 16) != 0 || beam == 0 || beam > 128) return -2;
    if (bits == 3 && k_blk != 64) return -3;
    if (bits == 2 && k_blk != 32 && k_blk != 64) return -4;
    if (bits != 2 && bits != 3) return -5;

    if (g_pso == nil) {
        int rc = swar_metal_init();
        if (rc != 0) return rc;
    }

    std::lock_guard<std::mutex> lock(g_swar_mtx);
    @autoreleasepool {
        const uint32_t n_tiles = n_rows / 16;
        const uint32_t n_steps = k_blk / 8;
        const uint32_t total_lanes = n_tiles * 32;
        const size_t w_bytes = size_t(n_rows) * k_blk * sizeof(float);
        const size_t s_bytes = size_t(n_rows) * sizeof(float);
        const size_t st_bytes = size_t(total_lanes) * sizeof(uint32_t);
        const size_t tile_words = (bits == 3) ? size_t(n_tiles) * 96 : size_t(n_tiles) * (k_blk == 64 ? 64 : 32);
        const size_t tile_bytes = tile_words * sizeof(uint32_t);
        const size_t q_bytes = size_t(n_rows) * k_blk * sizeof(int8_t);
        const size_t beam2_elems = size_t(2) * beam * total_lanes;
        const size_t bt_elems = size_t(n_steps) * beam * total_lanes;

        id<MTLBuffer> wBuf = ensure_buf(g_w_buf, w_bytes);
        id<MTLBuffer> sBuf = ensure_buf(g_s_buf, s_bytes);
        id<MTLBuffer> stInBuf = ensure_buf(g_stin_buf, st_bytes);
        id<MTLBuffer> tileBuf = ensure_buf(g_tile_buf, tile_bytes);
        id<MTLBuffer> qBuf = ensure_buf(g_q_buf, q_bytes);
        id<MTLBuffer> stOutBuf = ensure_buf(g_stout_buf, st_bytes);
        id<MTLBuffer> bErrBuf = ensure_buf(g_berr_buf, beam2_elems * sizeof(float));
        id<MTLBuffer> bStBuf = ensure_buf(g_bst_buf, beam2_elems * sizeof(uint32_t));
        id<MTLBuffer> btPrevBuf = ensure_buf(g_btprev_buf, bt_elems * sizeof(uint16_t));
        id<MTLBuffer> btByteBuf = ensure_buf(g_btbyte_buf, bt_elems * sizeof(uint8_t));
        id<MTLBuffer> btFineBuf = ensure_buf(g_btfine_buf, bt_elems * sizeof(uint8_t));

        if (!wBuf || !sBuf || !stInBuf || !tileBuf || !qBuf || !stOutBuf ||
            !bErrBuf || !bStBuf || !btPrevBuf || !btByteBuf || !btFineBuf) {
            return -6;
        }

        memcpy(wBuf.contents, w_rot_blk, w_bytes);
        memcpy(sBuf.contents, s_row, s_bytes);
        memcpy(stInBuf.contents, st_in, st_bytes);

        SwarEncParams p = {n_rows, k_blk, n_tiles, n_steps, beam, bits, total_lanes};
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso];
        [enc setBuffer:wBuf offset:0 atIndex:0];
        [enc setBuffer:sBuf offset:0 atIndex:1];
        [enc setBuffer:stInBuf offset:0 atIndex:2];
        [enc setBuffer:tileBuf offset:0 atIndex:3];
        [enc setBuffer:qBuf offset:0 atIndex:4];
        [enc setBuffer:stOutBuf offset:0 atIndex:5];
        [enc setBuffer:bErrBuf offset:0 atIndex:6];
        [enc setBuffer:bStBuf offset:0 atIndex:7];
        [enc setBuffer:btPrevBuf offset:0 atIndex:8];
        [enc setBuffer:btByteBuf offset:0 atIndex:9];
        [enc setBuffer:btFineBuf offset:0 atIndex:10];
        [enc setBytes:&p length:sizeof(p) atIndex:11];

        const NSUInteger tgW = 32;
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tgW, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"swar_metal_enc GPU error: %@", cb.error);
            return -7;
        }

        memcpy(tile_out, tileBuf.contents, tile_bytes);
        memcpy(q_signed_out, qBuf.contents, q_bytes);
        memcpy(st_out, stOutBuf.contents, st_bytes);
    }
    return 0;
}
