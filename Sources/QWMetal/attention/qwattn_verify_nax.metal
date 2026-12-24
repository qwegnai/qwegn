// qwattn_verify_nax.metal — Split-KV NAX M<=16 paged verify attention (headDim <= 128).
// Stages 32 keys/values per cooperative TG (4 Q-heads/TG) and writes partials
// matching qwg_attn_decode_combine_batched_general.
#if !defined(QW_DISABLE_NAX)
#if !defined(__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) || __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200
#error "NAX cooperative_tensor kernels require -mmacosx-version-min=26.2 or newer (Apple MPP operand_index ABI)."
#endif
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "mlx/backend/metal/kernels/steel/defines.h"
#include "mlx/backend/metal/kernels/steel/utils/integral_constant.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "include/qw_geometry_constants.metalh"
#include "include/qw_kv_paged.metalh"
#include "include/qw_dequant.metalh"

using namespace metal;
using namespace mlx::steel;

#define QW_VNAX_THREADS   128u
#define QW_VNAX_BK        32u
#define QW_VNAX_STAGE_DIM 128u
#define QW_VNAX_MAXSPLITS 64u

template <uint MODE>
METAL_FUNC void qwg_attn_verify_nax_body(
    const device half* qgate,
    const device half* kpool,
    const device half* vpool,
    const device int*  ktab,
    const device int*  vtab,
    device float*      partials,
    uint pos,
    uint T,
    uint splits,
    uint slidingWindow,
    uint tid,
    uint sgi,
    uint3 tg,
    threadgroup half* kvblk,
    threadgroup half* vblk) {

    const uint headGroups = (QW_GQA_RATIO + 3u) >> 2u;
    const uint kvh = tg.x / headGroups;
    const uint qLocal = (tg.x % headGroups) * 4u + sgi;
    const bool activeHead = (qLocal < QW_GQA_RATIO);
    const uint head = kvh * QW_GQA_RATIO + qLocal;

    const float scale2 = QW_ATTN_SCALE * 1.4426950408889634f;
    constexpr short kU = 16;
    constexpr short kMaxNQ = short(QW_VNAX_STAGE_DIM >> 4);
    constexpr short kMaxNPair = short(QW_VNAX_STAGE_DIM >> 5);
    const short nq = short(QW_HEAD_DIM >> 4);
    const short npair = short(QW_HEAD_DIM >> 5);

    const short2 sc = BaseNAXFrag::get_coord();
    const short sm = sc.y, sn = sc.x;

    NAXTile<half, 1, 1> Qf[kMaxNQ];
    if (activeHead) {
        const device half* qdev = qgate + (uint64_t)head * QW_Q_STRIDE * QW_HEAD_DIM;
        STEEL_PRAGMA_UNROLL
        for (short id = 0; id < kMaxNQ; id++) {
            if (id < nq) {
                if (T == 16u) Qf[id].load(qdev + id * kU, int(QW_QPROJ_OUT));
                else Qf[id].load_safe(qdev + id * kU, int(QW_QPROJ_OUT), short2(kU, short(T)));
            }
        }
    }

    NAXTile<float, 1, kMaxNQ> Otile;
    Otile.clear();
    float mrow[2] = {-1e30f, -1e30f};
    float lrow[2] = {0.0f, 0.0f};

    const uint effSW = (slidingWindow > 0u) ? slidingWindow : 0x7FFFFFFFu;
    const uint kStartRaw = (pos + 1u > effSW) ? (pos + 1u - effSW) : 0u;
    const uint nStartAll = kStartRaw & ~(QW_VNAX_BK - 1u);
    const uint kEndMax = pos + T;
    const uint minReqSW = (kEndMax > effSW) ? (kEndMax - effSW) : 0u;
    const uint totalBlocks = (kEndMax > nStartAll) ? ((kEndMax - nStartAll + (QW_VNAX_BK - 1u)) >> 5u) : 0u;
    const uint b0 = (totalBlocks * tg.y) / splits;
    const uint b1 = (totalBlocks * (tg.y + 1u)) / splits;

    const uint kLoadVec8 = 4u * QW_HEAD_DIM;
    const uint vecPerRow = QW_HEAD_DIM >> 3;

    for (uint blk = b0; blk < b1; ++blk) {
        const uint n0 = nStartAll + blk * QW_VNAX_BK;
        const bool fullTile = (n0 + QW_VNAX_BK <= kEndMax);

        if constexpr (MODE != 0u) {
            for (uint e = tid; e < kLoadVec8; e += QW_VNAX_THREADS) {
                const uint kr = e / vecPerRow;
                const uint dim0 = (e % vecPerRow) << 3;
                const uint absKey = n0 + kr;
                const uint ob = kr * QW_VNAX_STAGE_DIM + dim0;
                if (absKey < kEndMax) {
                    const uint page = absKey >> 8;
                    const uint slot = absKey & 255u;
                    const int pkRaw = ktab[page];
                    const int pvRaw = vtab[page];
                    if (pkRaw >= 0 && pvRaw >= 0) {
                        const uint pk = (uint)pkRaw;
                        const uint pv = (uint)pvRaw;
                        if constexpr (MODE == 1u) {
                            qwg_q8_load8((const device char*)kpool, (uint64_t)pk * QW_Q8_PGE, slot, kvh, dim0, kvblk, ob);
                            qwg_q8_load8((const device char*)vpool, (uint64_t)pv * QW_Q8_PGE, slot, kvh, dim0, vblk, ob);
                        } else {
                            qwg_q4_load8((const device uchar*)kpool, (uint64_t)pk * QW_Q4_PGE, slot, kvh, dim0, kvblk, ob);
                            qwg_q4_load8((const device uchar*)vpool, (uint64_t)pv * QW_Q4_PGE, slot, kvh, dim0, vblk, ob);
                        }
                    } else {
                        *(threadgroup uint4*)(kvblk + ob) = uint4(0u);
                        *(threadgroup uint4*)(vblk + ob)  = uint4(0u);
                    }
                } else {
                    *(threadgroup uint4*)(kvblk + ob) = uint4(0u);
                    *(threadgroup uint4*)(vblk + ob)  = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (activeHead) {
            NAXTile<float, 1, 2> Stile;
            Stile.clear();
            if constexpr (MODE == 0u) {
                const int pkRaw = (n0 < kEndMax) ? ktab[n0 >> 8u] : -1;
                if (pkRaw >= 0) {
                    const device half* kBase = kpool + (uint64_t)(uint)pkRaw * QW_PGEL
                        + (uint64_t)(n0 & 255u) * QW_ROW + (uint64_t)kvh * QW_HEAD_DIM;
                    if (fullTile) {
                        STEEL_PRAGMA_UNROLL
                        for (short id = 0; id < kMaxNQ; id++) {
                            if (id < nq) {
                                NAXTile<half, 2, 1> Kt;
                                Kt.load(kBase + id * kU, int(QW_ROW));
                                BaseNAXFrag::mma(Stile.frag_at(0, 0), Stile.frag_at(0, 1),
                                                 Qf[id].frag_at(0, 0), metal::false_type{},
                                                 Kt.frag_at(0, 0), Kt.frag_at(1, 0), metal::true_type{});
                            }
                        }
                    } else {
                        const short validK = short(kEndMax - n0);
                        STEEL_PRAGMA_UNROLL
                        for (short id = 0; id < kMaxNQ; id++) {
                            if (id < nq) {
                                NAXTile<half, 2, 1> Kt;
                                Kt.load_rows(kBase + id * kU, int(QW_ROW), validK);
                                BaseNAXFrag::mma(Stile.frag_at(0, 0), Stile.frag_at(0, 1),
                                                 Qf[id].frag_at(0, 0), metal::false_type{},
                                                 Kt.frag_at(0, 0), Kt.frag_at(1, 0), metal::true_type{});
                            }
                        }
                    }
                }
            } else {
                STEEL_PRAGMA_UNROLL
                for (short id = 0; id < kMaxNQ; id++) {
                    if (id < nq) {
                        NAXTile<half, 2, 1> Kt;
                        Kt.template load<half, QW_VNAX_STAGE_DIM, 1>(kvblk + id * kU);
                        BaseNAXFrag::mma(Stile.frag_at(0, 0), Stile.frag_at(0, 1),
                                         Qf[id].frag_at(0, 0), metal::false_type{},
                                         Kt.frag_at(0, 0), Kt.frag_at(1, 0), metal::true_type{});
                    }
                }
            }
            const bool isUnmasked = (n0 + QW_VNAX_BK <= pos) && (n0 >= minReqSW);
            if (isUnmasked) {
                STEEL_PRAGMA_UNROLL
                for (short ik = 0; ik < 2; ik++) {
                    thread auto& fg = Stile.frag_at(0, ik);
                    STEEL_PRAGMA_UNROLL
                    for (short loc = 0; loc < BaseNAXFrag::kElemsPerFrag; loc++) fg[loc] *= scale2;
                }
            } else {
                STEEL_PRAGMA_UNROLL
                for (short ik = 0; ik < 2; ik++) {
                    thread auto& fg = Stile.frag_at(0, ik);
                    const uint col0 = n0 + (uint)(ik * kU) + (uint)sn;
                    STEEL_PRAGMA_UNROLL
                    for (short loc = 0; loc < BaseNAXFrag::kElemsPerFrag; loc++) {
                        const uint i = (uint)(loc >> 2), j = (uint)(loc & 3);
                        const uint abs_cc = col0 + j;
                        const uint abs_rr = pos + (uint)sm + i * 8u;
                        const bool inWin = (abs_rr >= abs_cc) && ((abs_rr - abs_cc) < effSW);
                        fg[loc] = (abs_cc <= abs_rr && abs_cc < kEndMax && inWin) ? (fg[loc] * scale2) : (-1e30f);
                    }
                }
            }

            float mnew[2] = {mrow[0], mrow[1]};
            STEEL_PRAGMA_UNROLL
            for (short ik = 0; ik < 2; ik++) {
                thread auto& fg = Stile.frag_at(0, ik);
                STEEL_PRAGMA_UNROLL
                for (short i = 0; i < BaseNAXFrag::kElemRows; i++) {
                    float v = max(max(fg[i * 4 + 0], fg[i * 4 + 1]), max(fg[i * 4 + 2], fg[i * 4 + 3]));
                    mnew[i] = max(mnew[i], v);
                }
            }
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 2; i++) {
                mnew[i] = max(mnew[i], simd_shuffle_xor(mnew[i], ushort(1)));
                mnew[i] = max(mnew[i], simd_shuffle_xor(mnew[i], ushort(8)));
            }

            NAXTile<half, 1, 2> Pt;
            float psum[2] = {0.0f, 0.0f};
            STEEL_PRAGMA_UNROLL
            for (short ik = 0; ik < 2; ik++) {
                thread auto& sf = Stile.frag_at(0, ik);
                thread auto& pf = Pt.frag_at(0, ik);
                STEEL_PRAGMA_UNROLL
                for (short loc = 0; loc < BaseNAXFrag::kElemsPerFrag; loc++) {
                    const short i = loc >> 2;
                    const float x = (isUnmasked || sf[loc] > -1e29f) ? fast::exp2(sf[loc] - mnew[i]) : 0.0f;
                    pf[loc] = half(x);
                    psum[i] += x;
                }
            }
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 2; i++) {
                psum[i] += simd_shuffle_xor(psum[i], ushort(1));
                psum[i] += simd_shuffle_xor(psum[i], ushort(8));
                const bool grew = (mnew[i] > mrow[i]) && (mrow[i] > -1e29f);
                const float corr = grew ? fast::exp2(mrow[i] - mnew[i]) : 1.0f;
                lrow[i] = lrow[i] * corr + psum[i];
                if (grew) {
                    STEEL_PRAGMA_UNROLL
                    for (short d = 0; d < kMaxNQ; d++) {
                        if (d < nq) {
                            thread auto& ofg = Otile.frag_at(0, d);
                            STEEL_PRAGMA_UNROLL
                            for (short j = 0; j < 4; j++) ofg[i * 4 + j] *= corr;
                        }
                    }
                }
                mrow[i] = mnew[i];
            }

            if constexpr (MODE == 0u) {
                const int pvRaw = (n0 < kEndMax) ? vtab[n0 >> 8u] : -1;
                if (pvRaw >= 0) {
                    const device half* vBase = vpool + (uint64_t)(uint)pvRaw * QW_PGEL
                        + (uint64_t)(n0 & 255u) * QW_ROW + (uint64_t)kvh * QW_HEAD_DIM;
                    if (fullTile) {
                        STEEL_PRAGMA_UNROLL
                        for (short ik = 0; ik < short(QW_VNAX_BK / kU); ik++) {
                            const device half* vRow = vBase + (uint64_t)uint(ik * kU) * QW_ROW;
                            STEEL_PRAGMA_UNROLL
                            for (short pair = 0; pair < kMaxNPair; pair++) {
                                if (pair < npair) {
                                    NAXTile<half, 1, 2> Vt;
                                    Vt.load(vRow + pair * (2 * kU), int(QW_ROW));
                                    BaseNAXFrag::mma(Otile.frag_at(0, 2 * pair), Otile.frag_at(0, 2 * pair + 1),
                                                     Pt.frag_at(0, ik), metal::false_type{},
                                                     Vt.frag_at(0, 0), Vt.frag_at(0, 1), metal::false_type{});
                                }
                            }
                        }
                    } else {
                        STEEL_PRAGMA_UNROLL
                        for (short ik = 0; ik < short(QW_VNAX_BK / kU); ik++) {
                            const short validV = short(clamp(int(kEndMax) - int(n0 + uint(ik * kU)), 0, 16));
                            const device half* vRow = vBase + (uint64_t)uint(ik * kU) * QW_ROW;
                            STEEL_PRAGMA_UNROLL
                            for (short pair = 0; pair < kMaxNPair; pair++) {
                                if (pair < npair) {
                                    NAXTile<half, 1, 2> Vt;
                                    Vt.load_rows(vRow + pair * (2 * kU), int(QW_ROW), validV);
                                    BaseNAXFrag::mma(Otile.frag_at(0, 2 * pair), Otile.frag_at(0, 2 * pair + 1),
                                                     Pt.frag_at(0, ik), metal::false_type{},
                                                     Vt.frag_at(0, 0), Vt.frag_at(0, 1), metal::false_type{});
                                }
                            }
                        }
                    }
                }
            } else {
                STEEL_PRAGMA_UNROLL
                for (short ik = 0; ik < short(QW_VNAX_BK / kU); ik++) {
                    STEEL_PRAGMA_UNROLL
                    for (short pair = 0; pair < kMaxNPair; pair++) {
                        if (pair < npair) {
                            NAXTile<half, 1, 2> Vt;
                            Vt.template load<half, QW_VNAX_STAGE_DIM, 1>(vblk + uint(ik * kU) * QW_VNAX_STAGE_DIM + pair * (2 * kU));
                            BaseNAXFrag::mma(Otile.frag_at(0, 2 * pair), Otile.frag_at(0, 2 * pair + 1),
                                             Pt.frag_at(0, ik), metal::false_type{},
                                             Vt.frag_at(0, 0), Vt.frag_at(0, 1), metal::false_type{});
                        }
                    }
                }
            }
        }
        if constexpr (MODE != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (activeHead) {
        const uint splitStride = max(QW_VNAX_MAXSPLITS, splits);
        const uint rowStride = QW_HEAD_DIM + 2u;
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 2; i++) {
            const uint qi = (uint)sm + (uint)i * 8u;
            if (qi < T) {
                device float* dst = partials + ((uint64_t)qi * QW_Q_HEADS * splitStride
                    + (uint64_t)head * splitStride + (uint64_t)tg.y) * rowStride;
                STEEL_PRAGMA_UNROLL
                for (short d = 0; d < kMaxNQ; d++) {
                    if (d < nq) {
                        thread auto& ofg = Otile.frag_at(0, d);
                        const uint col0 = (uint)(d * kU) + (uint)sn;
                        STEEL_PRAGMA_UNROLL
                        for (short j = 0; j < 4; j++) dst[col0 + j] = ofg[i * 4 + j];
                    }
                }
                if (sn == 0) {
                    dst[QW_HEAD_DIM] = (lrow[i] > 0.0f) ? (mrow[i] * 0.6931471805599453f) : -1e30f;
                    dst[QW_HEAD_DIM + 1u] = lrow[i];
                }
            }
        }
    }
}

kernel void qwg_attn_verify_nax_hd128(
    const device half* qgate    [[buffer(0)]],
    const device half* kpool    [[buffer(1)]],
    const device half* vpool    [[buffer(2)]],
    const device int*  ktab     [[buffer(3)]],
    const device int*  vtab     [[buffer(4)]],
    device float*      partials [[buffer(5)]],
    constant uint&     pos      [[buffer(6)]],
    constant uint&     T        [[buffer(7)]],
    constant uint&     splits   [[buffer(8)]],
    constant uint&     slidingWindow [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    qwg_attn_verify_nax_body<0u>(qgate, kpool, vpool, ktab, vtab, partials,
                                 pos, T, splits, slidingWindow, tid, sgi, tg, nullptr, nullptr);
}

#define QW_VERIFY_NAX_ENTRY(SFX, MODE) \
kernel void qwg_attn_verify_nax_hd128##SFX( \
    const device half* qgate    [[buffer(0)]], \
    const device half* kpool    [[buffer(1)]], \
    const device half* vpool    [[buffer(2)]], \
    const device int*  ktab     [[buffer(3)]], \
    const device int*  vtab     [[buffer(4)]], \
    device float*      partials [[buffer(5)]], \
    constant uint&     pos      [[buffer(6)]], \
    constant uint&     T        [[buffer(7)]], \
    constant uint&     splits   [[buffer(8)]], \
    constant uint&     slidingWindow [[buffer(9)]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sgi [[simdgroup_index_in_threadgroup]], \
    uint3 tg [[threadgroup_position_in_grid]]) { \
    threadgroup half kvblk[QW_VNAX_BK * QW_VNAX_STAGE_DIM]; \
    threadgroup half vblk[QW_VNAX_BK * QW_VNAX_STAGE_DIM]; \
    qwg_attn_verify_nax_body<MODE>(qgate, kpool, vpool, ktab, vtab, partials, \
                                   pos, T, splits, slidingWindow, tid, sgi, tg, kvblk, vblk); \
}

QW_VERIFY_NAX_ENTRY(_q8, 1u)
QW_VERIFY_NAX_ENTRY(_q4, 2u)
#undef QW_VERIFY_NAX_ENTRY
#endif // !defined(QW_DISABLE_NAX)
