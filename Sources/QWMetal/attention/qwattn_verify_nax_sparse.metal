// qwattn_verify_nax_sparse.metal — Split-KV NAX M<=16 sparse paged verify attention.
// Shares verified anchor-row (qRef = 0) LSA block list across all T <= 16 verify rows
// using single-staged TG SRAM (8 KiB for hd128, 16 KiB for hd256; 0 B stack spill).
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

#define QW_VNS_THREADS   128u
#define QW_VNS_BK        32u
#define QW_VNS_MAXSPLITS 64u

template <uint MODE, uint STAGE_DIM>
METAL_FUNC void qwg_vns_load_plane8(
    const device half* pool,
    uint pageIdx,
    uint slot,
    uint kvh,
    uint dim0,
    threadgroup half* dst,
    uint ob) {
    if constexpr (MODE == 0u) {
        const uint64_t rowOff = (uint64_t)slot * QW_ROW + (uint64_t)kvh * QW_HEAD_DIM + dim0;
        *(threadgroup uint4*)(dst + ob) = *(device const uint4*)(pool + (uint64_t)pageIdx * QW_PGEL + rowOff);
    } else if constexpr (MODE == 1u) {
        qwg_q8_load8((const device char*)pool, (uint64_t)pageIdx * QW_Q8_PGE, slot, kvh, dim0, dst, ob);
    } else {
        qwg_q4_load8((const device uchar*)pool, (uint64_t)pageIdx * QW_Q4_PGE, slot, kvh, dim0, dst, ob);
    }
}

template <uint MODE, uint STAGE_DIM>
METAL_FUNC void qwg_attn_verify_nax_sparse_body(
    const device half* qgate,
    const device half* kpool,
    const device half* vpool,
    const device int*  ktab,
    const device int*  vtab,
    device float*      partials,
    const device int*  blockList,
    const device uint* blockCountBuf,
    uint pos,
    uint T,
    uint splits,
    uint listStride,
    uint tid,
    uint sgi,
    uint3 tg,
    threadgroup half* stage,
    threadgroup uint* shAbsKey,
    threadgroup int*  shPk,
    threadgroup int*  shPv) {

    const uint headGroups = (QW_GQA_RATIO + 3u) >> 2u;
    const uint kvh = tg.x / headGroups;
    const uint qLocal = (tg.x % headGroups) * 4u + sgi;
    const bool activeHead = (qLocal < QW_GQA_RATIO);
    const uint head = kvh * QW_GQA_RATIO + qLocal;

    const float scale2 = QW_ATTN_SCALE * 1.4426950408889634f;
    constexpr short kU = 16;
    constexpr short kMaxNQ = short(STAGE_DIM >> 4);
    constexpr short kMaxNPair = short(STAGE_DIM >> 5);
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

    const uint kEndMax = pos + T;
    const uint anchorCompleteBlocks = (pos + 1u) >> 2u;
    const uint uCount = min(blockCountBuf[0], anchorCompleteBlocks);
    const uint tailStart = anchorCompleteBlocks * 4u;
    const uint nTail = (kEndMax > tailStart) ? (kEndMax - tailStart) : 0u;
    const uint totalSlots = uCount * 4u + nTail;
    const device int* myList = blockList;
    (void)listStride;

    const uint totalBlocks = (totalSlots + (QW_VNS_BK - 1u)) >> 5u;
    const uint b0 = (totalBlocks * tg.y) / splits;
    const uint b1 = (totalBlocks * (tg.y + 1u)) / splits;

    const uint kLoadVec8 = 4u * QW_HEAD_DIM;
    const uint vecPerRow = QW_HEAD_DIM >> 3;

    for (uint blk = b0; blk < b1; ++blk) {
        const uint s0 = blk * QW_VNS_BK;
        if (tid < QW_VNS_BK) {
            const uint slotIdx = s0 + tid;
            uint ak = 0xFFFFFFFFu;
            int pk = -1, pv = -1;
            if (slotIdx < totalSlots) {
                ak = (slotIdx < uCount * 4u)
                    ? (uint(myList[slotIdx >> 2u]) * 4u + (slotIdx & 3u))
                    : (tailStart + (slotIdx - uCount * 4u));
                if (ak < kEndMax) {
                    const uint page = ak >> 8u;
                    pk = ktab[page];
                    pv = vtab[page];
                }
            }
            shAbsKey[tid] = ak;
            shPk[tid] = pk;
            shPv[tid] = pv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint e = tid; e < kLoadVec8; e += QW_VNS_THREADS) {
            const uint kr = e / vecPerRow;
            const uint dim0 = (e % vecPerRow) << 3;
            const uint ob = kr * STAGE_DIM + dim0;
            const int pk = shPk[kr];
            const uint ak = shAbsKey[kr];
            if (pk >= 0 && ak < kEndMax) {
                qwg_vns_load_plane8<MODE, STAGE_DIM>(kpool, (uint)pk, ak & 255u, kvh, dim0, stage, ob);
            } else {
                *(threadgroup uint4*)(stage + ob) = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        NAXTile<half, 1, 2> Pt;
        if (activeHead) {
            NAXTile<float, 1, 2> Stile;
            Stile.clear();
            STEEL_PRAGMA_UNROLL
            for (short id = 0; id < kMaxNQ; id++) {
                if (id < nq) {
                    NAXTile<half, 2, 1> Kt;
                    Kt.template load<half, STAGE_DIM, 1>(stage + id * kU);
                    BaseNAXFrag::mma(Stile.frag_at(0, 0), Stile.frag_at(0, 1),
                                     Qf[id].frag_at(0, 0), metal::false_type{},
                                     Kt.frag_at(0, 0), Kt.frag_at(1, 0), metal::true_type{});
                }
            }

            const bool isUnmasked = (s0 + QW_VNS_BK <= totalSlots) && (shAbsKey[QW_VNS_BK - 1u] < pos);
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
                    const uint col0 = (uint)(ik * kU) + (uint)sn;
                    STEEL_PRAGMA_UNROLL
                    for (short loc = 0; loc < BaseNAXFrag::kElemsPerFrag; loc++) {
                        const uint i = (uint)(loc >> 2), j = (uint)(loc & 3);
                        const uint slotCol = col0 + j;
                        const uint abs_cc = shAbsKey[slotCol];
                        const uint abs_rr = pos + (uint)sm + i * 8u;
                        fg[loc] = (s0 + slotCol < totalSlots && abs_cc <= abs_rr && abs_cc < kEndMax)
                            ? (fg[loc] * scale2) : (-1e30f);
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
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < kLoadVec8; e += QW_VNS_THREADS) {
            const uint kr = e / vecPerRow;
            const uint dim0 = (e % vecPerRow) << 3;
            const uint ob = kr * STAGE_DIM + dim0;
            const int pv = shPv[kr];
            const uint ak = shAbsKey[kr];
            if (pv >= 0 && ak < kEndMax) {
                qwg_vns_load_plane8<MODE, STAGE_DIM>(vpool, (uint)pv, ak & 255u, kvh, dim0, stage, ob);
            } else {
                *(threadgroup uint4*)(stage + ob) = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (activeHead) {
            STEEL_PRAGMA_UNROLL
            for (short ik = 0; ik < short(QW_VNS_BK / kU); ik++) {
                STEEL_PRAGMA_UNROLL
                for (short pair = 0; pair < kMaxNPair; pair++) {
                    if (pair < npair) {
                        NAXTile<half, 1, 2> Vt;
                        Vt.template load<half, STAGE_DIM, 1>(stage + uint(ik * kU) * STAGE_DIM + pair * (2 * kU));
                        BaseNAXFrag::mma(Otile.frag_at(0, 2 * pair), Otile.frag_at(0, 2 * pair + 1),
                                         Pt.frag_at(0, ik), metal::false_type{},
                                         Vt.frag_at(0, 0), Vt.frag_at(0, 1), metal::false_type{});
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (activeHead) {
        const uint splitStride = max(QW_VNS_MAXSPLITS, splits);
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

#define QW_VNS_ENTRY(TAG, SFX, MODE, STAGE_DIM) \
kernel void qwg_attn_verify_nax_sparse_##TAG##SFX( \
    const device half* qgate         [[buffer(0)]], \
    const device half* kpool         [[buffer(1)]], \
    const device half* vpool         [[buffer(2)]], \
    const device int*  ktab          [[buffer(3)]], \
    const device int*  vtab          [[buffer(4)]], \
    device float*      partials      [[buffer(5)]], \
    const device int*  blockList     [[buffer(6)]], \
    const device uint* blockCountBuf [[buffer(7)]], \
    constant uint&     pos           [[buffer(8)]], \
    constant uint&     T             [[buffer(9)]], \
    constant uint&     splits        [[buffer(10)]], \
    constant uint&     listStride    [[buffer(11)]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sgi [[simdgroup_index_in_threadgroup]], \
    uint3 tg [[threadgroup_position_in_grid]]) { \
    threadgroup half stage[QW_VNS_BK * (STAGE_DIM)]; \
    threadgroup uint shAbsKey[QW_VNS_BK]; \
    threadgroup int  shPk[QW_VNS_BK]; \
    threadgroup int  shPv[QW_VNS_BK]; \
    qwg_attn_verify_nax_sparse_body<MODE, STAGE_DIM>( \
        qgate, kpool, vpool, ktab, vtab, partials, blockList, blockCountBuf, \
        pos, T, splits, listStride, tid, sgi, tg, stage, shAbsKey, shPk, shPv); \
}

QW_VNS_ENTRY(hd128, , 0u, 128u)
QW_VNS_ENTRY(hd128, _q8, 1u, 128u)
QW_VNS_ENTRY(hd128, _q4, 2u, 128u)
QW_VNS_ENTRY(hd256, , 0u, 256u)
QW_VNS_ENTRY(hd256, _q8, 1u, 256u)
QW_VNS_ENTRY(hd256, _q4, 2u, 256u)
#undef QW_VNS_ENTRY
#endif // !defined(QW_DISABLE_NAX)
