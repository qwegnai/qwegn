// 32-head (256T) head-major + heavy-first prefill NAX kernel for MLA;
// reads rowList directly from L1 so two 16-head groups share sparse KV pages.
#if !defined(QW_DISABLE_NAX)
#include "qw_mla_nax_common.metalh"

// Grid: (qHeads / 32, T, 1), Threadgroup: (256, 1, 1); 16 KiB TG SRAM (3 TGs/core).
kernel void qwg_mla_sparse_attn_nax_h32(
    device const half*           qAbs      [[buffer(0)]],
    device const half*           kPool     [[buffer(1)]],
    device const half*           vPool     [[buffer(2)]],
    device const int*            kTable    [[buffer(3)]],
    device const int*            vTable    [[buffer(4)]],
    device const int*            blockList [[buffer(5)]],
    device half*                 uLatOut   [[buffer(6)]],
    constant MLASparseAttnParams& p        [[buffer(7)]],
    uint2                        tg        [[threadgroup_position_in_grid]],
    uint                         sg        [[simdgroup_index_in_threadgroup]],
    uint                         lane      [[thread_index_in_simdgroup]]
) {
    if (tg.y >= p.T || tg.x * 32u >= p.qHeads) return;
    threadgroup float sPart[2 * 4 * 16 * 32];
    const uint t = p.T - 1u - tg.y;
    const uint sg_h = sg >> 2u;
    const uint sg_d = sg & 3u;
    const uint h0 = tg.x * 32u + sg_h * MLA_NAX_HG;
    const uint effKV = (QW_KV_MODE_SPEC < 3u) ? QW_KV_MODE_SPEC : p.kvMode;
    if (effKV == 0u) {
        qwg_mla_nax_attend<false, 0u, 2u>(qAbs, kPool, vPool, kTable, vTable, blockList, uLatOut, nullptr, p,
                                          t, h0, 0u, 1u, sg_h, sg_d, lane, sPart);
    } else if (effKV == 1u) {
        qwg_mla_nax_attend<false, 1u, 2u>(qAbs, kPool, vPool, kTable, vTable, blockList, uLatOut, nullptr, p,
                                          t, h0, 0u, 1u, sg_h, sg_d, lane, sPart);
    } else {
        qwg_mla_nax_attend<false, 2u, 2u>(qAbs, kPool, vPool, kTable, vTable, blockList, uLatOut, nullptr, p,
                                          t, h0, 0u, 1u, sg_h, sg_d, lane, sPart);
    }
}
#endif // !defined(QW_DISABLE_NAX)
