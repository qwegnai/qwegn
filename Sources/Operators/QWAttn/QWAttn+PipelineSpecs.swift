// QWAttn+PipelineSpecs.swift — Operator-owned Metal pipeline requirements for QWAttn.
import Foundation
import QWCore
import QWHAL
import QWKV

private func filterNaxSpecs(
    _ names: [String],
    halCaps: QWDeviceCaps
) -> [QWHalPipelineSpec] {
    let useNAX = halCaps.isMetal4TensorCapable
    return names.compactMap { name in
        if !useNAX && QWNaxKernelRegistry.names.contains(name) { return nil }
        return QWHalPipelineSpec(name: name)
    }
}

private func kvModeSuffixString(_ kvMode: QWKVMode) -> String {
    switch kvMode {
    case .f16: return "f16"
    case .q8: return "q8"
    case .q4: return "q4"
    }
}

extension QWMLAAttnOperator {
    public static func requiredPipelineSpecs(
        halCaps: QWDeviceCaps,
        isDSA: Bool,
        hasIndexer: Bool,
        hasSub2SHVQ: Bool
    ) -> [QWHalPipelineSpec] {
        var names = [
            "qwg_mla_absorb_q", "qwg_mla_absorb_q_mma", "qwg_mla_absorb_q_nax",
            "qwg_mla_proj_uv", "qwg_mla_proj_uv_mma", "qwg_mla_proj_uv_nax",
            "qwg_mla_head_gate_proj", "qwg_mla_vha_gate_rot",
        ]
        if hasSub2SHVQ {
            names.append(contentsOf: [
                "qwg_mla_absorb_q_sub2", "qwg_mla_absorb_q_mma_sub2", "qwg_mla_absorb_q_nax_sub2",
                "qwg_mla_proj_uv_sub2", "qwg_mla_proj_uv_mma_sub2", "qwg_mla_proj_uv_nax_sub2",
            ])
        }
        if isDSA || hasIndexer {
            names.append(contentsOf: [
                "qwg_mla_q_rope_idx_prep",
                "qwg_mla_mzf_pack_sidecars",
            ])
        }
        if hasIndexer {
            names.append(contentsOf: [
                "qwg_mla_pool_keys", "qwg_mla_gate_weights_proj",
                "qwg_mla_indexer_score_select", "qwg_mla_flashindexer_select_heads",
                "qwg_mla_indexer_score_mma", "qwg_mla_indexer_select",
                "qwg_mla_indexer_topk_part", "qwg_mla_indexer_topk_merge",
                "qwg_emeans_mla_flat_fallback", "qwg_emeans_mla_score_cands", "qwg_emeans_mla_score_coarse",
                "qwg_emeans_mla_score_cands_nax", "qwg_emeans_mla_score_coarse_nax",
                "qwg_emeans_cluster_1024", "qwg_emeans_cluster_1024_wide", "qwg_emeans_collect", "qwg_emeans_finalize",
                "qwg_mla_mzf_score_exact_nax_f16", "qwg_mla_mzf_score_exact_nax_lm4",
                "qwg_mla_mzf_score_zonocone8_nax_lm4",
            ])
            if !halCaps.isMetal4TensorCapable && halCaps.supportsSimdgroupMMA {
                names.append("qwg_mla_indexer_score_mma_lm4")
            }
        }
        if isDSA {
            names.append(contentsOf: [
                "qwg_mla_dsa_latent_prep",
                "qwg_mla_compress_keys_gated_f32",
                "qwg_mla_dsa_sparse_attn", "qwg_mla_dsa_sparse_attn_combine",
                "qwg_mla_dsa_sparse_attn_mma", "qwg_mla_dsa_sparse_attn_mma_split",
                "qwg_mla_dsa_sparse_attn_nax_h32", "qwg_mla_dsa_sparse_attn_nax_h64",
            ])
            if hasIndexer {
                names.append(contentsOf: [
                    "qwg_mla_mzf_zonocone_prep",
                    "qwg_mla_mzf_build_page_multipoles", "qwg_mla_mzf_fmsa2_blend",
                ])
            }
        } else {
            names.append(contentsOf: [
                "qwg_mla_latent_prep",
                "qwg_mla_sparse_attn", "qwg_mla_sparse_attn_combine",
                "qwg_mla_sparse_attn_mma", "qwg_mla_sparse_attn_mma_split",
            ])
        }
        var specs = filterNaxSpecs(names, halCaps: halCaps)
        if halCaps.isMetal4TensorCapable {
            let naxKVNames = isDSA
                ? ["qwg_mla_dsa_sparse_attn_nax", "qwg_mla_dsa_sparse_attn_nax_split"]
                : ["qwg_mla_sparse_attn_nax", "qwg_mla_sparse_attn_nax_h32", "qwg_mla_sparse_attn_nax_split"]
            for n in naxKVNames {
                for kvCode: UInt8 in [0, 1, 2] {
                    specs.append(QWHalPipelineSpec(name: n, kvModeCode: kvCode))
                }
            }
        }
        if isDSA && !halCaps.isMetal4TensorCapable && halCaps.supportsSimdgroupMMA {
            specs.append(QWHalPipelineSpec(name: "qwg_mla_dsa_sparse_attn_mma_split", polarKPe: true))
        }
        return specs
    }
}

extension QWHCAAttnOperator {
    public static func requiredPipelineSpecs(
        halCaps: QWDeviceCaps,
        hasSub2SHVQ: Bool,
        hasLearnedIndexer: Bool = false,
        effKVMode: QWKVMode? = nil
    ) -> [QWHalPipelineSpec] {
        var names = [
            "qwg_emeans_cluster_1024", "qwg_emeans_cluster_1024_wide", "qwg_emeans_collect", "qwg_emeans_finalize",
            "qwg_hca_attn_combine", "qwg_hca_attn_mma",
            "qwg_hca_compress_blocks", "qwg_hca_in_prep", "qwg_hca_lsa_q_prep",
            "qwg_hca_q_prep", "qwg_hca_vha_invrope", "qwg_hca_vha_invrope_nax",
            "qwg_hca_grouped_wo_a_gemv", "qwg_hca_grouped_wo_a_gemv_aq4", "qwg_hca_grouped_wo_a_gemv_aq8",
            "qwg_hca_grouped_wo_a_gemv_hq4", "qwg_hca_grouped_wo_a_gemv_mr",
            "qwg_hca_grouped_wo_a_gemv_mr_aq4", "qwg_hca_grouped_wo_a_gemv_mr_aq8", "qwg_hca_grouped_wo_a_gemv_mr_hq4",
            "qwg_hca_grouped_wo_a_mma",
            "qwg_hca_grouped_wo_a_nax", "qwg_hca_grouped_wo_a_nax_aq4", "qwg_hca_grouped_wo_a_nax_aq8",
            "qwg_hca_grouped_wo_a_nax_hq4", "qwg_hca_grouped_wo_a_nax_shvq4",
            "qwg_hca_grouped_wo_a_nax_t16", "qwg_hca_grouped_wo_a_nax_t16_shvq4",
        ]
        if hasLearnedIndexer {
            names.append(contentsOf: [
                "qwg_hca_idx_prep", "qwg_hca_idx_score_l1", "qwg_hca_idx_score_l2", "qwg_hca_idx_topk",
                "qwg_hca_idx_topk_part", "qwg_hca_idx_topk_merge",
                "qwg_hca_emeans_clear_blk_scores", "qwg_hca_emeans_scatter_cand_blocks",
                "qwg_hca_mzf_idx_score_l1_lm4", "qwg_hca_mzf_idx_score_l2_lm4",
                "qwg_hca_mzf_idx_score_l1_nax_lm4", "qwg_hca_mzf_idx_score_l2_nax_lm4",
                "qwg_mla_mzf_zonocone_prep", "qwg_mla_mzf_score_zonocone8_nax_lm4",
                "qwg_emeans_mla_flat_fallback", "qwg_emeans_mla_score_cands", "qwg_emeans_mla_score_coarse",
                "qwg_emeans_mla_score_cands_nax", "qwg_emeans_mla_score_coarse_nax",
            ])
        } else {
            names.append(contentsOf: [
                "qwg_emeans_lsa_flat_fallback", "qwg_emeans_lsa_score_cands", "qwg_emeans_lsa_score_coarse",
                "qwg_emeans_lsa_score_cands_nax", "qwg_emeans_lsa_score_coarse_nax",
            ])
            if !halCaps.isMetal4TensorCapable && halCaps.supportsSimdgroupMMA {
                names.append(contentsOf: ["qwg_emeans_lsa_score_cands_mma", "qwg_emeans_lsa_score_coarse_mma"])
            }
        }
        _ = hasSub2SHVQ
        names.append(contentsOf: [
            "qwg_hca_grouped_wo_a_gemv_sub2", "qwg_hca_grouped_wo_a_gemv_mr_sub2",
            "qwg_hca_grouped_wo_a_mma_sub2", "qwg_hca_grouped_wo_a_nax_sub2",
            "qwg_hca_grouped_wo_a_nax_t16_sub2",
        ])
        var specs = filterNaxSpecs(names, halCaps: halCaps)
        if halCaps.isMetal4TensorCapable {
            let kvCodes: [UInt8]
            if let effKVMode {
                switch effKVMode {
                case .f16: kvCodes = [0]
                case .q8:  kvCodes = [1]
                case .q4:  kvCodes = [2]
                }
            } else {
                kvCodes = [0, 1, 2]
            }
            for n in ["qwg_hca_attn_nax", "qwg_hca_attn_nax_prefill"] {
                for kvCode in kvCodes {
                    specs.append(QWHalPipelineSpec(name: n, kvModeCode: kvCode))
                }
            }
        }
        return specs
    }
}

extension QWMBSAAttnOperator {
    public static func requiredPipelineSpecs(
        halCaps: QWDeviceCaps,
        kvMode: QWKVMode
    ) -> [QWHalPipelineSpec] {
        let sfx = kvModeSuffixString(kvMode)
        var names = [
            "qwg_attn_decode_combine_batched",
            "qwg_mbsa_index_prep_f16", "qwg_mbsa_index_prep_polar_lm4",
            "qwg_mbsa_select_blocks", "qwg_mbsa_select_blocks_tiled32",
            "qwg_mbsa_select_blocks_tiled32_mma", "qwg_mbsa_select_blocks_tiled32_mma_lm4",
            "qwg_mbsa_select_part_nax",
            "qwg_mbsa_attn_\(sfx)", "qwg_mbsa_decode_sparse_\(sfx)",
            "qwg_mbsa_prefill_paged_mma_\(sfx)", "qwg_mbsa_prefill_paged_nax_\(sfx)",
        ]
        if halCaps.isMetal4TensorCapable || halCaps.supportsSimdgroupMMA {
            names.append("qwg_mbsa_select_merge")
        }
        if !halCaps.isMetal4TensorCapable && halCaps.supportsSimdgroupMMA {
            names.append("qwg_mbsa_select_part_mma")
        }
        return filterNaxSpecs(names, halCaps: halCaps)
    }
}

extension QWAttnSinkRel {
    public static func requiredPipelineSpecs(
        halCaps: QWDeviceCaps,
        kvMode: QWKVMode
    ) -> [QWHalPipelineSpec] {
        let sfx = kvModeSuffixString(kvMode)
        let names = [
            "qwg_attn_decode_sink_rel_combine",
            "qwg_attn_decode_sink_rel_gqa_\(sfx)",
            "qwg_attn_decode_sink_rel_gqa_batch_\(sfx)",
            "qwg_attn_decode_sink_rel_gqa_batch4_\(sfx)",
            "qwg_attn_decode_sink_rel_gqa_batch8_\(sfx)",
            "qwg_attn_decode_sink_rel_sparse_gqa_\(sfx)",
            "qwg_attn_prefill_sink_rel_mma_\(sfx)",
            "qwg_attn_prefill_sink_rel_nax_\(sfx)",
            "qwg_attn_prefill_sink_rel_sparse_mma_\(sfx)",
            "qwg_attn_prefill_sink_rel_sparse_nax_\(sfx)",
        ]
        return filterNaxSpecs(names, halCaps: halCaps)
    }
}

extension QWLSAOperator {
    public static func requiredPipelineSpecs(halCaps: QWDeviceCaps? = nil) -> [QWHalPipelineSpec] {
        var names = [
            "qwg_emeans_cluster_1024", "qwg_emeans_cluster_1024_wide", "qwg_emeans_collect", "qwg_emeans_finalize",
            "qwg_emeans_lsa_flat_fallback", "qwg_emeans_lsa_score_cands", "qwg_emeans_lsa_score_coarse",
            "qwg_lsa_index_prep", "qwg_lsa_index_prep_bf16",
            "qwg_lsa_index_prep_bf16_mh", "qwg_lsa_index_prep_mh",
            "qwg_lsa_mh_agg_hist", "qwg_lsa_mh_coarse_expand", "qwg_lsa_mh_collect",
            "qwg_lsa_mh_finalize", "qwg_lsa_mh_reduce_lse", "qwg_lsa_mh_score_heads",
            "qwg_lsa_pool_coarse_mh", "qwg_lsa_pool_keys", "qwg_lsa_pool_keys_mh",
            "qwg_lsa_select_blocks", "qwg_lsa_select_expand", "qwg_lsa_select_finalize",
            "qwg_lsa_select_hist2", "qwg_lsa_select_score", "qwg_lsa_ward_cluster_512",
        ]
        if let halCaps {
            if halCaps.isMetal4TensorCapable {
                names.append(contentsOf: [
                    "qwg_emeans_lsa_score_cands_nax", "qwg_emeans_lsa_score_coarse_nax",
                    "qwg_lsa_mh_mzf_score_heads_nax_lm4", "qwg_lsa_select_score_nax",
                ])
            } else if halCaps.supportsSimdgroupMMA {
                names.append(contentsOf: [
                    "qwg_emeans_lsa_score_cands_mma", "qwg_emeans_lsa_score_coarse_mma",
                    "qwg_lsa_mh_mzf_score_heads_mma_lm4", "qwg_lsa_select_score_mma",
                ])
            }
        }
        return names.map { QWHalPipelineSpec(name: $0) }
    }
}

extension QWAttnDecode {
    public static func requiredStandardSpecs(
        geometry: QWModelGeometry,
        halCaps: QWDeviceCaps,
        kvMode: QWKVMode
    ) -> [QWHalPipelineSpec] {
        let modeTail = kvMode == .f16 ? "" : "_\(kvModeSuffixString(kvMode))"
        var names = [
            "qwg_attn_decode_combine", "qwg_attn_decode_combine_batched",
            "qwg_attn_decode_combine_batched_general", "qwg_attn_decode_combine_general",
            "qwg_attn_decode\(modeTail)",
            "qwg_attn_decode_general\(modeTail)", "qwg_attn_decode_general_hd128\(modeTail)",
            "qwg_attn_decode_sparse\(modeTail)", "qwg_attn_decode_sparse_batched\(modeTail)",
            "qwg_attn_prefill_nax_x64",
            "qwg_attn_prefill_paged_general", "qwg_attn_prefill_paged_general_sparse",
        ]
        for m in 2...8 {
            names.append("qwg_attn_decode_general_shared_m\(m)\(modeTail)")
            names.append("qwg_attn_decode_general_shared_hd128_m\(m)\(modeTail)")
        }
        let hdTag = geometry.headDim <= 128 ? "_hd128" : ""
        names.append("qwg_attn_prefill_paged_mma_pair\(hdTag)\(modeTail)")
        names.append("qwg_attn_prefill_paged_mma_sparse_pair\(hdTag)\(modeTail)")
        names.append("qwg_attn_prefill_paged_nax_pair\(hdTag)\(modeTail)")
        names.append("qwg_attn_prefill_paged_nax_sparse_pair\(modeTail)")
        names.append("qwg_attn_prefill_paged_nax_sparse_pair_hd128\(modeTail)")
        if halCaps.isMetal4TensorCapable {
            if geometry.headDim <= 128 {
                names.append("qwg_attn_verify_nax_hd128\(modeTail)")
                names.append("qwg_attn_verify_nax_sparse_hd128\(modeTail)")
            } else if geometry.headDim <= 256 {
                names.append("qwg_attn_verify_nax_hd256\(modeTail)")
                names.append("qwg_attn_verify_nax_sparse_hd256\(modeTail)")
            }
        }
        return filterNaxSpecs(names, halCaps: halCaps)
    }
}

extension QWDecisionTopologyAttn {
    public static func requiredPipelineSpecs(halCaps: QWDeviceCaps) -> [QWHalPipelineSpec] {
        var names = ["qwg_attn_topology_prefill_f16", "qwg_attn_headwise_sigmoid_gate_f16"]
        if halCaps.isMetal4TensorCapable {
            names.append("qwg_attn_topology_prefill_nax_d64")
            names.append("qwg_attn_topology_prefill_nax_d128")
            names.append("qwg_attn_topology_prefill_i8_nax_d64")
            names.append("qwg_attn_topology_prefill_i8_nax_d128")
            names.append("qwg_attn_topology_prefill_splitk_nax_d64")
            names.append("qwg_attn_topology_prefill_splitk_nax_d128")
            names.append("qwg_attn_topology_prefill_splitk_i8_nax_d64")
            names.append("qwg_attn_topology_prefill_splitk_i8_nax_d128")
            names.append("qwg_attn_topology_splitk_combine_f16")
        } else if halCaps.supportsSimdgroupMMA {
            names.append("qwg_attn_topology_prefill_mma_d64")
            names.append("qwg_attn_topology_prefill_mma_d128")
        }
        return names.map { QWHalPipelineSpec(name: $0) }
    }
}
