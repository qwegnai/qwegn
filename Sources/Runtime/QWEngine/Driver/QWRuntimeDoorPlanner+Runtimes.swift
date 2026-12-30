// QWRuntimeDoorPlanner+Runtimes.swift — HyperStream, Inkling2, and Decision PSO prewarm plans.
import Foundation
import QWAlloc
import QWAttn
import QWCore
import QWDecision
import QWGDN
import QWGEMM
import QWHAL
import QWHead
import QWKV
import QWMTP
import QWQuant
import QWVision

extension QWRuntimeDoorPlanner {
    public static func planHyperStream(
        geometry: QWModelGeometry,
        halCaps: QWDeviceCaps,
        kvModeSuffix: String,
        pack: QWQuant.Pack?,
        containerKinds: Set<QWWeightView.ContainerKind>? = nil,
        hasDFlash: Bool,
        hasMTP: Bool,
        isVariationalMTP: Bool = true,
        hasQSACluster: Bool,
        dflashSpecs: [QWHalPipelineSpec],
        weightBasis: QWWeightBasis? = nil
    ) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = []
        let containers = containerKinds ?? (pack.map { ActiveQuantProfile.probeContainers(in: $0).containers } ?? [])
        let hasAQ4G64 = containers.contains { !$0.isIncumbentContainer && !$0.isSHVQ && !$0.isInt8NAX && $0.bits == 4 && $0.groupSize == 64 }
        let hasAQ8G32 = containers.contains { !$0.isSHVQ && $0.bits == 8 && $0.groupSize == 32 }

        for name in QWKernelInventory.hyper_only {
            if !halCaps.isMetal4TensorCapable
                && (QWNaxKernelRegistry.names.contains(name) || name == "qwg_qsa_union_merge_g2") { continue }
            if (halCaps.isMetal4TensorCapable || !halCaps.supportsSimdgroupMMA)
                && (Self.hasKernelPrefix(name, "attn_sparse_gated_mma_") || name == "qwg_qsa_mzf_scores_mma_lm4") {
                continue
            }
            if (Self.hasKernelPrefix(name, "attn_prep_") || Self.hasKernelPrefix(name, "attn_sparse_gated_"))
                && !name.hasSuffix(kvModeSuffix) && !name.hasSuffix("_combine") && !name.hasSuffix("_f32") {
                continue
            }
            if (Self.hasKernelPrefix(name, "emeans_qsa_") || name == "qwg_lsa_qsa_select") && !hasQSACluster {
                continue
            }
            if name.contains("aq4_g64") && !hasAQ4G64 { continue }
            if name.contains("aq8_g32") && !hasAQ8G32 { continue }
            specs.append(QWHalPipelineSpec(name: name))
            if Self.hasKernelPrefix(name, "hc_up_mix_h32_aq") || Self.hasKernelPrefix(name, "hc_norm_down_inject_aq")
                || name == "qwg_hc_up_mix_h32_q4g_f32" || name == "qwg_hc_norm_down_inject_q4g_f32" {
                specs.append(QWHalPipelineSpec(name: name, aqSingleRow: true))
            }
        }

        let hasMoE = geometry.numExperts > 0
        let baseDoors: [String] = [
            "qwg_h32_f32", "qwg_latent_norm_h32_f32", "qwg_silu_mul_f32", "qwg_silu_mul_split_f16",
            "qwg_swiglu_softcap_f16",
            "qwg_add_f32", "qwg_f32_gemv", "qwg_f32_gemv_bm", "qwg_embed_aq_f32", "qwg_embed_bf16_f32",
            "qwg_bf16_to_f16", "qwg_cast_f16_to_f32", "qwg_cast_f32_to_f16", "qwg_fwht32_f16",
            "qwg_gdn_conv_prep_batch_f32", "qwg_gdn_conv_prep_f32", "qwg_gdn_conv_prep_seq_f32",
            "qwg_gdn_recurrent_batch_f32", "qwg_gdn_recurrent_batch_f32_k4",
            "qwg_gdn_recurrent_f32", "qwg_gdn_recurrent_f32_k4",
            "qwg_gdn_recurrent_rows_f32", "qwg_gdn_recurrent_rows_f32_k4",
            "qwg_gdn_recurrent_seq_f32", "qwg_gdn_norm_sigmoid_f32",
            "qwg_gdn_conv", "qwg_gdn_conv_headnorm_t1", "qwg_gdn_conv_headnorm_rows",
            "qwg_gdn_conv_headnorm", "qwg_gdn_conv_rotate",
            "qwg_gdn_recurrent", "qwg_gdn_recurrent_k4", "qwg_gdn_recurrent_rows", "qwg_gdn_recurrent_rows_k4", "qwg_gdn_rollback_rows",
            "qwg_head_argmax_fin", "qwg_head_softcap_f32", "qwg_mtp_argmax_target_checked", "qwg_verify_copy",
            "qwg_spec_collect_trunc", "qwg_spec_sample_trunc", "qwg_spec_stats",
            "qwg_spec_stats_fin", "qwg_spec_verify_lc_resolve",
            "qwg_spec_build_loop_rep_rows", "qwg_spec_verify_lc_pure_accept",
            "qwg_spec_verify_lc_pure_mass", "qwg_spec_verify_lc_pure_sample",
            "qwg_gemm_q4g_f32_bm", "qwg_gemm_q4g_f32_bm32", "qwg_gemm_q4g_nax_f32", "qwg_gemm_q4g_sg_f32",
            "qwg_gemv_q4g_f32_v4", "qwg_gemv_q4g_f32_v4_am", "qwg_gemv_q4g_f32_v4_am2",
        ]
        let moeDoors: [String] = hasMoE ? [
            "qwg_moe_group_build_buckets_f32", "qwg_moe_group_pairs_f32",
            "qwg_moe_down_reduce_combine_f32", "qwg_moe_down_reduce_combine_f32_nofma",
            "qwg_moe_down_shared_combine_q4g_f32", "qwg_moe_gateup_q4g_f32_r1",
            "qwg_moe_nax_gemm", "qwg_moe_nax_split_f32", "qwg_moe_sg_gemm", "qwg_moe_sg_split_f32",
            "qwg_moe_span_ids", "qwg_moe_promote_copy", "qwg_moe_resident_ids", "qwg_cold_event_bridge",
            "qwg_moe_route", "qwg_moe_route_decode",
            "qwg_router_gemm", "qwg_router_gemv", "qwg_router_nax", "qwg_router_nax_f32",
        ] : []
        for name in baseDoors + moeDoors {
            if !halCaps.isMetal4TensorCapable && QWNaxKernelRegistry.names.contains(name) { continue }
            specs.append(QWHalPipelineSpec(name: name))
            if name == "qwg_moe_down_shared_combine_q4g_f32" || name == "qwg_moe_gateup_q4g_f32_r1"
                || name == "qwg_gemv_q4g_f32_v4" || name == "qwg_gemv_q4g_f32_v4_am" {
                specs.append(QWHalPipelineSpec(name: name, aqSingleRow: true))
            }
            if name == "qwg_gemv_q4g_f32_v4" {
                specs.append(QWHalPipelineSpec(name: name, aqRowBucket: 2))
                specs.append(QWHalPipelineSpec(name: name, aqRowBucket: 4))
                if halCaps.registerBudgetTier != .gpr96Pro {
                    specs.append(QWHalPipelineSpec(name: name, aqRowBucket: 8))
                }
            } else if name == "qwg_gemv_q4g_f32_v4_am" {
                specs.append(QWHalPipelineSpec(name: name, aqRowBucket: 2))
                specs.append(QWHalPipelineSpec(name: name, aqRowBucket: 4))
                specs.append(QWHalPipelineSpec(name: name, aqRowBucket: 8))
            }
        }
        if !hasMoE && halCaps.supportsSimdgroupMMA {
            let swigluName = halCaps.isMetal4TensorCapable ? "qwg_gemm_q4g_h16_swiglu" : "qwg_gemm_q4g_sg_swiglu"
            specs.append(QWHalPipelineSpec(name: swigluName))
        }
        if pack == nil || containers.contains(.bf16) {
            specs.append(contentsOf: QWGemm.requiredBF16DenseSpecs(halCaps: halCaps))
        }
        let swigluClamps = geometry.swigluClampConfig?.distinctSpecs() ?? []
        for clamp in swigluClamps {
            if hasMoE {
                specs.append(QWHalPipelineSpec(name: "qwg_moe_route_decode", swigluClamp: clamp))
            } else {
                specs.append(QWHalPipelineSpec(name: "qwg_swiglu_softcap_f16", swigluClamp: clamp))
            }
        }
        if hasQSACluster {
            specs.append(contentsOf: [
                QWHalPipelineSpec(name: "qwg_emeans_cluster_1024"),
                QWHalPipelineSpec(name: "qwg_emeans_cluster_1024_wide"),
                QWHalPipelineSpec(name: "qwg_emeans_collect"),
                QWHalPipelineSpec(name: "qwg_emeans_finalize"),
            ])
        }
        if hasMTP {
            specs.append(QWHalPipelineSpec(name: "qwg_gdn_replay_state"))
            if isVariationalMTP {
                specs.append(QWHalPipelineSpec(name: "qwg_head_argmax_fin_variational"))
            }
        }
        if !containers.isEmpty {
            specs.append(contentsOf: QWGemm.requiredQuantContainerSpecs(
                halCaps: halCaps,
                containers: containers,
                hasGDN: true,
                hasMoE: hasMoE,
                hasHyperConnections: true,
                swigluClamps: swigluClamps,
                weightBasis: weightBasis
            ))
            for kind in containers where !kind.isIncumbentContainer && !kind.isInt8NAX && !kind.isSWAR && kind != .bf16 && kind != .f16 {
                let b = kind.bits; let g = kind.groupSize; let shvq = kind.isSHVQ
                if let name = QWGemmAQ.f32V4ArgmaxKernelName(bits: b, group: g, isSHVQ: shvq) {
                    specs.append(QWHalPipelineSpec(name: name))
                    specs.append(QWHalPipelineSpec(name: name, aqSingleRow: true))
                    specs.append(QWHalPipelineSpec(name: name, aqRowBucket: 2))
                    specs.append(QWHalPipelineSpec(name: name, aqRowBucket: 4))
                    if !shvq {
                        specs.append(QWHalPipelineSpec(name: name, aqRowBucket: 8))
                    }
                }
                if !hasMoE && halCaps.supportsSimdgroupMMA,
                   let swiglu = QWGemmAQ.swigluGemmKernelName(bits: b, group: g, isSHVQ: shvq, useNAX: halCaps.isMetal4TensorCapable) {
                    specs.append(QWHalPipelineSpec(name: swiglu))
                }
            }
        }
        if hasDFlash { specs.append(contentsOf: dflashSpecs) }
        return dedupSpecs(specs)
    }

    static func dedupSpecs(_ specs: [QWHalPipelineSpec]) -> [QWHalPipelineSpec] {
        var seen = Set<QWHalPipelineSpec>()
        seen.reserveCapacity(specs.count)
        return specs.filter { seen.insert($0).inserted }
    }

    public static func planInkling2(
        geometry: QWModelGeometry,
        halCaps: QWDeviceCaps,
        kvMode: QWKVMode,
        isQuantizedQWP: Bool,
        pack: QWQuant.Pack? = nil,
        hasLSA: Bool,
        hasDSpark: Bool,
        hasDFlash: Bool,
        dflashSpecs: [QWHalPipelineSpec],
        weightBasis: QWWeightBasis? = nil
    ) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = []
        for name in QWKernelInventory.inkling2_only {
            if !halCaps.isMetal4TensorCapable && QWNaxKernelRegistry.names.contains(name) { continue }
            if (halCaps.isMetal4TensorCapable || !halCaps.supportsSimdgroupMMA)
                && (name == "qwg_ink2_ctrl_down_sg_batch" || name == "qwg_ink2_ctrl_fg_blend_sg_batch") { continue }
            if Self.hasKernelPrefix(name, "ink2_dspark_") && !hasDSpark { continue }
            specs.append(QWHalPipelineSpec(name: name))
        }
        specs.append(contentsOf: QWAttnSinkRel.requiredPipelineSpecs(halCaps: halCaps, kvMode: kvMode))
        let useNAX = halCaps.isMetal4TensorCapable
        for name in [
            "qwg_bf16_to_f16", "qwg_cast_f16_to_f32", "qwg_cast_f32_to_f16", "qwg_fwht32_f16",
            "qwg_spec_collect_trunc", "qwg_spec_sample_trunc", "qwg_spec_stats",
            "qwg_spec_stats_fin", "qwg_spec_verify_lc_resolve", "qwg_verify_copy",
            "qwg_spec_build_loop_rep_rows", "qwg_spec_verify_lc_pure_accept",
            "qwg_spec_verify_lc_pure_mass", "qwg_spec_verify_lc_pure_sample",
            "qwg_head_argmax_fin", "qwg_multimax_f32", "qwg_head_softcap_f32",
            "qwg_head_argmax", "qwg_head_argmax_softcap", "qwg_mtp_argmax_target_checked",
            "qwg_rmsnorm", "qwg_silu_mul_f16", "qwg_add_bias_f16", "qwg_moe_router_bf16_f32",
            "qwg_moe_group_build_buckets_f32", "qwg_moe_build_active_buckets",
            "qwg_swiglu_softcap_f16", "qwg_moe_down_reduce_combine_bf16",
            "qwg_moe_gather_x", "qwg_moe_down_reduce_combine_f32",
            "qwg_moe_down_reduce_combine_f32_nofma", "qwg_moe_group_pairs_f32",
        ] {
            specs.append(QWHalPipelineSpec(name: name))
        }
        specs.append(contentsOf: QWHead.requiredBatchedSpecs(
            kind: .bf16(includeF16Fallback: true),
            geometry: geometry,
            includeM16: true
        ))
        specs.append(contentsOf: QWGemm.requiredBF16DenseSpecs(halCaps: halCaps))
        specs.append(contentsOf: QWGemm.requiredFPQuantMoESpecs(halCaps: halCaps))

        if isQuantizedQWP {
            for aq4 in [false, true] {
                specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_dx_bf16_t4", isAQ4: aq4))
                specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_v4", isAQ4: aq4))
                specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_v4_h16", isAQ4: aq4))
                specs.append(contentsOf: QWHead.requiredBatchedSpecs(
                    kind: .q4g(isIncumbent: !aq4, isAQ4: aq4, bits: 4, group: 32, isSHVQ: false),
                    geometry: geometry,
                    includeM16: true
                ))
            }
            for name in ["qwg_gemv_q4g_f32_v4", "qwg_moe_down_shared_combine_q4g_f32"] {
                specs.append(QWHalPipelineSpec(name: name))
                specs.append(QWHalPipelineSpec(name: name, aqSingleRow: true))
            }
            specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_f32_v4", aqRowBucket: 2))
            specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_f32_v4", aqRowBucket: 4))
            if halCaps.registerBudgetTier != .gpr96Pro {
                specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_f32_v4", aqRowBucket: 8))
            }
            for sc in [false, true] {
                specs.append(QWHalPipelineSpec(name: "qwg_moe_gateup_q4g_f32_r1", hasSoftcap: sc))
                specs.append(QWHalPipelineSpec(name: "qwg_moe_gateup_q4g_f32_r1", aqSingleRow: true, hasSoftcap: sc))
                specs.append(QWHalPipelineSpec(name: "qwg_moe_compact_q4g_gateup_f32", hasSoftcap: sc))
                specs.append(QWHalPipelineSpec(name: "qwg_moe_compact_q4g_gateup_f32", aqSingleRow: true, hasSoftcap: sc))
            }
            specs.append(QWHalPipelineSpec(name: "qwg_moe_compact_q4g_down_f32"))
            specs.append(QWHalPipelineSpec(name: "qwg_moe_compact_q4g_down_f32", aqSingleRow: true))
            if halCaps.supportsSimdgroupMMA {
                specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_gemm_q4g_h16" : "qwg_gemm_q4g_sg"))
                specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_gemm_q4g_h16_swiglu" : "qwg_gemm_q4g_sg_swiglu"))
                specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_gemm_q4g_nax_f32" : "qwg_gemm_q4g_sg_f32"))
                specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_moe_nax_gemm" : "qwg_moe_sg_gemm"))
                specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_moe_nax_split_f32" : "qwg_moe_sg_split_f32"))
            }
            let hasMoESoftcap = geometry.descriptor.inkling2Config.map {
                $0.mlpGateSoftcap > 0 || $0.mlpUpSoftcap > 0
            } ?? true
            if let pack {
                let probed = ActiveQuantProfile.probeContainers(in: pack)
                specs.append(contentsOf: QWGemm.requiredQuantContainerSpecs(
                    halCaps: halCaps,
                    containers: probed.containers,
                    hasGDN: false,
                    hasMoE: true,
                    hasMoESoftcap: hasMoESoftcap,
                    weightBasis: weightBasis
                ))
                for kind in probed.containers where !kind.isIncumbentContainer && kind != .bf16 && kind != .f16 {
                    specs.append(contentsOf: QWHead.requiredBatchedSpecs(
                        kind: .q4g(
                            isIncumbent: false, isAQ4: !kind.isInt8NAX && !kind.isSWAR,
                            bits: kind.bits, group: kind.groupSize, isSHVQ: kind.isSHVQ,
                            isW4A8: kind.isW4A8, isW8A8: kind.isW8A8, isSWAR: kind.isSWAR
                        ),
                        geometry: geometry,
                        includeM16: true,
                        useNAX: useNAX
                    ))
                    if kind.isSHVQ,
                       let name = QWGemmAQ.headArgmaxKernelName(bits: kind.bits, group: kind.groupSize, isSHVQ: true) {
                        specs.append(QWHalPipelineSpec(name: name, aqSingleRow: true))
                    }
                }
            } else {
                for g in [32, 64] {
                    let k: QWWeightView.ContainerKind = .nativeAffine(bits: 4, group: g)
                    if let gu = QWGemm.compactGateUpKernelName(for: k) {
                        specs.append(QWHalPipelineSpec(name: gu, hasSoftcap: hasMoESoftcap))
                        specs.append(QWHalPipelineSpec(name: gu, aqSingleRow: true, hasSoftcap: hasMoESoftcap))
                    }
                    if let dn = QWGemm.compactDownKernelName(for: k) {
                        specs.append(QWHalPipelineSpec(name: dn))
                        specs.append(QWHalPipelineSpec(name: dn, aqSingleRow: true))
                    }
                }
            }
        }
        if hasLSA { specs.append(contentsOf: QWLSAOperator.requiredPipelineSpecs(halCaps: halCaps)) }
        if hasDFlash { specs.append(contentsOf: dflashSpecs) }
        return dedupSpecs(specs)
    }

    public static func planWideResidual(
        geometry: QWModelGeometry,
        halCaps: QWDeviceCaps,
        kvMode: QWKVMode,
        pack: QWQuant.Pack?,
        hasMTP: Bool,
        weightBasis: QWWeightBasis? = nil
    ) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = []
        let kvSfx = switch kvMode { case .f16: "f16"; case .q8: "q8"; case .q4: "q4" }
        let wrNames = [
            "qwg_embed_bf16_f32", "qwg_embed_bf16_row", "qwg_wr_enter_f32", "qwg_wr_read_rmsnorm",
            "qwg_wr_dual_read_rmsnorm", "qwg_wr_write_streams", "qwg_wr_write_read_rmsnorm",
            "qwg_wr_write_dual_read_rmsnorm", "qwg_wr_exit_rmsnorm",
            "qwg_clamped_relu2_fwht32", "qwg_moe_route_sigmoid_bias",
            "qwg_moe_latent_combine_norm_fwht32", "qwg_wr_mtp_fuse_norm_fwht32",
            "qwg_wr_rmsnorm_add_fwht32", "qwg_gdp_conv1d_decode", "qwg_gdp_conv1d_prefill",
            "qwg_gdp_conv1d_state_commit", "qwg_gdp_recurrent_h3_fused",
            "qwg_gdp_recurrent_h3_prefill_vsplit", "qwg_gdp_wy_k1", "qwg_gdp_wy_k2",
            "qwg_gdp_gate_onorm_fwht32",
            "qwg_smqa_kv_write_\(kvSfx)", "qwg_smqa_indexer_q_layernorm_fwht32",
            "qwg_smqa_indexer_knorm_cache", "qwg_smqa_indexer_score", "qwg_smqa_indexer_score_tiled",
            "qwg_smqa_mzf_indexer_knorm_pack", "qwg_smqa_mzf_indexer_score_lm4",
            "qwg_smqa_mzf_topk_part", "qwg_smqa_mzf_topk_merge",
            "qwg_smqa_emeans_stage_macros", "qwg_smqa_emeans_score_coarse",
            "qwg_smqa_emeans_score_cands", "qwg_smqa_emeans_flat_fallback",
            "qwg_emeans_cluster_1024", "qwg_emeans_cluster_1024_wide",
            "qwg_emeans_collect", "qwg_emeans_finalize",
            "qwg_smqa_indexer_select",
            "qwg_smqa_dense_attn_\(kvSfx)", "qwg_smqa_sparse_attn_\(kvSfx)",
            "qwg_smqa_split_combine", "qwg_hf_cast_f32_to_bf16", "qwg_hf_cast_f16_to_bf16",
            "qwg_moe_gather_x", "qwg_moe_group_build_buckets_f32", "qwg_moe_group_pairs_f32",
            "qwg_moe_build_active_buckets", "qwg_moe_compact_mxfp4_down",
            "qwg_moe_compact_mxfp4_down_t1", "qwg_moe_compact_mxfp4_down_relu2",
            "qwg_moe_compact_mxfp4_down_t1_relu2",
        ]
        for name in wrNames { specs.append(QWHalPipelineSpec(name: name)) }
        let useNAX = halCaps.isMetal4TensorCapable
        if useNAX {
            for name in [
                "qwg_smqa_mzf_indexer_score_nax_lm4",
                "qwg_smqa_nax_dense_attn_\(kvSfx)", "qwg_smqa_nax_sparse_attn_\(kvSfx)",
                "qwg_smqa_nax_dense_split_\(kvSfx)", "qwg_smqa_nax_sparse_split_\(kvSfx)",
            ] {
                specs.append(QWHalPipelineSpec(name: name))
            }
        }
        if halCaps.supportsSimdgroupMMA {
            specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_moe_nax_gemm_mxfp4_g32" : "qwg_moe_sg_gemm_mxfp4_g32"))
            specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_moe_nax_gemm_mxfp4_g32_relu2" : "qwg_moe_sg_gemm_mxfp4_g32_relu2"))
        }
        specs.append(contentsOf: QWGemm.requiredBF16DenseSpecs(halCaps: halCaps))
        let containers = pack.map { ActiveQuantProfile.probeContainers(in: $0).containers } ?? []
        var addedHead = false
        for kind in containers where !kind.isIncumbentContainer && kind != .bf16 && kind != .f16 {
            let cross: Bool? = weightBasis.flatMap { (kind.isRotated != $0.rotatesActivations) ? kind.isRotated : nil }
            if kind.isSWAR {
                specs.append(contentsOf: QWGemmSWAR.requiredSpecs(bits: kind.bits, useNAX: useNAX, swigluRotated: cross))
                specs.append(contentsOf: QWHead.requiredStandardSpecs(
                    kind: .q4g(isIncumbent: false, isAQ4: false, bits: kind.bits, group: kind.groupSize, isSHVQ: false, isSWAR: true),
                    geometry: geometry, includeM16: true, includeVariational: false, useNAX: useNAX
                ))
                addedHead = true
                continue
            }
            if kind.isInt8NAX {
                specs.append(contentsOf: QWGemmW4A8.requiredSpecs(
                    group: kind.groupSize, bits: kind.bits, useNAX: useNAX,
                    tile16DirectBias: cross, swigluRotated: cross
                ))
                specs.append(contentsOf: QWHead.requiredStandardSpecs(
                    kind: .q4g(isIncumbent: false, isAQ4: false, bits: kind.bits, group: kind.groupSize, isSHVQ: false, isW4A8: kind.isW4A8, isW8A8: kind.isW8A8),
                    geometry: geometry, includeM16: true, includeVariational: false, useNAX: useNAX
                ))
                addedHead = true
                continue
            }
            let b = kind.bits, g = kind.groupSize, shvq = kind.isSHVQ
            if let k = QWGemmAQ.kernelName(bits: b, group: g, isSHVQ: shvq) {
                specs.append(QWHalPipelineSpec(name: k))
                specs.append(QWHalPipelineSpec(name: k, aqSingleRow: true))
            }
            if halCaps.supportsSimdgroupMMA,
               let naxK = QWGemmAQ.naxF32KernelName(bits: b, group: g, isSHVQ: shvq, useNAX: useNAX) {
                specs.append(QWHalPipelineSpec(name: naxK))
            }
            specs.append(contentsOf: QWHead.requiredStandardSpecs(
                kind: .q4g(isIncumbent: false, isAQ4: true, bits: b, group: g, isSHVQ: shvq),
                geometry: geometry, includeM16: true, includeVariational: false
            ))
            addedHead = true
        }
        if !addedHead {
            specs.append(contentsOf: QWHead.requiredStandardSpecs(
                kind: .bf16(includeF16Fallback: true), geometry: geometry,
                includeM16: true, includeVariational: false
            ))
        }
        _ = hasMTP
        return dedupSpecs(specs)
    }

    public static func planDecision(
        halCaps: QWDeviceCaps,
        hasShortConv: Bool,
        hasAttn: Bool,
        activationKind: QWModelDescriptor.ActivationKind,
        isRotated: Bool,
        containerKinds: Set<QWWeightView.ContainerKind> = [],
        hasVision: Bool = false
    ) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = []
        for name in [
            "qwg_layernorm_f16", "qwg_post_rmsnorm_residual_add_f16", "qwg_rmsnorm_f16",
            "qwg_decision_rmsnorm_residual_f32", "qwg_add_residual_f32",
            "qwg_head_sparse_vocab_rows_bf16", "qwg_decision_marker_gather_f16",
            "qwg_decision_mlp_linear_f32", "qwg_decision_pool_f16", "qwg_decision_pointer_scores_f32",
            "qwg_mtp_embed_bf16", "qwg_embed_aq_f32", "qwg_verify_copy",
            "qwg_cast_f16_to_f32", "qwg_cast_f32_to_f16", "qwg_bf16_to_f16",
            "qwg_silu_mul_f16", "qwg_silu_mul_split_f16", "qwg_rope_zero_tail_f16", "qwg_rope_indexed_f16",
            "qwg_decision_split_rope_qkv_f16",
            "qwg_fwht32_f16", "qwg_add_bias_f16", "qwg_add_f32", "qwg_swiglu_softcap_f16",
            "qwg_gemv_q4g_f32_v4", "qwg_gemm_q4g_f32_bm32",
        ] {
            specs.append(QWHalPipelineSpec(name: name))
            if name == "qwg_gemv_q4g_f32_v4" {
                specs.append(QWHalPipelineSpec(name: name, aqSingleRow: true))
            }
        }
        if hasVision {
            specs.append(contentsOf: QWVisionMetalBackend.requiredPipelineSpecs(halCaps: halCaps))
        }
        if activationKind == .geluTanh {
            specs.append(QWHalPipelineSpec(name: "qwg_vis_gelu_tanh_f16"))
        } else if activationKind == .gelu {
            specs.append(QWHalPipelineSpec(name: "qwg_vis_gelu_erf_f16"))
        }
        if hasShortConv { specs.append(contentsOf: QWShortConv.requiredPipelineSpecs()) }
        if hasAttn { specs.append(contentsOf: QWDecisionTopologyAttn.requiredPipelineSpecs(halCaps: halCaps)) }
        let useNAX = halCaps.isMetal4TensorCapable
        if halCaps.supportsSimdgroupMMA {
            specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_gemm_q4g_h16" : "qwg_gemm_q4g_sg"))
            specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_gemm_q4g_h16_swiglu" : "qwg_gemm_q4g_sg_swiglu"))
            specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_gemm_q4g_nax_f32" : "qwg_gemm_q4g_sg_f32"))
        }
        specs.append(contentsOf: QWGemm.requiredBF16DenseSpecs(halCaps: halCaps))
        specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_dx_h16_t4", isAQ4: !isRotated))
        specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_silu_pair_dx_h16", isAQ4: !isRotated))
        if !containerKinds.isEmpty {
            specs.append(contentsOf: QWGemm.requiredQuantContainerSpecs(
                halCaps: halCaps,
                containers: containerKinds,
                hasGDN: false,
                hasMoE: false
            ))
            specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_v4", isAQ4: !isRotated))
        }
        return dedupSpecs(specs)
    }
}
