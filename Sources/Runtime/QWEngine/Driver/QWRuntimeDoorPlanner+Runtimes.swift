// QWRuntimeDoorPlanner+Runtimes.swift — HyperStream, Inkling2, and Decision PSO prewarm plans.
import Foundation
import QWAlloc
import QWCore
import QWDecision
import QWGEMM
import QWHAL
import QWKV
import QWMTP
import QWQuant

extension QWRuntimeDoorPlanner {
    public static func planHyperStream(
        geometry: QWModelGeometry,
        halCaps: QWDeviceCaps,
        kvModeSuffix: String,
        pack: QWQuant.Pack?,
        containerKinds: Set<QWWeightView.ContainerKind>? = nil,
        hasDFlash: Bool,
        hasMTP: Bool,
        hasQSACluster: Bool,
        dflashSpecs: [QWHalPipelineSpec]
    ) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = []
        let containers = containerKinds ?? (pack.map { ActiveQuantProfile.probeContainers(in: $0).containers } ?? [])
        let hasAQ4G64 = containers.contains { !$0.isIncumbentContainer && !$0.isSHVQ && $0.bits == 4 && $0.groupSize == 64 }
        let hasAQ8G32 = containers.contains { !$0.isSHVQ && $0.bits == 8 && $0.groupSize == 32 }

        for name in QWKernelInventory.hyper_only {
            if !halCaps.isMetal4TensorCapable && QWNaxKernelRegistry.names.contains(name) { continue }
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
        }

        for name in [
            "qwg_h32_f32", "qwg_latent_norm_h32_f32", "qwg_silu_mul_f32", "qwg_silu_mul_split_f16",
            "qwg_add_f32", "qwg_f32_gemv", "qwg_f32_gemv_bm", "qwg_embed_aq_f32", "qwg_embed_bf16_f32",
            "qwg_bf16_to_f16", "qwg_cast_f16_to_f32", "qwg_cast_f32_to_f16", "qwg_fwht32_f16",
            "qwg_gdn_conv_prep_f32", "qwg_gdn_conv_prep_seq_f32", "qwg_gdn_recurrent_f32",
            "qwg_gdn_recurrent_rows_f32", "qwg_gdn_recurrent_seq_f32", "qwg_gdn_norm_sigmoid_f32",
            "qwg_gdn_conv", "qwg_gdn_conv_headnorm_t1", "qwg_gdn_conv_headnorm_rows",
            "qwg_gdn_conv_headnorm", "qwg_gdn_conv_rotate",
            "qwg_gdn_recurrent", "qwg_gdn_recurrent_k4", "qwg_gdn_recurrent_rows", "qwg_gdn_recurrent_rows_k4", "qwg_gdn_rollback_rows",
            "qwg_head_argmax_fin", "qwg_head_argmax_fin_variational", "qwg_mtp_argmax_target_checked", "qwg_verify_copy",
            "qwg_spec_collect_trunc", "qwg_spec_sample_trunc", "qwg_spec_stats",
            "qwg_spec_stats_fin", "qwg_spec_verify_lc_resolve",
            "qwg_gemm_q4g_f32_bm", "qwg_gemm_q4g_f32_bm32", "qwg_gemm_q4g_nax_f32", "qwg_gemm_q4g_sg_f32",
            "qwg_gemv_q4g_f32_v4", "qwg_gemv_q4g_f32_v4_am", "qwg_gemv_q4g_f32_v4_am2",
            "qwg_moe_group_build_buckets_f32", "qwg_moe_group_pairs_f32",
            "qwg_moe_down_reduce_combine_f32", "qwg_moe_down_reduce_combine_f32_nofma",
            "qwg_moe_down_shared_combine_q4g_f32", "qwg_moe_gateup_q4g_f32_r1",
            "qwg_moe_nax_gemm", "qwg_moe_nax_split_f32", "qwg_moe_sg_gemm", "qwg_moe_sg_split_f32",
            "qwg_moe_span_ids", "qwg_moe_route", "qwg_moe_route_decode",
            "qwg_router_gemm", "qwg_router_nax", "qwg_router_nax_f32",
        ] {
            if !halCaps.isMetal4TensorCapable && QWNaxKernelRegistry.names.contains(name) { continue }
            specs.append(QWHalPipelineSpec(name: name))
            if name == "qwg_moe_down_shared_combine_q4g_f32" || name == "qwg_moe_gateup_q4g_f32_r1"
                || name == "qwg_gemv_q4g_f32_v4" || name == "qwg_gemv_q4g_f32_v4_am" {
                specs.append(QWHalPipelineSpec(name: name, aqSingleRow: true))
            }
        }
        let swigluClamps = geometry.swigluClampConfig?.distinctSpecs() ?? []
        for clamp in swigluClamps {
            specs.append(QWHalPipelineSpec(name: "qwg_moe_route_decode", swigluClamp: clamp))
        }
        if hasQSACluster {
            specs.append(contentsOf: [
                QWHalPipelineSpec(name: "qwg_emeans_cluster_1024"),
                QWHalPipelineSpec(name: "qwg_emeans_collect"),
                QWHalPipelineSpec(name: "qwg_emeans_finalize"),
            ])
        }
        if hasMTP {
            specs.append(QWHalPipelineSpec(name: "qwg_gdn_replay_state"))
        }
        if !containers.isEmpty {
            appendQuantContainerSpecs(
                into: &specs,
                halCaps: halCaps,
                containers: containers,
                headKind: nil,
                hasGDN: true,
                hasMoE: true,
                hasHyperConnections: true,
                swigluClamps: swigluClamps
            )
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
        dflashSpecs: [QWHalPipelineSpec]
    ) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = []
        for name in QWKernelInventory.inkling2_only {
            if !halCaps.isMetal4TensorCapable && QWNaxKernelRegistry.names.contains(name) { continue }
            if (halCaps.isMetal4TensorCapable || !halCaps.supportsSimdgroupMMA)
                && (name == "qwg_ink2_ctrl_down_sg_batch" || name == "qwg_ink2_ctrl_fg_blend_sg_batch") { continue }
            if Self.hasKernelPrefix(name, "ink2_dspark_") && !hasDSpark { continue }
            specs.append(QWHalPipelineSpec(name: name))
        }
        let modeSuffix = kvMode.rawSuffix
        let kvSuffix = "_\(modeSuffix)"
        let useNAX = halCaps.isMetal4TensorCapable
        for name in [
            "qwg_attn_decode_sink_rel_combine",
            "qwg_attn_decode_sink_rel_gqa_f16", "qwg_attn_decode_sink_rel_gqa_q8", "qwg_attn_decode_sink_rel_gqa_q4",
            "qwg_attn_decode_sink_rel_gqa_batch_f16", "qwg_attn_decode_sink_rel_gqa_batch_q8", "qwg_attn_decode_sink_rel_gqa_batch_q4",
            "qwg_attn_decode_sink_rel_gqa_batch4_f16", "qwg_attn_decode_sink_rel_gqa_batch4_q8", "qwg_attn_decode_sink_rel_gqa_batch4_q4",
            "qwg_attn_decode_sink_rel_gqa_batch8_f16", "qwg_attn_decode_sink_rel_gqa_batch8_q8", "qwg_attn_decode_sink_rel_gqa_batch8_q4",
            "qwg_attn_decode_sink_rel_sparse_gqa_f16", "qwg_attn_decode_sink_rel_sparse_gqa_q8", "qwg_attn_decode_sink_rel_sparse_gqa_q4",
            "qwg_bf16_to_f16", "qwg_cast_f16_to_f32", "qwg_cast_f32_to_f16", "qwg_fwht32_f16",
            "qwg_spec_collect_trunc", "qwg_spec_sample_trunc", "qwg_spec_stats",
            "qwg_spec_stats_fin", "qwg_spec_verify_lc_resolve", "qwg_verify_copy",
            "qwg_head_argmax_fin", "qwg_multimax_f32", "qwg_head_softcap_f32",
            "qwg_head_argmax", "qwg_head_argmax_softcap", "qwg_mtp_argmax_target_checked",
            "qwg_head_argmax_batched_fin", "qwg_head_argmax_batched_fin_softcap",
            "qwg_rmsnorm", "qwg_silu_mul_f16", "qwg_add_bias_f16",
            "qwg_moe_router_bf16_f32",
        ] {
            if !halCaps.isMetal4TensorCapable && QWNaxKernelRegistry.names.contains(name) { continue }
            if Self.hasKernelPrefix(name, "attn_decode_sink_rel_") && name != "qwg_attn_decode_sink_rel_combine"
                && !name.hasSuffix(kvSuffix) {
                continue
            }
            specs.append(QWHalPipelineSpec(name: name))
        }
        if halCaps.supportsSimdgroupMMA || useNAX {
            specs.append(QWHalPipelineSpec(name: "qwg_attn_prefill_sink_rel_\(useNAX ? "nax" : "mma")_\(modeSuffix)"))
            specs.append(QWHalPipelineSpec(name: "qwg_attn_prefill_sink_rel_sparse_\(useNAX ? "nax" : "mma")_\(modeSuffix)"))
        }
        for m in 1...8 { specs.append(QWHalPipelineSpec(name: "qwg_head_bf16_argmax_m\(m)")) }
        specs.append(QWHalPipelineSpec(name: "qwg_head_bf16_argmax_m16"))
        for m in 1...8 { specs.append(QWHalPipelineSpec(name: "qwg_head_bf16_m\(m)")) }
        specs.append(QWHalPipelineSpec(name: "qwg_head_bf16_m16"))
        for m in 1...8 { specs.append(QWHalPipelineSpec(name: "qwg_head_f16_argmax_m\(m)")) }
        specs.append(QWHalPipelineSpec(name: "qwg_head_f16_argmax_m16"))
        for m in 2...8 { specs.append(QWHalPipelineSpec(name: "qwg_head_f16_m\(m)")) }

        for name in [
            "qwg_moe_group_build_buckets_f32", "qwg_moe_build_active_buckets",
            "qwg_moe_compact_nvfp4_gate_up_swiglu", "qwg_moe_compact_nvfp4_gate_up_swiglu_t1",
            "qwg_moe_compact_nvfp4_down", "qwg_moe_compact_nvfp4_down_t1",
            "qwg_moe_compact_mxfp8_gate_up_swiglu", "qwg_moe_compact_mxfp8_gate_up_swiglu_t1",
            "qwg_moe_compact_mxfp8_down", "qwg_moe_compact_mxfp8_down_t1",
            "qwg_swiglu_softcap_f16", "qwg_moe_down_reduce_combine_bf16",
            "qwg_moe_gather_x", "qwg_moe_down_reduce_combine_f32", "qwg_moe_down_reduce_combine_f32_nofma",
            "qwg_moe_group_pairs_f32",
        ] {
            specs.append(QWHalPipelineSpec(name: name))
        }
        for m in 1...8 { specs.append(QWHalPipelineSpec(name: "qwg_gemv_bf16_rows2_m\(m)")) }
        for m in 1...4 { specs.append(QWHalPipelineSpec(name: "qwg_gemv_bf16_rows4_m\(m)")) }
        if halCaps.supportsSimdgroupMMA {
            specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_gemm_bf16_nax_bm32" : "qwg_gemm_bf16_sg_bm32"))
            specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_gemm_bf16_nax_bm64" : "qwg_gemm_bf16_sg_bm64"))
            specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_moe_nax_gemm_nvfp4_g16" : "qwg_moe_sg_gemm_nvfp4_g16"))
            specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_moe_nax_gemm_nvfp4_g16_swiglu" : "qwg_moe_sg_gemm_nvfp4_g16_swiglu"))
            specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_moe_nax_gemm_mxfp8_g32" : "qwg_moe_sg_gemm_mxfp8_g32"))
            specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_moe_nax_gemm_mxfp8_g32_swiglu" : "qwg_moe_sg_gemm_mxfp8_g32_swiglu"))
        }
        if isQuantizedQWP {
            for aq4 in [false, true] {
                specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_dx_bf16_t4", isAQ4: aq4))
                specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_v4", isAQ4: aq4))
                specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_v4_h16", isAQ4: aq4))
            }
            for name in [
                "qwg_gemv_q4g_f32_v4",
                "qwg_moe_gateup_q4g_f32_r1", "qwg_moe_gateup_q4g_f32_r1_sc",
                "qwg_moe_down_shared_combine_q4g_f32",
            ] {
                specs.append(QWHalPipelineSpec(name: name))
                specs.append(QWHalPipelineSpec(name: name, aqSingleRow: true))
            }
            if halCaps.supportsSimdgroupMMA {
                specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_gemm_q4g_h16" : "qwg_gemm_q4g_sg"))
                specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_gemm_q4g_h16_swiglu" : "qwg_gemm_q4g_sg_swiglu"))
                specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_gemm_q4g_nax_f32" : "qwg_gemm_q4g_sg_f32"))
                specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_moe_nax_gemm" : "qwg_moe_sg_gemm"))
                specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_moe_nax_split_f32" : "qwg_moe_sg_split_f32"))
            }
            for aq4 in [false, true] {
                for m in 1...8 { specs.append(QWHalPipelineSpec(name: "qwg_head_q4g_argmax_m\(m)", isAQ4: aq4)) }
                specs.append(QWHalPipelineSpec(name: "qwg_head_q4g_argmax_m16", isAQ4: aq4))
                for m in 2...8 { specs.append(QWHalPipelineSpec(name: "qwg_head_q4g_m\(m)", isAQ4: aq4)) }
                for m in 4...8 { specs.append(QWHalPipelineSpec(name: "qwg_head_q4g_rp_m\(m)", isAQ4: aq4)) }
            }
            if let pack {
                let probed = ActiveQuantProfile.probeContainers(in: pack)
                appendQuantContainerSpecs(
                    into: &specs, halCaps: halCaps, containers: probed.containers,
                    headKind: nil, hasGDN: false, hasMoE: true, swigluClamps: []
                )
                for kind in probed.containers where kind.isSHVQ {
                    if let name = QWGemmAQ.headArgmaxKernelName(bits: kind.bits, group: kind.groupSize, isSHVQ: true) {
                        specs.append(QWHalPipelineSpec(name: name, aqSingleRow: true))
                    }
                }
            } else {
                for g in [32, 64] {
                    let k: QWWeightView.ContainerKind = .nativeAffine(bits: 4, group: g)
                    if let gu = QWGemm.compactGateUpKernelName(for: k, hasSoftcap: false) {
                        specs.append(QWHalPipelineSpec(name: gu))
                        specs.append(QWHalPipelineSpec(name: gu, aqSingleRow: true))
                    }
                    if let guSc = QWGemm.compactGateUpKernelName(for: k, hasSoftcap: true) {
                        specs.append(QWHalPipelineSpec(name: guSc))
                        specs.append(QWHalPipelineSpec(name: guSc, aqSingleRow: true))
                    }
                    if let dn = QWGemm.compactDownKernelName(for: k) {
                        specs.append(QWHalPipelineSpec(name: dn))
                        specs.append(QWHalPipelineSpec(name: dn, aqSingleRow: true))
                    }
                }
            }
        }
        if hasLSA {
            for name in QWKernelInventory.dense where Self.hasKernelPrefix(name, "lsa_") || Self.hasKernelPrefix(name, "emeans_") {
                specs.append(QWHalPipelineSpec(name: name))
            }
        }
        if hasDFlash { specs.append(contentsOf: dflashSpecs) }
        _ = geometry
        return dedupSpecs(specs)
    }

    public static func planDecision(
        halCaps: QWDeviceCaps,
        hasShortConv: Bool,
        hasAttn: Bool,
        activationKind: QWModelDescriptor.ActivationKind,
        isRotated: Bool,
        containerKinds: Set<QWWeightView.ContainerKind> = []
    ) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = []
        for name in [
            "qwg_layernorm_f16", "qwg_post_rmsnorm_residual_add_f16", "qwg_rmsnorm_f16",
            "qwg_head_sparse_vocab_rows_bf16", "qwg_decision_marker_gather_f16",
            "qwg_decision_mlp_linear_f32", "qwg_decision_pool_f16", "qwg_decision_pointer_scores_f32",
            "qwg_cast_f16_to_f32", "qwg_cast_f32_to_f16", "qwg_bf16_to_f16",
            "qwg_silu_mul_f16", "qwg_silu_mul_split_f16", "qwg_rope_zero_tail_f16",
            "qwg_fwht32_f16", "qwg_add_bias_f16", "qwg_add_f32", "qwg_swiglu_softcap_f16",
            "qwg_gemv_q4g_f32_v4", "qwg_gemm_q4g_f32_bm32",
        ] {
            specs.append(QWHalPipelineSpec(name: name))
            if name == "qwg_gemv_q4g_f32_v4" {
                specs.append(QWHalPipelineSpec(name: name, aqSingleRow: true))
            }
        }
        if activationKind == .geluTanh {
            specs.append(QWHalPipelineSpec(name: "qwg_vis_gelu_tanh_f16"))
        } else if activationKind == .gelu {
            specs.append(QWHalPipelineSpec(name: "qwg_vis_gelu_erf_f16"))
        }
        if hasShortConv {
            specs.append(QWHalPipelineSpec(name: "qwg_shortconv_causal_f16"))
            specs.append(QWHalPipelineSpec(name: "qwg_shortconv_centered_f16"))
            specs.append(QWHalPipelineSpec(name: "qwg_shortconv_gated_causal_f16"))
        }
        if hasAttn {
            specs.append(QWHalPipelineSpec(name: "qwg_attn_topology_prefill_f16"))
            specs.append(QWHalPipelineSpec(name: "qwg_attn_headwise_sigmoid_gate_f16"))
            if halCaps.isMetal4TensorCapable {
                specs.append(QWHalPipelineSpec(name: "qwg_attn_topology_prefill_nax_d64"))
                specs.append(QWHalPipelineSpec(name: "qwg_attn_topology_prefill_nax_d128"))
            }
        }
        let useNAX = halCaps.isMetal4TensorCapable
        if halCaps.supportsSimdgroupMMA {
            specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_gemm_bf16_nax_bm32" : "qwg_gemm_bf16_sg_bm32"))
            specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_gemm_bf16_nax_bm64" : "qwg_gemm_bf16_sg_bm64"))
            specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_gemm_q4g_h16" : "qwg_gemm_q4g_sg"))
            specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_gemm_q4g_h16_swiglu" : "qwg_gemm_q4g_sg_swiglu"))
            specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_gemm_q4g_nax_f32" : "qwg_gemm_q4g_sg_f32"))
        }
        for m in 1...8 { specs.append(QWHalPipelineSpec(name: "qwg_gemv_bf16_rows2_m\(m)")) }
        for m in 1...4 { specs.append(QWHalPipelineSpec(name: "qwg_gemv_bf16_rows4_m\(m)")) }
        specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_dx_h16_t4", isAQ4: !isRotated))
        specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_silu_pair_dx_h16", isAQ4: !isRotated))
        if !containerKinds.isEmpty {
            appendQuantContainerSpecs(
                into: &specs, halCaps: halCaps, containers: containerKinds,
                headKind: nil, hasGDN: false, hasMoE: false, swigluClamps: []
            )
            specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_v4", isAQ4: !isRotated))
        }
        return dedupSpecs(specs)
    }
}
