// QWRuntimeDoorPlanner.swift — Capability- and container-driven PSO prewarm planning.
import Foundation
import QWAlloc
import QWCore
import QWDecision
import QWGEMM
import QWHAL
import QWKV
import QWMTP
import QWQuant

public enum QWRuntimeDoorPlanner {
    public static func drafterSpecs(
        config: QWDFlashConfig,
        geometry: QWModelGeometry,
        halCaps: QWDeviceCaps,
        drafterContainers: Set<QWWeightView.ContainerKind>,
        drafterRotated: Bool,
        headRotated: Bool
    ) -> [QWHalPipelineSpec] {
        QWDFlashDrafter.requiredPipelineSpecs(
            config: config,
            geometry: geometry,
            halCaps: halCaps,
            drafterContainers: drafterContainers,
            drafterRotated: drafterRotated,
            headRotated: headRotated
        )
    }

    public struct PreparedDFlash: @unchecked Sendable {
        public let specs: [QWHalPipelineSpec]
        public let pack: QWQuant.Pack?
        public let config: QWDFlashConfig?
    }

    public static func prepareDFlash(
        geometry: QWModelGeometry,
        halCaps: QWDeviceCaps,
        packPath: String,
        selectorTopK: Int?,
        headRotated: Bool,
        isEnabled: Bool
    ) -> PreparedDFlash {
        guard isEnabled else {
            return PreparedDFlash(specs: [], pack: nil, config: nil)
        }
        let rawPath = packPath.trimmingCharacters(in: .whitespacesAndNewlines)
        let effective = (rawPath.isEmpty ? QWDFlashConfig.defaultPackPath(for: geometry.descriptor) : rawPath)
            .canonicalFileURL
        guard FileManager.default.fileExists(atPath: effective.path) else {
            return PreparedDFlash(specs: [], pack: nil, config: nil)
        }
        let config = QWDFlashConfig.load(from: effective, topKOverride: selectorTopK, target: geometry.descriptor)
        let root = QWModelRoot(url: effective)
        let isSafeTensors = (root.kind == .safetensorsSingle || root.kind == .safetensorsSharded)
        var openedPack: QWQuant.Pack?
        var containers = Set<QWWeightView.ContainerKind>()
        var drafterRotated = !isSafeTensors
        if !isSafeTensors, let cfgURL = root.configURL, let cfgData = try? Data(contentsOf: cfgURL),
           let dDesc = try? QWDFlashConfig.decodeDrafterDescriptorOrFallback(
               configData: cfgData, packURL: effective, fallback: geometry.descriptor),
           let pack = try? QWQuant.Pack(url: effective, descriptor: dDesc, skipIdentityCheck: true) {
            openedPack = pack
            if let fcEntry = try? pack.entry("fc.weight") {
                drafterRotated = (fcEntry.rawOff == nil) && (fcEntry.hq?.vq != "aq")
            }
            for entry in pack.tensors.values {
                if let kind = ActiveQuantProfile.containerKind(for: entry) {
                    containers.insert(kind)
                }
            }
        }
        let specs = drafterSpecs(
            config: config,
            geometry: geometry,
            halCaps: halCaps,
            drafterContainers: containers,
            drafterRotated: drafterRotated,
            headRotated: headRotated
        )
        return PreparedDFlash(specs: specs, pack: openedPack, config: config)
    }

    public static func planStandard(
        geometry: QWModelGeometry,
        halCaps: QWDeviceCaps,
        kvMode: QWKVMode,
        weightFormat: QWWeightFormat,
        profile: ActiveQuantProfile,
        hasLSA: Bool,
        mtpDrafts: Int,
        hasDSpark: Bool,
        hasEcho: Bool,
        dflashSpecs: [QWHalPipelineSpec],
        swigluClamps: [QWSwiGLUClampSpec],
        gdnNormSigmoid: Bool?,
        gdnGateScale: Float?
    ) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = []
        let hasMLA = geometry.usesAnyMLA
        let isDSA = geometry.usesDecoupledRopeMLA
        let hasIndexer = geometry.mlaHasIndexer
        let mlaOutMode = geometry.mlaConfig?.outputGateMode ?? .none
        let hasMLAGateProj = hasMLA
        let hasMLAVHA = hasMLA && (
            isDSA
                || mlaOutMode != .none
                || geometry.attnOutputGate
                || geometry.mlaConfig?.useVHA == true
                || (geometry.hybridMLAConfig == nil && mlaOutMode == .elementWiseFromHidden)
        )
        let hasHCA = geometry.hcaConfig != nil
        let hasMBSA = geometry.blockSparseGQAConfig != nil
        let hasSinkRel = geometry.attentionSinkRelConfig != nil
        let hasStdAttn = geometry.fullAttentionLayerCount > 0 && !hasMLA && !hasHCA && !hasMBSA && !hasSinkRel
        let hasGDN = geometry.gdnLayerCount > 0
        let hasKDA = geometry.kdaConfig != nil || (hasGDN && geometry.gdnVectorDecay)
        let hasMHC = geometry.mhcConfig != nil
        let hasGatedNorm = geometry.gatedNormConfig != nil
        let hasMoE = geometry.numExperts > 0
        let needsMTP = mtpDrafts > 0
        let kvSuffix = kvMode == .f16 ? "_f16" : (kvMode == .q8 ? "_q8" : "_q4")

        for name in QWKernelInventory.dense {
            if !halCaps.isMetal4TensorCapable && QWNaxKernelRegistry.names.contains(name) { continue }
            guard shouldIncludeStandardKernel(
                name: name,
                geometry: geometry,
                halCaps: halCaps,
                kvSuffix: kvSuffix,
                hasMLA: hasMLA,
                isDSA: isDSA,
                hasIndexer: hasIndexer,
                hasMLAGateProj: hasMLAGateProj,
                hasMLAVHA: hasMLAVHA,
                hasHCA: hasHCA,
                hasMBSA: hasMBSA,
                hasSinkRel: hasSinkRel,
                hasStdAttn: hasStdAttn,
                hasGDN: hasGDN,
                hasKDA: hasKDA,
                hasMHC: hasMHC,
                hasGatedNorm: hasGatedNorm,
                hasMoE: hasMoE,
                hasLSA: hasLSA,
                needsMTP: needsMTP,
                hasDSpark: hasDSpark,
                hasEcho: hasEcho,
                profile: profile,
                weightFormat: weightFormat
            ) else {
                continue
            }

            if hasGDN && gdnSpecializedKernels.contains(name) {
                specs.append(QWHalPipelineSpec(
                    name: name,
                    gdnNormSigmoid: gdnNormSigmoid,
                    gdnGateScale: gdnGateScale
                ))
            } else if case .q4g(_, let isAQ4, _, _, _) = profile.headKind,
                      hasKernelPrefix(name, "head_q4g_") {
                specs.append(QWHalPipelineSpec(name: name, isAQ4: isAQ4))
            } else {
                specs.append(QWHalPipelineSpec(name: name))
                if name == "qwg_head_gemv_q4g_argmax",
                   case .q4g(_, let isAQ4, _, _, _) = profile.headKind, isAQ4 {
                    specs.append(QWHalPipelineSpec(name: name, isAQ4: true))
                }
                if name == "qwg_moe_gateup_q4g_f32_r1"
                    || name == "qwg_moe_gateup_q4g_f32_r1_sc"
                    || name == "qwg_moe_down_shared_combine_q4g_f32" {
                    specs.append(QWHalPipelineSpec(name: name, aqSingleRow: true))
                }
            }

            if !swigluClamps.isEmpty && supportsSwiGLUClamp(name) {
                for clamp in swigluClamps {
                    specs.append(QWHalPipelineSpec(name: name, swigluClamp: clamp))
                    if name == "qwg_moe_gateup_q4g_f32_r1" {
                        specs.append(QWHalPipelineSpec(name: name, swigluClamp: clamp, aqSingleRow: true))
                    }
                }
            }
        }

        // Specialized AQ/SHVQ container doors (including string-interpolated QWGemmAQ names).
        appendQuantContainerSpecs(
            into: &specs,
            halCaps: halCaps,
            containers: profile.containerKinds,
            headKind: profile.headKind,
            hasGDN: hasGDN,
            hasMoE: hasMoE,
            swigluClamps: swigluClamps
        )

        // Specialized AQ4 variants used during batched decode and MTP/head dispatch.
        appendBatchedDecodeSpecs(
            into: &specs,
            geometry: geometry,
            profile: profile,
            hasGDN: hasGDN,
            needsMTP: needsMTP,
            swigluClamps: swigluClamps
        )
        specs.append(contentsOf: dflashSpecs)
        return dedupSpecs(specs)
    }

    private static let gdnSpecializedKernels: Set<String> = [
        "qwg_gdn_recurrent", "qwg_gdn_recurrent_k4",
        "qwg_gdn_recurrent_batch", "qwg_gdn_recurrent_batch_k4",
        "qwg_gdn_recurrent_rows", "qwg_gdn_recurrent_rows_k4", "qwg_gdn_prefill_norm",
    ]

    private static let swigluClampKernels: Set<String> = [
        "qwg_gemm_q4g_h16_swiglu", "qwg_gemm_q4g_sg_swiglu",
        "qwg_gemv_q4g_silu_pair", "qwg_gemv_q4g_silu_pair_h16",
        "qwg_gemv_q4g_silu_pair_dx_h16", "qwg_silu_mul_f16",
        "qwg_silu_mul_f32", "qwg_silu_mul_split_f16",
        "qwg_swiglu_softcap_f16", "qwg_moe_route_decode",
    ]

    internal static func supportsSwiGLUClamp(_ name: String) -> Bool {
        swigluClampKernels.contains(name)
            || (hasKernelPrefix(name, "moe_gateup_") && name.hasSuffix("_r1"))
            || (hasKernelPrefix(name, "moe_compact_") && name.hasSuffix("_gateup_f32"))
            || hasKernelPrefix(name, "moe_nax_swiglu_")
            || hasKernelPrefix(name, "moe_sg_swiglu_")
    }

    private static let qwgPrefix = "qwg" + "_"

    public static func hasKernelPrefix(_ name: String, _ suffix: String) -> Bool {
        name.hasPrefix(qwgPrefix + suffix)
    }

    private static func shouldIncludeStandardKernel(
        name: String,
        geometry: QWModelGeometry,
        halCaps: QWDeviceCaps,
        kvSuffix: String,
        hasMLA: Bool,
        isDSA: Bool,
        hasIndexer: Bool,
        hasMLAGateProj: Bool,
        hasMLAVHA: Bool,
        hasHCA: Bool,
        hasMBSA: Bool,
        hasSinkRel: Bool,
        hasStdAttn: Bool,
        hasGDN: Bool,
        hasKDA: Bool,
        hasMHC: Bool,
        hasGatedNorm: Bool,
        hasMoE: Bool,
        hasLSA: Bool,
        needsMTP: Bool,
        hasDSpark: Bool,
        hasEcho: Bool,
        profile: ActiveQuantProfile,
        weightFormat: QWWeightFormat
    ) -> Bool {
        // Vision / HyperStream / Inkling2 / Decision / Drafter exclusives.
        if hasKernelPrefix(name, "decision_") || hasKernelPrefix(name, "shortconv_")
            || hasKernelPrefix(name, "vis_") || name == "qwg_layernorm_f16"
            || name == "qwg_post_rmsnorm_residual_add_f16" || name == "qwg_head_sparse_vocab_rows_bf16" {
            return false
        }
        if hasKernelPrefix(name, "dflash_") || hasKernelPrefix(name, "dspine_") { return false }
        if hasKernelPrefix(name, "dspark_") { return hasDSpark }
        if hasKernelPrefix(name, "echo_") { return hasEcho }
        if name == "qwg_mtp_argmax_target_checked" { return true }
        if hasKernelPrefix(name, "mtp_") { return needsMTP }
        if hasKernelPrefix(name, "quantize_") || hasKernelPrefix(name, "repack_") {
            return profile.isOnlineQuantized
        }

        // Attention families.
        if hasKernelPrefix(name, "mla_") {
            guard hasMLA else { return false }
            if !profile.hasSub2SHVQ && name.hasSuffix("_sub2") { return false }
            if name == "qwg_mla_head_gate_proj" { return hasMLAGateProj }
            if name == "qwg_mla_vha_gate_rot" {
                _ = hasMLAVHA
                return true
            }
            if name == "qwg_mla_pool_keys" || name == "qwg_mla_gate_weights_proj"
                || name == "qwg_mla_indexer_score_select" || name == "qwg_mla_flashindexer_select_heads"
                || name == "qwg_mla_indexer_score_mma" || name == "qwg_mla_indexer_select" {
                return hasIndexer
            }
            if name.contains("_dsa_") || name == "qwg_mla_q_rope_idx_prep" { return isDSA }
            if name == "qwg_mla_latent_prep" || name.hasPrefix("qwg_mla_sparse_attn") { return !isDSA }
            return true
        }
        if hasKernelPrefix(name, "hca_") {
            guard hasHCA else { return false }
            if !profile.hasSub2SHVQ && name.hasSuffix("_sub2") { return false }
            return true
        }
        if hasKernelPrefix(name, "mbsa_") {
            guard hasMBSA else { return false }
            if name == "qwg_mbsa_index_prep_f16" { return true }
            if name.hasSuffix("_f16") || name.hasSuffix("_q8") || name.hasSuffix("_q4") {
                return name.hasSuffix(kvSuffix)
            }
            return true
        }
        if hasKernelPrefix(name, "attn_decode_sink_rel_") || hasKernelPrefix(name, "attn_prefill_sink_rel_") {
            guard hasSinkRel else { return false }
            if name.hasSuffix("_f16") || name.hasSuffix("_q8") || name.hasSuffix("_q4") {
                return name.hasSuffix(kvSuffix)
            }
            return true
        }
        if name == "qwg_attn_topology_prefill_f16" || hasKernelPrefix(name, "attn_topology_prefill_nax")
            || name == "qwg_attn_headwise_sigmoid_gate_f16" {
            return false
        }
        if hasKernelPrefix(name, "lsa_") || hasKernelPrefix(name, "emeans_") {
            if hasKernelPrefix(name, "emeans_mla_") { return hasMLA && hasIndexer }
            if name == "qwg_emeans_cluster_1024" || name == "qwg_emeans_collect" || name == "qwg_emeans_finalize" {
                return hasLSA || (hasMLA && hasIndexer)
            }
            return hasLSA
        }
        if name == "qwg_kv_paged_write" || name == "qwg_kv_paged_write_general" {
            return true
        }
        if hasKernelPrefix(name, "attn_") {
            guard hasStdAttn else { return false }
            if hasKernelPrefix(name, "attn_prefill_paged_")
                && (name.hasSuffix("_pair") || name.hasSuffix("_hd128") || name.hasSuffix("_q8") || name.hasSuffix("_q4")) {
                if name.contains("_mma_") {
                    let wantHD128 = geometry.headDim <= 128
                    if name.contains("_hd128") != wantHD128 { return false }
                }
                if kvSuffix == "_f16" {
                    return name.hasSuffix("_pair") || name.hasSuffix("_hd128")
                }
                return name.hasSuffix(kvSuffix)
            }
            if name.hasSuffix("_f16") || name.hasSuffix("_q8") || name.hasSuffix("_q4") {
                return name.hasSuffix(kvSuffix)
            }
            return true
        }

        // GDN / KDA / mHC / GatedNorm.
        if hasKernelPrefix(name, "gdn_") { return hasGDN }
        if hasKernelPrefix(name, "kda_") { return hasKDA }
        if hasKernelPrefix(name, "mhc_") { return hasMHC }
        if hasKernelPrefix(name, "gated_") { return hasGatedNorm }

        // Head variants.
        if hasKernelPrefix(name, "head_") {
            switch name {
            case "qwg_head_gemv_split", "qwg_head_combine",
                 "qwg_head_argmax", "qwg_head_argmax_softcap", "qwg_head_argmax_fin",
                 "qwg_multimax_f32", "qwg_head_softcap_f32":
                return true
            case "qwg_head_argmax_batched_fin", "qwg_head_argmax_batched_fin_softcap":
                return true
            case "qwg_head_argmax_fin_variational":
                return false
            default:
                break
            }
            switch profile.headKind {
            case .bf16:
                return hasKernelPrefix(name, "head_bf16_") || hasKernelPrefix(name, "head_f16_")
            case .f16:
                return hasKernelPrefix(name, "head_f16_")
            case .q4g(_, _, let bits, let group, let isSHVQ):
                if hasKernelPrefix(name, "head_bf16_") || hasKernelPrefix(name, "head_f16_") { return false }
                if hasKernelPrefix(name, "head_q4g_") || name == "qwg_head_gemv_q4g_argmax" { return true }
                return matchesAQFormat(name: name, bits: bits, group: group, isSHVQ: isSHVQ)
            }
        }

        // MoE & Quant container pruning.
        if hasKernelPrefix(name, "moe_") || hasKernelPrefix(name, "router_") || name == "qwg_cold_event_bridge" {
            guard hasMoE else { return false }
            if name == "qwg_moe_promote_copy" || name == "qwg_moe_resident_ids" || name == "qwg_cold_event_bridge" {
                return profile.hasColdExperts
            }
            if name.contains("nvfp4") || name.contains("mxfp8") { return profile.hasFPQuant }
            if name.contains("compact_q4g") || name == "qwg_moe_gateup_q4g_f32_r1"
                || name == "qwg_moe_gateup_q4g_f32_r1_sc" || name == "qwg_moe_down_shared_combine_q4g_f32" {
                return profile.hasIncumbentHQ4 || matchesContainerPrefix(name: name, kinds: profile.containerKinds)
            }
            if name.contains("_aq") || name.contains("_shvq") {
                return matchesContainerPrefix(name: name, kinds: profile.containerKinds)
            }
            return true
        }

        if name.contains("nvfp4") || name.contains("mxfp8") { return profile.hasFPQuant }
        if name.contains("_aq") || name.contains("_shvq") {
            return matchesContainerPrefix(name: name, kinds: profile.containerKinds)
        }
        if hasKernelPrefix(name, "gemm_q4g_") || hasKernelPrefix(name, "gemv_q4g_") {
            if needsMTP && (name == "qwg_gemv_q4g_v4" || name == "qwg_gemv_q4g_v4_h16"
                            || name == "qwg_gemv_q4g_silu_pair" || name == "qwg_gemv_q4g_silu_pair_h16") {
                return true
            }
            // Keep resolveCorePipelines' selected format kernels as well as active HQ4/AQ4.
            if profile.hasIncumbentHQ4 || profile.hasAQ4G32 || isCorePipelineKernel(name, format: weightFormat, useNAX: halCaps.isMetal4TensorCapable) {
                return true
            }
            return false
        }
        if hasKernelPrefix(name, "gemv_bf16_") || hasKernelPrefix(name, "gemm_bf16_") {
            return profile.hasFPQuant || profile.headKind == .bf16 || hasMoE
        }
        if name == "qwg_silu_mul_f32" { return hasMoE }
        if name == "qwg_embed_aq_f32" || name == "qwg_embed_bf16_f32" || name == "qwg_f32_gemv"
            || name == "qwg_f32_gemv_bm" || name == "qwg_h32_f32" || name == "qwg_latent_norm_h32_f32"
            || name == "qwg_add_f32" {
            return false
        }
        _ = geometry
        return true
    }
}
