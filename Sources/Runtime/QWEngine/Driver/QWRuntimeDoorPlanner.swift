// QWRuntimeDoorPlanner.swift — Capability- and container-driven PSO prewarm planning.
import Foundation
import QWAlloc
import QWAttn
import QWCore
import QWDecision
import QWGDN
import QWGEMM
import QWHAL
import QWHyperPLE
import QWHead
import QWKV
import QWMTP
import QWNorm
import QWQuant
import QWRope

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
        var effectiveHeadRotated = headRotated
        if !isSafeTensors, let cfgURL = root.configURL, let cfgData = try? Data(contentsOf: cfgURL),
           let dDesc = try? QWDFlashConfig.decodeDrafterDescriptorOrFallback(
               configData: cfgData, packURL: effective, fallback: geometry.descriptor),
           let pack = try? QWQuant.Pack(url: effective, descriptor: dDesc, skipIdentityCheck: true) {
            openedPack = pack
            if let fcEntry = try? pack.entry("fc.weight") {
                drafterRotated = (fcEntry.rawOff == nil) && fcEntry.isRotatedHQ
            }
            if let dhEntry = (try? pack.entry("draft_lm_head.weight")) ?? (try? pack.entry("lm_head.weight")) {
                let dhRotated = (dhEntry.rawOff == nil) && dhEntry.isRotatedHQ
                effectiveHeadRotated = effectiveHeadRotated || dhRotated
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
            headRotated: effectiveHeadRotated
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
        isVariationalMTP: Bool = false,
        hasDSpark: Bool,
        hasDFly: Bool = false,
        hasEcho: Bool,
        dflashSpecs: [QWHalPipelineSpec],
        swigluClamps: [QWSwiGLUClampSpec],
        gdnNormSigmoid: Bool?,
        gdnGateScale: Float?
    ) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = [
            "qwg_bf16_to_f16", "qwg_cast_f16_to_f32", "qwg_cast_f32_to_f16",
            "qwg_fwht32_f16", "qwg_verify_copy", "qwg_zero_pad_attn_f16",
        ].map { QWHalPipelineSpec(name: $0) }

        if profile.isOnlineQuantized {
            specs.append(QWHalPipelineSpec(name: "qwg_quantize_bf16_to_hq4_g32_m5"))
            specs.append(QWHalPipelineSpec(name: "qwg_repack_mlx_affine_to_aq_m5"))
        }

        let hasMLA = geometry.usesAnyMLA
        let isDSA = geometry.usesDecoupledRopeMLA
        let hasIndexer = geometry.mlaHasIndexer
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

        if hasMLA {
            specs.append(contentsOf: QWMLAAttnOperator.requiredPipelineSpecs(
                halCaps: halCaps,
                isDSA: isDSA,
                hasIndexer: hasIndexer,
                hasSub2SHVQ: profile.hasSub2SHVQ
            ))
        }
        if hasHCA {
            specs.append(contentsOf: QWHCAAttnOperator.requiredPipelineSpecs(
                halCaps: halCaps,
                hasSub2SHVQ: profile.hasSub2SHVQ,
                hasLearnedIndexer: geometry.hcaConfig?.hasLearnedIndexer == true,
                effKVMode: geometry.hcaConfig.map { QWHCAAttnOperator.effectiveCompKVMode(hca: $0, requested: kvMode) }
            ))
        }
        if !hasMLA && !hasHCA {
            if hasMBSA {
                specs.append(contentsOf: QWMBSAAttnOperator.requiredPipelineSpecs(halCaps: halCaps, kvMode: kvMode))
            } else if hasSinkRel {
                specs.append(contentsOf: QWAttnSinkRel.requiredPipelineSpecs(halCaps: halCaps, kvMode: kvMode))
            }
        }
        if geometry.engramConfig != nil {
            specs.append(contentsOf: QWEngramRuntime.requiredPipelineSpecs())
        }
        if hasStdAttn {
            specs.append(contentsOf: QWAttnDecode.requiredStandardSpecs(
                geometry: geometry,
                halCaps: halCaps,
                kvMode: kvMode
            ))
        }
        if hasLSA {
            specs.append(contentsOf: QWLSAOperator.requiredPipelineSpecs(halCaps: halCaps))
        }

        specs.append(contentsOf: QWKVCache.requiredPipelineSpecs())
        specs.append(contentsOf: QWRopeApply.requiredPipelineSpecs())
        specs.append(contentsOf: QWNorm.requiredStandardSpecs(
            hasGatedNorm: hasGatedNorm,
            hasMoE: hasMoE,
            swigluClamps: swigluClamps
        ))
        if hasGDN {
            specs.append(contentsOf: QWGDNDecode.requiredPipelineSpecs(
                hasKDA: hasKDA,
                gdnNormSigmoid: gdnNormSigmoid,
                gdnGateScale: gdnGateScale
            ))
        }
        if geometry.shortConvLayerCount > 0 {
            specs.append(contentsOf: QWShortConv.requiredPipelineSpecs())
        }
        if geometry.hasSeparateHeadWiseAttnGate {
            specs.append(QWHalPipelineSpec(name: "qwg_attn_headwise_sigmoid_gate_f16"))
        }
        if geometry.useSandwichNorm && !hasGatedNorm {
            specs.append(QWHalPipelineSpec(name: "qwg_post_rmsnorm_residual_add_f16"))
            specs.append(QWHalPipelineSpec(name: "qwg_post_rmsnorm_sandwich_residual_f16"))
            specs.append(QWHalPipelineSpec(name: "qwg_post_rmsnorm_sandwich_residual_a8_f16"))
        }
        if geometry.useUnitEmbedNorm {
            specs.append(QWHalPipelineSpec(name: "qwg_rmsnorm_unit_f16"))
        }
        if hasMHC {
            specs.append(contentsOf: QWMHCSplitRouter.requiredPipelineSpecs())
        }

        let needsBF16Dense = profile.hasFPQuant || profile.headKind == .bf16 || hasMoE
        specs.append(contentsOf: QWGemm.requiredStandardSpecs(
            halCaps: halCaps,
            weightFormat: weightFormat,
            containers: profile.containerKinds,
            hasIncumbentHQ4: profile.hasIncumbentHQ4,
            hasAQ4G32: profile.hasAQ4G32,
            hasFPQuant: profile.hasFPQuant,
            hasMoE: hasMoE,
            hasColdExperts: profile.hasColdExperts,
            hasGDN: hasGDN,
            needsMTP: needsMTP,
            needsBF16Dense: needsBF16Dense,
            swigluClamps: swigluClamps
        ))

        specs.append(contentsOf: QWHead.requiredStandardSpecs(
            kind: profile.headKind.headPipelineKind(includeBF16F16Fallback: true),
            geometry: geometry,
            includeM16: needsMTP,
            includeVariational: needsMTP && isVariationalMTP,
            useNAX: halCaps.isMetal4TensorCapable
        ))

        specs.append(contentsOf: QWMTPDraftEncoder.requiredPipelineSpecs(needsMTP: needsMTP))
        if hasDSpark { specs.append(contentsOf: QWDSparkDrafter.requiredPipelineSpecs(halCaps: halCaps)) }
        if hasDFly { specs.append(contentsOf: QWDFlyDrafter.requiredPipelineSpecs(kvMode: kvMode)) }
        if hasEcho { specs.append(contentsOf: QWEchoDraftEncoder.requiredPipelineSpecs()) }

        let includeBatchMLP = needsMTP || (geometry.hcaConfig == nil && geometry.blockSparseGQAConfig == nil)
        let includeAQ4 = profile.hasAQ4G32 || (profile.containerKinds.isEmpty && !profile.hasFPQuant)
        specs.append(contentsOf: QWMTPBatchedMLP.requiredPipelineSpecs(
            hasGDN: hasGDN,
            includeBatchMLP: includeBatchMLP,
            includeAQ4: includeAQ4,
            swigluClamps: swigluClamps
        ))

        specs.append(contentsOf: dflashSpecs)
        if !halCaps.isMetal4TensorCapable {
            specs.removeAll { QWNaxKernelRegistry.names.contains($0.name) }
        }
        return dedupSpecs(specs)
    }

    private static let qwgPrefix = "qwg" + "_"

    public static func hasKernelPrefix(_ name: String, _ suffix: String) -> Bool {
        name.hasPrefix(qwgPrefix + suffix)
    }
}
