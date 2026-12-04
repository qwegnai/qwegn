// QWRuntimeDoorPlanner+Quant.swift — Active quantization profile probing and container/batch door specs.
import Foundation
import QWAlloc
import QWCore
import QWGEMM
import QWHAL
import QWHead
import QWKV
import QWLoad
import QWMTP
import QWQuant

extension QWRuntimeDoorPlanner {
    public struct ActiveQuantProfile: Sendable, Equatable {
        public enum HeadKind: Sendable, Equatable {
            case f16
            case bf16
            case q4g(isIncumbent: Bool, isAQ4: Bool, bits: Int, group: Int, isSHVQ: Bool)
        }

        public let containerKinds: Set<QWWeightView.ContainerKind>
        public let headKind: HeadKind
        public let hasFPQuant: Bool
        public let hasSub2SHVQ: Bool
        public let hasDenseLayers: Bool
        public let hasMoELayers: Bool
        public let hasSharedExpert: Bool
        public let hasColdExperts: Bool
        public let isOnlineQuantized: Bool

        public var hasIncumbentHQ4: Bool {
            containerKinds.contains(.incumbentHQ4G32)
        }

        public var hasAQ4G32: Bool {
            containerKinds.contains { kind in
                switch kind {
                case .nativeAffine(4, 32), .rotatedHQ(4, 32):
                    return true
                case .incumbentHQ4G32, .nativeAffine, .rotatedHQ, .shvq:
                    return false
                }
            }
        }

        public static func probeContainers(
            in pack: QWQuant.Pack
        ) -> (containers: Set<QWWeightView.ContainerKind>, usesRotated: Bool, hasSub2: Bool) {
            var kinds = Set<QWWeightView.ContainerKind>()
            var usesRotated = false
            var hasSub2 = false
            for entry in pack.tensors.values {
                if PlaneLayout.resolve(entry) == .hq4, entry.hq?.vq != "aq" {
                    usesRotated = true
                }
                if let kind = containerKind(for: entry) {
                    kinds.insert(kind)
                    if kind.isSHVQ && (kind.bits == 1 || kind.bits == 15) {
                        hasSub2 = true
                    }
                }
            }
            return (kinds, usesRotated, hasSub2)
        }

        public static func from(
            pack: QWQuant.Pack?,
            geometry: QWModelGeometry,
            weightFormat: QWWeightFormat,
            hasColdExperts: Bool
        ) -> ActiveQuantProfile {
            var kinds = Set<QWWeightView.ContainerKind>()
            var headKind: HeadKind?
            var hasFP = false
            var hasSub2 = false
            var hasDense = false
            var hasMoE = false
            var hasShared = false

            if case .nativeMixedFP(_, let nv, let mx) = weightFormat, nv > 0 || mx > 0 {
                hasFP = true
            }

            if let pack {
                for (name, entry) in pack.tensors {
                    if name.contains("experts") { hasMoE = true }
                    if name.contains("shared_expert") { hasShared = true }
                    if name.contains("gate_proj") || name.contains("up_proj") || name.contains("down_proj") {
                        if !name.contains("experts") { hasDense = true }
                    }
                    let kindTag = entry.kind?.lowercased()
                    if kindTag == "nvfp4" || kindTag == "mxfp8" { hasFP = true }

                    if let kind = containerKind(for: entry) {
                        kinds.insert(kind)
                        if kind.isSHVQ && (kind.bits == 1 || kind.bits == 15) {
                            hasSub2 = true
                        }
                        if isLMHeadTensor(name) {
                            let isInc = kind.isIncumbentContainer
                            headKind = .q4g(
                                isIncumbent: isInc,
                                isAQ4: !isInc,
                                bits: kind.bits,
                                group: kind.groupSize,
                                isSHVQ: kind.isSHVQ
                            )
                        }
                    } else if isLMHeadTensor(name) {
                        if kindTag == "f16" {
                            headKind = .f16
                        } else if entry.hq8Off != nil {
                            headKind = .q4g(isIncumbent: false, isAQ4: true, bits: 8, group: 32, isSHVQ: false)
                        } else {
                            headKind = .bf16
                        }
                    }
                }
                if headKind == nil, geometry.descriptor.tieWordEmbeddings {
                    headKind = .bf16
                }
            } else {
                addContainers(from: weightFormat, into: &kinds)
                if geometry.numExperts > 0 { hasMoE = true }
                if geometry.sharedExpertIntermediate > 0 { hasShared = true }
                if geometry.intermediate > 0 || geometry.firstKDenseReplace > 0 { hasDense = true }
                hasSub2 = kinds.contains { $0.isSHVQ && ($0.bits == 1 || $0.bits == 15) }
            }

            let fallbackHead: HeadKind = {
                if case .nativeMixedFP = weightFormat { return .bf16 }
                let inc = (weightFormat == .hq4G32)
                let (bits, grp, shvq) = primaryQuantShape(from: weightFormat)
                return .q4g(isIncumbent: inc, isAQ4: !inc, bits: bits, group: grp, isSHVQ: shvq)
            }()

            if geometry.numExperts > 0 { hasMoE = true }
            if geometry.sharedExpertIntermediate > 0 { hasShared = true }
            if geometry.intermediate > 0 { hasDense = true }

            return ActiveQuantProfile(
                containerKinds: kinds,
                headKind: headKind ?? fallbackHead,
                hasFPQuant: hasFP,
                hasSub2SHVQ: hasSub2,
                hasDenseLayers: hasDense,
                hasMoELayers: hasMoE,
                hasSharedExpert: hasShared,
                hasColdExperts: hasColdExperts,
                isOnlineQuantized: pack == nil
            )
        }

        private static func isLMHeadTensor(_ name: String) -> Bool {
            name == "lm_head.weight"
                || name == "model.lm_head.weight"
                || name == "language_model.lm_head.weight"
                || name == "model.language_model.lm_head.weight"
        }

        internal static func containerKind(for entry: QWQTensorEntry) -> QWWeightView.ContainerKind? {
            if entry.hq4Off != nil {
                let bits = entry.hqBits
                let group = entry.hqGroup
                if entry.isSHVQ { return .shvq(bits: bits, group: group) }
                if entry.isIncumbentHQ4 { return .incumbentHQ4G32 }
                if entry.hq?.vq == "aq" { return .nativeAffine(bits: bits, group: group) }
                return .rotatedHQ(bits: bits, group: group)
            }
            if entry.hq8Quantized {
                return .rotatedHQ(bits: 8, group: 32)
            }
            return nil
        }

        private static func primaryQuantShape(from format: QWWeightFormat) -> (Int, Int, Bool) {
            switch format {
            case .hq4G32:
                return (4, 32, false)
            case .hqBlock(let bits, let group, _, _, _, _, _, _, _, let denseSHVQ, _, _):
                return (bits, group, denseSHVQ)
            case .nativeAffine(let bits, let group):
                return (bits, group, false)
            case .nativeMixedFP:
                return (16, 32, false)
            }
        }

        private static func addContainers(
            from format: QWWeightFormat,
            into set: inout Set<QWWeightView.ContainerKind>
        ) {
            switch format {
            case .hq4G32:
                set.insert(.incumbentHQ4G32)
            case .hqBlock(let bits, let group, let eBits, let eGroup, let dInc, let eInc,
                          let edBits, let edGroup, let edInc, let dShvq, let eShvq, let edShvq):
                let denseKind: QWWeightView.ContainerKind = dShvq
                    ? .shvq(bits: bits, group: group)
                    : (dInc ? .incumbentHQ4G32 : .rotatedHQ(bits: bits, group: group))
                set.insert(denseKind)
                if let eb = eBits, let eg = eGroup {
                    let k: QWWeightView.ContainerKind = eShvq
                        ? .shvq(bits: eb, group: eg)
                        : (eInc ? .incumbentHQ4G32 : .rotatedHQ(bits: eb, group: eg))
                    set.insert(k)
                }
                if let edb = edBits, let edg = edGroup {
                    let k: QWWeightView.ContainerKind = (edShvq ?? eShvq)
                        ? .shvq(bits: edb, group: edg)
                        : ((edInc ?? eInc) ? .incumbentHQ4G32 : .rotatedHQ(bits: edb, group: edg))
                    set.insert(k)
                }
            case .nativeAffine(let bits, let group):
                set.insert(.nativeAffine(bits: bits, group: group))
            case .nativeMixedFP:
                break
            }
        }
    }

    internal static func appendQuantContainerSpecs(
        into specs: inout [QWHalPipelineSpec],
        halCaps: QWDeviceCaps,
        containers: Set<QWWeightView.ContainerKind>,
        headKind: ActiveQuantProfile.HeadKind?,
        hasGDN: Bool,
        hasMoE: Bool,
        hasHyperConnections: Bool = false,
        swigluClamps: [QWSwiGLUClampSpec]
    ) {
        let useNAX = halCaps.isMetal4TensorCapable
        let canSG = halCaps.supportsSimdgroupMMA
        func append(_ name: String?, clamped: Bool = false, singleRowAlso: Bool = false) {
            guard let name else { return }
            if !useNAX && QWNaxKernelRegistry.names.contains(name) { return }
            specs.append(QWHalPipelineSpec(name: name))
            if singleRowAlso {
                specs.append(QWHalPipelineSpec(name: name, aqSingleRow: true))
            }
            if clamped {
                for clamp in swigluClamps {
                    specs.append(QWHalPipelineSpec(name: name, swigluClamp: clamp))
                    if singleRowAlso {
                        specs.append(QWHalPipelineSpec(name: name, swigluClamp: clamp, aqSingleRow: true))
                    }
                }
            }
        }
        for kind in containers where !kind.isIncumbentContainer {
            let bits = kind.bits
            let group = kind.groupSize
            let shvq = kind.isSHVQ
            append(QWGemmAQ.kernelName(bits: bits, group: group, isSHVQ: shvq), singleRowAlso: true)
            append(QWGemmAQ.decodeKernelName(bits: bits, group: group, isSHVQ: shvq), singleRowAlso: true)
            append(QWGemmAQ.decodeM4KernelName(bits: bits, group: group, isSHVQ: shvq))
            append(QWGemmAQ.siluPairKernelName(bits: bits, group: group, isSHVQ: shvq), clamped: true, singleRowAlso: true)
            append(QWGemmAQ.f32V4KernelName(bits: bits, group: group, isSHVQ: shvq), singleRowAlso: true)
            append(QWGemmAQ.f32BMKernelName(bits: bits, group: group, isSHVQ: shvq))
            if canSG {
                append(QWGemmAQ.f32BM32KernelName(bits: bits, group: group, isSHVQ: shvq))
                append(QWGemmAQ.gemmKernelName(bits: bits, group: group, isSHVQ: shvq, useNAX: useNAX))
                append(QWGemmAQ.swigluGemmKernelName(bits: bits, group: group, isSHVQ: shvq, useNAX: useNAX), clamped: true)
                append(QWGemmAQ.naxF32KernelName(bits: bits, group: group, isSHVQ: shvq, useNAX: useNAX))
                if useNAX {
                    append(QWGemmAQ.naxTG16F32KernelName(bits: bits, group: group, isSHVQ: shvq))
                }
            }
            if hasHyperConnections {
                append(QWGemmAQ.f32V4ArgmaxKernelName(bits: bits, group: group, isSHVQ: shvq), singleRowAlso: true)
                append(QWGemmAQ.f32V4Argmax2KernelName(bits: bits, group: group, isSHVQ: shvq))
                append(QWGemmAQ.hcUpMixH32F32KernelName(bits: bits, group: group, isSHVQ: shvq))
                append(QWGemmAQ.hcDownInjectF32KernelName(bits: bits, group: group, isSHVQ: shvq))
                append(QWGemmAQ.hcNormDownInjectF32KernelName(bits: bits, group: group, isSHVQ: shvq))
            }
            if hasGDN {
                append(QWGemmAQ.gdnInProjDecodeKernelName(bits: bits, group: group, isSHVQ: shvq), singleRowAlso: true)
                if canSG {
                    append(QWGemmAQ.gdnInProjPrefillKernelName(bits: bits, group: group, isSHVQ: shvq, useNAX: useNAX))
                }
            }
            if hasMoE {
                append(QWGemmAQ.moeGateUpF32R1KernelName(bits: bits, group: group, isSHVQ: shvq, hasSoftcap: false), clamped: true, singleRowAlso: true)
                append(QWGemmAQ.moeGateUpF32R1KernelName(bits: bits, group: group, isSHVQ: shvq, hasSoftcap: true), singleRowAlso: true)
                append(QWGemmAQ.moeDownSharedCombineF32KernelName(bits: bits, group: group, isSHVQ: shvq), singleRowAlso: true)
                append(QWGemm.compactGateUpKernelName(for: kind, hasSoftcap: false), clamped: true, singleRowAlso: true)
                append(QWGemm.compactGateUpKernelName(for: kind, hasSoftcap: true), singleRowAlso: true)
                append(QWGemm.compactDownKernelName(for: kind), singleRowAlso: true)
                if canSG {
                    append(QWGemmAQ.moeNaxGemmKernelName(bits: bits, group: group, isSHVQ: shvq, useNAX: useNAX))
                    append(QWGemmAQ.moeNaxSplitF32KernelName(bits: bits, group: group, isSHVQ: shvq, useNAX: useNAX))
                    append(QWGemmAQ.moeNaxSwigluKernelName(bits: bits, group: group, isSHVQ: shvq, useNAX: useNAX), clamped: true)
                }
            }
        }
        if case .some(.q4g(false, _, let bits, let group, let shvq)) = headKind {
            append(QWGemmAQ.kernelName(bits: bits, group: group, isSHVQ: shvq), singleRowAlso: true)
            append(QWGemmAQ.headArgmaxKernelName(bits: bits, group: group, isSHVQ: shvq), singleRowAlso: shvq)
            append(QWGemmAQ.headArgmaxM4KernelName(bits: bits, group: group, isSHVQ: shvq))
            append(QWGemmAQ.headArgmaxM16KernelName(bits: bits, group: group, isSHVQ: shvq))
            append(QWGemmAQ.f32V4ArgmaxKernelName(bits: bits, group: group, isSHVQ: shvq), singleRowAlso: true)
            append(QWGemmAQ.f32V4Argmax2KernelName(bits: bits, group: group, isSHVQ: shvq))
        }
    }

    internal static func appendBatchedDecodeSpecs(
        into specs: inout [QWHalPipelineSpec],
        geometry: QWModelGeometry,
        profile: ActiveQuantProfile,
        hasGDN: Bool,
        needsMTP: Bool,
        swigluClamps: [QWSwiGLUClampSpec]
    ) {
        let includeBatchMLP = needsMTP || (geometry.hcaConfig == nil && geometry.blockSparseGQAConfig == nil)
        let includeAQ4 = profile.hasAQ4G32 || (profile.containerKinds.isEmpty && !profile.hasFPQuant)
        func appendMLP(_ name: String, isAQ4: Bool, canClamp: Bool) {
            specs.append(QWHalPipelineSpec(name: name, isAQ4: isAQ4))
            if canClamp {
                for clamp in swigluClamps {
                    specs.append(QWHalPipelineSpec(name: name, isAQ4: isAQ4, swigluClamp: clamp))
                }
            }
        }
        if includeBatchMLP {
            for m in 2...8 {
                appendMLP("qwm_mlp_gate_up_m\(m)", isAQ4: false, canClamp: true)
                appendMLP("qwm_mlp_gate_up_fwht32_m\(m)", isAQ4: false, canClamp: true)
                appendMLP("qwm_mlp_down_m\(m)", isAQ4: false, canClamp: false)
                if m >= 4 {
                    appendMLP("qwm_mlp_gate_up_rp_m\(m)", isAQ4: false, canClamp: true)
                    appendMLP("qwm_mlp_down_rp_m\(m)", isAQ4: false, canClamp: false)
                }
                if includeAQ4 {
                    appendMLP("qwm_mlp_gate_up_m\(m)", isAQ4: true, canClamp: true)
                    appendMLP("qwm_mlp_gate_up_fwht32_m\(m)", isAQ4: true, canClamp: true)
                    appendMLP("qwm_mlp_down_m\(m)", isAQ4: true, canClamp: false)
                    if m >= 4 {
                        appendMLP("qwm_mlp_gate_up_rp_m\(m)", isAQ4: true, canClamp: true)
                        appendMLP("qwm_mlp_down_rp_m\(m)", isAQ4: true, canClamp: false)
                    }
                }
            }
        }
        if hasGDN {
            for m in 2...8 {
                specs.append(QWHalPipelineSpec(name: "qwm_gdn_projection_m\(m)"))
                if includeAQ4 { specs.append(QWHalPipelineSpec(name: "qwm_gdn_projection_m\(m)", isAQ4: true)) }
                if m >= 4 {
                    specs.append(QWHalPipelineSpec(name: "qwm_gdn_projection_rp_m\(m)"))
                    if includeAQ4 { specs.append(QWHalPipelineSpec(name: "qwm_gdn_projection_rp_m\(m)", isAQ4: true)) }
                }
            }
        }
        appendBatchedHeadSpecs(
            into: &specs,
            geometry: geometry,
            headKind: .from(profile.headKind, includeBF16F16Fallback: true),
            includeM16: needsMTP
        )
    }

    internal enum BatchedHeadSpecKind {
        case f16
        case bf16(includeF16Fallback: Bool)
        case q4g(isIncumbent: Bool, isAQ4: Bool, bits: Int, group: Int, isSHVQ: Bool)

        static func from(_ kind: ActiveQuantProfile.HeadKind, includeBF16F16Fallback: Bool) -> Self {
            switch kind {
            case .f16: return .f16
            case .bf16: return .bf16(includeF16Fallback: includeBF16F16Fallback)
            case .q4g(let isIncumbent, let isAQ4, let bits, let group, let isSHVQ):
                return .q4g(isIncumbent: isIncumbent, isAQ4: isAQ4, bits: bits, group: group, isSHVQ: isSHVQ)
            }
        }

        static func from(headStorage: QWHeadStorage, headAQ4: Bool) -> Self {
            switch headStorage {
            case .f16: return .f16
            case .bf16: return .bf16(includeF16Fallback: false)
            case .q4g(let hw):
                return .q4g(isIncumbent: hw.view.isIncumbentContainer, isAQ4: headAQ4,
                            bits: hw.view.bits, group: hw.view.groupSize, isSHVQ: hw.view.isSHVQ)
            }
        }
    }

    internal static func appendBatchedHeadM16Specs(
        into specs: inout [QWHalPipelineSpec],
        headKind: BatchedHeadSpecKind
    ) {
        switch headKind {
        case .f16:
            specs.append(QWHalPipelineSpec(name: "qwg_head_f16_argmax_m16"))
        case .bf16(let includeF16Fallback):
            specs.append(QWHalPipelineSpec(name: "qwg_head_bf16_m16"))
            specs.append(QWHalPipelineSpec(name: "qwg_head_bf16_argmax_m16"))
            if includeF16Fallback {
                specs.append(QWHalPipelineSpec(name: "qwg_head_f16_argmax_m16"))
            }
        case .q4g(_, let isAQ4, let bits, let group, let isSHVQ):
            if !isSHVQ && bits == 4 && group == 32 {
                specs.append(QWHalPipelineSpec(name: "qwg_head_q4g_argmax_m16", isAQ4: isAQ4))
            } else if let m16Name = QWGemmAQ.headArgmaxM16KernelName(bits: bits, group: group, isSHVQ: isSHVQ) {
                specs.append(QWHalPipelineSpec(name: m16Name))
            }
        }
    }

    internal static func appendBatchedHeadSpecs(
        into specs: inout [QWHalPipelineSpec],
        geometry: QWModelGeometry,
        headKind: BatchedHeadSpecKind,
        includeM16: Bool
    ) {
        specs.append(QWHalPipelineSpec(name: "qwg_head_argmax_batched_fin"))
        if (geometry.finalLogitSoftcapping ?? 0) > 0 {
            specs.append(QWHalPipelineSpec(name: "qwg_head_argmax_batched_fin_softcap"))
        }
        func appendF16() {
            for m in 2...8 { specs.append(QWHalPipelineSpec(name: "qwg_head_f16_m\(m)")) }
            for m in 1...8 { specs.append(QWHalPipelineSpec(name: "qwg_head_f16_argmax_m\(m)")) }
        }
        switch headKind {
        case .f16:
            appendF16()
        case .bf16(let includeF16Fallback):
            for m in 2...8 { specs.append(QWHalPipelineSpec(name: "qwg_head_bf16_m\(m)")) }
            for m in 1...8 { specs.append(QWHalPipelineSpec(name: "qwg_head_bf16_argmax_m\(m)")) }
            if includeF16Fallback {
                appendF16()
            }
        case .q4g(_, let isAQ4, let bits, let group, let isSHVQ):
            if !isSHVQ && bits == 4 && group == 32 {
                for m in 2...8 {
                    specs.append(QWHalPipelineSpec(name: "qwg_head_q4g_m\(m)", isAQ4: isAQ4))
                    if m >= 4 {
                        specs.append(QWHalPipelineSpec(name: "qwg_head_q4g_rp_m\(m)", isAQ4: isAQ4))
                    }
                }
                for m in 1...8 {
                    specs.append(QWHalPipelineSpec(name: "qwg_head_q4g_argmax_m\(m)", isAQ4: isAQ4))
                }
            } else {
                if let name = QWGemmAQ.headArgmaxKernelName(bits: bits, group: group, isSHVQ: isSHVQ) {
                    specs.append(QWHalPipelineSpec(name: name))
                    if isSHVQ { specs.append(QWHalPipelineSpec(name: name, aqSingleRow: true)) }
                }
                if let m4Name = QWGemmAQ.headArgmaxM4KernelName(bits: bits, group: group, isSHVQ: isSHVQ) {
                    specs.append(QWHalPipelineSpec(name: m4Name))
                }
                if isSHVQ && !includeM16,
                   let m16Name = QWGemmAQ.headArgmaxM16KernelName(bits: bits, group: group, isSHVQ: true) {
                    specs.append(QWHalPipelineSpec(name: m16Name))
                }
            }
        }
        if includeM16 {
            appendBatchedHeadM16Specs(into: &specs, headKind: headKind)
        }
    }

    internal static func matchesContainerPrefix(name: String, kinds: Set<QWWeightView.ContainerKind>) -> Bool {
        for kind in kinds {
            if matchesAQFormat(name: name, bits: kind.bits, group: kind.groupSize, isSHVQ: kind.isSHVQ) {
                return true
            }
        }
        return false
    }

    internal static func matchesAQFormat(name: String, bits: Int, group: Int, isSHVQ: Bool) -> Bool {
        let tag = isSHVQ ? "shvq\(bits)_g\(group)" : "aq\(bits)_g\(group)"
        return name.contains("_\(tag)_") || name.hasSuffix("_\(tag)")
    }

    internal static func isCorePipelineKernel(
        _ name: String,
        format: QWWeightFormat,
        useNAX: Bool
    ) -> Bool {
        name == "qwg_gemv_q4g_dx_h16_dual_t4"
            || (try? QWEngineDriver.decodeKernelName(format: format)) == name
            || (try? QWEngineDriver.gdnInProjDecodeKernelName(format: format)) == name
            || (try? QWEngineDriver.siluPairKernelName(format: format)) == name
            || (try? QWEngineDriver.gemmKernelName(format: format, useNAX: useNAX)) == name
            || (try? QWEngineDriver.swigluGemmKernelName(format: format, useNAX: useNAX)) == name
            || (try? QWEngineDriver.gdnInProjPrefillKernelName(format: format, useNAX: useNAX)) == name
    }
}

internal extension QWKVMode {
    var rawSuffix: String {
        switch self {
        case .f16: return "f16"
        case .q8: return "q8"
        case .q4: return "q4"
        }
    }
}
