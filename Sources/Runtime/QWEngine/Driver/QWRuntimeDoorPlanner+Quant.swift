// QWRuntimeDoorPlanner+Quant.swift — Active quantization profile probing for PSO prewarming.
import Foundation
import QWAlloc
import QWCore
import QWHAL
import QWHead
import QWLoad
import QWQuant

extension QWRuntimeDoorPlanner {
    public struct ActiveQuantProfile: Sendable, Equatable {
        public enum HeadKind: Sendable, Equatable {
            case f16
            case bf16
            case q4g(isIncumbent: Bool, isAQ4: Bool, bits: Int, group: Int, isSHVQ: Bool, isW4A8: Bool = false, isW8A8: Bool = false, isSWAR: Bool = false, isRotated: Bool = false)

            func headPipelineKind(includeBF16F16Fallback: Bool) -> QWHeadPipelineKind {
                switch self {
                case .f16:
                    return .f16
                case .bf16:
                    return .bf16(includeF16Fallback: includeBF16F16Fallback)
                case .q4g(let isIncumbent, let isAQ4, let bits, let group, let isSHVQ, let isW4A8, let isW8A8, let isSWAR, _):
                    return .q4g(
                        isIncumbent: isIncumbent,
                        isAQ4: isAQ4,
                        bits: bits,
                        group: group,
                        isSHVQ: isSHVQ,
                        isW4A8: isW4A8,
                        isW8A8: isW8A8,
                        isSWAR: isSWAR
                    )
                }
            }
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
                case .incumbentHQ4G32, .nativeAffine, .rotatedHQ, .shvq, .w4a8Swiz, .w8a8Swiz, .swar, .bf16, .f16:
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
                if PlaneLayout.resolve(entry) == .hq4, entry.isRotatedHQ {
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
            var embedHeadKind: HeadKind?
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
                                isAQ4: !isInc && !kind.isInt8NAX && !kind.isSWAR,
                                bits: kind.bits,
                                group: kind.groupSize,
                                isSHVQ: kind.isSHVQ,
                                isW4A8: kind.isW4A8,
                                isW8A8: kind.isW8A8,
                                isSWAR: kind.isSWAR,
                                isRotated: kind.isRotated
                            )
                        } else if isEmbedTokensTensor(name) {
                            let isInc = kind.isIncumbentContainer
                            embedHeadKind = .q4g(
                                isIncumbent: isInc,
                                isAQ4: !isInc && !kind.isInt8NAX && !kind.isSWAR,
                                bits: kind.bits,
                                group: kind.groupSize,
                                isSHVQ: kind.isSHVQ,
                                isW4A8: kind.isW4A8,
                                isW8A8: kind.isW8A8,
                                isSWAR: kind.isSWAR,
                                isRotated: kind.isRotated
                            )
                        }
                    } else if isLMHeadTensor(name) {
                        headKind = (kindTag == "f16") ? .f16 : .bf16
                    } else if isEmbedTokensTensor(name) {
                        embedHeadKind = (kindTag == "f16") ? .f16 : .bf16
                    }
                }
                if headKind == nil, geometry.descriptor.tieWordEmbeddings {
                    headKind = embedHeadKind ?? .bf16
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

        private static func isEmbedTokensTensor(_ name: String) -> Bool {
            name == "embed_tokens.weight"
                || name == "model.embed_tokens.weight"
                || name == "language_model.model.embed_tokens.weight"
                || name == "model.language_model.embed_tokens.weight"
        }

        internal static func containerKind(for entry: QWQTensorEntry) -> QWWeightView.ContainerKind? {
            QWCheckpointTensorLoader.containerKind(from: entry)
        }

        private static func primaryQuantShape(from format: QWWeightFormat) -> (Int, Int, Bool) {
            switch format {
            case .hq4G32:
                return (4, 32, false)
            case .hqBlock(let bits, let group, _, _, _, _, _, _, _, let denseSHVQ, _, _, _, _):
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
                          let edBits, let edGroup, let edInc, let dShvq, let eShvq, let edShvq,
                          let denseMLP, let denseMLPDown):
                let denseKind: QWWeightView.ContainerKind = dShvq
                    ? .shvq(bits: bits, group: group)
                    : (dInc ? .incumbentHQ4G32 : .rotatedHQ(bits: bits, group: group))
                set.insert(denseKind)
                for spec in [denseMLP, denseMLPDown].compactMap({ $0 }) {
                    let k: QWWeightView.ContainerKind = spec.isSHVQ
                        ? .shvq(bits: spec.bits, group: spec.groupSize)
                        : (spec.isIncumbent ? .incumbentHQ4G32 : .rotatedHQ(bits: spec.bits, group: spec.groupSize))
                    set.insert(k)
                }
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
}
