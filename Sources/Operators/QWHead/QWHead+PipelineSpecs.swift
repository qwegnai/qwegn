// QWHead+PipelineSpecs.swift — Operator-owned Metal pipeline requirements for QWHead.
import Foundation
import QWCore
import QWGEMM
import QWHAL

public enum QWHeadPipelineKind: Sendable, Equatable {
    case f16
    case bf16(includeF16Fallback: Bool)
    case q4g(isIncumbent: Bool, isAQ4: Bool, bits: Int, group: Int, isSHVQ: Bool, isW4A8: Bool = false, isW8A8: Bool = false, isSWAR: Bool = false)

    public static func from(headStorage: QWHeadStorage, headAQ4: Bool) -> Self {
        switch headStorage {
        case .f16:
            return .f16
        case .bf16:
            return .bf16(includeF16Fallback: false)
        case .q4g(let hw):
            return .q4g(
                isIncumbent: hw.isIncumbentContainer,
                isAQ4: headAQ4,
                bits: hw.bits,
                group: hw.groupSize,
                isSHVQ: hw.isSHVQ,
                isW4A8: hw.isW4A8,
                isW8A8: hw.isW8A8,
                isSWAR: hw.isSWAR
            )
        }
    }
}

extension QWHead {
    public static func requiredBatchedM16Specs(kind: QWHeadPipelineKind, hasMultiMax: Bool = false) -> [QWHalPipelineSpec] {
        switch kind {
        case .f16:
            var specs = [QWHalPipelineSpec(name: "qwg_head_f16_argmax_m16")]
            if hasMultiMax { specs.append(QWHalPipelineSpec(name: "qwg_head_f16_argmax_m16", hasSoftcap: true)) }
            return specs
        case .bf16(let includeF16Fallback):
            var specs = [
                QWHalPipelineSpec(name: "qwg_head_bf16_m16"),
                QWHalPipelineSpec(name: "qwg_head_bf16_argmax_m16"),
            ]
            if hasMultiMax { specs.append(QWHalPipelineSpec(name: "qwg_head_bf16_argmax_m16", hasSoftcap: true)) }
            if includeF16Fallback {
                specs.append(QWHalPipelineSpec(name: "qwg_head_f16_argmax_m16"))
                if hasMultiMax { specs.append(QWHalPipelineSpec(name: "qwg_head_f16_argmax_m16", hasSoftcap: true)) }
            }
            return specs
        case .q4g(_, let isAQ4, let bits, let group, let isSHVQ, let isW4A8, let isW8A8, let isSWAR):
            if isSWAR {
                return [
                    QWHalPipelineSpec(name: "qwg_quant_a8_perrow"),
                    QWHalPipelineSpec(name: "qwg_head_swar3_a16_argmax"),
                ]
            }
            if isW4A8 || isW8A8 {
                let pfx = isW8A8 ? "w8a8" : "w4a8"
                return [QWHalPipelineSpec(name: "qwg_head_\(pfx)_g\(group)_argmax")]
            }
            if !isSHVQ && bits == 4 && group == 32 {
                var specs = [QWHalPipelineSpec(name: "qwg_head_q4g_argmax_m16", isAQ4: isAQ4)]
                if hasMultiMax {
                    specs.append(QWHalPipelineSpec(name: "qwg_head_q4g_argmax_m16", isAQ4: isAQ4, hasSoftcap: true))
                }
                return specs
            }
            if let m16Name = QWGemmAQ.headArgmaxM16KernelName(bits: bits, group: group, isSHVQ: isSHVQ) {
                return [QWHalPipelineSpec(name: m16Name)]
            }
            return []
        }
    }

    public static func requiredBatchedSpecs(
        kind: QWHeadPipelineKind,
        geometry: QWModelGeometry,
        includeM16: Bool,
        useNAX: Bool = false
    ) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = [QWHalPipelineSpec(name: "qwg_head_argmax_batched_fin")]
        if (geometry.finalLogitSoftcapping ?? 0) > 0 || geometry.logitOutputMultiplier != 1.0 {
            specs.append(QWHalPipelineSpec(name: "qwg_head_argmax_batched_fin_softcap"))
        }
        let hasMM = geometry.multimaxHead
        func appendF16() {
            for m in 2...8 { specs.append(QWHalPipelineSpec(name: "qwg_head_f16_m\(m)")) }
            for m in 1...8 {
                specs.append(QWHalPipelineSpec(name: "qwg_head_f16_argmax_m\(m)"))
                if hasMM { specs.append(QWHalPipelineSpec(name: "qwg_head_f16_argmax_m\(m)", hasSoftcap: true)) }
            }
        }
        switch kind {
        case .f16:
            appendF16()
        case .bf16(let includeF16Fallback):
            for m in 2...8 { specs.append(QWHalPipelineSpec(name: "qwg_head_bf16_m\(m)")) }
            for m in 1...8 {
                specs.append(QWHalPipelineSpec(name: "qwg_head_bf16_argmax_m\(m)"))
                if hasMM { specs.append(QWHalPipelineSpec(name: "qwg_head_bf16_argmax_m\(m)", hasSoftcap: true)) }
            }
            if includeF16Fallback { appendF16() }
        case .q4g(_, let isAQ4, let bits, let group, let isSHVQ, let isW4A8, let isW8A8, let isSWAR):
            if isSWAR {
                specs.append(QWHalPipelineSpec(name: "qwg_quant_a8_perrow"))
                specs.append(QWHalPipelineSpec(name: "qwg_gemv_swar3_a16"))
                specs.append(QWHalPipelineSpec(name: "qwg_head_swar3_a16_argmax"))
                specs.append(QWHalPipelineSpec(name: "qwg_gemv_swar3_a16_m4"))
                specs.append(QWHalPipelineSpec(name: "qwg_head_swar3_a16_m4_argmax"))
                specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_head_swar3_nax_argmax" : "qwg_head_swar3_sg_m8_argmax"))
            } else if isW4A8 || isW8A8 {
                let pfx = isW8A8 ? "w8a8" : "w4a8"
                let a16 = isW8A8 ? "w8a16" : "w4a16"
                specs.append(QWHalPipelineSpec(name: "qwg_quant_a8_g\(group)"))
                specs.append(QWHalPipelineSpec(name: "qwg_gemv_\(pfx)_g\(group)"))
                specs.append(QWHalPipelineSpec(name: "qwg_head_\(pfx)_g\(group)_argmax"))
                specs.append(QWHalPipelineSpec(name: "qwg_gemv_\(a16)_g\(group)"))
                specs.append(QWHalPipelineSpec(name: "qwg_gemv_\(a16)_g\(group)_m4"))
                specs.append(QWHalPipelineSpec(name: "qwg_head_\(a16)_g\(group)_argmax"))
                specs.append(QWHalPipelineSpec(name: "qwg_head_\(a16)_g\(group)_m4_argmax"))
                specs.append(QWHalPipelineSpec(
                    name: useNAX ? "qwg_head_\(pfx)_g\(group)_nax_argmax" : "qwg_head_\(pfx)_g\(group)_sg_m8_argmax"
                ))
            } else if !isSHVQ && bits == 4 && group == 32 {
                for m in 2...8 {
                    if m < 4 {
                        specs.append(QWHalPipelineSpec(name: "qwg_head_q4g_m\(m)", isAQ4: isAQ4))
                    } else {
                        specs.append(QWHalPipelineSpec(name: "qwg_head_q4g_rp_m\(m)", isAQ4: isAQ4))
                    }
                }
                for m in 1...8 {
                    specs.append(QWHalPipelineSpec(name: "qwg_head_q4g_argmax_m\(m)", isAQ4: isAQ4))
                    if hasMM {
                        specs.append(QWHalPipelineSpec(name: "qwg_head_q4g_argmax_m\(m)", isAQ4: isAQ4, hasSoftcap: true))
                    }
                }
            } else {
                if let name = QWGemmAQ.headArgmaxKernelName(bits: bits, group: group, isSHVQ: isSHVQ) {
                    specs.append(QWHalPipelineSpec(name: name))
                    if isSHVQ {
                        specs.append(QWHalPipelineSpec(name: name, aqSingleRow: true))
                    } else if hasMM {
                        specs.append(QWHalPipelineSpec(name: name, hasSoftcap: true))
                    }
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
            specs.append(contentsOf: requiredBatchedM16Specs(kind: kind, hasMultiMax: hasMM))
        }
        return specs
    }

    public static func requiredStandardSpecs(
        kind: QWHeadPipelineKind,
        geometry: QWModelGeometry,
        includeM16: Bool,
        includeVariational: Bool,
        useNAX: Bool = false
    ) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = [
            "qwg_head_argmax", "qwg_head_argmax_softcap", "qwg_head_argmax_fin",
            "qwg_head_lse_part_topk", "qwg_head_lse_merge_topk",
            "qwg_multimax_f32", "qwg_head_softcap_f32",
            "qwg_head_argmax_batched_fin", "qwg_head_argmax_batched_fin_softcap",
            "qwg_spec_collect_trunc", "qwg_spec_sample_trunc",
            "qwg_spec_stats", "qwg_spec_stats_fin", "qwg_spec_verify_lc_resolve",
            "qwg_spec_build_loop_rep_rows", "qwg_spec_verify_lc_pure_accept",
            "qwg_spec_verify_lc_pure_mass", "qwg_spec_verify_lc_pure_sample",
        ].map { QWHalPipelineSpec(name: $0) }
        if includeVariational {
            specs.append(QWHalPipelineSpec(name: "qwg_head_argmax_fin_variational"))
        }
        switch kind {
        case .bf16:
            specs.append(QWHalPipelineSpec(name: "qwg_head_bf16_m1"))
        case .f16:
            break
        case .q4g(let isIncumbent, let isAQ4, let bits, let group, let isSHVQ, let isW4A8, let isW8A8, let isSWAR):
            if isSWAR {
                specs.append(QWHalPipelineSpec(name: "qwg_quant_a8_perrow"))
                specs.append(QWHalPipelineSpec(name: "qwg_gemv_swar3_a16"))
                specs.append(QWHalPipelineSpec(name: "qwg_head_swar3_a16_argmax"))
                break
            }
            specs.append(QWHalPipelineSpec(name: "qwg_head_gemv_q4g_argmax"))
            if geometry.multimaxHead {
                specs.append(QWHalPipelineSpec(name: "qwg_head_gemv_q4g_argmax", hasSoftcap: true))
            }
            if isAQ4 {
                specs.append(QWHalPipelineSpec(name: "qwg_head_gemv_q4g_argmax", isAQ4: true))
                if geometry.multimaxHead {
                    specs.append(QWHalPipelineSpec(name: "qwg_head_gemv_q4g_argmax", isAQ4: true, hasSoftcap: true))
                }
            }
            if isW4A8 || isW8A8 {
                let pfx = isW8A8 ? "w8a8" : "w4a8"
                let a16 = isW8A8 ? "w8a16" : "w4a16"
                specs.append(QWHalPipelineSpec(name: "qwg_quant_a8_g\(group)"))
                specs.append(QWHalPipelineSpec(name: "qwg_gemv_\(pfx)_g\(group)"))
                specs.append(QWHalPipelineSpec(name: "qwg_head_\(pfx)_g\(group)_argmax"))
                specs.append(QWHalPipelineSpec(name: "qwg_gemv_\(a16)_g\(group)"))
                specs.append(QWHalPipelineSpec(name: "qwg_head_\(a16)_g\(group)_argmax"))
            } else if !isIncumbent {
                if let name = QWGemmAQ.kernelName(bits: bits, group: group, isSHVQ: isSHVQ) {
                    specs.append(QWHalPipelineSpec(name: name))
                    specs.append(QWHalPipelineSpec(name: name, aqSingleRow: true))
                }
                if let name = QWGemmAQ.headArgmaxKernelName(bits: bits, group: group, isSHVQ: isSHVQ) {
                    specs.append(QWHalPipelineSpec(name: name))
                    if isSHVQ {
                        specs.append(QWHalPipelineSpec(name: name, aqSingleRow: true))
                    } else if geometry.multimaxHead {
                        specs.append(QWHalPipelineSpec(name: name, hasSoftcap: true))
                    }
                }
                if let name = QWGemmAQ.headArgmaxM4KernelName(bits: bits, group: group, isSHVQ: isSHVQ) {
                    specs.append(QWHalPipelineSpec(name: name))
                }
                if let name = QWGemmAQ.headArgmaxM16KernelName(bits: bits, group: group, isSHVQ: isSHVQ) {
                    specs.append(QWHalPipelineSpec(name: name))
                }
                if let name = QWGemmAQ.f32V4ArgmaxKernelName(bits: bits, group: group, isSHVQ: isSHVQ) {
                    specs.append(QWHalPipelineSpec(name: name))
                    specs.append(QWHalPipelineSpec(name: name, aqSingleRow: true))
                }
                if let name = QWGemmAQ.f32V4Argmax2KernelName(bits: bits, group: group, isSHVQ: isSHVQ) {
                    specs.append(QWHalPipelineSpec(name: name))
                }
            }
        }
        specs.append(contentsOf: requiredBatchedSpecs(
            kind: kind,
            geometry: geometry,
            includeM16: includeM16,
            useNAX: useNAX
        ))
        return specs
    }
}
