// QWGemm+PipelineSpecs.swift — Operator-owned Metal pipeline requirements for QWGEMM.
import Foundation
import QWAlloc
import QWCore
import QWHAL
import QWQuant

extension QWGemm {
    private static func appendSpec(
        into specs: inout [QWHalPipelineSpec],
        _ name: String?,
        useNAX: Bool,
        isAQ4: Bool = false,
        singleRowAlso: Bool = false,
        rowBuckets: [UInt8] = [],
        hasSoftcapAlso: Bool = false,
        clamps: [QWSwiGLUClampSpec] = []
    ) {
        guard let name else { return }
        if !useNAX && QWNaxKernelRegistry.names.contains(name) { return }
        specs.append(QWHalPipelineSpec(name: name, isAQ4: isAQ4))
        if singleRowAlso {
            specs.append(QWHalPipelineSpec(name: name, isAQ4: isAQ4, aqSingleRow: true))
        }
        for bucket in rowBuckets {
            specs.append(QWHalPipelineSpec(name: name, isAQ4: isAQ4, aqRowBucket: bucket))
        }
        if hasSoftcapAlso {
            specs.append(QWHalPipelineSpec(name: name, isAQ4: isAQ4, hasSoftcap: true))
            if singleRowAlso {
                specs.append(QWHalPipelineSpec(name: name, isAQ4: isAQ4, aqSingleRow: true, hasSoftcap: true))
            }
        }
        for clamp in clamps {
            specs.append(QWHalPipelineSpec(name: name, isAQ4: isAQ4, swigluClamp: clamp))
            if singleRowAlso {
                specs.append(QWHalPipelineSpec(name: name, isAQ4: isAQ4, swigluClamp: clamp, aqSingleRow: true))
            }
        }
    }

    public static func requiredQuantContainerSpecs(
        halCaps: QWDeviceCaps,
        containers: Set<QWWeightView.ContainerKind>,
        hasGDN: Bool,
        hasMoE: Bool,
        hasHyperConnections: Bool = false,
        hasMoESoftcap: Bool = false,
        swigluClamps: [QWSwiGLUClampSpec] = [],
        weightBasis: QWWeightBasis? = nil
    ) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = []
        let useNAX = halCaps.isMetal4TensorCapable
        let canSG = halCaps.supportsSimdgroupMMA
        for kind in containers where !kind.isIncumbentContainer && kind != .bf16 && kind != .f16 {
            let cross: Bool? = weightBasis.flatMap { (kind.isRotated != $0.rotatesActivations) ? kind.isRotated : nil }
            if kind.isSWAR {
                specs.append(contentsOf: QWGemmSWAR.requiredSpecs(
                    bits: kind.bits, useNAX: useNAX, swigluClamps: swigluClamps, swigluRotated: cross
                ))
                if hasMoE {
                    specs.append(contentsOf: QWGemmSWAR.requiredMoESpecs(
                        bits: kind.bits, useNAX: useNAX, hasMoESoftcap: hasMoESoftcap,
                        swigluClamps: swigluClamps, swigluRotated: cross
                    ))
                }
                continue
            }
            if kind.isInt8NAX {
                specs.append(contentsOf: QWGemmW4A8.requiredSpecs(
                    group: kind.groupSize, bits: kind.bits, useNAX: useNAX,
                    hasGDN: hasGDN, hasHyperConnections: hasHyperConnections,
                    swigluClamps: swigluClamps, tile16DirectBias: cross, swigluRotated: cross
                ))
                if hasMoE {
                    specs.append(contentsOf: QWGemmW4A8.requiredMoESpecs(
                        group: kind.groupSize, bits: kind.bits, useNAX: useNAX,
                        hasMoESoftcap: hasMoESoftcap, swigluClamps: swigluClamps,
                        tile16DirectBias: cross, swigluRotated: cross
                    ))
                }
                continue
            }
            let b = kind.bits
            let g = kind.groupSize
            let shvq = kind.isSHVQ
            appendSpec(into: &specs, QWGemmAQ.kernelName(bits: b, group: g, isSHVQ: shvq),
                       useNAX: useNAX, singleRowAlso: true)
            appendSpec(into: &specs, QWGemmAQ.decodeKernelName(bits: b, group: g, isSHVQ: shvq),
                       useNAX: useNAX, singleRowAlso: true)
            appendSpec(into: &specs, QWGemmAQ.decodeM4KernelName(bits: b, group: g, isSHVQ: shvq),
                       useNAX: useNAX)
            appendSpec(into: &specs, QWGemmAQ.siluPairKernelName(bits: b, group: g, isSHVQ: shvq),
                       useNAX: useNAX, singleRowAlso: true, clamps: swigluClamps)
            appendSpec(into: &specs, QWGemmAQ.f32V4KernelName(bits: b, group: g, isSHVQ: shvq),
                       useNAX: useNAX, singleRowAlso: true, rowBuckets: [2, 4])
            appendSpec(into: &specs, QWGemmAQ.f32BMKernelName(bits: b, group: g, isSHVQ: shvq),
                       useNAX: useNAX)
            if canSG {
                appendSpec(into: &specs, QWGemmAQ.f32BM32KernelName(bits: b, group: g, isSHVQ: shvq),
                           useNAX: useNAX)
                appendSpec(into: &specs, QWGemmAQ.gemmKernelName(bits: b, group: g, isSHVQ: shvq, useNAX: useNAX),
                           useNAX: useNAX)
                appendSpec(into: &specs, QWGemmAQ.swigluGemmKernelName(bits: b, group: g, isSHVQ: shvq, useNAX: useNAX),
                           useNAX: useNAX, clamps: swigluClamps)
                appendSpec(into: &specs, QWGemmAQ.naxF32KernelName(bits: b, group: g, isSHVQ: shvq, useNAX: useNAX),
                           useNAX: useNAX)
                if useNAX {
                    appendSpec(into: &specs, QWGemmAQ.naxTG16F32KernelName(bits: b, group: g, isSHVQ: shvq),
                               useNAX: true)
                }
            }
            if hasHyperConnections {
                appendSpec(into: &specs, QWGemmAQ.f32V4ArgmaxKernelName(bits: b, group: g, isSHVQ: shvq),
                           useNAX: useNAX, singleRowAlso: true, rowBuckets: !shvq ? [4, 8] : [4])
                appendSpec(into: &specs, QWGemmAQ.f32V4Argmax2KernelName(bits: b, group: g, isSHVQ: shvq),
                           useNAX: useNAX)
                appendSpec(into: &specs, QWGemmAQ.hcUpMixH32F32KernelName(bits: b, group: g, isSHVQ: shvq),
                           useNAX: useNAX, singleRowAlso: true)
                appendSpec(into: &specs, QWGemmAQ.hcDownInjectF32KernelName(bits: b, group: g, isSHVQ: shvq),
                           useNAX: useNAX)
                appendSpec(into: &specs, QWGemmAQ.hcNormDownInjectF32KernelName(bits: b, group: g, isSHVQ: shvq),
                           useNAX: useNAX, singleRowAlso: true)
            }
            if hasGDN {
                appendSpec(into: &specs, QWGemmAQ.gdnInProjDecodeKernelName(bits: b, group: g, isSHVQ: shvq),
                           useNAX: useNAX, singleRowAlso: true)
                if canSG {
                    appendSpec(into: &specs, QWGemmAQ.gdnInProjPrefillKernelName(bits: b, group: g, isSHVQ: shvq, useNAX: useNAX),
                               useNAX: useNAX)
                }
            }
            if hasMoE {
                appendSpec(into: &specs, QWGemmAQ.moeGateUpF32R1KernelName(bits: b, group: g, isSHVQ: shvq),
                           useNAX: useNAX, singleRowAlso: true, hasSoftcapAlso: hasMoESoftcap, clamps: swigluClamps)
                appendSpec(into: &specs, QWGemmAQ.moeDownSharedCombineF32KernelName(bits: b, group: g, isSHVQ: shvq),
                           useNAX: useNAX, singleRowAlso: true)
                appendSpec(into: &specs, compactGateUpKernelName(for: kind),
                           useNAX: useNAX, singleRowAlso: true, hasSoftcapAlso: hasMoESoftcap, clamps: swigluClamps)
                appendSpec(into: &specs, compactDownKernelName(for: kind),
                           useNAX: useNAX, singleRowAlso: true)
                if canSG {
                    appendSpec(into: &specs, QWGemmAQ.moeNaxGemmKernelName(bits: b, group: g, isSHVQ: shvq, useNAX: useNAX),
                               useNAX: useNAX)
                    appendSpec(into: &specs, QWGemmAQ.moeNaxSplitF32KernelName(bits: b, group: g, isSHVQ: shvq, useNAX: useNAX),
                               useNAX: useNAX)
                    appendSpec(into: &specs, QWGemmAQ.moeNaxSwigluKernelName(bits: b, group: g, isSHVQ: shvq, useNAX: useNAX),
                               useNAX: useNAX, clamps: swigluClamps)
                }
            }
        }
        return specs
    }

    public static func requiredBF16DenseSpecs(
        halCaps: QWDeviceCaps,
        includeRows4Large: Bool = false,
        swigluClamps: [QWSwiGLUClampSpec] = []
    ) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = []
        let useNAX = halCaps.isMetal4TensorCapable
        for m in 1...8 { specs.append(QWHalPipelineSpec(name: "qwg_gemv_bf16_rows2_m\(m)")) }
        for m in 1...(includeRows4Large ? 8 : 4) {
            specs.append(QWHalPipelineSpec(name: "qwg_gemv_bf16_rows4_m\(m)"))
        }
        if halCaps.supportsSimdgroupMMA {
            specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_gemm_bf16_nax_bm32" : "qwg_gemm_bf16_sg_bm32"))
            specs.append(QWHalPipelineSpec(name: useNAX ? "qwg_gemm_bf16_nax_bm64" : "qwg_gemm_bf16_sg_bm64"))
            if useNAX {
                appendSpec(into: &specs, "qwg_gemm_bf16_nax_swiglu_bm32", useNAX: true, clamps: swigluClamps)
                appendSpec(into: &specs, "qwg_gemm_bf16_nax_swiglu_bm64", useNAX: true, clamps: swigluClamps)
            }
        }
        return specs
    }

    public static func requiredFPQuantMoESpecs(
        halCaps: QWDeviceCaps,
        swigluClamps: [QWSwiGLUClampSpec] = []
    ) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = []
        let useNAX = halCaps.isMetal4TensorCapable
        for name in [
            "qwg_moe_compact_mxfp8_down", "qwg_moe_compact_mxfp8_down_t1",
            "qwg_moe_compact_mxfp4_down", "qwg_moe_compact_mxfp4_down_t1",
            "qwg_moe_compact_mxfp4_down_relu2", "qwg_moe_compact_mxfp4_down_t1_relu2",
            "qwg_moe_compact_bf16_down", "qwg_moe_compact_bf16_down_t1",
            "qwg_moe_compact_nvfp4_down", "qwg_moe_compact_nvfp4_down_t1",
            "qwg_hf_cast_f32_to_bf16", "qwg_hf_cast_f16_to_bf16",
        ] {
            specs.append(QWHalPipelineSpec(name: name))
        }
        for name in [
            "qwg_moe_compact_mxfp8_gate_up_swiglu", "qwg_moe_compact_mxfp8_gate_up_swiglu_t1",
            "qwg_moe_compact_mxfp4_gate_up_swiglu", "qwg_moe_compact_mxfp4_gate_up_swiglu_t1",
            "qwg_moe_compact_bf16_gate_up_swiglu", "qwg_moe_compact_bf16_gate_up_swiglu_t1",
            "qwg_moe_compact_nvfp4_gate_up_swiglu", "qwg_moe_compact_nvfp4_gate_up_swiglu_t1",
        ] {
            appendSpec(into: &specs, name, useNAX: useNAX, clamps: swigluClamps)
        }
        if halCaps.supportsSimdgroupMMA {
            let plainNames = useNAX
                ? ["qwg_moe_nax_gemm_nvfp4_g16", "qwg_moe_nax_gemm_mxfp8_g32",
                   "qwg_moe_nax_gemm_mxfp4_g32", "qwg_moe_nax_gemm_mxfp4_g32_relu2", "qwg_moe_nax_gemm_bf16"]
                : ["qwg_moe_sg_gemm_nvfp4_g16", "qwg_moe_sg_gemm_mxfp8_g32",
                   "qwg_moe_sg_gemm_mxfp4_g32", "qwg_moe_sg_gemm_mxfp4_g32_relu2", "qwg_moe_sg_gemm_bf16"]
            let swigluNames = useNAX
                ? ["qwg_moe_nax_gemm_nvfp4_g16_swiglu", "qwg_moe_nax_gemm_mxfp8_g32_swiglu",
                   "qwg_moe_nax_gemm_mxfp4_g32_swiglu", "qwg_moe_nax_gemm_bf16_swiglu"]
                : ["qwg_moe_sg_gemm_nvfp4_g16_swiglu", "qwg_moe_sg_gemm_mxfp8_g32_swiglu",
                   "qwg_moe_sg_gemm_mxfp4_g32_swiglu", "qwg_moe_sg_gemm_bf16_swiglu"]
            for name in plainNames { appendSpec(into: &specs, name, useNAX: useNAX) }
            for name in swigluNames { appendSpec(into: &specs, name, useNAX: useNAX, clamps: swigluClamps) }
        }
        return specs
    }

    public static func requiredStandardSpecs(
        halCaps: QWDeviceCaps,
        weightFormat: QWWeightFormat,
        containers: Set<QWWeightView.ContainerKind>,
        hasIncumbentHQ4: Bool,
        hasAQ4G32: Bool,
        hasFPQuant: Bool,
        hasMoE: Bool,
        hasColdExperts: Bool,
        hasGDN: Bool,
        needsMTP: Bool,
        needsBF16Dense: Bool,
        swigluClamps: [QWSwiGLUClampSpec]
    ) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = []
        let useNAX = halCaps.isMetal4TensorCapable
        let canSG = halCaps.supportsSimdgroupMMA

        for name in ["qwg_gemv_f16_v4", "qwg_gemv_q4g_dx_h16_dual_t4", "qwg_skinny_m2", "qwg_skinny_m3"] {
            appendSpec(into: &specs, name, useNAX: useNAX)
        }

        let includeQ4G = hasIncumbentHQ4 || hasAQ4G32 || !weightFormat.usesDenseAQKernels
            || (weightFormat.bits == 4 && weightFormat.groupSize == 32 && !weightFormat.denseIsSHVQ)
        if includeQ4G {
            for name in [
                "qwg_gemv_q4g_dx_bf16_t4", "qwg_gemv_q4g_dx_h16_t4",
                "qwg_gemv_q4g_f32_v4", "qwg_gemv_q4g_f32_v4_am", "qwg_gemv_q4g_f32_v4_am2",
                "qwg_gemv_q4g_v4", "qwg_gemv_q4g_v4_h16", "qwg_gemv_q4g_v4_h16_dual",
                "qwg_gemm_q4g_f32_bm", "qwg_gemm_q4g_f32_bm32",
            ] {
                appendSpec(into: &specs, name, useNAX: useNAX)
            }
            for bucket: UInt8 in [2, 4] {
                specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_f32_v4", aqRowBucket: bucket))
            }
            specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_f32_v4", aqSingleRow: true))
            specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_f32_v4_am", aqSingleRow: true))
            specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_f32_v4_am", aqRowBucket: 4))
            specs.append(QWHalPipelineSpec(name: "qwg_gemv_q4g_f32_v4_am", aqRowBucket: 8))
            for name in ["qwg_gemv_q4g_silu_pair", "qwg_gemv_q4g_silu_pair_h16", "qwg_gemv_q4g_silu_pair_dx_h16"] {
                appendSpec(into: &specs, name, useNAX: useNAX, clamps: swigluClamps)
            }
            if hasGDN {
                appendSpec(into: &specs, "qwg_gemv_q4g_dx_h16_gdn_inproj_t4", useNAX: useNAX)
            }
            if canSG {
                appendSpec(into: &specs, useNAX ? "qwg_gemm_q4g_h16" : "qwg_gemm_q4g_sg", useNAX: useNAX)
                appendSpec(into: &specs, useNAX ? "qwg_gemm_q4g_h16_swiglu" : "qwg_gemm_q4g_sg_swiglu",
                           useNAX: useNAX, clamps: swigluClamps)
                appendSpec(into: &specs, useNAX ? "qwg_gemm_q4g_nax_f32" : "qwg_gemm_q4g_sg_f32", useNAX: useNAX)
                if hasGDN {
                    appendSpec(into: &specs, useNAX ? "qwg_gemm_q4g_h16_gdn_inproj" : "qwg_gemm_q4g_sg_gdn_inproj",
                               useNAX: useNAX)
                }
            }
        } else if needsMTP {
            for name in ["qwg_gemv_q4g_v4", "qwg_gemv_q4g_v4_h16"] {
                appendSpec(into: &specs, name, useNAX: useNAX)
            }
            for name in ["qwg_gemv_q4g_silu_pair", "qwg_gemv_q4g_silu_pair_h16"] {
                appendSpec(into: &specs, name, useNAX: useNAX, clamps: swigluClamps)
            }
        }

        if needsBF16Dense {
            specs.append(contentsOf: requiredBF16DenseSpecs(
                halCaps: halCaps, includeRows4Large: true, swigluClamps: swigluClamps
            ))
        }

        if hasMoE {
            for name in [
                "qwg_moe_bridge_f16_to_f32", "qwg_moe_build_active_buckets",
                "qwg_moe_down_reduce_combine_bf16", "qwg_moe_down_reduce_combine_f32",
                "qwg_moe_down_reduce_combine_f32_nofma", "qwg_moe_gather_x",
                "qwg_moe_group_build_buckets_f32", "qwg_moe_group_pairs_f32",
                "qwg_moe_route", "qwg_moe_span_ids", "qwg_router_gemm", "qwg_router_gemv",
            ] {
                appendSpec(into: &specs, name, useNAX: useNAX)
            }
            if useNAX {
                appendSpec(into: &specs, "qwg_router_nax", useNAX: true)
                appendSpec(into: &specs, "qwg_router_nax_f32", useNAX: true)
            }
            appendSpec(into: &specs, "qwg_moe_route_decode", useNAX: useNAX, clamps: swigluClamps)
            if canSG {
                appendSpec(into: &specs, useNAX ? "qwg_moe_nax_gemm" : "qwg_moe_sg_gemm", useNAX: useNAX)
                appendSpec(into: &specs, useNAX ? "qwg_moe_nax_split_f32" : "qwg_moe_sg_split_f32", useNAX: useNAX)
            }
            if hasColdExperts {
                for name in ["qwg_moe_promote_copy", "qwg_moe_resident_ids", "qwg_cold_event_bridge"] {
                    appendSpec(into: &specs, name, useNAX: useNAX)
                }
            }
            if hasFPQuant {
                specs.append(contentsOf: requiredFPQuantMoESpecs(halCaps: halCaps, swigluClamps: swigluClamps))
            }
            if hasIncumbentHQ4 {
                appendSpec(into: &specs, "qwg_moe_compact_q4g_down_f32", useNAX: useNAX, singleRowAlso: true)
                appendSpec(into: &specs, "qwg_moe_compact_q4g_gateup_f32", useNAX: useNAX,
                           singleRowAlso: true, clamps: swigluClamps)
                appendSpec(into: &specs, "qwg_moe_gateup_q4g_f32_r1", useNAX: useNAX,
                           singleRowAlso: true, clamps: swigluClamps)
                appendSpec(into: &specs, "qwg_moe_down_shared_combine_q4g_f32", useNAX: useNAX, singleRowAlso: true)
            }
            if canSG && includeQ4G {
                appendSpec(into: &specs, useNAX ? "qwg_moe_nax_swiglu_q4g" : "qwg_moe_sg_swiglu_q4g",
                           useNAX: useNAX, clamps: swigluClamps)
            }
        }

        var effectiveContainers = containers
        if weightFormat.usesDenseAQKernels {
            let fmtKind: QWWeightView.ContainerKind = weightFormat.denseIsSHVQ
                ? .shvq(bits: weightFormat.bits, group: weightFormat.groupSize)
                : (weightFormat.isNativeAffine
                    ? .nativeAffine(bits: weightFormat.bits, group: weightFormat.groupSize)
                    : .rotatedHQ(bits: weightFormat.bits, group: weightFormat.groupSize))
            effectiveContainers.insert(fmtKind)
        }
        specs.append(contentsOf: requiredQuantContainerSpecs(
            halCaps: halCaps,
            containers: effectiveContainers,
            hasGDN: hasGDN,
            hasMoE: hasMoE,
            swigluClamps: swigluClamps,
            weightBasis: weightFormat.basis
        ))
        return specs
    }
}
