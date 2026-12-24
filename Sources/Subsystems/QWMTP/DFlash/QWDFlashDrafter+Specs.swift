// QWDFlashDrafter+Specs.swift — Pipeline specification planning for DFlash2 / DSpine drafters.
import Foundation
import QWAlloc
import QWCore
import QWGEMM
import QWHAL

extension QWDFlashDrafter {
    public static func requiredPipelineSpecs(
        config: QWDFlashConfig,
        geometry: QWModelGeometry,
        halCaps: QWDeviceCaps,
        drafterContainers: Set<QWWeightView.ContainerKind>,
        drafterRotated: Bool,
        headRotated: Bool
    ) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = []
        func dflashSpec(_ name: String, dualBasis: Bool = false) -> QWHalPipelineSpec {
            dualBasis
                ? QWHalPipelineSpec(name: name, fcDrafterRotated: drafterRotated, fcHeadRotated: headRotated)
                : QWHalPipelineSpec(name: name)
        }

        specs.append(dflashSpec("qwg_dflash_capture_target_hidden", dualBasis: true))
        specs.append(dflashSpec("qwg_dflash_capture_hc_hidden", dualBasis: true))
        specs.append(dflashSpec("qwg_dflash_stage_prop_bf16"))
        specs.append(dflashSpec("qwg_dflash_pack_bf16_taps", dualBasis: true))
        specs.append(dflashSpec("qwg_dflash_rmsnorm", dualBasis: true))
        specs.append(dflashSpec("qwg_dflash_f16_gemv_batched"))
        if config.convKernelSize > 0 {
            for m in 1...3 {
                specs.append(dflashSpec("qwg_gemv_bf16_rows2_m\(m)"))
            }
            if halCaps.supportsSimdgroupMMA {
                specs.append(dflashSpec(halCaps.isMetal4TensorCapable ? "qwg_gemm_bf16_nax_bm32" : "qwg_gemm_bf16_sg_bm32"))
                specs.append(dflashSpec(halCaps.isMetal4TensorCapable ? "qwg_gemm_bf16_nax_bm64" : "qwg_gemm_bf16_sg_bm64"))
            }
        }
        specs.append(dflashSpec("qwg_dflash_conv_apply", dualBasis: true))
        let isD256 = !config.isMLA && config.headDim == 256
        specs.append(dflashSpec(isD256 ? "qwg_dflash_rope_kv_ctx_d256" : "qwg_dflash_rope_kv_ctx"))
        specs.append(dflashSpec(isD256 ? "qwg_dflash_rope_qk_prop_d256" : "qwg_dflash_rope_qk_prop"))
        if config.isMLA {
            specs.append(dflashSpec("qwg_dflash_gated_rmsnorm", dualBasis: true))
            specs.append(dflashSpec("qwg_dflash_gated_rmsnorm_sandwich", dualBasis: true))
            specs.append(dflashSpec("qwg_dflash_mla_kv_ctx_prep", dualBasis: true))
            specs.append(dflashSpec("qwg_dflash_mla_latent_prep", dualBasis: true))
            specs.append(dflashSpec("qwg_dflash_mla_q_absorb"))
            specs.append(dflashSpec("qwg_dflash_mla_q_absorb_sub2"))
            specs.append(dflashSpec("qwg_dflash_mla_attn"))
            specs.append(dflashSpec("qwg_dflash_mla_proj_uv_gate", dualBasis: true))
            specs.append(dflashSpec("qwg_dflash_mla_proj_uv_gate_sub2", dualBasis: true))
        } else {
            specs.append(dflashSpec(isD256 ? "qwg_dflash_attn_d256" : "qwg_dflash_attn", dualBasis: true))
            specs.append(dflashSpec(isD256 ? "qwg_dflash_attn_split_d256" : "qwg_dflash_attn_split"))
            if halCaps.isMetal4TensorCapable && !isD256 {
                specs.append(dflashSpec("qwg_dflash_attn_nax_split_d128"))
            }
            specs.append(dflashSpec("qwg_dflash_attn_combine", dualBasis: true))
        }
        specs.append(dflashSpec("qwg_dflash_top16_stage1"))
        specs.append(dflashSpec("qwg_dflash_top16_stage2"))
        specs.append(dflashSpec("qwg_dflash_selector_greedy"))
        specs.append(dflashSpec("qwg_dflash_selector_stochastic"))
        specs.append(dflashSpec("qwg_gemv_q4g_dx_h16_t4"))
        if halCaps.supportsSimdgroupMMA {
            specs.append(dflashSpec(halCaps.isMetal4TensorCapable ? "qwg_gemm_q4g_h16" : "qwg_gemm_q4g_sg"))
            if halCaps.isMetal4TensorCapable {
                specs.append(dflashSpec("qwg_gemm_q4g_nax_f32"))
            }
        }
        specs.append(dflashSpec("qwg_dflash_silu_mul_f16", dualBasis: true))

        if config.isDSpine {
            for name in [
                "qwg_dspine_bridge_state", "qwg_dspine_bridge_write_add",
                "qwg_dspine_refine_code_to_msg", "qwg_dspine_refine_write",
                "qwg_dspine_refine_scores", "qwg_dspine_refine_scores_sub2",
                "qwg_dspine_refine_chain", "qwg_dspine_refine_chain_stochastic",
            ] {
                specs.append(dflashSpec(name))
            }
            if headRotated != drafterRotated {
                specs.append(QWHalPipelineSpec(name: "qwg_dspine_refine_scores", tile16DirectBias: headRotated))
            }
        }

        let hasIncumbent = drafterContainers.contains { $0.isIncumbentContainer }
        let needsAQ4 = drafterContainers.contains {
            !$0.isIncumbentContainer && !$0.isSHVQ && $0.bits == 4 && $0.groupSize == 32
        }
        if !drafterContainers.isEmpty {
            if hasIncumbent {
                specs.append(dflashSpec("qwg_gemv_q4g_f32_v4"))
            }
            for m in 2...8 {
                if hasIncumbent {
                    specs.append(QWHalPipelineSpec(name: "qwm_mlp_gate_up_fwht32_m\(m)"))
                    if m < 4 { specs.append(QWHalPipelineSpec(name: "qwm_mlp_down_m\(m)")) }
                    else { specs.append(QWHalPipelineSpec(name: "qwm_mlp_down_rp_m\(m)")) }
                    if !halCaps.isMetal4TensorCapable {
                        let headName = m >= 4 ? "qwg_head_q4g_rp_m\(m)" : "qwg_head_q4g_m\(m)"
                        specs.append(QWHalPipelineSpec(name: headName, isAQ4: false))
                    }
                }
                if needsAQ4 {
                    specs.append(QWHalPipelineSpec(name: "qwm_mlp_gate_up_fwht32_m\(m)", isAQ4: true))
                    if m < 4 { specs.append(QWHalPipelineSpec(name: "qwm_mlp_down_m\(m)", isAQ4: true)) }
                    else { specs.append(QWHalPipelineSpec(name: "qwm_mlp_down_rp_m\(m)", isAQ4: true)) }
                    if !halCaps.isMetal4TensorCapable {
                        let headName = m >= 4 ? "qwg_head_q4g_rp_m\(m)" : "qwg_head_q4g_m\(m)"
                        specs.append(QWHalPipelineSpec(name: headName, isAQ4: true))
                    }
                }
            }
        }
        for kind in drafterContainers {
            if kind.isSWAR {
                let clamps = config.swigluLimit > 0
                    ? [QWSwiGLUClampSpec(limit: config.swigluLimit, postSilu: false)]
                    : []
                specs.append(contentsOf: QWGemmSWAR.requiredSpecs(
                    bits: kind.bits, useNAX: halCaps.isMetal4TensorCapable, swigluClamps: clamps, swigluRotated: drafterRotated
                ))
                continue
            }
            if kind.isInt8NAX {
                let clamps = config.swigluLimit > 0
                    ? [QWSwiGLUClampSpec(limit: config.swigluLimit, postSilu: false)]
                    : []
                specs.append(contentsOf: QWGemmW4A8.requiredSpecs(
                    group: kind.groupSize, bits: kind.bits, useNAX: halCaps.isMetal4TensorCapable,
                    swigluClamps: clamps, tile16DirectBias: kind.isRotated, swigluRotated: kind.isRotated
                ))
                continue
            }
            let b = kind.bits; let g = kind.groupSize; let shvq = kind.isSHVQ
            if !kind.isIncumbentContainer {
                if let n = QWGemmAQ.kernelName(bits: b, group: g, isSHVQ: shvq) {
                    specs.append(dflashSpec(n))
                    specs.append(QWHalPipelineSpec(name: n, aqSingleRow: true))
                }
                if let n = QWGemmAQ.f32V4KernelName(bits: b, group: g, isSHVQ: shvq) {
                    specs.append(dflashSpec(n))
                    specs.append(QWHalPipelineSpec(name: n, aqSingleRow: true))
                    specs.append(QWHalPipelineSpec(name: n, aqRowBucket: 2))
                    specs.append(QWHalPipelineSpec(name: n, aqRowBucket: 4))
                }
                if let n = QWGemmAQ.f32BMKernelName(bits: b, group: g, isSHVQ: shvq) {
                    specs.append(dflashSpec(n))
                }
                if let n = QWGemmAQ.decodeKernelName(bits: b, group: g, isSHVQ: shvq) {
                    specs.append(dflashSpec(n))
                    specs.append(QWHalPipelineSpec(name: n, aqSingleRow: true))
                }
                if let n = QWGemmAQ.decodeM4KernelName(bits: b, group: g, isSHVQ: shvq) { specs.append(dflashSpec(n)) }
                if let n = QWGemmAQ.siluPairKernelName(bits: b, group: g, isSHVQ: shvq) {
                    specs.append(dflashSpec(n))
                    specs.append(QWHalPipelineSpec(name: n, aqSingleRow: true))
                }
                if halCaps.supportsSimdgroupMMA {
                    let useNAX = halCaps.isMetal4TensorCapable
                    if let n = QWGemmAQ.f32BM32KernelName(bits: b, group: g, isSHVQ: shvq) {
                        specs.append(dflashSpec(n))
                    }
                    if let n = QWGemmAQ.gemmKernelName(bits: b, group: g, isSHVQ: shvq, useNAX: useNAX) {
                        specs.append(dflashSpec(n))
                    }
                    if let n = QWGemmAQ.naxF32KernelName(bits: b, group: g, isSHVQ: shvq, useNAX: useNAX) {
                        specs.append(dflashSpec(n))
                    }
                    if useNAX, let n = QWGemmAQ.naxTG16F32KernelName(bits: b, group: g, isSHVQ: shvq) {
                        specs.append(dflashSpec(n))
                    }
                    if let n = QWGemmAQ.swigluGemmKernelName(bits: b, group: g, isSHVQ: shvq, useNAX: useNAX) {
                        specs.append(dflashSpec(n))
                    }
                }
            } else {
                specs.append(dflashSpec("qwg_gemv_q4g_silu_pair_dx_h16"))
                specs.append(dflashSpec("qwg_gemv_q4g_dx_h16_dual_t4"))
                if halCaps.supportsSimdgroupMMA {
                    specs.append(dflashSpec(halCaps.isMetal4TensorCapable ? "qwg_gemm_q4g_h16_swiglu" : "qwg_gemm_q4g_sg_swiglu"))
                }
            }
        }
        return specs
    }
}
