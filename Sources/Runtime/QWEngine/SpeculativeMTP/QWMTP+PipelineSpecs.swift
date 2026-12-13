// QWMTP+PipelineSpecs.swift — Operator-owned Metal pipeline requirements for SpeculativeMTP.
import Foundation
import QWCore
import QWHAL

extension QWMTPBatchedMLP {
    static func requiredMLPSpecs(
        includeAQ4: Bool,
        swigluClamps: [QWSwiGLUClampSpec] = []
    ) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = []
        func appendMLP(_ name: String, isAQ4: Bool, canClamp: Bool) {
            specs.append(QWHalPipelineSpec(name: name, isAQ4: isAQ4))
            if canClamp {
                for clamp in swigluClamps {
                    specs.append(QWHalPipelineSpec(name: name, isAQ4: isAQ4, swigluClamp: clamp))
                }
            }
        }
        let variants = includeAQ4 ? [false, true] : [false]
        for m in 2...8 {
            for isAQ4 in variants {
                appendMLP("qwm_mlp_gate_up_fwht32_m\(m)", isAQ4: isAQ4, canClamp: true)
                if m < 4 {
                    appendMLP("qwm_mlp_gate_up_m\(m)", isAQ4: isAQ4, canClamp: true)
                    appendMLP("qwm_mlp_down_m\(m)", isAQ4: isAQ4, canClamp: false)
                } else {
                    appendMLP("qwm_mlp_gate_up_rp_m\(m)", isAQ4: isAQ4, canClamp: true)
                    appendMLP("qwm_mlp_down_rp_m\(m)", isAQ4: isAQ4, canClamp: false)
                }
            }
        }
        return specs
    }

    static func requiredGDNProjectionSpecs(isAQ4: Bool) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = []
        for m in 2...8 {
            if m < 4 {
                specs.append(QWHalPipelineSpec(name: "qwm_gdn_projection_m\(m)", isAQ4: isAQ4))
            } else {
                specs.append(QWHalPipelineSpec(name: "qwm_gdn_projection_rp_m\(m)", isAQ4: isAQ4))
            }
        }
        return specs
    }

    static func requiredPipelineSpecs(
        hasGDN: Bool,
        includeBatchMLP: Bool,
        includeAQ4: Bool,
        swigluClamps: [QWSwiGLUClampSpec]
    ) -> [QWHalPipelineSpec] {
        var specs: [QWHalPipelineSpec] = []
        if includeBatchMLP {
            specs.append(contentsOf: requiredMLPSpecs(includeAQ4: includeAQ4, swigluClamps: swigluClamps))
        }
        if hasGDN {
            specs.append(contentsOf: requiredGDNProjectionSpecs(isAQ4: false))
            if includeAQ4 {
                specs.append(contentsOf: requiredGDNProjectionSpecs(isAQ4: true))
            }
        }
        return specs
    }
}

extension QWMTPDraftEncoder {
    static func requiredPipelineSpecs(needsMTP: Bool) -> [QWHalPipelineSpec] {
        var specs = [QWHalPipelineSpec(name: "qwg_mtp_argmax_target_checked")]
        if needsMTP {
            for name in [
                "qwg_mtp_argmax_checked", "qwg_mtp_embed_bf16",
                "qwg_mtp_head_gemv_q4g_argmax", "qwg_mtp_pre_fc_norm", "qwg_mtp_seed_kv",
            ] {
                specs.append(QWHalPipelineSpec(name: name))
            }
        }
        return specs
    }
}

extension QWDSparkDrafter {
    static func requiredPipelineSpecs(halCaps: QWDeviceCaps) -> [QWHalPipelineSpec] {
        var names = [
            "qwg_dspark_block_hca_attn", "qwg_dspark_confidence_dot",
            "qwg_dspark_markov_aq8_argmax", "qwg_dspark_markov_aq8_logits",
            "qwg_dspark_mhc_tap_mean", "qwg_dspark_swa_ctx_kv_write",
        ]
        if halCaps.isMetal4TensorCapable {
            names.append(contentsOf: [
                "qwg_dspark_block_hca_attn_nax",
                "qwg_hca_grouped_wo_a_nax_t16",
                "qwg_hca_grouped_wo_a_nax_t16_shvq4",
                "qwg_hca_grouped_wo_a_nax_t16_sub2",
            ])
        } else if halCaps.supportsSimdgroupMMA {
            names.append(contentsOf: [
                "qwg_dspark_block_hca_attn_sg",
                "qwg_dspark_block_hca_combine",
            ])
        }
        return names.map { QWHalPipelineSpec(name: $0) }
    }
}

extension QWEchoDraftEncoder {
    static func requiredPipelineSpecs() -> [QWHalPipelineSpec] {
        [QWHalPipelineSpec(name: "qwg_echo_stream_init_f16")]
    }
}
