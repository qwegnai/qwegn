// QWNorm+PipelineSpecs.swift — Operator-owned Metal pipeline requirements for QWNorm.
import Foundation
import QWCore
import QWHAL

extension QWNorm {
    public static func requiredStandardSpecs(
        hasGatedNorm: Bool,
        hasMoE: Bool,
        swigluClamps: [QWSwiGLUClampSpec]
    ) -> [QWHalPipelineSpec] {
        var specs = [
            "qwg_add_bias_f16", "qwg_add_residual_f16", "qwg_add_residual_f32",
            "qwg_rmsnorm", "qwg_rmsnorm_f16", "qwg_rmsnorm_f32_in", "qwg_rmsnorm_from_rot",
            "qwg_rmsnorm_prologue_scale", "qwg_rmsnorm_residual", "qwg_rmsnorm_residual_f32",
            "qwg_rmsnorm_residual_moe", "qwg_rmsnorm_residual_moe_wide",
            "qwg_rmsnorm_residual_pscale", "qwg_rmsnorm_residual_wide",
        ].map { QWHalPipelineSpec(name: $0) }

        func appendClamped(_ name: String) {
            specs.append(QWHalPipelineSpec(name: name))
            for clamp in swigluClamps {
                specs.append(QWHalPipelineSpec(name: name, swigluClamp: clamp))
            }
        }
        appendClamped("qwg_silu_mul_f16")
        appendClamped("qwg_silu_mul_split_f16")
        appendClamped("qwg_swiglu_softcap_f16")
        if hasMoE {
            appendClamped("qwg_silu_mul_f32")
        }
        if hasGatedNorm {
            for name in [
                "qwg_gated_apply_down_f16", "qwg_gated_rmsnorm_f16",
                "qwg_gated_rmsnorm_sandwich_residual_f16", "qwg_gated_stage_g1_f16",
                "qwg_gated_stage_h_f16", "qwg_gated_stage_h_g1_f16",
            ] {
                specs.append(QWHalPipelineSpec(name: name))
            }
        }
        return specs
    }
}
