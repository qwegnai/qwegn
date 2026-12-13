// QWGDN+PipelineSpecs.swift — Operator-owned Metal pipeline requirements for QWGDN.
import Foundation
import QWHAL

extension QWGDNDecode {
    private static let specializedKernelNames: Set<String> = [
        "qwg_gdn_recurrent", "qwg_gdn_recurrent_k4",
        "qwg_gdn_recurrent_batch", "qwg_gdn_recurrent_batch_k4",
        "qwg_gdn_recurrent_rows", "qwg_gdn_recurrent_rows_k4",
        "qwg_gdn_prefill_norm",
    ]

    public static func requiredPipelineSpecs(
        hasKDA: Bool,
        gdnNormSigmoid: Bool?,
        gdnGateScale: Float?
    ) -> [QWHalPipelineSpec] {
        var specs = [
            "qwg_gdn_conv", "qwg_gdn_conv_headnorm", "qwg_gdn_conv_headnorm_batch",
            "qwg_gdn_conv_headnorm_rows", "qwg_gdn_conv_headnorm_t1",
            "qwg_gdn_conv_prep_batch_f32", "qwg_gdn_conv_prep_f32", "qwg_gdn_conv_prep_seq_f32", "qwg_gdn_conv_rotate",
            "qwg_gdn_norm_sigmoid_f32", "qwg_gdn_prefill_norm", "qwg_gdn_prefill_regres",
            "qwg_gdn_prefill_scan_hybrid",
            "qwg_gdn_prefill_solve", "qwg_gdn_recurrent", "qwg_gdn_recurrent_batch",
            "qwg_gdn_recurrent_batch_f32", "qwg_gdn_recurrent_batch_f32_k4", "qwg_gdn_recurrent_batch_k4",
            "qwg_gdn_recurrent_f32", "qwg_gdn_recurrent_f32_k4", "qwg_gdn_recurrent_k4", "qwg_gdn_recurrent_rows",
            "qwg_gdn_recurrent_rows_f32", "qwg_gdn_recurrent_rows_f32_k4", "qwg_gdn_recurrent_rows_k4",
            "qwg_gdn_recurrent_seq_f32", "qwg_gdn_replay_state", "qwg_gdn_rollback_rows",
        ].map { name -> QWHalPipelineSpec in
            specializedKernelNames.contains(name)
                ? QWHalPipelineSpec(name: name, gdnNormSigmoid: gdnNormSigmoid, gdnGateScale: gdnGateScale)
                : QWHalPipelineSpec(name: name)
        }
        if hasKDA {
            for name in ["qwg_kda_gates", "qwg_kda_gates_direct", "qwg_kda_gates_mma", "qwg_kda_gates_mr"] {
                specs.append(QWHalPipelineSpec(name: name))
            }
        }
        return specs
    }
}

extension QWShortConv {
    public static func requiredPipelineSpecs() -> [QWHalPipelineSpec] {
        [
            "qwg_shortconv_causal_f16",
            "qwg_shortconv_centered_f16",
            "qwg_shortconv_gated_causal_f16",
        ].map { QWHalPipelineSpec(name: $0) }
    }
}
