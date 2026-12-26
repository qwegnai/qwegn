// QWModelDescriptor+ConfigEnvelope.swift — Decodable HF/Qwen config JSON schema.
import Foundation

extension QWModelDescriptor {
    internal final class ConfigEnvelope: Decodable {
        final class RopeParameters: Decodable {
            let mrope_section: [Int]?
            let mrope_interleaved: Bool?
            let rope_theta: Double?
            let partial_rotary_factor: Double?
            let type: String?
            let rope_type: String?
            let factor: Double?
            let original_max_position_embeddings: Int?
            let beta_fast: Double?
            let beta_slow: Double?
            let mscale: Double?
            let mscale_all_dim: Double?
            let llama_4_scaling_beta: Double?
            var full_attention: RopeParameters? = nil
            var sliding_attention: RopeParameters? = nil
            var deepseek_sparse_attention: RopeParameters? = nil
            var indexed_attention: RopeParameters? = nil
        }
        final class RopeScaling: Decodable {
            let type: String?
            let rope_type: String?
            let factor: Double?
            let original_max_position_embeddings: Int?
            let beta_fast: Double?
            let beta_slow: Double?
            let mscale: Double?
            let mscale_all_dim: Double?
        }
        final class RawMTPBlock: Decodable {
            let num_hidden_layers: Int?
            let layer_types: [String]?
            let depth: Int?
            let norm_strategy: String?
            let is_moe: Bool?
            let shortcut_moe: Bool?
            let nope: String?
            let index_topk: Int?
            let index_n_heads: Int?
            let index_head_dim: Int?
            let indexer_norm_eps: Double?
        }
        final class VisionConfig: Decodable {
            let depth: Int?
            var num_hidden_layers: Int? = nil
            let hidden_size: Int?
            let num_heads: Int?
            var num_attention_heads: Int? = nil
            let intermediate_size: Int?
            let patch_size: Int?
            let temporal_patch_size: Int?
            let spatial_merge_size: Int?
            let num_position_embeddings: Int?
            var num_patches: Int? = nil
            let out_hidden_size: Int?
            let image_size: Int?
            let rms_norm_eps: Double?
            var norm_eps: Double? = nil
            var layer_norm_eps: Double? = nil
            let hidden_act: String?
            let model_type: String?
            var disable_merger_proj: Bool? = nil
            var num_key_value_heads: Int? = nil
            var layer_types: [String]? = nil
            var conv_kernel_size: Int? = nil
            var downsample_factor: Int? = nil
            var out_dim: Int? = nil
            var rope_theta: Double? = nil
            var rope_parameters: RopeParameters? = nil
            var max_image_size: Int? = nil
            var adapter_bias: Bool? = nil
            var projector_gelu_tanh_approximate: Bool? = nil
            var add_pre_mm_projector_layer_norm: Bool? = nil
            var pos_emb_height: Int? = nil
            var pos_emb_width: Int? = nil
            var patch_temporal: Int? = nil
            var merge_size: Int? = nil
            var use_ij_pos_encoding: Bool? = nil
            var video_compression_ratio: Int? = nil
            var downsample_ratio: Int? = nil
            var max_image_tokens: Int? = nil
            var min_pixels: Int? = nil
            var max_wh_ratio: Int? = nil
        }
        struct GenerationConfig: Decodable {
            let eos_token_id: JSONIntOrList?
            let pad_token_id: Int?
        }
        struct RawLoopSettings: Decodable {
            let start: Int?
            let end: Int?
            let eval_count: Int?
            let counts: [Int]?
        }
        struct RawMHCConfig: Decodable {
            let start: Int?
            let end: Int?
            let streams: Int?
            let iterations: Int?
            let fixed_identity: Bool?
            let pre_scale: Float?
        }
        enum MHCValue: Decodable {
            case flag(Bool)
            case config(RawMHCConfig)

            init(from decoder: Decoder) throws {
                let c = try decoder.singleValueContainer()
                if let b = try? c.decode(Bool.self) {
                    self = .flag(b)
                    return
                }
                self = .config(try c.decode(RawMHCConfig.self))
            }
        }
        struct RawLinearAttnConfig: Decodable {
            let Linear_type: String?
            let linear_type: String?
            let num_heads: Int?
            let head_dim: Int?
            let short_conv_kernel_size: Int?
            let gate_lower_bound: Float?
            let low_rank_dim: Int?
        }
        final class Text: Decodable {
            var model_type: String? = nil
            let hidden_size: Int
            let vocab_size: Int
            let num_hidden_layers: Int
            var layer_types: [String]? = nil
            var layer_group_size: Int? = nil
            var compress_ratios: [Int]? = nil
            var full_attention_interval: Int? = nil
            var full_attention_layers: [Int]? = nil
            var dense_attention_layers: [Int]? = nil
            var rms_norm_eps: Double? = nil
            var norm_eps: Double? = nil
            var layer_norm_eps: Double? = nil
            var block_norm_eps: Double? = nil
            var norm_bias: Bool? = nil
            var norm_type: String? = nil
            var indexer_norm_type: String? = nil
            var layernorm_type: String? = nil
            var layernorm_gating_weight: Float? = nil
            var use_sandwich_norm: Bool? = nil
            var conv_L_cache: Int? = nil
            var conv_bias: Bool? = nil
            var block_auto_adjust_ff_dim: Bool? = nil
            var block_ffn_dim_multiplier: Double? = nil
            var block_multiple_of: Int? = nil
            var global_rope_theta: Double? = nil
            var local_rope_theta: Double? = nil
            var local_attention: Int? = nil
            var global_attn_every_n_layers: Int? = nil
            var classifier_pooling: String? = nil
            var id2label: [String: String]? = nil
            var num_labels: Int? = nil
            var pad_token_id: Int? = nil
            var bos_token_id: Int? = nil
            var max_position_embeddings: Int? = nil
            var model_max_length: Int? = nil
            let num_attention_heads: Int
            var num_key_value_heads: Int? = nil
            var architectures: [String]? = nil
            var head_dim: Int? = nil
            var attention_head_size: Int? = nil
            var qk_head_dim: Int? = nil
            var attention_variant: String? = nil
            var block_sparse_gqa_indexer_n_heads: Int? = nil
            var block_sparse_gqa_indexer_head_dim: Int? = nil
            var block_sparse_gqa_block_size: Int? = nil
            var block_sparse_gqa_prefix_window_size: Int? = nil
            var block_sparse_gqa_local_window_size: Int? = nil
            var block_sparse_gqa_num_remote_blocks: Int? = nil
            var qk_layernorm: Bool? = nil
            var use_qk_norm: Bool? = nil
            var qk_norm: Bool? = nil
            var attention_bias: Bool? = nil
            var qkv_bias: Bool? = nil
            var mlp_bias: Bool? = nil
            var output_router_logits: Bool? = nil
            var qk_nope_head_dim: Int? = nil
            var qk_rope_head_dim: Int? = nil
            var v_head_dim: Int? = nil
            var kv_lora_rank: Int? = nil
            var q_lora_rank: Int? = nil
            var o_groups: Int? = nil
            var o_lora_rank: Int? = nil
            var sliding_window: Int? = nil
            var use_sliding_window: Bool? = nil
            var max_window_layers: Int? = nil
            var sliding_window_pattern: Int? = nil
            var original_max_position_embeddings: Int? = nil
            var mla_use_nope: Bool? = nil
            var use_mla_nope: Bool? = nil
            var use_mla: Bool? = nil
            var partial_rotary_factor: Double? = nil
            var rotary_percent: Double? = nil
            var rotary_dim: Int? = nil
            let rope_theta: Double?
            var compress_rope_theta: Double? = nil
            var rope_parameters: RopeParameters? = nil
            var rope_scaling: RopeScaling? = nil
            var rope_type: String? = nil
            var hca_rope_type: String? = nil
            var rope_interleave: Bool? = nil
            let output_gate_type: String?
            var attn_output_gate: Bool? = nil
            var use_gated_attn: Bool? = nil
            var gated_attention: Bool? = nil
            var gated_attention_proj_granularity_type: String? = nil
            var use_mla_scaling_factor: Bool? = nil
            var use_attn_merger: Bool? = nil
            var use_vha_attention: Bool? = nil
            var add_full_attention_sink_bias: Bool? = nil
            var gated_attn_use_q_lora: Bool? = nil
            var hybrid_mla_attention: String? = nil
            var hybrid_mla_num_attention_heads: Int? = nil
            var hybrid_mla_q_lora_rank: Int? = nil
            var hybrid_mla_kv_lora_rank: Int? = nil
            var hybrid_mla_qk_nope_head_dim: Int? = nil
            var hybrid_mla_qk_rope_head_dim: Int? = nil
            var hybrid_mla_v_head_dim: Int? = nil
            var use_fast_hadamard: Bool? = nil
            var mqa_split_kv_b_proj: Bool? = nil
            var linear_key_head_dim: Int? = nil
            var linear_num_key_heads: Int? = nil
            var linear_num_value_heads: Int? = nil
            var linear_value_head_dim: Int? = nil
            var linear_conv_kernel_dim: Int? = nil
            var linear_attention_type: String? = nil
            var linear_gating_type: String? = nil
            var linear_sigmoid_gate_scale: Float? = nil
            var linear_attn_o_norm_eps: Double? = nil
            var num_kv_heads_for_linear_attn: Int? = nil
            var short_conv_kernel_size: Int? = nil
            var no_kda_lora: Bool? = nil
            var use_kda_lora: Bool? = nil
            var kda_safe_gate: Bool? = nil
            var kda_lower_bound: Float? = nil
            var linear_silu: Bool? = nil
            var linear_attn_config: RawLinearAttnConfig? = nil
            var num_experts: Int? = nil
            var n_routed_experts: Int? = nil
            var num_experts_per_tok: Int? = nil
            var moe_intermediate_size: Int? = nil
            var moe_latent_size: Int? = nil
            var latent_moe_use_norm: Bool? = nil
            var shared_expert_intermediate_size: Int? = nil
            var moe_shared_expert_intermediate_size: Int? = nil
            var n_shared_experts: Int? = nil
            var num_shared_experts: Int? = nil
            var moe_shared_expert_gate: Bool? = nil
            var use_shared_expert_gate: Bool? = nil
            var use_shared_expert_sigmoid: Bool? = nil
            var moe_split_feature_routing: Bool? = nil
            var moe_router_enable_expert_bias: Bool? = nil
            var n_group: Int? = nil
            var topk_group: Int? = nil
            var first_k_dense_replace: Int? = nil
            var mlp_only_layers: [Int]? = nil
            var decoder_sparse_step: Int? = nil
            var moe_layer_freq: Int? = nil
            var routed_scaling_factor: Float? = nil
            var routed_scaling_factor_learnable: Bool? = nil
            var scoring_func: String? = nil
            var score_function: String? = nil
            var router_score_function: String? = nil
            var topk_method: String? = nil
            var mlp_clamp: Bool? = nil
            var swiglu_limit: Float? = nil
            var swiglu_limits: Float? = nil
            var expert_swiglu_limit_list: [Float]? = nil
            var share_expert_swiglu_limit_list: [Float]? = nil
            var norm_topk_prob: Bool? = nil
            var hidden_act: String? = nil
            var hidden_activation: String? = nil
            var activation_situ_beta: Float? = nil
            var activation_situ_linear_beta: Float? = nil
            var indexer_budget: Int? = nil
            var index_topk: Int? = nil
            var indexer_compress_ratio: Int? = nil
            var index_kpool: Int? = nil
            var indexer_head_dim: Int? = nil
            var index_head_dim: Int? = nil
            var indexer_kv_heads: Int? = nil
            var indexer_n_heads: Int? = nil
            var index_n_heads: Int? = nil
            var index_kpool_compress: Bool? = nil
            var compressed_indexer_num_attention_heads: Int? = nil
            var compressed_indexer_head_dim: Int? = nil
            var compressed_indexer_compress_ratio: Int? = nil
            var compressed_indexer_group_topk: Int? = nil
            var compressed_indexer_candidate_topk: Int? = nil
            var index_kpool_always_select_tail: Bool? = nil
            var index_share_for_mtp_iteration: Bool? = nil
            var indexer_rope_interleave: Bool? = nil
            var kv_source_layer_ids: [Int]? = nil
            var index_source_layer_ids: [Int]? = nil
            var candidate_source_layer_id: Int? = nil
            var candidate_topk_blocks: Int? = nil
            var candidate_block_size: Int? = nil
            var engram_layer_ids: [Int]? = nil
            var engram_num_embeddings: [Int]? = nil
            var engram_max_ngram_size: Int? = nil
            var engram_vocab_size: JSONIntOrList? = nil
            var engram_n_heads: Int? = nil
            var engram_head_dim: Int? = nil
            var engram_pad_token_id: Int? = nil
            var engram_pad_id: Int? = nil
            var engram_compressed_vocab_size: Int? = nil
            var engram_n_embed_per_ngram: Int? = nil
            var engram_n_head_per_ngram: Int? = nil
            var engram_layer_head_vocab_sizes: [String: [[Int]]]? = nil
            var engram_seed: Int? = nil
            var ple_layer_head_vocab_sizes: [String: [[Int]]]? = nil
            var ple_embed_dim_per_ngram: Int? = nil
            var ple_lookup_table_size: Int? = nil
            var ple_pad_id: Int? = nil
            var num_local_experts: Int? = nil
            var moe_hidden_size: Int? = nil
            var routed_expert_hidden_size: Int? = nil
            var mlp_layer_types: [String]? = nil
            var enable_ihc: Bool? = nil
            var hc_magnitude: Float? = nil
            var learnable_sink: Bool? = nil
            var learnable_sink_init: Float? = nil
            var gated_mla: Bool? = nil
            var gating_type: String? = nil
            var sandwich_norm: Bool? = nil
            var moe_router_use_sigmoid: Bool? = nil
            var swa_num_attention_heads: Int? = nil
            var swa_qk_head_dim: Int? = nil
            var swa_qk_nope_head_dim: Int? = nil
            var swa_qk_rope_head_dim: Int? = nil
            var swa_v_head_dim: Int? = nil
            var use_compressed_indexer: Bool? = nil
            var use_dsa: Bool? = nil
            var hc_count: Int? = nil
            var hc_lowrank: Int? = nil
            var enable_hyper_connections: Bool? = nil
            var num_residual_streams: Int? = nil
            var mhc_sinkhorn_iterations: Int? = nil
            var hc_mult: Int? = nil
            var hc_sinkhorn_iters: Int? = nil
            var hc_eps: Float? = nil
            var ple_layer_ids: [Int]? = nil
            var ple_embed_dim: Int? = nil
            var ple_conv_kernel_size: Int? = nil
            var ngram_size: Int? = nil
            var heads_per_ngram: Int? = nil
            var ngram_vocab_size_base: Int? = nil
            var make_ngram_vocab_size_divisible_by: Int? = nil
            var split_ngram_parts: Int? = nil
            var enable_qwen4_ple: Bool? = nil
            var enable_qwen4_qsa: Bool? = nil
            var seed: Int? = nil
            let mtp_num_hidden_layers: Int?
            var num_mtp_layers: Int? = nil
            var num_nextn_predict_layers: Int? = nil
            var mtp_num_layers: Int? = nil
            var mtp_layer_types: [String]? = nil
            var mtp: RawMTPBlock? = nil
            var nextn_is_sparse: Bool? = nil
            var nextn_is_linear: Bool? = nil
            let mtp_use_dedicated_embeddings: Bool?
            var mtp_shared_last_layer: Bool? = nil
            var final_logit_softcapping: Float? = nil
            var post_norm_eps: Double? = nil
            var qk_scale_factor: Double? = nil
            var output_multiplier: Double? = nil
            var layer_rope_theta: [Double]? = nil
            var dspark_block_size: Int? = nil
            var dspark_markov_rank: Int? = nil
            var dspark_noise_token_id: Int? = nil
            var dspark_target_layer_ids: [Int]? = nil
            var dspark_num_hidden_layers: Int? = nil
            var dspark_sliding_window: Int? = nil
            var dspark_rope_theta: Double? = nil
            var dspark_n_routed_experts: Int? = nil
            var dspark_num_experts_per_tok: Int? = nil
            var dspark_capture_before_layer: Bool? = nil
            var enable_confidence_head: Bool? = nil
            var multimax: String? = nil
            var tie_word_embeddings: Bool? = nil
            var eos_token_id: JSONIntOrList? = nil
            var intermediate_size: Int? = nil           // dense models / first_k_dense_replace
            var quantization: QWQuantizationSpec? = nil
            var quantization_config: QWQuantizationSpec? = nil
            var loop_settings: RawLoopSettings? = nil
            var num_loops: Int? = nil
            var loop_loss_weights: [Double]? = nil
            var skip_loop_final_norm: Bool? = nil
            var mhc: MHCValue? = nil
            var is_causal: Bool? = nil
            var mask_token_id: Int? = nil
            var state_end_token_id: Int? = nil
            var ffn_layer_types: [String]? = nil
            var hybrid_layer_pattern: String? = nil
            var wide_residual_max_forget: Float? = nil
            var activation_tanh_clamp_scale: Float? = nil
            var squared_relu_tanh_clamp_scale: Float? = nil
            var linear_num_householder: Int? = nil
            var linear_decay_lower_bound: Float? = nil
            var shortcut_moe_pos1: Bool? = nil
            var router_bias_space: String? = nil
            var use_load_balancing_bias: Bool? = nil
            var unemb_logits_in_fp32: Bool? = nil
            var nope: String? = nil
            var indexer_norm_eps: Double? = nil
            var index_topk_pattern: [String]? = nil
        }
        let text_config: Text?
        let llm_config: Text?
        let vision_config: VisionConfig?
        let generation_config: GenerationConfig?
        let eos_token_id: JSONIntOrList?
        let max_position_embeddings: Int?
        let model_max_length: Int?
        let quantization: QWQuantizationSpec?
        let quantization_config: QWQuantizationSpec?
        let image_token_id: Int?
        let image_break_token_id: Int?
        let image_end_token_id: Int?
        let video_token_id: Int?
        let vision_start_token_id: Int?
        let vision_end_token_id: Int?
        let model_type: String?
        let architectures: [String]?
        let tie_word_embeddings: Bool?
        let original_max_position_embeddings: Int?
        let mrope_section: [Int]?
        let loop_settings: RawLoopSettings?
        let num_loops: Int?
        let loop_loss_weights: [Double]?
        let skip_loop_final_norm: Bool?
        let mhc: MHCValue?
        let max_length: Int?
        let image_text_length: Int?
        let audio_text_length: Int?
        let head_layers: Int?
        let temperatures: [String: Double]?
        let pad_token_id: Int?
        let bos_token_id: Int?
        let d1_codes: Int?
        let d1_attention: String?
        let d1_numbers: Bool?
        let d1_set_size: Int?
        let d1_vision_max_pixels: Int?
        let projector_hidden_size: Int?
        let out_hidden_size: Int?
        let projector_hidden_act: String?
        let projector_layer_norm_eps: Double?
        let projector_bias: Bool?
        let auto_map: [String: String]?
        let id2label: [String: String]?
        let classifier_pooling: String?
        let num_labels: Int?
        let qwegn_companion_qwp: String?
        let qwegn_ple_source_dir: String?
        let num_mtp_layers: Int?
        let mtp_layer_types: [String]?
        let mtp: RawMTPBlock?
        let is_causal: Bool?
        let mask_token_id: Int?
        let state_end_token_id: Int?
    }

}
