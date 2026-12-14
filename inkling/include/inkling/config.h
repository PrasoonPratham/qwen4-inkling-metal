#pragma once

#include <cstdint>
#include <string>
#include <vector>

#ifndef INKLING_DEFAULT_SHADERS_DIR
#define INKLING_DEFAULT_SHADERS_DIR "shaders"
#endif

namespace inkling {

struct LoopConfig {
    int32_t core_start = 6;
    int32_t core_end = 18;
    int32_t num_passes = 3;
    int32_t gate_rank = 64;
    bool is_varloop = false;
};

struct MtpConfig {
    int32_t hidden_size = 2304;
    int32_t num_hidden_layers = 3;
    int32_t num_attention_heads = 24;
    int32_t num_key_value_heads = 8;
    int32_t head_dim = 128;
    int32_t intermediate_size = 9216;
    int32_t max_position_embeddings = 1048576;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    std::vector<int32_t> local_layer_ids = {0, 2};
    int32_t sliding_window_size = 1024;
    int32_t block_size = 8;
    int32_t markov_rank = 256;
    std::string markov_head_type = "rnn_hidden";
    std::vector<int32_t> target_layer_ids = {5, 23, 41, 48};
    bool has_confidence_head = false;
    bool sample_from_anchor = false;
    float final_logit_softcapping = 30.0f;

    bool is_local_layer(int32_t idx) const {
        for (int32_t id : local_layer_ids) {
            if (id == idx) return true;
        }
        return false;
    }
};

struct InklingConfig {
    std::string model_type = "inkling2_loop";
    int32_t hidden_size = 2304;
    int32_t num_hidden_layers = 24;
    int32_t vocab_size = 201024;
    int32_t unpadded_vocab_size = 200058;
    int32_t max_position_embeddings = 1048576;
    float rms_norm_eps = 1e-6f;

    // Attention
    int32_t num_attention_heads = 24;
    int32_t num_key_value_heads = 8;
    int32_t head_dim = 128;
    int32_t swa_num_attention_heads = 24;
    int32_t swa_num_key_value_heads = 8;
    int32_t swa_head_dim = 128;
    int32_t sliding_window_size = 1024;
    std::vector<int32_t> local_layer_ids = {
        0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22
    };
    int32_t d_rel = 16;
    int32_t rel_extent = 1024;
    int32_t log_scaling_n_floor = 8192;
    float log_scaling_alpha = 0.1f;
    int32_t sconv_kernel_size = 4;
    bool use_value_norm_no_gamma = true;
    float qk_l2_clip_threshold = 22.627416997969522f;
    float rel_l2_clip_threshold = 8.0f;

    // Block Attention Residuals
    int32_t n_layers_per_attn_res_block = 6;
    bool attn_res_normalize_values = true;

    // MoE
    int32_t n_routed_experts = 128;
    int32_t num_experts_per_tok = 8;
    int32_t n_shared_experts = 0;
    int32_t intermediate_size = 1152;
    float mlp_gate_softcap = 4.0f;
    float mlp_up_softcap = 25.0f;
    float route_scale = 8.0f;
    bool use_gate_bias = true;

    // Logits & Tokens
    float final_logit_softcapping = 30.0f;
    int32_t eos_token_id = 200006; // <|content_model_end_sampling|>
    int32_t pad_token_id = 199999; // <|endoftext|>
    std::vector<int32_t> eos_token_ids = {200006, 199999};

    // Looped core + DSpark drafter
    LoopConfig loop_config{};
    MtpConfig mtp_config{};

    bool is_sliding_physical(int32_t phys_idx) const {
        for (int32_t id : local_layer_ids) {
            if (id == phys_idx) return true;
        }
        return false;
    }

    bool is_global_physical(int32_t phys_idx) const {
        return !is_sliding_physical(phys_idx);
    }

    bool is_core_physical(int32_t phys_idx) const {
        return phys_idx >= loop_config.core_start && phys_idx < loop_config.core_end;
    }

    int32_t num_logical_layers() const {
        int32_t core = loop_config.core_end - loop_config.core_start;
        return num_hidden_layers + (loop_config.num_passes - 1) * core;
    }

    std::vector<int32_t> layer_indices() const {
        std::vector<int32_t> out;
        out.reserve(static_cast<size_t>(num_logical_layers()));
        for (int32_t i = 0; i < loop_config.core_start; ++i) {
            out.push_back(i);
        }
        for (int32_t p = 0; p < loop_config.num_passes; ++p) {
            for (int32_t i = loop_config.core_start; i < loop_config.core_end; ++i) {
                out.push_back(i);
            }
        }
        for (int32_t i = loop_config.core_end; i < num_hidden_layers; ++i) {
            out.push_back(i);
        }
        return out;
    }

    std::vector<bool> logical_global_mask() const {
        auto idx = layer_indices();
        std::vector<bool> mask;
        mask.reserve(idx.size());
        for (int32_t phys : idx) {
            mask.push_back(is_global_physical(phys));
        }
        return mask;
    }
};

// Load target config.json into InklingConfig. Returns false on error and fills err.
bool load_inkling_config(const std::string& config_json_path, InklingConfig& out, std::string* err = nullptr);

struct RuntimeOptions {
    std::string model_dir =
        "/Users/prasoonpratham/.cache/lm-studio/models/lmstudio-community/Inkling-2-Mini-MLX-8bit";
    std::string dspark_gguf_path =
        "/Users/prasoonpratham/.cache/lm-studio/models/unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf";
    std::string shaders_dir = INKLING_DEFAULT_SHADERS_DIR;

    int32_t max_context = 1048576;
    int32_t max_new_tokens = 1024;

    bool dspark_enabled = true;
    bool dspark_dynhorizon = true;
    int32_t dspark_max_draft = 7; // 1..7

    std::string kv_dtype = "bf16"; // "bf16" or "fp8"

    // Sampling (temperature <= 0.0f means deterministic greedy argmax)
    float temperature = 0.0f;
    float top_p = 0.95f;
    int32_t top_k = 20;
    uint64_t seed = 42;

    // Chat formatting
    bool enable_thinking = false;
    std::string reasoning_effort = "0.0";

    // Benchmark & verification modes
    bool bench = false;
    int32_t bench_prompt_len = 512;
    int32_t bench_gen_len = 128;
    int32_t long_context_test_len = 0; // >0 runs needle-in-a-haystack + speed test at N tokens
    bool gpu_timings = false;
    bool verbose = false;
};

struct StageTimings {
    double embed_ms = 0.0;
    double attn_ms = 0.0;
    double sconv_ms = 0.0;
    double attn_res_ms = 0.0;
    double loop_ctrl_ms = 0.0;
    double moe_ms = 0.0;
    double lm_head_ms = 0.0;
    // Finer decode-path breakdown (subsets of attn_ms / moe_ms, filled only when profiling)
    double attn_proj_ms = 0.0;
    double attn_core_ms = 0.0;
    double attn_o_ms = 0.0;
    double moe_route_ms = 0.0;
    double dspark_draft_ms = 0.0;
    double dspark_verify_ms = 0.0;
    double total_gpu_ms = 0.0;
};

struct GenerationStats {
    int32_t prompt_tokens = 0;
    int32_t generated_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tok_per_s = 0.0;
    double decode_tok_per_s = 0.0;
    double effective_bandwidth_gb_s = 0.0;

    bool dspark_active = false;
    uint64_t dspark_steps = 0;
    uint64_t dspark_drafted = 0;
    uint64_t dspark_accepted = 0;
    double dspark_accept_rate = 0.0;
    double mean_tokens_per_step = 1.0;
    double avg_horizon = 1.0;

    StageTimings stages{};
};

} // namespace inkling
