#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#ifndef QWEN4_DEFAULT_SHADERS_DIR
#define QWEN4_DEFAULT_SHADERS_DIR "shaders"
#endif

namespace qwen4 {

enum class LayerKind : uint8_t {
    DeltaNet = 0,
    QSA = 1,
};

enum class SpecMode : uint8_t {
    Off = 0,
    Mtp = 1,
    DFlash2 = 2,
    Auto = 3, // dflash2 if model/dflash2 exists, else mtp
};

enum class KvDType : uint8_t {
    BF16 = 0,
    FP8 = 1,
};

struct Qwen4Config {
    // Core transformer dimensions (populated from model/config.json)
    int32_t vocab_size = 248320;
    int32_t hidden_size = 2048;
    int32_t hc_count = 4;                  // Hyper-Connection parallel residual streams (4 * 2048 = 8192)
    int32_t hc_lowrank = 256;              // Hyper-Connection low-rank mixer bottleneck
    int32_t num_hidden_layers = 40;
    int32_t max_position_embeddings = 1048576;
    float rms_norm_eps = 1e-6f;
    bool rms_norm_offset_one = true;       // All norms use (1+w) EXCEPT linear_attn.norm (uses w)

    // Attention / QSA (Qwen Sparse Attention) parameters
    int32_t num_attention_heads = 16;
    int32_t num_key_value_heads = 2;
    int32_t head_dim = 256;
    float rope_theta = 10000000.0f;
    float partial_rotary_factor = 0.25f;
    int32_t rotary_dim = 64;
    bool attn_output_gate = true;

    // QSA sparse indexer / block selection parameters
    int32_t qsa_block_size = 4;            // indexer_compress_ratio
    int32_t qsa_topk_blocks = 512;         // indexer_budget / indexer_compress_ratio (2048 / 4)
    int32_t qsa_indexer_heads = 4;         // indexer_n_heads
    int32_t qsa_indexer_kv_heads = 1;      // indexer_kv_heads
    int32_t qsa_indexer_head_dim = 128;    // indexer_head_dim
    int32_t full_attention_interval = 4;   // Layers 3, 7, ..., 39 are QSA

    // Gated DeltaNet (linear attention) parameters
    int32_t linear_num_key_heads = 16;
    int32_t linear_num_value_heads = 32;
    int32_t linear_key_head_dim = 128;
    int32_t linear_value_head_dim = 128;
    int32_t linear_conv_kernel_dim = 4;

    // Mixture of Experts (MoE) parameters
    int32_t num_experts = 256;
    int32_t num_experts_per_tok = 8;
    int32_t moe_intermediate_size = 512;
    int32_t shared_expert_intermediate_size = 512;
    bool norm_topk_prob = true;

    // Layer-2 PLE / Engram parameters (1-indexed layer 2 => 0-indexed layers.1.ple.*)
    bool has_engram = true;
    int32_t engram_layer_idx = 1;          // 0-indexed layer index (layers.1.ple.*)
    int32_t engram_ngram_size = 3;         // bigrams (n=2) + trigrams (n=3)
    int32_t engram_heads_per_ngram = 8;    // 8 bigram + 8 trigram = 16 heads
    int32_t engram_num_heads = 16;
    int32_t engram_head_dim = 128;
    int32_t engram_dim = 2048;             // ple_embed_dim
    int32_t engram_conv_kernel_size = 4;
    int32_t engram_conv_dilation = 3;
    int32_t engram_split_parts = 128;      // shard_0..shard_127
    int64_t engram_shard_rows = 1250028;   // rows per shard
    int32_t engram_reset_token_id = 248044; // <|endoftext|>

    // Multi-Token Prediction (MTP) parameters
    int32_t num_nextn_predict_layers = 1;
    bool tie_word_embeddings = false;

    // Special token IDs
    int32_t bos_token_id = 248044;         // <|endoftext|>
    int32_t eos_token_id = 248046;         // <|im_end|>
    std::vector<int32_t> eos_token_ids = {248046, 248044};

    // Explicit per-layer kind schedule (DeltaNet vs QSA)
    std::vector<LayerKind> layer_types;

    int32_t hc_dim() const { return hc_count * hidden_size; }

    LayerKind layer_kind(int32_t layer_idx) const {
        if (layer_idx >= 0 && static_cast<size_t>(layer_idx) < layer_types.size()) {
            return layer_types[static_cast<size_t>(layer_idx)];
        }
        if (full_attention_interval > 0 && ((layer_idx + 1) % full_attention_interval == 0)) {
            return LayerKind::QSA;
        }
        return LayerKind::DeltaNet;
    }

    int32_t num_qsa_layers() const {
        int32_t count = 0;
        for (int32_t i = 0; i < num_hidden_layers; ++i) {
            if (layer_kind(i) == LayerKind::QSA) {
                ++count;
            }
        }
        return count;
    }

    int32_t num_deltanet_layers() const {
        return num_hidden_layers - num_qsa_layers();
    }
};

// Load model/config.json into Qwen4Config. Returns false on error and fills err.
bool load_qwen4_config(const std::string& config_json_path, Qwen4Config& out, std::string* err = nullptr);

struct RuntimeOptions {
    std::string model_dir = "model";
    std::string dflash_dir = "model/dflash2";
    std::string shaders_dir = QWEN4_DEFAULT_SHADERS_DIR;

    int32_t max_context = 1048576;
    int32_t max_new_tokens = 1024;

    SpecMode spec_mode = SpecMode::Auto;
    KvDType kv_dtype = KvDType::BF16;
    bool dspark_dynhorizon = true;
    bool mtp_enabled = true; // kept synced with spec_mode for backwards compatibility
    int32_t mtp_k = 3;       // speculative draft horizon (1..7)

    bool no_engram = false;  // A/B testing toggle to disable Layer-2 PLE/Engram injection
    bool enable_thinking = false;

    // Sampling (temp <= 0.0f means deterministic greedy argmax)
    float temperature = 0.0f;
    float top_p = 0.95f;
    int32_t top_k = 20;
    uint64_t seed = 42;

    // Benchmark & verification modes
    bool bench = false;
    int32_t bench_prompt_len = 512;
    int32_t bench_gen_len = 128;
    int32_t long_context_test_len = 0; // >0 runs needle-in-a-haystack / latency test at <len>
    bool gpu_timings = false;
    bool verbose = false;
};

struct StageTimings {
    double embed_ms = 0.0;
    double deltanet_ms = 0.0;
    double qsa_indexer_ms = 0.0;
    double qsa_attn_ms = 0.0;
    double moe_ms = 0.0;
    double engram_cpu_ms = 0.0;
    double engram_gpu_ms = 0.0;
    double lm_head_ms = 0.0;
    double mtp_draft_ms = 0.0;
    double dflash_draft_ms = 0.0;
    double mtp_verify_ms = 0.0;
    double total_gpu_ms = 0.0;
};

struct GenerationStats {
    int32_t prompt_tokens = 0;
    int32_t generated_tokens = 0;
    int32_t context_len_after = 0;
    SpecMode active_spec_mode = SpecMode::Off;

    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double prefill_tok_per_s = 0.0;
    double decode_tok_per_s = 0.0;

    // Bandwidth & speculative stats
    double effective_bandwidth_gb_s = 0.0;
    int64_t total_bytes_read = 0;

    int64_t mtp_drafted = 0;
    int64_t mtp_accepted = 0;
    double mtp_accept_rate = 0.0;
    double mean_tokens_per_step = 1.0;

    StageTimings stages;
};

} // namespace qwen4
