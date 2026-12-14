#pragma once

#include "qwen4/metal_ctx.h"
#include "qwen4/safetensors.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace qwen4 {

// Configuration loaded from model/dflash2/config.json (RadixArk/Qwen4-35B-A3B-Dflash2).
struct DFlash2Config {
    int32_t vocab_size = 248320;
    int32_t hidden_size = 2048;
    int32_t intermediate_size = 6144;
    int32_t num_hidden_layers = 5;
    int32_t num_attention_heads = 16;
    int32_t num_key_value_heads = 2;
    int32_t head_dim = 128;
    int32_t sliding_window = 2048;
    int32_t max_position_embeddings = 1048576;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000000.0f;
    float partial_rotary_factor = 1.0f;
    bool use_gemma_norm = false; // false => all DFlash2 RMSNorms use w * norm(x), NOT 1 + w

    // DFlash2 block-diffusion & candidate selector parameters
    int32_t block_size = 8;      // 1 anchor token + 7 <|MASK|> draft tokens
    int32_t mask_token_id = 248077;
    int32_t conv_kernel_size = 2;
    int32_t conv_group_size = 16;
    int32_t selector_rank = 256;
    int32_t selector_top_k = 16;
    std::vector<int32_t> target_layer_ids = {19, 23, 27, 31, 35};

    int32_t num_draft_tokens() const { return block_size > 0 ? (block_size - 1) : 0; }
    int32_t target_tap_dim() const {
        return static_cast<int32_t>(target_layer_ids.size()) * hidden_size;
    }
};

bool load_dflash2_config(const std::string& config_json_path, DFlash2Config& out, std::string* err = nullptr);

struct DFlash2DraftResult {
    int32_t block_size = 8;                      // 1 anchor + 7 drafts
    std::array<int32_t, 8> tokens{};             // tokens[0] = anchor_token_id, tokens[1..7] = draft tokens
    std::array<float, 7> confidences{};          // c_1..c_7 softmax confidences for DSparkScheduler
    double draft_ms = 0.0;                       // Elapsed time of the single draft command buffer
};

// Native Metal DFlash2 5-layer block-diffusion draft model with sliding-window-2048
// BF16 KV cache, grouped causal depthwise dynamic conv (k=2, g=16), and low-rank
// candidate selector (rank=256, top_k=16). Encodes the entire draft pass in ONE Metal
// command buffer with zero mid-step CPU synchronization.
class DFlash2DraftModel {
public:
    static constexpr int32_t kMaxBlockSize = 8;
    static constexpr int32_t kMaxDraftTokens = 7;
    static constexpr int32_t kNumDraftLayers = 5;

    DFlash2DraftModel() = default;
    ~DFlash2DraftModel();

    DFlash2DraftModel(const DFlash2DraftModel&) = delete;
    DFlash2DraftModel& operator=(const DFlash2DraftModel&) = delete;

#ifdef __OBJC__
    // Initialize DFlash2 weights from `dflash_dir` via zero-copy mmap, sharing target
    // `embed_tokens.weight` and `lm_head.weight` Metal shard buffers & byte offsets.
    bool init(const std::string& dflash_dir,
              MetalContext* ctx,
              id<MTLBuffer> embed_buf,
              uint64_t embed_offset,
              id<MTLBuffer> lm_head_buf,
              uint64_t lm_head_offset,
              std::string* err = nullptr);
#endif

    // Convenience initializer using shard indices already mapped in `ctx`.
    bool init_with_shards(const std::string& dflash_dir,
                          MetalContext* ctx,
                          uint32_t embed_shard_idx,
                          uint64_t embed_offset,
                          uint32_t lm_head_shard_idx,
                          uint64_t lm_head_offset,
                          std::string* err = nullptr);

    void shutdown();

    // Reset draft sliding-window KV position to 0.
    void reset();

    // Roll back draft KV position to `new_kv_len` (note: context KV only commits accepted tokens).
    void rollback(int32_t new_kv_len);

    bool is_initialized() const { return initialized_; }
    const DFlash2Config& config() const { return cfg_; }
    int32_t kv_len() const { return kv_len_; }
    uint64_t allocated_bytes() const { return allocated_bytes_; }

#ifdef __OBJC__
    // Encodes context KV precomputation for `num_tokens` target taps ([num_tokens, 10240] BF16)
    // at positions [start_pos .. start_pos + num_tokens - 1] into `cmd_buf`.
    // Automatically slices to the last `sliding_window` (2048) tokens if num_tokens > 2048.
    void encode_precompute_context_kv(id<MTLCommandBuffer> cmd_buf,
                                      id<MTLBuffer> taps_buf,
                                      uint64_t taps_offset,
                                      int32_t num_tokens,
                                      int32_t start_pos);

    // Synchronous convenience wrapper around `encode_precompute_context_kv`.
    bool precompute_context_kv(id<MTLBuffer> taps_buf,
                               id<MTLBuffer> /*unused_scratch_placeholder*/ = nil,
                               uint64_t taps_offset = 0,
                               int32_t num_tokens = 0,
                               int32_t start_pos = 0,
                               std::string* err = nullptr) = delete;

    bool precompute_context_kv(id<MTLBuffer> taps_buf,
                               uint64_t taps_offset,
                               int32_t num_tokens,
                               int32_t start_pos,
                               std::string* err = nullptr);

    // Run a complete DFlash2 draft step in a SINGLE Metal command buffer:
    //   1. If `num_pending_taps > 0`, ingests accepted target taps [taps_start_pos .. +num_pending_taps)
    //      into the sliding-window-2048 KV cache first (zero extra commit!).
    //   2. Encodes embedding [anchor, MASK x 7], all 5 GQA + dynamic-conv draft layers,
    //      final RMSNorm, fused LM-head + top-16, and low-rank candidate walk.
    //   3. Populates `out.tokens[0..7]` and `out.confidences[0..6]`.
    bool draft_step(int32_t anchor_token_id,
                    id<MTLBuffer> pending_taps_buf,
                    uint64_t pending_taps_offset,
                    int32_t num_pending_taps,
                    int32_t taps_start_pos,
                    DFlash2DraftResult& out,
                    std::string* err = nullptr);

    bool draft_step(int32_t anchor_token_id,
                    DFlash2DraftResult& out,
                    std::string* err = nullptr) {
        return draft_step(anchor_token_id, nil, 0, 0, kv_len_, out, err);
    }
#endif

private:
    struct LayerOffsets {
        uint64_t input_layernorm = 0;
        uint64_t post_attention_layernorm = 0;
        uint64_t attn_conv_base = 0;
        uint64_t attn_conv_proj = 0;
        uint64_t mlp_conv_base = 0;
        uint64_t mlp_conv_proj = 0;
        uint64_t q_proj = 0;
        uint64_t k_proj = 0;
        uint64_t v_proj = 0;
        uint64_t o_proj = 0;
        uint64_t q_norm = 0;
        uint64_t k_norm = 0;
        uint64_t gate_proj = 0;
        uint64_t up_proj = 0;
        uint64_t down_proj = 0;
    };

    bool load_weights(const std::string& dflash_dir, std::string* err);
    bool allocate_buffers(std::string* err);

    bool initialized_ = false;
    DFlash2Config cfg_{};
    MetalContext* ctx_ = nullptr;

    SafetensorsLoader weights_loader_;
    MetalBuffer weights_buf_; // Zero-copy wrapped model/dflash2/model.safetensors

    // Non-owning retained handles to target embed_tokens & lm_head buffers
    void* embed_buf_ = nullptr;
    uint64_t embed_offset_ = 0;
    void* lm_head_buf_ = nullptr;
    uint64_t lm_head_offset_ = 0;

    // Tensor byte offsets inside weights_buf_
    uint64_t fc_offset_ = 0;
    uint64_t hidden_norm_offset_ = 0;
    uint64_t final_norm_offset_ = 0;
    uint64_t hidden_proj_offset_ = 0;
    uint64_t pred_codebook_offset_ = 0;
    uint64_t succ_codebook_offset_ = 0;
    std::array<LayerOffsets, kNumDraftLayers> layers_{};

    // Context sliding-window-2048 BF16 KV cache: [5, 2048, 2, 128] each
    MetalBuffer ctx_k_cache_;
    MetalBuffer ctx_v_cache_;
    int32_t kv_len_ = 0;

    // Reusable scratch buffers for context precompute & block-8 draft pass
    MetalBuffer ctx_c_buf_;          // [max_ingest, 2048] BF16
    MetalBuffer ctx_c_norm_buf_;     // [max_ingest, 2048] BF16
    MetalBuffer ctx_k_tmp_buf_;      // [max_ingest, 256] BF16
    MetalBuffer ctx_v_tmp_buf_;      // [max_ingest, 256] BF16
    int32_t max_ingest_tokens_ = 2048;

    MetalBuffer residual_buf_;       // [8, 2048] BF16
    MetalBuffer act_buf_;            // [8, 2048] BF16
    MetalBuffer norm_buf_;           // [8, 2048] BF16
    MetalBuffer conv_in_buf_;        // [8, 2048] BF16
    MetalBuffer conv_coeffs_buf_;    // [8, 512] BF16
    MetalBuffer q_buf_;              // [8, 2048] BF16
    MetalBuffer k_ephem_buf_;        // [8, 256] BF16
    MetalBuffer v_ephem_buf_;        // [8, 256] BF16
    MetalBuffer attn_out_buf_;       // [8, 2048] BF16
    MetalBuffer mlp_gate_buf_;       // [8, 6144] BF16
    MetalBuffer mlp_up_buf_;         // [8, 6144] BF16
    MetalBuffer mlp_inter_buf_;      // [8, 6144] BF16
    MetalBuffer out_buf_;            // [8, 2048] BF16

    // Candidate selector buffers
    MetalBuffer lm_logits_f32_buf_;  // [7, vocab_size] F32 (used with high-BW gemm_skinny_bf16_to_f32)
    MetalBuffer lm_stage1_vals_buf_; // [7 * 970 * 16] F32
    MetalBuffer lm_stage1_ids_buf_;  // [7 * 970 * 16] I32
    MetalBuffer cand_vals_buf_;      // [7, 16] F32
    MetalBuffer cand_ids_buf_;       // [7, 16] I32
    MetalBuffer z_buf_;              // [7, 256] F32
    MetalBuffer result_shared_buf_;  // StorageModeShared DFlash2DeviceOutput (64 bytes)

    uint64_t allocated_bytes_ = 0;
};

} // namespace qwen4
