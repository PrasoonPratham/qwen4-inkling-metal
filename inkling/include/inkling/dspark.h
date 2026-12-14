#pragma once

#include "inkling/config.h"
#include "inkling/kv_cache.h"
#include "inkling/loader.h"
#include "inkling/metal_ctx.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace inkling {

struct DSparkDraftResult {
    static constexpr int32_t kMaxDrafts = 7;
    int32_t num_drafts = 0;
    std::array<int32_t, kMaxDrafts> tokens{};
    std::array<float, kMaxDrafts> confidences{}; // raw p_i = max_v softmax(logits[i])_v
    int32_t markov_rounds = 0;                   // w2 passes used by the Markov head
    double gpu_ms = 0.0;
};

struct DSparkHorizonDecision {
    int32_t horizon = 1;            // M* in [1..8] (1 anchor + (M*-1) drafts)
    int32_t num_drafts_to_verify = 0; // M* - 1
    double expected_accepted = 1.0;
    double expected_ms_per_token = 0.0;
};

// Confidence-scheduled verification horizon selector minimizing expected ms/committed-token:
//   L(M) = (T_draft + T_verify(M)) / (1 + sum_{k=1}^{M-1} prod_{i=1}^k c_i)
class DSparkScheduler {
public:
    DSparkScheduler();

    void reset();
    DSparkHorizonDecision select_horizon(const float* raw_confidences,
                                         int32_t num_drafts,
                                         int32_t max_allowed_horizon,
                                         bool dynamic_enabled = true) const;

    void observe_step(double draft_ms,
                      int32_t verified_horizon,
                      double verify_ms,
                      int32_t accepted_drafts,
                      const float* raw_confidences,
                      int32_t num_drafts);

    void observe_raw_step(double verify_ms);
    bool should_draft() const { return cooldown_remaining_ == 0; }

private:
    double t_draft_ms_ = 3.0;
    std::array<double, 9> t_verify_ms_{}; // index 1..8
    std::array<double, 7> logit_bias_{};  // online calibration bias per draft slot 0..6
    bool has_draft_obs_ = false;
    std::array<bool, 9> has_verify_obs_{};
    double dspark_ms_per_tok_ = 0.0;
    bool has_spec_obs_ = false;
    int32_t cooldown_remaining_ = 0;
    int32_t cooldown_len_ = 4;
    int32_t cooldown_init_ = 4;
    int32_t cooldown_max_ = 8;
    int32_t spec_streak_ = 0;
    bool has_cooled_down_ = false;
};

// Native Metal DSpark drafter (3-layer bidirectional backbone + sequential Markov RNN head).
class DSparkDrafter {
public:
    DSparkDrafter() = default;
    ~DSparkDrafter() = default;

    DSparkDrafter(const DSparkDrafter&) = delete;
    DSparkDrafter& operator=(const DSparkDrafter&) = delete;

    bool init(MetalContext* ctx,
              const InklingConfig& cfg,
              const InklingLoader& loader,
              uint32_t gguf_region_idx,
              const std::vector<uint32_t>& target_shard_regions,
              uint32_t max_context,
              KvDType kv_dtype,
              std::string* err = nullptr);

    void shutdown();
    void reset();
    void rollback(uint32_t new_ctx_len);

    bool is_initialized() const { return initialized_; }
    uint32_t ctx_len() const { return kv_.seq_len(); }
    uint64_t kv_memory_bytes() const { return kv_.allocated_bytes(); }

#ifdef __OBJC__
    // Encodes context tap ingestion for `num_tokens` starting at `ctx_offset` into `cmd_buf`.
    // `tap_bufs[0..3]` are [stride_tokens, 2304] float32 buffers (first `num_tokens` rows consumed).
    bool encode_update_context(id<MTLCommandBuffer> cmd_buf,
                               id<MTLBuffer> tap0,
                               id<MTLBuffer> tap1,
                               id<MTLBuffer> tap2,
                               id<MTLBuffer> tap3,
                               uint32_t num_tokens,
                               uint32_t ctx_offset,
                               std::string* err = nullptr);

    // Synchronous convenience wrapper for prefill context ingestion.
    bool update_context(id<MTLBuffer> tap0,
                        id<MTLBuffer> tap1,
                        id<MTLBuffer> tap2,
                        id<MTLBuffer> tap3,
                        uint32_t num_tokens,
                        uint32_t ctx_offset,
                        std::string* err = nullptr);

    // Optionally ingests pending accepted taps (`pending_taps != nullptr && pending_tokens > 0`),
    // then executes 3-layer DSpark backbone + 7-step sequential Markov head in ONE command buffer.
    bool draft_step(int32_t anchor_token,
                    id<MTLBuffer> pending_tap0,
                    id<MTLBuffer> pending_tap1,
                    id<MTLBuffer> pending_tap2,
                    id<MTLBuffer> pending_tap3,
                    uint32_t pending_tokens,
                    uint32_t pending_ctx_offset,
                    int32_t max_drafts,
                    float temperature,
                    uint64_t rng_state,
                    DSparkDraftResult& out,
                    std::string* err = nullptr);
#endif

private:
    struct LayerWeights {
        uint64_t ctx_mix = 0;
        uint64_t ctx_norm = 0;
        uint64_t k_ctx = 0;
        uint64_t k_ctx_norm = 0;
        uint64_t v_ctx = 0;
        uint64_t attn_norm = 0;
        uint64_t q = 0;
        uint64_t q_norm = 0;
        uint64_t k = 0;
        uint64_t k_norm = 0;
        uint64_t v = 0;
        uint64_t o = 0;
        uint64_t ffn_norm = 0;
        uint64_t ffn_gate = 0;
        uint64_t ffn_up = 0;
        uint64_t ffn_down = 0;
    };

    bool initialized_ = false;
    MetalContext* ctx_ = nullptr;
    InklingConfig cfg_{};
    uint32_t gguf_region_ = UINT32_MAX;

    // Target shared embed_tokens & lm_head (MLX 8-bit affine)
    uint32_t embed_w_region_ = 0, embed_s_region_ = 0, embed_b_region_ = 0;
    uint64_t embed_w_off_ = 0, embed_s_off_ = 0, embed_b_off_ = 0;
    uint32_t lm_w_region_ = 0, lm_s_region_ = 0, lm_b_region_ = 0;
    uint64_t lm_w_off_ = 0, lm_s_off_ = 0, lm_b_off_ = 0;

    // GGUF offsets
    uint64_t token_embd_norm_off_ = 0;
    uint64_t mask_embd_off_ = 0;
    uint64_t output_norm_off_ = 0;
    uint64_t markov_ctx_mix_off_ = 0;
    uint64_t markov_ctx_norm_off_ = 0;
    uint64_t markov_w1_off_ = 0;
    uint64_t joint_proj_w_off_ = 0;
    uint64_t joint_proj_b_off_ = 0;
    uint64_t markov_w2_w_off_ = 0;
    uint64_t markov_w2_b_off_ = 0;
    std::array<LayerWeights, 3> blk_{};

    InklingKvCache kv_;

    // Scratch buffers
    MetalBuffer anchor_tok_buf_;     // int32[1]
    MetalBuffer anchor_emb_buf_;     // float[2304]
    MetalBuffer anchor_norm_buf_;    // float[2304]
    MetalBuffer block_x_buf_;        // float[8, 2304]
    MetalBuffer block_norm_buf_;     // float[8, 2304]
    MetalBuffer q_blk_buf_;          // float[8, 3072]
    MetalBuffer k_blk_buf_;          // float[8, 1024]
    MetalBuffer v_blk_buf_;          // float[8, 1024]
    MetalBuffer attn_out_buf_;       // float[8, 3072]
    MetalBuffer proj_out_buf_;       // float[8, 2304]
    MetalBuffer ffn_gate_buf_;       // float[8, 9216]
    MetalBuffer ffn_up_buf_;         // float[8, 9216]
    MetalBuffer ffn_act_buf_;        // float[8, 9216]
    MetalBuffer split_m_buf_;        // float[8, 24, kMaxDraftSplits]
    MetalBuffer split_l_buf_;        // float[8, 24, kMaxDraftSplits]
    MetalBuffer split_o_buf_;        // float[8, 24, 64, 128]

    // Max split-KV partitions per draft attention launch (~32 keys each)
    static constexpr uint32_t kMaxDraftSplits = 512;

    // Context ingestion scratch (supports up to kCtxChunk tokens per dispatch)
    static constexpr uint32_t kMaxCtxChunk = 512;
    MetalBuffer ctx_mix_buf_;        // float[kMaxCtxChunk, 2304]
    MetalBuffer k_ctx_buf_;          // float[kMaxCtxChunk, 1024]
    MetalBuffer v_ctx_buf_;          // float[kMaxCtxChunk, 1024]
    MetalBuffer f_rnn_buf_;          // float[kMaxCtxChunk, 2304] (newest token at [T-1])
    MetalBuffer f_rnn_last_buf_;     // float[2304]

    // Markov head scratch
    MetalBuffer base_logits_buf_;    // float[7, 200058]
    MetalBuffer markov_state_buf_;   // float[256]
    MetalBuffer markov_joint_buf_;   // float[5120]
    MetalBuffer markov_raw_buf_;     // float[768]
    MetalBuffer markov_latent_buf_;  // float[256]
    MetalBuffer chunk_max_buf_;      // float[256]
    MetalBuffer chunk_l_buf_;        // float[256]
    MetalBuffer chunk_tok_buf_;      // int32[256]
    MetalBuffer draft_tokens_buf_;   // int32[8]
    MetalBuffer draft_probs_buf_;    // float[7]
    MetalBuffer sample_logits_buf_;  // float[200058] (only used if temp > 0)

    // Parallel-in-time Markov head
    MetalBuffer mk_guess_buf_;       // int32[8]  guessed prev token per slot (slot 0 = anchor)
    MetalBuffer mk_ctrl_buf_;        // uint32[4] {n_exact, n_draft}
    MetalBuffer mk_rounds_buf_;      // uint32    rounds used (diagnostics)
    MetalBuffer mk_state_buf_;       // float[7, 256]
    MetalBuffer mk_latent_buf_;      // float[7, 256]
    MetalBuffer mk_w1part_buf_;      // float[7, 768]
    MetalBuffer mk_chunk_max_buf_;   // float[7, 256]
    MetalBuffer mk_chunk_l_buf_;     // float[7, 256]
    MetalBuffer mk_chunk_tok_buf_;   // int32[7, 256]
    MetalBuffer rope_table_buf_;     // uint64[head_dim / 2] Q16.48 RoPE inverse frequencies
    // Cached pipelines (non-owning id<MTLComputePipelineState>; MetalContext owns them).
    // Plain pointers keep the class layout identical in C++ and Objective-C++ translation units.
    void* p_mk_vocab_ = nullptr;
    void* p_mk_commit_ = nullptr;
    void* p_mk_w1part_ = nullptr;
    void* p_mk_chain_ = nullptr;
};

} // namespace inkling
