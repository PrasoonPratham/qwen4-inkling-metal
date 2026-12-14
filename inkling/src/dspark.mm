#include "inkling/dspark.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>

namespace inkling {

// =============================================================================
// DSparkScheduler
// =============================================================================

DSparkScheduler::DSparkScheduler() {
    reset();
}

void DSparkScheduler::reset() {
    t_draft_ms_ = 7.8;
    has_draft_obs_ = false;
    t_verify_ms_[1] = 15.5;
    has_verify_obs_[1] = false;
    // Prior models MoE union-of-experts growth E_unique(M) = 128 * (1 - (120/128)^M).
    for (int i = 2; i <= 8; ++i) {
        double e_uniq = 128.0 * (1.0 - std::pow(120.0 / 128.0, static_cast<double>(i)));
        t_verify_ms_[i] = 10.0 + 0.85 * e_uniq;
        has_verify_obs_[i] = false;
    }
    logit_bias_.fill(0.0);
    dspark_ms_per_tok_ = 0.0;
    has_spec_obs_ = false;
    cooldown_remaining_ = 0;
    // Short, capped cooldowns: long ones (8 -> 32 steps) skip high-acceptance stretches on real prompts
    cooldown_init_ = 4;
    cooldown_max_ = 8;
    if (const char* v = std::getenv("INK_COOLDOWN_INIT")) cooldown_init_ = std::max(0, std::atoi(v));
    if (const char* v = std::getenv("INK_COOLDOWN_MAX")) cooldown_max_ = std::max(0, std::atoi(v));
    cooldown_len_ = cooldown_init_;
    spec_streak_ = 0;
    has_cooled_down_ = false;
}

namespace {

double clamp_prob(double p) {
    return std::min(1.0 - 1e-6, std::max(1e-6, p));
}

double sigmoid_d(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

double logit_d(double p) {
    p = clamp_prob(p);
    return std::log(p / (1.0 - p));
}

} // namespace

DSparkHorizonDecision DSparkScheduler::select_horizon(
    const float* raw_confidences,
    int32_t num_drafts,
    int32_t max_allowed_horizon,
    bool dynamic_enabled
) const {
    int32_t max_M = std::min<int32_t>(8, std::min<int32_t>(max_allowed_horizon, num_drafts + 1));
    max_M = std::max<int32_t>(1, max_M);

    DSparkHorizonDecision best{};
    if (!dynamic_enabled || max_M == 1) {
        best.horizon = max_M;
        best.num_drafts_to_verify = max_M - 1;
        double surv = 1.0;
        double exp_acc = 1.0;
        for (int32_t k = 0; k < max_M - 1; ++k) {
            double c = sigmoid_d(logit_d(raw_confidences[k]) + logit_bias_[k]);
            surv *= c;
            exp_acc += surv;
        }
        best.expected_accepted = exp_acc;
        best.expected_ms_per_token = (t_draft_ms_ + t_verify_ms_[max_M]) / exp_acc;
        return best;
    }

    best.expected_ms_per_token = 1e18;
    double surv = 1.0;
    double exp_acc = 1.0;
    for (int32_t M = 1; M <= max_M; ++M) {
        double cost = (t_draft_ms_ + t_verify_ms_[M]) / exp_acc;
        if (cost < best.expected_ms_per_token) {
            best.horizon = M;
            best.num_drafts_to_verify = M - 1;
            best.expected_accepted = exp_acc;
            best.expected_ms_per_token = cost;
        }
        if (M < max_M) {
            int32_t k = M - 1;
            double c = sigmoid_d(logit_d(raw_confidences[k]) + logit_bias_[k]);
            surv *= c;
            exp_acc += surv;
        }
    }
    return best;
}

void DSparkScheduler::observe_step(
    double draft_ms,
    int32_t verified_horizon,
    double verify_ms,
    int32_t accepted_drafts,
    const float* raw_confidences,
    int32_t num_drafts
) {
    if (draft_ms > 0.0) {
        t_draft_ms_ = has_draft_obs_ ? (0.85 * t_draft_ms_ + 0.15 * draft_ms) : draft_ms;
        has_draft_obs_ = true;
    }
    if (verified_horizon >= 1 && verified_horizon <= 8 && verify_ms > 0.0) {
        t_verify_ms_[verified_horizon] = has_verify_obs_[verified_horizon]
            ? (0.85 * t_verify_ms_[verified_horizon] + 0.15 * verify_ms)
            : verify_ms;
        has_verify_obs_[verified_horizon] = true;
        // Enforce monotone verify latency curve
        for (int m = verified_horizon + 1; m <= 8; ++m) {
            if (t_verify_ms_[m] < t_verify_ms_[m - 1]) {
                t_verify_ms_[m] = t_verify_ms_[m - 1];
            }
        }
        for (int m = verified_horizon - 1; m >= 1; --m) {
            if (t_verify_ms_[m] > t_verify_ms_[m + 1]) {
                t_verify_ms_[m] = t_verify_ms_[m + 1];
            }
        }
    }

    int32_t n_obs = std::min<int32_t>(num_drafts, std::min<int32_t>(7, accepted_drafts + 1));
    int32_t max_slots = std::min<int32_t>(verified_horizon - 1, n_obs);
    for (int32_t i = 0; i < max_slots; ++i) {
        double p_pred = sigmoid_d(logit_d(raw_confidences[i]) + logit_bias_[i]);
        double target = (i < accepted_drafts) ? 1.0 : 0.0;
        logit_bias_[i] = std::clamp(logit_bias_[i] + 0.08 * (target - p_pred), -3.0, 3.0);
    }

    if (draft_ms > 0.0 && verify_ms > 0.0) {
        double step_ms_per_tok = (draft_ms + verify_ms) / static_cast<double>(1 + accepted_drafts);
        dspark_ms_per_tok_ = has_spec_obs_
            ? (0.75 * dspark_ms_per_tok_ + 0.25 * step_ms_per_tok)
            : step_ms_per_tok;
        has_spec_obs_ = true;
        spec_streak_++;
        if ((!has_cooled_down_ && spec_streak_ >= 4 && dspark_ms_per_tok_ > t_verify_ms_[1] * 1.03) ||
            (has_cooled_down_ && spec_streak_ >= 1 &&
             dspark_ms_per_tok_ > t_verify_ms_[1] * 1.03 &&
             step_ms_per_tok > t_verify_ms_[1] * 1.03)) {
            cooldown_remaining_ = cooldown_len_;
            cooldown_len_ = std::min(cooldown_max_, std::max(1, cooldown_len_ * 2));
            spec_streak_ = 0;
            has_cooled_down_ = true;
        } else if (step_ms_per_tok <= t_verify_ms_[1] * 0.98) {
            cooldown_len_ = cooldown_init_;
            has_cooled_down_ = false;
        }
    }
}

void DSparkScheduler::observe_raw_step(double verify_ms) {
    if (verify_ms > 0.0) {
        t_verify_ms_[1] = has_verify_obs_[1]
            ? (0.85 * t_verify_ms_[1] + 0.15 * verify_ms)
            : verify_ms;
        has_verify_obs_[1] = true;
        for (int m = 2; m <= 8; ++m) {
            if (t_verify_ms_[m] < t_verify_ms_[m - 1]) {
                t_verify_ms_[m] = t_verify_ms_[m - 1];
            }
        }
    }
    if (cooldown_remaining_ > 0) {
        cooldown_remaining_--;
    }
}

// =============================================================================
// DSparkDrafter
// =============================================================================

namespace {

inline MTLSize make_grid(NSUInteger x, NSUInteger y = 1, NSUInteger z = 1) {
    return MTLSizeMake(x, y, z);
}

bool resolve_gguf_off(const InklingLoader& loader, const std::string& name, uint64_t& off, std::string* err) {
    const TensorInfo* ti = loader.find_gguf(name);
    if (!ti) {
        if (err) *err = "Missing GGUF tensor: " + name;
        return false;
    }
    off = ti->byte_offset;
    return true;
}

bool resolve_target_mlx8(const InklingLoader& loader,
                         const std::vector<uint32_t>& target_regions,
                         const std::string& prefix,
                         uint32_t& w_reg, uint64_t& w_off,
                         uint32_t& s_reg, uint64_t& s_off,
                         uint32_t& b_reg, uint64_t& b_off,
                         std::string* err) {
    const TensorInfo* tw = loader.find(prefix + ".weight");
    const TensorInfo* ts = loader.find(prefix + ".scales");
    const TensorInfo* tb = loader.find(prefix + ".biases");
    if (!tw || !ts || !tb) {
        if (err) *err = "Missing target MLX-8 tensor trio for: " + prefix;
        return false;
    }
    w_reg = target_regions[tw->shard_idx];
    w_off = tw->byte_offset;
    s_reg = target_regions[ts->shard_idx];
    s_off = ts->byte_offset;
    b_reg = target_regions[tb->shard_idx];
    b_off = tb->byte_offset;
    return true;
}

} // namespace

bool DSparkDrafter::init(
    MetalContext* ctx,
    const InklingConfig& cfg,
    const InklingLoader& loader,
    uint32_t gguf_region_idx,
    const std::vector<uint32_t>& target_shard_regions,
    uint32_t max_context,
    KvDType kv_dtype,
    std::string* err
) {
    shutdown();

    if (!ctx || !ctx->is_initialized() || !loader.has_gguf() || gguf_region_idx == UINT32_MAX) {
        if (err) *err = "Invalid arguments to DSparkDrafter::init";
        return false;
    }

    ctx_ = ctx;
    cfg_ = cfg;
    gguf_region_ = gguf_region_idx;

    if (!resolve_target_mlx8(loader, target_shard_regions, "language_model.model.embed_tokens",
                             embed_w_region_, embed_w_off_, embed_s_region_, embed_s_off_,
                             embed_b_region_, embed_b_off_, err) ||
        !resolve_target_mlx8(loader, target_shard_regions, "language_model.lm_head",
                             lm_w_region_, lm_w_off_, lm_s_region_, lm_s_off_,
                             lm_b_region_, lm_b_off_, err)) {
        return false;
    }

    if (!resolve_gguf_off(loader, "token_embd_norm.weight", token_embd_norm_off_, err) ||
        !resolve_gguf_off(loader, "mask_embd.weight", mask_embd_off_, err) ||
        !resolve_gguf_off(loader, "output_norm.weight", output_norm_off_, err) ||
        !resolve_gguf_off(loader, "markov_ctx_mix.weight", markov_ctx_mix_off_, err) ||
        !resolve_gguf_off(loader, "markov_ctx_norm.weight", markov_ctx_norm_off_, err) ||
        !resolve_gguf_off(loader, "markov_w1.weight", markov_w1_off_, err) ||
        !resolve_gguf_off(loader, "joint_proj.weight", joint_proj_w_off_, err) ||
        !resolve_gguf_off(loader, "joint_proj.bias", joint_proj_b_off_, err) ||
        !resolve_gguf_off(loader, "markov_w2.weight", markov_w2_w_off_, err) ||
        !resolve_gguf_off(loader, "markov_w2.bias", markov_w2_b_off_, err)) {
        return false;
    }

    for (int i = 0; i < 3; ++i) {
        std::string p = "blk." + std::to_string(i) + ".";
        LayerWeights& lw = blk_[i];
        if (!resolve_gguf_off(loader, p + "ctx_mix.weight", lw.ctx_mix, err) ||
            !resolve_gguf_off(loader, p + "ctx_norm.weight", lw.ctx_norm, err) ||
            !resolve_gguf_off(loader, p + "attn_k_ctx.weight", lw.k_ctx, err) ||
            !resolve_gguf_off(loader, p + "attn_k_ctx_norm.weight", lw.k_ctx_norm, err) ||
            !resolve_gguf_off(loader, p + "attn_v_ctx.weight", lw.v_ctx, err) ||
            !resolve_gguf_off(loader, p + "attn_norm.weight", lw.attn_norm, err) ||
            !resolve_gguf_off(loader, p + "attn_q.weight", lw.q, err) ||
            !resolve_gguf_off(loader, p + "attn_q_norm.weight", lw.q_norm, err) ||
            !resolve_gguf_off(loader, p + "attn_k.weight", lw.k, err) ||
            !resolve_gguf_off(loader, p + "attn_k_norm.weight", lw.k_norm, err) ||
            !resolve_gguf_off(loader, p + "attn_v.weight", lw.v, err) ||
            !resolve_gguf_off(loader, p + "attn_output.weight", lw.o, err) ||
            !resolve_gguf_off(loader, p + "ffn_norm.weight", lw.ffn_norm, err) ||
            !resolve_gguf_off(loader, p + "ffn_gate.weight", lw.ffn_gate, err) ||
            !resolve_gguf_off(loader, p + "ffn_up.weight", lw.ffn_up, err) ||
            !resolve_gguf_off(loader, p + "ffn_down.weight", lw.ffn_down, err)) {
            return false;
        }
    }

    // DSpark has 3 layers: [0=SWA, 1=Global, 2=SWA]
    std::vector<bool> is_global = {false, true, false};
    const uint32_t n_kv = static_cast<uint32_t>(cfg_.mtp_config.num_key_value_heads);
    const uint32_t hd = static_cast<uint32_t>(cfg_.mtp_config.head_dim);
    const uint32_t D = static_cast<uint32_t>(cfg_.mtp_config.hidden_size);
    const uint32_t n_q = static_cast<uint32_t>(cfg_.mtp_config.num_attention_heads);
    const uint32_t inter = static_cast<uint32_t>(cfg_.mtp_config.intermediate_size);
    const uint32_t rank = static_cast<uint32_t>(cfg_.mtp_config.markov_rank);
    const uint32_t unpadded_vocab = static_cast<uint32_t>(cfg_.unpadded_vocab_size);

    if (!kv_.init(ctx_, 3, is_global, n_kv, hd, max_context, kv_dtype, false, D, n_kv * hd,
                  InklingKvCache::kDefaultSwaRingCap, InklingKvCache::kDefaultGlobalPageTokens, err)) {
        return false;
    }

    anchor_tok_buf_ = ctx_->alloc_shared(sizeof(int32_t), "ds_anchor_tok");
    anchor_emb_buf_ = ctx_->alloc_shared(D * sizeof(float), "ds_anchor_emb");
    anchor_norm_buf_ = ctx_->alloc_shared(D * sizeof(float), "ds_anchor_norm");
    block_x_buf_ = ctx_->alloc_shared(8 * D * sizeof(float), "ds_block_x");
    block_norm_buf_ = ctx_->alloc_shared(8 * D * sizeof(float), "ds_block_norm");
    q_blk_buf_ = ctx_->alloc_shared(8 * n_q * hd * sizeof(float), "ds_q_blk");
    k_blk_buf_ = ctx_->alloc_shared(8 * n_kv * hd * sizeof(float), "ds_k_blk");
    v_blk_buf_ = ctx_->alloc_shared(8 * n_kv * hd * sizeof(float), "ds_v_blk");
    attn_out_buf_ = ctx_->alloc_shared(8 * n_q * hd * sizeof(float), "ds_attn_out");
    proj_out_buf_ = ctx_->alloc_shared(8 * D * sizeof(float), "ds_proj_out");
    ffn_gate_buf_ = ctx_->alloc_shared(8 * inter * sizeof(float), "ds_ffn_gate");
    ffn_up_buf_ = ctx_->alloc_shared(8 * inter * sizeof(float), "ds_ffn_up");
    ffn_act_buf_ = ctx_->alloc_shared(8 * inter * sizeof(float), "ds_ffn_act");
    split_m_buf_ = ctx_->alloc_shared(8ULL * n_q * kMaxDraftSplits * sizeof(float), "ds_split_m");
    split_l_buf_ = ctx_->alloc_shared(8ULL * n_q * kMaxDraftSplits * sizeof(float), "ds_split_l");
    split_o_buf_ = ctx_->alloc_shared(8ULL * n_q * kMaxDraftSplits * hd * sizeof(float), "ds_split_o");

    ctx_mix_buf_ = ctx_->alloc_shared(3ULL * kMaxCtxChunk * D * sizeof(float), "ds_ctx_mix");
    k_ctx_buf_ = ctx_->alloc_shared(3ULL * kMaxCtxChunk * n_kv * hd * sizeof(float), "ds_k_ctx");
    v_ctx_buf_ = ctx_->alloc_shared(3ULL * kMaxCtxChunk * n_kv * hd * sizeof(float), "ds_v_ctx");
    f_rnn_buf_ = ctx_->alloc_shared(kMaxCtxChunk * D * sizeof(float), "ds_f_rnn");
    f_rnn_last_buf_ = ctx_->alloc_shared(D * sizeof(float), "ds_f_rnn_last");

    base_logits_buf_ = ctx_->alloc_shared(7ULL * unpadded_vocab * sizeof(float), "ds_base_logits");
    markov_state_buf_ = ctx_->alloc_shared(rank * sizeof(float), "ds_m_state");
    markov_joint_buf_ = ctx_->alloc_shared(std::max<size_t>(rank * 2 + D * 2, 7ULL * rank * 3) * sizeof(float), "ds_m_joint");
    markov_raw_buf_ = ctx_->alloc_shared(rank * 3 * sizeof(float), "ds_m_raw");
    markov_latent_buf_ = ctx_->alloc_shared(rank * sizeof(float), "ds_m_latent");
    chunk_max_buf_ = ctx_->alloc_shared(256 * sizeof(float), "ds_chunk_max");
    chunk_l_buf_ = ctx_->alloc_shared(256 * sizeof(float), "ds_chunk_l");
    chunk_tok_buf_ = ctx_->alloc_shared(256 * sizeof(int32_t), "ds_chunk_tok");
    draft_tokens_buf_ = ctx_->alloc_shared(8 * sizeof(int32_t), "ds_draft_toks");
    draft_probs_buf_ = ctx_->alloc_shared(7 * sizeof(float), "ds_draft_probs");
    sample_logits_buf_ = ctx_->alloc_shared(unpadded_vocab * sizeof(float), "ds_sample_logits");
    mk_guess_buf_ = ctx_->alloc_shared(8 * sizeof(int32_t), "ds_mk_guess");
    mk_ctrl_buf_ = ctx_->alloc_shared(4 * sizeof(uint32_t), "ds_mk_ctrl");
    mk_rounds_buf_ = ctx_->alloc_shared(4 * sizeof(uint32_t), "ds_mk_rounds");
    mk_state_buf_ = ctx_->alloc_shared(7ULL * rank * sizeof(float), "ds_mk_state");
    mk_latent_buf_ = ctx_->alloc_shared(7ULL * rank * sizeof(float), "ds_mk_latent");
    mk_w1part_buf_ = ctx_->alloc_shared(7ULL * rank * 3 * sizeof(float), "ds_mk_w1part");
    mk_chunk_max_buf_ = ctx_->alloc_shared(7ULL * 256 * sizeof(float), "ds_mk_cmax");
    mk_chunk_l_buf_ = ctx_->alloc_shared(7ULL * 256 * sizeof(float), "ds_mk_cl");
    mk_chunk_tok_buf_ = ctx_->alloc_shared(7ULL * 256 * sizeof(int32_t), "ds_mk_ctok");
    rope_table_buf_ = ctx_->alloc_shared(hd / 2 * sizeof(uint64_t), "ds_rope_table");
    {
        // per-pair Q16.48 inverse frequencies, computed once with the same series as rope_neox_f32
        uint32_t hd_u = hd;
        float theta = cfg_.mtp_config.rope_theta;
        id<MTLCommandBuffer> cb = [ctx_->queue() commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:ctx_->pipeline("rope_freq_table_q48")];
        [e setBuffer:rope_table_buf_.mtl_buffer() offset:0 atIndex:0];
        [e setBytes:&hd_u length:sizeof(hd_u) atIndex:1];
        [e setBytes:&theta length:sizeof(theta) atIndex:2];
        [e dispatchThreads:MTLSizeMake(hd / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    p_mk_vocab_ = (__bridge void*)ctx_->pipeline("dspark_mk_vocab_f32");
    p_mk_commit_ = (__bridge void*)ctx_->pipeline("dspark_mk_commit_f32");
    p_mk_w1part_ = (__bridge void*)ctx_->pipeline("dspark_mk_w1part_f32");
    p_mk_chain_ = (__bridge void*)ctx_->pipeline("dspark_mk_chain_f32");

    if (!anchor_tok_buf_ || !block_x_buf_ || !base_logits_buf_ || !draft_tokens_buf_) {
        if (err) *err = "Failed to allocate DSpark Metal scratch buffers";
        shutdown();
        return false;
    }

    initialized_ = true;
    return true;
}

void DSparkDrafter::shutdown() {
    kv_.shutdown();
    anchor_tok_buf_.reset();
    anchor_emb_buf_.reset();
    anchor_norm_buf_.reset();
    block_x_buf_.reset();
    block_norm_buf_.reset();
    q_blk_buf_.reset();
    k_blk_buf_.reset();
    v_blk_buf_.reset();
    attn_out_buf_.reset();
    proj_out_buf_.reset();
    ffn_gate_buf_.reset();
    ffn_up_buf_.reset();
    ffn_act_buf_.reset();
    split_m_buf_.reset();
    split_l_buf_.reset();
    split_o_buf_.reset();
    ctx_mix_buf_.reset();
    k_ctx_buf_.reset();
    v_ctx_buf_.reset();
    f_rnn_buf_.reset();
    f_rnn_last_buf_.reset();
    base_logits_buf_.reset();
    markov_state_buf_.reset();
    markov_joint_buf_.reset();
    markov_raw_buf_.reset();
    markov_latent_buf_.reset();
    chunk_max_buf_.reset();
    chunk_l_buf_.reset();
    chunk_tok_buf_.reset();
    draft_tokens_buf_.reset();
    draft_probs_buf_.reset();
    sample_logits_buf_.reset();
    mk_guess_buf_.reset();
    mk_ctrl_buf_.reset();
    mk_rounds_buf_.reset();
    mk_state_buf_.reset();
    mk_latent_buf_.reset();
    mk_w1part_buf_.reset();
    mk_chunk_max_buf_.reset();
    mk_chunk_l_buf_.reset();
    mk_chunk_tok_buf_.reset();
    rope_table_buf_.reset();
    ctx_ = nullptr;
    initialized_ = false;
}

void DSparkDrafter::reset() {
    kv_.reset();
}

void DSparkDrafter::rollback(uint32_t new_ctx_len) {
    kv_.set_seq_len(new_ctx_len);
}

bool DSparkDrafter::encode_update_context(
    id<MTLCommandBuffer> cmd_buf,
    id<MTLBuffer> tap0,
    id<MTLBuffer> tap1,
    id<MTLBuffer> tap2,
    id<MTLBuffer> tap3,
    uint32_t num_tokens,
    uint32_t ctx_offset,
    std::string* err
) {
    if (!initialized_ || num_tokens == 0) {
        return true;
    }
    if (!kv_.ensure_capacity(ctx_offset + num_tokens, err)) {
        return false;
    }

    id<MTLBuffer> gguf_buf = ctx_->region_buffer(gguf_region_);
    const uint32_t D = static_cast<uint32_t>(cfg_.mtp_config.hidden_size);
    const uint32_t n_kv = static_cast<uint32_t>(cfg_.mtp_config.num_key_value_heads);
    const uint32_t hd = static_cast<uint32_t>(cfg_.mtp_config.head_dim);
    const uint32_t kv_dim = n_kv * hd;
    const float eps = cfg_.mtp_config.rms_norm_eps;
    const float theta = cfg_.mtp_config.rope_theta;

    id<MTLComputePipelineState> p_mix = ctx_->pipeline("dspark_ctx_mix_norm_f32");
    id<MTLComputePipelineState> p_gemm_q8 = ctx_->pipeline("gemm_q8_0_f32");
    id<MTLComputePipelineState> p_norm_h = ctx_->pipeline("rmsnorm_per_head_f32");
    id<MTLComputePipelineState> p_rope = ctx_->pipeline("rope_neox_tab_f32");
    id<MTLComputePipelineState> p_store = ctx_->pipeline("dspark_store_ctx_kv_f32");

    for (uint32_t start = 0; start < num_tokens; start += kMaxCtxChunk) {
        uint32_t T = std::min(kMaxCtxChunk, num_tokens - start);
        uint32_t cur_pos = ctx_offset + start;
        NSUInteger tap_off = static_cast<NSUInteger>(start) * D * sizeof(float);
        const NSUInteger mix_stride = static_cast<NSUInteger>(kMaxCtxChunk) * D * sizeof(float);
        const NSUInteger kv_stride = static_cast<NSUInteger>(kMaxCtxChunk) * kv_dim * sizeof(float);

        id<MTLComputeCommandEncoder> enc = [cmd_buf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        kv_.encode_use_global_pages(enc);

        // Wave 1: 3x layer ctx_mix + markov_ctx_mix in parallel
        [enc setComputePipelineState:p_mix];
        for (uint32_t l = 0; l < 3; ++l) {
            const LayerWeights& lw = blk_[l];
            InkDsparkMixParams mp{lw.ctx_mix, lw.ctx_norm, T, D, eps, 0};
            [enc setBuffer:tap0 offset:tap_off atIndex:0];
            [enc setBuffer:tap1 offset:tap_off atIndex:1];
            [enc setBuffer:tap2 offset:tap_off atIndex:2];
            [enc setBuffer:tap3 offset:tap_off atIndex:3];
            [enc setBuffer:gguf_buf offset:0 atIndex:4];
            [enc setBuffer:ctx_mix_buf_.mtl_buffer() offset:static_cast<NSUInteger>(l) * mix_stride atIndex:5];
            [enc setBytes:&mp length:sizeof(mp) atIndex:6];
            [enc dispatchThreadgroups:make_grid(T) threadsPerThreadgroup:make_grid(256)];
        }
        {
            InkDsparkMixParams mmp{markov_ctx_mix_off_, markov_ctx_norm_off_, T, D, eps, 0};
            [enc setBuffer:tap0 offset:tap_off atIndex:0];
            [enc setBuffer:tap1 offset:tap_off atIndex:1];
            [enc setBuffer:tap2 offset:tap_off atIndex:2];
            [enc setBuffer:tap3 offset:tap_off atIndex:3];
            [enc setBuffer:gguf_buf offset:0 atIndex:4];
            [enc setBuffer:f_rnn_buf_.mtl_buffer() offset:0 atIndex:5];
            [enc setBytes:&mmp length:sizeof(mmp) atIndex:6];
            [enc dispatchThreadgroups:make_grid(T) threadsPerThreadgroup:make_grid(256)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave 2: 3x (K_ctx, V_ctx) in parallel (6 GEMMs)
        const bool use_skinny_q8 = (T <= 8);
        const bool use_tiled_q8 = (!use_skinny_q8 && (D & 63u) == 0u);
        [enc setComputePipelineState:use_skinny_q8
            ? ctx_->pipeline("gemm_q8_0_x8_mma_f32")
            : (use_tiled_q8 ? ctx_->pipeline("gemm_tiled_q8_0_32x64_f32") : p_gemm_q8)];
        [enc setBuffer:gguf_buf offset:0 atIndex:0];
        MTLSize q8_grid = use_skinny_q8
            ? make_grid((kv_dim + 7) / 8)
            : (use_tiled_q8 ? make_grid((kv_dim + 63) / 64, (T + 31) / 32) : make_grid((kv_dim + 7) / 8, T));
        for (uint32_t l = 0; l < 3; ++l) {
            const LayerWeights& lw = blk_[l];
            NSUInteger m_off = static_cast<NSUInteger>(l) * mix_stride;
            NSUInteger k_off = static_cast<NSUInteger>(l) * kv_stride;
            InkGemmParams kp{lw.k_ctx, 0, 0, T, kv_dim, D, 0, 1.0f, 0};
            [enc setBuffer:ctx_mix_buf_.mtl_buffer() offset:m_off atIndex:1];
            [enc setBuffer:k_ctx_buf_.mtl_buffer() offset:k_off atIndex:2];
            [enc setBytes:&kp length:sizeof(kp) atIndex:3];
            [enc dispatchThreadgroups:q8_grid threadsPerThreadgroup:make_grid(128)];

            InkGemmParams vp{lw.v_ctx, 0, 0, T, kv_dim, D, 0, 1.0f, 0};
            [enc setBuffer:ctx_mix_buf_.mtl_buffer() offset:m_off atIndex:1];
            [enc setBuffer:v_ctx_buf_.mtl_buffer() offset:k_off atIndex:2];
            [enc setBytes:&vp length:sizeof(vp) atIndex:3];
            [enc dispatchThreadgroups:q8_grid threadsPerThreadgroup:make_grid(128)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave 3: 3x per-head norm on K_ctx in parallel
        [enc setComputePipelineState:p_norm_h];
        [enc setBuffer:gguf_buf offset:0 atIndex:1];
        for (uint32_t l = 0; l < 3; ++l) {
            const LayerWeights& lw = blk_[l];
            NSUInteger k_off = static_cast<NSUInteger>(l) * kv_stride;
            InkRmsNormParams nh{lw.k_ctx_norm, T * n_kv, hd, eps, 2, 0, 0};
            [enc setBuffer:k_ctx_buf_.mtl_buffer() offset:k_off atIndex:0];
            [enc setBuffer:k_ctx_buf_.mtl_buffer() offset:k_off atIndex:2];
            [enc setBytes:&nh length:sizeof(nh) atIndex:3];
            [enc dispatchThreadgroups:make_grid((T * n_kv + 3) / 4) threadsPerThreadgroup:make_grid(128)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave 4: 3x RoPE NeoX on K_ctx in parallel
        [enc setComputePipelineState:p_rope];
        for (uint32_t l = 0; l < 3; ++l) {
            NSUInteger k_off = static_cast<NSUInteger>(l) * kv_stride;
            InkRopeParams rp{T, n_kv, hd, cur_pos, theta, 0, 0, 0};
            [enc setBuffer:k_ctx_buf_.mtl_buffer() offset:k_off atIndex:0];
            [enc setBytes:&rp length:sizeof(rp) atIndex:1];
            [enc setBuffer:rope_table_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc dispatchThreadgroups:make_grid((hd / 2 + 31) / 32, n_kv, T)
                threadsPerThreadgroup:make_grid(32, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Wave 5: 3x Store K_ctx, V_ctx in parallel
        [enc setComputePipelineState:p_store];
        for (uint32_t l = 0; l < 3; ++l) {
            NSUInteger k_off = static_cast<NSUInteger>(l) * kv_stride;
            bool is_glob = kv_.is_global(l);
            InkDsparkKvStoreParams sp{};
            sp.T = T;
            sp.ctx_offset = cur_pos;
            sp.num_kv_heads = n_kv;
            sp.head_dim = hd;
            sp.is_global = is_glob ? 1u : 0u;
            sp.kv_ring_cap = is_glob ? kv_.global_page_tokens() : kv_.swa_ring_cap();
            sp.kv_is_fp8 = (kv_.kv_dtype() == KvDType::FP8_E4M3) ? 1u : 0u;
            [enc setBuffer:k_ctx_buf_.mtl_buffer() offset:k_off atIndex:0];
            [enc setBuffer:v_ctx_buf_.mtl_buffer() offset:k_off atIndex:1];
            [enc setBuffer:(is_glob ? nil : kv_.swa_k_buffer(l)) offset:0 atIndex:2];
            [enc setBuffer:(is_glob ? nil : kv_.swa_v_buffer(l)) offset:0 atIndex:3];
            [enc setBuffer:(is_glob ? kv_.global_page_table(l) : nil) offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc dispatchThreadgroups:make_grid((hd + 31) / 32, n_kv, T)
                threadsPerThreadgroup:make_grid(32, 1, 1)];
        }

        [enc endEncoding];

        // Copy newest token's f_rnn into f_rnn_last_buf_
        id<MTLBlitCommandEncoder> blit = [cmd_buf blitCommandEncoder];
        [blit copyFromBuffer:f_rnn_buf_.mtl_buffer()
                sourceOffset:static_cast<NSUInteger>(T - 1) * D * sizeof(float)
                    toBuffer:f_rnn_last_buf_.mtl_buffer()
           destinationOffset:0
                        size:D * sizeof(float)];
        [blit endEncoding];
    }

    kv_.set_seq_len(ctx_offset + num_tokens);
    return true;
}

bool DSparkDrafter::update_context(
    id<MTLBuffer> tap0,
    id<MTLBuffer> tap1,
    id<MTLBuffer> tap2,
    id<MTLBuffer> tap3,
    uint32_t num_tokens,
    uint32_t ctx_offset,
    std::string* err
) {
    if (!initialized_ || num_tokens == 0) {
        return true;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx_->queue() commandBuffer];
        if (!encode_update_context(cmd, tap0, tap1, tap2, tap3, num_tokens, ctx_offset, err)) {
            return false;
        }
        [cmd commit];
        MetalContext::wait_completed(cmd);
        return (cmd.status == MTLCommandBufferStatusCompleted);
    }
}

bool DSparkDrafter::draft_step(
    int32_t anchor_token,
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
    std::string* err
) {
    if (!initialized_) {
        if (err) *err = "DSparkDrafter not initialized";
        return false;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx_->queue() commandBuffer];
        if (pending_tokens > 0 && pending_tap0 != nil) {
            if (!encode_update_context(cmd, pending_tap0, pending_tap1, pending_tap2, pending_tap3,
                                       pending_tokens, pending_ctx_offset, err)) {
                return false;
            }
        }

        const uint32_t B = static_cast<uint32_t>(cfg_.mtp_config.block_size); // 8
        const uint32_t D = static_cast<uint32_t>(cfg_.mtp_config.hidden_size); // 2304
        const uint32_t n_q = static_cast<uint32_t>(cfg_.mtp_config.num_attention_heads); // 24
        const uint32_t n_kv = static_cast<uint32_t>(cfg_.mtp_config.num_key_value_heads); // 8
        const uint32_t hd = static_cast<uint32_t>(cfg_.mtp_config.head_dim); // 128
        const uint32_t inter = static_cast<uint32_t>(cfg_.mtp_config.intermediate_size); // 9216
        const uint32_t rank = static_cast<uint32_t>(cfg_.mtp_config.markov_rank); // 256
        const uint32_t unpadded_vocab = static_cast<uint32_t>(cfg_.unpadded_vocab_size); // 200058
        const uint32_t q_dim = n_q * hd;
        const uint32_t kv_dim = n_kv * hd;
        const float eps = cfg_.mtp_config.rms_norm_eps;
        const float theta = cfg_.mtp_config.rope_theta;
        const uint32_t cur_ctx_len = kv_.seq_len();
        const int32_t n_draft = std::clamp<int32_t>(max_drafts, 1, 7);

        *static_cast<int32_t*>(anchor_tok_buf_.contents()) = anchor_token;
        *static_cast<int32_t*>(draft_tokens_buf_.contents()) = anchor_token;

        id<MTLBuffer> gguf_buf = ctx_->region_buffer(gguf_region_);

        // Optional phase profiling (INK_PROF_DRAFT=1): one encoder per phase with timestamps
        static const bool prof = std::getenv("INK_PROF_DRAFT") != nullptr;
        id<MTLCounterSampleBuffer> sbuf = prof ? ctx_->create_timestamp_sample_buffer(128) : nil;
        static const bool prof_fine = prof && std::string(std::getenv("INK_PROF_DRAFT")) == "2";
        uint32_t n_phase = 0;
        id<MTLComputeCommandEncoder> enc = nil;
        auto phase = [&]() {
            if (!sbuf && enc) return;  // single encoder when not profiling
            if (enc) [enc endEncoding];
            if (sbuf) {
                MTLComputePassDescriptor* desc = [MTLComputePassDescriptor computePassDescriptor];
                desc.dispatchType = MTLDispatchTypeConcurrent;
                desc.sampleBufferAttachments[0].sampleBuffer = sbuf;
                desc.sampleBufferAttachments[0].startOfEncoderSampleIndex = n_phase * 2;
                desc.sampleBufferAttachments[0].endOfEncoderSampleIndex = n_phase * 2 + 1;
                n_phase++;
                enc = [cmd computeCommandEncoderWithDescriptor:desc];
            } else if (!enc) {
                enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            } else {
                return;
            }
            kv_.encode_use_global_pages(enc);
        };
        phase();
        auto barrier = [&]() {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };

        // 1. Anchor embedding + token_embd_norm + block input [8, 2304]
        {
            InkGemvParams ep{embed_w_off_, embed_s_off_, embed_b_off_, D, 1, 0, 1.0f};
            [enc setComputePipelineState:ctx_->pipeline("embedding_mlx8_f32")];
            [enc setBuffer:ctx_->region_buffer(embed_w_region_) offset:0 atIndex:0];
            [enc setBuffer:ctx_->region_buffer(embed_s_region_) offset:0 atIndex:1];
            [enc setBuffer:ctx_->region_buffer(embed_b_region_) offset:0 atIndex:2];
            [enc setBuffer:anchor_tok_buf_.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:anchor_emb_buf_.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            [enc dispatchThreadgroups:make_grid((D + 255) / 256, 1) threadsPerThreadgroup:make_grid(256, 1)];
            barrier();

            InkRmsNormParams np{token_embd_norm_off_, 1, D, eps, 2, 0, 0};
            [enc setComputePipelineState:ctx_->pipeline("rmsnorm_f32")];
            [enc setBuffer:anchor_emb_buf_.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:gguf_buf offset:0 atIndex:1];
            [enc setBuffer:anchor_norm_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:make_grid(1) threadsPerThreadgroup:make_grid(256)];
            barrier();

            [enc setComputePipelineState:ctx_->pipeline("dspark_build_block_input_f32")];
            [enc setBuffer:anchor_norm_buf_.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:gguf_buf offset:0 atIndex:1];
            [enc setBuffer:block_x_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&mask_embd_off_ length:sizeof(mask_embd_off_) atIndex:3];
            [enc setBytes:&D length:sizeof(D) atIndex:4];
            [enc setBytes:&B length:sizeof(B) atIndex:5];
            [enc dispatchThreadgroups:make_grid((D + 255) / 256, B) threadsPerThreadgroup:make_grid(256, 1)];
            barrier();
        }

        phase();
        // 2. 3-layer bidirectional DSpark backbone
        id<MTLComputePipelineState> p_norm = ctx_->pipeline("rmsnorm_f32");
        id<MTLComputePipelineState> p_norm_h = ctx_->pipeline("rmsnorm_per_head_f32");
        // Barrier-free register-fragment MMA GEMM (8 output rows per TG, split-K over 4 simdgroups)
        id<MTLComputePipelineState> p_gemm_q8 = ctx_->pipeline("gemm_q8_0_x8_mma_f32");
        const uint32_t q8_rows_per_tg = 8u;
        id<MTLComputePipelineState> p_rope = ctx_->pipeline("rope_neox_tab_f32");
        id<MTLComputePipelineState> p_attn_sp = ctx_->pipeline("dspark_attn_split_f32");
        id<MTLComputePipelineState> p_attn_red = ctx_->pipeline("dspark_attn_reduce_f32");
        id<MTLComputePipelineState> p_silu = ctx_->pipeline("silu_mul_f32");

        for (uint32_t l = 0; l < 3; ++l) {
            const LayerWeights& lw = blk_[l];
            bool is_glob = kv_.is_global(l);

            InkRmsNormParams anp{lw.attn_norm, B, D, eps, 2, 0, 0};
            [enc setComputePipelineState:p_norm];
            [enc setBuffer:block_x_buf_.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:gguf_buf offset:0 atIndex:1];
            [enc setBuffer:block_norm_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&anp length:sizeof(anp) atIndex:3];
            [enc dispatchThreadgroups:make_grid(B) threadsPerThreadgroup:make_grid(256)];
            barrier();

            if (prof_fine) phase();
            // Q, K, V projections in parallel (weights loaded ONCE across all B=8 tokens)
            [enc setComputePipelineState:p_gemm_q8];
            InkGemmParams qp{lw.q, 0, 0, B, q_dim, D, 0, 1.0f, 0};
            [enc setBuffer:gguf_buf offset:0 atIndex:0];
            [enc setBuffer:block_norm_buf_.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:q_blk_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&qp length:sizeof(qp) atIndex:3];
            [enc dispatchThreadgroups:make_grid((q_dim + q8_rows_per_tg - 1) / q8_rows_per_tg) threadsPerThreadgroup:make_grid(128)];

            InkGemmParams kp{lw.k, 0, 0, B, kv_dim, D, 0, 1.0f, 0};
            [enc setBuffer:k_blk_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&kp length:sizeof(kp) atIndex:3];
            [enc dispatchThreadgroups:make_grid((kv_dim + q8_rows_per_tg - 1) / q8_rows_per_tg) threadsPerThreadgroup:make_grid(128)];

            InkGemmParams vp{lw.v, 0, 0, B, kv_dim, D, 0, 1.0f, 0};
            [enc setBuffer:v_blk_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&vp length:sizeof(vp) atIndex:3];
            [enc dispatchThreadgroups:make_grid((kv_dim + q8_rows_per_tg - 1) / q8_rows_per_tg) threadsPerThreadgroup:make_grid(128)];
            barrier();

            if (prof_fine) phase();
            // Per-head Q/K norm in parallel
            InkRmsNormParams qnh{lw.q_norm, B * n_q, hd, eps, 2, 0, 0};
            [enc setComputePipelineState:p_norm_h];
            [enc setBuffer:q_blk_buf_.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:gguf_buf offset:0 atIndex:1];
            [enc setBuffer:q_blk_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&qnh length:sizeof(qnh) atIndex:3];
            [enc dispatchThreadgroups:make_grid((B * n_q + 3) / 4) threadsPerThreadgroup:make_grid(128)];

            InkRmsNormParams knh{lw.k_norm, B * n_kv, hd, eps, 2, 0, 0};
            [enc setBuffer:k_blk_buf_.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:k_blk_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&knh length:sizeof(knh) atIndex:3];
            [enc dispatchThreadgroups:make_grid((B * n_kv + 3) / 4) threadsPerThreadgroup:make_grid(128)];
            barrier();

            if (prof_fine) phase();
            // NeoX RoPE on Q & K in parallel
            [enc setComputePipelineState:p_rope];
            InkRopeParams rpq{B, n_q, hd, cur_ctx_len, theta, 0, 0, 0};
            [enc setBuffer:q_blk_buf_.mtl_buffer() offset:0 atIndex:0];
            [enc setBytes:&rpq length:sizeof(rpq) atIndex:1];
            [enc setBuffer:rope_table_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc dispatchThreadgroups:make_grid((hd / 2 + 31) / 32, n_q, B)
                threadsPerThreadgroup:make_grid(32, 1, 1)];

            InkRopeParams rpk{B, n_kv, hd, cur_ctx_len, theta, 0, 0, 0};
            [enc setBuffer:k_blk_buf_.mtl_buffer() offset:0 atIndex:0];
            [enc setBytes:&rpk length:sizeof(rpk) atIndex:1];
            [enc setBuffer:rope_table_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc dispatchThreadgroups:make_grid((hd / 2 + 31) / 32, n_kv, B)
                threadsPerThreadgroup:make_grid(32, 1, 1)];
            barrier();

            if (prof_fine) phase();
            // Split-KV bidirectional attention
            uint32_t valid_ctx = is_glob ? cur_ctx_len : std::min<uint32_t>(cur_ctx_len, 1025);
            // ~32 context keys per split TG: the per-split loop is latency-bound (8 queries x 3 heads per key)
            static const uint32_t draft_gran = std::getenv("INK_DRAFT_GRAN") ? std::max(4, std::atoi(std::getenv("INK_DRAFT_GRAN"))) : 32u;
            uint32_t n_splits = std::clamp<uint32_t>((valid_ctx + draft_gran - 1) / draft_gran, 1, kMaxDraftSplits);

            InkDsparkAttnParams ap{};
            ap.B = B;
            ap.ctx_len = cur_ctx_len;
            ap.num_q_heads = n_q;
            ap.num_kv_heads = n_kv;
            ap.head_dim = hd;
            ap.window_size = is_glob ? 0u : static_cast<uint32_t>(cfg_.mtp_config.sliding_window_size + 1);
            ap.kv_page_tokens = is_glob ? kv_.global_page_tokens() : kv_.swa_ring_cap();
            ap.kv_is_fp8 = (kv_.kv_dtype() == KvDType::FP8_E4M3) ? 1u : 0u;
            ap.scale = 1.0f / std::sqrt(static_cast<float>(hd));
            ap.num_splits = n_splits;

            [enc setComputePipelineState:p_attn_sp];
            [enc setBuffer:q_blk_buf_.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:k_blk_buf_.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:v_blk_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:(is_glob ? nil : kv_.swa_k_buffer(l)) offset:0 atIndex:3];
            [enc setBuffer:(is_glob ? nil : kv_.swa_v_buffer(l)) offset:0 atIndex:4];
            [enc setBuffer:(is_glob ? kv_.global_page_table(l) : nil) offset:0 atIndex:5];
            [enc setBuffer:split_m_buf_.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:split_l_buf_.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:split_o_buf_.mtl_buffer() offset:0 atIndex:8];
            [enc setBytes:&ap length:sizeof(ap) atIndex:9];
            [enc dispatchThreadgroups:make_grid(n_splits, n_kv) threadsPerThreadgroup:make_grid(128)];
            barrier();

            if (prof_fine) phase();
            [enc setComputePipelineState:p_attn_red];
            [enc setBuffer:split_m_buf_.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:split_l_buf_.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:split_o_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:attn_out_buf_.mtl_buffer() offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:make_grid(n_q, B) threadsPerThreadgroup:make_grid(32)];
            barrier();

            if (prof_fine) phase();
            // O projection + residual add into block_x_buf_
            InkGemmParams op{lw.o, 0, 0, B, D, q_dim, 1, 1.0f, 0};
            [enc setComputePipelineState:p_gemm_q8];
            [enc setBuffer:gguf_buf offset:0 atIndex:0];
            [enc setBuffer:attn_out_buf_.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:block_x_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&op length:sizeof(op) atIndex:3];
            [enc dispatchThreadgroups:make_grid((D + q8_rows_per_tg - 1) / q8_rows_per_tg) threadsPerThreadgroup:make_grid(128)];
            barrier();

            if (prof_fine) phase();
            // FFN norm + SwiGLU (gate & up in parallel) + residual add
            InkRmsNormParams fnp{lw.ffn_norm, B, D, eps, 2, 0, 0};
            [enc setComputePipelineState:p_norm];
            [enc setBuffer:block_x_buf_.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:gguf_buf offset:0 atIndex:1];
            [enc setBuffer:block_norm_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&fnp length:sizeof(fnp) atIndex:3];
            [enc dispatchThreadgroups:make_grid(B) threadsPerThreadgroup:make_grid(256)];
            barrier();

            if (prof_fine) phase();
            [enc setComputePipelineState:p_gemm_q8];
            InkGemmParams gp{lw.ffn_gate, 0, 0, B, inter, D, 0, 1.0f, 0};
            [enc setBuffer:gguf_buf offset:0 atIndex:0];
            [enc setBuffer:block_norm_buf_.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:ffn_gate_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:make_grid((inter + q8_rows_per_tg - 1) / q8_rows_per_tg) threadsPerThreadgroup:make_grid(128)];

            InkGemmParams up{lw.ffn_up, 0, 0, B, inter, D, 0, 1.0f, 0};
            [enc setBuffer:ffn_up_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&up length:sizeof(up) atIndex:3];
            [enc dispatchThreadgroups:make_grid((inter + q8_rows_per_tg - 1) / q8_rows_per_tg) threadsPerThreadgroup:make_grid(128)];
            barrier();

            if (prof_fine) phase();
            uint32_t silu_cnt = B * inter;
            [enc setComputePipelineState:p_silu];
            [enc setBuffer:ffn_gate_buf_.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:ffn_up_buf_.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:ffn_act_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&silu_cnt length:sizeof(silu_cnt) atIndex:3];
            [enc dispatchThreadgroups:make_grid((silu_cnt + 255) / 256) threadsPerThreadgroup:make_grid(256)];
            barrier();

            if (prof_fine) phase();
            InkGemmParams dp{lw.ffn_down, 0, 0, B, D, inter, 1, 1.0f, 0};
            [enc setComputePipelineState:p_gemm_q8];
            [enc setBuffer:gguf_buf offset:0 atIndex:0];
            [enc setBuffer:ffn_act_buf_.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:block_x_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&dp length:sizeof(dp) atIndex:3];
            [enc dispatchThreadgroups:make_grid((D + q8_rows_per_tg - 1) / q8_rows_per_tg) threadsPerThreadgroup:make_grid(128)];
            barrier();
        }

        if (prof_fine) phase();
        // 3. Final output_norm -> block_norm_buf_
        {
            InkRmsNormParams onp{output_norm_off_, B, D, eps, 2, 0, 0};
            [enc setComputePipelineState:p_norm];
            [enc setBuffer:block_x_buf_.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:gguf_buf offset:0 atIndex:1];
            [enc setBuffer:block_norm_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&onp length:sizeof(onp) atIndex:3];
            [enc dispatchThreadgroups:make_grid(B) threadsPerThreadgroup:make_grid(256)];
            barrier();
        }

        phase();
        // 4. Shared target lm_head[:200058] on h_draft[1..7] + Markov precompute_hf in parallel!
        {
            InkGemmParams lmp{lm_w_off_, lm_s_off_, lm_b_off_, 7, unpadded_vocab, D, 0, 1.0f, 0};
            [enc setComputePipelineState:ctx_->pipeline("gemm_mlx8_x8_mma_f32")];
            [enc setBuffer:ctx_->region_buffer(lm_w_region_) offset:0 atIndex:0];
            [enc setBuffer:ctx_->region_buffer(lm_s_region_) offset:0 atIndex:1];
            [enc setBuffer:ctx_->region_buffer(lm_b_region_) offset:0 atIndex:2];
            [enc setBuffer:block_norm_buf_.mtl_buffer() offset:static_cast<NSUInteger>(D) * sizeof(float) atIndex:3];
            [enc setBuffer:base_logits_buf_.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&lmp length:sizeof(lmp) atIndex:5];
            [enc dispatchThreadgroups:make_grid((unpadded_vocab + 7) / 8) threadsPerThreadgroup:make_grid(128)];

            InkDsparkMarkovParams pmp{};
            pmp.w1_off = markov_w1_off_;
            pmp.w2_off = markov_w2_w_off_;
            pmp.w2_bias_off = markov_w2_b_off_;
            pmp.jbias_off = joint_proj_b_off_;
            pmp.unpadded_vocab = unpadded_vocab;
            pmp.rank = rank;
            pmp.hidden_dim = D;
            uint32_t nd = static_cast<uint32_t>(n_draft);
            [enc setComputePipelineState:ctx_->pipeline("dspark_markov_precompute_hf_f32")];
            [enc setBuffer:block_norm_buf_.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:f_rnn_last_buf_.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:gguf_buf offset:0 atIndex:2];
            [enc setBuffer:markov_joint_buf_.mtl_buffer() offset:0 atIndex:3];
            [enc setBytes:&pmp length:sizeof(pmp) atIndex:4];
            [enc setBytes:&joint_proj_w_off_ length:sizeof(joint_proj_w_off_) atIndex:5];
            [enc setBytes:&nd length:sizeof(nd) atIndex:6];
            [enc dispatchThreadgroups:make_grid(rank * 3) threadsPerThreadgroup:make_grid(128)];
            barrier();
        }

        phase();
        // 5. Markov head. Default: parallel-in-time exact rounds (one w2 pass per round, usually 1-2
        //    rounds); INK_MARKOV_SEQ=1 runs the original one-slot-per-pass sequential loop.
        static const bool seq_markov = std::getenv("INK_MARKOV_SEQ") != nullptr;
        if (!seq_markov) {
            const uint32_t n_chunks = 256;
            InkDsparkMarkovParams mp{};
            mp.w1_off = markov_w1_off_;
            mp.w2_off = markov_w2_w_off_;
            mp.w2_bias_off = markov_w2_b_off_;
            mp.jbias_off = joint_proj_b_off_;
            mp.unpadded_vocab = unpadded_vocab;
            mp.rank = rank;
            mp.hidden_dim = D;
            mp.num_chunks = n_chunks;
            mp.softcap = cfg_.mtp_config.final_logit_softcapping;
            uint32_t* ctrl = static_cast<uint32_t*>(mk_ctrl_buf_.contents());
            ctrl[0] = 0u;
            ctrl[1] = static_cast<uint32_t>(n_draft);
            static_cast<int32_t*>(mk_guess_buf_.contents())[0] = anchor_token;

            auto enc_vocab = [&](uint32_t init) {
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)p_mk_vocab_];
                [enc setBuffer:base_logits_buf_.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:mk_latent_buf_.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:mk_ctrl_buf_.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:gguf_buf offset:0 atIndex:3];
                [enc setBuffer:mk_chunk_max_buf_.mtl_buffer() offset:0 atIndex:4];
                [enc setBuffer:mk_chunk_l_buf_.mtl_buffer() offset:0 atIndex:5];
                [enc setBuffer:mk_chunk_tok_buf_.mtl_buffer() offset:0 atIndex:6];
                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                [enc setBytes:&init length:sizeof(init) atIndex:8];
                [enc dispatchThreadgroups:make_grid(n_chunks) threadsPerThreadgroup:make_grid(128)];
                barrier();
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)p_mk_commit_];
                [enc setBuffer:mk_chunk_max_buf_.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:mk_chunk_l_buf_.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:mk_chunk_tok_buf_.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:mk_ctrl_buf_.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:mk_guess_buf_.mtl_buffer() offset:0 atIndex:4];
                [enc setBuffer:draft_tokens_buf_.mtl_buffer() offset:0 atIndex:5];
                [enc setBuffer:draft_probs_buf_.mtl_buffer() offset:0 atIndex:6];
                [enc setBuffer:mk_rounds_buf_.mtl_buffer() offset:0 atIndex:7];
                [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                [enc setBytes:&init length:sizeof(init) atIndex:9];
                [enc dispatchThreadgroups:make_grid(1) threadsPerThreadgroup:make_grid(224)];
                barrier();
            };

            enc_vocab(1u); // initial guesses: argmax(base + b)
            static const bool prof_rounds = prof && std::string(std::getenv("INK_PROF_DRAFT")) == "3";
            for (int32_t round = 0; round < n_draft; ++round) {
                if (prof_rounds) phase();
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)p_mk_w1part_];
                [enc setBuffer:mk_guess_buf_.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:mk_ctrl_buf_.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:gguf_buf offset:0 atIndex:2];
                [enc setBuffer:mk_w1part_buf_.mtl_buffer() offset:0 atIndex:3];
                [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                [enc setBytes:&joint_proj_w_off_ length:sizeof(joint_proj_w_off_) atIndex:5];
                [enc dispatchThreadgroups:make_grid(rank * 3) threadsPerThreadgroup:make_grid(32)];
                barrier();
                if (prof_rounds && round == 0) phase();
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)p_mk_chain_];
                [enc setBuffer:mk_ctrl_buf_.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:markov_joint_buf_.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:mk_w1part_buf_.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:gguf_buf offset:0 atIndex:3];
                [enc setBuffer:mk_state_buf_.mtl_buffer() offset:0 atIndex:4];
                [enc setBuffer:mk_latent_buf_.mtl_buffer() offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc setBytes:&joint_proj_w_off_ length:sizeof(joint_proj_w_off_) atIndex:7];
                [enc dispatchThreadgroups:make_grid(1) threadsPerThreadgroup:make_grid(rank * 3)];
                barrier();
                if (prof_rounds && round == 0) phase();
                enc_vocab(0u);
            }
        } else {
            // 5. Sequential Markov Recurrence (slots 0..n_draft-1 -> draft tokens 1..n_draft, zero CPU sync!)
            id<MTLComputePipelineState> p_step_state = ctx_->pipeline("dspark_markov_step_state_f32");
            id<MTLComputePipelineState> p_v1 = ctx_->pipeline("dspark_markov_vocab_stage1_f32");
            id<MTLComputePipelineState> p_v2 = ctx_->pipeline("dspark_markov_vocab_stage2_f32");

            const uint32_t n_chunks = 256;

            for (int32_t slot = 0; slot < n_draft; ++slot) {
                InkDsparkMarkovParams mp{};
                mp.w1_off = markov_w1_off_;
                mp.w2_off = markov_w2_w_off_;
                mp.w2_bias_off = markov_w2_b_off_;
                mp.jbias_off = joint_proj_b_off_;
                mp.unpadded_vocab = unpadded_vocab;
                mp.rank = rank;
                mp.hidden_dim = D;
                mp.slot_idx = static_cast<uint32_t>(slot);
                mp.num_chunks = n_chunks;
                mp.write_logits = 0;
                mp.softcap = cfg_.mtp_config.final_logit_softcapping;

                id<MTLBuffer> st_in = (slot & 1) ? markov_raw_buf_.mtl_buffer() : markov_state_buf_.mtl_buffer();
                id<MTLBuffer> st_out = (slot & 1) ? markov_state_buf_.mtl_buffer() : markov_raw_buf_.mtl_buffer();

                [enc setComputePipelineState:p_step_state];
                [enc setBuffer:st_in offset:0 atIndex:0];
                [enc setBuffer:draft_tokens_buf_.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:markov_joint_buf_.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:gguf_buf offset:0 atIndex:3];
                [enc setBuffer:st_out offset:0 atIndex:4];
                [enc setBuffer:markov_latent_buf_.mtl_buffer() offset:0 atIndex:5];
                [enc setBytes:&mp length:sizeof(mp) atIndex:6];
                [enc setBytes:&joint_proj_w_off_ length:sizeof(joint_proj_w_off_) atIndex:7];
                [enc dispatchThreadgroups:make_grid(rank) threadsPerThreadgroup:make_grid(32)];
                barrier();

                [enc setComputePipelineState:p_v1];
                [enc setBuffer:base_logits_buf_.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:markov_latent_buf_.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:gguf_buf offset:0 atIndex:2];
                [enc setBuffer:chunk_max_buf_.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:chunk_l_buf_.mtl_buffer() offset:0 atIndex:4];
                [enc setBuffer:chunk_tok_buf_.mtl_buffer() offset:0 atIndex:5];
                [enc setBuffer:sample_logits_buf_.mtl_buffer() offset:0 atIndex:6];
                [enc setBytes:&mp length:sizeof(mp) atIndex:7];
                [enc dispatchThreadgroups:make_grid(n_chunks) threadsPerThreadgroup:make_grid(128)];
                barrier();

                [enc setComputePipelineState:p_v2];
                [enc setBuffer:chunk_max_buf_.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:chunk_l_buf_.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:chunk_tok_buf_.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:draft_tokens_buf_.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:draft_probs_buf_.mtl_buffer() offset:0 atIndex:4];
                [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                [enc dispatchThreadgroups:make_grid(1) threadsPerThreadgroup:make_grid(1)];
                if (slot + 1 < n_draft) barrier();
            }
        }

        [enc endEncoding];
        [cmd commit];
        MetalContext::wait_completed(cmd);
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            if (err) *err = "DSpark draft command buffer failed";
            return false;
        }

        if (sbuf) {
            static int prof_calls = 0;
            if (++prof_calls % 16 == 0) {
                fprintf(stderr, "[draft-prof] phases(ms):");
                for (uint32_t ph = 0; ph < n_phase; ++ph) {
                    fprintf(stderr, " %.3f", ctx_->resolve_timestamp_ms(sbuf, ph * 2, ph * 2 + 1));
                }
                fprintf(stderr, " | total=%.3f ms (ctx_upd=%u)\n", (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0, pending_tokens);
            }
        }
        out.num_drafts = n_draft;
        out.markov_rounds = seq_markov ? n_draft : static_cast<int32_t>(static_cast<const uint32_t*>(mk_rounds_buf_.contents())[0]);
        out.gpu_ms = (cmd.GPUEndTime > cmd.GPUStartTime)
            ? (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0
            : 0.0;
        const int32_t* dtoks = static_cast<const int32_t*>(draft_tokens_buf_.contents());
        const float* dprobs = static_cast<const float*>(draft_probs_buf_.contents());
        for (int32_t i = 0; i < n_draft; ++i) {
            out.tokens[i] = dtoks[i + 1];
            out.confidences[i] = dprobs[i];
        }
        return true;
    }
}

} // namespace inkling
