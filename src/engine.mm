#include "qwen4/engine.h"

#include "qwen4/dflash2.h"
#include "qwen4/dspark_scheduler.h"
#include "qwen4/engram.h"
#include "qwen4/kernels.h"
#include "qwen4/kv_cache.h"
#include "qwen4/metal_ctx.h"
#include "qwen4/safetensors.h"

#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <utility>

namespace qwen4 {

namespace {

// A 512-token chunk already activates all 256 experts, so each chunk streams every expert's
// weights (~61 GB across 40 layers). Larger chunks amortize that sweep over more tokens.
constexpr int32_t kMaxBatchTokens = 2048;
constexpr int32_t kPrefillChunkSize = 2048;
constexpr uint32_t kQsaBatchTile = 128;          // queries per batched QSA tile (prefill / verify)
constexpr size_t kQsaScoresGrowBlocks = 16384;    // grow batched score scratch in 64K-token steps
// M=2048 prefill with --gpu-timings opens ~450 stage spans (~900 samples); keep ample headroom
// so tail layers are never mis-attributed to the last opened stage.
constexpr uint32_t kNumTimestampSamples = 4096;

struct TensorRef {
    id<MTLBuffer> buf = nil;
    uint64_t off = 0;
    uint32_t shard_idx = 0;
    bool valid = false;
};

struct HcWeights {
    TensorRef hc_norm;
    TensorRef down;
    TensorRef up;
    TensorRef inject; // unused on final hyper_connection_mixer
};

struct MoeWeights {
    TensorRef gate;
    TensorRef experts_gate_up;
    TensorRef experts_down;
    TensorRef shared_gate_proj;
    TensorRef shared_up_proj;
    TensorRef shared_down_proj;
    TensorRef shared_expert_gate;
};

struct DeltaNetWeights {
    TensorRef in_proj_qkv;
    TensorRef in_proj_z;
    TensorRef in_proj_a;
    TensorRef in_proj_b;
    TensorRef conv1d;
    TensorRef a_log;
    TensorRef dt_bias;
    TensorRef norm;
    TensorRef out_proj;
};

struct QsaWeights {
    TensorRef q_proj;
    TensorRef k_proj;
    TensorRef v_proj;
    TensorRef o_proj;
    TensorRef q_norm;
    TensorRef k_norm;
    TensorRef idx_qk_proj;
    TensorRef idx_q_norm;
    TensorRef idx_k_norm;
};

struct LayerWeights {
    LayerKind kind = LayerKind::DeltaNet;
    HcWeights attn_hc;
    HcWeights mlp_hc;
    DeltaNetWeights deltanet;
    QsaWeights qsa;
    MoeWeights moe;
};

struct PleWeights {
    TensorRef key_proj;
    TensorRef value_proj;
    TensorRef norm_key;
    TensorRef norm_query;
    TensorRef norm_conv;
    TensorRef conv1d;
};

struct MtpWeights {
    TensorRef pre_fc_norm_embedding;
    TensorRef pre_fc_norm_hidden;
    TensorRef fc_embedding;
    TensorRef fc_hidden;
    HcWeights mixer;
    LayerWeights layer0; // QSA + SparseMoE
};

enum class StageId : uint8_t {
    Embed = 0,
    DeltaNet,
    QsaIndexer,
    QsaAttn,
    Moe,
    EngramGpu,
    LmHead,
    MtpDraft,
};

struct TimestampSpan {
    StageId stage;
    uint32_t start_idx;
    uint32_t end_idx;
};

struct EngramSyncCtx {
    MetalContext* metal = nullptr;
    uint64_t evt_val = 0;
    std::chrono::steady_clock::time_point t0{};
    double elapsed_ms = 0.0;
};

void on_engram_complete(void* user_ctx) {
    auto* ctx = static_cast<EngramSyncCtx*>(user_ctx);
    if (!ctx) return;
    auto t1 = std::chrono::steady_clock::now();
    ctx->elapsed_ms = std::chrono::duration<double, std::milli>(t1 - ctx->t0).count();
    if (ctx->metal) {
        ctx->metal->signal_engram_event(ctx->evt_val);
    }
}

bool file_exists(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fclose(f);
    return true;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

} // namespace

struct Qwen4Engine::Impl {
    Qwen4Config cfg{};
    RuntimeOptions opts{};
    BpeTokenizer tokenizer;
    SafetensorsLoader loader;
    EngramLookup engram;
    MetalContext metal;
    KVCache kv;
    DFlash2DraftModel dflash2;
    DSparkScheduler dspark_dflash;
    DSparkScheduler dspark_mtp;

    SpecMode active_spec = SpecMode::Off;
    bool initialized = false;
    bool has_mtp_weights = false;

    // Weight table
    TensorRef embed_tokens;
    TensorRef lm_head;
    HcWeights final_mixer;
    std::vector<LayerWeights> layers;
    PleWeights ple;
    MtpWeights mtp;

    // Token history & generation state
    std::vector<int32_t> token_history;
    int32_t last_tok = 0;
    bool has_pending_token = false;
    int32_t pending_token = 0;
    uint64_t pending_engram_ticket = 0;
    EngramSyncCtx engram_sync{};
    std::mt19937_64 rng{42};
    std::vector<float> conf_scratch; // [vocab] CPU scratch for vectorized draft confidences

    // Reusable scratch buffers
    MetalBuffer token_ids_buf;        // [512] I32 shared
    MetalBuffer x_streams_buf;        // [512, 8192] BF16 private
    MetalBuffer x_hat_buf;            // [512, 8192] BF16 private
    MetalBuffer u_hc_buf;             // [512, 256] BF16 private
    MetalBuffer beta_inj_buf;         // [512, 4] F32 private
    MetalBuffer h_in_buf;             // [512, 2048] BF16 private
    MetalBuffer y_block_buf;          // [512, 2048] BF16 private

    // DeltaNet scratch
    MetalBuffer dn_qkv_buf;           // [512, 8192] BF16
    MetalBuffer dn_conv_out_buf;      // [512, 8192] BF16
    MetalBuffer dn_z_buf;             // [512, 4096] BF16
    MetalBuffer dn_a_buf;             // [512, 32] BF16
    MetalBuffer dn_b_buf;             // [512, 32] BF16
    MetalBuffer dn_o_tmp_buf;         // [512, 4096] F32
    MetalBuffer dn_norm_out_buf;      // [512, 4096] BF16
    MetalBuffer dn_q_norm_buf;        // [512, 32, 128] F32
    MetalBuffer dn_k_norm_buf;        // [512, 32, 128] F32
    MetalBuffer dn_u_buf;             // [512, 32, 128] F32
    MetalBuffer dn_w_buf;             // [512, 32, 128] F32
    MetalBuffer dn_gamma_buf;         // [512, 32] F32

    // QSA scratch
    MetalBuffer qsa_q_proj_buf;       // [512, 8192] BF16
    MetalBuffer qsa_k_proj_buf;       // [512, 512] BF16
    MetalBuffer qsa_v_proj_buf;       // [512, 512] BF16
    MetalBuffer qsa_idx_qk_buf;       // [512, 640] BF16
    MetalBuffer qsa_q_ready_buf;      // [512, 4096] BF16
    MetalBuffer qsa_idx_q_ready_buf;  // [512, 512] BF16
    MetalBuffer qsa_block_scores_buf; // [max_blocks] F32
    MetalBuffer qsa_topk_state_buf;   // sizeof(QsaTopKState)
    MetalBuffer qsa_selected_buf;     // [1024] U32
    MetalBuffer qsa_split_m_buf;      // [16, 8] F32
    MetalBuffer qsa_split_l_buf;      // [16, 8] F32
    MetalBuffer qsa_split_o_buf;      // [16, 8, 256] F32
    MetalBuffer qsa_attn_out_buf;     // [512, 4096] BF16

    // Batched (M > 1) QSA scratch: tile-local [kQsaBatchTile, ...]
    MetalBuffer qsa_bscores_buf;      // [kQsaBatchTile, cap_blocks] F32 (grown lazily)
    size_t qsa_bscores_cap_blocks = 0;
    MetalBuffer qsa_bselected_buf;    // [kQsaBatchTile, 512] U32
    MetalBuffer qsa_bcounts_buf;      // [kQsaBatchTile] U32
    MetalBuffer qsa_bsplit_m_buf;     // [kQsaBatchTile, 16, 8] F32
    MetalBuffer qsa_bsplit_l_buf;     // [kQsaBatchTile, 16, 8] F32
    MetalBuffer qsa_bsplit_o_buf;     // [kQsaBatchTile, 16, 8, 256] F32

    // MoE scratch
    MetalBuffer moe_logits_buf;       // [512, 256] F32
    MetalBuffer moe_topk_ids_buf;     // [512, 8] I32
    MetalBuffer moe_topk_weights_buf; // [512, 8] F32
    MetalBuffer moe_expert_counts_buf;// [256] U32
    MetalBuffer moe_expert_offsets_buf;// [257] U32
    MetalBuffer moe_sorted_slots_buf; // [512 * 8] U32
    MetalBuffer moe_slot_inter_buf;   // [512 * 8, 512] BF16
    MetalBuffer moe_slot_out_buf;     // [512 * 8, 2048] BF16
    MetalBuffer moe_shared_inter_buf; // [512, 512] BF16
    MetalBuffer moe_shared_out_buf;   // [512, 2048] BF16
    MetalBuffer moe_shared_gate_buf;  // [512] F32
    MetalBuffer moe_active_experts_buf; // [256] U32 compacted active expert ids (M > 1)
    MetalBuffer moe_indirect_args_buf;  // [8] U32: {gate_up grid xyz, n, down grid xyz, 0}

    // Layer-2 PLE / Engram scratch
    MetalBuffer engram_shared_buf;    // [512, 2048] BF16 shared
    MetalBuffer ple_K_buf;            // [512, 8192] BF16
    MetalBuffer ple_V_buf;            // [512, 2048] BF16
    MetalBuffer ple_Q_buf;            // [512, 8192] BF16
    MetalBuffer ple_G_buf;            // [512, 8192] BF16
    MetalBuffer ple_G_norm_buf;       // [512, 8192] BF16

    // DFlash2 taps & MTP scratch
    MetalBuffer dflash_taps_buf;      // [512, 10240] BF16 private
    MetalBuffer mtp_hidden_buf;       // [512, 8192] BF16 private (trunk X^40 for prefill/verify)
    MetalBuffer mtp_prev_hidden_buf;  // [1, 8192] BF16 private (X^40 of last committed token)
    MetalBuffer mtp_e_norm_buf;       // [512, 2048] BF16 private
    MetalBuffer mtp_e_proj_buf;       // [512, 2048] BF16 private
    MetalBuffer mtp_h_norm_buf;       // [512, 8192] BF16 private
    MetalBuffer mtp_h_proj_buf;       // [512, 8192] BF16 private
    MetalBuffer mtp_streams_buf;      // [512, 8192] BF16 private
    MetalBuffer mtp_draft_h_buf;      // [8192] BF16 private (chaining draft hidden state)

    // Logits & Argmax scratch
    MetalBuffer logits_f32_buf;       // [8, vocab_size] F32 shared
    MetalBuffer argmax_vals_buf;      // [256] F32 private
    MetalBuffer argmax_idxs_buf;      // [256] I32 private
    MetalBuffer out_tokens_buf;       // [8] I32 shared

    // Optional GPU timestamp sample buffer for --gpu-timings
    id<MTLCounterSampleBuffer> ts_sample_buf = nil;

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------

    bool resolve_tensor(const std::string& name, TensorRef& out, bool required, std::string* err) const {
        const TensorInfo* ti = loader.find(name);
        if (!ti) {
            if (required && err) {
                *err = "Missing required tensor: " + name;
            }
            return !required;
        }
        id<MTLBuffer> buf = nil;
        uint64_t rel_off = 0;
        if (!metal.resolve_region(ti->shard_idx, ti->byte_offset, ti->nbytes, &buf, &rel_off) || !buf) {
            if (required && err) {
                *err = "Tensor shard not mapped to Metal GPU: " + name;
            }
            return !required;
        }
        out.buf = buf;
        out.off = rel_off;
        out.shard_idx = ti->shard_idx;
        out.valid = true;
        return true;
    }

    bool resolve_hc(const std::string& prefix, HcWeights& hc, bool has_inject, std::string* err) const {
        if (!resolve_tensor(prefix + ".hc_norm.weight", hc.hc_norm, true, err)) return false;
        if (!resolve_tensor(prefix + ".input_mix_weight_down.weight", hc.down, true, err)) return false;
        if (!resolve_tensor(prefix + ".input_mix_weight_up.weight", hc.up, true, err)) return false;
        if (has_inject) {
            if (!resolve_tensor(prefix + ".block_inject_weight.weight", hc.inject, true, err)) return false;
        }
        return true;
    }

    bool resolve_moe(const std::string& prefix, MoeWeights& moe, std::string* err) const {
        if (!resolve_tensor(prefix + ".gate.weight", moe.gate, true, err)) return false;
        if (!resolve_tensor(prefix + ".experts.gate_up_proj", moe.experts_gate_up, true, err)) return false;
        if (!resolve_tensor(prefix + ".experts.down_proj", moe.experts_down, true, err)) return false;
        if (!resolve_tensor(prefix + ".shared_expert.gate_proj.weight", moe.shared_gate_proj, true, err)) return false;
        if (!resolve_tensor(prefix + ".shared_expert.up_proj.weight", moe.shared_up_proj, true, err)) return false;
        if (!resolve_tensor(prefix + ".shared_expert.down_proj.weight", moe.shared_down_proj, true, err)) return false;
        if (!resolve_tensor(prefix + ".shared_expert_gate.weight", moe.shared_expert_gate, true, err)) return false;
        return true;
    }

    bool resolve_qsa(const std::string& prefix, QsaWeights& qsa, std::string* err) const {
        if (!resolve_tensor(prefix + ".q_proj.weight", qsa.q_proj, true, err)) return false;
        if (!resolve_tensor(prefix + ".k_proj.weight", qsa.k_proj, true, err)) return false;
        if (!resolve_tensor(prefix + ".v_proj.weight", qsa.v_proj, true, err)) return false;
        if (!resolve_tensor(prefix + ".o_proj.weight", qsa.o_proj, true, err)) return false;
        if (!resolve_tensor(prefix + ".q_norm.weight", qsa.q_norm, true, err)) return false;
        if (!resolve_tensor(prefix + ".k_norm.weight", qsa.k_norm, true, err)) return false;
        if (!resolve_tensor(prefix + ".indexer.index_qk_proj.weight", qsa.idx_qk_proj, true, err)) return false;
        if (!resolve_tensor(prefix + ".indexer.q_layernorm.weight", qsa.idx_q_norm, true, err)) return false;
        if (!resolve_tensor(prefix + ".indexer.k_layernorm.weight", qsa.idx_k_norm, true, err)) return false;
        if (qsa.q_norm.shard_idx != qsa.k_norm.shard_idx || qsa.q_norm.shard_idx != qsa.idx_q_norm.shard_idx) {
            if (err) {
                *err = "QSA norm tensors unexpectedly span shards under " + prefix;
            }
            return false;
        }
        return true;
    }

    bool resolve_all_weights(std::string* err) {
        if (!resolve_tensor("model.language_model.embed_tokens.weight", embed_tokens, true, err)) return false;
        if (!resolve_tensor("lm_head.weight", lm_head, true, err)) return false;
        if (!resolve_hc("model.language_model.hyper_connection_mixer", final_mixer, false, err)) return false;

        layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
        for (int32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            LayerWeights& lw = layers[static_cast<size_t>(i)];
            lw.kind = cfg.layer_kind(i);
            const std::string p = "model.language_model.layers." + std::to_string(i);
            if (!resolve_hc(p + ".attn_hyper_connection", lw.attn_hc, true, err)) return false;
            if (!resolve_hc(p + ".mlp_hyper_connection", lw.mlp_hc, true, err)) return false;
            if (!resolve_moe(p + ".mlp", lw.moe, err)) return false;

            if (lw.kind == LayerKind::DeltaNet) {
                const std::string dp = p + ".linear_attn";
                if (!resolve_tensor(dp + ".in_proj_qkv.weight", lw.deltanet.in_proj_qkv, true, err)) return false;
                if (!resolve_tensor(dp + ".in_proj_z.weight", lw.deltanet.in_proj_z, true, err)) return false;
                if (!resolve_tensor(dp + ".in_proj_a.weight", lw.deltanet.in_proj_a, true, err)) return false;
                if (!resolve_tensor(dp + ".in_proj_b.weight", lw.deltanet.in_proj_b, true, err)) return false;
                if (!resolve_tensor(dp + ".conv1d.weight", lw.deltanet.conv1d, true, err)) return false;
                if (!resolve_tensor(dp + ".A_log", lw.deltanet.a_log, true, err)) return false;
                if (!resolve_tensor(dp + ".dt_bias", lw.deltanet.dt_bias, true, err)) return false;
                if (!resolve_tensor(dp + ".norm.weight", lw.deltanet.norm, true, err)) return false;
                if (!resolve_tensor(dp + ".out_proj.weight", lw.deltanet.out_proj, true, err)) return false;
            } else {
                if (!resolve_qsa(p + ".self_attn", lw.qsa, err)) return false;
            }
        }

        if (cfg.has_engram) {
            const std::string pp = "model.language_model.layers." + std::to_string(cfg.engram_layer_idx) + ".ple";
            if (!resolve_tensor(pp + ".key_proj.weight", ple.key_proj, true, err)) return false;
            if (!resolve_tensor(pp + ".value_proj.weight", ple.value_proj, true, err)) return false;
            if (!resolve_tensor(pp + ".norm_key.weight", ple.norm_key, true, err)) return false;
            if (!resolve_tensor(pp + ".norm_query.weight", ple.norm_query, true, err)) return false;
            if (!resolve_tensor(pp + ".norm_conv.weight", ple.norm_conv, true, err)) return false;
            if (!resolve_tensor(pp + ".conv1d.weight", ple.conv1d, true, err)) return false;
        }

        has_mtp_weights = false;
        if (cfg.num_nextn_predict_layers > 0 && loader.find("mtp.pre_fc_norm_embedding.weight") != nullptr) {
            std::string mtp_err;
            bool ok = true;
            ok = ok && resolve_tensor("mtp.pre_fc_norm_embedding.weight", mtp.pre_fc_norm_embedding, true, &mtp_err);
            ok = ok && resolve_tensor("mtp.pre_fc_norm_hidden.weight", mtp.pre_fc_norm_hidden, true, &mtp_err);
            ok = ok && resolve_tensor("mtp.fc_embedding.weight", mtp.fc_embedding, true, &mtp_err);
            ok = ok && resolve_tensor("mtp.fc_hidden.weight", mtp.fc_hidden, true, &mtp_err);
            ok = ok && resolve_hc("mtp.hyper_connection_mixer", mtp.mixer, false, &mtp_err);
            ok = ok && resolve_hc("mtp.layers.0.attn_hyper_connection", mtp.layer0.attn_hc, true, &mtp_err);
            ok = ok && resolve_hc("mtp.layers.0.mlp_hyper_connection", mtp.layer0.mlp_hc, true, &mtp_err);
            ok = ok && resolve_qsa("mtp.layers.0.self_attn", mtp.layer0.qsa, &mtp_err);
            ok = ok && resolve_moe("mtp.layers.0.mlp", mtp.layer0.moe, &mtp_err);
            if (!ok) {
                if (opts.verbose) {
                    fprintf(stderr, "[engine] Warning: partial MTP weights (%s), MTP disabled\n", mtp_err.c_str());
                }
            } else {
                mtp.layer0.kind = LayerKind::QSA;
                has_mtp_weights = true;
            }
        }
        return true;
    }

    bool alloc_scratch(std::string* err) {
        const size_t M = static_cast<size_t>(kMaxBatchTokens);
        const size_t D = static_cast<size_t>(cfg.hidden_size);       // 2048
        const size_t HC = static_cast<size_t>(cfg.hc_dim());         // 8192
        const size_t V = static_cast<size_t>(cfg.vocab_size);        // 248320
        const size_t max_blocks = static_cast<size_t>(std::max(1, opts.max_context / cfg.qsa_block_size));

        auto alloc_p = [&](MetalBuffer& dst, size_t bytes, const char* lbl) -> bool {
            dst = metal.alloc_private(bytes, lbl);
            if (!dst && err) *err = std::string("Failed to allocate Metal buffer: ") + lbl;
            return static_cast<bool>(dst);
        };
        auto alloc_s = [&](MetalBuffer& dst, size_t bytes, const char* lbl) -> bool {
            dst = metal.alloc_shared(bytes, lbl);
            if (!dst && err) *err = std::string("Failed to allocate Metal shared buffer: ") + lbl;
            return static_cast<bool>(dst);
        };

        bool ok = true;
        ok = ok && alloc_s(token_ids_buf, M * sizeof(int32_t), "token_ids");
        ok = ok && alloc_p(x_streams_buf, M * HC * 2, "x_streams");
        ok = ok && alloc_p(x_hat_buf, M * HC * 2, "x_hat");
        ok = ok && alloc_p(u_hc_buf, M * static_cast<size_t>(cfg.hc_lowrank) * 2, "u_hc");
        ok = ok && alloc_p(beta_inj_buf, M * static_cast<size_t>(cfg.hc_count) * sizeof(float), "beta_inj");
        ok = ok && alloc_p(h_in_buf, M * D * 2, "h_in");
        ok = ok && alloc_p(y_block_buf, M * D * 2, "y_block");

        ok = ok && alloc_p(dn_qkv_buf, M * 8192 * 2, "dn_qkv");
        ok = ok && alloc_p(dn_conv_out_buf, M * 8192 * 2, "dn_conv_out");
        ok = ok && alloc_p(dn_z_buf, M * 4096 * 2, "dn_z");
        ok = ok && alloc_p(dn_a_buf, M * 32 * 2, "dn_a");
        ok = ok && alloc_p(dn_b_buf, M * 32 * 2, "dn_b");
        ok = ok && alloc_p(dn_o_tmp_buf, M * 4096 * sizeof(float), "dn_o_tmp");
        ok = ok && alloc_p(dn_norm_out_buf, M * 4096 * 2, "dn_norm_out");
        ok = ok && alloc_p(dn_q_norm_buf, M * 4096 * sizeof(float), "dn_q_norm");
        ok = ok && alloc_p(dn_k_norm_buf, M * 4096 * sizeof(float), "dn_k_norm");
        ok = ok && alloc_p(dn_u_buf, M * 4096 * sizeof(float), "dn_u");
        ok = ok && alloc_p(dn_w_buf, M * 4096 * sizeof(float), "dn_w");
        ok = ok && alloc_p(dn_gamma_buf, M * 32 * sizeof(float), "dn_gamma");

        ok = ok && alloc_p(qsa_q_proj_buf, M * 8192 * 2, "qsa_q_proj");
        ok = ok && alloc_p(qsa_k_proj_buf, M * 512 * 2, "qsa_k_proj");
        ok = ok && alloc_p(qsa_v_proj_buf, M * 512 * 2, "qsa_v_proj");
        ok = ok && alloc_p(qsa_idx_qk_buf, M * 640 * 2, "qsa_idx_qk");
        ok = ok && alloc_p(qsa_q_ready_buf, M * 4096 * 2, "qsa_q_ready");
        ok = ok && alloc_p(qsa_idx_q_ready_buf, M * 512 * 2, "qsa_idx_q_ready");
        ok = ok && alloc_p(qsa_block_scores_buf, max_blocks * sizeof(float), "qsa_block_scores");
        ok = ok && alloc_p(qsa_topk_state_buf, sizeof(kernels::QsaTopKState), "qsa_topk_state");
        ok = ok && alloc_p(qsa_selected_buf, 1024 * sizeof(uint32_t), "qsa_selected");
        ok = ok && alloc_p(qsa_split_m_buf, 16 * 8 * sizeof(float), "qsa_split_m");
        ok = ok && alloc_p(qsa_split_l_buf, 16 * 8 * sizeof(float), "qsa_split_l");
        ok = ok && alloc_p(qsa_split_o_buf, 16 * 8 * 256 * sizeof(float), "qsa_split_o");
        ok = ok && alloc_p(qsa_attn_out_buf, M * 4096 * 2, "qsa_attn_out");
        {
            const size_t T = kQsaBatchTile;
            const size_t splits = kernels::kQsaFlashSplits;
            ok = ok && alloc_p(qsa_bselected_buf, T * kernels::kQsaTopBlocks * sizeof(uint32_t), "qsa_bselected");
            ok = ok && alloc_p(qsa_bcounts_buf, T * sizeof(uint32_t), "qsa_bcounts");
            ok = ok && alloc_p(qsa_bsplit_m_buf, T * 16 * splits * sizeof(float), "qsa_bsplit_m");
            ok = ok && alloc_p(qsa_bsplit_l_buf, T * 16 * splits * sizeof(float), "qsa_bsplit_l");
            ok = ok && alloc_p(qsa_bsplit_o_buf, T * 16 * splits * 256 * sizeof(float), "qsa_bsplit_o");
        }

        ok = ok && alloc_p(moe_logits_buf, M * static_cast<size_t>(cfg.num_experts) * sizeof(float), "moe_logits");
        ok = ok && alloc_p(moe_topk_ids_buf, M * static_cast<size_t>(cfg.num_experts_per_tok) * sizeof(int32_t), "moe_topk_ids");
        ok = ok && alloc_p(moe_topk_weights_buf, M * static_cast<size_t>(cfg.num_experts_per_tok) * sizeof(float), "moe_topk_weights");
        ok = ok && alloc_p(moe_expert_counts_buf, static_cast<size_t>(cfg.num_experts) * sizeof(uint32_t), "moe_expert_counts");
        ok = ok && alloc_p(moe_expert_offsets_buf, static_cast<size_t>(cfg.num_experts + 1) * sizeof(uint32_t), "moe_expert_offsets");
        ok = ok && alloc_p(moe_sorted_slots_buf, M * static_cast<size_t>(cfg.num_experts_per_tok) * sizeof(uint32_t), "moe_sorted_slots");
        ok = ok && alloc_p(moe_slot_inter_buf, M * static_cast<size_t>(cfg.num_experts_per_tok) * static_cast<size_t>(cfg.moe_intermediate_size) * 2, "moe_slot_inter");
        ok = ok && alloc_p(moe_slot_out_buf, M * static_cast<size_t>(cfg.num_experts_per_tok) * D * 2, "moe_slot_out");
        ok = ok && alloc_p(moe_shared_inter_buf, M * static_cast<size_t>(cfg.shared_expert_intermediate_size) * 2, "moe_shared_inter");
        ok = ok && alloc_p(moe_shared_out_buf, M * D * 2, "moe_shared_out");
        ok = ok && alloc_p(moe_shared_gate_buf, M * sizeof(float), "moe_shared_gate");
        ok = ok && alloc_p(moe_active_experts_buf, static_cast<size_t>(cfg.num_experts) * sizeof(uint32_t), "moe_active_experts");
        ok = ok && alloc_p(moe_indirect_args_buf, 8 * sizeof(uint32_t), "moe_indirect_args");

        ok = ok && alloc_s(engram_shared_buf, std::max<size_t>(M * D * 2, engram.required_shared_bytes(kMaxBatchTokens)), "engram_shared");
        ok = ok && alloc_p(ple_K_buf, M * HC * 2, "ple_K");
        ok = ok && alloc_p(ple_V_buf, M * D * 2, "ple_V");
        ok = ok && alloc_p(ple_Q_buf, M * HC * 2, "ple_Q");
        ok = ok && alloc_p(ple_G_buf, M * HC * 2, "ple_G");
        ok = ok && alloc_p(ple_G_norm_buf, M * HC * 2, "ple_G_norm");

        ok = ok && alloc_p(dflash_taps_buf, M * 5ULL * D * 2, "dflash_taps");
        ok = ok && alloc_p(mtp_hidden_buf, M * HC * 2, "mtp_hidden");
        ok = ok && alloc_p(mtp_prev_hidden_buf, HC * 2, "mtp_prev_hidden");
        ok = ok && alloc_p(mtp_e_norm_buf, M * D * 2, "mtp_e_norm");
        ok = ok && alloc_p(mtp_e_proj_buf, M * D * 2, "mtp_e_proj");
        ok = ok && alloc_p(mtp_h_norm_buf, M * HC * 2, "mtp_h_norm");
        ok = ok && alloc_p(mtp_h_proj_buf, M * HC * 2, "mtp_h_proj");
        ok = ok && alloc_p(mtp_streams_buf, M * HC * 2, "mtp_streams");
        ok = ok && alloc_p(mtp_draft_h_buf, HC * 2, "mtp_draft_h");

        ok = ok && alloc_s(logits_f32_buf, 8ULL * V * sizeof(float), "logits_f32");
        ok = ok && alloc_p(argmax_vals_buf, kernels::kArgmaxMaxChunks * sizeof(float), "argmax_vals");
        ok = ok && alloc_p(argmax_idxs_buf, kernels::kArgmaxMaxChunks * sizeof(int32_t), "argmax_idxs");
        ok = ok && alloc_s(out_tokens_buf, 8ULL * sizeof(int32_t), "out_tokens");

        if (ok && metal.device_info().supports_timestamp_counters) {
            ts_sample_buf = metal.create_timestamp_sample_buffer(kNumTimestampSamples);
        }
        return ok;
    }

    // -------------------------------------------------------------------------
    // Encoder & Dispatch Helpers
    // -------------------------------------------------------------------------

    // Grows the batched QSA score scratch so a kQsaBatchTile x nb tile fits for
    // any query ending at absolute position `pos_end` (exclusive). Must be called
    // BEFORE encoding (never mid-command-buffer).
    bool ensure_qsa_batch_scores(uint32_t pos_end, std::string* err) {
        const size_t nb_needed = static_cast<size_t>(pos_end) / static_cast<size_t>(cfg.qsa_block_size);
        if (nb_needed <= qsa_bscores_cap_blocks && qsa_bscores_buf) {
            return true;
        }
        size_t cap = ((nb_needed + kQsaScoresGrowBlocks - 1) / kQsaScoresGrowBlocks) * kQsaScoresGrowBlocks;
        cap = std::max<size_t>(cap, kQsaScoresGrowBlocks);
        MetalBuffer nb = metal.alloc_private(static_cast<size_t>(kQsaBatchTile) * cap * sizeof(float), "qsa_bscores");
        if (!nb) {
            if (err) *err = "Out of memory growing batched QSA score scratch (" + std::to_string(cap) + " blocks)";
            return false;
        }
        qsa_bscores_buf = std::move(nb);
        qsa_bscores_cap_blocks = cap;
        return true;
    }

    struct StageTracker {
        MetalContext* metal = nullptr;
        id<MTLCounterSampleBuffer> sample_buf = nil;
        bool active = false;
        uint32_t next_sample = 0;
        std::vector<TimestampSpan> spans;

        id<MTLComputeCommandEncoder> begin_stage(id<MTLCommandBuffer> cmd,
                                                 id<MTLComputeCommandEncoder> cur_enc,
                                                 StageId stage,
                                                 uint32_t& out_start_idx) {
            if (!active || !sample_buf || (next_sample + 2) > kNumTimestampSamples) {
                return cur_enc ? cur_enc : [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            }
            if (cur_enc) {
                [cur_enc endEncoding];
            }
            MTLComputePassDescriptor* desc = [MTLComputePassDescriptor computePassDescriptor];
            desc.dispatchType = MTLDispatchTypeConcurrent;
            desc.sampleBufferAttachments[0].sampleBuffer = sample_buf;
            desc.sampleBufferAttachments[0].startOfEncoderSampleIndex = next_sample;
            desc.sampleBufferAttachments[0].endOfEncoderSampleIndex = next_sample + 1;
            out_start_idx = next_sample;
            spans.push_back({stage, next_sample, next_sample + 1});
            next_sample += 2;
            return [cmd computeCommandEncoderWithDescriptor:desc];
        }

        void accumulate(StageTimings& st) const {
            if (!active || !sample_buf) return;
            for (const auto& sp : spans) {
                double ms = metal->resolve_timestamp_ms(sample_buf, sp.start_idx, sp.end_idx);
                switch (sp.stage) {
                    case StageId::Embed:      st.embed_ms += ms; break;
                    case StageId::DeltaNet:   st.deltanet_ms += ms; break;
                    case StageId::QsaIndexer: st.qsa_indexer_ms += ms; break;
                    case StageId::QsaAttn:    st.qsa_attn_ms += ms; break;
                    case StageId::Moe:        st.moe_ms += ms; break;
                    case StageId::EngramGpu:  st.engram_gpu_ms += ms; break;
                    case StageId::LmHead:     st.lm_head_ms += ms; break;
                    case StageId::MtpDraft:   st.mtp_draft_ms += ms; break;
                }
            }
        }
    };

    void encode_linear(id<MTLComputeCommandEncoder> enc,
                       const TensorRef& w,
                       id<MTLBuffer> x_buf,
                       uint64_t x_off,
                       id<MTLBuffer> y_buf,
                       uint64_t y_off,
                       uint32_t M,
                       uint32_t N,
                       uint32_t K,
                       bool add_residual,
                       bool to_f32) {
        if (M == 1) {
            const char* kname = kernels::select_gemv_bf16_kernel(w.off, K, to_f32);
            [enc setComputePipelineState:metal.pipeline(kname)];
            kernels::GemvParams p{w.off, K, N, add_residual ? 1U : 0U, 0U};
            [enc setBuffer:w.buf offset:0 atIndex:0];
            [enc setBuffer:x_buf offset:x_off atIndex:1];
            [enc setBuffer:y_buf offset:y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(kernels::gemv_threadgroups(N), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kernels::kGemvThreadsPerTG, 1, 1)];
        } else if (M <= kernels::kGemmSkinnyMaxM) {
            const char* kname = to_f32 ? kernels::kKernelGemmSkinnyBf16ToF32 : kernels::kKernelGemmSkinnyBf16;
            [enc setComputePipelineState:metal.pipeline(kname)];
            kernels::GemmParams p{w.off, M, N, K, add_residual ? 1U : 0U};
            [enc setBuffer:w.buf offset:0 atIndex:0];
            [enc setBuffer:x_buf offset:x_off atIndex:1];
            [enc setBuffer:y_buf offset:y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            uint32_t tgs = (N + kernels::kGemmSkinnyRowsPerTG - 1U) / kernels::kGemmSkinnyRowsPerTG;
            [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kernels::kGemmSkinnyThreadsPerTG, 1, 1)];
        } else {
            const char* kname = to_f32 ? kernels::kKernelGemmTiledBf16ToF32 : kernels::kKernelGemmTiledBf16;
            [enc setComputePipelineState:metal.pipeline(kname)];
            kernels::GemmParams p{w.off, M, N, K, add_residual ? 1U : 0U};
            [enc setBuffer:w.buf offset:0 atIndex:0];
            [enc setBuffer:x_buf offset:x_off atIndex:1];
            [enc setBuffer:y_buf offset:y_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            uint32_t gx = (N + kernels::kGemmTileN - 1U) / kernels::kGemmTileN;
            uint32_t gy = (M + kernels::kGemmTileM - 1U) / kernels::kGemmTileM;
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
                threadsPerThreadgroup:MTLSizeMake(kernels::kGemmTiledThreadsPerTG, 1, 1)];
        }
    }

    void encode_grouped_rmsnorm(id<MTLComputeCommandEncoder> enc,
                                const TensorRef& w,
                                id<MTLBuffer> x_buf,
                                id<MTLBuffer> out_buf,
                                uint32_t M,
                                uint32_t D,
                                uint32_t group_size,
                                bool unit_offset = true) {
        [enc setComputePipelineState:metal.pipeline(kernels::kKernelGroupedRmsNormBf16)];
        kernels::RmsNormParams p{
            w.off, M, D, cfg.rms_norm_eps, unit_offset ? 1U : 0U, 0U, group_size
        };
        uint32_t num_groups = (group_size > 0) ? (D / group_size) : 1U;
        [enc setBuffer:w.buf offset:0 atIndex:0];
        [enc setBuffer:x_buf offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(num_groups, M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_rmsnorm(id<MTLComputeCommandEncoder> enc,
                        const TensorRef& w,
                        id<MTLBuffer> x_buf,
                        id<MTLBuffer> out_buf,
                        uint32_t M,
                        uint32_t D,
                        bool unit_offset = true) {
        [enc setComputePipelineState:metal.pipeline(kernels::kKernelRmsNormBf16)];
        kernels::RmsNormParams p{
            w.off, M, D, cfg.rms_norm_eps, unit_offset ? 1U : 0U, 0U, D
        };
        [enc setBuffer:w.buf offset:0 atIndex:0];
        [enc setBuffer:x_buf offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_hc_mix(id<MTLComputeCommandEncoder> enc,
                       const HcWeights& hc,
                       id<MTLBuffer> streams_buf,
                       id<MTLBuffer> out_h_in_buf,
                       uint32_t M,
                       bool compute_inject) {
        const uint32_t hc_dim = static_cast<uint32_t>(cfg.hc_dim());
        const uint32_t D = static_cast<uint32_t>(cfg.hidden_size);
        const uint32_t hc_cnt = static_cast<uint32_t>(cfg.hc_count);
        const uint32_t lowrank = static_cast<uint32_t>(cfg.hc_lowrank);
        const float inv_hc = 1.0f / static_cast<float>(cfg.hc_count);

        // 1. Grouped RMSNorm(1+w, G=2048) -> x_hat_buf
        encode_grouped_rmsnorm(enc, hc.hc_norm, streams_buf, x_hat_buf.mtl_buffer(), M, hc_dim, D, true);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 2 & 3. u = SiLU(0.25 * x_hat @ W_down^T) and beta_inj = 2 * sigmoid(0.25 * x_hat @ W_inject^T) run concurrently!
        {
            [enc setComputePipelineState:metal.pipeline(kernels::kKernelHcDownSiluBf16)];
            kernels::HcParams p{hc.down.off, M, hc_cnt, D, lowrank, inv_hc, 0U};
            [enc setBuffer:hc.down.buf offset:0 atIndex:0];
            [enc setBuffer:x_hat_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:u_hc_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(lowrank / 2U, (M + 7U) / 8U, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        if (compute_inject) {
            [enc setComputePipelineState:metal.pipeline(kernels::kKernelHcInjectWeightBf16)];
            kernels::HcParams p{hc.inject.off, M, hc_cnt, D, lowrank, inv_hc, 0U};
            [enc setBuffer:hc.inject.buf offset:0 atIndex:0];
            [enc setBuffer:x_hat_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:beta_inj_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(hc_cnt, (M + 7U) / 8U, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 4. h_in = 0.25 * sum_c sigmoid(u @ W_up^T)_c * x_hat_c
        {
            [enc setComputePipelineState:metal.pipeline(kernels::kKernelHcUpCombineBf16)];
            kernels::HcParams p{hc.up.off, M, hc_cnt, D, lowrank, inv_hc, 0U};
            [enc setBuffer:hc.up.buf offset:0 atIndex:0];
            [enc setBuffer:u_hc_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:x_hat_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:out_h_in_buf offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((D + 7U) / 8U, (M + 7U) / 8U, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    void encode_hc_post_inject(id<MTLComputeCommandEncoder> enc,
                               id<MTLBuffer> streams_buf,
                               id<MTLBuffer> y_buf,
                               uint32_t M) {
        const uint32_t D = static_cast<uint32_t>(cfg.hidden_size);
        const uint32_t hc_cnt = static_cast<uint32_t>(cfg.hc_count);
        const uint32_t lowrank = static_cast<uint32_t>(cfg.hc_lowrank);
        [enc setComputePipelineState:metal.pipeline(kernels::kKernelHcPostInjectBf16)];
        kernels::HcParams p{0ULL, M, hc_cnt, D, lowrank, 1.0f, 0U};
        [enc setBuffer:streams_buf offset:0 atIndex:0];
        [enc setBuffer:y_buf offset:0 atIndex:1];
        [enc setBuffer:beta_inj_buf.mtl_buffer() offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        uint32_t d4 = D / 4U;
        [enc dispatchThreadgroups:MTLSizeMake((d4 + 63U) / 64U, hc_cnt, M)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    void encode_ple_layer2(id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> streams_buf,
                           uint32_t M,
                           uint32_t pos_offset,
                           bool save_verify_ckpt) {
        const uint32_t D = static_cast<uint32_t>(cfg.hidden_size);
        const uint32_t hc_dim = static_cast<uint32_t>(cfg.hc_dim());
        const uint32_t hc_cnt = static_cast<uint32_t>(cfg.hc_count);

        // K_raw, V, and Q = norm_query(streams) run concurrently!
        encode_linear(enc, ple.key_proj, engram_shared_buf.mtl_buffer(), 0, ple_K_buf.mtl_buffer(), 0, M, hc_dim, D, false, false);
        encode_linear(enc, ple.value_proj, engram_shared_buf.mtl_buffer(), 0, ple_V_buf.mtl_buffer(), 0, M, D, D, false, false);
        encode_grouped_rmsnorm(enc, ple.norm_query, streams_buf, ple_Q_buf.mtl_buffer(), M, hc_dim, D, true);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encode_grouped_rmsnorm(enc, ple.norm_key, ple_K_buf.mtl_buffer(), ple_K_buf.mtl_buffer(), M, hc_dim, D, true);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // G = sigmoid(signed_sqrt(dot(K, Q)/sqrt(D))) * V
        {
            [enc setComputePipelineState:metal.pipeline(kernels::kKernelPleGateBf16)];
            kernels::PleGateParams p{M, hc_cnt, D, 1.0f / std::sqrt(static_cast<float>(D))};
            [enc setBuffer:ple_K_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:ple_Q_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:ple_V_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:ple_G_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(hc_cnt, M, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // G_norm = norm_conv(G)
        encode_grouped_rmsnorm(enc, ple.norm_conv, ple_G_buf.mtl_buffer(), ple_G_norm_buf.mtl_buffer(), M, hc_dim, D, true);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Dilated Conv1D (dilation=3) + streams += G + C
        {
            const char* kname = (M == 1) ? kernels::kKernelPleConv1dDecodeBf16 : kernels::kKernelPleConv1dPrefillBf16;
            [enc setComputePipelineState:metal.pipeline(kname)];
            kernels::PleConvParams p{
                ple.conv1d.off,
                M,
                hc_dim,
                pos_offset % 9U,
                (M > 1 && save_verify_ckpt) ? 1U : 0U
            };
            id<MTLBuffer> ckpt_buf = kv.ple_conv_ckpt_buf() ? kv.ple_conv_ckpt_buf() : kv.ple_conv_buf();
            [enc setBuffer:ple.conv1d.buf offset:0 atIndex:0];
            [enc setBuffer:ple_G_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:ple_G_norm_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:kv.ple_conv_buf() offset:0 atIndex:3];
            [enc setBuffer:streams_buf offset:0 atIndex:4];
            [enc setBuffer:ckpt_buf offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((hc_dim + 255U) / 256U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    void encode_deltanet(id<MTLComputeCommandEncoder> enc,
                         const DeltaNetWeights& dn,
                         int32_t dn_slot,
                         uint32_t M,
                         uint32_t pos_offset,
                         bool save_verify_ckpt) {
        const uint32_t D = static_cast<uint32_t>(cfg.hidden_size);             // 2048
        const uint32_t n_kh = static_cast<uint32_t>(cfg.linear_num_key_heads); // 16
        const uint32_t n_vh = static_cast<uint32_t>(cfg.linear_num_value_heads);// 32
        const uint32_t hd = static_cast<uint32_t>(cfg.linear_value_head_dim);  // 128
        const uint32_t conv_dim = n_kh * hd * 2U + n_vh * hd;                  // 8192
        const uint32_t val_dim = n_vh * hd;                                    // 4096

        const size_t s_off = static_cast<size_t>(dn_slot) * kv.delta_S_layer_bytes();
        const size_t conv_off = static_cast<size_t>(dn_slot) * kv.delta_conv_layer_bytes();
        const size_t s_ckpt_off = static_cast<size_t>(dn_slot) * KVCache::kMaxVerifyCkptSlots * kv.delta_S_layer_bytes();
        const size_t conv_ckpt_off = static_cast<size_t>(dn_slot) * KVCache::kMaxVerifyCkptSlots * kv.delta_conv_layer_bytes();

        // Projections from h_in_buf run concurrently!
        encode_linear(enc, dn.in_proj_qkv, h_in_buf.mtl_buffer(), 0, dn_qkv_buf.mtl_buffer(), 0, M, conv_dim, D, false, false);
        encode_linear(enc, dn.in_proj_z, h_in_buf.mtl_buffer(), 0, dn_z_buf.mtl_buffer(), 0, M, val_dim, D, false, false);
        encode_linear(enc, dn.in_proj_a, h_in_buf.mtl_buffer(), 0, dn_a_buf.mtl_buffer(), 0, M, n_vh, D, false, false);
        encode_linear(enc, dn.in_proj_b, h_in_buf.mtl_buffer(), 0, dn_b_buf.mtl_buffer(), 0, M, n_vh, D, false, false);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Causal conv1d + SiLU
        {
            kernels::DeltaConvParams cp{
                dn.conv1d.off,
                M,
                conv_dim,
                pos_offset % 3U,
                (M > 1 && M <= kernels::kGemmSkinnyMaxM && save_verify_ckpt) ? 1U : 0U
            };
            if (M == 1) {
                [enc setComputePipelineState:metal.pipeline(kernels::kKernelDeltaConv1dDecodeBf16)];
                [enc setBuffer:dn.conv1d.buf offset:0 atIndex:0];
                [enc setBuffer:dn_qkv_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:kv.delta_conv_buf() offset:conv_off atIndex:2];
                [enc setBuffer:dn_conv_out_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
            } else if (M <= kernels::kGemmSkinnyMaxM) {
                [enc setComputePipelineState:metal.pipeline(kernels::kKernelDeltaConv1dVerifyBf16)];
                id<MTLBuffer> c_ckpt = kv.delta_conv_ckpt_buf() ? kv.delta_conv_ckpt_buf() : kv.delta_conv_buf();
                const size_t c_off = kv.delta_conv_ckpt_buf() ? conv_ckpt_off : 0;
                [enc setBuffer:dn.conv1d.buf offset:0 atIndex:0];
                [enc setBuffer:dn_qkv_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:kv.delta_conv_buf() offset:conv_off atIndex:2];
                [enc setBuffer:dn_conv_out_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:c_ckpt offset:c_off atIndex:4];
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
            } else {
                [enc setComputePipelineState:metal.pipeline(kernels::kKernelDeltaConv1dPrefillBf16)];
                [enc setBuffer:dn.conv1d.buf offset:0 atIndex:0];
                [enc setBuffer:dn_qkv_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:kv.delta_conv_buf() offset:conv_off atIndex:2];
                [enc setBuffer:dn_conv_out_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
            }
            [enc dispatchThreadgroups:MTLSizeMake((conv_dim + 255U) / 256U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Recurrent state update (decode / verify / WY chunked prefill)
        {
            kernels::DeltaStateParams sp{
                dn.a_log.off,
                dn.dt_bias.off,
                dn.norm.off,
                M,
                n_kh,
                n_vh,
                hd,
                cfg.rms_norm_eps,
                (M > 1 && M <= kernels::kGemmSkinnyMaxM && save_verify_ckpt) ? 1U : 0U,
                kernels::kDeltaChunkSize,
                0U
            };
            if (M == 1) {
                [enc setComputePipelineState:metal.pipeline(kernels::kKernelDeltaStateDecodeBf16)];
                [enc setBuffer:dn.a_log.buf offset:0 atIndex:0];
                [enc setBuffer:dn_conv_out_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:dn_a_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:dn_b_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:kv.delta_S_buf() offset:s_off atIndex:4];
                [enc setBuffer:dn_o_tmp_buf.mtl_buffer() offset:0 atIndex:5];
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc setBuffer:dn.dt_bias.buf offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(4, n_vh, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (M <= kernels::kGemmSkinnyMaxM) {
                [enc setComputePipelineState:metal.pipeline(kernels::kKernelDeltaStateVerifyF32)];
                id<MTLBuffer> s_ckpt = kv.delta_S_ckpt_buf() ? kv.delta_S_ckpt_buf() : kv.delta_S_buf();
                const size_t sc_off = kv.delta_S_ckpt_buf() ? s_ckpt_off : 0;
                [enc setBuffer:dn.a_log.buf offset:0 atIndex:0];
                [enc setBuffer:dn_conv_out_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:dn_a_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:dn_b_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:kv.delta_S_buf() offset:s_off atIndex:4];
                [enc setBuffer:dn_o_tmp_buf.mtl_buffer() offset:0 atIndex:5];
                [enc setBuffer:s_ckpt offset:sc_off atIndex:6];
                [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                [enc setBuffer:dn.dt_bias.buf offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(4, n_vh, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                const uint32_t num_chunks = (M + kernels::kDeltaChunkSize - 1U) / kernels::kDeltaChunkSize;
                [enc setComputePipelineState:metal.pipeline(kernels::kKernelDeltaChunkPrepareF32)];
                [enc setBuffer:dn.a_log.buf offset:0 atIndex:0];
                [enc setBuffer:dn_conv_out_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:dn_a_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:dn_b_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:dn_q_norm_buf.mtl_buffer() offset:0 atIndex:4];
                [enc setBuffer:dn_k_norm_buf.mtl_buffer() offset:0 atIndex:5];
                [enc setBuffer:dn_u_buf.mtl_buffer() offset:0 atIndex:6];
                [enc setBuffer:dn_w_buf.mtl_buffer() offset:0 atIndex:7];
                [enc setBuffer:dn_gamma_buf.mtl_buffer() offset:0 atIndex:8];
                [enc setBytes:&sp length:sizeof(sp) atIndex:9];
                [enc setBuffer:dn.dt_bias.buf offset:0 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(num_chunks, n_vh, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:metal.pipeline(kernels::kKernelDeltaChunkRecurrenceF32)];
                [enc setBuffer:dn_q_norm_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:dn_k_norm_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:dn_u_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:dn_w_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:dn_gamma_buf.mtl_buffer() offset:0 atIndex:4];
                [enc setBuffer:kv.delta_S_buf() offset:s_off atIndex:5];
                [enc setBuffer:dn_o_tmp_buf.mtl_buffer() offset:0 atIndex:6];
                [enc setBytes:&sp length:sizeof(sp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(4, n_vh, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // RMSNormGated (uses w_norm directly, NOT 1+w!)
            [enc setComputePipelineState:metal.pipeline(kernels::kKernelDeltaNormGatedBf16)];
            [enc setBuffer:dn.norm.buf offset:0 atIndex:0];
            [enc setBuffer:dn_o_tmp_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:dn_z_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:dn_norm_out_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBytes:&sp length:sizeof(sp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_vh, M, 1)
                threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // out_proj -> y_block_buf
        encode_linear(enc, dn.out_proj, dn_norm_out_buf.mtl_buffer(), 0, y_block_buf.mtl_buffer(), 0, M, D, val_dim, false, false);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    void encode_qsa(id<MTLCommandBuffer> cmd,
                    __strong id<MTLComputeCommandEncoder>& enc,
                    const QsaWeights& qsa,
                    int32_t qsa_slot,
                    uint32_t M,
                    uint32_t pos_offset,
                    StageTracker& tracker) {
        const uint32_t D = static_cast<uint32_t>(cfg.hidden_size);            // 2048
        const uint32_t n_qh = static_cast<uint32_t>(cfg.num_attention_heads); // 16
        const uint32_t n_kvh = static_cast<uint32_t>(cfg.num_key_value_heads);// 2
        const uint32_t hd = static_cast<uint32_t>(cfg.head_dim);              // 256
        const uint32_t i_qh = static_cast<uint32_t>(cfg.qsa_indexer_heads);   // 4
        const uint32_t i_hd = static_cast<uint32_t>(cfg.qsa_indexer_head_dim);// 128
        const uint32_t blk_sz = static_cast<uint32_t>(cfg.qsa_block_size);    // 4

        const uint32_t q_proj_out_dim = n_qh * hd * 2U; // 8192
        const uint32_t kv_proj_dim = n_kvh * hd;        // 512
        const uint32_t idx_qk_dim = (i_qh + 1U) * i_hd; // 640

        id<MTLBuffer> page_table = kv.qsa_page_table_buf(qsa_slot);
        id<MTLBuffer> raw_ring = kv.qsa_raw_idx_ring_buf(qsa_slot);

        uint32_t dummy_ts = 0;
        enc = tracker.begin_stage(cmd, enc, StageId::QsaIndexer, dummy_ts);
        kv.use_qsa_resources(enc, qsa_slot, MTLResourceUsageRead | MTLResourceUsageWrite);

        // Projections run concurrently!
        encode_linear(enc, qsa.q_proj, h_in_buf.mtl_buffer(), 0, qsa_q_proj_buf.mtl_buffer(), 0, M, q_proj_out_dim, D, false, false);
        encode_linear(enc, qsa.k_proj, h_in_buf.mtl_buffer(), 0, qsa_k_proj_buf.mtl_buffer(), 0, M, kv_proj_dim, D, false, false);
        encode_linear(enc, qsa.v_proj, h_in_buf.mtl_buffer(), 0, qsa_v_proj_buf.mtl_buffer(), 0, M, kv_proj_dim, D, false, false);
        encode_linear(enc, qsa.idx_qk_proj, h_in_buf.mtl_buffer(), 0, qsa_idx_qk_buf.mtl_buffer(), 0, M, idx_qk_dim, D, false, false);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Prepare Q/K/V + Indexer Q + KV append
        kernels::QsaPrepareParams pp{
            qsa.q_norm.off,
            qsa.k_norm.off,
            qsa.idx_q_norm.off,
            qsa.idx_k_norm.off,
            M,
            pos_offset,
            kernels::kQsaPageTokens,
            blk_sz,
            n_qh,
            n_kvh,
            hd,
            i_qh,
            i_hd,
            static_cast<uint32_t>(cfg.rotary_dim),
            cfg.rope_theta,
            cfg.rms_norm_eps,
            kv.kv_is_fp8() ? 1U : 0U,
            0U
        };
        {
            [enc setComputePipelineState:metal.pipeline(kernels::kKernelQsaPrepareKvQBf16)];
            [enc setBuffer:qsa.q_norm.buf offset:0 atIndex:0];
            [enc setBuffer:qsa_q_proj_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:qsa_k_proj_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:qsa_v_proj_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:qsa_idx_qk_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:page_table offset:0 atIndex:5];
            [enc setBuffer:qsa_q_ready_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBuffer:qsa_idx_q_ready_buf.mtl_buffer() offset:0 atIndex:7];
            [enc setBuffer:raw_ring offset:0 atIndex:8];
            [enc setBytes:&pp length:sizeof(pp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(n_qh + n_kvh + i_qh + 1U, M, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Pool newly completed 4-token blocks into k_pool
        const uint32_t first_block = pos_offset / blk_sz;
        const uint32_t last_block = (pos_offset + M) / blk_sz;
        if (last_block > first_block) {
            [enc setComputePipelineState:metal.pipeline(kernels::kKernelQsaPoolBlocksBf16)];
            [enc setBuffer:qsa.idx_k_norm.buf offset:0 atIndex:0];
            [enc setBuffer:qsa_idx_qk_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:raw_ring offset:0 atIndex:2];
            [enc setBuffer:page_table offset:0 atIndex:3];
            [enc setBytes:&pp length:sizeof(pp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(last_block - first_block, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(i_hd, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // Per-query indexer + top-512 + sparse flash attention
        const float idx_scale = 1.0f / std::sqrt(static_cast<float>(i_hd));
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

        if (M > 1) {
            // Batched path (verify M=2..8 & chunked prefill): k_pool read once per 64-query tile.
            for (uint32_t t0 = 0; t0 < M; t0 += kQsaBatchTile) {
                const uint32_t Mq = std::min<uint32_t>(kQsaBatchTile, M - t0);
                const uint32_t tpos = pos_offset + t0;
                const uint32_t nb_max = (tpos + Mq) / blk_sz;

                if (tracker.active && t0 > 0) {
                    enc = tracker.begin_stage(cmd, enc, StageId::QsaIndexer, dummy_ts);
                    kv.use_qsa_resources(enc, qsa_slot, MTLResourceUsageRead);
                }

                // Scoring only matters when some query has > 512 complete blocks
                if (nb_max > kernels::kQsaTopBlocks) {
                    kernels::QsaBatchedIndexerParams ip{
                        tpos, Mq, nb_max, kernels::kQsaPageTokens, blk_sz, i_qh, i_hd, idx_scale,
                        nb_max, t0
                    };
                    [enc setComputePipelineState:metal.pipeline(kernels::kKernelQsaIndexerScoreBatchedF32)];
                    [enc setBuffer:qsa_idx_q_ready_buf.mtl_buffer() offset:0 atIndex:0];
                    [enc setBuffer:page_table offset:0 atIndex:1];
                    [enc setBuffer:qsa_bscores_buf.mtl_buffer() offset:0 atIndex:2];
                    [enc setBytes:&ip length:sizeof(ip) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((nb_max + 31U) / 32U, (Mq + 63U) / 64U, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                {
                    kernels::QsaBatchedTopKParams tp{tpos, Mq, blk_sz, kernels::kQsaTopBlocks, nb_max, 0U};
                    [enc setComputePipelineState:metal.pipeline(kernels::kKernelQsaTop512BatchedU32)];
                    [enc setBuffer:qsa_bscores_buf.mtl_buffer() offset:0 atIndex:0];
                    [enc setBuffer:qsa_bselected_buf.mtl_buffer() offset:0 atIndex:1];
                    [enc setBuffer:qsa_bcounts_buf.mtl_buffer() offset:0 atIndex:2];
                    [enc setBytes:&tp length:sizeof(tp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(Mq, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                if (tracker.active) {
                    enc = tracker.begin_stage(cmd, enc, StageId::QsaAttn, dummy_ts);
                    kv.use_qsa_resources(enc, qsa_slot, MTLResourceUsageRead);
                }

                kernels::QsaBatchedFlashParams bfp{
                    tpos, Mq, t0, kernels::kQsaPageTokens, blk_sz, n_qh, n_kvh, hd,
                    kernels::kQsaFlashSplits, kernels::kQsaTopBlocks, attn_scale, kv.kv_is_fp8() ? 1U : 0U
                };
                [enc setComputePipelineState:metal.pipeline(kernels::kKernelQsaSparseFlashSplitBatchedF32)];
                [enc setBuffer:qsa_q_ready_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:page_table offset:0 atIndex:1];
                [enc setBuffer:qsa_bselected_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:qsa_bcounts_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:qsa_bsplit_m_buf.mtl_buffer() offset:0 atIndex:4];
                [enc setBuffer:qsa_bsplit_l_buf.mtl_buffer() offset:0 atIndex:5];
                [enc setBuffer:qsa_bsplit_o_buf.mtl_buffer() offset:0 atIndex:6];
                [enc setBytes:&bfp length:sizeof(bfp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(n_qh, kernels::kQsaFlashSplits, Mq)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:metal.pipeline(kernels::kKernelQsaSparseFlashReduceBatchedBf16)];
                [enc setBuffer:qsa_bsplit_m_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:qsa_bsplit_l_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:qsa_bsplit_o_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:qsa_q_proj_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:qsa_attn_out_buf.mtl_buffer() offset:0 atIndex:4];
                [enc setBytes:&bfp length:sizeof(bfp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(n_qh, Mq, 1)
                    threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            encode_linear(enc, qsa.o_proj, qsa_attn_out_buf.mtl_buffer(), 0, y_block_buf.mtl_buffer(), 0, M, D, n_qh * hd, false, false);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            return;
        }

        for (uint32_t q_idx = 0; q_idx < M; ++q_idx) {
            const uint32_t q_pos = pos_offset + q_idx;
            const uint32_t complete_blocks = (q_pos + 1U) / blk_sz;

            if (tracker.active && q_idx > 0) {
                enc = tracker.begin_stage(cmd, enc, StageId::QsaIndexer, dummy_ts);
                kv.use_qsa_resources(enc, qsa_slot, MTLResourceUsageRead);
            }

            if (complete_blocks <= kernels::kQsaTopBlocks) {
                [enc setComputePipelineState:metal.pipeline(kernels::kKernelQsaTop512TrivialU32)];
                kernels::QsaRadixParams rp{complete_blocks, 0U, 0U, 0U, kernels::kQsaTopBlocks, 0U};
                [enc setBuffer:qsa_selected_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:qsa_topk_state_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                // Score all complete blocks
                [enc setComputePipelineState:metal.pipeline(kernels::kKernelQsaIndexerScoreF32)];
                kernels::QsaIndexerParams ip{
                    q_idx, q_pos, complete_blocks, kernels::kQsaPageTokens, blk_sz, i_qh, i_hd, idx_scale
                };
                [enc setBuffer:qsa_idx_q_ready_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:page_table offset:0 atIndex:1];
                [enc setBuffer:qsa_block_scores_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBytes:&ip length:sizeof(ip) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((complete_blocks + 3U) / 4U, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                // Init radix state concurrently with scoring (disjoint buffer!)
                const uint32_t radix_tgs = std::min<uint32_t>(256U, (complete_blocks + 255U) / 256U);
                {
                    [enc setComputePipelineState:metal.pipeline(kernels::kKernelQsaTop512RadixStepU32)];
                    kernels::QsaRadixParams rp_init{complete_blocks, 0xFFFFFFFFU, 0U, 0U, kernels::kQsaTopBlocks, 0U};
                    [enc setBuffer:qsa_topk_state_buf.mtl_buffer() offset:0 atIndex:0];
                    [enc setBytes:&rp_init length:sizeof(rp_init) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // 4-pass IEEE-754 MSB-to-LSB radix selection (31 non-sign bits: 8+8+8+7)
                struct RadixPass { uint32_t shift; uint32_t bmask; uint32_t umask; };
                const RadixPass passes[4] = {
                    {23U, 0xFFU, 0x80000000U},
                    {15U, 0xFFU, 0xFF800000U},
                    { 7U, 0xFFU, 0xFFFF8000U},
                    { 0U, 0x7FU, 0xFFFFFF80U},
                };
                for (const auto& pass : passes) {
                    kernels::QsaRadixParams rp{
                        complete_blocks, pass.shift, pass.bmask, pass.umask, kernels::kQsaTopBlocks, 0U
                    };
                    [enc setComputePipelineState:metal.pipeline(kernels::kKernelQsaTop512RadixHistU32)];
                    [enc setBuffer:qsa_block_scores_buf.mtl_buffer() offset:0 atIndex:0];
                    [enc setBuffer:qsa_topk_state_buf.mtl_buffer() offset:0 atIndex:1];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(radix_tgs, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:metal.pipeline(kernels::kKernelQsaTop512RadixStepU32)];
                    [enc setBuffer:qsa_topk_state_buf.mtl_buffer() offset:0 atIndex:0];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                // Emit top-512 block indices
                [enc setComputePipelineState:metal.pipeline(kernels::kKernelQsaTop512RadixEmitU32)];
                kernels::QsaRadixParams rp_emit{complete_blocks, 0U, 0U, 0U, kernels::kQsaTopBlocks, 0U};
                [enc setBuffer:qsa_block_scores_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:qsa_topk_state_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:qsa_selected_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBytes:&rp_emit length:sizeof(rp_emit) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(radix_tgs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            if (tracker.active) {
                enc = tracker.begin_stage(cmd, enc, StageId::QsaAttn, dummy_ts);
                kv.use_qsa_resources(enc, qsa_slot, MTLResourceUsageRead);
            }

            // Sparse FlashAttention split + reduce/gate
            kernels::QsaFlashParams fp{
                q_idx, q_pos, complete_blocks, kernels::kQsaPageTokens, blk_sz,
                n_qh, n_kvh, hd, kernels::kQsaFlashSplits, attn_scale, kv.kv_is_fp8() ? 1U : 0U, 0U
            };
            {
                [enc setComputePipelineState:metal.pipeline(kernels::kKernelQsaSparseFlashSplitF32)];
                [enc setBuffer:qsa_q_ready_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:page_table offset:0 atIndex:1];
                [enc setBuffer:qsa_selected_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:qsa_topk_state_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:qsa_split_m_buf.mtl_buffer() offset:0 atIndex:4];
                [enc setBuffer:qsa_split_l_buf.mtl_buffer() offset:0 atIndex:5];
                [enc setBuffer:qsa_split_o_buf.mtl_buffer() offset:0 atIndex:6];
                [enc setBytes:&fp length:sizeof(fp) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(n_qh, kernels::kQsaFlashSplits, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            {
                [enc setComputePipelineState:metal.pipeline(kernels::kKernelQsaSparseFlashReduceBf16)];
                [enc setBuffer:qsa_split_m_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:qsa_split_l_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:qsa_split_o_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:qsa_q_proj_buf.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:qsa_attn_out_buf.mtl_buffer() offset:0 atIndex:4];
                [enc setBytes:&fp length:sizeof(fp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(n_qh, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // o_proj -> y_block_buf
        encode_linear(enc, qsa.o_proj, qsa_attn_out_buf.mtl_buffer(), 0, y_block_buf.mtl_buffer(), 0, M, D, n_qh * hd, false, false);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    void encode_moe(id<MTLComputeCommandEncoder> enc, const MoeWeights& moe, uint32_t M) {
        const uint32_t D = static_cast<uint32_t>(cfg.hidden_size);                   // 2048
        const uint32_t E = static_cast<uint32_t>(cfg.num_experts);                   // 256
        const uint32_t K = static_cast<uint32_t>(cfg.num_experts_per_tok);           // 8
        const uint32_t I = static_cast<uint32_t>(cfg.moe_intermediate_size);         // 512

        // 1 & 2. Router logits AND shared expert gate+up+SiLU run concurrently (disjoint outputs)!
        kernels::MoeRouterParams rp{moe.gate.off, M, E, D, K};
        {
            [enc setComputePipelineState:metal.pipeline(kernels::kKernelMoeRouterLogitsF32)];
            [enc setBuffer:moe.gate.buf offset:0 atIndex:0];
            [enc setBuffer:h_in_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:moe_logits_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(E / 2U, (M + 7U) / 8U, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        kernels::MoeExpertParams ep{
            moe.experts_gate_up.off,
            moe.shared_gate_proj.off,
            moe.shared_up_proj.off,
            moe.shared_expert_gate.off,
            M, E, K, D, I, 0U
        };
        {
            [enc setComputePipelineState:metal.pipeline(kernels::kKernelMoeSharedSwigluBf16)];
            [enc setBuffer:moe.shared_gate_proj.buf offset:0 atIndex:0];
            [enc setBuffer:h_in_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:moe_shared_inter_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:moe_shared_gate_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            [enc setBuffer:moe.shared_up_proj.buf offset:0 atIndex:5];
            [enc setBuffer:moe.shared_expert_gate.buf offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(I / 4U + 1U, (M + 7U) / 8U, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (M == 1) {
            // Softmax top-8 -> barrier -> routed gate_up+SiLU -> barrier -> down_accum
            [enc setComputePipelineState:metal.pipeline(kernels::kKernelMoeSoftmaxTopk8F32)];
            [enc setBuffer:moe_logits_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:moe_topk_ids_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:moe_topk_weights_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:metal.pipeline(kernels::kKernelMoeDecodeGateUpSwiglu)];
            [enc setBuffer:moe.experts_gate_up.buf offset:0 atIndex:0];
            [enc setBuffer:h_in_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:moe_topk_ids_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:moe_slot_inter_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(I / 4U, K, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            ep.w_offset = moe.experts_down.off;
            ep.shared_w_offset = moe.shared_down_proj.off;
            [enc setComputePipelineState:metal.pipeline(kernels::kKernelMoeDecodeDownAccum)];
            [enc setBuffer:moe.experts_down.buf offset:0 atIndex:0];
            [enc setBuffer:moe_slot_inter_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:moe_topk_ids_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:moe_topk_weights_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:moe_shared_inter_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:moe_shared_gate_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBuffer:y_block_buf.mtl_buffer() offset:0 atIndex:6];
            [enc setBytes:&ep length:sizeof(ep) atIndex:7];
            [enc setBuffer:moe.shared_down_proj.buf offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(D / 8U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            // M > 1: softmax top-8 AND shared_down_proj run concurrently!
            [enc setComputePipelineState:metal.pipeline(kernels::kKernelMoeSoftmaxTopk8F32)];
            [enc setBuffer:moe_logits_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:moe_topk_ids_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:moe_topk_weights_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_linear(enc, moe.shared_down_proj, moe_shared_inter_buf.mtl_buffer(), 0,
                          moe_shared_out_buf.mtl_buffer(), 0, M, D, I, false, false);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            kernels::MoeRouterParams rp_wl{0ULL, M, E, D, K};
            [enc setComputePipelineState:metal.pipeline(kernels::kKernelMoeBuildActiveWorklistU32)];
            [enc setBuffer:moe_topk_ids_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:moe_expert_counts_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:moe_expert_offsets_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:moe_sorted_slots_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:moe_active_experts_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:moe_indirect_args_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBytes:&rp_wl length:sizeof(rp_wl) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Only active experts get threadgroups (indirect grid written on-GPU, zero CPU sync)
            [enc setComputePipelineState:metal.pipeline(kernels::kKernelMoeUnionGateUpActive)];
            [enc setBuffer:moe.experts_gate_up.buf offset:0 atIndex:0];
            [enc setBuffer:h_in_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:moe_expert_counts_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:moe_expert_offsets_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:moe_sorted_slots_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:moe_slot_inter_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBytes:&ep length:sizeof(ep) atIndex:6];
            [enc setBuffer:moe_active_experts_buf.mtl_buffer() offset:0 atIndex:7];
            [enc dispatchThreadgroupsWithIndirectBuffer:moe_indirect_args_buf.mtl_buffer()
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            ep.w_offset = moe.experts_down.off;
            [enc setComputePipelineState:metal.pipeline(kernels::kKernelMoeUnionDownActiveBf16)];
            [enc setBuffer:moe.experts_down.buf offset:0 atIndex:0];
            [enc setBuffer:moe_slot_inter_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:moe_expert_counts_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:moe_expert_offsets_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:moe_sorted_slots_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBuffer:moe_slot_out_buf.mtl_buffer() offset:0 atIndex:5];
            [enc setBytes:&ep length:sizeof(ep) atIndex:6];
            [enc setBuffer:moe_active_experts_buf.mtl_buffer() offset:0 atIndex:7];
            [enc dispatchThreadgroupsWithIndirectBuffer:moe_indirect_args_buf.mtl_buffer()
                                   indirectBufferOffset:16
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:metal.pipeline(kernels::kKernelMoeWeightedReduceBf16)];
            [enc setBuffer:moe_slot_out_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:moe_topk_weights_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:moe_shared_out_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:moe_shared_gate_buf.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:y_block_buf.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255U) / 256U, M, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    void encode_argmax_row(id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> logits_buf,
                           uint32_t row_idx,
                           id<MTLBuffer> out_tok_buf) {
        const uint32_t V = static_cast<uint32_t>(cfg.vocab_size);
        const uint32_t chunks = kernels::kArgmaxMaxChunks;
        kernels::ArgmaxParams ap{V, row_idx, chunks, 0U};

        [enc setComputePipelineState:metal.pipeline(kernels::kKernelArgmaxF32Stage1)];
        [enc setBuffer:logits_buf offset:0 atIndex:0];
        [enc setBuffer:argmax_vals_buf.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:argmax_idxs_buf.mtl_buffer() offset:0 atIndex:2];
        [enc setBytes:&ap length:sizeof(ap) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(chunks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(kernels::kArgmaxThreadsPerTG, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:metal.pipeline(kernels::kKernelArgmaxF32Stage2)];
        [enc setBuffer:argmax_vals_buf.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:argmax_idxs_buf.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:out_tok_buf offset:0 atIndex:2];
        [enc setBytes:&ap length:sizeof(ap) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(kernels::kArgmaxThreadsPerTG, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    void encode_tap_capture(id<MTLCommandBuffer> cmd,
                            __strong id<MTLComputeCommandEncoder>& enc,
                            uint32_t M,
                            uint32_t tap_idx) {
        [enc endEncoding];
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        blit.label = @"dflash_tap_capture";
        const size_t row_bytes = static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t); // 4096
        const size_t dst_stride = 5ULL * row_bytes;                                      // 20480
        for (uint32_t m = 0; m < M; ++m) {
            [blit copyFromBuffer:h_in_buf.mtl_buffer()
                    sourceOffset:static_cast<size_t>(m) * row_bytes
                        toBuffer:dflash_taps_buf.mtl_buffer()
               destinationOffset:static_cast<size_t>(m) * dst_stride + static_cast<size_t>(tap_idx) * row_bytes
                            size:row_bytes];
        }
        [blit endEncoding];
        enc = nil;
    }

    // Runs trunk forward on `tokens` [0..M-1] starting at `pos_offset`.
    // Assumes kv.ensure_trunk_capacity(pos_offset + M) has already succeeded and
    // `token_history` already contains tokens up to `pos_offset + M` (for Engram).
    bool run_trunk_forward(const int32_t* tokens,
                           uint32_t M,
                           uint32_t pos_offset,
                           bool capture_dflash_taps,
                           bool capture_mtp_hidden,
                           bool save_verify_ckpt,
                           bool compute_all_logits,
                           bool compute_last_logit_only,
                           StageTimings* stage_out,
                           double* out_gpu_ms,
                           std::string* err) {
        if (M == 0 || M > static_cast<uint32_t>(kMaxBatchTokens)) {
            if (err) *err = "Invalid trunk batch size M";
            return false;
        }
        if (M > 1 && !ensure_qsa_batch_scores(pos_offset + M, err)) {
            return false;
        }

        const uint32_t D = static_cast<uint32_t>(cfg.hidden_size);
        const uint32_t V = static_cast<uint32_t>(cfg.vocab_size);
        const uint32_t hc_cnt = static_cast<uint32_t>(cfg.hc_count);

        std::memcpy(token_ids_buf.contents(), tokens, static_cast<size_t>(M) * sizeof(int32_t));

        // Launch async CPU Layer-2 Engram lookup overlapping GPU Layers 0..1
        uint64_t engram_evt_val = 0;
        const bool use_engram = engram.is_enabled();
        if (use_engram) {
            if (pending_engram_ticket != 0) {
                engram.wait(pending_engram_ticket);
            }
            engram_evt_val = metal.next_engram_event_value();
            engram_sync.metal = &metal;
            engram_sync.evt_val = engram_evt_val;
            engram_sync.t0 = std::chrono::steady_clock::now();
            engram_sync.elapsed_ms = 0.0;
            pending_engram_ticket = engram.submit_async(
                token_history.data(),
                token_history.size(),
                static_cast<int32_t>(pos_offset),
                static_cast<int32_t>(M),
                engram_shared_buf.contents(),
                &on_engram_complete,
                &engram_sync);
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [metal.queue() commandBuffer];
            if (!cmd) {
                if (err) *err = "Failed to create Metal commandBuffer";
                return false;
            }
            cmd.label = (M == 1) ? @"qwen4_trunk_decode" : @"qwen4_trunk_batch";

            StageTracker tracker;
            tracker.metal = &metal;
            tracker.sample_buf = ts_sample_buf;
            tracker.active = (opts.gpu_timings && ts_sample_buf != nil);

            uint32_t dummy_ts = 0;
            id<MTLComputeCommandEncoder> enc = tracker.begin_stage(cmd, nil, StageId::Embed, dummy_ts);

            // Embedding + Hyper-Connection 4-stream init
            {
                [enc setComputePipelineState:metal.pipeline(kernels::kKernelEmbeddingLookupBf16)];
                kernels::EmbeddingParams ep{embed_tokens.off, M, D, V, 0U};
                [enc setBuffer:embed_tokens.buf offset:0 atIndex:0];
                [enc setBuffer:token_ids_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:y_block_buf.mtl_buffer() offset:0 atIndex:2];
                [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((D + 127U) / 128U, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:metal.pipeline(kernels::kKernelHcInitStreamsBf16)];
                kernels::HcParams hp{0ULL, M, hc_cnt, D, static_cast<uint32_t>(cfg.hc_lowrank), 1.0f, 0U};
                [enc setBuffer:y_block_buf.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:x_streams_buf.mtl_buffer() offset:0 atIndex:1];
                [enc setBytes:&hp length:sizeof(hp) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((D / 4U + 63U) / 64U, hc_cnt, M)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            // 40 Transformer Layers
            for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
                const LayerWeights& lw = layers[static_cast<size_t>(l)];

                // Layer-2 PLE/Engram injection (at start of 0-indexed layer 1)
                if (use_engram && l == cfg.engram_layer_idx) {
                    if (enc) {
                        [enc endEncoding];
                        enc = nil;
                    }
                    [cmd encodeWaitForEvent:metal.engram_event() value:engram_evt_val];
                    enc = tracker.begin_stage(cmd, nil, StageId::EngramGpu, dummy_ts);
                    encode_ple_layer2(enc, x_streams_buf.mtl_buffer(), M, pos_offset, save_verify_ckpt);
                }

                // Attention Hyper-Connection Mix (attributed to the MoE/HC stage, not DeltaNet)
                enc = tracker.begin_stage(cmd, enc, StageId::Moe, dummy_ts);
                encode_hc_mix(enc, lw.attn_hc, x_streams_buf.mtl_buffer(), h_in_buf.mtl_buffer(), M, true);
                if (lw.kind == LayerKind::DeltaNet) {
                    enc = tracker.begin_stage(cmd, enc, StageId::DeltaNet, dummy_ts);
                }

                // DFlash2 Tap Capture at target_layer_ids = [19, 23, 27, 31, 35]
                if (capture_dflash_taps) {
                    for (uint32_t ti = 0; ti < static_cast<uint32_t>(dflash2.config().target_layer_ids.size()); ++ti) {
                        if (dflash2.config().target_layer_ids[ti] == l) {
                            encode_tap_capture(cmd, enc, M, ti);
                            break;
                        }
                    }
                }

                // Attention Stage (DeltaNet or QSA)
                if (lw.kind == LayerKind::DeltaNet) {
                    if (!enc) enc = tracker.begin_stage(cmd, nil, StageId::DeltaNet, dummy_ts);
                    encode_deltanet(enc, lw.deltanet, kv.deltanet_slot_for_layer(l), M, pos_offset, save_verify_ckpt);
                } else {
                    encode_qsa(cmd, enc, lw.qsa, kv.qsa_slot_for_layer(l), M, pos_offset, tracker);
                }

                // Post-Attention HC Residual Inject + Pre-MLP HC Mix + MoE + Post-MLP HC Inject
                enc = tracker.begin_stage(cmd, enc, StageId::Moe, dummy_ts);
                encode_hc_post_inject(enc, x_streams_buf.mtl_buffer(), y_block_buf.mtl_buffer(), M);
                encode_hc_mix(enc, lw.mlp_hc, x_streams_buf.mtl_buffer(), h_in_buf.mtl_buffer(), M, true);
                encode_moe(enc, lw.moe, M);
                encode_hc_post_inject(enc, x_streams_buf.mtl_buffer(), y_block_buf.mtl_buffer(), M);
            }

            // Capture trunk X^(40) for MTP if active
            if (capture_mtp_hidden && has_mtp_weights) {
                if (enc) {
                    [enc endEncoding];
                    enc = nil;
                }
                id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
                blit.label = @"capture_mtp_hidden";
                const size_t stream_row_bytes = static_cast<size_t>(cfg.hc_dim()) * sizeof(uint16_t);
                [blit copyFromBuffer:x_streams_buf.mtl_buffer()
                        sourceOffset:0
                            toBuffer:mtp_hidden_buf.mtl_buffer()
                   destinationOffset:0
                                size:static_cast<size_t>(M) * stream_row_bytes];
                [blit copyFromBuffer:x_streams_buf.mtl_buffer()
                        sourceOffset:static_cast<size_t>(M - 1U) * stream_row_bytes
                            toBuffer:mtp_prev_hidden_buf.mtl_buffer()
                   destinationOffset:0
                                size:stream_row_bytes];
                [blit endEncoding];
            }

            // Final hyper_connection_mixer + LM head + GPU argmax
            if (compute_all_logits || compute_last_logit_only) {
                enc = tracker.begin_stage(cmd, enc, StageId::LmHead, dummy_ts);
                encode_hc_mix(enc, final_mixer, x_streams_buf.mtl_buffer(), h_in_buf.mtl_buffer(), M, false);

                const uint32_t m_logits = compute_all_logits ? M : 1U;
                const uint64_t h_off = compute_all_logits
                    ? 0ULL
                    : static_cast<uint64_t>(M - 1U) * D * sizeof(uint16_t);
                encode_linear(enc, lm_head, h_in_buf.mtl_buffer(), h_off,
                              logits_f32_buf.mtl_buffer(), 0, m_logits, V, D, false, true);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                if (opts.temperature <= 0.0f) {
                    for (uint32_t r = 0; r < m_logits; ++r) {
                        encode_argmax_row(enc, logits_f32_buf.mtl_buffer(), r, out_tokens_buf.mtl_buffer());
                    }
                }
            }

            if (enc) {
                [enc endEncoding];
                enc = nil;
            }

            [cmd commit];
            [cmd waitUntilCompleted];

            if (use_engram && pending_engram_ticket != 0) {
                engram.wait(pending_engram_ticket);
                pending_engram_ticket = 0;
            }

            if (cmd.status != MTLCommandBufferStatusCompleted) {
                if (err) {
                    std::string m = cmd.error ? std::string([[cmd.error localizedDescription] UTF8String]) : "unknown Metal error";
                    *err = "Trunk Metal command buffer failed: " + m;
                }
                return false;
            }

            double gpu_ms = 0.0;
            if (@available(macOS 10.15, *)) {
                if (cmd.GPUEndTime > cmd.GPUStartTime) {
                    gpu_ms = (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0;
                }
            }
            if (out_gpu_ms) *out_gpu_ms += gpu_ms;
            if (stage_out) {
                stage_out->total_gpu_ms += gpu_ms;
                if (use_engram) stage_out->engram_cpu_ms += engram_sync.elapsed_ms;
                tracker.accumulate(*stage_out);
            }
        }
        return true;
    }

    // Encodes a single-pass MTP layer_0 forward on `M` tokens.
    // `tokens_buf`: [M] I32 token IDs; `h_in_streams_buf`: [M, 8192] BF16 trunk/prev-MTP states.
    // Writes next 4-stream state into `out_streams_buf` [M, 8192] and optionally logits+argmax.
    void encode_mtp_forward(id<MTLCommandBuffer> cmd,
                            __strong id<MTLComputeCommandEncoder>& enc,
                            id<MTLBuffer> tokens_buf,
                            uint64_t tokens_off,
                            id<MTLBuffer> h_in_streams_buf,
                            uint64_t h_in_off,
                            id<MTLBuffer> out_streams_buf,
                            uint32_t M,
                            uint32_t mtp_pos_offset,
                            bool compute_logits,
                            uint32_t logit_row_out,
                            id<MTLBuffer> argmax_out_buf,
                            StageTracker& tracker) {
        const uint32_t D = static_cast<uint32_t>(cfg.hidden_size);
        const uint32_t V = static_cast<uint32_t>(cfg.vocab_size);
        const uint32_t hc_dim = static_cast<uint32_t>(cfg.hc_dim());
        const uint32_t hc_cnt = static_cast<uint32_t>(cfg.hc_count);

        uint32_t dummy_ts = 0;
        enc = tracker.begin_stage(cmd, enc, StageId::MtpDraft, dummy_ts);

        // 1 & 2. Embedding branch and global hidden-norm branch run concurrently!
        {
            [enc setComputePipelineState:metal.pipeline(kernels::kKernelEmbeddingLookupBf16)];
            kernels::EmbeddingParams ep{embed_tokens.off, M, D, V, 0U};
            [enc setBuffer:embed_tokens.buf offset:0 atIndex:0];
            [enc setBuffer:tokens_buf offset:tokens_off atIndex:1];
            [enc setBuffer:y_block_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 127U) / 128U, M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:metal.pipeline(kernels::kKernelGroupedRmsNormBf16)];
            kernels::RmsNormParams np{
                mtp.pre_fc_norm_hidden.off, M, hc_dim, cfg.rms_norm_eps, 1U, 0U, hc_dim
            };
            [enc setBuffer:mtp.pre_fc_norm_hidden.buf offset:0 atIndex:0];
            [enc setBuffer:h_in_streams_buf offset:h_in_off atIndex:1];
            [enc setBuffer:mtp_h_norm_buf.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, M, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encode_rmsnorm(enc, mtp.pre_fc_norm_embedding, y_block_buf.mtl_buffer(), mtp_e_norm_buf.mtl_buffer(), M, D, true);
        encode_linear(enc, mtp.fc_hidden, mtp_h_norm_buf.mtl_buffer(), 0,
                      mtp_h_proj_buf.mtl_buffer(), 0, M * hc_cnt, D, D, false, false);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encode_linear(enc, mtp.fc_embedding, mtp_e_norm_buf.mtl_buffer(), 0, mtp_e_proj_buf.mtl_buffer(), 0, M, D, D, false, false);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 3. x_mtp[m, c, d] = e_proj[m, d] + h_proj[m, c, d]
        {
            [enc setComputePipelineState:metal.pipeline(kernels::kKernelMtpAddEmbedStreamsBf16)];
            kernels::MtpCombineParams cp{M, hc_cnt, D, 0U};
            [enc setBuffer:mtp_e_proj_buf.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:mtp_h_proj_buf.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:out_streams_buf offset:0 atIndex:2];
            [enc setBytes:&cp length:sizeof(cp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D / 4U + 63U) / 64U, hc_cnt, M)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 4. mtp.layers.0 (QSA + MoE)
        encode_hc_mix(enc, mtp.layer0.attn_hc, out_streams_buf, h_in_buf.mtl_buffer(), M, true);
        encode_qsa(cmd, enc, mtp.layer0.qsa, kv.mtp_qsa_slot(), M, mtp_pos_offset, tracker);
        enc = tracker.begin_stage(cmd, enc, StageId::MtpDraft, dummy_ts);
        encode_hc_post_inject(enc, out_streams_buf, y_block_buf.mtl_buffer(), M);
        encode_hc_mix(enc, mtp.layer0.mlp_hc, out_streams_buf, h_in_buf.mtl_buffer(), M, true);
        encode_moe(enc, mtp.layer0.moe, M);
        encode_hc_post_inject(enc, out_streams_buf, y_block_buf.mtl_buffer(), M);

        // 5. mtp.hyper_connection_mixer + shared lm_head + argmax
        if (compute_logits) {
            encode_hc_mix(enc, mtp.mixer, out_streams_buf, h_in_buf.mtl_buffer(), M, false);
            const uint64_t logits_off = static_cast<uint64_t>(logit_row_out) * V * sizeof(float);
            encode_linear(enc, lm_head, h_in_buf.mtl_buffer(), 0,
                          logits_f32_buf.mtl_buffer(), logits_off, M, V, D, false, true);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_argmax_row(enc, logits_f32_buf.mtl_buffer(), logit_row_out, argmax_out_buf);
        }
    }

    bool run_mtp_draft_k(int32_t anchor_token,
                           int32_t K,
                           std::array<int32_t, 8>& out_tokens,
                           std::array<float, 7>& out_confs,
                           double* out_ms,
                           std::string* err) {
        if (!kv.ensure_mtp_capacity(kv.mtp_seq_len() + K, err)) {
            return false;
        }
        auto t0 = std::chrono::steady_clock::now();

        auto* tok_ptr = static_cast<int32_t*>(token_ids_buf.contents());
        tok_ptr[0] = anchor_token;
        auto* out_ptr = static_cast<int32_t*>(out_tokens_buf.contents());

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [metal.queue() commandBuffer];
            if (!cmd) {
                if (err) *err = "Failed to create Metal commandBuffer for MTP draft";
                return false;
            }
            cmd.label = @"qwen4_mtp_draft";
            StageTracker tracker;
            tracker.metal = &metal;
            tracker.sample_buf = ts_sample_buf;
            tracker.active = (opts.gpu_timings && ts_sample_buf != nil);
            id<MTLComputeCommandEncoder> enc = nil;

            for (int32_t k = 0; k < K; ++k) {
                id<MTLBuffer> tbuf = (k == 0) ? token_ids_buf.mtl_buffer() : out_tokens_buf.mtl_buffer();
                uint64_t toff = (k == 0) ? 0ULL : static_cast<uint64_t>(k - 1) * sizeof(int32_t);
                id<MTLBuffer> hbuf = (k == 0) ? mtp_prev_hidden_buf.mtl_buffer() : mtp_draft_h_buf.mtl_buffer();
                id<MTLBuffer> obuf = (k + 1 < K) ? mtp_streams_buf.mtl_buffer() : mtp_draft_h_buf.mtl_buffer();

                // Copy output streams into mtp_draft_h_buf if k + 1 < K via direct output buffer alternation
                if (k == 0) {
                    obuf = mtp_draft_h_buf.mtl_buffer();
                } else {
                    obuf = (k % 2 == 1) ? mtp_streams_buf.mtl_buffer() : mtp_draft_h_buf.mtl_buffer();
                    hbuf = (k % 2 == 1) ? mtp_draft_h_buf.mtl_buffer() : mtp_streams_buf.mtl_buffer();
                }

                encode_mtp_forward(cmd, enc, tbuf, toff, hbuf, 0ULL, obuf,
                                   1U, static_cast<uint32_t>(kv.mtp_seq_len() + k),
                                   true, static_cast<uint32_t>(k), out_tokens_buf.mtl_buffer(), tracker);
            }

            if (enc) {
                [enc endEncoding];
                enc = nil;
            }
            [cmd commit];
            [cmd waitUntilCompleted];

            if (cmd.status != MTLCommandBufferStatusCompleted) {
                if (err) *err = "MTP draft Metal command buffer failed";
                return false;
            }
        }

        kv.advance_mtp(K);
        out_tokens[0] = anchor_token;
        const float* logits_base = static_cast<const float*>(logits_f32_buf.contents());
        const int32_t V = cfg.vocab_size;
        if (conf_scratch.size() < static_cast<size_t>(V)) conf_scratch.resize(static_cast<size_t>(V));

        for (int32_t k = 0; k < K; ++k) {
            int32_t tok = out_ptr[k];
            out_tokens[static_cast<size_t>(k + 1)] = tok;
            // Calibrated probability of the chosen (argmax) draft token for DSpark DynHorizon:
            // p = 1 / sum_v exp(l_v - l_tok), vectorized with Accelerate (vDSP + vForce).
            if (opts.dspark_dynhorizon) {
                const float* row = logits_base + static_cast<size_t>(k) * static_cast<size_t>(V);
                const float neg_mx = -row[tok];
                float sum_exp = 0.0f;
                int n = V;
                vDSP_vsadd(row, 1, &neg_mx, conf_scratch.data(), 1, static_cast<vDSP_Length>(V));
                vvexpf(conf_scratch.data(), conf_scratch.data(), &n);
                vDSP_sve(conf_scratch.data(), 1, &sum_exp, static_cast<vDSP_Length>(V));
                out_confs[static_cast<size_t>(k)] = (sum_exp > 0.0f && std::isfinite(sum_exp)) ? (1.0f / sum_exp) : 0.5f;
            } else {
                out_confs[static_cast<size_t>(k)] = 1.0f;
            }
        }

        if (out_ms) *out_ms = ms_since(t0);
        return true;
    }

    bool run_mtp_catchup(const int32_t* accepted_tokens,
                         int32_t count,
                         int32_t mtp_pos_start,
                         std::string* err) {
        if (count <= 0) return true;
        if (!kv.ensure_mtp_capacity(mtp_pos_start + count, err)) {
            return false;
        }
        if (count > 1 && !ensure_qsa_batch_scores(static_cast<uint32_t>(mtp_pos_start + count), err)) {
            return false;
        }
        std::memcpy(token_ids_buf.contents(), accepted_tokens, static_cast<size_t>(count) * sizeof(int32_t));

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [metal.queue() commandBuffer];
            if (!cmd) {
                if (err) *err = "Failed to create Metal commandBuffer for MTP catchup";
                return false;
            }
            cmd.label = @"qwen4_mtp_catchup";
            StageTracker tracker;
            id<MTLComputeCommandEncoder> enc = nil;
            encode_mtp_forward(cmd, enc,
                               token_ids_buf.mtl_buffer(), 0ULL,
                               mtp_hidden_buf.mtl_buffer(), 0ULL,
                               mtp_streams_buf.mtl_buffer(),
                               static_cast<uint32_t>(count),
                               static_cast<uint32_t>(mtp_pos_start),
                               false, 0U, out_tokens_buf.mtl_buffer(), tracker);
            if (enc) {
                [enc endEncoding];
                enc = nil;
            }
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) {
                if (err) *err = "MTP catchup command buffer failed";
                return false;
            }
        }
        kv.set_mtp_seq_len(mtp_pos_start + count);
        return true;
    }

    // Samples next token from logits_f32_buf[row_idx].
    // Uses GPU argmax result directly when temperature <= 0.
    int32_t sample_from_logits(uint32_t row_idx) {
        if (opts.temperature <= 0.0f) {
            return static_cast<const int32_t*>(out_tokens_buf.contents())[row_idx];
        }
        const int32_t V = cfg.vocab_size;
        const float* row = static_cast<const float*>(logits_f32_buf.contents()) +
                           static_cast<size_t>(row_idx) * static_cast<size_t>(V);

        const float inv_t = 1.0f / opts.temperature;
        const int32_t top_k = (opts.top_k > 0 && opts.top_k < V) ? opts.top_k : V;

        std::vector<std::pair<float, int32_t>> cands;
        cands.reserve(static_cast<size_t>(V));
        for (int32_t i = 0; i < V; ++i) {
            cands.emplace_back(row[i] * inv_t, i);
        }
        if (top_k < V) {
            std::nth_element(cands.begin(), cands.begin() + top_k, cands.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            cands.resize(static_cast<size_t>(top_k));
        }
        std::sort(cands.begin(), cands.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        float max_l = cands[0].first;
        double sum_p = 0.0;
        std::vector<double> probs(cands.size());
        for (size_t i = 0; i < cands.size(); ++i) {
            probs[i] = std::exp(static_cast<double>(cands[i].first - max_l));
            sum_p += probs[i];
        }
        double cum = 0.0;
        size_t cutoff = cands.size();
        for (size_t i = 0; i < cands.size(); ++i) {
            probs[i] /= sum_p;
            cum += probs[i];
            if (opts.top_p > 0.0f && opts.top_p < 1.0f && cum >= static_cast<double>(opts.top_p)) {
                cutoff = i + 1;
                break;
            }
        }
        double sub_sum = 0.0;
        for (size_t i = 0; i < cutoff; ++i) sub_sum += probs[i];
        std::uniform_real_distribution<double> dist(0.0, sub_sum);
        double u = dist(rng);
        double acc = 0.0;
        for (size_t i = 0; i < cutoff; ++i) {
            acc += probs[i];
            if (u <= acc) return cands[i].second;
        }
        return cands[cutoff - 1].second;
    }

    // Estimates bytes read from DRAM/unified memory for a trunk forward step of `M` tokens.
    int64_t estimate_step_bytes_read(int32_t M, int32_t kv_len) const {
        // Embed + LM head + 40*(HC + shared expert + router) + 30*DeltaNet + 10*QSA + ~8*M active experts
        const int64_t active_experts = std::min<int64_t>(cfg.num_experts, static_cast<int64_t>(M) * cfg.num_experts_per_tok);
        const int64_t expert_bytes = (2048LL * 1024LL + 2048LL * 512LL) * 2LL; // 6 MiB per expert
        const int64_t per_layer_shared_hc_router =
            (256LL * 8192LL * 2LL + 4LL * 8192LL + 256LL * 2048LL + 3LL * 2048LL * 512LL) * 2LL * 2LL;
        const int64_t dn_weights = 30LL * (8192LL * 2048LL + 4096LL * 2048LL + 2048LL * 4096LL) * 2LL;
        const int64_t qsa_weights = 10LL * (8192LL * 2048LL + 2LL * 512LL * 2048LL + 2048LL * 4096LL + 640LL * 2048LL) * 2LL;
        const int64_t lm_head_bytes = static_cast<int64_t>(cfg.vocab_size) * cfg.hidden_size * 2LL;
        const int64_t dn_state_rw = 30LL * 32LL * 128LL * 128LL * 4LL * 2LL;
        const int64_t sel_tokens = std::min<int64_t>(kv_len, 2051LL);
        const int64_t qsa_kv_bytes = 10LL * sel_tokens * 2LL * 256LL * 2LL * 2LL;
        return 40LL * (per_layer_shared_hc_router + active_experts * expert_bytes) +
               dn_weights + qsa_weights + lm_head_bytes + dn_state_rw + qsa_kv_bytes;
    }

    void resolve_active_spec_mode() {
        if (opts.spec_mode == SpecMode::Off) {
            active_spec = SpecMode::Off;
        } else if (opts.spec_mode == SpecMode::DFlash2) {
            active_spec = dflash2.is_initialized() ? SpecMode::DFlash2 : (has_mtp_weights ? SpecMode::Mtp : SpecMode::Off);
        } else if (opts.spec_mode == SpecMode::Mtp) {
            active_spec = has_mtp_weights ? SpecMode::Mtp : SpecMode::Off;
        } else {
            // Auto: prefer DFlash2 if available, else native MTP, else Off
            if (dflash2.is_initialized()) {
                active_spec = SpecMode::DFlash2;
            } else if (has_mtp_weights) {
                active_spec = SpecMode::Mtp;
            } else {
                active_spec = SpecMode::Off;
            }
        }

        DSparkConfig df_cfg;
        df_cfg.enabled = opts.dspark_dynhorizon;
        df_cfg.max_horizon = 8;
        df_cfg.default_draft_ms = 5.0f;   // measured DFlash2 draft_step on M4 Max (#106)
        df_cfg.conf_bias = -0.30f;        // top-16 truncated softmax is overconfident at step 0
        dspark_dflash.reset(df_cfg);

        DSparkConfig mtp_cfg;
        mtp_cfg.enabled = opts.dspark_dynhorizon;
        mtp_cfg.max_horizon = std::clamp(opts.mtp_k + 1, 2, 8);
        mtp_cfg.default_draft_ms = 6.5f;  // ~2.1 ms per MTP draft token (lm_head-bound) x K=3
        dspark_mtp.reset(mtp_cfg);
    }
};

// -----------------------------------------------------------------------------
// Public Qwen4Engine API
// -----------------------------------------------------------------------------

Qwen4Engine::Qwen4Engine() : impl_(std::make_unique<Impl>()) {}
Qwen4Engine::~Qwen4Engine() { shutdown(); }

bool Qwen4Engine::init(const std::string& model_dir,
                       const RuntimeOptions& opts,
                       std::string* err) {
    shutdown();
    impl_->opts = opts;
    impl_->opts.model_dir = model_dir;
    impl_->rng.seed(opts.seed);

    const std::string cfg_path = model_dir + "/config.json";
    if (!load_qwen4_config(cfg_path, impl_->cfg, err)) {
        return false;
    }

    const std::string tok_json = model_dir + "/tokenizer.json";
    const std::string tok_cfg = model_dir + "/tokenizer_config.json";
    if (!impl_->tokenizer.load(tok_json, file_exists(tok_cfg) ? tok_cfg : "", err)) {
        return false;
    }

    if (!impl_->loader.open_dir(model_dir, err)) {
        return false;
    }

    if (!impl_->engram.init(impl_->cfg, impl_->loader, opts.no_engram, err)) {
        return false;
    }

    if (!impl_->metal.init(opts.shaders_dir, opts.verbose, err)) {
        return false;
    }

    // Skip pinning the 1.6 GiB of MTP weights when MTP can never be used this session.
    // (--bench --spec <mode> runs a single mode; only --spec auto --bench compares all modes.)
    const std::string df_dir_probe = opts.dflash_dir.empty() ? (model_dir + "/dflash2") : opts.dflash_dir;
    const bool dflash_present = file_exists(df_dir_probe + "/config.json") &&
                                file_exists(df_dir_probe + "/model.safetensors");
    const bool map_mtp = (opts.spec_mode == SpecMode::Mtp) ||
                         (opts.spec_mode == SpecMode::Auto && (opts.bench || !dflash_present));
    if (!impl_->metal.map_shards(impl_->loader.shards(), impl_->loader.tensors(), opts.verbose, err, map_mtp)) {
        return false;
    }

    if (!impl_->resolve_all_weights(err)) {
        return false;
    }

    // Initialize DFlash2 if directory exists and spec_mode allows it
    const std::string df_dir = opts.dflash_dir.empty() ? (model_dir + "/dflash2") : opts.dflash_dir;
    if (file_exists(df_dir + "/config.json") && file_exists(df_dir + "/model.safetensors")) {
        std::string df_err;
        if (!impl_->dflash2.init(df_dir,
                                 &impl_->metal,
                                 impl_->embed_tokens.buf,
                                 impl_->embed_tokens.off,
                                 impl_->lm_head.buf,
                                 impl_->lm_head.off,
                                 &df_err)) {
            if (opts.spec_mode == SpecMode::DFlash2) {
                if (err) *err = "Failed to initialize DFlash2 from " + df_dir + ": " + df_err;
                return false;
            }
            if (opts.verbose) {
                fprintf(stderr, "[engine] Note: DFlash2 unavailable (%s); falling back\n", df_err.c_str());
            }
        }
    } else if (opts.spec_mode == SpecMode::DFlash2) {
        if (err) *err = "Requested --spec dflash2, but " + df_dir + " is incomplete/missing";
        return false;
    }

    const bool enable_ckpts = impl_->dflash2.is_initialized() || impl_->has_mtp_weights;
    if (!impl_->kv.init(&impl_->metal, impl_->cfg, opts.max_context, enable_ckpts, err,
                        opts.kv_dtype == KvDType::FP8)) {
        return false;
    }

    if (!impl_->alloc_scratch(err)) {
        return false;
    }

    impl_->resolve_active_spec_mode();
    impl_->initialized = true;
    return true;
}

void Qwen4Engine::shutdown() {
    if (!impl_) return;
    if (impl_->pending_engram_ticket != 0) {
        impl_->engram.wait(impl_->pending_engram_ticket);
        impl_->pending_engram_ticket = 0;
    }
    impl_->engram.shutdown();
    impl_->dflash2.shutdown();
    impl_->kv.shutdown();
    impl_->ts_sample_buf = nil;
    impl_->metal.shutdown();
    impl_->loader.close();
    impl_->token_history.clear();
    impl_->has_pending_token = false;
    impl_->initialized = false;
}

void Qwen4Engine::reset(bool free_excess_pages) {
    if (!impl_->initialized) return;
    if (impl_->pending_engram_ticket != 0) {
        impl_->engram.wait(impl_->pending_engram_ticket);
        impl_->pending_engram_ticket = 0;
    }
    impl_->kv.reset(free_excess_pages);
    if (impl_->dflash2.is_initialized()) {
        impl_->dflash2.reset();
    }
    impl_->token_history.clear();
    impl_->last_tok = 0;
    impl_->has_pending_token = false;
    impl_->pending_token = 0;
}

bool Qwen4Engine::prefill(const std::vector<int32_t>& tokens,
                          GenerationStats* stats,
                          std::string* err) {
    if (!impl_->initialized) {
        if (err) *err = "Engine is not initialized";
        return false;
    }
    if (tokens.empty()) {
        return true;
    }

    auto t0 = std::chrono::steady_clock::now();
    const int32_t start_pos = impl_->kv.trunk_seq_len();
    const int32_t n_tokens = static_cast<int32_t>(tokens.size());

    if (!impl_->kv.ensure_trunk_capacity(start_pos + n_tokens, err)) {
        return false;
    }

    impl_->token_history.insert(impl_->token_history.end(), tokens.begin(), tokens.end());

    const bool need_dflash_taps = impl_->dflash2.is_initialized();
    const bool need_mtp_hidden = impl_->has_mtp_weights && (impl_->active_spec == SpecMode::Mtp);
    const int32_t dflash_window = need_dflash_taps ? impl_->dflash2.config().sliding_window : 0;
    const int32_t total_end = start_pos + n_tokens;

    int32_t offset = 0;
    while (offset < n_tokens) {
        const int32_t chunk = std::min<int32_t>(kPrefillChunkSize, n_tokens - offset);
        const int32_t chunk_pos = start_pos + offset;
        const bool is_last = (offset + chunk == n_tokens);
        const bool capture_df = need_dflash_taps && ((chunk_pos + chunk) > (total_end - dflash_window));

        // Bridge previous chunk's last hidden state H_{chunk_pos-1} with tokens[offset] for MTP
        if (need_mtp_hidden && chunk_pos > 0) {
            if (!impl_->kv.ensure_mtp_capacity(chunk_pos, err)) return false;
            std::memcpy(impl_->token_ids_buf.contents(), tokens.data() + offset, sizeof(int32_t));
            @autoreleasepool {
                id<MTLCommandBuffer> m_cmd = [impl_->metal.queue() commandBuffer];
                m_cmd.label = @"qwen4_mtp_chunk_bridge";
                Impl::StageTracker m_tracker;
                id<MTLComputeCommandEncoder> m_enc = nil;
                impl_->encode_mtp_forward(m_cmd, m_enc,
                                          impl_->token_ids_buf.mtl_buffer(), 0ULL,
                                          impl_->mtp_prev_hidden_buf.mtl_buffer(), 0ULL,
                                          impl_->mtp_streams_buf.mtl_buffer(),
                                          1U, static_cast<uint32_t>(chunk_pos - 1),
                                          false, 0U, impl_->out_tokens_buf.mtl_buffer(), m_tracker);
                if (m_enc) [m_enc endEncoding];
                [m_cmd commit];
                [m_cmd waitUntilCompleted];
            }
            impl_->kv.set_mtp_seq_len(chunk_pos);
        }

        StageTimings* st = stats ? &stats->stages : nullptr;
        if (!impl_->run_trunk_forward(tokens.data() + offset,
                                      static_cast<uint32_t>(chunk),
                                      static_cast<uint32_t>(chunk_pos),
                                      capture_df,
                                      need_mtp_hidden,
                                      false,
                                      false,
                                      is_last,
                                      st,
                                      nullptr,
                                      err)) {
            return false;
        }
        impl_->kv.advance_trunk(chunk);

        if (capture_df) {
            if (!impl_->dflash2.precompute_context_kv(impl_->dflash_taps_buf.mtl_buffer(),
                                                      0ULL,
                                                      chunk,
                                                      chunk_pos,
                                                      err)) {
                return false;
            }
        }

        // Feed mtp.layers.0 on (tok_{t+1}, H_t) within this chunk
        if (need_mtp_hidden && chunk > 1) {
            if (!impl_->run_mtp_catchup(tokens.data() + offset + 1, chunk - 1, chunk_pos, err)) {
                return false;
            }
        }

        offset += chunk;
    }

    impl_->last_tok = impl_->sample_from_logits(0);
    impl_->has_pending_token = false;

    double prefill_ms = ms_since(t0);
    if (stats) {
        stats->prompt_tokens += n_tokens;
        stats->prefill_ms += prefill_ms;
        stats->context_len_after = impl_->kv.trunk_seq_len();
        if (stats->prefill_ms > 0.0) {
            stats->prefill_tok_per_s = (static_cast<double>(stats->prompt_tokens) * 1000.0) / stats->prefill_ms;
        }
    }
    return true;
}

bool Qwen4Engine::decode_step(int32_t input_token,
                              int32_t* out_next_token,
                              std::string* err) {
    if (!impl_->initialized) {
        if (err) *err = "Engine is not initialized";
        return false;
    }
    const int32_t pos = impl_->kv.trunk_seq_len();
    if (!impl_->kv.ensure_trunk_capacity(pos + 1, err)) {
        return false;
    }
    impl_->token_history.push_back(input_token);
    const bool need_mtp = impl_->has_mtp_weights && (impl_->active_spec == SpecMode::Mtp);
    if (!impl_->run_trunk_forward(&input_token, 1U, static_cast<uint32_t>(pos),
                                  false, need_mtp, false, true, false,
                                  nullptr, nullptr, err)) {
        return false;
    }
    impl_->kv.advance_trunk(1);
    int32_t next_tok = impl_->sample_from_logits(0);
    impl_->last_tok = next_tok;
    if (out_next_token) *out_next_token = next_tok;
    return true;
}

bool Qwen4Engine::generate(const std::vector<int32_t>& prompt_tokens,
                           int32_t max_new_tokens,
                           const TokenCallback& on_token,
                           GenerationStats* stats,
                           std::string* err) {
    if (!impl_->initialized) {
        if (err) *err = "Engine is not initialized";
        return false;
    }

    GenerationStats local_stats{};
    local_stats.active_spec_mode = impl_->active_spec;

    // Combine any unconsumed trailing token from a previous turn with new prompt tokens
    std::vector<int32_t> to_prefill;
    if (impl_->has_pending_token) {
        to_prefill.push_back(impl_->pending_token);
        impl_->has_pending_token = false;
    }
    to_prefill.insert(to_prefill.end(), prompt_tokens.begin(), prompt_tokens.end());

    if (!to_prefill.empty()) {
        if (!prefill(to_prefill, &local_stats, err)) {
            return false;
        }
    }

    if (max_new_tokens <= 0) {
        if (stats) *stats = local_stats;
        return true;
    }

    auto decode_t0 = std::chrono::steady_clock::now();
    int32_t generated = 0;
    int32_t cur_tok = impl_->last_tok;

    auto emit_tok = [&](int32_t tok) -> bool {
        ++generated;
        impl_->last_tok = tok;
        if (on_token && !on_token(tok)) {
            return false;
        }
        return (generated < max_new_tokens);
    };

    // Emit the token already sampled from prefill
    if (!emit_tok(cur_tok)) {
        impl_->has_pending_token = true;
        impl_->pending_token = cur_tok;
        local_stats.generated_tokens = generated;
        local_stats.decode_ms = ms_since(decode_t0);
        local_stats.context_len_after = impl_->kv.trunk_seq_len();
        if (stats) *stats = local_stats;
        return true;
    }

    // DFlash2 pending accepted taps state (ingested inside next draft_step)
    int32_t pending_taps_count = 0;
    int32_t pending_taps_start_pos = impl_->kv.trunk_seq_len();
    int64_t decode_steps = 0;
    bool stop_requested = false;

    while (!stop_requested && generated < max_new_tokens) {
        const int32_t L = impl_->kv.trunk_seq_len();
        const int32_t remaining = max_new_tokens - generated;
        ++decode_steps;

        if (impl_->active_spec == SpecMode::Off || remaining <= 1) {
            // Raw single-token decode (M = 1)
            if (!impl_->kv.ensure_trunk_capacity(L + 1, err)) return false;
            impl_->token_history.push_back(cur_tok);
            double step_gpu_ms = 0.0;
            if (!impl_->run_trunk_forward(&cur_tok, 1U, static_cast<uint32_t>(L),
                                          false, false, false, true, false,
                                          &local_stats.stages, &step_gpu_ms, err)) {
                return false;
            }
            impl_->kv.advance_trunk(1);
            local_stats.total_bytes_read += impl_->estimate_step_bytes_read(1, L + 1);
            int32_t next_tok = impl_->sample_from_logits(0);
            cur_tok = next_tok;
            if (!emit_tok(cur_tok)) {
                impl_->has_pending_token = true;
                impl_->pending_token = cur_tok;
                stop_requested = true;
            }
            continue;
        }

        if (impl_->active_spec == SpecMode::DFlash2) {
            DFlash2DraftResult draft_res{};
            if (!impl_->dflash2.draft_step(cur_tok,
                                           impl_->dflash_taps_buf.mtl_buffer(),
                                           0ULL,
                                           pending_taps_count,
                                           pending_taps_start_pos,
                                           draft_res,
                                           err)) {
                return false;
            }
            pending_taps_count = 0;
            local_stats.stages.dflash_draft_ms += draft_res.draft_ms;

            const int32_t max_allowed = std::min<int32_t>(8, remaining);
            int32_t M = max_allowed;
            if (impl_->opts.dspark_dynhorizon) {
                HorizonDecision dec = impl_->dspark_dflash.select_horizon(
                    draft_res.confidences.data(), 7, max_allowed);
                M = dec.horizon;
            } else {
                M = std::min<int32_t>(max_allowed, 1 + std::clamp(impl_->opts.mtp_k, 1, 7));
            }

            local_stats.mtp_drafted += (M - 1);

            if (!impl_->kv.ensure_trunk_capacity(L + M, err)) return false;
            for (int32_t m = 0; m < M; ++m) {
                impl_->token_history.push_back(draft_res.tokens[static_cast<size_t>(m)]);
            }

            double verify_gpu_ms = 0.0;
            auto v_t0 = std::chrono::steady_clock::now();
            if (!impl_->run_trunk_forward(draft_res.tokens.data(),
                                          static_cast<uint32_t>(M),
                                          static_cast<uint32_t>(L),
                                          true,
                                          false,
                                          (M > 1),
                                          true,
                                          false,
                                          &local_stats.stages,
                                          &verify_gpu_ms,
                                          err)) {
                return false;
            }
            double verify_wall_ms = ms_since(v_t0);
            local_stats.stages.mtp_verify_ms += verify_wall_ms;
            impl_->kv.advance_trunk(M);
            local_stats.total_bytes_read += impl_->estimate_step_bytes_read(M, L + M);

            // Verify draft tokens sequentially against target predictions
            int32_t accepted_drafts = 0;
            int32_t bonus_tok = 0;
            bool rejected = false;

            for (int32_t i = 0; i < M - 1; ++i) {
                int32_t target_tok = impl_->sample_from_logits(static_cast<uint32_t>(i));
                int32_t d_tok = draft_res.tokens[static_cast<size_t>(i + 1)];
                if (target_tok == d_tok) {
                    ++accepted_drafts;
                } else {
                    bonus_tok = target_tok;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus_tok = impl_->sample_from_logits(static_cast<uint32_t>(M - 1));
            }

            local_stats.mtp_accepted += accepted_drafts;
            const int32_t committed = 1 + accepted_drafts;

            if (committed < M) {
                @autoreleasepool {
                    id<MTLCommandBuffer> rb_cmd = [impl_->metal.queue() commandBuffer];
                    rb_cmd.label = @"qwen4_dflash_rollback";
                    impl_->kv.encode_rollback_trunk(rb_cmd, L + committed, committed - 1);
                    [rb_cmd commit];
                }
                impl_->token_history.resize(static_cast<size_t>(L + committed));
            }

            pending_taps_count = committed;
            pending_taps_start_pos = L;

            impl_->dspark_dflash.observe_step(
                static_cast<float>(draft_res.draft_ms),
                M,
                static_cast<float>(verify_wall_ms),
                accepted_drafts,
                draft_res.confidences.data(),
                7);

            // Emit accepted draft tokens and bonus token
            for (int32_t i = 0; i < accepted_drafts; ++i) {
                int32_t dt = draft_res.tokens[static_cast<size_t>(i + 1)];
                if (!emit_tok(dt)) {
                    impl_->has_pending_token = true;
                    impl_->pending_token = dt;
                    stop_requested = true;
                    break;
                }
            }
            if (!stop_requested) {
                cur_tok = bonus_tok;
                if (!emit_tok(cur_tok)) {
                    impl_->has_pending_token = true;
                    impl_->pending_token = cur_tok;
                    stop_requested = true;
                }
            }
            continue;
        }

        // SpecMode::Mtp
        if (impl_->active_spec == SpecMode::Mtp) {
            const int32_t K = std::clamp(impl_->opts.mtp_k, 1, std::min<int32_t>(7, remaining - 1));
            const int32_t mtp_base_pos = impl_->kv.mtp_seq_len();
            std::array<int32_t, 8> draft_tokens{};
            std::array<float, 7> draft_confs{};
            double mtp_draft_ms = 0.0;

            if (!impl_->run_mtp_draft_k(cur_tok, K, draft_tokens, draft_confs, &mtp_draft_ms, err)) {
                return false;
            }
            local_stats.stages.mtp_draft_ms += mtp_draft_ms;

            const int32_t max_allowed = std::min<int32_t>(K + 1, remaining);
            int32_t M = max_allowed;
            if (impl_->opts.dspark_dynhorizon) {
                HorizonDecision dec = impl_->dspark_mtp.select_horizon(draft_confs.data(), K, max_allowed);
                M = dec.horizon;
            }
            local_stats.mtp_drafted += (M - 1);

            if (!impl_->kv.ensure_trunk_capacity(L + M, err)) return false;
            for (int32_t m = 0; m < M; ++m) {
                impl_->token_history.push_back(draft_tokens[static_cast<size_t>(m)]);
            }

            double verify_gpu_ms = 0.0;
            auto v_t0 = std::chrono::steady_clock::now();
            if (!impl_->run_trunk_forward(draft_tokens.data(),
                                          static_cast<uint32_t>(M),
                                          static_cast<uint32_t>(L),
                                          false,
                                          true,
                                          (M > 1),
                                          true,
                                          false,
                                          &local_stats.stages,
                                          &verify_gpu_ms,
                                          err)) {
                return false;
            }
            double verify_wall_ms = ms_since(v_t0);
            local_stats.stages.mtp_verify_ms += verify_wall_ms;
            impl_->kv.advance_trunk(M);
            local_stats.total_bytes_read += impl_->estimate_step_bytes_read(M, L + M);

            int32_t accepted_drafts = 0;
            int32_t bonus_tok = 0;
            bool rejected = false;
            for (int32_t i = 0; i < M - 1; ++i) {
                int32_t target_tok = impl_->sample_from_logits(static_cast<uint32_t>(i));
                int32_t d_tok = draft_tokens[static_cast<size_t>(i + 1)];
                if (target_tok == d_tok) {
                    ++accepted_drafts;
                } else {
                    bonus_tok = target_tok;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus_tok = impl_->sample_from_logits(static_cast<uint32_t>(M - 1));
            }
            local_stats.mtp_accepted += accepted_drafts;
            const int32_t committed = 1 + accepted_drafts;

            if (committed < M) {
                @autoreleasepool {
                    id<MTLCommandBuffer> rb_cmd = [impl_->metal.queue() commandBuffer];
                    rb_cmd.label = @"qwen4_mtp_rollback";
                    impl_->kv.encode_rollback_trunk(rb_cmd, L + committed, committed - 1);
                    [rb_cmd commit];
                }
                impl_->token_history.resize(static_cast<size_t>(L + committed));
            }

            // Copy accepted token's trunk hidden state [committed - 1] into mtp_prev_hidden_buf
            if (committed < M) {
                @autoreleasepool {
                    id<MTLCommandBuffer> h_cmd = [impl_->metal.queue() commandBuffer];
                    id<MTLBlitCommandEncoder> blit = [h_cmd blitCommandEncoder];
                    const size_t hc_bytes = static_cast<size_t>(impl_->cfg.hc_dim()) * sizeof(uint16_t);
                    [blit copyFromBuffer:impl_->mtp_hidden_buf.mtl_buffer()
                            sourceOffset:static_cast<size_t>(committed - 1) * hc_bytes
                                toBuffer:impl_->mtp_prev_hidden_buf.mtl_buffer()
                       destinationOffset:0
                                    size:hc_bytes];
                    [blit endEncoding];
                    [h_cmd commit];
                }
            }

            // Sync mtp.layers.0 KV cache to exact trunk hidden states for accepted drafts
            impl_->kv.rollback_mtp(mtp_base_pos + 1);
            if (accepted_drafts > 0) {
                if (!impl_->run_mtp_catchup(draft_tokens.data() + 1, accepted_drafts, mtp_base_pos + 1, err)) {
                    return false;
                }
            }

            impl_->dspark_mtp.observe_step(
                static_cast<float>(mtp_draft_ms),
                M,
                static_cast<float>(verify_wall_ms),
                accepted_drafts,
                draft_confs.data(),
                K);

            for (int32_t i = 0; i < accepted_drafts; ++i) {
                int32_t dt = draft_tokens[static_cast<size_t>(i + 1)];
                if (!emit_tok(dt)) {
                    impl_->has_pending_token = true;
                    impl_->pending_token = dt;
                    stop_requested = true;
                    break;
                }
            }
            if (!stop_requested) {
                cur_tok = bonus_tok;
                if (!emit_tok(cur_tok)) {
                    impl_->has_pending_token = true;
                    impl_->pending_token = cur_tok;
                    stop_requested = true;
                }
            }
        }
    }

    // Flush any remaining accepted DFlash2 taps so draft KV stays synced across multi-turn generate()
    if (impl_->active_spec == SpecMode::DFlash2 && pending_taps_count > 0) {
        if (!impl_->dflash2.precompute_context_kv(impl_->dflash_taps_buf.mtl_buffer(),
                                                  0ULL,
                                                  pending_taps_count,
                                                  pending_taps_start_pos,
                                                  err)) {
            return false;
        }
    }

    local_stats.generated_tokens = generated;
    local_stats.decode_ms = ms_since(decode_t0);
    local_stats.context_len_after = impl_->kv.trunk_seq_len();
    if (local_stats.decode_ms > 0.0) {
        local_stats.decode_tok_per_s = (static_cast<double>(generated) * 1000.0) / local_stats.decode_ms;
        local_stats.effective_bandwidth_gb_s =
            (static_cast<double>(local_stats.total_bytes_read) / 1e9) / (local_stats.decode_ms / 1000.0);
    }
    if (local_stats.mtp_drafted > 0) {
        local_stats.mtp_accept_rate =
            static_cast<double>(local_stats.mtp_accepted) / static_cast<double>(local_stats.mtp_drafted);
    }
    if (decode_steps > 0) {
        local_stats.mean_tokens_per_step =
            static_cast<double>(decode_steps + local_stats.mtp_accepted) / static_cast<double>(decode_steps);
    } else {
        local_stats.mean_tokens_per_step = 1.0;
    }

    if (stats) {
        *stats = local_stats;
    }
    return true;
}

const Qwen4Config& Qwen4Engine::config() const { return impl_->cfg; }
const BpeTokenizer& Qwen4Engine::tokenizer() const { return impl_->tokenizer; }
const RuntimeOptions& Qwen4Engine::options() const { return impl_->opts; }

void Qwen4Engine::set_options(const RuntimeOptions& opts) {
    impl_->opts = opts;
    impl_->rng.seed(opts.seed);
    impl_->resolve_active_spec_mode();
}

int32_t Qwen4Engine::context_len() const { return impl_->kv.trunk_seq_len(); }
int32_t Qwen4Engine::last_token() const { return impl_->last_tok; }
SpecMode Qwen4Engine::active_spec_mode() const { return impl_->active_spec; }
uint64_t Qwen4Engine::kv_memory_bytes() const {
    uint64_t total = impl_->kv.allocated_bytes();
    if (impl_->dflash2.is_initialized()) {
        total += impl_->dflash2.allocated_bytes();
    }
    return total;
}
uint64_t Qwen4Engine::gpu_allocated_bytes() const { return impl_->metal.current_allocated_size(); }
bool Qwen4Engine::has_dflash2() const { return impl_->dflash2.is_initialized(); }
bool Qwen4Engine::has_mtp() const { return impl_->has_mtp_weights; }

} // namespace qwen4
