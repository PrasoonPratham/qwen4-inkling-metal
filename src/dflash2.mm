#include "qwen4/dflash2.h"
#include "qwen4/kernels.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace qwen4 {

namespace {

// -----------------------------------------------------------------------------
// Parameter Structs (must match shaders/dflash2.metal byte-for-byte)
// -----------------------------------------------------------------------------

struct DFlash2EmbedParams {
    uint64_t w_offset;
    int32_t anchor_token_id;
    int32_t mask_token_id;
    uint32_t block_size;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t _pad0;
};
static_assert(sizeof(DFlash2EmbedParams) == 32);

struct DFlash2ScatterKvParams {
    uint64_t k_norm_offset;
    uint64_t cache_layer_elems;
    uint32_t n_tokens;
    uint32_t start_pos;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t window_size;
    float rope_theta;
    float eps;
    uint32_t _pad0;
};
static_assert(sizeof(DFlash2ScatterKvParams) == 48);

struct DFlash2ConvParams {
    uint64_t base_offset;
    uint32_t block_size;
    uint32_t hidden_size;
    uint32_t group_size;
    uint32_t side;
};
static_assert(sizeof(DFlash2ConvParams) == 24);

struct DFlash2ConvFinishNormParams {
    uint64_t base_offset;
    uint64_t norm_w_offset;
    uint32_t block_size;
    uint32_t hidden_size;
    uint32_t group_size;
    float eps;
};
static_assert(sizeof(DFlash2ConvFinishNormParams) == 32);

struct DFlash2QkvParams {
    uint64_t q_offset;
    uint64_t k_offset;
    uint64_t v_offset;
    uint32_t M;
    uint32_t K;
    uint32_t Nq;
    uint32_t Nk;
    uint32_t Nv;
    uint32_t _pad0;
};
static_assert(sizeof(DFlash2QkvParams) == 48);

struct DFlash2QkNormRopeParams {
    uint64_t q_norm_offset;
    uint64_t k_norm_offset;
    uint32_t block_size;
    uint32_t start_pos;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    float rope_theta;
    float eps;
    uint32_t _pad0;
};
static_assert(sizeof(DFlash2QkNormRopeParams) == 48);

struct DFlash2AttnParams {
    uint64_t cache_layer_elems;
    uint32_t block_size;
    uint32_t context_len;
    uint32_t sliding_window;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    float attn_scale;
    uint32_t _pad0;
};
static_assert(sizeof(DFlash2AttnParams) == 40);

struct DFlash2SwigluGemmParams {
    uint64_t gate_offset;
    uint64_t up_offset;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t _pad0;
};
static_assert(sizeof(DFlash2SwigluGemmParams) == 32);

struct DFlash2LmHeadTopKParams {
    uint64_t w_offset;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t num_tgs;
};
static_assert(sizeof(DFlash2LmHeadTopKParams) == 24);

struct DFlash2WalkParams {
    uint64_t pred_cb_offset;
    uint64_t succ_cb_offset;
    int32_t anchor_token_id;
    uint32_t num_drafts;
    uint32_t top_k;
    uint32_t rank;
    uint32_t vocab_size;
    uint32_t _pad0;
};
static_assert(sizeof(DFlash2WalkParams) == 40);

struct DFlash2DeviceOutput {
    int32_t tokens[8];
    float confidences[7];
    uint32_t _pad0;
};
static_assert(sizeof(DFlash2DeviceOutput) == 64);

constexpr uint32_t kLmHeadStage1TGs = 128; // ceil(248320 / 2048) = 122..128 chunks

// Encode dense matrix multiply C[M, N] = A[M, K] * W[N, K]^T selecting optimal kernel for M
void encode_linear_bf16(
    id<MTLComputeCommandEncoder> enc,
    MetalContext* ctx,
    id<MTLBuffer> w_buf,
    uint64_t w_offset,
    id<MTLBuffer> a_buf,
    uint64_t a_offset,
    id<MTLBuffer> c_buf,
    uint64_t c_offset,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool add_residual = false
) {
    if (M == 0 || N == 0 || K == 0) return;

    if (M == 1) {
        const char* kname = kernels::select_gemv_bf16_kernel(w_offset, K, false);
        kernels::GemvParams gp{w_offset, K, N, add_residual ? 1U : 0U, 0U};
        [enc setComputePipelineState:ctx->pipeline(kname)];
        [enc setBuffer:w_buf offset:0 atIndex:0];
        [enc setBuffer:a_buf offset:a_offset atIndex:1];
        [enc setBuffer:c_buf offset:c_offset atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(kernels::gemv_threadgroups(N), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(kernels::kGemvThreadsPerTG, 1, 1)];
    } else if (M <= 8) {
        kernels::GemmParams gp{w_offset, M, N, K, add_residual ? 1U : 0U};
        if (M >= 5U && N >= 4096U && (K & 31U) == 0U) {
            [enc setComputePipelineState:ctx->pipeline("dflash2_gemm_mma_m8")];
            [enc setBuffer:w_buf offset:0 atIndex:0];
            [enc setBuffer:a_buf offset:a_offset atIndex:1];
            [enc setBuffer:c_buf offset:c_offset atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31U) / 32U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:ctx->pipeline("dflash2_gemm_m8_4rows_unroll2")];
            [enc setBuffer:w_buf offset:0 atIndex:0];
            [enc setBuffer:a_buf offset:a_offset atIndex:1];
            [enc setBuffer:c_buf offset:c_offset atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3U) / 4U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else {
        kernels::GemmParams gp{w_offset, M, N, K, add_residual ? 1U : 0U};
        [enc setComputePipelineState:ctx->pipeline(kernels::kKernelGemmTiledBf16)];
        [enc setBuffer:w_buf offset:0 atIndex:0];
        [enc setBuffer:a_buf offset:a_offset atIndex:1];
        [enc setBuffer:c_buf offset:c_offset atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((N + 31U) / 32U, (M + 31U) / 32U, 1)
            threadsPerThreadgroup:MTLSizeMake(kernels::kGemmTiledThreadsPerTG, 1, 1)];
    }
}

void encode_rmsnorm_bf16(
    id<MTLComputeCommandEncoder> enc,
    MetalContext* ctx,
    id<MTLBuffer> w_buf,
    uint64_t w_offset,
    id<MTLBuffer> x_buf,
    uint64_t x_offset,
    id<MTLBuffer> residual_buf,
    id<MTLBuffer> out_buf,
    uint64_t out_offset,
    uint32_t M,
    uint32_t D,
    float eps,
    bool fused_add
) {
    kernels::RmsNormParams rp{w_offset, M, D, eps, 0U /* w*norm */, fused_add ? 1U : 0U, 0U};
    if (fused_add) {
        [enc setComputePipelineState:ctx->pipeline(kernels::kKernelFusedAddRmsNormBf16)];
        [enc setBuffer:w_buf offset:0 atIndex:0];
        [enc setBuffer:x_buf offset:x_offset atIndex:1];
        [enc setBuffer:residual_buf offset:0 atIndex:2];
        [enc setBuffer:out_buf offset:out_offset atIndex:3];
        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
    } else {
        [enc setComputePipelineState:ctx->pipeline(kernels::kKernelRmsNormBf16)];
        [enc setBuffer:w_buf offset:0 atIndex:0];
        [enc setBuffer:x_buf offset:x_offset atIndex:1];
        [enc setBuffer:out_buf offset:out_offset atIndex:2];
        [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    }
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

} // namespace

// -----------------------------------------------------------------------------
// Config Loader (Foundation NSJSONSerialization)
// -----------------------------------------------------------------------------

bool load_dflash2_config(const std::string& config_json_path, DFlash2Config& out, std::string* err) {
    @autoreleasepool {
        NSString* ns_path = [NSString stringWithUTF8String:config_json_path.c_str()];
        NSData* data = [NSData dataWithContentsOfFile:ns_path];
        if (!data) {
            if (err) *err = "Failed to open DFlash2 config: " + config_json_path;
            return false;
        }
        NSError* json_err = nil;
        id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&json_err];
        if (![obj isKindOfClass:[NSDictionary class]]) {
            if (err) {
                *err = "Invalid DFlash2 config JSON: " +
                       (json_err ? std::string([[json_err localizedDescription] UTF8String]) : "not an object");
            }
            return false;
        }

        NSDictionary* root = (NSDictionary*)obj;
        auto read_int = [&](NSDictionary* d, NSString* k, int32_t& dst) {
            id v = d[k];
            if ([v isKindOfClass:[NSNumber class]]) dst = [v intValue];
        };
        auto read_float = [&](NSDictionary* d, NSString* k, float& dst) {
            id v = d[k];
            if ([v isKindOfClass:[NSNumber class]]) dst = [v floatValue];
        };
        auto read_bool = [&](NSDictionary* d, NSString* k, bool& dst) {
            id v = d[k];
            if ([v isKindOfClass:[NSNumber class]]) dst = [v boolValue];
        };

        read_int(root, @"vocab_size", out.vocab_size);
        read_int(root, @"hidden_size", out.hidden_size);
        read_int(root, @"intermediate_size", out.intermediate_size);
        read_int(root, @"num_hidden_layers", out.num_hidden_layers);
        read_int(root, @"num_attention_heads", out.num_attention_heads);
        read_int(root, @"num_key_value_heads", out.num_key_value_heads);
        read_int(root, @"head_dim", out.head_dim);
        read_int(root, @"sliding_window", out.sliding_window);
        read_int(root, @"max_position_embeddings", out.max_position_embeddings);
        read_float(root, @"rms_norm_eps", out.rms_norm_eps);
        read_float(root, @"rope_theta", out.rope_theta);
        read_float(root, @"partial_rotary_factor", out.partial_rotary_factor);
        read_bool(root, @"use_gemma_norm", out.use_gemma_norm);
        read_int(root, @"block_size", out.block_size);

        NSDictionary* df = root[@"dflash_config"];
        if ([df isKindOfClass:[NSDictionary class]]) {
            read_int(df, @"block_size", out.block_size);
            read_int(df, @"mask_token_id", out.mask_token_id);
            read_int(df, @"conv_kernel_size", out.conv_kernel_size);
            read_int(df, @"conv_group_size", out.conv_group_size);
            read_int(df, @"selector_rank", out.selector_rank);
            read_int(df, @"selector_top_k", out.selector_top_k);
            NSArray* tids = df[@"target_layer_ids"];
            if ([tids isKindOfClass:[NSArray class]] && tids.count > 0) {
                out.target_layer_ids.clear();
                for (id item in tids) {
                    if ([item isKindOfClass:[NSNumber class]]) {
                        out.target_layer_ids.push_back([item intValue]);
                    }
                }
            }
        }
        return true;
    }
}

// -----------------------------------------------------------------------------
// DFlash2DraftModel
// -----------------------------------------------------------------------------

DFlash2DraftModel::~DFlash2DraftModel() {
    shutdown();
}

bool DFlash2DraftModel::init_with_shards(
    const std::string& dflash_dir,
    MetalContext* ctx,
    uint32_t embed_shard_idx,
    uint64_t embed_offset,
    uint32_t lm_head_shard_idx,
    uint64_t lm_head_offset,
    std::string* err
) {
    if (!ctx) {
        if (err) *err = "MetalContext is null";
        return false;
    }
    id<MTLBuffer> ebuf = nil;
    id<MTLBuffer> lmbuf = nil;
    uint64_t erel = 0;
    uint64_t lmrel = 0;
    if (!ctx->resolve_region(embed_shard_idx, embed_offset, 1, &ebuf, &erel) ||
        !ctx->resolve_region(lm_head_shard_idx, lm_head_offset, 1, &lmbuf, &lmrel)) {
        if (err) *err = "Failed to resolve Metal segment for shared embed_tokens or lm_head";
        return false;
    }
    return init(dflash_dir, ctx, ebuf, erel, lmbuf, lmrel, err);
}

bool DFlash2DraftModel::init(
    const std::string& dflash_dir,
    MetalContext* ctx,
    id<MTLBuffer> embed_buf,
    uint64_t embed_offset,
    id<MTLBuffer> lm_head_buf,
    uint64_t lm_head_offset,
    std::string* err
) {
    shutdown();

    if (!ctx || !ctx->is_initialized()) {
        if (err) *err = "MetalContext must be initialized before DFlash2DraftModel::init";
        return false;
    }
    if (!embed_buf || !lm_head_buf) {
        if (err) *err = "Shared embed_tokens and lm_head MTLBuffers must be non-nil";
        return false;
    }

    // Verify required compiled Metal pipelines exist
    static const char* kRequiredKernels[] = {
        "dflash2_embed_block8",
        "dflash2_norm_rope_scatter_kv",
        "dflash2_dyn_conv",
        "dflash2_dyn_conv_finish_add_rmsnorm",
        "dflash2_silu_mul_split_m8",
        "dflash2_gemm_m8",
        "dflash2_gemm_m8_4rows_unroll2",
        "dflash2_gemm_mma_m8",
        "dflash2_lm_head_m7_unroll2",
        "dflash2_qkv_proj_m8",
        "dflash2_mlp_gate_up_silu_m8",
        "dflash2_mlp_gate_up_silu_mma_m8",
        "dflash2_qk_norm_rope_m8",
        "dflash2_swa_attn_m8",
        "dflash2_topk16_stage1",
        "dflash2_lm_head_top16_stage2",
        "dflash2_candidate_walk",
        "rmsnorm_bf16",
        "fused_add_rmsnorm_bf16",
        "silu_mul_split_bf16",
        "gemm_skinny_bf16_to_f32",
        "gemm_tiled_bf16",
    };
    for (const char* kname : kRequiredKernels) {
        if (!ctx->has_pipeline(kname)) {
            if (err) *err = std::string("Missing compiled Metal kernel pipeline: ") + kname;
            return false;
        }
    }

    ctx_ = ctx;
    embed_buf_ = (void*)CFBridgingRetain(embed_buf);
    embed_offset_ = embed_offset;
    lm_head_buf_ = (void*)CFBridgingRetain(lm_head_buf);
    lm_head_offset_ = lm_head_offset;

    if (!load_dflash2_config(dflash_dir + "/config.json", cfg_, err)) {
        shutdown();
        return false;
    }
    if (cfg_.num_hidden_layers != kNumDraftLayers ||
        cfg_.block_size != kMaxBlockSize ||
        cfg_.hidden_size != 2048 ||
        cfg_.num_attention_heads != 16 ||
        cfg_.num_key_value_heads != 2 ||
        cfg_.head_dim != 128 ||
        cfg_.selector_rank != 256 ||
        cfg_.selector_top_k != 16 ||
        cfg_.use_gemma_norm) {
        if (err) {
            *err = "Unsupported DFlash2 config geometry (expected 5 layers, block=8, H=2048, 16Q/2KV, d=128, rank=256, top_k=16, use_gemma_norm=false)";
        }
        shutdown();
        return false;
    }

    if (!load_weights(dflash_dir, err) || !allocate_buffers(err)) {
        shutdown();
        return false;
    }

    kv_len_ = 0;
    initialized_ = true;
    return true;
}

bool DFlash2DraftModel::load_weights(const std::string& dflash_dir, std::string* err) {
    if (!weights_loader_.open_dir(dflash_dir, err)) {
        return false;
    }
    if (weights_loader_.shards().empty() || !weights_loader_.shards()[0].is_mapped) {
        if (err) *err = "No mapped safetensors shard found in " + dflash_dir;
        return false;
    }
    if (weights_loader_.shards().size() != 1) {
        if (err) *err = "Expected single safetensors shard in " + dflash_dir;
        return false;
    }

    const ShardRegion& shard = weights_loader_.shards()[0];
    weights_buf_ = ctx_->wrap_nocopy(shard.base, shard.aligned_size, "dflash2_weights");
    if (!weights_buf_) {
        if (err) *err = "wrap_nocopy failed for DFlash2 weights: " + shard.path;
        return false;
    }

    auto require_tensor = [&](const std::string& name, uint64_t& out_off) -> bool {
        const TensorInfo* t = weights_loader_.find(name);
        if (!t || t->shard_idx != 0) {
            if (err) *err = "Missing DFlash2 tensor: " + name;
            return false;
        }
        out_off = t->byte_offset;
        return true;
    };

    if (!require_tensor("fc.weight", fc_offset_) ||
        !require_tensor("hidden_norm.weight", hidden_norm_offset_) ||
        !require_tensor("norm.weight", final_norm_offset_) ||
        !require_tensor("candidate_selector.hidden_projection.weight", hidden_proj_offset_) ||
        !require_tensor("candidate_selector.predecessor_codebook", pred_codebook_offset_) ||
        !require_tensor("candidate_selector.successor_codebook", succ_codebook_offset_)) {
        return false;
    }

    for (int i = 0; i < kNumDraftLayers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        LayerOffsets& L = layers_[i];
        if (!require_tensor(p + "input_layernorm.weight", L.input_layernorm) ||
            !require_tensor(p + "post_attention_layernorm.weight", L.post_attention_layernorm) ||
            !require_tensor(p + "attention_conv.base_kernel", L.attn_conv_base) ||
            !require_tensor(p + "attention_conv.kernel_projection.weight", L.attn_conv_proj) ||
            !require_tensor(p + "mlp_conv.base_kernel", L.mlp_conv_base) ||
            !require_tensor(p + "mlp_conv.kernel_projection.weight", L.mlp_conv_proj) ||
            !require_tensor(p + "self_attn.q_proj.weight", L.q_proj) ||
            !require_tensor(p + "self_attn.k_proj.weight", L.k_proj) ||
            !require_tensor(p + "self_attn.v_proj.weight", L.v_proj) ||
            !require_tensor(p + "self_attn.o_proj.weight", L.o_proj) ||
            !require_tensor(p + "self_attn.q_norm.weight", L.q_norm) ||
            !require_tensor(p + "self_attn.k_norm.weight", L.k_norm) ||
            !require_tensor(p + "mlp.gate_proj.weight", L.gate_proj) ||
            !require_tensor(p + "mlp.up_proj.weight", L.up_proj) ||
            !require_tensor(p + "mlp.down_proj.weight", L.down_proj)) {
            return false;
        }
    }

    return true;
}

bool DFlash2DraftModel::allocate_buffers(std::string* err) {
    allocated_bytes_ = 0;

    auto alloc_priv = [&](MetalBuffer& dst, size_t bytes, const char* label) -> bool {
        dst = ctx_->alloc_private(bytes, label);
        if (!dst) {
            if (err) *err = std::string("Failed allocating DFlash2 private buffer: ") + label;
            return false;
        }
        allocated_bytes_ += bytes;
        return true;
    };

    const size_t kv_cache_bytes =
        static_cast<size_t>(kNumDraftLayers) * cfg_.sliding_window * cfg_.num_key_value_heads * cfg_.head_dim * 2ULL;
    const size_t h = static_cast<size_t>(cfg_.hidden_size);
    const size_t kv_dim = static_cast<size_t>(cfg_.num_key_value_heads * cfg_.head_dim);
    const size_t b = static_cast<size_t>(cfg_.block_size);
    const size_t d_cnt = static_cast<size_t>(cfg_.num_draft_tokens());

    if (!alloc_priv(ctx_k_cache_, kv_cache_bytes, "dflash2_ctx_k") ||
        !alloc_priv(ctx_v_cache_, kv_cache_bytes, "dflash2_ctx_v") ||
        !alloc_priv(ctx_c_buf_, static_cast<size_t>(max_ingest_tokens_) * h * 2ULL, "dflash2_ctx_c") ||
        !alloc_priv(ctx_c_norm_buf_, static_cast<size_t>(max_ingest_tokens_) * h * 2ULL, "dflash2_ctx_cnorm") ||
        !alloc_priv(ctx_k_tmp_buf_, static_cast<size_t>(max_ingest_tokens_) * kv_dim * 2ULL, "dflash2_ctx_ktmp") ||
        !alloc_priv(ctx_v_tmp_buf_, static_cast<size_t>(max_ingest_tokens_) * kv_dim * 2ULL, "dflash2_ctx_vtmp") ||
        !alloc_priv(residual_buf_, b * h * 2ULL, "dflash2_residual") ||
        !alloc_priv(act_buf_, b * h * 2ULL, "dflash2_act") ||
        !alloc_priv(norm_buf_, b * h * 2ULL, "dflash2_norm") ||
        !alloc_priv(conv_in_buf_, b * h * 2ULL, "dflash2_conv_in") ||
        !alloc_priv(conv_coeffs_buf_, b * 512ULL * 2ULL, "dflash2_conv_coeffs") ||
        !alloc_priv(q_buf_, b * h * 2ULL, "dflash2_q") ||
        !alloc_priv(k_ephem_buf_, b * kv_dim * 2ULL, "dflash2_k_ephem") ||
        !alloc_priv(v_ephem_buf_, b * kv_dim * 2ULL, "dflash2_v_ephem") ||
        !alloc_priv(attn_out_buf_, b * h * 2ULL, "dflash2_attn_out") ||
        !alloc_priv(mlp_gate_buf_, b * static_cast<size_t>(cfg_.intermediate_size) * 2ULL, "dflash2_mlp_gate") ||
        !alloc_priv(mlp_up_buf_, b * static_cast<size_t>(cfg_.intermediate_size) * 2ULL, "dflash2_mlp_up") ||
        !alloc_priv(mlp_inter_buf_, b * static_cast<size_t>(cfg_.intermediate_size) * 2ULL, "dflash2_mlp_inter") ||
        !alloc_priv(out_buf_, b * h * 2ULL, "dflash2_out") ||
        !alloc_priv(lm_logits_f32_buf_, d_cnt * static_cast<size_t>(cfg_.vocab_size) * sizeof(float), "dflash2_lm_logits_f32") ||
        !alloc_priv(lm_stage1_vals_buf_, d_cnt * kLmHeadStage1TGs * 16ULL * sizeof(float), "dflash2_lm_s1_vals") ||
        !alloc_priv(lm_stage1_ids_buf_, d_cnt * kLmHeadStage1TGs * 16ULL * sizeof(int32_t), "dflash2_lm_s1_ids") ||
        !alloc_priv(cand_vals_buf_, d_cnt * 16ULL * sizeof(float), "dflash2_cand_vals") ||
        !alloc_priv(cand_ids_buf_, d_cnt * 16ULL * sizeof(int32_t), "dflash2_cand_ids") ||
        !alloc_priv(z_buf_, d_cnt * static_cast<size_t>(cfg_.selector_rank) * sizeof(float), "dflash2_z")) {
        return false;
    }

    result_shared_buf_ = ctx_->alloc_shared(sizeof(DFlash2DeviceOutput), "dflash2_result_shared");
    if (!result_shared_buf_) {
        if (err) *err = "Failed allocating DFlash2 shared output buffer";
        return false;
    }
    allocated_bytes_ += sizeof(DFlash2DeviceOutput);
    return true;
}

void DFlash2DraftModel::shutdown() {
    weights_buf_.reset();
    weights_loader_.close();

    ctx_k_cache_.reset();
    ctx_v_cache_.reset();
    ctx_c_buf_.reset();
    ctx_c_norm_buf_.reset();
    ctx_k_tmp_buf_.reset();
    ctx_v_tmp_buf_.reset();
    residual_buf_.reset();
    act_buf_.reset();
    norm_buf_.reset();
    conv_in_buf_.reset();
    conv_coeffs_buf_.reset();
    q_buf_.reset();
    k_ephem_buf_.reset();
    v_ephem_buf_.reset();
    attn_out_buf_.reset();
    mlp_gate_buf_.reset();
    mlp_up_buf_.reset();
    mlp_inter_buf_.reset();
    out_buf_.reset();
    lm_logits_f32_buf_.reset();
    lm_stage1_vals_buf_.reset();
    lm_stage1_ids_buf_.reset();
    cand_vals_buf_.reset();
    cand_ids_buf_.reset();
    z_buf_.reset();
    result_shared_buf_.reset();

    if (embed_buf_) {
        CFRelease(embed_buf_);
        embed_buf_ = nullptr;
    }
    if (lm_head_buf_) {
        CFRelease(lm_head_buf_);
        lm_head_buf_ = nullptr;
    }

    embed_offset_ = 0;
    lm_head_offset_ = 0;
    allocated_bytes_ = 0;
    kv_len_ = 0;
    ctx_ = nullptr;
    initialized_ = false;
}

void DFlash2DraftModel::reset() {
    kv_len_ = 0;
}

void DFlash2DraftModel::rollback(int32_t new_kv_len) {
    kv_len_ = std::clamp(new_kv_len, 0, kv_len_);
}

void DFlash2DraftModel::encode_precompute_context_kv(
    id<MTLCommandBuffer> cmd_buf,
    id<MTLBuffer> taps_buf,
    uint64_t taps_offset,
    int32_t num_tokens,
    int32_t start_pos
) {
    if (!initialized_ || !cmd_buf || !taps_buf || num_tokens <= 0) {
        return;
    }

    // Only the last `sliding_window` (2048) tokens fit in the draft sliding-window KV ring.
    const int32_t n_eff = std::min(num_tokens, cfg_.sliding_window);
    const int32_t skip = num_tokens - n_eff;
    const int32_t pos0 = start_pos + skip;
    const uint64_t tap_row_bytes = static_cast<uint64_t>(cfg_.target_tap_dim()) * 2ULL;
    const uint64_t eff_taps_off = taps_offset + static_cast<uint64_t>(skip) * tap_row_bytes;

    id<MTLComputeCommandEncoder> enc = [cmd_buf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    id<MTLBuffer> wbuf = weights_buf_.mtl_buffer();
    const uint32_t M = static_cast<uint32_t>(n_eff);
    const uint32_t H = static_cast<uint32_t>(cfg_.hidden_size);
    const uint32_t tap_dim = static_cast<uint32_t>(cfg_.target_tap_dim());
    const uint32_t kv_dim = static_cast<uint32_t>(cfg_.num_key_value_heads * cfg_.head_dim);
    const uint64_t cache_layer_stride =
        static_cast<uint64_t>(cfg_.sliding_window) * kv_dim;

    // 1. fc.weight [2048, 10240] + hidden_norm [2048]
    encode_linear_bf16(enc, ctx_, wbuf, fc_offset_, taps_buf, eff_taps_off,
                       ctx_c_buf_.mtl_buffer(), 0, M, H, tap_dim);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encode_rmsnorm_bf16(enc, ctx_, wbuf, hidden_norm_offset_,
                        ctx_c_buf_.mtl_buffer(), 0, nil,
                        ctx_c_norm_buf_.mtl_buffer(), 0, M, H, cfg_.rms_norm_eps, false);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 2. Project K_ctx, V_ctx directly (NO attention_conv on context!) + k_norm + RoPE + scatter
    // Note: use separate per-layer slices inside ctx_k_tmp_buf_ / ctx_v_tmp_buf_ if M<=max_ingest,
    // or run k_proj + v_proj concurrently per layer.
    id<MTLComputePipelineState> scatter_pso = ctx_->pipeline("dflash2_norm_rope_scatter_kv");
    for (int l = 0; l < kNumDraftLayers; ++l) {
        const LayerOffsets& L = layers_[l];
        encode_linear_bf16(enc, ctx_, wbuf, L.k_proj,
                           ctx_c_norm_buf_.mtl_buffer(), 0,
                           ctx_k_tmp_buf_.mtl_buffer(), 0, M, kv_dim, H);
        encode_linear_bf16(enc, ctx_, wbuf, L.v_proj,
                           ctx_c_norm_buf_.mtl_buffer(), 0,
                           ctx_v_tmp_buf_.mtl_buffer(), 0, M, kv_dim, H);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        DFlash2ScatterKvParams sp{
            L.k_norm,
            static_cast<uint64_t>(l) * cache_layer_stride,
            M,
            static_cast<uint32_t>(pos0),
            static_cast<uint32_t>(cfg_.num_key_value_heads),
            static_cast<uint32_t>(cfg_.head_dim),
            static_cast<uint32_t>(cfg_.sliding_window),
            cfg_.rope_theta,
            cfg_.rms_norm_eps,
            0U,
        };
        [enc setComputePipelineState:scatter_pso];
        [enc setBuffer:ctx_k_tmp_buf_.mtl_buffer() offset:0 atIndex:0];
        [enc setBuffer:ctx_v_tmp_buf_.mtl_buffer() offset:0 atIndex:1];
        [enc setBuffer:wbuf offset:0 atIndex:2];
        [enc setBuffer:ctx_k_cache_.mtl_buffer() offset:0 atIndex:3];
        [enc setBuffer:ctx_v_cache_.mtl_buffer() offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(M * static_cast<uint32_t>(cfg_.num_key_value_heads), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    [enc endEncoding];
    kv_len_ = std::max(kv_len_, start_pos + num_tokens);
}

bool DFlash2DraftModel::precompute_context_kv(
    id<MTLBuffer> taps_buf,
    uint64_t taps_offset,
    int32_t num_tokens,
    int32_t start_pos,
    std::string* err
) {
    if (!initialized_) {
        if (err) *err = "DFlash2DraftModel is not initialized";
        return false;
    }
    if (num_tokens <= 0) {
        return true;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cmd_buf = [ctx_->queue() commandBuffer];
        if (!cmd_buf) {
            if (err) *err = "Failed to allocate Metal command buffer for DFlash2 context KV";
            return false;
        }
        encode_precompute_context_kv(cmd_buf, taps_buf, taps_offset, num_tokens, start_pos);
        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];
        if (cmd_buf.status == MTLCommandBufferStatusError) {
            if (err) {
                *err = std::string("DFlash2 context KV Metal error: ") +
                       (cmd_buf.error ? [[cmd_buf.error localizedDescription] UTF8String] : "unknown");
            }
            return false;
        }
        return true;
    }
}

bool DFlash2DraftModel::draft_step(
    int32_t anchor_token_id,
    id<MTLBuffer> pending_taps_buf,
    uint64_t pending_taps_offset,
    int32_t num_pending_taps,
    int32_t taps_start_pos,
    DFlash2DraftResult& out,
    std::string* err
) {
    if (!initialized_) {
        if (err) *err = "DFlash2DraftModel is not initialized";
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();

    @autoreleasepool {
        id<MTLCommandBuffer> cmd_buf = [ctx_->queue() commandBuffer];
        if (!cmd_buf) {
            if (err) *err = "Failed to create Metal command buffer for DFlash2 draft_step";
            return false;
        }

        // Optional context KV ingestion in the same command buffer (no extra CPU sync)
        if (num_pending_taps > 0 && pending_taps_buf != nil) {
            encode_precompute_context_kv(cmd_buf, pending_taps_buf, pending_taps_offset,
                                         num_pending_taps, taps_start_pos);
        }

        id<MTLComputeCommandEncoder> enc = [cmd_buf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        id<MTLBuffer> wbuf = weights_buf_.mtl_buffer();
        id<MTLBuffer> embed_buf = (__bridge id<MTLBuffer>)embed_buf_;
        id<MTLBuffer> lm_head_buf = (__bridge id<MTLBuffer>)lm_head_buf_;

        const uint32_t B = static_cast<uint32_t>(cfg_.block_size); // 8
        const uint32_t D = static_cast<uint32_t>(cfg_.num_draft_tokens()); // 7
        const uint32_t H = static_cast<uint32_t>(cfg_.hidden_size); // 2048
        const uint32_t I = static_cast<uint32_t>(cfg_.intermediate_size); // 6144
        const uint32_t kv_dim = static_cast<uint32_t>(cfg_.num_key_value_heads * cfg_.head_dim); // 256
        const uint64_t cache_layer_stride = static_cast<uint64_t>(cfg_.sliding_window) * kv_dim;
        const uint32_t ctx_len = static_cast<uint32_t>(kv_len_);

        // 1. Embed [anchor_token_id, MASK x 7] -> residual_buf_
        {
            DFlash2EmbedParams ep{
                embed_offset_,
                anchor_token_id,
                cfg_.mask_token_id,
                B,
                H,
                static_cast<uint32_t>(cfg_.vocab_size),
                0U,
            };
            [enc setComputePipelineState:ctx_->pipeline("dflash2_embed_block8")];
            [enc setBuffer:embed_buf offset:0 atIndex:0];
            [enc setBuffer:residual_buf_.mtl_buffer() offset:0 atIndex:1];
            [enc setBytes:&ep length:sizeof(ep) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((H + 255U) / 256U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 2. All 5 draft layers
        id<MTLComputePipelineState> conv_pso = ctx_->pipeline("dflash2_dyn_conv");
        id<MTLComputePipelineState> conv_finish_norm_pso = ctx_->pipeline("dflash2_dyn_conv_finish_add_rmsnorm");
        id<MTLComputePipelineState> qknorm_pso = ctx_->pipeline("dflash2_qk_norm_rope_m8");
        id<MTLComputePipelineState> attn_pso = ctx_->pipeline("dflash2_swa_attn_m8");
        id<MTLComputePipelineState> silu_split_pso = ctx_->pipeline("dflash2_silu_mul_split_m8");

        const MTLSize conv_grid = MTLSizeMake((H + 31U) / 32U, B, 1);
        const MTLSize conv_tg = MTLSizeMake(32, 1, 1);

        // Layer 0 pre-attention RMSNorm (layers 1..4 are fused into previous layer's mlp_conv finish)
        encode_rmsnorm_bf16(enc, ctx_, wbuf, layers_[0].input_layernorm,
                            residual_buf_.mtl_buffer(), 0, nil,
                            norm_buf_.mtl_buffer(), 0, B, H, cfg_.rms_norm_eps, false);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        for (int l = 0; l < kNumDraftLayers; ++l) {
            const LayerOffsets& L = layers_[l];

            // attention_conv: coeffs -> prepare (side=0)
            encode_linear_bf16(enc, ctx_, wbuf, L.attn_conv_proj,
                               norm_buf_.mtl_buffer(), 0,
                               conv_coeffs_buf_.mtl_buffer(), 0, B, 512U, H);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            {
                DFlash2ConvParams cp{L.attn_conv_base, B, H, static_cast<uint32_t>(cfg_.conv_group_size), 0U};
                [enc setComputePipelineState:conv_pso];
                [enc setBuffer:norm_buf_.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:conv_coeffs_buf_.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:wbuf offset:0 atIndex:2];
                [enc setBuffer:conv_in_buf_.mtl_buffer() offset:0 atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                [enc dispatchThreadgroups:conv_grid threadsPerThreadgroup:conv_tg];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Q, K, V projections run concurrently (independent outputs!)
            encode_linear_bf16(enc, ctx_, wbuf, L.q_proj,
                               conv_in_buf_.mtl_buffer(), 0,
                               q_buf_.mtl_buffer(), 0, B, H, H);
            encode_linear_bf16(enc, ctx_, wbuf, L.k_proj,
                               conv_in_buf_.mtl_buffer(), 0,
                               k_ephem_buf_.mtl_buffer(), 0, B, kv_dim, H);
            encode_linear_bf16(enc, ctx_, wbuf, L.v_proj,
                               conv_in_buf_.mtl_buffer(), 0,
                               v_ephem_buf_.mtl_buffer(), 0, B, kv_dim, H);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // QK-Norm (w * norm) + 128-dim NeoX RoPE
            {
                DFlash2QkNormRopeParams nrp{
                    L.q_norm, L.k_norm, B, ctx_len,
                    static_cast<uint32_t>(cfg_.num_attention_heads),
                    static_cast<uint32_t>(cfg_.num_key_value_heads),
                    static_cast<uint32_t>(cfg_.head_dim),
                    cfg_.rope_theta, cfg_.rms_norm_eps, 0U,
                };
                [enc setComputePipelineState:qknorm_pso];
                [enc setBuffer:q_buf_.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:k_ephem_buf_.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:wbuf offset:0 atIndex:2];
                [enc setBytes:&nrp length:sizeof(nrp) atIndex:3];
                const uint32_t qk_tgs = B * static_cast<uint32_t>(cfg_.num_attention_heads + cfg_.num_key_value_heads);
                [enc dispatchThreadgroups:MTLSizeMake(qk_tgs, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Causal SWA-2048 GQA Attention
            {
                DFlash2AttnParams ap{
                    static_cast<uint64_t>(l) * cache_layer_stride,
                    B, ctx_len,
                    static_cast<uint32_t>(cfg_.sliding_window),
                    static_cast<uint32_t>(cfg_.num_attention_heads),
                    static_cast<uint32_t>(cfg_.num_key_value_heads),
                    static_cast<uint32_t>(cfg_.head_dim),
                    1.0f / std::sqrt(static_cast<float>(cfg_.head_dim)),
                    0U,
                };
                [enc setComputePipelineState:attn_pso];
                [enc setBuffer:q_buf_.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:ctx_k_cache_.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:ctx_v_cache_.mtl_buffer() offset:0 atIndex:2];
                [enc setBuffer:k_ephem_buf_.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:v_ephem_buf_.mtl_buffer() offset:0 atIndex:4];
                [enc setBuffer:attn_out_buf_.mtl_buffer() offset:0 atIndex:5];
                [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<uint32_t>(cfg_.num_attention_heads), B, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // o_proj -> act_buf_ (temp), then fused attention_conv.finish + residual += act + post_attention_layernorm -> norm_buf_
            encode_linear_bf16(enc, ctx_, wbuf, L.o_proj,
                               attn_out_buf_.mtl_buffer(), 0,
                               act_buf_.mtl_buffer(), 0, B, H, H);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            {
                DFlash2ConvFinishNormParams cfnp{
                    L.attn_conv_base, L.post_attention_layernorm, B, H,
                    static_cast<uint32_t>(cfg_.conv_group_size), cfg_.rms_norm_eps
                };
                [enc setComputePipelineState:conv_finish_norm_pso];
                [enc setBuffer:act_buf_.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:conv_coeffs_buf_.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:wbuf offset:0 atIndex:2];
                [enc setBuffer:residual_buf_.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:norm_buf_.mtl_buffer() offset:0 atIndex:4];
                [enc setBytes:&cfnp length:sizeof(cfnp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // mlp_conv: coeffs -> prepare (side=0) -> conv_in_buf_
            encode_linear_bf16(enc, ctx_, wbuf, L.mlp_conv_proj,
                               norm_buf_.mtl_buffer(), 0,
                               conv_coeffs_buf_.mtl_buffer(), 0, B, 512U, H);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            {
                DFlash2ConvParams cp{L.mlp_conv_base, B, H, static_cast<uint32_t>(cfg_.conv_group_size), 0U};
                [enc setComputePipelineState:conv_pso];
                [enc setBuffer:norm_buf_.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:conv_coeffs_buf_.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:wbuf offset:0 atIndex:2];
                [enc setBuffer:conv_in_buf_.mtl_buffer() offset:0 atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                [enc dispatchThreadgroups:conv_grid threadsPerThreadgroup:conv_tg];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // gate_proj + up_proj run concurrently!
            encode_linear_bf16(enc, ctx_, wbuf, L.gate_proj,
                               conv_in_buf_.mtl_buffer(), 0,
                               mlp_gate_buf_.mtl_buffer(), 0, B, I, H);
            encode_linear_bf16(enc, ctx_, wbuf, L.up_proj,
                               conv_in_buf_.mtl_buffer(), 0,
                               mlp_up_buf_.mtl_buffer(), 0, B, I, H);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            {
                kernels::SiluMulParams smp{B, I};
                const uint32_t total4 = (B * I) >> 2;
                [enc setComputePipelineState:silu_split_pso];
                [enc setBuffer:mlp_gate_buf_.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:mlp_up_buf_.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:mlp_inter_buf_.mtl_buffer() offset:0 atIndex:2];
                [enc setBytes:&smp length:sizeof(smp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((total4 + 255U) / 256U, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // down_proj -> act_buf_ (temp), then fused mlp_conv.finish + residual += act + next norm
            encode_linear_bf16(enc, ctx_, wbuf, L.down_proj,
                               mlp_inter_buf_.mtl_buffer(), 0,
                               act_buf_.mtl_buffer(), 0, B, H, I);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            {
                const uint64_t next_norm_off =
                    (l + 1 < kNumDraftLayers) ? layers_[l + 1].input_layernorm : final_norm_offset_;
                id<MTLBuffer> next_out =
                    (l + 1 < kNumDraftLayers) ? norm_buf_.mtl_buffer() : out_buf_.mtl_buffer();
                DFlash2ConvFinishNormParams cfnp{
                    L.mlp_conv_base, next_norm_off, B, H,
                    static_cast<uint32_t>(cfg_.conv_group_size), cfg_.rms_norm_eps
                };
                [enc setComputePipelineState:conv_finish_norm_pso];
                [enc setBuffer:act_buf_.mtl_buffer() offset:0 atIndex:0];
                [enc setBuffer:conv_coeffs_buf_.mtl_buffer() offset:0 atIndex:1];
                [enc setBuffer:wbuf offset:0 atIndex:2];
                [enc setBuffer:residual_buf_.mtl_buffer() offset:0 atIndex:3];
                [enc setBuffer:next_out offset:0 atIndex:4];
                [enc setBytes:&cfnp length:sizeof(cfnp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // Slice out[1..7] at byte offset H * 2 (4096 bytes)
        const uint64_t draft_slice_off = static_cast<uint64_t>(H) * 2ULL;

        // 4. High-bandwidth LM head (dflash2_lm_head_m7_unroll2, 8 rows/TG) + hidden_projection concurrently!
        {
            const uint32_t V = static_cast<uint32_t>(cfg_.vocab_size);
            const uint32_t topk_chunks = (V + 2047U) / 2048U; // 122 (<= kLmHeadStage1TGs)
            kernels::GemmParams gp{lm_head_offset_, D, V, H, 0U};
            [enc setComputePipelineState:ctx_->pipeline("dflash2_lm_head_m7_unroll2")];
            [enc setBuffer:lm_head_buf offset:0 atIndex:0];
            [enc setBuffer:out_buf_.mtl_buffer() offset:draft_slice_off atIndex:1];
            [enc setBuffer:lm_logits_f32_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((V + 7U) / 8U, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            const uint32_t R = static_cast<uint32_t>(cfg_.selector_rank);
            kernels::GemmParams hgp{hidden_proj_offset_, D, R, H, 0U};
            [enc setComputePipelineState:ctx_->pipeline(kernels::kKernelGemmSkinnyBf16ToF32)];
            [enc setBuffer:wbuf offset:0 atIndex:0];
            [enc setBuffer:out_buf_.mtl_buffer() offset:draft_slice_off atIndex:1];
            [enc setBuffer:z_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&hgp length:sizeof(hgp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((R + kernels::kGemmSkinnyRowsPerTG - 1U) / kernels::kGemmSkinnyRowsPerTG, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(kernels::kGemmSkinnyThreadsPerTG, 1, 1)];

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            DFlash2LmHeadTopKParams lp{lm_head_offset_, D, V, H, topk_chunks};
            [enc setComputePipelineState:ctx_->pipeline("dflash2_topk16_stage1")];
            [enc setBuffer:lm_logits_f32_buf_.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:lm_stage1_vals_buf_.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:lm_stage1_ids_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBytes:&lp length:sizeof(lp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(topk_chunks, D, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:ctx_->pipeline("dflash2_lm_head_top16_stage2")];
            [enc setBuffer:lm_stage1_vals_buf_.mtl_buffer() offset:0 atIndex:0];
            [enc setBuffer:lm_stage1_ids_buf_.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:cand_vals_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:cand_ids_buf_.mtl_buffer() offset:0 atIndex:3];
            [enc setBytes:&lp length:sizeof(lp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(D, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // 5. Low-rank edge scoring + sequential greedy walk + softmax confidences
        {
            DFlash2WalkParams wp{
                pred_codebook_offset_,
                succ_codebook_offset_,
                anchor_token_id,
                D,
                static_cast<uint32_t>(cfg_.selector_top_k),
                static_cast<uint32_t>(cfg_.selector_rank),
                static_cast<uint32_t>(cfg_.vocab_size),
                0U,
            };
            [enc setComputePipelineState:ctx_->pipeline("dflash2_candidate_walk")];
            [enc setBuffer:wbuf offset:0 atIndex:0];
            [enc setBuffer:cand_vals_buf_.mtl_buffer() offset:0 atIndex:1];
            [enc setBuffer:cand_ids_buf_.mtl_buffer() offset:0 atIndex:2];
            [enc setBuffer:z_buf_.mtl_buffer() offset:0 atIndex:3];
            [enc setBuffer:result_shared_buf_.mtl_buffer() offset:0 atIndex:4];
            [enc setBytes:&wp length:sizeof(wp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(static_cast<uint32_t>(cfg_.selector_rank), 1, 1)];
        }

        [enc endEncoding];
        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];

        if (cmd_buf.status == MTLCommandBufferStatusError) {
            if (err) {
                *err = std::string("DFlash2 draft_step Metal error: ") +
                       (cmd_buf.error ? [[cmd_buf.error localizedDescription] UTF8String] : "unknown");
            }
            return false;
        }

        const auto* dev_out = static_cast<const DFlash2DeviceOutput*>(result_shared_buf_.contents());
        out.block_size = cfg_.block_size;
        for (int i = 0; i < kMaxBlockSize; ++i) {
            out.tokens[i] = dev_out->tokens[i];
        }
        for (int i = 0; i < kMaxDraftTokens; ++i) {
            out.confidences[i] = dev_out->confidences[i];
        }
        const auto t1 = std::chrono::steady_clock::now();
        out.draft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return true;
    }
}

} // namespace qwen4
