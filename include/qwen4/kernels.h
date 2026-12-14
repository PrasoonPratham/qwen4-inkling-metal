#pragma once

#include <cstddef>
#include <cstdint>

namespace qwen4::kernels {

// Shader source files under shaders/ (loaded & compiled at runtime via newLibraryWithSource:).
// common.metal is guarded with #ifndef QWEN4_COMMON_METAL and MUST be inlined for #include "common.metal".
inline constexpr const char* kCommonShaderFile = "shaders/common.metal";
inline constexpr const char* kShaderFiles[] = {
    "shaders/gemv_gemm.metal",
    "shaders/moe.metal",
    "shaders/deltanet.metal",
    "shaders/qsa.metal",
    "shaders/mtp.metal",
};

// -----------------------------------------------------------------------------
// Kernel function names (unique across all .metal files)
// -----------------------------------------------------------------------------

// gemv_gemm.metal
inline constexpr const char* kKernelEmbeddingLookupBf16     = "embedding_lookup_bf16";
inline constexpr const char* kKernelResidualAddBf16         = "residual_add_bf16";
inline constexpr const char* kKernelRmsNormBf16             = "rmsnorm_bf16";
inline constexpr const char* kKernelFusedAddRmsNormBf16     = "fused_add_rmsnorm_bf16";
inline constexpr const char* kKernelGroupedRmsNormBf16      = "grouped_rmsnorm_bf16";
inline constexpr const char* kKernelGemvBf16Aligned         = "gemv_bf16_aligned";
inline constexpr const char* kKernelGemvBf16Unaligned       = "gemv_bf16_unaligned";
inline constexpr const char* kKernelGemvBf16ToF32Aligned    = "gemv_bf16_to_f32_aligned";
inline constexpr const char* kKernelGemvBf16ToF32Unaligned  = "gemv_bf16_to_f32_unaligned";
inline constexpr const char* kKernelGemmSkinnyBf16          = "gemm_skinny_bf16";
inline constexpr const char* kKernelGemmSkinnyBf16ToF32     = "gemm_skinny_bf16_to_f32";
inline constexpr const char* kKernelGemmTiledBf16           = "gemm_tiled_bf16";
inline constexpr const char* kKernelGemmTiledBf16ToF32      = "gemm_tiled_bf16_to_f32";
inline constexpr const char* kKernelRopeBf16                = "rope_bf16";
inline constexpr const char* kKernelSiluMulBf16             = "silu_mul_bf16";
inline constexpr const char* kKernelSiluMulSplitBf16        = "silu_mul_split_bf16";
inline constexpr const char* kKernelArgmaxF32Stage1         = "argmax_f32_stage1";
inline constexpr const char* kKernelArgmaxF32Stage2         = "argmax_f32_stage2";
inline constexpr const char* kKernelCastF32ToBf16           = "cast_f32_to_bf16";
inline constexpr const char* kKernelCastBf16ToF32           = "cast_bf16_to_f32";
// Hyper-Connections & Layer-2 PLE
inline constexpr const char* kKernelHcInitStreamsBf16       = "hc_init_streams_bf16";
inline constexpr const char* kKernelHcDownSiluBf16          = "hc_down_silu_bf16";
inline constexpr const char* kKernelHcInjectWeightBf16      = "hc_inject_weight_bf16";
inline constexpr const char* kKernelHcUpCombineBf16         = "hc_up_combine_bf16";
inline constexpr const char* kKernelHcPostInjectBf16        = "hc_post_inject_bf16";
inline constexpr const char* kKernelPleGateBf16             = "ple_gate_bf16";
inline constexpr const char* kKernelPleConv1dDecodeBf16     = "ple_conv1d_decode_bf16";
inline constexpr const char* kKernelPleConv1dPrefillBf16    = "ple_conv1d_prefill_bf16";

// moe.metal
inline constexpr const char* kKernelMoeRouterLogitsF32      = "moe_router_logits_f32";
inline constexpr const char* kKernelMoeSoftmaxTopk8F32      = "moe_softmax_topk8_f32";
inline constexpr const char* kKernelMoeDecodeGateUpSwiglu   = "moe_decode_gate_up_swiglu_bf16";
inline constexpr const char* kKernelMoeSharedSwigluBf16     = "moe_shared_expert_swiglu_bf16";
inline constexpr const char* kKernelMoeDecodeDownAccum      = "moe_decode_down_accum_bf16";
inline constexpr const char* kKernelMoeBuildWorklistU32     = "moe_build_worklist_u32";
inline constexpr const char* kKernelMoeBuildActiveWorklistU32 = "moe_build_active_worklist_u32";
inline constexpr const char* kKernelMoeUnionGateUpSwiglu    = "moe_union_gate_up_swiglu_bf16";
inline constexpr const char* kKernelMoeUnionDownBf16        = "moe_union_down_bf16";
inline constexpr const char* kKernelMoeUnionGateUpActive    = "moe_union_gate_up_swiglu_active_bf16";
inline constexpr const char* kKernelMoeUnionDownActiveBf16  = "moe_union_down_active_bf16";
inline constexpr const char* kKernelMoeWeightedReduceBf16   = "moe_weighted_reduce_bf16";

// deltanet.metal
inline constexpr const char* kKernelDeltaConv1dDecodeBf16   = "deltanet_conv1d_decode_bf16";
inline constexpr const char* kKernelDeltaStateDecodeBf16    = "deltanet_state_decode_f32";
inline constexpr const char* kKernelDeltaNormGatedBf16      = "deltanet_norm_gated_bf16";
inline constexpr const char* kKernelDeltaConv1dVerifyBf16   = "deltanet_conv1d_verify_bf16";
inline constexpr const char* kKernelDeltaStateVerifyF32     = "deltanet_state_verify_f32";
inline constexpr const char* kKernelDeltaConv1dPrefillBf16  = "deltanet_conv1d_prefill_bf16";
inline constexpr const char* kKernelDeltaChunkPrepareF32    = "deltanet_chunk_prepare_f32";
inline constexpr const char* kKernelDeltaChunkRecurrenceF32 = "deltanet_chunk_recurrence_f32";

// qsa.metal
inline constexpr const char* kKernelQsaPrepareKvQBf16       = "qsa_prepare_kv_and_q_bf16";
inline constexpr const char* kKernelQsaPoolBlocksBf16       = "qsa_pool_blocks_bf16";
inline constexpr const char* kKernelQsaIndexerScoreF32      = "qsa_indexer_score_blocks_f32";
inline constexpr const char* kKernelQsaTop512TrivialU32     = "qsa_top512_trivial_u32";
inline constexpr const char* kKernelQsaTop512RadixHistU32   = "qsa_top512_radix_hist_u32";
inline constexpr const char* kKernelQsaTop512RadixStepU32   = "qsa_top512_radix_step_u32";
inline constexpr const char* kKernelQsaTop512RadixEmitU32   = "qsa_top512_radix_emit_u32";
inline constexpr const char* kKernelQsaSparseFlashSplitF32  = "qsa_sparse_flash_split_f32";
inline constexpr const char* kKernelQsaSparseFlashReduceBf16= "qsa_sparse_flash_reduce_gate_bf16";
inline constexpr const char* kKernelQsaIndexerScoreBatchedF32 = "qsa_indexer_score_batched_f32";
inline constexpr const char* kKernelQsaTop512BatchedU32       = "qsa_top512_batched_u32";
inline constexpr const char* kKernelQsaSparseFlashSplitBatchedF32  = "qsa_sparse_flash_split_batched_f32";
inline constexpr const char* kKernelQsaSparseFlashReduceBatchedBf16 = "qsa_sparse_flash_reduce_gate_batched_bf16";

// mtp.metal
inline constexpr const char* kKernelMtpAddEmbedStreamsBf16  = "mtp_add_embed_to_streams_bf16";

// -----------------------------------------------------------------------------
// POD Parameter Structs (must match shaders/common.metal byte-for-byte)
// -----------------------------------------------------------------------------

struct GemvParams {
    uint64_t w_offset;
    uint32_t K;
    uint32_t N;
    uint32_t add_residual;
    uint32_t _pad0;
};
static_assert(sizeof(GemvParams) == 24);

struct GemmParams {
    uint64_t w_offset;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t add_residual;
};
static_assert(sizeof(GemmParams) == 24);

struct RmsNormParams {
    uint64_t w_offset;
    uint32_t M;
    uint32_t D;
    float eps;
    uint32_t unit_offset;  // 0: w, 1: (1 + w)
    uint32_t add_residual; // 0: norm(x), 1: res += x; norm(res)
    uint32_t group_size;   // 0 or D for full-row norm; 2048 for hc_norm/ple.norm_*
};
static_assert(sizeof(RmsNormParams) == 32);

struct RopeParams {
    uint32_t M;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t pos_offset;
    float theta;
    uint32_t interleaved;
    uint32_t use_pos_buf;
};
static_assert(sizeof(RopeParams) == 32);

struct EmbeddingParams {
    uint64_t w_offset;
    uint32_t M;
    uint32_t D;
    uint32_t vocab_size;
    uint32_t _pad0;
};
static_assert(sizeof(EmbeddingParams) == 24);

struct ResidualAddParams {
    uint32_t count;
    uint32_t _pad0;
};
static_assert(sizeof(ResidualAddParams) == 8);

struct SiluMulParams {
    uint32_t M;
    uint32_t inter_dim;
};
static_assert(sizeof(SiluMulParams) == 8);

struct ArgmaxParams {
    uint32_t vocab_size;
    uint32_t row_idx;
    uint32_t num_chunks;
    uint32_t _pad0;
};
static_assert(sizeof(ArgmaxParams) == 16);

struct CastParams {
    uint32_t count;
    uint32_t _pad0;
};
static_assert(sizeof(CastParams) == 8);

// Hyper-Connections & PLE params
struct HcParams {
    uint64_t w_offset;     // byte offset of W_down [256,8192], W_up [8192,256], or W_inject [4,8192]
    uint32_t M;
    uint32_t hc_count;     // 4
    uint32_t hidden_dim;   // 2048
    uint32_t lowrank;      // 256
    float scale;           // 0.25f for W_down/W_inject/combine
    uint32_t _pad0;
};
static_assert(sizeof(HcParams) == 32);

struct PleGateParams {
    uint32_t M;
    uint32_t hc_count;     // 4
    uint32_t hidden_dim;   // 2048
    float inv_sqrt_d;      // 1 / sqrt(2048)
};
static_assert(sizeof(PleGateParams) == 16);

struct PleConvParams {
    uint64_t w_offset;     // byte offset of layers.1.ple.conv1d.weight [8192, 1, 4]
    uint32_t M;
    uint32_t D;            // 8192
    uint32_t ring_pos;     // current slot in [0..8] for decode
    uint32_t save_ckpt;    // 1 during M=2..8 verify to snapshot state into ckpt buffer
};
static_assert(sizeof(PleConvParams) == 24);

// MoE params
struct MoeRouterParams {
    uint64_t w_offset;     // byte offset of gate.weight [256, 2048]
    uint32_t M;
    uint32_t num_experts;  // 256
    uint32_t hidden_dim;   // 2048
    uint32_t top_k;        // 8
};
static_assert(sizeof(MoeRouterParams) == 24);

struct MoeExpertParams {
    uint64_t w_offset;          // gate_up_proj [256, 1024, 2048] or down_proj [256, 2048, 512]
    uint64_t shared_w_offset;   // shared_expert down_proj [2048, 512] (or gate_proj [512, 2048])
    uint64_t shared_up_offset;  // shared_expert up_proj [512, 2048]
    uint64_t shared_gate_offset;// shared_expert_gate [1, 2048]
    uint32_t M;
    uint32_t num_experts;       // 256
    uint32_t top_k;             // 8
    uint32_t hidden_dim;        // 2048
    uint32_t inter_dim;         // 512
    uint32_t _pad0;
};
static_assert(sizeof(MoeExpertParams) == 56);

// Gated DeltaNet params
struct DeltaConvParams {
    uint64_t w_offset;     // conv1d.weight [8192, 1, 4]
    uint32_t M;
    uint32_t conv_dim;     // 8192
    uint32_t ring_pos;     // 0..2
    uint32_t save_ckpt;    // 0 or 1 (saves per-step [3, 8192] snapshots for verify rollback)
};
static_assert(sizeof(DeltaConvParams) == 24);

struct DeltaStateParams {
    uint64_t a_log_offset;   // A_log [32]
    uint64_t dt_bias_offset; // dt_bias [32]
    uint64_t norm_w_offset;  // linear_attn.norm.weight [128]
    uint32_t M;
    uint32_t num_k_heads;    // 16
    uint32_t num_v_heads;    // 32
    uint32_t head_dim;       // 128
    float eps;               // 1e-6
    uint32_t save_ckpt;      // 0 or 1 (verify M=2..8 per-step S snapshots)
    uint32_t chunk_size;     // 64 for prefill
    uint32_t _pad0;
};
static_assert(sizeof(DeltaStateParams) == 56);

// QSA Paged KV & Sparse Attention params
struct QsaPageEntry {
    uint64_t k_addr;         // gpuAddress of K [2048, 2, 256] BF16 (kv_is_fp8==0) or U8 E4M3FN (kv_is_fp8==1)
    uint64_t v_addr;         // gpuAddress of V [2048, 2, 256] BF16 (kv_is_fp8==0) or U8 E4M3FN (kv_is_fp8==1)
    uint64_t k_pool_addr;    // gpuAddress of k_pool [512, 128] BF16 (always BF16)
    uint64_t k_scale_addr;   // gpuAddress of K scales [2048, 2] FP32 (unused when kv_is_fp8==0)
    uint64_t v_scale_addr;   // gpuAddress of V scales [2048, 2] FP32 (unused when kv_is_fp8==0)
    uint64_t _pad0;
};
static_assert(sizeof(QsaPageEntry) == 48);

struct QsaPrepareParams {
    uint64_t q_norm_offset;      // [256]
    uint64_t k_norm_offset;      // [256]
    uint64_t idx_q_norm_offset;  // [128]
    uint64_t idx_k_norm_offset;  // [128]
    uint32_t M;
    uint32_t pos_offset;
    uint32_t page_tokens;        // 2048
    uint32_t block_size;         // 4
    uint32_t num_q_heads;        // 16
    uint32_t num_kv_heads;       // 2
    uint32_t head_dim;           // 256
    uint32_t idx_q_heads;        // 4
    uint32_t idx_head_dim;       // 128
    uint32_t rotary_dim;         // 64
    float rope_theta;            // 1e7
    float eps;                   // 1e-6
    uint32_t kv_is_fp8;          // 0: BF16, 1: FP8 E4M3FN with per-(token, head) FP32 scale
    uint32_t _pad0;
};
static_assert(sizeof(QsaPrepareParams) == 88);

struct QsaIndexerParams {
    uint32_t query_idx;          // 0..M-1
    uint32_t query_pos;          // absolute token position
    uint32_t complete_blocks;    // (query_pos + 1) / 4
    uint32_t page_tokens;        // 2048
    uint32_t block_size;         // 4
    uint32_t idx_q_heads;        // 4
    uint32_t idx_head_dim;       // 128
    float scale;                 // 1 / sqrt(128)
};
static_assert(sizeof(QsaIndexerParams) == 32);

struct QsaRadixParams {
    uint32_t num_blocks;
    uint32_t shift;              // 23, 15, 7, 0
    uint32_t bucket_mask;        // 0xFF (or 0x7F when shift==0)
    uint32_t upper_mask;         // ~((1U << (shift + 8)) - 1U)
    uint32_t target_k;           // 512
    uint32_t _pad0;
};
static_assert(sizeof(QsaRadixParams) == 24);

struct QsaTopKState {
    uint32_t prefix_bits;
    uint32_t remaining_k;
    uint32_t emit_gt_count;
    uint32_t tie_taken;
    uint32_t selected_count;
    uint32_t _pad[3];
    uint32_t hist[256];
};
static_assert(sizeof(QsaTopKState) == 32 + 1024);

struct QsaFlashParams {
    uint32_t query_idx;          // 0..M-1
    uint32_t query_pos;          // absolute position
    uint32_t complete_blocks;    // (query_pos + 1) / 4
    uint32_t page_tokens;        // 2048
    uint32_t block_size;         // 4
    uint32_t num_q_heads;        // 16
    uint32_t num_kv_heads;       // 2
    uint32_t head_dim;           // 256
    uint32_t num_splits;         // 8
    float attn_scale;            // 1 / sqrt(256) = 0.0625f
    uint32_t kv_is_fp8;          // 0: BF16, 1: FP8 E4M3FN
    uint32_t _pad0;
};
static_assert(sizeof(QsaFlashParams) == 48);

struct QsaBatchedIndexerParams {
    uint32_t pos_offset;         // absolute pos of query m=0 in this tile
    uint32_t Mq;                 // number of queries in this tile (e.g. <= 128)
    uint32_t nb_max;             // max complete blocks across tile: (pos_offset + Mq) / block_size
    uint32_t page_tokens;        // 2048
    uint32_t block_size;         // 4
    uint32_t idx_q_heads;        // 4
    uint32_t idx_head_dim;       // 128
    float scale;                 // 1 / sqrt(128)
    uint32_t scores_row_stride;  // >= nb_max
    uint32_t q_idx_offset;       // starting query index into idx_q_ready [M_chunk, 4, 128]
};
static_assert(sizeof(QsaBatchedIndexerParams) == 40);

struct QsaBatchedTopKParams {
    uint32_t pos_offset;         // absolute pos of query m=0 in this tile
    uint32_t Mq;                 // number of queries
    uint32_t block_size;         // 4
    uint32_t target_k;           // 512
    uint32_t scores_row_stride;  // stride in block_scores
    uint32_t _pad0;
};
static_assert(sizeof(QsaBatchedTopKParams) == 24);

struct QsaBatchedFlashParams {
    uint32_t pos_offset;         // absolute pos of query m=0 in this tile
    uint32_t Mq;                 // number of queries
    uint32_t query_base_idx;     // starting query index in q_ready / q_proj_out / attn_out
    uint32_t page_tokens;        // 2048
    uint32_t block_size;         // 4
    uint32_t num_q_heads;        // 16
    uint32_t num_kv_heads;       // 2
    uint32_t head_dim;           // 256
    uint32_t num_splits;         // 8
    uint32_t target_k;           // 512 (row stride in selected_blocks)
    float attn_scale;            // 0.0625f
    uint32_t kv_is_fp8;          // 0: BF16, 1: FP8 E4M3FN
};
static_assert(sizeof(QsaBatchedFlashParams) == 48);

struct MtpCombineParams {
    uint32_t M;
    uint32_t hc_count;           // 4
    uint32_t hidden_dim;         // 2048
    uint32_t _pad0;
};
static_assert(sizeof(MtpCombineParams) == 16);

// -----------------------------------------------------------------------------
// Dispatch Helpers
// -----------------------------------------------------------------------------

inline const char* select_gemv_bf16_kernel(uint64_t w_offset, uint32_t K, bool to_f32 = false) {
    const bool aligned16 = ((w_offset & 15ULL) == 0ULL) && ((K & 7U) == 0U);
    if (to_f32) {
        return aligned16 ? kKernelGemvBf16ToF32Aligned : kKernelGemvBf16ToF32Unaligned;
    }
    return aligned16 ? kKernelGemvBf16Aligned : kKernelGemvBf16Unaligned;
}

inline constexpr uint32_t kGemvThreadsPerTG = 128;
inline constexpr uint32_t kGemvRowsPerTG = 8;

inline uint32_t gemv_threadgroups(uint32_t N) {
    return (N + kGemvRowsPerTG - 1U) / kGemvRowsPerTG;
}

inline constexpr uint32_t kGemmSkinnyMaxM = 8;
inline constexpr uint32_t kGemmSkinnyThreadsPerTG = 64;
inline constexpr uint32_t kGemmSkinnyRowsPerTG = 16;

inline constexpr uint32_t kGemmTileM = 32;
inline constexpr uint32_t kGemmTileN = 32;
inline constexpr uint32_t kGemmTiledThreadsPerTG = 128;

inline constexpr uint32_t kArgmaxThreadsPerTG = 256;
inline constexpr uint32_t kArgmaxMaxChunks = 256;

inline constexpr uint32_t kQsaPageTokens = 2048;
inline constexpr uint32_t kQsaBlockSize = 4;
inline constexpr uint32_t kQsaTopBlocks = 512;
inline constexpr uint32_t kQsaFlashSplits = 8;
inline constexpr uint32_t kDeltaChunkSize = 64;

} // namespace qwen4::kernels
