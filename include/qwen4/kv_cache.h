#pragma once

#include "qwen4/config.h"
#include "qwen4/kernels.h"
#include "qwen4/metal_ctx.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace qwen4 {

// Dynamically grown paged KV cache + pooled MQA indexer block cache for all
// 10 trunk QSA layers + 1 MTP QSA layer (up to 1,048,576 tokens), plus fixed
// FP32 recurrent states & conv1d ring buffers for all 30 Gated DeltaNet layers
// and Layer-2 PLE/Engram dilated conv1d state, with fast speculative verify rollback.
class KVCache {
public:
    static constexpr int32_t kPageTokens = static_cast<int32_t>(kernels::kQsaPageTokens); // 2048
    static constexpr int32_t kBlockSize = static_cast<int32_t>(kernels::kQsaBlockSize);   // 4
    static constexpr int32_t kBlocksPerPage = kPageTokens / kBlockSize;                   // 512
    static constexpr int32_t kRawIdxRingSlots = 16;
    static constexpr int32_t kDeltaConvHistory = 3; // kernel_size - 1
    static constexpr int32_t kPleConvHistory = 9;   // (kernel_size - 1) * dilation = 3 * 3
    static constexpr int32_t kMaxVerifyCkptSlots = 7; // up to M=8 verify batch -> 7 intermediate snapshots

    KVCache() = default;
    ~KVCache() = default;

    KVCache(const KVCache&) = delete;
    KVCache& operator=(const KVCache&) = delete;

    bool init(MetalContext* ctx,
              const Qwen4Config& cfg,
              int32_t max_context,
              bool enable_verify_checkpoints,
              std::string* err = nullptr,
              bool kv_fp8 = false);

    void shutdown();

    // Clears sequence lengths and queues a GPU blit fillBuffer:0 on DeltaNet/PLE/ring states.
    // If free_excess_pages is true, releases all QSA KV pages beyond 1 page to reclaim memory.
    void reset(bool free_excess_pages = false);

    // Grow QSA page tables on demand so [0, required_tokens) has backing StorageModeShared pages.
    bool ensure_trunk_capacity(int32_t required_tokens, std::string* err = nullptr);
    bool ensure_mtp_capacity(int32_t required_tokens, std::string* err = nullptr);

    int32_t max_context() const { return max_context_; }
    int32_t max_pages() const { return max_pages_; }
    int32_t trunk_seq_len() const { return trunk_seq_len_; }
    int32_t mtp_seq_len() const { return mtp_seq_len_; }

    void set_trunk_seq_len(int32_t len) { trunk_seq_len_ = len; }
    void advance_trunk(int32_t delta) { trunk_seq_len_ += delta; }
    void set_mtp_seq_len(int32_t len) { mtp_seq_len_ = len; }
    void advance_mtp(int32_t delta) { mtp_seq_len_ += delta; }

    // Layer index mapping (-1 if layer is not of that type)
    int32_t qsa_slot_for_layer(int32_t layer_idx) const;
    int32_t deltanet_slot_for_layer(int32_t layer_idx) const;
    int32_t mtp_qsa_slot() const { return mtp_qsa_slot_; }
    int32_t num_trunk_qsa_layers() const { return num_trunk_qsa_; }
    int32_t num_deltanet_layers() const { return num_deltanet_; }

    // Byte strides inside contiguous DeltaNet/PLE buffers
    size_t delta_S_layer_bytes() const { return delta_S_layer_bytes_; }
    size_t delta_conv_layer_bytes() const { return delta_conv_layer_bytes_; }
    size_t ple_conv_bytes() const { return ple_conv_bytes_; }
    bool has_verify_checkpoints() const { return has_verify_ckpts_; }
    bool kv_is_fp8() const { return kv_fp8_; }

    // Total currently allocated bytes across paged KV, indexer cache, DeltaNet, PLE, and checkpoints.
    uint64_t allocated_bytes() const;
    uint64_t allocated_qsa_kv_bytes() const;
    uint64_t allocated_deltanet_bytes() const;
    int32_t allocated_trunk_pages() const;
    int32_t allocated_mtp_pages() const;

#ifdef __OBJC__
    // Encodes GPU zero-initialization of DeltaNet S, DeltaNet conv, PLE conv, and QSA raw idx rings.
    void encode_zero_recurrent_states(id<MTLCommandBuffer> cmd_buf);

    // Rolls back trunk_seq_len to new_seq_len and, if ckpt_slot >= 0, restores DeltaNet + PLE
    // recurrent/conv states from checkpoint slot `ckpt_slot` (0..kMaxVerifyCkptSlots-1).
    void encode_rollback_trunk(id<MTLCommandBuffer> cmd_buf, int32_t new_seq_len, int32_t ckpt_slot);

    // Rolls back MTP QSA KV length (O(1) since k_idx_raw_ring holds 16 recent positions).
    void rollback_mtp(int32_t new_mtp_seq_len);

    // Registers all currently active page buffers for a QSA slot onto the compute encoder.
    void use_qsa_resources(id<MTLComputeCommandEncoder> encoder, int32_t qsa_slot, MTLResourceUsage usage) const;

    id<MTLBuffer> qsa_page_table_buf(int32_t qsa_slot) const;
    id<MTLBuffer> qsa_raw_idx_ring_buf(int32_t qsa_slot) const;

    id<MTLBuffer> delta_S_buf() const { return delta_S_buf_.mtl_buffer(); }
    id<MTLBuffer> delta_conv_buf() const { return delta_conv_buf_.mtl_buffer(); }
    id<MTLBuffer> delta_S_ckpt_buf() const { return delta_S_ckpt_buf_.mtl_buffer(); }
    id<MTLBuffer> delta_conv_ckpt_buf() const { return delta_conv_ckpt_buf_.mtl_buffer(); }

    id<MTLBuffer> ple_conv_buf() const { return ple_conv_buf_.mtl_buffer(); }
    id<MTLBuffer> ple_conv_ckpt_buf() const { return ple_conv_ckpt_buf_.mtl_buffer(); }
#endif

private:
    struct QsaPage {
        MetalBuffer k;
        MetalBuffer v;
        MetalBuffer k_pool;
        MetalBuffer k_scale; // FP8 only: [page_tokens, kv_heads] FP32
        MetalBuffer v_scale; // FP8 only: [page_tokens, kv_heads] FP32
    };

    struct QsaLayerState {
        MetalBuffer page_table;
        MetalBuffer raw_idx_ring;
        std::vector<QsaPage> pages;
        std::vector<void*> flat_mtl_buffers; // raw __bridge id<MTLBuffer> pointers
    };

    bool ensure_slot_pages(int32_t qsa_slot, int32_t required_tokens, std::string* err);

    MetalContext* ctx_ = nullptr;
    Qwen4Config cfg_{};

    int32_t max_context_ = 0;
    int32_t max_pages_ = 0;
    int32_t trunk_seq_len_ = 0;
    int32_t mtp_seq_len_ = 0;

    int32_t num_trunk_qsa_ = 0;
    int32_t mtp_qsa_slot_ = -1;
    int32_t num_deltanet_ = 0;
    std::vector<int32_t> layer_to_qsa_;
    std::vector<int32_t> layer_to_deltanet_;

    std::vector<QsaLayerState> qsa_layers_;
    size_t page_k_bytes_ = 0;
    size_t page_v_bytes_ = 0;
    size_t page_kpool_bytes_ = 0;
    size_t page_scale_bytes_ = 0;
    size_t raw_idx_ring_bytes_ = 0;
    bool kv_fp8_ = false;

    // DeltaNet recurrent & conv1d buffers (contiguous across all 30 DeltaNet layers)
    size_t delta_S_layer_bytes_ = 0;
    size_t delta_conv_layer_bytes_ = 0;
    MetalBuffer delta_S_buf_;
    MetalBuffer delta_conv_buf_;

    // Layer-2 PLE dilated conv1d buffer
    size_t ple_conv_bytes_ = 0;
    MetalBuffer ple_conv_buf_;

    // Speculative verification intermediate state checkpoints (slots 0..kMaxVerifyCkptSlots-1)
    bool has_verify_ckpts_ = false;
    MetalBuffer delta_S_ckpt_buf_;
    MetalBuffer delta_conv_ckpt_buf_;
    MetalBuffer ple_conv_ckpt_buf_;
};

} // namespace qwen4
