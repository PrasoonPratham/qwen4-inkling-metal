#pragma once

#include "inkling/metal_ctx.h"

#include <cstdint>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace inkling {

enum class KvDType : uint32_t {
    BF16 = 0,
    FP8_E4M3 = 1,
};

// Matches InkKvPageEntry in shaders/attention.metal
struct alignas(8) InkKvPageEntry {
    uint64_t k_addr = 0;
    uint64_t v_addr = 0;
};

// Manages:
//  - Dynamically paged 1M-context KV cache for global layers (up to 1,048,576 tokens)
//  - Power-of-2 ring-buffered KV cache for SWA-1024 layers
//  - Power-of-2 (16-slot) causal sconv (k=4) ring buffers with zero-copy O(1) DSpark rollback
//
// Rollback invariant:
//  Because SWA ring cap (2048 >= 1024 + 8) and sconv ring cap (16 >= 4 + 8) exceed
//  window + max DSpark verify horizon (M <= 8), verifying up to 8 draft tokens and rolling
//  seq_len back to `accepted_len` requires ZERO state checkpoint copies!
class InklingKvCache {
public:
    static constexpr uint32_t kDefaultGlobalPageTokens = 2048;
    static constexpr uint32_t kDefaultSwaRingCap = 2048;
    static constexpr uint32_t kSconvRingCap = 16;

    InklingKvCache() = default;
    ~InklingKvCache() = default;

    InklingKvCache(const InklingKvCache&) = delete;
    InklingKvCache& operator=(const InklingKvCache&) = delete;

    bool init(MetalContext* ctx,
              uint32_t num_logical_layers,
              const std::vector<bool>& is_global_layer,
              uint32_t num_kv_heads,
              uint32_t head_dim,
              uint32_t max_context,
              KvDType kv_dtype,
              bool alloc_sconv_rings,
              uint32_t hidden_dim,
              uint32_t kv_dim,
              uint32_t swa_ring_cap = kDefaultSwaRingCap,
              uint32_t global_page_tokens = kDefaultGlobalPageTokens,
              std::string* err = nullptr);

    void shutdown();
    void reset();

    // Ensures global KV pages and page tables exist for `total_tokens` (<= max_context_).
    bool ensure_capacity(uint32_t total_tokens, std::string* err = nullptr);

    uint32_t seq_len() const { return seq_len_; }
    void set_seq_len(uint32_t new_len) { seq_len_ = new_len; }

    uint32_t num_logical_layers() const { return num_logical_layers_; }
    uint32_t max_context() const { return max_context_; }
    uint32_t swa_ring_cap() const { return swa_ring_cap_; }
    uint32_t global_page_tokens() const { return global_page_tokens_; }
    KvDType kv_dtype() const { return kv_dtype_; }
    bool is_global(uint32_t logical_layer) const;

    uint64_t allocated_bytes() const { return allocated_bytes_; }
    uint32_t allocated_global_pages_per_layer() const { return allocated_pages_; }

#ifdef __OBJC__
    // Global layer page table: InkKvPageEntry[max_pages]
    id<MTLBuffer> global_page_table(uint32_t logical_layer) const;

    // SWA layer contiguous ring buffers: K [swa_ring_cap, num_kv_heads, head_dim], V [...]
    id<MTLBuffer> swa_k_buffer(uint32_t logical_layer) const;
    id<MTLBuffer> swa_v_buffer(uint32_t logical_layer) const;

    // SConv ring buffers: which in {0=attn_sconv, 1=mlp_sconv, 2=k_sconv, 3=v_sconv}
    // Layout: [kSconvRingCap, dim] float32
    id<MTLBuffer> sconv_ring_buffer(uint32_t logical_layer, uint32_t which) const;

    // Declares all currently allocated global KV page buffers as resident for `encoder`.
    void encode_use_global_pages(id<MTLComputeCommandEncoder> encoder) const;
#endif

private:
    struct LayerStorage {
        bool is_global = false;
        // SWA storage
        MetalBuffer swa_k;
        MetalBuffer swa_v;
        // Global paged storage
        std::vector<MetalBuffer> page_k;
        std::vector<MetalBuffer> page_v;
        MetalBuffer page_table; // InkKvPageEntry[max_pages]
        // SConv ring buffers (4 per layer if alloc_sconv_rings)
        MetalBuffer sconv[4];
    };

    MetalContext* ctx_ = nullptr;
    uint32_t num_logical_layers_ = 0;
    uint32_t num_kv_heads_ = 8;
    uint32_t head_dim_ = 128;
    uint32_t max_context_ = 1048576;
    uint32_t swa_ring_cap_ = kDefaultSwaRingCap;
    uint32_t global_page_tokens_ = kDefaultGlobalPageTokens;
    uint32_t max_pages_ = 0;
    uint32_t allocated_pages_ = 0;
    uint32_t seq_len_ = 0;
    KvDType kv_dtype_ = KvDType::BF16;
    bool alloc_sconv_rings_ = false;
    uint32_t hidden_dim_ = 0;
    uint32_t kv_dim_ = 0;
    uint64_t allocated_bytes_ = 0;

    std::vector<LayerStorage> layers_;
    std::vector<void*> flat_global_bufs_; // non-owning id<MTLBuffer> pointers for batch useResources:
};

} // namespace inkling
