#include "inkling/kv_cache.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace inkling {

bool InklingKvCache::init(
    MetalContext* ctx,
    uint32_t num_logical_layers,
    const std::vector<bool>& is_global_layer,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t max_context,
    KvDType kv_dtype,
    bool alloc_sconv_rings,
    uint32_t hidden_dim,
    uint32_t kv_dim,
    uint32_t swa_ring_cap,
    uint32_t global_page_tokens,
    std::string* err
) {
    shutdown();

    if (!ctx || !ctx->is_initialized()) {
        if (err) *err = "MetalContext not initialized for InklingKvCache";
        return false;
    }
    if (is_global_layer.size() != num_logical_layers) {
        if (err) *err = "is_global_layer size mismatch";
        return false;
    }

    ctx_ = ctx;
    num_logical_layers_ = num_logical_layers;
    num_kv_heads_ = num_kv_heads;
    head_dim_ = head_dim;
    max_context_ = std::max<uint32_t>(1, max_context);
    swa_ring_cap_ = swa_ring_cap;
    global_page_tokens_ = global_page_tokens;
    max_pages_ = (max_context_ + global_page_tokens_ - 1) / global_page_tokens_;
    allocated_pages_ = 0;
    seq_len_ = 0;
    kv_dtype_ = kv_dtype;
    alloc_sconv_rings_ = alloc_sconv_rings;
    hidden_dim_ = hidden_dim;
    kv_dim_ = kv_dim;
    allocated_bytes_ = 0;

    const size_t elem_bytes = (kv_dtype_ == KvDType::FP8_E4M3) ? 1 : 2;
    const size_t token_kv_bytes = static_cast<size_t>(num_kv_heads_) * head_dim_ * elem_bytes;
    const size_t swa_buf_bytes = static_cast<size_t>(swa_ring_cap_) * token_kv_bytes;

    layers_.resize(num_logical_layers_);

    for (uint32_t l = 0; l < num_logical_layers_; ++l) {
        LayerStorage& ls = layers_[l];
        ls.is_global = is_global_layer[l];

        if (ls.is_global) {
            ls.page_k.resize(max_pages_);
            ls.page_v.resize(max_pages_);
            size_t pt_bytes = static_cast<size_t>(max_pages_) * sizeof(InkKvPageEntry);
            ls.page_table = ctx_->alloc_shared(pt_bytes, "ink_kv_page_table");
            if (!ls.page_table) {
                if (err) *err = "Failed to allocate KV page table";
                shutdown();
                return false;
            }
            std::memset(ls.page_table.contents(), 0, pt_bytes);
            allocated_bytes_ += pt_bytes;
        } else {
            ls.swa_k = ctx_->alloc_shared(swa_buf_bytes, "ink_swa_k");
            ls.swa_v = ctx_->alloc_shared(swa_buf_bytes, "ink_swa_v");
            if (!ls.swa_k || !ls.swa_v) {
                if (err) *err = "Failed to allocate SWA KV ring buffers";
                shutdown();
                return false;
            }
            allocated_bytes_ += swa_buf_bytes * 2;
        }

        if (alloc_sconv_rings_) {
            const uint32_t dims[4] = {hidden_dim_, hidden_dim_, kv_dim_, kv_dim_};
            for (uint32_t w = 0; w < 4; ++w) {
                size_t rb_bytes = static_cast<size_t>(kSconvRingCap) * dims[w] * sizeof(float);
                ls.sconv[w] = ctx_->alloc_shared(rb_bytes, "ink_sconv_ring");
                if (!ls.sconv[w]) {
                    if (err) *err = "Failed to allocate sconv ring buffer";
                    shutdown();
                    return false;
                }
                std::memset(ls.sconv[w].contents(), 0, rb_bytes);
                allocated_bytes_ += rb_bytes;
            }
        }
    }

    // Pre-allocate page 0 so decode can immediately start without waiting
    if (!ensure_capacity(std::min<uint32_t>(global_page_tokens_, max_context_), err)) {
        shutdown();
        return false;
    }

    return true;
}

void InklingKvCache::shutdown() {
    flat_global_bufs_.clear();
    layers_.clear();
    ctx_ = nullptr;
    allocated_pages_ = 0;
    seq_len_ = 0;
    allocated_bytes_ = 0;
}

void InklingKvCache::reset() {
    seq_len_ = 0;
    if (alloc_sconv_rings_) {
        const uint32_t dims[4] = {hidden_dim_, hidden_dim_, kv_dim_, kv_dim_};
        for (auto& ls : layers_) {
            for (uint32_t w = 0; w < 4; ++w) {
                if (ls.sconv[w].valid()) {
                    std::memset(ls.sconv[w].contents(), 0,
                                static_cast<size_t>(kSconvRingCap) * dims[w] * sizeof(float));
                }
            }
        }
    }
}

bool InklingKvCache::ensure_capacity(uint32_t total_tokens, std::string* err) {
    if (total_tokens > max_context_) {
        if (err) {
            *err = "Requested KV capacity (" + std::to_string(total_tokens) +
                   ") exceeds max_context (" + std::to_string(max_context_) + ")";
        }
        return false;
    }
    uint32_t needed_pages = (total_tokens + global_page_tokens_ - 1) / global_page_tokens_;
    needed_pages = std::min(needed_pages, max_pages_);
    if (needed_pages <= allocated_pages_) {
        return true;
    }

    const size_t elem_bytes = (kv_dtype_ == KvDType::FP8_E4M3) ? 1 : 2;
    const size_t page_bytes = static_cast<size_t>(global_page_tokens_) * num_kv_heads_ * head_dim_ * elem_bytes;

    for (uint32_t p = allocated_pages_; p < needed_pages; ++p) {
        for (uint32_t l = 0; l < num_logical_layers_; ++l) {
            LayerStorage& ls = layers_[l];
            if (!ls.is_global) {
                continue;
            }
            ls.page_k[p] = ctx_->alloc_shared(page_bytes, "ink_global_k_page");
            ls.page_v[p] = ctx_->alloc_shared(page_bytes, "ink_global_v_page");
            if (!ls.page_k[p] || !ls.page_v[p]) {
                if (err) {
                    *err = "Out of memory allocating global KV page " + std::to_string(p) +
                           " (allocated " + std::to_string(allocated_bytes_ / (1024 * 1024)) + " MiB so far)";
                }
                return false;
            }
            InkKvPageEntry* pt = static_cast<InkKvPageEntry*>(ls.page_table.contents());
            pt[p].k_addr = ls.page_k[p].gpu_address();
            pt[p].v_addr = ls.page_v[p].gpu_address();

            flat_global_bufs_.push_back((__bridge void*)ls.page_k[p].mtl_buffer());
            flat_global_bufs_.push_back((__bridge void*)ls.page_v[p].mtl_buffer());

            allocated_bytes_ += page_bytes * 2;
        }
    }

    allocated_pages_ = needed_pages;
    return true;
}

bool InklingKvCache::is_global(uint32_t logical_layer) const {
    return logical_layer < layers_.size() && layers_[logical_layer].is_global;
}

id<MTLBuffer> InklingKvCache::global_page_table(uint32_t logical_layer) const {
    if (logical_layer >= layers_.size() || !layers_[logical_layer].is_global) {
        return nil;
    }
    return layers_[logical_layer].page_table.mtl_buffer();
}

id<MTLBuffer> InklingKvCache::swa_k_buffer(uint32_t logical_layer) const {
    if (logical_layer >= layers_.size() || layers_[logical_layer].is_global) {
        return nil;
    }
    return layers_[logical_layer].swa_k.mtl_buffer();
}

id<MTLBuffer> InklingKvCache::swa_v_buffer(uint32_t logical_layer) const {
    if (logical_layer >= layers_.size() || layers_[logical_layer].is_global) {
        return nil;
    }
    return layers_[logical_layer].swa_v.mtl_buffer();
}

id<MTLBuffer> InklingKvCache::sconv_ring_buffer(uint32_t logical_layer, uint32_t which) const {
    if (logical_layer >= layers_.size() || which >= 4) {
        return nil;
    }
    return layers_[logical_layer].sconv[which].mtl_buffer();
}

void InklingKvCache::encode_use_global_pages(id<MTLComputeCommandEncoder> encoder) const {
    if (flat_global_bufs_.empty() || !encoder) {
        return;
    }
    const id<MTLResource>* res = reinterpret_cast<const id<MTLResource>*>(flat_global_bufs_.data());
    [encoder useResources:res
                    count:static_cast<NSUInteger>(flat_global_bufs_.size())
                    usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
}

} // namespace inkling
