#include "qwen4/kv_cache.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace qwen4 {

namespace {

constexpr size_t align_up(size_t val, size_t align) {
    return (val + align - 1) / align * align;
}

} // namespace

bool KVCache::init(MetalContext* ctx,
                   const Qwen4Config& cfg,
                   int32_t max_context,
                   bool enable_verify_checkpoints,
                   std::string* err,
                   bool kv_fp8) {
    shutdown();

    if (!ctx || !ctx->is_initialized()) {
        if (err) {
            *err = "KVCache::init requires an initialized MetalContext";
        }
        return false;
    }
    if (max_context <= 0) {
        max_context = cfg.max_position_embeddings;
    }

    ctx_ = ctx;
    cfg_ = cfg;
    max_context_ = max_context;
    max_pages_ = (max_context_ + kPageTokens - 1) / kPageTokens;
    trunk_seq_len_ = 0;
    mtp_seq_len_ = 0;
    has_verify_ckpts_ = enable_verify_checkpoints;
    kv_fp8_ = kv_fp8;

    // Build trunk layer -> QSA / DeltaNet slot maps
    layer_to_qsa_.assign(static_cast<size_t>(cfg_.num_hidden_layers), -1);
    layer_to_deltanet_.assign(static_cast<size_t>(cfg_.num_hidden_layers), -1);
    num_trunk_qsa_ = 0;
    num_deltanet_ = 0;

    for (int32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
        if (cfg_.layer_kind(i) == LayerKind::QSA) {
            layer_to_qsa_[static_cast<size_t>(i)] = num_trunk_qsa_++;
        } else {
            layer_to_deltanet_[static_cast<size_t>(i)] = num_deltanet_++;
        }
    }

    const bool has_mtp = (cfg_.num_nextn_predict_layers > 0);
    mtp_qsa_slot_ = has_mtp ? num_trunk_qsa_ : -1;
    const int32_t total_qsa_slots = num_trunk_qsa_ + (has_mtp ? 1 : 0);

    // Per-page sizes for QSA KV (BF16 or FP8 E4M3FN + FP32 per-(token, head) scales) and
    // pooled indexer keys (always BF16 for exact top-512 selection)
    const size_t kv_elem_bytes = kv_fp8_ ? 1ULL : sizeof(uint16_t);
    page_k_bytes_ = static_cast<size_t>(kPageTokens) *
                    static_cast<size_t>(cfg_.num_key_value_heads) *
                    static_cast<size_t>(cfg_.head_dim) * kv_elem_bytes;
    page_v_bytes_ = page_k_bytes_;
    page_scale_bytes_ = kv_fp8_
        ? static_cast<size_t>(kPageTokens) * static_cast<size_t>(cfg_.num_key_value_heads) * sizeof(float)
        : 0;
    page_kpool_bytes_ = static_cast<size_t>(kBlocksPerPage) *
                        static_cast<size_t>(cfg_.qsa_indexer_kv_heads) *
                        static_cast<size_t>(cfg_.qsa_indexer_head_dim) * sizeof(uint16_t);
    raw_idx_ring_bytes_ = static_cast<size_t>(kRawIdxRingSlots) *
                          static_cast<size_t>(cfg_.qsa_indexer_kv_heads) *
                          static_cast<size_t>(cfg_.qsa_indexer_head_dim) * sizeof(uint16_t);

    qsa_layers_.resize(static_cast<size_t>(total_qsa_slots));
    const size_t page_table_bytes = static_cast<size_t>(max_pages_) * sizeof(kernels::QsaPageEntry);
    for (int32_t s = 0; s < total_qsa_slots; ++s) {
        auto& ql = qsa_layers_[static_cast<size_t>(s)];
        ql.page_table = ctx_->alloc_shared(page_table_bytes, "qsa_page_table");
        ql.raw_idx_ring = ctx_->alloc_private(raw_idx_ring_bytes_, "qsa_raw_idx_ring");
        if (!ql.page_table || !ql.raw_idx_ring) {
            if (err) {
                *err = "Failed to allocate QSA page table or raw indexer ring buffer";
            }
            shutdown();
            return false;
        }
        std::memset(ql.page_table.contents(), 0, page_table_bytes);
    }

    // Allocate Gated DeltaNet FP32 recurrent states & BF16 conv1d ring buffers (30 layers)
    if (num_deltanet_ > 0) {
        const size_t conv_dim =
            2ULL * static_cast<size_t>(cfg_.linear_num_key_heads) * static_cast<size_t>(cfg_.linear_key_head_dim) +
            static_cast<size_t>(cfg_.linear_num_value_heads) * static_cast<size_t>(cfg_.linear_value_head_dim);

        delta_S_layer_bytes_ = align_up(
            static_cast<size_t>(cfg_.linear_num_value_heads) *
            static_cast<size_t>(cfg_.linear_key_head_dim) *
            static_cast<size_t>(cfg_.linear_value_head_dim) * sizeof(float),
            256);

        delta_conv_layer_bytes_ = align_up(
            static_cast<size_t>(kDeltaConvHistory) * conv_dim * sizeof(uint16_t),
            256);

        const size_t total_S_bytes = static_cast<size_t>(num_deltanet_) * delta_S_layer_bytes_;
        const size_t total_conv_bytes = static_cast<size_t>(num_deltanet_) * delta_conv_layer_bytes_;

        delta_S_buf_ = ctx_->alloc_private(total_S_bytes, "deltanet_S_active");
        delta_conv_buf_ = ctx_->alloc_private(total_conv_bytes, "deltanet_conv_active");
        if (!delta_S_buf_ || !delta_conv_buf_) {
            if (err) {
                *err = "Failed to allocate Gated DeltaNet active state buffers";
            }
            shutdown();
            return false;
        }

        if (has_verify_ckpts_) {
            delta_S_ckpt_buf_ = ctx_->alloc_private(
                static_cast<size_t>(kMaxVerifyCkptSlots) * total_S_bytes,
                "deltanet_S_ckpt");
            delta_conv_ckpt_buf_ = ctx_->alloc_private(
                static_cast<size_t>(kMaxVerifyCkptSlots) * total_conv_bytes,
                "deltanet_conv_ckpt");
            if (!delta_S_ckpt_buf_ || !delta_conv_ckpt_buf_) {
                if (err) {
                    *err = "Failed to allocate Gated DeltaNet speculative checkpoint buffers";
                }
                shutdown();
                return false;
            }
        }
    }

    // Layer-2 PLE / Engram dilated conv1d history buffer ([9, 8192] BF16)
    ple_conv_bytes_ = align_up(
        static_cast<size_t>(kPleConvHistory) * static_cast<size_t>(cfg_.hc_dim()) * sizeof(uint16_t),
        256);
    ple_conv_buf_ = ctx_->alloc_private(ple_conv_bytes_, "ple_conv_active");
    if (!ple_conv_buf_) {
        if (err) {
            *err = "Failed to allocate PLE conv1d state buffer";
        }
        shutdown();
        return false;
    }

    if (has_verify_ckpts_) {
        ple_conv_ckpt_buf_ = ctx_->alloc_private(
            static_cast<size_t>(kMaxVerifyCkptSlots) * ple_conv_bytes_,
            "ple_conv_ckpt");
        if (!ple_conv_ckpt_buf_) {
            if (err) {
                *err = "Failed to allocate PLE conv1d checkpoint buffer";
            }
            shutdown();
            return false;
        }
    }

    // Allocate initial 1 page (2048 tokens) upfront so short prompts start with zero allocation latency
    if (!ensure_trunk_capacity(1, err)) {
        shutdown();
        return false;
    }
    if (has_mtp && !ensure_mtp_capacity(1, err)) {
        shutdown();
        return false;
    }

    // Zero-initialize recurrent states synchronously once at init
    reset(false);
    return true;
}

void KVCache::shutdown() {
    qsa_layers_.clear();
    layer_to_qsa_.clear();
    layer_to_deltanet_.clear();

    delta_S_buf_.reset();
    delta_conv_buf_.reset();
    ple_conv_buf_.reset();
    delta_S_ckpt_buf_.reset();
    delta_conv_ckpt_buf_.reset();
    ple_conv_ckpt_buf_.reset();

    ctx_ = nullptr;
    trunk_seq_len_ = 0;
    mtp_seq_len_ = 0;
    num_trunk_qsa_ = 0;
    mtp_qsa_slot_ = -1;
    num_deltanet_ = 0;
}

void KVCache::reset(bool free_excess_pages) {
    trunk_seq_len_ = 0;
    mtp_seq_len_ = 0;

    if (free_excess_pages) {
        for (auto& ql : qsa_layers_) {
            if (ql.pages.size() > 1) {
                ql.pages.resize(1);
                ql.flat_mtl_buffers.resize(kv_fp8_ ? 5 : 3);
                auto* entries = static_cast<kernels::QsaPageEntry*>(ql.page_table.contents());
                if (entries && max_pages_ > 1) {
                    std::memset(entries + 1, 0, static_cast<size_t>(max_pages_ - 1) * sizeof(kernels::QsaPageEntry));
                }
            }
        }
    }

    if (ctx_ && ctx_->is_initialized()) {
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx_->queue() commandBuffer];
            if (cmd) {
                encode_zero_recurrent_states(cmd);
                [cmd commit];
                [cmd waitUntilCompleted];
            }
        }
    }
}

bool KVCache::ensure_slot_pages(int32_t qsa_slot, int32_t required_tokens, std::string* err) {
    if (qsa_slot < 0 || static_cast<size_t>(qsa_slot) >= qsa_layers_.size()) {
        if (err) {
            *err = "Invalid QSA layer slot";
        }
        return false;
    }
    if (required_tokens <= 0) {
        return true;
    }
    if (required_tokens > max_context_) {
        if (err) {
            *err = "Requested context length (" + std::to_string(required_tokens) +
                   ") exceeds max_context (" + std::to_string(max_context_) + ")";
        }
        return false;
    }

    const int32_t needed_pages = (required_tokens + kPageTokens - 1) / kPageTokens;
    auto& ql = qsa_layers_[static_cast<size_t>(qsa_slot)];
    auto* entries = static_cast<kernels::QsaPageEntry*>(ql.page_table.contents());

    while (static_cast<int32_t>(ql.pages.size()) < needed_pages) {
        const size_t p_idx = ql.pages.size();
        QsaPage page;
        page.k = ctx_->alloc_shared(page_k_bytes_, "qsa_k_page");
        page.v = ctx_->alloc_shared(page_v_bytes_, "qsa_v_page");
        page.k_pool = ctx_->alloc_shared(page_kpool_bytes_, "qsa_kpool_page");
        if (!page.k || !page.v || !page.k_pool) {
            if (err) {
                *err = "Out of unified memory growing paged QSA KV cache (page " +
                       std::to_string(p_idx) + ", slot " + std::to_string(qsa_slot) + ")";
            }
            return false;
        }
        if (kv_fp8_) {
            page.k_scale = ctx_->alloc_shared(page_scale_bytes_, "qsa_k_scale_page");
            page.v_scale = ctx_->alloc_shared(page_scale_bytes_, "qsa_v_scale_page");
            if (!page.k_scale || !page.v_scale) {
                if (err) *err = "Out of unified memory growing FP8 KV scale pages";
                return false;
            }
        }

        entries[p_idx].k_addr = page.k.gpu_address();
        entries[p_idx].v_addr = page.v.gpu_address();
        entries[p_idx].k_pool_addr = page.k_pool.gpu_address();
        entries[p_idx].k_scale_addr = kv_fp8_ ? page.k_scale.gpu_address() : 0ULL;
        entries[p_idx].v_scale_addr = kv_fp8_ ? page.v_scale.gpu_address() : 0ULL;
        entries[p_idx]._pad0 = 0;

        ql.flat_mtl_buffers.push_back((__bridge void*)page.k.mtl_buffer());
        ql.flat_mtl_buffers.push_back((__bridge void*)page.v.mtl_buffer());
        ql.flat_mtl_buffers.push_back((__bridge void*)page.k_pool.mtl_buffer());
        if (kv_fp8_) {
            ql.flat_mtl_buffers.push_back((__bridge void*)page.k_scale.mtl_buffer());
            ql.flat_mtl_buffers.push_back((__bridge void*)page.v_scale.mtl_buffer());
        }
        ql.pages.push_back(std::move(page));
    }
    return true;
}

bool KVCache::ensure_trunk_capacity(int32_t required_tokens, std::string* err) {
    for (int32_t s = 0; s < num_trunk_qsa_; ++s) {
        if (!ensure_slot_pages(s, required_tokens, err)) {
            return false;
        }
    }
    return true;
}

bool KVCache::ensure_mtp_capacity(int32_t required_tokens, std::string* err) {
    if (mtp_qsa_slot_ < 0) {
        return true;
    }
    return ensure_slot_pages(mtp_qsa_slot_, required_tokens, err);
}

int32_t KVCache::qsa_slot_for_layer(int32_t layer_idx) const {
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= layer_to_qsa_.size()) {
        return -1;
    }
    return layer_to_qsa_[static_cast<size_t>(layer_idx)];
}

int32_t KVCache::deltanet_slot_for_layer(int32_t layer_idx) const {
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= layer_to_deltanet_.size()) {
        return -1;
    }
    return layer_to_deltanet_[static_cast<size_t>(layer_idx)];
}

uint64_t KVCache::allocated_qsa_kv_bytes() const {
    uint64_t total = 0;
    const uint64_t per_page = static_cast<uint64_t>(page_k_bytes_ + page_v_bytes_ + page_kpool_bytes_ +
                                                    2ULL * page_scale_bytes_);
    for (const auto& ql : qsa_layers_) {
        total += static_cast<uint64_t>(ql.pages.size()) * per_page;
        total += static_cast<uint64_t>(ql.page_table.size());
        total += static_cast<uint64_t>(ql.raw_idx_ring.size());
    }
    return total;
}

uint64_t KVCache::allocated_deltanet_bytes() const {
    return static_cast<uint64_t>(delta_S_buf_.size() + delta_conv_buf_.size() +
                                 delta_S_ckpt_buf_.size() + delta_conv_ckpt_buf_.size());
}

uint64_t KVCache::allocated_bytes() const {
    return allocated_qsa_kv_bytes() + allocated_deltanet_bytes() +
           static_cast<uint64_t>(ple_conv_buf_.size() + ple_conv_ckpt_buf_.size());
}

int32_t KVCache::allocated_trunk_pages() const {
    if (num_trunk_qsa_ <= 0 || qsa_layers_.empty()) {
        return 0;
    }
    return static_cast<int32_t>(qsa_layers_[0].pages.size());
}

int32_t KVCache::allocated_mtp_pages() const {
    if (mtp_qsa_slot_ < 0 || static_cast<size_t>(mtp_qsa_slot_) >= qsa_layers_.size()) {
        return 0;
    }
    return static_cast<int32_t>(qsa_layers_[static_cast<size_t>(mtp_qsa_slot_)].pages.size());
}

void KVCache::encode_zero_recurrent_states(id<MTLCommandBuffer> cmd_buf) {
    if (!cmd_buf) {
        return;
    }
    id<MTLBlitCommandEncoder> blit = [cmd_buf blitCommandEncoder];
    if (!blit) {
        return;
    }
    blit.label = @"kv_zero_recurrent_states";

    if (delta_S_buf_) {
        [blit fillBuffer:delta_S_buf_.mtl_buffer() range:NSMakeRange(0, delta_S_buf_.size()) value:0];
    }
    if (delta_conv_buf_) {
        [blit fillBuffer:delta_conv_buf_.mtl_buffer() range:NSMakeRange(0, delta_conv_buf_.size()) value:0];
    }
    if (ple_conv_buf_) {
        [blit fillBuffer:ple_conv_buf_.mtl_buffer() range:NSMakeRange(0, ple_conv_buf_.size()) value:0];
    }
    for (const auto& ql : qsa_layers_) {
        if (ql.raw_idx_ring) {
            [blit fillBuffer:ql.raw_idx_ring.mtl_buffer() range:NSMakeRange(0, ql.raw_idx_ring.size()) value:0];
        }
    }
    [blit endEncoding];
}

void KVCache::encode_rollback_trunk(id<MTLCommandBuffer> cmd_buf, int32_t new_seq_len, int32_t ckpt_slot) {
    trunk_seq_len_ = new_seq_len;
    if (ckpt_slot < 0 || !has_verify_ckpts_ || !cmd_buf) {
        return;
    }
    if (ckpt_slot >= kMaxVerifyCkptSlots) {
        return;
    }

    id<MTLBlitCommandEncoder> blit = [cmd_buf blitCommandEncoder];
    if (!blit) {
        return;
    }
    blit.label = @"kv_rollback_trunk";

    if (delta_S_buf_ && delta_S_ckpt_buf_) {
        for (int32_t dn = 0; dn < num_deltanet_; ++dn) {
            const size_t dst_off = static_cast<size_t>(dn) * delta_S_layer_bytes_;
            const size_t src_off =
                (static_cast<size_t>(dn) * kMaxVerifyCkptSlots + static_cast<size_t>(ckpt_slot)) *
                delta_S_layer_bytes_;
            [blit copyFromBuffer:delta_S_ckpt_buf_.mtl_buffer()
                    sourceOffset:src_off
                        toBuffer:delta_S_buf_.mtl_buffer()
               destinationOffset:dst_off
                            size:delta_S_layer_bytes_];
        }
    }
    if (delta_conv_buf_ && delta_conv_ckpt_buf_) {
        for (int32_t dn = 0; dn < num_deltanet_; ++dn) {
            const size_t dst_off = static_cast<size_t>(dn) * delta_conv_layer_bytes_;
            const size_t src_off =
                (static_cast<size_t>(dn) * kMaxVerifyCkptSlots + static_cast<size_t>(ckpt_slot)) *
                delta_conv_layer_bytes_;
            [blit copyFromBuffer:delta_conv_ckpt_buf_.mtl_buffer()
                    sourceOffset:src_off
                        toBuffer:delta_conv_buf_.mtl_buffer()
               destinationOffset:dst_off
                            size:delta_conv_layer_bytes_];
        }
    }
    if (ple_conv_buf_ && ple_conv_ckpt_buf_) {
        const size_t src_off = static_cast<size_t>(ckpt_slot) * ple_conv_bytes_;
        [blit copyFromBuffer:ple_conv_ckpt_buf_.mtl_buffer()
                sourceOffset:src_off
                    toBuffer:ple_conv_buf_.mtl_buffer()
           destinationOffset:0
                        size:ple_conv_bytes_];
    }

    [blit endEncoding];
}

void KVCache::rollback_mtp(int32_t new_mtp_seq_len) {
    mtp_seq_len_ = new_mtp_seq_len;
}

void KVCache::use_qsa_resources(id<MTLComputeCommandEncoder> encoder,
                                int32_t qsa_slot,
                                MTLResourceUsage usage) const {
    if (!encoder || qsa_slot < 0 || static_cast<size_t>(qsa_slot) >= qsa_layers_.size()) {
        return;
    }
    const auto& bufs = qsa_layers_[static_cast<size_t>(qsa_slot)].flat_mtl_buffers;
    if (bufs.empty()) {
        return;
    }
    [encoder useResources:reinterpret_cast<const __unsafe_unretained id<MTLResource>*>(bufs.data())
                    count:bufs.size()
                   usage:usage];
}

id<MTLBuffer> KVCache::qsa_page_table_buf(int32_t qsa_slot) const {
    if (qsa_slot < 0 || static_cast<size_t>(qsa_slot) >= qsa_layers_.size()) {
        return nil;
    }
    return qsa_layers_[static_cast<size_t>(qsa_slot)].page_table.mtl_buffer();
}

id<MTLBuffer> KVCache::qsa_raw_idx_ring_buf(int32_t qsa_slot) const {
    if (qsa_slot < 0 || static_cast<size_t>(qsa_slot) >= qsa_layers_.size()) {
        return nil;
    }
    return qsa_layers_[static_cast<size_t>(qsa_slot)].raw_idx_ring.mtl_buffer();
}

} // namespace qwen4
