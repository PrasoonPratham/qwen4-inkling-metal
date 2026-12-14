#include "qwen4/engram.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <sys/mman.h>
#include <unistd.h>

namespace qwen4 {

namespace {

constexpr std::array<uint64_t, 3> kDefaultMultipliers = {
    23703573157769ULL, 20109073645365ULL, 8052911324071ULL
};

constexpr std::array<uint64_t, 16> kDefaultVocabSizes = {
    10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
    10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
    10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
    10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
};

constexpr std::array<uint64_t, 16> kDefaultOffsets = {
    0ULL,        10000019ULL,  20000098ULL,  30000201ULL,
    40000322ULL, 50000461ULL,  60000602ULL,  70000771ULL,
    80000960ULL, 90001183ULL,  100001412ULL, 110001659ULL,
    120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL
};

int parse_shard_index(const std::string& name) {
    const std::string tag = ".ngram_embedding.shard_";
    size_t pos = name.find(tag);
    if (pos == std::string::npos) return -1;
    pos += tag.size();
    char* endp = nullptr;
    long idx = std::strtol(name.c_str() + pos, &endp, 10);
    if (endp == name.c_str() + pos || idx < 0) return -1;
    return static_cast<int>(idx);
}

} // namespace

EngramLookup::~EngramLookup() {
    shutdown();
}

bool EngramLookup::init(const Qwen4Config& cfg,
                        const SafetensorsLoader& loader,
                        bool disable_engram,
                        std::string* err) {
    shutdown();
    cfg_ = cfg;
    shards_.clear();
    multipliers_ = kDefaultMultipliers;
    vocab_sizes_ = kDefaultVocabSizes;
    offsets_ = kDefaultOffsets;
    shard_rows_ = cfg.engram_shard_rows;
    head_row_bytes_ = static_cast<size_t>(cfg.engram_head_dim) * sizeof(uint16_t);
    output_stride_bytes_ = static_cast<size_t>(cfg.engram_num_heads) * head_row_bytes_;

    if (disable_engram || !cfg.has_engram) {
        enabled_ = false;
        return true;
    }

    // Load exact I64 metadata tensors from checkpoint if present
    if (const TensorInfo* tm = loader.find("model.language_model.layers.1.ple.ple_embedding.layer_multipliers")) {
        if (tm->dtype == TensorDType::I64 && tm->nbytes >= 3 * sizeof(int64_t)) {
            if (const void* p = loader.tensor_ptr(*tm)) {
                const int64_t* vals = static_cast<const int64_t*>(p);
                for (int i = 0; i < 3; ++i) multipliers_[i] = static_cast<uint64_t>(vals[i]);
            }
        }
    }
    if (const TensorInfo* tv = loader.find("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes")) {
        if (tv->dtype == TensorDType::I64 && tv->nbytes >= 16 * sizeof(int64_t)) {
            if (const void* p = loader.tensor_ptr(*tv)) {
                const int64_t* vals = static_cast<const int64_t*>(p);
                for (int i = 0; i < 16; ++i) vocab_sizes_[i] = static_cast<uint64_t>(vals[i]);
            }
        }
    }
    if (const TensorInfo* to = loader.find("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets")) {
        if (to->dtype == TensorDType::I64 && to->nbytes >= 16 * sizeof(int64_t)) {
            if (const void* p = loader.tensor_ptr(*to)) {
                const int64_t* vals = static_cast<const int64_t*>(p);
                for (int i = 0; i < 16; ++i) offsets_[i] = static_cast<uint64_t>(vals[i]);
            }
        }
    }

    int max_shard_idx = -1;
    for (const auto& t : loader.tensors()) {
        if (t.category != TensorCategory::CPU_ENGRAM) continue;
        int s_idx = parse_shard_index(t.name);
        if (s_idx < 0) continue;
        max_shard_idx = std::max(max_shard_idx, s_idx);
    }

    if (max_shard_idx < 0) {
        enabled_ = false;
        return true;
    }

    shards_.resize(static_cast<size_t>(max_shard_idx) + 1);
    for (const auto& t : loader.tensors()) {
        if (t.category != TensorCategory::CPU_ENGRAM) continue;
        int s_idx = parse_shard_index(t.name);
        if (s_idx < 0) continue;

        const void* ptr = loader.tensor_ptr(t);
        if (!ptr) {
            if (err) *err = "Engram shard '" + t.name + "' is not mapped";
            return false;
        }
        EngramShardView view;
        view.data = ptr;
        view.dtype = t.dtype;
        view.num_rows = (t.shape.size() >= 1) ? t.shape[0] : 0;
        view.row_dim = (t.shape.size() >= 2) ? t.shape[1] : cfg.engram_head_dim;
        view.row_bytes = static_cast<size_t>(view.row_dim) * dtype_size(view.dtype);
        shards_[static_cast<size_t>(s_idx)] = view;

        if (s_idx == 0 && view.num_rows > 0) {
            shard_rows_ = view.num_rows;
            head_row_bytes_ = view.row_bytes;
            output_stride_bytes_ = static_cast<size_t>(cfg.engram_num_heads) * head_row_bytes_;
        }
    }

    for (size_t i = 0; i < shards_.size(); ++i) {
        if (!shards_[i].data) {
            if (err) *err = "Missing Engram shard_" + std::to_string(i);
            return false;
        }
    }

    enabled_ = true;
    stop_worker_ = false;
    has_pending_ = false;
    next_ticket_ = 1;
    completed_ticket_ = 0;
    req_window_.reserve(64);
    worker_ = std::thread(&EngramLookup::worker_loop, this);
    return true;
}

void EngramLookup::shutdown() {
    if (worker_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_worker_ = true;
        }
        cv_req_.notify_all();
        worker_.join();
    }
    enabled_ = false;
    shards_.clear();
}

void EngramLookup::compute_head_rows(const int32_t* token_history,
                                     size_t total_tokens,
                                     int32_t pos,
                                     uint64_t out_rows[16]) const {
    const int32_t eos_id = cfg_.engram_reset_token_id;
    const int32_t c0_i = (pos >= 0 && static_cast<size_t>(pos) < total_tokens) ? token_history[pos] : eos_id;
    const int32_t c1_i = (pos >= 1 && static_cast<size_t>(pos - 1) < total_tokens && token_history[pos - 1] != eos_id)
                             ? token_history[pos - 1]
                             : eos_id;
    const int32_t c2_i = (pos >= 2 && static_cast<size_t>(pos - 2) < total_tokens &&
                          token_history[pos - 1] != eos_id && token_history[pos - 2] != eos_id)
                             ? token_history[pos - 2]
                             : eos_id;

    const uint64_t c0 = static_cast<uint64_t>(static_cast<uint32_t>(c0_i));
    const uint64_t c1 = static_cast<uint64_t>(static_cast<uint32_t>(c1_i));
    const uint64_t c2 = static_cast<uint64_t>(static_cast<uint32_t>(c2_i));

    const uint64_t mix2 = (c0 * multipliers_[0]) ^ (c1 * multipliers_[1]);
    const uint64_t mix3 = mix2 ^ (c2 * multipliers_[2]);

    for (int h = 0; h < 8; ++h) {
        out_rows[h] = (mix2 % vocab_sizes_[h]) + offsets_[h];
    }
    for (int h = 8; h < 16; ++h) {
        out_rows[h] = (mix3 % vocab_sizes_[h]) + offsets_[h];
    }
}

void EngramLookup::lookup_sync(const int32_t* token_history,
                               size_t total_tokens,
                               int32_t query_start_idx,
                               int32_t query_count,
                               void* shared_dst) const {
    if (!enabled_ || !shared_dst || query_count <= 0) return;

    uint8_t* dst = static_cast<uint8_t*>(shared_dst);
    const uint64_t s_rows = static_cast<uint64_t>(shard_rows_);
    static const size_t kPageSize = static_cast<size_t>(getpagesize());
    static const size_t kPageMask = ~(kPageSize - 1);

    const size_t total_tasks = static_cast<size_t>(query_count) * 16ULL;
    constexpr size_t kWorkers = 8;

    // Fast stack path for decode & verify (M <= 8 -> <= 128 rows)
    if (query_count <= 8) {
        const uint8_t* src_ptrs[8 * 16];
        for (int32_t q = 0; q < query_count; ++q) {
            const int32_t pos = query_start_idx + q;
            uint64_t head_rows[16];
            compute_head_rows(token_history, total_tokens, pos, head_rows);
            for (int h = 0; h < 16; ++h) {
                const uint64_t global_row = head_rows[h];
                const uint64_t s_idx = global_row / s_rows;
                const uint64_t local_row = global_row % s_rows;
                if (s_idx < shards_.size() && local_row < static_cast<uint64_t>(shards_[s_idx].num_rows)) {
                    src_ptrs[q * 16 + h] = static_cast<const uint8_t*>(shards_[s_idx].data) +
                                           static_cast<size_t>(local_row) * head_row_bytes_;
                } else {
                    src_ptrs[q * 16 + h] = nullptr;
                }
            }
        }

        struct SmallBatchCtx {
            const uint8_t** src_ptrs;
            uint8_t* dst;
            size_t total_tasks;
            size_t num_workers;
            size_t output_stride_bytes;
            size_t head_row_bytes;
        } ctx{src_ptrs, dst, total_tasks, std::min(kWorkers, total_tasks), output_stride_bytes_, head_row_bytes_};

        dispatch_queue_t q_global = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        dispatch_apply_f(ctx.num_workers, q_global, &ctx, [](void* raw_ctx, size_t w) {
            auto* c = static_cast<SmallBatchCtx*>(raw_ctx);
            const size_t begin = (c->total_tasks * w) / c->num_workers;
            const size_t end = (c->total_tasks * (w + 1)) / c->num_workers;
            for (size_t t = begin; t < end; ++t) {
                if (c->src_ptrs[t]) {
                    uintptr_t p0 = reinterpret_cast<uintptr_t>(c->src_ptrs[t]) & kPageMask;
                    uintptr_t p1 = (reinterpret_cast<uintptr_t>(c->src_ptrs[t]) + c->head_row_bytes + kPageSize - 1) & kPageMask;
                    madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_WILLNEED);
                }
            }
            for (size_t t = begin; t < end; ++t) {
                const size_t q_idx = t / 16;
                const size_t h_idx = t % 16;
                uint8_t* row_dst = c->dst + q_idx * c->output_stride_bytes + h_idx * c->head_row_bytes;
                if (c->src_ptrs[t]) {
                    std::memcpy(row_dst, c->src_ptrs[t], c->head_row_bytes);
                } else {
                    std::memset(row_dst, 0, c->head_row_bytes);
                }
            }
        });
        return;
    }

    // Parallel chunked path for prefill (M > 8)
    struct LargeBatchCtx {
        const EngramLookup* self;
        const int32_t* token_history;
        size_t total_tokens;
        int32_t query_start_idx;
        int32_t query_count;
        uint8_t* dst;
        size_t num_workers;
    } lctx{this, token_history, total_tokens, query_start_idx, query_count, dst,
           std::min<size_t>(kWorkers, static_cast<size_t>(query_count))};

    dispatch_queue_t q_global = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply_f(lctx.num_workers, q_global, &lctx, [](void* raw_ctx, size_t w) {
        auto* c = static_cast<LargeBatchCtx*>(raw_ctx);
        const EngramLookup* self = c->self;
        const uint64_t s_rows_local = static_cast<uint64_t>(self->shard_rows_);
        const int32_t q_begin = static_cast<int32_t>((static_cast<size_t>(c->query_count) * w) / c->num_workers);
        const int32_t q_end = static_cast<int32_t>((static_cast<size_t>(c->query_count) * (w + 1)) / c->num_workers);
        constexpr int32_t kPrefetchBatch = 8;
        const uint8_t* batch_ptrs[kPrefetchBatch * 16];

        for (int32_t qb = q_begin; qb < q_end; qb += kPrefetchBatch) {
            const int32_t cnt = std::min(kPrefetchBatch, q_end - qb);
            for (int32_t i = 0; i < cnt; ++i) {
                const int32_t pos = c->query_start_idx + qb + i;
                uint64_t head_rows[16];
                self->compute_head_rows(c->token_history, c->total_tokens, pos, head_rows);
                for (int h = 0; h < 16; ++h) {
                    const uint64_t global_row = head_rows[h];
                    const uint64_t s_idx = global_row / s_rows_local;
                    const uint64_t local_row = global_row % s_rows_local;
                    const uint8_t* sp = nullptr;
                    if (s_idx < self->shards_.size() && local_row < static_cast<uint64_t>(self->shards_[s_idx].num_rows)) {
                        sp = static_cast<const uint8_t*>(self->shards_[s_idx].data) +
                             static_cast<size_t>(local_row) * self->head_row_bytes_;
                        uintptr_t p0 = reinterpret_cast<uintptr_t>(sp) & kPageMask;
                        uintptr_t p1 = (reinterpret_cast<uintptr_t>(sp) + self->head_row_bytes_ + kPageSize - 1) & kPageMask;
                        madvise(reinterpret_cast<void*>(p0), p1 - p0, MADV_WILLNEED);
                    }
                    batch_ptrs[i * 16 + h] = sp;
                }
            }
            for (int32_t i = 0; i < cnt; ++i) {
                uint8_t* row_dst = c->dst + static_cast<size_t>(qb + i) * self->output_stride_bytes_;
                for (int h = 0; h < 16; ++h) {
                    const uint8_t* sp = batch_ptrs[i * 16 + h];
                    if (sp) {
                        std::memcpy(row_dst + static_cast<size_t>(h) * self->head_row_bytes_, sp, self->head_row_bytes_);
                    } else {
                        std::memset(row_dst + static_cast<size_t>(h) * self->head_row_bytes_, 0, self->head_row_bytes_);
                    }
                }
            }
        }
    });
}

uint64_t EngramLookup::submit_async(const int32_t* token_history,
                                    size_t total_tokens,
                                    int32_t query_start_idx,
                                    int32_t query_count,
                                    void* shared_dst,
                                    CompletionFn on_complete,
                                    void* user_ctx) {
    if (!enabled_) {
        if (on_complete) on_complete(user_ctx);
        return 0;
    }

    // Preserve up to 2 predecessor tokens so EOS clamping at pos-1 and pos-2 stays exact.
    const int32_t context_pad = 2;
    const int32_t win_start = std::max<int32_t>(0, query_start_idx - context_pad);
    const int32_t win_end = std::min<int32_t>(static_cast<int32_t>(total_tokens),
                                              query_start_idx + query_count);
    const int32_t win_len = std::max<int32_t>(0, win_end - win_start);

    uint64_t ticket = 0;
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return !has_pending_; });

        ticket = next_ticket_++;
        req_ticket_ = ticket;
        req_window_.resize(static_cast<size_t>(win_len));
        if (win_len > 0 && token_history) {
            std::memcpy(req_window_.data(), token_history + win_start, static_cast<size_t>(win_len) * sizeof(int32_t));
        }
        req_local_start_ = query_start_idx - win_start;
        req_query_count_ = query_count;
        req_dst_ = shared_dst;
        req_cb_ = on_complete;
        req_ctx_ = user_ctx;
        has_pending_ = true;
    }
    cv_req_.notify_one();
    return ticket;
}

void EngramLookup::wait(uint64_t ticket) {
    if (!enabled_ || ticket == 0) return;
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return completed_ticket_ >= ticket; });
}

void EngramLookup::worker_loop() {
    while (true) {
        uint64_t ticket = 0;
        std::vector<int32_t> window;
        int32_t local_start = 0;
        int32_t query_count = 0;
        void* dst = nullptr;
        CompletionFn cb = nullptr;
        void* ctx = nullptr;

        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_req_.wait(lk, [&] { return stop_worker_ || has_pending_; });
            if (stop_worker_ && !has_pending_) {
                return;
            }
            ticket = req_ticket_;
            window = req_window_;
            local_start = req_local_start_;
            query_count = req_query_count_;
            dst = req_dst_;
            cb = req_cb_;
            ctx = req_ctx_;
        }

        lookup_sync(window.data(), window.size(), local_start, query_count, dst);
        std::atomic_thread_fence(std::memory_order_release);

        if (cb) {
            cb(ctx);
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            completed_ticket_ = ticket;
            has_pending_ = false;
        }
        cv_done_.notify_all();
    }
}

} // namespace qwen4
