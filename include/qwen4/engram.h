#pragma once

#include "qwen4/config.h"
#include "qwen4/safetensors.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace qwen4 {

struct EngramShardView {
    const void* data = nullptr; // CPU mmap pointer (MADV_RANDOM)
    TensorDType dtype = TensorDType::BF16;
    int64_t num_rows = 0;       // 1250028
    int64_t row_dim = 0;        // 128
    size_t row_bytes = 0;       // 256 bytes
};

// CPU-side Layer-2 PLE / Engram n-gram table lookup with dedicated async prefetch worker.
// Keeps the 38.15 GiB 128-shard n-gram table strictly in CPU mmap (MADV_RANDOM), writing
// only the fetched 2048-BF16 (4096 bytes/token) embedding rows into a caller-provided
// StorageModeShared MTLBuffer.
class EngramLookup {
public:
    using CompletionFn = void (*)(void* user_ctx);

    EngramLookup() = default;
    ~EngramLookup();

    EngramLookup(const EngramLookup&) = delete;
    EngramLookup& operator=(const EngramLookup&) = delete;

    bool init(const Qwen4Config& cfg, const SafetensorsLoader& loader, bool disable_engram, std::string* err = nullptr);
    void shutdown();

    bool is_enabled() const { return enabled_; }
    const std::vector<EngramShardView>& shards() const { return shards_; }

    // 4096 bytes per token (16 heads * 128 BF16)
    size_t output_stride_bytes() const { return output_stride_bytes_; }
    size_t required_shared_bytes(int32_t max_query_tokens) const {
        return static_cast<size_t>(max_query_tokens) * output_stride_bytes_;
    }

    // Synchronous lookup for `query_count` tokens starting at `query_start_idx` in `token_history`.
    // Writes [query_count, 2048] BF16 into `shared_dst`.
    void lookup_sync(const int32_t* token_history,
                     size_t total_tokens,
                     int32_t query_start_idx,
                     int32_t query_count,
                     void* shared_dst) const;

    // Asynchronous lookup overlapped with GPU Layer 0 (before layers.1.ple.*).
    // Copies the needed token window internally, runs on a persistent background thread,
    // issues a release fence after writing `shared_dst`, and invokes `on_complete(user_ctx)`.
    uint64_t submit_async(const int32_t* token_history,
                          size_t total_tokens,
                          int32_t query_start_idx,
                          int32_t query_count,
                          void* shared_dst,
                          CompletionFn on_complete = nullptr,
                          void* user_ctx = nullptr);

    void wait(uint64_t ticket);

    // Exact global row index calculation for head h in [0, 16) matching docs/architecture_spec.md.
    void compute_head_rows(const int32_t* token_history,
                           size_t total_tokens,
                           int32_t pos,
                           uint64_t out_rows[16]) const;

    const std::array<uint64_t, 3>& multipliers() const { return multipliers_; }
    const std::array<uint64_t, 16>& head_vocab_sizes() const { return vocab_sizes_; }
    const std::array<uint64_t, 16>& head_offsets() const { return offsets_; }

private:
    void worker_loop();

    bool enabled_ = false;
    Qwen4Config cfg_{};
    std::vector<EngramShardView> shards_; // indexed 0..127
    int64_t shard_rows_ = 1250028;
    size_t head_row_bytes_ = 256;         // 128 * sizeof(bf16)
    size_t output_stride_bytes_ = 4096;   // 16 * 256

    std::array<uint64_t, 3> multipliers_ = {
        23703573157769ULL, 20109073645365ULL, 8052911324071ULL
    };
    std::array<uint64_t, 16> vocab_sizes_ = {
        10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
        10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
        10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
        10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
    };
    std::array<uint64_t, 16> offsets_ = {
        0ULL,        10000019ULL,  20000098ULL,  30000201ULL,
        40000322ULL, 50000461ULL,  60000602ULL,  70000771ULL,
        80000960ULL, 90001183ULL,  100001412ULL, 110001659ULL,
        120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL
    };

    // Persistent worker state
    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_req_;
    std::condition_variable cv_done_;
    bool stop_worker_ = false;
    bool has_pending_ = false;

    uint64_t next_ticket_ = 1;
    uint64_t completed_ticket_ = 0;

    uint64_t req_ticket_ = 0;
    std::vector<int32_t> req_window_;
    int32_t req_local_start_ = 0;
    int32_t req_query_count_ = 0;
    void* req_dst_ = nullptr;
    CompletionFn req_cb_ = nullptr;
    void* req_ctx_ = nullptr;
};

} // namespace qwen4
