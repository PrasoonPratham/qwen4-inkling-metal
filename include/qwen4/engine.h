#pragma once

#include "qwen4/config.h"
#include "qwen4/tokenizer.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace qwen4 {

// End-to-end Metal inference engine for full-precision BF16 Qwen4-35B-A3B:
// - 40-layer hybrid Gated DeltaNet (30) + QSA Sparse Attention (10) + 256-expert MoE
// - 4-stream Hyper-Connections & asynchronous CPU-overlapped Layer-2 PLE/Engram
// - Dynamically paged 1,048,576-token KV & indexer cache
// - Speculative decoding: DFlash2 + DSpark/DynHorizon, native MTP + DSpark, or Off
class Qwen4Engine {
public:
    using TokenCallback = std::function<bool(int32_t token_id)>;

    Qwen4Engine();
    ~Qwen4Engine();

    Qwen4Engine(const Qwen4Engine&) = delete;
    Qwen4Engine& operator=(const Qwen4Engine&) = delete;

    // Loads config, tokenizer, zero-copy mmap safetensors, CPU Engram tables,
    // runtime Metal shaders, paged KV/DeltaNet state, and optional DFlash2 drafter.
    bool init(const std::string& model_dir,
              const RuntimeOptions& opts,
              std::string* err = nullptr);

    void shutdown();

    // Resets KV cache, DeltaNet/PLE recurrent states, token history, and drafter state.
    void reset(bool free_excess_pages = false);

    // Prefills `tokens` in memory-bounded chunks (default chunk_size=512), advancing
    // KV/DeltaNet/PLE/drafter context and sampling the next token into `last_token()`.
    bool prefill(const std::vector<int32_t>& tokens,
                 GenerationStats* stats = nullptr,
                 std::string* err = nullptr);

    // Appends/prefills `prompt_tokens` (if non-empty) and generates up to `max_new_tokens`
    // tokens using the active speculative mode (DFlash2+DSpark, MTP+DSpark, or raw decode),
    // invoking `on_token(token_id)` as each token is committed (return false to stop early).
    bool generate(const std::vector<int32_t>& prompt_tokens,
                  int32_t max_new_tokens,
                  const TokenCallback& on_token,
                  GenerationStats* stats = nullptr,
                  std::string* err = nullptr);

    // Runs one single-token trunk decode step (used by tests & raw decode mode).
    bool decode_step(int32_t input_token,
                     int32_t* out_next_token,
                     std::string* err = nullptr);

    const Qwen4Config& config() const;
    const BpeTokenizer& tokenizer() const;
    const RuntimeOptions& options() const;
    void set_options(const RuntimeOptions& opts);

    int32_t context_len() const;
    int32_t last_token() const;
    SpecMode active_spec_mode() const;
    uint64_t kv_memory_bytes() const;
    uint64_t gpu_allocated_bytes() const;
    bool has_dflash2() const;
    bool has_mtp() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qwen4
