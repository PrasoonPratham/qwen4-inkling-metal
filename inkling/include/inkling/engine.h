#pragma once

#include "inkling/config.h"
#include "inkling/dspark.h"
#include "inkling/kv_cache.h"
#include "inkling/loader.h"
#include "inkling/metal_ctx.h"
#include "inkling/tokenizer.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace inkling {

// Native Apple M4 Max Metal 3.2 inference engine for Inkling-2-Mini (48 logical
// looped MoE visits, 1M paged KV cache, SWA-1024 + global attention, sconv,
// AttnRes, MessageControllers) + DSpark Markov speculative decoding.
class InklingEngine {
public:
    InklingEngine();
    ~InklingEngine();

    InklingEngine(const InklingEngine&) = delete;
    InklingEngine& operator=(const InklingEngine&) = delete;

    bool init(const std::string& model_dir,
              const std::string& dspark_gguf_path,
              const RuntimeOptions& opts,
              std::string* err = nullptr);

    void shutdown();
    void reset();

    bool prefill(const std::vector<int32_t>& tokens,
                 GenerationStats& stats,
                 std::string* err = nullptr);

    bool generate(const std::vector<int32_t>& prompt_tokens,
                  int32_t max_new_tokens,
                  const std::function<bool(int32_t)>& on_token,
                  GenerationStats& stats,
                  std::string* err = nullptr);

    // Profiling helper: prefills `prompt`, then times one target forward at each M = 1..8
    // (rolled back after every call) and one DSpark draft step. Prints a table to stdout.
    bool profile_forward(const std::vector<int32_t>& prompt, int32_t iters, std::string* err = nullptr);

    // Profiling helper: times only the MoE expert kernels (gate_up + down + reduce) of all 48
    // visits with synthetic routing for M = 1..8 rows. `variant` selects kernel name suffixes.
    bool profile_moe(int32_t iters, const std::string& variant, std::string* err = nullptr);

    const InklingConfig& config() const { return cfg_; }
    const InklingTokenizer& tokenizer() const { return tokenizer_; }
    void set_options(const RuntimeOptions& opts);
    const RuntimeOptions& options() const { return opts_; }

    int32_t context_len() const { return static_cast<int32_t>(kv_.seq_len()); }
    bool has_dspark() const { return dspark_.is_initialized(); }
    uint64_t kv_memory_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    InklingConfig cfg_{};
    RuntimeOptions opts_{};
    InklingLoader loader_;
    InklingTokenizer tokenizer_;
    MetalContext metal_;
    InklingKvCache kv_;
    DSparkDrafter dspark_;
    DSparkScheduler scheduler_;
    bool initialized_ = false;
};

} // namespace inkling
