#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

namespace inkling {

// Forward declaration from loader.h (to avoid hard coupling before spec finalizes)
struct ShardRegion;
struct TensorInfo;

// =============================================================================
// Metal Kernel Parameter Structs (must match shaders/common.metal byte-for-byte)
// =============================================================================

struct alignas(8) InkGemvParams {
    uint64_t w_offset = 0;
    uint64_t s_offset = 0;
    uint64_t b_offset = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    uint32_t add_residual = 0;
    float    ws2_scalar = 1.0f;
};

struct alignas(8) InkGemmParams {
    uint64_t w_offset = 0;
    uint64_t s_offset = 0;
    uint64_t b_offset = 0;
    uint32_t M = 0;
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t add_residual = 0;
    float    ws2_scalar = 1.0f;
    uint32_t _pad0 = 0;
};

struct alignas(8) InkMoeParams {
    uint64_t gate_w_off = 0;
    uint64_t gate_s_off = 0;
    uint64_t gate_ws2_off = 0;
    uint64_t up_w_off = 0;
    uint64_t up_s_off = 0;
    uint64_t up_ws2_off = 0;
    uint64_t down_w_off = 0;
    uint64_t down_s_off = 0;
    uint64_t down_ws2_off = 0;
    uint32_t hidden_dim = 2304;
    uint32_t inter_dim = 1152;
    uint32_t num_experts = 128;
    uint32_t top_k = 8;
    uint32_t M = 1;
    float    gate_softcap = 4.0f;
    float    up_softcap = 25.0f;
    float    route_scale = 8.0f;
};

struct alignas(8) InkRmsNormParams {
    uint64_t w_offset = 0;
    uint32_t M = 1;
    uint32_t D = 2304;
    float    eps = 1e-6f;
    uint32_t has_weight = 1;
    uint32_t add_residual = 0;
    uint32_t _pad0 = 0;
};

struct alignas(8) InkSconvParams {
    uint64_t w_offset = 0;
    uint32_t M = 1;
    uint32_t D = 2304;
    uint32_t kernel_size = 4;
    uint32_t ring_pos = 0;
    uint32_t ring_cap = 16;
    uint32_t update_state = 1;
};

struct alignas(4) InkRopeParams {
    uint32_t M = 1;
    uint32_t n_heads = 24;
    uint32_t head_dim = 128;
    uint32_t pos_offset = 0;
    float    theta = 1000000.0f;
    uint32_t use_pos_buf = 0;
    uint32_t _pad0 = 0;
    uint32_t _pad1 = 0;
};

struct alignas(4) InkAttnParams {
    uint32_t M = 1;
    uint32_t seq_len_before = 0;
    uint32_t num_q_heads = 24;
    uint32_t num_kv_heads = 8;
    uint32_t head_dim = 128;
    uint32_t d_rel = 16;
    uint32_t rel_extent = 1024;
    uint32_t window_size = 1024;
    uint32_t kv_page_tokens = 2048;
    uint32_t kv_is_fp8 = 0;
    float    scale = 0.0883883476f;
    float    log_n_floor = 8192.0f;
    float    log_alpha = 0.1f;
    float    q_l2_clip = 22.627417f;
    float    rel_l2_clip = 8.0f;
    uint32_t _pad0 = 0;
};

struct alignas(8) InkLoopGateParams {
    uint64_t wq_du_off = 0;
    uint64_t wk_dv_off = 0;
    uint64_t wv_dv_off = 0;
    uint64_t wo_ud_off = 0;
    uint64_t wr_du_off = 0;
    uint32_t M = 1;
    uint32_t D = 2304;
    uint32_t rank = 64;
    uint32_t _pad0 = 0;
};

struct alignas(8) InkAttnResParams {
    uint64_t q_offset = 0;
    uint32_t M = 1;
    uint32_t D = 2304;
    uint32_t n_states = 1;
    uint32_t n_queries = 1;
    float    eps = 1e-6f;
    uint32_t q_stride_elems = 2304;
    uint64_t state_addrs[8] = {};
};

struct alignas(8) InkControllerParams {
    uint64_t forget_w_off = 0;
    uint64_t gain_w_off = 0;
    uint32_t M = 1;
    uint32_t D = 2304;
    uint32_t rank = 64;
    float    eps = 1e-6f;
};

struct alignas(8) InkDynSconvParams {
    uint64_t static_w_off = 0;
    uint32_t M = 1;
    uint32_t D = 1024;
    uint32_t n_kv_heads = 8;
    uint32_t head_dim = 128;
    uint32_t ring_pos = 0;
    uint32_t ring_cap = 16;
    uint32_t update_state = 1;
    uint32_t _pad0 = 0;
};

struct alignas(8) InkKvPrepParams {
    uint64_t q_scale_off = 0;
    uint64_t rel_scale_off = 0;
    uint32_t M = 1;
    uint32_t pos_offset = 0;
    uint32_t num_q_heads = 24;
    uint32_t num_kv_heads = 8;
    uint32_t head_dim = 128;
    uint32_t d_rel = 16;
    uint32_t is_global = 0;
    uint32_t kv_ring_cap = 2048;
    uint32_t kv_is_fp8 = 0;
    float    q_l2_clip = 22.627417f;
    float    rel_l2_clip = 8.0f;
    float    log_n_floor = 8192.0f;
    float    log_alpha = 0.1f;
    float    eps = 1e-6f;
};

struct alignas(4) InkArgmaxParams {
    uint32_t vocab_size = 201024;
    uint32_t row_idx = 0;
    uint32_t num_chunks = 128;
    float    softcap = 30.0f;
};

// dec_attn_res_qkvnorm_1k_f32: per-query RMSNorm weight (BF16 [D]) and [M, D] output address.
struct alignas(8) InkAttnResNormW {
    uint64_t w[4]{};
    uint64_t dst[4]{};
};

// dec_attn_res*_xin_*: the previous visit's MoE tail (slot sum, mlp_sconv, ring push, residual), deferred
// into the next AttnRes (spec section 6.5). aux_out = 0: no second copy of x.
struct alignas(8) InkXinParams {
    uint64_t eo = 0;
    uint64_t ring = 0;
    uint64_t sw = 0;
    uint64_t res_in = 0;
    uint64_t x_out = 0;
    uint64_t aux_out = 0;
    uint32_t ring_pos = 0;
    uint32_t ring_cap = 16;
    uint32_t update_state = 3;
    uint32_t top_k = 8;
    uint32_t D = 2304;
    uint32_t pad = 0;
};

struct alignas(8) InkAttnResBatchParams {
    InkAttnResParams base{};
    uint64_t out_addrs[12]{};
    uint64_t q_c_stride_bytes = 0;
    uint32_t core_len = 12;
    uint32_t _pad0 = 0;
};

struct alignas(8) InkCtrl3Params {
    uint64_t down_addrs[3]{};
    uint64_t forget_addrs[3]{};
    uint64_t gain_addrs[3]{};
    uint64_t x_addrs[3]{};
    uint64_t msg_addrs[3]{};
    uint64_t out_addrs[3]{};
    uint32_t M = 1;
    uint32_t D = 2304;
    uint32_t rank = 64;
    float    eps = 1e-6f;
};

struct alignas(8) InkMlx8ProjItem {
    uint64_t w_addr = 0;
    uint64_t s_addr = 0;
    uint64_t b_addr = 0;
    uint64_t x_addr = 0;
    uint64_t y_addr = 0;
    uint32_t N = 0;
    uint32_t tg_start = 0;
    uint32_t tg_end = 0;
    uint32_t _pad0 = 0;
};

struct alignas(8) InkAttnProjBatchParams {
    InkMlx8ProjItem items[6]{};
    uint32_t M = 1;
    uint32_t K = 2304;
    uint32_t count = 6;
    uint32_t _pad0 = 0;
};

// Batch-invariant multi-row decode (M = 1..8) projection batch (shaders/decode.metal)
struct alignas(8) InkDecProjParams {
    InkMlx8ProjItem items[8]{};
    uint32_t M = 1;
    uint32_t K = 2304;
    uint32_t count = 0;
    uint32_t _pad0 = 0;
};

// Position-only split rule for batch-invariant split-KV decode attention
struct alignas(4) InkDecAttnSplit {
    uint32_t gran_short = 32;
    uint32_t gran_long = 256;
    uint32_t short_len = 1024;
    uint32_t max_splits = 64;
};

struct alignas(8) InkDecAttnFusedParams {
    InkAttnParams   ap{};
    InkDecAttnSplit sr{};
    uint64_t q_scale_off = 0;
    uint64_t rel_scale_off = 0;
    uint64_t rel_off = 0;
    uint64_t k_sw_off = 0;
    uint64_t v_sw_off = 0;
    uint32_t ring_pos = 0;
    uint32_t ring_cap = 16;
    uint32_t is_global = 0;
    uint32_t num_splits = 1;
    float    eps = 1e-6f;
    uint32_t _pad0 = 0;
};
static_assert(sizeof(InkAttnParams) == 64, "InkAttnParams layout");
static_assert(sizeof(InkDecAttnFusedParams) == 144, "InkDecAttnFusedParams layout");
static_assert(sizeof(InkAttnResNormW) == 64, "InkAttnResNormW layout");
static_assert(sizeof(InkXinParams) == 72, "InkXinParams layout");

struct alignas(8) InkDsparkMixParams {
    uint64_t mix_w_off = 0;
    uint64_t norm_w_off = 0;
    uint32_t T = 1;
    uint32_t D = 2304;
    float    eps = 1e-6f;
    uint32_t _pad0 = 0;
};

struct alignas(4) InkDsparkKvStoreParams {
    uint32_t T = 1;
    uint32_t ctx_offset = 0;
    uint32_t num_kv_heads = 8;
    uint32_t head_dim = 128;
    uint32_t is_global = 0;
    uint32_t kv_ring_cap = 2048;
    uint32_t kv_is_fp8 = 0;
    uint32_t _pad0 = 0;
};

struct alignas(4) InkDsparkAttnParams {
    uint32_t B = 8;
    uint32_t ctx_len = 0;
    uint32_t num_q_heads = 24;
    uint32_t num_kv_heads = 8;
    uint32_t head_dim = 128;
    uint32_t window_size = 1025;
    uint32_t kv_page_tokens = 2048;
    uint32_t kv_is_fp8 = 0;
    float    scale = 0.0883883476f;
    uint32_t num_splits = 1;
};

struct alignas(8) InkDsparkMarkovParams {
    uint64_t w1_off = 0;
    uint64_t w2_off = 0;
    uint64_t w2_bias_off = 0;
    uint64_t jbias_off = 0;
    uint32_t unpadded_vocab = 200058;
    uint32_t rank = 256;
    uint32_t hidden_dim = 2304;
    uint32_t slot_idx = 0;
    uint32_t num_chunks = 256;
    uint32_t write_logits = 0;
    float    softcap = 30.0f;
    uint32_t _pad0 = 0;
};

// RAII wrapper for an MTLBuffer that is safe to include from pure C++20 headers
// as well as Objective-C++20 files (under ARC or manual retain).
class MetalBuffer {
public:
    MetalBuffer() = default;
    ~MetalBuffer();

    MetalBuffer(const MetalBuffer&) = delete;
    MetalBuffer& operator=(const MetalBuffer&) = delete;
    MetalBuffer(MetalBuffer&& other) noexcept;
    MetalBuffer& operator=(MetalBuffer&& other) noexcept;

    bool valid() const { return handle_ != nullptr; }
    explicit operator bool() const { return valid(); }

    size_t size() const { return size_; }
    void* contents() const;
    uint64_t gpu_address() const;

    void reset();

#ifdef __OBJC__
    static MetalBuffer adopt(id<MTLBuffer> buf, size_t size);
    id<MTLBuffer> mtl_buffer() const { return (__bridge id<MTLBuffer>)handle_; }
#endif

private:
    void* handle_ = nullptr; // retained CFTypeRef / id<MTLBuffer>
    void* contents_ = nullptr;
    uint64_t gpu_address_ = 0;
    size_t size_ = 0;
};

struct MetalDeviceInfo {
    std::string name;
    uint64_t recommended_max_working_set_bytes = 0;
    uint64_t max_buffer_length = 0;
    uint64_t max_threadgroup_memory_length = 0;
    uint64_t current_allocated_bytes = 0;
    bool has_unified_memory = false;
    bool supports_timestamp_counters = false;
};

// Manages the Apple Silicon Metal 3.2 device, command queue, runtime-compiled
// shader pipelines (MTLLanguageVersion3_2), zero-copy mmap shard buffers,
// and GPU timestamp counters.
class MetalContext {
public:
    MetalContext() = default;
    ~MetalContext();

    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    bool init(const std::string& shaders_dir, bool verbose = false, std::string* err = nullptr);
    void shutdown();

    bool is_initialized() const { return initialized_; }
    const MetalDeviceInfo& device_info() const { return info_; }

    // Compiles all .metal files in shaders_dir via newLibraryWithSource: (MTLLanguageVersion3_2).
    // Recursively resolves #include "..." relative to shaders_dir (excluding common.metal as standalone).
    bool compile_shaders(const std::string& shaders_dir, bool verbose = false, std::string* err = nullptr);
    bool has_pipeline(const std::string& kernel_name) const;

    // Wraps a 16KB page-aligned mmap region zero-copy via newBufferWithBytesNoCopy:.
    // Returns index into internal shard buffer table, or UINT32_MAX on failure.
    uint32_t register_nocopy_region(void* page_aligned_ptr, size_t aligned_size,
                                    const char* label = nullptr, std::string* err = nullptr);
    void clear_registered_regions();

    MetalBuffer alloc_shared(size_t size, const char* label = nullptr) const;
    MetalBuffer alloc_private(size_t size, const char* label = nullptr) const;
    MetalBuffer wrap_nocopy(void* page_aligned_ptr, size_t page_aligned_size, const char* label = nullptr) const;

    uint64_t current_allocated_size() const;

#ifdef __OBJC__
    id<MTLDevice> device() const { return (__bridge id<MTLDevice>)device_; }
    id<MTLCommandQueue> queue() const { return (__bridge id<MTLCommandQueue>)queue_; }
    id<MTLComputePipelineState> pipeline(const char* name) const;
    id<MTLComputePipelineState> pipeline(const std::string& name) const;
    id<MTLBuffer> region_buffer(uint32_t idx) const;
    id<MTLCounterSampleBuffer> create_timestamp_sample_buffer(uint32_t sample_count) const;
    double resolve_timestamp_ms(id<MTLCounterSampleBuffer> sample_buf, uint32_t start_idx, uint32_t end_idx) const;
    // Waits for cb. Default: the calling CPU thread polls cb.status (host-side busy wait; nothing spins
    // on the GPU) -- measured ~0.8-1.0 ms faster GPU time per decode forward on M4 Max than the blocking
    // wait, whose idle CPU lets the SoC drop its performance state. INK_CB_SPIN=0: blocking wait only.
    static void wait_completed(id<MTLCommandBuffer> cb);
#endif

private:
    bool initialized_ = false;
    MetalDeviceInfo info_{};

    void* device_ = nullptr;                // retained id<MTLDevice>
    void* queue_ = nullptr;                 // retained id<MTLCommandQueue>
    void* timestamp_counter_set_ = nullptr; // retained id<MTLCounterSet>

    std::vector<void*> libraries_;                      // retained id<MTLLibrary>
    std::unordered_map<std::string, void*> pipelines_;  // retained id<MTLComputePipelineState>
    std::vector<void*> region_buffers_;                 // retained id<MTLBuffer>

    uint64_t gpu_ts_base_ = 0;
    uint64_t cpu_ts_base_ = 0;
    double gpu_to_ms_scale_ = 0.0;
};

} // namespace inkling
