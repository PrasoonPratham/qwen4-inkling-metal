#pragma once

#include "inkling/config.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace inkling {

enum class TensorDType : uint8_t {
    BF16 = 0,
    F16,
    F32,
    F64,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    BOOL,
    Q8_0,
    UNKNOWN
};

enum class TensorQuantMode : uint8_t {
    NONE = 0,
    MLX_AFFINE_8BIT = 1, // group_size=64, bits=8 (weight=U32, scales=BF16, biases=BF16)
    NVFP4 = 2,           // group_size=16, bits=4 (weight=U32, scales=U8 E4M3FN, weight_scale_2=F32)
    MXFP8 = 3,           // group_size=32, bits=8 (weight=U32 E4M3FN, scales=U8 UE8M0, no weight_scale_2)
    GGUF_Q8_0 = 4,       // block_size=32 (half scale + 32x int8 = 34 bytes/block)
};

enum class TensorCategory : uint8_t {
    GPU_TRUNK = 0,
    GPU_DSPARK = 1,
    SKIP_VISION = 2,
};

struct ShardRegion {
    int fd = -1;
    void* base = nullptr;          // 16KB page-aligned mmap base address
    size_t file_size = 0;          // exact file size on disk
    size_t aligned_size = 0;       // file_size rounded up to 16KB (vm_page_size)
    uint64_t data_base_offset = 0; // 8 + header_len (safetensors) or data_start (gguf)
    bool is_mapped = false;
    bool has_gpu_tensors = false;
    std::string path;
};

struct TensorInfo {
    std::string name;
    uint32_t shard_idx = 0;
    uint64_t byte_offset = 0; // relative to shard.base
    uint64_t nbytes = 0;
    TensorDType dtype = TensorDType::UNKNOWN;
    TensorQuantMode quant_mode = TensorQuantMode::NONE;
    uint32_t group_size = 0;
    uint32_t bits = 0;
    std::vector<int64_t> shape;
    TensorCategory category = TensorCategory::GPU_TRUNK;

    int64_t numel() const {
        if (shape.empty()) return 1;
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }

    const void* data_ptr(const ShardRegion& region) const {
        if (!region.is_mapped || !region.base) return nullptr;
        return static_cast<const uint8_t*>(region.base) + byte_offset;
    }

    const void* data_ptr(const std::vector<ShardRegion>& regions) const {
        if (shard_idx >= regions.size()) return nullptr;
        return data_ptr(regions[shard_idx]);
    }
};

struct GgufMetadata {
    uint32_t version = 0;
    uint32_t alignment = 32;
    std::string architecture;
    int32_t block_count = 3;
    int32_t block_size = 8;
    int32_t embedding_length = 2304;
    int32_t feed_forward_length = 9216;
    int32_t head_count = 24;
    int32_t head_count_kv = 8;
    int32_t head_dim = 128;
    int32_t sliding_window = 1025;
    float rms_norm_eps = 1e-6f;
    float rope_freq_base = 1000000.0f;
    float final_logit_softcapping = 30.0f;
    bool sample_from_anchor = false;
    bool has_confidence_head = false;
    bool has_markov_context = true;
    std::vector<bool> sliding_window_pattern;
    std::vector<int32_t> target_layers;
};

const char* dtype_name(TensorDType dt);
const char* quant_mode_name(TensorQuantMode qm);
size_t dtype_size(TensorDType dt);

class InklingLoader {
public:
    InklingLoader() = default;
    ~InklingLoader();

    InklingLoader(const InklingLoader&) = delete;
    InklingLoader& operator=(const InklingLoader&) = delete;
    InklingLoader(InklingLoader&& other) noexcept;
    InklingLoader& operator=(InklingLoader&& other) noexcept;

    // Zero-copy mmap all .safetensors shards in model_dir (skips vision_tower.*).
    bool open_safetensors_dir(const std::string& model_dir, std::string* err = nullptr);

    // Zero-copy mmap the DSpark Q8_0 GGUF file.
    bool open_dspark_gguf(const std::string& gguf_path, std::string* err = nullptr);

    void close();

    const std::vector<ShardRegion>& shards() const { return shards_; }
    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const TensorInfo* find(const std::string& name) const;
    const TensorInfo& require(const std::string& name) const;

    bool has_gguf() const { return gguf_region_.is_mapped; }
    const ShardRegion& gguf_shard() const { return gguf_region_; }
    const GgufMetadata& gguf_meta() const { return gguf_meta_; }
    const std::vector<TensorInfo>& gguf_tensors() const { return gguf_tensors_; }
    const TensorInfo* find_gguf(const std::string& name) const;

    struct Summary {
        size_t num_shards = 0;
        size_t num_mapped_shards = 0;
        size_t num_trunk_tensors = 0;
        size_t num_skipped_vision = 0;
        size_t num_nvfp4 = 0;
        size_t num_mxfp8 = 0;
        size_t num_affine8 = 0;
        uint64_t total_trunk_bytes = 0;
        uint64_t total_skipped_bytes = 0;
        size_t num_gguf_tensors = 0;
        uint64_t total_gguf_bytes = 0;
    };
    Summary summary() const { return summary_; }

private:
    std::vector<ShardRegion> shards_;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string, size_t> index_;

    ShardRegion gguf_region_{};
    GgufMetadata gguf_meta_{};
    std::vector<TensorInfo> gguf_tensors_;
    std::unordered_map<std::string, size_t> gguf_index_;

    Summary summary_{};
};

} // namespace inkling
