#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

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
    UNKNOWN
};

enum class TensorCategory : uint8_t {
    GPU_TRUNK = 0,
    GPU_MTP = 1,
    CPU_ENGRAM = 2,
    SKIP_VISION = 3,
};

struct ShardRegion {
    int fd = -1;
    void* base = nullptr;          // 16KB page-aligned mmap base address
    size_t file_size = 0;          // exact file size on disk
    size_t aligned_size = 0;       // file_size rounded up to 16KB (vm_page_size)
    size_t gpu_aligned_size = 0;   // 16KB-aligned prefix covering all GPU_TRUNK/GPU_MTP tensors (excludes trailing Engram/Vision)
    uint64_t data_base_offset = 0; // 8 + header_len
    bool is_engram = false;        // true if shard holds only CPU_ENGRAM tensors (never pin to GPU)
    bool has_gpu_tensors = false;  // true if shard holds any GPU_TRUNK or GPU_MTP tensor
    bool has_cpu_engram = false;   // true if shard holds any CPU_ENGRAM tensor
    bool is_mapped = false;
    std::string path;
};

struct TensorInfo {
    std::string name;
    uint32_t shard_idx = 0;
    uint64_t byte_offset = 0; // byte offset relative to shard.base (= 8 + header_len + begin_offset)
    uint64_t nbytes = 0;
    TensorDType dtype = TensorDType::UNKNOWN;
    std::vector<int64_t> shape;
    TensorCategory category = TensorCategory::GPU_TRUNK;

    int64_t numel() const {
        if (shape.empty()) {
            return 1;
        }
        int64_t n = 1;
        for (int64_t d : shape) {
            n *= d;
        }
        return n;
    }

    const void* data_ptr(const std::vector<ShardRegion>& shards) const {
        if (shard_idx >= shards.size() || !shards[shard_idx].is_mapped || !shards[shard_idx].base) {
            return nullptr;
        }
        return static_cast<const uint8_t*>(shards[shard_idx].base) + byte_offset;
    }
};

const char* dtype_name(TensorDType dt);
size_t dtype_size(TensorDType dt);
const char* category_name(TensorCategory cat);

class SafetensorsLoader {
public:
    SafetensorsLoader() = default;
    ~SafetensorsLoader();

    SafetensorsLoader(const SafetensorsLoader&) = delete;
    SafetensorsLoader& operator=(const SafetensorsLoader&) = delete;
    SafetensorsLoader(SafetensorsLoader&& other) noexcept;
    SafetensorsLoader& operator=(SafetensorsLoader&& other) noexcept;

    // Discovers and mmaps all .safetensors shards in model_dir without copying weights.
    // Non-GPU/vision-only shards are unmapped immediately; CPU_ENGRAM ranges get MADV_RANDOM.
    // Non-Engram GPU shards are mapped with 16KB page-aligned aligned_size for zero-copy Metal binding.
    bool open_dir(const std::string& model_dir, std::string* err = nullptr);
    void close();

    const std::vector<ShardRegion>& shards() const { return shards_; }
    const std::vector<TensorInfo>& tensors() const { return tensors_; }

    const TensorInfo* find(const std::string& name) const;
    const void* tensor_ptr(const TensorInfo& t) const;

    size_t total_file_bytes() const { return total_file_bytes_; }
    size_t total_gpu_trunk_bytes() const { return total_gpu_trunk_bytes_; }
    size_t total_gpu_mtp_bytes() const { return total_gpu_mtp_bytes_; }
    size_t total_engram_bytes() const { return total_engram_bytes_; }
    size_t total_skipped_bytes() const { return total_skipped_bytes_; }

    static TensorCategory classify_tensor(const std::string& name);

private:
    std::vector<ShardRegion> shards_;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string, size_t> name_to_idx_;

    size_t total_file_bytes_ = 0;
    size_t total_gpu_trunk_bytes_ = 0;
    size_t total_gpu_mtp_bytes_ = 0;
    size_t total_engram_bytes_ = 0;
    size_t total_skipped_bytes_ = 0;
};

} // namespace qwen4
