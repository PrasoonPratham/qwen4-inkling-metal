#pragma once

#include "qwen4/safetensors.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

namespace qwen4 {

// RAII wrapper for an MTLBuffer that is safe to include from pure C++20 headers
// as well as Objective-C++20 files under ARC.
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

// Manages the Apple Silicon Metal device, command queue, runtime-compiled shader
// pipelines, zero-copy weight shard buffers, and async Engram shared event.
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

    // Maps non-Engram GPU shards zero-copy via newBufferWithBytesNoCopy:.
    // CPU_ENGRAM-only shards and SKIP_VISION shards are never pinned to GPU memory.
    // Only the 16KB-aligned byte ranges actually covered by GPU_TRUNK (and GPU_MTP if
    // include_mtp) tensors are wrapped, so interleaved vision / Engram / unused MTP bytes
    // inside mixed shards are never made GPU-resident (wired).
    bool map_shards(const std::vector<ShardRegion>& shards,
                    const std::vector<TensorInfo>& tensors,
                    bool verbose = false,
                    std::string* err = nullptr,
                    bool include_mtp = true);
    bool map_shards(const std::vector<ShardRegion>& shards, bool verbose = false, std::string* err = nullptr);
    void unmap_shards();
    uint64_t mapped_gpu_bytes() const { return mapped_gpu_bytes_; }

    MetalBuffer alloc_shared(size_t size, const char* label = nullptr) const;
    MetalBuffer alloc_private(size_t size, const char* label = nullptr) const;
    MetalBuffer wrap_nocopy(void* page_aligned_ptr, size_t page_aligned_size, const char* label = nullptr) const;

    // Shared event used to overlap Layer-2 Engram CPU mmap lookup with GPU Layers 0-1
    // inside a single Metal command buffer.
    uint64_t next_engram_event_value();
    void signal_engram_event(uint64_t value);

    // Queries current Metal allocated footprint.
    uint64_t current_allocated_size() const;

#ifdef __OBJC__
    id<MTLDevice> device() const { return (__bridge id<MTLDevice>)device_; }
    id<MTLCommandQueue> queue() const { return (__bridge id<MTLCommandQueue>)queue_; }
    id<MTLComputePipelineState> pipeline(const char* name) const;
    id<MTLComputePipelineState> pipeline(const std::string& name) const;
    id<MTLBuffer> shard_buffer(uint32_t shard_idx) const; // segment starting at shard offset 0 (legacy)
    // Resolves the zero-copy segment buffer holding [byte_offset, byte_offset + nbytes) of a shard,
    // returning the offset relative to that buffer's base. Returns false if not GPU-mapped.
    bool resolve_region(uint32_t shard_idx, uint64_t byte_offset, uint64_t nbytes,
                        id<MTLBuffer> __strong* out_buf, uint64_t* out_rel_off) const;
    id<MTLSharedEvent> engram_event() const { return (__bridge id<MTLSharedEvent>)engram_event_; }
    id<MTLCounterSampleBuffer> create_timestamp_sample_buffer(uint32_t sample_count) const;
    double resolve_timestamp_ms(id<MTLCounterSampleBuffer> sample_buf, uint32_t start_idx, uint32_t end_idx) const;
#endif

private:
    bool initialized_ = false;
    MetalDeviceInfo info_{};

    void* device_ = nullptr;       // retained id<MTLDevice>
    void* queue_ = nullptr;        // retained id<MTLCommandQueue>
    void* engram_event_ = nullptr; // retained id<MTLSharedEvent>
    void* timestamp_counter_set_ = nullptr; // retained id<MTLCounterSet>

    uint64_t engram_event_counter_ = 0;

    std::vector<void*> libraries_; // retained id<MTLLibrary>
    std::unordered_map<std::string, void*> pipelines_; // retained id<MTLComputePipelineState>
    struct ShardSegment {
        uint64_t start = 0; // 16KB-aligned byte offset inside the shard mapping
        uint64_t len = 0;   // 16KB-multiple length
        void* buf = nullptr; // retained id<MTLBuffer>
    };
    std::vector<std::vector<ShardSegment>> shard_segments_; // per shard, sorted by start
    uint64_t mapped_gpu_bytes_ = 0;

    // Calibration between GPU counter timestamps and host wall clock (nanoseconds)
    uint64_t gpu_ts_base_ = 0;
    uint64_t cpu_ts_base_ = 0;
    double gpu_to_ms_scale_ = 0.0;
};

} // namespace qwen4
