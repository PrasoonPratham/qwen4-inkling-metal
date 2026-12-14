#include "qwen4/metal_ctx.h"

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdio>
#include <dirent.h>
#include <fstream>
#include <mach/mach_time.h>
#include <sstream>
#include <sys/mman.h>
#include <unordered_set>
#include <utility>

namespace qwen4 {

namespace {

std::string read_text_file(const std::string& path, std::string* err) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs) {
        if (err) {
            *err = "Failed to open shader file: " + path;
        }
        return {};
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

bool preprocess_shader_recursive(
    const std::string& shaders_dir,
    const std::string& file_path,
    std::unordered_set<std::string>& visited,
    std::string& out_src,
    std::string* err
) {
    if (visited.count(file_path)) {
        return true;
    }
    visited.insert(file_path);

    std::string raw = read_text_file(file_path, err);
    if (raw.empty() && err && !err->empty()) {
        return false;
    }

    std::istringstream iss(raw);
    std::string line;
    while (std::getline(iss, line)) {
        // Handle #include "relative.metal"
        std::string trimmed = line;
        size_t first = trimmed.find_first_not_of(" \t");
        if (first != std::string::npos) {
            trimmed = trimmed.substr(first);
        }
        if (trimmed.rfind("#include", 0) == 0) {
            size_t q1 = trimmed.find('"');
            size_t q2 = (q1 != std::string::npos) ? trimmed.find('"', q1 + 1) : std::string::npos;
            if (q1 != std::string::npos && q2 != std::string::npos && q2 > q1 + 1) {
                std::string inc_rel = trimmed.substr(q1 + 1, q2 - q1 - 1);
                std::string inc_path = shaders_dir + "/" + inc_rel;
                if (!preprocess_shader_recursive(shaders_dir, inc_path, visited, out_src, err)) {
                    return false;
                }
                continue;
            }
        }
        out_src.append(line);
        out_src.push_back('\n');
    }
    return true;
}

double mach_ticks_to_ms(uint64_t ticks) {
    static mach_timebase_info_data_t tb = []() {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return info;
    }();
    double ns = static_cast<double>(ticks) * static_cast<double>(tb.numer) / static_cast<double>(tb.denom);
    return ns * 1e-6;
}

} // namespace

// -----------------------------------------------------------------------------
// MetalBuffer
// -----------------------------------------------------------------------------

MetalBuffer::~MetalBuffer() {
    reset();
}

MetalBuffer::MetalBuffer(MetalBuffer&& other) noexcept
    : handle_(other.handle_),
      contents_(other.contents_),
      gpu_address_(other.gpu_address_),
      size_(other.size_) {
    other.handle_ = nullptr;
    other.contents_ = nullptr;
    other.gpu_address_ = 0;
    other.size_ = 0;
}

MetalBuffer& MetalBuffer::operator=(MetalBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        handle_ = other.handle_;
        contents_ = other.contents_;
        gpu_address_ = other.gpu_address_;
        size_ = other.size_;
        other.handle_ = nullptr;
        other.contents_ = nullptr;
        other.gpu_address_ = 0;
        other.size_ = 0;
    }
    return *this;
}

void* MetalBuffer::contents() const {
    return contents_;
}

uint64_t MetalBuffer::gpu_address() const {
    return gpu_address_;
}

void MetalBuffer::reset() {
    if (handle_) {
        CFRelease(handle_);
        handle_ = nullptr;
    }
    contents_ = nullptr;
    gpu_address_ = 0;
    size_ = 0;
}

MetalBuffer MetalBuffer::adopt(id<MTLBuffer> buf, size_t size) {
    MetalBuffer out;
    if (!buf) {
        return out;
    }
    out.handle_ = (void*)CFBridgingRetain(buf);
    out.contents_ = (buf.storageMode == MTLStorageModePrivate) ? nullptr : buf.contents;
    out.gpu_address_ = buf.gpuAddress;
    out.size_ = size;
    return out;
}

// -----------------------------------------------------------------------------
// MetalContext
// -----------------------------------------------------------------------------

MetalContext::~MetalContext() {
    shutdown();
}

bool MetalContext::init(const std::string& shaders_dir, bool verbose, std::string* err) {
    shutdown();

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            if (err) {
                *err = "MTLCreateSystemDefaultDevice() returned nil (no Metal GPU available)";
            }
            return false;
        }

        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            if (err) {
                *err = "Failed to create MTLCommandQueue";
            }
            return false;
        }

        id<MTLSharedEvent> evt = [dev newSharedEvent];
        if (!evt) {
            if (err) {
                *err = "Failed to create MTLSharedEvent";
            }
            return false;
        }
        evt.signaledValue = 0;
        engram_event_counter_ = 0;

        device_ = (void*)CFBridgingRetain(dev);
        queue_ = (void*)CFBridgingRetain(q);
        engram_event_ = (void*)CFBridgingRetain(evt);

        info_.name = dev.name ? std::string([dev.name UTF8String]) : "Unknown Metal GPU";
        info_.recommended_max_working_set_bytes = static_cast<uint64_t>(dev.recommendedMaxWorkingSetSize);
        info_.max_buffer_length = static_cast<uint64_t>(dev.maxBufferLength);
        info_.max_threadgroup_memory_length = static_cast<uint64_t>(dev.maxThreadgroupMemoryLength);
        info_.current_allocated_bytes = static_cast<uint64_t>(dev.currentAllocatedSize);
        info_.has_unified_memory = (dev.hasUnifiedMemory == YES);

        // Discover GPU timestamp counter set if available
        info_.supports_timestamp_counters = false;
        if (@available(macOS 10.15, *)) {
            if ([dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
                for (id<MTLCounterSet> cs in dev.counterSets) {
                    if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                        timestamp_counter_set_ = (void*)CFBridgingRetain(cs);
                        info_.supports_timestamp_counters = true;
                        break;
                    }
                }
            }
        }

        fprintf(stderr,
                "[metal] Device: %s | unified=%s | recommendedMaxWorkingSetSize=%.2f GiB | maxBufferLength=%.2f GiB\n",
                info_.name.c_str(),
                info_.has_unified_memory ? "yes" : "no",
                static_cast<double>(info_.recommended_max_working_set_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(info_.max_buffer_length) / (1024.0 * 1024.0 * 1024.0));

        // Sample CPU/GPU timestamp pair before shader compile to calibrate GPU timestamp ticks
        MTLTimestamp cpu_ts0 = 0, gpu_ts0 = 0;
        if (@available(macOS 10.15, *)) {
            [dev sampleTimestamps:&cpu_ts0 gpuTimestamp:&gpu_ts0];
        }
        uint64_t mach0 = mach_absolute_time();

        if (!shaders_dir.empty()) {
            if (!compile_shaders(shaders_dir, verbose, err)) {
                shutdown();
                return false;
            }
        }

        uint64_t mach1 = mach_absolute_time();
        MTLTimestamp cpu_ts1 = 0, gpu_ts1 = 0;
        if (@available(macOS 10.15, *)) {
            [dev sampleTimestamps:&cpu_ts1 gpuTimestamp:&gpu_ts1];
        }

        if (gpu_ts1 > gpu_ts0) {
            double elapsed_ms = mach_ticks_to_ms(mach1 - mach0);
            if (elapsed_ms > 0.0) {
                gpu_to_ms_scale_ = elapsed_ms / static_cast<double>(gpu_ts1 - gpu_ts0);
            }
        }
        if (gpu_to_ms_scale_ <= 0.0) {
            // Fallback: 1 ns per tick (common when sampleTimestamps returns nanoseconds)
            gpu_to_ms_scale_ = 1e-6;
        }
        gpu_ts_base_ = gpu_ts0;
        cpu_ts_base_ = cpu_ts0;

        initialized_ = true;
        return true;
    }
}

void MetalContext::shutdown() {
    unmap_shards();

    for (auto& kv : pipelines_) {
        if (kv.second) {
            CFRelease(kv.second);
        }
    }
    pipelines_.clear();

    for (void* lib : libraries_) {
        if (lib) {
            CFRelease(lib);
        }
    }
    libraries_.clear();

    if (timestamp_counter_set_) {
        CFRelease(timestamp_counter_set_);
        timestamp_counter_set_ = nullptr;
    }
    if (engram_event_) {
        CFRelease(engram_event_);
        engram_event_ = nullptr;
    }
    if (queue_) {
        CFRelease(queue_);
        queue_ = nullptr;
    }
    if (device_) {
        CFRelease(device_);
        device_ = nullptr;
    }

    initialized_ = false;
}

bool MetalContext::compile_shaders(const std::string& shaders_dir, bool verbose, std::string* err) {
    @autoreleasepool {
        id<MTLDevice> dev = device();
        if (!dev) {
            if (err) {
                *err = "Metal device is not initialized";
            }
            return false;
        }

        DIR* dir = opendir(shaders_dir.c_str());
        if (!dir) {
            if (err) {
                *err = "Cannot open shaders directory: " + shaders_dir;
            }
            return false;
        }

        std::vector<std::string> shader_files;
        struct dirent* ent = nullptr;
        while ((ent = readdir(dir)) != nullptr) {
            std::string fname(ent->d_name);
            if (fname.size() > 6 && fname.compare(fname.size() - 6, 6, ".metal") == 0) {
                if (fname == "common.metal") {
                    continue;
                }
                shader_files.push_back(fname);
            }
        }
        closedir(dir);

        if (shader_files.empty()) {
            if (err) {
                *err = "No .metal shader files found in: " + shaders_dir;
            }
            return false;
        }

        std::sort(shader_files.begin(), shader_files.end());

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_2;
            opts.mathMode = MTLMathModeRelaxed;
        } else if (@available(macOS 14.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_1;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }

        for (const std::string& fname : shader_files) {
            std::string full_path = shaders_dir + "/" + fname;
            std::unordered_set<std::string> visited;
            std::string source;
            if (!preprocess_shader_recursive(shaders_dir, full_path, visited, source, err)) {
                return false;
            }

            NSString* ns_src = [[NSString alloc] initWithBytes:source.data()
                                                        length:source.size()
                                                      encoding:NSUTF8StringEncoding];
            if (!ns_src) {
                if (err) {
                    *err = "Shader source is not valid UTF-8: " + full_path;
                }
                return false;
            }

            NSError* ns_err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:ns_src options:opts error:&ns_err];
            if (!lib) {
                if (err) {
                    std::string msg = ns_err ? std::string([[ns_err localizedDescription] UTF8String]) : "unknown error";
                    *err = "Metal shader compilation failed for " + fname + ": " + msg;
                }
                return false;
            }
            if (verbose && ns_err) {
                fprintf(stderr, "[metal] Warning compiling %s: %s\n",
                        fname.c_str(), [[ns_err localizedDescription] UTF8String]);
            }

            libraries_.push_back((void*)CFBridgingRetain(lib));

            for (NSString* fn_name in lib.functionNames) {
                id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
                if (!fn || fn.functionType != MTLFunctionTypeKernel) {
                    continue;
                }

                NSError* pso_err = nil;
                id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&pso_err];
                if (!pso) {
                    if (err) {
                        std::string msg = pso_err ? std::string([[pso_err localizedDescription] UTF8String]) : "unknown";
                        *err = "Failed to build pipeline for kernel " + std::string([fn_name UTF8String]) + ": " + msg;
                    }
                    return false;
                }

                std::string kname([fn_name UTF8String]);
                auto it = pipelines_.find(kname);
                if (it != pipelines_.end()) {
                    if (it->second) {
                        CFRelease(it->second);
                    }
                    it->second = (void*)CFBridgingRetain(pso);
                } else {
                    pipelines_.emplace(std::move(kname), (void*)CFBridgingRetain(pso));
                }
            }

            if (verbose) {
                fprintf(stderr, "[metal] Compiled %s (%lu kernels)\n",
                        fname.c_str(), static_cast<unsigned long>(lib.functionNames.count));
            }
        }

        if (verbose) {
            fprintf(stderr, "[metal] Total compiled compute pipelines: %zu\n", pipelines_.size());
        }
        return true;
    }
}

bool MetalContext::has_pipeline(const std::string& kernel_name) const {
    return pipelines_.find(kernel_name) != pipelines_.end();
}

bool MetalContext::map_shards(const std::vector<ShardRegion>& shards, bool verbose, std::string* err) {
    static const std::vector<TensorInfo> empty_tensors;
    return map_shards(shards, empty_tensors, verbose, err, true);
}

bool MetalContext::map_shards(const std::vector<ShardRegion>& shards,
                              const std::vector<TensorInfo>& tensors,
                              bool verbose,
                              std::string* err,
                              bool include_mtp) {
    unmap_shards();

    @autoreleasepool {
        id<MTLDevice> dev = device();
        if (!dev) {
            if (err) {
                *err = "Metal device is not initialized";
            }
            return false;
        }

        constexpr uint64_t kPage = 16384;               // Apple Silicon 16 KB VM page
        constexpr uint64_t kMergeGap = 8ULL << 20;      // merge segments separated by < 8 MiB
        auto floor_pg = [](uint64_t v) { return v & ~(kPage - 1ULL); };
        auto ceil_pg = [](uint64_t v) { return (v + kPage - 1ULL) & ~(kPage - 1ULL); };

        // Collect GPU tensor byte intervals per shard.
        std::vector<std::vector<std::pair<uint64_t, uint64_t>>> ivals(shards.size());
        for (const TensorInfo& t : tensors) {
            const bool want = (t.category == TensorCategory::GPU_TRUNK) ||
                              (include_mtp && t.category == TensorCategory::GPU_MTP);
            if (!want || t.shard_idx >= shards.size() || t.nbytes == 0) continue;
            ivals[t.shard_idx].emplace_back(floor_pg(t.byte_offset), ceil_pg(t.byte_offset + t.nbytes));
        }

        shard_segments_.assign(shards.size(), {});
        mapped_gpu_bytes_ = 0;
        size_t seg_count = 0;
        size_t shard_count = 0;
        size_t skipped_engram = 0;

        for (size_t i = 0; i < shards.size(); ++i) {
            const ShardRegion& s = shards[i];
            if (s.is_engram || !s.has_gpu_tensors || !s.is_mapped || !s.base || s.aligned_size == 0) {
                if (s.is_engram || s.has_cpu_engram) ++skipped_engram;
                continue;
            }

            auto& iv = ivals[i];
            if (iv.empty()) {
                if (!tensors.empty()) continue;      // only MTP (excluded) or nothing GPU in this shard
                iv.emplace_back(0ULL, static_cast<uint64_t>(s.aligned_size)); // legacy: whole shard
            }
            std::sort(iv.begin(), iv.end());

            // Merge overlapping / nearby intervals into contiguous zero-copy segments.
            std::vector<std::pair<uint64_t, uint64_t>> merged;
            for (const auto& r : iv) {
                if (!merged.empty() && r.first <= merged.back().second + kMergeGap) {
                    merged.back().second = std::max(merged.back().second, r.second);
                } else {
                    merged.push_back(r);
                }
            }

            for (auto& m : merged) {
                m.second = std::min<uint64_t>(m.second, static_cast<uint64_t>(s.aligned_size));
                const uint64_t len = m.second - m.first;
                if (len == 0) continue;
                if (len > info_.max_buffer_length) {
                    if (err) *err = "Shard segment exceeds Metal maxBufferLength: " + s.path;
                    unmap_shards();
                    return false;
                }
                void* ptr = static_cast<uint8_t*>(s.base) + m.first;
                // Kick off asynchronous readahead so cold page-in overlaps with remaining init.
                madvise(ptr, static_cast<size_t>(len), MADV_WILLNEED);
                id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:ptr
                                                          length:static_cast<NSUInteger>(len)
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];
                if (!buf) {
                    if (err) *err = "newBufferWithBytesNoCopy failed for shard segment: " + s.path;
                    unmap_shards();
                    return false;
                }
                ShardSegment seg;
                seg.start = m.first;
                seg.len = len;
                seg.buf = (void*)CFBridgingRetain(buf);
                shard_segments_[i].push_back(seg);
                mapped_gpu_bytes_ += len;
                ++seg_count;
            }
            ++shard_count;
            if (s.has_cpu_engram) ++skipped_engram;
        }

        if (verbose) {
            fprintf(stderr,
                    "[metal] Zero-copy mapped %zu GPU shard(s) as %zu segment(s) (%.2f GiB, mtp=%s), "
                    "excluded %zu CPU Engram region(s) + all vision bytes\n",
                    shard_count, seg_count,
                    static_cast<double>(mapped_gpu_bytes_) / (1024.0 * 1024.0 * 1024.0),
                    include_mtp ? "yes" : "no",
                    skipped_engram);
        }
        return true;
    }
}

void MetalContext::unmap_shards() {
    for (auto& segs : shard_segments_) {
        for (auto& seg : segs) {
            if (seg.buf) CFRelease(seg.buf);
        }
    }
    shard_segments_.clear();
    mapped_gpu_bytes_ = 0;
}

MetalBuffer MetalContext::alloc_shared(size_t size, const char* label) const {
    @autoreleasepool {
        id<MTLDevice> dev = device();
        if (!dev || size == 0) {
            return {};
        }
        id<MTLBuffer> buf = [dev newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!buf) {
            return {};
        }
        if (label) {
            buf.label = [NSString stringWithUTF8String:label];
        }
        return MetalBuffer::adopt(buf, size);
    }
}

MetalBuffer MetalContext::alloc_private(size_t size, const char* label) const {
    @autoreleasepool {
        id<MTLDevice> dev = device();
        if (!dev || size == 0) {
            return {};
        }
        id<MTLBuffer> buf = [dev newBufferWithLength:size options:MTLResourceStorageModePrivate];
        if (!buf) {
            return {};
        }
        if (label) {
            buf.label = [NSString stringWithUTF8String:label];
        }
        return MetalBuffer::adopt(buf, size);
    }
}

MetalBuffer MetalContext::wrap_nocopy(void* page_aligned_ptr, size_t page_aligned_size, const char* label) const {
    @autoreleasepool {
        id<MTLDevice> dev = device();
        if (!dev || !page_aligned_ptr || page_aligned_size == 0) {
            return {};
        }
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:page_aligned_ptr
                                                  length:page_aligned_size
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
        if (!buf) {
            return {};
        }
        if (label) {
            buf.label = [NSString stringWithUTF8String:label];
        }
        return MetalBuffer::adopt(buf, page_aligned_size);
    }
}

uint64_t MetalContext::next_engram_event_value() {
    return ++engram_event_counter_;
}

void MetalContext::signal_engram_event(uint64_t value) {
    id<MTLSharedEvent> evt = engram_event();
    if (evt) {
        evt.signaledValue = value;
    }
}

uint64_t MetalContext::current_allocated_size() const {
    id<MTLDevice> dev = device();
    return dev ? static_cast<uint64_t>(dev.currentAllocatedSize) : 0;
}

id<MTLComputePipelineState> MetalContext::pipeline(const char* name) const {
    if (!name) {
        return nil;
    }
    auto it = pipelines_.find(name);
    if (it == pipelines_.end() || !it->second) {
        return nil;
    }
    return (__bridge id<MTLComputePipelineState>)it->second;
}

id<MTLComputePipelineState> MetalContext::pipeline(const std::string& name) const {
    auto it = pipelines_.find(name);
    if (it == pipelines_.end() || !it->second) {
        return nil;
    }
    return (__bridge id<MTLComputePipelineState>)it->second;
}

id<MTLBuffer> MetalContext::shard_buffer(uint32_t shard_idx) const {
    if (shard_idx >= shard_segments_.size() || shard_segments_[shard_idx].empty()) {
        return nil;
    }
    const ShardSegment& seg = shard_segments_[shard_idx].front();
    if (seg.start != 0 || !seg.buf) {
        return nil; // legacy absolute-offset access only valid when segment starts at shard base
    }
    return (__bridge id<MTLBuffer>)seg.buf;
}

bool MetalContext::resolve_region(uint32_t shard_idx, uint64_t byte_offset, uint64_t nbytes,
                                  id<MTLBuffer> __strong* out_buf, uint64_t* out_rel_off) const {
    if (shard_idx >= shard_segments_.size()) return false;
    const uint64_t end = byte_offset + nbytes;
    for (const ShardSegment& seg : shard_segments_[shard_idx]) {
        if (byte_offset >= seg.start && end <= seg.start + seg.len && seg.buf) {
            if (out_buf) *out_buf = (__bridge id<MTLBuffer>)seg.buf;
            if (out_rel_off) *out_rel_off = byte_offset - seg.start;
            return true;
        }
    }
    return false;
}

id<MTLCounterSampleBuffer> MetalContext::create_timestamp_sample_buffer(uint32_t sample_count) const {
    if (!timestamp_counter_set_ || sample_count == 0) {
        return nil;
    }
    @autoreleasepool {
        if (@available(macOS 10.15, *)) {
            id<MTLDevice> dev = device();
            id<MTLCounterSet> cs = (__bridge id<MTLCounterSet>)timestamp_counter_set_;
            MTLCounterSampleBufferDescriptor* desc = [[MTLCounterSampleBufferDescriptor alloc] init];
            desc.counterSet = cs;
            desc.sampleCount = sample_count;
            desc.storageMode = MTLStorageModeShared;
            NSError* err = nil;
            id<MTLCounterSampleBuffer> sb = [dev newCounterSampleBufferWithDescriptor:desc error:&err];
            if (!sb) {
                return nil;
            }
            return sb;
        }
        return nil;
    }
}

double MetalContext::resolve_timestamp_ms(id<MTLCounterSampleBuffer> sample_buf, uint32_t start_idx, uint32_t end_idx) const {
    if (!sample_buf || end_idx <= start_idx) {
        return 0.0;
    }
    @autoreleasepool {
        if (@available(macOS 10.15, *)) {
            NSRange range = NSMakeRange(start_idx, end_idx - start_idx + 1);
            NSData* data = [sample_buf resolveCounterRange:range];
            if (!data || data.length < (range.length * sizeof(MTLCounterResultTimestamp))) {
                return 0.0;
            }
            const MTLCounterResultTimestamp* ts = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
            uint64_t t0 = ts[0].timestamp;
            uint64_t t1 = ts[end_idx - start_idx].timestamp;
            if (t1 <= t0 || t0 == MTLCounterErrorValue || t1 == MTLCounterErrorValue) {
                return 0.0;
            }
            return static_cast<double>(t1 - t0) * gpu_to_ms_scale_;
        }
        return 0.0;
    }
}

} // namespace qwen4
