#include "inkling/metal_ctx.h"

#include <cstdlib>

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdio>
#include <dirent.h>
#include <fstream>
#include <mach/mach_time.h>
#include <sstream>
#include <unordered_set>

namespace inkling {

// Default qualifier for decode last-threadgroup tail reads (INK_DEC_TAILQ overrides).
static constexpr bool kDefaultCoherentTails = false;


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

        device_ = (void*)CFBridgingRetain(dev);
        queue_ = (void*)CFBridgingRetain(q);

        info_.name = dev.name ? std::string([dev.name UTF8String]) : "Unknown Metal GPU";
        info_.recommended_max_working_set_bytes = static_cast<uint64_t>(dev.recommendedMaxWorkingSetSize);
        info_.max_buffer_length = static_cast<uint64_t>(dev.maxBufferLength);
        info_.max_threadgroup_memory_length = static_cast<uint64_t>(dev.maxThreadgroupMemoryLength);
        info_.current_allocated_bytes = static_cast<uint64_t>(dev.currentAllocatedSize);
        info_.has_unified_memory = (dev.hasUnifiedMemory == YES);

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

        if (verbose) {
            fprintf(stderr,
                    "[inkling-metal] Device: %s | unified=%s | recMaxWorkingSet=%.2f GiB | maxBuffer=%.2f GiB\n",
                    info_.name.c_str(),
                    info_.has_unified_memory ? "yes" : "no",
                    static_cast<double>(info_.recommended_max_working_set_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(info_.max_buffer_length) / (1024.0 * 1024.0 * 1024.0));
        }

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
            gpu_to_ms_scale_ = 1e-6;
        }
        gpu_ts_base_ = gpu_ts0;
        cpu_ts_base_ = cpu_ts0;

        initialized_ = true;
        return true;
    }
}

void MetalContext::shutdown() {
    clear_registered_regions();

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
        bool msl32 = false;
        if (@available(macOS 15.0, *)) {
            msl32 = true;
            opts.languageVersion = MTLLanguageVersion3_2;
            opts.mathMode = MTLMathModeRelaxed;
        } else if (@available(macOS 14.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_1;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }

        {
            // decode.metal tail-load qualifier (see DEC_TAIL_COHERENT there). coherent(device) needs MSL 3.2.
            bool coherent_tails = kDefaultCoherentTails;
            if (const char* tq = std::getenv("INK_DEC_TAILQ")) {
                const std::string v(tq);
                if (v == "coherent") coherent_tails = true;
                else if (v == "volatile") coherent_tails = false;
                else std::fprintf(stderr, "[inkling] warning: INK_DEC_TAILQ=%s ignored (use volatile|coherent)\n", tq);
            }
            opts.preprocessorMacros = @{@"DEC_TAIL_COHERENT" : ((coherent_tails && msl32) ? @1 : @0)};
        }

        for (const std::string& fname : shader_files) {
            std::string full_path = shaders_dir + "/" + fname;
            std::unordered_set<std::string> visited;
            std::string src;
            if (!preprocess_shader_recursive(shaders_dir, full_path, visited, src, err)) {
                return false;
            }

            NSString* ns_src = [[NSString alloc] initWithBytes:src.data()
                                                        length:src.size()
                                                      encoding:NSUTF8StringEncoding];
            if (!ns_src) {
                if (err) {
                    *err = "Failed to decode shader UTF-8: " + full_path;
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

            libraries_.push_back((void*)CFBridgingRetain(lib));

            NSArray<NSString*>* fn_names = [lib functionNames];
            for (NSString* fn_name in fn_names) {
                id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
                if (!fn || fn.functionType != MTLFunctionTypeKernel) {
                    continue;
                }
                NSError* pso_err = nil;
                id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&pso_err];
                if (!pso) {
                    if (err) {
                        std::string msg = pso_err ? std::string([[pso_err localizedDescription] UTF8String]) : "unknown";
                        *err = "Failed to build compute pipeline for " + std::string([fn_name UTF8String]) + ": " + msg;
                    }
                    return false;
                }
                std::string kname([fn_name UTF8String]);
                if (pipelines_.count(kname)) {
                    CFRelease(pipelines_[kname]);
                }
                pipelines_[kname] = (void*)CFBridgingRetain(pso);
            }

            if (verbose) {
                fprintf(stderr, "[inkling-metal] Compiled %s (%lu functions)\n",
                        fname.c_str(), static_cast<unsigned long>([fn_names count]));
            }
        }

        if (verbose) {
            fprintf(stderr, "[inkling-metal] Total compute pipelines ready: %zu\n", pipelines_.size());
        }
        return true;
    }
}

bool MetalContext::has_pipeline(const std::string& kernel_name) const {
    return pipelines_.find(kernel_name) != pipelines_.end();
}

uint32_t MetalContext::register_nocopy_region(void* page_aligned_ptr, size_t aligned_size,
                                              const char* label, std::string* err) {
    @autoreleasepool {
        id<MTLDevice> dev = device();
        if (!dev || !page_aligned_ptr || aligned_size == 0) {
            if (err) {
                *err = "Invalid arguments to register_nocopy_region";
            }
            return UINT32_MAX;
        }
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:page_aligned_ptr
                                                  length:aligned_size
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
        if (!buf) {
            if (err) {
                *err = std::string("newBufferWithBytesNoCopy failed for region: ") + (label ? label : "unnamed");
            }
            return UINT32_MAX;
        }
        if (label) {
            buf.label = [NSString stringWithUTF8String:label];
        }
        uint32_t idx = static_cast<uint32_t>(region_buffers_.size());
        region_buffers_.push_back((void*)CFBridgingRetain(buf));
        return idx;
    }
}

void MetalContext::clear_registered_regions() {
    for (void* p : region_buffers_) {
        if (p) {
            CFRelease(p);
        }
    }
    region_buffers_.clear();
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

id<MTLBuffer> MetalContext::region_buffer(uint32_t idx) const {
    if (idx >= region_buffers_.size() || !region_buffers_[idx]) {
        return nil;
    }
    return (__bridge id<MTLBuffer>)region_buffers_[idx];
}

id<MTLCounterSampleBuffer> MetalContext::create_timestamp_sample_buffer(uint32_t sample_count) const {
    if (!timestamp_counter_set_ || sample_count == 0) {
        return nil;
    }
    id<MTLDevice> dev = device();
    if (!dev) {
        return nil;
    }
    MTLCounterSampleBufferDescriptor* desc = [[MTLCounterSampleBufferDescriptor alloc] init];
    desc.counterSet = (__bridge id<MTLCounterSet>)timestamp_counter_set_;
    desc.storageMode = MTLStorageModeShared;
    desc.sampleCount = sample_count;
    NSError* err = nil;
    id<MTLCounterSampleBuffer> sbuf = [dev newCounterSampleBufferWithDescriptor:desc error:&err];
    return sbuf;
}

void MetalContext::wait_completed(id<MTLCommandBuffer> cb) {
    static const bool spin = [] {
        const char* v = std::getenv("INK_CB_SPIN");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (spin) {
        while (cb.status < MTLCommandBufferStatusCompleted) {
#if defined(__aarch64__)
            __builtin_arm_yield();
#endif
        }
    }
    [cb waitUntilCompleted];  // no-op once completed; also covers error statuses
}

double MetalContext::resolve_timestamp_ms(id<MTLCounterSampleBuffer> sample_buf, uint32_t start_idx, uint32_t end_idx) const {
    if (!sample_buf || end_idx <= start_idx) {
        return 0.0;
    }
    NSData* data = [sample_buf resolveCounterRange:NSMakeRange(start_idx, end_idx - start_idx + 1)];
    if (!data || data.length < sizeof(MTLCounterResultTimestamp) * (end_idx - start_idx + 1)) {
        return 0.0;
    }
    const MTLCounterResultTimestamp* ts = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
    uint64_t t0 = ts[0].timestamp;
    uint64_t t1 = ts[end_idx - start_idx].timestamp;
    if (t1 <= t0) {
        return 0.0;
    }
    return static_cast<double>(t1 - t0) * gpu_to_ms_scale_;
}

} // namespace inkling
