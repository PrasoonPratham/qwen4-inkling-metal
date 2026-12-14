#include "qwen4/safetensors.h"
#include "qwen4/config.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace qwen4 {

namespace {

// Minimal, zero-dependency JSON parser for safetensors headers and config.json.
struct JsonValue {
    enum class Type : uint8_t { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool bool_val = false;
    double num_val = 0.0;
    int64_t int_val = 0;
    bool is_int = false;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::unordered_map<std::string, JsonValue> obj_val;

    const JsonValue* get(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        auto it = obj_val.find(key);
        return (it != obj_val.end()) ? &it->second : nullptr;
    }

    int32_t as_i32(int32_t def = 0) const {
        if (type != Type::Number) return def;
        return is_int ? static_cast<int32_t>(int_val) : static_cast<int32_t>(num_val);
    }

    int64_t as_i64(int64_t def = 0) const {
        if (type != Type::Number) return def;
        return is_int ? int_val : static_cast<int64_t>(num_val);
    }

    uint64_t as_u64(uint64_t def = 0) const {
        if (type != Type::Number) return def;
        return is_int ? static_cast<uint64_t>(int_val) : static_cast<uint64_t>(num_val);
    }

    float as_f32(float def = 0.0f) const {
        if (type != Type::Number) return def;
        return static_cast<float>(num_val);
    }

    bool as_bool(bool def = false) const {
        if (type != Type::Bool) return def;
        return bool_val;
    }

    std::string as_str(const std::string& def = "") const {
        if (type != Type::String) return def;
        return str_val;
    }
};

class JsonParser {
public:
    JsonParser(const char* data, size_t len) : data_(data), len_(len) {}

    bool parse(JsonValue& out, std::string* err) {
        skip_ws();
        if (!parse_value(out, 0, err)) {
            return false;
        }
        skip_ws();
        if (pos_ != len_) {
            set_err(err, "Trailing characters after JSON root");
            return false;
        }
        return true;
    }

private:
    const char* data_;
    size_t len_;
    size_t pos_ = 0;

    void set_err(std::string* err, const std::string& msg) const {
        if (err) {
            *err = msg + " at byte " + std::to_string(pos_);
        }
    }

    void skip_ws() {
        while (pos_ < len_) {
            char c = data_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_value(JsonValue& out, int depth, std::string* err) {
        if (depth > 128) {
            set_err(err, "JSON nesting too deep");
            return false;
        }
        skip_ws();
        if (pos_ >= len_) {
            set_err(err, "Unexpected end of JSON");
            return false;
        }
        char c = data_[pos_];
        if (c == '{') return parse_object(out, depth + 1, err);
        if (c == '[') return parse_array(out, depth + 1, err);
        if (c == '"') {
            out = JsonValue{};
            out.type = JsonValue::Type::String;
            return parse_string(out.str_val, err);
        }
        if (c == 't' || c == 'f') return parse_bool(out, err);
        if (c == 'n') return parse_null(out, err);
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out, err);
        set_err(err, std::string("Unexpected character '") + c + "'");
        return false;
    }

    static void append_utf8(std::string& dst, uint32_t cp) {
        if (cp <= 0x7F) {
            dst.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            dst.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
            dst.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            dst.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
            dst.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            dst.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            dst.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
            dst.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            dst.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            dst.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& val, std::string* err) {
        if (pos_ + 4 > len_) {
            set_err(err, "Incomplete \\u escape");
            return false;
        }
        val = 0;
        for (int i = 0; i < 4; ++i) {
            char c = data_[pos_++];
            val <<= 4;
            if (c >= '0' && c <= '9') val |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') val |= static_cast<uint32_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') val |= static_cast<uint32_t>(10 + c - 'A');
            else {
                set_err(err, "Invalid hex digit in \\u escape");
                return false;
            }
        }
        return true;
    }

    bool parse_string(std::string& out, std::string* err) {
        if (pos_ >= len_ || data_[pos_] != '"') {
            set_err(err, "Expected '\"'");
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < len_) {
            char c = data_[pos_++];
            if (c == '"') {
                return true;
            }
            if (c == '\\') {
                if (pos_ >= len_) {
                    set_err(err, "Unterminated escape sequence");
                    return false;
                }
                char esc = data_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp, err)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 2 <= len_ &&
                            data_[pos_] == '\\' && data_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t low = 0;
                            if (!parse_hex4(low, err)) return false;
                            if (low >= 0xDC00 && low <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        set_err(err, "Invalid escape sequence");
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        set_err(err, "Unterminated string");
        return false;
    }

    bool parse_bool(JsonValue& out, std::string* err) {
        if (pos_ + 4 <= len_ && std::memcmp(data_ + pos_, "true", 4) == 0) {
            pos_ += 4;
            out = JsonValue{};
            out.type = JsonValue::Type::Bool;
            out.bool_val = true;
            return true;
        }
        if (pos_ + 5 <= len_ && std::memcmp(data_ + pos_, "false", 5) == 0) {
            pos_ += 5;
            out = JsonValue{};
            out.type = JsonValue::Type::Bool;
            out.bool_val = false;
            return true;
        }
        set_err(err, "Invalid boolean literal");
        return false;
    }

    bool parse_null(JsonValue& out, std::string* err) {
        if (pos_ + 4 <= len_ && std::memcmp(data_ + pos_, "null", 4) == 0) {
            pos_ += 4;
            out = JsonValue{};
            out.type = JsonValue::Type::Null;
            return true;
        }
        set_err(err, "Invalid null literal");
        return false;
    }

    bool parse_number(JsonValue& out, std::string* err) {
        size_t start = pos_;
        bool is_float = false;
        if (data_[pos_] == '-') ++pos_;
        while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        if (pos_ < len_ && data_[pos_] == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        }
        if (pos_ < len_ && (data_[pos_] == 'e' || data_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < len_ && (data_[pos_] == '+' || data_[pos_] == '-')) ++pos_;
            while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        }
        std::string tmp(data_ + start, pos_ - start);
        out = JsonValue{};
        out.type = JsonValue::Type::Number;
        if (!is_float) {
            char* endp = nullptr;
            errno = 0;
            long long iv = std::strtoll(tmp.c_str(), &endp, 10);
            if (errno == 0 && endp == tmp.c_str() + tmp.size()) {
                out.is_int = true;
                out.int_val = static_cast<int64_t>(iv);
                out.num_val = static_cast<double>(iv);
                return true;
            }
        }
        char* endp = nullptr;
        errno = 0;
        double dv = std::strtod(tmp.c_str(), &endp);
        if (endp != tmp.c_str() + tmp.size()) {
            set_err(err, "Invalid number: " + tmp);
            return false;
        }
        out.is_int = false;
        out.num_val = dv;
        return true;
    }

    bool parse_array(JsonValue& out, int depth, std::string* err) {
        ++pos_; // '['
        out = JsonValue{};
        out.type = JsonValue::Type::Array;
        skip_ws();
        if (pos_ < len_ && data_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            JsonValue elem;
            if (!parse_value(elem, depth, err)) return false;
            out.arr_val.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= len_) {
                set_err(err, "Unterminated array");
                return false;
            }
            if (data_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (data_[pos_] != ',') {
                set_err(err, "Expected ',' or ']' in array");
                return false;
            }
            ++pos_;
        }
    }

    bool parse_object(JsonValue& out, int depth, std::string* err) {
        ++pos_; // '{'
        out = JsonValue{};
        out.type = JsonValue::Type::Object;
        skip_ws();
        if (pos_ < len_ && data_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (pos_ >= len_ || data_[pos_] != ':') {
                set_err(err, "Expected ':' after object key");
                return false;
            }
            ++pos_;
            JsonValue val;
            if (!parse_value(val, depth, err)) return false;
            out.obj_val.emplace(std::move(key), std::move(val));
            skip_ws();
            if (pos_ >= len_) {
                set_err(err, "Unterminated object");
                return false;
            }
            if (data_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (data_[pos_] != ',') {
                set_err(err, "Expected ',' or '}' in object");
                return false;
            }
            ++pos_;
        }
    }
};

TensorDType parse_dtype(const std::string& s) {
    if (s == "BF16") return TensorDType::BF16;
    if (s == "F16") return TensorDType::F16;
    if (s == "F32") return TensorDType::F32;
    if (s == "F64") return TensorDType::F64;
    if (s == "I8") return TensorDType::I8;
    if (s == "U8") return TensorDType::U8;
    if (s == "I16") return TensorDType::I16;
    if (s == "U16") return TensorDType::U16;
    if (s == "I32") return TensorDType::I32;
    if (s == "U32") return TensorDType::U32;
    if (s == "I64") return TensorDType::I64;
    if (s == "U64") return TensorDType::U64;
    if (s == "BOOL") return TensorDType::BOOL;
    return TensorDType::UNKNOWN;
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

} // namespace

const char* dtype_name(TensorDType dt) {
    switch (dt) {
        case TensorDType::BF16: return "BF16";
        case TensorDType::F16: return "F16";
        case TensorDType::F32: return "F32";
        case TensorDType::F64: return "F64";
        case TensorDType::I8: return "I8";
        case TensorDType::U8: return "U8";
        case TensorDType::I16: return "I16";
        case TensorDType::U16: return "U16";
        case TensorDType::I32: return "I32";
        case TensorDType::U32: return "U32";
        case TensorDType::I64: return "I64";
        case TensorDType::U64: return "U64";
        case TensorDType::BOOL: return "BOOL";
        default: return "UNKNOWN";
    }
}

size_t dtype_size(TensorDType dt) {
    switch (dt) {
        case TensorDType::BF16:
        case TensorDType::F16:
        case TensorDType::I16:
        case TensorDType::U16:
            return 2;
        case TensorDType::F32:
        case TensorDType::I32:
        case TensorDType::U32:
            return 4;
        case TensorDType::F64:
        case TensorDType::I64:
        case TensorDType::U64:
            return 8;
        case TensorDType::I8:
        case TensorDType::U8:
        case TensorDType::BOOL:
            return 1;
        default:
            return 0;
    }
}

const char* category_name(TensorCategory cat) {
    switch (cat) {
        case TensorCategory::GPU_TRUNK: return "GPU_TRUNK";
        case TensorCategory::GPU_MTP: return "GPU_MTP";
        case TensorCategory::CPU_ENGRAM: return "CPU_ENGRAM";
        case TensorCategory::SKIP_VISION: return "SKIP_VISION";
        default: return "UNKNOWN";
    }
}

TensorCategory SafetensorsLoader::classify_tensor(const std::string& name) {
    // Exact classification rules from docs/architecture_spec.md
    if (name.rfind("model.visual.", 0) == 0 ||
        name.rfind("visual.", 0) == 0 ||
        name.rfind("vision_tower.", 0) == 0 ||
        name.rfind("vision_model.", 0) == 0) {
        return TensorCategory::SKIP_VISION;
    }
    if (name.rfind("mtp.", 0) == 0 ||
        name.rfind("model.mtp.", 0) == 0) {
        return TensorCategory::GPU_MTP;
    }
    // 128 PLE n-gram table shards (38.15 GiB) stay strictly in CPU mmap (MADV_RANDOM), never GPU VRAM.
    if (name.find(".ngram_embedding.shard_") != std::string::npos) {
        return TensorCategory::CPU_ENGRAM;
    }
    return TensorCategory::GPU_TRUNK;
}

SafetensorsLoader::~SafetensorsLoader() {
    close();
}

SafetensorsLoader::SafetensorsLoader(SafetensorsLoader&& other) noexcept
    : shards_(std::move(other.shards_)),
      tensors_(std::move(other.tensors_)),
      name_to_idx_(std::move(other.name_to_idx_)),
      total_file_bytes_(other.total_file_bytes_),
      total_gpu_trunk_bytes_(other.total_gpu_trunk_bytes_),
      total_gpu_mtp_bytes_(other.total_gpu_mtp_bytes_),
      total_engram_bytes_(other.total_engram_bytes_),
      total_skipped_bytes_(other.total_skipped_bytes_) {
    other.total_file_bytes_ = 0;
    other.total_gpu_trunk_bytes_ = 0;
    other.total_gpu_mtp_bytes_ = 0;
    other.total_engram_bytes_ = 0;
    other.total_skipped_bytes_ = 0;
}

SafetensorsLoader& SafetensorsLoader::operator=(SafetensorsLoader&& other) noexcept {
    if (this != &other) {
        close();
        shards_ = std::move(other.shards_);
        tensors_ = std::move(other.tensors_);
        name_to_idx_ = std::move(other.name_to_idx_);
        total_file_bytes_ = other.total_file_bytes_;
        total_gpu_trunk_bytes_ = other.total_gpu_trunk_bytes_;
        total_gpu_mtp_bytes_ = other.total_gpu_mtp_bytes_;
        total_engram_bytes_ = other.total_engram_bytes_;
        total_skipped_bytes_ = other.total_skipped_bytes_;
        other.total_file_bytes_ = 0;
        other.total_gpu_trunk_bytes_ = 0;
        other.total_gpu_mtp_bytes_ = 0;
        other.total_engram_bytes_ = 0;
        other.total_skipped_bytes_ = 0;
    }
    return *this;
}

void SafetensorsLoader::close() {
    for (auto& shard : shards_) {
        if (shard.is_mapped && shard.base && shard.base != MAP_FAILED) {
            munmap(shard.base, shard.aligned_size);
        }
        shard.base = nullptr;
        shard.is_mapped = false;
        if (shard.fd >= 0) {
            ::close(shard.fd);
            shard.fd = -1;
        }
    }
    shards_.clear();
    tensors_.clear();
    name_to_idx_.clear();
    total_file_bytes_ = 0;
    total_gpu_trunk_bytes_ = 0;
    total_gpu_mtp_bytes_ = 0;
    total_engram_bytes_ = 0;
    total_skipped_bytes_ = 0;
}

bool SafetensorsLoader::open_dir(const std::string& model_dir, std::string* err) {
    close();

    DIR* dir = opendir(model_dir.c_str());
    if (!dir) {
        if (err) *err = "Failed to open model directory '" + model_dir + "': " + std::strerror(errno);
        return false;
    }

    std::vector<std::string> shard_paths;
    struct dirent* ent = nullptr;
    while ((ent = readdir(dir)) != nullptr) {
        std::string fname(ent->d_name);
        if (ends_with(fname, ".safetensors")) {
            shard_paths.push_back(model_dir + "/" + fname);
        }
    }
    closedir(dir);

    if (shard_paths.empty()) {
        if (err) *err = "No .safetensors files found in '" + model_dir + "'";
        return false;
    }
    std::sort(shard_paths.begin(), shard_paths.end());

    const size_t page_size = static_cast<size_t>(getpagesize());

    for (uint32_t s_idx = 0; s_idx < static_cast<uint32_t>(shard_paths.size()); ++s_idx) {
        const std::string& path = shard_paths[s_idx];
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (err) *err = "Failed to open '" + path + "': " + std::strerror(errno);
            close();
            return false;
        }

        struct stat st {};
        if (fstat(fd, &st) != 0) {
            if (err) *err = "fstat failed for '" + path + "': " + std::strerror(errno);
            ::close(fd);
            close();
            return false;
        }

        const size_t file_size = static_cast<size_t>(st.st_size);
        if (file_size < 8) {
            if (err) *err = "Corrupt safetensors shard (size < 8): " + path;
            ::close(fd);
            close();
            return false;
        }

        const size_t aligned_size = ((file_size + page_size - 1) / page_size) * page_size;
        void* base = mmap(nullptr, aligned_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) {
            if (err) *err = "mmap failed for '" + path + "': " + std::strerror(errno);
            ::close(fd);
            close();
            return false;
        }

        uint64_t header_len = 0;
        std::memcpy(&header_len, base, sizeof(uint64_t));
        if (header_len == 0 || 8ULL + header_len > file_size) {
            if (err) *err = "Invalid safetensors header_len in '" + path + "'";
            munmap(base, aligned_size);
            ::close(fd);
            close();
            return false;
        }

        JsonValue header_json;
        std::string jerr;
        JsonParser parser(static_cast<const char*>(base) + 8, static_cast<size_t>(header_len));
        if (!parser.parse(header_json, &jerr) || header_json.type != JsonValue::Type::Object) {
            if (err) *err = "Failed parsing header JSON in '" + path + "': " + jerr;
            munmap(base, aligned_size);
            ::close(fd);
            close();
            return false;
        }

        ShardRegion shard;
        shard.fd = fd;
        shard.base = base;
        shard.file_size = file_size;
        shard.aligned_size = aligned_size;
        shard.data_base_offset = 8ULL + header_len;
        shard.is_mapped = true;
        shard.path = path;

        total_file_bytes_ += file_size;

        bool has_gpu = false;
        bool has_engram = false;
        bool has_non_vision = false;
        uint64_t max_gpu_end = 0;

        std::vector<TensorInfo> shard_tensors;
        shard_tensors.reserve(header_json.obj_val.size());

        for (const auto& [name, val] : header_json.obj_val) {
            if (name == "__metadata__") continue;
            if (val.type != JsonValue::Type::Object) continue;

            const JsonValue* j_dtype = val.get("dtype");
            const JsonValue* j_shape = val.get("shape");
            const JsonValue* j_offsets = val.get("data_offsets");
            if (!j_dtype || !j_shape || !j_offsets ||
                j_offsets->type != JsonValue::Type::Array || j_offsets->arr_val.size() != 2) {
                if (err) *err = "Malformed tensor entry '" + name + "' in '" + path + "'";
                munmap(base, aligned_size);
                ::close(fd);
                close();
                return false;
            }

            uint64_t begin_off = j_offsets->arr_val[0].as_u64();
            uint64_t end_off = j_offsets->arr_val[1].as_u64();
            if (end_off < begin_off || shard.data_base_offset + end_off > file_size) {
                if (err) *err = "Out-of-bounds data_offsets for '" + name + "' in '" + path + "'";
                munmap(base, aligned_size);
                ::close(fd);
                close();
                return false;
            }

            TensorInfo t;
            t.name = name;
            t.shard_idx = s_idx;
            t.byte_offset = shard.data_base_offset + begin_off;
            t.nbytes = end_off - begin_off;
            t.dtype = parse_dtype(j_dtype->as_str());
            if (j_shape->type == JsonValue::Type::Array) {
                t.shape.reserve(j_shape->arr_val.size());
                for (const auto& dim : j_shape->arr_val) {
                    t.shape.push_back(dim.as_i64());
                }
            }
            t.category = classify_tensor(name);

            switch (t.category) {
                case TensorCategory::GPU_TRUNK:
                    has_gpu = true;
                    has_non_vision = true;
                    max_gpu_end = std::max(max_gpu_end, t.byte_offset + t.nbytes);
                    total_gpu_trunk_bytes_ += static_cast<size_t>(t.nbytes);
                    break;
                case TensorCategory::GPU_MTP:
                    has_gpu = true;
                    has_non_vision = true;
                    max_gpu_end = std::max(max_gpu_end, t.byte_offset + t.nbytes);
                    total_gpu_mtp_bytes_ += static_cast<size_t>(t.nbytes);
                    break;
                case TensorCategory::CPU_ENGRAM:
                    has_engram = true;
                    has_non_vision = true;
                    total_engram_bytes_ += static_cast<size_t>(t.nbytes);
                    // Apply MADV_RANDOM on page-aligned range of Engram table
                    if (t.nbytes > 0) {
                        size_t p_start = (static_cast<size_t>(t.byte_offset) / page_size) * page_size;
                        size_t p_end = ((static_cast<size_t>(t.byte_offset + t.nbytes) + page_size - 1) / page_size) * page_size;
                        if (p_end > p_start && p_end <= aligned_size) {
                            madvise(static_cast<uint8_t*>(base) + p_start, p_end - p_start, MADV_RANDOM);
                        }
                    }
                    break;
                case TensorCategory::SKIP_VISION:
                    total_skipped_bytes_ += static_cast<size_t>(t.nbytes);
                    break;
            }

            shard_tensors.push_back(std::move(t));
        }

        shard.has_gpu_tensors = has_gpu;
        shard.has_cpu_engram = has_engram;
        shard.is_engram = (has_engram && !has_gpu);
        shard.gpu_aligned_size = has_gpu
            ? std::min(aligned_size, ((static_cast<size_t>(max_gpu_end) + page_size - 1) / page_size) * page_size)
            : 0;

        if (!has_non_vision) {
            // Vision-only shard: unmap and close immediately so it occupies 0 VM/VRAM.
            munmap(base, aligned_size);
            ::close(fd);
            shard.base = nullptr;
            shard.fd = -1;
            shard.is_mapped = false;
        }

        shards_.push_back(std::move(shard));
        for (auto& t : shard_tensors) {
            size_t idx = tensors_.size();
            name_to_idx_[t.name] = idx;
            tensors_.push_back(std::move(t));
        }
    }

    return true;
}

const TensorInfo* SafetensorsLoader::find(const std::string& name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) return nullptr;
    return &tensors_[it->second];
}

const void* SafetensorsLoader::tensor_ptr(const TensorInfo& t) const {
    return t.data_ptr(shards_);
}

bool load_qwen4_config(const std::string& config_json_path, Qwen4Config& out, std::string* err) {
    std::ifstream ifs(config_json_path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "Failed to open config.json: " + config_json_path;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string content = ss.str();

    JsonValue root;
    std::string jerr;
    JsonParser parser(content.data(), content.size());
    if (!parser.parse(root, &jerr) || root.type != JsonValue::Type::Object) {
        if (err) *err = "Failed to parse config.json: " + jerr;
        return false;
    }

    // Some Qwen multimodal configs nest language model params under "text_config"
    const JsonValue* tc = root.get("text_config");
    if (!tc || tc->type != JsonValue::Type::Object) {
        tc = &root;
    }

    auto get_field = [&](const char* key) -> const JsonValue* {
        if (const JsonValue* v = tc->get(key)) return v;
        return root.get(key);
    };

    if (auto* v = get_field("vocab_size")) out.vocab_size = v->as_i32(out.vocab_size);
    if (auto* v = get_field("hidden_size")) out.hidden_size = v->as_i32(out.hidden_size);
    if (auto* v = get_field("hc_count")) out.hc_count = v->as_i32(out.hc_count);
    if (auto* v = get_field("hc_lowrank")) out.hc_lowrank = v->as_i32(out.hc_lowrank);
    if (auto* v = get_field("num_hidden_layers")) out.num_hidden_layers = v->as_i32(out.num_hidden_layers);
    if (auto* v = get_field("max_position_embeddings")) out.max_position_embeddings = v->as_i32(out.max_position_embeddings);
    if (auto* v = get_field("rms_norm_eps")) out.rms_norm_eps = v->as_f32(out.rms_norm_eps);

    if (auto* v = get_field("num_attention_heads")) out.num_attention_heads = v->as_i32(out.num_attention_heads);
    if (auto* v = get_field("num_key_value_heads")) out.num_key_value_heads = v->as_i32(out.num_key_value_heads);
    if (auto* v = get_field("head_dim")) out.head_dim = v->as_i32(out.head_dim);
    if (auto* v = get_field("rope_theta")) out.rope_theta = v->as_f32(out.rope_theta);
    if (auto* v = get_field("partial_rotary_factor")) out.partial_rotary_factor = v->as_f32(out.partial_rotary_factor);
    if (auto* v = get_field("rope_parameters")) {
        if (auto* rt = v->get("rope_theta")) out.rope_theta = rt->as_f32(out.rope_theta);
        if (auto* pr = v->get("partial_rotary_factor")) out.partial_rotary_factor = pr->as_f32(out.partial_rotary_factor);
    }
    out.rotary_dim = static_cast<int32_t>(static_cast<float>(out.head_dim) * out.partial_rotary_factor);

    if (auto* v = get_field("indexer_compress_ratio")) out.qsa_block_size = v->as_i32(out.qsa_block_size);
    if (auto* v = get_field("indexer_budget")) {
        int32_t budget = v->as_i32(out.qsa_topk_blocks * out.qsa_block_size);
        out.qsa_topk_blocks = budget / std::max<int32_t>(1, out.qsa_block_size);
    }
    if (auto* v = get_field("indexer_n_heads")) out.qsa_indexer_heads = v->as_i32(out.qsa_indexer_heads);
    if (auto* v = get_field("indexer_kv_heads")) out.qsa_indexer_kv_heads = v->as_i32(out.qsa_indexer_kv_heads);
    if (auto* v = get_field("indexer_head_dim")) out.qsa_indexer_head_dim = v->as_i32(out.qsa_indexer_head_dim);

    if (auto* v = get_field("full_attention_interval")) out.full_attention_interval = v->as_i32(out.full_attention_interval);
    if (auto* v = get_field("linear_num_key_heads")) out.linear_num_key_heads = v->as_i32(out.linear_num_key_heads);
    if (auto* v = get_field("linear_num_value_heads")) out.linear_num_value_heads = v->as_i32(out.linear_num_value_heads);
    if (auto* v = get_field("linear_key_head_dim")) out.linear_key_head_dim = v->as_i32(out.linear_key_head_dim);
    if (auto* v = get_field("linear_value_head_dim")) out.linear_value_head_dim = v->as_i32(out.linear_value_head_dim);
    if (auto* v = get_field("linear_conv_kernel_dim")) out.linear_conv_kernel_dim = v->as_i32(out.linear_conv_kernel_dim);

    if (auto* v = get_field("num_experts")) out.num_experts = v->as_i32(out.num_experts);
    if (auto* v = get_field("num_experts_per_tok")) out.num_experts_per_tok = v->as_i32(out.num_experts_per_tok);
    if (auto* v = get_field("moe_intermediate_size")) out.moe_intermediate_size = v->as_i32(out.moe_intermediate_size);
    if (auto* v = get_field("shared_expert_intermediate_size")) {
        out.shared_expert_intermediate_size = v->as_i32(out.shared_expert_intermediate_size);
    }
    if (auto* v = get_field("norm_topk_prob")) out.norm_topk_prob = v->as_bool(out.norm_topk_prob);

    // Layer-2 PLE / Engram parameters
    if (auto* v = get_field("ple_layer_ids")) {
        if (v->type == JsonValue::Type::Array && !v->arr_val.empty()) {
            out.has_engram = true;
            // ple_layer_ids in config.json is 1-indexed ([2] -> 0-indexed layer 1)
            out.engram_layer_idx = v->arr_val[0].as_i32(2) - 1;
        }
    }
    if (auto* v = get_field("ngram_size")) out.engram_ngram_size = v->as_i32(out.engram_ngram_size);
    if (auto* v = get_field("heads_per_ngram")) out.engram_heads_per_ngram = v->as_i32(out.engram_heads_per_ngram);
    out.engram_num_heads = std::max(0, out.engram_ngram_size - 1) * out.engram_heads_per_ngram;
    if (auto* v = get_field("ple_embed_dim")) {
        out.engram_dim = v->as_i32(out.engram_dim);
        if (out.engram_num_heads > 0) {
            out.engram_head_dim = out.engram_dim / out.engram_num_heads;
        }
    }
    if (auto* v = get_field("ple_conv_kernel_size")) out.engram_conv_kernel_size = v->as_i32(out.engram_conv_kernel_size);
    if (auto* v = get_field("split_ngram_parts")) out.engram_split_parts = v->as_i32(out.engram_split_parts);

    if (auto* v = get_field("num_nextn_predict_layers")) {
        out.num_nextn_predict_layers = v->as_i32(out.num_nextn_predict_layers);
    }
    if (auto* v = get_field("mtp_num_hidden_layers")) {
        out.num_nextn_predict_layers = v->as_i32(out.num_nextn_predict_layers);
    }
    if (auto* v = get_field("tie_word_embeddings")) {
        out.tie_word_embeddings = v->as_bool(out.tie_word_embeddings);
    }

    if (auto* v = get_field("bos_token_id")) {
        if (v->type == JsonValue::Type::Number) {
            out.bos_token_id = v->as_i32(out.bos_token_id);
            out.engram_reset_token_id = out.bos_token_id;
        }
    }
    if (auto* v = get_field("eos_token_id")) {
        if (v->type == JsonValue::Type::Number) {
            int32_t id = v->as_i32(out.eos_token_id);
            if (std::find(out.eos_token_ids.begin(), out.eos_token_ids.end(), id) == out.eos_token_ids.end()) {
                out.eos_token_ids.push_back(id);
            }
        } else if (v->type == JsonValue::Type::Array && !v->arr_val.empty()) {
            out.eos_token_ids.clear();
            for (const auto& item : v->arr_val) {
                out.eos_token_ids.push_back(item.as_i32());
            }
            out.eos_token_id = out.eos_token_ids[0];
        }
    }

    if (auto* v = get_field("layer_types")) {
        if (v->type == JsonValue::Type::Array) {
            out.layer_types.clear();
            out.layer_types.reserve(v->arr_val.size());
            for (const auto& lt : v->arr_val) {
                std::string s = lt.as_str();
                if (s == "full_attention" || s == "qsa" || s == "sparse_attention") {
                    out.layer_types.push_back(LayerKind::QSA);
                } else {
                    out.layer_types.push_back(LayerKind::DeltaNet);
                }
            }
        }
    }

    return true;
}

} // namespace qwen4
