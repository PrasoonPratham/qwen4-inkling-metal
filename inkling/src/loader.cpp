#include "inkling/loader.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace inkling {

namespace {

// ============================================================================
// Lightweight zero-dependency JSON parser for config.json & safetensors headers
// ============================================================================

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

    uint64_t as_u64(uint64_t def = 0) const {
        if (type != Type::Number) return def;
        return is_int ? static_cast<uint64_t>(int_val) : static_cast<uint64_t>(num_val);
    }

    int64_t as_i64(int64_t def = 0) const {
        if (type != Type::Number) return def;
        return is_int ? int_val : static_cast<int64_t>(num_val);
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
        if (!parse_value(out, 0, err)) return false;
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
        if (err) *err = msg + " at byte " + std::to_string(pos_);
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

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& cp) {
        if (pos_ + 4 > len_) return false;
        cp = 0;
        for (int i = 0; i < 4; ++i) {
            char c = data_[pos_++];
            cp <<= 4;
            if (c >= '0' && c <= '9') cp |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') cp |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') cp |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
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
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= len_) {
                    set_err(err, "Unterminated string escape");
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
                        if (!parse_hex4(cp)) {
                            set_err(err, "Invalid \\u escape");
                            return false;
                        }
                        if (cp >= 0xD800 && cp <= 0xDBFF &&
                            pos_ + 2 <= len_ && data_[pos_] == '\\' && data_[pos_ + 1] == 'u') {
                            size_t saved = pos_;
                            pos_ += 2;
                            uint32_t lo = 0;
                            if (parse_hex4(lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            } else {
                                pos_ = saved;
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        set_err(err, "Invalid escape character");
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        set_err(err, "Unterminated string");
        return false;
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
        if (c == 't') {
            if (pos_ + 4 <= len_ && std::memcmp(data_ + pos_, "true", 4) == 0) {
                pos_ += 4;
                out = JsonValue{};
                out.type = JsonValue::Type::Bool;
                out.bool_val = true;
                return true;
            }
            set_err(err, "Invalid true literal");
            return false;
        }
        if (c == 'f') {
            if (pos_ + 5 <= len_ && std::memcmp(data_ + pos_, "false", 5) == 0) {
                pos_ += 5;
                out = JsonValue{};
                out.type = JsonValue::Type::Bool;
                out.bool_val = false;
                return true;
            }
            set_err(err, "Invalid false literal");
            return false;
        }
        if (c == 'n') {
            if (pos_ + 4 <= len_ && std::memcmp(data_ + pos_, "null", 4) == 0) {
                pos_ += 4;
                out = JsonValue{};
                out.type = JsonValue::Type::Null;
                return true;
            }
            set_err(err, "Invalid null literal");
            return false;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out, err);
        set_err(err, std::string("Unexpected character '") + c + "'");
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
        ++pos_;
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
        ++pos_;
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
                set_err(err, "Expected ':' in object");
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

TensorDType parse_safetensors_dtype(const std::string& s) {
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

bool starts_with(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

// ============================================================================
// GGUF v2/v3 Binary Reader Helpers
// ============================================================================

enum class GgufValType : uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12,
};

enum class GgmlType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    BF16 = 30,
};

struct BufReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t off = 0;

    bool ensure(size_t n) const { return off <= size && n <= size - off; }

    template <typename T>
    bool read(T& out) {
        if (!ensure(sizeof(T))) return false;
        std::memcpy(&out, data + off, sizeof(T));
        off += sizeof(T);
        return true;
    }

    bool read_str(std::string& out) {
        uint64_t n = 0;
        if (!read(n) || !ensure(static_cast<size_t>(n))) return false;
        out.assign(reinterpret_cast<const char*>(data + off), static_cast<size_t>(n));
        off += static_cast<size_t>(n);
        return true;
    }

    bool skip_scalar(uint32_t vtype) {
        switch (static_cast<GgufValType>(vtype)) {
            case GgufValType::UINT8:
            case GgufValType::INT8:
            case GgufValType::BOOL:
                if (!ensure(1)) return false;
                off += 1;
                return true;
            case GgufValType::UINT16:
            case GgufValType::INT16:
                if (!ensure(2)) return false;
                off += 2;
                return true;
            case GgufValType::UINT32:
            case GgufValType::INT32:
            case GgufValType::FLOAT32:
                if (!ensure(4)) return false;
                off += 4;
                return true;
            case GgufValType::UINT64:
            case GgufValType::INT64:
            case GgufValType::FLOAT64:
                if (!ensure(8)) return false;
                off += 8;
                return true;
            case GgufValType::STRING: {
                uint64_t n = 0;
                if (!read(n) || !ensure(static_cast<size_t>(n))) return false;
                off += static_cast<size_t>(n);
                return true;
            }
            case GgufValType::ARRAY: {
                uint32_t et = 0;
                uint64_t cnt = 0;
                if (!read(et) || !read(cnt)) return false;
                for (uint64_t i = 0; i < cnt; ++i) {
                    if (!skip_scalar(et)) return false;
                }
                return true;
            }
        }
        return false;
    }

    bool read_int_like(uint32_t vtype, int64_t& out) {
        switch (static_cast<GgufValType>(vtype)) {
            case GgufValType::UINT8: { uint8_t v; if (!read(v)) return false; out = v; return true; }
            case GgufValType::INT8: { int8_t v; if (!read(v)) return false; out = v; return true; }
            case GgufValType::UINT16: { uint16_t v; if (!read(v)) return false; out = v; return true; }
            case GgufValType::INT16: { int16_t v; if (!read(v)) return false; out = v; return true; }
            case GgufValType::UINT32: { uint32_t v; if (!read(v)) return false; out = v; return true; }
            case GgufValType::INT32: { int32_t v; if (!read(v)) return false; out = v; return true; }
            case GgufValType::UINT64: { uint64_t v; if (!read(v)) return false; out = static_cast<int64_t>(v); return true; }
            case GgufValType::INT64: { int64_t v; if (!read(v)) return false; out = v; return true; }
            default: return false;
        }
    }

    bool read_float_like(uint32_t vtype, float& out) {
        if (vtype == static_cast<uint32_t>(GgufValType::FLOAT32)) return read(out);
        if (vtype == static_cast<uint32_t>(GgufValType::FLOAT64)) {
            double d = 0.0;
            if (!read(d)) return false;
            out = static_cast<float>(d);
            return true;
        }
        return false;
    }
};

TensorDType ggml_to_dtype(uint32_t t) {
    switch (static_cast<GgmlType>(t)) {
        case GgmlType::F32: return TensorDType::F32;
        case GgmlType::F16: return TensorDType::F16;
        case GgmlType::BF16: return TensorDType::BF16;
        case GgmlType::Q8_0: return TensorDType::Q8_0;
        case GgmlType::I8: return TensorDType::I8;
        case GgmlType::I16: return TensorDType::I16;
        case GgmlType::I32: return TensorDType::I32;
        case GgmlType::I64: return TensorDType::I64;
        case GgmlType::F64: return TensorDType::F64;
        default: return TensorDType::UNKNOWN;
    }
}

uint64_t ggml_tensor_nbytes(uint32_t t, int64_t numel) {
    switch (static_cast<GgmlType>(t)) {
        case GgmlType::F32: return static_cast<uint64_t>(numel) * 4ULL;
        case GgmlType::F16:
        case GgmlType::BF16: return static_cast<uint64_t>(numel) * 2ULL;
        case GgmlType::Q8_0: return static_cast<uint64_t>((numel + 31) / 32) * 34ULL;
        case GgmlType::I8: return static_cast<uint64_t>(numel);
        case GgmlType::I16: return static_cast<uint64_t>(numel) * 2ULL;
        case GgmlType::I32: return static_cast<uint64_t>(numel) * 4ULL;
        case GgmlType::I64:
        case GgmlType::F64: return static_cast<uint64_t>(numel) * 8ULL;
        default: return 0;
    }
}

void unmap_region(ShardRegion& r) {
    if (r.is_mapped && r.base && r.aligned_size > 0) {
        munmap(r.base, r.aligned_size);
    }
    if (r.fd >= 0) {
        ::close(r.fd);
    }
    r.fd = -1;
    r.base = nullptr;
    r.is_mapped = false;
}

} // namespace

// ============================================================================
// Public Helpers
// ============================================================================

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
        case TensorDType::Q8_0: return "Q8_0";
        default: return "UNKNOWN";
    }
}

const char* quant_mode_name(TensorQuantMode qm) {
    switch (qm) {
        case TensorQuantMode::NONE: return "none";
        case TensorQuantMode::MLX_AFFINE_8BIT: return "mlx_affine_8bit";
        case TensorQuantMode::NVFP4: return "nvfp4";
        case TensorQuantMode::MXFP8: return "mxfp8";
        case TensorQuantMode::GGUF_Q8_0: return "gguf_q8_0";
    }
    return "unknown";
}

size_t dtype_size(TensorDType dt) {
    switch (dt) {
        case TensorDType::BF16:
        case TensorDType::F16:
        case TensorDType::I16:
        case TensorDType::U16: return 2;
        case TensorDType::F32:
        case TensorDType::I32:
        case TensorDType::U32: return 4;
        case TensorDType::F64:
        case TensorDType::I64:
        case TensorDType::U64: return 8;
        case TensorDType::I8:
        case TensorDType::U8:
        case TensorDType::BOOL: return 1;
        case TensorDType::Q8_0: return 34; // per 32-element block
        default: return 0;
    }
}

// ============================================================================
// Config Loader
// ============================================================================

bool load_inkling_config(const std::string& config_json_path, InklingConfig& out, std::string* err) {
    std::ifstream ifs(config_json_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open config.json: " + config_json_path;
        return false;
    }
    std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::string buf(static_cast<size_t>(sz), '\0');
    if (sz > 0 && !ifs.read(buf.data(), sz)) {
        if (err) *err = "Failed to read config.json: " + config_json_path;
        return false;
    }

    JsonValue root;
    std::string jerr;
    JsonParser parser(buf.data(), buf.size());
    if (!parser.parse(root, &jerr) || root.type != JsonValue::Type::Object) {
        if (err) *err = "JSON parse error in config.json: " + jerr;
        return false;
    }

    out = InklingConfig{};
    if (const auto* v = root.get("model_type")) out.model_type = v->as_str(out.model_type);
    if (const auto* v = root.get("eos_token_id")) out.eos_token_id = v->as_i32(out.eos_token_id);

    if (const auto* gen = root.get("generation_config")) {
        if (const auto* v = gen->get("eos_token_id")) out.eos_token_id = v->as_i32(out.eos_token_id);
        if (const auto* v = gen->get("pad_token_id")) out.pad_token_id = v->as_i32(out.pad_token_id);
    }
    out.eos_token_ids = {out.eos_token_id, out.pad_token_id};

    const JsonValue* text = root.get("text_config");
    if (!text) text = &root;

    if (const auto* v = text->get("hidden_size")) out.hidden_size = v->as_i32(out.hidden_size);
    if (const auto* v = text->get("num_hidden_layers")) out.num_hidden_layers = v->as_i32(out.num_hidden_layers);
    if (const auto* v = text->get("vocab_size")) out.vocab_size = v->as_i32(out.vocab_size);
    if (const auto* v = text->get("unpadded_vocab_size")) out.unpadded_vocab_size = v->as_i32(out.unpadded_vocab_size);
    if (const auto* v = text->get("model_max_length")) out.max_position_embeddings = v->as_i32(out.max_position_embeddings);
    if (const auto* v = text->get("rms_norm_eps")) out.rms_norm_eps = v->as_f32(out.rms_norm_eps);

    if (const auto* v = text->get("num_attention_heads")) out.num_attention_heads = v->as_i32(out.num_attention_heads);
    if (const auto* v = text->get("num_key_value_heads")) out.num_key_value_heads = v->as_i32(out.num_key_value_heads);
    if (const auto* v = text->get("head_dim")) out.head_dim = v->as_i32(out.head_dim);
    if (const auto* v = text->get("swa_num_attention_heads")) out.swa_num_attention_heads = v->as_i32(out.swa_num_attention_heads);
    if (const auto* v = text->get("swa_num_key_value_heads")) out.swa_num_key_value_heads = v->as_i32(out.swa_num_key_value_heads);
    if (const auto* v = text->get("swa_head_dim")) out.swa_head_dim = v->as_i32(out.swa_head_dim);
    if (const auto* v = text->get("sliding_window_size")) out.sliding_window_size = v->as_i32(out.sliding_window_size);

    if (const auto* v = text->get("local_layer_ids"); v && v->type == JsonValue::Type::Array) {
        out.local_layer_ids.clear();
        for (const auto& item : v->arr_val) {
            out.local_layer_ids.push_back(item.as_i32());
        }
    }

    if (const auto* v = text->get("d_rel")) out.d_rel = v->as_i32(out.d_rel);
    if (const auto* v = text->get("rel_extent")) out.rel_extent = v->as_i32(out.rel_extent);
    if (const auto* v = text->get("log_scaling_n_floor")) out.log_scaling_n_floor = v->as_i32(out.log_scaling_n_floor);
    if (const auto* v = text->get("log_scaling_alpha")) out.log_scaling_alpha = v->as_f32(out.log_scaling_alpha);
    if (const auto* v = text->get("sconv_kernel_size")) out.sconv_kernel_size = v->as_i32(out.sconv_kernel_size);
    if (const auto* v = text->get("use_value_norm_no_gamma")) out.use_value_norm_no_gamma = v->as_bool(out.use_value_norm_no_gamma);
    if (const auto* v = text->get("qk_l2_clip_threshold")) out.qk_l2_clip_threshold = v->as_f32(out.qk_l2_clip_threshold);
    if (const auto* v = text->get("rel_l2_clip_threshold")) out.rel_l2_clip_threshold = v->as_f32(out.rel_l2_clip_threshold);

    if (const auto* v = text->get("n_layers_per_attn_res_block")) out.n_layers_per_attn_res_block = v->as_i32(out.n_layers_per_attn_res_block);
    if (const auto* v = text->get("attn_res_normalize_values")) out.attn_res_normalize_values = v->as_bool(out.attn_res_normalize_values);

    if (const auto* v = text->get("n_routed_experts")) out.n_routed_experts = v->as_i32(out.n_routed_experts);
    if (const auto* v = text->get("num_experts_per_tok")) out.num_experts_per_tok = v->as_i32(out.num_experts_per_tok);
    if (const auto* v = text->get("n_shared_experts")) out.n_shared_experts = v->as_i32(out.n_shared_experts);
    if (const auto* v = text->get("intermediate_size")) out.intermediate_size = v->as_i32(out.intermediate_size);
    if (const auto* v = text->get("mlp_gate_softcap")) out.mlp_gate_softcap = v->as_f32(out.mlp_gate_softcap);
    if (const auto* v = text->get("mlp_up_softcap")) out.mlp_up_softcap = v->as_f32(out.mlp_up_softcap);
    if (const auto* v = text->get("route_scale")) out.route_scale = v->as_f32(out.route_scale);
    if (const auto* v = text->get("use_gate_bias")) out.use_gate_bias = v->as_bool(out.use_gate_bias);
    if (const auto* v = text->get("final_logit_softcapping")) out.final_logit_softcapping = v->as_f32(out.final_logit_softcapping);

    if (const auto* lc = text->get("loop_config")) {
        if (const auto* v = lc->get("core_start")) out.loop_config.core_start = v->as_i32(out.loop_config.core_start);
        if (const auto* v = lc->get("core_end")) out.loop_config.core_end = v->as_i32(out.loop_config.core_end);
        if (const auto* v = lc->get("num_passes")) out.loop_config.num_passes = v->as_i32(out.loop_config.num_passes);
        if (const auto* v = lc->get("gate_rank")) out.loop_config.gate_rank = v->as_i32(out.loop_config.gate_rank);
        if (const auto* v = lc->get("is_varloop")) out.loop_config.is_varloop = v->as_bool(out.loop_config.is_varloop);
    }

    if (const auto* mtp = root.get("mtp_config")) {
        if (const auto* v = mtp->get("hidden_size")) out.mtp_config.hidden_size = v->as_i32(out.mtp_config.hidden_size);
        if (const auto* v = mtp->get("num_hidden_layers")) out.mtp_config.num_hidden_layers = v->as_i32(out.mtp_config.num_hidden_layers);
        if (const auto* v = mtp->get("num_attention_heads")) out.mtp_config.num_attention_heads = v->as_i32(out.mtp_config.num_attention_heads);
        if (const auto* v = mtp->get("num_key_value_heads")) out.mtp_config.num_key_value_heads = v->as_i32(out.mtp_config.num_key_value_heads);
        if (const auto* v = mtp->get("head_dim")) out.mtp_config.head_dim = v->as_i32(out.mtp_config.head_dim);
        if (const auto* v = mtp->get("intermediate_size")) out.mtp_config.intermediate_size = v->as_i32(out.mtp_config.intermediate_size);
        if (const auto* v = mtp->get("max_position_embeddings")) out.mtp_config.max_position_embeddings = v->as_i32(out.mtp_config.max_position_embeddings);
        if (const auto* v = mtp->get("rms_norm_eps")) out.mtp_config.rms_norm_eps = v->as_f32(out.mtp_config.rms_norm_eps);
        if (const auto* v = mtp->get("rope_theta")) out.mtp_config.rope_theta = v->as_f32(out.mtp_config.rope_theta);
        if (const auto* v = mtp->get("sliding_window_size")) out.mtp_config.sliding_window_size = v->as_i32(out.mtp_config.sliding_window_size);
        if (const auto* v = mtp->get("block_size")) out.mtp_config.block_size = v->as_i32(out.mtp_config.block_size);
        if (const auto* v = mtp->get("markov_rank")) out.mtp_config.markov_rank = v->as_i32(out.mtp_config.markov_rank);
        if (const auto* v = mtp->get("markov_head_type")) out.mtp_config.markov_head_type = v->as_str(out.mtp_config.markov_head_type);
        if (const auto* v = mtp->get("local_layer_ids"); v && v->type == JsonValue::Type::Array) {
            out.mtp_config.local_layer_ids.clear();
            for (const auto& item : v->arr_val) out.mtp_config.local_layer_ids.push_back(item.as_i32());
        }
        if (const auto* v = mtp->get("target_layer_ids"); v && v->type == JsonValue::Type::Array) {
            out.mtp_config.target_layer_ids.clear();
            for (const auto& item : v->arr_val) out.mtp_config.target_layer_ids.push_back(item.as_i32());
        }
    }

    return true;
}

// ============================================================================
// InklingLoader
// ============================================================================

InklingLoader::~InklingLoader() {
    close();
}

InklingLoader::InklingLoader(InklingLoader&& other) noexcept
    : shards_(std::move(other.shards_)),
      tensors_(std::move(other.tensors_)),
      index_(std::move(other.index_)),
      gguf_region_(std::move(other.gguf_region_)),
      gguf_meta_(std::move(other.gguf_meta_)),
      gguf_tensors_(std::move(other.gguf_tensors_)),
      gguf_index_(std::move(other.gguf_index_)),
      summary_(other.summary_) {
    other.gguf_region_.fd = -1;
    other.gguf_region_.base = nullptr;
    other.gguf_region_.is_mapped = false;
    other.summary_ = Summary{};
}

InklingLoader& InklingLoader::operator=(InklingLoader&& other) noexcept {
    if (this != &other) {
        close();
        shards_ = std::move(other.shards_);
        tensors_ = std::move(other.tensors_);
        index_ = std::move(other.index_);
        gguf_region_ = std::move(other.gguf_region_);
        gguf_meta_ = std::move(other.gguf_meta_);
        gguf_tensors_ = std::move(other.gguf_tensors_);
        gguf_index_ = std::move(other.gguf_index_);
        summary_ = other.summary_;
        other.gguf_region_.fd = -1;
        other.gguf_region_.base = nullptr;
        other.gguf_region_.is_mapped = false;
        other.summary_ = Summary{};
    }
    return *this;
}

void InklingLoader::close() {
    for (auto& s : shards_) {
        unmap_region(s);
    }
    shards_.clear();
    tensors_.clear();
    index_.clear();

    unmap_region(gguf_region_);
    gguf_meta_ = GgufMetadata{};
    gguf_tensors_.clear();
    gguf_index_.clear();

    summary_ = Summary{};
}

bool InklingLoader::open_safetensors_dir(const std::string& model_dir, std::string* err) {
    // Preserve GGUF if already opened; reset only safetensors state.
    for (auto& s : shards_) unmap_region(s);
    shards_.clear();
    tensors_.clear();
    index_.clear();
    summary_.num_shards = 0;
    summary_.num_mapped_shards = 0;
    summary_.num_trunk_tensors = 0;
    summary_.num_skipped_vision = 0;
    summary_.num_nvfp4 = 0;
    summary_.num_mxfp8 = 0;
    summary_.num_affine8 = 0;
    summary_.total_trunk_bytes = 0;
    summary_.total_skipped_bytes = 0;

    DIR* dir = opendir(model_dir.c_str());
    if (!dir) {
        if (err) *err = "Failed to open model directory '" + model_dir + "': " + std::strerror(errno);
        return false;
    }

    std::vector<std::string> shard_paths;
    while (struct dirent* ent = readdir(dir)) {
        std::string fname = ent->d_name;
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

    long page_sz_raw = sysconf(_SC_PAGESIZE);
    const size_t page_size = (page_sz_raw > 0) ? static_cast<size_t>(page_sz_raw) : 16384;

    shards_.reserve(shard_paths.size());
    for (uint32_t s_idx = 0; s_idx < static_cast<uint32_t>(shard_paths.size()); ++s_idx) {
        const std::string& path = shard_paths[s_idx];
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (err) *err = "Failed to open '" + path + "': " + std::strerror(errno);
            return false;
        }
        struct stat st {};
        if (fstat(fd, &st) != 0) {
            if (err) *err = "fstat failed for '" + path + "': " + std::strerror(errno);
            ::close(fd);
            return false;
        }
        const size_t file_size = static_cast<size_t>(st.st_size);
        if (file_size < 8) {
            if (err) *err = "Corrupt safetensors shard (< 8 bytes): " + path;
            ::close(fd);
            return false;
        }
        const size_t aligned_size = ((file_size + page_size - 1) / page_size) * page_size;
        void* base = mmap(nullptr, aligned_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) {
            if (err) *err = "mmap failed for '" + path + "': " + std::strerror(errno);
            ::close(fd);
            return false;
        }

        uint64_t header_len = 0;
        std::memcpy(&header_len, base, sizeof(uint64_t));
        if (header_len == 0 || 8ULL + header_len > file_size) {
            if (err) *err = "Invalid header_len in '" + path + "'";
            munmap(base, aligned_size);
            ::close(fd);
            return false;
        }

        JsonValue header;
        std::string jerr;
        JsonParser parser(static_cast<const char*>(base) + 8, static_cast<size_t>(header_len));
        if (!parser.parse(header, &jerr) || header.type != JsonValue::Type::Object) {
            if (err) *err = "Header JSON parse error in '" + path + "': " + jerr;
            munmap(base, aligned_size);
            ::close(fd);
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

        bool has_trunk = false;
        for (const auto& [name, val] : header.obj_val) {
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
                return false;
            }

            uint64_t begin_off = j_offsets->arr_val[0].as_u64();
            uint64_t end_off = j_offsets->arr_val[1].as_u64();
            if (end_off < begin_off || shard.data_base_offset + end_off > file_size) {
                if (err) *err = "Out-of-bounds data_offsets for '" + name + "' in '" + path + "'";
                munmap(base, aligned_size);
                ::close(fd);
                return false;
            }

            const uint64_t nbytes = end_off - begin_off;
            if (starts_with(name, "vision_tower.")) {
                ++summary_.num_skipped_vision;
                summary_.total_skipped_bytes += nbytes;
                continue;
            }

            has_trunk = true;
            TensorInfo t;
            t.name = name;
            t.shard_idx = s_idx;
            t.byte_offset = shard.data_base_offset + begin_off;
            t.nbytes = nbytes;
            t.dtype = parse_safetensors_dtype(j_dtype->as_str());
            t.category = TensorCategory::GPU_TRUNK;
            if (j_shape->type == JsonValue::Type::Array) {
                t.shape.reserve(j_shape->arr_val.size());
                for (const auto& dim : j_shape->arr_val) {
                    t.shape.push_back(dim.as_i64());
                }
            }

            const size_t idx = tensors_.size();
            index_[t.name] = idx;
            tensors_.push_back(std::move(t));
            ++summary_.num_trunk_tensors;
            summary_.total_trunk_bytes += nbytes;
        }

        if (!has_trunk) {
            unmap_region(shard);
        } else {
            shard.has_gpu_tensors = true;
            madvise(shard.base, shard.aligned_size, MADV_WILLNEED);
            ++summary_.num_mapped_shards;
        }
        shards_.push_back(std::move(shard));
        ++summary_.num_shards;
    }

    // Second pass: classify exact quantization modes using companion tensor presence/dtypes.
    for (auto& t : tensors_) {
        std::string prefix;
        if (ends_with(t.name, ".weight")) {
            prefix = t.name.substr(0, t.name.size() - 7);
        } else if (ends_with(t.name, ".scales")) {
            prefix = t.name.substr(0, t.name.size() - 7);
        } else if (ends_with(t.name, ".biases")) {
            prefix = t.name.substr(0, t.name.size() - 7);
        } else if (ends_with(t.name, ".weight_scale_2")) {
            prefix = t.name.substr(0, t.name.size() - 15);
        } else {
            continue;
        }

        const TensorInfo* w_info = find(prefix + ".weight");
        const TensorInfo* s_info = find(prefix + ".scales");
        const TensorInfo* b_info = find(prefix + ".biases");
        const TensorInfo* s2_info = find(prefix + ".weight_scale_2");
        if (!w_info || !s_info) continue;

        if (b_info != nullptr && s_info->dtype == TensorDType::BF16) {
            t.quant_mode = TensorQuantMode::MLX_AFFINE_8BIT;
            t.group_size = 64;
            t.bits = 8;
            if (ends_with(t.name, ".weight")) ++summary_.num_affine8;
        } else if (s_info->dtype == TensorDType::U8 && s2_info != nullptr) {
            t.quant_mode = TensorQuantMode::NVFP4;
            t.group_size = 16;
            t.bits = 4;
            if (ends_with(t.name, ".weight")) ++summary_.num_nvfp4;
        } else if (s_info->dtype == TensorDType::U8 && s2_info == nullptr) {
            t.quant_mode = TensorQuantMode::MXFP8;
            t.group_size = 32;
            t.bits = 8;
            if (ends_with(t.name, ".weight")) ++summary_.num_mxfp8;
        }
    }

    return true;
}

bool InklingLoader::open_dspark_gguf(const std::string& gguf_path, std::string* err) {
    unmap_region(gguf_region_);
    gguf_meta_ = GgufMetadata{};
    gguf_tensors_.clear();
    gguf_index_.clear();
    summary_.num_gguf_tensors = 0;
    summary_.total_gguf_bytes = 0;

    int fd = ::open(gguf_path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "Failed to open GGUF '" + gguf_path + "': " + std::strerror(errno);
        return false;
    }
    struct stat st {};
    if (fstat(fd, &st) != 0) {
        if (err) *err = "fstat failed for GGUF '" + gguf_path + "': " + std::strerror(errno);
        ::close(fd);
        return false;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    if (file_size < 24) {
        if (err) *err = "Corrupt GGUF file (< 24 bytes): " + gguf_path;
        ::close(fd);
        return false;
    }

    long page_sz_raw = sysconf(_SC_PAGESIZE);
    const size_t page_size = (page_sz_raw > 0) ? static_cast<size_t>(page_sz_raw) : 16384;
    const size_t aligned_size = ((file_size + page_size - 1) / page_size) * page_size;
    void* base = mmap(nullptr, aligned_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        if (err) *err = "mmap failed for GGUF '" + gguf_path + "': " + std::strerror(errno);
        ::close(fd);
        return false;
    }

    BufReader r{static_cast<const uint8_t*>(base), file_size, 0};
    char magic[4] = {};
    if (!r.ensure(24)) {
        munmap(base, aligned_size);
        ::close(fd);
        return false;
    }
    std::memcpy(magic, r.data, 4);
    r.off = 4;
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        if (err) *err = "Invalid GGUF magic in '" + gguf_path + "'";
        munmap(base, aligned_size);
        ::close(fd);
        return false;
    }

    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!r.read(version) || !r.read(n_tensors) || !r.read(n_kv) || version < 2) {
        if (err) *err = "Unsupported GGUF header in '" + gguf_path + "'";
        munmap(base, aligned_size);
        ::close(fd);
        return false;
    }
    gguf_meta_.version = version;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!r.read_str(key) || !r.read(vtype)) {
            if (err) *err = "Corrupt GGUF KV header in '" + gguf_path + "'";
            munmap(base, aligned_size);
            ::close(fd);
            return false;
        }

        int64_t iv = 0;
        float fv = 0.0f;
        if (key == "general.architecture" && vtype == static_cast<uint32_t>(GgufValType::STRING)) {
            if (!r.read_str(gguf_meta_.architecture)) { munmap(base, aligned_size); ::close(fd); return false; }
        } else if (key == "general.alignment" && r.read_int_like(vtype, iv)) {
            if (iv > 0) gguf_meta_.alignment = static_cast<uint32_t>(iv);
        } else if (key == "dflash.block_count" && r.read_int_like(vtype, iv)) {
            gguf_meta_.block_count = static_cast<int32_t>(iv);
        } else if (key == "dflash.block_size" && r.read_int_like(vtype, iv)) {
            gguf_meta_.block_size = static_cast<int32_t>(iv);
        } else if (key == "dflash.embedding_length" && r.read_int_like(vtype, iv)) {
            gguf_meta_.embedding_length = static_cast<int32_t>(iv);
        } else if (key == "dflash.feed_forward_length" && r.read_int_like(vtype, iv)) {
            gguf_meta_.feed_forward_length = static_cast<int32_t>(iv);
        } else if (key == "dflash.attention.head_count" && r.read_int_like(vtype, iv)) {
            gguf_meta_.head_count = static_cast<int32_t>(iv);
        } else if (key == "dflash.attention.head_count_kv" && r.read_int_like(vtype, iv)) {
            gguf_meta_.head_count_kv = static_cast<int32_t>(iv);
        } else if (key == "dflash.attention.key_length" && r.read_int_like(vtype, iv)) {
            gguf_meta_.head_dim = static_cast<int32_t>(iv);
        } else if (key == "dflash.attention.sliding_window" && r.read_int_like(vtype, iv)) {
            gguf_meta_.sliding_window = static_cast<int32_t>(iv);
        } else if (key == "dflash.attention.layer_norm_rms_epsilon" && r.read_float_like(vtype, fv)) {
            gguf_meta_.rms_norm_eps = fv;
        } else if (key == "dflash.rope.freq_base" && r.read_float_like(vtype, fv)) {
            gguf_meta_.rope_freq_base = fv;
        } else if (key == "dflash.final_logit_softcapping" && r.read_float_like(vtype, fv)) {
            gguf_meta_.final_logit_softcapping = fv;
        } else if (key == "dflash.sample_from_anchor" && vtype == static_cast<uint32_t>(GgufValType::BOOL)) {
            uint8_t b = 0;
            if (!r.read(b)) { munmap(base, aligned_size); ::close(fd); return false; }
            gguf_meta_.sample_from_anchor = (b != 0);
        } else if (key == "dflash.has_confidence_head" && vtype == static_cast<uint32_t>(GgufValType::BOOL)) {
            uint8_t b = 0;
            if (!r.read(b)) { munmap(base, aligned_size); ::close(fd); return false; }
            gguf_meta_.has_confidence_head = (b != 0);
        } else if (key == "dflash.has_markov_context" && vtype == static_cast<uint32_t>(GgufValType::BOOL)) {
            uint8_t b = 0;
            if (!r.read(b)) { munmap(base, aligned_size); ::close(fd); return false; }
            gguf_meta_.has_markov_context = (b != 0);
        } else if (key == "dflash.attention.sliding_window_pattern" && vtype == static_cast<uint32_t>(GgufValType::ARRAY)) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!r.read(et) || !r.read(cnt)) { munmap(base, aligned_size); ::close(fd); return false; }
            gguf_meta_.sliding_window_pattern.clear();
            for (uint64_t j = 0; j < cnt; ++j) {
                uint8_t b = 0;
                if (et == static_cast<uint32_t>(GgufValType::BOOL)) {
                    if (!r.read(b)) { munmap(base, aligned_size); ::close(fd); return false; }
                    gguf_meta_.sliding_window_pattern.push_back(b != 0);
                } else {
                    if (!r.skip_scalar(et)) { munmap(base, aligned_size); ::close(fd); return false; }
                }
            }
        } else if (key == "dflash.target_layers" && vtype == static_cast<uint32_t>(GgufValType::ARRAY)) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!r.read(et) || !r.read(cnt)) { munmap(base, aligned_size); ::close(fd); return false; }
            gguf_meta_.target_layers.clear();
            for (uint64_t j = 0; j < cnt; ++j) {
                int64_t lv = 0;
                if (r.read_int_like(et, lv)) {
                    gguf_meta_.target_layers.push_back(static_cast<int32_t>(lv));
                } else {
                    if (!r.skip_scalar(et)) { munmap(base, aligned_size); ::close(fd); return false; }
                }
            }
        } else {
            if (!r.skip_scalar(vtype)) {
                if (err) *err = "Failed skipping GGUF metadata key '" + key + "'";
                munmap(base, aligned_size);
                ::close(fd);
                return false;
            }
        }
    }

    struct RawGgufTensor {
        std::string name;
        std::vector<int64_t> dims;
        uint32_t ttype = 0;
        uint64_t rel_off = 0;
    };
    std::vector<RawGgufTensor> raw_tensors;
    raw_tensors.reserve(static_cast<size_t>(n_tensors));

    for (uint64_t i = 0; i < n_tensors; ++i) {
        RawGgufTensor rt;
        uint32_t ndims = 0;
        if (!r.read_str(rt.name) || !r.read(ndims) || ndims > 8) {
            if (err) *err = "Corrupt GGUF tensor entry in '" + gguf_path + "'";
            munmap(base, aligned_size);
            ::close(fd);
            return false;
        }
        rt.dims.resize(ndims);
        for (uint32_t d = 0; d < ndims; ++d) {
            uint64_t dim = 0;
            if (!r.read(dim)) { munmap(base, aligned_size); ::close(fd); return false; }
            rt.dims[d] = static_cast<int64_t>(dim);
        }
        if (!r.read(rt.ttype) || !r.read(rt.rel_off)) {
            munmap(base, aligned_size);
            ::close(fd);
            return false;
        }
        raw_tensors.push_back(std::move(rt));
    }

    const uint64_t align = std::max<uint32_t>(1, gguf_meta_.alignment);
    const uint64_t data_start = ((static_cast<uint64_t>(r.off) + align - 1ULL) / align) * align;
    if (data_start > file_size) {
        if (err) *err = "GGUF data_start exceeds file size in '" + gguf_path + "'";
        munmap(base, aligned_size);
        ::close(fd);
        return false;
    }

    gguf_region_.fd = fd;
    gguf_region_.base = base;
    gguf_region_.file_size = file_size;
    gguf_region_.aligned_size = aligned_size;
    gguf_region_.data_base_offset = data_start;
    gguf_region_.is_mapped = true;
    gguf_region_.has_gpu_tensors = true;
    gguf_region_.path = gguf_path;
    madvise(base, aligned_size, MADV_WILLNEED);

    gguf_tensors_.reserve(raw_tensors.size());
    for (const auto& rt : raw_tensors) {
        int64_t numel = 1;
        for (int64_t d : rt.dims) numel *= d;
        uint64_t nb = ggml_tensor_nbytes(rt.ttype, numel);
        if (data_start + rt.rel_off + nb > file_size) {
            if (err) *err = "GGUF tensor '" + rt.name + "' out of bounds in '" + gguf_path + "'";
            unmap_region(gguf_region_);
            return false;
        }

        TensorInfo t;
        t.name = rt.name;
        t.shard_idx = 0;
        t.byte_offset = data_start + rt.rel_off;
        t.nbytes = nb;
        t.dtype = ggml_to_dtype(rt.ttype);
        t.quant_mode = (t.dtype == TensorDType::Q8_0) ? TensorQuantMode::GGUF_Q8_0 : TensorQuantMode::NONE;
        t.group_size = (t.dtype == TensorDType::Q8_0) ? 32 : 0;
        t.bits = (t.dtype == TensorDType::Q8_0) ? 8 : 0;
        t.category = TensorCategory::GPU_DSPARK;
        // Convert GGUF [ne0, ne1, ...] (fastest-varying first) to row-major [..., ne1, ne0]
        t.shape.assign(rt.dims.rbegin(), rt.dims.rend());

        const size_t idx = gguf_tensors_.size();
        gguf_index_[t.name] = idx;
        gguf_tensors_.push_back(std::move(t));
        ++summary_.num_gguf_tensors;
        summary_.total_gguf_bytes += nb;
    }

    return true;
}

const TensorInfo* InklingLoader::find(const std::string& name) const {
    auto it = index_.find(name);
    return (it != index_.end()) ? &tensors_[it->second] : nullptr;
}

const TensorInfo& InklingLoader::require(const std::string& name) const {
    const TensorInfo* t = find(name);
    if (!t) throw std::runtime_error("Missing required safetensors tensor: " + name);
    return *t;
}

const TensorInfo* InklingLoader::find_gguf(const std::string& name) const {
    auto it = gguf_index_.find(name);
    return (it != gguf_index_.end()) ? &gguf_tensors_[it->second] : nullptr;
}

} // namespace inkling
