#include "inkling/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <limits>
#include <utility>

namespace inkling {

namespace {

uint32_t next_utf8(const char*& p, const char* end) {
    if (p >= end) return 0;
    uint8_t b0 = static_cast<uint8_t>(*p++);
    if (b0 < 0x80) return b0;
    if ((b0 & 0xE0) == 0xC0) {
        if (p < end && (static_cast<uint8_t>(p[0]) & 0xC0) == 0x80) {
            uint32_t cp = ((b0 & 0x1F) << 6) | (static_cast<uint8_t>(*p++) & 0x3F);
            if (cp >= 0x80) return cp;
        }
        return 0xFFFD;
    }
    if ((b0 & 0xF0) == 0xE0) {
        if (p + 1 < end &&
            (static_cast<uint8_t>(p[0]) & 0xC0) == 0x80 &&
            (static_cast<uint8_t>(p[1]) & 0xC0) == 0x80) {
            uint32_t cp = ((b0 & 0x0F) << 12) |
                          ((static_cast<uint8_t>(p[0]) & 0x3F) << 6) |
                          (static_cast<uint8_t>(p[1]) & 0x3F);
            p += 2;
            if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) return cp;
        }
        return 0xFFFD;
    }
    if ((b0 & 0xF8) == 0xF0) {
        if (p + 2 < end &&
            (static_cast<uint8_t>(p[0]) & 0xC0) == 0x80 &&
            (static_cast<uint8_t>(p[1]) & 0xC0) == 0x80 &&
            (static_cast<uint8_t>(p[2]) & 0xC0) == 0x80) {
            uint32_t cp = ((b0 & 0x07) << 18) |
                          ((static_cast<uint8_t>(p[0]) & 0x3F) << 12) |
                          ((static_cast<uint8_t>(p[1]) & 0x3F) << 6) |
                          (static_cast<uint8_t>(p[2]) & 0x3F);
            p += 3;
            if (cp >= 0x10000 && cp <= 0x10FFFF) return cp;
        }
        return 0xFFFD;
    }
    return 0xFFFD;
}

void append_utf8_cp(std::string& dst, uint32_t cp) {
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

bool is_unicode_ws(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f') return true;
    if (cp == 0x0085 || cp == 0x00A0 || cp == 0x1680 || cp == 0x2028 || cp == 0x2029 ||
        cp == 0x202F || cp == 0x205F || cp == 0x3000) return true;
    if (cp >= 0x2000 && cp <= 0x200A) return true;
    return false;
}

bool is_unicode_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp == 0x00B2 || cp == 0x00B3 || cp == 0x00B9 || (cp >= 0x00BC && cp <= 0x00BE)) return true;
    if (cp >= 0x0660 && cp <= 0x0669) return true;
    if (cp >= 0x06F0 && cp <= 0x06F9) return true;
    if (cp >= 0x0966 && cp <= 0x096F) return true;
    if (cp >= 0x2150 && cp <= 0x218B) return true;
    if (cp >= 0xFF10 && cp <= 0xFF19) return true;
    return false;
}

bool is_unicode_mark(uint32_t cp) {
    if (cp < 0x0300) return false;
    if (cp >= 0x0300 && cp <= 0x036F) return true;
    if (cp >= 0x0483 && cp <= 0x0489) return true;
    if (cp >= 0x0591 && cp <= 0x05BD) return true;
    if (cp >= 0x0610 && cp <= 0x061A) return true;
    if (cp >= 0x064B && cp <= 0x065F) return true;
    if (cp == 0x0670) return true;
    if (cp >= 0x0900 && cp <= 0x0903) return true;
    if (cp >= 0x093A && cp <= 0x094F) return true;
    if (cp >= 0x0E31 && cp <= 0x0E3A) return true;
    if (cp >= 0x0E47 && cp <= 0x0E4E) return true;
    if (cp >= 0x1AB0 && cp <= 0x1AFF) return true;
    if (cp >= 0x1DC0 && cp <= 0x1DFF) return true;
    if (cp >= 0x20D0 && cp <= 0x20FF) return true;
    if (cp >= 0xFE00 && cp <= 0xFE0F) return true;
    if (cp >= 0xFE20 && cp <= 0xFE2F) return true;
    if (cp >= 0xE0100 && cp <= 0xE01EF) return true;
    return false;
}

bool is_unicode_upper_or_title(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return true;
    if (cp >= 0x00C0 && cp <= 0x00D6) return true;
    if (cp >= 0x00D8 && cp <= 0x00DE) return true;
    if (cp >= 0x0391 && cp <= 0x03A9) return true; // Greek uppercase
    if (cp >= 0x0410 && cp <= 0x042F) return true; // Cyrillic uppercase
    if (cp >= 0xFF21 && cp <= 0xFF3A) return true; // Fullwidth A-Z
    return false;
}

bool is_unicode_lower_other_or_mod(uint32_t cp) {
    if (cp >= 'a' && cp <= 'z') return true;
    if (cp < 0x80) return false;
    if (is_unicode_mark(cp) || is_unicode_upper_or_title(cp) || is_unicode_number(cp) || is_unicode_ws(cp)) {
        return false;
    }
    if (cp >= 0x00DF && cp <= 0x02AF && cp != 0x00F7) return true;
    if (cp >= 0x03AC && cp <= 0x03FF) return true;
    if (cp >= 0x0430 && cp <= 0x052F) return true;
    if (cp >= 0x0530 && cp <= 0x1FFF) return true;
    if (cp >= 0x2C00 && cp <= 0x2DFF) return true;
    if (cp >= 0x3040 && cp <= 0x31FF) return true;
    if (cp >= 0x3400 && cp <= 0x9FFF) return true;
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true;
    if (cp >= 0xF900 && cp <= 0xFAFF) return true;
    if (cp >= 0xFF41 && cp <= 0xFFDC) return true;
    if (cp >= 0x20000 && cp <= 0x2EBEF) return true;
    return false;
}

bool is_unicode_letter(uint32_t cp) {
    return is_unicode_upper_or_title(cp) || is_unicode_lower_other_or_mod(cp);
}

bool is_letter_or_number(uint32_t cp) {
    return is_unicode_letter(cp) || is_unicode_number(cp);
}

bool is_upper_or_mark(uint32_t cp) {
    return is_unicode_upper_or_title(cp) || is_unicode_mark(cp);
}

bool is_lower_other_mod_or_mark(uint32_t cp) {
    return is_unicode_lower_other_or_mod(cp) || is_unicode_mark(cp);
}

// Streaming JSON reader for tokenizer.json
class TokJsonStream {
public:
    TokJsonStream(const char* data, size_t len) : data_(data), len_(len) {}

    void skip_ws() {
        while (pos_ < len_) {
            char c = data_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos_;
            else break;
        }
    }

    char peek() {
        skip_ws();
        return (pos_ < len_) ? data_[pos_] : '\0';
    }

    bool consume(char expected, std::string* err) {
        skip_ws();
        if (pos_ >= len_ || data_[pos_] != expected) {
            if (err) *err = std::string("Expected '") + expected + "' at byte " + std::to_string(pos_);
            return false;
        }
        ++pos_;
        return true;
    }

    bool parse_string(std::string& out, std::string* err) {
        skip_ws();
        if (pos_ >= len_ || data_[pos_] != '"') {
            if (err) *err = "Expected string at byte " + std::to_string(pos_);
            return false;
        }
        ++pos_;
        out.clear();

        size_t scan = pos_;
        while (scan < len_ && data_[scan] != '"' && data_[scan] != '\\') ++scan;
        if (scan < len_ && data_[scan] == '"') {
            out.assign(data_ + pos_, scan - pos_);
            pos_ = scan + 1;
            return true;
        }

        while (pos_ < len_) {
            char c = data_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= len_) {
                    if (err) *err = "Unterminated escape";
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
                        append_utf8_cp(out, cp);
                        break;
                    }
                    default:
                        if (err) *err = "Invalid JSON escape";
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        if (err) *err = "Unterminated string";
        return false;
    }

    bool parse_int64(int64_t& out, std::string* err) {
        skip_ws();
        size_t start = pos_;
        if (pos_ < len_ && data_[pos_] == '-') ++pos_;
        while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        if (pos_ == start) {
            if (err) *err = "Expected int at byte " + std::to_string(pos_);
            return false;
        }
        std::string tmp(data_ + start, pos_ - start);
        char* endp = nullptr;
        out = std::strtoll(tmp.c_str(), &endp, 10);
        if (endp != tmp.c_str() + tmp.size()) {
            if (err) *err = "Invalid integer: " + tmp;
            return false;
        }
        return true;
    }

    bool parse_bool(bool& out, std::string* err) {
        skip_ws();
        if (pos_ + 4 <= len_ && std::memcmp(data_ + pos_, "true", 4) == 0) {
            pos_ += 4;
            out = true;
            return true;
        }
        if (pos_ + 5 <= len_ && std::memcmp(data_ + pos_, "false", 5) == 0) {
            pos_ += 5;
            out = false;
            return true;
        }
        if (err) *err = "Expected bool at byte " + std::to_string(pos_);
        return false;
    }

    bool skip_value(std::string* err) {
        skip_ws();
        if (pos_ >= len_) {
            if (err) *err = "Unexpected EOF";
            return false;
        }
        char c = data_[pos_];
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy, err);
        }
        if (c == '{') {
            ++pos_;
            if (peek() == '}') { ++pos_; return true; }
            while (true) {
                std::string k;
                if (!parse_string(k, err)) return false;
                if (!consume(':', err)) return false;
                if (!skip_value(err)) return false;
                char next = peek();
                if (next == '}') { ++pos_; return true; }
                if (next != ',') {
                    if (err) *err = "Expected ',' or '}'";
                    return false;
                }
                ++pos_;
            }
        }
        if (c == '[') {
            ++pos_;
            if (peek() == ']') { ++pos_; return true; }
            while (true) {
                if (!skip_value(err)) return false;
                char next = peek();
                if (next == ']') { ++pos_; return true; }
                if (next != ',') {
                    if (err) *err = "Expected ',' or ']'";
                    return false;
                }
                ++pos_;
            }
        }
        if (c == 't' || c == 'f') { bool b; return parse_bool(b, err); }
        if (c == 'n') {
            if (pos_ + 4 <= len_ && std::memcmp(data_ + pos_, "null", 4) == 0) {
                pos_ += 4;
                return true;
            }
            if (err) *err = "Invalid null";
            return false;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            if (data_[pos_] == '-') ++pos_;
            while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
            if (pos_ < len_ && data_[pos_] == '.') {
                ++pos_;
                while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
            }
            if (pos_ < len_ && (data_[pos_] == 'e' || data_[pos_] == 'E')) {
                ++pos_;
                if (pos_ < len_ && (data_[pos_] == '+' || data_[pos_] == '-')) ++pos_;
                while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
            }
            return true;
        }
        if (err) *err = std::string("Unexpected char '") + c + "'";
        return false;
    }

private:
    const char* data_;
    size_t len_;
    size_t pos_ = 0;

    bool parse_hex4(uint32_t& cp, std::string* err) {
        if (pos_ + 4 > len_) {
            if (err) *err = "Truncated \\u escape";
            return false;
        }
        cp = 0;
        for (int i = 0; i < 4; ++i) {
            char c = data_[pos_++];
            cp <<= 4;
            if (c >= '0' && c <= '9') cp |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') cp |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') cp |= static_cast<uint32_t>(c - 'A' + 10);
            else {
                if (err) *err = "Invalid hex in \\u escape";
                return false;
            }
        }
        return true;
    }
};

// Match Inkling-2's pre-tokenizer regex on UTF-8 [p, end):
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// | \p{N}{1,3}
// | \ ?[^\s\p{L}\p{N}]+[\r\n/]*
// | \s*[\r\n]+
// | \s+(?!\S)
// | \s+
size_t match_contraction(const char* p, const char* end) {
    if (p + 2 <= end && p[0] == '\'') {
        char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(p[1])));
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (p + 3 <= end) {
            char c2 = static_cast<char>(std::tolower(static_cast<unsigned char>(p[2])));
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                return 3;
            }
        }
    }
    return 0;
}

size_t next_pretoken_len(const char* start, const char* end) {
    if (start >= end) return 0;

    auto try_word = [&](const char* q) -> size_t {
        // Branch 1 or 2 after optional prefix
        const char* p = q;
        const char* scan = p;
        uint32_t cp = next_utf8(scan, end);
        if (!is_unicode_letter(cp) && !is_unicode_mark(cp)) return 0;

        // Check if we have any upper/mark followed by lower/other/mod/mark, or upper+
        const char* cur = p;
        while (cur < end) {
            const char* nxt = cur;
            uint32_t c = next_utf8(nxt, end);
            if (!is_upper_or_mark(c)) break;
            cur = nxt;
        }
        bool had_upper = (cur > p);

        const char* lower_start = cur;
        while (cur < end) {
            const char* nxt = cur;
            uint32_t c = next_utf8(nxt, end);
            if (!is_lower_other_mod_or_mark(c)) break;
            cur = nxt;
        }
        bool had_lower = (cur > lower_start);

        if (!had_upper && !had_lower) return 0;
        cur += match_contraction(cur, end);
        return static_cast<size_t>(cur - start);
    };

    const char* p0 = start;
    uint32_t cp0 = next_utf8(p0, end);

    // Try branch 1/2 without optional prefix
    if (is_unicode_letter(cp0) || is_unicode_mark(cp0)) {
        size_t len = try_word(start);
        if (len > 0) return len;
    }

    // Try branch 1/2 with optional [^\r\n\p{L}\p{N}] prefix
    if (cp0 != '\r' && cp0 != '\n' && !is_letter_or_number(cp0) && p0 < end) {
        size_t len = try_word(p0);
        if (len > 0) return len;
    }

    // Branch 3: \p{N}{1,3}
    if (is_unicode_number(cp0)) {
        const char* cur = p0;
        for (int cnt = 1; cnt < 3 && cur < end; ++cnt) {
            const char* nxt = cur;
            uint32_t c = next_utf8(nxt, end);
            if (!is_unicode_number(c)) break;
            cur = nxt;
        }
        return static_cast<size_t>(cur - start);
    }

    // Branch 4: ' ?' [^\s\p{L}\p{N}]+ [\r\n/]*
    {
        const char* cur = start;
        bool has_space = (*cur == ' ');
        if (has_space) ++cur;
        const char* sym_start = cur;
        while (cur < end) {
            const char* nxt = cur;
            uint32_t c = next_utf8(nxt, end);
            if (is_unicode_ws(c) || is_letter_or_number(c)) break;
            cur = nxt;
        }
        if (cur > sym_start) {
            while (cur < end && (*cur == '\r' || *cur == '\n' || *cur == '/')) ++cur;
            return static_cast<size_t>(cur - start);
        }
    }

    // Branch 5, 6, 7: whitespace rules
    if (is_unicode_ws(cp0)) {
        // Scan contiguous whitespace
        const char* cur = start;
        const char* last_nl_end = nullptr;
        while (cur < end) {
            const char* nxt = cur;
            uint32_t c = next_utf8(nxt, end);
            if (!is_unicode_ws(c)) break;
            cur = nxt;
            if (c == '\r' || c == '\n') last_nl_end = cur;
        }
        // \s*[\r\n]+
        if (last_nl_end != nullptr) {
            return static_cast<size_t>(last_nl_end - start);
        }
        // \s+(?!\S)
        if (cur == end) {
            return static_cast<size_t>(cur - start);
        }
        // Multiple spaces before non-whitespace: leave the final space for the next token!
        const char* prev = start;
        const char* probe = start;
        while (probe < cur) {
            prev = probe;
            next_utf8(probe, cur);
        }
        if (prev > start) {
            return static_cast<size_t>(prev - start);
        }
        return static_cast<size_t>(cur - start);
    }

    // Fallback single codepoint
    return static_cast<size_t>(p0 - start);
}

std::string normalize_effort(const std::string& eff) {
    if (eff == "none" || eff == "0" || eff == "0.0") return "0";
    if (eff == "minimal") return "0.1";
    if (eff == "low") return "0.2";
    if (eff == "medium") return "0.7";
    if (eff == "high") return "0.9";
    if (eff == "xhigh" || eff == "max") return "0.99";
    return eff;
}

} // namespace

// ============================================================================
// StreamingDetokenizer
// ============================================================================

std::string StreamingDetokenizer::push_bytes(const std::string& bytes) {
    pending_bytes_.append(bytes);
    std::string out;
    size_t i = 0;
    const size_t n = pending_bytes_.size();
    while (i < n) {
        uint8_t b0 = static_cast<uint8_t>(pending_bytes_[i]);
        size_t need = 1;
        if (b0 < 0x80) need = 1;
        else if ((b0 & 0xE0) == 0xC0) need = 2;
        else if ((b0 & 0xF0) == 0xE0) need = 3;
        else if ((b0 & 0xF8) == 0xF0) need = 4;
        else {
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (i + need > n) break;
        bool valid = true;
        for (size_t k = 1; k < need; ++k) {
            if ((static_cast<uint8_t>(pending_bytes_[i + k]) & 0xC0) != 0x80) {
                valid = false;
                break;
            }
        }
        if (valid) {
            out.append(pending_bytes_, i, need);
            i += need;
        } else {
            out.append("\xEF\xBF\xBD");
            ++i;
        }
    }
    pending_bytes_.erase(0, i);
    return out;
}

std::string StreamingDetokenizer::flush() {
    std::string out;
    if (!pending_bytes_.empty()) {
        out = "\xEF\xBF\xBD";
        pending_bytes_.clear();
    }
    return out;
}

// ============================================================================
// InklingTokenizer
// ============================================================================

void InklingTokenizer::init_byte_level_tables() {
    std::vector<int> bs;
    for (int b = 33; b <= 126; ++b) bs.push_back(b);
    for (int b = 161; b <= 172; ++b) bs.push_back(b);
    for (int b = 174; b <= 255; ++b) bs.push_back(b);

    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }

    cp_to_byte_.clear();
    for (size_t i = 0; i < bs.size(); ++i) {
        uint8_t byte_val = static_cast<uint8_t>(bs[i]);
        uint32_t cp = static_cast<uint32_t>(cs[i]);
        byte_to_cp_[byte_val].clear();
        append_utf8_cp(byte_to_cp_[byte_val], cp);
        cp_to_byte_[cp] = byte_val;
    }
}

bool InklingTokenizer::load(const std::string& tokenizer_json_path,
                            const std::string& tokenizer_config_path,
                            std::string* err) {
    loaded_ = false;
    id_to_token_.clear();
    is_special_.clear();
    token_to_id_.clear();
    added_tokens_.clear();
    sorted_added_tokens_.clear();
    merge_ranks_.clear();
    bpe_cache_.clear();
    init_byte_level_tables();

    std::ifstream ifs(tokenizer_json_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open tokenizer.json: " + tokenizer_json_path;
        return false;
    }
    std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::string buf(static_cast<size_t>(sz), '\0');
    if (sz > 0 && !ifs.read(buf.data(), sz)) {
        if (err) *err = "Failed to read tokenizer.json: " + tokenizer_json_path;
        return false;
    }

    TokJsonStream js(buf.data(), buf.size());
    if (!js.consume('{', err)) return false;

    std::vector<std::pair<std::string, std::string>> raw_merges;

    if (js.peek() != '}') {
        while (true) {
            std::string root_key;
            if (!js.parse_string(root_key, err)) return false;
            if (!js.consume(':', err)) return false;

            if (root_key == "added_tokens") {
                if (!js.consume('[', err)) return false;
                if (js.peek() != ']') {
                    while (true) {
                        if (!js.consume('{', err)) return false;
                        AddedToken at;
                        if (js.peek() != '}') {
                            while (true) {
                                std::string ak;
                                if (!js.parse_string(ak, err)) return false;
                                if (!js.consume(':', err)) return false;
                                if (ak == "id") {
                                    int64_t v = -1;
                                    if (!js.parse_int64(v, err)) return false;
                                    at.id = static_cast<int32_t>(v);
                                } else if (ak == "content") {
                                    if (!js.parse_string(at.content, err)) return false;
                                } else if (ak == "special") {
                                    if (!js.parse_bool(at.special, err)) return false;
                                } else if (ak == "lstrip") {
                                    if (!js.parse_bool(at.lstrip, err)) return false;
                                } else if (ak == "rstrip") {
                                    if (!js.parse_bool(at.rstrip, err)) return false;
                                } else if (ak == "single_word") {
                                    if (!js.parse_bool(at.single_word, err)) return false;
                                } else {
                                    if (!js.skip_value(err)) return false;
                                }
                                char nxt = js.peek();
                                if (nxt == '}') { js.consume('}', err); break; }
                                if (!js.consume(',', err)) return false;
                            }
                        } else {
                            js.consume('}', err);
                        }
                        if (at.id >= 0 && !at.content.empty()) {
                            added_tokens_.push_back(std::move(at));
                        }
                        char nxt = js.peek();
                        if (nxt == ']') { js.consume(']', err); break; }
                        if (!js.consume(',', err)) return false;
                    }
                } else {
                    js.consume(']', err);
                }
            } else if (root_key == "model") {
                if (!js.consume('{', err)) return false;
                if (js.peek() != '}') {
                    while (true) {
                        std::string mk;
                        if (!js.parse_string(mk, err)) return false;
                        if (!js.consume(':', err)) return false;

                        if (mk == "vocab") {
                            if (!js.consume('{', err)) return false;
                            token_to_id_.reserve(210000);
                            if (js.peek() != '}') {
                                while (true) {
                                    std::string tok;
                                    int64_t id = 0;
                                    if (!js.parse_string(tok, err)) return false;
                                    if (!js.consume(':', err)) return false;
                                    if (!js.parse_int64(id, err)) return false;
                                    if (id >= 0) {
                                        if (static_cast<size_t>(id) >= id_to_token_.size()) {
                                            id_to_token_.resize(static_cast<size_t>(id) + 1);
                                            is_special_.resize(static_cast<size_t>(id) + 1, 0);
                                        }
                                        id_to_token_[static_cast<size_t>(id)] = tok;
                                        token_to_id_[std::move(tok)] = static_cast<int32_t>(id);
                                    }
                                    char nxt = js.peek();
                                    if (nxt == '}') { js.consume('}', err); break; }
                                    if (!js.consume(',', err)) return false;
                                }
                            } else {
                                js.consume('}', err);
                            }
                        } else if (mk == "merges") {
                            if (!js.consume('[', err)) return false;
                            raw_merges.reserve(430000);
                            if (js.peek() != ']') {
                                while (true) {
                                    char elem = js.peek();
                                    std::string a, b;
                                    if (elem == '[') {
                                        js.consume('[', err);
                                        if (!js.parse_string(a, err)) return false;
                                        if (!js.consume(',', err)) return false;
                                        if (!js.parse_string(b, err)) return false;
                                        if (!js.consume(']', err)) return false;
                                    } else {
                                        std::string line;
                                        if (!js.parse_string(line, err)) return false;
                                        size_t sp = line.find(' ');
                                        if (sp != std::string::npos) {
                                            a = line.substr(0, sp);
                                            b = line.substr(sp + 1);
                                        }
                                    }
                                    if (!a.empty() && !b.empty()) {
                                        raw_merges.emplace_back(std::move(a), std::move(b));
                                    }
                                    char nxt = js.peek();
                                    if (nxt == ']') { js.consume(']', err); break; }
                                    if (!js.consume(',', err)) return false;
                                }
                            } else {
                                js.consume(']', err);
                            }
                        } else {
                            if (!js.skip_value(err)) return false;
                        }

                        char nxt = js.peek();
                        if (nxt == '}') { js.consume('}', err); break; }
                        if (!js.consume(',', err)) return false;
                    }
                } else {
                    js.consume('}', err);
                }
            } else {
                if (!js.skip_value(err)) return false;
            }

            char nxt = js.peek();
            if (nxt == '}') { js.consume('}', err); break; }
            if (!js.consume(',', err)) return false;
        }
    }

    // Install added tokens into vocab tables
    for (const auto& at : added_tokens_) {
        if (static_cast<size_t>(at.id) >= id_to_token_.size()) {
            id_to_token_.resize(static_cast<size_t>(at.id) + 1);
            is_special_.resize(static_cast<size_t>(at.id) + 1, 0);
        }
        id_to_token_[static_cast<size_t>(at.id)] = at.content;
        is_special_[static_cast<size_t>(at.id)] = at.special ? 1 : 0;
        token_to_id_[at.content] = at.id;
    }

    sorted_added_tokens_ = added_tokens_;
    std::sort(sorted_added_tokens_.begin(), sorted_added_tokens_.end(),
              [](const AddedToken& x, const AddedToken& y) {
                  return x.content.size() > y.content.size();
              });

    // Build merge rank table keyed by (id_a << 32) | id_b
    merge_ranks_.reserve(raw_merges.size());
    for (size_t rank = 0; rank < raw_merges.size(); ++rank) {
        auto ita = token_to_id_.find(raw_merges[rank].first);
        auto itb = token_to_id_.find(raw_merges[rank].second);
        if (ita != token_to_id_.end() && itb != token_to_id_.end()) {
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ita->second)) << 32) |
                           static_cast<uint32_t>(itb->second);
            merge_ranks_.emplace(key, static_cast<int32_t>(rank));
        }
    }

    // Update stop IDs if present
    eos_token_id_ = token_to_id("<|content_model_end_sampling|>");
    if (eos_token_id_ < 0) eos_token_id_ = 200006;
    pad_token_id_ = token_to_id("<|endoftext|>");
    if (pad_token_id_ < 0) pad_token_id_ = 199999;
    stop_ids_.clear();
    stop_ids_.push_back(eos_token_id_);
    if (pad_token_id_ != eos_token_id_) stop_ids_.push_back(pad_token_id_);
    (void)tokenizer_config_path;

    loaded_ = !id_to_token_.empty();
    if (!loaded_ && err) *err = "Loaded empty vocabulary from " + tokenizer_json_path;
    return loaded_;
}

int32_t InklingTokenizer::token_to_id(const std::string& token) const {
    auto it = token_to_id_.find(token);
    return (it != token_to_id_.end()) ? it->second : -1;
}

const std::string& InklingTokenizer::id_to_token(int32_t id) const {
    static const std::string kEmpty;
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return kEmpty;
    return id_to_token_[static_cast<size_t>(id)];
}

bool InklingTokenizer::is_special_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= is_special_.size()) return false;
    return is_special_[static_cast<size_t>(id)] != 0;
}

std::vector<int32_t> InklingTokenizer::bpe_encode_chunk(const std::string& raw_bytes) const {
    if (raw_bytes.empty()) return {};
    auto cit = bpe_cache_.find(raw_bytes);
    if (cit != bpe_cache_.end()) return cit->second;

    std::string mapped;
    mapped.reserve(raw_bytes.size() * 2);
    std::vector<int32_t> ids;
    ids.reserve(raw_bytes.size());

    for (unsigned char uc : raw_bytes) {
        const std::string& cp_str = byte_to_cp_[uc];
        mapped.append(cp_str);
        int32_t tid = token_to_id(cp_str);
        if (tid >= 0) ids.push_back(tid);
    }

    if (ids.size() <= 1) {
        if (bpe_cache_.size() < 65536) bpe_cache_[raw_bytes] = ids;
        return ids;
    }

    while (ids.size() >= 2) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_idx = ids.size();
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ids[i])) << 32) |
                           static_cast<uint32_t>(ids[i + 1]);
            auto mit = merge_ranks_.find(key);
            if (mit != merge_ranks_.end() && mit->second < best_rank) {
                best_rank = mit->second;
                best_idx = i;
            }
        }
        if (best_idx == ids.size()) break;

        std::string merged = id_to_token_[static_cast<size_t>(ids[best_idx])] +
                             id_to_token_[static_cast<size_t>(ids[best_idx + 1])];
        int32_t merged_id = token_to_id(merged);
        if (merged_id < 0) break;
        ids[best_idx] = merged_id;
        ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    if (bpe_cache_.size() < 65536) bpe_cache_[raw_bytes] = ids;
    return ids;
}

void InklingTokenizer::encode_plain_segment(const std::string& seg, std::vector<int32_t>& out) const {
    const char* p = seg.data();
    const char* end = p + seg.size();
    while (p < end) {
        size_t len = next_pretoken_len(p, end);
        if (len == 0) len = 1;
        std::vector<int32_t> chunk_ids = bpe_encode_chunk(std::string(p, len));
        out.insert(out.end(), chunk_ids.begin(), chunk_ids.end());
        p += len;
    }
}

std::vector<int32_t> InklingTokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> out;
    if (!loaded_ || text.empty()) return out;

    if (!parse_special || sorted_added_tokens_.empty()) {
        encode_plain_segment(text, out);
        return out;
    }

    size_t pos = 0;
    size_t plain_start = 0;
    while (pos < text.size()) {
        const AddedToken* matched = nullptr;
        for (const auto& at : sorted_added_tokens_) {
            if (pos + at.content.size() <= text.size() &&
                text.compare(pos, at.content.size(), at.content) == 0) {
                matched = &at;
                break;
            }
        }
        if (matched) {
            if (pos > plain_start) {
                encode_plain_segment(text.substr(plain_start, pos - plain_start), out);
            }
            out.push_back(matched->id);
            pos += matched->content.size();
            plain_start = pos;
        } else {
            ++pos;
        }
    }
    if (plain_start < text.size()) {
        encode_plain_segment(text.substr(plain_start), out);
    }
    return out;
}

std::string InklingTokenizer::decode_token_bytes(int32_t id, bool skip_special_tokens) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return "";
    if (skip_special_tokens && is_special_[static_cast<size_t>(id)]) return "";
    const std::string& tok = id_to_token_[static_cast<size_t>(id)];
    std::string bytes;
    bytes.reserve(tok.size());
    const char* p = tok.data();
    const char* end = p + tok.size();
    while (p < end) {
        uint32_t cp = next_utf8(p, end);
        auto it = cp_to_byte_.find(cp);
        if (it != cp_to_byte_.end()) {
            bytes.push_back(static_cast<char>(it->second));
        } else {
            append_utf8_cp(bytes, cp);
        }
    }
    return bytes;
}

std::string InklingTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    StreamingDetokenizer detok;
    std::string out;
    for (int32_t id : ids) {
        out.append(detok.push_bytes(decode_token_bytes(id, skip_special_tokens)));
    }
    out.append(detok.flush());
    return out;
}

std::string InklingTokenizer::format_chat(const std::vector<ChatMessage>& messages,
                                          const std::string& reasoning_effort) const {
    std::string effort = normalize_effort(reasoning_effort);
    auto emit_effort = [&]() {
        return std::string("<|message_system|><|content_text|>Thinking effort level: ") +
               effort + "<|end_message|>";
    };

    std::string out;
    bool effort_emitted = false;
    for (const auto& msg : messages) {
        if (!effort_emitted && msg.role != "system") {
            out += emit_effort();
            effort_emitted = true;
        }
        std::string rtok;
        if (msg.role == "user") rtok = "<|message_user|>";
        else if (msg.role == "assistant") rtok = "<|message_model|>";
        else if (msg.role == "system") rtok = "<|message_system|>";
        else if (msg.role == "tool") rtok = "<|message_tool|>";
        else rtok = "<|message_user|>";

        if (!msg.content.empty() || msg.role != "assistant") {
            out += rtok + "<|content_text|>" + msg.content + "<|end_message|>";
        }
        if (msg.role == "assistant") {
            out += "<|content_model_end_sampling|>";
        }
    }
    if (!effort_emitted) {
        out += emit_effort();
    }
    return out;
}

std::vector<int32_t> InklingTokenizer::encode_chat(const std::vector<ChatMessage>& messages,
                                                   const std::string& reasoning_effort) const {
    return encode(format_chat(messages, reasoning_effort), true);
}

} // namespace inkling
