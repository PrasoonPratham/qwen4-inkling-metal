#include "qwen4/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace qwen4 {

namespace {

// Decode one UTF-8 codepoint from [p, end), advancing p. Returns 0xFFFD on invalid byte.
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
        cp == 0x202F || cp == 0x205F || cp == 0x3000) {
        return true;
    }
    if (cp >= 0x2000 && cp <= 0x200A) return true;
    return false;
}

bool is_unicode_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp == 0x00B2 || cp == 0x00B3 || cp == 0x00B9 || (cp >= 0x00BC && cp <= 0x00BE)) return true;
    if (cp >= 0x0660 && cp <= 0x0669) return true; // Arabic-Indic
    if (cp >= 0x06F0 && cp <= 0x06F9) return true; // Extended Arabic-Indic
    if (cp >= 0x0966 && cp <= 0x096F) return true; // Devanagari
    if (cp >= 0x2150 && cp <= 0x218B) return true; // Number Forms
    if (cp >= 0xFF10 && cp <= 0xFF19) return true; // Fullwidth digits
    return false;
}

bool is_unicode_mark(uint32_t cp) {
    if (cp < 0x0300) return false;
    if (cp >= 0x0300 && cp <= 0x036F) return true; // Combining Diacritical Marks
    if (cp >= 0x0483 && cp <= 0x0489) return true; // Cyrillic combining
    if (cp >= 0x0591 && cp <= 0x05BD) return true; // Hebrew marks
    if (cp >= 0x0610 && cp <= 0x061A) return true; // Arabic marks
    if (cp >= 0x064B && cp <= 0x065F) return true;
    if (cp == 0x0670) return true;
    if (cp >= 0x0900 && cp <= 0x0903) return true; // Devanagari signs
    if (cp >= 0x093A && cp <= 0x094F) return true;
    if (cp >= 0x0E31 && cp <= 0x0E3A) return true; // Thai marks
    if (cp >= 0x0E47 && cp <= 0x0E4E) return true;
    if (cp >= 0x1AB0 && cp <= 0x1AFF) return true;
    if (cp >= 0x1DC0 && cp <= 0x1DFF) return true;
    if (cp >= 0x20D0 && cp <= 0x20FF) return true;
    if (cp >= 0xFE00 && cp <= 0xFE0F) return true; // Variation Selectors
    if (cp >= 0xFE20 && cp <= 0xFE2F) return true; // Combining Half Marks
    if (cp >= 0xE0100 && cp <= 0xE01EF) return true;
    return false;
}

bool is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;
    if (is_unicode_mark(cp)) return false;
    if (cp >= 0x00C0 && cp <= 0x02AF && cp != 0x00D7 && cp != 0x00F7) return true; // Latin Ext
    if (cp >= 0x0370 && cp <= 0x052F) return true; // Greek, Cyrillic
    if (cp >= 0x0530 && cp <= 0x08FF) return true; // Armenian, Hebrew, Arabic, Syriac
    if (cp >= 0x0900 && cp <= 0x1FFF) return true; // Indic, SE Asian, Georgian, Latin Ext Add
    if (cp >= 0x2C00 && cp <= 0x2DFF) return true; // Glagolitic, Latin Ext-C
    if (cp >= 0x3040 && cp <= 0x30FF) return true; // Hiragana, Katakana
    if (cp >= 0x3100 && cp <= 0x31FF) return true; // Bopomofo, Hangul Compat
    if (cp >= 0x3400 && cp <= 0x4DBF) return true; // CJK Ext A
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true; // CJK Unified Ideographs
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true; // Hangul Syllables
    if (cp >= 0xF900 && cp <= 0xFAFF) return true; // CJK Compat Ideographs
    if (cp >= 0xFF21 && cp <= 0xFF3A) return true; // Fullwidth A-Z
    if (cp >= 0xFF41 && cp <= 0xFF5A) return true; // Fullwidth a-z
    if (cp >= 0xFF66 && cp <= 0xFFDC) return true; // Halfwidth Katakana / Hangul
    if (cp >= 0x20000 && cp <= 0x2EBEF) return true; // CJK Ext B-F
    return false;
}

bool is_letter_or_mark(uint32_t cp) {
    return is_unicode_letter(cp) || is_unicode_mark(cp);
}

// Fast streaming JSON reader tailored for large tokenizer.json files without building a 250k-node DOM.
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

        // Fast path when no escapes are present
        size_t scan = pos_;
        while (scan < len_ && data_[scan] != '"' && data_[scan] != '\\') {
            ++scan;
        }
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
        if (err) *err = "Unterminated JSON string";
        return false;
    }

    bool parse_int64(int64_t& out, std::string* err) {
        skip_ws();
        size_t start = pos_;
        if (pos_ < len_ && data_[pos_] == '-') ++pos_;
        while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        if (pos_ == start) {
            if (err) *err = "Expected integer at byte " + std::to_string(pos_);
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
            if (err) *err = "Unexpected EOF skipping value";
            return false;
        }
        char c = data_[pos_];
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy, err);
        }
        if (c == '{') {
            ++pos_;
            if (peek() == '}') {
                ++pos_;
                return true;
            }
            while (true) {
                std::string k;
                if (!parse_string(k, err)) return false;
                if (!consume(':', err)) return false;
                if (!skip_value(err)) return false;
                char next = peek();
                if (next == '}') {
                    ++pos_;
                    return true;
                }
                if (next != ',') {
                    if (err) *err = "Expected ',' or '}' while skipping object";
                    return false;
                }
                ++pos_;
            }
        }
        if (c == '[') {
            ++pos_;
            if (peek() == ']') {
                ++pos_;
                return true;
            }
            while (true) {
                if (!skip_value(err)) return false;
                char next = peek();
                if (next == ']') {
                    ++pos_;
                    return true;
                }
                if (next != ',') {
                    if (err) *err = "Expected ',' or ']' while skipping array";
                    return false;
                }
                ++pos_;
            }
        }
        if (c == 't') {
            bool b;
            return parse_bool(b, err);
        }
        if (c == 'f') {
            bool b;
            return parse_bool(b, err);
        }
        if (c == 'n') {
            if (pos_ + 4 <= len_ && std::memcmp(data_ + pos_, "null", 4) == 0) {
                pos_ += 4;
                return true;
            }
            if (err) *err = "Invalid null literal";
            return false;
        }
        // Number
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
        if (err) *err = std::string("Unexpected token '") + c + "'";
        return false;
    }

private:
    bool parse_hex4(uint32_t& val, std::string* err) {
        if (pos_ + 4 > len_) {
            if (err) *err = "Incomplete \\u escape";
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
                if (err) *err = "Invalid hex in \\u escape";
                return false;
            }
        }
        return true;
    }

    const char* data_;
    size_t len_;
    size_t pos_ = 0;
};

int expected_utf8_len(uint8_t lead) {
    if (lead < 0x80) return 1;
    if ((lead & 0xE0) == 0xC0) return (lead >= 0xC2) ? 2 : 0;
    if ((lead & 0xF0) == 0xE0) return 3;
    if ((lead & 0xF8) == 0xF0) return (lead <= 0xF4) ? 4 : 0;
    return 0;
}

} // namespace

std::string StreamingDetokenizer::push_bytes(const std::string& bytes) {
    pending_bytes_.append(bytes);
    std::string out;
    size_t i = 0;
    const size_t n = pending_bytes_.size();

    while (i < n) {
        uint8_t b = static_cast<uint8_t>(pending_bytes_[i]);
        int need = expected_utf8_len(b);
        if (need == 0) {
            // Invalid lead byte -> emit U+FFFD and advance 1
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (i + static_cast<size_t>(need) > n) {
            // Incomplete sequence at end of buffer; keep in pending_bytes_
            break;
        }
        bool valid_cont = true;
        for (int k = 1; k < need; ++k) {
            if ((static_cast<uint8_t>(pending_bytes_[i + static_cast<size_t>(k)]) & 0xC0) != 0x80) {
                valid_cont = false;
                break;
            }
        }
        if (!valid_cont) {
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        out.append(pending_bytes_, i, static_cast<size_t>(need));
        i += static_cast<size_t>(need);
    }

    if (i > 0) {
        pending_bytes_.erase(0, i);
    }
    return out;
}

std::string StreamingDetokenizer::flush() {
    if (pending_bytes_.empty()) return {};
    std::string out;
    // Any leftover incomplete bytes become U+FFFD
    out.append("\xEF\xBF\xBD");
    pending_bytes_.clear();
    return out;
}

void BpeTokenizer::init_byte_tables() {
    cp_to_byte_.clear();
    uint32_t extra = 0;
    for (uint32_t b = 0; b < 256; ++b) {
        bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        uint32_t cp = printable ? b : (256 + extra++);
        byte_to_piece_[b].clear();
        append_utf8_cp(byte_to_piece_[b], cp);
        cp_to_byte_[cp] = static_cast<uint8_t>(b);
        byte_to_id_[b] = -1;
    }
}

void BpeTokenizer::build_added_trie() {
    added_trie_.clear();
    added_trie_.push_back(TrieNode{});
    for (size_t idx = 0; idx < added_tokens_.size(); ++idx) {
        const std::string& tok = added_tokens_[idx].content;
        if (tok.empty()) continue;
        uint32_t node = 0;
        for (uint8_t c : tok) {
            auto it = added_trie_[node].next.find(c);
            if (it == added_trie_[node].next.end()) {
                uint32_t next_idx = static_cast<uint32_t>(added_trie_.size());
                added_trie_.push_back(TrieNode{});
                added_trie_[node].next[c] = next_idx;
                node = next_idx;
            } else {
                node = it->second;
            }
        }
        added_trie_[node].added_idx = static_cast<int32_t>(idx);
    }
}

bool BpeTokenizer::load(const std::string& tokenizer_json_path,
                        const std::string& tokenizer_config_path,
                        std::string* err) {
    loaded_ = false;
    id_to_token_.clear();
    id_to_raw_bytes_.clear();
    token_to_id_.clear();
    merges_.clear();
    added_tokens_.clear();
    special_ids_.clear();
    stop_ids_.clear();
    bos_id_ = -1;
    eos_id_ = -1;
    split_digits_individually_ = true;

    init_byte_tables();

    std::ifstream ifs(tokenizer_json_path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "Failed to open tokenizer.json: " + tokenizer_json_path;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string content = ss.str();

    TokJsonStream js(content.data(), content.size());
    if (!js.consume('{', err)) return false;

    std::vector<std::pair<std::string, std::string>> raw_merges;

    if (js.peek() != '}') {
        while (true) {
            std::string top_key;
            if (!js.parse_string(top_key, err)) return false;
            if (!js.consume(':', err)) return false;

            if (top_key == "added_tokens") {
                if (!js.consume('[', err)) return false;
                if (js.peek() != ']') {
                    while (true) {
                        if (!js.consume('{', err)) return false;
                        AddedToken at;
                        if (js.peek() != '}') {
                            while (true) {
                                std::string k;
                                if (!js.parse_string(k, err)) return false;
                                if (!js.consume(':', err)) return false;
                                if (k == "id") {
                                    int64_t v = -1;
                                    if (!js.parse_int64(v, err)) return false;
                                    at.id = static_cast<int32_t>(v);
                                } else if (k == "content") {
                                    if (!js.parse_string(at.content, err)) return false;
                                } else if (k == "special") {
                                    if (!js.parse_bool(at.special, err)) return false;
                                } else if (k == "lstrip") {
                                    if (!js.parse_bool(at.lstrip, err)) return false;
                                } else if (k == "rstrip") {
                                    if (!js.parse_bool(at.rstrip, err)) return false;
                                } else if (k == "single_word") {
                                    if (!js.parse_bool(at.single_word, err)) return false;
                                } else {
                                    if (!js.skip_value(err)) return false;
                                }
                                if (js.peek() == '}') {
                                    js.consume('}', err);
                                    break;
                                }
                                if (!js.consume(',', err)) return false;
                            }
                        } else {
                            js.consume('}', err);
                        }
                        if (at.id >= 0 && !at.content.empty()) {
                            added_tokens_.push_back(std::move(at));
                        }
                        if (js.peek() == ']') {
                            js.consume(']', err);
                            break;
                        }
                        if (!js.consume(',', err)) return false;
                    }
                } else {
                    js.consume(']', err);
                }
            } else if (top_key == "model") {
                if (!js.consume('{', err)) return false;
                if (js.peek() != '}') {
                    while (true) {
                        std::string mk;
                        if (!js.parse_string(mk, err)) return false;
                        if (!js.consume(':', err)) return false;
                        if (mk == "vocab") {
                            if (!js.consume('{', err)) return false;
                            if (js.peek() != '}') {
                                while (true) {
                                    std::string tok;
                                    int64_t id64 = -1;
                                    if (!js.parse_string(tok, err)) return false;
                                    if (!js.consume(':', err)) return false;
                                    if (!js.parse_int64(id64, err)) return false;
                                    int32_t id = static_cast<int32_t>(id64);
                                    if (id >= 0) {
                                        if (static_cast<size_t>(id) >= id_to_token_.size()) {
                                            id_to_token_.resize(static_cast<size_t>(id) + 1);
                                        }
                                        id_to_token_[static_cast<size_t>(id)] = tok;
                                        token_to_id_.emplace(std::move(tok), id);
                                    }
                                    if (js.peek() == '}') {
                                        js.consume('}', err);
                                        break;
                                    }
                                    if (!js.consume(',', err)) return false;
                                }
                            } else {
                                js.consume('}', err);
                            }
                        } else if (mk == "merges") {
                            if (!js.consume('[', err)) return false;
                            if (js.peek() != ']') {
                                while (true) {
                                    char c = js.peek();
                                    if (c == '"') {
                                        std::string m;
                                        if (!js.parse_string(m, err)) return false;
                                        size_t sp = m.find(' ');
                                        if (sp != std::string::npos) {
                                            raw_merges.emplace_back(m.substr(0, sp), m.substr(sp + 1));
                                        }
                                    } else if (c == '[') {
                                        // Newer HF tokenizers format: ["a", "b"]
                                        js.consume('[', err);
                                        std::string a, b;
                                        if (!js.parse_string(a, err)) return false;
                                        if (!js.consume(',', err)) return false;
                                        if (!js.parse_string(b, err)) return false;
                                        if (!js.consume(']', err)) return false;
                                        raw_merges.emplace_back(std::move(a), std::move(b));
                                    } else {
                                        if (!js.skip_value(err)) return false;
                                    }
                                    if (js.peek() == ']') {
                                        js.consume(']', err);
                                        break;
                                    }
                                    if (!js.consume(',', err)) return false;
                                }
                            } else {
                                js.consume(']', err);
                            }
                        } else {
                            if (!js.skip_value(err)) return false;
                        }
                        if (js.peek() == '}') {
                            js.consume('}', err);
                            break;
                        }
                        if (!js.consume(',', err)) return false;
                    }
                } else {
                    js.consume('}', err);
                }
            } else {
                if (!js.skip_value(err)) return false;
            }

            if (js.peek() == '}') {
                js.consume('}', err);
                break;
            }
            if (!js.consume(',', err)) return false;
        }
    } else {
        js.consume('}', err);
    }

    // Ensure added_tokens are also registered in id_to_token_ / token_to_id_
    for (const auto& at : added_tokens_) {
        if (at.id >= 0) {
            if (static_cast<size_t>(at.id) >= id_to_token_.size()) {
                id_to_token_.resize(static_cast<size_t>(at.id) + 1);
            }
            id_to_token_[static_cast<size_t>(at.id)] = at.content;
            token_to_id_[at.content] = at.id;
            if (at.special) {
                special_ids_.insert(at.id);
            }
        }
    }

    // Build byte -> id lookup
    for (int b = 0; b < 256; ++b) {
        auto it = token_to_id_.find(byte_to_piece_[b]);
        if (it != token_to_id_.end()) {
            byte_to_id_[b] = it->second;
        }
    }

    // Build pair -> (rank, merged_id) table
    merges_.reserve(raw_merges.size());
    for (uint32_t rank = 0; rank < static_cast<uint32_t>(raw_merges.size()); ++rank) {
        const auto& [a, b] = raw_merges[rank];
        auto it_a = token_to_id_.find(a);
        auto it_b = token_to_id_.find(b);
        if (it_a == token_to_id_.end() || it_b == token_to_id_.end()) continue;
        auto it_ab = token_to_id_.find(a + b);
        if (it_ab == token_to_id_.end()) continue;
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(it_a->second)) << 32) |
                       static_cast<uint32_t>(it_b->second);
        merges_.emplace(key, MergeInfo{rank, it_ab->second});
    }

    // Precompute inverse byte-level mapping for O(1) decode
    id_to_raw_bytes_.resize(id_to_token_.size());
    for (size_t id = 0; id < id_to_token_.size(); ++id) {
        if (special_ids_.count(static_cast<int32_t>(id))) {
            id_to_raw_bytes_[id] = id_to_token_[id];
            continue;
        }
        const std::string& piece = id_to_token_[id];
        std::string raw;
        raw.reserve(piece.size());
        const char* p = piece.data();
        const char* end = p + piece.size();
        while (p < end) {
            uint32_t cp = next_utf8(p, end);
            auto it = cp_to_byte_.find(cp);
            if (it != cp_to_byte_.end()) {
                raw.push_back(static_cast<char>(it->second));
            } else {
                append_utf8_cp(raw, cp);
            }
        }
        id_to_raw_bytes_[id] = std::move(raw);
    }

    build_added_trie();

    // Detect standard Qwen special tokens
    if (int32_t id = token_to_id("<|endoftext|>"); id >= 0) {
        eos_id_ = id;
        stop_ids_.push_back(id);
    }
    if (int32_t id = token_to_id("<|im_end|>"); id >= 0) {
        eos_id_ = id;
        stop_ids_.push_back(id);
    }
    // Optional tokenizer_config.json inspection (for bos/eos overrides)
    if (!tokenizer_config_path.empty()) {
        std::ifstream tc_ifs(tokenizer_config_path, std::ios::binary);
        if (tc_ifs) {
            std::ostringstream tcss;
            tcss << tc_ifs.rdbuf();
            std::string tcc = tcss.str();
            // Quick lookup for eos_token / bos_token strings if present
            auto extract_str_field = [&](const char* key) -> std::string {
                std::string pat = std::string("\"") + key + "\"";
                size_t kpos = tcc.find(pat);
                if (kpos == std::string::npos) return {};
                size_t colon = tcc.find(':', kpos + pat.size());
                if (colon == std::string::npos) return {};
                size_t q1 = tcc.find('"', colon + 1);
                if (q1 == std::string::npos) return {};
                size_t q2 = tcc.find('"', q1 + 1);
                if (q2 == std::string::npos) return {};
                return tcc.substr(q1 + 1, q2 - q1 - 1);
            };
            std::string eos_str = extract_str_field("eos_token");
            if (!eos_str.empty()) {
                int32_t id = token_to_id(eos_str);
                if (id >= 0) {
                    eos_id_ = id;
                    if (std::find(stop_ids_.begin(), stop_ids_.end(), id) == stop_ids_.end()) {
                        stop_ids_.push_back(id);
                    }
                }
            }
            std::string bos_str = extract_str_field("bos_token");
            if (!bos_str.empty()) {
                int32_t id = token_to_id(bos_str);
                if (id >= 0) bos_id_ = id;
            }
        }
    }

    loaded_ = !id_to_token_.empty();
    if (!loaded_ && err) {
        *err = "Loaded empty vocabulary from " + tokenizer_json_path;
    }
    return loaded_;
}

int32_t BpeTokenizer::token_to_id(const std::string& token) const {
    auto it = token_to_id_.find(token);
    return (it != token_to_id_.end()) ? it->second : -1;
}

const std::string& BpeTokenizer::id_to_token(int32_t id) const {
    static const std::string kEmpty;
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return kEmpty;
    return id_to_token_[static_cast<size_t>(id)];
}

bool BpeTokenizer::is_special_token(int32_t id) const {
    return special_ids_.count(id) > 0;
}

std::vector<std::string> BpeTokenizer::pretokenize_qwen(const std::string& chunk) const {
    // Exact state machine for Qwen2/Qwen4 regex:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    struct CpSpan {
        uint32_t cp;
        size_t byte_off;
        size_t byte_len;
    };
    std::vector<CpSpan> cps;
    cps.reserve(chunk.size());
    const char* p = chunk.data();
    const char* end = p + chunk.size();
    while (p < end) {
        const char* cur = p;
        uint32_t cp = next_utf8(p, end);
        cps.push_back(CpSpan{cp, static_cast<size_t>(cur - chunk.data()), static_cast<size_t>(p - cur)});
    }

    std::vector<std::string> pieces;
    const size_t n = cps.size();
    size_t i = 0;

    auto emit_range = [&](size_t start_cp, size_t end_cp) {
        size_t b0 = cps[start_cp].byte_off;
        size_t b1 = cps[end_cp - 1].byte_off + cps[end_cp - 1].byte_len;
        pieces.emplace_back(chunk, b0, b1 - b0);
    };

    auto ci_eq = [](uint32_t cp, char ch) -> bool {
        return cp < 128 && std::tolower(static_cast<unsigned char>(cp)) == ch;
    };

    while (i < n) {
        uint32_t c0 = cps[i].cp;

        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (c0 == '\'' && i + 1 < n) {
            uint32_t c1 = cps[i + 1].cp;
            if (ci_eq(c1, 's') || ci_eq(c1, 't') || ci_eq(c1, 'm') || ci_eq(c1, 'd')) {
                emit_range(i, i + 2);
                i += 2;
                continue;
            }
            if (i + 2 < n) {
                uint32_t c2 = cps[i + 2].cp;
                if ((ci_eq(c1, 'r') && ci_eq(c2, 'e')) ||
                    (ci_eq(c1, 'v') && ci_eq(c2, 'e')) ||
                    (ci_eq(c1, 'l') && ci_eq(c2, 'l'))) {
                    emit_range(i, i + 3);
                    i += 3;
                    continue;
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_letter_or_mark(c0)) {
            size_t j = i + 1;
            while (j < n && is_letter_or_mark(cps[j].cp)) ++j;
            emit_range(i, j);
            i = j;
            continue;
        }
        if (c0 != '\r' && c0 != '\n' && !is_unicode_letter(c0) && !is_unicode_number(c0) &&
            i + 1 < n && is_letter_or_mark(cps[i + 1].cp)) {
            size_t j = i + 2;
            while (j < n && is_letter_or_mark(cps[j].cp)) ++j;
            emit_range(i, j);
            i = j;
            continue;
        }

        // 3. \p{N} (single digit in Qwen4) or \p{N}{1,3}
        if (is_unicode_number(c0)) {
            if (split_digits_individually_) {
                emit_range(i, i + 1);
                ++i;
            } else {
                size_t j = i + 1;
                while (j < n && (j - i) < 3 && is_unicode_number(cps[j].cp)) ++j;
                emit_range(i, j);
                i = j;
            }
            continue;
        }

        // 4. ' '?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        {
            size_t start_sym = i;
            if (c0 == ' ' && i + 1 < n) {
                uint32_t c1 = cps[i + 1].cp;
                if (!is_unicode_ws(c1) && !is_letter_or_mark(c1) && !is_unicode_number(c1)) {
                    start_sym = i + 1;
                }
            }
            uint32_t cs = cps[start_sym].cp;
            if (!is_unicode_ws(cs) && !is_letter_or_mark(cs) && !is_unicode_number(cs)) {
                size_t j = start_sym + 1;
                while (j < n) {
                    uint32_t cj = cps[j].cp;
                    if (is_unicode_ws(cj) || is_letter_or_mark(cj) || is_unicode_number(cj)) break;
                    ++j;
                }
                while (j < n && (cps[j].cp == '\r' || cps[j].cp == '\n')) ++j;
                emit_range(i, j);
                i = j;
                continue;
            }
        }

        // 5. \s*[\r\n]+
        if (is_unicode_ws(c0)) {
            size_t j = i;
            while (j < n && is_unicode_ws(cps[j].cp)) ++j;
            // Find the last \r or \n inside [i, j)
            size_t last_nl = std::string::npos;
            for (size_t k = i; k < j; ++k) {
                if (cps[k].cp == '\r' || cps[k].cp == '\n') {
                    last_nl = k;
                }
            }
            if (last_nl != std::string::npos) {
                emit_range(i, last_nl + 1);
                i = last_nl + 1;
                continue;
            }

            // 6. \s+(?!\S)
            if (j < n && j - i > 1) {
                // Leave the last whitespace char before \S for the next token
                emit_range(i, j - 1);
                i = j - 1;
                continue;
            }

            // 7. \s+
            emit_range(i, j);
            i = j;
            continue;
        }

        // Fallback single codepoint
        emit_range(i, i + 1);
        ++i;
    }

    return pieces;
}

void BpeTokenizer::bpe_encode_piece(const std::string& raw_bytes, std::vector<int32_t>& out_ids) const {
    if (raw_bytes.empty()) return;

    // Fast path: check if the full byte-level piece is already a single vocab token
    {
        std::string full_piece;
        full_piece.reserve(raw_bytes.size() * 2);
        for (uint8_t b : raw_bytes) {
            full_piece.append(byte_to_piece_[b]);
        }
        auto it = token_to_id_.find(full_piece);
        if (it != token_to_id_.end()) {
            out_ids.push_back(it->second);
            return;
        }
    }

    std::vector<int32_t> ids;
    ids.reserve(raw_bytes.size());
    for (uint8_t b : raw_bytes) {
        int32_t bid = byte_to_id_[b];
        if (bid >= 0) ids.push_back(bid);
    }

    while (ids.size() >= 2) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        size_t best_pos = 0;
        int32_t best_merged = -1;

        for (size_t idx = 0; idx + 1 < ids.size(); ++idx) {
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(ids[idx])) << 32) |
                           static_cast<uint32_t>(ids[idx + 1]);
            auto it = merges_.find(key);
            if (it != merges_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                best_pos = idx;
                best_merged = it->second.merged_id;
            }
        }

        if (best_merged < 0) break;

        // Merge all non-overlapping occurrences of the winning pair left-to-right
        const int32_t left_id = ids[best_pos];
        const int32_t right_id = ids[best_pos + 1];
        size_t write = 0;
        for (size_t read = 0; read < ids.size();) {
            if (read + 1 < ids.size() && ids[read] == left_id && ids[read + 1] == right_id) {
                ids[write++] = best_merged;
                read += 2;
            } else {
                ids[write++] = ids[read++];
            }
        }
        ids.resize(write);
    }

    out_ids.insert(out_ids.end(), ids.begin(), ids.end());
}

std::vector<int32_t> BpeTokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> result;
    if (!loaded_ || text.empty()) return result;

    size_t pos = 0;
    size_t plain_start = 0;

    auto flush_plain = [&](size_t end_pos) {
        if (end_pos <= plain_start) return;
        std::string chunk = text.substr(plain_start, end_pos - plain_start);
        auto pieces = pretokenize_qwen(chunk);
        for (const auto& piece : pieces) {
            bpe_encode_piece(piece, result);
        }
    };

    if (parse_special && !added_trie_.empty()) {
        while (pos < text.size()) {
            uint32_t node = 0;
            size_t scan = pos;
            int32_t matched_idx = -1;
            size_t matched_end = pos;

            while (scan < text.size()) {
                uint8_t c = static_cast<uint8_t>(text[scan]);
                auto it = added_trie_[node].next.find(c);
                if (it == added_trie_[node].next.end()) break;
                node = it->second;
                ++scan;
                if (added_trie_[node].added_idx >= 0) {
                    matched_idx = added_trie_[node].added_idx;
                    matched_end = scan;
                }
            }

            if (matched_idx >= 0) {
                flush_plain(pos);
                result.push_back(added_tokens_[static_cast<size_t>(matched_idx)].id);
                pos = matched_end;
                plain_start = pos;
            } else {
                ++pos;
            }
        }
    }

    flush_plain(text.size());
    return result;
}

std::string BpeTokenizer::decode_token_stream(int32_t id,
                                              StreamingDetokenizer& state,
                                              bool skip_special_tokens) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_raw_bytes_.size()) return {};
    if (special_ids_.count(id)) {
        if (skip_special_tokens) return {};
        std::string out = state.flush();
        out.append(id_to_token_[static_cast<size_t>(id)]);
        return out;
    }
    return state.push_bytes(id_to_raw_bytes_[static_cast<size_t>(id)]);
}

std::string BpeTokenizer::decode(const std::vector<int32_t>& ids, bool skip_special_tokens) const {
    StreamingDetokenizer state;
    std::string out;
    for (int32_t id : ids) {
        out.append(decode_token_stream(id, state, skip_special_tokens));
    }
    out.append(state.flush());
    return out;
}

std::string BpeTokenizer::format_chat(const std::vector<ChatMessage>& messages,
                                      bool add_generation_prompt,
                                      bool enable_thinking) const {
    // Exact Qwen4 chat_template.jinja format
    const std::string effort = enable_thinking ? "high" : "off";
    std::string out = "<|im_start|>system\nReasoning effort is set to " + effort + ".<|im_end|>\n";

    for (const auto& msg : messages) {
        std::string role = (msg.role == "developer") ? "system" : msg.role;
        if (role == "system" || role == "user") {
            out.append("<|im_start|>");
            out.append(role);
            out.push_back('\n');
            out.append(msg.content);
            out.append("<|im_end|>\n");
        } else if (role == "assistant") {
            out.append("<|im_start|>assistant\n<think></think>");
            out.append(msg.content);
            out.append("<|im_end|>\n");
        } else if (role == "tool") {
            out.append("<|im_start|>tool\n");
            out.append(msg.content);
            out.append("\n<|im_end|>\n");
        }
    }
    if (add_generation_prompt) {
        out.append("<|im_start|>assistant\n<think>");
        if (!enable_thinking) {
            out.append("</think>");
        }
    }
    return out;
}

std::vector<int32_t> BpeTokenizer::encode_chat(const std::vector<ChatMessage>& messages,
                                               bool add_generation_prompt,
                                               bool enable_thinking) const {
    return encode(format_chat(messages, add_generation_prompt, enable_thinking), true);
}

} // namespace qwen4
