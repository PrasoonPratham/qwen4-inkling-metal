#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace inkling {

struct ChatMessage {
    std::string role;    // "system", "user", "assistant", "tool"
    std::string content;
};

struct AddedToken {
    int32_t id = -1;
    std::string content;
    bool special = false;
    bool lstrip = false;
    bool rstrip = false;
    bool single_word = false;
};

// Buffers incomplete multi-byte UTF-8 sequences across token boundaries.
class StreamingDetokenizer {
public:
    void reset() { pending_bytes_.clear(); }
    std::string push_bytes(const std::string& bytes);
    std::string flush();

private:
    std::string pending_bytes_;
};

class InklingTokenizer {
public:
    InklingTokenizer() = default;

    bool load(const std::string& tokenizer_json_path,
              const std::string& tokenizer_config_path = "",
              std::string* err = nullptr);

    bool is_loaded() const { return loaded_; }
    int32_t vocab_size() const { return static_cast<int32_t>(id_to_token_.size()); }

    int32_t token_to_id(const std::string& token) const;
    const std::string& id_to_token(int32_t id) const;
    bool is_special_token(int32_t id) const;

    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = true) const;
    std::string decode_token_bytes(int32_t id, bool skip_special_tokens = true) const;

    // Applies Inkling-2 chat_template.jinja formatting.
    // reasoning_effort: "none"/"0", "minimal"/"0.1", "low"/"0.2", "medium"/"0.7", "high"/"0.9", "max"/"0.99"
    std::string format_chat(const std::vector<ChatMessage>& messages,
                            const std::string& reasoning_effort = "0.0") const;

    std::vector<int32_t> encode_chat(const std::vector<ChatMessage>& messages,
                                     const std::string& reasoning_effort = "0.0") const;

    int32_t eos_token_id() const { return eos_token_id_; }
    int32_t pad_token_id() const { return pad_token_id_; }
    const std::vector<int32_t>& stop_ids() const { return stop_ids_; }

private:
    bool loaded_ = false;
    int32_t eos_token_id_ = 200006; // <|content_model_end_sampling|>
    int32_t pad_token_id_ = 199999; // <|endoftext|>
    std::vector<int32_t> stop_ids_ = {200006, 199999};

    std::vector<std::string> id_to_token_;
    std::vector<uint8_t> is_special_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::vector<AddedToken> added_tokens_;
    std::vector<AddedToken> sorted_added_tokens_;

    // ByteLevel GPT-2 tables
    std::string byte_to_cp_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

    // Merge rank map: packed (id_a << 32) | id_b -> rank
    std::unordered_map<uint64_t, int32_t> merge_ranks_;
    mutable std::unordered_map<std::string, std::vector<int32_t>> bpe_cache_;

    void init_byte_level_tables();
    std::vector<int32_t> bpe_encode_chunk(const std::string& raw_bytes) const;
    void encode_plain_segment(const std::string& seg, std::vector<int32_t>& out) const;
};

} // namespace inkling
