#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace qwen4 {

struct ChatMessage {
    std::string role;    // "system", "user", "assistant"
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

// Streaming byte-level BPE detokenizer that buffers incomplete multi-byte UTF-8 sequences
// across token boundaries until valid codepoints are completed.
class StreamingDetokenizer {
public:
    void reset() { pending_bytes_.clear(); }

    // Appends raw bytes from a decoded non-special token and returns any complete UTF-8 output.
    std::string push_bytes(const std::string& bytes);

    // Flushes any remaining incomplete bytes (emitting U+FFFD if truncated at EOF).
    std::string flush();

private:
    std::string pending_bytes_;
};

class BpeTokenizer {
public:
    BpeTokenizer() = default;

    bool load(const std::string& tokenizer_json_path,
              const std::string& tokenizer_config_path = "",
              std::string* err = nullptr);

    bool is_loaded() const { return loaded_; }
    int32_t vocab_size() const { return static_cast<int32_t>(id_to_token_.size()); }

    int32_t token_to_id(const std::string& token) const;
    const std::string& id_to_token(int32_t id) const;
    bool is_special_token(int32_t id) const;

    // Encode text into token IDs. If parse_special is true, added/special tokens
    // like <|im_start|> and <|im_end|> are matched before BPE.
    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;

    // Decode full sequence of token IDs into UTF-8 text.
    std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = true) const;

    // Decode a single token ID using a StreamingDetokenizer to handle split UTF-8 characters.
    std::string decode_token_stream(int32_t id,
                                    StreamingDetokenizer& state,
                                    bool skip_special_tokens = true) const;

    // Format conversation using Qwen4 ChatML template and encode to token IDs.
    std::string format_chat(const std::vector<ChatMessage>& messages,
                            bool add_generation_prompt = true,
                            bool enable_thinking = false) const;

    std::vector<int32_t> encode_chat(const std::vector<ChatMessage>& messages,
                                     bool add_generation_prompt = true,
                                     bool enable_thinking = false) const;

    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    const std::vector<int32_t>& stop_ids() const { return stop_ids_; }

private:
    struct MergeInfo {
        uint32_t rank = 0;
        int32_t merged_id = -1;
    };

    // Trie node for longest-match added_tokens scanning
    struct TrieNode {
        std::unordered_map<uint8_t, uint32_t> next;
        int32_t added_idx = -1;
    };

    void init_byte_tables();
    void build_added_trie();
    std::vector<std::string> pretokenize_qwen(const std::string& chunk) const;
    void bpe_encode_piece(const std::string& raw_bytes, std::vector<int32_t>& out_ids) const;

    bool loaded_ = false;
    std::vector<std::string> id_to_token_;
    std::vector<std::string> id_to_raw_bytes_; // inverse byte-level mapping for fast decode
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<uint64_t, MergeInfo> merges_;

    std::vector<AddedToken> added_tokens_;
    std::unordered_set<int32_t> special_ids_;
    std::vector<TrieNode> added_trie_;

    // GPT-2 byte <-> unicode UTF-8 piece mapping
    std::string byte_to_piece_[256];
    int32_t byte_to_id_[256]{};
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

    // Pre-tokenizer regex variant detected from tokenizer.json
    bool split_digits_individually_ = true;

    int32_t bos_id_ = -1;
    int32_t eos_id_ = -1;
    std::vector<int32_t> stop_ids_;
};

} // namespace qwen4
