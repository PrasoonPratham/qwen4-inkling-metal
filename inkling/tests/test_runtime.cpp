#include "inkling/config.h"
#include "inkling/loader.h"
#include "inkling/tokenizer.h"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

using namespace inkling;

int main() {
    const std::string model_dir =
        "/Users/prasoonpratham/.cache/lm-studio/models/lmstudio-community/Inkling-2-Mini-MLX-8bit";
    const std::string gguf_path =
        "/Users/prasoonpratham/.cache/lm-studio/models/unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf";

    // 1. Config check
    InklingConfig cfg;
    std::string err;
    if (!load_inkling_config(model_dir + "/config.json", cfg, &err)) {
        std::fprintf(stderr, "load_inkling_config failed: %s\n", err.c_str());
        return 1;
    }
    assert(cfg.hidden_size == 2304);
    assert(cfg.num_hidden_layers == 24);
    assert(cfg.num_logical_layers() == 48);
    assert(cfg.vocab_size == 201024);
    assert(cfg.unpadded_vocab_size == 200058);
    assert(cfg.n_routed_experts == 128);
    assert(cfg.num_experts_per_tok == 8);
    assert(cfg.mtp_config.block_size == 8);
    assert(cfg.mtp_config.markov_rank == 256);
    std::printf("PASS: InklingConfig (48 logical visits, 128 experts, DSpark block=8)\n");

    // 2. Loader check (4 safetensors + DSpark GGUF)
    InklingLoader loader;
    if (!loader.open_safetensors_dir(model_dir, &err)) {
        std::fprintf(stderr, "open_safetensors_dir failed: %s\n", err.c_str());
        return 1;
    }
    if (!loader.open_dspark_gguf(gguf_path, &err)) {
        std::fprintf(stderr, "open_dspark_gguf failed: %s\n", err.c_str());
        return 1;
    }
    auto sum = loader.summary();
    assert(sum.num_shards == 4);
    assert(sum.num_trunk_tensors == 1205);
    assert(sum.num_skipped_vision == 422);
    assert(sum.num_gguf_tensors == 58);
    assert(loader.require("language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight").quant_mode == TensorQuantMode::NVFP4);
    assert(loader.require("language_model.model.layers.20.mlp.switch_mlp.gate_proj.weight").quant_mode == TensorQuantMode::MXFP8);
    assert(loader.require("language_model.lm_head.weight").quant_mode == TensorQuantMode::MLX_AFFINE_8BIT);
    assert(loader.find_gguf("markov_w2.weight") != nullptr);
    std::printf("PASS: InklingLoader (trunk=%zu, skipped_vision=%zu, gguf=%zu)\n",
                sum.num_trunk_tensors, sum.num_skipped_vision, sum.num_gguf_tensors);

    // 3. Tokenizer check
    InklingTokenizer tok;
    if (!tok.load(model_dir + "/tokenizer.json", model_dir + "/tokenizer_config.json", &err)) {
        std::fprintf(stderr, "tokenizer load failed: %s\n", err.c_str());
        return 1;
    }
    assert(tok.eos_token_id() == 200006);
    assert(tok.pad_token_id() == 199999);

    const std::vector<std::string> samples = {
        "Hello, world!",
        "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
        "Math & UTF-8: ∑_{i=1}^∞ 1/i² = π²/6 🚀✨ 日本語テスト",
    };
    for (const auto& s : samples) {
        auto ids = tok.encode(s, false);
        auto dec = tok.decode(ids, true);
        if (dec != s) {
            std::fprintf(stderr, "Roundtrip mismatch:\n  in : %s\n  out: %s\n", s.c_str(), dec.c_str());
            return 1;
        }
        StreamingDetokenizer stream;
        std::string streamed;
        for (int32_t id : ids) {
            streamed += stream.push_bytes(tok.decode_token_bytes(id, true));
        }
        streamed += stream.flush();
        assert(streamed == s);
    }

    auto chat_str = tok.format_chat({{"user", "What is 2+2?"}}, "0.0");
    assert(chat_str.find("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>") != std::string::npos);
    assert(chat_str.find("<|message_user|><|content_text|>What is 2+2?<|end_message|>") != std::string::npos);
    assert(chat_str.find("<|message_model|><|content_text|>") != std::string::npos);
    std::printf("PASS: InklingTokenizer (roundtrip + streaming UTF-8 + chat_template)\n");

    return 0;
}
